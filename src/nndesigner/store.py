"""The workspace: open documents, edit operations with undo/redo, a change
log that records who made each edit, and change events for the canvas.

Every edit runs on a copy of the graph and only replaces it if it succeeds,
so a failed edit never leaves a half-changed graph behind.
"""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .graph import Edge, Graph, GraphError, Node, check_id
from .ops import ParamError, get_op, validate_params
from .shapes import Inference, infer

MAX_HISTORY = 200


class EditError(ValueError):
    pass


@dataclass
class Change:
    author: str
    summary: str
    ts: float = field(default_factory=time.time)


@dataclass
class Document:
    id: str
    graph: Graph | None = None  # editable layer graph
    structure: dict | None = None  # read-only module tree for architectures not mapped to layers
    info: dict = field(default_factory=dict)  # import details: model card, verification, notes
    undo_stack: list[dict] = field(default_factory=list)
    redo_stack: list[dict] = field(default_factory=list)
    log: list[Change] = field(default_factory=list)
    _inference: Inference | None = None

    @property
    def editable(self) -> bool:
        return self.graph is not None

    @property
    def inference(self) -> Inference:
        if self.graph is None:
            raise EditError(f"{self.id!r} is a read-only structure view")
        if self._inference is None:
            self._inference = infer(self.graph)
        return self._inference

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"id": self.id, "info": self.info}
        if self.graph is not None:
            d["graph"] = self.graph.to_dict()
        if self.structure is not None:
            d["structure"] = self.structure
        return d


def _slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-").lower()
    return s or "graph"


class Workspace:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root else None
        self.docs: dict[str, Document] = {}
        self.active: str | None = None
        self.lock = threading.RLock()
        self._listeners: list[Callable[[dict], None]] = []
        if self.root:
            (self.root / "graphs").mkdir(parents=True, exist_ok=True)
            for path in sorted((self.root / "graphs").glob("*.json")):
                try:
                    self._load(path)
                except (ValueError, KeyError, GraphError) as e:
                    print(f"skipping {path.name}: {e}")

    # ----- events --------------------------------------------------------
    def subscribe(self, fn: Callable[[dict], None]) -> Callable[[], None]:
        self._listeners.append(fn)
        return lambda: self._listeners.remove(fn)

    def _emit(self, event: dict) -> None:
        for fn in list(self._listeners):
            try:
                fn(event)
            except Exception:  # a broken listener must not break editing
                pass

    # ----- documents -----------------------------------------------------
    def add_document(self, name: str, graph: Graph | None = None, structure: dict | None = None,
                     info: dict | None = None, author: str = "user") -> Document:
        with self.lock:
            base = _slug(name)
            doc_id, i = base, 2
            while doc_id in self.docs:
                doc_id, i = f"{base}-{i}", i + 1
            doc = Document(doc_id, graph=graph, structure=structure, info=info or {})
            doc.log.append(Change(author, f"created {doc_id}"))
            self.docs[doc_id] = doc
            self.active = doc_id
            self._save(doc)
            self._emit({"type": "created", "doc": doc_id, "author": author})
            return doc

    def get(self, doc_id: str | None = None) -> Document:
        with self.lock:
            doc_id = doc_id or self.active
            if doc_id is None:
                raise EditError("no graph is open yet: create one with new_graph or import_model")
            if doc_id not in self.docs:
                raise EditError(f"no graph {doc_id!r}; open graphs: {', '.join(self.docs) or 'none'}")
            return self.docs[doc_id]

    def use(self, doc_id: str, author: str = "user") -> Document:
        with self.lock:
            doc = self.get(doc_id)
            self.active = doc.id
            self._emit({"type": "activated", "doc": doc.id, "author": author})
            return doc

    # ----- edits ---------------------------------------------------------
    def edit(self, doc_id: str | None, author: str, summary: str | Callable[[Any], str],
             fn: Callable[[Graph], Any]) -> Any:
        """Apply ``fn`` to a copy of the graph; keep the result only if it succeeds."""
        with self.lock:
            doc = self.get(doc_id)
            if not doc.editable:
                raise EditError(
                    f"{doc.id!r} is a read-only structure view: its architecture is not mapped to "
                    "editable layers yet. Start an editable graph with new_graph(template=...)"
                )
            before = doc.graph.to_dict()
            work = Graph.from_dict(before)
            try:
                result = fn(work)
            except (GraphError, ParamError) as e:
                raise EditError(str(e)) from None
            doc.undo_stack.append(before)
            del doc.undo_stack[:-MAX_HISTORY]
            doc.redo_stack.clear()
            doc.graph = work
            doc._inference = None
            text = summary(result) if callable(summary) else summary
            doc.log.append(Change(author, text))
            self._save(doc)
            self._emit({"type": "changed", "doc": doc.id, "author": author, "summary": text})
            return result

    def replace_graph(self, doc_id: str | None, graph: Graph, author: str, summary: str) -> None:
        def swap(g: Graph) -> None:
            g.nodes, g.edges, g.blocks, g.meta, g.name = graph.nodes, graph.edges, graph.blocks, graph.meta, graph.name
        self.edit(doc_id, author, summary, swap)

    def undo(self, doc_id: str | None = None, steps: int = 1, author: str = "user") -> int:
        return self._step(doc_id, steps, author, redo=False)

    def redo(self, doc_id: str | None = None, steps: int = 1, author: str = "user") -> int:
        return self._step(doc_id, steps, author, redo=True)

    def _step(self, doc_id, steps, author, redo: bool) -> int:
        with self.lock:
            doc = self.get(doc_id)
            if not doc.editable:
                raise EditError(f"{doc.id!r} is a read-only structure view")
            src, dst = (doc.redo_stack, doc.undo_stack) if redo else (doc.undo_stack, doc.redo_stack)
            done = 0
            while done < steps and src:
                dst.append(doc.graph.to_dict())
                restored = Graph.from_dict(src.pop())
                _carry_positions(doc.graph, restored)  # undo changes the design, not the layout
                doc.graph = restored
                done += 1
            if done:
                doc._inference = None
                doc.log.append(Change(author, f"{'redo' if redo else 'undo'} x{done}"))
                self._save(doc)
                self._emit({"type": "changed", "doc": doc.id, "author": author,
                            "summary": f"{'redo' if redo else 'undo'} x{done}"})
            return done

    # ----- convenience edit operations (used by MCP tools and the canvas) --
    def add_layer(self, op: str, params: dict | None = None, inputs: list[str] | None = None,
                  node_id: str | None = None, block: str | None = None, doc_id: str | None = None,
                  author: str = "agent", pos: list[float] | None = None, insert: bool = False) -> str:
        """Add a layer fed by `inputs`. With insert, one input, and exactly one layer
        reading that input, that layer reads the new one instead, so it slots into the
        chain. A value read by several layers (a skip connection) gets a new branch."""
        spec = get_op(op)
        params = dict(params or {})
        if op != "Input" or block is None:
            validate_params(spec, params)  # fail fast with a clear message

        def apply(g: Graph) -> str:
            t = _target(g, block)
            nid = node_id or t.new_id(op)
            t.add_node(Node(nid, op, params, pos=list(pos) if pos else None))
            readers = [e for e in t.edges if inputs and e.src == inputs[0]]
            for port, src in enumerate(inputs or []):
                t.connect(src, nid, port)
            if insert and len(inputs or []) == 1 and len(readers) == 1:
                t.edges = [Edge(nid, e.dst, e.port) if e is readers[0] else e for e in t.edges]
            return nid

        where = f" in block {block}" if block else ""
        return self.edit(doc_id, author, lambda nid: f"add {op} {nid}{where}", apply)

    def connect(self, src: str, dst: str, port: int | None = None, block: str | None = None,
                doc_id: str | None = None, author: str = "agent", replace: bool = False) -> None:
        """Connect src into dst. With replace, whatever fed that port before is unplugged."""
        def apply(g: Graph) -> None:
            t = _target(g, block)
            if replace:
                p = 0 if port is None else port
                t.edges = [e for e in t.edges if not (e.dst == dst and e.port == p)]
                t.connect(src, dst, p)
            else:
                t.connect(src, dst, port)
        self.edit(doc_id, author, f"connect {src} -> {dst}", apply)

    def remove(self, target: str, block: str | None = None, doc_id: str | None = None,
               author: str = "agent") -> None:
        def apply(g: Graph) -> None:
            t = _target(g, block)
            if "->" in target:
                src, dst = (s.strip() for s in target.split("->", 1))
                t.disconnect(src, dst)
            else:
                t.remove_node(target)
        self.edit(doc_id, author, f"remove {target}", apply)

    def set_params(self, node_id: str, params: dict, block: str | None = None,
                   doc_id: str | None = None, author: str = "agent") -> None:
        def apply(g: Graph) -> None:
            node = _target(g, block).node(node_id)
            merged = dict(node.params)
            for k, v in params.items():
                if v is None:
                    merged.pop(k, None)
                else:
                    merged[k] = v
            if not (node.op == "Input" and block):
                validate_params(get_op(node.op), merged)
            node.params = merged
        changes = ", ".join(f"{k}={v!r}" for k, v in params.items())
        self.edit(doc_id, author, f"set {node_id}: {changes}", apply)

    def rename(self, node_id: str, new_id: str, block: str | None = None, doc_id: str | None = None,
               author: str = "agent") -> None:
        def apply(g: Graph) -> None:
            t = _target(g, block)
            node = t.node(node_id)
            check_id(new_id)
            if new_id in t.nodes:
                raise GraphError(f"a node named {new_id!r} already exists")
            t.nodes = {(new_id if k == node_id else k): v for k, v in t.nodes.items()}
            node.id = new_id
            for e in t.edges:
                e.src = new_id if e.src == node_id else e.src
                e.dst = new_id if e.dst == node_id else e.dst
            for n in t.nodes.values():
                if n.params.get("tie_weight") == node_id:
                    n.params["tie_weight"] = new_id
        self.edit(doc_id, author, f"rename {node_id} -> {new_id}", apply)

    def create_block(self, name: str, n_inputs: int = 1, doc_id: str | None = None,
                     author: str = "agent") -> list[str]:
        def apply(g: Graph) -> list[str]:
            check_id(name)
            if name in g.blocks:
                raise GraphError(f"a block named {name!r} already exists")
            b = Graph(name)
            ids = ["x"] if n_inputs == 1 else [f"x{i}" for i in range(n_inputs)]
            for i, nid in enumerate(ids):
                b.add_node(Node(nid, "Input", {"index": i}))
            g.blocks[name] = b
            return ids
        return self.edit(doc_id, author, f"create block {name}", apply)

    def set_positions(self, positions: dict[str, list[float] | None], block: str | None = None,
                      doc_id: str | None = None, author: str = "user") -> None:
        """Move nodes on the canvas. Layout is not part of the undo history."""
        with self.lock:
            doc = self.get(doc_id)
            if not doc.editable:
                raise EditError(f"{doc.id!r} is a read-only structure view")
            try:
                t = _target(doc.graph, block)
            except GraphError as e:
                raise EditError(str(e)) from None
            for nid, pos in positions.items():
                if nid in t.nodes:
                    t.nodes[nid].pos = [float(pos[0]), float(pos[1])] if pos else None
            self._save(doc)
            self._emit({"type": "layout", "doc": doc.id, "author": author, "block": block})

    # ----- persistence ---------------------------------------------------
    def _save(self, doc: Document) -> None:
        if not self.root:
            return
        path = self.root / "graphs" / f"{doc.id}.json"
        path.write_text(json.dumps(doc.to_dict(), indent=1), encoding="utf-8")

    def _load(self, path: Path) -> None:
        d = json.loads(path.read_text(encoding="utf-8"))
        graph = Graph.from_dict(d["graph"]) if d.get("graph") else None
        doc = Document(d["id"], graph=graph, structure=d.get("structure"), info=d.get("info") or {})
        self.docs[doc.id] = doc
        self.active = self.active or doc.id


def _target(g: Graph, block: str | None) -> Graph:
    if block is None:
        return g
    if block not in g.blocks:
        raise GraphError(f"no block {block!r}; blocks: {', '.join(g.blocks) or 'none'} (create_block makes one)")
    return g.blocks[block]


def _carry_positions(current: Graph, restored: Graph) -> None:
    pairs = [(current, restored)] + [(current.blocks[n], b) for n, b in restored.blocks.items() if n in current.blocks]
    for cur, res in pairs:
        for nid, node in res.nodes.items():
            if nid in cur.nodes and cur.nodes[nid].pos is not None:
                node.pos = list(cur.nodes[nid].pos)
