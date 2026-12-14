"""The workspace: open documents, edit operations with undo/redo, a change
log that records who made each edit, and change events for the canvas.

Every edit runs on a copy of the graph and only replaces it if it succeeds,
so a failed edit never leaves a half-changed graph behind.

On disk a workspace is a folder:
  graphs/<id>.json   each design, saved after every change (the shareable file)
  history/<id>.json  its undo/redo states and change log, so they survive restarts
  trash/             deleted graphs, with their history, until you restore them
"""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable

from .graph import Edge, Graph, GraphError, Node, check_id
from .ops import ParamError, get_op, validate_params
from .shapes import Inference, infer

MAX_HISTORY = 200  # undo states kept in memory
SAVED_UNDO = 50  # undo/redo states kept on disk
SAVED_LOG = 500  # change-log entries kept on disk
FORMAT = "nndesigner"
FORMAT_VERSION = 1
MAX_FILE_BYTES = 50 * 2**20
MAX_ID_LENGTH = 80
# Names Windows will not use for files, even with an extension.
_DEVICE_NAMES = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(10)), *(f"lpt{i}" for i in range(10))}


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
        """The design file: everything needed to open this graph elsewhere."""
        d: dict[str, Any] = {"format": FORMAT, "version": FORMAT_VERSION, "id": self.id, "info": self.info}
        if self.graph is not None:
            d["graph"] = self.graph.to_dict()
        if self.structure is not None:
            d["structure"] = self.structure
        return d

    def history_dict(self) -> dict:
        return {"undo": self.undo_stack[-SAVED_UNDO:], "redo": self.redo_stack[-SAVED_UNDO:],
                "log": [{"author": c.author, "summary": c.summary, "ts": c.ts} for c in self.log[-SAVED_LOG:]]}

    def restore_history(self, h: dict | None) -> None:
        if not isinstance(h, dict) or self.graph is None:
            return
        try:  # a damaged history file costs the history, never the graph
            undo = [Graph.from_dict(x).to_dict() for x in h.get("undo") or []]
            redo = [Graph.from_dict(x).to_dict() for x in h.get("redo") or []]
            log = [Change(str(c["author"]), str(c["summary"]), float(c["ts"])) for c in h.get("log") or []]
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError, RecursionError):
            return
        self.undo_stack, self.redo_stack, self.log = undo, redo, log + self.log


def _slug(name: str) -> str:
    """A graph id that is also a safe file name."""
    base = re.sub(r"[^A-Za-z0-9_-]+", "-", str(name)).strip("-").lower()
    s = base[:MAX_ID_LENGTH].rstrip("-") or "graph"
    return f"{s}-graph" if s in _DEVICE_NAMES else s


def parse_design(d: Any) -> tuple[Graph | None, dict | None, dict]:
    """Read a design file's contents: (graph, structure, info). Also accepts a
    bare graph ({"nodes": ..., "edges": ...}). Raises EditError with a reason."""
    if not isinstance(d, dict):
        raise EditError("not an NN Designer file: expected a JSON object")
    if "format" in d:
        if d["format"] != FORMAT:
            raise EditError(f"not an NN Designer file (format {d['format']!r})")
        version = d.get("version", FORMAT_VERSION)
        if not isinstance(version, int) or version > FORMAT_VERSION:
            raise EditError(f"this file was saved by a newer NN Designer (format version {version}); "
                            "update NN Designer to open it")
    elif "nodes" in d and "edges" in d:
        d = {"graph": d}
    if not d.get("graph") and not d.get("structure"):
        raise EditError("not an NN Designer file: it has no graph")
    try:
        graph = Graph.from_dict(d["graph"]) if d.get("graph") else None
    except GraphError as e:
        raise EditError(f"the file's graph is invalid: {e}") from None
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise EditError(f"the file's graph is damaged ({type(e).__name__}: {e})") from None
    structure = d.get("structure") if isinstance(d.get("structure"), dict) else None
    info = dict(d["info"]) if isinstance(d.get("info"), dict) else {}
    notes = info.get("notes")
    if "notes" in info:
        info["notes"] = [note for note in notes if isinstance(note, str)] if isinstance(notes, list) else []
    card = info.get("card")
    if isinstance(card, dict):
        card = info["card"] = dict(card)
        for key in ("repo_id", "url", "license", "pipeline_tag", "library"):
            if card.get(key) is not None and not isinstance(card[key], str):
                del card[key]
        papers = card.get("papers")
        if "papers" in card:
            card["papers"] = [paper for paper in papers if isinstance(paper, str)] if isinstance(papers, list) else []
    else:
        info.pop("card", None)
    return graph, structure, info


def _write_json(path: Path, data: Any) -> None:
    """Write via a temporary file, so a crash never leaves half a file behind."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path, *, max_bytes: int | None = MAX_FILE_BYTES) -> Any:
    if max_bytes is not None and path.stat().st_size > max_bytes:
        raise EditError(f"{path.name} is too large to be a design file")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        raise EditError(f"{path.name} is not a text file") from None
    except (ValueError, RecursionError) as e:
        raise EditError(f"{path.name} is not valid JSON: {e}") from None


def _same_file(first: Path, second: Path) -> bool:
    if str(first) == str(second):
        return True
    try:
        return first.samefile(second)
    except FileNotFoundError:
        return False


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
                except (OSError, ValueError) as e:  # EditError is a ValueError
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
    def _id_in_use(self, doc_id: str) -> bool:
        return doc_id in self.docs or bool(self.root and any(path.exists() for path in self._document_paths(doc_id)))

    def _free_id(self, name: str) -> str:
        base = _slug(name)
        doc_id, index = base, 2
        while self._id_in_use(doc_id):
            suffix = f"-{index}"
            doc_id = base[:MAX_ID_LENGTH - len(suffix)] + suffix
            index += 1
        return doc_id

    def add_document(self, name: str, graph: Graph | None = None, structure: dict | None = None,
                     info: dict | None = None, author: str = "user", summary: str | None = None,
                     history: dict | None = None) -> Document:
        with self.lock:
            doc_id = self._free_id(name)
            doc = Document(doc_id, graph=graph, structure=structure, info=info or {})
            doc.restore_history(history)
            doc.log.append(Change(author, summary or f"created {doc_id}"))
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
                restored.name = doc.graph.name  # ... nor the name, which is set by renaming the file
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
                  author: str = "agent", pos: list[float] | None = None, insert: bool = False,
                  before: str | None = None) -> str:
        """Add a layer fed by `inputs`. With insert, and exactly one layer reading the
        first input, that layer reads the new one instead, so it slots into the chain.
        A value read by several layers (a skip connection) gets a new branch. With
        before=<layer>, the new layer goes in front of that layer: it reads what fed
        that layer's first input, and the layer reads it."""
        spec = get_op(op)
        params = dict(params or {})
        if op != "Input" or block is None:
            validate_params(spec, params)  # fail fast with a clear message
        where = f" in block {block}" if block else ""
        return self.edit(doc_id, author, lambda nid: f"add {op} {nid}{where}",
                         lambda g: place_layer(_target(g, block), op, params, inputs, node_id, pos, insert, before))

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
            self._save(doc, history=False)
            self._emit({"type": "layout", "doc": doc.id, "author": author, "block": block})

    # ----- graphs as files -----------------------------------------------
    def rename_document(self, doc_id: str, new_name: str, author: str = "user") -> Document:
        """Rename a graph: its id, its file and its display name."""
        with self.lock:
            doc = self.get(doc_id)
            new_name = str(new_name).strip()
            new_id = _slug(new_name)
            if not new_name:
                raise EditError("give the graph a name")
            if new_id != doc.id and self._id_in_use(new_id):
                raise EditError(f"there is already a graph called {new_id!r}")
            old = doc.id
            change = Change(author, f"renamed {old} -> {new_id}")
            if self.root:
                graph = replace(doc.graph, name=new_name) if doc.graph is not None else None
                renamed = replace(doc, id=new_id, graph=graph, log=[*doc.log, change])
                self._move_document_files(renamed, *self._document_paths(old))
            if doc.graph is not None:
                doc.graph.name = new_name
            doc.id = new_id
            self.docs = {(new_id if k == old else k): v for k, v in self.docs.items()}
            if self.active == old:
                self.active = new_id
            doc.log.append(change)
            self._emit({"type": "renamed", "doc": old, "new": new_id, "author": author})
            return doc

    def duplicate_document(self, doc_id: str, new_name: str | None = None, author: str = "user") -> Document:
        """Copy a graph under a new name ("save as"); the copy becomes active."""
        with self.lock:
            src = self.get(doc_id)
            name = (new_name or "").strip() or f"{src.id}-copy"
            graph = src.graph.copy() if src.graph is not None else None
            if graph is not None:
                graph.name = name if new_name else self._free_id(name)
            doc = self.add_document(name, graph, copy.deepcopy(src.structure), copy.deepcopy(src.info),
                                    author, summary=f"duplicated from {src.id}")
            # Companion files (trained weights) are copied by whoever owns them.
            self._emit({"type": "copied", "doc": doc.id, "source": src.id, "author": author})
            return doc

    def delete_document(self, doc_id: str, author: str = "user") -> Path | None:
        """Move a graph to the workspace's trash folder (with its history);
        open_file on that path restores it. Returns the trash file."""
        with self.lock:
            doc = self.get(doc_id)
            trash_file = None
            if self.root:
                trash = self.root / "trash"
                trash.mkdir(exist_ok=True)
                stem = f"{doc.id}-{time.strftime('%Y%m%d-%H%M%S')}"
                trash_file, i = trash / f"{stem}.json", 2
                while trash_file.exists():
                    trash_file, i = trash / f"{stem}-{i}.json", i + 1
                _write_json(trash_file, {**doc.to_dict(), "history": doc.history_dict()})
                self._remove_files(doc.id)
            del self.docs[doc.id]
            if self.active == doc.id:
                self.active = next(reversed(self.docs), None)
            self._emit({"type": "deleted", "doc": doc.id, "author": author,
                        "trash": trash_file.name if trash_file else None})
            return trash_file

    def open_file(self, path: str | Path, author: str = "user") -> Document:
        """Open a design file as a new graph. A file from this workspace's trash
        is restored: it gets its history back and leaves the trash."""
        with self.lock:
            p = Path(path)
            if not p.is_file():
                raise EditError(f"no file at {p}")
            trash = (self.root / "trash").resolve() if self.root else None
            from_trash = trash is not None and p.resolve().parent == trash
            d = read_json(p, max_bytes=None if from_trash else MAX_FILE_BYTES)
            doc = self.add_design(d, p.stem, author, from_trash)
            if from_trash:
                p.unlink(missing_ok=True)
                self._emit({"type": "restored", "doc": doc.id, "trash": p.name, "author": author})
            return doc

    def restore_from_trash(self, name: str, author: str = "user") -> Document:
        if not self.root or not re.fullmatch(r"[A-Za-z0-9_.-]+\.json", name):
            raise EditError(f"no trashed graph {name!r}")
        return self.open_file(self.root / "trash" / name, author)

    def add_design(self, d: Any, name_hint: str = "graph", author: str = "user",
                   restore: bool = False) -> Document:
        """Add a graph from a design file's parsed contents."""
        graph, structure, info = parse_design(d)
        name = d.get("id") if isinstance(d.get("id"), str) else None
        name = name or (graph.name if graph is not None else None) or name_hint
        history = d.get("history") if restore else None
        what = "restored" if restore else "opened"
        return self.add_document(name, graph, structure, info, author, summary=f"{what} {name}", history=history)

    def save_file(self, doc_id: str | None, path: str | Path) -> Path:
        """Write a graph's design file somewhere else. Only overwrites a file
        that is itself an NN Designer file."""
        doc = self.get(doc_id)
        p = Path(path)
        if p.suffix.lower() != ".json":
            raise EditError("design files are .json files: give a path ending in .json")
        if not p.parent.is_dir():
            raise EditError(f"the folder {p.parent} does not exist")
        if p.exists():
            try:
                existing = read_json(p)
            except (OSError, EditError):
                existing = None
            if not (isinstance(existing, dict) and existing.get("format") == FORMAT):
                raise EditError(f"{p} exists and is not an NN Designer file, so it was not overwritten")
        _write_json(p, doc.to_dict())
        return p

    # ----- persistence ---------------------------------------------------
    def _document_paths(self, doc_id: str) -> tuple[Path, Path]:
        assert self.root is not None
        name = f"{doc_id}.json"
        return self.root / "graphs" / name, self.root / "history" / name

    def _save(self, doc: Document, history: bool = True) -> None:
        if not self.root:
            return
        graph_path, history_path = self._document_paths(doc.id)
        _write_json(graph_path, doc.to_dict())
        if history:
            history_path.parent.mkdir(exist_ok=True)
            _write_json(history_path, doc.history_dict())

    def _move_document_files(self, doc: Document, old_graph: Path, old_history: Path) -> None:
        """Stage both files and keep the original design until the last step."""
        graph_path, history_path = self._document_paths(doc.id)
        same_graph = _same_file(old_graph, graph_path)
        same_history = _same_file(old_history, history_path)
        history_path.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix=".rename-", dir=self.root, ignore_cleanup_errors=True) as directory:
            staging = Path(directory)
            staged_graph, staged_history = staging / "graph.json", staging / "history.json"
            history_backup = staging / "previous-history.json"
            _write_json(staged_graph, doc.to_dict())
            _write_json(staged_history, doc.history_dict())
            with ExitStack() as rollback:
                if same_history and old_history.exists():
                    shutil.copyfile(old_history, history_backup)
                os.replace(staged_history, history_path)
                if history_backup.exists():
                    rollback.callback(os.replace, history_backup, old_history)
                else:
                    rollback.callback(history_path.unlink, missing_ok=True)
                if not same_history and old_history.exists():
                    os.replace(old_history, history_backup)
                    rollback.callback(os.replace, history_backup, old_history)

                os.replace(staged_graph, graph_path)
                if not same_graph:
                    rollback.callback(graph_path.unlink, missing_ok=True)
                    old_graph.unlink(missing_ok=True)
                rollback.pop_all()

    def _remove_files(self, doc_id: str) -> None:
        if self.root:
            for path in self._document_paths(doc_id):
                path.unlink(missing_ok=True)

    def _load(self, path: Path) -> None:
        graph, structure, info = parse_design(read_json(path, max_bytes=None))
        doc_id = _slug(path.stem)
        _, history = self._document_paths(path.stem)
        graph_path, history_path = self._document_paths(doc_id)
        if (doc_id in self.docs or (graph_path.exists() and not _same_file(path, graph_path))
                or (history_path.exists() and not _same_file(history, history_path))):
            doc_id = self._free_id(doc_id)
        doc = Document(doc_id, graph=graph, structure=structure, info=info)
        if history.is_file():
            try:
                doc.restore_history(read_json(history, max_bytes=None))
            except (OSError, EditError):
                pass
        if path.name != f"{doc_id}.json":
            self._move_document_files(doc, path, history)
        self.docs[doc.id] = doc
        self.active = self.active or doc.id


def place_layer(t: Graph, op: str, params: dict, inputs: list[str] | None = None, node_id: str | None = None,
                pos: list[float] | None = None, insert: bool = False, before: str | None = None) -> str:
    """The add_layer edit on graph (or block) ``t``; suggestions try it on a copy."""
    inputs = list(inputs or [])
    if before is not None:
        t.node(before)
        if inputs:
            raise GraphError("give inputs or before, not both: before takes the input of that layer")
        inputs = [e.src for e in t.edges if e.dst == before and e.port == 0]
    nid = node_id or t.new_id(op)
    t.add_node(Node(nid, op, dict(params), pos=list(pos) if pos else None))
    readers = [e for e in t.edges if inputs and e.src == inputs[0]]
    for port, src in enumerate(inputs):
        t.connect(src, nid, port)
    if before is not None:
        t.edges = [e for e in t.edges if not (e.dst == before and e.port == 0)]
        t.connect(nid, before, 0)
    elif insert and inputs and len(readers) == 1:
        t.edges = [Edge(nid, e.dst, e.port) if e is readers[0] else e for e in t.edges]
    return nid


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
