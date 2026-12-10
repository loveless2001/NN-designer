"""Graph data model: layers (nodes), connections (edges) and reusable blocks.

A graph is plain data and serializes to JSON. It knows nothing about shapes or
PyTorch; see ``shapes.py`` for inference and ``compile.py`` / ``codegen.py`` for
turning it into a model.

Blocks are named sub-graphs stored on the root graph (``graph.blocks``). A node
with ``op="Block"`` and ``params={"block": name, "repeat": n}`` calls one; with
``"shared": True`` it loops one set of weights n times instead of stacking n
copies. Inside a block, ``Input`` nodes receive the caller's inputs in ``index``
order. Loops are calls, never edges, so the graph itself stays acyclic.
"""
from __future__ import annotations

import copy
import keyword
import re
from dataclasses import dataclass, field
from typing import Any

ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Names the generated code uses itself, plus nn.Module attributes that a
# submodule of the same name would clash with.
RESERVED_IDS = {
    "self", "torch", "nn", "F", "math", "super", "block", "model",
    "apply", "bfloat16", "buffers", "children", "compile", "cpu", "cuda", "double", "eval",
    "extra_repr", "float", "forward", "get_buffer", "get_parameter", "get_submodule", "half",
    "load_state_dict", "modules", "named_buffers", "named_children", "named_modules",
    "named_parameters", "parameters", "register_buffer", "register_module", "register_parameter",
    "requires_grad_", "share_memory", "state_dict", "to", "to_empty", "train", "training", "type",
    "zero_grad", "ipu", "xpu", "mtia",
}


class GraphError(ValueError):
    """An edit that would make the graph structurally invalid."""


def check_id(node_id: str) -> None:
    if not isinstance(node_id, str) or not ID_RE.match(node_id):
        raise GraphError(
            f"invalid id {node_id!r}: use letters, digits and underscores, not starting with a digit"
        )
    if keyword.iskeyword(node_id) or node_id in RESERVED_IDS:
        raise GraphError(f"id {node_id!r} is reserved, pick another name")


def _load_metadata(raw_meta: Any) -> dict:
    if not isinstance(raw_meta, dict):
        return {}
    meta = copy.deepcopy(raw_meta)
    if "papers" in meta:
        papers = meta["papers"]
        meta["papers"] = [
            paper for paper in (papers if isinstance(papers, list) else [])
            if isinstance(paper, dict) and isinstance(paper.get("title"), str) and isinstance(paper.get("url"), str)
        ]
    source = meta.get("source")
    if isinstance(source, dict):
        for key in ("template", "preset", "url"):
            if source.get(key) is not None and not isinstance(source[key], str):
                del source[key]
    else:
        meta.pop("source", None)
    template = meta.get("template")
    if not (isinstance(template, dict) and isinstance(template.get("id"), str)
            and isinstance(template.get("options"), dict)):
        meta.pop("template", None)
    return meta


@dataclass
class Node:
    id: str
    op: str
    params: dict[str, Any] = field(default_factory=dict)
    label: str | None = None
    pos: list[float] | None = None

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"id": self.id, "op": self.op, "params": copy.deepcopy(self.params)}
        if self.label:
            d["label"] = self.label
        if self.pos is not None:
            d["pos"] = list(self.pos)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Node":
        # Files can come from anywhere: check the types, not just the keys.
        if not isinstance(d.get("op"), str):
            raise GraphError(f"node {d.get('id')!r} has no layer type")
        params = d.get("params") or {}
        if not isinstance(params, dict):
            raise GraphError(f"node {d.get('id')!r}: params must be an object")
        pos = d.get("pos")
        ok_pos = isinstance(pos, (list, tuple)) and len(pos) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in pos)
        label = d.get("label")
        return cls(
            id=d["id"], op=d["op"], params=dict(params),
            label=label if isinstance(label, str) else None,
            pos=[float(pos[0]), float(pos[1])] if ok_pos else None,
        )


@dataclass
class Edge:
    src: str
    dst: str
    port: int = 0

    def to_dict(self) -> dict:
        return {"src": self.src, "dst": self.dst, "port": self.port}

    @classmethod
    def from_dict(cls, d: dict) -> "Edge":
        return cls(src=d["src"], dst=d["dst"], port=int(d.get("port", 0)))


@dataclass
class Graph:
    name: str = "untitled"
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    blocks: dict[str, "Graph"] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    # ----- queries -------------------------------------------------------
    def node(self, node_id: str) -> Node:
        try:
            return self.nodes[node_id]
        except KeyError:
            raise GraphError(f"no node {node_id!r} in {self.name!r}") from None

    def input_edges(self, node_id: str) -> list[Edge]:
        return sorted((e for e in self.edges if e.dst == node_id), key=lambda e: e.port)

    def inputs_of(self, node_id: str) -> list[str]:
        return [e.src for e in self.input_edges(node_id)]

    def consumers(self, node_id: str) -> list[str]:
        return [e.dst for e in self.edges if e.src == node_id]

    def topo_order(self) -> list[str]:
        """Topological order that follows insertion order wherever it can."""
        order_index = {nid: i for i, nid in enumerate(self.nodes)}
        indeg = {nid: 0 for nid in self.nodes}
        for e in self.edges:
            indeg[e.dst] += 1
        ready = sorted((n for n, d in indeg.items() if d == 0), key=order_index.get)
        out: list[str] = []
        while ready:
            nid = ready.pop(0)
            out.append(nid)
            for e in self.edges:
                if e.src == nid:
                    indeg[e.dst] -= 1
                    if indeg[e.dst] == 0:
                        ready.append(e.dst)
                        ready.sort(key=order_index.get)
        if len(out) != len(self.nodes):
            stuck = [n for n in self.nodes if n not in out]
            raise GraphError(f"graph has a cycle through: {', '.join(stuck)}")
        return out

    def new_id(self, prefix: str) -> str:
        base = re.sub(r"[^A-Za-z0-9_]", "_", prefix).lower() or "node"
        i = 1
        while f"{base}{i}" in self.nodes:
            i += 1
        return f"{base}{i}"

    # ----- edits ---------------------------------------------------------
    def add_node(self, node: Node) -> Node:
        check_id(node.id)
        if node.id in self.nodes:
            raise GraphError(f"a node named {node.id!r} already exists")
        self.nodes[node.id] = node
        return node

    def remove_node(self, node_id: str) -> None:
        self.node(node_id)
        del self.nodes[node_id]
        self.edges = [e for e in self.edges if e.src != node_id and e.dst != node_id]

    def connect(self, src: str, dst: str, port: int | None = None) -> Edge:
        self.node(src)
        self.node(dst)
        if src == dst:
            raise GraphError("a layer cannot feed itself")
        taken = {e.port for e in self.edges if e.dst == dst}
        if port is None:
            port = 0
            while port in taken:
                port += 1
        elif port in taken:
            occupant = next(e.src for e in self.edges if e.dst == dst and e.port == port)
            raise GraphError(f"input {port} of {dst!r} is already fed by {occupant!r}; remove that edge first")
        if self._reaches(dst, src):
            raise GraphError(f"connecting {src} -> {dst} would create a cycle")
        edge = Edge(src, dst, port)
        self.edges.append(edge)
        return edge

    def disconnect(self, src: str, dst: str) -> None:
        before = len(self.edges)
        self.edges = [e for e in self.edges if not (e.src == src and e.dst == dst)]
        if len(self.edges) == before:
            raise GraphError(f"no connection {src} -> {dst}")

    def _reaches(self, start: str, target: str) -> bool:
        stack, seen = [start], set()
        while stack:
            n = stack.pop()
            if n == target:
                return True
            if n in seen:
                continue
            seen.add(n)
            stack.extend(self.consumers(n))
        return False

    # ----- serialization -------------------------------------------------
    def to_dict(self) -> dict:
        d: dict[str, Any] = {
            "name": self.name,
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.edges],
        }
        if self.blocks:
            d["blocks"] = {k: b.to_dict() for k, b in self.blocks.items()}
        if self.meta:
            d["meta"] = copy.deepcopy(self.meta)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Graph":
        g = cls(name=str(d.get("name") or "untitled"), meta=_load_metadata(d.get("meta")))
        for nd in d.get("nodes", []):
            g.add_node(Node.from_dict(nd))
        for ed in d.get("edges", []):
            e = Edge.from_dict(ed)
            g.connect(e.src, e.dst, e.port)
        for name, bd in (d.get("blocks") or {}).items():
            check_id(name)
            g.blocks[name] = cls.from_dict(bd)
        return g

    def copy(self) -> "Graph":
        return Graph.from_dict(self.to_dict())
