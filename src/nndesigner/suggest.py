"""Hints and suggestions for one layer: what usually comes after it, what could
go in front of it, what could feed it, and advice about where it sits.

Every suggestion is a ready edit, the same add_layer, connect or set_params the
canvas, the MCP tools and the Python client send. Each one is tried first on a
copy of the graph with shape inference, and only edits that add no shape error
are offered, each with the shape it gives."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .graph import Graph, GraphError
from .ops import ParamError, TensorSpec, get_op, human_count, validate_params
from .shapes import Inference, infer
from .store import Document, EditError, place_layer

ACTIVATIONS = {"ReLU", "LeakyReLU", "GELU", "SiLU", "Tanh", "Sigmoid"}
NORMS = {"LayerNorm", "RMSNorm"}
POOLS = {"MaxPool2d", "AvgPool2d"}
ATTENTION_PARTS = {"SplitHeads", "MergeHeads", "RoPE", "RepeatKV", "MatMul", "CausalMask", "Softmax"}
# what may slot in between a layer and the layers it already feeds
INSERTS = NORMS | ACTIVATIONS | POOLS | {"BatchNorm", "Dropout", "CausalMask", "Softmax", "RoPE"}
CLASSES = 10  # every image dataset in the app has 10 classes
BYTE_VOCAB = 256  # the byte tokenizer's ids
CONTEXT = 256  # the language-model context the app trains with by default
MAX = {"after": 4, "before": 2, "input": 3, "change": 2}
MAX_SOURCES = 16  # layers tried as an input for an unconnected layer


@dataclass
class Hint:
    level: str  # tip: probably not what you want; note: good to know
    text: str


@dataclass
class Suggestion:
    kind: str  # after | before | input | change
    label: str
    why: str
    edit: dict  # the edit action, as the canvas posts it to /api/graphs/<id>/edit
    out: TensorSpec | None = None  # the new layer's output; for input and change, the layer's own
    params: int = 0  # parameters the edit adds to the model (negative: removes)
    fix: bool = False  # answers a tip or an error

    def to_json(self) -> dict:
        return {"kind": self.kind, "label": self.label, "why": self.why, "edit": self.edit,
                "out": list(self.out.shape) if self.out else None, "dtype": self.out.dtype if self.out else None,
                "params": self.params, "fix": self.fix}


def suggest(doc: Document, node_id: str, block: str | None = None) -> dict:
    """Hints and checked suggestions for layer ``node_id`` (inside ``block`` if given)."""
    view = _View(doc, block)
    view.graph.node(node_id)  # a clear error for an unknown layer
    if view.inference is None:
        hints = [Hint("note", f"Shapes inside block {block} are known once a Block layer calls it, so "
                              "suggestions start then.")]
        return _result(node_id, view.graph.nodes[node_id].op, block, None, hints, [])
    at = _Layer(view, node_id)
    hints, fixes = _hints(at)
    tried: list[Suggestion] = []
    seen: set[str] = set()
    for s in fixes + _changes(at) + _after(at) + _before(at) + _inputs(at):
        key = repr(s.edit)
        counted = sum(1 for t in tried if t.kind == s.kind)
        if key in seen or counted >= MAX[s.kind]:
            continue
        seen.add(key)
        if view.check(s, at.id, input_kind=s.kind == "input", must_fix=bool(at.info.error) and s.fix):
            tried.append(s)
    return _result(node_id, at.op, block, at.out, hints, tried)


def _result(node_id: str, op: str, block: str | None, out: TensorSpec | None, hints: list[Hint],
            suggestions: list[Suggestion]) -> dict:
    return {"node": node_id, "op": op, "block": block, "out": list(out.shape) if out else None,
            "dtype": out.dtype if out else None, "hints": [h.__dict__ for h in hints],
            "suggestions": [s.to_json() for s in suggestions]}


# ---------------------------------------------------------------------------
# the graph being looked at, and trying edits on copies of it

class _View:
    def __init__(self, doc: Document, block: str | None):
        if not doc.editable:
            raise EditError(f"{doc.id!r} is a read-only structure view")
        self.doc, self.block, self.root = doc, block, doc.graph
        if block is not None and block not in doc.graph.blocks:
            raise EditError(f"no block {block!r} in {doc.id!r}")
        self.graph = doc.graph if block is None else doc.graph.blocks[block]
        self.root_inference = doc.inference
        self.inference = self.root_inference if block is None else _block_view(self.root_inference, doc.graph, block)
        self._base = doc.graph.to_dict()

    def trial(self, edit: dict) -> tuple[Inference, Inference, str | None] | None:
        """Apply ``edit`` to a copy: the model's inference after it, this view's, and the new layer's id."""
        g = Graph.from_dict(self._base)
        t = g if self.block is None else g.blocks[self.block]
        try:
            new = None
            if edit["action"] == "add_layer":
                validate_params(get_op(edit["op"]), edit["params"])
                new = place_layer(t, edit["op"], edit["params"], edit.get("inputs"), None, None,
                                  bool(edit.get("insert")), edit.get("before"))
            elif edit["action"] == "connect":
                t.connect(edit["src"], edit["dst"], edit.get("port"))
            elif edit["action"] == "set_params":
                node = t.node(edit["node"])
                merged = {**node.params, **edit["params"]}
                validate_params(get_op(node.op), merged)
                node.params = merged
            else:
                return None
        except (GraphError, ParamError, KeyError):
            return None
        root = infer(g)
        view = root if self.block is None else _block_view(root, g, self.block)
        return (root, view, new) if view is not None else None

    def check(self, s: Suggestion, node_id: str, input_kind: bool, must_fix: bool) -> bool:
        """Try ``s``; keep it when it adds no shape error, filling in its shape and size."""
        r = self.trial(s.edit)
        if r is None:
            return False
        root, view, new = r
        if new is not None:
            info = view.nodes.get(new)
            if info is None or info.out is None:
                return False
        target = view.nodes.get(node_id)
        before_root, before_view = _ids(self.root_inference.errors), _ids(self.inference.errors)
        after_root, after_view = _ids(root.errors), _ids(view.errors)
        if input_kind:  # a layer that needs several inputs may still need one more: that error stays
            err = target.error if target else None
            if err and not err.startswith(f"{self.graph.nodes[node_id].op} needs"):
                return False
        if must_fix:
            if target is None or target.error:
                return False
            ok = len(root.errors) <= len(self.root_inference.errors)
        else:
            ok = after_root <= before_root and after_view <= before_view
        if not ok:
            return False
        s.out = view.nodes[new].out if new else (target.out if target else None)
        s.params = root.total_params - self.root_inference.total_params
        return True


def _ids(errors: list[str]) -> set[str]:
    return {e.split(":", 1)[0] for e in errors}


def _block_view(inference: Inference, root: Graph, block: str) -> Inference | None:
    """The block's inference as its first caller sees it (None when nothing calls it)."""
    from .summary import _block_calls

    calls: dict = {}
    _block_calls(inference, root, root, calls)
    return calls[block]["inner"] if block in calls else None


class _Layer:
    """One layer and its neighbourhood."""

    def __init__(self, view: _View, node_id: str):
        self.view, self.id = view, node_id
        self.g, self.inf = view.graph, view.inference
        self.node = self.g.nodes[node_id]
        self.op = self.node.op
        self.info = self.inf.nodes[node_id]
        self.out = self.info.out
        self.readers = [self.g.nodes[c].op for c in self.g.consumers(node_id)]

    def parent(self, nid: str | None = None, port: int = 0) -> str | None:
        nid = nid or self.id
        return next((e.src for e in self.g.edges if e.dst == nid and e.port == port), None)

    def out_of(self, nid: str | None) -> TensorSpec | None:
        info = self.inf.nodes.get(nid) if nid else None
        return info.out if info else None

    def op_of(self, nid: str | None) -> str | None:
        return self.g.nodes[nid].op if nid else None

    @property
    def is_output(self) -> bool:
        return self.id in self.inf.outputs or any(
            self.g.nodes[c].op == "Output" for c in self.g.consumers(self.id))

    def norm(self) -> str:
        """The normalization the model already uses (RMSNorm in Llama-style models)."""
        graphs = [self.view.root, *self.view.root.blocks.values()]
        return "RMSNorm" if any(n.op == "RMSNorm" for g in graphs for n in g.nodes.values()) else "LayerNorm"

    def vocab(self) -> int | None:
        """The vocabulary size of the model's Embedding, for a language-model head."""
        sizes = [n.params.get("num_embeddings") for n in self.view.root.nodes.values() if n.op == "Embedding"]
        return next((v for v in sizes if isinstance(v, int)), None)

    def residual_source(self) -> str | None:
        """The value from before this layer's sub-path, with the same shape, to add back
        (x in x -> LayerNorm -> attention, or in x -> norm -> Linear -> GELU -> Linear)."""
        cur = self.parent()
        for _ in range(6):
            nxt = self.parent(cur) if cur else None
            if nxt is None:
                return None
            if self.out_of(nxt) == self.out and self.op_of(nxt) not in NORMS | ACTIVATIONS | {"Dropout"}:
                return nxt
            cur = nxt
        return None

    def stream_width(self) -> int | None:
        """For a layer inside a feed-forward part, the width going into its first Linear."""
        cur: str | None = self.id
        for _ in range(4):
            cur = self.parent(cur)
            if cur is None:
                return None
            if self.op_of(cur) == "Linear":
                spec = self.inf.nodes[cur].inputs[0] if self.inf.nodes[cur].inputs else None
                return spec.shape[-1] if spec and isinstance(spec.shape[-1], int) else None
        return None


# ---------------------------------------------------------------------------
# what to suggest

def _label(op: str, p: dict) -> str:
    if op == "Linear":
        return f"Linear {p['out_features']}"
    if op == "Conv2d":
        k = p.get("kernel_size", 3)
        return f"Conv2d {p['out_channels']}, {k}×{k}"
    if op in POOLS:
        k = p["kernel_size"]
        return f"{op} {k}×{k}"
    if op == "Embedding":
        return f"Embedding {p['num_embeddings']}×{p['embedding_dim']}"
    if op == "SelfAttention":
        return f"SelfAttention, {p['n_heads']} heads"
    if op == "Dropout":
        return f"Dropout {p.get('p', 0.1)}"
    if op == "Block":
        return f"Block {p['block']}"
    return op


def _add(kind: str, at: _Layer, op: str, why: str, fix: bool = False, **params: Any) -> Suggestion:
    edit: dict[str, Any] = {"action": "add_layer", "op": op, "params": params}
    edit.update({"before": at.id} if kind == "before" else {"inputs": [at.id], "insert": True})
    return Suggestion(kind, _label(op, params), why, edit, fix=fix)


def _residual(at: _Layer, src: str, fix: bool = False) -> Suggestion:
    edit = {"action": "add_layer", "op": "Add", "params": {}, "inputs": [at.id, src], "insert": True}
    return Suggestion("after", f"Add {src}", f"adds {src} back (a residual connection), so deep stacks train well",
                      edit, fix=fix)


def _hidden(width: Any) -> int:
    """A hidden layer's width: a power of two, about half of what comes in (16 to 512)."""
    if not isinstance(width, int):
        return 64
    if width < 32:
        return width
    return max(16, min(512, 2 ** int(math.log2(width / 2))))


def _heads(width: Any) -> int:
    return next((h for h in (8, 4, 2) if isinstance(width, int) and width % h == 0 and width // h >= 16), 1)


def _after(at: _Layer) -> list[Suggestion]:
    out = at.out
    if out is None or at.op == "Output":
        return []
    s: list[Suggestion] = []

    def add(op: str, why: str, **params: Any) -> None:
        if op in at.readers or (op == at.op and op in ACTIVATIONS | NORMS | {"Dropout", "Flatten", "BatchNorm"}):
            return  # it is already there
        if at.readers and op not in INSERTS:
            return  # the model goes on from here: offer only what slots in
        s.append(_add("after", at, op, why, **params))

    op, rank, width = at.op, out.rank, out.shape[-1]
    if out.dtype == "long":
        add("Embedding", "turns each token id into a learned vector (256 ids: the byte tokenizer's)",
            num_embeddings=BYTE_VOCAB, embedding_dim=64)
        return s
    if op in ATTENTION_PARTS:
        nxt = {"SplitHeads": [("RoPE", "rotates queries and keys by position (Llama style)")],
               "MatMul": [("CausalMask", "hides later positions, so each token only sees earlier ones"),
                          ("Softmax", "turns the scores into attention weights")],
               "CausalMask": [("Softmax", "turns the scores into attention weights")]}.get(op, [])
        for o, why in nxt:
            add(o, why)
        if op == "MergeHeads":
            add("Linear", "the output projection, mixing what the heads found", out_features=width)
        return s

    if rank == 4:
        channels, h, w = out.shape[1], out.shape[2], out.shape[3]
        small = all(isinstance(d, int) and d <= 8 for d in (h, w))
        if op == "Input":
            add("Conv2d", "learns small patterns: 16 filters of 3×3 that keep the height and width",
                out_channels=16, kernel_size=3, padding=1)
            add("Flatten", "an MLP instead: lines up each picture's values for Linear layers")
        elif op == "Conv2d":
            add("BatchNorm", "keeps each channel's values in range, so training is faster and steadier")
            if "BatchNorm" not in at.readers:
                add("ReLU", "the activation, so stacked filters can learn more than one filter could")
        elif op == "BatchNorm":
            add("ReLU", "the activation, after the normalization")
        elif op in POOLS:
            add("Conv2d", "more filters on the smaller maps (channels usually double after a pool)",
                out_channels=min(2 * channels, 512) if isinstance(channels, int) else 32, kernel_size=3, padding=1)
        elif op == "AdaptiveAvgPool2d":
            add("Flatten", "turns [B, C, 1, 1] into [B, C] for the classifier")
        elif op == "Add":
            add("ReLU", "the activation after the residual Add (ResNet style)")
        if op in ACTIVATIONS | {"Concat", "Block", "Dropout"} and not small:
            add("MaxPool2d", "halves the height and width, keeping the strongest responses", kernel_size=2)
        if op in ACTIVATIONS | {"Concat", "Block", "Dropout"} and isinstance(channels, int):
            add("Conv2d", "another layer of 3×3 filters on these feature maps", out_channels=channels,
                kernel_size=3, padding=1)
        if small and op not in {"Input", "AdaptiveAvgPool2d"}:
            add("AdaptiveAvgPool2d", "averages each feature map to one number, ready for the classifier",
                output_size=1)
        if (small or op in POOLS) and op not in {"Input", "AdaptiveAvgPool2d"}:
            add("Flatten", "lines up each picture's values in one row, for the Linear classifier")
    elif rank == 2:
        if op in ("Input", "Flatten", "Concat") or op in ACTIVATIONS | {"Dropout", "Block", "Add"}:
            if op not in ("Dropout",):
                add("Linear", "a hidden layer", out_features=_hidden(width))
            add("Linear", f"the output layer: a score for each of the {CLASSES} classes", out_features=CLASSES)
        if op in ACTIVATIONS:
            add("Dropout", "randomly zeroes 10% of the values while training, against overfitting", p=0.1)
        elif op in ("Linear", "Add", "Concat") and width != CLASSES:
            add("ReLU", "the activation: without one, Linear layers in a row act as one Linear layer")
            add("BatchNorm", "keeps the values in range, so training is steadier")
        elif op == "BatchNorm":
            add("ReLU", "the activation, after the normalization")
    elif rank == 3:
        norm, vocab = at.norm(), at.vocab()
        lm_head = at.view.block is None and vocab is not None and width != vocab
        if op in ("Embedding",):
            add("PositionalEmbedding", "adds where each token sits: attention alone can't see the order",
                max_len=CONTEXT)
        if op in NORMS:
            add("SelfAttention", "lets each position gather information from the earlier ones",
                n_heads=_heads(width), causal=True)
            if isinstance(width, int):
                head = f", or the language-model head: a score for each of the {vocab} tokens" if (
                    lm_head and 4 * width == vocab) else ""
                add("Linear", f"the feed-forward part: 4× wider, then an activation and back{head}",
                    out_features=4 * width)
        if op in ("SelfAttention", "Experts") or (op == "Linear" and at.parent()
                                                             and at.op_of(at.parent()) in ACTIVATIONS | {"Multiply"}):
            src = at.residual_source()
            if src and "Add" not in at.readers:
                s.append(_residual(at, src))
        if op == "Linear":
            inp = at.info.inputs[0].shape[-1] if at.info.inputs else None
            if isinstance(inp, int) and isinstance(width, int) and width > inp:
                add("GELU", "the activation between the feed-forward layers")
        if op in ACTIVATIONS | {"Multiply"}:
            back = at.stream_width()
            if back and back != width:
                add("Linear", f"back to the model's width, {back}, so it can be added to the stream",
                    out_features=back)
        if op in ("Embedding", "PositionalEmbedding", "Add", "Block", "Experts"):
            for name, b in at.view.root.blocks.items():
                if name != at.view.block and sum(1 for n in b.nodes.values() if n.op == "Input") == 1:
                    add("Block", f"calls block {name} on these vectors", block=name)
        if op in ("Add", "Block", "Experts", "PositionalEmbedding"):
            add(norm, "normalizes each position's vector, before attention or the output")
        if op in NORMS | {"Add", "Block"} and lm_head:
            add("Linear", f"the language-model head: a score for each of the {vocab} tokens", out_features=vocab)
        if op in ("Embedding", "PositionalEmbedding", "SelfAttention") or op in ACTIVATIONS:
            add("Dropout", "randomly zeroes 10% of the values while training, against overfitting", p=0.1)
    return s


def _before(at: _Layer) -> list[Suggestion]:
    """Layers to slot in front of this one, beyond the fixes that answer a tip."""
    s: list[Suggestion] = []
    src = at.parent()
    if at.op == "SelfAttention" and src and at.op_of(src) not in NORMS:
        s.append(_add("before", at, at.norm(), "normalizes each position before attention (pre-norm)"))
    return s


def _changes(at: _Layer) -> list[Suggestion]:
    """Settings that would clear this layer's error."""
    if not at.info.error or not at.info.inputs:
        return []
    inp, p = at.info.inputs[0], at.node.params
    s: list[Suggestion] = []

    def change(params: dict, why: str) -> None:
        label = ", ".join(f"{k}={v}" for k, v in params.items())
        s.append(Suggestion("change", label, why, {"action": "set_params", "node": at.id, "params": params}, fix=True))

    if at.op in ("SelfAttention", "SplitHeads") and isinstance(inp.shape[-1], int):
        heads = _heads(inp.shape[-1])
        if heads != p.get("n_heads"):
            change({"n_heads": heads}, f"{inp.shape[-1]} values split evenly into {heads} heads")
    if at.op in POOLS and inp.rank == 4 and all(isinstance(d, int) for d in inp.shape[2:]):
        k = min(inp.shape[2], inp.shape[3])
        if k >= 1 and k != p.get("kernel_size"):
            change({"kernel_size": k}, f"fits the {inp.shape[2]}×{inp.shape[3]} maps it gets")
    return s


def _inputs(at: _Layer) -> list[Suggestion]:
    """Layers that could feed a layer still missing an input."""
    lo = get_op(at.op).inputs[0]
    edges = at.g.input_edges(at.id)
    if len(edges) >= lo or at.op == "Input":
        return []
    port = len(edges)
    s: list[Suggestion] = []
    order = [n for n in reversed(at.inf.order) if n != at.id and at.g.nodes[n].op != "Output"
             and at.out_of(n) is not None]
    order.sort(key=lambda n: bool(at.g.consumers(n)))  # loose ends first, then the latest layers
    for src in order[:MAX_SOURCES]:
        spec = at.out_of(src)
        loose = "" if at.g.consumers(src) else ", and nothing reads it yet"
        edit = {"action": "connect", "src": src, "dst": at.id, "port": port}
        s.append(Suggestion("input", src, f"{at.op_of(src)} giving {spec}{loose}", edit))
    return s


# ---------------------------------------------------------------------------
# advice about where the layer sits

def _hints(at: _Layer) -> tuple[list[Hint], list[Suggestion]]:
    hints: list[Hint] = []
    fixes: list[Suggestion] = []
    src = at.parent()
    inp = at.info.inputs[0] if at.info.inputs else None
    op = at.op

    if op == "Linear" and inp is not None and inp.rank == 4:
        size = math.prod(inp.shape[1:]) if all(isinstance(d, int) for d in inp.shape[1:]) else None
        every = f"all {size:,} values" if size else "every value"
        hints.append(Hint("tip", f"Linear only mixes the last axis of {inp}, the {inp.shape[-1]} values of each row; "
                                 f"a Flatten in front lets it use {every} of each picture."))
        fixes.append(_add("before", at, "Flatten", "lines up each picture's values in one row", fix=True))
    if op == "Linear" and src and at.op_of(src) == "Linear" and inp is not None and inp.dtype == "float":
        hints.append(Hint("tip", f"{src} and {at.id} are Linear layers with nothing between them, which works "
                                 "like a single Linear layer; an activation between them lets them learn more."))
        fixes.append(_add("before", at, "GELU" if inp.rank == 3 else "ReLU",
                          "the activation between the two Linear layers", fix=True))
    if op in ACTIVATIONS and src and at.op_of(src) in ACTIVATIONS:
        hints.append(Hint("tip", f"{at.id} comes right after another activation ({src}), which adds nothing; "
                                 "one activation between layers is enough."))
    if op == "BatchNorm" and inp is not None and inp.rank == 3:
        hints.append(Hint("tip", f"BatchNorm on {inp} treats the {inp.shape[1]} positions as channels; sequence "
                                 "models normalize each position with LayerNorm or RMSNorm instead."))
    if op == "Flatten" and inp is not None and inp.rank <= 2:
        hints.append(Hint("tip", f"Its input {inp} is already flat, so this Flatten does nothing."))
    if op == "SelfAttention" and at.out is not None and "Add" not in at.readers and not (
            at.view.block and at.id in at.inf.outputs):
        found = at.residual_source()
        hints.append(Hint("tip", "Transformers add attention's input back with an Add (a residual connection); "
                                 "a deep stack barely trains without it."))
        if found:
            fixes.append(_residual(at, found, fix=True))
    if at.view.block is None and at.is_output and not at.info.error:
        hints += _output_hints(at)
    total = at.view.root_inference.total_params if at.view.block is None else 0
    if total >= 10_000 and at.info.n_params / total >= 0.5:
        share = round(100 * at.info.n_params / total)
        hints.append(Hint("note", f"Holds {share}% of the model's {human_count(total)} parameters."))
    return hints, fixes


def _output_hints(at: _Layer) -> list[Hint]:
    """How the app sees the model, when this layer is its output."""
    from .lab import LabError, lm_info
    from .vision import image_info

    g, inf, out = at.view.root, at.view.root_inference, at.out
    if inf.errors or out is None:
        return []
    if len(inf.outputs) > 1:
        return [Hint("note", f"The model has {len(inf.outputs)} outputs ({', '.join(inf.outputs)}); the app "
                             "trains models with one.")]
    inputs = [n.id for n in g.nodes.values() if n.op == "Input"]
    tokens = len(inputs) == 1 and inf.nodes[inputs[0]].out is not None and inf.nodes[inputs[0]].out.dtype == "long"
    try:
        if tokens:
            lm, vocab = lm_info(g, inf), at.vocab()
            if vocab and out.shape[-1] < vocab:
                raise LabError("short of the vocabulary")  # a norm or block at the end, not a head yet
            text = (f"This is the model's output, a score for each of {lm.vocab} tokens at every position: "
                    "the app trains it as a language model.")
            if vocab and vocab != out.shape[-1]:
                text += f" (The Embedding knows {vocab} tokens; the app uses the first {lm.vocab} scores.)"
            return [Hint("note", text)]
        info = image_info(g, inf)
    except LabError:
        if tokens:
            vocab = at.vocab() or BYTE_VOCAB
            return [Hint("note", f"The model ends here for now, with {out}. A language model ends in "
                                 f"[B, T, vocab], one score per token: a Linear with {vocab} outputs gets there.")]
        if len(inputs) == 1 and out.rank in (3, 4):
            return [Hint("note", f"The model ends here for now, with {out}. An image classifier ends in "
                                 f"[B, {CLASSES}], one score per class: Flatten, then a Linear with {CLASSES} "
                                 "outputs gets there.")]
        return []
    if info.classes != CLASSES:
        return [Hint("note", f"If this is the last layer, it gives {info.classes} scores per picture; the image "
                             f"datasets here have {CLASSES} classes, so the output layer needs {CLASSES}.")]
    return [Hint("note", f"This is the model's output, {CLASSES} scores per picture: the app trains it as an "
                         f"image classifier with {CLASSES} classes.")]


# ---------------------------------------------------------------------------
# as text, for the MCP tool

def suggestions_text(r: dict) -> str:
    where = f" in block {r['block']}" if r["block"] else ""
    shape = str(TensorSpec(tuple(r["out"]), r["dtype"])) if r["out"] else "no shape yet"
    lines = [f"{r['node']} ({r['op']}{where}), out {shape}"]
    for h in r["hints"]:
        lines.append(f"  {h['level']}: {h['text']}")
    titles = {"after": f"add after {r['node']}", "before": f"add in front of {r['node']}",
              "input": f"connect into {r['node']}", "change": f"change {r['node']}"}
    block = f", block={r['block']!r}" if r["block"] else ""
    for kind, title in titles.items():
        items = [s for s in r["suggestions"] if s["kind"] == kind]
        if not items:
            continue
        lines.append(f"{title}:")
        for s in items:
            out = str(TensorSpec(tuple(s["out"]), s["dtype"])) if s["out"] else "?"
            size = f", {'+' if s['params'] >= 0 else ''}{s['params']:,} params" if s["params"] else ""
            lines.append(f"  - {s['label']}: {s['why']} -> {out}{size}{'  (fix)' if s['fix'] else ''}")
            lines.append(f"      {_call(s['edit'])}{block}")
    if not r["suggestions"]:
        lines.append("no suggestions: nothing that adds no shape error")
    return "\n".join(lines)


def _call(edit: dict) -> str:
    e = {k: v for k, v in edit.items() if k != "action" and v not in (None, False, [], {})}
    args = ", ".join(f"{k}={v!r}" for k, v in e.items())
    return f"{edit['action']}({args})"
