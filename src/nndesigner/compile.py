"""Turn a graph into a runnable ``torch.nn.Module``.

``GraphModule`` registers each layer under its node id, so its ``state_dict``
keys match the exported code (``codegen.py``) exactly; tests rely on this to
check that the export computes the same function.
"""
from __future__ import annotations

import functools
import operator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.nn as nn

from .graph import ID_RE, Graph
from .helpers import HELPER_CLASSES, Experts
from .ops import ModuleCall, TensorSpec, get_op
from .shapes import Inference, _ancestors, infer


class CompileError(ValueError):
    pass


def make_module(call: ModuleCall) -> nn.Module:
    cls = getattr(nn, call.cls[3:]) if call.cls.startswith("nn.") else HELPER_CLASSES[call.cls]
    return cls(*call.args, **call.kwargs)


def input_ids(graph: Graph, in_block: bool) -> list[str]:
    ids = [n.id for n in graph.nodes.values() if n.op == "Input"]
    if in_block:
        ids.sort(key=lambda i: int(graph.nodes[i].params.get("index") or 0))
    return ids


def live_order(graph: Graph, inference: Inference) -> list[str]:
    live = _ancestors(graph, inference.outputs)
    return [n for n in inference.order if n in live or graph.nodes[n].op == "Input"]


_PASSES: ContextVar[dict[str, int]] = ContextVar("nndesigner_passes", default={})


@contextmanager
def loop_passes(passes: dict[str, int] | None):
    """Run looped (shared) blocks this many times instead of their ``repeat``,
    e.g. ``{"core": 8}``. A loop inside a block is named "Block/node". Applies to
    models run in this thread inside the ``with``."""
    token = _PASSES.set(dict(passes or {}))
    try:
        yield
    finally:
        _PASSES.reset(token)


_CAPTURE: ContextVar[tuple | None] = ContextVar("nndesigner_capture", default=None)


@contextmanager
def capture(block: str | None, node: str):
    """Collect what layer ``node`` (in ``block``, or the top graph for None)
    outputs while models run in this thread inside the ``with``: a list of
    (the GraphModule it ran in, the tensor), one per call."""
    found: list = []
    token = _CAPTURE.set((block or None, node, found))
    try:
        yield found
    finally:
        _CAPTURE.reset(token)


_CHECK: ContextVar["ShapeCheck | None"] = ContextVar("nndesigner_shape_check", default=None)


class ShapeCheck:
    """Compares what every layer really outputs with the shape and type that
    shape inference predicted for it (the shapes the canvas shows). Wrap a
    model run in ``with ShapeCheck() as check:``; afterwards ``check.mismatches``
    lists the layers that disagree, each once, and ``check.checked`` counts the
    layers that ran. Symbolic sizes such as B and T are taken from the inputs of
    each call, so they only have to agree with each other."""

    def __init__(self) -> None:
        self.mismatches: list[dict] = []
        self._layers: set[tuple] = set()  # (block, node) of every layer that ran
        self._reported: set[tuple] = set()
        self._token = None

    @property
    def checked(self) -> int:
        return len(self._layers)

    def __enter__(self) -> "ShapeCheck":
        self._token = _CHECK.set(self)
        return self

    def __exit__(self, *exc) -> None:
        _CHECK.reset(self._token)

    def compare(self, module: "GraphModule", nid: str, x, bound: dict) -> None:
        key = (module._block, nid)
        self._layers.add(key)
        info = module._inference.nodes[nid]
        problem = _differs(info.out, x, bound)
        if problem and key not in self._reported:  # a block runs many times; report each layer once
            self._reported.add(key)
            where = f"{module._block}/{nid}" if module._block else nid
            real = _spec_of(x)
            self.mismatches.append({
                "block": module._block, "node": nid, "op": info.op,
                "predicted": str(info.out), "real": real, "problem": problem,
                "text": f"{where} ({info.op}) gives {real} in PyTorch, but {info.out} was predicted: {problem}",
            })


def _spec_of(x) -> str:
    if not isinstance(x, torch.Tensor):
        return f"a {type(x).__name__}"
    return str(TensorSpec(tuple(x.shape), "float" if x.is_floating_point() else "long"))


def _differs(spec: TensorSpec, x, bound: dict) -> str | None:
    """How tensor ``x`` differs from ``spec``, or None. Symbolic sizes are bound
    to the first real size seen for them in ``bound``."""
    if not isinstance(x, torch.Tensor):
        return "it is not a tensor"
    if spec.dtype == "long" and x.is_floating_point():
        return "it holds float values where token ids were predicted"
    if spec.dtype == "float" and not x.is_floating_point():
        return "it holds integers where float values were predicted"
    if x.dim() != spec.rank:
        return f"it has {x.dim()} dimensions, {spec.rank} were predicted"
    for i, (want, got) in enumerate(zip(spec.shape, x.shape)):
        if isinstance(want, int):
            if want != got:
                return f"dimension {i} is {got}, {want} was predicted"
        elif isinstance(want, str) and ID_RE.match(want):
            if bound.setdefault(want, got) != got:
                return f"dimension {i} ({want}) is {got}, but {want} is {bound[want]} elsewhere"
    return None


class GraphModule(nn.Module):
    def __init__(self, graph: Graph, inference: Inference | None = None, root: Graph | None = None):
        super().__init__()
        root = root or graph
        inference = inference or infer(graph)
        if not inference.ok:
            raise CompileError("fix these problems first: " + "; ".join(inference.errors[:5]))
        if not inference.outputs:
            raise CompileError("the graph has no output")
        self._block: str | None = None  # which block this module is (None: the whole model)
        self._inference = inference  # the predicted shapes, for ShapeCheck
        self._inputs = input_ids(graph, in_block=graph is not root)
        self._outputs = list(inference.outputs)
        self._steps: list[tuple] = []
        for nid in live_order(graph, inference):
            info = inference.nodes[nid]
            kind = get_op(info.op).kind
            if kind == "input":
                continue
            repeat = 1
            if kind == "module":
                self.add_module(nid, make_module(info.module))
            elif kind == "block":
                bdef = root.blocks[info.params["block"]]
                repeat = info.params["repeat"]
                shared = info.params["shared"]
                copies = [GraphModule(bdef, info.inner, root) for _ in range(1 if shared else repeat)]
                for c in copies:
                    c._block = info.params["block"]
                self.add_module(nid, copies[0] if len(copies) == 1 else nn.ModuleList(copies))
            elif kind == "experts":
                bdef = root.blocks[info.params["block"]]
                experts = [GraphModule(bdef, info.inner, root) for _ in range(info.params["num_experts"])]
                for c in experts:
                    c._block = info.params["block"]
                self.add_module(nid, Experts(experts, info.params["top_k"], info.params["normalize"],
                                             info.params["balance"]))
            self._steps.append((nid, kind, graph.inputs_of(nid), info.params, repeat))
        self._ids = {step[0] for step in self._steps}
        for nid, *_ in self._steps:
            tie = inference.nodes[nid].tied_to
            if tie:
                getattr(self, nid).weight = getattr(self, tie).weight

    def loop_name(self, nid: str) -> str:
        """How loop_passes names this loop: its node id, or "Block/node" inside a block."""
        return nid if self._block is None else f"{self._block}/{nid}"

    def forward(self, *args):
        if len(args) != len(self._inputs):
            raise TypeError(f"expected {len(self._inputs)} input(s) ({', '.join(self._inputs)}), got {len(args)}")
        env = dict(zip(self._inputs, args))
        cap = _CAPTURE.get()
        if cap is not None and (cap[0] != self._block or cap[1] not in env and cap[1] not in self._ids):
            cap = None
        if cap is not None and cap[1] in env:
            cap[2].append((self, env[cap[1]]))
        check = _CHECK.get()
        bound: dict = {}  # symbolic sizes (B, T, ...) in this call
        if check is not None:
            for nid in self._inputs:
                check.compare(self, nid, env[nid], bound)
        for nid, kind, srcs, params, repeat in self._steps:
            ins = [env[s] for s in srcs]
            if kind in ("module", "experts"):
                env[nid] = getattr(self, nid)(*ins)
            elif kind == "block":
                mod = getattr(self, nid)
                if params["shared"]:  # a loop: the same weights, pass after pass
                    h = ins[0]
                    for _ in range(_PASSES.get().get(self.loop_name(nid), repeat)):
                        h = mod(h, *ins[1:])
                    env[nid] = h
                elif repeat == 1:
                    env[nid] = mod(*ins)
                else:
                    h = ins[0]
                    for blk in mod:  # copies in sequence; inputs after the first are fed to each
                        h = blk(h, *ins[1:])
                    env[nid] = h
            elif kind == "add":
                env[nid] = functools.reduce(operator.add, ins)
            elif kind == "mul":
                env[nid] = functools.reduce(operator.mul, ins)
            elif kind == "cat":
                env[nid] = torch.cat(ins, dim=params["dim"])
            elif kind == "identity":
                env[nid] = ins[0]
            if cap is not None and nid == cap[1]:
                cap[2].append((self, env[nid]))
            if check is not None:
                check.compare(self, nid, env[nid], bound)
        outs = [env[o] for o in self._outputs]
        return outs[0] if len(outs) == 1 else tuple(outs)


def build_model(graph: Graph) -> GraphModule:
    return GraphModule(graph, infer(graph))


def example_inputs(graph: Graph, inference: Inference, batch: int = 2, seq: int = 8) -> list[torch.Tensor]:
    """Random tensors matching the graph's inputs ('B' -> batch, 'T' -> seq)."""
    tensors = []
    for nid in input_ids(graph, in_block=False):
        spec = inference.nodes[nid].out
        shape = [d if isinstance(d, int) else (batch if d == "B" else seq) for d in spec.shape]
        if spec.dtype == "long":
            tensors.append(torch.randint(0, _vocab_for(graph, inference, nid), shape))
        else:
            tensors.append(torch.randn(shape))
    return tensors


def _vocab_for(graph: Graph, inference: Inference, input_id: str) -> int:
    sizes = [inference.nodes[c].params["num_embeddings"] for c in graph.consumers(input_id)
             if graph.nodes[c].op == "Embedding"]
    return min(sizes) if sizes else 2
