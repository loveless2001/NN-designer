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

from .graph import Graph
from .helpers import HELPER_CLASSES, Experts
from .ops import ModuleCall, get_op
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
