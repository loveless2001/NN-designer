"""Export a graph as a readable, self-contained PyTorch file.

Layer attributes are named after node ids, so the exported model has the
same ``state_dict`` keys as ``compile.GraphModule``.
"""
from __future__ import annotations

import inspect
import re

from . import helpers
from .compile import CompileError, input_ids, live_order
from .graph import Graph
from .ops import ModuleCall, format_number, get_op, human_count
from .shapes import Inference, infer


def _camel(name: str) -> str:
    parts = [p for p in re.split(r"[^A-Za-z0-9]+|_", name) if p]
    out = "".join(p[:1].upper() + p[1:] for p in parts) or "Model"
    return out if out[0].isalpha() else "Model" + out


def _doc_text(value: object) -> str:
    """Text that is safe inside a triple-quoted docstring. Names and links can
    come from a shared design file, and must never end the docstring early."""
    return str(value).replace("\\", "\\\\").replace('"""', '\\"\\"\\"').replace("\r", " ").replace("\n", " ")


def _call(call: ModuleCall) -> str:
    args = [repr(a) for a in call.args] + [f"{k}={v!r}" for k, v in call.kwargs.items()]
    return f"{call.cls}({', '.join(args)})"


class _Emitter:
    def __init__(self, root: Graph):
        self.root = root
        self.classes: dict[tuple, tuple[str, str]] = {}  # (block, input signature) -> (class name, source)
        self.used_names = set(helpers.HELPER_CLASSES)
        self.helpers_used: set[str] = set()

    def class_name(self, base: str) -> str:
        name = _camel(base)
        if name in self.used_names:
            name += "Block"
        candidate, i = name, 2
        while candidate in self.used_names:
            candidate, i = f"{name}{i}", i + 1
        self.used_names.add(candidate)
        return candidate

    def block_class(self, block: str, inference: Inference) -> str:
        sig = (block, tuple(str(s) for nid in input_ids(self.root.blocks[block], True)
                            for s in [inference.nodes[nid].out]))
        if sig not in self.classes:
            name = self.class_name(block)
            self.classes[sig] = (name, "")  # reserve before recursing
            src = self.emit(self.root.blocks[block], inference, name, in_block=True)
            self.classes[sig] = (name, src)
        return self.classes[sig][0]

    def emit(self, graph: Graph, inf: Inference, name: str, in_block: bool) -> str:
        order = live_order(graph, inf)
        chain = next(c for c in ("x", "h", "x_", "h_") if c not in graph.nodes)
        live = set(order)
        var: dict[str, str] = {n: n for n in order if graph.nodes[n].op == "Input"}
        init: list[str] = []
        fwd: list[str] = []
        steps = [n for n in order if graph.nodes[n].op != "Input"]
        for i, nid in enumerate(steps):
            node, info = graph.nodes[nid], inf.nodes[nid]
            kind = get_op(node.op).kind
            args = [var[s] for s in graph.inputs_of(nid)]
            if kind == "identity":
                var[nid] = args[0]
                continue
            consumers = [c for c in graph.consumers(nid) if c in live]
            nxt = steps[i + 1] if i + 1 < len(steps) else None
            # Reuse the running variable only when the value is consumed once,
            # right away, and not through an alias (Output) that may live longer.
            single_use = (len(consumers) == 1 and consumers[0] == nxt
                          and get_op(graph.nodes[nxt].op).kind != "identity")
            target = chain if (single_use and nid not in inf.outputs) else nid
            if kind == "block" and target in args[1:]:  # a repeated block reads its later inputs on every pass
                target = nid
            var[nid] = target
            if kind == "module":
                if not info.module.cls.startswith("nn."):
                    self.helpers_used.add(info.module.cls)
                init.append(f"self.{nid} = {_call(info.module)}")
                fwd.append(f"{target} = self.{nid}({', '.join(args)})")
            elif kind == "block":
                cls = self.block_class(info.params["block"], info.inner)
                repeat, shared = info.params["repeat"], info.params["shared"]
                extra = "".join(f", {a}" for a in args[1:])  # fed in again on every pass
                if shared:
                    passes = _free_name(f"{nid}_passes", graph)
                    init.append(f"self.{nid} = {cls}()  # one set of weights, looped")
                    init.append(f"self.{passes} = {repeat}  # change it to run more or fewer passes")
                    if target != args[0]:
                        fwd.append(f"{target} = {args[0]}")
                    fwd.append(f"for _ in range(self.{passes}):")
                    fwd.append(f"    {target} = self.{nid}({target}{extra})")
                elif repeat == 1:
                    init.append(f"self.{nid} = {cls}()")
                    fwd.append(f"{target} = self.{nid}({', '.join(args)})")
                else:
                    init.append(f"self.{nid} = nn.ModuleList([{cls}() for _ in range({repeat})])")
                    if target != args[0]:
                        fwd.append(f"{target} = {args[0]}")
                    fwd.append(f"for block in self.{nid}:")
                    fwd.append(f"    {target} = block({target}{extra})")
            elif kind == "experts":
                cls = self.block_class(info.params["block"], info.inner)
                self.helpers_used.add("Experts")
                init.append(f"self.{nid} = Experts([{cls}() for _ in range({info.params['num_experts']})]"
                            f"{experts_options(info.params)})")
                if info.params["balance"]:
                    init.append(f"# while training, add self.{nid}.aux_loss to the loss (keeps every expert in use)")
                fwd.append(f"{target} = self.{nid}({', '.join(args)})")
            elif kind == "add":
                fwd.append(f"{target} = {' + '.join(args)}")
            elif kind == "mul":
                fwd.append(f"{target} = {' * '.join(args)}")
            elif kind == "cat":
                fwd.append(f"{target} = torch.cat([{', '.join(args)}], dim={info.params['dim']})")
        for nid in steps:
            tie = inf.nodes[nid].tied_to
            if tie:
                init.append(f"self.{nid}.weight = self.{tie}.weight  # weight tying")
        outs = [var[o] for o in inf.outputs]
        fwd.append("return " + ", ".join(outs))

        ins = input_ids(graph, in_block)
        shapes = ", ".join(f"{i}: {inf.nodes[i].out}" for i in ins)
        out_shapes = ", ".join(str(inf.nodes[o].out) for o in inf.outputs)
        lines = [f"class {name}(nn.Module):",
                 f'    """{shapes} -> {out_shapes}"""',
                 "",
                 "    def __init__(self):",
                 "        super().__init__()"]
        lines += [f"        {line}" for line in init]
        lines += ["", f"    def forward(self, {', '.join(ins)}):"]
        lines += [f"        {line}" for line in fwd]
        return "\n".join(lines)


def experts_options(p: dict) -> str:
    """The keyword arguments an Experts layer needs beyond its experts."""
    out = f", top_k={p['top_k']}"
    if not p["normalize"]:
        out += ", normalize=False"
    if p["balance"]:
        out += f", balance={p['balance']}"
    return out


def _free_name(name: str, graph: Graph) -> str:
    """``name``, or ``name_2``... if a layer already has that id."""
    out, i = name, 2
    while out in graph.nodes:
        out, i = f"{name}_{i}", i + 1
    return out


def generate_code(graph: Graph, inference: Inference | None = None, class_name: str | None = None) -> str:
    inference = inference or infer(graph)
    if not inference.ok:
        raise CompileError("fix these problems before exporting: " + "; ".join(inference.errors[:5]))
    if not inference.outputs:
        raise CompileError("the graph has no output")
    em = _Emitter(graph)
    main_name = em.class_name(class_name or graph.name)
    main_src = em.emit(graph, inference, main_name, in_block=False)

    total = inference.total_params
    header = [f'"""{_doc_text(graph.name)}: generated by NN Designer.', ""]
    for nid in input_ids(graph, False):
        header.append(f"Input  {nid}: {inference.nodes[nid].out}")
    for o in inference.outputs:
        header.append(f"Output {o}: {inference.nodes[o].out}")
    header.append(f"Parameters: {format_number(total)} ({human_count(total)})")
    source = graph.meta.get("source") or {}
    if not isinstance(source, dict):
        source = {}
    if source.get("url"):
        header.append(f"Source: {_doc_text(source['url'])}")
    elif source.get("template"):
        header.append(f"Template: {_doc_text(source['template'])}")
    papers = [p for p in graph.meta.get("papers") or [] if isinstance(p, dict)]
    if papers:
        header += ["", "Papers:"] + [f"  {_doc_text(p.get('title', ''))}: {_doc_text(p.get('url', ''))}"
                                     for p in papers]
    header.append('"""')

    imports = ["import torch", "import torch.nn as nn"]
    if em.helpers_used:
        imports.append("import torch.nn.functional as F")  # only the helper classes use F
    parts = ["\n".join(header), "\n".join(imports)]
    for helper in sorted(em.helpers_used):
        parts.append(inspect.getsource(helpers.HELPER_CLASSES[helper]).rstrip())
    parts += [src for _, src in em.classes.values()]
    parts.append(main_src)
    parts.append(_demo(graph, inference, main_name))
    return "\n\n\n".join(parts) + "\n"


def _demo(graph: Graph, inf: Inference, main_name: str) -> str:
    lines = ['if __name__ == "__main__":']
    total = inf.total_params
    if total > 300_000_000:
        lines.append(f"    # Note: {human_count(total)} parameters need about {total * 4 / 1e9:.0f} GB of RAM in float32.")
    lines.append(f"    model = {main_name}()")
    lines.append('    print(f"{sum(p.numel() for p in model.parameters()):,} parameters")')
    names = []
    for nid in input_ids(graph, False):
        spec = inf.nodes[nid].out
        shape = tuple(d if isinstance(d, int) else (2 if d == "B" else 8) for d in spec.shape)
        if spec.dtype == "long":
            vocab = [inf.nodes[c].params["num_embeddings"] for c in graph.consumers(nid)
                     if graph.nodes[c].op == "Embedding"]
            lines.append(f"    {nid} = torch.randint(0, {min(vocab) if vocab else 2}, {shape})")
        else:
            lines.append(f"    {nid} = torch.randn{shape}")
        names.append(nid)
    if len(inf.outputs) == 1:
        lines.append(f"    print(model({', '.join(names)}).shape)")
    else:
        lines.append(f"    print([o.shape for o in model({', '.join(names)})])")
    return "\n".join(lines)
