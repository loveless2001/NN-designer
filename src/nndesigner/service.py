"""Operations shared by the MCP tools and the canvas API."""
from __future__ import annotations

import copy
import time
from pathlib import Path

from .codegen import _call, generate_code
from .compile import GraphModule, ShapeCheck, example_inputs
from .ops import OPS, CATEGORY_ORDER, REQUIRED, human_count
from .shapes import Inference, NodeInfo
from .store import Document, EditError, Workspace
from .templates import FEATURED_HUB_MODELS, TEMPLATES, build_template

FORWARD_LIMIT = 300_000_000  # parameters; above this, running asks for resize_model first


def resize_document(ws: Workspace, doc_id: str | None, options: dict, author: str) -> tuple[int, int]:
    """Rebuild a template-based graph with new options. Returns (before, after) params."""
    doc = ws.get(doc_id)
    tmpl = (doc.graph.meta.get("template") if doc.editable else None) or {}
    if not tmpl:
        raise EditError("this graph was not built from a template, so it has no options to resize")
    new = build_template(tmpl["id"], {**tmpl["options"], **options}, name=doc.graph.name)
    new.meta["source"] = {**(doc.graph.meta.get("source") or {}), "resized": True}
    new.meta["papers"] = doc.graph.meta.get("papers", new.meta["papers"])
    for key, value in doc.graph.meta.items():  # tokenizer, training settings...
        if key not in ("source", "template", "papers"):
            new.meta.setdefault(key, copy.deepcopy(value))
    before = doc.inference.total_params
    changes = ", ".join(f"{k}={v!r}" for k, v in options.items())
    ws.replace_graph(doc.id, new, author, f"resize: {changes}")
    return before, ws.get(doc.id).inference.total_params


def run_forward(doc: Document, batch_size: int = 2, seq_len: int = 8) -> dict:
    """Build the real PyTorch model and push random inputs through it, checking
    that every layer outputs the shape and type the designer predicted."""
    import torch

    inf = doc.inference
    if inf.total_params > FORWARD_LIMIT:
        raise EditError(f"{human_count(inf.total_params)} parameters is too large to build here; "
                        "resize the model first")
    model = GraphModule(doc.graph, inf).eval()
    xs = example_inputs(doc.graph, inf, batch_size, seq_len)
    start = time.perf_counter()
    check = ShapeCheck()
    try:
        with torch.no_grad(), check:
            out = model(*xs)
    except RuntimeError as e:
        # a wrong shape rule upstream is the likelier cause; say so
        before = (f". Before it, {check.mismatches[0]['text']}; that is a bug in NN Designer's shape rules, "
                  "and the likely cause" if check.mismatches else "")
        raise EditError(f"PyTorch error while running the model: {e}{before}") from e
    outs = out if isinstance(out, tuple) else (out,)
    return {
        "inputs": [list(x.shape) for x in xs],
        "outputs": [list(o.shape) for o in outs],
        "ms": (time.perf_counter() - start) * 1000,
        "params": sum(p.numel() for p in model.parameters()),
        "designer_params": inf.total_params,
        "checked": check.checked,
        "mismatches": check.mismatches,
    }


def export_code(ws: Workspace, doc: Document, save: bool = False) -> tuple[str, Path | None]:
    code = generate_code(doc.graph, doc.inference)
    path = None
    if save:
        if not ws.root:
            raise EditError("this server has no workspace folder to save into")
        path = Path(ws.root) / "exports" / f"{doc.id.replace('-', '_')}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")
    return code, path


# ----- one layer, explained -----------------------------------------------

def graph_at(doc: Document, block: str | None) -> tuple:
    """The graph and inference of the root, or of a block as its first caller sees it."""
    from .summary import _block_calls

    if not doc.editable:
        raise EditError(f"{doc.id!r} is a read-only structure view")
    if not block:
        return doc.graph, doc.inference
    calls: dict = {}
    _block_calls(doc.inference, doc.graph, doc.graph, calls)
    if block not in doc.graph.blocks or block not in calls:
        raise EditError(f"no block {block!r} in use in {doc.id!r}")
    return doc.graph.blocks[block], calls[block]["inner"]


def explain_node(doc: Document, node_id: str, block: str | None = None) -> dict:
    """What a layer is in PyTorch: the lines the exported code gives it, the
    source of a custom helper layer, and each weight tensor it owns."""
    import inspect
    import textwrap

    import torch

    from . import helpers
    from .codegen import _camel, experts_options
    from .compile import make_module

    graph, inf = graph_at(doc, block)
    if node_id not in graph.nodes or node_id not in inf.nodes:
        raise EditError(f"no layer {node_id!r}")
    node, info = graph.nodes[node_id], inf.nodes[node_id]
    spec = OPS[node.op]
    args = graph.inputs_of(node_id)
    shape_in = ", ".join(str(s) for s in info.inputs)
    shape_out = str(info.out) if info.out else "?"
    flow = f"{shape_in} -> {shape_out}" if shape_in else shape_out

    init: list[str] = []
    fwd: list[str] = []
    helper = None
    weights: list[dict] = []
    if info.error:
        fwd.append(f"# does not run yet: {info.error}")
    elif spec.kind == "input":
        fwd += [f"# {node_id} arrives as {shape_out}", f"def forward(self, {node_id}):"]
    elif spec.kind == "identity":
        fwd += [f"# the model's output: {shape_out}", f"return {args[0]}"]
    elif spec.kind == "module":
        init.append(f"self.{node_id} = {_call(info.module)}")
        fwd += [f"# {flow}", f"{node_id} = self.{node_id}({', '.join(args)})"]
        cls = helpers.HELPER_CLASSES.get(info.module.cls)
        if cls is not None:
            src = textwrap.dedent(inspect.getsource(cls.forward)).strip().splitlines()
            helper = {"name": cls.__name__, "doc": inspect.getdoc(cls) or "", "source": "\n".join(src[:40])}
        with torch.device("meta"):  # shapes only: no memory, even for a huge layer
            module = make_module(info.module)
        for name, t in module.named_parameters():
            weights.append({"name": name, "shape": list(t.shape), "count": t.numel()})
        if info.tied_to:
            init += ["# weight tying: one tensor for both layers", f"self.{node_id}.weight = self.{info.tied_to}.weight"]
    elif spec.kind == "block":
        cls_name, repeat, shared = _camel(info.params["block"]), info.params["repeat"], info.params["shared"]
        extra = "".join(f", {a}" for a in args[1:])
        again = [f"    # {', '.join(args[1:])} {'is' if len(args) == 2 else 'are'} fed in again on every pass"] \
            if extra else []
        if shared:
            init += [f"# one set of weights, run {repeat} times", f"self.{node_id} = {cls_name}()",
                     f"self.{node_id}_passes = {repeat}  # can change after training"]
            fwd += [f"{node_id} = {args[0]}", f"for _ in range(self.{node_id}_passes):", *again,
                    f"    # {flow}", f"    {node_id} = self.{node_id}({node_id}{extra})"]
        elif repeat == 1:
            init.append(f"self.{node_id} = {cls_name}()")
            fwd += [f"# {flow}", f"{node_id} = self.{node_id}({', '.join(args)})"]
        else:
            init += [f"# {repeat} copies, each with its own weights",
                     f"self.{node_id} = nn.ModuleList([{cls_name}() for _ in range({repeat})])"]
            fwd += [f"{node_id} = {args[0]}", f"for block in self.{node_id}:", *again,
                    f"    # {flow}", f"    {node_id} = block({node_id}{extra})"]
    elif spec.kind == "experts":
        p = info.params
        cls_name = _camel(p["block"])
        init += [f"# {p['num_experts']} copies of {cls_name}, each with its own weights; "
                 f"each token runs {p['top_k']} of them",
                 f"self.{node_id} = Experts([{cls_name}() for _ in range({p['num_experts']})]{experts_options(p)})"]
        fwd += [f"# {args[1]}: the router's score for each expert, per token",
                f"# {flow}", f"{node_id} = self.{node_id}({', '.join(args)})"]
        if p["balance"]:
            fwd += ["# while training: loss = loss + self." + node_id + ".aux_loss"]
        src = textwrap.dedent(inspect.getsource(helpers.Experts.forward)).strip().splitlines()
        helper = {"name": "Experts", "doc": inspect.getdoc(helpers.Experts) or "", "source": "\n".join(src[:40])}
    elif spec.kind in ("add", "mul"):
        fwd += [f"# {flow}", f"{node_id} = {(' + ' if spec.kind == 'add' else ' * ').join(args)}"]
    elif spec.kind == "cat":
        fwd += [f"# {flow}", f"{node_id} = torch.cat([{', '.join(args)}], dim={info.params['dim']})"]

    code = []
    if init:
        code += ["# in __init__", *init, ""]
    if fwd:
        code += ["# in forward" if spec.kind not in ("input", "identity") else "# forward", *fwd]
    return {
        "node": node_id, "op": node.op, "block": block, "code": "\n".join(code).strip(),
        "helper": helper, "weights": weights, "params": info.n_params, "tied_to": info.tied_to,
        "inputs": [str(s) for s in info.inputs], "out": shape_out if info.out else None, "error": info.error,
        "repeat": info.params.get("repeat") if spec.kind == "block" else None,
        "shared": bool(info.params.get("shared")) if spec.kind == "block" else None,
        "block_params": info.inner.total_params if spec.kind in ("block", "experts") and info.inner else None,
        "experts": info.params.get("num_experts") if spec.kind == "experts" else None,
        "top_k": info.params.get("top_k") if spec.kind == "experts" else None,
    }


# ----- JSON views for the canvas ----------------------------------------

def _node_json(info: NodeInfo) -> dict:
    return {
        "out": list(info.out.shape) if info.out else None,
        "dtype": info.out.dtype if info.out else None,
        "inputs": [str(i) for i in info.inputs],
        "params": info.n_params,
        "error": info.error,
        "tied_to": info.tied_to,
        "torch": _call(info.module) if info.module else None,
    }


def _inference_json(inf: Inference) -> dict:
    return {
        "total_params": inf.total_params,
        "outputs": inf.outputs,
        "errors": inf.errors,
        "warnings": inf.warnings,
        "nodes": {n: _node_json(i) for n, i in inf.nodes.items()},
    }


def document_json(ws: Workspace, doc: Document) -> dict:
    from .summary import _block_calls

    d = doc.to_dict()
    d["editable"] = doc.editable
    d["active"] = ws.active == doc.id
    d["can_undo"] = bool(doc.undo_stack)
    d["can_redo"] = bool(doc.redo_stack)
    d["log"] = [{"author": c.author, "summary": c.summary, "ts": c.ts} for c in doc.log[-100:]]
    if doc.editable:
        inf = doc.inference
        d["inference"] = _inference_json(inf)
        calls: dict = {}
        _block_calls(inf, doc.graph, doc.graph, calls)
        d["blocks_inference"] = {name: {"callers": c["callers"], **_inference_json(c["inner"])}
                                 for name, c in calls.items()}
    return d


def state_json(ws: Workspace) -> dict:
    graphs = []
    for doc in ws.docs.values():
        entry = {"id": doc.id, "editable": doc.editable}
        if doc.editable:
            entry.update(name=doc.graph.name, params=doc.inference.total_params, errors=len(doc.inference.errors))
        else:
            entry.update(name=doc.id, params=(doc.structure or {}).get("params", 0), errors=0)
        graphs.append(entry)
    return {"active": ws.active, "graphs": graphs, "workspace": str(ws.root.resolve()) if ws.root else None}


def catalog_json() -> dict:
    ops = []
    for o in OPS.values():
        ops.append({
            "name": o.name, "category": o.category, "summary": o.summary, "kind": o.kind,
            "inputs": [o.inputs[0], o.inputs[1]],
            "paper": {"title": o.paper[0], "url": o.paper[1]} if o.paper else None,
            "params": [{"name": p.name, "kind": p.kind, "doc": p.doc, "choices": list(p.choices),
                        "required": p.default is REQUIRED,
                        "default": None if p.default is REQUIRED else p.default}
                       for p in o.params],
        })
    templates = [{"id": t.id, "name": t.name, "task": t.task, "description": t.description,
                  "defaults": t.defaults, "option_docs": t.option_docs, "presets": list(t.presets),
                  "papers": t.papers} for t in TEMPLATES.values()]
    return {"categories": CATEGORY_ORDER, "ops": ops, "templates": templates, "featured": FEATURED_HUB_MODELS}
