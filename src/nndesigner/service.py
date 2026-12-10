"""Operations shared by the MCP tools and the canvas API."""
from __future__ import annotations

import copy
import time
from pathlib import Path

from .codegen import _call, generate_code
from .compile import GraphModule, example_inputs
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
    """Build the real PyTorch model and push random inputs through it."""
    import torch

    inf = doc.inference
    if inf.total_params > FORWARD_LIMIT:
        raise EditError(f"{human_count(inf.total_params)} parameters is too large to build here; "
                        "resize the model first")
    model = GraphModule(doc.graph, inf).eval()
    xs = example_inputs(doc.graph, inf, batch_size, seq_len)
    start = time.perf_counter()
    try:
        with torch.no_grad():
            out = model(*xs)
    except RuntimeError as e:
        raise EditError(f"PyTorch error while running the model: {e}") from e
    outs = out if isinstance(out, tuple) else (out,)
    return {
        "inputs": [list(x.shape) for x in xs],
        "outputs": [list(o.shape) for o in outs],
        "ms": (time.perf_counter() - start) * 1000,
        "params": sum(p.numel() for p in model.parameters()),
        "designer_params": inf.total_params,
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
