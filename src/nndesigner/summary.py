"""Compact text views of graphs and catalogs, written for coding agents:
one line per layer with its inputs, output shape and parameter count."""
from __future__ import annotations

from .graph import Graph
from .hub import tree_text
from .ops import CATEGORY_ORDER, OPS, REQUIRED, format_number, human_count
from .shapes import Inference, NodeInfo
from .store import Document
from .templates import FEATURED_HUB_MODELS, TEMPLATES


def _fmt_params(params: dict) -> str:
    return ", ".join(f"{k}={v!r}" if isinstance(v, str) else f"{k}={v}" for k, v in params.items())


def node_line(graph: Graph, nid: str, info: NodeInfo | None) -> str:
    node = graph.nodes[nid]
    p = _fmt_params(node.params)
    op = f"{node.op}({p})" if p else node.op
    ins = graph.inputs_of(nid)
    src = f" <- {', '.join(ins)}" if ins else ""
    if info is None:
        return f"  {nid}: {op}{src}  (shape unknown: block not called yet)"
    if info.error:
        return f"  {nid}: {op}{src}  ERROR: {info.error}"
    if info.out is None:
        return f"  {nid}: {op}{src}  (waiting on an upstream error)"
    count = f"  {format_number(info.n_params)} params" if info.n_params else ""
    tie = f"  (weight shared with {info.tied_to})" if info.tied_to else ""
    return f"  {nid}: {op}{src} -> {info.out}{count}{tie}"


def _block_calls(inf: Inference, graph: Graph, root: Graph, found: dict) -> None:
    """Find, for every block, the first call's inner inference and all callers."""
    for nid, info in inf.nodes.items():
        op = graph.nodes[nid].op
        if op in ("Block", "Experts") and info.inner is not None:
            name = info.params["block"]
            entry = found.setdefault(name, {"inner": info.inner, "callers": []})
            if op == "Experts":
                entry["callers"].append(f"{nid} as {info.params['num_experts']} experts, top {info.params['top_k']}")
            else:
                rep, shared = info.params["repeat"], info.params["shared"]
                entry["callers"].append(f"{nid} looped x{rep}, shared weights" if shared
                                        else f"{nid} x{rep}" if rep > 1 else nid)
            if name in root.blocks:
                _block_calls(info.inner, root.blocks[name], root, found)


def graph_summary(doc: Document, block: str | None = None, expand_blocks: bool = True) -> str:
    if not doc.editable:
        return structure_summary(doc)
    g, inf = doc.graph, doc.inference
    calls: dict = {}
    _block_calls(inf, g, g, calls)
    if block is not None:
        if block not in g.blocks:
            return f"no block {block!r}; blocks: {', '.join(g.blocks) or 'none'}"
        return _block_text(g, block, calls)

    lines = [f"graph {doc.id!r} ({g.name})" + _source_suffix(g)]
    ins = [f"{n} {inf.nodes[n].out}" for n in inf.order if g.nodes[n].op == "Input" and inf.nodes[n].out]
    outs = [f"{o} {inf.nodes[o].out}" for o in inf.outputs if inf.nodes[o].out]
    lines.append(f"inputs: {', '.join(ins) or 'none'}   outputs: {', '.join(outs) or 'none'}")
    lines.append(f"parameters: {format_number(inf.total_params)} ({human_count(inf.total_params)})   "
                 f"errors: {len(inf.errors)}")
    lines.append("layers:")
    lines += [node_line(g, n, inf.nodes.get(n)) for n in inf.order] or ["  (empty)"]
    if g.blocks:
        lines.append("blocks:")
        for name in g.blocks:
            if expand_blocks:
                lines.append(_block_text(g, name, calls, indent="  "))
            else:
                used = calls.get(name)
                lines.append(f"  {name}: {len(g.blocks[name].nodes)} layers, "
                             f"{'used by ' + ', '.join(used['callers']) if used else 'unused'}")
    lines += _problems(inf)
    return "\n".join(lines)


def _block_text(g: Graph, name: str, calls: dict, indent: str = "") -> str:
    b = g.blocks[name]
    entry = calls.get(name)
    inner: Inference | None = entry["inner"] if entry else None
    if entry:
        head = (f"{indent}{name} (used by {', '.join(entry['callers'])}; "
                f"{format_number(inner.total_params)} params per copy)")
    else:
        head = f"{indent}{name} (not used yet, so shapes are unknown)"
    order = inner.order if inner else list(b.nodes)
    body = [indent + node_line(b, n, inner.nodes.get(n) if inner else None) for n in order]
    return "\n".join([head, *body])


def _problems(inf: Inference) -> list[str]:
    out = []
    if inf.errors:
        out.append("errors:")
        out += [f"  {e}" for e in inf.errors]
    if inf.warnings:
        out.append("warnings:")
        out += [f"  {w}" for w in inf.warnings]
    return out


def _source_suffix(g: Graph) -> str:
    src = g.meta.get("source") or {}
    if src.get("url"):
        return f" from {src['url']}"
    if src.get("template"):
        preset = f", preset {src['preset']}" if src.get("preset") else ""
        return f" from template {src['template']}{preset}"
    return ""


def status_line(doc: Document) -> str:
    inf = doc.inference
    outs = ", ".join(str(inf.nodes[o].out) for o in inf.outputs if inf.nodes[o].out) or "none"
    s = (f"{doc.id}: {len(doc.graph.nodes)} layers, {format_number(inf.total_params)} params, "
         f"output {outs}, {len(inf.errors)} error(s)")
    if inf.errors:
        s += "\n" + "\n".join(f"  {e}" for e in inf.errors[:5])
    return s


def card_text(info: dict) -> str:
    card = info.get("card") or {}
    if not card:
        return ""
    lines = [f"source: {card.get('url')}"]
    facts = [f"license {card['license']}" if card.get("license") else None,
             f"task {card['pipeline_tag']}" if card.get("pipeline_tag") else None,
             f"library {card['library']}" if card.get("library") else None,
             "gated" if card.get("gated") else None]
    facts = [f for f in facts if f]
    if facts:
        lines.append("card: " + ", ".join(facts))
    if card.get("papers"):
        lines.append("papers: " + ", ".join(card["papers"]))
    if info.get("template"):
        lines.append(f"mapped to template: {info['template']}")
    lines += [f"note: {n}" for n in info.get("notes") or []]
    return "\n".join(lines)


def structure_summary(doc: Document, max_depth: int = 6) -> str:
    head = [f"graph {doc.id!r} (read-only structure view)"]
    card = card_text(doc.info)
    if card:
        head.append(card)
    return "\n".join(head + ["module tree:", tree_text(doc.structure, max_depth)])


def layers_catalog(category: str | None = None) -> str:
    lines = []
    for cat in CATEGORY_ORDER:
        if category and cat != category:
            continue
        ops = [o for o in OPS.values() if o.category == cat]
        if not ops:
            continue
        lines.append(f"[{cat}]")
        for o in ops:
            lo, hi = o.inputs
            arity = "" if (lo, hi) == (1, 1) else f" inputs: {lo}{'+' if hi is None else '-' + str(hi) if hi != lo else ''}."
            lines.append(f"  {o.name}: {o.summary}{arity}")
            for p in o.params:
                req = "required" if p.default is REQUIRED else f"default {p.default!r}"
                choices = f", one of {list(p.choices)}" if p.choices else ""
                lines.append(f"      {p.name} ({req}{choices}): {p.doc}")
            if o.paper:
                lines.append(f"      paper: {o.paper[0]} {o.paper[1]}")
    if not lines:
        return f"no category {category!r}; categories: {', '.join(CATEGORY_ORDER)}"
    lines.append("Sizes that follow from the input (in_features, in_channels, num_features) are inferred.")
    return "\n".join(lines)


def templates_catalog() -> str:
    lines = ["templates (new_graph(template=..., preset=..., options={...})):"]
    for t in TEMPLATES.values():
        lines.append(f"  {t.id}: {t.name} - {t.description} Task: {t.task}.")
        if t.presets:
            lines.append(f"      presets: {', '.join(t.presets)}")
        lines.append("      options: " + "; ".join(f"{k}={t.defaults[k]!r} ({doc})" for k, doc in t.option_docs.items()))
        for p in t.papers:
            lines.append(f"      paper: {p['title']} {p['url']}")
    lines.append("Hugging Face models that import well (import_model(source=...)); any safetensors model "
                 "on the Hub can be imported at least as a structure view:")
    for m in FEATURED_HUB_MODELS:
        lines.append(f"  https://huggingface.co/{m['repo']}  ({m['note']})")
    return "\n".join(lines)
