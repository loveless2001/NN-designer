"""How information moves through a language model, for one prompt.

``flow``: every arrow between two tokens (in one layer, the later token reads
the earlier one's key and value), with its attention weight and its effect:
how much the prediction changes when that one arrow is cut. The two often
disagree, so the effect is measured, never inferred from the attention.

``kv_cache``: the keys and values each layer would keep while generating, and
what each step reads from them. The lab's own generation keeps no cache (it
runs the whole text again for every token); this shows, from the model's real
keys and values, what a cache would hold.

Both need explicit attention: a Softmax over [batch, heads, query, key].
"""
from __future__ import annotations

import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import torch

from .compile import GraphModule, loop_passes
from .graph import Graph
from .lab import LabError, _call_labels, _passes_for, _sample, _weights_summary, find_attention

MAX_FLOW_TOKENS = 48
MAX_CACHE_PROMPT = 48
MAX_CACHE_NEW = 32
BATCH_TOKENS = 4096  # tokens run at once while cutting arrows
BATCH_LOGITS = 20_000_000  # and logits held at once (a large vocabulary needs smaller batches)
PASS_THROUGH = {"CausalMask", "Dropout"}


@dataclass(frozen=True)
class Site:
    """One attention computation in the graph. ``keys`` and ``values`` name the
    layer that receives them and which of its inputs they are, before RepeatKV
    copies them for grouped queries: what a cache would store."""
    block: str | None
    softmax: str
    keys: tuple[str, int] | None
    values: tuple[str, int] | None


def _stored(graph: Graph, reader: str) -> tuple[str, int]:
    """The second input of MatMul ``reader``, or RepeatKV's input when that is where it comes from."""
    src = graph.inputs_of(reader)[1]
    return (src, 0) if graph.nodes[src].op == "RepeatKV" else (reader, 1)


def _site(graph: Graph, block: str | None, softmax: str) -> Site:
    keys = values = None
    nid = softmax
    while nid == softmax or graph.nodes[nid].op in PASS_THROUGH:
        nid = graph.inputs_of(nid)[0]
    if graph.nodes[nid].op == "MatMul" and graph.nodes[nid].params.get("transpose_b"):
        keys = _stored(graph, nid)
    front = [softmax]
    while front and values is None:
        nid = front.pop()
        for c in graph.consumers(nid):
            if graph.nodes[c].op == "MatMul" and graph.inputs_of(c)[0] == nid:
                values = _stored(graph, c)
            elif graph.nodes[c].op in PASS_THROUGH:
                front.append(c)
    return Site(block, softmax, keys, values)


class _Tap:
    """Watches the attention of a model while it runs in this thread, and cuts
    arrows: ``cuts`` lists (row of the batch, call, reading token, token read)."""

    def __init__(self, model, sites: list[Site]):
        self.me = threading.get_ident()
        self.cuts: list[tuple[int, int, int, int]] = []
        self.reset()
        self.hooks: list[Any] = []
        for path, mod in model.named_modules():
            if not isinstance(mod, GraphModule):
                continue
            for site in sites:
                if mod._block == site.block and site.softmax in mod._modules:
                    self._watch(path, mod, site)

    def reset(self) -> None:
        self.calls: list[tuple[str, Site, Any]] = []  # (path, site, attention), in the order they ran
        self.stored: dict[tuple, list] = defaultdict(list)  # (path, site, "keys"/"values") -> one tensor per call
        self.count = 0

    def _watch(self, path: str, mod, site: Site) -> None:
        def cut(_m, args):
            if threading.get_ident() != self.me:  # a generation running at the same time
                return None
            call, self.count = self.count, self.count + 1
            here = [(r, q, k) for r, c, q, k in self.cuts if c == call]
            if not here:
                return None
            scores = args[0].clone()
            r, q, k = (torch.tensor(x) for x in zip(*here))
            scores[r, :, q, k] = float("-inf")
            return (scores, *args[1:])

        def keep(_m, _a, out):
            if threading.get_ident() != self.me:
                return None
            if self.cuts:  # a token left with nothing to read gets nothing, not NaN
                return out.nan_to_num(0.0)
            self.calls.append((path, site, out.detach()))
            return None

        softmax = mod._modules[site.softmax]
        self.hooks += [softmax.register_forward_pre_hook(cut), softmax.register_forward_hook(keep)]
        for what, where in (("keys", site.keys), ("values", site.values)):
            if where is not None:
                def store(_m, args, key=(path, site, what), port=where[1]):
                    if threading.get_ident() == self.me and not self.cuts:
                        self.stored[key].append(args[port].detach())
                self.hooks.append(mod._modules[where[0]].register_forward_pre_hook(store))

    def close(self) -> None:
        for h in self.hooks:
            h.remove()

    def labels(self) -> list[str]:
        """'Layer 2', 'core, pass 3'; with the Softmax's name when one block holds several."""
        several = Counter(path for path, _ in {(p, s) for p, s, _ in self.calls})
        labels: list[str] = [""] * len(self.calls)
        groups: dict[str, list[int]] = defaultdict(list)
        for i, (path, site, _) in enumerate(self.calls):
            groups[site.softmax if several[path] > 1 else ""].append(i)
        plain = _call_labels(list(dict.fromkeys(p for p, _, _ in self.calls)))
        base = dict(zip(dict.fromkeys(p for p, _, _ in self.calls), plain))
        for name, members in groups.items():
            runs, seen = Counter(self.calls[i][0] for i in members), Counter()
            for i in members:
                path = self.calls[i][0]
                seen[path] += 1
                labels[i] = base[path] + (f" {name}" if name else "") + (
                    f", pass {seen[path]}" if runs[path] > 1 else "")
        return labels


@dataclass
class _Setup:
    tok: Any
    lm: Any
    loops: list[dict]
    passes: dict[str, int]
    model: Any
    meta: dict | None
    notes: list[str]
    sites: list[Site]

    def result(self, **more: Any) -> dict:
        return {**more, "passes": {lp["id"]: self.passes.get(lp["id"], lp["passes"]) for lp in self.loops},
                "trained": self.meta is not None, "note": "; ".join(self.notes),
                "weights": _weights_summary(self.meta)}


def _setup(lab, doc_id: str | None, passes: dict | None) -> _Setup:
    doc = lab.ws.get(doc_id)
    loops, passes = _passes_for(doc, passes)
    graphs = {None: doc.graph, **doc.graph.blocks}
    sites = [_site(graphs[b], b, n) for b, n in find_attention(doc.graph, doc.inference)
             if doc.inference and graphs[b].nodes[n].params.get("dim", -1) in (-1, 3)]
    fused = any(n.op == "SelfAttention" for g in graphs.values() for n in g.nodes.values())
    if not sites:
        raise LabError("this model's attention is one fused layer, so what each token reads stays inside it; rebuild "
                       "the model with attention='explicit' (resize_model) to see it" if fused else
                       "nothing to show: this graph has no attention, a Softmax over [batch, heads, query, key]")
    tok, lm = lab.tokenizer(doc)
    with lab.ws.lock:
        model, meta, note = lab._model_for(doc, tok.checkpoint_config())
    notes = [note] if note else []
    if fused:
        notes.append("fused SelfAttention layers are not shown")
    return _Setup(tok, lm, loops, passes, model, meta, notes, sites)


def _check_causal(calls: list[tuple]) -> None:
    if any(bool((a.triu(1) != 0).any()) for _, _, a in calls):
        raise LabError("some attention reads later tokens (its causal mask is missing), so text does not flow from "
                       "left to right here and keys and values could not be cached")


def _r4(t) -> list:
    return (torch.round(t.double() * 10000) / 10000).tolist()


def flow(lab, doc_id: str | None, prompt: str = "", target: int | None = None, cuts: list | None = None,
         effects: bool = True, max_tokens: int = 24, passes: dict[str, int] | None = None,
         budget: float = 12.0) -> dict:
    """Run ``prompt`` and return, for every attention call (each layer, each
    pass of a loop), a [reader, read] grid of attention (mean over heads) and of
    ``effects``: the share of the next-token probability at token ``target``
    (default: the last) that moves when only that arrow is cut, from 0 to 1.
    None marks an arrow not measured, because ``budget`` seconds ran out.
    ``cuts``, a list of [call, reader, read], are applied together in ``after``."""
    if not 2 <= max_tokens <= MAX_FLOW_TOKENS:
        raise LabError(f"max_tokens must be between 2 and {MAX_FLOW_TOKENS}")
    s = _setup(lab, doc_id, passes)
    ids = s.tok.encode(prompt) if prompt else []
    if len(ids) < 2:
        raise LabError("give a prompt of at least two tokens")
    limit = min(max_tokens, s.lm.max_len or max_tokens)
    if len(ids) > limit:
        s.notes.append(f"showing the last {limit} tokens ({len(ids) - limit} earlier ones left out)")
        ids = ids[-limit:]
    T, V = len(ids), s.tok.vocab_size
    if target is None:
        target = T - 1
    if isinstance(target, bool) or not isinstance(target, int) or not 0 <= target < T:
        raise LabError(f"target must be a token's position, from 0 to {T - 1}")

    tap = _Tap(s.model, s.sites)
    try:
        with torch.no_grad(), loop_passes(s.passes):
            def run(cut_rows: list[list[tuple[int, int, int]]]):
                tap.reset()
                tap.cuts = [(r, *c) for r, row in enumerate(cut_rows) for c in row]
                return s.model(torch.tensor([ids] * len(cut_rows)))[:, :, :V].float().softmax(-1)

            probs = run([[]])[0]
            calls, labels = tap.calls, tap.labels()
            if not calls:
                raise LabError("the attention layers did not run for this input")
            _check_causal(calls)
            attention = [a[0].float().mean(0) for _, _, a in calls]
            base = probs[target]
            likeliest = int(base.argmax())
            chosen = _checked_cuts(cuts, len(calls), T)

            effect = [[[None] * T for _ in range(T)] for _ in calls]
            left = [[[None] * T for _ in range(T)] for _ in calls]
            measured = total = 0
            if effects:
                # Arrows into the target first, then the ones carrying the most attention. Arrows
                # into later tokens cannot reach the target: a causal model never looks ahead.
                arrows = [(c, q, k) for c in range(len(calls)) for q in range(1, target + 1) for k in range(q)]
                arrows.sort(key=lambda a: (a[1] != target, -float(attention[a[0]][a[1], a[2]])))
                total = len(arrows)
                size = max(1, min(BATCH_TOKENS // T, BATCH_LOGITS // (T * V)))
                deadline = time.monotonic() + budget
                for at in range(0, total, size):
                    if at and time.monotonic() > deadline:
                        break
                    batch = arrows[at:at + size]
                    p = run([[a] for a in batch])[:, target]
                    moved = _r4((p - base).abs().sum(-1) / 2)
                    for (c, q, k), m, lp in zip(batch, moved, _r4(p[:, likeliest])):
                        effect[c][q][k], left[c][q][k] = m, lp
                    measured += len(batch)
                if measured < total:
                    s.notes.append(f"measured {measured:,} of {total:,} arrows in {budget:.0f} s; "
                                   "a shorter prompt measures them all")
            changed = run([chosen])[0, target] if chosen else None
    finally:
        tap.close()

    pieces = [s.tok.piece(i) for i in ids]
    strongest = sorted(((effect[c][q][k], c, q, k) for c in range(len(calls)) for q in range(T) for k in range(q)
                        if (effect[c][q][k] or 0) >= 0.001), key=lambda e: (-e[0], e[1:]))[:12]
    out_calls = [{"label": lb, "attention": _r4(a), "effect": e, "left": lf}
                 for lb, a, e, lf in zip(labels, attention, effect, left)]
    return s.result(
        tokens=[{"id": i, "text": p} for i, p in zip(ids, pieces)], target=target, calls=out_calls,
        predictions=[{"id": int(p.argmax()), "text": s.tok.piece(int(p.argmax())), "prob": round(float(p.max()), 4)}
                     for p in probs],
        before=_top(s.tok, base, changed), after=_top(s.tok, changed, base) if chosen else None, cuts=[list(c) for c in chosen],
        strongest=[{"call": c, "to": q, "from": k, "effect": e, "attention": out_calls[c]["attention"][q][k],
                    "left": left[c][q][k]} for e, c, q, k in strongest],
        measured=measured, arrows=total)


def _top(tok, p, other=None, n: int = 5) -> list[dict]:
    """The likeliest tokens by ``p``. With ``other``, a second prediction to
    compare with, also the tokens likeliest there, so that both list the same ones."""
    ids = p.topk(min(n, len(p))).indices.tolist()
    if other is not None:
        more = other.topk(min(n, len(p))).indices.tolist()
        ids += sorted((i for i in more if i not in ids), key=lambda i: -float(p[i]))
    return [{"id": i, "text": tok.piece(i), "prob": round(float(p[i]), 4)} for i in ids]


def _checked_cuts(cuts: Any, n_calls: int, n_tokens: int) -> list[tuple[int, int, int]]:
    if not cuts:
        return []
    if not isinstance(cuts, list):
        raise LabError("cuts must be a list of [layer, reader, read], counted from 0")
    out = []
    for c in cuts:
        if not isinstance(c, (list, tuple)) or len(c) != 3 or any(isinstance(x, bool) or not isinstance(x, int) for x in c):
            raise LabError("each cut is three whole numbers counted from 0: [layer, reader, read]")
        call, q, k = c
        if not (0 <= call < n_calls and 0 <= k < q < n_tokens):
            raise LabError(f"no arrow {list(c)}: layers go from 0 to {n_calls - 1}, tokens from 0 to {n_tokens - 1}, "
                           "and a token reads only earlier ones")
        out.append((call, q, k))
    return list(dict.fromkeys(out))


def kv_cache(lab, doc_id: str | None, prompt: str = "", new_tokens: int = 8,
             passes: dict[str, int] | None = None) -> dict:
    """Continue ``prompt`` by the likeliest token, ``new_tokens`` times, and
    return what a KV cache would hold. Step 1 runs the prompt; every later step
    runs one token. The last new token is never run, so ``columns`` counts the
    tokens that were: the prompt plus all new tokens but the last. ``drift``
    compares the prompt's keys and values before and after generating: about 0
    means they never change, which is what makes caching them exact."""
    if isinstance(new_tokens, bool) or not isinstance(new_tokens, int) or not 2 <= new_tokens <= MAX_CACHE_NEW:
        raise LabError(f"new_tokens must be a whole number from 2 to {MAX_CACHE_NEW}")
    s = _setup(lab, doc_id, passes)
    if any(site.keys is None or site.values is None for site in s.sites):
        site = next(x for x in s.sites if x.keys is None or x.values is None)
        raise LabError(f"cannot tell the keys and values of {site.softmax!r} apart: it needs scores from a MatMul with "
                       "transpose_b (queries, keys), and a MatMul that applies it to the values")
    ids = s.tok.encode(prompt) if prompt else []
    if not ids:
        raise LabError("give a prompt of at least one token")
    limit = MAX_CACHE_PROMPT
    if s.lm.max_len:  # a table of positions: the text cannot grow past it
        new_tokens = min(new_tokens, max(2, s.lm.max_len // 2))
        limit = min(limit, s.lm.max_len - new_tokens + 1)
    if len(ids) > limit:
        s.notes.append(f"using the last {limit} tokens of the prompt ({len(ids) - limit} earlier ones left out)")
        ids = ids[-limit:]
    P = len(ids)

    record: list[dict] = []
    tap = _Tap(s.model, s.sites)
    try:
        with torch.no_grad(), loop_passes(s.passes):
            new = _sample(s.model, ids, new_tokens, P + new_tokens, "cpu", 0, None, None, None, s.tok.vocab_size,
                          record=record, top_n=1, deadline=time.time() + 20)
            if len(new) < new_tokens:
                s.notes.append(f"stopped after {len(new)} tokens: this model is slow here")
            fed = ids + new[:-1]
            tap.reset()
            s.model(torch.tensor([ids]))
            start = dict(tap.stored)
            tap.reset()
            s.model(torch.tensor([fed]))
    finally:
        tap.close()
    if not tap.calls:
        raise LabError("the attention layers did not run for this input")
    _check_causal(tap.calls)

    drift, seen, out_calls = 0.0, Counter(), []
    for (path, site, a), label in zip(tap.calls, tap.labels()):
        n = seen[path, site]
        seen[path, site] += 1
        kv = {}
        for what in ("keys", "values"):
            before, now = start[path, site, what][n], tap.stored[path, site, what][n]
            drift = max(drift, float((now[:, :, :P] - before).abs().max() / before.abs().max().clamp(min=1e-12)))
            kv[what] = now
        out_calls.append({"label": label, "attention": _r4(a[0].float().mean(0)), "query_heads": a.shape[1],
                          "kv_heads": kv["keys"].shape[1], "key_dim": kv["keys"].shape[3],
                          "value_dim": kv["values"].shape[3],
                          "values_per_token": sum(t.shape[1] * t.shape[3] for t in kv.values())})
    pieces = [s.tok.piece(i) for i in ids + new]
    return s.result(
        tokens=[{"id": i, "text": p} for i, p in zip(ids + new, pieces)], prompt_len=P, columns=len(fed), text=s.tok.decode(new),
        steps=[{"id": r["id"], "text": s.tok.piece(r["id"]), "prob": r["prob"]} for r in record],
        calls=out_calls, values_per_token=sum(c["values_per_token"] for c in out_calls), context=s.lm.context,
        drift=drift, stable=drift < 1e-3)
