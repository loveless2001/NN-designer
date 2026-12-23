"""The local MCP server: tools a coding agent uses to build, inspect, import
and export models on the shared workspace. ``web.py`` adds the canvas to the
same app. Serve both with ``nndesigner serve`` (localhost only)."""
from __future__ import annotations

import functools
import inspect
import os
import time
from typing import Any, Literal

import anyio

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import images, service, suggest, summary
from .graph import Graph
from .hub import import_from_hub
from .lab import get_lab
from .ops import format_number, human_count
from .store import Workspace
from .templates import build_template

INSTRUCTIONS = """\
NN Designer is a local workspace for designing small neural networks. A person
may be watching the same graph on a canvas while you edit it, so explain what
you change. Shapes use 'B' for batch and 'T' for sequence length.

Start with list_templates + new_graph, or import_model with a Hugging Face link.
Sizes that follow from the input (in_features, in_channels...) are inferred:
only set real design choices. Every edit returns the new shapes and any errors.
suggest_layers(node) gives hints about a layer and what usually goes before or after
it, each already checked against the shapes, with the add_layer call to make.
Repeated structure lives in blocks: create_block, add layers with block=<name>,
then add a layer of type 'Block' with params {"block": <name>, "repeat": n}.
Repeat stacks n copies with their own weights; add "shared": true to loop one
set of weights n times instead (looped / recurrent-depth models). A repeated
block carries its first input from pass to pass and feeds any other inputs in
again on every pass (input injection). generate and attention take passes,
e.g. {"core": 8}, to run a loop more or fewer times than it trained with.
Mixture of experts: an 'Experts' layer takes the tokens and a router's scores
(a Linear with out_features = num_experts) and sends each token to its top_k
copies of a block; the moe template builds one, and routing shows where
tokens go.
Imported large models can be shrunk with resize_model before test_forward.
Graphs save themselves in the workspace after every change. To keep a design
next to code, save_graph writes its file to an absolute path; open_graph reads
one back. Deleted graphs go to the workspace's trash and can be reopened.

Language models (token input [B, T] -> logits [B, T, vocab]) run end to end:
set_tokenizer chooses how text becomes tokens, train teaches the model on a
dataset (built-in: addition, reverse, sort, sentences; or add_dataset), and
generate samples text while showing the softmax probabilities of each token.
Templates build attention from basic layers (q/k/v projections, SplitHeads,
RoPE, MatMul scores, CausalMask, Softmax, MergeHeads) so every step is visible.

Image classifiers (float image input [B, C, H, W] or flat [B, features] ->
scores [B, classes]; templates mlp, lenet5, cnn, resnet) train the same way
with train(dataset=...): digits and shapes are drawn locally; mnist,
fashion-mnist and cifar10 download once. Any dataset fits any classifier: the
pictures are converted to its channels and size. Then evaluate reports
accuracy and the mix-ups, classify shows one picture and the model's guess,
and feature_maps shows what a layer (a Conv2d, a ReLU...) responds to.
"""


def _tool_errors(fn):
    """Show our own error messages to the agent (the SDK hides unexpected ones)."""
    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def run_async(*args, **kwargs):
            try:
                return await fn(*args, **kwargs)
            except ValueError as e:
                raise ToolError(str(e)) from e
        return run_async

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ValueError as e:
            raise ToolError(str(e)) from e
        except OSError as e:  # file tools: say which file and why
            raise ToolError(f"{e.strerror or e}: {e.filename}" if e.filename else str(e)) from e
    return wrapper


def _absolute(path: str) -> str:
    if not os.path.isabs(path):
        raise ToolError(f"give an absolute path, not {path!r}: the server's working folder is not yours")
    return path


def create_server(ws: Workspace) -> MCPServer:
    # WARNING: at INFO the library logs every MCP client connecting and leaving
    mcp = MCPServer(name="nn-designer", instructions=INSTRUCTIONS, version="0.1.0", log_level="WARNING")

    def tool(fn):
        return mcp.tool()(_tool_errors(fn))

    def after_edit(message: str) -> str:
        return f"{message}\n{summary.status_line(ws.get())}"

    # ----- catalogs ------------------------------------------------------
    @tool
    def list_layers(category: str | None = None) -> str:
        """List the layer types you can add, with their parameters. Optionally
        filter by category (io, linear, conv, pool, norm, activation,
        regularization, embedding, attention, merge, shape, structure)."""
        return summary.layers_catalog(category)

    @tool
    def list_templates() -> str:
        """List built-in model templates (with presets, options and source
        papers) and Hugging Face models known to import well."""
        return summary.templates_catalog()

    # ----- documents -----------------------------------------------------
    @tool
    def new_graph(name: str | None = None, template: str | None = None, preset: str | None = None,
                  options: dict[str, Any] | None = None) -> str:
        """Create a graph and make it the active one: empty, or from a template
        (e.g. template='llama', preset='tiny', options={'n_layers': 2})."""
        if template:
            graph = build_template(template, options, preset, name)
        else:
            if preset or options:
                raise ToolError("preset and options need a template")
            graph = Graph(name or "untitled")
        doc = ws.add_document(name or graph.name, graph, author="agent")
        return summary.graph_summary(doc)

    @tool
    def import_model(source: str) -> str:
        """Import a model from a Hugging Face link or repo id (for example
        https://huggingface.co/HuggingFaceTB/SmolLM2-135M). Reads the model
        card, config.json and the safetensors headers only; no weights are
        downloaded. Known families become editable graphs checked against the
        checkpoint's parameter count; others become a read-only module tree."""
        r = import_from_hub(source)
        name = r.repo_id.split("/")[-1]
        doc = ws.add_document(name, r.graph, structure=r.tree, info=r.info(), author="agent")
        head = summary.card_text(doc.info)
        if r.graph is None:
            return summary.graph_summary(doc)
        return f"{head}\n\n{summary.graph_summary(doc)}"

    @tool
    def list_graphs() -> str:
        """List open graphs; the active one is marked with *."""
        if not ws.docs:
            return "no graphs yet: use new_graph, import_model or open_graph"
        lines = [f"workspace: {ws.root.resolve()}"] if ws.root else []
        for doc in ws.docs.values():
            mark = "*" if doc.id == ws.active else " "
            if doc.editable:
                inf = doc.inference
                lines.append(f"{mark} {doc.id}: {len(doc.graph.nodes)} layers, {human_count(inf.total_params)} "
                             f"params, {len(inf.errors)} error(s)")
            else:
                lines.append(f"{mark} {doc.id}: read-only structure view")
        return "\n".join(lines)

    @tool
    def use_graph(graph: str) -> str:
        """Make another open graph the active one."""
        return summary.graph_summary(ws.use(graph, author="agent"))

    @tool
    def rename_graph(new_name: str, graph: str | None = None) -> str:
        """Rename a graph (the active one by default). Its id and file name
        follow the new name."""
        old = ws.get(graph).id
        return f"renamed {old} -> {ws.rename_document(old, new_name, author='agent').id}"

    @tool
    def duplicate_graph(new_name: str | None = None, graph: str | None = None) -> str:
        """Copy a graph under a new name, like "save as", and make the copy
        the active graph. Useful before trying a risky change."""
        src = ws.get(graph).id
        return f"copied {src} to {ws.duplicate_document(src, new_name, author='agent').id} (now active)"

    @tool
    def delete_graph(graph: str) -> str:
        """Delete a graph, named explicitly. It moves to the workspace's trash
        folder; open_graph with the returned path brings it back."""
        path = ws.delete_document(graph, author="agent")
        return f"moved {graph} to the trash: {path}" if path else f"deleted {graph}"

    @tool
    def save_graph(path: str, graph: str | None = None) -> str:
        """Write a graph's design file (JSON) to an absolute path, for example
        next to your code. Only overwrites files NN Designer wrote. The graph
        also stays in the workspace."""
        doc = ws.get(graph)
        return f"saved {doc.id} to {ws.save_file(doc.id, _absolute(path))}"

    @tool
    def open_graph(path: str) -> str:
        """Open a design file from an absolute path (one written by save_graph,
        downloaded from the canvas, or from the trash) as a new active graph."""
        return summary.graph_summary(ws.open_file(_absolute(path), author="agent"))

    @tool
    def get_graph(graph: str | None = None, block: str | None = None, expand_blocks: bool = True) -> str:
        """Show a graph: every layer with its inputs, output shape and
        parameter count, then blocks, errors and warnings. Pass block=<name>
        to show only one block."""
        return summary.graph_summary(ws.get(graph), block, expand_blocks)

    # ----- edits ---------------------------------------------------------
    @tool
    def add_layer(op: str, params: dict[str, Any] | None = None, inputs: list[str] | None = None,
                  id: str | None = None, block: str | None = None, insert: bool = False,
                  before: str | None = None) -> str:
        """Add a layer to the active graph (or inside block=<name>). 'inputs'
        lists the layers feeding it, in port order. Example: op='Conv2d',
        params={'out_channels': 16, 'kernel_size': 3, 'padding': 1},
        inputs=['img']. See list_layers for types and parameters.
        insert=True slots it in after its first input: the one layer that
        read that input reads the new layer instead. before=<layer> puts it
        in front of that layer (give no inputs then)."""
        nid = ws.add_layer(op, params, inputs, id, block, insert=insert, before=before)
        doc = ws.get()
        g = doc.graph if block is None else doc.graph.blocks[block]
        if block is None:
            line = summary.node_line(g, nid, doc.inference.nodes.get(nid))
        else:
            line = f"  {nid} added to block {block} (shapes resolve where the block is used)"
        return after_edit(f"added:\n{line}")

    @tool
    def suggest_layers(node: str, block: str | None = None, graph: str | None = None) -> str:
        """Hints about layer `node` and what usually goes after it, in front of
        it, or into it. Each suggestion was tried on a copy of the graph and
        adds no shape error; it comes with its resulting shape and the edit
        call to make (add_layer, connect or set_params)."""
        return suggest.suggestions_text(suggest.suggest(ws.get(graph), node, block))

    @tool
    def connect(src: str, dst: str, port: int | None = None, block: str | None = None) -> str:
        """Feed the output of layer src into layer dst (next free input port
        unless port is given, which matters for Concat and multi-input blocks)."""
        ws.connect(src, dst, port, block)
        return after_edit(f"connected {src} -> {dst}")

    @tool
    def remove(target: str, block: str | None = None) -> str:
        """Remove a layer (by id, with its connections) or one connection
        ('src -> dst')."""
        ws.remove(target, block)
        return after_edit(f"removed {target}")

    @tool
    def set_params(node: str, params: dict[str, Any], block: str | None = None) -> str:
        """Change a layer's parameters; other parameters are kept. A null
        value resets that parameter to its default."""
        ws.set_params(node, params, block)
        doc = ws.get()
        line = summary.node_line(doc.graph, node, doc.inference.nodes.get(node)) if block is None else ""
        return after_edit(f"updated {node}\n{line}".rstrip())

    @tool
    def create_block(name: str, inputs: int = 1) -> str:
        """Define a reusable block (a sub-graph, like an nn.Module). It starts
        with Input layers named x (or x0, x1...); add layers into it with
        add_layer(..., block=name), then call it with add_layer('Block',
        {'block': name, 'repeat': n}, inputs=[...]); add 'shared': True to
        loop one set of weights n times instead of stacking n copies."""
        ids = ws.create_block(name, inputs)
        return after_edit(f"created block {name} with input layer(s) {', '.join(ids)}")

    @tool
    def resize_model(options: dict[str, Any], graph: str | None = None) -> str:
        """Rebuild a template-based or imported graph with new template options,
        e.g. {'n_layers': 2, 'd_model': 128, 'vocab_size': 256} to shrink an
        imported LLM until it trains on a laptop. Undo restores the original."""
        doc_id = ws.get(graph).id
        before, after = service.resize_document(ws, doc_id, options, "agent")
        return (f"resized {doc_id}: {human_count(before)} -> {human_count(after)} params\n"
                f"{summary.graph_summary(ws.get(doc_id), expand_blocks=False)}")

    @tool
    def history(action: Literal["show", "undo", "redo"] = "show", steps: int = 1) -> str:
        """Show the active graph's change log (who changed what), or undo/redo."""
        doc = ws.get()
        if action == "undo":
            n = ws.undo(steps=steps, author="agent")
            return after_edit(f"undid {n} change(s)")
        if action == "redo":
            n = ws.redo(steps=steps, author="agent")
            return after_edit(f"redid {n} change(s)")
        recent = doc.log[-30:]
        return "\n".join(f"{time.strftime('%H:%M:%S', time.localtime(c.ts))} {c.author}: {c.summary}"
                         for c in recent)

    # ----- run and export --------------------------------------------------
    @tool
    def test_forward(graph: str | None = None, batch_size: int = 2, seq_len: int = 8) -> str:
        """Build the graph as a real PyTorch model and run random inputs
        through it ('B' = batch_size, 'T' = seq_len). Confirms the design
        runs and reports output shapes, parameter count and timing, and
        checks every layer's real output against the shape the designer
        predicted for it."""
        doc = ws.get(graph)
        r = service.run_forward(doc, batch_size, seq_len)
        if r["mismatches"]:
            shapes = (f"shape check: {len(r['mismatches'])} layer(s) of {r['checked']} differ from the predicted "
                      "shapes, so the designer shows wrong shapes for them (a bug in its shape rules):\n"
                      + "\n".join(f"  - {m['text']}" for m in r["mismatches"]))
        else:
            shapes = f"shape check: all {r['checked']} layers output the shapes the designer predicted"
        return (f"ran {doc.id} on input {', '.join(str(tuple(i)) for i in r['inputs'])} in {r['ms']:.1f} ms\n"
                f"output shape(s): {', '.join(str(tuple(o)) for o in r['outputs'])}\n"
                f"parameters: {format_number(r['params'])} (designer counted {format_number(r['designer_params'])})\n"
                + shapes)

    @tool
    def export_code(graph: str | None = None, save: bool = False) -> str:
        """Export the graph as a standalone PyTorch file (nn.Module classes
        plus a runnable example). With save=true it is also written to the
        workspace's exports folder."""
        code, path = service.export_code(ws, ws.get(graph), save)
        return f"saved to {path}\n\n{code}" if path else code

    _add_lab_tools(ws, tool)
    _forbid_unknown_arguments(mcp)
    return mcp


def _pct(p: float) -> str:
    return f"{p * 100:.0f}%" if p >= 0.01 else f"{p * 100:.1f}%"


def _run_text(r: dict) -> str:
    lines = [f"{r['status']}: {r['doc']} on {r['dataset']}, step {r['step']}/{r['steps']}"
             + (f", loss {r['loss']:.3f}" if r.get("loss") is not None else "")
             + (f", validation loss {r['val_loss']:.3f}" if r.get("val_loss") is not None else "")]
    if r.get("accuracy") is not None:
        lines.append(f"validation accuracy {r['accuracy'] * 100:.1f}%")
    if r.get("images_per_sec"):
        lines.append(f"{r['images_per_sec']:,} images/s on {r['device']}, {r['elapsed']}s elapsed, "
                     f"{human_count(r['params'])} parameters")
    if r.get("tokens_per_sec"):
        lines.append(f"{r['tokens_per_sec']:,} tokens/s on {r['device']}, {r['elapsed']}s elapsed, "
                     f"{human_count(r['params'])} parameters, tokenizer {r['tokenizer']}")
    if r.get("message"):
        lines.append(r["message"])
    if r.get("warning"):
        lines.append(f"warning: {r['warning']}")
    if r.get("error"):
        lines.append(f"error: {r['error']}")
    if r.get("sample"):
        s = r["sample"]
        lines.append(f"sample at step {s['step']}: {s['prompt']!r} -> {s['text']!r}")
    return "\n".join(lines)


def _add_lab_tools(ws: Workspace, tool) -> None:
    """Tokenizer, datasets, training and generation: the stack around the graph."""
    lab = get_lab(ws)

    @tool
    async def set_tokenizer(kind: Literal["byte", "char", "bpe", "huggingface"], dataset: str | None = None,
                            vocab_size: int | None = None, repo: str | None = None, fit_model: bool = False,
                            graph: str | None = None) -> str:
        """Choose how text becomes token ids for a language-model graph.
        byte: each UTF-8 byte is a token (256). char: each character of the
        training text. bpe: byte-pair encoding, vocab_size tokens learned from
        text. huggingface: a Hub model's own tokenizer (repo; defaults to the
        imported model's). char and bpe learn from `dataset` now, or from the
        training text when training starts. fit_model=true resizes a template
        model's vocab_size to the tokenizer's size."""
        tok = await anyio.to_thread.run_sync(lambda: lab.set_tokenizer(
            graph, kind, vocab_size=vocab_size, dataset=dataset, repo=repo, fit_model=fit_model, author="agent"))
        doc = ws.get(graph)
        if tok is None:
            return f"{doc.id}: {kind} tokenizer set; it learns its vocabulary from the dataset when training starts"
        sample = lab.datasets.info(dataset)["preview"][:60] if dataset else "Hello world"
        try:
            view = lab.tokenize(doc.id, sample)
            shown = " ".join(f"{t['text']!r}" for t in view["tokens"][:24])
            return f"{doc.id}: tokenizer {tok.describe()} (model vocab {view['model_vocab']})\n{sample!r} -> {shown}"
        except ValueError as e:
            return f"{doc.id}: tokenizer {tok.describe()} ({e})"

    @tool
    def tokenize(text: str, graph: str | None = None) -> str:
        """Show how the graph's tokenizer splits text: each token's text and id."""
        r = lab.tokenize(graph, text)
        shown = " ".join(f"{t['text']!r}:{t['id']}" for t in r["tokens"][:200])
        more = f" ... (+{r['count'] - 200})" if r["count"] > 200 else ""
        return f"{r['chars']} characters -> {r['count']} tokens ({r['tokenizer']})\n{shown}{more}"

    @tool
    def list_datasets() -> str:
        """Datasets you can train on: text for language models (built-in ones
        and any you added) and pictures for image classifiers."""
        rows = ["text, for language models:"]
        rows += [f"  {d['name']}{' (built-in)' if d['builtin'] else ''}: {d['chars']:,} characters, "
                 f"{d['distinct_chars']} distinct. {d['description']} Try the prompt {d['prompt']!r}."
                 for d in lab.datasets.list()]
        rows.append("images, for classifiers:")
        for d in images.listing():
            where = ("drawn here" if d["builtin"] else "downloaded" if d["available"]
                     else f"downloads {d['download'] / 1e6:.0f} MB the first time")
            rows.append(f"  {d['name']} ({where}): {d['train']:,} training + {d['val']:,} validation images, "
                        f"{d['kind']}, {len(d['classes'])} classes ({', '.join(d['classes'])}). {d['description']}")
        return "\n".join(rows)

    @tool
    def add_dataset(name: str, text: str | None = None, path: str | None = None) -> str:
        """Add training text under a name: pass the text itself, or an absolute
        path to a UTF-8 text file. It is kept in the workspace's data folder."""
        if (text is None) == (path is None):
            raise ToolError("give either text or path")
        if path is not None:
            from pathlib import Path
            p = Path(_absolute(path))
            if not p.is_file():
                raise ToolError(f"no file at {p}")
            text = p.read_text(encoding="utf-8", errors="replace")
        name = lab.datasets.add(name, text)
        d = lab.datasets.info(name)
        return f"added dataset {name}: {d['chars']:,} characters, {d['distinct_chars']} distinct"

    @tool
    async def train(action: Literal["start", "status", "stop"] = "start", dataset: str | None = None,
                    steps: int | None = None, batch_size: int | None = None, block_size: int | None = None,
                    lr: float | None = None, weight_decay: float | None = None, warmup: int | None = None,
                    grad_clip: float | None = None, eval_every: int | None = None,
                    device: Literal["auto", "cpu", "cuda", "mps"] | None = None, seed: int | None = None,
                    fresh: bool = False, wait_seconds: int = 0, graph: str | None = None) -> str:
        """Train a graph on a dataset with cross-entropy loss and AdamW
        (warmup, then cosine decay). A language model learns next-token
        prediction on text; an image classifier learns labels of pictures
        (block_size is for language models only). It runs in the background
        and continues from the graph's saved weights (fresh=true starts over
        from random weights). Settings left out keep their last values.
        action='status' reports progress (and a text sample, or validation
        accuracy); 'stop' stops early and saves. wait_seconds (up to 600)
        waits for the run to end before answering."""
        if action == "start":
            settings = {k: v for k, v in dict(dataset=dataset, steps=steps, batch_size=batch_size,
                                              block_size=block_size, lr=lr, weight_decay=weight_decay,
                                              warmup=warmup, grad_clip=grad_clip, eval_every=eval_every,
                                              device=device, seed=seed).items() if v is not None}
            run = await anyio.to_thread.run_sync(lambda: lab.start(graph, settings, fresh, author="agent"))
        elif action == "stop":
            run = lab.stop()
            if run is None:
                return "no training run yet"
        else:
            run = lab.run
            if run is None:
                return "no training run yet: use train(action='start', dataset=...)"
        deadline = time.monotonic() + max(0, min(wait_seconds, 600))
        while run.active and time.monotonic() < deadline:
            await anyio.sleep(0.5)
        text = _run_text(run.summary(history=False))
        if action == "start" and run.active and not wait_seconds:
            text += "\nrunning in the background: check with train(action='status')"
        return text

    @tool
    async def attention(prompt: str, node: str | None = None, block: str | None = None,
                        passes: dict[str, int] | None = None, graph: str | None = None) -> str:
        """Look inside: run prompt through a language model and report where
        each attention head looks. Needs explicit attention (attention probabilities
        from a Softmax over [batch, heads, query, key]); node/block default to the
        first such Softmax (attn_weights in the Attention block of the templates).
        For every layer and head (and every pass of a looped block; passes
        changes how many): its habit (e.g. 'mostly looks at the previous
        token') and the tokens the last token attends to most."""
        def run() -> str:
            r = lab.attention(graph, node, block, prompt, passes=passes)
            node_, block_ = r["node"], r["block"]
            toks = [t["text"] for t in r["tokens"]]
            state = "trained" if r["trained"] else "UNTRAINED (random weights)"
            lines = [f"attention at {block_ + '/' if block_ else ''}{node_}, {state}, {len(toks)} tokens: "
                     + " ".join(repr(t) for t in toks)]
            if r["note"]:
                lines.append(r["note"])
            for c in r["calls"]:
                for h, (grid, pattern) in enumerate(zip(c["heads"], c["patterns"]), 1):
                    row = grid[-1]
                    top = sorted(range(len(row)), key=lambda j: -row[j])[:3]
                    last = ", ".join(f"{toks[j]!r}@{j} {_pct(row[j])}" for j in top)
                    lines.append(f"{c['label']} head {h}: {pattern}; last token looks at {last}")
            return "\n".join(lines)

        return await anyio.to_thread.run_sync(run)

    @tool
    async def routing(prompt: str, node: str | None = None, block: str | None = None,
                      passes: dict[str, int] | None = None, graph: str | None = None) -> str:
        """Look inside a mixture of experts: run prompt through a language
        model and report, for every Experts layer call, how the router spread
        the tokens (each expert's share, idle experts) and which experts each
        token went to with what weight. node/block default to the first
        Experts layer."""
        def run() -> str:
            r = lab.routing(graph, node, block, prompt, passes=passes)
            toks = [t["text"] for t in r["tokens"]]
            state = "trained" if r["trained"] else "UNTRAINED (random weights)"
            where = f"{r['block'] + '/' if r['block'] else ''}{r['node']}"
            lines = [f"routing at {where}: {r['n_experts']} experts, top {r['top_k']}, {state}, "
                     f"{len(toks)} tokens"]
            if r["note"]:
                lines.append(r["note"])
            for c in r["calls"]:
                share = " ".join(f"e{e + 1} {_pct(x)}" for e, x in enumerate(c["load"]))
                lines.append(f"{c['label']}: {c['summary']} ({share})")
                tokens = ", ".join(
                    f"{toks[t]!r}->" + "+".join(f"e{e + 1} {_pct(w)}" for e, w in zip(c["chosen"][t], c["weights"][t]))
                    for t in range(min(len(toks), 12)))
                lines.append(f"  {tokens}" + (" ..." if len(toks) > 12 else ""))
            return "\n".join(lines)

        return await anyio.to_thread.run_sync(run)

    @tool
    async def flow(prompt: str, target: int | None = None, cuts: list[list[int]] | None = None,
                   passes: dict[str, int] | None = None, graph: str | None = None) -> str:
        """Look inside: which earlier tokens does a prediction really depend on?
        An arrow is one token reading an earlier one in one layer. Cuts each
        arrow in turn and reports the share of the next-token probability that
        moves (its effect), which often disagrees with its attention weight.
        target is the token whose prediction to explain (default: the last,
        counted from 0). cuts, a list of [layer, reader, read] counted from 0,
        are cut together, with the prediction before and after. Needs explicit
        attention, like the attention tool."""
        def run() -> str:
            r = lab.flow(graph, prompt, target=target, cuts=cuts, passes=passes, effects=not cuts)
            toks = [t["text"] for t in r["tokens"]]
            name = lambda i: f"{toks[i]!r}@{i}"  # noqa: E731
            arrow = lambda c, q, k: f"{r['calls'][c]['label']}: {name(q)} reads {name(k)}"  # noqa: E731
            guess = lambda top: ", ".join(f"{t['text']!r} {_pct(t['prob'])}" for t in top[:5])  # noqa: E731
            state = "trained" if r["trained"] else "UNTRAINED (random weights)"
            lines = [f"flow, {state}, {len(toks)} tokens: " + " ".join(repr(t) for t in toks),
                     f"prediction after {name(r['target'])}: {guess(r['before'])}"]
            if r["note"]:
                lines.append(r["note"])
            if r["cuts"]:
                lines.append("cut: " + "; ".join(arrow(*c) for c in r["cuts"]))
                lines.append(f"prediction with {'it' if len(r['cuts']) == 1 else 'all of them'} cut: {guess(r['after'])}")
                return "\n".join(lines)
            few = sum(1 for c in r["calls"] for row in c["effect"] for v in row if v is not None and v >= 0.01)
            lines.append(f"cut {r['measured']} arrows one at a time: {few} move at least 1% of the prediction")
            for s in r["strongest"]:
                lines.append(f"{arrow(s['call'], s['to'], s['from'])}: moves {_pct(s['effect'])} "
                             f"(attention {_pct(s['attention'])}); cuts=[[{s['call']},{s['to']},{s['from']}]]")
            return "\n".join(lines)

        return await anyio.to_thread.run_sync(run)

    @tool
    async def kv_cache(prompt: str, new_tokens: int = 8, passes: dict[str, int] | None = None,
                       graph: str | None = None) -> str:
        """What a KV cache would hold while a language model continues prompt:
        the keys and values each layer stores per token (each pass of a looped
        block stores its own), its size as it grows, and the work it saves.
        The app's own generate keeps no cache."""
        def run() -> str:
            r = lab.kv_cache(graph, prompt, new_tokens=new_tokens, passes=passes)
            n, per, steps = r["columns"], r["values_per_token"], len(r["steps"])
            size = lambda t: f"{t * per * 2 / 1024:,.1f} KB"  # noqa: E731
            lines = [f"KV cache, {'trained' if r['trained'] else 'UNTRAINED (random weights)'}: {per:,} numbers per "
                     f"token, over {len(r['calls'])} layer runs"]
            if r["note"]:
                lines.append(r["note"])
            for c in r["calls"]:
                shared = f" shared by {c['query_heads']} query heads" if c["kv_heads"] != c["query_heads"] else ""
                lines.append(f"{c['label']}: {c['kv_heads']} key/value heads{shared} x ({c['key_dim']} + "
                             f"{c['value_dim']}) = {c['values_per_token']:,} per token")
            lines.append(f"size at 16 bits: {size(r['prompt_len'])} after the prompt ({r['prompt_len']} tokens), "
                         f"{size(n)} at {n} tokens, {size(r['context'])} at the context of {r['context']}")
            lines.append(f"tokens run through the model for {steps} new ones: {n} with a cache, "
                         f"{sum(r['prompt_len'] + s for s in range(steps))} without")
            lines.append("checked: the prompt's keys and values stayed the same while generating" if r["stable"] else
                         f"WARNING: the prompt's keys and values changed by up to {r['drift']:.1%} while generating, "
                         "so caching them would change the output")
            lines.append("continuation: " + repr(r["text"]))
            return "\n".join(lines)

        return await anyio.to_thread.run_sync(run)

    @tool
    async def evaluate(dataset: str | None = None, graph: str | None = None) -> str:
        """Check an image classifier on validation images: accuracy overall
        and per class, and which classes it mixes up (the confusion matrix).
        dataset defaults to the one it trained on."""
        def run() -> str:
            r = lab.evaluate_images(graph, dataset)
            names = r["classes"]
            state = "" if r["trained"] else "UNTRAINED (random weights): "
            lines = [f"{state}{r['summary']} ({r['dataset']})"]
            if r["note"]:
                lines.append(r["note"])
            lines.append("per class: " + ", ".join(f"{names[i]} {_pct(a)}" for i, a in enumerate(r["per_class"])
                                                    if a is not None))
            lines.append("confusion (row: true class, columns: predicted " + " ".join(names[:len(r["confusion"][0])])
                         + "):")
            lines += [f"  {names[i]:>10}: " + " ".join(f"{v:>4}" for v in row) for i, row in enumerate(r["confusion"])]
            if r["mistakes"]:
                lines.append("surest mistakes (index: true -> predicted, confidence): " + ", ".join(
                    f"{m['index']}: {names[m['label']]} -> {names[m['predicted']]} {_pct(m['prob'])}"
                    for m in r["mistakes"][:8]))
            return "\n".join(lines)

        return await anyio.to_thread.run_sync(run)

    @tool
    async def classify(index: int = 0, dataset: str | None = None, graph: str | None = None) -> str:
        """Show one validation picture (as characters) and the image
        classifier's guess: the true class and the softmax probabilities of
        the likeliest classes. index picks the picture (evaluate lists
        mistakes by index)."""
        def run() -> str:
            r = lab.classify(graph, index=index, dataset=dataset)
            data = images.load(r["dataset"])
            art = images.ascii_art(data.val_x[index])
            top = sorted(range(len(r["probs"])), key=lambda i: -r["probs"][i])[:5]
            state = "" if r["trained"] else "UNTRAINED (random weights): "
            verdict = "right" if r["predicted"] == r["label"] else "WRONG"
            lines = [f"{r['dataset']} validation image {index}: true class {r['label_name']}", art,
                     f"{state}predicted {r['predicted_name']} ({verdict}); softmax: "
                     + ", ".join(f"{r['classes'][i]} {_pct(r['probs'][i])}" for i in top)]
            if r["note"]:
                lines.append(r["note"])
            return "\n".join(lines)

        return await anyio.to_thread.run_sync(run)

    @tool
    async def feature_maps(node: str, block: str | None = None, index: int = 0, dataset: str | None = None,
                           graph: str | None = None) -> str:
        """What one layer of an image classifier outputs for a validation
        picture: for [B, C, H, W] layers, each channel's strength (mean and
        max) and the strongest channels; for flat layers, the values. Inside a
        block, every call of the block is reported. The canvas shows the maps
        as pictures."""
        def run() -> str:
            r = lab.feature_maps(graph, node, block, index=index, dataset=dataset)
            where = f"{block + '/' if block else ''}{node}"
            state = "" if r["trained"] else ", UNTRAINED (random weights)"
            lines = [f"{where} ({r['op']}) on {r['dataset']} image {index} (true {r['label_name']}, predicted "
                     f"{r['predicted_name']} {_pct(r['prob'])}){state}"]
            for c in r["calls"]:
                if c["kind"] == "maps":
                    strong = ", ".join(f"ch{i} mean {c['mean'][i]:.3g} max {c['max'][i]:.3g}" for i in c["strongest"][:5])
                    dead = f"; {c['dead']} channels are all zero for this picture" if c["dead"] else ""
                    lines.append(f"{c['label']}: {c['channels']} maps of {c['h']}x{c['w']}; strongest: {strong}{dead}")
                else:
                    vals = c["values"]
                    top = sorted(range(len(vals)), key=lambda i: -vals[i])[:5]
                    lines.append(f"{c['label']}: {c['features']} values from {c['min']:.3g} to {c['max']:.3g}; "
                                 "largest: " + ", ".join(f"#{i} {vals[i]:.3g}" for i in top))
            if r["filters"]:
                f = r["filters"]
                lines.append(f"{len(f['items'])} learned {f['k'][0]}x{f['k'][1]} filters over {f['in']} channel(s) "
                             "(shown as pictures on the canvas)")
            if r["note"]:
                lines.append(r["note"])
            return "\n".join(lines)

        return await anyio.to_thread.run_sync(run)

    @tool
    async def generate(prompt: str = "", max_new_tokens: int = 100, temperature: float = 0.8,
                       top_k: int | None = None, top_p: float | None = None, seed: int | None = None,
                       passes: dict[str, int] | None = None, graph: str | None = None) -> str:
        """Generate text with a language-model graph: tokenize the prompt, run
        the model, softmax the last position's logits, sample a token, append,
        repeat. temperature 0 always picks the likeliest token; top_k / top_p
        restrict sampling to the likeliest tokens. passes runs looped blocks
        (Block with shared on) more or fewer times than they trained with, e.g.
        {"core": 8}: more passes give a looped model more compute per token.
        Reports each new token with the probability it had and its strongest
        alternatives."""
        r = await anyio.to_thread.run_sync(lambda: lab.generate(
            graph, prompt, max_new_tokens, temperature, top_k, top_p, seed, passes=passes))
        w = r["weights"]
        state = (f"trained {w['steps']:,} steps on {w['dataset']}, validation loss {w['val_loss']}" if w
                 else "UNTRAINED: random weights, so the text is noise; train it first")
        lines = [f"{state}; tokenizer {r['tokenizer']}"]
        if r["passes"]:
            lines.append("loops: " + ", ".join(f"{k} {n} passes" for k, n in r["passes"].items()))
        if r["note"]:
            lines.append(r["note"])
        lines.append(f"{prompt!r} -> {r['text']!r}")
        lines.append("each new token, its probability, and the alternatives (softmax):")
        for i, t in enumerate(r["tokens"][:12], 1):
            alts = ", ".join(f"{a['text']!r} {_pct(a['prob'])}" for a in t["top"] if a["id"] != t["id"])[:120]
            lines.append(f"  {i}. {t['text']!r} {_pct(t['prob'])} (also {alts})")
        if len(r["tokens"]) > 12:
            lines.append(f"  ... {len(r['tokens']) - 12} more")
        return "\n".join(lines)


def _forbid_unknown_arguments(mcp: MCPServer) -> None:
    """By default a misspelled argument (node_id= for id=) is silently dropped, so
    the agent never learns the edit went differently. Reject it instead, and say
    so in each tool's schema (additionalProperties: false)."""
    for t in mcp._tool_manager.list_tools():  # no public API for this in the SDK
        model = t.fn_metadata.arg_model
        model.model_config["extra"] = "forbid"
        model.model_rebuild(force=True)
        t.parameters = model.model_json_schema(by_alias=True)
