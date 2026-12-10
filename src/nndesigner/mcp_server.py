"""The local MCP server: tools a coding agent uses to build, inspect, import
and export models on the shared workspace. ``web.py`` adds the canvas to the
same app. Serve both with ``nndesigner serve`` (localhost only)."""
from __future__ import annotations

import functools
import os
import time
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import service, summary
from .graph import Graph
from .hub import import_from_hub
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
Repeated structure lives in blocks: create_block, add layers with block=<name>,
then add a layer of type 'Block' with params {"block": <name>, "repeat": n}.
Imported large models can be shrunk with resize_model before test_forward.
Graphs save themselves in the workspace after every change. To keep a design
next to code, save_graph writes its file to an absolute path; open_graph reads
one back. Deleted graphs go to the workspace's trash and can be reopened.
"""


def _tool_errors(fn):
    """Show our own error messages to the agent (the SDK hides unexpected ones)."""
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
    mcp = MCPServer(name="nn-designer", instructions=INSTRUCTIONS, version="0.1.0")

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
                  id: str | None = None, block: str | None = None) -> str:
        """Add a layer to the active graph (or inside block=<name>). 'inputs'
        lists the layers feeding it, in port order. Example: op='Conv2d',
        params={'out_channels': 16, 'kernel_size': 3, 'padding': 1},
        inputs=['img']. See list_layers for types and parameters."""
        nid = ws.add_layer(op, params, inputs, id, block)
        doc = ws.get()
        g = doc.graph if block is None else doc.graph.blocks[block]
        if block is None:
            line = summary.node_line(g, nid, doc.inference.nodes.get(nid))
        else:
            line = f"  {nid} added to block {block} (shapes resolve where the block is used)"
        return after_edit(f"added:\n{line}")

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
        {'block': name, 'repeat': n}, inputs=[...])."""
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
        runs and reports output shapes, parameter count and timing."""
        doc = ws.get(graph)
        r = service.run_forward(doc, batch_size, seq_len)
        return (f"ran {doc.id} on input {', '.join(str(tuple(i)) for i in r['inputs'])} in {r['ms']:.1f} ms\n"
                f"output shape(s): {', '.join(str(tuple(o)) for o in r['outputs'])}\n"
                f"parameters: {format_number(r['params'])} (designer counted {format_number(r['designer_params'])})")

    @tool
    def export_code(graph: str | None = None, save: bool = False) -> str:
        """Export the graph as a standalone PyTorch file (nn.Module classes
        plus a runnable example). With save=true it is also written to the
        workspace's exports folder."""
        code, path = service.export_code(ws, ws.get(graph), save)
        return f"saved to {path}\n\n{code}" if path else code

    _forbid_unknown_arguments(mcp)
    return mcp


def _forbid_unknown_arguments(mcp: MCPServer) -> None:
    """By default a misspelled argument (node_id= for id=) is silently dropped, so
    the agent never learns the edit went differently. Reject it instead, and say
    so in each tool's schema (additionalProperties: false)."""
    for t in mcp._tool_manager.list_tools():  # no public API for this in the SDK
        model = t.fn_metadata.arg_model
        model.model_config["extra"] = "forbid"
        model.model_rebuild(force=True)
        t.parameters = model.model_json_schema(by_alias=True)
