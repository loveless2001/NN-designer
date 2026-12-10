# NN Designer

Design small neural networks visually, with a local MCP server so coding
agents (Claude Code and others) can build, inspect, import and export models
on the same workspace you are looking at.

One local process serves both: the canvas at `http://127.0.0.1:8765/` and the
MCP endpoint at `http://127.0.0.1:8765/mcp`. Edits from either side show up in
the other immediately.

## Run it

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"
.venv\Scripts\nndesigner serve --open
```

The server listens on localhost only and saves graphs to `./nnd_workspace`.
Connect Claude Code with:

```powershell
claude mcp add --transport http nn-designer http://127.0.0.1:8765/mcp
```

Without the server:

```powershell
.venv\Scripts\nndesigner templates
.venv\Scripts\nndesigner show resnet --preset cifar-mini --export resnet_mini.py
.venv\Scripts\nndesigner show https://huggingface.co/HuggingFaceTB/SmolLM2-135M
```

## Check your hardware

```powershell
.venv\Scripts\nndesigner doctor
```

Lists the GPUs the operating system reports and the devices PyTorch can
use, runs a quick correctness check and speed estimate on each, and names
the device models will run on. When the machine has a GPU that PyTorch
cannot use (most often a CPU-only PyTorch on a machine with an NVIDIA card),
it prints the command that fixes it for this environment. `--json` gives
the same report for scripts, and `--quick` skips the checks.

## The canvas

- **Palette** on the left: click a layer to add it after the selected one (it
  slots into the chain), or drag it onto the canvas.
- **Layers** show their output shape on every edge and their parameter count.
  Shape problems turn the layer red with a plain-language reason.
- **Inspector** on the right: the selected layer's settings, input and output
  shapes, the equivalent PyTorch constructor and its paper. With nothing
  selected it shows the graph: totals, problems, source, and for templates and
  imports a form to rebuild the model at another size.
- **Blocks** are reusable sub-graphs (like an `nn.Module` class). Double-click
  one to open it; the breadcrumb leads back out. A repeat count stacks copies.
- **Agent edits** arrive live: the agent's changes glow, a note says what it
  did, and the activity panel marks each change as yours or the agent's.
  "Follow agent" switches to graphs the agent creates or opens.
- **Run** builds the model in PyTorch and passes random inputs through it;
  **Export code** gives a standalone PyTorch file. Ctrl+Z / Ctrl+Y undo and
  redo, Delete removes the selection, Tidy re-lays-out the graph.
- Architectures that are not mapped to editable layers (BERT, for example)
  open as a read-only module tree.

The built canvas lives in `src/nndesigner/web/` and ships with the package, so
Node is only needed to change it:

```powershell
cd frontend
npm install
npm run build   # writes src/nndesigner/web/
npm run dev     # hot reload on :5173, API proxied to a running `nndesigner serve`
```

The canvas API accepts requests only from the server's own origin, so other
sites open in your browser cannot drive it.

## MCP tools

| Tool | What it does |
|---|---|
| `list_layers`, `list_templates` | Layer catalog (parameters, source papers) and model templates |
| `new_graph`, `import_model` | Start empty, from a template, or from a Hugging Face link |
| `list_graphs`, `use_graph`, `get_graph` | Switch between and read graphs: every layer with inputs, shape and parameter count |
| `add_layer`, `connect`, `remove`, `set_params`, `create_block` | Edit; each edit returns the new shapes and any errors |
| `resize_model` | Rebuild a template-based or imported model at another size |
| `history` | Change log (who changed what), undo, redo |
| `test_forward` | Build the real PyTorch model and run random inputs through it |
| `export_code` | Standalone, readable PyTorch file |

Edits are atomic (a failed edit changes nothing) and recorded with their
author, so the canvas can show which changes the agent made. Unknown or
misspelled arguments are rejected rather than silently ignored.

## Templates

`mlp`, `lenet5`, `cnn` (VGG-style), `resnet` (presets resnet18, resnet34,
cifar-mini), `gpt` (presets tiny-char, gpt2, gpt2-medium) and `llama`
(presets tiny, llama-3.2-1b). Each links its source papers, and the tests
check them against published parameter counts.

## Hugging Face import

`import_model("https://huggingface.co/org/model")` reads the model card,
`config.json` and the safetensors headers (tensor names and shapes via HTTP
range requests). It does not download any weights.

- Llama, Mistral, Qwen2 and GPT-2 checkpoints become editable graphs, and the
  graph's parameter count is checked against the checkpoint. SmolLM2-135M,
  GPT-2, Qwen2.5-0.5B and Llama-3.2-1B all match exactly.
- Other architectures become a read-only module tree built from tensor names,
  with repeated layers collapsed (`layer.0..11 x12`).
- Gated models need their license accepted on the Hub and a token (`HF_TOKEN`
  or `hf auth login`).

Llama-family graphs use transformers' module names, so a graph's `state_dict`
keys equal the checkpoint's minus the `model.` prefix.

## Layout

```
src/nndesigner/
  graph.py      nodes, edges, blocks (JSON)
  ops.py        layer catalog: params, shape rules, parameter counts
  shapes.py     shape inference with plain-language errors
  compile.py    graph -> torch.nn.Module
  codegen.py    graph -> readable PyTorch file
  helpers.py    SelfAttention, PositionalEmbedding (copied into exports)
  templates.py  built-in architectures
  hub.py        Hugging Face import
  store.py      workspace, undo/redo, change log, events
  summary.py    text views for agents
  service.py    operations shared by the MCP tools and the canvas API
  mcp_server.py MCP tools
  web.py        canvas: JSON API, live event stream, static files
  web/          the built canvas (from frontend/)
  doctor.py     hardware check: GPUs, PyTorch devices, fixes
  cli.py        nndesigner serve | templates | show | doctor
frontend/       React + React Flow source for the canvas
```

Tests: `.venv\Scripts\python -m pytest` (`-m "not network"` skips the live
Hugging Face test).
