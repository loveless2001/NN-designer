# NN Designer

Design small neural networks visually, with a local MCP server so coding
agents (Claude Code and others) can build, inspect, import and export models
on the same workspace you are looking at.

Language models get their whole stack, not just the layers: text goes through
a tokenizer into the graph, its logits go through softmax and sampling back to
text, and the same graph trains on your CPU or GPU with its loss drawn live.
Image classifiers train too, on digits and shapes drawn locally or on MNIST,
Fashion-MNIST and CIFAR-10. You can then see the model's mistakes, which
classes it mixes up, what each layer responds to, and its guess for a digit
you draw.

One local process serves both: the canvas at `http://127.0.0.1:8765/` and the
MCP endpoint at `http://127.0.0.1:8765/mcp`. Edits from either side show up in
the other immediately.

## Run it

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"
.venv\Scripts\nndesigner serve --open
```

The server listens on localhost only. Connect Claude Code with:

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

On Windows you can also train on the GPU from WSL, if PyTorch with CUDA is
installed there. Run the server inside WSL, and open the canvas from Windows
at `http://127.0.0.1:8765/` as usual (WSL forwards localhost):

```bash
python3 -m venv --system-site-packages ~/venvs/nndesigner   # reuses WSL's CUDA PyTorch
~/venvs/nndesigner/bin/pip install -e /mnt/d/repo/NN-designer
~/venvs/nndesigner/bin/nndesigner serve
```

## Saving and opening

Every change is saved as it happens. `--workspace <folder>` takes precedence
over `$NNDESIGNER_WORKSPACE`. By default, the server reopens an existing
`./nnd_workspace` and uses `~/NNDesigner` otherwise.
Restart the server and your graphs, undo history and activity log are all
still there.

```
NNDesigner/
  graphs/<id>.json    the design files (one per graph)
  history/<id>.json   undo/redo and change log, kept apart from the design
  trash/              deleted graphs (and their weights), restorable
  exports/            PyTorch files written by export_code
  weights/<id>.safetensors  trained tensors and metadata (steps, dataset, loss)
  data/<name>.txt     training text you added
```

Weights follow their graph when it is renamed, duplicated, deleted or
restored. They are saved as safetensors, which holds only numbers, so a
weights file cannot run code. Weights saved by earlier versions (`.pt`) load
only on a PyTorch that reads them safely (2.10–2.13 or 2.15 and later; older
releases can run code hidden in such a file). On other versions the canvas
marks them unusable and training starts again from random weights; once new
weights are saved, the old files move to the trash.

A design file is plain JSON (`"format": "nndesigner", "version": 1`) that you
can commit next to your code or send to someone. Use the **⋯** menu next to the
graph picker to rename, duplicate, download or delete a graph, and **Open** (or
drop a `.json` onto the window) to open one. Deleting moves the graph to the
trash with its history, and the note that follows has an Undo button. Files
from a newer version of NN Designer, and JSON that isn't a design, are refused
with a reason. Opening a design file never runs code from it.

## The canvas

- **Palette** on the left: click a layer to add it after the selected one (it
  slots into the chain), or drag it onto the canvas.
- **Layers** show their output shape on every edge and their parameter count.
  Shape problems turn the layer red with a plain-language reason.
- **Inspector** on the right: the selected layer's settings, input and output
  shapes, the equivalent PyTorch constructor and its paper. With nothing
  selected it shows the graph: totals, problems, source, and for templates and
  imports a form to rebuild the model at another size.
- **Suggestions**: under the selected layer, what usually comes next (after a
  Conv2d: BatchNorm, then ReLU; after a pool: more filters, or Flatten and the
  classifier), what could go in front of it, and for a layer with nothing
  feeding it, which layers could. Each one was tried on a copy of the graph
  first, so it adds no shape error; it shows the shape it gives and the
  parameters it adds. Click one to make it: the new layer is selected, with its
  own suggestions, so a model can be built click by click. Hints point out
  likely mistakes, each with its fix when there is one: a Linear on
  `[B, C, H, W]` (Flatten first), two Linears with no activation between them,
  attention without a residual Add, BatchNorm on a sequence, a setting that
  causes an error (attention heads that don't divide the width). On the last
  layer they say whether the app will train the model as a language model or
  an image classifier, and if not, what's still missing.
- **Info cards**: click a layer to see what it does, its shapes, the PyTorch
  code for it (the same lines "Export code" writes), its weights and, for the
  custom layers, the code they run. Dragging never opens one; Escape or a click
  on the canvas closes it. The tokenizer, sampling and training cards show
  their code with your model's real numbers.
- **Blocks** are reusable sub-graphs (like an `nn.Module` class). Double-click
  one to open it; the breadcrumb leads back out. A repeat count stacks copies,
  each with its own weights (badge `×4`).
- **Loops**: turn on `shared` and a block runs one set of weights again and
  again (badge `↻ 4`, drawn dashed), for looped and recurrent-depth models
  such as Universal Transformers. The first input is carried from pass to pass;
  any other input is fed in again on every pass (input injection), and its
  edge is labeled "every pass". The graph itself never has a cycle: a loop is
  a block called several times.
- **Experts** (mixture of experts): an `Experts` layer holds copies of a block,
  each with its own weights, and takes the tokens plus a router's scores (a
  `Linear` with one output per expert). Each token runs only its `top_k`
  experts, and their outputs are added, weighted by the router. The badge
  reads "2 of 8"; double-click opens the expert. An expert must treat each
  token on its own (it sees only the tokens routed to it), so layers that look
  across tokens are refused inside one. While training, a load-balancing loss
  (`balance`) keeps the router from sending everything to a few experts.
- **Agent edits** arrive live: the agent's changes glow, a note says what it
  did, and the activity panel marks each change as yours or the agent's.
  "Follow agent" switches to graphs the agent creates or opens.
- **Run** builds the model in PyTorch and passes random inputs through it,
  checking that every layer, inside blocks too, outputs the shape and type
  the canvas shows. The canvas works shapes out with its own rules, so this
  catches a rule that disagrees with PyTorch. **Export code** gives a
  standalone PyTorch file. Ctrl+Z / Ctrl+Y undo and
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

## Language models: tokenizer to softmax, and training

A graph is a language model when it takes token ids `[B, T]` and returns
logits `[B, T, vocab]`, like the `gpt` and `llama` templates and imported
Llama, Qwen2 and GPT-2 models. The canvas then draws the stack around it: a
**Tokenizer** card above the input, and **Softmax · sampling** and
**Cross-entropy · AdamW** cards below the logits. Click one to open it.

- **Tokenizer.** `byte` (256 tokens, nothing to learn), `char` (every
  character of the training text), `bpe` (byte-pair encoding, learned from a
  dataset as GPT and Llama do) or `huggingface` (a Hub model's own
  `tokenizer.json`). It can resize a template's vocabulary to match. Type in
  *Try it* to see the text split into tokens and their ids.
- **Train.** Next-token prediction on a dataset with AdamW, warmup then a
  cosine schedule, and gradient clipping. You can stop it and continue later.
  Training and validation loss are drawn as it runs, with a sample of
  generated text at every evaluation. One run at a time, in a background
  thread, on `auto` / `cpu` / `cuda` / `mps`. Built-in datasets are generated
  locally, nothing is downloaded: `addition` (`37+45=82`), `reverse`, `sort`
  and `sentences` (a small English grammar). **Add your own text** to train on
  anything else. Before training, the lab checks that no prediction depends
  on later tokens (a missing attention mask would let the model copy the
  answer), then every position learns to predict its next token. After a
  graph edit, compatible layers keep their weights. Changing the tokenizer
  starts again from random weights, since every token id means something
  else.
- **Generate.** The prompt is tokenized and the model runs on it. Softmax turns
  the last position's logits into probabilities and one token is sampled
  (temperature, top-k), then this repeats. Each output token shows how likely
  it was. Click one to see the probabilities of the tokens it was chosen from.
  For a looped model, a slider runs the loop more or fewer times than it
  trained with, to see whether extra passes (more compute per token) help.

A tiny Llama (850K parameters) trains at about 17K tokens/s on a laptop CPU.
In 300 steps (40 s) it learns to write grammatical sentences.

Attention is built from basic layers by default (`attention: "explicit"`):
q/k/v projections, `SplitHeads`, `RoPE`, `RepeatKV` (grouped-query
attention), `MatMul` (scores = q·kᵀ/√d), `CausalMask`, `Softmax`, `MatMul`
with v, `MergeHeads` and the output projection. Double-click into the decoder
layer, then into its attention block, to see or change any step. The weights
have the same names as the single `SelfAttention` layer (`attention: "fused"`),
so a model trained one way loads the other way.

Click `attn_weights` (the `Softmax` in the attention block) to see a heatmap of
where each token looks, for a prompt you type: one grid per layer and head,
each row a token and its attention over the tokens before it. Each head gets a
short description of its habit, such as "looks for '+'" or "mostly looks at the
previous token", and "See all heads" puts them side by side. In a small model
trained on `addition`, heads of the first layer learn to find the `+` and the
line break, and at the `=` heads of the last layer look back at the digits
being added. In a looped model the heatmap has one grid per pass ("core,
pass 3"), and the same slider changes how many passes it shows.

**Flow · KV cache** (on the graph's side panel and in the Generate tab) shows a
prompt moving through the whole model: tokens left to right, layers bottom to
top, and an arrow wherever a token reads an earlier one.

- **What the prediction depends on.** Each arrow is cut on its own, and its
  thickness is the share of the next-token probability that moves. That is
  measured because attention doesn't tell you: in a small adder, an arrow with
  71% of the attention changed nothing when cut, while one with 29% moved a
  quarter of the prediction. Switch to attention to compare, click arrows to
  cut them together and see the prediction before and after, or click another
  token's prediction to explain that one. Two arrows that carry the same
  information can each look unimportant until both are cut. It uses up to 24
  tokens, the end of a longer prompt.
- **KV cache.** Steps through generation: which keys and values each layer
  computes, which it reads back, how large the cache grows, and how many tokens
  it saves running. Grouped-query attention stores fewer of them, and every pass
  of a loop stores its own. It also checks on your model that the prompt's keys
  and values stay the same while the text grows. This shows what a cache would
  hold: Generate itself keeps none and runs the whole text for every token.

Both need `attention: "explicit"`, like the heatmap.

Click an `Experts` layer to see its routing for a prompt: a grid of tokens by
experts, shaded by the router's probability, with the experts each token was
sent to outlined, and bars on top for each expert's share of the tokens. It
names the busiest expert and any expert that got no tokens, the sign of a
router that has collapsed.

## Image classifiers: pictures to predictions

A graph is an image classifier when it takes one float input of pictures
`[B, C, H, W]` (or `[B, features]`, flattened) and returns one score per
class `[B, classes]`, like the `mlp`, `lenet5`, `cnn` and `resnet` templates.
The canvas draws an **Images** card above the input, and **Softmax ·
prediction** and **Cross-entropy · AdamW** cards below the scores. The side
panel gets three tabs:

- **Data.** Eight pictures of each class, how many there are, and how they
  reach the model: pixels scaled to 0–1, normalized to mean 0 and standard
  deviation 1. Any dataset fits any classifier: gray pictures are repeated
  over 3 channels for a color model (or color ones turned gray), resized to
  its input, and flattened for an MLP; the panel says which.
- **Train.** Cross-entropy against the true labels, AdamW, warmup and cosine
  decay, as for language models. Loss and accuracy are drawn as it runs.
  Accuracy is checked on 2,000 validation pictures the model never trains on.
- **Predict.** Accuracy, the validation pictures the model got wrong (the
  surest mistakes first), and a confusion matrix of which classes it mixes
  up. Click a picture to see the probability of every class, or draw one on
  the pad.

Click a layer to see its **feature maps** for the chosen picture: one small
image per channel (brighter means a larger value), or a row of values for a
flat layer. A first `Conv2d` also shows its learned filters, as gray-scale
weights or tiny color pictures. Inside a block, each call of the block gets
its own maps.

Datasets:

| Name | Pictures | Classes | Source |
|---|---|---|---|
| `digits` | 12,000 + 2,000, 28×28 gray | 0–9 | Drawn here: handwriting-style strokes with random slant, size, thickness and wobble |
| `shapes` | 10,000 + 2,000, 32×32 color | circle, ring, triangle, square, hexagon, star, cross, crescent, half disc, bar | Drawn here, in random colors, sizes and angles |
| `mnist` | 60,000 + 10,000, 28×28 gray | 0–9 | Downloads 12 MB once |
| `fashion-mnist` | 60,000 + 10,000, 28×28 gray | 10 kinds of clothing | Downloads 31 MB once |
| `cifar10` | 50,000 + 10,000, 32×32 color | airplane, car, bird... | Downloads 170 MB once |

Downloads go to `~/.cache/nndesigner/datasets` (or `$NNDESIGNER_DATA`) and are
read as raw bytes (MNIST's IDX files, CIFAR-10's binary version), never
unpickled. On a laptop CPU, LeNet-5 with ReLU learns `digits` to 98% in 600
steps (13 s) and an MLP to 97%. On `shapes` the VGG-style `cnn` reaches 87%
in 500 steps, mostly mixing up circles and hexagons, while an MLP stays near
37%: a fair demonstration of what convolutions are for.

## MCP tools

| Tool | What it does |
|---|---|
| `list_layers`, `list_templates` | Layer catalog (parameters, source papers) and model templates |
| `new_graph`, `import_model` | Start empty, from a template, or from a Hugging Face link |
| `list_graphs`, `use_graph`, `get_graph` | Switch between and read graphs: every layer with inputs, shape and parameter count |
| `rename_graph`, `duplicate_graph`, `delete_graph` | Manage graphs; deleted ones go to the workspace trash |
| `save_graph`, `open_graph` | Write a design file to, or open one from, an absolute path (for example in your repo) |
| `add_layer`, `connect`, `remove`, `set_params`, `create_block` | Edit; each edit returns the new shapes and any errors. `add_layer` takes `insert=True` to slot a layer into a chain, or `before=<layer>` to put it in front of one |
| `suggest_layers` | Hints about a layer and what usually goes after it, in front of it or into it, each checked against the shapes and given with the edit call to make |
| `resize_model` | Rebuild a template-based or imported model at another size |
| `history` | Change log (who changed what), undo, redo |
| `test_forward` | Build the real PyTorch model, run random inputs through it, and check every layer's output against its predicted shape |
| `export_code` | Standalone, readable PyTorch file |
| `set_tokenizer`, `tokenize` | Choose the tokenizer (byte, char, bpe, huggingface) and see how it splits text |
| `list_datasets`, `add_dataset` | Text and picture datasets, or add text (inline or from an absolute path) |
| `train` | Start, check or stop training; can wait for it and report loss, speed, and a sample or the accuracy |
| `generate` | Sample text, with each token's probability and the alternatives it beat; `passes` runs loops more or fewer times |
| `attention` | Run a prompt and report where each layer's heads look (per pass of a loop), and what each head tends to do |
| `flow` | Cut each arrow between tokens and report which ones the prediction depends on; or cut several and compare the prediction |
| `kv_cache` | What a KV cache would hold per layer while generating, its size, and the work it saves |
| `routing` | Run a prompt through a mixture of experts and report each expert's share of the tokens and where each token went |
| `evaluate` | An image classifier's accuracy, per class, the confusion matrix and its surest mistakes |
| `classify` | One validation picture (drawn in characters), its true class and the model's probabilities |
| `feature_maps` | What a layer outputs for a picture: each channel's strength, or the values of a flat layer |

Edits are atomic (a failed edit changes nothing) and recorded with their
author, so the canvas can show which changes the agent made. Unknown or
misspelled arguments are rejected rather than silently ignored.

## Python

Use a design in your own code, with no app running:

```python
import nndesigner as nd

d = nd.template("llama", d_model=128, n_layers=4)   # or nd.load("adder.json")
print(d)                     # every layer with its shape and parameter count
model = d.module()           # a plain torch.nn.Module
model(*d.example_inputs())   # random inputs of the right shapes
d.save("my_llama.json")      # open it in the canvas later
```

Or drive the running app from a script or notebook. Edits, training and
generation happen in the app and show live on the canvas, marked "Python"
in the activity panel:

```python
app = nd.connect()                         # http://127.0.0.1:8765
g = app.create("adder", "llama", d_model=64, n_layers=2)
g.set_tokenizer("char", dataset="addition", fit_model=True)
g.train(dataset="addition", steps=500)     # prints progress; Ctrl-C stops it
print(g.generate("37+45=", 4, temperature=0))
att = g.attention("37+45=")["weights"]     # tensor [layers, heads, query, key]
g.flow("37+45=")["effect"]                 # tensor [layers, reader, read]: what cutting each arrow moves
g.kv_cache("37+45=")["values_per_token"]   # numbers a KV cache would store per token
g.generate("37+45=", 4, passes={"core": 8})   # a looped model, run 8 times per token
g.routing("37+45=")["probs"]               # a mixture of experts: tensor [layers, tokens, experts]
model = g.module()                         # the trained model, to use in your own code

c = app.create("reader", "lenet5", activation="ReLU", pooling="MaxPool2d")
c.train(dataset="digits", steps=600)       # an image classifier
c.evaluate()["confusion"]                  # tensor [true class, predicted]
c.classify(pixels=my_28x28_tensor)         # its guess for your own picture, values 0-1
c.feature_maps("c1", index=0)["calls"][0]["maps"]   # tensor [channels, H, W]
g.show()                                   # switch the canvas to this graph

s = c.suggest("c1")                        # hints, and layers to add, each checked against the shapes
c.apply(s["suggestions"][0])               # make one: returns the new layer's id
```

The client uses the canvas's own local API (`/api/...`), which may still
change between versions.

## Templates

`mlp`, `lenet5`, `cnn` (VGG-style), `resnet` (presets resnet18, resnet34,
cifar-mini), `gpt` (presets tiny-char, gpt2, gpt2-medium), `llama`
(presets tiny, llama-3.2-1b), `moe` (presets tiny, mixtral-8x7b) and `looped`.
Each links its source papers, and the tests check them against published
parameter counts.

`moe` is a Llama model whose MLP is a mixture of experts, as in Mixtral: a
router picks `top_k` of `n_experts` SwiGLU experts for every token, and
`shared_expert` adds one that every token runs (DeepSeekMoE, Qwen2-MoE). Its
tiny default holds 2.6M parameters, of which each token uses about 0.8M. The
`mixtral-8x7b` preset has Mixtral's published 46,702,792,704, and Mixtral
checkpoints on the Hub import to this template.

`looped` is a recurrent-depth transformer built from Llama layers: a prelude
reads the tokens, one shared core block loops `passes` times while seeing the
prelude's output on every pass (`injection`: add, concat or none), and a coda
writes the prediction. Its exported code is one module in a `for` loop, with
`self.core_passes` to change after training.

## Hugging Face import

`import_model("https://huggingface.co/org/model")` reads the model card,
`config.json` and the safetensors headers (tensor names and shapes via HTTP
range requests). It does not download any weights.

- Llama, Mistral, Mixtral, Qwen2 and GPT-2 checkpoints become editable graphs, and the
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
  helpers.py    SelfAttention, RoPE, MatMul, ... (copied into exports)
  templates.py  built-in architectures
  hub.py        Hugging Face import
  store.py      workspace, files, undo/redo, change log, events
  summary.py    text views for agents
  service.py    operations shared by the MCP tools and the canvas API
  tokenizer.py  byte, char, BPE and Hugging Face tokenizers
  datasets.py   built-in generated datasets and your own text
  images.py     picture datasets: drawn here or downloaded; fitting them to an input
  lab.py        training loop, weights, generation (softmax + sampling)
  flow.py       what a prediction depends on (cutting arrows), and the KV cache
  vision.py     image classifiers: training, predictions, mix-ups, feature maps
  mcp_server.py MCP tools
  api.py        Python API: load, template, Design (no app needed)
  client.py     Python client for a running app (nndesigner.connect)
  web.py        canvas: JSON API, live event stream, static files
  web/          the built canvas (from frontend/)
  doctor.py     hardware check: GPUs, PyTorch devices, fixes
  cli.py        nndesigner serve | templates | show | doctor
frontend/       React + React Flow source for the canvas
```

Tests: `.venv\Scripts\python -m pytest` (`-m "not network"` skips the live
Hugging Face test).
