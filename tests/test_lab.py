"""The language-model stack: explicit attention, tokenizers, datasets,
training, weights and generation, through Python, MCP and the canvas API."""
import asyncio

import pytest
import torch
from starlette.testclient import TestClient

from nndesigner import service
from nndesigner.codegen import generate_code
from nndesigner.compile import GraphModule
from nndesigner.graph import Graph, Node
from nndesigner.datasets import DatasetError, Datasets
from nndesigner.lab import LabError, get_lab, lm_info
from nndesigner.mcp_server import _run_text, create_server
from nndesigner.ops import ShapeError, TensorSpec, get_op, validate_params
from nndesigner.shapes import infer
from nndesigner.store import Workspace
from nndesigner.templates import build_template
from nndesigner.tokenizer import BPETokenizer, ByteTokenizer, CharTokenizer, TokenizerError, from_config
from nndesigner.web import add_web_routes

TINY = {"d_model": 32, "n_layers": 1, "n_heads": 2, "n_kv_heads": 1, "d_ff": 64, "context": 32}
QUICK = {"dataset": "addition", "steps": 60, "batch_size": 16, "block_size": 16, "eval_every": 20,
         "warmup": 5, "lr": 3e-3, "device": "cpu"}


def tiny_llama(ws, name="adder"):
    ws.add_document(name, build_template("llama", TINY))
    return name


def finish(lab, timeout=120):
    run = lab.run
    run.thread.join(timeout)
    assert not run.thread.is_alive(), "training did not finish in time"
    assert run.status == "done", run.error
    return run


@pytest.mark.parametrize("template,options", [
    ("llama", {}), ("llama", {"n_kv_heads": 4}), ("gpt", {}), ("gpt", {"bias": False}),
])
def test_explicit_attention_computes_what_the_fused_layer_does(template, options):
    explicit = build_template(template, {**options, "attention": "explicit"})
    fused = build_template(template, {**options, "attention": "fused"})
    a, b = GraphModule(explicit).eval(), GraphModule(fused).eval()
    assert infer(explicit).total_params == infer(fused).total_params
    assert a.state_dict().keys() == b.state_dict().keys()  # so trained weights move between the two
    b.load_state_dict(a.state_dict())
    ids = torch.randint(0, 65, (2, 12))
    with torch.no_grad():
        assert torch.allclose(a(ids), b(ids), atol=1e-4)
    attention = explicit.blocks["Attention"]
    assert {"SplitHeads", "MatMul", "CausalMask", "Softmax", "MergeHeads"} <= {n.op for n in attention.nodes.values()}
    exec(compile(generate_code(explicit), "<export>", "exec"), {})  # the exported code runs


def test_attention_layers_explain_shape_mistakes():
    def run(op, params, *shapes):
        spec = get_op(op)
        return spec.infer(validate_params(spec, params), [TensorSpec(s) for s in shapes])

    assert run("MatMul", {"transpose_b": True, "scale": True}, ("B", 4, "T", 16), ("B", 4, "T", 16)).out.shape == \
        ("B", 4, "T", "T")
    with pytest.raises(ShapeError, match="transposed"):
        run("MatMul", {"transpose_b": True}, ("B", 4, "T", 16), ("B", 4, "T", 8))
    with pytest.raises(ShapeError, match="split evenly"):
        run("SplitHeads", {"n_heads": 3}, ("B", "T", 32))
    assert run("RepeatKV", {"repeats": 2}, ("B", 2, "T", 16)).out.shape == ("B", 4, "T", 16)
    with pytest.raises(ShapeError):
        run("CausalMask", {}, ("T",))


def test_tokenizers_round_trip_and_save_what_they_learned():
    text = "the cat sat on the mat. the cat ate. héllo ✓\n" * 40
    for tok in (ByteTokenizer(), CharTokenizer.fit(text), BPETokenizer.train(text, 300)):
        assert tok.decode(tok.encode(text)) == text
        again = from_config(tok.to_dict())
        assert again.encode(text) == tok.encode(text) and again.vocab_size == tok.vocab_size
    bpe = BPETokenizer.train(text, 300)
    assert len(bpe.encode(text)) < len(text.encode()) / 2  # merges make tokens of whole words
    with pytest.raises(TokenizerError, match="'z'"):
        CharTokenizer.fit("abc").encode("abz")
    with pytest.raises(TokenizerError):
        from_config({"kind": "bpe", "merges": [[1, 2], [999, 3]]})  # refers to a token that doesn't exist yet


def test_datasets_are_generated_or_added_and_kept_in_the_workspace(tmp_path):
    ds = Datasets(tmp_path)
    assert {"addition", "reverse", "sort", "sentences"} <= set(ds.names())
    assert ds.text("addition") == Datasets(None).text("addition")  # generated the same way every time
    assert ds.add("notes", "hello world\n" * 10) == "notes"
    assert (tmp_path / "data" / "notes.txt").is_file() and "notes" in Datasets(tmp_path).names()
    for bad in ("addition", "../x", "Has Caps"):
        with pytest.raises(DatasetError):
            ds.add(bad, "text")
    with pytest.raises(DatasetError):
        ds.text("missing")


def test_train_save_weights_and_generate(tmp_path):
    ws = Workspace(tmp_path)
    lab = get_lab(ws)
    doc = tiny_llama(ws)
    events = []
    ws.subscribe(events.append)

    lab.set_tokenizer(doc, "char", dataset="addition", fit_model=True)
    assert lm_info(ws.get(doc).graph, ws.get(doc).inference).vocab == 13  # resized to the 13 characters

    lab.start(doc, QUICK)
    with pytest.raises(LabError, match="in progress"):
        lab.start(doc, QUICK)
    run = finish(lab)
    first, last = run.history[0], run.history[-1]
    assert last["loss"] < first["loss"] - 0.2 and run.samples  # below a uniform guess over 13 tokens
    meta = lab.weights_meta(doc)
    assert meta["steps"] == 60 and meta["dataset"] == "addition"
    assert (tmp_path / "weights" / f"{doc}.safetensors").is_file()
    assert {"training", "weights"} <= {e["type"] for e in events}

    out = lab.generate(doc, "37+45=", max_new_tokens=4, temperature=0, seed=1)
    assert out["trained"] and len(out["tokens"]) == 4
    for t in out["tokens"]:
        probs = [x["prob"] for x in t["top"]]
        assert probs == sorted(probs, reverse=True) and 0 < sum(probs) <= 1.0001
        assert t["id"] == t["top"][0]["id"]  # temperature 0 takes the likeliest token

    # Continuing adds to the same weights; an edited graph keeps what still fits.
    lab.start(doc, {**QUICK, "steps": 20})
    finish(lab)
    assert lab.weights_meta(doc)["steps"] == 80
    assert lab.stack(doc)["weights"]["matches_graph"]
    service.resize_document(ws, doc, {"d_ff": 96}, "user")  # the MLP weights no longer fit; the rest still do
    stack = lab.stack(doc)
    assert stack["weights"]["steps"] == 80 and not stack["weights"]["matches_graph"]
    note = lab.generate(doc, "1+1=", max_new_tokens=2, seed=0)["note"]
    assert "untrained" in note and "graph changed" in note


def test_weights_follow_their_graph(tmp_path):
    ws = Workspace(tmp_path)
    lab = get_lab(ws)
    doc = tiny_llama(ws)
    lab.start(doc, {**QUICK, "steps": 5})
    finish(lab)
    weights = tmp_path / "weights"

    ws.rename_document(doc, "Adder Two")
    assert (weights / "adder-two.safetensors").is_file() and not (weights / "adder.safetensors").exists()
    copy = ws.duplicate_document("adder-two")
    assert (weights / f"{copy.id}.safetensors").is_file() and (weights / "adder-two.safetensors").is_file()
    trash = ws.delete_document("adder-two")
    assert not (weights / "adder-two.safetensors").exists()
    ws.restore_from_trash(trash.name)
    assert lab.weights_meta("adder-two")["steps"] == 5

    assert lab.forget_weights("adder-two").startswith("trash/")
    assert lab.weights_meta("adder-two") is None
    assert not lab.generate("adder-two", "1+1=", max_new_tokens=2, seed=0)["trained"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("template", ["llama", "gpt"])
def test_training_on_the_gpu(tmp_path, template):
    # Every helper layer (RoPE, RepeatKV, CausalMask, PositionalEmbedding) must keep its tensors on the GPU
    explicit = GraphModule(build_template(template, {"attention": "explicit"})).cuda().eval()
    fused = GraphModule(build_template(template, {"attention": "fused"})).cuda().eval()
    fused.load_state_dict(explicit.state_dict())
    ids = torch.randint(0, 65, (2, 12), device="cuda")
    with torch.no_grad():
        assert torch.allclose(explicit(ids), fused(ids), atol=1e-4)

    ws = Workspace(tmp_path)
    lab = get_lab(ws)
    options = TINY if template == "llama" else {"d_model": 32, "n_layers": 1, "n_heads": 2, "context": 32}
    ws.add_document("toy", build_template(template, options))
    lab.set_tokenizer("toy", "char", dataset="addition", fit_model=True)
    lab.start("toy", {**QUICK, "steps": 30, "device": "auto"})  # auto picks the GPU
    run = finish(lab)
    assert run.summary()["device"].startswith("cuda")
    assert run.history[-1]["loss"] < run.history[0]["loss"]
    out = lab.generate("toy", "12+34=", max_new_tokens=3, seed=0)  # GPU-trained weights load for sampling
    assert out["trained"] and len(out["tokens"]) == 3


def test_training_refuses_graphs_that_are_not_language_models(tmp_path):
    ws = Workspace(tmp_path)
    ws.add_document("empty", Graph("empty"))
    lab = get_lab(ws)
    with pytest.raises(LabError, match="language model"):
        lab.start("empty", QUICK)
    reason = lab.stack("empty")["reason"]
    assert lab.stack("empty")["lm"] is None and "language model" in reason and "Image classifiers" in reason
    ws.add_document("mlp", build_template("mlp"))  # an image classifier: no context length to set
    with pytest.raises(LabError, match="block_size"):
        lab.start("mlp", QUICK)
    doc = tiny_llama(ws)
    for bad in ({"steps": 0}, {"lr": -1}, {"dataset": "nope"}, {"block_size": 40_000}, {"unknown": 1}):
        with pytest.raises(LabError):
            lab.start(doc, {**QUICK, **bad})
    # RoPE has no position table, but a GPT's learned positions stop at its context
    ws.add_document("gpt", build_template("gpt", {"d_model": 32, "n_layers": 1, "n_heads": 2, "context": 32}))
    with pytest.raises(LabError, match="position table"):
        lab.start("gpt", {**QUICK, "block_size": 64})


def test_mcp_tools_for_the_stack(tmp_path):
    ws = Workspace(tmp_path)
    mcp = create_server(ws)
    call = lambda name, args: str(asyncio.run(mcp.call_tool(name, args)))  # noqa: E731
    ws.add_document("storyteller", build_template("gpt", {"d_model": 32, "n_layers": 1, "n_heads": 2, "context": 32}))
    assert "bpe" in call("set_tokenizer", {"kind": "bpe", "dataset": "sentences", "vocab_size": 300,
                                           "fit_model": True})
    assert "tokens" in call("tokenize", {"text": "the dog is happy."})
    assert "sentences" in call("list_datasets", {})
    with pytest.raises(Exception, match="absolute"):
        call("add_dataset", {"name": "mine", "path": "relative.txt"})
    done = call("train", {"steps": 30, "batch_size": 8, "block_size": 16, "eval_every": 10, "device": "cpu",
                          "wait_seconds": 120})
    assert "done" in done.lower() and "loss" in done
    out = call("generate", {"prompt": "the", "max_new_tokens": 5, "seed": 0})
    assert "%" in out and "UNTRAINED" not in out


def test_canvas_api_for_the_stack(tmp_path):
    ws = Workspace(tmp_path)
    mcp = create_server(ws)
    add_web_routes(mcp, ws, "127.0.0.1", 8765)
    c = TestClient(mcp.streamable_http_app(host="127.0.0.1"), base_url="http://127.0.0.1:8765")
    doc = tiny_llama(ws)

    stack = c.get(f"/api/graphs/{doc}/stack").json()
    assert stack["lm"]["vocab"] == 256 and stack["tokenizer"]["kind"] == "byte" and stack["weights"] is None
    r = c.post(f"/api/graphs/{doc}/tokenizer", json={"kind": "char", "dataset": "reverse", "fit_model": True})
    assert r.status_code == 200, r.text
    assert r.json()["doc"]["inference"]["outputs"] and r.json()["stack"]["lm"]["vocab"] == 28
    tokens = c.post(f"/api/graphs/{doc}/tokenize", json={"text": "planet>"}).json()
    assert tokens["count"] == 7 and tokens["tokens"][0]["text"] == "p"
    assert c.post(f"/api/graphs/{doc}/tokenize", json={"text": "PLANET"}).status_code == 400  # not in its vocabulary

    added = c.post("/api/datasets", json={"name": "words", "text": "planet>tenalp\n" * 200}).json()
    assert "words" in [d["name"] for d in added["datasets"]]
    r = c.post(f"/api/graphs/{doc}/train", json={"settings": {**QUICK, "dataset": "words", "steps": 10}})
    assert r.status_code == 200, r.text
    finish(get_lab(ws))
    assert c.get("/api/training").json()["run"]["status"] == "done"
    gen = c.post(f"/api/graphs/{doc}/generate", json={"prompt": "planet>", "max_new_tokens": 3, "seed": 0}).json()
    assert gen["trained"] and len(gen["tokens"]) == 3 and gen["prompt"][0]["text"] == "p"
    assert c.post(f"/api/graphs/{doc}/generate", json={"temperature": 9}).status_code == 400
    assert c.post(f"/api/graphs/{doc}/weights/forget", json={}).status_code == 200
    assert c.get(f"/api/graphs/{doc}/stack").json()["weights"] is None


def test_attention_heatmap_reads_every_layer_and_head(tmp_path):
    from nndesigner.lab import find_attention

    ws = Workspace(tmp_path)
    ws.add_document("two", build_template("llama", {**TINY, "n_layers": 2}))
    lab = get_lab(ws)
    assert find_attention(ws.get("two").graph, ws.get("two").inference) == [("Attention", "attn_weights")]

    r = lab.attention("two", "attn_weights", "Attention", "12+28=40")
    assert [t["text"] for t in r["tokens"]] == list("12+28=40") and not r["trained"]
    assert [c["label"] for c in r["calls"]] == ["Layer 1", "Layer 2"] and r["n_heads"] == 2 and r["causal"]
    for call in r["calls"]:
        assert len(call["patterns"]) == 2 and all("tokens back" in p for p in call["patterns"])
        for grid in call["heads"]:
            t = torch.tensor(grid)
            assert t.shape == (8, 8) and torch.allclose(t.sum(-1), torch.ones(8), atol=1e-3)
            assert (t.triu(1) == 0).all()  # no token sees a later one
    assert r["calls"][0]["heads"] != r["calls"][1]["heads"]  # each layer has its own weights

    long = lab.attention("two", "attn_weights", "Attention", "1+2=3\n" * 20)
    assert len(long["tokens"]) == 48 and "first 48 tokens" in long["note"]  # RoPE: no hard limit, so 48
    gpt = {"vocab_size": 256, "d_model": 32, "n_layers": 1, "n_heads": 2, "context": 32}
    ws.add_document("learned", build_template("gpt", gpt))  # a learned position table of 32
    assert len(lab.attention("learned", "attn_weights", "Attention", "1+2=3\n" * 20)["tokens"]) == 32
    for node, block, prompt, msg in [("scores", "Attention", "1+2", "Softmax whose output"),
                                     ("q_proj", "Attention", "1+2", "Softmax whose output"),
                                     ("attn_weights", None, "1+2", "no layer"),
                                     ("attn_weights", "Attention", "1", "two tokens")]:
        with pytest.raises(LabError, match=msg):
            lab.attention("two", node, block, prompt)

    # Fused attention keeps its weights inside one layer: say how to see them
    ws.add_document("fused", build_template("gpt", {**gpt, "attention": "fused"}))
    doc = ws.get("fused")
    assert find_attention(doc.graph, doc.inference) == []
    block, node = next((b, n) for b, g in doc.graph.blocks.items() for n, x in g.nodes.items() if x.op == "SelfAttention")
    with pytest.raises(LabError, match="explicit"):
        lab.attention("fused", node, block, "1+2")

    # The canvas and agents reach the same thing
    mcp = create_server(ws)
    add_web_routes(mcp, ws, "127.0.0.1", 8765)
    c = TestClient(mcp.streamable_http_app(host="127.0.0.1"), base_url="http://127.0.0.1:8765")
    got = c.post("/api/graphs/two/attention", json={"node": "attn_weights", "block": "Attention", "prompt": "1+2=3"})
    assert got.status_code == 200 and len(got.json()["calls"]) == 2
    assert c.post("/api/graphs/two/attention", json={"node": "scores", "block": "Attention", "prompt": "1+2"}).status_code == 400
    out = str(asyncio.run(mcp.call_tool("attention", {"prompt": "1+2=3", "graph": "two"})))
    assert "Layer 2 head 2" in out and "UNTRAINED" in out and "tokens back" in out
    with pytest.raises(Exception, match="fused"):
        asyncio.run(mcp.call_tool("attention", {"prompt": "1+2=3", "graph": "fused"}))


def test_training_checks_causality_then_learns_from_every_position(tmp_path):
    from torch import nn

    from nndesigner.lab import _mixes_positions_in_training

    ws = Workspace(tmp_path)
    lab = get_lab(ws)

    def ready(name, edit):
        tiny_llama(ws, name)
        lab.set_tokenizer(name, "char", dataset="addition", fit_model=True)  # rebuilds from the template
        edit(name)
        return name

    # Attention without its mask sees later tokens: refused before any training
    leaky = ready("leaky", lambda d: (ws.remove("masked", "Attention", d, "user"),
                                      ws.connect("scores", "attn_weights", None, "Attention", d, "user")))
    run = lab.start(leaky, QUICK)
    run.thread.join(120)
    assert run.status == "failed" and "causal" in run.error

    # An edited graph (one layer renamed) still learns from every position of every sequence
    renamed = ready("renamed", lambda d: ws.rename("norm", "final_norm", None, d, "user"))
    lab.start(renamed, {**QUICK, "steps": 150, "eval_every": 50})
    run = finish(lab)
    val = next(p["val_loss"] for p in reversed(run.history) if "val_loss" in p)
    assert val < 2.0 and "last token" not in run.message  # last-position-only training reached 2.25 here

    # BatchNorm mixes positions while training, which an eval-mode check cannot see
    assert _mixes_positions_in_training(nn.Sequential(nn.Embedding(13, 8), nn.BatchNorm1d(8)))
    assert not _mixes_positions_in_training(GraphModule(ws.get(renamed).graph))


def run_messages(ws):
    """Every message a training run shows while it goes, as the canvas sees them."""
    seen = []
    ws.subscribe(lambda e: e.get("type") == "training" and seen.append(e["run"]["message"]))
    return seen


def test_weights_belong_to_their_tokenizer(tmp_path):
    ws = Workspace(tmp_path)
    lab = get_lab(ws)
    doc = tiny_llama(ws)
    lab.set_tokenizer(doc, "char", dataset="addition", fit_model=True)
    lab.start(doc, QUICK)
    finish(lab)
    assert lab.stack(doc)["weights"]["matches_tokenizer"]

    # Same characters in another order: same vocabulary size, but every id means something else
    chars = ws.get(doc).graph.meta["tokenizer"]["chars"]
    ws.edit(doc, "user", "shuffle", lambda g: g.meta["tokenizer"].__setitem__("chars", chars[::-1]))
    assert lab.stack(doc)["weights"]["matches_tokenizer"] is False
    out = lab.generate(doc, "1+2=", max_new_tokens=2, seed=0)
    assert not out["trained"] and "tokenizer changed" in out["note"]
    shown = run_messages(ws)
    lab.start(doc, {**QUICK, "steps": 5})
    finish(lab)
    assert any("because the tokenizer changed" in m for m in shown) and lab.weights_meta(doc)["steps"] == 5


def test_old_format_weights(tmp_path, monkeypatch):
    import json

    from safetensors.torch import load_file

    import nndesigner.lab as lab_module

    ws = Workspace(tmp_path)
    lab = get_lab(ws)
    doc = tiny_llama(ws)
    lab.set_tokenizer(doc, "char", dataset="addition", fit_model=True)
    lab.start(doc, QUICK)
    finish(lab)

    # Turn the checkpoint into the old format: a pickled state dict beside a JSON note
    weights = tmp_path / "weights"
    meta = lab.weights_meta(doc)
    torch.save(load_file(weights / f"{doc}.safetensors"), weights / f"{doc}.pt")
    (weights / f"{doc}.json").write_text(json.dumps(meta), encoding="utf-8")
    (weights / f"{doc}.safetensors").unlink()

    # A PyTorch that loads them safely still uses them
    monkeypatch.setattr(lab_module, "_legacy_checkpoint_supported", lambda version: True)
    assert lab.generate(doc, "1+2=", max_new_tokens=2, seed=0)["trained"]
    assert "unusable" not in lab.stack(doc)["weights"]

    # One that cannot: they are reported, not loaded, and nothing fails
    monkeypatch.setattr(lab_module, "_legacy_checkpoint_supported", lambda version: False)
    lab._models.clear()
    assert "old .pt format" in lab.stack(doc)["weights"]["unusable"]
    out = lab.generate(doc, "1+2=", max_new_tokens=2, seed=0)
    assert not out["trained"] and "old .pt format" in out["note"]
    with pytest.raises(LabError, match="old .pt format"):
        lab.weights_state(doc)

    # Training again saves the new format and moves the old files to the trash
    shown = run_messages(ws)
    lab.start(doc, {**QUICK, "steps": 5})
    finish(lab)
    assert any(m.startswith("starting from random weights: these weights are in the old .pt format") for m in shown)
    assert (weights / f"{doc}.safetensors").is_file() and not (weights / f"{doc}.pt").exists()
    assert sorted(p.suffix for p in (tmp_path / "trash").glob("*.old-format-weights.*")) == [".json", ".pt"]
    assert "unusable" not in lab.stack(doc)["weights"] and lab.weights_meta(doc)["steps"] == 5


def test_looped_model_trains_and_generates_with_more_passes(tmp_path):
    ws = Workspace(tmp_path)
    lab = get_lab(ws)
    ws.add_document("loop", build_template("looped", {**{k: v for k, v in TINY.items() if k != "n_layers"},
                                                      "passes": 3}))
    lab.set_tokenizer("loop", "char", dataset="addition", fit_model=True)
    assert lab.stack("loop")["loops"] == [{"id": "core", "block": "LoopCore", "passes": 3}]
    lab.start("loop", QUICK)
    finish(lab)
    w = lab.stack("loop")["weights"]
    assert w and w["matches_tokenizer"]

    r = lab.generate("loop", "12+3=", 4, temperature=0, passes={"core": 6})
    assert r["trained"] and r["passes"] == {"core": 6} and len(r["tokens"]) == 4
    assert lab.generate("loop", "12+3=", 4, temperature=0)["passes"] == {"core": 3}
    a = lab.attention("loop", prompt="12+3=", passes={"core": 5})
    assert [c["label"] for c in a["calls"]] == ["prelude"] + [f"core, pass {i}" for i in range(1, 6)] + ["coda"]
    assert a["passes"] == {"core": 5}
    for bad, msg in (({"core": 0}, "from 1 to"), ({"core": 65}, "from 1 to"), ({"layers": 2}, "no looped block"),
                     ({"core": "2"}, "whole number")):
        with pytest.raises(LabError, match=msg):
            lab.generate("loop", "1", 1, passes=bad)
    # A plain stack keeps its old labels, and has no loops to set
    ws.add_document("plain", build_template("llama", {**TINY, "n_layers": 2}))
    assert [c["label"] for c in lab.attention("plain", prompt="hi")["calls"]] == ["Layer 1", "Layer 2"]
    assert lab.stack("plain")["loops"] == []


def test_mixture_of_experts_trains_and_shows_its_routing(tmp_path):
    ws = Workspace(tmp_path)
    lab = get_lab(ws)
    ws.add_document("moe", build_template("moe", {**TINY, "n_layers": 2, "n_experts": 4, "d_ff": 32}))
    lab.set_tokenizer("moe", "char", dataset="addition", fit_model=True)
    lab.start("moe", QUICK)
    finish(lab)
    assert lab.stack("moe")["weights"]["matches_tokenizer"]

    r = lab.routing("moe", prompt="12+3=15")
    assert r["trained"] and (r["n_experts"], r["top_k"]) == (4, 2)
    assert [c["label"] for c in r["calls"]] == ["Layer 1", "Layer 2"]
    c = r["calls"][0]
    assert len(c["probs"]) == len(r["tokens"]) == 7 and len(c["probs"][0]) == 4
    assert all(len(set(row)) == 2 for row in c["chosen"])  # two different experts per token
    assert all(abs(sum(w) - 1) < 1e-3 for w in c["weights"])  # normalize: the chosen weights sum to 1
    assert abs(sum(c["load"]) - 1) < 1e-3 and c["summary"]
    with pytest.raises(LabError, match="no Experts layer"):
        lab.routing("moe", node="gate", block="SparseMoE", prompt="1")
    plain = tiny_llama(ws, "plain")
    with pytest.raises(LabError, match="has no Experts layer"):
        lab.routing(plain, prompt="1")

    mcp = create_server(ws)
    text = str(asyncio.run(mcp.call_tool("routing", {"prompt": "12+3=", "graph": "moe"})))
    assert "4 experts, top 2" in text and "Layer 2:" in text and "->e" in text


def _ending_in_softmax(name: str, first: list) -> Graph:
    g = Graph(name)
    prev = None
    for nid, op, params in [*first, ("probs", "Softmax", {})]:
        g.add_node(Node(nid, op, params))
        if prev:
            g.connect(prev, nid)
        prev = nid
    return g


def test_training_a_model_that_ends_in_softmax_warns(tmp_path):
    ws = Workspace(tmp_path)
    lab = get_lab(ws)
    lm = ws.add_document("lm", _ending_in_softmax("lm", [
        ("x", "Input", {"shape": ["B", "T"], "dtype": "long"}),
        ("emb", "Embedding", {"num_embeddings": 256, "embedding_dim": 16}),
        ("head", "Linear", {"out_features": 256})]))
    mlp = ws.add_document("mlp", _ending_in_softmax("mlp", [
        ("x", "Input", {"shape": ["B", 1, 28, 28]}), ("flat", "Flatten", {}),
        ("fc", "Linear", {"out_features": 10})]))
    for doc, kind, settings in [(lm, "lm", {"dataset": "addition", "block_size": 16}), (mlp, "image", {})]:
        stack = lab.stack(doc.id)
        assert stack[kind] is not None  # still recognised and trainable
        assert stack["warning"].startswith("probs: this Softmax turns the model's output into probabilities")
        lab.start(doc.id, {"steps": 3, "eval_every": 3, "batch_size": 8, **settings})
        run = finish(lab)
        assert run.summary()["warning"] == stack["warning"]
        assert f"warning: {stack['warning']}" in _run_text(run.summary())
    assert lab.stack(tiny_llama(ws))["warning"] is None
