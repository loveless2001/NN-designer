"""Hints and suggestions for a layer: each one is checked against the shapes first."""
import asyncio

import pytest
from starlette.testclient import TestClient

from nndesigner.client import App
from nndesigner.graph import Graph, Node
from nndesigner.lab import lm_info
from nndesigner.mcp_server import create_server
from nndesigner.store import Workspace
from nndesigner.suggest import suggest
from nndesigner.templates import build_template
from nndesigner.vision import image_info
from nndesigner.web import add_web_routes

SMALL = {
    "mlp": {}, "lenet5": {}, "cnn": {},
    "gpt": {"d_model": 32, "n_layers": 1, "n_heads": 2, "context": 32},
    "llama": {"d_model": 32, "n_layers": 1, "n_heads": 2, "n_kv_heads": 1, "d_ff": 64, "context": 32},
}


def graph_of(tmp_path, *layers, edges=()):
    """A workspace with one graph of ``layers`` (id, op, params) chained in order, plus ``edges``."""
    g = Graph("g")
    for nid, op, params in layers:
        g.add_node(Node(nid, op, params))
    for a, b in zip(layers, layers[1:]):
        if b[1] != "Input":
            g.connect(a[0], b[0])
    for src, dst in edges:
        g.connect(src, dst)
    ws = Workspace(tmp_path)
    ws.add_document("g", g)
    return ws


def apply(ws, s, block=None):
    e = s["edit"]
    if e["action"] == "add_layer":
        return ws.add_layer(e["op"], e["params"], e.get("inputs"), block=block, insert=e.get("insert", False),
                            before=e.get("before"))
    if e["action"] == "connect":
        return ws.connect(e["src"], e["dst"], e.get("port"), block)
    return ws.set_params(e["node"], e["params"], block)


def pick(r, kind, label=None):
    found = [s for s in r["suggestions"] if s["kind"] == kind and (label is None or s["label"].startswith(label))]
    assert found, f"no {kind} {label} in {[(s['kind'], s['label']) for s in r['suggestions']]}"
    return found[0]


def tips(r):
    return [h["text"] for h in r["hints"] if h["level"] == "tip"]


def view(ws, block):
    doc = ws.get()
    if block is None:
        return doc.inference
    from nndesigner.suggest import _block_view
    return _block_view(doc.inference, doc.graph, block)


@pytest.mark.parametrize("template", list(SMALL))
def test_every_suggestion_on_a_template_applies_as_promised(tmp_path, template):
    """No template layer gets a tip, and each suggestion, made for real, adds no
    error and gives exactly the shape it promised."""
    ws = Workspace(tmp_path)
    ws.add_document(template, build_template(template, SMALL[template]))
    doc = ws.get()
    for block in [None, *doc.graph.blocks]:
        g = doc.graph if block is None else doc.graph.blocks[block]
        for nid in list(g.nodes):
            r = suggest(ws.get(), nid, block)
            assert tips(r) == [], (block, nid)
            for s in r["suggestions"]:
                errors = set(ws.get().inference.errors)
                new = apply(ws, s, block)
                after = view(ws, block)
                assert set(ws.get().inference.errors) <= errors, (block, nid, s)
                if isinstance(new, str):
                    assert list(after.nodes[new].out.shape) == s["out"], (block, nid, s)
                ws.undo()


def build_by_clicks(tmp_path, shape, dtype, picks):
    """Start from a lone Input and take one 'after' suggestion per step, as clicks would."""
    ws = graph_of(tmp_path, ("x", "Input", {"shape": shape, "dtype": dtype}))
    at = "x"
    for want in picks:
        s = pick(suggest(ws.get(), at), "after", want)
        at = apply(ws, s)
    return ws, at


def test_clicking_suggestions_builds_a_trainable_cnn(tmp_path):
    ws, last = build_by_clicks(tmp_path, ["B", 1, 28, 28], "float",
                               ["Conv2d", "BatchNorm", "ReLU", "MaxPool2d", "Conv2d 32", "BatchNorm", "ReLU",
                                "MaxPool2d", "Flatten", "Linear 10"])
    doc = ws.get()
    assert doc.inference.errors == [] and image_info(doc.graph, doc.inference).classes == 10
    r = suggest(doc, last)
    assert "image classifier with 10 classes" in r["hints"][0]["text"]
    assert [s for s in r["suggestions"] if s["kind"] == "after"] == []  # the output layer: nothing after


def test_clicking_suggestions_builds_a_transformer_language_model(tmp_path):
    ws, last = build_by_clicks(tmp_path, ["B", "T"], "long",
                               ["Embedding", "PositionalEmbedding", "LayerNorm", "SelfAttention", "Add", "LayerNorm",
                                "Linear 256", "GELU", "Linear 64", "Add", "LayerNorm"])
    doc = ws.get()
    assert "ends here for now" in suggest(doc, last)["hints"][0]["text"]  # a norm, not a head yet
    head = pick(suggest(doc, last), "after", "Linear 256")
    assert "language-model head" in head["why"]
    last = apply(ws, head)
    doc = ws.get()
    assert doc.inference.errors == [] and lm_info(doc.graph, doc.inference).vocab == 256
    assert "trains it as a language model" in suggest(doc, last)["hints"][0]["text"]
    adds = [n for n in doc.graph.nodes.values() if n.op == "Add"]
    assert len(adds) == 2  # both residual connections, around attention and the feed-forward part


def test_a_dragged_in_layer_gets_inputs_that_fit(tmp_path):
    ws = graph_of(tmp_path, ("x", "Input", {"shape": ["B", 784]}), ("fc", "Linear", {"out_features": 64}),
                  ("act", "ReLU", {}))
    ws.add_layer("Linear", {"out_features": 10}, node_id="head")  # dropped on the canvas, nothing feeding it
    r = suggest(ws.get(), "head")
    feeds = [s for s in r["suggestions"] if s["kind"] == "input"]
    assert feeds[0]["label"] == "act" and "nothing reads it yet" in feeds[0]["why"]  # the loose end first
    apply(ws, feeds[0])
    assert ws.get().inference.errors == []

    ws.add_layer("Add", {}, ["act"], node_id="sum")  # one input of two: only same-shape layers fit the other
    feeds = [s["label"] for s in suggest(ws.get(), "sum")["suggestions"] if s["kind"] == "input"]
    assert feeds and "fc" in feeds and "x" not in feeds


def test_tips_come_with_the_fix(tmp_path):
    ws = graph_of(tmp_path, ("x", "Input", {"shape": ["B", 1, 28, 28]}), ("fc", "Linear", {"out_features": 64}))
    r = suggest(ws.get(), "fc")
    assert "Flatten in front" in tips(r)[0] and "all 784 values" in tips(r)[0]
    fix = pick(r, "before", "Flatten")
    assert fix["fix"] and fix["out"] == ["B", 784]
    apply(ws, fix)
    assert tips(suggest(ws.get(), "fc")) == [] and ws.get().inference.nodes["fc"].out.shape == ("B", 64)

    ws = graph_of(tmp_path / "b", ("x", "Input", {"shape": ["B", 784]}), ("fc1", "Linear", {"out_features": 64}),
                  ("fc2", "Linear", {"out_features": 10}))
    r = suggest(ws.get(), "fc2")
    assert "nothing between them" in tips(r)[0]
    apply(ws, pick(r, "before", "ReLU"))
    assert tips(suggest(ws.get(), "fc2")) == []

    ws = graph_of(tmp_path / "c", ("x", "Input", {"shape": ["B", "T"], "dtype": "long"}),
                  ("emb", "Embedding", {"num_embeddings": 256, "embedding_dim": 64}), ("ln", "LayerNorm", {}),
                  ("attn", "SelfAttention", {"n_heads": 4}))
    r = suggest(ws.get(), "attn")
    assert "residual connection" in tips(r)[0]
    fix = pick(r, "after", "Add emb")
    assert fix["fix"] and fix["edit"]["inputs"] == ["attn", "emb"]
    apply(ws, fix)
    assert tips(suggest(ws.get(), "attn")) == []


@pytest.mark.parametrize("layers, node, text", [
    ([("r1", "ReLU", {}), ("r2", "ReLU", {})], "r2", "adds nothing"),
    ([("f", "Flatten", {})], "f", "already flat"),
])
def test_tips_without_a_fix(tmp_path, layers, node, text):
    ws = graph_of(tmp_path, ("x", "Input", {"shape": ["B", 784]}), *layers)
    assert text in tips(suggest(ws.get(), node))[0]


def test_batchnorm_on_a_sequence_points_to_layernorm(tmp_path):
    ws = graph_of(tmp_path, ("x", "Input", {"shape": ["B", 16, 64]}), ("bn", "BatchNorm", {}))
    assert "LayerNorm or RMSNorm" in tips(suggest(ws.get(), "bn"))[0]


@pytest.mark.parametrize("layer, shape, change", [
    (("attn", "SelfAttention", {"n_heads": 3}), ["B", "T", 64], {"n_heads": 4}),
    (("pool", "MaxPool2d", {"kernel_size": 4}), ["B", 8, 2, 2], {"kernel_size": 2}),
])
def test_a_layer_with_an_error_gets_the_setting_that_clears_it(tmp_path, layer, shape, change):
    ws = graph_of(tmp_path, ("x", "Input", {"shape": shape}), layer)
    assert ws.get().inference.nodes[layer[0]].error
    fix = pick(suggest(ws.get(), layer[0]), "change")
    assert fix["edit"] == {"action": "set_params", "node": layer[0], "params": change} and fix["fix"]
    apply(ws, fix)
    assert ws.get().inference.errors == []


def test_suggestions_inside_a_block(tmp_path):
    ws = Workspace(tmp_path)
    ws.add_document("gpt", build_template("gpt", SMALL["gpt"]))
    r = suggest(ws.get(), "ln_1", "TransformerBlock")
    assert r["block"] == "TransformerBlock" and r["out"] == ["B", "T", 32]
    ws.create_block("Spare")
    r = suggest(ws.get(), "x", "Spare")  # nothing calls it, so it has no shapes yet
    assert r["suggestions"] == [] and "once a Block layer calls it" in r["hints"][0]["text"]


def test_before_puts_a_layer_in_front_of_another(tmp_path):
    ws = graph_of(tmp_path, ("x", "Input", {"shape": ["B", 8]}), ("fc1", "Linear", {"out_features": 8}),
                  ("fc2", "Linear", {"out_features": 4}))
    nid = ws.add_layer("ReLU", {}, before="fc2")
    edges = sorted((e.src, e.dst, e.port) for e in ws.get().graph.edges)
    assert edges == [("fc1", nid, 0), (nid, "fc2", 0), ("x", "fc1", 0)]
    with pytest.raises(Exception, match="not both"):
        ws.add_layer("ReLU", {}, ["x"], before="fc2")


def test_suggestions_from_the_canvas_api_mcp_and_python(tmp_path):
    ws = Workspace(tmp_path)
    mcp = create_server(ws)
    add_web_routes(mcp, ws, "127.0.0.1", 8765)
    http = TestClient(mcp.streamable_http_app(host="127.0.0.1"), base_url="http://127.0.0.1:8765")
    ws.add_document("net", Graph("net"))
    ws.add_layer("Input", {"shape": ["B", 1, 28, 28]}, node_id="x")
    ws.add_layer("Conv2d", {"out_channels": 8, "kernel_size": 3, "padding": 1}, ["x"], node_id="conv")

    r = http.post("/api/graphs/net/suggest", json={"node": "conv"}).json()
    s = pick(r, "after", "BatchNorm")
    body = {"author": "user", **s["edit"]}
    added = http.post("/api/graphs/net/edit", json=body).json()["result"]
    assert ws.get().graph.nodes[added].op == "BatchNorm"

    text = str(asyncio.run(mcp.call_tool("suggest_layers", {"node": added})))
    assert "add after" in text and "add_layer(op='ReLU'" in text and "[B, 8, 28, 28]" in text
    asyncio.run(mcp.call_tool("add_layer", {"op": "Dropout", "before": added}))
    assert ws.get().graph.input_edges(added)[0].src.startswith("dropout")

    g = App("http://127.0.0.1:8765", http=http).graph("net")
    s = pick(g.suggest(added), "after", "ReLU")
    relu = g.apply(s)
    assert ws.get().graph.nodes[relu].op == "ReLU" and ws.get().inference.errors == []
