"""The Python API: designs without an app, and a client for a running app."""
import pytest
import torch
from starlette.testclient import TestClient

import nndesigner as nd
from nndesigner.client import App, AppError
from nndesigner.lab import get_lab
from nndesigner.mcp_server import create_server
from nndesigner.store import Workspace
from nndesigner.web import add_web_routes

TINY = {"d_model": 32, "n_layers": 1, "n_heads": 2, "n_kv_heads": 1, "d_ff": 64, "context": 32}
QUICK = {"dataset": "addition", "steps": 30, "batch_size": 8, "block_size": 16, "eval_every": 10,
         "warmup": 5, "lr": 3e-3, "device": "cpu"}


def app_for(tmp_path):
    ws = Workspace(tmp_path)
    mcp = create_server(ws)
    add_web_routes(mcp, ws, "127.0.0.1", 8765)
    http = TestClient(mcp.streamable_http_app(host="127.0.0.1"), base_url="http://127.0.0.1:8765")
    return ws, App("http://127.0.0.1:8765", http=http)


def test_designs_work_without_an_app(tmp_path):
    assert "llama" in nd.list_templates() and "mlp" in nd.list_templates()
    d = nd.template("mlp", hidden=[32])
    assert d.params == 784 * 32 + 32 + 32 * 10 + 10 and d.problems == []
    assert "Linear" in d.summary() and repr(d).startswith("<Design 'mlp': ") and "parameters" in repr(d)

    model = d.module()
    assert isinstance(model, torch.nn.Module)
    assert model(*d.example_inputs(batch=3)).shape == (3, 10)
    assert "class " in d.code() and "nn.Linear(784, 32)" in d.code()

    path = d.save(tmp_path / "mlp")
    assert path.suffix == ".json"
    again = nd.load(path)
    assert again.params == d.params and again.name == "mlp"
    assert nd.load(d.to_dict()).params == d.params
    with pytest.raises(ValueError, match="not an NN Designer file"):
        nd.load({"something": "else"})


def test_client_edits_trains_and_reads_back(tmp_path):
    ws, app = app_for(tmp_path)
    assert app.graphs() == [] and app.workspace

    # Edits land in the app, marked as Python's
    g = app.create("net")
    g.add_layer("Input", id="x", shape=["B", 8])
    fc = g.add_layer("Linear", "x", out_features=4)
    assert g.params == 8 * 4 + 4 and ws.get("net").log[-1].author == "python"
    g.set_params(fc, out_features=6)
    assert g.params == 8 * 6 + 6
    g.undo()
    assert g.params == 8 * 4 + 4
    assert g.forward(batch_size=2)["outputs"]
    assert app.graph().id == "net" and g.show().id == "net"
    with pytest.raises(AppError, match="nope"):
        app.graph("nope")
    with pytest.raises(AppError, match="no node .missing."):
        g.connect("x", "missing")

    # A language model: tokenizer, training, weights, generation, attention
    lm = app.create("adder", "llama", **TINY)
    assert lm.weights() is None
    assert lm.set_tokenizer("char", dataset="addition", fit_model=True)["kind"] == "char"
    assert [p for _, p in lm.tokenize("37+45=")] == list("37+45=")
    run = lm.train(progress=False, **QUICK)
    assert run["status"] == "done" and run["step"] == 30
    state = lm.weights()
    assert state and torch.equal(state["lm_head.weight"], get_lab(ws).weights_state("adder")["lm_head.weight"])

    model = lm.module()  # the trained model, as a plain nn.Module
    assert torch.equal(model.state_dict()["embed_tokens.weight"], state["embed_tokens.weight"])
    ids = torch.tensor([[i for i, _ in lm.tokenize("37+45=")]])
    assert model.eval()(ids).shape == (1, 6, 13)
    assert isinstance(lm.generate("37+45=", 4, seed=0), str)
    assert lm.generate("37+45=", 4, seed=0, details=True)["trained"]

    att = lm.attention("37+45=")
    assert att["node"] == "attn_weights" and att["pieces"] == list("37+45=")
    assert att["weights"].shape == (1, 2, 6, 6)
    assert torch.allclose(att["weights"].sum(-1), torch.ones(1, 2, 6), atol=1e-3)

    fl = lm.flow("37+45=", cuts=[[0, 5, 3]])
    assert fl["pieces"] == list("37+45=") and fl["effect"].shape == fl["attention"].shape == (1, 6, 6)
    assert torch.equal(torch.isnan(fl["effect"][0]), torch.ones(6, 6).triu().bool())  # a token reads only earlier ones
    assert fl["effect"][0, 5, :5].min() >= 0 and fl["after"]
    assert lm.kv_cache("37+45=", new_tokens=3)["columns"] == 8

    # Designs travel both ways
    opened = app.open(nd.template("mlp", hidden=[16]), name="from-python")
    assert opened.id == "from-python" and opened.params == 784 * 16 + 16 + 16 * 10 + 10
    lm.forget_weights()
    assert lm.weights() is None


def test_only_the_python_client_is_recorded_as_python(tmp_path):
    ws, app = app_for(tmp_path)
    app.create("net").add_layer("Input", id="x", shape=["B", 8])
    canvas = TestClient(app._http.app, base_url="http://127.0.0.1:8765")
    r = canvas.post("/api/graphs/net/edit", json={"action": "add_layer", "op": "ReLU", "inputs": ["x"],
                                                  "author": "agent"})  # a body cannot claim to be someone else
    assert r.status_code == 200
    assert [c.author for c in ws.get("net").log[-2:]] == ["python", "user"]


def test_a_missing_app_says_how_to_start_one():
    with pytest.raises(AppError, match="nndesigner serve"):
        nd.connect("http://127.0.0.1:9", timeout=3)


def test_interrupting_the_wait_stops_training(tmp_path, monkeypatch):
    import nndesigner.client as client

    ws, app = app_for(tmp_path)
    lm = app.create("adder", "llama", **TINY)
    lm.set_tokenizer("char", dataset="addition", fit_model=True)

    def ctrl_c(_):
        raise KeyboardInterrupt
    monkeypatch.setattr(client.time, "sleep", ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        lm.train(progress=False, **{**QUICK, "steps": 100_000})
    run = get_lab(ws).run
    run.thread.join(60)
    assert run.status == "stopped" and run.step < 100_000
