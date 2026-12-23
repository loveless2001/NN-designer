"""Flow (what a prediction depends on) and the KV cache view."""
import asyncio

import pytest
import torch
from starlette.testclient import TestClient

from nndesigner.compile import GraphModule
from nndesigner.lab import LabError, get_lab
from nndesigner.mcp_server import create_server
from nndesigner.store import Workspace
from nndesigner.templates import build_template
from nndesigner.web import add_web_routes

TINY = {"d_model": 32, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "d_ff": 64, "context": 32}
GPT = {"vocab_size": 256, "d_model": 32, "n_layers": 2, "n_heads": 2, "context": 16}


def lab_with(tmp_path, template="llama", options=TINY, name="lm"):
    """A random model with rescaled weights: a new one mostly repeats the token
    it just ran, whatever it reads from the others, so no cut would show."""
    torch.manual_seed(0)
    ws = Workspace(tmp_path)
    doc = ws.add_document(name, build_template(template, options))
    lab = get_lab(ws)
    model = lab._model_for(doc, lab.tokenizer(doc)[0].checkpoint_config())[0]  # the lab keeps and reuses it
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 2:
                p.mul_(0.3 / p.std())
    return ws, lab


def test_effect_is_what_really_happens_when_an_arrow_is_cut(tmp_path):
    ws, lab = lab_with(tmp_path)
    r = lab.flow("lm", "12+34=")
    T = len(r["tokens"])
    assert T == 6 and r["target"] == 5 and [c["label"] for c in r["calls"]] == ["Layer 1", "Layer 2"]
    assert r["measured"] == r["arrows"] == 2 * T * (T - 1) // 2 and not r["trained"]

    # Recompute one arrow by hand: mask that score in a fresh copy of the model
    doc = ws.get("lm")
    model = GraphModule(doc.graph, doc.inference).eval()
    model.load_state_dict(lab._model_for(doc, lab.tokenizer(doc)[0].checkpoint_config())[0].state_dict())
    ids = torch.tensor([[t["id"] for t in r["tokens"]]])

    def cut(_m, args):
        x = args[0].clone()
        x[0, :, 5, 2] = float("-inf")
        return (x,)

    with torch.no_grad():
        before = model(ids)[0, -1].softmax(-1)
        hook = model.layers[1].self_attn.attn_weights.register_forward_pre_hook(cut)
        after = model(ids)[0, -1].softmax(-1)
        hook.remove()
    moved = float((after - before).abs().sum() / 2)
    assert moved > 0.01 and r["calls"][1]["effect"][5][2] == pytest.approx(moved, abs=1e-4)
    assert r["calls"][1]["left"][5][2] == pytest.approx(float(after[before.argmax()]), abs=1e-4)

    # The same cut asked for by name, and the model is left as it was
    c = lab.flow("lm", "12+34=", cuts=[[1, 5, 2]], effects=False)
    assert c["after"][0]["prob"] == pytest.approx(float(after.max()), abs=1e-4) and c["measured"] == 0
    assert {t["id"] for t in c["before"]} == {t["id"] for t in c["after"]}  # comparable, token by token
    again = lab.flow("lm", "12+34=")
    assert again["before"] == r["before"] and again["calls"] == r["calls"] and again["after"] is None


def test_arrows_that_cannot_reach_the_target(tmp_path):
    _, lab = lab_with(tmp_path)
    r = lab.flow("lm", "12+34=", target=3)
    first, last = (c["effect"] for c in r["calls"])
    assert first[4] == [None] * 6 and last[5] == [None] * 6  # later tokens: never measured
    assert first[2][0] > 0.001  # reaches token 3 through layer 2
    assert last[2][:2] == [0, 0]  # nothing after the last layer carries it on
    assert all(first[i][j] is None for i in range(6) for j in range(i, 6))
    assert all(s["to"] <= 3 and s["from"] < s["to"] for s in r["strongest"])
    # Cutting everything a token reads leaves it only itself
    alone = lab.flow("lm", "12+34=", target=1, cuts=[[0, 1, 0], [1, 1, 0]], effects=False)
    assert alone["after"] and all(p["prob"] == p["prob"] for p in alone["after"])


def test_flow_limits_and_mistakes(tmp_path):
    ws, lab = lab_with(tmp_path)
    long = lab.flow("lm", "1+2=3\n" * 10 + "7+8=")
    assert len(long["tokens"]) == 24 and "last 24 tokens" in long["note"]
    assert "".join(t["text"] for t in long["tokens"]).endswith("7+8=")  # the end is what gets predicted
    slow = lab.flow("lm", "1+2=3\n" * 8, max_tokens=48, budget=0)
    assert 0 < slow["measured"] < slow["arrows"] and "shorter prompt" in slow["note"]
    for kw, msg in (({"prompt": "1"}, "two tokens"), ({"target": 9}, "target"), ({"cuts": [[0, 1, 2]]}, "no arrow"),
                    ({"cuts": [[0, 1]]}, "three whole"), ({"cuts": "x"}, "list"), ({"max_tokens": 500}, "max_tokens"),
                    ({"passes": {"core": 2}}, "no looped block")):
        with pytest.raises(LabError, match=msg):
            lab.flow("lm", **{"prompt": "1+2=", **kw})
    ws.add_document("fused", build_template("gpt", {**GPT, "attention": "fused"}))
    for view in (lab.flow, lab.kv_cache):
        with pytest.raises(LabError, match="explicit"):
            view("fused", "1+2=")
    ws.remove("masked", "Attention", "lm", "user")
    ws.connect("scores", "attn_weights", None, "Attention", "lm", "user")
    for view in (lab.flow, lab.kv_cache):
        with pytest.raises(LabError, match="causal mask"):
            view("lm", "1+2=")


def test_kv_cache_holds_what_the_layers_stored(tmp_path):
    ws, lab = lab_with(tmp_path)
    r = lab.kv_cache("lm", "12+34=", new_tokens=5)
    assert (r["prompt_len"], r["columns"], len(r["steps"]), len(r["tokens"])) == (6, 10, 5, 11)
    c = r["calls"][0]  # grouped queries: 2 key/value heads are stored, not the 4 copies the queries read
    assert (c["query_heads"], c["kv_heads"], c["key_dim"], c["value_dim"]) == (4, 2, 8, 8)
    assert r["values_per_token"] == 2 * 2 * (8 + 8)
    assert torch.tensor(c["attention"]).shape == (10, 10)
    assert r["stable"] and r["drift"] < 1e-4
    plain = lab.generate("lm", "12+34=", 5, temperature=0)
    assert [s["id"] for s in r["steps"]] == [t["id"] for t in plain["tokens"]] and r["text"] == plain["text"]

    ws.add_document("gpt", build_template("gpt", GPT))  # a table of 16 positions: the text has to fit
    g = lab.kv_cache("gpt", "1+2=3\n" * 5, new_tokens=8)
    assert g["columns"] == 16 and "last 9 tokens" in g["note"] and g["stable"]
    for kw, msg in (({"prompt": ""}, "at least one"), ({"new_tokens": 1}, "new_tokens"), ({"new_tokens": 99}, "new_tokens")):
        with pytest.raises(LabError, match=msg):
            lab.kv_cache("lm", **{"prompt": "1+2=", **kw})


def test_every_pass_of_a_loop_has_its_own_arrows_and_cache(tmp_path):
    _, lab = lab_with(tmp_path, "looped", {k: v for k, v in TINY.items() if k != "n_layers"} | {"passes": 3}, "loop")
    labels = ["prelude", "core, pass 1", "core, pass 2", "core, pass 3", "coda"]
    r = lab.flow("loop", "12+3=")
    assert [c["label"] for c in r["calls"]] == labels
    assert r["calls"][1]["effect"] != r["calls"][2]["effect"]  # a cut hits one pass, not all of them
    kv = lab.kv_cache("loop", "12+3=", new_tokens=4)
    assert [c["label"] for c in kv["calls"]] == labels and kv["stable"]
    more = lab.kv_cache("loop", "12+3=", new_tokens=4, passes={"core": 5})
    assert more["values_per_token"] - kv["values_per_token"] == 2 * kv["calls"][1]["values_per_token"]


def test_mixture_of_experts_flows_too(tmp_path):
    _, lab = lab_with(tmp_path, "moe", {**TINY, "n_experts": 4, "d_ff": 32}, "moe")
    assert len(lab.flow("moe", "12+3=")["calls"]) == 2 and lab.kv_cache("moe", "12+3=")["stable"]


def test_flow_reaches_the_canvas_and_agents(tmp_path):
    ws, _ = lab_with(tmp_path)
    mcp = create_server(ws)
    add_web_routes(mcp, ws, "127.0.0.1", 8765)
    c = TestClient(mcp.streamable_http_app(host="127.0.0.1"), base_url="http://127.0.0.1:8765")
    got = c.post("/api/graphs/lm/flow", json={"prompt": "1+2=", "target": 0})
    assert got.status_code == 200 and got.json()["target"] == 0  # 0 is a position, not "left out"
    assert c.post("/api/graphs/lm/flow", json={"prompt": "1+2=", "cuts": [[0, 0, 0]]}).status_code == 400
    assert c.post("/api/graphs/lm/kv_cache", json={"prompt": "1+2=", "new_tokens": 4}).json()["columns"] == 7

    def ask(tool, **args):
        return str(asyncio.run(mcp.call_tool(tool, {"graph": "lm", "prompt": "1+2=", **args})))

    assert "attention" in ask("flow") and "cuts=[[" in ask("flow") and "UNTRAINED" in ask("flow")
    assert "with it cut" in ask("flow", cuts=[[0, 3, 1]])
    text = ask("kv_cache")
    assert "2 key/value heads shared by 4 query heads" in text and "stayed the same" in text
