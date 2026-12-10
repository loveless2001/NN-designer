import asyncio

import pytest
from starlette.testclient import TestClient

from nndesigner.graph import Graph
from nndesigner.mcp_server import create_server
from nndesigner.store import Workspace
from nndesigner.web import add_web_routes


def edges(ws):
    return sorted((e.src, e.dst, e.port) for e in ws.get().graph.edges)


def test_insert_slots_into_a_chain_but_branches_at_skips(tmp_path):
    ws = Workspace(tmp_path)
    ws.add_document("g", Graph("g"))
    ws.add_layer("Input", {"shape": ["B", 8]}, node_id="x")
    ws.add_layer("Linear", {"out_features": 8}, ["x"], node_id="fc")
    ws.add_layer("Add", {}, ["fc", "x"], node_id="add")  # x is read twice: a skip

    ws.add_layer("ReLU", {}, ["fc"], node_id="act", insert=True)
    assert edges(ws) == [("act", "add", 0), ("fc", "act", 0), ("x", "add", 1), ("x", "fc", 0)]

    ws.add_layer("LayerNorm", {}, ["x"], node_id="norm", insert=True)
    assert ("x", "fc", 0) in edges(ws) and ("x", "norm", 0) in edges(ws)  # branched, skip untouched
    assert ws.get().inference.errors == []


def client(tmp_path):
    ws = Workspace(tmp_path)
    mcp = create_server(ws)
    add_web_routes(mcp, ws, "127.0.0.1", 8765)
    app = mcp.streamable_http_app(host="127.0.0.1")
    return ws, TestClient(app, base_url="http://127.0.0.1:8765")


def test_canvas_api_edits_and_refuses_other_origins(tmp_path):
    ws, c = client(tmp_path)
    doc = c.post("/api/graphs", json={"template": "mlp"}).json()
    assert doc["editable"] and doc["inference"]["total_params"] > 0

    r = c.post(f"/api/graphs/{doc['id']}/edit", json={"action": "set_params", "node": "fc1", "params": {"out_features": 5}})
    assert r.status_code == 200, r.text
    assert r.json()["doc"]["log"][-1]["author"] == "user"

    bad = c.post(f"/api/graphs/{doc['id']}/edit", json={"action": "connect", "src": "nope", "dst": "fc1"})
    assert bad.status_code == 400 and "nope" in bad.json()["error"]

    evil = c.post(f"/api/graphs/{doc['id']}/edit", json={"action": "undo"}, headers={"origin": "https://evil.example"})
    assert evil.status_code == 403
    form = c.post(f"/api/graphs/{doc['id']}/edit", content=b"action=undo",
                  headers={"content-type": "application/x-www-form-urlencoded"})
    assert form.status_code == 415
    rebound = c.get("/api/state", headers={"host": "attacker.example:8765"})
    assert rebound.status_code == 403
    assert ws.get(doc["id"]).graph.nodes["fc1"].params["out_features"] == 5  # refused requests did nothing


def test_a_failing_block_still_reports_its_inner_shapes(tmp_path):
    ws, c = client(tmp_path)
    doc = c.post("/api/graphs", json={"name": "g"}).json()
    edit = lambda **a: c.post(f"/api/graphs/{doc['id']}/edit", json=a).json()
    edit(action="create_block", name="Res")
    edit(action="add_layer", op="Linear", params={"out_features": 4}, inputs=["x"], id="fc", block="Res")
    edit(action="add_layer", op="Add", inputs=["fc", "x"], block="Res")
    edit(action="add_layer", op="Input", params={"shape": ["B", 8]}, id="inp")
    d = edit(action="add_layer", op="Block", params={"block": "Res"}, inputs=["inp"])["doc"]
    assert "Add needs identical shapes" in d["inference"]["errors"][0]
    inner = d["blocks_inference"]["Res"]
    assert inner["nodes"]["fc"]["out"] == ["B", 4] and inner["errors"]


def test_mcp_tools_reject_misspelled_arguments(tmp_path):
    mcp = create_server(Workspace(tmp_path))
    asyncio.run(mcp.call_tool("new_graph", {"name": "g"}))
    with pytest.raises(Exception, match="node_id"):
        asyncio.run(mcp.call_tool("add_layer", {"op": "Input", "params": {"shape": ["B", 4]}, "node_id": "x"}))
    asyncio.run(mcp.call_tool("add_layer", {"op": "Input", "params": {"shape": ["B", 4]}, "id": "x"}))
    schema = mcp._tool_manager.get_tool("add_layer").parameters
    assert schema["additionalProperties"] is False


def test_explain_shows_each_layers_code_and_weights(tmp_path):
    from nndesigner.codegen import generate_code
    from nndesigner.templates import build_template

    ws, c = client(tmp_path)
    ws.add_document("lm", build_template("llama", {"n_layers": 2}))
    explain = lambda node, block=None: c.post("/api/graphs/lm/explain", json={"node": node, "block": block})  # noqa: E731

    head = explain("lm_head").json()
    assert "self.lm_head = nn.Linear(128, 256, bias=False)" in head["code"]
    assert "self.lm_head.weight = self.embed_tokens.weight" in head["code"] and head["tied_to"] == "embed_tokens"
    assert head["weights"] == [{"name": "weight", "shape": [256, 128], "count": 32768}]
    assert "nn.ModuleList([DecoderLayer() for _ in range(2)])" in explain("layers").json()["code"]
    assert "res1 = x + self_attn" in explain("res1", "DecoderLayer").json()["code"]

    scores = explain("scores", "Attention").json()
    assert scores["helper"]["name"] == "MatMul" and "def forward(self, a, b)" in scores["helper"]["source"]
    assert scores["out"] == "[B, 4, T, T]" and scores["weights"] == []

    # Every layer's constructor line is the one the exported file uses
    code = generate_code(ws.get("lm").graph, ws.get("lm").inference)
    for nid in ws.get("lm").graph.nodes:
        init = [ln for ln in explain(nid).json()["code"].splitlines() if ln.startswith(f"self.{nid} = ")]
        assert all(ln in code for ln in init), nid

    assert explain("nope").status_code == 400
    assert explain("scores", "NoSuchBlock").status_code == 400
