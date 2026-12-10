import asyncio
import json

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from starlette.testclient import TestClient

from nndesigner.cli import default_workspace
from nndesigner.codegen import generate_code
from nndesigner.mcp_server import create_server
from nndesigner.store import FORMAT, EditError, Workspace, parse_design
from nndesigner.templates import build_template
from nndesigner.web import add_web_routes


def mlp_workspace(tmp_path):
    ws = Workspace(tmp_path)
    ws.add_document("net", build_template("mlp"))
    ws.set_params("fc1", {"out_features": 32})
    return ws


def test_history_and_log_survive_a_restart(tmp_path):
    mlp_workspace(tmp_path)
    again = Workspace(tmp_path)
    doc = again.get("net")
    assert doc.graph.nodes["fc1"].params["out_features"] == 32
    assert [c.summary for c in doc.log][-1].startswith("set fc1")
    assert again.undo("net") == 1  # the undo state came back from disk
    assert again.get("net").graph.nodes["fc1"].params["out_features"] != 32


def test_design_files_are_versioned_and_hand_copied_files_get_safe_ids(tmp_path):
    mlp_workspace(tmp_path)
    saved = json.loads((tmp_path / "graphs" / "net.json").read_text())
    assert saved["format"] == FORMAT and saved["version"] == 1
    assert "undo" not in json.dumps(saved)  # history lives apart from the shareable file

    (tmp_path / "graphs" / "My Copy.json").write_text(json.dumps({**saved, "id": "../../escape"}))
    again = Workspace(tmp_path)
    assert "my-copy" in again.docs and (tmp_path / "graphs" / "my-copy.json").exists()
    assert not (tmp_path / "graphs" / "My Copy.json").exists()
    assert not (tmp_path.parent / "escape.json").exists()



def test_newer_or_foreign_files_are_refused_with_reasons():
    with pytest.raises(EditError, match="newer NN Designer"):
        parse_design({"format": FORMAT, "version": 99, "graph": {"nodes": [], "edges": []}})
    with pytest.raises(EditError, match="not an NN Designer file"):
        parse_design({"name": "my-package", "dependencies": {}})
    with pytest.raises(EditError, match="invalid"):
        parse_design({"graph": {"nodes": [{"id": "bad id", "op": "ReLU"}], "edges": []}})
    graph, _, _ = parse_design({"nodes": [{"id": "x", "op": "Input", "params": {"shape": ["B", 4]},
                                            "pos": "garbage"}], "edges": []})
    assert graph.nodes["x"].pos is None  # junk positions are dropped, not trusted


def test_rename_duplicate_delete_and_restore(tmp_path):
    ws = mlp_workspace(tmp_path)
    events = []
    ws.subscribe(events.append)

    ws.rename_document("net", "Tiny MLP")
    assert "tiny-mlp" in ws.docs and ws.get("tiny-mlp").graph.name == "Tiny MLP"
    assert not (tmp_path / "graphs" / "net.json").exists()
    ws.set_params("fc1", {"out_features": 16}, doc_id="tiny-mlp")
    ws.undo("tiny-mlp")
    assert ws.get("tiny-mlp").graph.name == "Tiny MLP"  # undo keeps the new name

    copy = ws.duplicate_document("tiny-mlp")
    assert copy.id == "tiny-mlp-copy" and ws.active == copy.id
    assert copy.graph.to_dict()["nodes"] == ws.get("tiny-mlp").graph.to_dict()["nodes"]

    trash = ws.delete_document("tiny-mlp")
    assert "tiny-mlp" not in ws.docs and trash.parent == tmp_path / "trash"
    assert not (tmp_path / "history" / "tiny-mlp.json").exists()
    restored = ws.restore_from_trash(trash.name)
    assert restored.id == "tiny-mlp" and not trash.exists()
    assert ws.undo("tiny-mlp") == 1  # history came back with it
    assert [e["type"] for e in events][:3] == ["renamed", "changed", "changed"]
    assert {"deleted", "created"} <= {e["type"] for e in events}


def test_save_file_never_clobbers_other_files(tmp_path):
    ws = mlp_workspace(tmp_path / "ws")
    out = tmp_path / "design.json"
    ws.save_file("net", out)
    other = Workspace(tmp_path / "other").open_file(out)
    assert other.graph.nodes["fc1"].params["out_features"] == 32
    ws.save_file("net", out)  # overwriting its own kind of file is fine

    package = tmp_path / "package.json"
    package.write_text('{"name": "app"}')
    with pytest.raises(EditError, match="not overwritten"):
        ws.save_file("net", package)
    with pytest.raises(EditError, match=".json"):
        ws.save_file("net", tmp_path / "model.py")
    assert package.read_text() == '{"name": "app"}'


def test_exported_code_cannot_be_hijacked_by_a_shared_file():
    g = build_template("mlp")
    g.name = 'x"""\nraise SystemExit("ran code from the file")\n"""'
    g.meta["papers"] = [{"title": 'a"""', "url": "b\\"}]
    exec(compile(generate_code(g), "export.py", "exec"), {"__name__": "export"})  # defines classes only


def test_mcp_file_tools(tmp_path):
    ws = Workspace(tmp_path / "ws")
    mcp = create_server(ws)
    call = lambda name, args: asyncio.run(mcp.call_tool(name, args))  # noqa: E731
    call("new_graph", {"template": "mlp", "name": "net"})
    with pytest.raises(ToolError, match="absolute path"):
        call("save_graph", {"path": "net.json"})
    target = tmp_path / "net.json"
    call("save_graph", {"path": str(target)})
    call("rename_graph", {"new_name": "renamed"})
    call("duplicate_graph", {})
    deleted = str(call("delete_graph", {"graph": "renamed"}))
    assert "trash" in deleted and "renamed" not in ws.docs
    call("open_graph", {"path": str(target)})
    assert "net" in ws.docs
    listing = str(call("list_graphs", {}))
    assert "workspace:" in listing


def test_canvas_file_endpoints(tmp_path):
    ws = Workspace(tmp_path)
    mcp = create_server(ws)
    add_web_routes(mcp, ws, "127.0.0.1", 8765)
    c = TestClient(mcp.streamable_http_app(host="127.0.0.1"), base_url="http://127.0.0.1:8765")

    doc = c.post("/api/graphs", json={"template": "lenet5"}).json()
    design = c.get(f"/api/graphs/{doc['id']}/file").json()
    assert design["format"] == FORMAT

    opened = c.post("/api/open", json={"design": design, "filename": "shared.json"}).json()
    assert opened["id"] == "lenet5-2" and opened["inference"]["total_params"] == 61706
    bad = c.post("/api/open", json={"design": {"hello": 1}, "filename": "x.json"})
    assert bad.status_code == 400 and "not an NN Designer file" in bad.json()["error"]

    renamed = c.post(f"/api/graphs/{opened['id']}/rename", json={"name": "LeNet copy"}).json()
    assert renamed["id"] == "lenet-copy"
    r = c.post("/api/graphs/lenet-copy/delete", json={}).json()
    assert "lenet-copy" not in [g["id"] for g in r["state"]["graphs"]]
    assert c.post("/api/trash/restore", json={"trash": r["trash"]}).json()["id"] == "lenet-copy"
    assert c.post("/api/trash/restore", json={"trash": "../graphs/lenet5.json"}).status_code == 400
    assert c.get("/api/state").json()["workspace"] == str(tmp_path.resolve())


def test_default_workspace_is_independent_of_the_current_folder(monkeypatch, tmp_path):
    monkeypatch.delenv("NNDESIGNER_WORKSPACE", raising=False)
    monkeypatch.chdir(tmp_path)
    assert default_workspace().name == "NNDesigner" and default_workspace().parent != tmp_path
    monkeypatch.setenv("NNDESIGNER_WORKSPACE", str(tmp_path / "mine"))
    assert default_workspace() == tmp_path / "mine"
