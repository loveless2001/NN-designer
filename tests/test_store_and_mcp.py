import asyncio
import json

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from nndesigner.graph import Graph
from nndesigner.mcp_server import create_server
from nndesigner.store import EditError, Workspace


def test_failed_edit_leaves_graph_untouched_and_undo_redo(tmp_path):
    ws = Workspace(tmp_path)
    ws.add_document("g", Graph("g"))
    ws.add_layer("Input", {"shape": ["B", 4]}, node_id="x")
    ws.add_layer("Linear", {"out_features": 2}, ["x"], node_id="fc")
    before = ws.get().graph.to_dict()
    with pytest.raises(EditError, match="already exists"):
        ws.add_layer("ReLU", {}, ["fc"], node_id="fc")
    with pytest.raises(EditError, match="no node 'nope'"):
        ws.connect("nope", "fc")
    assert ws.get().graph.to_dict() == before

    ws.set_params("fc", {"out_features": 3})
    assert ws.undo() == 1
    assert ws.get().graph.nodes["fc"].params["out_features"] == 2
    assert ws.redo() == 1
    assert ws.get().graph.nodes["fc"].params["out_features"] == 3
    assert [c.author for c in ws.get().log][-1] == "user"


def test_workspace_persists_and_reloads(tmp_path):
    ws = Workspace(tmp_path)
    ws.add_document("saved", Graph("saved"))
    ws.add_layer("Input", {"shape": ["B", 4]}, node_id="x")
    reloaded = Workspace(tmp_path)
    assert "x" in reloaded.get("saved").graph.nodes


def test_events_reach_subscribers():
    ws = Workspace()
    seen = []
    ws.subscribe(seen.append)
    ws.add_document("g", Graph("g"))
    ws.add_layer("Input", {"shape": ["B", 4]}, node_id="x")
    assert [e["type"] for e in seen] == ["created", "changed"]
    assert seen[-1]["author"] == "agent" and seen[-1]["summary"] == "add Input x"


def test_read_only_documents_refuse_edits():
    ws = Workspace()
    ws.add_document("tree", structure={"name": "m", "params": 0})
    with pytest.raises(EditError, match="read-only"):
        ws.add_layer("ReLU")


def _text(result) -> str:
    return "\n".join(c.text for c in result.content if hasattr(c, "text"))


def test_mcp_tool_flow(tmp_path):
    ws = Workspace(tmp_path)
    mcp = create_server(ws)

    async def call(tool, **args):
        return _text(await mcp.call_tool(tool, args))

    async def flow():
        names = {t.name for t in await mcp.list_tools()}
        assert {"add_layer", "import_model", "export_code", "resize_model", "test_forward"} <= names
        await call("new_graph", name="net")
        await call("add_layer", op="Input", params={"shape": ["B", 1, 28, 28]}, id="img")
        out = await call("add_layer", op="Conv2d", params={"out_channels": 4, "kernel_size": 3}, inputs=["img"])
        assert "-> [B, 4, 26, 26]" in out
        with pytest.raises(ToolError, match="needs 'out_features'"):
            await call("add_layer", op="Linear", inputs=["img"])
        await call("add_layer", op="Flatten", inputs=["conv2d1"], id="flat")
        await call("add_layer", op="Linear", params={"out_features": 10}, inputs=["flat"], id="head")
        ran = await call("test_forward")
        assert "output shape(s): (2, 10)" in ran
        assert "shape check: all 4 layers output the shapes the designer predicted" in ran
        assert "saved to" in await call("export_code", save=True)
        assert "agent: add Linear head" in await call("history")

        await call("new_graph", template="gpt", preset="gpt2-medium")
        with pytest.raises(ToolError, match="too large"):
            await call("test_forward")
        resized = await call("resize_model", options={"n_layers": 1, "d_model": 64, "n_heads": 2,
                                                      "vocab_size": 128, "context": 32})
        assert "355M ->" in resized
        assert "(2, 8, 128)" in await call("test_forward")

    asyncio.run(flow())
    assert (tmp_path / "exports" / "net.py").exists()
    assert json.loads((tmp_path / "graphs" / "net.json").read_text())["graph"]["nodes"]
