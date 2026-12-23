"""The canvas: the built web app, its JSON API and a live event stream,
served from the same local app as the MCP endpoint.

Requests must come from the server's own origin (checked through the Host and
Origin headers, and JSON bodies only), so other websites open in the browser
cannot drive the API.

The Python client (``nndesigner.connect``) uses the same API; it sends
``X-NNDesigner-Client: python`` so its changes show as Python's in the canvas.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import anyio
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse

from . import images, service, suggest
from .graph import Graph
from .hub import import_from_hub
from .lab import get_lab
from .store import Workspace
from .templates import build_template

WEB_DIR = Path(__file__).parent / "web"


def add_web_routes(mcp: Any, ws: Workspace, host: str, port: int) -> None:
    allowed = {f"{h}:{port}" for h in {host, "127.0.0.1", "localhost"}}

    def refuse(request: Request, write: bool = False) -> Response | None:
        if request.headers.get("host", "") not in allowed:
            return JSONResponse({"error": "unexpected Host header"}, status_code=403)
        origin = request.headers.get("origin")
        if origin and origin.split("://", 1)[-1] not in allowed:
            return JSONResponse({"error": "cross-origin requests are not allowed"}, status_code=403)
        if write and not request.headers.get("content-type", "").startswith("application/json"):
            return JSONResponse({"error": "send JSON"}, status_code=415)
        return None

    def author_of(request: Request) -> str:
        """Who a change is from, for the activity log: the canvas, or a Python script."""
        return "python" if request.headers.get("x-nndesigner-client") == "python" else "user"

    def route(path: str, method: str = "GET"):
        """Register a JSON API route; ValueErrors become 400s with their message.
        The handler gets the body with ``author`` set by the server, never the client."""
        def deco(fn):
            async def endpoint(request: Request) -> Response:
                bad = refuse(request, write=method == "POST")
                if bad:
                    return bad
                body: dict = {}
                if method == "POST":
                    try:
                        body = await request.json()
                    except ValueError:
                        return JSONResponse({"error": "invalid JSON"}, status_code=400)
                    if not isinstance(body, dict):
                        return JSONResponse({"error": "expected a JSON object"}, status_code=400)
                body["author"] = author_of(request)
                try:
                    result = await anyio.to_thread.run_sync(lambda: fn(request.path_params, body))
                except KeyError as e:
                    return JSONResponse({"error": f"missing field {e}"}, status_code=400)
                except ValueError as e:
                    return JSONResponse({"error": str(e)}, status_code=400)
                except OSError as e:
                    return JSONResponse({"error": f"{e.strerror or e}: {e.filename or ''}"}, status_code=500)
                return JSONResponse(result)
            mcp.custom_route(path, methods=[method], include_in_schema=False)(endpoint)
            return fn
        return deco

    def doc_view(doc_id: str) -> dict:
        return service.document_json(ws, ws.get(doc_id))

    # ----- reads ---------------------------------------------------------
    @route("/api/state")
    def state(params, body):
        return service.state_json(ws)

    @route("/api/catalog")
    def catalog(params, body):
        return service.catalog_json()

    @route("/api/graphs/{doc_id}")
    def graph(params, body):
        return doc_view(params["doc_id"])

    @route("/api/graphs/{doc_id}/file")
    def design_file(params, body):
        return ws.get(params["doc_id"]).to_dict()

    @route("/api/graphs/{doc_id}/code")
    def code(params, body):
        text, _ = service.export_code(ws, ws.get(params["doc_id"]))
        return {"code": text}

    # ----- writes --------------------------------------------------------
    @route("/api/graphs", "POST")
    def create(params, body):
        template = body.get("template")
        name = body.get("name") or None
        graph = build_template(template, body.get("options"), body.get("preset"), name) if template \
            else Graph(name or "untitled")
        doc = ws.add_document(name or graph.name, graph, author=body["author"])
        return doc_view(doc.id)

    @route("/api/import", "POST")
    def import_model(params, body):
        r = import_from_hub(str(body["source"]))
        doc = ws.add_document(r.repo_id.split("/")[-1], r.graph, structure=r.tree, info=r.info(), author=body["author"])
        return doc_view(doc.id)

    @route("/api/open", "POST")
    def open_design(params, body):
        name = str(body.get("filename") or "graph").rsplit(".", 1)[0]
        doc = ws.add_design(body["design"], name, author=body["author"])
        return doc_view(doc.id)

    @route("/api/graphs/{doc_id}/rename", "POST")
    def rename_graph(params, body):
        doc = ws.rename_document(params["doc_id"], str(body["name"]), author=body["author"])
        return doc_view(doc.id)

    @route("/api/graphs/{doc_id}/duplicate", "POST")
    def duplicate_graph(params, body):
        doc = ws.duplicate_document(params["doc_id"], body.get("name") or None, author=body["author"])
        return doc_view(doc.id)

    @route("/api/graphs/{doc_id}/delete", "POST")
    def delete_graph(params, body):
        trash = ws.delete_document(params["doc_id"], author=body["author"])
        return {"trash": trash.name if trash else None, "state": service.state_json(ws)}

    @route("/api/trash/restore", "POST")
    def restore(params, body):
        doc = ws.restore_from_trash(str(body["trash"]), author=body["author"])
        return doc_view(doc.id)

    # ----- the language-model stack: tokenizer, training, generation ------
    lab = get_lab(ws)

    @route("/api/graphs/{doc_id}/explain", "POST")
    def explain(params, body):
        return service.explain_node(ws.get(params["doc_id"]), str(body["node"]), body.get("block") or None)

    @route("/api/graphs/{doc_id}/suggest", "POST")
    def suggestions(params, body):
        return suggest.suggest(ws.get(params["doc_id"]), str(body["node"]), body.get("block") or None)

    @route("/api/graphs/{doc_id}/attention", "POST")
    def attention(params, body):
        return lab.attention(params["doc_id"], body.get("node") or None, body.get("block") or None,
                             str(body.get("prompt") or ""), int(body.get("max_tokens") or 48),
                             passes=body.get("passes") or None)

    @route("/api/graphs/{doc_id}/routing", "POST")
    def routing(params, body):
        return lab.routing(params["doc_id"], body.get("node") or None, body.get("block") or None,
                           str(body.get("prompt") or ""), int(body.get("max_tokens") or 48),
                           passes=body.get("passes") or None)

    @route("/api/graphs/{doc_id}/flow", "POST")
    def flow(params, body):
        return lab.flow(params["doc_id"], str(body.get("prompt") or ""), target=body.get("target"),
                        cuts=body.get("cuts") or None, effects=body.get("effects") is not False,
                        max_tokens=int(body.get("max_tokens") or 24), passes=body.get("passes") or None)

    @route("/api/graphs/{doc_id}/kv_cache", "POST")
    def kv_cache(params, body):
        return lab.kv_cache(params["doc_id"], str(body.get("prompt") or ""),
                            new_tokens=int(body.get("new_tokens") or 8), passes=body.get("passes") or None)

    @route("/api/graphs/{doc_id}/stack")
    def stack(params, body):
        return lab.stack(params["doc_id"])

    @route("/api/graphs/{doc_id}/tokenizer", "POST")
    def set_tokenizer(params, body):
        size = body.get("vocab_size")
        lab.set_tokenizer(params["doc_id"], str(body["kind"]), vocab_size=int(size) if size else None,
                          dataset=body.get("dataset") or None, repo=body.get("repo") or None,
                          fit_model=bool(body.get("fit_model")), author=body["author"])
        return {"stack": lab.stack(params["doc_id"]), "doc": doc_view(params["doc_id"])}

    @route("/api/graphs/{doc_id}/tokenize", "POST")
    def tokenize(params, body):
        return lab.tokenize(params["doc_id"], str(body.get("text", ""))[:20000])

    @route("/api/graphs/{doc_id}/train", "POST")
    def train(params, body):
        if body.get("action") == "stop":
            lab.stop()
        else:
            settings = body.get("settings") or {}
            if not isinstance(settings, dict):
                raise ValueError("settings must be an object")
            lab.start(params["doc_id"], settings, fresh=bool(body.get("fresh")), author=body["author"])
        return lab.stack(params["doc_id"])

    @route("/api/training")
    def training(params, body):
        return {"run": lab.status()}

    @route("/api/graphs/{doc_id}/generate", "POST")
    def generate(params, body):
        def opt(key, cast):
            v = body.get(key)
            return None if v in (None, "") else cast(v)
        temperature = opt("temperature", float)
        return lab.generate(params["doc_id"], str(body.get("prompt", "")), opt("max_new_tokens", int) or 100,
                            0.8 if temperature is None else temperature,
                            opt("top_k", int), opt("top_p", float), opt("seed", int), passes=body.get("passes") or None)

    @route("/api/graphs/{doc_id}/weights/forget", "POST")
    def forget(params, body):
        lab.forget_weights(params["doc_id"], author=body["author"])
        return lab.stack(params["doc_id"])

    @route("/api/datasets")
    def datasets(params, body):
        return {"datasets": lab.datasets.list()}

    @route("/api/datasets", "POST")
    def add_dataset(params, body):
        name = lab.datasets.add(str(body["name"]), str(body["text"]))
        return {"name": name, "datasets": lab.datasets.list()}

    # ----- image classifiers ----------------------------------------------
    @route("/api/images")
    def image_datasets(params, body):
        return {"datasets": images.listing()}

    @route("/api/images/{name}/samples")
    def image_samples(params, body):
        return lab.image_samples(params["name"])

    @route("/api/images/{name}/download", "POST")
    def download_images(params, body):
        return lab.download_images(params["name"])

    def picture(body: dict) -> dict:
        index = body.get("index")
        return {"index": None if index in (None, "") else int(index), "pixels": body.get("pixels"),
                "dataset": body.get("dataset") or None}

    @route("/api/graphs/{doc_id}/classify", "POST")
    def classify(params, body):
        return lab.classify(params["doc_id"], **picture(body))

    @route("/api/graphs/{doc_id}/evaluate", "POST")
    def evaluate(params, body):
        return lab.evaluate_images(params["doc_id"], body.get("dataset") or None, int(body.get("limit") or 2000))

    @route("/api/graphs/{doc_id}/features", "POST")
    def features(params, body):
        return lab.feature_maps(params["doc_id"], str(body["node"]), body.get("block") or None,
                                max_channels=int(body.get("max_channels") or 64), **picture(body))

    @route("/api/graphs/{doc_id}/activate", "POST")
    def activate(params, body):
        ws.use(params["doc_id"], body["author"])
        return {"ok": True}

    @route("/api/graphs/{doc_id}/forward", "POST")
    def forward(params, body):
        return service.run_forward(ws.get(params["doc_id"]), int(body.get("batch_size", 2)),
                                   int(body.get("seq_len", 8)))

    @route("/api/graphs/{doc_id}/edit", "POST")
    def edit(params, body):
        doc_id, block, a, who = params["doc_id"], body.get("block"), body["action"], body["author"]
        result: Any = None
        if a == "add_layer":
            result = ws.add_layer(body["op"], body.get("params"), body.get("inputs"), body.get("id"), block,
                                  doc_id, who, body.get("pos"), bool(body.get("insert")), body.get("before"))
        elif a == "connect":
            ws.connect(body["src"], body["dst"], body.get("port"), block, doc_id, who, bool(body.get("replace")))
        elif a == "remove":
            for target in body["targets"]:
                ws.remove(target, block, doc_id, who)
        elif a == "set_params":
            ws.set_params(body["node"], body["params"], block, doc_id, who)
        elif a == "rename":
            ws.rename(body["node"], body["new_id"], block, doc_id, who)
        elif a == "create_block":
            result = ws.create_block(body["name"], int(body.get("inputs", 1)), doc_id, who)
        elif a == "layout":
            ws.set_positions(body["positions"], block, doc_id, who)
        elif a in ("undo", "redo"):
            result = getattr(ws, a)(doc_id, int(body.get("steps", 1)), who)
        elif a == "resize":
            result = service.resize_document(ws, doc_id, body["options"], who)
        else:
            raise ValueError(f"unknown action {a!r}")
        return {"result": result, "doc": doc_view(doc_id)}

    # ----- trained weights, for the Python client --------------------------
    async def weights(request: Request) -> Response:
        """The graph's trained weights in safetensors format (no pickle, so loading them runs no code)."""
        bad = refuse(request)
        if bad:
            return bad
        from safetensors.torch import save

        def read() -> bytes | None:
            state = lab.weights_state(request.path_params["doc_id"])
            if state is None:
                return None
            # tied weights share memory, which safetensors does not store
            return save({k: v.detach().clone().contiguous() for k, v in state.items()})

        try:
            data = await anyio.to_thread.run_sync(read)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        if data is None:
            return JSONResponse({"error": "this graph has no trained weights yet"}, status_code=404)
        return Response(data, media_type="application/octet-stream")

    mcp.custom_route("/api/graphs/{doc_id}/weights", methods=["GET"], include_in_schema=False)(weights)

    # ----- live events -----------------------------------------------------
    async def events(request: Request) -> Response:
        bad = refuse(request)
        if bad:
            return bad
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue(maxsize=500)

        def put(event: dict) -> None:
            if not queue.full():
                queue.put_nowait(event)

        unsubscribe = ws.subscribe(lambda e: loop.call_soon_threadsafe(put, e))

        async def stream():
            try:
                yield "retry: 2000\n\n"
                while not await request.is_disconnected():
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15)
                        yield f"data: {json.dumps(event)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": ping\n\n"
            finally:
                unsubscribe()

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    mcp.custom_route("/api/events", methods=["GET"], include_in_schema=False)(events)

    # ----- static files ----------------------------------------------------
    async def index(request: Request) -> Response:
        bad = refuse(request)
        if bad:
            return bad
        page = WEB_DIR / "index.html"
        if not page.exists():
            return Response("The canvas is not built yet: run `npm install && npm run build` in frontend/.",
                            media_type="text/plain", status_code=503)
        return FileResponse(page, headers={"Cache-Control": "no-cache"})

    async def asset(request: Request) -> Response:
        root = (WEB_DIR / "assets").resolve()
        path = (root / request.path_params["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            return Response("not found", status_code=404)
        return FileResponse(path, headers={"Cache-Control": "public, max-age=31536000, immutable"})

    async def favicon(request: Request) -> Response:
        path = WEB_DIR / "favicon.svg"
        return FileResponse(path) if path.exists() else Response(status_code=404)

    mcp.custom_route("/", methods=["GET"], include_in_schema=False)(index)
    mcp.custom_route("/assets/{path:path}", methods=["GET"], include_in_schema=False)(asset)
    mcp.custom_route("/favicon.svg", methods=["GET"], include_in_schema=False)(favicon)
