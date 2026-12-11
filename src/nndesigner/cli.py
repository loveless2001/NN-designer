"""Command line: ``nndesigner serve | templates | show | doctor``."""
from __future__ import annotations

import argparse
import ipaddress
import logging
import os
import sys
from pathlib import Path


class _DroppedConnections(logging.Filter):
    """On Windows, asyncio logs a traceback whenever a client drops a connection
    instead of closing it (a reloaded canvas, an MCP client going away). Nothing
    is lost, so keep these out of the server's output."""

    def filter(self, record: logging.LogRecord) -> bool:
        exc = record.exc_info[1] if record.exc_info else None
        return not isinstance(exc, ConnectionResetError)


def default_workspace() -> Path:
    """Find the configured workspace, an existing legacy workspace, or the home default."""
    env = os.environ.get("NNDESIGNER_WORKSPACE")
    if env:
        return Path(env).expanduser()
    legacy = Path.cwd() / "nnd_workspace"
    if (legacy / "graphs").is_dir():
        return legacy
    return Path.home() / "NNDesigner"


def _load_source(source: str, preset: str | None):
    """A template id, a saved graph .json file, or a Hugging Face link/repo."""
    from .hub import import_from_hub
    from .store import Document, read_json, parse_design
    from .templates import TEMPLATES, build_template

    if source in TEMPLATES:
        return Document(source, graph=build_template(source, preset=preset))
    path = Path(source)
    if path.suffix == ".json" and path.exists():
        graph, structure, info = parse_design(read_json(path))
        return Document(path.stem, graph=graph, structure=structure, info=info)
    r = import_from_hub(source)
    return Document(r.repo_id.split("/")[-1], graph=r.graph, structure=r.tree, info=r.info())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nndesigner", description="Neural-network designer with an MCP server")
    sub = parser.add_subparsers(dest="cmd", required=True)

    serve = sub.add_parser("serve", help="run the MCP server (and canvas API) on localhost")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--workspace", help="folder for graphs and exports (default: $NNDESIGNER_WORKSPACE, "
                                          "an existing ./nnd_workspace, or ~/NNDesigner)")
    serve.add_argument("--open", action="store_true", help="open the canvas in your browser")

    sub.add_parser("templates", help="list built-in templates")

    show = sub.add_parser("show", help="summarize a template, saved graph or Hugging Face model")
    show.add_argument("source", help="template id, graph .json file, or Hugging Face link / repo id")
    show.add_argument("--preset", help="template preset")
    show.add_argument("--export", metavar="FILE.py", help="also write PyTorch code to this file")

    doctor = sub.add_parser("doctor", help="check which CPU/GPU can run models here, and how to enable a GPU")
    doctor.add_argument("--json", action="store_true", help="print the report as JSON")
    doctor.add_argument("--quick", action="store_true", help="skip the device checks and throughput estimate")

    args = parser.parse_args(argv)
    if args.cmd == "doctor":
        from . import doctor as doc
        argv_doctor = (["--json"] if args.json else []) + (["--quick"] if args.quick else [])
        return doc.main(argv_doctor)
    if args.cmd == "templates":
        from .summary import templates_catalog
        print(templates_catalog())
        return 0
    if args.cmd == "show":
        from .summary import card_text, graph_summary
        try:
            doc = _load_source(args.source, args.preset)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        card = card_text(doc.info)
        if card and doc.editable:
            print(card + "\n")
        print(graph_summary(doc))
        if args.export:
            if not doc.editable:
                print("error: a read-only structure view cannot be exported as code", file=sys.stderr)
                return 1
            from .codegen import generate_code
            Path(args.export).write_text(generate_code(doc.graph, doc.inference), encoding="utf-8")
            print(f"\nwrote {args.export}")
        return 0

    # serve
    import uvicorn

    from .mcp_server import create_server
    from .store import Workspace

    try:
        loopback = ipaddress.ip_address(args.host).is_loopback
    except ValueError:
        loopback = args.host == "localhost"
    if not loopback:
        print(f"refusing to listen on {args.host}: the server edits files and runs models, so it only "
              "listens on localhost", file=sys.stderr)
        return 1
    from .web import add_web_routes

    workspace = Path(args.workspace).expanduser() if args.workspace else default_workspace()
    ws = Workspace(workspace)
    mcp = create_server(ws)
    add_web_routes(mcp, ws, args.host, args.port)
    app = mcp.streamable_http_app(host=args.host)
    base = f"http://{args.host}:{args.port}"
    print(f"NN Designer canvas:     {base}/")
    print(f"MCP endpoint:           {base}/mcp")
    print(f"workspace: {workspace.resolve()} ({len(ws.docs)} graph(s) loaded)")
    print(f"connect Claude Code with:  claude mcp add --transport http nn-designer {base}/mcp")
    if args.open:
        import threading
        import webbrowser
        threading.Timer(1.0, webbrowser.open, [f"{base}/"]).start()
    logging.getLogger("asyncio").addFilter(_DroppedConnections())
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", timeout_graceful_shutdown=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
