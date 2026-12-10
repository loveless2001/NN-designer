"""NN Designer: design small neural networks visually, with a local MCP server
so coding agents can build, inspect, import and export models alongside you.

From Python::

    import nndesigner as nd
    d = nd.template("llama", d_model=128)   # or nd.load("design.json")
    model = d.module()                       # a torch.nn.Module
    app = nd.connect()                       # a running `nndesigner serve`
    app.graph("adder").generate("37+45=")
"""

__version__ = "0.1.0"

__all__ = ["AppError", "Design", "connect", "list_templates", "load", "template"]


def __getattr__(name: str):
    # Loaded on first use, so the command line starts without importing PyTorch
    if name == "AppError":
        from .client import AppError
        return AppError
    if name in __all__:
        from . import api
        return getattr(api, name)
    raise AttributeError(f"module 'nndesigner' has no attribute {name!r}")
