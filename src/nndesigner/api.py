"""Use NN Designer from Python.

Two ways in:

* ``load`` and ``template`` give a :class:`Design` with no app running:
  read its shapes and parameter count, build the PyTorch model, export its
  code, save it.
* ``connect`` drives a running app (``nndesigner serve``): edits, training,
  generation and attention happen there and show live on the canvas.

    import nndesigner as nd

    model = nd.load("adder.json").module()      # a plain torch.nn.Module
    app = nd.connect()
    g = app.graph("adder")
    g.train(steps=500)
    print(g.generate("37+45="))
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .store import Document, parse_design, read_json

if TYPE_CHECKING:
    import torch

    from .client import App
    from .compile import GraphModule


class Design:
    """A model design: its graph, shapes and parameter count, and the trained
    weights when it came from an app that trained it."""

    def __init__(self, doc: Document, weights: dict | None = None):
        if not doc.editable:
            raise ValueError(f"{doc.id!r} is a structure view of an imported model, not a graph that can be built")
        self._doc = doc
        self.weights = weights

    @property
    def name(self) -> str:
        return self._doc.id

    @property
    def graph(self):
        return self._doc.graph

    @property
    def info(self) -> dict:
        return self._doc.info

    @property
    def params(self) -> int:
        """Number of trainable parameters (tied weights counted once)."""
        return self._doc.inference.total_params

    @property
    def problems(self) -> list[str]:
        """Shape problems that stop the model from building; empty when it builds."""
        return list(self._doc.inference.errors)

    def summary(self) -> str:
        """Every layer with its output shape and parameter count."""
        from .summary import graph_summary
        return graph_summary(self._doc)

    def module(self, weights: bool = True) -> GraphModule:
        """The PyTorch model (an ``nn.Module``, in training mode like any new
        module), with the trained weights loaded when there are any."""
        from .compile import GraphModule
        from .lab import load_compatible

        model = GraphModule(self.graph, self._doc.inference)
        if weights and self.weights:
            loaded, total = load_compatible(model, self.weights)
            if loaded < total:
                warnings.warn(f"the graph changed since training: {total - loaded} of {total} weight tensors "
                              "did not match and keep their random start", stacklevel=2)
        return model

    def example_inputs(self, batch: int = 2, seq: int = 8) -> list[torch.Tensor]:
        """Random inputs of the right shapes ('B' is batch, 'T' is seq)."""
        from .compile import example_inputs
        return example_inputs(self.graph, self._doc.inference, batch, seq)

    def code(self) -> str:
        """A standalone, readable PyTorch file for this model."""
        from .codegen import generate_code
        return generate_code(self.graph, self._doc.inference)

    def to_dict(self) -> dict:
        """The design file's contents."""
        return self._doc.to_dict()

    def save(self, path: str | Path) -> Path:
        """Write the design file (the graph, not the weights)."""
        path = Path(path)
        if path.suffix != ".json":
            path = path.with_suffix(".json")
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return path

    def __repr__(self) -> str:
        from .ops import human_count
        state = ", trained" if self.weights else ""
        issues = f", {len(self.problems)} problem(s)" if self.problems else ""
        return f"<Design {self.name!r}: {human_count(self.params)} parameters{state}{issues}>"

    def __str__(self) -> str:
        return self.summary()


def load(source: str | Path | dict[str, Any]) -> Design:
    """A design from a saved file (``.json``) or from a file's contents."""
    if isinstance(source, dict):
        d, name = source, str(source.get("id") or "graph")
    else:
        path = Path(source)
        d, name = read_json(path), path.stem
    graph, structure, info = parse_design(d)
    return Design(Document(name, graph=graph, structure=structure, info=info))


def template(name: str, preset: str | None = None, **options: Any) -> Design:
    """A design built from a template, e.g. ``template("llama", d_model=128)``.
    ``list_templates()`` lists them; ``nndesigner templates`` describes each."""
    from .templates import build_template
    return Design(Document(name, graph=build_template(name, options or None, preset)))


def list_templates() -> list[str]:
    """Names of the built-in templates."""
    from .templates import TEMPLATES
    return sorted(TEMPLATES)


def connect(url: str = "http://127.0.0.1:8765", timeout: float = 120.0) -> App:
    """Connect to a running app (``nndesigner serve``) on this machine."""
    from .client import App
    return App(url, timeout=timeout)
