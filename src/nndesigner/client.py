"""Drive a running NN Designer app from Python, through its local HTTP API.

Changes made here show live on the canvas, marked as Python's in the
activity panel. Get an :class:`App` with ``nndesigner.connect()``.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from .api import Design, load
from .store import Document, parse_design

if TYPE_CHECKING:
    import torch

    from .compile import GraphModule

HEADERS = {"X-NNDesigner-Client": "python"}
ACTIVE = ("starting", "preparing", "running")


class AppError(RuntimeError):
    """The app refused a request; the message says why."""


class App:
    """A running app. ``graph(name)`` gives a :class:`RemoteGraph` to work on."""

    def __init__(self, url: str = "http://127.0.0.1:8765", *, timeout: float = 120.0,
                 http: httpx.Client | None = None):
        self.url = url.rstrip("/")
        self._http = http or httpx.Client(base_url=self.url, timeout=timeout)
        self._http.headers.update(HEADERS)
        self.workspace = self.state()["workspace"]  # fails early, with a reason, if no app is there

    def _call(self, method: str, path: str, body: dict | None = None, *, raw: bool = False) -> Any:
        try:
            r = self._http.request(method, path, json=body if method == "POST" else None)
        except httpx.ConnectError:
            raise AppError(f"no NN Designer app at {self.url}: start one with `nndesigner serve`") from None
        if r.status_code >= 400:
            try:
                msg = r.json().get("error")
            except ValueError:
                msg = r.text[:300]
            raise AppError(msg or f"HTTP {r.status_code}")
        return r.content if raw else r.json()

    def _get(self, path: str) -> Any:
        return self._call("GET", path)

    def _post(self, path: str, body: dict | None = None) -> Any:
        return self._call("POST", path, body or {})

    # ----- graphs ----------------------------------------------------------
    def state(self) -> dict:
        """The open graphs and which one the canvas shows."""
        return self._get("/api/state")

    def graphs(self) -> list[str]:
        """Ids of the open graphs."""
        return [g["id"] for g in self.state()["graphs"]]

    def graph(self, name: str | None = None) -> RemoteGraph:
        """An open graph by id; without one, the graph the canvas shows."""
        if name is None:
            name = self.state()["active"]
            if name is None:
                raise AppError("no graph is open")
        self._get(f"/api/graphs/{name}")  # check it exists
        return RemoteGraph(self, name)

    def create(self, name: str, template: str | None = None, preset: str | None = None,
               **options: Any) -> RemoteGraph:
        """A new graph, empty or from a template, e.g. ``create("tiny", "llama", d_model=64)``."""
        doc = self._post("/api/graphs", {"name": name, "template": template, "preset": preset,
                                         "options": options or None})
        return RemoteGraph(self, doc["id"])

    def open(self, design: Design | str | Path | dict, name: str | None = None) -> RemoteGraph:
        """Open a design in the app: a :class:`Design`, a saved file or its contents."""
        if isinstance(design, Design):
            d, name = design.to_dict(), name or design.name
        elif isinstance(design, dict):
            d = design
        else:
            d, name = load(design).to_dict(), name or Path(design).stem
        if name:
            d = {**d, "id": name}  # the app names the graph after the file's id
        doc = self._post("/api/open", {"design": d, "filename": name or str(d.get("id") or "graph")})
        return RemoteGraph(self, doc["id"])

    def import_model(self, source: str) -> RemoteGraph:
        """Import a Hugging Face model by link or repo id (reads its config only)."""
        return RemoteGraph(self, self._post("/api/import", {"source": source})["id"])

    # ----- data and training ------------------------------------------------
    def datasets(self) -> list[dict]:
        return self._get("/api/datasets")["datasets"]

    def add_dataset(self, name: str, text: str) -> str:
        """Add training text; returns the dataset's name."""
        return self._post("/api/datasets", {"name": name, "text": text})["name"]

    def image_datasets(self) -> list[dict]:
        """Picture datasets for classifiers: drawn here, or downloaded once."""
        return self._get("/api/images")["datasets"]

    def training(self) -> dict | None:
        """The current or last training run, if any."""
        return self._get("/api/training")["run"]

    def __repr__(self) -> str:
        return f"<NN Designer app at {self.url}: {', '.join(self.graphs()) or 'no graphs'}>"


class RemoteGraph:
    """A graph open in the app. Edits show on the canvas as they happen."""

    def __init__(self, app: App, graph_id: str):
        self.app = app
        self.id = graph_id

    def _path(self, tail: str = "") -> str:
        return f"/api/graphs/{self.id}{tail}"

    def _edit(self, action: str, **body: Any) -> Any:
        return self.app._post(self._path("/edit"), {"action": action, **body})["result"]

    # ----- reading ---------------------------------------------------------
    def view(self) -> dict:
        """The graph with every layer's shapes, as the canvas sees it."""
        return self.app._get(self._path())

    @property
    def params(self) -> int:
        return self.view()["inference"]["total_params"]

    def design(self, weights: bool = True) -> Design:
        """A local copy of the design, with its trained weights if it has any."""
        d = self.app._get(self._path("/file"))
        graph, structure, info = parse_design(d)
        return Design(Document(self.id, graph=graph, structure=structure, info=info),
                      self.weights() if weights else None)

    def weights(self) -> dict[str, torch.Tensor] | None:
        """The trained weights (a state dict), or None before training."""
        from safetensors.torch import load
        try:
            data = self.app._call("GET", self._path("/weights"), raw=True)
        except AppError as e:
            if "no trained weights" in str(e):
                return None
            raise
        return load(data)

    def module(self, weights: bool = True) -> GraphModule:
        """The PyTorch model, with the trained weights when there are any."""
        return self.design(weights).module(weights)

    def summary(self) -> str:
        return self.design(weights=False).summary()

    def code(self) -> str:
        """A standalone PyTorch file for this model."""
        return self.app._get(self._path("/code"))["code"]

    def show(self) -> RemoteGraph:
        """Switch the canvas to this graph."""
        self.app._post(self._path("/activate"))
        return self

    # ----- editing -----------------------------------------------------------
    def add_layer(self, op: str, inputs: list[str] | str | None = None, *, id: str | None = None,
                  block: str | None = None, insert: bool = False, before: str | None = None,
                  **params: Any) -> str:
        """Add a layer fed by ``inputs``; returns its id. ``insert`` slots it
        between its input and what that fed; ``before="fc2"`` puts it in front
        of layer fc2 instead. E.g. ``add_layer("Linear", "x", out_features=10)``."""
        if isinstance(inputs, str):
            inputs = [inputs]
        return self._edit("add_layer", op=op, params=params, inputs=inputs, id=id, block=block, insert=insert,
                          before=before)

    def suggest(self, node: str, *, block: str | None = None) -> dict:
        """Hints about layer ``node`` and suggestions for what goes after it, in
        front of it, or into it, each checked against the shapes. Pass one of
        ``["suggestions"]`` to :meth:`apply`."""
        return self.app._post(self._path("/suggest"), {"node": node, "block": block})

    def apply(self, suggestion: dict, *, block: str | None = None) -> str | None:
        """Make the edit of a suggestion from :meth:`suggest`; returns the new layer's id, if it adds one."""
        return self._edit(**{**suggestion["edit"], "block": block})

    def connect(self, src: str, dst: str, port: int | None = None, *, block: str | None = None,
                replace: bool = False) -> None:
        self._edit("connect", src=src, dst=dst, port=port, block=block, replace=replace)

    def remove(self, *targets: str, block: str | None = None) -> None:
        """Remove layers by id, or edges written as 'src->dst'."""
        self._edit("remove", targets=list(targets), block=block)

    def set_params(self, node: str, *, block: str | None = None, **params: Any) -> None:
        self._edit("set_params", node=node, params=params, block=block)

    def rename(self, node: str, new_id: str, *, block: str | None = None) -> None:
        self._edit("rename", node=node, new_id=new_id, block=block)

    def resize(self, **options: Any) -> None:
        """Rebuild a template-based model with other options, e.g. ``resize(n_layers=6)``."""
        self._edit("resize", options=options)

    def undo(self, steps: int = 1) -> None:
        self._edit("undo", steps=steps)

    def redo(self, steps: int = 1) -> None:
        self._edit("redo", steps=steps)

    def forward(self, batch_size: int = 2, seq_len: int = 8) -> dict:
        """Build the real model in the app and push random inputs through it.
        ``mismatches`` lists any layer whose real output differs from the shape
        the designer predicted (empty when all ``checked`` layers agree)."""
        return self.app._post(self._path("/forward"), {"batch_size": batch_size, "seq_len": seq_len})

    # ----- language models -------------------------------------------------
    def stack(self) -> dict:
        """Tokenizer, training settings, saved weights and the current run."""
        return self.app._get(self._path("/stack"))

    def set_tokenizer(self, kind: str, *, dataset: str | None = None, vocab_size: int | None = None,
                      repo: str | None = None, fit_model: bool = False) -> dict:
        """byte, char, bpe or huggingface. With fit_model the model's vocabulary is resized to match."""
        return self.app._post(self._path("/tokenizer"), {"kind": kind, "dataset": dataset, "vocab_size": vocab_size,
                                                         "repo": repo, "fit_model": fit_model})["stack"]["tokenizer"]

    def tokenize(self, text: str) -> list[tuple[int, str]]:
        """How the tokenizer splits ``text``: (id, piece) for each token."""
        return [(t["id"], t["text"]) for t in self.app._post(self._path("/tokenize"), {"text": text})["tokens"]]

    def train(self, *, wait: bool = True, fresh: bool = False, progress: bool = True, **settings: Any) -> dict:
        """Train in the app, e.g. ``train(dataset="addition", steps=500, device="auto")``.
        Waits for the end by default, printing progress; interrupting the wait
        stops the run. With ``wait=False`` it returns at once. Returns the run."""
        self.app._post(self._path("/train"), {"settings": settings, "fresh": fresh})
        run = self.app.training()
        if progress and run and run.get("warning"):
            print(f"warning: {run['warning']}", flush=True)
        if not wait:
            return run
        shown, last = -1, 0.0
        try:
            while run and run["status"] in ACTIVE:
                time.sleep(0.5)
                run = self.app.training()
                if progress and run and run["step"] != shown and time.time() - last > 2:
                    shown, last = run["step"], time.time()
                    print(_progress(run), flush=True)
        except KeyboardInterrupt:
            self.stop_training()
            raise
        if run and run["status"] == "failed":
            raise AppError(f"training failed: {run['error']}")
        if progress and run:
            print(_progress(run), flush=True)
        return run

    def stop_training(self) -> None:
        self.app._post(self._path("/train"), {"action": "stop"})

    def forget_weights(self) -> None:
        """Move the trained weights to the trash, so training starts from random."""
        self.app._post(self._path("/weights/forget"))

    def generate(self, prompt: str = "", max_new_tokens: int = 100, *, temperature: float = 0.8,
                 top_k: int | None = None, top_p: float | None = None, seed: int | None = None,
                 passes: dict[str, int] | None = None, details: bool = False) -> str | dict:
        """Continue ``prompt``; returns the new text. ``passes`` runs looped
        blocks more or fewer times, e.g. ``{"core": 8}``. ``details`` returns
        every step's token, its probability and the alternatives it beat."""
        r = self.app._post(self._path("/generate"), {"prompt": prompt, "max_new_tokens": max_new_tokens,
                                                      "temperature": temperature, "top_k": top_k, "top_p": top_p,
                                                      "seed": seed, "passes": passes})
        return r if details else r["text"]

    def routing(self, prompt: str, node: str | None = None, block: str | None = None,
                max_tokens: int = 48, passes: dict[str, int] | None = None) -> dict:
        """Where a mixture of experts sends each token. Adds ``probs``, a
        tensor [calls, tokens, experts] of router probabilities (one call per
        layer), and ``pieces``, the tokens as text, to the app's answer."""
        import torch
        r = self.app._post(self._path("/routing"), {"prompt": prompt, "node": node, "block": block,
                                                     "max_tokens": max_tokens, "passes": passes})
        r["probs"] = torch.tensor([c["probs"] for c in r["calls"]])
        r["pieces"] = [t["text"] for t in r["tokens"]]
        return r

    def attention(self, prompt: str, node: str | None = None, block: str | None = None,
                  max_tokens: int = 48, passes: dict[str, int] | None = None) -> dict:
        """Where each token looks. Adds ``weights``, a tensor [calls, heads,
        query, key] (one call per layer, and per pass of a loop), and
        ``pieces``, the tokens as text, to the app's answer."""
        import torch
        r = self.app._post(self._path("/attention"), {"prompt": prompt, "node": node, "block": block,
                                                       "max_tokens": max_tokens, "passes": passes})
        r["weights"] = torch.tensor([c["heads"] for c in r["calls"]])
        r["pieces"] = [t["text"] for t in r["tokens"]]
        return r

    def flow(self, prompt: str, target: int | None = None, cuts: list | None = None, max_tokens: int = 24,
             passes: dict[str, int] | None = None) -> dict:
        """Which earlier tokens the prediction at token ``target`` (default: the
        last) depends on. Adds tensors [calls, reader, read] to the app's
        answer: ``attention`` (mean over heads) and ``effect``, the share of the
        prediction that moves when only that arrow is cut (nan: not an arrow,
        or cannot reach the target). ``cuts``, a list of [call, reader, read], are cut
        together; ``before`` and ``after`` hold the prediction."""
        import torch
        r = self.app._post(self._path("/flow"), {"prompt": prompt, "target": target, "cuts": _plain(cuts),
                                                  "max_tokens": max_tokens, "passes": passes})
        nan = float("nan")
        r["attention"] = torch.tensor([c["attention"] for c in r["calls"]])
        r["effect"] = torch.tensor([[[nan if v is None else v for v in row] for row in c["effect"]] for c in r["calls"]])
        r["pieces"] = [t["text"] for t in r["tokens"]]
        return r

    def kv_cache(self, prompt: str, new_tokens: int = 8, passes: dict[str, int] | None = None) -> dict:
        """What a KV cache would hold while the model continues ``prompt``: per
        layer (``calls``) the key/value heads and sizes, ``values_per_token``
        overall, and ``steps``, the token each step predicts."""
        return self.app._post(self._path("/kv_cache"), {"prompt": prompt, "new_tokens": new_tokens, "passes": passes})

    # ----- image classifiers ---------------------------------------------
    def classify(self, index: int | None = None, pixels: Any = None, dataset: str | None = None) -> dict:
        """The model's guess for a validation picture (``index``) or your own
        ``pixels`` (a tensor or nested list [H, W] or [C, H, W] of 0-1
        values). Adds ``image`` (uint8 [C, H, W]) and ``probs`` as tensors."""
        r = self.app._post(self._path("/classify"), {"index": index, "pixels": _plain(pixels), "dataset": dataset})
        import torch
        r["image"] = _decode(r["image"], r["shape"])
        r["probs"] = torch.tensor(r["probs"])
        return r

    def evaluate(self, dataset: str | None = None, limit: int = 2000) -> dict:
        """Accuracy on validation pictures, per class, and which classes get
        mixed up. Adds ``confusion`` as a tensor [true class, predicted]."""
        import torch
        r = self.app._post(self._path("/evaluate"), {"dataset": dataset, "limit": limit})
        r["confusion"] = torch.tensor(r["confusion"])
        for item in r["gallery"] + r["mistakes"]:
            item["image"] = _decode(item["image"], r["shape"])
        return r

    def feature_maps(self, node: str, block: str | None = None, index: int | None = None, pixels: Any = None,
                     dataset: str | None = None, max_channels: int = 64) -> dict:
        """What layer ``node`` outputs for one picture. Adds ``maps`` to each
        call: a tensor [channels, H, W] (8-bit precision), or [features] for a
        flat layer; and ``filters``, a Conv2d's learned kernels, if any."""
        import torch
        r = self.app._post(self._path("/features"), {"node": node, "block": block, "index": index,
                                                      "pixels": _plain(pixels), "dataset": dataset,
                                                      "max_channels": max_channels})
        for c in r["calls"]:
            if c["kind"] == "maps":
                u = torch.stack([_decode(m, [1, c["h"], c["w"]])[0] for m in c["maps"]]).float() / 255
                lo, hi = torch.tensor(c["min"]).reshape(-1, 1, 1), torch.tensor(c["max"]).reshape(-1, 1, 1)
                c["maps"] = lo + (hi - lo) * u
            else:
                c["maps"] = torch.tensor(c["values"])
        r["image"] = _decode(r["image"], r["shape"])
        if r["filters"]:
            f = r["filters"]
            shape = [f["in"], *f["k"]]
            f["weights"] = torch.stack([(_decode(x, shape).float() - 127.5) / 127.5 * f["scale"] for x in f["items"]])
        return r

    def __repr__(self) -> str:
        return f"<graph {self.id!r} in the app at {self.app.url}>"


def _plain(pixels: Any) -> Any:
    return pixels.tolist() if hasattr(pixels, "tolist") else pixels


def _decode(data: str, shape: list[int]):
    import base64

    import torch
    return torch.frombuffer(bytearray(base64.b64decode(data)), dtype=torch.uint8).reshape(shape)


def _progress(run: dict) -> str:
    parts = [f"{run['status']}: step {run['step']}/{run['steps']}"]
    if run.get("loss") is not None:
        parts.append(f"loss {run['loss']:.3f}")
    if run.get("val_loss") is not None:
        parts.append(f"val {run['val_loss']:.3f}")
    if run.get("accuracy") is not None:
        parts.append(f"accuracy {run['accuracy'] * 100:.1f}%")
    if run.get("tokens_per_sec"):
        parts.append(f"{run['tokens_per_sec']:,} tok/s on {run['device']}")
    if run.get("images_per_sec"):
        parts.append(f"{run['images_per_sec']:,} img/s on {run['device']}")
    parts.append(f"{run['elapsed']}s")
    return " · ".join(parts)
