"""The language-model lab: check that a graph is a language model, train it on
text, keep its weights, and generate with it.

The full stack, top to bottom:

  text -> tokenizer -> token ids [B, T] -> the graph -> logits [B, T, vocab]
       -> softmax -> sample the next token -> tokenizer.decode -> text
  training: logits vs the actual next tokens -> cross-entropy loss
       -> backward -> AdamW step

Training runs in a background thread, one run per workspace, and reports
progress as workspace events ("training"), so the canvas draws the loss curve
live and an agent can poll its status. Weights live in
``<root>/weights/<graph>.pt`` beside a JSON note of what was trained on what,
and follow their graph when it is renamed, duplicated, deleted or restored.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .datasets import BUILTINS, Datasets, DatasetError
from .graph import Graph
from .ops import human_count
from .shapes import Inference, infer
from .store import Document, EditError, Workspace
from .tokenizer import KINDS, Tokenizer, TokenizerError, fit, from_config, is_fitted, tokens_view

TRAIN_LIMIT = 100_000_000  # parameters; bigger models need resize_model before training here
GENERATE_LIMIT = 300_000_000
WEIGHTS_FORMAT = "nndesigner-weights"
MAX_HISTORY_POINTS = 1000


class LabError(ValueError):
    pass


# ---------------------------------------------------------------------------
# is this graph a language model?

@dataclass
class LMInfo:
    input_id: str
    vocab: int  # token ids the model can read and predict
    max_len: int | None  # learned position table size (a hard limit); None for RoPE models
    context: int  # a sensible default context length


LM_NEEDS = "one token input [B, T] (dtype long) and one output of logits [B, T, vocab]"


def lm_info(graph: Graph, inference: Inference) -> LMInfo:
    if not inference.ok:
        raise LabError("fix the graph's problems first: " + "; ".join(inference.errors[:3]))
    inputs = [n.id for n in graph.nodes.values() if n.op == "Input"]
    if len(inputs) != 1:
        raise LabError(f"training and generating text need a language model: {LM_NEEDS}. "
                       f"This graph has {len(inputs)} inputs")
    spec = inference.nodes[inputs[0]].out
    if spec.dtype != "long" or spec.rank != 2:
        raise LabError(f"training and generating text need a language model: {LM_NEEDS}. "
                       f"This graph's input is {spec}")
    if len(inference.outputs) != 1:
        raise LabError(f"a language model has one output (the logits); this graph has {len(inference.outputs)}")
    out = inference.nodes[inference.outputs[0]].out
    if out.rank != 3 or out.shape[:2] != spec.shape or not isinstance(out.shape[2], int) or out.dtype != "float":
        raise LabError(f"a language model's output is logits [B, T, vocab], one score per token; "
                       f"this graph outputs {out}")
    embeddings = [inference.nodes[c].params["num_embeddings"] for c in graph.consumers(inputs[0])
                  if graph.nodes[c].op == "Embedding"]
    vocab = min([out.shape[2], *embeddings])
    lengths = [n.params.get("max_len") for g in (graph, *graph.blocks.values()) for n in g.nodes.values()
               if n.op == "PositionalEmbedding" and isinstance(n.params.get("max_len"), int)]
    max_len = min(lengths) if lengths else None
    opts = (graph.meta.get("template") or {}).get("options") or {}
    ctx = opts.get("context") if isinstance(opts.get("context"), int) and opts.get("context") > 1 else None
    context = min([x for x in (max_len, ctx) if x] or [256])
    return LMInfo(inputs[0], vocab, max_len, context)


def fingerprint(graph: Graph) -> str:
    """Identifies the architecture (not names, positions or notes)."""
    def strip(d: dict) -> dict:
        return {"nodes": sorted(([n["id"], n["op"], n.get("params", {})] for n in d["nodes"]), key=str),
                "edges": sorted(([e["src"], e["dst"], e["port"]] for e in d["edges"]), key=str),
                "blocks": {k: strip(v) for k, v in sorted((d.get("blocks") or {}).items())}}
    raw = json.dumps(strip(graph.to_dict()), sort_keys=True, default=str)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# training settings

DEFAULTS = {"dataset": "sentences", "steps": 500, "batch_size": 32, "block_size": 64, "lr": 2e-3,
            "weight_decay": 0.1, "warmup": 50, "grad_clip": 1.0, "eval_every": 50, "device": "auto", "seed": 0}
DOCS = {
    "dataset": "built-in (addition, reverse, sort, sentences) or one you added",
    "steps": "optimizer steps", "batch_size": "sequences per step",
    "block_size": "tokens per sequence (the context the model learns to use)",
    "lr": "peak learning rate (AdamW)", "weight_decay": "AdamW weight decay (on weight matrices only)",
    "warmup": "steps of linear learning-rate warmup; then cosine decay to 10%",
    "grad_clip": "clip the gradient norm to this (0 = off)", "eval_every": "steps between validation checks",
    "device": "auto, cpu, cuda or mps", "seed": "random seed for batches and initial weights",
}
_BOUNDS = {"steps": (1, 100_000), "batch_size": (1, 1024), "block_size": (2, 32768), "lr": (1e-7, 1.0),
           "weight_decay": (0.0, 1.0), "warmup": (0, 100_000), "grad_clip": (0.0, 100.0),
           "eval_every": (1, 100_000), "seed": (0, 2**31 - 1)}


def training_config(raw: dict, saved: Any, lm: LMInfo) -> dict:
    """Saved settings, then the given ones, each checked."""
    cfg = dict(DEFAULTS)
    cfg["block_size"] = min(cfg["block_size"], lm.context)
    if isinstance(saved, dict):
        cfg.update({k: v for k, v in saved.items() if k in DEFAULTS})
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise LabError(f"unknown training setting {sorted(unknown)[0]!r}; settings: {', '.join(DEFAULTS)}")
    cfg.update({k: v for k, v in raw.items() if v is not None})
    for k, (lo, hi) in _BOUNDS.items():
        v = cfg[k]
        integer = isinstance(DEFAULTS[k], int)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (integer and v != int(v)):
            raise LabError(f"{k} must be {'an integer' if integer else 'a number'}, got {v!r}")
        if not lo <= v <= hi:
            raise LabError(f"{k} must be between {lo} and {hi}, got {v!r}")
        cfg[k] = int(v) if integer else float(v)
    if not isinstance(cfg["dataset"], str):
        raise LabError("dataset must be a name")
    if cfg["device"] not in ("auto", "cpu", "cuda", "mps"):
        raise LabError("device must be auto, cpu, cuda or mps")
    if lm.max_len is not None and cfg["block_size"] > lm.max_len:
        raise LabError(f"block_size {cfg['block_size']} is longer than the model's position table "
                       f"(PositionalEmbedding max_len {lm.max_len})")
    return cfg


def _device(choice: str) -> str:
    import torch
    if choice == "auto":
        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        return "mps" if mps is not None and mps.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        raise LabError("CUDA is not available in this PyTorch build; run `nndesigner doctor` for how to fix that")
    if choice == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        raise LabError("MPS (Apple GPU) is not available here")
    return choice


# ---------------------------------------------------------------------------
# training runs

@dataclass
class Run:
    id: int
    doc_id: str
    config: dict
    author: str
    status: str = "starting"  # starting, preparing, running, done, stopped, failed
    step: int = 0
    message: str = ""
    error: str | None = None
    device: str = ""
    params: int = 0
    tokenizer: str = ""
    tokens_per_sec: float = 0.0
    started: float = field(default_factory=time.time)
    ended: float | None = None
    history: list[dict] = field(default_factory=list)
    samples: list[dict] = field(default_factory=list)
    stop: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    deleted: bool = False
    _sent: int = 0
    _last_emit: float = 0.0

    @property
    def active(self) -> bool:
        return self.status in ("starting", "preparing", "running")

    def summary(self, history: bool = True) -> dict:
        last = self.history[-1] if self.history else {}
        val = next((p["val_loss"] for p in reversed(self.history) if "val_loss" in p), None)
        d = {"id": self.id, "doc": self.doc_id, "status": self.status, "step": self.step,
             "steps": self.config["steps"], "dataset": self.config["dataset"], "config": self.config,
             "loss": last.get("loss"), "val_loss": val, "lr": last.get("lr"), "message": self.message,
             "error": self.error, "device": self.device, "params": self.params, "tokenizer": self.tokenizer,
             "tokens_per_sec": round(self.tokens_per_sec), "elapsed": round((self.ended or time.time()) - self.started, 1),
             "sample": self.samples[-1] if self.samples else None}
        if history:
            d["history"] = _thin(self.history, MAX_HISTORY_POINTS)
            d["samples"] = self.samples[-20:]
        return d


def _thin(points: list[dict], limit: int) -> list[dict]:
    """At most ``limit`` points, always keeping validation points and the last one."""
    if len(points) <= limit:
        return points
    every = math.ceil(len(points) / limit)
    return [p for i, p in enumerate(points) if i % every == 0 or "val_loss" in p or i == len(points) - 1]


def _init_weights(model) -> None:
    """GPT-style initialization: small normal weights, zero biases."""
    import torch.nn as nn
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)


def load_compatible(model, state: dict) -> tuple[int, int]:
    """Load the tensors whose names and shapes still match; returns (loaded, total)."""
    own = model.state_dict()
    ok = {k: v for k, v in state.items() if k in own and tuple(own[k].shape) == tuple(v.shape)}
    model.load_state_dict(ok, strict=False)
    return len(ok), len(own)


class Lab:
    def __init__(self, ws: Workspace):
        self.ws = ws
        self.datasets = Datasets(ws.root)
        self.run: Run | None = None
        self._runs = 0
        self._lock = threading.RLock()
        self._memory: dict[str, tuple[dict, dict]] = {}  # weights of a workspace without a folder
        self._models: dict[str, tuple[tuple, Any, dict | None, str]] = {}
        self._encoded: dict[tuple, Any] = {}
        ws.subscribe(self._on_event)

    # ----- weights on disk ----------------------------------------------
    def _paths(self, doc_id: str, folder: str = "weights", stem: str | None = None) -> tuple[Path, Path]:
        assert self.ws.root is not None
        base = self.ws.root / folder
        stem = stem or doc_id
        return base / f"{stem}.pt", base / f"{stem}.json"

    def weights_meta(self, doc_id: str) -> dict | None:
        if self.ws.root is None:
            hit = self._memory.get(doc_id)
            return copy.deepcopy(hit[1]) if hit else None
        _, note = self._paths(doc_id)
        if not note.is_file():
            return None
        try:
            meta = json.loads(note.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return meta if isinstance(meta, dict) and meta.get("format") == WEIGHTS_FORMAT else None

    def _load_state(self, doc_id: str) -> dict | None:
        import torch
        if self.ws.root is None:
            hit = self._memory.get(doc_id)
            return hit[0] if hit else None
        pt, _ = self._paths(doc_id)
        if not pt.is_file():
            return None
        # weights_only: a weights file can come from anywhere, so never unpickle code from it
        state = torch.load(pt, map_location="cpu", weights_only=True)
        return state if isinstance(state, dict) else None

    def _save_state(self, doc_id: str, model, meta: dict) -> None:
        import torch
        state = {k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items()}
        if self.ws.root is None:
            self._memory[doc_id] = (state, meta)
        else:
            pt, note = self._paths(doc_id)
            pt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(state, pt.with_name(pt.name + ".tmp"))
            os.replace(pt.with_name(pt.name + ".tmp"), pt)
            note.with_name(note.name + ".tmp").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            os.replace(note.with_name(note.name + ".tmp"), note)
        self._models.pop(doc_id, None)
        self.ws._emit({"type": "weights", "doc": doc_id})

    def _move(self, src: tuple[Path, Path], dst: tuple[Path, Path], keep: bool = False) -> None:
        for a, b in zip(src, dst):
            if a.is_file():
                b.parent.mkdir(parents=True, exist_ok=True)
                (shutil.copy2 if keep else shutil.move)(a, b)

    def weights_state(self, doc_id: str | None) -> dict | None:
        """The saved weights of a graph (a state dict on the CPU), or None."""
        doc = self.ws.get(doc_id)
        return self._load_state(doc.id) if self.weights_meta(doc.id) else None

    def forget_weights(self, doc_id: str, author: str = "user") -> str | None:
        """Move a graph's weights to the trash (training starts over from random)."""
        with self._lock:
            if self.ws.root is None:
                return "forgotten" if self._memory.pop(doc_id, None) else None
            src = self._paths(doc_id)
            if not src[0].is_file():
                return None
            stem = f"{doc_id}-{time.strftime('%Y%m%d-%H%M%S')}.weights"
            self._move(src, self._paths(doc_id, "trash", stem))
            self._models.pop(doc_id, None)
            self.ws._emit({"type": "weights", "doc": doc_id, "author": author})
            return f"trash/{stem}.pt"

    def _on_event(self, ev: dict) -> None:
        kind, doc = ev.get("type"), ev.get("doc")
        run = self.run
        if kind == "renamed" and ev.get("new"):
            if self.ws.root is not None:
                self._move(self._paths(doc), self._paths(ev["new"]))
            elif doc in self._memory:
                self._memory[ev["new"]] = self._memory.pop(doc)
            self._models.pop(doc, None)
            if run and run.doc_id == doc:
                run.doc_id = ev["new"]
        elif kind == "deleted":
            if run and run.doc_id == doc and run.active:
                run.deleted = True
                run.stop.set()
            self._models.pop(doc, None)
            if self.ws.root is None:
                self._memory.pop(doc, None)
            elif ev.get("trash"):
                self._move(self._paths(doc), self._paths(doc, "trash", Path(ev["trash"]).stem + ".weights"))
        elif kind == "restored" and ev.get("trash") and self.ws.root is not None:
            self._move(self._paths(doc, "trash", Path(ev["trash"]).stem + ".weights"), self._paths(doc))
        elif kind == "copied" and ev.get("source"):
            if self.ws.root is not None:
                self._move(self._paths(ev["source"]), self._paths(doc), keep=True)
            elif ev["source"] in self._memory:
                self._memory[doc] = copy.deepcopy(self._memory[ev["source"]])

    # ----- tokenizers ----------------------------------------------------
    def tokenizer_config(self, graph: Graph, lm: LMInfo) -> dict:
        cfg = graph.meta.get("tokenizer")
        if isinstance(cfg, dict) and cfg.get("kind") in KINDS:
            return cfg
        return {"kind": "byte"} if lm.vocab >= 256 else {"kind": "char"}

    def tokenizer(self, doc: Document) -> tuple[Tokenizer, LMInfo]:
        lm = lm_info(doc.graph, doc.inference)
        tok = from_config(self.tokenizer_config(doc.graph, lm))
        _check_vocab(tok, lm)
        return tok, lm

    def set_tokenizer(self, doc_id: str | None, kind: str, *, vocab_size: int | None = None,
                      dataset: str | None = None, repo: str | None = None, fit_model: bool = False,
                      author: str = "user") -> Tokenizer | None:
        """Choose how text becomes tokens. char and bpe learn from ``dataset``
        now, or from the training text when training starts. With fit_model, a
        template-based model's vocab_size is resized to the tokenizer's."""
        from . import service
        doc = self.ws.get(doc_id)
        lm = lm_info(doc.graph, doc.inference)
        if kind not in KINDS:
            raise LabError(f"tokenizer kind must be one of {', '.join(KINDS)}")
        tok: Tokenizer | None = None
        cfg: dict = {"kind": kind}
        if kind == "huggingface":
            src = doc.graph.meta.get("source") or {}
            repo = repo or (src.get("repo") if src.get("type") == "huggingface" else None)
            if not repo:
                raise LabError("give the Hugging Face model whose tokenizer to use, e.g. repo='HuggingFaceTB/SmolLM2-135M'")
            tok = from_config({"kind": kind, "repo": repo})
            cfg = tok.to_dict()
        elif kind == "byte":
            tok = from_config(cfg)
        else:
            if kind == "bpe":
                size = vocab_size or (lm.vocab if lm.vocab >= 256 else 512)
                if size < 256:
                    raise LabError("bpe starts from the 256 byte values, so vocab_size must be at least 256")
                cfg["vocab_size"] = size
            elif vocab_size is not None:
                raise LabError("vocab_size only applies to bpe; char takes every character of the text")
            if dataset:
                tok = fit(kind, self._text(dataset), cfg.get("vocab_size"))
                cfg = {**tok.to_dict(), "dataset": dataset}
        n = tok.vocab_size if tok else cfg.get("vocab_size")
        if fit_model and n and n != lm.vocab:
            service.resize_document(self.ws, doc.id, {"vocab_size": n}, author)
            doc = self.ws.get(doc.id)
            lm = lm_info(doc.graph, doc.inference)
        if tok:
            _check_vocab(tok, lm)
        what = tok.describe() if tok else f"{kind} (learns its vocabulary when training starts)"
        self.ws.edit(doc.id, author, f"tokenizer: {what}", lambda g: g.meta.__setitem__("tokenizer", cfg))
        return tok

    def _text(self, dataset: str) -> str:
        try:
            return self.datasets.text(dataset)
        except DatasetError as e:
            raise LabError(str(e)) from None

    # ----- training ------------------------------------------------------
    def start(self, doc_id: str | None, settings: dict | None = None, fresh: bool = False,
              author: str = "user") -> Run:
        with self._lock:
            if self.run and self.run.active:
                raise LabError(f"a training run on {self.run.doc_id} is in progress (step {self.run.step}); "
                               "stop it first")
            doc = self.ws.get(doc_id)
            graph = Graph.from_dict(doc.graph.to_dict()) if doc.editable else None
            if graph is None:
                raise LabError(f"{doc.id!r} is a read-only structure view, so it cannot be trained")
            inference = infer(graph)
            lm = lm_info(graph, inference)
            if inference.total_params > TRAIN_LIMIT:
                raise LabError(f"{human_count(inference.total_params)} parameters is too many to train here; "
                               "shrink it with resize_model first")
            cfg = training_config(settings or {}, graph.meta.get("training"), lm)
            self._text(cfg["dataset"])  # fail now if the dataset is missing
            _device(cfg["device"])
            if graph.meta.get("training") != cfg:
                changed = {k: v for k, v in cfg.items() if (graph.meta.get("training") or {}).get(k) != v}
                self.ws.edit(doc.id, author, "training settings: " + ", ".join(f"{k}={v}" for k, v in changed.items()),
                             lambda g: g.meta.__setitem__("training", dict(cfg)))
            self._runs += 1
            run = Run(self._runs, doc.id, cfg, author)
            self.run = run
            run.thread = threading.Thread(target=self._train, args=(run, graph, inference, lm, fresh),
                                          name=f"train-{doc.id}", daemon=True)
            run.thread.start()
            return run

    def stop(self) -> Run | None:
        run = self.run
        if run and run.active:
            run.stop.set()
        return run

    def status(self, history: bool = True) -> dict | None:
        return self.run.summary(history) if self.run else None

    def _emit_run(self, run: Run, force: bool = False) -> None:
        now = time.time()
        if not force and now - run._last_emit < 0.3:
            return
        run._last_emit = now
        new = run.history[run._sent:]
        run._sent = len(run.history)
        self.ws._emit({"type": "training", "doc": run.doc_id, "run": {**run.summary(history=False), "points": new}})

    def _train(self, run: Run, graph: Graph, inference: Inference, lm: LMInfo, fresh: bool) -> None:
        try:
            self._train_inner(run, graph, inference, lm, fresh)
            if run.status == "running":
                run.status = "done"
        except (LabError, TokenizerError, DatasetError, EditError) as e:
            run.status, run.error = "failed", str(e)
        except Exception as e:  # PyTorch errors (out of memory, shape bugs): report, don't crash the server
            run.status, run.error = "failed", f"{type(e).__name__}: {e}"
        finally:
            run.ended = time.time()
            self._emit_run(run, force=True)

    def _train_inner(self, run: Run, graph: Graph, inference: Inference, lm: LMInfo, fresh: bool) -> None:
        import torch
        import torch.nn.functional as F

        from .compile import GraphModule

        cfg = run.config
        run.status = "preparing"
        run.message = "reading the dataset"
        self._emit_run(run, force=True)
        text = self._text(cfg["dataset"])
        tcfg = self.tokenizer_config(graph, lm)
        if not is_fitted(tcfg):
            run.message = f"the {tcfg['kind']} tokenizer is learning its vocabulary from {cfg['dataset']}"
            self._emit_run(run, force=True)
            tok = fit(tcfg["kind"], text, tcfg.get("vocab_size"))
            _check_vocab(tok, lm)
            new_cfg = {**tok.to_dict(), "dataset": cfg["dataset"]}
            self.ws.edit(run.doc_id, run.author, f"tokenizer learned {tok.vocab_size} tokens from {cfg['dataset']}",
                         lambda g: g.meta.__setitem__("tokenizer", new_cfg))
            tcfg = new_cfg
        else:
            tok = from_config(tcfg)
            _check_vocab(tok, lm)
        run.tokenizer = tok.describe()

        key = (cfg["dataset"], json.dumps(tok.to_dict(), sort_keys=True), len(text))
        ids = self._encoded.get(key)
        if ids is None:
            run.message = "tokenizing the dataset"
            self._emit_run(run, force=True)
            ids = torch.tensor(tok.encode(text), dtype=torch.long)
            self._encoded = {key: ids}  # keep only the latest
        block = cfg["block_size"]
        n_val = max(block + 1, len(ids) // 10)
        if len(ids) - n_val < block + 1:
            raise LabError(f"{cfg['dataset']} is only {len(ids)} tokens: too short for block_size {block}")
        train_ids, val_ids = ids[:-n_val], ids[-n_val:]

        device = _device(cfg["device"])
        run.device = device
        torch.manual_seed(cfg["seed"])
        model = GraphModule(graph, inference)
        prior = None if fresh else self.weights_meta(run.doc_id)
        state = self._load_state(run.doc_id) if prior else None
        done_before = 0
        if fresh:
            self.forget_weights(run.doc_id, run.author)
        if state is not None:
            loaded, total = load_compatible(model, state)
            same = prior.get("fingerprint") == fingerprint(graph) and prior.get("tokenizer") == tok.to_dict()
            done_before = int(prior.get("steps") or 0) if same else 0
            if loaded == 0:
                _init_weights(model)
                run.message = "starting from random weights (the saved ones no longer fit this graph)"
            elif loaded < total:
                run.message = f"continuing: kept {loaded} of {total} weight tensors; the changed layers start fresh"
            else:
                run.message = f"continuing from {done_before:,} trained steps" if done_before else "continuing"
        else:
            _init_weights(model)
            run.message = "starting from random weights"
        model.to(device).train()
        run.params = sum(p.numel() for p in model.parameters())

        decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
        no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=cfg["lr"], betas=(0.9, 0.95))
        steps, warmup = cfg["steps"], min(cfg["warmup"], cfg["steps"])

        def lr_at(step: int) -> float:
            if step <= warmup:
                return cfg["lr"] * step / max(1, warmup)
            progress = (step - warmup) / max(1, steps - warmup)
            return cfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

        gen = torch.Generator().manual_seed(cfg["seed"])

        def batch(source):
            starts = torch.randint(0, len(source) - block - 1, (cfg["batch_size"],), generator=gen)
            x = torch.stack([source[s:s + block] for s in starts.tolist()])
            y = torch.stack([source[s + 1:s + 1 + block] for s in starts.tolist()])
            return x.to(device), y.to(device)

        def loss_of(x, y):
            logits = model(x)
            return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))

        @torch.no_grad()
        def evaluate() -> float:
            model.eval()
            losses = [loss_of(*batch(val_ids)).item() for _ in range(8)]
            model.train()
            return sum(losses) / len(losses)

        info = BUILTINS.get(cfg["dataset"])
        prompt = info.prompt if info else text[:block // 2]
        try:
            prompt_ids = tok.encode(prompt)[-(block - 1):]
        except TokenizerError:
            prompt_ids = train_ids[:8].tolist()

        run.status = "running"
        self._emit_run(run, force=True)
        t0, seen = time.perf_counter(), 0
        for step in range(1, steps + 1):
            if run.stop.is_set():
                run.status = "stopped"
                break
            for group in opt.param_groups:
                group["lr"] = lr_at(step)
            loss = loss_of(*batch(train_ids))
            if not math.isfinite(loss.item()):
                raise LabError(f"the loss became {loss.item()} at step {step}: lower the learning rate "
                               "(or turn on grad_clip)")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            seen += cfg["batch_size"] * block
            run.tokens_per_sec = seen / max(1e-9, time.perf_counter() - t0)
            point = {"step": done_before + step, "loss": round(loss.item(), 4), "lr": lr_at(step)}
            if step % cfg["eval_every"] == 0 or step == steps:
                point["val_loss"] = round(evaluate(), 4)
                model.eval()
                out = _sample(model, prompt_ids, 48, block, device, 0.8, None, None, gen, tok.vocab_size)
                model.train()
                run.samples.append({"step": done_before + step, "prompt": prompt, "text": tok.decode(out)})
            run.history.append(point)
            run.step = step
            self._emit_run(run)

        if run.deleted or run.step == 0:
            return
        model.eval()
        last = run.history[-1]
        val = next((p["val_loss"] for p in reversed(run.history) if "val_loss" in p), None)
        old = (prior or {}) if done_before else {}
        meta = {
            "format": WEIGHTS_FORMAT, "version": 1, "fingerprint": fingerprint(graph), "tokenizer": tok.to_dict(),
            "steps": done_before + run.step, "dataset": cfg["dataset"], "block_size": block,
            "loss": last["loss"], "val_loss": val, "params": run.params, "saved": time.time(),
            "history": _thin((old.get("history") or []) + run.history, 400),
            "runs": (old.get("runs") or []) + [{"dataset": cfg["dataset"], "steps": run.step, "loss": last["loss"],
                                               "val_loss": val, "ended": time.time()}],
        }
        self._save_state(run.doc_id, model, meta)
        run.message = f"saved weights after {done_before + run.step:,} steps"

    # ----- generation ----------------------------------------------------
    def _model_for(self, doc: Document) -> tuple[Any, dict | None, str]:
        from .compile import GraphModule
        meta = self.weights_meta(doc.id)
        fp = fingerprint(doc.graph)
        key = (fp, (meta or {}).get("saved"))
        hit = self._models.get(doc.id)
        if hit and hit[0] == key:
            return hit[1], hit[2], hit[3]
        if doc.inference.total_params > GENERATE_LIMIT:
            raise LabError(f"{human_count(doc.inference.total_params)} parameters is too large to run here; "
                           "resize the model first")
        model = GraphModule(doc.graph, doc.inference).eval()
        note = ""
        state = self._load_state(doc.id) if meta else None
        if state is not None:
            loaded, total = load_compatible(model, state)
            if loaded < total:
                note = f"the graph changed since training: {total - loaded} of {total} weight tensors are untrained"
        else:
            meta = None
        self._models[doc.id] = (key, model, meta, note)
        return model, meta, note

    def generate(self, doc_id: str | None, prompt: str = "", max_new_tokens: int = 100, temperature: float = 0.8,
                 top_k: int | None = None, top_p: float | None = None, seed: int | None = None,
                 top_n: int = 5) -> dict:
        """Continue ``prompt`` one token at a time. For every new token, also
        report the softmax distribution it was sampled from (top ``top_n``)."""
        import torch
        if not 1 <= max_new_tokens <= 2000:
            raise LabError("max_new_tokens must be between 1 and 2000")
        if not 0 <= temperature <= 5:
            raise LabError("temperature must be between 0 (always the likeliest token) and 5")
        if top_k is not None and top_k < 1:
            raise LabError("top_k must be at least 1")
        if top_p is not None and not 0 < top_p <= 1:
            raise LabError("top_p must be in (0, 1]")
        doc = self.ws.get(doc_id)
        if not doc.editable:
            raise LabError(f"{doc.id!r} is a read-only structure view")
        tok, lm = self.tokenizer(doc)
        with self._lock:
            model, meta, note = self._model_for(doc)
        ids = tok.encode(prompt) if prompt else []
        if not ids:
            try:
                ids = tok.encode("\n")[:1] or [0]
            except TokenizerError:
                ids = [0]
        block = (meta or {}).get("block_size") or lm.context
        if lm.max_len:
            block = min(block, lm.max_len)
        gen = torch.Generator().manual_seed(seed if seed is not None else int(time.time() * 1000) % 2**31)
        steps: list[dict] = []
        out = _sample(model, ids, max_new_tokens, block, "cpu", temperature, top_k, top_p, gen, tok.vocab_size,
                      record=steps, top_n=top_n, deadline=time.time() + 30)
        for s in steps:
            s["text"] = tok.piece(s["id"])
            for t in s["top"]:
                t["text"] = tok.piece(t["id"])
        return {
            "prompt": tokens_view(tok, prompt) if prompt else [], "tokens": steps, "text": tok.decode(out),
            "trained": meta is not None, "note": note, "tokenizer": tok.describe(), "block_size": block,
            "weights": _weights_summary(meta),
        }

    # ----- looking inside: attention for a prompt ---------------------------
    def attention(self, doc_id: str | None, node: str | None = None, block: str | None = None, prompt: str = "",
                  max_tokens: int = 48) -> dict:
        """Run ``prompt`` through the model and return the attention
        probabilities that the Softmax ``node`` produces: for every call of
        its block (each layer) and every head, a [query, key] grid. Without
        a node, the first attention Softmax in the model."""
        import torch

        from . import service
        from .compile import GraphModule

        doc = self.ws.get(doc_id)
        if node is None:
            if not doc.editable:
                raise LabError(f"{doc.id!r} is a read-only structure view")
            found = find_attention(doc.graph, doc.inference)
            if not found:
                raise LabError("no attention probabilities to show: this graph has no Softmax over "
                               "[batch, heads, query, key] (fused SelfAttention keeps them inside)")
            block, node = found[0]
        tok, lm = self.tokenizer(doc)
        try:
            graph, inf = service.graph_at(doc, block)
        except EditError as e:
            raise LabError(str(e)) from None
        if node not in graph.nodes or node not in inf.nodes:
            raise LabError(f"no layer {node!r}" + (f" in block {block!r}" if block else ""))
        op, out = graph.nodes[node].op, inf.nodes[node].out
        if op == "SelfAttention":
            raise LabError("this attention is one fused layer, so its weights stay inside it; rebuild the model "
                           "with attention='explicit' (resize_model) to see them")
        if op != "Softmax" or out is None or out.rank != 4 or out.shape[2] != out.shape[3]:
            raise LabError("the heatmap shows attention probabilities: pick a Softmax whose output is "
                           "[batch, heads, query, key], such as attn_weights in the Attention block")
        if not 2 <= max_tokens <= 128:
            raise LabError("max_tokens must be between 2 and 128")
        ids = tok.encode(prompt) if prompt else []
        if len(ids) < 2:
            raise LabError("give a prompt of at least two tokens")
        limit = min(max_tokens, lm.max_len or max_tokens)
        cut = len(ids) - limit
        ids = ids[:limit]
        with self._lock:
            model, meta, note = self._model_for(doc)

        me = threading.get_ident()
        calls: list[tuple[str, Any]] = []
        hooks = []
        for path, mod in model.named_modules():
            if isinstance(mod, GraphModule) and mod._block == (block or None) and node in mod._modules:
                def keep(_m, _a, o, path=path):
                    if threading.get_ident() == me:  # not a generation running at the same time
                        calls.append((path, o.detach()))
                hooks.append(mod._modules[node].register_forward_hook(keep))
        try:
            with torch.no_grad():
                model(torch.tensor([ids], dtype=torch.long))
        finally:
            for h in hooks:
                h.remove()
        if not calls:
            raise LabError(f"{node!r} did not run for this input")

        numbered = [p for p, _ in calls]
        pieces = [tok.piece(i) for i in ids]
        out_calls = []
        causal = True
        for i, (path, t) in enumerate(calls):
            a = t[0].float()  # [heads, query, key]
            causal = causal and bool((a.triu(1) == 0).all())
            out_calls.append({"path": path, "label": _call_label(path, i, len(numbered)),
                              "heads": (torch.round(a * 10000) / 10000).tolist(),
                              "patterns": [_head_pattern(h, pieces) for h in a]})
        if cut > 0:
            note = (note + "; " if note else "") + f"showing the first {limit} tokens ({cut} more not shown)"
        return {"node": node, "block": block, "tokens": [{"id": i, "text": p} for i, p in zip(ids, pieces)],
                "calls": out_calls, "n_heads": len(out_calls[0]["heads"]), "causal": causal,
                "trained": meta is not None, "note": note, "weights": _weights_summary(meta)}

    # ----- one view of the whole stack -------------------------------------
    def stack(self, doc_id: str | None) -> dict:
        """Everything around the graph: is it a language model, its tokenizer,
        training settings, saved weights, and the current run."""
        doc = self.ws.get(doc_id)
        out: dict[str, Any] = {"doc": doc.id, "datasets": self.datasets.list(), "defaults": DEFAULTS, "docs": DOCS,
                               "kinds": list(KINDS)}
        try:
            lm = lm_info(doc.graph, doc.inference) if doc.editable else None
        except LabError as e:
            out.update(lm=None, reason=str(e))
            return out
        if lm is None:
            out.update(lm=None, reason="read-only structure view")
            return out
        out["lm"] = {"input": lm.input_id, "vocab": lm.vocab, "max_len": lm.max_len, "context": lm.context,
                     "output": doc.inference.outputs[0]}
        tcfg = self.tokenizer_config(doc.graph, lm)
        tinfo: dict[str, Any] = {"kind": tcfg["kind"], "fitted": is_fitted(tcfg), "set": "tokenizer" in doc.graph.meta,
                                 "dataset": tcfg.get("dataset"), "repo": tcfg.get("repo"),
                                 "vocab_size": tcfg.get("vocab_size")}
        if tinfo["fitted"]:
            try:
                tok = from_config(tcfg)
                tinfo.update(vocab_size=tok.vocab_size, describe=tok.describe(),
                             fits=tok.vocab_size <= lm.vocab)
            except TokenizerError as e:
                tinfo["error"] = str(e)
        out["tokenizer"] = tinfo
        saved = doc.graph.meta.get("training")
        try:
            out["training"] = training_config({}, saved, lm)
        except LabError:
            out["training"] = training_config({}, None, lm)
        meta = self.weights_meta(doc.id)
        out["weights"] = _weights_summary(meta, fingerprint(doc.graph))
        run = self.run
        out["run"] = run.summary() if run and run.doc_id == doc.id else None
        out["busy"] = run.doc_id if run and run.active and run.doc_id != doc.id else None
        return out

    def tokenize(self, doc_id: str | None, text: str) -> dict:
        doc = self.ws.get(doc_id)
        tok, lm = self.tokenizer(doc)
        ids = tok.encode(text)
        return {"tokens": tokens_view(tok, text, 2000), "count": len(ids), "chars": len(text),
                "tokenizer": tok.describe(), "vocab_size": tok.vocab_size, "model_vocab": lm.vocab}


def _check_vocab(tok: Tokenizer, lm: LMInfo) -> None:
    if tok.vocab_size > lm.vocab:
        raise LabError(f"the tokenizer has {tok.vocab_size:,} tokens but the model only has {lm.vocab:,} "
                       f"(its vocab_size); make the model's vocab_size at least {tok.vocab_size:,} "
                       "(fit_model=true does it for template-based models)")


def _head_pattern(a, tokens: list[str]) -> str:
    """One head's habit in words, from where each token's strongest attention
    goes, plus how far back it looks on average."""
    from collections import Counter

    t = a.shape[0]
    if t < 3:
        return ""
    rows = range(1, t)  # the first token can only look at itself
    n = t - 1
    best = [int(a[i, : i + 1].argmax()) for i in rows]
    back = [i - b for b, i in zip(best, rows)]
    dist = sum(float(sum(float(a[i, j]) * (i - j) for j in range(i + 1))) for i in rows) / n
    focus = sum(float(a[i].max()) for i in rows) / n
    offsets = Counter(back)
    target, hits = Counter(tokens[b] for b in best).most_common(1)[0]
    near = sum(d <= 2 for d in back)
    if offsets[0] / n >= 0.5:
        habit = f"mostly looks at itself ({offsets[0]} of {n} tokens)"
    elif offsets[1] / n >= 0.5:
        habit = f"mostly looks at the previous token ({offsets[1]} of {n} tokens)"
    elif best.count(0) / n >= 0.5:
        habit = f"mostly looks at the first token ({best.count(0)} of {n} tokens)"
    elif hits / n >= 0.35 and hits >= 3:
        habit = f"looks for {_shown(target)} ({hits} of {n} tokens look there most)"
    elif near / n >= 0.7:
        habit = f"looks at the last few tokens ({near} of {n} look 2 or fewer back)"
    elif focus < 0.3:
        habit = "spreads its attention over many tokens"
    else:
        habit = "looks at different places for different tokens"
    return f"{habit}; on average {dist:.1f} tokens back"


def _shown(piece: str) -> str:
    """A token as text a reader can see: newline and space made visible."""
    return "'" + (piece.replace("\n", "↵").replace(" ", "␣") or "∅") + "'"


def find_attention(graph: Graph, inference: Inference) -> list[tuple[str | None, str]]:
    """(block, node) of every Softmax that produces attention probabilities [B, H, T, T]."""
    from .summary import _block_calls
    found: list[tuple[str | None, str]] = []
    calls: dict = {}
    _block_calls(inference, graph, graph, calls)
    for block, g, inf in [(None, graph, inference)] + [(b, graph.blocks[b], c["inner"]) for b, c in calls.items()]:
        for nid, node in g.nodes.items():
            out = inf.nodes[nid].out if nid in inf.nodes else None
            if node.op == "Softmax" and out is not None and out.rank == 4 and out.shape[2] == out.shape[3]:
                found.append((block, nid))
    return found


def _call_label(path: str, i: int, n: int) -> str:
    """'layers.2.self_attn' -> 'Layer 3'; anything else by its position or path."""
    nums = [int(p) for p in path.split(".") if p.isdigit()]
    if len(nums) == 1:
        return f"Layer {nums[0] + 1}"
    if n == 1:
        return "Model" if not path else path
    return f"Call {i + 1}"


def _weights_summary(meta: dict | None, fp: str | None = None) -> dict | None:
    if not meta:
        return None
    keys = ("steps", "dataset", "loss", "val_loss", "block_size", "params", "saved", "history", "runs")
    out = {k: meta.get(k) for k in keys}
    if fp is not None:
        out["matches_graph"] = meta.get("fingerprint") == fp
    return out


def _sample(model, ids: list[int], n: int, block: int, device: str, temperature: float, top_k: int | None,
            top_p: float | None, gen, vocab: int, record: list | None = None, top_n: int = 5,
            deadline: float | None = None) -> list[int]:
    """Autoregressive sampling: predict, softmax, pick, append, repeat."""
    import torch
    ids = list(ids)
    new: list[int] = []
    with torch.no_grad():
        for _ in range(n):
            x = torch.tensor([ids[-block:]], dtype=torch.long, device=device)
            logits = model(x)[0, -1, :vocab].float().cpu()
            if temperature == 0:
                probs = torch.softmax(logits, dim=-1)
                choice = int(probs.argmax())
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                if top_k is not None and top_k < vocab:
                    cutoff = probs.topk(top_k).values[-1]
                    probs = torch.where(probs >= cutoff, probs, torch.zeros_like(probs))
                if top_p is not None and top_p < 1:
                    sorted_p, order = probs.sort(descending=True)
                    keep = sorted_p.cumsum(0) - sorted_p < top_p
                    mask = torch.zeros_like(probs, dtype=torch.bool)
                    mask[order[keep]] = True
                    probs = torch.where(mask, probs, torch.zeros_like(probs))
                probs = probs / probs.sum()
                choice = int(torch.multinomial(probs, 1, generator=gen))
            if record is not None:
                top = probs.topk(min(top_n, vocab))
                record.append({"id": choice, "prob": round(float(probs[choice]), 4),
                               "top": [{"id": int(i), "prob": round(float(p), 4)}
                                       for p, i in zip(top.values, top.indices)]})
            ids.append(choice)
            new.append(choice)
            if deadline is not None and time.time() > deadline:
                break
    return new


def get_lab(ws: Workspace) -> Lab:
    """The workspace's lab (one per workspace, shared by the MCP tools and the canvas)."""
    lab = getattr(ws, "_lab", None)
    if lab is None:
        lab = ws._lab = Lab(ws)
    return lab
