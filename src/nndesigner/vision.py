"""Image classifiers in the lab: train on pictures, then look at what the
model gets right and wrong, and at what each layer sees.

  images [N, C, H, W] (uint8) -> scale to 0-1, fit channels and size,
       normalize -> the graph -> class scores [B, classes] -> softmax
  training: scores vs the true label -> cross-entropy loss -> AdamW step

It shares everything else with the language-model lab: one background run
per workspace, progress as "training" events, weights saved per graph.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any

from . import images
from .graph import Graph
from .images import Adapter, ImageDataError
from .lab import (_BOUNDS, TRAIN_LIMIT, WEIGHTS_FORMAT, Lab, LabError, Run, _call_labels, _device, _thin,
                  _weights_summary, fingerprint, find_loops, load_compatible)
from .ops import human_count
from .shapes import Inference, infer
from .store import EditError

IMAGE_NEEDS = ("one float input of images [B, C, H, W] (or [B, H, W], or [B, features] for flattened pixels) "
               "and one output of class scores [B, classes]")
EVAL_IMAGES = 2000  # validation images checked during training and by evaluate
SHOWN = 36  # images in the gallery and in the list of mistakes


@dataclass
class ImageInfo:
    input_id: str
    output_id: str
    shape: tuple[int, ...]  # the input without the batch dimension
    classes: int


def is_image_graph(graph: Graph) -> bool:
    """One input that is not token ids: then it is judged as an image classifier."""
    inputs = [n for n in graph.nodes.values() if n.op == "Input"]
    return len(inputs) == 1 and inputs[0].params.get("dtype", "float") != "long"


def image_info(graph: Graph, inference: Inference) -> ImageInfo:
    if not inference.ok:
        raise LabError("fix the graph's problems first: " + "; ".join(inference.errors[:3]))
    inputs = [n.id for n in graph.nodes.values() if n.op == "Input"]
    if len(inputs) != 1:
        raise LabError(f"an image classifier has {IMAGE_NEEDS}; this graph has {len(inputs)} inputs")
    spec = inference.nodes[inputs[0]].out
    if spec.dtype != "float" or spec.rank not in (2, 3, 4) or not all(isinstance(d, int) for d in spec.shape[1:]):
        raise LabError(f"an image classifier has {IMAGE_NEEDS}; this graph's input is {spec}")
    if len(inference.outputs) != 1:
        raise LabError(f"an image classifier has one output (the class scores); this graph has "
                       f"{len(inference.outputs)}")
    out = inference.nodes[inference.outputs[0]].out
    if out.rank != 2 or out.shape[0] != spec.shape[0] or not isinstance(out.shape[1], int) or out.shape[1] < 2:
        raise LabError(f"an image classifier's output is class scores [B, classes], one row per image; "
                       f"this graph outputs {out}")
    return ImageInfo(inputs[0], inference.outputs[0], tuple(spec.shape[1:]), out.shape[1])


# ---------------------------------------------------------------------------
# training settings

IMAGE_DEFAULTS = {"dataset": "digits", "steps": 600, "batch_size": 64, "lr": 2e-3, "weight_decay": 0.01,
                  "warmup": 30, "grad_clip": 1.0, "eval_every": 50, "device": "auto", "seed": 0}
IMAGE_DOCS = {
    "dataset": "digits or shapes (drawn here), or mnist, fashion-mnist, cifar10 (downloaded once)",
    "steps": "optimizer steps", "batch_size": "images per step",
    "lr": "peak learning rate (AdamW)", "weight_decay": "AdamW weight decay (on weight matrices only)",
    "warmup": "steps of linear learning-rate warmup; then cosine decay to 10%",
    "grad_clip": "clip the gradient norm to this (0 = off)",
    "eval_every": f"steps between checks on {EVAL_IMAGES:,} validation images",
    "device": "auto, cpu, cuda or mps", "seed": "random seed for batches and initial weights",
}


def default_dataset(info: ImageInfo) -> str:
    """digits for gray or flat inputs, shapes for color ones."""
    return "shapes" if len(info.shape) == 3 and info.shape[0] == 3 else "digits"


def image_training_config(raw: dict, saved: Any, info: ImageInfo) -> dict:
    cfg = dict(IMAGE_DEFAULTS, dataset=default_dataset(info))
    if isinstance(saved, dict):
        cfg.update({k: v for k, v in saved.items() if k in IMAGE_DEFAULTS and k != "dataset"})
        if saved.get("dataset") in images.SOURCES:
            cfg["dataset"] = saved["dataset"]
    unknown = set(raw) - set(IMAGE_DEFAULTS)
    if unknown:
        raise LabError(f"unknown training setting {sorted(unknown)[0]!r} for an image classifier; settings: "
                       f"{', '.join(IMAGE_DEFAULTS)}")
    cfg.update({k: v for k, v in raw.items() if v is not None})
    for k in IMAGE_DEFAULTS:
        if k not in _BOUNDS:
            continue
        lo, hi = _BOUNDS[k]
        v = cfg[k]
        integer = isinstance(IMAGE_DEFAULTS[k], int)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (integer and v != int(v)):
            raise LabError(f"{k} must be {'an integer' if integer else 'a number'}, got {v!r}")
        if not lo <= v <= hi:
            raise LabError(f"{k} must be between {lo} and {hi}, got {v!r}")
        cfg[k] = int(v) if integer else float(v)
    try:
        images.check_name(cfg["dataset"])
    except ImageDataError as e:
        raise LabError(str(e)) from None
    if cfg["device"] not in ("auto", "cpu", "cuda", "mps"):
        raise LabError("device must be auto, cpu, cuda or mps")
    return cfg


def adapter_for(name: str, info: ImageInfo, data: images.Images | None = None) -> Adapter:
    src = images.SOURCES[name]
    try:
        return Adapter(src.shape, info.shape, data.mean if data else 0.0, data.std if data else 1.0)
    except ImageDataError as e:
        raise LabError(str(e)) from None


def class_names(src: images.ImageSource, outputs: int) -> list[str]:
    return [*src.classes, *(f"output {i}" for i in range(len(src.classes), outputs))][:outputs]


# ---------------------------------------------------------------------------

class ImageLab(Lab):
    """The lab, also for image classifiers."""

    def __init__(self, ws):
        super().__init__(ws)
        self._loading = threading.Lock()

    # ----- training ------------------------------------------------------
    def start(self, doc_id: str | None, settings: dict | None = None, fresh: bool = False,
              author: str = "user") -> Run:
        with self.ws.lock:
            doc = self.ws.get(doc_id)
            if not doc.editable or not is_image_graph(doc.graph):
                return super().start(doc_id, settings, fresh, author)
            if self.run and self.run.active:
                raise LabError(f"a training run on {self.run.doc_id} is in progress (step {self.run.step}); "
                               "stop it first")
            graph = Graph.from_dict(doc.graph.to_dict())
            inference = infer(graph)
            info = image_info(graph, inference)
            if inference.total_params > TRAIN_LIMIT:
                raise LabError(f"{human_count(inference.total_params)} parameters is too many to train here; "
                               "shrink it with resize_model first")
            cfg = image_training_config(settings or {}, graph.meta.get("training"), info)
            adapter_for(cfg["dataset"], info)  # fail now if the pictures cannot fit the input
            src = images.SOURCES[cfg["dataset"]]
            if info.classes < len(src.classes):
                raise LabError(f"the model has {info.classes} outputs but {src.name} has {len(src.classes)} "
                               f"classes: set num_classes (the last layer's out_features) to {len(src.classes)}")
            _device(cfg["device"])
            if graph.meta.get("training") != cfg:
                changed = {k: v for k, v in cfg.items() if (graph.meta.get("training") or {}).get(k) != v}
                self.ws.edit(doc.id, author, "training settings: " + ", ".join(f"{k}={v}" for k, v in changed.items()),
                             lambda g: g.meta.__setitem__("training", dict(cfg)))
            self._runs += 1
            run = Run(self._runs, doc.id, cfg, author, kind="image", warning=inference.softmax_output)
            self.run = run
            run.thread = threading.Thread(
                target=self._train, args=(run, lambda: self._train_images(run, graph, inference, info, fresh)),
                name=f"train-{doc.id}", daemon=True)
            run.thread.start()
            return run

    def _train_images(self, run: Run, graph: Graph, inference: Inference, info: ImageInfo, fresh: bool) -> None:
        import torch
        import torch.nn.functional as F

        from .compile import GraphModule
        from .helpers import balance_loss

        cfg = run.config
        run.status = "preparing"
        run.message = f"loading {cfg['dataset']}"
        self._emit_run(run, force=True)

        def say(message: str) -> None:
            run.message = message
            self._emit_run(run)

        with self._loading:
            data = images.load(cfg["dataset"], say, run.stop)
        src = data.source
        adapter = adapter_for(src.name, info, data)

        device = _device(cfg["device"])
        run.device = device
        torch.manual_seed(cfg["seed"])
        model = GraphModule(graph, inference)
        graph_fingerprint = fingerprint(graph)
        with self.ws.lock:
            if run.stop.is_set():
                return
            prior = None if fresh else self.weights_meta(run.doc_id)
            if prior is not None and prior.get("task") != "image":
                prior = None
            unusable = self._unusable(run.doc_id) if prior is not None else None
            state = self._load_state(run.doc_id) if prior is not None and not unusable else None
            if fresh:
                self.forget_weights(run.doc_id, run.author)
        done_before = 0
        notes = []
        if state is not None:
            loaded, total = load_compatible(model, state)
            same = prior.get("fingerprint") == graph_fingerprint
            done_before = int(prior.get("steps") or 0) if same else 0
            if loaded == 0:
                notes.append("starting from random weights (the saved ones no longer fit this graph)")
            elif loaded < total:
                notes.append(f"continuing: kept {loaded} of {total} weight tensors; the changed layers start fresh")
            else:
                notes.append(f"continuing from {done_before:,} trained steps" if done_before else "continuing")
            if loaded and prior.get("dataset") != src.name:
                notes.append(f"it learned {prior.get('dataset')} before, so this fine-tunes it on {src.name}")
        else:
            notes.append(f"starting from random weights: {unusable}" if unusable else "starting from random weights")
        if adapter.note:
            notes.append(adapter.note)
        if info.classes > len(src.classes):
            notes.append(f"the model has {info.classes} outputs but {src.name} has {len(src.classes)} classes, "
                         f"so outputs {len(src.classes)}-{info.classes - 1} are never the answer")
        run.message = "; ".join(notes)
        model.to(device).train()
        run.params = sum(p.numel() for p in model.parameters())

        decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
        no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=cfg["lr"])
        steps, warmup = cfg["steps"], min(cfg["warmup"], cfg["steps"])

        def lr_at(step: int) -> float:
            if step <= warmup:
                return cfg["lr"] * step / max(1, warmup)
            progress = (step - warmup) / max(1, steps - warmup)
            return cfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

        gen = torch.Generator().manual_seed(cfg["seed"])
        n_val = min(len(data.val_x), EVAL_IMAGES)

        @torch.no_grad()
        def evaluate() -> tuple[float, float]:
            model.eval()
            loss_sum, right = 0.0, 0
            for s in range(0, n_val, 500):
                x = adapter(data.val_x[s:min(s + 500, n_val)]).to(device)
                y = data.val_y[s:min(s + 500, n_val)].to(device)
                logits = model(x)
                loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
                right += (logits.argmax(-1) == y).sum().item()
            model.train()
            return loss_sum / n_val, right / n_val

        run.status = "running"
        self._emit_run(run, force=True)
        t0, seen = time.perf_counter(), 0
        for step in range(1, steps + 1):
            if run.stop.is_set():
                break
            for group in opt.param_groups:
                group["lr"] = lr_at(step)
            idx = torch.randint(0, len(data.train_x), (cfg["batch_size"],), generator=gen)
            x, y = adapter(data.train_x[idx]).to(device), data.train_y[idx].to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            balance = balance_loss(model)
            if not math.isfinite(loss.item()):
                raise LabError(f"the loss became {loss.item()} at step {step}: lower the learning rate "
                               "(or turn on grad_clip)")
            opt.zero_grad(set_to_none=True)
            (loss + balance).backward()
            if cfg["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            seen += len(idx)
            run.images_per_sec = seen / max(1e-9, time.perf_counter() - t0)
            acc = (logits.detach().argmax(-1) == y).float().mean().item()
            point = {"step": done_before + step, "loss": round(loss.item(), 4), "lr": lr_at(step),
                     "acc": round(acc, 4)}
            if step % cfg["eval_every"] == 0 or step == steps:
                val_loss, val_acc = evaluate()
                point.update(val_loss=round(val_loss, 4), val_acc=round(val_acc, 4))
            run.history.append(point)
            run.step = step
            self._emit_run(run)

        if run.step == 0:
            return
        if "val_loss" not in run.history[-1]:  # stopped early: measure where it got to
            val_loss, val_acc = evaluate()
            run.history[-1].update(val_loss=round(val_loss, 4), val_acc=round(val_acc, 4))
        model.eval()
        last = run.history[-1]
        old = (prior or {}) if done_before else {}
        meta = {
            "format": WEIGHTS_FORMAT, "version": 2, "task": "image", "fingerprint": graph_fingerprint,
            "steps": done_before + run.step, "dataset": src.name, "classes": class_names(src, info.classes),
            "image_shape": list(src.shape), "loss": last["loss"], "val_loss": last["val_loss"],
            "val_acc": last["val_acc"], "params": run.params, "saved": time.time(),
            "history": _thin((old.get("history") or []) + run.history, 400),
            "runs": (old.get("runs") or []) + [{"dataset": src.name, "steps": run.step, "loss": last["loss"],
                                               "val_loss": last["val_loss"], "val_acc": last["val_acc"],
                                               "ended": time.time()}],
        }
        with self.ws.lock:
            if not run.deleted:
                self._save_state(run.doc_id, model, meta)
                run.message = (f"saved weights after {done_before + run.step:,} steps: "
                               f"{last['val_acc'] * 100:.1f}% of {n_val:,} validation images right")

    # ----- datasets --------------------------------------------------------
    def image_data(self, name: str) -> images.Images:
        """A dataset's images, drawn or downloaded now if needed."""
        try:
            with self._loading:
                return images.load(images.check_name(name))
        except ImageDataError as e:
            raise LabError(str(e)) from None

    def download_images(self, name: str) -> dict:
        """Download a dataset now (training would do it too), reporting
        progress as "download" workspace events."""
        last = [0.0]

        def say(message: str) -> None:
            if time.time() - last[0] > 0.3:
                last[0] = time.time()
                self.ws._emit({"type": "download", "dataset": name, "message": message})

        try:
            with self._loading:
                images.load(images.check_name(name), say)
        except ImageDataError as e:
            raise LabError(str(e)) from None
        finally:
            self.ws._emit({"type": "download", "dataset": name, "message": "", "done": True})
        return images.info(name)

    def image_samples(self, name: str, per_class: int = 8) -> dict:
        """A few training images of each class, for a first look at a dataset."""
        if images.check_name(name) and not images.available(name):
            src = images.SOURCES[name]
            raise LabError(f"{src.title} is not downloaded yet ({src.download / 1e6:.0f} MB)")
        data = self.image_data(name)
        rows = []
        for k, label in enumerate(data.source.classes):
            idx = (data.train_y == k).nonzero().flatten()[:per_class]
            rows.append({"label": label, "images": [images.encode(data.train_x[i]) for i in idx.tolist()]})
        return {**images.info(name), "mean": data.mean, "std": data.std, "rows": rows}

    # ----- looking at a trained classifier ---------------------------------
    def _setup(self, doc_id: str | None, dataset: str | None) -> tuple:
        with self.ws.lock:
            doc = self.ws.get(doc_id)
            if not doc.editable:
                raise LabError(f"{doc.id!r} is a read-only structure view")
            info = image_info(doc.graph, doc.inference)
            model, meta, note = self._model_for(doc, None)
            if meta is not None and meta.get("task") != "image":
                meta = None
            cfg = image_training_config({}, doc.graph.meta.get("training"), info)
        name = dataset or (meta or {}).get("dataset") or cfg["dataset"]
        try:
            images.check_name(name)
        except ImageDataError as e:
            raise LabError(str(e)) from None
        if not images.available(name):
            src = images.SOURCES[name]
            raise LabError(f"{src.title} is not downloaded yet: training on it downloads it "
                           f"({src.download / 1e6:.0f} MB, once)")
        data = self.image_data(name)
        if info.classes < len(data.source.classes):
            raise LabError(f"the model has {info.classes} outputs but {name} has {len(data.source.classes)} classes")
        adapter = adapter_for(name, info, data)
        if meta is not None and meta.get("dataset") != name:
            note = (note + "; " if note else "") + f"the weights learned {meta.get('dataset')}, not {name}"
        return doc, info, data, adapter, model, meta, note

    def _pick(self, data: images.Images, index: int | None, pixels: Any) -> tuple[Any, int | None]:
        if pixels is not None:
            try:
                return images.pixels_to_image(pixels, data.source.shape), None
            except ImageDataError as e:
                raise LabError(str(e)) from None
        index = 0 if index is None else int(index)
        if not 0 <= index < len(data.val_x):
            raise LabError(f"index must be between 0 and {len(data.val_x) - 1} (a validation image)")
        return data.val_x[index], int(data.val_y[index])

    def classify(self, doc_id: str | None, index: int | None = None, pixels: Any = None,
                 dataset: str | None = None) -> dict:
        """The model's class probabilities for one validation image (by
        ``index``) or for ``pixels`` ([H][W] or [C][H][W], values 0-1)."""
        import torch

        doc, info, data, adapter, model, meta, note = self._setup(doc_id, dataset)
        img, label = self._pick(data, index, pixels)
        with torch.no_grad():
            probs = model(adapter(img.unsqueeze(0)))[0].float().softmax(-1)
        names = class_names(data.source, info.classes)
        predicted = int(probs.argmax())
        return {"dataset": data.source.name, "index": None if pixels is not None else (index or 0),
                "label": label, "label_name": names[label] if label is not None else None,
                "predicted": predicted, "predicted_name": names[predicted],
                "probs": [round(float(p), 4) for p in probs], "classes": names, "image": images.encode(img),
                "shape": list(img.shape), "trained": meta is not None, "note": note,
                "weights": _weights_summary(meta)}

    def evaluate_images(self, doc_id: str | None, dataset: str | None = None, limit: int = EVAL_IMAGES) -> dict:
        """Accuracy on the validation images, the confusion matrix (true class
        x predicted), and some images with their predictions, mistakes first
        by how sure the model was."""
        import torch

        if not 1 <= limit <= 10000:
            raise LabError("limit must be between 1 and 10000")
        doc, info, data, adapter, model, meta, note = self._setup(doc_id, dataset)
        n = min(limit, len(data.val_x))
        probs = []
        with torch.no_grad():
            for s in range(0, n, 500):
                probs.append(model(adapter(data.val_x[s:min(s + 500, n)])).float().softmax(-1))
        p = torch.cat(probs)
        y = data.val_y[:n]
        conf, pred = p.max(-1)
        k = len(data.source.classes)
        cols = info.classes if int(pred.max()) >= k else k
        confusion = torch.zeros(k, cols, dtype=torch.long)
        confusion.index_put_((y, pred), torch.ones(n, dtype=torch.long), accumulate=True)
        names = class_names(data.source, info.classes)
        right = pred == y
        per_class = [round(float(right[y == c].float().mean()), 4) if (y == c).any() else None for c in range(k)]

        def item(i: int) -> dict:
            return {"index": i, "label": int(y[i]), "predicted": int(pred[i]), "prob": round(float(conf[i]), 4),
                    "p_true": round(float(p[i, y[i]]), 4), "image": images.encode(data.val_x[i])}

        wrong = (~right).nonzero().flatten()
        wrong = wrong[conf[wrong].argsort(descending=True)][:SHOWN]
        off = confusion.clone()
        off[torch.arange(k), torch.arange(k)] = 0
        pairs = [(int(v), int(i) // cols, int(i) % cols) for v, i in zip(*off.flatten().topk(min(3, off.numel())))
                 if v > 0]  # (count, true class, predicted class)
        accuracy = float(right.float().mean())
        summary = f"{accuracy * 100:.1f}% of {n:,} validation images right"
        if pairs:
            summary += "; most often mistaken: " + ", ".join(f"{names[t]} taken for {names[q]} ({v})"
                                                             for v, t, q in pairs)
        return {"dataset": data.source.name, "images": n, "accuracy": round(accuracy, 4), "classes": names,
                "confusion": confusion.tolist(), "per_class": per_class, "summary": summary,
                "shape": list(data.source.shape), "gallery": [item(i) for i in range(min(SHOWN, n))],
                "mistakes": [item(i) for i in wrong.tolist()], "trained": meta is not None, "note": note,
                "weights": _weights_summary(meta)}

    def feature_maps(self, doc_id: str | None, node: str, block: str | None = None, index: int | None = None,
                     pixels: Any = None, dataset: str | None = None, max_channels: int = 64) -> dict:
        """What layer ``node`` outputs for one image: each channel as a small
        gray picture (scaled to its own range; min and max say the real
        values), or a row of numbers for a flat layer. A Conv2d reading 1 or 3
        channels also returns its learned filters."""
        import torch

        from . import service
        from .compile import capture

        doc, info, data, adapter, model, meta, note = self._setup(doc_id, dataset)
        try:
            graph, inf = service.graph_at(doc, block)
        except EditError as e:
            raise LabError(str(e)) from None
        if node not in graph.nodes or node not in inf.nodes or inf.nodes[node].out is None:
            raise LabError(f"no layer {node!r}" + (f" in block {block!r}" if block else ""))
        out = inf.nodes[node].out
        if out.rank not in (2, 4):
            raise LabError(f"{node!r} outputs {out}: feature maps need [B, channels, H, W] (or [B, features])")
        if not 1 <= max_channels <= 512:
            raise LabError("max_channels must be between 1 and 512")
        img, label = self._pick(data, index, pixels)
        with torch.no_grad(), capture(block, node) as found:
            probs = model(adapter(img.unsqueeze(0)))[0].float().softmax(-1)
        if not found:
            raise LabError(f"{node!r} did not run for this input")
        paths = {id(m): p for p, m in model.named_modules()}
        calls = []
        for (mod, t), label_text in zip(found, _call_labels([paths.get(id(m), "") for m, _ in found])):
            t = t[0].detach().float()
            call: dict[str, Any] = {"path": paths.get(id(mod), ""), "label": label_text}
            if t.dim() == 3:
                c = t.shape[0]
                shown = t[:max_channels]
                lo = shown.amin(dim=(1, 2), keepdim=True)
                hi = shown.amax(dim=(1, 2), keepdim=True)
                u8 = ((shown - lo) / (hi - lo).clamp_min(1e-12) * 255).round().to(torch.uint8)
                means = shown.mean(dim=(1, 2))
                call.update(kind="maps", channels=c, shown=len(shown), h=t.shape[1], w=t.shape[2],
                            maps=[images.encode(m.unsqueeze(0)) for m in u8],
                            min=[round(float(v), 4) for v in lo.flatten()],
                            max=[round(float(v), 4) for v in hi.flatten()],
                            mean=[round(float(v), 4) for v in means],
                            strongest=[int(i) for i in means.argsort(descending=True)[:8]],
                            dead=int((hi.flatten() <= 0).sum()) if bool((t >= 0).all()) else 0)
            else:
                vals = t.flatten()
                call.update(kind="vector", features=len(vals),
                            values=[round(float(v), 4) for v in vals[:512]],
                            min=round(float(vals.min()), 4), max=round(float(vals.max()), 4))
            calls.append(call)
        filters = None
        conv = getattr(found[0][0], node, None)
        if graph.nodes[node].op == "Conv2d" and conv is not None and conv.weight.shape[1] in (1, 3):
            w = conv.weight.detach().float()[:max_channels]  # [out, in, kh, kw]
            scale = float(w.abs().max()) or 1.0
            u8 = ((w / scale * 127.5) + 127.5).round().clamp(0, 255).to(torch.uint8)
            filters = {"in": w.shape[1], "k": list(w.shape[2:]), "scale": round(scale, 4),
                       "items": [images.encode(f) for f in u8]}
        names = class_names(data.source, info.classes)
        predicted = int(probs.argmax())
        return {"node": node, "block": block, "op": graph.nodes[node].op, "dataset": data.source.name,
                "index": None if pixels is not None else (index or 0), "label": label,
                "label_name": names[label] if label is not None else None, "predicted": predicted,
                "predicted_name": names[predicted], "prob": round(float(probs[predicted]), 4),
                "image": images.encode(img), "shape": list(img.shape), "calls": calls, "filters": filters,
                "trained": meta is not None, "note": note, "weights": _weights_summary(meta)}

    # ----- one view of the whole stack -------------------------------------
    def stack(self, doc_id: str | None) -> dict:
        doc = self.ws.get(doc_id)
        if not doc.editable or not is_image_graph(doc.graph):
            out = super().stack(doc_id)
            out["image"] = None
            if out.get("lm") is None and doc.editable:
                out["reason"] = (f"{out['reason']}. Image classifiers train too: {IMAGE_NEEDS}")
            return out
        out: dict[str, Any] = {"doc": doc.id, "lm": None, "datasets": [], "kinds": [], "defaults": IMAGE_DEFAULTS,
                               "docs": IMAGE_DOCS}
        try:
            info = image_info(doc.graph, doc.inference)
        except LabError as e:
            out.update(image=None, reason=str(e))
            return out
        listing = []
        for d in images.listing():
            try:
                note = adapter_for(d["name"], info).note
                fits = info.classes >= len(d["classes"])
                if not fits:
                    note = f"needs {len(d['classes'])} outputs; the model has {info.classes}"
            except LabError as e:
                fits, note = False, str(e)
            listing.append({**d, "fits": fits, "note": note})
        out["image"] = {"input": info.input_id, "output": info.output_id, "shape": list(info.shape),
                        "classes": info.classes}
        out["warning"] = doc.inference.softmax_output
        out["image_datasets"] = listing
        out["training"] = image_training_config({}, doc.graph.meta.get("training"), info)
        meta = self.weights_meta(doc.id)
        if meta is not None and meta.get("task") != "image":
            meta = None
        out["loops"] = find_loops(doc.graph, doc.inference)
        out["weights"] = _weights_summary(meta, fingerprint(doc.graph), None,
                                          self._unusable(doc.id) if meta else None)
        run = self.run
        out["run"] = run.summary() if run and run.doc_id == doc.id else None
        out["busy"] = run.doc_id if run and run.active and run.doc_id != doc.id else None
        return out

