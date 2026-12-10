"""Images for classifiers: datasets, and fitting them to a model's input.

Two datasets are drawn by code (deterministic, nothing downloaded, ready in a
few seconds): ``digits``, handwriting-style digits like MNIST, and ``shapes``,
small color pictures of ten shapes. Three classic datasets download once into
a cache folder (``~/.cache/nndesigner/datasets``, or ``$NNDESIGNER_DATA``):
MNIST, Fashion-MNIST and CIFAR-10. They are read as raw bytes (IDX files and
CIFAR's binary records), never unpickled.

Any dataset fits any classifier whose input is an image or a flat vector:
pixels are scaled to 0-1, gray images are repeated over 3 channels (or color
ones turned gray), resized to the model's height and width, then normalized
so the training images have mean 0 and standard deviation 1.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import math
import os
import struct
import tarfile
import threading
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

GENERATED_SEED = "nndesigner:images"


class ImageDataError(ValueError):
    pass


@dataclass(frozen=True)
class ImageSource:
    name: str
    title: str
    description: str
    classes: tuple[str, ...]
    shape: tuple[int, int, int]  # channels, height, width
    train: int  # images
    val: int
    download: int = 0  # bytes downloaded the first time; 0 for datasets drawn here
    files: tuple[tuple[str, str], ...] = ()  # (url, file name)
    credit: str = ""

    @property
    def builtin(self) -> bool:
        return not self.files


_MNIST = "https://ossci-datasets.s3.amazonaws.com/mnist/"
_FASHION = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
_IDX = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz")
SHAPES = ("circle", "ring", "triangle", "square", "hexagon", "star", "cross", "crescent", "half disc", "bar")

SOURCES: dict[str, ImageSource] = {s.name: s for s in [
    ImageSource("digits", "Digits (drawn here)",
                "Handwriting-style digits 0-9, drawn by code with random slant, size, stroke and wobble: "
                "28x28 gray, white on black, like MNIST without the download.",
                tuple(str(i) for i in range(10)), (1, 28, 28), 12000, 2000),
    ImageSource("shapes", "Shapes (drawn here)",
                "Ten kinds of shape in random colors, sizes, positions and angles: 32x32 color, the size "
                "of CIFAR-10 pictures. Hexagons and circles are easy to confuse.",
                SHAPES, (3, 32, 32), 10000, 2000),
    ImageSource("mnist", "MNIST", "70,000 handwritten digits by US Census Bureau staff and high-school students: 28x28 gray. "
                "The classic first dataset.", tuple(str(i) for i in range(10)), (1, 28, 28), 60000, 10000,
                11_594_722, tuple((_MNIST + f, f) for f in _IDX), "Yann LeCun, Corinna Cortes and Chris Burges"),
    ImageSource("fashion-mnist", "Fashion-MNIST", "70,000 photos of clothing in 10 kinds: 28x28 gray, a "
                "harder drop-in for MNIST.",
                ("T-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "boot"),
                (1, 28, 28), 60000, 10000, 30_878_645, tuple((_FASHION + f, f) for f in _IDX), "Zalando Research"),
    ImageSource("cifar10", "CIFAR-10", "60,000 small color photos of 10 kinds of object: 32x32. Much harder "
                "than digits; a small CNN reaches about 70-80%.",
                ("airplane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"),
                (3, 32, 32), 50000, 10000, 170_052_171,
                (("https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz", "cifar-10-binary.tar.gz"),),
                "Alex Krizhevsky, Vinod Nair and Geoffrey Hinton"),
]}


@dataclass
class Images:
    source: ImageSource
    train_x: Any  # uint8 [N, C, H, W]
    train_y: Any  # long [N]
    val_x: Any
    val_y: Any
    mean: float = 0.0  # of the training pixels scaled to 0-1
    std: float = 1.0
    extra: dict = field(default_factory=dict)


def cache_dir() -> Path:
    return Path(os.environ.get("NNDESIGNER_DATA") or Path.home() / ".cache" / "nndesigner" / "datasets")


def available(name: str) -> bool:
    src = SOURCES[name]
    return src.builtin or all((cache_dir() / name / f).is_file() for _, f in src.files)


def info(name: str) -> dict:
    s = SOURCES[name]
    c, h, w = s.shape
    return {"name": s.name, "title": s.title, "description": s.description, "classes": list(s.classes),
            "shape": list(s.shape), "kind": f"{h}x{w} {'gray' if c == 1 else 'color'}", "train": s.train,
            "val": s.val, "builtin": s.builtin, "download": s.download, "available": available(name),
            "credit": s.credit}


def listing() -> list[dict]:
    return [info(n) for n in SOURCES]


def check_name(name: Any) -> str:
    if name not in SOURCES:
        raise ImageDataError(f"no image dataset {name!r}; image datasets: {', '.join(SOURCES)}")
    return name


_CACHE: dict[str, Images] = {}
_LOCK = threading.Lock()


def load(name: str, progress: Callable[[str], None] | None = None,
         stop: threading.Event | None = None) -> Images:
    """The dataset's images as uint8 tensors, drawn or downloaded on first use."""
    import torch

    check_name(name)
    with _LOCK:
        if name in _CACHE:
            return _CACHE[name]
        src = SOURCES[name]
        say = progress or (lambda _m: None)
        if src.builtin:
            say(f"drawing the {name} dataset")
            draw = _digits if name == "digits" else _shapes
            rng = torch.Generator().manual_seed(int(hashlib.sha256(f"{GENERATED_SEED}:{name}".encode()).hexdigest()[:12], 16))
            x, y = draw(src.train + src.val, rng)
            tx, ty, vx, vy = x[:src.train], y[:src.train], x[src.train:], y[src.train:]
        else:
            folder = cache_dir() / name
            for url, fname in src.files:
                path = folder / fname
                if not path.is_file():
                    _download(url, path, src, say, stop)
            say(f"reading {src.title}")
            if name == "cifar10":
                tx, ty, vx, vy = _read_cifar(folder / src.files[0][1])
            else:
                tx, ty, vx, vy = (_read_idx(folder / f) for f in _IDX)
                tx, vx = tx.unsqueeze(1), vx.unsqueeze(1)
            if tuple(tx.shape[1:]) != src.shape or len(tx) != len(ty) or len(vx) != len(vy):
                raise ImageDataError(f"the {src.title} files in {folder} are not what was expected; delete the "
                                     "folder to download them again")
        scaled = tx[:20000].float() / 255
        images = Images(src, tx, ty.long(), vx, vy.long(), round(scaled.mean().item(), 4),
                        round(scaled.std().item(), 4))
        _CACHE[name] = images
        return images


def _download(url: str, path: Path, src: ImageSource, say: Callable[[str], None],
              stop: threading.Event | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    mb = src.download / 1e6
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as out:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while True:
                if stop is not None and stop.is_set():
                    raise ImageDataError("stopped while downloading")
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                size = f" of {total / 1e6:.0f} MB" if total else ""
                say(f"downloading {src.title} ({mb:.0f} MB, once): {path.name} {done / 1e6:.0f}{size} MB")
        os.replace(part, path)
    except OSError as e:
        raise ImageDataError(f"could not download {url}: {e}") from None
    finally:
        part.unlink(missing_ok=True)


def _read_idx(path: Path):
    """An IDX file (MNIST's format): a magic number, the dimensions, then bytes."""
    import torch

    with gzip.open(path, "rb") as f:
        data = f.read()
    if len(data) < 8 or data[:2] != b"\0\0" or data[2] != 0x08:
        raise ImageDataError(f"{path.name} is not an IDX file of bytes")
    rank = data[3]
    dims = struct.unpack(f">{rank}I", data[4:4 + 4 * rank])
    body = data[4 + 4 * rank:]
    if len(body) != math.prod(dims):
        raise ImageDataError(f"{path.name} is cut short")
    return torch.frombuffer(bytearray(body), dtype=torch.uint8).reshape(dims)


def _read_cifar(path: Path):
    """CIFAR-10's binary version: records of 1 label byte and 3072 pixel bytes."""
    import torch

    record = 1 + 3 * 32 * 32
    parts: dict[str, bytes] = {}
    with tarfile.open(path, "r:gz") as tar:  # members are read, never extracted to disk
        for m in tar.getmembers():
            base = m.name.rsplit("/", 1)[-1]
            if m.isfile() and base.endswith(".bin") and ("data_batch" in base or "test_batch" in base):
                parts[base] = tar.extractfile(m).read()

    def split(names: list[str]):
        raw = b"".join(parts[n] for n in names if n in parts)
        if not raw or len(raw) % record:
            raise ImageDataError(f"{path.name} does not hold CIFAR-10's binary batches")
        t = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(-1, record)
        return t[:, 1:].reshape(-1, 3, 32, 32).clone(), t[:, 0].long()

    tx, ty = split([f"data_batch_{i}.bin" for i in range(1, 6)])
    vx, vy = split(["test_batch.bin"])
    return tx, ty, vx, vy


# ---------------------------------------------------------------------------
# drawn by code

def _arc(cx: float, cy: float, rx: float, ry: float, a0: float, a1: float, n: int = 12) -> list[tuple[float, float]]:
    """Points along an ellipse; angles in degrees, y pointing down (so 270 is the top)."""
    return [(cx + rx * math.cos(math.radians(a)), cy + ry * math.sin(math.radians(a)))
            for a in (a0 + (a1 - a0) * i / n for i in range(n + 1))]


# Each digit has a few ways to write it; each way is one or more strokes in a
# unit box (x right, y down).
GLYPHS: list[list[list[list[tuple[float, float]]]]] = [
    [[_arc(0.5, 0.5, 0.21, 0.32, 0, 360, 20)], [_arc(0.5, 0.5, 0.15, 0.33, -60, 300, 20)]],
    [[[(0.37, 0.3), (0.52, 0.17), (0.52, 0.83)]], [[(0.5, 0.17), (0.5, 0.83)]],
     [[(0.37, 0.3), (0.52, 0.17), (0.52, 0.83)], [(0.38, 0.83), (0.66, 0.83)]]],
    [[_arc(0.5, 0.36, 0.21, 0.19, 180, 390) + [(0.28, 0.83), (0.75, 0.83)]],
     [_arc(0.5, 0.34, 0.2, 0.17, 200, 400) + [(0.42, 0.66), (0.28, 0.8)] + _arc(0.36, 0.76, 0.07, 0.06, 150, 400, 6)[1:]
      + [(0.75, 0.8)]]],
    [[_arc(0.49, 0.33, 0.19, 0.16, 200, 450, 10) + _arc(0.49, 0.66, 0.22, 0.17, 270, 520, 10)[1:]],
     [[(0.28, 0.17), (0.7, 0.17), (0.47, 0.44)] + _arc(0.48, 0.64, 0.22, 0.19, 270, 520, 10)]],
    [[[(0.62, 0.83), (0.62, 0.17), (0.25, 0.62), (0.77, 0.62)]],
     [[(0.32, 0.17), (0.27, 0.6), (0.77, 0.6)], [(0.63, 0.33), (0.63, 0.85)]]],
    [[[(0.72, 0.17), (0.34, 0.17), (0.31, 0.47)] + _arc(0.49, 0.63, 0.22, 0.2, 235, 520, 12)],
     [[(0.33, 0.17), (0.31, 0.47)] + _arc(0.49, 0.63, 0.22, 0.2, 235, 520, 12), [(0.33, 0.17), (0.72, 0.17)]]],
    [[[(0.68, 0.17), (0.52, 0.27), (0.4, 0.41), (0.33, 0.56)] + _arc(0.51, 0.66, 0.19, 0.17, 180, 540, 16)],
     [[(0.6, 0.15), (0.38, 0.5)] + _arc(0.51, 0.66, 0.18, 0.17, 200, 560, 16)]],
    [[[(0.26, 0.17), (0.75, 0.17), (0.44, 0.83)]],
     [[(0.26, 0.17), (0.75, 0.17), (0.44, 0.83)], [(0.38, 0.5), (0.68, 0.5)]],
     [[(0.28, 0.22), (0.3, 0.17), (0.75, 0.17), (0.6, 0.45), (0.5, 0.83)]]],
    [[_arc(0.5, 0.32, 0.17, 0.15, 90, 450, 14), _arc(0.5, 0.66, 0.21, 0.18, -90, 270, 16)],
     [_arc(0.5, 0.32, 0.17, 0.15, 90, 450, 14) + _arc(0.5, 0.66, 0.21, 0.18, -90, 270, 16)[1:]]],
    [[_arc(0.5, 0.35, 0.19, 0.17, 0, 360, 16) + [(0.67, 0.58), (0.6, 0.83)]],
     [_arc(0.5, 0.35, 0.19, 0.17, 0, 360, 16) + [(0.69, 0.6), (0.62, 0.78), (0.48, 0.84), (0.36, 0.8)]]],
]


def _digits(n: int, gen) -> tuple[Any, Any]:
    """Digits as polylines, bent, slanted and wobbled at random, then drawn
    with antialiased strokes."""
    import torch

    size = 28
    labels = torch.arange(n) % 10
    labels = labels[torch.randperm(n, generator=gen)]
    variant = (torch.rand(n, generator=gen) * 1000).long()
    out = torch.zeros(n, 1, size, size, dtype=torch.uint8)
    c = (torch.arange(size, dtype=torch.float32) + 0.5) / size
    pix = torch.stack(torch.meshgrid(c, c, indexing="xy"), -1).reshape(1, 1, -1, 2)  # [1, 1, P, (x, y)]
    for digit, ways in enumerate(GLYPHS):
        for v, strokes in enumerate(ways):
            where = ((labels == digit) & (variant % len(ways) == v)).nonzero().flatten()
            pts = torch.tensor([p for s in strokes for p in s], dtype=torch.float32)
            starts, k = [], 0
            for s in strokes:
                starts += list(range(k, k + len(s) - 1))
                k += len(s)
            ia = torch.tensor(starts)
            for chunk in where.split(250):
                m = len(chunk)
                r = lambda lo, hi: lo + (hi - lo) * torch.rand(m, 1, generator=gen)  # noqa: E731
                p = pts.unsqueeze(0) + 0.012 * torch.randn(m, len(pts), 2, generator=gen)
                # a smooth elastic bend: two random waves move every point a little
                for _ in range(2):
                    f = r(1.0, 3.0).unsqueeze(-1) * torch.randn(m, 1, 2, generator=gen)
                    phase = r(0, 2 * math.pi).unsqueeze(-1)
                    amp = r(-0.045, 0.045).unsqueeze(-1) * torch.randn(m, 1, 2, generator=gen)
                    p = p + amp * torch.sin(2 * math.pi * (p * f).sum(-1, keepdim=True) + phase)
                p = p - 0.5
                angle, shear = r(-0.3, 0.3), r(-0.4, 0.4)
                sx, sy = r(0.62, 1.1), r(0.75, 1.1)
                x, y = p[..., 0] * sx, p[..., 1] * sy
                x = x - shear * y
                cos, sin = torch.cos(angle), torch.sin(angle)
                p = torch.stack([x * cos - y * sin + 0.5 + r(-0.09, 0.09), x * sin + y * cos + 0.5 + r(-0.07, 0.07)], -1)
                a, b = p[:, ia].unsqueeze(2), p[:, ia + 1].unsqueeze(2)  # [m, S, 1, 2]
                ab = b - a
                t = (((pix - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-9)).clamp(0, 1)
                d = (pix - (a + t.unsqueeze(-1) * ab)).norm(dim=-1).amin(1)  # [m, P]
                half = r(0.025, 0.07)
                ink = ((half - d) * size + 0.5).clamp(0, 1)
                out[chunk] = (ink * 255).round().to(torch.uint8).reshape(m, 1, size, size)
    return out, labels


def _shapes(n: int, gen) -> tuple[Any, Any]:
    """Shapes from signed distances (negative inside), in a random color on another."""
    import torch

    size = 32
    labels = torch.arange(n) % len(SHAPES)
    labels = labels[torch.randperm(n, generator=gen)]
    c = (torch.arange(size, dtype=torch.float32) + 0.5) / size
    px, py = torch.meshgrid(c, c, indexing="xy")
    px, py = px.reshape(1, -1), py.reshape(1, -1)
    out = torch.zeros(n, 3, size, size, dtype=torch.uint8)
    for chunk in torch.arange(n).split(1000):
        m = len(chunk)
        r = lambda lo, hi: lo + (hi - lo) * torch.rand(m, 1, generator=gen)  # noqa: E731
        rad = r(0.2, 0.34)
        cx, cy = r(0.5, 0.5) + (0.48 - rad) * r(-1, 1), r(0.5, 0.5) + (0.48 - rad) * r(-1, 1)
        theta = r(0, 2 * math.pi)
        dx, dy = px - cx, py - cy
        u = dx * torch.cos(theta) + dy * torch.sin(theta)  # the shape's own frame
        v = -dx * torch.sin(theta) + dy * torch.cos(theta)
        dist = torch.sqrt(u * u + v * v)
        phi = torch.atan2(v, u)

        def polygon(k: int):
            edges = torch.stack([u * math.cos(2 * math.pi * i / k) + v * math.sin(2 * math.pi * i / k)
                                 for i in range(k)])
            return edges.amax(0) - rad * math.cos(math.pi / k)

        def box(hx, hy):
            return torch.maximum(u.abs() - hx, v.abs() - hy)

        t = (phi * 5 / (2 * math.pi)) % 1
        star_r = rad * (0.45 + 0.55 * (1 - 2 * (t - 0.5).abs()) ** 1.5)
        sdf = {
            "circle": dist - rad,
            "ring": (dist - rad * 0.72).abs() - rad * 0.24,
            "triangle": polygon(3) * 0.9,
            "square": polygon(4) * 0.85,
            "hexagon": polygon(6),
            "star": (dist - star_r) * 0.55,
            "cross": torch.minimum(box(rad, rad * 0.3), box(rad * 0.3, rad)),
            "crescent": torch.maximum(dist - rad, -(torch.sqrt((u - rad * 0.5) ** 2 + v * v) - rad * 0.8)),
            "half disc": torch.maximum(dist - rad, v),
            "bar": box(rad * 1.1, rad * 0.3),
        }
        d = torch.stack([sdf[s] for s in SHAPES])[labels[chunk], torch.arange(m)]
        alpha = (0.5 - d * size).clamp(0, 1).unsqueeze(1)  # [m, 1, P]
        fg = torch.rand(m, 3, 1, generator=gen)
        bg = torch.rand(m, 3, 1, generator=gen)
        luma = torch.tensor([0.299, 0.587, 0.114]).reshape(1, 3, 1)
        close = ((fg * luma).sum(1) - (bg * luma).sum(1)).abs() < 0.3
        bg = torch.where(close.unsqueeze(1), 1 - fg, bg)
        img = bg * (1 - alpha) + fg * alpha + 0.03 * torch.randn(m, 3, size * size, generator=gen)
        out[chunk] = (img.clamp(0, 1) * 255).round().to(torch.uint8).reshape(m, 3, size, size)
    return out, labels


# ---------------------------------------------------------------------------
# from a dataset's images to a model's input

class Adapter:
    """Turns uint8 images [N, C, H, W] into the model's input [N, *shape]."""

    def __init__(self, image_shape: tuple[int, int, int], model_shape: tuple[int, ...], mean: float, std: float):
        c, h, w = image_shape
        self.image_shape, self.model_shape = image_shape, tuple(model_shape)
        self.mean, self.std = mean, max(std, 1e-6)
        rank = len(self.model_shape)
        if rank == 3:
            ct, ht, wt = self.model_shape
            self.flat = False
        elif rank == 2:
            (ht, wt), ct = self.model_shape, 1
            self.flat = False
        elif rank == 1:
            n = self.model_shape[0]
            self.flat = True
            s1, s3 = math.isqrt(n), math.isqrt(n // 3)
            if n == c * h * w:
                ct, ht, wt = c, h, w
            elif n == h * w:
                ct, ht, wt = 1, h, w
            elif s1 * s1 == n:
                ct, ht, wt = 1, s1, s1
            elif n % 3 == 0 and s3 * s3 * 3 == n:
                ct, ht, wt = 3, s3, s3
            else:
                raise ImageDataError(f"the model reads {n} numbers per example, which is not a picture: "
                                     f"{c}x{h}x{w} images need {c * h * w} (or {h * w} in gray); "
                                     "or give the input an image shape like [1, 28, 28]")
        else:
            raise ImageDataError(f"an image classifier's input is [B, C, H, W], [B, H, W] or [B, features]; "
                                 f"this one is [B, {', '.join(map(str, self.model_shape))}]")
        if ct != c and (c, ct) not in ((1, 3), (3, 1)):
            raise ImageDataError(f"the model's input has {ct} channels, but the images have {c} "
                                 "(1 for gray, 3 for color)")
        self.target = (ct, ht, wt)
        changes = []
        if ct != c:
            changes.append("repeated over 3 color channels" if c == 1 else "turned gray")
        if (ht, wt) != (h, w):
            changes.append(f"resized to {ht}x{wt}")
        if self.flat:
            changes.append(f"flattened to {ct * ht * wt} numbers")
        self.note = (f"{h}x{w} {'gray' if c == 1 else 'color'} images are " + ", ".join(changes)
                     + f" for the model's input [{', '.join(map(str, self.model_shape))}]") if changes else ""

    def __call__(self, x):
        import torch.nn.functional as F

        x = x.float() / 255
        c, ct = self.image_shape[0], self.target[0]
        if ct != c:
            x = x.repeat(1, 3, 1, 1) if c == 1 else (x * x.new_tensor([0.299, 0.587, 0.114]).reshape(1, 3, 1, 1)).sum(1, keepdim=True)
        if tuple(x.shape[2:]) != self.target[1:]:
            down = self.target[1] < x.shape[2]
            x = F.interpolate(x, size=self.target[1:], mode="bilinear", align_corners=False, antialias=down)
        x = (x - self.mean) / self.std
        return x.reshape(len(x), *self.model_shape)


def encode(img) -> str:
    """A uint8 image [C, H, W] as base64 bytes, for the canvas to draw."""
    return base64.b64encode(img.contiguous().numpy().tobytes() if hasattr(img, "numpy") else bytes(img)).decode()


def pixels_to_image(pixels: Any, shape: tuple[int, int, int]):
    """A drawing ([H][W] or [C][H][W] of 0-1 values) as a uint8 image [C, H, W] of ``shape``."""
    import torch
    import torch.nn.functional as F

    try:
        t = torch.tensor(pixels, dtype=torch.float32)
    except (TypeError, ValueError):
        raise ImageDataError("pixels must be rows of numbers from 0 to 1") from None
    if t.dim() == 2:
        t = t.unsqueeze(0)
    if t.dim() != 3 or t.shape[0] not in (1, 3) or not 4 <= t.shape[1] <= 512 or not 4 <= t.shape[2] <= 512:
        raise ImageDataError("pixels must be [height][width] (gray) or [channels][height][width], 4 to 512 a side")
    c = shape[0]
    if t.shape[0] != c:
        t = t.repeat(3, 1, 1) if t.shape[0] == 1 else (t * torch.tensor([0.299, 0.587, 0.114]).reshape(3, 1, 1)).sum(0, keepdim=True)
    if tuple(t.shape[1:]) != shape[1:]:
        t = F.interpolate(t.unsqueeze(0), size=shape[1:], mode="bilinear", align_corners=False, antialias=True)[0]
    return (t.clamp(0, 1) * 255).round().to(torch.uint8)


def ascii_art(img) -> str:
    """A small gray picture in characters, for agents that read text."""
    import torch.nn.functional as F

    x = img.float().mean(0, keepdim=True).unsqueeze(0) / 255
    h, w = x.shape[2:]
    if w > 28:
        x = F.interpolate(x, size=(round(h * 28 / w), 28), mode="area")
    ramp = " .:-=+*#%@"
    return "\n".join("".join(ramp[min(9, int(v * 10))] for v in row) for row in x[0, 0].tolist())

