"""The layer catalog: parameters, shape rules, parameter counts and the
PyTorch constructor for every op the designer supports.

Arguments that follow from the input shape (``in_features``, ``in_channels``,
``num_features``...) are never parameters: they are inferred, so users and
agents only set what is a real design choice.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .graph import ID_RE


class ShapeError(ValueError):
    """The layer cannot accept the shapes flowing into it."""


class ParamError(ValueError):
    """A layer parameter is missing, unknown or has the wrong type."""


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple
    dtype: str = "float"  # "float" or "long" (token ids)

    @property
    def rank(self) -> int:
        return len(self.shape)

    def __str__(self) -> str:
        s = "[" + ", ".join(str(d) for d in self.shape) + "]"
        return s + (" long" if self.dtype == "long" else "")


REQUIRED = object()


@dataclass
class Param:
    name: str
    kind: str  # int | float | bool | choice | pair | padding | shape | name
    default: Any = REQUIRED
    doc: str = ""
    choices: tuple = ()
    min: float | None = None

    def describe(self) -> str:
        default = "required" if self.default is REQUIRED else f"default {self.default!r}"
        extra = f" one of {list(self.choices)}" if self.choices else ""
        return f"{self.name} ({self.kind}, {default}){extra}: {self.doc}"


@dataclass
class ModuleCall:
    """How to construct a layer: ``cls(*args, **kwargs)``. ``cls`` is either
    ``nn.<Name>`` or a class from ``helpers.py``."""
    cls: str
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)


@dataclass
class Inferred:
    out: TensorSpec
    params: int = 0
    module: ModuleCall | None = None


@dataclass
class OpSpec:
    name: str
    category: str
    summary: str
    params: list[Param]
    inputs: tuple[int, int | None]  # (min, max); max None = any number
    kind: str  # module | input | add | mul | cat | identity | block
    infer: Callable[[dict, list[TensorSpec]], Inferred] | None = None
    paper: tuple[str, str] | None = None

    def param(self, name: str) -> Param | None:
        return next((p for p in self.params if p.name == name), None)


# ---------------------------------------------------------------------------
# parameter validation

def _as_pair(name: str, v: Any) -> tuple[int, int]:
    if isinstance(v, bool):
        raise ParamError(f"{name} must be an int or [h, w]")
    if isinstance(v, int):
        return (v, v)
    if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(i, int) and not isinstance(i, bool) for i in v):
        return (v[0], v[1])
    raise ParamError(f"{name} must be an int or [h, w], got {v!r}")


def validate_params(spec: OpSpec, raw: dict) -> dict:
    unknown = set(raw) - {p.name for p in spec.params}
    if unknown:
        valid = ", ".join(p.name for p in spec.params) or "none"
        raise ParamError(f"{spec.name} has no parameter {sorted(unknown)[0]!r} (valid: {valid})")
    out: dict[str, Any] = {}
    for p in spec.params:
        v = raw.get(p.name)
        if v is None:
            if p.default is REQUIRED:
                raise ParamError(f"{spec.name} needs '{p.name}': {p.doc}")
            v = p.default
            if v is None:
                out[p.name] = None
                continue
        if p.kind == "int":
            if not isinstance(v, int) or isinstance(v, bool):
                raise ParamError(f"{p.name} must be an integer, got {v!r}")
        elif p.kind == "float":
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise ParamError(f"{p.name} must be a number, got {v!r}")
            v = float(v)
        elif p.kind == "bool":
            if not isinstance(v, bool):
                raise ParamError(f"{p.name} must be true or false, got {v!r}")
        elif p.kind == "choice":
            if v not in p.choices:
                raise ParamError(f"{p.name} must be one of {list(p.choices)}, got {v!r}")
        elif p.kind == "pair":
            v = _as_pair(p.name, v)
        elif p.kind == "padding":
            v = v if v == "same" else _as_pair(p.name, v)
        elif p.kind == "shape":
            if not isinstance(v, (list, tuple)) or not v:
                raise ParamError(f"{p.name} must be a list like ['B', 3, 32, 32]")
            for d in v:
                ok_int = isinstance(d, int) and not isinstance(d, bool) and d > 0
                ok_sym = isinstance(d, str) and ID_RE.match(d)
                if not (ok_int or ok_sym):
                    raise ParamError(f"{p.name}: each size must be a positive int or a name like 'B', got {d!r}")
            v = tuple(v)
        elif p.kind == "name":
            if not isinstance(v, str) or not ID_RE.match(v):
                raise ParamError(f"{p.name} must be a name, got {v!r}")
        if p.min is not None and isinstance(v, (int, float)) and v < p.min:
            raise ParamError(f"{p.name} must be at least {p.min}, got {v!r}")
        out[p.name] = v
    return out


# ---------------------------------------------------------------------------
# shape helpers

def _concrete(d: Any, what: str) -> int:
    if not isinstance(d, int):
        raise ShapeError(f"{what} must be a fixed size, but it is the symbolic size {d!r}")
    return d


def _float(x: TensorSpec, op: str) -> TensorSpec:
    if x.dtype != "float":
        raise ShapeError(f"{op} needs float values, but gets token ids {x}; put an Embedding first")
    return x


def _rank(x: TensorSpec, ranks: tuple[int, ...], op: str, layout: str) -> TensorSpec:
    if x.rank not in ranks:
        raise ShapeError(f"{op} expects {layout}, got {x}")
    return x


def _same(xs: list[TensorSpec], op: str) -> TensorSpec:
    for x in xs:
        _float(x, op)
    first = xs[0]
    for x in xs[1:]:
        if x.shape != first.shape:
            raise ShapeError(f"{op} needs identical shapes, got {', '.join(str(i) for i in xs)}")
    return first


def _ksize(k: tuple[int, int]) -> Any:
    return k[0] if k[0] == k[1] else k


def _spatial(size: int, k: int, s: int, p: int, what: str) -> int:
    out = (size + 2 * p - k) // s + 1
    if out <= 0:
        raise ShapeError(f"{what}: kernel {k} with padding {p} does not fit an input of size {size}")
    return out


# ---------------------------------------------------------------------------
# shape rules

def _linear(p, xs):
    x = _float(xs[0], "Linear")
    d_in = _concrete(x.shape[-1], "Linear's input features (last dimension)")
    d_out = p["out_features"]
    n = d_in * d_out + (d_out if p["bias"] else 0)
    kw = {} if p["bias"] else {"bias": False}
    return Inferred(TensorSpec(x.shape[:-1] + (d_out,)), n, ModuleCall("nn.Linear", (d_in, d_out), kw))


def _conv2d(p, xs):
    x = _rank(_float(xs[0], "Conv2d"), (4,), "Conv2d", "[batch, channels, height, width]")
    c = _concrete(x.shape[1], "Conv2d input channels")
    h = _concrete(x.shape[2], "Conv2d input height")
    w = _concrete(x.shape[3], "Conv2d input width")
    out_c, (kh, kw), (sh, sw), g = p["out_channels"], p["kernel_size"], p["stride"], p["groups"]
    if c % g or out_c % g:
        raise ShapeError(f"groups={g} must divide both in_channels={c} and out_channels={out_c}")
    pad = p["padding"]
    if pad == "same":
        if (sh, sw) != (1, 1):
            raise ShapeError("padding='same' only works with stride 1")
        oh, ow = h, w
    else:
        oh = _spatial(h, kh, sh, pad[0], "Conv2d height")
        ow = _spatial(w, kw, sw, pad[1], "Conv2d width")
    n = out_c * (c // g) * kh * kw + (out_c if p["bias"] else 0)
    kwargs: dict[str, Any] = {}
    if (sh, sw) != (1, 1):
        kwargs["stride"] = _ksize((sh, sw))
    if pad == "same":
        kwargs["padding"] = "same"
    elif pad != (0, 0):
        kwargs["padding"] = _ksize(pad)
    if g != 1:
        kwargs["groups"] = g
    if not p["bias"]:
        kwargs["bias"] = False
    return Inferred(TensorSpec((x.shape[0], out_c, oh, ow)), n,
                    ModuleCall("nn.Conv2d", (c, out_c, _ksize((kh, kw))), kwargs))


def _pool(cls: str):
    def infer(p, xs):
        x = _rank(_float(xs[0], cls), (4,), cls, "[batch, channels, height, width]")
        h = _concrete(x.shape[2], f"{cls} input height")
        w = _concrete(x.shape[3], f"{cls} input width")
        (kh, kw) = p["kernel_size"]
        (sh, sw) = p["stride"] or (kh, kw)
        (ph, pw) = p["padding"]
        if ph > kh // 2 or pw > kw // 2:
            raise ShapeError(f"{cls} padding must be at most half the kernel size")
        oh = _spatial(h, kh, sh, ph, f"{cls} height")
        ow = _spatial(w, kw, sw, pw, f"{cls} width")
        kwargs: dict[str, Any] = {}
        if p["stride"] is not None and (sh, sw) != (kh, kw):
            kwargs["stride"] = _ksize((sh, sw))
        if (ph, pw) != (0, 0):
            kwargs["padding"] = _ksize((ph, pw))
        return Inferred(TensorSpec((x.shape[0], x.shape[1], oh, ow)), 0,
                        ModuleCall(f"nn.{cls}", (_ksize((kh, kw)),), kwargs))
    return infer


def _adaptive_avg_pool(p, xs):
    x = _rank(_float(xs[0], "AdaptiveAvgPool2d"), (4,), "AdaptiveAvgPool2d", "[batch, channels, height, width]")
    oh, ow = p["output_size"]
    return Inferred(TensorSpec((x.shape[0], x.shape[1], oh, ow)), 0,
                    ModuleCall("nn.AdaptiveAvgPool2d", (_ksize((oh, ow)),)))


def _flatten(p, xs):
    x = xs[0]
    start = p["start_dim"] if p["start_dim"] >= 0 else x.rank + p["start_dim"]
    if not 0 <= start < x.rank:
        raise ShapeError(f"start_dim {p['start_dim']} is out of range for {x}")
    size = 1
    for d in x.shape[start:]:
        size *= _concrete(d, "Flatten's flattened dimensions")
    args = () if p["start_dim"] == 1 else (p["start_dim"],)
    return Inferred(TensorSpec(x.shape[:start] + (size,), x.dtype), 0, ModuleCall("nn.Flatten", args))


def _batchnorm(p, xs):
    x = _rank(_float(xs[0], "BatchNorm"), (2, 3, 4), "BatchNorm",
              "[batch, features], [batch, channels, length] or [batch, channels, height, width]")
    c = _concrete(x.shape[1], "BatchNorm channels (dimension 1)")
    cls = "nn.BatchNorm2d" if x.rank == 4 else "nn.BatchNorm1d"
    kw = {}
    if p["eps"] != 1e-5:
        kw["eps"] = p["eps"]
    if p["momentum"] != 0.1:
        kw["momentum"] = p["momentum"]
    return Inferred(x, 2 * c, ModuleCall(cls, (c,), kw))


def _layernorm(p, xs):
    x = _float(xs[0], "LayerNorm")
    d = _concrete(x.shape[-1], "LayerNorm's normalized (last) dimension")
    kw: dict[str, Any] = {}
    if p["eps"] != 1e-5:
        kw["eps"] = p["eps"]
    if not p["bias"]:
        kw["bias"] = False
    return Inferred(x, d * (2 if p["bias"] else 1), ModuleCall("nn.LayerNorm", (d,), kw))


def _rmsnorm(p, xs):
    x = _float(xs[0], "RMSNorm")
    d = _concrete(x.shape[-1], "RMSNorm's normalized (last) dimension")
    return Inferred(x, d, ModuleCall("nn.RMSNorm", (d,), {"eps": p["eps"]}))


def _dropout(p, xs):
    if not 0 <= p["p"] < 1:
        raise ShapeError("dropout probability p must be in [0, 1)")
    return Inferred(_float(xs[0], "Dropout"), 0, ModuleCall("nn.Dropout", (p["p"],)))


def _activation(cls: str, make: Callable[[dict], tuple[tuple, dict]] = lambda p: ((), {})):
    def infer(p, xs):
        args, kw = make(p)
        return Inferred(_float(xs[0], cls), 0, ModuleCall(f"nn.{cls}", args, kw))
    return infer


def _embedding(p, xs):
    x = xs[0]
    if x.dtype != "long":
        raise ShapeError(f"Embedding looks up token ids, so its input must be an Input with dtype 'long'; got {x}")
    v, d = p["num_embeddings"], p["embedding_dim"]
    return Inferred(TensorSpec(x.shape + (d,)), v * d, ModuleCall("nn.Embedding", (v, d)))


def _positional(p, xs):
    x = _rank(_float(xs[0], "PositionalEmbedding"), (3,), "PositionalEmbedding", "[batch, seq, dim]")
    d = _concrete(x.shape[2], "PositionalEmbedding dim")
    t = x.shape[1]
    if isinstance(t, int) and t > p["max_len"]:
        raise ShapeError(f"sequence length {t} exceeds max_len {p['max_len']}")
    return Inferred(x, p["max_len"] * d, ModuleCall("PositionalEmbedding", (p["max_len"], d)))


def _attention(p, xs):
    x = _rank(_float(xs[0], "SelfAttention"), (3,), "SelfAttention", "[batch, seq, dim]")
    d = _concrete(x.shape[2], "SelfAttention model dim")
    h = p["n_heads"]
    kv = p["n_kv_heads"] or h
    if h % kv:
        raise ShapeError(f"n_heads={h} must be a multiple of n_kv_heads={kv}")
    hd = p["head_dim"]
    if hd is None:
        if d % h:
            raise ShapeError(f"model dim {d} is not divisible by n_heads={h}; change one or set head_dim")
        hd = d // h
    if p["rope"] and hd % 2:
        raise ShapeError(f"RoPE needs an even head_dim, got {hd}")
    n = d * h * hd + 2 * d * kv * hd + h * hd * d
    if p["qkv_bias"]:
        n += h * hd + 2 * kv * hd
    if p["out_bias"]:
        n += d
    kw: dict[str, Any] = {}
    if kv != h:
        kw["n_kv_heads"] = kv
    if hd != d // h:
        kw["head_dim"] = hd
    if not p["causal"]:
        kw["causal"] = False
    for flag in ("qkv_bias", "out_bias", "rope"):
        if p[flag]:
            kw[flag] = True
    if p["rope"] and p["rope_theta"] != 10000.0:
        kw["rope_theta"] = p["rope_theta"]
    if p["dropout"]:
        kw["dropout"] = p["dropout"]
    return Inferred(x, n, ModuleCall("SelfAttention", (d, h), kw))


# Attention, one step at a time: these are what SelfAttention does inside.

def _split_heads(p, xs):
    x = _rank(_float(xs[0], "SplitHeads"), (3,), "SplitHeads", "[batch, seq, heads × head_dim]")
    d = _concrete(x.shape[2], "SplitHeads features (last dimension)")
    h = p["n_heads"]
    if d % h:
        raise ShapeError(f"{d} features do not split evenly into n_heads={h}")
    return Inferred(TensorSpec((x.shape[0], h, x.shape[1], d // h)), 0, ModuleCall("SplitHeads", (h,)))


def _merge_heads(p, xs):
    x = _rank(_float(xs[0], "MergeHeads"), (4,), "MergeHeads", "[batch, heads, seq, head_dim]")
    h = _concrete(x.shape[1], "MergeHeads heads (dimension 1)")
    d = _concrete(x.shape[3], "MergeHeads head_dim (last dimension)")
    return Inferred(TensorSpec((x.shape[0], x.shape[2], h * d)), 0, ModuleCall("MergeHeads"))


def _rope(p, xs):
    x = _rank(_float(xs[0], "RoPE"), (4,), "RoPE", "[batch, heads, seq, head_dim] (put SplitHeads first)")
    d = _concrete(x.shape[3], "RoPE head_dim")
    if d % 2:
        raise ShapeError(f"RoPE rotates pairs of features, so head_dim must be even, got {d}")
    return Inferred(x, 0, ModuleCall("RoPE", (), {} if p["theta"] == 10000.0 else {"theta": p["theta"]}))


def _repeat_kv(p, xs):
    x = _rank(_float(xs[0], "RepeatKV"), (4,), "RepeatKV", "[batch, kv_heads, seq, head_dim]")
    h = _concrete(x.shape[1], "RepeatKV heads (dimension 1)")
    r = p["repeats"]
    return Inferred(TensorSpec((x.shape[0], h * r, x.shape[2], x.shape[3])), 0, ModuleCall("RepeatKV", (r,)))


def _matmul(p, xs):
    a, b = (_float(x, "MatMul") for x in xs)
    if a.rank < 2 or a.rank != b.rank:
        raise ShapeError(f"MatMul needs two inputs of the same rank (at least 2), got {a} and {b}")
    if a.shape[:-2] != b.shape[:-2]:
        raise ShapeError(f"MatMul inputs differ in their leading dimensions: {a} and {b}")
    if p["transpose_b"]:
        k_b, n, rule = b.shape[-1], b.shape[-2], "a's last dimension must equal b's last (b is transposed)"
    else:
        k_b, n, rule = b.shape[-2], b.shape[-1], "a's last dimension must equal b's second-to-last"
    if a.shape[-1] != k_b:
        raise ShapeError(f"cannot multiply {a} by {b}{'ᵀ' if p['transpose_b'] else ''}: {rule}")
    kw = {k: True for k in ("transpose_b", "scale") if p[k]}
    return Inferred(TensorSpec(a.shape[:-1] + (n,)), 0, ModuleCall("MatMul", (), kw))


def _causal_mask(p, xs):
    x = _float(xs[0], "CausalMask")
    if x.rank < 2:
        raise ShapeError(f"CausalMask expects scores [..., query, key], got {x}")
    return Inferred(x, 0, ModuleCall("CausalMask"))


def _concat(p, xs):
    for x in xs:
        _float(x, "Concat")
    rank = xs[0].rank
    if any(x.rank != rank for x in xs):
        raise ShapeError(f"Concat needs inputs of the same rank, got {', '.join(str(x) for x in xs)}")
    dim = p["dim"] if p["dim"] >= 0 else rank + p["dim"]
    if not 0 <= dim < rank:
        raise ShapeError(f"dim {p['dim']} is out of range for rank {rank}")
    total = 0
    for i in range(rank):
        if i == dim:
            continue
        if len({x.shape[i] for x in xs}) != 1:
            raise ShapeError(f"Concat inputs differ in dimension {i}: {', '.join(str(x) for x in xs)}")
    for x in xs:
        total += _concrete(x.shape[dim], "Concat dimension")
    shape = list(xs[0].shape)
    shape[dim] = total
    return Inferred(TensorSpec(tuple(shape)))


# ---------------------------------------------------------------------------
# the catalog

_P_EPS = Param("eps", "float", 1e-5, "small constant added for numerical stability")

OPS: dict[str, OpSpec] = {}


def _op(spec: OpSpec) -> None:
    OPS[spec.name] = spec


_op(OpSpec("Input", "io", "Model input. Use 'B' for batch and 'T' for sequence length.",
           [Param("shape", "shape", None, "e.g. ['B', 3, 32, 32] or ['B', 'T']; not needed inside a block"),
            Param("dtype", "choice", "float", "'long' for token ids", ("float", "long")),
            Param("index", "int", 0, "inside a block: which block input this is", min=0)],
           (0, 0), "input"))
_op(OpSpec("Output", "io", "Marks a model output (optional when the graph has one final layer).",
           [], (1, 1), "identity", lambda p, xs: Inferred(xs[0])))
_op(OpSpec("Linear", "linear", "Fully connected layer: y = xWᵀ + b over the last dimension.",
           [Param("out_features", "int", REQUIRED, "output size", min=1),
            Param("bias", "bool", True, "learn an additive bias"),
            Param("tie_weight", "name", None, "id of an Embedding whose weight this layer shares (weight tying)")],
           (1, 1), "module", _linear))
_op(OpSpec("Conv2d", "conv", "2-D convolution over [batch, channels, height, width].",
           [Param("out_channels", "int", REQUIRED, "number of filters", min=1),
            Param("kernel_size", "pair", REQUIRED, "filter size, e.g. 3 or [3, 5]"),
            Param("stride", "pair", 1, "step between filter positions"),
            Param("padding", "padding", 0, "zero padding on each side, or 'same'"),
            Param("groups", "int", 1, "split channels into groups (in_channels = depthwise)", min=1),
            Param("bias", "bool", True, "learn an additive bias (often off before BatchNorm)")],
           (1, 1), "module", _conv2d))
_op(OpSpec("MaxPool2d", "pool", "Keep the maximum in each window.",
           [Param("kernel_size", "pair", REQUIRED, "window size"),
            Param("stride", "pair", None, "defaults to kernel_size"),
            Param("padding", "pair", 0, "padding on each side")],
           (1, 1), "module", _pool("MaxPool2d")))
_op(OpSpec("AvgPool2d", "pool", "Average each window.",
           [Param("kernel_size", "pair", REQUIRED, "window size"),
            Param("stride", "pair", None, "defaults to kernel_size"),
            Param("padding", "pair", 0, "padding on each side")],
           (1, 1), "module", _pool("AvgPool2d")))
_op(OpSpec("AdaptiveAvgPool2d", "pool", "Average-pool to a fixed output size, whatever the input size.",
           [Param("output_size", "pair", 1, "output height and width")],
           (1, 1), "module", _adaptive_avg_pool))
_op(OpSpec("Flatten", "shape", "Merge all dimensions from start_dim on into one.",
           [Param("start_dim", "int", 1, "first dimension to flatten")],
           (1, 1), "module", _flatten))
_op(OpSpec("BatchNorm", "norm", "Normalize each channel over the batch (1-D or 2-D chosen from the input).",
           [_P_EPS, Param("momentum", "float", 0.1, "running-statistics update rate")],
           (1, 1), "module", _batchnorm,
           ("Batch Normalization (Ioffe & Szegedy, 2015)", "https://arxiv.org/abs/1502.03167")))
_op(OpSpec("LayerNorm", "norm", "Normalize each position over its features (last dimension).",
           [_P_EPS, Param("bias", "bool", True, "learn an additive bias")],
           (1, 1), "module", _layernorm,
           ("Layer Normalization (Ba et al., 2016)", "https://arxiv.org/abs/1607.06450")))
_op(OpSpec("RMSNorm", "norm", "LayerNorm without mean-centering or bias; used by Llama-style models.",
           [Param("eps", "float", 1e-6, "small constant added for numerical stability")],
           (1, 1), "module", _rmsnorm,
           ("Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)", "https://arxiv.org/abs/1910.07467")))
_op(OpSpec("Dropout", "regularization", "Randomly zero values during training.",
           [Param("p", "float", 0.1, "probability of zeroing each value")],
           (1, 1), "module", _dropout,
           ("Dropout (Srivastava et al., 2014)", "https://jmlr.org/papers/v15/srivastava14a.html")))
_op(OpSpec("ReLU", "activation", "max(0, x).", [], (1, 1), "module", _activation("ReLU")))
_op(OpSpec("LeakyReLU", "activation", "x if x > 0 else slope·x.",
           [Param("negative_slope", "float", 0.01, "slope for negative inputs")],
           (1, 1), "module", _activation("LeakyReLU", lambda p: ((p["negative_slope"],), {}))))
_op(OpSpec("GELU", "activation", "Smooth ReLU used by transformers.",
           [Param("approximate", "choice", "none", "'tanh' is the GPT-2 approximation", ("none", "tanh"))],
           (1, 1), "module",
           _activation("GELU", lambda p: ((), {} if p["approximate"] == "none" else {"approximate": "tanh"})),
           ("Gaussian Error Linear Units (Hendrycks & Gimpel, 2016)", "https://arxiv.org/abs/1606.08415")))
_op(OpSpec("SiLU", "activation", "x·sigmoid(x), also called Swish.", [], (1, 1), "module", _activation("SiLU"),
           ("Searching for Activation Functions (Ramachandran et al., 2017)", "https://arxiv.org/abs/1710.05941")))
_op(OpSpec("Tanh", "activation", "Hyperbolic tangent.", [], (1, 1), "module", _activation("Tanh")))
_op(OpSpec("Sigmoid", "activation", "Squash to (0, 1).", [], (1, 1), "module", _activation("Sigmoid")))
_op(OpSpec("Softmax", "activation", "Turn scores into probabilities along a dimension.",
           [Param("dim", "int", -1, "dimension that sums to 1")],
           (1, 1), "module", _activation("Softmax", lambda p: ((), {"dim": p["dim"]}))))
_op(OpSpec("Embedding", "embedding", "Look up a learned vector for each token id.",
           [Param("num_embeddings", "int", REQUIRED, "vocabulary size", min=1),
            Param("embedding_dim", "int", REQUIRED, "vector size", min=1)],
           (1, 1), "module", _embedding))
_op(OpSpec("PositionalEmbedding", "embedding", "Add a learned vector for each position (GPT-2 style).",
           [Param("max_len", "int", REQUIRED, "longest supported sequence", min=1)],
           (1, 1), "module", _positional))
_op(OpSpec("SelfAttention", "attention",
           "Multi-head self-attention over [batch, seq, dim], with optional causal mask, "
           "grouped-query attention and rotary positions.",
           [Param("n_heads", "int", REQUIRED, "number of attention heads", min=1),
            Param("n_kv_heads", "int", None, "fewer key/value heads = grouped-query attention", min=1),
            Param("head_dim", "int", None, "defaults to dim / n_heads", min=1),
            Param("causal", "bool", True, "each position only sees earlier ones (decoders)"),
            Param("qkv_bias", "bool", False, "bias on the query/key/value projections"),
            Param("out_bias", "bool", False, "bias on the output projection"),
            Param("rope", "bool", False, "rotary position embeddings (Llama style)"),
            Param("rope_theta", "float", 10000.0, "RoPE base frequency"),
            Param("dropout", "float", 0.0, "attention dropout during training")],
           (1, 1), "module", _attention,
           ("Attention Is All You Need (Vaswani et al., 2017)", "https://arxiv.org/abs/1706.03762")))
_op(OpSpec("SplitHeads", "shape", "Split features into attention heads: [B, T, heads·d] -> [B, heads, T, d].",
           [Param("n_heads", "int", REQUIRED, "number of heads", min=1)],
           (1, 1), "module", _split_heads))
_op(OpSpec("MergeHeads", "shape", "Join attention heads back together: [B, heads, T, d] -> [B, T, heads·d].",
           [], (1, 1), "module", _merge_heads))
_op(OpSpec("RoPE", "attention",
           "Rotary positions: rotate each pair of query/key features by an angle that grows with the "
           "token's position, so attention scores depend on relative distance.",
           [Param("theta", "float", 10000.0, "base frequency; larger = slower rotation, longer context")],
           (1, 1), "module", _rope,
           ("RoFormer: Enhanced Transformer with Rotary Position Embedding (Su et al., 2021)",
            "https://arxiv.org/abs/2104.09864")))
_op(OpSpec("RepeatKV", "attention",
           "Share each key/value head with several query heads (grouped-query attention).",
           [Param("repeats", "int", REQUIRED, "query heads per key/value head", min=1)],
           (1, 1), "module", _repeat_kv,
           ("GQA: Training Generalized Multi-Query Transformer Models (Ainslie et al., 2023)",
            "https://arxiv.org/abs/2305.13245")))
_op(OpSpec("MatMul", "attention",
           "Matrix product of input 0 and input 1 over the last two dimensions. Attention uses it twice: "
           "scores = q·kᵀ/√d, then weights·v.",
           [Param("transpose_b", "bool", False, "multiply by input 1 transposed (q·kᵀ)"),
            Param("scale", "bool", False, "divide by √d, d = the size summed over (keeps softmax from saturating)")],
           (2, 2), "module", _matmul,
           ("Attention Is All You Need (Vaswani et al., 2017)", "https://arxiv.org/abs/1706.03762")))
_op(OpSpec("CausalMask", "attention",
           "Hide the future: scores for later tokens become -inf, so after softmax each token only "
           "attends to itself and earlier tokens.",
           [], (1, 1), "module", _causal_mask))
_op(OpSpec("Add", "merge", "Element-wise sum, e.g. a residual connection.", [], (2, None), "add",
           lambda p, xs: Inferred(_same(xs, "Add"))))
_op(OpSpec("Multiply", "merge", "Element-wise product, e.g. a gate.", [], (2, None), "mul",
           lambda p, xs: Inferred(_same(xs, "Multiply"))))
_op(OpSpec("Concat", "merge", "Join inputs along a dimension.",
           [Param("dim", "int", 1, "dimension to join along")], (2, None), "cat", _concat))
_op(OpSpec("Block", "structure",
           "Call a reusable block (sub-graph), optionally repeated in sequence. When repeated, the first input "
           "is carried from pass to pass and any others are fed in again on every pass.",
           [Param("block", "name", REQUIRED, "name of the block definition"),
            Param("repeat", "int", 1, "how many times to run it in sequence", min=1),
            Param("shared", "bool", False, "loop one set of weights (the pass count can change when generating) "
                                          "instead of stacking copies that each have their own")],
           (1, None), "block"))
_op(OpSpec("Experts", "structure",
           "Mixture of experts: copies of a block, each with its own weights. A router scores the experts for "
           "every token; each token runs only its top_k experts, and their outputs are summed, weighted by the "
           "router's probabilities. Inputs: the tokens [..., d] and the router's scores [..., num_experts].",
           [Param("block", "name", REQUIRED, "the block each expert is a copy of"),
            Param("num_experts", "int", 8, "number of experts, each with its own weights", min=2),
            Param("top_k", "int", 2, "experts each token is sent to", min=1),
            Param("normalize", "bool", True, "rescale the chosen experts' probabilities to sum to 1 (Mixtral); "
                                             "off keeps the router's own probabilities (Switch, DeepSeek)"),
            Param("balance", "float", 0.01, "weight of the load-balancing loss added while training (0 = off); "
                                            "without it the router tends to send most tokens to a few experts",
                  min=0)],
           (2, 2), "experts"))

CATEGORY_ORDER = ["io", "linear", "conv", "pool", "norm", "activation", "regularization",
                  "embedding", "attention", "merge", "shape", "structure"]


def get_op(name: str) -> OpSpec:
    try:
        return OPS[name]
    except KeyError:
        import difflib
        lower = {n.lower(): n for n in OPS}
        close = difflib.get_close_matches(name.lower(), list(lower), n=1, cutoff=0.6)
        hint = f" Did you mean {lower[close[0]]!r}?" if close else ""
        raise ParamError(f"unknown layer type {name!r}.{hint} See list_layers for the catalog.") from None


def format_number(n: int) -> str:
    return f"{n:,}"


def human_count(n: int) -> str:
    for unit, size in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= size:
            return f"{n / size:.{1 if n < 10 * size else 0}f}{unit}".replace(".0" + unit, unit)
    return str(n)


__all__ = [
    "OPS", "OpSpec", "Param", "ParamError", "ShapeError", "TensorSpec", "Inferred", "ModuleCall",
    "validate_params", "get_op", "format_number", "human_count",
]
