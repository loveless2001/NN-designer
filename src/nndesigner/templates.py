"""Built-in model templates: parameterized builders for classic architectures.

Every template records its options in ``graph.meta["template"]`` so a graph can
be rebuilt at another size (``resize``): import Llama, shrink it to 4 layers,
train it on a laptop.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable

from .graph import Graph, GraphError, Node


class TemplateError(ValueError):
    pass


class _B:
    """Tiny builder: ``b(id, op, *inputs, **params)`` adds a node and its edges."""

    def __init__(self, graph: Graph):
        self.g = graph

    def __call__(self, nid: str, op: str, *inputs: str, **params: Any) -> str:
        self.g.add_node(Node(nid, op, {k: v for k, v in params.items() if v is not None}))
        for port, src in enumerate(inputs):
            self.g.connect(src, nid, port)
        return nid


def _block(root: Graph, name: str) -> tuple[Graph, _B]:
    g = Graph(name)
    g.add_node(Node("x", "Input", {"index": 0}))
    root.blocks[name] = g
    return g, _B(g)


def _paper(title: str, url: str) -> dict:
    return {"title": title, "url": url}


@dataclass
class Template:
    id: str
    name: str
    task: str
    description: str
    defaults: dict
    option_docs: dict[str, str]
    build: Callable[[dict], Graph]
    papers: list[dict] = field(default_factory=list)
    presets: dict[str, dict] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# builders

def _mlp(o: dict) -> Graph:
    g = Graph("mlp")
    b = _B(g)
    b("x", "Input", shape=["B", *o["input_shape"]])
    h = b("flatten", "Flatten", "x") if len(o["input_shape"]) > 1 else "x"
    for i, width in enumerate(o["hidden"], 1):
        h = b(f"fc{i}", "Linear", h, out_features=width)
        h = b(f"act{i}", o["activation"], h)
        if o["dropout"]:
            h = b(f"drop{i}", "Dropout", h, p=o["dropout"])
    b("head", "Linear", h, out_features=o["num_classes"])
    return g


def _lenet5(o: dict) -> Graph:
    g = Graph("lenet5")
    b = _B(g)
    act, pool = o["activation"], o["pooling"]
    b("x", "Input", shape=["B", 1, 28, 28])
    b("c1", "Conv2d", "x", out_channels=6, kernel_size=5, padding=2)
    b("a1", act, "c1")
    b("s2", pool, "a1", kernel_size=2)
    b("c3", "Conv2d", "s2", out_channels=16, kernel_size=5)
    b("a3", act, "c3")
    b("s4", pool, "a3", kernel_size=2)
    b("flatten", "Flatten", "s4")
    b("f5", "Linear", "flatten", out_features=120)
    b("a5", act, "f5")
    b("f6", "Linear", "a5", out_features=84)
    b("a6", act, "f6")
    b("output", "Linear", "a6", out_features=o["num_classes"])
    return g


def _cnn(o: dict) -> Graph:
    g = Graph("cnn")
    b = _B(g)
    h = b("x", "Input", shape=["B", *o["input_shape"]])
    for s, c in enumerate(o["channels"], 1):
        for k in range(1, o["convs_per_stage"] + 1):
            h = b(f"conv{s}_{k}", "Conv2d", h, out_channels=c, kernel_size=3, padding=1,
                  bias=False if o["batchnorm"] else None)
            if o["batchnorm"]:
                h = b(f"bn{s}_{k}", "BatchNorm", h)
            h = b(f"relu{s}_{k}", "ReLU", h)
        h = b(f"pool{s}", "MaxPool2d", h, kernel_size=2)
    h = b("flatten", "Flatten", h)
    h = b("fc", "Linear", h, out_features=o["hidden"])
    h = b("relu_fc", "ReLU", h)
    if o["dropout"]:
        h = b("drop", "Dropout", h, p=o["dropout"])
    b("head", "Linear", h, out_features=o["num_classes"])
    return g


def _resnet(o: dict) -> Graph:
    g = Graph("resnet")
    b = _B(g)
    size, chans, blocks = o["image_size"], o["channels"], o["blocks"]
    if len(chans) != len(blocks):
        raise TemplateError("channels and blocks need one entry per stage")
    b("x", "Input", shape=["B", o["in_channels"], size, size])
    c0 = chans[0]
    if o["stem"] == "imagenet":
        b("conv1", "Conv2d", "x", out_channels=c0, kernel_size=7, stride=2, padding=3, bias=False)
        b("bn1", "BatchNorm", "conv1")
        b("relu", "ReLU", "bn1")
        h = b("maxpool", "MaxPool2d", "relu", kernel_size=3, stride=2, padding=1)
    else:
        b("conv1", "Conv2d", "x", out_channels=c0, kernel_size=3, padding=1, bias=False)
        b("bn1", "BatchNorm", "conv1")
        h = b("relu", "ReLU", "bn1")

    def basic(c: int) -> str:
        name = f"Basic{c}"
        if name not in g.blocks:
            _, k = _block(g, name)
            k("conv1", "Conv2d", "x", out_channels=c, kernel_size=3, padding=1, bias=False)
            k("bn1", "BatchNorm", "conv1")
            k("relu1", "ReLU", "bn1")
            k("conv2", "Conv2d", "relu1", out_channels=c, kernel_size=3, padding=1, bias=False)
            k("bn2", "BatchNorm", "conv2")
            k("add", "Add", "bn2", "x")
            k("relu2", "ReLU", "add")
        return name

    def down(c: int, stride: int) -> str:
        name = f"Down{c}"
        if name not in g.blocks:
            _, k = _block(g, name)
            k("conv1", "Conv2d", "x", out_channels=c, kernel_size=3, stride=stride, padding=1, bias=False)
            k("bn1", "BatchNorm", "conv1")
            k("relu1", "ReLU", "bn1")
            k("conv2", "Conv2d", "relu1", out_channels=c, kernel_size=3, padding=1, bias=False)
            k("bn2", "BatchNorm", "conv2")
            k("shortcut", "Conv2d", "x", out_channels=c, kernel_size=1, stride=stride, bias=False)
            k("shortcut_bn", "BatchNorm", "shortcut")
            k("add", "Add", "bn2", "shortcut_bn")
            k("relu2", "ReLU", "add")
        return name

    in_c = c0
    for s, (c, n) in enumerate(zip(chans, blocks), 1):
        stride = 1 if s == 1 else 2
        first = 0
        if stride != 1 or in_c != c:
            h = b(f"layer{s}_down", "Block", h, block=down(c, stride))
            first = 1
        if n - first > 0:
            h = b(f"layer{s}", "Block", h, block=basic(c), repeat=n - first if n - first > 1 else None)
        in_c = c
    b("avgpool", "AdaptiveAvgPool2d", h)
    b("flatten", "Flatten", "avgpool")
    b("fc", "Linear", "flatten", out_features=o["num_classes"])
    return g


def _heads(o: dict) -> tuple[int, int, int]:
    """(n_heads, n_kv_heads, head_dim), checked so the explicit layers line up."""
    h, d = o["n_heads"], o["d_model"]
    kv = o.get("n_kv_heads") or h
    if h % kv:
        raise TemplateError(f"n_heads={h} must be a multiple of n_kv_heads={kv}")
    hd = o.get("head_dim") or None
    if hd is None:
        if d % h:
            raise TemplateError(f"d_model={d} is not divisible by n_heads={h}; change one or set head_dim")
        hd = d // h
    return h, kv, hd


def _attention(root: Graph, b: "_B", nid: str, src: str, o: dict, *, rope_theta: float | None,
               qkv_bias: bool, out_bias: bool, dropout: float) -> str:
    """Self-attention as one SelfAttention layer (attention='fused'), or as a block
    whose every step is a layer you can inspect (attention='explicit')."""
    h, kv, hd = _heads(o)
    if o.get("attention", "explicit") == "fused":
        return b(nid, "SelfAttention", src, n_heads=h, n_kv_heads=kv if kv != h else None,
                 head_dim=o.get("head_dim"), rope=rope_theta is not None or None,
                 rope_theta=rope_theta if rope_theta not in (None, 10000.0) else None,
                 qkv_bias=qkv_bias or None, out_bias=out_bias or None, dropout=dropout or None)
    if o.get("attention") not in (None, "explicit"):
        raise TemplateError(f"attention must be 'explicit' or 'fused', got {o['attention']!r}")
    if "Attention" not in root.blocks:
        _, a = _block(root, "Attention")
        # Same layer names as SelfAttention, so the weights are interchangeable.
        a("q_proj", "Linear", "x", out_features=h * hd, bias=qkv_bias)
        a("k_proj", "Linear", "x", out_features=kv * hd, bias=qkv_bias)
        a("v_proj", "Linear", "x", out_features=kv * hd, bias=qkv_bias)
        q = a("q", "SplitHeads", "q_proj", n_heads=h)
        k = a("k", "SplitHeads", "k_proj", n_heads=kv)
        v = a("v", "SplitHeads", "v_proj", n_heads=kv)
        if rope_theta is not None:
            theta = rope_theta if rope_theta != 10000.0 else None
            q = a("q_rot", "RoPE", q, theta=theta)
            k = a("k_rot", "RoPE", k, theta=theta)
        if kv != h:
            k = a("k_all", "RepeatKV", k, repeats=h // kv)
            v = a("v_all", "RepeatKV", v, repeats=h // kv)
        a("scores", "MatMul", q, k, transpose_b=True, scale=True)
        a("masked", "CausalMask", "scores")
        w = a("attn_weights", "Softmax", "masked", dim=-1)
        if dropout:
            w = a("attn_drop", "Dropout", w, p=dropout)
        a("mixed", "MatMul", w, v)
        a("merged", "MergeHeads", "mixed")
        a("o_proj", "Linear", "merged", out_features=o["d_model"], bias=out_bias)
    return b(nid, "Block", src, block="Attention")


def _gpt(o: dict) -> Graph:
    g = Graph("gpt")
    b = _B(g)
    d, v = o["d_model"], o["vocab_size"]
    b("tokens", "Input", shape=["B", "T"], dtype="long")
    b("wte", "Embedding", "tokens", num_embeddings=v, embedding_dim=d)
    h = b("wpe", "PositionalEmbedding", "wte", max_len=o["context"])
    if o["dropout"]:
        h = b("drop", "Dropout", h, p=o["dropout"])

    _, m = _block(g, "MLP")
    m("c_fc", "Linear", "x", out_features=o["d_ff"] or 4 * d, bias=o["bias"])
    m("act", "GELU", "c_fc", approximate="tanh")
    m("c_proj", "Linear", "act", out_features=d, bias=o["bias"])

    _, k = _block(g, "TransformerBlock")
    k("ln_1", "LayerNorm", "x", eps=o["ln_eps"], bias=o["bias"])
    _attention(g, k, "attn", "ln_1", o, rope_theta=None, qkv_bias=o["bias"], out_bias=o["bias"],
               dropout=o["dropout"])
    k("res1", "Add", "x", "attn")
    k("ln_2", "LayerNorm", "res1", eps=o["ln_eps"], bias=o["bias"])
    k("mlp", "Block", "ln_2", block="MLP")
    k("res2", "Add", "res1", "mlp")

    b("h", "Block", h, block="TransformerBlock", repeat=o["n_layers"])
    b("ln_f", "LayerNorm", "h", eps=o["ln_eps"], bias=o["bias"])
    b("lm_head", "Linear", "ln_f", out_features=v, bias=False,
      tie_weight="wte" if o["tie_embeddings"] else None)
    return g


def _swiglu(g: Graph, name: str, o: dict) -> None:
    """A gated MLP block (SwiGLU with SiLU): down(act(gate(x)) * up(x))."""
    _, m = _block(g, name)
    m("gate_proj", "Linear", "x", out_features=o["d_ff"], bias=o["mlp_bias"])
    m("up_proj", "Linear", "x", out_features=o["d_ff"], bias=o["mlp_bias"])
    m("act", o["activation"], "gate_proj")
    m("gate", "Multiply", "act", "up_proj")
    m("down_proj", "Linear", "gate", out_features=o["d_model"], bias=o["mlp_bias"])


def _llama_blocks(g: Graph, o: dict, mlp: str | None = None) -> None:
    """The DecoderLayer block of a Llama-style model. Its MLP calls the block
    named ``mlp``; by default a SwiGLU block named MLP, built here."""
    if mlp is None:
        mlp = "MLP"
        _swiglu(g, mlp, o)

    _, k = _block(g, "DecoderLayer")
    k("input_layernorm", "RMSNorm", "x", eps=o["rms_eps"])
    _attention(g, k, "self_attn", "input_layernorm", o, rope_theta=o["rope_theta"], qkv_bias=o["qkv_bias"],
               out_bias=o["out_bias"], dropout=0.0)
    k("res1", "Add", "x", "self_attn")
    k("post_attention_layernorm", "RMSNorm", "res1", eps=o["rms_eps"])
    k("mlp", "Block", "post_attention_layernorm", block=mlp)
    k("res2", "Add", "res1", "mlp")


def _llama(o: dict) -> Graph:
    g = Graph("llama")
    b = _B(g)
    d, v = o["d_model"], o["vocab_size"]
    b("tokens", "Input", shape=["B", "T"], dtype="long")
    b("embed_tokens", "Embedding", "tokens", num_embeddings=v, embedding_dim=d)
    _llama_blocks(g, o)
    b("layers", "Block", "embed_tokens", block="DecoderLayer", repeat=o["n_layers"])
    b("norm", "RMSNorm", "layers", eps=o["rms_eps"])
    b("lm_head", "Linear", "norm", out_features=v, bias=False,
      tie_weight="embed_tokens" if o["tie_embeddings"] else None)
    return g


def _moe(o: dict) -> Graph:
    """Llama layers whose MLP is a mixture of experts (Mixtral): a router
    scores the experts for each token, the top_k run, and an optional shared
    expert runs for every token (DeepSeekMoE, Qwen2-MoE)."""
    g = Graph("moe")
    b = _B(g)
    d, v = o["d_model"], o["vocab_size"]
    b("tokens", "Input", shape=["B", "T"], dtype="long")
    b("embed_tokens", "Embedding", "tokens", num_embeddings=v, embedding_dim=d)
    _swiglu(g, "Expert", o)
    _, m = _block(g, "SparseMoE")
    m("gate", "Linear", "x", out_features=o["n_experts"], bias=False)  # the router
    m("experts", "Experts", "x", "gate", block="Expert", num_experts=o["n_experts"], top_k=o["top_k"],
      normalize=o["normalize"], balance=o["balance"])
    if o["shared_expert"]:
        m("shared_expert", "Block", "x", block="Expert")
        m("combine", "Add", "experts", "shared_expert")
    _llama_blocks(g, o, mlp="SparseMoE")
    b("layers", "Block", "embed_tokens", block="DecoderLayer", repeat=o["n_layers"])
    b("norm", "RMSNorm", "layers", eps=o["rms_eps"])
    b("lm_head", "Linear", "norm", out_features=v, bias=False,
      tie_weight="embed_tokens" if o["tie_embeddings"] else None)
    return g


def _looped(o: dict) -> Graph:
    """Recurrent depth: a prelude, one core block looped with shared weights
    (the prelude's output fed in again on every pass), and a coda."""
    g = Graph("looped")
    b = _B(g)
    d, v = o["d_model"], o["vocab_size"]
    b("tokens", "Input", shape=["B", "T"], dtype="long")
    b("embed_tokens", "Embedding", "tokens", num_embeddings=v, embedding_dim=d)
    _llama_blocks(g, o)
    seen = "embed_tokens"
    if o["n_prelude"]:
        seen = b("prelude", "Block", seen, block="DecoderLayer", repeat=o["n_prelude"])

    core, c = _block(g, "LoopCore")  # x: the state, carried from pass to pass
    injection = o["injection"]
    if injection == "none":
        state = "x"
    elif injection in ("add", "concat"):
        core.add_node(Node("inject", "Input", {"index": 1}))
        if injection == "add":
            state = c("mix", "Add", "x", "inject")
        else:
            c("mix", "Concat", "x", "inject", dim=-1)
            state = c("adapter", "Linear", "mix", out_features=d, bias=False)
    else:
        raise TemplateError(f"injection must be add, concat or none, got {injection!r}")
    c("layers", "Block", state, block="DecoderLayer", repeat=o["core_layers"])
    # The state starts as the token embeddings and the prelude's view is injected on every pass;
    # without injection the loop simply continues from the prelude
    inputs = (seen,) if injection == "none" else ("embed_tokens", seen)
    out = b("core", "Block", *inputs, block="LoopCore", repeat=o["passes"], shared=True)
    if o["n_coda"]:
        out = b("coda", "Block", out, block="DecoderLayer", repeat=o["n_coda"])
    b("norm", "RMSNorm", out, eps=o["rms_eps"])
    b("lm_head", "Linear", "norm", out_features=v, bias=False,
      tie_weight="embed_tokens" if o["tie_embeddings"] else None)
    return g


# ---------------------------------------------------------------------------
# catalog

_ATTENTION_DOC = ("'explicit' builds attention from basic layers you can open and inspect "
                  "(q/k/v, heads, RoPE, scores, mask, softmax); 'fused' uses one SelfAttention layer")
_ATTENTION = _paper("Attention Is All You Need (Vaswani et al., 2017)", "https://arxiv.org/abs/1706.03762")

TEMPLATES: dict[str, Template] = {t.id: t for t in [
    Template(
        "mlp", "Multilayer perceptron", "image classification (MNIST)",
        "Stack of fully connected layers: the simplest network to train and inspect.",
        {"input_shape": [1, 28, 28], "hidden": [128, 64], "num_classes": 10, "activation": "ReLU", "dropout": 0.0},
        {"input_shape": "input size without the batch dimension", "hidden": "width of each hidden layer",
         "num_classes": "number of output classes", "activation": "ReLU, GELU, SiLU, Tanh or Sigmoid",
         "dropout": "dropout after each hidden layer (0 = off)"},
        _mlp,
        [_paper("Learning representations by back-propagating errors (Rumelhart, Hinton & Williams, 1986)",
                "https://doi.org/10.1038/323533a0")],
    ),
    Template(
        "lenet5", "LeNet-5", "digit classification (MNIST)",
        "The classic 1998 convolutional network: two conv/pool stages and three fully connected layers.",
        {"num_classes": 10, "activation": "Tanh", "pooling": "AvgPool2d"},
        {"num_classes": "number of output classes", "activation": "Tanh (original) or ReLU",
         "pooling": "AvgPool2d (original) or MaxPool2d"},
        _lenet5,
        [_paper("Gradient-based learning applied to document recognition (LeCun et al., 1998)",
                "https://doi.org/10.1109/5.726791")],
    ),
    Template(
        "cnn", "VGG-style CNN", "image classification (CIFAR-10)",
        "Stages of 3x3 convolutions with BatchNorm and max-pooling, then a small classifier.",
        {"input_shape": [3, 32, 32], "channels": [32, 64, 128], "convs_per_stage": 2, "batchnorm": True,
         "hidden": 256, "dropout": 0.5, "num_classes": 10},
        {"input_shape": "image size without the batch dimension", "channels": "filters per stage",
         "convs_per_stage": "3x3 convolutions before each pooling", "batchnorm": "BatchNorm after each conv",
         "hidden": "classifier hidden width", "dropout": "classifier dropout", "num_classes": "output classes"},
        _cnn,
        [_paper("Very Deep Convolutional Networks for Large-Scale Image Recognition (Simonyan & Zisserman, 2014)",
                "https://arxiv.org/abs/1409.1556")],
    ),
    Template(
        "resnet", "ResNet", "image classification",
        "Residual network: blocks add their input back to their output, which lets very deep nets train.",
        {"blocks": [2, 2, 2, 2], "channels": [64, 128, 256, 512], "num_classes": 1000, "image_size": 224,
         "in_channels": 3, "stem": "imagenet"},
        {"blocks": "residual blocks per stage", "channels": "channels per stage", "num_classes": "output classes",
         "image_size": "input height and width", "in_channels": "input channels",
         "stem": "'imagenet' (7x7 conv + max-pool) or 'cifar' (3x3 conv, for small images)"},
        _resnet,
        [_paper("Deep Residual Learning for Image Recognition (He et al., 2015)", "https://arxiv.org/abs/1512.03385")],
        {"resnet18": {},
         "resnet34": {"blocks": [3, 4, 6, 3]},
         "cifar-mini": {"blocks": [1, 1, 1], "channels": [16, 32, 64], "num_classes": 10, "image_size": 32,
                        "stem": "cifar"}},
    ),
    Template(
        "gpt", "GPT (decoder-only transformer)", "language modeling",
        "GPT-2 style: learned positions, pre-LayerNorm blocks of causal self-attention and a GELU MLP.",
        {"vocab_size": 65, "context": 128, "d_model": 128, "n_layers": 4, "n_heads": 4, "d_ff": None,
         "dropout": 0.0, "bias": True, "ln_eps": 1e-5, "tie_embeddings": True, "attention": "explicit"},
        {"vocab_size": "number of tokens (65 = characters of Tiny Shakespeare)", "context": "longest sequence",
         "d_model": "width of the residual stream", "n_layers": "number of transformer blocks",
         "n_heads": "attention heads", "d_ff": "MLP hidden width (default 4 x d_model)",
         "dropout": "dropout rate", "bias": "biases in linear layers and LayerNorm",
         "ln_eps": "LayerNorm epsilon", "tie_embeddings": "share the token embedding with the output layer",
         "attention": _ATTENTION_DOC},
        _gpt,
        [_ATTENTION,
         _paper("Language Models are Unsupervised Multitask Learners (Radford et al., 2019)",
                "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf")],
        {"tiny-char": {},
         "gpt2": {"vocab_size": 50257, "context": 1024, "d_model": 768, "n_layers": 12, "n_heads": 12},
         "gpt2-medium": {"vocab_size": 50257, "context": 1024, "d_model": 1024, "n_layers": 24, "n_heads": 16}},
    ),
    Template(
        "llama", "Llama-style transformer", "language modeling",
        "Modern decoder: RMSNorm, rotary positions, grouped-query attention and a SwiGLU MLP. "
        "Also covers Mistral and Qwen2 checkpoints.",
        {"vocab_size": 256, "context": 256, "d_model": 128, "n_layers": 4, "n_heads": 4, "n_kv_heads": 2,
         "head_dim": None, "d_ff": 384, "activation": "SiLU", "rms_eps": 1e-5, "rope_theta": 10000.0,
         "tie_embeddings": True, "qkv_bias": False, "out_bias": False, "mlp_bias": False,
         "attention": "explicit"},
        {"vocab_size": "number of tokens", "context": "longest sequence (informational; RoPE has no table)",
         "d_model": "width of the residual stream", "n_layers": "number of decoder layers",
         "n_heads": "query heads", "n_kv_heads": "key/value heads (< n_heads = grouped-query attention)",
         "head_dim": "per-head width (default d_model / n_heads)", "d_ff": "MLP hidden width",
         "activation": "MLP gate activation (SiLU = SwiGLU)", "rms_eps": "RMSNorm epsilon",
         "rope_theta": "RoPE base frequency", "tie_embeddings": "share the token embedding with the output layer",
         "qkv_bias": "biases on q/k/v projections (Qwen2)", "out_bias": "bias on the attention output",
         "mlp_bias": "biases in the MLP", "attention": _ATTENTION_DOC},
        _llama,
        [_paper("LLaMA: Open and Efficient Foundation Language Models (Touvron et al., 2023)",
                "https://arxiv.org/abs/2302.13971"),
         _paper("RoFormer: Enhanced Transformer with Rotary Position Embedding (Su et al., 2021)",
                "https://arxiv.org/abs/2104.09864"),
         _paper("GLU Variants Improve Transformer (Shazeer, 2020)", "https://arxiv.org/abs/2002.05202"),
         _paper("GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints "
                "(Ainslie et al., 2023)", "https://arxiv.org/abs/2305.13245")],
        {"tiny": {},
         "llama-3.2-1b": {"vocab_size": 128256, "context": 131072, "d_model": 2048, "n_layers": 16, "n_heads": 32,
                          "n_kv_heads": 8, "d_ff": 8192, "rope_theta": 500000.0, "tie_embeddings": True}},
    ),
    Template(
        "moe", "Mixture-of-experts transformer", "language modeling",
        "Llama layers whose MLP is replaced by experts: a router scores the experts for every token and "
        "only the top_k run, so the model holds many more parameters than each token uses. Mixtral-style; "
        "a shared expert that every token runs can be added (DeepSeekMoE, Qwen2-MoE).",
        {"vocab_size": 256, "context": 256, "d_model": 128, "n_layers": 4, "n_heads": 4, "n_kv_heads": 2,
         "head_dim": None, "d_ff": 192, "n_experts": 8, "top_k": 2, "shared_expert": False, "normalize": True,
         "balance": 0.01, "activation": "SiLU", "rms_eps": 1e-5, "rope_theta": 10000.0, "tie_embeddings": True,
         "qkv_bias": False, "out_bias": False, "mlp_bias": False, "attention": "explicit"},
        {"vocab_size": "number of tokens", "context": "longest sequence (informational; RoPE has no table)",
         "d_model": "width of the residual stream", "n_layers": "number of decoder layers",
         "n_heads": "query heads", "n_kv_heads": "key/value heads (< n_heads = grouped-query attention)",
         "head_dim": "per-head width (default d_model / n_heads)", "d_ff": "hidden width of each expert",
         "n_experts": "experts per layer", "top_k": "experts each token runs",
         "shared_expert": "add an expert every token runs, next to the routed ones",
         "normalize": "rescale the chosen experts' weights to sum to 1 (Mixtral)",
         "balance": "weight of the load-balancing loss while training (0 = off)",
         "activation": "expert gate activation (SiLU = SwiGLU)", "rms_eps": "RMSNorm epsilon",
         "rope_theta": "RoPE base frequency", "tie_embeddings": "share the token embedding with the output layer",
         "qkv_bias": "biases on q/k/v projections", "out_bias": "bias on the attention output",
         "mlp_bias": "biases in the experts", "attention": _ATTENTION_DOC},
        _moe,
        [_paper("Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer "
                "(Shazeer et al., 2017)", "https://arxiv.org/abs/1701.06538"),
         _paper("Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity "
                "(Fedus, Zoph & Shazeer, 2021)", "https://arxiv.org/abs/2101.03961"),
         _paper("Mixtral of Experts (Jiang et al., 2024)", "https://arxiv.org/abs/2401.04088"),
         _paper("DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models "
                "(Dai et al., 2024)", "https://arxiv.org/abs/2401.06066")],
        {"tiny": {},
         "mixtral-8x7b": {"vocab_size": 32000, "context": 32768, "d_model": 4096, "n_layers": 32, "n_heads": 32,
                          "n_kv_heads": 8, "d_ff": 14336, "n_experts": 8, "top_k": 2, "rope_theta": 1000000.0,
                          "tie_embeddings": False, "balance": 0.02}},
    ),
    Template(
        "looped", "Looped transformer (recurrent depth)", "language modeling, test-time compute",
        "One block of layers run again and again with the same weights, so depth costs no extra parameters. "
        "A prelude reads the tokens, the core loops (seeing the prelude's output on every pass), a coda "
        "writes the prediction. Generate with more passes than it trained with to give it more compute.",
        {"vocab_size": 256, "context": 256, "d_model": 128, "n_heads": 4, "n_kv_heads": 2, "head_dim": None,
         "d_ff": 384, "n_prelude": 1, "core_layers": 1, "passes": 4, "n_coda": 1, "injection": "add",
         "activation": "SiLU", "rms_eps": 1e-5, "rope_theta": 10000.0, "tie_embeddings": True,
         "qkv_bias": False, "out_bias": False, "mlp_bias": False, "attention": "explicit"},
        {"vocab_size": "number of tokens", "context": "longest sequence (informational; RoPE has no table)",
         "d_model": "width of the residual stream", "n_heads": "query heads",
         "n_kv_heads": "key/value heads (< n_heads = grouped-query attention)",
         "head_dim": "per-head width (default d_model / n_heads)", "d_ff": "MLP hidden width",
         "n_prelude": "decoder layers before the loop (0 = none)",
         "core_layers": "decoder layers inside the looped core", "passes": "times the core runs while training",
         "n_coda": "decoder layers after the loop (0 = none)",
         "injection": "how each pass sees the prelude's output: add, concat (then a linear adapter) or none",
         "activation": "MLP gate activation (SiLU = SwiGLU)", "rms_eps": "RMSNorm epsilon",
         "rope_theta": "RoPE base frequency", "tie_embeddings": "share the token embedding with the output layer",
         "qkv_bias": "biases on q/k/v projections", "out_bias": "bias on the attention output",
         "mlp_bias": "biases in the MLP", "attention": _ATTENTION_DOC},
        _looped,
        [_paper("Universal Transformers (Dehghani et al., 2018)", "https://arxiv.org/abs/1807.03819"),
         _paper("Looped Transformers as Programmable Computers (Giannou et al., 2023)",
                "https://arxiv.org/abs/2301.13196"),
         _paper("Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach "
                "(Geiping et al., 2025)", "https://arxiv.org/abs/2502.05171")],
        {"tiny": {}},
    ),
]}

# Hub models known to import well; shown next to the templates.
FEATURED_HUB_MODELS = [
    {"repo": "openai-community/gpt2", "note": "GPT-2 small (124M), maps to the gpt template"},
    {"repo": "HuggingFaceTB/SmolLM2-135M", "note": "small Llama-architecture model, maps to the llama template"},
    {"repo": "Qwen/Qwen2.5-0.5B", "note": "Qwen2 architecture, maps to the llama template"},
    {"repo": "mistralai/Mixtral-8x7B-v0.1", "note": "mixture of experts (46.7B), maps to the moe template; "
                                                    "resize it before running"},
    {"repo": "meta-llama/Llama-3.2-1B", "note": "gated: accept the license on the Hub and set HF_TOKEN first"},
    {"repo": "google-bert/bert-base-uncased", "note": "encoder; imports as a read-only structure view for now"},
]


def build_template(template_id: str, options: dict | None = None, preset: str | None = None,
                   name: str | None = None) -> Graph:
    t = TEMPLATES.get(template_id)
    if t is None:
        raise TemplateError(f"unknown template {template_id!r}; available: {', '.join(TEMPLATES)}")
    opts = copy.deepcopy(t.defaults)
    if preset:
        if preset not in t.presets:
            raise TemplateError(f"{template_id} has no preset {preset!r}; presets: {', '.join(t.presets) or 'none'}")
        opts.update(copy.deepcopy(t.presets[preset]))
    unknown = set(options or {}) - set(t.defaults)
    if unknown:
        raise TemplateError(f"{template_id} has no option {sorted(unknown)[0]!r}; options: {', '.join(t.defaults)}")
    opts.update(copy.deepcopy(options or {}))
    try:
        g = t.build(opts)
    except (GraphError, KeyError, TypeError) as e:
        raise TemplateError(f"could not build {template_id} with these options: {e}") from None
    g.name = name or (preset if preset and preset not in ("tiny", "tiny-char") else template_id)
    g.meta = {
        "source": {"template": template_id, "preset": preset},
        "template": {"id": template_id, "options": opts},
        "papers": copy.deepcopy(t.papers),
    }
    return g
