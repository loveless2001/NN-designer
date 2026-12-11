import pytest

from nndesigner.graph import Graph, GraphError, Node
from nndesigner.ops import ParamError, get_op
from nndesigner.shapes import infer
from nndesigner.templates import TEMPLATES, build_template


def chain(*layers):
    """layers: (id, op, params) tuples, each fed by the previous one."""
    g = Graph("t")
    prev = None
    for nid, op, params in layers:
        g.add_node(Node(nid, op, params))
        if prev:
            g.connect(prev, nid)
        prev = nid
    return g


def test_conv_pool_flatten_linear_shapes_and_counts():
    g = chain(("x", "Input", {"shape": ["B", 3, 32, 32]}),
              ("conv", "Conv2d", {"out_channels": 8, "kernel_size": 5, "stride": 2, "padding": 2}),
              ("pool", "MaxPool2d", {"kernel_size": 2}),
              ("flat", "Flatten", {}),
              ("fc", "Linear", {"out_features": 10}))
    inf = infer(g)
    assert inf.ok
    assert inf.nodes["conv"].out.shape == ("B", 8, 16, 16)
    assert inf.nodes["conv"].n_params == 8 * 3 * 5 * 5 + 8
    assert inf.nodes["pool"].out.shape == ("B", 8, 8, 8)
    assert inf.nodes["fc"].out.shape == ("B", 10)
    assert inf.total_params == 608 + 512 * 10 + 10


def test_wrong_rank_is_reported_on_the_layer_and_downstream_waits():
    g = chain(("x", "Input", {"shape": ["B", 64]}),
              ("conv", "Conv2d", {"out_channels": 8, "kernel_size": 3}),
              ("relu", "ReLU", {}))
    inf = infer(g)
    assert inf.errors == ["conv: Conv2d expects [batch, channels, height, width], got [B, 64]"]
    assert inf.nodes["relu"].out is None and inf.nodes["relu"].error is None


def test_flatten_needs_concrete_sizes():
    g = chain(("x", "Input", {"shape": ["B", "T", 4]}), ("flat", "Flatten", {}))
    assert "fixed size" in infer(g).errors[0]


def test_param_validation_messages():
    with pytest.raises(ParamError, match="needs 'out_features'"):
        from nndesigner.ops import validate_params
        validate_params(get_op("Linear"), {})
    with pytest.raises(ParamError, match="Did you mean 'Linear'"):
        get_op("Lineer")
    g = chain(("x", "Input", {"shape": ["B", 4]}), ("fc", "Linear", {"out_features": 2, "colour": "red"}))
    assert "no parameter 'colour'" in infer(g).errors[0]


def test_embedding_requires_token_ids_and_attention_shapes():
    g = chain(("tok", "Input", {"shape": ["B", "T"], "dtype": "long"}),
              ("emb", "Embedding", {"num_embeddings": 100, "embedding_dim": 32}),
              ("attn", "SelfAttention", {"n_heads": 4, "n_kv_heads": 2, "rope": True}))
    inf = infer(g)
    assert inf.ok and inf.nodes["attn"].out.shape == ("B", "T", 32)
    # q: 32x32, k/v: 32x16 each, o: 32x32
    assert inf.nodes["attn"].n_params == 32 * 32 + 2 * 32 * 16 + 32 * 32
    bad = chain(("x", "Input", {"shape": ["B", "T", 8]}),
                ("emb", "Embedding", {"num_embeddings": 10, "embedding_dim": 4}))
    assert "dtype 'long'" in infer(bad).errors[0]


def test_residual_add_and_concat():
    g = chain(("x", "Input", {"shape": ["B", 16, 8, 8]}),
              ("conv", "Conv2d", {"out_channels": 16, "kernel_size": 3, "padding": "same"}))
    g.add_node(Node("add", "Add"))
    g.connect("conv", "add")
    g.connect("x", "add")
    g.add_node(Node("cat", "Concat", {"dim": 1}))
    g.connect("add", "cat")
    g.connect("x", "cat")
    inf = infer(g)
    assert inf.ok
    assert inf.nodes["cat"].out.shape == ("B", 32, 8, 8)


def test_cycles_are_refused():
    g = chain(("x", "Input", {"shape": ["B", 4]}), ("a", "ReLU", {}), ("b", "ReLU", {}))
    with pytest.raises(GraphError, match="cycle"):
        g.connect("b", "a", port=1)


def test_reserved_and_invalid_ids():
    g = Graph()
    for bad in ("self", "train", "1abc", "has space", "class"):
        with pytest.raises(GraphError):
            g.add_node(Node(bad, "ReLU"))


def test_repeated_block_must_keep_shape():
    g = chain(("x", "Input", {"shape": ["B", 8]}))
    b = Graph("Grow")
    b.add_node(Node("x", "Input", {"index": 0}))
    b.add_node(Node("fc", "Linear", {"out_features": 16}))
    b.connect("x", "fc")
    g.blocks["Grow"] = b
    g.add_node(Node("stack", "Block", {"block": "Grow", "repeat": 3}))
    g.connect("x", "stack")
    assert "must keep the shape of its first input" in infer(g).errors[0]
    g.nodes["stack"].params["repeat"] = 1
    inf = infer(g)
    assert inf.ok and inf.nodes["stack"].out.shape == ("B", 16)
    g.nodes["stack"].params["shared"] = True  # even one pass of a loop must hand its output to the next
    assert "a looped block must keep" in infer(g).errors[0]


def _moe(**params):
    """x -> router -> Experts over a small 2-layer MLP expert."""
    g = chain(("x", "Input", {"shape": ["B", "T", 8]}))
    e = Graph("Expert")
    e.add_node(Node("x", "Input", {"index": 0}))
    e.add_node(Node("up", "Linear", {"out_features": 16}))
    e.connect("x", "up")
    e.add_node(Node("act", "GELU"))
    e.connect("up", "act")
    e.add_node(Node("down", "Linear", {"out_features": 8}))
    e.connect("act", "down")
    g.blocks["Expert"] = e
    g.add_node(Node("gate", "Linear", {"out_features": params.pop("router", 4), "bias": False}))
    g.connect("x", "gate")
    g.add_node(Node("experts", "Experts", {"block": "Expert", "num_experts": 4, "top_k": 2, **params}))
    g.connect("x", "experts", 0)
    g.connect("gate", "experts", 1)
    return g


def test_experts_route_each_token_to_its_top_k():
    import torch

    from nndesigner.compile import GraphModule
    from nndesigner.helpers import balance_loss
    inf = infer(_moe())
    assert inf.ok, inf.errors
    info = inf.nodes["experts"]
    assert info.out.shape == ("B", "T", 8) and info.n_params == 4 * (8 * 16 + 16 + 16 * 8 + 8)
    assert info.inner.nodes["up"].out.shape == ("tokens", 16)  # an expert sees just its tokens

    torch.manual_seed(0)
    m = GraphModule(_moe(), inf)
    x = torch.randn(2, 5, 8)
    with torch.no_grad():
        y = m(x).reshape(-1, 8)
        probs = m.gate(x).reshape(-1, 4).softmax(-1)
        w, idx = probs.topk(2)
        w = w / w.sum(-1, keepdim=True)
        flat = x.reshape(-1, 8)
        dense = torch.stack([sum(w[t, j] * m.experts[int(idx[t, j])](flat[t:t + 1])[0] for j in range(2))
                             for t in range(10)])
    assert torch.allclose(y, dense, atol=1e-6)

    m.train()
    out = m(x)
    loss = balance_loss(m)
    assert 0.0099 < loss.item() < 0.04  # 0.01 x (1 when the load is perfectly even)
    (out.sum() + loss).backward()
    assert m.gate.weight.grad.abs().sum() > 0  # the router learns through the weights
    assert balance_loss(m) == 0.0  # read once, then cleared


@pytest.mark.parametrize("params,message", [
    ({"router": 5}, "router gives 5 scores per token but there are 4 experts"),
    ({"top_k": 5}, "top_k 5 is more than the 4 experts"),
    ({"top_k": 1}, "the router never learns"),
])
def test_experts_errors(params, message):
    assert message in infer(_moe(**params)).errors[0]


@pytest.mark.parametrize("op,params,why", [
    ("Softmax", {"dim": 0}, "works along dim 0, across tokens"),
    ("BatchNorm", {}, "BatchNorm) is not a per-token layer"),
    ("Softmax", {"dim": -1}, None),
])
def test_an_expert_must_work_token_by_token(op, params, why):
    g = _moe()
    e = g.blocks["Expert"]
    e.add_node(Node("extra", op, params))
    e.connect("down", "extra")
    inf = infer(g)
    if why is None:
        assert inf.ok, inf.errors
    else:
        assert "must work on each token by itself" in inf.errors[0] and why in inf.errors[0]


def _injecting_block(g):
    """Step(x, e) = tanh(Linear(x + e)): a state plus an input fed in on every pass."""
    b = Graph("Step")
    b.add_node(Node("x", "Input", {"index": 0}))
    b.add_node(Node("e", "Input", {"index": 1}))
    b.add_node(Node("mix", "Add"))
    b.connect("x", "mix", 0)
    b.connect("e", "mix", 1)
    b.add_node(Node("fc", "Linear", {"out_features": 8}))
    b.connect("mix", "fc")
    b.add_node(Node("act", "Tanh"))
    b.connect("fc", "act")
    g.blocks["Step"] = b


def test_looped_block_shares_one_set_of_weights_and_reinjects_inputs():
    import torch

    from nndesigner.compile import GraphModule, loop_passes
    g = chain(("x", "Input", {"shape": ["B", 8]}))
    _injecting_block(g)
    for nid, shared in (("loop", True), ("stack", False)):
        g.add_node(Node(nid, "Block", {"block": "Step", "repeat": 3, "shared": shared}))
        g.connect("x", nid, 0)
        g.connect("x", nid, 1)  # one layer may feed two inputs of the same block
    inf = infer(g)
    assert inf.ok, inf.errors
    one = 8 * 8 + 8
    assert inf.nodes["loop"].n_params == one and inf.nodes["stack"].n_params == 3 * one
    m = GraphModule(g, inf)
    assert sum(p.numel() for p in m.loop.parameters()) == one

    x = torch.randn(2, 8)
    h = x
    for _ in range(3):
        h = torch.tanh(m.loop.fc(h + x))
    s = x
    for k in range(3):
        s = torch.tanh(m.stack[k].fc(s + x))
    with torch.no_grad():
        outs = dict(zip(inf.outputs, m(x)))
        assert torch.allclose(outs["loop"], h) and torch.allclose(outs["stack"], s)
        with loop_passes({"loop": 5}):
            more = dict(zip(inf.outputs, m(x)))
    for _ in range(2):
        h = torch.tanh(m.loop.fc(h + x))
    assert torch.allclose(more["loop"], h) and torch.allclose(more["stack"], s)  # only loops change


def test_weight_tying_checks_shapes_and_shares_params():
    g = chain(("tok", "Input", {"shape": ["B", "T"], "dtype": "long"}),
              ("emb", "Embedding", {"num_embeddings": 50, "embedding_dim": 8}),
              ("head", "Linear", {"out_features": 50, "bias": False, "tie_weight": "emb"}))
    inf = infer(g)
    assert inf.ok and inf.total_params == 50 * 8
    g.nodes["head"].params["out_features"] = 49
    assert "cannot share weights" in infer(g).errors[0]


def test_dead_ends_are_warned_about():
    g = chain(("x", "Input", {"shape": ["B", 4]}), ("a", "Linear", {"out_features": 2}))
    g.add_node(Node("out", "Output"))
    g.connect("a", "out")
    g.add_node(Node("dangling", "ReLU"))
    g.connect("x", "dangling")
    inf = infer(g)
    assert inf.outputs == ["out"]
    assert "dangling: does not reach any output" in inf.warnings


def test_a_final_softmax_is_warned_about():
    head = [("x", "Input", {"shape": ["B", 784]}), ("fc", "Linear", {"out_features": 10})]
    inf = infer(chain(*head, ("probs", "Softmax", {})))
    assert inf.ok
    assert inf.softmax_output.startswith("probs: this Softmax turns the model's output into probabilities")
    assert "raw scores (logits)" in inf.softmax_output and inf.softmax_output in inf.warnings
    # through an Output layer
    assert infer(chain(*head, ("probs", "Softmax", {}), ("out", "Output", {}))).softmax_output.startswith("probs: ")
    # at the end of a block the model ends with: the warning goes on the block
    g = chain(*head)
    b = Graph("Head")
    b.add_node(Node("x", "Input", {"index": 0}))
    b.add_node(Node("p", "Softmax"))
    b.connect("x", "p")
    g.blocks["Head"] = b
    g.add_node(Node("head", "Block", {"block": "Head"}))
    g.connect("fc", "head")
    assert infer(g).softmax_output.startswith("head: the Softmax p at the end of block Head turns")


def test_a_softmax_inside_the_model_is_fine():
    head = [("x", "Input", {"shape": ["B", 784]}), ("fc", "Linear", {"out_features": 10})]
    assert infer(chain(*head, ("probs", "Softmax", {}), ("fc2", "Linear", {"out_features": 3}))).softmax_output is None
    for t in TEMPLATES:  # attention's Softmax sits inside the blocks
        inf = infer(build_template(t))
        assert inf.softmax_output is None and inf.warnings == [], t
