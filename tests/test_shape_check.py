"""The shapes on the canvas come from shape rules (ops.py, shapes.py), not from
PyTorch. These tests run real models under ShapeCheck, which compares every
layer's real output with the shape and type predicted for it, so a wrong rule
cannot hide behind a model that happens to run."""
import pytest
import torch

from nndesigner import service
from nndesigner.compile import GraphModule, ShapeCheck, example_inputs
from nndesigner.graph import Graph, Node
from nndesigner.ops import OPS, TensorSpec, get_op
from nndesigner.shapes import infer
from nndesigner.store import EditError, Workspace
from nndesigner.templates import TEMPLATES, build_template


def check(graph: Graph) -> ShapeCheck:
    inf = infer(graph)
    assert inf.ok, inf.errors
    torch.manual_seed(0)
    model = GraphModule(graph, inf).eval()
    with torch.no_grad(), ShapeCheck() as c:
        model(*example_inputs(graph, inf, batch=2, seq=8))
    return c


def ids(*shape):
    """An input of token ids."""
    return ("long", list(shape))


# One small graph per layer type, several where settings change the shape rule:
# (layer, settings, its inputs). B is 2 and T is 8 when it runs.
LAYERS = [
    ("Linear", {"out_features": 5}, [["B", 7]]),
    ("Linear", {"out_features": 3, "bias": False}, [["B", "T", 4]]),
    ("Conv2d", {"out_channels": 4, "kernel_size": 3, "stride": 2, "padding": 1}, [["B", 3, 9, 9]]),
    ("Conv2d", {"out_channels": 6, "kernel_size": [3, 1], "padding": "same", "groups": 3}, [["B", 3, 7, 5]]),
    ("Conv2d", {"out_channels": 2, "kernel_size": 5}, [["B", 1, 12, 9]]),
    ("MaxPool2d", {"kernel_size": 3, "stride": 2}, [["B", 2, 9, 8]]),
    ("MaxPool2d", {"kernel_size": 2, "padding": 1}, [["B", 2, 7, 7]]),
    ("AvgPool2d", {"kernel_size": 2}, [["B", 2, 7, 6]]),
    ("AvgPool2d", {"kernel_size": 3, "stride": 1, "padding": 1}, [["B", 2, 5, 5]]),
    ("AdaptiveAvgPool2d", {}, [["B", 4, 5, 7]]),
    ("AdaptiveAvgPool2d", {"output_size": [2, 3]}, [["B", 4, 5, 7]]),
    ("Flatten", {}, [["B", 3, 4, 5]]),
    ("Flatten", {"start_dim": 2}, [["B", 3, 4, 5]]),
    ("BatchNorm", {}, [["B", 4]]),
    ("BatchNorm", {}, [["B", 3, 5, 5]]),
    ("LayerNorm", {}, [["B", "T", 6]]),
    ("RMSNorm", {}, [["B", "T", 6]]),
    ("Dropout", {"p": 0.5}, [["B", 6]]),
    ("ReLU", {}, [["B", 3, 4, 4]]),
    ("LeakyReLU", {"negative_slope": 0.2}, [["B", 6]]),
    ("GELU", {"approximate": "tanh"}, [["B", "T", 6]]),
    ("SiLU", {}, [["B", 6]]),
    ("Tanh", {}, [["B", 6]]),
    ("Sigmoid", {}, [["B", 6]]),
    ("Softmax", {"dim": 1}, [["B", 4, 3]]),
    ("Embedding", {"num_embeddings": 11, "embedding_dim": 6}, [ids("B", "T")]),
    ("PositionalEmbedding", {"max_len": 16}, [["B", "T", 6]]),
    ("SelfAttention", {"n_heads": 2}, [["B", "T", 8]]),
    ("SelfAttention", {"n_heads": 4, "n_kv_heads": 2, "head_dim": 4, "rope": True, "causal": False},
     [["B", "T", 8]]),
    ("SplitHeads", {"n_heads": 2}, [["B", "T", 8]]),
    ("MergeHeads", {}, [["B", 2, "T", 4]]),
    ("RoPE", {}, [["B", 2, "T", 4]]),
    ("RepeatKV", {"repeats": 3}, [["B", 2, "T", 4]]),
    ("MatMul", {}, [["B", 2, 3, 4], ["B", 2, 4, 5]]),
    ("MatMul", {"transpose_b": True, "scale": True}, [["B", 2, "T", 4], ["B", 2, "T", 4]]),
    ("CausalMask", {}, [["B", 2, "T", "T"]]),
    ("Add", {}, [["B", 4], ["B", 4], ["B", 4]]),
    ("Multiply", {}, [["B", 4], ["B", 4]]),
    ("Concat", {}, [["B", 2, 3], ["B", 5, 3]]),
    ("Concat", {"dim": -1}, [["B", "T", 3], ["B", "T", 4]]),
]


def one_layer(op: str, params: dict, inputs: list) -> Graph:
    g = Graph("one")
    for i, spec in enumerate(inputs):
        dtype, shape = spec if isinstance(spec, tuple) else ("float", spec)
        g.add_node(Node(f"x{i}", "Input", {"shape": shape, "dtype": dtype}))
    g.add_node(Node("layer", op, params))
    for i in range(len(inputs)):
        g.connect(f"x{i}", "layer", i)
    g.add_node(Node("out", "Output"))
    g.connect("layer", "out")
    return g


@pytest.mark.parametrize("op,params,inputs", LAYERS, ids=[f"{op}-{i}" for i, (op, _, _) in enumerate(LAYERS)])
def test_each_layer_outputs_its_predicted_shape(op, params, inputs):
    c = check(one_layer(op, params, inputs))
    assert c.mismatches == []
    assert c.checked == len(inputs) + 2  # the inputs, the layer and the output


def test_every_layer_type_is_checked():
    covered = {op for op, _, _ in LAYERS} | {"Input", "Output", "Block", "Experts"}  # the last two below
    assert covered == set(OPS), "add the new layer type to LAYERS"


def _block_graph() -> Graph:
    """A block called at two places with different shapes, repeated copies,
    and a loop that is fed its input again on every pass."""
    g = Graph("blocks")
    g.add_node(Node("x", "Input", {"shape": ["B", "T", 6]}))
    act = Graph("Act")
    act.add_node(Node("x", "Input", {"index": 0}))
    act.add_node(Node("a", "GELU"))
    act.connect("x", "a")
    mix = Graph("Mix")
    mix.add_node(Node("h", "Input", {"index": 0}))
    mix.add_node(Node("e", "Input", {"index": 1}))
    mix.add_node(Node("cat", "Concat", {"dim": -1}))
    mix.connect("h", "cat", 0)
    mix.connect("e", "cat", 1)
    mix.add_node(Node("fc", "Linear", {"out_features": 6}))
    mix.connect("cat", "fc")
    g.blocks.update(Act=act, Mix=mix)
    g.add_node(Node("first", "Block", {"block": "Act"}))
    g.connect("x", "first")
    g.add_node(Node("wide", "Linear", {"out_features": 10}))
    g.connect("first", "wide")
    g.add_node(Node("second", "Block", {"block": "Act", "repeat": 2}))  # the same block at [B, T, 10]
    g.connect("wide", "second")
    g.add_node(Node("narrow", "Linear", {"out_features": 6}))
    g.connect("second", "narrow")
    g.add_node(Node("loop", "Block", {"block": "Mix", "repeat": 3, "shared": True}))
    g.connect("narrow", "loop", 0)
    g.connect("x", "loop", 1)
    return g


def _experts_graph() -> Graph:
    g = Graph("moe")
    g.add_node(Node("x", "Input", {"shape": ["B", "T", 8]}))
    e = Graph("Expert")
    e.add_node(Node("x", "Input", {"index": 0}))
    e.add_node(Node("up", "Linear", {"out_features": 16}))
    e.connect("x", "up")
    e.add_node(Node("down", "Linear", {"out_features": 8}))
    e.connect("up", "down")
    g.blocks["Expert"] = e
    g.add_node(Node("gate", "Linear", {"out_features": 4, "bias": False}))
    g.connect("x", "gate")
    g.add_node(Node("experts", "Experts", {"block": "Expert", "num_experts": 4, "top_k": 2}))
    g.connect("x", "experts", 0)
    g.connect("gate", "experts", 1)
    return g


def test_blocks_are_checked_inside_at_every_place_they_are_called():
    c = check(_block_graph())
    assert c.mismatches == []
    # 6 layers in the graph, 2 in Act (one entry each, however often it runs), 4 in Mix
    assert c.checked == 6 + 2 + 4


def test_experts_are_checked_on_the_tokens_routed_to_them():
    c = check(_experts_graph())
    assert c.mismatches == []
    assert c.checked == 3 + 3  # x, gate, experts; and inside each expert x, up, down


TEMPLATE_CASES = [(t, {}, None) for t in TEMPLATES] + [
    ("resnet", {}, "cifar-mini"),
    ("lenet5", {"activation": "ReLU", "pooling": "MaxPool2d"}, None),
    ("llama", {"attention": "fused"}, None),
    ("looped", {"injection": "concat"}, None),
    ("looped", {"injection": "none"}, None),
    ("moe", {"shared_expert": True}, None),
]


@pytest.mark.parametrize("template,options,preset", TEMPLATE_CASES,
                         ids=[f"{t}-{i}" for i, (t, _, _) in enumerate(TEMPLATE_CASES)])
def test_templates_output_their_predicted_shapes(template, options, preset):
    c = check(build_template(template, options, preset=preset))
    assert c.mismatches == []
    assert c.checked > 3


# A wrong shape rule must be caught, whether or not PyTorch then fails.
WRONG = [
    (lambda s: TensorSpec(s.shape[:-1] + (s.shape[-1] + 1,)), "dimension 2 is 4, 5 was predicted"),
    (lambda s: TensorSpec(s.shape + (1,)), "it has 3 dimensions, 4 were predicted"),
    (lambda s: TensorSpec(s.shape, "long"), "it holds float values where token ids were predicted"),
    (lambda s: TensorSpec(("T", "B") + s.shape[2:]), "dimension 0 (T) is 2, but T is 8 elsewhere"),
]


@pytest.mark.parametrize("wrong,problem", WRONG)
def test_a_wrong_shape_rule_is_reported_by_run(monkeypatch, wrong, problem):
    spec = get_op("Tanh")
    right = spec.infer

    def broken(params, xs):
        r = right(params, xs)
        r.out = wrong(r.out)
        return r

    monkeypatch.setattr(spec, "infer", broken)
    g = Graph("broken")
    g.add_node(Node("x", "Input", {"shape": ["B", "T", 4]}))
    g.add_node(Node("t", "Tanh"))
    g.connect("x", "t")
    doc = Workspace().add_document("broken", g)
    r = service.run_forward(doc)  # Tanh runs whatever it was predicted to give
    assert r["checked"] == 2
    [m] = r["mismatches"]
    assert (m["node"], m["op"], m["real"], m["problem"]) == ("t", "Tanh", "[2, 8, 4]", problem)
    assert m["text"].startswith("t (Tanh) gives [2, 8, 4] in PyTorch, but ")


def test_a_pytorch_error_after_a_wrong_rule_names_the_rule(monkeypatch):
    spec = get_op("Tanh")
    right = spec.infer

    def broken(params, xs):
        r = right(params, xs)
        r.out = TensorSpec(r.out.shape[:-1] + (5,))
        return r

    monkeypatch.setattr(spec, "infer", broken)
    g = Graph("broken")
    g.add_node(Node("x", "Input", {"shape": ["B", 4]}))
    g.add_node(Node("t", "Tanh"))
    g.connect("x", "t")
    g.add_node(Node("fc", "Linear", {"out_features": 3}))  # built for the 5 features predicted
    g.connect("t", "fc")
    doc = Workspace().add_document("broken", g)
    with pytest.raises(EditError, match=r"PyTorch error .*Before it, t \(Tanh\) gives \[2, 4\] in PyTorch, "
                                        r"but \[B, 5\] was predicted"):
        service.run_forward(doc)
