import pytest
import torch

from nndesigner.codegen import _camel, generate_code
from nndesigner.compile import GraphModule, example_inputs
from nndesigner.shapes import infer
from nndesigner.templates import TEMPLATES, TemplateError, build_template

# Published parameter counts (torchvision / the original model releases).
KNOWN_COUNTS = [
    ("lenet5", None, 61_706),
    ("resnet", "resnet18", 11_689_512),
    ("resnet", "resnet34", 21_797_672),
    ("gpt", "gpt2", 124_439_808),
    ("gpt", "gpt2-medium", 354_823_168),
    ("llama", "llama-3.2-1b", 1_235_814_400),
    ("moe", "mixtral-8x7b", 46_702_792_704),
]


@pytest.mark.parametrize("template,preset,count", KNOWN_COUNTS)
def test_templates_match_published_parameter_counts(template, preset, count):
    inf = infer(build_template(template, preset=preset))
    assert inf.ok, inf.errors
    assert inf.total_params == count


SMALL = [("mlp", None), ("lenet5", None), ("cnn", None), ("resnet", "cifar-mini"), ("gpt", None), ("llama", None),
         ("looped", None), ("moe", None)]


@pytest.mark.parametrize("template,preset", SMALL)
def test_exported_code_computes_the_same_function(template, preset):
    torch.manual_seed(0)
    g = build_template(template, preset=preset)
    inf = infer(g)
    model = GraphModule(g, inf).eval()
    assert sum(p.numel() for p in model.parameters()) == inf.total_params

    ns: dict = {}
    exec(compile(generate_code(g, inf), "<export>", "exec"), ns)
    exported = ns[_camel(g.name)]()
    exported.load_state_dict(model.state_dict())  # same names, same shapes
    exported.eval()
    xs = example_inputs(g, inf)
    with torch.no_grad():
        assert torch.allclose(model(*xs), exported(*xs), atol=1e-5)


def test_every_template_builds_with_defaults():
    for t in TEMPLATES.values():
        assert infer(build_template(t.id)).ok, t.id


@pytest.mark.parametrize("injection", ["add", "concat", "none"])
def test_looped_template_shares_its_core_and_exports_a_pass_count(injection):
    from nndesigner.compile import loop_passes
    torch.manual_seed(0)
    g = build_template("looped", {"injection": injection})
    inf = infer(g)
    assert inf.ok, inf.errors
    llama = infer(build_template("llama", {"n_layers": 6}))  # what the 1 + 4 + 1 layers would cost unshared
    assert inf.total_params < llama.total_params
    assert inf.nodes["core"].n_params == infer(build_template("llama", {"n_layers": 1})).nodes["layers"].n_params + (
        128 * 256 if injection == "concat" else 0)
    model = GraphModule(g, inf).eval()
    ns: dict = {}
    exec(compile(generate_code(g, inf), "<export>", "exec"), ns)
    exported = ns[_camel(g.name)]()
    exported.load_state_dict(model.state_dict())
    exported.eval().core_passes = 7
    xs = example_inputs(g, inf)
    with torch.no_grad(), loop_passes({"core": 7}):
        assert torch.allclose(model(*xs), exported(*xs), atol=1e-5)
    with pytest.raises(TemplateError, match="injection"):
        build_template("looped", {"injection": "mul"})


@pytest.mark.parametrize("options", [{"shared_expert": True}, {"top_k": 1, "normalize": False, "balance": 0.0}])
def test_moe_variants_export_the_same_function(options):
    torch.manual_seed(0)
    g = build_template("moe", options)
    inf = infer(g)
    assert inf.ok, inf.errors
    per_layer = inf.nodes["layers"].inner.nodes["mlp"].n_params
    expert = infer(build_template("llama", {"d_ff": 192})).nodes["layers"].inner.nodes["mlp"].n_params
    assert per_layer == expert * (8 + options.get("shared_expert", 0)) + 128 * 8  # experts + router
    model = GraphModule(g, inf).eval()
    ns: dict = {}
    exec(compile(generate_code(g, inf), "<export>", "exec"), ns)
    exported = ns[_camel(g.name)]()
    exported.load_state_dict(model.state_dict())
    xs = example_inputs(g, inf)
    with torch.no_grad():
        assert torch.allclose(model(*xs), exported.eval()(*xs), atol=1e-5)


def test_template_option_errors():
    with pytest.raises(TemplateError, match="no option 'layers'"):
        build_template("llama", {"layers": 2})
    with pytest.raises(TemplateError, match="no preset"):
        build_template("gpt", preset="gpt5")


def test_llama_state_dict_names_match_hugging_face_layout():
    """Node ids mirror transformers' names, so loading real weights later is a
    prefix strip, not a conversion."""
    g = build_template("llama", {"n_layers": 2, "tie_embeddings": False})
    keys = set(GraphModule(g).state_dict())
    expected = {"embed_tokens.weight", "norm.weight", "lm_head.weight"}
    for i in range(2):
        for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                     "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm",
                     "post_attention_layernorm"):
            expected.add(f"layers.{i}.{name}.weight")
    assert keys == expected
