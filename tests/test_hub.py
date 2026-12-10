import pytest

from nndesigner.hub import HubImportError, build_import, build_tree, parse_source, tree_text

CARD = {"repo_id": "org/tiny-llama", "url": "https://huggingface.co/org/tiny-llama", "papers": []}


def llama_config(tie=True, **over):
    cfg = {"model_type": "llama", "vocab_size": 100, "hidden_size": 32, "num_hidden_layers": 3,
           "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 64,
           "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": tie,
           "max_position_embeddings": 128, "hidden_act": "silu"}
    cfg.update(over)
    return cfg


def llama_tensors(cfg):
    """The tensor names and shapes a transformers Llama checkpoint stores."""
    v, d, h, kv, f = (cfg["vocab_size"], cfg["hidden_size"], cfg["num_attention_heads"],
                      cfg["num_key_value_heads"], cfg["intermediate_size"])
    hd = d // h
    t = {"model.embed_tokens.weight": [v, d], "model.norm.weight": [d]}
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        t.update({p + "self_attn.q_proj.weight": [h * hd, d], p + "self_attn.k_proj.weight": [kv * hd, d],
                  p + "self_attn.v_proj.weight": [kv * hd, d], p + "self_attn.o_proj.weight": [d, h * hd],
                  p + "mlp.gate_proj.weight": [f, d], p + "mlp.up_proj.weight": [f, d],
                  p + "mlp.down_proj.weight": [d, f], p + "input_layernorm.weight": [d],
                  p + "post_attention_layernorm.weight": [d],
                  p + "self_attn.rotary_emb.inv_freq": [hd // 2]})  # a buffer, not a parameter
    if not cfg["tie_word_embeddings"]:
        t["lm_head.weight"] = [v, d]
    return {k: {"shape": s, "dtype": "F32"} for k, s in t.items()}


@pytest.mark.parametrize("source,expected", [
    ("https://huggingface.co/HuggingFaceTB/SmolLM2-135M", ("HuggingFaceTB/SmolLM2-135M", None)),
    ("huggingface.co/openai-community/gpt2/tree/v1.0", ("openai-community/gpt2", "v1.0")),
    ("https://hf.co/Qwen/Qwen2.5-0.5B/blob/main/config.json", ("Qwen/Qwen2.5-0.5B", "main")),
    ("https://huggingface.co/gpt2", ("gpt2", None)),
    ("meta-llama/Llama-3.2-1B", ("meta-llama/Llama-3.2-1B", None)),
])
def test_parse_source(source, expected):
    assert parse_source(source) == expected


def test_parse_source_rejects_datasets_and_junk():
    with pytest.raises(HubImportError, match="dataset"):
        parse_source("https://huggingface.co/datasets/karpathy/tiny_shakespeare")
    with pytest.raises(HubImportError):
        parse_source("not a model link!")


@pytest.mark.parametrize("tie", [True, False])
def test_mapped_import_is_verified_against_the_checkpoint(tie):
    cfg = llama_config(tie=tie)
    r = build_import("org/tiny-llama", CARD, cfg, llama_tensors(cfg))
    assert r.template == "llama"
    assert r.verified is True
    assert r.graph_params == r.checkpoint_params
    assert r.graph.meta["source"]["repo"] == "org/tiny-llama"


def test_mixtral_maps_to_the_moe_template():
    cfg = llama_config(tie=False, model_type="mixtral", num_local_experts=4, num_experts_per_tok=2,
                       router_aux_loss_coef=0.02)
    tensors = llama_tensors(cfg)
    d, f = cfg["hidden_size"], cfg["intermediate_size"]
    for i in range(cfg["num_hidden_layers"]):  # Mixtral stores a router and 4 experts where Llama has one MLP
        p = f"model.layers.{i}."
        for name in ("gate_proj", "up_proj", "down_proj"):
            del tensors[p + f"mlp.{name}.weight"]
        tensors[p + "block_sparse_moe.gate.weight"] = {"shape": [4, d], "dtype": "F32"}
        for e in range(4):
            for w, shape in (("w1", [f, d]), ("w3", [f, d]), ("w2", [d, f])):
                tensors[p + f"block_sparse_moe.experts.{e}.{w}.weight"] = {"shape": shape, "dtype": "F32"}
    r = build_import("org/tiny-mixtral", CARD, cfg, tensors)
    assert r.template == "moe" and r.verified is True, r.notes
    opts = r.graph.meta["template"]["options"]
    assert (opts["n_experts"], opts["top_k"], opts["balance"]) == (4, 2, 0.02)


def test_mismatch_is_reported_not_hidden():
    cfg = llama_config()
    tensors = llama_tensors(cfg)
    tensors["model.layers.0.self_attn.q_proj.bias"] = {"shape": [32], "dtype": "F32"}  # unmodeled extra
    r = build_import("org/tiny-llama", CARD, cfg, tensors)
    assert r.verified is False
    assert "differs from the checkpoint by -32" in r.notes[0]


def test_unmapped_architecture_becomes_a_structure_tree():
    tensors = {f"encoder.layer.{i}.attention.query.{p}": {"shape": s, "dtype": "F32"}
               for i in range(4) for p, s in (("weight", [8, 8]), ("bias", [8]))}
    tensors["embeddings.LayerNorm.gamma"] = {"shape": [8], "dtype": "F32"}
    tensors["embeddings.LayerNorm.beta"] = {"shape": [8], "dtype": "F32"}
    r = build_import("org/encoder", CARD, {"model_type": "bert"}, tensors)
    assert r.graph is None and r.template is None
    encoder = next(c for c in r.tree["children"] if c["name"] == "encoder")
    layer = encoder["children"][0]
    assert layer["children"][0]["name"] == "0..3" and layer["children"][0]["repeat"] == 4
    assert "LayerNorm(8)" in tree_text(r.tree)


def test_tree_collapses_only_identical_runs():
    tensors = {"blocks.0.w.weight": {"shape": [4, 4]}, "blocks.1.w.weight": {"shape": [4, 4]},
               "blocks.2.w.weight": {"shape": [8, 4]}}
    blocks = build_tree(tensors)["children"][0]
    assert [c["name"] for c in blocks["children"]] == ["0..1", "2"]
    assert blocks["params"] == 16 * 2 + 32


@pytest.mark.network
def test_live_import_smollm2():
    from nndesigner.hub import import_from_hub
    r = import_from_hub("https://huggingface.co/HuggingFaceTB/SmolLM2-135M")
    assert r.template == "llama" and r.verified is True
    assert r.checkpoint_params == 134_515_008
