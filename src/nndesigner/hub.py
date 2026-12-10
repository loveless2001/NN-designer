"""Import models from the Hugging Face Hub without downloading weights.

Reads three small things:
  * the model card metadata (license, task, linked arXiv papers),
  * ``config.json`` (architecture hyperparameters),
  * the safetensors *headers* (every tensor's name, dtype and shape, fetched
    with HTTP range requests, a few hundred KB even for 70B models).

Known architecture families (Llama, Mistral, Mixtral, Qwen2, GPT-2) become editable
layer graphs, and the graph's parameter count is checked against the
checkpoint. Anything else becomes a read-only module tree built from the
tensor names, so every safetensors model can at least be looked at.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any

from .graph import Graph
from .ops import format_number, human_count
from .shapes import infer
from .templates import TEMPLATES, build_template


os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # harmless cache notice on Windows


class HubImportError(ValueError):
    pass


# ---------------------------------------------------------------------------
# sources

_URL = re.compile(r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/(?P<path>.*)$", re.I)
_REPO = re.compile(r"^[\w.-]+(?:/[\w.-]+)?$")


def parse_source(source: str) -> tuple[str, str | None]:
    """'https://huggingface.co/org/name/tree/rev' -> ('org/name', 'rev')."""
    s = source.strip()
    m = _URL.match(s)
    if m:
        path = re.split(r"[?#]", m.group("path"))[0].strip("/")
        parts = [p for p in path.split("/") if p]
        if parts and parts[0] in ("datasets", "spaces"):
            raise HubImportError(f"{source} is a {parts[0][:-1]}, not a model")
        if parts and parts[0] == "models":
            parts = parts[1:]
        if not parts:
            raise HubImportError(f"no model in {source}")
        if len(parts) == 1 or parts[1] in ("tree", "blob", "resolve"):
            repo, rest = parts[0], parts[1:]
        else:
            repo, rest = "/".join(parts[:2]), parts[2:]
        rev = rest[1] if len(rest) >= 2 and rest[0] in ("tree", "blob", "resolve") else None
        return repo, rev
    if _REPO.match(s):
        return s, None
    raise HubImportError(f"not a Hugging Face model link or repo id: {source!r}")


# ---------------------------------------------------------------------------
# config -> template

def _rope_theta(cfg: dict) -> float:
    theta = cfg.get("rope_theta") or (cfg.get("rope_parameters") or {}).get("rope_theta")
    return float(theta or 10000.0)


_ACT = {"silu": "SiLU", "swish": "SiLU", "gelu": "GELU", "gelu_pytorch_tanh": "GELU", "relu": "ReLU"}


def map_config(cfg: dict) -> tuple[str, dict, list[str]] | None:
    """Map a transformers config to (template id, options, notes), or None."""
    mt = cfg.get("model_type")
    notes: list[str] = []
    if mt in ("llama", "mistral", "qwen2", "mixtral"):
        d, h = cfg["hidden_size"], cfg["num_attention_heads"]
        head_dim = cfg.get("head_dim")
        act = _ACT.get(str(cfg.get("hidden_act", "silu")))
        if act is None:
            return None
        attn_bias = bool(cfg.get("attention_bias", False))
        opts = {
            "vocab_size": cfg["vocab_size"],
            "context": cfg.get("max_position_embeddings", 2048),
            "d_model": d,
            "n_layers": cfg["num_hidden_layers"],
            "n_heads": h,
            "n_kv_heads": cfg.get("num_key_value_heads") or h,
            "head_dim": head_dim if head_dim and head_dim != d // h else None,
            "d_ff": cfg["intermediate_size"],
            "activation": act,
            "rms_eps": float(cfg.get("rms_norm_eps", 1e-6)),
            "rope_theta": _rope_theta(cfg),
            "tie_embeddings": bool(cfg.get("tie_word_embeddings", False)),
            "qkv_bias": mt == "qwen2" or attn_bias,
            "out_bias": attn_bias,
            "mlp_bias": bool(cfg.get("mlp_bias", False)),
        }
        scaling = cfg.get("rope_scaling") or {}
        if scaling:
            kind = scaling.get("rope_type") or scaling.get("type") or "custom"
            notes.append(f"RoPE scaling ({kind}) is not modeled; it changes positions, not weights.")
        if cfg.get("sliding_window") and mt in ("mistral", "mixtral"):
            notes.append("Sliding-window attention is modeled as full causal attention.")
        if mt == "mixtral":
            opts.update(n_experts=cfg["num_local_experts"], top_k=cfg.get("num_experts_per_tok", 2),
                        normalize=True, balance=float(cfg.get("router_aux_loss_coef", 0.01)))
            return "moe", opts, notes
        return "llama", opts, notes
    if mt == "gpt2":
        opts = {
            "vocab_size": cfg["vocab_size"],
            "context": cfg.get("n_positions", 1024),
            "d_model": cfg["n_embd"],
            "n_layers": cfg["n_layer"],
            "n_heads": cfg["n_head"],
            "d_ff": cfg.get("n_inner"),
            "ln_eps": float(cfg.get("layer_norm_epsilon", 1e-5)),
            "tie_embeddings": bool(cfg.get("tie_word_embeddings", True)),
            "dropout": 0.0,
        }
        notes.append("GPT-2 stores q/k/v as one fused, transposed matrix (c_attn); here they are separate "
                     "projections with the same parameter count.")
        return "gpt", opts, notes
    return None


# ---------------------------------------------------------------------------
# safetensors header -> module tree

_BUFFERS = {"running_mean", "running_var", "num_batches_tracked", "inv_freq", "position_ids", "masked_bias"}


def is_buffer(name: str, shape: list[int]) -> bool:
    leaf = name.rsplit(".", 1)[-1]
    if leaf in _BUFFERS:
        return True
    return name.endswith(".attn.bias") and len(shape) == 4  # GPT-2's stored causal mask


def checkpoint_param_count(tensors: dict[str, dict]) -> int:
    return sum(math.prod(t["shape"]) for n, t in tensors.items() if not is_buffer(n, t["shape"]))


def _kind(name: str, tensors: dict[str, dict]) -> str | None:
    if "gamma" in tensors and "weight" not in tensors:  # older checkpoints (e.g. BERT) name norm weights gamma/beta
        tensors = {"weight": tensors["gamma"], **({"bias": tensors["beta"]} if "beta" in tensors else {})}
    w = tensors.get("weight", {}).get("shape")
    if "running_mean" in tensors and w:
        return f"BatchNorm({w[0]})"
    if not w:
        return None
    if len(w) == 1:
        return f"{'LayerNorm' if 'bias' in tensors else 'Norm'}({w[0]})"
    if len(w) == 2:
        if re.search(r"emb|wte|wpe", name, re.I):
            return f"Embedding({w[0]}, {w[1]})"
        return f"Linear {w[0]}x{w[1]}"
    if len(w) == 3:
        return f"Conv1d {w[1]}->{w[0]}, k={w[2]}"
    if len(w) == 4:
        return f"Conv2d {w[1]}->{w[0]}, k={w[2]}x{w[3]}"
    return None


def build_tree(tensors: dict[str, dict], name: str = "model") -> dict:
    """Nest tensors by dotted name and collapse runs of identical numbered
    children (layers.0 ... layers.29) into one entry with a repeat count."""
    root: dict = {"name": name, "children": {}, "tensors": {}}
    for full, t in tensors.items():
        parts = full.split(".")
        node = root
        for p in parts[:-1]:
            node = node["children"].setdefault(p, {"name": p, "children": {}, "tensors": {}})
        node["tensors"][parts[-1]] = {"shape": list(t["shape"]), "dtype": t.get("dtype", "")}
    return _finish(root, prefix="")


def _finish(node: dict, prefix: str) -> dict:
    kids = list(node["children"].values())
    numeric = [k for k in kids if k["name"].isdigit()]
    if numeric:
        kids = [k for k in kids if not k["name"].isdigit()] + sorted(numeric, key=lambda k: int(k["name"]))
    path = f"{prefix}.{node['name']}" if prefix else node["name"]
    done = [_finish(k, path) for k in kids]
    out: dict[str, Any] = {"name": node["name"]}
    own = sum(math.prod(t["shape"]) for n, t in node["tensors"].items()
              if not is_buffer(f"{path}.{n}", t["shape"]))
    if node["tensors"]:
        out["tensors"] = node["tensors"]
        kind = _kind(node["name"], node["tensors"])
        if kind and not done:
            out["kind"] = kind
    children = _collapse(done)
    if children:
        out["children"] = children
    out["params"] = own + sum(c["params"] for c in children)
    return out


def _signature(node: dict) -> tuple:
    tensors = tuple(sorted((k, tuple(v["shape"])) for k, v in (node.get("tensors") or {}).items()))
    kids = tuple(("#" if c["name"][:1].isdigit() else c["name"], c.get("repeat", 1), _signature(c))
                 for c in node.get("children", []))
    return tensors, kids


def _collapse(children: list[dict]) -> list[dict]:
    out: list[dict] = []
    i = 0
    while i < len(children):
        c = children[i]
        if not c["name"].isdigit():
            out.append(c)
            i += 1
            continue
        j = i + 1
        sig = _signature(c)
        while (j < len(children) and children[j]["name"].isdigit()
               and int(children[j]["name"]) == int(children[j - 1]["name"]) + 1
               and _signature(children[j]) == sig):
            j += 1
        n = j - i
        if n > 1:
            group = dict(c)
            group["name"] = f"{c['name']}..{children[j - 1]['name']}"
            group["repeat"] = n
            group["params_each"] = c["params"]
            group["params"] = c["params"] * n
            out.append(group)
        else:
            out.append(c)
        i = j
    return out


def tree_text(tree: dict, max_depth: int = 4) -> str:
    lines: list[str] = []

    def walk(node: dict, depth: int) -> None:
        rep = node.get("repeat", 1)
        label = node["name"] + (f"  x{rep}" if rep > 1 else "")
        kind = node.get("kind")
        size = human_count(node.get("params_each", node["params"])) + (" each" if rep > 1 else "")
        lines.append("  " * depth + f"{label}  {kind + '  ' if kind else ''}{size} params")
        kids = node.get("children", [])
        if depth + 1 >= max_depth and kids:
            lines.append("  " * (depth + 1) + f"... {len(kids)} submodules")
            return
        for k in kids:
            walk(k, depth + 1)

    walk(tree, 0)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# import

@dataclass
class ImportResult:
    repo_id: str
    card: dict
    config: dict | None
    graph: Graph | None
    tree: dict | None
    template: str | None = None
    checkpoint_params: int | None = None
    graph_params: int | None = None
    verified: bool | None = None
    notes: list[str] = field(default_factory=list)

    def info(self) -> dict:
        return {
            "card": self.card, "template": self.template, "checkpoint_params": self.checkpoint_params,
            "graph_params": self.graph_params, "verified": self.verified, "notes": self.notes,
            "config": self.config,
        }


def card_from_model_info(info: Any) -> dict:
    cd = info.card_data.to_dict() if getattr(info, "card_data", None) else {}
    tags = list(info.tags or [])
    license_ = cd.get("license") or next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
    papers = [f"https://arxiv.org/abs/{t.split(':', 1)[1]}" for t in tags if t.startswith("arxiv:")]
    base = cd.get("base_model")
    return {
        "repo_id": info.id,
        "url": f"https://huggingface.co/{info.id}",
        "sha": getattr(info, "sha", None),
        "license": license_,
        "pipeline_tag": getattr(info, "pipeline_tag", None),
        "library": getattr(info, "library_name", None),
        "base_model": base,
        "gated": getattr(info, "gated", False) or False,
        "downloads": getattr(info, "downloads", None),
        "likes": getattr(info, "likes", None),
        "papers": papers,
    }


def build_import(repo_id: str, card: dict, config: dict | None, tensors: dict[str, dict] | None,
                 notes: list[str] | None = None) -> ImportResult:
    """Pure part of the import (no network), so it can be tested offline."""
    notes = list(notes or [])
    short = repo_id.split("/")[-1]
    tree = build_tree(tensors, name=short) if tensors else None
    result = ImportResult(repo_id, card, config, graph=None, tree=tree, notes=notes)
    if tensors:
        result.checkpoint_params = checkpoint_param_count(tensors)

    mapped = map_config(config) if config else None
    if mapped:
        template_id, opts, map_notes = mapped
        result.notes += map_notes
        graph = build_template(template_id, opts, name=re.sub(r"[^A-Za-z0-9_]+", "_", short).strip("_").lower())
        t = TEMPLATES[template_id]
        graph.meta["source"] = {"type": "huggingface", "repo": repo_id, "url": card.get("url"),
                                "revision": card.get("sha"), "template": template_id}
        graph.meta["tokenizer"] = {"kind": "huggingface", "repo": repo_id}
        graph.meta["papers"] = ([{"title": f"arXiv {u.rsplit('/', 1)[-1]} (from the model card)", "url": u}
                                 for u in card.get("papers", [])] + t.papers)
        inf = infer(graph)
        if not inf.ok:
            result.notes.append("The mapped graph has errors: " + "; ".join(inf.errors[:3]))
        result.graph, result.template, result.graph_params = graph, template_id, inf.total_params
        if result.checkpoint_params is not None:
            result.verified = inf.total_params == result.checkpoint_params
            if result.verified:
                result.notes.insert(0, f"Parameter count matches the checkpoint exactly "
                                       f"({format_number(inf.total_params)}).")
            else:
                diff = inf.total_params - result.checkpoint_params
                result.notes.insert(0, f"Parameter count differs from the checkpoint by {diff:+,} "
                                       f"(graph {format_number(inf.total_params)}, checkpoint "
                                       f"{format_number(result.checkpoint_params)}); the architecture may "
                                       "have details the template does not model.")
        else:
            result.notes.append("No safetensors header to verify against.")
    elif config is None and tensors is None:
        raise HubImportError(f"{repo_id} has neither config.json nor safetensors weights to read")
    else:
        mt = (config or {}).get("model_type", "unknown")
        result.notes.append(f"Architecture '{mt}' is not mapped to editable layers yet, so it imports as a "
                            "read-only module tree built from the checkpoint's tensor names.")
        if tensors is None:
            raise HubImportError(f"{repo_id}: architecture '{mt}' is not mapped and the repo has no "
                                 "safetensors weights, so there is nothing to show without downloading it")
    return result


def import_from_hub(source: str, token: str | None = None) -> ImportResult:
    """Fetch metadata from the Hub and build the import. ``token`` defaults to
    the user's configured Hugging Face token, if any."""
    from huggingface_hub import HfApi, get_safetensors_metadata, hf_hub_download
    from huggingface_hub import errors as hf_errors

    repo_id, revision = parse_source(source)
    api = HfApi()
    gated_msg = (f"{repo_id} is gated: accept its license at https://huggingface.co/{repo_id}, then make a "
                 "Hugging Face token available (set HF_TOKEN or run `hf auth login`) and import again.")
    try:
        info = api.model_info(repo_id, revision=revision, token=token)
    except hf_errors.GatedRepoError:
        raise HubImportError(gated_msg) from None
    except (hf_errors.RepositoryNotFoundError, hf_errors.RevisionNotFoundError):
        raise HubImportError(f"no public model {repo_id!r}"
                             f"{' at revision ' + revision if revision else ''} on the Hugging Face Hub") from None
    except hf_errors.HfHubHTTPError as e:
        raise HubImportError(f"Hugging Face Hub request failed: {e}") from None
    card = card_from_model_info(info)
    repo_id = info.id  # follows redirects such as gpt2 -> openai-community/gpt2

    notes: list[str] = []
    config = None
    try:
        path = hf_hub_download(repo_id, "config.json", revision=revision, token=token)
        with open(path, encoding="utf-8") as f:
            config = json.load(f)
    except hf_errors.GatedRepoError:
        raise HubImportError(gated_msg) from None
    except (hf_errors.EntryNotFoundError, hf_errors.RemoteEntryNotFoundError):
        notes.append("The repo has no config.json.")
    except hf_errors.HfHubHTTPError as e:
        notes.append(f"Could not read config.json: {e}")

    tensors = None
    try:
        meta = get_safetensors_metadata(repo_id, revision=revision, token=token)
        tensors = {}
        for fm in meta.files_metadata.values():
            for name, t in fm.tensors.items():
                tensors[name] = {"shape": list(t.shape), "dtype": t.dtype}
    except hf_errors.GatedRepoError:
        raise HubImportError(gated_msg) from None
    except hf_errors.NotASafetensorsRepoError:
        notes.append("The repo has no safetensors weights, so the structure could not be read or verified.")
    except (hf_errors.SafetensorsParsingError, hf_errors.HfHubHTTPError) as e:
        notes.append(f"Could not read the safetensors header: {e}")

    return build_import(repo_id, card, config, tensors, notes)
