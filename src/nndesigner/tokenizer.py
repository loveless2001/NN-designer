"""Tokenizers: how text becomes the token ids a language model reads, and back.

Four kinds, from the simplest to what production models use:

  byte         every UTF-8 byte is a token: 256 tokens, nothing to learn
  char         every distinct character of the training text is a token
  bpe          byte-pair encoding: starts from bytes and learns to merge the
               most frequent neighbouring pairs into new tokens
  huggingface  a pretrained model's own tokenizer (its tokenizer.json)

A tokenizer is described by a small dict kept in ``graph.meta["tokenizer"]``,
so it travels with the design file. ``char`` and ``bpe`` learn their
vocabulary from a dataset; until then the dict has no ``chars``/``merges``.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Any

KINDS = ("byte", "char", "bpe", "huggingface")
MAX_CHARS = 5000
MAX_MERGES = 100_000
BPE_FIT_CHARS = 2_000_000  # BPE learns from at most this much text (it is pure Python)
REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")

# GPT-2 style pre-split: merges never cross word, number or punctuation boundaries.
_SPLIT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""")


class TokenizerError(ValueError):
    pass


class Tokenizer:
    kind = ""
    vocab_size = 0

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError

    def piece(self, token: int) -> str:
        """The text of one token, for display (partial characters shown as \\x..)."""
        raise NotImplementedError

    def to_dict(self) -> dict:
        return {"kind": self.kind}

    def checkpoint_config(self) -> dict:
        return self.to_dict()

    def describe(self) -> str:
        return f"{self.kind}, {self.vocab_size:,} tokens"


class ByteTokenizer(Tokenizer):
    kind = "byte"
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", errors="replace")

    def piece(self, token: int) -> str:
        return bytes([token]).decode("utf-8", errors="backslashreplace")


class CharTokenizer(Tokenizer):
    kind = "char"

    def __init__(self, chars: str):
        self.chars = chars
        self.index = {c: i for i, c in enumerate(chars)}
        self.vocab_size = len(chars)

    @classmethod
    def fit(cls, text: str) -> "CharTokenizer":
        chars = "".join(sorted(set(text)))
        if not chars:
            raise TokenizerError("the training text is empty")
        if len(chars) > MAX_CHARS:
            raise TokenizerError(f"the text has {len(chars):,} distinct characters; use the byte or bpe tokenizer")
        return cls(chars)

    def encode(self, text: str) -> list[int]:
        try:
            return [self.index[c] for c in text]
        except KeyError:
            unknown = "".join(sorted({c for c in text if c not in self.index}))[:10]
            raise TokenizerError(f"{unknown!r} never appeared in the training text, so this char tokenizer "
                                 "has no token for it") from None

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids if 0 <= i < self.vocab_size)

    def piece(self, token: int) -> str:
        return self.chars[token]

    def to_dict(self) -> dict:
        return {"kind": "char", "chars": self.chars}


def _merge(ids: list[int], pair: tuple[int, int], new: int) -> list[int]:
    out, i, n = [], 0, len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer(Tokenizer):
    kind = "bpe"

    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = [tuple(m) for m in merges]
        self.ranks = {m: i for i, m in enumerate(self.merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.vocab_size = len(self.vocab)
        self._cache: dict[str, list[int]] = {}

    @classmethod
    def train(cls, text: str, vocab_size: int) -> "BPETokenizer":
        if vocab_size < 256:
            raise TokenizerError("BPE starts from the 256 byte values, so vocab_size must be at least 256")
        if vocab_size - 256 > MAX_MERGES:
            raise TokenizerError(f"vocab_size can be at most {256 + MAX_MERGES:,} here")
        words = Counter(_SPLIT.findall(text[:BPE_FIT_CHARS]))
        seqs = [(list(w.encode("utf-8")), n) for w, n in words.items()]
        seqs = [s for s in seqs if len(s[0]) > 1]
        merges: list[tuple[int, int]] = []
        for new in range(256, vocab_size):
            pairs: Counter = Counter()
            for ids, n in seqs:
                for pair in zip(ids, ids[1:]):
                    pairs[pair] += n
            if not pairs:
                break
            best, count = max(pairs.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            if count < 2:
                break  # nothing repeats any more: further merges would only memorize
            merges.append(best)
            seqs = [(_merge(ids, best, new), n) for ids, n in seqs]
            seqs = [s for s in seqs if len(s[0]) > 1]
        return cls(merges)

    def _encode_chunk(self, chunk: str) -> list[int]:
        hit = self._cache.get(chunk)
        if hit is not None:
            return hit
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            best = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, len(self.ranks)))
            rank = self.ranks.get(best)
            if rank is None:
                break
            ids = _merge(ids, best, 256 + rank)
        if len(self._cache) < 200_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in _SPLIT.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids if 0 <= i < self.vocab_size).decode("utf-8", errors="replace")

    def piece(self, token: int) -> str:
        return self.vocab[token].decode("utf-8", errors="backslashreplace")

    def to_dict(self) -> dict:
        return {"kind": "bpe", "merges": [list(m) for m in self.merges]}

    def describe(self) -> str:
        return f"bpe, {self.vocab_size:,} tokens (256 bytes + {len(self.merges):,} learned merges)"


class HFTokenizer(Tokenizer):
    kind = "huggingface"

    def __init__(self, repo: str, tok: Any):
        self.repo, self.tok = repo, tok
        self.vocab_size = tok.get_vocab_size()
        self._digest = hashlib.sha256(tok.to_str().encode("utf-8")).hexdigest()

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids)

    def piece(self, token: int) -> str:
        return self.tok.decode([token]) or (self.tok.id_to_token(token) or "")

    def to_dict(self) -> dict:
        return {"kind": "huggingface", "repo": self.repo}

    def checkpoint_config(self) -> dict:
        return {**self.to_dict(), "sha256": self._digest}

    def describe(self) -> str:
        return f"{self.repo} tokenizer, {self.vocab_size:,} tokens"


_HF_CACHE: dict[str, HFTokenizer] = {}


def load_hf(repo: str, token: str | None = None) -> HFTokenizer:
    """Fetch a Hub model's tokenizer.json (a few MB; cached by huggingface_hub)."""
    if not REPO_RE.match(repo or ""):
        raise TokenizerError(f"{repo!r} is not a Hugging Face model id like 'HuggingFaceTB/SmolLM2-135M'")
    if repo in _HF_CACHE:
        return _HF_CACHE[repo]
    try:
        from tokenizers import Tokenizer as RustTokenizer
    except ImportError:
        raise TokenizerError("Hugging Face tokenizers need the 'tokenizers' package: pip install tokenizers") from None
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError

    try:
        path = hf_hub_download(repo, "tokenizer.json", token=token)
    except HfHubHTTPError as e:
        raise TokenizerError(f"could not fetch {repo}'s tokenizer.json: {e}") from None
    hf = HFTokenizer(repo, RustTokenizer.from_file(path))
    _HF_CACHE[repo] = hf
    return hf


def is_fitted(cfg: dict) -> bool:
    kind = cfg.get("kind")
    return (kind in ("byte", "huggingface") or (kind == "char" and "chars" in cfg)
            or (kind == "bpe" and "merges" in cfg))


def from_config(cfg: Any) -> Tokenizer:
    """Rebuild a tokenizer from its saved dict, checking every field (files can
    come from anywhere)."""
    if not isinstance(cfg, dict) or cfg.get("kind") not in KINDS:
        raise TokenizerError(f"unknown tokenizer {cfg!r}; kinds: {', '.join(KINDS)}")
    kind = cfg["kind"]
    if kind == "byte":
        return ByteTokenizer()
    if kind == "huggingface":
        return load_hf(str(cfg.get("repo")))
    if not is_fitted(cfg):
        raise TokenizerError(f"the {kind} tokenizer has not learned its vocabulary yet: fit it on a dataset "
                             "(training does this automatically)")
    if kind == "char":
        chars = cfg["chars"]
        if not isinstance(chars, str) or not chars or len(set(chars)) != len(chars) or len(chars) > MAX_CHARS:
            raise TokenizerError("the char tokenizer's character list is damaged")
        return CharTokenizer(chars)
    merges = cfg["merges"]
    ok = isinstance(merges, list) and len(merges) <= MAX_MERGES and all(
        isinstance(m, list) and len(m) == 2 and all(isinstance(v, int) and not isinstance(v, bool)
                                                    and 0 <= v < 256 + i for v in m)
        for i, m in enumerate(merges))
    if not ok:
        raise TokenizerError("the bpe tokenizer's merge list is damaged")
    return BPETokenizer([tuple(m) for m in merges])


def fit(kind: str, text: str, vocab_size: int | None = None) -> Tokenizer:
    """Learn a char or bpe vocabulary from text."""
    if kind == "char":
        return CharTokenizer.fit(text)
    if kind == "bpe":
        return BPETokenizer.train(text, vocab_size or 512)
    raise TokenizerError(f"only char and bpe tokenizers learn from text, not {kind}")


def tokens_view(tok: Tokenizer, text: str, limit: int = 400) -> list[dict]:
    """[{id, text}] for the first ``limit`` tokens of ``text``."""
    return [{"id": i, "text": tok.piece(i)} for i in tok.encode(text)[:limit]]
