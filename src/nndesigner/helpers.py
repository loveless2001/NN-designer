"""Custom modules for layers PyTorch has no built-in class for.

The source of each class is copied verbatim into exported code
(see ``codegen.py``), so these must only use ``torch``, ``nn`` and ``F``.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEmbedding(nn.Module):
    """Learned position vectors added to a [batch, seq, dim] input (GPT-2 style)."""

    def __init__(self, max_len, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(max_len, dim) * 0.02)

    def forward(self, x):
        return x + self.weight[: x.shape[1]]


class SelfAttention(nn.Module):
    """Multi-head self-attention with optional causal mask, grouped-query
    attention (n_kv_heads < n_heads) and rotary position embeddings (RoPE)."""

    def __init__(self, dim, n_heads, n_kv_heads=None, head_dim=None, causal=True,
                 qkv_bias=False, out_bias=False, rope=False, rope_theta=10000.0, dropout=0.0):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        self.head_dim = head_dim or dim // n_heads
        self.causal = causal
        self.rope = rope
        self.rope_theta = rope_theta
        self.dropout = dropout
        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=out_bias)

    def _rotate(self, x):
        # x: [batch, heads, seq, head_dim]
        seq, half = x.shape[2], self.head_dim // 2
        freqs = 1.0 / (self.rope_theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
        angles = torch.outer(torch.arange(seq, device=x.device, dtype=torch.float32), freqs)
        cos = torch.cat([angles.cos(), angles.cos()], dim=-1).to(x.dtype)
        sin = torch.cat([angles.sin(), angles.sin()], dim=-1).to(x.dtype)
        x1, x2 = x[..., :half], x[..., half:]
        return x * cos + torch.cat([-x2, x1], dim=-1) * sin

    def forward(self, x):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.rope:
            q, k = self._rotate(q), self._rotate(k)
        if self.n_kv_heads != self.n_heads:
            repeat = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=self.causal, dropout_p=self.dropout if self.training else 0.0
        )
        return self.o_proj(out.transpose(1, 2).reshape(b, t, self.n_heads * self.head_dim))


HELPER_CLASSES = {"PositionalEmbedding": PositionalEmbedding, "SelfAttention": SelfAttention}
