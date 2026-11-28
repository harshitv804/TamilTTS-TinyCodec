"""Gated multi-head self-attention with RoPE and padding masks."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import apply_rope

__all__ = ["GatedMultiHeadAttention"]


class GatedMultiHeadAttention(nn.Module):
    """Bidirectional attention. ``token_mask`` is True for real tokens."""

    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.dim = cfg.dim
        assert self.dim == self.n_heads * self.head_dim

        self.q_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.gate_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.o_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)

        self.q_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.norm_eps) if cfg.qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.norm_eps) if cfg.qk_norm else nn.Identity()

        self.attn_dropout = float(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, C = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # QK normalization then rotary embeddings.
        q = self.q_norm(q)
        k = self.k_norm(k)
        cos, sin = rope
        q, k = apply_rope(q, k, cos, sin)

        # SDPA boolean masks use True = "attend".
        attn_mask = None
        if token_mask is not None:
            if token_mask.all():
                attn_mask = None
            else:
                attn_mask = token_mask[:, None, None, :]

        dropout_p = self.attn_dropout if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=False,
        )

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, C)

        gate = torch.sigmoid(self.gate_proj(x))
        out = self.o_proj(attn_out * gate)

        if token_mask is not None:
            out = out * token_mask.unsqueeze(-1).to(out.dtype)
        return out
