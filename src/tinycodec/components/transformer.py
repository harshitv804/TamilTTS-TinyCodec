"""Transformer bottleneck blocks with RoPE, RMSNorm, SwiGLU, and LayerScale."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "RMSNorm",
    "RotaryEmbedding",
    "MultiHeadAttention",
    "SwiGLUFeedForward",
    "TransformerBlock",
    "TransformerStack",
]


class RMSNorm(nn.Module):
    """RMSNorm over the last dimension of ``(..., D)`` tensors."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(
            x.dtype
        )
        return x * rms * self.weight.to(dtype=x.dtype)


class RotaryEmbedding(nn.Module):
    """Stateless, torch.compile-friendly 1D Rotary Position Embedding (RoPE)."""

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        inv_freq = 1.0 / (
            float(theta)
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, seq_len: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device=device))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to ``q`` and ``k`` of shape ``(B, H, T, D_h)``."""
    dtype = q.dtype
    qf = q.float()
    kf = k.float()
    q_rot = qf * cos + _rotate_half(qf) * sin
    k_rot = kf * cos + _rotate_half(kf) * sin
    return q_rot.to(dtype), k_rot.to(dtype)


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention with RoPE and SDPA fast path."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.dropout = float(dropout)

        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q, k = apply_rotary_emb(q, k, cos, sin)

        drop_p = self.dropout if self.training and self.dropout > 0.0 else 0.0
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=drop_p,
            is_causal=is_causal and attn_mask is None,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.proj(out)


class SwiGLUFeedForward(nn.Module):
    """SwiGLU feed-forward network with fused gate/up projection."""

    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.dropout(F.silu(gate) * up))


class TransformerBlock(nn.Module):
    """Pre-norm RoPE + SwiGLU Transformer block with LayerScale."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
        layer_scale_init: float = 0.1,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model, eps=norm_eps)
        self.attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.gamma1 = (
            nn.Parameter(torch.full((d_model,), float(layer_scale_init)))
            if layer_scale_init > 0.0
            else None
        )

        self.norm2 = RMSNorm(d_model, eps=norm_eps)
        self.ffn = SwiGLUFeedForward(d_model, ffn_dim, dropout=dropout)
        self.gamma2 = (
            nn.Parameter(torch.full((d_model,), float(layer_scale_init)))
            if layer_scale_init > 0.0
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        seq_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.attn(
            self.norm1(x), cos, sin, attn_mask=attn_mask, is_causal=is_causal
        )
        if self.gamma1 is not None:
            h = h * self.gamma1.to(dtype=h.dtype)
        x = x + h
        if seq_mask is not None:
            x = x * seq_mask

        h = self.ffn(self.norm2(x))
        if self.gamma2 is not None:
            h = h * self.gamma2.to(dtype=h.dtype)
        x = x + h
        if seq_mask is not None:
            x = x * seq_mask
        return x


class TransformerStack(nn.Module):
    """Channel-first ``(B, C, T)`` Transformer sequence model with RoPE and masking."""

    def __init__(
        self,
        d_model: int,
        num_layers: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
        layer_scale_init: float = 0.1,
        rope_theta: float = 10000.0,
        causal: bool = False,
        sliding_window: int | None = None,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.causal = bool(causal)
        self.sliding_window = int(sliding_window) if sliding_window is not None else None
        head_dim = self.d_model // int(num_heads)

        self.rope = RotaryEmbedding(head_dim, theta=rope_theta)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=self.d_model,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                    norm_eps=norm_eps,
                    layer_scale_init=layer_scale_init,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.final_norm = (
            RMSNorm(self.d_model, eps=norm_eps) if self.num_layers > 0 else nn.Identity()
        )
        self._init_weights()

    def _init_weights(self) -> None:
        if self.num_layers == 0:
            return
        proj_std = 0.02 / math.sqrt(2 * self.num_layers)
        for layer in self.layers:
            nn.init.normal_(layer.attn.qkv.weight, std=0.02)
            nn.init.normal_(layer.attn.proj.weight, std=proj_std)
            nn.init.normal_(layer.ffn.w_gate_up.weight, std=0.02)
            nn.init.normal_(layer.ffn.w_down.weight, std=proj_std)

    def _build_attn_mask(
        self,
        seq_len: int,
        device: torch.device,
        token_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, bool]:
        if token_mask is None and self.sliding_window is None:
            return None, self.causal

        allow = torch.ones((seq_len, seq_len), device=device, dtype=torch.bool)
        if self.causal:
            allow = allow.tril()

        if self.sliding_window is not None:
            pos = torch.arange(seq_len, device=device)
            diff = pos[:, None] - pos[None, :]
            if self.causal:
                allow = allow & (diff >= 0) & (diff < self.sliding_window)
            else:
                half_left = self.sliding_window // 2
                half_right = self.sliding_window - 1 - half_left
                allow = allow & (diff >= -half_right) & (diff <= half_left)

        allow = allow.unsqueeze(0).unsqueeze(0)
        if token_mask is not None:
            key_valid = token_mask.bool()[:, None, None, :]
            # Keep diagonal unmasked so padded queries never see an all-False softmax row (NaN).
            diag = torch.eye(seq_len, device=device, dtype=torch.bool)[None, None, :, :]
            allow = (allow & key_valid) | diag

        return allow, False

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Process ``(B, C, T)`` features and return ``(B, C, T)``."""
        if self.num_layers == 0:
            if token_mask is not None:
                return x * token_mask.unsqueeze(1).to(dtype=x.dtype)
            return x

        seq_len = x.size(-1)
        h = x.transpose(1, 2).contiguous()
        seq_mask = (
            token_mask.unsqueeze(-1).to(dtype=h.dtype) if token_mask is not None else None
        )
        if seq_mask is not None:
            h = h * seq_mask

        cos, sin = self.rope(seq_len, h.device)
        attn_mask, is_causal = self._build_attn_mask(seq_len, h.device, token_mask)

        for layer in self.layers:
            h = layer(
                h,
                cos,
                sin,
                attn_mask=attn_mask,
                is_causal=is_causal,
                seq_mask=seq_mask,
            )

        h = self.final_norm(h)
        if seq_mask is not None:
            h = h * seq_mask
        return h.transpose(1, 2).contiguous()
