"""Transformer encoder block: attention -> short conv -> FFN."""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import GatedMultiHeadAttention
from .conv import ShortConv
from .ffn import SwiGLU

__all__ = ["VocoderEncoderBlock"]


class VocoderEncoderBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.attn_norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attention = GatedMultiHeadAttention(cfg)

        self.conv_norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.short_conv = ShortConv(cfg.dim, cfg.conv_kernel)

        self.ffn_norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # 1. global attention residual
        attn_out = self.attention(self.attn_norm(x), rope, token_mask)
        x = x + self.dropout(attn_out)

        # 2. short convolution residual
        conv_out = self.short_conv(self.conv_norm(x), token_mask)
        x = x + self.dropout(conv_out)

        # 3. SwiGLU residual
        ffn_out = self.ffn(self.ffn_norm(x))
        if token_mask is not None:
            ffn_out = ffn_out * token_mask.unsqueeze(-1).to(ffn_out.dtype)
        x = x + self.dropout(ffn_out)

        # keep padded positions exactly zero
        if token_mask is not None:
            x = x * token_mask.unsqueeze(-1).to(x.dtype)
        return x
