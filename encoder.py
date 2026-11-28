"""Bidirectional transformer encoder over log-mel frames."""

from __future__ import annotations

import torch
import torch.nn as nn

from .components import LLGEncoderBlock, MelInputEmbedding, RotaryEmbedding

__all__ = ["LLGTransformerEncoder"]


class LLGTransformerEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.input_embedding = MelInputEmbedding(cfg)

        self.layers = nn.ModuleList([LLGEncoderBlock(cfg) for _ in range(cfg.num_layers)])

        self.final_norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)

        self.rope = RotaryEmbedding(
            cfg.head_dim,
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rope_theta,
        )

    def forward(
        self,
        mel: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # mel: (B, n_mels, T), token_mask: (B, T) bool (True = valid)
        x = self.input_embedding(mel, token_mask)
        rope = self.rope(x.size(1))

        for layer in self.layers:
            x = layer(x, rope, token_mask)

        x = self.final_norm(x)
        if token_mask is not None:
            x = x * token_mask.unsqueeze(-1).to(x.dtype)
        return x   # (B, T, dim)
