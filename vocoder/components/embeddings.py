"""Mel-spectrogram input embedding (shared by the encoder and decoder)."""

from __future__ import annotations

import torch
import torch.nn as nn

from .conv import ShortConv

__all__ = ["MelInputEmbedding"]


class MelInputEmbedding(nn.Module):
    """(B, n_mels, T) log-mel -> (B, T, dim)."""

    def __init__(self, cfg):
        super().__init__()

        self.mel_embedding = nn.Linear(cfg.mel_channels, cfg.dim)

        self.conv_norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.enc_conv = ShortConv(dim=cfg.dim, kernel=cfg.conv_kernel)

    def forward(
        self,
        mel: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # (B, n_mels, T) -> (B, T, n_mels)
        x = mel.transpose(1, 2)
        if not x.is_contiguous():
            x = x.contiguous()

        x = self.mel_embedding(x)
        residual = x

        x = self.conv_norm(x)
        x = self.enc_conv(x, token_mask)

        x = residual + x
        if token_mask is not None:
            x = x * token_mask.unsqueeze(-1).to(x.dtype)
        return x
