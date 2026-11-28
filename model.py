"""Full LLG vocoder: mel -> transformer encoder -> waveform decoder."""

from __future__ import annotations

import torch
import torch.nn as nn

from .decoder import LLGWaveformDecoder
from .encoder import LLGTransformerEncoder

__all__ = ["LLGGenerator", "build_model"]


class LLGGenerator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.sample_rate = cfg.sample_rate
        self.upsample_total = cfg.upsample_total

        self.encoder = LLGTransformerEncoder(cfg)
        self.decoder = LLGWaveformDecoder(cfg)

    def forward(
        self,
        mel: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # (B, n_mels, T) -> (B, T, dim)
        latent = self.encoder(mel, token_mask)
        # (B, n_mels, T) + latent -> (B, 1, T * hop_length)
        return self.decoder(mel, latent, token_mask)


def build_model(cfg) -> LLGGenerator:
    return LLGGenerator(cfg)
