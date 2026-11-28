"""Full neural vocoder: mel -> transformer encoder -> waveform decoder."""

from __future__ import annotations

import torch
import torch.nn as nn

from .decoder import VocoderDec
from .encoder import VocoderEnc

__all__ = ["VocoderGenerator", "build_model"]


class VocoderGenerator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.sample_rate = cfg.sample_rate
        self.upsample_total = cfg.upsample_total

        self.encoder = VocoderEnc(cfg)
        self.decoder = VocoderDec(cfg)

    def forward(
        self,
        mel: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # (B, n_mels, T) -> (B, T, dim)
        latent = self.encoder(mel, token_mask)
        # (B, n_mels, T) + latent -> (B, 1, T * hop_length)
        return self.decoder(mel, latent, token_mask)


def build_model(cfg) -> VocoderGenerator:
    return VocoderGenerator(cfg)
