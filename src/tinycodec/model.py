"""TamilTTS-TinyCodec: full 12 Hz Transformer + ConvNeXt + RVQ neural audio codec."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CodecConfig
from .decoder import AudioDecoder
from .encoder import AudioEncoder
from .quantizer import ResidualVectorQuantizer

__all__ = ["CodecOutput", "AudioCodec", "TinyCodec", "build_model"]


@dataclass
class CodecOutput:
    wav: torch.Tensor
    codes: torch.Tensor
    quantized: torch.Tensor
    continuous: torch.Tensor
    vq_loss: torch.Tensor
    commitment_loss: torch.Tensor
    codebook_loss: torch.Tensor
    # Per-sample active RVQ stages under quantizer dropout (``None`` = all).
    n_active: torch.Tensor | None = None


class AudioCodec(nn.Module):
    """12 Hz Transformer + ConvNeXt neural audio codec with Residual Vector Quantization."""

    def __init__(self, cfg: CodecConfig):
        super().__init__()
        self.cfg = cfg
        self.sample_rate = cfg.sample_rate
        self.hop_length = cfg.hop_length
        self.upsample_total = cfg.upsample_total
        self.n_codebooks = cfg.n_codebooks
        self.codebook_size = cfg.codebook_size

        self.encoder = AudioEncoder(cfg)
        self.quantizer = ResidualVectorQuantizer(cfg)
        self.decoder = AudioDecoder(cfg)

    def forward(
        self,
        wav: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        n_codebooks: int | None = None,
    ) -> CodecOutput:
        z = self.encoder(wav, token_mask=token_mask)
        q = self.quantizer(z, token_mask=token_mask, n_codebooks=n_codebooks)
        wav_hat = self.decoder(q.quantized, token_mask=token_mask)
        return CodecOutput(
            wav=wav_hat,
            codes=q.codes,
            quantized=q.quantized,
            continuous=z,
            vq_loss=q.vq_loss,
            commitment_loss=q.commitment_loss,
            codebook_loss=q.codebook_loss,
            n_active=q.n_active,
        )

    @torch.no_grad()
    def encode(
        self,
        wav: torch.Tensor,
        n_codebooks: int | None = None,
    ) -> torch.Tensor:
        """Encode waveform ``(B, 1, N)`` or ``(B, N)`` into discrete RVQ codes ``(B, K, T)``."""
        if wav.dim() == 1:
            wav = wav.unsqueeze(0).unsqueeze(0)
        elif wav.dim() == 2:
            wav = wav.unsqueeze(1)
        elif wav.dim() != 3:
            raise ValueError(f"expected 1D, 2D or 3D waveform, got {tuple(wav.shape)}")

        rem = wav.size(-1) % self.hop_length
        if rem != 0:
            wav = F.pad(wav, (0, self.hop_length - rem))

        z = self.encoder(wav)
        # ``encode`` must be deterministic, so pass an explicit stage count.
        # That keeps the training-mode quantizer dropout path unreachable.
        limit = self.n_codebooks if n_codebooks is None else int(n_codebooks)
        return self.quantizer(z, n_codebooks=limit).codes

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Decode discrete RVQ codes ``(B, K, T)`` into waveform ``(B, 1, T * hop_length)``."""
        z_q = self.quantizer.decode_codes(codes)
        return self.decoder(z_q)


TinyCodec = AudioCodec


def build_model(cfg: CodecConfig) -> AudioCodec:
    return AudioCodec(cfg)
