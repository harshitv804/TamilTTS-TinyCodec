"""HiFi-GAN style waveform decoder with a mel stem and latent fusion."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .components import MelInputEmbedding

__all__ = ["ResBlock", "DecoderStage", "LLGWaveformDecoder"]


class ResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        # Gated convolutions: project to 2*channels, split into value & gate.
        self.conv1 = nn.Conv1d(channels, 2 * channels, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, 2 * channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.silu(x)
        h = self.conv1(x)
        a, b = h.chunk(2, dim=1)
        x = a * torch.sigmoid(b)
        x = F.silu(x)
        h = self.conv2(x)
        a, b = h.chunk(2, dim=1)
        x = a * torch.sigmoid(b)
        return x + residual


class DecoderStage(nn.Module):
    """Transposed-conv upsampling followed by multi-dilation residual blocks."""

    def __init__(self, in_channels: int, out_channels: int, upsample_factor: int = 4):
        super().__init__()
        if upsample_factor < 2 or upsample_factor % 2 != 0:
            raise ValueError("upsample_factor must be even and >= 2")

        self.upsample = nn.ConvTranspose1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=upsample_factor * 2,
            stride=upsample_factor,
            padding=upsample_factor // 2,
        )

        self.res_blocks = nn.ModuleList(
            [
                ResBlock(out_channels, dilation=1),
                ResBlock(out_channels, dilation=3),
                ResBlock(out_channels, dilation=5),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)

        outputs = [block(x) for block in self.res_blocks]
        x = sum(outputs) / len(outputs)
        return x


class LLGWaveformDecoder(nn.Module):
    """(B, n_mels, T) mel + (B, T, dim) latent -> (B, 1, T * hop_length).

    Both inputs are required: the encoder latent is the decoder's conditioning
    signal and is always produced by :class:`LLGGenerator`. The mel skip and
    the latent are combined as ``SiLU(RMSNorm(mel_feat + latent_proj(latent)))``
    so the decoder can mix the two streams non-additively before the
    transposed-conv upsampling stack.
    """

    def __init__(self, cfg):
        super().__init__()

        self.sample_rate = cfg.sample_rate
        self.upsample_total = cfg.upsample_total

        # mel stem (same block as the encoder input)
        self.mel_stem = MelInputEmbedding(cfg)

        # latent branch: norm -> projection, added residually to the mel skip
        self.latent_branch = nn.Sequential(
            nn.RMSNorm(cfg.dim, eps=cfg.norm_eps),
            nn.Linear(cfg.dim, cfg.dim),
        )

        # nonlinear fusion of the mel skip and the latent before the bridge.
        # The norm keeps both branches at a comparable scale; the activation
        # lets the decoder combine them non-additively.
        self.fuse = nn.Sequential(
            nn.RMSNorm(cfg.dim, eps=cfg.norm_eps),
            nn.SiLU(),
        )

        channels = cfg.decoder_channels
        self.input_proj = nn.Conv1d(cfg.dim, channels[0], kernel_size=7, padding=3)

        self.stages = nn.ModuleList(
            [
                DecoderStage(channels[i], channels[i + 1], cfg.decoder_factors[i])
                for i in range(len(cfg.decoder_factors))
            ]
        )

        self.waveform_head = nn.Sequential(
            nn.SiLU(),
            nn.Conv1d(channels[-1], 1, kernel_size=7, padding=3),
            nn.Tanh(),
        )

    def forward(
        self,
        mel: torch.Tensor,
        latent: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if latent is None:
            raise ValueError(
                "the decoder requires the encoder latent; call "
                "LLGGenerator(mel, mask) or pass encoder(mel, mask) explicitly"
            )
        if latent.shape[:2] != (mel.size(0), mel.size(2)):
            raise ValueError(
                "latent must be (B, T, dim) matching mel (B, n_mels, T); got "
                f"latent={tuple(latent.shape)} and mel={tuple(mel.shape)}"
            )

        x = self.mel_stem(mel, token_mask)
        x = x + self.latent_branch(latent)

        # Nonlinear fusion: normalize the mixed stream, then activate. Padded
        # positions can pick up the projection bias here, so re-mask afterwards.
        x = self.fuse(x)
        if token_mask is not None:
            x = x * token_mask.unsqueeze(-1).to(x.dtype)

        x = x.transpose(1, 2).contiguous()   # (B, dim, T)
        x = self.input_proj(x)

        for stage in self.stages:
            x = stage(x)

        wav = self.waveform_head(x)          # (B, 1, T * upsample_total)

        # Force padded frames (and the samples they generate) to exact zeros so
        # that masked losses are clean and batched inference can be concatenated.
        if token_mask is not None:
            m = token_mask.to(wav.dtype).repeat_interleave(self.upsample_total, dim=1)
            m = m.unsqueeze(1)
            if m.size(-1) < wav.size(-1):
                m = F.pad(m, (0, wav.size(-1) - m.size(-1)))
            wav = wav * m[..., : wav.size(-1)]

        return wav
