"""HiFi-GAN style waveform decoder with a mel stem and latent conditioning."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import weight_norm

from .components import MelInputEmbedding

__all__ = ["ResBlock", "DecoderStage", "LLGWaveformDecoder"]


def _weight_norm_convs(module: nn.Module) -> None:
    """Apply HiFi-GAN style weight normalization to every conv in ``module``."""
    convs = [
        m
        for m in module.modules()
        if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d))
        and not parametrize.is_parametrized(m)
    ]
    for conv in convs:
        weight_norm(conv)


class ResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1, kernel_size: int = 3):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("resblock kernel_size must be odd to preserve length")
        # Gated convolutions: project to 2*channels, split into value & gate.
        # Padding is chosen so both convolutions leave the length unchanged:
        # dilated receptive field is dilation * (k - 1) + 1, so pad half of it.
        self.conv1 = nn.Conv1d(
            channels, 2 * channels, kernel_size,
            padding=dilation * (kernel_size - 1) // 2, dilation=dilation,
        )
        self.conv2 = nn.Conv1d(
            channels, 2 * channels, kernel_size, padding=(kernel_size - 1) // 2,
        )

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

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        upsample_factor: int = 4,
        upsample_kernel: int | None = None,
        resblock_kernels: tuple[int, ...] = (3, 3, 3),
    ):
        super().__init__()
        if upsample_factor < 2 or upsample_factor % 2 != 0:
            raise ValueError("upsample_factor must be even and >= 2")
        if upsample_kernel is None:
            upsample_kernel = upsample_factor * 2

        # ConvTranspose1d output length is
        #   (L - 1) * f - 2 * padding + k
        # so padding = (k - f) // 2 gives exactly L * f when (k - f) is even.
        padding = (upsample_kernel - upsample_factor) // 2
        if upsample_kernel < upsample_factor or 2 * padding != upsample_kernel - upsample_factor:
            raise ValueError(
                "upsample_kernel must be >= upsample_factor and differ by an even number"
            )

        self.upsample = nn.ConvTranspose1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=upsample_kernel,
            stride=upsample_factor,
            padding=padding,
        )

        self.res_blocks = nn.ModuleList(
            [
                ResBlock(out_channels, dilation=1 + 2 * i, kernel_size=k)
                for i, k in enumerate(resblock_kernels)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)

        outputs = [block(x) for block in self.res_blocks]
        x = sum(outputs) / len(outputs)
        return x


class LLGWaveformDecoder(nn.Module):
    """(B, n_mels, T) mel + (B, T, dim) latent -> (B, 1, T * hop_length)."""

    def __init__(self, cfg):
        super().__init__()

        self.sample_rate = cfg.sample_rate
        self.upsample_total = cfg.upsample_total

        # mel stem (same block as the encoder input)
        self.mel_stem = MelInputEmbedding(cfg)

        # latent branch: a single projection into the mel-stem space. The
        # encoder output is already normalized by ``final_norm``, so a second
        # RMSNorm here would only re-normalize an already unit-RMS vector.
        self.latent_proj = nn.Linear(cfg.dim, cfg.dim)

        # Normalize and activate *after* the two streams are added, where their
        # scales diverge. Keeps the mix at unit RMS for the upsampling stack.
        self.pre_norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)

        channels = cfg.decoder_channels
        self.upsample_factors = tuple(int(f) for f in cfg.decoder_factors)
        self.upsample_kernels = tuple(int(k) for k in cfg.upsample_kernel_sizes)
        self.resblock_kernels = tuple(int(k) for k in cfg.resblock_kernel_sizes)
        self.input_proj = nn.Conv1d(cfg.dim, channels[0], kernel_size=7, padding=3)

        self.stages = nn.ModuleList(
            [
                DecoderStage(
                    channels[i], channels[i + 1], self.upsample_factors[i],
                    self.upsample_kernels[i], self.resblock_kernels,
                )
                for i in range(len(self.upsample_factors))
            ]
        )

        # Linear output: no Tanh. Squashing the waveform compresses peaks and
        # softens exactly the transients the adversarial loss is trying to
        # sharpen; HiFi-GAN's final layer is a plain conv too.
        self.waveform_head = nn.Sequential(
            nn.SiLU(),
            nn.Conv1d(channels[-1], 1, kernel_size=7, padding=3),
        )

        if cfg.weight_norm:
            _weight_norm_convs(self)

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

        x = self.mel_stem(mel, token_mask) + self.latent_proj(latent)

        # Normalize + activate the merged stream. Padded positions can pick up
        # the projection bias here, so re-mask afterwards.
        x = F.silu(self.pre_norm(x))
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
