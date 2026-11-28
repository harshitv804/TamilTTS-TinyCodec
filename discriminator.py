"""Discriminators for adversarial vocoder training."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import weight_norm

__all__ = [
    "PeriodDiscriminator",
    "MultiPeriodDiscriminator",
    "ComplexSTFTDiscriminator",
    "MultiResolutionDiscriminator",
    "CombinedDiscriminator",
    "DEFAULT_PERIODS",
    "DEFAULT_STFT_RESOLUTIONS",
]

# HiFi-GAN periods: mostly coprime, so the residual periodic patterns the
# waveform does not share at every stride get exposed.
DEFAULT_PERIODS = (2, 3, 5, 7, 11)

# (n_fft, hop_length, win_length) - the same spans as the reconstruction STFT,
# kept as a separate list because discriminators want a coarser time axis than
# the loss does.
DEFAULT_STFT_RESOLUTIONS = (
    (1024, 256, 1024),
    (2048, 512, 2048),
    (512, 128, 512),
)


def _weight_norm_convs(module: nn.Module) -> None:
    """Apply weight normalization to every conv in ``module``."""
    convs = [m for m in module.modules() if isinstance(m, nn.Conv2d)]
    for conv in convs:
        if not parametrize.is_parametrized(conv):
            weight_norm(conv)


def _as_flat_waveform(x: torch.Tensor) -> torch.Tensor:
    """(B, 1, T) or (B, T) -> (B, T)."""
    if x.dim() == 3:
        if x.size(1) != 1:
            raise ValueError(f"expected mono waveform, got {x.size(1)} channels")
        x = x.squeeze(1)
    if x.dim() != 2:
        raise ValueError(f"expected (batch, time), got shape {tuple(x.shape)}")
    return x


class PeriodDiscriminator(nn.Module):
    """Waveform reshaped to ``period`` interleaved rows, then 2D convolutions."""

    def __init__(
        self,
        period: int,
        channels: tuple[int, ...] = (1, 32, 128, 512, 1024),
        kernel_size: int = 5,
        stride: int = 3,
        negative_slope: float = 0.1,
    ):
        super().__init__()
        if period < 2:
            raise ValueError("period must be >= 2")
        if len(channels) < 2:
            raise ValueError("channels must list input and at least one output width")
        self.period = int(period)
        self.negative_slope = float(negative_slope)

        self.convs = nn.ModuleList(
            [
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=(kernel_size, 1),
                    stride=(stride, 1),
                    padding=(kernel_size // 2, 0),
                )
                for in_channels, out_channels in zip(channels, channels[1:])
            ]
        )
        self.conv_post = nn.Conv2d(
            channels[-1], 1, kernel_size=(kernel_size, 1), stride=1,
            padding=(kernel_size // 2, 0),
        )
        _weight_norm_convs(self)

    def forward(
        self, waveform: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = _as_flat_waveform(waveform)
        rows = x.size(1) // self.period
        if rows < 1:
            raise ValueError(
                f"waveform of {x.size(1)} samples is shorter than the period "
                f"{self.period}"
            )
        # (B, T) -> (B, 1, T // period, period)
        x = x[:, : rows * self.period].reshape(
            x.size(0), 1, rows, self.period
        )

        features: list[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), self.negative_slope)
            features.append(x)
        score = self.conv_post(x)
        return score.flatten(1), features


class MultiPeriodDiscriminator(nn.Module):
    """One :class:`PeriodDiscriminator` per entry of ``periods``."""

    def __init__(self, periods: tuple[int, ...] = DEFAULT_PERIODS):
        super().__init__()
        if not periods:
            raise ValueError("periods must not be empty")
        self.periods = tuple(int(p) for p in periods)
        self.discriminators = nn.ModuleList(
            [PeriodDiscriminator(p) for p in self.periods]
        )

    def forward(
        self, waveform: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        scores: list[torch.Tensor] = []
        features: list[list[torch.Tensor]] = []
        for discriminator in self.discriminators:
            score, feature = discriminator(waveform)
            scores.append(score)
            features.append(feature)
        return scores, features


class ComplexSTFTDiscriminator(nn.Module):
    """Complex STFT with real/imaginary as 2 channels, judged by 2D convolutions."""

    def __init__(
        self,
        n_fft: int,
        hop_length: int,
        win_length: int | None = None,
        channels: tuple[int, ...] = (2, 32, 64, 128, 256),
        strides: tuple[int, ...] = (2, 2, 2, 2),
        kernel_size: int = 3,
        negative_slope: float = 0.1,
    ):
        super().__init__()
        win_length = n_fft if win_length is None else int(win_length)
        if n_fft <= 0 or n_fft % 2 != 0:
            raise ValueError("n_fft must be positive and even")
        if hop_length <= 0:
            raise ValueError("hop_length must be positive")
        if not 0 < win_length <= n_fft:
            raise ValueError("win_length must be in (0, n_fft]")
        if len(strides) != len(channels) - 1:
            raise ValueError("strides must have one entry per conv layer")

        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.win_length = win_length
        self.negative_slope = float(negative_slope)

        self.register_buffer(
            "window", torch.hann_window(win_length), persistent=False
        )
        self.convs = nn.ModuleList(
            [
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=kernel_size // 2,
                )
                for in_channels, out_channels, stride in zip(
                    channels, channels[1:], strides
                )
            ]
        )
        self.conv_post = nn.Conv2d(
            channels[-1], 1, kernel_size=kernel_size, stride=1,
            padding=kernel_size // 2,
        )
        _weight_norm_convs(self)

    def complex_spectrogram(self, waveform: torch.Tensor) -> torch.Tensor:
        """(B, 2, F, T): real and imaginary parts as channels."""
        x = _as_flat_waveform(waveform)
        if x.size(-1) < self.n_fft:
            x = F.pad(x, (0, self.n_fft - x.size(-1)))
        spectrum = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=False,
            pad_mode="constant",
            return_complex=True,
        )
        # (B, F, T, 2) -> (B, 2, F, T)
        return torch.view_as_real(spectrum).permute(0, 3, 1, 2)

    def forward(
        self, waveform: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.complex_spectrogram(waveform)
        # The STFT is precision sensitive; keep it and its convolutions in
        # fp32 even under autocast.
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            features: list[torch.Tensor] = []
            for conv in self.convs:
                x = F.leaky_relu(conv(x), self.negative_slope)
                features.append(x)
            score = self.conv_post(x)
        return score.flatten(1), features


class MultiResolutionDiscriminator(nn.Module):
    """One :class:`ComplexSTFTDiscriminator` per (n_fft, hop, win) resolution."""

    def __init__(
        self,
        resolutions: tuple[tuple[int, int, int], ...] = DEFAULT_STFT_RESOLUTIONS,
    ):
        super().__init__()
        if not resolutions:
            raise ValueError("resolutions must not be empty")
        self.resolutions = tuple(
            (int(n_fft), int(hop), int(win)) for n_fft, hop, win in resolutions
        )
        self.discriminators = nn.ModuleList(
            [
                ComplexSTFTDiscriminator(n_fft, hop, win)
                for n_fft, hop, win in self.resolutions
            ]
        )

    def forward(
        self, waveform: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        scores: list[torch.Tensor] = []
        features: list[list[torch.Tensor]] = []
        for discriminator in self.discriminators:
            score, feature = discriminator(waveform)
            scores.append(score)
            features.append(feature)
        return scores, features


class CombinedDiscriminator(nn.Module):
    """Period and multi-resolution discriminators behind one forward call."""

    def __init__(
        self,
        periods: tuple[int, ...] = DEFAULT_PERIODS,
        stft_resolutions: tuple[tuple[int, int, int], ...] = DEFAULT_STFT_RESOLUTIONS,
    ):
        super().__init__()
        self.multi_period = MultiPeriodDiscriminator(periods)
        self.multi_resolution = MultiResolutionDiscriminator(stft_resolutions)

    def forward(
        self, waveform: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        period_scores, period_features = self.multi_period(waveform)
        stft_scores, stft_features = self.multi_resolution(waveform)
        return (
            [*period_scores, *stft_scores],
            [*period_features, *stft_features],
        )
