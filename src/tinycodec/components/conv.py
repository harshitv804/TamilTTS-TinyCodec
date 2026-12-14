"""Convolutional residual blocks, causal-aware convolutions, and normalization utilities."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import weight_norm

__all__ = [
    "weight_norm_convs",
    "zero_conv_biases",
    "ChannelRMSNorm",
    "CodecConv1d",
    "CodecConvTranspose1d",
    "ConvNeXtBlock",
]


def weight_norm_convs(module: nn.Module) -> None:
    """Apply weight normalization to every Conv1d / ConvTranspose1d in ``module``."""
    convs = [
        m
        for m in module.modules()
        if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d))
        and not parametrize.is_parametrized(m)
    ]
    for conv in convs:
        weight_norm(conv)


def zero_conv_biases(module: nn.Module) -> None:
    """Zero-initialize biases of Conv1d / ConvTranspose1d layers to avoid DC drift."""
    for m in module.modules():
        if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)) and m.bias is not None:
            nn.init.zeros_(m.bias)


class ChannelRMSNorm(nn.Module):
    """RMSNorm over channel dimension for ``(B, C, T)`` tensors."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=1, keepdim=True) + self.eps).to(
            x.dtype
        )
        return x * rms * self.weight[None, :, None].to(dtype=x.dtype)


class CodecConv1d(nn.Module):
    """1D convolution supporting symmetric (non-causal) and left-only (causal) padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        causal: bool = False,
    ):
        super().__init__()
        self.causal = bool(causal)
        eff_kernel = (int(kernel_size) - 1) * int(dilation) + 1
        total_pad = eff_kernel - int(stride)
        if total_pad < 0:
            raise ValueError(
                f"effective kernel ({eff_kernel}) must be >= stride ({stride})"
            )
        if not self.causal and total_pad % 2 != 0:
            raise ValueError(
                f"non-causal Conv1d requires (eff_kernel - stride) to be even. "
                f"Got kernel={kernel_size}, dilation={dilation}, stride={stride}"
            )
        self.left_pad = total_pad if self.causal else 0
        conv_pad = 0 if self.causal else total_pad // 2
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=conv_pad,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.causal and self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class CodecConvTranspose1d(nn.Module):
    """Transposed 1D convolution supporting symmetric and causal upsampling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        bias: bool = True,
        causal: bool = False,
    ):
        super().__init__()
        self.causal = bool(causal)
        self.stride = int(stride)
        total_pad = int(kernel_size) - self.stride
        if total_pad < 0:
            raise ValueError(
                f"kernel_size ({kernel_size}) must be >= stride ({stride})"
            )
        if not self.causal and total_pad % 2 != 0:
            raise ValueError(
                f"non-causal ConvTranspose1d requires (kernel_size - stride) to be even. "
                f"Got kernel={kernel_size}, stride={stride}"
            )
        self.trim_right = total_pad if self.causal else 0
        conv_pad = 0 if self.causal else total_pad // 2
        self.conv = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=self.stride,
            padding=conv_pad,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if self.causal and self.trim_right > 0:
            y = y[..., : -self.trim_right]
        return y


class ConvNeXtBlock(nn.Module):
    """Depthwise-separable 1D ConvNeXt inverted-residual block (SiLU, RMSNorm)."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        dilation: int = 1,
        expansion: int = 4,
        norm_eps: float = 1e-6,
        layer_scale_init: float = 0.1,
        causal: bool = False,
    ):
        super().__init__()
        if kernel_size % 2 == 0 or kernel_size < 1:
            raise ValueError("ConvNeXtBlock kernel_size must be positive and odd")
        if dilation < 1:
            raise ValueError("dilation must be >= 1")
        if expansion < 1:
            raise ValueError("expansion must be >= 1")

        hidden = int(channels) * int(expansion)
        self.dwconv = CodecConv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=channels,
            causal=causal,
        )
        self.norm = ChannelRMSNorm(channels, eps=norm_eps)
        self.pwconv1 = nn.Conv1d(channels, hidden, kernel_size=1)
        self.pwconv2 = nn.Conv1d(hidden, channels, kernel_size=1)
        self.gamma = (
            nn.Parameter(torch.full((channels,), float(layer_scale_init)))
            if layer_scale_init > 0.0
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dwconv(x))
        h = self.pwconv2(F.silu(self.pwconv1(h)))
        if self.gamma is not None:
            h = h * self.gamma[None, :, None].to(dtype=h.dtype)
        return x + h
