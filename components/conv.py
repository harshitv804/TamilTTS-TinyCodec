"""Depthwise temporal convolution used inside encoder blocks."""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["ShortConv"]


class ShortConv(nn.Module):
    """Depthwise conv1d + pointwise projection over (B, T, C) features."""

    def __init__(self, dim: int, kernel: int = 5):
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError("kernel must be odd to preserve the sequence length")
        self.kernel = kernel
        self.dw_conv = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=kernel,
            padding=kernel // 2,
            groups=dim,
        )
        self.pw_proj = nn.Linear(dim, dim)

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: (B, T, C)
        if token_mask is not None:
            x = x * token_mask.unsqueeze(-1).to(x.dtype)

        x = x.transpose(1, 2).contiguous()   # (B, C, T)
        x = self.dw_conv(x)
        x = x.transpose(1, 2).contiguous()   # (B, T, C)
        x = self.pw_proj(x)

        if token_mask is not None:
            x = x * token_mask.unsqueeze(-1).to(x.dtype)
        return x
