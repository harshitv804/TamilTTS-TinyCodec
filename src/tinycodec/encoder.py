"""Hybrid ConvNeXt + Transformer waveform encoder for the 12 Hz neural audio codec."""

from __future__ import annotations

import torch
import torch.nn as nn

from .components import (
    ChannelRMSNorm,
    CodecConv1d,
    ConvNeXtBlock,
    TransformerStack,
    weight_norm_convs,
    zero_conv_biases,
)
from .config import CodecConfig

__all__ = ["EncoderStage", "AudioEncoder", "TinyCodecEncoder"]


class EncoderStage(nn.Module):
    """Strided depthwise-separable downsampling followed by ConvNeXt inverted-residual blocks."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        downsample_factor: int = 2,
        downsample_kernel: int | None = None,
        block_kernel_size: int = 5,
        block_dilations: tuple[int, ...] = (1, 3),
        block_expansion: int = 4,
        norm_eps: float = 1e-6,
        layer_scale_init: float = 0.1,
        causal: bool = False,
    ):
        super().__init__()
        if downsample_factor < 2:
            raise ValueError("downsample_factor must be >= 2")
        if downsample_kernel is None:
            downsample_kernel = downsample_factor * 2
            if not causal and (downsample_kernel - downsample_factor) % 2 != 0:
                downsample_kernel += 1

        self.downsample_factor = int(downsample_factor)
        self.down_norm = ChannelRMSNorm(in_channels, eps=norm_eps)
        self.dw_down = CodecConv1d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=downsample_kernel,
            stride=self.downsample_factor,
            groups=in_channels,
            causal=causal,
        )
        self.pw_down = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
        )
        self.blocks = nn.ModuleList(
            [
                ConvNeXtBlock(
                    out_channels,
                    kernel_size=block_kernel_size,
                    dilation=d,
                    expansion=block_expansion,
                    norm_eps=norm_eps,
                    layer_scale_init=layer_scale_init,
                    causal=causal,
                )
                for d in block_dilations
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        out_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.pw_down(self.dw_down(self.down_norm(x)))
        if out_mask is not None:
            x = x * out_mask
        for block in self.blocks:
            x = block(x)
            if out_mask is not None:
                x = x * out_mask
        return x


class AudioEncoder(nn.Module):
    """Map a ``(B, 1, T * hop_length)`` waveform to ``(B, latent_dim, T)`` 12 Hz latents."""

    def __init__(self, cfg: CodecConfig):
        super().__init__()
        self.downsample_total = cfg.downsample_total
        self.bottleneck_factor = cfg.bottleneck_factor
        self.encoder_factors = tuple(int(f) for f in cfg.encoder_factors)

        self.stem = CodecConv1d(
            cfg.in_channels,
            cfg.stem_channels,
            kernel_size=cfg.stem_kernel_size,
            causal=cfg.causal,
        )

        stage_in_channels = (cfg.stem_channels, *cfg.channels[:-1])
        self.stages = nn.ModuleList(
            [
                EncoderStage(
                    in_channels=stage_in_channels[i],
                    out_channels=cfg.channels[i],
                    downsample_factor=self.encoder_factors[i],
                    downsample_kernel=cfg.downsample_kernel_sizes[i],
                    block_kernel_size=cfg.block_kernel_size,
                    block_dilations=cfg.block_dilations,
                    block_expansion=cfg.block_expansion,
                    norm_eps=cfg.norm_eps,
                    layer_scale_init=cfg.layer_scale_init,
                    causal=cfg.causal,
                )
                for i in range(len(self.encoder_factors))
            ]
        )

        self.to_transformer = (
            nn.Conv1d(cfg.channels[-1], cfg.transformer_dim, kernel_size=1)
            if cfg.channels[-1] != cfg.transformer_dim
            else nn.Identity()
        )
        self.transformer = TransformerStack(
            d_model=cfg.transformer_dim,
            num_layers=cfg.encoder_transformer_layers,
            num_heads=cfg.transformer_heads,
            ffn_dim=cfg.transformer_ffn_dim,
            dropout=cfg.transformer_dropout,
            norm_eps=cfg.norm_eps,
            layer_scale_init=cfg.transformer_layer_scale_init,
            rope_theta=cfg.rope_theta,
            causal=cfg.causal,
            sliding_window=cfg.sliding_window,
        )

        self.post_norm = ChannelRMSNorm(cfg.transformer_dim, eps=cfg.norm_eps)
        if self.bottleneck_factor > 1:
            self.bottleneck_down = CodecConv1d(
                cfg.transformer_dim,
                cfg.latent_dim,
                kernel_size=cfg.bottleneck_down_kernel,
                stride=self.bottleneck_factor,
                causal=cfg.causal,
            )
        else:
            self.bottleneck_down = CodecConv1d(
                cfg.transformer_dim,
                cfg.latent_dim,
                kernel_size=cfg.latent_kernel_size,
                causal=cfg.causal,
            )
        self.final_norm = ChannelRMSNorm(cfg.latent_dim, eps=cfg.norm_eps)

        # Cumulative stride relative to 12 Hz bottleneck after stem and each conv stage.
        strides_from_bottleneck: list[int] = [self.downsample_total]
        cur = self.downsample_total
        for f in self.encoder_factors:
            cur //= f
            strides_from_bottleneck.append(cur)
        self._stage_strides = tuple(strides_from_bottleneck)

        zero_conv_biases(self)
        if cfg.weight_norm:
            weight_norm_convs(self)

    def forward(
        self,
        wav: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if wav.dim() == 2:
            wav = wav.unsqueeze(1)
        elif wav.dim() != 3:
            raise ValueError(f"expected (B, 1, N) or (B, N), got {tuple(wav.shape)}")

        if wav.size(-1) % self.downsample_total != 0:
            raise ValueError(
                f"waveform length {wav.size(-1)} must be divisible by downsample_total "
                f"{self.downsample_total}"
            )

        stage_masks: list[torch.Tensor | None] = []
        transformer_mask: torch.Tensor | None = None
        bottleneck_mask: torch.Tensor | None = None

        if token_mask is not None:
            for s in self._stage_strides:
                m = token_mask.repeat_interleave(s, dim=1) if s > 1 else token_mask
                stage_masks.append(m.unsqueeze(1).to(wav.dtype))
            transformer_mask = (
                token_mask.repeat_interleave(self.bottleneck_factor, dim=1)
                if self.bottleneck_factor > 1
                else token_mask
            )
            bottleneck_mask = token_mask.unsqueeze(1).to(wav.dtype)
            wav = wav * stage_masks[0]
        else:
            stage_masks = [None] * len(self._stage_strides)

        x = self.stem(wav)
        if stage_masks[0] is not None:
            x = x * stage_masks[0]

        for i, stage in enumerate(self.stages):
            x = stage(x, out_mask=stage_masks[i + 1])

        x = self.to_transformer(x)
        if stage_masks[-1] is not None:
            x = x * stage_masks[-1]

        x = self.transformer(x, token_mask=transformer_mask)
        x = self.final_norm(self.bottleneck_down(self.post_norm(x)))
        if bottleneck_mask is not None:
            x = x * bottleneck_mask
        return x


TinyCodecEncoder = AudioEncoder
