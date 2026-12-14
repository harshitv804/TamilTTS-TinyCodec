"""Hybrid Transformer + ConvNeXt waveform decoder for the 12 Hz neural audio codec."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .components import (
    ChannelRMSNorm,
    CodecConv1d,
    CodecConvTranspose1d,
    ConvNeXtBlock,
    TransformerStack,
    weight_norm_convs,
    zero_conv_biases,
)
from .config import CodecConfig

__all__ = ["DecoderStage", "AudioDecoder", "TinyCodecDecoder"]


class DecoderStage(nn.Module):
    """Transposed-conv + DWConv upsampling followed by ConvNeXt inverted-residual blocks."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        upsample_factor: int = 4,
        upsample_kernel: int | None = None,
        dw_kernel_size: int = 7,
        block_kernel_size: int = 5,
        block_dilations: tuple[int, ...] = (1, 3),
        block_expansion: int = 4,
        norm_eps: float = 1e-6,
        layer_scale_init: float = 0.1,
        causal: bool = False,
    ):
        super().__init__()
        if upsample_factor < 2:
            raise ValueError("upsample_factor must be >= 2")
        if upsample_kernel is None:
            upsample_kernel = upsample_factor * 3
            if not causal and (upsample_kernel - upsample_factor) % 2 != 0:
                upsample_kernel += 1
        if dw_kernel_size < 1 or dw_kernel_size % 2 == 0:
            raise ValueError("dw_kernel_size must be positive and odd")

        self.upsample_factor = int(upsample_factor)
        self.up_norm = ChannelRMSNorm(in_channels, eps=norm_eps)
        self.upsample = CodecConvTranspose1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=upsample_kernel,
            stride=self.upsample_factor,
            causal=causal,
        )
        self.up_dwconv = CodecConv1d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=dw_kernel_size,
            groups=out_channels,
            causal=causal,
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
        x = self.up_dwconv(self.upsample(self.up_norm(x)))
        if out_mask is not None:
            x = x * out_mask
        for block in self.blocks:
            x = block(x)
            if out_mask is not None:
                x = x * out_mask
        return x


class AudioDecoder(nn.Module):
    """Map ``(B, latent_dim, T)`` 12 Hz quantized latents to a ``(B, 1, T * hop_length)`` waveform."""

    def __init__(self, cfg: CodecConfig):
        super().__init__()
        self.sample_rate = cfg.sample_rate
        self.upsample_total = cfg.upsample_total
        self.bottleneck_factor = cfg.bottleneck_factor
        self.upsample_factors = tuple(int(f) for f in cfg.decoder_factors)

        dec_channels = tuple(reversed((cfg.stem_channels, *cfg.channels)))

        self.input_proj = CodecConv1d(
            cfg.latent_dim,
            cfg.transformer_dim,
            kernel_size=cfg.latent_kernel_size,
            causal=cfg.causal,
        )
        if self.bottleneck_factor > 1:
            self.bottleneck_up_norm = ChannelRMSNorm(
                cfg.transformer_dim, eps=cfg.norm_eps
            )
            self.bottleneck_up = CodecConvTranspose1d(
                cfg.transformer_dim,
                cfg.transformer_dim,
                kernel_size=cfg.bottleneck_up_kernel,
                stride=self.bottleneck_factor,
                causal=cfg.causal,
            )
            self.bottleneck_up_dw = CodecConv1d(
                cfg.transformer_dim,
                cfg.transformer_dim,
                kernel_size=cfg.upsample_dw_kernel_size,
                groups=cfg.transformer_dim,
                causal=cfg.causal,
            )
        else:
            self.bottleneck_up_norm = None
            self.bottleneck_up = None
            self.bottleneck_up_dw = None

        self.transformer = TransformerStack(
            d_model=cfg.transformer_dim,
            num_layers=cfg.decoder_transformer_layers,
            num_heads=cfg.transformer_heads,
            ffn_dim=cfg.transformer_ffn_dim,
            dropout=cfg.transformer_dropout,
            norm_eps=cfg.norm_eps,
            layer_scale_init=cfg.transformer_layer_scale_init,
            rope_theta=cfg.rope_theta,
            causal=cfg.causal,
            sliding_window=cfg.sliding_window,
        )

        self.from_transformer = (
            nn.Conv1d(cfg.transformer_dim, dec_channels[0], kernel_size=1)
            if cfg.transformer_dim != dec_channels[0]
            else nn.Identity()
        )
        self.bottleneck_blocks = nn.ModuleList(
            [
                ConvNeXtBlock(
                    dec_channels[0],
                    kernel_size=cfg.block_kernel_size,
                    dilation=d,
                    expansion=cfg.block_expansion,
                    norm_eps=cfg.norm_eps,
                    layer_scale_init=cfg.layer_scale_init,
                    causal=cfg.causal,
                )
                for d in cfg.block_dilations
            ]
        )

        self.stages = nn.ModuleList(
            [
                DecoderStage(
                    in_channels=dec_channels[i],
                    out_channels=dec_channels[i + 1],
                    upsample_factor=self.upsample_factors[i],
                    upsample_kernel=cfg.upsample_kernel_sizes[i],
                    dw_kernel_size=cfg.upsample_dw_kernel_size,
                    block_kernel_size=cfg.block_kernel_size,
                    block_dilations=cfg.block_dilations,
                    block_expansion=cfg.block_expansion,
                    norm_eps=cfg.norm_eps,
                    layer_scale_init=cfg.layer_scale_init,
                    causal=cfg.causal,
                )
                for i in range(len(self.upsample_factors))
            ]
        )

        # Linear output. No Tanh, so transient peaks survive for the adversarial loss.
        self.waveform_head = nn.Sequential(
            ChannelRMSNorm(dec_channels[-1], eps=cfg.norm_eps),
            nn.SiLU(),
            CodecConv1d(
                dec_channels[-1],
                cfg.out_channels,
                kernel_size=cfg.stem_kernel_size,
                causal=cfg.causal,
            ),
        )

        # Cumulative upsampling factor after bottleneck upsample and each conv stage.
        strides_from_bottleneck: list[int] = [self.bottleneck_factor]
        cur = self.bottleneck_factor
        for f in self.upsample_factors:
            cur *= f
            strides_from_bottleneck.append(cur)
        self._stage_strides = tuple(strides_from_bottleneck)

        zero_conv_biases(self)
        if cfg.weight_norm:
            weight_norm_convs(self)

    def forward(
        self,
        latent: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if latent.dim() != 3:
            raise ValueError(
                f"expected (B, latent_dim, T) latent, got {tuple(latent.shape)}"
            )

        stage_masks: list[torch.Tensor | None] = []
        transformer_mask: torch.Tensor | None = None
        bottleneck_mask: torch.Tensor | None = None

        if token_mask is not None:
            bottleneck_mask = token_mask.unsqueeze(1).to(latent.dtype)
            transformer_mask = (
                token_mask.repeat_interleave(self.bottleneck_factor, dim=1)
                if self.bottleneck_factor > 1
                else token_mask
            )
            for s in self._stage_strides:
                m = token_mask.repeat_interleave(s, dim=1) if s > 1 else token_mask
                stage_masks.append(m.unsqueeze(1).to(latent.dtype))
            latent = latent * bottleneck_mask
        else:
            stage_masks = [None] * len(self._stage_strides)

        x = self.input_proj(latent)
        if bottleneck_mask is not None:
            x = x * bottleneck_mask

        if self.bottleneck_up is not None:
            x = self.bottleneck_up_dw(
                self.bottleneck_up(self.bottleneck_up_norm(x))
            )
            if stage_masks[0] is not None:
                x = x * stage_masks[0]

        x = self.transformer(x, token_mask=transformer_mask)
        x = self.from_transformer(x)
        if stage_masks[0] is not None:
            x = x * stage_masks[0]

        for block in self.bottleneck_blocks:
            x = block(x)
            if stage_masks[0] is not None:
                x = x * stage_masks[0]

        for i, stage in enumerate(self.stages):
            x = stage(x, out_mask=stage_masks[i + 1])

        wav = self.waveform_head(x)
        if stage_masks[-1] is not None:
            m = stage_masks[-1]
            if m.size(-1) < wav.size(-1):
                m = F.pad(m, (0, wav.size(-1) - m.size(-1)))
            wav = wav * m[..., : wav.size(-1)]

        return wav


TinyCodecDecoder = AudioDecoder
