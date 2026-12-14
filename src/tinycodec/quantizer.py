"""Factorized Residual Vector Quantizer (RVQ) with L2-normalized codes and dead-code revival."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .components import weight_norm_convs, zero_conv_biases
from .config import CodecConfig

__all__ = [
    "QuantizerOutput",
    "VectorQuantizer",
    "ResidualVectorQuantizer",
]


@dataclass
class QuantizerOutput:
    quantized: torch.Tensor
    codes: torch.Tensor
    commitment_loss: torch.Tensor
    codebook_loss: torch.Tensor
    vq_loss: torch.Tensor
    # Per-sample number of stages that contributed during quantizer dropout.
    # ``None`` means every stage in ``codes`` is valid. Codes at stages
    # ``>= n_active[b]`` are stale and must not be counted as usage.
    n_active: torch.Tensor | None = None


class VectorQuantizer(nn.Module):
    """Single-stage factorized Vector Quantizer over ``(B, latent_dim, T)``."""

    def __init__(
        self,
        latent_dim: int,
        codebook_size: int = 2048,
        codebook_dim: int = 16,
        l2_norm: bool = True,
        out_scale: float = 1.0,
        use_weight_norm: bool = True,
        use_ema: bool = False,
        ema_decay: float = 0.99,
        ema_eps: float = 1e-5,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.codebook_size = int(codebook_size)
        self.codebook_dim = int(codebook_dim)
        self.l2_norm = bool(l2_norm)
        self.use_ema = bool(use_ema)
        self.ema_decay = float(ema_decay)
        self.ema_eps = float(ema_eps)

        self.in_proj = nn.Conv1d(self.latent_dim, self.codebook_dim, kernel_size=1)
        self.out_proj = nn.Conv1d(self.codebook_dim, self.latent_dim, kernel_size=1)
        self.codebook = nn.Embedding(self.codebook_size, self.codebook_dim)

        nn.init.normal_(self.in_proj.weight, std=1.0 / math.sqrt(self.latent_dim))
        nn.init.normal_(
            self.out_proj.weight, std=float(out_scale) / math.sqrt(self.codebook_dim)
        )
        if self.l2_norm:
            nn.init.normal_(self.codebook.weight, std=1.0)
        else:
            nn.init.normal_(
                self.codebook.weight, std=1.0 / math.sqrt(self.codebook_dim)
            )

        if self.use_ema:
            self.codebook.weight.requires_grad_(False)
            self.register_buffer(
                "ema_cluster_size",
                torch.zeros(self.codebook_size, dtype=torch.float32),
            )
            self.register_buffer(
                "ema_embed_sum",
                self.codebook.weight.detach().clone().float(),
            )
            self.register_buffer(
                "ema_inited",
                torch.tensor(False, dtype=torch.bool),
            )

        zero_conv_biases(self)
        if use_weight_norm:
            weight_norm_convs(self)

    def _normalized_codebook(self) -> torch.Tensor:
        w = self.codebook.weight.float()
        return F.normalize(w, p=2, dim=-1, eps=1e-6) if self.l2_norm else w

    def _project(self, residual: torch.Tensor) -> torch.Tensor:
        z_e = self.in_proj(residual.float()).transpose(1, 2).contiguous()
        return F.normalize(z_e, p=2, dim=-1, eps=1e-6) if self.l2_norm else z_e

    def _encode(self, z_e: torch.Tensor) -> torch.Tensor:
        embed = self._normalized_codebook()
        z_e_flat = z_e.reshape(-1, self.codebook_dim)
        if self.l2_norm:
            indices = (z_e_flat @ embed.t()).argmax(dim=-1)
        else:
            dist = (
                z_e_flat.pow(2).sum(dim=-1, keepdim=True)
                + embed.pow(2).sum(dim=-1).unsqueeze(0)
                - 2.0 * (z_e_flat @ embed.t())
            )
            indices = dist.argmin(dim=-1)
        return indices.view(z_e.size(0), z_e.size(1))

    @staticmethod
    def _masked_mse(
        a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        err = (a - b).pow(2).sum(dim=-1)
        if mask is None:
            return err.mean()
        return (err * mask).sum() / mask.sum().clamp_min(1.0)

    @torch.compiler.disable
    @torch.no_grad()
    def _ema_update(
        self,
        z_e: torch.Tensor,
        indices: torch.Tensor,
        mask_bt: torch.Tensor | None,
    ) -> None:
        flat_z = z_e.reshape(-1, self.codebook_dim)
        flat_idx = indices.reshape(-1)
        if mask_bt is not None:
            valid = mask_bt.reshape(-1) > 0.5
            if not bool(valid.any()):
                return
            flat_z = flat_z[valid]
            flat_idx = flat_idx[valid]

        if not bool(self.ema_inited.item()):
            # Seed codebook entries on first active batch for faster EMA convergence.
            perm = torch.randperm(flat_z.size(0), device=flat_z.device)
            if flat_z.size(0) >= self.codebook_size:
                init_vecs = flat_z[perm[: self.codebook_size]]
            else:
                repeats = math.ceil(self.codebook_size / flat_z.size(0))
                init_vecs = flat_z[perm].repeat(repeats, 1)[: self.codebook_size]
                init_vecs = init_vecs + 1e-3 * torch.randn_like(init_vecs)
            if self.l2_norm:
                init_vecs = F.normalize(init_vecs, p=2, dim=-1, eps=1e-6)
            self.codebook.weight.data.copy_(init_vecs.to(self.codebook.weight.dtype))
            self.ema_embed_sum.copy_(init_vecs)
            self.ema_cluster_size.fill_(1.0)
            self.ema_inited.fill_(True)
            return

        one_hot = F.one_hot(flat_idx, self.codebook_size).to(flat_z.dtype)
        counts = one_hot.sum(dim=0)
        embed_sum = one_hot.t() @ flat_z

        self.ema_cluster_size.mul_(self.ema_decay).add_(
            counts, alpha=1.0 - self.ema_decay
        )
        self.ema_embed_sum.mul_(self.ema_decay).add_(
            embed_sum, alpha=1.0 - self.ema_decay
        )

        n = self.ema_cluster_size.sum()
        cluster_size = (
            (self.ema_cluster_size + self.ema_eps)
            / (n + self.codebook_size * self.ema_eps)
            * n
        )
        updated = self.ema_embed_sum / cluster_size.unsqueeze(1).clamp_min(self.ema_eps)
        if self.l2_norm:
            updated = F.normalize(updated, p=2, dim=-1, eps=1e-6)
        self.codebook.weight.data.copy_(updated.to(self.codebook.weight.dtype))

    def forward(
        self,
        residual: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Run distance lookup and VQ losses in fp32 so bfloat16 rounding never skips neighbors.
        with torch.autocast(device_type=residual.device.type, enabled=False):
            z_e = self._project(residual)
            indices = self._encode(z_e)
            mask_bt = (
                frame_mask.to(device=z_e.device, dtype=z_e.dtype)
                if frame_mask is not None
                else None
            )

            if self.use_ema and self.training and torch.is_grad_enabled():
                self._ema_update(z_e.detach(), indices, mask_bt)
            e = F.embedding(indices, self._normalized_codebook())

            commitment_loss = self._masked_mse(z_e, e.detach(), mask_bt)
            codebook_loss = (
                z_e.new_zeros(())
                if self.use_ema
                else self._masked_mse(z_e.detach(), e, mask_bt)
            )

            z_q_e = z_e + (e - z_e).detach()
            z_q = self.out_proj(z_q_e.transpose(1, 2).contiguous())
            if mask_bt is not None:
                z_q = z_q * mask_bt.unsqueeze(1)

        return z_q, indices, commitment_loss, codebook_loss

    @torch.no_grad()
    def revive_dead_codes(
        self,
        residual: torch.Tensor,
        dead_mask: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> int:
        """Replace unused codebook entries with perturbed latent vectors from ``residual``."""
        dead_idx = torch.nonzero(dead_mask, as_tuple=False).reshape(-1)
        if dead_idx.numel() == 0:
            return 0

        with torch.autocast(device_type=residual.device.type, enabled=False):
            pool = self._project(residual).reshape(-1, self.codebook_dim)
            if frame_mask is not None:
                valid = frame_mask.reshape(-1) > 0.5
                if not bool(valid.any()):
                    return 0
                pool = pool[valid]

            pick = torch.randint(0, pool.size(0), (dead_idx.numel(),), device=pool.device)
            repl = pool[pick] + 1e-3 * torch.randn(
                dead_idx.numel(), self.codebook_dim, device=pool.device, dtype=pool.dtype
            )
            if self.l2_norm:
                repl = F.normalize(repl, p=2, dim=-1, eps=1e-6)

            self.codebook.weight.data[dead_idx] = repl.to(self.codebook.weight.dtype)
            if self.use_ema:
                self.ema_cluster_size[dead_idx] = 1.0
                self.ema_embed_sum[dead_idx] = repl
        return int(dead_idx.numel())

    def decode_codes(self, indices: torch.Tensor) -> torch.Tensor:
        """Map discrete VQ indices ``(B, T)`` back to ``(B, latent_dim, T)``."""
        with torch.autocast(device_type=indices.device.type, enabled=False):
            embed = self._normalized_codebook()
            e = F.embedding(indices.long(), embed)
            return self.out_proj(e.transpose(1, 2).contiguous())


class ResidualVectorQuantizer(nn.Module):
    """Multi-stage Residual Vector Quantizer (RVQ) with optional quantizer dropout."""

    def __init__(self, cfg: CodecConfig):
        super().__init__()
        self.n_codebooks = int(cfg.n_codebooks)
        self.codebook_size = int(cfg.codebook_size)
        self.codebook_dim = int(cfg.codebook_dim)
        self.quantizer_dropout = float(cfg.quantizer_dropout)
        self.commitment_weight = float(cfg.vq_commitment_weight)
        self.codebook_weight = float(cfg.vq_codebook_weight)

        out_scale = 1.0 / math.sqrt(self.n_codebooks)
        self.quantizers = nn.ModuleList(
            [
                VectorQuantizer(
                    latent_dim=cfg.latent_dim,
                    codebook_size=self.codebook_size,
                    codebook_dim=self.codebook_dim,
                    l2_norm=cfg.vq_l2_norm,
                    out_scale=out_scale,
                    use_weight_norm=cfg.weight_norm,
                    use_ema=cfg.vq_use_ema,
                    ema_decay=cfg.vq_ema_decay,
                    ema_eps=cfg.vq_ema_eps,
                )
                for _ in range(self.n_codebooks)
            ]
        )

    def forward(
        self,
        z: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        n_codebooks: int | None = None,
    ) -> QuantizerOutput:
        bsz, _, n_frames = z.shape
        limit = self.n_codebooks if n_codebooks is None else int(n_codebooks)
        if not 1 <= limit <= self.n_codebooks:
            raise ValueError(
                f"n_codebooks must be in [1, {self.n_codebooks}], got {limit}"
            )

        if token_mask is None:
            base_mask = torch.ones((bsz, n_frames), device=z.device, dtype=torch.float32)
        else:
            base_mask = token_mask.to(device=z.device, dtype=torch.float32)

        n_active: torch.Tensor | None = None
        if self.training and self.quantizer_dropout > 0.0 and n_codebooks is None:
            keep_all = torch.rand(bsz, device=z.device) >= self.quantizer_dropout
            n_rand = torch.randint(1, self.n_codebooks + 1, (bsz,), device=z.device)
            n_active = torch.where(
                keep_all, torch.full_like(n_rand, self.n_codebooks), n_rand
            )

        residual = z.float()
        quantized = torch.zeros_like(residual)
        commit_total = residual.new_zeros(())
        codebook_total = residual.new_zeros(())
        codes_list: list[torch.Tensor] = []

        for k in range(limit):
            level_mask = base_mask
            if n_active is not None:
                level_mask = level_mask * (k < n_active)[:, None].to(base_mask.dtype)

            z_q_k, idx_k, commit_k, cb_k = self.quantizers[k](residual, level_mask)
            quantized = quantized + z_q_k
            residual = residual - z_q_k
            commit_total = commit_total + commit_k
            codebook_total = codebook_total + cb_k
            codes_list.append(idx_k)

        commit_mean = commit_total / limit
        codebook_mean = codebook_total / limit
        vq_loss = (
            self.commitment_weight * commit_mean + self.codebook_weight * codebook_mean
        )

        return QuantizerOutput(
            quantized=quantized.to(z.dtype),
            codes=torch.stack(codes_list, dim=1),
            commitment_loss=commit_mean,
            codebook_loss=codebook_mean,
            vq_loss=vq_loss,
            n_active=n_active,
        )

    @torch.no_grad()
    def revive_dead_codes(
        self,
        z: torch.Tensor,
        dead_masks: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> int:
        """Revive dead entries across each RVQ stage using the stage's true residuals."""
        if dead_masks.shape != (self.n_codebooks, self.codebook_size):
            raise ValueError(
                f"expected dead_masks of shape {(self.n_codebooks, self.codebook_size)}, "
                f"got {tuple(dead_masks.shape)}"
            )
        residual = z.float()
        frame_mask = (
            token_mask.to(device=z.device, dtype=torch.float32)
            if token_mask is not None
            else None
        )
        revived = 0
        for k, q in enumerate(self.quantizers):
            revived += q.revive_dead_codes(residual, dead_masks[k], frame_mask)
            z_q_k, _, _, _ = q(residual, frame_mask)
            residual = residual - z_q_k
        return revived

    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        """Reconstruct continuous quantized latents from ``(B, K, T)`` indices."""
        if codes.dim() != 3:
            raise ValueError(f"expected (B, K, T) codes, got {tuple(codes.shape)}")
        n_q = codes.size(1)
        if not 1 <= n_q <= self.n_codebooks:
            raise ValueError(
                f"expected 1..{self.n_codebooks} codebooks, got {n_q}"
            )

        quantized = self.quantizers[0].decode_codes(codes[:, 0])
        for k in range(1, n_q):
            quantized = quantized + self.quantizers[k].decode_codes(codes[:, k])
        return quantized
