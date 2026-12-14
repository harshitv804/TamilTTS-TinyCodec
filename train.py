"""Training entrypoint for TamilTTS-TinyCodec (12 Hz Transformer + ConvNeXt + RVQ codec)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from tinycodec.audio import load_mel_stats
from tinycodec.config import Config
from tinycodec.csv_logger import CSVLogger
from tinycodec.data import build_datasets, build_loader
from tinycodec.discriminator import CombinedDiscriminator
from tinycodec.losses import (
    DiscriminatorAdversarialLoss,
    FeatureMatchingLoss,
    GeneratorAdversarialLoss,
    ReconstructionLoss,
)
from tinycodec.model import AudioCodec
from tinycodec.utils import count_parameters, set_seed

__all__ = ["main", "codebook_active_ratio", "load_optimizer_state"]


def lr_lambda_factory(cfg, max_steps=None, warmup_steps=None):
    warmup = cfg.train.warmup_steps if warmup_steps is None else int(warmup_steps)
    if max_steps is None:
        max_steps = cfg.train.max_steps
    min_ratio = cfg.train.min_lr_ratio

    def fn(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return fn


def discriminator_window(
    real: torch.Tensor,
    fake: torch.Tensor,
    lengths: torch.Tensor,
    window_samples: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Crop an independent random window per sample out of ``real`` and ``fake``.

    ``lengths`` holds each item's valid sample count, excluding padding, so a
    window never targets padding when the item is long enough. Each item needs
    its own offset. Using the batch minimum for every item hides the tails of
    long utterances whenever a single short clip is present. Items shorter than
    the window start at offset zero and keep the zero padding that collation
    already added to the batch.
    """
    if real.shape != fake.shape:
        raise ValueError(
            f"real and fake must share a shape, got {tuple(real.shape)} and "
            f"{tuple(fake.shape)}"
        )
    if real.dim() not in (2, 3):
        raise ValueError(f"expected (B, N) or (B, C, N) waveforms, got {real.shape}")

    bsz = real.size(0)
    max_len = int(lengths.max().item())
    window = max(1, min(int(window_samples), max_len))
    lengths = lengths.to(device=real.device, dtype=torch.long)
    span = (lengths - window).clamp_min(0)
    start = (torch.rand(bsz, device=real.device) * (span + 1).to(torch.float32)).long()
    start = torch.minimum(start, span)

    offsets = start[:, None] + torch.arange(window, device=real.device)[None, :]
    if real.dim() == 3:
        index = offsets[:, None, :].expand(bsz, real.size(1), window)
    else:
        index = offsets
    return torch.gather(real, -1, index), torch.gather(fake, -1, index)


def _split_weight_decay_params(
    model: torch.nn.Module,
    weight_decay: float,
    *,
    legacy_weight_norm: bool = False,
) -> list[dict]:
    """Apply weight decay only to multi-dimensional matrix/kernel weights.

    Weight-normalized convolutions expose their magnitude ``original0`` and
    direction ``original1``. Both are excluded. ``w = g * v / ||v||`` is
    invariant to ``||v||``, so decoupled decay on ``v`` only shrinks its norm and
    inflates the effective angular learning rate over training. The
    ``legacy_weight_norm`` flag reproduces the old ``original0``-only rule so
    checkpoints written before this change can still be resumed.
    """
    if weight_decay <= 0.0:
        return [{"params": [p for p in model.parameters() if p.requires_grad], "weight_decay": 0.0}]

    if legacy_weight_norm:
        weight_norm_markers = ("original0",)
    else:
        weight_norm_markers = ("original0", "original1")
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim < 2
            or name.endswith(".bias")
            or "codebook" in name
            or any(marker in name for marker in weight_norm_markers)
        ):
            no_decay.append(param)
        else:
            decay.append(param)

    groups = [
        {"params": decay, "weight_decay": float(weight_decay)},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return groups


def load_optimizer_state(
    optimizer: AdamW,
    state: dict,
    model: torch.nn.Module,
) -> bool:
    """Restore ``optimizer`` from ``state``, remapping stale parameter groups.

    The weight-decay partition changed when weight-norm direction vectors stopped
    being decayed, so optimizers in older checkpoints have groups of different
    sizes. If the direct load fails, rebuild the legacy partition for the same
    model, load there, and copy the per-parameter state by identity. Returns
    ``True`` when the direct path was used.
    """
    try:
        optimizer.load_state_dict(state)
        return True
    except ValueError:
        pass

    saved_groups = state["param_groups"]
    reference = saved_groups[0]
    legacy = AdamW(
        _split_weight_decay_params(
            model,
            float(reference["weight_decay"]),
            legacy_weight_norm=True,
        ),
        lr=float(reference["lr"]),
        betas=tuple(float(b) for b in reference["betas"]),
        eps=float(reference.get("eps", 1e-8)),
    )
    legacy.load_state_dict(state)
    for param, param_state in legacy.state.items():
        optimizer.state[param] = param_state
    for group in optimizer.param_groups:
        group["lr"] = float(reference["lr"])
        group["betas"] = tuple(float(b) for b in reference["betas"])
        group["eps"] = float(reference.get("eps", 1e-8))
    return False


@torch.no_grad()
def _batch_code_counts(
    codes: torch.Tensor,
    codebook_size: int,
    token_mask: torch.Tensor | None = None,
    n_active: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return ``(K, codebook_size)`` hit counts across valid tokens.

    ``n_active`` carries the per-sample stage count selected by quantizer
    dropout. Stages dropped for a sample still emit indices from the residual at
    the dropout point. Those indices contribute nothing to the reconstruction, so
    they must not influence usage logging or dead-code expiration.
    """
    n_q = codes.size(1)
    counts = codes.new_zeros((n_q, codebook_size), dtype=torch.float32)

    if token_mask is None:
        token_valid = torch.ones(
            (codes.size(0), codes.size(2)), device=codes.device, dtype=torch.bool
        )
    else:
        token_valid = token_mask.to(device=codes.device, dtype=torch.bool)
    stage_valid: torch.Tensor | None = None
    if n_active is not None:
        stages = torch.arange(n_q, device=codes.device)[None, :]
        stage_valid = stages < n_active.to(device=codes.device)[:, None]

    for k in range(n_q):
        mask = token_valid
        if stage_valid is not None:
            mask = mask & stage_valid[:, k : k + 1]
        flat = codes[:, k][mask]
        if flat.numel() == 0:
            continue
        counts[k] = torch.bincount(flat, minlength=codebook_size).float()
    return counts


@torch.no_grad()
def codebook_active_ratio(
    codes: torch.Tensor,
    codebook_size: int,
    token_mask: torch.Tensor | None = None,
    n_active: torch.Tensor | None = None,
) -> float:
    """Return mean active entry ratio across quantizer stages."""
    counts = _batch_code_counts(codes, codebook_size, token_mask, n_active)
    if float(counts.sum().item()) == 0.0:
        return 0.0
    return float((counts > 0).float().mean().item())


def main(cfg: Config | None = None) -> None:
    if cfg is None:
        cfg = Config()
    cfg.validate()

    print(f"[config] {cfg}")

    torch.set_default_dtype(torch.float32)
    set_seed(cfg.train.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    mel_mean, mel_std = load_mel_stats(
        cfg.data.stats_path, cfg.audio.mel_mean, cfg.audio.mel_std
    )
    print(f"[mel] mean {mel_mean:.4f}, std {mel_std:.4f}")

    train_dataset, val_dataset = build_datasets(cfg)
    if train_dataset is None:
        raise RuntimeError("no training dataset configured")

    train_loader = build_loader(cfg, train_dataset, True, device)
    val_loader = (
        build_loader(cfg, val_dataset, False, device)
        if val_dataset is not None
        else None
    )

    steps_per_epoch = len(train_loader)
    if cfg.train.epochs > 0:
        max_steps = int(cfg.train.epochs) * steps_per_epoch
        length_src = f"train.epochs={int(cfg.train.epochs)}"
    elif cfg.train.max_steps > 0:
        max_steps = int(cfg.train.max_steps)
        length_src = f"train.max_steps={int(cfg.train.max_steps)}"
    else:
        max_steps = steps_per_epoch
        length_src = "one epoch (train.max_steps=0)"

    warmup_steps = int(cfg.train.warmup_steps)
    if warmup_steps >= max_steps:
        warmup_steps = max(1, max_steps // 10)
        print(
            f"[schedule] WARNING: warmup_steps {int(cfg.train.warmup_steps)} >= "
            f"max_steps {max_steps}. Clamped to {warmup_steps}."
        )

    print(
        f"[schedule] {max_steps} steps from {length_src}"
        f" = {max_steps / max(1, steps_per_epoch):.2f} epochs"
        f" ({len(train_dataset)} files, {steps_per_epoch} batches/epoch, "
        f"batch {cfg.train.batch_size}, warmup {warmup_steps}, "
        f"save every {cfg.train.save_every or cfg.train.eval_every}, "
        f"eval every {cfg.train.eval_every})"
    )

    # Full model is initialized in fp32. Autocast handles bf16 compute.
    generator = AudioCodec(cfg.model).to(device)
    enc_total, _ = count_parameters(generator.encoder)
    rvq_total, _ = count_parameters(generator.quantizer)
    dec_total, _ = count_parameters(generator.decoder)
    generator_total, generator_trainable = count_parameters(generator)
    mode_tag = "causal" if cfg.model.causal else "non-causal"
    print(
        f"[codec] {generator_total / 1e6:.2f}M params "
        f"({generator_trainable / 1e6:.2f}M trainable: "
        f"enc {enc_total / 1e6:.2f}M + rvq {rvq_total / 1e6:.2f}M + dec {dec_total / 1e6:.2f}M) | "
        f"Transformer enc={cfg.model.encoder_transformer_layers} dec={cfg.model.decoder_transformer_layers} "
        f"d={cfg.model.transformer_dim} h={cfg.model.transformer_heads} ({mode_tag}) | "
        f"RVQ {cfg.model.n_codebooks}x{cfg.model.codebook_size} (dim={cfg.model.codebook_dim}) | "
        f"hop {cfg.model.hop_length} ({cfg.model.frame_rate:.2f} Hz)"
    )

    discriminator = CombinedDiscriminator(
        periods=cfg.model.discriminator_periods,
        stft_resolutions=cfg.model.discriminator_stft_resolutions,
    ).to(device)
    discriminator_total, discriminator_trainable = count_parameters(discriminator)
    print(
        f"[discriminator] {discriminator_total / 1e6:.2f}M params "
        f"({discriminator_trainable / 1e6:.2f}M trainable): "
        f"periods {cfg.model.discriminator_periods} + "
        f"complex STFT {cfg.model.discriminator_stft_resolutions}, "
        f"adv={cfg.train.adv_loss_type}, "
        f"window {cfg.train.discriminator_window_frames} frames"
    )

    train_generator = torch.compile(generator) if cfg.train.compile else generator

    generator_optimizer = AdamW(
        _split_weight_decay_params(generator, cfg.train.weight_decay),
        lr=cfg.train.lr,
        betas=cfg.train.betas,
    )
    discriminator_optimizer = AdamW(
        _split_weight_decay_params(discriminator, cfg.train.weight_decay),
        lr=cfg.train.discriminator_learning_rate,
        betas=cfg.train.betas,
    )
    generator_scheduler = LambdaLR(
        generator_optimizer, lr_lambda=lr_lambda_factory(cfg, max_steps, warmup_steps)
    )
    discriminator_scheduler = LambdaLR(
        discriminator_optimizer,
        lr_lambda=lr_lambda_factory(cfg, max_steps, warmup_steps),
    )

    reconstruction_criterion = ReconstructionLoss(
        cfg.audio,
        mel_mean=mel_mean,
        mel_std=mel_std,
        wav_weight=cfg.train.wav_loss_weight,
        stft_weight=cfg.train.stft_loss_weight,
        mel_weight=cfg.train.mel_loss_weight,
        codec_hop=cfg.model.hop_length,
    ).to(device)
    generator_adversarial_criterion = GeneratorAdversarialLoss(
        mode=cfg.train.adv_loss_type
    )
    discriminator_adversarial_criterion = DiscriminatorAdversarialLoss(
        mode=cfg.train.adv_loss_type
    )
    feature_matching_criterion = FeatureMatchingLoss()

    out_dir = Path(cfg.train.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(cfg.train.log_dir) if cfg.train.log_dir else out_dir / "logs"
    csv_logger = CSVLogger(log_dir, run_id=None)

    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    code_hits = torch.zeros(
        (cfg.model.n_codebooks, cfg.model.codebook_size),
        device=device,
        dtype=torch.float32,
    )
    expire_hits = torch.zeros_like(code_hits)

    step = 0
    if cfg.train.resume:
        resume_path: str | None = None
        if cfg.train.resume == "auto":
            candidate = out_dir / "latest.pt"
            if candidate.exists():
                resume_path = str(candidate)
        else:
            if not Path(cfg.train.resume).exists():
                raise FileNotFoundError(f"checkpoint not found: {cfg.train.resume}")
            resume_path = cfg.train.resume

        if resume_path is not None:
            state = torch.load(resume_path, map_location="cpu", weights_only=False)
            try:
                generator.load_state_dict(state["generator"])
            except RuntimeError as exc:
                raise RuntimeError(
                    f"checkpoint {resume_path} is incompatible with this model definition. "
                    "Make sure it was produced by the same config."
                ) from exc
            discriminator.load_state_dict(state["discriminator"])
            load_optimizer_state(
                generator_optimizer, state["generator_optimizer"], generator
            )
            load_optimizer_state(
                discriminator_optimizer,
                state["discriminator_optimizer"],
                discriminator,
            )
            generator_scheduler.load_state_dict(state["generator_scheduler"])
            discriminator_scheduler.load_state_dict(
                state["discriminator_scheduler"]
            )
            step = int(state.get("step", 0))
            if "code_hits" in state:
                loaded_hits = state["code_hits"].to(device=device, dtype=torch.float32)
                code_hits.copy_(loaded_hits)
                expire_hits.copy_(loaded_hits)
            if "mel_stats" in state:
                mel_mean = float(state["mel_stats"].get("mean", mel_mean))
                mel_std = float(state["mel_stats"].get("std", mel_std))
                # The criterion was built before the checkpoint was read, so
                # overwrite its normalization with the stored statistics.
                reconstruction_criterion.mel_fn.mel_mean = mel_mean
                reconstruction_criterion.mel_fn.mel_std = mel_std
            print(
                f"resumed from {resume_path} at step {step} "
                f"(mel mean {mel_mean:.4f}, std {mel_std:.4f})"
            )

    def save(name):
        path = out_dir / name
        tmp = out_dir / f".{name}.tmp"
        torch.save(
            {
                "step": step,
                "generator": generator.state_dict(),
                "discriminator": discriminator.state_dict(),
                "generator_optimizer": generator_optimizer.state_dict(),
                "discriminator_optimizer": discriminator_optimizer.state_dict(),
                "generator_scheduler": generator_scheduler.state_dict(),
                "discriminator_scheduler": discriminator_scheduler.state_dict(),
                "code_hits": code_hits.detach().cpu(),
                "mel_stats": {"mean": mel_mean, "std": mel_std},
            },
            tmp,
        )
        os.replace(tmp, path)
        return path

    generator.train()
    discriminator.train()
    train_loss = 0.0
    minutes_seen = 0.0
    hop_length = int(cfg.model.hop_length)
    window_samples = int(cfg.train.discriminator_window_frames) * hop_length

    print(
        f"starting training at step {step}/{max_steps} "
        f"({len(train_loader.dataset)} files, {len(train_loader)} batches/epoch)"
    )
    if cfg.train.compile:
        print("[compile] torch.compile enabled. Step 1 will warm up Triton/Inductor kernels.")

    try:
        while step < max_steps:
            for batch in train_loader:
                batch = batch.to(device, non_blocking=True)

                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    out = train_generator(batch.wav, batch.token_mask)
                    pred = out.wav

                real_segment, fake_segment = discriminator_window(
                    batch.wav, pred, batch.wav_lengths, window_samples
                )

                # ---------------------------------------------------------- #
                # 1. discriminator update
                # ---------------------------------------------------------- #
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    real_scores, _ = discriminator(real_segment)
                    fake_scores_detached, _ = discriminator(fake_segment.detach())
                    discriminator_loss, discriminator_parts = (
                        discriminator_adversarial_criterion(
                            real_scores, fake_scores_detached
                        )
                    )

                discriminator_optimizer.zero_grad(set_to_none=True)
                discriminator_loss.backward()
                if cfg.train.discriminator_grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        discriminator.parameters(), cfg.train.discriminator_grad_clip
                    )
                discriminator_optimizer.step()
                discriminator_optimizer.zero_grad(set_to_none=True)

                # ---------------------------------------------------------- #
                # 2. generator + encoder + RVQ update
                # ---------------------------------------------------------- #
                with (
                    torch.no_grad(),
                    torch.autocast(device_type=device.type, dtype=torch.bfloat16),
                ):
                    _, real_features = discriminator(real_segment)

                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    reconstruction_loss, parts = reconstruction_criterion(
                        pred, batch.wav, token_mask=batch.token_mask
                    )
                    fake_scores, fake_features = discriminator(fake_segment)
                    adversarial_loss = generator_adversarial_criterion(fake_scores)
                    feature_matching_loss = feature_matching_criterion(
                        real_features, fake_features
                    )
                    generator_loss = (
                        reconstruction_loss
                        + cfg.train.vq_loss_weight * out.vq_loss
                        + cfg.train.adversarial_loss_weight * adversarial_loss
                        + cfg.train.feature_matching_loss_weight * feature_matching_loss
                    )

                generator_optimizer.zero_grad(set_to_none=True)
                generator_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    generator.parameters(), cfg.train.grad_clip
                )
                generator_optimizer.step()
                generator_optimizer.zero_grad(set_to_none=True)
                generator_scheduler.step()
                discriminator_scheduler.step()

                # Rolling codebook usage & optional dead-code expiration
                batch_counts = _batch_code_counts(
                    out.codes.detach(),
                    cfg.model.codebook_size,
                    batch.token_mask,
                    out.n_active,
                )
                code_hits.mul_(0.98).add_(batch_counts)
                expire_hits.mul_(0.98).add_(batch_counts)

                train_loss = float(generator_loss.detach().cpu())
                minutes_seen += float(batch.wav_lengths.sum()) / (
                    cfg.model.sample_rate * 60.0
                )
                step += 1

                if (
                    cfg.train.dead_code_expire_every > 0
                    and step % cfg.train.dead_code_expire_every == 0
                ):
                    dead_masks = expire_hits < cfg.train.dead_code_threshold
                    if bool(dead_masks.any()):
                        generator.quantizer.revive_dead_codes(
                            out.continuous.detach(),
                            dead_masks,
                            token_mask=batch.token_mask,
                        )
                        expire_hits[dead_masks] = max(cfg.train.dead_code_threshold * 5.0, 2.5)

                rolling_active = float((code_hits > 1e-2).float().mean().item())

                if step % cfg.train.log_every == 0:
                    epoch = step // max(1, len(train_loader)) + 1
                    print(
                        f"[train] epoch: {epoch} | step: {step} | "
                        f"min: {minutes_seen:.2f} | "
                        f"gen: {train_loss:.4f} | "
                        f"rec: {parts['loss']:.4f} "
                        f"(wav {parts['wav']:.4f}, stft {parts['stft']:.4f}, mel {parts['mel']:.4f}) | "
                        f"vq: {float(out.vq_loss.detach()):.4f} "
                        f"(cm {float(out.commitment_loss.detach()):.4f}, "
                        f"cb {float(out.codebook_loss.detach()):.4f}) | "
                        f"adv: {float(adversarial_loss.detach()):.4f} | "
                        f"fm: {float(feature_matching_loss.detach()):.4f} | "
                        f"rvq used: {rolling_active * 100:.1f}% | "
                        f"disc: {float(discriminator_loss.detach()):.4f} "
                        f"(r {discriminator_parts['real']:.4f} / "
                        f"f {discriminator_parts['fake']:.4f}) | "
                        f"lr: {generator_optimizer.param_groups[0]['lr']:.3e}"
                    )

                if step % cfg.train.eval_every == 0:
                    if val_loader is not None:
                        generator.eval()
                        val_loss = 0.0
                        val_wav = 0.0
                        val_stft = 0.0
                        val_mel = 0.0
                        val_count = 0
                        val_code_counts = torch.zeros_like(code_hits)
                        with torch.no_grad():
                            for vb in val_loader:
                                vb = vb.to(device, non_blocking=True)
                                with torch.autocast(
                                    device_type=device.type, dtype=torch.bfloat16
                                ):
                                    vout = generator(vb.wav, vb.token_mask)
                                    _, vparts = reconstruction_criterion(
                                        vout.wav,
                                        vb.wav,
                                        token_mask=vb.token_mask,
                                    )
                                bs = vb.wav.size(0)
                                val_loss += float(vparts["loss"]) * bs
                                val_wav += float(vparts["wav"]) * bs
                                val_stft += float(vparts["stft"]) * bs
                                val_mel += float(vparts["mel"]) * bs
                                val_count += bs
                                val_code_counts += _batch_code_counts(
                                    vout.codes, cfg.model.codebook_size, vb.token_mask
                                )
                        generator.train()

                        denom = max(val_count, 1)
                        val_loss /= denom
                        val_wav /= denom
                        val_stft /= denom
                        val_mel /= denom
                        val_active = float((val_code_counts > 0).float().mean().item())

                        epoch = step // max(1, len(train_loader)) + 1
                        csv_logger.log(
                            epoch,
                            step,
                            generator_loss=train_loss,
                            reconstruction_loss=parts["loss"],
                            wav_loss=parts["wav"],
                            stft_loss=parts["stft"],
                            mel_loss=parts["mel"],
                            vq_loss=float(out.vq_loss.detach()),
                            commitment_loss=float(out.commitment_loss.detach()),
                            codebook_loss=float(out.codebook_loss.detach()),
                            adversarial_loss=float(adversarial_loss.detach()),
                            feature_matching_loss=float(feature_matching_loss.detach()),
                            codebook_active_ratio=rolling_active,
                            val_codebook_active_ratio=val_active,
                            discriminator_loss=float(discriminator_loss.detach()),
                            val_reconstruction_loss=val_loss,
                            val_wav_loss=val_wav,
                            val_stft_loss=val_stft,
                            val_mel_loss=val_mel,
                            generator_learning_rate=generator_optimizer.param_groups[0][
                                "lr"
                            ],
                            discriminator_learning_rate=discriminator_optimizer.param_groups[
                                0
                            ]["lr"],
                        )
                        print(
                            f"[val] step: {step} | "
                            f"rec: {val_loss:.4f} "
                            f"(wav {val_wav:.4f}, stft {val_stft:.4f}, mel {val_mel:.4f}) | "
                            f"rvq used: {val_active * 100:.1f}%"
                        )

                save_interval = cfg.train.save_every or cfg.train.eval_every
                if step % save_interval == 0:
                    save(f"step_{step:07d}.pt")

                if step >= max_steps:
                    break

            if step >= max_steps:
                break

    except KeyboardInterrupt:
        print("interrupted, saving checkpoint")
        save("interrupt.pt")
    finally:
        save("latest.pt")
        csv_logger.close()

    print("training done")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TamilTTS-TinyCodec.")
    parser.add_argument("--train-dir", default=None, help="training audio/HF dataset directory")
    parser.add_argument("--val-dir", default=None, help="validation audio/HF dataset directory")
    parser.add_argument("--out-dir", default=None, help="checkpoint output directory (default: checkpoints/tinycodec_12hz)")
    parser.add_argument("--log-dir", default=None, help="CSV log output directory (default: logs/tinycodec_12hz)")
    parser.add_argument("--resume", default=None, help="checkpoint path or 'auto' (pass 'none' to start fresh)")
    parser.add_argument("--epochs", type=int, default=None, help="override train.epochs")
    parser.add_argument("--max-steps", type=int, default=None, help="override train.max_steps")
    parser.add_argument("--batch-size", type=int, default=None, help="override train.batch_size")
    parser.add_argument("--lr", type=float, default=None, help="override train.lr")
    return parser.parse_args(argv)


def _cli(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg = Config()
    if args.train_dir is not None:
        cfg.data.train_dir = args.train_dir
    if args.val_dir is not None:
        cfg.data.val_dir = None if args.val_dir.lower() == "none" else args.val_dir
    if args.out_dir is not None:
        cfg.train.out_dir = args.out_dir
    if args.log_dir is not None:
        cfg.train.log_dir = args.log_dir
    if args.resume is not None:
        cfg.train.resume = None if args.resume.lower() == "none" else args.resume
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.max_steps is not None:
        cfg.train.max_steps = args.max_steps
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.lr is not None:
        cfg.train.lr = args.lr
    main(cfg)


if __name__ == "__main__":
    _cli()
