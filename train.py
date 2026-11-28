"""Training entrypoint for the LLG neural vocoder."""

from __future__ import annotations

import importlib
import json
import math
import os
import sys
from pathlib import Path

# Make the package importable when this file is run as a script from the
# package directory (flat-package layout: parent dir must be on sys.path).
_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT.parent))
if _ROOT.name != "vocoder":
    # The checkout directory is not literally named "vocoder" (e.g. the repo
    # was cloned as "IndicVocoder"). Expose the local package under that name
    # so the absolute ``vocoder.*`` imports below resolve to this checkout.
    sys.modules["vocoder"] = importlib.import_module(_ROOT.name)

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from vocoder.audio import load_mel_stats
from vocoder.config import Config
from vocoder.csv_logger import CSVLogger
from vocoder.data import build_datasets, build_loader
from vocoder.discriminator import CombinedDiscriminator
from vocoder.losses import (
    FeatureMatchingLoss,
    HingeDiscriminatorAdversarialLoss,
    HingeGeneratorAdversarialLoss,
    ReconstructionLoss,
)
from vocoder.model import LLGGenerator
from vocoder.utils import count_parameters, set_seed

__all__ = ["main"]


# --------------------------------------------------------------------------- #
# LR schedule
# --------------------------------------------------------------------------- #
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
    """Crop the same random window out of ``real`` and ``fake``."""
    available = int(lengths.min().item())
    window = min(int(window_samples), available)
    start = int(torch.randint(0, available - window + 1, (1,)).item())
    return (
        real[..., start : start + window],
        fake[..., start : start + window],
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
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

    train_dataset, val_dataset = build_datasets(cfg, mel_mean, mel_std)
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
        # 0 means "one pass over the training set".
        max_steps = steps_per_epoch
        length_src = "one epoch (train.max_steps=0)"

    warmup_steps = int(cfg.train.warmup_steps)
    if warmup_steps >= max_steps:
        warmup_steps = max(1, max_steps // 10)
        print(
            f"[schedule] WARNING: warmup_steps {int(cfg.train.warmup_steps)} >= "
            f"max_steps {max_steps}; clamped to {warmup_steps}"
        )

    print(
        f"[schedule] {max_steps} steps from {length_src}"
        f" = {max_steps / max(1, steps_per_epoch):.2f} epochs"
        f" ({len(train_dataset)} files, {steps_per_epoch} batches/epoch, "
        f"batch {cfg.train.batch_size}, warmup {warmup_steps}, "
        f"save every {cfg.train.save_every or cfg.train.eval_every}, "
        f"eval every {cfg.train.eval_every})"
    )

    # Full model is initialized in fp32; autocast handles bf16 compute.
    generator = LLGGenerator(cfg.model).to(device)
    generator_total, generator_trainable = count_parameters(generator)
    print(
        f"[generator] {generator_total / 1e6:.2f}M params "
        f"({generator_trainable / 1e6:.2f}M trainable), "
        "deterministic decoder (no noise input)"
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
        f"window {cfg.train.discriminator_window_frames} frames"
    )

    train_generator = torch.compile(generator) if cfg.train.compile else generator

    generator_optimizer = AdamW(
        generator.parameters(),
        lr=cfg.train.lr,
        betas=cfg.train.betas,
        weight_decay=cfg.train.weight_decay,
    )
    discriminator_optimizer = AdamW(
        discriminator.parameters(),
        lr=cfg.train.discriminator_learning_rate,
        betas=cfg.train.betas,
        weight_decay=cfg.train.weight_decay,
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
        stft_weight=cfg.train.stft_loss_weight,
        mel_weight=cfg.train.mel_loss_weight,
    ).to(device)
    generator_adversarial_criterion = HingeGeneratorAdversarialLoss()
    discriminator_adversarial_criterion = HingeDiscriminatorAdversarialLoss()
    feature_matching_criterion = FeatureMatchingLoss()

    out_dir = Path(cfg.train.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_logger = CSVLogger(out_dir / "logs", run_id=None)

    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    step = 0
    if cfg.train.resume:
        path = cfg.train.resume
        if path == "auto":
            path = str(out_dir / "latest.pt")
        if not Path(path).exists():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        state = torch.load(path, map_location="cpu", weights_only=False)
        try:
            generator.load_state_dict(state["generator"])
        except RuntimeError as exc:
            raise RuntimeError(
                f"checkpoint {path} is incompatible with this model definition; "
                "make sure it was produced by the same config."
            ) from exc
        discriminator.load_state_dict(state["discriminator"])
        generator_optimizer.load_state_dict(state["generator_optimizer"])
        discriminator_optimizer.load_state_dict(state["discriminator_optimizer"])
        generator_scheduler.load_state_dict(state["generator_scheduler"])
        discriminator_scheduler.load_state_dict(state["discriminator_scheduler"])
        step = int(state.get("step", 0))
        if "mel_stats" in state:
            mel_mean = state["mel_stats"].get("mean", mel_mean)
            mel_std = state["mel_stats"].get("std", mel_std)
        print(f"resumed from {path} at step {step}")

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
    hop_length = int(cfg.audio.hop_length)
    window_samples = int(cfg.train.discriminator_window_frames) * hop_length

    print(
        f"starting training at step {step}/{max_steps} "
        f"({len(train_loader.dataset)} files, {len(train_loader)} batches/epoch)"
    )

    try:
        while step < max_steps:
            for batch in train_loader:
                batch = batch.to(device, non_blocking=True)

                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    pred = train_generator(batch.mel, batch.mel_mask)
                # Crop a slice (a view, so the generator graph stays intact) and
                # only detach where the discriminator update needs it.
                real_segment, fake_segment = discriminator_window(
                    batch.wav, pred, batch.wav_lengths, window_samples
                )

                # ---------------------------------------------------------- #
                # 1. discriminator update
                # ---------------------------------------------------------- #
                # Both halves must stay differentiable: the hinge term on real
                # audio only teaches the discriminator to score real audio
                # higher if it is backpropagated, otherwise it is a constant and
                # the discriminator is only ever pushed to score fakes low. Both
                # halves also run under the same autocast, so the margin
                # compares outputs from one numerical regime.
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
                # 2. generator update (gradients flow through the discriminator)
                # ---------------------------------------------------------- #
                # Real features are recomputed from the discriminator that was
                # just updated, so feature matching compares two views of the
                # same weights instead of chasing a target one step old.
                with torch.no_grad(), torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16
                ):
                    _, real_features = discriminator(real_segment)

                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    reconstruction_loss, parts = reconstruction_criterion(
                        pred, batch.wav, batch.mel, batch.mel_mask
                    )
                    fake_scores, fake_features = discriminator(fake_segment)
                    adversarial_loss = generator_adversarial_criterion(fake_scores)
                    feature_matching_loss = feature_matching_criterion(
                        real_features, fake_features
                    )
                    generator_loss = (
                        reconstruction_loss
                        + cfg.train.adversarial_loss_weight * adversarial_loss
                        + cfg.train.feature_matching_loss_weight
                        * feature_matching_loss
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

                train_loss = float(generator_loss.detach().cpu())
                minutes_seen += float(batch.wav_lengths.sum()) / (
                    cfg.audio.sample_rate * 60.0
                )
                step += 1

                if step % cfg.train.log_every == 0:
                    epoch = step // max(1, len(train_loader)) + 1
                    print(
                        f"[train] epoch: {epoch} | step: {step} | "
                        f"minutes: {minutes_seen:.2f} | "
                        f"generator: {train_loss:.4f} | "
                        f"reconstruction: {parts['loss']:.4f} | "
                        f"adversarial: {float(adversarial_loss):.4f} | "
                        f"feature_matching: {float(feature_matching_loss):.4f} | "
                        f"discriminator: {float(discriminator_loss):.4f}"
                        f" (real {discriminator_parts['real']:.4f} / "
                        f"fake {discriminator_parts['fake']:.4f}) | "
                        f"lr: {generator_optimizer.param_groups[0]['lr']:.3e} | "
                        f"discriminator_lr: "
                        f"{discriminator_optimizer.param_groups[0]['lr']:.3e}"
                    )

                if step % cfg.train.eval_every == 0:
                    if val_loader is not None:
                        generator.eval()
                        val_loss = 0.0
                        val_count = 0
                        with torch.no_grad():
                            for vb in val_loader:
                                vb = vb.to(device, non_blocking=True)
                                with torch.autocast(
                                    device_type=device.type, dtype=torch.bfloat16
                                ):
                                    vpred = generator(vb.mel, vb.mel_mask)
                                    _, vparts = reconstruction_criterion(
                                        vpred,
                                        vb.wav,
                                        vb.mel,
                                        vb.mel_mask,
                                    )
                                bs = vb.mel.size(0)
                                val_loss += float(vparts["loss"]) * bs
                                val_count += bs
                        generator.train()

                        val_loss = val_loss / max(val_count, 1)
                        epoch = step // max(1, len(train_loader)) + 1
                        csv_logger.log(
                            epoch,
                            step,
                            generator_loss=train_loss,
                            reconstruction_loss=parts["loss"],
                            adversarial_loss=float(adversarial_loss),
                            feature_matching_loss=float(feature_matching_loss),
                            discriminator_loss=float(discriminator_loss),
                            val_reconstruction_loss=val_loss,
                            generator_learning_rate=generator_optimizer.param_groups[0]["lr"],
                            discriminator_learning_rate=discriminator_optimizer.param_groups[0]["lr"],
                        )
                        print(
                            f"[val] step: {step} | "
                            f"val_reconstruction_loss: {val_loss:.4f}"
                        )

                save_interval = cfg.train.save_every or cfg.train.eval_every
                if step % save_interval == 0:
                    save(f"step_{step:07d}.pt")

                if step >= max_steps:
                    break

            if step >= max_steps:
                break

    except KeyboardInterrupt:
        print("interrupted - saving checkpoint")
        save("interrupt.pt")
    finally:
        save("latest.pt")
        csv_logger.close()

    print("training done")


if __name__ == "__main__":
    main()
