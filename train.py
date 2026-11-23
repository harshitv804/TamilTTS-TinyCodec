"""Training entrypoint for the LLG neural vocoder.

Run from the package directory, e.g.::

    python train.py
    python train.py model.dim=256 train.batch_size=8 data.train_dir=data/train
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

# Make the package importable when this file is run as a script from the
# package directory (flat-package layout: parent dir must be on sys.path).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from vocoder.audio import load_mel_stats, save_audio
from vocoder.csv_logger import CSVLogger
from vocoder.config import Config, apply_overrides
from vocoder.data import (
    HFVocoderDataset,
    VocoderCollator,
    VocoderDataset,
    load_hf_dataset,
    load_local_dataset,
)
from vocoder.losses import GeneratorLoss
from vocoder.model import LLGGenerator
from vocoder.utils import (
    AverageMeter,
    Logger,
    ModelEma,
    autocast_dtype,
    count_parameters,
    seed_worker,
    set_seed,
)

__all__ = ["main", "train_from_config"]


# --------------------------------------------------------------------------- #
# Setup helpers
# --------------------------------------------------------------------------- #
def build_datasets(cfg, mel_mean, mel_std):
    data = cfg.data
    source_cache: dict = {}

    def local_source():
        if "local" not in source_cache:
            source_cache["local"] = load_local_dataset(data.dataset_dir)
        return source_cache["local"]

    def hf_split(split):
        if split not in source_cache:
            source_cache[split] = load_hf_dataset(
                data.hf_dataset,
                data.hf_config,
                split=split,
                cache_dir=data.hf_cache_dir,
            )
        return source_cache[split]

    def wrap_hf(dataset, train):
        return HFVocoderDataset(
            dataset=dataset,
            audio_cfg=cfg.audio,
            audio_column=data.hf_audio_column,
            path_column=data.hf_path_column,
            segment_frames=data.segment_frames if train else None,
            random_crop=train,
            min_frames=data.min_frames,
            max_frames=None if train else data.val_max_frames,
            mel_mean=mel_mean,
            mel_std=mel_std,
        )

    def build(train):
        if data.dataset_dir:
            raw = local_source()
            is_dict = hasattr(raw, "keys")
            if is_dict:
                split = data.dataset_train_split if train else data.dataset_val_split
                if split and split in raw:
                    ds = raw[split]
                elif train:
                    raise KeyError(
                        f"split {data.dataset_train_split!r} not found in "
                        f"{data.dataset_dir!r}; available splits: {list(raw.keys())}"
                    )
                else:
                    base = raw[data.dataset_train_split]
                    ds = base.train_test_split(
                        test_size=data.dataset_val_fraction, seed=cfg.train.seed
                    )["test"]
            else:
                if train:
                    ds = raw
                else:
                    base = raw
                    ds = base.train_test_split(
                        test_size=data.dataset_val_fraction, seed=cfg.train.seed
                    )["test"]
            return wrap_hf(ds, train)

        if data.hf_dataset:
            if train:
                ds = hf_split(data.hf_train_split)
            else:
                if data.hf_val_split:
                    ds = hf_split(data.hf_val_split)
                else:
                    train_ds = hf_split(data.hf_train_split)
                    ds = train_ds.train_test_split(
                        test_size=data.hf_val_fraction, seed=cfg.train.seed
                    )["test"]
            return wrap_hf(ds, train)

        root = data.train_dir if train else data.val_dir
        if not root:
            return None
        return VocoderDataset(
            root=root,
            audio_cfg=cfg.audio,
            segment_frames=data.segment_frames if train else None,
            random_crop=train,
            min_frames=data.min_frames,
            max_frames=None if train else data.val_max_frames,
            mel_mean=mel_mean,
            mel_std=mel_std,
            extensions=data.extensions,
        )

    train_dataset = build(True)
    val_dataset = build(False)
    return train_dataset, val_dataset


def build_loader(cfg, dataset, train, device, mel_mean, mel_std):
    if len(dataset) == 0:
        raise RuntimeError(f"{'training' if train else 'validation'} dataset is empty")
    if train and len(dataset) < cfg.train.batch_size:
        raise RuntimeError(
            f"training set has {len(dataset)} files but batch_size is "
            f"{cfg.train.batch_size}; lower batch_size or add data"
        )

    generator = torch.Generator()
    generator.manual_seed(cfg.train.seed + (0 if train else 1))

    kwargs = dict(
        batch_size=cfg.train.batch_size,
        shuffle=train,
        drop_last=train,
        num_workers=cfg.train.num_workers,
        collate_fn=VocoderCollator(cfg.audio.hop_length),
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        generator=generator,
    )
    if cfg.train.num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2

    return DataLoader(dataset, **kwargs)


# --------------------------------------------------------------------------- #
# LR schedule
# --------------------------------------------------------------------------- #
def lr_lambda_factory(cfg):
    warmup = cfg.train.warmup_steps
    max_steps = cfg.train.max_steps
    min_ratio = cfg.train.min_lr_ratio

    def fn(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return fn


# --------------------------------------------------------------------------- #
# Checkpointing
# --------------------------------------------------------------------------- #
def save_checkpoint(path, model, optimizer, scheduler, ema, step, mel_mean, mel_std, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "ema": ema.state_dict(),
            "mel_stats": {"mean": mel_mean, "std": mel_std},
            "config": cfg.to_dict(),
        },
        tmp,
    )
    os.replace(tmp, path)


def load_checkpoint(path, model, optimizer, scheduler, ema, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if "ema" in state:
        ema.load_state_dict(state["ema"])
        ema.to(device)
    step = int(state.get("step", 0))
    mel_stats = state.get("mel_stats", {})
    return step, mel_stats


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(cfg: Config | None = None) -> None:
    if cfg is None:
        cfg = Config()
    if len(sys.argv) > 1:
        apply_overrides(cfg, sys.argv[1:])
    cfg.validate()

    print(f"[config] {cfg}")

    torch.set_default_dtype(torch.float32)
    set_seed(cfg.train.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    mel_mean, mel_std = load_mel_stats(cfg.data.stats_path, cfg.audio.mel_mean, cfg.audio.mel_std)

    train_dataset, val_dataset = build_datasets(cfg, mel_mean, mel_std)
    if train_dataset is None:
        raise RuntimeError("no training dataset configured")

    train_loader = build_loader(cfg, train_dataset, True, device, mel_mean, mel_std)
    val_loader = (
        build_loader(cfg, val_dataset, False, device, mel_mean, mel_std)
        if val_dataset is not None
        else None
    )

    model = LLGGenerator(cfg.model).to(device)
    total, trainable = count_parameters(model)
    print(f"[model] {total / 1e6:.2f}M params ({trainable / 1e6:.2f}M trainable)")

    train_model = torch.compile(model) if cfg.train.compile else model

    optimizer = AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        betas=cfg.train.betas,
        weight_decay=cfg.train.weight_decay,
    )

    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda_factory(cfg))

    amp_dtype = autocast_dtype(cfg.train.amp_dtype)
    if amp_dtype == torch.float16 and device.type != "cuda":
        print("fp16 autocast is CUDA-only; falling back to bf16")
        amp_dtype = torch.bfloat16

    # bf16 mixed precision only; no GradScaler required.
    ema = ModelEma(model, decay=cfg.train.ema_decay)

    criterion = GeneratorLoss(
        cfg.audio,
        mel_mean=mel_mean,
        mel_std=mel_std,
        lambda_stft=cfg.train.lambda_stft,
        lambda_mel=cfg.train.lambda_mel,
    ).to(device)

    out_dir = Path(cfg.train.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "samples").mkdir(exist_ok=True)
    csv_logger = CSVLogger(out_dir / "logs", run_id=None)
    print(f"LLGGenerator: {total / 1e6:.2f}M params")

    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    step = 0
    if cfg.train.resume:
        path = cfg.train.resume
        if path == "auto":
            path = str(out_dir / "latest.pt")
        if not Path(path).exists():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        state = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if "ema" in state:
            ema.load_state_dict(state["ema"])
            ema.to(device)
        step = int(state.get("step", 0))
        if "mel_stats" in state:
            mel_mean = state["mel_stats"].get("mean", mel_mean)
            mel_std = state["mel_stats"].get("std", mel_std)
        print(f"resumed from {path} at step {step}")

    def autocast():
        return torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_dtype is not None,
        )

    def save(name):
        path = out_dir / name
        tmp = out_dir / f".{name}.tmp"
        torch.save(
            {
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "ema": ema.state_dict(),
                "mel_stats": {"mean": mel_mean, "std": mel_std},
                "config": cfg.to_dict(),
            },
            tmp,
        )
        os.replace(tmp, path)
        return path

    def rotate_checkpoints():
        keep = cfg.train.keep_last
        files = sorted(out_dir.glob("step_*.pt"), key=lambda p: p.stat().st_mtime)
        while len(files) > keep:
            files.pop(0).unlink(missing_ok=True)

    max_steps = cfg.train.max_steps
    accum = cfg.train.grad_accum

    model.train()
    meters: dict = defaultdict(AverageMeter)
    grad_meter = AverageMeter()
    micro = 0

    print(
        f"starting training at step {step}/{max_steps} "
        f"({len(train_loader.dataset)} files, {len(train_loader)} batches/epoch)"
    )

    last_log_time = time.time()
    last_log_step = step

    try:
        while step < max_steps:
            for batch in train_loader:
                batch = batch.to(device, non_blocking=True)

                with autocast():
                    pred = train_model(batch.mel, batch.mel_mask)
                    loss, parts = criterion(
                        pred,
                        batch.wav,
                        batch.mel,
                        batch.mel_mask,
                        batch.wav_lengths,
                    )

                scaled = loss / accum
                if not torch.isfinite(scaled):
                    print(f"non-finite loss at step {step}; skipping batch")
                    optimizer.zero_grad(set_to_none=True)
                    micro = 0
                    continue

                scaled.backward()
                micro += 1

                for key, value in parts.items():
                    meters[key].update(value)

                if micro % accum != 0:
                    continue

                # optimizer step
                if cfg.train.grad_clip > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), cfg.train.grad_clip
                    )
                else:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float("inf")
                    )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                ema.update(model)

                grad_meter.update(float(grad_norm))
                step += 1

                if step % cfg.train.log_every == 0:
                    now = time.time()
                    elapsed = max(now - last_log_time, 1e-6)
                    steps = max(step - last_log_step, 1)
                    step_time = elapsed / steps
                    last_log_time = now
                    last_log_step = step
                    metrics = {f"train/{k}": m.avg for k, m in meters.items()}
                    metrics["train/grad_norm"] = grad_meter.avg
                    metrics["train/lr"] = optimizer.param_groups[0]["lr"]
                    metrics["meta/sec_per_step"] = step_time
                    metrics["meta/step"] = step
                    epoch = step // max(1, len(train_loader)) + 1
                    csv_logger.log(
                        epoch,
                        step,
                        {"lm_loss": meters["loss"].avg, "lr": optimizer.param_groups[0]["lr"]},
                        val_lm_loss=None,
                    )
                    summary = " ".join(
                        f"{k.split('/')[-1]}={v:.4f}"
                        for k, v in metrics.items()
                        if k.startswith("train/")
                    )
                    print(f"step {step}: {summary} ({step_time * 1000:.0f} ms/step)")
                    for m in meters.values():
                        m.reset()
                    grad_meter.reset()

                if step % cfg.train.eval_every == 0 and val_loader is not None:
                    model.eval()
                    vmeters = defaultdict(AverageMeter)
                    sample = None
                    with ema.average_parameters(model):
                        for vb in val_loader:
                            vb = vb.to(device, non_blocking=True)
                            with autocast():
                                vpred = model(vb.mel, vb.mel_mask)
                                _, vparts = criterion(
                                    vpred,
                                    vb.wav,
                                    vb.mel,
                                    vb.mel_mask,
                                    vb.wav_lengths,
                                )
                            for key, value in vparts.items():
                                vmeters[key].update(value, vb.mel.size(0))
                            if sample is None:
                                sample = (vb, vpred)
                    model.train()
                    vmetrics = {f"val/{k}": m.avg for k, m in vmeters.items()}
                    val_loss = vmeters["loss"].avg
                    epoch = step // max(1, len(train_loader)) + 1
                    csv_logger.log(
                        epoch,
                        step,
                        {"lm_loss": meters["loss"].avg if meters else val_loss, "lr": optimizer.param_groups[0]["lr"]},
                        val_lm_loss=val_loss,
                    )
                    print(
                        "val " + " ".join(f"{k.split('/')[-1]}={v:.4f}" for k, v in vmetrics.items())
                    )
                    if sample is not None:
                        batch, pred = sample
                        sr = cfg.audio.sample_rate
                        index = 0
                        n = int(batch.wav_lengths[index].item())
                        pred_wav = pred[index, 0, :n].detach().float().cpu()
                        target_wav = batch.wav[index, 0, :n].detach().float().cpu()
                        save_audio(out_dir / "samples" / f"step_{step:07d}_pred.wav", pred_wav, sr)
                        save_audio(out_dir / "samples" / f"step_{step:07d}_target.wav", target_wav, sr)
                        logger.audio("val/pred", pred_wav, sr, step)

                if step % cfg.train.save_every == 0:
                    save(f"step_{step:07d}.pt")
                    rotate_checkpoints()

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


def train_from_config(cfg, device):
    # compatibility shim
    main(cfg)


if __name__ == "__main__":
    main()
