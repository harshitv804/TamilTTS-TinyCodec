"""Training / validation loop for the LLG vocoder."""
from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from .audio import load_mel_stats, save_audio
from .config import Config
from .data import (
    HFVocoderDataset,
    VocoderCollator,
    VocoderDataset,
    load_hf_dataset,
    load_local_dataset,
)
from .losses import GeneratorLoss
from .model import LLGGenerator
from .utils import (
    AverageMeter,
    Logger,
    ModelEma,
    autocast_dtype,
    count_parameters,
    seed_worker,
    set_seed,
)

__all__ = ["Trainer"]


class Trainer:
    def __init__(self, cfg: Config, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.out_dir = Path(cfg.train.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "samples").mkdir(exist_ok=True)

        self.logger = Logger(self.out_dir)

        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        self.mel_mean, self.mel_std = load_mel_stats(
            cfg.data.stats_path, cfg.audio.mel_mean, cfg.audio.mel_std
        )

        self._source_cache: dict[str, object] = {}
        self.train_dataset = self._build_dataset(train=True)
        self.val_dataset = self._build_dataset(train=False)
        self.train_loader = self._build_loader(self.train_dataset, train=True)
        self.val_loader = (
            self._build_loader(self.val_dataset, train=False)
            if self.val_dataset is not None
            else None
        )

        self.model = LLGGenerator(cfg.model).to(device)
        total, trainable = count_parameters(self.model)
        self.logger.info(
            f"LLGGenerator: {total / 1e6:.2f}M params ({trainable / 1e6:.2f}M trainable)"
        )
        self.train_model = torch.compile(self.model) if cfg.train.compile else self.model

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=cfg.train.lr,
            betas=cfg.train.betas,
            weight_decay=cfg.train.weight_decay,
        )
        self.scheduler = LambdaLR(self.optimizer, lr_lambda=self._lr_lambda)

        self.amp_dtype = autocast_dtype(cfg.train.amp_dtype)
        if self.amp_dtype == torch.float16 and device.type != "cuda":
            self.logger.info("fp16 autocast is CUDA-only; falling back to bf16")
            self.amp_dtype = torch.bfloat16

        use_scaler = self.amp_dtype == torch.float16 and device.type == "cuda"
        try:
            self.scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)
        except (TypeError, RuntimeError):
            self.scaler = torch.amp.GradScaler("cuda", enabled=False)

        self.ema = ModelEma(self.model, decay=cfg.train.ema_decay)
        self.criterion = GeneratorLoss(
            cfg.audio,
            mel_mean=self.mel_mean,
            mel_std=self.mel_std,
            lambda_stft=cfg.train.lambda_stft,
            lambda_mel=cfg.train.lambda_mel,
        ).to(device)

        self.step = 0
        self._last_log_time = time.time()
        self._last_log_step = 0

        (self.out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

        if cfg.train.resume:
            self._resume(cfg.train.resume)

    # ------------------------------------------------------------------ #
    # Setup helpers
    # ------------------------------------------------------------------ #
    def _build_dataset(self, train: bool):
        cfg = self.cfg
        data = cfg.data

        if data.dataset_dir:
            return self._wrap_hf(self._local_split(train), train)

        if data.hf_dataset:
            dataset = self._hf_train() if train else self._hf_val()
            if dataset is None:
                return None
            return self._wrap_hf(dataset, train)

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
            mel_mean=self.mel_mean,
            mel_std=self.mel_std,
            extensions=data.extensions,
        )

    def _wrap_hf(self, dataset, train: bool) -> HFVocoderDataset:
        cfg = self.cfg
        data = cfg.data
        return HFVocoderDataset(
            dataset=dataset,
            audio_cfg=cfg.audio,
            audio_column=data.hf_audio_column,
            path_column=data.hf_path_column,
            segment_frames=data.segment_frames if train else None,
            random_crop=train,
            min_frames=data.min_frames,
            max_frames=None if train else data.val_max_frames,
            mel_mean=self.mel_mean,
            mel_std=self.mel_std,
        )

    # ---- local DatasetDict / Dataset (load_from_disk) ---------------- #
    def _local_source(self):
        if "local" not in self._source_cache:
            self._source_cache["local"] = load_local_dataset(
                self.cfg.data.dataset_dir
            )
        return self._source_cache["local"]

    def _local_split(self, train: bool):
        data = self.cfg.data
        raw = self._local_source()

        # ``load_from_disk`` returns a DatasetDict when splits were saved and a
        # single Dataset otherwise. DatasetDict subclasses dict; Dataset has no
        # ``keys``.
        is_dict = hasattr(raw, "keys")

        if is_dict:
            split = data.dataset_train_split if train else data.dataset_val_split
            if split and split in raw:
                return raw[split]
            if train:
                raise KeyError(
                    f"split {data.dataset_train_split!r} not found in "
                    f"{data.dataset_dir!r}; available splits: {list(raw.keys())}"
                )
            base = raw[data.dataset_train_split]
        else:
            if train:
                return raw
            base = raw

        return base.train_test_split(
            test_size=data.dataset_val_fraction, seed=self.cfg.train.seed
        )["test"]

    # ---- HuggingFace Hub (load_dataset) ------------------------------ #
    def _hf_split(self, split: str):
        if split not in self._source_cache:
            data = self.cfg.data
            self._source_cache[split] = load_hf_dataset(
                data.hf_dataset,
                data.hf_config,
                split=split,
                cache_dir=data.hf_cache_dir,
            )
        return self._source_cache[split]

    def _hf_train(self):
        return self._hf_split(self.cfg.data.hf_train_split)

    def _hf_val(self):
        data = self.cfg.data
        if data.hf_val_split:
            return self._hf_split(data.hf_val_split)

        # No explicit validation split: hold out a fraction of the train split.
        train = self._hf_split(data.hf_train_split)
        return train.train_test_split(
            test_size=data.hf_val_fraction, seed=self.cfg.train.seed
        )["test"]

    def _build_loader(self, dataset, train: bool) -> DataLoader:
        cfg = self.cfg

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
            pin_memory=self.device.type == "cuda",
            worker_init_fn=seed_worker,
            generator=generator,
        )
        if cfg.train.num_workers > 0:
            kwargs["persistent_workers"] = True
            kwargs["prefetch_factor"] = 2

        return DataLoader(dataset, **kwargs)

    def _lr_lambda(self, step: int) -> float:
        warmup = self.cfg.train.warmup_steps
        max_steps = self.cfg.train.max_steps
        min_ratio = self.cfg.train.min_lr_ratio

        if step < warmup:
            return (step + 1) / max(1, warmup)

        progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    def _autocast(self):
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_dtype is not None,
        )

    # ------------------------------------------------------------------ #
    # Checkpointing
    # ------------------------------------------------------------------ #
    def _checkpoint(self) -> dict:
        return {
            "step": self.step,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "ema": self.ema.state_dict(),
            "mel_stats": {"mean": self.mel_mean, "std": self.mel_std},
            "config": self.cfg.to_dict(),
        }

    def _save(self, name: str) -> Path:
        path = self.out_dir / name
        tmp = self.out_dir / f".{name}.tmp"
        torch.save(self._checkpoint(), tmp)
        os.replace(tmp, path)
        return path

    def _rotate_checkpoints(self) -> None:
        keep = self.cfg.train.keep_last
        files = sorted(self.out_dir.glob("step_*.pt"), key=lambda p: p.stat().st_mtime)
        while len(files) > keep:
            files.pop(0).unlink(missing_ok=True)

    def _resume(self, path: str) -> None:
        if path == "auto":
            path = str(self.out_dir / "latest.pt")
        if not Path(path).exists():
            raise FileNotFoundError(f"checkpoint not found: {path}")

        state = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if "scaler" in state:
            self.scaler.load_state_dict(state["scaler"])
        if "ema" in state:
            self.ema.load_state_dict(state["ema"])
            self.ema.to(self.device)
        self.step = int(state.get("step", 0))
        self._last_log_step = self.step
        self._last_log_time = time.time()
        self.logger.info(f"resumed from {path} at step {self.step}")

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def _optimizer_step(self) -> float:
        if self.scaler.is_enabled():
            self.scaler.unscale_(self.optimizer)

        if self.cfg.train.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.train.grad_clip
            )
        else:
            # max_norm=0 would zero the gradients; inf just measures the norm
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), float("inf")
            )
        if self.scaler.is_enabled():
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()
        self.ema.update(self.model)
        return float(grad_norm)

    def train(self) -> None:
        cfg = self.cfg.train
        accum = cfg.grad_accum
        self.model.train()

        meters: dict[str, AverageMeter] = defaultdict(AverageMeter)
        grad_meter = AverageMeter()
        micro = 0
        step = self.step

        self.logger.info(
            f"starting training at step {step}/{cfg.max_steps} "
            f"({len(self.train_loader.dataset)} files, {len(self.train_loader)} batches/epoch)"
        )

        try:
            while step < cfg.max_steps:
                for batch in self.train_loader:
                    batch = batch.to(self.device, non_blocking=True)

                    with self._autocast():
                        pred = self.train_model(batch.mel, batch.mel_mask)
                        loss, parts = self.criterion(
                            pred,
                            batch.wav,
                            batch.mel,
                            batch.mel_mask,
                            batch.wav_lengths,
                        )

                    scaled = loss / accum
                    if not torch.isfinite(scaled):
                        self.logger.info(f"non-finite loss at step {step}; skipping batch")
                        self.optimizer.zero_grad(set_to_none=True)
                        micro = 0
                        continue

                    self.scaler.scale(scaled).backward()
                    micro += 1

                    for key, value in parts.items():
                        meters[key].update(value)

                    if micro % accum != 0:
                        continue

                    grad_meter.update(self._optimizer_step())
                    step += 1
                    self.step = step

                    if step % cfg.log_every == 0:
                        self._log_train(step, meters, grad_meter)
                    if step % cfg.eval_every == 0 and self.val_loader is not None:
                        self._validate(step)
                    if step % cfg.save_every == 0:
                        self._save(f"step_{step:07d}.pt")
                        self._rotate_checkpoints()
                    if step >= cfg.max_steps:
                        break

        except KeyboardInterrupt:
            self.logger.info("interrupted - saving checkpoint")
            self._save("interrupt.pt")
        finally:
            self._save("latest.pt")
            self.logger.close()

    def _log_train(
        self,
        step: int,
        meters: dict[str, AverageMeter],
        grad_meter: AverageMeter,
    ) -> None:
        now = time.time()
        elapsed = max(now - self._last_log_time, 1e-6)
        steps = max(step - self._last_log_step, 1)
        step_time = elapsed / steps
        self._last_log_time = now
        self._last_log_step = step

        metrics = {f"train/{k}": meter.avg for k, meter in meters.items()}
        metrics["train/grad_norm"] = grad_meter.avg
        metrics["train/lr"] = self.optimizer.param_groups[0]["lr"]
        metrics["meta/sec_per_step"] = step_time
        metrics["meta/step"] = step

        self.logger.log(step, metrics)
        summary = " ".join(
            f"{k.split('/')[-1]}={v:.4f}"
            for k, v in metrics.items()
            if k.startswith("train/")
        )
        self.logger.info(f"step {step}: {summary} ({step_time * 1000:.0f} ms/step)")

        for meter in meters.values():
            meter.reset()
        grad_meter.reset()

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _validate(self, step: int) -> None:
        if self.val_loader is None:
            return

        self.model.eval()
        meters: dict[str, AverageMeter] = defaultdict(AverageMeter)
        sample = None

        with self.ema.average_parameters(self.model):
            for batch in self.val_loader:
                batch = batch.to(self.device, non_blocking=True)
                with self._autocast():
                    pred = self.model(batch.mel, batch.mel_mask)
                    _, parts = self.criterion(
                        pred,
                        batch.wav,
                        batch.mel,
                        batch.mel_mask,
                        batch.wav_lengths,
                    )

                for key, value in parts.items():
                    meters[key].update(value, batch.mel.size(0))

                if sample is None:
                    sample = (batch, pred)

        self.model.train()

        metrics = {f"val/{k}": meter.avg for k, meter in meters.items()}
        self.logger.log(step, metrics)
        self.logger.info(
            "val " + " ".join(f"{k.split('/')[-1]}={v:.4f}" for k, v in metrics.items())
        )

        if sample is not None:
            self._save_samples(step, *sample)

    def _save_samples(self, step: int, batch, pred: torch.Tensor) -> None:
        sr = self.cfg.audio.sample_rate
        index = 0
        n = int(batch.wav_lengths[index].item())

        pred_wav = pred[index, 0, :n].detach().float().cpu()
        target_wav = batch.wav[index, 0, :n].detach().float().cpu()

        save_audio(self.out_dir / "samples" / f"step_{step:07d}_pred.wav", pred_wav, sr)
        save_audio(
            self.out_dir / "samples" / f"step_{step:07d}_target.wav", target_wav, sr
        )
        self.logger.audio("val/pred", pred_wav, sr, step)


def train_from_config(cfg: Config, device: torch.device) -> None:
    set_seed(cfg.train.seed)
    Trainer(cfg, device).train()
