"""Utilities: seeding, EMA, logging, meters."""
from __future__ import annotations

import json
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

__all__ = [
    "set_seed",
    "seed_worker",
    "count_parameters",
    "AverageMeter",
    "ModelEma",
    "Logger",
    "autocast_dtype",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    """Deterministic dataloader worker seeding."""
    base = torch.initial_seed() % (2**32)
    random.seed(base + worker_id)
    np.random.seed((base + worker_id) % (2**32 - 1))
    torch.set_num_threads(1)


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def autocast_dtype(name: str) -> torch.dtype | None:
    name = name.lower()
    if name == "off":
        return None
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    raise ValueError(f"unknown amp_dtype {name!r}")


class AverageMeter:
    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / max(self.count, 1)

    def reset(self) -> None:
        self.total = 0.0
        self.count = 0


class ModelEma:
    """Exponential moving average of floating point model state."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.num_updates += 1
        # ramp the decay so the EMA is not dominated by random init
        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        for key, value in model.state_dict().items():
            if key not in self.shadow:
                continue
            shadow = self.shadow[key]
            value = value.detach().to(device=shadow.device, dtype=shadow.dtype)
            shadow.mul_(decay).add_(value, alpha=1.0 - decay)

    def to(self, device: torch.device) -> "ModelEma":
        self.shadow = {k: v.to(device) for k, v in self.shadow.items()}
        return self

    @contextmanager
    def average_parameters(self, model: torch.nn.Module) -> Iterator[None]:
        """Temporarily swap in EMA weights, restoring originals afterwards."""
        state = model.state_dict()
        backup = {k: v.detach().clone() for k, v in state.items() if k in self.shadow}
        averaged = {
            k: self.shadow[k].to(device=state[k].device, dtype=state[k].dtype)
            for k in backup
        }
        model.load_state_dict({**state, **averaged})
        try:
            yield
        finally:
            model.load_state_dict({**model.state_dict(), **backup})

    def state_dict(self) -> dict:
        return {"shadow": self.shadow, "num_updates": self.num_updates}

    def load_state_dict(self, state: dict) -> None:
        self.shadow = {k: v.detach().clone() for k, v in state["shadow"].items()}
        self.num_updates = int(state.get("num_updates", 0))


class Logger:
    """TensorBoard when available, always appends JSONL metrics next to the run."""

    def __init__(self, log_dir: str | Path, enable_tensorboard: bool = True):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.log_dir / "metrics.jsonl"

        self.writer = None
        if enable_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(str(self.log_dir))
            except Exception:
                self.writer = None

    def info(self, message: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        print(f"[{stamp}] {message}", flush=True)

    def log(self, step: int, metrics: dict[str, float]) -> None:
        if self.writer is not None:
            for key, value in metrics.items():
                self.writer.add_scalar(key, value, step)

        row = {"step": int(step), **{k: float(v) for k, v in metrics.items()}}
        with self.metrics_path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")

    def audio(self, tag: str, wav: torch.Tensor, sample_rate: int, step: int) -> None:
        if self.writer is None:
            return
        wav = wav.detach().float().cpu().reshape(1, -1).clamp_(-1.0, 1.0)
        self.writer.add_audio(tag, wav, step, sample_rate=sample_rate)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
