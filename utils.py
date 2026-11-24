"""Utilities: seeding, logging."""
from __future__ import annotations

import random

import numpy as np
import torch

__all__ = [
    "set_seed",
    "seed_worker",
    "count_parameters",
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


