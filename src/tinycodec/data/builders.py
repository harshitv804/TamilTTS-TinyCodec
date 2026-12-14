"""Dataset and dataloader construction for neural audio codec training."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..utils import seed_worker
from .collate import CodecCollator
from .dataset import CodecDataset, HFCodecDataset, load_local_dataset

__all__ = ["build_datasets", "build_loader"]


def _is_saved_hf_dataset(path: str | Path) -> bool:
    p = Path(path)
    return (p / "dataset_info.json").is_file() or (p / "dataset_dict.json").is_file()


def _unwrap_dataset(raw, train: bool, path: str | Path):
    if not hasattr(raw, "keys"):
        return raw
    candidates = ("train",) if train else ("validation", "val", "test")
    for name in candidates:
        if name in raw:
            return raw[name]
    raise KeyError(
        f"{path!r} is a DatasetDict without expected split {candidates}. "
        f"Available splits: {list(raw.keys())}"
    )


def build_datasets(cfg, mel_mean: float | None = None, mel_std: float | None = None):
    del mel_mean, mel_std  # Kept for signature compatibility. Waveforms are loaded raw.
    data = cfg.data
    sample_rate = int(cfg.model.sample_rate)
    hop_length = int(cfg.model.hop_length)

    def build(root: str | None, train: bool):
        if not root:
            return None
        if _is_saved_hf_dataset(root):
            ds = _unwrap_dataset(load_local_dataset(root), train, root)
            return HFCodecDataset(
                dataset=ds,
                sample_rate=sample_rate,
                hop_length=hop_length,
                audio_column=data.hf_audio_column,
                segment_frames=data.segment_frames if train else None,
                random_crop=train,
                min_frames=data.min_frames,
                max_frames=None if train else data.val_max_frames,
            )
        return CodecDataset(
            root=root,
            sample_rate=sample_rate,
            hop_length=hop_length,
            segment_frames=data.segment_frames if train else None,
            random_crop=train,
            min_frames=data.min_frames,
            max_frames=None if train else data.val_max_frames,
            extensions=data.extensions,
        )

    train_dataset = build(data.train_dir, True)
    val_dataset = build(data.val_dir, False)
    return train_dataset, val_dataset


def build_loader(cfg, dataset, train, device):
    if len(dataset) == 0:
        raise RuntimeError(f"{'training' if train else 'validation'} dataset is empty")
    if train and len(dataset) < cfg.train.batch_size:
        raise RuntimeError(
            f"training set has {len(dataset)} files but batch_size is "
            f"{cfg.train.batch_size}. Lower batch_size or add data."
        )

    generator = torch.Generator()
    generator.manual_seed(cfg.train.seed + (0 if train else 1))

    kwargs = dict(
        batch_size=cfg.train.batch_size,
        shuffle=train,
        drop_last=train,
        num_workers=cfg.train.num_workers,
        collate_fn=CodecCollator(cfg.model.hop_length),
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        generator=generator,
    )
    if cfg.train.num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2

    return DataLoader(dataset, **kwargs)
