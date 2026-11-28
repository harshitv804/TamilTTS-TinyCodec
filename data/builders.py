"""Dataset and dataloader construction for vocoder training."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from ..utils import seed_worker
from .collate import VocoderCollator
from .dataset import HFVocoderDataset, VocoderDataset, load_local_dataset

__all__ = ["build_datasets", "build_loader"]


def build_datasets(cfg, mel_mean, mel_std):
    data = cfg.data
    source_cache: dict[str, object] = {}

    def local_source(path):
        key = str(path)
        if key not in source_cache:
            source_cache[key] = load_local_dataset(key)
        return source_cache[key]

    def pick_split(raw, train, path):
        """Select train/val rows from a DatasetDict or a single Dataset."""
        if hasattr(raw, "keys"):
            split = data.dataset_train_split if train else data.dataset_val_split
            if split and split in raw:
                return raw[split]
            if train:
                raise KeyError(
                    f"split {data.dataset_train_split!r} not found in "
                    f"{path!r}; available splits: {list(raw.keys())}"
                )
            base = raw[data.dataset_train_split]
            return base.train_test_split(
                test_size=data.dataset_val_fraction, seed=cfg.train.seed
            )["test"]

        if train:
            return raw
        return raw.train_test_split(
            test_size=data.dataset_val_fraction, seed=cfg.train.seed
        )["test"]

    def wrap_local(dataset, train):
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
        if train:
            if data.dataset_dir:
                raw = local_source(data.dataset_dir)
                return wrap_local(pick_split(raw, True, data.dataset_dir), True)
            root = data.train_dir
        else:
            if data.val_dataset_dir:
                raw = local_source(data.val_dataset_dir)
                ds = (
                    pick_split(raw, False, data.val_dataset_dir)
                    if hasattr(raw, "keys")
                    else raw
                )
                return wrap_local(ds, False)
            if data.dataset_dir:
                raw = local_source(data.dataset_dir)
                return wrap_local(pick_split(raw, False, data.dataset_dir), False)
            root = data.val_dir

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


def build_loader(cfg, dataset, train, device):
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
