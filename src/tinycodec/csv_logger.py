"""CSV logging for the training loop."""

from __future__ import annotations

import csv
import time
from pathlib import Path

__all__ = ["CSVLogger"]


class CSVLogger:
    """Appends one row per evaluation to ``<log_dir>/run_<id>.csv``."""

    COLUMNS = [
        "run_id",
        "epoch",
        "step",
        "generator_loss",
        "reconstruction_loss",
        "wav_loss",
        "stft_loss",
        "mel_loss",
        "vq_loss",
        "commitment_loss",
        "codebook_loss",
        "adversarial_loss",
        "feature_matching_loss",
        "codebook_active_ratio",
        "val_codebook_active_ratio",
        "discriminator_loss",
        "val_reconstruction_loss",
        "val_wav_loss",
        "val_stft_loss",
        "val_mel_loss",
        "generator_learning_rate",
        "discriminator_learning_rate",
    ]

    def __init__(
        self,
        log_dir: str | Path = "logs",
        run_id: str | None = None,
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.run_id = run_id if run_id is not None else str(int(time.time()))
        self.path = self.log_dir / f"run_{self.run_id}.csv"
        exists = self.path.exists() and self.path.stat().st_size > 0

        self.file = self.path.open("a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=self.COLUMNS)

        if not exists:
            self.writer.writeheader()
            self.file.flush()

        print(f"[csv] Logging to {self.path}")

    def log(self, epoch: int, step: int, **values: float) -> None:
        unknown = set(values) - set(self.COLUMNS)
        if unknown:
            raise ValueError(f"unknown log columns: {sorted(unknown)}")

        row = {column: "" for column in self.COLUMNS}
        row["run_id"] = self.run_id
        row["epoch"] = epoch
        row["step"] = step
        row.update({key: float(value) for key, value in values.items()})
        self.writer.writerow(row)
        self.file.flush()

    def close(self) -> None:
        self.file.close()
