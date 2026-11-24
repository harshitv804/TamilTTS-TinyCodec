"""Configuration objects for the LLG neural vocoder.

Hyper-parameters live in nested dataclasses so the whole config can be stored in
a checkpoint and rebuilt at inference time. Values can be overridden from the
command line with ``key=value`` pairs, e.g.::

    python train.py model.dim=256 model.n_heads=8 train.batch_size=8

Nested keys use dots (``audio.hop_length``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

__all__ = [
    "LLGConfig",
    "AudioConfig",
    "DataConfig",
    "TrainConfig",
    "Config",
    "apply_overrides",
]


@dataclass
class LLGConfig:
    # --- input
    mel_channels: int = 80

    # --- transformer
    dim: int = 192
    n_heads: int = 6
    head_dim: int = 32
    num_layers: int = 3
    ffn_dim: int = 512

    # --- convolution
    conv_kernel: int = 5

    # --- normalization
    qk_norm: bool = True
    norm_eps: float = 1e-6

    # --- positional encoding
    max_seq_len: int = 4096
    rope_theta: float = 50000.0

    # --- regularization
    dropout: float = 0.1

    # --- decoder
    # len(decoder_channels) == len(decoder_factors) + 1
    decoder_channels: tuple[int, ...] = (256, 128, 64, 32, 16)
    # product(decoder_factors) must equal audio.hop_length
    decoder_factors: tuple[int, ...] = (4, 4, 4, 4)

    sample_rate: int = 24000

    def __post_init__(self) -> None:
        self.decoder_channels = tuple(int(c) for c in self.decoder_channels)
        self.decoder_factors = tuple(int(f) for f in self.decoder_factors)

        assert self.dim > 0
        assert self.n_heads > 0
        assert self.head_dim > 0
        assert self.dim == self.n_heads * self.head_dim, (
            "dim must equal n_heads * head_dim"
        )
        assert self.head_dim % 2 == 0, "head_dim must be even for RoPE"

        assert self.ffn_dim > 0
        assert self.num_layers > 0
        assert self.mel_channels > 0

        assert self.conv_kernel > 0
        assert self.conv_kernel % 2 == 1, (
            "conv_kernel must be odd to preserve sequence length"
        )

        assert self.norm_eps > 0
        assert 0.0 <= self.dropout < 1.0
        assert self.max_seq_len > 0

        assert len(self.decoder_channels) == len(self.decoder_factors) + 1, (
            "decoder_channels must have one more entry than decoder_factors"
        )
        assert all(c > 0 for c in self.decoder_channels)
        assert all(f >= 2 and f % 2 == 0 for f in self.decoder_factors), (
            "decoder_factors must be even and >= 2 so ConvTranspose1d preserves lengths"
        )

    @property
    def upsample_total(self) -> int:
        total = 1
        for factor in self.decoder_factors:
            total *= factor
        return total


@dataclass
class AudioConfig:
    sample_rate: int = 22050
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 256
    n_mels: int = 80

    f_min: float = 0.0
    f_max: float | None = None

    center: bool = True
    power: float = 2.0
    mel_scale: str = "slaney"  # "slaney" | "htk"
    mel_norm: str = "slaney"  # "slaney" | "none"

    log_eps: float = 1e-5

    # Log-mel standardization. ``stats_path`` in DataConfig, when present,
    # overrides these fallbacks with dataset statistics.
    standardize: bool = True
    mel_mean: float = -5.0
    mel_std: float = 2.5

    def __post_init__(self) -> None:
        self.mel_scale = str(self.mel_scale).lower()
        self.mel_norm = str(self.mel_norm).lower()

        assert self.sample_rate > 0
        assert self.n_fft > 0 and self.n_fft % 2 == 0
        assert self.win_length > 0 and self.win_length <= self.n_fft
        assert self.hop_length > 0
        assert self.n_mels > 0
        assert self.n_mels <= self.n_fft // 2 + 1, (
            "n_mels cannot exceed the number of FFT bins"
        )
        assert self.f_min >= 0.0
        if self.f_max is not None:
            assert self.f_max > self.f_min
            assert self.f_max <= self.sample_rate / 2
        assert self.mel_scale in ("slaney", "htk")
        assert self.mel_norm in ("slaney", "none")
        assert self.power in (1.0, 2.0)
        assert self.log_eps > 0
        assert self.mel_std > 0

    @property
    def n_freqs(self) -> int:
        return self.n_fft // 2 + 1

    def frames_for_samples(self, num_samples: int) -> int:
        if self.center:
            return 1 + num_samples // self.hop_length
        return 1 + max(0, num_samples - self.n_fft) // self.hop_length

    def samples_for_frames(self, num_frames: int) -> int:
        return int(num_frames) * self.hop_length


@dataclass
class DataConfig:
    train_dir: str = "data/train"
    val_dir: str | None = None
    stats_path: str | None = "data/mel_stats.json"
    # Cap for compute_stats.py; None scans the whole training split.
    stats_max_files: int | None = None

    # --- local dataset saved with ``DatasetDict.save_to_disk`` (takes priority)
    # Example: load_dataset("ai4bharat/Rasa", "Tamil").save_to_disk("data/rasa_tamil")
    dataset_dir: str | None = None
    dataset_train_split: str = "train"
    # Use an existing split for validation; when None, hold out a fraction of
    # dataset_train_split instead.
    dataset_val_split: str | None = "test"
    dataset_val_fraction: float = 0.01

    # --- HuggingFace source (used instead of train_dir/val_dir when set)
    # Example: hf_dataset=ai4bharat/Rasa hf_config=Tamil hf_train_split=train
    hf_dataset: str | None = None
    hf_config: str | None = None
    hf_train_split: str = "train"
    # Use an existing split for validation; when None, hold out a fraction of
    # hf_train_split instead.
    hf_val_split: str | None = None
    hf_val_fraction: float = 0.01
    hf_audio_column: str = "audio"
    hf_path_column: str = "wav_path"
    hf_cache_dir: str | None = None

    # Fixed crop length (in mel frames). 256 frames x 256 hop / 22050 Hz = 2.97 s
    segment_frames: int = 256
    min_frames: int = 32
    # Validation clips are cut to this many frames (memory bound).
    val_max_frames: int = 1024

    extensions: tuple[str, ...] = (".wav", ".flac", ".ogg", ".mp3")

    def __post_init__(self) -> None:
        self.extensions = tuple(str(e).lower() for e in self.extensions)
        assert self.segment_frames > 0
        assert self.min_frames > 0
        assert self.val_max_frames >= self.min_frames

        if self.dataset_dir is not None and not str(self.dataset_dir).strip():
            raise ValueError("dataset_dir must not be empty when set")
        if not 0.0 < float(self.dataset_val_fraction) < 1.0:
            raise ValueError("dataset_val_fraction must be in (0, 1)")

        if self.hf_dataset is not None and not str(self.hf_dataset).strip():
            raise ValueError("hf_dataset must not be empty when set")
        if not 0.0 < float(self.hf_val_fraction) < 1.0:
            raise ValueError("hf_val_fraction must be in (0, 1)")


@dataclass
class TrainConfig:
    # --- optimization
    lr: float = 2e-4
    betas: tuple[float, float] = (0.8, 0.99)
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    grad_accum: int = 1
    max_steps: int = 400_000
    # Number of epochs to train for. When > 0 this overrides max_steps
    # (max_steps = epochs * steps_per_epoch). 0 keeps the step-based limit.
    epochs: int = 0
    warmup_steps: int = 4_000
    min_lr_ratio: float = 0.05

    # --- loss weights
    lambda_stft: float = 1.0
    lambda_mel: float = 1.0

    # --- precision / performance
    amp_dtype: str = "bf16"  # "off" | "fp16" | "bf16"
    compile: bool = False

    # --- data loading
    batch_size: int = 16
    num_workers: int = 4

    # --- bookkeeping
    out_dir: str = "runs/vocoder"
    log_every: int = 50
    eval_every: int = 2_000
    save_every: int = 5_000
    keep_last: int = 3
    ema_decay: float = 0.999
    seed: int = 1234
    resume: str | None = None

    def __post_init__(self) -> None:
        self.betas = tuple(float(b) for b in self.betas)
        assert len(self.betas) == 2
        self.amp_dtype = str(self.amp_dtype).lower()

        assert self.lr > 0
        assert 0.0 <= self.betas[0] < 1.0 and 0.0 <= self.betas[1] < 1.0
        assert self.weight_decay >= 0
        assert self.grad_clip >= 0
        assert self.grad_accum >= 1
        assert self.max_steps > 0
        assert self.epochs >= 0
        assert 0 <= self.warmup_steps < self.max_steps
        assert 0.0 <= self.min_lr_ratio <= 1.0
        assert self.lambda_stft >= 0 and self.lambda_mel >= 0
        assert self.amp_dtype in ("off", "fp16", "bf16")
        assert self.batch_size > 0
        assert self.num_workers >= 0
        assert self.log_every > 0 and self.eval_every > 0 and self.save_every > 0
        assert self.keep_last >= 1
        assert 0.0 < self.ema_decay < 1.0


@dataclass
class Config:
    model: LLGConfig = field(default_factory=LLGConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    # ------------------------------------------------------------------ #
    def validate(self) -> "Config":
        """Cross-section checks that cannot live in a single dataclass."""
        if (
            self.data.dataset_dir is None
            and self.data.hf_dataset is None
            and not self.data.train_dir
        ):
            raise ValueError(
                "no training data configured: set data.dataset_dir, "
                "data.hf_dataset, or data.train_dir"
            )
        if self.model.mel_channels != self.audio.n_mels:
            raise ValueError(
                f"model.mel_channels ({self.model.mel_channels}) must match "
                f"audio.n_mels ({self.audio.n_mels})"
            )
        if self.model.sample_rate != self.audio.sample_rate:
            raise ValueError(
                f"model.sample_rate ({self.model.sample_rate}) must match "
                f"audio.sample_rate ({self.audio.sample_rate})"
            )
        if self.model.upsample_total != self.audio.hop_length:
            raise ValueError(
                f"product(model.decoder_factors) = {self.model.upsample_total} must equal "
                f"audio.hop_length = {self.audio.hop_length}; otherwise the decoder output "
                f"cannot be aligned with the waveform."
            )
        if self.data.segment_frames > self.model.max_seq_len:
            raise ValueError(
                f"data.segment_frames ({self.data.segment_frames}) exceeds "
                f"model.max_seq_len ({self.model.max_seq_len})"
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        return cls(
            model=LLGConfig(**data.get("model", {})),
            audio=AudioConfig(**data.get("audio", {})),
            data=DataConfig(**data.get("data", {})),
            train=TrainConfig(**data.get("train", {})),
        )


# --------------------------------------------------------------------------- #
# CLI overrides
# --------------------------------------------------------------------------- #
def _coerce_like(raw: str, current: Any) -> Any:
    raw = raw.strip()

    if isinstance(current, bool):
        if raw.lower() in ("1", "true", "yes", "on"):
            return True
        if raw.lower() in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"expected a boolean, got {raw!r}")

    if isinstance(current, tuple):
        parts = [p for p in raw.split(",") if p.strip()]
        template = current[0] if current else raw
        return tuple(_coerce_like(p, template) for p in parts)

    if current is None:
        if raw.lower() in ("none", "null", ""):
            return None
        for cast in (int, float):
            try:
                return cast(raw)
            except ValueError:
                pass
        return raw

    if isinstance(current, int):
        return int(raw)

    if isinstance(current, float):
        return float(raw)

    return raw


def apply_overrides(cfg: Config, items: Iterable[str]) -> Config:
    """Apply ``section.key=value`` strings to a :class:`Config` in place."""
    for item in items:
        if "=" not in item:
            raise ValueError(f"override must look like key=value, got {item!r}")
        key, _, value = item.partition("=")
        parts = key.split(".")
        obj: Any = cfg
        for part in parts[:-1]:
            if not hasattr(obj, part):
                raise AttributeError(f"unknown config section {part!r} in {item!r}")
            obj = getattr(obj, part)
        leaf = parts[-1]
        if not hasattr(obj, leaf):
            raise AttributeError(f"unknown config key {key!r}")
        setattr(obj, leaf, _coerce_like(value, getattr(obj, leaf)))
    return cfg
