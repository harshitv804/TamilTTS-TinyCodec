"""Configuration objects for the neural vocoder."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = [
    "VocoderConfig",
    "AudioConfig",
    "DataConfig",
    "TrainConfig",
    "Config",
]


@dataclass
class VocoderConfig:
    # --- input
    mel_channels: int = 80

    # --- transformer
    dim: int = 128
    n_heads: int = 4
    head_dim: int = 32
    num_layers: int = 5
    ffn_dim: int = 512

    # --- convolution
    conv_kernel: int = 5

    # --- normalization
    qk_norm: bool = True
    norm_eps: float = 1e-6

    # --- positional encoding
    max_seq_len: int = 4096
    rope_theta: float = 100000.0

    # --- regularization
    dropout: float = 0.1

    # --- decoder
    # len(decoder_channels) == len(decoder_factors) + 1
    # Widened/narrowed in step with ``dim``: ``channels[0] == 2 * dim`` keeps the
    # decoder's input projection proportional to the latent width it consumes
    # and restores the canonical HiFi-GAN ladder (256/128/64/32/16).
    decoder_channels: tuple[int, ...] = (256, 128, 64, 32, 16)
    # product(decoder_factors) must equal audio.hop_length
    decoder_factors: tuple[int, ...] = (4, 4, 4, 4)
    # ConvTranspose1d kernel width per upsampling stage. Wider kernels overlap
    # more frames and suppress the tonal/checkerboard artifact produced by the
    # minimal 2 * factor overlap.
    upsample_kernel_sizes: tuple[int, ...] = (16, 16, 16, 16)
    # Residual-block kernel widths inside every stage (one ResBlock per entry).
    # HiFi-GAN V2-style configs use (3, 5, 7).
    resblock_kernel_sizes: tuple[int, ...] = (3, 3, 3)
    # HiFi-GAN style weight normalization on every decoder conv.
    weight_norm: bool = True
    sample_rate: int = 24000

    # --- discriminators (adversarial training)
    # One PeriodDiscriminator per entry; the waveform is reshaped into
    # ``period`` interleaved rows before 2D convolution.
    discriminator_periods: tuple[int, ...] = (2, 3, 5, 7, 11)
    # One ComplexSTFTDiscriminator per (n_fft, hop_length, win_length), taking
    # the complex spectrogram with real/imaginary as two channels.
    discriminator_stft_resolutions: tuple[tuple[int, int, int], ...] = (
        (1024, 256, 1024),
        (2048, 512, 2048),
        (512, 128, 512),
    )

    def __post_init__(self) -> None:
        self.decoder_channels = tuple(int(c) for c in self.decoder_channels)
        self.decoder_factors = tuple(int(f) for f in self.decoder_factors)
        self.upsample_kernel_sizes = tuple(int(k) for k in self.upsample_kernel_sizes)
        self.resblock_kernel_sizes = tuple(int(k) for k in self.resblock_kernel_sizes)
        self.discriminator_periods = tuple(int(p) for p in self.discriminator_periods)
        self.discriminator_stft_resolutions = tuple(
            (int(n_fft), int(hop), int(win))
            for n_fft, hop, win in self.discriminator_stft_resolutions
        )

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
        assert len(self.upsample_kernel_sizes) == len(self.decoder_factors), (
            "upsample_kernel_sizes must have one entry per decoder_factors entry"
        )
        assert all(
            k >= f and (k - f) % 2 == 0
            for k, f in zip(self.upsample_kernel_sizes, self.decoder_factors)
        ), (
            "each upsample kernel must be >= its factor and differ by an even "
            "number so ConvTranspose1d preserves the upsampled length"
        )
        assert len(self.resblock_kernel_sizes) > 0
        assert all(k > 0 and k % 2 == 1 for k in self.resblock_kernel_sizes), (
            "resblock_kernel_sizes must be positive and odd to preserve length"
        )

        assert len(self.discriminator_periods) > 0
        assert all(p >= 2 for p in self.discriminator_periods), (
            "discriminator_periods entries must be >= 2"
        )
        assert len(self.discriminator_stft_resolutions) > 0
        for n_fft, hop, win in self.discriminator_stft_resolutions:
            assert n_fft > 0 and n_fft % 2 == 0, (
                "discriminator n_fft values must be positive and even"
            )
            assert hop > 0, "discriminator hop_length values must be positive"
            assert 0 < win <= n_fft, (
                "discriminator win_length values must be in (0, n_fft]"
            )

    @property
    def upsample_total(self) -> int:
        total = 1
        for factor in self.decoder_factors:
            total *= factor
        return total


@dataclass
class AudioConfig:
    sample_rate: int = 24000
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
    # Measured on the Indic 24 kHz corpus (3000 files, 123M values). Only used
    # when data.stats_path is missing; see data/mel_stats.json.
    mel_mean: float = -7.8165
    mel_std: float = 3.8340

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


@dataclass
class DataConfig:
    train_dir: str = "F:\\indic_audio_24k_train\\train"
    val_dir: str | None = "F:\\indic_audio_24k\\val"
    # Dataset log-mel mean/std (see compute_mel_stats in audio.py). Regenerate
    # whenever n_mels / n_fft / sample_rate change.
    stats_path: str | None = "data/mel_stats.json"

    # --- local dataset saved with ``DatasetDict.save_to_disk`` (takes priority)
    # Example: load_dataset("ai4bharat/Rasa", "Tamil").save_to_disk("data/rasa_tamil")
    dataset_dir: str | None = None
    # Separate on-disk dataset for validation (``Dataset.save_to_disk``).
    # When None, validation uses ``dataset_val_split`` or a holdout fraction of
    # ``dataset_dir``.
    val_dataset_dir: str | None = None
    dataset_train_split: str = "train"
    # Use an existing split for validation; when None, hold out a fraction of
    # dataset_train_split instead.
    dataset_val_split: str | None = "test"
    dataset_val_fraction: float = 0.01

    # --- HuggingFace-style rows: which columns hold the audio / path
    hf_audio_column: str = "audio"
    hf_path_column: str = "wav_path"

    # Fixed crop length (in mel frames). 256 frames x 256 hop / 22050 Hz = 2.97 s
    segment_frames: int = 256
    min_frames: int = 32
    # Validation clips are cut to this many frames (memory bound).
    val_max_frames: int = 1024

    extensions: tuple[str, ...] = (
        ".wav",
        ".flac",
        ".ogg",
        ".mp3",
        ".m4a",
        ".mp4",
        ".aac",
    )

    def __post_init__(self) -> None:
        self.extensions = tuple(str(e).lower() for e in self.extensions)
        assert self.segment_frames > 0
        assert self.min_frames > 0
        assert self.val_max_frames >= self.min_frames

        if self.dataset_dir is not None and not str(self.dataset_dir).strip():
            raise ValueError("dataset_dir must not be empty when set")
        if not 0.0 < float(self.dataset_val_fraction) < 1.0:
            raise ValueError("dataset_val_fraction must be in (0, 1)")


@dataclass
class TrainConfig:
    # --- optimization
    lr: float = 2e-4
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    # Run length, in precedence order:
    #   epochs > 0    -> max_steps = epochs * steps_per_epoch
    #   max_steps > 0 -> fixed number of steps
    #   otherwise (0) -> one pass over the training set (len(train_loader))
    max_steps: int = 0
    # Number of epochs to train for. When > 0 this overrides max_steps.
    # Reconstruction-only training is ~0.2 s/step at batch 32 / 256 frames.
    epochs: int = 20
    # Clamped to max_steps // 10 when the run is shorter than the warmup.
    warmup_steps: int = 10000
    min_lr_ratio: float = 0.05

    # --- reconstruction objective: log-mel L1 + multi-resolution STFT
    stft_loss_weight: float = 1.0
    mel_loss_weight: float = 1.0

    # --- adversarial objective: hinge loss plus feature matching
    adversarial_loss_weight: float = 1.0
    feature_matching_loss_weight: float = 2.0
    discriminator_learning_rate: float = 2e-4
    # Gradient-norm clip for the discriminator. 0 disables it, which is what
    # HiFi-GAN does ("no weight clip"): Adam already bounds the step size, and
    # reusing the generator's tight ``grad_clip`` here starves the
    # discriminator of the gradient it needs to keep ahead of the generator.
    discriminator_grad_clip: float = 0.0
    # Waveform window, in mel frames, that the discriminators see each step.
    # Full 256-frame segments make the period discriminators cost ~8x the
    # memory of a 64-frame window without judging anything extra: GAN
    # discriminators only ever look at short spans.
    discriminator_window_frames: int = 64

    # --- precision / performance
    compile: bool = True

    # --- data loading
    batch_size: int = 16
    num_workers: int = 4

    # --- bookkeeping
    out_dir: str = "runs/vocoder"
    log_every: int = 500
    eval_every: int = 2_000
    # Periodic checkpoint interval, in steps (``step_XXXXXXXX.pt``). 0 falls
    # back to ``eval_every``, so checkpoints keep tracking the val curve.
    save_every: int = 2_000
    seed: int = 1234
    resume: str | None = None

    def __post_init__(self) -> None:
        self.betas = tuple(float(b) for b in self.betas)
        assert len(self.betas) == 2

        assert self.lr > 0
        assert 0.0 <= self.betas[0] < 1.0 and 0.0 <= self.betas[1] < 1.0
        assert self.weight_decay >= 0
        assert self.grad_clip > 0
        assert self.max_steps >= 0
        assert self.epochs >= 0
        assert self.warmup_steps >= 0
        # Only checkable when the length is fixed; a 0 length is resolved from
        # the dataset in train.main() and the warmup is clamped there.
        if self.max_steps > 0:
            assert self.warmup_steps < self.max_steps
        assert 0.0 <= self.min_lr_ratio <= 1.0
        assert self.stft_loss_weight >= 0 and self.mel_loss_weight >= 0
        assert self.adversarial_loss_weight >= 0
        assert self.feature_matching_loss_weight >= 0
        assert self.discriminator_learning_rate > 0
        assert self.discriminator_grad_clip >= 0
        assert self.discriminator_window_frames > 0
        assert self.batch_size > 0
        assert self.num_workers >= 0
        assert self.log_every > 0 and self.eval_every > 0
        assert self.save_every >= 0


@dataclass
class Config:
    model: VocoderConfig = field(default_factory=VocoderConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    # ------------------------------------------------------------------ #
    def validate(self) -> "Config":
        """Cross-section checks that cannot live in a single dataclass."""
        if self.data.dataset_dir is None and not self.data.train_dir:
            raise ValueError(
                "no training data configured: set data.dataset_dir or data.train_dir"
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
        if self.train.discriminator_window_frames > self.data.segment_frames:
            raise ValueError(
                f"train.discriminator_window_frames "
                f"({self.train.discriminator_window_frames}) exceeds the crop "
                f"length data.segment_frames ({self.data.segment_frames})"
            )
        largest_fft = max(
            n_fft for n_fft, _, _ in self.model.discriminator_stft_resolutions
        )
        if self.data.min_frames * self.audio.hop_length < largest_fft:
            raise ValueError(
                f"data.min_frames x hop_length "
                f"({self.data.min_frames * self.audio.hop_length} samples) must be "
                f"at least the largest discriminator n_fft ({largest_fft})"
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
