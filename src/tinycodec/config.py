"""Configuration dataclasses for TamilTTS-TinyCodec (12 Hz neural audio codec)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = [
    "CodecConfig",
    "TinyCodecConfig",
    "AudioConfig",
    "DataConfig",
    "TrainConfig",
    "Config",
]


@dataclass
class CodecConfig:
    # --- waveform I/O
    in_channels: int = 1
    out_channels: int = 1
    sample_rate: int = 24000
    causal: bool = False

    # --- convolutional encoder & decoder (symmetric ConvNeXt ladder, 24 kHz <-> 24 Hz)
    # Encoder: in_channels -> stem_channels -> channels[0] -> ... -> channels[-1]
    # Decoder: channels[-1] -> ... -> channels[0] -> stem_channels -> out_channels
    stem_channels: int = 24
    channels: tuple[int, ...] = (24, 40, 64, 96, 128)
    # product(encoder_factors) * bottleneck_factor == codec hop_length (2000 -> 12.00 Hz)
    encoder_factors: tuple[int, ...] = (2, 4, 5, 5, 5)
    decoder_factors: tuple[int, ...] = (5, 5, 5, 4, 2)
    downsample_kernel_sizes: tuple[int, ...] = (4, 8, 11, 11, 11)
    # Uniform-overlap transposed conv (3 * factor) + post-upsample DWConv suppresses checkerboard tones.
    upsample_kernel_sizes: tuple[int, ...] = (15, 15, 15, 12, 6)
    upsample_dw_kernel_size: int = 7
    block_kernel_size: int = 5
    block_dilations: tuple[int, ...] = (1, 3)
    block_expansion: int = 2
    layer_scale_init: float = 0.1
    stem_kernel_size: int = 7
    latent_kernel_size: int = 3
    norm_eps: float = 1e-6
    weight_norm: bool = True

    # --- Transformer sequence modeling & temporal bottleneck (24 Hz <-> 12 Hz)
    transformer_dim: int = 128
    encoder_transformer_layers: int = 3
    decoder_transformer_layers: int = 3
    transformer_heads: int = 4
    transformer_ffn_dim: int = 512
    transformer_dropout: float = 0.0
    transformer_layer_scale_init: float = 0.1
    rope_theta: float = 100000.0
    sliding_window: int | None = None
    bottleneck_factor: int = 2
    bottleneck_down_kernel: int = 4
    bottleneck_up_kernel: int = 6
    latent_dim: int = 128

    # --- Residual Vector Quantizer (RVQ, factorized L2-normalized codes)
    n_codebooks: int = 8
    codebook_size: int = 2048
    codebook_dim: int = 16
    quantizer_dropout: float = 0.2
    vq_l2_norm: bool = True
    vq_commitment_weight: float = 0.25
    vq_codebook_weight: float = 1.0
    vq_use_ema: bool = False
    vq_ema_decay: float = 0.99
    vq_ema_eps: float = 1e-5

    # --- discriminators (adversarial training)
    discriminator_periods: tuple[int, ...] = (2, 3, 5, 7, 11)
    discriminator_stft_resolutions: tuple[tuple[int, int, int], ...] = (
        (2048, 512, 2048),
        (1024, 256, 1024),
        (512, 128, 512),
        (256, 64, 256),
    )

    def __post_init__(self) -> None:
        self.causal = bool(self.causal)
        self.stem_channels = int(self.stem_channels)
        self.channels = tuple(int(c) for c in self.channels)
        self.encoder_factors = tuple(int(f) for f in self.encoder_factors)
        self.decoder_factors = tuple(int(f) for f in self.decoder_factors)
        self.downsample_kernel_sizes = tuple(
            int(k) for k in self.downsample_kernel_sizes
        )
        self.upsample_kernel_sizes = tuple(int(k) for k in self.upsample_kernel_sizes)
        self.block_dilations = tuple(int(d) for d in self.block_dilations)

        self.transformer_dim = int(self.transformer_dim)
        self.encoder_transformer_layers = int(self.encoder_transformer_layers)
        self.decoder_transformer_layers = int(self.decoder_transformer_layers)
        self.transformer_heads = int(self.transformer_heads)
        self.transformer_ffn_dim = int(self.transformer_ffn_dim)
        self.transformer_dropout = float(self.transformer_dropout)
        self.transformer_layer_scale_init = float(self.transformer_layer_scale_init)
        self.rope_theta = float(self.rope_theta)
        if self.sliding_window is not None:
            self.sliding_window = int(self.sliding_window)
        self.bottleneck_factor = int(self.bottleneck_factor)
        self.bottleneck_down_kernel = int(self.bottleneck_down_kernel)
        self.bottleneck_up_kernel = int(self.bottleneck_up_kernel)
        self.latent_dim = int(self.latent_dim)

        self.n_codebooks = int(self.n_codebooks)
        self.codebook_size = int(self.codebook_size)
        self.codebook_dim = int(self.codebook_dim)
        self.quantizer_dropout = float(self.quantizer_dropout)
        self.vq_l2_norm = bool(self.vq_l2_norm)
        self.vq_commitment_weight = float(self.vq_commitment_weight)
        self.vq_codebook_weight = float(self.vq_codebook_weight)
        self.vq_use_ema = bool(self.vq_use_ema)
        self.vq_ema_decay = float(self.vq_ema_decay)
        self.vq_ema_eps = float(self.vq_ema_eps)

        self.discriminator_periods = tuple(int(p) for p in self.discriminator_periods)
        self.discriminator_stft_resolutions = tuple(
            (int(n_fft), int(hop), int(win))
            for n_fft, hop, win in self.discriminator_stft_resolutions
        )

        assert self.in_channels > 0 and self.out_channels > 0
        assert self.sample_rate > 0
        assert self.stem_channels > 0
        assert self.latent_dim > 0
        assert self.norm_eps > 0

        assert len(self.channels) >= 2
        assert all(c > 0 for c in self.channels)
        assert len(self.encoder_factors) == len(self.channels), (
            "encoder_factors must have one entry per stage in channels"
        )
        assert len(self.decoder_factors) == len(self.channels), (
            "decoder_factors must have one entry per stage in channels"
        )
        assert all(f >= 2 for f in self.encoder_factors), "encoder_factors must be >= 2"
        assert all(f >= 2 for f in self.decoder_factors), "decoder_factors must be >= 2"
        assert self.conv_downsample_total == self.conv_upsample_total, (
            f"product(encoder_factors) = {self.conv_downsample_total} must match "
            f"product(decoder_factors) = {self.conv_upsample_total}"
        )

        assert len(self.downsample_kernel_sizes) == len(self.encoder_factors)
        assert all(
            k >= f and (self.causal or (k - f) % 2 == 0)
            for k, f in zip(self.downsample_kernel_sizes, self.encoder_factors)
        ), (
            "each downsample kernel must be >= its factor and differ by an even number when non-causal"
        )

        assert len(self.upsample_kernel_sizes) == len(self.decoder_factors)
        assert all(
            k >= f and (self.causal or (k - f) % 2 == 0)
            for k, f in zip(self.upsample_kernel_sizes, self.decoder_factors)
        ), (
            "each upsample kernel must be >= its factor and differ by an even number when non-causal"
        )
        assert (
            self.upsample_dw_kernel_size > 0 and self.upsample_dw_kernel_size % 2 == 1
        )

        assert self.block_kernel_size > 0 and self.block_kernel_size % 2 == 1, (
            "block_kernel_size must be positive and odd"
        )
        assert len(self.block_dilations) > 0
        assert all(d >= 1 for d in self.block_dilations)
        assert self.block_expansion >= 1
        assert self.layer_scale_init >= 0.0
        assert self.stem_kernel_size > 0 and self.stem_kernel_size % 2 == 1
        assert self.latent_kernel_size > 0 and self.latent_kernel_size % 2 == 1

        assert self.transformer_dim > 0
        assert self.encoder_transformer_layers >= 0
        assert self.decoder_transformer_layers >= 0
        assert self.transformer_heads > 0
        assert self.transformer_dim % self.transformer_heads == 0, (
            "transformer_dim must be divisible by transformer_heads"
        )
        assert (self.transformer_dim // self.transformer_heads) % 2 == 0, (
            "head_dim must be even for RoPE"
        )
        assert self.transformer_ffn_dim > 0
        assert 0.0 <= self.transformer_dropout < 1.0
        assert self.transformer_layer_scale_init >= 0.0
        assert self.rope_theta > 0.0
        if self.sliding_window is not None:
            assert self.sliding_window >= 1

        assert self.bottleneck_factor >= 1
        if self.bottleneck_factor > 1:
            assert self.bottleneck_down_kernel >= self.bottleneck_factor
            assert self.bottleneck_up_kernel >= self.bottleneck_factor
            if not self.causal:
                assert (self.bottleneck_down_kernel - self.bottleneck_factor) % 2 == 0
                assert (self.bottleneck_up_kernel - self.bottleneck_factor) % 2 == 0

        assert self.n_codebooks >= 1
        assert self.codebook_size >= 2
        assert self.codebook_dim >= 1
        assert 0.0 <= self.quantizer_dropout <= 1.0
        assert self.vq_commitment_weight >= 0.0
        assert self.vq_codebook_weight >= 0.0
        assert 0.0 < self.vq_ema_decay < 1.0
        assert self.vq_ema_eps > 0.0

        assert len(self.discriminator_periods) > 0
        assert all(p >= 2 for p in self.discriminator_periods)
        assert len(self.discriminator_stft_resolutions) > 0
        for n_fft, hop, win in self.discriminator_stft_resolutions:
            assert n_fft > 0 and n_fft % 2 == 0
            assert hop > 0
            assert 0 < win <= n_fft

    @property
    def conv_downsample_total(self) -> int:
        total = 1
        for factor in self.encoder_factors:
            total *= factor
        return total

    @property
    def conv_upsample_total(self) -> int:
        total = 1
        for factor in self.decoder_factors:
            total *= factor
        return total

    @property
    def downsample_total(self) -> int:
        return self.conv_downsample_total * self.bottleneck_factor

    @property
    def upsample_total(self) -> int:
        return self.bottleneck_factor * self.conv_upsample_total

    @property
    def hop_length(self) -> int:
        return self.upsample_total

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop_length


TinyCodecConfig = CodecConfig


@dataclass
class AudioConfig:
    """Front-end parameters used by the mel spectrogram reconstruction loss."""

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

    standardize: bool = True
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
        assert self.n_mels <= self.n_fft // 2 + 1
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
    # Each path can be either a saved HuggingFace Dataset directory
    # (``Dataset.save_to_disk``) or a directory of audio files.
    train_dir: str = "data/train"
    val_dir: str | None = "data/val"
    stats_path: str | None = "data/mel_stats.json"

    # Column holding audio in saved HuggingFace datasets (other columns ignored).
    hf_audio_column: str = "audio"

    # Crop lengths in 12 Hz codec frames, where 1 frame is 2000 samples or 83.33 ms.
    # 36 frames is 3.00 s and 720 frames is 60.00 s at 24 kHz with a 2000 hop.
    segment_frames: int = 36
    min_frames: int = 4
    val_max_frames: int = 720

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
        if not str(self.train_dir).strip():
            raise ValueError("train_dir must not be empty")
        if self.val_dir is not None and not str(self.val_dir).strip():
            raise ValueError("val_dir must not be empty when set")
        if not str(self.hf_audio_column).strip():
            raise ValueError("hf_audio_column must not be empty")


@dataclass
class TrainConfig:
    # --- optimization
    lr: float = 2e-4
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    max_steps: int = 300000
    epochs: int = 20
    warmup_steps: int = 5000
    min_lr_ratio: float = 0.05

    # --- reconstruction objectives: waveform L1 + multi-res STFT + log-mel L1
    wav_loss_weight: float = 0.2
    stft_loss_weight: float = 1.0
    mel_loss_weight: float = 2.0
    vq_loss_weight: float = 1.0

    # --- adversarial objective: hinge / least-squares + feature matching
    adv_loss_type: str = "hinge"  # "hinge" | "lsgan"
    adversarial_loss_weight: float = 1.0
    feature_matching_loss_weight: float = 2.0
    discriminator_learning_rate: float = 2e-4
    discriminator_grad_clip: float = 0.0
    discriminator_window_frames: int = 9

    # --- RVQ dead-code expiration; set dead_code_expire_every=0 to disable
    dead_code_expire_every: int = 100
    dead_code_threshold: float = 0.5

    # --- precision / performance
    compile: bool = False

    # --- data loading
    batch_size: int = 8
    num_workers: int = 0

    # --- bookkeeping (checkpoints and logs are stored outside src/)
    out_dir: str = "checkpoints/tinycodec_12hz"
    log_dir: str | None = "logs/tinycodec_12hz"
    log_every: int = 500
    eval_every: int = 2_000
    save_every: int = 2_000
    seed: int = 1234
    resume: str | None = "auto"

    def __post_init__(self) -> None:
        self.betas = tuple(float(b) for b in self.betas)
        self.adv_loss_type = str(self.adv_loss_type).lower()
        assert len(self.betas) == 2

        assert self.lr > 0
        assert 0.0 <= self.betas[0] < 1.0 and 0.0 <= self.betas[1] < 1.0
        assert self.weight_decay >= 0
        assert self.grad_clip > 0
        assert self.max_steps >= 0
        assert self.epochs >= 0
        assert self.warmup_steps >= 0
        if self.max_steps > 0:
            assert self.warmup_steps < self.max_steps
        assert 0.0 <= self.min_lr_ratio <= 1.0

        assert self.wav_loss_weight >= 0
        assert self.stft_loss_weight >= 0
        assert self.mel_loss_weight >= 0
        assert self.vq_loss_weight >= 0
        assert self.adv_loss_type in ("hinge", "lsgan"), (
            "adv_loss_type must be 'hinge' or 'lsgan'"
        )
        assert self.adversarial_loss_weight >= 0
        assert self.feature_matching_loss_weight >= 0

        assert self.discriminator_learning_rate > 0
        assert self.discriminator_grad_clip >= 0
        assert self.discriminator_window_frames > 0
        assert self.dead_code_expire_every >= 0
        assert self.dead_code_threshold >= 0.0
        assert self.batch_size > 0
        assert self.num_workers >= 0
        assert self.log_every > 0 and self.eval_every > 0
        assert self.save_every >= 0


@dataclass
class Config:
    model: CodecConfig = field(default_factory=CodecConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def validate(self) -> "Config":
        """Cross-section checks that cannot live in a single dataclass."""
        if not self.data.train_dir:
            raise ValueError("no training data configured: set data.train_dir")
        if self.model.sample_rate != self.audio.sample_rate:
            raise ValueError(
                f"model.sample_rate ({self.model.sample_rate}) must match "
                f"audio.sample_rate ({self.audio.sample_rate})"
            )
        if self.model.downsample_total != self.model.upsample_total:
            raise ValueError(
                f"downsample_total = {self.model.downsample_total} must match "
                f"upsample_total = {self.model.upsample_total}"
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
        if self.data.min_frames * self.model.hop_length < largest_fft:
            raise ValueError(
                f"data.min_frames x model.hop_length "
                f"({self.data.min_frames * self.model.hop_length} samples) must be "
                f"at least the largest discriminator n_fft ({largest_fft})"
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
