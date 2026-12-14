# AGENTS.md: TamilTTS-TinyCodec

This file gives coding agents the context needed to work in this repository.

## Project overview

- **Name:** TamilTTS-TinyCodec (`tinycodec` package under `src/tinycodec/`).
- **Language:** Python 3.12, PyTorch 2.15 (CUDA 13.4 build available).
- **Purpose:** Encode 24 kHz raw waveforms into discrete **12 Hz** Residual
  Vector Quantization (RVQ) tokens for Tamil TTS, and reconstruct 24 kHz
  waveforms from those tokens. The encoder is a depthwise-separable ConvNeXt
  ladder with 1000x total stride (24 Hz), a RoPE + SwiGLU Transformer stack,
  and a 2x bottleneck downsampler (12 Hz). A factorized L2-normalized RVQ sits
  between encoder and decoder. The decoder mirrors the encoder: a 2x bottleneck
  upsampler, a RoPE + SwiGLU Transformer stack, and a ConvNeXt transposed-conv
  and DWConv waveform head. Training combines waveform L1 (`L_wav`),
  multi-resolution STFT (`L_STFT`), log-mel L1 (`L_mel`), RVQ
  commitment/codebook (`L_vq`), hinge/LSGAN adversarial (`L_adv`), and feature
  matching (`L_fm`).
- **Layout:** `src/` package layout. The `src/tinycodec/` subfolder holds the
  entire codec library, top-level CLI scripts (`train.py`, `infer.py`,
  `export.py`, `prepare_dataset.py`) live at the repository root, and runtime
  outputs (`checkpoints/`, `logs/`) live outside `src/` at the repository root.

## Environment

- Virtualenv: `.venv/` inside the repository root (Windows). Python:
  `.venv\Scripts\python.exe`.
- Only hard dependencies: `torch`, `numpy`. Optional, skipped when missing:
  `soundfile`/`torchaudio` (audio I/O and resampling), `datasets`
  (HuggingFace corpora). The stdlib `wave` module is the fallback for WAV
  read/write.
- No `pip` is installed in the venv; do not attempt `pip install`. If a new
  dependency is genuinely required, ask the user.
- Root CLI scripts automatically prepend `src/` to `sys.path`. For standalone
  Python one-liners without editable install, set `PYTHONPATH=src`.

## Module map

| File | Responsibility |
|---|---|
| `src/tinycodec/__init__.py` | Public API exports (`Config`, `build_model`, `AudioCodec`, encoder/RVQ/decoder, Transformer/conv components, losses). |
| `src/tinycodec/config.py` | Nested dataclasses `CodecConfig` (`TinyCodecConfig` alias), `AudioConfig`, `DataConfig`, `TrainConfig`, `Config`. |
| `src/tinycodec/model.py` | `AudioCodec` (`TinyCodec` alias; `waveform -> encoder -> RVQ -> decoder`, plus `encode()` and `decode()`) and `build_model`. |
| `src/tinycodec/encoder.py` | `EncoderStage`, `AudioEncoder` (ConvNeXt downsampler + RoPE Transformer stack + bottleneck downsampler). |
| `src/tinycodec/quantizer.py` | `VectorQuantizer`, `ResidualVectorQuantizer`, `QuantizerOutput` (factorized L2-normalized RVQ with quantizer dropout, optional EMA, and dead-code revival). |
| `src/tinycodec/decoder.py` | `DecoderStage`, `AudioDecoder` (bottleneck upsampler + RoPE Transformer stack + ConvNeXt upsampler, linear output head). |
| `src/tinycodec/components/conv.py` | `ConvNeXtBlock`, `CodecConv1d`, `CodecConvTranspose1d`, `ChannelRMSNorm`, `weight_norm_convs`, `zero_conv_biases`. |
| `src/tinycodec/components/transformer.py` | `RMSNorm`, `RotaryEmbedding`, `MultiHeadAttention`, `SwiGLUFeedForward`, `TransformerBlock`, `TransformerStack`. |
| `src/tinycodec/mel.py` | `MelSpectrogram`, `mel_filterbank`, `hz_to_mel`/`mel_to_hz` (used by `L_mel`). |
| `src/tinycodec/losses.py` | `MultiResolutionSTFTLoss`, `ReconstructionLoss` (`L_wav` + `L_STFT` + `L_mel`), `FeatureMatchingLoss`, `GeneratorAdversarialLoss` / `DiscriminatorAdversarialLoss` (hinge and LSGAN). |
| `src/tinycodec/discriminator.py` | `PeriodDiscriminator`/`MultiPeriodDiscriminator` (periods 2,3,5,7,11), `ComplexSTFTDiscriminator`/`MultiResolutionDiscriminator`, `CombinedDiscriminator`. |
| `src/tinycodec/audio.py` | Audio I/O, resampling, mel-stats load/compute, `scan_audio_files`. |
| `src/tinycodec/csv_logger.py` | `CSVLogger` writing training/validation metrics to `logs/`. |
| `src/tinycodec/utils.py` | `set_seed`, `seed_worker`, `count_parameters`. |
| `src/tinycodec/data/dataset.py` | `CodecDataset`, `HFCodecDataset`, `waveform_from_row`. |
| `src/tinycodec/data/collate.py` | `CodecBatch`, `CodecCollator`. |
| `src/tinycodec/data/builders.py` | `build_datasets`, `build_loader`. |
| `train.py` | Training entrypoint (`main` and CLI). Saves checkpoints to `checkpoints/` and logs to `logs/`. |
| `infer.py` | Checkpoint -> encode/decode CLI with `wavL1`, `melL1`, `stft_sc`, `logmag`, `total`, and high-band spectral flatness. |
| `export.py` | Standalone generator weight export CLI (`generator.pt` + `config.json`). |
| `prepare_dataset.py` | CLI helper to pre-resample a saved HF dataset to 24 kHz mono WAVs. |

Mel statistics for this corpus live in `data/mel_stats.json` (mean `-7.8165`,
std `3.8340`); regenerate with `compute_mel_stats` if the front end changes.

## Configuration

- Hyper-parameters are nested dataclasses; `Config.to_dict()` serializes them
  (e.g. to `config.json`), and `Config.validate()` checks cross-section
  invariants:
  - `model.sample_rate == audio.sample_rate`
  - `model.downsample_total == model.upsample_total`
  - `train.discriminator_window_frames <= data.segment_frames`
  - `data.min_frames * model.hop_length >= max_discriminator_n_fft`
- Defaults: 24000 Hz, hop 2000 (12.00 Hz token rate), 36-frame crops (3.00 s),
  `Conv1d(1->24, k=7)` stem, 5-stage symmetric ConvNeXt encoder/decoder
  `(24, 40, 64, 96, 128)` (`block_expansion=2`) with strides `(2, 4, 5, 5, 5)` /
  `(5, 5, 5, 4, 2)` (`1000x`, 24 Hz), 3-layer RoPE + SwiGLU Transformers
  (`d=128, heads=4, ffn=512`) in the encoder and the decoder, 2x temporal
  bottleneck (`2000x`, 12 Hz), plus an 8-stage factorized L2-normalized RVQ
  (`codebook_size=2048`, `codebook_dim=16`, `latent_dim=128`, ~1.06 kbps,
  ~2.99M generator parameters total).
- Outputs live outside `src/`: `train.out_dir="checkpoints/tinycodec_12hz"`,
  `train.log_dir="logs/tinycodec_12hz"`, `train.resume="auto"`.
- Loss weights live in `train.*`: `wav_loss_weight=0.2`, `stft_loss_weight=1.0`,
  `mel_loss_weight=2.0`, `vq_loss_weight=1.0`, `adversarial_loss_weight=1.0`
  (`adv_loss_type="hinge"` or `"lsgan"`), `feature_matching_loss_weight=2.0`.

## Key invariants / contracts

- **Alignment:** `wav.numel() == T * model.hop_length` (`2000` samples/token at 24 kHz).
- **Masking:** `token_mask` is `(B, T)` bool, `True` = real frame. Padded
  positions are zeroed across encoder stages, Transformer layers, RVQ latents/losses,
  decoder stages/output, and reconstruction losses (`L_wav`, `L_STFT`, `L_mel`).
- **RVQ precision:** `VectorQuantizer` disables `bfloat16` autocast
  internally so L2 normalization, codebook distance lookup, and commitment/codebook
  losses run in `float32`.
- **TTS separation:** `encode()` and `decode()` operate strictly through discrete
  RVQ codes without cross-bottleneck encoder-to-decoder skip connections.
- **Adversarial gradient path:** `discriminator_window` slices `pred` *before*
  detaching, and `D(real)` runs with gradient flow under the same autocast as
  `D(fake)`.
- **Checkpoints:** a `.pt` holds `generator`, `discriminator`,
  `generator_optimizer`, `discriminator_optimizer`, `generator_scheduler`,
  `discriminator_scheduler`, `code_hits`, `mel_stats`, and `step`. `infer.py` reads
  `generator` only.

## How to run / validate

Smoke-test the package imports and a forward pass:

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -c @"
import torch
from tinycodec import Config, build_model
cfg = Config()
m = build_model(cfg.model)
wav = torch.randn(2, 1, 16 * cfg.model.hop_length)
out = m(wav)
assert out.wav.shape == wav.shape
assert out.codes.shape == (2, cfg.model.n_codebooks, 16)
"@
```

Training (one discriminator update, then one generator + RVQ update, per step):

```powershell
.venv\Scripts\python.exe train.py --train-dir path\to\train --val-dir path\to\val
```

Inference on a checkpoint (writes `<stem>_pred.wav` / `<stem>_ref.wav`):

```powershell
.venv\Scripts\python.exe infer.py --checkpoint checkpoints/tinycodec_12hz/latest.pt --n 3
.venv\Scripts\python.exe infer.py --checkpoint checkpoints/tinycodec_12hz/latest.pt --audio path\to\file.wav
```
