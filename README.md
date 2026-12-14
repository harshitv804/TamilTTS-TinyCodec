# TamilTTS-TinyCodec

A compact **12 Hz** neural audio codec (~2.99M generator parameters) built for Tamil TTS. It encodes 24 kHz waveforms into discrete 8-stage Residual Vector Quantization (RVQ) tokens at 12 frames/sec (~1.06 kbps) and reconstructs 24 kHz waveforms directly from those tokens.

## Project Structure

```text
TamilTTS-TinyCodec/
├── src/
│   └── tinycodec/              # Core codec package
│       ├── components/         # ConvNeXt blocks & RoPE + SwiGLU Transformer
│       ├── data/               # Audio & HuggingFace datasets, collation, loaders
│       ├── audio.py            # Audio I/O, resampling, mel statistics
│       ├── config.py           # Nested configuration dataclasses
│       ├── csv_logger.py       # Training & validation CSV logger
│       ├── decoder.py          # Bottleneck upsampler + Transformer + ConvNeXt decoder
│       ├── discriminator.py    # Multi-period & multi-resolution complex STFT discriminators
│       ├── encoder.py          # ConvNeXt encoder + Transformer + bottleneck downsampler
│       ├── losses.py           # Waveform, multi-res STFT, log-mel, adversarial, FM losses
│       ├── mel.py              # Log-mel spectrogram frontend
│       ├── model.py            # AudioCodec (encode / decode / forward)
│       ├── quantizer.py        # Factorized L2-normalized RVQ with dead-code revival
│       └── utils.py            # Seeding & parameter helpers
├── checkpoints/                # Saved model checkpoints & config snapshots (outside src/)
├── logs/                       # Training CSV logs (outside src/)
├── data/
│   └── mel_stats.json          # Corpus log-mel normalization stats
├── train.py                    # Training CLI entrypoint
├── infer.py                    # Encode/decode evaluation CLI
├── export.py                   # Export standalone generator weights
├── prepare_dataset.py          # Pre-resample saved HF audio datasets to 24 kHz WAVs
├── pyproject.toml
└── requirements.txt
```

## Installation

Core dependencies are `torch` and `numpy` (`soundfile`, `torchaudio`, and `datasets` are optional):

```bash
pip install -e .
```

The root CLI scripts (`train.py`, `infer.py`, `export.py`, `prepare_dataset.py`) also add `src/` to `sys.path` automatically, so they run directly from the repository root without installation.

## Quickstart

### Python API

```python
import torch
from tinycodec import Config, build_model

cfg = Config()
model = build_model(cfg.model)
wav = torch.randn(2, 1, 16 * cfg.model.hop_length)
out = model(wav)  # out.wav: (2, 1, 32000), out.codes: (2, 8, 16)

codes = model.encode(wav)
reconstructed = model.decode(codes)
```

### Training

Checkpoints are written to `checkpoints/tinycodec_12hz/` and CSV logs to `logs/tinycodec_12hz/` (both outside `src/`):

```bash
python train.py --train-dir path/to/train --val-dir path/to/val
```

### Inference & Export

```bash
python infer.py --checkpoint checkpoints/tinycodec_12hz/latest.pt --n 3
python infer.py --checkpoint checkpoints/tinycodec_12hz/latest.pt --audio path/to/file.wav
python export.py --checkpoint checkpoints/tinycodec_12hz/latest.pt --out checkpoints/tinycodec_12hz/export
```
