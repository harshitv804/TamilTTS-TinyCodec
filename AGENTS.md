# AGENTS.md — LLG Neural Vocoder

This file gives coding agents the context needed to work in this repository.

## Project overview

- **Name:** LLG neural vocoder (`vocoder` package).
- **Language:** Python 3.12, PyTorch 2.15 (CUDA 13.4 build available).
- **Purpose:** Convert log-mel spectrograms into raw waveforms. A bidirectional
  transformer encoder over mel frames feeds a HiFi-GAN-style transposed-conv
  waveform decoder. Training objective is multi-resolution STFT + log-mel L1.
- **Layout:** flat package. The directory `vocoder/` *is* the package; there is no
  nested `vocoder/vocoder`. Import it from the parent directory:

  ```python
  import sys, os
  sys.path.insert(0, os.path.dirname(os.getcwd()))  # when CWD is the package dir
  import vocoder
  ```

  Or run from `C:\Users\TESS\Documents` (parent) so `import vocoder` resolves.
- **No git history yet** (branch `main`, no commits). Treat the working tree as
  the source of truth.

## Environment

- Virtualenv: `.venv/` inside the package directory (Windows). Python:
  `.venv\Scripts\python.exe`.
- Only hard dependencies: `torch`, `numpy`. Optional, gracefully handled when
  missing: `soundfile`/`torchaudio` (audio I/O & resampling), `datasets`
  (HuggingFace corpora), `tensorboard` (logging). The stdlib `wave` module is
  the fallback for WAV read/write.
- No `pip` is installed in the venv; do not attempt `pip install`. If a new
  dependency is genuinely required, ask the user.

## Module map

| File | Responsibility |
|---|---|
| `__init__.py` | Public API exports (`Config`, `build_model`, `LLGGenerator`, encoders/decoders). |
| `config.py` | Nested dataclasses `LLGConfig`, `AudioConfig`, `DataConfig`, `TrainConfig`, `Config`, plus `apply_overrides`. |
| `model.py` | `LLGGenerator` (mel -> encoder -> decoder) and `build_model`. |
| `encoder.py` | `LLGTransformerEncoder` (bidirectional transformer over mel frames). |
| `decoder.py` | `ResBlock`, `DecoderStage`, `LLGWaveformDecoder` (mel stem + latent fusion + upsampling). |
| `mel.py` | `MelSpectrogram`, `mel_filterbank`, `hz_to_mel`/`mel_to_hz` (Slaney-mel, librosa-compatible). |
| `losses.py` | `MultiResolutionSTFTLoss`, `GeneratorLoss`, `DEFAULT_RESOLUTIONS`. |
| `audio.py` | Audio I/O, resampling, mel-stats load/compute, `scan_audio_files`. |
| `utils.py` | `set_seed`, `ModelEma`, `Logger`, `AverageMeter`, `autocast_dtype`, `count_parameters`. |
| `trainer.py` | `Trainer`, `train_from_config`. |
| `data/dataset.py` | `VocoderDataset`, `HFVocoderDataset`, loaders, `waveform_from_row`. |
| `data/collate.py` | `VocoderBatch`, `VocoderCollator`, `vocoder_collate`. |
| `components/` | Encoder building blocks (attention, conv, ffn, embeddings, rope, blocks). |

There is **no** `train.py`, `compute_stats.py`, or inference script in the repo
yet; training is driven programmatically via `train_from_config(cfg, device)`.

## Configuration

- Hyper-parameters are nested dataclasses so a whole config can be serialized to
  a checkpoint and rebuilt. Override from the command line with `key=value`
  pairs using dotted paths, e.g. `model.dim=256 model.n_heads=8 train.batch_size=8`
  (handled by `apply_overrides`).
- Cross-section invariants are checked in `Config.validate()`:
  - `model.mel_channels == audio.n_mels`
  - `model.sample_rate == audio.sample_rate`
  - `product(model.decoder_factors) == audio.hop_length`
  - `data.segment_frames <= model.max_seq_len`
- Defaults: 80 mels, 22050 Hz, hop 256, 256-frame crops (~2.97 s), 4-stage
  decoder (4x4x4x4 = 256).

## Key invariants / contracts

- **Alignment:** `wav.numel() == mel.size(-1) * hop_length`. Mel frames are
  computed with `center=True` (one extra frame) then trimmed so the decoder's
  `T * hop_length` output aligns sample-for-sample with the target.
- **Masking:** `mel_mask` is `(B, T)` bool, `True` = real frame. Padded
  positions are zeroed in both mel and waveform; STFT loss maps the mel mask to
  frame-level masks so padded tails never leak. Decoder zeros padded frames and
  their generated samples.
- **Standardization:** log-mel is standardized with dataset stats
  (`data/mel_stats.json`); falls back to `audio.mel_mean/std`. Run
  `compute_mel_stats` (in `audio.py`) for better normalization.
- **Imports:** modules use relative imports (`from .config import ...`), so the
  package must be imported as `vocoder`, not as top-level modules.

## How to run / validate

Smoke-test the package imports and a forward pass:

```python
import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))
import torch
from vocoder import Config, build_model
cfg = Config()
cfg.data.train_dir = "data/train"  # or configure a dataset
m = build_model(cfg.model)
mel = torch.randn(2, cfg.audio.n_mels, 64)
out = m(mel)
assert out.shape == (2, 1, 64 * cfg.audio.hop_length)
```

Training:

```python
from vocoder.trainer import train_from_config
from vocoder.config import Config
cfg = Config()
# configure data.* ...
train_from_config(cfg, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
```

No test suite exists. There are no lint/format tools installed. Validate changes
by importing the package and running a forward pass; for training paths, run a
short training loop on a tiny dataset.

## Coding conventions

- `from __future__ import annotations` at the top of every module.
- Type hints throughout; dataclasses for config and batch objects.
- Relative imports within the package.
- Optional dependencies are imported lazily inside functions with `# type: ignore`
  and a helpful `ImportError` message.
- Device/dtype handling follows the existing patterns (autocast via
  `autocast_dtype`, `GradScaler` only for fp16 on CUDA).
- Keep new modules consistent with the existing structure and `__all__` exports.
- Do not add dependencies without asking; prefer stdlib/torch/numpy.

## Notes for agents

- The working directory reported by the harness is the package dir
  (`.../vocoder`), not its parent. Account for the flat-package import rule
  above.
- `.venv/` and `__pycache__/` are present; do not commit them.
- `runs/` (training output) is created at runtime under `train.out_dir`.
- Audio backends are tried in order: soundfile -> torchaudio -> stdlib `wave`.
  Plain PCM WAV works with no extra packages.