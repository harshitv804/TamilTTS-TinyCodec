# AGENTS.md — LLG Neural Vocoder

This file gives coding agents the context needed to work in this repository.

## Project overview

- **Name:** LLG neural vocoder (`vocoder` package).
- **Language:** Python 3.12, PyTorch 2.15 (CUDA 13.4 build available).
- **Purpose:** Convert log-mel spectrograms into raw waveforms. A bidirectional
  transformer encoder over mel frames feeds a HiFi-GAN-style transposed-conv
  waveform decoder. Training is adversarial: reconstruction (multi-resolution
  STFT + log-mel L1) plus a hinge adversarial loss and feature matching against
  multi-period and complex-STFT discriminators.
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
  (HuggingFace corpora). The stdlib `wave` module is
  the fallback for WAV read/write.
- No `pip` is installed in the venv; do not attempt `pip install`. If a new
  dependency is genuinely required, ask the user.

## Module map

| File | Responsibility |
|---|---|
| `__init__.py` | Public API exports (`Config`, `build_model`, `LLGGenerator`, encoders/decoders). |
| `config.py` | Nested dataclasses `LLGConfig`, `AudioConfig`, `DataConfig`, `TrainConfig`, `Config`. |
| `model.py` | `LLGGenerator` (mel -> encoder -> decoder) and `build_model`. |
| `encoder.py` | `LLGTransformerEncoder` (bidirectional transformer over mel frames). |
| `decoder.py` | `ResBlock`, `DecoderStage`, `LLGWaveformDecoder` (mel stem + `SiLU(RMSNorm(mel + latent_proj(latent)))` merge + upsampling, linear output head; fully deterministic, no noise input). |
| `mel.py` | `MelSpectrogram`, `mel_filterbank`, `hz_to_mel`/`mel_to_hz` (Slaney-mel, librosa-compatible). |
| `losses.py` | `MultiResolutionSTFTLoss`, `ReconstructionLoss` (mel L1 + MR-STFT), `FeatureMatchingLoss`, `HingeGeneratorAdversarialLoss`, `HingeDiscriminatorAdversarialLoss`, `DEFAULT_RESOLUTIONS`. |
| `discriminator.py` | `PeriodDiscriminator`/`MultiPeriodDiscriminator` (periods 2,3,5,7,11), `ComplexSTFTDiscriminator`/`MultiResolutionDiscriminator` (real+imag as 2 channels), `CombinedDiscriminator` (one forward call over every sub-discriminator). All weight-normalised. |
| `audio.py` | Audio I/O, resampling, mel-stats load/compute, `scan_audio_files`. |
| `utils.py` | `set_seed`, `seed_worker`, `count_parameters`. |
| `train.py` | Training entrypoint (`main`). |
| `infer.py` | Checkpoint -> waveform CLI with per-file reconstruction metrics and high-band spectral flatness for the prediction and the reference. |
| `data/dataset.py` | `VocoderDataset`, `HFVocoderDataset`, loaders, `waveform_from_row`. |
| `data/collate.py` | `VocoderBatch`, `VocoderCollator`. |
| `data/builders.py` | `build_datasets`, `build_loader` (dataset/loader construction). |
| `components/` | Encoder building blocks (attention, conv, ffn, embeddings, rope, blocks). |

Mel statistics for this corpus live in `data/mel_stats.json` (mean `-7.8165`,
std `3.8340`); regenerate with `compute_mel_stats` if the front end changes.

## Configuration

- Hyper-parameters are nested dataclasses; `Config.to_dict()` serializes them
  (e.g. to `config.json`), and `Config.validate()` checks cross-section
  invariants:
  - `model.mel_channels == audio.n_mels`
  - `model.sample_rate == audio.sample_rate`
  - `product(model.decoder_factors) == audio.hop_length`
  - `data.segment_frames <= model.max_seq_len`
- Defaults: 80 mels, 24000 Hz, hop 256, 256-frame crops (~2.73 s), 4-stage
  decoder (4x4x4x4 = 256) with channels `(256, 128, 64, 32, 16)`. The decoder is
  fully deterministic — there is no noise input. Kernel widths are configurable
  via `model.upsample_kernel_sizes` (default `(16, 16, 16, 16)`) and
  `model.resblock_kernel_sizes` (default `(3, 3, 3)`).
- Loss weights live in `train.*`: `stft_loss_weight=1.0`, `mel_loss_weight=1.0`,
  `adversarial_loss_weight=1.0`, `feature_matching_loss_weight=2.0`.
- Discriminators are configured in `model.*`: `discriminator_periods=(2,3,5,7,11)`
  and `discriminator_stft_resolutions=((1024,256,1024),(2048,512,2048),(512,128,512))`.
  The discriminator trains at `train.discriminator_learning_rate` (2e-4), is
  unclipped by default (`train.discriminator_grad_clip=0.0`) and each step sees a
  random `train.discriminator_window_frames` (64) crop, not the full segment.
- Data sources (`data.*`): `dataset_dir` (saved `Dataset`/`DatasetDict`) plus
  optional `val_dataset_dir` for a separate validation dataset; otherwise
  `train_dir` / `val_dir` scan raw audio files. `hf_audio_column` /
  `hf_path_column` select the audio columns.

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
- **Adversarial gradient path:** the discriminator crop (`discriminator_window`)
  must slice `pred` *before* detaching, otherwise the adversarial and feature
  matching terms produce no gradient for the generator. Only the discriminator
  update sees `fake_segment.detach()`.
- **Both hinge halves must be differentiable.** `D(real)` is evaluated with
  gradient flow under the same autocast as `D(fake)`; computed under
  `no_grad`, the `relu(1 - D(real))` term becomes a constant and the
  discriminator is only ever trained to score fakes low (silent, since the
  logged value still looks right).
- **Feature matching uses one discriminator.** Real features are recomputed
  from the discriminator after its optimizer step, so both sides of the L1 come
  from the same weights.
- **Sub-discriminator normalisation:** both hinge losses and the feature
  matching loss *average* over the 8 sub-discriminators. HiFi-GAN sums them,
  but it also weights mel reconstruction at 45; with every weight here O(1),
  summing would make the adversarial term dominate reconstruction. Equivalent
  to HiFi-GAN at `adversarial_loss_weight ≈ 8`.
- **Checkpoints:** a `.pt` holds `generator`, `discriminator`,
  `generator_optimizer`, `discriminator_optimizer`, `generator_scheduler`,
  `discriminator_scheduler`, `mel_stats` and `step`. `infer.py` reads
  `generator` only.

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

Training (one discriminator update, then one generator update, per step):

```python
from vocoder.train import main
from vocoder.config import Config
cfg = Config()
# configure data.* ...
main(cfg)
```

Inference on a checkpoint (writes `<stem>_pred.wav` / `<stem>_ref.wav`):

```powershell
uv run infer.py --checkpoint runs/vocoder/latest.pt --n 3
uv run infer.py --checkpoint runs/vocoder/latest.pt --audio path\to\file.m4a
```

The report prints `melL1`, `stft_sc`, `logmag`, `total`, plus `flatness` and
`refFlat` — energy-weighted spectral flatness above 4 kHz (1.0 = white noise,
near 0 = pure tone, `nan` when the band is empty). A prediction that is *less*
flat than its reference in the high band is the frame-rate buzz signature.

No test suite exists. There are no lint/format tools installed. Validate changes
by importing the package and running a forward pass; for training paths, run a
short training loop on a tiny dataset.

## Coding conventions

- `from __future__ import annotations` at the top of every module.
- Type hints throughout; dataclasses for config and batch objects.
- Relative imports within the package.
- Optional dependencies are imported lazily inside functions with `# type: ignore`
  and a helpful `ImportError` message.
- Device/dtype handling follows the existing patterns (model in fp32, bf16
  autocast for compute).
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