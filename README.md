# VoxGlue

**VoxGlue** is a differentiable neural automatic mixing controller for singing vocal and accompaniment stems. Rather than generating audio waveforms through a black-box synthesis network, VoxGlue predicts bounded, physically interpretable mixing automation curves at 50 Hz that drive a lossless parametric mixing console—`DiffVoxConsole v5` during end-to-end training and a 64-bit native DSP chain at deployment.

[Source License (`Apache-2.0`)](LICENSE) · [Pretrained Weights Policy (`CC BY-NC-SA 4.0`)](WEIGHTS_LICENSE.md) · [Contributing Guide](CONTRIBUTING.md)

---

## Overview and Design Principles

- **Glass-Box Physical Console Control** — Predicts time-varying vocal fader riding, 12-band dynamic vocal equalization, Mid-channel accompaniment pocket carving, dynamics compression, harmonic air excitation, transient shaping, split-band de-essing, and stereo room/reverb parameters without introducing generative phase artifacts or lyric distortion.
- **Wide-Range Input Level Invariance (`±30 dB`)** — Pre-anchors dry vocal loudness via blind K-weighted relative calibration (`-1.5 dB` anchor against accompaniment) paired with strictly scale-covariant nonlinear DSP stages, maintaining `0.055 dB` vocal output LUFS spread across a `24 dB` (`±12 dB`) input gain sweep.
- **Dual Vocal Profile Specialization** — Provides dedicated configuration profiles for clean studio/cardioid dry vocals (`general`) and neural noise-suppressed mobile/room recordings (`dfnet3`, paired with DeepFilterNet3 preprocessing).
- **Static-Graph On-Device Deployment** — Replaces dynamic resize operators with fixed-matrix linear interpolation so exported graphs run deterministically on **ONNX Runtime (`opset 17`)** and **Apple 27 `CoreAI` FP16 (`.aimodel`, ANE/GPU)**.

## Model Architecture (`VoxGlue v5.0`, `VoxGlueFactoredMoENet`)

`VoxGlueFactoredMoENet` (`configs/voxglue_v5_general.yaml`, `configs/voxglue_v5_dfnet3.yaml`, ~9.9M parameters) processes fixed `10.0 s` (`500`-frame at `50 Hz`) stereo-aware spectral windows:

1. **171-Dimensional Dual-Stream Frontend (`[B, 500, 171]`)**:
   - **Dry Vocal Stream (`71` dims)** — 64 ERB log-power bands, broadband RMS, crest factor, subharmonic-aware log-F0, voicing confidence, sibilance ratio, active `v_p90` loudness anchor, and relative vocal-to-accompaniment level.
   - **Accompaniment Stream (`100` dims)** — 48 Mid-channel ERB bands, 48 Side-channel ERB bands, Mid/Side broadband RMS, Mid crest factor, and `b_rel_p75` accompaniment anchor.
2. **Orthogonal Factored Mixture-of-Experts (`K_dyn = 4 ⊥ K_space = 4`)**:
   - Shared dual-stream 2D time-frequency convolutional stem followed by five Conformer-TCN blocks with mid-network cross-attention between vocal and accompaniment representations.
   - **Phrase-Rate Dynamics Router (`Π_dyn(t)`, `2.5 Hz`)** — Time-varying soft routing across four Dynamics/EQ/Carving/Nonlinear experts, upsampled to `50 Hz` via a static `(500, 25)` linear interpolation matrix multiplication.
   - **Window-Level Spatial Router (`Π_space`)** — Orthogonally decoupled from vocal gain placement to route across four acoustic room and algorithmic reverb experts.
3. **Scale-Covariant Differentiable Console (`DiffVoxConsole v5`)**:
   - `2.8 kHz+` asymmetric even- and odd-harmonic tube/tape air exciter (`exciter_drive`).
   - `5 ms / 55 ms` differential-envelope transient designer (`transient_punch`).
   - Neural-steered `5.2 kHz` Blackman-sinc split-band dynamic de-esser (`deess_strength`).
   - Mid-only accompaniment spectral pocket carving (preserving stereo Side width), dynamic vocal EQ, compression, early reflections, and damped late reverberation.

## Runtime I/O Contract

| Tensor | Role | Shape | Range / Units | Description |
| :--- | :--- | :--- | :--- | :--- |
| `features` | Input | `[B, 500, 171]` | `float32` (50 Hz, 10.0 s) | Concatenated 71-dim dry vocal and 100-dim Mid/Side accompaniment features |
| `rider_db` | Output | `[B, 500, 1]` | `[-6.0, +6.0]` dB | Voiced-gated syllable fader rider combined with `2.5 Hz` phrase-level offset |
| `vocal_eq_db` | Output | `[B, 25, 12]` | `[-8.0, +8.0]` dB | `0.4 s` frame-rate 12-band parametric vocal equalization (`80 Hz – 14 kHz`) |
| `bgm_mid_cut_db` | Output | `[B, 500, 8]` | `[0.0, 4.5]` dB | Mid-channel dynamic accompaniment pocket carving across 8 vocal-presence bands |
| `global_params` | Output | `[B, 13]` | `[0.0, 1.0]` normalized | Track gains, compressor ratios/thresholds, ER/reverb sends, RT60, damping, `exciter_drive`, `transient_punch`, and `deess_strength` |

## Evaluation Summary (200-Track Held-Out Multi-Anchor Benchmark)

Evaluated across 200 held-out multitrack test mixtures (`seed = 20261224`) under both clean (`general`) and DeepFilterNet3-processed (`dfnet3`) vocal conditions:

| Model Profile | Pack Identifier | Architecture | Configuration | `general` Loss (↓) | `dfnet3` Loss (↓) |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `v4.2` | `mix-voxglue-*-v4` | `171d` Soft-EM MoE + voiced rider | `configs/voxglue_v4_2_*.yaml` | `1.2270` | `1.9473` |
| `v4.3` | `mix-voxglue-*-v4` | `active_v_p90` + Blackman de-esser + EMA | `configs/voxglue_v4_3_*.yaml` | `1.2222` | `1.9417` |
| **`v5.0` (`general`)** | `mix-voxglue-v4` | `~9.9M` Factored MoE + Console v5 | `configs/voxglue_v5_general.yaml` | **`1.2127`** | `1.9147` |
| **`v5.0` (`dfnet3`)** | `mix-voxglue-dfnet3-v4` | `~9.9M` Factored MoE + Console v5 | `configs/voxglue_v5_dfnet3.yaml` | `1.2231` | **`1.8906`** |

## Repository Structure

```text
configs/             Model architecture profiles (v1–v5) and declarative multi-stage experiment specs
notebooks/           Reproducible interactive evaluation and Colab workflow notebooks
src/voxglue/
  benchmark.py       Multi-anchor held-out evaluation suite and ±12 dB level-invariance sweep
  colab_ops.py       Remote training orchestration, monitoring, and artifact mirroring utilities
  config.py          Typed YAML configuration and runtime pack manifest definitions
  corpus_v3.py       Multitrack stem extraction, acoustic degradation, and feature shard builder
  degradation.py     Room, microphone, dynamic range, and noise-suppression vocal degradations
  dsp.py             Differentiable 48 kHz mixing console (DiffVoxConsole v5)
  experiment.py      Declarative multi-stage training and checkpoint resumption runner
  export.py          Static ONNX (opset 17) and Apple 27 CoreAI FP16 (.aimodel) exporters
  features.py        50 Hz 171-dim ERB, F0, sibilance, and Mid/Side accompaniment extractor
  losses.py          Multi-resolution spectral, loudness, masking, and modulation mixing losses
  model_v5.py        VoxGlueFactoredMoENet (Orthogonal Factored Dynamics + Space MoE)
  train_v3.py        Two-stage supervised + acoustic micro-calibration trainer with EMA
tests/               Deterministic CPU unit, DSP covariance, and static export parity tests
```

## Installation and CLI Workflows

```bash
# 1. Install package and development dependencies
pip install -e ".[dev]"

# 2. Run deterministic CPU unit and export-parity tests (no datasets downloaded)
python -m pytest tests/ -q

# 3. Execute or resume a declarative multi-stage training experiment
voxglue-experiment --spec configs/experiments/v5_60ep_scratch.yaml

# 4. Run the held-out benchmark and ±12 dB input level-invariance sweep
voxglue-eval \
  --config configs/voxglue_v5_dfnet3.yaml \
  --checkpoint runs/dfnet3_v5_60ep/best.pt

# 5. Export static ONNX (opset 17) or Apple 27 CoreAI FP16 (.aimodel) artifacts
voxglue-export \
  --config configs/voxglue_v5_dfnet3.yaml \
  --checkpoint runs/dfnet3_v5_60ep/best.pt \
  --out-dir artifacts/ \
  --format onnx
```

On macOS 27 with `coreai-torch` installed (`pip install -e ".[coreai]"`), pass `--format aimodel` to emit an Apple 27 `CoreAI` FP16 model bundle (`minOsVersion: "27.0"`).

## Licensing

VoxGlue uses a dual-licensing model separating software source code from trained neural weights:

- **Source Code** — Licensed under the [Apache License, Version 2.0](LICENSE).
- **Pretrained Weights and Exported Model Packs** — Licensed under [CC BY-NC-SA 4.0](WEIGHTS_LICENSE.md) (`"nonCommercialOnly": true`) whenever trained on non-commercial research multitrack corpora (`MUSDB18`, `MUSDB18-HQ`, `MoisesDB`, or `MedleyDB`). Model weights and copyrighted audio are never committed to Git.
