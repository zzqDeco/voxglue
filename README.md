<div align="center">

<h1>VoxGlue</h1>

<p><strong>Differentiable Neural Automatic Mixing Console Controller for Singing Vocals &amp; Accompaniment</strong></p>

<p>Glass-box 50 Hz physical mixing automation trained end-to-end through <code>DiffVoxConsole v5</code> &mdash; built for the <a href="https://github.com/zzqDeco/singee"><strong>Singee</strong></a> open-source vocal studio.</p>

<p>
  <a href="https://github.com/zzqDeco/voxglue/releases/latest">
    <img src="https://img.shields.io/github/v/release/zzqDeco/voxglue?label=Release&color=6366f1&style=flat-square" alt="Latest Release" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/Code%20License-Apache--2.0-10b981?style=flat-square" alt="Apache-2.0 Code License" />
  </a>
  <a href="WEIGHTS_LICENSE.md">
    <img src="https://img.shields.io/badge/Weights-CC%20BY--NC--SA%204.0-f59e0b?style=flat-square" alt="CC BY-NC-SA 4.0 Weights License" />
  </a>
  <img src="https://img.shields.io/badge/Audio-48%20kHz%20Stereo-0ea5e9?style=flat-square" alt="48 kHz Stereo" />
  <img src="https://img.shields.io/badge/Export-ONNX%2017%20%C2%B7%20Apple%2027%20CoreAI-111827?style=flat-square" alt="ONNX 17 and Apple 27 CoreAI" />
</p>

<p>
  <a href="#why-differentiable-console-control">Why Differentiable Console?</a> &nbsp;&middot;&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;&middot;&nbsp;
  <a href="#runtime-io-contract">Runtime Contract</a> &nbsp;&middot;&nbsp;
  <a href="#pretrained-model-packs--benchmarks">Model Zoo &amp; Benchmarks</a> &nbsp;&middot;&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;&middot;&nbsp;
  <a href="#citation">Citation</a>
</p>

</div>

---

## Why Differentiable Console Control?

Automatic mixing systems that synthesize waveforms directly inside a neural network often introduce phase smearing, metallic coloration, or lyric artifacts—and give engineers no inspectable controls afterward. Static vocal presets avoid generative artifacts, but fail to adapt across wildly different recording levels, room acoustics, and dense accompaniment arrangements.

**VoxGlue predicts bounded, physically interpretable mixing console curves at 50 Hz**—driving `DiffVoxConsole v5` during end-to-end differentiable training and a matching 64-bit native DSP chain at deployment.

| Dimension | Black-Box Neural Mixers | Static Vocal Presets | **VoxGlue (Neural Controller + Console)** |
| :--- | :--- | :--- | :--- |
| **Generative / Phase Artifacts** | Common on sibilants & breaths | None | **None — lossless physical DSP path** |
| **Song-Adaptive BGM Pocket Carving** | Opaque | Fixed EQ | **Dynamic Mid-only 8-band spectral carving** |
| **Input Level Invariance (`±30 dB`)** | Sensitive to gain shifts | Breaks compressor thresholds | **`0.055 dB` vocal LUFS spread across `±12 dB` sweep** |
| **Studio vs. Denoised Mobile Profiles** | Single compromise model | Manual retuning | **Dedicated `general` & `dfnet3` profiles** |
| **Inspectable & Editable Parameters** | No | Yes | **Fully exposed fader, EQ, carving & FX curves** |

### Key Highlights

- **Wide-Range Input Level Invariance (`±30 dB`)** — Pre-anchors dry vocal loudness via blind K-weighted relative calibration (`-1.5 dB` anchor against accompaniment) paired with strictly scale-covariant nonlinear DSP stages, keeping output vocal loudness within **`0.055 dB` LUFS** across a `24 dB` (`±12 dB`) input gain sweep.
- **Orthogonal Factored Mixture-of-Experts (`K_dyn = 4 ⊥ K_space = 4`)** — Decouples phrase-rate dynamics/EQ/carving specialization (`2.5 Hz`) from window-level acoustic room and reverb selection (`Π_space`).
- **Dual Vocal Profile Specialization** — Ships separate configurations and packs for clean studio/cardioid vocals (`general`) and neural noise-suppressed mobile/room recordings (`dfnet3`, paired with DeepFilterNet3 preprocessing).
- **Static-Graph On-Device Deployment** — Replaces dynamic resize operators with fixed `(500, 25)` linear interpolation matrix multiplication so exported models run deterministically on **ONNX Runtime (`opset 17`)** and **Apple 27 `CoreAI` FP16 (`.aimodel`, ANE/GPU)**.

---

## Architecture

`VoxGlueFactoredMoENet` (`configs/voxglue_v5_general.yaml`, `configs/voxglue_v5_dfnet3.yaml`, `~9.9M` parameters) operates on `10.0 s` (`500`-frame at `50 Hz`) stereo-aware dual-stream spectral windows:

```mermaid
flowchart LR
  VoxIn["Dry Vocal Features [B, 500, 71] (64 ERB, RMS, Crest, F0, Voicing, Sib, v_p90)"] --> Stem["Shared 2D TF Conv Stem + 5x Conformer-TCN + Cross-Attention"]
  BgmIn["Accompaniment Features [B, 500, 100] (48 Mid ERB, 48 Side ERB, RMS, Crest, b_rel_p75)"] --> Stem
  Stem --> DynRouter["Phrase-Rate Dynamics Router (2.5 Hz, 4 Experts) + Static (500, 25) Upsample"]
  Stem --> SpaceRouter["Window-Level Spatial Router (4 Room & Reverb Experts)"]
  DynRouter --> Curves["Automation: rider_db, vocal_eq_db, bgm_mid_cut_db"]
  SpaceRouter --> Globals["global_params [B, 13] (Gains, Comp, ER/Reverb, Exciter, Transient, De-Ess)"]
  Curves --> Console["DiffVoxConsole v5 (48 kHz Lossless Differentiable Console)"]
  Globals --> Console
  Console --> MixOut["Final Stereo Mix (48 kHz)"]
```

### Physical Console Stages (`DiffVoxConsole v5`)

| Console Stage | Control Rate | Physical Mechanism |
| :--- | :---: | :--- |
| **Vocal Fader Rider** | `50 Hz` + `2.5 Hz` | Voiced-gated syllable riding (`±6.0 dB`) combined with smooth phrase-level offset |
| **Dynamic Vocal EQ** | `2.5 Hz` (`0.4 s`) | 12-band parametric vocal equalization spanning `80 Hz – 14 kHz` (`±8.0 dB`) |
| **BGM Mid Pocket Carving** | `50 Hz` | 8-band Mid-channel accompaniment attenuation (`0.0 – 4.5 dB`), preserving stereo Side width |
| **Harmonic Air Exciter** | Window | `2.8 kHz+` scale-covariant asymmetric even/odd-harmonic tube & tape excitation (`exciter_drive`) |
| **Transient Designer** | Window | `5 ms / 55 ms` differential-envelope vocal transient shaping (`transient_punch`) |
| **Split-Band De-Esser** | Window | Neural-steered `5.2 kHz` Blackman-sinc dynamic split-band de-essing (`deess_strength`) |
| **Dynamics & Space** | Window | Scale-covariant compression, early reflections, damped late reverb, and RT60 control |

---

## Runtime I/O Contract

| Tensor | Role | Shape | Range / Units | Description |
| :--- | :--- | :--- | :--- | :--- |
| `features` | Input | `[B, 500, 171]` | `float32` (`50 Hz`, `10.0 s`) | Concatenated `71`-dim dry vocal and `100`-dim Mid/Side accompaniment features |
| `rider_db` | Output | `[B, 500, 1]` | `[-6.0, +6.0]` dB | Voiced-gated syllable fader rider combined with `2.5 Hz` phrase-level offset |
| `vocal_eq_db` | Output | `[B, 25, 12]` | `[-8.0, +8.0]` dB | `0.4 s` frame-rate 12-band parametric vocal equalization (`80 Hz – 14 kHz`) |
| `bgm_mid_cut_db` | Output | `[B, 500, 8]` | `[0.0, 4.5]` dB | Mid-channel dynamic accompaniment pocket carving across 8 vocal-presence bands |
| `global_params` | Output | `[B, 13]` | `[0.0, 1.0]` normalized | Track gains, compressor parameters, ER/reverb sends, RT60, damping, `exciter_drive`, `transient_punch`, and `deess_strength` |

---

## Pretrained Model Packs & Benchmarks

### Pretrained Release Packs (`v0.5.0`)

Pretrained bundles and SHA-256 verification checksums (`release-checksums.json`) are published on [GitHub Releases](https://github.com/zzqDeco/voxglue/releases/tag/v0.5.0). Weights are never committed to Git.

| Profile | Pack Identifier | Target Input | CoreAI FP16 Bundle | ONNX Runtime Bundle | Standalone ONNX |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`general`** | `mix-voxglue-v4` | Clean studio / cardioid dry vocals | [CoreAI (`19.0 MB`)](https://github.com/zzqDeco/voxglue/releases/download/v0.5.0/mix-voxglue-v4-0.5.0-coreai.tar.gz) | [ONNX Pack (`38.1 MB`)](https://github.com/zzqDeco/voxglue/releases/download/v0.5.0/mix-voxglue-v4-0.5.0-onnx.tar.gz) | [.onnx](https://github.com/zzqDeco/voxglue/releases/download/v0.5.0/mix-voxglue-v4-0.5.0.onnx) |
| **`dfnet3`** | `mix-voxglue-dfnet3-v4` | DeepFilterNet3-cleaned mobile / room vocals | [CoreAI (`19.1 MB`)](https://github.com/zzqDeco/voxglue/releases/download/v0.5.0/mix-voxglue-dfnet3-v4-0.5.0-coreai.tar.gz) | [ONNX Pack (`38.1 MB`)](https://github.com/zzqDeco/voxglue/releases/download/v0.5.0/mix-voxglue-dfnet3-v4-0.5.0-onnx.tar.gz) | [.onnx](https://github.com/zzqDeco/voxglue/releases/download/v0.5.0/mix-voxglue-dfnet3-v4-0.5.0.onnx) |

> Verify downloaded artifacts against [`release-checksums.json`](https://github.com/zzqDeco/voxglue/releases/download/v0.5.0/release-checksums.json).

### 200-Track Held-Out Multi-Anchor Benchmark (`seed = 20261224`)

Evaluated across 200 held-out multitrack test mixtures under both clean (`general`) and DeepFilterNet3-processed (`dfnet3`) vocal regimes:

| Model Generation | Pack Identifier | Key Architectural Milestone | Configuration | `general` Loss (↓) | `dfnet3` Loss (↓) |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `v4.2` | `mix-voxglue-*-v4` | `171d` Soft-EM MoE + voiced rider | `configs/voxglue_v4_2_*.yaml` | `1.2270` | `1.9473` |
| `v4.3` | `mix-voxglue-*-v4` | `active_v_p90` + Blackman de-esser + EMA | `configs/voxglue_v4_3_*.yaml` | `1.2222` | `1.9417` |
| **`v5.0` (`general`)** | `mix-voxglue-v4` | `~9.9M` Orthogonal Factored MoE + Console v5 | `configs/voxglue_v5_general.yaml` | **`1.2127`** | `1.9147` |
| **`v5.0` (`dfnet3`)** | `mix-voxglue-dfnet3-v4` | `~9.9M` Orthogonal Factored MoE + Console v5 | `configs/voxglue_v5_dfnet3.yaml` | `1.2231` | **`1.8906`** |

- **Input Level Invariance (`v5.0`)**: `0.055 dB` vocal output LUFS spread across a `24 dB` (`-12 dB` to `+12 dB`) input gain sweep.

---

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

---

## Quickstart

### 1. Install & Run Deterministic CPU Tests

```bash
pip install -e ".[dev]"
python -m pytest tests/ -q
```

### 2. Train, Evaluate & Export

```bash
# Execute or resume a declarative multi-stage training experiment
voxglue-experiment --spec configs/experiments/v5_60ep_scratch.yaml

# Run the 200-track held-out benchmark and ±12 dB input level-invariance sweep
voxglue-eval \
  --config configs/voxglue_v5_dfnet3.yaml \
  --checkpoint runs/dfnet3_v5_60ep/best.pt

# Export a static ONNX (opset 17) bundle
voxglue-export \
  --config configs/voxglue_v5_dfnet3.yaml \
  --checkpoint runs/dfnet3_v5_60ep/best.pt \
  --out-dir artifacts/ \
  --format onnx
```

On **macOS 27** with `coreai-torch` installed (`pip install -e ".[coreai]"`), pass `--format aimodel` to emit an Apple 27 `CoreAI` FP16 bundle (`minOsVersion: "27.0"`). See [`CONTRIBUTING.md`](CONTRIBUTING.md) for development and PR guidelines.

---

## Ecosystem

- **[Singee](https://github.com/zzqDeco/singee)** — Local-first vocal recording, monitoring, mixing, and export app for macOS 27, iOS 27, and Android.
- **[VoxTune](https://github.com/zzqDeco/voxtune)** — Accompaniment- and reference-aware 100 Hz neural pitch correction & note segmentation controller.

---

## Licensing & Dataset Provenance

VoxGlue enforces a strict dual-licensing boundary separating software source code from trained neural weights:

- **Source Code** — Licensed under the **[Apache License, Version 2.0](LICENSE)**.
- **Pretrained Weights & Exported Model Packs** — Licensed under **[CC BY-NC-SA 4.0](WEIGHTS_LICENSE.md)** (`"nonCommercialOnly": true`) whenever trained on non-commercial research multitrack corpora (`MUSDB18`, `MUSDB18-HQ`, `MoisesDB`, or `MedleyDB`). Model weights and copyrighted audio are never committed to Git.

---

## Citation

If you use VoxGlue in research or open-source audio tooling, please cite:

```bibtex
@software{voxglue,
  title  = {VoxGlue: Differentiable Neural Automatic Mixing Console Controller},
  author = {Singee Contributors},
  url    = {https://github.com/zzqDeco/voxglue},
  license = {Apache-2.0}
}
```
