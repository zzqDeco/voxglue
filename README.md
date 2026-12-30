# VoxGlue

**VoxGlue** is a standalone, differentiable neural automatic mixing controller (`~9.9M` parameters in `v5.0`) that learns how to balance, dynamically equalize, pocket-carve, compress, restore air/transients, and spatialize singing vocal and accompaniment stems at `48 kHz`.

Instead of generating raw black-box audio waveforms, `VoxGlueFactoredMoENet` predicts bounded physical mixing automation curves at `50 Hz`, which are applied losslessly through a differentiable DSP mixing console (`DiffVoxConsole v5` during training, host-app 64-bit DSP during deployment).

## Licensing (Dual License)

- **Source Code:** [Apache-2.0](LICENSE)
- **Pretrained Weights / Exported Packs:** [CC BY-NC-SA 4.0](WEIGHTS_LICENSE.md) when trained on `MUSDB18`, `MUSDB18-HQ`, `MoisesDB`, or `MedleyDB` (non-commercial research use only, preserve attribution, never commit weights to Git).

## VoxGlue v5.0 Architecture (`v5_factored_moe`, `~9.9M` params)

- **Input (`50 Hz`, fixed `10.0 s` window):** `[B, 500, 171]` (blind K-weighted vocal pre-anchored at `-1.5 dB` relative to BGM for `±30 dB` input level invariance)
  - Dry vocal `V_dry` (`71` dims): 64 ERB log-power bands, RMS, crest factor, subharmonic log-F0, voicing confidence, sibilance ratio, active `v_p90` anchor, and relative level `v_rel`.
  - Accompaniment `B_inst` (`100` dims): 48 Mid ERB bands, 48 Side ERB bands, `b_mid_rms`, crest factor, `b_side_rms`, and `b_rel_p75`.
- **Orthogonal Factored MoE (`K_dyn=4 ⊥ K_space=4` -> 16 combinations):**
  - Shared dual-stream 2D-TF frontend + 5 Conformer-TCN blocks with mid-network cross-attention.
  - **Phrase-rate (`2.5 Hz`) Time-Varying Soft Router (`Π_dyn(t)`)** for 4 Dynamics/EQ/Carving/Nonlinear experts, upsampled to `50 Hz` via a static `(500, 25)` linear interpolation `MatMul` (zero dynamic `Resize` ops — CoreAI ANE FP16 & ONNX opset 17 safe).
  - **Orthogonal Window-Level Space Router (`Π_space`)** decoupled from vocal level placement for 4 Room/Reverb experts.
- **Console v5 Nonlinear Physical Modules (all `±30 dB` scale-covariant):**
  1. `2.8 kHz+` asymmetric even+odd tube/tape harmonic air exciter (`exciter_drive`)
  2. `5 ms / 55 ms` differential-envelope transient designer (`transient_punch`)
  3. Neural-steered dynamic `5.2 kHz` Blackman-sinc split-band de-esser (`deess_strength`)
- **Outputs:**
  - `rider_db`: `(B, 500, 1)` in `[-6, +6] dB` (fast voiced-gated syllable rider + slow `2.5 Hz` phrase offset `±2.0 dB`)
  - `vocal_eq_db`: `(B, 25, 12)` in `[-8, +8] dB` (`0.4 s` slow frames, 12 bands `80 Hz – 14 kHz`)
  - `bgm_mid_cut_db`: `(B, 500, 8)` in `[0, 4.5] dB` (Mid-only dynamic pocket carving, Side preserved)
  - `global_params`: `(B, 13)` normalized `[0, 1]` (track gains, compressor parameters, ER/reverb send, RT60, damping ratio, `exciter_drive`, `transient_punch`, `deess_strength`)

## Generations & Issue #8 Benchmark (200 Tracks, `seed=20261224`)

| Generation / Profile | Pack ID | Architecture | Config | `general` Loss ↓ | `dfnet3` Loss ↓ |
| :--- | :--- | :--- | :--- | ---: | ---: |
| **v1 General Baseline** | `mix-voxglue-v1` | `1.76M` single-head (`200d` + `V_ref`) | `configs/voxglue_v1.yaml` | — | — |
| **v2 DFNet3 Baseline** | `mix-voxglue-dfnet3-v2` | `1.76M` single-head + covariant scaling | `configs/voxglue_dfnet3_v2.yaml` | — | — |
| **v3 Base MoE** | `mix-voxglue-*-v3` | `~9.0M` `134d` 2D-TF + `M=4` Soft-EM MoE | `configs/voxglue_v3_*.yaml` | — | — |
| **v4.2_full** | `mix-voxglue-*-v4` | `171d` + masking skip + voiced rider + Stage-2 | `configs/voxglue_v4_2_*.yaml` | `1.2270` | `1.9473` |
| **v4.3** | `mix-voxglue-*-v4` | `active_v_p90` + 5-tap LPF + Blackman de-esser + EMA | `configs/voxglue_v4_3_*.yaml` | `1.2222` | `1.9417` |
| **v5.0 (`v5_32ep_warm`)** | `mix-voxglue-*-v4` | `~9.9M` `v5_factored_moe` (warm from `v4.3`) | `configs/experiments/v5_32ep_warm_v43.yaml` | `1.2132` | `1.9006` |
| **v5.0 (`general` shipped 🏆)** | `mix-voxglue-v4` | `~9.9M` `v5_factored_moe` (`24 S1 + 8 S2`, scratch, Ep 28) | `configs/voxglue_v5_general.yaml` | **`1.2127`** | `1.9147` |
| **v5.0 (`dfnet3` shipped 🏆)** | `mix-voxglue-dfnet3-v4` | `~9.9M` `v5_factored_moe` (`48 S1 + 12 S2`, scratch, Ep 49) | `configs/voxglue_v5_dfnet3.yaml` | `1.2231` | **`1.8906`** |

- **`dfnet3` v5.0 (60-epoch scratch, Ep 49)** improves `-0.0510` over `v4.3` and achieves **`0.055 dB`** vocal output LUFS spread across a `±12 dB` (`24 dB`) input level sweep (`max drift = 0.0016`).
- **`general` v5.0 (32-epoch scratch, Ep 28)** improves `-0.0096` over `v4.3` while remaining invariant under `±12 dB` input level shifts. Clean stems prefer the tighter `24 S1 + 8 S2` schedule, whereas DFNet3-denoised stems benefit from extended `48 S1 + 12 S2` regularization.
- **Stage-2 micro-calibration ablation** (`3 ep`, `lr=1.2e-5`, reset optimizer, `55%` replay) reached `1.2197` on `general` in 1 epoch (beating the old 12-epoch higher-LR Stage 2 at `1.2231`).

## CLI Workflows

```bash
# Train / resume a declarative multi-stage experiment
voxglue-experiment --spec configs/experiments/v5_60ep_scratch.yaml

# Watch & mirror Colab runs (plus passive queue-and-watch chaining)
voxglue-colab watch --session voxglue --repo-dir . --spec configs/experiments/v5_60ep_scratch.yaml --mirror-dir <dir>

# Evaluate Issue #8 3-anchor benchmark + ±12 dB level-invariance sweep
voxglue-eval --config configs/voxglue_v5_dfnet3.yaml --checkpoint runs/dfnet3_v5_60ep/best.pt

# Export ONNX (opset 17) or Apple 27 CoreAI FP16 (.aimodel) pack
voxglue-export \
  --config configs/voxglue_v5_dfnet3.yaml \
  --checkpoint runs/dfnet3_v5_60ep/best.pt \
  --out-dir artifacts/ \
  --format onnx
```

On macOS 27 with `coreai-torch` installed, pass `--format aimodel` to emit an Apple 27 CoreAI FP16 bundle with `minOsVersion: "27.0"`.

## Local CPU Smoke Test

```bash
python -m pytest tests/
```

All unit/smoke tests run on tiny synthetic tensors (`device="cpu"`) and never download datasets or train locally.
