# VoxGlue

**VoxGlue** is a standalone, differentiable neural automatic mixing controller (`~1.6M` parameters) that learns how to balance, dynamically equalize, pocket-carve, compress, and spatialize singing vocal and accompaniment stems at `48 kHz`.

Instead of generating raw black-box audio waveforms, `VoxGlueNet` predicts bounded physical mixing automation curves at `50 Hz`, which are applied losslessly through a differentiable DSP mixing console (`DiffVoxConsole` during training, host-app 64-bit DSP during deployment).

## Licensing (Dual License)

- **Source Code:** [Apache-2.0](LICENSE)
- **Pretrained Weights / Exported Packs:** [CC BY-NC-SA 4.0](WEIGHTS_LICENSE.md) when trained on `MUSDB18`, `MUSDB18-HQ`, `MoisesDB`, or `MedleyDB` (non-commercial research use only, preserve attribution, never commit weights to Git).

## Architecture

- **Input (`50 Hz`, fixed `10.0 s` window):** `[B, 500, 200]`
  - Dry vocal `V_dry` (`68` dims): 64 ERB log-power bands, RMS, crest factor, fast spectral log-F0, voicing confidence.
  - Accompaniment `B_inst` (`66` dims): 48 Mid ERB bands, 16 Side ERB bands, short-term loudness, crest factor.
  - Optional reference vocal `V_ref` (`66` dims): 64 ERB bands, reverb tail ratio, `has_ref` flag (50% blind dropout during training, cross-chunk `>= 20 s` separation to prevent cheating).
- **Backbone:** Stream Conv1d encoders -> Bidirectional Vocal-BGM Cross-Attention -> `V_ref` FiLM conditioning -> 4-layer dilated depthwise-separable TCN + export-safe Multi-Head Self-Attention.
- **Outputs:**
  - `rider_db`: `(B, 500, 1)` in `[-6, +6] dB`
  - `vocal_eq_db`: `(B, 25, 12)` in `[-8, +8] dB` (`0.4 s` slow frames, 12 bands `80 Hz – 14 kHz`)
  - `bgm_mid_cut_db`: `(B, 500, 8)` in `[0, 4.5] dB` (Mid-only dynamic pocket carving, Side preserved)
  - `global_params`: `(B, 10)` normalized `[0, 1]` (track gains, compressor parameters, ER send, reverb send, RT60, damping ratio)

## Training Profiles & Architecture Generations

VoxGlue maintains clean branch-managed generations (see [CONTRIBUTING.md](CONTRIBUTING.md)) and independent upstream profiles:

| Generation / Profile | Pack ID | Architecture | Config | Drive Output | Intended Upstream Input |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **v1 General Baseline** | `mix-voxglue-v1` | `1.76M` single-head (`200d` + optional `V_ref` FiLM) | `configs/voxglue_v1.yaml` | `VoxGlue/runs/v1/` | Unprocessed / consumer-mic dry vocals (`MUSDB18`) |
| **v2 DFNet3 Baseline** | `mix-voxglue-dfnet3-v2` | `1.76M` single-head + gain-covariant scaling | `configs/voxglue_dfnet3_v2.yaml` | `VoxGlue/runs/dfnet3_v2/` | Post-`48 kHz DeepFilterNet3` vocals (`MUSDB18`) |
| **v3 Base MoE (DFNet3)** | `mix-voxglue-dfnet3-v3` | **`~9.0M` `134d` 2D-TF Trunk + `M=4` Deep Soft-EM MoE** | `configs/voxglue_v3_dfnet3.yaml` | `VoxGlue/runs/dfnet3_v3/` | Post-`48 kHz DeepFilterNet3` vocals (Path-1 lossless + Path-2 RoFormer open corpus) |
| **v3 Base MoE (General)** | `mix-voxglue-v3` | **`~9.0M` `134d` 2D-TF Trunk + `M=4` Deep Soft-EM MoE** | `configs/voxglue_v3_general.yaml` | `VoxGlue/runs/general_v3/` | General consumer-mic dry vocals (Path-1 + Path-2 open corpus) |

## Training on Google Colab (Recommended)

Open `notebooks/VoxGlue_v3_Colab_Pipeline.ipynb` (recommended `v3` parallel open-corpus factory + Soft-EM MoE), `notebooks/VoxGlue_DFNet3_Colab_Train.ipynb`, or `notebooks/VoxGlue_Colab_Train.ipynb` in Google Colab with a GPU runtime (T4 / L4 / A100):

1. Mounts Google Drive and unpacks the source tarball (`voxglue-src-v9.tar.gz`) into an isolated `/content/` directory.
2. For `v3`, `voxglue.run_v3_pipeline` runs 4 concurrent download/decode threads (`MUSDB18-HQ` lossless + `AlbumDB 2026` + `MTG-Jamendo` vocal subset + `FMA Medium`) feeding GPU `Mel-Band-RoFormer` (`11.44 dB SDR`) + GPU `DeepFilterNet3` into resumable `int16` active-window shards (`MyDrive/VoxGlue/corpus_v3/`).
3. Trains two-stage Soft-EM MoE (Stage 1 joint `true_stem + pseudo_stem` with dynamic pseudo `vocal_stft` masking + Stage 2 pure lossless `true_stem` polish) and syncs `best.pt`, `history.json`, `previews/*.wav`, and the exported Top-1 ONNX pack (`model.onnx`, `voxglue_config.json`, `model-manifest.json`) to Google Drive.

## Export & Validation

```bash
voxglue-export \
  --config configs/voxglue_v1.yaml \
  --checkpoint runs/v1/best.pt \
  --out-dir artifacts/ \
  --format onnx
```

On macOS 27 with `coreai-torch` installed, pass `--format aimodel` to emit an Apple 27 CoreAI FP16 bundle with `minOsVersion: "27.0"`.

## Local CPU Smoke Test

```bash
python -m pytest tests/test_voxglue_smoke.py
```

The smoke test runs exclusively on tiny synthetic tensors (`device="cpu"`, < 5 s) and never downloads datasets or trains locally.
