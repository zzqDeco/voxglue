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

## Training Profiles (Two Separate Workflows)

VoxGlue maintains **two independent model profiles** targeting different upstream vocal pipelines:

| Profile | Pack ID | Config | Colab Notebook | Drive Output | Intended Upstream Input |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **General-Purpose** | `mix-voxglue-v1` | `configs/voxglue_v1.yaml` | `notebooks/VoxGlue_Colab_Train.ipynb` | `VoxGlue/runs/v1/` | Unprocessed / consumer-mic dry vocals (includes room reflection & mic-coloration augmentation) |
| **DeepFilterNet3-Aligned** | `mix-voxglue-dfnet3-v2` | `configs/voxglue_dfnet3_v2.yaml` | `notebooks/VoxGlue_DFNet3_Colab_Train.ipynb` | `VoxGlue/runs/dfnet3_v2/` | Vocals pre-cleaned by `48 kHz DeepFilterNet3` (exact `libDF` Vorbis STFT + DFNet3 preprocessing, zero synthetic 350 ms room tail, gain-covariant `±2.5 dB` joint scaling, deterministic seeded validation, smoother `0.15` automation penalty) |

## Training on Google Colab (Recommended)

Open `notebooks/VoxGlue_Colab_Train.ipynb` (general baseline) or `notebooks/VoxGlue_DFNet3_Colab_Train.ipynb` (DeepFilterNet3-aligned) in Google Colab with a GPU runtime (T4 / L4 / A100). Each notebook:

1. Mounts Google Drive and unpacks the source tarball (`voxglue-src-v7.tar.gz`) into its own isolated `/content/` directory.
2. Reuses or downloads open-access `MUSDB18` (`4.68 GB` from Zenodo `1117372`) onto Colab's local NVMe disk and decodes `48 kHz` stems via `ffmpeg`. For the `dfnet3` profile, `voxglue.run_dfnet3_job` additionally downloads & SHA-256-verifies `DeepFilterNet3.zip` (`MIT OR Apache-2.0`) and synthesizes `vocals_dfnet3.wav` on CPU without interfering with an active `v1` GPU job.
3. Trains with CUDA AMP and syncs `best.pt`, `latest.pt`, `history.json`, `previews/*.wav`, and the exported ONNX pack (`model.onnx`, `voxglue_config.json`, `model-manifest.json`) to its dedicated Google Drive run folder.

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
