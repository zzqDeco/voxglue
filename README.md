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

## Training on Google Colab (Recommended)

Open `notebooks/VoxGlue_Colab_Train.ipynb` in Google Colab with a GPU runtime (T4 / L4 / A100). The notebook:

1. Mounts Google Drive and installs `/content/drive/MyDrive/VoxGlue/voxglue-src.tar.gz`.
2. Uses any `MoisesDB` / `MedleyDB` / `MUSDB18-HQ` folder already in Drive, or automatically downloads open-access `MUSDB18` (`4.68 GB` from Zenodo `1117372`) onto Colab's local NVMe disk and decodes `48 kHz` stems via `ffmpeg`.
3. Trains with CUDA AMP and syncs `best.pt`, `latest.pt`, `history.json`, `previews/*.wav`, and the exported `mix-voxglue-v1/` ONNX pack (`model.onnx`, `voxglue_config.json`, `model-manifest.json`) to Google Drive after every improved epoch.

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
