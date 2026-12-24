# SPDX-License-Identifier: Apache-2.0
"""Fast (< 5s) CPU-only smoke tests for VoxGlue features, model, DiffVoxConsole, and export."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from voxglue.config import VoxGlueConfig
from voxglue.datasets import CachedTrack, TrackEntry, VoxGlueMultitrackDataset, compute_active_starts
from voxglue.degradation import DryVocalDegrader, apply_covariant_gain_aug, apply_covariant_varispeed
from voxglue.dfnet3_enhancer import (
    DF3_FFT_SIZE,
    build_vorbis_window,
    extract_df3_features,
    simulate_pre_dfnet3_capture,
    vorbis_istft_synthesize,
    vorbis_stft_analyze,
)
from voxglue.dsp import DiffVoxConsole
from voxglue.export import export_pack
from voxglue.features import VoxGlueFeatureExtractor
from voxglue.losses import MultiResolutionSTFTLoss, VoxGlueLoss
from voxglue.model import VoxGlueNet, build_voxglue_model


def test_feature_extractor_shapes_and_ref_mask() -> None:
    cfg = VoxGlueConfig()
    extractor = VoxGlueFeatureExtractor(cfg.audio)
    bsz = 2
    n_samples = 48_000  # 1.0 s (50 frames) for fast CPU check
    vocal = torch.randn(bsz, n_samples) * 0.05
    bgm = torch.randn(bsz, 2, n_samples) * 0.05
    ref = torch.randn(bsz, n_samples) * 0.05
    has_ref = torch.tensor([1.0, 0.0])

    feat = extractor.extract(vocal, bgm, ref, has_ref)
    assert feat.shape == (bsz, 50, cfg.audio.total_feat_dim)
    assert torch.isfinite(feat).all()
    # Second item has has_ref=0 -> reference slice must be all zeros
    assert torch.all(feat[1, :, -cfg.audio.ref_feat_dim :] == 0.0)
    # First item has_ref flag must be 1.0
    assert torch.allclose(feat[0, :, -1], torch.ones(50))


def test_model_param_count_and_bounds() -> None:
    cfg = VoxGlueConfig()
    model = VoxGlueNet(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    assert 800_000 <= n_params <= 3_000_000, f"Unexpected param count: {n_params}"

    x = torch.randn(2, cfg.audio.window_frames, cfg.audio.total_feat_dim)
    rider_db, vocal_eq_db, bgm_mid_cut_db, global_params = model(x)

    assert rider_db.shape == (2, 500, 1)
    assert vocal_eq_db.shape == (2, 25, 12)
    assert bgm_mid_cut_db.shape == (2, 500, 8)
    assert global_params.shape == (2, 10)

    assert rider_db.abs().max() <= cfg.model.rider_max_db + 1e-5
    assert vocal_eq_db.abs().max() <= cfg.model.vocal_eq_max_db + 1e-5
    assert bgm_mid_cut_db.min() >= -1e-5
    assert bgm_mid_cut_db.max() <= cfg.model.bgm_mid_cut_max_db + 1e-5
    assert global_params.min() >= -1e-5 and global_params.max() <= 1.0 + 1e-5


def test_diff_console_forward_and_backward_cpu() -> None:
    cfg = VoxGlueConfig()
    # Use a compact 1.0 s window (50 frames) and short IR for fast CPU gradient test
    cfg.audio.window_frames = 50
    cfg.audio.vocal_eq_pool_factor = 10  # 5 EQ frames
    extractor = VoxGlueFeatureExtractor(cfg.audio)
    model = VoxGlueNet(cfg)
    console = DiffVoxConsole(cfg, reverb_ir_sec=0.35)
    criterion = VoxGlueLoss(cfg.training.loss_weights, sample_rate_hz=cfg.audio.sample_rate_hz)

    n_samples = cfg.audio.window_samples
    vocal_dry = torch.randn(2, n_samples) * 0.06
    bgm_stereo = torch.randn(2, 2, n_samples) * 0.06
    target_mix = (bgm_stereo + vocal_dry.unsqueeze(1) * 1.2).clamp(-0.9, 0.9)

    feat = extractor.extract(vocal_dry, bgm_stereo)
    rider_db, vocal_eq_db, bgm_mid_cut_db, global_params = model(feat)
    mix_pred, vocal_wet, bgm_carved = console(
        vocal_dry, bgm_stereo, rider_db, vocal_eq_db, bgm_mid_cut_db, global_params
    )

    assert mix_pred.shape == (2, 2, n_samples)
    assert vocal_wet.shape == (2, 2, n_samples)
    assert bgm_carved.shape == (2, 2, n_samples)
    assert torch.isfinite(mix_pred).all()

    loss, metrics = criterion(
        mix_pred, target_mix, vocal_wet, vocal_dry, rider_db, bgm_mid_cut_db, vocal_eq_db
    )
    assert torch.isfinite(loss), f"Non-finite loss: {metrics}"
    loss.backward()

    grads_nonzero = sum(
        1 for p in model.parameters() if p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    )
    assert grads_nonzero > 10, f"Too few non-zero finite gradients: {grads_nonzero}"


def test_onnx_export_and_manifest_schema() -> None:
    cfg = VoxGlueConfig()
    model = VoxGlueNet(cfg)
    with tempfile.TemporaryDirectory(prefix="voxglue-export-test-") as tmp:
        pack_dir = export_pack(model, cfg, out_dir=tmp, fmt="onnx")
        onnx_path = pack_dir / "model.onnx"
        manifest_path = pack_dir / "model-manifest.json"
        config_path = pack_dir / "voxglue_config.json"

        assert onnx_path.is_file() and onnx_path.stat().st_size > 100_000
        assert config_path.is_file()
        assert manifest_path.is_file()

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["schemaVersion"] == 1
        pack = manifest["packs"][0]
        assert pack["id"] == "mix-voxglue-v1"
        assert pack["format"] == "onnx"
        assert pack["nonCommercialOnly"] is True
        assert pack["weightsLicense"] == "CC BY-NC-SA 4.0"

        singee_manifest_cli = Path("/Users/zhaoziqian/singee/ops/manifest.py")
        if singee_manifest_cli.is_file():
            res = subprocess.run(
                [sys.executable, str(singee_manifest_cli), "verify-model-manifest", "--manifest", str(manifest_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"Singee manifest check failed: {res.stdout}\n{res.stderr}"


def test_fused_mid_side_stft_exact_equivalence() -> None:
    mr = MultiResolutionSTFTLoss()
    pred = torch.randn(2, 2, 24_000) * 0.1
    tgt = torch.randn(2, 2, 24_000) * 0.1
    mix_fused, ms_fused = mr.forward_stereo_and_mid_side(pred, tgt)

    mix_ref = mr(pred, tgt)
    p_mid = 0.5 * (pred[:, 0, :] + pred[:, 1, :])
    p_side = 0.5 * (pred[:, 0, :] - pred[:, 1, :])
    t_mid = 0.5 * (tgt[:, 0, :] + tgt[:, 1, :])
    t_side = 0.5 * (tgt[:, 0, :] - tgt[:, 1, :])
    ms_ref = 0.5 * (mr(p_mid, t_mid) + mr(p_side, t_side))

    assert abs(float(mix_fused - mix_ref)) < 1e-5, f"mix mismatch: {mix_fused} vs {mix_ref}"
    assert abs(float(ms_fused - ms_ref)) < 1e-5, f"ms mismatch: {ms_fused} vs {ms_ref}"


def test_ram_cache_dataset_slicing() -> None:
    sr = 48_000
    chunk = sr * 2  # 2s chunk for fast CPU check
    total = sr * 12  # 12s synthetic track
    v_mono = torch.randn(total) * 0.1
    v_st = torch.stack([v_mono, v_mono], dim=0)
    b_st = torch.randn(2, total) * 0.1
    m_st = v_st + b_st
    starts = compute_active_starts(v_mono, sr, chunk, min_vocal_rms=1e-3)
    assert len(starts) >= 8

    entry = TrackEntry(
        track_id="train/synth_01",
        split="train",
        vocal_path=Path("/nonexistent/vocals.wav"),
        bgm_path=Path("/nonexistent/accompaniment.wav"),
        mix_path=Path("/nonexistent/mixture.wav"),
        num_frames=total,
        sample_rate_hz=sr,
    )
    cache = {
        entry.track_id: CachedTrack(
            vocal_mono=v_mono.to(torch.float16),
            vocal_stereo=v_st.to(torch.float16),
            bgm_stereo=b_st.to(torch.float16),
            mix_stereo=m_st.to(torch.float16),
            active_starts=starts,
        )
    }
    ds = VoxGlueMultitrackDataset(
        [entry],
        target_sr=sr,
        chunk_samples=chunk,
        chunks_per_track=4,
        ref_dropout_prob=0.0,
        min_ref_separation_sec=4.0,
        deterministic=True,
        ram_cache=cache,
    )
    sample = ds[0]
    assert sample["vocal_mono"].shape == (chunk,)
    assert sample["bgm_stereo"].shape == (2, chunk)
    assert sample["mix_stereo"].shape == (2, chunk)
    assert sample["ref_vocal_mono"].shape == (chunk,)
    assert float(sample["has_ref"].item()) == 1.0


def test_dfnet3_vorbis_roundtrip_and_profile_config() -> None:
    # 1. Exact Vorbis 960/480 STFT -> iSTFT round-trip (< 1e-5 error)
    window = build_vorbis_window(DF3_FFT_SIZE)
    sig = torch.randn(48_000) * 0.25
    spec = vorbis_stft_analyze(sig, window)
    recon = vorbis_istft_synthesize(spec, window, sig.shape[0])
    max_err = float((sig - recon).abs().max().item())
    assert max_err < 1e-5, f"Vorbis STFT round-trip error too large: {max_err}"

    # Feature extractor shape check
    feat_erb, feat_spec = extract_df3_features(spec)
    assert feat_erb.shape == (1, 1, spec.shape[0] + 2, 32)
    assert feat_spec.shape == (1, 2, spec.shape[0] + 6, 96)
    assert torch.isfinite(feat_erb).all() and torch.isfinite(feat_spec).all()

    # Pre-DFNet3 capture simulation finite & bounded
    bgm = torch.randn(48_000) * 0.15
    cap = simulate_pre_dfnet3_capture(sig, bgm, 48_000, seed=1234)
    assert cap.shape == sig.shape and torch.isfinite(cap).all() and float(cap.abs().max()) <= 0.99

    # Atomic WAV write to .tmp suffix requires explicit format="WAV" (run when soundfile is installed)
    try:
        import numpy as np
        import soundfile as sf
    except ImportError:
        sf = None
    if sf is not None:
        with tempfile.TemporaryDirectory(prefix="voxglue-wav-tmp-") as tmp_wav_dir:
            tmp_wav = Path(tmp_wav_dir) / ".vocals_dfnet3.wav.tmp"
            out_wav = Path(tmp_wav_dir) / "vocals_dfnet3.wav"
            arr = cap.numpy()
            sf.write(str(tmp_wav), np.stack([arr, arr], axis=1), 48_000, subtype="FLOAT", format="WAV")
            tmp_wav.replace(out_wav)
            info = sf.info(str(out_wav))
            assert info.samplerate == 48_000 and info.channels == 2 and info.frames == 48_000

    # 2. DryVocalDegrader dfnet3 profile (no room reverb tail) & deterministic seeded repeatability
    deg = DryVocalDegrader(sample_rate_hz=48_000, profile="dfnet3")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261224)
        out1 = deg(sig.unsqueeze(0))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261224)
        out2 = deg(sig.unsqueeze(0))
    assert torch.allclose(out1, out2, atol=1e-6)

    # 3. DFNet3 profile YAML & ONNX manifest validation
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "voxglue_dfnet3_v1.yaml"
    cfg = VoxGlueConfig.from_yaml(cfg_path)
    assert cfg.pack_id == "mix-voxglue-dfnet3-v1"
    assert cfg.training.vocal_profile == "dfnet3"
    assert cfg.training.bgm_gain_aug_db == 3.0

    model = VoxGlueNet(cfg)
    with tempfile.TemporaryDirectory(prefix="voxglue-df3-export-") as tmp:
        pack_dir = export_pack(model, cfg, out_dir=tmp, fmt="onnx")
        runtime_cfg = json.loads((pack_dir / "voxglue_config.json").read_text(encoding="utf-8"))
        assert runtime_cfg["packId"] == "mix-voxglue-dfnet3-v1"
        assert runtime_cfg["vocalProfile"] == "dfnet3"
        manifest_path = pack_dir / "model-manifest.json"
        singee_manifest_cli = Path("/Users/zhaoziqian/singee/ops/manifest.py")
        if singee_manifest_cli.is_file():
            res = subprocess.run(
                [sys.executable, str(singee_manifest_cli), "verify-model-manifest", "--manifest", str(manifest_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"Singee manifest check failed: {res.stdout}\n{res.stderr}"


def test_covariant_gain_aug_and_dfnet3_v2_config() -> None:
    torch.manual_seed(7)
    bgm = torch.randn(4, 2, 1024) * 0.25
    voc_t = torch.randn(4, 2, 1024) * 0.20
    mix_t = bgm + voc_t
    # Normalize each item <= 0.72 peak, then push item 0 near ceiling (0.96) to exercise clamp
    for i in range(4):
        p = float(mix_t[i].abs().max().item())
        target_p = 0.96 if i == 0 else 0.70
        s = target_p / max(p, 1e-4)
        bgm[i] *= s
        voc_t[i] *= s
        mix_t[i] *= s

    bgm_a, voc_a, mix_a = apply_covariant_gain_aug(bgm, voc_t, mix_t, span_db=2.5)
    assert mix_a.abs().max() <= 0.98 + 1e-5, f"mix peak exceeded 0.98: {mix_a.abs().max()}"
    assert torch.allclose(mix_a, bgm_a + voc_a, atol=1e-5)
    # Ratios preserved exactly per batch item
    for i in range(4):
        scale_b = float((bgm_a[i].abs().mean() / bgm[i].abs().mean()).item())
        scale_v = float((voc_a[i].abs().mean() / voc_t[i].abs().mean()).item())
        scale_m = float((mix_a[i].abs().mean() / mix_t[i].abs().mean()).item())
        assert abs(scale_b - scale_v) < 1e-5 and abs(scale_b - scale_m) < 1e-5

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "voxglue_dfnet3_v2.yaml"
    cfg = VoxGlueConfig.from_yaml(cfg_path)
    assert cfg.pack_id == "mix-voxglue-dfnet3-v2"
    assert cfg.version == "0.2.0"
    assert cfg.training.vocal_profile == "dfnet3"
    assert cfg.training.bgm_gain_aug_db == 2.5
    assert cfg.training.epochs == 25
    assert cfg.training.loss_weights.vocal_stft == 0.30
    assert cfg.training.loss_weights.loudness == 0.50
    assert cfg.training.loss_weights.smoothness == 0.15

    model = VoxGlueNet(cfg)
    with tempfile.TemporaryDirectory(prefix="voxglue-df3-v2-export-") as tmp:
        pack_dir = export_pack(model, cfg, out_dir=tmp, fmt="onnx")
        manifest_path = pack_dir / "model-manifest.json"
        singee_manifest_cli = Path("/Users/zhaoziqian/singee/ops/manifest.py")
        if singee_manifest_cli.is_file():
            res = subprocess.run(
                [sys.executable, str(singee_manifest_cli), "verify-model-manifest", "--manifest", str(manifest_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"Singee manifest check failed: {res.stdout}\n{res.stderr}"


def test_v3_moe_8m_params_soft_em_and_onnx_export() -> None:
    cfg = VoxGlueConfig(
        pack_id="mix-voxglue-dfnet3-v3",
        version="0.3.0",
    )
    cfg.audio.use_ref_stream = False
    cfg.model.arch = "v3_moe"
    cfg.model.d_model = 256
    cfg.model.n_heads = 8
    cfg.model.n_blocks = 5
    cfg.model.ffn_mult = 4
    cfg.model.num_experts = 4
    cfg.model.conv2d_channels = 32
    cfg.training.vocal_profile = "dfnet3"

    assert cfg.audio.total_feat_dim == 134
    model = build_voxglue_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    assert 8_000_000 <= n_params <= 9_200_000, f"Expected ~8.5M params, got {n_params:,}"

    # Verify covariant windowed-sinc varispeed linearity (mix == bgm + vocal)
    gen = torch.Generator().manual_seed(42)
    n_long = 57_600  # 1.2s for fast CPU test
    n_out = 48_000   # 1.0s
    v_m = torch.randn(n_long) * 0.1
    v_s = torch.stack([v_m, v_m * 0.9], dim=0)
    b_s = torch.randn(2, n_long) * 0.1
    m_s = v_s + b_s
    v_mr, v_sr, b_sr, m_sr = apply_covariant_varispeed(
        v_m, v_s, b_s, m_s, max_semitones=1.5, target_samples=n_out, rng=gen
    )
    assert v_mr.shape == (n_out,) and m_sr.shape == (2, n_out)
    assert torch.allclose(m_sr, v_sr + b_sr, atol=1e-5)

    # Compact 1.0s forward + SoftEMMoELoss backward with mixed true_stem / pseudo_stem mask
    cfg_small = VoxGlueConfig.from_dict(cfg.to_dict())
    cfg_small.audio.window_frames = 50
    cfg_small.audio.vocal_eq_pool_factor = 10
    extractor = VoxGlueFeatureExtractor(cfg_small.audio)
    model_small = build_voxglue_model(cfg_small)
    console = DiffVoxConsole(cfg_small, reverb_ir_sec=0.35)
    criterion = VoxGlueLoss(cfg_small.training.loss_weights, sample_rate_hz=cfg_small.audio.sample_rate_hz)

    n_samples = cfg_small.audio.window_samples
    vocal_dry = torch.randn(2, n_samples) * 0.06
    bgm_stereo = torch.randn(2, 2, n_samples) * 0.06
    mix_target = (bgm_stereo + vocal_dry.unsqueeze(1) * 1.1).clamp(-0.9, 0.9)
    feat = extractor.extract(vocal_dry, bgm_stereo)
    assert feat.shape == (2, 50, 134)

    pi, r_all, e_all, c_all, g_all = model_small.forward_all_experts(feat)
    assert pi.shape == (2, 4) and r_all.shape == (2, 4, 50, 1) and e_all.shape == (2, 4, 5, 12)
    loss, metrics = criterion.forward_moe(
        console,
        vocal_dry,
        bgm_stereo,
        mix_target,
        vocal_dry,
        pi,
        r_all,
        e_all,
        c_all,
        g_all,
        is_true_stem=torch.tensor([1.0, 0.0]),
        tau=0.35,
        balance_weight=0.03,
        min_resp=0.03,
        use_checkpoint=True,
    )
    assert torch.isfinite(loss), f"Non-finite MoE loss: {metrics}"
    assert len(metrics["expert_resp"]) == 4
    loss.backward()
    router_grad = sum(
        1 for p in model_small.router.parameters() if p.grad is not None and p.grad.abs().sum() > 0
    )
    assert router_grad > 0, "Router received zero gradients"
    for idx, exp in enumerate(model_small.experts):
        eg = sum(1 for p in exp.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
        assert eg > 5, f"Expert {idx} received too few gradients: {eg}"

    # Full 500-frame Top-1 branchless ONNX opset-17 export + Singee manifest check
    with tempfile.TemporaryDirectory(prefix="voxglue-v3-onnx-") as tmp:
        pack_dir = export_pack(model, cfg, out_dir=tmp, fmt="onnx")
        runtime_cfg = json.loads((pack_dir / "voxglue_config.json").read_text(encoding="utf-8"))
        assert runtime_cfg["arch"] == "v3_moe"
        assert runtime_cfg["useRefStream"] is False
        assert runtime_cfg["numExperts"] == 4
        assert runtime_cfg["inputShape"] == [1, 500, 134]
        manifest_path = pack_dir / "model-manifest.json"
        singee_manifest_cli = Path("/Users/zhaoziqian/singee/ops/manifest.py")
        if singee_manifest_cli.is_file():
            res = subprocess.run(
                [sys.executable, str(singee_manifest_cli), "verify-model-manifest", "--manifest", str(manifest_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"Singee manifest check failed: {res.stdout}\n{res.stderr}"


if __name__ == "__main__":
    test_feature_extractor_shapes_and_ref_mask()
    print("[PASS] test_feature_extractor_shapes_and_ref_mask")
    test_model_param_count_and_bounds()
    print("[PASS] test_model_param_count_and_bounds")
    test_diff_console_forward_and_backward_cpu()
    print("[PASS] test_diff_console_forward_and_backward_cpu")
    test_fused_mid_side_stft_exact_equivalence()
    print("[PASS] test_fused_mid_side_stft_exact_equivalence")
    test_ram_cache_dataset_slicing()
    print("[PASS] test_ram_cache_dataset_slicing")
    test_dfnet3_vorbis_roundtrip_and_profile_config()
    print("[PASS] test_dfnet3_vorbis_roundtrip_and_profile_config")
    test_covariant_gain_aug_and_dfnet3_v2_config()
    print("[PASS] test_covariant_gain_aug_and_dfnet3_v2_config")
    test_v3_moe_8m_params_soft_em_and_onnx_export()
    print("[PASS] test_v3_moe_8m_params_soft_em_and_onnx_export")
    test_onnx_export_and_manifest_schema()
    print("[PASS] test_onnx_export_and_manifest_schema")
    print("ALL VOXGLUE SMOKE TESTS PASSED")
