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
    extract_df3_features_batch,
    simulate_pre_dfnet3_capture,
    simulate_pre_dfnet3_capture_batch,
    vorbis_istft_synthesize,
    vorbis_istft_synthesize_batch,
    vorbis_stft_analyze,
    vorbis_stft_analyze_batch,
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

    # Batched vectorized STFT / parallel EMA feature extractor / iSTFT exact equivalence (< 1e-5)
    sig_b = torch.stack([sig, torch.randn(48_000) * 0.18], dim=0)
    spec_b = vorbis_stft_analyze_batch(sig_b, window)
    assert float((spec_b[0] - spec).abs().max().item()) < 1e-6
    fe_b, fs_b = extract_df3_features_batch(spec_b)
    assert float((fe_b[0:1] - feat_erb).abs().max().item()) < 1e-5
    assert float((fs_b[0:1] - feat_spec).abs().max().item()) < 1e-5
    recon_b = vorbis_istft_synthesize_batch(spec_b, window, sig_b.shape[-1])
    assert float((sig_b - recon_b).abs().max().item()) < 1e-5

    # Pre-DFNet3 capture simulation (single & batched) finite & bounded
    bgm = torch.randn(48_000) * 0.15
    cap = simulate_pre_dfnet3_capture(sig, bgm, 48_000, seed=1234)
    assert cap.shape == sig.shape and torch.isfinite(cap).all() and float(cap.abs().max()) <= 0.99
    bgm_b = torch.stack([bgm, torch.randn(48_000) * 0.12], dim=0)
    cap_b = simulate_pre_dfnet3_capture_batch(sig_b, bgm_b, 48_000, seeds=[1234, 5678])
    assert cap_b.shape == sig_b.shape and torch.isfinite(cap_b).all() and float(cap_b.abs().max()) <= 0.99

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


def test_v3_shard_dataset_and_yaml_configs() -> None:
    from voxglue.corpus_v3 import VoxGlueV3ShardDataset, _float_to_i16
    from voxglue.roformer_separator import compute_vocal_quality_ratio

    # Verify vocal quality gate accepts genuine singing and rejects silent/instrumental tracks
    sr = 48_000
    n_test = sr * 16
    t_grid = torch.arange(n_test, dtype=torch.float32) / float(sr)
    sing = (0.12 * torch.sin(2.0 * 3.14159 * 440.0 * t_grid)).unsqueeze(0).expand(2, -1)
    bgm = torch.randn(2, n_test) * 0.08
    assert compute_vocal_quality_ratio(sing, sing + bgm, sr=sr) > 0.9
    assert compute_vocal_quality_ratio(torch.zeros_like(sing), bgm, sr=sr) == 0.0

    # Verify int16 shard serialization + true/pseudo filtering + varispeed slicing
    n_win = 57_600  # 1.2s compact window
    n_out = 48_000  # 1.0s slice
    v_clean = torch.randn(2, n_win) * 0.1
    v_df3 = torch.randn(n_win) * 0.1
    b_st = torch.randn(2, n_win) * 0.1
    m_st = v_clean + b_st
    windows = [
        {
            "track_uid": "musdb18hq/train/s1",
            "is_true_stem": 1,
            "mix_i16": _float_to_i16(m_st),
            "bgm_i16": _float_to_i16(b_st),
            "voc_clean_i16": _float_to_i16(v_clean),
            "voc_df3_i16": _float_to_i16(v_df3),
        },
        {
            "track_uid": "jamendo/999999",
            "is_true_stem": 0,
            "mix_i16": _float_to_i16(m_st),
            "bgm_i16": _float_to_i16(b_st),
            "voc_clean_i16": _float_to_i16(v_clean[:1]),
            "voc_df3_i16": _float_to_i16(v_df3),
        },
    ]
    with tempfile.TemporaryDirectory(prefix="voxglue-shard-test-") as tmp:
        sp = Path(tmp) / "shard_0000.pt"
        torch.save({"windows": windows, "shard_idx": 0}, sp)
        ds_all = VoxGlueV3ShardDataset(
            [sp], vocal_profile="dfnet3", target_samples=n_out, varispeed_semitones=1.5
        )
        assert len(ds_all) == 2
        s0 = ds_all[0]
        assert s0["vocal_mono"].shape == (n_out,) and s0["mix_stereo"].shape == (2, n_out)
        assert float(s0["is_true_stem"].item()) == 1.0
        assert float(ds_all[1]["is_true_stem"].item()) == 0.0

        ds_true = VoxGlueV3ShardDataset(
            [sp], vocal_profile="general", target_samples=n_out, true_stem_only=True, deterministic=True
        )
        assert len(ds_true) == 1 and float(ds_true[0]["is_true_stem"].item()) == 1.0

    # Verify both v3 YAML configs parse cleanly and instantiate ~8.5M-9.1M MoE models
    root = Path(__file__).resolve().parents[1]
    for fname, expected_id, expected_prof in (
        ("voxglue_v3_dfnet3.yaml", "mix-voxglue-dfnet3-v3", "dfnet3"),
        ("voxglue_v3_general.yaml", "mix-voxglue-v3", "general"),
    ):
        cfg = VoxGlueConfig.from_yaml(root / "configs" / fname)
        assert cfg.pack_id == expected_id
        assert cfg.model.arch == "v3_moe"
        assert cfg.audio.use_ref_stream is False
        assert cfg.audio.total_feat_dim == 134
        assert cfg.training.vocal_profile == expected_prof
        assert cfg.training.varispeed_semitones == 1.5
        assert cfg.training.stage2_true_stem_epochs == 6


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


def test_v3_shard_dataset_and_yaml_configs() -> None:
    from voxglue.corpus_v3 import VoxGlueV3ShardDataset, _float_to_i16
    from voxglue.roformer_separator import compute_vocal_quality_ratio

    # Verify vocal quality gate accepts genuine singing and rejects silent/instrumental tracks
    sr = 48_000
    n_test = sr * 16
    t_grid = torch.arange(n_test, dtype=torch.float32) / float(sr)
    sing = (0.12 * torch.sin(2.0 * 3.14159 * 440.0 * t_grid)).unsqueeze(0).expand(2, -1)
    bgm = torch.randn(2, n_test) * 0.08
    assert compute_vocal_quality_ratio(sing, sing + bgm, sr=sr) > 0.9
    assert compute_vocal_quality_ratio(torch.zeros_like(sing), bgm, sr=sr) == 0.0

    # Verify int16 shard serialization + true/pseudo filtering + varispeed slicing
    n_win = 57_600  # 1.2s compact window
    n_out = 48_000  # 1.0s slice
    v_clean = torch.randn(2, n_win) * 0.1
    v_df3 = torch.randn(n_win) * 0.1
    b_st = torch.randn(2, n_win) * 0.1
    m_st = v_clean + b_st
    windows = [
        {
            "track_uid": "musdb18hq/train/s1",
            "is_true_stem": 1,
            "mix_i16": _float_to_i16(m_st),
            "bgm_i16": _float_to_i16(b_st),
            "voc_clean_i16": _float_to_i16(v_clean),
            "voc_df3_i16": _float_to_i16(v_df3),
        },
        {
            "track_uid": "jamendo/999999",
            "is_true_stem": 0,
            "mix_i16": _float_to_i16(m_st),
            "bgm_i16": _float_to_i16(b_st),
            "voc_clean_i16": _float_to_i16(v_clean[:1]),
            "voc_df3_i16": _float_to_i16(v_df3),
        },
    ]
    with tempfile.TemporaryDirectory(prefix="voxglue-shard-test-") as tmp:
        sp = Path(tmp) / "shard_0000.pt"
        torch.save({"windows": windows, "shard_idx": 0}, sp)
        ds_all = VoxGlueV3ShardDataset(
            [sp], vocal_profile="dfnet3", target_samples=n_out, varispeed_semitones=1.5
        )
        assert len(ds_all) == 2
        s0 = ds_all[0]
        assert s0["vocal_mono"].shape == (n_out,) and s0["mix_stereo"].shape == (2, n_out)
        assert float(s0["is_true_stem"].item()) == 1.0
        assert float(ds_all[1]["is_true_stem"].item()) == 0.0

        ds_true = VoxGlueV3ShardDataset(
            [sp], vocal_profile="general", target_samples=n_out, true_stem_only=True, deterministic=True
        )
        assert len(ds_true) == 1 and float(ds_true[0]["is_true_stem"].item()) == 1.0

    # Verify both v3 YAML configs parse cleanly and instantiate ~8.5M-9.1M MoE models
    root = Path(__file__).resolve().parents[1]
    for fname, expected_id, expected_prof in (
        ("voxglue_v3_dfnet3.yaml", "mix-voxglue-dfnet3-v3", "dfnet3"),
        ("voxglue_v3_general.yaml", "mix-voxglue-v3", "general"),
    ):
        cfg = VoxGlueConfig.from_yaml(root / "configs" / fname)
        assert cfg.pack_id == expected_id
        assert cfg.model.arch == "v3_moe"
        assert cfg.audio.use_ref_stream is False
        assert cfg.audio.total_feat_dim == 134
        assert cfg.training.vocal_profile == expected_prof
        assert cfg.training.varispeed_semitones == 1.5
        assert cfg.training.stage2_true_stem_epochs == 6


def test_roformer_two_window_prescreen_reuse_and_early_reject() -> None:
    from voxglue.roformer_separator import ROFORMER_SR, TARGET_SR, RoFormerVocalSeparator

    class _DummyModel(torch.nn.Module):
        def __init__(self, gain: float) -> None:
            super().__init__()
            self.gain = gain
            self.batch_sizes: list[int] = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.batch_sizes.append(int(x.shape[0]))
            return x * self.gain

    class _IdentityResampler(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    def _make_sep(gain: float) -> tuple[RoFormerVocalSeparator, _DummyModel]:
        sep = RoFormerVocalSeparator.__new__(RoFormerVocalSeparator)
        sep.chunk_size = ROFORMER_SR * 8  # 8s chunk so 2 probe windows cover 16s (>=15s gate)
        sep.hop_size = sep.chunk_size // 2
        sep.device = torch.device("cpu")
        sep.window_batch_size = 4
        sep.amp_dtype = torch.float32
        sep.ola_win = torch.hann_window(sep.chunk_size, dtype=torch.float32)
        sep._resampler_44k_to_48k = _IdentityResampler()
        dummy = _DummyModel(gain=gain)
        sep.model = dummy
        return sep, dummy

    # ~36s track => padded length yields >= 10 windows
    n_samples = ROFORMER_SR * 36
    t = torch.arange(n_samples, dtype=torch.float32) / float(ROFORMER_SR)
    mix_44k = (0.15 * torch.sin(2.0 * 3.14159265 * 440.0 * t)).unsqueeze(0).expand(2, -1).contiguous()

    # 1. Instrumental / silent vocal track: early-rejects after exactly 1 call of 2 windows
    sep_inst, dummy_inst = _make_sep(gain=0.0)
    voc_e, bgm_e, mix_e, ratio_e = sep_inst.separate_44k_to_48k(mix_44k, fast_vocal_prescreen=True)
    assert ratio_e == -1.0
    assert voc_e.shape == (2, 0) and bgm_e.shape == (2, 0) and mix_e.shape == (2, 0)
    assert dummy_inst.batch_sizes == [2], f"Expected single 2-window probe, got {dummy_inst.batch_sizes}"

    # 2. Active vocal track: reuses probe windows (zero extra windows) & matches baseline bit-closely
    sep_base, dummy_base = _make_sep(gain=0.5)
    voc_b, bgm_b, mix_b, ratio_b = sep_base.separate_44k_to_48k(mix_44k, fast_vocal_prescreen=False)

    sep_fast, dummy_fast = _make_sep(gain=0.5)
    voc_f, bgm_f, mix_f, ratio_f = sep_fast.separate_44k_to_48k(mix_44k, fast_vocal_prescreen=True)

    assert dummy_fast.batch_sizes[0] == 2
    assert sum(dummy_fast.batch_sizes) == sum(dummy_base.batch_sizes), (
        f"Expected zero extra windows: fast={dummy_fast.batch_sizes} vs base={dummy_base.batch_sizes}"
    )
    assert ratio_f > 0.9 and abs(ratio_f - ratio_b) < 1e-6
    assert torch.allclose(voc_f, voc_b, atol=1e-5)
    assert torch.allclose(bgm_f, bgm_b, atol=1e-5)
    assert torch.allclose(mix_f, mix_b, atol=1e-5)


def test_roformer_segmented_windows_bit_exact_ola_equivalence() -> None:
    import math
    import torch.nn.functional as F
    from voxglue.roformer_separator import ROFORMER_SR, TARGET_SR, RoFormerVocalSeparator

    try:
        import torchaudio

        def _make_resampler() -> torch.nn.Module:
            return torchaudio.transforms.Resample(orig_freq=ROFORMER_SR, new_freq=TARGET_SR)
    except ImportError:
        class _WindowedSincResampler(torch.nn.Module):
            """Pure-PyTorch shift-invariant windowed-sinc 44.1k->48k resampler matching Resample zero-padding."""

            def __init__(self, orig_freq: int = ROFORMER_SR, new_freq: int = TARGET_SR, half_width: int = 6) -> None:
                super().__init__()
                self.orig_freq = orig_freq
                self.new_freq = new_freq
                self.half_width = half_width

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                n_in = x.shape[-1]
                n_out = math.ceil(n_in * self.new_freq / self.orig_freq)
                pos = torch.arange(n_out, dtype=torch.float64, device=x.device) * (
                    float(self.orig_freq) / float(self.new_freq)
                )
                center = torch.floor(pos).to(torch.long)
                x_pad = F.pad(x, (self.half_width, self.half_width + 1))
                out = torch.zeros((*x.shape[:-1], n_out), dtype=x.dtype, device=x.device)
                hw = float(self.half_width)
                for k in range(-self.half_width, self.half_width + 1):
                    dt = (pos - (center.to(torch.float64) + float(k))).to(torch.float32)
                    w = torch.sinc(dt) * (0.5 + 0.5 * torch.cos(math.pi * dt.clamp(-hw, hw) / hw))
                    w = torch.where(dt.abs() < hw, w, torch.zeros_like(w))
                    idx = (center + k + self.half_width).clamp(0, x_pad.shape[-1] - 1)
                    out = out + x_pad.index_select(-1, idx) * w
                return out

        def _make_resampler() -> torch.nn.Module:
            return _WindowedSincResampler()

    class _CenterVocalBandModel(torch.nn.Module):
        """Chunk-level spectral mid-band vocal extractor (mirrors MelBandRoformer's fixed-chunk STFT context)."""

        def __init__(self) -> None:
            super().__init__()
            self.batch_sizes: list[int] = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.batch_sizes.append(int(x.shape[0]))
            mid = 0.5 * (x[:, 0] + x[:, 1])  # (B, chunk)
            # Chunk-level rFFT bandpass (250 Hz - 4000 Hz) so Hann OLA overlap genuinely matters
            spec = torch.fft.rfft(mid, dim=-1)
            freqs = torch.fft.rfftfreq(mid.shape[-1], d=1.0 / float(ROFORMER_SR), device=x.device)
            mask = ((freqs >= 250.0) & (freqs <= 4000.0)).to(spec.dtype)
            voc = torch.fft.irfft(spec * mask.unsqueeze(0), n=mid.shape[-1], dim=-1)
            return torch.stack([voc, voc], dim=1)

    def _make_sep() -> tuple[RoFormerVocalSeparator, _CenterVocalBandModel]:
        sep = RoFormerVocalSeparator.__new__(RoFormerVocalSeparator)
        sep.chunk_size = ROFORMER_SR * 8
        sep.hop_size = sep.chunk_size // 2
        sep.device = torch.device("cpu")
        sep.window_batch_size = 32
        sep.amp_dtype = torch.float32
        sep.ola_win = torch.hann_window(sep.chunk_size, dtype=torch.float32)
        sep._resampler_44k_to_48k = _make_resampler()
        model = _CenterVocalBandModel()
        sep.model = model
        return sep, model

    # 180s stereo song (~46 grid windows): singing in [0..36s], [60..96s], [120..180s],
    # loud pure-accompaniment instrumental solos in [36..60s] and [96..120s]
    n_sec = 180
    n_samples = ROFORMER_SR * n_sec
    t = torch.arange(n_samples, dtype=torch.float32) / float(ROFORMER_SR)
    voc_env = torch.ones_like(t)
    voc_env[36 * ROFORMER_SR : 60 * ROFORMER_SR] = 0.0
    voc_env[96 * ROFORMER_SR : 120 * ROFORMER_SR] = 0.0
    voc_mono = voc_env * 0.14 * torch.sin(2.0 * 3.14159265 * 440.0 * t)
    bgm_env = torch.where(voc_env > 0.5, torch.full_like(t, 0.22), torch.full_like(t, 0.35))
    bgm_side = bgm_env * (
        0.65 * torch.sin(2.0 * 3.14159265 * 110.0 * t)
        + 0.35 * torch.sin(2.0 * 3.14159265 * 880.0 * t)
    )
    mix_inst = torch.stack([bgm_side, -bgm_side], dim=0).contiguous()
    mix_song = torch.stack([voc_mono + bgm_side, voc_mono - bgm_side], dim=0).contiguous()

    # 1. Pure-instrumental 180s song early-rejects in a single 2-window prescreen batch
    sep_inst, m_inst = _make_sep()
    vi, bi, mi, ri = sep_inst.separate_windows_44k_to_48k(
        mix_inst, win_samples_48k=12 * TARGET_SR, max_windows=6, max_candidates=8, fast_vocal_prescreen=True
    )
    assert ri == -1.0
    assert vi.shape == (0, 2, 12 * TARGET_SR) and bi.shape == (0, 2, 12 * TARGET_SR) and mi.shape == (0, 2, 12 * TARGET_SR)
    assert m_inst.batch_sizes == [2], f"Expected single 2-window prescreen batch, got {m_inst.batch_sizes}"

    # 2. Mixed singing + instrumental-solo 180s song: bit-exact OLA & resampling vs full-song separation
    sep_full, m_full = _make_sep()
    voc_full, bgm_full, mix_full, _ratio_full = sep_full.separate_44k_to_48k(mix_song, fast_vocal_prescreen=False)

    sep_seg, m_seg = _make_sep()
    v_b, b_b, m_b, ratio_seg = sep_seg.separate_windows_44k_to_48k(
        mix_song, win_samples_48k=12 * TARGET_SR, max_windows=6, max_candidates=8, fast_vocal_prescreen=True
    )
    assert ratio_seg >= 0.5, f"Unexpected low active_ratio={ratio_seg}"
    assert 4 <= int(v_b.shape[0]) <= 6, f"Expected 4..6 kept windows, got {v_b.shape[0]}"
    assert m_seg.batch_sizes[0] == 2 and len(m_seg.batch_sizes) == 2, (
        f"Expected [2, <=30] prescreen + 1 single GPU batch, got {m_seg.batch_sizes}"
    )
    assert sum(m_seg.batch_sizes) <= 32 < sum(m_full.batch_sizes), (
        f"Segmented window count {sum(m_seg.batch_sizes)} did not save compute vs full {sum(m_full.batch_sizes)}"
    )
    assert len(sep_seg._last_selected_starts_48k) == int(v_b.shape[0])

    win_48k = 12 * TARGET_SR
    min_rms = 10.0 ** (-38.0 / 20.0)
    for wi, st_48k in enumerate(sep_seg._last_selected_starts_48k):
        v_rms = float((0.5 * (v_b[wi, 0] + v_b[wi, 1])).square().mean().sqrt().item())
        assert v_rms >= min_rms, f"Window {wi} at {st_48k / TARGET_SR:.1f}s has silent vocal rms={v_rms}"
        assert torch.allclose(v_b[wi] + b_b[wi], m_b[wi], atol=1e-6)
        v_err = float((v_b[wi] - voc_full[:, st_48k : st_48k + win_48k]).abs().max().item())
        b_err = float((b_b[wi] - bgm_full[:, st_48k : st_48k + win_48k]).abs().max().item())
        m_err = float((m_b[wi] - mix_full[:, st_48k : st_48k + win_48k]).abs().max().item())
        assert v_err <= 2e-5 and b_err <= 2e-5 and m_err <= 2e-5, (
            f"Bit-exact OLA/resample mismatch at st={st_48k / TARGET_SR:.1f}s: v_err={v_err:.2e}, b_err={b_err:.2e}, m_err={m_err:.2e}"
        )


def test_v3_phase2_gpu_varispeed_and_shared_cache() -> None:
    from voxglue.corpus_v3 import VoxGlueV3ShardDataset, _float_to_i16
    from voxglue.degradation import _windowed_sinc_resample_1d, apply_covariant_varispeed_batch

    # 1. Exact equivalence vs single-sample _windowed_sinc_resample_1d & stem linearity on int16
    n_in = 57_600
    n_out = 48_000
    v_m = torch.randn(2, n_in) * 0.15
    v_st = torch.stack([v_m, v_m * 0.9], dim=1)
    b_st = torch.randn(2, 2, n_in) * 0.15
    m_st = v_st + b_st

    # Test deterministic full-span resampling equivalence when rate=1.0 -> need==n_out
    v_i16 = _float_to_i16(v_m)
    vst_i16 = _float_to_i16(v_st)
    b_i16 = _float_to_i16(b_st)
    m_i16 = _float_to_i16(m_st)

    vo, vsto, bo, mo = apply_covariant_varispeed_batch(
        v_i16, vst_i16, b_i16, m_i16, max_semitones=1.5, target_samples=n_out, deterministic=False
    )
    assert vo.shape == (2, n_out) and vsto.shape == (2, 2, n_out) and bo.shape == (2, 2, n_out) and mo.shape == (2, 2, n_out)
    assert vo.dtype == torch.float32
    assert torch.allclose(vsto + bo, mo, atol=2e-4), f"Stem linearity drift: {(vsto + bo - mo).abs().max()}"

    # Deterministic slice equivalence
    vd, vstd, bd, md = apply_covariant_varispeed_batch(
        v_i16, vst_i16, b_i16, m_i16, max_semitones=0.0, target_samples=n_out, deterministic=True
    )
    assert torch.allclose(vd, v_i16[:, :n_out].float() / 32767.0, atol=1e-6)
    assert torch.allclose(md, m_i16[:, :, :n_out].float() / 32767.0, atol=1e-6)

    # Verify single-item batched sinc matches _windowed_sinc_resample_1d closely on interior samples
    gen = torch.Generator().manual_seed(777)
    u = torch.rand((1,), dtype=torch.float32, generator=gen)
    semi = (2.0 * u - 1.0) * 1.5
    rate = torch.pow(2.0, semi / 12.0)
    need_t = (float(n_out) * rate).round().clamp(64.0, float(n_in))
    max_st = (float(n_in) - need_t).clamp_min(0.0)
    u_st = torch.rand((1,), dtype=torch.float32, generator=gen)
    st = int(torch.floor(u_st * (max_st + 1.0)).item())
    need = int(need_t.item())
    ref_stack = torch.cat([v_m[:1, st : st + need], v_st[0, :, st : st + need], b_st[0, :, st : st + need], m_st[0, :, st : st + need]], dim=0)
    ref_res = _windowed_sinc_resample_1d(ref_stack, n_out)

    gen2 = torch.Generator().manual_seed(777)
    vb, vstb, bb, mb = apply_covariant_varispeed_batch(
        v_m[:1], v_st[:1], b_st[:1], m_st[:1], max_semitones=1.5, target_samples=n_out, deterministic=False, rng=gen2
    )
    assert torch.allclose(vb[0, 16:-16], ref_res[0, 16:-16], atol=1e-5)
    assert torch.allclose(mb[0, :, 16:-16], ref_res[5:7, 16:-16], atol=1e-5)

    # 2. Shared RAM cache (parent_dataset) + defer_varispeed_to_device=True returning int16
    windows = [
        {
            "track_uid": "musdb18hq/train/s1",
            "is_true_stem": 1,
            "mix_i16": m_i16[0],
            "bgm_i16": b_i16[0],
            "voc_clean_i16": vst_i16[0],
            "voc_df3_i16": v_i16[0],
        },
        {
            "track_uid": "jamendo/999999",
            "is_true_stem": 0,
            "mix_i16": m_i16[1],
            "bgm_i16": b_i16[1],
            "voc_clean_i16": vst_i16[1, :1],
            "voc_df3_i16": v_i16[1],
        },
    ]
    with tempfile.TemporaryDirectory(prefix="voxglue-shard-v16-") as tmp:
        sps = []
        for idx in range(4):
            sp = Path(tmp) / f"shard_{idx:04d}.pt"
            torch.save({"windows": windows, "shard_idx": idx}, sp)
            sps.append(sp)
        ds1 = VoxGlueV3ShardDataset(
            sps, vocal_profile="dfnet3", target_samples=n_out, varispeed_semitones=1.5,
            max_cached_shards=4, defer_varispeed_to_device=True,
        )
        ds2 = VoxGlueV3ShardDataset(
            sps, vocal_profile="dfnet3", target_samples=n_out, varispeed_semitones=1.5,
            true_stem_only=True, max_cached_shards=4, defer_varispeed_to_device=True, parent_dataset=ds1,
        )
        assert ds2._cache is ds1._cache
        assert len(ds1) == 8 and len(ds2) == 4
        item0, item1 = ds1[0], ds1[1]
        assert item0["vocal_mono"].dtype == torch.int16 and item0["vocal_stereo"].shape == (2, n_in)
        assert item1["vocal_stereo"].shape == (2, n_in)

    # 3. Single-pass validation top-1 selection matches model(features) bit-for-bit
    cfg = VoxGlueConfig()
    cfg.model.arch = "v3_moe"
    cfg.model.d_model = 64
    cfg.model.n_heads = 4
    cfg.model.n_blocks = 2
    cfg.model.conv2d_channels = 8
    cfg.audio.use_ref_stream = False
    m = build_voxglue_model(cfg).eval()
    feat = torch.randn(3, 100, cfg.audio.total_feat_dim)
    with torch.no_grad():
        pi, r_all, e_all, c_all, g_all = m.forward_all_experts(feat)
        top1 = torch.argmax(pi, dim=-1)
        b_idx = torch.arange(pi.shape[0])
        r0, e0, c0, g0 = m(feat)
        assert torch.allclose(r_all[b_idx, top1], r0, atol=1e-6)
        assert torch.allclose(e_all[b_idx, top1], e0, atol=1e-6)
        assert torch.allclose(c_all[b_idx, top1], c0, atol=1e-6)
        assert torch.allclose(g_all[b_idx, top1], g0, atol=1e-6)


def test_v3_1_zero_mean_rider_mid_mask_and_spatial_gate() -> None:
    from voxglue.degradation import apply_bgm_mid_masking_aug

    # 1. Zero-mean DC-decoupled rider_db bounds + ONNX opset-17 export & Singee manifest check
    cfg = VoxGlueConfig.from_yaml(Path(__file__).resolve().parents[1] / "configs" / "voxglue_v3_dfnet3.yaml")
    assert cfg.version == "0.3.0"
    assert cfg.training.bgm_gain_min_db is None
    assert cfg.training.bgm_mid_mask_aug_db == 0.0
    assert cfg.training.gate_pseudo_spatial is False

    model = build_voxglue_model(cfg).eval()
    # Test asymmetric bursty input AND extreme constant-logit saturation cheat (+25 bias)
    x_asym = torch.zeros(2, cfg.audio.window_frames, cfg.audio.total_feat_dim)
    x_asym[0, :50, :] = -10.0
    x_asym[0, 50:, :] = 5.0
    x_asym[1, :, :] = 3.0
    with torch.no_grad():
        _, r_all, _, _, _ = model.forward_all_experts(x_asym)
        r_top, _, _, _ = model(x_asym)
    assert r_all.mean(dim=2).abs().max() < 1e-5, f"Non-zero rider DC mean: {r_all.mean(dim=2)}"
    assert r_top.mean(dim=1).abs().max() < 1e-5
    assert r_all.abs().max() <= cfg.model.rider_max_db + 1e-5

    # Verify constant huge logit bias (+25) cannot rail-saturate rider_db to +6 dB (must stay 0.0 dB)
    exp0 = model.experts[0]
    orig_w = exp0.rider_head[-1].weight.detach().clone()
    orig_b = exp0.rider_head[-1].bias.detach().clone()
    try:
        with torch.no_grad():
            exp0.rider_head[-1].weight.zero_()
            exp0.rider_head[-1].bias.fill_(25.0)
            r_sat, _, _, _ = exp0(torch.randn(2, 100, cfg.model.d_model))
        assert r_sat.abs().max() < 1e-6, f"Constant-logit bias leaked into rider_db: {r_sat.abs().max()}"
    finally:
        with torch.no_grad():
            exp0.rider_head[-1].weight.copy_(orig_w)
            exp0.rider_head[-1].bias.copy_(orig_b)

    with tempfile.TemporaryDirectory(prefix="voxglue-v31-onnx-") as tmp:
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

    # 2. Asymmetric covariant gain aug linearity & vocal-gated minimum-phase Mid-masking aug
    cfg_small = VoxGlueConfig.from_dict(cfg.to_dict())
    cfg_small.audio.window_frames = 50
    cfg_small.audio.vocal_eq_pool_factor = 10
    cfg_small.model.d_model = 64
    cfg_small.model.n_heads = 4
    cfg_small.model.n_blocks = 2
    cfg_small.model.conv2d_channels = 8
    console = DiffVoxConsole(cfg_small, reverb_ir_sec=0.35).eval()

    n_samples = cfg_small.audio.window_samples
    torch.manual_seed(99)
    bgm = torch.randn(2, 2, n_samples) * 0.08
    voc_t = torch.randn(2, 2, n_samples) * 0.06
    mix_t = bgm + voc_t
    bgm_g, voc_g, mix_g = apply_covariant_gain_aug(bgm, voc_t, mix_t, span_db=2.5, min_db=-6.5)
    assert torch.allclose(mix_g, bgm_g + voc_g, atol=1e-5)

    # Item 0: pure silence vocal -> bgm untouched; Item 1: active vocal in second half -> Mid boosted, Side untouched
    voc_mask_test = torch.zeros(2, n_samples)
    voc_mask_test[1, n_samples // 2 :] = torch.randn(n_samples - n_samples // 2) * 0.15
    bgm_aug = apply_bgm_mid_masking_aug(bgm, voc_mask_test, console, max_boost_db=2.4, prob=1.0)
    side_in = 0.5 * (bgm[:, 0] - bgm[:, 1])
    side_out = 0.5 * (bgm_aug[:, 0] - bgm_aug[:, 1])
    assert torch.allclose(side_in, side_out, atol=1e-5), "Mid-masking aug altered Side channel"
    assert torch.allclose(bgm[0], bgm_aug[0], atol=1e-4), "Pure silence vocal altered BGM"
    mid_in_active = 0.5 * (bgm[1, 0, n_samples // 2 + 4096 :] + bgm[1, 1, n_samples // 2 + 4096 :])
    mid_out_active = 0.5 * (bgm_aug[1, 0, n_samples // 2 + 4096 :] + bgm_aug[1, 1, n_samples // 2 + 4096 :])
    assert float(mid_out_active.pow(2).mean()) > float(mid_in_active.pow(2).mean()), "Active Mid was not boosted"

    # 3. Path-2 pseudo-stem spatial send gate blocks false anti-reverb gradient on global_head bias[6:8]
    m_small = build_voxglue_model(cfg_small).train()
    extractor = VoxGlueFeatureExtractor(cfg_small.audio)
    criterion = VoxGlueLoss(cfg_small.training.loss_weights, sample_rate_hz=cfg_small.audio.sample_rate_hz)
    v_dry = torch.randn(2, n_samples) * 0.06
    feats = extractor.extract(v_dry, bgm)

    # All pseudo stems -> exact 0.0 gradient on er_send & reverb_send (indices 6, 7)
    m_small.zero_grad(set_to_none=True)
    pi, r_all, e_all, c_all, g_all = m_small.forward_all_experts(feats)
    loss_pseudo, _ = criterion.forward_moe(
        console, v_dry, bgm, mix_t, voc_t, pi, r_all, e_all, c_all, g_all,
        is_true_stem=torch.tensor([0.0, 0.0]), tau=0.35, use_checkpoint=False,
        gate_pseudo_spatial=True,
    )
    loss_pseudo.backward()
    for exp in m_small.experts:
        g_bias = exp.global_head[-1].bias.grad
        assert g_bias is not None
        assert float(g_bias[6:8].abs().max().item()) == 0.0, f"Pseudo stem leaked spatial grad: {g_bias[6:8]}"

    # Mixed true stem -> non-zero finite spatial gradient on er_send & reverb_send
    m_small.zero_grad(set_to_none=True)
    pi, r_all, e_all, c_all, g_all = m_small.forward_all_experts(feats)
    loss_true, _ = criterion.forward_moe(
        console, v_dry, bgm, mix_t, voc_t, pi, r_all, e_all, c_all, g_all,
        is_true_stem=torch.tensor([1.0, 0.0]), tau=0.35, use_checkpoint=False,
        gate_pseudo_spatial=True,
    )
    loss_true.backward()
    max_spatial_grad = max(float(exp.global_head[-1].bias.grad[6:8].abs().max().item()) for exp in m_small.experts)
    assert max_spatial_grad > 1e-6, f"True stem produced near-zero spatial grad: {max_spatial_grad}"


def test_v4_all_seven_issues_closed_loop() -> None:
    from voxglue.degradation import apply_bgm_mid_masking_aug, apply_covariant_headroom_aug
    from voxglue.inference import render_full_track
    from voxglue.losses import StereoSpaceEnvelopeLoss, _automation_smoothness_per_item

    root = Path(__file__).resolve().parents[1]
    cfg = VoxGlueConfig.from_yaml(root / "configs" / "voxglue_v4_dfnet3.yaml")
    cfg_gen = VoxGlueConfig.from_yaml(root / "configs" / "voxglue_v4_general.yaml")
    assert cfg.pack_id == "mix-voxglue-dfnet3-v4" and cfg.version == "0.4.0"
    assert cfg_gen.pack_id == "mix-voxglue-v4" and cfg_gen.version == "0.4.0"
    assert cfg.audio.feature_set == "v4" and cfg.audio.total_feat_dim == 171
    assert cfg.model.arch == "v4_moe" and cfg.model.infer_moe_tau == 0.12 and cfg.model.console_version == 4

    # Issue #1: zero-bias 4-stem headroom scaling + curvature smoothness zero penalty on gentle ramp
    torch.manual_seed(11)
    v_m = torch.randn(3, 4096) * 0.25
    v_s = torch.stack([v_m, v_m], dim=1)
    b_s = torch.randn(3, 2, 4096) * 0.20
    m_s = v_s + b_s
    vm_h, vs_h, bs_h, ms_h = apply_covariant_headroom_aug(v_m, v_s, b_s, m_s, min_db=-4.5, max_db=1.5)
    assert torch.allclose(ms_h, vs_h + bs_h, atol=1e-5)
    for i in range(3):
        rv = float(vm_h[i].abs().mean() / v_m[i].abs().mean())
        rt = float(vs_h[i].abs().mean() / v_s[i].abs().mean())
        assert abs(rv - rt) < 1e-5, f"4-stem headroom broke vocal-to-target ratio: {rv} vs {rt}"

    ramp = torch.linspace(-2.0, 2.0, 100).view(1, 100, 1)  # 0.04 dB/frame <= 0.35 dB/frame
    z_c = torch.zeros(1, 100, 8)
    z_e = torch.zeros(1, 5, 12)
    curv_ramp = _automation_smoothness_per_item(ramp, z_c, z_e, curvature=True)
    assert float(curv_ramp.item()) < 1e-5, f"Smooth ramp penalized by curvature smoothness: {curv_ramp}"

    # Issue #2: StereoSpaceEnvelopeLoss global minimum near true wet reverb (~0.16) vs dry 0.00
    sr = 48_000
    n_sp = sr * 2
    t = torch.arange(n_sp, dtype=torch.float32) / sr
    v_tone = (0.18 * torch.sin(2.0 * 3.14159265 * 240.0 * t) + 0.09 * torch.sin(2.0 * 3.14159265 * 480.0 * t))
    v_tone[int(1.2 * sr) :] = 0.0
    v_tone = v_tone.unsqueeze(0)
    console_v4 = DiffVoxConsole(cfg, reverb_ir_sec=0.8).eval()
    gen = torch.Generator().manual_seed(555)
    ir_l = torch.randn(int(0.8 * sr), generator=gen) * torch.exp(-6.907755 * torch.arange(int(0.8 * sr)) / (sr * 0.7))
    ir_r = torch.randn(int(0.8 * sr), generator=gen) * torch.exp(-6.907755 * torch.arange(int(0.8 * sr)) / (sr * 0.7))
    ir_l, ir_r = ir_l / ir_l.norm(), ir_r / ir_r.norm()
    nc = 1 << (n_sp + ir_l.shape[0] - 1).bit_length()
    vf = torch.fft.rfft(v_tone, n=nc)
    wl = torch.fft.irfft(vf * torch.fft.rfft(ir_l, n=nc), n=nc)[:, :n_sp]
    wr = torch.fft.irfft(vf * torch.fft.rfft(ir_r, n=nc), n=nc)[:, :n_sp]
    v_wet_tgt = torch.stack([v_tone[0] + 0.16 * wl[0], v_tone[0] + 0.16 * wr[0]], dim=0).unsqueeze(0)
    sp_loss = StereoSpaceEnvelopeLoss(sr)
    with torch.no_grad():
        act0 = torch.zeros(1, n_sp // console_v4.env_hop)
        l_dry = float(sp_loss(console_v4._apply_space_and_duck(v_tone, act0, torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.7]), torch.tensor([0.8])), v_wet_tgt))
        l_wet = float(sp_loss(console_v4._apply_space_and_duck(v_tone, act0, torch.tensor([0.0]), torch.tensor([0.16]), torch.tensor([0.7]), torch.tensor([0.8])), v_wet_tgt))
    assert l_wet < l_dry * 0.5, f"StereoSpaceEnvelopeLoss did not prefer wet reverb: dry={l_dry:.3f}, wet={l_wet:.3f}"

    # Issue #6 & #7.3: v4 bus-glue 0.000 dB idle gain, de-esser attenuates 7 kHz sibilant & spares 300 Hz vowel, 75% OLA identity
    quiet_st = torch.randn(1, 2, sr) * 0.03  # ~ -30 dBFS (well below -13.5 dBFS threshold)
    with torch.no_grad():
        glued_q = console_v4._apply_bus_glue(quiet_st)
        ratio_db = float(20.0 * torch.log10(glued_q.pow(2).mean().sqrt() / quiet_st.pow(2).mean().sqrt()))
        assert abs(ratio_db) < 0.01, f"v4 bus glue had non-zero idle gain offset: {ratio_db:+.4f} dB"

        t1 = torch.arange(sr, dtype=torch.float32) / sr
        sib = (0.12 * torch.sin(2.0 * 3.14159265 * 7000.0 * t1)).unsqueeze(0)
        vow = (0.12 * torch.sin(2.0 * 3.14159265 * 300.0 * t1)).unsqueeze(0)
        sib_out = console_v4._apply_deesser(sib)
        vow_out = console_v4._apply_deesser(vow)
        sib_att_db = float(20.0 * torch.log10(sib.pow(2).mean().sqrt() / sib_out.pow(2).mean().sqrt()))
        vow_diff_db = abs(float(20.0 * torch.log10(vow.pow(2).mean().sqrt() / vow_out.pow(2).mean().sqrt())))
        assert sib_att_db >= 1.5, f"De-esser did not attenuate 7 kHz sibilant: {sib_att_db:.2f} dB"
        assert vow_diff_db < 0.05, f"De-esser altered 300 Hz vowel: {vow_diff_db:.3f} dB"

        # 75% OLA (hop=512) 0 dB identity reconstruction
        z_cut = torch.zeros(1, 50, 8)
        id_out = console_v4._apply_min_phase_band_eq(
            vow, z_cut, console_v4.bgm_cut_real_basis, console_v4.bgm_cut_imag_basis, hop_length=console_v4.n_fft // 4
        )
        assert float((vow - id_out).abs().max()) < 1e-5

    # Issue #7.1 & #7.2: 2-channel aligned Mid/Side 2D frontend + subharmonic F0 beats stronger 2nd harmonic
    ext_v4 = VoxGlueFeatureExtractor(cfg.audio).eval()
    # 220 Hz fundamental with 1.4x stronger 440 Hz 2nd harmonic + 660 Hz 3rd harmonic
    t_f0 = torch.arange(sr, dtype=torch.float32) / sr
    v_harm = (
        0.10 * torch.sin(2.0 * 3.14159265 * 220.0 * t_f0)
        + 0.12 * torch.sin(2.0 * 3.14159265 * 440.0 * t_f0)
        + 0.08 * torch.sin(2.0 * 3.14159265 * 660.0 * t_f0)
    ).unsqueeze(0)
    vp = ext_v4._stft_power(v_harm)
    f0_norm, v_conf, _ = ext_v4._fast_pitch_voicing_and_sibilance_v4(vp)
    est_hz = 55.0 * (2.0 ** (float(f0_norm[0, 25, 0] / v_conf[0, 25, 0].clamp_min(1e-4)) * float(torch.log2(torch.tensor(1100.0 / 55.0)))))
    assert 195.0 <= est_hz <= 250.0, f"Subharmonic F0 misdetected octave: {est_hz:.1f} Hz"

    # Issue #3, #4, #5 & full backward + ONNX opset-17 export + full-track renderer dynamic contrast
    cfg_small = VoxGlueConfig.from_dict(cfg.to_dict())
    cfg_small.audio.window_frames = 50
    cfg_small.audio.overlap_frames = 10
    cfg_small.audio.vocal_eq_pool_factor = 10
    cfg_small.model.d_model = 64
    cfg_small.model.n_heads = 4
    cfg_small.model.n_blocks = 2
    cfg_small.model.conv2d_channels = 8
    m_small = build_voxglue_model(cfg_small).train()
    assert m_small.b_enc.in_channels == 2
    c_small = DiffVoxConsole(cfg_small, reverb_ir_sec=0.35)
    e_small = VoxGlueFeatureExtractor(cfg_small.audio)
    crit_v4 = VoxGlueLoss(cfg_small.training.loss_weights, sample_rate_hz=sr)

    n_s = cfg_small.audio.window_samples
    vd = torch.randn(2, n_s) * 0.08
    bs = torch.randn(2, 2, n_s) * 0.08
    vs = torch.stack([vd, vd], dim=1)
    ms = vs + bs
    bs_aug, cut_tgt = apply_bgm_mid_masking_aug(bs, vd, c_small, max_boost_db=2.6, prob=1.0, return_target=True)
    assert cut_tgt.shape == (2, 50, 8) and float(cut_tgt.max()) > 0.5
    feats = e_small.extract(vd, bs_aug)
    assert feats.shape == (2, 50, 171)
    pi, r_all, e_all, c_all, g_all = m_small.forward_all_experts(feats)
    loss_v4, _ = crit_v4.forward_moe(
        c_small, vd, bs_aug, ms, vs, pi, r_all, e_all, c_all, g_all,
        is_true_stem=torch.tensor([1.0, 0.0]), bgm_cut_target_db=cut_tgt, tau=0.35, use_checkpoint=False,
    )
    assert torch.isfinite(loss_v4)
    loss_v4.backward()

    # Issue #5: render_full_track preserves >= 8 dB verse (-28 dBFS) vs chorus (-14 dBFS) dynamic contrast
    m_small.eval()
    n_song = int(2.6 * sr)  # 2.6s -> 3 overlapping 1.0s windows (0.8s hop)
    v_song = torch.zeros(n_song)
    t_seg = torch.arange(int(1.0 * sr), dtype=torch.float32) / sr
    wave = torch.sin(2.0 * 3.14159265 * 300.0 * t_seg)
    v_song[: int(1.0 * sr)] = wave * 0.04   # quiet verse (~ -31 dBFS)
    v_song[int(1.4 * sr) : int(2.4 * sr)] = wave * 0.25  # loud chorus (+15.9 dB hotter)
    b_song = torch.randn(2, n_song) * 0.05
    rendered = render_full_track(m_small, e_small, c_small, v_song, b_song, cfg_small, lock_global_params=True)
    vw_full = rendered["vocal_wet_stereo"]
    assert vw_full.shape == (2, n_song) and torch.isfinite(vw_full).all()
    ver_out_db = float(20.0 * torch.log10(vw_full[:, int(0.1 * sr) : int(0.9 * sr)].pow(2).mean().sqrt() + 1e-8))
    cho_out_db = float(20.0 * torch.log10(vw_full[:, int(1.5 * sr) : int(2.3 * sr)].pow(2).mean().sqrt() + 1e-8))
    assert (cho_out_db - ver_out_db) >= 8.0, f"Verse/chorus contrast collapsed: {cho_out_db - ver_out_db:.2f} dB"

    # Full 500-frame v4_moe ONNX opset-17 export + smooth infer_moe_tau parity + Singee manifest check
    model_full = build_voxglue_model(cfg).eval()
    assert model_full.b_enc.in_channels == 2
    with tempfile.TemporaryDirectory(prefix="voxglue-v4-onnx-") as tmp:
        pack_dir = export_pack(model_full, cfg, out_dir=tmp, fmt="onnx")
        rcfg = json.loads((pack_dir / "voxglue_config.json").read_text(encoding="utf-8"))
        assert rcfg["arch"] == "v4_moe" and rcfg["featureSet"] == "v4"
        assert rcfg["consoleVersion"] == 4 and rcfg["inferMoeTau"] == 0.12
        assert rcfg["inputShape"] == [1, 500, 171]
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


def test_issue8_three_anchors_lufs_previews_and_level_invariance() -> None:
    import soundfile as sf
    from torch.utils.data import DataLoader

    from voxglue.benchmark import (
        compute_anchor_mixes,
        crest_factor_error_db,
        evaluate_level_invariance,
        evaluate_validation_anchors,
        format_benchmark_markdown,
        integrated_lufs_db,
        match_integrated_lufs,
        save_preview_wav_bundle,
        stereo_width_error_db,
    )
    from voxglue.corpus_v3 import VoxGlueV3ShardDataset, _float_to_i16

    sr = 48_000
    # 1. Exact ITU-R BS.1770-4 calibration: stereo 1000 Hz full-scale sine -> 0.00 ± 0.05 LUFS
    t2 = torch.arange(sr * 2, dtype=torch.float32) / float(sr)
    sine_0db = torch.sin(2.0 * 3.141592653589793 * 1000.0 * t2).unsqueeze(0).expand(2, -1)
    lufs_0 = float(integrated_lufs_db(sine_0db, sr).item())
    assert abs(lufs_0 - 0.0) < 0.05, f"BS.1770-4 0 dBFS stereo 1 kHz sine expected ~0.0 LUFS, got {lufs_0:.4f}"

    sine_m18 = sine_0db * (10.0 ** (-18.0 / 20.0))
    lufs_m18 = float(integrated_lufs_db(sine_m18, sr).item())
    assert abs(lufs_m18 - (-18.0)) < 0.05, f"Expected -18.0 LUFS, got {lufs_m18:.4f}"

    matched = match_integrated_lufs(sine_m18 * (10.0 ** (-8.0 / 20.0)), -16.0, sr, peak_ceiling=0.99)
    lufs_matched = float(integrated_lufs_db(matched, sr).item())
    assert abs(lufs_matched - (-16.0)) < 0.05, f"match_integrated_lufs drifted: {lufs_matched:.4f}"

    # 2. Anchor-Oracle-Gain mathematical invariants (< 1e-4 dB RMS error, zero Side/reverb, zero EQ/dynamics)
    torch.manual_seed(2026)
    n_s = sr * 2
    vocal_dry = torch.randn(2, n_s) * 0.05
    bgm_stereo = torch.randn(2, 2, n_s) * 0.08
    # Construct stereo target vocal with different L/R stereo width + spectral tilt + different loudness
    v_tgt_l = torch.randn(2, n_s) * 0.14
    v_tgt_r = torch.randn(2, n_s) * 0.11
    vocal_target = torch.stack([v_tgt_l, v_tgt_r], dim=1)

    anchors = compute_anchor_mixes(vocal_dry, bgm_stereo, vocal_target=vocal_target, sample_rate_hz=sr)
    assert set(anchors.keys()) == {"raw_dry_sum", "blind_lufs_sum", "oracle_gain_sum"}

    ora = anchors["oracle_gain_sum"]
    ora_rms = torch.sqrt(ora["vocal"].square().mean(dim=(1, 2)))
    tgt_rms = torch.sqrt(vocal_target.square().mean(dim=(1, 2)))
    rms_err_db = (20.0 * torch.log10(ora_rms / tgt_rms)).abs().max().item()
    assert rms_err_db < 1e-4, f"Anchor-Oracle-Gain RMS error exceeded 1e-4 dB: {rms_err_db:.6e}"
    # Zero stereo Side channel (no reverb/widening)
    side_max = float((ora["vocal"][:, 0, :] - ora["vocal"][:, 1, :]).abs().max().item())
    assert side_max == 0.0, f"Anchor-Oracle-Gain introduced Side energy: {side_max}"
    # Pure scalar gain across every sample (no EQ/compression/rider)
    reconstructed = ora["vocal"][:, 0, :] / ora["gain_lin"].unsqueeze(-1)
    assert torch.allclose(reconstructed, vocal_dry, atol=1e-6), "Anchor-Oracle-Gain altered waveform shape (EQ/dynamics)"
    assert torch.allclose(ora["mix"], bgm_stereo + ora["vocal"], atol=1e-6)

    # 3. Anchor-Blind-LUFS strict blindness + ±10 dB input vocal scale invariance (< 1e-4 dB)
    anchors_other_tgt = compute_anchor_mixes(vocal_dry, bgm_stereo, vocal_target=vocal_target * 3.7, sample_rate_hz=sr)
    assert torch.allclose(
        anchors["blind_lufs_sum"]["mix"], anchors_other_tgt["blind_lufs_sum"]["mix"], atol=1e-7
    ), "Anchor-Blind-LUFS leaked vocal_target"

    for shift_db in (-10.0, 10.0):
        scale = 10.0 ** (shift_db / 20.0)
        anc_s = compute_anchor_mixes(vocal_dry * scale, bgm_stereo, vocal_target=None, sample_rate_hz=sr)
        rms_base = float(anchors["blind_lufs_sum"]["vocal"].square().mean().sqrt().item())
        rms_shift = float(anc_s["blind_lufs_sum"]["vocal"].square().mean().sqrt().item())
        diff_db = abs(20.0 * float(torch.log10(torch.tensor(rms_shift / rms_base)).item()))
        assert diff_db < 1e-4, f"Anchor-Blind-LUFS not invariant to {shift_db:+.0f} dB shift: {diff_db:.6f} dB"
        assert torch.allclose(anc_s["blind_lufs_sum"]["mix"], anchors["blind_lufs_sum"]["mix"], atol=1e-5)

    # 4. Extended metrics sanity (Crest Factor & Stereo Width)
    assert crest_factor_error_db(vocal_target, vocal_target, sr) < 1e-5
    assert stereo_width_error_db(vocal_target, vocal_target, sr) < 1e-5
    assert stereo_width_error_db(ora["vocal"], vocal_target, sr) > 10.0

    # 5. Equal-LUFS preview export writes *_dry_lufs_norm.wav aligned to target LUFS
    mix_target = (bgm_stereo + vocal_target) * 0.5
    mix_pred = (bgm_stereo + ora["vocal"]) * 0.5
    with tempfile.TemporaryDirectory(prefix="voxglue-issue8-preview-") as tmp:
        written = save_preview_wav_bundle(
            Path(tmp),
            "epoch_001",
            sr,
            vocal_dry[0],
            bgm_stereo[0],
            mix_pred[0],
            mix_target[0],
            vocal_target_2d=vocal_target[0],
            export_full_ab=True,
        )
        for key in ("dry_raw", "dry_lufs_norm", "voxglue", "target", "voxglue_lufs_norm", "oracle_lufs_norm"):
            assert written[key].is_file(), f"Missing preview file: {key}"
        dry_norm_wav, r_sr = sf.read(str(written["dry_lufs_norm"]), dtype="float32", always_2d=True)
        tgt_wav, _ = sf.read(str(written["target"]), dtype="float32", always_2d=True)
        assert r_sr == sr
        lufs_dn = float(integrated_lufs_db(torch.from_numpy(dry_norm_wav.T), sr).item())
        lufs_tg = float(integrated_lufs_db(torch.from_numpy(tgt_wav.T), sr).item())
        assert abs(lufs_dn - lufs_tg) < 0.08, f"Preview dry_lufs_norm mismatch: {lufs_dn:.2f} vs {lufs_tg:.2f}"

    # 6. End-to-end evaluate_validation_anchors + evaluate_level_invariance + Markdown formatter on compact v4_moe CPU
    root = Path(__file__).resolve().parents[1]
    cfg_small = VoxGlueConfig.from_yaml(root / "configs" / "voxglue_v4_general.yaml")
    cfg_small.audio.window_frames = 50
    cfg_small.audio.vocal_eq_pool_factor = 10
    cfg_small.model.d_model = 64
    cfg_small.model.n_heads = 4
    cfg_small.model.n_blocks = 2
    cfg_small.model.conv2d_channels = 8
    n_win = cfg_small.audio.window_samples
    v_clean = torch.randn(2, n_win) * 0.08
    v_df3 = v_clean.mean(dim=0)
    b_st = torch.randn(2, n_win) * 0.08
    m_st = v_clean + b_st
    windows = [
        {
            "track_uid": f"musdb18hq/test/s{k}",
            "is_true_stem": 1,
            "mix_i16": _float_to_i16(m_st),
            "bgm_i16": _float_to_i16(b_st),
            "voc_clean_i16": _float_to_i16(v_clean),
            "voc_df3_i16": _float_to_i16(v_df3),
        }
        for k in range(2)
    ]
    with tempfile.TemporaryDirectory(prefix="voxglue-issue8-eval-") as tmp:
        sp = Path(tmp) / "val_gold.pt"
        torch.save({"windows": windows, "shard_idx": 0}, sp)
        val_ds = VoxGlueV3ShardDataset(
            [sp], vocal_profile="general", target_samples=n_win, varispeed_semitones=0.0, true_stem_only=True, deterministic=True
        )
        val_loader = DataLoader(val_ds, batch_size=2, shuffle=False)
        degrader = DryVocalDegrader(sample_rate_hz=sr, profile="general").eval()
        criterion = VoxGlueLoss(cfg_small.training.loss_weights, sample_rate_hz=sr).eval()
        val_anc = evaluate_validation_anchors(val_loader, degrader, criterion, cfg_small, torch.device("cpu"))
        for k in ("raw_dry_sum", "blind_lufs_sum", "oracle_gain_sum"):
            assert k in val_anc and val_anc[k]["loss"] > 0.0 and torch.isfinite(torch.tensor(val_anc[k]["loss"]))

        m_small = build_voxglue_model(cfg_small).eval()
        e_small = VoxGlueFeatureExtractor(cfg_small.audio).eval()
        c_small = DiffVoxConsole(cfg_small, reverb_ir_sec=0.35).eval()
        li = evaluate_level_invariance(
            m_small,
            e_small,
            c_small,
            criterion,
            val_loader,
            degrader,
            cfg_small,
            torch.device("cpu"),
            offsets_db=(-12.0, 0.0, 12.0),
        )
        assert len(li["curves"]["voxglue"]) == 3
        assert li["summary"]["blind_lufs_sum"]["voc_lufs_spread_db"] < 0.05
        md = format_benchmark_markdown(
            {
                "pack_id": cfg_small.pack_id,
                "version": cfg_small.version,
                "arch": cfg_small.model.arch,
                "vocal_profile": cfg_small.training.vocal_profile,
                "checkpoint_epoch": 1,
                "num_segments": 2,
                "seed": 20261224,
                "val_anchors": val_anc,
                "voxglue": val_anc["oracle_gain_sum"],
                "deltas": {
                    "vs_raw_dry_sum": {"loss": {"delta": -0.1, "pct_reduction": 5.0}},
                    "vs_blind_lufs_sum": {"loss": {"delta": -0.05, "pct_reduction": 2.5}},
                    "vs_oracle_gain_sum": {"loss": {"delta": 0.0, "pct_reduction": 0.0}},
                },
                "expert_pi": [0.25, 0.25, 0.25, 0.25],
                "dsp_telemetry": {"vocal_gain_db": 0.0},
                "level_invariance": li,
            }
        )
        assert "Anchor-Oracle-Gain" in md and "±12 dB" in md


def test_corpus_v4_zero_approval_expansion_and_dedup() -> None:
    from voxglue.corpus_v3 import VoxGlueV3ShardDataset, _float_to_i16
    from voxglue.studio_fx import StudioForwardMixRenderer, build_musdb18_blocklist, is_musdb18_overlap

    # 1. Strict MUSDB18 zero-leakage deduplication (Cambridge-MT overlaps blocked, new songs allowed)
    bl = build_musdb18_blocklist(["musdb18hq/train/A Classic Education - NightOwl"])
    assert is_musdb18_overlap("Actions", "South Of The Water", bl)
    assert is_musdb18_overlap("Al James", "Schoolboy Fascination", bl)
    assert is_musdb18_overlap("AM Contra", "Heart Peripheral", bl)
    assert is_musdb18_overlap("The Easton Ellises", "Falcon 69", bl)
    assert is_musdb18_overlap("A Classic Education", "NightOwl", bl)
    assert not is_musdb18_overlap("Admiral Crumple", "Keeps Flowing", bl)
    assert not is_musdb18_overlap("Andres Guazzelli", "Attention", bl)

    # 2. StudioForwardMixRenderer: raw dry mic -> stereo studio mix + uncarved BGM + zero DC gain bias
    sr = 48_000
    n_s = sr * 2
    t = torch.arange(n_s, dtype=torch.float32) / float(sr)
    # Two-phrase singing signal (quiet first half, louder second half) to verify phrase leveling
    raw_lead = torch.zeros(n_s)
    raw_lead[: sr // 2] = 0.04 * torch.sin(2.0 * 3.14159265 * 260.0 * t[: sr // 2])
    raw_lead[sr : int(1.8 * sr)] = 0.18 * torch.sin(2.0 * 3.14159265 * 330.0 * t[sr : int(1.8 * sr)])
    torch.manual_seed(42)
    inst_groups = {
        "Rhy": torch.randn(2, n_s) * 0.08,
        "Bass": torch.randn(2, n_s) * 0.07,
        "Gtr": torch.randn(2, n_s) * 0.06,
    }
    bv = torch.randn(2, n_s) * 0.04
    renderer = StudioForwardMixRenderer(sample_rate_hz=sr, device="cpu")
    bgm_bus = renderer.assemble_rawstems_bgm(inst_groups, bv_stereo=bv, seed=101, target_len=n_s)
    assert bgm_bus.shape == (2, n_s) and torch.isfinite(bgm_bus).all() and float(bgm_bus.abs().max()) <= 0.80

    out = renderer.render_forward_mix(raw_lead, bgm_bus, seed=101, style="pop")
    for k in ("voc_raw_dry", "voc_wet", "bgm_uncarved", "mix_target"):
        assert torch.isfinite(out[k]).all(), f"Non-finite studio_fx output: {k}"
    # Stereo reverb adds genuine stereo Side energy to vocal target
    side_max = float((out["voc_wet"][0] - out["voc_wet"][1]).abs().max().item())
    assert side_max > 1e-3, f"StudioForwardMixRenderer produced mono vocal: side_max={side_max}"
    # Static RMS alignment between voc_raw_dry and voc_wet (< 0.25 dB DC bias)
    rms_raw = float(out["voc_raw_dry"].square().mean().sqrt().item())
    rms_wet = float(out["voc_wet"].square().mean().sqrt().item())
    dc_err_db = abs(20.0 * float(torch.log10(torch.tensor(rms_raw / max(rms_wet, 1e-8))).item()))
    assert dc_err_db < 0.25, f"Unexpected static RMS bias in studio_fx: {dc_err_db:.3f} dB"
    # Uncarved BGM genuinely differs from carved BGM inside mix_target
    carve_diff = float((out["mix_target"] - (out["voc_wet"] + out["bgm_uncarved"])).abs().max().item())
    assert carve_diff > 1e-3, f"Expected active BGM Mid pocket carving, got diff={carve_diff}"

    # 3. 4-tier VoxGlueV3ShardDataset (true_stem, studio_fx w/ voc_raw_dry_i16, pseudo_stereo, pseudo_mono)
    #    + 3-tier weighted sampler + binary spatial gate on 0.65 stereo pseudo-stems in VoxGlueLoss.forward_moe
    root = Path(__file__).resolve().parents[1]
    cfg = VoxGlueConfig.from_yaml(root / "configs" / "voxglue_v4_general.yaml")
    cfg.audio.window_frames = 50
    cfg.audio.vocal_eq_pool_factor = 10
    cfg.model.d_model = 64
    cfg.model.n_heads = 4
    cfg.model.n_blocks = 2
    cfg.model.conv2d_channels = 8
    n_win = cfg.audio.window_samples

    v_st = torch.randn(2, n_win) * 0.08
    v_raw_dry = torch.randn(n_win) * 0.07
    v_df3 = torch.randn(n_win) * 0.07
    b_st = torch.randn(2, n_win) * 0.08
    m_st = v_st + b_st
    windows = [
        {
            "track_uid": "musdb18hq/train/s1",
            "is_true_stem": 1,
            "source_tier": "true_stem",
            "mix_i16": _float_to_i16(m_st),
            "bgm_i16": _float_to_i16(b_st),
            "voc_clean_i16": _float_to_i16(v_st),
            "voc_df3_i16": _float_to_i16(v_df3),
        },
        {
            "track_uid": "rawstems/Song_A",
            "is_true_stem": 0,
            "source_tier": "studio_fx",
            "mix_i16": _float_to_i16(m_st),
            "bgm_i16": _float_to_i16(b_st),
            "voc_clean_i16": _float_to_i16(v_st),
            "voc_raw_dry_i16": _float_to_i16(v_raw_dry),
            "voc_df3_i16": _float_to_i16(v_df3),
        },
        {
            "track_uid": "jamendo/stereo_1",
            "is_true_stem": 0,
            "source_tier": "pseudo_stereo",
            "mix_i16": _float_to_i16(m_st),
            "bgm_i16": _float_to_i16(b_st),
            "voc_clean_i16": _float_to_i16(v_st),
            "voc_df3_i16": _float_to_i16(v_df3),
        },
        {
            "track_uid": "jamendo/legacy_mono_1",
            "is_true_stem": 0,
            "mix_i16": _float_to_i16(m_st),
            "bgm_i16": _float_to_i16(b_st),
            "voc_clean_i16": _float_to_i16(v_st[:1]),
            "voc_df3_i16": _float_to_i16(v_df3),
        },
    ]
    with tempfile.TemporaryDirectory(prefix="voxglue-v4-corpus-") as tmp:
        sp = Path(tmp) / "shard_0082.pt"
        torch.save({"windows": windows, "shard_idx": 82}, sp)
        ds = VoxGlueV3ShardDataset(
            [sp], vocal_profile="general", target_samples=n_win, deterministic=True
        )
        assert ds.tier_counts() == {"true_stem": 1, "studio_fx": 1, "pseudo_stereo": 1, "pseudo_mono": 1}
        assert float(ds[0]["is_true_stem"]) == 1.0 and float(ds[0]["vocal_sup_weight"]) == 1.0
        assert float(ds[1]["is_true_stem"]) == 0.0 and float(ds[1]["vocal_sup_weight"]) == 1.0
        # studio_fx general item must load voc_raw_dry_i16 (distinct from voc_clean_i16 mean)
        assert torch.allclose(ds[1]["vocal_mono"], _float_to_i16(v_raw_dry).float() / 32767.0, atol=1e-4)
        assert float(ds[2]["is_true_stem"]) == 0.0 and abs(float(ds[2]["vocal_sup_weight"]) - 0.65) < 1e-6
        assert float(ds[3]["is_true_stem"]) == 0.0 and float(ds[3]["vocal_sup_weight"]) == 0.0

        # Stage-2B pure human stem filter still sees ONLY true_stem (1 item)
        ds_s2 = VoxGlueV3ShardDataset([sp], vocal_profile="general", target_samples=n_win, true_stem_only=True, parent_dataset=ds)
        assert len(ds_s2) == 1
        sampler = ds.build_weighted_sampler(num_samples=16)
        assert len(list(sampler)) == 16

    # Verify stereo pseudo-stem (vocal_sup_weight=0.65) receives active spatial reverb gradients
    m_small = build_voxglue_model(cfg).train()
    e_small = VoxGlueFeatureExtractor(cfg.audio)
    c_small = DiffVoxConsole(cfg, reverb_ir_sec=0.35)
    crit = VoxGlueLoss(cfg.training.loss_weights, sample_rate_hz=sr)
    vd_b = torch.randn(2, n_win) * 0.08
    bs_b = torch.randn(2, 2, n_win) * 0.08
    vt_b = torch.randn(2, 2, n_win) * 0.08
    mt_b = bs_b + vt_b
    feats = e_small.extract(vd_b, bs_b)

    m_small.zero_grad(set_to_none=True)
    pi, r_all, e_all, c_all, g_all = m_small.forward_all_experts(feats)
    loss_st, _ = crit.forward_moe(
        c_small, vd_b, bs_b, mt_b, vt_b, pi, r_all, e_all, c_all, g_all,
        is_true_stem=torch.tensor([0.65, 0.0]), tau=0.35, use_checkpoint=False,
    )
    loss_st.backward()
    max_sp_grad = max(float(exp.global_head[-1].bias.grad[6:8].abs().max().item()) for exp in m_small.experts)
    assert max_sp_grad > 1e-6, f"0.65 stereo pseudo-stem failed to deliver spatial reverb grad: {max_sp_grad}"


def test_v4_1_pre_anchor_dynamics_skip_contour_and_ste_cut() -> None:
    from voxglue.benchmark import infer_voxglue_batch
    from voxglue.inference import render_full_track
    from voxglue.losses import vocal_contour_loss

    root = Path(__file__).resolve().parents[1]
    cfg_gen = VoxGlueConfig.from_yaml(root / "configs" / "voxglue_v4_1_general.yaml")
    cfg_df3 = VoxGlueConfig.from_yaml(root / "configs" / "voxglue_v4_1_dfnet3.yaml")
    assert cfg_gen.version == "0.4.1" and cfg_df3.version == "0.4.1"
    assert cfg_gen.audio.pre_anchor_vocal_lufs is True and cfg_df3.audio.pre_anchor_vocal_lufs is True
    assert cfg_gen.model.vocal_gain_max_db == 6.5 and cfg_gen.model.expert_dynamics_skip is True
    assert cfg_gen.training.phrase_step_aug_db == 4.0 and cfg_gen.training.loss_weights.vocal_contour_aux == 0.38

    # 1. Compact v4.1 model: exact ±15 dB (30 dB sweep!) input vocal level invariance (< 1e-4 dB)
    sr = 48_000
    cfg_small = VoxGlueConfig.from_dict(cfg_gen.to_dict())
    cfg_small.audio.window_frames = 50
    cfg_small.audio.overlap_frames = 10
    cfg_small.audio.vocal_eq_pool_factor = 10
    cfg_small.model.d_model = 64
    cfg_small.model.n_heads = 4
    cfg_small.model.n_blocks = 2
    cfg_small.model.conv2d_channels = 8

    m_small = build_voxglue_model(cfg_small).eval()
    assert m_small.use_dyn_skip and m_small.dyn_enc is not None
    e_small = VoxGlueFeatureExtractor(cfg_small.audio).eval()
    c_small = DiffVoxConsole(cfg_small, reverb_ir_sec=0.35).eval()

    torch.manual_seed(2026)
    n_s = cfg_small.audio.window_samples
    v_base = torch.randn(2, n_s) * 0.08
    b_base = torch.randn(2, 2, n_s) * 0.08
    with torch.no_grad():
        mix0, vw0, _, _, _, _, _ = infer_voxglue_batch(m_small, e_small, c_small, v_base, b_base, cfg_small)
        for shift_db in (-15.0, 15.0):
            sc = 10.0 ** (shift_db / 20.0)
            mix_s, vw_s, _, _, _, _, _ = infer_voxglue_batch(m_small, e_small, c_small, v_base * sc, b_base, cfg_small)
            rms0 = float(vw0.square().mean().sqrt().item())
            rmss = float(vw_s.square().mean().sqrt().item())
            diff_db = abs(20.0 * float(torch.log10(torch.tensor(rmss / max(rms0, 1e-8))).item()))
            assert diff_db < 1e-4, f"v4.1 pre-anchor not invariant to {shift_db:+.0f} dB shift: {diff_db:.6f} dB"
            assert torch.allclose(mix0, mix_s, atol=1e-4), f"mix_pred drifted under {shift_db:+.0f} dB vocal shift"

    # 2. Full-song render_full_track preserves >= 8 dB verse-vs-chorus contrast AND is invariant to -12 dB whole-song shift
    n_song = int(2.6 * sr)
    v_song = torch.zeros(n_song)
    t_seg = torch.arange(int(1.0 * sr), dtype=torch.float32) / sr
    wave = torch.sin(2.0 * 3.14159265 * 300.0 * t_seg)
    v_song[: int(1.0 * sr)] = wave * 0.04
    v_song[int(1.4 * sr) : int(2.4 * sr)] = wave * 0.25
    b_song = torch.randn(2, n_song) * 0.05
    r_full0 = render_full_track(m_small, e_small, c_small, v_song, b_song, cfg_small, lock_global_params=True)
    r_full_m12 = render_full_track(
        m_small, e_small, c_small, v_song * (10.0 ** (-12.0 / 20.0)), b_song, cfg_small, lock_global_params=True
    )
    vw_f = r_full0["vocal_wet_stereo"]
    ver_db = float(20.0 * torch.log10(vw_f[:, int(0.1 * sr) : int(0.9 * sr)].square().mean().sqrt() + 1e-8))
    cho_db = float(20.0 * torch.log10(vw_f[:, int(1.5 * sr) : int(2.3 * sr)].square().mean().sqrt() + 1e-8))
    assert (cho_db - ver_db) >= 8.0, f"v4.1 full-track collapsed verse/chorus contrast: {cho_db - ver_db:.2f} dB"
    assert torch.allclose(r_full0["mix_stereo"], r_full_m12["mix_stereo"], atol=1e-4)

    # 3. vocal_contour_loss: exact zero sensitivity to static global gain + active gradient to dyn_enc & rider_head
    t_voc = torch.zeros(2, 2, n_s)
    t_voc[:, :, : n_s // 2] = torch.randn(2, 2, n_s // 2) * 0.08
    t_voc[:, :, n_s // 2 :] = torch.randn(2, 2, n_s - n_s // 2) * 0.16
    p_voc = t_voc.clone()
    p_voc[:, :, n_s // 2 :] *= 0.45  # dynamic mismatch in second half
    c_loss_1 = vocal_contour_loss(p_voc, t_voc, sr)
    c_loss_scaled = vocal_contour_loss(p_voc * 3.5, t_voc, sr)
    assert float(c_loss_1) > 0.10, f"Expected substantial contour loss, got {float(c_loss_1)}"
    assert abs(float(c_loss_1 - c_loss_scaled)) < 1e-5, f"vocal_contour_loss not gain-invariant: {c_loss_1} vs {c_loss_scaled}"

    # Verify phrase_step_db degrader runs cleanly & finite
    deg_step = DryVocalDegrader(sample_rate_hz=sr, profile="general", offset_span_db=9.5, phrase_step_db=4.0)
    v_deg = deg_step(v_base)
    assert v_deg.shape == v_base.shape and torch.isfinite(v_deg).all()

    # 4. Straight-Through Relu->Tanh BGM carver (ste_zero_cut=True): exact 0.0 forward when logit < 0, non-zero recovery grad
    m_small.train()
    exp0 = m_small.experts[0]
    with torch.no_grad():
        exp0.bgm_cut_head[-1].weight.zero_()
        exp0.bgm_cut_head[-1].bias.fill_(-0.5)
    feats = e_small.extract(v_base, b_base)
    _, _, _, c_train, _ = m_small.forward_all_experts(feats)
    assert float(c_train[:, 0].abs().max().item()) == 0.0, f"STE carver non-zero at bias=-0.5: {c_train[:, 0].abs().max()}"
    cut_tgt = torch.full_like(c_train[:, 0], 2.0)
    m_small.zero_grad(set_to_none=True)
    loss_ste = (c_train[:, 0] - cut_tgt).abs().mean()
    loss_ste.backward()
    b_grad = exp0.bgm_cut_head[-1].bias.grad
    assert b_grad is not None and float(b_grad.max().item()) < -1e-4, f"STE failed to pull negative bias upward: {b_grad}"

    # Also verify full backward through VoxGlueLoss.forward_moe delivers gradients to dyn_enc & rider_head
    crit = VoxGlueLoss(cfg_small.training.loss_weights, sample_rate_hz=sr)
    m_small.zero_grad(set_to_none=True)
    pi, r_all, e_all, c_all, g_all = m_small.forward_all_experts(feats)
    loss_moe, _ = crit.forward_moe(
        c_small, v_base, b_base, b_base + t_voc, t_voc, pi, r_all, e_all, c_all, g_all,
        is_true_stem=torch.tensor([1.0, 1.0]), bgm_cut_target_db=cut_tgt, tau=0.35, use_checkpoint=False,
    )
    loss_moe.backward()
    dyn_grad = sum(float(p.grad.abs().sum().item()) for p in m_small.dyn_enc.parameters() if p.grad is not None)
    assert dyn_grad > 1e-6, f"dyn_enc received zero gradient: {dyn_grad}"

    # 5. Full 500-frame v4.1 ONNX opset-17 export + runtime JSON + Singee manifest check
    model_full = build_voxglue_model(cfg_gen).eval()
    with tempfile.TemporaryDirectory(prefix="voxglue-v41-onnx-") as tmp:
        pack_dir = export_pack(model_full, cfg_gen, out_dir=tmp, fmt="onnx")
        rcfg = json.loads((pack_dir / "voxglue_config.json").read_text(encoding="utf-8"))
        assert rcfg["version"] == "0.4.1"
        assert rcfg["inputShape"] == [1, 500, 171]
        assert rcfg["preAnchorVocalLufs"] is True
        assert rcfg["preAnchorTargetDb"] == -1.5
        assert rcfg["expertDynamicsSkip"] is True
        assert rcfg["outputRanges"]["globalParams"][0]["range"] == [-6.5, 6.5]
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


def test_stratified_shard_block_sampler_zero_thrash() -> None:
    from voxglue.corpus_v3 import VoxGlueV3ShardDataset, _StratifiedShardBlockSampler, _float_to_i16

    # 10 synthetic shards across all 4 tiers with max_cached_shards=5 (< 10)
    specs = [
        ("true_stem", 1, 2),
        ("true_stem", 1, 2),
        ("studio_fx", 0, 2),
        ("studio_fx", 0, 2),
        ("pseudo_stereo", 0, 2),
        ("pseudo_stereo", 0, 2),
        ("pseudo_stereo", 0, 2),
        ("pseudo_mono", 0, 1),
        ("pseudo_mono", 0, 1),
        ("pseudo_mono", 0, 1),
    ]
    n_s = 2048
    with tempfile.TemporaryDirectory(prefix="voxglue-block-sampler-") as tmp:
        paths: list[Path] = []
        for si, (tier, is_t, voc_ch) in enumerate(specs):
            wins = []
            for wi in range(4):
                v = torch.randn(voc_ch, n_s) * 0.1
                b = torch.randn(2, n_s) * 0.1
                m = (v.expand(2, -1) if voc_ch == 1 else v) + b
                w = {
                    "track_uid": f"{tier}/s{si}_w{wi}",
                    "is_true_stem": is_t,
                    "source_tier": tier,
                    "mix_i16": _float_to_i16(m),
                    "bgm_i16": _float_to_i16(b),
                    "voc_clean_i16": _float_to_i16(v),
                    "voc_df3_i16": _float_to_i16(v.mean(dim=0)),
                }
                wins.append(w)
            sp = Path(tmp) / f"shard_{si:04d}.pt"
            torch.save({"windows": wins, "shard_idx": si}, sp)
            paths.append(sp)

        ds = VoxGlueV3ShardDataset(
            paths,
            vocal_profile="general",
            target_samples=1024,
            max_cached_shards=5,
            defer_varispeed_to_device=True,
        )
        assert ds.tier_counts() == {"true_stem": 8, "studio_fx": 8, "pseudo_stereo": 12, "pseudo_mono": 12}

        sampler = ds.build_weighted_sampler(num_samples=240)
        assert isinstance(sampler, _StratifiedShardBlockSampler)

        # Count cache misses across a full 240-sample epoch
        misses = 0
        orig_get = ds._get_shard

        def _counting_get(shard_i: int):
            nonlocal misses
            if shard_i not in ds._cache:
                misses += 1
            return orig_get(shard_i)

        ds._get_shard = _counting_get  # type: ignore[method-assign]
        drawn = list(sampler)
        assert len(drawn) == 240
        for idx in drawn:
            _ = ds[idx]

        # Every shard should load at most once per epoch (<= 10 misses vs ~120 under naive global random order)
        assert misses <= 10, f"Stratified block sampler thrashed cache: misses={misses} (expected <= 10)"

        # Verify all 4 tiers appear in both the first half and second half of the epoch
        half1_tiers = {ds.index[i][3] for i in drawn[:120]}
        half2_tiers = {ds.index[i][3] for i in drawn[120:]}
        assert half1_tiers == {0, 1, 2, 3}, f"First half missing tiers: {half1_tiers}"
        assert half2_tiers == {0, 1, 2, 3}, f"Second half missing tiers: {half2_tiers}"

        # Verify in-memory compaction: drops unused voc_df3_i16 and redundant pseudo_stereo mix_i16
        # while reconstructing pseudo_stereo mix_stereo within <= 2 int16 LSBs and keeping true_stem/studio_fx mix_i16 intact
        ds_all = VoxGlueV3ShardDataset(
            paths,
            vocal_profile="general",
            target_samples=1024,
            max_cached_shards=10,
            defer_varispeed_to_device=True,
        )
        assert "mix_i16" in ds_all._cache[0][0] and "voc_df3_i16" not in ds_all._cache[0][0]  # true_stem
        assert "mix_i16" in ds_all._cache[2][0] and "voc_df3_i16" not in ds_all._cache[2][0]  # studio_fx
        assert "mix_i16" not in ds_all._cache[4][0] and "voc_df3_i16" not in ds_all._cache[4][0]  # pseudo_stereo
        orig_pst_mix = torch.load(paths[4], map_location="cpu", weights_only=False)["windows"][0]["mix_i16"]
        pst_idx = next(i for i, (si, wi, _, _) in enumerate(ds_all.index) if si == 4 and wi == 0)
        recon_pst_mix = ds_all[pst_idx]["mix_stereo"]
        max_lsb = int((recon_pst_mix.to(torch.int32) - orig_pst_mix.to(torch.int32)).abs().max().item())
        assert max_lsb <= 2, f"pseudo_stereo mix_i16 reconstruction drift: {max_lsb} LSB"


def test_v4_2_masking_skip_voiced_rider_softplus_cut_and_stage2() -> None:
    import torch.nn.functional as F

    root = Path(__file__).resolve().parents[1]
    cfg_gen = VoxGlueConfig.from_yaml(root / "configs" / "voxglue_v4_2_general.yaml")
    cfg_df3 = VoxGlueConfig.from_yaml(root / "configs" / "voxglue_v4_2_dfnet3.yaml")

    assert cfg_gen.version == "0.4.2" and cfg_df3.version == "0.4.2"
    assert cfg_gen.model.global_masking_skip is True and cfg_df3.model.global_masking_skip is True
    assert cfg_gen.model.voiced_gated_rider is True and cfg_df3.model.voiced_gated_rider is True
    assert cfg_gen.model.softplus_bgm_carver is True and cfg_df3.model.softplus_bgm_carver is True
    assert cfg_gen.training.stage2_repeats_per_epoch == 2 and cfg_df3.training.stage2_repeats_per_epoch == 2
    assert cfg_gen.training.true_stem_ratio == 0.30 and cfg_gen.training.studio_fx_ratio == 0.20
    assert cfg_df3.training.true_stem_ratio == 0.35 and cfg_df3.training.studio_fx_ratio == 0.13

    model_full = build_voxglue_model(cfg_gen)
    n_params = sum(p.numel() for p in model_full.parameters())
    assert 8_800_000 <= n_params <= 9_400_000, f"Unexpected v4.2 param count: {n_params:,}"
    assert model_full.router[0].in_features == cfg_gen.model.d_model * 6 + 16
    assert model_full.experts[0].global_head[0].in_features == cfg_gen.model.d_model * 2 + 64

    # Compact 1.0s audio + model (dropout=0 for train/eval equality check)
    cfg_s = VoxGlueConfig.from_dict(cfg_gen.to_dict())
    cfg_s.audio.window_frames = 50
    cfg_s.audio.vocal_eq_pool_factor = 10
    cfg_s.model.dropout = 0.0
    sr = cfg_s.audio.sample_rate_hz
    n_s = cfg_s.audio.window_samples
    ext = VoxGlueFeatureExtractor(cfg_s.audio)
    m_s = build_voxglue_model(cfg_s)
    console = DiffVoxConsole(cfg_s, reverb_ir_sec=0.35)
    crit = VoxGlueLoss(cfg_s.training.loss_weights, sample_rate_hz=sr)

    torch.manual_seed(20261227)
    t = torch.arange(n_s, dtype=torch.float32) / float(sr)
    v_base = 0.12 * torch.sin(2.0 * 3.14159265 * 220.0 * t).unsqueeze(0).expand(2, -1).clone()
    v_base[:, n_s // 2 :] = 0.0  # Second half strictly silent (-80 dBFS)
    b_base = torch.randn(2, 2, n_s) * 0.06
    t_voc = v_base.unsqueeze(1).expand(-1, 2, -1) * 1.15
    feats = ext.extract(v_base, b_base)
    assert feats.shape == (2, 50, 171)

    # 1. Exact train/eval equivalence on softplus_bgm_carver (zero STE mismatch)
    m_s.train()
    r_tr, e_tr, c_tr, g_tr = m_s(feats)
    m_s.eval()
    r_ev, e_ev, c_ev, g_ev = m_s(feats)
    assert torch.allclose(r_tr, r_ev, atol=1e-6)
    assert torch.allclose(e_tr, e_ev, atol=1e-6)
    assert torch.allclose(c_tr, c_ev, atol=1e-6)
    assert torch.allclose(g_tr, g_ev, atol=1e-6)

    # 2. Voiced-gated zero-mean rider_db: strictly 0.0 on silent tail frames
    # Frames [30..49] are well inside the silent half beyond the 9-frame pooling kernel
    assert float(r_ev[:, 30:, :].abs().max().item()) < 1e-6, (
        f"Silent tail rider_db not zero: {float(r_ev[:, 30:, :].abs().max().item())}"
    )
    assert float(r_ev[:, :20, :].abs().max().item()) > 1e-4, "Active frames produced zero rider_db"

    # Recompute exact v_gate to verify weighted zero-mean property
    v_raw = feats[:, :, :71]
    e_gate = torch.sigmoid((v_raw[:, :, 64:65] + 1.15) * 6.0)
    rel_gate = torch.sigmoid((v_raw[:, :, 70:71] + 0.68) * 8.0)
    raw_gate = e_gate * rel_gate * (0.20 + 0.80 * v_raw[:, :, 67:68].clamp(0.0, 1.0))
    sm_gate = F.avg_pool1d(raw_gate.transpose(1, 2), kernel_size=9, stride=1, padding=4).transpose(1, 2)
    v_gate = (F.relu(sm_gate - 0.03) * (1.0 / 0.97)).clamp(0.0, 1.0)
    w_mean = ((r_ev * v_gate).sum(dim=1) / v_gate.sum(dim=1).clamp_min(1e-3)).abs().max().item()
    assert w_mean < 1e-4, f"Voiced-gated rider_db weighted mean drift: {w_mean}"

    # 3. Non-zero gradients into 64-dim global_head skip, 16-dim router mask_ctx, rider_head, bgm_cut_head
    # Use 55% zero target frames to verify asymmetric Huber wakes up bgm_mid_cut_db
    m_s.train()
    cut_tgt = torch.zeros(2, 50, 8)
    cut_tgt[:, :22, :] = 2.2  # 44% positive, 56% zero
    pi, r_all, e_all, c_all, g_all = m_s.forward_all_experts(feats)
    loss_moe, _ = crit.forward_moe(
        console,
        v_base,
        b_base,
        b_base + t_voc,
        t_voc,
        pi,
        r_all,
        e_all,
        c_all,
        g_all,
        is_true_stem=torch.tensor([1.0, 1.0]),
        bgm_cut_target_db=cut_tgt,
        tau=0.35,
        use_checkpoint=False,
    )
    assert torch.isfinite(loss_moe)
    m_s.zero_grad(set_to_none=True)
    loss_moe.backward()

    g_skip_grad = float(m_s.experts[0].global_head[0].weight.grad[:, 512:].abs().sum().item())
    r_ctx_grad = float(m_s.router[0].weight.grad[:, 1536:].abs().sum().item())
    cut_b_grad = m_s.experts[0].bgm_cut_head[-1].bias.grad
    assert g_skip_grad > 1e-6, f"64-dim global_head skip received zero grad: {g_skip_grad}"
    assert r_ctx_grad > 1e-6, f"16-dim router mask_ctx received zero grad: {r_ctx_grad}"
    assert cut_b_grad is not None and float(cut_b_grad.mean().item()) < -1e-4, (
        f"Asymmetric Huber failed to pull bgm_cut_head upward under 56% zeros: {cut_b_grad}"
    )

    # 4. Verify 1-step optimizer sanity on synthetic bgm_cut_huber pulls cut > 0.5 dB under 55% zeros
    cut_param = torch.nn.Parameter(torch.full((1, 50, 8), -0.80))
    opt = torch.optim.Adam([cut_param], lr=0.15)
    t_55 = torch.zeros(1, 50, 8)
    t_55[:, :22, :] = 2.5
    w_55 = torch.where(t_55 > 0.05, torch.full_like(t_55, 3.0), torch.ones_like(t_55))
    for _ in range(40):
        opt.zero_grad()
        sp = F.softplus(cut_param * 3.0) * (1.0 / 3.0)
        pred_c = 4.5 * torch.tanh(sp / 4.5)
        l_c = (F.smooth_l1_loss(pred_c, t_55, beta=0.25, reduction="none") * w_55).mean()
        l_c.backward()
        opt.step()
    with torch.no_grad():
        final_c = 4.5 * torch.tanh((F.softplus(cut_param * 3.0) * (1.0 / 3.0)) / 4.5)
    assert float(final_c.mean().item()) > 0.5, f"softplus+Huber collapsed: mean={float(final_c.mean())}"

    # 5. Full 500-frame ONNX opset-17 export + runtime JSON + Singee manifest check
    model_full.eval()
    with tempfile.TemporaryDirectory(prefix="voxglue-v42-onnx-") as tmp:
        pack_dir = export_pack(model_full, cfg_gen, out_dir=tmp, fmt="onnx")
        rcfg = json.loads((pack_dir / "voxglue_config.json").read_text(encoding="utf-8"))
        assert rcfg["version"] == "0.4.2"
        assert rcfg["inputShape"] == [1, 500, 171]
        assert rcfg["globalMaskingSkip"] is True
        assert rcfg["voicedGatedRider"] is True
        assert rcfg["softplusBgmCarver"] is True
        assert rcfg["preAnchorVocalLufs"] is True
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

    # 6. Backward compatibility: load existing local v4.1 checkpoint if present
    v41_ckpt_path = root / ".runtime" / "v4_1" / "general_v4_1_best.pt"
    if v41_ckpt_path.is_file():
        cfg_v41 = VoxGlueConfig.from_yaml(root / "configs" / "voxglue_v4_1_general.yaml")
        m_v41 = build_voxglue_model(cfg_v41)
        ck = torch.load(v41_ckpt_path, map_location="cpu", weights_only=False)
        m_v41.load_state_dict(ck["model_state_dict"], strict=True)


def test_v4_3_invariance_lpf_blackman_deesser_masked_cut_and_export() -> None:
    import math
    from voxglue.degradation import apply_bgm_mid_masking_aug

    root = Path(__file__).resolve().parents[1]
    cfg_42g = VoxGlueConfig.from_yaml(root / "configs" / "voxglue_v4_2_general.yaml")
    cfg_42d = VoxGlueConfig.from_yaml(root / "configs" / "voxglue_v4_2_dfnet3.yaml")
    cfg_43g = VoxGlueConfig.from_yaml(root / "configs" / "voxglue_v4_3_general.yaml")
    cfg_43d = VoxGlueConfig.from_yaml(root / "configs" / "voxglue_v4_3_dfnet3.yaml")

    # 1. Exact canonical Issue #8 evaluation ruler preserved verbatim
    for c42, c43 in ((cfg_42g, cfg_43g), (cfg_42d, cfg_43d)):
        assert c43.version == "0.4.3"
        assert c43.audio.active_v_p90 is True
        assert c43.model.voiced_masking_ctx is True
        assert c43.model.smooth_output_lpf is True
        assert c43.model.console_v43 is True
        assert c43.model.bgm_cut_init_bias == -0.15
        assert c43.training.bgm_mask_linear_only is True
        assert c43.training.lr == 6.0e-5
        assert c43.training.epochs == 12
        assert c43.training.stage2_true_stem_epochs == 10
        assert c43.training.stage2_repeats_per_epoch == 4
        assert c43.training.stage2_replay_ratio == 0.25
        assert c43.training.stage2_lr_scale == 0.22
        assert c43.training.ema_decay == 0.995
        for k in (
            "mix_stft",
            "mid_side_stft",
            "vocal_stft",
            "vocal_loudness",
            "stereo_space_env",
            "loudness",
            "smoothness",
            "perceptual_floor_db",
            "curvature_smoothness",
        ):
            assert getattr(c43.training.loss_weights, k) == getattr(c42.training.loss_weights, k), (
                f"Canonical eval weight drifted for {k}: {getattr(c43.training.loss_weights, k)} vs {getattr(c42.training.loss_weights, k)}"
            )

    # 2. strict=True warm-init compatibility with v4.2_full checkpoints (0 new state_dict keys)
    m_42 = build_voxglue_model(cfg_42g)
    m_43 = build_voxglue_model(cfg_43g)
    assert set(m_42.state_dict().keys()) == set(m_43.state_dict().keys())
    m_43.load_state_dict(m_42.state_dict(), strict=True)
    for cname, cyaml in (
        ("general_best.pt", cfg_43g),
        ("dfnet3_best.pt", cfg_43d),
    ):
        ck_path = root / ".runtime" / "v4_2_full" / cname
        if ck_path.is_file():
            m_ck = build_voxglue_model(cyaml)
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            m_ck.load_state_dict(ck["model_state_dict"], strict=True)

    # 3. active_v_p90 immunity to silent padding and scale invariance across ±20 dB
    cfg_a = VoxGlueConfig.from_dict(cfg_43g.to_dict())
    cfg_a.audio.window_frames = 100
    ext_43 = VoxGlueFeatureExtractor(cfg_a.audio)
    sr = cfg_a.audio.sample_rate_hz
    n_s = cfg_a.audio.window_samples
    t = torch.arange(n_s, dtype=torch.float32) / float(sr)
    v_act = (0.12 * torch.sin(2.0 * math.pi * 240.0 * t)).unsqueeze(0)
    v_half_sil = v_act.clone()
    v_half_sil[:, n_s // 2 :] = 0.0
    b_st = torch.randn(1, 2, n_s) * 0.04
    f_ref = ext_43.extract(v_half_sil, b_st)
    f_lo = ext_43.extract(v_half_sil * (10.0 ** (-20.0 / 20.0)), b_st)
    f_hi = ext_43.extract(v_half_sil * (10.0 ** (12.0 / 20.0)), b_st)
    # v_p90 (idx 69) stays near active level despite 50% silence; v_rel (idx 70) is scale invariant on active frames
    vp90_diff = float((f_ref[0, :40, 69] - f_hi[0, :40, 69]).abs().max().item())
    assert abs(vp90_diff - (12.0 / 25.0)) < 0.02, f"active_v_p90 did not track +12 dB shift: {vp90_diff}"
    vrel_err_lo = float((f_ref[0, :40, 70] - f_lo[0, :40, 70]).abs().max().item())
    vrel_err_hi = float((f_ref[0, :40, 70] - f_hi[0, :40, 70]).abs().max().item())
    assert vrel_err_lo < 0.02 and vrel_err_hi < 0.02, f"v_rel not scale invariant: {vrel_err_lo}, {vrel_err_hi}"

    # 4. console_v43 Blackman-sinc De-Esser: vowel bypass + sibilant tuck + ±30 dB scale invariance
    console_43 = DiffVoxConsole(cfg_a, reverb_ir_sec=0.25)
    t_d = torch.arange(sr // 2, dtype=torch.float32) / float(sr)
    vowel = (0.10 * torch.sin(2.0 * math.pi * 1000.0 * t_d)).unsqueeze(0)
    vowel_out = console_43._apply_deesser(vowel)
    vowel_diff_db = abs(
        20.0 * math.log10(float(vowel_out.square().mean().sqrt()) / float(vowel.square().mean().sqrt()))
    )
    assert vowel_diff_db < 0.1, f"1 kHz vowel perturbed by v4.3 de-esser: {vowel_diff_db:.4f} dB"

    sib = (0.10 * torch.sin(2.0 * math.pi * 7500.0 * t_d)).unsqueeze(0)
    sib_out = console_43._apply_deesser(sib)
    sib_att_db = 20.0 * math.log10(float(sib.square().mean().sqrt()) / float(sib_out.square().mean().sqrt()))
    assert sib_att_db > 1.5, f"7.5 kHz sibilant not attenuated enough: {sib_att_db:.2f} dB"

    # Scale invariance across -24 dB .. +6 dB (30 dB span)
    g_lo = 10.0 ** (-24.0 / 20.0)
    g_hi = 10.0 ** (6.0 / 20.0)
    out_lo = console_43._apply_deesser(sib * g_lo) / g_lo
    out_hi = console_43._apply_deesser(sib * g_hi) / g_hi
    assert torch.allclose(out_lo, out_hi, atol=2e-3), (
        f"v4.3 de-esser not scale invariant: max diff={(out_lo - out_hi).abs().max().item():.5f}"
    )

    # 5. Activity-gated compressor makeup: padding with silence keeps active gain unchanged
    burst = (0.35 * torch.sin(2.0 * math.pi * 300.0 * t_d)).unsqueeze(0)
    burst_padded = torch.cat([burst, torch.zeros_like(burst)], dim=-1)
    th = torch.tensor([-24.0])
    ra = torch.tensor([4.0])
    at = torch.tensor([5.0])
    re = torch.tensor([80.0])
    c_short, _ = console_43._apply_compressor(burst, th, ra, at, re)
    c_long, _ = console_43._apply_compressor(burst_padded, th, ra, at, re)
    rms_short = float(c_short[:, sr // 8 :].square().mean().sqrt())
    rms_long = float(c_long[:, sr // 8 : sr // 2].square().mean().sqrt())
    makeup_drift_db = abs(20.0 * math.log10(max(rms_short, 1e-6) / max(rms_long, 1e-6)))
    cfg_leg = VoxGlueConfig.from_dict(cfg_a.to_dict())
    cfg_leg.model.console_v43 = False
    console_leg = DiffVoxConsole(cfg_leg, reverb_ir_sec=0.25)
    ls_short, _ = console_leg._apply_compressor(burst, th, ra, at, re)
    ls_long, _ = console_leg._apply_compressor(burst_padded, th, ra, at, re)
    leg_drift_db = abs(
        20.0
        * math.log10(
            max(float(ls_short[:, sr // 8 :].square().mean().sqrt()), 1e-6)
            / max(float(ls_long[:, sr // 8 : sr // 2].square().mean().sqrt()), 1e-6)
        )
    )
    assert makeup_drift_db < 0.6 and makeup_drift_db < leg_drift_db * 0.4, (
        f"Activity-gated makeup drifted too much: v4.3={makeup_drift_db:.3f} dB vs legacy={leg_drift_db:.3f} dB"
    )

    # 6. smooth_output_lpf: silent tail == 0, weighted zero mean, reduced curvature
    cfg_nolpf = VoxGlueConfig.from_dict(cfg_43g.to_dict())
    cfg_nolpf.audio.window_frames = 50
    cfg_nolpf.audio.vocal_eq_pool_factor = 10
    cfg_nolpf.model.dropout = 0.0
    cfg_nolpf.model.smooth_output_lpf = False
    cfg_lpf = VoxGlueConfig.from_dict(cfg_nolpf.to_dict())
    cfg_lpf.model.smooth_output_lpf = True

    m_nolpf = build_voxglue_model(cfg_nolpf).eval()
    m_lpf = build_voxglue_model(cfg_lpf).eval()
    m_lpf.load_state_dict(m_nolpf.state_dict(), strict=True)
    ext_s = VoxGlueFeatureExtractor(cfg_lpf.audio)
    n_sm = cfg_lpf.audio.window_samples
    ts = torch.arange(n_sm, dtype=torch.float32) / float(sr)
    vs = (0.12 * torch.sin(2.0 * math.pi * 220.0 * ts)).unsqueeze(0).expand(2, -1).clone()
    vs[:, n_sm // 2 :] = 0.0
    bs = torch.randn(2, 2, n_sm) * 0.05
    fs = ext_s.extract(vs, bs)
    r_no, _, c_no, _ = m_nolpf(fs)
    r_lp, _, c_lp, _ = m_lpf(fs)
    assert float(r_lp[:, 30:, :].abs().max().item()) < 1e-6
    curv_no = float(torch.diff(r_no, n=2, dim=1).abs().mean().item())
    curv_lp = float(torch.diff(r_lp, n=2, dim=1).abs().mean().item())
    assert curv_lp <= curv_no + 1e-6, f"LPF increased rider curvature: {curv_lp} vs {curv_no}"
    assert float(c_lp.min().item()) >= -1e-6

    # 7. linear_eq_only masking aug + masked bgm_cut_aux + ERB/modulation aux gradients
    bgm_aug, syn_tgt = apply_bgm_mid_masking_aug(
        bs, vs, console_43, max_boost_db=2.5, prob=1.0, return_target=True, linear_eq_only=True
    )
    assert float(syn_tgt.max().item()) > 0.5
    m_lpf.train()
    crit_43 = VoxGlueLoss(cfg_lpf.training.loss_weights, sample_rate_hz=sr)
    pi, r_all, e_all, c_all, g_all = m_lpf.forward_all_experts(fs)
    # Item 0 has zero syn_tgt (real un-augmented mix); item 1 has positive syn_tgt
    cut_tgt_mix = syn_tgt.clone()
    cut_tgt_mix[0].zero_()
    loss_43, _ = crit_43.forward_moe(
        console_43,
        vs,
        bgm_aug,
        bs + vs.unsqueeze(1),
        vs.unsqueeze(1).expand(-1, 2, -1),
        pi,
        r_all,
        e_all,
        c_all,
        g_all,
        is_true_stem=torch.tensor([1.0, 1.0]),
        bgm_cut_target_db=cut_tgt_mix,
        tau=0.25,
        use_checkpoint=False,
    )
    assert torch.isfinite(loss_43)
    m_lpf.zero_grad(set_to_none=True)
    loss_43.backward()
    assert m_lpf.experts[0].bgm_cut_head[-1].bias.grad is not None
    assert float(m_lpf.experts[0].bgm_cut_head[-1].bias.grad.abs().sum().item()) > 1e-6

    # 8. Full 500-frame ONNX opset-17 export + v4.3 runtime JSON flags + Singee manifest check
    m_43.eval()
    with tempfile.TemporaryDirectory(prefix="voxglue-v43-onnx-") as tmp:
        pack_dir = export_pack(m_43, cfg_43g, out_dir=tmp, fmt="onnx")
        rcfg = json.loads((pack_dir / "voxglue_config.json").read_text(encoding="utf-8"))
        assert rcfg["version"] == "0.4.3"
        assert rcfg["inputShape"] == [1, 500, 171]
        assert rcfg["activeVP90"] is True
        assert rcfg["voicedMaskingCtx"] is True
        assert rcfg["smoothOutputLpf"] is True
        assert rcfg["consoleV43"] is True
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

    # 9. Stage-2 build_stage2_indices zero-thrashing guarantee (max_cached_shards=5 < 10 shards)
    from voxglue.corpus_v3 import VoxGlueV3ShardDataset, _float_to_i16

    with tempfile.TemporaryDirectory(prefix="voxglue-s2-block-") as tmp_s2:
        paths_s2: list[Path] = []
        for si in range(10):
            is_t = 1 if si < 4 else 0
            tier = "true_stem" if is_t == 1 else "pseudo_stereo"
            wins = []
            for wi in range(4):
                v = torch.randn(2, 1024) * 0.1
                b = torch.randn(2, 1024) * 0.1
                wins.append({
                    "track_uid": f"{tier}/s{si}_w{wi}",
                    "is_true_stem": is_t,
                    "source_tier": tier,
                    "mix_i16": _float_to_i16(v + b),
                    "bgm_i16": _float_to_i16(b),
                    "voc_clean_i16": _float_to_i16(v),
                    "voc_df3_i16": _float_to_i16(v.mean(dim=0)),
                })
            sp = Path(tmp_s2) / f"shard_{si:04d}.pt"
            torch.save({"windows": wins, "shard_idx": si}, sp)
            paths_s2.append(sp)
        ds_s2 = VoxGlueV3ShardDataset(
            paths_s2,
            vocal_profile="general",
            target_samples=512,
            max_cached_shards=5,
            defer_varispeed_to_device=True,
        )
        s2_idxs = ds_s2.build_stage2_indices(repeats=2, replay_ratio=0.25, true_stem_ratio=0.50, studio_fx_ratio=0.20)
        assert len(s2_idxs) > 32
        misses = 0
        orig_get = ds_s2._get_shard

        def _count_get(shard_i: int):
            nonlocal misses
            if shard_i not in ds_s2._cache:
                misses += 1
            return orig_get(shard_i)

        ds_s2._get_shard = _count_get  # type: ignore[method-assign]
        for idx in s2_idxs:
            _ = ds_s2[idx]
        assert misses <= 10, f"Stage-2 build_stage2_indices thrashed LRU cache: misses={misses} (expected <= 10)"


def test_v5_nonlinear_console_time_varying_router_and_coreai_onnx_export() -> None:
    """Verifies Console v5 nonlinear modules (±12 dB scale covariance + >3 kHz harmonics),
    VoxGlueFactoredMoENet (time-varying soft routing + Dyn ⊥ Space orthogonal decoupling + v4 warm transfer),
    gradient flow, ONNX opset-17 export, and Apple 27 CoreAI `.aimodel` export."""
    import math
    import tempfile
    from pathlib import Path

    from voxglue.config import VoxGlueConfig
    from voxglue.dsp import DiffVoxConsole
    from voxglue.export import export_pack
    from voxglue.losses import VoxGlueLoss
    from voxglue.model import build_voxglue_model, decode_global_params
    from voxglue.model_v5 import VoxGlueFactoredMoENet, load_v4_into_v5

    torch.manual_seed(20261228)
    repo_root = Path(__file__).resolve().parents[1]
    cfg_v4 = VoxGlueConfig.from_yaml(repo_root / "configs" / "voxglue_v4_3_general.yaml")
    cfg_v5 = VoxGlueConfig.from_yaml(repo_root / "configs" / "voxglue_v5_general.yaml")
    cfg_v5_df = VoxGlueConfig.from_yaml(repo_root / "configs" / "voxglue_v5_dfnet3.yaml")
    assert cfg_v5.model.arch == "v5_factored_moe"
    assert cfg_v5.model.console_version == 5
    assert cfg_v5.model.num_global_params == 13
    assert cfg_v5_df.model.num_space_experts == 4

    # 1. Console v5 nonlinear physical modules: exact identity at neutral + ±12 dB scale covariance + >3 kHz harmonics
    console = DiffVoxConsole(cfg_v5, reverb_ir_sec=0.5).eval()
    sr = 48_000
    n_samples = 48_000  # 1.0 s
    t = torch.arange(n_samples, dtype=torch.float32) / float(sr)
    # Bandlimited 2.0 kHz + 3.2 kHz bursty vocal proxy
    env = (0.2 + 0.8 * torch.sin(2.0 * math.pi * 2.5 * t).clamp_min(0.0)).pow(2.0)
    x = env * (0.18 * torch.sin(2.0 * math.pi * 1200.0 * t) + 0.08 * torch.sin(2.0 * math.pi * 3200.0 * t))
    x_batch = x.unsqueeze(0)

    # Exact identity when drive=0 / punch=0
    y_ex0 = console._apply_harmonic_exciter(x_batch, torch.tensor([0.0]))
    y_tr0 = console._apply_transient_shaper(x_batch, torch.tensor([0.0]))
    assert torch.allclose(y_ex0, x_batch, atol=1e-6)
    assert torch.allclose(y_tr0, x_batch, atol=1e-6)

    # High-frequency harmonic synthesis (> 5 kHz created from 3.2 kHz carrier -> 6.4 kHz 2nd & 9.6 kHz 3rd harmonic)
    y_ex = console._apply_harmonic_exciter(x_batch, torch.tensor([0.45]))
    spec_in = torch.fft.rfft(x_batch[0]).abs()
    spec_out = torch.fft.rfft(y_ex[0]).abs()
    freqs = torch.fft.rfftfreq(n_samples, d=1.0 / sr)
    hi_band = (freqs >= 5800.0) & (freqs <= 10200.0)
    lo_band = freqs <= 1800.0
    assert spec_out[hi_band].mean().item() > spec_in[hi_band].mean().item() * 5.0 + 1e-3
    assert torch.allclose(spec_out[lo_band], spec_in[lo_band], rtol=1e-2, atol=1e-1)

    # Exact ±12 dB scale covariance for both nonlinear modules
    scale = 10.0 ** (12.0 / 20.0)
    y_ex_scaled = console._apply_harmonic_exciter(x_batch * scale, torch.tensor([0.45]))
    rel_err_ex = (y_ex_scaled / scale - y_ex).abs().max().item() / (y_ex.abs().max().item() + 1e-8)
    assert rel_err_ex < 1e-4, f"Exciter broke scale covariance: rel_err={rel_err_ex}"

    y_tr = console._apply_transient_shaper(x_batch, torch.tensor([0.55]))
    y_tr_scaled = console._apply_transient_shaper(x_batch * scale, torch.tensor([0.55]))
    rel_err_tr = (y_tr_scaled / scale - y_tr).abs().max().item() / (y_tr.abs().max().item() + 1e-8)
    assert rel_err_tr < 1e-4, f"Transient shaper broke scale covariance: rel_err={rel_err_tr}"

    # 2. Warm transfer from v4.3 -> v5_factored_moe + forward/backward gradient flow
    cfg_v4_tiny = VoxGlueConfig.from_dict(cfg_v4.to_dict())
    cfg_v4_tiny.model.d_model = 64
    cfg_v4_tiny.model.n_heads = 4
    cfg_v4_tiny.model.n_blocks = 2
    cfg_v4_tiny.model.ffn_mult = 2
    cfg_v4_tiny.model.conv2d_channels = 8

    cfg_v5_tiny = VoxGlueConfig.from_dict(cfg_v5.to_dict())
    cfg_v5_tiny.model.d_model = 64
    cfg_v5_tiny.model.n_heads = 4
    cfg_v5_tiny.model.n_blocks = 2
    cfg_v5_tiny.model.ffn_mult = 2
    cfg_v5_tiny.model.conv2d_channels = 8

    m_v4 = build_voxglue_model(cfg_v4_tiny).eval()
    m_v5 = build_voxglue_model(cfg_v5_tiny)
    assert isinstance(m_v5, VoxGlueFactoredMoENet)

    feats = torch.randn(2, 500, 171) * 0.4
    # Give first half and second half distinct energy so time-varying router differs across time
    feats[:, 250:, :64] += 1.5

    # From-Scratch step-0 near-uniform routing across all 4 Dyn and 4 Space experts
    with torch.no_grad():
        _, _, _, _, init_aux = m_v5.forward_routed(feats, tau=0.60, min_resp=0.0)
        p_d0 = init_aux["pi_dyn_raw"].mean(dim=(0, 1))
        p_s0 = init_aux["pi_space_raw"].mean(dim=0)
        assert bool(((p_d0 >= 0.18) & (p_d0 <= 0.32)).all().item()), f"Non-uniform init Dyn routing: {p_d0.tolist()}"
        assert bool(((p_s0 >= 0.18) & (p_s0 <= 0.32)).all().item()), f"Non-uniform init Space routing: {p_s0.tolist()}"

    copied = load_v4_into_v5(m_v5, m_v4.state_dict())
    assert copied["copied_trunk"] > 20
    assert copied["copied_dyn"] > 40
    assert copied["copied_space"] > 20

    # Verify train_v3 CLI accepts --new-params-lr-mult alongside --init-weights for controlled warm-start
    from voxglue.train_v3 import build_arg_parser

    parsed = build_arg_parser().parse_args(
        [
            "--corpus-dir",
            "/tmp/corpus",
            "--save-dir",
            "/tmp/save",
            "--init-weights",
            "/tmp/v43_best.pt",
            "--lr",
            "1.25e-4",
            "--new-params-lr-mult",
            "2.0",
        ]
    )
    assert parsed.init_weights == "/tmp/v43_best.pt"
    assert abs(float(parsed.lr) - 1.25e-4) < 1e-12
    assert abs(float(parsed.new_params_lr_mult) - 2.0) < 1e-12

    # Artificially depress expert #1 logit to verify anti-dead-expert min_resp floor + log-barrier revival
    with torch.no_grad():
        m_v5.dyn_router_out.bias[1] = -5.0
    r_db, e_db, c_db, g_p, r_aux = m_v5.forward_routed(feats, tau=0.25, min_resp=0.06)
    assert r_db.shape == (2, 500, 1)
    assert e_db.shape == (2, 25, 12)
    assert c_db.shape == (2, 500, 8)
    assert g_p.shape == (2, 13)
    assert r_aux["pi_dyn_eq"].shape == (2, 25, 4)
    assert r_aux["pi_dyn_bar"].shape == (2, 4)
    assert r_aux["pi_space"].shape == (2, 4)
    # Mixing floor guarantees starved expert #1 still gets >= 0.06 routing weight
    assert float(r_aux["pi_dyn_eq"][:, :, 1].min().item()) >= 0.059
    # Time-varying router actually varies across phrase frames
    tv = (r_aux["pi_dyn_eq"][:, 1:, :] - r_aux["pi_dyn_eq"][:, :-1, :]).abs().sum(dim=-1).mean().item()
    assert tv > 1e-5, f"Expected non-zero time-varying routing variation, got tv={tv}"

    dec = decode_global_params(g_p, vocal_gain_max_db=cfg_v5_tiny.model.vocal_gain_max_db)
    assert "exciter_drive" in dec and "transient_punch" in dec and "deess_strength" in dec

    # Single-pass factored MoE loss + dead-expert revival gradient flow into starved expert & router
    criterion = VoxGlueLoss(cfg_v5_tiny.training.loss_weights, sample_rate_hz=sr)
    v_dry = x_batch.repeat(2, 1)
    b_st = torch.randn(2, 2, n_samples) * 0.05
    mix_tgt = v_dry.unsqueeze(1).repeat(1, 2, 1) + b_st
    v_tgt = v_dry.unsqueeze(1).repeat(1, 2, 1)
    loss, met = criterion.forward_factored_moe(
        console,
        v_dry,
        b_st,
        mix_tgt,
        v_tgt,
        r_db,
        e_db,
        c_db,
        g_p,
        r_aux,
        balance_weight=0.04,
        min_resp=0.08,
        tv_weight=0.015,
        entropy_weight=0.005,
        ortho_weight=0.05,
    )
    loss.backward()
    assert met["loss"] > 0.0 and met["dead_floor"] > 0.0 and "space_pi" in met and "dyn_tv" in met
    # Starved expert #1 must receive negative bias gradient (pushing bias[1] UP to revive!)
    assert m_v5.dyn_router_out.bias.grad is not None
    assert float(m_v5.dyn_router_out.bias.grad[1].item()) < -1e-3, (
        f"Expected negative reviving grad on starved expert #1 bias, got {m_v5.dyn_router_out.bias.grad[1].item()}"
    )
    for name_check in (
        "dyn_router_out.weight",
        "space_router.4.weight",
        "dyn_experts.0.phrase_rider_head.2.weight",
        "dyn_experts.1.vocal_eq_head.2.weight",
    ):
        p_obj = dict(m_v5.named_parameters())[name_check]
        assert p_obj.grad is not None and p_obj.grad.abs().sum().item() > 0.0, f"No grad on {name_check}"

    # 3. Export to ONNX opset-17 AND Apple 27 CoreAI `.aimodel` (if coreai_torch installed)
    m_v5.eval()
    with tempfile.TemporaryDirectory() as tmp:
        out_onnx = export_pack(m_v5, cfg_v5_tiny, out_dir=Path(tmp) / "onnx", fmt="onnx")
        assert (out_onnx / "model.onnx").is_file()
        cfg_json = json.loads((out_onnx / "voxglue_config.json").read_text(encoding="utf-8"))
        assert cfg_json["numGlobalParams"] == 13
        assert cfg_json["numSpaceExperts"] == 4
        assert len(cfg_json["outputRanges"]["globalParams"]) == 13

        try:
            import coreai_torch  # noqa: F401

            out_coreai = export_pack(m_v5, cfg_v5_tiny, out_dir=Path(tmp) / "coreai", fmt="aimodel")
            assert (out_coreai / "model.aimodel").exists()
        except ImportError:
            pass


def test_stage2_never_reloads_ep0_on_warm_start() -> None:
    """Regression guard: Stage 2 must reload trained best_stage1.pt (ep>=1), never untrained ep=0."""
    import math
    from voxglue.corpus_v3 import _float_to_i16
    from voxglue.model import build_voxglue_model
    from voxglue.train_v3 import build_arg_parser, run_v3_training

    torch.manual_seed(20261229)
    repo_root = Path(__file__).resolve().parents[1]
    cfg_v4 = VoxGlueConfig.from_yaml(repo_root / "configs" / "voxglue_v4_3_general.yaml")
    cfg_v5 = VoxGlueConfig.from_yaml(repo_root / "configs" / "voxglue_v5_general.yaml")

    for c in (cfg_v4, cfg_v5):
        c.audio.window_frames = 100
        c.audio.overlap_frames = 20
        c.model.d_model = 64
        c.model.n_heads = 4
        c.model.n_blocks = 2
        c.model.ffn_mult = 2
        c.model.conv2d_channels = 8
        c.training.batch_size = 2
        c.training.epochs = 1
        c.training.stage2_true_stem_epochs = 1
        c.training.stage2_repeats_per_epoch = 1
        c.training.stage2_replay_ratio = 0.0
        c.training.varispeed_semitones = 0.0
        c.training.bgm_mid_mask_aug_db = 0.0
        c.training.ema_decay = 0.995

    with tempfile.TemporaryDirectory(prefix="voxglue-s2-ep0-guard-") as tmp:
        tmp_p = Path(tmp)
        cfg_p = tmp_p / "tiny_v5.yaml"
        cfg_v5.to_yaml(cfg_p)

        m_v4 = build_voxglue_model(cfg_v4).eval()
        init_v4_p = tmp_p / "init_v4.pt"
        torch.save({"epoch": 16, "best_val_loss": 1.0, "model_state_dict": m_v4.state_dict()}, init_v4_p)

        corpus_dir = tmp_p / "corpus"
        (corpus_dir / "shards").mkdir(parents=True, exist_ok=True)
        n_win = cfg_v5.audio.window_samples + 4800
        t = torch.arange(n_win, dtype=torch.float32) / float(cfg_v5.audio.sample_rate_hz)
        v_clean = (0.12 * torch.sin(2.0 * math.pi * 220.0 * t)).unsqueeze(0).expand(2, -1).contiguous()
        b_st = (0.08 * torch.sin(2.0 * math.pi * 110.0 * t)).unsqueeze(0).expand(2, -1).contiguous()
        m_st = v_clean + b_st
        windows = [
            {
                "track_uid": f"musdb18hq/train/tiny_{i}",
                "is_true_stem": 1,
                "mix_i16": _float_to_i16(m_st),
                "bgm_i16": _float_to_i16(b_st),
                "voc_clean_i16": _float_to_i16(v_clean),
                "voc_df3_i16": _float_to_i16(v_clean[0]),
            }
            for i in range(2)
        ]
        torch.save({"windows": windows, "shard_idx": 0}, corpus_dir / "shards" / "shard_0000.pt")
        torch.save({"windows": windows, "shard_idx": 0}, corpus_dir / "val_gold_musdb18hq.pt")

        save_dir = tmp_p / "save"
        work_dir = tmp_p / "work"
        args = build_arg_parser().parse_args(
            [
                "--config",
                str(cfg_p),
                "--corpus-dir",
                str(corpus_dir),
                "--local-corpus-dir",
                str(tmp_p / "nvme_corpus"),
                "--save-dir",
                str(save_dir),
                "--local-work-dir",
                str(work_dir),
                "--init-weights",
                str(init_v4_p),
                "--lr",
                "1.25e-4",
                "--new-params-lr-mult",
                "2.0",
                "--max-draws-per-epoch",
                "2",
                "--device",
                "cpu",
                "--allow-cpu",
            ]
        )
        run_v3_training(args)

        best_s1_p = save_dir / "best_stage1.pt"
        best_p = save_dir / "best.pt"
        latest_p = work_dir / "latest.pt"
        assert best_s1_p.is_file(), "Missing best_stage1.pt synced to save_dir"
        assert best_p.is_file(), "Missing best.pt synced to save_dir"
        ck_s1 = torch.load(best_s1_p, map_location="cpu", weights_only=False)
        ck_best = torch.load(best_p, map_location="cpu", weights_only=False)
        ck_latest = torch.load(latest_p, map_location="cpu", weights_only=False)
        assert int(ck_s1["epoch"]) == 1, f"Expected Stage-1 best epoch == 1, got {ck_s1['epoch']}"
        assert int(ck_best["epoch"]) >= 1, f"best.pt must never be ep=0, got {ck_best['epoch']}"
        assert ck_latest.get("ep0_init_val_loss") is not None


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
    test_v3_shard_dataset_and_yaml_configs()
    print("[PASS] test_v3_shard_dataset_and_yaml_configs")
    test_roformer_two_window_prescreen_reuse_and_early_reject()
    print("[PASS] test_roformer_two_window_prescreen_reuse_and_early_reject")
    test_roformer_segmented_windows_bit_exact_ola_equivalence()
    print("[PASS] test_roformer_segmented_windows_bit_exact_ola_equivalence")
    test_v3_phase2_gpu_varispeed_and_shared_cache()
    print("[PASS] test_v3_phase2_gpu_varispeed_and_shared_cache")
    test_v3_1_zero_mean_rider_mid_mask_and_spatial_gate()
    print("[PASS] test_v3_1_zero_mean_rider_mid_mask_and_spatial_gate")
    test_v4_all_seven_issues_closed_loop()
    print("[PASS] test_v4_all_seven_issues_closed_loop")
    test_issue8_three_anchors_lufs_previews_and_level_invariance()
    print("[PASS] test_issue8_three_anchors_lufs_previews_and_level_invariance")
    test_corpus_v4_zero_approval_expansion_and_dedup()
    print("[PASS] test_corpus_v4_zero_approval_expansion_and_dedup")
    test_v4_1_pre_anchor_dynamics_skip_contour_and_ste_cut()
    print("[PASS] test_v4_1_pre_anchor_dynamics_skip_contour_and_ste_cut")
    test_stratified_shard_block_sampler_zero_thrash()
    print("[PASS] test_stratified_shard_block_sampler_zero_thrash")
    test_onnx_export_and_manifest_schema()
    print("[PASS] test_onnx_export_and_manifest_schema")
    test_v5_nonlinear_console_time_varying_router_and_coreai_onnx_export()
    print("[PASS] test_v5_nonlinear_console_time_varying_router_and_coreai_onnx_export")
    print("ALL VOXGLUE SMOKE TESTS PASSED")
