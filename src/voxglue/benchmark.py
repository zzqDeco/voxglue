# SPDX-License-Identifier: Apache-2.0
"""Standardized 3-tier Baseline Anchors, equal-LUFS previews, and reproducible evaluation (Issue #8).

Provides:
  1. Pure-PyTorch 48 kHz ITU-R BS.1770-4 K-weighted integrated LUFS & loudness matching.
  2. Three standardized mixing baseline anchors:
     - `raw_dry_sum` (`Anchor-Raw`): untreated `bgm_stereo + vocal_dry`
     - `blind_lufs_sum` (`Anchor-Blind-LUFS`): strictly blind VAD K-weighted static loudness balance
     - `oracle_gain_sum` (`Anchor-Oracle-Gain`): closed-form L2 oracle static vocal gain
       `g* = ||V_target||_2 / ||V_dry||_2` (zero EQ / compression / rider / reverb / carving)
  3. Extended automatic-mixing metrics: short-term Crest Factor error (dB), stereo Side/Mid width
     error (dB), integrated LUFS error (LU), and `±12 dB` input vocal Level-Invariance Curve.
  4. Equal-LUFS blind-listening WAV preview exporter (`*_dry_lufs_norm.wav`, etc.).
  5. Standalone `voxglue-eval` CLI for reproducible evaluation on `val_gold_musdb18hq.pt`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from voxglue.config import VoxGlueConfig
from voxglue.corpus_v3 import VoxGlueV3ShardDataset
from voxglue.degradation import DryVocalDegrader, apply_covariant_varispeed_batch
from voxglue.dsp import DiffVoxConsole
from voxglue.features import VoxGlueFeatureExtractor
from voxglue.losses import VoxGlueLoss
from voxglue.model import build_voxglue_model, decode_global_params

EPS = 1e-8
DEFAULT_VAL_SEED = 20261224
DEFAULT_BLIND_VOCAL_TO_BGM_DB = -1.5
DEFAULT_LEVEL_OFFSETS_DB: tuple[float, ...] = (-12.0, -9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0)

# Exact ITU-R BS.1770-4 48 kHz K-weighting biquad coefficients
_BS1770_STAGE1_B = (1.53512485958697, -2.69169618940638, 1.19839281085285)
_BS1770_STAGE1_A = (1.0, -1.69065929318241, 0.73248077421585)
_BS1770_STAGE2_B = (1.0, -2.0, 1.0)
_BS1770_STAGE2_A = (1.0, -1.99004745483398, 0.99007225036621)


def _bs1770_k_weight_response(n_fft: int, device: torch.device) -> torch.Tensor:
    """Evaluates exact causal BS.1770-4 48 kHz K-weighting transfer function H(e^{jw}) in float64."""
    freqs = torch.fft.rfftfreq(n_fft, d=1.0, device=device, dtype=torch.float64)
    w = 2.0 * math.pi * freqs
    z1 = torch.complex(torch.cos(w), -torch.sin(w))
    z2 = torch.complex(torch.cos(2.0 * w), -torch.sin(2.0 * w))

    b10, b11, b12 = _BS1770_STAGE1_B
    a10, a11, a12 = _BS1770_STAGE1_A
    h1 = (b10 + b11 * z1 + b12 * z2) / (a10 + a11 * z1 + a12 * z2)

    b20, b21, b22 = _BS1770_STAGE2_B
    a20, a21, a22 = _BS1770_STAGE2_A
    h2 = (b20 + b21 * z1 + b22 * z2) / (a20 + a21 * z1 + a22 * z2)
    return (h1 * h2).to(torch.complex64)


def k_weight_48k(x: torch.Tensor) -> torch.Tensor:
    """Applies exact causal ITU-R BS.1770-4 K-weighting along the last axis (`48 kHz`, zero-padded FFT)."""
    n_samples = int(x.shape[-1])
    if n_samples == 0:
        return x.float()
    # 4096-sample zero pad ensures RLB pole tail (r=0.995 -> r^4096 ~ 1.3e-9) has zero circular wrap
    pad = 4096
    n_fft = 1 << (n_samples + pad - 1).bit_length()
    h = _bs1770_k_weight_response(n_fft, x.device)
    x_f = x.float()
    spec = torch.fft.rfft(x_f, n=n_fft, dim=-1)
    y = torch.fft.irfft(spec * h, n=n_fft, dim=-1)
    return y[..., :n_samples]


def integrated_lufs_db(audio: torch.Tensor, sample_rate_hz: int = 48_000) -> torch.Tensor:
    """Computes ITU-R BS.1770-4 gated integrated loudness (LUFS).

    Supported shapes:
      - `(B, 2, N)` -> returns `(B,)`
      - `(B, 1, N)` -> duplicated to stereo `(L=R)`, returns `(B,)`
      - `(2, N)` -> single stereo clip, returns scalar `()`
      - `(1, N)` or `(N,)` -> single mono clip duplicated to stereo `(L=R)`, returns scalar `()`
    """
    if audio.ndim == 1:
        unbatched = True
        x = audio.float().view(1, 1, -1).expand(1, 2, -1)
    elif audio.ndim == 2:
        unbatched = True
        if audio.shape[0] == 2:
            x = audio.float().unsqueeze(0)
        elif audio.shape[0] == 1:
            x = audio.float().unsqueeze(0).expand(1, 2, -1)
        else:
            raise ValueError(
                f"2D input to integrated_lufs_db must be single clip (2, N) or (1, N); "
                f"for batched mono pass (B, 1, N). Got shape {tuple(audio.shape)}."
            )
    elif audio.ndim == 3:
        unbatched = False
        if audio.shape[1] == 2:
            x = audio.float()
        elif audio.shape[1] == 1:
            x = audio.float().expand(-1, 2, -1)
        else:
            raise ValueError(f"Expected 1 or 2 channels in 3D tensor, got shape {tuple(audio.shape)}.")
    else:
        raise ValueError(f"Unsupported tensor rank for integrated_lufs_db: {audio.ndim}")

    kw = k_weight_48k(x)  # (B, 2, N)
    bsz, _, n_samples = kw.shape
    block_len = max(1, int(round(0.400 * float(sample_rate_hz))))
    hop_len = max(1, int(round(0.100 * float(sample_rate_hz))))

    if n_samples < block_len:
        # Short clip fallback: single full-length block
        z = kw.square().mean(dim=-1).sum(dim=1, keepdim=True)  # (B, 1)
    else:
        # (B, 2, n_blocks, block_len) -> channel-summed block power (B, n_blocks)
        blocks = kw.unfold(dimension=-1, size=block_len, step=hop_len)
        z = blocks.square().mean(dim=-1).sum(dim=1)

    abs_thr = 10.0 ** ((-70.0 + 0.691) / 10.0)
    out = x.new_full((bsz,), -70.0, dtype=torch.float32)
    for i in range(bsz):
        zi = z[i]
        abs_mask = zi > abs_thr
        if not bool(abs_mask.any().item()):
            z_mean = zi.mean().clamp_min(1e-12)
            out[i] = (-0.691 + 10.0 * torch.log10(z_mean)).clamp_min(-70.0)
            continue
        z_abs = zi[abs_mask].mean().clamp_min(1e-12)
        gamma_r = -0.691 + 10.0 * torch.log10(z_abs) - 10.0
        rel_thr = torch.pow(10.0, (gamma_r + 0.691) / 10.0)
        rel_mask = abs_mask & (zi > rel_thr)
        z_final = zi[rel_mask].mean() if bool(rel_mask.any().item()) else z_abs
        out[i] = -0.691 + 10.0 * torch.log10(z_final.clamp_min(1e-12))

    return out[0] if unbatched else out


def match_integrated_lufs(
    stereo: torch.Tensor,
    target_lufs_db: float | torch.Tensor,
    sample_rate_hz: int = 48_000,
    max_gain_db: float = 24.0,
    peak_ceiling: float | None = 0.99,
) -> torch.Tensor:
    """Applies a single static gain to match ITU-R BS.1770-4 integrated LUFS to `target_lufs_db`."""
    unbatched = stereo.ndim == 2
    x = stereo.float().unsqueeze(0) if unbatched else stereo.float()
    src_lufs = integrated_lufs_db(x, sample_rate_hz=sample_rate_hz)  # (B,)
    if isinstance(target_lufs_db, torch.Tensor):
        tgt = target_lufs_db.to(device=x.device, dtype=torch.float32).reshape(-1)
        if tgt.numel() == 1 and x.shape[0] > 1:
            tgt = tgt.expand(x.shape[0])
    else:
        tgt = torch.full((x.shape[0],), float(target_lufs_db), device=x.device, dtype=torch.float32)

    gain_db = torch.where(
        src_lufs > -69.5,
        (tgt - src_lufs).clamp(-float(max_gain_db), float(max_gain_db)),
        torch.zeros_like(src_lufs),
    )
    gain_lin = torch.pow(10.0, gain_db / 20.0)
    scaled = x * gain_lin.view(-1, 1, 1)

    if peak_ceiling is not None and peak_ceiling > 0.0:
        peaks = scaled.abs().amax(dim=(1, 2)).clamp_min(EPS)
        att = torch.where(peaks > float(peak_ceiling), float(peak_ceiling) / peaks, torch.ones_like(peaks))
        scaled = scaled * att.view(-1, 1, 1)

    return scaled[0] if unbatched else scaled


@torch.no_grad()
def apply_vocal_pre_anchor(
    vocal_dry: torch.Tensor,
    bgm_stereo: torch.Tensor,
    sample_rate_hz: int = 48_000,
    target_db: float = DEFAULT_BLIND_VOCAL_TO_BGM_DB,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly blind K-weighted active-RMS vocal pre-anchoring (shared by Anchor-Blind-LUFS & v4.1).

    Accepts either batched `(B, N)` + `(B, 2, N)` or single-track `(N,)` + `(2, N)`.
    Uses purely relative frame-energy quantiles so multiplying `vocal_dry` by any constant `c > 0`
    leaves the active VAD mask invariant and yields bit-identical anchored output within `±30 dB`.
    """
    unbatched = vocal_dry.ndim == 1
    v_dry = vocal_dry.float().unsqueeze(0) if unbatched else vocal_dry.float()
    b_st = bgm_stereo.float().unsqueeze(0) if bgm_stereo.ndim == 2 else bgm_stereo.float()
    bsz, n_samples = v_dry.shape

    v_kw = k_weight_48k(v_dry)
    b_kw = k_weight_48k(b_st)
    frame_len = max(1, int(round(0.020 * float(sample_rate_hz))))
    n_frames = n_samples // frame_len
    if n_frames >= 1:
        trim = n_frames * frame_len
        v_frm = torch.sqrt(v_kw[:, :trim].reshape(bsz, n_frames, frame_len).square().mean(dim=-1).clamp_min(0.0))
        b_frm = torch.sqrt(
            b_kw[:, :, :trim].reshape(bsz, 2, n_frames, frame_len).square().mean(dim=(1, 3)).clamp_min(0.0)
        )
    else:
        v_frm = torch.sqrt(v_kw.square().mean(dim=-1, keepdim=True).clamp_min(0.0))
        b_frm = torch.sqrt(b_kw.square().mean(dim=(1, 2)).unsqueeze(-1).clamp_min(0.0))

    v_q90 = torch.quantile(v_frm, 0.90, dim=-1, keepdim=True)
    v_mask = (v_frm >= (0.18 * v_q90)).float()
    rms_v_act = torch.sqrt((v_frm.square() * v_mask).sum(dim=-1) / v_mask.sum(dim=-1).clamp_min(1.0))

    b_q75 = torch.quantile(b_frm, 0.75, dim=-1, keepdim=True)
    b_mask = (b_frm >= (0.18 * b_q75)).float()
    rms_b_act = torch.sqrt((b_frm.square() * b_mask).sum(dim=-1) / b_mask.sum(dim=-1).clamp_min(1.0))

    target_ratio = 10.0 ** (float(target_db) / 20.0)
    min_gain = 10.0 ** (-40.0 / 20.0)
    max_gain = 10.0 ** (40.0 / 20.0)
    valid_v = (v_q90.squeeze(-1) > 1e-8) & (rms_v_act > 1e-12) & (rms_b_act > 1e-12)
    g_pre = torch.where(
        valid_v,
        ((rms_b_act * target_ratio) / rms_v_act.clamp_min(1e-12)).clamp(min_gain, max_gain),
        torch.ones_like(rms_v_act),
    )
    v_anchored = v_dry * g_pre.unsqueeze(-1)
    if unbatched:
        return v_anchored[0], g_pre[0]
    return v_anchored, g_pre


def compute_anchor_mixes(
    vocal_dry: torch.Tensor,
    bgm_stereo: torch.Tensor,
    vocal_target: torch.Tensor | None = None,
    sample_rate_hz: int = 48_000,
    blind_vocal_to_bgm_db: float = DEFAULT_BLIND_VOCAL_TO_BGM_DB,
) -> dict[str, dict[str, torch.Tensor]]:
    """Constructs the three standardized static-gain Baseline Anchors (`Issue #8`).

    Args:
      vocal_dry: `(B, N)` mono dry vocal stem.
      bgm_stereo: `(B, 2, N)` stereo accompaniment stem.
      vocal_target: optional `(B, 2, N)` or `(B, N)` ground-truth reference vocal stem
        (used ONLY by `oracle_gain_sum`; never read by `raw_dry_sum` or `blind_lufs_sum`).
    """
    if vocal_dry.ndim != 2 or bgm_stereo.ndim != 3:
        raise ValueError(
            f"Expected vocal_dry (B, N) and bgm_stereo (B, 2, N), got {tuple(vocal_dry.shape)} and {tuple(bgm_stereo.shape)}"
        )
    bsz, _ = vocal_dry.shape
    v_dry = vocal_dry.float()
    b_st = bgm_stereo.float()
    anchors: dict[str, dict[str, torch.Tensor]] = {}

    # 1. Anchor-Raw: untouched mono dry vocal summed directly onto BGM
    v_raw = v_dry.unsqueeze(1).expand(-1, 2, -1)
    g_raw = torch.ones((bsz,), device=v_dry.device, dtype=torch.float32)
    anchors["raw_dry_sum"] = {
        "mix": b_st + v_raw,
        "vocal": v_raw,
        "gain_lin": g_raw,
        "gain_db": torch.zeros_like(g_raw),
    }

    # 2. Anchor-Blind-LUFS: strictly blind VAD K-weighted active RMS static gain balance
    v_blind_mono, g_blind = apply_vocal_pre_anchor(
        v_dry, b_st, sample_rate_hz=sample_rate_hz, target_db=blind_vocal_to_bgm_db
    )
    v_blind = v_blind_mono.unsqueeze(1).expand(-1, 2, -1)
    anchors["blind_lufs_sum"] = {
        "mix": b_st + v_blind,
        "vocal": v_blind,
        "gain_lin": g_blind,
        "gain_db": 20.0 * torch.log10(g_blind.clamp_min(EPS)),
    }

    # 3. Anchor-Oracle-Gain: closed-form optimal L2 static vocal fader g* = ||V_target||_2 / ||V_dry||_2
    if vocal_target is not None:
        if vocal_target.ndim == 2:
            v_tgt_st = vocal_target.float().unsqueeze(1).expand(-1, 2, -1)
        else:
            v_tgt_st = vocal_target.float()
        t_rms = torch.sqrt(v_tgt_st.square().mean(dim=(1, 2)).clamp_min(1e-16))
        d_rms = torch.sqrt(v_dry.square().mean(dim=-1).clamp_min(1e-16))
        g_oracle = torch.where(d_rms > 1e-7, t_rms / d_rms, torch.ones_like(t_rms))
        v_oracle = (v_dry * g_oracle.unsqueeze(-1)).unsqueeze(1).expand(-1, 2, -1)
        anchors["oracle_gain_sum"] = {
            "mix": b_st + v_oracle,
            "vocal": v_oracle,
            "gain_lin": g_oracle,
            "gain_db": 20.0 * torch.log10(g_oracle.clamp_min(EPS)),
        }

    return anchors


def crest_factor_error_db(
    pred_stereo: torch.Tensor,
    target_stereo: torch.Tensor,
    sample_rate_hz: int = 48_000,
) -> float:
    """Short-term (400 ms, 50% overlap) active-block Crest Factor (Peak/RMS in dB) MAE."""
    p = pred_stereo.float()
    t = target_stereo.float()
    if p.ndim == 2:
        p = p.unsqueeze(0)
        t = t.unsqueeze(0)
    n_samples = int(p.shape[-1])
    win_len = max(1, int(round(0.400 * float(sample_rate_hz))))
    hop_len = max(1, win_len // 2)
    if n_samples < win_len:
        p_peak = p.abs().amax(dim=(1, 2), keepdim=False).unsqueeze(-1)
        t_peak = t.abs().amax(dim=(1, 2), keepdim=False).unsqueeze(-1)
        p_rms = torch.sqrt(p.square().mean(dim=(1, 2)).clamp_min(1e-12)).unsqueeze(-1)
        t_rms = torch.sqrt(t.square().mean(dim=(1, 2)).clamp_min(1e-12)).unsqueeze(-1)
    else:
        pb = p.unfold(dimension=-1, size=win_len, step=hop_len)  # (B, 2, K, W)
        tb = t.unfold(dimension=-1, size=win_len, step=hop_len)
        p_peak = pb.abs().amax(dim=(1, 3))
        t_peak = tb.abs().amax(dim=(1, 3))
        p_rms = torch.sqrt(pb.square().mean(dim=(1, 3)).clamp_min(1e-12))
        t_rms = torch.sqrt(tb.square().mean(dim=(1, 3)).clamp_min(1e-12))

    t_max = t_rms.amax(dim=-1, keepdim=True)
    active = t_rms > torch.maximum(torch.full_like(t_max, 1e-4), 0.10 * t_max)
    p_cf = 20.0 * torch.log10(p_peak.clamp_min(1e-6) / p_rms.clamp_min(1e-6))
    t_cf = 20.0 * torch.log10(t_peak.clamp_min(1e-6) / t_rms.clamp_min(1e-6))
    diff = (p_cf - t_cf).abs()
    if bool(active.any().item()):
        return float(diff[active].mean().item())
    return float(diff.mean().item())


def stereo_width_error_db(
    pred_stereo: torch.Tensor,
    target_stereo: torch.Tensor,
    sample_rate_hz: int = 48_000,
    floor_db: float = -45.0,
) -> float:
    """Short-term (400 ms) active-block Side-to-Mid energy ratio (dB) MAE."""
    p = pred_stereo.float()
    t = target_stereo.float()
    if p.ndim == 2:
        p = p.unsqueeze(0)
        t = t.unsqueeze(0)
    p_mid = 0.5 * (p[:, 0, :] + p[:, 1, :])
    p_side = 0.5 * (p[:, 0, :] - p[:, 1, :])
    t_mid = 0.5 * (t[:, 0, :] + t[:, 1, :])
    t_side = 0.5 * (t[:, 0, :] - t[:, 1, :])

    n_samples = int(p.shape[-1])
    win_len = max(1, int(round(0.400 * float(sample_rate_hz))))
    hop_len = max(1, win_len // 2)
    if n_samples < win_len:
        pm_e = p_mid.square().mean(dim=-1, keepdim=True)
        ps_e = p_side.square().mean(dim=-1, keepdim=True)
        tm_e = t_mid.square().mean(dim=-1, keepdim=True)
        ts_e = t_side.square().mean(dim=-1, keepdim=True)
    else:
        pm_e = p_mid.unfold(-1, win_len, hop_len).square().mean(dim=-1)
        ps_e = p_side.unfold(-1, win_len, hop_len).square().mean(dim=-1)
        tm_e = t_mid.unfold(-1, win_len, hop_len).square().mean(dim=-1)
        ts_e = t_side.unfold(-1, win_len, hop_len).square().mean(dim=-1)

    tm_max = tm_e.amax(dim=-1, keepdim=True)
    active = tm_e > torch.maximum(torch.full_like(tm_max, 1e-7), 0.01 * tm_max)
    p_w = (10.0 * torch.log10((ps_e + 1e-10) / (pm_e + 1e-10))).clamp_min(float(floor_db))
    t_w = (10.0 * torch.log10((ts_e + 1e-10) / (tm_e + 1e-10))).clamp_min(float(floor_db))
    diff = (p_w - t_w).abs()
    if bool(active.any().item()):
        return float(diff[active].mean().item())
    return float(diff.mean().item())


def lufs_error_lu(
    pred_stereo: torch.Tensor,
    target_stereo: torch.Tensor,
    sample_rate_hz: int = 48_000,
) -> float:
    """Batch-mean absolute integrated LUFS difference (LU)."""
    p_lufs = integrated_lufs_db(pred_stereo, sample_rate_hz=sample_rate_hz)
    t_lufs = integrated_lufs_db(target_stereo, sample_rate_hz=sample_rate_hz)
    return float((p_lufs - t_lufs).abs().mean().item())


def save_preview_wav_bundle(
    out_dir: Path,
    prefix: str,
    sample_rate_hz: int,
    vocal_dry_1d: torch.Tensor,
    bgm_stereo_2d: torch.Tensor,
    mix_pred_2d: torch.Tensor,
    mix_target_2d: torch.Tensor,
    vocal_target_2d: torch.Tensor | None = None,
    *,
    export_full_ab: bool = False,
) -> dict[str, Path]:
    """Exports raw and equal-LUFS blind-listening WAV previews (`Issue #8`).

    Always writes:
      - `{prefix}_dry_raw.wav`
      - `{prefix}_dry_lufs_norm.wav` (`Anchor-Blind-LUFS` matched to `mix_target` integrated LUFS)
      - `{prefix}_voxglue.wav`
      - `{prefix}_target.wav`
    When `export_full_ab=True`, additionally writes:
      - `{prefix}_voxglue_lufs_norm.wav` (matched to `mix_target` integrated LUFS)
      - `{prefix}_oracle_lufs_norm.wav` (`Anchor-Oracle-Gain` matched to `mix_target` integrated LUFS, if `vocal_target_2d` given)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    v_dry = vocal_dry_1d.detach().cpu().float()
    b_st = bgm_stereo_2d.detach().cpu().float()
    m_pred = mix_pred_2d.detach().cpu().float()
    m_tgt = mix_target_2d.detach().cpu().float()
    v_tgt = vocal_target_2d.detach().cpu().float().unsqueeze(0) if vocal_target_2d is not None else None

    anchors = compute_anchor_mixes(
        v_dry.unsqueeze(0),
        b_st.unsqueeze(0),
        vocal_target=v_tgt,
        sample_rate_hz=sample_rate_hz,
    )
    target_lufs = integrated_lufs_db(m_tgt, sample_rate_hz=sample_rate_hz)
    dry_raw = anchors["raw_dry_sum"]["mix"][0]
    dry_lufs_norm = match_integrated_lufs(
        anchors["blind_lufs_sum"]["mix"][0],
        target_lufs,
        sample_rate_hz=sample_rate_hz,
        peak_ceiling=0.99,
    )

    def _write(name: str, stereo: torch.Tensor) -> Path:
        p = out_dir / f"{prefix}_{name}.wav"
        sf.write(str(p), stereo.clamp(-1.0, 1.0).T.numpy(), sample_rate_hz, subtype="PCM_16")
        return p

    written: dict[str, Path] = {
        "dry_raw": _write("dry_raw", dry_raw),
        "dry_lufs_norm": _write("dry_lufs_norm", dry_lufs_norm),
        "voxglue": _write("voxglue", m_pred),
        "target": _write("target", m_tgt),
    }

    if export_full_ab:
        vg_norm = match_integrated_lufs(m_pred, target_lufs, sample_rate_hz=sample_rate_hz, peak_ceiling=0.99)
        written["voxglue_lufs_norm"] = _write("voxglue_lufs_norm", vg_norm)
        if "oracle_gain_sum" in anchors:
            ora_norm = match_integrated_lufs(
                anchors["oracle_gain_sum"]["mix"][0],
                target_lufs,
                sample_rate_hz=sample_rate_hz,
                peak_ceiling=0.99,
            )
            written["oracle_lufs_norm"] = _write("oracle_lufs_norm", ora_norm)
    return written


def _zero_automation_for_batch(
    bsz: int, cfg: VoxGlueConfig, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_frames = cfg.audio.window_frames
    n_eq = max(1, n_frames // cfg.audio.vocal_eq_pool_factor)
    z_r = torch.zeros((bsz, n_frames, 1), device=device, dtype=torch.float32)
    z_c = torch.zeros((bsz, n_frames, len(cfg.bands.bgm_mid_cut_centers_hz)), device=device, dtype=torch.float32)
    z_e = torch.zeros((bsz, n_eq, len(cfg.bands.vocal_eq_centers_hz)), device=device, dtype=torch.float32)
    return z_r, z_c, z_e


def _evaluate_candidate_metrics(
    criterion: VoxGlueLoss,
    mix_pred: torch.Tensor,
    mix_tgt: torch.Tensor,
    voc_pred: torch.Tensor,
    voc_tgt: torch.Tensor,
    r_db: torch.Tensor,
    c_db: torch.Tensor,
    e_db: torch.Tensor,
    sample_rate_hz: int,
) -> dict[str, float]:
    _, metrics = criterion(
        mix_pred.float(),
        mix_tgt.float(),
        voc_pred.float(),
        voc_tgt.float(),
        r_db.float(),
        c_db.float(),
        e_db.float(),
    )
    v_tgt_st = voc_tgt.float().unsqueeze(1).expand_as(voc_pred) if voc_tgt.ndim == 2 else voc_tgt.float()
    metrics["mix_crest_err_db"] = crest_factor_error_db(mix_pred, mix_tgt, sample_rate_hz)
    metrics["voc_crest_err_db"] = crest_factor_error_db(voc_pred, v_tgt_st, sample_rate_hz)
    metrics["mix_width_err_db"] = stereo_width_error_db(mix_pred, mix_tgt, sample_rate_hz)
    metrics["voc_width_err_db"] = stereo_width_error_db(voc_pred, v_tgt_st, sample_rate_hz)
    metrics["mix_lufs_err_lu"] = lufs_error_lu(mix_pred, mix_tgt, sample_rate_hz)
    metrics["voc_lufs_err_lu"] = lufs_error_lu(voc_pred, v_tgt_st, sample_rate_hz)
    return metrics


def infer_voxglue_batch(
    model: nn.Module,
    extractor: VoxGlueFeatureExtractor,
    console: DiffVoxConsole,
    vocal_dry: torch.Tensor,
    bgm_stereo: torch.Tensor,
    cfg: VoxGlueConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Runs deterministic eval inference matching `train_v3.py` (with v4.1 blind pre-anchor when enabled)."""
    if cfg.audio.pre_anchor_vocal_lufs:
        vocal_in, _ = apply_vocal_pre_anchor(
            vocal_dry,
            bgm_stereo,
            sample_rate_hz=cfg.audio.sample_rate_hz,
            target_db=cfg.audio.pre_anchor_target_db,
        )
    else:
        vocal_in = vocal_dry
    features = extractor.extract(vocal_in, bgm_stereo)
    pi: torch.Tensor | None = None
    if hasattr(model, "forward_routed"):
        r_db, e_db, c_db, g_p, r_aux = model.forward_routed(features, tau=cfg.model.infer_moe_tau)
        pi = r_aux["pi_dyn_bar"]
        model._last_routing_aux = r_aux  # type: ignore[attr-defined]
    elif hasattr(model, "_forward_core"):
        router_logits, pi, r_all, e_all, c_all, g_all = model._forward_core(features)
        if cfg.model.infer_moe_tau > 0.0:
            w_inf = torch.softmax(router_logits / float(cfg.model.infer_moe_tau), dim=-1).to(dtype=r_all.dtype)
            r_db = (r_all * w_inf.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
            e_db = (e_all * w_inf.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
            c_db = (c_all * w_inf.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
            g_p = (g_all * w_inf.unsqueeze(-1)).sum(dim=1)
        else:
            top1 = torch.argmax(pi, dim=-1)
            b_idx = torch.arange(pi.shape[0], device=pi.device)
            r_db = r_all[b_idx, top1]
            e_db = e_all[b_idx, top1]
            c_db = c_all[b_idx, top1]
            g_p = g_all[b_idx, top1]
    else:
        r_db, e_db, c_db, g_p = model(features)

    mix_pred, voc_wet, _ = console(
        vocal_in.float(), bgm_stereo.float(), r_db.float(), e_db.float(), c_db.float(), g_p.float()
    )
    return mix_pred, voc_wet, r_db, e_db, c_db, g_p, pi


def evaluate_validation_anchors(
    val_loader: DataLoader,
    val_degrader: DryVocalDegrader,
    criterion: VoxGlueLoss,
    cfg: VoxGlueConfig,
    device: torch.device,
    *,
    gpu_varispeed: bool = False,
    seed: int = DEFAULT_VAL_SEED,
) -> dict[str, dict[str, float]]:
    """Computes deterministic 3-tier Baseline Anchors once over the fixed gold validation set."""
    sr = cfg.audio.sample_rate_hz
    accum: dict[str, dict[str, float]] = {
        "raw_dry_sum": {},
        "blind_lufs_sum": {},
        "oracle_gain_sum": {},
    }
    n_items = 0

    rng_devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=rng_devices), torch.no_grad():
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        for batch in val_loader:
            v_mono = batch["vocal_mono"].to(device, non_blocking=True)
            v_tgt = batch["vocal_stereo"].to(device, non_blocking=True)
            bgm_st = batch["bgm_stereo"].to(device, non_blocking=True)
            mix_tgt = batch["mix_stereo"].to(device, non_blocking=True)

            if gpu_varispeed:
                v_mono, v_tgt, bgm_st, mix_tgt = apply_covariant_varispeed_batch(
                    v_mono,
                    v_tgt,
                    bgm_st,
                    mix_tgt,
                    max_semitones=0.0,
                    target_samples=cfg.audio.window_samples,
                    deterministic=True,
                )

            vocal_dry = val_degrader(v_mono)
            bsz = int(vocal_dry.shape[0])
            z_r, z_c, z_e = _zero_automation_for_batch(bsz, cfg, device)
            anchors = compute_anchor_mixes(vocal_dry, bgm_st, vocal_target=v_tgt, sample_rate_hz=sr)

            for name, payload in anchors.items():
                m = _evaluate_candidate_metrics(
                    criterion,
                    payload["mix"],
                    mix_tgt,
                    payload["vocal"],
                    v_tgt,
                    z_r,
                    z_c,
                    z_e,
                    sr,
                )
                m["mean_abs_gain_db"] = float(payload["gain_db"].abs().mean().item())
                bucket = accum[name]
                for k, v in m.items():
                    bucket[k] = bucket.get(k, 0.0) + float(v) * bsz
            n_items += bsz

    denom = float(max(1, n_items))
    return {
        name: {k: round(v / denom, 6) for k, v in bucket.items()}
        for name, bucket in accum.items()
    }


def _compute_delta_vs_anchor(
    model_metrics: dict[str, float], anchor_metrics: dict[str, float]
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for k, m_val in model_metrics.items():
        if k in anchor_metrics and isinstance(m_val, (int, float)) and isinstance(anchor_metrics[k], (int, float)):
            a_val = float(anchor_metrics[k])
            delta = float(m_val) - a_val
            pct_red = 100.0 * (a_val - float(m_val)) / max(abs(a_val), 1e-8)
            out[k] = {
                "delta": round(delta, 6),
                "pct_reduction": round(pct_red, 2),
            }
    return out


def evaluate_level_invariance(
    model: nn.Module,
    extractor: VoxGlueFeatureExtractor,
    console: DiffVoxConsole,
    criterion: VoxGlueLoss,
    val_loader: DataLoader,
    val_degrader: DryVocalDegrader,
    cfg: VoxGlueConfig,
    device: torch.device,
    *,
    gpu_varispeed: bool = False,
    seed: int = DEFAULT_VAL_SEED,
    offsets_db: tuple[float, ...] = DEFAULT_LEVEL_OFFSETS_DB,
) -> dict[str, Any]:
    """Sweeps input vocal gain across `offsets_db` (default `±12 dB`) against fixed BGM & target mix."""
    sr = cfg.audio.sample_rate_hz
    curves: dict[str, list[dict[str, float]]] = {
        "raw_dry_sum": [],
        "blind_lufs_sum": [],
        "voxglue": [],
    }

    for off_db in offsets_db:
        scale = 10.0 ** (float(off_db) / 20.0)
        totals: dict[str, dict[str, float]] = {k: {} for k in curves}
        n_items = 0
        rng_devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=rng_devices), torch.no_grad():
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            for batch in val_loader:
                v_mono = batch["vocal_mono"].to(device, non_blocking=True)
                v_tgt = batch["vocal_stereo"].to(device, non_blocking=True)
                bgm_st = batch["bgm_stereo"].to(device, non_blocking=True)
                mix_tgt = batch["mix_stereo"].to(device, non_blocking=True)

                if gpu_varispeed:
                    v_mono, v_tgt, bgm_st, mix_tgt = apply_covariant_varispeed_batch(
                        v_mono,
                        v_tgt,
                        bgm_st,
                        mix_tgt,
                        max_semitones=0.0,
                        target_samples=cfg.audio.window_samples,
                        deterministic=True,
                    )

                vocal_dry = val_degrader(v_mono) * scale
                bsz = int(vocal_dry.shape[0])
                z_r, z_c, z_e = _zero_automation_for_batch(bsz, cfg, device)
                anchors = compute_anchor_mixes(vocal_dry, bgm_st, vocal_target=None, sample_rate_hz=sr)

                # Raw & Blind-LUFS anchors
                for key in ("raw_dry_sum", "blind_lufs_sum"):
                    ap = anchors[key]
                    _, met = criterion(ap["mix"], mix_tgt.float(), ap["vocal"], v_tgt.float(), z_r, z_c, z_e)
                    voc_lufs = float(integrated_lufs_db(ap["vocal"], sr).mean().item())
                    mix_lufs_err = lufs_error_lu(ap["mix"], mix_tgt, sr)
                    bkt = totals[key]
                    for mk in ("loss", "mix_stft", "loudness"):
                        bkt[mk] = bkt.get(mk, 0.0) + float(met[mk]) * bsz
                    bkt["voc_out_lufs_db"] = bkt.get("voc_out_lufs_db", 0.0) + voc_lufs * bsz
                    bkt["mix_lufs_err_lu"] = bkt.get("mix_lufs_err_lu", 0.0) + mix_lufs_err * bsz

                # VoxGlue model
                mix_pred, voc_wet, r_db, e_db, c_db, _, _ = infer_voxglue_batch(
                    model, extractor, console, vocal_dry, bgm_st, cfg
                )
                _, met_v = criterion(mix_pred, mix_tgt.float(), voc_wet, v_tgt.float(), r_db, c_db, e_db)
                voc_lufs_v = float(integrated_lufs_db(voc_wet, sr).mean().item())
                mix_lufs_err_v = lufs_error_lu(mix_pred, mix_tgt, sr)
                bkt_v = totals["voxglue"]
                for mk in ("loss", "mix_stft", "loudness"):
                    bkt_v[mk] = bkt_v.get(mk, 0.0) + float(met_v[mk]) * bsz
                bkt_v["voc_out_lufs_db"] = bkt_v.get("voc_out_lufs_db", 0.0) + voc_lufs_v * bsz
                bkt_v["mix_lufs_err_lu"] = bkt_v.get("mix_lufs_err_lu", 0.0) + mix_lufs_err_v * bsz
                n_items += bsz

        denom = float(max(1, n_items))
        for key in curves:
            entry = {"offset_db": float(off_db)}
            for mk, mv in totals[key].items():
                entry[mk] = round(mv / denom, 5)
            curves[key].append(entry)

    summary: dict[str, dict[str, float]] = {}
    for key, pts in curves.items():
        lufs_vals = [p["voc_out_lufs_db"] for p in pts]
        losses = [p["loss"] for p in pts]
        loss_0 = next((p["loss"] for p in pts if abs(p["offset_db"]) < 1e-6), losses[len(losses) // 2])
        summary[key] = {
            "voc_lufs_spread_db": round(max(lufs_vals) - min(lufs_vals), 3),
            "loss_at_0db": round(loss_0, 5),
            "loss_max": round(max(losses), 5),
            "loss_drift_max": round(max(abs(x - loss_0) for x in losses), 5),
            "mean_loss_across_sweep": round(sum(losses) / max(1, len(losses)), 5),
        }
    return {
        "offsets_db": [float(x) for x in offsets_db],
        "curves": curves,
        "summary": summary,
    }


def evaluate_checkpoint_benchmark(
    config_path: str | Path,
    checkpoint_path: str | Path,
    val_shard_path: str | Path,
    *,
    device_str: str = "cuda",
    batch_size: int | None = None,
    seed: int = DEFAULT_VAL_SEED,
    run_level_sweep: bool = True,
    level_offsets_db: tuple[float, ...] = DEFAULT_LEVEL_OFFSETS_DB,
    preview_dir: str | Path | None = None,
    num_previews: int = 4,
) -> dict[str, Any]:
    """Runs the complete Issue #8 benchmark suite on a trained VoxGlue checkpoint."""
    t0 = time.perf_counter()
    cfg = VoxGlueConfig.from_yaml(config_path)
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    gpu_varispeed = device.type == "cuda"
    eff_bs = int(batch_size) if batch_size is not None else int(cfg.training.batch_size)

    val_ds = VoxGlueV3ShardDataset(
        [Path(val_shard_path)],
        vocal_profile=cfg.training.vocal_profile,
        target_samples=cfg.audio.window_samples,
        varispeed_semitones=0.0,
        true_stem_only=True,
        deterministic=True,
        max_cached_shards=1,
        defer_varispeed_to_device=gpu_varispeed,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eff_bs,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    extractor = VoxGlueFeatureExtractor(cfg.audio).to(device).eval()
    val_degrader = DryVocalDegrader(
        sample_rate_hz=cfg.audio.sample_rate_hz,
        profile=cfg.training.vocal_profile,
    ).to(device).eval()
    model = build_voxglue_model(cfg).to(device).eval()
    console = DiffVoxConsole(cfg).to(device).eval()
    criterion = VoxGlueLoss(cfg.training.loss_weights, sample_rate_hz=cfg.audio.sample_rate_hz).to(device).eval()

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    # 1. Three standardized Baseline Anchors
    t_anc0 = time.perf_counter()
    anchors = evaluate_validation_anchors(
        val_loader,
        val_degrader,
        criterion,
        cfg,
        device,
        gpu_varispeed=gpu_varispeed,
        seed=seed,
    )
    anchors_elapsed = time.perf_counter() - t_anc0

    # 2. VoxGlue model evaluation + DSP telemetry + equal-LUFS preview export
    sr = cfg.audio.sample_rate_hz
    vg_totals: dict[str, float] = {}
    pi_acc = [0.0] * cfg.model.num_experts
    space_pi_acc = [0.0] * cfg.model.num_space_experts
    dyn_tv_acc = 0.0
    has_factored = hasattr(model, "forward_routed")
    g_acc: dict[str, float] = {}
    rider_std_acc = 0.0
    bgm_cut_mean_acc = 0.0
    n_items = 0
    exported_previews: list[str] = []
    preview_out = Path(preview_dir) if preview_dir is not None else None

    rng_devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=rng_devices), torch.no_grad():
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        for batch_idx, batch in enumerate(val_loader):
            v_mono = batch["vocal_mono"].to(device, non_blocking=True)
            v_tgt = batch["vocal_stereo"].to(device, non_blocking=True)
            bgm_st = batch["bgm_stereo"].to(device, non_blocking=True)
            mix_tgt = batch["mix_stereo"].to(device, non_blocking=True)

            if gpu_varispeed:
                v_mono, v_tgt, bgm_st, mix_tgt = apply_covariant_varispeed_batch(
                    v_mono,
                    v_tgt,
                    bgm_st,
                    mix_tgt,
                    max_semitones=0.0,
                    target_samples=cfg.audio.window_samples,
                    deterministic=True,
                )

            vocal_dry = val_degrader(v_mono)
            bsz = int(vocal_dry.shape[0])
            mix_pred, voc_wet, r_db, e_db, c_db, g_p, pi = infer_voxglue_batch(
                model, extractor, console, vocal_dry, bgm_st, cfg
            )
            m = _evaluate_candidate_metrics(criterion, mix_pred, mix_tgt, voc_wet, v_tgt, r_db, c_db, e_db, sr)
            for k, v in m.items():
                vg_totals[k] = vg_totals.get(k, 0.0) + float(v) * bsz

            if pi is not None:
                mean_pi = pi.mean(dim=0)
                for mi in range(cfg.model.num_experts):
                    pi_acc[mi] += float(mean_pi[mi].item()) * bsz
            if has_factored and hasattr(model, "_last_routing_aux"):
                r_aux = getattr(model, "_last_routing_aux")
                mean_sp = r_aux["pi_space"].mean(dim=0)
                for si in range(cfg.model.num_space_experts):
                    space_pi_acc[si] += float(mean_sp[si].item()) * bsz
                pi_eq = r_aux["pi_dyn_eq"]
                if pi_eq.shape[1] > 1:
                    dyn_tv_acc += float((pi_eq[:, 1:, :] - pi_eq[:, :-1, :]).abs().sum(dim=-1).mean().item()) * bsz

            dec = decode_global_params(g_p, vocal_gain_max_db=cfg.model.vocal_gain_max_db)
            for dk, dv in dec.items():
                g_acc[dk] = g_acc.get(dk, 0.0) + float(dv.mean().item()) * bsz
            rider_std_acc += float(r_db.std(dim=1).mean().item()) * bsz
            bgm_cut_mean_acc += float(c_db.mean().item()) * bsz

            if preview_out is not None and len(exported_previews) < num_previews:
                take = min(bsz, num_previews - len(exported_previews))
                for j in range(take):
                    idx_global = batch_idx * eff_bs + j
                    tag = f"seg_{idx_global:03d}"
                    save_preview_wav_bundle(
                        preview_out,
                        tag,
                        sr,
                        vocal_dry[j],
                        bgm_st[j],
                        mix_pred[j],
                        mix_tgt[j],
                        vocal_target_2d=v_tgt[j],
                        export_full_ab=True,
                    )
                    exported_previews.append(tag)
            n_items += bsz

    denom = float(max(1, n_items))
    voxglue_metrics = {k: round(v / denom, 6) for k, v in vg_totals.items()}
    dsp_telemetry = {k: round(v / denom, 4) for k, v in g_acc.items()}
    dsp_telemetry["rider_std_db"] = round(rider_std_acc / denom, 4)
    dsp_telemetry["bgm_mid_cut_mean_db"] = round(bgm_cut_mean_acc / denom, 4)
    expert_pi = [round(x / denom, 4) for x in pi_acc] if any(x > 0.0 for x in pi_acc) else []
    space_pi = [round(x / denom, 4) for x in space_pi_acc] if (has_factored and any(x > 0.0 for x in space_pi_acc)) else []
    dyn_tv_mean = round(dyn_tv_acc / denom, 4) if has_factored else None

    deltas = {
        "vs_raw_dry_sum": _compute_delta_vs_anchor(voxglue_metrics, anchors["raw_dry_sum"]),
        "vs_blind_lufs_sum": _compute_delta_vs_anchor(voxglue_metrics, anchors["blind_lufs_sum"]),
        "vs_oracle_gain_sum": _compute_delta_vs_anchor(voxglue_metrics, anchors["oracle_gain_sum"]),
    }

    level_sweep = None
    if run_level_sweep:
        level_sweep = evaluate_level_invariance(
            model,
            extractor,
            console,
            criterion,
            val_loader,
            val_degrader,
            cfg,
            device,
            gpu_varispeed=gpu_varispeed,
            seed=seed,
            offsets_db=level_offsets_db,
        )

    return {
        "pack_id": cfg.pack_id,
        "version": cfg.version,
        "arch": cfg.model.arch,
        "vocal_profile": cfg.training.vocal_profile,
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "checkpoint_best_val_loss": float(ckpt.get("best_val_loss", math.nan)),
        "val_shard": str(val_shard_path),
        "num_segments": n_items,
        "seed": int(seed),
        "batch_size": eff_bs,
        "device": str(device),
        "anchors_elapsed_sec": round(anchors_elapsed, 2),
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "val_anchors": anchors,
        "voxglue": voxglue_metrics,
        "deltas": deltas,
        "expert_pi": expert_pi,
        "space_pi": space_pi,
        "dyn_tv_mean": dyn_tv_mean,
        "dsp_telemetry": dsp_telemetry,
        "level_invariance": level_sweep,
        "exported_previews": exported_previews,
    }


def format_benchmark_markdown(reports: dict[str, Any] | list[dict[str, Any]]) -> str:
    """Renders one or more benchmark report dicts into a clean Markdown report."""
    rep_list = [reports] if isinstance(reports, dict) else list(reports)
    lines: list[str] = [
        "# VoxGlue 3-Anchor Benchmark Report (Issue #8)",
        "",
    ]
    for rep in rep_list:
        anc = rep["val_anchors"]
        vg = rep["voxglue"]
        d_raw = rep["deltas"]["vs_raw_dry_sum"]
        d_bl = rep["deltas"]["vs_blind_lufs_sum"]
        d_or = rep["deltas"]["vs_oracle_gain_sum"]

        lines.append(
            f"## {rep['pack_id']} (`profile={rep['vocal_profile']}`, `arch={rep['arch']}`, "
            f"`ep={rep['checkpoint_epoch']}`, `N={rep['num_segments']}`, `seed={rep['seed']}`)"
        )
        lines.append("")
        lines.append(
            "| Method | Total Loss ↓ | mix_stft ↓ | ms_stft ↓ | voc_stft ↓ | loudness ↓ | voc_loud ↓ | space_env ↓ | Mix Crest Err (dB) ↓ | Voc Crest Err (dB) ↓ | Voc Width Err (dB) ↓ | Mix LUFS Err (LU) ↓ |"
        )
        lines.append(
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )

        def _row(label: str, m: dict[str, float]) -> str:
            return (
                f"| **{label}** | {m.get('loss', 0):.4f} | {m.get('mix_stft', 0):.4f} | "
                f"{m.get('ms_stft', 0):.4f} | {m.get('voc_stft', 0):.4f} | "
                f"{m.get('loudness', 0):.4f} | {m.get('voc_loud', 0):.4f} | "
                f"{m.get('space_env', 0):.4f} | {m.get('mix_crest_err_db', 0):.3f} | "
                f"{m.get('voc_crest_err_db', 0):.3f} | {m.get('voc_width_err_db', 0):.3f} | "
                f"{m.get('mix_lufs_err_lu', 0):.3f} |"
            )

        lines.append(_row("Anchor-Raw (dry_raw)", anc["raw_dry_sum"]))
        lines.append(_row("Anchor-Blind-LUFS", anc["blind_lufs_sum"]))
        lines.append(_row("Anchor-Oracle-Gain", anc["oracle_gain_sum"]))
        lines.append(_row(f"VoxGlue ({rep['pack_id']})", vg))
        lines.append("")

        def _fmt_d(d_map: dict[str, dict[str, float]], key: str) -> str:
            item = d_map.get(key)
            if not item:
                return "-"
            return f"{item['delta']:+.4f} ({item['pct_reduction']:+.1f}%)"

        lines.append("### Net Improvement vs Anchors (Negative Δ / Positive % Reduction = Better)")
        lines.append("")
        lines.append("| Comparison | Total Loss | mix_stft | voc_stft | loudness | voc_loud | space_env | Voc Crest Err | Voc Width Err |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for lbl, dm in (
            ("vs Anchor-Raw (Δ_raw)", d_raw),
            ("vs Anchor-Blind-LUFS (Δ_blind)", d_bl),
            ("vs Anchor-Oracle-Gain (Δ_DSP)", d_or),
        ):
            lines.append(
                f"| **{lbl}** | {_fmt_d(dm, 'loss')} | {_fmt_d(dm, 'mix_stft')} | "
                f"{_fmt_d(dm, 'voc_stft')} | {_fmt_d(dm, 'loudness')} | {_fmt_d(dm, 'voc_loud')} | "
                f"{_fmt_d(dm, 'space_env')} | {_fmt_d(dm, 'voc_crest_err_db')} | {_fmt_d(dm, 'voc_width_err_db')} |"
            )
        lines.append("")

        tel = rep.get("dsp_telemetry", {})
        if tel:
            nl_extra = ""
            if "exciter_drive" in tel:
                nl_extra = (
                    f", `exciter={tel.get('exciter_drive', 0):.3f}`, "
                    f"`transient={tel.get('transient_punch', 0):+.3f}`, "
                    f"`deess_str={tel.get('deess_strength', 1.0):.2f}x`"
                )
            lines.append(
                f"- **DSP Telemetry**: `vocal_gain={tel.get('vocal_gain_db', 0):+.2f} dB`, "
                f"`comp_thresh={tel.get('comp_thresh_db', 0):.1f} dB`, `comp_ratio={tel.get('comp_ratio', 0):.2f}:1`, "
                f"`er_send={tel.get('er_send', 0):.3f}`, `reverb_send={tel.get('reverb_send', 0):.3f}`, "
                f"`rt60={tel.get('reverb_rt60_s', 0):.2f}s`, `rider_std={tel.get('rider_std_db', 0):.2f} dB`, "
                f"`bgm_mid_cut={tel.get('bgm_mid_cut_mean_db', 0):.2f} dB`{nl_extra}"
            )
        if rep.get("expert_pi"):
            if rep.get("space_pi"):
                lines.append(
                    f"- **Factored MoE Routing**: `dyn_pi={rep['expert_pi']}`, "
                    f"`space_pi={rep['space_pi']}`, `dyn_tv={rep.get('dyn_tv_mean', 0):.4f}`"
                )
            else:
                lines.append(f"- **MoE Routing π**: `{rep['expert_pi']}`")

        li = rep.get("level_invariance")
        if li:
            s_raw = li["summary"]["raw_dry_sum"]
            s_bl = li["summary"]["blind_lufs_sum"]
            s_vg = li["summary"]["voxglue"]
            lines.append("")
            lines.append("### ±12 dB Input Vocal Level-Invariance Summary (24 dB Sweep)")
            lines.append("")
            lines.append("| Method | Voc Output LUFS Spread (dB) ↓ | Loss @ 0 dB ↓ | Max Loss across ±12 dB ↓ | Max Loss Drift ↓ | Mean Loss across ±12 dB ↓ |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
            for lbl, sm in (
                ("Anchor-Raw", s_raw),
                ("Anchor-Blind-LUFS", s_bl),
                (f"VoxGlue ({rep['pack_id']})", s_vg),
            ):
                lines.append(
                    f"| **{lbl}** | {sm['voc_lufs_spread_db']:.3f} | {sm['loss_at_0db']:.4f} | "
                    f"{sm['loss_max']:.4f} | {sm['loss_drift_max']:.4f} | {sm['mean_loss_across_sweep']:.4f} |"
                )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained VoxGlue checkpoint against 3-tier Baseline Anchors (Issue #8)"
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config (e.g. config_used.yaml)")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (e.g. best.pt)")
    parser.add_argument("--val-shard", type=str, required=True, help="Path to val_gold_musdb18hq.pt")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_VAL_SEED)
    parser.add_argument("--no-level-sweep", action="store_true", help="Skip ±12 dB Level-Invariance sweep")
    parser.add_argument("--preview-dir", type=str, default=None, help="Export equal-LUFS A/B WAV previews here")
    parser.add_argument("--num-previews", type=int, default=4)
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--out-md", type=str, default=None)
    args = parser.parse_args()

    report = evaluate_checkpoint_benchmark(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        val_shard_path=args.val_shard,
        device_str=args.device,
        batch_size=args.batch_size,
        seed=args.seed,
        run_level_sweep=not args.no_level_sweep,
        preview_dir=args.preview_dir,
        num_previews=args.num_previews,
    )
    md = format_benchmark_markdown(report)
    print(md, flush=True)

    if args.out_json:
        p_json = Path(args.out_json)
        p_json.parent.mkdir(parents=True, exist_ok=True)
        p_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        p_md = Path(args.out_md)
        p_md.parent.mkdir(parents=True, exist_ok=True)
        p_md.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
