# SPDX-License-Identifier: Apache-2.0
"""Full-song context-anchored sliding-window renderer for VoxGlue (Issues #4 & #5)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from voxglue.config import VoxGlueConfig
from voxglue.dsp import DiffVoxConsole
from voxglue.features import VoxGlueFeatureExtractor, _amp_to_norm_db


@torch.no_grad()
def compute_track_loudness_anchors(
    vocal_mono: torch.Tensor,
    bgm_stereo: torch.Tensor,
    hop_length: int = 960,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes whole-song `(track_v_p90_norm, track_b_p75_norm)` scalar anchors `(1,)`."""
    if vocal_mono.ndim == 2:
        v = vocal_mono[0]
    else:
        v = vocal_mono
    if bgm_stereo.ndim == 3:
        b = bgm_stereo[0]
    else:
        b = bgm_stereo

    n_frames = max(1, v.shape[-1] // hop_length)
    usable = n_frames * hop_length
    v_rms = torch.sqrt(v[:usable].float().view(n_frames, hop_length).square().mean(dim=-1).clamp_min(1e-8))
    b_mid = 0.5 * (b[0, :usable] + b[1, :usable])
    b_rms = torch.sqrt(b_mid.float().view(n_frames, hop_length).square().mean(dim=-1).clamp_min(1e-8))

    # Filter active vocal frames using scale-invariant relative threshold (-26 dB below max, > 1e-6)
    v_max = v_rms.amax()
    active_v = v_rms[(v_rms > 0.05 * v_max) & (v_rms > 1e-6)]
    v_p90_lin = torch.quantile(active_v, 0.90) if active_v.numel() >= 4 else torch.quantile(v_rms, 0.90)
    b_p75_lin = torch.quantile(b_rms, 0.75)
    v_p90_norm = _amp_to_norm_db(v_p90_lin.view(1))
    b_p75_norm = _amp_to_norm_db(b_p75_lin.view(1))
    return v_p90_norm, b_p75_norm


@torch.no_grad()
def render_full_track(
    model: nn.Module,
    extractor: VoxGlueFeatureExtractor,
    console: DiffVoxConsole,
    vocal_mono: torch.Tensor,
    bgm_stereo: torch.Tensor,
    cfg: VoxGlueConfig,
    *,
    lock_global_params: bool = True,
) -> dict[str, torch.Tensor]:
    """Renders an arbitrary-length song via overlapping 10s windows with track-locked global params.

    Resolves Issue #5 by computing song-wide loudness anchors `(track_v_p90, track_b_p75)` and
    aggregating a single voiced-activity-weighted `global_params` vector across all windows so
    quiet verses and explosive choruses preserve natural macro dynamic contrast, while local
    `rider_db`, `vocal_eq_db`, and `bgm_mid_cut_db` crossfade smoothly across 2.0s overlaps.
    """
    if vocal_mono.ndim == 2:
        vocal_mono = vocal_mono[0]
    if bgm_stereo.ndim == 3:
        bgm_stereo = bgm_stereo[0]

    device = next(model.parameters()).device
    v_full = vocal_mono.to(device=device, dtype=torch.float32)
    b_full = bgm_stereo.to(device=device, dtype=torch.float32)
    n_total = min(v_full.shape[-1], b_full.shape[-1])
    v_full = v_full[:n_total]
    b_full = b_full[:, :n_total]

    if cfg.audio.pre_anchor_vocal_lufs:
        from voxglue.benchmark import apply_vocal_pre_anchor

        # Single song-wide blind scalar pre-anchor: exact level invariance while preserving
        # 100% of natural intra-song verse-to-chorus macro dynamic contrast!
        v_full, _ = apply_vocal_pre_anchor(
            v_full,
            b_full,
            sample_rate_hz=cfg.audio.sample_rate_hz,
            target_db=cfg.audio.pre_anchor_target_db,
        )

    win_s = cfg.audio.window_samples
    ov_s = cfg.audio.overlap_frames * cfg.audio.hop_length
    hop_s = max(1, win_s - ov_s)

    if n_total <= win_s:
        pad = win_s - n_total
        starts = [0]
    else:
        n_steps = int(math.ceil((n_total - win_s) / float(hop_s)))
        starts = [i * hop_s for i in range(n_steps + 1)]
        pad = max(0, starts[-1] + win_s - n_total)

    v_pad = F.pad(v_full, (0, pad)) if pad > 0 else v_full
    b_pad = F.pad(b_full, (0, pad)) if pad > 0 else b_full
    n_pad = v_pad.shape[-1]

    anchors = compute_track_loudness_anchors(v_full, b_full, hop_length=cfg.audio.hop_length)
    anchors = (anchors[0].to(device), anchors[1].to(device))

    riders_list: list[torch.Tensor] = []
    eqs_list: list[torch.Tensor] = []
    cuts_list: list[torch.Tensor] = []
    globs_list: list[torch.Tensor] = []
    weights_list: list[float] = []

    for st in starts:
        vw = v_pad[st : st + win_s].unsqueeze(0)
        bw = b_pad[:, st : st + win_s].unsqueeze(0)
        feat = extractor.extract(vw, bw, track_anchors=anchors)
        r_db, e_db, c_db, g_p = model(feat)
        riders_list.append(r_db)
        eqs_list.append(e_db)
        cuts_list.append(c_db)
        globs_list.append(g_p)
        # Activity weight = linear RMS * voicing confidence proxy
        v_lin_rms = float(torch.sqrt(vw.square().mean().clamp_min(1e-10)).item())
        weights_list.append(max(1e-5, v_lin_rms))

    if lock_global_params and len(globs_list) > 1:
        w_t = torch.tensor(weights_list, device=device, dtype=torch.float32)
        w_t = w_t / w_t.sum().clamp_min(1e-8)
        g_stack = torch.cat(globs_list, dim=0)  # (W, 10)
        g_locked = (g_stack * w_t.unsqueeze(-1)).sum(dim=0, keepdim=True)  # (1, 10)
    else:
        g_locked = globs_list[0]

    # Smooth cosine OLA fade weights across overlap regions
    fade = torch.ones(win_s, device=device, dtype=torch.float32)
    if ov_s > 0 and len(starts) > 1:
        ramp = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, ov_s, device=device)))
    else:
        ramp = None

    mix_acc = torch.zeros((2, n_pad), device=device, dtype=torch.float32)
    voc_acc = torch.zeros((2, n_pad), device=device, dtype=torch.float32)
    bgm_acc = torch.zeros((2, n_pad), device=device, dtype=torch.float32)
    w_acc = torch.zeros((1, n_pad), device=device, dtype=torch.float32)

    for idx, st in enumerate(starts):
        vw = v_pad[st : st + win_s].unsqueeze(0)
        bw = b_pad[:, st : st + win_s].unsqueeze(0)
        g_use = g_locked if lock_global_params else globs_list[idx]
        m_w, v_w, b_w = console(vw, bw, riders_list[idx], eqs_list[idx], cuts_list[idx], g_use)

        win_w = fade.clone()
        if ramp is not None:
            if idx > 0:
                win_w[:ov_s] = ramp
            if idx < len(starts) - 1:
                win_w[-ov_s:] = 1.0 - ramp
        win_w_2d = win_w.unsqueeze(0)

        mix_acc[:, st : st + win_s] += m_w[0] * win_w_2d
        voc_acc[:, st : st + win_s] += v_w[0] * win_w_2d
        bgm_acc[:, st : st + win_s] += b_w[0] * win_w_2d
        w_acc[:, st : st + win_s] += win_w_2d

    denom = w_acc.clamp_min(1e-6)
    return {
        "mix_stereo": (mix_acc / denom)[:, :n_total],
        "vocal_wet_stereo": (voc_acc / denom)[:, :n_total],
        "bgm_carved_stereo": (bgm_acc / denom)[:, :n_total],
        "global_params": g_locked,
    }
