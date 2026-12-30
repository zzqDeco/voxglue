# SPDX-License-Identifier: Apache-2.0
"""On-the-fly realistic vocal recording degradation (`general` vs `dfnet3` profiles)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-8


class DryVocalDegrader(nn.Module):
    """Applies profile-appropriate vocal degradations during training.

    - `profile="general"`: slow gain drift (±5 dB), overall level offset (±8 dB), consumer mic
      spectral tilt / boxiness / high-shelf rolloff, and 65% probability small-room tail.
    - `profile="dfnet3"`: aligned with post-DeepFilterNet3 vocals — **zero fake room reverb tail**
      (since DeepFilterNet3 + SpectralRoomPurifier already strip room tails before mixing) and
      gentler mic/distance level + tilt perturbations preserving DFNet3's authentic timbre.
    """

    def __init__(
        self,
        sample_rate_hz: int = 48_000,
        n_fft: int = 2048,
        hop_length: int = 512,
        profile: str = "general",
        offset_span_db: float | None = None,
        phrase_step_db: float = 0.0,
    ) -> None:
        super().__init__()
        if profile not in ("general", "dfnet3"):
            raise ValueError(f"Unsupported degradation profile: {profile!r}")
        self.sample_rate_hz = sample_rate_hz
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.profile = profile
        self.offset_span_db = offset_span_db
        self.phrase_step_db = float(phrase_step_db)
        freqs = torch.linspace(0.0, float(sample_rate_hz) * 0.5, n_fft // 2 + 1)
        self.register_buffer("freqs", freqs, persistent=False)
        self.register_buffer(
            "log_freq_norm",
            torch.log2((freqs.clamp_min(20.0)) / 1000.0),
            persistent=False,
        )
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    @torch.no_grad()
    def forward(self, vocal_mono: torch.Tensor) -> torch.Tensor:
        """Degrades a batch of mono vocal chunks `(B, N)` without altering length."""
        if vocal_mono.ndim == 1:
            vocal_mono = vocal_mono.unsqueeze(0)
        bsz, n_samples = vocal_mono.shape
        device = vocal_mono.device
        dtype = vocal_mono.dtype

        x = vocal_mono.clone()
        is_df3 = self.profile == "dfnet3"

        # 1. Slow head-movement gain drift + random overall level offset
        t = torch.linspace(0.0, 1.0, n_samples, device=device, dtype=dtype).unsqueeze(0)
        freq1 = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(0.3, 1.4)
        freq2 = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(1.2, 3.0)
        phase1 = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(0.0, 2.0 * math.pi)
        phase2 = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(0.0, 2.0 * math.pi)
        amp_db = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(0.0, 4.5 if is_df3 else 5.0)
        offset_span = (
            float(self.offset_span_db)
            if self.offset_span_db is not None
            else (7.0 if is_df3 else 8.0)
        )
        offset_db = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(-offset_span, offset_span)
        drift_db = offset_db + amp_db * (
            0.65 * torch.sin(2.0 * math.pi * freq1 * t + phase1)
            + 0.35 * torch.sin(2.0 * math.pi * freq2 * t + phase2)
        )
        if self.phrase_step_db > 0.0:
            # v4.1: piecewise-smooth zero-mean phrase step dynamics (quiet verse <-> loud belt)
            n_coarse = 200
            splits = torch.sort(torch.randint(25, 175, (bsz, 3), device=device), dim=-1).values
            g_idx = torch.arange(n_coarse, device=device).unsqueeze(0)
            seg_id = (
                (g_idx >= splits[:, 0:1]).long()
                + (g_idx >= splits[:, 1:2]).long()
                + (g_idx >= splits[:, 2:3]).long()
            )
            seg_vals = torch.empty((bsz, 4), device=device, dtype=dtype).uniform_(
                -self.phrase_step_db, self.phrase_step_db
            )
            coarse = torch.gather(seg_vals, dim=1, index=seg_id)
            coarse = coarse - coarse.mean(dim=-1, keepdim=True)
            coarse_sm = F.avg_pool1d(
                F.pad(coarse.unsqueeze(1), (2, 2), mode="replicate"), kernel_size=5, stride=1
            )
            step_audio = F.interpolate(
                coarse_sm, size=n_samples, mode="linear", align_corners=True
            ).squeeze(1)
            drift_db = drift_db + step_audio
        x = x * torch.pow(10.0, drift_db / 20.0)

        # 2. Spectral tilt perturbation (gentler for dfnet3 since pre-DFNet3 capture already applied mic coloration)
        freqs = self.freqs.to(device=device, dtype=dtype).unsqueeze(0)
        log_f = self.log_freq_norm.to(device=device, dtype=dtype).unsqueeze(0)
        tilt_span = 2.5 if is_df3 else 4.0
        tilt_db = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(-tilt_span, tilt_span)

        if is_df3:
            eq_db = (tilt_db * (log_f / 3.0)).clamp(-6.0, 6.0)
        else:
            box_center = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(250.0, 600.0)
            box_db = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(0.0, 5.0)
            box_bump = box_db * torch.exp(
                -0.5 * ((torch.log2(freqs.clamp_min(20.0) / box_center)) / 0.45).square()
            )
            hi_cutoff = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(6500.0, 14000.0)
            hi_cut_db = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(0.0, 7.0)
            hi_shelf = -hi_cut_db * torch.sigmoid((freqs - hi_cutoff) / 1400.0)
            eq_db = (tilt_db * (log_f / 3.0) + box_bump + hi_shelf).clamp(-14.0, 10.0)

        eq_gain = torch.pow(10.0, eq_db / 20.0).unsqueeze(-1)
        win = self.window.to(device=device, dtype=dtype)
        spec = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=win,
            center=True,
            return_complex=True,
        )
        x = torch.istft(
            spec * eq_gain,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=win,
            center=True,
            length=n_samples,
        )

        # 3. Small-room reflection tail ONLY for `general` profile (explicitly skipped for `dfnet3`)
        if not is_df3:
            room_mask = (torch.rand(bsz, device=device) < 0.65).to(dtype).unsqueeze(-1)
            ir_len = int(0.35 * self.sample_rate_hz)
            rt60 = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(0.12, 0.35)
            ir_t = torch.arange(ir_len, device=device, dtype=dtype).unsqueeze(0) / float(self.sample_rate_hz)
            decay = torch.exp(-6.907755 * ir_t / rt60)
            noise = torch.randn(bsz, ir_len, device=device, dtype=dtype)
            ir = noise * decay
            ir[:, : int(0.004 * self.sample_rate_hz)] = 0.0
            ir = ir / (torch.norm(ir, dim=-1, keepdim=True) + EPS)
            wet_mix = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(0.08, 0.28) * room_mask

            n_fft_conv = 1 << int(math.ceil(math.log2(n_samples + ir_len)))
            rev = torch.fft.irfft(
                torch.fft.rfft(x, n=n_fft_conv) * torch.fft.rfft(ir, n=n_fft_conv),
                n=n_fft_conv,
            )[:, :n_samples]
            x = x + wet_mix * rev

        peak = x.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        return torch.where(peak > 0.98, x * (0.98 / peak), x)


@torch.no_grad()
def apply_covariant_gain_aug(
    bgm_stereo: torch.Tensor,
    vocal_target_stereo: torch.Tensor,
    mix_target: torch.Tensor,
    span_db: float,
    min_db: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Applies identical joint dB gain scaling to BGM, vocal target, and mix target.

    Preserves the exact vocal-to-BGM loudness ratio and keeps `bgm_stereo` as a physically
    consistent loudness anchor while clamping upward gain to avoid clipping `mix_target` above
    `0.98` (below `DiffVoxConsole`'s `-1 dBFS` soft limiter ceiling). When `min_db` is set
    (e.g. `-6.5` with `span_db=2.5`), allows asymmetric downward target headroom so unclipped
    hot vocals up to `+11 dB` above target vocal level are represented during training.
    """
    low_db = float(min_db) if min_db is not None else -float(span_db)
    high_db = float(span_db)
    if low_db == 0.0 and high_db == 0.0:
        return bgm_stereo, vocal_target_stereo, mix_target
    if min_db is None and span_db <= 0.0:
        return bgm_stereo, vocal_target_stereo, mix_target
    lo = min(low_db, high_db)
    hi = max(low_db, high_db)
    joint_db = torch.empty(
        bgm_stereo.shape[0], 1, 1, device=bgm_stereo.device, dtype=bgm_stereo.dtype
    ).uniform_(lo, hi)
    raw_scale = torch.pow(10.0, joint_db / 20.0)
    mix_peak = mix_target.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-4)
    max_scale = (0.98 / mix_peak).clamp_min(1.0)
    joint_scale = torch.minimum(raw_scale, max_scale)
    return (
        bgm_stereo * joint_scale,
        vocal_target_stereo * joint_scale,
        mix_target * joint_scale,
    )


@torch.no_grad()
def apply_covariant_headroom_aug(
    vocal_mono: torch.Tensor,
    vocal_target_stereo: torch.Tensor,
    bgm_stereo: torch.Tensor,
    mix_target: torch.Tensor,
    min_db: float,
    max_db: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scales ALL 4 stems identically to create symmetric headroom without vocal/BGM ratio bias.

    Because `vocal_mono` scales together with `(vocal_target_stereo, bgm_stereo, mix_target)`,
    `E[vocal_mono / vocal_target] == 1.0` strictly (zero negative gain bias), while lowering
    baseline peaks so subsequent symmetric `±9.5 dB` vocal level perturbations avoid asymmetric
    `0.98` full-scale peak clipping.
    """
    lo = min(float(min_db), float(max_db))
    hi = max(float(min_db), float(max_db))
    if lo == 0.0 and hi == 0.0:
        return vocal_mono, vocal_target_stereo, bgm_stereo, mix_target
    joint_db = torch.empty(
        bgm_stereo.shape[0], 1, 1, device=bgm_stereo.device, dtype=bgm_stereo.dtype
    ).uniform_(lo, hi)
    raw_scale = torch.pow(10.0, joint_db / 20.0)
    mix_peak = mix_target.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-4)
    max_scale = (0.98 / mix_peak).clamp_min(1.0)
    joint_scale = torch.minimum(raw_scale, max_scale)
    return (
        vocal_mono * joint_scale.squeeze(1),
        vocal_target_stereo * joint_scale,
        bgm_stereo * joint_scale,
        mix_target * joint_scale,
    )


@torch.no_grad()
def apply_bgm_mid_masking_aug(
    bgm_stereo: torch.Tensor,
    vocal_mono: torch.Tensor,
    console: Any,
    max_boost_db: float,
    prob: float = 0.30,
    return_target: bool = False,
    linear_eq_only: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Applies vocal-activity-gated minimum-phase Mid-presence congestion to `bgm_stereo`.

    Uses `console._apply_min_phase_band_eq` with `console.bgm_cut_{real,imag}_basis` in reverse
    (`+syn_boost_db`) so `DiffVoxConsole`'s dynamic Mid carver (`-bgm_mid_cut_db`) is its exact
    minimum-phase inverse while leaving the Side channel untouched and keeping silent-vocal
    frames at `0 dB` (preserving the broadband loudness anchor). When `return_target=True`,
    returns `(bgm_out, syn_cut_target_db)` of shape `(B, T_frames, K)` for direct auxiliary
    supervision (`0.0` on clean studio items, `syn_boost_db` on Mid-congested karaoke items).
    """
    bsz, _, n_samples = bgm_stereo.shape
    device = bgm_stereo.device
    hop = int(console.hop_length)
    t_frames = max(1, n_samples // hop)
    num_bands = int(console.bgm_cut_real_basis.shape[0])
    target_cut_db = bgm_stereo.new_zeros((bsz, t_frames, num_bands), dtype=torch.float32)

    if max_boost_db <= 0.0 or prob <= 0.0:
        return (bgm_stereo, target_cut_db) if return_target else bgm_stereo
    sel = torch.rand(bsz, device=device) < float(prob)
    if not bool(sel.any().item()):
        return (bgm_stereo, target_cut_db) if return_target else bgm_stereo

    idx = sel.nonzero(as_tuple=True)[0]
    bgm_sub = bgm_stereo[idx]
    voc_sub = vocal_mono[idx]
    b_sub = int(idx.shape[0])

    v_pow = voc_sub.float().square().unsqueeze(1)
    env = F.avg_pool1d(v_pow, kernel_size=hop * 2, stride=hop, padding=hop)[..., :t_frames].sqrt()
    env = F.avg_pool1d(env, kernel_size=15, stride=1, padding=7)[..., :t_frames]
    ref = env.quantile(0.90, dim=-1, keepdim=True).clamp_min(1e-3)
    env_clean = (env - 1e-4).clamp_min(0.0)
    act = (env_clean / (0.35 * ref + env_clean + EPS)).clamp(0.0, 1.0).transpose(1, 2)  # (B_sub, T, 1)

    k_grid = torch.arange(num_bands, device=device, dtype=torch.float32).view(1, 1, num_bands)
    hi_center = max(0.6, float(max(1, num_bands - 1)) - 0.5)
    center_k = torch.empty(b_sub, 1, 1, device=device, dtype=torch.float32).uniform_(0.5, hi_center)
    band_prof = torch.exp(-0.5 * ((k_grid - center_k) / 1.15).square())
    lo_boost = min(1.0, float(max_boost_db))
    peak_db = torch.empty(b_sub, 1, 1, device=device, dtype=torch.float32).uniform_(
        lo_boost, float(max_boost_db)
    )
    syn_boost_db = peak_db * band_prof * act  # (B_sub, T, K)

    bgm_mid = 0.5 * (bgm_sub[:, 0, :] + bgm_sub[:, 1, :])
    bgm_side = 0.5 * (bgm_sub[:, 0, :] - bgm_sub[:, 1, :])
    hop_eq = (int(console.n_fft) // 4) if int(getattr(console, "console_version", 1)) >= 4 else hop
    bgm_mid_boosted = console._apply_min_phase_band_eq(
        bgm_mid,
        syn_boost_db.to(dtype=bgm_mid.dtype),
        console.bgm_cut_real_basis,
        console.bgm_cut_imag_basis,
        hop_length=hop_eq,
    )
    # Mild low-crest karaoke density cue on Mid ONLY during active singing (preserving RMS anchor)
    if not linear_eq_only and int(getattr(console, "console_version", 1)) >= 4:
        mid_rms = bgm_mid_boosted.float().square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-4)
        drive = 1.65 / (mid_rms * 3.2).clamp_min(1e-3)
        comp_mid = torch.tanh(bgm_mid_boosted.float() * drive) / drive
        comp_rms = comp_mid.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-4)
        comp_mid = comp_mid * (mid_rms / comp_rms)
        act_audio = F.interpolate(
            act.transpose(1, 2), size=n_samples, mode="linear", align_corners=True
        ).squeeze(1)
        bgm_mid_boosted = (
            bgm_mid_boosted.float() * (1.0 - 0.5 * act_audio) + comp_mid * (0.5 * act_audio)
        ).to(dtype=bgm_mid.dtype)

    bgm_sub_out = torch.stack([bgm_mid_boosted + bgm_side, bgm_mid_boosted - bgm_side], dim=1)
    pk = bgm_sub_out.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-4)
    bgm_sub_out = torch.where(pk > 0.98, bgm_sub_out * (0.98 / pk), bgm_sub_out)

    out = bgm_stereo.clone()
    out[idx] = bgm_sub_out
    target_cut_db[idx] = syn_boost_db
    return (out, target_cut_db) if return_target else out


@torch.no_grad()
def _windowed_sinc_resample_1d(x: torch.Tensor, target_len: int, half_taps: int = 8) -> torch.Tensor:
    """High-fidelity pure-PyTorch 16-tap Hann-windowed sinc resampler for `(C, L_in) -> (C, target_len)`.

    Preserves full `20 kHz` high-frequency air and exact linear stem superposition (`mix == bgm + vocal`).
    """
    src_len = x.shape[-1]
    if src_len == target_len:
        return x
    device = x.device
    x_f = x.float()
    ratio = float(src_len - 1) / float(max(1, target_len - 1))
    pos = torch.arange(target_len, device=device, dtype=torch.float32) * ratio  # (T_out,)
    center = torch.floor(pos).to(torch.long)  # (T_out,)
    frac = pos - center.to(torch.float32)  # [0, 1)

    offsets = torch.arange(-half_taps + 1, half_taps + 1, device=device, dtype=torch.long)  # (2K,)
    idx = (center.unsqueeze(-1) + offsets.unsqueeze(0)).clamp(0, src_len - 1)  # (T_out, 2K)
    dt = offsets.unsqueeze(0).to(torch.float32) - frac.unsqueeze(-1)  # (T_out, 2K)

    # Anti-aliasing cutoff when downsampling (ratio > 1.0)
    cutoff = min(1.0, 1.0 / max(ratio, 1e-6))
    sinc = torch.sinc(dt * cutoff)
    win = 0.5 * (1.0 + torch.cos(math.pi * dt / float(half_taps))) * (dt.abs() <= float(half_taps))
    w = sinc * win
    w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-8)  # (T_out, 2K)

    # Gather along time dim in chunks of 65536 output samples to keep memory tiny
    out = torch.empty((x_f.shape[0], target_len), device=device, dtype=torch.float32)
    step = 65536
    for s0 in range(0, target_len, step):
        s1 = min(target_len, s0 + step)
        gathered = x_f[:, idx[s0:s1]]  # (C, chunk, 2K)
        out[:, s0:s1] = (gathered * w[s0:s1].unsqueeze(0)).sum(dim=-1)
    return out.to(dtype=x.dtype)


@torch.no_grad()
def apply_covariant_varispeed(
    vocal_mono: torch.Tensor,
    vocal_target_stereo: torch.Tensor,
    bgm_stereo: torch.Tensor,
    mix_target: torch.Tensor,
    max_semitones: float,
    target_samples: int = 480_000,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Applies identical fractional varispeed pitch shift (`±max_semitones`) to a single song window.

    Operates on 1-sample tensors `(N,)`, `(2, N)`, `(2, N)`, `(2, N)` with `N >= target_samples`,
    returning exact `(target_samples,)` / `(2, target_samples)` slices with zero phase-vocoder
    artifacts and machine-precision stem linearity.
    """
    n_avail = min(
        vocal_mono.shape[-1],
        vocal_target_stereo.shape[-1],
        bgm_stereo.shape[-1],
        mix_target.shape[-1],
    )
    if max_semitones <= 0.0 or n_avail <= target_samples:
        start = 0
        if n_avail > target_samples:
            max_off = n_avail - target_samples
            start = int(torch.randint(0, max_off + 1, (1,), generator=rng).item())
        end = start + target_samples
        return (
            vocal_mono[start:end],
            vocal_target_stereo[:, start:end],
            bgm_stereo[:, start:end],
            mix_target[:, start:end],
        )

    u = float(torch.rand((1,), generator=rng).item())
    semi = (2.0 * u - 1.0) * float(max_semitones)
    rate = 2.0 ** (semi / 12.0)
    need = max(64, min(n_avail, int(round(target_samples * rate))))
    max_start = max(0, n_avail - need)
    start = int(torch.randint(0, max_start + 1, (1,), generator=rng).item()) if max_start > 0 else 0
    end = start + need

    stacked = torch.cat(
        [
            vocal_mono[start:end].unsqueeze(0),
            vocal_target_stereo[:, start:end],
            bgm_stereo[:, start:end],
            mix_target[:, start:end],
        ],
        dim=0,
    )  # (7, need)
    resampled = _windowed_sinc_resample_1d(stacked, target_samples)
    return resampled[0], resampled[1:3], resampled[3:5], resampled[5:7]


@torch.no_grad()
def apply_covariant_varispeed_batch(
    vocal_mono: torch.Tensor,
    vocal_target_stereo: torch.Tensor,
    bgm_stereo: torch.Tensor,
    mix_target: torch.Tensor,
    max_semitones: float,
    target_samples: int = 480_000,
    half_taps: int = 8,
    deterministic: bool = False,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched GPU/CPU 16-tap Hann-windowed sinc covariant varispeed supporting `int16` or float inputs.

    Accepts `(B, L)`, `(B, 2, L)`, `(B, 2, L)`, `(B, 2, L)` and returns float32 slices of exact length
    `target_samples` with identical pitch/rate shift across all 7 channels per batch item.
    """
    bsz = vocal_mono.shape[0]
    l_in = min(
        vocal_mono.shape[-1],
        vocal_target_stereo.shape[-1],
        bgm_stereo.shape[-1],
        mix_target.shape[-1],
    )
    stacked = torch.cat(
        [
            vocal_mono[:, :l_in].unsqueeze(1),
            vocal_target_stereo[:, :, :l_in],
            bgm_stereo[:, :, :l_in],
            mix_target[:, :, :l_in],
        ],
        dim=1,
    )  # (B, 7, L)
    is_i16 = stacked.dtype == torch.int16
    if not is_i16:
        stacked = stacked.float()

    device = stacked.device
    if deterministic or max_semitones <= 0.0 or l_in <= target_samples:
        if l_in < target_samples:
            out = torch.nn.functional.pad(stacked, (0, target_samples - l_in))
        elif deterministic or l_in == target_samples:
            out = stacked[:, :, :target_samples]
        else:
            max_off = l_in - target_samples
            starts = torch.floor(
                torch.rand((bsz, 1), device=device, dtype=torch.float32, generator=rng) * float(max_off + 1)
            ).to(torch.long).clamp(0, max_off)
            idx = starts + torch.arange(target_samples, device=device, dtype=torch.long).unsqueeze(0)
            out = torch.gather(stacked, dim=2, index=idx.unsqueeze(1).expand(bsz, 7, target_samples))
        if is_i16:
            out = out.to(torch.float32).mul_(1.0 / 32767.0)
        return out[:, 0, :], out[:, 1:3, :], out[:, 3:5, :], out[:, 5:7, :]

    u = torch.rand((bsz,), device=device, dtype=torch.float32, generator=rng)
    semi = (2.0 * u - 1.0) * float(max_semitones)
    rate = torch.pow(2.0, semi / 12.0)
    need = (float(target_samples) * rate).round().clamp(64.0, float(l_in))
    max_start = (float(l_in) - need).clamp_min(0.0)
    u_start = torch.rand((bsz,), device=device, dtype=torch.float32, generator=rng)
    start = torch.floor(u_start * (max_start + 1.0)).clamp(min=0.0)

    ratio = (need - 1.0) / float(max(1, target_samples - 1))  # (B,)
    ratio_col = ratio.unsqueeze(1)  # (B, 1)
    cutoff = torch.clamp(1.0 / ratio.clamp_min(1e-6), max=1.0).view(bsz, 1, 1)

    offsets = torch.arange(-half_taps + 1, half_taps + 1, device=device, dtype=torch.long)  # (2K,)
    offsets_v = offsets.view(1, 1, -1)
    offsets_f = offsets.to(torch.float32).view(1, 1, -1)
    two_k = int(offsets.numel())

    out = torch.empty((bsz, 7, target_samples), device=device, dtype=torch.float32)
    start_i = start.to(torch.long).unsqueeze(1)  # (B, 1)
    i16_scale = 1.0 / 32767.0
    step = 65_536
    for s0 in range(0, target_samples, step):
        s1 = min(target_samples, s0 + step)
        clen = s1 - s0
        t_grid = torch.arange(s0, s1, device=device, dtype=torch.float32).unsqueeze(0)  # (1, clen)
        pos_rel = t_grid * ratio_col  # (B, clen)
        center_rel = torch.floor(pos_rel).to(torch.long)
        frac = pos_rel - center_rel.to(torch.float32)
        center = start_i + center_rel

        idx = (center.unsqueeze(-1) + offsets_v).clamp(0, l_in - 1)  # (B, clen, 2K)
        dt = offsets_f - frac.unsqueeze(-1)  # (B, clen, 2K)
        sinc = torch.sinc(dt * cutoff)
        win = 0.5 * (1.0 + torch.cos(math.pi * dt / float(half_taps))) * (dt.abs() <= float(half_taps))
        w = sinc * win
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        if is_i16:
            w = w * i16_scale

        idx_flat = idx.reshape(bsz, 1, clen * two_k).expand(bsz, 7, clen * two_k)
        gathered = torch.gather(stacked, dim=2, index=idx_flat).view(bsz, 7, clen, two_k)
        if is_i16:
            gathered = gathered.to(torch.float32)
        out[:, :, s0:s1] = (gathered * w.unsqueeze(1)).sum(dim=-1)

    return out[:, 0, :], out[:, 1:3, :], out[:, 3:5, :], out[:, 5:7, :]


@torch.no_grad()
def unpack_audio_batch_on_device(
    batch: dict[str, Any],
    device: torch.device,
    *,
    max_semitones: float,
    target_samples: int,
    deterministic: bool = False,
    gpu_varispeed: bool = True,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transfers compact `int16` audio batch to `device`, derives omitted stems, and casts on GPU."""
    v_mono = batch["vocal_mono"]
    v_tgt = batch["vocal_stereo"]
    bgm_st = batch["bgm_stereo"]
    mix_tgt = batch["mix_stereo"]

    if v_mono.device != device:
        v_mono = v_mono.to(device, non_blocking=True)
    if v_tgt.device != device:
        v_tgt = v_tgt.to(device, non_blocking=True)
    if bgm_st.device != device:
        bgm_st = bgm_st.to(device, non_blocking=True)
    if mix_tgt.device != device:
        mix_tgt = mix_tgt.to(device, non_blocking=True)

    derive_voc = batch.get("derive_voc_mono")
    has_derive_voc = batch.get("_has_derive_voc")
    if derive_voc is not None:
        if has_derive_voc is None:
            has_derive_voc = bool(derive_voc.any().item())
        if has_derive_voc and v_tgt.dtype == torch.int16:
            dv_mask = (
                derive_voc
                if derive_voc.device == device
                else derive_voc.to(device, non_blocking=True)
            ).unsqueeze(-1)
            derived_v = ((v_tgt[:, 0].to(torch.int32) + v_tgt[:, 1].to(torch.int32)) >> 1).to(
                torch.int16
            )
            v_mono = torch.where(dv_mask, derived_v, v_mono)

    derive_mix = batch.get("derive_mix")
    has_derive_mix = batch.get("_has_derive_mix")
    if derive_mix is not None:
        if has_derive_mix is None:
            has_derive_mix = bool(derive_mix.any().item())
        if has_derive_mix and bgm_st.dtype == torch.int16:
            dm_mask = (
                derive_mix
                if derive_mix.device == device
                else derive_mix.to(device, non_blocking=True)
            ).view(-1, 1, 1)
            derived_m = (bgm_st.to(torch.int32) + v_tgt.to(torch.int32)).clamp_(
                -32767, 32767
            ).to(torch.int16)
            mix_tgt = torch.where(dm_mask, derived_m, mix_tgt)

    if gpu_varispeed:
        return apply_covariant_varispeed_batch(
            v_mono,
            v_tgt,
            bgm_st,
            mix_tgt,
            max_semitones=max_semitones,
            target_samples=target_samples,
            deterministic=deterministic,
            rng=rng,
        )

    i16_scale = 1.0 / 32767.0
    if v_mono.dtype == torch.int16:
        v_mono = v_mono.to(torch.float32).mul_(i16_scale)
    if v_tgt.dtype == torch.int16:
        v_tgt = v_tgt.to(torch.float32).mul_(i16_scale)
    if bgm_st.dtype == torch.int16:
        bgm_st = bgm_st.to(torch.float32).mul_(i16_scale)
    if mix_tgt.dtype == torch.int16:
        mix_tgt = mix_tgt.to(torch.float32).mul_(i16_scale)
    return v_mono, v_tgt, bgm_st, mix_tgt
