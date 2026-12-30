# SPDX-License-Identifier: Apache-2.0
"""DiffVoxConsole: GPU-vectorized, fully differentiable 48 kHz stereo mixing console."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from voxglue.config import VoxGlueConfig
from voxglue.model import decode_global_params

EPS = 1e-8
LIMITER_CEILING = 10.0 ** (-1.0 / 20.0)  # -1.0 dBFS (~0.8913)
LOG10_OVER_20 = math.log(10.0) / 20.0


def build_log_freq_basis(
    sample_rate_hz: int,
    n_fft: int,
    centers_hz: list[float] | tuple[float, ...],
) -> torch.Tensor:
    """Builds smooth triangular log-frequency EQ basis of shape `(num_bands, n_freqs)`."""
    n_freqs = n_fft // 2 + 1
    freqs = torch.linspace(0.0, float(sample_rate_hz) * 0.5, n_freqs)
    log_f = torch.log2(freqs.clamp_min(20.0))
    log_c = torch.log2(torch.tensor(list(centers_hz), dtype=torch.float32).clamp_min(20.0))

    num_bands = len(centers_hz)
    basis = torch.zeros(num_bands, n_freqs, dtype=torch.float32)
    for i in range(num_bands):
        left = log_c[i - 1] if i > 0 else log_c[i] - (log_c[i + 1] - log_c[i])
        center = log_c[i]
        right = log_c[i + 1] if i + 1 < num_bands else log_c[i] + (log_c[i] - log_c[i - 1])
        up = (log_f - left) / (center - left).clamp_min(1e-4)
        down = (right - log_f) / (right - center).clamp_min(1e-4)
        tri = torch.minimum(up, down).clamp_min(0.0)
        # Keep edge bands smoothly extended as gentle shelves
        if i == 0:
            tri = torch.where(log_f < center, torch.ones_like(tri), tri)
        if i == num_bands - 1:
            tri = torch.where(log_f > center, torch.ones_like(tri), tri)
        basis[i] = tri
    return basis


def build_min_phase_bases(
    sample_rate_hz: int,
    n_fft: int,
    centers_hz: list[float] | tuple[float, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precomputes linear minimum-phase cepstral basis `(real_basis, imag_basis)` of shape `(K, n_freqs)`.

    Because `rfft(irfft(log_mag) * lifter)` is strictly linear in frequency, projecting `band_gains_db`
    directly against `(real_basis, imag_basis)` produces the exact minimum-phase log-magnitude and
    phase response with zero runtime cepstral FFT calls.
    """
    mag_basis = build_log_freq_basis(sample_rate_hz, n_fft, centers_hz) * LOG10_OVER_20
    lifter = torch.zeros(n_fft, dtype=torch.float32)
    lifter[0] = 1.0
    lifter[1 : n_fft // 2] = 2.0
    lifter[n_fft // 2] = 1.0
    cep = torch.fft.irfft(mag_basis.float(), n=n_fft, dim=-1)
    min_p = torch.fft.rfft(cep * lifter, n=n_fft, dim=-1)
    return min_p.real.float().contiguous(), min_p.imag.float().contiguous()


def _smooth_conv_len(min_len: int) -> int:
    """Rounds FFT length up to a smooth multiple of 65536 (fast in cuFFT and PocketFFT)."""
    if min_len <= 4096:
        return 1 << int(math.ceil(math.log2(max(min_len, 2))))
    if min_len <= 65536:
        return 1 << int(math.ceil(math.log2(min_len)))
    block = 65536
    return ((min_len + block - 1) // block) * block


def differentiable_soft_limit(x: torch.Tensor, ceiling: float = LIMITER_CEILING) -> torch.Tensor:
    """Transparent soft limiter below `0.75 * ceiling` curving smoothly to `ceiling`."""
    knee = 0.75 * ceiling
    headroom = ceiling - knee
    mag = x.abs()
    excess = (mag - knee).clamp_min(0.0)
    limited_mag = torch.where(
        mag <= knee,
        mag,
        knee + headroom * torch.tanh(excess / headroom),
    )
    return torch.sign(x) * limited_mag


class DiffVoxConsole(nn.Module):
    """Differentiable stereo mixing desk mapping `VoxGlueNet` curves onto raw audio stems.

    Processing stages:
      1. 12-band dynamic minimum-phase STFT vocal EQ
      2. 50 Hz vocal rider + vectorized soft-knee optical compressor
      3. 8-tap stereo early reflections + vocal-ducked multi-band damped FDN-style reverb
      4. 8-band dynamic minimum-phase Mid-channel BGM pocket carver (Side untouched)
      5. Linked stereo bus glue compressor + subtle saturation + `-1.0 dBFS` soft limiter
    """

    def __init__(
        self,
        cfg: VoxGlueConfig | None = None,
        reverb_ir_sec: float = 2.0,
        compile_time_domain: bool | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or VoxGlueConfig()
        sr = self.cfg.audio.sample_rate_hz
        n_fft = self.cfg.audio.n_fft
        self.sample_rate_hz = sr
        self.n_fft = n_fft
        self.hop_length = self.cfg.audio.hop_length
        self.env_hop = max(1, sr // 100)  # 10 ms RMS envelope frames
        self.console_version = int(self.cfg.model.console_version)
        self.console_v43 = bool(self.cfg.model.console_v43)
        self._compile_time_domain_pref = compile_time_domain
        self.time_domain_compiled = False
        self._compile_attempted = False
        self._compiled_vocal_td: Any = None
        self._compiled_bus_td: Any = None

        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        # Non-persistent 31-tap Blackman-windowed sinc 5.2 kHz low-pass FIR for v4.3/v5 De-Esser
        t_lp = torch.arange(-15, 16, dtype=torch.float32)
        blackman31 = torch.blackman_window(31, periodic=False, dtype=torch.float32)
        fc_lp = 5200.0 / float(sr)
        lp31 = 2.0 * fc_lp * torch.sinc(2.0 * fc_lp * t_lp) * blackman31
        lp31 = lp31 / lp31.sum().clamp_min(EPS)
        self.register_buffer("deess_lp31", lp31.view(1, 1, 31), persistent=False)

        # Non-persistent 31-tap Blackman-windowed sinc 2.8 kHz low-pass FIR for v5 Harmonic Air Exciter
        fc_ex = 2800.0 / float(sr)
        ex_lp31 = 2.0 * fc_ex * torch.sinc(2.0 * fc_ex * t_lp) * blackman31
        ex_lp31 = ex_lp31 / ex_lp31.sum().clamp_min(EPS)
        self.register_buffer("exciter_lp31", ex_lp31.view(1, 1, 31), persistent=False)
        v_real, v_imag = build_min_phase_bases(sr, n_fft, self.cfg.bands.vocal_eq_centers_hz)
        b_real, b_imag = build_min_phase_bases(sr, n_fft, self.cfg.bands.bgm_mid_cut_centers_hz)
        self.register_buffer("vocal_eq_real_basis", v_real, persistent=False)
        self.register_buffer("vocal_eq_imag_basis", v_imag, persistent=False)
        self.register_buffer("bgm_cut_real_basis", b_real, persistent=False)
        self.register_buffer("bgm_cut_imag_basis", b_imag, persistent=False)

        # Fixed decorrelated stereo reverb noise carriers (deterministic across runs)
        ir_len = max(512, int(round(reverb_ir_sec * sr)))
        self.ir_len = ir_len
        gen = torch.Generator().manual_seed(20261224)
        raw_l = torch.randn(ir_len, generator=gen)
        raw_r = torch.randn(ir_len, generator=gen)
        # Pre-delay (28 ms) fade-in for crisp dry vocal transients
        predelay = int(0.028 * sr)
        t_ir = torch.arange(ir_len, dtype=torch.float32) / float(sr)
        onset = torch.clamp((torch.arange(ir_len, dtype=torch.float32) - float(predelay)) / (0.015 * sr), 0.0, 1.0)
        # Split carriers into low/mid (< 3.5 kHz) and high (>= 3.5 kHz) using FFT mask
        n_ir_fft = _smooth_conv_len(ir_len)
        freqs_ir = torch.linspace(0.0, float(sr) * 0.5, n_ir_fft // 2 + 1)
        hi_mask = torch.sigmoid((freqs_ir - 3500.0) / 800.0)
        lo_mask = 1.0 - hi_mask
        if self.console_version >= 4:
            # Abbey Road Reverb Trick (Issue #6.2): 220 Hz low-cut + 6.5 kHz smooth sibilance high-cut
            hp_abbey = 1.0 / torch.sqrt(1.0 + torch.pow(220.0 / freqs_ir.clamp_min(1.0), 4.0))
            lp_abbey = 1.0 / torch.sqrt(1.0 + torch.pow(freqs_ir / 6500.0, 4.0))
            abbey_mask = hp_abbey * lp_abbey
            lo_mask = lo_mask * abbey_mask
            hi_mask = hi_mask * abbey_mask

        def _split_carrier(noise: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            spec = torch.fft.rfft(noise, n=n_ir_fft)
            lo = torch.fft.irfft(spec * lo_mask, n=n_ir_fft)[:ir_len] * onset
            hi = torch.fft.irfft(spec * hi_mask, n=n_ir_fft)[:ir_len] * onset
            lo = lo / (lo.norm() + EPS)
            hi = hi / (hi.norm() + EPS)
            return lo, hi

        lo_l, hi_l = _split_carrier(raw_l)
        lo_r, hi_r = _split_carrier(raw_r)
        self.register_buffer("rev_lo_l", lo_l, persistent=False)
        self.register_buffer("rev_hi_l", hi_l, persistent=False)
        self.register_buffer("rev_lo_r", lo_r, persistent=False)
        self.register_buffer("rev_hi_r", hi_r, persistent=False)
        self.register_buffer("rev_t", t_ir, persistent=False)

        # Decorrelated 8-tap stereo early reflection delays (ms) and gains
        er_taps_l = [(11.4, 0.42), (18.5, -0.31), (27.6, 0.24), (37.2, 0.17)]
        er_taps_r = [(12.8, 0.40), (20.4, 0.30), (30.0, -0.23), (39.0, 0.16)]
        er_ir = torch.zeros(2, ir_len, dtype=torch.float32)
        for ms, g in er_taps_l:
            idx = min(ir_len - 1, max(1, int(round(ms * 0.001 * sr))))
            er_ir[0, idx] = g
        for ms, g in er_taps_r:
            idx = min(ir_len - 1, max(1, int(round(ms * 0.001 * sr))))
            er_ir[1, idx] = g
        if self.console_version >= 4:
            lp_er = 1.0 / torch.sqrt(1.0 + torch.pow(freqs_ir / 6500.0, 4.0))
            er_spec = torch.fft.rfft(er_ir, n=n_ir_fft)
            er_ir = torch.fft.irfft(er_spec * lp_er.unsqueeze(0), n=n_ir_fft)[:, :ir_len]
        self.register_buffer("er_ir", er_ir, persistent=False)

    def _apply_min_phase_band_eq(
        self,
        mono: torch.Tensor,
        band_gains_db: torch.Tensor,
        real_basis: torch.Tensor,
        imag_basis: torch.Tensor,
        hop_length: int | None = None,
    ) -> torch.Tensor:
        """Applies time-varying minimum-phase EQ from band gains `(B, T_eq, K)` to `mono (B, N)`."""
        _, n_samples = mono.shape
        hop = self.hop_length if hop_length is None else int(hop_length)
        win = self.window.to(device=mono.device, dtype=mono.dtype)
        spec = torch.stft(
            mono,
            n_fft=self.n_fft,
            hop_length=hop,
            win_length=self.n_fft,
            window=win,
            center=True,
            return_complex=True,
        )  # (B, F, T_stft)
        t_stft = spec.shape[-1]

        # Interpolate compact band curves (B, K, T_eq) -> (B, K, T_stft) then project via matmul
        gains_t = F.interpolate(
            band_gains_db.transpose(1, 2), size=t_stft, mode="linear", align_corners=True
        ).transpose(1, 2)  # (B, T_stft, K)

        rb = real_basis.to(device=mono.device, dtype=torch.float32)
        ib = imag_basis.to(device=mono.device, dtype=torch.float32)
        g_fp32 = gains_t.float()
        log_mag = torch.matmul(g_fp32, rb).clamp(-6.0, 6.0)  # (B, T_stft, F)
        phase = torch.matmul(g_fp32, ib)
        mag = torch.exp(log_mag)
        h_complex = torch.complex(mag * torch.cos(phase), mag * torch.sin(phase))
        h_complex = h_complex.transpose(1, 2).to(dtype=spec.dtype)

        return torch.istft(
            spec * h_complex,
            n_fft=self.n_fft,
            hop_length=hop,
            win_length=self.n_fft,
            window=win,
            center=True,
            length=n_samples,
        )

    def _apply_deesser(
        self,
        mono: torch.Tensor,
        deess_strength: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Relative-threshold split-band differentiable De-Esser (v4 / v4.3 / v5 neural-steered).

        In v4.3+ (`console_v43=True` or `console_version >= 5`), uses a 31-tap Blackman-windowed
        sinc 5.2 kHz crossover plus scale-invariant relative gate (`bd_p90 - 26 dB`) for clean
        vowel bypass and exact `±30 dB` level invariance. In v5, `deess_strength` scales dynamic
        sensitivity in `[0.15, 1.35]` (clamped to `[0, 8.0] dB`).
        """
        bsz, n_samples = mono.shape
        use_v43 = bool(self.console_v43 or self.console_version >= 5)
        if use_v43:
            k_lp = self.deess_lp31.to(device=mono.device, dtype=mono.dtype)
            x_body = F.conv1d(
                F.pad(mono.unsqueeze(1), (15, 15), mode="reflect"), k_lp
            ).squeeze(1)
        else:
            x_body = F.avg_pool1d(
                F.pad(mono.unsqueeze(1), (4, 4), mode="reflect"), kernel_size=9, stride=1
            ).squeeze(1)
        x_hi = mono - x_body

        hop = self.env_hop
        t_env = (n_samples + hop - 1) // hop
        pad_len = t_env * hop - n_samples
        hi_pad = F.pad(x_hi, (0, pad_len)) if pad_len > 0 else x_hi
        bd_pad = F.pad(x_body, (0, pad_len)) if pad_len > 0 else x_body

        rms_hi = torch.sqrt(hi_pad.view(bsz, t_env, hop).square().mean(dim=-1).clamp_min(EPS))
        rms_bd = torch.sqrt(bd_pad.view(bsz, t_env, hop).square().mean(dim=-1).clamp_min(EPS))
        tau = torch.full((bsz,), 8.0, device=mono.device, dtype=torch.float32)
        env_hi = self._causal_exp_smooth(rms_hi, tau).clamp_min(1e-6)
        env_bd = self._causal_exp_smooth(rms_bd, tau).clamp_min(1e-6)

        hi_db = 20.0 * torch.log10(env_hi)
        bd_db = 20.0 * torch.log10(env_bd)
        if use_v43:
            bd_p90 = torch.quantile(bd_db.float(), 0.90, dim=-1, keepdim=True).to(dtype=bd_db.dtype)
            gate = torch.sigmoid((hi_db - (bd_p90 - 26.0)) / 2.5)
        else:
            gate = torch.sigmoid((hi_db - (-38.0)) / 2.5)
        excess = F.relu((hi_db - bd_db) - 1.5)
        if deess_strength is not None:
            strength = deess_strength.float().clamp(0.15, 1.35).unsqueeze(-1).to(dtype=excess.dtype)
            gr_deess_db = (0.65 * strength * excess * gate).clamp(0.0, 8.0)
        else:
            gr_deess_db = (0.65 * excess * gate).clamp(0.0, 6.5)
        g_hi = F.interpolate(
            torch.pow(10.0, -gr_deess_db / 20.0).unsqueeze(1),
            size=n_samples,
            mode="linear",
            align_corners=True,
        ).squeeze(1)
        return x_body + x_hi * g_hi.to(dtype=mono.dtype)

    def _apply_transient_shaper(
        self,
        mono: torch.Tensor,
        transient_punch: torch.Tensor,
    ) -> torch.Tensor:
        """Scale-invariant differential-envelope Transient Designer (Console v5).

        Boosts crisp consonant attacks (`transient_punch > 0`) or tames harsh close-mic plosives
        (`transient_punch < 0`) strictly via the scale-invariant ratio `fast_rms(5ms) / slow_rms(55ms)`.
        Reduces to exact `0.000 dB` identity when `transient_punch == 0`.
        """
        bsz, n_samples = mono.shape
        hop = self.env_hop
        t_env = (n_samples + hop - 1) // hop
        pad_len = t_env * hop - n_samples
        padded = F.pad(mono, (0, pad_len)) if pad_len > 0 else mono
        rms = torch.sqrt(padded.view(bsz, t_env, hop).square().mean(dim=-1).clamp_min(EPS))

        fast_env = self._causal_exp_smooth(
            rms, torch.full((bsz,), 5.0, device=mono.device, dtype=torch.float32)
        ).clamp_min(1e-6)
        slow_env = self._causal_exp_smooth(
            rms, torch.full((bsz,), 55.0, device=mono.device, dtype=torch.float32)
        ).clamp_min(1e-6)

        fast_db = 20.0 * torch.log10(fast_env.float())
        slow_db = 20.0 * torch.log10(slow_env.float())
        slow_p90 = torch.quantile(slow_db, 0.90, dim=-1, keepdim=True)
        act_gate = torch.sigmoid((slow_db - (slow_p90 - 30.0)) / 3.0)
        diff_db = (fast_db - slow_db).clamp(-6.0, 6.0) * act_gate

        punch = transient_punch.float().clamp(-0.45, 0.65).unsqueeze(-1)
        tr_gain_db = punch * 4.5 * torch.tanh(diff_db / 3.5)
        tr_gain = F.interpolate(
            torch.pow(10.0, tr_gain_db / 20.0).unsqueeze(1),
            size=n_samples,
            mode="linear",
            align_corners=True,
        ).squeeze(1)
        return mono * tr_gain.to(dtype=mono.dtype)

    def _apply_harmonic_exciter(
        self,
        mono: torch.Tensor,
        exciter_drive: torch.Tensor,
    ) -> torch.Tensor:
        """Scale-invariant asymmetric tube/tape high-band Harmonic Air Exciter (Console v5).

        Splits signal at 2.8 kHz via 31-tap Blackman-sinc FIR, normalizes high band by its
        90th-percentile 10 ms RMS `s_ref` (ensuring exact `±30 dB` 1-homogeneity / level invariance),
        synthesizes even (DC-free `u^2`) + odd (`tanh(1.6 u)`) upper harmonics, and high-passes the
        residual again so zero sub-2.8 kHz intermodulation mud leaks into the vocal body.
        """
        bsz, n_samples = mono.shape
        k_lp = self.exciter_lp31.to(device=mono.device, dtype=mono.dtype)
        x_lo = F.conv1d(
            F.pad(mono.unsqueeze(1), (15, 15), mode="reflect"), k_lp
        ).squeeze(1)
        x_hi = mono - x_lo

        hop = self.env_hop
        t_env = (n_samples + hop - 1) // hop
        pad_len = t_env * hop - n_samples
        hi_pad = F.pad(x_hi, (0, pad_len)) if pad_len > 0 else x_hi
        mono_pad = F.pad(mono, (0, pad_len)) if pad_len > 0 else mono

        rms_hi = torch.sqrt(hi_pad.view(bsz, t_env, hop).square().mean(dim=-1).clamp_min(EPS))
        rms_full = torch.sqrt(mono_pad.view(bsz, t_env, hop).square().mean(dim=-1).clamp_min(EPS))
        s_hi_q = torch.quantile(rms_hi.float(), 0.90, dim=-1, keepdim=True)
        s_full_q = torch.quantile(rms_full.float(), 0.90, dim=-1, keepdim=True)
        s_ref = torch.maximum(s_hi_q, 0.02 * s_full_q).clamp_min(1e-6)  # (B, 1)

        u = (x_hi.float() / s_ref).clamp(-6.0, 6.0)
        h_odd = torch.tanh(1.6 * u)
        e_sq = torch.tanh(1.2 * u * u)
        h_even = e_sq - e_sq.mean(dim=-1, keepdim=True)
        h_mix = (0.65 * h_odd + 0.35 * h_even).to(dtype=mono.dtype)

        h_clean = h_mix - F.conv1d(
            F.pad(h_mix.unsqueeze(1), (15, 15), mode="reflect"), k_lp
        ).squeeze(1)
        drive = exciter_drive.float().clamp(0.0, 0.55).unsqueeze(-1)
        return mono + (drive * s_ref * h_clean.float()).to(dtype=mono.dtype)

    def _causal_exp_smooth(self, x: torch.Tensor, tau_ms: torch.Tensor) -> torch.Tensor:
        """Applies per-batch differentiable causal exponential smoothing on `(B, T)` at 100 Hz."""
        k_len = 48  # 480 ms smoothing support at 10 ms frame step
        lags = torch.arange(k_len - 1, -1, -1, device=x.device, dtype=torch.float32) * 10.0
        tau = tau_ms.float().clamp(min=2.0).unsqueeze(-1)  # (B, 1)
        kernels = torch.exp(-lags.unsqueeze(0) / tau)
        kernels = kernels / kernels.sum(dim=-1, keepdim=True).clamp_min(EPS)  # (B, k_len)
        x_pad = F.pad(x.float(), (k_len - 1, 0), mode="replicate")  # (B, T + k_len - 1)
        x_unf = x_pad.unfold(dimension=-1, size=k_len, step=1)  # (B, T, k_len)
        y = torch.bmm(x_unf, kernels.unsqueeze(-1)).squeeze(-1)  # (B, T)
        return y.to(dtype=x.dtype)

    def _apply_compressor(
        self,
        mono: torch.Tensor,
        thresh_db: torch.Tensor,
        ratio: torch.Tensor,
        attack_ms: torch.Tensor,
        release_ms: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized soft-knee feed-forward compressor returning `(compressed, activity_env)`."""
        bsz, n_samples = mono.shape
        hop = self.env_hop
        t_env = (n_samples + hop - 1) // hop
        pad_len = t_env * hop - n_samples
        padded = F.pad(mono, (0, pad_len)) if pad_len > 0 else mono
        rms = torch.sqrt(padded.view(bsz, t_env, hop).square().mean(dim=-1).clamp_min(EPS))

        # Differentiable dual-ballistic envelope blend (fast attack + smooth release)
        fast_rms = self._causal_exp_smooth(rms, attack_ms)
        slow_rms = self._causal_exp_smooth(rms, release_ms)
        env_rms = torch.maximum(fast_rms, slow_rms * 0.92).clamp_min(1e-6)

        env_db = 20.0 * torch.log10(env_rms)
        over = env_db - thresh_db.unsqueeze(-1)
        slope = (1.0 - 1.0 / ratio.clamp_min(1.01)).unsqueeze(-1)
        gr_db = torch.where(
            over <= -3.0,
            torch.zeros_like(over),
            torch.where(
                over < 3.0,
                slope * (over + 3.0).square() / 12.0,
                slope * over,
            ),
        ).clamp(0.0, 18.0)

        # Gentle automatic makeup keeping average loudness anchored around target
        if self.console_v43 or self.console_version >= 5:
            act_mask = (gr_db > 0.25).to(dtype=gr_db.dtype)
            act_den = act_mask.sum(dim=-1, keepdim=True)
            gr_act_mean = (gr_db * act_mask).sum(dim=-1, keepdim=True) / act_den.clamp_min(1.0)
            makeup_db = torch.where(
                act_den >= 1.0,
                (0.24 * gr_act_mean).clamp(0.0, 5.0),
                torch.zeros_like(gr_act_mean),
            )
        else:
            makeup_db = (0.35 * gr_db.mean(dim=-1, keepdim=True)).clamp(0.0, 5.0)
        gain_env = torch.pow(10.0, (makeup_db - gr_db) / 20.0)
        gain_audio = F.interpolate(
            gain_env.unsqueeze(1), size=n_samples, mode="linear", align_corners=True
        ).squeeze(1)

        # Normalized vocal activity envelope for reverb ducking
        ref_rms = rms.quantile(0.90, dim=-1, keepdim=True).clamp_min(1e-3)
        activity = (fast_rms / (0.35 * ref_rms + fast_rms)).clamp(0.0, 1.0)
        return mono * gain_audio, activity

    def _convolve_reverb_fft(
        self,
        vocal_comp: torch.Tensor,
        er_send: torch.Tensor,
        reverb_send: torch.Tensor,
        rt60_s: torch.Tensor,
        damp_ratio: torch.Tensor,
    ) -> torch.Tensor:
        """Computes wet 8-tap stereo ER + damped late reverb via cuFFT `(B, 2, N)`."""
        bsz, n_samples = vocal_comp.shape
        device = vocal_comp.device
        dtype = vocal_comp.dtype
        ir_len = self.ir_len

        t = self.rev_t.to(device=device, dtype=torch.float32).unsqueeze(0)  # (1, L_ir)
        rt60 = rt60_s.float().clamp(0.25, 3.0).unsqueeze(-1)
        damp = damp_ratio.float().clamp(0.15, 0.95).unsqueeze(-1)

        decay_lo = torch.exp(-6.907755 * t / rt60)
        decay_hi = torch.exp(-6.907755 * t / (rt60 * damp))

        late_l = self.rev_lo_l.to(device) * decay_lo + self.rev_hi_l.to(device) * decay_hi
        late_r = self.rev_lo_r.to(device) * decay_lo + self.rev_hi_r.to(device) * decay_hi
        # Normalize late energy so `reverb_send` stays perceptually consistent across RT60s
        late_l = late_l / (late_l.norm(dim=-1, keepdim=True) + EPS)
        late_r = late_r / (late_r.norm(dim=-1, keepdim=True) + EPS)
        late_ir = torch.stack([late_l, late_r], dim=1)  # (B, 2, L_ir)

        er_ir = self.er_ir.to(device=device, dtype=torch.float32).unsqueeze(0)
        combined_ir = (
            er_send.float().view(bsz, 1, 1) * er_ir
            + reverb_send.float().view(bsz, 1, 1) * late_ir
        )

        n_fft_conv = _smooth_conv_len(n_samples + ir_len)
        v_fft = torch.fft.rfft(vocal_comp.float(), n=n_fft_conv).unsqueeze(1)  # (B, 1, K)
        ir_fft = torch.fft.rfft(combined_ir, n=n_fft_conv)  # (B, 2, K)
        return torch.fft.irfft(v_fft * ir_fft, n=n_fft_conv)[:, :, :n_samples].to(dtype=dtype)

    def _apply_space_and_duck(
        self,
        vocal_comp: torch.Tensor,
        activity_env: torch.Tensor,
        er_send: torch.Tensor,
        reverb_send: torch.Tensor,
        rt60_s: torch.Tensor,
        damp_ratio: torch.Tensor,
    ) -> torch.Tensor:
        """Applies 8-tap stereo ER + vocal-ducked multi-band damped reverb -> `(B, 2, N)`."""
        bsz, n_samples = vocal_comp.shape
        device = vocal_comp.device
        wet = self._convolve_reverb_fft(vocal_comp, er_send, reverb_send, rt60_s, damp_ratio)

        # Gentle self-ducking on wet reverb while actively singing (~0..-3.5 dB)
        duck_env = self._causal_exp_smooth(activity_env, torch.full((bsz,), 120.0, device=device))
        duck_db = -3.5 * duck_env
        duck_gain = torch.pow(10.0, duck_db / 20.0)
        duck_audio = F.interpolate(
            duck_gain.unsqueeze(1), size=n_samples, mode="linear", align_corners=True
        )
        dry_stereo = vocal_comp.unsqueeze(1).expand(bsz, 2, n_samples)
        return dry_stereo + wet * duck_audio

    def _apply_bus_glue(self, stereo: torch.Tensor) -> torch.Tensor:
        """Applies linked stereo slow-attack bus glue compression + subtle warmth."""
        bsz, _, n_samples = stereo.shape
        hop = self.env_hop
        t_env = (n_samples + hop - 1) // hop
        pad_len = t_env * hop - n_samples
        padded = F.pad(stereo, (0, pad_len)) if pad_len > 0 else stereo
        rms = torch.sqrt(
            padded.view(bsz, 2, t_env, hop).square().mean(dim=(1, 3)).clamp_min(EPS)
        )
        tau_bus = torch.full((bsz,), 65.0, device=stereo.device, dtype=torch.float32)
        env = self._causal_exp_smooth(rms, tau_bus).clamp_min(1e-6)
        over_db = 20.0 * torch.log10(env) - (-13.5)
        slope = 1.0 - 1.0 / 1.65
        gr_db = torch.where(
            over_db <= -3.0,
            torch.zeros_like(over_db),
            torch.where(
                over_db < 3.0,
                slope * (over_db + 3.0).square() / 12.0,
                slope * over_db,
            ),
        ).clamp(0.0, 2.2)
        if self.console_version >= 4:
            # Issue #6.1: proportional makeup only (exact 0.00 dB gain when gr_db == 0)
            gain_env = torch.pow(10.0, (-0.65 * gr_db) / 20.0)
            gain_audio = F.interpolate(
                gain_env.unsqueeze(1), size=n_samples, mode="linear", align_corners=True
            )
            glued = stereo * gain_audio
            # Unity small-signal derivative tanh'(0)==1.0 -> exact 0.000 dB idle gain
            return glued + 0.04 * (torch.tanh(glued) - glued)
        gain_env = torch.pow(10.0, (0.6 - gr_db) / 20.0)
        gain_audio = F.interpolate(
            gain_env.unsqueeze(1), size=n_samples, mode="linear", align_corners=True
        )
        glued = stereo * gain_audio
        return glued + 0.03 * (torch.tanh(1.15 * glued) - glued)

    def _vocal_time_domain_chain_impl(
        self,
        vocal_eq: torch.Tensor,
        rider_db: torch.Tensor,
        comp_thresh_db: torch.Tensor,
        comp_ratio: torch.Tensor,
        comp_attack_ms: torch.Tensor,
        comp_release_ms: torch.Tensor,
        deess_strength: torch.Tensor | None,
        transient_punch: torch.Tensor | None,
        exciter_drive: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure real-valued sample-wise vocal time-domain chain fused by `torch.compile`."""
        _, n_samples = vocal_eq.shape
        if self.console_version >= 4:
            vocal_eq = self._apply_deesser(
                vocal_eq,
                deess_strength=deess_strength if self.console_version >= 5 else None,
            )

        rider_audio = F.interpolate(
            rider_db.transpose(1, 2), size=n_samples, mode="linear", align_corners=True
        ).squeeze(1)
        vocal_ridden = vocal_eq * torch.pow(10.0, rider_audio / 20.0)
        vocal_comp, activity = self._apply_compressor(
            vocal_ridden,
            thresh_db=comp_thresh_db,
            ratio=comp_ratio,
            attack_ms=comp_attack_ms,
            release_ms=comp_release_ms,
        )

        if self.console_version >= 5:
            if transient_punch is not None:
                vocal_comp = self._apply_transient_shaper(vocal_comp, transient_punch)
            if exciter_drive is not None:
                vocal_comp = self._apply_harmonic_exciter(vocal_comp, exciter_drive)
        return vocal_comp, activity

    def _post_fft_stereo_bus_chain_impl(
        self,
        vocal_comp: torch.Tensor,
        wet_reverb: torch.Tensor,
        activity_env: torch.Tensor,
        vocal_gain_db: torch.Tensor,
        bgm_mid_carved: torch.Tensor,
        bgm_side: torch.Tensor,
        bgm_gain_db: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure real-valued post-FFT stereo ducking, M/S remix, bus glue, saturation, and limiter."""
        bsz, n_samples = vocal_comp.shape
        duck_env = self._causal_exp_smooth(
            activity_env, torch.full((bsz,), 120.0, device=vocal_comp.device, dtype=torch.float32)
        )
        duck_gain = torch.pow(10.0, (-3.5 * duck_env) / 20.0)
        duck_audio = F.interpolate(
            duck_gain.unsqueeze(1), size=n_samples, mode="linear", align_corners=True
        )
        v_gain = torch.pow(10.0, vocal_gain_db / 20.0).view(bsz, 1, 1)
        vocal_wet = (
            vocal_comp.unsqueeze(1).expand(bsz, 2, n_samples) + wet_reverb * duck_audio
        ) * v_gain

        b_gain = torch.pow(10.0, bgm_gain_db / 20.0).view(bsz, 1, 1)
        bgm_carved = (
            torch.stack([bgm_mid_carved + bgm_side, bgm_mid_carved - bgm_side], dim=1) * b_gain
        )

        mix = differentiable_soft_limit(self._apply_bus_glue(vocal_wet + bgm_carved))
        return mix, vocal_wet, bgm_carved

    def _maybe_compile_time_domain(self, is_cuda: bool) -> None:
        if self._compile_attempted:
            return
        should_compile = (
            self._compile_time_domain_pref is True
            or (self._compile_time_domain_pref is None and is_cuda)
        )
        if not should_compile:
            return
        self._compile_attempted = True
        try:
            self._compiled_vocal_td = torch.compile(
                self._vocal_time_domain_chain_impl, fullgraph=False, dynamic=False
            )
            self._compiled_bus_td = torch.compile(
                self._post_fft_stereo_bus_chain_impl, fullgraph=False, dynamic=False
            )
            self.time_domain_compiled = True
            print(
                "[voxglue.dsp] local torch.compile operator fusion active on "
                "DiffVoxConsole time-domain chains",
                flush=True,
            )
        except Exception as exc:
            self._compiled_vocal_td = None
            self._compiled_bus_td = None
            self.time_domain_compiled = False
            print(
                f"[voxglue.dsp] WARNING: time-domain torch.compile unavailable, "
                f"using eager fallback: {exc}",
                flush=True,
            )

    def forward(
        self,
        vocal_dry_mono: torch.Tensor,
        bgm_stereo: torch.Tensor,
        rider_db: torch.Tensor,
        vocal_eq_db: torch.Tensor,
        bgm_mid_cut_db: torch.Tensor,
        global_params: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Renders `(mix_stereo, vocal_wet_stereo, bgm_carved_stereo)`, each `(B, 2, N)`."""
        self._maybe_compile_time_domain(vocal_dry_mono.is_cuda)

        params = decode_global_params(
            global_params, vocal_gain_max_db=self.cfg.model.vocal_gain_max_db
        )

        # 1. 12-band dynamic minimum-phase vocal EQ (cuFFT STFT/iSTFT outside compile graph)
        vocal_eq = self._apply_min_phase_band_eq(
            vocal_dry_mono,
            vocal_eq_db,
            self.vocal_eq_real_basis,
            self.vocal_eq_imag_basis,
        )

        # 2. Fused sample-wise vocal time-domain chain (De-Esser + Rider + Comp + Transient + Exciter)
        vocal_td_args = (
            vocal_eq,
            rider_db,
            params["comp_thresh_db"],
            params["comp_ratio"],
            params["comp_attack_ms"],
            params["comp_release_ms"],
            params.get("deess_strength") if self.console_version >= 5 else None,
            params.get("transient_punch") if self.console_version >= 5 else None,
            params.get("exciter_drive") if self.console_version >= 5 else None,
        )
        if self._compiled_vocal_td is not None:
            try:
                vocal_comp, activity = self._compiled_vocal_td(*vocal_td_args)
            except Exception as exc:
                print(
                    f"[voxglue.dsp] WARNING: compiled vocal chain failed at runtime, "
                    f"falling back to eager: {exc}",
                    flush=True,
                )
                self._compiled_vocal_td = None
                self._compiled_bus_td = None
                self.time_domain_compiled = False
                vocal_comp, activity = self._vocal_time_domain_chain_impl(*vocal_td_args)
        else:
            vocal_comp, activity = self._vocal_time_domain_chain_impl(*vocal_td_args)

        # 3. cuFFT early reflections + damped reverb convolution (outside compile graph)
        wet_reverb = self._convolve_reverb_fft(
            vocal_comp,
            er_send=params["er_send"],
            reverb_send=params["reverb_send"],
            rt60_s=params["reverb_rt60_s"],
            damp_ratio=params["reverb_damp_ratio"],
        )

        # 4. 8-band dynamic Mid-channel BGM pocket carving (cuFFT STFT/iSTFT outside compile graph)
        bgm_mid = 0.5 * (bgm_stereo[:, 0, :] + bgm_stereo[:, 1, :])
        bgm_side = 0.5 * (bgm_stereo[:, 0, :] - bgm_stereo[:, 1, :])
        bgm_hop = (self.n_fft // 4) if self.console_version >= 4 else self.hop_length
        bgm_mid_carved = self._apply_min_phase_band_eq(
            bgm_mid,
            -bgm_mid_cut_db,
            self.bgm_cut_real_basis,
            self.bgm_cut_imag_basis,
            hop_length=bgm_hop,
        )

        # 5. Fused post-FFT stereo bus chain (Ducking + Vocal/BGM Gain + M/S Remix + Bus Glue + Limiter)
        bus_td_args = (
            vocal_comp,
            wet_reverb,
            activity,
            params["vocal_gain_db"],
            bgm_mid_carved,
            bgm_side,
            params["bgm_gain_db"],
        )
        if self._compiled_bus_td is not None:
            try:
                return self._compiled_bus_td(*bus_td_args)
            except Exception as exc:
                print(
                    f"[voxglue.dsp] WARNING: compiled stereo bus chain failed at runtime, "
                    f"falling back to eager: {exc}",
                    flush=True,
                )
                self._compiled_vocal_td = None
                self._compiled_bus_td = None
                self.time_domain_compiled = False
                return self._post_fft_stereo_bus_chain_impl(*bus_td_args)
        return self._post_fft_stereo_bus_chain_impl(*bus_td_args)
