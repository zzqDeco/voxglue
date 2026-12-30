# SPDX-License-Identifier: Apache-2.0
"""Batched 48 kHz -> 50 Hz acoustic feature extractor for VoxGlue."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from voxglue.config import AudioConfig

EPS = 1e-8
DB_FLOOR = -80.0
DB_NORM_CENTER = -30.0
DB_NORM_SCALE = 25.0


def _hz_to_erb_scale(hz: torch.Tensor) -> torch.Tensor:
    return 21.4 * torch.log10(1.0 + 0.00437 * hz)


def _erb_scale_to_hz(erb: torch.Tensor) -> torch.Tensor:
    return (torch.pow(10.0, erb / 21.4) - 1.0) / 0.00437


def build_erb_filterbank(
    sample_rate_hz: int,
    n_fft: int,
    num_bands: int,
    f_min: float = 50.0,
    f_max: float | None = None,
) -> torch.Tensor:
    """Constructs a column-normalized triangular ERB power filterbank of shape `(n_freqs, num_bands)`."""
    n_freqs = n_fft // 2 + 1
    max_hz = float(sample_rate_hz) * 0.45 if f_max is None else min(f_max, float(sample_rate_hz) * 0.48)
    freqs = torch.linspace(0.0, float(sample_rate_hz) * 0.5, n_freqs)

    erb_min = _hz_to_erb_scale(torch.tensor(f_min, dtype=torch.float32))
    erb_max = _hz_to_erb_scale(torch.tensor(max_hz, dtype=torch.float32))
    erb_points = torch.linspace(float(erb_min), float(erb_max), num_bands + 2)
    hz_points = _erb_scale_to_hz(erb_points)

    fb = torch.zeros(n_freqs, num_bands, dtype=torch.float32)
    for b in range(num_bands):
        left = hz_points[b]
        center = hz_points[b + 1]
        right = hz_points[b + 2]
        up = (freqs - left) / (center - left).clamp_min(1e-6)
        down = (right - freqs) / (right - center).clamp_min(1e-6)
        tri = torch.minimum(up, down).clamp_min(0.0)
        denom = tri.sum().clamp_min(1e-6)
        fb[:, b] = tri / denom

    # Guarantee every band captures at least its nearest FFT bin at low frequencies.
    for b in range(num_bands):
        if fb[:, b].sum() <= 1e-6:
            idx = int(torch.argmin(torch.abs(freqs - hz_points[b + 1])).item())
            fb[idx, b] = 1.0
    return fb


def _power_to_norm_db(power: torch.Tensor) -> torch.Tensor:
    db = 10.0 * torch.log10(power.clamp_min(EPS)).clamp(min=DB_FLOOR, max=12.0)
    return (db - DB_NORM_CENTER) / DB_NORM_SCALE


def _amp_to_norm_db(amp: torch.Tensor) -> torch.Tensor:
    db = 20.0 * torch.log10(amp.clamp_min(EPS)).clamp(min=DB_FLOOR, max=6.0)
    return (db - DB_NORM_CENTER) / DB_NORM_SCALE


class VoxGlueFeatureExtractor(nn.Module):
    """Extracts aligned `50 Hz` acoustic features `(B, T, 200)` from `48 kHz` audio stems."""

    def __init__(self, audio_cfg: AudioConfig | None = None) -> None:
        super().__init__()
        self.cfg = audio_cfg or AudioConfig()
        self.register_buffer("window", torch.hann_window(self.cfg.n_fft), persistent=False)
        self.register_buffer(
            "erb_fb_64",
            build_erb_filterbank(self.cfg.sample_rate_hz, self.cfg.n_fft, self.cfg.num_erb_bands),
            persistent=False,
        )
        self.register_buffer(
            "erb_fb_48",
            build_erb_filterbank(self.cfg.sample_rate_hz, self.cfg.n_fft, self.cfg.bgm_mid_erb_bands),
            persistent=False,
        )
        side_f_min = 50.0 if self.cfg.feature_set == "v4" else 80.0
        self.register_buffer(
            "erb_fb_16",
            build_erb_filterbank(
                self.cfg.sample_rate_hz,
                self.cfg.n_fft,
                self.cfg.bgm_side_erb_bands,
                f_min=side_f_min,
            ),
            persistent=False,
        )

        # Lightweight spectral-peak / subharmonic log-F0 index grid (70 Hz .. 1100 Hz) + sibilance band
        freqs = torch.linspace(0.0, float(self.cfg.sample_rate_hz) * 0.5, self.cfg.n_freqs)
        f0_mask = (freqs >= 70.0) & (freqs <= 1100.0)
        self.register_buffer("f0_mask", f0_mask, persistent=False)
        log_f0 = torch.log2(freqs[f0_mask].clamp_min(1.0) / 55.0) / math.log2(1100.0 / 55.0)
        self.register_buffer("log_f0_grid", log_f0.clamp(0.0, 1.0), persistent=False)

        f0_freqs = freqs[f0_mask]
        bin_hz = float(self.cfg.sample_rate_hz) / float(self.cfg.n_fft)
        max_bin = self.cfg.n_freqs - 1
        self.register_buffer(
            "f0_idx1", torch.round(f0_freqs / bin_hz).long().clamp(0, max_bin), persistent=False
        )
        self.register_buffer(
            "f0_idx2", torch.round((2.0 * f0_freqs) / bin_hz).long().clamp(0, max_bin), persistent=False
        )
        self.register_buffer(
            "f0_idx3", torch.round((3.0 * f0_freqs) / bin_hz).long().clamp(0, max_bin), persistent=False
        )
        sib_mask = (freqs >= 5200.0) & (freqs <= 10500.0)
        self.register_buffer("sib_mask", sib_mask, persistent=False)

    def _stft_power(self, mono: torch.Tensor) -> torch.Tensor:
        """Computes STFT power spectrogram of shape `(B, T, n_freqs)`."""
        hop = self.cfg.hop_length
        n_fft = self.cfg.n_fft
        target_frames = mono.shape[-1] // hop
        pad_total = max(0, (target_frames - 1) * hop + n_fft - mono.shape[-1])
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        padded = F.pad(mono, (pad_left, pad_right))
        spec = torch.stft(
            padded,
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window=self.window.to(device=mono.device, dtype=mono.dtype),
            center=False,
            return_complex=True,
        )
        # (B, n_freqs, T) -> (B, T, n_freqs)
        power = (spec.real.square() + spec.imag.square()) / float(n_fft)
        power = power.transpose(1, 2)
        if power.shape[1] > target_frames:
            power = power[:, :target_frames, :]
        elif power.shape[1] < target_frames:
            power = F.pad(power, (0, 0, 0, target_frames - power.shape[1]))
        return power

    def _frame_rms_and_crest(self, mono: torch.Tensor, target_frames: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Computes frame RMS and Crest factor of shape `(B, T, 1)`."""
        hop = self.cfg.hop_length
        usable = target_frames * hop
        if mono.shape[-1] < usable:
            mono = F.pad(mono, (0, usable - mono.shape[-1]))
        else:
            mono = mono[:, :usable]
        frames = mono.view(mono.shape[0], target_frames, hop)
        rms = torch.sqrt(frames.square().mean(dim=-1, keepdim=True).clamp_min(EPS))
        peak = frames.abs().amax(dim=-1, keepdim=True).clamp_min(EPS)
        crest_db = 20.0 * torch.log10((peak / rms).clamp_min(1.0)).clamp(0.0, 24.0)
        return _amp_to_norm_db(rms), crest_db / 12.0 - 1.0

    def _fast_pitch_and_voicing(self, vocal_power: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast GPU-friendly spectral-salience proxy for normalized log-F0 and voicing confidence."""
        band = vocal_power[:, :, self.f0_mask]  # (B, T, K)
        total_energy = vocal_power.sum(dim=-1, keepdim=True).clamp_min(EPS)
        band_energy = band.sum(dim=-1, keepdim=True)
        # Spectral harmonicity / peakiness in the singing fundamental range (70..1100 Hz).
        peak_val, peak_idx = band.max(dim=-1, keepdim=True)
        peak_ratio = (peak_val / (band.mean(dim=-1, keepdim=True) + EPS)).clamp(1.0, 64.0)
        band_share = (band_energy / total_energy).clamp(0.0, 1.0)
        energy_gate = torch.sigmoid((10.0 * torch.log10(total_energy) + 52.0) / 5.0)
        voicing = (torch.sigmoid((peak_ratio - 4.0) / 2.5) * torch.sqrt(band_share) * energy_gate).clamp(0.0, 1.0)
        f0_norm = self.log_f0_grid.to(device=vocal_power.device, dtype=vocal_power.dtype)[peak_idx]
        return f0_norm * voicing, voicing

    def _fast_pitch_voicing_and_sibilance_v4(
        self, vocal_power: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Subharmonic-weighted F0 salience (Issue #7.2) + 5.2-10.5 kHz sibilance ratio."""
        idx1 = self.f0_idx1.to(device=vocal_power.device)
        idx2 = self.f0_idx2.to(device=vocal_power.device)
        idx3 = self.f0_idx3.to(device=vocal_power.device)
        # 3-bin harmonic tolerance compensates integer-bin rounding of 2*f and 3*f at n_fft=2048
        bsz, t_steps, n_freqs = vocal_power.shape
        h_pow = F.max_pool1d(
            vocal_power.reshape(bsz * t_steps, 1, n_freqs), kernel_size=3, stride=1, padding=1
        ).view(bsz, t_steps, n_freqs)
        sal = (
            vocal_power[:, :, idx1]
            + 0.65 * h_pow[:, :, idx2]
            + 0.45 * h_pow[:, :, idx3]
        )
        total_energy = vocal_power.sum(dim=-1, keepdim=True).clamp_min(EPS)
        band_energy = vocal_power[:, :, self.f0_mask].sum(dim=-1, keepdim=True)
        peak_val, peak_idx = sal.max(dim=-1, keepdim=True)
        peak_ratio = (peak_val / (sal.mean(dim=-1, keepdim=True) + EPS)).clamp(1.0, 64.0)
        band_share = (band_energy / total_energy).clamp(0.0, 1.0)
        energy_gate = torch.sigmoid((10.0 * torch.log10(total_energy) + 52.0) / 5.0)
        voicing = (
            torch.sigmoid((peak_ratio - 4.0) / 2.5) * torch.sqrt(band_share) * energy_gate
        ).clamp(0.0, 1.0)
        f0_norm = self.log_f0_grid.to(device=vocal_power.device, dtype=vocal_power.dtype)[peak_idx]

        sib_pow = vocal_power[:, :, self.sib_mask].sum(dim=-1, keepdim=True)
        sib_db = 10.0 * torch.log10((sib_pow / total_energy).clamp_min(1e-6))
        v_sib = ((sib_db + 12.0) / 12.0).clamp(-1.0, 1.0) * energy_gate
        return f0_norm * voicing, voicing, v_sib

    def _reverb_tail_ratio(self, ref_rms_norm: torch.Tensor) -> torch.Tensor:
        """Estimates rolling late-to-early energy ratio as a room/reverb tail cue."""
        # ref_rms_norm: (B, T, 1) -> linear proxy via exp
        env = torch.pow(10.0, (ref_rms_norm * DB_NORM_SCALE + DB_NORM_CENTER) / 20.0)
        x = env.transpose(1, 2)  # (B, 1, T)
        early = F.avg_pool1d(F.pad(x, (3, 0), mode="replicate"), kernel_size=4, stride=1)
        late = F.avg_pool1d(F.pad(x, (19, 0), mode="replicate"), kernel_size=20, stride=1)
        ratio = (late / early.clamp_min(1e-4)).clamp(0.0, 4.0)
        return (ratio / 2.0 - 1.0).transpose(1, 2)

    @torch.no_grad()
    def extract(
        self,
        vocal_mono: torch.Tensor,
        bgm_stereo: torch.Tensor,
        ref_vocal_mono: torch.Tensor | None = None,
        has_ref: torch.Tensor | None = None,
        track_anchors: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Builds input features `(B, T, total_feat_dim)` for `VoxGlueNet` / `VoxGlueMoENet`.

        Args:
            vocal_mono: `(B, N)` mono dry vocal at `sample_rate_hz`.
            bgm_stereo: `(B, 2, N)` stereo accompaniment at `sample_rate_hz`.
            ref_vocal_mono: optional `(B, N)` reference vocal residual from the same song.
            has_ref: optional `(B,)` or `(B, 1)` binary mask (`1.0` = use reference, `0.0` = blind).
            track_anchors: optional `(track_v_p90_norm, track_b_p75_norm)` tensors `(B,)` for `v4`
                full-song macro context anchoring (Issue #5).
        """
        if vocal_mono.ndim == 1:
            vocal_mono = vocal_mono.unsqueeze(0)
        if bgm_stereo.ndim == 2:
            bgm_stereo = bgm_stereo.unsqueeze(0)

        bsz, n_samples = vocal_mono.shape
        target_frames = n_samples // self.cfg.hop_length
        device = vocal_mono.device
        dtype = vocal_mono.dtype

        erb64 = self.erb_fb_64.to(device=device, dtype=dtype)
        erb48 = self.erb_fb_48.to(device=device, dtype=dtype)
        erb16 = self.erb_fb_16.to(device=device, dtype=dtype)

        # 1. Dry vocal features (68 dims for v3; 71 dims for v4)
        v_power = self._stft_power(vocal_mono)
        v_erb = _power_to_norm_db(torch.matmul(v_power, erb64))
        v_rms, v_crest = self._frame_rms_and_crest(vocal_mono, target_frames)

        # 2. Accompaniment Mid/Side features (66 dims for v3; 100 dims aligned 2-ch ERB for v4)
        bgm_mid = 0.5 * (bgm_stereo[:, 0, :] + bgm_stereo[:, 1, :])
        bgm_side = 0.5 * (bgm_stereo[:, 0, :] - bgm_stereo[:, 1, :])
        b_mid_power = self._stft_power(bgm_mid)
        b_side_power = self._stft_power(bgm_side)
        b_mid_erb = _power_to_norm_db(torch.matmul(b_mid_power, erb48))
        b_side_erb = _power_to_norm_db(torch.matmul(b_side_power, erb16))
        b_rms, b_crest = self._frame_rms_and_crest(bgm_mid, target_frames)

        if self.cfg.feature_set == "v4":
            v_f0, v_conf, v_sib = self._fast_pitch_voicing_and_sibilance_v4(v_power)
            if track_anchors is not None:
                v_p90 = track_anchors[0].to(device=device, dtype=dtype).view(bsz, 1, 1)
                b_p75 = track_anchors[1].to(device=device, dtype=dtype).view(bsz, 1, 1)
            else:
                if self.cfg.active_v_p90:
                    v_rms_f = v_rms.float()
                    v_max = v_rms_f.amax(dim=1, keepdim=True)
                    v_thr = v_max - (26.0 / DB_NORM_SCALE)
                    v_p90_list: list[torch.Tensor] = []
                    for bi in range(bsz):
                        seq = v_rms_f[bi, :, 0]
                        act = seq[seq >= v_thr[bi, 0, 0]]
                        if act.numel() >= 4:
                            v_p90_list.append(torch.quantile(act, 0.90))
                        else:
                            v_p90_list.append(torch.quantile(seq, 0.90))
                    v_p90 = torch.stack(v_p90_list, dim=0).view(bsz, 1, 1).to(dtype=dtype)
                else:
                    v_p90 = torch.quantile(v_rms.float(), 0.90, dim=1, keepdim=True).to(dtype=dtype)
                b_p75 = torch.quantile(b_rms.float(), 0.75, dim=1, keepdim=True).to(dtype=dtype)
            v_p90_seq = v_p90.expand(bsz, target_frames, 1)
            v_rel = (v_rms - v_p90_seq).clamp(-2.0, 2.0)
            v_feat = torch.cat([v_erb, v_rms, v_crest, v_f0, v_conf, v_sib, v_p90_seq, v_rel], dim=-1)

            b_side_rms, _ = self._frame_rms_and_crest(bgm_side, target_frames)
            b_rel = (b_rms - b_p75.expand(bsz, target_frames, 1)).clamp(-2.0, 2.0)
            b_feat = torch.cat([b_mid_erb, b_side_erb, b_rms, b_crest, b_side_rms, b_rel], dim=-1)
        else:
            v_f0, v_conf = self._fast_pitch_and_voicing(v_power)
            v_feat = torch.cat([v_erb, v_rms, v_crest, v_f0, v_conf], dim=-1)
            b_feat = torch.cat([b_mid_erb, b_side_erb, b_rms, b_crest], dim=-1)

        # 3. Optional reference vocal features (66 dims) with strict zeroing when absent
        if not self.cfg.use_ref_stream:
            return torch.cat([v_feat, b_feat], dim=-1)

        if ref_vocal_mono is None:
            r_feat = torch.zeros(bsz, target_frames, self.cfg.ref_feat_dim, device=device, dtype=dtype)
        else:
            if ref_vocal_mono.ndim == 1:
                ref_vocal_mono = ref_vocal_mono.unsqueeze(0)
            if ref_vocal_mono.shape[-1] < n_samples:
                ref_vocal_mono = F.pad(ref_vocal_mono, (0, n_samples - ref_vocal_mono.shape[-1]))
            else:
                ref_vocal_mono = ref_vocal_mono[:, :n_samples]

            r_power = self._stft_power(ref_vocal_mono)
            r_erb = _power_to_norm_db(torch.matmul(r_power, erb64))
            r_rms, _ = self._frame_rms_and_crest(ref_vocal_mono, target_frames)
            r_tail = self._reverb_tail_ratio(r_rms)

            if has_ref is None:
                mask = torch.ones(bsz, 1, 1, device=device, dtype=dtype)
            else:
                mask = has_ref.to(device=device, dtype=dtype).view(bsz, 1, 1).clamp(0.0, 1.0)
            flag = mask.expand(bsz, target_frames, 1)
            r_feat = torch.cat([r_erb * mask, r_tail * mask, flag], dim=-1)

        return torch.cat([v_feat, b_feat, r_feat], dim=-1)
