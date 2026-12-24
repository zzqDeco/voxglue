# SPDX-License-Identifier: Apache-2.0
"""On-the-fly realistic vocal recording degradation (FxNorm + bedroom mic simulation)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-8


class DryVocalDegrader(nn.Module):
    """Applies randomized consumer-mic and small-room degradations to studio vocal stems.

    Prevents `VoxGlueNet` from overfitting to pristine condenser-mic stems so it generalizes
    cleanly to bedroom laptop/phone/AirPods vocal recordings.
    """

    def __init__(
        self,
        sample_rate_hz: int = 48_000,
        n_fft: int = 2048,
        hop_length: int = 512,
    ) -> None:
        super().__init__()
        self.sample_rate_hz = sample_rate_hz
        self.n_fft = n_fft
        self.hop_length = hop_length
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

        # 1. Slow head-movement gain drift (±5 dB) + random overall level offset (±8 dB)
        t = torch.linspace(0.0, 1.0, n_samples, device=device, dtype=dtype).unsqueeze(0)
        freq1 = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(0.3, 1.4)
        freq2 = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(1.2, 3.0)
        phase1 = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(0.0, 2.0 * math.pi)
        phase2 = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(0.0, 2.0 * math.pi)
        amp_db = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(0.0, 5.0)
        offset_db = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(-8.0, 8.0)
        drift_db = offset_db + amp_db * (
            0.65 * torch.sin(2.0 * math.pi * freq1 * t + phase1)
            + 0.35 * torch.sin(2.0 * math.pi * freq2 * t + phase2)
        )
        x = x * torch.pow(10.0, drift_db / 20.0)

        # 2. Consumer mic spectral tilt (±5 dB/oct), 250-600 Hz boxiness, and high-shelf rolloff
        freqs = self.freqs.to(device=device, dtype=dtype).unsqueeze(0)  # (1, F)
        log_f = self.log_freq_norm.to(device=device, dtype=dtype).unsqueeze(0)
        tilt_db = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(-4.0, 4.0)
        box_center = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(250.0, 600.0)
        box_db = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(0.0, 5.0)
        box_bump = box_db * torch.exp(
            -0.5 * ((torch.log2(freqs.clamp_min(20.0) / box_center)) / 0.45).square()
        )
        hi_cutoff = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(6500.0, 14000.0)
        hi_cut_db = torch.empty(bsz, 1, device=device, dtype=dtype).uniform_(0.0, 7.0)
        hi_shelf = -hi_cut_db * torch.sigmoid((freqs - hi_cutoff) / 1400.0)

        eq_db = (tilt_db * (log_f / 3.0) + box_bump + hi_shelf).clamp(-14.0, 10.0)
        eq_gain = torch.pow(10.0, eq_db / 20.0).unsqueeze(-1)  # (B, F, 1)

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

        # 3. Optional small-room boxy early-reflection tail (RT60 = 0.12 .. 0.35 s, 65% probability)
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

        # Prevent hard clipping from random positive boost combinations
        peak = x.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        return torch.where(peak > 0.98, x * (0.98 / peak), x)
