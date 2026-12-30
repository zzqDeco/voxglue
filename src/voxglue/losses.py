# SPDX-License-Identifier: Apache-2.0
"""Composite perceptual losses for training VoxGlue against reference mixes."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from voxglue.config import LossWeights
from voxglue.dsp import build_log_freq_basis
from voxglue.features import build_erb_filterbank

EPS = 1e-7


class MultiResolutionSTFTLoss(nn.Module):
    """Spectral convergence + log-magnitude L1 across multiple STFT resolutions.

    When `perceptual_floor_db` is set (e.g. `-68.0` in `v4`, Issue #2), clamps log-magnitude
    comparisons at a per-item perceptual masking floor relative to target RMS (`>= 1e-5`),
    preventing `-120 dBFS` inaudible silent bins from penalizing natural diffuse reverb tails.
    """

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (512, 1024, 2048, 4096),
        hop_divisor: int = 2,
        perceptual_floor_db: float | None = None,
    ) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_divisor = hop_divisor
        self.perceptual_floor_db = perceptual_floor_db
        self._floor_scale = (
            10.0 ** (float(perceptual_floor_db) / 20.0) if perceptual_floor_db is not None else 0.0
        )
        for n_fft in fft_sizes:
            self.register_buffer(f"win_{n_fft}", torch.hann_window(n_fft), persistent=False)

    def _perceptual_floor(self, t_mag: torch.Tensor, t_norm: torch.Tensor | None = None) -> torch.Tensor | None:
        if self.perceptual_floor_db is None:
            return None
        n_elem = float(max(1, t_mag[0].numel()))
        if t_norm is None:
            t_norm = torch.linalg.vector_norm(t_mag.flatten(1), ord=2, dim=1)
        rms = t_norm / math.sqrt(n_elem)
        fl = (rms * self._floor_scale).clamp_min(1e-5)
        view_shape = (t_mag.shape[0],) + (1,) * (t_mag.ndim - 1)
        return fl.view(view_shape)

    def _spec_loss(self, p_spec: torch.Tensor, t_spec: torch.Tensor) -> torch.Tensor:
        p_mag = torch.sqrt(p_spec.real.square() + p_spec.imag.square() + EPS)
        t_mag = torch.sqrt(t_spec.real.square() + t_spec.imag.square() + EPS)
        sc = torch.norm(t_mag - p_mag, p="fro", dim=(-2, -1)) / (
            torch.norm(t_mag, p="fro", dim=(-2, -1)) + EPS
        )
        floor = self._perceptual_floor(t_mag)
        if floor is not None:
            log_l1 = F.l1_loss(
                torch.log(torch.maximum(p_mag, floor)),
                torch.log(torch.maximum(t_mag, floor)),
                reduction="mean",
            )
        else:
            log_l1 = F.l1_loss(torch.log(p_mag + EPS), torch.log(t_mag + EPS), reduction="mean")
        return sc.mean() + log_l1

    @staticmethod
    def _mag_loss_per_item(
        p_mag: torch.Tensor,
        t_mag: torch.Tensor,
        t_norm: torch.Tensor,
        t_log: torch.Tensor,
        floor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Per-item spectral convergence + log-magnitude L1 from precomputed target magnitudes.

        Inputs have leading batch dim `B` (e.g. `(B, C, F, T)` or `(B, F, T)`), returning `(B,)`.
        """
        reduce_dims = tuple(range(1, p_mag.ndim))
        sc = torch.linalg.vector_norm((t_mag - p_mag).flatten(1), ord=2, dim=1) / (t_norm + EPS)
        if floor is not None:
            p_log = torch.log(torch.maximum(p_mag, floor))
        else:
            p_log = torch.log(p_mag + EPS)
        log_l1 = (p_log - t_log).abs().mean(dim=reduce_dims)
        return sc + log_l1

    def _compute_stft(self, x_flat: torch.Tensor, n_fft: int) -> torch.Tensor:
        hop = max(1, n_fft // self.hop_divisor)
        win = getattr(self, f"win_{n_fft}").to(device=x_flat.device, dtype=torch.float32)
        if x_flat.shape[-1] < n_fft:
            x_flat = F.pad(x_flat, (0, n_fft - x_flat.shape[-1]))
        return torch.stft(x_flat, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)

    @torch.no_grad()
    def precompute_stereo_targets(
        self, target_stereo: torch.Tensor
    ) -> list[dict[str, torch.Tensor]]:
        """Precomputes L/R, Mid, and Side STFT target stats once per batch for multi-expert MoE reuse."""
        bsz = target_stereo.shape[0]
        t_flat = target_stereo.reshape(bsz * 2, target_stereo.shape[-1]).float()
        cached: list[dict[str, torch.Tensor]] = []
        for n_fft in self.fft_sizes:
            t_spec = self._compute_stft(t_flat, n_fft)
            t_lr = t_spec.view(bsz, 2, t_spec.shape[-2], t_spec.shape[-1])
            t_mag = torch.sqrt(t_lr.real.square() + t_lr.imag.square() + EPS)
            t_mid_sp = 0.5 * (t_lr[:, 0] + t_lr[:, 1])
            t_side_sp = 0.5 * (t_lr[:, 0] - t_lr[:, 1])
            t_mid_mag = torch.sqrt(t_mid_sp.real.square() + t_mid_sp.imag.square() + EPS)
            t_side_mag = torch.sqrt(t_side_sp.real.square() + t_side_sp.imag.square() + EPS)

            lr_norm = torch.linalg.vector_norm(t_mag.flatten(1), ord=2, dim=1)
            mid_norm = torch.linalg.vector_norm(t_mid_mag.flatten(1), ord=2, dim=1)
            side_norm = torch.linalg.vector_norm(t_side_mag.flatten(1), ord=2, dim=1)

            lr_fl = self._perceptual_floor(t_mag, lr_norm)
            mid_fl = self._perceptual_floor(t_mid_mag, mid_norm)
            side_fl = self._perceptual_floor(t_side_mag, side_norm)

            entry: dict[str, torch.Tensor] = {
                "n_fft": torch.tensor(n_fft),
                "lr_mag": t_mag,
                "lr_norm": lr_norm,
                "lr_log": torch.log(torch.maximum(t_mag, lr_fl)) if lr_fl is not None else torch.log(t_mag + EPS),
                "mid_mag": t_mid_mag,
                "mid_norm": mid_norm,
                "mid_log": torch.log(torch.maximum(t_mid_mag, mid_fl)) if mid_fl is not None else torch.log(t_mid_mag + EPS),
                "side_mag": t_side_mag,
                "side_norm": side_norm,
                "side_log": torch.log(torch.maximum(t_side_mag, side_fl)) if side_fl is not None else torch.log(t_side_mag + EPS),
            }
            if lr_fl is not None and mid_fl is not None and side_fl is not None:
                entry["lr_floor"] = lr_fl
                entry["mid_floor"] = mid_fl
                entry["side_floor"] = side_fl
            cached.append(entry)
        return cached

    def forward_stereo_and_mid_side_per_item(
        self,
        pred_stereo: torch.Tensor,
        cached_targets: list[dict[str, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-item `(B,)` L/R and Mid/Side MR-STFT loss reusing precomputed target STFTs."""
        bsz = pred_stereo.shape[0]
        p_flat = pred_stereo.reshape(bsz * 2, pred_stereo.shape[-1]).float()
        mix_total = pred_stereo.new_zeros((bsz,), dtype=torch.float32)
        ms_total = pred_stereo.new_zeros((bsz,), dtype=torch.float32)
        for n_fft, tgt in zip(self.fft_sizes, cached_targets):
            p_spec = self._compute_stft(p_flat, n_fft)
            p_lr = p_spec.view(bsz, 2, p_spec.shape[-2], p_spec.shape[-1])
            p_mag = torch.sqrt(p_lr.real.square() + p_lr.imag.square() + EPS)
            mix_total = mix_total + self._mag_loss_per_item(
                p_mag, tgt["lr_mag"], tgt["lr_norm"], tgt["lr_log"], tgt.get("lr_floor")
            )
            p_mid_sp = 0.5 * (p_lr[:, 0] + p_lr[:, 1])
            p_side_sp = 0.5 * (p_lr[:, 0] - p_lr[:, 1])
            p_mid_mag = torch.sqrt(p_mid_sp.real.square() + p_mid_sp.imag.square() + EPS)
            p_side_mag = torch.sqrt(p_side_sp.real.square() + p_side_sp.imag.square() + EPS)
            ms_total = ms_total + 0.5 * (
                self._mag_loss_per_item(
                    p_mid_mag, tgt["mid_mag"], tgt["mid_norm"], tgt["mid_log"], tgt.get("mid_floor")
                )
                + self._mag_loss_per_item(
                    p_side_mag, tgt["side_mag"], tgt["side_norm"], tgt["side_log"], tgt.get("side_floor")
                )
            )
        scale = float(len(self.fft_sizes))
        return mix_total / scale, ms_total / scale

    def forward_stereo_per_item(
        self,
        pred_stereo: torch.Tensor,
        cached_targets: list[dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        """Per-item `(B,)` stereo MR-STFT loss reusing precomputed target magnitudes."""
        bsz = pred_stereo.shape[0]
        p_flat = pred_stereo.reshape(bsz * 2, pred_stereo.shape[-1]).float()
        total = pred_stereo.new_zeros((bsz,), dtype=torch.float32)
        for n_fft, tgt in zip(self.fft_sizes, cached_targets):
            p_spec = self._compute_stft(p_flat, n_fft)
            p_lr = p_spec.view(bsz, 2, p_spec.shape[-2], p_spec.shape[-1])
            p_mag = torch.sqrt(p_lr.real.square() + p_lr.imag.square() + EPS)
            total = total + self._mag_loss_per_item(
                p_mag, tgt["lr_mag"], tgt["lr_norm"], tgt["lr_log"], tgt.get("lr_floor")
            )
        return total / float(len(self.fft_sizes))

    def forward_mid_per_item(
        self,
        pred_stereo: torch.Tensor,
        cached_targets: list[dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        """Per-item `(B,)` Mid-channel MR-STFT loss (phase-free vocal dry timbre supervision)."""
        bsz = pred_stereo.shape[0]
        p_mid = 0.5 * (pred_stereo[:, 0, :] + pred_stereo[:, 1, :]).float()
        total = pred_stereo.new_zeros((bsz,), dtype=torch.float32)
        for n_fft, tgt in zip(self.fft_sizes, cached_targets):
            p_spec = self._compute_stft(p_mid, n_fft)
            p_mag = torch.sqrt(p_spec.real.square() + p_spec.imag.square() + EPS)
            total = total + self._mag_loss_per_item(
                p_mag, tgt["mid_mag"], tgt["mid_norm"], tgt["mid_log"], tgt.get("mid_floor")
            )
        return total / float(len(self.fft_sizes))

    def _single_scale(self, pred: torch.Tensor, target: torch.Tensor, n_fft: int) -> torch.Tensor:
        hop = max(1, n_fft // self.hop_divisor)
        win = getattr(self, f"win_{n_fft}").to(device=pred.device, dtype=torch.float32)
        p_flat = pred.reshape(-1, pred.shape[-1]).float()
        t_flat = target.reshape(-1, target.shape[-1]).float()
        if p_flat.shape[-1] < n_fft:
            pad = n_fft - p_flat.shape[-1]
            p_flat = F.pad(p_flat, (0, pad))
            t_flat = F.pad(t_flat, (0, pad))

        p_spec = torch.stft(p_flat, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
        t_spec = torch.stft(t_flat, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
        return self._spec_loss(p_spec, t_spec)

    def forward_stereo_and_mid_side(
        self, pred_stereo: torch.Tensor, target_stereo: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Computes exact stereo L/R and Mid/Side MR-STFT losses using a single STFT pass."""
        bsz = pred_stereo.shape[0]
        mix_total = pred_stereo.new_zeros(())
        ms_total = pred_stereo.new_zeros(())
        for n_fft in self.fft_sizes:
            hop = max(1, n_fft // self.hop_divisor)
            win = getattr(self, f"win_{n_fft}").to(device=pred_stereo.device, dtype=torch.float32)
            p_flat = pred_stereo.reshape(bsz * 2, pred_stereo.shape[-1]).float()
            t_flat = target_stereo.reshape(bsz * 2, target_stereo.shape[-1]).float()
            if p_flat.shape[-1] < n_fft:
                pad = n_fft - p_flat.shape[-1]
                p_flat = F.pad(p_flat, (0, pad))
                t_flat = F.pad(t_flat, (0, pad))

            p_spec = torch.stft(p_flat, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
            t_spec = torch.stft(t_flat, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)

            mix_total = mix_total + self._spec_loss(p_spec, t_spec)

            # Exploit exact STFT linearity for Mid/Side without recomputing STFTs
            p_lr = p_spec.view(bsz, 2, p_spec.shape[-2], p_spec.shape[-1])
            t_lr = t_spec.view(bsz, 2, t_spec.shape[-2], t_spec.shape[-1])
            p_mid = 0.5 * (p_lr[:, 0] + p_lr[:, 1])
            p_side = 0.5 * (p_lr[:, 0] - p_lr[:, 1])
            t_mid = 0.5 * (t_lr[:, 0] + t_lr[:, 1])
            t_side = 0.5 * (t_lr[:, 0] - t_lr[:, 1])
            ms_total = ms_total + 0.5 * (
                self._spec_loss(p_mid, t_mid) + self._spec_loss(p_side, t_side)
            )

        scale = float(len(self.fft_sizes))
        return mix_total / scale, ms_total / scale

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total = pred.new_zeros(())
        for n_fft in self.fft_sizes:
            total = total + self._single_scale(pred, target, n_fft)
        return total / float(len(self.fft_sizes))


def short_term_loudness_loss(
    pred_stereo: torch.Tensor,
    target_stereo: torch.Tensor,
    sample_rate_hz: int = 48_000,
) -> torch.Tensor:
    """Multi-scale short-term log-RMS envelope matching loss (100 ms and 400 ms windows)."""
    loss = pred_stereo.new_zeros(())
    for win_ms in (100, 400):
        win_len = max(1, int(round(sample_rate_hz * win_ms * 0.001)))
        hop_len = max(1, win_len // 2)
        p_pow = pred_stereo.float().square().mean(dim=1, keepdim=True)  # (B, 1, N)
        t_pow = target_stereo.float().square().mean(dim=1, keepdim=True)
        p_rms = F.avg_pool1d(p_pow, kernel_size=win_len, stride=hop_len).clamp_min(EPS)
        t_rms = F.avg_pool1d(t_pow, kernel_size=win_len, stride=hop_len).clamp_min(EPS)
        loss = loss + F.l1_loss(torch.log(p_rms), torch.log(t_rms))
    return 0.5 * loss


@torch.no_grad()
def precompute_loudness_targets(
    target_stereo: torch.Tensor, sample_rate_hz: int = 48_000
) -> list[torch.Tensor]:
    outs: list[torch.Tensor] = []
    t_pow = target_stereo.float().square().mean(dim=1, keepdim=True)
    for win_ms in (100, 400):
        win_len = max(1, int(round(sample_rate_hz * win_ms * 0.001)))
        hop_len = max(1, win_len // 2)
        t_rms = F.avg_pool1d(t_pow, kernel_size=win_len, stride=hop_len).clamp_min(EPS)
        outs.append(torch.log(t_rms))
    return outs


def short_term_loudness_loss_per_item(
    pred_stereo: torch.Tensor,
    cached_log_targets: list[torch.Tensor],
    sample_rate_hz: int = 48_000,
) -> torch.Tensor:
    """Per-item `(B,)` multi-scale short-term loudness L1 reusing precomputed target envelopes."""
    p_pow = pred_stereo.float().square().mean(dim=1, keepdim=True)
    total = pred_stereo.new_zeros((pred_stereo.shape[0],), dtype=torch.float32)
    for win_ms, t_log in zip((100, 400), cached_log_targets):
        win_len = max(1, int(round(sample_rate_hz * win_ms * 0.001)))
        hop_len = max(1, win_len // 2)
        p_rms = F.avg_pool1d(p_pow, kernel_size=win_len, stride=hop_len).clamp_min(EPS)
        total = total + (torch.log(p_rms) - t_log).abs().mean(dim=(1, 2))
    return 0.5 * total


@torch.no_grad()
def precompute_vocal_contour_targets(
    target_stereo: torch.Tensor, sample_rate_hz: int = 48_000
) -> list[dict[str, Any]]:
    """Precomputes voiced-gated zero-mean relative log-power contours `(100 ms, 300 ms)` (`v4.1`).

    Strictly invariant to static global gain (`c * pred`), focusing 100% of dynamic gradient on
    active vocal phrase riding (`rider_db`) and compression without reverb-tail silence dilution.
    """
    outs: list[dict[str, Any]] = []
    t_pow = target_stereo.float().square().mean(dim=1, keepdim=True)
    for win_ms in (100, 300):
        win_len = max(1, int(round(sample_rate_hz * win_ms * 0.001)))
        hop_len = max(1, win_len // 2)
        t_env = F.avg_pool1d(t_pow, kernel_size=win_len, stride=hop_len).clamp_min(EPS)
        t_max = t_env.amax(dim=-1, keepdim=True)
        w_act = (t_env > torch.maximum(torch.full_like(t_max, 1e-6), 0.025 * t_max)).float()
        w_norm = w_act / w_act.sum(dim=-1, keepdim=True).clamp_min(1.0)
        t_log = torch.log(t_env)
        t_rel = t_log - (t_log * w_norm).sum(dim=-1, keepdim=True)
        outs.append({"win_len": win_len, "hop_len": hop_len, "t_rel": t_rel, "w_norm": w_norm})
    return outs


def vocal_contour_loss_per_item(
    pred_stereo: torch.Tensor, cached_targets: list[dict[str, Any]]
) -> torch.Tensor:
    """Per-item `(B,)` voiced-gated zero-mean dynamic vocal contour L1 error."""
    p_pow = pred_stereo.float().square().mean(dim=1, keepdim=True)
    total = pred_stereo.new_zeros((pred_stereo.shape[0],), dtype=torch.float32)
    for entry in cached_targets:
        win_len = int(entry["win_len"])
        hop_len = int(entry["hop_len"])
        w_norm = entry["w_norm"]
        t_rel = entry["t_rel"]
        p_env = F.avg_pool1d(p_pow, kernel_size=win_len, stride=hop_len).clamp_min(EPS)
        p_log = torch.log(p_env)
        p_rel = p_log - (p_log * w_norm).sum(dim=-1, keepdim=True)
        total = total + ((p_rel - t_rel).abs() * w_norm).sum(dim=-1).squeeze(1)
    return total / float(max(1, len(cached_targets)))


def vocal_contour_loss(
    pred_stereo: torch.Tensor, target_stereo: torch.Tensor, sample_rate_hz: int = 48_000
) -> torch.Tensor:
    """Scalar batch mean of voiced-gated zero-mean dynamic vocal contour L1 error."""
    return vocal_contour_loss_per_item(
        pred_stereo, precompute_vocal_contour_targets(target_stereo, sample_rate_hz)
    ).mean()


@torch.no_grad()
def precompute_active_vocal_db_targets(
    target_stereo: torch.Tensor, sample_rate_hz: int = 48_000
) -> dict[str, Any]:
    """Precomputes 200 ms active-voiced integrated vocal power target (dB) ignoring pauses/tails (`v4.2`)."""
    t_pow = target_stereo.float().square().mean(dim=1, keepdim=True)
    win_len = max(1, int(round(0.200 * float(sample_rate_hz))))
    hop_len = max(1, win_len // 2)
    t_env = F.avg_pool1d(t_pow, kernel_size=win_len, stride=hop_len).clamp_min(EPS)
    t_max = t_env.amax(dim=-1, keepdim=True)
    w_act = (t_env > torch.maximum(torch.full_like(t_max, 1e-5), 0.04 * t_max)).float()
    w_norm = w_act / w_act.sum(dim=-1, keepdim=True).clamp_min(1.0)
    t_active_db = 10.0 * torch.log10((t_env * w_norm).sum(dim=-1).squeeze(1).clamp_min(EPS))
    return {"win_len": win_len, "hop_len": hop_len, "w_norm": w_norm, "t_active_db": t_active_db}


def active_vocal_db_loss_per_item(
    pred_stereo: torch.Tensor, cached: dict[str, Any]
) -> torch.Tensor:
    """Per-item `(B,)` active-voiced 200 ms vocal dB placement Smooth-L1 loss (`v4.2` P0)."""
    p_pow = pred_stereo.float().square().mean(dim=1, keepdim=True)
    p_env = F.avg_pool1d(
        p_pow, kernel_size=int(cached["win_len"]), stride=int(cached["hop_len"])
    ).clamp_min(EPS)
    w_norm = cached["w_norm"]
    p_active_db = 10.0 * torch.log10((p_env * w_norm).sum(dim=-1).squeeze(1).clamp_min(EPS))
    return 0.25 * F.smooth_l1_loss(p_active_db, cached["t_active_db"], beta=1.0, reduction="none")


def active_mix_db_loss_per_item(
    pred_stereo: torch.Tensor, cached: dict[str, Any]
) -> torch.Tensor:
    """Per-item `(B,)` active 200 ms mix dB placement Smooth-L1 loss (`v4.3`)."""
    p_pow = pred_stereo.float().square().mean(dim=1, keepdim=True)
    p_env = F.avg_pool1d(
        p_pow, kernel_size=int(cached["win_len"]), stride=int(cached["hop_len"])
    ).clamp_min(EPS)
    w_norm = cached["w_norm"]
    p_active_db = 10.0 * torch.log10((p_env * w_norm).sum(dim=-1).squeeze(1).clamp_min(EPS))
    return 0.25 * F.smooth_l1_loss(p_active_db, cached["t_active_db"], beta=0.75, reduction="none")


class ErbPerceptualAndModulationLoss(nn.Module):
    """64-ERB log-power perceptual loss + syllable-rate temporal diff modulation loss (`v4.3`)."""

    def __init__(
        self,
        sample_rate_hz: int = 48_000,
        n_fft: int = 1024,
        hop_length: int = 512,
        num_bands: int = 64,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        fb = build_erb_filterbank(sample_rate_hz, n_fft, num_bands)  # (n_freqs, num_bands)
        self.register_buffer("erb_fb_t", fb.transpose(0, 1).float().contiguous(), persistent=False)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def _log_erb_env(self, stereo: torch.Tensor, floor: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        mid = 0.5 * (stereo[:, 0, :] + stereo[:, 1, :]).float()
        win = self.window.to(device=stereo.device, dtype=torch.float32)
        fb_t = self.erb_fb_t.to(device=stereo.device, dtype=torch.float32)
        if mid.shape[-1] < self.n_fft:
            mid = F.pad(mid, (0, self.n_fft - mid.shape[-1]))
        spec = torch.stft(mid, self.n_fft, self.hop_length, window=win, return_complex=True)
        pow_spec = (spec.real.square() + spec.imag.square()) / float(self.n_fft)
        erb_pow = torch.matmul(fb_t, pow_spec)  # (B, 64, T)
        if floor is None:
            ref_pow = erb_pow.mean(dim=(1, 2), keepdim=True).clamp_min(1e-6)
            floor = (ref_pow * 1e-5).clamp_min(1e-6)
        return torch.log(torch.maximum(erb_pow, floor)), floor

    @torch.no_grad()
    def precompute_targets(self, target_stereo: torch.Tensor) -> dict[str, torch.Tensor]:
        t_log, fl = self._log_erb_env(target_stereo, floor=None)
        t_diff = torch.diff(t_log, dim=-1) if t_log.shape[-1] >= 2 else t_log.new_zeros((t_log.shape[0], t_log.shape[1], 1))
        return {"t_log": t_log, "t_diff": t_diff, "floor": fl}

    def forward_per_item(
        self, pred_stereo: torch.Tensor, cached: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p_log, _ = self._log_erb_env(pred_stereo, floor=cached["floor"])
        erb_l1 = (p_log - cached["t_log"]).abs().mean(dim=(1, 2))
        if p_log.shape[-1] >= 2:
            p_diff = torch.diff(p_log, dim=-1)
            mod_l1 = (p_diff - cached["t_diff"]).abs().mean(dim=(1, 2))
        else:
            mod_l1 = erb_l1.new_zeros(erb_l1.shape)
        return erb_l1, mod_l1


class StereoSpaceEnvelopeLoss(nn.Module):
    """Phase-invariant 16-band x ~85 ms coarse Mid/Side decay envelope loss (Issue #2).

    Averages out fine-bin Rayleigh fluctuations of random-phase noise reverb carriers so
    synthetic studio reverb learns authentic `er_send / reverb_send / rt60 / damp` values.
    """

    def __init__(
        self,
        sample_rate_hz: int = 48_000,
        n_fft: int = 1024,
        hop_length: int = 512,
        num_bands: int = 16,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        centers = torch.logspace(math.log10(100.0), math.log10(11000.0), num_bands).tolist()
        basis = build_log_freq_basis(sample_rate_hz, n_fft, centers)
        basis = basis / basis.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        self.register_buffer("basis", basis.float(), persistent=False)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def _band_envs(self, stereo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mid = 0.5 * (stereo[:, 0, :] + stereo[:, 1, :]).float()
        side = 0.5 * (stereo[:, 0, :] - stereo[:, 1, :]).float()
        win = self.window.to(device=stereo.device, dtype=torch.float32)
        basis = self.basis.to(device=stereo.device, dtype=torch.float32)
        if mid.shape[-1] < self.n_fft:
            pad = self.n_fft - mid.shape[-1]
            mid = F.pad(mid, (0, pad))
            side = F.pad(side, (0, pad))
        sm = torch.stft(mid, self.n_fft, self.hop_length, window=win, return_complex=True)
        ss = torch.stft(side, self.n_fft, self.hop_length, window=win, return_complex=True)
        pm_spec = (sm.real.square() + sm.imag.square()) / float(self.n_fft)
        ps_spec = (ss.real.square() + ss.imag.square()) / float(self.n_fft)
        bm = torch.matmul(basis, pm_spec)  # (B, K, T)
        bs = torch.matmul(basis, ps_spec)
        if bm.shape[-1] >= 8:
            bm = F.avg_pool1d(bm, kernel_size=8, stride=4)
            bs = F.avg_pool1d(bs, kernel_size=8, stride=4)
        return bm, bs

    @torch.no_grad()
    def precompute_targets(self, target_stereo: torch.Tensor) -> dict[str, torch.Tensor]:
        tm, ts = self._band_envs(target_stereo)
        ref_pow = tm.mean(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        fl = (ref_pow * 1e-5).clamp_min(1e-6)
        return {
            "log_m": torch.log(torch.maximum(tm, fl)),
            "log_s": torch.log(torch.maximum(ts, fl)),
            "floor": fl,
        }

    def forward_per_item(
        self, pred_stereo: torch.Tensor, cached: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        pm, ps = self._band_envs(pred_stereo)
        fl = cached["floor"]
        lm = (torch.log(torch.maximum(pm, fl)) - cached["log_m"]).abs().mean(dim=(1, 2))
        ls = (torch.log(torch.maximum(ps, fl)) - cached["log_s"]).abs().mean(dim=(1, 2))
        return 0.35 * lm + 0.65 * ls

    def forward(self, pred_stereo: torch.Tensor, target_stereo: torch.Tensor) -> torch.Tensor:
        return self.forward_per_item(pred_stereo, self.precompute_targets(target_stereo)).mean()


def _automation_smoothness_per_item(
    r_db: torch.Tensor,
    c_db: torch.Tensor,
    e_db: torch.Tensor,
    curvature: bool = False,
) -> torch.Tensor:
    if not curvature:
        return (
            torch.diff(r_db, dim=1).abs().mean(dim=(1, 2))
            + torch.diff(c_db, dim=1).abs().mean(dim=(1, 2))
            + 0.5 * torch.diff(e_db, dim=1).abs().mean(dim=(1, 2))
        )
    # Issue #1/#3: 2nd-order curvature + slow-slope deadzone allows smooth phrase riding & Mid ducking
    r_d1 = torch.diff(r_db, dim=1).abs()
    r_sm = (
        (torch.diff(r_db, n=2, dim=1).abs().mean(dim=(1, 2)) if r_db.shape[1] >= 3 else r_d1.mean(dim=(1, 2)))
        + 0.25 * F.relu(r_d1 - 0.35).mean(dim=(1, 2))
    )
    c_d1 = torch.diff(c_db, dim=1).abs()
    c_sm = (
        (torch.diff(c_db, n=2, dim=1).abs().mean(dim=(1, 2)) if c_db.shape[1] >= 3 else c_d1.mean(dim=(1, 2)))
        + 0.25 * F.relu(c_d1 - 0.30).mean(dim=(1, 2))
    )
    e_sm = 0.4 * torch.diff(e_db, dim=1).abs().mean(dim=(1, 2))
    return r_sm + c_sm + e_sm


class VoxGlueLoss(nn.Module):
    """Combined MR-STFT + Mid/Side + Vocal + Loudness + Space + Automation Smoothness loss."""

    def __init__(self, weights: LossWeights | None = None, sample_rate_hz: int = 48_000) -> None:
        super().__init__()
        self.w = weights or LossWeights()
        self.sample_rate_hz = sample_rate_hz
        self.mr_stft = MultiResolutionSTFTLoss(perceptual_floor_db=self.w.perceptual_floor_db)
        self.space_env = (
            StereoSpaceEnvelopeLoss(sample_rate_hz=sample_rate_hz)
            if self.w.stereo_space_env > 0.0
            else None
        )
        self.erb_mod = (
            ErbPerceptualAndModulationLoss(sample_rate_hz=sample_rate_hz)
            if (self.w.erb_stft_aux > 0.0 or self.w.modulation_env_aux > 0.0)
            else None
        )

    def forward(
        self,
        mix_pred: torch.Tensor,
        mix_target: torch.Tensor,
        vocal_wet_pred: torch.Tensor,
        vocal_target: torch.Tensor,
        rider_db: torch.Tensor,
        bgm_mid_cut_db: torch.Tensor,
        vocal_eq_db: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        mix_loss, ms_loss = self.mr_stft.forward_stereo_and_mid_side(mix_pred, mix_target)

        if vocal_target.ndim == 2:
            vocal_target_stereo = vocal_target.unsqueeze(1).expand_as(vocal_wet_pred)
        else:
            vocal_target_stereo = vocal_target

        if self.space_env is not None:
            p_mid = 0.5 * (vocal_wet_pred[:, 0, :] + vocal_wet_pred[:, 1, :])
            t_mid = 0.5 * (vocal_target_stereo[:, 0, :] + vocal_target_stereo[:, 1, :])
            voc_loss = self.mr_stft(p_mid, t_mid)
            space_loss = self.space_env(vocal_wet_pred, vocal_target_stereo)
        else:
            voc_loss = self.mr_stft(vocal_wet_pred, vocal_target_stereo)
            space_loss = mix_loss.new_zeros(())

        loud_loss = short_term_loudness_loss(mix_pred, mix_target, self.sample_rate_hz)
        voc_loud_loss = (
            short_term_loudness_loss(vocal_wet_pred, vocal_target_stereo, self.sample_rate_hz)
            if self.w.vocal_loudness > 0.0
            else mix_loss.new_zeros(())
        )

        smooth_loss = _automation_smoothness_per_item(
            rider_db, bgm_mid_cut_db, vocal_eq_db, curvature=self.w.curvature_smoothness
        ).mean()

        total = (
            self.w.mix_stft * mix_loss
            + self.w.mid_side_stft * ms_loss
            + self.w.vocal_stft * voc_loss
            + self.w.vocal_loudness * voc_loud_loss
            + self.w.stereo_space_env * space_loss
            + self.w.loudness * loud_loss
            + self.w.smoothness * smooth_loss
        )
        metrics = {
            "loss": float(total.detach().item()),
            "mix_stft": float(mix_loss.detach().item()),
            "ms_stft": float(ms_loss.detach().item()),
            "voc_stft": float(voc_loss.detach().item()),
            "loudness": float(loud_loss.detach().item()),
            "smooth": float(smooth_loss.detach().item()),
        }
        if self.w.vocal_loudness > 0.0:
            metrics["voc_loud"] = float(voc_loud_loss.detach().item())
        metrics["voc_contour"] = float(
            vocal_contour_loss(vocal_wet_pred, vocal_target_stereo, self.sample_rate_hz).detach().item()
        )
        if self.space_env is not None:
            metrics["space_env"] = float(space_loss.detach().item())
        return total, metrics

    def forward_moe(
        self,
        console: nn.Module,
        vocal_dry: torch.Tensor,
        bgm_stereo: torch.Tensor,
        mix_target: torch.Tensor,
        vocal_target: torch.Tensor,
        router_probs: torch.Tensor,
        rider_all: torch.Tensor,
        vocal_eq_all: torch.Tensor,
        bgm_cut_all: torch.Tensor,
        global_all: torch.Tensor,
        *,
        is_true_stem: torch.Tensor | None = None,
        bgm_cut_target_db: torch.Tensor | None = None,
        tau: float = 0.25,
        balance_weight: float = 0.03,
        min_resp: float = 0.0,
        use_checkpoint: bool = True,
        gate_pseudo_spatial: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Memory-safe Soft-EM MoE surrogate loss across all M experts with v3 & v4 perceptual terms."""
        bsz, num_experts = router_probs.shape
        device = mix_target.device
        if vocal_target.ndim == 2:
            vocal_target_stereo = vocal_target.unsqueeze(1).expand(bsz, 2, vocal_target.shape[-1])
        else:
            vocal_target_stereo = vocal_target

        if is_true_stem is None:
            true_mask = torch.ones((bsz,), device=device, dtype=torch.float32)
        else:
            true_mask = is_true_stem.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)

        has_any_true = bool((true_mask > 0.0).any().item())
        cached_mix_targets = self.mr_stft.precompute_stereo_targets(mix_target)
        cached_loud_targets = precompute_loudness_targets(mix_target, self.sample_rate_hz)
        cached_voc_targets = (
            self.mr_stft.precompute_stereo_targets(vocal_target_stereo) if has_any_true else None
        )
        cached_voc_loud = (
            precompute_loudness_targets(vocal_target_stereo, self.sample_rate_hz)
            if self.w.vocal_loudness > 0.0
            else None
        )
        cached_voc_contour = (
            precompute_vocal_contour_targets(vocal_target_stereo, self.sample_rate_hz)
            if (self.w.vocal_contour_aux > 0.0 and has_any_true)
            else None
        )
        cached_voc_active_db = (
            precompute_active_vocal_db_targets(vocal_target_stereo, self.sample_rate_hz)
            if (self.w.vocal_lufs_balance_aux > 0.0 and has_any_true)
            else None
        )
        cached_mix_active_db = (
            precompute_active_vocal_db_targets(mix_target, self.sample_rate_hz)
            if self.w.mix_lufs_balance_aux > 0.0
            else None
        )
        cached_erb_mix = self.erb_mod.precompute_targets(mix_target) if self.erb_mod is not None else None
        cached_erb_voc = (
            self.erb_mod.precompute_targets(vocal_target_stereo)
            if (self.erb_mod is not None and has_any_true)
            else None
        )
        cached_space_targets = (
            self.space_env.precompute_targets(vocal_target_stereo)
            if (self.space_env is not None and has_any_true)
            else None
        )
        use_spatial_gate = bool(gate_pseudo_spatial or self.space_env is not None)
        cut_tgt_f = bgm_cut_target_db.float() if (bgm_cut_target_db is not None and self.w.bgm_cut_aux > 0.0) else None

        def _eval_expert(
            v_in: torch.Tensor,
            b_in: torch.Tensor,
            r_db: torch.Tensor,
            e_db: torch.Tensor,
            c_db: torch.Tensor,
            g_p: torch.Tensor,
            t_mask: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if use_spatial_gate:
                # Binary physical gate: keep 1.0x reverb send on any stereo-supervised item (t_mask > 0),
                # and zero reverb send ONLY on mono-only legacy pseudo stems (t_mask == 0).
                t_col = (t_mask > 0.0).to(dtype=g_p.dtype).unsqueeze(-1)
                g_eff = torch.cat([g_p[:, :6], g_p[:, 6:8] * t_col, g_p[:, 8:]], dim=-1)
            else:
                g_eff = g_p
            mix_p, voc_wet, _ = console(v_in, b_in, r_db, e_db, c_db, g_eff)
            mix_l, ms_l = self.mr_stft.forward_stereo_and_mid_side_per_item(mix_p, cached_mix_targets)
            loud_l = short_term_loudness_loss_per_item(mix_p, cached_loud_targets, self.sample_rate_hz)
            if cached_voc_targets is not None:
                if self.space_env is not None:
                    # v4: phase-free Mid timbre MR-STFT + coarse StereoSpaceEnvelopeLoss
                    voc_l = self.mr_stft.forward_mid_per_item(voc_wet, cached_voc_targets) * t_mask
                elif gate_pseudo_spatial:
                    voc_lr, voc_ms = self.mr_stft.forward_stereo_and_mid_side_per_item(
                        voc_wet, cached_voc_targets
                    )
                    voc_l = (0.55 * voc_lr + 0.45 * voc_ms) * t_mask
                else:
                    voc_l = self.mr_stft.forward_stereo_per_item(voc_wet, cached_voc_targets) * t_mask
            else:
                voc_l = mix_l.new_zeros((bsz,))
            smooth_l = _automation_smoothness_per_item(
                r_db, c_db, e_db, curvature=self.w.curvature_smoothness
            )
            tot_l = (
                self.w.mix_stft * mix_l
                + self.w.mid_side_stft * ms_l
                + self.w.vocal_stft * voc_l
                + self.w.loudness * loud_l
                + self.w.smoothness * smooth_l
            )
            if cached_voc_loud is not None:
                voc_loud_l = short_term_loudness_loss_per_item(voc_wet, cached_voc_loud, self.sample_rate_hz)
                tot_l = tot_l + self.w.vocal_loudness * voc_loud_l
            if cached_voc_contour is not None:
                voc_cnt_l = vocal_contour_loss_per_item(voc_wet, cached_voc_contour) * t_mask
                tot_l = tot_l + self.w.vocal_contour_aux * voc_cnt_l
            if cached_voc_active_db is not None:
                voc_bal_l = active_vocal_db_loss_per_item(voc_wet, cached_voc_active_db) * t_mask
                tot_l = tot_l + self.w.vocal_lufs_balance_aux * voc_bal_l
            if cached_mix_active_db is not None:
                mix_bal_l = active_mix_db_loss_per_item(mix_p, cached_mix_active_db)
                tot_l = tot_l + self.w.mix_lufs_balance_aux * mix_bal_l
            if self.erb_mod is not None and cached_erb_mix is not None:
                e_mix, m_mix = self.erb_mod.forward_per_item(mix_p, cached_erb_mix)
                if cached_erb_voc is not None:
                    e_voc, m_voc = self.erb_mod.forward_per_item(voc_wet, cached_erb_voc)
                    e_l = 0.60 * e_mix + 0.40 * e_voc * t_mask
                    m_l = 0.60 * m_mix + 0.40 * m_voc * t_mask
                else:
                    e_l = e_mix
                    m_l = m_mix
                tot_l = tot_l + self.w.erb_stft_aux * e_l + self.w.modulation_env_aux * m_l
            if self.w.comp_squash_reg > 0.0:
                comp_th_db = -28.0 + 18.0 * g_eff[:, 2].clamp(0.0, 1.0)
                tot_l = tot_l + self.w.comp_squash_reg * F.relu(-22.5 - comp_th_db).square()
            if self.w.reverb_tail_reg > 0.0:
                rev_send = 0.50 * g_eff[:, 7].clamp(0.0, 1.0)
                rt60_s = 0.4 + 2.0 * g_eff[:, 8].clamp(0.0, 1.0)
                rev_reg = (
                    F.relu(rt60_s - 1.55).square()
                    + 4.0 * F.relu(rev_send * rt60_s - 0.24).square()
                ) * (t_mask > 0.0).to(dtype=g_eff.dtype)
                tot_l = tot_l + self.w.reverb_tail_reg * rev_reg
            if cached_space_targets is not None and self.space_env is not None:
                space_l = self.space_env.forward_per_item(voc_wet, cached_space_targets) * t_mask
                tot_l = tot_l + self.w.stereo_space_env * space_l
            if cut_tgt_f is not None:
                if self.w.bgm_cut_huber:
                    has_syn = (cut_tgt_f.amax(dim=(1, 2), keepdim=True) > 0.05).float()
                    hop_f = int(getattr(console, "hop_length", 960))
                    t_f = int(c_db.shape[1])
                    usable_f = min(int(v_in.shape[-1]), t_f * hop_f)
                    n_vf = usable_f // max(1, hop_f)
                    if n_vf >= 1:
                        v_frm = (
                            v_in[:, : n_vf * hop_f]
                            .float()
                            .view(bsz, n_vf, hop_f)
                            .square()
                            .mean(dim=-1)
                            .clamp_min(EPS)
                            .sqrt()
                        )
                        if n_vf < t_f:
                            v_frm = F.pad(v_frm, (0, t_f - n_vf))
                    else:
                        v_frm = c_db.new_zeros((bsz, t_f))
                    v_ref = v_frm.amax(dim=-1, keepdim=True).clamp_min(1e-5)
                    v_sil = (v_frm < 0.06 * v_ref).float().unsqueeze(-1)
                    w_syn = torch.where(
                        cut_tgt_f > 0.05,
                        torch.full_like(cut_tgt_f, float(self.w.bgm_cut_pos_weight)),
                        torch.ones_like(cut_tgt_f),
                    )
                    # Augmented items: asymmetric weighted Huber; un-augmented real mixes:
                    # zero penalty during active singing, 0.5 penalty only in silent pauses.
                    w_cut = has_syn * w_syn + (1.0 - has_syn) * (0.5 * v_sil)
                    cut_aux_l = (
                        F.smooth_l1_loss(c_db, cut_tgt_f, beta=0.25, reduction="none") * w_cut
                    ).mean(dim=(1, 2))
                else:
                    cut_aux_l = (c_db - cut_tgt_f).abs().mean(dim=(1, 2))
                tot_l = tot_l + self.w.bgm_cut_aux * cut_aux_l
            return tot_l, mix_l, ms_l, voc_l, loud_l, smooth_l

        v_f = vocal_dry.float()
        b_f = bgm_stereo.float()
        tot_list: list[torch.Tensor] = []
        mix_list: list[torch.Tensor] = []
        ms_list: list[torch.Tensor] = []
        voc_list: list[torch.Tensor] = []
        loud_list: list[torch.Tensor] = []
        smooth_list: list[torch.Tensor] = []

        do_ckpt = bool(use_checkpoint and torch.is_grad_enabled())
        for m_idx in range(num_experts):
            r_m = rider_all[:, m_idx].float()
            e_m = vocal_eq_all[:, m_idx].float()
            c_m = bgm_cut_all[:, m_idx].float()
            g_m = global_all[:, m_idx].float()
            if do_ckpt:
                tot_m, mix_m, ms_m, voc_m, loud_m, sm_m = grad_checkpoint(
                    _eval_expert, v_f, b_f, r_m, e_m, c_m, g_m, true_mask, use_reentrant=False
                )
            else:
                tot_m, mix_m, ms_m, voc_m, loud_m, sm_m = _eval_expert(
                    v_f, b_f, r_m, e_m, c_m, g_m, true_mask
                )
            tot_list.append(tot_m)
            mix_list.append(mix_m)
            ms_list.append(ms_m)
            voc_list.append(voc_m)
            loud_list.append(loud_m)
            smooth_list.append(sm_m)

        l_mat = torch.stack(tot_list, dim=1)       # (B, M)
        mix_mat = torch.stack(mix_list, dim=1)     # (B, M)
        ms_mat = torch.stack(ms_list, dim=1)       # (B, M)
        voc_mat = torch.stack(voc_list, dim=1)     # (B, M)
        loud_mat = torch.stack(loud_list, dim=1)   # (B, M)
        sm_mat = torch.stack(smooth_list, dim=1)   # (B, M)

        pi = router_probs.float().clamp_min(1e-6)
        safe_tau = max(0.05, float(tau))
        with torch.no_grad():
            post_logits = torch.log(pi) - l_mat.detach() / safe_tau
            resp = F.softmax(post_logits, dim=-1)
            if min_resp > 0.0:
                eps = min(float(min_resp), 0.5 / float(num_experts))
                resp = (1.0 - eps * num_experts) * resp + eps

        # Exact EM surrogate: stable gradient scale at every tau
        expert_audio_loss = (resp * l_mat).sum(dim=-1).mean()
        router_ce = -(resp * torch.log(pi)).sum(dim=-1).mean()
        mean_r = resp.mean(dim=0)
        mean_pi = pi.mean(dim=0)
        balance_loss = float(num_experts) * (mean_r * mean_pi).sum()

        total_loss = expert_audio_loss + 0.15 * router_ce + float(balance_weight) * balance_loss

        with torch.no_grad():
            top1 = torch.argmax(pi, dim=-1)
            idx_b = torch.arange(bsz, device=device)
            usage = [float(mean_r[m].item()) for m in range(num_experts)]
            router_usage = [float(mean_pi[m].item()) for m in range(num_experts)]
            metrics: dict[str, Any] = {
                "loss": float(total_loss.detach().item()),
                "em_audio": float(expert_audio_loss.detach().item()),
                "mix_stft": float(mix_mat[idx_b, top1].mean().item()),
                "ms_stft": float(ms_mat[idx_b, top1].mean().item()),
                "voc_stft": float(voc_mat[idx_b, top1].mean().item()),
                "loudness": float(loud_mat[idx_b, top1].mean().item()),
                "smooth": float(sm_mat[idx_b, top1].mean().item()),
                "router_ce": float(router_ce.detach().item()),
                "balance": float(balance_loss.detach().item()),
                "expert_resp": usage,
                "expert_pi": router_usage,
            }
        return total_loss, metrics

    def forward_factored_moe(
        self,
        console: nn.Module,
        vocal_dry: torch.Tensor,
        bgm_stereo: torch.Tensor,
        mix_target: torch.Tensor,
        vocal_target: torch.Tensor,
        rider_db: torch.Tensor,
        vocal_eq_db: torch.Tensor,
        bgm_mid_cut_db: torch.Tensor,
        global_params: torch.Tensor,
        routing_aux: dict[str, torch.Tensor],
        *,
        is_true_stem: torch.Tensor | None = None,
        bgm_cut_target_db: torch.Tensor | None = None,
        balance_weight: float = 0.03,
        min_resp: float = 0.0,
        tv_weight: float = 0.015,
        entropy_weight: float = 0.006,
        ortho_weight: float = 0.05,
        gate_pseudo_spatial: bool = False,
        has_any_true_override: bool | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Single-pass differentiable loss for v5 time-varying soft-routed Dyn ⊥ Space MoE.

        Eliminates train/eval soft-blending mismatch (~3x faster than M-pass Soft-EM) while
        enforcing Switch load-balancing, phrase-rate temporal routing smoothness, decisive
        per-frame routing entropy, and cross-covariance orthogonality between Dyn and Space routers.
        """
        bsz = int(mix_target.shape[0])
        device = mix_target.device
        if vocal_target.ndim == 2:
            vocal_target_stereo = vocal_target.unsqueeze(1).expand(bsz, 2, vocal_target.shape[-1])
        else:
            vocal_target_stereo = vocal_target

        if is_true_stem is None:
            true_mask = torch.ones((bsz,), device=device, dtype=torch.float32)
        else:
            true_mask = is_true_stem.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)

        has_any_true = (
            bool((true_mask > 0.0).any().item())
            if has_any_true_override is None
            else bool(has_any_true_override)
        )
        cached_mix_targets = self.mr_stft.precompute_stereo_targets(mix_target)
        cached_loud_targets = precompute_loudness_targets(mix_target, self.sample_rate_hz)
        cached_voc_targets = (
            self.mr_stft.precompute_stereo_targets(vocal_target_stereo) if has_any_true else None
        )
        cached_voc_loud = (
            precompute_loudness_targets(vocal_target_stereo, self.sample_rate_hz)
            if self.w.vocal_loudness > 0.0
            else None
        )
        cached_voc_contour = (
            precompute_vocal_contour_targets(vocal_target_stereo, self.sample_rate_hz)
            if (self.w.vocal_contour_aux > 0.0 and has_any_true)
            else None
        )
        cached_voc_active_db = (
            precompute_active_vocal_db_targets(vocal_target_stereo, self.sample_rate_hz)
            if (self.w.vocal_lufs_balance_aux > 0.0 and has_any_true)
            else None
        )
        cached_mix_active_db = (
            precompute_active_vocal_db_targets(mix_target, self.sample_rate_hz)
            if self.w.mix_lufs_balance_aux > 0.0
            else None
        )
        cached_erb_mix = self.erb_mod.precompute_targets(mix_target) if self.erb_mod is not None else None
        cached_erb_voc = (
            self.erb_mod.precompute_targets(vocal_target_stereo)
            if (self.erb_mod is not None and has_any_true)
            else None
        )
        cached_space_targets = (
            self.space_env.precompute_targets(vocal_target_stereo)
            if (self.space_env is not None and has_any_true)
            else None
        )

        g_p = global_params.float()
        use_spatial_gate = bool(gate_pseudo_spatial or self.space_env is not None)
        if use_spatial_gate:
            t_col = (true_mask > 0.0).to(dtype=g_p.dtype).unsqueeze(-1)
            g_eff = torch.cat([g_p[:, :6], g_p[:, 6:8] * t_col, g_p[:, 8:]], dim=-1)
        else:
            g_eff = g_p

        v_in = vocal_dry.float()
        b_in = bgm_stereo.float()
        r_db = rider_db.float()
        e_db = vocal_eq_db.float()
        c_db = bgm_mid_cut_db.float()

        mix_p, voc_wet, _ = console(v_in, b_in, r_db, e_db, c_db, g_eff)
        mix_l, ms_l = self.mr_stft.forward_stereo_and_mid_side_per_item(mix_p, cached_mix_targets)
        loud_l = short_term_loudness_loss_per_item(mix_p, cached_loud_targets, self.sample_rate_hz)

        if cached_voc_targets is not None:
            if self.space_env is not None:
                voc_l = self.mr_stft.forward_mid_per_item(voc_wet, cached_voc_targets) * true_mask
            elif gate_pseudo_spatial:
                voc_lr, voc_ms = self.mr_stft.forward_stereo_and_mid_side_per_item(
                    voc_wet, cached_voc_targets
                )
                voc_l = (0.55 * voc_lr + 0.45 * voc_ms) * true_mask
            else:
                voc_l = self.mr_stft.forward_stereo_per_item(voc_wet, cached_voc_targets) * true_mask
        else:
            voc_l = mix_l.new_zeros((bsz,))

        smooth_l = _automation_smoothness_per_item(
            r_db, c_db, e_db, curvature=self.w.curvature_smoothness
        )
        tot_l = (
            self.w.mix_stft * mix_l
            + self.w.mid_side_stft * ms_l
            + self.w.vocal_stft * voc_l
            + self.w.loudness * loud_l
            + self.w.smoothness * smooth_l
        )
        if cached_voc_loud is not None:
            tot_l = tot_l + self.w.vocal_loudness * short_term_loudness_loss_per_item(
                voc_wet, cached_voc_loud, self.sample_rate_hz
            )
        if cached_voc_contour is not None:
            tot_l = tot_l + self.w.vocal_contour_aux * vocal_contour_loss_per_item(
                voc_wet, cached_voc_contour
            ) * true_mask
        if cached_voc_active_db is not None:
            tot_l = tot_l + self.w.vocal_lufs_balance_aux * active_vocal_db_loss_per_item(
                voc_wet, cached_voc_active_db
            ) * true_mask
        if cached_mix_active_db is not None:
            tot_l = tot_l + self.w.mix_lufs_balance_aux * active_mix_db_loss_per_item(
                mix_p, cached_mix_active_db
            )
        if self.erb_mod is not None and cached_erb_mix is not None:
            e_mix, m_mix = self.erb_mod.forward_per_item(mix_p, cached_erb_mix)
            if cached_erb_voc is not None:
                e_voc, m_voc = self.erb_mod.forward_per_item(voc_wet, cached_erb_voc)
                e_l = 0.60 * e_mix + 0.40 * e_voc * true_mask
                m_l = 0.60 * m_mix + 0.40 * m_voc * true_mask
            else:
                e_l = e_mix
                m_l = m_mix
            tot_l = tot_l + self.w.erb_stft_aux * e_l + self.w.modulation_env_aux * m_l
        if self.w.comp_squash_reg > 0.0:
            comp_th_db = -28.0 + 18.0 * g_eff[:, 2].clamp(0.0, 1.0)
            tot_l = tot_l + self.w.comp_squash_reg * F.relu(-22.5 - comp_th_db).square()
        if self.w.reverb_tail_reg > 0.0:
            rev_send = 0.50 * g_eff[:, 7].clamp(0.0, 1.0)
            rt60_s = 0.4 + 2.0 * g_eff[:, 8].clamp(0.0, 1.0)
            rev_reg = (
                F.relu(rt60_s - 1.55).square()
                + 4.0 * F.relu(rev_send * rt60_s - 0.24).square()
            ) * (true_mask > 0.0).to(dtype=g_eff.dtype)
            tot_l = tot_l + self.w.reverb_tail_reg * rev_reg
        if cached_space_targets is not None and self.space_env is not None:
            tot_l = tot_l + self.w.stereo_space_env * (
                self.space_env.forward_per_item(voc_wet, cached_space_targets) * true_mask
            )
        cut_tgt_f = (
            bgm_cut_target_db.float()
            if (bgm_cut_target_db is not None and self.w.bgm_cut_aux > 0.0)
            else None
        )
        if cut_tgt_f is not None:
            if self.w.bgm_cut_huber:
                has_syn = (cut_tgt_f.amax(dim=(1, 2), keepdim=True) > 0.05).float()
                hop_f = int(getattr(console, "hop_length", 960))
                t_f = int(c_db.shape[1])
                usable_f = min(int(v_in.shape[-1]), t_f * hop_f)
                n_vf = usable_f // max(1, hop_f)
                if n_vf >= 1:
                    v_frm = (
                        v_in[:, : n_vf * hop_f]
                        .view(bsz, n_vf, hop_f)
                        .square()
                        .mean(dim=-1)
                        .clamp_min(EPS)
                        .sqrt()
                    )
                    if n_vf < t_f:
                        v_frm = F.pad(v_frm, (0, t_f - n_vf))
                else:
                    v_frm = c_db.new_zeros((bsz, t_f))
                v_ref = v_frm.amax(dim=-1, keepdim=True).clamp_min(1e-5)
                v_sil = (v_frm < 0.06 * v_ref).float().unsqueeze(-1)
                w_syn = torch.where(
                    cut_tgt_f > 0.05,
                    torch.full_like(cut_tgt_f, float(self.w.bgm_cut_pos_weight)),
                    torch.ones_like(cut_tgt_f),
                )
                w_cut = has_syn * w_syn + (1.0 - has_syn) * (0.5 * v_sil)
                cut_aux_l = (
                    F.smooth_l1_loss(c_db, cut_tgt_f, beta=0.25, reduction="none") * w_cut
                ).mean(dim=(1, 2))
            else:
                cut_aux_l = (c_db - cut_tgt_f).abs().mean(dim=(1, 2))
            tot_l = tot_l + self.w.bgm_cut_aux * cut_aux_l

        audio_loss = tot_l.mean()

        # Routing regularizers on un-floored raw router distributions (prevents hiding behind mixing floor)
        pi_dyn_raw = routing_aux.get("pi_dyn_raw", routing_aux["pi_dyn_eq"]).float().clamp_min(1e-6)
        pi_space_raw = routing_aux.get("pi_space_raw", routing_aux["pi_space"]).float().clamp_min(1e-6)
        pi_dyn_bar = routing_aux["pi_dyn_bar"].float().clamp_min(1e-6)  # (B, K_d)
        k_dyn = int(pi_dyn_bar.shape[-1])
        k_space = int(pi_space_raw.shape[-1])

        # 1. Switch-style load balancing for both Dyn and Space routers
        with torch.no_grad():
            f_dyn = F.one_hot(pi_dyn_raw.argmax(dim=-1), num_classes=k_dyn).float().mean(dim=(0, 1))
            f_space = F.one_hot(pi_space_raw.argmax(dim=-1), num_classes=k_space).float().mean(dim=0)
        p_dyn = pi_dyn_raw.mean(dim=(0, 1))
        p_space = pi_space_raw.mean(dim=0)
        bal_loss = float(k_dyn) * (p_dyn * f_dyn).sum() + float(k_space) * (p_space * f_space).sum()

        # 1b. Non-vanishing Huber hinge in log-average-probability space (revives starved logits even at p=1e-30)
        if min_resp > 0.0:
            floor_d = max(1e-4, min(float(min_resp), 0.80 / float(k_dyn)))
            floor_s = max(1e-4, min(float(min_resp), 0.80 / float(k_space)))
            if "log_pi_dyn" in routing_aux:
                lp_d = routing_aux["log_pi_dyn"].float()
                log_p_dyn = torch.logsumexp(lp_d, dim=(0, 1)) - math.log(
                    float(max(1, lp_d.shape[0] * lp_d.shape[1]))
                )
            else:
                log_p_dyn = torch.log(p_dyn.clamp_min(1e-6))
            if "log_pi_space" in routing_aux:
                lp_s = routing_aux["log_pi_space"].float()
                log_p_space = torch.logsumexp(lp_s, dim=0) - math.log(
                    float(max(1, lp_s.shape[0]))
                )
            else:
                log_p_space = torch.log(p_space.clamp_min(1e-6))
            deficit_d = F.relu(math.log(floor_d) - log_p_dyn)
            deficit_s = F.relu(math.log(floor_s) - log_p_space)
            dead_floor_loss = 0.15 * (
                F.smooth_l1_loss(deficit_d, torch.zeros_like(deficit_d), beta=1.0, reduction="sum")
                + F.smooth_l1_loss(deficit_s, torch.zeros_like(deficit_s), beta=1.0, reduction="sum")
            )
        else:
            dead_floor_loss = audio_loss.new_zeros(())

        # 2. Phrase-rate temporal TV smoothness on Π_dyn(t_eq)
        if pi_dyn_raw.shape[1] > 1:
            tv_dyn = (pi_dyn_raw[:, 1:, :] - pi_dyn_raw[:, :-1, :]).abs().sum(dim=-1).mean()
        else:
            tv_dyn = audio_loss.new_zeros(())

        # 3. Normalized Shannon entropy encouraging decisive routing specialization
        h_dyn = -(pi_dyn_raw * torch.log(pi_dyn_raw)).sum(dim=-1).mean() / max(math.log(k_dyn), 1e-6)
        h_space = -(pi_space_raw * torch.log(pi_space_raw)).sum(dim=-1).mean() / max(math.log(k_space), 1e-6)
        ent_loss = 0.5 * (h_dyn + h_space)

        # 4. Cross-router covariance orthogonality (Dyn ⊥ Space statistical independence)
        if bsz >= 2:
            pi_dyn_raw_bar = pi_dyn_raw.mean(dim=1)
            pd_c = pi_dyn_raw_bar - pi_dyn_raw_bar.mean(dim=0, keepdim=True)
            ps_c = pi_space_raw - pi_space_raw.mean(dim=0, keepdim=True)
            cov = torch.matmul(pd_c.transpose(0, 1), ps_c) / float(max(1, bsz - 1))
            ortho_loss = cov.square().sum() * float(k_dyn * k_space)
        else:
            ortho_loss = audio_loss.new_zeros(())

        total_loss = (
            audio_loss
            + float(balance_weight) * bal_loss
            + dead_floor_loss
            + float(tv_weight) * tv_dyn
            + float(entropy_weight) * ent_loss
            + float(ortho_weight) * ortho_loss
        )

        with torch.no_grad():
            metrics: dict[str, Any] = {
                "loss": float(total_loss.detach().item()),
                "audio_loss": float(audio_loss.detach().item()),
                "mix_stft": float(mix_l.mean().item()),
                "ms_stft": float(ms_l.mean().item()),
                "voc_stft": float(voc_l.mean().item()),
                "loudness": float(loud_l.mean().item()),
                "smooth": float(smooth_l.mean().item()),
                "balance": float(bal_loss.detach().item()),
                "dead_floor": float(dead_floor_loss.detach().item()),
                "dyn_tv": float(tv_dyn.detach().item()),
                "ortho": float(ortho_loss.detach().item()),
                "expert_resp": [float(p_dyn[m].item()) for m in range(k_dyn)],
                "space_pi": [float(p_space[s].item()) for s in range(k_space)],
            }
        return total_loss, metrics
