# SPDX-License-Identifier: Apache-2.0
"""Composite perceptual losses for training VoxGlue against reference mixes."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from voxglue.config import LossWeights

EPS = 1e-7


class MultiResolutionSTFTLoss(nn.Module):
    """Spectral convergence + log-magnitude L1 across multiple STFT resolutions."""

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (512, 1024, 2048, 4096),
        hop_divisor: int = 4,
    ) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_divisor = hop_divisor
        for n_fft in fft_sizes:
            self.register_buffer(f"win_{n_fft}", torch.hann_window(n_fft), persistent=False)

    def _single_scale(self, pred: torch.Tensor, target: torch.Tensor, n_fft: int) -> torch.Tensor:
        hop = max(1, n_fft // self.hop_divisor)
        win = getattr(self, f"win_{n_fft}").to(device=pred.device, dtype=pred.dtype)
        # Flatten leading batch/channel dims
        p_flat = pred.reshape(-1, pred.shape[-1]).float()
        t_flat = target.reshape(-1, target.shape[-1]).float()
        if p_flat.shape[-1] < n_fft:
            pad = n_fft - p_flat.shape[-1]
            p_flat = F.pad(p_flat, (0, pad))
            t_flat = F.pad(t_flat, (0, pad))

        w = win.float()
        p_spec = torch.stft(p_flat, n_fft=n_fft, hop_length=hop, window=w, return_complex=True)
        t_spec = torch.stft(t_flat, n_fft=n_fft, hop_length=hop, window=w, return_complex=True)
        p_mag = torch.sqrt(p_spec.real.square() + p_spec.imag.square() + EPS)
        t_mag = torch.sqrt(t_spec.real.square() + t_spec.imag.square() + EPS)

        sc = torch.norm(t_mag - p_mag, p="fro", dim=(-2, -1)) / (
            torch.norm(t_mag, p="fro", dim=(-2, -1)) + EPS
        )
        log_l1 = F.l1_loss(torch.log(p_mag + EPS), torch.log(t_mag + EPS), reduction="mean")
        return sc.mean() + log_l1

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


class VoxGlueLoss(nn.Module):
    """Combined MR-STFT + Mid/Side + Vocal + Loudness + Automation Smoothness loss."""

    def __init__(self, weights: LossWeights | None = None, sample_rate_hz: int = 48_000) -> None:
        super().__init__()
        self.w = weights or LossWeights()
        self.sample_rate_hz = sample_rate_hz
        self.mr_stft = MultiResolutionSTFTLoss()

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
        mix_loss = self.mr_stft(mix_pred, mix_target)

        pred_mid = 0.5 * (mix_pred[:, 0, :] + mix_pred[:, 1, :])
        pred_side = 0.5 * (mix_pred[:, 0, :] - mix_pred[:, 1, :])
        tgt_mid = 0.5 * (mix_target[:, 0, :] + mix_target[:, 1, :])
        tgt_side = 0.5 * (mix_target[:, 0, :] - mix_target[:, 1, :])
        ms_loss = 0.5 * (self.mr_stft(pred_mid, tgt_mid) + self.mr_stft(pred_side, tgt_side))

        if vocal_target.ndim == 2:
            vocal_target_stereo = vocal_target.unsqueeze(1).expand_as(vocal_wet_pred)
        else:
            vocal_target_stereo = vocal_target
        voc_loss = self.mr_stft(vocal_wet_pred, vocal_target_stereo)

        loud_loss = short_term_loudness_loss(mix_pred, mix_target, self.sample_rate_hz)

        # Penalize jittery frame-to-frame automation curves
        smooth_loss = (
            torch.diff(rider_db, dim=1).abs().mean()
            + torch.diff(bgm_mid_cut_db, dim=1).abs().mean()
            + 0.5 * torch.diff(vocal_eq_db, dim=1).abs().mean()
        )

        total = (
            self.w.mix_stft * mix_loss
            + self.w.mid_side_stft * ms_loss
            + self.w.vocal_stft * voc_loss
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
        return total, metrics
