# SPDX-License-Identifier: Apache-2.0
"""Composite perceptual losses for training VoxGlue against reference mixes."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from voxglue.config import LossWeights

EPS = 1e-7


class MultiResolutionSTFTLoss(nn.Module):
    """Spectral convergence + log-magnitude L1 across multiple STFT resolutions."""

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (512, 1024, 2048, 4096),
        hop_divisor: int = 2,
    ) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_divisor = hop_divisor
        for n_fft in fft_sizes:
            self.register_buffer(f"win_{n_fft}", torch.hann_window(n_fft), persistent=False)

    @staticmethod
    def _spec_loss(p_spec: torch.Tensor, t_spec: torch.Tensor) -> torch.Tensor:
        p_mag = torch.sqrt(p_spec.real.square() + p_spec.imag.square() + EPS)
        t_mag = torch.sqrt(t_spec.real.square() + t_spec.imag.square() + EPS)
        sc = torch.norm(t_mag - p_mag, p="fro", dim=(-2, -1)) / (
            torch.norm(t_mag, p="fro", dim=(-2, -1)) + EPS
        )
        log_l1 = F.l1_loss(torch.log(p_mag + EPS), torch.log(t_mag + EPS), reduction="mean")
        return sc.mean() + log_l1

    @staticmethod
    def _mag_loss_per_item(
        p_mag: torch.Tensor,
        t_mag: torch.Tensor,
        t_norm: torch.Tensor,
        t_log: torch.Tensor,
    ) -> torch.Tensor:
        """Per-item spectral convergence + log-magnitude L1 from precomputed target magnitudes.

        Inputs have leading batch dim `B` (e.g. `(B, C, F, T)` or `(B, F, T)`), returning `(B,)`.
        """
        reduce_dims = tuple(range(1, p_mag.ndim))
        sc = torch.linalg.vector_norm((t_mag - p_mag).flatten(1), ord=2, dim=1) / (t_norm + EPS)
        log_l1 = (torch.log(p_mag + EPS) - t_log).abs().mean(dim=reduce_dims)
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
            cached.append(
                {
                    "n_fft": torch.tensor(n_fft),
                    "lr_mag": t_mag,
                    "lr_norm": torch.linalg.vector_norm(t_mag.flatten(1), ord=2, dim=1),
                    "lr_log": torch.log(t_mag + EPS),
                    "mid_mag": t_mid_mag,
                    "mid_norm": torch.linalg.vector_norm(t_mid_mag.flatten(1), ord=2, dim=1),
                    "mid_log": torch.log(t_mid_mag + EPS),
                    "side_mag": t_side_mag,
                    "side_norm": torch.linalg.vector_norm(t_side_mag.flatten(1), ord=2, dim=1),
                    "side_log": torch.log(t_side_mag + EPS),
                }
            )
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
                p_mag, tgt["lr_mag"], tgt["lr_norm"], tgt["lr_log"]
            )
            p_mid_sp = 0.5 * (p_lr[:, 0] + p_lr[:, 1])
            p_side_sp = 0.5 * (p_lr[:, 0] - p_lr[:, 1])
            p_mid_mag = torch.sqrt(p_mid_sp.real.square() + p_mid_sp.imag.square() + EPS)
            p_side_mag = torch.sqrt(p_side_sp.real.square() + p_side_sp.imag.square() + EPS)
            ms_total = ms_total + 0.5 * (
                self._mag_loss_per_item(p_mid_mag, tgt["mid_mag"], tgt["mid_norm"], tgt["mid_log"])
                + self._mag_loss_per_item(p_side_mag, tgt["side_mag"], tgt["side_norm"], tgt["side_log"])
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
                p_mag, tgt["lr_mag"], tgt["lr_norm"], tgt["lr_log"]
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


class VoxGlueLoss(nn.Module):
    """Combined MR-STFT + Mid/Side + Vocal + Loudness + Automation Smoothness loss (single & Soft-EM MoE)."""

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
        mix_loss, ms_loss = self.mr_stft.forward_stereo_and_mid_side(mix_pred, mix_target)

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
        tau: float = 0.25,
        balance_weight: float = 0.03,
        min_resp: float = 0.0,
        use_checkpoint: bool = True,
        gate_pseudo_spatial: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Memory-safe Soft-EM MoE surrogate loss across all M experts with dynamic pseudo-stem vocal masking.

        Precomputes target STFT & loudness stats ONCE, checkpoints each expert's `DiffVoxConsole`
        evaluation so peak VRAM on 14.6 GiB T4 stays `< 8.5 GiB`, masks `vocal_stft` to `0.0` for
        separated pseudo-stem items (`is_true_stem == 0`), and returns `(loss, metrics_dict)`.
        """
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

        def _eval_expert(
            v_in: torch.Tensor,
            b_in: torch.Tensor,
            r_db: torch.Tensor,
            e_db: torch.Tensor,
            c_db: torch.Tensor,
            g_p: torch.Tensor,
            t_mask: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if gate_pseudo_spatial:
                t_col = t_mask.unsqueeze(-1)
                g_eff = torch.cat([g_p[:, :6], g_p[:, 6:8] * t_col, g_p[:, 8:]], dim=-1)
            else:
                g_eff = g_p
            mix_p, voc_wet, _ = console(v_in, b_in, r_db, e_db, c_db, g_eff)
            mix_l, ms_l = self.mr_stft.forward_stereo_and_mid_side_per_item(mix_p, cached_mix_targets)
            loud_l = short_term_loudness_loss_per_item(mix_p, cached_loud_targets, self.sample_rate_hz)
            if cached_voc_targets is not None:
                if gate_pseudo_spatial:
                    voc_lr, voc_ms = self.mr_stft.forward_stereo_and_mid_side_per_item(
                        voc_wet, cached_voc_targets
                    )
                    voc_l = (0.55 * voc_lr + 0.45 * voc_ms) * t_mask
                else:
                    voc_l = self.mr_stft.forward_stereo_per_item(voc_wet, cached_voc_targets) * t_mask
            else:
                voc_l = mix_l.new_zeros((bsz,))
            smooth_l = (
                torch.diff(r_db, dim=1).abs().mean(dim=(1, 2))
                + torch.diff(c_db, dim=1).abs().mean(dim=(1, 2))
                + 0.5 * torch.diff(e_db, dim=1).abs().mean(dim=(1, 2))
            )
            tot_l = (
                self.w.mix_stft * mix_l
                + self.w.mid_side_stft * ms_l
                + self.w.vocal_stft * voc_l
                + self.w.loudness * loud_l
                + self.w.smoothness * smooth_l
            )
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
