# SPDX-License-Identifier: Apache-2.0
"""VoxGlue v5 (`v5_factored_moe`): Phrase-rate Time-Varying Soft Routing + Orthogonal Dyn ⊥ Space MoE.

Key upgrades over `VoxGlueMoENet` (v4.3):
  1. **Orthogonal Decoupling (`K_dyn=4` ⊥ `K_space=4` -> 16 combinations)**:
     - Foreground Vocal Dynamics/Timbre/Nonlinear/Carving specialists (`dyn_experts`) are completely
       decoupled from 3D Stereo Room/Reverb specialists (`space_experts`), preventing sample dilution
       while multiplying combinatorial expressiveness 4x.
  2. **Phrase-Rate Time-Varying Soft Routing (`Π_dyn(t)`)**:
     - Computes smooth 2.5 Hz (0.4s phrase resolution) routing distributions across `dyn_experts`
       via a 1D temporal conv router and upsamples to 50 Hz (`500` frames) via a precomputed static
       `(500, 25)` linear-interpolation matrix (`torch.matmul`), 100% compatible with Apple 27 CoreAI
       ANE FP16 and ONNX opset 17 with zero dynamic Resize ops.
  3. **Slow Phrase-Level Vocal Level Offset (`phrase_rider_head`)**:
     - Adds a smooth 2.5 Hz non-zero-mean phrase offset inside `rider_db` (`[-2.0, +2.0] dB`) on top
       of the fast voiced-zero-mean syllable rider, closing the verse-to-chorus placement gap without
       changing external tensor shapes.
  4. **Console v5 Nonlinear Controls (`13` global params)**:
     - Extends `global_params` from 10 to 13 (`+exciter_drive, +transient_punch, +deess_strength`)
       and provides exact warm-transfer (`load_v4_into_v5`) from converged `v4.3` checkpoints.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from voxglue.config import VoxGlueConfig
from voxglue.model import CrossStreamBlock
from voxglue.model_v3 import (
    ConformerTCNBlock,
    CrossContextBlock,
    GatedDilatedTCNLayer,
    TimeFreq2DFrontend,
)

# Physical priors for 4 Dynamics/Timbre/Nonlinear experts (9 logits before sigmoid):
# [v_gain, b_gain, comp_th, comp_rat, comp_atk, comp_rel, exciter_drive, transient_punch, deess_strength]
# Neutral points: exciter=0 -> -inf (small drive ~-3.2.. -1.7), transient=0 -> ln(9/13) = -0.3677, deess=1.0 -> ln(17/7) = +0.8873
_DYN_EXPERT_PRIORS: tuple[tuple[float, ...], ...] = (
    # Dyn-0: Transparent Natural / Acoustic
    (0.15, 0.0, 0.1, 0.0, -0.2, -0.2, -3.2, -0.3677, 0.75),
    # Dyn-1: Expressive Ballad / Warm Body
    (0.0, 0.0, 0.2, -0.3, 0.4, 0.3, -2.6, -0.5000, 0.8873),
    # Dyn-2: Crisp Modern Pop / Air & Transient Restorer (shines on DFNet3 / dull mics)
    (0.05, 0.0, -0.5, 0.6, -0.4, -0.4, -1.7, -0.0500, 0.60),
    # Dyn-3: Punchy Dense Band / Aggressive BGM Carver
    (-0.10, 0.0, -0.2, 0.3, 0.1, 0.1, -2.1, 0.1000, 1.15),
)

# Physical priors for 4 orthogonal Spatial/Reverb experts (4 logits before sigmoid):
# [er_send, reverb_send, reverb_rt60_s, reverb_damp_ratio]
_SPACE_EXPERT_PRIORS: tuple[tuple[float, ...], ...] = (
    # Space-0: Intimate Dry Booth / Close Plate
    (-0.8, -1.2, -0.8, 0.2),
    # Space-1: Lush Concert Hall / Ballad
    (0.4, 0.7, 0.8, -0.2),
    # Space-2: Tight Modern Studio Room
    (-0.2, -0.2, -0.2, -0.5),
    # Space-3: Warm Vintage Chamber / Live Glue
    (0.3, -0.3, -0.3, 0.4),
)


def build_linear_upsample_matrix(dst_len: int, src_len: int) -> torch.Tensor:
    """Builds exact `(dst_len, src_len)` row-stochastic linear interpolation matrix.

    Maps phrase centers `c_j = (j + 0.5) * (dst_len / src_len) - 0.5` onto frame indices
    `0..dst_len-1` with clamped endpoints so every row is non-negative and sums strictly to `1.0`.
    """
    mat = torch.zeros(dst_len, src_len, dtype=torch.float32)
    if src_len <= 1:
        mat[:, 0] = 1.0
        return mat
    step = float(dst_len) / float(src_len)
    for t in range(dst_len):
        pos = (float(t) + 0.5) / step - 0.5
        if pos <= 0.0:
            mat[t, 0] = 1.0
        elif pos >= float(src_len - 1):
            mat[t, src_len - 1] = 1.0
        else:
            lo = int(pos)
            hi = lo + 1
            frac = pos - float(lo)
            mat[t, lo] = 1.0 - frac
            mat[t, hi] = frac
    return mat


class DynamicsTimbreExpertBranch(nn.Module):
    """Deep temporal Dynamics, EQ, BGM-Carving & Nonlinear Timbre specialist (`v5`)."""

    def __init__(
        self,
        d_model: int,
        eq_pool: int,
        num_vocal_eq_bands: int,
        num_bgm_cut_bands: int,
        rider_max_db: float,
        phrase_rider_max_db: float,
        vocal_eq_max_db: float,
        bgm_mid_cut_max_db: float,
        dropout: float,
        expert_idx: int,
        dyn_skip_dim: int = 0,
        global_skip_dim: int = 0,
        voiced_gated_rider: bool = True,
        softplus_bgm_carver: bool = True,
        bgm_cut_init_bias: float = -0.15,
        smooth_output_lpf: bool = True,
    ) -> None:
        super().__init__()
        self.eq_pool = int(eq_pool)
        self.rider_max_db = float(rider_max_db)
        self.phrase_rider_max_db = float(phrase_rider_max_db)
        self.vocal_eq_max_db = float(vocal_eq_max_db)
        self.bgm_mid_cut_max_db = float(bgm_mid_cut_max_db)
        self.dyn_skip_dim = int(dyn_skip_dim)
        self.global_skip_dim = int(global_skip_dim)
        self.voiced_gated_rider = bool(voiced_gated_rider)
        self.softplus_bgm_carver = bool(softplus_bgm_carver)
        self.smooth_output_lpf = bool(smooth_output_lpf)
        self.register_buffer(
            "lpf5",
            torch.tensor([0.10, 0.25, 0.30, 0.25, 0.10], dtype=torch.float32),
            persistent=False,
        )

        self.tcn1 = GatedDilatedTCNLayer(d_model, dilation=2, dropout=dropout)
        self.tcn2 = GatedDilatedTCNLayer(d_model, dilation=6, dropout=dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.out_norm = nn.LayerNorm(d_model)

        head_in_dim = d_model + self.dyn_skip_dim
        self.rider_head = nn.Sequential(
            nn.Linear(head_in_dim, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
        )
        self.phrase_rider_head = nn.Sequential(
            nn.Linear(head_in_dim, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
        )
        self.vocal_eq_head = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, num_vocal_eq_bands),
        )
        self.bgm_cut_head = nn.Sequential(
            nn.Linear(head_in_dim, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, num_bgm_cut_bands),
        )
        # 9 outputs: [v_gain, b_gain, comp_th, comp_rat, comp_atk, comp_rel, exciter, transient, deess]
        self.global_dyn_head = nn.Sequential(
            nn.Linear(d_model * 2 + self.global_skip_dim, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 9),
        )

        nn.init.zeros_(self.rider_head[-1].bias)
        nn.init.zeros_(self.phrase_rider_head[-1].weight)
        nn.init.zeros_(self.phrase_rider_head[-1].bias)
        nn.init.zeros_(self.vocal_eq_head[-1].bias)
        if self.softplus_bgm_carver:
            nn.init.constant_(self.bgm_cut_head[-1].bias, float(bgm_cut_init_bias))
        else:
            nn.init.constant_(self.bgm_cut_head[-1].bias, -1.5)
        prior = _DYN_EXPERT_PRIORS[expert_idx % len(_DYN_EXPERT_PRIORS)]
        with torch.no_grad():
            self.global_dyn_head[-1].bias.copy_(torch.tensor(prior, dtype=torch.float32))

    def _apply_lpf5(self, x: torch.Tensor) -> torch.Tensor:
        t_len = x.shape[1]
        if t_len < 2:
            return x
        left = x[:, :1, :].expand(-1, 2, -1)
        right = x[:, -1:, :].expand(-1, 2, -1)
        xp = torch.cat([left, x, right], dim=1)
        w = self.lpf5.to(device=x.device, dtype=x.dtype)
        return (
            w[0] * xp[:, 0:t_len, :]
            + w[1] * xp[:, 1 : t_len + 1, :]
            + w[2] * xp[:, 2 : t_len + 2, :]
            + w[3] * xp[:, 3 : t_len + 3, :]
            + w[4] * xp[:, 4 : t_len + 4, :]
        )

    def forward(
        self,
        x: torch.Tensor,
        upsample_mat: torch.Tensor,
        dyn_feat: torch.Tensor | None = None,
        global_skip: torch.Tensor | None = None,
        v_gate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.tcn1(x)
        h = self.tcn2(h)
        h = h + self.ffn(self.ffn_norm(h))
        h = self.out_norm(h)

        dyn_in = (
            torch.cat([h, dyn_feat], dim=-1)
            if (self.dyn_skip_dim > 0 and dyn_feat is not None)
            else h
        )

        # Fast voiced-zero-mean syllable rider
        r_raw = self.rider_head(dyn_in)
        if self.voiced_gated_rider and v_gate is not None:
            g2 = v_gate * v_gate
            w2 = g2 / g2.sum(dim=1, keepdim=True).clamp_min(1e-3)
            r_centered = r_raw - (r_raw * w2).sum(dim=1, keepdim=True)
            r_u = torch.tanh(r_centered)
            r_voiced_zero = (r_u - (r_u * w2).sum(dim=1, keepdim=True)) * v_gate
            r_scale = r_voiced_zero.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
            rider_fast = self.rider_max_db * (r_voiced_zero / r_scale)
            if self.smooth_output_lpf:
                r_lp = self._apply_lpf5(rider_fast)
                r_sm = (r_lp - (r_lp * w2).sum(dim=1, keepdim=True)) * v_gate
                r_sm_scale = r_sm.abs().amax(dim=1, keepdim=True).clamp_min(self.rider_max_db)
                rider_fast = r_sm * (self.rider_max_db / r_sm_scale)
        else:
            r_centered = r_raw - r_raw.mean(dim=1, keepdim=True)
            r_u = torch.tanh(r_centered)
            r_zero = r_u - r_u.mean(dim=1, keepdim=True)
            r_scale = r_zero.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
            rider_fast = self.rider_max_db * (r_zero / r_scale)
            if self.smooth_output_lpf:
                r_lp = self._apply_lpf5(rider_fast)
                r_sm = r_lp - r_lp.mean(dim=1, keepdim=True)
                r_sm_scale = r_sm.abs().amax(dim=1, keepdim=True).clamp_min(self.rider_max_db)
                rider_fast = r_sm * (self.rider_max_db / r_sm_scale)

        # Pool hidden & dynamics features to 2.5 Hz phrase frames (T_eq = 25)
        h_eq = F.avg_pool1d(
            h.transpose(1, 2),
            kernel_size=self.eq_pool,
            stride=self.eq_pool,
        ).transpose(1, 2)

        if self.phrase_rider_max_db > 0.0:
            dyn_eq_in = F.avg_pool1d(
                dyn_in.transpose(1, 2),
                kernel_size=self.eq_pool,
                stride=self.eq_pool,
            ).transpose(1, 2)
            r_phrase_eq = self.phrase_rider_max_db * torch.tanh(self.phrase_rider_head(dyn_eq_in))
            r_phrase_500 = torch.matmul(upsample_mat, r_phrase_eq)
            if v_gate is not None:
                r_phrase_500 = r_phrase_500 * v_gate
            rider_db = (rider_fast + r_phrase_500).clamp(-self.rider_max_db, self.rider_max_db)
        else:
            rider_db = rider_fast

        vocal_eq_db = self.vocal_eq_max_db * torch.tanh(self.vocal_eq_head(h_eq))

        if self.softplus_bgm_carver:
            raw_cut = self.bgm_cut_head(dyn_in)
            sp_cut = F.softplus(raw_cut * 3.0) * (1.0 / 3.0)
            bgm_mid_cut_db = self.bgm_mid_cut_max_db * torch.tanh(sp_cut / self.bgm_mid_cut_max_db)
        else:
            bgm_mid_cut_db = self.bgm_mid_cut_max_db * torch.sigmoid(self.bgm_cut_head(dyn_in))
        if self.smooth_output_lpf:
            bgm_mid_cut_db = self._apply_lpf5(bgm_mid_cut_db).clamp(0.0, self.bgm_mid_cut_max_db)

        if self.global_skip_dim > 0 and global_skip is not None:
            g_in = torch.cat([h.mean(dim=1), h.amax(dim=1), global_skip], dim=-1)
        else:
            g_in = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=-1)
        g_dyn = torch.sigmoid(self.global_dyn_head(g_in))
        return rider_db, vocal_eq_db, bgm_mid_cut_db, g_dyn


class SpaceExpertBranch(nn.Module):
    """Lightweight orthogonal 3D stereo room & reverb specialist (`K_space=4`)."""

    def __init__(
        self,
        d_model: int,
        dropout: float,
        expert_idx: int,
        global_skip_dim: int = 0,
    ) -> None:
        super().__init__()
        self.global_skip_dim = int(global_skip_dim)
        # Uses dilation=6 so v4.3 experts.{s}.tcn2 weights warm-transfer 1-to-1
        self.tcn = GatedDilatedTCNLayer(d_model, dilation=6, dropout=dropout)
        self.out_norm = nn.LayerNorm(d_model)
        self.space_head = nn.Sequential(
            nn.Linear(d_model * 2 + self.global_skip_dim, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 4),
        )
        prior = _SPACE_EXPERT_PRIORS[expert_idx % len(_SPACE_EXPERT_PRIORS)]
        with torch.no_grad():
            self.space_head[-1].bias.copy_(torch.tensor(prior, dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        global_skip: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.out_norm(self.tcn(x))
        if self.global_skip_dim > 0 and global_skip is not None:
            g_in = torch.cat([h.mean(dim=1), h.amax(dim=1), global_skip], dim=-1)
        else:
            g_in = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=-1)
        return torch.sigmoid(self.space_head(g_in))


class VoxGlueFactoredMoENet(nn.Module):
    """VoxGlue v5 (~9.9M params): Shared Dual-Stream Trunk + Time-Varying Dyn MoE ⊥ Space MoE."""

    def __init__(self, cfg: VoxGlueConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or VoxGlueConfig()
        a = self.cfg.audio
        m = self.cfg.model
        d = m.d_model

        self.v_dim = a.vocal_feat_dim
        self.b_dim = a.bgm_feat_dim
        self.num_experts = max(2, int(m.num_experts))
        self.num_space_experts = max(2, int(m.num_space_experts))
        self.eq_pool = a.vocal_eq_pool_factor
        self.window_frames = int(a.window_frames)
        self.vocal_eq_frames = int(a.vocal_eq_frames)
        self.infer_moe_tau = max(0.05, float(m.infer_moe_tau) if m.infer_moe_tau > 0.0 else 0.15)
        self.time_varying_router = bool(m.time_varying_router)
        self.use_dyn_skip = bool(m.expert_dynamics_skip and a.feature_set == "v4")
        self.use_global_masking_skip = bool(m.global_masking_skip and a.feature_set == "v4")
        self.use_voiced_gated_rider = bool(m.voiced_gated_rider and a.feature_set == "v4")
        self.rider_gate_rel_offset = float(m.rider_gate_rel_offset)
        self.rider_gate_voicing_weight = float(m.rider_gate_voicing_weight)
        self.use_softplus_bgm_carver = bool(m.softplus_bgm_carver)
        self.use_voiced_masking_ctx = bool(m.voiced_masking_ctx and a.feature_set == "v4")
        self.mask_ctx_dim = 16 if self.use_global_masking_skip else 0
        self.dyn_global_dim = 48 if (self.use_global_masking_skip and self.use_dyn_skip) else 0
        self.global_skip_dim = self.mask_ctx_dim + self.dyn_global_dim

        # Static CoreAI/ONNX-safe linear upsampling matrix (500, 25)
        self.register_buffer(
            "upsample_eq_to_frame",
            build_linear_upsample_matrix(self.window_frames, self.vocal_eq_frames),
            persistent=False,
        )

        # Shared trunk (identical topology & names to VoxGlueMoENet for 100% warm-transfer)
        self.dyn_enc: nn.Module | None = (
            nn.Sequential(
                nn.Conv1d(12, 24, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Conv1d(24, 24, kernel_size=15, padding=7),
                nn.GELU(),
            )
            if self.use_dyn_skip
            else None
        )
        self.v_enc = TimeFreq2DFrontend(
            erb_dim=a.num_erb_bands,
            extra_dim=self.v_dim - a.num_erb_bands,
            conv_ch=m.conv2d_channels,
            d_model=d,
            dropout=m.dropout,
            in_channels=1,
        )
        b_erb_total = a.bgm_mid_erb_bands + a.bgm_side_erb_bands
        b_in_ch = 2 if (a.feature_set == "v4" and a.bgm_mid_erb_bands == a.bgm_side_erb_bands) else 1
        self.b_enc = TimeFreq2DFrontend(
            erb_dim=b_erb_total,
            extra_dim=self.b_dim - b_erb_total,
            conv_ch=m.conv2d_channels,
            d_model=d,
            dropout=m.dropout,
            in_channels=b_in_ch,
        )
        self.cross_entry = CrossStreamBlock(d, m.n_heads, m.dropout)
        dilations = [1, 2, 4, 8, 2, 4, 8, 2]
        self.blocks = nn.ModuleList(
            [
                ConformerTCNBlock(
                    d_model=d,
                    n_heads=m.n_heads,
                    dilation=dilations[i % len(dilations)],
                    ffn_mult=m.ffn_mult,
                    dropout=m.dropout,
                )
                for i in range(m.n_blocks)
            ]
        )
        self.cross_after_indices = {1, 3}
        self.mid_cross = nn.ModuleDict(
            {
                str(idx): CrossContextBlock(d, m.n_heads, m.dropout)
                for idx in sorted(self.cross_after_indices)
                if idx < m.n_blocks
            }
        )
        self.trunk_norm = nn.LayerNorm(d)

        # Phrase-rate (2.5 Hz) Time-Varying Soft Router for Dynamics/Timbre experts
        self.dyn_router_in = nn.Linear(d * 3 + self.mask_ctx_dim, d)
        self.dyn_router_conv = nn.Conv1d(d, d, kernel_size=3, padding=1)
        self.dyn_router_norm = nn.LayerNorm(d)
        self.dyn_router_drop = nn.Dropout(m.dropout)
        router_init_std = 0.10 / (float(d) ** 0.5)
        self.dyn_router_out = nn.Linear(d, self.num_experts)
        nn.init.normal_(self.dyn_router_out.weight, mean=0.0, std=router_init_std)
        nn.init.zeros_(self.dyn_router_out.bias)

        # Orthogonal Window-Level Acoustic Space Router (decoupled from vocal level placement)
        self.space_router = nn.Sequential(
            nn.Linear(d * 5 + self.mask_ctx_dim, d),
            nn.GELU(),
            nn.LayerNorm(d),
            nn.Dropout(m.dropout),
            nn.Linear(d, self.num_space_experts),
        )
        nn.init.normal_(self.space_router[-1].weight, mean=0.0, std=router_init_std)
        nn.init.zeros_(self.space_router[-1].bias)

        # K_dyn Dynamics/Timbre/Nonlinear/Carving experts
        self.dyn_experts = nn.ModuleList(
            [
                DynamicsTimbreExpertBranch(
                    d_model=d,
                    eq_pool=self.eq_pool,
                    num_vocal_eq_bands=len(self.cfg.bands.vocal_eq_centers_hz),
                    num_bgm_cut_bands=len(self.cfg.bands.bgm_mid_cut_centers_hz),
                    rider_max_db=m.rider_max_db,
                    phrase_rider_max_db=m.phrase_rider_max_db,
                    vocal_eq_max_db=m.vocal_eq_max_db,
                    bgm_mid_cut_max_db=m.bgm_mid_cut_max_db,
                    dropout=m.dropout,
                    expert_idx=i,
                    dyn_skip_dim=24 if self.use_dyn_skip else 0,
                    global_skip_dim=self.global_skip_dim,
                    voiced_gated_rider=self.use_voiced_gated_rider,
                    softplus_bgm_carver=self.use_softplus_bgm_carver,
                    bgm_cut_init_bias=m.bgm_cut_init_bias,
                    smooth_output_lpf=m.smooth_output_lpf,
                )
                for i in range(self.num_experts)
            ]
        )

        # K_space Orthogonal Room/Reverb experts
        self.space_experts = nn.ModuleList(
            [
                SpaceExpertBranch(
                    d_model=d,
                    dropout=m.dropout,
                    expert_idx=s,
                    global_skip_dim=self.global_skip_dim,
                )
                for s in range(self.num_space_experts)
            ]
        )

    def _extract_shared(
        self, features: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        v_raw = features[:, :, : self.v_dim]
        b_raw = features[:, :, self.v_dim : self.v_dim + self.b_dim]

        dyn_feat: torch.Tensor | None = None
        if self.use_dyn_skip and self.dyn_enc is not None:
            v_dyn = v_raw[:, :, 64:71]
            b_dyn = b_raw[:, :, 96:100]
            vb_diff = v_raw[:, :, 64:65] - b_raw[:, :, 96:97]
            dyn_raw = torch.cat([v_dyn, b_dyn, vb_diff], dim=-1)
            dyn_feat = self.dyn_enc(dyn_raw.transpose(1, 2)).transpose(1, 2)

        v_gate: torch.Tensor | None = None
        mask_ctx: torch.Tensor | None = None
        global_skip: torch.Tensor | None = None
        if self.use_global_masking_skip or self.use_voiced_gated_rider:
            v_rms = v_raw[:, :, 64:65]
            v_conf = v_raw[:, :, 67:68].clamp(0.0, 1.0)
            v_rel = v_raw[:, :, 70:71]
            vw = self.rider_gate_voicing_weight
            e_gate = torch.sigmoid((v_rms + 1.15) * 6.0)
            rel_gate = torch.sigmoid((v_rel + self.rider_gate_rel_offset) * 8.0)
            raw_gate = e_gate * rel_gate * ((1.0 - vw) + vw * v_conf)
            smooth_gate = F.avg_pool1d(
                raw_gate.transpose(1, 2), kernel_size=9, stride=1, padding=4
            ).transpose(1, 2)
            v_gate = (F.relu(smooth_gate - 0.03) * (1.0 / 0.97)).clamp(0.0, 1.0)

        if self.use_global_masking_skip and v_gate is not None:
            w_v = v_gate / v_gate.sum(dim=1, keepdim=True).clamp_min(1.0)
            v_rms_voiced = (v_raw[:, :, 64:65] * w_v).sum(dim=1)
            v_sub_m = (v_raw[:, :, 0:12].mean(dim=-1, keepdim=True) * w_v).sum(dim=1)
            v_body_m = (v_raw[:, :, 12:30].mean(dim=-1, keepdim=True) * w_v).sum(dim=1)
            v_pres_m = (v_raw[:, :, 30:48].mean(dim=-1, keepdim=True) * w_v).sum(dim=1)
            v_air_m = (v_raw[:, :, 48:64].mean(dim=-1, keepdim=True) * w_v).sum(dim=1)
            v_crest_m = (v_raw[:, :, 65:66] * w_v).sum(dim=1)
            v_sib_m = (v_raw[:, :, 68:69] * w_v).sum(dim=1)
            v_duty = v_gate.mean(dim=1)
            v_p90_m = v_raw[:, :, 69:70].mean(dim=1)
            if self.use_voiced_masking_ctx:
                b_rms_m = (b_raw[:, :, 96:97] * w_v).sum(dim=1)
                b_sub_m = (b_raw[:, :, 0:9].mean(dim=-1, keepdim=True) * w_v).sum(dim=1)
                b_body_m = (b_raw[:, :, 9:22].mean(dim=-1, keepdim=True) * w_v).sum(dim=1)
                b_pres_m = (b_raw[:, :, 22:36].mean(dim=-1, keepdim=True) * w_v).sum(dim=1)
                b_air_m = (b_raw[:, :, 36:48].mean(dim=-1, keepdim=True) * w_v).sum(dim=1)
                b_width_m = ((b_raw[:, :, 98:99] - b_raw[:, :, 96:97]) * w_v).sum(dim=1)
            else:
                b_rms_m = b_raw[:, :, 96:97].mean(dim=1)
                b_sub_m = b_raw[:, :, 0:9].mean(dim=(1, 2)).unsqueeze(-1)
                b_body_m = b_raw[:, :, 9:22].mean(dim=(1, 2)).unsqueeze(-1)
                b_pres_m = b_raw[:, :, 22:36].mean(dim=(1, 2)).unsqueeze(-1)
                b_air_m = b_raw[:, :, 36:48].mean(dim=(1, 2)).unsqueeze(-1)
                b_width_m = (b_raw[:, :, 98:99] - b_raw[:, :, 96:97]).mean(dim=1)
            mask_ctx = torch.cat(
                [
                    v_p90_m,
                    v_rms_voiced - b_rms_m,
                    v_sub_m - v_rms_voiced,
                    v_body_m - v_rms_voiced,
                    v_pres_m - v_rms_voiced,
                    v_air_m - v_rms_voiced,
                    v_crest_m,
                    v_sib_m,
                    v_duty,
                    b_sub_m - b_rms_m,
                    b_body_m - b_rms_m,
                    b_pres_m - b_rms_m,
                    b_air_m - b_rms_m,
                    b_pres_m - b_sub_m,
                    v_pres_m - b_pres_m,
                    b_width_m,
                ],
                dim=-1,
            )
            if self.dyn_global_dim > 0 and dyn_feat is not None:
                dyn_global = torch.cat([dyn_feat.mean(dim=1), dyn_feat.amax(dim=1)], dim=-1)
                global_skip = torch.cat([mask_ctx, dyn_global], dim=-1)
            else:
                global_skip = mask_ctx

        v_h = self.v_enc(v_raw)
        b_h = self.b_enc(b_raw)
        x = self.cross_entry(v_h, b_h)
        for idx, block in enumerate(self.blocks):
            x = block(x)
            key = str(idx)
            if key in self.mid_cross:
                x = self.mid_cross[key](x, b_h)
        x = self.trunk_norm(x)
        return v_h, b_h, x, dyn_feat, mask_ctx, global_skip, v_gate

    def forward_routed(
        self,
        features: torch.Tensor,
        tau: float | None = None,
        min_resp: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Runs shared trunk + time-varying Dyn MoE ⊥ Space MoE and returns bounded outputs + routing aux."""
        v_h, b_h, x, dyn_feat, mask_ctx, global_skip, v_gate = self._extract_shared(features)
        safe_tau = max(0.05, float(self.infer_moe_tau if tau is None else tau))
        u_mat = self.upsample_eq_to_frame.to(device=x.device, dtype=x.dtype)  # (500, 25)

        # 1. Phrase-rate Time-Varying Soft Routing (B, 25, K_dyn) -> (B, 500, K_dyn)
        v_eq = F.avg_pool1d(v_h.transpose(1, 2), kernel_size=self.eq_pool, stride=self.eq_pool).transpose(1, 2)
        b_eq = F.avg_pool1d(b_h.transpose(1, 2), kernel_size=self.eq_pool, stride=self.eq_pool).transpose(1, 2)
        x_eq = F.avg_pool1d(x.transpose(1, 2), kernel_size=self.eq_pool, stride=self.eq_pool).transpose(1, 2)
        t_eq = x_eq.shape[1]

        if mask_ctx is not None:
            mc_eq = mask_ctx.unsqueeze(1).expand(-1, t_eq, -1)
            r_in = torch.cat([v_eq, b_eq, x_eq, mc_eq], dim=-1)
        else:
            r_in = torch.cat([v_eq, b_eq, x_eq], dim=-1)

        h_r = F.gelu(self.dyn_router_in(r_in))
        h_r = F.gelu(self.dyn_router_conv(h_r.transpose(1, 2)).transpose(1, 2))
        dyn_logits_eq = self.dyn_router_out(self.dyn_router_drop(self.dyn_router_norm(h_r)))  # (B, 25, K_dyn)
        if not self.time_varying_router:
            dyn_logits_eq = dyn_logits_eq.mean(dim=1, keepdim=True).expand(-1, t_eq, -1)

        pi_dyn_raw = F.softmax(dyn_logits_eq / safe_tau, dim=-1)  # (B, 25, K_dyn)
        if min_resp > 0.0:
            eps_d = min(float(min_resp), 0.5 / float(self.num_experts))
            pi_dyn_eq = ((1.0 - eps_d * float(self.num_experts)) * pi_dyn_raw + eps_d).to(dtype=x.dtype)
        else:
            pi_dyn_eq = pi_dyn_raw.to(dtype=x.dtype)
        pi_dyn_500 = torch.matmul(u_mat, pi_dyn_eq)  # (B, 500, K_dyn)

        if v_gate is not None:
            v_gate_eq = F.avg_pool1d(
                v_gate.transpose(1, 2), kernel_size=self.eq_pool, stride=self.eq_pool
            ).transpose(1, 2)
            w_voiced = v_gate_eq / v_gate_eq.sum(dim=1, keepdim=True).clamp_min(1e-3)
            w_eq = 0.85 * w_voiced + (0.15 / float(t_eq))
            pi_dyn_bar = (pi_dyn_eq * w_eq).sum(dim=1)  # (B, K_dyn)
        else:
            pi_dyn_bar = pi_dyn_eq.mean(dim=1)

        # 2. Orthogonal Acoustic Space Routing (B, K_space)
        v_mean = v_h.mean(dim=1)
        v_std = torch.sqrt((v_h - v_mean.unsqueeze(1)).square().mean(dim=1) + 1e-5)
        b_mean = b_h.mean(dim=1)
        b_std = torch.sqrt((b_h - b_mean.unsqueeze(1)).square().mean(dim=1) + 1e-5)
        x_mean = x.mean(dim=1)
        x_max = x.amax(dim=1)
        if mask_ctx is not None:
            s_in = torch.cat([b_mean, b_std, x_mean, x_max, v_std, mask_ctx], dim=-1)
        else:
            s_in = torch.cat([b_mean, b_std, x_mean, x_max, v_std], dim=-1)
        space_logits = self.space_router(s_in)
        pi_space_raw = F.softmax(space_logits / safe_tau, dim=-1)  # (B, K_space)
        if min_resp > 0.0:
            eps_s = min(float(min_resp), 0.5 / float(self.num_space_experts))
            pi_space = ((1.0 - eps_s * float(self.num_space_experts)) * pi_space_raw + eps_s).to(dtype=x.dtype)
        else:
            pi_space = pi_space_raw.to(dtype=x.dtype)

        # 3. Evaluate K_dyn Dynamics/Timbre experts and blend with time-varying weights
        riders: list[torch.Tensor] = []
        eqs: list[torch.Tensor] = []
        cuts: list[torch.Tensor] = []
        g_dyns: list[torch.Tensor] = []
        for expert in self.dyn_experts:
            r_db, e_db, c_db, g_d = expert(x, u_mat, dyn_feat, global_skip, v_gate)
            riders.append(r_db)
            eqs.append(e_db)
            cuts.append(c_db)
            g_dyns.append(g_d)

        riders_all = torch.stack(riders, dim=1)  # (B, K_dyn, 500, 1)
        eqs_all = torch.stack(eqs, dim=1)        # (B, K_dyn, 25, 12)
        cuts_all = torch.stack(cuts, dim=1)      # (B, K_dyn, 500, 8)
        g_dyns_all = torch.stack(g_dyns, dim=1)  # (B, K_dyn, 9)

        w_500 = pi_dyn_500.transpose(1, 2).unsqueeze(-1)  # (B, K_dyn, 500, 1)
        w_25 = pi_dyn_eq.transpose(1, 2).unsqueeze(-1)    # (B, K_dyn, 25, 1)
        rider_db = (riders_all * w_500).sum(dim=1)        # (B, 500, 1)
        vocal_eq_db = (eqs_all * w_25).sum(dim=1)         # (B, 25, 12)
        bgm_mid_cut_db = (cuts_all * w_500).sum(dim=1)    # (B, 500, 8)
        g_dyn = (g_dyns_all * pi_dyn_bar.unsqueeze(-1)).sum(dim=1)  # (B, 9)

        # 4. Evaluate K_space Orthogonal Room/Reverb experts and blend
        g_spaces = torch.stack([se(x, global_skip) for se in self.space_experts], dim=1)  # (B, K_space, 4)
        g_space = (g_spaces * pi_space.unsqueeze(-1)).sum(dim=1)  # (B, 4)

        # 5. Assemble canonical 13-dim global_params:
        #    [0..5: v_gain, b_gain, comp_th, comp_rat, comp_atk, comp_rel]
        #    [6..9: er_send, rev_send, rt60_s, damp_ratio]
        #    [10..12: exciter_drive, transient_punch, deess_strength]
        global_params = torch.cat([g_dyn[:, :6], g_space, g_dyn[:, 6:]], dim=-1)
        routing_aux = {
            "pi_dyn_eq": pi_dyn_eq,
            "pi_dyn_bar": pi_dyn_bar,
            "pi_space": pi_space,
            "pi_dyn_raw": pi_dyn_raw,
            "pi_space_raw": pi_space_raw,
        }
        if self.training or min_resp > 0.0:
            routing_aux["log_pi_dyn"] = F.log_softmax(dyn_logits_eq.float() / safe_tau, dim=-1)
            routing_aux["log_pi_space"] = F.log_softmax(space_logits.float() / safe_tau, dim=-1)
        return rider_db, vocal_eq_db, bgm_mid_cut_db, global_params, routing_aux

    def forward(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Branchless ONNX opset-17 & Apple CoreAI FP16 safe inference returning standard 4 tensors."""
        rider_db, vocal_eq_db, bgm_mid_cut_db, global_params, _ = self.forward_routed(
            features, tau=self.infer_moe_tau
        )
        return rider_db, vocal_eq_db, bgm_mid_cut_db, global_params


def load_v4_into_v5(
    v5_model: VoxGlueFactoredMoENet,
    v4_state: dict[str, torch.Tensor],
) -> dict[str, int]:
    """Warm-transfers shared trunk + 4 Dynamics/EQ/Carver branches + 4 Space branches from v4.3."""
    dst = v5_model.state_dict()
    copied_trunk = 0
    copied_dyn = 0
    copied_space = 0

    with torch.no_grad():
        # 1. Exact shared trunk keys
        for k, v in v4_state.items():
            if k in dst and dst[k].shape == v.shape:
                dst[k].copy_(v.to(device=dst[k].device, dtype=dst[k].dtype))
                copied_trunk += 1

        # 2. Warm-transfer Dynamics/Timbre experts from v4 experts[0..K_dyn-1]
        for i in range(v5_model.num_experts):
            src_prefix = f"experts.{i % 4}."
            dst_prefix = f"dyn_experts.{i}."
            for k, v in v4_state.items():
                if not k.startswith(src_prefix):
                    continue
                sub = k[len(src_prefix) :]
                if sub.startswith("global_head."):
                    continue
                dk = dst_prefix + sub
                if dk in dst and dst[dk].shape == v.shape:
                    dst[dk].copy_(v.to(device=dst[dk].device, dtype=dst[dk].dtype))
                    copied_dyn += 1

            # Hidden layer of global_head -> global_dyn_head.0
            for suffix in ("weight", "bias"):
                sk0 = f"{src_prefix}global_head.0.{suffix}"
                dk0 = f"{dst_prefix}global_dyn_head.0.{suffix}"
                if sk0 in v4_state and dk0 in dst and dst[dk0].shape == v4_state[sk0].shape:
                    dst[dk0].copy_(v4_state[sk0].to(device=dst[dk0].device, dtype=dst[dk0].dtype))
                    copied_dyn += 1

            # Rows 0..6 of global_head.2 -> global_dyn_head.2[0:6]; keep rows 6..9 near neutral physical prior
            sk2_w = f"{src_prefix}global_head.2.weight"
            sk2_b = f"{src_prefix}global_head.2.bias"
            dk2_w = f"{dst_prefix}global_dyn_head.2.weight"
            dk2_b = f"{dst_prefix}global_dyn_head.2.bias"
            if sk2_w in v4_state and dk2_w in dst:
                dst[dk2_w][:6].copy_(v4_state[sk2_w][:6].to(device=dst[dk2_w].device, dtype=dst[dk2_w].dtype))
                # Gentle small weight init for new nonlinear heads so ep=0 starts at exact physical priors
                dst[dk2_w][6:].mul_(0.05)
                copied_dyn += 1
            if sk2_b in v4_state and dk2_b in dst:
                dst[dk2_b][:6].copy_(v4_state[sk2_b][:6].to(device=dst[dk2_b].device, dtype=dst[dk2_b].dtype))
                copied_dyn += 1

        # 3. Warm-transfer orthogonal Space experts from v4 experts[0..K_space-1]
        for s in range(v5_model.num_space_experts):
            src_prefix = f"experts.{s % 4}."
            dst_prefix = f"space_experts.{s}."
            for k, v in v4_state.items():
                if k.startswith(f"{src_prefix}tcn2."):
                    dk = f"{dst_prefix}tcn.{k[len(src_prefix) + 5:]}"
                    if dk in dst and dst[dk].shape == v.shape:
                        dst[dk].copy_(v.to(device=dst[dk].device, dtype=dst[dk].dtype))
                        copied_space += 1
                elif k.startswith(f"{src_prefix}out_norm."):
                    dk = f"{dst_prefix}out_norm.{k[len(src_prefix) + 9:]}"
                    if dk in dst and dst[dk].shape == v.shape:
                        dst[dk].copy_(v.to(device=dst[dk].device, dtype=dst[dk].dtype))
                        copied_space += 1

            for suffix in ("weight", "bias"):
                sk0 = f"{src_prefix}global_head.0.{suffix}"
                dk0 = f"{dst_prefix}space_head.0.{suffix}"
                if sk0 in v4_state and dk0 in dst and dst[dk0].shape == v4_state[sk0].shape:
                    dst[dk0].copy_(v4_state[sk0].to(device=dst[dk0].device, dtype=dst[dk0].dtype))
                    copied_space += 1

            sk2_w = f"{src_prefix}global_head.2.weight"
            sk2_b = f"{src_prefix}global_head.2.bias"
            dk2_w = f"{dst_prefix}space_head.2.weight"
            dk2_b = f"{dst_prefix}space_head.2.bias"
            if sk2_w in v4_state and dk2_w in dst:
                dst[dk2_w].copy_(v4_state[sk2_w][6:10].to(device=dst[dk2_w].device, dtype=dst[dk2_w].dtype))
                copied_space += 1
            if sk2_b in v4_state and dk2_b in dst:
                dst[dk2_b].copy_(v4_state[sk2_b][6:10].to(device=dst[dk2_b].device, dtype=dst[dk2_b].dtype))
                copied_space += 1

    v5_model.load_state_dict(dst, strict=True)
    return {
        "copied_trunk": copied_trunk,
        "copied_dyn": copied_dyn,
        "copied_space": copied_space,
    }
