# SPDX-License-Identifier: Apache-2.0
"""VoxGlue-Base v3 (~8.5M params): 134-dim dual-stream 2D-TF Shared Trunk + M=4 Deep Temporal Soft-EM MoE."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from voxglue.config import VoxGlueConfig
from voxglue.model import CrossStreamBlock, ExportSafeMultiHeadAttention


class TimeFreq2DFrontend(nn.Module):
    """2D time-frequency convolutional encoder over `(T, C * F_erb)` + scalar dynamics features.

    Supports `in_channels=1` (vocal 64-ERB or legacy BGM) and `in_channels=2` (`v4` aligned
    `Mid` + `Side` 48-ERB dual-channel 2D spectrogram with zero cross-seam convolution).
    """

    def __init__(
        self,
        erb_dim: int,
        extra_dim: int,
        conv_ch: int,
        d_model: int,
        dropout: float,
        in_channels: int = 1,
    ) -> None:
        super().__init__()
        if erb_dim % in_channels != 0:
            raise ValueError(f"erb_dim ({erb_dim}) must be divisible by in_channels ({in_channels})")
        self.erb_dim = erb_dim
        self.extra_dim = extra_dim
        self.in_channels = int(in_channels)
        self.erb_per_ch = erb_dim // self.in_channels
        self.conv = nn.Sequential(
            nn.Conv2d(self.in_channels, conv_ch, kernel_size=(3, 5), stride=(1, 2), padding=(1, 2)),
            nn.GELU(),
            nn.Conv2d(conv_ch, conv_ch, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1)),
            nn.GELU(),
        )
        pooled_f = ((self.erb_per_ch + 1) // 2 + 1) // 2
        self.proj = nn.Linear(conv_ch * pooled_f + extra_dim, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, erb_dim + extra_dim)
        bsz, t_steps, _ = x.shape
        if self.in_channels == 1:
            spec = x[:, :, : self.erb_dim].unsqueeze(1)  # (B, 1, T, erb_dim)
        else:
            spec = (
                x[:, :, : self.erb_dim]
                .view(bsz, t_steps, self.in_channels, self.erb_per_ch)
                .permute(0, 2, 1, 3)
            )  # (B, 2, T, F_erb)
        extras = x[:, :, self.erb_dim :]  # (B, T, extra_dim)
        h = self.conv(spec)  # (B, C, T, F')
        h = h.permute(0, 2, 1, 3).reshape(bsz, t_steps, -1)
        out = self.proj(torch.cat([h, extras], dim=-1))
        return self.drop(F.gelu(self.norm(out)))


class ConformerTCNBlock(nn.Module):
    """Dilated depthwise-separable TCN + export-safe Multi-Head Self-Attention + FFN(`ffn_mult * d`)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dilation: int,
        ffn_mult: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.tcn_norm = nn.LayerNorm(d_model)
        self.tcn_dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=5,
            padding=2 * dilation,
            dilation=dilation,
            groups=d_model,
        )
        self.tcn_pw = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.tcn_drop = nn.Dropout(dropout)

        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = ExportSafeMultiHeadAttention(d_model, n_heads, dropout)
        self.attn_drop = nn.Dropout(dropout)

        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tcn_norm(x).transpose(1, 2)
        h = self.tcn_pw(F.gelu(self.tcn_dw(h))).transpose(1, 2)
        x = x + self.tcn_drop(h)

        an = self.attn_norm(x)
        x = x + self.attn_drop(self.attn(an, an, an))

        x = x + self.ffn(self.ffn_norm(x))
        return x


class CrossContextBlock(nn.Module):
    """Interleaved cross-attention letting fused sequence re-query accompaniment masking context."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.cross = ExportSafeMultiHeadAttention(d_model, n_heads, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        qn = self.q_norm(x)
        kvn = self.kv_norm(ctx)
        return x + self.drop(self.cross(qn, kvn, kvn))


class GatedDilatedTCNLayer(nn.Module):
    """Gated depthwise-separable dilated temporal conv giving each expert its own envelope dynamics."""

    def __init__(self, d_model: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=5,
            padding=2 * dilation,
            dilation=dilation,
            groups=d_model,
        )
        self.pw_val = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.pw_gate = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        h = self.dw(h)
        out = (F.gelu(self.pw_val(h)) * torch.sigmoid(self.pw_gate(h))).transpose(1, 2)
        return x + self.drop(out)


# Symmetry-breaking physical bias priors (global_params logits before sigmoid) for 4 experts:
# [v_gain, b_gain, comp_th, comp_rat, comp_atk, comp_rel, er_send, rev_send, rt60, damp]
_EXPERT_GLOBAL_PRIORS: tuple[tuple[float, ...], ...] = (
    # Expert 0: Intimate Dry Modern Pop (upfront vocal, dry short space)
    (0.15, 0.0, 0.1, 0.0, -0.2, -0.2, -0.8, -1.2, -0.8, 0.2),
    # Expert 1: Lush Hall Ballad / Ambient (deep ER + long airy reverb, gentle attack)
    (0.0, 0.0, 0.2, -0.3, 0.4, 0.3, 0.4, 0.7, 0.8, -0.2),
    # Expert 2: Tight Crisp R&B / Electronic (firm compression, clean damped space)
    (0.05, 0.0, -0.5, 0.6, -0.4, -0.4, -0.2, -0.2, -0.2, -0.5),
    # Expert 3: Warm Punchy Band / Rock (room glue ER, short tail, cohesive blend)
    (-0.10, 0.0, -0.2, 0.3, 0.1, 0.1, 0.3, -0.3, -0.3, 0.4),
)


class MixingExpertBranch(nn.Module):
    """Deep temporal mixing specialist (~0.53M params) owning dedicated dynamics + 4 physical heads."""

    def __init__(
        self,
        d_model: int,
        eq_pool: int,
        num_vocal_eq_bands: int,
        num_bgm_cut_bands: int,
        num_global_params: int,
        rider_max_db: float,
        vocal_eq_max_db: float,
        bgm_mid_cut_max_db: float,
        dropout: float,
        expert_idx: int,
        dyn_skip_dim: int = 0,
        ste_zero_cut: bool = False,
        global_skip_dim: int = 0,
        voiced_gated_rider: bool = False,
        softplus_bgm_carver: bool = False,
        bgm_cut_init_bias: float = -0.80,
        smooth_output_lpf: bool = False,
    ) -> None:
        super().__init__()
        self.eq_pool = eq_pool
        self.rider_max_db = float(rider_max_db)
        self.vocal_eq_max_db = float(vocal_eq_max_db)
        self.bgm_mid_cut_max_db = float(bgm_mid_cut_max_db)
        self.dyn_skip_dim = int(dyn_skip_dim)
        self.ste_zero_cut = bool(ste_zero_cut)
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
        self.global_head = nn.Sequential(
            nn.Linear(d_model * 2 + self.global_skip_dim, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, num_global_params),
        )

        nn.init.zeros_(self.rider_head[-1].bias)
        nn.init.zeros_(self.vocal_eq_head[-1].bias)
        if self.softplus_bgm_carver:
            nn.init.constant_(self.bgm_cut_head[-1].bias, float(bgm_cut_init_bias))
        else:
            nn.init.constant_(self.bgm_cut_head[-1].bias, -0.15 if self.ste_zero_cut else -1.5)
        prior = _EXPERT_GLOBAL_PRIORS[expert_idx % len(_EXPERT_GLOBAL_PRIORS)]
        with torch.no_grad():
            if len(prior) == num_global_params:
                self.global_head[-1].bias.copy_(torch.tensor(prior, dtype=torch.float32))
            else:
                nn.init.zeros_(self.global_head[-1].bias)

    def _apply_lpf5(self, x: torch.Tensor) -> torch.Tensor:
        """Non-persistent 5-tap zero-phase smoothing LPF using CoreAI-safe border concat."""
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
        dyn_feat: torch.Tensor | None = None,
        global_skip: torch.Tensor | None = None,
        v_gate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.tcn1(x)
        h = self.tcn2(h)
        h = h + self.ffn(self.ffn_norm(h))
        h = self.out_norm(h)

        dyn_in = torch.cat([h, dyn_feat], dim=-1) if (self.dyn_skip_dim > 0 and dyn_feat is not None) else h

        r_raw = self.rider_head(dyn_in)
        if self.voiced_gated_rider and v_gate is not None:
            g2 = v_gate * v_gate
            w2 = g2 / g2.sum(dim=1, keepdim=True).clamp_min(1e-3)
            r_centered = r_raw - (r_raw * w2).sum(dim=1, keepdim=True)
            r_u = torch.tanh(r_centered)
            r_voiced_zero = (r_u - (r_u * w2).sum(dim=1, keepdim=True)) * v_gate
            r_scale = r_voiced_zero.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
            rider_db = self.rider_max_db * (r_voiced_zero / r_scale)
            if self.smooth_output_lpf:
                r_lp = self._apply_lpf5(rider_db)
                r_sm = (r_lp - (r_lp * w2).sum(dim=1, keepdim=True)) * v_gate
                r_sm_scale = r_sm.abs().amax(dim=1, keepdim=True).clamp_min(self.rider_max_db)
                rider_db = r_sm * (self.rider_max_db / r_sm_scale)
        else:
            r_centered = r_raw - r_raw.mean(dim=1, keepdim=True)
            r_u = torch.tanh(r_centered)
            r_zero = r_u - r_u.mean(dim=1, keepdim=True)
            r_scale = r_zero.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
            rider_db = self.rider_max_db * (r_zero / r_scale)
            if self.smooth_output_lpf:
                r_lp = self._apply_lpf5(rider_db)
                r_sm = r_lp - r_lp.mean(dim=1, keepdim=True)
                r_sm_scale = r_sm.abs().amax(dim=1, keepdim=True).clamp_min(self.rider_max_db)
                rider_db = r_sm * (self.rider_max_db / r_sm_scale)
        h_eq = F.avg_pool1d(
            h.transpose(1, 2),
            kernel_size=self.eq_pool,
            stride=self.eq_pool,
        ).transpose(1, 2)
        vocal_eq_db = self.vocal_eq_max_db * torch.tanh(self.vocal_eq_head(h_eq))
        if self.softplus_bgm_carver:
            raw_cut = self.bgm_cut_head(dyn_in)
            sp_cut = F.softplus(raw_cut * 3.0) * (1.0 / 3.0)
            bgm_mid_cut_db = self.bgm_mid_cut_max_db * torch.tanh(sp_cut / self.bgm_mid_cut_max_db)
        elif self.ste_zero_cut:
            raw_cut = self.bgm_cut_head(dyn_in)
            pos_cut = torch.tanh(F.relu(raw_cut))
            if self.training:
                pos_cut = pos_cut + 0.08 * (raw_cut - raw_cut.detach())
            bgm_mid_cut_db = self.bgm_mid_cut_max_db * pos_cut
        else:
            bgm_mid_cut_db = self.bgm_mid_cut_max_db * torch.sigmoid(self.bgm_cut_head(dyn_in))
        if self.smooth_output_lpf:
            bgm_mid_cut_db = self._apply_lpf5(bgm_mid_cut_db).clamp(0.0, self.bgm_mid_cut_max_db)

        if self.global_skip_dim > 0 and global_skip is not None:
            g_in = torch.cat([h.mean(dim=1), h.amax(dim=1), global_skip], dim=-1)
        else:
            g_in = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=-1)
        global_params = torch.sigmoid(self.global_head(g_in))
        return rider_db, vocal_eq_db, bgm_mid_cut_db, global_params


class VoxGlueMoENet(nn.Module):
    """`VoxGlue-Base` v3 (~8.5M params): 134-dim dual-stream Shared Trunk + M=4 Deep Temporal MoE.

    - Training calls `forward_all_experts(features)` returning `(router_probs, rider_all, eq_all, cut_all, global_all)`.
    - Inference / ONNX export calls `forward(features)` using branchless `one_hot(argmax(pi))` Top-1
      selection returning the exact 4 standard output tensors `(rider_db, vocal_eq_db, bgm_mid_cut_db, global_params)`.
    """

    def __init__(self, cfg: VoxGlueConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or VoxGlueConfig()
        a = self.cfg.audio
        m = self.cfg.model
        d = m.d_model

        self.v_dim = a.vocal_feat_dim
        self.b_dim = a.bgm_feat_dim
        self.num_experts = max(2, int(m.num_experts))
        self.eq_pool = a.vocal_eq_pool_factor
        self.infer_moe_tau = float(m.infer_moe_tau)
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

        # 2D time-frequency encoders over (64 ERB + scalar dynamics) for each stream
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

        # Entry bidirectional cross-stream exchange
        self.cross_entry = CrossStreamBlock(d, m.n_heads, m.dropout)

        # Shared Conformer-TCN trunk with interleaved accompaniment re-attention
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
        # Re-attend to accompaniment after blocks 1 and 3
        self.cross_after_indices = {1, 3}
        self.mid_cross = nn.ModuleDict(
            {
                str(idx): CrossContextBlock(d, m.n_heads, m.dropout)
                for idx in sorted(self.cross_after_indices)
                if idx < m.n_blocks
            }
        )
        self.trunk_norm = nn.LayerNorm(d)

        # Acoustic-driven StyleRouter(V, B, trunk[, mask_ctx]) -> (B, M)
        self.router = nn.Sequential(
            nn.Linear(d * 6 + self.mask_ctx_dim, d),
            nn.GELU(),
            nn.LayerNorm(d),
            nn.Dropout(m.dropout),
            nn.Linear(d, self.num_experts),
        )
        nn.init.zeros_(self.router[-1].bias)

        # M deep temporal mixing specialists
        self.experts = nn.ModuleList(
            [
                MixingExpertBranch(
                    d_model=d,
                    eq_pool=self.eq_pool,
                    num_vocal_eq_bands=len(self.cfg.bands.vocal_eq_centers_hz),
                    num_bgm_cut_bands=len(self.cfg.bands.bgm_mid_cut_centers_hz),
                    num_global_params=m.num_global_params,
                    rider_max_db=m.rider_max_db,
                    vocal_eq_max_db=m.vocal_eq_max_db,
                    bgm_mid_cut_max_db=m.bgm_mid_cut_max_db,
                    dropout=m.dropout,
                    expert_idx=i,
                    dyn_skip_dim=24 if self.use_dyn_skip else 0,
                    ste_zero_cut=(self.use_dyn_skip and not self.use_softplus_bgm_carver),
                    global_skip_dim=self.global_skip_dim,
                    voiced_gated_rider=self.use_voiced_gated_rider,
                    softplus_bgm_carver=self.use_softplus_bgm_carver,
                    bgm_cut_init_bias=m.bgm_cut_init_bias,
                    smooth_output_lpf=m.smooth_output_lpf,
                )
                for i in range(self.num_experts)
            ]
        )

    def _forward_core(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        v_raw = features[:, :, : self.v_dim]
        b_raw = features[:, :, self.v_dim : self.v_dim + self.b_dim]

        dyn_feat: torch.Tensor | None = None
        if self.use_dyn_skip and self.dyn_enc is not None:
            # LayerNorm-free instantaneous & phrase-scale envelope cues (12 dims -> 24 dims)
            v_dyn = v_raw[:, :, 64:71]  # v_rms, v_crest, v_f0, v_conf, v_sib, v_p90, v_rel
            b_dyn = b_raw[:, :, 96:100]  # b_mid_rms, b_crest, b_side_rms, b_rel
            vb_diff = v_raw[:, :, 64:65] - b_raw[:, :, 96:97]
            dyn_raw = torch.cat([v_dyn, b_dyn, vb_diff], dim=-1)
            dyn_feat = self.dyn_enc(dyn_raw.transpose(1, 2)).transpose(1, 2)

        v_gate: torch.Tensor | None = None
        mask_ctx: torch.Tensor | None = None
        global_skip: torch.Tensor | None = None
        if self.use_global_masking_skip or self.use_voiced_gated_rider:
            v_rms = v_raw[:, :, 64:65]
            v_conf = v_raw[:, :, 67:68].clamp(0.0, 1.0)
            v_p90 = v_raw[:, :, 69:70]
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

        v_mean = v_h.mean(dim=1)
        v_std = torch.sqrt((v_h - v_mean.unsqueeze(1)).square().mean(dim=1) + 1e-6)
        b_mean = b_h.mean(dim=1)
        b_std = torch.sqrt((b_h - b_mean.unsqueeze(1)).square().mean(dim=1) + 1e-6)
        x_mean = x.mean(dim=1)
        x_max = x.amax(dim=1)
        if mask_ctx is not None:
            router_in = torch.cat([v_mean, v_std, b_mean, b_std, x_mean, x_max, mask_ctx], dim=-1)
        else:
            router_in = torch.cat([v_mean, v_std, b_mean, b_std, x_mean, x_max], dim=-1)
        router_logits = self.router(router_in)
        router_probs = F.softmax(router_logits, dim=-1)  # (B, M)

        riders: list[torch.Tensor] = []
        eqs: list[torch.Tensor] = []
        cuts: list[torch.Tensor] = []
        globs: list[torch.Tensor] = []
        for expert in self.experts:
            r_db, e_db, c_db, g_p = expert(x, dyn_feat, global_skip, v_gate)
            riders.append(r_db)
            eqs.append(e_db)
            cuts.append(c_db)
            globs.append(g_p)

        return (
            router_logits,
            router_probs,
            torch.stack(riders, dim=1),  # (B, M, T, 1)
            torch.stack(eqs, dim=1),     # (B, M, T_eq, 12)
            torch.stack(cuts, dim=1),    # (B, M, T, 8)
            torch.stack(globs, dim=1),   # (B, M, 10)
        )

    def forward_all_experts(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs shared trunk + router + all M experts, returning `(router_probs, rider_all, eq_all, cut_all, global_all)`."""
        _, router_probs, riders, eqs, cuts, globs = self._forward_core(features)
        return router_probs, riders, eqs, cuts, globs

    def forward(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Branchless ONNX opset-17 & CoreAI safe inference returning standard 4 bounded outputs."""
        router_logits, router_probs, riders, eqs, cuts, globs = self._forward_core(features)
        if self.infer_moe_tau > 0.0:
            # Smooth temperature-sharpened convex combination (Issue #4: zero cross-window jumps)
            mask = F.softmax(router_logits / self.infer_moe_tau, dim=-1).to(dtype=riders.dtype)
        else:
            top1_idx = torch.argmax(router_probs, dim=-1)  # (B,)
            mask = F.one_hot(top1_idx, num_classes=self.num_experts).to(dtype=riders.dtype)  # (B, M)

        rider_db = (riders * mask.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
        vocal_eq_db = (eqs * mask.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
        bgm_mid_cut_db = (cuts * mask.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
        global_params = (globs * mask.unsqueeze(-1)).sum(dim=1)
        return rider_db, vocal_eq_db, bgm_mid_cut_db, global_params
