# SPDX-License-Identifier: Apache-2.0
"""VoxGlueNet: Export-safe lightweight cross-stream mixing controller (~1.6M params)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from voxglue.config import VoxGlueConfig


class ExportSafeMultiHeadAttention(nn.Module):
    """Explicit Q/K/V MatMul+Softmax MHA safe for ONNX opset 17 and Apple CoreAI export."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        bsz, q_len, _ = query.shape
        k_len = key.shape[1]

        q = self.q_proj(query).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(bsz, k_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(bsz, k_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)
        return self.out_proj(out)


class StreamFrontend(nn.Module):
    """Projects one stream's `50 Hz` feature sequence to hidden width `d_model`."""

    def __init__(self, in_dim: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        return self.dropout(F.gelu(self.norm(h)))


class CrossStreamBlock(nn.Module):
    """Bidirectional cross-attention exchanging masking and dynamic context between vocal and BGM."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.v_norm1 = nn.LayerNorm(d_model)
        self.b_norm1 = nn.LayerNorm(d_model)
        self.v_cross = ExportSafeMultiHeadAttention(d_model, n_heads, dropout)
        self.b_cross = ExportSafeMultiHeadAttention(d_model, n_heads, dropout)

        self.fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, v: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        vn = self.v_norm1(v)
        bn = self.b_norm1(b)
        v_ctx = v + self.v_cross(vn, bn, bn)
        b_ctx = b + self.b_cross(bn, vn, vn)
        return self.fuse(torch.cat([v_ctx, b_ctx], dim=-1))


class HybridTCNAttentionBlock(nn.Module):
    """Lightweight Conformer-style block: dilated depthwise-separable TCN + self-attention + FFN."""

    def __init__(self, d_model: int, n_heads: int, dilation: int, dropout: float) -> None:
        super().__init__()
        # Depthwise-separable dilated temporal conv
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

        # Global temporal self-attention
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = ExportSafeMultiHeadAttention(d_model, n_heads, dropout)
        self.attn_drop = nn.Dropout(dropout)

        # Feed-forward network
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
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


class VoxGlueNet(nn.Module):
    """Predicts bounded physical mixing automation curves from `50 Hz` stem features.

    Input:
        features: `(B, 500, 200)` concatenated `[V_dry(68), B_inst(66), V_ref(66)]`.

    Outputs (tuple matching ONNX export names):
        rider_db:       `(B, 500, 1)`  in `[-rider_max_db, +rider_max_db]`
        vocal_eq_db:    `(B, 25, 12)`  in `[-vocal_eq_max_db, +vocal_eq_max_db]`
        bgm_mid_cut_db: `(B, 500, 8)`  in `[0, bgm_mid_cut_max_db]`
        global_params:  `(B, 10)`      normalized in `[0, 1]`
    """

    def __init__(self, cfg: VoxGlueConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or VoxGlueConfig()
        a = self.cfg.audio
        m = self.cfg.model
        d = m.d_model

        self.v_dim = a.vocal_feat_dim
        self.b_dim = a.bgm_feat_dim
        self.r_dim = a.ref_feat_dim
        self.eq_pool = a.vocal_eq_pool_factor
        self.num_vocal_eq_bands = len(self.cfg.bands.vocal_eq_centers_hz)
        self.num_bgm_cut_bands = len(self.cfg.bands.bgm_mid_cut_centers_hz)

        self.rider_max_db = float(m.rider_max_db)
        self.vocal_eq_max_db = float(m.vocal_eq_max_db)
        self.bgm_mid_cut_max_db = float(m.bgm_mid_cut_max_db)

        self.v_enc = StreamFrontend(self.v_dim, d, m.dropout)
        self.b_enc = StreamFrontend(self.b_dim, d, m.dropout)
        self.r_enc = StreamFrontend(self.r_dim - 1, d, m.dropout)  # excludes has_ref flag

        self.cross = CrossStreamBlock(d, m.n_heads, m.dropout)

        # Reference style FiLM conditioning (mean + std pooled over time, gated by has_ref)
        self.film_mlp = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Linear(d, d * 2),
        )
        # Initialize FiLM near identity so unconditioned mode starts neutrally.
        nn.init.zeros_(self.film_mlp[-1].weight)
        nn.init.zeros_(self.film_mlp[-1].bias)

        dilations = [2 ** (i % 4) for i in range(m.n_blocks)]
        self.blocks = nn.ModuleList(
            [
                HybridTCNAttentionBlock(d, m.n_heads, dilation=dil, dropout=m.dropout)
                for dil in dilations
            ]
        )
        self.out_norm = nn.LayerNorm(d)

        # Bounded physical automation heads
        self.rider_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        self.vocal_eq_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, self.num_vocal_eq_bands),
        )
        self.bgm_cut_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, self.num_bgm_cut_bands),
        )
        self.global_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Linear(d, m.num_global_params),
        )

        # Bias mid-cut head gently closed (-1.5 -> ~0.8 dB) and rider/EQ at 0 dB initially.
        nn.init.zeros_(self.rider_head[-1].bias)
        nn.init.zeros_(self.vocal_eq_head[-1].bias)
        nn.init.constant_(self.bgm_cut_head[-1].bias, -1.5)
        nn.init.zeros_(self.global_head[-1].bias)

    def forward(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        v_raw = features[:, :, : self.v_dim]
        b_raw = features[:, :, self.v_dim : self.v_dim + self.b_dim]
        r_raw = features[:, :, self.v_dim + self.b_dim : self.v_dim + self.b_dim + self.r_dim]

        r_content = r_raw[:, :, :-1]
        has_ref = r_raw[:, :, -1:].mean(dim=1, keepdim=True).clamp(0.0, 1.0)  # (B, 1, 1)

        v_h = self.v_enc(v_raw)
        b_h = self.b_enc(b_raw)
        r_h = self.r_enc(r_content)

        x = self.cross(v_h, b_h)

        # Reference style FiLM modulation, strictly masked to identity when has_ref == 0
        r_mean = r_h.mean(dim=1)
        r_var = (r_h - r_mean.unsqueeze(1)).square().mean(dim=1)
        r_std = torch.sqrt(r_var + 1e-6)
        film = self.film_mlp(torch.cat([r_mean, r_std], dim=-1))
        gamma, beta = torch.chunk(film, 2, dim=-1)
        scale = 1.0 + has_ref * (0.5 * torch.tanh(gamma.unsqueeze(1)))
        shift = has_ref * (0.5 * torch.tanh(beta.unsqueeze(1)))
        x = x * scale + shift

        for block in self.blocks:
            x = block(x)
        x = self.out_norm(x)

        rider_db = self.rider_max_db * torch.tanh(self.rider_head(x))

        # Pool 50 Hz hidden sequence down to slow 2.5 Hz EQ frames (0.4 s)
        x_eq = F.avg_pool1d(
            x.transpose(1, 2),
            kernel_size=self.eq_pool,
            stride=self.eq_pool,
        ).transpose(1, 2)
        vocal_eq_db = self.vocal_eq_max_db * torch.tanh(self.vocal_eq_head(x_eq))

        bgm_mid_cut_db = self.bgm_mid_cut_max_db * torch.sigmoid(self.bgm_cut_head(x))

        g_mean = x.mean(dim=1)
        g_max = x.amax(dim=1)
        global_params = torch.sigmoid(self.global_head(torch.cat([g_mean, g_max], dim=-1)))

        return rider_db, vocal_eq_db, bgm_mid_cut_db, global_params


def decode_global_params(
    global_params: torch.Tensor, vocal_gain_max_db: float = 12.0
) -> dict[str, torch.Tensor]:
    """Maps normalized `global_params (B, 10|13)` in `[0, 1]` to physical DSP parameter ranges."""
    g = global_params.clamp(0.0, 1.0)
    v_span = float(vocal_gain_max_db)
    out: dict[str, torch.Tensor] = {
        "vocal_gain_db": -v_span + 2.0 * v_span * g[:, 0],
        "bgm_gain_db": -12.0 + 24.0 * g[:, 1],
        "comp_thresh_db": -28.0 + 18.0 * g[:, 2],
        "comp_ratio": 1.5 + 3.5 * g[:, 3],
        "comp_attack_ms": 3.0 + 27.0 * g[:, 4],
        "comp_release_ms": 40.0 + 180.0 * g[:, 5],
        "er_send": 0.35 * g[:, 6],
        "reverb_send": 0.50 * g[:, 7],
        "reverb_rt60_s": 0.4 + 2.0 * g[:, 8],
        "reverb_damp_ratio": 0.2 + 0.7 * g[:, 9],
    }
    if g.shape[-1] >= 13:
        out["exciter_drive"] = 0.55 * g[:, 10]
        out["transient_punch"] = -0.45 + 1.10 * g[:, 11]
        out["deess_strength"] = 0.15 + 1.20 * g[:, 12]
    return out


def build_voxglue_model(cfg: VoxGlueConfig) -> nn.Module:
    """Factory instantiating `VoxGlueNet`, `VoxGlueMoENet`, or `VoxGlueFactoredMoENet`."""
    if cfg.model.arch == "v5_factored_moe":
        from voxglue.model_v5 import VoxGlueFactoredMoENet

        return VoxGlueFactoredMoENet(cfg)
    if cfg.model.arch in ("v3_moe", "v4_moe"):
        from voxglue.model_v3 import VoxGlueMoENet

        return VoxGlueMoENet(cfg)
    return VoxGlueNet(cfg)
