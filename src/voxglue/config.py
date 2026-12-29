# SPDX-License-Identifier: Apache-2.0
"""Configuration schema and serialization helpers for VoxGlue."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_VOCAL_EQ_CENTERS_HZ: tuple[float, ...] = (
    80.0,
    140.0,
    250.0,
    420.0,
    700.0,
    1150.0,
    1850.0,
    2900.0,
    4500.0,
    7000.0,
    10500.0,
    14000.0,
)

DEFAULT_BGM_MID_CUT_CENTERS_HZ: tuple[float, ...] = (
    280.0,
    460.0,
    750.0,
    1200.0,
    1950.0,
    3000.0,
    4400.0,
    6000.0,
)


@dataclass
class AudioConfig:
    sample_rate_hz: int = 48_000
    n_fft: int = 2048
    hop_length: int = 960
    window_frames: int = 500
    overlap_frames: int = 100
    num_erb_bands: int = 64
    bgm_mid_erb_bands: int = 48
    bgm_side_erb_bands: int = 16
    vocal_eq_pool_factor: int = 20
    use_ref_stream: bool = True
    feature_set: str = "v3"  # "v3" (134-dim) | "v4" (171-dim 2ch M/S + sibilance + anchors)
    pre_anchor_vocal_lufs: bool = False  # v4.1: blind K-weighted vocal pre-anchoring before extractor/console
    pre_anchor_target_db: float = -1.5
    active_v_p90: bool = False  # v4.3: relative active-frame vocal P90 anchor (>= v_max - 26 dB)

    @property
    def window_samples(self) -> int:
        return self.window_frames * self.hop_length

    @property
    def n_freqs(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def vocal_feat_dim(self) -> int:
        if self.feature_set == "v4":
            # 64 log-ERB + RMS + crest + subharmonic log-F0 + voicing + sibilance + v_p90 + v_rel
            return self.num_erb_bands + 7
        # 64 log-ERB + RMS + crest + log-F0 + voicing_conf
        return self.num_erb_bands + 4

    @property
    def bgm_feat_dim(self) -> int:
        if self.feature_set == "v4":
            # Mid ERB + Side ERB + b_mid_rms + b_crest + b_side_rms + b_rel_p75
            return self.bgm_mid_erb_bands + self.bgm_side_erb_bands + 4
        # 48 Mid ERB + 16 Side ERB + short-term loudness + crest
        return self.bgm_mid_erb_bands + self.bgm_side_erb_bands + 2

    @property
    def ref_feat_dim(self) -> int:
        # 64 log-ERB + reverb tail ratio + has_ref flag
        return self.num_erb_bands + 2

    @property
    def total_feat_dim(self) -> int:
        if self.use_ref_stream:
            return self.vocal_feat_dim + self.bgm_feat_dim + self.ref_feat_dim
        return self.vocal_feat_dim + self.bgm_feat_dim

    @property
    def vocal_eq_frames(self) -> int:
        return self.window_frames // self.vocal_eq_pool_factor


@dataclass
class BandsConfig:
    vocal_eq_centers_hz: list[float] = field(
        default_factory=lambda: list(DEFAULT_VOCAL_EQ_CENTERS_HZ)
    )
    bgm_mid_cut_centers_hz: list[float] = field(
        default_factory=lambda: list(DEFAULT_BGM_MID_CUT_CENTERS_HZ)
    )


@dataclass
class ModelConfig:
    arch: str = "v1"  # "v1" | "v3_moe" | "v4_moe" | "v5_factored_moe"
    d_model: int = 160
    n_heads: int = 4
    n_blocks: int = 4
    ffn_mult: int = 2
    num_experts: int = 1
    num_space_experts: int = 4  # v5: orthogonal spatial/reverb specialist count
    conv2d_channels: int = 32
    dropout: float = 0.1
    rider_max_db: float = 6.0
    phrase_rider_max_db: float = 0.0  # v5: slow 2.5 Hz non-zero-mean phrase offset inside rider_db
    vocal_eq_max_db: float = 8.0
    bgm_mid_cut_max_db: float = 4.5
    vocal_gain_max_db: float = 12.0  # 12.0 for v1..v4; 6.5 residual aesthetic trim for v4.1+
    num_global_params: int = 10  # 10 for Console v1..v4.3; 13 for Console v5 (+exciter, transient, deess)
    infer_moe_tau: float = 0.0  # 0.0 = legacy hard Top-1; >0 (e.g. 0.12/0.15) = soft convex routing
    time_varying_router: bool = False  # v5: 2.5 Hz phrase-rate time-varying soft routing for Dyn MoE
    console_version: int = 1  # 1 = legacy; 4 = v4 console; 5 = v5 nonlinear console (exciter + transient + neural deess)
    expert_dynamics_skip: bool = False  # v4.1: LayerNorm-free dynamics skip + STE zero-deadzone BGM carver
    global_masking_skip: bool = False  # v4.2 P0: LayerNorm-free arrangement/masking context into global_head & router
    voiced_gated_rider: bool = False  # v4.2 P2b: smooth voicing-gated voiced-zero-mean rider_db
    rider_gate_rel_offset: float = 0.68  # v4.2b: relative dB/25 threshold offset for rider activity gate
    rider_gate_voicing_weight: float = 0.80  # v4.2b: voicing confidence blend in rider gate
    softplus_bgm_carver: bool = False  # v4.2 P2a: smooth unit-beta softplus(3*x)/3 BGM Mid carver
    voiced_masking_ctx: bool = False  # v4.3: vocal-activity-weighted BGM context in mask_ctx
    smooth_output_lpf: bool = False  # v4.3: non-persistent 5-tap smoothing LPF on rider_db & bgm_mid_cut_db
    bgm_cut_init_bias: float = -0.80  # v4.3: initial softplus bgm_cut_head bias (-0.15 wakes gradients)
    console_v43: bool = False  # v4.3: 31-tap Blackman-sinc de-esser + relative gate + active comp makeup


@dataclass
class LossWeights:
    mix_stft: float = 1.0
    mid_side_stft: float = 0.6
    vocal_stft: float = 0.5
    loudness: float = 0.4
    smoothness: float = 0.05
    vocal_loudness: float = 0.0
    vocal_contour_aux: float = 0.0  # v4.1: voiced zero-mean dynamic vocal contour aux loss
    vocal_lufs_balance_aux: float = 0.0  # v4.2 P0: active-voiced 200ms vocal dB placement Smooth-L1 aux
    mix_lufs_balance_aux: float = 0.0  # v4.3: active 200ms mix dB placement Smooth-L1 aux
    erb_stft_aux: float = 0.0  # v4.3: 64-ERB perceptual log-power L1 aux
    modulation_env_aux: float = 0.0  # v4.3: 64-ERB syllable-rate temporal diff modulation L1 aux
    comp_squash_reg: float = 0.0  # v4.2 P0: gentle hinge preventing comp_thresh_db < -22.5 dB
    stereo_space_env: float = 0.0
    bgm_cut_aux: float = 0.0
    bgm_cut_huber: bool = False  # v4.2 P2a: asymmetric weighted Smooth-L1 for bgm_mid_cut_db
    bgm_cut_pos_weight: float = 3.0  # v4.2 P2a: active-masking frame weight
    reverb_tail_reg: float = 0.0  # v4.2 P4: gentle physical prior on excessive hall rt60/send
    perceptual_floor_db: float | None = None
    curvature_smoothness: bool = False


@dataclass
class TrainingConfig:
    vocal_profile: str = "general"  # "general" | "dfnet3"
    bgm_gain_aug_db: float = 0.0
    bgm_gain_min_db: float | None = None
    covariant_headroom_min_db: float = 0.0
    vocal_offset_span_db: float | None = None
    phrase_step_aug_db: float = 0.0  # v4.1: piecewise-smooth intra-window phrase step dynamics (±dB)
    bgm_mid_mask_aug_db: float = 0.0
    bgm_mid_mask_prob: float = 0.30
    bgm_mask_linear_only: bool = False  # v4.3: skip non-invertible tanh Mid compression in masking aug
    gate_pseudo_spatial: bool = False
    varispeed_semitones: float = 0.0
    batch_size: int = 12
    lr: float = 3.0e-4
    weight_decay: float = 1.0e-4
    epochs: int = 60
    stage2_true_stem_epochs: int = 0
    stage2_repeats_per_epoch: int = 1  # v4.2 P4: repeats of pure commercial true_stem windows per Stage-2 epoch
    stage2_replay_ratio: float = 0.0  # v4.3: Stage-1 replay mixture ratio inside Stage-2 polish
    stage2_lr_scale: float = 0.12  # v4.3: Stage-2 initial LR multiplier relative to training.lr
    stage2_lr: float | None = None  # v5 ablation: explicit Stage-2 entry LR (overrides stage2_lr_scale)
    stage2_reset_optimizer: bool = False  # v5 ablation: clear AdamW momentum/variance state on Stage-2 entry
    ema_decay: float = 0.0  # v4.3: FP32 EMA weight decay (e.g. 0.995; 0.0 disables)
    true_stem_ratio: float = 0.28  # v4.2 P4: Stage-1 commercial true_stem sampling ratio
    studio_fx_ratio: float = 0.22  # v4.2 P4: Stage-1 synthetic studio_fx sampling ratio
    moe_tau_start: float = 0.45
    moe_tau_end: float = 0.10
    moe_balance_weight: float = 0.03
    moe_min_resp: float = 0.03
    moe_tv_weight: float = 0.0  # v5: phrase-rate time-varying router smoothness regularizer
    moe_entropy_weight: float = 0.0  # v5: normalized per-frame routing entropy sharpness regularizer
    moe_ortho_weight: float = 0.0  # v5: cross-covariance orthogonality regularizer (Dyn ⊥ Space)
    new_params_lr_mult: float = 1.0  # v5: differential LR multiplier for newly added v5 router/head params
    ref_dropout_prob: float = 0.5
    min_ref_separation_sec: float = 20.0
    min_vocal_rms_dbfs: float = -42.0
    chunks_per_track_epoch: int = 12
    val_chunks_per_track: int = 4
    grad_clip_norm: float = 2.0
    loss_weights: LossWeights = field(default_factory=LossWeights)


@dataclass
class VoxGlueConfig:
    pack_id: str = "mix-voxglue-v1"
    version: str = "0.1.0"
    audio: AudioConfig = field(default_factory=AudioConfig)
    bands: BandsConfig = field(default_factory=BandsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> VoxGlueConfig:
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VoxGlueConfig:
        audio_raw = raw.get("audio", {}) or {}
        bands_raw = raw.get("bands", {}) or {}
        model_raw = raw.get("model", {}) or {}
        train_raw = dict(raw.get("training", {}) or {})
        loss_raw = train_raw.pop("loss_weights", {}) or {}
        return cls(
            pack_id=str(raw.get("pack_id", "mix-voxglue-v1")),
            version=str(raw.get("version", "0.1.0")),
            audio=AudioConfig(**audio_raw),
            bands=BandsConfig(**bands_raw),
            model=ModelConfig(**model_raw),
            training=TrainingConfig(loss_weights=LossWeights(**loss_raw), **train_raw),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")

    def to_runtime_json(self, path: str | Path) -> dict[str, Any]:
        """Writes `voxglue_config.json` consumed by host-app inference adapters."""
        payload: dict[str, Any] = {
            "schemaVersion": 1,
            "packId": self.pack_id,
            "version": self.version,
            "arch": self.model.arch,
            "featureSet": self.audio.feature_set,
            "consoleVersion": self.model.console_version,
            "inferMoeTau": self.model.infer_moe_tau,
            "preAnchorVocalLufs": self.audio.pre_anchor_vocal_lufs,
            "preAnchorTargetDb": self.audio.pre_anchor_target_db,
            "expertDynamicsSkip": self.model.expert_dynamics_skip,
            "globalMaskingSkip": self.model.global_masking_skip,
            "voicedGatedRider": self.model.voiced_gated_rider,
            "softplusBgmCarver": self.model.softplus_bgm_carver,
            "activeVP90": self.audio.active_v_p90,
            "voicedMaskingCtx": self.model.voiced_masking_ctx,
            "smoothOutputLpf": self.model.smooth_output_lpf,
            "consoleV43": self.model.console_v43,
            "useRefStream": self.audio.use_ref_stream,
            "numExperts": self.model.num_experts,
            "numSpaceExperts": self.model.num_space_experts,
            "numGlobalParams": self.model.num_global_params,
            "phraseRiderMaxDb": self.model.phrase_rider_max_db,
            "timeVaryingRouter": self.model.time_varying_router,
            "vocalProfile": self.training.vocal_profile,
            "sampleRateHz": self.audio.sample_rate_hz,
            "nFft": self.audio.n_fft,
            "hopLength": self.audio.hop_length,
            "frameRateHz": self.audio.sample_rate_hz / self.audio.hop_length,
            "windowFrames": self.audio.window_frames,
            "overlapFrames": self.audio.overlap_frames,
            "numErbBands": self.audio.num_erb_bands,
            "bgmMidErbBands": self.audio.bgm_mid_erb_bands,
            "bgmSideErbBands": self.audio.bgm_side_erb_bands,
            "inputFeatureDim": self.audio.total_feat_dim,
            "inputTensorName": "features",
            "inputShape": [1, self.audio.window_frames, self.audio.total_feat_dim],
            "vocalEqFrames": self.audio.vocal_eq_frames,
            "vocalEqPoolFactor": self.audio.vocal_eq_pool_factor,
            "vocalEqCentersHz": self.bands.vocal_eq_centers_hz,
            "bgmMidCutCentersHz": self.bands.bgm_mid_cut_centers_hz,
            "outputRanges": {
                "riderDb": [-self.model.rider_max_db, self.model.rider_max_db],
                "vocalEqDb": [-self.model.vocal_eq_max_db, self.model.vocal_eq_max_db],
                "bgmMidCutDb": [0.0, self.model.bgm_mid_cut_max_db],
                "globalParams": [
                    {"name": "vocal_gain_db", "range": [-self.model.vocal_gain_max_db, self.model.vocal_gain_max_db]},
                    {"name": "bgm_gain_db", "range": [-12.0, 12.0]},
                    {"name": "comp_thresh_db", "range": [-28.0, -10.0]},
                    {"name": "comp_ratio", "range": [1.5, 5.0]},
                    {"name": "comp_attack_ms", "range": [3.0, 30.0]},
                    {"name": "comp_release_ms", "range": [40.0, 220.0]},
                    {"name": "er_send", "range": [0.0, 0.35]},
                    {"name": "reverb_send", "range": [0.0, 0.50]},
                    {"name": "reverb_rt60_s", "range": [0.4, 2.4]},
                    {"name": "reverb_damp_ratio", "range": [0.2, 0.9]},
                ]
                + (
                    [
                        {"name": "exciter_drive", "range": [0.0, 0.55]},
                        {"name": "transient_punch", "range": [-0.45, 0.65]},
                        {"name": "deess_strength", "range": [0.15, 1.35]},
                    ]
                    if self.model.num_global_params >= 13
                    else []
                ),
            },
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload
