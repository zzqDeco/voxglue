# SPDX-License-Identifier: Apache-2.0
"""Two-stage Soft-EM MoE training loop for VoxGlue-Base v3 (~8.5M params) on Path-1 + Path-2 shards."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset
from tqdm import tqdm

from voxglue.benchmark import apply_vocal_pre_anchor, evaluate_validation_anchors, save_preview_wav_bundle
from voxglue.config import VoxGlueConfig
from voxglue.corpus_v3 import VoxGlueV3ShardDataset
from voxglue.datasets import available_host_ram_gb
from voxglue.degradation import (
    DryVocalDegrader,
    apply_bgm_mid_masking_aug,
    apply_covariant_gain_aug,
    apply_covariant_headroom_aug,
    apply_covariant_varispeed_batch,
    unpack_audio_batch_on_device,
)
from voxglue.dsp import DiffVoxConsole
from voxglue.export import export_pack
from voxglue.features import VoxGlueFeatureExtractor
from voxglue.losses import VoxGlueLoss
from voxglue.model import build_voxglue_model


def _atomic_write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def _save_preview_wavs(
    save_dir: Path,
    tag: str,
    sr: int,
    vocal_dry: torch.Tensor,
    bgm_stereo: torch.Tensor,
    mix_pred: torch.Tensor,
    mix_target: torch.Tensor,
) -> None:
    save_preview_wav_bundle(
        save_dir / "previews",
        tag,
        sr,
        vocal_dry[0],
        bgm_stereo[0],
        mix_pred[0],
        mix_target[0],
        export_full_ab=False,
    )


def _stage_shards_locally(corpus_dir: Path, local_cache_dir: Path) -> tuple[list[Path], Path]:
    """Mirrors Drive shards onto fast Colab NVMe in parallel if not already present locally."""
    drive_shards = sorted((corpus_dir / "shards").glob("shard_*.pt"))
    if not drive_shards:
        raise RuntimeError(f"No shard_*.pt files found under {corpus_dir / 'shards'}")
    local_shards_dir = local_cache_dir / "shards"
    local_shards_dir.mkdir(parents=True, exist_ok=True)

    staged: list[Path] = []
    to_copy: list[tuple[Path, Path]] = []
    for ds in drive_shards:
        ls = local_shards_dir / ds.name
        if not ls.is_file() or ls.stat().st_size != ds.stat().st_size:
            to_copy.append((ds, ls))
        staged.append(ls)

    drive_val = corpus_dir / "val_gold_musdb18hq.pt"
    if not drive_val.is_file():
        raise RuntimeError(f"Missing lossless gold validation file: {drive_val}")
    local_val = local_cache_dir / "val_gold_musdb18hq.pt"
    if not local_val.is_file() or local_val.stat().st_size != drive_val.stat().st_size:
        to_copy.append((drive_val, local_val))

    if to_copy:
        n_workers = min(6, len(to_copy))
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(lambda pair: _atomic_copy(pair[0], pair[1]), to_copy))
    return staged, local_val


def _anneal_tau(epoch: int, total_epochs: int, tau_start: float, tau_end: float) -> float:
    if total_epochs <= 1:
        return tau_end
    progress = min(1.0, max(0.0, float(epoch - 1) / float(total_epochs - 1)))
    return tau_start * ((tau_end / max(tau_start, 1e-4)) ** progress)


def _iter_cuda_prefetched(
    loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
) -> Any:
    """Overlaps int16 PCIe H2D transfers with GPU compute via a dedicated CUDA copy stream."""
    if device.type != "cuda":
        yield from loader
        return

    copy_stream = torch.cuda.Stream(device=device)
    main_stream = torch.cuda.current_stream(device=device)

    def _stage_to_gpu(cpu_batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        sup_cpu = cpu_batch.get("vocal_sup_weight", cpu_batch["is_true_stem"])
        has_any_true = bool((sup_cpu > 0.0).any().item())
        dv_cpu = cpu_batch.get("derive_voc_mono")
        dm_cpu = cpu_batch.get("derive_mix")
        has_derive_voc = bool(dv_cpu.any().item()) if dv_cpu is not None else False
        has_derive_mix = bool(dm_cpu.any().item()) if dm_cpu is not None else False
        staged: dict[str, Any] = {
            "_has_any_true": has_any_true,
            "_has_derive_voc": has_derive_voc,
            "_has_derive_mix": has_derive_mix,
        }
        with torch.cuda.stream(copy_stream):
            for k, v in cpu_batch.items():
                if isinstance(v, torch.Tensor):
                    staged[k] = v.to(device, non_blocking=True)
                else:
                    staged[k] = v
        return staged

    it = iter(loader)
    try:
        next_batch = _stage_to_gpu(next(it))
    except StopIteration:
        return

    while True:
        main_stream.wait_stream(copy_stream)
        cur_batch = next_batch
        for v in cur_batch.values():
            if isinstance(v, torch.Tensor) and v.is_cuda:
                v.record_stream(main_stream)
        try:
            next_batch = _stage_to_gpu(next(it))
        except StopIteration:
            yield cur_batch
            break
        yield cur_batch


def compute_max_cached_shards(
    shard_sizes_bytes: Sequence[int],
    avail_ram_gb: float,
    vocal_profile: str,
) -> tuple[int, float, float]:
    """Sizes the in-RAM shard LRU cache using measured post-compaction stem footprints."""
    n_shards = len(shard_sizes_bytes)
    if n_shards <= 0:
        return 1, 0.0, 0.0
    total_shard_gb = sum(int(s) for s in shard_sizes_bytes) / (1024.0**3)
    # _compact_window_inplace drops unused profile stems + stereo-pseudo mix_i16 (~0.61x general, ~0.72x dfnet3)
    compact_factor = 0.65 if vocal_profile != "dfnet3" else 0.76
    eff_shard_gb = total_shard_gb * compact_factor
    avg_shard_gb = max(0.25, eff_shard_gb / max(1, n_shards))
    headroom_gb = 22.0 if avail_ram_gb >= 120.0 else (26.0 if avail_ram_gb >= 80.0 else 18.0)
    usable_ram_gb = max(6.0, float(avail_ram_gb) - headroom_gb)
    if eff_shard_gb * 1.04 <= usable_ram_gb:
        max_cached = n_shards
    else:
        max_cached = max(4, min(n_shards, int(usable_ram_gb / (avg_shard_gb * 1.12))))
    return max_cached, total_shard_gb, eff_shard_gb


def run_v3_training(args: argparse.Namespace) -> None:
    cfg = VoxGlueConfig.from_yaml(args.config)
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.stage2_epochs is not None:
        cfg.training.stage2_true_stem_epochs = args.stage2_epochs
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.lr is not None:
        cfg.training.lr = float(args.lr)
    if getattr(args, "new_params_lr_mult", None) is not None:
        cfg.training.new_params_lr_mult = float(args.new_params_lr_mult)
    if args.moe_tau_start is not None:
        cfg.training.moe_tau_start = float(args.moe_tau_start)
    if args.moe_tau_end is not None:
        cfg.training.moe_tau_end = float(args.moe_tau_end)
    if args.stage2_repeats is not None:
        cfg.training.stage2_repeats_per_epoch = int(args.stage2_repeats)
    if args.stage2_replay_ratio is not None:
        cfg.training.stage2_replay_ratio = float(args.stage2_replay_ratio)
    if getattr(args, "stage2_lr", None) is not None:
        cfg.training.stage2_lr = float(args.stage2_lr)
    if getattr(args, "stage2_reset_optimizer", False):
        cfg.training.stage2_reset_optimizer = True
    if args.ema_decay is not None:
        cfg.training.ema_decay = float(args.ema_decay)

    if args.device == "cuda" and not torch.cuda.is_available():
        if args.allow_cpu:
            device = torch.device("cpu")
        else:
            raise SystemExit("CUDA GPU is required for v3 training (pass --allow-cpu only for smoke tests).")
    else:
        device = torch.device(args.device)

    val_batch_size = int(cfg.training.batch_size)
    use_moe_checkpoint = True
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
        use_moe_checkpoint = vram_gb < 45.0
        if args.auto_batch:
            if vram_gb >= 70.0:
                cfg.training.batch_size = 36
            elif vram_gb >= 35.0:
                cfg.training.batch_size = 16
            elif vram_gb >= 20.0:
                cfg.training.batch_size = 10
            else:
                cfg.training.batch_size = 8  # Safe < 8.5 GiB peak on 14.6 GiB T4 with checkpointed M=4 MoE
            print(
                f"[voxglue.train_v3] GPU={torch.cuda.get_device_name(0)} VRAM={vram_gb:.1f} GiB -> "
                f"batch_size={cfg.training.batch_size}, checkpointed_moe={'on' if use_moe_checkpoint else 'off'}",
                flush=True,
            )

    use_amp = bool(args.amp and device.type == "cuda")
    gpu_varispeed = device.type == "cuda"
    corpus_dir = Path(args.corpus_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.local_work_dir) if args.local_work_dir else save_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg.to_yaml(save_dir / "config_used.yaml")

    shard_cache_dir = Path(args.local_corpus_dir) if args.local_corpus_dir else (work_dir / "corpus_nvme")
    t_stage0 = time.perf_counter()
    train_shards, val_shard = _stage_shards_locally(corpus_dir, shard_cache_dir)

    avail_ram = available_host_ram_gb()
    max_cached, total_shard_gb, eff_shard_gb = compute_max_cached_shards(
        [p.stat().st_size for p in train_shards],
        avail_ram,
        cfg.training.vocal_profile,
    )
    print(
        f"[voxglue.train_v3] staged {len(train_shards)} shards (disk={total_shard_gb:.1f} GiB, "
        f"compact_ram~={eff_shard_gb:.1f} GiB) + gold val ({time.perf_counter() - t_stage0:.1f}s) | "
        f"MemAvailable={avail_ram:.1f} GiB -> max_cached_shards={max_cached}, gpu_varispeed={gpu_varispeed}",
        flush=True,
    )

    t_ds0 = time.perf_counter()
    stage1_ds = VoxGlueV3ShardDataset(
        train_shards,
        vocal_profile=cfg.training.vocal_profile,
        target_samples=cfg.audio.window_samples,
        varispeed_semitones=cfg.training.varispeed_semitones,
        true_stem_only=False,
        deterministic=False,
        max_cached_shards=max_cached,
        defer_varispeed_to_device=gpu_varispeed,
        defer_stem_derivation=gpu_varispeed,
    )
    stage2_ds = VoxGlueV3ShardDataset(
        train_shards,
        vocal_profile=cfg.training.vocal_profile,
        target_samples=cfg.audio.window_samples,
        varispeed_semitones=cfg.training.varispeed_semitones,
        true_stem_only=True,
        deterministic=False,
        max_cached_shards=max_cached,
        defer_varispeed_to_device=gpu_varispeed,
        defer_stem_derivation=gpu_varispeed,
        parent_dataset=stage1_ds,
    )
    val_ds = VoxGlueV3ShardDataset(
        [val_shard],
        vocal_profile=cfg.training.vocal_profile,
        target_samples=cfg.audio.window_samples,
        varispeed_semitones=0.0,
        true_stem_only=True,
        deterministic=True,
        max_cached_shards=1,
        defer_varispeed_to_device=gpu_varispeed,
        defer_stem_derivation=gpu_varispeed,
    )
    print(
        f"[voxglue.train_v3] datasets ready in {time.perf_counter() - t_ds0:.1f}s (shared RAM cache)",
        flush=True,
    )

    extractor = VoxGlueFeatureExtractor(cfg.audio).to(device)
    train_degrader = DryVocalDegrader(
        sample_rate_hz=cfg.audio.sample_rate_hz,
        profile=cfg.training.vocal_profile,
        offset_span_db=cfg.training.vocal_offset_span_db,
        phrase_step_db=cfg.training.phrase_step_aug_db,
    ).to(device)
    stage2_degrader = DryVocalDegrader(
        sample_rate_hz=cfg.audio.sample_rate_hz,
        profile=cfg.training.vocal_profile,
        offset_span_db=cfg.training.vocal_offset_span_db,
        phrase_step_db=0.35 * cfg.training.phrase_step_aug_db,
    ).to(device)
    val_degrader = DryVocalDegrader(
        sample_rate_hz=cfg.audio.sample_rate_hz,
        profile=cfg.training.vocal_profile,
    ).to(device)
    model = build_voxglue_model(cfg).to(device)
    if getattr(args, "compile", False) and device.type == "cuda":
        try:
            model = torch.compile(model)
            print("[voxglue.train_v3] torch.compile enabled on model", flush=True)
        except Exception as exc:
            print(f"[voxglue.train_v3] WARNING: torch.compile fallback to eager: {exc}", flush=True)
    console = DiffVoxConsole(cfg).to(device)
    criterion = VoxGlueLoss(cfg.training.loss_weights, sample_rate_hz=cfg.audio.sample_rate_hz).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[voxglue.train_v3] pack={cfg.pack_id} arch={cfg.model.arch} params={n_params:,} "
        f"stage1_windows={len(stage1_ds)} tiers={stage1_ds.tier_counts()} "
        f"stage2_true_windows={len(stage2_ds)} val_windows={len(val_ds)}",
        flush=True,
    )

    total_stage1 = cfg.training.epochs
    total_stage2 = cfg.training.stage2_true_stem_epochs if len(stage2_ds) >= cfg.training.batch_size else 0
    total_epochs = total_stage1 + total_stage2

    new_lr_mult = float(cfg.training.new_params_lr_mult)
    if new_lr_mult > 1.0 and cfg.model.arch == "v5_factored_moe":
        new_markers = (
            "dyn_router_",
            "space_router.",
            ".phrase_rider_head.",
            ".global_dyn_head.2.",
            ".space_head.2.",
        )
        base_params: list[torch.nn.Parameter] = []
        new_params: list[torch.nn.Parameter] = []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(mk in pname for mk in new_markers):
                new_params.append(p)
            else:
                base_params.append(p)
        param_groups = [
            {"params": base_params, "lr": cfg.training.lr, "lr_mult": 1.0},
            {"params": new_params, "lr": cfg.training.lr * new_lr_mult, "lr_mult": new_lr_mult},
        ]
        optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.training.weight_decay)
        print(
            f"[voxglue.train_v3] differential LR enabled: base={cfg.training.lr:.2e} ({len(base_params)} tensors), "
            f"new_v5={cfg.training.lr * new_lr_mult:.2e} ({len(new_params)} tensors)",
            flush=True,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    if total_stage1 > 3:
        warmup_ep = 2
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=0.20, end_factor=1.0, total_iters=warmup_ep
                ),
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, total_stage1 - warmup_ep),
                    eta_min=cfg.training.lr * 0.12,
                ),
            ],
            milestones=[warmup_ep],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, total_stage1), eta_min=cfg.training.lr * 0.15
        )

    start_epoch = 1
    best_val_loss = math.inf
    best_s1_val_loss = math.inf
    ep0_init_val_loss: float | None = None
    history: list[dict[str, Any]] = []
    val_anchors: dict[str, dict[str, float]] | None = None
    ema_decay = float(cfg.training.ema_decay)
    ema_state: dict[str, torch.Tensor] | None = None
    ema_steps = 0

    def _init_ema_from_model() -> dict[str, torch.Tensor]:
        raw_m = getattr(model, "_orig_mod", model)
        return {
            k: v.detach().float().clone() if v.is_floating_point() else v.detach().clone()
            for k, v in raw_m.state_dict().items()
        }

    local_latest = work_dir / "latest.pt"
    local_best = work_dir / "best.pt"
    local_best_s1 = work_dir / "best_stage1.pt"
    drive_latest = save_dir / "latest.pt"
    if args.resume:
        for cand in (local_latest, drive_latest):
            if cand.is_file():
                ckpt = torch.load(cand, map_location=device, weights_only=False)
                getattr(model, "_orig_mod", model).load_state_dict(ckpt["model_state_dict"])
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                start_epoch = int(ckpt.get("epoch", 0)) + 1
                best_val_loss = float(ckpt.get("best_val_loss", math.inf))
                best_s1_val_loss = float(ckpt.get("best_s1_val_loss", math.inf))
                ep0_init_val_loss = ckpt.get("ep0_init_val_loss")
                history = list(ckpt.get("history", []))
                if isinstance(ckpt.get("val_anchors"), dict):
                    val_anchors = ckpt["val_anchors"]
                if ema_decay > 0.0 and isinstance(ckpt.get("ema_state_dict"), dict):
                    ema_state = {
                        k: v.to(device=device, dtype=torch.float32 if v.is_floating_point() else v.dtype).clone()
                        for k, v in ckpt["ema_state_dict"].items()
                    }
                    ema_steps = int(ckpt.get("ema_steps", max(0, start_epoch - 1) * 400))
                for _ in range(min(total_stage1, max(0, start_epoch - 1))):
                    scheduler.step()
                print(f"[voxglue.train_v3] resumed from {cand} at epoch {start_epoch - 1}", flush=True)
                break
        if not local_best.is_file() and (save_dir / "best.pt").is_file():
            _atomic_copy(save_dir / "best.pt", local_best)
        if not local_best_s1.is_file() and (save_dir / "best_stage1.pt").is_file():
            _atomic_copy(save_dir / "best_stage1.pt", local_best_s1)

    warm_initialized = False
    if start_epoch == 1 and args.init_weights:
        iw_path = Path(args.init_weights)
        if not iw_path.is_file():
            raise SystemExit(f"--init-weights file not found: {iw_path}")
        iw_ckpt = torch.load(iw_path, map_location=device, weights_only=False)
        iw_state = iw_ckpt["model_state_dict"]
        raw_target = getattr(model, "_orig_mod", model)
        if cfg.model.arch == "v5_factored_moe" and "experts.0.tcn1.dw.weight" in iw_state:
            from voxglue.model_v5 import load_v4_into_v5

            copied = load_v4_into_v5(raw_target, iw_state)
            ema_steps = 0
            print(
                f"[voxglue.train_v3] warm-transferred v4 -> v5 from {iw_path} ({copied}, "
                f"base_lr={cfg.training.lr:.2e}, new_lr_mult={cfg.training.new_params_lr_mult:.1f}x)",
                flush=True,
            )
        else:
            raw_target.load_state_dict(iw_state, strict=True)
            ema_steps = 10_000
            print(
                f"[voxglue.train_v3] initialized weights from {iw_path} (fresh optimizer & cosine LR={cfg.training.lr:.2e})",
                flush=True,
            )
        warm_initialized = True

    if ema_decay > 0.0 and ema_state is None:
        ema_state = _init_ema_from_model()
        print(f"[voxglue.train_v3] FP32 EMA enabled (decay={ema_decay:.4f})", flush=True)

    val_loader = DataLoader(val_ds, batch_size=val_batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    if val_anchors is None:
        t_anc0 = time.perf_counter()
        val_anchors = evaluate_validation_anchors(
            val_loader,
            val_degrader,
            criterion,
            cfg,
            device=device,
            gpu_varispeed=gpu_varispeed,
            seed=20261224,
        )
        _atomic_write_text(json.dumps(val_anchors, indent=2) + "\n", save_dir / "val_anchors.json")
        raw_a = val_anchors["raw_dry_sum"]
        bl_a = val_anchors["blind_lufs_sum"]
        or_a = val_anchors["oracle_gain_sum"]
        print(
            f"[voxglue.train_v3] val_anchors computed in {time.perf_counter() - t_anc0:.2f}s (seed=20261224, val_bs={val_batch_size}):\n"
            f"  Anchor-Raw        (raw_dry_sum)    : loss={raw_a['loss']:.4f} (mix={raw_a['mix_stft']:.4f}, loud={raw_a['loudness']:.4f})\n"
            f"  Anchor-Blind-LUFS (blind_lufs_sum) : loss={bl_a['loss']:.4f} (mix={bl_a['mix_stft']:.4f}, loud={bl_a['loudness']:.4f})\n"
            f"  Anchor-Oracle-Gain(oracle_gain_sum): loss={or_a['loss']:.4f} (mix={or_a['mix_stft']:.4f}, loud={or_a['loudness']:.4f})",
            flush=True,
        )

    raw_m = getattr(model, "_orig_mod", model)
    rng_devices = [device] if device.type == "cuda" else []

    def _run_val_pass(
        tag_epoch: int,
    ) -> tuple[dict[str, Any], tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None]:
        model.eval()
        val_totals: dict[str, float] = {}
        val_pi_acc = [0.0] * cfg.model.num_experts
        val_space_pi_acc = [0.0] * cfg.model.num_space_experts
        val_dyn_tv_acc = 0.0
        has_factored = hasattr(raw_m, "forward_routed")
        val_items = 0
        prev_pay: tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        with torch.random.fork_rng(devices=rng_devices), torch.no_grad():
            torch.manual_seed(20261224)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(20261224)
            for batch in val_loader:
                v_mono, v_tgt, bgm_st, mix_tgt = unpack_audio_batch_on_device(
                    batch,
                    device,
                    max_semitones=0.0,
                    target_samples=cfg.audio.window_samples,
                    deterministic=True,
                    gpu_varispeed=gpu_varispeed,
                )

                vocal_dry = val_degrader(v_mono)
                if cfg.audio.pre_anchor_vocal_lufs:
                    vocal_in, _ = apply_vocal_pre_anchor(
                        vocal_dry,
                        bgm_st,
                        sample_rate_hz=cfg.audio.sample_rate_hz,
                        target_db=cfg.audio.pre_anchor_target_db,
                    )
                else:
                    vocal_in = vocal_dry
                features = extractor.extract(vocal_in, bgm_st)
                if has_factored:
                    r_db, e_db, c_db, g_p, r_aux = raw_m.forward_routed(
                        features, tau=cfg.model.infer_moe_tau
                    )
                    pi = r_aux["pi_dyn_bar"]
                    space_pi = r_aux["pi_space"]
                    pi_eq = r_aux["pi_dyn_eq"]
                    dyn_tv_b = (
                        float((pi_eq[:, 1:, :] - pi_eq[:, :-1, :]).abs().sum(dim=-1).mean().item())
                        if pi_eq.shape[1] > 1
                        else 0.0
                    )
                else:
                    router_logits, pi, r_all, e_all, c_all, g_all = raw_m._forward_core(features)
                    space_pi = None
                    dyn_tv_b = 0.0
                    if cfg.model.infer_moe_tau > 0.0:
                        w_inf = torch.softmax(
                            router_logits / float(cfg.model.infer_moe_tau), dim=-1
                        ).to(dtype=r_all.dtype)
                        r_db = (r_all * w_inf.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
                        e_db = (e_all * w_inf.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
                        c_db = (c_all * w_inf.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
                        g_p = (g_all * w_inf.unsqueeze(-1)).sum(dim=1)
                    else:
                        top1 = torch.argmax(pi, dim=-1)
                        b_idx = torch.arange(pi.shape[0], device=pi.device)
                        r_db = r_all[b_idx, top1]
                        e_db = e_all[b_idx, top1]
                        c_db = c_all[b_idx, top1]
                        g_p = g_all[b_idx, top1]
                mix_pred, voc_wet, _ = console(
                    vocal_in.float(), bgm_st.float(), r_db.float(), e_db.float(), c_db.float(), g_p.float()
                )
                _, v_metrics = criterion(
                    mix_pred, mix_tgt.float(), voc_wet, v_tgt.float(), r_db.float(), c_db.float(), e_db.float()
                )
                bsz = int(vocal_dry.shape[0])
                val_items += bsz
                for k, v in v_metrics.items():
                    val_totals[k] = val_totals.get(k, 0.0) + float(v) * bsz
                mean_pi = pi.mean(dim=0)
                for mi in range(cfg.model.num_experts):
                    val_pi_acc[mi] += float(mean_pi[mi].item()) * bsz
                if space_pi is not None:
                    mean_sp = space_pi.mean(dim=0)
                    for si in range(cfg.model.num_space_experts):
                        val_space_pi_acc[si] += float(mean_sp[si].item()) * bsz
                    val_dyn_tv_acc += dyn_tv_b * bsz

                if prev_pay is None and (tag_epoch in (0, 1, total_epochs) or (tag_epoch > 0 and tag_epoch % 5 == 0)):
                    prev_pay = (
                        f"epoch_{tag_epoch:03d}",
                        vocal_dry[:1].detach().cpu(),
                        bgm_st[:1].detach().cpu(),
                        mix_pred[:1].detach().cpu(),
                        mix_tgt[:1].detach().cpu(),
                    )
        out_avg: dict[str, Any] = {k: v / max(1, val_items) for k, v in val_totals.items()}
        out_avg["expert_pi"] = [round(x / max(1, val_items), 3) for x in val_pi_acc]
        if has_factored:
            out_avg["space_pi"] = [round(x / max(1, val_items), 3) for x in val_space_pi_acc]
            out_avg["dyn_tv"] = round(val_dyn_tv_acc / max(1, val_items), 4)
        return out_avg, prev_pay

    if warm_initialized and start_epoch == 1:
        ep0_avg, _ = _run_val_pass(0)
        ep0_loss = float(ep0_avg.get("loss", math.inf))
        ep0_init_val_loss = ep0_loss
        history.append({"epoch": 0, "in_stage2": False, "stage": "init_anchor", "val": ep0_avg})
        oracle_loss0 = float(val_anchors["oracle_gain_sum"]["loss"])
        print(
            f"[ep 00/{total_epochs:02d} INIT] val={ep0_loss:.4f} "
            f"(loud={ep0_avg.get('loudness', 0):.4f}, mix={ep0_avg.get('mix_stft', 0):.4f}) | "
            f"Δoracle={ep0_loss - oracle_loss0:+.4f} (telemetry only; best.pt tracks ep >= 1)",
            flush=True,
        )
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16)) if device.type == "cuda" else None
    exported_best_once = False
    stage2_lr_reset = False

    req_draws = int(args.max_draws_per_epoch)
    if req_draws == 2400 and len(stage1_ds) >= 14_000:
        req_draws = 4320
    draws_per_epoch = min(len(stage1_ds), max(1600, req_draws))
    save_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pending_save_fut: concurrent.futures.Future[None] | None = None

    try:
        for epoch in range(start_epoch, total_epochs + 1):
            t0 = time.perf_counter()
            in_stage2 = epoch > total_stage1
            if in_stage2 and not stage2_lr_reset:
                is_first_s2_epoch = epoch == total_stage1 + 1
                if is_first_s2_epoch:
                    reloaded_s1 = False
                    for best_src in (local_best_s1, save_dir / "best_stage1.pt", local_best, save_dir / "best.pt"):
                        if not best_src.is_file():
                            continue
                        best_ckpt = torch.load(best_src, map_location="cpu", weights_only=False)
                        ck_ep = int(best_ckpt.get("epoch", 0))
                        if ck_ep < 1:
                            print(
                                f"[voxglue.train_v3] skipping untrained ep={ck_ep} checkpoint ({best_src}) for Stage-2 reload",
                                flush=True,
                            )
                            continue
                        getattr(model, "_orig_mod", model).load_state_dict(best_ckpt["model_state_dict"])
                        if ema_decay > 0.0:
                            ema_state = _init_ema_from_model()
                            ema_steps = 10_000
                        print(
                            f"[voxglue.train_v3] reloaded trained Stage-1 best checkpoint ({best_src}, "
                            f"ep={ck_ep}, val={best_ckpt.get('best_s1_val_loss', best_ckpt.get('best_val_loss'))}) for Stage-2 polish",
                            flush=True,
                        )
                        reloaded_s1 = True
                        break
                    if not reloaded_s1:
                        print(
                            "[voxglue.train_v3] keeping live end-of-Stage-1 weights in memory for Stage-2 polish",
                            flush=True,
                        )
                    if cfg.training.stage2_reset_optimizer:
                        optimizer.state.clear()
                        print(
                            "[voxglue.train_v3] cleared AdamW optimizer state for Stage-2 calibration",
                            flush=True,
                        )
                if cfg.training.stage2_lr is not None:
                    s2_lr_init = float(cfg.training.stage2_lr)
                    s2_eta_min = s2_lr_init * 0.25
                else:
                    s2_lr_init = cfg.training.lr * float(cfg.training.stage2_lr_scale)
                    s2_eta_min = s2_lr_init * 0.15
                for pg in optimizer.param_groups:
                    pg["lr"] = s2_lr_init * float(pg.get("lr_mult", 1.0))
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(1, total_stage2), eta_min=s2_eta_min
                )
                if epoch > total_stage1 + 1:
                    for _ in range(epoch - (total_stage1 + 1)):
                        scheduler.step()
                stage2_lr_reset = True
                print(
                    f"[voxglue.train_v3] === Entering Stage 2B (true_stem polish, "
                    f"replay={cfg.training.stage2_replay_ratio:.2f}, "
                    f"lr={s2_lr_init:.2e} -> {s2_eta_min:.2e}, "
                    f"reset_opt={cfg.training.stage2_reset_optimizer}) ===",
                    flush=True,
                )

            if in_stage2:
                s2_repeats = max(1, int(cfg.training.stage2_repeats_per_epoch))
                s2_indices = stage1_ds.build_stage2_indices(
                    repeats=s2_repeats,
                    replay_ratio=float(cfg.training.stage2_replay_ratio),
                    true_stem_ratio=cfg.training.true_stem_ratio,
                    studio_fx_ratio=cfg.training.studio_fx_ratio,
                )
                train_loader = DataLoader(
                    Subset(stage1_ds, s2_indices),
                    batch_size=cfg.training.batch_size,
                    shuffle=False,
                    drop_last=len(s2_indices) >= cfg.training.batch_size,
                    num_workers=0,
                    pin_memory=device.type == "cuda",
                )
                tau = cfg.training.moe_tau_end
                min_resp = 0.0
                mix_min_resp = 0.0
                router_min_resp = 0.40 * cfg.training.moe_min_resp
                eff_ent_w = cfg.training.moe_entropy_weight
            else:
                sampler = stage1_ds.build_weighted_sampler(
                    true_stem_ratio=cfg.training.true_stem_ratio,
                    studio_fx_ratio=cfg.training.studio_fx_ratio,
                    num_samples=draws_per_epoch,
                )
                train_loader = DataLoader(
                    stage1_ds,
                    batch_size=cfg.training.batch_size,
                    sampler=sampler,
                    drop_last=True,
                    num_workers=0,
                    pin_memory=device.type == "cuda",
                )
                tau = _anneal_tau(epoch, total_stage1, cfg.training.moe_tau_start, cfg.training.moe_tau_end)
                min_resp = cfg.training.moe_min_resp if epoch <= 4 else 0.0
                s1_prog = float(epoch - 1) / float(max(1, total_stage1 - 1))
                mix_min_resp = cfg.training.moe_min_resp * 0.75 * (1.0 - 0.80 * s1_prog)
                router_min_resp = cfg.training.moe_min_resp * (1.0 - 0.50 * s1_prog)
                eff_ent_w = (
                    0.0
                    if s1_prog < 0.40
                    else cfg.training.moe_entropy_weight * ((s1_prog - 0.40) / 0.60)
                )

            model.train()
            train_totals: dict[str, float] = {}
            resp_acc = [0.0] * cfg.model.num_experts
            n_steps = 0

            pbar = tqdm(
                _iter_cuda_prefetched(train_loader, device),
                total=len(train_loader),
                desc=f"Ep {epoch:02d}/{total_epochs:02d} [{'S2' if in_stage2 else 'S1'}]",
                leave=False,
                mininterval=5.0,
            )
            for batch in pbar:
                batch_has_any_true = batch.get("_has_any_true")
                is_true_raw = batch.get("vocal_sup_weight", batch["is_true_stem"])
                if batch_has_any_true is None:
                    batch_has_any_true = bool((is_true_raw > 0.0).any().item())
                is_true = (
                    is_true_raw
                    if is_true_raw.device == device
                    else is_true_raw.to(device, non_blocking=True)
                )

                v_mono, v_tgt, bgm_st, mix_tgt = unpack_audio_batch_on_device(
                    batch,
                    device,
                    max_semitones=cfg.training.varispeed_semitones,
                    target_samples=cfg.audio.window_samples,
                    deterministic=False,
                    gpu_varispeed=gpu_varispeed,
                )

                if cfg.training.covariant_headroom_min_db < 0.0:
                    v_mono, v_tgt, bgm_st, mix_tgt = apply_covariant_headroom_aug(
                        v_mono,
                        v_tgt,
                        bgm_st,
                        mix_tgt,
                        cfg.training.covariant_headroom_min_db,
                        cfg.training.bgm_gain_aug_db,
                    )
                elif cfg.training.bgm_gain_aug_db > 0.0 or (
                    cfg.training.bgm_gain_min_db is not None and cfg.training.bgm_gain_min_db < 0.0
                ):
                    bgm_st, v_tgt, mix_tgt = apply_covariant_gain_aug(
                        bgm_st,
                        v_tgt,
                        mix_tgt,
                        cfg.training.bgm_gain_aug_db,
                        min_db=cfg.training.bgm_gain_min_db,
                    )
                vocal_dry = stage2_degrader(v_mono) if in_stage2 else train_degrader(v_mono)
                if cfg.training.bgm_mid_mask_aug_db > 0.0:
                    eff_mask_db = (
                        0.5 * cfg.training.bgm_mid_mask_aug_db
                        if in_stage2
                        else cfg.training.bgm_mid_mask_aug_db
                    )
                    eff_mask_prob = (
                        min(0.25, cfg.training.bgm_mid_mask_prob)
                        if in_stage2
                        else cfg.training.bgm_mid_mask_prob
                    )
                    bgm_in, bgm_cut_tgt = apply_bgm_mid_masking_aug(
                        bgm_st,
                        vocal_dry,
                        console,
                        eff_mask_db,
                        prob=eff_mask_prob,
                        return_target=True,
                        linear_eq_only=cfg.training.bgm_mask_linear_only,
                    )
                else:
                    bgm_in, bgm_cut_tgt = bgm_st, None
                if cfg.audio.pre_anchor_vocal_lufs:
                    vocal_in, _ = apply_vocal_pre_anchor(
                        vocal_dry,
                        bgm_in,
                        sample_rate_hz=cfg.audio.sample_rate_hz,
                        target_db=cfg.audio.pre_anchor_target_db,
                    )
                else:
                    vocal_in = vocal_dry
                features = extractor.extract(vocal_in, bgm_in)

                optimizer.zero_grad(set_to_none=True)
                is_factored = hasattr(getattr(model, "_orig_mod", model), "forward_routed")
                if use_amp and scaler is not None:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        if is_factored:
                            r_db, e_db, c_db, g_p, r_aux = model.forward_routed(
                                features, tau=tau, min_resp=mix_min_resp
                            )
                        else:
                            pi, r_all, e_all, c_all, g_all = model.forward_all_experts(features)
                    if is_factored:
                        loss, metrics = criterion.forward_factored_moe(
                            console,
                            vocal_in,
                            bgm_in,
                            mix_tgt,
                            v_tgt,
                            r_db.float(),
                            e_db.float(),
                            c_db.float(),
                            g_p.float(),
                            {k: v.float() for k, v in r_aux.items()},
                            is_true_stem=is_true,
                            bgm_cut_target_db=bgm_cut_tgt,
                            balance_weight=cfg.training.moe_balance_weight,
                            min_resp=router_min_resp,
                            tv_weight=cfg.training.moe_tv_weight,
                            entropy_weight=eff_ent_w,
                            ortho_weight=cfg.training.moe_ortho_weight,
                            gate_pseudo_spatial=cfg.training.gate_pseudo_spatial,
                            has_any_true_override=batch_has_any_true,
                        )
                    else:
                        pi = pi.float()
                        r_all = r_all.float()
                        e_all = e_all.float()
                        c_all = c_all.float()
                        g_all = g_all.float()
                        loss, metrics = criterion.forward_moe(
                            console,
                            vocal_in,
                            bgm_in,
                            mix_tgt,
                            v_tgt,
                            pi,
                            r_all,
                            e_all,
                            c_all,
                            g_all,
                            is_true_stem=is_true,
                            bgm_cut_target_db=bgm_cut_tgt,
                            tau=tau,
                            balance_weight=cfg.training.moe_balance_weight,
                            min_resp=min_resp,
                            use_checkpoint=use_moe_checkpoint,
                            gate_pseudo_spatial=cfg.training.gate_pseudo_spatial,
                        )
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm)
                    old_scale = float(scaler.get_scale())
                    scaler.step(optimizer)
                    scaler.update()
                    step_ok = float(scaler.get_scale()) >= old_scale
                else:
                    if is_factored:
                        r_db, e_db, c_db, g_p, r_aux = model.forward_routed(
                            features, tau=tau, min_resp=mix_min_resp
                        )
                        loss, metrics = criterion.forward_factored_moe(
                            console,
                            vocal_in,
                            bgm_in,
                            mix_tgt,
                            v_tgt,
                            r_db,
                            e_db,
                            c_db,
                            g_p,
                            r_aux,
                            is_true_stem=is_true,
                            bgm_cut_target_db=bgm_cut_tgt,
                            balance_weight=cfg.training.moe_balance_weight,
                            min_resp=router_min_resp,
                            tv_weight=cfg.training.moe_tv_weight,
                            entropy_weight=eff_ent_w,
                            ortho_weight=cfg.training.moe_ortho_weight,
                            gate_pseudo_spatial=cfg.training.gate_pseudo_spatial,
                            has_any_true_override=batch_has_any_true,
                        )
                    else:
                        pi, r_all, e_all, c_all, g_all = model.forward_all_experts(features)
                        loss, metrics = criterion.forward_moe(
                            console,
                            vocal_in,
                            bgm_in,
                            mix_tgt,
                            v_tgt,
                            pi,
                            r_all,
                            e_all,
                            c_all,
                            g_all,
                            is_true_stem=is_true,
                            bgm_cut_target_db=bgm_cut_tgt,
                            tau=tau,
                            balance_weight=cfg.training.moe_balance_weight,
                            min_resp=min_resp,
                            use_checkpoint=use_moe_checkpoint,
                            gate_pseudo_spatial=cfg.training.gate_pseudo_spatial,
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm)
                    optimizer.step()
                    step_ok = True

                if ema_state is not None and step_ok:
                    eff_ema = min(ema_decay, (1.0 + float(ema_steps)) / (10.0 + float(ema_steps)))
                    ema_steps += 1
                    with torch.no_grad():
                        raw_m = getattr(model, "_orig_mod", model)
                        for k, v in raw_m.state_dict().items():
                            if v.is_floating_point():
                                ema_state[k].mul_(eff_ema).add_(v.detach().float(), alpha=1.0 - eff_ema)
                            else:
                                ema_state[k].copy_(v)

                n_steps += 1
                for k, v in metrics.items():
                    if isinstance(v, (int, float)):
                        train_totals[k] = train_totals.get(k, 0.0) + float(v)
                for mi, u in enumerate(metrics["expert_resp"]):
                    resp_acc[mi] += u
                pbar.set_postfix(loss=f"{metrics['loss']:.4f}", loud=f"{metrics['loudness']:.3f}")

            scheduler.step()
            train_avg: dict[str, Any] = {k: v / max(1, n_steps) for k, v in train_totals.items()}
            train_avg["expert_resp"] = [round(x / max(1, n_steps), 3) for x in resp_acc]

            # Deterministic lossless gold validation using single-pass exact/soft Top-1 selection
            val_avg_raw, preview_raw = _run_val_pass(epoch)
            val_loss_raw = float(val_avg_raw.get("loss", math.inf))
            val_avg = val_avg_raw
            preview_payload = preview_raw
            used_ema_for_best = False

            if ema_state is not None:
                raw_backup = {k: v.detach().clone() for k, v in raw_m.state_dict().items()}
                raw_m.load_state_dict(
                    {k: ema_state[k].to(dtype=v.dtype) for k, v in raw_backup.items()},
                    strict=True,
                )
                val_avg_ema, preview_ema = _run_val_pass(epoch)
                val_loss_ema = float(val_avg_ema.get("loss", math.inf))
                raw_m.load_state_dict(raw_backup, strict=True)
                del raw_backup
                val_avg_raw["val_loss_raw"] = round(val_loss_raw, 5)
                val_avg_raw["val_loss_ema"] = round(val_loss_ema, 5)
                val_avg_ema["val_loss_raw"] = round(val_loss_raw, 5)
                val_avg_ema["val_loss_ema"] = round(val_loss_ema, 5)
                if val_loss_ema < val_loss_raw:
                    val_avg = val_avg_ema
                    preview_payload = preview_ema
                    used_ema_for_best = True

            val_avg["used_ema"] = used_ema_for_best
            val_loss = float(val_avg.get("loss", math.inf))
            raw_loss = float(val_anchors["raw_dry_sum"]["loss"])
            blind_loss = float(val_anchors["blind_lufs_sum"]["loss"])
            oracle_loss = float(val_anchors["oracle_gain_sum"]["loss"])
            delta_raw = val_loss - raw_loss
            pct_raw = 100.0 * (raw_loss - val_loss) / max(raw_loss, 1e-8)
            delta_blind = val_loss - blind_loss
            pct_blind = 100.0 * (blind_loss - val_loss) / max(blind_loss, 1e-8)
            delta_oracle = val_loss - oracle_loss
            pct_oracle = 100.0 * (oracle_loss - val_loss) / max(oracle_loss, 1e-8)
            val_avg["delta_vs_raw"] = round(delta_raw, 5)
            val_avg["pct_vs_raw"] = round(pct_raw, 2)
            val_avg["delta_vs_blind"] = round(delta_blind, 5)
            val_avg["pct_vs_blind"] = round(pct_blind, 2)
            val_avg["delta_vs_oracle"] = round(delta_oracle, 5)
            val_avg["pct_vs_oracle"] = round(pct_oracle, 2)

            elapsed = time.perf_counter() - t0
            rec: dict[str, Any] = {
                "epoch": epoch,
                "stage": "stage2_true_polish" if in_stage2 else "stage1_joint_moe",
                "tau": round(tau, 4),
                "lr": float(scheduler.get_last_lr()[0]),
                "elapsed_sec": round(elapsed, 2),
                "train": train_avg,
                "val": val_avg,
            }
            if not any(isinstance(h, dict) and "val_anchors" in h for h in history):
                rec["val_anchors"] = val_anchors
            history.append(rec)

            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
            is_best_s1 = (not in_stage2) and (val_loss < best_s1_val_loss)
            if is_best_s1:
                best_s1_val_loss = val_loss

            if pending_save_fut is not None:
                pending_save_fut.result()
                pending_save_fut = None

            cpu_model_state = {
                k: v.detach().cpu() for k, v in raw_m.state_dict().items()
            }
            cpu_ema_state = (
                {k: v.detach().cpu() for k, v in ema_state.items()}
                if ema_state is not None
                else None
            )
            best_export_state = (
                {k: cpu_ema_state[k].to(dtype=v.dtype) for k, v in cpu_model_state.items()}
                if (used_ema_for_best and cpu_ema_state is not None)
                else cpu_model_state
            )
            ckpt_payload: dict[str, Any] = {
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "best_s1_val_loss": best_s1_val_loss,
                "ep0_init_val_loss": ep0_init_val_loss,
                "model_state_dict": cpu_model_state,
                "optimizer_state_dict": optimizer.state_dict(),
                "config": cfg.to_dict(),
                "val_anchors": val_anchors,
                "history": list(history),
            }
            if cpu_ema_state is not None:
                ckpt_payload["ema_state_dict"] = cpu_ema_state
                ckpt_payload["ema_steps"] = ema_steps
            _atomic_torch_save(ckpt_payload, local_latest)
            if is_best:
                best_payload = dict(ckpt_payload)
                best_payload["model_state_dict"] = best_export_state
                best_payload["used_ema"] = used_ema_for_best
                _atomic_torch_save(best_payload, local_best)
            if is_best_s1:
                best_s1_payload = dict(ckpt_payload)
                best_s1_payload["model_state_dict"] = best_export_state
                best_s1_payload["used_ema"] = used_ema_for_best
                _atomic_torch_save(best_s1_payload, local_best_s1)

            sync_latest = local_latest != drive_latest and (epoch % 3 == 0 or epoch == total_epochs)
            sync_best = is_best and (local_best != save_dir / "best.pt")
            sync_best_s1 = is_best_s1 and (local_best_s1 != save_dir / "best_stage1.pt")
            do_periodic_export = bool(
                is_best and args.export_on_finish and (epoch % 5 == 0 or not exported_best_once)
            )
            if do_periodic_export:
                exported_best_once = True
            hist_text = json.dumps(history, indent=2) + "\n"

            def _async_drive_sync(
                hist_str: str = hist_text,
                prev: tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = preview_payload,
                do_latest: bool = sync_latest,
                do_best: bool = sync_best,
                do_best_s1: bool = sync_best_s1,
                do_export: bool = do_periodic_export,
                state_cpu: dict[str, torch.Tensor] | None = best_export_state if do_periodic_export else None,
            ) -> None:
                _atomic_write_text(hist_str, save_dir / "history.json")
                if prev is not None:
                    tag, vd, bg, mp, mt = prev
                    _save_preview_wavs(save_dir, tag, cfg.audio.sample_rate_hz, vd, bg, mp, mt)
                if do_latest:
                    _atomic_copy(local_latest, drive_latest)
                if do_best:
                    _atomic_copy(local_best, save_dir / "best.pt")
                if do_best_s1:
                    _atomic_copy(local_best_s1, save_dir / "best_stage1.pt")
                if do_export and state_cpu is not None:
                    try:
                        exp_m = build_voxglue_model(cfg)
                        exp_m.load_state_dict(state_cpu)
                        export_pack(exp_m, cfg, out_dir=save_dir, fmt="onnx")
                    except Exception as exc:
                        print(f"[voxglue.train_v3] WARNING: periodic ONNX export failed: {exc}", flush=True)

            pending_save_fut = save_pool.submit(_async_drive_sync)

            ema_tag = f" [{'EMA' if used_ema_for_best else 'raw'}]" if ema_state is not None else ""
            space_tag = f" | sp_pi={val_avg['space_pi']} tv={val_avg.get('dyn_tv', 0):.3f}" if "space_pi" in val_avg else ""
            print(
                f"[ep {epoch:02d}/{total_epochs:02d} {'S2' if in_stage2 else 'S1'}] {elapsed:.1f}s | "
                f"tau={tau:.2f} | train={train_avg.get('loss', 0):.4f} | "
                f"val={val_loss:.4f}{ema_tag} (loud={val_avg.get('loudness', 0):.4f}, mix={val_avg.get('mix_stft', 0):.4f}) | "
                f"Δblind={delta_blind:+.4f} ({pct_blind:+.1f}%) | Δoracle={delta_oracle:+.4f} ({pct_oracle:+.1f}%) "
                f"| exp_resp={train_avg['expert_resp']}{space_tag} {'(*best*)' if is_best else ''}",
                flush=True,
            )
    finally:
        if pending_save_fut is not None:
            pending_save_fut.result()
        save_pool.shutdown(wait=True)

    if args.export_on_finish and (save_dir / "best.pt").is_file():
        best_ckpt = torch.load(save_dir / "best.pt", map_location="cpu", weights_only=False)
        exp_m = build_voxglue_model(cfg)
        exp_m.load_state_dict(best_ckpt["model_state_dict"])
        export_pack(exp_m, cfg, out_dir=save_dir, fmt="onnx")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train VoxGlue-Base v3 (~8.5M Soft-EM MoE)")
    parser.add_argument("--config", type=str, default="configs/voxglue_v3_dfnet3.yaml")
    parser.add_argument("--corpus-dir", type=str, required=True)
    parser.add_argument("--local-corpus-dir", type=str, default=None)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--local-work-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--auto-batch", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--export-on-finish", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--new-params-lr-mult", type=float, default=None)
    parser.add_argument("--init-weights", type=str, default=None)
    parser.add_argument("--moe-tau-start", type=float, default=None)
    parser.add_argument("--moe-tau-end", type=float, default=None)
    parser.add_argument("--stage2-repeats", type=int, default=None)
    parser.add_argument("--stage2-replay-ratio", type=float, default=None)
    parser.add_argument("--stage2-lr", type=float, default=None)
    parser.add_argument("--stage2-reset-optimizer", action="store_true")
    parser.add_argument("--ema-decay", type=float, default=None)
    parser.add_argument("--max-draws-per-epoch", type=int, default=2400)
    parser.add_argument("--compile", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_v3_training(args)


if __name__ == "__main__":
    main()
