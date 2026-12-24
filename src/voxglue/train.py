# SPDX-License-Identifier: Apache-2.0
"""CUDA-first training loop for VoxGlue with A100 TF32, RAM preload, NVMe staging & Drive sync."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from voxglue.config import VoxGlueConfig
from voxglue.datasets import (
    VoxGlueMultitrackDataset,
    available_host_ram_gb,
    preload_tracks_to_ram,
    prepare_musdb18,
    scan_multitrack_directory,
)
from voxglue.degradation import DryVocalDegrader
from voxglue.dfnet3_enhancer import prepare_dfnet3_stems_for_directory
from voxglue.dsp import DiffVoxConsole
from voxglue.export import export_pack
from voxglue.features import VoxGlueFeatureExtractor
from voxglue.losses import VoxGlueLoss
from voxglue.model import VoxGlueNet


def _save_preview_wavs(
    save_dir: Path,
    epoch: int,
    sr: int,
    vocal_dry: torch.Tensor,
    bgm_stereo: torch.Tensor,
    mix_pred: torch.Tensor,
    mix_target: torch.Tensor,
) -> None:
    """Writes Dry+BGM, VoxGlue Mix, and Reference Target WAV previews for listening checks."""
    out_dir = save_dir / "previews"
    out_dir.mkdir(parents=True, exist_ok=True)
    dry_mix = (bgm_stereo[0] + vocal_dry[0].unsqueeze(0)).clamp(-1.0, 1.0)
    sf.write(str(out_dir / f"epoch_{epoch:03d}_dry_raw.wav"), dry_mix.detach().cpu().T.numpy(), sr, subtype="PCM_16")
    sf.write(str(out_dir / f"epoch_{epoch:03d}_voxglue.wav"), mix_pred[0].detach().cpu().clamp(-1.0, 1.0).T.numpy(), sr, subtype="PCM_16")
    sf.write(str(out_dir / f"epoch_{epoch:03d}_target.wav"), mix_target[0].detach().cpu().clamp(-1.0, 1.0).T.numpy(), sr, subtype="PCM_16")


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _atomic_write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def _export_onnx_from_state(model: VoxGlueNet, cfg: VoxGlueConfig, out_dir: Path) -> None:
    export_model = VoxGlueNet(cfg)
    export_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    export_pack(export_model, cfg, out_dir=out_dir, fmt="onnx")


def _pick_newest_checkpoint(paths: list[Path]) -> Path | None:
    best_path: Path | None = None
    best_epoch = -1
    for p in paths:
        if not p.is_file():
            continue
        try:
            meta = torch.load(p, map_location="cpu", weights_only=False)
            ep = int(meta.get("epoch", 0))
            if ep > best_epoch:
                best_epoch = ep
                best_path = p
        except Exception:
            continue
    return best_path


def run_training(args: argparse.Namespace) -> None:
    cfg = VoxGlueConfig.from_yaml(args.config)
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.lr is not None:
        cfg.training.lr = args.lr

    if args.device == "cuda" and not torch.cuda.is_available():
        if args.allow_cpu:
            device = torch.device("cpu")
            print("[voxglue.train] WARNING: CUDA unavailable, falling back to CPU (--allow-cpu set)")
        else:
            raise SystemExit(
                "CUDA GPU is required for training (no local MPS/CPU runs by default). "
                "Run this on Google Colab GPU or pass --allow-cpu for tiny smoke tests."
            )
    else:
        device = torch.device(args.device)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        if args.auto_batch:
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
            if vram_gb >= 70.0:
                cfg.training.batch_size = 24
            elif vram_gb >= 35.0:
                cfg.training.batch_size = 16
            elif vram_gb >= 20.0:
                cfg.training.batch_size = 12
            else:
                cfg.training.batch_size = 10
            print(f"[voxglue.train] GPU={gpu_name} VRAM={vram_gb:.1f} GiB -> batch_size={cfg.training.batch_size}, TF32=on")

    use_amp = bool(args.amp and device.type == "cuda")
    data_dir = Path(args.data_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.local_work_dir) if args.local_work_dir else save_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg.to_yaml(save_dir / "config_used.yaml")

    if args.dataset_type in ("musdb18", "musdb18hq"):
        if args.download:
            wav_root = prepare_musdb18(
                data_dir=data_dir,
                variant=args.dataset_type,
                target_sr=cfg.audio.sample_rate_hz,
                max_workers=max(4, args.num_workers),
            )
        else:
            wav_root = data_dir
    else:
        wav_root = data_dir

    if cfg.training.vocal_profile == "dfnet3" and args.prepare_dfnet3:
        prepare_dfnet3_stems_for_directory(
            wav_root=wav_root,
            cache_dir=Path(args.cache_dir),
            device="cpu",
            num_threads=max(1, args.num_workers),
        )

    train_tracks, val_tracks = scan_multitrack_directory(
        wav_root,
        target_sr=cfg.audio.sample_rate_hz,
        vocal_profile=cfg.training.vocal_profile,
    )

    avail_ram_gb = available_host_ram_gb()
    want_preload = (args.preload_ram == "on") or (args.preload_ram == "auto" and avail_ram_gb >= 32.0)
    ram_cache = {}
    if want_preload:
        print(f"[voxglue.train] MemAvailable={avail_ram_gb:.1f} GiB -> preloading stems into FP16 RAM")
        ram_cache = preload_tracks_to_ram(
            train_tracks + val_tracks,
            target_sr=cfg.audio.sample_rate_hz,
            chunk_samples=cfg.audio.window_samples,
            min_vocal_rms_dbfs=cfg.training.min_vocal_rms_dbfs,
            max_workers=8,
        )
    else:
        print(f"[voxglue.train] MemAvailable={avail_ram_gb:.1f} GiB -> streaming stems from NVMe")

    # When preloaded in main-process RAM, num_workers=0 avoids 200+ MB/batch IPC copies & /dev/shm exhaustion
    effective_workers = 0 if ram_cache else args.num_workers
    print(
        f"[voxglue.train] pack={cfg.pack_id} profile={cfg.training.vocal_profile} "
        f"bgm_aug_db={cfg.training.bgm_gain_aug_db:.1f} device={device} amp={use_amp} "
        f"batch={cfg.training.batch_size} workers={effective_workers} ram_cache={len(ram_cache)} "
        f"train_tracks={len(train_tracks)} val_tracks={len(val_tracks)}"
    )

    train_ds = VoxGlueMultitrackDataset(
        train_tracks,
        target_sr=cfg.audio.sample_rate_hz,
        chunk_samples=cfg.audio.window_samples,
        chunks_per_track=cfg.training.chunks_per_track_epoch,
        ref_dropout_prob=cfg.training.ref_dropout_prob,
        min_ref_separation_sec=cfg.training.min_ref_separation_sec,
        min_vocal_rms_dbfs=cfg.training.min_vocal_rms_dbfs,
        deterministic=False,
        ram_cache=ram_cache,
    )
    val_ds = VoxGlueMultitrackDataset(
        val_tracks,
        target_sr=cfg.audio.sample_rate_hz,
        chunk_samples=cfg.audio.window_samples,
        chunks_per_track=cfg.training.val_chunks_per_track,
        ref_dropout_prob=0.5,
        min_ref_separation_sec=cfg.training.min_ref_separation_sec,
        min_vocal_rms_dbfs=cfg.training.min_vocal_rms_dbfs,
        deterministic=True,
        ram_cache=ram_cache,
    )

    loader_kwargs: dict[str, Any] = {
        "batch_size": cfg.training.batch_size,
        "num_workers": effective_workers,
        "pin_memory": device.type == "cuda",
    }
    if effective_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(train_ds, shuffle=True, drop_last=len(train_ds) >= cfg.training.batch_size, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    extractor = VoxGlueFeatureExtractor(cfg.audio).to(device)
    degrader = DryVocalDegrader(
        sample_rate_hz=cfg.audio.sample_rate_hz,
        profile=cfg.training.vocal_profile,
    ).to(device)
    model = VoxGlueNet(cfg).to(device)
    console = DiffVoxConsole(cfg).to(device)
    criterion = VoxGlueLoss(cfg.training.loss_weights, sample_rate_hz=cfg.audio.sample_rate_hz).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[voxglue.train] VoxGlueNet trainable params: {n_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.training.epochs), eta_min=cfg.training.lr * 0.05
    )

    start_epoch = 1
    best_val_loss = math.inf
    history: list[dict[str, Any]] = []

    local_latest = work_dir / "latest.pt"
    drive_latest = save_dir / "latest.pt"
    if args.resume:
        resume_ckpt = _pick_newest_checkpoint(
            [local_latest, drive_latest] if local_latest != drive_latest else [drive_latest]
        )
        if resume_ckpt is not None:
            ckpt = torch.load(resume_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_val_loss = float(ckpt.get("best_val_loss", math.inf))
            history = list(ckpt.get("history", []))
            print(
                f"[voxglue.train] resumed from {resume_ckpt} at epoch {start_epoch - 1} "
                f"(best_val={best_val_loss:.4f})"
            )

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    exported_best_once = False
    epochs_ran_this_call = 0
    stopped_early = False
    bgm_aug_span = float(cfg.training.bgm_gain_aug_db)

    for epoch in range(start_epoch, cfg.training.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_totals: dict[str, float] = {}
        n_steps = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{cfg.training.epochs:03d} [train]", leave=False)
        for batch in pbar:
            vocal_clean_mono = batch["vocal_mono"].to(device, non_blocking=True)
            vocal_target_stereo = batch["vocal_stereo"].to(device, non_blocking=True)
            bgm_stereo = batch["bgm_stereo"].to(device, non_blocking=True)
            mix_target = batch["mix_stereo"].to(device, non_blocking=True)
            ref_vocal = batch["ref_vocal_mono"].to(device, non_blocking=True)
            has_ref = batch["has_ref"].to(device, non_blocking=True)

            # Symmetric input-only BGM loudness augmentation (±span dB): teaches bgm_gain_db
            # to normalize arbitrary accompaniment loudnesses without corrupting studio mix balance.
            if bgm_aug_span > 0.0:
                bgm_db = torch.empty(
                    bgm_stereo.shape[0], 1, 1, device=device, dtype=bgm_stereo.dtype
                ).uniform_(-bgm_aug_span, bgm_aug_span)
                bgm_stereo = bgm_stereo * torch.pow(10.0, bgm_db / 20.0)

            vocal_dry = degrader(vocal_clean_mono)
            features = extractor.extract(vocal_dry, bgm_stereo, ref_vocal, has_ref)

            optimizer.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    rider_db, vocal_eq_db, bgm_mid_cut_db, global_params = model(features)
                mix_pred, vocal_wet, _ = console(
                    vocal_dry.float(),
                    bgm_stereo.float(),
                    rider_db.float(),
                    vocal_eq_db.float(),
                    bgm_mid_cut_db.float(),
                    global_params.float(),
                )
                loss, metrics = criterion(
                    mix_pred,
                    mix_target.float(),
                    vocal_wet,
                    vocal_target_stereo.float(),
                    rider_db.float(),
                    bgm_mid_cut_db.float(),
                    vocal_eq_db.float(),
                )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                rider_db, vocal_eq_db, bgm_mid_cut_db, global_params = model(features)
                mix_pred, vocal_wet, _ = console(
                    vocal_dry,
                    bgm_stereo,
                    rider_db,
                    vocal_eq_db,
                    bgm_mid_cut_db,
                    global_params,
                )
                loss, metrics = criterion(
                    mix_pred,
                    mix_target,
                    vocal_wet,
                    vocal_target_stereo,
                    rider_db,
                    bgm_mid_cut_db,
                    vocal_eq_db,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm)
                optimizer.step()

            n_steps += 1
            for k, v in metrics.items():
                train_totals[k] = train_totals.get(k, 0.0) + v
            pbar.set_postfix(loss=f"{metrics['loss']:.4f}")

        scheduler.step()
        train_avg = {k: v / max(1, n_steps) for k, v in train_totals.items()}

        # Deterministic validation pass (seeded RNG so val_loss is noise-free across epochs)
        model.eval()
        val_totals: dict[str, float] = {}
        val_steps = 0
        saved_preview = False
        rng_devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=rng_devices), torch.no_grad():
            torch.manual_seed(20261224)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(20261224)
            for batch in val_loader:
                vocal_clean_mono = batch["vocal_mono"].to(device, non_blocking=True)
                vocal_target_stereo = batch["vocal_stereo"].to(device, non_blocking=True)
                bgm_stereo = batch["bgm_stereo"].to(device, non_blocking=True)
                mix_target = batch["mix_stereo"].to(device, non_blocking=True)
                ref_vocal = batch["ref_vocal_mono"].to(device, non_blocking=True)
                has_ref = batch["has_ref"].to(device, non_blocking=True)

                vocal_dry = degrader(vocal_clean_mono)
                features = extractor.extract(vocal_dry, bgm_stereo, ref_vocal, has_ref)
                rider_db, vocal_eq_db, bgm_mid_cut_db, global_params = model(features)
                mix_pred, vocal_wet, _ = console(
                    vocal_dry.float(),
                    bgm_stereo.float(),
                    rider_db.float(),
                    vocal_eq_db.float(),
                    bgm_mid_cut_db.float(),
                    global_params.float(),
                )
                _, metrics = criterion(
                    mix_pred,
                    mix_target.float(),
                    vocal_wet,
                    vocal_target_stereo.float(),
                    rider_db.float(),
                    bgm_mid_cut_db.float(),
                    vocal_eq_db.float(),
                )
                val_steps += 1
                for k, v in metrics.items():
                    val_totals[k] = val_totals.get(k, 0.0) + v

                if not saved_preview and (epoch == 1 or epoch % 5 == 0 or epoch == cfg.training.epochs):
                    _save_preview_wavs(
                        save_dir,
                        epoch,
                        cfg.audio.sample_rate_hz,
                        vocal_dry,
                        bgm_stereo,
                        mix_pred,
                        mix_target,
                    )
                    saved_preview = True

        val_avg = {k: v / max(1, val_steps) for k, v in val_totals.items()}
        elapsed = time.perf_counter() - t0
        record = {
            "epoch": epoch,
            "lr": float(scheduler.get_last_lr()[0]),
            "elapsed_sec": round(elapsed, 2),
            "batch_size": cfg.training.batch_size,
            "vocal_profile": cfg.training.vocal_profile,
            "train": train_avg,
            "val": val_avg,
        }
        history.append(record)
        _atomic_write_text(json.dumps(history, indent=2) + "\n", save_dir / "history.json")

        val_loss = val_avg.get("loss", math.inf)
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        ckpt_payload = {
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": cfg.to_dict(),
            "history": history,
        }
        epochs_ran_this_call += 1
        reached_chunk_stop = (
            args.stop_after_epochs is not None
            and epochs_ran_this_call >= args.stop_after_epochs
            and epoch < cfg.training.epochs
        )

        # Fast NVMe write every epoch; sync latest.pt to Drive every 5 epochs, on chunk stop, or final epoch
        _atomic_torch_save(ckpt_payload, local_latest)
        if local_latest != drive_latest and (epoch % 5 == 0 or epoch == cfg.training.epochs or reached_chunk_stop):
            _atomic_copy(local_latest, drive_latest)

        if is_best:
            local_best = work_dir / "best.pt"
            _atomic_torch_save(ckpt_payload, local_best)
            if local_best != save_dir / "best.pt":
                _atomic_copy(local_best, save_dir / "best.pt")
            if args.export_on_finish and (epoch % 10 == 0 or not exported_best_once):
                try:
                    _export_onnx_from_state(model, cfg, save_dir)
                    exported_best_once = True
                except Exception as exc:
                    print(f"[voxglue.train] WARNING: periodic auto-export failed: {exc}")

        print(
            f"[epoch {epoch:03d}] {elapsed:.1f}s | train={train_avg.get('loss', 0):.4f} "
            f"| val={val_loss:.4f} {'(*best*)' if is_best else ''}",
            flush=True,
        )
        if reached_chunk_stop:
            stopped_early = True
            print(
                f"[voxglue.train] pausing cleanly after {epochs_ran_this_call} epoch(s) "
                f"(--stop-after-epochs={args.stop_after_epochs}); resume from epoch {epoch + 1}.",
                flush=True,
            )
            break

    # Always export the final best checkpoint to ONNX at the end of full training
    if args.export_on_finish and not stopped_early:
        best_path = save_dir / "best.pt"
        if best_path.is_file():
            try:
                best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
                export_model = VoxGlueNet(cfg)
                export_model.load_state_dict(best_ckpt["model_state_dict"])
                export_pack(export_model, cfg, out_dir=save_dir, fmt="onnx")
            except Exception as exc:
                print(f"[voxglue.train] WARNING: final ONNX export failed: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VoxGlue neural automix controller (CUDA-first)")
    parser.add_argument("--config", type=str, default="configs/voxglue_v1.yaml")
    parser.add_argument("--dataset-type", type=str, default="musdb18", choices=["musdb18", "musdb18hq", "folder"])
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--local-work-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--auto-batch", action="store_true")
    parser.add_argument("--preload-ram", type=str, default="auto", choices=["auto", "on", "off"])
    parser.add_argument("--prepare-dfnet3", action="store_true")
    parser.add_argument("--cache-dir", type=str, default="/content/voxglue_cache")
    parser.add_argument("--stop-after-epochs", type=int, default=None)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--export-on-finish", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
