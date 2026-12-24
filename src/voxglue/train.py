# SPDX-License-Identifier: Apache-2.0
"""CUDA-first training loop for VoxGlue with Google Drive checkpointing and auto-export."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from voxglue.config import VoxGlueConfig
from voxglue.datasets import VoxGlueMultitrackDataset, prepare_musdb18, scan_multitrack_directory
from voxglue.degradation import DryVocalDegrader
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

    use_amp = bool(args.amp and device.type == "cuda")
    data_dir = Path(args.data_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    cfg.to_yaml(save_dir / "config_used.yaml")

    if args.dataset_type in ("musdb18", "musdb18hq"):
        if args.download:
            wav_root = prepare_musdb18(
                data_dir=data_dir,
                variant=args.dataset_type,
                target_sr=cfg.audio.sample_rate_hz,
                max_workers=args.num_workers if args.num_workers > 0 else 4,
            )
        else:
            wav_root = data_dir
    else:
        wav_root = data_dir

    train_tracks, val_tracks = scan_multitrack_directory(wav_root, target_sr=cfg.audio.sample_rate_hz)
    print(f"[voxglue.train] device={device} amp={use_amp} train_tracks={len(train_tracks)} val_tracks={len(val_tracks)}")

    train_ds = VoxGlueMultitrackDataset(
        train_tracks,
        target_sr=cfg.audio.sample_rate_hz,
        chunk_samples=cfg.audio.window_samples,
        chunks_per_track=cfg.training.chunks_per_track_epoch,
        ref_dropout_prob=cfg.training.ref_dropout_prob,
        min_ref_separation_sec=cfg.training.min_ref_separation_sec,
        min_vocal_rms_dbfs=cfg.training.min_vocal_rms_dbfs,
        deterministic=False,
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
    )

    loader_kwargs: dict[str, Any] = {
        "batch_size": cfg.training.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=len(train_ds) >= cfg.training.batch_size, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    extractor = VoxGlueFeatureExtractor(cfg.audio).to(device)
    degrader = DryVocalDegrader(sample_rate_hz=cfg.audio.sample_rate_hz).to(device)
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

    latest_ckpt = save_dir / "latest.pt"
    if args.resume and latest_ckpt.is_file():
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", math.inf))
        history = list(ckpt.get("history", []))
        print(f"[voxglue.train] resumed from epoch {start_epoch - 1} (best_val={best_val_loss:.4f})")

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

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

            # On-the-flyFxNorm / bedroom mic degradation turns studio vocals into raw takes
            vocal_dry = degrader(vocal_clean_mono)
            features = extractor.extract(vocal_dry, bgm_stereo, ref_vocal, has_ref)

            optimizer.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                    rider_db, vocal_eq_db, bgm_mid_cut_db, global_params = model(features)
                # Keep DSP FFT/minimum-phase ops in FP32 for rock-solid gradients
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

        # Validation pass
        model.eval()
        val_totals: dict[str, float] = {}
        val_steps = 0
        saved_preview = False
        with torch.no_grad():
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

                if not saved_preview and (epoch == 1 or epoch % 5 == 0):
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
            "train": train_avg,
            "val": val_avg,
        }
        history.append(record)
        (save_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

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
        _atomic_torch_save(ckpt_payload, latest_ckpt)
        if is_best:
            _atomic_torch_save(ckpt_payload, save_dir / "best.pt")
            if args.export_on_finish:
                try:
                    export_model = VoxGlueNet(cfg)
                    export_model.load_state_dict(
                        {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    )
                    export_pack(export_model, cfg, out_dir=save_dir, fmt="onnx")
                except Exception as exc:
                    print(f"[voxglue.train] WARNING: auto-export failed: {exc}")

        print(
            f"[epoch {epoch:03d}] {elapsed:.1f}s | train={train_avg.get('loss', 0):.4f} "
            f"| val={val_loss:.4f} {'(*best*)' if is_best else ''}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VoxGlue neural automix controller (CUDA-first)")
    parser.add_argument("--config", type=str, default="configs/voxglue_v1.yaml")
    parser.add_argument("--dataset-type", type=str, default="musdb18", choices=["musdb18", "musdb18hq", "folder"])
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--export-on-finish", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
