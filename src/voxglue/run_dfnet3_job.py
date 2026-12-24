# SPDX-License-Identifier: Apache-2.0
"""Parallel Colab runner for DeepFilterNet3-aligned VoxGlue training (`mix-voxglue-dfnet3-v1`).

Two-phase execution engineered to coexist safely alongside an active `v1` baseline run on
the same Colab VM without ever risking CUDA OOM or RAM pressure on `v1`:

  Phase 1 (Immediate, CPU-only, 0 MiB VRAM):
    Downloads & SHA-256 verifies `DeepFilterNet3.zip`, then synthesizes `vocals_dfnet3.wav`
    for all tracks under `--data-dir` using native C++ `torch.nn.GRU` on idle CPU cores.

  Phase 2 (Safe GPU Co-Tenancy -> Zero-Gap Full-Speed Takeover):
    Polls without opening a CUDA context (`nvidia-smi` + `/proc` scan). If another
    `voxglue.train` job (`v1`) is still active:
      - If `free_vram >= 5.5 GiB` AND `MemAvailable >= 6.0 GiB`, runs safe 3-epoch chunks
        (`batch_size=4`, `--preload-ram off`, `--resume`) preserving the exact 50-epoch LR
        schedule (`--stop-after-epochs 3`). If a co-tenant chunk hits VRAM contention, backs
        off cleanly so `v1` is never disturbed.
      - Otherwise waits cleanly every 15 s until `v1` finishes.
    The moment `v1` exits, automatically promotes `dfnet3_v1` to full-speed GPU mode
    (`--auto-batch --preload-ram auto --resume --export-on-finish`) through Epoch 50.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from voxglue.config import VoxGlueConfig
from voxglue.datasets import available_host_ram_gb
from voxglue.dfnet3_enhancer import prepare_dfnet3_stems_for_directory


def _find_other_voxglue_train_pids(own_save_dir: str) -> list[int]:
    """Scans `/proc` for any other active `voxglue.train` process (Linux/Colab)."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []
    own_pid = os.getpid()
    pids: list[int] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == own_pid:
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
            if not raw:
                continue
            cmdline = raw.decode("utf-8", errors="ignore").replace("\x00", " ")
        except OSError:
            continue
        if "voxglue.train" in cmdline and own_save_dir not in cmdline:
            pids.append(pid)
    return sorted(pids)


def _query_free_vram_gib() -> float:
    """Queries free GPU VRAM in GiB via `nvidia-smi` without allocating a CUDA context."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        first_line = res.stdout.strip().splitlines()[0].strip()
        return float(first_line) / 1024.0
    except Exception:
        return 0.0


def _completed_epochs(save_dir: Path) -> int:
    hist_path = save_dir / "history.json"
    if not hist_path.is_file():
        return 0
    try:
        hist = json.loads(hist_path.read_text(encoding="utf-8"))
        if isinstance(hist, list) and hist:
            return int(hist[-1].get("epoch", 0))
    except Exception:
        return 0
    return 0


def _run_train_subprocess(cmd: list[str]) -> tuple[int, str]:
    """Runs `voxglue.train`, forwarding stdout/stderr live while capturing tail diagnostics."""
    print(f"[voxglue.job] exec: {' '.join(cmd)}", flush=True)
    tail_lines: list[str] = []
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
            tail_lines.append(line)
            if len(tail_lines) > 60:
                tail_lines.pop(0)
        rc = proc.wait()
        return rc, "".join(tail_lines)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run DFNet3 stem synthesis + safe parallel/takeover VoxGlue-DFNet3 training"
    )
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--local-work-dir", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default="/content/voxglue_cache")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--cotenant-min-vram-gib", type=float, default=5.5)
    parser.add_argument("--cotenant-min-ram-gib", type=float, default=6.0)
    parser.add_argument("--cotenant-batch-size", type=int, default=4)
    parser.add_argument("--cotenant-chunk-epochs", type=int, default=3)
    parser.add_argument("--poll-seconds", type=int, default=15)
    args = parser.parse_args()

    cfg = VoxGlueConfig.from_yaml(args.config)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    Path(args.local_work_dir).mkdir(parents=True, exist_ok=True)

    print(
        f"[voxglue.job] === Starting {cfg.pack_id} (profile={cfg.training.vocal_profile}, "
        f"target_epochs={cfg.training.epochs}) ===",
        flush=True,
    )

    # Phase 1: CPU-only DeepFilterNet3 stem preparation (0 MiB GPU VRAM)
    t_prep = time.perf_counter()
    n_tracks = prepare_dfnet3_stems_for_directory(
        wav_root=Path(args.data_dir),
        cache_dir=Path(args.cache_dir),
        device="cpu",
        num_threads=args.cpu_threads,
    )
    print(
        f"[voxglue.job] Phase 1 complete: {n_tracks} tracks ready with vocals_dfnet3.wav "
        f"in {time.perf_counter() - t_prep:.1f}s",
        flush=True,
    )

    # Phase 2: Co-tenant safe chunks while v1 is active, then automatic full-speed takeover
    cotenant_backoff = False
    wait_ticks = 0
    while True:
        done_ep = _completed_epochs(save_dir)
        if done_ep >= cfg.training.epochs:
            print(f"[voxglue.job] already completed {done_ep}/{cfg.training.epochs} epochs.", flush=True)
            break

        other_pids = _find_other_voxglue_train_pids(str(save_dir))
        if not other_pids:
            break

        free_vram = _query_free_vram_gib()
        avail_ram = available_host_ram_gb()
        can_cotenant = (
            not cotenant_backoff
            and free_vram >= args.cotenant_min_vram_gib
            and avail_ram >= args.cotenant_min_ram_gib
        )

        if can_cotenant:
            print(
                f"[voxglue.job] other train active (pids={other_pids}), "
                f"free_vram={free_vram:.2f} GiB, avail_ram={avail_ram:.1f} GiB -> "
                f"running safe co-tenant chunk ({args.cotenant_chunk_epochs} epochs, bs={args.cotenant_batch_size})",
                flush=True,
            )
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "voxglue.train",
                "--config",
                args.config,
                "--dataset-type",
                "folder",
                "--data-dir",
                args.data_dir,
                "--save-dir",
                args.save_dir,
                "--local-work-dir",
                args.local_work_dir,
                "--device",
                "cuda",
                "--amp",
                "--batch-size",
                str(args.cotenant_batch_size),
                "--preload-ram",
                "off",
                "--num-workers",
                "2",
                "--resume",
                "--stop-after-epochs",
                str(args.cotenant_chunk_epochs),
                "--export-on-finish",
            ]
            rc, tail = _run_train_subprocess(cmd)
            if rc != 0:
                print(
                    f"[voxglue.job] co-tenant chunk exited rc={rc}; backing off to wait cleanly "
                    f"for other job (pids={other_pids}) so baseline v1 is never disturbed.",
                    flush=True,
                )
                cotenant_backoff = True
            wait_ticks = 0
            continue

        if wait_ticks % 4 == 0:
            reason = "backed off after VRAM contention" if cotenant_backoff else (
                f"free_vram={free_vram:.2f} GiB < {args.cotenant_min_vram_gib:.1f} GiB or "
                f"avail_ram={avail_ram:.1f} GiB < {args.cotenant_min_ram_gib:.1f} GiB"
            )
            print(
                f"[voxglue.job] Phase 2 standby: baseline v1 active (pids={other_pids}); "
                f"{reason}; checking again in {args.poll_seconds}s (done={done_ep}/{cfg.training.epochs})",
                flush=True,
            )
        wait_ticks += 1
        time.sleep(args.poll_seconds)

    # Brief pause to let CUDA driver & OS reclaim memory after v1 exits
    time.sleep(3.0)
    free_vram = _query_free_vram_gib()
    avail_ram = available_host_ram_gb()
    print(
        f"[voxglue.job] === Promoting {cfg.pack_id} to full-speed GPU mode "
        f"(free_vram={free_vram:.2f} GiB, avail_ram={avail_ram:.1f} GiB) ===",
        flush=True,
    )

    full_cmd = [
        sys.executable,
        "-u",
        "-m",
        "voxglue.train",
        "--config",
        args.config,
        "--dataset-type",
        "folder",
        "--data-dir",
        args.data_dir,
        "--save-dir",
        args.save_dir,
        "--local-work-dir",
        args.local_work_dir,
        "--device",
        "cuda",
        "--amp",
        "--auto-batch",
        "--preload-ram",
        "auto",
        "--num-workers",
        "4",
        "--resume",
        "--export-on-finish",
    ]
    rc, _ = _run_train_subprocess(full_cmd)
    if rc != 0:
        raise SystemExit(f"[voxglue.job] Full-speed training failed with exit code {rc}")
    print(
        f"[voxglue.job] === Completed! Exported pack synced to {save_dir / cfg.pack_id} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
