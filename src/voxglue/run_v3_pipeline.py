# SPDX-License-Identifier: Apache-2.0
"""End-to-end Colab orchestrator: Phase 1 parallel open corpus factory -> Phase 2 v3 ~8.5M MoE training."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from voxglue.corpus_v3 import build_open_corpus_v3


def _ensure_roformer_deps() -> None:
    missing: list[str] = []
    for mod, pkg in (
        ("einops", "einops"),
        ("rotary_embedding_torch", "rotary-embedding-torch"),
        ("beartype", "beartype"),
        ("librosa", "librosa"),
    ):
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[voxglue.v3_pipeline] installing deps: {missing}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build approval-free Path1+Path2 corpus & train VoxGlue v3 (~8.5M MoE)")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--corpus-drive-dir", type=str, default="/content/drive/MyDrive/VoxGlue/corpus_v3")
    parser.add_argument("--local-corpus-dir", type=str, default="/content/corpus_v3")
    parser.add_argument("--save-dir", type=str, default="/content/drive/MyDrive/VoxGlue/runs/dfnet3_v3")
    parser.add_argument("--local-work-dir", type=str, default="/content/runs_cache/dfnet3_v3")
    parser.add_argument("--cache-dir", type=str, default="/content/voxglue_cache")
    parser.add_argument("--max-rawstems-songs", type=int, default=200)
    parser.add_argument("--max-gtsinger-groups", type=int, default=160)
    parser.add_argument("--max-jamendo-tracks", type=int, default=3200)
    parser.add_argument("--max-fma-candidates", type=int, default=600)
    parser.add_argument("--target-pseudo-accepted", type=int, default=3050)
    parser.add_argument("--jamendo-start-chunk", type=int, default=None)
    parser.add_argument("--skip-corpus-build", action="store_true")
    parser.add_argument("--corpus-only", action="store_true")
    args = parser.parse_args()

    _ensure_roformer_deps()

    if not args.skip_corpus_build:
        print("[voxglue.v3_pipeline] === Phase 1: Parallel Approval-Free Path-1 + Path-2 Corpus Factory ===", flush=True)
        build_open_corpus_v3(
            corpus_drive_dir=Path(args.corpus_drive_dir),
            local_work_dir=Path(args.local_corpus_dir),
            cache_dir=Path(args.cache_dir),
            max_rawstems_songs=args.max_rawstems_songs,
            max_gtsinger_groups=args.max_gtsinger_groups,
            max_jamendo_tracks=args.max_jamendo_tracks,
            max_fma_candidates=args.max_fma_candidates,
            target_pseudo_accepted=args.target_pseudo_accepted,
            jamendo_start_chunk=args.jamendo_start_chunk,
            device="cuda",
        )

    if args.corpus_only:
        print("[voxglue.v3_pipeline] --corpus-only set; stopping after Phase 1.", flush=True)
        return

    print("[voxglue.v3_pipeline] === Phase 2: Launching Two-Stage VoxGlue-Base v3 (~8.5M Soft-EM MoE) ===", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "voxglue.train_v3",
        "--config",
        args.config,
        "--corpus-dir",
        args.corpus_drive_dir,
        "--local-corpus-dir",
        args.local_corpus_dir,
        "--save-dir",
        args.save_dir,
        "--local-work-dir",
        args.local_work_dir,
        "--device",
        "cuda",
        "--amp",
        "--auto-batch",
        "--resume",
        "--export-on-finish",
    ]
    print(f"[voxglue.v3_pipeline] exec: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, env=env, check=False)
    if res.returncode != 0:
        raise SystemExit(f"[voxglue.v3_pipeline] train_v3 failed with exit code {res.returncode}")
    print(f"[voxglue.v3_pipeline] === ALL DONE! Exported pack synced to {args.save_dir} ===", flush=True)


if __name__ == "__main__":
    main()
