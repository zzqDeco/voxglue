# SPDX-License-Identifier: Apache-2.0
"""Stdlib-only remote VM agent executed on Colab GPU runtimes via `python -m voxglue.remote_agent`.

Replaces raw inline Python code strings in host keepalive scripts with a linted,
unit-tested CLI providing:
  - `probe`: incremental byte-offset log tailing, PID liveness check, `nvidia-smi`
    telemetry, and periodic atomic Drive log synchronization.
  - `launch`: runtime dependency check + detached `voxglue.experiment` spawning.
  - `reassemble`: SHA-256 verified reassembly of chunked file uploads.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_STATUS_MARKERS: tuple[str, ...] = (
    "[ep ",
    "[experiment]",
    "[v5_60ep_runner]",
    "[bench",
)
REQUIRED_RUNTIME_PACKAGES: tuple[tuple[str, str], ...] = (
    ("onnx", "onnx"),
    ("onnxscript", "onnxscript"),
    ("soundfile", "soundfile"),
    ("yaml", "pyyaml"),
)


def read_pid_file(path: Path) -> int:
    """Reads an integer PID from `path`, returning `-1` if missing or malformed."""
    if not path.is_file():
        return -1
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return -1


def is_pid_alive(pid: int) -> bool:
    """Returns True if process `pid` currently exists (`os.kill(pid, 0)`)."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def is_pgrp_alive(pgid: int) -> bool:
    """Returns True if any process in process group `pgid` still exists."""
    if pgid <= 0:
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def tail_log_delta(log_path: Path, offset_path: Path) -> str:
    """Reads new bytes appended to `log_path` since `offset_path`, resetting on truncation."""
    if not log_path.is_file():
        return ""
    offset = 0
    if offset_path.is_file():
        try:
            offset = max(0, int(offset_path.read_text(encoding="utf-8").strip()))
        except (OSError, ValueError):
            offset = 0
    size = log_path.stat().st_size
    if size < offset:
        offset = 0
    if size <= offset:
        return ""
    with log_path.open("rb") as fh:
        fh.seek(offset)
        chunk = fh.read(size - offset)
    offset_path.parent.mkdir(parents=True, exist_ok=True)
    offset_path.write_text(str(size), encoding="utf-8")
    return chunk.decode("utf-8", errors="replace")


def extract_latest_status_line(
    log_path: Path,
    markers: tuple[str, ...] = DEFAULT_STATUS_MARKERS,
    *,
    tail_lines: int = 80,
    max_chars: int = 150,
) -> str:
    """Returns the most recent log line matching any marker, cleaned for one-line telemetry."""
    if not log_path.is_file():
        return ""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-tail_lines:]
    except OSError:
        return ""
    for ln in reversed(lines):
        if any(m in ln for m in markers):
            return ln.split("\r")[-1].strip()[:max_chars]
    return ""


def atomic_copy_file(src: Path, dst: Path) -> bool:
    """Atomically copies `src` to `dst` if `src` exists; returns True on success."""
    if not src.is_file():
        return False
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        shutil.copy2(src, tmp)
        tmp.replace(dst)
        return True
    except OSError:
        return False


def query_gpu_telemetry() -> str:
    """Queries GPU utilization and VRAM usage via `nvidia-smi`."""
    try:
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except Exception as exc:
        return f"err:{exc}"


def reassemble_chunks(
    dst: Path,
    part_paths: list[Path],
    expected_size: int,
    expected_sha256: str,
) -> str:
    """Reassembles uploaded chunks into `dst` with exact size and SHA-256 verification."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    hasher = hashlib.sha256()
    total = 0
    try:
        with tmp.open("wb") as out:
            for part in part_paths:
                data = part.read_bytes()
                out.write(data)
                hasher.update(data)
                total += len(data)
        digest = hasher.hexdigest()
        if total != expected_size:
            raise ValueError(f"Chunk reassembly size mismatch for {dst}: {total} != {expected_size}")
        if digest != expected_sha256:
            raise ValueError(
                f"Chunk reassembly sha256 mismatch for {dst}: {digest} != {expected_sha256}"
            )
        tmp.replace(dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    for part in part_paths:
        part.unlink(missing_ok=True)
    return digest


def _count_shards(drive_shards_dir: Path, local_shards_dir: Path) -> int:
    shards_dir = drive_shards_dir if drive_shards_dir.is_dir() else local_shards_dir
    if not shards_dir.is_dir():
        return -1
    return len(list(shards_dir.glob("shard_*.pt")))


def _maybe_sync_drive_log(log_path: Path, drive_log_path: Path | None) -> None:
    if drive_log_path is None:
        return
    # Avoid creating local directories under an unmounted Drive root.
    if not drive_log_path.parent.parent.is_dir():
        return
    atomic_copy_file(log_path, drive_log_path)


def cmd_probe(args: argparse.Namespace) -> int:
    log_path = Path(args.log_path)
    offset_path = Path(args.offset_path)
    pid_path = Path(args.pid_path)
    done_flag = Path(args.done_flag)
    drive_log_path = Path(args.drive_log_path) if args.drive_log_path else None
    drive_shards_dir = Path(args.drive_shards_dir)
    local_shards_dir = Path(args.local_shards_dir)

    synced_final = False
    emitted_done = False
    ticks = max(1, int(args.ticks))
    interval_sec = max(0.0, float(args.interval_sec))

    for tick in range(ticks):
        delta = tail_log_delta(log_path, offset_path)
        if delta:
            sys.stdout.write(delta)
            sys.stdout.flush()

        is_done = done_flag.is_file()
        if is_done and not emitted_done:
            print("[keepalive:all_done_flag]", flush=True)
            emitted_done = True

        pid = read_pid_file(pid_path)
        alive = is_pid_alive(pid)

        if (is_done or not alive) and not synced_final:
            _maybe_sync_drive_log(log_path, drive_log_path)
            synced_final = True

        if not is_done and not alive and not pid_path.is_file():
            print("[keepalive:need_launch]", flush=True)
            return 0

        if tick % 2 == 0:
            gpu = query_gpu_telemetry()
            n_shards = _count_shards(drive_shards_dir, local_shards_dir)
            if is_done or not alive:
                print(
                    f"[keepalive:standby] phase={args.phase_label} pid={pid} alive={alive} "
                    f"all_done={is_done} gpu=({gpu}) shards={n_shards}",
                    flush=True,
                )
            else:
                last_ep = extract_latest_status_line(log_path)
                print(
                    f"[keepalive] phase={args.phase_label} pid={pid} alive={alive} "
                    f"gpu=({gpu}) shards={n_shards} {last_ep}",
                    flush=True,
                )
                if tick % 4 == 0:
                    _maybe_sync_drive_log(log_path, drive_log_path)

        if tick + 1 < ticks and interval_sec > 0.0:
            time.sleep(interval_sec)

    return 0


def _ensure_runtime_dependencies() -> None:
    missing_pkgs: list[str] = []
    for mod_name, pip_name in REQUIRED_RUNTIME_PACKAGES:
        try:
            importlib.import_module(mod_name)
        except ImportError:
            missing_pkgs.append(pip_name)
    if missing_pkgs:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs])


def cmd_launch(args: argparse.Namespace) -> int:
    repo_dir = Path(args.repo_dir)
    spec_path = Path(args.spec)
    if not spec_path.is_file():
        raise FileNotFoundError(f"Missing experiment spec on remote VM: {spec_path}")

    _ensure_runtime_dependencies()

    log_path = Path(args.log_path)
    pid_path = Path(args.pid_path)
    offset_path = Path(args.offset_path)
    done_flag = Path(args.done_flag)

    existing_pid = read_pid_file(pid_path)
    if (
        existing_pid > 0
        and existing_pid != os.getpid()
        and (is_pid_alive(existing_pid) or is_pgrp_alive(existing_pid))
    ):
        for sig, wait_s in ((signal.SIGTERM, 6.0), (signal.SIGKILL, 4.0)):
            try:
                os.killpg(existing_pid, sig)
            except OSError:
                try:
                    os.kill(existing_pid, sig)
                except OSError:
                    pass
            deadline = time.monotonic() + wait_s
            while time.monotonic() < deadline and (
                is_pid_alive(existing_pid) or is_pgrp_alive(existing_pid)
            ):
                time.sleep(0.25)
            if not is_pid_alive(existing_pid) and not is_pgrp_alive(existing_pid):
                break
        # Give Linux kernel brief time to complete exit_mmap reclamation of ~90 GiB host RAM / VRAM.
        time.sleep(1.0)
        print(f"[remote_agent] Retired previous experiment PID/PGID={existing_pid}", flush=True)

    done_flag.unlink(missing_ok=True)
    offset_path.unlink(missing_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_dir / "src")
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "voxglue.experiment",
        "--spec",
        str(spec_path),
        "--repo-dir",
        str(repo_dir),
    ]
    with log_path.open("ab") as log_fh:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
            cwd=str(repo_dir),
            env=env,
        )
    pid_path.write_text(str(proc.pid), encoding="utf-8")
    print(f"[remote_agent] Spawned detached experiment PID={proc.pid}", flush=True)
    return 0


def cmd_reassemble(args: argparse.Namespace) -> int:
    dst = Path(args.dst)
    parts = [Path(p) for p in args.parts]
    digest = reassemble_chunks(
        dst=dst,
        part_paths=parts,
        expected_size=int(args.expected_size),
        expected_sha256=str(args.expected_sha256),
    )
    print(
        f"REASSEMBLED_OK {dst} bytes={int(args.expected_size)} sha256={digest[:12]}",
        flush=True,
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VoxGlue remote Colab VM agent")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_probe = sub.add_parser("probe", help="Tail detached training log and report GPU telemetry")
    p_probe.add_argument("--phase-label", type=str, required=True)
    p_probe.add_argument("--log-path", type=str, required=True)
    p_probe.add_argument("--offset-path", type=str, required=True)
    p_probe.add_argument("--pid-path", type=str, required=True)
    p_probe.add_argument("--done-flag", type=str, required=True)
    p_probe.add_argument("--drive-log-path", type=str, default=None)
    p_probe.add_argument(
        "--drive-shards-dir",
        type=str,
        default="/content/drive/MyDrive/VoxGlue/corpus_v3/shards",
    )
    p_probe.add_argument("--local-shards-dir", type=str, default="/content/corpus_v3/shards")
    p_probe.add_argument("--ticks", type=int, default=24)
    p_probe.add_argument("--interval-sec", type=float, default=25.0)
    p_probe.set_defaults(func=cmd_probe)

    p_launch = sub.add_parser("launch", help="Verify deps and spawn detached voxglue.experiment")
    p_launch.add_argument("--spec", type=str, required=True)
    p_launch.add_argument("--repo-dir", type=str, default="/content/voxglue")
    p_launch.add_argument("--log-path", type=str, required=True)
    p_launch.add_argument("--pid-path", type=str, required=True)
    p_launch.add_argument("--offset-path", type=str, required=True)
    p_launch.add_argument("--done-flag", type=str, required=True)
    p_launch.set_defaults(func=cmd_launch)

    p_re = sub.add_parser("reassemble", help="Verify and reassemble chunked upload files")
    p_re.add_argument("--dst", type=str, required=True)
    p_re.add_argument("--expected-size", type=int, required=True)
    p_re.add_argument("--expected-sha256", type=str, required=True)
    p_re.add_argument("--parts", nargs="+", required=True)
    p_re.set_defaults(func=cmd_reassemble)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    rc = int(args.func(args))
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
