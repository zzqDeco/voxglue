# SPDX-License-Identifier: Apache-2.0
"""Host-side Colab operations CLI (`voxglue-colab`) for packaging, deploying, and watching training.

Zero hardcoded user/conversation paths, zero AppleScript UI automation, and zero large
inline raw-string Python scripts: remote probing, launching, and chunk reassembly are
delegated to `python3 -m voxglue.remote_agent`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from voxglue.experiment import ExperimentSpec

DEFAULT_REMOTE_REPO_DIR = "/content/voxglue"
DEFAULT_REMOTE_SRC_TAR = "content/voxglue-src.tar.gz"

_PACK_INCLUDE_FILES: tuple[str, ...] = ("pyproject.toml", "README.md")
_PACK_INCLUDE_DIRS: tuple[str, ...] = ("configs", "src", "tests")
_EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".git",
        ".runtime",
        ".mypy_cache",
        ".ruff_cache",
        ".venv",
    }
)


def resolve_colab_bin(colab_bin: str | None = None) -> str:
    """Resolves the `colab` CLI executable path from flag, env, PATH, or `~/.local/bin/colab`."""
    if colab_bin:
        return colab_bin
    env_bin = os.environ.get("COLAB_BIN")
    if env_bin:
        return env_bin
    found = shutil.which("colab")
    if found:
        return found
    return str(Path.home() / ".local" / "bin" / "colab")


def _default_repo_dir() -> Path:
    return Path(__file__).resolve().parents[2]


def _should_exclude_path(rel_path: Path) -> bool:
    for part in rel_path.parts:
        if part in _EXCLUDED_DIR_NAMES or part.startswith("._"):
            return True
    if rel_path.suffix in {".pyc", ".pyo"}:
        return True
    return False


def pack_source_archive(repo_dir: Path, out_tar_gz: Path) -> dict[str, Any]:
    """Creates a deterministic gzip tarball of the VoxGlue repository source tree."""
    root = repo_dir.resolve()
    files: list[Path] = []

    for fname in _PACK_INCLUDE_FILES:
        fpath = root / fname
        if fpath.is_file():
            files.append(fpath)

    for dname in _PACK_INCLUDE_DIRS:
        dpath = root / dname
        if not dpath.is_dir():
            continue
        for item in sorted(dpath.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(root)
            if _should_exclude_path(rel):
                continue
            files.append(item)

    files.sort(key=lambda p: p.relative_to(root).as_posix())
    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_tar_gz.with_suffix(out_tar_gz.suffix + ".tmp")

    with tmp_path.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh:
            with tarfile.open(fileobj=gz_fh, mode="w") as tf:
                for fpath in files:
                    rel_posix = fpath.relative_to(root).as_posix()
                    info = tf.gettarinfo(str(fpath), arcname=rel_posix)
                    info.mtime = 0
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    info.mode = 0o755 if (info.mode & 0o111) else 0o644
                    with fpath.open("rb") as src_fh:
                        tf.addfile(info, src_fh)

    tmp_path.replace(out_tar_gz)
    sha256 = hashlib.sha256(out_tar_gz.read_bytes()).hexdigest()
    return {
        "path": out_tar_gz,
        "size_bytes": out_tar_gz.stat().st_size,
        "sha256": sha256,
        "file_count": len(files),
    }


def build_mirror_plan(
    spec: ExperimentSpec,
    mirror_dir: Path,
    *,
    include_reports: bool,
) -> list[tuple[list[str], Path]]:
    """Builds `(remote_candidate_paths, local_destination)` pairs for periodic mirroring."""
    ckpt_root = mirror_dir / "ckpt_mirror"
    eval_root = mirror_dir / "eval"
    targets: list[tuple[list[str], Path]] = []

    for stage in spec.stages:
        rname = stage.name
        targets.extend(
            [
                (
                    [f"content/work_{rname}/latest.pt", f"content/local_runs/{rname}/latest.pt"],
                    ckpt_root / rname / "latest.pt",
                ),
                (
                    [f"content/work_{rname}/best.pt", f"content/local_runs/{rname}/best.pt"],
                    ckpt_root / rname / "best.pt",
                ),
                (
                    [f"content/work_{rname}/best_stage1.pt", f"content/local_runs/{rname}/best_stage1.pt"],
                    ckpt_root / rname / "best_stage1.pt",
                ),
                (
                    [f"content/local_runs/{rname}/history.json"],
                    ckpt_root / rname / "history.json",
                ),
            ]
        )

    if include_reports:
        for ext in ("json", "md"):
            fname = f"{spec.report_prefix}.{ext}"
            targets.append(
                (
                    [f"content/{fname}", f"content/drive/MyDrive/VoxGlue/runs/{fname}"],
                    eval_root / fname,
                )
            )
    return targets


def _remote_spec_paths(spec: ExperimentSpec) -> dict[str, str]:
    prefix = spec.remote_prefix
    return {
        "log_path": f"/content/{prefix}.log",
        "offset_path": f"/content/{prefix}.offset",
        "pid_path": f"/content/{prefix}.pid",
        "done_flag": spec.done_flag,
        "drive_log_path": f"/content/drive/MyDrive/VoxGlue/runs/{spec.experiment_id}_pipeline.log",
    }


def _build_remote_agent_call(argv: list[str], remote_repo_dir: str) -> str:
    """Builds an in-process kernel snippet invoking `voxglue.remote_agent.main(argv)` over IOPub."""
    return (
        "import importlib, sys\n"
        f"src_dir = {f'{remote_repo_dir}/src'!r}\n"
        "if src_dir not in sys.path:\n"
        "    sys.path.insert(0, src_dir)\n"
        "import voxglue.remote_agent as _ra\n"
        "importlib.reload(_ra)\n"
        f"_ra.main({argv!r})\n"
    )


def build_remote_probe_invocation(
    spec: ExperimentSpec,
    *,
    remote_repo_dir: str = DEFAULT_REMOTE_REPO_DIR,
    ticks: int = 24,
    interval_sec: int = 25,
) -> str:
    """Returns a concise `colab exec` bootstrap calling `voxglue.remote_agent.main(['probe', ...])`."""
    rp = _remote_spec_paths(spec)
    argv = [
        "probe",
        "--phase-label",
        spec.experiment_id,
        "--log-path",
        rp["log_path"],
        "--offset-path",
        rp["offset_path"],
        "--pid-path",
        rp["pid_path"],
        "--done-flag",
        rp["done_flag"],
        "--drive-log-path",
        rp["drive_log_path"],
        "--ticks",
        str(ticks),
        "--interval-sec",
        str(interval_sec),
    ]
    return _build_remote_agent_call(argv, remote_repo_dir)


def _make_logger(log_path: Path | None) -> Callable[[str], None]:
    def _emit(msg: str) -> None:
        ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}\n"
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        sys.stdout.write(line)
        sys.stdout.flush()

    return _emit


def _kill_proc_group(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def colab_download_file(
    colab_bin: str,
    session: str,
    remote_rel: str,
    local_dst: Path,
    *,
    timeout: int = 180,
) -> bool:
    local_dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = local_dst.with_suffix(local_dst.suffix + ".tmp")
    tmp_p.unlink(missing_ok=True)
    try:
        res = subprocess.run(
            [colab_bin, "download", "-s", session, remote_rel, str(tmp_p)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if res.returncode == 0 and tmp_p.is_file() and tmp_p.stat().st_size > 20:
            tmp_p.replace(local_dst)
            return True
    except Exception:
        pass
    tmp_p.unlink(missing_ok=True)
    return False


def colab_upload_file(
    colab_bin: str,
    session: str,
    local_src: Path,
    remote_rel: str,
    *,
    timeout: int = 300,
    logger: Callable[[str], None] = print,
) -> bool:
    if not local_src.is_file():
        return False
    for attempt in range(1, 4):
        try:
            res = subprocess.run(
                [colab_bin, "upload", "-s", session, str(local_src), remote_rel],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if res.returncode == 0:
                return True
            logger(
                f"[upload] attempt {attempt} failed for {remote_rel}: "
                f"{(res.stderr or res.stdout).strip()[:160]}"
            )
        except Exception as exc:
            logger(f"[upload] exception attempt {attempt} for {remote_rel}: {exc}")
        time.sleep(5 * attempt)
    return False


def colab_upload_chunked(
    colab_bin: str,
    session: str,
    local_src: Path,
    remote_rel: str,
    *,
    chunk_mb: int = 10,
    remote_repo_dir: str = DEFAULT_REMOTE_REPO_DIR,
    use_remote_agent: bool = True,
    logger: Callable[[str], None] = print,
) -> bool:
    """Uploads `<= chunk_mb` files directly, or splits larger files into SHA-256 verified chunks."""
    if not local_src.is_file():
        return False
    total_size = local_src.stat().st_size
    chunk_bytes = chunk_mb * 1024 * 1024
    if total_size <= chunk_bytes:
        return colab_upload_file(colab_bin, session, local_src, remote_rel, timeout=180, logger=logger)

    expected_sha = hashlib.sha256(local_src.read_bytes()).hexdigest()
    n_chunks = (total_size + chunk_bytes - 1) // chunk_bytes
    env = os.environ.copy()
    env["COLAB_CLI_REQUEST_TIMEOUT"] = "180"
    remote_abs = remote_rel if remote_rel.startswith("/") else f"/{remote_rel}"
    part_abs_paths: list[str] = []

    logger(
        f"[upload-chunked] {local_src.name} ({total_size / (1024 * 1024):.1f} MiB) "
        f"-> {n_chunks} x {chunk_mb} MiB chunks -> {remote_abs}"
    )
    with tempfile.TemporaryDirectory(prefix="voxglue_chunks_") as tmp_dir:
        chunk_dir = Path(tmp_dir)
        with local_src.open("rb") as fh:
            for idx in range(n_chunks):
                blob = fh.read(chunk_bytes)
                part_local = chunk_dir / f"{local_src.name}.p{idx:03d}"
                part_local.write_bytes(blob)
                part_rel = f"{remote_rel}.p{idx:03d}"
                ok = False
                for attempt in range(1, 5):
                    try:
                        res = subprocess.run(
                            [colab_bin, "upload", "-s", session, str(part_local), part_rel],
                            capture_output=True,
                            text=True,
                            env=env,
                            timeout=180,
                            check=False,
                        )
                        if res.returncode == 0:
                            ok = True
                            break
                        logger(
                            f"[upload-chunked] {local_src.name} part {idx + 1}/{n_chunks} "
                            f"try {attempt} failed: {(res.stderr or res.stdout).strip()[:140]}"
                        )
                    except Exception as exc:
                        logger(
                            f"[upload-chunked] {local_src.name} part {idx + 1}/{n_chunks} "
                            f"try {attempt} exc: {exc}"
                        )
                    time.sleep(3 * attempt)
                part_local.unlink(missing_ok=True)
                if not ok:
                    logger(f"[upload-chunked] FAILED uploading {local_src.name} at part {idx + 1}/{n_chunks}")
                    return False
                part_abs_paths.append(part_rel if part_rel.startswith("/") else f"/{part_rel}")

    if use_remote_agent:
        argv = [
            "reassemble",
            "--dst",
            remote_abs,
            "--expected-size",
            str(total_size),
            "--expected-sha256",
            expected_sha,
            "--parts",
            *part_abs_paths,
        ]
        reassemble_snippet = _build_remote_agent_call(argv, remote_repo_dir)
    else:
        reassemble_snippet = (
            "import hashlib\n"
            "from pathlib import Path\n"
            f"dst = Path({remote_abs!r})\n"
            "dst.parent.mkdir(parents=True, exist_ok=True)\n"
            "tmp = dst.with_suffix(dst.suffix + '.tmp')\n"
            "h = hashlib.sha256()\n"
            "n = 0\n"
            "with tmp.open('wb') as out:\n"
            f"    for p in {[str(p) for p in part_abs_paths]!r}:\n"
            "        pp = Path(p); b = pp.read_bytes(); out.write(b); h.update(b); n += len(b); pp.unlink(missing_ok=True)\n"
            f"assert n == {total_size} and h.hexdigest() == {expected_sha!r}\n"
            "tmp.replace(dst)\n"
            "print(f'REASSEMBLED_OK {dst} bytes={n} sha256={h.hexdigest()[:12]}', flush=True)\n"
        )

    res_ra = subprocess.run(
        [colab_bin, "exec", "--timeout", "120", "-s", session],
        input=reassemble_snippet,
        capture_output=True,
        text=True,
        check=False,
    )
    out = ((res_ra.stdout or "") + (res_ra.stderr or "")).strip()
    if res_ra.returncode != 0 or "REASSEMBLED_OK" not in out:
        logger(f"[upload-chunked] reassembly FAILED for {remote_abs}: {out[-240:]}")
        return False
    logger(f"[upload-chunked] {out.splitlines()[-1]}")
    return True


def sync_code_to_remote(
    colab_bin: str,
    session: str,
    repo_dir: Path,
    *,
    remote_repo_dir: str = DEFAULT_REMOTE_REPO_DIR,
    logger: Callable[[str], None] = print,
) -> bool:
    """Packs `repo_dir`, uploads the archive, and extracts it onto `remote_repo_dir`."""
    with tempfile.TemporaryDirectory(prefix="voxglue_pack_") as tmp_dir:
        tar_path = Path(tmp_dir) / "voxglue-src.tar.gz"
        meta = pack_source_archive(repo_dir, tar_path)
        logger(
            f"[sync-code] packed {meta['file_count']} files "
            f"({meta['size_bytes'] // 1024} KiB, sha256={meta['sha256'][:12]})"
        )
        ok = colab_upload_chunked(
            colab_bin,
            session,
            tar_path,
            DEFAULT_REMOTE_SRC_TAR,
            remote_repo_dir=remote_repo_dir,
            use_remote_agent=False,
            logger=logger,
        )
        if not ok:
            logger("[sync-code] failed to upload source archive")
            return False

    extract_snippet = (
        "import sys, tarfile\n"
        "from pathlib import Path\n"
        f"dst = Path({remote_repo_dir!r})\n"
        "dst.mkdir(parents=True, exist_ok=True)\n"
        f"with tarfile.open('/{DEFAULT_REMOTE_SRC_TAR}', 'r:gz') as tf:\n"
        "    if sys.version_info >= (3, 12):\n"
        "        tf.extractall(dst, filter='data')\n"
        "    else:\n"
        "        tf.extractall(dst)\n"
        "print(f'SYNC_CODE_OK {dst}', flush=True)\n"
    )
    res = subprocess.run(
        [colab_bin, "exec", "--timeout", "120", "-s", session],
        input=extract_snippet,
        capture_output=True,
        text=True,
        check=False,
    )
    out = ((res.stdout or "") + (res.stderr or "")).strip()
    if res.returncode != 0 or "SYNC_CODE_OK" not in out:
        logger(f"[sync-code] remote extract FAILED: {out[-240:]}")
        return False
    ok_line = next((ln for ln in reversed(out.splitlines()) if "SYNC_CODE_OK" in ln), out.splitlines()[-1])
    logger(f"[sync-code] {ok_line}")
    return True


def _verify_session_really_gone(
    colab_bin: str,
    session: str,
    logger: Callable[[str], None],
) -> bool:
    try:
        res = subprocess.run(
            [colab_bin, "sessions"],
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        out = (res.stdout or "") + "\n" + (res.stderr or "")
        if f"[{session}]" in out:
            logger(f"[keepalive] session '{session}' still listed by `colab sessions`; treating as transient.")
            return False
        logger(f"[keepalive] confirmed session '{session}' absent from server (`colab sessions`).")
        return True
    except Exception as exc:
        logger(f"[keepalive] `colab sessions` check failed ({exc}); assuming session lost.")
        return True


def _run_gdrive_with_backoff(
    args: list[str],
    *,
    timeout: int = 300,
    max_attempts: int = 6,
    logger: Callable[[str], None] = print,
) -> subprocess.CompletedProcess[str]:
    last_res: subprocess.CompletedProcess[str] | None = None
    for attempt in range(1, max_attempts + 1):
        res = subprocess.run(
            ["gdrive", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        last_res = res
        if res.returncode == 0:
            return res
        err_txt = (res.stderr or "") + (res.stdout or "")
        if "rateLimitExceeded" in err_txt or "403" in err_txt or "429" in err_txt:
            wait_s = min(90, 15 * attempt)
            logger(f"[deploy] gdrive rate-limited (attempt {attempt}/{max_attempts}); sleeping {wait_s}s...")
            time.sleep(wait_s)
            continue
        return res
    assert last_res is not None
    return last_res


def _stage_corpus_via_gdrive(
    colab_bin: str,
    session: str,
    drive_shards_folder_id: str,
    drive_val_file_id: str,
    logger: Callable[[str], None],
) -> bool:
    logger("[deploy] staging corpus via gdrive readonly -> colab upload...")
    with tempfile.TemporaryDirectory(prefix="voxglue_shards_") as tmp_dir:
        stage_tmp = Path(tmp_dir)
        val_tmp = stage_tmp / "val_gold_musdb18hq.pt"
        r_val = _run_gdrive_with_backoff(
            ["readonly", "download", drive_val_file_id, "--out", str(val_tmp)],
            timeout=600,
            logger=logger,
        )
        if r_val.returncode != 0 or not colab_upload_file(
            colab_bin,
            session,
            val_tmp,
            "content/corpus_v3/val_gold_musdb18hq.pt",
            timeout=600,
            logger=logger,
        ):
            logger("[deploy] failed to stage val_gold_musdb18hq.pt")
            return False
        val_tmp.unlink(missing_ok=True)

        r_ls = _run_gdrive_with_backoff(
            ["readonly", "ls", drive_shards_folder_id, "--max", "300"],
            timeout=120,
            logger=logger,
        )
        if r_ls.returncode != 0:
            logger(f"[deploy] failed to list Drive shards folder: {(r_ls.stderr or r_ls.stdout)[-200:]}")
            return False

        shard_entries: list[tuple[str, str]] = []
        for ln in (r_ls.stdout or "").splitlines():
            m = re.match(r"^\s*([A-Za-z0-9_-]{15,})\s+(shard_\d+\.pt)\b", ln)
            if m:
                shard_entries.append((m.group(1), m.group(2)))
        shard_entries.sort(key=lambda pair: pair[1])
        logger(f"[deploy] relaying {len(shard_entries)} corpus shards...")

        for idx, (fid, sname) in enumerate(shard_entries, start=1):
            tmp_s = stage_tmp / sname
            r_dl = _run_gdrive_with_backoff(
                ["readonly", "download", fid, "--out", str(tmp_s)],
                timeout=600,
                logger=logger,
            )
            ok = r_dl.returncode == 0 and colab_upload_file(
                colab_bin,
                session,
                tmp_s,
                f"content/corpus_v3/shards/{sname}",
                timeout=600,
                logger=logger,
            )
            tmp_s.unlink(missing_ok=True)
            if not ok:
                logger(f"[deploy] WARNING: failed staging {sname} ({idx}/{len(shard_entries)})")
            elif idx % 15 == 0 or idx == len(shard_entries):
                logger(f"[deploy] staged {idx}/{len(shard_entries)} shards")
    return True


def _resolve_remote_spec_path(spec_path: Path, repo_dir: Path, remote_repo_dir: str) -> str:
    try:
        rel = spec_path.resolve().relative_to(repo_dir.resolve()).as_posix()
        return f"{remote_repo_dir.rstrip('/')}/{rel}"
    except ValueError:
        return f"{remote_repo_dir.rstrip('/')}/configs/experiments/{spec_path.name}"


def deploy_experiment(
    colab_bin: str,
    session: str,
    spec: ExperimentSpec,
    spec_path: Path,
    repo_dir: Path,
    *,
    mirror_dir: Path | None = None,
    remote_repo_dir: str = DEFAULT_REMOTE_REPO_DIR,
    drive_shards_folder_id: str | None = None,
    drive_val_file_id: str | None = None,
    logger: Callable[[str], None] = print,
) -> bool:
    """Syncs code, restores mirrored checkpoints, verifies corpus, and launches detached experiment."""
    logger(f"[deploy] Preparing remote VM for {spec.experiment_id} ({spec.title})...")
    stage_dirs = [remote_repo_dir, "/content/corpus_v3/shards"]
    for stage in spec.stages:
        stage_dirs.append(f"/content/work_{stage.name}")
        stage_dirs.append(f"/content/local_runs/{stage.name}")

    prep_snippet = (
        "from pathlib import Path\n"
        f"for d in {stage_dirs!r}:\n"
        "    Path(d).mkdir(parents=True, exist_ok=True)\n"
        "drive_n = len(list(Path('/content/drive/MyDrive/VoxGlue/corpus_v3/shards').glob('shard_*.pt'))) "
        "if Path('/content/drive/MyDrive/VoxGlue/corpus_v3/shards').is_dir() else 0\n"
        "local_n = len(list(Path('/content/corpus_v3/shards').glob('shard_*.pt'))) "
        "if Path('/content/corpus_v3/shards').is_dir() else 0\n"
        "print(f'[deploy] remote dirs ready drive_shards={drive_n} local_shards={local_n}', flush=True)\n"
    )
    res_prep = subprocess.run(
        [colab_bin, "exec", "--timeout", "90", "-s", session],
        input=prep_snippet,
        capture_output=True,
        text=True,
        check=False,
    )
    if res_prep.returncode != 0:
        logger(f"[deploy] remote dir prep failed: {(res_prep.stderr or res_prep.stdout)[-200:]}")
        return False
    prep_out = res_prep.stdout or ""
    logger(prep_out.strip())
    shards_ready = ("drive_shards=149" in prep_out) or ("local_shards=149" in prep_out)

    if not sync_code_to_remote(
        colab_bin,
        session,
        repo_dir,
        remote_repo_dir=remote_repo_dir,
        logger=logger,
    ):
        return False

    if mirror_dir is not None:
        ckpt_root = mirror_dir / "ckpt_mirror"
        for stage in spec.stages:
            for fname in ("latest.pt", "best.pt", "best_stage1.pt"):
                local_ck = ckpt_root / stage.name / fname
                if local_ck.is_file() and local_ck.stat().st_size > 10_000_000:
                    if not colab_upload_chunked(
                        colab_bin,
                        session,
                        local_ck,
                        f"content/work_{stage.name}/{fname}",
                        remote_repo_dir=remote_repo_dir,
                        use_remote_agent=True,
                        logger=logger,
                    ):
                        logger(f"[deploy] failed restoring checkpoint {stage.name}/{fname}")
                        return False
                    logger(f"[deploy] restored checkpoint {stage.name}/{fname} onto VM")

        for stage in spec.stages:
            if not stage.init_weights_candidates:
                continue
            cand_list = list(stage.init_weights_candidates)
            check_snip = (
                "from pathlib import Path\n"
                f"cands = {cand_list!r}\n"
                "found = next((c for c in cands if Path(c).is_file()), '')\n"
                "print(f'INIT_CAND_FOUND={found}', flush=True)\n"
            )
            r_chk = subprocess.run(
                [colab_bin, "exec", "--timeout", "60", "-s", session],
                input=check_snip,
                capture_output=True,
                text=True,
                check=False,
            )
            out_chk = (r_chk.stdout or "") + "\n" + (r_chk.stderr or "")
            if any(ln.startswith("INIT_CAND_FOUND=/") for ln in out_chk.splitlines()):
                continue
            for cand in cand_list:
                m_src = re.match(r"^/content/(?:work_|local_runs/)([^/]+)/([^/]+\.pt)$", cand)
                if not m_src:
                    continue
                src_stage, fname = m_src.group(1), m_src.group(2)
                local_init = ckpt_root / src_stage / fname
                if local_init.is_file() and local_init.stat().st_size > 10_000_000:
                    if not colab_upload_chunked(
                        colab_bin,
                        session,
                        local_init,
                        cand.lstrip("/"),
                        remote_repo_dir=remote_repo_dir,
                        use_remote_agent=True,
                        logger=logger,
                    ):
                        logger(f"[deploy] failed staging init checkpoint {src_stage}/{fname} -> {cand}")
                        return False
                    logger(f"[deploy] staged init checkpoint {src_stage}/{fname} -> {cand}")
                    break

    if not shards_ready:
        if drive_shards_folder_id and drive_val_file_id:
            if not _stage_corpus_via_gdrive(
                colab_bin,
                session,
                drive_shards_folder_id,
                drive_val_file_id,
                logger,
            ):
                return False
        else:
            logger("[deploy] WARNING: neither Drive nor local VM has 149 shards; relying on existing corpus.")

    rp = _remote_spec_paths(spec)
    remote_spec = _resolve_remote_spec_path(spec_path, repo_dir, remote_repo_dir)
    launch_argv = [
        "launch",
        "--spec",
        remote_spec,
        "--repo-dir",
        remote_repo_dir,
        "--log-path",
        rp["log_path"],
        "--pid-path",
        rp["pid_path"],
        "--offset-path",
        rp["offset_path"],
        "--done-flag",
        rp["done_flag"],
    ]
    launch_snippet = _build_remote_agent_call(launch_argv, remote_repo_dir)
    res_launch = subprocess.run(
        [colab_bin, "exec", "--timeout", "180", "-s", session],
        input=launch_snippet,
        capture_output=True,
        text=True,
        check=False,
    )
    logger(
        f"[deploy] launch rc={res_launch.returncode}: "
        f"{(res_launch.stdout or res_launch.stderr).strip()[-240:]}"
    )
    return res_launch.returncode == 0


def mirror_remote_artifacts(
    colab_bin: str,
    session: str,
    spec: ExperimentSpec,
    mirror_dir: Path,
    *,
    include_reports: bool,
    logger: Callable[[str], None] = print,
) -> list[str]:
    """Pulls checkpoints, histories, and (when done) benchmark reports into `mirror_dir`."""
    pulled: list[str] = []
    for remote_cands, local_dst in build_mirror_plan(spec, mirror_dir, include_reports=include_reports):
        for rcand in remote_cands:
            if colab_download_file(colab_bin, session, rcand, local_dst):
                sz = local_dst.stat().st_size
                sz_lbl = f"{sz // 1048576}MB" if sz >= 1048576 else f"{sz // 1024}KB"
                pulled.append(f"{local_dst.parent.name}/{local_dst.name}({sz_lbl})")
                break
    if pulled:
        logger(f"[mirror] synced locally via colab-cli: {', '.join(pulled)}")
    return pulled


def _run_probe_cycle(
    colab_bin: str,
    session: str,
    spec: ExperimentSpec,
    cycle: int,
    *,
    remote_repo_dir: str,
    ticks: int,
    interval_sec: int,
    logger: Callable[[str], None],
) -> tuple[bool, bool, bool, int]:
    """Runs one `colab exec` probe window; returns `(saw_all_done, need_launch, session_gone, rc)`."""
    logger(f"--- cycle {cycle} start ({spec.experiment_id}) ---")
    proc = subprocess.Popen(
        [colab_bin, "exec", "--timeout", "120", "-s", session],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        proc.stdin.write(
            build_remote_probe_invocation(
                spec,
                remote_repo_dir=remote_repo_dir,
                ticks=ticks,
                interval_sec=interval_sec,
            )
        )
        proc.stdin.close()
    except BrokenPipeError:
        pass

    line_q: queue.Queue[str | None] = queue.Queue()

    def _reader() -> None:
        try:
            for raw in proc.stdout:
                line_q.put(raw.rstrip("\n"))
        finally:
            line_q.put(None)

    threading.Thread(target=_reader, daemon=True).start()

    saw_all_done = False
    need_launch = False
    session_gone = False
    conn_lost = False
    hard_deadline = max(120.0, float(ticks * interval_sec) + 50.0)
    deadline = time.monotonic() + hard_deadline
    silence_limit = max(90.0, float(interval_sec) * 4.4)

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            logger(f"cycle {cycle} reached {hard_deadline:.0f}s hard deadline; recycling colab exec")
            _kill_proc_group(proc)
            return saw_all_done, need_launch, session_gone, 124
        try:
            item = line_q.get(timeout=min(silence_limit, remaining))
        except queue.Empty:
            logger(f"cycle {cycle} silent for {silence_limit:.0f}s; force-killing hung colab exec")
            _kill_proc_group(proc)
            return saw_all_done, need_launch, session_gone, 125

        if item is None:
            break
        if item:
            logger(item)
        if (
            "[keepalive:all_done_flag]" in item
            or "[keepalive:all_done_60ep_flag]" in item
            or "all_done=True" in item
        ):
            saw_all_done = True
        if "[keepalive:need_launch]" in item or "[keepalive:need_60ep_launch]" in item:
            need_launch = True
        if (
            f"Session '{session}' not found" in item
            or "No active sessions" in item
            or "appears to be lost (404/401)" in item
        ):
            session_gone = True
            break
        if "RuntimeError: Connection was lost." in item or "Kernel died before" in item:
            conn_lost = True
            logger(f"cycle {cycle} saw disconnect; force-killing colab exec for immediate reconnect")
            time.sleep(1.0)
            _kill_proc_group(proc)
            return saw_all_done, need_launch, session_gone, 1

    try:
        rc = proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        _kill_proc_group(proc)
        rc = 1 if conn_lost else 0
    return saw_all_done, need_launch, session_gone, rc


def _is_local_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def retire_local_pid_tree(pid: int | None, logger: Callable[[str], None] = print) -> None:
    """Gracefully retires a local upstream watcher process and its children before taking over."""
    if pid is None or pid <= 0:
        return
    if not _is_local_pid_alive(pid):
        logger(f"[handoff] upstream watcher pid={pid} already exited.")
        return
    logger(f"[handoff] retiring completed upstream watcher pid={pid} and children...")
    subprocess.run(["pkill", "-TERM", "-P", str(pid)], capture_output=True, check=False)
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
    for _ in range(10):
        if not _is_local_pid_alive(pid):
            logger(f"[handoff] upstream watcher pid={pid} exited cleanly.")
            return
        time.sleep(0.5)
    subprocess.run(["pkill", "-KILL", "-P", str(pid)], capture_output=True, check=False)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    logger(f"[handoff] forced termination of upstream watcher pid={pid}.")


def wait_for_local_files(
    wait_files: list[Path],
    *,
    poll_sec: float = 30.0,
    upstream_pid: int | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    pid_alive_fn: Callable[[int], bool] = _is_local_pid_alive,
    logger: Callable[[str], None] = print,
) -> bool:
    """Passively waits for all `wait_files` to exist (> 16 bytes) locally with zero Colab calls."""
    poll = 0
    while True:
        poll += 1
        missing = [p for p in wait_files if not (p.is_file() and p.stat().st_size > 16)]
        if not missing:
            logger(f"[queue] upstream wait satisfied ({len(wait_files)} files ready)!")
            return True
        if poll == 1 or poll % 20 == 0:
            up_str = (
                f"upstream_pid={upstream_pid} alive={pid_alive_fn(upstream_pid)}"
                if upstream_pid is not None
                else "upstream_pid=none"
            )
            logger(
                f"[queue] passive wait poll={poll} (zero colab calls); {up_str} "
                f"waiting_for={[p.name for p in missing]}"
            )
        sleep_fn(poll_sec)


def watch_experiment(
    colab_bin: str,
    session: str,
    spec: ExperimentSpec,
    spec_path: Path,
    repo_dir: Path,
    mirror_dir: Path,
    *,
    log_path: Path | None = None,
    remote_repo_dir: str = DEFAULT_REMOTE_REPO_DIR,
    sync_code_on_start: bool = False,
    ticks: int = 24,
    interval_sec: int = 25,
    drive_shards_folder_id: str | None = None,
    drive_val_file_id: str | None = None,
    exit_on_complete: bool = False,
) -> int:
    """Runs the hardened keepalive, auto-deploy, and local artifact mirror loop."""
    eff_log_path = log_path if log_path is not None else (mirror_dir / "colab_keepalive.log")
    logger = _make_logger(eff_log_path)

    all_done_latched = (mirror_dir / "eval" / f"{spec.report_prefix}.json").is_file()
    logger(
        f"voxglue.colab_ops watch started for session='{session}' "
        f"experiment='{spec.experiment_id}' (all_done_init={all_done_latched})"
    )

    if sync_code_on_start:
        if not sync_code_to_remote(
            colab_bin,
            session,
            repo_dir,
            remote_repo_dir=remote_repo_dir,
            logger=logger,
        ):
            logger("[watch] WARNING: initial sync-code failed; proceeding to probe loop.")

    consecutive_errors = 0
    cycle = 0
    while True:
        cycle += 1
        saw_all_done, need_launch, session_gone, rc = _run_probe_cycle(
            colab_bin,
            session,
            spec,
            cycle,
            remote_repo_dir=remote_repo_dir,
            ticks=ticks,
            interval_sec=interval_sec,
            logger=logger,
        )
        if saw_all_done:
            all_done_latched = True

        if session_gone and _verify_session_really_gone(colab_bin, session, logger):
            logger(
                f"[keepalive] session '{session}' ended/absent; exiting cleanly "
                "(no AppleScript hunter; re-acquire interactively when needed)."
            )
            return 0

        if rc == 0:
            consecutive_errors = 0
            if need_launch and not all_done_latched:
                deploy_experiment(
                    colab_bin,
                    session,
                    spec,
                    spec_path,
                    repo_dir,
                    mirror_dir=mirror_dir,
                    remote_repo_dir=remote_repo_dir,
                    drive_shards_folder_id=drive_shards_folder_id,
                    drive_val_file_id=drive_val_file_id,
                    logger=logger,
                )
                time.sleep(5)
                continue
            try:
                mirror_remote_artifacts(
                    colab_bin,
                    session,
                    spec,
                    mirror_dir,
                    include_reports=all_done_latched,
                    logger=logger,
                )
            except Exception as exc:
                logger(f"[mirror] non-fatal mirror error: {exc}")
            if (
                exit_on_complete
                and all_done_latched
                and (mirror_dir / "eval" / f"{spec.report_prefix}.json").is_file()
                and (mirror_dir / "eval" / f"{spec.report_prefix}.md").is_file()
            ):
                logger(f"[watch] VOXGLUE_EXPERIMENT_COMPLETE ({spec.experiment_id}); exiting cleanly.")
                return 0
            time.sleep(3)
        else:
            consecutive_errors += 1
            logger(f"cycle {cycle} ended rc={rc} (consecutive_errors={consecutive_errors}); reconnecting...")
            if consecutive_errors >= 4 and _verify_session_really_gone(colab_bin, session, logger):
                logger(
                    f"[keepalive] session '{session}' confirmed gone after repeated disconnects; "
                    "exiting cleanly."
                )
                return 0
            time.sleep(min(30, 5 * consecutive_errors))


def _cmd_pack_source(args: argparse.Namespace) -> int:
    meta = pack_source_archive(Path(args.repo_dir), Path(args.out))
    print(
        f"PACK_OK path={meta['path']} files={meta['file_count']} "
        f"bytes={meta['size_bytes']} sha256={meta['sha256']}",
        flush=True,
    )
    return 0


def _cmd_adopt(args: argparse.Namespace) -> int:
    colab_bin = resolve_colab_bin(args.colab_bin)
    res = subprocess.run([colab_bin, "adopt", "-s", args.session], check=False)
    return int(res.returncode)


def _cmd_sync_code(args: argparse.Namespace) -> int:
    colab_bin = resolve_colab_bin(args.colab_bin)
    ok = sync_code_to_remote(
        colab_bin,
        args.session,
        Path(args.repo_dir),
        remote_repo_dir=args.remote_repo_dir,
    )
    return 0 if ok else 1


def _cmd_deploy(args: argparse.Namespace) -> int:
    colab_bin = resolve_colab_bin(args.colab_bin)
    spec_path = Path(args.spec)
    spec = ExperimentSpec.from_yaml(spec_path)
    ok = deploy_experiment(
        colab_bin,
        args.session,
        spec,
        spec_path,
        Path(args.repo_dir),
        mirror_dir=Path(args.mirror_dir) if args.mirror_dir else None,
        remote_repo_dir=args.remote_repo_dir,
        drive_shards_folder_id=args.drive_shards_folder_id,
        drive_val_file_id=args.drive_val_file_id,
    )
    return 0 if ok else 1


def _cmd_watch(args: argparse.Namespace) -> int:
    colab_bin = resolve_colab_bin(args.colab_bin)
    spec_path = Path(args.spec)
    spec = ExperimentSpec.from_yaml(spec_path)
    return watch_experiment(
        colab_bin,
        args.session,
        spec,
        spec_path,
        Path(args.repo_dir),
        Path(args.mirror_dir),
        log_path=Path(args.log_path) if args.log_path else None,
        remote_repo_dir=args.remote_repo_dir,
        sync_code_on_start=bool(args.sync_code_on_start),
        ticks=int(args.ticks),
        interval_sec=int(args.interval_sec),
        drive_shards_folder_id=args.drive_shards_folder_id,
        drive_val_file_id=args.drive_val_file_id,
        exit_on_complete=bool(args.exit_on_complete),
    )


def _cmd_queue_and_watch(args: argparse.Namespace) -> int:
    colab_bin = resolve_colab_bin(args.colab_bin)
    spec_path = Path(args.spec)
    spec = ExperimentSpec.from_yaml(spec_path)
    mirror_dir = Path(args.mirror_dir)
    eff_log_path = Path(args.log_path) if args.log_path else (mirror_dir / f"colab_{spec.experiment_id}_queue.log")
    logger = _make_logger(eff_log_path)
    wait_files = [Path(p) for p in args.wait_for_file]
    logger(
        f"[queue] started passive queue-and-watch for session='{args.session}' "
        f"experiment='{spec.experiment_id}' wait_files={[str(p) for p in wait_files]}"
    )
    wait_for_local_files(
        wait_files,
        poll_sec=float(args.poll_local_sec),
        upstream_pid=args.upstream_pid,
        logger=logger,
    )
    if float(args.post_ready_grace_sec) > 0:
        logger(f"[handoff] waiting {float(args.post_ready_grace_sec):.0f}s post-ready grace window...")
        time.sleep(float(args.post_ready_grace_sec))
    retire_local_pid_tree(args.retire_local_pid, logger=logger)
    return watch_experiment(
        colab_bin,
        args.session,
        spec,
        spec_path,
        Path(args.repo_dir),
        mirror_dir,
        log_path=eff_log_path,
        remote_repo_dir=args.remote_repo_dir,
        sync_code_on_start=True,
        ticks=int(args.ticks),
        interval_sec=int(args.interval_sec),
        drive_shards_folder_id=args.drive_shards_folder_id,
        drive_val_file_id=args.drive_val_file_id,
        exit_on_complete=bool(args.exit_on_complete),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    default_repo = str(_default_repo_dir())
    parser = argparse.ArgumentParser(description="VoxGlue Colab operations CLI")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_pack = sub.add_parser("pack-source", help="Build deterministic VoxGlue source tarball")
    p_pack.add_argument("--repo-dir", type=str, default=default_repo)
    p_pack.add_argument("--out", type=str, required=True)
    p_pack.set_defaults(func=_cmd_pack_source)

    p_adopt = sub.add_parser("adopt", help="Adopt an active Colab assignment into colab-cli")
    p_adopt.add_argument("--session", type=str, default="voxglue")
    p_adopt.add_argument("--colab-bin", type=str, default=None)
    p_adopt.set_defaults(func=_cmd_adopt)

    p_sync = sub.add_parser("sync-code", help="Upload and extract VoxGlue source onto a Colab VM")
    p_sync.add_argument("--session", type=str, default="voxglue")
    p_sync.add_argument("--repo-dir", type=str, default=default_repo)
    p_sync.add_argument("--remote-repo-dir", type=str, default=DEFAULT_REMOTE_REPO_DIR)
    p_sync.add_argument("--colab-bin", type=str, default=None)
    p_sync.set_defaults(func=_cmd_sync_code)

    p_deploy = sub.add_parser("deploy", help="Sync code, restore checkpoints, and spawn detached experiment")
    p_deploy.add_argument("--session", type=str, default="voxglue")
    p_deploy.add_argument("--spec", type=str, required=True)
    p_deploy.add_argument("--repo-dir", type=str, default=default_repo)
    p_deploy.add_argument("--mirror-dir", type=str, default=None)
    p_deploy.add_argument("--remote-repo-dir", type=str, default=DEFAULT_REMOTE_REPO_DIR)
    p_deploy.add_argument("--drive-shards-folder-id", type=str, default=None)
    p_deploy.add_argument("--drive-val-file-id", type=str, default=None)
    p_deploy.add_argument("--colab-bin", type=str, default=None)
    p_deploy.set_defaults(func=_cmd_deploy)

    p_watch = sub.add_parser("watch", help="Run hardened keepalive, log tailing, and local mirror daemon")
    p_watch.add_argument("--session", type=str, default="voxglue")
    p_watch.add_argument("--spec", type=str, required=True)
    p_watch.add_argument("--mirror-dir", type=str, required=True)
    p_watch.add_argument("--repo-dir", type=str, default=default_repo)
    p_watch.add_argument("--log-path", type=str, default=None)
    p_watch.add_argument("--remote-repo-dir", type=str, default=DEFAULT_REMOTE_REPO_DIR)
    p_watch.add_argument("--sync-code-on-start", action="store_true")
    p_watch.add_argument("--ticks", type=int, default=24)
    p_watch.add_argument("--interval-sec", type=int, default=25)
    p_watch.add_argument("--drive-shards-folder-id", type=str, default=None)
    p_watch.add_argument("--drive-val-file-id", type=str, default=None)
    p_watch.add_argument("--colab-bin", type=str, default=None)
    p_watch.add_argument("--exit-on-complete", action="store_true")
    p_watch.set_defaults(func=_cmd_watch)

    p_queue = sub.add_parser(
        "queue-and-watch",
        help="Passively wait for local upstream benchmark artifacts, then deploy and watch experiment",
    )
    p_queue.add_argument("--session", type=str, default="voxglue")
    p_queue.add_argument("--spec", type=str, required=True)
    p_queue.add_argument("--mirror-dir", type=str, required=True)
    p_queue.add_argument("--repo-dir", type=str, default=default_repo)
    p_queue.add_argument("--log-path", type=str, default=None)
    p_queue.add_argument("--remote-repo-dir", type=str, default=DEFAULT_REMOTE_REPO_DIR)
    p_queue.add_argument("--wait-for-file", action="append", required=True)
    p_queue.add_argument("--poll-local-sec", type=float, default=30.0)
    p_queue.add_argument("--upstream-pid", type=int, default=None)
    p_queue.add_argument("--retire-local-pid", type=int, default=None)
    p_queue.add_argument("--post-ready-grace-sec", type=float, default=15.0)
    p_queue.add_argument("--ticks", type=int, default=24)
    p_queue.add_argument("--interval-sec", type=int, default=25)
    p_queue.add_argument("--drive-shards-folder-id", type=str, default=None)
    p_queue.add_argument("--drive-val-file-id", type=str, default=None)
    p_queue.add_argument("--colab-bin", type=str, default=None)
    p_queue.add_argument("--exit-on-complete", action="store_true")
    p_queue.set_defaults(func=_cmd_queue_and_watch)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    rc = int(args.func(args))
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
