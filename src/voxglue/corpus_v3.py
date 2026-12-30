# SPDX-License-Identifier: Apache-2.0
"""Parallel approval-free open corpus factory (Path 1 + Path 2 -> int16 12s shards) & v3 shard dataset."""

from __future__ import annotations

import ast
import concurrent.futures
import copy
import csv
import ctypes
import gc
import hashlib
import io
import json
import math
import os
import queue
import random
import shutil
import signal
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, Sampler, WeightedRandomSampler

from voxglue.degradation import apply_covariant_varispeed
from voxglue.dfnet3_enhancer import (
    DF3_SAMPLE_RATE,
    DFNet3Enhancer,
    simulate_pre_dfnet3_capture_batch,
)
from voxglue.roformer_separator import ROFORMER_SR, RoFormerVocalSeparator
from voxglue.studio_fx import StudioForwardMixRenderer, build_musdb18_blocklist, is_musdb18_overlap

MUSDB18HQ_ZIP_URL = "https://zenodo.org/api/records/3338373/files/musdb18hq.zip/content"
ALBUMDB_MASTERS_URL = "https://zenodo.org/api/records/19683001/files/masters_stereo.zip/content"
ALBUMDB_STEMS_URL = "https://zenodo.org/api/records/19683001/files/stems_mixed.zip/content"
JAMENDO_TRAIN_TSV_URL = "https://huggingface.co/datasets/rkstgr/mtg-jamendo/raw/main/train.tsv"
JAMENDO_TAR_URL_TMPL = "https://huggingface.co/datasets/rkstgr/mtg-jamendo/resolve/main/data/train/{chunk_nr}.tar"
FMA_METADATA_URL = "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip"
FMA_MEDIUM_URL = "https://os.unil.cloud.switch.ch/fma/fma_medium.zip"
RAWSTEMS_BASE_URL = "https://huggingface.co/datasets/yongyizang/RawStems"
RAWSTEMS_TIERS_URL = f"{RAWSTEMS_BASE_URL}/raw/main/metadata/tiers.csv"
RAWSTEMS_ZIPS: tuple[str, ...] = (
    "gold/RawStems_v3_gold_01.zip",
    "gold/RawStems_v3_gold_02.zip",
    "gold/RawStems_v3_gold_03.zip",
    "silver/RawStems_v3_silver_01.zip",
    "silver/RawStems_v3_silver_02.zip",
    "silver/RawStems_v3_silver_03.zip",
    "silver/RawStems_v3_silver_04.zip",
)
GTSINGER_BASE_URL = "https://huggingface.co/datasets/GTSinger/GTSinger/resolve/main"
GTSINGER_LANG_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("Chinese", 0.5625),   # 90 / 160
    ("Japanese", 0.1875),  # 30 / 160
    ("Korean", 0.125),     # 20 / 160
    ("English", 0.125),    # 20 / 160
)

SHARD_SR = 48_000
WINDOW_SEC_TRAIN = 12.0
WINDOW_SAMPLES_TRAIN = int(SHARD_SR * WINDOW_SEC_TRAIN)  # 576,000 samples (2s margin for ±1.5st varispeed)
WINDOW_SAMPLES_VAL = 480_000  # exact 10.0s gold validation chunks


def _float_to_i16(t: torch.Tensor) -> torch.Tensor:
    return (t.float().clamp(-1.0, 1.0) * 32767.0).round().to(torch.int16).contiguous()


def _i16_to_float(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.float32) * (1.0 / 32767.0)


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _atomic_write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def _download_file(url: str, dest: Path, label: str = "") -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[voxglue.corpus] downloading {label or dest.name} <- {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "VoxGlue/0.3.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=4 * 1024 * 1024)
    os.replace(tmp, dest)
    return dest


def _decode_bytes_with_ffmpeg(raw_bytes: bytes, target_sr: int, fmt_hint: str | None = None) -> torch.Tensor | None:
    """Decodes `.opus`, `.mp3`, `.flac`, or `.wav` bytes into stereo float32 `(2, N)` via ffmpeg pipe."""
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error"]
    if fmt_hint:
        cmd += ["-f", fmt_hint]
    cmd += ["-i", "pipe:0", "-ac", "2", "-ar", str(target_sr), "-f", "f32le", "pipe:1"]
    proc = subprocess.run(cmd, input=raw_bytes, capture_output=True, check=False)
    if proc.returncode != 0 or len(proc.stdout) < target_sr * 2 * 4 * 15:
        return None
    arr = np.frombuffer(proc.stdout, dtype=np.float32)
    n_frames = len(arr) // 2
    if n_frames <= 0:
        return None
    return torch.from_numpy(arr[: n_frames * 2].reshape(n_frames, 2).T.copy())


def _read_wav_stereo_48k(path: Path) -> torch.Tensor:
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    t = torch.from_numpy(data.T.copy())
    if t.shape[0] == 1:
        t = t.expand(2, -1).contiguous()
    elif t.shape[0] > 2:
        t = t[:2, :].contiguous()
    if sr != SHARD_SR:
        import torchaudio

        t = torchaudio.functional.resample(t, orig_freq=sr, new_freq=SHARD_SR)
    return t


def select_diverse_active_windows(
    vocal_stereo: torch.Tensor,
    win_samples: int,
    max_windows: int = 6,
    min_rms_dbfs: float = -38.0,
    sr: int = SHARD_SR,
) -> list[int]:
    """Selects up to `max_windows` well-spaced active singing start offsets across a track."""
    n = vocal_stereo.shape[-1]
    if n < win_samples:
        return []
    n_secs = n // sr
    win_secs = max(1, win_samples // sr)
    if n_secs < win_secs:
        return [0]
    v_mono = 0.5 * (vocal_stereo[0, : n_secs * sr] + vocal_stereo[1, : n_secs * sr])
    sec_pow = v_mono.float().view(n_secs, sr).square().mean(dim=-1)
    csum = torch.cat([sec_pow.new_zeros(1), sec_pow.cumsum(dim=0)])
    win_rms = torch.sqrt(((csum[win_secs:] - csum[:-win_secs]) / float(win_secs)).clamp_min(0.0))
    min_rms = 10.0 ** (min_rms_dbfs / 20.0)
    valid_secs = torch.nonzero(win_rms >= min_rms, as_tuple=False).squeeze(-1).tolist()
    if not valid_secs:
        return []

    max_start = n - win_samples
    if len(valid_secs) <= max_windows:
        return [min(max_start, int(s) * sr) for s in valid_secs]

    # Pick evenly spaced active regions across the song (verse, pre-chorus, chorus, bridge, outro)
    picked: list[int] = []
    min_gap_sec = max(win_secs // 2, len(valid_secs) // max_windows)
    for s in valid_secs:
        if not picked or (s - picked[-1]) >= min_gap_sec:
            picked.append(int(s))
            if len(picked) >= max_windows:
                break
    # Top up by highest vocal energy if spacing left fewer than max_windows
    if len(picked) < max_windows:
        ranked = sorted(valid_secs, key=lambda idx: float(win_rms[idx].item()), reverse=True)
        for s in ranked:
            if all(abs(int(s) - p) >= 4 for p in picked):
                picked.append(int(s))
                if len(picked) >= max_windows:
                    break
    return [min(max_start, p * sr) for p in sorted(picked)]


def _pack_window_batch_with_dfnet3(
    track_uid: str,
    v_b: torch.Tensor,
    b_b: torch.Tensor,
    m_b: torch.Tensor,
    *,
    is_true_stem: bool,
    dfnet3: DFNet3Enhancer,
    source_tier: str | None = None,
    raw_dry_b: torch.Tensor | None = None,
    keep_stereo_vocal: bool = True,
) -> list[dict[str, Any]]:
    """Runs batched GPU DFNet3 capture/enhancement on pre-sliced `(W, 2, N)` windows and packs int16 dicts."""
    n_wins = int(v_b.shape[0])
    if n_wins <= 0:
        return []
    dev = dfnet3.device
    v_b = v_b.to(dev, dtype=torch.float32, non_blocking=True)
    b_b = b_b.to(dev, dtype=torch.float32, non_blocking=True)
    m_b = m_b.to(dev, dtype=torch.float32, non_blocking=True)
    v_mono_b = 0.5 * (v_b[:, 0] + v_b[:, 1])
    b_mono_b = 0.5 * (b_b[:, 0] + b_b[:, 1])
    if raw_dry_b is not None:
        raw_dry_b = raw_dry_b.to(dev, dtype=torch.float32, non_blocking=True)
        df3_in_b = raw_dry_b
    else:
        df3_in_b = v_mono_b

    seeds = [
        int(hashlib.sha256(f"df3v3:{track_uid}:{wi}".encode("utf-8")).hexdigest()[:8], 16)
        for wi in range(n_wins)
    ]
    captured_b = simulate_pre_dfnet3_capture_batch(
        df3_in_b, b_mono_b, DF3_SAMPLE_RATE, seeds=seeds, device=dev
    )
    cleaned_b = dfnet3.enhance_batch(captured_b)

    # Quantize to int16 on GPU and perform one compact D2H transfer
    m_i16_cpu = _float_to_i16(m_b).cpu()
    b_i16_cpu = _float_to_i16(b_b).cpu()
    save_stereo = bool(is_true_stem or keep_stereo_vocal)
    vc_i16_cpu = _float_to_i16(v_b if save_stereo else v_mono_b.unsqueeze(1)).cpu()
    vd_i16_cpu = _float_to_i16(cleaned_b).cpu()
    rd_i16_cpu = _float_to_i16(raw_dry_b).cpu() if raw_dry_b is not None else None

    eff_tier = source_tier or ("true_stem" if is_true_stem else ("pseudo_stereo" if save_stereo else "pseudo_mono"))
    windows: list[dict[str, Any]] = []
    for wi in range(n_wins):
        entry: dict[str, Any] = {
            "track_uid": track_uid,
            "is_true_stem": 1 if is_true_stem else 0,
            "source_tier": eff_tier,
            "mix_i16": m_i16_cpu[wi].contiguous(),
            "bgm_i16": b_i16_cpu[wi].contiguous(),
            "voc_clean_i16": vc_i16_cpu[wi].contiguous(),
            "voc_df3_i16": vd_i16_cpu[wi].contiguous(),
        }
        if rd_i16_cpu is not None:
            entry["voc_raw_dry_i16"] = rd_i16_cpu[wi].contiguous()
        windows.append(entry)
    return windows


def extract_song_windows_with_dfnet3(
    track_uid: str,
    voc_48k: torch.Tensor,
    bgm_48k: torch.Tensor,
    mix_48k: torch.Tensor,
    *,
    is_true_stem: bool,
    dfnet3: DFNet3Enhancer,
    win_samples: int = WINDOW_SAMPLES_TRAIN,
    max_windows: int = 6,
    source_tier: str | None = None,
    raw_dry_48k: torch.Tensor | None = None,
    keep_stereo_vocal: bool = True,
) -> list[dict[str, Any]]:
    """Slices active singing windows and runs batched GPU DFNet3 enhancement with zero CPU stalls."""
    n = min(voc_48k.shape[-1], bgm_48k.shape[-1], mix_48k.shape[-1])
    if raw_dry_48k is not None:
        n = min(n, raw_dry_48k.shape[-1])
    voc_48k = voc_48k[:, :n]
    bgm_48k = bgm_48k[:, :n]
    mix_48k = mix_48k[:, :n]
    if raw_dry_48k is not None:
        raw_dry_48k = raw_dry_48k[:n]

    starts = select_diverse_active_windows(voc_48k, win_samples=win_samples, max_windows=max_windows)
    if not starts:
        return []

    dev = dfnet3.device
    v_b = torch.stack([voc_48k[:, st : st + win_samples] for st in starts], dim=0).to(
        dev, dtype=torch.float32, non_blocking=True
    )
    b_b = torch.stack([bgm_48k[:, st : st + win_samples] for st in starts], dim=0).to(
        dev, dtype=torch.float32, non_blocking=True
    )
    m_b = torch.stack([mix_48k[:, st : st + win_samples] for st in starts], dim=0).to(
        dev, dtype=torch.float32, non_blocking=True
    )
    raw_dry_b = (
        torch.stack([raw_dry_48k[st : st + win_samples] for st in starts], dim=0).to(
            dev, dtype=torch.float32, non_blocking=True
        )
        if raw_dry_48k is not None
        else None
    )
    return _pack_window_batch_with_dfnet3(
        track_uid,
        v_b,
        b_b,
        m_b,
        is_true_stem=is_true_stem,
        dfnet3=dfnet3,
        source_tier=source_tier,
        raw_dry_b=raw_dry_b,
        keep_stereo_vocal=keep_stereo_vocal,
    )


@dataclass
class _QueueItem:
    kind: str  # "true_train" | "true_val" | "pseudo_44k" | "rawstems_fx" | "gtsinger_fx"
    track_uid: str
    voc_48k: torch.Tensor | None = None
    bgm_48k: torch.Tensor | None = None
    mix_48k: torch.Tensor | None = None
    mix_44k: torch.Tensor | None = None
    raw_lead_48k: torch.Tensor | None = None
    raw_bv_48k: torch.Tensor | None = None
    raw_inst_groups_48k: dict[str, torch.Tensor] | None = None
    style: str = "pop"


def _produce_albumdb(
    work_dir: Path,
    done_uids: set[str],
    out_q: queue.Queue[_QueueItem | None],
) -> None:
    """Path 1B: AlbumDB (2026) 10 lossless studio multitracks (`vox_*` -> vocals, rest -> bgm)."""
    if sum(1 for u in done_uids if u.startswith("albumdb/")) >= 10:
        print("[voxglue.corpus] Path-1B AlbumDB already complete (10/10 in done_uids); skipping download", flush=True)
        return
    try:
        adb_dir = work_dir / "albumdb"
        masters_zip = _download_file(ALBUMDB_MASTERS_URL, adb_dir / "masters_stereo.zip", "AlbumDB masters")
        stems_zip = _download_file(ALBUMDB_STEMS_URL, adb_dir / "stems_mixed.zip", "AlbumDB stems_mixed")

        masters_dir = adb_dir / "masters"
        stems_dir = adb_dir / "stems"
        if not masters_dir.is_dir():
            with zipfile.ZipFile(masters_zip, "r") as zf:
                zf.extractall(masters_dir)
        if not stems_dir.is_dir():
            with zipfile.ZipFile(stems_zip, "r") as zf:
                zf.extractall(stems_dir)

        # Pair masters and stem folders by leading 2-digit track prefix ("01" .. "10")
        master_by_num: dict[str, Path] = {}
        for wav in sorted(masters_dir.rglob("*.wav")):
            prefix = wav.name[:2]
            if prefix.isdigit():
                master_by_num[prefix] = wav

        for song_dir in sorted(p for p in stems_dir.rglob("*") if p.is_dir()):
            prefix = song_dir.name[:2]
            if not prefix.isdigit() or prefix not in master_by_num:
                continue
            wavs = sorted(song_dir.glob("*.wav"))
            if not wavs:
                continue
            uid = f"albumdb/{song_dir.name}"
            if uid in done_uids:
                continue

            voc_sum: torch.Tensor | None = None
            bgm_sum: torch.Tensor | None = None
            for w in wavs:
                stem_t = _read_wav_stereo_48k(w)
                low = w.name.lower()
                # Strict prefix match: avoids matching guitar_electric_lead.wav!
                is_voc = low.startswith(("vox_", "vocal"))
                if is_voc:
                    voc_sum = stem_t if voc_sum is None else _add_aligned(voc_sum, stem_t)
                else:
                    bgm_sum = stem_t if bgm_sum is None else _add_aligned(bgm_sum, stem_t)
            if voc_sum is None or bgm_sum is None:
                continue
            mix_t = _read_wav_stereo_48k(master_by_num[prefix])
            out_q.put(_QueueItem(kind="true_train", track_uid=uid, voc_48k=voc_sum, bgm_48k=bgm_sum, mix_48k=mix_t))
            print(f"[voxglue.corpus] queued Path-1B {uid}", flush=True)

        shutil.rmtree(adb_dir, ignore_errors=True)
    except Exception as exc:
        print(f"[voxglue.corpus] WARNING: AlbumDB producer error (non-fatal): {exc}", flush=True)


def _add_aligned(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    n = min(a.shape[-1], b.shape[-1])
    return a[:, :n] + b[:, :n]


def _produce_musdb18hq(
    work_dir: Path,
    done_uids: set[str],
    have_gold_val: bool,
    out_q: queue.Queue[_QueueItem | None],
) -> None:
    """Path 1A: MUSDB18-HQ uncompressed 44.1 kHz studio 4-stems (100 train + 50 gold val)."""
    if have_gold_val and sum(1 for u in done_uids if u.startswith("musdb18hq/train/")) >= 100:
        print("[voxglue.corpus] Path-1A MUSDB18-HQ already complete; skipping download", flush=True)
        return
    try:
        hq_dir = work_dir / "musdb18hq"
        if not hq_dir.is_dir() or not any(hq_dir.rglob("vocals.wav")):
            zip_path = _download_file(MUSDB18HQ_ZIP_URL, work_dir / "musdb18hq.zip", "MUSDB18-HQ (22.7 GB)")
            hq_dir.mkdir(parents=True, exist_ok=True)
            print("[voxglue.corpus] extracting MUSDB18-HQ...", flush=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(hq_dir)
            zip_path.unlink(missing_ok=True)
        else:
            print("[voxglue.corpus] Path-1A MUSDB18-HQ reusing already-extracted local WAVs (skipping 22.7 GB download)", flush=True)

        for song_dir in sorted(p for p in hq_dir.rglob("*") if p.is_dir()):
            if not ((song_dir / "vocals.wav").is_file() and (song_dir / "mixture.wav").is_file()):
                continue
            is_val = "test" in {pt.lower() for pt in song_dir.parts}
            uid = f"musdb18hq/{'val' if is_val else 'train'}/{song_dir.name}"
            if is_val and have_gold_val:
                continue
            if (not is_val) and uid in done_uids:
                continue

            voc = _read_wav_stereo_48k(song_dir / "vocals.wav")
            mix = _read_wav_stereo_48k(song_dir / "mixture.wav")
            bgm: torch.Tensor | None = None
            for stem_name in ("drums.wav", "bass.wav", "other.wav"):
                sp = song_dir / stem_name
                if sp.is_file():
                    st = _read_wav_stereo_48k(sp)
                    bgm = st if bgm is None else _add_aligned(bgm, st)
            if bgm is None:
                continue
            out_q.put(
                _QueueItem(
                    kind="true_val" if is_val else "true_train",
                    track_uid=uid,
                    voc_48k=voc,
                    bgm_48k=bgm,
                    mix_48k=mix,
                )
            )
        print("[voxglue.corpus] Path-1A MUSDB18-HQ producer complete", flush=True)
    except Exception as exc:
        print(f"[voxglue.corpus] WARNING: MUSDB18-HQ producer error: {exc}", flush=True)


_JAMENDO_POP_PRIORITY_GENRES = {
    "pop",
    "rnb",
    "soul",
    "singer-songwriter",
    "chanson",
    "folk",
    "hiphop",
    "rap",
    "indie",
    "reggae",
}
_JAMENDO_VOCAL_GENRES = _JAMENDO_POP_PRIORITY_GENRES | {
    "rock",
    "punk",
}
_JAMENDO_INSTRUMENTAL_GENRES = {
    "instrumentalpop",
    "instrumentalrock",
    "ambient",
    "classical",
    "soundtrack",
    "newage",
}


def _parse_tag_set(raw: str) -> set[str]:
    if not raw or raw == "[]":
        return set()
    try:
        vals = ast.literal_eval(raw)
        if isinstance(vals, (list, tuple, set)):
            return {str(v).strip().lower() for v in vals}
    except (SyntaxError, ValueError):
        pass
    return set()


def _select_jamendo_global_want_ids(max_per_artist: int = 18) -> set[str]:
    """Fetches `rkstgr/mtg-jamendo` `train.tsv` and builds a Pop/R&B-prioritized vocal candidate ID set.

    Note: `chunk_nr` in `train.tsv` is a legacy MTG folder index (including >199) and does NOT map to
    HuggingFace's `data/train/{0..199}.tar` shards, so we match globally across all 200 tar shards.
    """
    req = urllib.request.Request(JAMENDO_TRAIN_TSV_URL, headers={"User-Agent": "VoxGlue/0.4.0"})
    lines = urllib.request.urlopen(req, timeout=60).read().decode("utf-8").splitlines()
    pop_voice_rows: list[tuple[str, str]] = []
    other_voice_rows: list[tuple[str, str]] = []
    pop_genre_rows: list[tuple[str, str]] = []
    other_genre_rows: list[tuple[str, str]] = []
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) < 6:
            continue
        tid, aid, _, dur_s, genres_s, insts_s = parts[:6]
        try:
            dur = float(dur_s)
        except ValueError:
            continue
        if not (90.0 <= dur <= 340.0):
            continue
        ins = _parse_tag_set(insts_s)
        gs = _parse_tag_set(genres_s)
        is_pop = bool(gs & _JAMENDO_POP_PRIORITY_GENRES)
        if "voice" in ins:
            (pop_voice_rows if is_pop else other_voice_rows).append((tid, aid))
        elif (not ins) and (gs & _JAMENDO_VOCAL_GENRES) and not (gs & _JAMENDO_INSTRUMENTAL_GENRES):
            (pop_genre_rows if is_pop else other_genre_rows).append((tid, aid))

    artist_used: dict[str, int] = {}
    want_ids: set[str] = set()
    n_voice = 0
    n_genre = 0
    for is_voice, rows in (
        (True, pop_voice_rows),
        (False, pop_genre_rows),
        (True, other_voice_rows),
        (False, other_genre_rows),
    ):
        for tid, aid in rows:
            if artist_used.get(aid, 0) >= max_per_artist:
                continue
            artist_used[aid] = artist_used.get(aid, 0) + 1
            want_ids.add(tid)
            if is_voice:
                n_voice += 1
            else:
                n_genre += 1
    print(
        f"[voxglue.corpus] MTG-Jamendo global pool: {len(want_ids)} candidate tracks "
        f"(explicit_voice={n_voice}, vocal_genre={n_genre}, unique_artists={len(artist_used)})",
        flush=True,
    )
    return want_ids


def _produce_jamendo(
    work_dir: Path,
    done_uids: set[str],
    max_tracks: int,
    stop_event: threading.Event,
    out_q: queue.Queue[_QueueItem | None],
    *,
    jamendo_start_chunk: int | None = None,
) -> None:
    """Path 2A: Streams `rkstgr/mtg-jamendo` `0..199.tar` chunks with 1-tar prefetch & 8-thread ffmpeg decode."""
    if max_tracks <= 0 or stop_event.is_set():
        return
    try:
        want_ids = _select_jamendo_global_want_ids(max_per_artist=18)
        tmp_dir = work_dir / "jamendo_tars"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        # Skip already-exhausted initial tars when incrementally expanding an existing corpus
        seen_jamendo = sum(1 for u in done_uids if u.startswith("jamendo/"))
        if jamendo_start_chunk is not None and 0 <= int(jamendo_start_chunk) < 200:
            start_chunk = int(jamendo_start_chunk)
            print(
                f"[voxglue.corpus] Jamendo explicit resume: starting at tar {start_chunk}/199",
                flush=True,
            )
        else:
            start_chunk = min(180, max(0, seen_jamendo // 68))
            if start_chunk > 0:
                print(
                    f"[voxglue.corpus] Jamendo incremental resume: {seen_jamendo} seen -> starting at tar {start_chunk}/199",
                    flush=True,
                )
        chunk_order = list(range(start_chunk, 200)) + list(range(0, start_chunk))

        def _dl_chunk(cnr_i: int) -> Path:
            p = tmp_dir / f"{cnr_i}.tar"
            return _download_file(JAMENDO_TAR_URL_TMPL.format(chunk_nr=cnr_i), p, f"Jamendo chunk {cnr_i}/199")

        yielded = 0
        next_fut: concurrent.futures.Future[Path] | None = None
        next_cnr: int | None = None
        with (
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as prefetch_pool,
            concurrent.futures.ThreadPoolExecutor(max_workers=8) as decode_pool,
        ):
            try:
                if chunk_order and not stop_event.is_set():
                    next_cnr = chunk_order[0]
                    next_fut = prefetch_pool.submit(_dl_chunk, next_cnr)
                for idx, cnr in enumerate(chunk_order):
                    if stop_event.is_set() or yielded >= max_tracks:
                        break
                    cur_fut = next_fut
                    next_fut = None
                    next_cnr = None
                    tar_path = tmp_dir / f"{cnr}.tar"
                    try:
                        assert cur_fut is not None
                        tar_path = cur_fut.result()
                        if stop_event.is_set():
                            break
                        # Prefetch the next tar chunk in the background while extracting/decoding/queuing this chunk
                        if idx + 1 < len(chunk_order) and not stop_event.is_set() and yielded < max_tracks:
                            next_cnr = chunk_order[idx + 1]
                            next_fut = prefetch_pool.submit(_dl_chunk, next_cnr)

                        raw_items: list[tuple[str, bytes]] = []
                        try:
                            with tarfile.open(tar_path, "r") as tf:
                                for member in tf:
                                    if stop_event.is_set() or (yielded + len(raw_items)) >= max_tracks:
                                        break
                                    if not member.isfile():
                                        continue
                                    stem_id = Path(member.name).stem
                                    if stem_id not in want_ids or f"jamendo/{stem_id}" in done_uids:
                                        continue
                                    fobj = tf.extractfile(member)
                                    if fobj is None:
                                        continue
                                    raw_items.append((stem_id, fobj.read()))
                        finally:
                            tar_path.unlink(missing_ok=True)

                        matched_in_tar = 0
                        if raw_items and not stop_event.is_set():
                            futs = [
                                (stem_id, decode_pool.submit(_decode_bytes_with_ffmpeg, raw, ROFORMER_SR))
                                for stem_id, raw in raw_items
                            ]
                            for stem_id, fut in futs:
                                if stop_event.is_set() or yielded >= max_tracks:
                                    break
                                mix_44k = fut.result()
                                if mix_44k is None:
                                    continue
                                out_q.put(_QueueItem(kind="pseudo_44k", track_uid=f"jamendo/{stem_id}", mix_44k=mix_44k))
                                yielded += 1
                                matched_in_tar += 1
                        print(
                            f"[voxglue.corpus] Jamendo tar {cnr}/199 yielded {matched_in_tar} candidates "
                            f"(total_yielded={yielded}/{max_tracks})",
                            flush=True,
                        )
                    except Exception as chunk_err:
                        print(f"[voxglue.corpus] WARNING: Jamendo chunk {cnr} failed: {chunk_err}", flush=True)
                        tar_path.unlink(missing_ok=True)
                        if next_fut is None and idx + 1 < len(chunk_order) and not stop_event.is_set() and yielded < max_tracks:
                            next_cnr = chunk_order[idx + 1]
                            next_fut = prefetch_pool.submit(_dl_chunk, next_cnr)
            finally:
                if next_fut is not None:
                    try:
                        p_left = next_fut.result()
                        p_left.unlink(missing_ok=True)
                    except Exception:
                        if next_cnr is not None:
                            (tmp_dir / f"{next_cnr}.tar").unlink(missing_ok=True)
                            (tmp_dir / f"{next_cnr}.tar.part").unlink(missing_ok=True)
        print(
            f"[voxglue.corpus] Path-2A MTG-Jamendo producer complete "
            f"(yielded={yielded}, stopped_early={stop_event.is_set()})",
            flush=True,
        )
    except Exception as exc:
        print(f"[voxglue.corpus] WARNING: Jamendo producer error: {exc}", flush=True)


def _decode_flac_bytes_48k(raw_bytes: bytes) -> torch.Tensor | None:
    try:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    except Exception:
        return None
    if data.size == 0:
        return None
    t = torch.from_numpy(data.T.copy())
    if t.shape[0] == 1:
        t = t.expand(2, -1).contiguous()
    elif t.shape[0] > 2:
        t = t[:2, :].contiguous()
    if sr != SHARD_SR:
        import torchaudio

        t = torchaudio.functional.resample(t, orig_freq=sr, new_freq=SHARD_SR)
    return t


def _add_aligned_pad(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    na, nb = a.shape[-1], b.shape[-1]
    if na == nb:
        return a + b
    if na < nb:
        a = torch.nn.functional.pad(a, (0, nb - na))
    else:
        b = torch.nn.functional.pad(b, (0, na - nb))
    return a + b


def _seed_instrumental_bed_pool(
    local_shards_dir: Path,
    drive_shards_dir: Path,
    max_beds: int = 64,
) -> list[torch.Tensor]:
    """Loads up to `max_beds` real `is_true_stem==1` stereo BGM windows from existing training shards.

    Never reads `val_gold_musdb18hq.pt` so validation accompaniments never enter training.
    """
    beds: list[torch.Tensor] = []
    cand_dirs = [d for d in (local_shards_dir, drive_shards_dir) if d.is_dir()]
    if not cand_dirs:
        return beds
    shard_files = sorted(cand_dirs[0].glob("shard_*.pt"))
    if not shard_files and len(cand_dirs) > 1:
        shard_files = sorted(cand_dirs[1].glob("shard_*.pt"))
    for sp in shard_files:
        if len(beds) >= max_beds:
            break
        try:
            payload = torch.load(sp, map_location="cpu", weights_only=False)
            for w in payload.get("windows", []):
                if int(w.get("is_true_stem", 0)) == 1 and "bgm_i16" in w:
                    beds.append(w["bgm_i16"].contiguous())
                    if len(beds) >= max_beds:
                        break
        except Exception:
            continue
    print(f"[voxglue.corpus] seeded {len(beds)} real training instrumental beds for GTSinger pairing", flush=True)
    return beds


def _produce_rawstems_v3(
    work_dir: Path,
    blocklist: dict[str, Any],
    done_uids: set[str],
    max_songs: int,
    inst_bed_pool: list[torch.Tensor],
    inst_bed_lock: threading.Lock,
    dedup_counter: list[int],
    stop_event: threading.Event,
    out_q: queue.Queue[_QueueItem | None],
) -> None:
    """Path 1C: `yongyizang/RawStems` v3 gold + silver 48 kHz real dry studio multitracks (zero approval)."""
    if max_songs <= 0 or stop_event.is_set():
        return
    try:
        req = urllib.request.Request(RAWSTEMS_TIERS_URL, headers={"User-Agent": "VoxGlue/0.4.0"})
        tiers_txt = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
        eligible_songs: set[str] = set()
        skipped_musdb = 0
        for row in csv.DictReader(io.StringIO(tiers_txt)):
            if row.get("tier") not in ("gold", "silver"):
                continue
            song_id = row.get("song", "").strip()
            artist = row.get("artist", "").strip()
            title = row.get("title", "").strip()
            if not song_id:
                continue
            if is_musdb18_overlap(artist, title, blocklist):
                skipped_musdb += 1
                continue
            if f"rawstems/{song_id}" in done_uids:
                continue
            eligible_songs.add(song_id)

        dedup_counter[0] = skipped_musdb
        print(
            f"[voxglue.corpus] Path-1C RawStems v3 manifest: {len(eligible_songs)} eligible gold+silver songs "
            f"(strictly excluded {skipped_musdb} MUSDB18 overlaps)",
            flush=True,
        )
        if not eligible_songs:
            return

        tmp_dir = work_dir / "rawstems_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        yielded = 0

        for rel_zip in RAWSTEMS_ZIPS:
            if stop_event.is_set() or yielded >= max_songs:
                break
            zip_url = f"{RAWSTEMS_BASE_URL}/resolve/main/{rel_zip}"
            zip_path = tmp_dir / Path(rel_zip).name
            try:
                _download_file(zip_url, zip_path, f"RawStems {Path(rel_zip).name}")
                if stop_event.is_set():
                    break
                with zipfile.ZipFile(zip_path, "r") as zf:
                    members_by_song: dict[str, list[str]] = {}
                    for name in zf.namelist():
                        if not name.lower().endswith(".flac") or "_original_with_bleed" in name:
                            continue
                        parts = name.split("/")
                        if len(parts) < 3:
                            continue
                        sid = parts[0]
                        if sid in eligible_songs and f"rawstems/{sid}" not in done_uids:
                            members_by_song.setdefault(sid, []).append(name)

                    for sid, mlist in sorted(members_by_song.items()):
                        if stop_event.is_set() or yielded >= max_songs:
                            break
                        lv_files = [m for m in mlist if "/Voc/LV/" in m]
                        bv_files = [m for m in mlist if "/Voc/BV/" in m or "/Voc/GRP/" in m]
                        inst_files = [m for m in mlist if "/Voc/" not in m]
                        if not lv_files or len(inst_files) < 2:
                            continue

                        lead_sum: torch.Tensor | None = None
                        for mf in lv_files:
                            t = _decode_flac_bytes_48k(zf.read(mf))
                            if t is not None:
                                lead_sum = t if lead_sum is None else _add_aligned_pad(lead_sum, t)
                        if lead_sum is None or lead_sum.shape[-1] < WINDOW_SAMPLES_TRAIN:
                            continue

                        bv_sum: torch.Tensor | None = None
                        for mf in bv_files:
                            t = _decode_flac_bytes_48k(zf.read(mf))
                            if t is not None:
                                bv_sum = t if bv_sum is None else _add_aligned_pad(bv_sum, t)

                        inst_groups: dict[str, torch.Tensor] = {}
                        for mf in inst_files:
                            parts = mf.split("/")
                            grp = parts[1] if len(parts) >= 3 else "Misc"
                            t = _decode_flac_bytes_48k(zf.read(mf))
                            if t is not None:
                                inst_groups[grp] = t if grp not in inst_groups else _add_aligned_pad(inst_groups[grp], t)

                        if not inst_groups:
                            continue
                        lead_mono = 0.5 * (lead_sum[0] + lead_sum[1])
                        out_q.put(
                            _QueueItem(
                                kind="rawstems_fx",
                                track_uid=f"rawstems/{sid}",
                                raw_lead_48k=lead_mono.contiguous(),
                                raw_bv_48k=bv_sum.contiguous() if bv_sum is not None else None,
                                raw_inst_groups_48k=inst_groups,
                                style="band",
                            )
                        )
                        yielded += 1
                        if yielded % 10 == 0:
                            print(f"[voxglue.corpus] RawStems v3 queued {yielded}/{max_songs} songs", flush=True)
            except Exception as zip_err:
                print(f"[voxglue.corpus] WARNING: RawStems {rel_zip} failed: {zip_err}", flush=True)
            finally:
                zip_path.unlink(missing_ok=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print(f"[voxglue.corpus] Path-1C RawStems v3 producer complete (yielded={yielded})", flush=True)
    except Exception as exc:
        print(f"[voxglue.corpus] WARNING: RawStems v3 producer error (non-fatal): {exc}", flush=True)


def _fetch_bytes_with_backoff(url: str, max_retries: int = 3) -> bytes | None:
    delays = (1.0, 3.0, 8.0)
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "VoxGlue/0.4.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                return resp.read()
        except Exception:
            if attempt + 1 < max_retries:
                time.sleep(delays[min(attempt, len(delays) - 1)])
    return None


def _produce_gtsinger(
    work_dir: Path,
    inst_bed_pool: list[torch.Tensor],
    inst_bed_lock: threading.Lock,
    done_uids: set[str],
    max_groups: int,
    stop_event: threading.Event,
    out_q: queue.Queue[_QueueItem | None],
) -> None:
    """Path 1D: `GTSinger` (CC BY-NC-SA 4.0) 48 kHz Mandarin/JP/KR/EN real dry studio singing."""
    if max_groups <= 0 or stop_event.is_set():
        return
    try:
        meta_dir = work_dir / "gtsinger_meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        selected_tasks: list[tuple[str, str, list[str]]] = []

        for lang, weight in GTSINGER_LANG_WEIGHTS:
            if stop_event.is_set():
                break
            quota = max(1, int(round(max_groups * weight)))
            meta_url = f"{GTSINGER_BASE_URL}/processed/{lang}/metadata.json"
            meta_path = meta_dir / f"{lang}_metadata.json"
            try:
                _download_file(meta_url, meta_path, f"GTSinger {lang} metadata")
                entries = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception as me:
                print(f"[voxglue.corpus] WARNING: GTSinger {lang} metadata error: {me}", flush=True)
                continue

            groups: dict[str, list[tuple[str, float]]] = {}
            for item in entries:
                wav_fn = str(item.get("wav_fn", "")).strip()
                if not wav_fn or "speech" in wav_fn.lower():
                    continue
                if str(item.get("singing_method", "")).lower() == "speech":
                    continue
                folder = "/".join(wav_fn.split("/")[:-1])
                durs = item.get("word_durs") or item.get("ph_durs") or []
                dur = float(sum(float(x) for x in durs)) if durs else 5.0
                if dur < 2.5:
                    continue
                groups.setdefault(folder, []).append((wav_fn, dur))

            rng = random.Random(20261226 + hash(lang) % 1000)
            cand_folders = sorted(groups.keys())
            rng.shuffle(cand_folders)
            picked_for_lang = 0
            for folder in cand_folders:
                if picked_for_lang >= quota:
                    break
                slug = hashlib.sha1(folder.encode("utf-8")).hexdigest()[:12]
                uid = f"gtsinger/{lang.lower()}/{slug}"
                if uid in done_uids:
                    continue
                wavs_sorted = sorted(groups[folder], key=lambda x: x[0])
                # Pick up to 3 consecutive phrases totaling >= 13.5 s (respects HF resolver rate limit)
                chosen: list[str] = []
                tot_dur = 0.0
                for wf, d in wavs_sorted:
                    chosen.append(wf)
                    tot_dur += d
                    if tot_dur >= 14.0 or len(chosen) >= 3:
                        break
                if tot_dur < 12.2:
                    continue
                selected_tasks.append((lang.lower(), uid, chosen))
                picked_for_lang += 1
            meta_path.unlink(missing_ok=True)

        print(
            f"[voxglue.corpus] Path-1D GTSinger selected {len(selected_tasks)} multilingual singing groups "
            f"(<= {sum(len(x[2]) for x in selected_tasks)} WAV fetches)",
            flush=True,
        )
        if not selected_tasks:
            return

        # Wait briefly if inst_bed_pool is still empty (in a cold-start run without existing shards)
        wait_t0 = time.monotonic()
        while not stop_event.is_set():
            with inst_bed_lock:
                n_beds = len(inst_bed_pool)
            if n_beds >= 1 or (time.monotonic() - wait_t0) > 120.0:
                break
            time.sleep(2.0)

        with inst_bed_lock:
            if not inst_bed_pool:
                print("[voxglue.corpus] WARNING: GTSinger skipped because no training instrumental beds available", flush=True)
                return

        gap_samples = int(0.18 * SHARD_SR)
        gap_zeros = torch.zeros(gap_samples, dtype=torch.float32)

        def _fetch_group(task: tuple[str, str, list[str]]) -> tuple[str, torch.Tensor | None]:
            _, uid, wav_fns = task
            segs: list[torch.Tensor] = []
            for wf in wav_fns:
                if stop_event.is_set():
                    return uid, None
                enc = "/".join(urllib.parse.quote(seg) for seg in wf.split("/"))
                raw = _fetch_bytes_with_backoff(f"{GTSINGER_BASE_URL}/{enc}")
                if raw is None:
                    continue
                st = _decode_flac_bytes_48k(raw)
                if st is not None:
                    segs.append(0.5 * (st[0] + st[1]))
            if not segs:
                return uid, None
            joined: list[torch.Tensor] = []
            for idx_s, seg in enumerate(segs):
                if idx_s > 0:
                    joined.append(gap_zeros)
                joined.append(seg)
            full_v = torch.cat(joined, dim=0)
            if full_v.shape[0] < WINDOW_SAMPLES_TRAIN:
                return uid, None
            return uid, full_v.contiguous()

        yielded = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as dl_pool:
            for uid, v_dry in dl_pool.map(_fetch_group, selected_tasks):
                if stop_event.is_set() or yielded >= max_groups:
                    break
                if v_dry is None:
                    continue
                with inst_bed_lock:
                    bed_i16 = inst_bed_pool[yielded % len(inst_bed_pool)]
                bed = _i16_to_float(bed_i16)
                n_v = int(v_dry.shape[0])
                if bed.shape[-1] < n_v:
                    reps = (n_v + bed.shape[-1] - 1) // bed.shape[-1]
                    bed = bed.repeat(1, reps)[:, :n_v]
                else:
                    bed = bed[:, :n_v]
                out_q.put(
                    _QueueItem(
                        kind="gtsinger_fx",
                        track_uid=uid,
                        raw_lead_48k=v_dry,
                        bgm_48k=bed.contiguous(),
                        style="pop",
                    )
                )
                yielded += 1
        shutil.rmtree(meta_dir, ignore_errors=True)
        print(f"[voxglue.corpus] Path-1D GTSinger producer complete (yielded={yielded})", flush=True)
    except Exception as exc:
        print(f"[voxglue.corpus] WARNING: GTSinger producer error (non-fatal): {exc}", flush=True)


def _produce_fma_medium(
    work_dir: Path,
    done_uids: set[str],
    max_candidates: int,
    stop_event: threading.Event,
    out_q: queue.Queue[_QueueItem | None],
) -> None:
    """Path 2B: Streams Pop / Soul-RnB / Folk / Indie-Rock / Hip-Hop candidates from FMA Medium."""
    if max_candidates <= 0 or stop_event.is_set():
        return
    try:
        fma_dir = work_dir / "fma"
        meta_zip = _download_file(FMA_METADATA_URL, fma_dir / "fma_metadata.zip", "FMA metadata")
        if stop_event.is_set():
            return
        wanted_genres = {"Pop", "Soul-RnB", "Folk", "Rock", "Hip-Hop", "Country", "Blues"}
        cand_ids: list[str] = []
        with zipfile.ZipFile(meta_zip, "r") as zf:
            tracks_member = next((n for n in zf.namelist() if n.endswith("tracks.csv")), None)
            if tracks_member is None:
                return
            with zf.open(tracks_member) as fh:
                reader = csv.reader(io.TextIOWrapper(fh, encoding="utf-8", errors="ignore"))
                h0 = next(reader, [])
                h1 = next(reader, [])
                _ = next(reader, [])
                subset_col = next(
                    (i for i, (a, b) in enumerate(zip(h0, h1)) if a == "set" and b == "subset"),
                    None,
                )
                genre_col = next(
                    (i for i, (a, b) in enumerate(zip(h0, h1)) if a == "track" and b == "genre_top"),
                    None,
                )
                if subset_col is None or genre_col is None:
                    return
                for row in reader:
                    if len(row) <= max(subset_col, genre_col):
                        continue
                    if row[subset_col] in ("small", "medium") and row[genre_col] in wanted_genres:
                        tid = row[0].zfill(6)
                        if f"fma/{tid}" not in done_uids:
                            cand_ids.append(tid)

        rng = random.Random(20261224)
        rng.shuffle(cand_ids)
        want_set = set(cand_ids[:max_candidates])
        if not want_set or stop_event.is_set():
            return

        med_zip = _download_file(FMA_MEDIUM_URL, fma_dir / "fma_medium.zip", "FMA medium (22 GB)")
        if stop_event.is_set():
            shutil.rmtree(fma_dir, ignore_errors=True)
            return
        with zipfile.ZipFile(med_zip, "r") as zf:
            for name in zf.namelist():
                if stop_event.is_set():
                    break
                if not name.endswith(".mp3"):
                    continue
                tid = Path(name).stem.zfill(6)
                if tid not in want_set:
                    continue
                raw = zf.read(name)
                mix_44k = _decode_bytes_with_ffmpeg(raw, ROFORMER_SR, fmt_hint="mp3")
                if mix_44k is None:
                    continue
                out_q.put(_QueueItem(kind="pseudo_44k", track_uid=f"fma/{tid}", mix_44k=mix_44k))
        shutil.rmtree(fma_dir, ignore_errors=True)
        print(
            f"[voxglue.corpus] Path-2B FMA Medium producer complete (stopped_early={stop_event.is_set()})",
            flush=True,
        )
    except Exception as exc:
        print(f"[voxglue.corpus] WARNING: FMA producer error (non-fatal): {exc}", flush=True)


def build_open_corpus_v3(
    corpus_drive_dir: Path,
    local_work_dir: Path,
    cache_dir: Path,
    *,
    max_rawstems_songs: int = 200,
    max_gtsinger_groups: int = 160,
    max_jamendo_tracks: int = 3200,
    max_fma_candidates: int = 600,
    target_pseudo_accepted: int = 3050,
    songs_per_shard: int = 32,
    jamendo_start_chunk: int | None = None,
    device: str = "cuda",
) -> Path:
    """Runs multi-threaded zero-approval downloads in parallel with GPU RoFormer + StudioFX + DFNet3."""
    corpus_drive_dir.mkdir(parents=True, exist_ok=True)
    (corpus_drive_dir / "shards").mkdir(parents=True, exist_ok=True)
    local_shards = local_work_dir / "shards"
    local_shards.mkdir(parents=True, exist_ok=True)

    state_path = corpus_drive_dir / "corpus_state.json"
    backup_state_path = corpus_drive_dir / "corpus_state_v3_82shards.bak.json"
    progress_path = corpus_drive_dir / "corpus_progress.json"
    state: dict[str, Any] = {
        "done_uids": [],
        "rejected_uids": [],
        "true_train_songs": 0,
        "studio_fx_songs": 0,
        "rawstems_songs": 0,
        "gtsinger_songs": 0,
        "pseudo_train_songs": 0,
        "stereo_pseudo_songs": 0,
        "musdb_dedup_skipped": 0,
        "val_gold_songs": 0,
        "next_shard_idx": 0,
        "shards": [],
    }
    if state_path.is_file():
        if not backup_state_path.is_file():
            _atomic_copy(state_path, backup_state_path)
        try:
            state.update(json.loads(state_path.read_text(encoding="utf-8")))
        except Exception:
            pass
    for k_default in ("studio_fx_songs", "rawstems_songs", "gtsinger_songs", "stereo_pseudo_songs", "musdb_dedup_skipped"):
        state.setdefault(k_default, 0)

    done_uids: set[str] = set(state["done_uids"]) | set(state["rejected_uids"])
    val_gold_drive = corpus_drive_dir / "val_gold_musdb18hq.pt"
    have_gold_val = val_gold_drive.is_file() and val_gold_drive.stat().st_size > 1_000_000

    # Collect validation track UIDs for strict MUSDB18 zero-leakage deduplication
    val_uids: set[str] = set()
    val_gold_src = (local_work_dir / "val_gold_musdb18hq.pt") if (local_work_dir / "val_gold_musdb18hq.pt").is_file() else val_gold_drive
    if val_gold_src.is_file():
        try:
            vp = torch.load(val_gold_src, map_location="cpu", weights_only=False)
            val_uids = {str(w.get("track_uid", "")) for w in vp.get("windows", []) if w.get("track_uid")}
        except Exception:
            pass
    musdb_blocklist = build_musdb18_blocklist(done_uids | val_uids)

    # Seed real training instrumental beds for GTSinger pairing (strictly excludes val_gold)
    inst_bed_pool = _seed_instrumental_bed_pool(local_shards, corpus_drive_dir / "shards", max_beds=64)
    inst_bed_lock = threading.Lock()
    dedup_counter = [int(state.get("musdb_dedup_skipped", 0))]

    # Initialize GPU models immediately on the main thread
    dfnet3 = DFNet3Enhancer(cache_dir=cache_dir, device=device)
    fx_renderer = StudioForwardMixRenderer(sample_rate_hz=SHARD_SR, device=device)
    roformer: RoFormerVocalSeparator | None = None
    if max_jamendo_tracks > 0 or max_fma_candidates > 0:
        roformer = RoFormerVocalSeparator(cache_dir=cache_dir, device=device, window_batch_size=None)

    q: queue.Queue[_QueueItem | None] = queue.Queue(maxsize=48)
    stop_pseudo_event = threading.Event()
    graceful_stop_event = threading.Event()
    if state["pseudo_train_songs"] >= target_pseudo_accepted:
        stop_pseudo_event.set()
    producers = [
        threading.Thread(target=_produce_albumdb, args=(local_work_dir, done_uids, q), daemon=True),
        threading.Thread(
            target=_produce_rawstems_v3,
            args=(
                local_work_dir,
                musdb_blocklist,
                done_uids,
                max_rawstems_songs,
                inst_bed_pool,
                inst_bed_lock,
                dedup_counter,
                graceful_stop_event,
                q,
            ),
            daemon=True,
        ),
        threading.Thread(
            target=_produce_gtsinger,
            args=(
                local_work_dir,
                inst_bed_pool,
                inst_bed_lock,
                done_uids,
                max_gtsinger_groups,
                graceful_stop_event,
                q,
            ),
            daemon=True,
        ),
        threading.Thread(
            target=_produce_jamendo,
            args=(local_work_dir, done_uids, max_jamendo_tracks, stop_pseudo_event, q),
            kwargs={"jamendo_start_chunk": jamendo_start_chunk},
            daemon=True,
        ),
        threading.Thread(
            target=_produce_musdb18hq,
            args=(local_work_dir, done_uids, have_gold_val, q),
            daemon=True,
        ),
        threading.Thread(
            target=_produce_fma_medium,
            args=(local_work_dir, done_uids, max_fma_candidates, stop_pseudo_event, q),
            daemon=True,
        ),
    ]
    for th in producers:
        th.start()

    def _sentinel_thread() -> None:
        for th in producers:
            th.join()
        q.put(None)

    threading.Thread(target=_sentinel_thread, daemon=True).start()

    buf_windows: list[dict[str, Any]] = []
    buf_songs = 0
    val_windows: list[dict[str, Any]] = []
    val_songs = 0
    prescreen_rejected = 0
    t0 = time.perf_counter()

    def _flush_val_gold() -> None:
        nonlocal have_gold_val
        if not val_windows or have_gold_val:
            return
        local_val = local_work_dir / "val_gold_musdb18hq.pt"
        _atomic_torch_save({"windows": val_windows, "num_songs": val_songs}, local_val)
        _atomic_copy(local_val, val_gold_drive)
        state["val_gold_songs"] = val_songs
        _atomic_write_json(state, state_path)
        have_gold_val = True
        print(
            f"[voxglue.corpus] saved lossless gold validation set: {val_songs} songs ({len(val_windows)} chunks)",
            flush=True,
        )
        val_windows.clear()

    shard_io_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    prog_io_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pending_shard_futs: list[concurrent.futures.Future[None]] = []

    def _write_shard_job(
        wins_snap: list[dict[str, Any]],
        songs_snap: int,
        idx: int,
        name: str,
        local_p: Path,
        drive_p: Path,
        state_snap: dict[str, Any],
    ) -> None:
        _atomic_torch_save({"windows": wins_snap, "shard_idx": idx}, local_p)
        _atomic_copy(local_p, drive_p)
        _atomic_write_json(state_snap, state_path)
        print(
            f"[voxglue.corpus] flushed {name} ({songs_snap} songs, {len(wins_snap)} windows; "
            f"true_songs={state_snap['true_train_songs']}, pseudo_songs={state_snap['pseudo_train_songs']}, "
            f"rejected={len(state_snap['rejected_uids'])})",
            flush=True,
        )

    def _flush_train_shard() -> None:
        nonlocal buf_windows, buf_songs
        if not buf_windows:
            return
        # Cap at 2 in-flight shard uploads to keep host RAM bounded while hiding Drive FUSE latency
        while len(pending_shard_futs) >= 2:
            pending_shard_futs.pop(0).result()
        idx = int(state["next_shard_idx"])
        name = f"shard_{idx:04d}.pt"
        local_p = local_shards / name
        drive_p = corpus_drive_dir / "shards" / name
        n_true = sum(1 for w in buf_windows if w["is_true_stem"] == 1)
        state["shards"].append(
            {
                "name": name,
                "num_windows": len(buf_windows),
                "num_true_windows": n_true,
                "num_pseudo_windows": len(buf_windows) - n_true,
            }
        )
        state["next_shard_idx"] = idx + 1
        wins_snap = buf_windows
        songs_snap = buf_songs
        state_snap = copy.deepcopy(state)
        buf_windows = []
        buf_songs = 0
        pending_shard_futs.append(
            shard_io_pool.submit(_write_shard_job, wins_snap, songs_snap, idx, name, local_p, drive_p, state_snap)
        )

    prev_sigterm = None
    prev_sigint = None
    is_main = threading.current_thread() is threading.main_thread()
    if is_main:
        def _handle_stop(signum: int, _frame: Any) -> None:
            print(f"[voxglue.corpus] received signal {signum}; flushing buffered shard before exit...", flush=True)
            stop_pseudo_event.set()
            graceful_stop_event.set()

        prev_sigterm = signal.signal(signal.SIGTERM, _handle_stop)
        prev_sigint = signal.signal(signal.SIGINT, _handle_stop)

    try:
        while True:
            if graceful_stop_event.is_set():
                break
            try:
                item = q.get(timeout=1.0)
            except queue.Empty:
                continue
            if item is None:
                break
            if item.track_uid in done_uids:
                continue

            if item.kind == "pseudo_44k":
                if state["pseudo_train_songs"] >= target_pseudo_accepted:
                    stop_pseudo_event.set()
                    continue
                assert roformer is not None and item.mix_44k is not None
                v_b, b_b, m_b, active_ratio = roformer.separate_windows_44k_to_48k(
                    item.mix_44k,
                    win_samples_48k=WINDOW_SAMPLES_TRAIN,
                    max_windows=6,
                    max_candidates=8,
                    return_on_device=True,
                    fast_vocal_prescreen=True,
                )
                if active_ratio < 0.25 or int(v_b.shape[0]) == 0:
                    if active_ratio < 0.0:
                        prescreen_rejected += 1
                    del v_b, b_b, m_b
                    state["rejected_uids"].append(item.track_uid)
                    done_uids.add(item.track_uid)
                    continue
                wins = _pack_window_batch_with_dfnet3(
                    item.track_uid,
                    v_b,
                    b_b,
                    m_b,
                    is_true_stem=False,
                    dfnet3=dfnet3,
                    source_tier="pseudo_stereo",
                    keep_stereo_vocal=True,
                )
                del v_b, b_b, m_b
                if not wins:
                    state["rejected_uids"].append(item.track_uid)
                    done_uids.add(item.track_uid)
                    continue
                buf_windows.extend(wins)
                buf_songs += 1
                state["pseudo_train_songs"] += 1
                state["stereo_pseudo_songs"] = int(state.get("stereo_pseudo_songs", 0)) + 1
                state["done_uids"].append(item.track_uid)
                done_uids.add(item.track_uid)
                if state["pseudo_train_songs"] >= target_pseudo_accepted:
                    stop_pseudo_event.set()
            elif item.kind == "rawstems_fx":
                assert item.raw_lead_48k is not None and item.raw_inst_groups_48k is not None
                seed_i = int(hashlib.sha256(item.track_uid.encode("utf-8")).hexdigest()[:8], 16)
                bgm_48k = fx_renderer.assemble_rawstems_bgm(
                    item.raw_inst_groups_48k,
                    item.raw_bv_48k,
                    seed=seed_i,
                    target_len=int(item.raw_lead_48k.shape[-1]),
                )
                rendered = fx_renderer.render_forward_mix(
                    item.raw_lead_48k, bgm_48k, seed=seed_i, style=item.style
                )
                # Also enrich instrumental bed pool with genuine RawStems accompaniment slices
                if bgm_48k.shape[-1] >= WINDOW_SAMPLES_TRAIN:
                    with inst_bed_lock:
                        if len(inst_bed_pool) < 96:
                            mid_st = max(0, (int(bgm_48k.shape[-1]) - WINDOW_SAMPLES_TRAIN) // 2)
                            inst_bed_pool.append(
                                _float_to_i16(rendered["bgm_uncarved"][:, mid_st : mid_st + WINDOW_SAMPLES_TRAIN]).cpu()
                            )
                wins = extract_song_windows_with_dfnet3(
                    item.track_uid,
                    rendered["voc_wet"],
                    rendered["bgm_uncarved"],
                    rendered["mix_target"],
                    is_true_stem=False,
                    dfnet3=dfnet3,
                    win_samples=WINDOW_SAMPLES_TRAIN,
                    max_windows=8,
                    source_tier="studio_fx",
                    raw_dry_48k=rendered["voc_raw_dry"],
                    keep_stereo_vocal=True,
                )
                del bgm_48k, rendered
                if wins:
                    buf_windows.extend(wins)
                    buf_songs += 1
                    state["studio_fx_songs"] = int(state.get("studio_fx_songs", 0)) + 1
                    state["rawstems_songs"] = int(state.get("rawstems_songs", 0)) + 1
                    state["done_uids"].append(item.track_uid)
                    done_uids.add(item.track_uid)
                else:
                    state["rejected_uids"].append(item.track_uid)
                    done_uids.add(item.track_uid)
            elif item.kind == "gtsinger_fx":
                assert item.raw_lead_48k is not None and item.bgm_48k is not None
                seed_i = int(hashlib.sha256(item.track_uid.encode("utf-8")).hexdigest()[:8], 16)
                rendered = fx_renderer.render_forward_mix(
                    item.raw_lead_48k, item.bgm_48k, seed=seed_i, style=item.style
                )
                wins = extract_song_windows_with_dfnet3(
                    item.track_uid,
                    rendered["voc_wet"],
                    rendered["bgm_uncarved"],
                    rendered["mix_target"],
                    is_true_stem=False,
                    dfnet3=dfnet3,
                    win_samples=WINDOW_SAMPLES_TRAIN,
                    max_windows=2,
                    source_tier="studio_fx",
                    raw_dry_48k=rendered["voc_raw_dry"],
                    keep_stereo_vocal=True,
                )
                del rendered
                if wins:
                    buf_windows.extend(wins)
                    buf_songs += 1
                    state["studio_fx_songs"] = int(state.get("studio_fx_songs", 0)) + 1
                    state["gtsinger_songs"] = int(state.get("gtsinger_songs", 0)) + 1
                    state["done_uids"].append(item.track_uid)
                    done_uids.add(item.track_uid)
                else:
                    state["rejected_uids"].append(item.track_uid)
                    done_uids.add(item.track_uid)
            elif item.kind == "true_train":
                assert item.voc_48k is not None and item.bgm_48k is not None and item.mix_48k is not None
                wins = extract_song_windows_with_dfnet3(
                    item.track_uid,
                    item.voc_48k,
                    item.bgm_48k,
                    item.mix_48k,
                    is_true_stem=True,
                    dfnet3=dfnet3,
                    win_samples=WINDOW_SAMPLES_TRAIN,
                    max_windows=8,
                    source_tier="true_stem",
                    keep_stereo_vocal=True,
                )
                if wins:
                    buf_windows.extend(wins)
                    buf_songs += 1
                    state["true_train_songs"] += 1
                    state["done_uids"].append(item.track_uid)
                    done_uids.add(item.track_uid)
            elif item.kind == "true_val":
                assert item.voc_48k is not None and item.bgm_48k is not None and item.mix_48k is not None
                wins = extract_song_windows_with_dfnet3(
                    item.track_uid,
                    item.voc_48k,
                    item.bgm_48k,
                    item.mix_48k,
                    is_true_stem=True,
                    dfnet3=dfnet3,
                    win_samples=WINDOW_SAMPLES_VAL,
                    max_windows=4,
                    source_tier="true_stem",
                    keep_stereo_vocal=True,
                )
                if wins:
                    val_windows.extend(wins)
                    val_songs += 1
                    if val_songs >= 50 and not have_gold_val:
                        _flush_val_gold()

            state["musdb_dedup_skipped"] = dedup_counter[0]
            total_done = state["true_train_songs"] + state["studio_fx_songs"] + state["pseudo_train_songs"]
            if total_done == 1 or total_done % 5 == 0 or buf_songs >= songs_per_shard:
                elapsed = time.perf_counter() - t0
                prog_payload = {
                    "elapsed_sec": round(elapsed, 1),
                    "true_train_songs": state["true_train_songs"],
                    "studio_fx_songs": state["studio_fx_songs"],
                    "rawstems_songs": state["rawstems_songs"],
                    "gtsinger_songs": state["gtsinger_songs"],
                    "pseudo_train_songs": state["pseudo_train_songs"],
                    "stereo_pseudo_songs": state["stereo_pseudo_songs"],
                    "musdb_dedup_skipped": state["musdb_dedup_skipped"],
                    "val_gold_songs": max(state["val_gold_songs"], val_songs),
                    "rejected_songs": len(state["rejected_uids"]),
                    "prescreen_rejected": prescreen_rejected,
                    "num_shards": len(state["shards"]),
                }
                prog_io_pool.submit(_atomic_write_json, prog_payload, progress_path)
                if total_done == 1 or (total_done % 10 == 0 and total_done > 0):
                    print(
                        f"[voxglue.corpus] progress: true={state['true_train_songs']}, "
                        f"fx={state['studio_fx_songs']} (raw={state['rawstems_songs']}, gt={state['gtsinger_songs']}), "
                        f"pseudo={state['pseudo_train_songs']} (stereo={state['stereo_pseudo_songs']}), "
                        f"val={max(state['val_gold_songs'], val_songs)}, dedup={state['musdb_dedup_skipped']}, "
                        f"rejected={len(state['rejected_uids'])} (pre={prescreen_rejected}) ({elapsed:.0f}s)",
                        flush=True,
                    )

            if buf_songs >= songs_per_shard:
                _flush_train_shard()
    finally:
        if is_main:
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
        _flush_train_shard()
        for fut in pending_shard_futs:
            fut.result()
        pending_shard_futs.clear()
        if val_windows and not have_gold_val:
            _flush_val_gold()
        shard_io_pool.shutdown(wait=True)
        prog_io_pool.shutdown(wait=True)

    if graceful_stop_event.is_set():
        raise SystemExit(143)

    if have_gold_val and sum(1 for u in done_uids if u.startswith("musdb18hq/train/")) >= 100:
        shutil.rmtree(local_work_dir / "musdb18hq", ignore_errors=True)

    # Free GPU memory cleanly before Phase 2 training
    del dfnet3
    if roformer is not None:
        del roformer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return corpus_drive_dir


class _StratifiedShardBlockSampler(Sampler[int]):
    """Tier-stratified shard-block weighted sampler eliminating LRU shard thrashing on large corpora."""

    @staticmethod
    def _classify_window(w: dict[str, Any]) -> tuple[int, int]:
        is_true = int(w.get("is_true_stem", 1))
        if is_true == 1:
            return 1, 2
        stier = str(w.get("source_tier", ""))
        if stier == "studio_fx":
            return 0, 1
        vc = w.get("voc_clean_i16")
        if stier == "pseudo_stereo" or (vc is not None and vc.shape[0] == 2):
            return 0, 3
        return 0, 0

    @staticmethod
    def _compact_window_inplace(w: dict[str, Any], vocal_profile: str, tier_code: int) -> None:
        """Drops unused profile stems & algebraically redundant stereo-pseudo mix_i16 in RAM only."""
        if vocal_profile == "dfnet3":
            w.pop("voc_raw_dry_i16", None)
        else:
            w.pop("voc_df3_i16", None)
        if tier_code == 3 and "bgm_i16" in w and "voc_clean_i16" in w and w["voc_clean_i16"].shape[0] == 2:
            w.pop("mix_i16", None)

    def __init__(
        self,
        weights: list[float],
        index: list[tuple[int, int, int, int]],
        shard_tiers: list[int],
        num_shards: int,
        max_cached_shards: int,
        total_draws: int,
        lru_ref: list[int],
    ) -> None:
        self.weights_t = torch.tensor(weights, dtype=torch.float64)
        self.index = index
        self.shard_tiers = shard_tiers
        self.num_shards = num_shards
        self.max_cached_shards = max(4, int(max_cached_shards))
        self.total_draws = int(total_draws)
        self.lru_ref = lru_ref

    def __len__(self) -> int:
        return self.total_draws

    def __iter__(self):
        raw = torch.multinomial(self.weights_t, num_samples=self.total_draws, replacement=True).tolist()
        block_cap = max(4, self.max_cached_shards - 2)
        num_blocks = max(1, math.ceil(self.num_shards / block_cap))
        if num_blocks <= 1:
            yield from raw
            return

        resident_set = set(self.lru_ref)
        ordered_shards: list[int] = []
        for tier_val in (2, 1, 3, 0):
            res_s = [si for si in range(self.num_shards) if self.shard_tiers[si] == tier_val and si in resident_set]
            non_s = [si for si in range(self.num_shards) if self.shard_tiers[si] == tier_val and si not in resident_set]
            if len(res_s) > 1:
                res_s = [res_s[i] for i in torch.randperm(len(res_s)).tolist()]
            if len(non_s) > 1:
                non_s = [non_s[i] for i in torch.randperm(len(non_s)).tolist()]
            ordered_shards.extend(res_s)
            ordered_shards.extend(non_s)

        block_counts = [0] * num_blocks
        shard_to_block = [0] * self.num_shards
        cursor = 0
        for si in ordered_shards:
            for _ in range(num_blocks):
                if block_counts[cursor] < block_cap:
                    break
                cursor = (cursor + 1) % num_blocks
            shard_to_block[si] = cursor
            block_counts[cursor] += 1
            cursor = (cursor + 1) % num_blocks

        buckets: list[list[int]] = [[] for _ in range(num_blocks)]
        for idx in raw:
            buckets[shard_to_block[self.index[idx][0]]].append(idx)

        for bucket in buckets:
            if not bucket:
                continue
            perm = torch.randperm(len(bucket)).tolist()
            for pi in perm:
                yield bucket[pi]


class VoxGlueV3ShardDataset(Dataset[dict[str, torch.Tensor]]):
    """Memory-efficient shard dataset supporting `general` & `dfnet3`, true/pseudo filtering & covariant varispeed."""

    @staticmethod
    def _classify_window(w: dict[str, Any]) -> tuple[int, int]:
        is_true = int(w.get("is_true_stem", 1))
        if is_true == 1:
            return 1, 2
        stier = str(w.get("source_tier", ""))
        if stier == "studio_fx":
            return 0, 1
        vc = w.get("voc_clean_i16")
        if stier == "pseudo_stereo" or (vc is not None and vc.shape[0] == 2):
            return 0, 3
        return 0, 0

    @staticmethod
    def _compact_window_inplace(w: dict[str, Any], vocal_profile: str, tier_code: int) -> None:
        """Drops unused profile stems & algebraically redundant stereo-pseudo mix_i16 in RAM only."""
        if vocal_profile == "dfnet3":
            w.pop("voc_raw_dry_i16", None)
        else:
            w.pop("voc_df3_i16", None)
        if tier_code == 3 and "bgm_i16" in w and "voc_clean_i16" in w and w["voc_clean_i16"].shape[0] == 2:
            w.pop("mix_i16", None)

    def __init__(
        self,
        shard_paths: list[Path],
        *,
        vocal_profile: str = "dfnet3",
        target_samples: int = 480_000,
        varispeed_semitones: float = 0.0,
        true_stem_only: bool = False,
        deterministic: bool = False,
        seed: int = 2026,
        max_cached_shards: int = 12,
        defer_varispeed_to_device: bool = False,
        defer_stem_derivation: bool = False,
        parent_dataset: VoxGlueV3ShardDataset | None = None,
    ) -> None:
        super().__init__()
        self.vocal_profile = vocal_profile
        self.target_samples = target_samples
        self.varispeed_semitones = float(varispeed_semitones)
        self.true_stem_only = true_stem_only
        self.deterministic = deterministic
        self.seed = seed
        self.max_cached_shards = max(1, int(max_cached_shards))
        self.defer_varispeed_to_device = bool(defer_varispeed_to_device)
        self.defer_stem_derivation = bool(defer_stem_derivation)

        if parent_dataset is not None:
            self.shard_paths = parent_dataset.shard_paths
            self._cache = parent_dataset._cache
            self._lru = parent_dataset._lru
            self._shard_tiers = parent_dataset._shard_tiers
            self.index = [
                (si, wi, is_true, tier_code)
                for (si, wi, is_true, tier_code) in parent_dataset.index
                if (not true_stem_only or is_true == 1)
            ]
            return

        self.shard_paths = [Path(p) for p in shard_paths]
        # (shard_i, win_i, is_true_stem, tier_code):
        #   tier_code: 2=true_stem, 1=studio_fx (RawStems/GTSinger), 3=pseudo_stereo, 0=pseudo_mono
        self.index: list[tuple[int, int, int, int]] = []
        self._cache: dict[int, list[dict[str, Any]]] = {}
        self._lru: list[int] = []
        self._shard_tiers: list[int] = [0] * len(self.shard_paths)

        def _dominant_shard_tier(meta: list[tuple[int, int]]) -> int:
            tiers = {tc for _, tc in meta}
            if 2 in tiers:
                return 2
            if 1 in tiers:
                return 1
            if 3 in tiers:
                return 3
            return 0

        if len(self.shard_paths) >= 4 and self.max_cached_shards >= len(self.shard_paths):
            def _load_shard(args: tuple[int, Path]) -> tuple[int, list[dict[str, Any]], list[tuple[int, int]]]:
                si, sp = args
                payload = torch.load(sp, map_location="cpu", weights_only=False)
                wins = payload["windows"]
                meta: list[tuple[int, int]] = []
                for w in wins:
                    is_t, tc = self._classify_window(w)
                    self._compact_window_inplace(w, self.vocal_profile, tc)
                    meta.append((is_t, tc))
                return si, wins, meta

            n_workers = min(8, max(1, os.cpu_count() or 4))
            loaded: dict[int, tuple[list[dict[str, Any]], list[tuple[int, int]]]] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                for si, wins, meta in pool.map(_load_shard, enumerate(self.shard_paths)):
                    loaded[si] = (wins, meta)
            for si in range(len(self.shard_paths)):
                wins, meta = loaded[si]
                self._shard_tiers[si] = _dominant_shard_tier(meta)
                for wi, (is_true, tc) in enumerate(meta):
                    if true_stem_only and is_true == 0:
                        continue
                    self.index.append((si, wi, is_true, tc))
                self._cache[si] = wins
                self._lru.append(si)
        elif len(self.shard_paths) >= 4:
            # Bounded 4-worker parallel metadata scan: caches first max_cached_shards compacted, drops the rest immediately
            def _scan_shard(args: tuple[int, Path, bool]) -> tuple[int, list[dict[str, Any]] | None, list[tuple[int, int]]]:
                si, sp, keep = args
                payload = torch.load(sp, map_location="cpu", weights_only=False)
                wins = payload["windows"]
                meta: list[tuple[int, int]] = []
                for w in wins:
                    is_t, tc = self._classify_window(w)
                    if keep:
                        self._compact_window_inplace(w, self.vocal_profile, tc)
                    meta.append((is_t, tc))
                if keep:
                    return si, wins, meta
                del payload, wins
                return si, None, meta

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                for batch_start in range(0, len(self.shard_paths), 4):
                    batch_args = [
                        (si, self.shard_paths[si], si < self.max_cached_shards)
                        for si in range(batch_start, min(len(self.shard_paths), batch_start + 4))
                    ]
                    for si, wins_opt, meta in pool.map(_scan_shard, batch_args):
                        self._shard_tiers[si] = _dominant_shard_tier(meta)
                        for wi, (is_true, tc) in enumerate(meta):
                            if true_stem_only and is_true == 0:
                                continue
                            self.index.append((si, wi, is_true, tc))
                        if wins_opt is not None and len(self._cache) < self.max_cached_shards:
                            self._cache[si] = wins_opt
                            self._lru.append(si)
                    if batch_start >= self.max_cached_shards and ((batch_start // 4) % 4 == 0):
                        gc.collect()
                        self._trim_host_ram()
        else:
            for si, sp in enumerate(self.shard_paths):
                payload = torch.load(sp, map_location="cpu", weights_only=False)
                wins = payload["windows"]
                meta = [self._classify_window(w) for w in wins]
                self._shard_tiers[si] = _dominant_shard_tier(meta)
                for wi, (is_true, tc) in enumerate(meta):
                    self._compact_window_inplace(wins[wi], self.vocal_profile, tc)
                    if true_stem_only and is_true == 0:
                        continue
                    self.index.append((si, wi, is_true, tc))
                if len(self._cache) < self.max_cached_shards:
                    self._cache[si] = wins
                    self._lru.append(si)

    def tier_counts(self) -> dict[str, int]:
        return {
            "true_stem": sum(1 for _, _, _, tc in self.index if tc == 2),
            "studio_fx": sum(1 for _, _, _, tc in self.index if tc == 1),
            "pseudo_stereo": sum(1 for _, _, _, tc in self.index if tc == 3),
            "pseudo_mono": sum(1 for _, _, _, tc in self.index if tc == 0),
        }

    def __len__(self) -> int:
        return len(self.index)

    def build_weighted_sampler(
        self,
        true_stem_ratio: float = 0.35,
        num_samples: int | None = None,
        studio_fx_ratio: float = 0.22,
    ) -> Sampler[int]:
        """Creates a balanced sampler across `true_stem`, `studio_fx`, and stereo/mono `pseudo` windows."""
        n_true = sum(1 for _, _, _, tc in self.index if tc == 2)
        n_fx = sum(1 for _, _, _, tc in self.index if tc == 1)
        n_pst = sum(1 for _, _, _, tc in self.index if tc == 3)
        n_pmo = sum(1 for _, _, _, tc in self.index if tc == 0)
        n_pseudo = n_pst + n_pmo

        if n_fx > 0 and n_true > 0 and n_pseudo > 0:
            # 3-tier corpus_v4 Stage-1 balancing (configurable true_stem/studio_fx ratios, 2x stereo pseudo bias)
            r_true = min(max(0.05, float(true_stem_ratio)), 0.80)
            r_fx = min(max(0.0, float(studio_fx_ratio)), 0.85 - r_true)
            r_pseudo = max(0.10, 1.0 - r_true - r_fx)
            w_true = r_true / float(n_true)
            w_fx = r_fx / float(n_fx)
            p_denom = float(2 * n_pst + n_pmo)
            w_pst = (2.0 * r_pseudo) / p_denom
            w_pmo = r_pseudo / p_denom
            weights = [
                w_true if tc == 2 else (w_fx if tc == 1 else (w_pst if tc == 3 else w_pmo))
                for _, _, _, tc in self.index
            ]
        elif n_true > 0 and (n_fx + n_pseudo) > 0:
            r_true = true_stem_ratio
            r_other = 1.0 - r_true
            w_true = r_true / float(n_true)
            other_denom = float(2 * n_fx + 2 * n_pst + n_pmo)
            weights = [
                w_true
                if tc == 2
                else ((2.0 * r_other / other_denom) if tc in (1, 3) else (r_other / other_denom))
                for _, _, _, tc in self.index
            ]
        else:
            weights = [1.0] * len(self.index)
        total_draws = num_samples if num_samples is not None else len(self.index)
        if self.max_cached_shards < len(self.shard_paths) and len(self.shard_paths) > 4:
            return _StratifiedShardBlockSampler(
                weights=weights,
                index=self.index,
                shard_tiers=self._shard_tiers,
                num_shards=len(self.shard_paths),
                max_cached_shards=self.max_cached_shards,
                total_draws=total_draws,
                lru_ref=self._lru,
            )
        return WeightedRandomSampler(weights, num_samples=total_draws, replacement=True)

    def build_stage2_indices(
        self,
        repeats: int = 2,
        replay_ratio: float = 0.0,
        true_stem_ratio: float = 0.30,
        studio_fx_ratio: float = 0.20,
    ) -> list[int]:
        """Builds shard-cache-friendly Stage-2 indices combining repeated true stems + optional replay.

        When `max_cached_shards < len(shard_paths)`, groups indices into working-set blocks sized
        to fit inside the LRU cache (starting with currently cached shards), guaranteeing `<= 1`
        disk load per shard per epoch instead of `shuffle=True` thrashing.
        """
        eff_repeats = max(1, int(repeats))
        true_base = [i for i, (_, _, is_t, _) in enumerate(self.index) if is_t == 1]
        true_indices = true_base * eff_repeats

        replay_indices: list[int] = []
        r_rep = float(replay_ratio)
        if r_rep > 0.0 and len(self.index) > 0 and len(true_indices) > 0:
            n_replay = max(8, int(round(len(true_indices) * r_rep / max(0.05, 1.0 - r_rep))))
            n_replay = min(n_replay, len(self.index))
            sampler = self.build_weighted_sampler(
                true_stem_ratio=true_stem_ratio,
                studio_fx_ratio=studio_fx_ratio,
                num_samples=n_replay,
            )
            replay_indices = list(sampler)

        pool = true_indices + replay_indices
        if not pool:
            return []

        if self.max_cached_shards >= len(self.shard_paths):
            perm = torch.randperm(len(pool)).tolist()
            return [pool[i] for i in perm]

        by_shard: dict[int, list[int]] = {}
        for idx in pool:
            si = self.index[idx][0]
            by_shard.setdefault(si, []).append(idx)

        needed_shards = list(by_shard.keys())
        cached_order = [si for si in self._lru if si in by_shard]
        cached_set = set(cached_order)
        rest_shards = [si for si in needed_shards if si not in cached_set]
        if rest_shards:
            r_perm = torch.randperm(len(rest_shards)).tolist()
            rest_shards = [rest_shards[i] for i in r_perm]
        ordered_shards = cached_order + rest_shards

        block_cap = max(4, self.max_cached_shards - 2)
        out: list[int] = []
        for b0 in range(0, len(ordered_shards), block_cap):
            block_shards = ordered_shards[b0 : b0 + block_cap]
            block_indices: list[int] = []
            for si in block_shards:
                block_indices.extend(by_shard[si])
            if len(block_indices) > 1:
                b_perm = torch.randperm(len(block_indices)).tolist()
                block_indices = [block_indices[i] for i in b_perm]
            out.extend(block_indices)
        return out

    @staticmethod
    def _trim_host_ram() -> None:
        if os.name != "posix":
            return
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

    def _get_shard(self, shard_i: int) -> list[dict[str, Any]]:
        if shard_i in self._cache:
            if shard_i in self._lru:
                self._lru.remove(shard_i)
            self._lru.append(shard_i)
            return self._cache[shard_i]
        evicted = False
        while len(self._lru) >= self.max_cached_shards:
            evict = self._lru.pop(0)
            self._cache.pop(evict, None)
            evicted = True
        if evicted:
            gc.collect()
            self._trim_host_ram()
        payload = torch.load(self.shard_paths[shard_i], map_location="cpu", weights_only=False)
        wins = payload["windows"]
        for w in wins:
            _, tc = self._classify_window(w)
            self._compact_window_inplace(w, self.vocal_profile, tc)
        del payload
        self._cache[shard_i] = wins
        self._lru.append(shard_i)
        return wins

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        shard_i, win_i, is_true, tier_code = self.index[idx]
        w = self._get_shard(shard_i)[win_i]
        # Vocal timbre & stereo space supervision weight: 1.0 for true_stem/studio_fx, 0.65 for stereo pseudo, 0.0 for mono pseudo
        voc_sup_w = 1.0 if tier_code in (1, 2) else (0.65 if tier_code == 3 else 0.0)

        if self.defer_varispeed_to_device:
            bgm_i16 = w["bgm_i16"]
            vc_raw = w["voc_clean_i16"]
            raw_mix_i16 = w.get("mix_i16")
            derive_mix = raw_mix_i16 is None and self.defer_stem_derivation

            if self.vocal_profile == "dfnet3" and "voc_df3_i16" in w:
                voc_in_i16 = w["voc_df3_i16"]
                derive_voc_mono = False
            elif "voc_raw_dry_i16" in w:
                voc_in_i16 = w["voc_raw_dry_i16"]
                derive_voc_mono = False
            elif vc_raw.shape[0] == 1:
                voc_in_i16 = vc_raw[0]
                derive_voc_mono = False
            elif self.defer_stem_derivation:
                # Zero-copy 1D slice; stereo-to-mono fold runs on GPU in unpack_audio_batch_on_device
                voc_in_i16 = vc_raw[0]
                derive_voc_mono = True
            else:
                voc_in_i16 = ((vc_raw[0].to(torch.int32) + vc_raw[1].to(torch.int32)) >> 1).to(
                    torch.int16
                )
                derive_voc_mono = False

            n_raw = min(
                voc_in_i16.shape[-1],
                vc_raw.shape[-1],
                bgm_i16.shape[-1],
                raw_mix_i16.shape[-1] if raw_mix_i16 is not None else bgm_i16.shape[-1],
            )
            if self.deterministic:
                n_raw = min(n_raw, self.target_samples)

            voc_target_i16 = (
                vc_raw[:, :n_raw].expand(2, -1).contiguous()
                if vc_raw.shape[0] == 1
                else vc_raw[:, :n_raw]
            )
            if raw_mix_i16 is not None:
                mix_out_i16 = raw_mix_i16[:, :n_raw]
            elif derive_mix:
                # Zero-copy placeholder when mix_i16 was compacted out; reconstructed on GPU
                mix_out_i16 = bgm_i16[:, :n_raw]
            else:
                mix_out_i16 = (
                    bgm_i16[:, :n_raw].to(torch.int32) + voc_target_i16[:, :n_raw].to(torch.int32)
                ).clamp_(-32767, 32767).to(torch.int16)
            return {
                "vocal_mono": voc_in_i16[:n_raw],
                "vocal_stereo": voc_target_i16,
                "bgm_stereo": bgm_i16[:, :n_raw],
                "mix_stereo": mix_out_i16,
                "derive_voc_mono": torch.tensor(derive_voc_mono, dtype=torch.bool),
                "derive_mix": torch.tensor(derive_mix, dtype=torch.bool),
                "is_true_stem": torch.tensor(float(is_true), dtype=torch.float32),
                "vocal_sup_weight": torch.tensor(voc_sup_w, dtype=torch.float32),
            }

        bgm_st = _i16_to_float(w["bgm_i16"])
        voc_clean_raw = _i16_to_float(w["voc_clean_i16"])
        if voc_clean_raw.shape[0] == 1:
            voc_target_st = voc_clean_raw.expand(2, -1).contiguous()
            voc_clean_mono = voc_clean_raw[0]
        else:
            voc_target_st = voc_clean_raw
            voc_clean_mono = 0.5 * (voc_clean_raw[0] + voc_clean_raw[1])
        if "mix_i16" in w:
            mix_st = _i16_to_float(w["mix_i16"])
        else:
            n_m = min(bgm_st.shape[-1], voc_target_st.shape[-1])
            mix_st = (bgm_st[:, :n_m] + voc_target_st[:, :n_m]).clamp(-1.0, 1.0)

        if self.vocal_profile == "dfnet3" and "voc_df3_i16" in w:
            voc_in_mono = _i16_to_float(w["voc_df3_i16"])
        elif "voc_raw_dry_i16" in w:
            voc_in_mono = _i16_to_float(w["voc_raw_dry_i16"])
        else:
            voc_in_mono = voc_clean_mono

        rng = torch.Generator().manual_seed(self.seed + idx) if self.deterministic else None
        vs_semi = 0.0 if self.deterministic else self.varispeed_semitones
        voc_in_mono, voc_target_st, bgm_st, mix_st = apply_covariant_varispeed(
            voc_in_mono,
            voc_target_st,
            bgm_st,
            mix_st,
            max_semitones=vs_semi,
            target_samples=self.target_samples,
            rng=rng,
        )

        return {
            "vocal_mono": voc_in_mono,
            "vocal_stereo": voc_target_st,
            "bgm_stereo": bgm_st,
            "mix_stereo": mix_st,
            "is_true_stem": torch.tensor(float(is_true), dtype=torch.float32),
            "vocal_sup_weight": torch.tensor(voc_sup_w, dtype=torch.float32),
        }
