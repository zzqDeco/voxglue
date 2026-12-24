# SPDX-License-Identifier: Apache-2.0
"""Parallel approval-free open corpus factory (Path 1 + Path 2 -> int16 12s shards) & v3 shard dataset."""

from __future__ import annotations

import ast
import concurrent.futures
import copy
import csv
import hashlib
import io
import json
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
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from voxglue.degradation import apply_covariant_varispeed
from voxglue.dfnet3_enhancer import (
    DF3_SAMPLE_RATE,
    DFNet3Enhancer,
    simulate_pre_dfnet3_capture_batch,
)
from voxglue.roformer_separator import ROFORMER_SR, RoFormerVocalSeparator

MUSDB18HQ_ZIP_URL = "https://zenodo.org/api/records/3338373/files/musdb18hq.zip/content"
ALBUMDB_MASTERS_URL = "https://zenodo.org/api/records/19683001/files/masters_stereo.zip/content"
ALBUMDB_STEMS_URL = "https://zenodo.org/api/records/19683001/files/stems_mixed.zip/content"
JAMENDO_TRAIN_TSV_URL = "https://huggingface.co/datasets/rkstgr/mtg-jamendo/raw/main/train.tsv"
JAMENDO_TAR_URL_TMPL = "https://huggingface.co/datasets/rkstgr/mtg-jamendo/resolve/main/data/train/{chunk_nr}.tar"
FMA_METADATA_URL = "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip"
FMA_MEDIUM_URL = "https://os.unil.cloud.switch.ch/fma/fma_medium.zip"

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
) -> list[dict[str, Any]]:
    """Slices active singing windows and runs batched GPU DFNet3 enhancement with zero CPU stalls."""
    n = min(voc_48k.shape[-1], bgm_48k.shape[-1], mix_48k.shape[-1])
    voc_48k = voc_48k[:, :n]
    bgm_48k = bgm_48k[:, :n]
    mix_48k = mix_48k[:, :n]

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

    v_mono_b = 0.5 * (v_b[:, 0] + v_b[:, 1])
    b_mono_b = 0.5 * (b_b[:, 0] + b_b[:, 1])
    seeds = [
        int(hashlib.sha256(f"df3v3:{track_uid}:{wi}".encode("utf-8")).hexdigest()[:8], 16)
        for wi in range(len(starts))
    ]
    captured_b = simulate_pre_dfnet3_capture_batch(
        v_mono_b, b_mono_b, DF3_SAMPLE_RATE, seeds=seeds, device=dev
    )
    cleaned_b = dfnet3.enhance_batch(captured_b)

    # Quantize to int16 on GPU and perform one compact D2H transfer (~19 MB vs ~350 MB float32)
    m_i16_cpu = _float_to_i16(m_b).cpu()
    b_i16_cpu = _float_to_i16(b_b).cpu()
    vc_i16_cpu = _float_to_i16(v_b if is_true_stem else v_mono_b.unsqueeze(1)).cpu()
    vd_i16_cpu = _float_to_i16(cleaned_b).cpu()

    windows: list[dict[str, Any]] = []
    for wi in range(len(starts)):
        windows.append(
            {
                "track_uid": track_uid,
                "is_true_stem": 1 if is_true_stem else 0,
                "mix_i16": m_i16_cpu[wi].contiguous(),
                "bgm_i16": b_i16_cpu[wi].contiguous(),
                "voc_clean_i16": vc_i16_cpu[wi].contiguous(),
                "voc_df3_i16": vd_i16_cpu[wi].contiguous(),
            }
        )
    return windows


@dataclass
class _QueueItem:
    kind: str  # "true_train" | "true_val" | "pseudo_44k"
    track_uid: str
    voc_48k: torch.Tensor | None = None
    bgm_48k: torch.Tensor | None = None
    mix_48k: torch.Tensor | None = None
    mix_44k: torch.Tensor | None = None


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


_JAMENDO_VOCAL_GENRES = {
    "pop",
    "singer-songwriter",
    "rap",
    "hiphop",
    "rnb",
    "soul",
    "rock",
    "indie",
    "folk",
    "punk",
    "reggae",
    "chanson",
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


def _select_jamendo_global_want_ids(max_per_artist: int = 12) -> set[str]:
    """Fetches `rkstgr/mtg-jamendo` `train.tsv` and builds a global artist-balanced vocal candidate ID set.

    Note: `chunk_nr` in `train.tsv` is a legacy MTG folder index (including >199) and does NOT map to
    HuggingFace's `data/train/{0..199}.tar` shards, so we match globally across all 200 tar shards.
    """
    req = urllib.request.Request(JAMENDO_TRAIN_TSV_URL, headers={"User-Agent": "VoxGlue/0.3.0"})
    lines = urllib.request.urlopen(req, timeout=60).read().decode("utf-8").splitlines()
    voice_rows: list[tuple[str, str]] = []
    genre_rows: list[tuple[str, str]] = []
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
        if "voice" in ins:
            voice_rows.append((tid, aid))
        elif (not ins) and (gs & _JAMENDO_VOCAL_GENRES) and not (gs & _JAMENDO_INSTRUMENTAL_GENRES):
            genre_rows.append((tid, aid))

    artist_used: dict[str, int] = {}
    want_ids: set[str] = set()
    n_voice = 0
    n_genre = 0
    for is_voice, rows in ((True, voice_rows), (False, genre_rows)):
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
) -> None:
    """Path 2A: Streams `rkstgr/mtg-jamendo` `0..199.tar` chunks, decodes `.opus` via ffmpeg, deletes `.tar`."""
    if max_tracks <= 0 or stop_event.is_set():
        return
    try:
        want_ids = _select_jamendo_global_want_ids(max_per_artist=12)
        tmp_dir = work_dir / "jamendo_tars"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        yielded = 0
        for cnr in range(200):
            if stop_event.is_set() or yielded >= max_tracks:
                break
            tar_path = tmp_dir / f"{cnr}.tar"
            try:
                _download_file(JAMENDO_TAR_URL_TMPL.format(chunk_nr=cnr), tar_path, f"Jamendo chunk {cnr}/199")
                if stop_event.is_set():
                    break
                matched_in_tar = 0
                with tarfile.open(tar_path, "r") as tf:
                    for member in tf:
                        if stop_event.is_set() or yielded >= max_tracks:
                            break
                        if not member.isfile():
                            continue
                        stem_id = Path(member.name).stem
                        if stem_id not in want_ids or f"jamendo/{stem_id}" in done_uids:
                            continue
                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        raw = fobj.read()
                        mix_44k = _decode_bytes_with_ffmpeg(raw, ROFORMER_SR)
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
            finally:
                tar_path.unlink(missing_ok=True)
        print(
            f"[voxglue.corpus] Path-2A MTG-Jamendo producer complete "
            f"(yielded={yielded}, stopped_early={stop_event.is_set()})",
            flush=True,
        )
    except Exception as exc:
        print(f"[voxglue.corpus] WARNING: Jamendo producer error: {exc}", flush=True)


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
    max_jamendo_tracks: int = 1250,
    max_fma_candidates: int = 450,
    target_pseudo_accepted: int = 1400,
    songs_per_shard: int = 32,
    device: str = "cuda",
) -> Path:
    """Runs multi-threaded approval-free downloads in parallel with GPU RoFormer + GPU DFNet3 shard building."""
    corpus_drive_dir.mkdir(parents=True, exist_ok=True)
    (corpus_drive_dir / "shards").mkdir(parents=True, exist_ok=True)
    local_shards = local_work_dir / "shards"
    local_shards.mkdir(parents=True, exist_ok=True)

    state_path = corpus_drive_dir / "corpus_state.json"
    progress_path = corpus_drive_dir / "corpus_progress.json"
    state: dict[str, Any] = {
        "done_uids": [],
        "rejected_uids": [],
        "true_train_songs": 0,
        "pseudo_train_songs": 0,
        "val_gold_songs": 0,
        "next_shard_idx": 0,
        "shards": [],
    }
    if state_path.is_file():
        try:
            state.update(json.loads(state_path.read_text(encoding="utf-8")))
        except Exception:
            pass

    done_uids: set[str] = set(state["done_uids"]) | set(state["rejected_uids"])
    val_gold_drive = corpus_drive_dir / "val_gold_musdb18hq.pt"
    have_gold_val = val_gold_drive.is_file() and val_gold_drive.stat().st_size > 1_000_000

    # Initialize GPU models immediately on the main thread
    dfnet3 = DFNet3Enhancer(cache_dir=cache_dir, device=device)
    roformer: RoFormerVocalSeparator | None = None
    if max_jamendo_tracks > 0 or max_fma_candidates > 0:
        roformer = RoFormerVocalSeparator(cache_dir=cache_dir, device=device, window_batch_size=None)

    q: queue.Queue[_QueueItem | None] = queue.Queue(maxsize=24)
    stop_pseudo_event = threading.Event()
    graceful_stop_event = threading.Event()
    if state["pseudo_train_songs"] >= target_pseudo_accepted:
        stop_pseudo_event.set()
    producers = [
        threading.Thread(target=_produce_albumdb, args=(local_work_dir, done_uids, q), daemon=True),
        threading.Thread(
            target=_produce_jamendo,
            args=(local_work_dir, done_uids, max_jamendo_tracks, stop_pseudo_event, q),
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
                voc_48k, bgm_48k, mix_48k, active_ratio = roformer.separate_44k_to_48k(
                    item.mix_44k, return_on_device=True, fast_vocal_prescreen=True
                )
                if active_ratio < 0.25:
                    if active_ratio < 0.0:
                        prescreen_rejected += 1
                    del voc_48k, bgm_48k, mix_48k
                    state["rejected_uids"].append(item.track_uid)
                    done_uids.add(item.track_uid)
                    continue
                wins = extract_song_windows_with_dfnet3(
                    item.track_uid,
                    voc_48k,
                    bgm_48k,
                    mix_48k,
                    is_true_stem=False,
                    dfnet3=dfnet3,
                    win_samples=WINDOW_SAMPLES_TRAIN,
                    max_windows=6,
                )
                del voc_48k, bgm_48k, mix_48k
                if not wins:
                    state["rejected_uids"].append(item.track_uid)
                    done_uids.add(item.track_uid)
                    continue
                buf_windows.extend(wins)
                buf_songs += 1
                state["pseudo_train_songs"] += 1
                state["done_uids"].append(item.track_uid)
                done_uids.add(item.track_uid)
                if state["pseudo_train_songs"] >= target_pseudo_accepted:
                    stop_pseudo_event.set()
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
                )
                if wins:
                    val_windows.extend(wins)
                    val_songs += 1
                    if val_songs >= 50 and not have_gold_val:
                        _flush_val_gold()

            total_done = state["true_train_songs"] + state["pseudo_train_songs"]
            if total_done == 1 or total_done % 5 == 0 or buf_songs >= songs_per_shard:
                elapsed = time.perf_counter() - t0
                prog_payload = {
                    "elapsed_sec": round(elapsed, 1),
                    "true_train_songs": state["true_train_songs"],
                    "pseudo_train_songs": state["pseudo_train_songs"],
                    "val_gold_songs": max(state["val_gold_songs"], val_songs),
                    "rejected_songs": len(state["rejected_uids"]),
                    "prescreen_rejected": prescreen_rejected,
                    "num_shards": len(state["shards"]),
                }
                prog_io_pool.submit(_atomic_write_json, prog_payload, progress_path)
                if total_done == 1 or (total_done % 10 == 0 and total_done > 0):
                    print(
                        f"[voxglue.corpus] progress: true={state['true_train_songs']}, "
                        f"pseudo={state['pseudo_train_songs']}, val={max(state['val_gold_songs'], val_songs)}, "
                        f"rejected={len(state['rejected_uids'])} (prescreen_rej={prescreen_rejected}) ({elapsed:.0f}s)",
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


class VoxGlueV3ShardDataset(Dataset[dict[str, torch.Tensor]]):
    """Memory-efficient shard dataset supporting `general` & `dfnet3`, true/pseudo filtering & covariant varispeed."""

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

        if parent_dataset is not None:
            self.shard_paths = parent_dataset.shard_paths
            self._cache = parent_dataset._cache
            self._lru = parent_dataset._lru
            self.index = [
                (si, wi, is_true)
                for (si, wi, is_true) in parent_dataset.index
                if (not true_stem_only or is_true == 1)
            ]
            return

        self.shard_paths = [Path(p) for p in shard_paths]
        self.index: list[tuple[int, int, int]] = []  # (shard_i, win_i, is_true_stem)
        self._cache: dict[int, list[dict[str, Any]]] = {}
        self._lru: list[int] = []

        if len(self.shard_paths) >= 4 and self.max_cached_shards >= len(self.shard_paths):
            def _load_shard(args: tuple[int, Path]) -> tuple[int, list[dict[str, Any]]]:
                si, sp = args
                payload = torch.load(sp, map_location="cpu", weights_only=False)
                return si, payload["windows"]

            n_workers = min(8, max(1, os.cpu_count() or 4))
            loaded: dict[int, list[dict[str, Any]]] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                for si, wins in pool.map(_load_shard, enumerate(self.shard_paths)):
                    loaded[si] = wins
            for si in range(len(self.shard_paths)):
                wins = loaded[si]
                for wi, w in enumerate(wins):
                    is_true = int(w.get("is_true_stem", 1))
                    if true_stem_only and is_true == 0:
                        continue
                    self.index.append((si, wi, is_true))
                self._cache[si] = wins
                self._lru.append(si)
        else:
            for si, sp in enumerate(self.shard_paths):
                payload = torch.load(sp, map_location="cpu", weights_only=False)
                wins = payload["windows"]
                for wi, w in enumerate(wins):
                    is_true = int(w.get("is_true_stem", 1))
                    if true_stem_only and is_true == 0:
                        continue
                    self.index.append((si, wi, is_true))
                # Keep small/initial shards resident up to max_cached_shards
                if len(self._cache) < self.max_cached_shards:
                    self._cache[si] = wins
                    self._lru.append(si)

    def __len__(self) -> int:
        return len(self.index)

    def build_weighted_sampler(self, true_stem_ratio: float = 0.35, num_samples: int | None = None) -> WeightedRandomSampler:
        """Creates a sampler balancing `true_stem` vs `pseudo_stem` items in Stage 2A."""
        n_true = sum(1 for _, _, t in self.index if t == 1)
        n_pseudo = len(self.index) - n_true
        if n_true == 0 or n_pseudo == 0:
            weights = [1.0] * len(self.index)
        else:
            w_true = true_stem_ratio / float(n_true)
            w_pseudo = (1.0 - true_stem_ratio) / float(n_pseudo)
            weights = [w_true if t == 1 else w_pseudo for _, _, t in self.index]
        total_draws = num_samples if num_samples is not None else len(self.index)
        return WeightedRandomSampler(weights, num_samples=total_draws, replacement=True)

    def _get_shard(self, shard_i: int) -> list[dict[str, Any]]:
        if shard_i in self._cache:
            return self._cache[shard_i]
        if len(self._lru) >= self.max_cached_shards:
            evict = self._lru.pop(0)
            self._cache.pop(evict, None)
        payload = torch.load(self.shard_paths[shard_i], map_location="cpu", weights_only=False)
        wins = payload["windows"]
        self._cache[shard_i] = wins
        self._lru.append(shard_i)
        return wins

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        shard_i, win_i, is_true = self.index[idx]
        w = self._get_shard(shard_i)[win_i]

        if self.defer_varispeed_to_device:
            mix_i16 = w["mix_i16"]
            bgm_i16 = w["bgm_i16"]
            vc_raw = w["voc_clean_i16"]
            voc_target_i16 = vc_raw.expand(2, -1) if vc_raw.shape[0] == 1 else vc_raw
            if self.vocal_profile == "dfnet3" and "voc_df3_i16" in w:
                voc_in_i16 = w["voc_df3_i16"]
            elif vc_raw.shape[0] == 1:
                voc_in_i16 = vc_raw[0]
            else:
                voc_in_i16 = ((vc_raw[0].to(torch.int32) + vc_raw[1].to(torch.int32)) >> 1).to(torch.int16)
            n_raw = min(
                voc_in_i16.shape[-1],
                voc_target_i16.shape[-1],
                bgm_i16.shape[-1],
                mix_i16.shape[-1],
            )
            return {
                "vocal_mono": voc_in_i16[:n_raw],
                "vocal_stereo": voc_target_i16[:, :n_raw],
                "bgm_stereo": bgm_i16[:, :n_raw],
                "mix_stereo": mix_i16[:, :n_raw],
                "is_true_stem": torch.tensor(float(is_true), dtype=torch.float32),
            }

        mix_st = _i16_to_float(w["mix_i16"])
        bgm_st = _i16_to_float(w["bgm_i16"])
        voc_clean_raw = _i16_to_float(w["voc_clean_i16"])
        if voc_clean_raw.shape[0] == 1:
            voc_target_st = voc_clean_raw.expand(2, -1).contiguous()
            voc_clean_mono = voc_clean_raw[0]
        else:
            voc_target_st = voc_clean_raw
            voc_clean_mono = 0.5 * (voc_clean_raw[0] + voc_clean_raw[1])

        if self.vocal_profile == "dfnet3" and "voc_df3_i16" in w:
            voc_in_mono = _i16_to_float(w["voc_df3_i16"])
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
        }
