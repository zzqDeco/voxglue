# SPDX-License-Identifier: Apache-2.0
"""Multitrack dataset loaders (MUSDB18, MUSDB18-HQ, MoisesDB/MedleyDB) with RAM preload & anti-cheating V_ref."""

from __future__ import annotations

import concurrent.futures
import math
import random
import shutil
import subprocess
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

MUSDB18_ZIP_URL = "https://zenodo.org/api/records/1117372/files/musdb18.zip/content"
MUSDB18HQ_ZIP_URL = "https://zenodo.org/api/records/3338373/files/musdb18hq.zip/content"


@dataclass
class TrackEntry:
    track_id: str
    split: str  # "train" | "val"
    vocal_path: Path
    bgm_path: Path
    mix_path: Path
    num_frames: int
    sample_rate_hz: int
    vocal_target_path: Path | None = None


@dataclass
class CachedTrack:
    """In-memory FP16 stems + pre-indexed active vocal start frames for zero-I/O training.

    `vocal_mono` holds the model input stem (e.g. `vocals_dfnet3.wav` in `dfnet3` mode),
    while `vocal_stereo` holds the clean studio target vocal (`vocals.wav`), which is also
    used to draw cross-chunk `ref_vocal_mono` artist references.
    """

    vocal_mono: torch.Tensor    # (N,) float16 (input vocal)
    vocal_stereo: torch.Tensor  # (2, N) float16 (studio target vocal)
    bgm_stereo: torch.Tensor    # (2, N) float16
    mix_stereo: torch.Tensor    # (2, N) float16
    active_starts: np.ndarray   # 1-D int64 valid chunk start indices at target_sr


def available_host_ram_gb() -> float:
    """Returns Linux `MemAvailable` in GiB (0.0 on non-Linux hosts unless overridden)."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return 0.0
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    except Exception:
        return 0.0
    return 0.0


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        print(f"[voxglue.data] reusing existing archive: {dest}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[voxglue.data] downloading {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "VoxGlue/0.1.0"})
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=4 * 1024 * 1024)
    tmp.replace(dest)


def _extract_musdb18_stem_mp4(args: tuple[Path, Path, int]) -> Path | None:
    stem_mp4, out_dir, target_sr = args
    done_flag = out_dir / ".done"
    if done_flag.is_file():
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    mix_wav = out_dir / "mixture.wav"
    bgm_wav = out_dir / "accompaniment.wav"
    voc_wav = out_dir / "vocals.wav"

    # MUSDB18 stem.mp4 layout: 0=mixture, 1=drums, 2=bass, 3=other, 4=vocals
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(stem_mp4),
        "-filter_complex",
        (
            f"[0:a:0]aresample={target_sr}[mix];"
            f"[0:a:1][0:a:2][0:a:3]amix=inputs=3:duration=longest:normalize=0,aresample={target_sr}[bgm];"
            f"[0:a:4]aresample={target_sr}[voc]"
        ),
        "-map",
        "[mix]",
        "-c:a",
        "pcm_f32le",
        str(mix_wav),
        "-map",
        "[bgm]",
        "-c:a",
        "pcm_f32le",
        str(bgm_wav),
        "-map",
        "[voc]",
        "-c:a",
        "pcm_f32le",
        str(voc_wav),
    ]
    subprocess.run(cmd, check=True)
    done_flag.write_text("ok\n", encoding="utf-8")
    return out_dir


def prepare_musdb18(
    data_dir: Path,
    variant: str = "musdb18",
    target_sr: int = 48_000,
    max_workers: int = 4,
) -> Path:
    """Downloads and prepares MUSDB18 (`.stem.mp4`) or MUSDB18-HQ (WAV) into cached 48 kHz WAVs."""
    data_dir.mkdir(parents=True, exist_ok=True)
    if variant == "musdb18":
        zip_path = data_dir / "musdb18.zip"
        raw_root = data_dir / "musdb18_raw"
        wav_root = data_dir / "musdb18_48k"
        if not wav_root.is_dir() or not any(wav_root.rglob(".done")):
            if not raw_root.is_dir() or not any(raw_root.rglob("*.stem.mp4")):
                _download_file(MUSDB18_ZIP_URL, zip_path)
                raw_root.mkdir(parents=True, exist_ok=True)
                print(f"[voxglue.data] extracting {zip_path} -> {raw_root}")
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(raw_root)
            stem_files = sorted(raw_root.rglob("*.stem.mp4"))
            if not stem_files:
                raise RuntimeError(f"No .stem.mp4 files found inside {raw_root}")
            print(f"[voxglue.data] decoding {len(stem_files)} MUSDB18 tracks to {target_sr} Hz WAV...")
            jobs: list[tuple[Path, Path, int]] = []
            for stem in stem_files:
                split = "val" if "test" in stem.parts else "train"
                track_name = stem.name.replace(".stem.mp4", "")
                jobs.append((stem, wav_root / split / track_name, target_sr))
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                list(pool.map(_extract_musdb18_stem_mp4, jobs))
        return wav_root

    if variant == "musdb18hq":
        zip_path = data_dir / "musdb18hq.zip"
        hq_root = data_dir / "musdb18hq"
        if not hq_root.is_dir() or not any(hq_root.rglob("vocals.wav")):
            _download_file(MUSDB18HQ_ZIP_URL, zip_path)
            hq_root.mkdir(parents=True, exist_ok=True)
            print(f"[voxglue.data] extracting {zip_path} -> {hq_root}")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(hq_root)
        return hq_root

    raise ValueError(f"Unknown MUSDB18 variant: {variant!r}")


def _materialize_accompaniment_if_needed(track_dir: Path, target_sr: int) -> Path | None:
    import soundfile as sf

    for name in ("accompaniment.wav", "bgm.wav", "instrumental.wav"):
        cand = track_dir / name
        if cand.is_file():
            return cand
    stem_names = ("drums.wav", "bass.wav", "other.wav", "guitar.wav", "piano.wav")
    stems = [track_dir / n for n in stem_names if (track_dir / n).is_file()]
    if not stems:
        return None
    out_path = track_dir / "accompaniment.wav"
    acc: np.ndarray | None = None
    sr_out = target_sr
    for s in stems:
        wav, sr = sf.read(str(s), dtype="float32", always_2d=True)
        sr_out = sr
        if acc is None:
            acc = wav.copy()
        else:
            min_len = min(acc.shape[0], wav.shape[0])
            acc = acc[:min_len] + wav[:min_len]
    if acc is None:
        return None
    sf.write(str(out_path), acc, sr_out, subtype="FLOAT")
    return out_path


def scan_multitrack_directory(
    root: Path,
    target_sr: int = 48_000,
    val_ratio: float = 0.12,
    seed: int = 2026,
    vocal_profile: str = "general",
) -> tuple[list[TrackEntry], list[TrackEntry]]:
    """Discovers `(vocals, accompaniment, mixture)` song folders under `root`.

    When `vocal_profile == "dfnet3"`, requires `vocals_dfnet3.wav` (generated by
    `prepare_dfnet3_stems_for_directory`) as the input vocal stem while still pairing with
    the clean studio `vocals.wav` target via `vocal_target_path` if needed.
    """
    import soundfile as sf

    candidates: list[TrackEntry] = []
    if vocal_profile == "dfnet3":
        vocal_filenames = ("vocals_dfnet3.wav",)
    else:
        vocal_filenames = ("vocals.wav", "vocal.wav", "vocal_raw.wav", "lead_vocal.wav")
    mix_filenames = ("mixture.wav", "mix.wav")

    for dir_path in sorted(p for p in root.rglob("*") if p.is_dir()):
        voc_path = next((dir_path / n for n in vocal_filenames if (dir_path / n).is_file()), None)
        mix_path = next((dir_path / n for n in mix_filenames if (dir_path / n).is_file()), None)
        if voc_path is None or mix_path is None:
            continue
        bgm_path = _materialize_accompaniment_if_needed(dir_path, target_sr)
        if bgm_path is None:
            continue

        info_v = sf.info(str(voc_path))
        info_b = sf.info(str(bgm_path))
        info_m = sf.info(str(mix_path))
        target_voc = dir_path / "vocals.wav"
        resolved_target = target_voc if target_voc.is_file() else voc_path
        min_frames = min(info_v.frames, info_b.frames, info_m.frames)
        if resolved_target != voc_path:
            min_frames = min(min_frames, sf.info(str(resolved_target)).frames)
        if min_frames <= info_m.samplerate * 10:
            continue

        parts_lower = {pt.lower() for pt in dir_path.parts}
        if "val" in parts_lower or "test" in parts_lower or "valid" in parts_lower:
            split = "val"
        elif "train" in parts_lower:
            split = "train"
        else:
            split = "auto"

        candidates.append(
            TrackEntry(
                track_id=f"{dir_path.parent.name}/{dir_path.name}",
                split=split,
                vocal_path=voc_path,
                bgm_path=bgm_path,
                mix_path=mix_path,
                num_frames=min_frames,
                sample_rate_hz=info_m.samplerate,
                vocal_target_path=resolved_target,
            )
        )

    if not candidates:
        raise RuntimeError(
            f"No valid multitrack song directories found under {root} for vocal_profile={vocal_profile!r}"
        )

    train_tracks = [t for t in candidates if t.split == "train"]
    val_tracks = [t for t in candidates if t.split == "val"]
    auto_tracks = [t for t in candidates if t.split == "auto"]

    if auto_tracks:
        rng = random.Random(seed)
        rng.shuffle(auto_tracks)
        n_val = max(1, int(round(len(auto_tracks) * val_ratio)))
        val_tracks.extend(auto_tracks[:n_val])
        train_tracks.extend(auto_tracks[n_val:])

    if not val_tracks and len(train_tracks) >= 2:
        val_tracks = [train_tracks.pop()]

    return train_tracks, val_tracks


def compute_active_starts(
    vocal_mono: torch.Tensor,
    target_sr: int,
    chunk_samples: int,
    min_vocal_rms: float,
) -> np.ndarray:
    """Precomputes 1-second-grid chunk start frames whose 10s vocal RMS exceeds `min_vocal_rms`."""
    n = vocal_mono.shape[-1]
    if n <= chunk_samples:
        return np.array([0], dtype=np.int64)
    sec_len = max(1, target_sr)
    n_secs = n // sec_len
    chunk_secs = max(1, chunk_samples // sec_len)
    if n_secs <= chunk_secs:
        return np.array([0], dtype=np.int64)
    v = vocal_mono[: n_secs * sec_len].float().view(n_secs, sec_len)
    sec_pow = v.square().mean(dim=-1)  # (n_secs,)
    # Rolling mean power over chunk_secs window via prefix sum
    csum = torch.cat([sec_pow.new_zeros(1), sec_pow.cumsum(dim=0)])
    win_rms = torch.sqrt(((csum[chunk_secs:] - csum[:-chunk_secs]) / float(chunk_secs)).clamp_min(0.0))
    valid_secs = torch.nonzero(win_rms >= min_vocal_rms, as_tuple=False).squeeze(-1)
    if valid_secs.numel() == 0:
        return np.array([0], dtype=np.int64)
    max_start = n - chunk_samples
    starts = np.asarray(valid_secs.cpu().tolist(), dtype=np.int64) * sec_len
    return np.clip(starts, 0, max_start)


def _load_full_stereo(path: Path, target_sr: int) -> torch.Tensor:
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    t = torch.from_numpy(data.T.copy())
    if t.shape[0] == 1:
        t = t.expand(2, -1).contiguous()
    elif t.shape[0] > 2:
        t = t[:2, :].contiguous()
    if sr != target_sr:
        import torchaudio

        t = torchaudio.functional.resample(t, orig_freq=sr, new_freq=target_sr)
    return t


def preload_tracks_to_ram(
    tracks: list[TrackEntry],
    target_sr: int = 48_000,
    chunk_samples: int = 480_000,
    min_vocal_rms_dbfs: float = -42.0,
    max_workers: int = 8,
) -> dict[str, CachedTrack]:
    """Preloads all multitrack stems into FP16 host RAM and indexes active vocal windows."""
    t0 = time.perf_counter()
    min_rms = 10.0 ** (min_vocal_rms_dbfs / 20.0)

    def _load_one(entry: TrackEntry) -> tuple[str, CachedTrack]:
        v_in_st = _load_full_stereo(entry.vocal_path, target_sr)
        target_path = entry.vocal_target_path or entry.vocal_path
        if target_path == entry.vocal_path:
            v_tgt_st = v_in_st
        else:
            v_tgt_st = _load_full_stereo(target_path, target_sr)
        b_st = _load_full_stereo(entry.bgm_path, target_sr)
        m_st = _load_full_stereo(entry.mix_path, target_sr)
        n = min(v_in_st.shape[-1], v_tgt_st.shape[-1], b_st.shape[-1], m_st.shape[-1])
        v_in_st = v_in_st[:, :n]
        v_tgt_st = v_tgt_st[:, :n]
        b_st = b_st[:, :n]
        m_st = m_st[:, :n]
        v_mono = 0.5 * (v_in_st[0] + v_in_st[1])
        starts = compute_active_starts(v_mono, target_sr, chunk_samples, min_rms)
        return entry.track_id, CachedTrack(
            vocal_mono=v_mono.to(torch.float16).contiguous(),
            vocal_stereo=v_tgt_st.to(torch.float16).contiguous(),
            bgm_stereo=b_st.to(torch.float16).contiguous(),
            mix_stereo=m_st.to(torch.float16).contiguous(),
            active_starts=starts,
        )

    cache: dict[str, CachedTrack] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for track_id, cached in pool.map(_load_one, tracks):
            cache[track_id] = cached

    total_bytes = sum(
        c.vocal_mono.nbytes + c.vocal_stereo.nbytes + c.bgm_stereo.nbytes + c.mix_stereo.nbytes
        for c in cache.values()
    )
    elapsed = time.perf_counter() - t0
    print(
        f"[voxglue.data] preloaded {len(cache)} tracks into FP16 RAM "
        f"({total_bytes / (1024**3):.2f} GiB) in {elapsed:.1f}s"
    )
    return cache


class VoxGlueMultitrackDataset(Dataset[dict[str, torch.Tensor]]):
    """Samples active `10.0 s` vocal/BGM/mix chunks with cross-chunk anti-cheating `V_ref`."""

    def __init__(
        self,
        tracks: list[TrackEntry],
        target_sr: int = 48_000,
        chunk_samples: int = 480_000,
        chunks_per_track: int = 12,
        ref_dropout_prob: float = 0.5,
        min_ref_separation_sec: float = 20.0,
        min_vocal_rms_dbfs: float = -42.0,
        deterministic: bool = False,
        seed: int = 2026,
        ram_cache: dict[str, CachedTrack] | None = None,
    ) -> None:
        super().__init__()
        self.tracks = tracks
        self.target_sr = target_sr
        self.chunk_samples = chunk_samples
        self.chunks_per_track = max(1, chunks_per_track)
        self.ref_dropout_prob = ref_dropout_prob
        self.min_ref_sep_sec = min_ref_separation_sec
        self.min_vocal_rms = 10.0 ** (min_vocal_rms_dbfs / 20.0)
        self.deterministic = deterministic
        self.seed = seed
        self.ram_cache = ram_cache or {}

    def __len__(self) -> int:
        return len(self.tracks) * self.chunks_per_track

    def _read_slice(self, path: Path, start_src: int, count_src: int, src_sr: int) -> torch.Tensor:
        import soundfile as sf

        data, _ = sf.read(
            str(path),
            start=start_src,
            stop=start_src + count_src,
            dtype="float32",
            always_2d=True,
        )
        t = torch.from_numpy(data.T.copy())
        if t.shape[0] == 1:
            t = t.expand(2, -1).contiguous()
        elif t.shape[0] > 2:
            t = t[:2, :]
        if src_sr != self.target_sr:
            import torchaudio

            t = torchaudio.functional.resample(t, orig_freq=src_sr, new_freq=self.target_sr)
        if t.shape[-1] < self.chunk_samples:
            t = torch.nn.functional.pad(t, (0, self.chunk_samples - t.shape[-1]))
        elif t.shape[-1] > self.chunk_samples:
            t = t[:, : self.chunk_samples]
        return t

    def _slice_cached_1d(self, t: torch.Tensor, start: int) -> torch.Tensor:
        end = start + self.chunk_samples
        sl = t[start:end].to(torch.float32)
        if sl.shape[-1] < self.chunk_samples:
            sl = torch.nn.functional.pad(sl, (0, self.chunk_samples - sl.shape[-1]))
        return sl

    def _slice_cached_2d(self, t: torch.Tensor, start: int) -> torch.Tensor:
        end = start + self.chunk_samples
        sl = t[:, start:end].to(torch.float32)
        if sl.shape[-1] < self.chunk_samples:
            sl = torch.nn.functional.pad(sl, (0, self.chunk_samples - sl.shape[-1]))
        return sl

    def _getitem_from_ram(self, cached: CachedTrack, rng: random.Random) -> dict[str, torch.Tensor]:
        n = cached.vocal_mono.shape[-1]
        max_start = max(0, n - self.chunk_samples)
        starts = cached.active_starts
        if len(starts) > 0:
            base_start = int(starts[rng.randrange(len(starts))])
            jitter = rng.randint(0, self.target_sr - 1) if (not self.deterministic and max_start > 0) else 0
            start = min(max_start, base_start + jitter)
        else:
            start = rng.randint(0, max_start) if max_start > 0 else 0

        vocal_mono = self._slice_cached_1d(cached.vocal_mono, start)
        vocal_stereo = self._slice_cached_2d(cached.vocal_stereo, start)
        bgm_stereo = self._slice_cached_2d(cached.bgm_stereo, start)
        mix_stereo = self._slice_cached_2d(cached.mix_stereo, start)

        use_ref = rng.random() >= self.ref_dropout_prob
        min_sep = int(round(self.min_ref_sep_sec * self.target_sr))
        ref_vocal_mono = torch.zeros_like(vocal_mono)
        has_ref = torch.tensor(0.0, dtype=torch.float32)

        if use_ref and len(starts) > 0:
            far_starts = starts[np.abs(starts - start) >= min_sep]
            if len(far_starts) > 0:
                ref_start = int(far_starts[rng.randrange(len(far_starts))])
                ref_st = self._slice_cached_2d(cached.vocal_stereo, ref_start)
                ref_vocal_mono = 0.5 * (ref_st[0] + ref_st[1])
                has_ref = torch.tensor(1.0, dtype=torch.float32)

        return {
            "vocal_mono": vocal_mono,
            "vocal_stereo": vocal_stereo,
            "bgm_stereo": bgm_stereo,
            "mix_stereo": mix_stereo,
            "ref_vocal_mono": ref_vocal_mono,
            "has_ref": has_ref,
        }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        track = self.tracks[idx % len(self.tracks)]
        rng = random.Random(self.seed + idx) if self.deterministic else random

        cached = self.ram_cache.get(track.track_id)
        if cached is not None:
            return self._getitem_from_ram(cached, rng)

        src_sr = track.sample_rate_hz
        src_chunk = int(math.ceil(self.chunk_samples * (src_sr / float(self.target_sr))))
        max_start = max(0, track.num_frames - src_chunk)
        target_voc_path = track.vocal_target_path or track.vocal_path

        start = 0
        vocal_in_stereo = torch.zeros(2, self.chunk_samples)
        for _ in range(8):
            cand = rng.randint(0, max_start) if max_start > 0 else 0
            v_try = self._read_slice(track.vocal_path, cand, min(src_chunk, track.num_frames - cand), src_sr)
            rms = float(v_try.square().mean().sqrt().item())
            start = cand
            vocal_in_stereo = v_try
            if rms >= self.min_vocal_rms:
                break

        read_len = min(src_chunk, track.num_frames - start)
        vocal_mono = 0.5 * (vocal_in_stereo[0] + vocal_in_stereo[1])
        if target_voc_path == track.vocal_path:
            vocal_stereo = vocal_in_stereo
        else:
            vocal_stereo = self._read_slice(target_voc_path, start, read_len, src_sr)
        bgm_stereo = self._read_slice(track.bgm_path, start, read_len, src_sr)
        mix_stereo = self._read_slice(track.mix_path, start, read_len, src_sr)

        use_ref = rng.random() >= self.ref_dropout_prob
        min_sep_frames = int(round(self.min_ref_sep_sec * src_sr))
        ref_vocal_mono = torch.zeros_like(vocal_mono)
        has_ref = torch.tensor(0.0, dtype=torch.float32)

        if use_ref and max_start > 0:
            valid_ranges: list[tuple[int, int]] = []
            if start - min_sep_frames >= 0:
                valid_ranges.append((0, start - min_sep_frames))
            if start + min_sep_frames <= max_start:
                valid_ranges.append((start + min_sep_frames, max_start))
            if valid_ranges:
                lo, hi = rng.choice(valid_ranges)
                ref_start = rng.randint(lo, hi) if hi > lo else lo
                r_try = self._read_slice(
                    target_voc_path,
                    ref_start,
                    min(src_chunk, track.num_frames - ref_start),
                    src_sr,
                )
                r_mono = 0.5 * (r_try[0] + r_try[1])
                if float(r_mono.square().mean().sqrt().item()) >= self.min_vocal_rms * 0.5:
                    ref_vocal_mono = r_mono
                    has_ref = torch.tensor(1.0, dtype=torch.float32)

        return {
            "vocal_mono": vocal_mono,
            "vocal_stereo": vocal_stereo,
            "bgm_stereo": bgm_stereo,
            "mix_stereo": mix_stereo,
            "ref_vocal_mono": ref_vocal_mono,
            "has_ref": has_ref,
        }
