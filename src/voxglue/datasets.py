# SPDX-License-Identifier: Apache-2.0
"""Multitrack dataset loaders (MUSDB18, MUSDB18-HQ, MoisesDB/MedleyDB) with anti-cheating V_ref."""

from __future__ import annotations

import concurrent.futures
import math
import random
import shutil
import subprocess
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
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
    for name in ("accompaniment.wav", "bgm.wav", "instrumental.wav"):
        cand = track_dir / name
        if cand.is_file():
            return cand
    # MUSDB18-HQ / generic stem folders: sum drums + bass + other (+ guitar/piano if present)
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
) -> tuple[list[TrackEntry], list[TrackEntry]]:
    """Discovers `(vocals, accompaniment, mixture)` song folders under `root`."""
    candidates: list[TrackEntry] = []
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
        min_frames = min(info_v.frames, info_b.frames, info_m.frames)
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
            )
        )

    if not candidates:
        raise RuntimeError(f"No valid multitrack song directories found under {root}")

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

    def __len__(self) -> int:
        return len(self.tracks) * self.chunks_per_track

    def _read_slice(self, path: Path, start_src: int, count_src: int, src_sr: int) -> torch.Tensor:
        data, _ = sf.read(
            str(path),
            start=start_src,
            stop=start_src + count_src,
            dtype="float32",
            always_2d=True,
        )
        # (N, C) -> (C, N)
        t = torch.from_numpy(data.T.copy())
        if t.shape[0] == 1:
            t = t.expand(2, -1).contiguous()
        elif t.shape[0] > 2:
            t = t[:2, :]
        if src_sr != self.target_sr:
            t = torchaudio.functional.resample(t, orig_freq=src_sr, new_freq=self.target_sr)
        if t.shape[-1] < self.chunk_samples:
            t = torch.nn.functional.pad(t, (0, self.chunk_samples - t.shape[-1]))
        elif t.shape[-1] > self.chunk_samples:
            t = t[:, : self.chunk_samples]
        return t

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        track = self.tracks[idx % len(self.tracks)]
        rng = random.Random(self.seed + idx) if self.deterministic else random
        src_sr = track.sample_rate_hz
        src_chunk = int(math.ceil(self.chunk_samples * (src_sr / float(self.target_sr))))
        max_start = max(0, track.num_frames - src_chunk)

        # Pick an active vocal segment (retry up to 8 times to avoid long intros/outros)
        start = 0
        vocal_stereo = torch.zeros(2, self.chunk_samples)
        for _ in range(8):
            cand = rng.randint(0, max_start) if max_start > 0 else 0
            v_try = self._read_slice(track.vocal_path, cand, min(src_chunk, track.num_frames - cand), src_sr)
            rms = float(v_try.square().mean().sqrt().item())
            start = cand
            vocal_stereo = v_try
            if rms >= self.min_vocal_rms:
                break

        read_len = min(src_chunk, track.num_frames - start)
        bgm_stereo = self._read_slice(track.bgm_path, start, read_len, src_sr)
        mix_stereo = self._read_slice(track.mix_path, start, read_len, src_sr)
        vocal_mono = 0.5 * (vocal_stereo[0] + vocal_stereo[1])

        # Anti-cheating cross-chunk reference sampling (50% blind dropout by default)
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
                    track.vocal_path,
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
