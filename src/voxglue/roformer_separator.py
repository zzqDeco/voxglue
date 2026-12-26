# SPDX-License-Identifier: Apache-2.0
"""GPU-accelerated Mel-Band-RoFormer vocal stem separator (11.44 dB SDR) for Path-2 open corpus."""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

ROFORMER_CKPT_URL = (
    "https://huggingface.co/Eddycrack864/Music-Source-Separation-Training/resolve/main/"
    "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt"
)
ROFORMER_YAML_URL = (
    "https://huggingface.co/Eddycrack864/Music-Source-Separation-Training/raw/main/"
    "model_mel_band_roformer_ep_3005_sdr_11.4360.yaml"
)
ZFTURBO_ATTEND_URL = (
    "https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/main/"
    "models/bs_roformer/attend.py"
)
ZFTURBO_MEL_ROFORMER_URL = (
    "https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/main/"
    "models/bs_roformer/mel_band_roformer.py"
)
ROFORMER_SR = 44_100
TARGET_SR = 48_000


def _download_atomic(url: str, dest: Path, min_bytes: int = 512) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size >= min_bytes:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[voxglue.roformer] downloading {url} -> {dest}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "VoxGlue/0.3.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while buf := resp.read(4 * 1024 * 1024):
            out.write(buf)
    if tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file unexpectedly small from {url}")
    os.replace(tmp, dest)
    return dest


def _load_roformer_yaml(path: Path) -> dict[str, Any]:
    raw_text = path.read_text(encoding="utf-8").replace("!!python/tuple", "")
    return yaml.safe_load(raw_text)


def _load_zfturbo_mel_band_roformer(rf_dir: Path) -> type[Any]:
    """Downloads & imports MIT-licensed ZFTurbo `MelBandRoformer` matching ep_3005_sdr_11.4360.ckpt."""
    pkg_dir = rf_dir / "zfturbo_pkg"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    init_file = pkg_dir / "__init__.py"
    if not init_file.is_file():
        init_file.write_text("# SPDX-License-Identifier: MIT (ZFTurbo/Music-Source-Separation-Training)\n", encoding="utf-8")

    _download_atomic(ZFTURBO_ATTEND_URL, pkg_dir / "attend.py", min_bytes=500)
    mel_path = pkg_dir / "mel_band_roformer.py"
    raw_mel = _download_atomic(ZFTURBO_MEL_ROFORMER_URL, pkg_dir / "mel_band_roformer.raw.py", min_bytes=5000)
    src = raw_mel.read_text(encoding="utf-8").replace(
        "from models.bs_roformer.attend import Attend",
        "from .attend import Attend",
    )
    if not mel_path.is_file() or mel_path.read_text(encoding="utf-8") != src:
        tmp = mel_path.with_suffix(".py.tmp")
        tmp.write_text(src, encoding="utf-8")
        os.replace(tmp, mel_path)

    rf_str = str(rf_dir)
    if rf_str not in sys.path:
        sys.path.insert(0, rf_str)
    from zfturbo_pkg.mel_band_roformer import MelBandRoformer  # type: ignore[import-not-found]

    return MelBandRoformer


class RoFormerVocalSeparator:
    """Fast FP16 GPU batched `MelBandRoformer` vocal extractor returning exact `bgm = mix - vocals`."""

    def __init__(
        self,
        cache_dir: Path,
        device: str = "cuda",
        window_batch_size: int | None = None,
    ) -> None:
        import torchaudio

        rf_dir = cache_dir / "roformer"
        MelBandRoformer = _load_zfturbo_mel_band_roformer(rf_dir)
        ckpt_path = _download_atomic(
            ROFORMER_CKPT_URL,
            rf_dir / "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
            min_bytes=100_000_000,
        )
        yaml_path = _download_atomic(
            ROFORMER_YAML_URL,
            rf_dir / "model_mel_band_roformer_ep_3005_sdr_11.4360.yaml",
            min_bytes=500,
        )
        cfg = _load_roformer_yaml(yaml_path)
        m = cfg["model"]
        self.chunk_size = int(cfg["audio"].get("chunk_size", 352_800))
        self.hop_size = self.chunk_size // 2  # 50% Hann overlap-add
        self.device = torch.device(device)

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            vram_gb = torch.cuda.get_device_properties(self.device).total_memory / (1024.0**3)
            if window_batch_size is None or window_batch_size <= 0:
                if vram_gb >= 70.0:
                    self.window_batch_size = 32
                elif vram_gb >= 35.0:
                    self.window_batch_size = 16
                elif vram_gb >= 20.0:
                    self.window_batch_size = 10
                else:
                    self.window_batch_size = 4
            else:
                self.window_batch_size = max(1, int(window_batch_size))
            # MelBandRoformer calls torch.view_as_complex(), which supports float16/float32 (not bfloat16);
            # FlashAttention-2 on Ampere/Ada runs at full native Tensor Core throughput in float16.
            self.amp_dtype = torch.float16
            gpu_label = f"{torch.cuda.get_device_name(self.device)} ({vram_gb:.1f} GiB)"
        else:
            self.window_batch_size = max(1, int(window_batch_size)) if window_batch_size else 2
            self.amp_dtype = torch.float32
            gpu_label = str(self.device)

        # Instantiate MelBandRoformer matching checkpoint hyperparameters
        init_kwargs: dict[str, Any] = {
            "dim": int(m["dim"]),
            "depth": int(m["depth"]),
            "stereo": bool(m.get("stereo", True)),
            "num_stems": int(m.get("num_stems", 1)),
            "time_transformer_depth": int(m.get("time_transformer_depth", 1)),
            "freq_transformer_depth": int(m.get("freq_transformer_depth", 1)),
            "num_bands": int(m.get("num_bands", 60)),
            "dim_head": int(m.get("dim_head", 64)),
            "heads": int(m.get("heads", 8)),
            "attn_dropout": 0.0,
            "ff_dropout": 0.0,
            "flash_attn": bool(m.get("flash_attn", True) and self.device.type == "cuda"),
            "dim_freqs_in": int(m.get("dim_freqs_in", 1025)),
            "sample_rate": int(m.get("sample_rate", ROFORMER_SR)),
            "stft_n_fft": int(m.get("stft_n_fft", 2048)),
            "stft_hop_length": int(m.get("stft_hop_length", 441)),
            "stft_win_length": int(m.get("stft_win_length", 2048)),
            "stft_normalized": bool(m.get("stft_normalized", False)),
            "mask_estimator_depth": int(m.get("mask_estimator_depth", 2)),
        }
        self.model = MelBandRoformer(**init_kwargs)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        # Strip optional DDP `module.` prefix if present
        cleaned = {
            (k[7:] if k.startswith("module.") else k): v
            for k, v in state.items()
        }
        missing, unexpected = self.model.load_state_dict(cleaned, strict=False)
        if len(missing) > 2:
            raise RuntimeError(
                f"MelBandRoformer state_dict mismatch: {len(missing)} missing keys "
                f"(sample: {missing[:5]}), {len(unexpected)} unexpected"
            )
        self.model.to(self.device).eval()
        self.ola_win = torch.hann_window(self.chunk_size, dtype=torch.float32, device=self.device)
        self._resampler_44k_to_48k = torchaudio.transforms.Resample(
            orig_freq=ROFORMER_SR, new_freq=TARGET_SR
        ).to(self.device)
        print(
            f"[voxglue.roformer] loaded MelBandRoformer on {gpu_label} "
            f"(amp={self.amp_dtype}, window_batch_size={self.window_batch_size}, "
            f"missing={len(missing)}, unexpected={len(unexpected)}, chunk={self.chunk_size})",
            flush=True,
        )

    @torch.no_grad()
    def separate_44k_to_48k(
        self,
        mix_44k: torch.Tensor,
        *,
        return_on_device: bool = False,
        fast_vocal_prescreen: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Separates `(2, N_44k)` stereo mix into 48 kHz `(vocals, bgm, mix, vocal_active_ratio)`.

        Uses exact algebraic residual `bgm_48k = mix_48k - vocals_48k` so `vocals + bgm == mix`.
        Keeps full-track buffers on `self.device` during OLA, resampling, and vocal gating to avoid
        redundant full-song CPU<->GPU copies.

        When `fast_vocal_prescreen=True` and the song has at least 8 windows, evaluates 2 disjoint
        interior windows (~33% and ~67%) in one forward pass first:
          - If zero active singing seconds are detected across those 16s (even under relaxed
            `-38 dBFS` / `-24 dB` vocal-to-mix thresholds), returns empty tensors and
            `active_ratio = -1.0` immediately (~30x faster rejection on instrumentals).
          - Otherwise reuses both probe window predictions directly in the overlap-add buffers and
            runs only the remaining `M - 2` windows (zero extra model evaluations, identical OLA).
        """
        if mix_44k.ndim == 1:
            mix_44k = mix_44k.unsqueeze(0).expand(2, -1)
        elif mix_44k.shape[0] > 2:
            mix_44k = mix_44k[:2, :]
        mix_44k_dev = mix_44k.to(device=self.device, dtype=torch.float32, non_blocking=True).contiguous()
        orig_len = mix_44k_dev.shape[-1]

        chunk = self.chunk_size
        hop = self.hop_size
        # Pad symmetrically by hop so boundary Hann windows sum cleanly to >= 1
        pad_left = hop
        pad_right = hop + ((chunk - ((orig_len + 2 * hop) % hop)) % hop)
        padded = F.pad(mix_44k_dev, (pad_left, pad_right))
        total_len = padded.shape[-1]

        starts = list(range(0, total_len - chunk + 1, hop))
        if not starts or starts[-1] + chunk < total_len:
            starts.append(max(0, total_len - chunk))

        out_acc = torch.zeros((2, total_len), dtype=torch.float32, device=self.device)
        win_acc = torch.zeros((total_len,), dtype=torch.float32, device=self.device)
        use_amp = self.device.type == "cuda"

        rem_starts = starts
        if fast_vocal_prescreen and len(starts) >= 8:
            idx_a = len(starts) // 3
            idx_b = (2 * len(starts)) // 3
            probe_starts = (starts[idx_a], starts[idx_b])
            probe_x = torch.stack([padded[:, s : s + chunk] for s in probe_starts], dim=0)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    probe_pred = self.model(probe_x)
            else:
                probe_pred = self.model(probe_x)
            if probe_pred.ndim == 4:
                probe_pred = probe_pred[:, 0]  # (2, 2, chunk)
            probe_pred_f = probe_pred.float()
            probe_voc = probe_pred_f.permute(1, 0, 2).reshape(2, 2 * chunk)
            probe_mix = probe_x.float().permute(1, 0, 2).reshape(2, 2 * chunk)
            probe_ratio = compute_vocal_quality_ratio(
                probe_voc,
                probe_mix,
                sr=ROFORMER_SR,
                min_rms_dbfs=-38.0,
                min_v2m_db=-24.0,
            )
            if probe_ratio < 0.06:
                empty = (
                    mix_44k_dev.new_empty((2, 0))
                    if return_on_device
                    else torch.empty((2, 0), dtype=torch.float32)
                )
                return empty, empty, empty, -1.0
            # Reuse both probe windows directly in OLA (zero wasted compute on vocal tracks)
            probe_w = probe_pred_f * self.ola_win.view(1, 1, -1)
            for bi, s in enumerate(probe_starts):
                out_acc[:, s : s + chunk] += probe_w[bi]
                win_acc[s : s + chunk] += self.ola_win
            rem_starts = [s for i, s in enumerate(starts) if i != idx_a and i != idx_b]

        for b0 in range(0, len(rem_starts), self.window_batch_size):
            batch_starts = rem_starts[b0 : b0 + self.window_batch_size]
            batch_x = torch.stack([padded[:, s : s + chunk] for s in batch_starts], dim=0)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    pred = self.model(batch_x)
            else:
                pred = self.model(batch_x)
            if pred.ndim == 4:
                pred = pred[:, 0]  # (B, 2, chunk)
            pred = pred.float() * self.ola_win.view(1, 1, -1)
            for bi, s in enumerate(batch_starts):
                out_acc[:, s : s + chunk] += pred[bi]
                win_acc[s : s + chunk] += self.ola_win

        voc_padded = out_acc / win_acc.clamp_min(1e-4).unsqueeze(0)
        voc_44k_gpu = voc_padded[:, pad_left : pad_left + orig_len]

        # Fused GPU 44.1 kHz -> 48 kHz resampling for both stereo streams (~3 ms on CUDA)
        both_44k = torch.cat([mix_44k_dev, voc_44k_gpu], dim=0)
        both_48k = self._resampler_44k_to_48k(both_44k)
        mix_48k = both_48k[:2]
        voc_48k = both_48k[2:]
        bgm_48k = mix_48k - voc_48k

        active_ratio = compute_vocal_quality_ratio(voc_48k, mix_48k, sr=TARGET_SR)
        if return_on_device:
            return voc_48k, bgm_48k, mix_48k, active_ratio
        return voc_48k.cpu().contiguous(), bgm_48k.cpu().contiguous(), mix_48k.cpu().contiguous(), active_ratio


def compute_vocal_quality_ratio(
    voc_stereo: torch.Tensor,
    mix_stereo: torch.Tensor,
    sr: int = TARGET_SR,
    min_rms_dbfs: float = -36.0,
    min_v2m_db: float = -22.0,
) -> float:
    """Fraction of 1-second frames with genuine singing energy (filters out instrumentals/chops)."""
    n_secs = min(voc_stereo.shape[-1], mix_stereo.shape[-1]) // sr
    if n_secs < 15:
        return 0.0
    v = voc_stereo[:, : n_secs * sr].float().view(2, n_secs, sr)
    m = mix_stereo[:, : n_secs * sr].float().view(2, n_secs, sr)
    v_pow = v.square().mean(dim=(0, 2))
    m_pow = m.square().mean(dim=(0, 2)).clamp_min(1e-10)
    v_rms_db = 10.0 * torch.log10(v_pow.clamp_min(1e-10))
    v2m_db = 10.0 * torch.log10((v_pow / m_pow).clamp_min(1e-10))
    active = (v_rms_db >= min_rms_dbfs) & (v2m_db >= min_v2m_db) & (v2m_db <= -0.5)
    return float(active.float().mean().item())
