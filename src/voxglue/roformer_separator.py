# SPDX-License-Identifier: Apache-2.0
"""GPU-accelerated Mel-Band-RoFormer vocal stem separator (11.44 dB SDR) for Path-2 open corpus."""

from __future__ import annotations

import math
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

    def _select_vocal_band_candidates_44k(
        self,
        mix_44k_dev: torch.Tensor,
        win_samples_44k: int,
        max_candidates: int = 8,
        probe_bonus_orig_starts: tuple[int, ...] = (),
    ) -> list[int]:
        """Selects up to `max_candidates` stratified grid-aligned 12s starts scored by centered vocal-band energy."""
        orig_len = int(mix_44k_dev.shape[-1])
        hop = self.hop_size
        if orig_len < win_samples_44k:
            return []
        n_grid = (orig_len - win_samples_44k) // hop + 1
        grid_starts = [m * hop for m in range(n_grid)] if n_grid > 0 else [0]
        if len(grid_starts) <= max_candidates:
            return grid_starts

        mid = 0.5 * (mix_44k_dev[0] + mix_44k_dev[1])
        side = 0.5 * (mix_44k_dev[0] - mix_44k_dev[1])
        n_fft = 2048
        stft_hop = 2205
        stft_win = torch.hann_window(n_fft, dtype=torch.float32, device=mix_44k_dev.device)
        spec = torch.stft(
            torch.stack([mid, side], dim=0),
            n_fft=n_fft,
            hop_length=stft_hop,
            win_length=n_fft,
            window=stft_win,
            center=False,
            return_complex=True,
        )
        mag2 = spec.abs().square()  # (2, 1025, T_f)
        p_mid_voc = mag2[0, 13:177].mean(dim=0)
        p_side_voc = mag2[1, 13:177].mean(dim=0)
        p_bass = mag2[0, 1:10].mean(dim=0)
        center_ratio = p_mid_voc / (p_mid_voc + 0.6 * p_side_voc + 0.25 * p_bass + 1e-10)
        frame_score = (10.0 * torch.log10(p_mid_voc.clamp_min(1e-10)) + 12.0 * center_ratio).clamp_min(-60.0)
        frame_score_cpu = frame_score.detach().cpu()
        n_frames = int(frame_score_cpu.shape[-1])

        # Compute stereo power per grid window without per-iteration GPU syncs
        if win_samples_44k % hop == 0:
            k_hops = win_samples_44k // hop
            n_hops_full = orig_len // hop
            hop_pow = (
                mix_44k_dev[:, : n_hops_full * hop]
                .square()
                .view(2, n_hops_full, hop)
                .mean(dim=(0, 2))
                .detach()
                .cpu()
            )
            csum = torch.cat([hop_pow.new_zeros(1), hop_pow.cumsum(dim=0)])
            win_pow_list = ((csum[k_hops : k_hops + n_grid] - csum[:n_grid]) / float(k_hops)).tolist()
        else:
            win_pow_list = [
                float(mix_44k_dev[:, st : st + win_samples_44k].square().mean().item())
                for st in grid_starts
            ]

        min_pow = 10.0 ** (-38.0 / 10.0)
        valid: list[tuple[int, int, float]] = []
        for m, st in enumerate(grid_starts):
            if win_pow_list[m] < min_pow:
                continue
            f0 = min(n_frames - 1, st // stft_hop)
            f1 = min(n_frames, max(f0 + 1, (st + win_samples_44k - n_fft) // stft_hop + 1))
            sc = float(frame_score_cpu[f0:f1].mean().item())
            if any(abs(st - p_st) <= hop for p_st in probe_bonus_orig_starts):
                sc += 3.0
            valid.append((m, st, sc))

        if not valid:
            return []

        picked_ms: list[int] = []
        n_strata = min(max_candidates, len(valid))
        for si in range(n_strata):
            lo = (si * len(valid)) // n_strata
            hi = ((si + 1) * len(valid)) // n_strata
            stratum = sorted(valid[lo:hi], key=lambda x: x[2], reverse=True)
            for m, _st, _sc in stratum:
                if all(abs(m - pm) >= 2 for pm in picked_ms):
                    picked_ms.append(m)
                    break

        if len(picked_ms) < max_candidates:
            for m, _st, _sc in sorted(valid, key=lambda x: x[2], reverse=True):
                if m in picked_ms:
                    continue
                if all(abs(m - pm) >= 2 for pm in picked_ms):
                    picked_ms.append(m)
                    if len(picked_ms) >= max_candidates:
                        break

        if len(picked_ms) < min(2, len(valid)):
            for m, _st, _sc in sorted(valid, key=lambda x: x[2], reverse=True):
                if m in picked_ms:
                    continue
                if all(abs(m - pm) >= 1 for pm in picked_ms):
                    picked_ms.append(m)
                    if len(picked_ms) >= min(2, len(valid)):
                        break

        return [grid_starts[m] for m in sorted(picked_ms)]

    @torch.no_grad()
    def separate_windows_44k_to_48k(
        self,
        mix_44k: torch.Tensor,
        *,
        win_samples_48k: int = 12 * TARGET_SR,
        max_windows: int = 6,
        max_candidates: int = 8,
        return_on_device: bool = False,
        fast_vocal_prescreen: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Separates up to `max_windows` 48 kHz active singing clips with exact full-song Hann OLA equivalence.

        Evaluates only the deduplicated union of 8s `MelBandRoformer` windows overlapping up to
        `max_candidates` stratified candidate clips (reusing the 2 prescreen probe windows), performs
        batched phase-0 sinc resampling to 48 kHz with a 50 ms guard band, and enforces both song-level
        and per-window genuine singing gates to reject pure instrumental interludes.
        """
        in_sr = int(getattr(self._resampler_44k_to_48k, "orig_freq", TARGET_SR))
        out_sr = int(getattr(self._resampler_44k_to_48k, "new_freq", TARGET_SR))
        g = math.gcd(in_sr, out_sr)
        step_in, step_out = in_sr // g, out_sr // g
        if (win_samples_48k * step_in) % step_out != 0:
            raise ValueError(
                f"win_samples_48k={win_samples_48k} is not an exact integer multiple for {in_sr}->{out_sr} resampling"
            )
        win_samples_in = (win_samples_48k * step_in) // step_out
        guard_mult = 15 if in_sr != out_sr else 0
        guard_in = guard_mult * step_in
        guard_out = guard_mult * step_out

        if mix_44k.ndim == 1:
            mix_44k = mix_44k.unsqueeze(0).expand(2, -1)
        elif mix_44k.shape[0] > 2:
            mix_44k = mix_44k[:2, :]
        mix_44k_dev = mix_44k.to(device=self.device, dtype=torch.float32, non_blocking=True).contiguous()
        orig_len = int(mix_44k_dev.shape[-1])
        self._last_selected_starts_48k = []

        def _empty_out(ratio: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
            empty = (
                mix_44k_dev.new_empty((0, 2, win_samples_48k))
                if return_on_device
                else torch.empty((0, 2, win_samples_48k), dtype=torch.float32)
            )
            return empty, empty, empty, ratio

        if orig_len < max(win_samples_in, 15 * in_sr):
            return _empty_out(0.0)

        chunk = self.chunk_size
        hop = self.hop_size
        pad_left = hop
        pad_right = hop + ((chunk - ((orig_len + 2 * hop) % hop)) % hop)
        padded = F.pad(mix_44k_dev, (pad_left, pad_right))
        total_len = int(padded.shape[-1])

        starts = list(range(0, total_len - chunk + 1, hop))
        if not starts or starts[-1] + chunk < total_len:
            starts.append(max(0, total_len - chunk))

        use_amp = self.device.type == "cuda"
        pred_cache: dict[int, torch.Tensor] = {}
        probe_bonus_starts: list[int] = []

        if fast_vocal_prescreen and len(starts) >= 8:
            idx_a = len(starts) // 3
            idx_b = (2 * len(starts)) // 3
            probe_indices = (idx_a, idx_b)
            probe_starts = (starts[idx_a], starts[idx_b])
            probe_x = torch.stack([padded[:, s : s + chunk] for s in probe_starts], dim=0)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    probe_pred = self.model(probe_x)
            else:
                probe_pred = self.model(probe_x)
            if probe_pred.ndim == 4:
                probe_pred = probe_pred[:, 0]
            probe_pred_f = probe_pred.float()
            probe_voc = probe_pred_f.permute(1, 0, 2).reshape(2, 2 * chunk)
            probe_mix = probe_x.float().permute(1, 0, 2).reshape(2, 2 * chunk)
            probe_ratio = compute_vocal_quality_ratio(
                probe_voc,
                probe_mix,
                sr=in_sr,
                min_rms_dbfs=-38.0,
                min_v2m_db=-24.0,
            )
            if probe_ratio < 0.06:
                return _empty_out(-1.0)
            probe_w = probe_pred_f * self.ola_win.view(1, 1, -1)
            min_probe_pow = 10.0 ** (-38.0 / 10.0)
            for bi, idx in enumerate(probe_indices):
                pred_cache[idx] = probe_w[bi]
                if float(probe_pred_f[bi].square().mean().item()) >= min_probe_pow:
                    probe_bonus_starts.append(max(0, starts[idx] - pad_left))

        cand_orig_starts = self._select_vocal_band_candidates_44k(
            mix_44k_dev,
            win_samples_in,
            max_candidates=max_candidates,
            probe_bonus_orig_starts=tuple(probe_bonus_starts),
        )
        if not cand_orig_starts:
            return _empty_out(0.0)

        needed_indices = sorted(
            {
                i
                for orig_st in cand_orig_starts
                for i, ws in enumerate(starts)
                if ws < (orig_st + pad_left + win_samples_in) and (ws + chunk) > (orig_st + pad_left)
            }
        )
        rem_indices = [i for i in needed_indices if i not in pred_cache]

        for b0 in range(0, len(rem_indices), self.window_batch_size):
            batch_indices = rem_indices[b0 : b0 + self.window_batch_size]
            batch_x = torch.stack([padded[:, starts[i] : starts[i] + chunk] for i in batch_indices], dim=0)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    pred = self.model(batch_x)
            else:
                pred = self.model(batch_x)
            if pred.ndim == 4:
                pred = pred[:, 0]
            pred_w = pred.float() * self.ola_win.view(1, 1, -1)
            for bi, idx in enumerate(batch_indices):
                pred_cache[idx] = pred_w[bi]

        out_acc = torch.zeros((2, total_len), dtype=torch.float32, device=self.device)
        win_acc = torch.zeros((total_len,), dtype=torch.float32, device=self.device)
        for idx in needed_indices:
            s = starts[idx]
            out_acc[:, s : s + chunk] += pred_cache[idx]
            win_acc[s : s + chunk] += self.ola_win

        voc_padded = out_acc / win_acc.clamp_min(1e-4).unsqueeze(0)
        voc_in_gpu = voc_padded[:, pad_left : pad_left + orig_len]

        # Batched phase-0 guard-band resampling to 48 kHz (exact match to full-song Resample)
        mix_guarded = F.pad(mix_44k_dev, (guard_in, guard_in)) if guard_in > 0 else mix_44k_dev
        voc_guarded = F.pad(voc_in_gpu, (guard_in, guard_in)) if guard_in > 0 else voc_in_gpu
        slice_len_in = win_samples_in + 2 * guard_in
        n_cand = len(cand_orig_starts)

        mix_slices = torch.stack([mix_guarded[:, st : st + slice_len_in] for st in cand_orig_starts], dim=0)
        voc_slices = torch.stack([voc_guarded[:, st : st + slice_len_in] for st in cand_orig_starts], dim=0)
        both_in = torch.cat([mix_slices, voc_slices], dim=0).reshape(4 * n_cand, slice_len_in)
        both_out = self._resampler_44k_to_48k(both_in).reshape(2 * n_cand, 2, -1)
        both_48k = both_out[:, :, guard_out : guard_out + win_samples_48k]
        mix_cand = both_48k[:n_cand]
        voc_cand = both_48k[n_cand:]
        bgm_cand = mix_cand - voc_cand

        # Song-level vocal activity ratio across all separated candidate segments
        voc_cat = voc_cand.permute(1, 0, 2).reshape(2, n_cand * win_samples_48k)
        mix_cat = mix_cand.permute(1, 0, 2).reshape(2, n_cand * win_samples_48k)
        active_ratio = compute_vocal_quality_ratio(voc_cat, mix_cat, sr=out_sr, min_secs=1)
        if active_ratio < 0.25:
            return _empty_out(active_ratio)

        # Per-window genuine singing gate (filters out instrumental interludes / guitar solos)
        valid_cis: list[tuple[int, float]] = []
        for ci in range(n_cand):
            v_mono = 0.5 * (voc_cand[ci, 0] + voc_cand[ci, 1])
            v_rms_db = 10.0 * math.log10(max(float(v_mono.square().mean().item()), 1e-10))
            if v_rms_db < -38.0:
                continue
            win_ratio = compute_vocal_quality_ratio(voc_cand[ci], mix_cand[ci], sr=out_sr, min_secs=1)
            if win_ratio < 0.25:
                continue
            valid_cis.append((ci, win_ratio))

        if not valid_cis:
            return _empty_out(active_ratio)

        if len(valid_cis) <= max_windows:
            kept_cis = [ci for ci, _r in valid_cis]
        else:
            # Select evenly across surviving candidates, preferring higher singing ratio within each bucket
            kept_set: list[int] = []
            for bi in range(max_windows):
                lo = (bi * len(valid_cis)) // max_windows
                hi = ((bi + 1) * len(valid_cis)) // max_windows
                bucket = valid_cis[lo:hi]
                best_ci = max(bucket, key=lambda x: x[1])[0]
                kept_set.append(best_ci)
            kept_cis = sorted(kept_set)

        self._last_selected_starts_48k = [(cand_orig_starts[ci] * step_out) // step_in for ci in kept_cis]
        idx_t = torch.tensor(kept_cis, dtype=torch.long, device=self.device)
        voc_out = voc_cand.index_select(0, idx_t)
        bgm_out = bgm_cand.index_select(0, idx_t)
        mix_out = mix_cand.index_select(0, idx_t)
        if return_on_device:
            return voc_out.contiguous(), bgm_out.contiguous(), mix_out.contiguous(), active_ratio
        return voc_out.cpu().contiguous(), bgm_out.cpu().contiguous(), mix_out.cpu().contiguous(), active_ratio


def compute_vocal_quality_ratio(
    voc_stereo: torch.Tensor,
    mix_stereo: torch.Tensor,
    sr: int = TARGET_SR,
    min_rms_dbfs: float = -36.0,
    min_v2m_db: float = -22.0,
    min_secs: int = 15,
) -> float:
    """Fraction of 1-second frames with genuine singing energy (filters out instrumentals/chops)."""
    n_secs = min(voc_stereo.shape[-1], mix_stereo.shape[-1]) // sr
    if n_secs < min_secs:
        return 0.0
    v = voc_stereo[:, : n_secs * sr].float().view(2, n_secs, sr)
    m = mix_stereo[:, : n_secs * sr].float().view(2, n_secs, sr)
    v_pow = v.square().mean(dim=(0, 2))
    m_pow = m.square().mean(dim=(0, 2)).clamp_min(1e-10)
    v_rms_db = 10.0 * torch.log10(v_pow.clamp_min(1e-10))
    v2m_db = 10.0 * torch.log10((v_pow / m_pow).clamp_min(1e-10))
    active = (v_rms_db >= min_rms_dbfs) & (v2m_db >= min_v2m_db) & (v2m_db <= -0.5)
    return float(active.float().mean().item())
