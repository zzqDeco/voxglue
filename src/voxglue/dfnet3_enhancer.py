# SPDX-License-Identifier: Apache-2.0
"""libDF-exact 48 kHz DeepFilterNet3 preprocessor (native C++ PyTorch GRU) for DFNet3-aligned training."""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DFNET3_ZIP_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/Rikorose/DeepFilterNet/main/models/DeepFilterNet3.zip",
    "https://github.com/Rikorose/DeepFilterNet/raw/main/models/DeepFilterNet3.zip",
)
DFNET3_ZIP_SHA256 = "49c52edc8947ae1f9bf50d81530beaf3a2c3245aeaf34b6f31ff535cd22284d2"

DF3_SAMPLE_RATE = 48_000
DF3_FFT_SIZE = 960
DF3_HOP_SIZE = 480
DF3_NB_ERB = 32
DF3_NB_DF = 96
DF3_ORDER = 5
DF3_LOOKAHEAD = 2
DF3_CONV_LOOKAHEAD = 2
DF3_NORM_ALPHA = 0.99
DF3_MEAN_INIT_MIN = -60.0
DF3_MEAN_INIT_MAX = -90.0
DF3_UNIT_INIT_MIN = 0.001
DF3_UNIT_INIT_MAX = 0.0001
DF3_ERB_WIDTHS: tuple[int, ...] = (
    2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 5, 5, 7,
    7, 8, 10, 12, 13, 15, 18, 20,
    24, 28, 31, 37, 42, 50, 56, 67,
)


def build_vorbis_window(fft_size: int = DF3_FFT_SIZE) -> torch.Tensor:
    """Exact `libDF` Vorbis window: `sin(pi/2 * sin^2(pi/2 * (i + 0.5) / (N/2)))`."""
    idx = torch.arange(fft_size, dtype=torch.float64)
    half_n = float(fft_size // 2)
    half_pi = 0.5 * math.pi
    s = torch.sin(half_pi * (idx + 0.5) / half_n)
    return torch.sin(half_pi * s * s).to(torch.float32)


def vorbis_stft_analyze(mono: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """Exact `libDF` streaming Vorbis STFT returning `(num_frames, 481)` complex spectrum."""
    orig_len = mono.shape[-1]
    fft_size = DF3_FFT_SIZE
    hop_size = DF3_HOP_SIZE
    padded_len = ((orig_len + fft_size + hop_size - 1) // hop_size) * hop_size
    num_frames = padded_len // hop_size
    # Prepend `fft_size - hop_size` (=480) leading zeros matching `analysisMem`
    padded = torch.zeros(hop_size + padded_len, dtype=torch.float32, device=mono.device)
    if orig_len > 0:
        padded[hop_size : hop_size + orig_len] = mono.float()
    frames = padded.unfold(0, fft_size, hop_size)[:num_frames] * window.to(mono.device)
    wnorm = 1.0 / float(fft_size)
    return torch.fft.rfft(frames, n=fft_size, dim=-1) * wnorm


def vorbis_istft_synthesize(spec: torch.Tensor, window: torch.Tensor, orig_len: int) -> torch.Tensor:
    """Exact `libDF` streaming Vorbis synthesis trimming the `480`-sample STFT latency."""
    num_frames = spec.shape[0]
    fft_size = DF3_FFT_SIZE
    hop_size = DF3_HOP_SIZE
    frames_out = torch.fft.irfft(spec * float(fft_size), n=fft_size, dim=-1) * window.to(spec.device)
    out = torch.zeros((num_frames + 1) * hop_size, dtype=torch.float32, device=spec.device)
    out[: num_frames * hop_size] += frames_out[:, :hop_size].reshape(-1)
    out[hop_size : (num_frames + 1) * hop_size] += frames_out[:, hop_size:].reshape(-1)
    trimmed = out[hop_size : hop_size + orig_len]
    if trimmed.shape[0] < orig_len:
        trimmed = F.pad(trimmed, (0, orig_len - trimmed.shape[0]))
    return torch.nan_to_num(trimmed, nan=0.0, posinf=0.0, neginf=0.0)


def extract_df3_features(
    spec: torch.Tensor,
    erb_widths: tuple[int, ...] = DF3_ERB_WIDTHS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes `libDF`-exact causal ERB & unit-norm features shifted by `conv_lookahead=2`.

    Returns:
      - `feat_erb_pad`:  `(1, 1, T + 2, 32)`
      - `feat_spec_pad`: `(1, 2, T + 6, 96)`
    """
    num_frames = spec.shape[0]
    spec_re = spec.real.cpu().numpy()
    spec_im = spec.imag.cpu().numpy()
    power = spec_re * spec_re + spec_im * spec_im

    # Band average power (T, 32) -> dB
    band_db = np.empty((num_frames, DF3_NB_ERB), dtype=np.float32)
    cursor = 0
    for b, w in enumerate(erb_widths):
        avg_e = power[:, cursor : cursor + w].mean(axis=1)
        band_db[:, b] = np.log10(avg_e + 1e-10) * 10.0
        cursor += w

    alpha = np.float32(DF3_NORM_ALPHA)
    one_minus = np.float32(1.0 - DF3_NORM_ALPHA)

    mean_state = np.linspace(DF3_MEAN_INIT_MIN, DF3_MEAN_INIT_MAX, DF3_NB_ERB, dtype=np.float32)
    raw_erb = np.empty_like(band_db)
    for t in range(num_frames):
        db_t = band_db[t]
        mean_state = db_t * one_minus + mean_state * alpha
        raw_erb[t] = (db_t - mean_state) * np.float32(1.0 / 40.0)

    low_re = spec_re[:, :DF3_NB_DF]
    low_im = spec_im[:, :DF3_NB_DF]
    low_mag = np.hypot(low_re, low_im)
    unit_state = np.linspace(DF3_UNIT_INIT_MIN, DF3_UNIT_INIT_MAX, DF3_NB_DF, dtype=np.float32)
    raw_spec_re = np.empty_like(low_re)
    raw_spec_im = np.empty_like(low_im)
    for t in range(num_frames):
        unit_state = low_mag[t] * one_minus + unit_state * alpha
        inv_sqrt = np.float32(1.0) / np.sqrt(np.maximum(unit_state, np.float32(1e-20)))
        raw_spec_re[t] = low_re[t] * inv_sqrt
        raw_spec_im[t] = low_im[t] * inv_sqrt

    # Shift left by `conv_lookahead=2` frames matching `ConstantPad2d((0, 0, -2, 2), 0.0)`
    la = DF3_CONV_LOOKAHEAD
    shifted_erb = np.zeros_like(raw_erb)
    shifted_re = np.zeros_like(raw_spec_re)
    shifted_im = np.zeros_like(raw_spec_im)
    if num_frames > la:
        shifted_erb[: num_frames - la] = raw_erb[la:]
        shifted_re[: num_frames - la] = raw_spec_re[la:]
        shifted_im[: num_frames - la] = raw_spec_im[la:]

    # Causal history prepadding (`+2` for ERB conv, `+6` for DF conv + df_convp)
    feat_erb_pad = np.zeros((1, 1, num_frames + 2, DF3_NB_ERB), dtype=np.float32)
    feat_erb_pad[0, 0, 2:, :] = shifted_erb
    feat_spec_pad = np.zeros((1, 2, num_frames + 6, DF3_NB_DF), dtype=np.float32)
    feat_spec_pad[0, 0, 6:, :] = shifted_re
    feat_spec_pad[0, 1, 6:, :] = shifted_im
    return torch.from_numpy(feat_erb_pad), torch.from_numpy(feat_spec_pad)


def _build_erb_fb_matrix(erb_widths: tuple[int, ...] = DF3_ERB_WIDTHS) -> torch.Tensor:
    """Builds `(481, 32)` float32 matrix mapping linear power spectrum bins to ERB band averages."""
    n_bins = sum(erb_widths)
    fb = torch.zeros((n_bins, len(erb_widths)), dtype=torch.float32)
    cursor = 0
    for b_idx, w in enumerate(erb_widths):
        fb[cursor : cursor + w, b_idx] = 1.0 / float(w)
        cursor += w
    return fb


def _parallel_ema_f64(
    x: torch.Tensor,
    init_state: torch.Tensor,
    alpha: float = DF3_NORM_ALPHA,
) -> torch.Tensor:
    """Exact O(log T) Kogge-Stone parallel associative scan for 1-pole causal EMA on CPU or CUDA."""
    x64 = x.to(torch.float64)
    a = float(np.float32(alpha))
    one_m = float(np.float32(1.0 - alpha))
    u = x64 * one_m
    u[:, 0, :] = u[:, 0, :] + a * init_state.to(device=x.device, dtype=torch.float64)
    t_len = u.shape[1]
    a_pow = a
    step = 1
    while step < t_len:
        u = torch.cat([u[:, :step, :], u[:, step:, :] + a_pow * u[:, :-step, :]], dim=1)
        a_pow = a_pow * a_pow
        step <<= 1
    return u.to(torch.float32)


def vorbis_stft_analyze_batch(mono_batch: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """Batched `libDF`-exact Vorbis STFT mapping `(B, N)` -> `(B, num_frames, 481)` complex on device."""
    bsz, orig_len = mono_batch.shape
    fft_size = DF3_FFT_SIZE
    hop_size = DF3_HOP_SIZE
    padded_len = ((orig_len + fft_size + hop_size - 1) // hop_size) * hop_size
    num_frames = padded_len // hop_size
    padded = torch.zeros((bsz, hop_size + padded_len), dtype=torch.float32, device=mono_batch.device)
    if orig_len > 0:
        padded[:, hop_size : hop_size + orig_len] = mono_batch.float()
    frames = padded.unfold(1, fft_size, hop_size)[:, :num_frames, :] * window.to(mono_batch.device)
    wnorm = 1.0 / float(fft_size)
    return torch.fft.rfft(frames, n=fft_size, dim=-1) * wnorm


def vorbis_istft_synthesize_batch(
    spec_batch: torch.Tensor, window: torch.Tensor, orig_len: int
) -> torch.Tensor:
    """Batched `libDF`-exact Vorbis synthesis mapping `(B, T, 481)` -> `(B, orig_len)` float32 on device."""
    bsz, num_frames, _ = spec_batch.shape
    fft_size = DF3_FFT_SIZE
    hop_size = DF3_HOP_SIZE
    frames_out = torch.fft.irfft(spec_batch * float(fft_size), n=fft_size, dim=-1) * window.to(spec_batch.device)
    out = torch.zeros((bsz, (num_frames + 1) * hop_size), dtype=torch.float32, device=spec_batch.device)
    out[:, : num_frames * hop_size] += frames_out[:, :, :hop_size].reshape(bsz, -1)
    out[:, hop_size : (num_frames + 1) * hop_size] += frames_out[:, :, hop_size:].reshape(bsz, -1)
    trimmed = out[:, hop_size : hop_size + orig_len]
    if trimmed.shape[1] < orig_len:
        trimmed = F.pad(trimmed, (0, orig_len - trimmed.shape[1]))
    return torch.nan_to_num(trimmed, nan=0.0, posinf=0.0, neginf=0.0)


def extract_df3_features_batch(
    spec_batch: torch.Tensor,
    erb_fb: torch.Tensor | None = None,
    mean_init: torch.Tensor | None = None,
    unit_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU-native vectorized `libDF`-exact DF3 feature extractor for `(B, T, 481)` complex spectra.

    Returns:
      - `feat_erb_pad`:  `(B, 1, T + 2, 32)` on `spec_batch.device`
      - `feat_spec_pad`: `(B, 2, T + 6, 96)` on `spec_batch.device`
    """
    dev = spec_batch.device
    bsz, num_frames, _ = spec_batch.shape
    fb = _build_erb_fb_matrix().to(dev) if erb_fb is None else erb_fb.to(dev)
    m_init = (
        torch.linspace(DF3_MEAN_INIT_MIN, DF3_MEAN_INIT_MAX, DF3_NB_ERB, dtype=torch.float32, device=dev)
        if mean_init is None
        else mean_init.to(dev)
    )
    u_init = (
        torch.linspace(DF3_UNIT_INIT_MIN, DF3_UNIT_INIT_MAX, DF3_NB_DF, dtype=torch.float32, device=dev)
        if unit_init is None
        else unit_init.to(dev)
    )

    power = spec_batch.real.square() + spec_batch.imag.square()
    band_db = torch.log10(torch.matmul(power, fb) + 1e-10) * 10.0
    mean_seq = _parallel_ema_f64(band_db, m_init, DF3_NORM_ALPHA)
    raw_erb = (band_db - mean_seq) * (1.0 / 40.0)

    low_re = spec_batch.real[:, :, :DF3_NB_DF]
    low_im = spec_batch.imag[:, :, :DF3_NB_DF]
    low_mag = torch.hypot(low_re, low_im)
    unit_seq = _parallel_ema_f64(low_mag, u_init, DF3_NORM_ALPHA)
    inv_sqrt = torch.rsqrt(unit_seq.clamp_min(1e-20))
    raw_re = low_re * inv_sqrt
    raw_im = low_im * inv_sqrt

    la = DF3_CONV_LOOKAHEAD
    feat_erb_pad = torch.zeros((bsz, 1, num_frames + 2, DF3_NB_ERB), dtype=torch.float32, device=dev)
    feat_spec_pad = torch.zeros((bsz, 2, num_frames + 6, DF3_NB_DF), dtype=torch.float32, device=dev)
    if num_frames > la:
        n_valid = num_frames - la
        feat_erb_pad[:, 0, 2 : 2 + n_valid, :] = raw_erb[:, la:, :]
        feat_spec_pad[:, 0, 6 : 6 + n_valid, :] = raw_re[:, la:, :]
        feat_spec_pad[:, 1, 6 : 6 + n_valid, :] = raw_im[:, la:, :]
    return feat_erb_pad, feat_spec_pad


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_dfnet3_zip(cache_dir: Path) -> Path:
    """Downloads and SHA-256-verifies upstream `DeepFilterNet3.zip` (`MIT OR Apache-2.0`)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / "DeepFilterNet3.zip"
    if dest.is_file() and _sha256_file(dest) == DFNET3_ZIP_SHA256:
        return dest

    last_err: Exception | None = None
    tmp = dest.with_suffix(".zip.part")
    for url in DFNET3_ZIP_URLS:
        try:
            print(f"[voxglue.dfnet3] downloading {url} -> {dest}")
            req = urllib.request.Request(url, headers={"User-Agent": "VoxGlue/0.1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
                while buf := resp.read(1024 * 1024):
                    out.write(buf)
            digest = _sha256_file(tmp)
            if digest != DFNET3_ZIP_SHA256:
                raise RuntimeError(f"SHA-256 mismatch: expected {DFNET3_ZIP_SHA256}, got {digest}")
            os.replace(tmp, dest)
            print(f"[voxglue.dfnet3] verified DeepFilterNet3.zip SHA-256: {digest}")
            return dest
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink()
    raise RuntimeError(f"Failed to download DeepFilterNet3.zip from all mirrors: {last_err}")


def _load_dfnet3_state_dict(zip_path: Path) -> dict[str, torch.Tensor]:
    with tempfile.TemporaryDirectory(prefix="voxglue_df3_") as tmp_str:
        tmp_dir = Path(tmp_str)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_dir)
        ckpts = sorted(tmp_dir.rglob("*.ckpt.best"))
        if not ckpts:
            raise RuntimeError(f"No *.ckpt.best found in {zip_path}")
        ckpt = torch.load(ckpts[0], map_location="cpu", weights_only=False)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        if isinstance(sd, dict) and "enc.erb_conv0.1.weight" not in sd:
            for val in sd.values():
                if isinstance(val, dict) and "enc.erb_conv0.1.weight" in val:
                    sd = val
                    break
        if not isinstance(sd, dict) or "enc.erb_conv0.1.weight" not in sd:
            raise RuntimeError("Unexpected DeepFilterNet3 checkpoint structure")
        return sd


class _GroupedLinear(nn.Module):
    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.groups, self.in_per_group, self.out_per_group = weight.shape
        self.register_buffer("weight", weight.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        xg = x.view(b, t, self.groups, self.in_per_group)
        out = torch.matmul(xg.unsqueeze(-2), self.weight.unsqueeze(0).unsqueeze(0)).squeeze(-2)
        return out.reshape(b, t, self.groups * self.out_per_group)


def _fuse_conv_bn(sd: dict[str, torch.Tensor], conv_key: str, bn_prefix: str) -> tuple[torch.Tensor, torch.Tensor]:
    cw = sd[conv_key]
    bw = sd[f"{bn_prefix}.weight"]
    bb = sd[f"{bn_prefix}.bias"]
    brm = sd[f"{bn_prefix}.running_mean"]
    brv = sd[f"{bn_prefix}.running_var"]
    scale = bw * torch.rsqrt(brv + 1e-5)
    return cw * scale.view(-1, 1, 1, 1), bb - brm * scale


def _make_single_conv(
    sd: dict[str, torch.Tensor],
    prefix: str,
    in_ch: int,
    *,
    stride_f: int = 1,
    pad_f: int = 0,
    act: str = "relu",
    has_pad_layer: bool = False,
) -> nn.Module:
    idx = 1 if has_pad_layer else 0
    fw, fb = _fuse_conv_bn(sd, f"{prefix}.{idx}.weight", f"{prefix}.{idx + 1}")
    out_ch, in_per_g, kt, kf = fw.shape
    conv = nn.Conv2d(in_ch, out_ch, (kt, kf), stride=(1, stride_f), padding=(0, pad_f), groups=in_ch // in_per_g, bias=True)
    conv.weight.data.copy_(fw)
    conv.bias.data.copy_(fb)
    return nn.Sequential(conv, nn.Sigmoid() if act == "sigmoid" else nn.ReLU())


def _make_sep_conv(
    sd: dict[str, torch.Tensor],
    prefix: str,
    in_ch: int,
    *,
    stride_f: int = 1,
    pad_f: int = 1,
    act: str | None = "relu",
    has_pad_layer: bool = False,
) -> nn.Module:
    idx = 1 if has_pad_layer else 0
    dw_w = sd[f"{prefix}.{idx}.weight"]
    dw_out, dw_in_g, kt, kf = dw_w.shape
    dw = nn.Conv2d(in_ch, dw_out, (kt, kf), stride=(1, stride_f), padding=(0, pad_f), groups=in_ch // dw_in_g, bias=False)
    dw.weight.data.copy_(dw_w)
    pw_w, pw_b = _fuse_conv_bn(sd, f"{prefix}.{idx + 1}.weight", f"{prefix}.{idx + 2}")
    pw = nn.Conv2d(pw_w.shape[1], pw_w.shape[0], kernel_size=1, bias=True)
    pw.weight.data.copy_(pw_w)
    pw.bias.data.copy_(pw_b)
    layers: list[nn.Module] = [dw, pw]
    if act == "relu":
        layers.append(nn.ReLU())
    elif act == "sigmoid":
        layers.append(nn.Sigmoid())
    return nn.Sequential(*layers)


def _make_sep_tconv(sd: dict[str, torch.Tensor], prefix: str) -> nn.Module:
    dw_w = sd[f"{prefix}.0.weight"]
    in_ch, out_g, kt, kf = dw_w.shape
    dw = nn.ConvTranspose2d(
        in_ch, in_ch, (kt, kf), stride=(1, 2), padding=(0, 1), output_padding=(0, 1), groups=in_ch // out_g, bias=False
    )
    dw.weight.data.copy_(dw_w)
    pw_w, pw_b = _fuse_conv_bn(sd, f"{prefix}.1.weight", f"{prefix}.2")
    pw = nn.Conv2d(pw_w.shape[1], pw_w.shape[0], kernel_size=1, bias=True)
    pw.weight.data.copy_(pw_w)
    pw.bias.data.copy_(pw_b)
    return nn.Sequential(dw, pw, nn.ReLU())


def _make_native_gru(sd: dict[str, torch.Tensor], prefix: str, num_layers: int) -> nn.GRU:
    in_size = int(sd[f"{prefix}.weight_ih_l0"].shape[1])
    hidden_size = int(sd[f"{prefix}.weight_hh_l0"].shape[1])
    gru = nn.GRU(in_size, hidden_size, num_layers=num_layers, batch_first=True)
    with torch.no_grad():
        for layer in range(num_layers):
            getattr(gru, f"weight_ih_l{layer}").copy_(sd[f"{prefix}.weight_ih_l{layer}"])
            getattr(gru, f"weight_hh_l{layer}").copy_(sd[f"{prefix}.weight_hh_l{layer}"])
            getattr(gru, f"bias_ih_l{layer}").copy_(sd[f"{prefix}.bias_ih_l{layer}"])
            getattr(gru, f"bias_hh_l{layer}").copy_(sd[f"{prefix}.bias_hh_l{layer}"])
    return gru


class DFNet3FullTrackModel(nn.Module):
    """Exact DeepFilterNet3 forward graph using native C++ `torch.nn.GRU` for fast whole-song inference."""

    def __init__(self, sd: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.erb_conv0 = _make_single_conv(sd, "enc.erb_conv0", 1, pad_f=1, act="relu", has_pad_layer=True)
        self.erb_conv1 = _make_sep_conv(sd, "enc.erb_conv1", 64, stride_f=2, pad_f=1, act="relu")
        self.erb_conv2 = _make_sep_conv(sd, "enc.erb_conv2", 64, stride_f=2, pad_f=1, act="relu")
        self.erb_conv3 = _make_sep_conv(sd, "enc.erb_conv3", 64, stride_f=1, pad_f=1, act="relu")

        self.df_conv0 = _make_sep_conv(sd, "enc.df_conv0", 2, stride_f=1, pad_f=1, act="relu", has_pad_layer=True)
        self.df_conv1 = _make_sep_conv(sd, "enc.df_conv1", 64, stride_f=2, pad_f=1, act="relu")
        self.df_fc_emb = _GroupedLinear(sd["enc.df_fc_emb.0.weight"])

        self.enc_lin_in = _GroupedLinear(sd["enc.emb_gru.linear_in.0.weight"])
        self.enc_gru = _make_native_gru(sd, "enc.emb_gru.gru", num_layers=1)
        self.enc_lin_out = _GroupedLinear(sd["enc.emb_gru.linear_out.0.weight"])

        self.erb_lin_in = _GroupedLinear(sd["erb_dec.emb_gru.linear_in.0.weight"])
        self.erb_gru = _make_native_gru(sd, "erb_dec.emb_gru.gru", num_layers=2)
        self.erb_lin_out = _GroupedLinear(sd["erb_dec.emb_gru.linear_out.0.weight"])
        self.conv3p = _make_single_conv(sd, "erb_dec.conv3p", 64, pad_f=0, act="relu")
        self.convt3 = _make_sep_conv(sd, "erb_dec.convt3", 64, stride_f=1, pad_f=1, act="relu")
        self.conv2p = _make_single_conv(sd, "erb_dec.conv2p", 64, pad_f=0, act="relu")
        self.convt2 = _make_sep_tconv(sd, "erb_dec.convt2")
        self.conv1p = _make_single_conv(sd, "erb_dec.conv1p", 64, pad_f=0, act="relu")
        self.convt1 = _make_sep_tconv(sd, "erb_dec.convt1")
        self.conv0p = _make_single_conv(sd, "erb_dec.conv0p", 64, pad_f=0, act="relu")
        self.conv0_out = _make_single_conv(sd, "erb_dec.conv0_out", 64, pad_f=1, act="sigmoid")

        self.df_convp = _make_sep_conv(sd, "df_dec.df_convp", 64, stride_f=1, pad_f=0, act="relu", has_pad_layer=True)
        self.df_lin_in = _GroupedLinear(sd["df_dec.df_gru.linear_in.0.weight"])
        self.df_gru = _make_native_gru(sd, "df_dec.df_gru.gru", num_layers=2)
        self.df_skip = _GroupedLinear(sd["df_dec.df_skip.weight"])
        self.df_out = _GroupedLinear(sd["df_dec.df_out.0.weight"])

    @torch.no_grad()
    def forward_batch(
        self,
        feat_erb_pad: torch.Tensor,
        feat_spec_pad: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = feat_erb_pad.shape[0]
        t_steps = feat_erb_pad.shape[2] - 2
        e0 = self.erb_conv0(feat_erb_pad)
        e1 = self.erb_conv1(e0)
        e2 = self.erb_conv2(e1)
        e3 = self.erb_conv3(e2)

        c0_ext = self.df_conv0(feat_spec_pad)
        c0 = c0_ext[:, :, 4:, :]
        c1 = self.df_conv1(c0)
        cemb = F.relu(self.df_fc_emb(c1.permute(0, 2, 3, 1).reshape(bsz, t_steps, 48 * 64)))

        emb = e3.permute(0, 2, 3, 1).reshape(bsz, t_steps, 8 * 64) + cemb
        emb_g, _ = self.enc_gru(F.relu(self.enc_lin_in(emb)))
        emb = F.relu(self.enc_lin_out(emb_g))

        ed_g, _ = self.erb_gru(F.relu(self.erb_lin_in(emb)))
        ed_emb = F.relu(self.erb_lin_out(ed_g)).view(bsz, t_steps, 8, 64).permute(0, 3, 1, 2)
        d3 = self.convt3(self.conv3p(e3) + ed_emb)
        d2 = self.convt2(self.conv2p(e2) + d3)
        d1 = self.convt1(self.conv1p(e1) + d2)
        erb_mask = self.conv0_out(self.conv0p(e0) + d1).squeeze(1)  # (B, T, 32)

        dd_g, _ = self.df_gru(F.relu(self.df_lin_in(emb)))
        dd_c = dd_g + self.df_skip(emb)
        c0p = self.df_convp(c0_ext).permute(0, 2, 3, 1)
        df_coefs = torch.tanh(self.df_out(dd_c)).view(bsz, t_steps, DF3_NB_DF, 10) + c0p  # (B, T, 96, 10)
        return erb_mask, df_coefs

    @torch.no_grad()
    def forward(
        self,
        feat_erb_pad: torch.Tensor,
        feat_spec_pad: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        erb_mask, df_coefs = self.forward_batch(feat_erb_pad, feat_spec_pad)
        return erb_mask.squeeze(0), df_coefs.squeeze(0)


class DFNet3Enhancer:
    """Offline 48 kHz DeepFilterNet3 enhancer matching Singee's Apple & Android pipelines."""

    def __init__(self, cache_dir: Path, device: str = "cpu") -> None:
        zip_path = ensure_dfnet3_zip(cache_dir)
        sd = _load_dfnet3_state_dict(zip_path)
        self.device = torch.device(device)
        self.model = DFNet3FullTrackModel(sd).to(self.device).eval()
        self.window = build_vorbis_window(DF3_FFT_SIZE)
        band_of_bin: list[int] = []
        for idx, w in enumerate(DF3_ERB_WIDTHS):
            band_of_bin.extend([idx] * w)
        self.high_band_idx = torch.tensor(band_of_bin[DF3_NB_DF:], dtype=torch.long)
        self.window_dev = self.window.to(self.device)
        self.high_band_idx_dev = self.high_band_idx.to(self.device)
        self.erb_fb_dev = _build_erb_fb_matrix().to(self.device)
        self.mean_init_dev = torch.linspace(
            DF3_MEAN_INIT_MIN, DF3_MEAN_INIT_MAX, DF3_NB_ERB, dtype=torch.float32, device=self.device
        )
        self.unit_init_dev = torch.linspace(
            DF3_UNIT_INIT_MIN, DF3_UNIT_INIT_MAX, DF3_NB_DF, dtype=torch.float32, device=self.device
        )

    @torch.no_grad()
    def enhance_batch(self, mono_batch_48k: torch.Tensor) -> torch.Tensor:
        """Runs exact 48 kHz DeepFilterNet3 enhancement on a batch `(B, N)` entirely on `self.device`."""
        bsz, orig_len = mono_batch_48k.shape
        if bsz == 0 or orig_len == 0:
            return mono_batch_48k.to(self.device, dtype=torch.float32).clone()

        x = mono_batch_48k.to(self.device, dtype=torch.float32, non_blocking=True)
        peaks = x.abs().amax(dim=-1, keepdim=True)
        finite = torch.isfinite(peaks)
        need_gain = finite & (peaks >= 1e-4) & (peaks < 0.5)
        pre_gain = torch.where(
            need_gain,
            (0.5 / peaks.clamp_min(1e-4)).clamp_max(16.0),
            torch.ones_like(peaks),
        )
        scaled = x * pre_gain

        spec_b = vorbis_stft_analyze_batch(scaled, self.window_dev)  # (B, T, 481) complex
        feat_erb_pad, feat_spec_pad = extract_df3_features_batch(
            spec_b,
            erb_fb=self.erb_fb_dev,
            mean_init=self.mean_init_dev,
            unit_init=self.unit_init_dev,
        )
        erb_mask, df_coefs = self.model.forward_batch(feat_erb_pad, feat_spec_pad)
        erb_mask = erb_mask.clamp(0.0, 1.0)

        # Batched 5-tap complex Deep Filtering on bins [0 .. 96) directly on GPU
        spec_low_pad = F.pad(spec_b[:, :, :DF3_NB_DF], (0, 0, 2, 2))
        spec_win = spec_low_pad.unfold(1, DF3_ORDER, 1)  # (B, T, 96, 5) complex
        coefs_c = torch.complex(df_coefs[..., 0::2], df_coefs[..., 1::2])  # (B, T, 96, 5)
        out_low = (spec_win * coefs_c).sum(dim=-1)

        high_gains = erb_mask[:, :, self.high_band_idx_dev]
        out_high = spec_b[:, :, DF3_NB_DF:] * high_gains
        out_spec = torch.cat([out_low, out_high], dim=-1)

        enhanced = vorbis_istft_synthesize_batch(out_spec, self.window_dev, orig_len)
        return enhanced * (1.0 / pre_gain)

    @torch.no_grad()
    def enhance_mono(self, mono_48k: torch.Tensor) -> torch.Tensor:
        """Runs exact 48 kHz DeepFilterNet3 enhancement on a 1-D mono waveform."""
        orig_len = mono_48k.shape[-1]
        if orig_len == 0:
            return mono_48k.clone()

        peak = float(mono_48k.abs().max().item())
        pre_gain = min(16.0, 0.5 / peak) if (math.isfinite(peak) and 1e-4 <= peak < 0.5) else 1.0
        scaled = mono_48k.float() * pre_gain if pre_gain > 1.0 else mono_48k.float()

        spec = vorbis_stft_analyze(scaled, self.window)  # (T, 481) complex
        feat_erb_pad, feat_spec_pad = extract_df3_features(spec)
        erb_mask, df_coefs = self.model(
            feat_erb_pad.to(self.device),
            feat_spec_pad.to(self.device),
        )
        erb_mask = erb_mask.cpu().clamp(0.0, 1.0)
        df_coefs = df_coefs.cpu()

        # Vectorized 5-tap complex Deep Filtering on bins [0 .. 96)
        spec_low_pad = F.pad(spec[:, :DF3_NB_DF], (0, 0, 2, 2))  # startOffset = -2 .. +2
        spec_win = spec_low_pad.unfold(0, DF3_ORDER, 1)  # (T, 96, 5) complex
        coefs_c = torch.complex(df_coefs[:, :, 0::2], df_coefs[:, :, 1::2])  # (T, 96, 5)
        out_low = (spec_win * coefs_c).sum(dim=-1)

        # ERB mask on bins [96 .. 481)
        high_gains = erb_mask[:, self.high_band_idx]
        out_high = spec[:, DF3_NB_DF:] * high_gains
        out_spec = torch.cat([out_low, out_high], dim=-1)

        enhanced = vorbis_istft_synthesize(out_spec, self.window, orig_len)
        if pre_gain > 1.0:
            enhanced = enhanced * (1.0 / pre_gain)
        return enhanced


def simulate_pre_dfnet3_capture(
    vocal_mono: torch.Tensor,
    bgm_mono: torch.Tensor,
    sr: int,
    seed: int,
) -> torch.Tensor:
    """Simulates realistic pre-DFNet3 capture (mic tilt, <12ms desk tap, faint BGM bleed & room noise)."""
    rng = np.random.default_rng(seed)
    n = vocal_mono.shape[-1]
    x = vocal_mono.float().clone()

    # 1. Consumer/phone/AirPods mic tilt (±3.5 dB) + gentle high-shelf rolloff (7.5..14 kHz)
    n_fft = 2048
    hop = 512
    win = torch.hann_window(n_fft)
    freqs = torch.linspace(0.0, float(sr) * 0.5, n_fft // 2 + 1)
    log_f = torch.log2(freqs.clamp_min(20.0) / 1000.0)
    tilt_db = float(rng.uniform(-3.5, 3.5))
    hi_cut_hz = float(rng.uniform(7500.0, 14000.0))
    hi_cut_db = float(rng.uniform(0.0, 5.0))
    eq_db = (tilt_db * (log_f / 3.0) - hi_cut_db * torch.sigmoid((freqs - hi_cut_hz) / 1500.0)).clamp(-10.0, 8.0)
    eq_lin = torch.pow(10.0, eq_db / 20.0).unsqueeze(-1)
    sp = torch.stft(x, n_fft=n_fft, hop_length=hop, window=win, center=True, return_complex=True)
    x = torch.istft(sp * eq_lin, n_fft=n_fft, hop_length=hop, window=win, center=True, length=n)

    # 2. Ultra-short <12 ms desk/phone near-field comb tap (no long 350ms hall tail!)
    delay_samples = int(rng.integers(int(0.002 * sr), int(0.012 * sr)))
    tap_gain = float(rng.uniform(0.06, 0.18)) * (1.0 if rng.random() > 0.5 else -1.0)
    if delay_samples < n:
        x_ref = x.clone()
        x[delay_samples:] = x[delay_samples:] + tap_gain * x_ref[:-delay_samples]

    # 3. Faint accompaniment bleed (-34..-21 dB relative to vocal RMS) + subtle ambient noise
    v_rms = float(x.square().mean().sqrt().item())
    if v_rms > 1e-4:
        b_len = min(n, bgm_mono.shape[-1])
        b_rms = float(bgm_mono[:b_len].square().mean().sqrt().item())
        if b_rms > 1e-5:
            bleed_db = float(rng.uniform(-34.0, -21.0))
            bleed_gain = (v_rms / b_rms) * (10.0 ** (bleed_db / 20.0))
            x[:b_len] = x[:b_len] + bleed_gain * bgm_mono[:b_len].float()

        noise_db = float(rng.uniform(-40.0, -27.0))
        raw_noise = torch.from_numpy(rng.standard_normal(n).astype(np.float32))
        # Gentle 1/f pink-ish tilt via 1-pole LPF proxy
        n_sp = torch.fft.rfft(raw_noise)
        n_f = torch.linspace(1.0, float(sr) * 0.5, n_sp.shape[0])
        n_pink = torch.fft.irfft(n_sp / torch.sqrt(n_f / 200.0).clamp_min(1.0), n=n)
        n_rms = float(n_pink.square().mean().sqrt().item())
        if n_rms > 1e-7:
            x = x + n_pink * ((v_rms / n_rms) * (10.0 ** (noise_db / 20.0)))

    peak = float(x.abs().max().item())
    if peak > 0.98:
        x = x * (0.98 / peak)
    return x


@torch.no_grad()
def simulate_pre_dfnet3_capture_batch(
    vocal_batch: torch.Tensor,
    bgm_batch: torch.Tensor,
    sr: int,
    seeds: list[int],
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Batched GPU-native realistic pre-DFNet3 capture simulation over `(B, N)` mono windows."""
    dev = torch.device(device) if device is not None else vocal_batch.device
    bsz, n = vocal_batch.shape
    if bsz == 0 or n == 0:
        return vocal_batch.to(dev, dtype=torch.float32).clone()

    x = vocal_batch.to(dev, dtype=torch.float32, non_blocking=True).clone()
    bgm = bgm_batch.to(dev, dtype=torch.float32, non_blocking=True)

    tilt_dbs: list[float] = []
    hi_cut_hzs: list[float] = []
    hi_cut_dbs: list[float] = []
    delay_samples_list: list[int] = []
    tap_gains: list[float] = []
    bleed_dbs: list[float] = []
    noise_dbs: list[float] = []
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        tilt_dbs.append(float(rng.uniform(-3.5, 3.5)))
        hi_cut_hzs.append(float(rng.uniform(7500.0, 14000.0)))
        hi_cut_dbs.append(float(rng.uniform(0.0, 5.0)))
        delay_samples_list.append(int(rng.integers(int(0.002 * sr), int(0.012 * sr))))
        tap_gains.append(float(rng.uniform(0.06, 0.18)) * (1.0 if rng.random() > 0.5 else -1.0))
        bleed_dbs.append(float(rng.uniform(-34.0, -21.0)))
        noise_dbs.append(float(rng.uniform(-40.0, -27.0)))

    # 1. Batched mic tilt & high-shelf rolloff on device
    n_fft = 2048
    hop = 512
    win = torch.hann_window(n_fft, device=dev, dtype=torch.float32)
    freqs = torch.linspace(0.0, float(sr) * 0.5, n_fft // 2 + 1, device=dev, dtype=torch.float32).unsqueeze(0)
    log_f = torch.log2(freqs.clamp_min(20.0) / 1000.0)
    tilt_t = torch.tensor(tilt_dbs, device=dev, dtype=torch.float32).unsqueeze(1)
    hi_hz_t = torch.tensor(hi_cut_hzs, device=dev, dtype=torch.float32).unsqueeze(1)
    hi_db_t = torch.tensor(hi_cut_dbs, device=dev, dtype=torch.float32).unsqueeze(1)
    eq_db = (tilt_t * (log_f / 3.0) - hi_db_t * torch.sigmoid((freqs - hi_hz_t) / 1500.0)).clamp(-10.0, 8.0)
    eq_lin = torch.pow(10.0, eq_db / 20.0).unsqueeze(-1)  # (B, F, 1)
    sp = torch.stft(x, n_fft=n_fft, hop_length=hop, window=win, center=True, return_complex=True)
    x = torch.istft(sp * eq_lin, n_fft=n_fft, hop_length=hop, window=win, center=True, length=n)

    # 2. Per-item <12 ms near-field comb tap on device
    x_ref = x.clone()
    for i in range(bsz):
        d = delay_samples_list[i]
        if d < n:
            x[i, d:] = x[i, d:] + tap_gains[i] * x_ref[i, :-d]

    # 3. Batched accompaniment bleed + 1/f pink ambient noise on device
    v_rms = x.square().mean(dim=-1, keepdim=True).sqrt()  # (B, 1)
    active = v_rms > 1e-4
    b_len = min(n, bgm.shape[-1])
    b_rms = bgm[:, :b_len].square().mean(dim=-1, keepdim=True).sqrt()
    bleed_lin = torch.pow(10.0, torch.tensor(bleed_dbs, device=dev, dtype=torch.float32).unsqueeze(1) / 20.0)
    bleed_gain = torch.where(active & (b_rms > 1e-5), (v_rms / b_rms.clamp_min(1e-5)) * bleed_lin, torch.zeros_like(v_rms))
    x[:, :b_len] = x[:, :b_len] + bleed_gain * bgm[:, :b_len]

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seeds[0] ^ 0x5A17) & 0x7FFFFFFF)
    raw_noise = torch.randn((bsz, n), device=dev, dtype=torch.float32, generator=gen)
    n_sp = torch.fft.rfft(raw_noise, dim=-1)
    n_f = torch.linspace(1.0, float(sr) * 0.5, n_sp.shape[-1], device=dev, dtype=torch.float32).unsqueeze(0)
    n_pink = torch.fft.irfft(n_sp / torch.sqrt(n_f / 200.0).clamp_min(1.0), n=n, dim=-1)
    n_rms = n_pink.square().mean(dim=-1, keepdim=True).sqrt()
    noise_lin = torch.pow(10.0, torch.tensor(noise_dbs, device=dev, dtype=torch.float32).unsqueeze(1) / 20.0)
    noise_gain = torch.where(active & (n_rms > 1e-7), (v_rms / n_rms.clamp_min(1e-7)) * noise_lin, torch.zeros_like(v_rms))
    x = x + n_pink * noise_gain

    peaks = x.abs().amax(dim=-1, keepdim=True)
    x = torch.where(peaks > 0.98, x * (0.98 / peaks.clamp_min(0.98)), x)
    return x


def prepare_dfnet3_stems_for_directory(
    wav_root: Path,
    cache_dir: Path,
    device: str = "cpu",
    num_threads: int = 4,
) -> int:
    """Generates `vocals_dfnet3.wav` for every song folder under `wav_root` (idempotent)."""
    import soundfile as sf

    if device == "cpu":
        torch.set_num_threads(max(1, num_threads))

    song_dirs: list[Path] = []
    for d in sorted(p for p in wav_root.rglob("*") if p.is_dir()):
        if (d / "vocals.wav").is_file() and (d / "accompaniment.wav").is_file():
            song_dirs.append(d)

    if not song_dirs:
        raise RuntimeError(f"No song directories with vocals.wav + accompaniment.wav found under {wav_root}")

    todo = [d for d in song_dirs if not ((d / "vocals_dfnet3.wav").is_file() and (d / "vocals_dfnet3.wav").stat().st_size > 1024)]
    if not todo:
        print(f"[voxglue.dfnet3] all {len(song_dirs)} tracks already have vocals_dfnet3.wav")
        return len(song_dirs)

    print(f"[voxglue.dfnet3] preparing vocals_dfnet3.wav for {len(todo)}/{len(song_dirs)} tracks on device={device} (threads={num_threads})")
    enhancer = DFNet3Enhancer(cache_dir=cache_dir, device=device)
    t_start = time.perf_counter()

    for idx, d in enumerate(todo, start=1):
        voc_np, sr_v = sf.read(str(d / "vocals.wav"), dtype="float32", always_2d=True)
        bgm_np, sr_b = sf.read(str(d / "accompaniment.wav"), dtype="float32", always_2d=True)
        voc_mono = torch.from_numpy(voc_np.mean(axis=1))
        bgm_mono = torch.from_numpy(bgm_np.mean(axis=1))

        if sr_v != DF3_SAMPLE_RATE:
            import torchaudio

            voc_mono = torchaudio.functional.resample(voc_mono, orig_freq=sr_v, new_freq=DF3_SAMPLE_RATE)
        if sr_b != DF3_SAMPLE_RATE:
            import torchaudio

            bgm_mono = torchaudio.functional.resample(bgm_mono, orig_freq=sr_b, new_freq=DF3_SAMPLE_RATE)

        seed = int(hashlib.sha256(f"df3:{d.parent.name}/{d.name}".encode("utf-8")).hexdigest()[:8], 16)
        captured = simulate_pre_dfnet3_capture(voc_mono, bgm_mono, DF3_SAMPLE_RATE, seed=seed)
        cleaned = enhancer.enhance_mono(captured)

        # Write atomically as 2-channel identical FLOAT WAV so scan_multitrack_directory reads uniformly
        out_path = d / "vocals_dfnet3.wav"
        tmp_path = d / ".vocals_dfnet3.wav.tmp"
        arr = cleaned.numpy()
        try:
            sf.write(
                str(tmp_path),
                np.stack([arr, arr], axis=1),
                DF3_SAMPLE_RATE,
                subtype="FLOAT",
                format="WAV",
            )
            tmp_path.replace(out_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

        if idx == 1 or idx % 10 == 0 or idx == len(todo):
            elapsed = time.perf_counter() - t_start
            rate = idx / max(elapsed, 1e-3)
            eta = (len(todo) - idx) / max(rate, 1e-3)
            print(
                f"[voxglue.dfnet3] {idx}/{len(todo)} done ({d.parent.name}/{d.name}) "
                f"| elapsed={elapsed:.1f}s | eta={eta:.1f}s",
                flush=True,
            )

    return len(song_dirs)
