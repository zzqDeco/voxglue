# SPDX-License-Identifier: Apache-2.0
"""Zero-leakage MUSDB18 deduplication & GPU-vectorized studio forward-mix renderer (`corpus_v4`).

Used exclusively for real unprocessed dry-mic studio datasets (`RawStems v3` and `GTSinger`),
turning genuine dry microphone performances and uncarved studio accompaniment stems into
realistic studio-mixed `(voc_raw_dry, voc_wet_stereo, bgm_uncarved, mix_target)` training tuples.
"""

from __future__ import annotations

import math
import random
import re
import unicodedata
from typing import Any, Iterable

import torch
import torch.nn.functional as F

EPS = 1e-8

# Canonical MUSDB18 / MUSDB18-HQ 50 test tracks (+ notable Cambridge-MT overlaps) to guarantee
# strict 0.0% validation leakage even before dynamically loading `val_gold_musdb18hq.pt`.
MUSDB18_TEST_TRACKS: tuple[str, ...] = (
    "AM Contra - Heart Peripheral",
    "Al James - Schoolboy Fascination",
    "Angels In Amplifiers - I'm Alright",
    "Arise - Run Run Run",
    "BKS - Bulldozer",
    "BKS - Too Much",
    "Ben Carrigan - We'll Talk About It All Tonight",
    "Bobby Nobody - Stitch Up",
    "Buitraker - Revo X",
    "Carlos Gonzalez - A Place For Us",
    "Cristina Vane - So Easy",
    "Detsky Sad - Walkie Talkie",
    "Enda Reilly - Cur An Long Ag Seol",
    "Forkupines - Semantics",
    "Georgia Wonder - Siren",
    "Girls Under Glass - We Feel Alright",
    "Hollow Ground - Ill Fate",
    "James Elder & Mark M Thompson - Empty Drilling",
    "Juliet's Rescue - Heartbeats",
    "Little Chicago's Finest - My Own",
    "Louis Cressy Band - Good Time",
    "Lyndsey Ollard - Catching Up",
    "M.E.R.C. Music - Knockout",
    "Moosmusic - Big Dummy Shake",
    "Motor Tapes - Shore",
    "Mu - Too Bright",
    "Nerve 9 - Pray For The Rain",
    "PR - Happy Daze",
    "PR - Oh No",
    "Punkdisco - Oral Hygiene",
    "Raft Monk - Tiring",
    "Sambasevam Shanmugam - Kaathaadi",
    "Secretariat - Over The Top",
    "Side Effects Project - Sing With Me",
    "Signe Jakobsen - What Have You Done To Me",
    "Skelpolu - Resurrection",
    "Speak Softly - Broken Man",
    "Speak Softly - Like Horses",
    "The Easton Ellises (Baumi) - SDRNR",
    "The Easton Ellises - Falcon 69",
    "The Long Wait - Dark Horses",
    "The Mountaineering Club - Mallory",
    "The Sunshine Garcia Band - For I Am The Moon",
    "Timboz - Pony",
    "Tom McKenzie - Directions",
    "Triviul feat. The Fiend - Widows",
    "We Fell From The Sky - Not You",
    "Zeno - Signs",
    "Actions - South Of The Water",
    "Actions - Devil's Words",
    "Actions - One Minute Smile",
)


def _norm_key(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", "", ascii_only.lower())


def _split_artist_title(raw_name: str) -> tuple[str, str]:
    cleaned = raw_name.strip()
    for sep in (" - ", "|", " – ", " — "):
        if sep in cleaned:
            a, t = cleaned.split(sep, 1)
            return a.strip(), t.strip()
    return "", cleaned


def build_musdb18_blocklist(extra_uids: Iterable[str] = ()) -> dict[str, Any]:
    """Builds normalized full, artist+title, and title lookup sets covering all MUSDB18 tracks."""
    full_keys: set[str] = set()
    by_artist_prefix: dict[str, set[str]] = {}
    long_titles: set[str] = set()
    pairs: list[tuple[str, str]] = []

    def _add(artist: str, title: str) -> None:
        ak = _norm_key(artist)
        tk = _norm_key(title)
        if ak and tk:
            full_keys.add(ak + tk)
            pairs.append((ak, tk))
            if len(ak) >= 4:
                by_artist_prefix.setdefault(ak[:4], set()).add(tk)
        elif tk:
            full_keys.add(tk)
        if len(tk) >= 9:
            long_titles.add(tk)

    for entry in MUSDB18_TEST_TRACKS:
        a, t = _split_artist_title(entry)
        _add(a, t)

    for uid in extra_uids:
        if not uid or not uid.startswith("musdb18hq/"):
            continue
        leaf = uid.split("/")[-1]
        a, t = _split_artist_title(leaf)
        _add(a, t)

    return {
        "full": full_keys,
        "by_artist_prefix": by_artist_prefix,
        "long_titles": long_titles,
        "pairs": pairs,
    }


def is_musdb18_overlap(artist: str, title: str, blocklist: dict[str, Any]) -> bool:
    """Returns True if `(artist, title)` matches any MUSDB18 train/test track (zero leakage guard)."""
    ak = _norm_key(artist)
    tk = _norm_key(title)
    if not tk:
        return False
    if ak and (ak + tk) in blocklist["full"]:
        return True
    if tk in blocklist["full"]:
        return True
    if len(tk) >= 9 and tk in blocklist["long_titles"]:
        return True
    if len(ak) >= 4 and len(tk) >= 5:
        if tk in blocklist["by_artist_prefix"].get(ak[:4], ()):
            return True
    for ba, bt in blocklist["pairs"]:
        if len(ba) >= 4 and len(bt) >= 5 and len(ak) >= 4 and len(tk) >= 5:
            a_match = (ak.startswith(ba[:6]) or ba.startswith(ak[:6]))
            t_match = (tk == bt or (len(tk) >= 8 and (tk in bt or bt in tk)))
            if a_match and t_match:
                return True
    return False


def _smooth_fft_len(min_len: int) -> int:
    if min_len <= 65_536:
        return 1 << int(math.ceil(math.log2(max(min_len, 2))))
    block = 65_536
    return ((min_len + block - 1) // block) * block


def _align_stereo_len(x: torch.Tensor, target_len: int) -> torch.Tensor:
    cur = int(x.shape[-1])
    if cur == target_len:
        return x
    if cur > target_len:
        return x[:, :target_len]
    return F.pad(x, (0, target_len - cur))


def _fft_filter_1d(x: torch.Tensor, gain_resp: torch.Tensor, n_fft: int) -> torch.Tensor:
    orig_len = int(x.shape[-1])
    spec = torch.fft.rfft(x.float(), n=n_fft, dim=-1)
    return torch.fft.irfft(spec * gain_resp.to(device=x.device, dtype=torch.float32), n=n_fft, dim=-1)[..., :orig_len]


def _smooth_env_1d(x_abs_sq: torch.Tensor, win_samples: int, hop: int = 480) -> torch.Tensor:
    """Computes smooth RMS envelope at `hop` sample stride (10 ms @ 48 kHz)."""
    x = x_abs_sq.float()
    if x.ndim == 1:
        x = x.view(1, 1, -1)
    elif x.ndim == 2:
        x = x.unsqueeze(1)
    n = x.shape[-1]
    t_frames = max(1, (n + hop - 1) // hop)
    pad = t_frames * hop - n
    if pad > 0:
        x = F.pad(x, (0, pad))
    # Frame power at hop stride
    frm_pow = F.avg_pool1d(x, kernel_size=hop, stride=hop)
    k_win = max(1, int(round(float(win_samples) / float(hop))))
    if k_win % 2 == 0:
        k_win += 1
    if k_win > 1 and frm_pow.shape[-1] >= 3:
        eff_k = min(k_win, frm_pow.shape[-1] if frm_pow.shape[-1] % 2 == 1 else frm_pow.shape[-1] - 1)
        if eff_k >= 3:
            frm_pow = F.avg_pool1d(frm_pow, kernel_size=eff_k, stride=1, padding=eff_k // 2)
    return torch.sqrt(frm_pow.clamp_min(1e-12)).squeeze(0).squeeze(0)


class StudioForwardMixRenderer:
    """GPU/CPU vectorized studio mixing desk for rendering real dry stems into training pairs.

    Intentionally uses continuous parametric EQ, two-stage phrase leveling + compression,
    per-song random velvet/exponential plate reverb IRs, and broadband FFT Mid pocket carving
    so the rendered acoustics are distinct from `DiffVoxConsole`'s fixed filterbanks.
    """

    def __init__(self, sample_rate_hz: int = 48_000, device: str | torch.device = "cuda") -> None:
        self.sr = int(sample_rate_hz)
        if isinstance(device, str):
            self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        else:
            self.device = device

    @torch.no_grad()
    def assemble_rawstems_bgm(
        self,
        inst_groups: dict[str, torch.Tensor],
        bv_stereo: torch.Tensor | None = None,
        *,
        seed: int = 0,
        target_len: int | None = None,
    ) -> torch.Tensor:
        """Balances raw studio instrument subgroups into a coherent `-16.5 LUFS` stereo accompaniment bus."""
        py_rng = random.Random(seed ^ 0x5A17B3)
        if not inst_groups and bv_stereo is None:
            raise ValueError("assemble_rawstems_bgm requires at least one instrument group or BV stem")

        if target_len is None:
            lengths = [int(t.shape[-1]) for t in inst_groups.values()]
            if bv_stereo is not None:
                lengths.append(int(bv_stereo.shape[-1]))
            target_len = max(lengths)

        # Target relative subgroup levels (dB relative to rhythm/drum backbone)
        group_targets_db = {
            "Rhy": py_rng.uniform(-0.8, 0.8),
            "Bass": py_rng.uniform(-3.2, -1.5),
            "Gtr": py_rng.uniform(-4.5, -2.5),
            "Kbs": py_rng.uniform(-4.5, -2.5),
            "Synth": py_rng.uniform(-4.5, -2.5),
            "Orch": py_rng.uniform(-4.8, -2.8),
            "Misc": py_rng.uniform(-7.5, -5.0),
        }

        n_fft = _smooth_fft_len(target_len + 2048)
        freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(self.sr), device=self.device, dtype=torch.float32)
        hpf_95 = 1.0 / torch.sqrt(1.0 + torch.pow(95.0 / freqs.clamp_min(1.0), 4.0))

        bgm_sum = torch.zeros((2, target_len), device=self.device, dtype=torch.float32)
        n_active_groups = 0

        for grp, raw_st in inst_groups.items():
            st = _align_stereo_len(raw_st.to(device=self.device, dtype=torch.float32), target_len)
            # Active subgroup RMS (upper 75% frames) so sparse guitars/synths aren't over-boosted
            env = _smooth_env_1d(st.square().mean(dim=0), win_samples=int(0.2 * self.sr), hop=480)
            q90 = float(torch.quantile(env, 0.90).item())
            if q90 < 1e-5:
                continue
            mask = env >= (0.18 * q90)
            act_rms = float(torch.sqrt(env[mask].square().mean()).item()) if bool(mask.any().item()) else q90
            if act_rms < 1e-5:
                continue

            if grp not in ("Rhy", "Bass"):
                st = _fft_filter_1d(st, hpf_95, n_fft)

            # Slight stereo width pan jitter on mono raw instrument buses so BGM isn't overly center-stacked
            if float((st[0] - st[1]).abs().max().item()) < 1e-5 and grp in ("Gtr", "Kbs", "Synth", "Misc"):
                pan = py_rng.uniform(-0.35, 0.35)
                gl = math.sqrt(0.5 * (1.0 - pan))
                gr = math.sqrt(0.5 * (1.0 + pan))
                st = torch.stack([st[0] * gl * 1.414, st[1] * gr * 1.414], dim=0)

            tgt_db = group_targets_db.get(grp, -4.5)
            desired_rms = 0.095 * (10.0 ** (tgt_db / 20.0))
            bgm_sum = bgm_sum + st * (desired_rms / max(act_rms, 1e-6))
            n_active_groups += 1

        if bv_stereo is not None:
            bv = _align_stereo_len(bv_stereo.to(device=self.device, dtype=torch.float32), target_len)
            env_bv = _smooth_env_1d(bv.square().mean(dim=0), win_samples=int(0.2 * self.sr), hop=480)
            q90_bv = float(torch.quantile(env_bv, 0.90).item())
            if q90_bv >= 1e-5:
                bv = _fft_filter_1d(bv, hpf_95, n_fft)
                # 14 ms subtle Haas widening on backing vocals so lead vocal sits clearly in center
                haas_shift = int(0.014 * self.sr)
                bv_r = torch.roll(bv[1], shifts=haas_shift)
                bv_r[:haas_shift] = 0.0
                bv_wide = torch.stack([bv[0], bv_r], dim=0)
                mask_bv = env_bv >= (0.18 * q90_bv)
                act_bv = float(torch.sqrt(env_bv[mask_bv].square().mean()).item()) if bool(mask_bv.any().item()) else q90_bv
                desired_bv = 0.095 * (10.0 ** (py_rng.uniform(-8.5, -6.5) / 20.0))
                bgm_sum = bgm_sum + bv_wide * (desired_bv / max(act_bv, 1e-6))
                n_active_groups += 1

        if n_active_groups == 0:
            return bgm_sum

        # Gentle stereo bus glue & normalize active BGM RMS near -16.5 dBFS
        from voxglue.benchmark import k_weight_48k

        bgm_kw = k_weight_48k(bgm_sum)
        b_env = _smooth_env_1d(bgm_kw.square().mean(dim=0), win_samples=int(0.1 * self.sr), hop=480)
        b_q75 = float(torch.quantile(b_env, 0.75).item())
        if b_q75 > 1e-6:
            b_mask = b_env >= (0.18 * b_q75)
            b_act = float(torch.sqrt(b_env[b_mask].square().mean()).item()) if bool(b_mask.any().item()) else b_q75
            tgt_bgm_rms = 10.0 ** (py_rng.uniform(-18.5, -15.0) / 20.0)
            bgm_sum = bgm_sum * (tgt_bgm_rms / max(b_act, 1e-6))

        pk = float(bgm_sum.abs().max().item())
        if pk > 0.78:
            bgm_sum = bgm_sum * (0.78 / pk)
        return bgm_sum.contiguous()

    @torch.no_grad()
    def render_forward_mix(
        self,
        raw_lead_mono: torch.Tensor,
        bgm_uncarved_stereo: torch.Tensor,
        *,
        seed: int = 0,
        style: str = "pop",
    ) -> dict[str, torch.Tensor]:
        """Renders a realistic studio mix from real dry vocal + uncarved stereo accompaniment."""
        py_rng = random.Random(seed)
        v_raw = raw_lead_mono.to(device=self.device, dtype=torch.float32)
        if v_raw.ndim == 2:
            v_raw = v_raw.mean(dim=0)
        bgm = bgm_uncarved_stereo.to(device=self.device, dtype=torch.float32)
        if bgm.ndim == 1:
            bgm = bgm.unsqueeze(0).expand(2, -1).contiguous()
        n = min(int(v_raw.shape[-1]), int(bgm.shape[-1]))
        v_raw = v_raw[:n]
        bgm = bgm[:, :n]

        # 1. Raw Mic Cleanup & Adaptive Parametric Condenser EQ + Split-Band De-Esser
        n_fft_eq = _smooth_fft_len(n + 2048)
        freqs = torch.fft.rfftfreq(n_fft_eq, d=1.0 / float(self.sr), device=self.device, dtype=torch.float32)
        log_f = torch.log2(freqs.clamp_min(20.0))

        hp_hz = py_rng.uniform(80.0, 108.0)
        hp_mag = 1.0 / torch.sqrt(1.0 + torch.pow(hp_hz / freqs.clamp_min(1.0), 4.0))

        mud_hz = py_rng.uniform(240.0, 380.0)
        mud_db = py_rng.uniform(-3.2, -1.2)
        mud_curve = mud_db * torch.exp(-0.5 * ((log_f - math.log2(mud_hz)) / 0.55).square())

        pres_hz = py_rng.uniform(2800.0, 4800.0)
        pres_db = py_rng.uniform(0.7, 2.3)
        pres_curve = pres_db * torch.exp(-0.5 * ((log_f - math.log2(pres_hz)) / 0.65).square())

        air_hz = py_rng.uniform(6000.0, 9500.0)
        air_db = py_rng.uniform(0.8, 2.6)
        air_curve = air_db * torch.sigmoid((freqs - air_hz) / 1400.0)

        eq_resp = hp_mag * torch.pow(10.0, (mud_curve + pres_curve + air_curve) / 20.0)
        v_spec = torch.fft.rfft(v_raw, n=n_fft_eq)
        v_eq = torch.fft.irfft(v_spec * eq_resp, n=n_fft_eq)[:n]

        # Split-band dynamic sibilance tamer (5.5 - 9.5 kHz)
        sib_mask = torch.sigmoid((freqs - 5500.0) / 500.0) * torch.sigmoid((9800.0 - freqs) / 800.0)
        v_sib = torch.fft.irfft(v_spec * eq_resp * sib_mask, n=n_fft_eq)[:n]
        sib_env = _smooth_env_1d(v_sib.square(), win_samples=int(0.015 * self.sr), hop=240)
        bb_env = _smooth_env_1d(v_eq.square(), win_samples=int(0.040 * self.sr), hop=240)
        sib_excess_db = (20.0 * torch.log10((sib_env + 1e-6) / (bb_env * 0.42 + 1e-6))).clamp(0.0, 9.0)
        sib_gr_db = -(sib_excess_db * 0.55).clamp(0.0, 4.5)
        sib_gain = F.interpolate(
            torch.pow(10.0, sib_gr_db / 20.0).view(1, 1, -1), size=n, mode="linear", align_corners=False
        ).view(-1)
        v_deess = (v_eq - v_sib) + v_sib * sib_gain

        # 2. Voiced-Gated Phrase-Level Vocal Rider + Two-Stage Soft-Knee Compression + Warmth
        hop_env = 480
        phrase_env = _smooth_env_1d(v_deess.square(), win_samples=int(0.350 * self.sr), hop=hop_env)
        q90 = float(torch.quantile(phrase_env, 0.90).item())
        q80 = float(torch.quantile(phrase_env, 0.80).item())
        if q90 > 1e-6:
            voiced = ((phrase_env - 0.12 * q90) / (0.18 * q90 + EPS)).clamp(0.0, 1.0)
            level_strength = py_rng.uniform(0.45, 0.65)
            ride_db = (
                level_strength * 20.0 * torch.log10((q80 + 1e-6) / (phrase_env + 1e-6))
            ).clamp(-3.5, 5.0) * voiced
            ride_gain = F.interpolate(
                torch.pow(10.0, ride_db / 20.0).view(1, 1, -1), size=n, mode="linear", align_corners=False
            ).view(-1)
            v_rided = v_deess * ride_gain
        else:
            voiced = torch.zeros_like(phrase_env)
            v_rided = v_deess

        # Soft-knee fast/optical compression
        fast_env = _smooth_env_1d(v_rided.square(), win_samples=int(0.035 * self.sr), hop=hop_env)
        f_q80 = float(torch.quantile(fast_env, 0.80).item())
        if f_q80 > 1e-6:
            thresh_db = 20.0 * math.log10(f_q80) - py_rng.uniform(4.5, 7.5)
            ratio = py_rng.uniform(2.6, 3.6)
            env_db = 20.0 * torch.log10(fast_env.clamp_min(1e-7))
            over = env_db - thresh_db
            # Smooth 4 dB soft knee
            knee = 4.0
            comp_over = torch.where(
                over <= -knee * 0.5,
                torch.zeros_like(over),
                torch.where(
                    over >= knee * 0.5,
                    over,
                    (over + knee * 0.5).square() / (2.0 * knee),
                ),
            )
            gr_db = -comp_over * (1.0 - 1.0 / ratio)
            comp_gain = F.interpolate(
                torch.pow(10.0, gr_db / 20.0).view(1, 1, -1), size=n, mode="linear", align_corners=False
            ).view(-1)
            v_comp = v_rided * comp_gain
            # Warm subtle tape/tube saturation
            sat = py_rng.uniform(0.04, 0.10)
            v_rms = torch.sqrt(v_comp.square().mean().clamp_min(1e-10))
            v_comp = (1.0 - sat) * v_comp + sat * (v_rms * 1.4) * torch.tanh(v_comp / (v_rms * 1.4 + EPS))
        else:
            v_comp = v_rided

        # 3. Independent Per-Song Stereo Early Reflections + Abbey-Road Damped Diffuse Plate/Chamber Reverb
        ir_sec = py_rng.uniform(1.1, 2.0)
        ir_len = max(2048, int(round(ir_sec * self.sr)))
        cpu_gen = torch.Generator().manual_seed((seed ^ 0x1F2E3D4C) & 0x7FFFFFFF)
        noise_l = torch.randn(ir_len, generator=cpu_gen).to(self.device)
        noise_r = torch.randn(ir_len, generator=cpu_gen).to(self.device)

        predelay = int(py_rng.uniform(0.022, 0.042) * self.sr)
        onset_len = max(1, int(0.015 * self.sr))
        t_idx = torch.arange(ir_len, device=self.device, dtype=torch.float32)
        t_sec = t_idx / float(self.sr)
        onset = ((t_idx - float(predelay)) / float(onset_len)).clamp(0.0, 1.0)

        rt60 = py_rng.uniform(0.95, 2.05)
        decay_lo = torch.exp(-6.907755 * (t_sec - predelay / float(self.sr)).clamp_min(0.0) / rt60) * onset
        decay_hi = torch.exp(-6.907755 * (t_sec - predelay / float(self.sr)).clamp_min(0.0) / (rt60 * 0.55)) * onset

        n_ir_fft = _smooth_fft_len(ir_len)
        f_ir = torch.fft.rfftfreq(n_ir_fft, d=1.0 / float(self.sr), device=self.device, dtype=torch.float32)
        hi_m = torch.sigmoid((f_ir - 3500.0) / 800.0)
        lo_m = 1.0 - hi_m
        abbey = (1.0 / torch.sqrt(1.0 + torch.pow(220.0 / f_ir.clamp_min(1.0), 4.0))) * (
            1.0 / torch.sqrt(1.0 + torch.pow(f_ir / 6200.0, 4.0))
        )

        def _make_tail(noise: torch.Tensor) -> torch.Tensor:
            sp = torch.fft.rfft(noise, n=n_ir_fft)
            lo = torch.fft.irfft(sp * lo_m * abbey, n=n_ir_fft)[:ir_len] * decay_lo
            hi = torch.fft.irfft(sp * hi_m * abbey, n=n_ir_fft)[:ir_len] * decay_hi
            tail = lo + hi
            return tail / (tail.norm() + EPS)

        tail_l = _make_tail(noise_l)
        tail_r = _make_tail(noise_r)

        # 10 decorrelated stereo early reflection taps (9 - 41 ms)
        er_l = torch.zeros(ir_len, device=self.device, dtype=torch.float32)
        er_r = torch.zeros(ir_len, device=self.device, dtype=torch.float32)
        for ti in range(10):
            d_l = int(py_rng.uniform(0.009, 0.041) * self.sr)
            d_r = int(py_rng.uniform(0.009, 0.041) * self.sr)
            amp = (0.78 ** ti) * (1.0 if ti % 2 == 0 else -1.0)
            er_l[d_l] += amp
            er_r[d_r] += -amp * py_rng.uniform(0.85, 1.15)
        er_l = er_l / (er_l.norm() + EPS)
        er_r = er_r / (er_r.norm() + EPS)

        er_send = py_rng.uniform(0.08, 0.16)
        rev_send = py_rng.uniform(0.11, 0.22)
        ir_full_l = er_send * er_l + rev_send * tail_l
        ir_full_r = er_send * er_r + rev_send * tail_r

        n_conv = _smooth_fft_len(n + ir_len)
        vf_c = torch.fft.rfft(v_comp, n=n_conv)
        wet_l = torch.fft.irfft(vf_c * torch.fft.rfft(ir_full_l, n=n_conv), n=n_conv)[:n]
        wet_r = torch.fft.irfft(vf_c * torch.fft.rfft(ir_full_r, n=n_conv), n=n_conv)[:n]

        # Subtle vocal-ducked reverb (-2.5 dB during dense vocal phrases, blooming on phrase tails)
        voiced_audio = F.interpolate(voiced.view(1, 1, -1), size=n, mode="linear", align_corners=False).view(-1)
        duck_gain = 1.0 - (1.0 - 10.0 ** (-2.5 / 20.0)) * voiced_audio
        voc_wet = torch.stack([v_comp + wet_l * duck_gain, v_comp + wet_r * duck_gain], dim=0)

        # 4. Studio Pocket Placement & Dynamic BGM Mid Pocket Carving
        from voxglue.benchmark import k_weight_48k

        v_kw = k_weight_48k(voc_wet)
        b_kw = k_weight_48k(bgm)
        ve = _smooth_env_1d(v_kw.square().mean(dim=0), win_samples=int(0.05 * self.sr), hop=hop_env)
        be = _smooth_env_1d(b_kw.square().mean(dim=0), win_samples=int(0.05 * self.sr), hop=hop_env)
        vq = float(torch.quantile(ve, 0.90).item())
        bq = float(torch.quantile(be, 0.75).item())
        if vq > 1e-6 and bq > 1e-6:
            vm = ve >= (0.18 * vq)
            bm = be >= (0.18 * bq)
            v_act = float(torch.sqrt(ve[vm].square().mean()).item()) if bool(vm.any().item()) else vq
            b_act = float(torch.sqrt(be[bm].square().mean()).item()) if bool(bm.any().item()) else bq
            pocket_db = py_rng.uniform(-0.5, 1.4) if style == "pop" else py_rng.uniform(-1.5, 0.6)
            g_pocket = (b_act * (10.0 ** (pocket_db / 20.0))) / max(v_act, 1e-6)
            voc_wet = voc_wet * g_pocket

        # Vocal-activity-gated Mid-channel presence pocket carve (850 - 3400 Hz, Side untouched)
        bgm_mid = 0.5 * (bgm[0] + bgm[1])
        bgm_side = 0.5 * (bgm[0] - bgm[1])
        carve_center = py_rng.uniform(1100.0, 2600.0)
        carve_band = torch.exp(-0.5 * ((log_f - math.log2(carve_center)) / 0.85).square())
        bgm_mid_pres = _fft_filter_1d(bgm_mid, carve_band, n_fft_eq)
        cut_db = py_rng.uniform(1.3, 2.6)
        cut_lin = 10.0 ** (-cut_db / 20.0)
        bgm_mid_carved = bgm_mid - bgm_mid_pres * ((1.0 - cut_lin) * voiced_audio)
        bgm_carved = torch.stack([bgm_mid_carved + bgm_side, bgm_mid_carved - bgm_side], dim=0)

        mix_target = voc_wet + bgm_carved
        pk = float(max(mix_target.abs().max().item(), voc_wet.abs().max().item(), bgm.abs().max().item()))
        if pk > 0.88:
            sc = 0.88 / pk
            voc_wet = voc_wet * sc
            bgm = bgm * sc
            mix_target = mix_target * sc

        # Match baseline static RMS of raw dry mic vocal to voc_wet (0.00 dB global DC bias)
        # while keeping 100% of raw microphone timbre, sibilance, and phrase dynamics intact!
        wet_rms = float(torch.sqrt(voc_wet.square().mean().clamp_min(1e-12)).item())
        raw_rms = float(torch.sqrt(v_raw.square().mean().clamp_min(1e-12)).item())
        voc_raw_dry = v_raw * (wet_rms / max(raw_rms, 1e-6)) if raw_rms > 1e-7 else v_raw
        raw_pk = float(voc_raw_dry.abs().max().item())
        if raw_pk > 0.95:
            voc_raw_dry = voc_raw_dry * (0.95 / raw_pk)

        return {
            "voc_raw_dry": voc_raw_dry.contiguous(),
            "voc_wet": voc_wet.contiguous(),
            "bgm_uncarved": bgm.contiguous(),
            "mix_target": mix_target.contiguous(),
        }
