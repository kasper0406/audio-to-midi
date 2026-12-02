"""Offline DAW/Plugin FX Chains (v1.1) — pure downstream DSP for synthetic piano training pools.

Implements five versioned studio/production FX chains applied offline to pure-acoustic
piano renders (keeping the physical-modeling synth strictly acoustic):
  1. upright_thin_room/v1.1
  2. amp_cab_tremolo/v1.1
  3. dark_early_room/v1.1
  4. soft_wide_plate/v1.1
  5. pop_stage_bus/v1.1

DSP invariants (v1.1):
  - Room early reflections are inserted BEFORE the wet LPF (properly damped, never raw impulses).
  - Reverb wet-bus RMS normalization uses a single shared dry-derived active frame mask for both
    dry and wet RMS measurement (preventing material-dependent wet gain drift).
  - FFmpeg `acompressor` strictly enforces sample-count alignment (raises RuntimeError if
    `abs(n_out - n_samples) > 16`; trims/pads only for minor framing deltas `<= 16` samples).
  - 48 kHz -> 16 kHz polyphase resampling happens BEFORE trimming lead-in/post-roll
    (`resample_and_trim_to_16k`) so polyphase filter edges fall inside discarded padding.
  - Final saved 16 kHz clips are active-RMS normalized to -23 dBFS (peak capped at 0.94) on the
    trimmed 16 kHz output (excluding post-roll), preventing Rust loader silence-gate drop-outs.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import signal

SR_WORK = 48_000
SR_OUT = 16_000
RECIPE_VERSION = "v1.1"
VALID_CHAINS = (
    "upright_thin_room/v1.1",
    "amp_cab_tremolo/v1.1",
    "dark_early_room/v1.1",
    "soft_wide_plate/v1.1",
    "pop_stage_bus/v1.1",
)
VALID_POP_STAGE_STYLES = ("bright_mono", "squeeze")


def active_frame_mask(
    stereo: np.ndarray,
    sr: int = SR_WORK,
    gate_db: float = -45.0,
) -> Tuple[Optional[np.ndarray], int]:
    """Compute boolean active-frame mask over 50 ms frames above peak + gate_db."""
    x = np.asarray(stereo, dtype=np.float64)
    hop = max(1, int(round(0.050 * sr)))
    if x.size == 0 or x.ndim != 2 or x.shape[1] < hop:
        return None, hop
    peak = float(np.max(np.abs(x)))
    if peak <= 1e-9:
        return None, hop
    m = x.shape[1] // hop
    frames = x[:, : m * hop].reshape(x.shape[0], m, hop)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=(0, 2)))
    thresh = peak * (10.0 ** (gate_db / 20.0))
    mask = frame_rms >= thresh
    if not np.any(mask):
        return None, hop
    return mask, hop


def active_rms_on_mask(
    stereo: np.ndarray,
    mask: Optional[np.ndarray],
    hop: int,
) -> float:
    """Measure stereo RMS over the exact frames selected by a precomputed active mask."""
    x = np.asarray(stereo, dtype=np.float64)
    if x.size == 0:
        return 0.0
    if mask is None or x.shape[1] < mask.size * hop:
        return float(np.sqrt(np.mean(x * x)))
    m = mask.size
    frames = x[:, : m * hop].reshape(x.shape[0], m, hop)
    frame_ms = np.mean(frames * frames, axis=(0, 2))
    selected = frame_ms[mask]
    if selected.size == 0:
        return float(np.sqrt(np.mean(x * x)))
    return float(np.sqrt(np.mean(selected)))


def active_rms(stereo: np.ndarray, sr: int = SR_WORK, gate_db: float = -45.0) -> float:
    """Compute active RMS over 50 ms frames above peak + gate_db (or global RMS if silent/short)."""
    x = np.asarray(stereo, dtype=np.float64)
    if x.size == 0:
        return 0.0
    peak = float(np.max(np.abs(x)))
    if peak <= 1e-9:
        return 0.0
    mask, hop = active_frame_mask(x, sr=sr, gate_db=gate_db)
    return active_rms_on_mask(x, mask, hop)


def normalize_to_active_dbfs(
    stereo: np.ndarray,
    target_dbfs: float = -23.0,
    *,
    sr: int = SR_WORK,
    ref_slice: Optional[Tuple[int, int]] = None,
    peak_ceiling: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """Scale stereo signal by one scalar to hit target active RMS dBFS (optionally peak-capped)."""
    x = np.asarray(stereo, dtype=np.float64)
    ref = x[:, ref_slice[0] : ref_slice[1]] if ref_slice is not None else x
    rms = active_rms(ref, sr=sr)
    if rms <= 1e-9:
        return x.copy(), 1.0
    target_rms = 10.0 ** (target_dbfs / 20.0)
    gain = target_rms / rms
    out = x * gain
    if peak_ceiling is not None:
        pk = float(np.max(np.abs(out)))
        if pk > peak_ceiling:
            cap_scale = peak_ceiling / pk
            out = out * cap_scale
            gain *= cap_scale
    return out, float(gain)


def _biquad_butter_hp(fc: float, sr: int = SR_WORK) -> np.ndarray:
    return signal.butter(2, fc / (0.5 * sr), btype="highpass", output="sos")


def _biquad_butter_lp(fc: float, sr: int = SR_WORK) -> np.ndarray:
    return signal.butter(2, min(0.98, fc / (0.5 * sr)), btype="lowpass", output="sos")


def _biquad_shelf(
    fc: float,
    gain_db: float,
    shelf_type: str,
    slope: float = 1.0,
    sr: int = SR_WORK,
) -> np.ndarray:
    """Audio EQ Cookbook biquad low/high shelf (S=1.0 default) returned as (1, 6) SOS."""
    if abs(gain_db) < 1e-6:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    cw = math.cos(w0)
    sw = math.sin(w0)
    alpha = (sw / 2.0) * math.sqrt((a_lin + 1.0 / a_lin) * (1.0 / slope - 1.0) + 2.0)
    sq_a = 2.0 * math.sqrt(a_lin) * alpha
    if shelf_type == "low":
        b0 = a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * cw + sq_a)
        b1 = 2.0 * a_lin * ((a_lin - 1.0) - (a_lin + 1.0) * cw)
        b2 = a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * cw - sq_a)
        a0 = (a_lin + 1.0) + (a_lin - 1.0) * cw + sq_a
        a1 = -2.0 * ((a_lin - 1.0) + (a_lin + 1.0) * cw)
        a2 = (a_lin + 1.0) + (a_lin - 1.0) * cw - sq_a
    elif shelf_type == "high":
        b0 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cw + sq_a)
        b1 = -2.0 * a_lin * ((a_lin - 1.0) + (a_lin + 1.0) * cw)
        b2 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cw - sq_a)
        a0 = (a_lin + 1.0) - (a_lin - 1.0) * cw + sq_a
        a1 = 2.0 * ((a_lin - 1.0) - (a_lin + 1.0) * cw)
        a2 = (a_lin + 1.0) - (a_lin - 1.0) * cw - sq_a
    else:
        raise ValueError(f"Unsupported shelf_type: {shelf_type!r}")
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_peaking(fc: float, gain_db: float, q: float = 0.85, sr: int = SR_WORK) -> np.ndarray:
    if abs(gain_db) < 1e-6:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    cw = math.cos(w0)
    sw = math.sin(w0)
    alpha = sw / (2.0 * q)
    b0 = 1.0 + alpha * a_lin
    b1 = -2.0 * cw
    b2 = 1.0 - alpha * a_lin
    a0 = 1.0 + alpha / a_lin
    a1 = -2.0 * cw
    a2 = 1.0 - alpha / a_lin
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def apply_sos(stereo: np.ndarray, sos: np.ndarray) -> np.ndarray:
    return np.stack([signal.sosfilt(sos, stereo[0]), signal.sosfilt(sos, stereo[1])], axis=0)


def apply_linked_rms_compressor(
    stereo: np.ndarray,
    *,
    ratio: float,
    threshold_db: float,
    attack_ms: float,
    release_ms: float,
    knee_db: float = 9.0,  # ~2.828 linear knee matching ffmpeg acompressor
    sr: int = SR_WORK,
    max_sample_delta: int = 16,
) -> np.ndarray:
    """Zero-latency linked RMS soft-knee stereo compressor via FFmpeg `acompressor`.

    Executes the system `ffmpeg` binary over float32 stdio pipes (no Python fallback).
    Strictly verifies output sample count against input length: raises RuntimeError if
    `abs(n_out - n_samples) > max_sample_delta` (default 16), and trims/pads only for
    minor framing deltas `<= max_sample_delta`.
    """
    if stereo.shape[1] == 0:
        return stereo.astype(np.float64, copy=True)
    thr_lin = max(0.000976563, min(1.0, 10.0 ** (threshold_db / 20.0)))
    knee_lin = max(1.0, min(8.0, 10.0 ** (knee_db / 20.0)))
    af = (
        f"acompressor=threshold={thr_lin:.6f}:ratio={ratio:.4f}:"
        f"attack={attack_ms:.3f}:release={release_ms:.3f}:"
        f"makeup=1:knee={knee_lin:.4f}:link=maximum:detection=rms"
    )
    interleaved = np.ascontiguousarray(stereo.T, dtype=np.float32)
    n_samples = interleaved.shape[0]
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "pipe:0",
        "-af", af,
        "-f", "f32le", "-ar", str(sr), "-ac", "2", "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=interleaved.tobytes(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        err_text = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"ffmpeg acompressor failed (exit {exc.returncode}): {err_text}"
        ) from exc
    if len(proc.stdout) % 8 != 0:
        raise RuntimeError(
            f"ffmpeg acompressor produced non-stereo-aligned byte count: {len(proc.stdout)}"
        )
    out = np.frombuffer(proc.stdout, dtype=np.float32).reshape(-1, 2)
    n_out = out.shape[0]
    delta = abs(n_out - n_samples)
    if delta > max_sample_delta:
        raise RuntimeError(
            f"ffmpeg acompressor sample-count mismatch: got {n_out}, expected {n_samples} "
            f"(delta={n_out - n_samples}, limit=+/-{max_sample_delta})"
        )
    if n_out > n_samples:
        out = out[:n_samples]
    elif n_out < n_samples:
        out = np.pad(out, ((0, n_samples - n_out), (0, 0)))
    return out.T.astype(np.float64)


def apply_oversampled_saturation(
    stereo: np.ndarray,
    *,
    drive_db: float,
    wet_mix: float,
) -> np.ndarray:
    """4x polyphase oversampled tanh(10^(drive/20)*x) with unity small-signal gain comp."""
    if drive_db <= 0.05 or wet_mix <= 1e-6:
        return stereo.copy()
    g = 10.0 ** (drive_db / 20.0)
    up_l = signal.resample_poly(stereo[0], 4, 1)
    up_r = signal.resample_poly(stereo[1], 4, 1)
    sat_l = np.tanh(g * up_l) / g
    sat_r = np.tanh(g * up_r) / g
    dn_l = signal.resample_poly(sat_l, 1, 4)[: stereo.shape[1]]
    dn_r = signal.resample_poly(sat_r, 1, 4)[: stereo.shape[1]]
    sat = np.stack([dn_l, dn_r], axis=0)
    return (1.0 - wet_mix) * stereo + wet_mix * sat


def build_reference_ir(
    *,
    rt60: float,
    predelay_ms: float,
    wet_lpf_hz: float,
    crossfeed: float,
    is_plate: bool,
    rng: np.random.Generator,
    sr: int = SR_WORK,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Four-path true stereo IR (ll, lr, rl, rr) with early reflections damped by the wet LPF."""
    n_tail = max(int(round(1.5 * rt60 * sr)), int(round(0.2 * sr)))
    t = np.arange(n_tail, dtype=np.float64) / sr
    buildup_s = 0.022 if is_plate else 0.010
    attack_env = np.minimum(1.0, t / buildup_s)
    decay_env = 10.0 ** (-3.0 * t / max(0.08, rt60))
    env = attack_env * decay_env
    sos_lp = _biquad_butter_lp(wet_lpf_hz, sr)

    er_ms = (7.0, 11.0, 17.0, 23.0, 31.0, 43.0)
    er_db = (-14.0, -17.0, -18.0, -19.0, -21.0, -23.0)

    paths = []
    for _ in range(4):
        raw = rng.standard_normal(n_tail) * env
        raw /= float(np.linalg.norm(raw)) + 1e-12
        # Insert 6 early reflections BEFORE the wet LPF so they are damped like the room tail
        if not is_plate:
            for ms, db in zip(er_ms, er_db):
                idx = int(round((ms + rng.uniform(-0.8, 0.8)) * sr / 1000.0))
                if 0 <= idx < n_tail:
                    sign = 1.0 if rng.random() > 0.5 else -1.0
                    raw[idx] += sign * (10.0 ** (db / 20.0))
        filt = signal.sosfilt(sos_lp, raw)
        norm = float(np.linalg.norm(filt)) + 1e-12
        paths.append(filt / norm)

    pre_samp = max(0, int(round(predelay_ms * sr / 1000.0)))
    if pre_samp > 0:
        paths = [np.concatenate([np.zeros(pre_samp, dtype=np.float64), p]) for p in paths]

    ll, lr, rl, rr = paths[0], paths[1] * crossfeed, paths[2] * crossfeed, paths[3]
    return ll, lr, rl, rr


def apply_true_stereo_reverb(
    stereo: np.ndarray,
    *,
    wet_mix: float,
    rt60: float,
    predelay_ms: float,
    wet_lpf_hz: float,
    crossfeed: float,
    is_plate: bool,
    rng: np.random.Generator,
    sr: int = SR_WORK,
    content_slice: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Convolve full performance with 4-path stereo IR, matching wet RMS using dry's active mask."""
    if wet_mix <= 1e-6:
        return stereo.copy()
    ll, lr, rl, rr = build_reference_ir(
        rt60=rt60,
        predelay_ms=predelay_ms,
        wet_lpf_hz=wet_lpf_hz,
        crossfeed=crossfeed,
        is_plate=is_plate,
        rng=rng,
        sr=sr,
    )
    n = stereo.shape[1]
    wet_l = (
        signal.fftconvolve(stereo[0], ll, mode="full")[:n]
        + signal.fftconvolve(stereo[1], rl, mode="full")[:n]
    )
    wet_r = (
        signal.fftconvolve(stereo[0], lr, mode="full")[:n]
        + signal.fftconvolve(stereo[1], rr, mode="full")[:n]
    )
    wet = np.stack([wet_l, wet_r], axis=0)

    # Shared dry-derived active frame mask evaluated on content region (excluding post-roll)
    if content_slice is not None:
        s0, s1 = content_slice
        dry_ref = stereo[:, s0:s1]
        wet_ref = wet[:, s0:s1]
    else:
        dry_ref = stereo
        wet_ref = wet

    mask, hop = active_frame_mask(dry_ref, sr=sr)
    dry_rms = active_rms_on_mask(dry_ref, mask, hop)
    w_rms = active_rms_on_mask(wet_ref, mask, hop)
    if w_rms <= 1e-9:
        w_rms = active_rms(wet_ref, sr=sr)
    if dry_rms > 1e-9 and w_rms > 1e-9:
        wet = wet * (dry_rms / w_rms)
    return (1.0 - wet_mix) * stereo + wet_mix * wet


def apply_tremolo(
    stereo: np.ndarray,
    *,
    rate_hz: float,
    depth: float,
    phase: float,
    sr: int = SR_WORK,
) -> np.ndarray:
    if depth <= 1e-6 or rate_hz <= 1e-6:
        return stereo
    t = np.arange(stereo.shape[1], dtype=np.float64) / sr
    mod = 1.0 - 0.5 * depth + 0.5 * depth * np.sin(2.0 * math.pi * rate_hz * t + phase)
    return stereo * mod[None, :]


def apply_stereo_short_delay(
    stereo: np.ndarray,
    *,
    delay_l_ms: float,
    delay_r_ms: float,
    wet_mix: float,
    sr: int = SR_WORK,
) -> np.ndarray:
    if wet_mix <= 1e-6:
        return stereo
    dl = max(1, int(round(delay_l_ms * sr / 1000.0)))
    dr = max(1, int(round(delay_r_ms * sr / 1000.0)))
    n = stereo.shape[1]
    wl = np.zeros(n, dtype=np.float64)
    wr = np.zeros(n, dtype=np.float64)
    if dl < n:
        wl[dl:] = stereo[0, : n - dl]
    if dr < n:
        wr[dr:] = stereo[1, : n - dr]
    return (1.0 - wet_mix) * stereo + wet_mix * np.stack([wl, wr], axis=0)


def apply_ms_width_trim(
    stereo: np.ndarray,
    target_side_frac: float,
    max_side_gain_db: float = 9.0,
    ref_slice: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Scale S=(L-R)/2 to hit target E(S)/(E(M)+E(S)), capping side boost at +max_side_gain_db."""
    m = 0.5 * (stereo[0] + stereo[1])
    s = 0.5 * (stereo[0] - stereo[1])
    if target_side_frac <= 0.005:
        return np.stack([m, m], axis=0)
    if ref_slice is not None:
        m_ref = m[ref_slice[0] : ref_slice[1]]
        s_ref = s[ref_slice[0] : ref_slice[1]]
    else:
        m_ref = m
        s_ref = s
    em = float(np.mean(m_ref * m_ref)) + 1e-18
    es = float(np.mean(s_ref * s_ref))
    if es <= 1e-18:
        return stereo
    target_es = em * (target_side_frac / max(1e-6, 1.0 - target_side_frac))
    gain = math.sqrt(target_es / es)
    max_g = 10.0 ** (max_side_gain_db / 20.0)
    gain = min(gain, max_g)
    s_new = s * gain
    return np.stack([m + s_new, m - s_new], axis=0)


def measure_acoustic_metrics(stereo: np.ndarray, sr: int = SR_WORK) -> Dict[str, float]:
    """Compute spectral share, side energy, and crest on BOTH stereo and (L+R)/2 mono fold-down."""
    x = np.asarray(stereo, dtype=np.float64)
    m = 0.5 * (x[0] + x[1])
    s = 0.5 * (x[0] - x[1])
    em = float(np.mean(m * m))
    es = float(np.mean(s * s))
    side_frac = es / (em + es + 1e-18)

    def _band_stats(sig_1d: np.ndarray):
        f, psd = signal.welch(sig_1d, fs=sr, nperseg=min(8192, len(sig_1d)))
        tot = float(np.sum(psd)) + 1e-18
        sub250 = float(np.sum(psd[f < 250.0])) / tot
        gt2k = float(np.sum(psd[f > 2000.0])) / tot
        centroid = float(np.sum(f * psd)) / tot
        rms = float(np.sqrt(np.mean(sig_1d * sig_1d))) + 1e-12
        peak = float(np.max(np.abs(sig_1d))) + 1e-12
        crest_db = 20.0 * math.log10(peak / rms)
        return sub250, gt2k, centroid, crest_db, rms

    sub250_m, gt2k_m, cent_m, crest_m, rms_m = _band_stats(m)
    st_rms = float(np.sqrt(np.mean(x * x))) + 1e-12
    st_peak = float(np.max(np.abs(x)))
    crest_st = 20.0 * math.log10((st_peak + 1e-12) / st_rms)
    # Exact match to Rust normalize_stereo_samples gate & unit-variance stereo normalization:
    if st_peak > 0.05 and st_rms > 1e-12:
        loader_norm_mid_rms = float(rms_m / st_rms)
    else:
        loader_norm_mid_rms = float(rms_m)
    return {
        "side_pct": side_frac * 100.0,
        "crest_stereo_db": crest_st,
        "crest_mid_db": crest_m,
        "sub250_mid_pct": sub250_m * 100.0,
        "gt2k_mid_pct": gt2k_m * 100.0,
        "centroid_mid_hz": cent_m,
        "peak": st_peak,
        "rms_mid": float(rms_m),
        "rms_stereo": float(st_rms),
        "active_rms_stereo": float(active_rms(x, sr=sr)),
        "loader_norm_mid_rms": loader_norm_mid_rms,
    }


def measure_saved_16k_metrics(stereo_16k: np.ndarray, sr: int = SR_OUT) -> Dict[str, float]:
    """Measure complete saved 16 kHz mid, stereo, peak, RMS, and loader-normalized mid RMS."""
    return measure_acoustic_metrics(stereo_16k, sr=sr)


def apply_chain(
    stereo_48k: np.ndarray,
    chain_id: str,
    seed: int,
    *,
    nominal: bool = False,
    style: Optional[str] = None,
    content_slice: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Process full stereo 48 kHz performance through a versioned Option 2 v1.1 FX chain."""
    if chain_id not in VALID_CHAINS:
        raise ValueError(f"Unknown chain_id {chain_id!r}, expected one of {VALID_CHAINS}")
    stereo_arr = np.asarray(stereo_48k, dtype=np.float64)
    if stereo_arr.ndim != 2 or stereo_arr.shape[0] != 2 or stereo_arr.shape[1] == 0:
        raise ValueError(
            f"Expected non-empty stereo array of shape (2, N), got {stereo_arr.shape}"
        )
    if style is not None:
        if chain_id != "pop_stage_bus/v1.1":
            raise ValueError(f"style={style!r} is only valid for 'pop_stage_bus/v1.1'")
        if style not in VALID_POP_STAGE_STYLES:
            raise ValueError(
                f"Unknown pop_stage_bus style {style!r}, expected one of {VALID_POP_STAGE_STYLES}"
            )

    rng = np.random.default_rng(seed)
    x, in_gain = normalize_to_active_dbfs(stereo_arr, -23.0, sr=SR_WORK, ref_slice=content_slice)
    params: Dict[str, Any] = {
        "chain_id": chain_id,
        "recipe_version": RECIPE_VERSION,
        "seed": int(seed),
        "in_gain": in_gain,
        "nominal": nominal,
    }

    def u(nom: float, lo: float, hi: float) -> float:
        return nom if nominal else float(rng.uniform(lo, hi))

    if chain_id == "upright_thin_room/v1.1":
        hpf = u(170.0, 130.0, 210.0)
        ls_db = u(-6.5, -9.0, -4.5)
        lpf = u(5200.0, 4000.0, 7000.0)
        wet = u(0.25, 0.15, 0.35)
        pre = u(14.0, 8.0, 24.0)
        rt60 = u(0.55, 0.35, 0.80)
        target_side = u(0.42, 0.35, 0.48)
        x = apply_sos(x, _biquad_butter_hp(hpf))
        x = apply_sos(x, _biquad_shelf(250.0, ls_db, "low"))
        x = apply_sos(x, _biquad_butter_lp(lpf))
        x = apply_linked_rms_compressor(
            x, ratio=2.5, threshold_db=-24.0, attack_ms=12.0, release_ms=110.0
        )
        x = apply_true_stereo_reverb(
            x,
            wet_mix=wet,
            rt60=rt60,
            predelay_ms=pre,
            wet_lpf_hz=3500.0,
            crossfeed=0.35,
            is_plate=False,
            rng=rng,
            content_slice=content_slice,
        )
        x = apply_ms_width_trim(x, target_side, ref_slice=content_slice)
        params.update(
            hpf=hpf, ls_db=ls_db, lpf=lpf, wet=wet, predelay_ms=pre, rt60=rt60, target_side=target_side
        )

    elif chain_id == "amp_cab_tremolo/v1.1":
        hpf = u(75.0, 55.0, 115.0)
        ratio = u(3.5, 2.5, 5.0)
        drive = u(6.0, 3.0, 9.0)
        sat_wet = u(0.65, 0.40, 0.80)
        cab_lpf = u(5000.0, 4000.0, 6500.0)
        dry_bypass = u(0.30, 0.20, 0.45)
        trem_hz = u(4.0, 2.0, 6.0)
        trem_depth = u(0.06, 0.0, 0.12)
        trem_phase = float(rng.uniform(0.0, 2.0 * math.pi))
        rt60 = u(0.65, 0.45, 0.85)
        target_side = u(0.46, 0.40, 0.55)
        x = apply_sos(x, _biquad_butter_hp(hpf))
        x = apply_linked_rms_compressor(
            x, ratio=ratio, threshold_db=-24.0, attack_ms=8.0, release_ms=95.0
        )
        x_sat = apply_oversampled_saturation(x, drive_db=drive, wet_mix=sat_wet)
        x_cab = apply_sos(apply_sos(x_sat, _biquad_butter_hp(105.0)), _biquad_butter_lp(cab_lpf))
        x = dry_bypass * x + (1.0 - dry_bypass) * x_cab
        x = apply_tremolo(x, rate_hz=trem_hz, depth=trem_depth, phase=trem_phase)
        x = apply_stereo_short_delay(x, delay_l_ms=13.0, delay_r_ms=21.0, wet_mix=0.08)
        x = apply_true_stereo_reverb(
            x,
            wet_mix=0.18,
            rt60=rt60,
            predelay_ms=10.0,
            wet_lpf_hz=4500.0,
            crossfeed=0.35,
            is_plate=False,
            rng=rng,
            content_slice=content_slice,
        )
        x = apply_ms_width_trim(x, target_side, ref_slice=content_slice)
        params.update(
            hpf=hpf,
            ratio=ratio,
            drive=drive,
            sat_wet=sat_wet,
            cab_lpf=cab_lpf,
            dry_bypass=dry_bypass,
            trem_hz=trem_hz,
            trem_depth=trem_depth,
            rt60=rt60,
            target_side=target_side,
        )

    elif chain_id == "dark_early_room/v1.1":
        ls_db = u(2.5, 1.0, 4.0)
        hs_db = u(-3.0, -6.0, -2.0)
        wet = u(0.25, 0.15, 0.35)
        pre = u(9.0, 4.0, 16.0)
        rt60 = u(0.80, 0.60, 1.00)
        target_side = u(0.38, 0.30, 0.45)
        x = apply_sos(x, _biquad_butter_hp(40.0))
        x = apply_sos(x, _biquad_shelf(220.0, ls_db, "low"))
        x = apply_sos(x, _biquad_shelf(2200.0, hs_db, "high"))
        x = apply_linked_rms_compressor(
            x, ratio=2.0, threshold_db=-25.0, attack_ms=18.0, release_ms=130.0
        )
        x = apply_true_stereo_reverb(
            x,
            wet_mix=wet,
            rt60=rt60,
            predelay_ms=pre,
            wet_lpf_hz=4000.0,
            crossfeed=0.35,
            is_plate=False,
            rng=rng,
            content_slice=content_slice,
        )
        x = apply_ms_width_trim(x, target_side, ref_slice=content_slice)
        params.update(
            ls_db=ls_db, hs_db=hs_db, wet=wet, predelay_ms=pre, rt60=rt60, target_side=target_side
        )

    elif chain_id == "soft_wide_plate/v1.1":
        hpf = u(85.0, 65.0, 110.0)
        drive = u(3.0, 0.0, 4.0)
        rt60 = u(0.65, 0.45, 0.95)
        pre = u(20.0, 12.0, 30.0)
        wet = u(0.25, 0.15, 0.35)
        target_side = u(0.50, 0.45, 0.55)
        x = apply_sos(x, _biquad_butter_hp(hpf))
        x = apply_sos(x, _biquad_shelf(3000.0, -2.0, "high"))
        x = apply_linked_rms_compressor(
            x, ratio=3.0, threshold_db=-26.0, attack_ms=18.0, release_ms=150.0
        )
        x = apply_oversampled_saturation(x, drive_db=drive, wet_mix=0.35)
        x = apply_true_stereo_reverb(
            x,
            wet_mix=wet,
            rt60=rt60,
            predelay_ms=pre,
            wet_lpf_hz=4500.0,
            crossfeed=0.55,
            is_plate=True,
            rng=rng,
            content_slice=content_slice,
        )
        x = apply_ms_width_trim(x, target_side, ref_slice=content_slice)
        params.update(
            hpf=hpf, drive=drive, rt60=rt60, predelay_ms=pre, wet=wet, target_side=target_side
        )

    elif chain_id == "pop_stage_bus/v1.1":
        bell_db = u(2.0, 0.0, 4.0)
        rt60 = u(0.40, 0.25, 0.55)
        wet = u(0.12, 0.05, 0.18)
        chosen_style = (
            style
            if style is not None
            else ("bright_mono" if rng.random() < 0.5 else "squeeze")
        )
        x = apply_sos(x, _biquad_butter_hp(62.0))
        x = apply_sos(x, _biquad_peaking(2600.0, bell_db, q=0.85))
        if chosen_style == "bright_mono":
            x = apply_linked_rms_compressor(
                x, ratio=1.6, threshold_db=-22.0, attack_ms=22.0, release_ms=85.0
            )
            x = apply_true_stereo_reverb(
                x,
                wet_mix=wet,
                rt60=rt60,
                predelay_ms=10.0,
                wet_lpf_hz=5000.0,
                crossfeed=0.35,
                is_plate=False,
                rng=rng,
                content_slice=content_slice,
            )
            x = apply_ms_width_trim(x, 0.0, ref_slice=content_slice)
        else:
            ratio = u(4.5, 3.0, 6.0)
            x = apply_linked_rms_compressor(
                x, ratio=ratio, threshold_db=-26.0, attack_ms=6.0, release_ms=95.0
            )
            x = apply_oversampled_saturation(x, drive_db=3.0, wet_mix=0.50)
            x = apply_true_stereo_reverb(
                x,
                wet_mix=wet,
                rt60=rt60,
                predelay_ms=10.0,
                wet_lpf_hz=5000.0,
                crossfeed=0.35,
                is_plate=False,
                rng=rng,
                content_slice=content_slice,
            )
            x = apply_ms_width_trim(x, u(0.29, 0.23, 0.35), ref_slice=content_slice)
        params.update(style=chosen_style, bell_db=bell_db, rt60=rt60, wet=wet)

    # Soft peak safety ceiling (-0.5 dBFS) at 48 kHz
    peak = float(np.max(np.abs(x)))
    if peak > 0.94:
        x = x * (0.94 / peak)
    return x.astype(np.float32), params


def resample_to_sr(stereo: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Bandlimited polyphase stereo resample from `src_sr` to `dst_sr`."""
    if src_sr == dst_sr:
        return np.asarray(stereo, dtype=np.float32)
    g = math.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    l = signal.resample_poly(np.asarray(stereo[0], dtype=np.float64), up, down)
    r = signal.resample_poly(np.asarray(stereo[1], dtype=np.float64), up, down)
    return np.stack([l, r], axis=0).astype(np.float32)


def resample_48k_to_16k(stereo_48k: np.ndarray) -> np.ndarray:
    """Single bandlimited stereo downsample 48 kHz -> 16 kHz (exact 1/3 ratio)."""
    return resample_to_sr(stereo_48k, SR_WORK, SR_OUT)


def resample_and_trim_to_16k(
    stereo_48k: np.ndarray,
    lead_in_sec: float,
    orig_dur_sec: float,
    orig_samples_16k: Optional[int] = None,
) -> np.ndarray:
    """Downsample full 48 kHz buffer (with lead-in & post-roll) to 16 kHz FIRST, then trim.

    Because polyphase downsampling runs before cropping, filter edge transients fall entirely
    inside the discarded lead-in and post-roll regions instead of inside the retained audio.
    """
    full_16k = resample_48k_to_16k(stereo_48k)
    s0 = int(round(lead_in_sec * SR_OUT))
    n_target = (
        orig_samples_16k if orig_samples_16k is not None else int(round(orig_dur_sec * SR_OUT))
    )
    s1 = s0 + n_target
    if full_16k.shape[1] < s1:
        full_16k = np.pad(full_16k, ((0, 0), (0, s1 - full_16k.shape[1])))
    return full_16k[:, s0:s1].copy()


def finalize_16k_audio(
    stereo_16k_trimmed: np.ndarray,
    *,
    target_dbfs: float = -23.0,
    peak_ceiling: float = 0.94,
) -> Tuple[np.ndarray, float, Dict[str, float]]:
    """Apply final -23 dBFS active RMS normalization on trimmed 16 kHz audio and measure metrics."""
    norm_16k, out_gain = normalize_to_active_dbfs(
        stereo_16k_trimmed,
        target_dbfs=target_dbfs,
        sr=SR_OUT,
        peak_ceiling=peak_ceiling,
    )
    out = norm_16k.astype(np.float32)
    metrics_16k = measure_saved_16k_metrics(out, sr=SR_OUT)
    return out, float(out_gain), metrics_16k


def verify_impulse_alignment() -> Dict[str, Tuple[int, int]]:
    """Verify every chain preserves impulse timing (48 kHz and resampled+trimmed 16 kHz)."""
    lead_in = 1.0
    orig_dur = 2.0
    post_roll = 1.0
    n_48k = int(round((lead_in + orig_dur + post_roll) * SR_WORK))
    imp_t = 0.5
    imp_idx_48k = int(round((lead_in + imp_t) * SR_WORK))
    imp_idx_16k = int(round(imp_t * SR_OUT))
    imp = np.zeros((2, n_48k), dtype=np.float64)
    imp[:, imp_idx_48k] = 0.5
    content_slice = (int(round(lead_in * SR_WORK)), int(round((lead_in + orig_dur) * SR_WORK)))

    shifts: Dict[str, Tuple[int, int]] = {}
    for cid in VALID_CHAINS:
        out_48k, _ = apply_chain(imp, cid, seed=123, nominal=True, content_slice=content_slice)
        win48 = np.abs(out_48k[0, imp_idx_48k - 50 : imp_idx_48k + 50])
        shift_48k = int(np.argmax(win48)) - 50

        out_16k = resample_and_trim_to_16k(out_48k, lead_in, orig_dur)
        win16 = np.abs(out_16k[0, imp_idx_16k - 20 : imp_idx_16k + 20])
        shift_16k = int(np.argmax(win16)) - 20
        shifts[cid] = (shift_48k, shift_16k)
    return shifts


def verify_real_attack_alignment() -> Dict[str, Dict[str, int]]:
    """Verify multi-harmonic piano-like attacks at start, interior, and end boundaries @ 16 kHz."""
    lead_in = 1.0
    orig_dur = 3.0
    post_roll = 1.5
    n_48k = int(round((lead_in + orig_dur + post_roll) * SR_WORK))
    dry_48k = np.zeros((2, n_48k), dtype=np.float64)

    attack_specs = [
        ("start_boundary", 0.020, 261.63),
        ("interior", 1.200, 440.00),
        ("end_boundary", orig_dur - 0.030, 329.63),
    ]
    for _label, t_rel, f0 in attack_specs:
        i0 = int(round((lead_in + t_rel) * SR_WORK))
        dur_samps = min(int(round(0.45 * SR_WORK)), n_48k - i0)
        tt = np.arange(dur_samps, dtype=np.float64) / SR_WORK
        env = (1.0 - np.exp(-tt / 0.0005)) * np.exp(-tt / 0.14)
        tone = np.zeros_like(tt)
        for h in range(1, 8):
            tone += (1.0 / (h ** 1.15)) * np.sin(2.0 * math.pi * f0 * h * tt)
        thump = 0.35 * np.exp(-tt / 0.0025) * np.sin(2.0 * math.pi * 1100.0 * tt)
        sig = 0.25 * (env * tone + thump)
        dry_48k[0, i0 : i0 + dur_samps] += sig
        dry_48k[1, i0 : i0 + dur_samps] += sig * 0.92

    content_slice = (int(round(lead_in * SR_WORK)), int(round((lead_in + orig_dur) * SR_WORK)))
    dry_16k = resample_and_trim_to_16k(dry_48k, lead_in, orig_dur)
    dry_16k, _, _ = finalize_16k_audio(dry_16k)
    dry_mid = 0.5 * (dry_16k[0] + dry_16k[1]).astype(np.float64)

    def _onset_index(mid_1d: np.ndarray, expected_idx: int) -> int:
        lo = max(0, expected_idx - 10)
        hi = min(len(mid_1d), expected_idx + 40)
        seg = np.abs(mid_1d[lo:hi])
        pk = float(np.max(seg))
        above = np.flatnonzero(seg >= 0.20 * pk)
        return lo + int(above[0]) if above.size > 0 else expected_idx

    dry_onsets = {
        label: _onset_index(dry_mid, int(round(t_rel * SR_OUT)))
        for label, t_rel, _ in attack_specs
    }

    results: Dict[str, Dict[str, int]] = {}
    for cid in VALID_CHAINS:
        out_48k, _ = apply_chain(dry_48k, cid, seed=456, nominal=True, content_slice=content_slice)
        out_16k = resample_and_trim_to_16k(out_48k, lead_in, orig_dur)
        out_16k, _, _ = finalize_16k_audio(out_16k)
        wet_mid = 0.5 * (out_16k[0] + out_16k[1]).astype(np.float64)
        chain_res: Dict[str, int] = {}
        for label, t_rel, _ in attack_specs:
            exp_idx = int(round(t_rel * SR_OUT))
            wet_onset = _onset_index(wet_mid, exp_idx)
            chain_res[label] = int(wet_onset - dry_onsets[label])
        results[cid] = chain_res
    return results


def verify_ir_lpf_damping() -> Dict[str, float]:
    """Verify room early reflections are filtered by wet LPF (high-freq energy > 2.5*fc < 2%)."""
    rng = np.random.default_rng(777)
    ratios: Dict[str, float] = {}
    for lpf_hz in (3500.0, 4500.0):
        ll, _lr, _rl, _rr = build_reference_ir(
            rt60=0.55,
            predelay_ms=10.0,
            wet_lpf_hz=lpf_hz,
            crossfeed=0.35,
            is_plate=False,
            rng=rng,
        )
        er_win = ll[int(0.010 * SR_WORK) : int(0.060 * SR_WORK)]
        er_win = er_win * np.hanning(len(er_win))
        freqs = np.fft.rfftfreq(len(er_win), d=1.0 / SR_WORK)
        mag2 = np.abs(np.fft.rfft(er_win)) ** 2
        hf_ratio = float(np.sum(mag2[freqs > 2.5 * lpf_hz]) / (np.sum(mag2) + 1e-18))
        ratios[f"lpf_{int(lpf_hz)}hz_hf_pct"] = hf_ratio * 100.0
    return ratios


def run_self_verification() -> None:
    print(f"=== Offline FX Chains {RECIPE_VERSION} DSP Verification ===")
    imp_shifts = verify_impulse_alignment()
    for k, (s48, s16) in imp_shifts.items():
        print(
            f"  [impulse] {k:28s}: 48k={s48:+d} samp ({s48/SR_WORK*1000:+.3f} ms) | "
            f"16k={s16:+d} samp ({s16/SR_OUT*1000:+.3f} ms)"
        )
    if not all(abs(s48) <= 2 and abs(s16) <= 1 for s48, s16 in imp_shifts.values()):
        raise AssertionError(f"Unexpected impulse shift: {imp_shifts}")

    atk_shifts = verify_real_attack_alignment()
    for k, d in atk_shifts.items():
        print(
            f"  [attack ] {k:28s}: start={d['start_boundary']:+d} | "
            f"interior={d['interior']:+d} | end={d['end_boundary']:+d} samples @ 16 kHz"
        )
    if not all(abs(v) <= 1 for d in atk_shifts.values() for v in d.values()):
        raise AssertionError(f"Real-attack alignment exceeded +/- 1 sample @ 16 kHz: {atk_shifts}")

    lpf_stats = verify_ir_lpf_damping()
    for k, v in lpf_stats.items():
        print(f"  [ir-lpf ] {k:28s}: {v:.4f}% energy above 2.5*fc")
    if not all(v < 2.0 for v in lpf_stats.values()):
        raise AssertionError(f"Unfiltered ER HF energy detected: {lpf_stats}")

    print("ALL DSP VERIFICATION CHECKS PASSED.")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Apply or verify versioned Option 2 offline FX chains (v1.1)."
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run impulse alignment, real-attack boundary, and IR wet-LPF verification checks.",
    )
    parser.add_argument("--input", type=Path, default=None, help="Input dry WAV/FLAC audio file.")
    parser.add_argument("--output", type=Path, default=None, help="Output processed WAV/FLAC path.")
    parser.add_argument("--chain", choices=VALID_CHAINS, default=None, help="FX chain recipe ID.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--nominal", action="store_true", help="Use nominal chain parameters.")
    parser.add_argument(
        "--style",
        choices=VALID_POP_STAGE_STYLES,
        default=None,
        help="Optional sub-style for pop_stage_bus/v1.1.",
    )
    parser.add_argument(
        "--lead-in",
        type=float,
        default=0.0,
        help="Lead-in padding in seconds already present in input (trimmed after 16 kHz resample).",
    )
    parser.add_argument(
        "--post-roll",
        type=float,
        default=0.0,
        help="Post-roll padding in seconds already present in input (trimmed after 16 kHz resample).",
    )
    parser.add_argument(
        "--keep-48k",
        action="store_true",
        help="Save 48 kHz output without downsampling/trimming to 16 kHz.",
    )
    args = parser.parse_args(argv)

    if args.verify:
        run_self_verification()
        if args.input is None:
            return

    if args.input is None or args.output is None or args.chain is None:
        parser.error("Provide --verify or all of --input, --output, and --chain.")
    if args.lead_in < 0.0 or args.post_roll < 0.0:
        parser.error("--lead-in and --post-roll must be >= 0.0.")

    import soundfile as sf

    data, sr = sf.read(str(args.input), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        stereo = np.stack([data[:, 0], data[:, 0]], axis=0)
    elif data.shape[1] >= 2:
        stereo = data[:, :2].T.copy()
    else:
        raise ValueError(f"Unsupported channel count {data.shape[1]} in {args.input}")

    stereo_48k = resample_to_sr(stereo, sr, SR_WORK)
    total_dur = stereo_48k.shape[1] / float(SR_WORK)
    orig_dur = total_dur - float(args.lead_in) - float(args.post_roll)
    if orig_dur <= 0.0:
        raise ValueError(
            f"lead_in ({args.lead_in}s) + post_roll ({args.post_roll}s) >= audio duration ({total_dur:.3f}s)"
        )
    content_slice = (
        int(round(args.lead_in * SR_WORK)),
        int(round((args.lead_in + orig_dur) * SR_WORK)),
    )
    wet_48k, params = apply_chain(
        stereo_48k,
        args.chain,
        seed=int(args.seed),
        nominal=bool(args.nominal),
        style=args.style,
        content_slice=content_slice,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    subtype = "PCM_24" if args.output.suffix.lower() in (".flac", ".wav") else None
    if args.keep_48k:
        sf.write(str(args.output), wet_48k.T, SR_WORK, subtype=subtype)
        metrics = measure_acoustic_metrics(wet_48k, sr=SR_WORK)
    else:
        wet_16k = resample_and_trim_to_16k(wet_48k, args.lead_in, orig_dur)
        wet_16k, out_gain, metrics = finalize_16k_audio(wet_16k)
        params["out_gain_16k"] = out_gain
        sf.write(str(args.output), wet_16k.T, SR_OUT, subtype=subtype)

    print(json.dumps({"output": str(args.output), "params": params, "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
