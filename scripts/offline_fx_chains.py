"""Offline DAW/Plugin FX Chains (v2.0) — unified single source of truth for synthetic piano pools.

Implements 12 versioned pure-CPU downstream FX chains applied offline to acoustic piano renders
(keeping physical-modeling synths strictly acoustic):

  Legacy v1.1 chains (preserved verbatim for backward compatibility):
    1. upright_thin_room/v1.1
    2. amp_cab_tremolo/v1.1
    3. dark_early_room/v1.1
    4. soft_wide_plate/v1.1
    5. pop_stage_bus/v1.1

  Unified legacy v1.0 chains (previously diverged in multi_engine_pool v5/v6/v7):
    6. studio_comp_agc/v1.0
    7. subtle_sustain_damp/v1.0

  Upgraded v2.0 processed-piano chains (co-designed for Logic OOD & multi_engine_pool_v8):
    8. amp_cab_overdrive/v2.0
    9. modern_layered_mod/v2.0
   10. pop_squeeze_comp/v2.0
   11. cinematic_long_plate/v2.0
   12. vintage_narrow_upright/v2.0

DSP invariants:
  - Zero-latency offline onset alignment (< 1.0 ms across every chain at both 48 kHz and
    resampled+trimmed 16 kHz; legacy v1.1 chains stay within <=2 @ 48k / <=1 @ 16k). All EQ,
    speaker-cabinet, compressor, delay, and envelope stages are strictly causal; 4x polyphase
    oversampling uses centered zero-phase `resample_poly` with bounded pre-onset ringing
    (< -25 dB relative to impulse peak). On hard-panned stereo inputs, global peak alignment is
    enforced on dominant channel, mid `(L+R)/2`, and stereo magnitude `sqrt(L^2 + R^2)`, while
    direct-arrival onset timing is verified separately on the quiet channel before cross-fed
    wet returns arrive.
  - Room early reflections are inserted BEFORE the wet LPF (properly damped, never raw impulses).
  - Reverb wet-bus RMS normalization uses a single shared dry-derived active frame mask for both
    dry and wet RMS measurement (with an additional +6 dB wet-gain cap on v2.0 chains).
  - FFmpeg `acompressor` strictly enforces sample-count alignment (raises RuntimeError if
    `abs(n_out - n_samples) > 16`; trims/pads only for minor framing deltas `<= 16` samples).
  - 48 kHz -> 16 kHz polyphase resampling happens BEFORE trimming lead-in/post-roll
    (`resample_and_trim_to_16k`) so polyphase filter edges fall inside discarded padding.
  - Final saved 16 kHz clips are active-RMS normalized to -23.0 dBFS (peak capped at 0.94) on the
    trimmed 16 kHz output (excluding post-roll), preventing Rust loader silence-gate drop-outs.
  - Deterministic seeding via `np.random.default_rng(seed)` and mono-compatible stereo direct paths.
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
RECIPE_VERSION = "v2.0"
IMPLEMENTATION_REVISION = "fx_v2.0.1"

LEGACY_V11_CHAINS: Tuple[str, ...] = (
    "upright_thin_room/v1.1",
    "amp_cab_tremolo/v1.1",
    "dark_early_room/v1.1",
    "soft_wide_plate/v1.1",
    "pop_stage_bus/v1.1",
)
LEGACY_V10_CHAINS: Tuple[str, ...] = (
    "studio_comp_agc/v1.0",
    "subtle_sustain_damp/v1.0",
)
LEGACY_CHAINS: Tuple[str, ...] = LEGACY_V11_CHAINS + LEGACY_V10_CHAINS

V2_CHAINS: Tuple[str, ...] = (
    "amp_cab_overdrive/v2.0",
    "modern_layered_mod/v2.0",
    "pop_squeeze_comp/v2.0",
    "cinematic_long_plate/v2.0",
    "vintage_narrow_upright/v2.0",
)
VALID_CHAINS: Tuple[str, ...] = LEGACY_CHAINS + V2_CHAINS

# Whole-pool clip weights summing to 100 for multi_engine_pool_v8 (58% clean_dry / 42% FX).
DEFAULT_POOL_V8_WEIGHTS: Dict[str, int] = {
    "clean_dry": 58,
    "amp_cab_overdrive/v2.0": 18,
    "modern_layered_mod/v2.0": 9,
    "pop_squeeze_comp/v2.0": 3,
    "cinematic_long_plate/v2.0": 4,
    "vintage_narrow_upright/v2.0": 4,
    "studio_comp_agc/v1.0": 2,
    "subtle_sustain_damp/v1.0": 2,
}
# Whole-pool clip weights summing to 100 for multi_engine_pool_v8.1 (67% clean_dry / 33% FX):
# halves amp_cab_overdrive/v2.0 (18 -> 9) and shifts those 9 points back to clean_dry (58 -> 67),
# keeping all other chain weights identical to DEFAULT_POOL_V8_WEIGHTS.
DEFAULT_POOL_V8_1_WEIGHTS: Dict[str, int] = {
    "clean_dry": 67,
    "amp_cab_overdrive/v2.0": 9,
    "modern_layered_mod/v2.0": 9,
    "pop_squeeze_comp/v2.0": 3,
    "cinematic_long_plate/v2.0": 4,
    "vintage_narrow_upright/v2.0": 4,
    "studio_comp_agc/v1.0": 2,
    "subtle_sustain_damp/v1.0": 2,
}
V2_DEFAULT_CHAINS: Tuple[str, ...] = tuple(
    cid for cid in DEFAULT_POOL_V8_WEIGHTS if cid != "clean_dry"
)
V2_DEFAULT_WET_WEIGHTS: Dict[str, float] = {
    cid: float(w) for cid, w in DEFAULT_POOL_V8_WEIGHTS.items() if cid != "clean_dry"
}
V2_DEFAULT_WET_FRACTION: float = (
    sum(w for cid, w in DEFAULT_POOL_V8_WEIGHTS.items() if cid != "clean_dry")
    / float(sum(DEFAULT_POOL_V8_WEIGHTS.values()))
)

VALID_POP_STAGE_STYLES = ("bright_mono", "squeeze")
VALID_AMP_CAB_MODES = ("1x12_open", "2x12_closed")

_CHAIN_RECIPE_VERSION: Dict[str, str] = {
    cid: cid.rsplit("/", 1)[-1] for cid in VALID_CHAINS
}


def chain_recipe_version(chain_id: str) -> str:
    """Return the version suffix (e.g. 'v1.1', 'v1.0', 'v2.0') for a registered chain ID."""
    if chain_id not in _CHAIN_RECIPE_VERSION:
        raise ValueError(f"Unknown chain_id {chain_id!r}, expected one of {VALID_CHAINS}")
    return _CHAIN_RECIPE_VERSION[chain_id]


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


def _biquad_butter_hp(fc: float, sr: int = SR_WORK, order: int = 2) -> np.ndarray:
    return signal.butter(order, min(0.98, fc / (0.5 * sr)), btype="highpass", output="sos")


def _biquad_butter_lp(fc: float, sr: int = SR_WORK, order: int = 2) -> np.ndarray:
    return signal.butter(order, min(0.98, fc / (0.5 * sr)), btype="lowpass", output="sos")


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


def peak_release_envelope(peak_1d: np.ndarray, release_ms: float, sr: int = SR_WORK) -> np.ndarray:
    """Exact causal peak follower with instantaneous attack and exponential release.

    Computes ``E[n] = max(peak_1d[n], a * E[n-1])`` with ``E[-1] = 0`` and
    ``a = exp(-1000.0 / (sr * release_ms))``, vectorized in bounded blocks so float64
    exponents remain well-conditioned (``a^-block <= e^10``) while matching the scalar
    recurrence to machine precision.
    """
    p = np.asarray(peak_1d, dtype=np.float64)
    n = p.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if release_ms <= 0.0:
        return p.copy()
    log_a = -1000.0 / (float(sr) * float(release_ms))
    a = math.exp(log_a)
    if a <= 0.0:
        return p.copy()
    block = max(1, min(4096, int(10.0 / max(1e-12, -log_a))))
    idx = np.arange(block, dtype=np.float64)
    fwd_pow = np.exp(log_a * idx)
    inv_pow = np.exp(-log_a * idx)
    decay_from_prev = np.exp(log_a * (idx + 1.0))

    out = np.empty(n, dtype=np.float64)
    prev = 0.0
    for start in range(0, n, block):
        end = min(n, start + block)
        m = end - start
        blk = p[start:end]
        loc = np.maximum.accumulate(blk * inv_pow[:m]) * fwd_pow[:m]
        if prev > 0.0:
            np.maximum(loc, prev * decay_from_prev[:m], out=out[start:end])
        else:
            out[start:end] = loc
        prev = float(out[end - 1])
    return out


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


def apply_asymmetric_tanh_saturation(
    stereo: np.ndarray,
    *,
    drive_db: float,
    bias: float,
    wet_mix: float,
    sr: int = SR_WORK,
) -> np.ndarray:
    """4x oversampled zero-centered asymmetric tanh saturation with unity small-signal slope."""
    if drive_db <= 0.05 or wet_mix <= 1e-6 or float(np.max(np.abs(stereo))) == 0.0:
        return stereo.copy()
    g = 10.0 ** (drive_db / 20.0)
    tb = math.tanh(bias)
    slope0 = max(1e-6, g * (1.0 - tb * tb))
    n = stereo.shape[1]
    up_l = signal.resample_poly(stereo[0], 4, 1)
    up_r = signal.resample_poly(stereo[1], 4, 1)
    sat_l = (np.tanh(g * up_l + bias) - tb) / slope0
    sat_r = (np.tanh(g * up_r + bias) - tb) / slope0
    dn_l = signal.resample_poly(sat_l, 1, 4)[:n]
    dn_r = signal.resample_poly(sat_r, 1, 4)[:n]
    sat = apply_sos(np.stack([dn_l, dn_r], axis=0), _biquad_butter_hp(25.0, sr=sr, order=1))
    return (1.0 - wet_mix) * stereo + wet_mix * sat


def apply_amp_overdrive(
    stereo: np.ndarray,
    *,
    drive1_db: float,
    bias: float,
    drive2_db: float,
    hard_mix: float,
    sr: int = SR_WORK,
) -> np.ndarray:
    """Two-stage asymmetric tube/transistor overdrive inside one 4x oversampling round trip."""
    if stereo.shape[1] == 0 or float(np.max(np.abs(stereo))) == 0.0:
        return stereo.copy()
    n = stereo.shape[1]
    g1 = 10.0 ** (drive1_db / 20.0)
    g2 = 10.0 ** (drive2_db / 20.0)
    tb = math.tanh(bias)

    def _stage(ch: np.ndarray) -> np.ndarray:
        up = signal.resample_poly(ch, 4, 1)
        u = np.tanh(g1 * up + bias) - tb
        z = g2 * u
        v = (1.0 - hard_mix) * np.tanh(z) + hard_mix * np.clip(z, -0.75, 0.90)
        return signal.resample_poly(v, 1, 4)[:n]

    sat = np.stack([_stage(stereo[0]), _stage(stereo[1])], axis=0)
    return apply_sos(sat, _biquad_butter_hp(25.0, sr=sr, order=1))


def apply_speaker_cabinet(
    stereo: np.ndarray,
    *,
    body_hz: float,
    body_db: float,
    body_q: float,
    mid_hz: float,
    mid_db: float,
    mid_q: float,
    pres_hz: float,
    pres_db: float,
    pres_q: float,
    cone_hz: float,
    sr: int = SR_WORK,
) -> np.ndarray:
    """Causal minimum-phase multi-mode speaker cabinet (3 resonant bells + 4th-order LR cone LPF)."""
    lp2 = _biquad_butter_lp(cone_hz, sr=sr, order=2)
    sos = np.vstack(
        [
            _biquad_peaking(body_hz, body_db, q=body_q, sr=sr),
            _biquad_peaking(mid_hz, mid_db, q=mid_q, sr=sr),
            _biquad_peaking(pres_hz, pres_db, q=pres_q, sr=sr),
            lp2,
            lp2,
        ]
    )
    return apply_sos(stereo, sos)


def apply_transient_lift(
    stereo: np.ndarray,
    *,
    lift_db: float,
    fast_rel_ms: float = 2.0,
    slow_rel_ms: float = 25.0,
    sr: int = SR_WORK,
) -> np.ndarray:
    """Causal linked onset transient lift using fast/slow peak followers (no time advance)."""
    if abs(lift_db) < 1e-6 or stereo.shape[1] == 0:
        return stereo.copy()
    p = np.maximum(np.abs(stereo[0]), np.abs(stereo[1]))
    fast = peak_release_envelope(p, fast_rel_ms, sr=sr)
    slow = peak_release_envelope(p, slow_rel_ms, sr=sr)
    slow_prev = np.empty_like(slow)
    slow_prev[0] = 0.0
    if slow.shape[0] > 1:
        slow_prev[1:] = slow[:-1]
    w = np.clip((fast - slow_prev) / np.maximum(fast, 1e-12), 0.0, 1.0)
    gain = np.power(10.0, (lift_db * w) / 20.0)
    return stereo * gain[None, :]


def apply_parallel_harmonic_exciter(
    stereo: np.ndarray,
    *,
    hp_hz: float,
    drive_db: float,
    return_gain: float,
    lp_hz: float = 6500.0,
    sr: int = SR_WORK,
    content_slice: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Parallel high-band 4x tanh harmonic exciter with linear small-signal component subtracted."""
    if return_gain <= 1e-6 or stereo.shape[1] == 0:
        return stereo.copy()
    n = stereo.shape[1]
    hp = apply_sos(stereo, _biquad_butter_hp(hp_hz, sr=sr, order=2))
    hp_ref = hp[:, content_slice[0] : content_slice[1]] if content_slice is not None else hp
    hp_rms = active_rms(hp_ref, sr=sr)
    if hp_rms <= 1e-9:
        return stereo.copy()

    # Scale HP copy to a consistent -9 dBFS (~0.35 RMS) working point so 3-7 dB drive sits
    # squarely in the tanh nonlinear knee across both dark and bright piano renders.
    work_rms = 0.35
    scale = work_rms / hp_rms
    g = 10.0 ** (drive_db / 20.0)

    def _excite_ch(ch: np.ndarray) -> np.ndarray:
        up = signal.resample_poly(ch * scale, 4, 1)
        # Pure nonlinear residual: d/du [tanh(g*u)/g - u]|_{u=0} = 0
        res_up = np.tanh(g * up) / g - up
        return signal.resample_poly(res_up, 1, 4)[:n] / scale

    res = np.stack([_excite_ch(hp[0]), _excite_ch(hp[1])], axis=0)
    res = apply_sos(res, _biquad_butter_lp(lp_hz, sr=sr, order=2))
    return stereo + return_gain * res


def apply_anchored_stereo_chorus(
    stereo: np.ndarray,
    *,
    base_delay_ms: float,
    excursion_ms: float,
    rate_hz: float,
    phase_l_rad: float,
    phase_sep_deg: float,
    tap_gain: float,
    sr: int = SR_WORK,
) -> np.ndarray:
    """Zero-latency mono-safe stereo chorus: unity direct path + mid-fed positive L/R delay taps."""
    n = stereo.shape[1]
    if tap_gain <= 1e-6 or n == 0:
        return stereo.copy()
    mid = 0.5 * (stereo[0] + stereo[1])
    t = np.arange(n, dtype=np.float64) / float(sr)
    idx_base = np.arange(n, dtype=np.float64)
    phase_r_rad = phase_l_rad + math.radians(phase_sep_deg)

    def _fractional_tap(phase: float) -> np.ndarray:
        delay_ms = base_delay_ms + excursion_ms * np.sin(2.0 * math.pi * rate_hz * t + phase)
        delay_samps = np.maximum(0.0, delay_ms * (sr / 1000.0))
        src = idx_base - delay_samps
        i0 = np.floor(src).astype(np.int64)
        frac = src - i0
        i1 = i0 + 1

        valid0 = (i0 >= 0) & (i0 < n)
        valid1 = (i1 >= 0) & (i1 < n)
        v0 = np.where(valid0, mid[np.clip(i0, 0, n - 1)], 0.0)
        v1 = np.where(valid1, mid[np.clip(i1, 0, n - 1)], 0.0)
        return (1.0 - frac) * v0 + frac * v1

    tap_l = _fractional_tap(phase_l_rad)
    tap_r = _fractional_tap(phase_r_rad)
    return np.stack([stereo[0] + tap_gain * tap_l, stereo[1] + tap_gain * tap_r], axis=0)


def apply_single_slap_delay(
    stereo: np.ndarray,
    *,
    delay_ms: float,
    gain: float,
    sr: int = SR_WORK,
) -> np.ndarray:
    """Add a single causal mono-preserving slap echo tap at `delay_ms`."""
    if gain <= 1e-6 or stereo.shape[1] == 0:
        return stereo.copy()
    d = max(1, int(round(delay_ms * sr / 1000.0)))
    n = stereo.shape[1]
    out = stereo.copy()
    if d < n:
        out[:, d:] += gain * stereo[:, : n - d]
    return out


def apply_linked_peak_limiter(stereo: np.ndarray, ceiling: float) -> np.ndarray:
    """Instantaneous zero-latency stereo-linked peak limiter."""
    if stereo.shape[1] == 0 or ceiling <= 0.0:
        return stereo.copy()
    p = np.maximum(np.abs(stereo[0]), np.abs(stereo[1]))
    gain = np.minimum(1.0, float(ceiling) / np.maximum(p, 1e-12))
    return stereo * gain[None, :]


def build_reference_ir(
    *,
    rt60: float,
    predelay_ms: float,
    wet_lpf_hz: float,
    crossfeed: float,
    is_plate: bool,
    rng: np.random.Generator,
    sr: int = SR_WORK,
    wet_hpf_hz: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Four-path true stereo IR (ll, lr, rl, rr) with early reflections damped by the wet LPF."""
    n_tail = max(int(round(1.5 * rt60 * sr)), int(round(0.2 * sr)))
    t = np.arange(n_tail, dtype=np.float64) / sr
    buildup_s = 0.022 if is_plate else 0.010
    attack_env = np.minimum(1.0, t / buildup_s)
    decay_env = 10.0 ** (-3.0 * t / max(0.08, rt60))
    env = attack_env * decay_env
    sos_lp = _biquad_butter_lp(wet_lpf_hz, sr)
    sos_hp = _biquad_butter_hp(wet_hpf_hz, sr) if wet_hpf_hz is not None else None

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
        if sos_hp is not None:
            filt = signal.sosfilt(sos_hp, filt)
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
    wet_hpf_hz: Optional[float] = None,
    max_wet_gain_db: Optional[float] = None,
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
        wet_hpf_hz=wet_hpf_hz,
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
        gain = dry_rms / w_rms
        if max_wet_gain_db is not None:
            gain = min(gain, 10.0 ** (max_wet_gain_db / 20.0))
        wet = wet * gain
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


def apply_ms_side_scale(stereo: np.ndarray, side_scale: float) -> np.ndarray:
    """Multiply M/S side channel S=(L-R)/2 directly by `side_scale` while leaving mid M intact."""
    m = 0.5 * (stereo[0] + stereo[1])
    s = 0.5 * (stereo[0] - stereo[1]) * float(side_scale)
    return np.stack([m + s, m - s], axis=0)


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
    """Process full stereo 48 kHz performance through a versioned offline FX chain."""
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
    if content_slice is not None:
        s0, s1 = int(content_slice[0]), int(content_slice[1])
        if s0 < 0 or s1 > stereo_arr.shape[1] or s0 >= s1:
            raise ValueError(
                f"Invalid content_slice {content_slice!r} for buffer length {stereo_arr.shape[1]}; "
                "expected 0 <= start < end <= N"
            )
        content_slice = (s0, s1)

    rng = np.random.default_rng(seed)
    x, in_gain = normalize_to_active_dbfs(stereo_arr, -23.0, sr=SR_WORK, ref_slice=content_slice)
    recipe_ver = chain_recipe_version(chain_id)
    params: Dict[str, Any] = {
        "chain_id": chain_id,
        "recipe_version": recipe_ver,
        "implementation_revision": IMPLEMENTATION_REVISION,
        "seed": int(seed),
        "in_gain": in_gain,
        "nominal": nominal,
    }

    def u(nom: float, lo: float, hi: float) -> float:
        return nom if nominal else float(rng.uniform(lo, hi))

    # =========================================================================
    # LEGACY v1.1 CHAINS (preserved verbatim, identical RNG draw order)
    # =========================================================================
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

    # =========================================================================
    # UNIFIED LEGACY v1.0 CHAINS (schema-compatible reconstructions)
    # =========================================================================
    elif chain_id == "studio_comp_agc/v1.0":
        attack_ms = u(3.25, 1.5, 5.0)
        release_ms = u(72.5, 45.0, 100.0)
        thresh_db = u(-27.0, -30.0, -24.0)
        ratio = u(6.0, 4.0, 8.0)
        makeup_db = u(11.0, 8.0, 14.0)
        shelf_db = u(0.0, -1.5, 1.5)
        limiter_ceil = u(0.885, 0.85, 0.92)

        x = apply_linked_rms_compressor(
            x,
            ratio=ratio,
            threshold_db=thresh_db,
            attack_ms=attack_ms,
            release_ms=release_ms,
        )
        x = x * (10.0 ** (makeup_db / 20.0))
        x = apply_sos(x, _biquad_shelf(3000.0, shelf_db, "high"))
        x = apply_linked_peak_limiter(x, limiter_ceil)
        params.update(
            attack_ms=attack_ms,
            release_ms=release_ms,
            thresh_db=thresh_db,
            ratio=ratio,
            makeup_db=makeup_db,
            shelf_db=shelf_db,
            limiter_ceil=limiter_ceil,
            reconstruction="schema_compatible_v1.0",
        )

    elif chain_id == "subtle_sustain_damp/v1.0":
        fast_rel_ms = u(44.0, 28.0, 60.0)
        slow_rel_ms = u(2300.0, 1800.0, 2800.0)
        exponent = u(0.80, 0.65, 0.95)
        floor_db = u(-9.0, -12.0, -6.0)

        p = np.maximum(np.abs(x[0]), np.abs(x[1]))
        e_fast = peak_release_envelope(p, fast_rel_ms, sr=SR_WORK)
        e_slow = peak_release_envelope(p, slow_rel_ms, sr=SR_WORK)
        floor_lin = 10.0 ** (floor_db / 20.0)
        silent_mask = (e_fast < 1e-12) & (e_slow < 1e-12)
        ratio_env = np.clip(e_fast / np.maximum(e_slow, 1e-12), 0.0, 1.0)
        gain = np.where(silent_mask, 1.0, np.maximum(floor_lin, np.power(ratio_env, exponent)))
        x = x * gain[None, :]
        params.update(
            fast_rel_ms=fast_rel_ms,
            slow_rel_ms=slow_rel_ms,
            exponent=exponent,
            floor_db=floor_db,
            reconstruction="schema_compatible_v1.0",
        )

    # =========================================================================
    # UPGRADED v2.0 PROCESSED-PIANO CHAINS
    # =========================================================================
    elif chain_id == "amp_cab_overdrive/v2.0":
        x_cal = x.copy()
        pickup_hpf = u(87.5, 65.0, 110.0)
        pickup_ls_db = u(-3.0, -5.0, -1.0)
        pickup_bell_hz = u(1600.0, 1100.0, 2100.0)
        pickup_bell_db = u(3.5, 2.0, 5.0)
        pickup_bell_q = u(0.95, 0.7, 1.2)

        drive1_db = u(15.0, 10.0, 20.0)
        bias = u(0.12, 0.06, 0.18)
        drive2_db = u(5.0, 2.0, 8.0)
        hard_mix = u(0.275, 0.15, 0.40)

        cab_mode = VALID_AMP_CAB_MODES[0] if nominal else (
            VALID_AMP_CAB_MODES[0] if rng.random() < 0.5 else VALID_AMP_CAB_MODES[1]
        )
        if cab_mode == "1x12_open":
            body_hz = u(127.5, 105.0, 150.0)
            body_db = u(3.0, 2.0, 4.0)
            body_q = u(0.85, 0.7, 1.0)
            mid_hz = u(925.0, 700.0, 1150.0)
            mid_db = u(2.0, 1.0, 3.0)
            mid_q = u(0.90, 0.7, 1.1)
            pres_hz = u(2900.0, 2300.0, 3500.0)
            pres_db = u(3.0, 2.0, 4.0)
            pres_q = u(0.85, 0.7, 1.0)
            cone_hz = u(5400.0, 4800.0, 6000.0)
        else:
            body_hz = u(97.5, 80.0, 115.0)
            body_db = u(4.0, 3.0, 5.0)
            body_q = u(1.0, 0.8, 1.2)
            mid_hz = u(650.0, 450.0, 850.0)
            mid_db = u(-2.75, -4.0, -1.5)
            mid_q = u(0.85, 0.7, 1.0)
            pres_hz = u(2500.0, 2000.0, 3000.0)
            pres_db = u(2.5, 1.5, 3.5)
            pres_q = u(0.85, 0.7, 1.0)
            cone_hz = u(5050.0, 4500.0, 5600.0)

        # 90% of clips have exact 0% bypass; 10% blend 0-15% calibrated clean signal
        dry_bypass = 0.0 if (nominal or rng.random() >= 0.10) else float(rng.uniform(0.0, 0.15))

        trem_on = False if nominal else (rng.random() < 0.40)
        trem_hz = float(rng.uniform(2.5, 6.0)) if trem_on else 0.0
        trem_depth = float(rng.uniform(0.04, 0.18)) if trem_on else 0.0
        trem_phase = float(rng.uniform(0.0, 2.0 * math.pi)) if trem_on else 0.0

        slap_on = False if nominal else (rng.random() < 0.30)
        slap_ms = float(rng.uniform(55.0, 95.0)) if slap_on else 0.0
        slap_gain = float(rng.uniform(0.04, 0.09)) if slap_on else 0.0

        room_on = False if nominal else (rng.random() < 0.50)
        room_wet = float(rng.uniform(0.06, 0.14)) if room_on else 0.0
        room_pre = float(rng.uniform(8.0, 18.0)) if room_on else 0.0
        room_rt60 = float(rng.uniform(0.35, 0.70)) if room_on else 0.0

        # Front-end pickup / piezo pre-EQ
        pre_sos = np.vstack(
            [
                _biquad_butter_hp(pickup_hpf),
                _biquad_shelf(220.0, pickup_ls_db, "low"),
                _biquad_peaking(pickup_bell_hz, pickup_bell_db, q=pickup_bell_q),
            ]
        )
        x_pre = apply_sos(x_cal, pre_sos)
        # Multi-stage asymmetric tube/transistor saturation BEFORE speaker cabinet
        x_drv = apply_amp_overdrive(
            x_pre,
            drive1_db=drive1_db,
            bias=bias,
            drive2_db=drive2_db,
            hard_mix=hard_mix,
        )
        x_cab = apply_speaker_cabinet(
            x_drv,
            body_hz=body_hz,
            body_db=body_db,
            body_q=body_q,
            mid_hz=mid_hz,
            mid_db=mid_db,
            mid_q=mid_q,
            pres_hz=pres_hz,
            pres_db=pres_db,
            pres_q=pres_q,
            cone_hz=cone_hz,
        )
        # Level-match cab output to calibrated input active RMS before optional clean blend
        cal_ref = x_cal[:, content_slice[0] : content_slice[1]] if content_slice else x_cal
        cab_ref = x_cab[:, content_slice[0] : content_slice[1]] if content_slice else x_cab
        mask_cal, hop_cal = active_frame_mask(cal_ref, sr=SR_WORK)
        cal_rms = active_rms_on_mask(cal_ref, mask_cal, hop_cal)
        cab_rms = active_rms_on_mask(cab_ref, mask_cal, hop_cal)
        if cab_rms <= 1e-9:
            cab_rms = active_rms(cab_ref, sr=SR_WORK)
        if cal_rms > 1e-9 and cab_rms > 1e-9:
            x_cab = x_cab * (cal_rms / cab_rms)

        x = (1.0 - dry_bypass) * x_cab + dry_bypass * x_cal
        if trem_on:
            x = apply_tremolo(x, rate_hz=trem_hz, depth=trem_depth, phase=trem_phase)
        if slap_on:
            x = apply_single_slap_delay(x, delay_ms=slap_ms, gain=slap_gain)
        if room_on:
            x = apply_true_stereo_reverb(
                x,
                wet_mix=room_wet,
                rt60=room_rt60,
                predelay_ms=room_pre,
                wet_lpf_hz=3500.0,
                crossfeed=0.30,
                is_plate=False,
                rng=rng,
                content_slice=content_slice,
                max_wet_gain_db=6.0,
            )
        params.update(
            pickup_hpf=pickup_hpf,
            pickup_ls_db=pickup_ls_db,
            pickup_bell_hz=pickup_bell_hz,
            pickup_bell_db=pickup_bell_db,
            pickup_bell_q=pickup_bell_q,
            drive1_db=drive1_db,
            bias=bias,
            drive2_db=drive2_db,
            hard_mix=hard_mix,
            cab_mode=cab_mode,
            body_hz=body_hz,
            body_db=body_db,
            body_q=body_q,
            mid_hz=mid_hz,
            mid_db=mid_db,
            mid_q=mid_q,
            pres_hz=pres_hz,
            pres_db=pres_db,
            pres_q=pres_q,
            cone_hz=cone_hz,
            dry_bypass=dry_bypass,
            trem_on=trem_on,
            trem_hz=trem_hz,
            trem_depth=trem_depth,
            slap_on=slap_on,
            slap_ms=slap_ms,
            slap_gain=slap_gain,
            room_on=room_on,
            room_wet=room_wet,
            room_predelay_ms=room_pre,
            room_rt60=room_rt60,
        )

    elif chain_id == "modern_layered_mod/v2.0":
        hpf = u(60.0, 45.0, 75.0)
        lift_db = u(1.25, 0.5, 2.0)
        exc_hp_hz = u(2700.0, 2200.0, 3200.0)
        exc_drive_db = u(5.0, 3.0, 7.0)
        exc_gain = u(0.07, 0.04, 0.10)
        chorus_base_ms = u(13.0, 10.0, 16.0)
        chorus_excursion_ms = u(0.55, 0.3, 0.8)
        chorus_rate_hz = u(0.45, 0.25, 0.65)
        chorus_phase_l = 0.0 if nominal else float(rng.uniform(0.0, 2.0 * math.pi))
        chorus_phase_sep_deg = u(95.0, 80.0, 110.0)
        chorus_gain = u(0.12, 0.08, 0.16)
        plate_wet = u(0.13, 0.09, 0.17)
        plate_pre = u(22.0, 16.0, 28.0)
        plate_rt60 = u(0.925, 0.65, 1.20)
        plate_lpf = u(5250.0, 4500.0, 6000.0)
        plate_crossfeed = u(0.425, 0.35, 0.50)

        x = apply_sos(x, _biquad_butter_hp(hpf))
        x = apply_transient_lift(x, lift_db=lift_db, fast_rel_ms=2.0, slow_rel_ms=25.0)
        x = apply_parallel_harmonic_exciter(
            x,
            hp_hz=exc_hp_hz,
            drive_db=exc_drive_db,
            return_gain=exc_gain,
            lp_hz=6500.0,
            content_slice=content_slice,
        )
        x = apply_anchored_stereo_chorus(
            x,
            base_delay_ms=chorus_base_ms,
            excursion_ms=chorus_excursion_ms,
            rate_hz=chorus_rate_hz,
            phase_l_rad=chorus_phase_l,
            phase_sep_deg=chorus_phase_sep_deg,
            tap_gain=chorus_gain,
        )
        x = apply_true_stereo_reverb(
            x,
            wet_mix=plate_wet,
            rt60=plate_rt60,
            predelay_ms=plate_pre,
            wet_lpf_hz=plate_lpf,
            crossfeed=plate_crossfeed,
            is_plate=True,
            rng=rng,
            content_slice=content_slice,
            max_wet_gain_db=6.0,
        )
        params.update(
            hpf=hpf,
            lift_db=lift_db,
            exc_hp_hz=exc_hp_hz,
            exc_drive_db=exc_drive_db,
            exc_gain=exc_gain,
            chorus_base_ms=chorus_base_ms,
            chorus_excursion_ms=chorus_excursion_ms,
            chorus_rate_hz=chorus_rate_hz,
            chorus_phase_sep_deg=chorus_phase_sep_deg,
            chorus_gain=chorus_gain,
            plate_wet=plate_wet,
            plate_predelay_ms=plate_pre,
            plate_rt60=plate_rt60,
            plate_lpf_hz=plate_lpf,
            plate_crossfeed=plate_crossfeed,
        )

    elif chain_id == "pop_squeeze_comp/v2.0":
        hpf = u(70.0, 55.0, 85.0)
        comp_blend = u(0.815, 0.75, 0.88)
        thresh_db = u(-27.0, -30.0, -24.0)
        ratio = u(6.0, 4.0, 8.0)
        attack_ms = u(4.0, 2.0, 6.0)
        release_ms = u(80.0, 50.0, 110.0)
        makeup_db = u(6.0, 4.0, 8.0)
        bell_hz = u(2700.0, 2000.0, 3400.0)
        bell_db = u(2.5, 1.5, 3.5)
        hs_db = u(1.25, 0.5, 2.0)
        sat_drive_db = u(3.5, 2.0, 5.0)
        sat_wet = u(0.225, 0.15, 0.30)
        room_wet = u(0.09, 0.06, 0.12)
        room_pre = u(15.0, 10.0, 20.0)
        room_rt60 = u(0.525, 0.35, 0.70)

        x = apply_sos(x, _biquad_butter_hp(hpf))
        x_comp = apply_linked_rms_compressor(
            x,
            ratio=ratio,
            threshold_db=thresh_db,
            attack_ms=attack_ms,
            release_ms=release_ms,
        )
        x_comp = x_comp * (10.0 ** (makeup_db / 20.0))
        x = (1.0 - comp_blend) * x + comp_blend * x_comp
        x = apply_sos(
            x,
            np.vstack(
                [
                    _biquad_peaking(bell_hz, bell_db, q=0.8),
                    _biquad_shelf(5500.0, hs_db, "high"),
                ]
            ),
        )
        x = apply_oversampled_saturation(x, drive_db=sat_drive_db, wet_mix=sat_wet)
        x = apply_true_stereo_reverb(
            x,
            wet_mix=room_wet,
            rt60=room_rt60,
            predelay_ms=room_pre,
            wet_lpf_hz=4800.0,
            crossfeed=0.30,
            is_plate=False,
            rng=rng,
            content_slice=content_slice,
            max_wet_gain_db=6.0,
        )
        params.update(
            hpf=hpf,
            comp_blend=comp_blend,
            thresh_db=thresh_db,
            ratio=ratio,
            attack_ms=attack_ms,
            release_ms=release_ms,
            makeup_db=makeup_db,
            bell_hz=bell_hz,
            bell_db=bell_db,
            hs_db=hs_db,
            sat_drive_db=sat_drive_db,
            sat_wet=sat_wet,
            room_wet=room_wet,
            room_predelay_ms=room_pre,
            room_rt60=room_rt60,
        )

    elif chain_id == "cinematic_long_plate/v2.0":
        hpf = u(57.5, 45.0, 70.0)
        hs_db = u(-2.0, -3.0, -1.0)
        rt60 = u(2.10, 1.40, 2.80)
        pre = u(30.0, 22.0, 38.0)
        wet_hpf = u(180.0, 140.0, 220.0)
        wet_lpf = u(3650.0, 2800.0, 4500.0)
        crossfeed = u(0.45, 0.35, 0.55)
        wet = u(0.19, 0.14, 0.24)

        x = apply_sos(
            x,
            np.vstack(
                [
                    _biquad_butter_hp(hpf),
                    _biquad_shelf(3000.0, hs_db, "high"),
                ]
            ),
        )
        x = apply_true_stereo_reverb(
            x,
            wet_mix=wet,
            rt60=rt60,
            predelay_ms=pre,
            wet_hpf_hz=wet_hpf,
            wet_lpf_hz=wet_lpf,
            crossfeed=crossfeed,
            is_plate=True,
            rng=rng,
            content_slice=content_slice,
            max_wet_gain_db=6.0,
        )
        params.update(
            hpf=hpf,
            hs_db=hs_db,
            rt60=rt60,
            predelay_ms=pre,
            wet_hpf_hz=wet_hpf,
            wet_lpf_hz=wet_lpf,
            crossfeed=crossfeed,
            wet=wet,
        )

    elif chain_id == "vintage_narrow_upright/v2.0":
        hpf = u(135.0, 105.0, 165.0)
        ls_db = u(-3.5, -5.0, -2.0)
        woody_hz = u(600.0, 420.0, 780.0)
        woody_db = u(2.75, 1.5, 4.0)
        woody_q = u(1.05, 0.8, 1.3)
        lpf = u(4300.0, 3400.0, 5200.0)
        sat_drive_db = u(5.0, 3.0, 7.0)
        sat_bias = u(0.08, 0.04, 0.12)
        sat_wet = u(0.425, 0.30, 0.55)
        side_scale = u(0.235, 0.12, 0.35)
        hiss_dbfs = u(-57.0, -61.0, -53.0)
        hum_on = False if nominal else (rng.random() < 0.30)
        hum_hz = (50.0 if rng.random() < 0.5 else 60.0) if hum_on else 0.0
        hum_dbfs = float(rng.uniform(-66.0, -58.0)) if hum_on else -120.0
        hum_phase = float(rng.uniform(0.0, 2.0 * math.pi)) if hum_on else 0.0

        # Verify piano activity on the ORIGINAL unnormalized input before adding noise so
        # silent or 1-LSB noise-floor sources never become eligible clips after input gain.
        orig_ref = stereo_arr[:, content_slice[0] : content_slice[1]] if content_slice else stereo_arr
        has_piano_activity = (
            float(np.max(np.abs(orig_ref))) > 1e-4 and active_rms(orig_ref, sr=SR_WORK) > 1e-5
        )
        if not has_piano_activity:
            # Keep sub-activity / 1-LSB sources unamplified so they cannot clear downstream gates
            x = stereo_arr.copy()
        else:
            x = apply_sos(
                x,
                np.vstack(
                    [
                        _biquad_butter_hp(hpf),
                        _biquad_shelf(250.0, ls_db, "low"),
                        _biquad_peaking(woody_hz, woody_db, q=woody_q),
                        _biquad_butter_lp(lpf, order=2),
                    ]
                ),
            )
            x = apply_asymmetric_tanh_saturation(
                x, drive_db=sat_drive_db, bias=sat_bias, wet_mix=sat_wet
            )
            x = apply_ms_side_scale(x, side_scale)

            # Measure post-EQ signal level so hiss/hum SNR matches dBFS relative to -23 dBFS piano
            ref_sig = x[:, content_slice[0] : content_slice[1]] if content_slice else x
            sig_rms = active_rms(ref_sig, sr=SR_WORK)
            cal_ref_rms = 10.0 ** (-23.0 / 20.0)
            rel_scale = (sig_rms / cal_ref_rms) if sig_rms > 1e-9 else 1.0

            n = x.shape[1]
            raw_hiss = rng.standard_normal((2, n))
            bp_hiss = apply_sos(
                raw_hiss,
                np.vstack(
                    [
                        _biquad_butter_hp(800.0, order=2),
                        _biquad_butter_lp(5000.0, order=2),
                    ]
                ),
            )
            hiss_cur_rms = float(np.sqrt(np.mean(bp_hiss * bp_hiss))) + 1e-12
            target_hiss_rms = (10.0 ** (hiss_dbfs / 20.0)) * rel_scale
            x = x + bp_hiss * (target_hiss_rms / hiss_cur_rms)

            if hum_on:
                t = np.arange(n, dtype=np.float64) / float(SR_WORK)
                hum_wave = np.sin(2.0 * math.pi * hum_hz * t + hum_phase)
                target_hum_rms = (10.0 ** (hum_dbfs / 20.0)) * rel_scale
                hum_scaled = hum_wave * (target_hum_rms * math.sqrt(2.0))
                x = x + hum_scaled[None, :]

        params.update(
            hpf=hpf,
            ls_db=ls_db,
            woody_hz=woody_hz,
            woody_db=woody_db,
            woody_q=woody_q,
            lpf=lpf,
            sat_drive_db=sat_drive_db,
            sat_bias=sat_bias,
            sat_wet=sat_wet,
            side_scale=side_scale,
            hiss_dbfs=hiss_dbfs,
            hum_on=hum_on,
            hum_hz=hum_hz,
            hum_dbfs=hum_dbfs,
            noise_added=has_piano_activity,
        )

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


def _channel_views(stereo: np.ndarray) -> Dict[str, np.ndarray]:
    x = np.asarray(stereo, dtype=np.float64)
    return {
        "L": x[0],
        "R": x[1],
        "mid": 0.5 * (x[0] + x[1]),
    }


def _worst_signed_shift(shifts: Dict[str, int]) -> int:
    return max(shifts.values(), key=lambda v: (abs(v), v))


def measure_impulse_shifts_for_chain(
    chain_id: str,
    *,
    seed: int = 123,
    nominal: bool = True,
    phase_offset_48k: int = 0,
    asymmetric: bool = False,
    amplitudes: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Measure global impulse peak, direct-arrival peak, and pre-onset ringing at 48 kHz & 16 kHz.

    - Global peak searches the FULL output buffer on L, R, mid `(L+R)/2`, and stereo magnitude
      `sqrt(L^2 + R^2)` relative to the identically resampled dry reference.
    - Direct-arrival peak searches `[ref - 16, ref + 47]` @ 48 kHz and `[ref - 5, ref + 15]` @ 16 kHz
      (strictly < 1.0 ms) so direct-onset alignment in a quiet hard-panned channel can be audited
      separately from physically louder stereo-crossfed wet returns.
    - `pre_onset_ratio_48k` bounds zero-phase oversampling pre-ringing strictly before `imp_idx_48k`.
    """
    lead_in = 1.0
    orig_dur = 2.0
    post_roll = 1.0
    n_48k = int(round((lead_in + orig_dur + post_roll) * SR_WORK))
    imp_idx_48k = int(round((lead_in + 0.5) * SR_WORK)) + int(phase_offset_48k)
    imp = np.zeros((2, n_48k), dtype=np.float64)
    if amplitudes is not None:
        amp_l, amp_r = float(amplitudes[0]), float(amplitudes[1])
    else:
        amp_l, amp_r = (0.5, 0.38 if asymmetric else 0.5)
    imp[0, imp_idx_48k] = amp_l
    imp[1, imp_idx_48k] = amp_r
    content_slice = (int(round(lead_in * SR_WORK)), int(round((lead_in + orig_dur) * SR_WORK)))

    dry_16k = resample_and_trim_to_16k(imp, lead_in, orig_dur)
    dry_views_16k = _channel_views(dry_16k)
    dry_views_16k["mag"] = np.hypot(dry_16k[0].astype(np.float64), dry_16k[1].astype(np.float64))
    ref_idx_16k = {ch: int(np.argmax(np.abs(sig))) for ch, sig in dry_views_16k.items()}

    out_48k, params = apply_chain(
        imp, chain_id, seed=seed, nominal=nominal, content_slice=content_slice
    )
    out_16k = resample_and_trim_to_16k(out_48k, lead_in, orig_dur)

    views_48k = _channel_views(out_48k)
    views_48k["mag"] = np.hypot(out_48k[0].astype(np.float64), out_48k[1].astype(np.float64))
    views_16k = _channel_views(out_16k)
    views_16k["mag"] = np.hypot(out_16k[0].astype(np.float64), out_16k[1].astype(np.float64))

    shifts_48k: Dict[str, int] = {}
    direct_shifts_48k: Dict[str, int] = {}
    pre_onset_ratio_48k: Dict[str, float] = {}
    for ch, sig in views_48k.items():
        glob_pk = float(np.max(np.abs(sig)))
        if glob_pk <= 1e-7:
            raise AssertionError(f"{chain_id} produced near-silent 48k impulse on channel {ch}")
        shifts_48k[ch] = int(np.argmax(np.abs(sig))) - imp_idx_48k

        d_lo = max(0, imp_idx_48k - 16)
        d_hi = min(len(sig), imp_idx_48k + 48)
        d_seg = np.abs(sig[d_lo:d_hi])
        d_pk = float(np.max(d_seg))
        if d_pk <= 1e-7:
            raise AssertionError(f"{chain_id} produced unobservable direct 48k impulse on {ch}")
        direct_shifts_48k[ch] = (d_lo + int(np.argmax(d_seg))) - imp_idx_48k

        pre_pk = float(np.max(np.abs(sig[:imp_idx_48k]))) if imp_idx_48k > 0 else 0.0
        pre_onset_ratio_48k[ch] = pre_pk / max(d_pk, 1e-12)

    shifts_16k: Dict[str, int] = {}
    direct_shifts_16k: Dict[str, int] = {}
    for ch, sig in views_16k.items():
        if float(np.max(np.abs(sig))) <= 1e-7:
            raise AssertionError(f"{chain_id} produced near-silent 16k impulse on channel {ch}")
        shifts_16k[ch] = int(np.argmax(np.abs(sig))) - ref_idx_16k[ch]

        d_lo = max(0, ref_idx_16k[ch] - 5)
        d_hi = min(len(sig), ref_idx_16k[ch] + 16)
        d_seg = np.abs(sig[d_lo:d_hi])
        if float(np.max(d_seg)) <= 1e-7:
            raise AssertionError(f"{chain_id} produced unobservable direct 16k impulse on {ch}")
        direct_shifts_16k[ch] = (d_lo + int(np.argmax(d_seg))) - ref_idx_16k[ch]

    lrm_48k = {k: shifts_48k[k] for k in ("L", "R", "mid")}
    lrm_16k = {k: shifts_16k[k] for k in ("L", "R", "mid")}
    return {
        "shifts_48k": shifts_48k,
        "shifts_16k": shifts_16k,
        "direct_shifts_48k": direct_shifts_48k,
        "direct_shifts_16k": direct_shifts_16k,
        "pre_onset_ratio_48k": pre_onset_ratio_48k,
        "worst_48k": _worst_signed_shift(lrm_48k),
        "worst_16k": _worst_signed_shift(lrm_16k),
        "params": params,
    }


def verify_impulse_alignment(
    chains: Tuple[str, ...] = VALID_CHAINS,
    *,
    seed: int = 123,
    nominal: bool = True,
) -> Dict[str, Tuple[int, int]]:
    """Verify every chain preserves global impulse peak timing (worst L/R/mid at 48 kHz and 16 kHz)."""
    shifts: Dict[str, Tuple[int, int]] = {}
    for cid in chains:
        res = measure_impulse_shifts_for_chain(cid, seed=seed, nominal=nominal)
        shifts[cid] = (int(res["worst_48k"]), int(res["worst_16k"]))
    return shifts


def _detect_attack_onset_index(
    sig_1d: np.ndarray,
    expected_idx: int,
    *,
    label: str,
    chain_id: str,
    channel: str,
) -> int:
    """Detect attack crossing robustly, failing explicitly on silent or unobservable attacks."""
    n = len(sig_1d)
    lo = max(0, expected_idx - 16)
    hi = min(n, expected_idx + 64)
    seg = np.abs(sig_1d[lo:hi])
    if seg.size == 0:
        raise AssertionError(f"{chain_id} [{label}/{channel}]: empty attack search window")
    pk = float(np.max(seg))
    if not math.isfinite(pk) or pk <= 1e-5:
        raise AssertionError(
            f"{chain_id} [{label}/{channel}]: unobservable attack (peak={pk:.3e} <= 1e-5)"
        )

    # Measure local pre-attack background immediately before the onset (if available)
    pre_lo = max(0, expected_idx - 80)
    pre_hi = max(pre_lo, expected_idx - 8)
    if pre_hi > pre_lo:
        bg_peak = float(np.max(np.abs(sig_1d[pre_lo:pre_hi])))
    else:
        bg_peak = 0.0

    # Require attack peak to stand clearly above local pre-attack background
    if pk <= max(1e-5, bg_peak * 1.35):
        raise AssertionError(
            f"{chain_id} [{label}/{channel}]: attack peak ({pk:.4e}) not distinguishable "
            f"from pre-attack background ({bg_peak:.4e})"
        )

    thresh = max(0.20 * pk, bg_peak + 0.25 * (pk - bg_peak))
    # Search starting from the beginning of the onset window (or after pre-attack guard)
    above = np.flatnonzero(seg >= thresh)
    if above.size == 0:
        raise AssertionError(
            f"{chain_id} [{label}/{channel}]: no sample crossed attack threshold {thresh:.4e}"
        )
    return lo + int(above[0])


def _synthesize_attack_fixture(
    *,
    lead_in: float = 1.0,
    orig_dur: float = 3.0,
    post_roll: float = 1.5,
    phase_offset_48k: int = 0,
) -> Tuple[np.ndarray, list[Tuple[str, float, float]], Tuple[int, int]]:
    """Build multi-harmonic percussive piano attacks at start, interior, tail-overlapped, and end."""
    n_48k = int(round((lead_in + orig_dur + post_roll) * SR_WORK))
    dry_48k = np.zeros((2, n_48k), dtype=np.float64)
    phase_shift_sec = float(phase_offset_48k) / float(SR_WORK)

    attack_specs = [
        ("start_boundary", 0.020 + phase_shift_sec, 261.63),
        ("interior", 1.200 + phase_shift_sec, 440.00),
        ("end_boundary", orig_dur - 0.030 + phase_shift_sec, 329.63),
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
    return dry_48k, attack_specs, content_slice


def measure_real_attack_shifts_for_chain(
    chain_id: str,
    *,
    seed: int = 456,
    nominal: bool = True,
    phase_offset_48k: int = 0,
) -> Dict[str, Dict[str, int]]:
    """Measure 16 kHz attack crossing shifts on L, R, and mid at start, interior, and end."""
    lead_in = 1.0
    orig_dur = 3.0
    post_roll = 1.5
    dry_48k, attack_specs, content_slice = _synthesize_attack_fixture(
        lead_in=lead_in,
        orig_dur=orig_dur,
        post_roll=post_roll,
        phase_offset_48k=phase_offset_48k,
    )
    dry_16k = resample_and_trim_to_16k(dry_48k, lead_in, orig_dur)
    dry_16k, _, _ = finalize_16k_audio(dry_16k)
    dry_views = _channel_views(dry_16k)

    dry_onsets: Dict[str, Dict[str, int]] = {}
    for label, t_rel, _ in attack_specs:
        exp_idx = int(round(t_rel * SR_OUT))
        dry_onsets[label] = {
            ch: _detect_attack_onset_index(
                sig, exp_idx, label=label, chain_id="dry_ref", channel=ch
            )
            for ch, sig in dry_views.items()
        }

    out_48k, _ = apply_chain(
        dry_48k, chain_id, seed=seed, nominal=nominal, content_slice=content_slice
    )
    out_16k = resample_and_trim_to_16k(out_48k, lead_in, orig_dur)
    out_16k, _, _ = finalize_16k_audio(out_16k)
    wet_views = _channel_views(out_16k)

    per_pos: Dict[str, Dict[str, int]] = {}
    for label, t_rel, _ in attack_specs:
        exp_idx = int(round(t_rel * SR_OUT))
        per_pos[label] = {
            ch: int(
                _detect_attack_onset_index(
                    sig, exp_idx, label=label, chain_id=chain_id, channel=ch
                )
                - dry_onsets[label][ch]
            )
            for ch, sig in wet_views.items()
        }
    return per_pos


def verify_real_attack_alignment(
    chains: Tuple[str, ...] = VALID_CHAINS,
    *,
    seed: int = 456,
    nominal: bool = True,
) -> Dict[str, Dict[str, int]]:
    """Verify multi-harmonic piano-like attacks at start, interior, and end boundaries @ 16 kHz.

    Returns worst signed sample delta across L, R, and mid for each boundary position.
    """
    results: Dict[str, Dict[str, int]] = {}
    for cid in chains:
        per_pos = measure_real_attack_shifts_for_chain(cid, seed=seed, nominal=nominal)
        results[cid] = {
            label: _worst_signed_shift(ch_shifts) for label, ch_shifts in per_pos.items()
        }
    return results


def verify_mono_attack_compatibility(
    chains: Tuple[str, ...] = VALID_CHAINS,
    *,
    seed: int = 456,
    nominal: bool = True,
    window_ms: float = 5.0,
) -> Dict[str, float]:
    """Verify mono-input folded energy over `[0, window_ms]` stays within 3 dB of mean L/R energy."""
    lead_in = 1.0
    orig_dur = 2.0
    post_roll = 1.0
    n_48k = int(round((lead_in + orig_dur + post_roll) * SR_WORK))
    mono_48k = np.zeros((2, n_48k), dtype=np.float64)
    t_rel = 0.500
    i0 = int(round((lead_in + t_rel) * SR_WORK))
    dur_samps = int(round(0.40 * SR_WORK))
    tt = np.arange(dur_samps, dtype=np.float64) / SR_WORK
    env = (1.0 - np.exp(-tt / 0.0005)) * np.exp(-tt / 0.14)
    tone = sum((1.0 / (h ** 1.15)) * np.sin(2.0 * math.pi * 440.0 * h * tt) for h in range(1, 8))
    sig = 0.25 * (env * tone + 0.35 * np.exp(-tt / 0.0025) * np.sin(2.0 * math.pi * 1100.0 * tt))
    mono_48k[0, i0 : i0 + dur_samps] = sig
    mono_48k[1, i0 : i0 + dur_samps] = sig
    content_slice = (int(round(lead_in * SR_WORK)), int(round((lead_in + orig_dur) * SR_WORK)))

    w0 = int(round(t_rel * SR_OUT))
    w1 = w0 + max(1, int(round((window_ms / 1000.0) * SR_OUT)))
    ratios_db: Dict[str, float] = {}
    for cid in chains:
        out_48k, _ = apply_chain(
            mono_48k, cid, seed=seed, nominal=nominal, content_slice=content_slice
        )
        out_16k = resample_and_trim_to_16k(out_48k, lead_in, orig_dur)
        l_seg = out_16k[0, w0:w1].astype(np.float64)
        r_seg = out_16k[1, w0:w1].astype(np.float64)
        m_seg = 0.5 * (l_seg + r_seg)
        e_mid = float(np.mean(m_seg * m_seg))
        e_lr_mean = 0.5 * (float(np.mean(l_seg * l_seg)) + float(np.mean(r_seg * r_seg)))
        if e_lr_mean <= 1e-12:
            raise AssertionError(
                f"{cid}: silent {window_ms} ms attack window in mono-compatibility test"
            )
        ratios_db[cid] = 10.0 * math.log10(max(e_mid, 1e-18) / e_lr_mean)
    return ratios_db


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


def impulse_alignment_limits(chain_id: str) -> Tuple[int, int]:
    """Return strict (max_abs_48k, max_abs_16k) impulse-peak sample limits for `chain_id`.

    All chains stay strictly below 1.0 ms (<= 47 samples @ 48 kHz, <= 15 samples @ 16 kHz):
      - Legacy v1.1 chains: <= 2 @ 48 kHz (0.042 ms), <= 1 @ 16 kHz (0.0625 ms).
      - `amp_cab_overdrive/v2.0`: <= 24 @ 48 kHz (0.500 ms), <= 8 @ 16 kHz (0.500 ms).
        Documented cabinet exception: 2-stage asymmetric hard clipping broadens a -23 dBFS
        Dirac impulse through the pickup bell + 4th-order Linkwitz-Riley cone LPF (100-seed
        worst case: 1x12_open @ cone_hz=5115 Hz, drive1=14.2 dB, drive2=4.5 dB, hard_mix=0.29,
        bypass=0.0 -> +17 samples @ 48 kHz / +6 samples @ 16 kHz = 0.354 / 0.375 ms; actual
        multi-harmonic piano attack crossing shift remains <= 2 samples @ 16 kHz = 0.125 ms).
      - All other v1.0 / v2.0 chains: <= 8 @ 48 kHz (0.167 ms), <= 2 @ 16 kHz (0.125 ms).
    """
    if chain_id in LEGACY_V11_CHAINS:
        return (2, 1)
    if chain_id == "amp_cab_overdrive/v2.0":
        return (24, 8)
    return (8, 2)


def run_self_verification() -> None:
    print(f"=== Offline FX Chains {RECIPE_VERSION} ({IMPLEMENTATION_REVISION}) DSP Verification ===")
    imp_shifts = verify_impulse_alignment()
    for k, (s48, s16) in imp_shifts.items():
        lim48, lim16 = impulse_alignment_limits(k)
        print(
            f"  [impulse] {k:28s}: 48k={s48:+d} samp ({s48/SR_WORK*1000:+.3f} ms) | "
            f"16k={s16:+d} samp ({s16/SR_OUT*1000:+.3f} ms)  [lim +/-{lim48}/{lim16}]"
        )
        if abs(s48) > lim48 or abs(s16) > lim16 or abs(s48) > 47 or abs(s16) > 15:
            raise AssertionError(
                f"Impulse shift out of bounds for {k}: 48k={s48} (limit {lim48}), 16k={s16} (limit {lim16})"
            )

    atk_shifts = verify_real_attack_alignment()
    for k, d in atk_shifts.items():
        print(
            f"  [attack ] {k:28s}: start={d['start_boundary']:+d} | "
            f"interior={d['interior']:+d} | end={d['end_boundary']:+d} samples @ 16 kHz"
        )
        lim_atk = 1 if k in LEGACY_V11_CHAINS else 2
        if not all(abs(v) <= lim_atk for v in d.values()):
            raise AssertionError(
                f"Real-attack alignment exceeded +/- {lim_atk} sample @ 16 kHz for {k}: {d}"
            )

    mono_db = verify_mono_attack_compatibility()
    for k, db in mono_db.items():
        print(f"  [mono-5m] {k:28s}: mid_vs_lr={db:+.3f} dB")
        if db < -3.0:
            raise AssertionError(f"Mono-fold cancellation on {k}: {db:+.3f} dB (< -3.0 dB)")

    lpf_stats = verify_ir_lpf_damping()
    for k, v in lpf_stats.items():
        print(f"  [ir-lpf ] {k:28s}: {v:.4f}% energy above 2.5*fc")
    if not all(v < 2.0 for v in lpf_stats.values()):
        raise AssertionError(f"Unfiltered ER HF energy detected: {lpf_stats}")

    print("ALL DSP VERIFICATION CHECKS PASSED.")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Apply or verify versioned offline FX chains (v2.0 + legacy v1.1/v1.0)."
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run impulse alignment, real-attack boundary, mono-compat, and IR wet-LPF checks.",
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
