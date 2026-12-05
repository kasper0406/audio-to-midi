#!/usr/bin/env python3
"""Held-out iPhone microphone & real-room capture transcription benchmark.

Reuses ``evaluate.py``'s exact window slicing, stitched inference, tail-frame trimming,
Python/Rust factored decoding, and ``mir_eval`` scoring via ``evaluate_audio_array``
(zero duplicated inference/decoding logic).

Evaluates 4 paired conditions on MAESTRO ``validation`` or ``test``:
  1. ``clean``: Clean MAESTRO gate (bit-exact parity with ``evaluate.py``).
  2. ``music_stand_close``: Close 0.5 m comb reflection + held-out small-room RIR (or synthetic),
     110 Hz HPF + MEMS presence/LPF, zero-lookahead music-stand RMS AGC + soft-clip, mono.
  3. ``living_room_table``: 2 m living-room held-out RIR (or synthetic), 90 Hz HPF + table mid
     resonance + MEMS presence + LPF, subtle 1/f pink noise floor, mono.
  4. ``voice_memo_aac64``: The exact ``living_room_table`` capture followed by a real FFmpeg
     ``aac -b:a 64k`` M4A round-trip, strictly sample-aligned to input length (preserving impulse
     peak timing while capturing realistic AAC-LC MDCT coding artifacts/pre-echo).
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal
import soundfile as sf

# Ensure repository root is importable when invoked as `python scripts/eval_phone_mic.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval_metrics import (
    DEFAULT_OFFSET_MIN_TOLERANCE,
    DEFAULT_OFFSET_RATIO,
    DEFAULT_ONSET_TOLERANCE,
    EvalProgress,
    TranscriptionMetrics,
    aggregate_metrics,
    init_prefetch_worker,
    score_stitched_probs,
)
from evaluate import (
    DEFAULT_CLI_EVAL_WORKERS,
    DEFAULT_EVAL_BATCH_SIZE,
    VALID_DECODERS,
    VALID_EVAL_PRECISIONS,
    PackedWindowPredictor,
    _await_future_with_peers,
    _can_use_packed_predictor,
    _load_full_audio_fallback,
    _terminate_pool_processes,
    _validate_batch_size,
    _validate_eval_workers,
    _warmup_process_pool,
    build_decode_config,
    eval_worker_pools,
    evaluate_audio_array,
    predict_stitched_audio_array,
)
from labels import DecodeConfig, VALID_VELOCITY_READOUTS, validate_decode_config

_IS_MAIN_PROCESS = multiprocessing.current_process().name == "MainProcess"

if _IS_MAIN_PROCESS:
    import jax

    from audio_to_midi_dataset import AudioToMidiDatasetLoader, MODEL_AUDIO_LENGTH
    from infer import configure_jax_eval_cache, load_newest_checkpoint, prepare_model_for_eval
    from maestro_dataset import load_maestro_metadata, parse_midi_file

    DEFAULT_SAMPLE_RATE: int = AudioToMidiDatasetLoader.SAMPLE_RATE
    DEFAULT_WINDOW_DURATION: float = MODEL_AUDIO_LENGTH
else:
    DEFAULT_SAMPLE_RATE = 16000
    DEFAULT_WINDOW_DURATION = 5.0

PHONE_MIC_PROFILES = (
    "music_stand_close",
    "living_room_table",
    "voice_memo_aac64",
)


def _stable_seed(*parts: object) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def _stereo_rms(stereo: np.ndarray) -> float:
    if stereo.size == 0:
        return 0.0
    x = np.asarray(stereo, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x)))


def _mono_rms(mono: np.ndarray) -> float:
    if mono.size == 0:
        return 0.0
    x = np.asarray(mono, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x)))


def _match_rms_and_guard_peak(
    mono: np.ndarray,
    target_rms: float,
    max_allowed_peak: float,
) -> np.ndarray:
    out = np.nan_to_num(np.asarray(mono, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    out_rms = _mono_rms(out)
    if target_rms > 1e-6 and out_rms > 1e-6:
        out = out * (target_rms / out_rms)
    peak = float(np.max(np.abs(out))) if out.size > 0 else 0.0
    if max_allowed_peak > 0.0 and peak > max_allowed_peak:
        out = out * (max_allowed_peak / peak)
    return out.astype(np.float32)


def _biquad_butter_hp(fc: float, sr: int) -> np.ndarray:
    wn = max(1e-4, min(0.95, float(fc) / (0.5 * float(sr))))
    return signal.butter(2, wn, btype="highpass", output="sos")


def _biquad_butter_lp(fc: float, sr: int) -> np.ndarray:
    wn = max(1e-4, min(0.95, float(fc) / (0.5 * float(sr))))
    return signal.butter(2, wn, btype="lowpass", output="sos")


def _biquad_peaking(fc: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    if abs(gain_db) < 1e-6:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    fc_c = max(20.0, min(0.47 * float(sr), float(fc)))
    a_lin = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * fc_c / float(sr)
    cw = math.cos(w0)
    sw = math.sin(w0)
    alpha = sw / (2.0 * float(q))
    b0 = 1.0 + alpha * a_lin
    b1 = -2.0 * cw
    b2 = 1.0 - alpha * a_lin
    a0 = 1.0 + alpha / a_lin
    a1 = -2.0 * cw
    a2 = 1.0 - alpha / a_lin
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    white = rng.standard_normal(n).astype(np.float64)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(np.maximum(freqs[1:], 1e-4))
    pink = np.fft.irfft(spec * scale, n=n)
    rms = _mono_rms(pink)
    if rms > 1e-12:
        pink = pink / rms
    return pink


def _colored_mems_noise(n: int, alpha: float, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    white = rng.standard_normal(n).astype(np.float64)
    # 1-pole low-pass: y[k] = alpha * w[k] + (1 - alpha) * y[k - 1]
    y = signal.lfilter([alpha], [1.0, -(1.0 - alpha)], white)
    rms = _mono_rms(y)
    if rms > 1e-12:
        y = y / rms
    return y


def _apply_zero_lookahead_agc(
    mono: np.ndarray,
    *,
    sample_rate: int,
    attack_ms: float = 8.0,
    release_ms: float = 110.0,
    threshold_db: float = -16.0,
    ratio: float = 3.5,
    sat_drive: float = 1.8,
    ref_rms: float = 1.0,
) -> np.ndarray:
    """Strictly causal zero-lookahead music-stand RMS AGC + subtle tanh soft-clipping.

    Scales against a fixed calibrated reference level ``ref_rms`` (default 1.0 matching
    unit-RMS loader output -> -20 dBFS nominal) and tracks a sample-by-sample strictly causal
    dual-pole RMS^2 envelope (`max(fast_attack, slow_release)` via C-speed `scipy.signal.lfilter`).
    Output sample ``t`` depends strictly on inputs ``0..=t`` (exact zero lookahead, independent
    of any future sample or whole-clip statistics).
    """
    x = np.asarray(mono, dtype=np.float64)
    n = x.size
    if n == 0:
        return x.copy()
    ref = float(ref_rms)
    if not math.isfinite(ref) or ref <= 1e-6:
        return x.copy()

    # Fixed calibrated reference scaling (ref_rms=1.0 -> -20 dBFS = 0.1 linear RMS; zero lookahead)
    x_norm = x * (0.1 / ref)
    alpha_att = math.exp(-1.0 / max(1.0, attack_ms * 1e-3 * sample_rate))
    alpha_rel = math.exp(-1.0 / max(1.0, release_ms * 1e-3 * sample_rate))

    x_sq = x_norm * x_norm
    fast_sq = signal.lfilter([1.0 - alpha_att], [1.0, -alpha_att], x_sq)
    slow_sq = signal.lfilter([1.0 - alpha_rel], [1.0, -alpha_rel], x_sq)
    env_sq = np.maximum(fast_sq, slow_sq)

    env_rms = np.sqrt(np.maximum(env_sq, 1e-12))
    env_db = 20.0 * np.log10(env_rms)
    over_db = np.maximum(0.0, env_db - float(threshold_db))
    gain_db = -over_db * (1.0 - 1.0 / float(ratio))
    gain = np.power(10.0, gain_db / 20.0)

    y = x_norm * gain
    if sat_drive > 1.0:
        y = np.tanh(float(sat_drive) * y) / float(sat_drive)
    return y


def _synthesize_room_rir(
    sample_rate: int,
    *,
    rt60_s: float,
    early_delays_ms: Sequence[float],
    early_gains: Sequence[float],
    tail_level: float,
    damping_alpha: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize a peak-aligned mono room RIR with direct impulse at sample 0."""
    sr = float(sample_rate)
    rir_len = max(32, min(sample_rate * 2, int(math.ceil(rt60_s * sr))))
    tau = max(1e-3, rt60_s / (3.0 * math.log(10.0)))

    rir = np.zeros(rir_len, dtype=np.float64)
    rir[0] = 1.0

    for d_ms, g in zip(early_delays_ms, early_gains):
        idx = int(round(d_ms * 1e-3 * sr))
        if 1 <= idx < rir_len:
            rir[idx] += float(g)

    tail_start = max(1, min(rir_len, int(round(0.014 * sr))))
    if tail_start < rir_len:
        t = np.arange(tail_start, rir_len, dtype=np.float64) / sr
        raw = rng.standard_normal(rir_len - tail_start)
        damped = signal.lfilter([damping_alpha], [1.0, -(1.0 - damping_alpha)], raw)
        damped_rms = _mono_rms(damped)
        if damped_rms > 1e-12:
            damped = damped / damped_rms
        rir[tail_start:] += float(tail_level) * np.exp(-t / tau) * damped

    norm = float(np.linalg.norm(rir))
    if norm > 1e-12:
        rir = rir / norm
    return rir.astype(np.float32)


def _load_peak_aligned_rir(path: Path, sample_rate: int) -> np.ndarray:
    """Load a held-out RIR WAV as positive-polarity, sample-0 peak-aligned L2-normalized mono."""
    data, file_sr = sf.read(str(path), dtype="float64", always_2d=True)
    if data.shape[0] == 0:
        raise ValueError(f"Empty RIR file: {path}")
    if data.shape[1] == 1:
        mono = data[:, 0]
    else:
        best_ch = int(np.argmax(np.sqrt(np.mean(data * data, axis=0))))
        mono = data[:, best_ch]

    if int(file_sr) != int(sample_rate):
        gcd = math.gcd(int(file_sr), int(sample_rate))
        mono = signal.resample_poly(mono, int(sample_rate) // gcd, int(file_sr) // gcd)

    peak_idx = int(np.argmax(np.abs(mono)))
    trimmed = mono[peak_idx : peak_idx + sample_rate * 2].copy()
    if trimmed.size == 0:
        raise ValueError(f"Degenerate RIR file: {path}")
    if trimmed[0] < 0.0:
        trimmed = -trimmed
    norm = float(np.linalg.norm(trimmed))
    if norm <= 1e-12 or not math.isfinite(norm):
        raise ValueError(f"Silent or non-finite RIR file: {path}")
    return (trimmed / norm).astype(np.float32)


def load_heldout_rirs(
    rir_dir: Optional[Path],
    *,
    split: str,
    sample_rate: int = 16000,
) -> List[Tuple[str, np.ndarray, Optional[float]]]:
    """Load held-out ``val`` or ``test`` RIRs from ``rir_dir`` (never loads ``train``!).

    Enforces strict split-directory confinement: the ``<rir-dir>/<split>`` directory must be a
    real directory inside ``rir_dir`` (not a symlink), and every resolved WAV file (whether from
    ``manifest.json`` or directory scan) must stay strictly inside ``<rir-dir>/<split>`` with
    cross-split aliases and symlinks rejected.

    Returns list of ``(label, rir_f32, rt60_est_s_or_none)``.
    """
    if rir_dir is None:
        return []
    if split not in ("val", "test"):
        raise ValueError(f"Held-out RIR split must be 'val' or 'test', got {split!r}")

    resolved_root = Path(rir_dir).resolve()
    if not resolved_root.is_dir():
        raise FileNotFoundError(f"RIR directory not found: {resolved_root}")

    split_dir_raw = resolved_root / split
    if split_dir_raw.is_symlink():
        raise ValueError(
            f"Held-out RIR split directory must not be a symlink (prevents cross-split aliasing): {split_dir_raw}"
        )
    if not split_dir_raw.is_dir():
        raise FileNotFoundError(
            f"Held-out RIR split directory not found: {split_dir_raw} "
            "(expected <rir-dir>/val and <rir-dir>/test)"
        )
    resolved_split_dir = split_dir_raw.resolve()
    if not resolved_split_dir.is_relative_to(resolved_root):
        raise ValueError(
            f"Held-out RIR split directory escapes rir_dir {resolved_root}: {resolved_split_dir}"
        )

    manifest_path = resolved_root / "manifest.json"
    items: List[Tuple[str, np.ndarray, Optional[float]]] = []
    if manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = payload.get("entries", [])
        if not isinstance(entries, list):
            raise ValueError(f"Invalid RIR manifest {manifest_path}: 'entries' must be a list")
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("split") != split:
                continue
            rel = str(entry.get("path", ""))
            rel_path = Path(rel)
            if not rel or rel_path.is_absolute() or ".." in rel_path.parts:
                raise ValueError(f"Unsafe RIR manifest path: {rel!r}")
            raw_candidate = resolved_root / rel_path
            if raw_candidate.is_symlink():
                raise ValueError(f"RIR manifest entry must not be a symlink: {rel!r}")
            full_path = raw_candidate.resolve()
            if not full_path.is_relative_to(resolved_split_dir):
                raise ValueError(
                    f"RIR manifest entry {rel!r} resolves outside designated split '{split}' "
                    f"({resolved_split_dir})"
                )
            if not full_path.is_file():
                raise FileNotFoundError(f"Missing RIR file referenced in manifest: {full_path}")
            rt60 = entry.get("rt60_est_s")
            rt60_val = float(rt60) if rt60 is not None else None
            items.append((rel, _load_peak_aligned_rir(full_path, sample_rate), rt60_val))
    else:
        for wav_path in sorted(resolved_split_dir.rglob("*")):
            if wav_path.suffix.lower() != ".wav":
                continue
            if wav_path.is_symlink():
                raise ValueError(
                    f"Held-out RIR symlink rejected (prevents cross-split aliasing): {wav_path}"
                )
            resolved_wav = wav_path.resolve()
            if not resolved_wav.is_relative_to(resolved_split_dir):
                raise ValueError(
                    f"Held-out RIR path resolves outside split '{split}': {wav_path} -> {resolved_wav}"
                )
            if not resolved_wav.is_file():
                continue
            rel = resolved_wav.relative_to(resolved_root).as_posix()
            items.append((rel, _load_peak_aligned_rir(resolved_wav, sample_rate), None))

    if not items:
        raise ValueError(f"No held-out RIRs found in {resolved_root} for split={split!r}")
    items.sort(key=lambda t: t[0])
    return items


def _convolve_dry_wet(mono: np.ndarray, rir: np.ndarray, wet: float) -> np.ndarray:
    n = mono.size
    if n == 0 or rir.size == 0 or wet <= 0.0:
        return mono.astype(np.float64, copy=True)
    conv = signal.fftconvolve(mono.astype(np.float64), rir.astype(np.float64), mode="full")[:n]
    return (1.0 - float(wet)) * mono.astype(np.float64) + float(wet) * conv


def apply_ffmpeg_aac_roundtrip(
    mono: np.ndarray,
    *,
    sample_rate: int = 16000,
    bitrate: str = "64k",
    max_lag_samples: int = 4096,
    max_trailing_shortfall: int = 16,
) -> np.ndarray:
    """Run a real FFmpeg ``aac -b:a <bitrate>`` M4A round-trip with strict sample alignment.

    Prepends a silent+pilot-impulse calibration prefix and trailing silence pad so any FFmpeg
    encoder priming delay is measured and removed to exact sample precision (preserving impulse
    peak alignment while retaining realistic AAC MDCT coding/pre-echo artifacts), and scales the
    waveform into peak <= 0.85 before encoding so unit-RMS inputs never hard-clip inside AAC.
    """
    x = np.asarray(mono, dtype=np.float64)
    n = x.size
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    peak = float(np.max(np.abs(x)))
    if not math.isfinite(peak) or peak <= 1e-9:
        return np.zeros(n, dtype=np.float32)

    # Scale into safe [-0.85, 0.85] headroom for AAC-LC encoding, then undo exact scale afterward.
    headroom_scale = peak / 0.85 if peak > 0.85 else 1.0
    x_scaled = (x / headroom_scale).astype(np.float32)

    # Calibration prefix: 150 ms silence + 0.8 pilot impulse + 350 ms silence (absorbs priming/MDCT edges)
    pilot_idx = max(256, int(round(0.15 * sample_rate)))
    prefix_len = pilot_idx + max(512, int(round(0.35 * sample_rate)))
    suffix_len = max(512, int(round(0.15 * sample_rate)))

    prefix = np.zeros(prefix_len, dtype=np.float32)
    prefix[pilot_idx] = 0.8
    suffix = np.zeros(suffix_len, dtype=np.float32)
    payload = np.concatenate([prefix, x_scaled, suffix])

    with tempfile.TemporaryDirectory(prefix="a2m_aac_rt_") as tmp_dir:
        m4a_path = Path(tmp_dir) / "voice_memo.m4a"
        enc_cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(int(sample_rate)),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-c:a",
            "aac",
            "-b:a",
            str(bitrate),
            str(m4a_path),
        ]
        try:
            subprocess.run(
                enc_cmd,
                input=payload.tobytes(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            err = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg AAC encode failed (exit {exc.returncode}): {err}") from exc

        dec_cmd = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(m4a_path),
            "-f",
            "f32le",
            "-ar",
            str(int(sample_rate)),
            "-ac",
            "1",
            "pipe:1",
        ]
        try:
            proc = subprocess.run(
                dec_cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            err = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg AAC decode failed (exit {exc.returncode}): {err}") from exc

    if len(proc.stdout) % 4 != 0:
        raise RuntimeError(f"ffmpeg AAC decode returned non-f32-aligned bytes: {len(proc.stdout)}")
    decoded = np.frombuffer(proc.stdout, dtype=np.float32)

    # Measure exact integer sample lag using the pilot impulse inside the prefix window.
    lo = max(0, pilot_idx - max_lag_samples)
    hi = min(decoded.size, pilot_idx + max_lag_samples + 1, prefix_len - 64)
    if hi <= lo:
        raise RuntimeError(
            f"ffmpeg AAC decode too short ({decoded.size} samples) for pilot alignment window [{lo}, {hi})"
        )
    window = np.abs(decoded[lo:hi])
    rel_peak = int(np.argmax(window))
    pilot_peak = float(window[rel_peak])
    median_floor = float(np.median(window))
    if not math.isfinite(pilot_peak) or pilot_peak < 0.25 or pilot_peak <= 4.0 * max(1e-4, median_floor):
        raise RuntimeError(
            f"ffmpeg AAC calibration pilot undetectable (peak={pilot_peak:.4f}, median={median_floor:.5f})"
        )

    measured_pilot = lo + rel_peak
    lag = measured_pilot - pilot_idx
    start = prefix_len + lag
    if start < 0:
        raise RuntimeError(f"ffmpeg AAC computed negative aligned start={start} (lag={lag})")

    available = decoded.size - start
    if available < n - max_trailing_shortfall:
        raise RuntimeError(
            f"ffmpeg AAC decode truncated: aligned payload has {available} samples, "
            f"expected {n} (max allowed shortfall={max_trailing_shortfall})"
        )
    aligned = decoded[start : start + n]
    if aligned.size < n:
        aligned = np.pad(aligned, (0, n - aligned.size))

    return (aligned.astype(np.float64) * headroom_scale).astype(np.float32)


def _encode_voice_memo_aac64_from_table_capture(
    table_stereo: np.ndarray,
    *,
    target_rms: float,
    max_allowed_peak: float,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Apply real FFmpeg AAC 64 kbps M4A round-trip directly to an already-rendered table capture."""
    mono_aac = apply_ffmpeg_aac_roundtrip(table_stereo[0], sample_rate=sample_rate, bitrate="64k")
    out_mono = _match_rms_and_guard_peak(
        mono_aac, target_rms=target_rms, max_allowed_peak=max_allowed_peak
    )
    return np.stack([out_mono, out_mono], axis=0).astype(np.float32)


def degrade_phone_mic_profile(
    stereo_audio: np.ndarray,
    profile: str,
    *,
    sample_rate: int = 16000,
    rir: Optional[np.ndarray] = None,
    seed: int = 42,
) -> np.ndarray:
    """Apply a deterministic held-out iPhone microphone degradation profile to ``(2, N)`` audio.

    Preserves exact ``(2, N)`` shape, outputs exact mono (``L == R``), preserves input RMS with
    peak guarding, and preserves sample-aligned impulse peak timing (<= 2 samples at 16 kHz).
    """
    if profile not in PHONE_MIC_PROFILES:
        raise ValueError(f"Unknown phone-mic profile {profile!r}; expected one of {PHONE_MIC_PROFILES}")

    arr = np.asarray(stereo_audio, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != 2:
        raise ValueError(f"Expected stereo audio of shape (2, N), got {arr.shape}")
    n = arr.shape[1]
    if n == 0:
        return np.zeros((2, 0), dtype=np.float32)

    orig_rms = _stereo_rms(arr)
    orig_peak = float(np.max(np.abs(arr)))

    if profile == "voice_memo_aac64":
        table_stereo = degrade_phone_mic_profile(
            arr,
            "living_room_table",
            sample_rate=sample_rate,
            rir=rir,
            seed=seed,
        )
        return _encode_voice_memo_aac64_from_table_capture(
            table_stereo,
            target_rms=orig_rms,
            max_allowed_peak=max(orig_peak, 1.0),
            sample_rate=sample_rate,
        )

    rng = np.random.default_rng(seed)

    # 1. Mono fold-down
    mono = 0.5 * (arr[0].astype(np.float64) + arr[1].astype(np.float64))

    if profile == "music_stand_close":
        # Close 0.5 m comb reflection (~2.9 ms bounce off music stand / piano fallboard) + small-room RIR
        if rir is not None:
            room_rir = np.asarray(rir, dtype=np.float64).copy()
            comb_idx = int(round(0.0029 * sample_rate))
            if 1 <= comb_idx < room_rir.size:
                room_rir[comb_idx] += -0.26 * room_rir[0]
                room_rir /= float(np.linalg.norm(room_rir)) + 1e-12
        else:
            room_rir = _synthesize_room_rir(
                sample_rate,
                rt60_s=0.26,
                early_delays_ms=(2.9, 5.8, 9.4, 14.2, 21.0),
                early_gains=(-0.34, 0.24, -0.18, 0.14, -0.10),
                tail_level=0.18,
                damping_alpha=0.35,
                rng=rng,
            )
        mono = _convolve_dry_wet(mono, room_rir, wet=0.28)

        # 110 Hz HPF + close-body mid + MEMS presence + gentle 6.8 kHz LPF
        sos = np.vstack(
            [
                _biquad_butter_hp(110.0, sample_rate),
                _biquad_peaking(380.0, 2.0, 1.2, sample_rate),
                _biquad_peaking(3500.0, 2.2, 1.1, sample_rate),
                _biquad_butter_lp(6800.0, sample_rate),
            ]
        )
        mono = signal.sosfilt(sos, mono)

        # Music-stand zero-lookahead RMS AGC + subtle soft-clip
        mono = _apply_zero_lookahead_agc(
            mono,
            sample_rate=sample_rate,
            attack_ms=8.0,
            release_ms=110.0,
            threshold_db=-16.0,
            ratio=3.5,
            sat_drive=1.8,
        )

        # Subtle MEMS self-noise (38 dB SNR)
        cur_rms = _mono_rms(mono)
        if cur_rms > 1e-6:
            noise = _colored_mems_noise(n, alpha=0.35, rng=rng)
            mono = mono + noise * (cur_rms * (10.0 ** (-38.0 / 20.0)))

    elif profile == "living_room_table":
        # 2 m living-room RIR (held-out or synthetic RT60 ~0.48 s)
        if rir is not None:
            room_rir = np.asarray(rir, dtype=np.float64)
        else:
            room_rir = _synthesize_room_rir(
                sample_rate,
                rt60_s=0.48,
                early_delays_ms=(6.2, 10.8, 15.5, 22.4, 29.8),
                early_gains=(0.36, -0.28, 0.23, -0.18, 0.14),
                tail_level=0.30,
                damping_alpha=0.30,
                rng=rng,
            )
        mono = _convolve_dry_wet(mono, room_rir, wet=0.42)

        # 90 Hz HPF + table mid resonance + MEMS presence + gentle 6.5 kHz LPF
        sos = np.vstack(
            [
                _biquad_butter_hp(90.0, sample_rate),
                _biquad_peaking(420.0, 3.5, 1.4, sample_rate),
                _biquad_peaking(3600.0, 3.0, 1.1, sample_rate),
                _biquad_butter_lp(6500.0, sample_rate),
            ]
        )
        mono = signal.sosfilt(sos, mono)

        # Subtle 1/f pink room/MEMS noise floor (35 dB SNR)
        cur_rms = _mono_rms(mono)
        if cur_rms > 1e-6:
            pink = _pink_noise(n, rng)
            mono = mono + pink * (cur_rms * (10.0 ** (-35.0 / 20.0)))

    out_mono = _match_rms_and_guard_peak(mono, target_rms=orig_rms, max_allowed_peak=max(orig_peak, 1.0))
    return np.stack([out_mono, out_mono], axis=0).astype(np.float32)


def _select_rir_for_profile(
    rirs: Sequence[Tuple[str, np.ndarray, Optional[float]]],
    profile: str,
    piece_idx: int,
    seed: int,
) -> Optional[Tuple[str, np.ndarray]]:
    if not rirs:
        return None
    # Prefer shorter-RT60 small-room RIRs for music_stand_close and medium-room RIRs for living_room_table
    if profile == "music_stand_close":
        pool = [r for r in rirs if r[2] is not None and r[2] <= 0.45] or list(rirs)
    else:
        pool = [r for r in rirs if r[2] is not None and r[2] >= 0.30] or list(rirs)
    rng = np.random.default_rng(_stable_seed(seed, "rir_select", profile, piece_idx))
    pick = (piece_idx + int(rng.integers(0, len(pool)))) % len(pool)
    return pool[pick][0], pool[pick][1]


def _metrics_deltas(
    degraded: TranscriptionMetrics,
    clean: TranscriptionMetrics,
) -> Dict[str, Optional[float]]:
    oov_delta: Optional[float] = None
    if (
        degraded.note_onset_offset_velocity_f1 is not None
        and clean.note_onset_offset_velocity_f1 is not None
    ):
        oov_delta = float(degraded.note_onset_offset_velocity_f1 - clean.note_onset_offset_velocity_f1)
    return {
        "onset_f1_delta": float(degraded.note_onset_f1 - clean.note_onset_f1),
        "onset_offset_f1_delta": float(degraded.note_onset_offset_f1 - clean.note_onset_offset_f1),
        "onset_offset_velocity_f1_delta": oov_delta,
        "frame_f1_delta": float(degraded.frame_f1 - clean.frame_f1),
    }


def _prepare_phone_mic_piece(
    audio_path: Path,
    entry_id: str,
    active_profiles: Tuple[str, ...],
    sample_rate: int,
    seed: int,
    table_rir_arr: Optional[np.ndarray],
    profile_rir_arrs: Dict[str, Optional[np.ndarray]],
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Load clean audio and render all requested phone-mic profiles in a JAX-free CPU worker.

    Returns ``(clean_stereo_f32, {profile_name: degraded_mono_1d_f32})`` where mono profiles are
    transferred as 1D arrays to halve IPC bandwidth (expanded to exact ``L == R`` stereo on receipt).
    """
    piece_audio = _load_full_audio_fallback(audio_path, sample_rate)

    cached_table_capture: Optional[np.ndarray] = None
    if "living_room_table" in active_profiles or "voice_memo_aac64" in active_profiles:
        table_seed = _stable_seed(seed, "phone_mic_profile", "living_room_table", entry_id)
        cached_table_capture = degrade_phone_mic_profile(
            piece_audio,
            "living_room_table",
            sample_rate=sample_rate,
            rir=table_rir_arr,
            seed=table_seed,
        )

    piece_orig_rms = _stereo_rms(piece_audio)
    piece_max_peak = max(float(np.max(np.abs(piece_audio))) if piece_audio.size > 0 else 0.0, 1.0)

    rendered_profiles: Dict[str, np.ndarray] = {}
    for prof in active_profiles:
        if prof == "living_room_table":
            assert cached_table_capture is not None
            degraded_audio = cached_table_capture
        elif prof == "voice_memo_aac64":
            assert cached_table_capture is not None
            degraded_audio = _encode_voice_memo_aac64_from_table_capture(
                cached_table_capture,
                target_rms=piece_orig_rms,
                max_allowed_peak=piece_max_peak,
                sample_rate=sample_rate,
            )
        else:
            prof_seed = _stable_seed(seed, "phone_mic_profile", prof, entry_id)
            degraded_audio = degrade_phone_mic_profile(
                piece_audio,
                prof,
                sample_rate=sample_rate,
                rir=profile_rir_arrs.get(prof),
                seed=prof_seed,
            )
        # All phone-mic profiles are exact mono (L == R); return 1D mono to halve IPC bytes.
        rendered_profiles[prof] = np.ascontiguousarray(degraded_audio[0], dtype=np.float32)

    return piece_audio, rendered_profiles


def run_phone_mic_benchmark(
    model,
    state,
    *,
    maestro_dir: Path,
    maestro_split: str = "validation",
    rir_dir: Optional[Path] = None,
    rir_split: Optional[str] = None,
    profiles: Sequence[str] = PHONE_MIC_PROFILES,
    max_pieces: Optional[int] = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    window_duration: float = DEFAULT_WINDOW_DURATION,
    overlap: float = 0.5,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    eval_workers: int = 0,
    apply_sustain: bool = True,
    include_velocity: bool = False,
    onset_tolerance: float = DEFAULT_ONSET_TOLERANCE,
    offset_ratio: float = DEFAULT_OFFSET_RATIO,
    offset_min_tolerance: float = DEFAULT_OFFSET_MIN_TOLERANCE,
    decode_config: Optional[DecodeConfig] = None,
    decoder: str = "python",
    seed: int = 42,
    predict_fn: Optional[Callable] = None,
    io_pool: Optional[ProcessPoolExecutor] = None,
    score_pool: Optional[ProcessPoolExecutor] = None,
    show_progress: bool = False,
) -> Dict[str, object]:
    """Run clean + iPhone-mic profile benchmark across MAESTRO pieces in bounded RAM."""
    active_decode_config = validate_decode_config(
        decode_config
        if decode_config is not None
        else (DecodeConfig() if apply_sustain else DecodeConfig(pedal_extend_threshold=None))
    )
    if decoder not in VALID_DECODERS:
        raise ValueError(f"decoder must be one of {VALID_DECODERS}, got {decoder!r}")
    batch_size_int = _validate_batch_size(batch_size)
    workers_int = _validate_eval_workers(eval_workers)

    active_profiles = list(profiles)
    if not active_profiles:
        raise ValueError("profiles must be non-empty")
    for p in active_profiles:
        if p not in PHONE_MIC_PROFILES:
            raise ValueError(f"Unknown profile {p!r}; expected one of {PHONE_MIC_PROFILES}")
    profiles_tuple = tuple(active_profiles)

    resolved_rir_split = (
        rir_split
        if rir_split is not None
        else ("test" if maestro_split == "test" else "val")
    )
    heldout_rirs = load_heldout_rirs(rir_dir, split=resolved_rir_split, sample_rate=sample_rate)

    maestro_entries = load_maestro_metadata(maestro_dir, split=maestro_split)
    if max_pieces is not None:
        maestro_entries = maestro_entries[:max_pieces]
    if not maestro_entries:
        raise ValueError(f"No MAESTRO pieces found in {maestro_dir} for split={maestro_split!r}")

    clean_per_piece: Dict[str, TranscriptionMetrics] = {}
    profile_per_piece: Dict[str, Dict[str, TranscriptionMetrics]] = {
        p: {} for p in active_profiles
    }

    def _build_piece_rirs(piece_idx: int) -> Tuple[Optional[np.ndarray], Dict[str, Optional[np.ndarray]]]:
        table_rir_arr: Optional[np.ndarray] = None
        if "living_room_table" in profiles_tuple or "voice_memo_aac64" in profiles_tuple:
            table_choice = _select_rir_for_profile(
                heldout_rirs, "living_room_table", piece_idx, seed
            )
            table_rir_arr = table_choice[1] if table_choice is not None else None
        prof_rirs: Dict[str, Optional[np.ndarray]] = {}
        for prof in profiles_tuple:
            if prof not in ("living_room_table", "voice_memo_aac64"):
                choice = _select_rir_for_profile(heldout_rirs, prof, piece_idx, seed)
                prof_rirs[prof] = choice[1] if choice is not None else None
        return table_rir_arr, prof_rirs

    use_packed = _can_use_packed_predictor(model, predict_fn)
    total_variants = len(maestro_entries) * (1 + len(active_profiles))
    progress = EvalProgress(total_variants, label="phone_mic", enabled=show_progress)

    def _record_result(cond: str, entry_id: str, metrics: TranscriptionMetrics) -> None:
        if cond == "clean":
            clean_per_piece[entry_id] = metrics
        else:
            profile_per_piece[cond][entry_id] = metrics
        progress.update()

    if workers_int == 0:
        packer = (
            PackedWindowPredictor(
                model,
                state,
                sample_rate=sample_rate,
                window_duration=window_duration,
                overlap=overlap,
                batch_size=batch_size_int,
            )
            if use_packed
            else None
        )

        def _score_completed_serial(completed_list) -> None:
            for (cond, eid, r_notes), stitched_np, dpf, _valid_samples in completed_list:
                metrics = score_stitched_probs(
                    stitched_np,
                    dpf,
                    r_notes,
                    decode_config=active_decode_config,
                    decoder=decoder,
                    include_velocity=include_velocity,
                    onset_tolerance=onset_tolerance,
                    offset_ratio=offset_ratio,
                    offset_min_tolerance=offset_min_tolerance,
                )
                _record_result(cond, eid, metrics)

        for piece_idx, entry in enumerate(maestro_entries):
            parsed = parse_midi_file(entry.midi_path)
            ref_notes = parsed.to_note_list(apply_sustain=apply_sustain, include_velocity=True)
            table_rir_arr, prof_rirs = _build_piece_rirs(piece_idx)
            piece_audio, rendered_profiles = _prepare_phone_mic_piece(
                entry.audio_path,
                entry.entry_id,
                profiles_tuple,
                sample_rate,
                seed,
                table_rir_arr,
                prof_rirs,
            )

            variants: List[Tuple[str, np.ndarray]] = [("clean", piece_audio)] + [
                (prof, rendered_profiles[prof]) for prof in active_profiles
            ]
            for cond, audio_arr in variants:
                if packer is not None:
                    completed = packer.push((cond, entry.entry_id, ref_notes), audio_arr, normalize_audio=False)
                    _score_completed_serial(completed)
                else:
                    metrics = evaluate_audio_array(
                        model,
                        state,
                        audio_arr,
                        ref_notes,
                        sample_rate=sample_rate,
                        window_duration=window_duration,
                        overlap=overlap,
                        batch_size=batch_size_int,
                        include_velocity=include_velocity,
                        onset_tolerance=onset_tolerance,
                        offset_ratio=offset_ratio,
                        offset_min_tolerance=offset_min_tolerance,
                        decode_config=active_decode_config,
                        decoder=decoder,
                        predict_fn=predict_fn,
                        normalize_audio=False,
                    )
                    _record_result(cond, entry.entry_id, metrics)
            del piece_audio, rendered_profiles, variants

        if packer is not None:
            _score_completed_serial(packer.flush())
    else:
        score_workers = min(workers_int, total_variants)
        io_workers = min(workers_int, len(maestro_entries), 4)
        # Bound piece prefetch to 2 in-flight pieces so RAM stays O(2 pieces) while overlapping
        # CPU RIR FFT convolution + FFmpeg AAC round-trip with GPU inference.
        prefetch_limit = min(len(maestro_entries), max(1, min(io_workers, 2)))
        max_in_flight_scores = max(2, score_workers * 2)

        owns_io_pool = io_pool is None
        owns_score_pool = score_pool is None
        if owns_io_pool or owns_score_pool:
            mp_ctx = multiprocessing.get_context("spawn")
            try:
                if owns_io_pool:
                    io_pool = ProcessPoolExecutor(
                        max_workers=io_workers,
                        mp_context=mp_ctx,
                        initializer=init_prefetch_worker,
                    )
                    _warmup_process_pool(io_pool, io_workers, require_isolated_pgrp=True)
                if owns_score_pool:
                    score_pool = ProcessPoolExecutor(max_workers=score_workers, mp_context=mp_ctx)
                    _warmup_process_pool(score_pool, score_workers, require_isolated_pgrp=False)
            except BaseException:
                if owns_io_pool and io_pool is not None:
                    _terminate_pool_processes(io_pool, kill_process_groups=True)
                if owns_score_pool and score_pool is not None:
                    _terminate_pool_processes(score_pool)
                raise

        assert io_pool is not None and score_pool is not None
        packer = (
            PackedWindowPredictor(
                model,
                state,
                sample_rate=sample_rate,
                window_duration=window_duration,
                overlap=overlap,
                batch_size=batch_size_int,
            )
            if use_packed
            else None
        )

        prep_queue: deque = deque()
        pending_scores: deque = deque()
        next_piece = 0
        failed = False

        def _submit_piece_prep(p_idx: int) -> None:
            ent = maestro_entries[p_idx]
            table_rir_arr, prof_rirs = _build_piece_rirs(p_idx)
            fut = io_pool.submit(
                _prepare_phone_mic_piece,
                ent.audio_path,
                ent.entry_id,
                profiles_tuple,
                sample_rate,
                seed,
                table_rir_arr,
                prof_rirs,
            )
            prep_queue.append((ent, fut))

        def _submit_variant_score(cond: str, eid: str, stitched_np: np.ndarray, dpf: float, r_notes) -> None:
            probs_snapshot = np.array(stitched_np, dtype=np.float32, copy=True)
            fut = score_pool.submit(
                score_stitched_probs,
                probs_snapshot,
                dpf,
                r_notes,
                decode_config=active_decode_config,
                decoder=decoder,
                include_velocity=include_velocity,
                onset_tolerance=onset_tolerance,
                offset_ratio=offset_ratio,
                offset_min_tolerance=offset_min_tolerance,
            )
            pending_scores.append((cond, eid, fut))
            del probs_snapshot
            while len(pending_scores) >= max_in_flight_scores:
                d_cond, d_eid, d_fut = pending_scores.popleft()
                _record_result(
                    d_cond,
                    d_eid,
                    _await_future_with_peers(
                        d_fut,
                        [f for _, f in prep_queue] + [f for _, _, f in pending_scores],
                        pools=(io_pool, score_pool),
                    ),
                )

        try:
            while next_piece < len(maestro_entries) and len(prep_queue) < prefetch_limit:
                _submit_piece_prep(next_piece)
                next_piece += 1

            while prep_queue:
                entry, prep_fut = prep_queue.popleft()
                if next_piece < len(maestro_entries):
                    _submit_piece_prep(next_piece)
                    next_piece += 1

                piece_audio, rendered_profiles = _await_future_with_peers(
                    prep_fut,
                    [f for _, f in prep_queue] + [f for _, _, f in pending_scores],
                    pools=(io_pool, score_pool),
                )
                parsed = parse_midi_file(entry.midi_path)
                ref_notes = parsed.to_note_list(apply_sustain=apply_sustain, include_velocity=True)

                variants = [("clean", piece_audio)] + [
                    (prof, rendered_profiles[prof]) for prof in active_profiles
                ]
                for cond, audio_arr in variants:
                    if packer is not None:
                        completed = packer.push(
                            (cond, entry.entry_id, ref_notes), audio_arr, normalize_audio=False
                        )
                        for (d_cond, d_eid, d_ref), stitched_np, dpf, _valid_samples in completed:
                            _submit_variant_score(d_cond, d_eid, stitched_np, dpf, d_ref)
                    else:
                        stitched_np, dpf, _valid_samples = predict_stitched_audio_array(
                            model,
                            state,
                            audio_arr,
                            sample_rate=sample_rate,
                            window_duration=window_duration,
                            overlap=overlap,
                            batch_size=batch_size_int,
                            predict_fn=predict_fn,
                            normalize_audio=False,
                        )
                        _submit_variant_score(cond, entry.entry_id, stitched_np, dpf, ref_notes)
                        del stitched_np
                del piece_audio, rendered_profiles, variants

            if packer is not None:
                for (d_cond, d_eid, d_ref), stitched_np, dpf, _valid_samples in packer.flush():
                    _submit_variant_score(d_cond, d_eid, stitched_np, dpf, d_ref)

            while pending_scores:
                d_cond, d_eid, d_fut = pending_scores.popleft()
                _record_result(
                    d_cond,
                    d_eid,
                    _await_future_with_peers(
                        d_fut,
                        [f for _, f in prep_queue] + [f for _, _, f in pending_scores],
                        pools=(io_pool, score_pool),
                    ),
                )
        except BaseException:
            failed = True
            for _, fut in prep_queue:
                fut.cancel()
            for _, _, fut in pending_scores:
                fut.cancel()
            raise
        finally:
            if failed:
                if owns_io_pool:
                    _terminate_pool_processes(io_pool, kill_process_groups=True)
                if owns_score_pool:
                    _terminate_pool_processes(score_pool)
            else:
                if owns_io_pool:
                    io_pool.shutdown(wait=True)
                if owns_score_pool:
                    score_pool.shutdown(wait=True)

    clean_summary = aggregate_metrics(list(clean_per_piece.values()))
    profiles_report: Dict[str, Dict[str, object]] = {}
    for prof in active_profiles:
        metrics_list = list(profile_per_piece[prof].values())
        prof_summary = aggregate_metrics(metrics_list)
        profiles_report[prof] = {
            "num_pieces": len(metrics_list),
            "summary": prof_summary.to_dict(),
            "deltas_vs_clean": _metrics_deltas(prof_summary, clean_summary),
            "per_piece": {k: v.to_dict() for k, v in profile_per_piece[prof].items()},
        }

    return {
        "config": {
            "maestro_dir": str(maestro_dir),
            "maestro_split": maestro_split,
            "rir_dir": None if rir_dir is None else str(rir_dir),
            "rir_split": resolved_rir_split if rir_dir is not None else None,
            "num_heldout_rirs": len(heldout_rirs),
            "profiles": active_profiles,
            "num_pieces": len(clean_per_piece),
            "apply_sustain": bool(apply_sustain),
            "include_velocity": bool(include_velocity),
            "overlap": float(overlap),
            "batch_size": int(batch_size_int),
            "sample_rate": int(sample_rate),
            "decoder": decoder,
            "seed": int(seed),
            "decode_config": {
                "onset_threshold": active_decode_config.onset_threshold,
                "offset_threshold": active_decode_config.offset_threshold,
                "frame_threshold": active_decode_config.frame_threshold,
                "min_gap_frames": active_decode_config.min_gap_frames,
                "velocity_readout": active_decode_config.velocity_readout,
                "pedal_extend_threshold": active_decode_config.pedal_extend_threshold,
                "offset_confirm_frame_threshold": active_decode_config.offset_confirm_frame_threshold,
                "offset_confirm_frames": active_decode_config.offset_confirm_frames,
            },
        },
        "clean_maestro": {
            "num_pieces": len(clean_per_piece),
            "summary": clean_summary.to_dict(),
            "per_piece": {k: v.to_dict() for k, v in clean_per_piece.items()},
        },
        "profiles": profiles_report,
    }


def format_markdown_summary(report: Dict[str, object]) -> str:
    """Format a concise Markdown summary table comparing clean vs iPhone-mic profiles."""
    cfg = report["config"]
    clean = report["clean_maestro"]["summary"]

    def _pct(val: Optional[float]) -> str:
        return "n/a" if val is None else f"{100.0 * float(val):.2f}%"

    def _delta(val: Optional[float]) -> str:
        return "n/a" if val is None else f"{100.0 * float(val):+.2f} pp"

    rir_desc = (
        f"`{cfg['rir_split']}` ({cfg['num_heldout_rirs']} held-out RIRs)"
        if cfg["rir_dir"]
        else "synthetic"
    )
    lines = [
        "## iPhone-Mic & Real-Room Benchmark Summary",
        (
            f"- MAESTRO split: `{cfg['maestro_split']}` ({cfg['num_pieces']} piece(s), "
            f"sustain={'on' if cfg['apply_sustain'] else 'off'}), "
            f"RIRs: {rir_desc}, decoder: `{cfg['decoder']}`"
        ),
        "",
        "| Condition | Onset F1 | Δ Onset | OO F1 | Δ OO | OOV F1 | Frame F1 | Δ Frame |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| **Clean MAESTRO** | {_pct(clean['note_onset_f1'])} | — | "
            f"{_pct(clean['note_onset_offset_f1'])} | — | "
            f"{_pct(clean.get('note_onset_offset_velocity_f1'))} | "
            f"{_pct(clean['frame_f1'])} | — |"
        ),
    ]
    for prof, block in report["profiles"].items():
        s = block["summary"]
        d = block["deltas_vs_clean"]
        lines.append(
            f"| `{prof}` | {_pct(s['note_onset_f1'])} | {_delta(d['onset_f1_delta'])} | "
            f"{_pct(s['note_onset_offset_f1'])} | {_delta(d['onset_offset_f1_delta'])} | "
            f"{_pct(s.get('note_onset_offset_velocity_f1'))} | "
            f"{_pct(s['frame_f1'])} | {_delta(d['frame_f1_delta'])} |"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    default_checkpoint = _REPO_ROOT / "audio_to_midi_checkpoints"
    parser = argparse.ArgumentParser(
        description="Run the held-out iPhone microphone & real-room transcription benchmark."
    )
    parser.add_argument(
        "--maestro-dir",
        type=Path,
        required=True,
        help="Path to MAESTRO v3.0.0 dataset directory.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=default_checkpoint,
        help="Path to model checkpoint directory.",
    )
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="validation",
        help="MAESTRO split to evaluate (default: validation).",
    )
    parser.add_argument(
        "--rir-dir",
        type=Path,
        default=None,
        help="Optional prepared RIR corpus directory (strictly uses held-out val/ or test/ split).",
    )
    parser.add_argument(
        "--rir-split",
        choices=("val", "test"),
        default=None,
        help="Held-out RIR split override (default: val for validation, test for test).",
    )
    parser.add_argument(
        "--profiles",
        type=str,
        default=",".join(PHONE_MIC_PROFILES),
        help=f"Comma-separated profiles to run (default: {','.join(PHONE_MIC_PROFILES)}).",
    )
    parser.add_argument(
        "--max-pieces",
        type=int,
        default=None,
        help="Optional cap on MAESTRO pieces evaluated.",
    )
    parser.add_argument(
        "--apply-sustain",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Extend MAESTRO reference offsets while sustain pedal CC64 >= 64 is held (default: enabled).",
    )
    parser.add_argument(
        "--include-velocity",
        action="store_true",
        default=False,
        help="Include Onset+Offset+Velocity F1 metrics.",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.5,
        help="Inference window overlap in seconds (default: 0.5).",
    )
    parser.add_argument(
        "--onset-tolerance",
        type=float,
        default=DEFAULT_ONSET_TOLERANCE,
        help=f"mir_eval onset tolerance in seconds (default: {DEFAULT_ONSET_TOLERANCE}).",
    )
    parser.add_argument(
        "--offset-ratio",
        type=float,
        default=DEFAULT_OFFSET_RATIO,
        help=f"mir_eval offset ratio (default: {DEFAULT_OFFSET_RATIO}).",
    )
    parser.add_argument(
        "--offset-min-tolerance",
        type=float,
        default=DEFAULT_OFFSET_MIN_TOLERANCE,
        help=f"mir_eval minimum offset tolerance in seconds (default: {DEFAULT_OFFSET_MIN_TOLERANCE}).",
    )
    parser.add_argument(
        "--onset-threshold",
        type=float,
        default=None,
        help=f"Onset threshold in (0, 1) (default: {DecodeConfig.onset_threshold}).",
    )
    parser.add_argument(
        "--offset-threshold",
        type=float,
        default=None,
        help=f"Offset threshold in (0, 1) (default: {DecodeConfig.offset_threshold}).",
    )
    parser.add_argument(
        "--frame-threshold",
        type=float,
        default=None,
        help=f"Frame threshold in (0, 1) (default: {DecodeConfig.frame_threshold}).",
    )
    parser.add_argument(
        "--min-gap-frames",
        type=int,
        default=None,
        help=f"Consecutive below-threshold frames before note close (default: {DecodeConfig.min_gap_frames}).",
    )
    parser.add_argument(
        "--velocity-readout",
        choices=VALID_VELOCITY_READOUTS,
        default=None,
        help=f"Velocity readout mode (default: {DecodeConfig.velocity_readout}).",
    )
    pedal_ext_group = parser.add_mutually_exclusive_group()
    pedal_ext_group.add_argument(
        "--pedal-extend-threshold",
        type=float,
        default=None,
        help=(
            "Optional sustain-pedal frame threshold in (0, 1) to extend note offsets "
            f"(default: {DecodeConfig.pedal_extend_threshold}; pass --no-pedal-extend to disable)."
        ),
    )
    pedal_ext_group.add_argument(
        "--no-pedal-extend",
        action="store_true",
        help="Disable sustain-pedal note offset extension (overrides default pedal_extend_threshold).",
    )
    parser.add_argument(
        "--offset-confirm-frame-threshold",
        type=float,
        default=None,
        help=(
            "Frame-activity threshold in (0, 1) for offset-peak confirmation hysteresis "
            f"(default: {DecodeConfig.offset_confirm_frame_threshold}; pass --offset-confirm-frames 0 to disable)."
        ),
    )
    parser.add_argument(
        "--offset-confirm-frames",
        type=int,
        default=None,
        help=(
            "Lookahead frames after an offset peak to confirm sustained frame activity "
            f"(default: {DecodeConfig.offset_confirm_frames}; 0 disables offset hysteresis)."
        ),
    )
    parser.add_argument(
        "--decoder",
        choices=VALID_DECODERS,
        default="python",
        help="Factored decoder backend (default: python).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_EVAL_BATCH_SIZE,
        help=f"Fixed window batch size per XLA inference call (default: {DEFAULT_EVAL_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--eval-workers",
        type=int,
        default=DEFAULT_CLI_EVAL_WORKERS,
        help=(
            "Number of JAX-free CPU worker processes for parallel RIR/FFmpeg prefetch and mir_eval "
            f"scoring (0 runs serially; default: {DEFAULT_CLI_EVAL_WORKERS})."
        ),
    )
    parser.add_argument(
        "--precision",
        choices=VALID_EVAL_PRECISIONS,
        default="auto",
        help=(
            "Inference precision: 'auto' uses BF16 on GPU and FP32 on CPU, 'fp32' forces FP32, "
            "'bf16' uses BF16 on GPU (STFT stem and output probabilities stay FP32; default: auto)."
        ),
    )
    parser.add_argument(
        "--jax-cache-dir",
        type=str,
        default=None,
        help=(
            "Persistent JAX/XLA compilation cache directory (defaults to JAX_COMPILATION_CACHE_DIR "
            "or ~/.cache/audio_to_midi/jax_eval_cache; pass '' to disable)."
        ),
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        default=False,
        help="Disable periodic progress logging to stderr.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for RIR selection and noise generation (default: 42).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write the structured JSON benchmark report.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    decode_config = build_decode_config(args)

    if args.batch_size <= 0:
        parser.error(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.eval_workers < 0:
        parser.error(f"--eval-workers must be >= 0, got {args.eval_workers}")
    if args.max_pieces is not None and args.max_pieces <= 0:
        parser.error(f"--max-pieces must be >= 1, got {args.max_pieces}")

    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    for p in profiles:
        if p not in PHONE_MIC_PROFILES:
            parser.error(f"Unknown profile {p!r}; expected one of {PHONE_MIC_PROFILES}")
    if not profiles:
        parser.error("--profiles must specify at least one profile")

    configure_jax_eval_cache(args.jax_cache_dir)

    preview_entries = load_maestro_metadata(args.maestro_dir, split=args.split)
    if args.max_pieces is not None:
        preview_entries = preview_entries[:args.max_pieces]
    num_pieces = len(preview_entries)
    num_variants = num_pieces * (1 + len(profiles))
    max_io = max(1, min(num_pieces, 4))

    # Pre-spawn JAX-free CPU workers BEFORE JAX initializes CUDA (also ensures FFmpeg AAC
    # subprocesses run strictly inside CUDA-free worker processes).
    with eval_worker_pools(
        args.eval_workers, num_items=num_variants, max_io_workers=max_io
    ) as (io_pool, score_pool):
        jax.threefry_partitionable(True)
        model, state = load_newest_checkpoint(args.checkpoint)
        model, effective_precision = prepare_model_for_eval(model, precision=args.precision)

        report = run_phone_mic_benchmark(
            model,
            state,
            maestro_dir=args.maestro_dir,
            maestro_split=args.split,
            rir_dir=args.rir_dir,
            rir_split=args.rir_split,
            profiles=profiles,
            max_pieces=args.max_pieces,
            overlap=args.overlap,
            batch_size=args.batch_size,
            eval_workers=args.eval_workers,
            apply_sustain=args.apply_sustain,
            include_velocity=args.include_velocity,
            onset_tolerance=args.onset_tolerance,
            offset_ratio=args.offset_ratio,
            offset_min_tolerance=args.offset_min_tolerance,
            decode_config=decode_config,
            decoder=args.decoder,
            seed=args.seed,
            io_pool=io_pool,
            score_pool=score_pool,
            show_progress=not args.no_progress,
        )
    report["config"]["precision"] = effective_precision

    print(format_markdown_summary(report))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote iPhone-mic benchmark JSON report to {args.output_json}")


if __name__ == "__main__":
    main()
