#!/usr/bin/env python3
"""Prepare a manifest-backed phone-noise distractor corpus for training & evaluation.

Generates a clean corpus directory with ``manifest.json`` and strict speaker/source-group
80/10/10 (``train`` / ``val`` / ``test``) splitting with zero leakage across splits.

Features:
  1. Deterministic built-in synthetic phone-recording distractor generators (100% offline):
     - ``key_clicks``: mechanical piano key-press & release transient clicks at playing rhythms
     - ``pedal_thumps``: damped low-frequency sustain-pedal thuds & spring/felt release noise
     - ``metronome``: acoustic woodblock & digital click trains across 40-200 BPM
     - ``room_hum``: room tone / HVAC airflow + 50/60 Hz hum + gentle phone handling rustle
  2. Local open-license external audio ingestion:
     - ``--musan-dir``: MUSAN speech/noise (CC BY 4.0)
     - ``--librispeech-dir``: LibriSpeech speaker-grouped speech (CC BY 4.0)
     - ``--extra-dir CATEGORY:PATH`` (repeatable): arbitrary local open-license audio directories
  3. Optional ``--piano-emulator-bin`` hook to bounce mechanical action-only audio if desired.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, lfilter, resample_poly
import soundfile as sf

MANIFEST_VERSION = 1
SUPPORTED_AUDIO_EXTENSIONS = (".wav", ".flac", ".ogg", ".aif", ".aiff")
SYNTHETIC_CATEGORIES = ("key_clicks", "pedal_thumps", "metronome", "room_hum")

DEFAULT_CATEGORY_SPEC: Dict[str, Dict[str, object]] = {
    "speech": {"mode": "continuous", "snr_min_db": 12.0, "snr_max_db": 28.0, "weight": 0.30},
    "whispers": {"mode": "continuous", "snr_min_db": 12.0, "snr_max_db": 28.0, "weight": 0.10},
    "ambient": {"mode": "continuous", "snr_min_db": 12.0, "snr_max_db": 28.0, "weight": 0.15},
    "room_hum": {"mode": "continuous", "snr_min_db": 20.0, "snr_max_db": 35.0, "weight": 0.25},
    "cough_clap": {"mode": "transient", "snr_min_db": 12.0, "snr_max_db": 28.0, "weight": 0.15},
    "handling": {"mode": "transient", "snr_min_db": 15.0, "snr_max_db": 30.0, "weight": 0.10},
    "key_clicks": {"mode": "multi_burst", "snr_min_db": 15.0, "snr_max_db": 30.0, "weight": 0.10},
    "pedal_thumps": {"mode": "multi_burst", "snr_min_db": 15.0, "snr_max_db": 30.0, "weight": 0.10},
    "metronome": {"mode": "continuous", "snr_min_db": 15.0, "snr_max_db": 30.0, "weight": 0.05},
    "singing": {"mode": "continuous", "snr_min_db": 18.0, "snr_max_db": 30.0, "weight": 0.05},
}


def category_defaults(category: str) -> Tuple[str, float, float, float]:
    spec = DEFAULT_CATEGORY_SPEC.get(category.lower())
    if spec is None:
        return ("continuous", 15.0, 30.0, 0.10)
    return (
        str(spec["mode"]),
        float(spec["snr_min_db"]),
        float(spec["snr_max_db"]),
        float(spec["weight"]),
    )


@dataclass
class CandidateClip:
    """In-memory or on-disk audio candidate prior to split assignment and export."""

    clip_id: str
    category: str
    mode: str
    source_group: str
    license_str: str
    snr_min_db: float
    snr_max_db: float
    forced_split: Optional[str] = None
    source_path: Optional[Path] = None
    synth_fn: Optional[Callable[[], np.ndarray]] = None


# ---------------------------------------------------------------------------
# Signal helpers & deterministic synthetic phone-recording distractor generators
# ---------------------------------------------------------------------------

def _bandpass(x: np.ndarray, sr: int, lo_hz: float, hi_hz: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * sr
    lo = max(1e-4, min(lo_hz / nyq, 0.98))
    hi = max(lo + 1e-4, min(hi_hz / nyq, 0.99))
    b, a = butter(order, [lo, hi], btype="band")
    if x.size <= 3 * max(len(a), len(b)):
        return lfilter(b, a, x).astype(np.float32)
    return filtfilt(b, a, x).astype(np.float32)


def _lowpass(x: np.ndarray, sr: int, cutoff_hz: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * sr
    wc = max(1e-4, min(cutoff_hz / nyq, 0.98))
    b, a = butter(order, wc, btype="low")
    return lfilter(b, a, x).astype(np.float32)


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate approximate 1/f pink noise via Voss-McCartney / spectral shaping."""
    white = rng.standard_normal(n).astype(np.float64)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(np.maximum(freqs[1:], 1e-4))
    pink = np.fft.irfft(spec * scale, n=n)
    rms = float(np.sqrt(np.mean(pink * pink))) + 1e-12
    return (pink / rms).astype(np.float32)


def synthesize_key_clicks(
    duration_s: float,
    sample_rate: int,
    group_idx: int,
    clip_idx: int,
    seed: int,
) -> np.ndarray:
    """Synthesize realistic mechanical piano key-press and key-release transient clicks."""
    n = max(1, int(round(duration_s * sample_rate)))
    rng = np.random.default_rng([seed, 101, group_idx, clip_idx])
    grp_rng = np.random.default_rng([seed, 1010, group_idx])

    # Per-group mechanical timbre (upright vs grand wood body & felt resonance)
    body_lo = float(grp_rng.uniform(350.0, 750.0))
    body_hi = float(grp_rng.uniform(1600.0, 2800.0))
    click_lo = float(grp_rng.uniform(2400.0, 3600.0))
    click_hi = float(grp_rng.uniform(5200.0, min(7400.0, 0.46 * sample_rate)))
    decay_base = float(grp_rng.uniform(0.008, 0.022))

    out = np.zeros(n, dtype=np.float64)

    # Place rhythmic key-action clusters (chords, runs, and release clicks)
    t_cursor = float(rng.uniform(0.05, 0.35))
    while t_cursor < duration_s - 0.05:
        burst_notes = int(rng.integers(1, 5))
        chord_spread = float(rng.uniform(0.0, 0.035))
        for k in range(burst_notes):
            onset_t = t_cursor + k * chord_spread + float(rng.uniform(0.0, 0.015))
            pos = int(round(onset_t * sample_rate))
            if pos >= n - 16:
                continue
            amp = float(rng.uniform(0.25, 0.95))
            dur_s = decay_base * float(rng.uniform(0.7, 1.5))
            klen = min(n - pos, max(32, int(round(dur_s * 5.0 * sample_rate))))
            t_loc = np.arange(klen, dtype=np.float64) / float(sample_rate)

            # Woody thock + sharp key-bottoming click
            raw = rng.standard_normal(klen).astype(np.float32)
            body = _bandpass(raw, sample_rate, body_lo, body_hi).astype(np.float64)
            click = _bandpass(raw, sample_rate, click_lo, click_hi).astype(np.float64)
            env_body = np.exp(-t_loc / max(dur_s, 1e-3))
            env_click = np.exp(-t_loc / max(dur_s * 0.28, 5e-4))
            transient = (0.65 * body * env_body + 0.55 * click * env_click)
            transient_peak = float(np.max(np.abs(transient))) + 1e-8
            out[pos : pos + klen] += amp * (transient / transient_peak)

            # Optional softer key-release felt tap 80-350 ms later
            rel_pos = pos + int(round(float(rng.uniform(0.08, 0.35)) * sample_rate))
            if rel_pos < n - 32 and rng.random() < 0.65:
                rlen = min(n - rel_pos, max(32, int(round(0.025 * sample_rate))))
                t_rel = np.arange(rlen, dtype=np.float64) / float(sample_rate)
                rraw = rng.standard_normal(rlen).astype(np.float32)
                rclick = _bandpass(rraw, sample_rate, body_lo * 1.2, click_hi * 0.85).astype(np.float64)
                renv = np.exp(-t_rel / 0.006)
                rpeak = float(np.max(np.abs(rclick * renv))) + 1e-8
                out[rel_pos : rel_pos + rlen] += 0.35 * amp * (rclick * renv / rpeak)

        t_cursor += float(rng.uniform(0.12, 0.65))

    # Gentle normalization to realistic PCM level (~0.25-0.55 peak)
    peak = float(np.max(np.abs(out))) + 1e-8
    target_peak = float(rng.uniform(0.25, 0.55))
    return (out * (target_peak / peak)).astype(np.float32)


def synthesize_pedal_thumps(
    duration_s: float,
    sample_rate: int,
    group_idx: int,
    clip_idx: int,
    seed: int,
) -> np.ndarray:
    """Synthesize low-frequency damped sustain-pedal thuds and subtle mechanical spring noise."""
    n = max(1, int(round(duration_s * sample_rate)))
    rng = np.random.default_rng([seed, 202, group_idx, clip_idx])
    grp_rng = np.random.default_rng([seed, 2020, group_idx])

    thud_f0 = float(grp_rng.uniform(45.0, 105.0))
    thud_f1 = thud_f0 * float(grp_rng.uniform(1.5, 2.3))
    decay_s = float(grp_rng.uniform(0.030, 0.085))
    spring_lo = float(grp_rng.uniform(900.0, 1800.0))
    spring_hi = float(grp_rng.uniform(2200.0, 3800.0))

    out = np.zeros(n, dtype=np.float64)
    t_cursor = float(rng.uniform(0.10, 0.55))
    while t_cursor < duration_s - 0.10:
        pos = int(round(t_cursor * sample_rate))
        amp = float(rng.uniform(0.35, 1.0))
        dlen = min(n - pos, max(64, int(round(decay_s * 6.0 * sample_rate))))
        t_loc = np.arange(dlen, dtype=np.float64) / float(sample_rate)

        # Slightly downward-sweeping damped cabinet resonance + lowpass impact thud
        freq_sweep = thud_f0 * (1.0 + 0.35 * np.exp(-t_loc / 0.015))
        phase = 2.0 * math.pi * np.cumsum(freq_sweep) / float(sample_rate)
        env = np.exp(-t_loc / decay_s) * (1.0 - np.exp(-t_loc / 0.0025))
        thud = (0.75 * np.sin(phase) + 0.30 * np.sin(2.0 * math.pi * thud_f1 * t_loc)) * env

        # Mechanical spring/felt micro-creak
        raw = rng.standard_normal(dlen).astype(np.float32)
        spring = _bandpass(raw, sample_rate, spring_lo, spring_hi).astype(np.float64)
        spring_env = np.exp(-t_loc / (decay_s * 0.45))
        spring_peak = float(np.max(np.abs(spring * spring_env))) + 1e-8
        event = thud + 0.14 * (spring * spring_env / spring_peak)
        ev_peak = float(np.max(np.abs(event))) + 1e-8
        out[pos : pos + dlen] += amp * (event / ev_peak)

        # Pedal lift thump slightly later (softer, slightly higher pitch)
        lift_pos = pos + int(round(float(rng.uniform(0.35, 1.4)) * sample_rate))
        if lift_pos < n - 64:
            llen = min(n - lift_pos, max(64, int(round(decay_s * 4.5 * sample_rate))))
            t_l = np.arange(llen, dtype=np.float64) / float(sample_rate)
            lenv = np.exp(-t_l / (decay_s * 0.7)) * (1.0 - np.exp(-t_l / 0.002))
            lift = np.sin(2.0 * math.pi * (thud_f0 * 1.25) * t_l) * lenv
            lraw = rng.standard_normal(llen).astype(np.float32)
            lclick = _bandpass(lraw, sample_rate, spring_lo, spring_hi).astype(np.float64) * np.exp(-t_l / 0.008)
            comb = lift + 0.22 * lclick / (float(np.max(np.abs(lclick))) + 1e-8)
            out[lift_pos : lift_pos + llen] += 0.55 * amp * (comb / (float(np.max(np.abs(comb))) + 1e-8))

        t_cursor += float(rng.uniform(0.75, 2.2))

    peak = float(np.max(np.abs(out))) + 1e-8
    target_peak = float(rng.uniform(0.25, 0.55))
    return (out * (target_peak / peak)).astype(np.float32)


def synthesize_metronome(
    duration_s: float,
    sample_rate: int,
    group_idx: int,
    clip_idx: int,
    seed: int,
) -> np.ndarray:
    """Synthesize acoustic woodblock or digital metronome click trains at 40-200 BPM."""
    n = max(1, int(round(duration_s * sample_rate)))
    rng = np.random.default_rng([seed, 303, group_idx, clip_idx])
    grp_rng = np.random.default_rng([seed, 3030, group_idx])

    is_digital = bool(grp_rng.integers(0, 2))
    base_freq = float(grp_rng.uniform(750.0, 1800.0)) if not is_digital else float(grp_rng.uniform(900.0, 2400.0))
    accent_mult = float(grp_rng.uniform(1.25, 1.65))
    click_decay = float(grp_rng.uniform(0.005, 0.018))

    bpm = float(rng.uniform(40.0, 200.0))
    beat_period = 60.0 / bpm
    meter = int(rng.choice([3, 4, 6]))
    phase_s = float(rng.uniform(0.0, beat_period))

    out = np.zeros(n, dtype=np.float64)
    beat_idx = 0
    t = phase_s
    while t < duration_s:
        pos = int(round(t * sample_rate))
        if pos < n:
            is_accent = (beat_idx % meter) == 0
            f_click = base_freq * (accent_mult if is_accent else 1.0)
            amp = 1.0 if is_accent else float(rng.uniform(0.55, 0.78))
            clen = min(n - pos, max(24, int(round(click_decay * 6.0 * sample_rate))))
            t_loc = np.arange(clen, dtype=np.float64) / float(sample_rate)
            if is_digital:
                # Short pitched electronic blip
                env = np.exp(-t_loc / max(click_decay * 0.7, 0.003))
                tick = np.sin(2.0 * math.pi * f_click * t_loc) * env
            else:
                # Acoustic woodblock: two inharmonic modes + sharp strike impulse
                env = np.exp(-t_loc / click_decay)
                modes = (
                    0.7 * np.sin(2.0 * math.pi * f_click * t_loc)
                    + 0.35 * np.sin(2.0 * math.pi * (f_click * 2.13) * t_loc)
                ) * env
                noise_burst = rng.standard_normal(clen) * np.exp(-t_loc / 0.0025)
                tick = modes + 0.35 * noise_burst
            tpeak = float(np.max(np.abs(tick))) + 1e-8
            out[pos : pos + clen] += amp * (tick / tpeak)
        beat_idx += 1
        t = phase_s + beat_idx * beat_period

    peak = float(np.max(np.abs(out))) + 1e-8
    target_peak = float(rng.uniform(0.25, 0.55))
    return (out * (target_peak / peak)).astype(np.float32)


def synthesize_room_hum(
    duration_s: float,
    sample_rate: int,
    group_idx: int,
    clip_idx: int,
    seed: int,
) -> np.ndarray:
    """Synthesize room tone, HVAC bed, 50/60 Hz mains hum + harmonics, and gentle handling rustle."""
    n = max(1, int(round(duration_s * sample_rate)))
    rng = np.random.default_rng([seed, 404, group_idx, clip_idx])
    grp_rng = np.random.default_rng([seed, 4040, group_idx])

    mains_hz = 50.0 if int(grp_rng.integers(0, 2)) == 0 else 60.0
    hvac_cutoff = float(grp_rng.uniform(220.0, 950.0))
    hum_level = float(grp_rng.uniform(0.08, 0.35))
    mic_floor_level = float(grp_rng.uniform(0.05, 0.25))

    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Room / HVAC bed (low-passed pink noise with slow natural modulation)
    pink = _pink_noise(n, rng)
    hvac = _lowpass(pink, sample_rate, hvac_cutoff, order=2).astype(np.float64)
    mod = 1.0 + 0.12 * np.sin(2.0 * math.pi * float(rng.uniform(0.15, 0.6)) * t + float(rng.uniform(0, 6.28)))
    bed = hvac * mod

    # Mains hum (fundamental + 2nd/3rd harmonics with random phases)
    hum = np.zeros(n, dtype=np.float64)
    for harm, weight in ((1, 1.0), (2, 0.45), (3, 0.22)):
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        hum += weight * np.sin(2.0 * math.pi * (mains_hz * harm) * t + phase)
    hum /= float(np.sqrt(np.mean(hum * hum))) + 1e-8

    # Subtle broadband mic noise floor
    mic_floor = rng.standard_normal(n)

    out = bed + hum_level * hum + mic_floor_level * mic_floor

    # Optional gentle phone-handling rustle (low-frequency filtered envelope bump)
    if rng.random() < 0.7:
        num_rustles = int(rng.integers(1, 3))
        for _ in range(num_rustles):
            rlen = min(n, max(64, int(round(float(rng.uniform(0.15, 0.75)) * sample_rate))))
            start = int(rng.integers(0, max(1, n - rlen + 1)))
            raw = rng.standard_normal(rlen).astype(np.float32)
            rustle = _bandpass(raw, sample_rate, 60.0, 480.0).astype(np.float64)
            win = np.hanning(rlen)
            r = rustle * win
            r_rms = float(np.sqrt(np.mean(r * r))) + 1e-8
            out[start : start + rlen] += float(rng.uniform(0.8, 2.2)) * (r / r_rms)

    # Scale to realistic quiet-to-moderate room-tone RMS (0.04 - 0.18)
    rms = float(np.sqrt(np.mean(out * out))) + 1e-8
    target_rms = float(rng.uniform(0.04, 0.18))
    out = out * (target_rms / rms)
    peak = float(np.max(np.abs(out)))
    if peak > 0.9:
        out *= 0.9 / peak
    return out.astype(np.float32)


SYNTH_GENERATORS = {
    "key_clicks": synthesize_key_clicks,
    "pedal_thumps": synthesize_pedal_thumps,
    "metronome": synthesize_metronome,
    "room_hum": synthesize_room_hum,
}


# ---------------------------------------------------------------------------
# External dataset discovery (MUSAN, LibriSpeech, custom directories, emulator hook)
# ---------------------------------------------------------------------------

def _iter_audio_files(root: Path) -> List[Path]:
    files: List[Path] = []
    if not root.exists():
        return files
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS:
            files.append(p)
    return files


def discover_musan_candidates(musan_dir: Path) -> List[CandidateClip]:
    """Discover MUSAN speech and noise clips with source-level grouping (CC BY 4.0)."""
    candidates: List[CandidateClip] = []
    for subdir, category in (("speech", "speech"), ("noise", "room_hum")):
        base = musan_dir / subdir
        if not base.is_dir():
            continue
        mode, snr_min, snr_max, _ = category_defaults(category)
        for path in _iter_audio_files(base):
            rel = path.relative_to(base)
            # Group by speaker/source prefix (e.g., speech/librivox/speech-librivox-0001.wav -> subdir + stem prefix)
            stem_parts = path.stem.split("-")
            group_token = "-".join(stem_parts[:3]) if len(stem_parts) >= 3 else path.stem
            parent_token = rel.parent.as_posix().replace("/", "_")
            source_group = f"musan_{subdir}_{parent_token}_{group_token}"
            clip_id = f"musan_{subdir}_{rel.with_suffix('').as_posix().replace('/', '_')}"
            candidates.append(
                CandidateClip(
                    clip_id=clip_id,
                    category=category,
                    mode=mode,
                    source_group=source_group,
                    license_str="CC-BY-4.0 (MUSAN)",
                    snr_min_db=snr_min,
                    snr_max_db=snr_max,
                    source_path=path,
                )
            )
    return candidates


def discover_librispeech_candidates(librispeech_dir: Path) -> List[CandidateClip]:
    """Discover LibriSpeech speaker-grouped clips, honoring train/dev/test speaker partitions."""
    candidates: List[CandidateClip] = []
    mode, snr_min, snr_max, _ = category_defaults("speech")
    for path in _iter_audio_files(librispeech_dir):
        rel = path.relative_to(librispeech_dir)
        parts = rel.parts
        # Standard layout: <subset>/<speaker_id>/<chapter_id>/<file>.flac
        # Also handle direct <speaker_id>/<chapter_id>/<file>.flac
        forced_split: Optional[str] = None
        if len(parts) >= 4:
            subset = parts[0].lower()
            speaker_id = parts[1]
            if subset.startswith("train"):
                forced_split = "train"
            elif subset.startswith("dev"):
                forced_split = "val"
            elif subset.startswith("test"):
                forced_split = "test"
        elif len(parts) >= 3:
            speaker_id = parts[0]
        else:
            speaker_id = path.stem.split("-")[0]

        source_group = f"librispeech_spk_{speaker_id}"
        clip_id = f"librispeech_{rel.with_suffix('').as_posix().replace('/', '_')}"
        candidates.append(
            CandidateClip(
                clip_id=clip_id,
                category="speech",
                mode=mode,
                source_group=source_group,
                license_str="CC-BY-4.0 (LibriSpeech)",
                snr_min_db=snr_min,
                snr_max_db=snr_max,
                forced_split=forced_split,
                source_path=path,
            )
        )
    return candidates


def discover_extra_dir_candidates(category: str, extra_dir: Path) -> List[CandidateClip]:
    """Discover clips in a custom `CATEGORY:PATH` directory, grouped by subdir or filename prefix."""
    candidates: List[CandidateClip] = []
    mode, snr_min, snr_max, _ = category_defaults(category)
    for path in _iter_audio_files(extra_dir):
        rel = path.relative_to(extra_dir)
        if len(rel.parts) >= 2:
            group_token = rel.parts[0]
        else:
            # Group by prefix before first '_' or '-' so multi-take clips stay together
            stem = path.stem
            group_token = stem.split("_")[0].split("-")[0] or stem
        source_group = f"extra_{category}_{group_token}"
        clip_id = f"extra_{category}_{rel.with_suffix('').as_posix().replace('/', '_')}"
        candidates.append(
            CandidateClip(
                clip_id=clip_id,
                category=category,
                mode=mode,
                source_group=source_group,
                license_str="local-open",
                snr_min_db=snr_min,
                snr_max_db=snr_max,
                source_path=path,
            )
        )
    return candidates


def maybe_bounce_piano_emulator(
    emulator_bin: Path,
    bounce_dir: Path,
    sample_rate: int,
) -> List[CandidateClip]:
    """Optional hook to invoke an external piano-emulator binary for mechanical action-only noises."""
    bounce_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(emulator_bin),
        "--output-dir",
        str(bounce_dir),
        "--sample-rate",
        str(int(sample_rate)),
    ]
    subprocess.run(cmd, check=True)
    candidates: List[CandidateClip] = []
    for path in _iter_audio_files(bounce_dir):
        stem_lower = path.stem.lower()
        category = "pedal_thumps" if "pedal" in stem_lower else "key_clicks"
        mode, snr_min, snr_max, _ = category_defaults(category)
        group_token = path.parent.name if path.parent != bounce_dir else path.stem.split("_")[0]
        candidates.append(
            CandidateClip(
                clip_id=f"emulator_{path.stem}",
                category=category,
                mode=mode,
                source_group=f"emulator_{category}_{group_token}",
                license_str="local-piano-emulator",
                snr_min_db=snr_min,
                snr_max_db=snr_max,
                source_path=path,
            )
        )
    return candidates


def build_synthetic_candidates(
    *,
    sample_rate: int,
    groups_per_category: int,
    clips_per_group: int,
    clip_duration_s: float,
    seed: int,
    categories: Sequence[str] = SYNTHETIC_CATEGORIES,
) -> List[CandidateClip]:
    """Build deterministic synthetic distractor candidates with distinct acoustic template groups."""
    candidates: List[CandidateClip] = []
    for cat in categories:
        if cat not in SYNTH_GENERATORS:
            raise ValueError(f"Unknown synthetic category {cat!r}; expected one of {SYNTHETIC_CATEGORIES}")
        gen_fn = SYNTH_GENERATORS[cat]
        mode, snr_min, snr_max, _ = category_defaults(cat)
        for g in range(groups_per_category):
            source_group = f"synth_{cat}_grp{g:03d}"
            for c in range(clips_per_group):
                clip_id = f"{cat}_g{g:03d}_c{c:03d}"
                # Capture loop vars cleanly in default args
                def _make_fn(fn=gen_fn, g_idx=g, c_idx=c):
                    return lambda: fn(clip_duration_s, sample_rate, g_idx, c_idx, seed)

                candidates.append(
                    CandidateClip(
                        clip_id=clip_id,
                        category=cat,
                        mode=mode,
                        source_group=source_group,
                        license_str="CC0-1.0 (synthetic)",
                        snr_min_db=snr_min,
                        snr_max_db=snr_max,
                        synth_fn=_make_fn(),
                    )
                )
    return candidates


# ---------------------------------------------------------------------------
# Strict speaker/source-group 80/10/10 splitting with zero leakage
# ---------------------------------------------------------------------------

def assign_group_splits(
    candidates: Sequence[CandidateClip],
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, str]:
    """Assign each ``source_group`` deterministically to ``train`` / ``val`` / ``test``.

    Guarantees:
      - Every ``source_group`` maps to AT MOST ONE split globally (zero speaker/source leakage).
      - Explicit ``forced_split`` (e.g., LibriSpeech train/dev/test speaker partitions) is honored
        unless a group conflicts across partitions, in which case the first deterministic split wins.
      - Within each category, when ``>= 3`` unforced groups exist, every split (``train``, ``val``,
        ``test``) receives at least 1 group and overall counts match ``train_ratio / val_ratio / test_ratio``.
    """
    total = train_ratio + val_ratio + test_ratio
    if total <= 0.0 or min(train_ratio, val_ratio, test_ratio) < 0.0:
        raise ValueError(f"Invalid split ratios: ({train_ratio}, {val_ratio}, {test_ratio})")
    r_train = train_ratio / total
    r_val = val_ratio / total

    group_to_split: Dict[str, str] = {}

    # 1. Honor explicit forced splits first (deterministic order)
    for cand in sorted(candidates, key=lambda c: (c.source_group, c.clip_id)):
        if cand.forced_split in ("train", "val", "test"):
            group_to_split.setdefault(cand.source_group, cand.forced_split)

    # 2. Group remaining unassigned source_groups per category
    unassigned_by_cat: Dict[str, List[str]] = defaultdict(list)
    seen_groups = set(group_to_split.keys())
    for cand in sorted(candidates, key=lambda c: (c.category, c.source_group, c.clip_id)):
        if cand.source_group not in seen_groups:
            seen_groups.add(cand.source_group)
            unassigned_by_cat[cand.category].append(cand.source_group)

    for cat in sorted(unassigned_by_cat.keys()):
        groups = sorted(unassigned_by_cat[cat])
        # Deterministic permutation keyed by (seed, category)
        cat_hash = int.from_bytes(hashlib.sha256(f"{seed}:{cat}".encode("utf-8")).digest()[:8], "little")
        rng = np.random.default_rng(cat_hash)
        perm = rng.permutation(len(groups))
        ordered = [groups[int(i)] for i in perm]

        n_g = len(ordered)
        if n_g == 1:
            n_val, n_test = 0, 0
        elif n_g == 2:
            n_val, n_test = 1, 0
        else:
            n_val = max(1, int(round(n_g * r_val)))
            n_test = max(1, int(round(n_g * (1.0 - r_train - r_val))))
            while n_val + n_test >= n_g:
                if n_test > 1:
                    n_test -= 1
                elif n_val > 1:
                    n_val -= 1
                else:
                    break
        n_train = n_g - n_val - n_test

        for g in ordered[:n_train]:
            group_to_split[g] = "train"
        for g in ordered[n_train : n_train + n_val]:
            group_to_split[g] = "val"
        for g in ordered[n_train + n_val :]:
            group_to_split[g] = "test"

    return group_to_split


# ---------------------------------------------------------------------------
# Audio loading, resampling, chunking, deduplication, and export
# ---------------------------------------------------------------------------

def _load_and_resample_audio(
    path: Path,
    target_sample_rate: int,
    target_channels: int,
) -> np.ndarray:
    data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[0] == 0:
        return np.zeros((0, target_channels), dtype=np.float32)

    if target_channels == 1:
        audio = np.mean(data, axis=1, keepdims=True).astype(np.float32)
    else:
        if data.shape[1] == 1:
            audio = np.repeat(data, 2, axis=1).astype(np.float32)
        else:
            audio = data[:, :2].astype(np.float32)

    if int(file_sr) != int(target_sample_rate):
        gcd = math.gcd(int(file_sr), int(target_sample_rate))
        up = int(target_sample_rate) // gcd
        down = int(file_sr) // gcd
        channels = [resample_poly(audio[:, ch], up, down).astype(np.float32) for ch in range(audio.shape[1])]
        audio = np.stack(channels, axis=1)

    return audio


def _quantized_audio_sha256(audio: np.ndarray) -> str:
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    return hashlib.sha256(pcm16.tobytes()).hexdigest()


def prepare_corpus(
    output_dir: Path,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    audio_format: str = "wav",
    include_synthetic: bool = True,
    synthetic_groups_per_category: int = 10,
    synthetic_clips_per_group: int = 2,
    synthetic_duration_s: float = 6.0,
    musan_dir: Optional[Path] = None,
    librispeech_dir: Optional[Path] = None,
    extra_dirs: Sequence[Tuple[str, Path]] = (),
    piano_emulator_bin: Optional[Path] = None,
    min_duration_s: float = 0.3,
    max_duration_s: float = 30.0,
    seed: int = 42,
) -> Dict[str, object]:
    """Prepare the full distractor corpus and write ``manifest.json``."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if channels not in (1, 2):
        raise ValueError(f"channels must be 1 or 2, got {channels}")
    if audio_format not in ("wav", "flac"):
        raise ValueError(f"audio_format must be 'wav' or 'flac', got {audio_format!r}")
    if min_duration_s <= 0.0 or max_duration_s < min_duration_s:
        raise ValueError(
            f"Invalid duration bounds: min_duration_s={min_duration_s}, max_duration_s={max_duration_s}"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates: List[CandidateClip] = []
    if include_synthetic:
        candidates.extend(
            build_synthetic_candidates(
                sample_rate=sample_rate,
                groups_per_category=synthetic_groups_per_category,
                clips_per_group=synthetic_clips_per_group,
                clip_duration_s=synthetic_duration_s,
                seed=seed,
            )
        )
    if musan_dir is not None:
        candidates.extend(discover_musan_candidates(Path(musan_dir)))
    if librispeech_dir is not None:
        candidates.extend(discover_librispeech_candidates(Path(librispeech_dir)))
    for cat, path in extra_dirs:
        candidates.extend(discover_extra_dir_candidates(cat, Path(path)))
    if piano_emulator_bin is not None:
        candidates.extend(
            maybe_bounce_piano_emulator(
                Path(piano_emulator_bin), output_dir / "_emulator_raw", sample_rate
            )
        )

    if not candidates:
        raise ValueError("No distractor audio candidates discovered or generated.")

    group_splits = assign_group_splits(candidates, seed=seed)

    min_samples = max(1, int(round(min_duration_s * sample_rate)))
    max_samples = max(min_samples, int(round(max_duration_s * sample_rate)))

    seen_hashes: Dict[str, str] = {}
    entries: List[Dict[str, object]] = []
    present_categories: set[str] = set()
    skipped_duplicates = 0
    skipped_short = 0

    for cand in sorted(candidates, key=lambda c: (c.category, c.source_group, c.clip_id)):
        split = group_splits[cand.source_group]
        if cand.synth_fn is not None:
            mono = cand.synth_fn().astype(np.float32)
            audio = mono[:, None] if channels == 1 else np.stack([mono, mono], axis=1)
        elif cand.source_path is not None:
            audio = _load_and_resample_audio(cand.source_path, sample_rate, channels)
        else:
            continue

        if audio.shape[0] < min_samples:
            skipped_short += 1
            continue

        # Chunk very long clips into <= max_duration_s segments while preserving source_group & split
        num_chunks = int(math.ceil(audio.shape[0] / float(max_samples)))
        for chunk_idx in range(num_chunks):
            seg = audio[chunk_idx * max_samples : (chunk_idx + 1) * max_samples]
            if seg.shape[0] < min_samples:
                continue
            digest = _quantized_audio_sha256(seg)
            if digest in seen_hashes:
                skipped_duplicates += 1
                continue
            seen_hashes[digest] = split

            safe_id = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in cand.clip_id)
            suffix = f"_p{chunk_idx:03d}" if num_chunks > 1 else ""
            rel_path = Path("audio") / split / cand.category / f"{safe_id}{suffix}.{audio_format}"
            out_path = output_dir / rel_path
            out_path.parent.mkdir(parents=True, exist_ok=True)

            data_to_write = seg[:, 0] if channels == 1 else seg
            subtype = "PCM_16"
            sf.write(str(out_path), np.clip(data_to_write, -1.0, 1.0), sample_rate, subtype=subtype)

            present_categories.add(cand.category)
            entries.append(
                {
                    "path": rel_path.as_posix(),
                    "category": cand.category,
                    "mode": cand.mode,
                    "split": split,
                    "source_group": cand.source_group,
                    "duration_s": round(float(seg.shape[0]) / float(sample_rate), 4),
                    "license": cand.license_str,
                    "snr_min_db": float(cand.snr_min_db),
                    "snr_max_db": float(cand.snr_max_db),
                    "sha256": digest,
                }
            )

    if not entries:
        raise ValueError("All distractor candidates were filtered out; 0 entries materialized.")

    # Verify zero source-group leakage across splits
    group_check: Dict[str, str] = {}
    for e in entries:
        grp = str(e["source_group"])
        sp = str(e["split"])
        prev = group_check.get(grp)
        if prev is not None and prev != sp:
            raise AssertionError(f"Source group leakage detected for {grp!r}: {prev!r} vs {sp!r}")
        group_check[grp] = sp

    cat_weights = {
        cat: category_defaults(cat)[3]
        for cat in sorted(present_categories)
    }

    manifest: Dict[str, object] = {
        "version": MANIFEST_VERSION,
        "sample_rate": int(sample_rate),
        "channels": int(channels),
        "format": audio_format,
        "split_ratios": {"train": 0.8, "val": 0.1, "test": 0.1},
        "category_weights": cat_weights,
        "stats": {
            "total_entries": len(entries),
            "skipped_short": skipped_short,
            "skipped_duplicates": skipped_duplicates,
            "by_split": {
                sp: sum(1 for e in entries if e["split"] == sp)
                for sp in ("train", "val", "test")
            },
            "by_category": {
                cat: sum(1 for e in entries if e["category"] == cat)
                for cat in sorted(present_categories)
            },
        },
        "entries": entries,
    }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _parse_extra_dir_arg(spec: str) -> Tuple[str, Path]:
    if ":" not in spec:
        raise argparse.ArgumentTypeError(
            f"--extra-dir must have format CATEGORY:PATH, got {spec!r}"
        )
    cat, path_str = spec.split(":", 1)
    cat = cat.strip()
    path_str = path_str.strip()
    if not cat or not path_str:
        raise argparse.ArgumentTypeError(
            f"--extra-dir must have non-empty CATEGORY and PATH, got {spec!r}"
        )
    return cat, Path(path_str)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare a manifest-backed phone-noise distractor corpus with grouped 80/10/10 splits."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for prepared audio and manifest.json.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Target sample rate in Hz (default: 16000).",
    )
    parser.add_argument(
        "--channels",
        type=int,
        choices=(1, 2),
        default=1,
        help="Output channels: 1 (mono, default) or 2 (stereo).",
    )
    parser.add_argument(
        "--format",
        choices=("wav", "flac"),
        default="wav",
        help="Output PCM audio container format (default: wav).",
    )
    parser.add_argument(
        "--synthetic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include built-in offline synthetic phone-recording distractors (default: enabled).",
    )
    parser.add_argument(
        "--synthetic-groups-per-category",
        type=int,
        default=10,
        help="Number of distinct acoustic source groups per synthetic category (default: 10).",
    )
    parser.add_argument(
        "--synthetic-clips-per-group",
        type=int,
        default=2,
        help="Number of clips generated per synthetic source group (default: 2).",
    )
    parser.add_argument(
        "--synthetic-duration-s",
        type=float,
        default=6.0,
        help="Duration in seconds of each synthetic distractor clip (default: 6.0).",
    )
    parser.add_argument(
        "--musan-dir",
        type=Path,
        default=None,
        help="Optional path to local MUSAN corpus root (speech/ and noise/ subdirs).",
    )
    parser.add_argument(
        "--librispeech-dir",
        type=Path,
        default=None,
        help="Optional path to local LibriSpeech root (speaker-grouped speech).",
    )
    parser.add_argument(
        "--extra-dir",
        action="append",
        default=[],
        type=_parse_extra_dir_arg,
        metavar="CATEGORY:PATH",
        help="Ingest an additional open-license local audio folder as CATEGORY:PATH (repeatable).",
    )
    parser.add_argument(
        "--piano-emulator-bin",
        type=Path,
        default=None,
        help="Optional path to an external piano-emulator CLI to bounce mechanical action-only audio.",
    )
    parser.add_argument(
        "--min-duration-s",
        type=float,
        default=0.3,
        help="Minimum clip duration in seconds (default: 0.3).",
    )
    parser.add_argument(
        "--max-duration-s",
        type=float,
        default=30.0,
        help="Maximum clip duration in seconds; longer recordings are split into chunks (default: 30.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic synthesis and grouped splitting (default: 42).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    manifest = prepare_corpus(
        args.output_dir,
        sample_rate=args.sample_rate,
        channels=args.channels,
        audio_format=args.format,
        include_synthetic=args.synthetic,
        synthetic_groups_per_category=args.synthetic_groups_per_category,
        synthetic_clips_per_group=args.synthetic_clips_per_group,
        synthetic_duration_s=args.synthetic_duration_s,
        musan_dir=args.musan_dir,
        librispeech_dir=args.librispeech_dir,
        extra_dirs=args.extra_dir,
        piano_emulator_bin=args.piano_emulator_bin,
        min_duration_s=args.min_duration_s,
        max_duration_s=args.max_duration_s,
        seed=args.seed,
    )
    stats = manifest["stats"]
    print(
        f"Prepared {stats['total_entries']} distractor clips in {args.output_dir} "
        f"(splits={stats['by_split']}, categories={stats['by_category']})"
    )


if __name__ == "__main__":
    main()
