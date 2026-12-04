#!/usr/bin/env python3
"""Automated 3-part phone-noise evaluation benchmark for audio-to-midi checkpoints.

Reuses ``evaluate.py``'s exact window slicing, stitched inference, tail-frame trimming,
Python/Rust factored decoding, and ``mir_eval`` scoring via ``evaluate_audio_array`` and
``decode_audio_array`` (zero duplicated inference/decoding logic).

Parts:
  1. Clean MAESTRO gate (``validation`` or ``test``, full or ``--max-pieces`` subset),
     using ``evaluate._load_full_audio_fallback`` for bit-exact parity with ``evaluate.py``.
  2. Paired recording-level noise grid across ``--snr-db`` (default ``20,15,10``) mixing
     held-out ``val``/``test`` distractors at exact mono-downmix SNR BEFORE windowing,
     reusing the exact same noise stimulus across SNR levels for each ``(piece, category)``
     and reporting overall & per-category Onset / OO / OOV / Frame F1 + matched deltas vs clean.
  3. Pure-distractor ghost-note rate (``decoded_onsets / total_minutes``, total false notes,
     false pedal rate, and per-category breakdown) on held-out distractors with zero piano.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import jax
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

# Ensure repository root is importable when invoked as `python scripts/eval_phone_noise.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from audio_to_midi_dataset import AudioToMidiDatasetLoader, MODEL_AUDIO_LENGTH
from eval_metrics import (
    DEFAULT_OFFSET_MIN_TOLERANCE,
    DEFAULT_OFFSET_RATIO,
    DEFAULT_ONSET_TOLERANCE,
    TranscriptionMetrics,
    aggregate_metrics,
)
from evaluate import (
    VALID_DECODERS,
    _load_full_audio_fallback,
    build_decode_config,
    decode_audio_array,
    evaluate_audio_array,
)
from infer import load_newest_checkpoint
from labels import DecodeConfig, VALID_VELOCITY_READOUTS, validate_decode_config
from maestro_dataset import load_maestro_metadata, parse_midi_file

PIANO_RMS_FLOOR = 1e-5
DISTRACTOR_SILENCE_FLOOR = 1e-7
MIN_CLI_SNR_DB = -40.0
MAX_CLI_SNR_DB = 80.0
DEFAULT_DISTRACTOR_CACHE_BYTES = 256 * 1024 * 1024  # 256 MiB LRU cap
BURST_MODES = frozenset(("transient", "burst", "multi_burst", "multiburst", "clicks"))


def _format_snr_key(snr_db: float) -> str:
    """Format an SNR value cleanly without collapsing distinct floats (e.g. 15.000001 vs 15.000002)."""
    if snr_db == float(int(snr_db)):
        return str(int(snr_db))
    return f"{snr_db:.12g}"


def _validate_snr_levels(snr_db_levels: Sequence[float]) -> Tuple[List[float], List[str]]:
    if not snr_db_levels:
        raise ValueError("snr_db_levels must be non-empty")
    validated: List[float] = []
    keys: List[str] = []
    seen_keys: set[str] = set()
    for raw in snr_db_levels:
        v = float(raw)
        if not math.isfinite(v) or not (MIN_CLI_SNR_DB <= v <= MAX_CLI_SNR_DB):
            raise ValueError(
                f"SNR value {raw!r} must be finite and in [{MIN_CLI_SNR_DB}, {MAX_CLI_SNR_DB}] dB"
            )
        key = _format_snr_key(v)
        if key in seen_keys:
            raise ValueError(
                f"Duplicate or colliding SNR level {raw!r} (key={key!r}) in snr_db_levels"
            )
        seen_keys.add(key)
        validated.append(v)
        keys.append(key)
    return validated, keys


def _resolve_confined_manifest_path(resolved_root: Path, rel: str) -> Path:
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError(f"Manifest entry path must be a non-empty string, got {rel!r}")
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise ValueError(
            f"Manifest audio path {rel!r} must be relative and must not contain '..'"
        )
    candidate = (resolved_root / rel_path).resolve()
    if not candidate.is_relative_to(resolved_root):
        raise ValueError(
            f"Manifest audio path {rel!r} resolves outside distractor_dir {resolved_root}"
        )
    if not candidate.is_file():
        raise FileNotFoundError(f"Distractor audio file missing: {candidate}")
    return candidate


def _load_distractor_manifest(
    distractor_dir: Path,
    *,
    split: str,
    categories: Optional[Sequence[str]] = None,
) -> List[Dict[str, object]]:
    resolved_root = Path(distractor_dir).resolve()
    manifest_path = resolved_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Distractor manifest not found: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Manifest {manifest_path} root must be a JSON object")
    version = payload.get("version")
    if isinstance(version, bool) or version != 1:
        raise ValueError(f"Unsupported manifest version {version!r} in {manifest_path} (expected 1)")

    raw_entries = payload.get("entries")
    if not isinstance(raw_entries, list):
        raise ValueError(f"Manifest {manifest_path} missing 'entries' list")

    cat_filter = set(categories) if categories else None
    entries: List[Dict[str, object]] = []
    for idx, item in enumerate(raw_entries):
        if not isinstance(item, dict):
            raise ValueError(f"Manifest entries[{idx}] must be an object")
        raw_split = item.get("split", "train")
        if not isinstance(raw_split, str):
            raise ValueError(f"Manifest entries[{idx}].split must be a string, got {raw_split!r}")
        if raw_split != split:
            continue
        cat = item.get("category")
        if not isinstance(cat, str) or not cat:
            raise ValueError(f"Manifest entries[{idx}].category must be a non-empty string")
        if cat_filter is not None and cat not in cat_filter:
            continue
        rel_path = item.get("path", "")
        full_path = _resolve_confined_manifest_path(resolved_root, str(rel_path))
        entry = dict(item)
        entry["full_path"] = full_path
        entries.append(entry)

    if not entries:
        raise ValueError(
            f"No distractor entries found in {manifest_path} for split={split!r}"
            + (f", categories={sorted(cat_filter)}" if cat_filter else "")
        )
    entries.sort(key=lambda e: (str(e["category"]), str(e["path"])))
    return entries


def _load_plain_stereo(audio_path: Path, target_sample_rate: int) -> np.ndarray:
    """Load an audio file as raw unnormalized ``(2, N)`` float32 stereo at ``target_sample_rate``."""
    data, file_sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    if data.shape[0] == 0:
        return np.zeros((2, 0), dtype=np.float32)
    if data.shape[1] == 1:
        stereo = np.stack([data[:, 0], data[:, 0]], axis=0)
    else:
        stereo = data[:, :2].T.copy()

    if int(file_sr) != int(target_sample_rate):
        gcd = math.gcd(int(file_sr), int(target_sample_rate))
        up = int(target_sample_rate) // gcd
        down = int(file_sr) // gcd
        left = resample_poly(stereo[0], up, down).astype(np.float32)
        right = resample_poly(stereo[1], up, down).astype(np.float32)
        stereo = np.stack([left, right], axis=0)

    return stereo.astype(np.float32)


class _BoundedAudioCache:
    """Simple byte-bounded LRU cache for decoded distractor arrays."""

    def __init__(self, max_bytes: int = DEFAULT_DISTRACTOR_CACHE_BYTES) -> None:
        self._max_bytes = max(1, int(max_bytes))
        self._total_bytes = 0
        self._store: "OrderedDict[str, np.ndarray]" = OrderedDict()

    def get_or_load(self, key: str, path: Path, sample_rate: int) -> np.ndarray:
        cached = self._store.get(key)
        if cached is not None:
            self._store.move_to_end(key)
            return cached
        arr = _load_plain_stereo(path, sample_rate)
        nbytes = int(arr.nbytes)
        if nbytes <= self._max_bytes:
            while self._total_bytes + nbytes > self._max_bytes and self._store:
                _, evicted = self._store.popitem(last=False)
                self._total_bytes -= int(evicted.nbytes)
            self._store[key] = arr
            self._total_bytes += nbytes
        return arr


def _mono_downmix_rms(stereo: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    if stereo.shape[1] == 0:
        return 0.0
    mono = 0.5 * (stereo[0].astype(np.float64) + stereo[1].astype(np.float64))
    if mask is not None:
        if not np.any(mask):
            return 0.0
        mono = mono[mask]
    return float(np.sqrt(np.mean(mono * mono)))


def _apply_raised_cosine_ramps(seg: np.ndarray, ramp_samples: int) -> np.ndarray:
    n = seg.shape[1]
    ramp = min(int(ramp_samples), n // 4)
    if ramp <= 0:
        return seg
    out = seg.copy()
    w = (0.5 * (1.0 - np.cos(np.pi * np.arange(ramp, dtype=np.float64) / float(ramp)))).astype(
        np.float32
    )
    out[:, :ramp] *= w[None, :]
    out[:, n - ramp :] *= w[::-1][None, :]
    return out


def _tile_or_crop(
    clip: np.ndarray,
    target_len: int,
    sample_rate: int,
    rng: np.random.Generator,
) -> np.ndarray:
    clip_len = clip.shape[1]
    if target_len == 0 or clip_len == 0:
        return np.zeros((2, target_len), dtype=np.float32)
    if clip_len >= target_len:
        start = 0 if clip_len == target_len else int(rng.integers(0, clip_len - target_len + 1))
        return clip[:, start : start + target_len].copy()

    fade = min(max(1, int(round(0.02 * sample_rate))), clip_len // 4)
    tapered = _apply_raised_cosine_ramps(clip, fade)
    start_phase = int(rng.integers(0, clip_len))
    out = np.zeros((2, target_len), dtype=np.float32)
    written = 0
    first_chunk = min(target_len, clip_len - start_phase)
    out[:, :first_chunk] = tapered[:, start_phase : start_phase + first_chunk]
    written += first_chunk
    while written < target_len:
        take = min(target_len - written, clip_len)
        out[:, written : written + take] = tapered[:, :take]
        written += take
    return out


def render_recording_overlay(
    target_len: int,
    distractor_raw: np.ndarray,
    *,
    mode: str,
    sample_rate: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render an unscaled recording-length distractor overlay + active-sample boolean mask.

    Rendered ONCE per ``(piece, category)`` and reused across all SNR levels so paired SNR curves
    isolate SNR strictly on the exact same distractor clip, crop offset, and burst schedule.
    """
    n = int(target_len)
    if n == 0 or distractor_raw.shape[1] == 0:
        return np.zeros((2, n), dtype=np.float32), np.zeros(n, dtype=bool)

    mode_norm = mode.lower()
    if mode_norm in BURST_MODES:
        overlay = np.zeros((2, n), dtype=np.float32)
        active_mask = np.zeros(n, dtype=bool)
        min_burst = min(n, max(1, int(round(0.3 * sample_rate))))
        max_burst = min(n, max(min_burst, int(round(3.0 * sample_rate))))
        ramp_samples = int(round(0.02 * sample_rate))

        cursor = int(rng.integers(0, max(1, min(n // 4, int(round(1.5 * sample_rate))) + 1)))
        while cursor < n:
            avail = n - cursor
            if avail < min_burst and np.any(active_mask):
                break
            hi = min(max_burst, avail)
            lo = min(min_burst, hi)
            blen = lo if lo == hi else int(rng.integers(lo, hi + 1))
            seg = _tile_or_crop(distractor_raw, blen, sample_rate, rng)
            seg = _apply_raised_cosine_ramps(seg, ramp_samples)
            overlay[:, cursor : cursor + blen] += seg
            active_mask[cursor : cursor + blen] = True
            gap = int(rng.integers(int(round(0.5 * sample_rate)), int(round(3.0 * sample_rate)) + 1))
            cursor += blen + gap
        return overlay, active_mask

    overlay = _tile_or_crop(distractor_raw, n, sample_rate, rng)
    active_mask = np.ones(n, dtype=bool)
    return overlay, active_mask


def scale_and_mix_overlay_at_snr(
    piano_raw: np.ndarray,
    overlay: np.ndarray,
    active_mask: np.ndarray,
    *,
    snr_db: float,
) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """Scale a pre-rendered ``overlay`` to exact mono-downmix SNR and add to ``piano_raw``.

    Returns ``(mixed_raw_f32, realized_snr_db)`` where ``realized_snr_db`` is measured from the
    actual float32 delta ``(mixed_raw - piano_raw)`` against the unfloored piano RMS over
    ``active_mask``. Returns ``(None, None)`` if the piano or overlay is effectively silent or the
    float32 sum loses the overlay completely (so failed mixes are skipped rather than counted).
    """
    if not math.isfinite(snr_db) or not (MIN_CLI_SNR_DB <= snr_db <= MAX_CLI_SNR_DB):
        raise ValueError(
            f"snr_db must be finite and in [{MIN_CLI_SNR_DB}, {MAX_CLI_SNR_DB}], got {snr_db!r}"
        )
    if piano_raw.shape[1] == 0 or not np.any(active_mask):
        return None, None

    d_rms = _mono_downmix_rms(overlay, active_mask)
    if not math.isfinite(d_rms) or d_rms < DISTRACTOR_SILENCE_FLOOR:
        return None, None

    # Measure true unfloored active-interval piano RMS; skip cleanly if active interval is silent
    # so a burst landing over total silence never reports a bogus target SNR.
    p_rms_active = _mono_downmix_rms(piano_raw, active_mask)
    if not math.isfinite(p_rms_active) or p_rms_active < PIANO_RMS_FLOOR:
        return None, None

    scale = (p_rms_active / d_rms) * (10.0 ** (-float(snr_db) / 20.0))
    if not math.isfinite(scale) or scale <= 0.0:
        return None, None

    piano_f32 = piano_raw.astype(np.float32, copy=False)
    mixed = (piano_f32.astype(np.float64) + overlay.astype(np.float64) * scale).astype(np.float32)
    if not np.all(np.isfinite(mixed)):
        return None, None

    # Measure realized SNR strictly from the actual float32 delta against unfloored active piano RMS
    actual_delta = mixed - piano_f32
    actual_noise_rms = _mono_downmix_rms(actual_delta, active_mask)
    if not math.isfinite(actual_noise_rms) or actual_noise_rms <= 0.0:
        return None, None

    realized_snr = float(20.0 * math.log10(p_rms_active / actual_noise_rms))
    if not math.isfinite(realized_snr):
        return None, None
    return mixed, realized_snr


def mix_recording_at_snr(
    piano_raw: np.ndarray,
    distractor_raw: np.ndarray,
    *,
    snr_db: float,
    mode: str,
    sample_rate: int,
    rng: np.random.Generator,
) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """Convenience wrapper rendering and mixing a distractor at exact mono-downmix SNR."""
    overlay, active_mask = render_recording_overlay(
        piano_raw.shape[1],
        distractor_raw,
        mode=mode,
        sample_rate=sample_rate,
        rng=rng,
    )
    return scale_and_mix_overlay_at_snr(piano_raw, overlay, active_mask, snr_db=snr_db)


def _metrics_deltas(
    noisy: TranscriptionMetrics,
    clean: TranscriptionMetrics,
) -> Dict[str, Optional[float]]:
    oov_delta: Optional[float] = None
    if (
        noisy.note_onset_offset_velocity_f1 is not None
        and clean.note_onset_offset_velocity_f1 is not None
    ):
        oov_delta = float(noisy.note_onset_offset_velocity_f1 - clean.note_onset_offset_velocity_f1)
    return {
        "onset_f1_delta": float(noisy.note_onset_f1 - clean.note_onset_f1),
        "onset_offset_f1_delta": float(noisy.note_onset_offset_f1 - clean.note_onset_offset_f1),
        "onset_offset_velocity_f1_delta": oov_delta,
        "frame_f1_delta": float(noisy.frame_f1 - clean.frame_f1),
    }


def _stable_seed(*parts: object) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def run_phone_noise_benchmark(
    model,
    state,
    *,
    maestro_dir: Path,
    distractor_dir: Path,
    maestro_split: str = "validation",
    distractor_split: Optional[str] = None,
    snr_db_levels: Sequence[float] = (20.0, 15.0, 10.0),
    categories: Optional[Sequence[str]] = None,
    max_pieces: Optional[int] = None,
    max_ghost_clips: Optional[int] = None,
    sample_rate: int = AudioToMidiDatasetLoader.SAMPLE_RATE,
    window_duration: float = MODEL_AUDIO_LENGTH,
    overlap: float = 0.5,
    apply_sustain: bool = True,
    include_velocity: bool = False,
    onset_tolerance: float = DEFAULT_ONSET_TOLERANCE,
    offset_ratio: float = DEFAULT_OFFSET_RATIO,
    offset_min_tolerance: float = DEFAULT_OFFSET_MIN_TOLERANCE,
    decode_config: Optional[DecodeConfig] = None,
    decoder: str = "python",
    seed: int = 42,
    predict_fn: Optional[Callable] = None,
) -> Dict[str, object]:
    """Run all 3 parts of the automated phone-noise benchmark in O(single piece) RAM."""
    active_decode_config = validate_decode_config(
        decode_config
        if decode_config is not None
        else (DecodeConfig() if apply_sustain else DecodeConfig(pedal_extend_threshold=None))
    )
    if decoder not in VALID_DECODERS:
        raise ValueError(f"decoder must be one of {VALID_DECODERS}, got {decoder!r}")
    validated_snrs, snr_keys = _validate_snr_levels(snr_db_levels)

    resolved_dist_split = (
        distractor_split
        if distractor_split is not None
        else ("test" if maestro_split == "test" else "val")
    )

    maestro_entries = load_maestro_metadata(maestro_dir, split=maestro_split)
    if max_pieces is not None:
        maestro_entries = maestro_entries[:max_pieces]
    if not maestro_entries:
        raise ValueError(f"No MAESTRO pieces found in {maestro_dir} for split={maestro_split!r}")

    distractor_entries = _load_distractor_manifest(
        distractor_dir,
        split=resolved_dist_split,
        categories=categories,
    )
    entries_by_cat: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for e in distractor_entries:
        entries_by_cat[str(e["category"])].append(e)
    active_categories = sorted(entries_by_cat.keys())

    distractor_cache = _BoundedAudioCache(max_bytes=DEFAULT_DISTRACTOR_CACHE_BYTES)

    def get_distractor_audio(entry: Dict[str, object]) -> np.ndarray:
        return distractor_cache.get_or_load(
            str(entry["path"]), Path(entry["full_path"]), sample_rate
        )

    # -----------------------------------------------------------------------
    # Parts 1 & 2 (piece-by-piece streaming so only 1 MAESTRO waveform lives in RAM)
    # -----------------------------------------------------------------------
    clean_per_piece: Dict[str, TranscriptionMetrics] = {}

    # Accumulators keyed by (snr_key, category) -> list of (entry_id, noisy_metrics, realized_snr)
    cat_trials: Dict[Tuple[str, str], List[Tuple[str, TranscriptionMetrics, float]]] = {
        (sk, cat): [] for sk in snr_keys for cat in active_categories
    }
    cat_skipped: Dict[Tuple[str, str], int] = {
        (sk, cat): 0 for sk in snr_keys for cat in active_categories
    }

    for piece_idx, entry in enumerate(maestro_entries):
        parsed = parse_midi_file(entry.midi_path)
        ref_notes = parsed.to_note_list(apply_sustain=apply_sustain, include_velocity=True)

        # Load the piece ONCE via evaluate.py's exact audio loader seam and reuse THAT EXACT
        # waveform for both the clean gate and every noisy overlay so clean-vs-noisy deltas
        # never reflect decoder/resampler discrepancies.
        piece_audio = _load_full_audio_fallback(entry.audio_path, sample_rate)
        clean_metrics = evaluate_audio_array(
            model,
            state,
            piece_audio,
            ref_notes,
            sample_rate=sample_rate,
            window_duration=window_duration,
            overlap=overlap,
            include_velocity=include_velocity,
            onset_tolerance=onset_tolerance,
            offset_ratio=offset_ratio,
            offset_min_tolerance=offset_min_tolerance,
            decode_config=active_decode_config,
            decoder=decoder,
            predict_fn=predict_fn,
            normalize_audio=False,
        )
        clean_per_piece[entry.entry_id] = clean_metrics

        for cat in active_categories:
            cat_clips = entries_by_cat[cat]
            # Seed strictly from (seed, "noise_grid", cat, entry_id) — independent of SNR!
            stim_rng = np.random.default_rng(
                _stable_seed(seed, "noise_grid", cat, entry.entry_id)
            )
            clip_entry = cat_clips[
                (piece_idx + int(stim_rng.integers(0, len(cat_clips)))) % len(cat_clips)
            ]
            dist_raw = get_distractor_audio(clip_entry)
            overlay, active_mask = render_recording_overlay(
                piece_audio.shape[1],
                dist_raw,
                mode=str(clip_entry.get("mode", "continuous")),
                sample_rate=sample_rate,
                rng=stim_rng,
            )

            for snr_db, snr_key in zip(validated_snrs, snr_keys):
                mixed_audio, realized_snr = scale_and_mix_overlay_at_snr(
                    piece_audio,
                    overlay,
                    active_mask,
                    snr_db=snr_db,
                )
                if mixed_audio is None or realized_snr is None:
                    cat_skipped[(snr_key, cat)] += 1
                    continue

                noisy_metrics = evaluate_audio_array(
                    model,
                    state,
                    mixed_audio,
                    ref_notes,
                    sample_rate=sample_rate,
                    window_duration=window_duration,
                    overlap=overlap,
                    include_velocity=include_velocity,
                    onset_tolerance=onset_tolerance,
                    offset_ratio=offset_ratio,
                    offset_min_tolerance=offset_min_tolerance,
                    decode_config=active_decode_config,
                    decoder=decoder,
                    predict_fn=predict_fn,
                    normalize_audio=True,
                )
                cat_trials[(snr_key, cat)].append((entry.entry_id, noisy_metrics, realized_snr))
            del overlay, active_mask
        del piece_audio

    clean_summary = aggregate_metrics(list(clean_per_piece.values()))

    snr_grid_report: Dict[str, object] = {}
    for snr_db, snr_key in zip(validated_snrs, snr_keys):
        all_noisy_metrics: List[TranscriptionMetrics] = []
        all_matched_clean_metrics: List[TranscriptionMetrics] = []
        total_skipped = 0
        per_cat_report: Dict[str, object] = {}

        for cat in active_categories:
            trials = cat_trials[(snr_key, cat)]
            skipped = cat_skipped[(snr_key, cat)]
            total_skipped += skipped
            if trials:
                noisy_list = [m for _, m, _ in trials]
                matched_clean_list = [clean_per_piece[eid] for eid, _, _ in trials]
                realized_snrs = [r for _, _, r in trials]
                cat_summary = aggregate_metrics(noisy_list)
                matched_clean_summary = aggregate_metrics(matched_clean_list)
                per_cat_report[cat] = {
                    "num_pieces": len(trials),
                    "skipped_trials": skipped,
                    "mean_realized_snr_db": float(np.mean(realized_snrs)),
                    "summary": cat_summary.to_dict(),
                    "deltas_vs_clean": _metrics_deltas(cat_summary, matched_clean_summary),
                }
                all_noisy_metrics.extend(noisy_list)
                all_matched_clean_metrics.extend(matched_clean_list)
            else:
                per_cat_report[cat] = {
                    "num_pieces": 0,
                    "skipped_trials": skipped,
                    "mean_realized_snr_db": None,
                    "summary": None,
                    "deltas_vs_clean": None,
                }

        if all_noisy_metrics:
            overall_snr_summary = aggregate_metrics(all_noisy_metrics)
            overall_clean_matched = aggregate_metrics(all_matched_clean_metrics)
            overall_block: Dict[str, object] = {
                "num_evaluations": len(all_noisy_metrics),
                "skipped_trials": total_skipped,
                "summary": overall_snr_summary.to_dict(),
                "deltas_vs_clean": _metrics_deltas(overall_snr_summary, overall_clean_matched),
            }
        else:
            overall_block = {
                "num_evaluations": 0,
                "skipped_trials": total_skipped,
                "summary": None,
                "deltas_vs_clean": None,
            }

        snr_grid_report[snr_key] = {
            "snr_db": float(snr_db),
            "overall": overall_block,
            "by_category": per_cat_report,
        }

    # -----------------------------------------------------------------------
    # Part 3: Pure-distractor ghost-note rate (zero piano audio)
    # -----------------------------------------------------------------------
    ghost_candidates = list(distractor_entries)
    if max_ghost_clips is not None and max_ghost_clips < len(ghost_candidates):
        selected: List[Dict[str, object]] = []
        cat_queues = {cat: list(entries_by_cat[cat]) for cat in active_categories}
        while len(selected) < max_ghost_clips and any(cat_queues.values()):
            for cat in active_categories:
                if cat_queues[cat] and len(selected) < max_ghost_clips:
                    selected.append(cat_queues[cat].pop(0))
        ghost_candidates = selected

    ghost_by_cat_acc: Dict[str, Dict[str, float]] = {
        cat: {
            "num_clips": 0,
            "skipped_empty_clips": 0,
            "audio_seconds": 0.0,
            "false_notes": 0,
            "false_pedals": 0,
            "clips_with_ghost_notes": 0,
        }
        for cat in active_categories
    }

    total_evaluated_clips = 0
    total_skipped_empty = 0
    total_audio_seconds = 0.0
    total_false_notes = 0
    total_false_pedals = 0
    total_clips_with_ghost = 0

    for clip_entry in ghost_candidates:
        cat = str(clip_entry["category"])
        acc = ghost_by_cat_acc[cat]
        dist_raw = get_distractor_audio(clip_entry)
        if dist_raw.shape[1] == 0:
            total_skipped_empty += 1
            acc["skipped_empty_clips"] += 1
            continue
        decoded, _dpf, valid_samples = decode_audio_array(
            model,
            state,
            dist_raw,
            sample_rate=sample_rate,
            window_duration=window_duration,
            overlap=overlap,
            decode_config=active_decode_config,
            decoder=decoder,
            predict_fn=predict_fn,
            normalize_audio=True,
        )
        clip_seconds = float(valid_samples) / float(sample_rate)
        n_notes = len(decoded.notes)
        n_pedals = len(decoded.pedals)

        total_evaluated_clips += 1
        total_audio_seconds += clip_seconds
        total_false_notes += n_notes
        total_false_pedals += n_pedals
        if n_notes > 0:
            total_clips_with_ghost += 1

        acc["num_clips"] += 1
        acc["audio_seconds"] += clip_seconds
        acc["false_notes"] += n_notes
        acc["false_pedals"] += n_pedals
        if n_notes > 0:
            acc["clips_with_ghost_notes"] += 1

    def _finalize_ghost(
        num_clips: int,
        skipped_empty: int,
        seconds: float,
        notes: int,
        pedals: int,
        with_ghost: int,
    ) -> Dict[str, object]:
        minutes = seconds / 60.0
        return {
            "num_clips": int(num_clips),
            "skipped_empty_clips": int(skipped_empty),
            "total_audio_seconds": round(float(seconds), 4),
            "total_minutes": round(float(minutes), 6),
            "total_false_notes": int(notes),
            "ghost_notes_per_minute": float(notes / minutes) if minutes > 0.0 else None,
            "total_false_pedals": int(pedals),
            "false_pedals_per_minute": float(pedals / minutes) if minutes > 0.0 else None,
            "clips_with_ghost_notes": int(with_ghost),
            "fraction_clips_with_ghost_notes": (
                float(with_ghost / num_clips) if num_clips > 0 else None
            ),
        }

    ghost_overall = _finalize_ghost(
        total_evaluated_clips,
        total_skipped_empty,
        total_audio_seconds,
        total_false_notes,
        total_false_pedals,
        total_clips_with_ghost,
    )
    ghost_by_category = {
        cat: _finalize_ghost(
            int(acc["num_clips"]),
            int(acc["skipped_empty_clips"]),
            float(acc["audio_seconds"]),
            int(acc["false_notes"]),
            int(acc["false_pedals"]),
            int(acc["clips_with_ghost_notes"]),
        )
        for cat, acc in sorted(ghost_by_cat_acc.items())
        if int(acc["num_clips"]) > 0 or int(acc["skipped_empty_clips"]) > 0
    }

    return {
        "config": {
            "maestro_dir": str(maestro_dir),
            "maestro_split": maestro_split,
            "distractor_dir": str(distractor_dir),
            "distractor_split": resolved_dist_split,
            "snr_db_levels": validated_snrs,
            "categories": active_categories,
            "num_pieces": len(clean_per_piece),
            "apply_sustain": bool(apply_sustain),
            "include_velocity": bool(include_velocity),
            "overlap": float(overlap),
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
        "paired_noise_grid": snr_grid_report,
        "pure_distractor_ghost_notes": {
            "overall": ghost_overall,
            "by_category": ghost_by_category,
        },
    }


def format_markdown_summary(report: Dict[str, object]) -> str:
    """Format a concise Markdown summary table covering all 3 benchmark parts."""
    lines: List[str] = []
    cfg = report["config"]
    clean = report["clean_maestro"]["summary"]

    def _pct(val: Optional[float]) -> str:
        return "n/a" if val is None else f"{100.0 * float(val):.2f}%"

    def _delta(val: Optional[float]) -> str:
        return "n/a" if val is None else f"{100.0 * float(val):+.2f} pp"

    def _rate(val: Optional[float]) -> str:
        return "n/a" if val is None else f"{float(val):.2f}"

    def _frac_pct(val: Optional[float]) -> str:
        return "n/a" if val is None else f"{100.0 * float(val):.1f}%"

    lines.append("## Phone-Noise Benchmark Summary")
    lines.append(
        f"- MAESTRO split: `{cfg['maestro_split']}` ({cfg['num_pieces']} piece(s), "
        f"sustain={'on' if cfg['apply_sustain'] else 'off'}), "
        f"distractor split: `{cfg['distractor_split']}`, decoder: `{cfg['decoder']}`"
    )
    lines.append("")
    lines.append("### 1. Clean MAESTRO Gate & 2. Paired Recording-Level Noise Grid")
    lines.append("| Condition | Onset F1 | Δ Onset | OO F1 | Δ OO | OOV F1 | Frame F1 | Δ Frame |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| **Clean MAESTRO** | {_pct(clean['note_onset_f1'])} | — | "
        f"{_pct(clean['note_onset_offset_f1'])} | — | "
        f"{_pct(clean.get('note_onset_offset_velocity_f1'))} | "
        f"{_pct(clean['frame_f1'])} | — |"
    )

    for snr_key, snr_block in report["paired_noise_grid"].items():
        ov = snr_block["overall"]["summary"]
        dv = snr_block["overall"]["deltas_vs_clean"]
        if ov is not None and dv is not None:
            lines.append(
                f"| **All Noise @ {snr_key} dB** | {_pct(ov['note_onset_f1'])} | {_delta(dv['onset_f1_delta'])} | "
                f"{_pct(ov['note_onset_offset_f1'])} | {_delta(dv['onset_offset_f1_delta'])} | "
                f"{_pct(ov.get('note_onset_offset_velocity_f1'))} | "
                f"{_pct(ov['frame_f1'])} | {_delta(dv['frame_f1_delta'])} |"
            )
        else:
            lines.append(f"| **All Noise @ {snr_key} dB** | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
        for cat, cat_block in snr_block["by_category"].items():
            cs = cat_block["summary"]
            cd = cat_block["deltas_vs_clean"]
            if cs is not None and cd is not None:
                lines.append(
                    f"| &nbsp;&nbsp;{cat} @ {snr_key} dB | {_pct(cs['note_onset_f1'])} | {_delta(cd['onset_f1_delta'])} | "
                    f"{_pct(cs['note_onset_offset_f1'])} | {_delta(cd['onset_offset_f1_delta'])} | "
                    f"{_pct(cs.get('note_onset_offset_velocity_f1'))} | "
                    f"{_pct(cs['frame_f1'])} | {_delta(cd['frame_f1_delta'])} |"
                )
            else:
                lines.append(f"| &nbsp;&nbsp;{cat} @ {snr_key} dB | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")

    lines.append("")
    lines.append("### 3. Pure-Distractor Ghost-Note Rate (Zero Piano)")
    lines.append("| Category | Clips | Audio (min) | False Notes | Ghost Notes / min | False Pedals / min | Clips w/ Ghosts |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    ghost = report["pure_distractor_ghost_notes"]
    ov_g = ghost["overall"]
    lines.append(
        f"| **Overall** | {ov_g['num_clips']} | {ov_g['total_minutes']:.2f} | "
        f"{ov_g['total_false_notes']} | {_rate(ov_g['ghost_notes_per_minute'])} | "
        f"{_rate(ov_g['false_pedals_per_minute'])} | {_frac_pct(ov_g['fraction_clips_with_ghost_notes'])} |"
    )
    for cat, cg in ghost["by_category"].items():
        lines.append(
            f"| {cat} | {cg['num_clips']} | {cg['total_minutes']:.2f} | "
            f"{cg['total_false_notes']} | {_rate(cg['ghost_notes_per_minute'])} | "
            f"{_rate(cg['false_pedals_per_minute'])} | {_frac_pct(cg['fraction_clips_with_ghost_notes'])} |"
        )

    return "\n".join(lines)


def _parse_float_list(raw: str) -> List[float]:
    vals: List[float] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            v = float(token)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid float SNR value: {token!r}") from exc
        if not math.isfinite(v) or not (MIN_CLI_SNR_DB <= v <= MAX_CLI_SNR_DB):
            raise argparse.ArgumentTypeError(
                f"SNR value {token!r} must be finite and in [{MIN_CLI_SNR_DB}, {MAX_CLI_SNR_DB}] dB"
            )
        vals.append(v)
    if not vals:
        raise argparse.ArgumentTypeError("Expected at least one SNR value")
    return vals


def build_arg_parser() -> argparse.ArgumentParser:
    default_checkpoint = _REPO_ROOT / "audio_to_midi_checkpoints"
    parser = argparse.ArgumentParser(
        description="Run the 3-part automated phone-noise transcription benchmark."
    )
    parser.add_argument(
        "--maestro-dir",
        type=Path,
        required=True,
        help="Path to MAESTRO v3.0.0 dataset directory.",
    )
    parser.add_argument(
        "--distractor-dir",
        type=Path,
        required=True,
        help="Path to prepared distractor corpus directory containing manifest.json.",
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
        help="MAESTRO split for Part 1 & Part 2 (default: validation).",
    )
    parser.add_argument(
        "--distractor-split",
        choices=("val", "test"),
        default=None,
        help="Distractor manifest split (default: val for validation, test for test).",
    )
    parser.add_argument(
        "--snr-db",
        type=_parse_float_list,
        default=[20.0, 15.0, 10.0],
        help=(
            f"Comma-separated SNR levels in dB within [{MIN_CLI_SNR_DB:g}, {MAX_CLI_SNR_DB:g}] "
            "for the paired noise grid (default: 20,15,10)."
        ),
    )
    parser.add_argument(
        "--categories",
        type=str,
        default=None,
        help="Optional comma-separated subset of distractor categories to evaluate.",
    )
    parser.add_argument(
        "--max-pieces",
        type=int,
        default=None,
        help="Optional cap on MAESTRO pieces evaluated in Parts 1 & 2.",
    )
    parser.add_argument(
        "--max-ghost-clips",
        type=int,
        default=None,
        help="Optional cap on pure-distractor clips evaluated in Part 3.",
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
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for noise-grid pairing and crop offsets (default: 42).",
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

    categories = (
        [c.strip() for c in args.categories.split(",") if c.strip()]
        if args.categories
        else None
    )

    jax.threefry_partitionable(True)
    model, state = load_newest_checkpoint(args.checkpoint)

    report = run_phone_noise_benchmark(
        model,
        state,
        maestro_dir=args.maestro_dir,
        distractor_dir=args.distractor_dir,
        maestro_split=args.split,
        distractor_split=args.distractor_split,
        snr_db_levels=args.snr_db,
        categories=categories,
        max_pieces=args.max_pieces,
        max_ghost_clips=args.max_ghost_clips,
        overlap=args.overlap,
        apply_sustain=args.apply_sustain,
        include_velocity=args.include_velocity,
        onset_tolerance=args.onset_tolerance,
        offset_ratio=args.offset_ratio,
        offset_min_tolerance=args.offset_min_tolerance,
        decode_config=decode_config,
        decoder=args.decoder,
        seed=args.seed,
    )

    print(format_markdown_summary(report))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote phone-noise benchmark JSON report to {args.output_json}")


if __name__ == "__main__":
    main()
