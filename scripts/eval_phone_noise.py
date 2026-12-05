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
from collections import OrderedDict, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import sys
import threading
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

# Ensure repository root is importable when invoked as `python scripts/eval_phone_noise.py`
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
    count_decoded_ghost_events,
    decode_packed_with_backend,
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
    decode_audio_array,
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
    """Thread-safe byte-bounded LRU cache for decoded distractor arrays."""

    def __init__(self, max_bytes: int = DEFAULT_DISTRACTOR_CACHE_BYTES) -> None:
        self._max_bytes = max(1, int(max_bytes))
        self._total_bytes = 0
        self._store: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._lock = threading.Lock()

    def get_cached(self, key: str) -> Optional[np.ndarray]:
        with self._lock:
            cached = self._store.get(key)
            if cached is not None:
                self._store.move_to_end(key)
            return cached

    def put(self, key: str, arr: np.ndarray) -> np.ndarray:
        nbytes = int(arr.nbytes)
        if nbytes <= self._max_bytes:
            with self._lock:
                existing = self._store.get(key)
                if existing is not None:
                    self._store.move_to_end(key)
                    return existing
                while self._total_bytes + nbytes > self._max_bytes and self._store:
                    _, evicted = self._store.popitem(last=False)
                    self._total_bytes -= int(evicted.nbytes)
                self._store[key] = arr
                self._total_bytes += nbytes
        return arr

    def get_or_load(self, key: str, path: Path, sample_rate: int) -> np.ndarray:
        cached = self.get_cached(key)
        if cached is not None:
            return cached
        return self.put(key, _load_plain_stereo(path, sample_rate))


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


def _estimate_decoded_stereo_bytes(audio_path: Path, target_sample_rate: int) -> int:
    """Estimate decoded ``(2, N)`` float32 stereo bytes from header metadata (handles FLAC/upsampling)."""
    try:
        info = sf.info(str(audio_path))
        if info.frames > 0 and info.samplerate > 0:
            est_samples = int(math.ceil(float(info.frames) * float(target_sample_rate) / float(info.samplerate)))
            return max(4096, est_samples * 2 * 4)
    except Exception:
        pass
    try:
        return max(4096, int(audio_path.stat().st_size) * 4)
    except OSError:
        return 1024 * 1024


def evaluate_ghost_distractor_clips(
    model,
    state,
    ghost_candidates: Sequence[Dict[str, object]],
    *,
    active_categories: Sequence[str],
    get_distractor_audio: Callable[[Dict[str, object]], np.ndarray],
    sample_rate: int,
    window_duration: float,
    overlap: float,
    batch_size: int,
    decode_config: DecodeConfig,
    decoder: str,
    predict_fn: Optional[Callable] = None,
    eval_workers: int = 0,
    io_pool: Optional[ProcessPoolExecutor] = None,
    score_pool: Optional[ProcessPoolExecutor] = None,
    distractor_cache: Optional[_BoundedAudioCache] = None,
    show_progress: bool = False,
) -> Tuple[Dict[str, object], Dict[str, Dict[str, object]]]:
    """Evaluate pure-distractor ghost-note rate using cross-clip packed batching when available."""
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

    progress = EvalProgress(len(ghost_candidates), label="phone_noise:ghost", enabled=show_progress)

    def _record_ghost(cat: str, valid_samples: int, n_notes: int, n_pedals: int) -> None:
        nonlocal total_evaluated_clips, total_audio_seconds, total_false_notes
        nonlocal total_false_pedals, total_clips_with_ghost
        clip_seconds = float(valid_samples) / float(sample_rate)
        acc = ghost_by_cat_acc[cat]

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
        progress.update()

    use_packed = _can_use_packed_predictor(model, predict_fn)
    if use_packed and ghost_candidates:
        packer = PackedWindowPredictor(
            model,
            state,
            sample_rate=sample_rate,
            window_duration=window_duration,
            overlap=overlap,
            batch_size=batch_size,
        )
        pending_decodes: deque = deque()
        load_queue: deque = deque()
        max_in_flight = max(4, int(eval_workers) * 4) if score_pool is not None else 0

        def _handle_completed_ghosts(completed_list) -> None:
            for cat, stitched_np, dpf, valid_samples in completed_list:
                if score_pool is not None:
                    probs_snapshot = np.array(stitched_np, dtype=np.float32, copy=True)
                    fut = score_pool.submit(
                        count_decoded_ghost_events,
                        probs_snapshot,
                        dpf,
                        decode_config=decode_config,
                        decoder=decoder,
                    )
                    pending_decodes.append((cat, valid_samples, fut))
                    del probs_snapshot
                    while len(pending_decodes) >= max_in_flight:
                        d_cat, d_valid, d_fut = pending_decodes.popleft()
                        n_notes, n_pedals = _await_future_with_peers(
                            d_fut,
                            [f for _, _, _, f in load_queue if f is not None]
                            + [f for _, _, f in pending_decodes],
                            pools=(io_pool, score_pool),
                        )
                        _record_ghost(d_cat, d_valid, n_notes, n_pedals)
                else:
                    decoded = decode_packed_with_backend(
                        stitched_np,
                        duration_per_frame=dpf,
                        config=decode_config,
                        decoder=decoder,
                    )
                    _record_ghost(cat, valid_samples, len(decoded.notes), len(decoded.pedals))

        if eval_workers > 0 and io_pool is not None and len(ghost_candidates) > 1:
            prefetch_limit = min(len(ghost_candidates), max(2, min(int(eval_workers) * 2, 8)))
            prefetch_byte_budget = max(16 * 1024 * 1024, DEFAULT_DISTRACTOR_CACHE_BYTES // 2)
            in_flight_bytes = 0
            next_idx = 0

            def _refill_load_queue() -> None:
                nonlocal next_idx, in_flight_bytes
                while next_idx < len(ghost_candidates) and len(load_queue) < prefetch_limit:
                    ce = ghost_candidates[next_idx]
                    key = str(ce["path"])
                    full_path = Path(ce["full_path"])
                    cached_arr = (
                        distractor_cache.get_cached(key) if distractor_cache is not None else None
                    )
                    if cached_arr is not None:
                        load_queue.append((str(ce["category"]), key, 0, None))
                        next_idx += 1
                        continue
                    est_bytes = _estimate_decoded_stereo_bytes(full_path, sample_rate)
                    if (load_queue or in_flight_bytes > 0) and (
                        in_flight_bytes + est_bytes
                    ) > prefetch_byte_budget:
                        break
                    fut = io_pool.submit(_load_plain_stereo, full_path, sample_rate)
                    load_queue.append((str(ce["category"]), key, est_bytes, fut))
                    in_flight_bytes += est_bytes
                    next_idx += 1

            try:
                _refill_load_queue()

                while load_queue:
                    cat, key, est_bytes, load_fut = load_queue.popleft()
                    try:
                        if load_fut is None:
                            dist_raw = (
                                distractor_cache.get_cached(key)
                                if distractor_cache is not None
                                else None
                            )
                            if dist_raw is None:
                                dist_raw = _load_plain_stereo(
                                    Path(
                                        next(
                                            c["full_path"]
                                            for c in ghost_candidates
                                            if str(c["path"]) == key
                                        )
                                    ),
                                    sample_rate,
                                )
                        else:
                            dist_raw = _await_future_with_peers(
                                load_fut,
                                [f for _, _, _, f in load_queue if f is not None]
                                + [f for _, _, f in pending_decodes],
                                pools=(io_pool, score_pool),
                            )
                            if distractor_cache is not None:
                                dist_raw = distractor_cache.put(key, dist_raw)

                        if dist_raw.shape[1] == 0:
                            total_skipped_empty += 1
                            ghost_by_cat_acc[cat]["skipped_empty_clips"] += 1
                            progress.update()
                        else:
                            completed = packer.push(cat, dist_raw, normalize_audio=True)
                            del dist_raw
                            _handle_completed_ghosts(completed)
                    finally:
                        # Release byte reservation ONLY after head clip is consumed so two
                        # oversized loads can never overlap simultaneously.
                        in_flight_bytes = max(0, in_flight_bytes - est_bytes)
                    _refill_load_queue()

                _handle_completed_ghosts(packer.flush())
                while pending_decodes:
                    d_cat, d_valid, d_fut = pending_decodes.popleft()
                    n_notes, n_pedals = _await_future_with_peers(
                        d_fut,
                        [f for _, _, f in pending_decodes],
                        pools=(io_pool, score_pool),
                    )
                    _record_ghost(d_cat, d_valid, n_notes, n_pedals)
            except BaseException:
                for _, _, _, fut in load_queue:
                    if fut is not None:
                        fut.cancel()
                for _, _, fut in pending_decodes:
                    fut.cancel()
                raise
        else:
            try:
                for clip_entry in ghost_candidates:
                    cat = str(clip_entry["category"])
                    dist_raw = get_distractor_audio(clip_entry)
                    if dist_raw.shape[1] == 0:
                        total_skipped_empty += 1
                        ghost_by_cat_acc[cat]["skipped_empty_clips"] += 1
                        progress.update()
                        continue
                    completed = packer.push(cat, dist_raw, normalize_audio=True)
                    _handle_completed_ghosts(completed)
                _handle_completed_ghosts(packer.flush())
                while pending_decodes:
                    d_cat, d_valid, d_fut = pending_decodes.popleft()
                    n_notes, n_pedals = _await_future_with_peers(
                        d_fut,
                        [f for _, _, f in pending_decodes],
                        pools=(io_pool, score_pool),
                    )
                    _record_ghost(d_cat, d_valid, n_notes, n_pedals)
            except BaseException:
                for _, _, fut in pending_decodes:
                    fut.cancel()
                raise
    else:
        for clip_entry in ghost_candidates:
            cat = str(clip_entry["category"])
            acc = ghost_by_cat_acc[cat]
            dist_raw = get_distractor_audio(clip_entry)
            if dist_raw.shape[1] == 0:
                total_skipped_empty += 1
                acc["skipped_empty_clips"] += 1
                progress.update()
                continue
            decoded, _dpf, valid_samples = decode_audio_array(
                model,
                state,
                dist_raw,
                sample_rate=sample_rate,
                window_duration=window_duration,
                overlap=overlap,
                batch_size=batch_size,
                decode_config=decode_config,
                decoder=decoder,
                predict_fn=predict_fn,
                normalize_audio=True,
            )
            _record_ghost(cat, valid_samples, len(decoded.notes), len(decoded.pedals))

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
    return ghost_overall, ghost_by_category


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
    """Run all 3 parts of the automated phone-noise benchmark in O(single piece) RAM."""
    active_decode_config = validate_decode_config(
        decode_config
        if decode_config is not None
        else (DecodeConfig() if apply_sustain else DecodeConfig(pedal_extend_threshold=None))
    )
    if decoder not in VALID_DECODERS:
        raise ValueError(f"decoder must be one of {VALID_DECODERS}, got {decoder!r}")
    batch_size_int = _validate_batch_size(batch_size)
    workers_int = _validate_eval_workers(eval_workers)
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

    owns_io_pool = workers_int > 0 and io_pool is None and len(maestro_entries) >= 1
    owns_score_pool = workers_int > 0 and score_pool is None
    if owns_io_pool or owns_score_pool:
        mp_ctx = multiprocessing.get_context("spawn")
        try:
            if owns_io_pool:
                io_workers = max(1, min(workers_int, len(maestro_entries), 2))
                io_pool = ProcessPoolExecutor(
                    max_workers=io_workers,
                    mp_context=mp_ctx,
                    initializer=init_prefetch_worker,
                )
                _warmup_process_pool(io_pool, io_workers, require_isolated_pgrp=True)
            if owns_score_pool:
                score_pool = ProcessPoolExecutor(max_workers=workers_int, mp_context=mp_ctx)
                _warmup_process_pool(score_pool, workers_int, require_isolated_pgrp=False)
        except BaseException:
            if owns_io_pool and io_pool is not None:
                _terminate_pool_processes(io_pool, kill_process_groups=True)
            if owns_score_pool and score_pool is not None:
                _terminate_pool_processes(score_pool)
            raise

    active_score_pool = score_pool if workers_int > 0 else None
    active_io_pool = io_pool if (workers_int > 0 and len(maestro_entries) >= 1) else None
    failed = False
    io_queue: deque = deque()
    pending_scores: deque = deque()

    try:
        # -----------------------------------------------------------------------
        # Parts 1 & 2 (piece-by-piece streaming so only 1-2 MAESTRO waveforms live in RAM)
        # -----------------------------------------------------------------------
        clean_per_piece: Dict[str, TranscriptionMetrics] = {}

        # Accumulators keyed by (snr_key, category) -> list of (entry_id, noisy_metrics, realized_snr)
        cat_trials: Dict[Tuple[str, str], List[Tuple[str, TranscriptionMetrics, float]]] = {
            (sk, cat): [] for sk in snr_keys for cat in active_categories
        }
        cat_skipped: Dict[Tuple[str, str], int] = {
            (sk, cat): 0 for sk in snr_keys for cat in active_categories
        }

        use_packed = _can_use_packed_predictor(model, predict_fn)
        total_grid_evals = len(maestro_entries) * (1 + len(active_categories) * len(validated_snrs))
        grid_progress = EvalProgress(
            total_grid_evals, label="phone_noise:grid", enabled=show_progress
        )
        max_in_flight_scores = max(2, workers_int * 2) if active_score_pool is not None else 0

        def _record_grid_result(meta, metrics: TranscriptionMetrics) -> None:
            kind = meta[0]
            if kind == "clean":
                clean_per_piece[meta[1]] = metrics
            else:
                _, snr_key, cat, entry_id, realized_snr = meta
                cat_trials[(snr_key, cat)].append((entry_id, metrics, realized_snr))
            grid_progress.update()

        def _submit_grid_score(meta, stitched_np: np.ndarray, dpf: float, r_notes) -> None:
            if active_score_pool is not None:
                probs_snapshot = np.array(stitched_np, dtype=np.float32, copy=True)
                fut = active_score_pool.submit(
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
                pending_scores.append((meta, fut))
                del probs_snapshot
                while len(pending_scores) >= max_in_flight_scores:
                    d_meta, d_fut = pending_scores.popleft()
                    _record_grid_result(
                        d_meta,
                        _await_future_with_peers(
                            d_fut,
                            [f for _, _, f in io_queue] + [f for _, f in pending_scores],
                            pools=(active_io_pool, active_score_pool),
                        ),
                    )
            else:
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
                _record_grid_result(meta, metrics)

        grid_packer = (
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

        def _eval_grid_variant(meta, audio_arr: np.ndarray, r_notes, *, normalize_audio: bool) -> None:
            if grid_packer is not None:
                completed = grid_packer.push((meta, r_notes), audio_arr, normalize_audio=normalize_audio)
                for (d_meta, d_ref), stitched_np, dpf, _valid_samples in completed:
                    _submit_grid_score(d_meta, stitched_np, dpf, d_ref)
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
                    normalize_audio=normalize_audio,
                )
                _submit_grid_score(meta, stitched_np, dpf, r_notes)
                del stitched_np

        next_piece_submit = 0
        if active_io_pool is not None:
            prefetch_pieces = min(len(maestro_entries), 2)
            while next_piece_submit < len(maestro_entries) and len(io_queue) < prefetch_pieces:
                ent = maestro_entries[next_piece_submit]
                io_queue.append(
                    (
                        next_piece_submit,
                        ent,
                        active_io_pool.submit(_load_full_audio_fallback, ent.audio_path, sample_rate),
                    )
                )
                next_piece_submit += 1

        for piece_idx, entry in enumerate(maestro_entries):
            if active_io_pool is not None:
                _, _, io_fut = io_queue.popleft()
                if next_piece_submit < len(maestro_entries):
                    ent_next = maestro_entries[next_piece_submit]
                    io_queue.append(
                        (
                            next_piece_submit,
                            ent_next,
                            active_io_pool.submit(
                                _load_full_audio_fallback, ent_next.audio_path, sample_rate
                            ),
                        )
                    )
                    next_piece_submit += 1
                piece_audio = _await_future_with_peers(
                    io_fut,
                    [f for _, _, f in io_queue] + [f for _, f in pending_scores],
                    pools=(active_io_pool, active_score_pool),
                )
            else:
                piece_audio = _load_full_audio_fallback(entry.audio_path, sample_rate)

            parsed = parse_midi_file(entry.midi_path)
            ref_notes = parsed.to_note_list(apply_sustain=apply_sustain, include_velocity=True)

            _eval_grid_variant(("clean", entry.entry_id), piece_audio, ref_notes, normalize_audio=False)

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
                        grid_progress.update()
                        continue

                    _eval_grid_variant(
                        ("noisy", snr_key, cat, entry.entry_id, realized_snr),
                        mixed_audio,
                        ref_notes,
                        normalize_audio=True,
                    )
                    del mixed_audio
                del overlay, active_mask
            del piece_audio

        if grid_packer is not None:
            for (d_meta, d_ref), stitched_np, dpf, _valid_samples in grid_packer.flush():
                _submit_grid_score(d_meta, stitched_np, dpf, d_ref)

        while pending_scores:
            d_meta, d_fut = pending_scores.popleft()
            _record_grid_result(
                d_meta,
                _await_future_with_peers(
                    d_fut,
                    [f for _, _, f in io_queue] + [f for _, f in pending_scores],
                    pools=(active_io_pool, active_score_pool),
                ),
            )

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

        ghost_overall, ghost_by_category = evaluate_ghost_distractor_clips(
            model,
            state,
            ghost_candidates,
            active_categories=active_categories,
            get_distractor_audio=get_distractor_audio,
            sample_rate=sample_rate,
            window_duration=window_duration,
            overlap=overlap,
            batch_size=batch_size_int,
            decode_config=active_decode_config,
            decoder=decoder,
            predict_fn=predict_fn,
            eval_workers=workers_int,
            io_pool=active_io_pool,
            score_pool=active_score_pool,
            distractor_cache=distractor_cache,
            show_progress=show_progress,
        )
    except BaseException:
        failed = True
        for _, _, fut in io_queue:
            fut.cancel()
        for _, fut in pending_scores:
            fut.cancel()
        raise
    finally:
        if failed:
            if owns_io_pool and io_pool is not None:
                _terminate_pool_processes(io_pool, kill_process_groups=True)
            if owns_score_pool and score_pool is not None:
                _terminate_pool_processes(score_pool)
        else:
            if owns_io_pool and io_pool is not None:
                io_pool.shutdown(wait=True)
            if owns_score_pool and score_pool is not None:
                score_pool.shutdown(wait=True)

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
            "Number of JAX-free CPU worker processes for audio prefetch and mir_eval/ghost decoding "
            f"(0 runs serially; default: {DEFAULT_CLI_EVAL_WORKERS})."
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

    if args.batch_size <= 0:
        parser.error(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.eval_workers < 0:
        parser.error(f"--eval-workers must be >= 0, got {args.eval_workers}")
    if args.max_pieces is not None and args.max_pieces <= 0:
        parser.error(f"--max-pieces must be >= 1, got {args.max_pieces}")
    if args.max_ghost_clips is not None and args.max_ghost_clips < 0:
        parser.error(f"--max-ghost-clips must be >= 0, got {args.max_ghost_clips}")

    categories = (
        [c.strip() for c in args.categories.split(",") if c.strip()]
        if args.categories
        else None
    )

    configure_jax_eval_cache(args.jax_cache_dir)

    preview_entries = load_maestro_metadata(args.maestro_dir, split=args.split)
    if args.max_pieces is not None:
        preview_entries = preview_entries[:args.max_pieces]
    num_pieces = len(preview_entries)
    with_io_pool = num_pieces >= 1
    max_io = max(1, min(num_pieces, 2))

    # Pre-spawn JAX-free CPU workers BEFORE JAX initializes CUDA (including 1-piece runs
    # so FFmpeg audio decoding never runs inside the CUDA parent process).
    with eval_worker_pools(
        args.eval_workers,
        num_items=None,
        with_io_pool=with_io_pool,
        max_io_workers=max_io,
    ) as (io_pool, score_pool):
        jax.threefry_partitionable(True)
        model, state = load_newest_checkpoint(args.checkpoint)
        model, effective_precision = prepare_model_for_eval(model, precision=args.precision)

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
        print(f"\nWrote phone-noise benchmark JSON report to {args.output_json}")


if __name__ == "__main__":
    main()
