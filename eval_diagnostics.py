"""JAX-free evaluation diagnostics for masked soft-note onset recall (Issue #98)
and continuous CC64 sustain-pedal frame error & 4-row offset oracle analysis (Issue #99).

Kept strictly free of JAX / Equinox imports so ``evaluate.py``'s ``ProcessPoolExecutor``
scoring workers (using ``spawn``) can compute all diagnostics in parallel on CPU without
initializing JAX or touching GPU memory.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import mir_eval.transcription
import numpy as np

from eval_metrics import (
    DEFAULT_OFFSET_MIN_TOLERANCE,
    DEFAULT_OFFSET_RATIO,
    DEFAULT_ONSET_TOLERANCE,
    DEFAULT_PITCH_TOLERANCE,
    NoteList,
    TranscriptionMetrics,
    aggregate_metrics,
    decode_packed_with_backend,
    evaluate_notes,
    factored_notes_to_note_list,
    hz_to_midi,
    notes_to_frame_roll,
    validate_packed_probs_array,
)
from labels import (
    DecodeConfig,
    FINGER_RELEASE_DECODE_CONFIG,
    PACKED_HEAD_DIM,
    PACKED_HEAD_WITH_KEY_RELEASE_DIM,
    PEDAL_OFFSET,
    SUSTAIN_PEDAL_CC,
    PedalEvent as LabelPedalEvent,
    build_finger_release_packed_probs,
    sustain_extend_notes,
    validate_decode_config,
    validate_duration_per_frame,
)

# ---------------------------------------------------------------------------
# Constants (Issue #98 & Issue #99)
# ---------------------------------------------------------------------------

SUSTAIN_CC64_THRESHOLD: int = 64
DEFAULT_PEDAL_FRAME_PROB_THRESHOLD: float = 0.5
DEFAULT_TRANSITION_RADIUS_FRAMES: int = 3  # ±3 frames = ±60 ms at 50 fps
DEFAULT_MAX_SHORT_PEDAL_GAP_FRAMES: int = 6  # <= 6 frames = <= 120 ms at 50 fps
VALID_CC64_SOURCES: Tuple[str, ...] = ("continuous", "intervals")

CC64_DISJOINT_BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("0", 0, 0),
    ("1-43", 1, 43),
    ("44-63", 44, 63),
    ("64-83", 64, 83),
    ("84-126", 84, 126),
    ("127", 127, 127),
)
CC64_NEAR_THRESHOLD_BUCKET: Tuple[Tuple[str, int, int], ...] = (("44-83", 44, 83),)
CC64_ALL_BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    *CC64_DISJOINT_BUCKETS,
    *CC64_NEAR_THRESHOLD_BUCKET,
)
CC64_ALL_BUCKET_NAMES: Tuple[str, ...] = tuple(name for name, _lo, _hi in CC64_ALL_BUCKETS)

OFFSET_ORACLE_ROW_SPECS: Tuple[Tuple[str, str], ...] = (
    ("main_pred_pedal", "Main offset head (predicted pedal)"),
    ("main_true_pedal", "Main offset head + true pedal"),
    ("key_release_pred_pedal", "Key-release head + predicted pedal"),
    ("key_release_true_pedal", "Key-release head + true pedal"),
)

SOFT_VELOCITY_MAX: float = 60.0
MASKER_VELOCITY_DELTA: float = 45.0
SIMULTANEOUS_MASK_WINDOW_SEC: float = 0.100  # ±100 ms
NEARBY_MASK_WINDOW_SEC: float = 2.500  # 0.1 - 2.5 s
OVERTONE_PARTIAL_SEMITONES: Tuple[int, ...] = (12, 19, 24, 28, 31)

SOFT_VELOCITY_BINS: Tuple[Tuple[str, float, float], ...] = (
    ("0-19", 0.0, 20.0),
    ("20-29", 20.0, 30.0),
    ("30-39", 30.0, 40.0),
    ("40-49", 40.0, 50.0),
    ("50-59", 50.0, 60.0),
)
SOFT_VELOCITY_BIN_NAMES: Tuple[str, ...] = tuple(name for name, _lo, _hi in SOFT_VELOCITY_BINS)

LOUDNESS_CONTEXT_BUCKETS: Tuple[str, ...] = (
    "within_100ms",
    "nearby_0.1_to_2.5s",
    "none_within_2.5s",
)


def _prf1_from_counts(tp: int, pred_total: int, ref_total: int) -> Tuple[float, float, float]:
    precision = float(tp / pred_total) if pred_total > 0 else 0.0
    recall = float(tp / ref_total) if ref_total > 0 else 0.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    return precision, recall, f1


def _pedal_prf1_from_counts(
    tp: int,
    fp: int,
    fn: int,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Return `(precision, recall, f1)` for sustain pedal frames, or `(None, None, None)` when
    both true pedal and predicted pedal are completely inactive (`tp == fp == fn == 0`).
    """
    if tp == 0 and fp == 0 and fn == 0:
        return None, None, None
    p, r, f1 = _prf1_from_counts(tp=tp, pred_total=tp + fp, ref_total=tp + fn)
    return p, r, f1


def _mean_non_none(values: Sequence[Optional[float]]) -> Optional[float]:
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return None
    return float(np.mean(np.asarray(valid, dtype=np.float64)))


def _fmt_opt_pct(val: Optional[float]) -> str:
    return "N/A" if val is None else f"{100.0 * val:.2f}%"


def _validate_cc64_source(cc64_source: str) -> str:
    if not isinstance(cc64_source, str) or cc64_source not in VALID_CC64_SOURCES:
        raise ValueError(
            f"cc64_source must be one of {VALID_CC64_SOURCES}, got {cc64_source!r}"
        )
    return cc64_source


# ---------------------------------------------------------------------------
# Part 1 (Issue #99): Continuous CC64 Timeline Parsing & Center-Sampled Rasterizer
# ---------------------------------------------------------------------------


def parse_midi_cc64_events(midi_path: Path | str) -> List[Tuple[float, int]]:
    """Parse raw continuous sustain-pedal (`CC64`, `0..127`) control-change events from a MIDI file.

    - Preserves every intermediate `0..127` CC64 event across merged tracks in exact stream order
      (uses ``midi.merged_track`` on ``mido>=1.3.0`` with ``mido.merge_tracks`` fallback).
    - Accumulates ``accum_tick_us += delta_ticks * tempo_us`` in exact arbitrary-precision Python
      ``int`` and divides by ``ticks_per_beat * 1_000_000`` only when emitting timestamps so dense
      rubato tempo maps accumulate zero floating-point drift.
    - Matches ``labels.parse_midi_file`` at MIDI EOF: if the final CC64 value is ``> 0``, appends
      ``(end_of_track_sec, 0)`` so trailing audio decay beyond MIDI EOF is not charged false-negative
      pedal frames.
    """
    import mido

    midi = mido.MidiFile(str(midi_path))
    denom = int(midi.ticks_per_beat) * 1_000_000
    if denom <= 0:
        raise ValueError(f"Invalid MIDI ticks_per_beat: {midi.ticks_per_beat}")

    events: List[Tuple[float, int]] = []
    tempo_us = 500_000  # 120 BPM default per MIDI specification
    accum_tick_us = 0

    merged = (
        midi.merged_track
        if hasattr(midi, "merged_track")
        else mido.merge_tracks(midi.tracks)
    )
    for msg in merged:
        if msg.time > 0:
            accum_tick_us += int(msg.time) * tempo_us
        if msg.type == "control_change" and msg.control == SUSTAIN_PEDAL_CC:
            raw_val = int(msg.value)
            cc_val = 0 if raw_val < 0 else (127 if raw_val > 127 else raw_val)
            events.append((accum_tick_us / denom, cc_val))
        elif msg.type == "set_tempo":
            tempo_us = int(msg.tempo)

    if events and events[-1][1] > 0:
        eof_sec = accum_tick_us / denom
        events.append((eof_sec, 0))

    return events


def rasterize_cc64_frames(
    cc64_events: Sequence[Tuple[float, int]],
    num_frames: int,
    duration_per_frame: float = 0.02,
    *,
    start_sec: float = 0.0,
) -> np.ndarray:
    """Rasterize `(time_sec, value_0_127)` CC64 events onto `(num_frames,)` int32 via step-hold
    evaluated at **half-frame centers** ``t_f = start_sec + (f + 0.5) * duration_per_frame``.

    Sampling at half-frame centers ``(f + 0.5) * dpf`` aligns the step-hold ground truth with the
    nearest-frame-rounded training targets (``floor(t / dpf + 0.5)`` in ``labels.build_factored_targets``),
    avoiding the systematic 1-frame error penalty on transitions in the second half of a frame
    that occurs under floor-aligned ``f * dpf`` left-edge sampling. Each frame receives the last
    CC64 event in stream order with ``time_sec <= t_f`` (and ``0`` prior to the first event).
    """
    dpf = validate_duration_per_frame(duration_per_frame)
    n_frames = int(num_frames)
    if n_frames < 0:
        raise ValueError(f"num_frames must be >= 0, got {num_frames}")
    if not math.isfinite(float(start_sec)):
        raise ValueError(f"start_sec must be finite, got {start_sec}")

    out = np.zeros((n_frames,), dtype=np.int32)
    if n_frames == 0 or not cc64_events:
        return out

    # Timsort is stable, preserving MIDI stream order for simultaneous timestamps
    ordered = sorted(cc64_events, key=lambda item: float(item[0]))
    parsed_vals: List[int] = []
    for _t, raw_v in ordered:
        fv = float(raw_v)
        if not math.isfinite(fv) or abs(fv - round(fv)) > 1e-6:
            raise ValueError(f"CC64 event value must be an integer in [0, 127], got {raw_v!r}")
        iv = int(round(fv))
        if iv < 0 or iv > 127:
            raise ValueError(f"CC64 event value must lie in [0, 127], got {iv}")
        parsed_vals.append(iv)

    event_times = np.around(
        np.asarray([float(t) for t, _v in ordered], dtype=np.float64), decimals=12
    )
    event_vals = np.asarray(parsed_vals, dtype=np.int32)

    frame_centers = np.around(
        float(start_sec) + (np.arange(n_frames, dtype=np.float64) + 0.5) * dpf,
        decimals=12,
    )
    indices = np.searchsorted(event_times, frame_centers, side="right") - 1
    valid = indices >= 0
    if np.any(valid):
        out[valid] = event_vals[indices[valid]]
    return out


def load_midi_cc64_frames(
    midi_path: Path | str,
    num_frames: int,
    duration_per_frame: float = 0.02,
    *,
    start_sec: float = 0.0,
) -> np.ndarray:
    """Parse a MIDI file and center-sample (`(f + 0.5) * duration_per_frame`) its continuous `0..127` CC64 curve."""
    events = parse_midi_cc64_events(midi_path)
    return rasterize_cc64_frames(
        events,
        num_frames=num_frames,
        duration_per_frame=duration_per_frame,
        start_sec=start_sec,
    )


def pedal_events_to_cc64_frames(
    pedals: Sequence[LabelPedalEvent],
    num_frames: int,
    duration_per_frame: float = 0.02,
    *,
    start_sec: float = 0.0,
) -> np.ndarray:
    """Convert interval-based `labels.PedalEvent` annotations (e.g. from CSV datasets) to `(num_frames,)` CC64 ints.

    Evaluates interval coverage `[onset_sec, offset_sec)` at half-frame centers
    ``t_f = start_sec + (f + 0.5) * duration_per_frame`` (matching ``rasterize_cc64_frames``)
    while safely taking the maximum active CC64 value across touching or overlapping intervals.
    """
    dpf = validate_duration_per_frame(duration_per_frame)
    n_frames = int(num_frames)
    if n_frames < 0:
        raise ValueError(f"num_frames must be >= 0, got {num_frames}")
    if not math.isfinite(float(start_sec)):
        raise ValueError(f"start_sec must be finite, got {start_sec}")

    out = np.zeros((n_frames,), dtype=np.int32)
    if n_frames == 0 or not pedals:
        return out

    frame_centers = np.around(
        float(start_sec) + (np.arange(n_frames, dtype=np.float64) + 0.5) * dpf,
        decimals=12,
    )
    for ped in pedals:
        if not (
            math.isfinite(ped.onset_sec)
            and math.isfinite(ped.offset_sec)
            and math.isfinite(ped.value)
        ):
            continue
        if ped.offset_sec < ped.onset_sec:
            continue
        cc_val = int(min(max(int(math.floor(float(ped.value) * 127.0 + 0.5)), 0), 127))
        if cc_val <= 0:
            continue
        p_start = round(float(ped.onset_sec), 12)
        p_end = round(float(ped.offset_sec), 12)
        lo = int(np.searchsorted(frame_centers, p_start, side="left"))
        hi = int(np.searchsorted(frame_centers, p_end, side="left"))
        if lo < hi:
            np.maximum(out[lo:hi], cc_val, out=out[lo:hi])
    return out


def _coerce_cc64_array(cc64_frames: np.ndarray) -> np.ndarray:
    """Validate a 1D CC64 array in `[0, 127]` BEFORE narrowing to `int32` (prevents int64 wraparound)."""
    arr = np.asarray(cc64_frames)
    if arr.ndim != 1:
        raise ValueError(f"cc64_frames must be 1D (T,), got shape {arr.shape}")
    if arr.dtype == np.bool_:
        return np.where(arr, 127, 0).astype(np.int32)
    if np.issubdtype(arr.dtype, np.floating):
        if arr.size > 0 and (
            not np.all(np.isfinite(arr)) or np.any(np.abs(arr - np.round(arr)) > 1e-6)
        ):
            raise ValueError(
                "cc64_frames must contain integer MIDI CC64 values in [0, 127] (or a boolean mask)"
            )
        rounded = np.round(arr)
        if rounded.size > 0 and (float(np.min(rounded)) < 0.0 or float(np.max(rounded)) > 127.0):
            raise ValueError(
                f"cc64_frames values must lie in [0, 127], got range "
                f"[{int(np.min(rounded))}, {int(np.max(rounded))}]"
            )
        return rounded.astype(np.int32)
    if np.issubdtype(arr.dtype, np.integer):
        # Range-check on full-width integer dtype BEFORE narrowing to int32!
        if arr.size > 0:
            min_v = int(np.min(arr))
            max_v = int(np.max(arr))
            if min_v < 0 or max_v > 127:
                raise ValueError(
                    f"cc64_frames values must lie in [0, 127], got range [{min_v}, {max_v}]"
                )
        return arr.astype(np.int32)
    raise ValueError(f"Unsupported cc64_frames dtype: {arr.dtype}")


def _extract_pred_pedal_down(
    pred_pedal: np.ndarray,
    *,
    threshold: float = DEFAULT_PEDAL_FRAME_PROB_THRESHOLD,
) -> np.ndarray:
    if (
        isinstance(threshold, (bool, np.bool_))
        or not math.isfinite(float(threshold))
        or not (0.0 < float(threshold) < 1.0)
    ):
        raise ValueError(f"threshold must be finite and in (0.0, 1.0), got {threshold!r}")
    arr = np.asarray(pred_pedal)
    if arr.ndim == 1:
        if arr.dtype == np.bool_:
            return arr.copy()
        return np.asarray(arr, dtype=np.float32) >= float(threshold)
    if arr.ndim == 2:
        if arr.shape[1] == 3:
            col = arr[:, 2]
        else:
            validated = validate_packed_probs_array(arr)
            col = validated[:, PEDAL_OFFSET + 2]
        return np.asarray(col, dtype=np.float32) >= float(threshold)
    raise ValueError(f"pred_pedal must be 1D or 2D, got shape {arr.shape}")


# ---------------------------------------------------------------------------
# Part 2 (Issue #99): CC64-Bucketed Pedal Frame Error Diagnostics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PedalBucketStats:
    """Error rate and share of total pedal frame errors within a single CC64 range bucket."""

    bucket: str
    frames: int
    frame_share: float
    errors: int
    error_rate: Optional[float]
    share_of_total_errors: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bucket": self.bucket,
            "frames": self.frames,
            "frame_share": self.frame_share,
            "errors": self.errors,
            "error_rate": self.error_rate,
            "share_of_total_errors": self.share_of_total_errors,
        }


@dataclass(frozen=True)
class PedalCC64Diagnostics:
    """Continuous-CC64 sustain-pedal frame error breakdown (Issue #99)."""

    total_frames: int
    total_errors: int
    overall_error_rate: float

    tp_frames: int
    tn_frames: int
    fp_frames: int  # predicted down when CC64 < 64
    fn_frames: int  # predicted up when CC64 >= 64

    false_positive_rate: Optional[float]
    false_negative_rate: Optional[float]
    fp_share_of_errors: float
    fn_share_of_errors: float
    net_bias_rate: float  # (fp_frames - fn_frames) / total_frames

    pedal_frame_precision: Optional[float]
    pedal_frame_recall: Optional[float]
    pedal_frame_f1: Optional[float]

    buckets: Dict[str, PedalBucketStats]

    transition_radius_frames: int
    near_transition_frames: int
    near_transition_errors: int
    near_transition_error_share: float

    max_short_gap_frames: int
    short_pedal_up_gaps: int
    missed_short_pedal_up_gaps: int
    missed_short_pedal_up_gap_rate: Optional[float]

    cc64_source: str = "continuous"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cc64_source": self.cc64_source,
            "total_frames": self.total_frames,
            "total_errors": self.total_errors,
            "overall_error_rate": self.overall_error_rate,
            "tp_frames": self.tp_frames,
            "tn_frames": self.tn_frames,
            "fp_frames": self.fp_frames,
            "fn_frames": self.fn_frames,
            "false_positive_rate": self.false_positive_rate,
            "false_negative_rate": self.false_negative_rate,
            "fp_share_of_errors": self.fp_share_of_errors,
            "fn_share_of_errors": self.fn_share_of_errors,
            "net_bias_rate": self.net_bias_rate,
            "pedal_frame_precision": self.pedal_frame_precision,
            "pedal_frame_recall": self.pedal_frame_recall,
            "pedal_frame_f1": self.pedal_frame_f1,
            "buckets": {k: v.to_dict() for k, v in self.buckets.items()},
            "transition_radius_frames": self.transition_radius_frames,
            "near_transition_frames": self.near_transition_frames,
            "near_transition_errors": self.near_transition_errors,
            "near_transition_error_share": self.near_transition_error_share,
            "max_short_gap_frames": self.max_short_gap_frames,
            "short_pedal_up_gaps": self.short_pedal_up_gaps,
            "missed_short_pedal_up_gaps": self.missed_short_pedal_up_gaps,
            "missed_short_pedal_up_gap_rate": self.missed_short_pedal_up_gap_rate,
        }

    def format_summary(self, prefix: str = "") -> str:
        head = f"{prefix}\n" if prefix else ""
        lines = [
            (
                f"Pedal Frame F1: {_fmt_opt_pct(self.pedal_frame_f1)} "
                f"(P={_fmt_opt_pct(self.pedal_frame_precision)}, R={_fmt_opt_pct(self.pedal_frame_recall)}) | "
                f"Error rate: {100.0 * self.overall_error_rate:.2f}% "
                f"({self.total_errors}/{self.total_frames} frames, source={self.cc64_source})"
            ),
            (
                f"  FP ('down' when CC64<64): {self.fp_frames} ({100.0 * self.fp_share_of_errors:.1f}% of errs, "
                f"FPR={_fmt_opt_pct(self.false_positive_rate)}) | "
                f"FN ('up' when CC64>=64): {self.fn_frames} ({100.0 * self.fn_share_of_errors:.1f}% of errs, "
                f"FNR={_fmt_opt_pct(self.false_negative_rate)}) | "
                f"Net bias (FP-FN)/T: {100.0 * self.net_bias_rate:+.2f}%"
            ),
            (
                f"  Errors within ±{self.transition_radius_frames} frames of CC64>=64 transition: "
                f"{self.near_transition_errors}/{self.total_errors} "
                f"({100.0 * self.near_transition_error_share:.1f}%) | "
                f"Missed short pedal-up gaps (<={self.max_short_gap_frames}f): "
                f"{self.missed_short_pedal_up_gaps}/{self.short_pedal_up_gaps} "
                f"({_fmt_opt_pct(self.missed_short_pedal_up_gap_rate)})"
            ),
            "  CC64 Bucket   Frames (Share)     Errors   Bucket Err%   Share of Errs",
        ]
        for name in CC64_ALL_BUCKET_NAMES:
            b = self.buckets[name]
            label = f"{name} (agg)" if name == "44-83" else name
            lines.append(
                f"    {label:<11} {b.frames:>8} ({100.0 * b.frame_share:>5.1f}%) "
                f"{b.errors:>9}   {_fmt_opt_pct(b.error_rate):>11}   "
                f"{100.0 * b.share_of_total_errors:>11.1f}%"
            )
        return head + "\n".join(lines)


@dataclass(frozen=True)
class AggregatedPedalCC64Diagnostics:
    """Corpus-wide micro-averaged counts and piece-averaged macro summary for Issue #99 CC64 errors."""

    num_pieces: int
    cc64_source: str
    micro: PedalCC64Diagnostics
    macro: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_pieces": self.num_pieces,
            "cc64_source": self.cc64_source,
            "micro": self.micro.to_dict(),
            "macro": self.macro,
        }

    def format_summary(self, prefix: str = "") -> str:
        head = f"{prefix}\n" if prefix else ""
        macro_f1 = self.macro.get("pedal_frame_f1")
        macro_err = self.macro.get("overall_error_rate", 0.0)
        lines = [
            (
                f"Issue #99 Pedal CC64 Diagnostics (N={self.num_pieces} piece(s), source={self.cc64_source} | "
                f"Macro Pedal F1: {_fmt_opt_pct(macro_f1)}, Macro Err: {100.0 * macro_err:.2f}%)"
            ),
            self.micro.format_summary(),
        ]
        return head + "\n".join(lines)


def _count_short_flanked_pedal_up_gaps(
    ref_down: np.ndarray,
    pred_down: np.ndarray,
    max_gap_frames: int,
) -> Tuple[int, int]:
    """Return `(total_short_gaps, missed_short_gaps)` for `CC64 < 64` runs of length `1..max_gap_frames`
    flanked on both sides by `CC64 >= 64`, where a gap is missed iff `pred_down` stays True throughout.
    """
    n = int(ref_down.shape[0])
    if n < 3 or max_gap_frames <= 0:
        return 0, 0

    total_gaps = 0
    missed_gaps = 0
    t = 1
    while t < n - 1:
        if not ref_down[t] and ref_down[t - 1]:
            end = t + 1
            while end < n and not ref_down[end]:
                end += 1
            gap_len = end - t
            if end < n and ref_down[end] and gap_len <= max_gap_frames:
                total_gaps += 1
                if bool(np.all(pred_down[t:end])):
                    missed_gaps += 1
            t = end
        else:
            t += 1
    return total_gaps, missed_gaps


def _build_near_transition_mask(ref_down: np.ndarray, radius_frames: int) -> np.ndarray:
    """Boolean mask of frames within `±radius_frames` of any `ref_down[t] != ref_down[t - 1]` transition."""
    n = int(ref_down.shape[0])
    mask = np.zeros((n,), dtype=bool)
    if n <= 1 or radius_frames < 0:
        return mask
    transitions = np.flatnonzero(ref_down[1:] != ref_down[:-1]) + 1
    if transitions.size == 0:
        return mask
    for idx in transitions:
        lo = max(0, int(idx) - radius_frames)
        hi = min(n, int(idx) + radius_frames + 1)
        mask[lo:hi] = True
    return mask


def _pedal_diagnostics_from_counts(
    *,
    total_frames: int,
    tp_frames: int,
    tn_frames: int,
    fp_frames: int,
    fn_frames: int,
    bucket_counts: Dict[str, Tuple[int, int]],
    transition_radius_frames: int,
    near_transition_frames: int,
    near_transition_errors: int,
    max_short_gap_frames: int,
    short_pedal_up_gaps: int,
    missed_short_pedal_up_gaps: int,
    cc64_source: str = "continuous",
) -> PedalCC64Diagnostics:
    total_errors = int(fp_frames + fn_frames)
    overall_err = float(total_errors / total_frames) if total_frames > 0 else 0.0
    up_frames = int(tn_frames + fp_frames)
    down_frames = int(tp_frames + fn_frames)
    fpr = float(fp_frames / up_frames) if up_frames > 0 else None
    fnr = float(fn_frames / down_frames) if down_frames > 0 else None
    fp_share = float(fp_frames / total_errors) if total_errors > 0 else 0.0
    fn_share = float(fn_frames / total_errors) if total_errors > 0 else 0.0
    net_bias = float((fp_frames - fn_frames) / total_frames) if total_frames > 0 else 0.0

    p_prec, p_rec, p_f1 = _pedal_prf1_from_counts(
        tp=tp_frames,
        fp=fp_frames,
        fn=fn_frames,
    )

    buckets: Dict[str, PedalBucketStats] = {}
    for name in CC64_ALL_BUCKET_NAMES:
        b_frames, b_errors = bucket_counts[name]
        buckets[name] = PedalBucketStats(
            bucket=name,
            frames=int(b_frames),
            frame_share=float(b_frames / total_frames) if total_frames > 0 else 0.0,
            errors=int(b_errors),
            error_rate=float(b_errors / b_frames) if b_frames > 0 else None,
            share_of_total_errors=float(b_errors / total_errors) if total_errors > 0 else 0.0,
        )

    near_err_share = (
        float(near_transition_errors / total_errors) if total_errors > 0 else 0.0
    )
    missed_gap_rate = (
        float(missed_short_pedal_up_gaps / short_pedal_up_gaps)
        if short_pedal_up_gaps > 0
        else None
    )

    return PedalCC64Diagnostics(
        total_frames=int(total_frames),
        total_errors=total_errors,
        overall_error_rate=overall_err,
        tp_frames=int(tp_frames),
        tn_frames=int(tn_frames),
        fp_frames=int(fp_frames),
        fn_frames=int(fn_frames),
        false_positive_rate=fpr,
        false_negative_rate=fnr,
        fp_share_of_errors=fp_share,
        fn_share_of_errors=fn_share,
        net_bias_rate=net_bias,
        pedal_frame_precision=p_prec,
        pedal_frame_recall=p_rec,
        pedal_frame_f1=p_f1,
        buckets=buckets,
        transition_radius_frames=int(transition_radius_frames),
        near_transition_frames=int(near_transition_frames),
        near_transition_errors=int(near_transition_errors),
        near_transition_error_share=near_err_share,
        max_short_gap_frames=int(max_short_gap_frames),
        short_pedal_up_gaps=int(short_pedal_up_gaps),
        missed_short_pedal_up_gaps=int(missed_short_pedal_up_gaps),
        missed_short_pedal_up_gap_rate=missed_gap_rate,
        cc64_source=cc64_source,
    )


def compute_pedal_cc64_diagnostics(
    cc64_frames: np.ndarray,
    pred_pedal: np.ndarray,
    *,
    threshold: float = DEFAULT_PEDAL_FRAME_PROB_THRESHOLD,
    transition_radius_frames: int = DEFAULT_TRANSITION_RADIUS_FRAMES,
    max_short_gap_frames: int = DEFAULT_MAX_SHORT_PEDAL_GAP_FRAMES,
    cc64_source: Optional[str] = None,
    strict_length: bool = True,
) -> PedalCC64Diagnostics:
    """Compute Issue #99 sustain-pedal frame error diagnostics by continuous CC64 range.

    Args:
        cc64_frames: 1D array `(T,)` of MIDI CC64 values in `0..127` (or a boolean mask
            mapped to `{0, 127}` for interval/binary pedal sources).
        pred_pedal: Predicted pedal state — accepts a boolean 1D mask `(T,)`, a float 1D
            `pedal_frame` probability curve `(T,)`, a `(T, 3)` pedal head array, or a
            `(T, 355)` / `(T, 531)` packed probability matrix.
        threshold: Probability threshold for `pedal_frame` when `pred_pedal` is float (default 0.5).
        transition_radius_frames: Frame radius around `CC64 >= 64` transitions (default 3 = ±60 ms).
        max_short_gap_frames: Max length (frames) of a short flanked `CC64 < 64` re-pedal lift (default 6).
        cc64_source: Optional source tag (`"continuous"` or `"intervals"`); defaults to `"intervals"`
            when `cc64_frames` is boolean and `"continuous"` otherwise.
        strict_length: When True (default), require `len(cc64_frames) == len(pred_pedal)`.
    """
    if isinstance(transition_radius_frames, (bool, np.bool_)) or int(transition_radius_frames) < 0:
        raise ValueError(f"transition_radius_frames must be >= 0, got {transition_radius_frames!r}")
    if isinstance(max_short_gap_frames, (bool, np.bool_)) or int(max_short_gap_frames) < 0:
        raise ValueError(f"max_short_gap_frames must be >= 0, got {max_short_gap_frames!r}")

    raw_cc64 = np.asarray(cc64_frames)
    resolved_source = (
        ("intervals" if raw_cc64.dtype == np.bool_ else "continuous")
        if cc64_source is None
        else _validate_cc64_source(cc64_source)
    )

    cc64_all = _coerce_cc64_array(raw_cc64)
    pred_all = _extract_pred_pedal_down(pred_pedal, threshold=threshold)

    if strict_length and int(cc64_all.shape[0]) != int(pred_all.shape[0]):
        raise ValueError(
            f"cc64_frames length ({cc64_all.shape[0]}) != pred_pedal frame length ({pred_all.shape[0]})"
        )

    n = min(int(cc64_all.shape[0]), int(pred_all.shape[0]))
    cc64 = cc64_all[:n]
    pred_down = pred_all[:n]
    ref_down = cc64 >= SUSTAIN_CC64_THRESHOLD
    err = pred_down != ref_down

    tp = int(np.sum(pred_down & ref_down))
    tn = int(np.sum((~pred_down) & (~ref_down)))
    fp = int(np.sum(pred_down & (~ref_down)))
    fn = int(np.sum((~pred_down) & ref_down))

    bucket_counts: Dict[str, Tuple[int, int]] = {}
    for name, lo, hi in CC64_ALL_BUCKETS:
        in_bucket = (cc64 >= lo) & (cc64 <= hi)
        b_frames = int(np.sum(in_bucket))
        b_errors = int(np.sum(err & in_bucket))
        bucket_counts[name] = (b_frames, b_errors)

    radius = int(transition_radius_frames)
    near_mask = _build_near_transition_mask(ref_down, radius)
    near_frames = int(np.sum(near_mask))
    near_errors = int(np.sum(err & near_mask))

    max_gap = int(max_short_gap_frames)
    short_gaps, missed_gaps = _count_short_flanked_pedal_up_gaps(ref_down, pred_down, max_gap)

    return _pedal_diagnostics_from_counts(
        total_frames=n,
        tp_frames=tp,
        tn_frames=tn,
        fp_frames=fp,
        fn_frames=fn,
        bucket_counts=bucket_counts,
        transition_radius_frames=radius,
        near_transition_frames=near_frames,
        near_transition_errors=near_errors,
        max_short_gap_frames=max_gap,
        short_pedal_up_gaps=short_gaps,
        missed_short_pedal_up_gaps=missed_gaps,
        cc64_source=resolved_source,
    )


def aggregate_pedal_cc64_diagnostics(
    items: Sequence[PedalCC64Diagnostics],
) -> AggregatedPedalCC64Diagnostics:
    """Aggregate `PedalCC64Diagnostics` across pieces into exact micro counts + piece-level macro means."""
    radius = items[0].transition_radius_frames if items else DEFAULT_TRANSITION_RADIUS_FRAMES
    max_gap = items[0].max_short_gap_frames if items else DEFAULT_MAX_SHORT_PEDAL_GAP_FRAMES

    sources = {x.cc64_source for x in items}
    if not sources:
        agg_source = "continuous"
    elif len(sources) == 1:
        agg_source = next(iter(sources))
    else:
        agg_source = "mixed"

    bucket_totals: Dict[str, Tuple[int, int]] = {name: (0, 0) for name in CC64_ALL_BUCKET_NAMES}
    for item in items:
        for name in CC64_ALL_BUCKET_NAMES:
            prev_f, prev_e = bucket_totals[name]
            b = item.buckets[name]
            bucket_totals[name] = (prev_f + b.frames, prev_e + b.errors)

    micro = _pedal_diagnostics_from_counts(
        total_frames=sum(x.total_frames for x in items),
        tp_frames=sum(x.tp_frames for x in items),
        tn_frames=sum(x.tn_frames for x in items),
        fp_frames=sum(x.fp_frames for x in items),
        fn_frames=sum(x.fn_frames for x in items),
        bucket_counts=bucket_totals,
        transition_radius_frames=radius,
        near_transition_frames=sum(x.near_transition_frames for x in items),
        near_transition_errors=sum(x.near_transition_errors for x in items),
        max_short_gap_frames=max_gap,
        short_pedal_up_gaps=sum(x.short_pedal_up_gaps for x in items),
        missed_short_pedal_up_gaps=sum(x.missed_short_pedal_up_gaps for x in items),
        cc64_source=agg_source if agg_source in VALID_CC64_SOURCES else "continuous",
    )

    if not items:
        macro: Dict[str, Any] = {
            "overall_error_rate": 0.0,
            "pieces_with_defined_pedal_f1": 0,
            "pedal_frame_precision": None,
            "pedal_frame_recall": None,
            "pedal_frame_f1": None,
            "false_positive_rate": None,
            "false_negative_rate": None,
            "net_bias_rate": 0.0,
            "near_transition_error_share": 0.0,
            "missed_short_pedal_up_gap_rate": None,
            "bucket_error_rates": {name: None for name in CC64_ALL_BUCKET_NAMES},
        }
    else:
        non_empty = [x for x in items if x.total_frames > 0]
        with_errors = [x for x in items if x.total_errors > 0]
        macro = {
            "overall_error_rate": (
                float(np.mean([x.overall_error_rate for x in non_empty])) if non_empty else 0.0
            ),
            "pieces_with_defined_pedal_f1": sum(
                1 for x in items if x.pedal_frame_f1 is not None
            ),
            "pedal_frame_precision": _mean_non_none([x.pedal_frame_precision for x in items]),
            "pedal_frame_recall": _mean_non_none([x.pedal_frame_recall for x in items]),
            "pedal_frame_f1": _mean_non_none([x.pedal_frame_f1 for x in items]),
            "false_positive_rate": _mean_non_none([x.false_positive_rate for x in items]),
            "false_negative_rate": _mean_non_none([x.false_negative_rate for x in items]),
            "net_bias_rate": (
                float(np.mean([x.net_bias_rate for x in non_empty])) if non_empty else 0.0
            ),
            "near_transition_error_share": (
                float(np.mean([x.near_transition_error_share for x in with_errors]))
                if with_errors
                else 0.0
            ),
            "missed_short_pedal_up_gap_rate": _mean_non_none(
                [x.missed_short_pedal_up_gap_rate for x in items]
            ),
            "bucket_error_rates": {
                name: _mean_non_none([x.buckets[name].error_rate for x in items])
                for name in CC64_ALL_BUCKET_NAMES
            },
        }

    return AggregatedPedalCC64Diagnostics(
        num_pieces=len(items),
        cc64_source=agg_source,
        micro=micro,
        macro=macro,
    )


# ---------------------------------------------------------------------------
# Part 3 (Issue #99): 4-Row Onset+Offset F1 Oracle Table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OffsetOracleRow:
    """Single row of the Issue #99 4-row onset+offset F1 oracle table."""

    key: str
    label: str
    metrics: TranscriptionMetrics
    delta_onset_offset_f1: float
    ref_notes: int
    est_notes: int
    onset_matches: int
    onset_offset_matches: int

    @property
    def onset_f1(self) -> float:
        return self.metrics.note_onset_f1

    @property
    def onset_offset_f1(self) -> float:
        return self.metrics.note_onset_offset_f1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "onset_f1": self.metrics.note_onset_f1,
            "onset_offset_precision": self.metrics.note_onset_offset_precision,
            "onset_offset_recall": self.metrics.note_onset_offset_recall,
            "onset_offset_f1": self.metrics.note_onset_offset_f1,
            "delta_onset_offset_f1": self.delta_onset_offset_f1,
            "frame_f1": self.metrics.frame_f1,
            "ref_notes": self.ref_notes,
            "est_notes": self.est_notes,
            "onset_matches": self.onset_matches,
            "onset_offset_matches": self.onset_offset_matches,
            "metrics": self.metrics.to_dict(),
        }


@dataclass(frozen=True)
class OffsetOracleDiagnostics:
    """4-row onset+offset F1 oracle comparison for a single piece (Issue #99)."""

    rows: Dict[str, Optional[OffsetOracleRow]]
    has_key_release_head: bool

    @property
    def has_all_four_rows(self) -> bool:
        return all(self.rows.get(k) is not None for k, _lbl in OFFSET_ORACLE_ROW_SPECS)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "has_key_release_head": self.has_key_release_head,
            "has_all_four_rows": self.has_all_four_rows,
            "rows": {
                k: (None if row is None else row.to_dict()) for k, row in self.rows.items()
            },
        }

    def format_summary(self, prefix: str = "") -> str:
        head = f"{prefix}\n" if prefix else ""
        lines = [
            "  Row  Oracle Configuration                     Onset F1   Onset+Offset F1   Delta OO F1   Frame F1"
        ]
        for idx, (key, label) in enumerate(OFFSET_ORACLE_ROW_SPECS, start=1):
            row = self.rows.get(key)
            if row is None:
                lines.append(f"   {idx}.  {label:<39}       N/A               N/A           N/A        N/A")
            else:
                lines.append(
                    f"   {idx}.  {label:<39}  {100.0 * row.onset_f1:>7.2f}%          "
                    f"{100.0 * row.onset_offset_f1:>7.2f}%      {100.0 * row.delta_onset_offset_f1:>+7.2f}%   "
                    f"{100.0 * row.metrics.frame_f1:>7.2f}%"
                )
        return head + "\n".join(lines)


@dataclass(frozen=True)
class AggregatedOffsetOracleDiagnostics:
    """Multi-piece macro (standard mir_eval piece average) & micro 4-row offset oracle summary."""

    num_pieces: int
    has_all_four_rows: bool
    macro_rows: Dict[str, Optional[Dict[str, Any]]]
    micro_rows: Dict[str, Optional[Dict[str, Any]]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_pieces": self.num_pieces,
            "has_all_four_rows": self.has_all_four_rows,
            "macro_rows": self.macro_rows,
            "micro_rows": self.micro_rows,
        }

    def format_summary(self, prefix: str = "") -> str:
        head = f"{prefix}\n" if prefix else ""
        lines = [
            f"Issue #99 4-Row Onset+Offset F1 Oracle Table (N={self.num_pieces} piece(s))",
            "  Row  Oracle Configuration                     Macro Onset F1   Macro OO F1   Delta OO   Micro OO F1   Coverage",
        ]
        for idx, (key, label) in enumerate(OFFSET_ORACLE_ROW_SPECS, start=1):
            m_row = self.macro_rows.get(key)
            u_row = self.micro_rows.get(key)
            if m_row is None or u_row is None:
                lines.append(
                    f"   {idx}.  {label:<39}             N/A           N/A        N/A           N/A        0/{self.num_pieces}"
                )
            else:
                lines.append(
                    f"   {idx}.  {label:<39}        {100.0 * m_row['onset_f1']:>7.2f}%      "
                    f"{100.0 * m_row['onset_offset_f1']:>7.2f}%   "
                    f"{100.0 * m_row['delta_onset_offset_f1']:>+7.2f}%      "
                    f"{100.0 * u_row['onset_offset_f1']:>7.2f}%   "
                    f"{m_row['num_pieces']:>4}/{m_row['total_pieces']:<4}"
                )
        return head + "\n".join(lines)


def _cc64_frames_to_pedal_events(
    cc64_frames: np.ndarray,
    duration_per_frame: float,
) -> List[LabelPedalEvent]:
    """Derive exact contiguous `[start * dpf, end * dpf]` `PedalEvent` intervals from a 1D CC64/bool array."""
    cc64 = _coerce_cc64_array(cc64_frames)
    down = cc64 >= SUSTAIN_CC64_THRESHOLD
    n = int(down.shape[0])
    events: List[LabelPedalEvent] = []
    t = 0
    while t < n:
        if down[t]:
            end = t + 1
            while end < n and down[end]:
                end += 1
            events.append(
                LabelPedalEvent(
                    onset_sec=float(t) * duration_per_frame,
                    offset_sec=float(end) * duration_per_frame,
                    value=1.0,
                )
            )
            t = end
        else:
            t += 1
    return events


def _resolve_oracle_true_pedal_events(
    true_pedal: Optional[np.ndarray | Sequence[LabelPedalEvent]],
    true_pedal_events: Optional[Sequence[LabelPedalEvent]],
    *,
    num_frames: int,
    duration_per_frame: float,
    strict_length: bool,
) -> Sequence[LabelPedalEvent]:
    """Resolve exact continuous-time `PedalEvent` intervals for Rows 2 & 4 (`labels.sustain_extend_notes`),
    also validating `true_pedal` frame length when a 1D CC64/bool frame timeline is provided.
    """
    is_pedal_event_seq = (
        isinstance(true_pedal, (list, tuple))
        and not isinstance(true_pedal, np.ndarray)
        and all(isinstance(p, LabelPedalEvent) for p in true_pedal)
    )
    if true_pedal is not None and not is_pedal_event_seq:
        cc64_arr = _coerce_cc64_array(np.asarray(true_pedal))
        if strict_length and int(cc64_arr.shape[0]) != int(num_frames):
            raise ValueError(
                f"true_pedal length ({cc64_arr.shape[0]}) != stitched_probs_np frame length ({num_frames})"
            )
        if true_pedal_events is None:
            return _cc64_frames_to_pedal_events(cc64_arr[:num_frames], duration_per_frame)

    if true_pedal_events is not None:
        return true_pedal_events
    if is_pedal_event_seq:
        return true_pedal  # type: ignore[return-value]
    raise ValueError(
        "compute_offset_oracle_diagnostics requires true_pedal (1D CC64/bool frames or PedalEvent sequence) "
        "or true_pedal_events"
    )


def _match_counts_for_est_notes(
    ref_notes: NoteList,
    est_notes: NoteList,
    *,
    onset_tolerance: float,
    pitch_tolerance: float,
    offset_ratio: float,
    offset_min_tolerance: float,
) -> Tuple[int, int, int, int]:
    n_ref = len(ref_notes)
    n_est = len(est_notes)
    if n_ref > 0 and n_est > 0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            onset_matching = mir_eval.transcription.match_notes(
                ref_notes.intervals,
                ref_notes.pitches_hz,
                est_notes.intervals,
                est_notes.pitches_hz,
                onset_tolerance=onset_tolerance,
                pitch_tolerance=pitch_tolerance,
                offset_ratio=None,
            )
            oo_matching = mir_eval.transcription.match_notes(
                ref_notes.intervals,
                ref_notes.pitches_hz,
                est_notes.intervals,
                est_notes.pitches_hz,
                onset_tolerance=onset_tolerance,
                pitch_tolerance=pitch_tolerance,
                offset_ratio=offset_ratio,
                offset_min_tolerance=offset_min_tolerance,
            )
        return n_ref, n_est, len(onset_matching), len(oo_matching)
    return n_ref, n_est, 0, 0


def _score_est_notes_for_oracle(
    est_notes: NoteList,
    num_frames: int,
    duration_per_frame: float,
    ref_notes: NoteList,
    ref_roll: np.ndarray,
    *,
    onset_tolerance: float,
    pitch_tolerance: float,
    offset_ratio: float,
    offset_min_tolerance: float,
    precomputed_metrics: Optional[TranscriptionMetrics] = None,
) -> Tuple[TranscriptionMetrics, int, int, int, int]:
    if precomputed_metrics is not None:
        metrics = precomputed_metrics
    else:
        est_roll = notes_to_frame_roll(est_notes, frame_hop=duration_per_frame, num_frames=num_frames)
        tp = float(np.sum(est_roll & ref_roll))
        fp = float(np.sum(est_roll & ~ref_roll))
        fn = float(np.sum(~est_roll & ref_roll))
        denom = tp + fp + fn
        hit_rate = 1.0 if denom == 0.0 else float(tp / denom)
        metrics = evaluate_notes(
            ref_notes,
            est_notes,
            ref_frames=ref_roll,
            est_frames=est_roll,
            frame_hop=duration_per_frame,
            onset_tolerance=onset_tolerance,
            pitch_tolerance=pitch_tolerance,
            offset_ratio=offset_ratio,
            offset_min_tolerance=offset_min_tolerance,
            hit_rate=hit_rate,
        )

    n_ref, n_est, onset_tp, oo_tp = _match_counts_for_est_notes(
        ref_notes,
        est_notes,
        onset_tolerance=onset_tolerance,
        pitch_tolerance=pitch_tolerance,
        offset_ratio=offset_ratio,
        offset_min_tolerance=offset_min_tolerance,
    )
    return metrics, n_ref, n_est, onset_tp, oo_tp


def build_key_release_pedal_extend_config(
    base_decode_config: DecodeConfig = DecodeConfig(),
) -> DecodeConfig:
    """Build the calibrated `key_offset`/`key_frame` decode config matching `base_decode_config`'s pedal extension."""
    base = validate_decode_config(base_decode_config)
    if base.pedal_extend_threshold is None:
        raise ValueError(
            "build_key_release_pedal_extend_config requires base_decode_config.pedal_extend_threshold "
            "to be set (got None; sustain extension is disabled)"
        )
    return validate_decode_config(
        DecodeConfig(
            onset_threshold=base.onset_threshold,
            offset_threshold=FINGER_RELEASE_DECODE_CONFIG.offset_threshold,
            frame_threshold=FINGER_RELEASE_DECODE_CONFIG.frame_threshold,
            pedal_onset_threshold=base.pedal_onset_threshold,
            pedal_offset_threshold=base.pedal_offset_threshold,
            pedal_frame_threshold=base.pedal_frame_threshold,
            min_gap_frames=FINGER_RELEASE_DECODE_CONFIG.min_gap_frames,
            velocity_readout=base.velocity_readout,
            pedal_extend_threshold=base.pedal_extend_threshold,
            offset_confirm_frame_threshold=FINGER_RELEASE_DECODE_CONFIG.offset_confirm_frame_threshold,
            offset_confirm_frames=FINGER_RELEASE_DECODE_CONFIG.offset_confirm_frames,
        )
    )


def compute_offset_oracle_diagnostics(
    stitched_probs_np: np.ndarray,
    duration_per_frame: float,
    ref_notes: NoteList,
    true_pedal: Optional[np.ndarray | Sequence[LabelPedalEvent]] = None,
    *,
    true_pedal_events: Optional[Sequence[LabelPedalEvent]] = None,
    decode_config: Optional[DecodeConfig] = None,
    key_release_decode_config: Optional[DecodeConfig] = None,
    decoder: str = "python",
    include_velocity: bool = False,
    onset_tolerance: float = DEFAULT_ONSET_TOLERANCE,
    pitch_tolerance: float = DEFAULT_PITCH_TOLERANCE,
    offset_ratio: float = DEFAULT_OFFSET_RATIO,
    offset_min_tolerance: float = DEFAULT_OFFSET_MIN_TOLERANCE,
    strict_length: bool = True,
    precomputed_row1: Optional[Tuple[TranscriptionMetrics, NoteList]] = None,
    precomputed_ref_roll: Optional[np.ndarray] = None,
) -> OffsetOracleDiagnostics:
    """Compute the Issue #99 4-row Onset+Offset F1 oracle table without mutating input arrays.

    Rows:
      1. `main_pred_pedal`: Main offset/frame heads decoded with predicted pedal (exact standard decode).
      2. `main_true_pedal`: Main offset/frame heads decoded un-extended (`pedal_extend_threshold=None`)
         and extended via exact `labels.sustain_extend_notes` with true `PedalEvent` intervals.
      3. `key_release_pred_pedal`: Auxiliary `key_offset`/`key_frame` heads + predicted pedal (requires 531-ch probs).
      4. `key_release_true_pedal`: Auxiliary `key_offset`/`key_frame` heads decoded un-extended and
         extended via exact `labels.sustain_extend_notes` with true `PedalEvent` intervals (requires 531-ch probs).

    Requires `decode_config.pedal_extend_threshold is not None` (sustain-extended evaluation mode).
    """
    dpf = validate_duration_per_frame(duration_per_frame)
    probs = validate_packed_probs_array(stitched_probs_np)

    active_cfg = validate_decode_config(
        decode_config if decode_config is not None else DecodeConfig()
    )
    if active_cfg.pedal_extend_threshold is None:
        raise ValueError(
            "4-row sustain offset oracle requires decode_config.pedal_extend_threshold to be set "
            "(got None; disable oracle when --no-pedal-extend or --no-apply-sustain is active)"
        )

    main_unextended_cfg = replace(active_cfg, pedal_extend_threshold=None)
    kr_pred_pedal_cfg = (
        validate_decode_config(key_release_decode_config)
        if key_release_decode_config is not None
        else build_key_release_pedal_extend_config(active_cfg)
    )
    kr_unextended_cfg = replace(kr_pred_pedal_cfg, pedal_extend_threshold=None)

    num_frames = int(probs.shape[0])
    has_key_release = probs.shape[1] == PACKED_HEAD_WITH_KEY_RELEASE_DIM
    resolved_true_pedals = _resolve_oracle_true_pedal_events(
        true_pedal,
        true_pedal_events,
        num_frames=num_frames,
        duration_per_frame=dpf,
        strict_length=strict_length,
    )
    ref_roll = (
        precomputed_ref_roll
        if precomputed_ref_roll is not None
        else notes_to_frame_roll(ref_notes, frame_hop=dpf, num_frames=num_frames)
    )

    score_kwargs = dict(
        num_frames=num_frames,
        duration_per_frame=dpf,
        ref_notes=ref_notes,
        ref_roll=ref_roll,
        onset_tolerance=onset_tolerance,
        pitch_tolerance=pitch_tolerance,
        offset_ratio=offset_ratio,
        offset_min_tolerance=offset_min_tolerance,
    )

    core_probs = probs[:, :PACKED_HEAD_DIM]

    # Row 1: exact standard decoding (reuses precomputed standard decode when supplied)
    if precomputed_row1 is not None:
        row1_metrics_in, row1_est_notes = precomputed_row1
        m1, ref1, est1, on_tp1, oo_tp1 = _score_est_notes_for_oracle(
            row1_est_notes,
            precomputed_metrics=row1_metrics_in,
            **score_kwargs,
        )
    else:
        dec1 = decode_packed_with_backend(
            core_probs,
            duration_per_frame=dpf,
            config=active_cfg,
            decoder=decoder,
        )
        est_notes1 = factored_notes_to_note_list(dec1.notes, include_velocity=include_velocity)
        m1, ref1, est1, on_tp1, oo_tp1 = _score_est_notes_for_oracle(est_notes1, **score_kwargs)

    base_oo_f1 = m1.note_onset_offset_f1
    row1 = OffsetOracleRow(
        key="main_pred_pedal",
        label=OFFSET_ORACLE_ROW_SPECS[0][1],
        metrics=m1,
        delta_onset_offset_f1=0.0,
        ref_notes=ref1,
        est_notes=est1,
        onset_matches=on_tp1,
        onset_offset_matches=oo_tp1,
    )

    # Row 2: un-extended main head decode + exact ground-truth sustain_extend_notes
    dec2_raw = decode_packed_with_backend(
        core_probs,
        duration_per_frame=dpf,
        config=main_unextended_cfg,
        decoder=decoder,
    )
    notes2_ext = sustain_extend_notes(dec2_raw.notes, resolved_true_pedals)
    est_notes2 = factored_notes_to_note_list(notes2_ext, include_velocity=include_velocity)
    m2, ref2, est2, on_tp2, oo_tp2 = _score_est_notes_for_oracle(est_notes2, **score_kwargs)
    row2 = OffsetOracleRow(
        key="main_true_pedal",
        label=OFFSET_ORACLE_ROW_SPECS[1][1],
        metrics=m2,
        delta_onset_offset_f1=float(m2.note_onset_offset_f1 - base_oo_f1),
        ref_notes=ref2,
        est_notes=est2,
        onset_matches=on_tp2,
        onset_offset_matches=oo_tp2,
    )

    row3: Optional[OffsetOracleRow] = None
    row4: Optional[OffsetOracleRow] = None
    if has_key_release:
        # Fresh remapped 355-ch array (key_offset + key_frame + predicted pedal); never mutates probs
        probs_kr = build_finger_release_packed_probs(probs)

        # Row 3: key-release head + predicted pedal (via decoder's predicted-pedal extension)
        dec3 = decode_packed_with_backend(
            probs_kr,
            duration_per_frame=dpf,
            config=kr_pred_pedal_cfg,
            decoder=decoder,
        )
        est_notes3 = factored_notes_to_note_list(dec3.notes, include_velocity=include_velocity)
        m3, ref3, est3, on_tp3, oo_tp3 = _score_est_notes_for_oracle(est_notes3, **score_kwargs)
        row3 = OffsetOracleRow(
            key="key_release_pred_pedal",
            label=OFFSET_ORACLE_ROW_SPECS[2][1],
            metrics=m3,
            delta_onset_offset_f1=float(m3.note_onset_offset_f1 - base_oo_f1),
            ref_notes=ref3,
            est_notes=est3,
            onset_matches=on_tp3,
            onset_offset_matches=oo_tp3,
        )

        # Row 4: un-extended key-release head decode + exact ground-truth sustain_extend_notes
        dec4_raw = decode_packed_with_backend(
            probs_kr,
            duration_per_frame=dpf,
            config=kr_unextended_cfg,
            decoder=decoder,
        )
        notes4_ext = sustain_extend_notes(dec4_raw.notes, resolved_true_pedals)
        est_notes4 = factored_notes_to_note_list(notes4_ext, include_velocity=include_velocity)
        m4, ref4, est4, on_tp4, oo_tp4 = _score_est_notes_for_oracle(est_notes4, **score_kwargs)
        row4 = OffsetOracleRow(
            key="key_release_true_pedal",
            label=OFFSET_ORACLE_ROW_SPECS[3][1],
            metrics=m4,
            delta_onset_offset_f1=float(m4.note_onset_offset_f1 - base_oo_f1),
            ref_notes=ref4,
            est_notes=est4,
            onset_matches=on_tp4,
            onset_offset_matches=oo_tp4,
        )

    return OffsetOracleDiagnostics(
        rows={
            "main_pred_pedal": row1,
            "main_true_pedal": row2,
            "key_release_pred_pedal": row3,
            "key_release_true_pedal": row4,
        },
        has_key_release_head=has_key_release,
    )


def aggregate_offset_oracle_diagnostics(
    items: Sequence[OffsetOracleDiagnostics],
) -> AggregatedOffsetOracleDiagnostics:
    """Aggregate 4-row offset oracle diagnostics across multiple pieces (macro & micro).

    Computes each row's `delta_onset_offset_f1` against Row 1 (`main_pred_pedal`) restricted to
    the **exact same piece subset** where that row is present, reports `piece_coverage`, and sets
    `has_all_four_rows = True` only when `items` is non-empty and every piece has all 4 rows.
    """
    total_pieces = len(items)
    macro_rows: Dict[str, Optional[Dict[str, Any]]] = {}
    micro_rows: Dict[str, Optional[Dict[str, Any]]] = {}

    for key, label in OFFSET_ORACLE_ROW_SPECS:
        paired = [
            (x.rows["main_pred_pedal"], x.rows[key])
            for x in items
            if x.rows.get(key) is not None and x.rows.get("main_pred_pedal") is not None
        ]
        if not paired:
            macro_rows[key] = None
            micro_rows[key] = None
            continue

        bases = [b for b, _r in paired if b is not None]
        present = [r for _b, r in paired if r is not None]
        covered = len(present)
        coverage = float(covered / total_pieces) if total_pieces > 0 else 0.0

        agg_m = aggregate_metrics([r.metrics for r in present])
        subset_base_m = aggregate_metrics([b.metrics for b in bases])

        total_ref = sum(r.ref_notes for r in present)
        total_est = sum(r.est_notes for r in present)
        total_on_tp = sum(r.onset_matches for r in present)
        total_oo_tp = sum(r.onset_offset_matches for r in present)
        u_on_p, u_on_r, u_on_f1 = _prf1_from_counts(total_on_tp, total_est, total_ref)
        u_oo_p, u_oo_r, u_oo_f1 = _prf1_from_counts(total_oo_tp, total_est, total_ref)

        base_ref = sum(b.ref_notes for b in bases)
        base_est = sum(b.est_notes for b in bases)
        base_oo_tp = sum(b.onset_offset_matches for b in bases)
        _bp, _br, subset_base_micro_oo = _prf1_from_counts(base_oo_tp, base_est, base_ref)

        macro_delta = (
            0.0
            if key == "main_pred_pedal"
            else float(agg_m.note_onset_offset_f1 - subset_base_m.note_onset_offset_f1)
        )
        micro_delta = (
            0.0 if key == "main_pred_pedal" else float(u_oo_f1 - subset_base_micro_oo)
        )

        macro_rows[key] = {
            "key": key,
            "label": label,
            "num_pieces": covered,
            "total_pieces": total_pieces,
            "piece_coverage": coverage,
            "onset_f1": agg_m.note_onset_f1,
            "onset_offset_precision": agg_m.note_onset_offset_precision,
            "onset_offset_recall": agg_m.note_onset_offset_recall,
            "onset_offset_f1": agg_m.note_onset_offset_f1,
            "baseline_subset_onset_offset_f1": subset_base_m.note_onset_offset_f1,
            "delta_onset_offset_f1": macro_delta,
            "frame_f1": agg_m.frame_f1,
            "metrics": agg_m.to_dict(),
        }
        micro_rows[key] = {
            "key": key,
            "label": label,
            "num_pieces": covered,
            "total_pieces": total_pieces,
            "piece_coverage": coverage,
            "ref_notes": total_ref,
            "est_notes": total_est,
            "onset_matches": total_on_tp,
            "onset_offset_matches": total_oo_tp,
            "onset_precision": u_on_p,
            "onset_recall": u_on_r,
            "onset_f1": u_on_f1,
            "onset_offset_precision": u_oo_p,
            "onset_offset_recall": u_oo_r,
            "onset_offset_f1": u_oo_f1,
            "baseline_subset_onset_offset_f1": subset_base_micro_oo,
            "delta_onset_offset_f1": micro_delta,
        }

    has_all_four = bool(items) and all(x.has_all_four_rows for x in items)
    return AggregatedOffsetOracleDiagnostics(
        num_pieces=total_pieces,
        has_all_four_rows=has_all_four,
        macro_rows=macro_rows,
        micro_rows=micro_rows,
    )


# ---------------------------------------------------------------------------
# Part 4 (Issue #98): Masked Soft-Note Onset Recall Diagnostics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RecallBucketStats:
    """Reference note count, matched count, missed count, and onset recall for a subset."""

    total: int
    matched: int
    missed: int
    recall: Optional[float]

    @classmethod
    def from_counts(cls, total: int, matched: int) -> "RecallBucketStats":
        t = int(total)
        m = int(matched)
        return cls(
            total=t,
            matched=m,
            missed=t - m,
            recall=(float(m / t) if t > 0 else None),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total": self.total,
            "matched": self.matched,
            "missed": self.missed,
            "recall": self.recall,
        }


@dataclass(frozen=True)
class MaskedSoftNoteDiagnostics:
    """Issue #98 masked soft-note & overtone-masked soft-note onset recall breakdown."""

    total_ref_notes: int
    total_est_notes: int
    matched_onsets: int
    missed_onsets: int
    false_positive_onsets: int

    onset_precision: float
    onset_recall: float
    onset_f1: float

    masked_soft_note_count: int
    masked_soft_matched_count: int
    masked_soft_missed_count: int
    masked_soft_share_of_notes: float
    masked_soft_share_of_missed_onsets: float
    masked_soft_recall: Optional[float]

    velocity_context_breakdown: Dict[str, Dict[str, RecallBucketStats]]

    overtone_masked_note_count: int
    overtone_masked_matched_count: int
    overtone_masked_missed_count: int
    overtone_masked_share_of_notes: float
    overtone_masked_share_of_missed_onsets: float
    overtone_masked_recall: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_ref_notes": self.total_ref_notes,
            "total_est_notes": self.total_est_notes,
            "matched_onsets": self.matched_onsets,
            "missed_onsets": self.missed_onsets,
            "false_positive_onsets": self.false_positive_onsets,
            "onset_precision": self.onset_precision,
            "onset_recall": self.onset_recall,
            "onset_f1": self.onset_f1,
            "masked_soft_note_count": self.masked_soft_note_count,
            "masked_soft_matched_count": self.masked_soft_matched_count,
            "masked_soft_missed_count": self.masked_soft_missed_count,
            "masked_soft_share_of_notes": self.masked_soft_share_of_notes,
            "masked_soft_share_of_missed_onsets": self.masked_soft_share_of_missed_onsets,
            "masked_soft_recall": self.masked_soft_recall,
            "velocity_context_breakdown": {
                v_bin: {ctx: stats.to_dict() for ctx, stats in ctx_map.items()}
                for v_bin, ctx_map in self.velocity_context_breakdown.items()
            },
            "overtone_masked_note_count": self.overtone_masked_note_count,
            "overtone_masked_matched_count": self.overtone_masked_matched_count,
            "overtone_masked_missed_count": self.overtone_masked_missed_count,
            "overtone_masked_share_of_notes": self.overtone_masked_share_of_notes,
            "overtone_masked_share_of_missed_onsets": self.overtone_masked_share_of_missed_onsets,
            "overtone_masked_recall": self.overtone_masked_recall,
        }

    def format_summary(self, prefix: str = "") -> str:
        head = f"{prefix}\n" if prefix else ""
        lines = [
            (
                f"Overall Onset P/R/F1: {100.0 * self.onset_precision:.2f}% / "
                f"{100.0 * self.onset_recall:.2f}% / {100.0 * self.onset_f1:.2f}% "
                f"(ref={self.total_ref_notes}, missed={self.missed_onsets}, fp={self.false_positive_onsets})"
            ),
            (
                f"  Masked soft notes (vel<60, +45 vel within ±100ms): "
                f"{self.masked_soft_note_count} ({100.0 * self.masked_soft_share_of_notes:.2f}% of notes) | "
                f"Recall: {_fmt_opt_pct(self.masked_soft_recall)} | "
                f"Missed: {self.masked_soft_missed_count}/{self.missed_onsets} "
                f"({100.0 * self.masked_soft_share_of_missed_onsets:.1f}% of all missed onsets)"
            ),
            (
                f"  Overtone-masked soft notes (+12/+19/+24/+28/+31 st above active +45 vel note): "
                f"{self.overtone_masked_note_count} ({100.0 * self.overtone_masked_share_of_notes:.2f}% of notes) | "
                f"Recall: {_fmt_opt_pct(self.overtone_masked_recall)} | "
                f"Missed: {self.overtone_masked_missed_count}/{self.missed_onsets} "
                f"({100.0 * self.overtone_masked_share_of_missed_onsets:.1f}% of missed)"
            ),
            "  Vel Bin   (a) <=100ms (+45v)       (b) 0.1-2.5s (+45v)      (c) None <=2.5s",
        ]
        for v_bin in SOFT_VELOCITY_BIN_NAMES:
            row_map = self.velocity_context_breakdown[v_bin]
            cells = []
            for ctx in LOUDNESS_CONTEXT_BUCKETS:
                st = row_map[ctx]
                cells.append(f"{_fmt_opt_pct(st.recall):>7} ({st.matched:>4}/{st.total:<4})")
            lines.append(f"    {v_bin:<7}   " + "    ".join(cells))
        return head + "\n".join(lines)


@dataclass(frozen=True)
class AggregatedMaskedSoftNoteDiagnostics:
    """Multi-piece micro-averaged counts and piece-averaged macro summary for Issue #98."""

    num_pieces: int
    micro: MaskedSoftNoteDiagnostics
    macro: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_pieces": self.num_pieces,
            "micro": self.micro.to_dict(),
            "macro": self.macro,
        }

    def format_summary(self, prefix: str = "") -> str:
        head = f"{prefix}\n" if prefix else ""
        macro_f1 = self.macro.get("onset_f1", 0.0)
        macro_masked_rec = self.macro.get("masked_soft_recall")
        lines = [
            (
                f"Issue #98 Masked Soft-Note Onset Recall Diagnostics (N={self.num_pieces} piece(s) | "
                f"Macro Onset F1: {100.0 * macro_f1:.2f}%, "
                f"Macro Masked Recall: {_fmt_opt_pct(macro_masked_rec)})"
            ),
            self.micro.format_summary(),
        ]
        return head + "\n".join(lines)


def _masked_diagnostics_from_counts(
    *,
    total_ref: int,
    total_est: int,
    matched_onsets: int,
    masked_total: int,
    masked_matched: int,
    cell_counts: Dict[str, Dict[str, Tuple[int, int]]],
    overtone_total: int,
    overtone_matched: int,
) -> MaskedSoftNoteDiagnostics:
    missed_onsets = int(total_ref - matched_onsets)
    fp_onsets = int(total_est - matched_onsets)
    on_p, on_r, on_f1 = _prf1_from_counts(matched_onsets, total_est, total_ref)

    masked_missed = int(masked_total - masked_matched)
    masked_share_notes = float(masked_total / total_ref) if total_ref > 0 else 0.0
    masked_share_missed = float(masked_missed / missed_onsets) if missed_onsets > 0 else 0.0
    masked_rec = float(masked_matched / masked_total) if masked_total > 0 else None

    breakdown: Dict[str, Dict[str, RecallBucketStats]] = {}
    for v_bin in SOFT_VELOCITY_BIN_NAMES:
        breakdown[v_bin] = {}
        for ctx in LOUDNESS_CONTEXT_BUCKETS:
            c_tot, c_hit = cell_counts[v_bin][ctx]
            breakdown[v_bin][ctx] = RecallBucketStats.from_counts(c_tot, c_hit)

    overtone_missed = int(overtone_total - overtone_matched)
    overtone_share_notes = float(overtone_total / total_ref) if total_ref > 0 else 0.0
    overtone_share_missed = (
        float(overtone_missed / missed_onsets) if missed_onsets > 0 else 0.0
    )
    overtone_rec = float(overtone_matched / overtone_total) if overtone_total > 0 else None

    return MaskedSoftNoteDiagnostics(
        total_ref_notes=int(total_ref),
        total_est_notes=int(total_est),
        matched_onsets=int(matched_onsets),
        missed_onsets=missed_onsets,
        false_positive_onsets=fp_onsets,
        onset_precision=on_p,
        onset_recall=on_r,
        onset_f1=on_f1,
        masked_soft_note_count=int(masked_total),
        masked_soft_matched_count=int(masked_matched),
        masked_soft_missed_count=masked_missed,
        masked_soft_share_of_notes=masked_share_notes,
        masked_soft_share_of_missed_onsets=masked_share_missed,
        masked_soft_recall=masked_rec,
        velocity_context_breakdown=breakdown,
        overtone_masked_note_count=int(overtone_total),
        overtone_masked_matched_count=int(overtone_matched),
        overtone_masked_missed_count=overtone_missed,
        overtone_masked_share_of_notes=overtone_share_notes,
        overtone_masked_share_of_missed_onsets=overtone_share_missed,
        overtone_masked_recall=overtone_rec,
    )


def compute_masked_soft_note_diagnostics(
    ref_notes: NoteList,
    est_notes: NoteList,
    *,
    onset_tolerance: float = DEFAULT_ONSET_TOLERANCE,
    pitch_tolerance: float = DEFAULT_PITCH_TOLERANCE,
    soft_velocity_max: float = SOFT_VELOCITY_MAX,
    masker_velocity_delta: float = MASKER_VELOCITY_DELTA,
    simultaneous_window_sec: float = SIMULTANEOUS_MASK_WINDOW_SEC,
    nearby_window_sec: float = NEARBY_MASK_WINDOW_SEC,
    overtone_semitones: Sequence[int] = OVERTONE_PARTIAL_SEMITONES,
) -> MaskedSoftNoteDiagnostics:
    """Compute Issue #98 masked soft-note & overtone-masked soft-note onset recall diagnostics.

    Uses ``mir_eval.transcription.match_notes(..., offset_ratio=None)`` so overall onset P/R/F1
    and per-note onset hit assignments match ``evaluate_notes`` bit-for-bit, and quantizes reference
    velocities to integer MIDI values in `[0, 127]` via ``np.rint`` so normalized 6-decimal CSV
    velocities (`v_norm * 127.0`) never misclassify across bin or `+45` thresholds.
    """
    n_ref = len(ref_notes)
    n_est = len(est_notes)
    if n_ref > 0 and ref_notes.velocities is None:
        raise ValueError(
            "ref_notes.velocities (MIDI 0..127) is required for masked soft-note diagnostics"
        )

    empty_cells: Dict[str, Dict[str, Tuple[int, int]]] = {
        v_bin: {ctx: (0, 0) for ctx in LOUDNESS_CONTEXT_BUCKETS}
        for v_bin in SOFT_VELOCITY_BIN_NAMES
    }
    if n_ref == 0:
        return _masked_diagnostics_from_counts(
            total_ref=0,
            total_est=n_est,
            matched_onsets=0,
            masked_total=0,
            masked_matched=0,
            cell_counts=empty_cells,
            overtone_total=0,
            overtone_matched=0,
        )

    if n_est > 0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            matching = mir_eval.transcription.match_notes(
                ref_notes.intervals,
                ref_notes.pitches_hz,
                est_notes.intervals,
                est_notes.pitches_hz,
                onset_tolerance=onset_tolerance,
                pitch_tolerance=pitch_tolerance,
                offset_ratio=None,
            )
        matched_ref_indices = {int(ref_idx) for ref_idx, _est_idx in matching}
        matched_count = len(matching)
    else:
        matched_ref_indices = set()
        matched_count = 0

    assert ref_notes.velocities is not None
    raw_vels = np.asarray(ref_notes.velocities, dtype=np.float64)
    # Exact MIDI integer velocity quantization in [0, 127] (handles 6-decimal CSV v_norm * 127.0 cleanly)
    vels = np.clip(np.rint(raw_vels), 0.0, 127.0)
    onsets = np.asarray(ref_notes.intervals[:, 0], dtype=np.float64)
    offsets = np.asarray(ref_notes.intervals[:, 1], dtype=np.float64)
    midi_pitches = np.round(hz_to_midi(ref_notes.pitches_hz)).astype(np.int32)

    # Sorted onset index for O(N log N) neighborhood lookup within ±nearby_window_sec
    order = np.argsort(onsets, kind="mergesort")
    sorted_onsets = onsets[order]

    # Pitch-bucketed index for O(1)-pitch overtone masker lookup
    notes_by_pitch: Dict[int, List[int]] = defaultdict(list)
    for idx in range(n_ref):
        notes_by_pitch[int(midi_pitches[idx])].append(idx)

    sim_win = round(float(simultaneous_window_sec), 10)
    near_win = round(float(nearby_window_sec), 10)
    partial_offsets = tuple(int(st) for st in overtone_semitones)

    masked_total = 0
    masked_matched = 0
    overtone_total = 0
    overtone_matched = 0

    cell_totals: Dict[str, Dict[str, List[int]]] = {
        v_bin: {ctx: [0, 0] for ctx in LOUDNESS_CONTEXT_BUCKETS}
        for v_bin in SOFT_VELOCITY_BIN_NAMES
    }

    for i in range(n_ref):
        vel_i = float(vels[i])
        if vel_i >= float(soft_velocity_max):
            continue

        is_hit = 1 if i in matched_ref_indices else 0
        onset_i = float(onsets[i])
        min_loud_vel = vel_i + float(masker_velocity_delta)

        # 1. Find minimum onset distance to any j != i with vel[j] >= vel[i] + 45 within ±nearby_window_sec
        lo = int(np.searchsorted(sorted_onsets, onset_i - near_win - 1e-6, side="left"))
        hi = int(np.searchsorted(sorted_onsets, onset_i + near_win + 1e-6, side="right"))
        min_dt = math.inf
        if lo < hi:
            cand = order[lo:hi]
            valid_mask = (cand != i) & (vels[cand] >= min_loud_vel)
            if np.any(valid_mask):
                dts = np.around(np.abs(onsets[cand[valid_mask]] - onset_i), decimals=10)
                min_dt = float(np.min(dts))

        if min_dt <= sim_win:
            ctx_bucket = "within_100ms"
            masked_total += 1
            masked_matched += is_hit
        elif min_dt <= near_win:
            ctx_bucket = "nearby_0.1_to_2.5s"
        else:
            ctx_bucket = "none_within_2.5s"

        for bin_name, bin_lo, bin_hi in SOFT_VELOCITY_BINS:
            if bin_lo <= vel_i < bin_hi:
                pair = cell_totals[bin_name][ctx_bucket]
                pair[0] += 1
                pair[1] += is_hit
                break

        # 2. Check overtone masking: sitting on +12/+19/+24/+28/+31 semitones above a
        # simultaneously sounding note (onset_j <= onset_i < offset_j) >= +45 vel louder.
        pitch_i = int(midi_pitches[i])
        is_overtone_masked = False
        for semi in partial_offsets:
            fund_pitch = pitch_i - semi
            for j in notes_by_pitch.get(fund_pitch, ()):
                if j == i or float(vels[j]) < min_loud_vel:
                    continue
                if round(float(onsets[j]) - onset_i, 10) <= 0.0 and round(
                    float(offsets[j]) - onset_i, 10
                ) > 0.0:
                    is_overtone_masked = True
                    break
            if is_overtone_masked:
                break

        if is_overtone_masked:
            overtone_total += 1
            overtone_matched += is_hit

    final_cells: Dict[str, Dict[str, Tuple[int, int]]] = {
        v_bin: {
            ctx: (cell_totals[v_bin][ctx][0], cell_totals[v_bin][ctx][1])
            for ctx in LOUDNESS_CONTEXT_BUCKETS
        }
        for v_bin in SOFT_VELOCITY_BIN_NAMES
    }

    return _masked_diagnostics_from_counts(
        total_ref=n_ref,
        total_est=n_est,
        matched_onsets=matched_count,
        masked_total=masked_total,
        masked_matched=masked_matched,
        cell_counts=final_cells,
        overtone_total=overtone_total,
        overtone_matched=overtone_matched,
    )


def aggregate_masked_soft_note_diagnostics(
    items: Sequence[MaskedSoftNoteDiagnostics],
) -> AggregatedMaskedSoftNoteDiagnostics:
    """Aggregate `MaskedSoftNoteDiagnostics` across pieces into exact micro counts + macro summary."""
    cell_sums: Dict[str, Dict[str, Tuple[int, int]]] = {
        v_bin: {ctx: (0, 0) for ctx in LOUDNESS_CONTEXT_BUCKETS}
        for v_bin in SOFT_VELOCITY_BIN_NAMES
    }
    for item in items:
        for v_bin in SOFT_VELOCITY_BIN_NAMES:
            for ctx in LOUDNESS_CONTEXT_BUCKETS:
                prev_t, prev_m = cell_sums[v_bin][ctx]
                st = item.velocity_context_breakdown[v_bin][ctx]
                cell_sums[v_bin][ctx] = (prev_t + st.total, prev_m + st.matched)

    micro = _masked_diagnostics_from_counts(
        total_ref=sum(x.total_ref_notes for x in items),
        total_est=sum(x.total_est_notes for x in items),
        matched_onsets=sum(x.matched_onsets for x in items),
        masked_total=sum(x.masked_soft_note_count for x in items),
        masked_matched=sum(x.masked_soft_matched_count for x in items),
        cell_counts=cell_sums,
        overtone_total=sum(x.overtone_masked_note_count for x in items),
        overtone_matched=sum(x.overtone_masked_matched_count for x in items),
    )

    if not items:
        macro: Dict[str, Any] = {
            "onset_precision": 0.0,
            "onset_recall": 0.0,
            "onset_f1": 0.0,
            "pieces_with_masked_soft_notes": 0,
            "masked_soft_recall": None,
            "masked_soft_share_of_notes": 0.0,
            "masked_soft_share_of_missed_onsets": 0.0,
            "pieces_with_overtone_masked_notes": 0,
            "overtone_masked_recall": None,
            "velocity_context_recall": {
                v_bin: {ctx: None for ctx in LOUDNESS_CONTEXT_BUCKETS}
                for v_bin in SOFT_VELOCITY_BIN_NAMES
            },
        }
    else:
        non_empty_ref = [x for x in items if x.total_ref_notes > 0]
        with_missed = [x for x in items if x.missed_onsets > 0]
        macro = {
            "onset_precision": float(np.mean([x.onset_precision for x in items])),
            "onset_recall": float(np.mean([x.onset_recall for x in items])),
            "onset_f1": float(np.mean([x.onset_f1 for x in items])),
            "pieces_with_masked_soft_notes": sum(
                1 for x in items if x.masked_soft_note_count > 0
            ),
            "masked_soft_recall": _mean_non_none([x.masked_soft_recall for x in items]),
            "masked_soft_share_of_notes": (
                float(np.mean([x.masked_soft_share_of_notes for x in non_empty_ref]))
                if non_empty_ref
                else 0.0
            ),
            "masked_soft_share_of_missed_onsets": (
                float(np.mean([x.masked_soft_share_of_missed_onsets for x in with_missed]))
                if with_missed
                else 0.0
            ),
            "pieces_with_overtone_masked_notes": sum(
                1 for x in items if x.overtone_masked_note_count > 0
            ),
            "overtone_masked_recall": _mean_non_none(
                [x.overtone_masked_recall for x in items]
            ),
            "velocity_context_recall": {
                v_bin: {
                    ctx: _mean_non_none(
                        [x.velocity_context_breakdown[v_bin][ctx].recall for x in items]
                    )
                    for ctx in LOUDNESS_CONTEXT_BUCKETS
                }
                for v_bin in SOFT_VELOCITY_BIN_NAMES
            },
        }

    return AggregatedMaskedSoftNoteDiagnostics(
        num_pieces=len(items),
        micro=micro,
        macro=macro,
    )


# ---------------------------------------------------------------------------
# Combined Per-Sample & Dataset-Level Diagnostic Scoring for evaluate.py
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SampleDiagnostics:
    """Combined Issue #98 & Issue #99 diagnostics for a single evaluated recording."""

    masked_soft_notes: MaskedSoftNoteDiagnostics
    pedal_cc64: Optional[PedalCC64Diagnostics] = None
    offset_oracle: Optional[OffsetOracleDiagnostics] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "masked_soft_notes": self.masked_soft_notes.to_dict(),
            "pedal_cc64": None if self.pedal_cc64 is None else self.pedal_cc64.to_dict(),
            "offset_oracle": (
                None if self.offset_oracle is None else self.offset_oracle.to_dict()
            ),
        }


@dataclass(frozen=True)
class EvaluationDiagnosticsReport:
    """Aggregated corpus-wide Issue #98 & Issue #99 diagnostics produced by `evaluate.py --diagnostics`."""

    masked_soft_notes: AggregatedMaskedSoftNoteDiagnostics
    pedal_cc64: Optional[AggregatedPedalCC64Diagnostics]
    offset_oracle: Optional[AggregatedOffsetOracleDiagnostics]
    per_sample: Dict[str, SampleDiagnostics]

    def to_dict(self, *, include_per_sample: bool = False) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "masked_soft_notes": self.masked_soft_notes.to_dict(),
            "pedal_cc64": None if self.pedal_cc64 is None else self.pedal_cc64.to_dict(),
            "offset_oracle": (
                None if self.offset_oracle is None else self.offset_oracle.to_dict()
            ),
        }
        if include_per_sample:
            payload["per_sample"] = {k: v.to_dict() for k, v in self.per_sample.items()}
        return payload

    def format_summary(self) -> str:
        sections = [self.masked_soft_notes.format_summary()]
        if self.pedal_cc64 is not None:
            sections.append(self.pedal_cc64.format_summary())
        if self.offset_oracle is not None:
            sections.append(self.offset_oracle.format_summary())
        elif self.pedal_cc64 is not None:
            sections.append(
                "Issue #99 4-Row Onset+Offset F1 Oracle Table: N/A "
                "(skipped when --no-apply-sustain or --no-pedal-extend is active)"
            )
        return "\n\n".join(sections)


def score_stitched_probs_with_diagnostics(
    stitched_probs_np: np.ndarray,
    duration_per_frame: float,
    ref_notes: NoteList,
    *,
    cc64_frames: Optional[np.ndarray] = None,
    true_pedal_events: Optional[Sequence[LabelPedalEvent]] = None,
    cc64_source: str = "continuous",
    apply_sustain: bool = True,
    decode_config: Any,
    decoder: str = "python",
    include_velocity: bool = False,
    onset_tolerance: float = DEFAULT_ONSET_TOLERANCE,
    pitch_tolerance: float = DEFAULT_PITCH_TOLERANCE,
    offset_ratio: float = DEFAULT_OFFSET_RATIO,
    offset_min_tolerance: float = DEFAULT_OFFSET_MIN_TOLERANCE,
    pedal_frame_prob_threshold: float = DEFAULT_PEDAL_FRAME_PROB_THRESHOLD,
) -> Tuple[TranscriptionMetrics, SampleDiagnostics]:
    """JAX-free worker entrypoint: score standard `TranscriptionMetrics` AND Issue #98/#99 diagnostics."""
    probs = validate_packed_probs_array(stitched_probs_np)
    active_cfg = validate_decode_config(decode_config)
    core_probs = probs[:, :PACKED_HEAD_DIM]
    num_frames = int(core_probs.shape[0])

    decoded = decode_packed_with_backend(
        core_probs,
        duration_per_frame=duration_per_frame,
        config=active_cfg,
        decoder=decoder,
    )
    est_notes = factored_notes_to_note_list(decoded.notes, include_velocity=include_velocity)
    ref_roll = notes_to_frame_roll(ref_notes, frame_hop=duration_per_frame, num_frames=num_frames)
    est_roll = notes_to_frame_roll(est_notes, frame_hop=duration_per_frame, num_frames=num_frames)
    tp = float(np.sum(est_roll & ref_roll))
    fp = float(np.sum(est_roll & ~ref_roll))
    fn = float(np.sum(~est_roll & ref_roll))
    denom = tp + fp + fn
    hit_rate = 1.0 if denom == 0.0 else float(tp / denom)
    metrics = evaluate_notes(
        ref_notes,
        est_notes,
        ref_frames=ref_roll,
        est_frames=est_roll,
        frame_hop=duration_per_frame,
        onset_tolerance=onset_tolerance,
        pitch_tolerance=pitch_tolerance,
        offset_ratio=offset_ratio,
        offset_min_tolerance=offset_min_tolerance,
        hit_rate=hit_rate,
    )

    masked_diag = compute_masked_soft_note_diagnostics(
        ref_notes,
        est_notes,
        onset_tolerance=onset_tolerance,
        pitch_tolerance=pitch_tolerance,
    )

    pedal_diag: Optional[PedalCC64Diagnostics] = None
    if cc64_frames is not None:
        pedal_diag = compute_pedal_cc64_diagnostics(
            cc64_frames,
            core_probs,
            threshold=pedal_frame_prob_threshold,
            cc64_source=cc64_source,
        )

    oracle_diag: Optional[OffsetOracleDiagnostics] = None
    has_true_pedal = cc64_frames is not None or true_pedal_events is not None
    if bool(apply_sustain) and active_cfg.pedal_extend_threshold is not None and has_true_pedal:
        oracle_diag = compute_offset_oracle_diagnostics(
            probs,
            duration_per_frame,
            ref_notes,
            cc64_frames,
            true_pedal_events=true_pedal_events,
            decode_config=active_cfg,
            decoder=decoder,
            include_velocity=include_velocity,
            onset_tolerance=onset_tolerance,
            pitch_tolerance=pitch_tolerance,
            offset_ratio=offset_ratio,
            offset_min_tolerance=offset_min_tolerance,
            precomputed_row1=(metrics, est_notes),
            precomputed_ref_roll=ref_roll,
        )

    return metrics, SampleDiagnostics(
        masked_soft_notes=masked_diag,
        pedal_cc64=pedal_diag,
        offset_oracle=oracle_diag,
    )


def aggregate_sample_diagnostics(
    per_sample: Dict[str, SampleDiagnostics],
) -> EvaluationDiagnosticsReport:
    """Aggregate ordered `SampleDiagnostics` entries into an `EvaluationDiagnosticsReport`."""
    samples = list(per_sample.values())
    masked_agg = aggregate_masked_soft_note_diagnostics([s.masked_soft_notes for s in samples])

    pedal_items = [s.pedal_cc64 for s in samples if s.pedal_cc64 is not None]
    pedal_agg = aggregate_pedal_cc64_diagnostics(pedal_items) if pedal_items else None

    oracle_items = [s.offset_oracle for s in samples if s.offset_oracle is not None]
    oracle_agg = aggregate_offset_oracle_diagnostics(oracle_items) if oracle_items else None

    return EvaluationDiagnosticsReport(
        masked_soft_notes=masked_agg,
        pedal_cc64=pedal_agg,
        offset_oracle=oracle_agg,
        per_sample=dict(per_sample),
    )
