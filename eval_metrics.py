"""Standard piano transcription evaluation metrics via ``mir_eval``.

Computes the standard Music Information Retrieval (MIREX / MAESTRO) metrics:
- Note onset Precision / Recall / F1 (50 ms onset tolerance, 50 cents pitch tolerance)
- Note onset + offset Precision / Recall / F1 (offset ratio 0.2, min 50 ms)
- Note onset + offset + velocity Precision / Recall / F1 (optional; enabled when
  both reference and estimate velocities are provided)
- Frame-level Precision / Recall / F1 (88 piano keys, MIDI 21..108)

Also preserves the repository's legacy ``hit_rate`` field for continuity.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import warnings

import mir_eval.transcription
import mir_eval.transcription_velocity
import numpy as np

PIANO_MIN_MIDI = 21  # A0
PIANO_MAX_MIDI = 108  # C8
NUM_PIANO_KEYS = 88

DEFAULT_ONSET_TOLERANCE = 0.05  # 50 ms
DEFAULT_PITCH_TOLERANCE = 50.0  # 50 cents (half semitone)
DEFAULT_OFFSET_RATIO = 0.2
DEFAULT_OFFSET_MIN_TOLERANCE = 0.05  # 50 ms
DEFAULT_VELOCITY_TOLERANCE = 0.1
DEFAULT_FRAME_HOP_SEC = 0.01  # 10 ms (100 fps)


def midi_to_hz(midi_notes: np.ndarray) -> np.ndarray:
    """Convert MIDI note numbers (e.g. 69 -> 440 Hz) to frequencies in Hz."""
    midi_arr = np.asarray(midi_notes, dtype=np.float64)
    return 440.0 * np.power(2.0, (midi_arr - 69.0) / 12.0)


def hz_to_midi(freqs_hz: np.ndarray) -> np.ndarray:
    """Convert frequencies in Hz to continuous MIDI note numbers."""
    freq_arr = np.asarray(freqs_hz, dtype=np.float64)
    return 69.0 + 12.0 * np.log2(freq_arr / 440.0)


@dataclass
class NoteList:
    """Container for note-level transcription annotations or predictions.

    Attributes:
        intervals: ``(N, 2)`` float64 array of ``[onset_sec, offset_sec]`` with
            strictly positive durations (``offset > onset``).
        pitches_hz: ``(N,)`` float64 array of fundamental frequencies in Hz.
        velocities: Optional ``(N,)`` float64 array of MIDI velocities in ``[0, 127]``.
    """

    intervals: np.ndarray
    pitches_hz: np.ndarray
    velocities: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        intervals = np.asarray(self.intervals, dtype=np.float64)
        if intervals.size == 0:
            intervals = np.zeros((0, 2), dtype=np.float64)
        elif intervals.ndim != 2 or intervals.shape[1] != 2:
            raise ValueError(f"intervals must have shape (N, 2), got {intervals.shape}")
        self.intervals = intervals

        pitches = np.asarray(self.pitches_hz, dtype=np.float64).reshape(-1)
        if pitches.shape[0] != intervals.shape[0]:
            raise ValueError(
                f"pitches_hz length ({pitches.shape[0]}) != intervals length ({intervals.shape[0]})"
            )
        self.pitches_hz = pitches

        if self.velocities is not None:
            vels = np.asarray(self.velocities, dtype=np.float64).reshape(-1)
            if vels.shape[0] != intervals.shape[0]:
                raise ValueError(
                    f"velocities length ({vels.shape[0]}) != intervals length ({intervals.shape[0]})"
                )
            self.velocities = vels

    @classmethod
    def empty(cls, with_velocity: bool = False) -> "NoteList":
        return cls(
            intervals=np.zeros((0, 2), dtype=np.float64),
            pitches_hz=np.zeros((0,), dtype=np.float64),
            velocities=np.zeros((0,), dtype=np.float64) if with_velocity else None,
        )

    @classmethod
    def from_midi_notes(
        cls,
        intervals: Sequence[Sequence[float]] | np.ndarray,
        midi_pitches: Sequence[float] | np.ndarray,
        velocities: Optional[Sequence[float] | np.ndarray] = None,
    ) -> "NoteList":
        intervals_arr = np.asarray(intervals, dtype=np.float64)
        if intervals_arr.size == 0:
            return cls.empty(with_velocity=velocities is not None)
        pitches_hz = midi_to_hz(np.asarray(midi_pitches, dtype=np.float64))
        vel_arr = None if velocities is None else np.asarray(velocities, dtype=np.float64)
        return cls(intervals=intervals_arr, pitches_hz=pitches_hz, velocities=vel_arr)

    def __len__(self) -> int:
        return int(self.intervals.shape[0])


@dataclass
class TranscriptionMetrics:
    """Standard ``mir_eval`` transcription metrics plus optional legacy ``hit_rate``."""

    note_onset_precision: float
    note_onset_recall: float
    note_onset_f1: float

    note_onset_offset_precision: float
    note_onset_offset_recall: float
    note_onset_offset_f1: float

    note_onset_offset_velocity_precision: Optional[float] = None
    note_onset_offset_velocity_recall: Optional[float] = None
    note_onset_offset_velocity_f1: Optional[float] = None

    frame_precision: float = 0.0
    frame_recall: float = 0.0
    frame_f1: float = 0.0

    hit_rate: Optional[float] = None

    def to_dict(self) -> Dict[str, Optional[float]]:
        return {
            "note_onset_precision": self.note_onset_precision,
            "note_onset_recall": self.note_onset_recall,
            "note_onset_f1": self.note_onset_f1,
            "note_onset_offset_precision": self.note_onset_offset_precision,
            "note_onset_offset_recall": self.note_onset_offset_recall,
            "note_onset_offset_f1": self.note_onset_offset_f1,
            "note_onset_offset_velocity_precision": self.note_onset_offset_velocity_precision,
            "note_onset_offset_velocity_recall": self.note_onset_offset_velocity_recall,
            "note_onset_offset_velocity_f1": self.note_onset_offset_velocity_f1,
            "frame_precision": self.frame_precision,
            "frame_recall": self.frame_recall,
            "frame_f1": self.frame_f1,
            "hit_rate": self.hit_rate,
        }

    def format_summary(self, prefix: str = "") -> str:
        head = f"{prefix} " if prefix else ""
        parts = [
            (
                f"Note Onset P/R/F1: "
                f"{self.note_onset_precision:.4f}/{self.note_onset_recall:.4f}/{self.note_onset_f1:.4f}"
            ),
            (
                f"Onset+Offset P/R/F1: "
                f"{self.note_onset_offset_precision:.4f}/"
                f"{self.note_onset_offset_recall:.4f}/"
                f"{self.note_onset_offset_f1:.4f}"
            ),
        ]
        if self.note_onset_offset_velocity_f1 is not None:
            parts.append(
                f"Onset+Offset+Vel P/R/F1: "
                f"{self.note_onset_offset_velocity_precision:.4f}/"
                f"{self.note_onset_offset_velocity_recall:.4f}/"
                f"{self.note_onset_offset_velocity_f1:.4f}"
            )
        else:
            parts.append("Onset+Offset+Vel F1: N/A")
        parts.append(
            f"Frame P/R/F1: {self.frame_precision:.4f}/{self.frame_recall:.4f}/{self.frame_f1:.4f}"
        )
        if self.hit_rate is not None:
            parts.append(f"hit_rate (legacy): {self.hit_rate:.4f}")
        return head + " | ".join(parts)


def factored_notes_to_note_list(
    note_events: Iterable[Any],
    *,
    include_velocity: bool = True,
    key_offset: int = PIANO_MIN_MIDI,
) -> NoteList:
    """Convert factored ``labels.NoteEvent`` objects (seconds + normalized velocity) to a ``NoteList``."""
    intervals: List[List[float]] = []
    midi_pitches: List[float] = []
    velocities: List[float] = []

    for note in note_events:
        if note.offset_sec <= note.onset_sec:
            continue
        intervals.append([float(note.onset_sec), float(note.offset_sec)])
        midi_pitches.append(float(int(note.key) + key_offset))
        if include_velocity:
            raw_vel = float(note.velocity)
            vel_midi = raw_vel * 127.0 if raw_vel <= 1.0 else raw_vel
            velocities.append(float(np.clip(vel_midi, 0.0, 127.0)))

    if not intervals:
        return NoteList.empty(with_velocity=include_velocity)

    return NoteList.from_midi_notes(
        intervals=np.asarray(intervals, dtype=np.float64),
        midi_pitches=np.asarray(midi_pitches, dtype=np.float64),
        velocities=np.asarray(velocities, dtype=np.float64) if include_velocity else None,
    )


def load_notes_from_csv(
    csv_path: Path,
    *,
    include_velocity: bool = True,
    max_duration_sec: Optional[float] = None,
    apply_sustain: bool = False,
) -> NoteList:
    """Load ground-truth note events from a SwiftMidiBouncer ``.csv`` annotation file.

    Matches the parsing semantics of ``rust-plugins/src/common.rs::parse_events_csv_str``:
    ignores ``%``-prefixed comment lines, auto-detects optional headers (never dropping a
    numeric row 0 on headerless CSVs), reads ``(time, duration, key, velocity[, event_type])``,
    and keeps 88-key piano pitches (MIDI 21..108). When ``apply_sustain=True``, also loads
    inline pedal rows or a companion ``<stem>.pedal.csv`` and extends note offsets while
    CC64 >= 64 is held (preserving zero-duration reattacks during sustain extension),
    matching Rust frame target generation and MAESTRO sustain evaluation.
    """
    from labels import parse_events_csv, sustain_extend_notes

    parsed_notes, parsed_pedals, _has_pedal = parse_events_csv(csv_path)
    source_notes = sustain_extend_notes(parsed_notes, parsed_pedals) if apply_sustain else parsed_notes

    intervals: List[List[float]] = []
    midi_pitches: List[float] = []
    velocities: List[float] = []
    for note in source_notes:
        onset = float(note.onset_sec)
        offset = float(note.offset_sec)
        if max_duration_sec is not None:
            if onset >= max_duration_sec:
                continue
            offset = min(offset, max_duration_sec)
        if offset <= onset:
            continue
        intervals.append([onset, offset])
        midi_pitches.append(float(note.midi_key))
        if include_velocity:
            velocities.append(float(np.clip(float(note.velocity) * 127.0, 0.0, 127.0)))

    if not intervals:
        return NoteList.empty(with_velocity=include_velocity)

    order = np.argsort([iv[0] for iv in intervals], kind="stable")
    intervals_arr = np.asarray(intervals, dtype=np.float64)[order]
    pitches_arr = np.asarray(midi_pitches, dtype=np.float64)[order]
    vels_arr = np.asarray(velocities, dtype=np.float64)[order] if include_velocity else None
    return NoteList.from_midi_notes(intervals_arr, pitches_arr, vels_arr)


def notes_to_frame_roll(
    notes: NoteList,
    *,
    frame_hop: float = DEFAULT_FRAME_HOP_SEC,
    num_frames: Optional[int] = None,
    num_keys: int = NUM_PIANO_KEYS,
    key_offset: int = PIANO_MIN_MIDI,
) -> np.ndarray:
    """Rasterize a ``NoteList`` into a boolean ``(num_frames, num_keys)`` piano roll."""
    if frame_hop <= 0:
        raise ValueError(f"frame_hop must be positive, got {frame_hop}")

    if num_frames is None:
        if len(notes) == 0:
            num_frames = 0
        else:
            max_offset = float(np.max(notes.intervals[:, 1]))
            num_frames = int(np.ceil(max_offset / frame_hop - 1e-9))

    roll = np.zeros((num_frames, num_keys), dtype=bool)
    if len(notes) == 0 or num_frames == 0:
        return roll

    midi_keys = np.round(hz_to_midi(notes.pitches_hz)).astype(int) - key_offset
    for (onset, offset), key in zip(notes.intervals, midi_keys):
        if key < 0 or key >= num_keys:
            continue
        start_frame = max(0, int(np.floor(onset / frame_hop + 1e-9)))
        end_frame = min(num_frames, max(start_frame + 1, int(np.ceil(offset / frame_hop - 1e-9))))
        if start_frame < end_frame:
            roll[start_frame:end_frame, key] = True
    return roll


def compute_frame_metrics(
    ref_frames: np.ndarray,
    est_frames: np.ndarray,
    *,
    ref_threshold: float = 0.0,
    est_threshold: float = 0.5,
    num_keys: int = NUM_PIANO_KEYS,
) -> Tuple[float, float, float]:
    """Compute frame-level Precision, Recall, and F1 over the 88 piano keys."""
    ref_arr = np.asarray(ref_frames)
    est_arr = np.asarray(est_frames)
    if ref_arr.ndim != 2 or est_arr.ndim != 2:
        raise ValueError(
            f"Frame matrices must be 2D (T, K), got {ref_arr.shape} and {est_arr.shape}"
        )

    num_frames = min(ref_arr.shape[0], est_arr.shape[0])
    keys = min(ref_arr.shape[1], est_arr.shape[1], num_keys)
    if num_frames == 0 or keys == 0:
        return 0.0, 0.0, 0.0

    ref_slice = ref_arr[:num_frames, :keys]
    est_slice = est_arr[:num_frames, :keys]

    ref_active = ref_slice if ref_slice.dtype == np.bool_ else (ref_slice > ref_threshold)
    est_active = est_slice if est_slice.dtype == np.bool_ else (est_slice > est_threshold)

    tp = int(np.sum(est_active & ref_active))
    fp = int(np.sum(est_active & ~ref_active))
    fn = int(np.sum(~est_active & ref_active))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def evaluate_notes(
    ref_notes: NoteList,
    est_notes: NoteList,
    *,
    ref_frames: Optional[np.ndarray] = None,
    est_frames: Optional[np.ndarray] = None,
    ref_frame_threshold: float = 0.0,
    est_frame_threshold: float = 0.5,
    frame_hop: float = DEFAULT_FRAME_HOP_SEC,
    onset_tolerance: float = DEFAULT_ONSET_TOLERANCE,
    pitch_tolerance: float = DEFAULT_PITCH_TOLERANCE,
    offset_ratio: float = DEFAULT_OFFSET_RATIO,
    offset_min_tolerance: float = DEFAULT_OFFSET_MIN_TOLERANCE,
    velocity_tolerance: float = DEFAULT_VELOCITY_TOLERANCE,
    hit_rate: Optional[float] = None,
) -> TranscriptionMetrics:
    """Evaluate estimated notes against reference notes using ``mir_eval``.

    Velocity metrics (``note_onset_offset_velocity_*``) are computed when both
    ``ref_notes.velocities`` and ``est_notes.velocities`` are present, and left as
    ``None`` otherwise.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)

        onset_p, onset_r, onset_f1, _ = mir_eval.transcription.precision_recall_f1_overlap(
            ref_notes.intervals,
            ref_notes.pitches_hz,
            est_notes.intervals,
            est_notes.pitches_hz,
            onset_tolerance=onset_tolerance,
            pitch_tolerance=pitch_tolerance,
            offset_ratio=None,
        )

        off_p, off_r, off_f1, _ = mir_eval.transcription.precision_recall_f1_overlap(
            ref_notes.intervals,
            ref_notes.pitches_hz,
            est_notes.intervals,
            est_notes.pitches_hz,
            onset_tolerance=onset_tolerance,
            pitch_tolerance=pitch_tolerance,
            offset_ratio=offset_ratio,
            offset_min_tolerance=offset_min_tolerance,
        )

        vel_p: Optional[float] = None
        vel_r: Optional[float] = None
        vel_f1: Optional[float] = None
        if ref_notes.velocities is not None and est_notes.velocities is not None:
            vp, vr, vf, _ = mir_eval.transcription_velocity.precision_recall_f1_overlap(
                ref_notes.intervals,
                ref_notes.pitches_hz,
                ref_notes.velocities,
                est_notes.intervals,
                est_notes.pitches_hz,
                est_notes.velocities,
                onset_tolerance=onset_tolerance,
                pitch_tolerance=pitch_tolerance,
                offset_ratio=offset_ratio,
                offset_min_tolerance=offset_min_tolerance,
                velocity_tolerance=velocity_tolerance,
            )
            vel_p, vel_r, vel_f1 = float(vp), float(vr), float(vf)

    if ref_frames is not None and est_frames is not None:
        frame_p, frame_r, frame_f1 = compute_frame_metrics(
            ref_frames,
            est_frames,
            ref_threshold=ref_frame_threshold,
            est_threshold=est_frame_threshold,
        )
    else:
        max_time = 0.0
        if len(ref_notes) > 0:
            max_time = max(max_time, float(np.max(ref_notes.intervals[:, 1])))
        if len(est_notes) > 0:
            max_time = max(max_time, float(np.max(est_notes.intervals[:, 1])))
        num_frames = int(np.ceil(max_time / frame_hop - 1e-9)) if max_time > 0.0 else 0
        ref_roll = notes_to_frame_roll(ref_notes, frame_hop=frame_hop, num_frames=num_frames)
        est_roll = notes_to_frame_roll(est_notes, frame_hop=frame_hop, num_frames=num_frames)
        frame_p, frame_r, frame_f1 = compute_frame_metrics(ref_roll, est_roll)

    return TranscriptionMetrics(
        note_onset_precision=float(onset_p),
        note_onset_recall=float(onset_r),
        note_onset_f1=float(onset_f1),
        note_onset_offset_precision=float(off_p),
        note_onset_offset_recall=float(off_r),
        note_onset_offset_f1=float(off_f1),
        note_onset_offset_velocity_precision=vel_p,
        note_onset_offset_velocity_recall=vel_r,
        note_onset_offset_velocity_f1=vel_f1,
        frame_precision=float(frame_p),
        frame_recall=float(frame_r),
        frame_f1=float(frame_f1),
        hit_rate=None if hit_rate is None else float(hit_rate),
    )


def aggregate_metrics(metrics_list: Sequence[TranscriptionMetrics]) -> TranscriptionMetrics:
    """Compute the macro average across a sequence of ``TranscriptionMetrics``."""
    if not metrics_list:
        return TranscriptionMetrics(
            note_onset_precision=0.0,
            note_onset_recall=0.0,
            note_onset_f1=0.0,
            note_onset_offset_precision=0.0,
            note_onset_offset_recall=0.0,
            note_onset_offset_f1=0.0,
            frame_precision=0.0,
            frame_recall=0.0,
            frame_f1=0.0,
        )

    def _mean(values: Sequence[float]) -> float:
        return float(np.mean(np.asarray(values, dtype=np.float64)))

    vel_items = [m for m in metrics_list if m.note_onset_offset_velocity_f1 is not None]
    if vel_items:
        vel_p: Optional[float] = _mean([m.note_onset_offset_velocity_precision for m in vel_items])  # type: ignore[misc]
        vel_r: Optional[float] = _mean([m.note_onset_offset_velocity_recall for m in vel_items])  # type: ignore[misc]
        vel_f1: Optional[float] = _mean([m.note_onset_offset_velocity_f1 for m in vel_items])  # type: ignore[misc]
    else:
        vel_p = vel_r = vel_f1 = None

    hr_items = [m.hit_rate for m in metrics_list if m.hit_rate is not None]
    hit_rate = _mean(hr_items) if hr_items else None

    return TranscriptionMetrics(
        note_onset_precision=_mean([m.note_onset_precision for m in metrics_list]),
        note_onset_recall=_mean([m.note_onset_recall for m in metrics_list]),
        note_onset_f1=_mean([m.note_onset_f1 for m in metrics_list]),
        note_onset_offset_precision=_mean([m.note_onset_offset_precision for m in metrics_list]),
        note_onset_offset_recall=_mean([m.note_onset_offset_recall for m in metrics_list]),
        note_onset_offset_f1=_mean([m.note_onset_offset_f1 for m in metrics_list]),
        note_onset_offset_velocity_precision=vel_p,
        note_onset_offset_velocity_recall=vel_r,
        note_onset_offset_velocity_f1=vel_f1,
        frame_precision=_mean([m.frame_precision for m in metrics_list]),
        frame_recall=_mean([m.frame_recall for m in metrics_list]),
        frame_f1=_mean([m.frame_f1 for m in metrics_list]),
        hit_rate=hit_rate,
    )


def decode_packed_with_backend(
    stitched_probs_np: np.ndarray,
    *,
    duration_per_frame: float,
    config: Any,
    decoder: str,
) -> Any:
    """Decode stitched packed probabilities via the Python or Rust factored decoder."""
    from labels import (
        DecodedTranscription,
        NoteEvent,
        PedalEvent,
        decode_packed_probs,
        validate_decode_config,
        validate_duration_per_frame,
    )

    config = validate_decode_config(config)
    duration_per_frame = validate_duration_per_frame(duration_per_frame)

    if decoder == "python":
        return decode_packed_probs(
            stitched_probs_np,
            duration_per_frame=duration_per_frame,
            config=config,
        )
    if decoder != "rust":
        raise ValueError(f"decoder must be 'python' or 'rust', got {decoder!r}")
    try:
        import modelutil
    except ImportError as exc:
        raise RuntimeError(
            "decoder='rust' requested, but compiled modelutil extension is unavailable"
        ) from exc
    if not hasattr(modelutil, "decode_factored_events_rust"):
        raise RuntimeError(
            "decoder='rust' requested, but compiled modelutil.decode_factored_events_rust is unavailable"
        )
    raw_notes, raw_pedals = modelutil.decode_factored_events_rust(
        np.ascontiguousarray(stitched_probs_np, dtype=np.float32),
        duration_per_frame=float(duration_per_frame),
        onset_threshold=float(config.onset_threshold),
        offset_threshold=float(config.offset_threshold),
        frame_threshold=float(config.frame_threshold),
        pedal_onset_threshold=float(config.pedal_onset_threshold),
        pedal_offset_threshold=float(config.pedal_offset_threshold),
        pedal_frame_threshold=float(config.pedal_frame_threshold),
        min_gap_frames=int(config.min_gap_frames),
        velocity_readout=str(config.velocity_readout),
        pedal_extend_threshold=(
            None if config.pedal_extend_threshold is None else float(config.pedal_extend_threshold)
        ),
        offset_confirm_frame_threshold=(
            None
            if config.offset_confirm_frame_threshold is None
            else float(config.offset_confirm_frame_threshold)
        ),
        offset_confirm_frames=int(config.offset_confirm_frames),
    )
    return DecodedTranscription(
        notes=[
            NoteEvent(onset_sec=float(on), offset_sec=float(off), key=int(k), velocity=float(v))
            for on, off, k, v in raw_notes
        ],
        pedals=[PedalEvent(onset_sec=float(on), offset_sec=float(off)) for on, off in raw_pedals],
    )


def validate_packed_probs_array(
    stitched_probs_np: np.ndarray,
    *,
    allow_no_pedal: bool = False,
) -> np.ndarray:
    """Centralized width validator for packed model output probabilities (`(T, 355)` or `(T, 531)`)."""
    from labels import PACKED_HEAD_DIM, PACKED_HEAD_WITH_KEY_RELEASE_DIM, PEDAL_OFFSET

    arr = np.asarray(stitched_probs_np, dtype=np.float32)
    valid_widths = (
        (PEDAL_OFFSET, PACKED_HEAD_DIM, PACKED_HEAD_WITH_KEY_RELEASE_DIM)
        if allow_no_pedal
        else (PACKED_HEAD_DIM, PACKED_HEAD_WITH_KEY_RELEASE_DIM)
    )
    if arr.ndim != 2 or int(arr.shape[1]) not in valid_widths:
        raise ValueError(
            f"Expected 2D packed probability array with width in {valid_widths}, got shape {arr.shape}"
        )
    return arr


def score_stitched_probs(
    stitched_probs_np: np.ndarray,
    duration_per_frame: float,
    ref_notes: NoteList,
    *,
    decode_config: Any,
    decoder: str = "python",
    include_velocity: bool = False,
    onset_tolerance: float = DEFAULT_ONSET_TOLERANCE,
    offset_ratio: float = DEFAULT_OFFSET_RATIO,
    offset_min_tolerance: float = DEFAULT_OFFSET_MIN_TOLERANCE,
) -> TranscriptionMetrics:
    """Decode stitched packed probabilities and score against ``ref_notes``.

    Lives in ``eval_metrics`` (JAX-free) so ``ProcessPoolExecutor`` workers using the
    ``spawn`` start method never import JAX or allocate GPU memory.
    """
    from labels import PACKED_HEAD_DIM

    probs_arr = validate_packed_probs_array(stitched_probs_np, allow_no_pedal=True)
    if probs_arr.shape[1] > PACKED_HEAD_DIM:
        probs_arr = probs_arr[:, :PACKED_HEAD_DIM]
    num_frames = int(probs_arr.shape[0])
    decoded = decode_packed_with_backend(
        probs_arr,
        duration_per_frame=duration_per_frame,
        config=decode_config,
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
    return evaluate_notes(
        ref_notes,
        est_notes,
        ref_frames=ref_roll,
        est_frames=est_roll,
        frame_hop=duration_per_frame,
        onset_tolerance=onset_tolerance,
        offset_ratio=offset_ratio,
        offset_min_tolerance=offset_min_tolerance,
        hit_rate=hit_rate,
    )


def init_prefetch_worker() -> None:
    """Place an audio prefetch worker in its own process group so error cleanup kills child decoders."""
    if hasattr(os, "setpgrp"):
        try:
            os.setpgrp()
        except OSError:
            pass


def pool_warmup_noop(
    ready_dir: Optional[str] = None,
    go_file: Optional[str] = None,
    timeout_sec: float = 15.0,
) -> Tuple[int, Optional[int]]:
    """JAX-free warmup barrier task: pre-spawns all workers before CUDA init and records PGID."""
    pid = os.getpid()
    pgid: Optional[int] = None
    if hasattr(os, "getpgid"):
        try:
            pgid = int(os.getpgid(0))
        except OSError:
            pgid = None
    if ready_dir is not None and go_file is not None:
        marker = Path(ready_dir) / f"ready_{pid}"
        marker.write_text(f"{pid}\n{'' if pgid is None else pgid}\n", encoding="utf-8")
        go_path = Path(go_file)
        deadline = time.monotonic() + max(0.1, float(timeout_sec))
        while not go_path.exists() and time.monotonic() < deadline:
            time.sleep(0.005)
    return pid, pgid


def count_decoded_ghost_events(
    stitched_probs_np: np.ndarray,
    duration_per_frame: float,
    *,
    decode_config: Any,
    decoder: str = "python",
) -> Tuple[int, int]:
    """Decode stitched probabilities in a JAX-free worker and return ``(num_notes, num_pedals)``."""
    decoded = decode_packed_with_backend(
        stitched_probs_np,
        duration_per_frame=duration_per_frame,
        config=decode_config,
        decoder=decoder,
    )
    return len(decoded.notes), len(decoded.pedals)


class EvalProgress:
    """Lightweight periodic progress reporter for long evaluation runs (writes to ``stderr``)."""

    def __init__(
        self,
        total: int,
        *,
        label: str = "eval",
        enabled: bool = True,
        min_interval_sec: float = 5.0,
        log_every: Optional[int] = None,
        stream: Any = None,
    ) -> None:
        self.total = max(0, int(total))
        self.label = str(label)
        self.enabled = bool(enabled) and self.total > 0
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        if log_every is not None:
            self.log_every = max(1, int(log_every))
        else:
            self.log_every = max(1, min(20, max(1, self.total // 10)))
        self.stream = sys.stderr if stream is None else stream
        self._start = time.monotonic()
        self._last_log = self._start
        self._done = 0

    def update(self, step: int = 1, *, force: bool = False) -> None:
        if not self.enabled:
            return
        self._done = min(self.total, self._done + int(step))
        now = time.monotonic()
        is_final = self._done >= self.total
        due_by_count = (self._done % self.log_every) == 0
        due_by_time = (now - self._last_log) >= self.min_interval_sec
        if not (force or is_final or due_by_count or due_by_time):
            return
        elapsed = max(0.0, now - self._start)
        if self._done > 0 and self._done < self.total:
            rate = elapsed / float(self._done)
            eta_str = f"{rate * float(self.total - self._done):.1f}s"
        else:
            eta_str = "0.0s"
        prefix = f"[{self.label}] " if self.label else ""
        print(
            f"{prefix}[{self._done}/{self.total}] elapsed={elapsed:.1f}s eta={eta_str}",
            file=self.stream,
            flush=True,
        )
        self._last_log = now


def normalize_stereo_rms(stereo: np.ndarray) -> np.ndarray:
    """Match ``rust-plugins/src/python.rs::normalize_stereo_samples`` RMS normalization."""
    if stereo.size == 0:
        return stereo.astype(np.float32)
    max_abs = float(np.max(np.abs(stereo)))
    if max_abs <= 0.05 or not np.isfinite(max_abs):
        return stereo.astype(np.float32)
    variance = float(np.mean(stereo.astype(np.float64) ** 2))
    if variance <= 0.0 or not np.isfinite(variance):
        return stereo.astype(np.float32)
    return (stereo.astype(np.float64) * math.sqrt(1.0 / variance)).astype(np.float32)


def decode_audio_soundfile(
    audio_path: Path,
    sample_rate: int,
    *,
    normalize: bool = True,
) -> np.ndarray:
    """Decode audio via ``soundfile`` to ``(2, N)`` float32 stereo, resampling with ``resample_poly``."""
    try:
        import soundfile as sf  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            f"Failed to load {audio_path}: modelutil/ffmpeg unavailable and soundfile not installed"
        ) from exc

    data, file_sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    # data has shape (num_samples, channels)
    if data.shape[1] == 1:
        stereo = np.stack([data[:, 0], data[:, 0]], axis=0)
    elif data.shape[1] == 2:
        stereo = data.T.copy()
    elif data.shape[1] > 2:
        mono = np.mean(data, axis=1, dtype=np.float32)
        stereo = np.stack([mono, mono], axis=0)
    else:
        stereo = np.zeros((2, 0), dtype=np.float32)

    if file_sr != sample_rate and stereo.shape[1] > 0:
        from scipy.signal import resample_poly  # type: ignore[import-untyped]

        gcd = math.gcd(int(file_sr), int(sample_rate))
        up = int(sample_rate) // gcd
        down = int(file_sr) // gcd
        left = resample_poly(stereo[0], up, down)
        right = resample_poly(stereo[1], up, down)
        stereo = np.stack([left, right], axis=0).astype(np.float32)

    return normalize_stereo_rms(stereo) if normalize else np.ascontiguousarray(stereo, dtype=np.float32)


def load_full_audio_fallback(audio_path: Path, sample_rate: int) -> np.ndarray:
    """Load stereo ``(2, N)`` float32 audio via ``modelutil`` or ``soundfile``/``wave`` (JAX-free)."""
    try:
        import modelutil
    except ImportError:
        modelutil = None  # type: ignore[assignment]
    if modelutil is not None and hasattr(modelutil, "load_full_audio"):
        try:
            return np.asarray(modelutil.load_full_audio(str(audio_path), sample_rate), dtype=np.float32)
        except Exception:
            # Fall back to Python audio decoding when e.g. ffmpeg is unavailable for WAV/FLAC
            if audio_path.suffix.lower() not in (".wav", ".flac", ".aif", ".aiff"):
                raise

    return decode_audio_soundfile(audio_path, sample_rate, normalize=True)


def coerce_stereo_audio_array(
    audio: np.ndarray,
    *,
    normalize: bool = False,
) -> np.ndarray:
    """Validate and coerce an in-memory audio array to ``(2, N)`` float32 stereo."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        stereo = np.stack([arr, arr], axis=0)
    elif arr.ndim == 2 and arr.shape[0] == 1:
        stereo = np.ascontiguousarray(np.concatenate([arr, arr], axis=0), dtype=np.float32)
    elif arr.ndim == 2 and arr.shape[0] == 2:
        stereo = np.ascontiguousarray(arr, dtype=np.float32)
    else:
        raise ValueError(f"Expected audio array of shape (N,), (1, N), or (2, N), got {arr.shape}")
    if normalize:
        return normalize_stereo_rms(stereo)
    return stereo


def slice_audio_windows(
    audio_samples: np.ndarray,
    sample_rate: int,
    window_duration: float = 5.0,
    overlap: float = 0.5,
) -> Tuple[np.ndarray, float]:
    """Slice ``(2, N)`` stereo audio into ``(num_windows, 2, window_samples)`` float32 windows."""
    arr = np.asarray(audio_samples, dtype=np.float32)
    window_size = round(window_duration * sample_rate)
    overlap_samples = round(overlap * sample_rate)
    step = window_size - overlap_samples
    if step <= 0:
        raise ValueError(f"overlap ({overlap}s) must be smaller than window_duration ({window_duration}s)")

    n_windows = max(1, math.ceil((arr.shape[1] - overlap_samples) / step))
    windows = []
    for i in range(n_windows):
        chunk = arr[:, i * step : i * step + window_size]
        if chunk.shape[1] < window_size:
            chunk = np.pad(chunk, ((0, 0), (0, window_size - chunk.shape[1])), mode="constant")
        windows.append(chunk)
    return np.stack(windows, axis=0).astype(np.float32), float(window_duration)


def stable_seed(*parts: object) -> int:
    """Derive a deterministic 64-bit integer seed from arbitrary hashable stringifiable parts."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def metrics_deltas(
    degraded: TranscriptionMetrics,
    clean: TranscriptionMetrics,
) -> Dict[str, Optional[float]]:
    """Compute F1 deltas (degraded - clean) for phone-mic and phone-noise benchmark reports."""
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


VALID_DECODERS: Tuple[str, ...] = ("python", "rust")
VALID_ENSEMBLE_MODES: Tuple[str, ...] = ("all", "member")


def add_decoder_cli_args(
    parser: argparse.ArgumentParser,
    *,
    mutually_exclusive_pedal: bool = False,
) -> None:
    """Add shared factored-decoder threshold & backend CLI arguments to ``parser``."""
    # Function-local import keeps eval_metrics lightweight and JAX-free for spawned CPU workers.
    from labels import DecodeConfig, VALID_VELOCITY_READOUTS

    parser.add_argument(
        "--onset-threshold",
        type=float,
        default=None,
        help=(
            f"Onset probability threshold in (0, 1) for factored decoding "
            f"(default: {DecodeConfig.onset_threshold})."
        ),
    )
    parser.add_argument(
        "--offset-threshold",
        type=float,
        default=None,
        help=(
            f"Offset probability threshold in (0, 1) for factored decoding "
            f"(default: {DecodeConfig.offset_threshold})."
        ),
    )
    parser.add_argument(
        "--frame-threshold",
        type=float,
        default=None,
        help=(
            f"Frame probability threshold in (0, 1) for factored decoding "
            f"(default: {DecodeConfig.frame_threshold})."
        ),
    )
    parser.add_argument(
        "--min-gap-frames",
        type=int,
        default=None,
        help=(
            f"Consecutive below-threshold frames required before closing a note via frame drop "
            f"(default: {DecodeConfig.min_gap_frames})."
        ),
    )
    parser.add_argument(
        "--velocity-readout",
        choices=VALID_VELOCITY_READOUTS,
        default=None,
        help=(
            f"Velocity readout mode for factored decoding "
            f"(default: {DecodeConfig.velocity_readout})."
        ),
    )
    pedal_target: Any = parser.add_mutually_exclusive_group() if mutually_exclusive_pedal else parser
    pedal_target.add_argument(
        "--pedal-extend-threshold",
        type=float,
        default=None,
        help=(
            "Optional sustain-pedal frame threshold in (0, 1) to extend note offsets "
            f"ending inside a pedal hold to pedal release (default: {DecodeConfig.pedal_extend_threshold}; "
            "pass --no-pedal-extend to disable)."
        ),
    )
    pedal_target.add_argument(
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
            "Lookahead frames after an offset peak to check for sustained frame activity "
            f"(default: {DecodeConfig.offset_confirm_frames}; 0 disables offset hysteresis)."
        ),
    )
    parser.add_argument(
        "--decoder",
        choices=VALID_DECODERS,
        default="python",
        help="Factored decoder backend to use (default: python; rust uses modelutil.decode_factored_events_rust).",
    )


def validate_decoder_cli_args(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> None:
    """Validate decoder threshold CLI flags parsed from ``add_decoder_cli_args``."""
    for flag, attr in (
        ("--onset-threshold", "onset_threshold"),
        ("--offset-threshold", "offset_threshold"),
        ("--frame-threshold", "frame_threshold"),
        ("--pedal-extend-threshold", "pedal_extend_threshold"),
        ("--offset-confirm-frame-threshold", "offset_confirm_frame_threshold"),
    ):
        value = getattr(args, attr, None)
        if value is not None and (not math.isfinite(value) or not (0.0 < value < 1.0)):
            parser.error(f"{flag} must be finite and in (0.0, 1.0), got {value}")
    if getattr(args, "no_pedal_extend", False) and getattr(args, "pedal_extend_threshold", None) is not None:
        parser.error("--no-pedal-extend cannot be combined with --pedal-extend-threshold")
    min_gap = getattr(args, "min_gap_frames", None)
    if min_gap is not None and min_gap < 0:
        parser.error(f"--min-gap-frames must be >= 0, got {min_gap}")
    ocf = getattr(args, "offset_confirm_frames", None)
    if ocf is not None and ocf < 0:
        parser.error(f"--offset-confirm-frames must be >= 0, got {ocf}")


class _TrackExplicitEnsembleMode(argparse.Action):
    """Store --ensemble-mode and record whether it was explicitly passed on the CLI."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, "_ensemble_mode_explicit", True)


def add_ensemble_cli_args(
    parser: argparse.ArgumentParser,
    *,
    default_mode: str = "all",
) -> None:
    """Add ``--ensemble-mode`` and ``--ensemble-member`` CLI arguments to ``parser``."""
    if default_mode not in VALID_ENSEMBLE_MODES:
        raise ValueError(f"default_mode must be one of {VALID_ENSEMBLE_MODES}, got {default_mode!r}")
    parser.add_argument(
        "--ensemble-mode",
        choices=VALID_ENSEMBLE_MODES,
        default=default_mode,
        action=_TrackExplicitEnsembleMode,
        help=(
            "How to run stacked M>=2 ensemble checkpoints: 'all' averages output probabilities "
            "across all M members (zero overhead for M=1 checkpoints), 'member' runs a single "
            f"member selected by --ensemble-member (default: {default_mode})."
        ),
    )
    parser.add_argument(
        "--ensemble-member",
        type=int,
        default=None,
        help=(
            "0-based ensemble member index to run when selecting a single member "
            "(implies --ensemble-mode member when --ensemble-mode is not explicitly set)."
        ),
    )


def resolve_ensemble_cli_args(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> Tuple[str, Optional[int]]:
    """Validate and resolve ``(ensemble_mode, ensemble_member)`` parsed from ``add_ensemble_cli_args``."""
    member = getattr(args, "ensemble_member", None)
    mode = str(getattr(args, "ensemble_mode", "all"))
    explicit_mode = bool(getattr(args, "_ensemble_mode_explicit", False))

    if member is not None:
        if member < 0:
            parser.error(f"--ensemble-member must be >= 0, got {member}")
        if explicit_mode and mode == "all":
            parser.error("--ensemble-member cannot be combined with --ensemble-mode all")
        mode = "member"
        args.ensemble_mode = mode

    if mode == "member":
        resolved_member = 0 if member is None else int(member)
        args.ensemble_member = resolved_member
        return mode, resolved_member
    return "all", None


_EVAL_DIAGNOSTICS_EXPORTS = frozenset(
    {
        "AggregatedMaskedSoftNoteDiagnostics",
        "AggregatedOffsetOracleDiagnostics",
        "AggregatedPedalCC64Diagnostics",
        "CC64_ALL_BUCKET_NAMES",
        "CC64_DISJOINT_BUCKETS",
        "EvaluationDiagnosticsReport",
        "LOUDNESS_CONTEXT_BUCKETS",
        "MaskedSoftNoteDiagnostics",
        "OFFSET_ORACLE_ROW_SPECS",
        "OVERTONE_PARTIAL_SEMITONES",
        "OffsetOracleDiagnostics",
        "OffsetOracleRow",
        "PedalBucketStats",
        "PedalCC64Diagnostics",
        "RecallBucketStats",
        "SOFT_VELOCITY_BIN_NAMES",
        "SOFT_VELOCITY_BINS",
        "SampleDiagnostics",
        "VALID_CC64_SOURCES",
        "aggregate_masked_soft_note_diagnostics",
        "aggregate_offset_oracle_diagnostics",
        "aggregate_pedal_cc64_diagnostics",
        "aggregate_sample_diagnostics",
        "build_key_release_pedal_extend_config",
        "compute_masked_soft_note_diagnostics",
        "compute_offset_oracle_diagnostics",
        "compute_pedal_cc64_diagnostics",
        "load_midi_cc64_frames",
        "parse_midi_cc64_events",
        "pedal_events_to_cc64_frames",
        "rasterize_cc64_frames",
        "score_stitched_probs_with_diagnostics",
    }
)


def __getattr__(name: str) -> Any:
    if name in _EVAL_DIAGNOSTICS_EXPORTS:
        import eval_diagnostics as _diag

        val = getattr(_diag, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals().keys()) | _EVAL_DIAGNOSTICS_EXPORTS)
