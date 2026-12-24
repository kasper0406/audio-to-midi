"""MAESTRO v3.0.0 dataset loader, MIDI-to-label converter, and co-training mixer.

Supports:
- Loading MAESTRO v3.0.0 metadata from ``maestro-v3.0.0.csv`` or ``maestro-v3.0.0.json``
  with split filtering (``train``, ``validation``, ``test``).
- Reading WAV or FLAC audio files (resampling to the model's sample rate via
  ``scipy.signal.resample_poly`` and applying per-piece stereo RMS normalization matching
  ``load_maestro_audio(..., normalize=True)`` and ``evaluate.py::_normalize_stereo_rms``,
  using the shared nominal ``0.05`` quiet cutoff — compared in ``float64`` in Python vs an
  ``f32`` literal in Rust — and ``sqrt(1 / variance)`` unit-RMS scaling formula as
  ``rust-plugins/src/python.rs::normalize_stereo_samples``).
- Multi-track MIDI parsing via ``labels.parse_midi_file`` with tempo-map integration,
  velocity-0 note-off handling, continuous MIDI velocities, and CC64 sustain pedal intervals.
- Converting parsed MIDI notes and sustain pedal intervals into the repository's packed
  ``(T, 444)`` factored target layout via ``labels.build_factored_targets`` (matching
  ``rust-plugins/src/python.rs::convert_notes_and_pedals_to_frame_events`` for SwiftMidiBouncer), with
  ``pedal_mask = 1.0`` on all valid frames and attack-only ``velocity_mask``.
- Co-training on MAESTRO + SwiftMidiBouncer with a configurable per-sample mixing ratio.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass, field, replace
try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple
import warnings
import zipfile

import grain.python as grain
import modelutil
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from audio_to_midi_dataset import (
    AudioToMidiDatasetLoader,
    MIDI_EVENT_VOCCAB_SIZE,
    MODEL_AUDIO_LENGTH,
    SINC_HALF_WIDTH,
    resample_tuning_jitter_window_stereo,
)
from eval_metrics import NoteList, NUM_PIANO_KEYS, PIANO_MAX_MIDI, PIANO_MIN_MIDI
from grain_loader import (
    TransformSettings,
    create_dataset_loader,
    derive_crop_start_sample,
    derive_deterministic_seed,
    rebatch_chunks,
)
from labels import (
    FRAME_SLICE,
    KEY_FRAME_SLICE,
    KEY_OFFSET_SLICE,
    OFFSET_SLICE,
    ONSET_SLICE,
    PACKED_HEAD_DIM,
    PACKED_TARGET_DIM,
    PACKED_TARGET_WITH_KEY_RELEASE_DIM,
    PEDAL_MASK_INDEX,
    PEDAL_OFFSET,
    PEDAL_SLICE,
    TUNING_JITTER_DEFAULT_MAX_CENTS,
    VELOCITY_MASK_OFFSET,
    VELOCITY_MASK_SLICE,
    VELOCITY_SLICE,
    EventIntervalIndex,
    NoteEvent as LabelNoteEvent,
    PedalEvent as LabelPedalEvent,
    SampleGridSpec,
    build_factored_targets,
    compute_jittered_backing_frames,
    normalize_velocity,
    parse_midi_file as labels_parse_midi_file,
    parse_sample_window_grid,
    resolve_jittered_window_bounds,
    sample_tuning_jitter_ratio,
    sample_window_grid_bounds_sec,
    window_event_query_bounds,
)

DEFAULT_MIDI_TEMPO_US = 500_000  # 120 BPM
SUSTAIN_PEDAL_CC = 64
SUSTAIN_PEDAL_THRESHOLD = 64
DEFAULT_RMS_CHUNK_SAMPLES = 65_536
RMS_CACHE_SCHEMA_VERSION = 2
MIDI_CACHE_SCHEMA_VERSION = 2
_RUST_TARGET_INDEX_GRID_MODE: Optional[str] = None
_RUST_TARGET_INDEX_JITTER_GRID_SUPPORTED: Optional[bool] = None
_WARNED_LEGACY_MAESTRO_TARGET_INDEX = False
_WARNED_LEGACY_MAESTRO_JITTER_GRID = False


def _file_fingerprint(file_path: Path) -> Optional[Tuple[str, int, int]]:
    """Return ``(resolved_path, size_bytes, mtime_ns)`` for a file, or ``None`` if unreadable."""
    try:
        resolved = file_path.resolve()
        st = resolved.stat()
        return str(resolved), int(st.st_size), int(st.st_mtime_ns)
    except OSError:
        return None


_audio_file_fingerprint = _file_fingerprint


@dataclass(frozen=True)
class MaestroEntry:
    """Single performance record from MAESTRO v3.0.0 metadata."""

    canonical_composer: str
    canonical_title: str
    split: str
    year: int
    midi_path: Path
    audio_path: Path
    duration: float
    entry_id: str


@dataclass(frozen=True)
class MidiNote:
    """Single piano note event in absolute seconds."""

    onset_sec: float
    offset_sec: float
    pitch: int  # MIDI pitch 21..108
    velocity: int  # MIDI velocity 1..127


@dataclass(frozen=True)
class PedalEvent:
    """Raw MIDI sustain pedal (CC64) event in absolute seconds."""

    time_sec: float
    value: int  # 0..127


@dataclass
class ParsedMidi:
    """Parsed MIDI notes and sustain pedal (CC64) data backed by ``labels.parse_midi_file``."""

    notes: List[MidiNote]
    pedal_events: List[PedalEvent]
    pedal_intervals: Sequence[Tuple[float, float]]
    duration_sec: float
    label_notes: Sequence[LabelNoteEvent] = field(default_factory=tuple)
    label_pedals: Sequence[LabelPedalEvent] = field(default_factory=tuple)
    has_pedal: bool = True
    _sustain_extended_label_notes: Optional[Tuple[LabelNoteEvent, ...]] = field(
        default=None, init=False, repr=False, compare=False
    )
    _sustain_source: Optional[Tuple[Tuple[LabelNoteEvent, ...], Tuple[Tuple[float, float], ...]]] = field(
        default=None, init=False, repr=False, compare=False
    )
    _raw_note_index: Optional[EventIntervalIndex] = field(
        default=None, init=False, repr=False, compare=False
    )
    _raw_note_index_source: Optional[Tuple[LabelNoteEvent, ...]] = field(
        default=None, init=False, repr=False, compare=False
    )
    _sustain_note_index: Optional[EventIntervalIndex] = field(
        default=None, init=False, repr=False, compare=False
    )
    _sustain_note_index_source: Optional[Tuple[LabelNoteEvent, ...]] = field(
        default=None, init=False, repr=False, compare=False
    )
    _pedal_index: Optional[EventIntervalIndex] = field(
        default=None, init=False, repr=False, compare=False
    )
    _pedal_index_source: Optional[Tuple[LabelPedalEvent, ...]] = field(
        default=None, init=False, repr=False, compare=False
    )
    _rust_target_index: Optional[object] = field(
        default=None, init=False, repr=False, compare=False
    )
    _rust_target_index_source: Optional[Tuple[object, ...]] = field(
        default=None, init=False, repr=False, compare=False
    )

    def __getstate__(self) -> Dict[str, object]:
        state = dict(self.__dict__)
        state["_rust_target_index"] = None
        state["_rust_target_index_source"] = None
        return state

    def _get_rust_target_index(self) -> Optional[object]:
        idx_cls = getattr(modelutil, "MaestroTargetIndex", None)
        if not callable(idx_cls):
            return None

        cached = getattr(self, "_rust_target_index", None)
        src = getattr(self, "_rust_target_index_source", None)
        has_pedal_b = bool(self.has_pedal)
        if (
            cached is not None
            and src is not None
            and isinstance(self.label_notes, tuple)
            and isinstance(self.label_pedals, tuple)
            and isinstance(self.pedal_intervals, tuple)
            and src[0] is self.label_notes
            and src[1] is self.label_pedals
            and src[2] is self.pedal_intervals
            and src[3] == has_pedal_b
        ):
            return cached

        notes_tuple = (
            self.label_notes if isinstance(self.label_notes, tuple) else tuple(self.label_notes)
        )
        pedals_tuple = (
            self.label_pedals if isinstance(self.label_pedals, tuple) else tuple(self.label_pedals)
        )
        sustain_tuple = (
            self.pedal_intervals
            if isinstance(self.pedal_intervals, tuple)
            else tuple((float(s), float(e)) for s, e in self.pedal_intervals)
        )
        if (
            cached is not None
            and src is not None
            and src[3] == has_pedal_b
            and src[0] == notes_tuple
            and src[1] == pedals_tuple
            and src[2] == sustain_tuple
        ):
            return cached

        if notes_tuple:
            notes_arr = np.array(
                [[n.onset_sec, n.offset_sec, float(n.key), n.velocity] for n in notes_tuple],
                dtype=np.float64,
            )
        else:
            notes_arr = np.zeros((0, 4), dtype=np.float64)

        if pedals_tuple:
            pedals_arr = np.array(
                [[p.onset_sec, p.offset_sec, p.value] for p in pedals_tuple],
                dtype=np.float64,
            )
        else:
            pedals_arr = np.zeros((0, 3), dtype=np.float64)

        if sustain_tuple:
            sustain_arr = np.array(
                [[float(s), float(e)] for s, e in sustain_tuple],
                dtype=np.float64,
            )
        else:
            sustain_arr = np.zeros((0, 2), dtype=np.float64)

        rust_idx = idx_cls(notes_arr, pedals_arr, sustain_arr, has_pedal_b)
        self._rust_target_index = rust_idx
        self._rust_target_index_source = (notes_tuple, pedals_tuple, sustain_tuple, has_pedal_b)
        return rust_idx

    def __post_init__(self) -> None:
        if not self.label_notes and self.notes:
            self.label_notes = tuple(
                LabelNoteEvent(
                    onset_sec=n.onset_sec,
                    offset_sec=n.offset_sec,
                    key=n.pitch - PIANO_MIN_MIDI,
                    velocity=normalize_velocity(n.velocity),
                )
                for n in self.notes
                if PIANO_MIN_MIDI <= n.pitch <= PIANO_MAX_MIDI
            )
        else:
            self.label_notes = tuple(self.label_notes)

        self.pedal_intervals = tuple((float(s), float(e)) for s, e in self.pedal_intervals)

        if not self.label_pedals and self.pedal_intervals:
            self.label_pedals = tuple(
                LabelPedalEvent(onset_sec=start, offset_sec=end, value=1.0)
                for start, end in self.pedal_intervals
            )
        else:
            self.label_pedals = tuple(self.label_pedals)

    def _get_sustain_extended_label_notes(self) -> Tuple[LabelNoteEvent, ...]:
        cached = getattr(self, "_sustain_extended_label_notes", None)
        sustain_src = getattr(self, "_sustain_source", None)
        if (
            cached is not None
            and sustain_src is not None
            and isinstance(self.label_notes, tuple)
            and isinstance(self.pedal_intervals, tuple)
            and sustain_src[0] is self.label_notes
            and sustain_src[1] is self.pedal_intervals
        ):
            return cached

        notes_tuple = self.label_notes if isinstance(self.label_notes, tuple) else tuple(self.label_notes)
        pedals_tuple = (
            self.pedal_intervals
            if isinstance(self.pedal_intervals, tuple)
            else tuple(self.pedal_intervals)
        )
        if cached is not None and sustain_src is not None:
            if sustain_src[0] == notes_tuple and sustain_src[1] == pedals_tuple:
                return cached

        if not notes_tuple or not pedals_tuple:
            result = tuple(
                sorted(notes_tuple, key=lambda n: (n.onset_sec, n.key, n.offset_sec))
            )
            self._sustain_extended_label_notes = result
            self._sustain_source = (notes_tuple, pedals_tuple)
            self._sustain_note_index = None
            self._sustain_note_index_source = None
            return result

        # Fast O(log P) lookup when pedal intervals are strictly sorted and non-overlapping;
        # otherwise fall back to exact linear scan preserving first-match semantics.
        is_strictly_sorted_disjoint = True
        prev_end = -math.inf
        ped_starts: List[float] = []
        for ps, pe in pedals_tuple:
            if ps <= prev_end or pe < ps:
                is_strictly_sorted_disjoint = False
                break
            ped_starts.append(ps)
            prev_end = pe

        notes_by_key: Dict[int, List[LabelNoteEvent]] = defaultdict(list)
        for n in notes_tuple:
            notes_by_key[n.key].append(n)

        extended: List[LabelNoteEvent] = []
        for key, key_notes in notes_by_key.items():
            key_notes.sort(key=lambda n: n.onset_sec)
            for idx, note in enumerate(key_notes):
                new_offset = note.offset_sec
                if is_strictly_sorted_disjoint:
                    p_idx = bisect_right(ped_starts, note.offset_sec) - 1
                    if p_idx >= 0:
                        ped_start, ped_end = pedals_tuple[p_idx]
                        if ped_start <= note.offset_sec <= ped_end and ped_end > new_offset:
                            new_offset = ped_end
                else:
                    for ped_start, ped_end in pedals_tuple:
                        if ped_start <= note.offset_sec <= ped_end:
                            new_offset = max(new_offset, ped_end)
                            break
                if idx + 1 < len(key_notes):
                    next_onset = key_notes[idx + 1].onset_sec
                    if new_offset > next_onset:
                        new_offset = max(note.offset_sec, next_onset)
                extended.append(
                    LabelNoteEvent(
                        onset_sec=note.onset_sec,
                        offset_sec=new_offset,
                        key=key,
                        velocity=note.velocity,
                    )
                )

        extended.sort(key=lambda n: (n.onset_sec, n.key, n.offset_sec))
        result = tuple(extended)
        self._sustain_extended_label_notes = result
        self._sustain_source = (notes_tuple, pedals_tuple)
        self._sustain_note_index = None
        self._sustain_note_index_source = None
        return result

    def _get_note_index(self, *, apply_sustain: bool) -> EventIntervalIndex:
        if apply_sustain:
            sustain_notes = self._get_sustain_extended_label_notes()
            idx = getattr(self, "_sustain_note_index", None)
            src = getattr(self, "_sustain_note_index_source", None)
            if idx is not None and src is sustain_notes:
                return idx
            idx = EventIntervalIndex.from_notes(sustain_notes, pre_sorted=True)
            self._sustain_note_index = idx
            self._sustain_note_index_source = sustain_notes
            return idx

        idx = getattr(self, "_raw_note_index", None)
        src = getattr(self, "_raw_note_index_source", None)
        if idx is not None and isinstance(self.label_notes, tuple) and src is self.label_notes:
            return idx
        notes_tuple = self.label_notes if isinstance(self.label_notes, tuple) else tuple(self.label_notes)
        if idx is not None and src is not None and src == notes_tuple:
            return idx
        idx = EventIntervalIndex.from_notes(notes_tuple, pre_sorted=False)
        self._raw_note_index = idx
        self._raw_note_index_source = notes_tuple
        return idx

    def _get_pedal_index(self) -> EventIntervalIndex:
        idx = getattr(self, "_pedal_index", None)
        src = getattr(self, "_pedal_index_source", None)
        if idx is not None and isinstance(self.label_pedals, tuple) and src is self.label_pedals:
            return idx
        pedals_tuple = (
            self.label_pedals if isinstance(self.label_pedals, tuple) else tuple(self.label_pedals)
        )
        if idx is not None and src is not None and src == pedals_tuple:
            return idx
        idx = EventIntervalIndex.from_pedals(pedals_tuple, pre_sorted=False)
        self._pedal_index = idx
        self._pedal_index_source = pedals_tuple
        return idx

    def prepare_indexes(
        self,
        *,
        apply_sustain: bool = True,
        include_finger_release: bool = False,
    ) -> None:
        """Eagerly build sorted interval indexes for fast exact window slicing."""
        if self._get_rust_target_index() is not None:
            return
        self._get_note_index(apply_sustain=apply_sustain)
        if include_finger_release and apply_sustain:
            self._get_note_index(apply_sustain=False)
        self._get_pedal_index()

    def sustain_extended_label_notes(self) -> List[LabelNoteEvent]:
        """Extend ``labels.NoteEvent`` offsets while sustain pedal (CC64 >= 64) is held.

        Follows the standard MAESTRO / Kong et al. convention: if a note ends while
        the sustain pedal is depressed, its offset is extended until either the pedal
        is released or the same pitch is struck again. The computed result is cached
        lazily on the ``ParsedMidi`` instance so repeated window queries avoid rescanning.
        """
        return list(self._get_sustain_extended_label_notes())

    def sustain_extended_notes(self) -> List[MidiNote]:
        """Extend ``MidiNote`` offsets while sustain pedal (CC64 >= 64) is held."""
        return [
            MidiNote(
                onset_sec=n.onset_sec,
                offset_sec=n.offset_sec,
                pitch=n.midi_key,
                velocity=n.midi_velocity,
            )
            for n in self.sustain_extended_label_notes()
        ]

    def to_note_list(
        self,
        *,
        apply_sustain: bool = False,
        include_velocity: bool = True,
        max_duration_sec: Optional[float] = None,
    ) -> NoteList:
        """Convert parsed MIDI notes to an ``eval_metrics.NoteList`` for ``mir_eval``."""
        source_notes = self.sustain_extended_notes() if apply_sustain else self.notes
        intervals: List[List[float]] = []
        pitches: List[float] = []
        velocities: List[float] = []

        for n in source_notes:
            onset = n.onset_sec
            offset = n.offset_sec
            if max_duration_sec is not None:
                if onset >= max_duration_sec:
                    continue
                offset = min(offset, max_duration_sec)
            if offset <= onset:
                continue
            intervals.append([onset, offset])
            pitches.append(float(n.pitch))
            if include_velocity:
                velocities.append(float(n.velocity))

        if not intervals:
            return NoteList.empty(with_velocity=include_velocity)

        return NoteList.from_midi_notes(
            intervals=np.asarray(intervals, dtype=np.float64),
            midi_pitches=np.asarray(pitches, dtype=np.float64),
            velocities=np.asarray(velocities, dtype=np.float64) if include_velocity else None,
        )

    def _to_frame_events_python(
        self,
        num_frames: int,
        start_frame: int,
        duration_per_frame: float,
        *,
        num_frames_with_backing_samples: Optional[int] = None,
        apply_sustain: bool = False,
        include_finger_release: bool = False,
        window_start_sec: Optional[float] = None,
        sample_grid: Optional[SampleGridSpec] = None,
    ) -> np.ndarray:
        """Pure-Python reference rasterizer via ``EventIntervalIndex`` + ``build_factored_targets``."""
        if duration_per_frame <= 0:
            raise ValueError(f"duration_per_frame must be positive, got {duration_per_frame}")

        target_dim = (
            PACKED_TARGET_WITH_KEY_RELEASE_DIM if include_finger_release else PACKED_TARGET_DIM
        )
        parsed_grid = (
            parse_sample_window_grid(sample_grid) if sample_grid is not None else None
        )
        valid_frames = (
            num_frames
            if num_frames_with_backing_samples is None
            else max(0, min(int(num_frames_with_backing_samples), int(num_frames)))
        )
        if valid_frames <= 0:
            return np.zeros((num_frames, target_dim), dtype=np.float32)

        resolved_end_sec: Optional[float] = None
        query_ratio = 1.0
        if parsed_grid is not None and parsed_grid[1] > 0 and parsed_grid[2] > 0 and num_frames > 0:
            g_start, g_sr, g_spw, g_ratio, _g_src_end = parsed_grid
            resolved_start_sec, resolved_end_sec = sample_window_grid_bounds_sec(
                g_start, g_sr, g_spw, num_frames, valid_frames, g_ratio
            )
            query_ratio = g_ratio
        elif parsed_grid is not None and parsed_grid[1] > 0:
            resolved_start_sec = float(parsed_grid[0]) / float(parsed_grid[1])
        elif window_start_sec is None:
            resolved_start_sec = float(start_frame) * float(duration_per_frame)
        else:
            resolved_start_sec = float(window_start_sec)
        if not math.isfinite(resolved_start_sec):
            raise ValueError(f"window_start_sec must be finite, got {window_start_sec}")

        (note_lo, note_hi), (pedal_lo, pedal_hi) = window_event_query_bounds(
            resolved_start_sec,
            valid_frames,
            duration_per_frame,
            window_end_sec=resolved_end_sec,
            ratio=query_ratio,
        )
        window_notes = self._get_note_index(apply_sustain=apply_sustain).query(note_lo, note_hi)
        window_pedals = self._get_pedal_index().query(pedal_lo, pedal_hi)

        primary = build_factored_targets(
            window_notes,
            num_frames=num_frames,
            duration_per_frame=duration_per_frame,
            pedals=window_pedals,
            has_pedal=self.has_pedal,
            window_start_sec=resolved_start_sec,
            valid_frames=valid_frames,
            pre_sorted=True,
            sample_grid=sample_grid,
        )
        if not include_finger_release:
            return primary

        if apply_sustain and self.pedal_intervals:
            raw_notes = self._get_note_index(apply_sustain=False).query(note_lo, note_hi)
            raw = build_factored_targets(
                raw_notes,
                num_frames=num_frames,
                duration_per_frame=duration_per_frame,
                pedals=window_pedals,
                has_pedal=self.has_pedal,
                window_start_sec=resolved_start_sec,
                valid_frames=valid_frames,
                pre_sorted=True,
                sample_grid=sample_grid,
            )
            key_offset = raw[:, OFFSET_SLICE]
            key_frame = raw[:, FRAME_SLICE]
        else:
            key_offset = primary[:, OFFSET_SLICE]
            key_frame = primary[:, FRAME_SLICE]
        return np.concatenate([primary, key_offset, key_frame], axis=-1)

    def to_frame_events(
        self,
        num_frames: int,
        start_frame: int,
        duration_per_frame: float,
        *,
        num_frames_with_backing_samples: Optional[int] = None,
        apply_sustain: bool = False,
        include_finger_release: bool = False,
        window_start_sec: Optional[float] = None,
        sample_grid: Optional[SampleGridSpec] = None,
    ) -> np.ndarray:
        """Convert parsed notes and sustain pedal into packed ``(num_frames, 444)`` factored targets
        (or ``(num_frames, 620)`` when ``include_finger_release=True``, appending raw un-extended
        ``[key_offset(88), key_frame(88)]``).

        Uses the single-pass Rust ``modelutil.MaestroTargetIndex`` when available (falling back
        transparently to ``_to_frame_events_python`` with a one-time warning when ``modelutil``
        is absent/stubbed or predates ``window_start_sec``/``sample_grid``).
        """
        global _RUST_TARGET_INDEX_GRID_MODE, _RUST_TARGET_INDEX_JITTER_GRID_SUPPORTED
        global _WARNED_LEGACY_MAESTRO_TARGET_INDEX, _WARNED_LEGACY_MAESTRO_JITTER_GRID
        if duration_per_frame <= 0:
            raise ValueError(f"duration_per_frame must be positive, got {duration_per_frame}")
        if window_start_sec is not None and not math.isfinite(float(window_start_sec)):
            raise ValueError(f"window_start_sec must be finite, got {window_start_sec}")

        parsed_grid = (
            parse_sample_window_grid(sample_grid) if sample_grid is not None else None
        )
        rust_idx = self._get_rust_target_index()
        if rust_idx is not None:
            backing_arg = (
                None
                if num_frames_with_backing_samples is None
                else int(num_frames_with_backing_samples)
            )
            if window_start_sec is None and parsed_grid is None:
                return rust_idx.to_frame_events(
                    int(num_frames),
                    int(start_frame),
                    float(duration_per_frame),
                    backing_arg,
                    bool(apply_sustain),
                    bool(include_finger_release),
                )
            if _RUST_TARGET_INDEX_GRID_MODE != "legacy":
                sec_arg = (
                    float(parsed_grid[0]) / float(parsed_grid[1])
                    if (window_start_sec is None and parsed_grid is not None and parsed_grid[1] > 0)
                    else None if window_start_sec is None else float(window_start_sec)
                )
                is_jitter_grid = False
                if parsed_grid is None:
                    grid_arg: Optional[Tuple[object, ...]] = None
                else:
                    g_start, g_sr, g_spw, g_ratio, g_src_end = parsed_grid
                    if g_ratio == 1.0 and g_src_end is None:
                        grid_arg = (g_start, g_sr, g_spw)
                    elif g_src_end is None:
                        grid_arg = (g_start, g_sr, g_spw, g_ratio)
                        is_jitter_grid = True
                    else:
                        grid_arg = (g_start, g_sr, g_spw, g_ratio, g_src_end)
                        is_jitter_grid = True

                if grid_arg is not None and _RUST_TARGET_INDEX_GRID_MODE in (None, "grid"):
                    if not is_jitter_grid or _RUST_TARGET_INDEX_JITTER_GRID_SUPPORTED is not False:
                        try:
                            out = rust_idx.to_frame_events(
                                int(num_frames),
                                int(start_frame),
                                float(duration_per_frame),
                                backing_arg,
                                bool(apply_sustain),
                                bool(include_finger_release),
                                sec_arg,
                                grid_arg,
                            )
                            _RUST_TARGET_INDEX_GRID_MODE = "grid"
                            if is_jitter_grid:
                                _RUST_TARGET_INDEX_JITTER_GRID_SUPPORTED = True
                            return out
                        except (TypeError, ValueError) as exc:
                            if is_jitter_grid and (
                                isinstance(exc, TypeError)
                                or "expected tuple of length" in str(exc)
                            ):
                                _RUST_TARGET_INDEX_JITTER_GRID_SUPPORTED = False
                                if not _WARNED_LEGACY_MAESTRO_JITTER_GRID:
                                    _WARNED_LEGACY_MAESTRO_JITTER_GRID = True
                                    warnings.warn(
                                        "Installed 'modelutil.MaestroTargetIndex' predates tuning-jitter "
                                        "sample_grid ratio tuple; using Python EventIntervalIndex target "
                                        "rasterizer for jittered windows (rebuild rust-plugins via maturin).",
                                        RuntimeWarning,
                                        stacklevel=2,
                                    )
                            elif isinstance(exc, TypeError) and not is_jitter_grid:
                                _RUST_TARGET_INDEX_GRID_MODE = "legacy"
                            else:
                                raise
                elif grid_arg is None and sec_arg is not None and _RUST_TARGET_INDEX_GRID_MODE != "legacy":
                    try:
                        out = rust_idx.to_frame_events(
                            int(num_frames),
                            int(start_frame),
                            float(duration_per_frame),
                            backing_arg,
                            bool(apply_sustain),
                            bool(include_finger_release),
                            sec_arg,
                        )
                        if _RUST_TARGET_INDEX_GRID_MODE is None:
                            _RUST_TARGET_INDEX_GRID_MODE = "sec"
                        return out
                    except TypeError:
                        _RUST_TARGET_INDEX_GRID_MODE = "legacy"

            if _RUST_TARGET_INDEX_GRID_MODE == "legacy" and not _WARNED_LEGACY_MAESTRO_TARGET_INDEX:
                _WARNED_LEGACY_MAESTRO_TARGET_INDEX = True
                warnings.warn(
                    "Installed 'modelutil.MaestroTargetIndex' predates shifted sample-crop "
                    "arguments; using Python EventIntervalIndex target rasterizer for shifted "
                    "training crops (rebuild rust-plugins via maturin for native Rust speed).",
                    RuntimeWarning,
                    stacklevel=2,
                )

        return self._to_frame_events_python(
            num_frames,
            start_frame,
            duration_per_frame,
            num_frames_with_backing_samples=num_frames_with_backing_samples,
            apply_sustain=apply_sustain,
            include_finger_release=include_finger_release,
            window_start_sec=window_start_sec,
            sample_grid=sample_grid,
        )

    def to_pedal_frames(
        self,
        num_frames: int,
        start_frame: int,
        duration_per_frame: float,
        *,
        num_frames_with_backing_samples: Optional[int] = None,
        binary: bool = False,
        window_start_sec: Optional[float] = None,
        ratio: float = 1.0,
    ) -> np.ndarray:
        """Rasterize sustain pedal (CC64) onto ``(num_frames,)`` float32 in ``[0, 1]``.

        When ``binary=False`` (default), outputs normalized pedal values ``cc64 / 127.0``; when
        ``binary=True``, outputs ``1.0`` where ``cc64 >= 64`` and ``0.0`` otherwise.
        """
        if duration_per_frame <= 0:
            raise ValueError(f"duration_per_frame must be positive, got {duration_per_frame}")
        if window_start_sec is not None and not math.isfinite(float(window_start_sec)):
            raise ValueError(f"window_start_sec must be finite, got {window_start_sec}")
        if isinstance(ratio, (bool, np.bool_)):
            raise ValueError("ratio must be a finite positive float, not bool")
        r = float(ratio)
        if not math.isfinite(r) or r <= 0.0:
            raise ValueError(f"ratio must be finite and positive, got {ratio!r}")

        backing_limit = (
            num_frames if num_frames_with_backing_samples is None else int(num_frames_with_backing_samples)
        )
        active_limit = min(num_frames, backing_limit)
        pedal = np.zeros((num_frames,), dtype=np.float32)
        if active_limit <= 0 or not self.pedal_events:
            return pedal

        event_times = np.array([ev.time_sec for ev in self.pedal_events], dtype=np.float64)
        event_vals = np.array([ev.value for ev in self.pedal_events], dtype=np.float32)

        if r == 1.0:
            if window_start_sec is None:
                frame_times = (
                    np.arange(active_limit, dtype=np.float64) + float(start_frame)
                ) * duration_per_frame
            else:
                frame_times = (
                    float(window_start_sec)
                    + np.arange(active_limit, dtype=np.float64) * duration_per_frame
                )
        else:
            eff_start_sec = (
                float(start_frame) * duration_per_frame
                if window_start_sec is None
                else float(window_start_sec)
            )
            frame_times = (
                eff_start_sec
                + np.arange(active_limit, dtype=np.float64) * (duration_per_frame * r)
            )
        # Latest CC64 event at or before each frame timestamp
        indices = np.searchsorted(event_times, frame_times, side="right") - 1
        valid = indices >= 0
        if np.any(valid):
            vals = event_vals[indices[valid]]
            if binary:
                pedal[:active_limit][valid] = (vals >= SUSTAIN_PEDAL_THRESHOLD).astype(np.float32)
            else:
                pedal[:active_limit][valid] = np.clip(vals / 127.0, 0.0, 1.0)
        return pedal


def _build_parsed_midi_from_labels(
    label_notes: Sequence[LabelNoteEvent],
    label_pedals: Sequence[LabelPedalEvent],
    has_pedal: bool,
) -> ParsedMidi:
    """Construct a canonical ``ParsedMidi`` from normalized ``labels`` note & pedal sequences."""
    notes = [
        MidiNote(
            onset_sec=n.onset_sec,
            offset_sec=n.offset_sec,
            pitch=n.midi_key,
            velocity=n.midi_velocity,
        )
        for n in label_notes
    ]
    pedal_intervals = [(p.onset_sec, p.offset_sec) for p in label_pedals]
    pedal_events: List[PedalEvent] = []
    for p in label_pedals:
        down_val = int(min(max(int(math.floor(p.value * 127.0 + 0.5)), 0), 127))
        pedal_events.append(PedalEvent(time_sec=p.onset_sec, value=down_val))
        pedal_events.append(PedalEvent(time_sec=p.offset_sec, value=0))
    pedal_events.sort(key=lambda ev: ev.time_sec)

    end_times = [n.offset_sec for n in label_notes] + [p.offset_sec for p in label_pedals]
    duration_sec = max(end_times) if end_times else 0.0

    return ParsedMidi(
        notes=notes,
        pedal_events=pedal_events,
        pedal_intervals=pedal_intervals,
        duration_sec=duration_sec,
        label_notes=tuple(label_notes),
        label_pedals=tuple(label_pedals),
        has_pedal=bool(has_pedal),
    )


def parse_midi_file(
    midi_path: Path | str,
    *,
    pedal_threshold: int = SUSTAIN_PEDAL_THRESHOLD,
) -> ParsedMidi:
    """Parse a MIDI file using ``labels.parse_midi_file`` for factored targets and evaluation.

    Delegates MIDI track merging, tempo-map integration, velocity-0 note-off handling,
    88-key range filtering (MIDI 21..108), and CC64 sustain pedal interval extraction
    to ``labels.parse_midi_file`` so MAESTRO labels share the exact same parser as the
    rest of the factored-head pipeline.
    """
    label_notes, label_pedals, has_pedal = labels_parse_midi_file(
        midi_path, pedal_threshold=pedal_threshold
    )
    return _build_parsed_midi_from_labels(label_notes, label_pedals, has_pedal)


def _parse_midi_with_fingerprint(
    midi_path: Path,
) -> Tuple[Optional[Tuple[str, int, int]], ParsedMidi]:
    """Parse ``midi_path`` while verifying its ``(resolved_path, size, mtime_ns)`` is stable across the read."""
    for _ in range(3):
        fp_before = _file_fingerprint(midi_path)
        parsed = parse_midi_file(midi_path)
        fp_after = _file_fingerprint(midi_path)
        if fp_before is not None and fp_before == fp_after:
            return fp_after, parsed
        if fp_before is None and fp_after is None:
            return None, parsed
    return None, parse_midi_file(midi_path)


def _parsed_midi_to_cache_record(
    fp: Tuple[str, int, int],
    parsed: ParsedMidi,
) -> Dict[str, object]:
    """Convert a ``(fingerprint, ParsedMidi)`` pair into plain numeric arrays for non-pickle storage."""
    _resolved_key, size, mtime_ns = fp
    notes_seq = parsed.label_notes
    if notes_seq:
        notes_arr = np.array(
            [[n.onset_sec, n.offset_sec, float(n.key), n.velocity] for n in notes_seq],
            dtype=np.float64,
        )
    else:
        notes_arr = np.zeros((0, 4), dtype=np.float64)

    pedals_seq = parsed.label_pedals
    if pedals_seq:
        pedals_arr = np.array(
            [[p.onset_sec, p.offset_sec, p.value] for p in pedals_seq],
            dtype=np.float64,
        )
    else:
        pedals_arr = np.zeros((0, 3), dtype=np.float64)

    return {
        "size": int(size),
        "mtime_ns": int(mtime_ns),
        "has_pedal": bool(parsed.has_pedal),
        "notes": notes_arr,
        "pedals": pedals_arr,
    }


def _parsed_midi_from_cache_record(record: Dict[str, object]) -> Optional[ParsedMidi]:
    """Reconstruct ``ParsedMidi`` from a validated non-pickle numeric cache record."""
    notes_arr = record.get("notes")
    pedals_arr = record.get("pedals")
    has_pedal = record.get("has_pedal")
    if (
        not isinstance(has_pedal, bool)
        or not isinstance(notes_arr, np.ndarray)
        or not isinstance(pedals_arr, np.ndarray)
        or notes_arr.ndim != 2
        or notes_arr.shape[1] != 4
        or pedals_arr.ndim != 2
        or pedals_arr.shape[1] != 3
    ):
        return None
    if notes_arr.size > 0 and not np.all(np.isfinite(notes_arr)):
        return None
    if pedals_arr.size > 0 and not np.all(np.isfinite(pedals_arr)):
        return None

    label_notes: List[LabelNoteEvent] = []
    for onset, offset, key_f, vel in notes_arr.tolist():
        key = int(round(key_f))
        if not (0 <= key < NUM_PIANO_KEYS):
            continue
        label_notes.append(
            LabelNoteEvent(
                onset_sec=float(onset),
                offset_sec=float(offset),
                key=key,
                velocity=float(vel),
            )
        )

    label_pedals = [
        LabelPedalEvent(onset_sec=float(onset), offset_sec=float(offset), value=float(val))
        for onset, offset, val in pedals_arr.tolist()
    ]
    return _build_parsed_midi_from_labels(label_notes, label_pedals, has_pedal)


def _read_midi_cache_payload(cache_path: Path) -> Dict[str, Dict[str, object]]:
    """Load validated MIDI cache records from a non-executable NPZ archive (``allow_pickle=False``)."""
    if not cache_path.exists():
        return {}
    try:
        with np.load(str(cache_path), allow_pickle=False) as npz:
            if not isinstance(npz, np.lib.npyio.NpzFile):
                return {}
            if "meta_json" not in npz or "notes" not in npz or "pedals" not in npz:
                return {}
            meta_bytes = npz["meta_json"]
            notes_all = npz["notes"]
            pedals_all = npz["pedals"]
            if (
                meta_bytes.dtype != np.uint8
                or notes_all.dtype != np.float64
                or notes_all.ndim != 2
                or notes_all.shape[1] != 4
                or pedals_all.dtype != np.float64
                or pedals_all.ndim != 2
                or pedals_all.shape[1] != 3
            ):
                return {}
            meta = json.loads(meta_bytes.tobytes().decode("utf-8"))
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        EOFError,
        zipfile.BadZipFile,
        json.JSONDecodeError,
        UnicodeDecodeError,
    ):
        return {}

    if not isinstance(meta, dict):
        return {}
    version = meta.get("version")
    if isinstance(version, bool) or version != MIDI_CACHE_SCHEMA_VERSION:
        return {}
    raw_entries = meta.get("entries")
    if not isinstance(raw_entries, dict):
        return {}

    total_notes = int(notes_all.shape[0])
    total_pedals = int(pedals_all.shape[0])
    records: Dict[str, Dict[str, object]] = {}
    for resolved_key, rec in raw_entries.items():
        if not isinstance(resolved_key, str) or not isinstance(rec, dict):
            continue
        size = rec.get("size")
        mtime_ns = rec.get("mtime_ns")
        has_pedal = rec.get("has_pedal")
        n0 = rec.get("note_start")
        n1 = rec.get("note_end")
        p0 = rec.get("pedal_start")
        p1 = rec.get("pedal_end")
        if (
            type(size) is not int
            or type(mtime_ns) is not int
            or type(has_pedal) is not bool
            or type(n0) is not int
            or type(n1) is not int
            or type(p0) is not int
            or type(p1) is not int
        ):
            continue
        if not (0 <= n0 <= n1 <= total_notes and 0 <= p0 <= p1 <= total_pedals):
            continue
        records[resolved_key] = {
            "size": size,
            "mtime_ns": mtime_ns,
            "has_pedal": has_pedal,
            "notes": np.array(notes_all[n0:n1], dtype=np.float64, copy=True),
            "pedals": np.array(pedals_all[p0:p1], dtype=np.float64, copy=True),
        }
    return records


def _write_midi_cache_payload(
    cache_path: Path,
    records: Dict[str, Dict[str, object]],
) -> None:
    """Atomically write validated MIDI cache records to a compressed non-pickle NPZ archive."""
    meta_entries: Dict[str, Dict[str, object]] = {}
    note_chunks: List[np.ndarray] = []
    pedal_chunks: List[np.ndarray] = []
    note_cursor = 0
    pedal_cursor = 0

    for resolved_key in sorted(records.keys()):
        rec = records[resolved_key]
        notes_arr = np.asarray(rec["notes"], dtype=np.float64).reshape(-1, 4)
        pedals_arr = np.asarray(rec["pedals"], dtype=np.float64).reshape(-1, 3)
        n_count = int(notes_arr.shape[0])
        p_count = int(pedals_arr.shape[0])
        if n_count > 0:
            note_chunks.append(notes_arr)
        if p_count > 0:
            pedal_chunks.append(pedals_arr)
        meta_entries[resolved_key] = {
            "size": int(rec["size"]),
            "mtime_ns": int(rec["mtime_ns"]),
            "has_pedal": bool(rec["has_pedal"]),
            "note_start": note_cursor,
            "note_end": note_cursor + n_count,
            "pedal_start": pedal_cursor,
            "pedal_end": pedal_cursor + p_count,
        }
        note_cursor += n_count
        pedal_cursor += p_count

    notes_all = (
        np.concatenate(note_chunks, axis=0) if note_chunks else np.zeros((0, 4), dtype=np.float64)
    )
    pedals_all = (
        np.concatenate(pedal_chunks, axis=0) if pedal_chunks else np.zeros((0, 3), dtype=np.float64)
    )
    meta_payload = {
        "version": MIDI_CACHE_SCHEMA_VERSION,
        "entries": meta_entries,
    }
    meta_bytes = np.frombuffer(
        json.dumps(meta_payload, separators=(",", ":"), sort_keys=True).encode("utf-8"),
        dtype=np.uint8,
    )

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(cache_path.parent),
            prefix=f".{cache_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            np.savez_compressed(
                tmp_fh,
                meta_json=meta_bytes,
                notes=notes_all,
                pedals=pedals_all,
            )
        os.replace(tmp_path, cache_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _resolve_maestro_audio_path(maestro_dir: Path, rel_audio: str) -> Path:
    """Resolve audio path, transparently supporting ``.wav`` and ``.flac``."""
    candidate = maestro_dir / rel_audio
    if candidate.exists():
        return candidate
    for alt_ext in (".flac", ".wav"):
        alt = candidate.with_suffix(alt_ext)
        if alt.exists():
            return alt
    return candidate


def _resolve_maestro_midi_path(maestro_dir: Path, rel_midi: str) -> Path:
    candidate = maestro_dir / rel_midi
    if candidate.exists():
        return candidate
    for alt_ext in (".midi", ".mid"):
        alt = candidate.with_suffix(alt_ext)
        if alt.exists():
            return alt
    return candidate


def find_maestro_metadata_file(maestro_dir: Path) -> Optional[Path]:
    """Locate the MAESTRO v3.0.0 metadata CSV or JSON file inside ``maestro_dir``."""
    root = Path(maestro_dir)
    for name in ("maestro-v3.0.0.csv", "maestro-v3.0.0.json"):
        candidate = root / name
        if candidate.exists():
            return candidate
    for pattern in ("maestro*.csv", "maestro*.json"):
        matches = sorted(root.glob(pattern))
        if matches:
            return matches[0]
    return None


def is_maestro_dir(dataset_dir: Path) -> bool:
    """Return True if ``dataset_dir`` contains a MAESTRO metadata CSV or JSON file."""
    return find_maestro_metadata_file(Path(dataset_dir)) is not None


def _parse_maestro_json_rows(raw_data: object) -> List[Dict[str, object]]:
    """Parse either MAESTRO's columnar-dict JSON or a list-of-dicts JSON."""
    if isinstance(raw_data, list):
        return [dict(row) for row in raw_data]
    if isinstance(raw_data, dict):
        # Official MAESTRO v3.0.0 JSON: {"split": {"0": "train", ...}, "midi_filename": {"0": ...}, ...}
        keys = list(raw_data.keys())
        if not keys or not isinstance(raw_data[keys[0]], dict):
            raise ValueError("Unsupported MAESTRO JSON structure")
        row_ids = sorted(raw_data[keys[0]].keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))
        rows: List[Dict[str, object]] = []
        for rid in row_ids:
            rows.append({col: raw_data[col][rid] for col in keys})
        return rows
    raise ValueError(f"Unsupported MAESTRO JSON root type: {type(raw_data)}")


def load_maestro_metadata(
    maestro_dir: Path,
    split: Optional[str] = None,
    metadata_file: Optional[Path] = None,
) -> List[MaestroEntry]:
    """Load MAESTRO v3.0.0 entries from metadata CSV or JSON, optionally filtered by split."""
    root = Path(maestro_dir)
    meta_path = Path(metadata_file) if metadata_file is not None else find_maestro_metadata_file(root)
    if meta_path is None or not meta_path.exists():
        raise FileNotFoundError(
            f"MAESTRO metadata CSV/JSON not found in {root}. "
            "Expected maestro-v3.0.0.csv or maestro-v3.0.0.json."
        )

    valid_splits = {"train", "validation", "test"}
    if split is not None and split not in valid_splits:
        raise ValueError(f"Invalid MAESTRO split {split!r}; expected one of {sorted(valid_splits)}")

    if meta_path.suffix.lower() == ".json":
        with open(meta_path, "r", encoding="utf-8") as fh:
            raw_rows = _parse_maestro_json_rows(json.load(fh))
    else:
        with open(meta_path, "r", encoding="utf-8", newline="") as fh:
            raw_rows = list(csv.DictReader(fh))

    entries: List[MaestroEntry] = []
    for row in raw_rows:
        row_split = str(row["split"]).strip()
        if split is not None and row_split != split:
            continue
        rel_midi = str(row["midi_filename"]).strip()
        rel_audio = str(row["audio_filename"]).strip()
        midi_path = _resolve_maestro_midi_path(root, rel_midi)
        audio_path = _resolve_maestro_audio_path(root, rel_audio)
        entry_id = str(Path(rel_midi).with_suffix(""))
        entries.append(
            MaestroEntry(
                canonical_composer=str(row.get("canonical_composer", "")).strip(),
                canonical_title=str(row.get("canonical_title", "")).strip(),
                split=row_split,
                year=int(row.get("year", 0)),
                midi_path=midi_path,
                audio_path=audio_path,
                duration=float(row.get("duration", 0.0)),
                entry_id=entry_id,
            )
        )

    return entries


def _normalize_stereo_rms(stereo: np.ndarray) -> np.ndarray:
    """Apply unit-RMS stereo normalization matching ``evaluate.py::_normalize_stereo_rms``.

    Uses the shared nominal ``0.05`` quiet cutoff (``max_abs <= 0.05`` in ``float64`` vs an
    ``f32`` literal in Rust) and ``sqrt(1 / variance)`` scaling formula as
    ``rust-plugins/src/python.rs::normalize_stereo_samples`` (in float64 accumulation and
    float32 output, independent of the Rust/FFmpeg decode/downmix/f16-rounding pipeline).
    """
    if stereo.size == 0:
        return stereo.astype(np.float32)
    max_abs = float(np.max(np.abs(stereo)))
    if max_abs <= 0.05 or not np.isfinite(max_abs):
        return stereo.astype(np.float32)
    variance = float(np.mean(stereo.astype(np.float64) ** 2))
    if variance <= 0.0 or not np.isfinite(variance):
        return stereo.astype(np.float32)
    return (stereo.astype(np.float64) * math.sqrt(1.0 / variance)).astype(np.float32)


_F32_TINY = float(np.finfo(np.float32).tiny)
_F32_MAX = float(np.finfo(np.float32).max)


def _apply_rms_scale(stereo: np.ndarray, scale: float, *, in_place: bool = False) -> np.ndarray:
    """Apply a scalar stereo RMS factor matching ``_normalize_stereo_rms`` and ``evaluate.py::_normalize_stereo_rms``."""
    if stereo.size == 0 or not math.isfinite(scale) or scale == 1.0:
        return np.asarray(stereo, dtype=np.float32)
    abs_scale = abs(float(scale))
    # Fall back to float64 if scale would overflow or underflow float32 (e.g. 1e-40 * 1e40)
    if (
        stereo.dtype == np.float64
        or abs_scale > _F32_MAX
        or (abs_scale > 0.0 and abs_scale < _F32_TINY)
    ):
        return (stereo.astype(np.float64) * float(scale)).astype(np.float32)
    scale_f32 = np.float32(scale)
    out = np.asarray(stereo, dtype=np.float32)
    if in_place and out is stereo and out.flags.writeable:
        np.multiply(out, scale_f32, out=out)
        return out
    return out * scale_f32


def _frames_to_stereo(data: np.ndarray) -> np.ndarray:
    """Convert soundfile ``(frames, channels)`` float32 array to C-contiguous ``(2, frames)`` stereo."""
    if data.shape[1] == 1:
        ch = np.ascontiguousarray(data[:, 0], dtype=np.float32)
        return np.stack([ch, ch], axis=0)
    if data.shape[1] >= 2:
        return np.ascontiguousarray(data[:, :2].T, dtype=np.float32)
    return np.zeros((2, 0), dtype=np.float32)


def _resampled_length(file_frames: int, file_sr: int, target_sample_rate: int) -> int:
    """Exact output sample count of ``scipy.signal.resample_poly`` for ``file_frames`` input frames."""
    if file_frames <= 0:
        return 0
    if int(file_sr) == int(target_sample_rate):
        return int(file_frames)
    gcd = math.gcd(int(file_sr), int(target_sample_rate))
    up = int(target_sample_rate) // gcd
    down = int(file_sr) // gcd
    return (int(file_frames) * up + down - 1) // down


@dataclass(frozen=True)
class MaestroWindowSpec:
    """Index entry identifying a single fixed-duration window within a MAESTRO performance."""

    entry_idx: int
    split_idx: int
    start_sample: int
    samples_to_copy: int
    file_sr: int
    file_frames: int
    file_channels: int

    @property
    def is_mono(self) -> bool:
        return self.file_channels == 1


def _probe_audio_info_with_status(
    entry: MaestroEntry, target_sample_rate: int
) -> Tuple[int, int, int, int, bool]:
    """Read audio header (without decoding) returning ``(sr, frames, channels, out_samples, probed_ok)``."""
    try:
        info = sf.info(str(entry.audio_path))
        file_sr = int(info.samplerate)
        file_frames = int(info.frames)
        file_channels = int(info.channels)
        probed_ok = True
    except Exception:
        file_sr = int(target_sample_rate)
        file_frames = max(0, int(round(entry.duration * target_sample_rate)))
        file_channels = 2
        probed_ok = False
    total_output_samples = _resampled_length(file_frames, file_sr, target_sample_rate)
    return file_sr, file_frames, file_channels, total_output_samples, probed_ok


def _probe_audio_info(entry: MaestroEntry, target_sample_rate: int) -> Tuple[int, int, int, int]:
    """Read audio header (without decoding) to obtain ``(file_sr, file_frames, channels, out_samples)``."""
    file_sr, file_frames, file_channels, total_output_samples, _ok = _probe_audio_info_with_status(
        entry, target_sample_rate
    )
    return file_sr, file_frames, file_channels, total_output_samples


def build_maestro_window_index(
    entries: Sequence[MaestroEntry],
    sample_rate: int = AudioToMidiDatasetLoader.SAMPLE_RATE,
    audio_duration: float = MODEL_AUDIO_LENGTH,
    *,
    audio_meta_cache: Optional[Dict[Path, Tuple[int, int, int]]] = None,
) -> List[MaestroWindowSpec]:
    """Build a flat ``(piece, window_start)`` index from audio headers / metadata without decoding audio."""
    samples_per_window = int(round(sample_rate * audio_duration))
    if samples_per_window <= 0:
        raise ValueError(f"samples_per_window must be positive, got {samples_per_window}")

    windows: List[MaestroWindowSpec] = []
    for entry_idx, entry in enumerate(entries):
        if audio_meta_cache is not None and entry.audio_path in audio_meta_cache:
            file_sr, file_frames, file_channels = audio_meta_cache[entry.audio_path]
            total_output_samples = _resampled_length(file_frames, file_sr, sample_rate)
        else:
            file_sr, file_frames, file_channels, total_output_samples, probed_ok = (
                _probe_audio_info_with_status(entry, sample_rate)
            )
            # Only cache verified SoundFile headers; never cache fabricated fallback metadata.
            if audio_meta_cache is not None and probed_ok:
                audio_meta_cache[entry.audio_path] = (file_sr, file_frames, file_channels)
        if total_output_samples <= 0:
            continue
        num_splits = int(math.ceil(total_output_samples / float(samples_per_window)))
        for split_idx in range(num_splits):
            start_sample = split_idx * samples_per_window
            samples_to_copy = min(samples_per_window, total_output_samples - start_sample)
            # Match Rust loader: skip trailing tail if <= half a window (unless it's the only window)
            if num_splits > 1 and samples_to_copy <= samples_per_window // 2:
                continue
            windows.append(
                MaestroWindowSpec(
                    entry_idx=entry_idx,
                    split_idx=split_idx,
                    start_sample=start_sample,
                    samples_to_copy=samples_to_copy,
                    file_sr=file_sr,
                    file_frames=file_frames,
                    file_channels=file_channels,
                )
            )
    return windows


def load_maestro_audio(
    audio_path: Path,
    sample_rate: int,
    *,
    normalize: bool = True,
) -> np.ndarray:
    """Load a full MAESTRO WAV/FLAC file as stereo ``(2, N)`` float32 audio."""
    data, file_sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    stereo = _frames_to_stereo(data)

    if file_sr != sample_rate and stereo.shape[1] > 0:
        gcd = math.gcd(int(file_sr), int(sample_rate))
        up = int(sample_rate) // gcd
        down = int(file_sr) // gcd
        left = resample_poly(stereo[0], up, down)
        right = resample_poly(stereo[1], up, down)
        stereo = np.stack([left, right], axis=0).astype(np.float32)

    return _normalize_stereo_rms(stereo) if normalize else stereo.astype(np.float32)


def _read_resampled_audio_slice(
    fh: sf.SoundFile,
    sr: int,
    total_in_frames: int,
    target_sample_rate: int,
    start_sample: int,
    num_samples: int,
    *,
    mono_downmix_before_resample: bool = False,
) -> np.ndarray:
    """Seek and read ``[start_sample, start_sample + num_samples)`` at ``target_sample_rate``.

    Because ``scipy.signal.resample_poly`` uses a finite-support FIR polyphase filter with
    block period ``(down, up)``, aligning the read start to a multiple of ``down`` with a
    margin exceeding the filter half-length guarantees that the returned segment matches the
    corresponding slice of a full-piece decode and resample (within floating-point precision)
    while keeping memory O(slice) instead of O(piece).

    When ``mono_downmix_before_resample=True``, stereo channels are averaged to mono *before*
    running ``resample_poly`` (halving resampling cost while producing identical mono output by
    linearity of FIR filtering) and duplicated back to ``(2, N)`` for downstream shape parity.
    """
    if num_samples <= 0 or total_in_frames <= 0:
        return np.zeros((2, 0), dtype=np.float32)

    target_sr = int(target_sample_rate)
    if sr == target_sr:
        read_start = min(max(0, int(start_sample)), total_in_frames)
        frames_to_read = min(int(num_samples), total_in_frames - read_start)
        if frames_to_read <= 0:
            return np.zeros((2, 0), dtype=np.float32)
        fh.seek(read_start)
        data = fh.read(frames=frames_to_read, dtype="float32", always_2d=True)
        if mono_downmix_before_resample:
            if data.shape[0] == 0 or data.shape[1] == 0:
                return np.zeros((2, 0), dtype=np.float32)
            if data.shape[1] == 1:
                mono = np.ascontiguousarray(data[:, 0], dtype=np.float32)
            else:
                mono = np.empty((data.shape[0],), dtype=np.float32)
                np.add(data[:, 0], data[:, 1], out=mono)
                mono *= np.float32(0.5)
            return np.stack([mono, mono], axis=0)
        return _frames_to_stereo(data)

    gcd = math.gcd(sr, target_sr)
    up = target_sr // gcd
    down = sr // gcd
    max_rate = max(up, down)
    # resample_poly default Kaiser window has half_len = 10 * max(up, down) in the
    # upsampled domain -> <= ceil(10 * max_rate / up) input samples on each side.
    filter_half_in = math.ceil(10 * max_rate / up) + 2
    margin_blocks = max(1, math.ceil(filter_half_in / down))

    out_start = max(0, int(start_sample))
    out_end = out_start + int(num_samples)
    start_block = out_start // up
    end_block = (out_end + up - 1) // up

    read_start_block = max(0, start_block - margin_blocks)
    read_start_in = read_start_block * down
    read_end_in = min(total_in_frames, (end_block + margin_blocks) * down)
    frames_to_read = max(0, read_end_in - read_start_in)
    if frames_to_read <= 0:
        return np.zeros((2, 0), dtype=np.float32)

    fh.seek(read_start_in)
    data = fh.read(frames=frames_to_read, dtype="float32", always_2d=True)
    if data.shape[0] == 0 or data.shape[1] == 0:
        return np.zeros((2, 0), dtype=np.float32)

    seg_out_offset = read_start_block * up
    rel_start = out_start - seg_out_offset
    rel_end = rel_start + int(num_samples)

    if mono_downmix_before_resample:
        mono_in = (
            data[:, 0]
            if data.shape[1] == 1
            else (0.5 * (data[:, 0] + data[:, 1])).astype(np.float32)
        )
        mono_out = resample_poly(mono_in, up, down)
        mono_slice = mono_out[rel_start:rel_end].astype(np.float32)
        return np.stack([mono_slice, mono_slice], axis=0)

    stereo = _frames_to_stereo(data)
    if stereo.shape[1] == 0:
        return np.zeros((2, 0), dtype=np.float32)

    left = resample_poly(stereo[0], up, down)
    right = resample_poly(stereo[1], up, down)
    return np.stack([left[rel_start:rel_end], right[rel_start:rel_end]], axis=0).astype(
        np.float32
    )


def _compute_piece_rms_scale_from_fh(
    fh: sf.SoundFile,
    sr: int,
    total_in_frames: int,
    target_sample_rate: int,
    *,
    chunk_samples: Optional[int] = None,
) -> float:
    """Stream an open ``SoundFile`` in O(chunk) memory and return its stereo RMS scale factor."""
    if total_in_frames <= 0:
        return 1.0
    target_sr = int(target_sample_rate)
    total_output_samples = _resampled_length(total_in_frames, sr, target_sr)
    if total_output_samples <= 0:
        return 1.0

    if chunk_samples is None:
        effective_chunk = DEFAULT_RMS_CHUNK_SAMPLES
        if total_output_samples > 1:
            effective_chunk = min(effective_chunk, max(1, total_output_samples // 2))
    else:
        if int(chunk_samples) <= 0:
            raise ValueError(f"chunk_samples must be positive, got {chunk_samples}")
        effective_chunk = int(chunk_samples)

    max_abs = 0.0
    sum_sq = 0.0
    total_elements = 0

    if sr == target_sr:
        fh.seek(0)
        frames_read = 0
        while frames_read < total_in_frames:
            frames_to_read = min(effective_chunk, total_in_frames - frames_read)
            data = fh.read(frames=frames_to_read, dtype="float32", always_2d=True)
            if data.shape[0] == 0:
                break
            frames_read += int(data.shape[0])
            chunk = _frames_to_stereo(data)
            if chunk.size == 0:
                continue
            chunk_max = float(np.max(np.abs(chunk)))
            if not math.isfinite(chunk_max):
                return 1.0
            if chunk_max > max_abs:
                max_abs = chunk_max
            chunk_sum_sq = float(np.sum(chunk.astype(np.float64) ** 2))
            if not math.isfinite(chunk_sum_sq):
                return 1.0
            sum_sq += chunk_sum_sq
            total_elements += int(chunk.size)
    else:
        for out_start in range(0, total_output_samples, effective_chunk):
            chunk_len = min(effective_chunk, total_output_samples - out_start)
            chunk = _read_resampled_audio_slice(
                fh,
                sr,
                total_in_frames,
                target_sr,
                out_start,
                chunk_len,
            )
            if chunk.shape[1] == 0:
                break
            chunk_max = float(np.max(np.abs(chunk)))
            if not math.isfinite(chunk_max):
                return 1.0
            if chunk_max > max_abs:
                max_abs = chunk_max
            chunk_sum_sq = float(np.sum(chunk.astype(np.float64) ** 2))
            if not math.isfinite(chunk_sum_sq):
                return 1.0
            sum_sq += chunk_sum_sq
            total_elements += int(chunk.size)
            if chunk.shape[1] < chunk_len:
                break

    if total_elements == 0 or max_abs <= 0.05 or not math.isfinite(max_abs):
        return 1.0
    variance = sum_sq / float(total_elements)
    if variance <= 0.0 or not math.isfinite(variance):
        return 1.0
    return math.sqrt(1.0 / variance)


def compute_maestro_piece_rms_scale(
    audio_path: Path,
    sample_rate: int,
    *,
    file_sr: Optional[int] = None,
    file_frames: Optional[int] = None,
    chunk_samples: Optional[int] = None,
) -> float:
    """Compute the whole-piece stereo RMS normalization scale factor in O(chunk) memory.

    Streams the full piece in fixed-size chunks (using block-aligned ``scipy.signal.resample_poly``
    when ``file_sr != sample_rate`` so energy above target Nyquist is filtered identically to
    ``load_maestro_audio(..., normalize=True)``) and returns the scalar multiplier matching
    ``load_maestro_audio(..., normalize=True)`` and ``evaluate.py::_normalize_stereo_rms``,
    using the shared nominal ``0.05`` quiet cutoff (``float64`` comparison in Python vs ``f32``
    literal in Rust) and ``sqrt(1 / variance)`` unit-RMS scaling formula as
    ``rust-plugins/src/python.rs::normalize_stereo_samples``.

    Because this scans the full stream, corrupt or truncated audio files that raise
    ``sf.LibsndfileError`` are rejected consistently with ``load_maestro_audio(..., normalize=True)``.
    """
    with sf.SoundFile(str(audio_path)) as fh:
        sr = int(fh.samplerate) if file_sr is None else int(file_sr)
        fh_frames = int(fh.frames)
        total_in_frames = fh_frames if file_frames is None else min(int(file_frames), fh_frames)
        return _compute_piece_rms_scale_from_fh(
            fh,
            sr,
            total_in_frames,
            sample_rate,
            chunk_samples=chunk_samples,
        )


def load_maestro_audio_window(
    audio_path: Path,
    sample_rate: int,
    start_sample: int,
    num_samples: int,
    *,
    file_sr: Optional[int] = None,
    file_frames: Optional[int] = None,
    normalize: bool = True,
    rms_scale: Optional[float] = None,
    mono_downmix_before_resample: bool = False,
) -> np.ndarray:
    """Seek and decode ONLY the needed window segment plus a polyphase resampler margin.

    When ``normalize=True``, scales the window by the whole-piece stereo RMS factor
    (``rms_scale`` if provided, otherwise computed by streaming the piece in O(chunk) memory),
    matching ``load_maestro_audio(..., normalize=True)`` and ``evaluate.py::_normalize_stereo_rms``
    (using the shared nominal ``0.05`` quiet cutoff — ``float64`` comparison in Python vs ``f32``
    literal in Rust — and ``sqrt(1 / variance)`` unit-RMS formula as
    ``rust-plugins/src/python.rs::normalize_stereo_samples``) while keeping memory
    O(window + chunk). When ``rms_scale is None``, the whole-piece scan rejects corrupt or
    truncated streams that raise ``sf.LibsndfileError`` consistently with
    ``load_maestro_audio(..., normalize=True)``.
    """
    if num_samples <= 0:
        return np.zeros((2, 0), dtype=np.float32)

    with sf.SoundFile(str(audio_path)) as fh:
        sr = int(fh.samplerate) if file_sr is None else int(file_sr)
        fh_frames = int(fh.frames)
        total_in_frames = fh_frames if file_frames is None else min(int(file_frames), fh_frames)
        if total_in_frames <= 0:
            return np.zeros((2, 0), dtype=np.float32)

        segment = _read_resampled_audio_slice(
            fh,
            sr,
            total_in_frames,
            int(sample_rate),
            start_sample,
            num_samples,
            mono_downmix_before_resample=mono_downmix_before_resample,
        )
        if not normalize or segment.size == 0:
            return np.asarray(segment, dtype=np.float32)

        scale = (
            _compute_piece_rms_scale_from_fh(fh, sr, total_in_frames, int(sample_rate))
            if rms_scale is None
            else float(rms_scale)
        )

    return _apply_rms_scale(segment, scale, in_place=True)


def load_maestro_window(
    entry: MaestroEntry,
    split_idx: int,
    output_divisions: int,
    sample_rate: int = AudioToMidiDatasetLoader.SAMPLE_RATE,
    audio_duration: float = MODEL_AUDIO_LENGTH,
    *,
    parsed_midi: Optional[ParsedMidi] = None,
    window_spec: Optional[MaestroWindowSpec] = None,
    rms_scale: Optional[float] = None,
    apply_sustain: bool = True,
    include_pedal: bool = False,
    mono_downmix_before_resample: bool = False,
    include_finger_release: bool = False,
    start_sample_override: Optional[int] = None,
    tuning_ratio: Optional[float] = None,
) -> Tuple[np.ndarray, ...]:
    """Decode and slice a single fixed-duration training window from a MAESTRO performance.

    Applies per-piece stereo RMS normalization (using ``rms_scale`` when supplied, or
    streaming the piece once in O(chunk) memory otherwise) matching
    ``load_maestro_audio(..., normalize=True)``. When ``start_sample_override`` is provided
    (random training crop), clamps ``start_sample`` cleanly to ``[0, max(0, total_samples - samples_per_window)]``
    and aligns all MIDI note/pedal targets to the exact shifted start timestamp ``start_sample / sample_rate``.
    When ``tuning_ratio`` is supplied (pre-rasterization tuning jitter), reads the extra source
    samples needed for 8-tap Hann-sinc pitch-shift resampling (no silent tail when source audio
    exists) and rasterizes targets directly on ``SampleWindowGrid(..., ratio=tuning_ratio)``.

    Returns ``(events, audio)`` (or ``(events, audio, pedal)`` when ``include_pedal=True``):
    - ``events``: ``(output_divisions, 444)`` float32 packed factored targets (including pedal, pedal_mask & velocity_mask)
    - ``audio``: ``(2, int(round(sample_rate * audio_duration)))`` float32
    - ``pedal`` (optional): ``(output_divisions,)`` float32 in ``[0, 1]``
    """
    eff_ratio = 1.0
    if tuning_ratio is not None:
        if isinstance(tuning_ratio, (bool, np.bool_)):
            raise ValueError("tuning_ratio must be a finite positive float, not bool")
        eff_ratio = float(tuning_ratio)
        if not math.isfinite(eff_ratio) or eff_ratio <= 0.0:
            raise ValueError(f"tuning_ratio must be finite and positive, got {tuning_ratio!r}")

    samples_per_window = int(round(sample_rate * audio_duration))
    dpf = float(audio_duration) / float(output_divisions)
    window_start_sec_override: Optional[float] = None
    sample_grid_override: Optional[SampleGridSpec] = None

    if eff_ratio != 1.0:
        if window_spec is not None:
            total_output_samples = _resampled_length(
                window_spec.file_frames, window_spec.file_sr, int(sample_rate)
            )
            raw_start_sample = (
                (
                    0
                    if total_output_samples <= samples_per_window
                    else min(
                        max(0, int(start_sample_override)),
                        total_output_samples - samples_per_window,
                    )
                )
                if start_sample_override is not None
                else int(window_spec.start_sample)
            )
            eff_start_sample, avail_src, _vf_est, pre_offset, read_after = (
                resolve_jittered_window_bounds(
                    raw_start_sample,
                    total_output_samples,
                    samples_per_window,
                    int(output_divisions),
                    eff_ratio,
                    sinc_half_width=SINC_HALF_WIDTH,
                )
            )
            raw_slice = (
                np.zeros((2, 0), dtype=np.float32)
                if read_after <= 0
                else load_maestro_audio_window(
                    entry.audio_path,
                    sample_rate,
                    eff_start_sample - pre_offset,
                    pre_offset + read_after,
                    file_sr=window_spec.file_sr,
                    file_frames=window_spec.file_frames,
                    normalize=True,
                    rms_scale=rms_scale,
                    mono_downmix_before_resample=mono_downmix_before_resample,
                )
            )
        else:
            with sf.SoundFile(str(entry.audio_path)) as fh:
                sr = int(fh.samplerate)
                total_in_frames = int(fh.frames)
                total_output_samples = _resampled_length(total_in_frames, sr, int(sample_rate))
                raw_start_sample = (
                    (
                        0
                        if total_output_samples <= samples_per_window
                        else min(
                            max(0, int(start_sample_override)),
                            total_output_samples - samples_per_window,
                        )
                    )
                    if start_sample_override is not None
                    else max(0, int(split_idx) * samples_per_window)
                )
                eff_start_sample, avail_src, _vf_est, pre_offset, read_after = (
                    resolve_jittered_window_bounds(
                        raw_start_sample,
                        total_output_samples,
                        samples_per_window,
                        int(output_divisions),
                        eff_ratio,
                        sinc_half_width=SINC_HALF_WIDTH,
                    )
                )
                if read_after <= 0 or total_in_frames <= 0:
                    raw_slice = np.zeros((2, 0), dtype=np.float32)
                else:
                    segment = _read_resampled_audio_slice(
                        fh,
                        sr,
                        total_in_frames,
                        int(sample_rate),
                        eff_start_sample - pre_offset,
                        pre_offset + read_after,
                        mono_downmix_before_resample=mono_downmix_before_resample,
                    )
                    if segment.size == 0:
                        raw_slice = segment
                    else:
                        scale = (
                            _compute_piece_rms_scale_from_fh(
                                fh, sr, total_in_frames, int(sample_rate)
                            )
                            if rms_scale is None
                            else float(rms_scale)
                        )
                        raw_slice = _apply_rms_scale(segment, scale, in_place=True)

        if raw_slice.shape[1] <= pre_offset:
            eff_avail_src = 0
            window_audio = np.zeros((2, samples_per_window), dtype=np.float32)
        else:
            actual_after = int(raw_slice.shape[1]) - pre_offset
            eff_avail_src = actual_after if actual_after < read_after else avail_src
            window_audio = resample_tuning_jitter_window_stereo(
                raw_slice,
                ratio=eff_ratio,
                out_len=samples_per_window,
                pre_offset=pre_offset,
                avail_after=eff_avail_src,
            )

        parsed = parsed_midi if parsed_midi is not None else parse_midi_file(entry.midi_path)
        start_frame = int(split_idx) * output_divisions
        backing_frames = compute_jittered_backing_frames(
            eff_avail_src, samples_per_window, int(output_divisions), eff_ratio
        )
        window_start_sec_override = float(eff_start_sample) / float(sample_rate)
        sample_grid_override = (
            eff_start_sample,
            int(sample_rate),
            samples_per_window,
            eff_ratio,
            eff_start_sample + eff_avail_src,
        )
        window_events = parsed.to_frame_events(
            output_divisions,
            start_frame,
            dpf,
            num_frames_with_backing_samples=backing_frames,
            apply_sustain=apply_sustain,
            include_finger_release=include_finger_release,
            window_start_sec=window_start_sec_override,
            sample_grid=sample_grid_override,
        )
        if include_pedal:
            window_pedal = parsed.to_pedal_frames(
                output_divisions,
                start_frame,
                dpf,
                num_frames_with_backing_samples=backing_frames,
                window_start_sec=window_start_sec_override,
                ratio=eff_ratio,
            )
            return window_events, window_audio, window_pedal
        return window_events, window_audio

    if window_spec is not None:
        if start_sample_override is not None:
            total_output_samples = _resampled_length(
                window_spec.file_frames, window_spec.file_sr, int(sample_rate)
            )
            if total_output_samples <= samples_per_window:
                eff_start_sample = 0
                eff_samples_to_copy = max(0, total_output_samples)
            else:
                eff_start_sample = min(
                    max(0, int(start_sample_override)),
                    total_output_samples - samples_per_window,
                )
                eff_samples_to_copy = samples_per_window
            window_start_sec_override = float(eff_start_sample) / float(sample_rate)
            sample_grid_override = (eff_start_sample, int(sample_rate), samples_per_window)
        else:
            eff_start_sample = window_spec.start_sample
            eff_samples_to_copy = window_spec.samples_to_copy
        valid_audio = load_maestro_audio_window(
            entry.audio_path,
            sample_rate,
            eff_start_sample,
            eff_samples_to_copy,
            file_sr=window_spec.file_sr,
            file_frames=window_spec.file_frames,
            normalize=True,
            rms_scale=rms_scale,
            mono_downmix_before_resample=mono_downmix_before_resample,
        )
    else:
        # Single SoundFile open: read header metadata and window slice without a second sf.info syscall
        with sf.SoundFile(str(entry.audio_path)) as fh:
            sr = int(fh.samplerate)
            total_in_frames = int(fh.frames)
            total_output_samples = _resampled_length(total_in_frames, sr, int(sample_rate))
            if start_sample_override is not None:
                if total_output_samples <= samples_per_window:
                    start_sample = 0
                    samples_to_copy = max(0, total_output_samples)
                else:
                    start_sample = min(
                        max(0, int(start_sample_override)),
                        total_output_samples - samples_per_window,
                    )
                    samples_to_copy = samples_per_window
                window_start_sec_override = float(start_sample) / float(sample_rate)
                sample_grid_override = (start_sample, int(sample_rate), samples_per_window)
            else:
                start_sample = int(split_idx) * samples_per_window
                samples_to_copy = max(0, min(samples_per_window, total_output_samples - start_sample))
            if samples_to_copy <= 0 or total_in_frames <= 0:
                valid_audio = np.zeros((2, 0), dtype=np.float32)
            else:
                segment = _read_resampled_audio_slice(
                    fh,
                    sr,
                    total_in_frames,
                    int(sample_rate),
                    start_sample,
                    samples_to_copy,
                    mono_downmix_before_resample=mono_downmix_before_resample,
                )
                if segment.size == 0:
                    valid_audio = segment
                else:
                    scale = (
                        _compute_piece_rms_scale_from_fh(fh, sr, total_in_frames, int(sample_rate))
                        if rms_scale is None
                        else float(rms_scale)
                    )
                    valid_audio = _apply_rms_scale(segment, scale, in_place=True)

    actual_copy = min(samples_per_window, valid_audio.shape[1])
    if (
        actual_copy == samples_per_window
        and valid_audio.shape == (2, samples_per_window)
        and valid_audio.dtype == np.float32
    ):
        window_audio = valid_audio
    else:
        window_audio = np.zeros((2, samples_per_window), dtype=np.float32)
        if actual_copy > 0:
            window_audio[:, :actual_copy] = valid_audio[:, :actual_copy]

    parsed = parsed_midi if parsed_midi is not None else parse_midi_file(entry.midi_path)
    start_frame = int(split_idx) * output_divisions
    backing_frames = (
        0
        if (actual_copy <= 0 or samples_per_window <= 0)
        else min(
            int(output_divisions),
            (int(actual_copy) * int(output_divisions) + samples_per_window - 1)
            // samples_per_window,
        )
    )
    window_events = parsed.to_frame_events(
        output_divisions,
        start_frame,
        dpf,
        num_frames_with_backing_samples=backing_frames,
        apply_sustain=apply_sustain,
        include_finger_release=include_finger_release,
        window_start_sec=window_start_sec_override,
        sample_grid=sample_grid_override,
    )

    if include_pedal:
        window_pedal = parsed.to_pedal_frames(
            output_divisions,
            start_frame,
            dpf,
            num_frames_with_backing_samples=backing_frames,
            window_start_sec=window_start_sec_override,
        )
        return window_events, window_audio, window_pedal
    return window_events, window_audio


def load_maestro_entry_windows(
    entry: MaestroEntry,
    output_divisions: int,
    sample_rate: int = AudioToMidiDatasetLoader.SAMPLE_RATE,
    audio_duration: float = MODEL_AUDIO_LENGTH,
    *,
    apply_sustain: bool = True,
    include_pedal: bool = False,
    include_finger_release: bool = False,
) -> Tuple[np.ndarray, ...]:
    """Load one MAESTRO performance in full and slice it into fixed-duration training windows.

    Applies per-piece stereo RMS normalization matching ``load_maestro_window``,
    ``load_maestro_audio(..., normalize=True)``, and ``evaluate.py::_normalize_stereo_rms``
    (using the shared nominal ``0.05`` quiet cutoff — ``float64`` comparison in Python vs ``f32``
    literal in Rust — and ``sqrt(1 / variance)`` unit-RMS formula as
    ``rust-plugins/src/python.rs::normalize_stereo_samples``).
    Slices into windows of ``int(round(sample_rate * audio_duration))`` samples (matching
    ``build_maestro_window_index``), dropping a trailing partial window of at most half a
    window when ``num_splits > 1`` while retaining a sole short window.
    Returns ``(events, audio)`` (or ``(events, audio, pedal)`` when ``include_pedal=True``):
    - ``events``: ``(num_windows, output_divisions, 444)`` float32 packed factored targets
    - ``audio``: ``(num_windows, 2, int(round(sample_rate * audio_duration)))`` float32
    - ``pedal`` (optional): ``(num_windows, output_divisions)`` float32 in ``[0, 1]``
    """
    stereo = load_maestro_audio(entry.audio_path, sample_rate, normalize=True)
    parsed = parse_midi_file(entry.midi_path)

    samples_per_window = int(round(sample_rate * audio_duration))
    num_samples = stereo.shape[1]
    dpf = float(audio_duration) / float(output_divisions)

    target_dim = PACKED_TARGET_WITH_KEY_RELEASE_DIM if include_finger_release else MIDI_EVENT_VOCCAB_SIZE
    if num_samples == 0:
        empty_events = np.zeros((0, output_divisions, target_dim), dtype=np.float32)
        empty_audio = np.zeros((0, 2, samples_per_window), dtype=np.float32)
        if include_pedal:
            return empty_events, empty_audio, np.zeros((0, output_divisions), dtype=np.float32)
        return empty_events, empty_audio

    num_splits = int(math.ceil(num_samples / float(samples_per_window)))
    audio_windows: List[np.ndarray] = []
    event_windows: List[np.ndarray] = []
    pedal_windows: List[np.ndarray] = []

    for split_idx in range(num_splits):
        start_sample = split_idx * samples_per_window
        samples_to_copy = min(samples_per_window, num_samples - start_sample)
        # Match Rust loader: skip trailing tail if <= half a window (unless it's the only window)
        if num_splits > 1 and samples_to_copy <= samples_per_window // 2:
            continue

        window_audio = np.zeros((2, samples_per_window), dtype=np.float32)
        window_audio[:, :samples_to_copy] = stereo[:, start_sample : start_sample + samples_to_copy]

        start_frame = split_idx * output_divisions
        backing_frames = int(math.ceil((samples_to_copy / float(samples_per_window)) * output_divisions))
        window_events = parsed.to_frame_events(
            output_divisions,
            start_frame,
            dpf,
            num_frames_with_backing_samples=backing_frames,
            apply_sustain=apply_sustain,
            include_finger_release=include_finger_release,
        )

        audio_windows.append(window_audio)
        event_windows.append(window_events)
        if include_pedal:
            pedal_windows.append(
                parsed.to_pedal_frames(
                    output_divisions,
                    start_frame,
                    dpf,
                    num_frames_with_backing_samples=backing_frames,
                )
            )

    if not audio_windows:
        empty_events = np.zeros((0, output_divisions, target_dim), dtype=np.float32)
        empty_audio = np.zeros((0, 2, samples_per_window), dtype=np.float32)
        if include_pedal:
            return empty_events, empty_audio, np.zeros((0, output_divisions), dtype=np.float32)
        return empty_events, empty_audio

    events_arr = np.stack(event_windows, axis=0)
    audio_arr = np.stack(audio_windows, axis=0)
    if include_pedal:
        return events_arr, audio_arr, np.stack(pedal_windows, axis=0)
    return events_arr, audio_arr


def _apply_transformations_numpy(
    events: np.ndarray,
    audio: np.ndarray,
    settings: TransformSettings,
    is_mono: Sequence[bool],
    allow_stereo_augment_on_mono: bool,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy fallback matching ``rust-plugins/src/python.rs::transform_for_training_with_options``."""
    if (
        settings.distractor_probability > 0.0
        or settings.distractor_negative_probability > 0.0
    ):
        raise RuntimeError(
            "Phone-noise distractor mixing (distractor_probability / "
            "distractor_negative_probability) requires the compiled Rust modelutil extension "
            "and is not supported on the NumPy augmentation fallback path."
        )
    if settings.phone_mic_probability > 0.0:
        raise RuntimeError(
            "iPhone microphone augmentation (phone_mic_probability) requires the compiled Rust "
            "modelutil extension and is not supported on the NumPy augmentation fallback path."
        )
    if settings.farfield_probability > 0.0 or settings.farfield_negative_probability > 0.0:
        raise RuntimeError(
            "Far-field public-space augmentation (farfield_probability / "
            "farfield_negative_probability) requires the compiled Rust modelutil extension "
            "and is not supported on the NumPy augmentation fallback path."
        )
    if rng is None:
        rng = np.random.default_rng(settings.seed) if settings.seed is not None else np.random.default_rng()
    aug_audio = np.array(audio, dtype=np.float32, copy=True)
    aug_events = np.array(events, dtype=np.float32, copy=True)
    size = aug_audio.shape[0]
    if size == 0:
        return aug_events, aug_audio

    num_samples = aug_audio.shape[2]
    num_frames = aug_events.shape[1]
    num_channels = aug_events.shape[2]
    is_factored = num_channels >= PACKED_HEAD_DIM

    # 1. Pan (only stereo-eligible items)
    if settings.pan_probability > 0.0:
        for idx in range(size):
            if not allow_stereo_augment_on_mono and bool(is_mono[idx]):
                continue
            if float(rng.random()) >= settings.pan_probability:
                continue
            left = aug_audio[idx, 0]
            right = aug_audio[idx, 1]
            if np.all(np.abs(left) < 0.01) or np.all(np.abs(right) < 0.01):
                continue
            pan_factor = float(rng.uniform(0.0, 1.0))
            aug_audio[idx, 0] = left * min(2.0 * (1.0 - pan_factor), 1.0)
            aug_audio[idx, 1] = right * min(2.0 * pan_factor, 1.0)

    # 2. Channel switch (only stereo-eligible items)
    if settings.channel_switch_probability > 0.0:
        for idx in range(size):
            if not allow_stereo_augment_on_mono and bool(is_mono[idx]):
                continue
            if float(rng.random()) >= settings.channel_switch_probability:
                continue
            aug_audio[idx] = aug_audio[idx, ::-1].copy()

    # 2b. Random mono fold-down duplicate [M, M] with stereo RMS preservation
    #     (skip if severe phase cancellation would silence non-quiet labeled audio)
    if settings.mono_fold_probability > 0.0 and num_samples > 0:
        for idx in range(size):
            if not allow_stereo_augment_on_mono and bool(is_mono[idx]):
                continue
            if float(rng.random()) >= settings.mono_fold_probability:
                continue
            left = aug_audio[idx, 0].astype(np.float64)
            right = aug_audio[idx, 1].astype(np.float64)
            orig_rms = float(np.sqrt(np.mean(0.5 * (left * left + right * right))))
            orig_peak = float(max(np.max(np.abs(left)), np.max(np.abs(right))))
            mono = 0.5 * (left + right)
            out_rms = float(np.sqrt(np.mean(mono * mono)))
            if orig_rms > 1e-6:
                if out_rms <= 0.1 * orig_rms:
                    continue
                mono = mono * (orig_rms / out_rms)
            max_peak = max(orig_peak, 1.0)
            peak = float(np.max(np.abs(mono)))
            if peak > max_peak and max_peak > 0.0:
                mono = mono * (max_peak / peak)
            mono_f32 = mono.astype(np.float32)
            aug_audio[idx, 0] = mono_f32
            aug_audio[idx, 1] = mono_f32

    # 3. Gain (symmetric dB range configured by gain_max_db)
    if settings.gain_probability > 0.0 and settings.gain_max_db > 0.0:
        max_db = float(settings.gain_max_db)
        for idx in range(size):
            if float(rng.random()) >= settings.gain_probability:
                continue
            gain_db = float(rng.uniform(-max_db, max_db))
            gain = 10.0 ** (gain_db / 20.0)
            aug_audio[idx] *= gain

    # 4. Noise (continuous SNR-referenced to sample mono-downmix RMS with 1e-4 floor)
    if settings.noise_probability > 0.0:
        for idx in range(size):
            if float(rng.random()) >= settings.noise_probability:
                continue
            mono = 0.5 * (aug_audio[idx, 0].astype(np.float64) + aug_audio[idx, 1].astype(np.float64))
            rms = float(np.sqrt(np.mean(mono * mono))) if mono.size > 0 else 0.0
            snr_db = float(rng.uniform(25.0, 40.0))
            sigma = max(rms, 1e-4) * (10.0 ** (-snr_db / 20.0))
            if sigma > 0.0:
                aug_audio[idx] += rng.normal(0.0, sigma, size=aug_audio[idx].shape).astype(np.float32)

    # 5. Label smoothing (never smooth continuous velocity, pedal_mask, or velocity_mask)
    alpha = float(settings.label_smoothing_alpha)
    if alpha > 0.0:
        if is_factored:
            slices = (ONSET_SLICE, OFFSET_SLICE, FRAME_SLICE, PEDAL_SLICE)
            if num_channels == PACKED_TARGET_WITH_KEY_RELEASE_DIM:
                slices = (*slices, KEY_OFFSET_SLICE, KEY_FRAME_SLICE)
            for sl in slices:
                aug_events[:, :, sl] = np.clip(aug_events[:, :, sl], alpha, 1.0 - alpha)
        else:
            aug_events = np.clip(aug_events, alpha, 1.0 - alpha)

    return aug_events, aug_audio


def apply_maestro_augmentations(
    events: np.ndarray,
    audio: np.ndarray,
    transform_settings: TransformSettings,
    *,
    is_mono: Optional[Sequence[bool]] = None,
    allow_stereo_augment_on_mono: bool = False,
    sample_rate: int = AudioToMidiDatasetLoader.SAMPLE_RATE,
    rng: Optional[np.random.Generator] = None,
    batch_index: Optional[int] = None,
    farfield_positive_mask: Optional[Sequence[bool]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply the repository's training augmentation pipeline to a batch of MAESTRO windows.

    Routes through the compiled Rust ``modelutil.transform_events_and_audio`` pipeline (identical
    to SwiftMidiBouncer's ``transform_for_training``) when available, falling back to an equivalent
    NumPy implementation if ``modelutil`` is stubbed.

    By default (``allow_stereo_augment_on_mono=False``), stereo-dependent augmentations
    (``pan_probability`` and ``channel_switch_probability``) are skipped for windows originating
    from mono-duplicated audio.
    """
    out_events_dtype = events.dtype
    out_audio_dtype = audio.dtype

    audio_f32 = np.ascontiguousarray(audio, dtype=np.float32)
    events_f32 = np.ascontiguousarray(events, dtype=np.float32)
    batch_size = audio_f32.shape[0]
    ff_mask_arr = AudioToMidiDatasetLoader._validate_optional_bool_mask(
        farfield_positive_mask, batch_size, "farfield_positive_mask"
    )
    if batch_size == 0:
        return events.copy(), audio.copy()

    if is_mono is None:
        mono_flags = [
            bool(np.allclose(audio_f32[i, 0], audio_f32[i, 1], atol=1e-5))
            for i in range(batch_size)
        ]
    else:
        mono_flags = [bool(flag) for flag in is_mono]

    if rng is None and transform_settings.seed is not None:
        # The Rust pipeline derives its seeded stream from ``seed ^ hash(sample_names)``, and
        # MAESTRO batches always carry the same placeholder names, so a fixed seed would replay
        # identical augmentation draws on every batch. When a deterministic global batch index is
        # supplied by Grain (`map_with_index`), derive the seed strictly from `(seed, batch_index)`
        # so enabling auxiliary target heads (444 vs 620 columns) never alters augmentation draws.
        # For unindexed direct calls, hash audio + core 444 target columns only.
        if batch_index is not None:
            batch_seed = derive_deterministic_seed(int(transform_settings.seed), int(batch_index))
        else:
            digest = hashlib.blake2b(digest_size=8)
            digest.update(audio_f32)
            digest.update(np.ascontiguousarray(events_f32[..., :PACKED_TARGET_DIM]))
            batch_seed = (
                int(transform_settings.seed) ^ int.from_bytes(digest.digest(), "little")
            ) & ((1 << 64) - 1)
        transform_settings = replace(transform_settings, seed=batch_seed)

    if rng is None and hasattr(modelutil, "transform_events_and_audio"):
        extra_kw = {}
        if ff_mask_arr is not None:
            extra_kw["farfield_positive_mask"] = ff_mask_arr
        aug_audio, aug_events = modelutil.transform_events_and_audio(
            audio_f32,
            events_f32,
            transform_settings.to_modelutils(),
            is_mono=mono_flags,
            allow_stereo_augment_on_mono=allow_stereo_augment_on_mono,
            sample_rate=int(sample_rate),
            **extra_kw,
        )
    else:
        aug_events, aug_audio = _apply_transformations_numpy(
            events_f32,
            audio_f32,
            transform_settings,
            is_mono=mono_flags,
            allow_stereo_augment_on_mono=allow_stereo_augment_on_mono,
            rng=rng,
        )

    return aug_events.astype(out_events_dtype), aug_audio.astype(out_audio_dtype)


@dataclass(frozen=True)
class _MaestroBatchTransform:
    """Pickleable Grain batch transform applying ``TransformSettings`` to MAESTRO batches."""

    transform_settings: TransformSettings
    allow_stereo_augment_on_mono: bool = False
    sample_rate: int = AudioToMidiDatasetLoader.SAMPLE_RATE

    def __call__(self, *args) -> Tuple[np.ndarray, np.ndarray]:
        if len(args) == 2:
            batch_index, batch = int(args[0]), args[1]
        elif len(args) == 1:
            batch_index, batch = None, args[0]
        else:
            raise TypeError(f"Expected (batch,) or (batch_index, batch), got {len(args)} args")
        events_batch, audio_batch, is_mono_batch = batch
        return apply_maestro_augmentations(
            events_batch,
            audio_batch,
            self.transform_settings,
            is_mono=list(np.asarray(is_mono_batch, dtype=bool)),
            allow_stereo_augment_on_mono=self.allow_stereo_augment_on_mono,
            sample_rate=self.sample_rate,
            batch_index=batch_index,
        )


class MaestroSource(grain.RandomAccessDataSource):
    """Grain ``RandomAccessDataSource`` indexed by individual ``(piece, window_start)`` windows.

    Each item decodes and resamples only a single fixed-duration window (plus a small polyphase
    resampler margin) and normalizes it with the piece's stereo RMS scale factor (computed once
    per piece by streaming in O(chunk) memory and cached per worker), so per-worker memory stays
    O(window + chunk) rather than O(piece) and shuffling mixes windows from different pieces
    inside every batch.
    """

    _MIDI_CACHE_MAXSIZE = 2048

    def __init__(
        self,
        maestro_dir: Path,
        output_divisions: int,
        sample_rate: int = AudioToMidiDatasetLoader.SAMPLE_RATE,
        audio_duration: float = MODEL_AUDIO_LENGTH,
        split: str = "train",
        metadata_file: Optional[Path] = None,
        apply_sustain: bool = True,
        include_pedal: bool = False,
        return_is_mono: bool = False,
        seed: int = 0xBEEF,
        rms_cache_path: Optional[Path] = None,
        precompute_rms: bool = False,
        midi_cache_path: Optional[Path] = None,
        precompute_midi: bool = False,
        mono_downmix_before_resample: bool = False,
        include_finger_release: bool = False,
    ):
        self.maestro_dir = Path(maestro_dir)
        self.output_divisions = output_divisions
        self.sample_rate = sample_rate
        self.audio_duration = audio_duration
        self.split = split
        self.apply_sustain = apply_sustain
        self.include_pedal = include_pedal
        self.return_is_mono = return_is_mono
        self.seed = seed
        self.rms_cache_path = Path(rms_cache_path) if rms_cache_path is not None else None
        self.midi_cache_path = Path(midi_cache_path) if midi_cache_path is not None else None
        self.mono_downmix_before_resample = bool(mono_downmix_before_resample)
        self.include_finger_release = bool(include_finger_release)

        self.entries = load_maestro_metadata(
            self.maestro_dir, split=split, metadata_file=metadata_file
        )
        # Cache SoundFile header metadata (samplerate, frames, channels) per piece path once
        # so window reads never invoke redundant sf.info() syscalls.
        self._audio_meta_cache: Dict[Path, Tuple[int, int, int]] = {}
        self.windows = build_maestro_window_index(
            self.entries,
            sample_rate=self.sample_rate,
            audio_duration=self.audio_duration,
            audio_meta_cache=self._audio_meta_cache,
        )
        self._midi_cache_maxsize = max(self._MIDI_CACHE_MAXSIZE, len(self.entries))
        # Stores (pre_parse_fingerprint, ParsedMidi) so stale entries can never be stamped with a fresh stat.
        self._midi_cache: "OrderedDict[int, Tuple[Optional[Tuple[str, int, int]], ParsedMidi]]" = OrderedDict()
        self._midi_disk_records: Dict[int, Tuple[Tuple[str, int, int], Dict[str, object]]] = {}
        self._midi_cache_lock = threading.Lock()
        self._midi_disk_load_lock = threading.Lock()
        self._midi_disk_cache_loaded = False
        self._keep_in_memory_midi_on_pickle = False
        self._rms_scale_cache: Dict[int, float] = {}
        self._rms_cache_lock = threading.Lock()
        self._rms_entry_locks: Dict[int, threading.Lock] = {}

        if self.rms_cache_path is not None:
            self.precompute_rms_scales(cache_path=self.rms_cache_path)
        elif precompute_rms:
            self.precompute_rms_scales()

        if self.midi_cache_path is not None:
            self.precompute_midi_cache(cache_path=self.midi_cache_path)
        elif precompute_midi:
            self.precompute_midi_cache()
            self._keep_in_memory_midi_on_pickle = True

    def __getstate__(self):
        with self._rms_cache_lock:
            rms_cache_copy = dict(self._rms_scale_cache)
        with self._midi_cache_lock:
            if self.midi_cache_path is None and getattr(self, "_keep_in_memory_midi_on_pickle", False):
                midi_cache_copy = OrderedDict(self._midi_cache)
            else:
                midi_cache_copy = OrderedDict()
        state = self.__dict__.copy()
        state["_midi_cache"] = midi_cache_copy
        state["_midi_disk_records"] = {}
        state["_midi_disk_cache_loaded"] = False
        state["_rms_scale_cache"] = rms_cache_copy
        state.pop("_midi_cache_lock", None)
        state.pop("_midi_disk_load_lock", None)
        state.pop("_rms_cache_lock", None)
        state.pop("_rms_entry_locks", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "_midi_cache" not in self.__dict__:
            self._midi_cache = OrderedDict()
        if "_midi_disk_records" not in self.__dict__:
            self._midi_disk_records = {}
        if "_midi_cache_maxsize" not in self.__dict__:
            self._midi_cache_maxsize = max(self._MIDI_CACHE_MAXSIZE, len(getattr(self, "entries", ())))
        if "_midi_disk_cache_loaded" not in self.__dict__:
            self._midi_disk_cache_loaded = False
        if "_keep_in_memory_midi_on_pickle" not in self.__dict__:
            self._keep_in_memory_midi_on_pickle = False
        if "_rms_scale_cache" not in self.__dict__ or self._rms_scale_cache is None:
            self._rms_scale_cache = {}
        else:
            self._rms_scale_cache = dict(self._rms_scale_cache)
        if "_audio_meta_cache" not in self.__dict__ or self._audio_meta_cache is None:
            self._audio_meta_cache = {}
        else:
            self._audio_meta_cache = dict(self._audio_meta_cache)
        if "rms_cache_path" not in self.__dict__:
            self.rms_cache_path = None
        if "midi_cache_path" not in self.__dict__:
            self.midi_cache_path = None
        if "mono_downmix_before_resample" not in self.__dict__:
            self.mono_downmix_before_resample = False
        if "include_finger_release" not in self.__dict__:
            self.include_finger_release = False
        self._midi_cache_lock = threading.Lock()
        self._midi_disk_load_lock = threading.Lock()
        self._rms_cache_lock = threading.Lock()
        self._rms_entry_locks = {}

    def get_audio_metadata(self, audio_path: Path) -> Tuple[int, int, int]:
        """Return cached ``(samplerate, frames, channels)`` for ``audio_path``, probing once if missing."""
        key = Path(audio_path)
        cached = self._audio_meta_cache.get(key)
        if cached is not None:
            return cached
        info = sf.info(str(key))
        meta = (int(info.samplerate), int(info.frames), int(info.channels))
        self._audio_meta_cache[key] = meta
        return meta

    @property
    def is_native_sample_rate(self) -> bool:
        """True only if EVERY piece header in this source was verified to match ``self.sample_rate``."""
        if not self.entries or not self._audio_meta_cache:
            return False
        target_sr = int(self.sample_rate)
        for entry in self.entries:
            meta = self._audio_meta_cache.get(entry.audio_path)
            if meta is None or meta[0] != target_sr:
                return False
        return True

    def _load_rms_cache_file(self, cache_path: Path) -> Set[int]:
        """Load valid v2 cached per-piece RMS scales for ``self.sample_rate`` from JSON.

        Returns the set of ``entry_idx`` whose on-disk cache record matched the current
        resolved audio path and ``(size, mtime_ns)`` fingerprint.
        """
        matched_on_disk: Set[int] = set()
        if not cache_path.exists():
            return matched_on_disk
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return matched_on_disk
        if not isinstance(payload, dict):
            return matched_on_disk
        version = payload.get("version")
        if isinstance(version, bool) or version != RMS_CACHE_SCHEMA_VERSION:
            return matched_on_disk

        sr_key = str(int(self.sample_rate))
        scales_by_sr = payload.get("scales_by_sr")
        if not isinstance(scales_by_sr, dict):
            return matched_on_disk
        raw_scales = scales_by_sr.get(sr_key)
        if not isinstance(raw_scales, dict):
            return matched_on_disk

        validated: List[Tuple[int, float]] = []
        for entry_idx, entry in enumerate(self.entries):
            fp = _audio_file_fingerprint(entry.audio_path)
            if fp is None:
                continue
            resolved_key, size, mtime_ns = fp
            record = raw_scales.get(resolved_key)
            if not isinstance(record, dict):
                continue
            rec_size = record.get("size")
            rec_mtime = record.get("mtime_ns")
            if type(rec_size) is not int or type(rec_mtime) is not int:
                continue
            if rec_size != size or rec_mtime != mtime_ns:
                continue
            raw_val = record.get("scale")
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                continue
            try:
                scale = float(raw_val)
            except (TypeError, ValueError, OverflowError):
                continue
            if not math.isfinite(scale) or scale <= 0.0:
                continue
            validated.append((entry_idx, scale))

        with self._rms_cache_lock:
            for entry_idx, scale in validated:
                matched_on_disk.add(entry_idx)
                if entry_idx not in self._rms_scale_cache:
                    self._rms_scale_cache[entry_idx] = scale
        return matched_on_disk

    def _save_rms_cache_file(self, cache_path: Path) -> None:
        """Atomically save v2 per-piece RMS scales to JSON under an interprocess file lock."""
        with self._rms_cache_lock:
            cache_snapshot = dict(self._rms_scale_cache)

        new_records: Dict[str, Dict[str, object]] = {}
        for entry_idx, scale in cache_snapshot.items():
            if not (0 <= entry_idx < len(self.entries)) or not math.isfinite(scale) or scale <= 0.0:
                continue
            fp = _audio_file_fingerprint(self.entries[entry_idx].audio_path)
            if fp is None:
                continue
            resolved_key, size, mtime_ns = fp
            new_records[resolved_key] = {
                "scale": float(scale),
                "size": size,
                "mtime_ns": mtime_ns,
            }

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = cache_path.with_name(f"{cache_path.name}.lock")
        with open(lock_path, "a+", encoding="utf-8") as lock_fh:
            if fcntl is not None:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                existing_scales_by_sr: Dict[str, Dict[str, object]] = {}
                if cache_path.exists():
                    try:
                        existing = json.loads(cache_path.read_text(encoding="utf-8"))
                        existing_ver = existing.get("version") if isinstance(existing, dict) else None
                        if (
                            isinstance(existing, dict)
                            and not isinstance(existing_ver, bool)
                            and existing_ver == RMS_CACHE_SCHEMA_VERSION
                            and isinstance(existing.get("scales_by_sr"), dict)
                        ):
                            for k, v in existing["scales_by_sr"].items():
                                if isinstance(v, dict):
                                    existing_scales_by_sr[str(k)] = dict(v)
                    except (OSError, json.JSONDecodeError, ValueError):
                        pass

                sr_key = str(int(self.sample_rate))
                sr_scales = existing_scales_by_sr.setdefault(sr_key, {})
                sr_scales.update(new_records)

                payload = {
                    "version": RMS_CACHE_SCHEMA_VERSION,
                    "scales_by_sr": existing_scales_by_sr,
                }
                tmp_path: Optional[Path] = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="w",
                        encoding="utf-8",
                        dir=str(cache_path.parent),
                        prefix=f".{cache_path.name}.",
                        suffix=".tmp",
                        delete=False,
                    ) as tmp_fh:
                        tmp_path = Path(tmp_fh.name)
                        json.dump(payload, tmp_fh, indent=2, sort_keys=True)
                    os.replace(tmp_path, cache_path)
                except Exception:
                    if tmp_path is not None and tmp_path.exists():
                        try:
                            tmp_path.unlink()
                        except OSError:
                            pass
                    raise
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def precompute_rms_scales(
        self,
        max_workers: Optional[int] = None,
        cache_path: Optional[Path] = None,
    ) -> Dict[int, float]:
        """Compute all missing piece stereo RMS scales in parallel, optionally loading/saving JSON.

        Preserved across ``pickle``/``cloudpickle`` so Grain worker processes inherit the
        precomputed cache without rescanning every piece on startup.
        """
        default_cache_path = getattr(self, "rms_cache_path", None)
        target_path = Path(cache_path) if cache_path is not None else default_cache_path
        matched_on_disk: Set[int] = set()
        if target_path is not None:
            matched_on_disk = self._load_rms_cache_file(target_path)

        # Collect one representative window spec per unique piece referenced by self.windows
        representative_specs: Dict[int, MaestroWindowSpec] = {}
        for spec in self.windows:
            if spec.entry_idx not in representative_specs:
                representative_specs[spec.entry_idx] = spec

        with self._rms_cache_lock:
            missing = [
                (entry_idx, spec)
                for entry_idx, spec in representative_specs.items()
                if entry_idx not in self._rms_scale_cache
            ]

        if missing:
            effective_workers = (
                min(32, max(1, os.cpu_count() or 1), len(missing))
                if max_workers is None
                else max(1, min(int(max_workers), len(missing)))
            )
            if effective_workers == 1 or len(missing) == 1:
                for entry_idx, spec in missing:
                    self._get_piece_rms_scale(entry_idx, spec)
            else:
                with ThreadPoolExecutor(max_workers=effective_workers) as pool:
                    futures = [
                        pool.submit(self._get_piece_rms_scale, entry_idx, spec)
                        for entry_idx, spec in missing
                    ]
                    for fut in futures:
                        fut.result()

        with self._rms_cache_lock:
            cache_snapshot = dict(self._rms_scale_cache)

        if target_path is not None:
            has_unsaved_entries = any(idx not in matched_on_disk for idx in cache_snapshot)
            if missing or has_unsaved_entries or not target_path.exists():
                self._save_rms_cache_file(target_path)

        return cache_snapshot

    def _load_midi_cache_file(self, cache_path: Path) -> Dict[int, Tuple[str, int, int]]:
        """Load valid fingerprinted MIDI records from a non-executable NPZ cache (``allow_pickle=False``).

        Returns a dict mapping each matched ``entry_idx`` to its validated ``(resolved_path, size, mtime_ns)``
        fingerprint.
        """
        matched_on_disk: Dict[int, Tuple[str, int, int]] = {}
        raw_entries = _read_midi_cache_payload(cache_path)
        if not raw_entries:
            with self._midi_cache_lock:
                self._midi_disk_cache_loaded = True
            return matched_on_disk

        validated: List[Tuple[int, Tuple[str, int, int], Dict[str, object]]] = []
        for entry_idx, entry in enumerate(self.entries):
            fp = _file_fingerprint(entry.midi_path)
            if fp is None:
                continue
            resolved_key, size, mtime_ns = fp
            record = raw_entries.get(resolved_key)
            if not isinstance(record, dict):
                continue
            if record.get("size") != size or record.get("mtime_ns") != mtime_ns:
                continue
            validated.append((entry_idx, fp, record))

        with self._midi_cache_lock:
            for entry_idx, fp, record in validated:
                matched_on_disk[entry_idx] = fp
                self._midi_disk_records[entry_idx] = (fp, record)
                # Drop any stale in-memory entry whose fingerprint no longer matches disk
                existing = self._midi_cache.get(entry_idx)
                if existing is not None and existing[0] != fp:
                    self._midi_cache.pop(entry_idx, None)
            self._midi_disk_cache_loaded = True
        return matched_on_disk

    def _save_midi_cache_file(self, cache_path: Path) -> None:
        """Atomically save fingerprinted MIDI records to compressed NPZ under an interprocess file lock.

        Never stamps a fresh ``stat()`` onto an older in-memory ``ParsedMidi``: only records whose
        stored pre-parse fingerprint still matches the file on disk are persisted.
        """
        with self._midi_cache_lock:
            midi_snapshot = dict(self._midi_cache)
            disk_snapshot = dict(self._midi_disk_records)

        new_records: Dict[str, Dict[str, object]] = {}
        for entry_idx, (cached_fp, parsed) in midi_snapshot.items():
            if (
                not (0 <= entry_idx < len(self.entries))
                or cached_fp is None
                or not isinstance(parsed, ParsedMidi)
            ):
                continue
            current_fp = _file_fingerprint(self.entries[entry_idx].midi_path)
            if current_fp is None or current_fp != cached_fp:
                # Refuse to stamp a changed file's fingerprint onto an older parse
                continue
            resolved_key = cached_fp[0]
            new_records[resolved_key] = _parsed_midi_to_cache_record(cached_fp, parsed)

        for entry_idx, (disk_fp, rec) in disk_snapshot.items():
            if not (0 <= entry_idx < len(self.entries)):
                continue
            resolved_key = disk_fp[0]
            if resolved_key in new_records:
                continue
            current_fp = _file_fingerprint(self.entries[entry_idx].midi_path)
            if current_fp is None or current_fp != disk_fp:
                continue
            new_records[resolved_key] = rec

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = cache_path.with_name(f"{cache_path.name}.lock")
        with open(lock_path, "a+", encoding="utf-8") as lock_fh:
            if fcntl is not None:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                existing_entries = _read_midi_cache_payload(cache_path)
                existing_entries.update(new_records)
                _write_midi_cache_payload(cache_path, existing_entries)
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def precompute_midi_cache(
        self,
        max_workers: Optional[int] = None,
        cache_path: Optional[Path] = None,
    ) -> int:
        """Pre-parse all missing or stale MAESTRO MIDIs, optionally persisting to a non-pickle NPZ cache."""
        default_cache_path = getattr(self, "midi_cache_path", None)
        target_path = Path(cache_path) if cache_path is not None else default_cache_path
        matched_on_disk: Dict[int, Tuple[str, int, int]] = {}
        if target_path is not None:
            matched_on_disk = self._load_midi_cache_file(target_path)

        needed_indices = sorted({spec.entry_idx for spec in self.windows})
        missing: List[int] = []
        with self._midi_cache_lock:
            for idx in needed_indices:
                current_fp = _file_fingerprint(self.entries[idx].midi_path)
                mem_entry = self._midi_cache.get(idx)
                disk_entry = self._midi_disk_records.get(idx)
                mem_valid = (
                    mem_entry is not None
                    and current_fp is not None
                    and mem_entry[0] == current_fp
                )
                disk_valid = (
                    disk_entry is not None
                    and current_fp is not None
                    and disk_entry[0] == current_fp
                )
                if not mem_valid and mem_entry is not None:
                    self._midi_cache.pop(idx, None)
                if not disk_valid and disk_entry is not None:
                    self._midi_disk_records.pop(idx, None)
                if not mem_valid and not disk_valid:
                    missing.append(idx)

        def _parse_and_index(
            entry_idx: int,
        ) -> Tuple[int, Optional[Tuple[str, int, int]], ParsedMidi]:
            fp, parsed = _parse_midi_with_fingerprint(self.entries[entry_idx].midi_path)
            parsed.prepare_indexes(
                apply_sustain=self.apply_sustain,
                include_finger_release=getattr(self, "include_finger_release", False),
            )
            return entry_idx, fp, parsed

        if missing:
            effective_workers = (
                min(8, max(1, os.cpu_count() or 1), len(missing))
                if max_workers is None
                else max(1, min(int(max_workers), len(missing)))
            )
            if effective_workers == 1 or len(missing) == 1:
                parsed_triples = [_parse_and_index(idx) for idx in missing]
            else:
                with ThreadPoolExecutor(max_workers=effective_workers) as pool:
                    parsed_triples = list(pool.map(_parse_and_index, missing))
            with self._midi_cache_lock:
                for entry_idx, fp, parsed in parsed_triples:
                    self._midi_cache[entry_idx] = (fp, parsed)

        with self._midi_cache_lock:
            mem_fps = {idx: fp for idx, (fp, _p) in self._midi_cache.items() if fp is not None}
            cached_count = len(set(self._midi_cache.keys()) | set(self._midi_disk_records.keys()))

        if target_path is not None:
            has_unsaved = any(
                matched_on_disk.get(idx) != fp for idx, fp in mem_fps.items()
            )
            if missing or has_unsaved or not target_path.exists():
                self._save_midi_cache_file(target_path)

        return cached_count

    def _get_parsed_midi(self, entry_idx: int) -> ParsedMidi:
        midi_cache_path = getattr(self, "midi_cache_path", None)
        if midi_cache_path is not None and not getattr(self, "_midi_disk_cache_loaded", False):
            # Lazily load the pre-parsed non-pickle MIDI cache once per worker process
            with self._midi_disk_load_lock:
                if not getattr(self, "_midi_disk_cache_loaded", False):
                    self._load_midi_cache_file(midi_cache_path)
                    with self._midi_cache_lock:
                        self._midi_disk_cache_loaded = True
        with self._midi_cache_lock:
            cached = self._midi_cache.get(entry_idx)
            if cached is not None:
                self._midi_cache.move_to_end(entry_idx)
                return cached[1]
            disk_entry = self._midi_disk_records.get(entry_idx)

        if disk_entry is not None:
            disk_fp, rec = disk_entry
            parsed = _parsed_midi_from_cache_record(rec)
            if parsed is not None:
                parsed.prepare_indexes(
                    apply_sustain=self.apply_sustain,
                    include_finger_release=getattr(self, "include_finger_release", False),
                )
                with self._midi_cache_lock:
                    existing = self._midi_cache.get(entry_idx)
                    if existing is not None:
                        self._midi_cache.move_to_end(entry_idx)
                        return existing[1]
                    self._midi_cache[entry_idx] = (disk_fp, parsed)
                    maxsize = getattr(self, "_midi_cache_maxsize", self._MIDI_CACHE_MAXSIZE)
                    if len(self._midi_cache) > maxsize:
                        self._midi_cache.popitem(last=False)
                return parsed

        fp, parsed = _parse_midi_with_fingerprint(self.entries[entry_idx].midi_path)
        parsed.prepare_indexes(
            apply_sustain=self.apply_sustain,
            include_finger_release=getattr(self, "include_finger_release", False),
        )
        with self._midi_cache_lock:
            existing = self._midi_cache.get(entry_idx)
            if existing is not None:
                self._midi_cache.move_to_end(entry_idx)
                return existing[1]
            self._midi_cache[entry_idx] = (fp, parsed)
            maxsize = getattr(self, "_midi_cache_maxsize", self._MIDI_CACHE_MAXSIZE)
            if len(self._midi_cache) > maxsize:
                self._midi_cache.popitem(last=False)
        return parsed

    def _get_piece_rms_scale(self, entry_idx: int, spec: MaestroWindowSpec) -> float:
        with self._rms_cache_lock:
            cached = self._rms_scale_cache.get(entry_idx)
            if cached is not None:
                return cached
            entry_lock = self._rms_entry_locks.get(entry_idx)
            if entry_lock is None:
                entry_lock = threading.Lock()
                self._rms_entry_locks[entry_idx] = entry_lock

        with entry_lock:
            with self._rms_cache_lock:
                cached = self._rms_scale_cache.get(entry_idx)
                if cached is not None:
                    return cached
            scale = compute_maestro_piece_rms_scale(
                self.entries[entry_idx].audio_path,
                self.sample_rate,
                file_sr=spec.file_sr,
                file_frames=spec.file_frames,
            )
            with self._rms_cache_lock:
                self._rms_scale_cache[entry_idx] = scale
                self._rms_entry_locks.pop(entry_idx, None)
            return scale

    def window_spec(self, idx: int) -> MaestroWindowSpec:
        return self.windows[idx]

    def __len__(self) -> int:
        return len(self.windows)

    def load_window(
        self,
        idx: int,
        *,
        crop_seed: Optional[int] = None,
        tuning_ratio: Optional[float] = None,
    ):
        spec = self.windows[idx]
        entry = self.entries[spec.entry_idx]
        parsed = self._get_parsed_midi(spec.entry_idx)
        rms_scale = self._get_piece_rms_scale(spec.entry_idx, spec)
        start_sample_override: Optional[int] = None
        if crop_seed is not None:
            samples_per_window = int(round(self.sample_rate * self.audio_duration))
            total_output_samples = _resampled_length(
                spec.file_frames, spec.file_sr, int(self.sample_rate)
            )
            start_sample_override, _ = derive_crop_start_sample(
                int(crop_seed),
                int(idx),
                int(spec.split_idx),
                total_output_samples,
                samples_per_window,
            )
        result = load_maestro_window(
            entry,
            split_idx=spec.split_idx,
            output_divisions=self.output_divisions,
            sample_rate=self.sample_rate,
            audio_duration=self.audio_duration,
            parsed_midi=parsed,
            window_spec=spec,
            rms_scale=rms_scale,
            apply_sustain=self.apply_sustain,
            include_pedal=self.include_pedal,
            mono_downmix_before_resample=getattr(self, "mono_downmix_before_resample", False),
            include_finger_release=getattr(self, "include_finger_release", False),
            start_sample_override=start_sample_override,
            tuning_ratio=tuning_ratio,
        )
        if self.include_pedal:
            events, audio, pedal = result
            if self.return_is_mono:
                return (
                    events.astype(np.float16),
                    audio.astype(np.float16),
                    pedal.astype(np.float16),
                    np.bool_(spec.is_mono),
                )
            return events.astype(np.float16), audio.astype(np.float16), pedal.astype(np.float16)
        events, audio = result
        if self.return_is_mono:
            return events.astype(np.float16), audio.astype(np.float16), np.bool_(spec.is_mono)
        return events.astype(np.float16), audio.astype(np.float16)

    def __getitem__(self, idx: int):
        return self.load_window(idx, crop_seed=None)


def derive_maestro_window_jitter_seed(
    jitter_base_seed: int,
    global_visit_idx: int,
    window_idx: int,
) -> int:
    """Derive a domain-separated 64-bit tuning-jitter seed from ``(aug_seed, visit, window)``."""
    mask64 = (1 << 64) - 1
    h = hashlib.sha256()
    h.update(b"a2m_maestro_jitter_seed_v1")
    h.update((int(jitter_base_seed) & mask64).to_bytes(8, "little"))
    h.update((int(global_visit_idx) & mask64).to_bytes(8, "little"))
    h.update((int(window_idx) & mask64).to_bytes(8, "little"))
    return int.from_bytes(h.digest()[:8], "little")


@dataclass(frozen=True)
class _IndexedMaestroWindowLoader:
    """Pickleable Grain ``map_with_index`` transform drawing per-visit crop & pre-rasterization tuning jitter."""

    source: MaestroSource
    crop_base_seed: Optional[int]
    tuning_jitter_probability: float = 0.0
    tuning_jitter_base_seed: Optional[int] = None

    def __call__(self, global_visit_idx: int, window_idx: int):
        visit_crop_seed = (
            derive_deterministic_seed(self.crop_base_seed, int(global_visit_idx))
            if self.crop_base_seed is not None
            else None
        )
        tuning_ratio: Optional[float] = None
        if self.tuning_jitter_probability > 0.0:
            jitter_seed = (
                derive_maestro_window_jitter_seed(
                    self.tuning_jitter_base_seed,
                    int(global_visit_idx),
                    int(window_idx),
                )
                if self.tuning_jitter_base_seed is not None
                else int.from_bytes(os.urandom(8), "little")
            )
            tuning_ratio = sample_tuning_jitter_ratio(
                jitter_seed,
                self.tuning_jitter_probability,
                TUNING_JITTER_DEFAULT_MAX_CENTS,
            )
        return self.source.load_window(
            int(window_idx),
            crop_seed=visit_crop_seed,
            tuning_ratio=tuning_ratio,
        )


def compute_mixed_worker_allocation(
    num_workers: int,
    maestro_ratio: float,
    *,
    maestro_cost_weight: Optional[float] = None,
    bouncer_cost_weight: float = 1.0,
    maestro_is_native_sr: bool = False,
) -> Tuple[int, int]:
    """Allocate Grain workers between SwiftMidiBouncer and MAESTRO proportionally to weighted cost.

    Returns ``(bouncer_workers, maestro_workers)``.
    - Uses a default MAESTRO cost multiplier of ``1.5`` when MAESTRO audio is already at the
      target sample rate (e.g. pre-resampled 16 kHz WAVs) and ``2.0`` otherwise.
    - Guarantees at least 1 worker per active source when ``num_workers >= 2`` and
      ``0.0 < maestro_ratio < 1.0``.
    - Guarantees a floor of at least 2 workers for any source whose share is ``>= 0.10``
      whenever ``num_workers >= 8`` (preventing bouncer starvation at e.g. 80:20 with 14 workers).
    """
    n = int(num_workers)
    if n <= 0:
        return 0, 0
    if not (0.0 <= maestro_ratio <= 1.0):
        raise ValueError(f"maestro_ratio must be in [0.0, 1.0], got {maestro_ratio}")
    if maestro_ratio <= 0.0:
        return n, 0
    if maestro_ratio >= 1.0:
        return 0, n

    if maestro_cost_weight is None:
        eff_maestro_cost = 1.5 if maestro_is_native_sr else 2.0
    else:
        eff_maestro_cost = float(maestro_cost_weight)

    bouncer_ratio = 1.0 - float(maestro_ratio)
    maestro_weight = float(maestro_ratio) * eff_maestro_cost
    bouncer_weight = bouncer_ratio * float(bouncer_cost_weight)
    total_weight = maestro_weight + bouncer_weight
    if n == 1:
        return (0, 1) if maestro_weight >= bouncer_weight else (1, 0)

    min_bouncer = 2 if (n >= 8 and bouncer_ratio >= 0.10 - 1e-9) else 1
    min_maestro = 2 if (n >= 8 and float(maestro_ratio) >= 0.10 - 1e-9) else 1

    maestro_workers = int(round(n * (maestro_weight / total_weight)))
    maestro_workers = max(min_maestro, min(n - min_bouncer, maestro_workers))
    bouncer_workers = n - maestro_workers
    return bouncer_workers, maestro_workers


def _probe_maestro_is_native_sr(
    maestro_dir: Path,
    split: str,
    target_sample_rate: int,
    max_probe: Optional[int] = None,
) -> bool:
    """Header check across MAESTRO split files to verify all audio matches ``target_sample_rate``."""
    try:
        entries = load_maestro_metadata(maestro_dir, split=split)
    except Exception:
        return False
    if not entries:
        return False
    target_sr = int(target_sample_rate)
    subset = entries if max_probe is None else entries[:max_probe]
    probed = 0
    for entry in subset:
        try:
            info = sf.info(str(entry.audio_path))
        except Exception:
            return False
        if int(info.samplerate) != target_sr:
            return False
        probed += 1
    return probed == len(subset) and probed > 0


def create_maestro_dataset_loader(
    maestro_dir: Path,
    batch_size: int,
    num_workers: int,
    num_epochs: int,
    *,
    split: str = "train",
    sample_rate: int = AudioToMidiDatasetLoader.SAMPLE_RATE,
    duration: float = MODEL_AUDIO_LENGTH,
    output_divisions: int = 250,
    transform_settings: Optional[TransformSettings] = None,
    allow_stereo_augment_on_mono: bool = False,
    seed: int = 42,
    apply_sustain: bool = True,
    drop_remainder: bool = True,
    metadata_file: Optional[Path] = None,
    rms_cache_path: Optional[Path] = None,
    precompute_rms: bool = False,
    midi_cache_path: Optional[Path] = None,
    precompute_midi: bool = False,
    mono_downmix_before_resample: bool = False,
    include_finger_release: bool = False,
    random_crop: Optional[bool] = None,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Create a Grain-backed streaming iterator of window-shuffled ``(events, audio)`` MAESTRO batches.

    When ``random_crop`` is ``None`` (default), random window start-sample offsets are enabled for
    ``split == 'train'`` and disabled for ``validation``/``test`` splits so evaluation windows remain
    100% deterministic on the fixed grid.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    source = MaestroSource(
        maestro_dir=maestro_dir,
        output_divisions=output_divisions,
        sample_rate=sample_rate,
        audio_duration=duration,
        split=split,
        metadata_file=metadata_file,
        apply_sustain=apply_sustain,
        return_is_mono=(transform_settings is not None),
        rms_cache_path=rms_cache_path,
        precompute_rms=precompute_rms,
        midi_cache_path=midi_cache_path,
        precompute_midi=precompute_midi,
        mono_downmix_before_resample=mono_downmix_before_resample,
        include_finger_release=include_finger_release,
    )
    if len(source) == 0:
        raise ValueError(f"No MAESTRO windows found in {maestro_dir} for split={split!r}")

    is_train_split = split == "train"
    use_random_crop = is_train_split if random_crop is None else bool(random_crop)
    has_jitter_prob = (
        transform_settings is not None
        and float(transform_settings.tuning_jitter_probability) > 0.0
    )
    use_pre_jitter = is_train_split and has_jitter_prob
    if use_random_crop or use_pre_jitter:
        crop_base_seed = (
            derive_deterministic_seed(int(seed), 0xC209_0FFE)
            if use_random_crop
            else None
        )
        jitter_prob = (
            float(transform_settings.tuning_jitter_probability)
            if (use_pre_jitter and transform_settings is not None)
            else 0.0
        )
        jitter_base_seed = (
            derive_deterministic_seed(int(transform_settings.seed), 0x7041_4731)
            if (
                use_pre_jitter
                and transform_settings is not None
                and transform_settings.seed is not None
            )
            else None
        )
        dataset = (
            grain.MapDataset.range(len(source))
            .seed(seed)
            .shuffle()
            .repeat(num_epochs)
            .map_with_index(
                _IndexedMaestroWindowLoader(
                    source,
                    crop_base_seed,
                    tuning_jitter_probability=jitter_prob,
                    tuning_jitter_base_seed=jitter_base_seed,
                )
            )
            .batch(batch_size, drop_remainder=drop_remainder)
        )
    else:
        dataset = (
            grain.MapDataset.source(source)
            .seed(seed)
            .shuffle()
            .repeat(num_epochs)
            .batch(batch_size, drop_remainder=drop_remainder)
        )
    if transform_settings is not None:
        post_transform_settings = (
            replace(transform_settings, tuning_jitter_probability=0.0)
            if has_jitter_prob
            else transform_settings
        )
        dataset = dataset.map_with_index(
            _MaestroBatchTransform(
                transform_settings=post_transform_settings,
                allow_stereo_augment_on_mono=allow_stereo_augment_on_mono,
                sample_rate=sample_rate,
            )
        )

    read_options = (
        grain.ReadOptions(num_threads=2, prefetch_buffer_size=8)
        if num_workers > 0
        else grain.ReadOptions(num_threads=1, prefetch_buffer_size=4)
    )
    iter_dataset = dataset.to_iter_dataset(read_options)
    if num_workers > 0:
        iter_dataset = iter_dataset.prefetch(
            grain.MultiprocessingOptions(num_workers=num_workers)
        )
    return iter(iter_dataset)


def _iter_single_windows(
    chunk_iter: Iterator[Tuple[np.ndarray, np.ndarray]],
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Unpack ``(W, ...)`` window chunks lazily into individual ``(events, audio)`` windows."""
    for events_chunk, audio_chunk in chunk_iter:
        if events_chunk.shape[0] != audio_chunk.shape[0]:
            raise ValueError(
                f"Mismatched window counts: events={events_chunk.shape[0]}, audio={audio_chunk.shape[0]}"
            )
        for i in range(events_chunk.shape[0]):
            yield events_chunk[i], audio_chunk[i]


class _ChunkBufferCursor:
    """Zero-yield chunk cursor for fast contiguous slice-copies in ``mix_batch_iterators``."""

    __slots__ = ("_it", "events", "audio", "offset", "length")

    def __init__(self, chunk_iter: Iterator[Tuple[np.ndarray, np.ndarray]]) -> None:
        self._it = iter(chunk_iter)
        self.events: Optional[np.ndarray] = None
        self.audio: Optional[np.ndarray] = None
        self.offset: int = 0
        self.length: int = 0

    def ensure_ready(self) -> None:
        while self.offset >= self.length:
            ev, au = next(self._it)
            if ev.shape[0] != au.shape[0]:
                raise ValueError(
                    f"Mismatched window counts: events={ev.shape[0]}, audio={au.shape[0]}"
                )
            if ev.shape[0] == 0:
                continue
            self.events = ev
            self.audio = au
            self.offset = 0
            self.length = int(ev.shape[0])

    def take_slice(self, max_count: int) -> Tuple[np.ndarray, np.ndarray, int]:
        self.ensure_ready()
        assert self.events is not None and self.audio is not None
        avail = self.length - self.offset
        take = max_count if max_count < avail else avail
        start = self.offset
        end = start + take
        self.offset = end
        return self.events[start:end], self.audio[start:end], take


def mix_batch_iterators(
    bouncer_iter: Iterator[Tuple[np.ndarray, np.ndarray]],
    maestro_iter: Iterator[Tuple[np.ndarray, np.ndarray]],
    batch_size: int,
    maestro_ratio: float = 0.5,
    seed: int = 42,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Mix two ``(events, audio)`` streams per sample to match ``maestro_ratio`` in the long run.

    Uses a per-sample weighted interleave with random initial phase and single-pass pre-allocated
    shuffled slice-copies, avoiding per-window Python loops and redundant post-stack permutation
    copies while converging cleanly to ``maestro_ratio``.
    """
    if not (0.0 <= maestro_ratio <= 1.0):
        raise ValueError(f"maestro_ratio must be in [0.0, 1.0], got {maestro_ratio}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    if maestro_ratio == 0.0:
        yield from rebatch_chunks(bouncer_iter, batch_size=batch_size, drop_remainder=True)
        return
    if maestro_ratio == 1.0:
        yield from rebatch_chunks(maestro_iter, batch_size=batch_size, drop_remainder=True)
        return

    rng = np.random.default_rng(seed)
    b_cur = _ChunkBufferCursor(bouncer_iter)
    m_cur = _ChunkBufferCursor(maestro_iter)
    acc = float(rng.random())

    while True:
        n_maestro = 0
        for _ in range(batch_size):
            acc += maestro_ratio
            if acc >= 1.0:
                acc -= 1.0
                n_maestro += 1
        n_bouncer = batch_size - n_maestro

        events_out: Optional[np.ndarray] = None
        audio_out: Optional[np.ndarray] = None
        perm = rng.permutation(batch_size) if batch_size > 1 else None

        def _fill_from(cursor: _ChunkBufferCursor, count: int, dest_offset: int) -> None:
            nonlocal events_out, audio_out
            remaining = count
            pos = dest_offset
            while remaining > 0:
                ev_sl, au_sl, taken = cursor.take_slice(remaining)
                if events_out is None:
                    events_out = np.empty((batch_size,) + ev_sl.shape[1:], dtype=ev_sl.dtype)
                    audio_out = np.empty((batch_size,) + au_sl.shape[1:], dtype=au_sl.dtype)
                else:
                    if ev_sl.shape[1:] != events_out.shape[1:]:
                        raise ValueError(
                            f"Mismatched event window shapes in mix_batch_iterators: "
                            f"expected {events_out.shape[1:]}, got {ev_sl.shape[1:]}"
                        )
                    if au_sl.shape[1:] != audio_out.shape[1:]:
                        raise ValueError(
                            f"Mismatched audio window shapes in mix_batch_iterators: "
                            f"expected {audio_out.shape[1:]}, got {au_sl.shape[1:]}"
                        )
                    ev_dt = np.result_type(events_out.dtype, ev_sl.dtype)
                    if ev_dt != events_out.dtype:
                        events_out = events_out.astype(ev_dt)
                    au_dt = np.result_type(audio_out.dtype, au_sl.dtype)
                    if au_dt != audio_out.dtype:
                        audio_out = audio_out.astype(au_dt)
                assert events_out is not None and audio_out is not None
                if perm is None:
                    events_out[pos : pos + taken] = ev_sl
                    audio_out[pos : pos + taken] = au_sl
                else:
                    dest_idx = perm[pos : pos + taken]
                    events_out[dest_idx] = ev_sl
                    audio_out[dest_idx] = au_sl
                pos += taken
                remaining -= taken

        try:
            if n_maestro > 0:
                _fill_from(m_cur, n_maestro, 0)
            if n_bouncer > 0:
                _fill_from(b_cur, n_bouncer, n_maestro)
        except StopIteration:
            return

        assert events_out is not None and audio_out is not None
        yield events_out, audio_out


def create_mixed_dataset_loader(
    bouncer_dir: Optional[Path],
    maestro_dir: Optional[Path],
    batch_size: int,
    num_workers: int,
    num_epochs: int,
    *,
    maestro_ratio: float = 0.5,
    maestro_split: str = "train",
    sample_rate: int = AudioToMidiDatasetLoader.SAMPLE_RATE,
    duration: float = MODEL_AUDIO_LENGTH,
    output_divisions: int = 250,
    transform_settings: Optional[TransformSettings] = None,
    augment_maestro: bool = True,
    allow_stereo_augment_on_mono: bool = False,
    seed: int = 42,
    mini_batch_size: int = 16,
    apply_sustain: bool = True,
    rms_cache_path: Optional[Path] = None,
    precompute_rms: bool = False,
    midi_cache_path: Optional[Path] = None,
    precompute_midi: bool = False,
    mono_downmix_before_resample: bool = False,
    include_finger_release: bool = False,
    random_crop: Optional[bool] = None,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Create a training data loader mixing SwiftMidiBouncer and MAESTRO v3.0.0.

    - If ``maestro_dir is None`` or ``maestro_ratio == 0.0``: loads SwiftMidiBouncer only.
    - If ``bouncer_dir is None`` or ``maestro_ratio == 1.0``: loads MAESTRO v3 only.
    - Otherwise mixes both sources per sample so the long-run fraction matches ``maestro_ratio``.
    - When ``augment_maestro=True`` (default), MAESTRO windows pass through the same
      ``transform_settings`` augmentation pipeline as SwiftMidiBouncer (skipping pan and
      channel-switch on mono-duplicated audio unless ``allow_stereo_augment_on_mono=True``).
    """
    if not (0.0 <= maestro_ratio <= 1.0):
        raise ValueError(f"maestro_ratio must be in [0.0, 1.0], got {maestro_ratio}")

    maestro_transforms = transform_settings if augment_maestro else None
    default_random_crop = maestro_split == "train"
    bouncer_random_crop = default_random_crop if random_crop is None else bool(random_crop)
    maestro_random_crop = default_random_crop if random_crop is None else bool(random_crop)

    if maestro_dir is None or maestro_ratio == 0.0:
        if bouncer_dir is None:
            raise ValueError("At least one of bouncer_dir or maestro_dir must be provided")
        return create_dataset_loader(
            dataset_dir=bouncer_dir,
            batch_size=batch_size,
            num_workers=num_workers,
            num_epochs=num_epochs,
            sample_rate=sample_rate,
            duration=duration,
            output_divisions=output_divisions,
            transform_settings=transform_settings,
            seed=seed,
            mini_batch_size=mini_batch_size,
            apply_sustain=apply_sustain,
            include_finger_release=include_finger_release,
            random_crop=bouncer_random_crop,
        )

    if bouncer_dir is None or maestro_ratio == 1.0:
        return create_maestro_dataset_loader(
            maestro_dir=maestro_dir,
            batch_size=batch_size,
            num_workers=num_workers,
            num_epochs=num_epochs,
            split=maestro_split,
            sample_rate=sample_rate,
            duration=duration,
            output_divisions=output_divisions,
            transform_settings=maestro_transforms,
            allow_stereo_augment_on_mono=allow_stereo_augment_on_mono,
            seed=seed,
            apply_sustain=apply_sustain,
            rms_cache_path=rms_cache_path,
            precompute_rms=precompute_rms,
            midi_cache_path=midi_cache_path,
            precompute_midi=precompute_midi,
            mono_downmix_before_resample=mono_downmix_before_resample,
            include_finger_release=include_finger_release,
            random_crop=maestro_random_crop,
        )

    maestro_native_sr = _probe_maestro_is_native_sr(
        Path(maestro_dir), maestro_split, sample_rate
    )
    bouncer_workers, maestro_workers = compute_mixed_worker_allocation(
        num_workers,
        maestro_ratio,
        maestro_is_native_sr=maestro_native_sr,
    )

    bouncer_loader = create_dataset_loader(
        dataset_dir=bouncer_dir,
        batch_size=batch_size,
        num_workers=bouncer_workers,
        num_epochs=num_epochs,
        sample_rate=sample_rate,
        duration=duration,
        output_divisions=output_divisions,
        transform_settings=transform_settings,
        seed=seed,
        mini_batch_size=mini_batch_size,
        drop_remainder=False,
        apply_sustain=apply_sustain,
        include_finger_release=include_finger_release,
        random_crop=bouncer_random_crop,
    )
    maestro_loader = create_maestro_dataset_loader(
        maestro_dir=maestro_dir,
        batch_size=batch_size,
        num_workers=maestro_workers,
        num_epochs=num_epochs,
        split=maestro_split,
        sample_rate=sample_rate,
        duration=duration,
        output_divisions=output_divisions,
        transform_settings=maestro_transforms,
        allow_stereo_augment_on_mono=allow_stereo_augment_on_mono,
        seed=seed + 1,
        apply_sustain=apply_sustain,
        drop_remainder=False,
        rms_cache_path=rms_cache_path,
        precompute_rms=precompute_rms,
        midi_cache_path=midi_cache_path,
        precompute_midi=precompute_midi,
        mono_downmix_before_resample=mono_downmix_before_resample,
        include_finger_release=include_finger_release,
        random_crop=maestro_random_crop,
    )
    return mix_batch_iterators(
        bouncer_loader,
        maestro_loader,
        batch_size=batch_size,
        maestro_ratio=maestro_ratio,
        seed=seed + 2,
    )
