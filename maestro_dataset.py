"""MAESTRO v3.0.0 dataset loader, MIDI-to-label converter, and co-training mixer.

Supports:
- Loading MAESTRO v3.0.0 metadata from ``maestro-v3.0.0.csv`` or ``maestro-v3.0.0.json``
  with split filtering (``train``, ``validation``, ``test``).
- Reading WAV or FLAC audio files (resampling to the model's sample rate and applying
  the same stereo RMS normalization used by the Rust loader).
- Exact multi-track MIDI parsing with absolute-time track merging, full tempo-map
  integration, velocity-0 note-off handling, and sustain pedal (CC64) extraction for
  future pedal heads.
- Converting parsed MIDI notes into the repository's ``(T, 90)`` decaying-envelope
  frame label format (matching ``rust-plugins/src/python.rs::convert_to_frame_events``).
- Co-training on MAESTRO + SwiftMidiBouncer with a configurable mixing ratio.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict, deque
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Deque, Dict, Iterator, List, Optional, Sequence, Tuple

import grain.python as grain
import mido
import modelutil
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from audio_to_midi_dataset import (
    AudioToMidiDatasetLoader,
    MIDI_EVENT_VOCCAB_SIZE,
    MODEL_AUDIO_LENGTH,
)
from eval_metrics import NoteList, NUM_PIANO_KEYS, PIANO_MAX_MIDI, PIANO_MIN_MIDI
from grain_loader import TransformSettings, create_dataset_loader, rebatch_chunks

DEFAULT_MIDI_TEMPO_US = 500_000  # 120 BPM
SUSTAIN_PEDAL_CC = 64
SUSTAIN_PEDAL_THRESHOLD = 64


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
    """Parsed MIDI notes and sustain pedal (CC64) data."""

    notes: List[MidiNote]
    pedal_events: List[PedalEvent]
    pedal_intervals: List[Tuple[float, float]]
    duration_sec: float

    def sustain_extended_notes(self) -> List[MidiNote]:
        """Extend note offsets while sustain pedal (CC64 >= 64) is held.

        Follows the standard MAESTRO / Kong et al. convention: if a note ends while
        the sustain pedal is depressed, its offset is extended until either the pedal
        is released or the same pitch is struck again.
        """
        if not self.notes or not self.pedal_intervals:
            return list(self.notes)

        notes_by_pitch: Dict[int, List[MidiNote]] = defaultdict(list)
        for n in self.notes:
            notes_by_pitch[n.pitch].append(n)

        extended: List[MidiNote] = []
        for pitch, pitch_notes in notes_by_pitch.items():
            pitch_notes.sort(key=lambda n: n.onset_sec)
            for idx, note in enumerate(pitch_notes):
                new_offset = note.offset_sec
                for ped_start, ped_end in self.pedal_intervals:
                    if ped_start <= note.offset_sec <= ped_end:
                        new_offset = max(new_offset, ped_end)
                        break
                if idx + 1 < len(pitch_notes):
                    next_onset = pitch_notes[idx + 1].onset_sec
                    if new_offset > next_onset:
                        new_offset = max(note.offset_sec, next_onset)
                extended.append(
                    MidiNote(
                        onset_sec=note.onset_sec,
                        offset_sec=new_offset,
                        pitch=pitch,
                        velocity=note.velocity,
                    )
                )

        extended.sort(key=lambda n: (n.onset_sec, n.pitch))
        return extended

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

    def to_frame_events(
        self,
        num_frames: int,
        start_frame: int,
        duration_per_frame: float,
        *,
        num_frames_with_backing_samples: Optional[int] = None,
        vocab_size: int = MIDI_EVENT_VOCCAB_SIZE,
        apply_sustain: bool = False,
    ) -> np.ndarray:
        """Convert notes to the repo's ``(num_frames, vocab_size)`` decaying-envelope labels.

        Matches ``rust-plugins/src/python.rs::convert_to_frame_events``:
        - Pitch index ``key = midi_pitch - 21`` (0..87 for A0..C8).
        - Frame attack position ``round(onset_sec / dpf)``, duration ``max(round(dur / dpf), 1)``.
        - Value at frame ``t`` relative to ``frame_start`` is ``max(exp(-0.05 * t), 0.6)``.
        - ``frame_start - 1`` is forced to ``0.0`` to mark fast re-attacks.
        """
        if duration_per_frame <= 0:
            raise ValueError(f"duration_per_frame must be positive, got {duration_per_frame}")

        backing_limit = (
            num_frames if num_frames_with_backing_samples is None else int(num_frames_with_backing_samples)
        )
        frames = np.zeros((num_frames, vocab_size), dtype=np.float32)

        source_notes = self.sustain_extended_notes() if apply_sustain else self.notes
        for note in source_notes:
            key = note.pitch - PIANO_MIN_MIDI
            if key < 0 or key >= min(NUM_PIANO_KEYS, vocab_size):
                continue

            attack_frame = int(round(note.onset_sec / duration_per_frame))
            dur_frames = max(int(round((note.offset_sec - note.onset_sec) / duration_per_frame)), 1)

            frame_start = attack_frame - start_frame
            frame_end = frame_start + dur_frames

            if 0 < frame_start < num_frames:
                frames[frame_start - 1, key] = 0.0

            lo = max(frame_start, 0)
            hi = min(frame_end, num_frames, backing_limit)
            if lo < hi:
                t = np.arange(lo, hi, dtype=np.float32) - float(frame_start)
                frames[lo:hi, key] = np.maximum(np.exp(-0.05 * t), 0.6)

        return frames

    def to_pedal_frames(
        self,
        num_frames: int,
        start_frame: int,
        duration_per_frame: float,
        *,
        num_frames_with_backing_samples: Optional[int] = None,
        binary: bool = False,
    ) -> np.ndarray:
        """Rasterize sustain pedal (CC64) onto ``(num_frames,)`` float32 in ``[0, 1]``.

        Preserves CC64 state for future sustain-pedal output heads. When ``binary=False``
        (default), outputs normalized continuous pedal values ``cc64 / 127.0``; when
        ``binary=True``, outputs ``1.0`` where ``cc64 >= 64`` and ``0.0`` otherwise.
        """
        if duration_per_frame <= 0:
            raise ValueError(f"duration_per_frame must be positive, got {duration_per_frame}")

        backing_limit = (
            num_frames if num_frames_with_backing_samples is None else int(num_frames_with_backing_samples)
        )
        active_limit = min(num_frames, backing_limit)
        pedal = np.zeros((num_frames,), dtype=np.float32)
        if active_limit <= 0 or not self.pedal_events:
            return pedal

        event_times = np.array([ev.time_sec for ev in self.pedal_events], dtype=np.float64)
        event_vals = np.array([ev.value for ev in self.pedal_events], dtype=np.float32)

        frame_times = (np.arange(active_limit, dtype=np.float64) + float(start_frame)) * duration_per_frame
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


def parse_midi_file(midi_path: Path) -> ParsedMidi:
    """Parse a MIDI file by merging all tracks on absolute tick time.

    Properly handles:
    - Multi-track Type 0 / Type 1 MIDI files (all tracks merged onto a single global
      tick timeline before tempo integration).
    - Full tempo map (multiple ``set_tempo`` meta messages across the piece).
    - Velocity-0 ``note_on`` messages treated identically to ``note_off``.
    - Sustain pedal CC64 events and active sustain intervals (``value >= 64``).
    - Filtering to the 88-key piano range (MIDI 21..108).
    """
    mid = mido.MidiFile(str(midi_path))
    ticks_per_beat = int(mid.ticks_per_beat)
    if ticks_per_beat <= 0:
        raise ValueError(f"Invalid ticks_per_beat ({ticks_per_beat}) in {midi_path}")

    # Priority at identical tick: tempo changes -> CC64 -> note_off (incl vel-0 note_on) -> note_on
    def _event_priority(msg: mido.Message) -> int:
        if msg.type == "set_tempo":
            return 0
        if msg.type == "control_change":
            return 1
        if msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            return 2
        if msg.type == "note_on":
            return 3
        return 4

    merged: List[Tuple[int, int, int, int, mido.Message]] = []
    for track_idx, track in enumerate(mid.tracks):
        abs_tick = 0
        for msg_idx, msg in enumerate(track):
            abs_tick += int(msg.time)
            merged.append((abs_tick, _event_priority(msg), track_idx, msg_idx, msg))

    merged.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    current_tick = 0
    current_time_sec = 0.0
    current_tempo_us = DEFAULT_MIDI_TEMPO_US

    active_notes: Dict[int, Deque[Tuple[float, int]]] = defaultdict(deque)
    notes: List[MidiNote] = []

    pedal_events: List[PedalEvent] = []
    pedal_intervals: List[Tuple[float, float]] = []
    pedal_down_since: Optional[float] = None

    for abs_tick, _prio, _track_idx, _msg_idx, msg in merged:
        delta_ticks = abs_tick - current_tick
        if delta_ticks > 0:
            current_time_sec += (delta_ticks / float(ticks_per_beat)) * (current_tempo_us / 1_000_000.0)
            current_tick = abs_tick

        if msg.type == "set_tempo":
            current_tempo_us = int(msg.tempo)
        elif msg.type == "control_change" and msg.control == SUSTAIN_PEDAL_CC:
            val = int(msg.value)
            pedal_events.append(PedalEvent(time_sec=current_time_sec, value=val))
            if val >= SUSTAIN_PEDAL_THRESHOLD and pedal_down_since is None:
                pedal_down_since = current_time_sec
            elif val < SUSTAIN_PEDAL_THRESHOLD and pedal_down_since is not None:
                if current_time_sec > pedal_down_since:
                    pedal_intervals.append((pedal_down_since, current_time_sec))
                pedal_down_since = None
        elif msg.type == "note_on" and msg.velocity > 0:
            pitch = int(msg.note)
            if PIANO_MIN_MIDI <= pitch <= PIANO_MAX_MIDI:
                # Close any already-active note on the same piano key (re-strike)
                if active_notes[pitch]:
                    prev_onset, prev_vel = active_notes[pitch].popleft()
                    if current_time_sec > prev_onset:
                        notes.append(
                            MidiNote(
                                onset_sec=prev_onset,
                                offset_sec=current_time_sec,
                                pitch=pitch,
                                velocity=prev_vel,
                            )
                        )
                active_notes[pitch].append((current_time_sec, int(msg.velocity)))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            pitch = int(msg.note)
            if PIANO_MIN_MIDI <= pitch <= PIANO_MAX_MIDI and active_notes[pitch]:
                onset_sec, vel = active_notes[pitch].popleft()
                if current_time_sec > onset_sec:
                    notes.append(
                        MidiNote(
                            onset_sec=onset_sec,
                            offset_sec=current_time_sec,
                            pitch=pitch,
                            velocity=vel,
                        )
                    )

    end_time_sec = current_time_sec

    # Close any notes still open at EOF
    for pitch, queue in active_notes.items():
        while queue:
            onset_sec, vel = queue.popleft()
            if end_time_sec > onset_sec:
                notes.append(
                    MidiNote(
                        onset_sec=onset_sec,
                        offset_sec=end_time_sec,
                        pitch=pitch,
                        velocity=vel,
                    )
                )

    if pedal_down_since is not None and end_time_sec > pedal_down_since:
        pedal_intervals.append((pedal_down_since, end_time_sec))

    notes.sort(key=lambda n: (n.onset_sec, n.pitch))
    return ParsedMidi(
        notes=notes,
        pedal_events=pedal_events,
        pedal_intervals=pedal_intervals,
        duration_sec=end_time_sec,
    )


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
    """Match ``rust-plugins/src/python.rs::normalize_stereo_samples``."""
    if stereo.size == 0:
        return stereo.astype(np.float32)
    max_abs = float(np.max(np.abs(stereo)))
    if max_abs <= 0.05 or not np.isfinite(max_abs):
        return stereo.astype(np.float32)
    variance = float(np.mean(stereo.astype(np.float64) ** 2))
    if variance <= 0.0 or not np.isfinite(variance):
        return stereo.astype(np.float32)
    return (stereo.astype(np.float64) * math.sqrt(1.0 / variance)).astype(np.float32)


def _frames_to_stereo(data: np.ndarray) -> np.ndarray:
    """Convert soundfile ``(frames, channels)`` float32 array to ``(2, frames)`` stereo."""
    if data.shape[1] == 1:
        return np.stack([data[:, 0], data[:, 0]], axis=0)
    if data.shape[1] >= 2:
        return data[:, :2].T.copy()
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


def _probe_audio_info(entry: MaestroEntry, target_sample_rate: int) -> Tuple[int, int, int, int]:
    """Read audio header (without decoding) to obtain ``(file_sr, file_frames, channels, out_samples)``."""
    try:
        info = sf.info(str(entry.audio_path))
        file_sr = int(info.samplerate)
        file_frames = int(info.frames)
        file_channels = int(info.channels)
    except Exception:
        file_sr = int(target_sample_rate)
        file_frames = max(0, int(round(entry.duration * target_sample_rate)))
        file_channels = 2
    total_output_samples = _resampled_length(file_frames, file_sr, target_sample_rate)
    return file_sr, file_frames, file_channels, total_output_samples


def build_maestro_window_index(
    entries: Sequence[MaestroEntry],
    sample_rate: int = AudioToMidiDatasetLoader.SAMPLE_RATE,
    audio_duration: float = MODEL_AUDIO_LENGTH,
) -> List[MaestroWindowSpec]:
    """Build a flat ``(piece, window_start)`` index from audio headers / metadata without decoding audio."""
    samples_per_window = int(round(sample_rate * audio_duration))
    if samples_per_window <= 0:
        raise ValueError(f"samples_per_window must be positive, got {samples_per_window}")

    windows: List[MaestroWindowSpec] = []
    for entry_idx, entry in enumerate(entries):
        file_sr, file_frames, file_channels, total_output_samples = _probe_audio_info(
            entry, sample_rate
        )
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


def load_maestro_audio_window(
    audio_path: Path,
    sample_rate: int,
    start_sample: int,
    num_samples: int,
    *,
    file_sr: Optional[int] = None,
    file_frames: Optional[int] = None,
    normalize: bool = True,
) -> np.ndarray:
    """Seek and decode ONLY the needed window segment plus a polyphase resampler margin.

    Because ``scipy.signal.resample_poly`` uses a finite-support FIR polyphase filter with
    block period ``(down, up)``, aligning the read start to a multiple of ``down`` with a
    margin exceeding the filter half-length guarantees that the returned segment matches the
    corresponding slice of a full-piece decode and resample (within floating-point precision)
    while keeping per-worker memory O(window) instead of O(piece).
    """
    if num_samples <= 0:
        return np.zeros((2, 0), dtype=np.float32)

    with sf.SoundFile(str(audio_path)) as fh:
        sr = int(fh.samplerate) if file_sr is None else int(file_sr)
        total_in_frames = int(fh.frames) if file_frames is None else int(file_frames)
        if total_in_frames <= 0:
            return np.zeros((2, 0), dtype=np.float32)

        if sr == int(sample_rate):
            read_start = min(max(0, int(start_sample)), total_in_frames)
            frames_to_read = min(int(num_samples), total_in_frames - read_start)
            if frames_to_read <= 0:
                return np.zeros((2, 0), dtype=np.float32)
            fh.seek(read_start)
            data = fh.read(frames=frames_to_read, dtype="float32", always_2d=True)
            segment = _frames_to_stereo(data)
        else:
            gcd = math.gcd(sr, int(sample_rate))
            up = int(sample_rate) // gcd
            down = sr // gcd
            max_rate = max(up, down)
            # resample_poly default Kaiser window has half_len = 10 * max(up, down) in the
            # upsampled domain -> <= ceil(10 * max_rate / up) input samples on each side.
            filter_half_in = math.ceil(10 * max_rate / up) + 2
            margin_blocks = max(1, math.ceil(filter_half_in / down))

            out_start = int(start_sample)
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
            stereo = _frames_to_stereo(data)
            if stereo.shape[1] == 0:
                return np.zeros((2, 0), dtype=np.float32)

            left = resample_poly(stereo[0], up, down)
            right = resample_poly(stereo[1], up, down)
            seg_out_offset = read_start_block * up
            rel_start = out_start - seg_out_offset
            rel_end = rel_start + int(num_samples)
            segment = np.stack([left[rel_start:rel_end], right[rel_start:rel_end]], axis=0).astype(
                np.float32
            )

    return _normalize_stereo_rms(segment) if normalize else segment.astype(np.float32)


def load_maestro_window(
    entry: MaestroEntry,
    split_idx: int,
    output_divisions: int,
    sample_rate: int = AudioToMidiDatasetLoader.SAMPLE_RATE,
    audio_duration: float = MODEL_AUDIO_LENGTH,
    *,
    parsed_midi: Optional[ParsedMidi] = None,
    window_spec: Optional[MaestroWindowSpec] = None,
    apply_sustain: bool = False,
    include_pedal: bool = False,
) -> Tuple[np.ndarray, ...]:
    """Decode and slice a single fixed-duration training window from a MAESTRO performance.

    Returns ``(events, audio)`` (or ``(events, audio, pedal)`` when ``include_pedal=True``):
    - ``events``: ``(output_divisions, 90)`` float32
    - ``audio``: ``(2, int(round(sample_rate * audio_duration)))`` float32
    - ``pedal`` (optional): ``(output_divisions,)`` float32 in ``[0, 1]``
    """
    samples_per_window = int(round(sample_rate * audio_duration))
    dpf = float(audio_duration) / float(output_divisions)

    if window_spec is not None:
        start_sample = window_spec.start_sample
        samples_to_copy = window_spec.samples_to_copy
        file_sr = window_spec.file_sr
        file_frames = window_spec.file_frames
    else:
        file_sr, file_frames, _file_channels, total_output_samples = _probe_audio_info(
            entry, sample_rate
        )
        start_sample = int(split_idx) * samples_per_window
        samples_to_copy = max(0, min(samples_per_window, total_output_samples - start_sample))

    valid_audio = load_maestro_audio_window(
        entry.audio_path,
        sample_rate,
        start_sample,
        samples_to_copy,
        file_sr=file_sr,
        file_frames=file_frames,
        normalize=True,
    )
    actual_copy = min(samples_per_window, valid_audio.shape[1])
    window_audio = np.zeros((2, samples_per_window), dtype=np.float32)
    if actual_copy > 0:
        window_audio[:, :actual_copy] = valid_audio[:, :actual_copy]

    parsed = parsed_midi if parsed_midi is not None else parse_midi_file(entry.midi_path)
    start_frame = int(split_idx) * output_divisions
    backing_frames = int(math.ceil((samples_to_copy / float(samples_per_window)) * output_divisions))
    window_events = parsed.to_frame_events(
        output_divisions,
        start_frame,
        dpf,
        num_frames_with_backing_samples=backing_frames,
        apply_sustain=apply_sustain,
    )

    if include_pedal:
        window_pedal = parsed.to_pedal_frames(
            output_divisions,
            start_frame,
            dpf,
            num_frames_with_backing_samples=backing_frames,
        )
        return window_events, window_audio, window_pedal
    return window_events, window_audio


def load_maestro_entry_windows(
    entry: MaestroEntry,
    output_divisions: int,
    sample_rate: int = AudioToMidiDatasetLoader.SAMPLE_RATE,
    audio_duration: float = MODEL_AUDIO_LENGTH,
    *,
    apply_sustain: bool = False,
    include_pedal: bool = False,
) -> Tuple[np.ndarray, ...]:
    """Load one MAESTRO performance in full and slice it into fixed-duration training windows.

    Applies per-window stereo RMS normalization matching ``load_maestro_window``.
    Returns ``(events, audio)`` (or ``(events, audio, pedal)`` when ``include_pedal=True``)
    matching the exact shapes and window-splitting convention of ``load_events_and_audio_rust``:
    - ``events``: ``(num_windows, output_divisions, 90)`` float32
    - ``audio``: ``(num_windows, 2, int(sample_rate * audio_duration))`` float32
    - ``pedal`` (optional): ``(num_windows, output_divisions)`` float32 in ``[0, 1]``
    """
    stereo = load_maestro_audio(entry.audio_path, sample_rate, normalize=False)
    parsed = parse_midi_file(entry.midi_path)

    samples_per_window = int(round(sample_rate * audio_duration))
    num_samples = stereo.shape[1]
    dpf = float(audio_duration) / float(output_divisions)

    if num_samples == 0:
        empty_events = np.zeros((0, output_divisions, MIDI_EVENT_VOCCAB_SIZE), dtype=np.float32)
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
        raw_slice = stereo[:, start_sample : start_sample + samples_to_copy]
        window_audio[:, :samples_to_copy] = _normalize_stereo_rms(raw_slice)

        start_frame = split_idx * output_divisions
        backing_frames = int(math.ceil((samples_to_copy / float(samples_per_window)) * output_divisions))
        window_events = parsed.to_frame_events(
            output_divisions,
            start_frame,
            dpf,
            num_frames_with_backing_samples=backing_frames,
            apply_sustain=apply_sustain,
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
        empty_events = np.zeros((0, output_divisions, MIDI_EVENT_VOCCAB_SIZE), dtype=np.float32)
        empty_audio = np.zeros((0, 2, samples_per_window), dtype=np.float32)
        if include_pedal:
            return empty_events, empty_audio, np.zeros((0, output_divisions), dtype=np.float32)
        return empty_events, empty_audio

    events_arr = np.stack(event_windows, axis=0)
    audio_arr = np.stack(audio_windows, axis=0)
    if include_pedal:
        return events_arr, audio_arr, np.stack(pedal_windows, axis=0)
    return events_arr, audio_arr


def _sample_event_count(prob: float, count: int, rng: np.random.Generator) -> int:
    if count <= 0 or prob <= 0.0:
        return 0
    expected = float(prob) * float(count)
    base = int(math.floor(expected))
    frac = expected - base
    if frac > 0.0 and float(rng.random()) < frac:
        return base + 1
    return base


def _apply_transformations_numpy(
    events: np.ndarray,
    audio: np.ndarray,
    settings: TransformSettings,
    is_mono: Sequence[bool],
    allow_stereo_augment_on_mono: bool,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy fallback matching ``rust-plugins/src/python.rs::transform_for_training_with_options``."""
    rng = rng if rng is not None else np.random.default_rng()
    aug_audio = np.array(audio, dtype=np.float32, copy=True)
    aug_events = np.array(events, dtype=np.float32, copy=True)
    size = aug_audio.shape[0]
    if size == 0:
        return aug_events, aug_audio

    num_samples = aug_audio.shape[2]
    num_frames = aug_events.shape[1]

    stereo_indices = [
        i for i in range(size) if allow_stereo_augment_on_mono or not bool(is_mono[i])
    ]

    # 1. Pan (only stereo-eligible items)
    if stereo_indices:
        for _ in range(_sample_event_count(settings.pan_probability, len(stereo_indices), rng)):
            idx = stereo_indices[int(rng.integers(0, len(stereo_indices)))]
            left = aug_audio[idx, 0]
            right = aug_audio[idx, 1]
            if np.all(np.abs(left) < 0.01) or np.all(np.abs(right) < 0.01):
                continue
            pan_factor = float(rng.uniform(0.0, 1.0))
            aug_audio[idx, 0] = left * min(2.0 * (1.0 - pan_factor), 1.0)
            aug_audio[idx, 1] = right * min(2.0 * pan_factor, 1.0)

    # 2. Channel switch (only stereo-eligible items)
    if stereo_indices:
        for _ in range(
            _sample_event_count(settings.channel_switch_probability, len(stereo_indices), rng)
        ):
            idx = stereo_indices[int(rng.integers(0, len(stereo_indices)))]
            aug_audio[idx] = aug_audio[idx, ::-1].copy()

    # 3. CutMix
    for _ in range(_sample_event_count(settings.cut_probability, size, rng)):
        a = int(rng.integers(0, size))
        b = int(rng.integers(0, size))
        min_cut = 0.01
        cut_start = float(rng.uniform(0.0, 1.0 - min_cut))
        cut_length = float(rng.uniform(min_cut, 1.0 - cut_start))
        a_lo = int(cut_start * num_samples)
        a_hi = int((cut_start + cut_length) * num_samples)
        e_lo = int(cut_start * num_frames)
        e_hi = int((cut_start + cut_length) * num_frames)
        aug_audio[a, :, a_lo:a_hi] = aug_audio[b, :, a_lo:a_hi].copy()
        aug_events[a, e_lo:e_hi, :] = aug_events[b, e_lo:e_hi, :].copy()

    # 4. Rotate
    for _ in range(_sample_event_count(settings.rotate_probability, size, rng)):
        idx = int(rng.integers(0, size))
        roll_dist = float(rng.uniform(0.0, 1.0))
        a_rot = int(roll_dist * num_samples)
        e_rot = int(roll_dist * num_frames)
        aug_audio[idx] = np.roll(aug_audio[idx], shift=a_rot, axis=1)
        aug_events[idx] = np.roll(aug_events[idx], shift=e_rot, axis=0)

    # 5. Random erasing
    for _ in range(_sample_event_count(settings.random_erasing_probability, size, rng)):
        idx = int(rng.integers(0, size))
        min_erase = 0.01
        max_erase = 0.10
        erase_start = float(rng.uniform(0.0, 1.0 - min_erase))
        erase_len = float(rng.uniform(min_erase, min(max_erase, 1.0 - erase_start)))
        a_lo = int(erase_start * num_samples)
        a_hi = int((erase_start + erase_len) * num_samples)
        aug_audio[idx, :, a_lo:a_hi] = 0.0

    # 6. MixUp
    for _ in range(_sample_event_count(settings.mixup_probability, size, rng)):
        a = int(rng.integers(0, size))
        b = int(rng.integers(0, size))
        lam = float(rng.beta(2.0, 2.0))
        aug_audio[a] = lam * aug_audio[a] + (1.0 - lam) * aug_audio[b]
        aug_events[a] = np.maximum(aug_events[a], aug_events[b])

    # 7. Gain
    for _ in range(_sample_event_count(settings.gain_probability, size, rng)):
        idx = int(rng.integers(0, size))
        gain = float(np.clip(rng.normal(1.0, 0.25), 0.5, 1.5))
        aug_audio[idx] *= gain

    # 8. Noise
    for _ in range(_sample_event_count(settings.noise_probability, size, rng)):
        idx = int(rng.integers(0, size))
        sigma = float(rng.uniform(0.0, 0.25))
        aug_audio[idx] += rng.normal(0.0, sigma, size=aug_audio[idx].shape).astype(np.float32)

    # 9. Label smoothing
    alpha = float(settings.label_smoothing_alpha)
    if alpha > 0.0:
        aug_events = np.clip(aug_events, alpha, 1.0 - alpha)

    return aug_events, aug_audio


def apply_maestro_augmentations(
    events: np.ndarray,
    audio: np.ndarray,
    transform_settings: TransformSettings,
    *,
    is_mono: Optional[Sequence[bool]] = None,
    allow_stereo_augment_on_mono: bool = False,
    rng: Optional[np.random.Generator] = None,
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
    if batch_size == 0:
        return events.copy(), audio.copy()

    if is_mono is None:
        mono_flags = [
            bool(np.allclose(audio_f32[i, 0], audio_f32[i, 1], atol=1e-5))
            for i in range(batch_size)
        ]
    else:
        mono_flags = [bool(flag) for flag in is_mono]

    if rng is None and hasattr(modelutil, "transform_events_and_audio"):
        aug_audio, aug_events = modelutil.transform_events_and_audio(
            audio_f32,
            events_f32,
            transform_settings.to_modelutils(),
            is_mono=mono_flags,
            allow_stereo_augment_on_mono=allow_stereo_augment_on_mono,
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

    def __call__(
        self, batch: Tuple[np.ndarray, np.ndarray, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        events_batch, audio_batch, is_mono_batch = batch
        return apply_maestro_augmentations(
            events_batch,
            audio_batch,
            self.transform_settings,
            is_mono=list(np.asarray(is_mono_batch, dtype=bool)),
            allow_stereo_augment_on_mono=self.allow_stereo_augment_on_mono,
        )


class MaestroSource(grain.RandomAccessDataSource):
    """Grain ``RandomAccessDataSource`` indexed by individual ``(piece, window_start)`` windows.

    Each item decodes and resamples only a single fixed-duration window (plus a small polyphase
    resampler margin) so per-worker memory stays O(window) rather than O(piece) and shuffling
    mixes windows from different pieces inside every batch.
    """

    _MIDI_CACHE_MAXSIZE = 16

    def __init__(
        self,
        maestro_dir: Path,
        output_divisions: int,
        sample_rate: int = AudioToMidiDatasetLoader.SAMPLE_RATE,
        audio_duration: float = MODEL_AUDIO_LENGTH,
        split: str = "train",
        metadata_file: Optional[Path] = None,
        apply_sustain: bool = False,
        include_pedal: bool = False,
        return_is_mono: bool = False,
        seed: int = 0xBEEF,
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

        self.entries = load_maestro_metadata(
            self.maestro_dir, split=split, metadata_file=metadata_file
        )
        self.windows = build_maestro_window_index(
            self.entries,
            sample_rate=self.sample_rate,
            audio_duration=self.audio_duration,
        )
        self._midi_cache: "OrderedDict[int, ParsedMidi]" = OrderedDict()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_midi_cache"] = OrderedDict()
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "_midi_cache" not in self.__dict__:
            self._midi_cache = OrderedDict()

    def _get_parsed_midi(self, entry_idx: int) -> ParsedMidi:
        cached = self._midi_cache.get(entry_idx)
        if cached is not None:
            self._midi_cache.move_to_end(entry_idx)
            return cached
        parsed = parse_midi_file(self.entries[entry_idx].midi_path)
        self._midi_cache[entry_idx] = parsed
        if len(self._midi_cache) > self._MIDI_CACHE_MAXSIZE:
            self._midi_cache.popitem(last=False)
        return parsed

    def window_spec(self, idx: int) -> MaestroWindowSpec:
        return self.windows[idx]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int):
        spec = self.windows[idx]
        entry = self.entries[spec.entry_idx]
        parsed = self._get_parsed_midi(spec.entry_idx)
        result = load_maestro_window(
            entry,
            split_idx=spec.split_idx,
            output_divisions=self.output_divisions,
            sample_rate=self.sample_rate,
            audio_duration=self.audio_duration,
            parsed_midi=parsed,
            window_spec=spec,
            apply_sustain=self.apply_sustain,
            include_pedal=self.include_pedal,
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
    apply_sustain: bool = False,
    drop_remainder: bool = True,
    metadata_file: Optional[Path] = None,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Create a Grain-backed streaming iterator of window-shuffled ``(events, audio)`` MAESTRO batches."""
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
    )
    if len(source) == 0:
        raise ValueError(f"No MAESTRO windows found in {maestro_dir} for split={split!r}")

    dataset = (
        grain.MapDataset.source(source)
        .seed(seed)
        .shuffle()
        .repeat(num_epochs)
        .batch(batch_size, drop_remainder=drop_remainder)
    )
    if transform_settings is not None:
        dataset = dataset.map(
            _MaestroBatchTransform(
                transform_settings=transform_settings,
                allow_stereo_augment_on_mono=allow_stereo_augment_on_mono,
            )
        )

    iter_dataset = dataset.to_iter_dataset(
        grain.ReadOptions(num_threads=1, prefetch_buffer_size=4)
    )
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


def mix_batch_iterators(
    bouncer_iter: Iterator[Tuple[np.ndarray, np.ndarray]],
    maestro_iter: Iterator[Tuple[np.ndarray, np.ndarray]],
    batch_size: int,
    maestro_ratio: float = 0.5,
    seed: int = 42,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Mix two ``(events, audio)`` streams per sample to match ``maestro_ratio`` in the long run.

    Uses a per-sample weighted interleave with random initial phase (and per-batch shuffling),
    avoiding per-batch rounding/clamping distortion so small or non-integer-multiple ratios
    (e.g. ``maestro_ratio=0.05`` at ``batch_size=8``) converge cleanly to ``maestro_ratio``.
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
    b_windows = _iter_single_windows(bouncer_iter)
    m_windows = _iter_single_windows(maestro_iter)
    acc = float(rng.random())

    while True:
        batch_events: List[np.ndarray] = []
        batch_audio: List[np.ndarray] = []
        try:
            for _ in range(batch_size):
                acc += maestro_ratio
                if acc >= 1.0:
                    acc -= 1.0
                    ev, au = next(m_windows)
                else:
                    ev, au = next(b_windows)
                batch_events.append(ev)
                batch_audio.append(au)
        except StopIteration:
            return

        events = np.stack(batch_events, axis=0)
        audio = np.stack(batch_audio, axis=0)
        if batch_size > 1:
            perm = rng.permutation(batch_size)
            events = events[perm]
            audio = audio[perm]
        yield events, audio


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
    apply_sustain: bool = False,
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
        )

    bouncer_workers = max(0, num_workers // 2) if num_workers > 0 else 0
    maestro_workers = max(0, num_workers - bouncer_workers) if num_workers > 0 else 0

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
    )
    return mix_batch_iterators(
        bouncer_loader,
        maestro_loader,
        batch_size=batch_size,
        maestro_ratio=maestro_ratio,
        seed=seed + 2,
    )
