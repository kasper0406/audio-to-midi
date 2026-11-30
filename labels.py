"""Factored piano transcription labels (Kong et al. 2021 / Onsets & Frames lineage) and decoding.

Packed target/prediction channel layout along the last axis:
    [0:88]    onset         - Kong-style continuous triangular regression target in [0, 1]
    [88:176]  offset        - Kong-style continuous triangular regression target in [0, 1]
    [176:264] frame         - Binary active-key indicator in {0, 1}
    [264:352] velocity      - Normalized MIDI velocity in [0, 1] on active frames (0 elsewhere)
    [352:355] pedal         - Sustain pedal (CC64): [pedal_onset, pedal_offset, pedal_frame]
    [355]     pedal_mask    - Target-only validity flag (1.0 when pedal labels exist, 0.0 when absent)
    [356:444] velocity_mask - Target-only attack-frame velocity mask (1.0 on in-window note attacks, 0.0 elsewhere)

Expected CSV schema for SwiftMidiBouncer:
    Legacy 4-column note-only CSV (supported; sets pedal_mask = 0.0):
        time,duration,key,velocity
    Extended 5-column CSV with sustain pedal (sets pedal_mask = 1.0):
        time,duration,key,velocity,event_type
        0.500,0.400,60,0.75,note
        0.480,1.200,64,1.0,pedal
    Alternatively, a companion `<sample>.pedal.csv` file with header `time,duration,value`
    (or `time,duration`) is also loaded automatically and sets pedal_mask = 1.0.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

NUM_PIANO_KEYS: int = 88
MIDI_KEY_MIN: int = 21  # A0
MIDI_KEY_MAX: int = 108  # C8
NUM_PEDAL_CHANNELS: int = 3  # [pedal_onset, pedal_offset, pedal_frame]

ONSET_OFFSET: int = 0
OFFSET_OFFSET: int = NUM_PIANO_KEYS
FRAME_OFFSET: int = 2 * NUM_PIANO_KEYS
VELOCITY_OFFSET: int = 3 * NUM_PIANO_KEYS
PEDAL_OFFSET: int = 4 * NUM_PIANO_KEYS
PEDAL_MASK_INDEX: int = PEDAL_OFFSET + NUM_PEDAL_CHANNELS
VELOCITY_MASK_OFFSET: int = PEDAL_MASK_INDEX + 1  # 356

ONSET_SLICE = slice(ONSET_OFFSET, OFFSET_OFFSET)
OFFSET_SLICE = slice(OFFSET_OFFSET, FRAME_OFFSET)
FRAME_SLICE = slice(FRAME_OFFSET, VELOCITY_OFFSET)
VELOCITY_SLICE = slice(VELOCITY_OFFSET, PEDAL_OFFSET)
PEDAL_SLICE = slice(PEDAL_OFFSET, PEDAL_MASK_INDEX)
VELOCITY_MASK_SLICE = slice(VELOCITY_MASK_OFFSET, VELOCITY_MASK_OFFSET + NUM_PIANO_KEYS)  # 356:444

PACKED_HEAD_DIM: int = PEDAL_MASK_INDEX  # 355 = 4 * 88 + 3 (unchanged model output width)
LEGACY_PACKED_TARGET_DIM: int = PACKED_HEAD_DIM + 1  # 356 = 355 + pedal_mask
PACKED_TARGET_DIM: int = VELOCITY_MASK_OFFSET + NUM_PIANO_KEYS  # 444 = 356 + velocity_mask(88)

DEFAULT_ONSET_RADIUS_SECS: float = 0.05  # 50 ms (Kong et al. J=5 @ 10 ms)
DEFAULT_OFFSET_RADIUS_SECS: float = 0.05
DEFAULT_PEDAL_RADIUS_SECS: float = 0.05
SUSTAIN_PEDAL_CC: int = 64


@dataclass(frozen=True)
class NoteEvent:
    """A single piano note event in continuous seconds."""

    onset_sec: float
    offset_sec: float
    key: int  # 0..87 (MIDI note = key + 21)
    velocity: float  # normalized in [0.0, 1.0]

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.offset_sec - self.onset_sec)

    @property
    def midi_key(self) -> int:
        return self.key + MIDI_KEY_MIN

    @property
    def midi_velocity(self) -> int:
        return velocity_norm_to_midi(self.velocity)


@dataclass(frozen=True)
class PedalEvent:
    """A sustain pedal (CC64) hold interval in continuous seconds."""

    onset_sec: float
    offset_sec: float
    value: float = 1.0  # normalized CC value in [0.0, 1.0]

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.offset_sec - self.onset_sec)


@dataclass(frozen=True)
class DecodeConfig:
    onset_threshold: float = 0.3
    offset_threshold: float = 0.3
    frame_threshold: float = 0.3
    pedal_onset_threshold: float = 0.3
    pedal_offset_threshold: float = 0.3
    pedal_frame_threshold: float = 0.3


@dataclass(frozen=True)
class DecodedTranscription:
    notes: List[NoteEvent]
    pedals: List[PedalEvent]


def velocity_norm_to_midi(velocity_norm: float) -> int:
    """Convert normalized velocity in [0.0, 1.0] to MIDI velocity in [1, 127]."""
    clamped = min(max(float(velocity_norm), 0.0), 1.0)
    return int(min(max(int(math.floor(clamped * 127.0 + 0.5)), 1), 127))


def normalize_velocity(raw_velocity: float) -> float:
    """Normalize velocity whether provided in [0, 1] or MIDI [0, 127]."""
    val = float(raw_velocity)
    if val > 1.0:
        val = val / 127.0
    return min(max(val, 0.0), 1.0)


def _round_half_up(x: float) -> int:
    """Deterministic rounding matching Rust `(x + 0.5).floor() as i32`."""
    return int(math.floor(x + 0.5))


def _write_triangular_target(
    arr: np.ndarray,
    col: int,
    center_frame: float,
    radius_frames: float,
    valid_frames: int,
) -> None:
    if valid_frames <= 0:
        return
    start = max(0, int(math.ceil(center_frame - radius_frames)))
    end = min(valid_frames - 1, int(math.floor(center_frame + radius_frames)))
    for f in range(start, end + 1):
        val = 1.0 - abs(f - center_frame) / radius_frames
        if val > arr[f, col]:
            arr[f, col] = val


def build_factored_targets(
    notes: Sequence[NoteEvent],
    num_frames: int,
    duration_per_frame: float,
    *,
    pedals: Optional[Sequence[PedalEvent]] = None,
    has_pedal: Optional[bool] = None,
    window_start_sec: float = 0.0,
    valid_frames: Optional[int] = None,
    onset_radius_secs: float = DEFAULT_ONSET_RADIUS_SECS,
    offset_radius_secs: float = DEFAULT_OFFSET_RADIUS_SECS,
    pedal_radius_secs: float = DEFAULT_PEDAL_RADIUS_SECS,
) -> np.ndarray:
    """Construct packed `(num_frames, 444)` factored training targets from note and pedal events."""
    if duration_per_frame <= 0.0:
        raise ValueError(f"duration_per_frame must be positive, got {duration_per_frame}")
    if valid_frames is None:
        valid_frames = num_frames
    valid_frames = max(0, min(int(valid_frames), int(num_frames)))

    targets = np.zeros((num_frames, PACKED_TARGET_DIM), dtype=np.float32)
    onset = targets[:, ONSET_SLICE]
    offset = targets[:, OFFSET_SLICE]
    frame = targets[:, FRAME_SLICE]
    velocity = targets[:, VELOCITY_SLICE]
    pedal = targets[:, PEDAL_SLICE]
    velocity_mask = targets[:, VELOCITY_MASK_SLICE]

    onset_radius_frames = max(1.0, onset_radius_secs / duration_per_frame)
    offset_radius_frames = max(1.0, offset_radius_secs / duration_per_frame)
    pedal_radius_frames = max(1.0, pedal_radius_secs / duration_per_frame)
    window_end_sec = window_start_sec + valid_frames * duration_per_frame

    sorted_notes = sorted(notes, key=lambda n: (n.onset_sec, n.key, n.offset_sec))
    for note in sorted_notes:
        if not (0 <= note.key < NUM_PIANO_KEYS):
            continue
        onset_pos = (note.onset_sec - window_start_sec) / duration_per_frame
        raw_offset_pos = (note.offset_sec - window_start_sec) / duration_per_frame
        offset_pos = max(raw_offset_pos, onset_pos + 1.0)

        frame_start = _round_half_up(onset_pos)
        frame_end = max(frame_start + 1, _round_half_up(offset_pos))

        _write_triangular_target(onset, note.key, onset_pos, onset_radius_frames, valid_frames)
        _write_triangular_target(offset, note.key, offset_pos, offset_radius_frames, valid_frames)

        vel_norm = normalize_velocity(note.velocity)
        active_start = max(0, frame_start)
        active_end = min(valid_frames, frame_end)
        if active_start < active_end:
            frame[active_start:active_end, note.key] = 1.0
            velocity[active_start:active_end, note.key] = vel_norm

        if valid_frames > 0 and window_start_sec <= note.onset_sec < window_end_sec:
            onset_idx = min(max(frame_start, 0), valid_frames - 1)
            velocity_mask[onset_idx, note.key] = 1.0
            velocity[onset_idx, note.key] = vel_norm

    if has_pedal is None:
        has_pedal = pedals is not None

    if has_pedal:
        targets[:valid_frames, PEDAL_MASK_INDEX] = 1.0
        if pedals:
            sorted_pedals = sorted(pedals, key=lambda p: (p.onset_sec, p.offset_sec))
            for ped in sorted_pedals:
                onset_pos = (ped.onset_sec - window_start_sec) / duration_per_frame
                raw_offset_pos = (ped.offset_sec - window_start_sec) / duration_per_frame
                offset_pos = max(raw_offset_pos, onset_pos + 1.0)

                frame_start = _round_half_up(onset_pos)
                frame_end = max(frame_start + 1, _round_half_up(offset_pos))

                _write_triangular_target(pedal, 0, onset_pos, pedal_radius_frames, valid_frames)
                _write_triangular_target(pedal, 1, offset_pos, pedal_radius_frames, valid_frames)

                active_start = max(0, frame_start)
                active_end = min(valid_frames, frame_end)
                if active_start < active_end:
                    pedal[active_start:active_end, 2] = 1.0

    return targets


def _parabolic_shift(series: np.ndarray, idx: int) -> float:
    """Kong et al. sub-frame peak interpolation shift in [-0.5, 0.5]."""
    n = series.shape[0]
    if idx <= 0 or idx >= n - 1:
        return 0.0
    prev_v = float(series[idx - 1])
    curr_v = float(series[idx])
    next_v = float(series[idx + 1])
    denom = 2.0 * (2.0 * curr_v - prev_v - next_v)
    if abs(denom) < 1e-6:
        return 0.0
    shift = (next_v - prev_v) / denom
    return min(max(shift, -0.5), 0.5)


def _is_edge_peak_without_activity(t: int, num_frames: int, activity: np.ndarray, threshold: float) -> bool:
    """True for a peak on the first/last frame whose frame head is inactive there.

    `_find_local_peaks` pads with 0 beyond the edges, so the tail of an onset triangle from an
    event just outside the window (or an onset ramp cut off at the end) looks like a peak and
    would otherwise decode as a phantom 1-frame note/pedal.
    """
    return (t == 0 or t == num_frames - 1) and float(activity[t]) < threshold


def _find_local_peaks(series: np.ndarray, threshold: float) -> np.ndarray:
    """Return boolean mask of local maxima >= threshold (plateau triggers once at right edge)."""
    n = series.shape[0]
    peaks = np.zeros(n, dtype=bool)
    for t in range(n):
        v = float(series[t])
        if v < threshold:
            continue
        prev_v = float(series[t - 1]) if t > 0 else 0.0
        next_v = float(series[t + 1]) if t + 1 < n else 0.0
        if v >= prev_v and v > next_v:
            peaks[t] = True
    return peaks


def decode_factored_heads(
    onset: np.ndarray,
    offset: np.ndarray,
    frame: np.ndarray,
    velocity: np.ndarray,
    pedal: Optional[np.ndarray] = None,
    *,
    duration_per_frame: float = 0.02,
    config: DecodeConfig = DecodeConfig(),
) -> DecodedTranscription:
    """Decode factored onset/offset/frame/velocity/pedal predictions into note and pedal events.

    Replaces the legacy 6-frame moving-average re-activation state machine with direct
    onset-peak / offset-peak / frame-activity decoding (Kong et al. 2021 lineage).
    """
    onset_arr = np.asarray(onset, dtype=np.float32)
    offset_arr = np.asarray(offset, dtype=np.float32)
    frame_arr = np.asarray(frame, dtype=np.float32)
    velocity_arr = np.asarray(velocity, dtype=np.float32)

    num_frames, num_keys = onset_arr.shape
    notes: List[NoteEvent] = []

    for key in range(num_keys):
        onset_col = onset_arr[:, key]
        offset_col = offset_arr[:, key]
        frame_col = frame_arr[:, key]
        vel_col = velocity_arr[:, key]

        onset_peaks = _find_local_peaks(onset_col, config.onset_threshold)
        offset_peaks = _find_local_peaks(offset_col, config.offset_threshold)

        active: Optional[Tuple[int, float, float]] = None  # (start_frame, onset_subframe, vel_norm)

        for t in range(num_frames):
            if onset_peaks[t] and not _is_edge_peak_without_activity(
                t, num_frames, frame_col, config.frame_threshold
            ):
                sub_t = t + _parabolic_shift(onset_col, t)
                if active is not None:
                    start_f, start_sub, vel_norm = active
                    end_sub = max(sub_t, start_sub + 1.0)
                    notes.append(
                        NoteEvent(
                            onset_sec=max(0.0, start_sub) * duration_per_frame,
                            offset_sec=end_sub * duration_per_frame,
                            key=key,
                            velocity=vel_norm,
                        )
                    )
                vel_norm = min(max(float(vel_col[t]), 0.0), 1.0)
                active = (t, sub_t, vel_norm)
            elif active is not None and t > active[0]:
                if offset_peaks[t] or float(frame_col[t]) < config.frame_threshold:
                    start_f, start_sub, vel_norm = active
                    if offset_peaks[t]:
                        end_sub = t + _parabolic_shift(offset_col, t)
                    else:
                        end_sub = float(t)
                    end_sub = max(end_sub, start_sub + 1.0)
                    notes.append(
                        NoteEvent(
                            onset_sec=max(0.0, start_sub) * duration_per_frame,
                            offset_sec=end_sub * duration_per_frame,
                            key=key,
                            velocity=vel_norm,
                        )
                    )
                    active = None

        if active is not None:
            start_f, start_sub, vel_norm = active
            end_sub = max(float(num_frames), start_sub + 1.0)
            notes.append(
                NoteEvent(
                    onset_sec=max(0.0, start_sub) * duration_per_frame,
                    offset_sec=end_sub * duration_per_frame,
                    key=key,
                    velocity=vel_norm,
                )
            )

    notes.sort(key=lambda n: (n.onset_sec, n.key, n.offset_sec))

    pedals: List[PedalEvent] = []
    if pedal is not None:
        pedal_arr = np.asarray(pedal, dtype=np.float32)
        if pedal_arr.ndim == 2 and pedal_arr.shape[1] >= NUM_PEDAL_CHANNELS:
            p_onset = pedal_arr[:, 0]
            p_offset = pedal_arr[:, 1]
            p_frame = pedal_arr[:, 2]

            p_onset_peaks = _find_local_peaks(p_onset, config.pedal_onset_threshold)
            p_offset_peaks = _find_local_peaks(p_offset, config.pedal_offset_threshold)

            active_pedal: Optional[Tuple[int, float]] = None  # (start_frame, start_subframe)
            for t in range(num_frames):
                if p_onset_peaks[t] and not _is_edge_peak_without_activity(
                    t, num_frames, p_frame, config.pedal_frame_threshold
                ):
                    sub_t = t + _parabolic_shift(p_onset, t)
                    if active_pedal is not None:
                        _, start_sub = active_pedal
                        end_sub = max(sub_t, start_sub + 1.0)
                        pedals.append(
                            PedalEvent(
                                onset_sec=max(0.0, start_sub) * duration_per_frame,
                                offset_sec=end_sub * duration_per_frame,
                            )
                        )
                    active_pedal = (t, sub_t)
                elif active_pedal is None and float(p_frame[t]) >= config.pedal_frame_threshold:
                    active_pedal = (t, float(t))
                elif active_pedal is not None and t > active_pedal[0]:
                    if p_offset_peaks[t] or float(p_frame[t]) < config.pedal_frame_threshold:
                        _, start_sub = active_pedal
                        end_sub = (
                            t + _parabolic_shift(p_offset, t) if p_offset_peaks[t] else float(t)
                        )
                        end_sub = max(end_sub, start_sub + 1.0)
                        pedals.append(
                            PedalEvent(
                                onset_sec=max(0.0, start_sub) * duration_per_frame,
                                offset_sec=end_sub * duration_per_frame,
                            )
                        )
                        active_pedal = None

            if active_pedal is not None:
                _, start_sub = active_pedal
                end_sub = max(float(num_frames), start_sub + 1.0)
                pedals.append(
                    PedalEvent(
                        onset_sec=max(0.0, start_sub) * duration_per_frame,
                        offset_sec=end_sub * duration_per_frame,
                    )
                )

    return DecodedTranscription(notes=notes, pedals=pedals)


def decode_packed_probs(
    packed: np.ndarray,
    *,
    duration_per_frame: float = 0.02,
    config: DecodeConfig = DecodeConfig(),
) -> DecodedTranscription:
    """Decode a packed `(T, 355)`, `(T, 356)`, or `(T, 444)` probability array into note and pedal events."""
    arr = np.asarray(packed, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < VELOCITY_OFFSET + NUM_PIANO_KEYS:
        raise ValueError(
            f"Expected packed probs of shape (T, >={PACKED_HEAD_DIM}), got {arr.shape}"
        )
    pedal = arr[:, PEDAL_SLICE] if arr.shape[1] >= PACKED_HEAD_DIM else None
    return decode_factored_heads(
        arr[:, ONSET_SLICE],
        arr[:, OFFSET_SLICE],
        arr[:, FRAME_SLICE],
        arr[:, VELOCITY_SLICE],
        pedal=pedal,
        duration_per_frame=duration_per_frame,
        config=config,
    )


def notes_to_frame_tuples(
    notes: Sequence[NoteEvent],
    duration_per_frame: float,
) -> List[Tuple[int, int, int, int]]:
    """Convert NoteEvents to `(onset_frame, key, duration_frames, midi_velocity)` tuples."""
    tuples: List[Tuple[int, int, int, int]] = []
    for note in notes:
        onset_frame = max(0, _round_half_up(note.onset_sec / duration_per_frame))
        offset_frame = max(onset_frame + 1, _round_half_up(note.offset_sec / duration_per_frame))
        tuples.append((onset_frame, note.key, offset_frame - onset_frame, note.midi_velocity))
    return tuples


def parse_events_csv(
    csv_path: Path | str,
    pedal_csv_path: Optional[Path | str] = None,
) -> Tuple[List[NoteEvent], List[PedalEvent], bool]:
    """Parse note and optional sustain-pedal events from dataset CSV files.

    Supports:
      1. Legacy 4-column note-only CSV (`time,duration,key,velocity`) -> `has_pedal=False`
      2. Extended 5-column CSV (`time,duration,key,velocity,event_type`) where `event_type`
         is `note` or `pedal`/`sustain`/`cc64` -> `has_pedal=True`
      3. Companion `<stem>.pedal.csv` (`time,duration[,value]`) -> `has_pedal=True`
    """
    csv_path = Path(csv_path)
    notes: List[NoteEvent] = []
    pedals: List[PedalEvent] = []
    has_pedal = False

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        lines = [line for line in f if line.strip() and not line.lstrip().startswith("%")]

    if lines:
        reader = csv.reader(lines)
        rows = list(reader)
        if rows:
            header = [c.strip().lower() for c in rows[0]]
            # Check whether first row is a header
            has_header = any(not _is_float(c) for c in header[:2])
            if has_header:
                if len(header) >= 5 and header[4] in ("event_type", "type", "kind"):
                    has_pedal = True
                data_rows = rows[1:]
            else:
                data_rows = rows

            for row in data_rows:
                if len(row) < 4:
                    continue
                try:
                    t_start = float(row[0].strip())
                    dur = float(row[1].strip())
                    key_raw = int(float(row[2].strip()))
                    vel_raw = float(row[3].strip())
                except ValueError:
                    continue
                event_type = row[4].strip().lower() if len(row) >= 5 else "note"
                if event_type in ("pedal", "sustain", "cc64"):
                    has_pedal = True
                    if key_raw in (SUSTAIN_PEDAL_CC, -1, 0):
                        pedals.append(
                            PedalEvent(
                                onset_sec=t_start,
                                offset_sec=t_start + max(dur, 0.0),
                                value=normalize_velocity(vel_raw),
                            )
                        )
                elif event_type in ("", "note"):
                    if MIDI_KEY_MIN <= key_raw <= MIDI_KEY_MAX:
                        notes.append(
                            NoteEvent(
                                onset_sec=t_start,
                                offset_sec=t_start + max(dur, 0.0),
                                key=key_raw - MIDI_KEY_MIN,
                                velocity=normalize_velocity(vel_raw),
                            )
                        )

    if pedal_csv_path is None:
        candidate = csv_path.with_suffix(".pedal.csv")
        if candidate.exists():
            pedal_csv_path = candidate

    if pedal_csv_path is not None:
        pedal_path = Path(pedal_csv_path)
        if pedal_path.exists():
            has_pedal = True
            with pedal_path.open("r", encoding="utf-8", newline="") as f:
                p_lines = [line for line in f if line.strip() and not line.lstrip().startswith("%")]
            if p_lines:
                p_rows = list(csv.reader(p_lines))
                start_idx = 1 if p_rows and not _is_float(p_rows[0][0].strip()) else 0
                for row in p_rows[start_idx:]:
                    if len(row) < 2:
                        continue
                    try:
                        t_start = float(row[0].strip())
                        dur = float(row[1].strip())
                        val = normalize_velocity(float(row[2].strip())) if len(row) >= 3 else 1.0
                    except ValueError:
                        continue
                    pedals.append(PedalEvent(onset_sec=t_start, offset_sec=t_start + max(dur, 0.0), value=val))

    notes.sort(key=lambda n: (n.onset_sec, n.key, n.offset_sec))
    pedals.sort(key=lambda p: (p.onset_sec, p.offset_sec))
    return notes, pedals, has_pedal


def parse_midi_file(
    midi_path: Path | str,
    *,
    pedal_threshold: int = 64,
) -> Tuple[List[NoteEvent], List[PedalEvent], bool]:
    """Parse note events (with continuous velocity) and CC64 sustain pedal intervals from a MIDI file."""
    import mido

    midi = mido.MidiFile(str(midi_path))
    notes: List[NoteEvent] = []
    pedals: List[PedalEvent] = []

    active_notes: dict[int, Tuple[float, float]] = {}  # midi_note -> (onset_sec, vel_norm)
    pedal_down_at: Optional[Tuple[float, float]] = None  # (onset_sec, val_norm)
    now = 0.0

    for msg in midi:
        now += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            if MIDI_KEY_MIN <= msg.note <= MIDI_KEY_MAX:
                if msg.note in active_notes:
                    prev_start, prev_vel = active_notes.pop(msg.note)
                    notes.append(
                        NoteEvent(
                            onset_sec=prev_start,
                            offset_sec=max(now, prev_start),
                            key=msg.note - MIDI_KEY_MIN,
                            velocity=prev_vel,
                        )
                    )
                active_notes[msg.note] = (now, msg.velocity / 127.0)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            if msg.note in active_notes:
                prev_start, prev_vel = active_notes.pop(msg.note)
                notes.append(
                    NoteEvent(
                        onset_sec=prev_start,
                        offset_sec=max(now, prev_start),
                        key=msg.note - MIDI_KEY_MIN,
                        velocity=prev_vel,
                    )
                )
        elif msg.type == "control_change" and msg.control == SUSTAIN_PEDAL_CC:
            if msg.value >= pedal_threshold:
                if pedal_down_at is None:
                    pedal_down_at = (now, msg.value / 127.0)
            else:
                if pedal_down_at is not None:
                    p_start, p_val = pedal_down_at
                    pedals.append(PedalEvent(onset_sec=p_start, offset_sec=max(now, p_start), value=p_val))
                    pedal_down_at = None

    # Close any notes/pedal still held at end of MIDI
    for midi_note, (prev_start, prev_vel) in active_notes.items():
        notes.append(
            NoteEvent(
                onset_sec=prev_start,
                offset_sec=max(now, prev_start),
                key=midi_note - MIDI_KEY_MIN,
                velocity=prev_vel,
            )
        )
    if pedal_down_at is not None:
        p_start, p_val = pedal_down_at
        pedals.append(PedalEvent(onset_sec=p_start, offset_sec=max(now, p_start), value=p_val))

    notes.sort(key=lambda n: (n.onset_sec, n.key, n.offset_sec))
    pedals.sort(key=lambda p: (p.onset_sec, p.offset_sec))
    return notes, pedals, True


def _is_float(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False
