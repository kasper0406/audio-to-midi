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

from bisect import bisect_left, bisect_right
import csv
import hashlib
import math
import numbers
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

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
KEY_OFFSET_OFFSET: int = VELOCITY_MASK_OFFSET + NUM_PIANO_KEYS  # 444 (optional raw key-release offset)
KEY_FRAME_OFFSET: int = KEY_OFFSET_OFFSET + NUM_PIANO_KEYS  # 532 (optional raw key-release frame)

ONSET_SLICE = slice(ONSET_OFFSET, OFFSET_OFFSET)
OFFSET_SLICE = slice(OFFSET_OFFSET, FRAME_OFFSET)
FRAME_SLICE = slice(FRAME_OFFSET, VELOCITY_OFFSET)
VELOCITY_SLICE = slice(VELOCITY_OFFSET, PEDAL_OFFSET)
PEDAL_SLICE = slice(PEDAL_OFFSET, PEDAL_MASK_INDEX)
VELOCITY_MASK_SLICE = slice(VELOCITY_MASK_OFFSET, VELOCITY_MASK_OFFSET + NUM_PIANO_KEYS)  # 356:444
KEY_OFFSET_SLICE = slice(KEY_OFFSET_OFFSET, KEY_FRAME_OFFSET)  # 444:532
KEY_FRAME_SLICE = slice(KEY_FRAME_OFFSET, KEY_FRAME_OFFSET + NUM_PIANO_KEYS)  # 532:620

PACKED_HEAD_DIM: int = PEDAL_MASK_INDEX  # 355 = 4 * 88 + 3 (unchanged model output width)
PACKED_KEY_OFFSET_OFFSET: int = PACKED_HEAD_DIM  # 355 (packed model output auxiliary key_offset)
PACKED_KEY_FRAME_OFFSET: int = PACKED_KEY_OFFSET_OFFSET + NUM_PIANO_KEYS  # 443 (packed model output auxiliary key_frame)
PACKED_KEY_OFFSET_SLICE = slice(PACKED_KEY_OFFSET_OFFSET, PACKED_KEY_FRAME_OFFSET)  # 355:443
PACKED_KEY_FRAME_SLICE = slice(PACKED_KEY_FRAME_OFFSET, PACKED_KEY_FRAME_OFFSET + NUM_PIANO_KEYS)  # 443:531
PACKED_HEAD_WITH_KEY_RELEASE_DIM: int = PACKED_KEY_FRAME_OFFSET + NUM_PIANO_KEYS  # 531 = 355 + key_offset(88) + key_frame(88)
PACKED_TARGET_DIM: int = VELOCITY_MASK_OFFSET + NUM_PIANO_KEYS  # 444 = 356 + velocity_mask(88)
PACKED_TARGET_WITH_KEY_RELEASE_DIM: int = KEY_FRAME_OFFSET + NUM_PIANO_KEYS  # 620 = 444 + key_offset(88) + key_frame(88)

DEFAULT_ONSET_RADIUS_SECS: float = 0.05  # 50 ms (Kong et al. J=5 @ 10 ms)
DEFAULT_OFFSET_RADIUS_SECS: float = 0.05
DEFAULT_PEDAL_RADIUS_SECS: float = 0.05
SUSTAIN_PEDAL_CC: int = 64
# Guard window (in frames) preventing notes started before a pedal hold from being
# erroneously dragged into a new pedal interval across a legato re-pedal boundary or
# small onset/offset jitter on a detached note released right as a pedal goes down
# (1.0 frame = 20 ms at 50 fps). Matches Rust `common::REPEDAL_GUARD_FRAMES`.
REPEDAL_GUARD_FRAMES: float = 1.0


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


VALID_VELOCITY_READOUTS: Tuple[str, ...] = ("peak", "attack_window")
# Shared upper bound for frame-count decoder parameters matching Rust/C ABI `u32::MAX`.
MAX_DECODE_FRAME_WINDOW: int = (1 << 32) - 1


@dataclass(frozen=True)
class DecodeConfig:
    onset_threshold: float = 0.4
    offset_threshold: float = 0.35
    frame_threshold: float = 0.2
    pedal_onset_threshold: float = 0.3
    pedal_offset_threshold: float = 0.3
    pedal_frame_threshold: float = 0.3
    min_gap_frames: int = 3
    velocity_readout: str = "peak"
    pedal_extend_threshold: Optional[float] = 0.6
    offset_confirm_frame_threshold: Optional[float] = 0.4
    offset_confirm_frames: int = 3


# Calibrated playable finger-release (raw key-up) decode preset for the auxiliary
# `key_frame` + `key_offset` heads (selected on MAESTRO v3.0.0 val137, verified on test177).
FINGER_RELEASE_DECODE_CONFIG: DecodeConfig = DecodeConfig(
    onset_threshold=0.40,
    offset_threshold=0.15,
    frame_threshold=0.30,
    min_gap_frames=1,
    pedal_extend_threshold=None,
    offset_confirm_frame_threshold=None,
    offset_confirm_frames=0,
)


def validate_duration_per_frame(duration_per_frame: float) -> float:
    """Validate and normalize ``duration_per_frame`` as a finite positive ``float`` (rejects bool/str/ndarray)."""
    if (
        isinstance(duration_per_frame, (bool, np.bool_))
        or not isinstance(duration_per_frame, numbers.Real)
    ):
        raise ValueError(
            f"duration_per_frame must be a real scalar number, got {duration_per_frame!r}"
        )
    dpf = float(duration_per_frame)
    if not math.isfinite(dpf) or dpf <= 0.0:
        raise ValueError(f"duration_per_frame must be finite and positive, got {duration_per_frame!r}")
    return dpf


def validate_decode_config(cfg: DecodeConfig) -> DecodeConfig:
    """Validate all thresholds and decoder options on ``DecodeConfig`` and return a normalized ``f64``/``int`` copy."""
    thresholds = (
        "onset_threshold",
        "offset_threshold",
        "frame_threshold",
        "pedal_onset_threshold",
        "pedal_offset_threshold",
        "pedal_frame_threshold",
    )
    if cfg.pedal_extend_threshold is not None:
        thresholds += ("pedal_extend_threshold",)
    if cfg.offset_confirm_frame_threshold is not None:
        thresholds += ("offset_confirm_frame_threshold",)
    norm_floats: dict[str, float] = {}
    for name in thresholds:
        value = getattr(cfg, name)
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, numbers.Real)
            or not math.isfinite(float(value))
            or not 0.0 < float(value) < 1.0
        ):
            raise ValueError(f"DecodeConfig.{name} must be finite and in (0.0, 1.0), got {value!r}")
        norm_floats[name] = float(value)

    norm_ints: dict[str, int] = {}
    for name in ("min_gap_frames", "offset_confirm_frames"):
        val = getattr(cfg, name)
        if (
            isinstance(val, (bool, np.bool_))
            or not isinstance(val, numbers.Integral)
            or int(val) < 0
            or int(val) > MAX_DECODE_FRAME_WINDOW
        ):
            raise ValueError(
                f"DecodeConfig.{name} must be an int in [0, {MAX_DECODE_FRAME_WINDOW}], got {val!r}"
            )
        norm_ints[name] = int(val)

    if not isinstance(cfg.velocity_readout, str) or cfg.velocity_readout not in VALID_VELOCITY_READOUTS:
        raise ValueError(
            f"DecodeConfig.velocity_readout must be one of {VALID_VELOCITY_READOUTS}, got {cfg.velocity_readout!r}"
        )

    return DecodeConfig(
        onset_threshold=norm_floats["onset_threshold"],
        offset_threshold=norm_floats["offset_threshold"],
        frame_threshold=norm_floats["frame_threshold"],
        pedal_onset_threshold=norm_floats["pedal_onset_threshold"],
        pedal_offset_threshold=norm_floats["pedal_offset_threshold"],
        pedal_frame_threshold=norm_floats["pedal_frame_threshold"],
        min_gap_frames=norm_ints["min_gap_frames"],
        velocity_readout=cfg.velocity_readout,
        pedal_extend_threshold=(
            None if cfg.pedal_extend_threshold is None else norm_floats["pedal_extend_threshold"]
        ),
        offset_confirm_frame_threshold=(
            None
            if cfg.offset_confirm_frame_threshold is None
            else norm_floats["offset_confirm_frame_threshold"]
        ),
        offset_confirm_frames=norm_ints["offset_confirm_frames"],
    )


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


def pedal_value_is_sustained(value: float) -> bool:
    """Return True if a normalized pedal value in [0, 1] quantizes to MIDI CC64 >= 64."""
    val = float(value)
    return math.isfinite(val) and int(math.floor(val * 127.0 + 0.5)) >= SUSTAIN_PEDAL_CC


def sustain_extend_notes(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalEvent],
    *,
    include_out_of_range: bool = False,
) -> List[NoteEvent]:
    """Extend note offsets while sustain pedal (CC64 >= 64) is held.

    Matches `maestro_dataset.py::ParsedMidi.sustain_extended_label_notes()` and Rust
    `common::sustain_extend_notes()`: if a note ends while a sustain pedal interval
    (`floor(value * 127 + 0.5) >= 64`) is held (`ped_start <= note.offset_sec <= ped_end`),
    extend its offset to `ped_end`, capped by the next onset of the same pitch without
    shortening below the note's original offset. Enable `include_out_of_range`
    when auditing sounding intervals outside the piano label range.
    """
    if not notes:
        return []

    pedal_intervals = sorted(
        (float(p.onset_sec), float(p.offset_sec))
        for p in pedals
        if pedal_value_is_sustained(p.value)
        and math.isfinite(p.onset_sec)
        and math.isfinite(p.offset_sec)
        and p.offset_sec >= p.onset_sec
    )
    if not pedal_intervals:
        return sorted(notes, key=lambda n: (n.onset_sec, n.key, n.offset_sec))

    notes_by_key: dict[int, List[NoteEvent]] = {}
    out_of_range: List[NoteEvent] = []
    for note in notes:
        if include_out_of_range or 0 <= note.key < NUM_PIANO_KEYS:
            notes_by_key.setdefault(note.key, []).append(note)
        else:
            out_of_range.append(note)

    extended: List[NoteEvent] = []
    for key, key_notes in notes_by_key.items():
        key_notes.sort(key=lambda n: n.onset_sec)
        for idx, note in enumerate(key_notes):
            new_offset = note.offset_sec
            for ped_start, ped_end in pedal_intervals:
                if ped_start <= note.offset_sec <= ped_end:
                    if ped_end > new_offset:
                        new_offset = ped_end
                    break
            if idx + 1 < len(key_notes):
                next_onset = key_notes[idx + 1].onset_sec
                if new_offset > next_onset:
                    new_offset = max(note.offset_sec, next_onset)
            extended.append(
                NoteEvent(
                    onset_sec=note.onset_sec,
                    offset_sec=new_offset,
                    key=key,
                    velocity=note.velocity,
                )
            )

    extended.extend(out_of_range)
    extended.sort(key=lambda n: (n.onset_sec, n.key, n.offset_sec))
    return extended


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


class EventIntervalIndex:
    """Sorted interval index for fast exact window slicing of note/pedal sequences.

    Stores events in deterministic sorted order along with ``starts`` (``onset_sec``),
    ``ends`` (``max(offset_sec, onset_sec)``), monotonic ``prefix_max_end``, and 64-event
    ``block_max_end`` maxima. Querying ``[start_sec, end_sec]`` binary-searches ``starts``
    and ``prefix_max_end`` and skips non-overlapping 64-event blocks in ``[lo, mid)`` via
    ``block_max_end``, preserving exact sorted order. Runs in O(log N + K) for typical
    bounded-duration music (worst-case O(log N + K + N / 64) when a single event spans
    most of the piece and pins ``lo`` far before ``mid``).
    """

    _BLOCK_SIZE: int = 64

    __slots__ = ("events", "starts", "ends", "prefix_max_end", "block_max_end")

    def __init__(self, sorted_events: Tuple[object, ...]) -> None:
        self.events = sorted_events
        n = len(sorted_events)
        starts: List[float] = [0.0] * n
        ends: List[float] = [0.0] * n
        prefix_max_end: List[float] = [0.0] * n
        running_max = -math.inf
        for i, ev in enumerate(sorted_events):
            s = float(ev.onset_sec)
            e = float(ev.offset_sec)
            if e < s:
                e = s
            starts[i] = s
            ends[i] = e
            if e > running_max:
                running_max = e
            prefix_max_end[i] = running_max

        block_size = self._BLOCK_SIZE
        num_blocks = (n + block_size - 1) // block_size
        block_max_end: List[float] = [0.0] * num_blocks
        for b in range(num_blocks):
            b_start = b * block_size
            b_end = min(n, b_start + block_size)
            block_max_end[b] = max(ends[b_start:b_end])

        self.starts = starts
        self.ends = ends
        self.prefix_max_end = prefix_max_end
        self.block_max_end = block_max_end

    def __len__(self) -> int:
        return len(self.events)

    @classmethod
    def from_notes(
        cls,
        notes: Sequence[NoteEvent],
        *,
        pre_sorted: bool = False,
    ) -> "EventIntervalIndex":
        if pre_sorted:
            sorted_notes = tuple(notes)
        else:
            sorted_notes = tuple(sorted(notes, key=lambda n: (n.onset_sec, n.key, n.offset_sec)))
        return cls(sorted_notes)

    @classmethod
    def from_pedals(
        cls,
        pedals: Sequence[PedalEvent],
        *,
        pre_sorted: bool = False,
    ) -> "EventIntervalIndex":
        if pre_sorted:
            sorted_pedals = tuple(pedals)
        else:
            sorted_pedals = tuple(sorted(pedals, key=lambda p: (p.onset_sec, p.offset_sec)))
        return cls(sorted_pedals)

    def query(self, start_sec: float, end_sec: float) -> List[object]:
        """Return all events with ``onset_sec <= end_sec`` and ``max(offset_sec, onset_sec) >= start_sec``."""
        events = self.events
        n = len(events)
        if n == 0 or end_sec < start_sec:
            return []

        starts = self.starts
        hi = bisect_right(starts, end_sec)
        if hi == 0:
            return []

        prefix_max_end = self.prefix_max_end
        if prefix_max_end[hi - 1] < start_sec:
            return []

        lo = bisect_left(prefix_max_end, start_sec, 0, hi)
        mid = bisect_left(starts, start_sec, lo, hi)

        if lo >= mid:
            return list(events[mid:hi])

        result: List[object] = []
        ends = self.ends
        block_max_end = self.block_max_end
        block_size = self._BLOCK_SIZE

        i = lo
        while i < mid:
            b = i // block_size
            b_end = min(mid, (b + 1) * block_size)
            if block_max_end[b] >= start_sec:
                for j in range(i, b_end):
                    if ends[j] >= start_sec:
                        result.append(events[j])
            i = b_end

        if mid < hi:
            result.extend(events[mid:hi])
        return result


TUNING_JITTER_DEFAULT_MAX_CENTS: float = 30.0
_TUNING_JITTER_DOMAIN_TAG: bytes = b"a2m_tuning_jitter_v1"

SampleGridSpec = Union[
    Tuple[int, int, int],
    Tuple[int, int, int, float],
    Tuple[int, int, int, float, Optional[int]],
    Sequence[object],
]


def sample_tuning_jitter_ratio(
    jitter_seed: int,
    probability: float,
    max_cents: float = TUNING_JITTER_DEFAULT_MAX_CENTS,
) -> Optional[float]:
    """Deterministically draw an optional pitch-shift resampling ``ratio = 2**(cents / 1200)``.

    Matches Rust ``python.rs::sample_tuning_jitter_ratio_from_seed`` bit-for-bit via SHA-256:
    returns ``None`` when disabled (``probability <= 0``), not triggered, or within ``1e-9`` of ``1.0``.
    """
    if isinstance(probability, (bool, np.bool_)) or isinstance(max_cents, (bool, np.bool_)):
        raise ValueError("probability and max_cents must be real numbers, not bool")
    p = float(probability)
    mc = float(max_cents)
    if not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError(f"probability must be finite and in [0.0, 1.0], got {probability!r}")
    if not math.isfinite(mc) or mc < 0.0:
        raise ValueError(f"max_cents must be finite and >= 0.0, got {max_cents!r}")
    if p <= 0.0 or mc <= 0.0:
        return None

    seed_u64 = int(jitter_seed) & ((1 << 64) - 1)
    h = hashlib.sha256()
    h.update(_TUNING_JITTER_DOMAIN_TAG)
    h.update(seed_u64.to_bytes(8, "little"))
    digest = h.digest()

    w0 = int.from_bytes(digest[0:8], "little")
    u_prob = float(w0 >> 11) * (1.0 / float(1 << 53))
    if u_prob >= p:
        return None

    w1 = int.from_bytes(digest[8:16], "little")
    u_unit = float(w1 >> 11) * (1.0 / float((1 << 53) - 1))
    cents_clamped = min(mc, 49.0)
    cents = -cents_clamped + (2.0 * cents_clamped) * u_unit
    ratio = math.pow(2.0, cents / 1200.0)
    if not math.isfinite(ratio) or ratio <= 0.0 or abs(ratio - 1.0) < 1e-9:
        return None
    return ratio


def compute_jittered_backing_frames(
    avail_src: int,
    samples_per_window: int,
    num_frames: int,
    ratio: float = 1.0,
) -> int:
    """Compute valid output frames ``V = min(T, ceil(A * T / (r * N)))`` from actual source samples ``A``.

    Excludes sinc filter context taps, preserves exact integer arithmetic when ``ratio == 1.0``,
    and enforces the resampler's exact source-position inequality ``(f * N / T) * r < A`` against
    floating-point ceiling overshoot (e.g. ``A=65928, N=80000, T=250, r=1.005`` -> ``205``).
    """
    a = int(avail_src)
    spw = int(samples_per_window)
    nf = int(num_frames)
    if a <= 0 or spw <= 0 or nf <= 0:
        return 0
    if isinstance(ratio, (bool, np.bool_)):
        raise ValueError("ratio must be a finite positive float, not bool")
    r = float(ratio)
    if not math.isfinite(r) or r <= 0.0:
        raise ValueError(f"ratio must be finite and positive, got {ratio!r}")
    if r == 1.0:
        return min(nf, (a * nf + spw - 1) // spw)
    a_f = float(a)
    nf_f = float(nf)
    exact_frames = float(a * nf) / (float(spw) * r)
    v = min(nf, int(math.ceil(exact_frames)))
    while v > 0 and (float((v - 1) * spw) / nf_f) * r >= a_f:
        v -= 1
    while v < nf and (float(v * spw) / nf_f) * r < a_f:
        v += 1
    return v


def resolve_jittered_window_bounds(
    raw_start_sample: int,
    total_samples: int,
    samples_per_window: int,
    num_frames: int,
    ratio: float,
    sinc_half_width: int = 4,
) -> Tuple[int, int, int, int, int]:
    """Resolve ``(eff_start_sample, avail_src, valid_frames, pre_offset, read_after)`` for a jittered window."""
    raw_s = int(raw_start_sample)
    total_s = max(0, int(total_samples))
    spw = int(samples_per_window)
    nf = int(num_frames)
    r = float(ratio)
    needed_span = int(math.ceil(float(spw) * r))
    if r > 1.0 and raw_s + spw <= total_s and raw_s + needed_span > total_s:
        eff_start = min(raw_s, total_s - needed_span) if total_s >= needed_span else 0
    else:
        eff_start = raw_s
    avail_src = max(0, total_s - eff_start)
    valid_frames = compute_jittered_backing_frames(avail_src, spw, nf, r)
    pre_offset = min(eff_start, max(0, int(sinc_half_width) - 1))
    post_with_guard = (
        0
        if spw <= 0
        else int(math.floor(float(spw - 1) * r)) + 1 + int(sinc_half_width)
    )
    read_after = min(avail_src, post_with_guard)
    return eff_start, avail_src, valid_frames, pre_offset, read_after


def parse_sample_window_grid(
    sample_grid: SampleGridSpec,
) -> Tuple[int, int, int, float, Optional[int]]:
    """Normalize a 3-, 4-, or 5-element ``sample_grid`` tuple to ``(start, sr, spw, ratio, source_end)``."""
    n = len(sample_grid)
    if not (3 <= n <= 5):
        raise ValueError(f"sample_grid must have 3, 4, or 5 elements, got {n}")
    g_start = int(sample_grid[0])
    g_sr = int(sample_grid[1])
    g_spw = int(sample_grid[2])
    if n >= 4 and sample_grid[3] is not None:
        raw_r = sample_grid[3]
        if isinstance(raw_r, (bool, np.bool_)):
            raise ValueError("sample_grid ratio must be a finite positive float, not bool")
        g_ratio = float(raw_r)
        if not math.isfinite(g_ratio) or g_ratio <= 0.0:
            raise ValueError(f"sample_grid ratio must be finite and positive, got {raw_r!r}")
    else:
        g_ratio = 1.0
    g_src_end: Optional[int] = None
    if n == 5 and sample_grid[4] is not None:
        g_src_end = int(sample_grid[4])
    return g_start, g_sr, g_spw, g_ratio, g_src_end


def sample_window_grid_bounds_sec(
    start_sample: int,
    sample_rate: int,
    samples_per_window: int,
    num_frames: int,
    valid_frames: int,
    ratio: float = 1.0,
) -> Tuple[float, float]:
    """Match Rust ``common.rs::SampleWindowGrid::window_bounds_sec`` bit-for-bit."""
    start_sec = float(start_sample) / float(sample_rate)
    end_den = float(int(sample_rate) * int(num_frames))
    r = float(ratio)
    if r == 1.0:
        end_num = float(int(start_sample) * int(num_frames) + int(valid_frames) * int(samples_per_window))
    else:
        end_num = float(int(start_sample) * int(num_frames)) + float(int(valid_frames) * int(samples_per_window)) * r
    return start_sec, end_num / end_den


def window_event_query_bounds(
    window_start_sec: float,
    valid_frames: int,
    duration_per_frame: float,
    *,
    onset_radius_secs: float = DEFAULT_ONSET_RADIUS_SECS,
    offset_radius_secs: float = DEFAULT_OFFSET_RADIUS_SECS,
    pedal_radius_secs: float = DEFAULT_PEDAL_RADIUS_SECS,
    window_end_sec: Optional[float] = None,
    ratio: float = 1.0,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Return conservative ``((note_lo, note_hi), (pedal_lo, pedal_hi))`` query intervals in seconds.

    Every NoteEvent/PedalEvent that can affect any frame in ``[0, valid_frames)`` of
    ``build_factored_targets`` is guaranteed to overlap its returned interval (scaling both the
    window span and triangle skirt margins by ``ratio`` when ``ratio != 1.0``).
    """
    r = float(ratio)
    if not math.isfinite(r) or r <= 0.0:
        raise ValueError(f"ratio must be finite and positive, got {ratio!r}")
    if window_end_sec is None:
        span_sec = valid_frames * duration_per_frame
        resolved_end_sec = window_start_sec + (span_sec if r == 1.0 else span_sec * r)
    else:
        resolved_end_sec = float(window_end_sec)
    onset_radius_frames = max(1.0, onset_radius_secs / duration_per_frame)
    offset_radius_frames = max(1.0, offset_radius_secs / duration_per_frame)
    pedal_radius_frames = max(1.0, pedal_radius_secs / duration_per_frame)

    note_margin = (max(onset_radius_frames, offset_radius_frames) + 2.0) * duration_per_frame
    pedal_margin = (pedal_radius_frames + 2.0) * duration_per_frame
    if r != 1.0:
        note_margin *= r
        pedal_margin *= r
    return (
        (window_start_sec - note_margin, resolved_end_sec + note_margin),
        (window_start_sec - pedal_margin, resolved_end_sec + pedal_margin),
    )


def build_factored_targets(
    notes: Sequence[NoteEvent],
    num_frames: int,
    duration_per_frame: float,
    *,
    pedals: Optional[Sequence[PedalEvent]] = None,
    has_pedal: Optional[bool] = None,
    window_start_sec: float = 0.0,
    window_end_sec: Optional[float] = None,
    valid_frames: Optional[int] = None,
    onset_radius_secs: float = DEFAULT_ONSET_RADIUS_SECS,
    offset_radius_secs: float = DEFAULT_OFFSET_RADIUS_SECS,
    pedal_radius_secs: float = DEFAULT_PEDAL_RADIUS_SECS,
    pre_sorted: bool = False,
    sample_grid: Optional[SampleGridSpec] = None,
) -> np.ndarray:
    """Construct packed `(num_frames, 444)` factored training targets from note and pedal events.

    When ``sample_grid=(start_sample, sample_rate, samples_per_window[, ratio[, source_end_sample]])``
    is supplied, frame positions and half-open attack bounds are evaluated in exact integer-backed
    sample-frame coordinates ``(t * sr - start_sample) * num_frames / (spw * ratio)`` matching
    Rust ``common.rs::SampleWindowGrid`` bit-for-bit.
    """
    if duration_per_frame <= 0.0:
        raise ValueError(f"duration_per_frame must be positive, got {duration_per_frame}")
    if valid_frames is None:
        valid_frames = num_frames
    valid_frames = max(0, min(int(valid_frames), int(num_frames)))

    targets = np.zeros((num_frames, PACKED_TARGET_DIM), dtype=np.float32)
    if valid_frames <= 0:
        return targets

    use_sample_grid = False
    grid_start_s = 0
    grid_sr_f = 0.0
    grid_spw_f = 1.0
    grid_den_f = 1.0
    grid_nf_f = float(num_frames)
    grid_ratio_f = 1.0
    grid_src_end_f: Optional[float] = None
    grid_start_scaled = 0.0
    grid_end_scaled = 0.0
    if sample_grid is not None:
        g_start, g_sr, g_spw, g_ratio, g_src_end = parse_sample_window_grid(sample_grid)
        if g_sr > 0 and g_spw > 0 and num_frames > 0:
            use_sample_grid = True
            grid_start_s = g_start
            grid_sr_f = float(g_sr)
            grid_spw_f = float(g_spw)
            grid_ratio_f = g_ratio
            grid_den_f = grid_spw_f if g_ratio == 1.0 else (grid_spw_f * g_ratio)
            if g_src_end is not None:
                grid_src_end_f = float(g_src_end)
            grid_start_scaled = float(g_start * int(num_frames))
            if g_ratio == 1.0:
                grid_end_scaled = float(g_start * int(num_frames) + int(valid_frames) * g_spw)
            else:
                grid_end_scaled = grid_start_scaled + float(int(valid_frames) * g_spw) * g_ratio

    onset = targets[:, ONSET_SLICE]
    offset = targets[:, OFFSET_SLICE]
    frame = targets[:, FRAME_SLICE]
    velocity = targets[:, VELOCITY_SLICE]
    pedal = targets[:, PEDAL_SLICE]
    velocity_mask = targets[:, VELOCITY_MASK_SLICE]

    onset_radius_frames = max(1.0, onset_radius_secs / duration_per_frame)
    offset_radius_frames = max(1.0, offset_radius_secs / duration_per_frame)
    pedal_radius_frames = max(1.0, pedal_radius_secs / duration_per_frame)
    resolved_window_end_sec = (
        window_start_sec + valid_frames * duration_per_frame
        if window_end_sec is None
        else float(window_end_sec)
    )

    sorted_notes = (
        notes
        if pre_sorted
        else sorted(notes, key=lambda n: (n.onset_sec, n.key, n.offset_sec))
    )
    for note in sorted_notes:
        if not (0 <= note.key < NUM_PIANO_KEYS):
            continue
        if (
            use_sample_grid
            and grid_src_end_f is not None
            and (
                note.onset_sec >= (grid_src_end_f / grid_sr_f)
                or (note.onset_sec * grid_sr_f) >= (grid_src_end_f - 1e-9)
            )
        ):
            continue
        if use_sample_grid:
            onset_pos = ((note.onset_sec * grid_sr_f - float(grid_start_s)) * grid_nf_f) / grid_den_f
            raw_offset_pos = (
                (note.offset_sec * grid_sr_f - float(grid_start_s)) * grid_nf_f
            ) / grid_den_f
        else:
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

        if use_sample_grid:
            if grid_ratio_f == 1.0 and grid_src_end_f is None:
                onset_scaled = note.onset_sec * grid_sr_f * grid_nf_f
                in_window = valid_frames > 0 and grid_start_scaled <= onset_scaled < grid_end_scaled
            else:
                if grid_src_end_f is not None and (
                    note.onset_sec >= (grid_src_end_f / grid_sr_f)
                    or (note.onset_sec * grid_sr_f) >= (grid_src_end_f - 1e-9)
                ):
                    in_window = False
                else:
                    onset_scaled = note.onset_sec * grid_sr_f * grid_nf_f
                    in_window = valid_frames > 0 and grid_start_scaled <= onset_scaled < grid_end_scaled
        else:
            in_window = valid_frames > 0 and window_start_sec <= note.onset_sec < resolved_window_end_sec
        if in_window:
            onset_idx = min(max(frame_start, 0), valid_frames - 1)
            velocity_mask[onset_idx, note.key] = 1.0
            velocity[onset_idx, note.key] = vel_norm

    if has_pedal is None:
        has_pedal = pedals is not None

    if has_pedal:
        targets[:valid_frames, PEDAL_MASK_INDEX] = 1.0
        if pedals:
            sorted_pedals = (
                pedals
                if pre_sorted
                else sorted(pedals, key=lambda p: (p.onset_sec, p.offset_sec))
            )
            for ped in sorted_pedals:
                if not pedal_value_is_sustained(ped.value):
                    continue
                if (
                    use_sample_grid
                    and grid_src_end_f is not None
                    and (
                        ped.onset_sec >= (grid_src_end_f / grid_sr_f)
                        or (ped.onset_sec * grid_sr_f) >= (grid_src_end_f - 1e-9)
                    )
                ):
                    continue
                if use_sample_grid:
                    onset_pos = (
                        (ped.onset_sec * grid_sr_f - float(grid_start_s)) * grid_nf_f
                    ) / grid_den_f
                    raw_offset_pos = (
                        (ped.offset_sec * grid_sr_f - float(grid_start_s)) * grid_nf_f
                    ) / grid_den_f
                else:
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
    if not (math.isfinite(prev_v) and math.isfinite(curr_v) and math.isfinite(next_v)):
        return 0.0
    denom = 2.0 * (2.0 * curr_v - prev_v - next_v)
    if not math.isfinite(denom) or abs(denom) < 1e-6:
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


def _precompute_offset_confirm_lookahead(
    frame_col: np.ndarray,
    onset_peaks: np.ndarray,
    frame_threshold: float,
    confirm_threshold: float,
) -> Tuple[List[int], List[int]]:
    """Precompute O(1)-query lookahead arrays for offset-peak confirmation hysteresis in O(T).

    Returns ``(next_accepted_onset, next_confirm_fail)`` mirroring Rust
    ``common::precompute_offset_confirm_lookahead`` bit-for-bit.
    """
    num_frames = int(frame_col.shape[0])
    next_onset = [num_frames] * num_frames
    next_fail = [num_frames] * num_frames
    cur_onset = num_frames
    cur_fail = num_frames
    for k in range(num_frames - 1, -1, -1):
        if onset_peaks[k] and not _is_edge_peak_without_activity(
            k, num_frames, frame_col, frame_threshold
        ):
            cur_onset = k
        vf = float(frame_col[k])
        if not (math.isfinite(vf) and vf >= confirm_threshold):
            cur_fail = k
        next_onset[k] = cur_onset
        next_fail[k] = cur_fail
    return next_onset, next_fail


def _offset_peak_suppressed_by_lookahead(
    t: int,
    num_frames: int,
    confirm_frames: int,
    lookahead: Optional[Tuple[List[int], List[int]]],
) -> bool:
    """Return True if an offset peak at ``t`` is contradicted by sustained frame activity across
    ``(t + 1) .. end`` where ``end = min(num_frames, t + 1 + confirm_frames, next_onset[t + 1])``.
    """
    if lookahead is None or confirm_frames <= 0:
        return False
    start = t + 1
    if start >= num_frames:
        return False
    next_onset, next_fail = lookahead
    end = min(num_frames, start + confirm_frames, next_onset[start])
    return start < end and next_fail[start] >= end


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


def _readout_velocity(
    vel_col: np.ndarray,
    frame_col: np.ndarray,
    start_f: int,
    end_f: int,
    mode: str,
) -> float:
    """Read normalized velocity in [0.0, 1.0] for a decoded note spanning [start_f, end_f)."""
    if mode == "peak":
        return min(max(float(vel_col[start_f]), 0.0), 1.0)

    # "attack_window": frame-weighted mean over [start_f, min(start_f + 2, end_f - 1)]
    # (half-open [start_f, min(num_frames, start_f + 3, max(start_f + 1, end_f))))
    num_frames = int(vel_col.shape[0])
    hi = min(num_frames, start_f + 3, max(start_f + 1, end_f))
    num = 0.0
    den = 0.0
    for k in range(start_f, hi):
        w = max(0.0, float(frame_col[k]))
        v = min(max(float(vel_col[k]), 0.0), 1.0)
        num += w * v
        den += w
    if den > 1e-6:
        return min(max(num / den, 0.0), 1.0)
    return min(max(float(vel_col[start_f]), 0.0), 1.0)


def _decode_pedal_intervals(
    p_onset: np.ndarray,
    p_offset: np.ndarray,
    p_frame: np.ndarray,
    *,
    onset_threshold: float,
    offset_threshold: float,
    frame_threshold: float,
) -> List[Tuple[float, float]]:
    """Decode sustain pedal intervals as monotonically non-overlapping `(onset_subframe, offset_subframe)` tuples."""
    num_frames = int(p_frame.shape[0])
    if num_frames == 0:
        return []

    p_onset_peaks = _find_local_peaks(p_onset, onset_threshold)
    p_offset_peaks = _find_local_peaks(p_offset, offset_threshold)

    intervals: List[Tuple[float, float]] = []
    active_pedal: Optional[Tuple[int, float]] = None  # (start_frame, start_subframe)
    suppress_frame_reopen = False

    for t in range(num_frames):
        frame_val = float(p_frame[t])
        frame_active = frame_val >= frame_threshold
        frame_below = frame_val < frame_threshold
        if p_onset_peaks[t] and not _is_edge_peak_without_activity(
            t, num_frames, p_frame, frame_threshold
        ):
            sub_t = max(0.0, t + _parabolic_shift(p_onset, t))
            if active_pedal is not None:
                _, start_sub = active_pedal
                end_sub = max(sub_t, start_sub + 1.0)
                intervals.append((start_sub, end_sub))
                sub_t = max(sub_t, end_sub)
            elif intervals:
                sub_t = max(sub_t, intervals[-1][1])
            active_pedal = (t, sub_t)
            suppress_frame_reopen = False
        elif active_pedal is None:
            if frame_below:
                suppress_frame_reopen = False
            elif frame_active and not suppress_frame_reopen:
                start_sub = float(t)
                if intervals:
                    start_sub = max(start_sub, intervals[-1][1])
                active_pedal = (t, start_sub)
        elif t > active_pedal[0]:
            if p_offset_peaks[t] or frame_below:
                _, start_sub = active_pedal
                end_sub = (
                    t + _parabolic_shift(p_offset, t) if p_offset_peaks[t] else float(t)
                )
                end_sub = max(end_sub, start_sub + 1.0)
                intervals.append((start_sub, end_sub))
                active_pedal = None
                suppress_frame_reopen = bool(p_offset_peaks[t] and not frame_below)

    if active_pedal is not None:
        _, start_sub = active_pedal
        end_sub = max(float(num_frames), start_sub + 1.0)
        intervals.append((start_sub, end_sub))

    return intervals


def _extend_key_notes_with_pedals(
    key_notes: List[Tuple[float, float, int, float]],
    ext_pedals: Sequence[Tuple[float, float]],
    num_frames: int,
) -> List[Tuple[float, float, int, float]]:
    """Extend note offsets ending inside a sustain pedal interval to pedal release.

    Capped at the next same-key onset and at track end (`num_frames`).
    Notes started before a pedal hold whose offset lands at the shared re-pedal boundary or
    within `REPEDAL_GUARD_FRAMES` of `ped_start_sub` are not chained into the new pedal hold.
    Input `key_notes` must belong to a single key in ascending onset order.
    """
    if not key_notes or not ext_pedals:
        return key_notes

    extended: List[Tuple[float, float, int, float]] = []
    n = len(key_notes)
    for idx, (onset_sub, offset_sub, key, vel_norm) in enumerate(key_notes):
        new_offset_sub = offset_sub
        for ped_start_sub, ped_end_sub in ext_pedals:
            if offset_sub < ped_start_sub:
                break
            if ped_start_sub <= offset_sub < ped_end_sub:
                # Prevent re-pedal chaining across shared boundaries or small onset/offset jitter
                if onset_sub < ped_start_sub and offset_sub <= ped_start_sub + REPEDAL_GUARD_FRAMES:
                    break
                new_offset_sub = max(new_offset_sub, ped_end_sub)
                break
        track_end_sub = max(offset_sub, float(num_frames))
        if new_offset_sub > track_end_sub:
            new_offset_sub = track_end_sub
        if idx + 1 < n:
            next_onset_sub = key_notes[idx + 1][0]
            if new_offset_sub > next_onset_sub:
                new_offset_sub = max(offset_sub, next_onset_sub)
        extended.append((onset_sub, new_offset_sub, key, vel_norm))
    return extended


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
    config = validate_decode_config(config)
    duration_per_frame = validate_duration_per_frame(duration_per_frame)

    onset_arr = np.asarray(onset, dtype=np.float32)
    offset_arr = np.asarray(offset, dtype=np.float32)
    frame_arr = np.asarray(frame, dtype=np.float32)
    velocity_arr = np.asarray(velocity, dtype=np.float32)

    num_frames, num_keys = onset_arr.shape
    required_gap = max(1, int(config.min_gap_frames))

    pedal_intervals: List[Tuple[float, float]] = []
    ext_pedal_intervals: List[Tuple[float, float]] = []
    if pedal is not None:
        pedal_arr = np.asarray(pedal, dtype=np.float32)
        if pedal_arr.ndim == 2 and pedal_arr.shape[0] == num_frames and pedal_arr.shape[1] >= NUM_PEDAL_CHANNELS:
            p_onset = pedal_arr[:, 0]
            p_offset = pedal_arr[:, 1]
            p_frame = pedal_arr[:, 2]
            pedal_intervals = _decode_pedal_intervals(
                p_onset,
                p_offset,
                p_frame,
                onset_threshold=config.pedal_onset_threshold,
                offset_threshold=config.pedal_offset_threshold,
                frame_threshold=config.pedal_frame_threshold,
            )
            if config.pedal_extend_threshold is not None:
                if float(config.pedal_extend_threshold) == float(config.pedal_frame_threshold):
                    ext_pedal_intervals = pedal_intervals
                else:
                    ext_pedal_intervals = _decode_pedal_intervals(
                        p_onset,
                        p_offset,
                        p_frame,
                        onset_threshold=config.pedal_onset_threshold,
                        offset_threshold=config.pedal_offset_threshold,
                        frame_threshold=float(config.pedal_extend_threshold),
                    )

    raw_notes: List[Tuple[float, float, int, float]] = []

    for key in range(num_keys):
        onset_col = onset_arr[:, key]
        offset_col = offset_arr[:, key]
        frame_col = frame_arr[:, key]
        vel_col = velocity_arr[:, key]

        onset_peaks = _find_local_peaks(onset_col, config.onset_threshold)
        offset_peaks = _find_local_peaks(offset_col, config.offset_threshold)
        confirm_frames_int = int(config.offset_confirm_frames)
        offset_confirm_lookahead = (
            _precompute_offset_confirm_lookahead(
                frame_col,
                onset_peaks,
                float(config.frame_threshold),
                float(config.offset_confirm_frame_threshold),
            )
            if (config.offset_confirm_frame_threshold is not None and confirm_frames_int > 0)
            else None
        )

        key_notes: List[Tuple[float, float, int, float]] = []
        active: Optional[Tuple[int, float]] = None  # (start_frame, onset_subframe)
        low_run = 0
        low_start: Optional[int] = None

        for t in range(num_frames):
            if onset_peaks[t] and not _is_edge_peak_without_activity(
                t, num_frames, frame_col, config.frame_threshold
            ):
                sub_t = t + _parabolic_shift(onset_col, t)
                if active is not None:
                    start_f, start_sub = active
                    end_f = max(t, start_f + 1)
                    end_sub = max(sub_t, start_sub + 1.0)
                    vel_norm = _readout_velocity(
                        vel_col, frame_col, start_f, end_f, config.velocity_readout
                    )
                    key_notes.append((max(0.0, start_sub), end_sub, key, vel_norm))
                active = (t, sub_t)
                low_run = 0
                low_start = None
            elif active is not None and t > active[0]:
                if offset_peaks[t] and not _offset_peak_suppressed_by_lookahead(
                    t,
                    num_frames,
                    confirm_frames_int,
                    offset_confirm_lookahead,
                ):
                    start_f, start_sub = active
                    end_f = max(t, start_f + 1)
                    end_sub = max(t + _parabolic_shift(offset_col, t), start_sub + 1.0)
                    vel_norm = _readout_velocity(
                        vel_col, frame_col, start_f, end_f, config.velocity_readout
                    )
                    key_notes.append((max(0.0, start_sub), end_sub, key, vel_norm))
                    active = None
                    low_run = 0
                    low_start = None
                elif float(frame_col[t]) < config.frame_threshold:
                    if low_run == 0:
                        low_start = t
                    low_run += 1
                    if low_run >= required_gap:
                        start_f, start_sub = active
                        close_f = low_start if low_start is not None else t
                        end_f = max(close_f, start_f + 1)
                        end_sub = max(float(close_f), start_sub + 1.0)
                        vel_norm = _readout_velocity(
                            vel_col, frame_col, start_f, end_f, config.velocity_readout
                        )
                        key_notes.append((max(0.0, start_sub), end_sub, key, vel_norm))
                        active = None
                        low_run = 0
                        low_start = None
                else:
                    low_run = 0
                    low_start = None

        if active is not None:
            start_f, start_sub = active
            close_f = low_start if low_start is not None else num_frames
            end_f = max(close_f, start_f + 1)
            end_sub = max(float(close_f), start_sub + 1.0)
            vel_norm = _readout_velocity(
                vel_col, frame_col, start_f, end_f, config.velocity_readout
            )
            key_notes.append((max(0.0, start_sub), end_sub, key, vel_norm))

        if ext_pedal_intervals:
            key_notes = _extend_key_notes_with_pedals(key_notes, ext_pedal_intervals, num_frames)

        raw_notes.extend(key_notes)

    raw_notes.sort(key=lambda item: (item[0], item[2], item[1]))
    notes = [
        NoteEvent(
            onset_sec=onset_sub * duration_per_frame,
            offset_sec=offset_sub * duration_per_frame,
            key=key,
            velocity=vel_norm,
        )
        for onset_sub, offset_sub, key, vel_norm in raw_notes
    ]
    pedals = [
        PedalEvent(
            onset_sec=onset_sub * duration_per_frame,
            offset_sec=offset_sub * duration_per_frame,
        )
        for onset_sub, offset_sub in pedal_intervals
    ]

    return DecodedTranscription(notes=notes, pedals=pedals)


def decode_packed_probs(
    packed: np.ndarray,
    *,
    duration_per_frame: float = 0.02,
    config: DecodeConfig = DecodeConfig(),
) -> DecodedTranscription:
    """Decode packed predictions or canonical targets into note and pedal events."""
    arr = np.asarray(packed, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] not in (PEDAL_OFFSET, PACKED_HEAD_DIM, PACKED_TARGET_DIM):
        raise ValueError(
            f"Expected {PEDAL_OFFSET}, {PACKED_HEAD_DIM}, or {PACKED_TARGET_DIM} columns, got {arr.shape}"
        )
    return decode_factored_heads(
        arr[:, ONSET_SLICE],
        arr[:, OFFSET_SLICE],
        arr[:, FRAME_SLICE],
        arr[:, VELOCITY_SLICE],
        pedal=arr[:, PEDAL_SLICE] if arr.shape[1] >= PACKED_HEAD_DIM else None,
        duration_per_frame=duration_per_frame,
        config=config,
    )


def build_finger_release_packed_probs(packed_with_key_release: np.ndarray) -> np.ndarray:
    """Remap `(T, 531)` 7-head probabilities to `(T, 355)` using `key_offset` and `key_frame`.

    Expects channel layout `[onset(88), offset(88), frame(88), velocity(88), pedal(3),
    key_offset(88), key_frame(88)]` matching `TranscriptionHeads.to_packed_with_key_release()`.
    """
    arr = np.asarray(packed_with_key_release, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != PACKED_HEAD_WITH_KEY_RELEASE_DIM:
        raise ValueError(
            f"Finger-release decoding requires {PACKED_HEAD_WITH_KEY_RELEASE_DIM} packed probability "
            f"channels ([onset, offset, frame, velocity, pedal, key_offset, key_frame]), got shape {arr.shape}."
        )
    out = np.empty((arr.shape[0], PACKED_HEAD_DIM), dtype=np.float32)
    out[:, ONSET_SLICE] = arr[:, ONSET_SLICE]
    out[:, OFFSET_SLICE] = arr[:, PACKED_KEY_OFFSET_SLICE]
    out[:, FRAME_SLICE] = arr[:, PACKED_KEY_FRAME_SLICE]
    out[:, VELOCITY_SLICE] = arr[:, VELOCITY_SLICE]
    out[:, PEDAL_SLICE] = arr[:, PEDAL_SLICE]
    return out


def decode_finger_release_probs(
    packed_with_key_release: np.ndarray,
    *,
    duration_per_frame: float = 0.02,
    config: DecodeConfig = FINGER_RELEASE_DECODE_CONFIG,
) -> DecodedTranscription:
    """Decode playable finger-release (key-up) note durations from `(T, 531)` 7-head probs."""
    remapped = build_finger_release_packed_probs(packed_with_key_release)
    return decode_packed_probs(remapped, duration_per_frame=duration_per_frame, config=config)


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
                        val = (
                            normalize_velocity(float(row[2].strip()))
                            if len(row) >= 3 and row[2].strip()
                            else 1.0
                        )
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
    include_out_of_range: bool = False,
) -> Tuple[List[NoteEvent], List[PedalEvent], bool]:
    """Parse timed notes and CC64 intervals.

    With `include_out_of_range`, keep all pitches using the same key offset
    (MIDI pitch minus 21), so callers can audit pitches outside the piano range.
    """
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
            if include_out_of_range or MIDI_KEY_MIN <= msg.note <= MIDI_KEY_MAX:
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
