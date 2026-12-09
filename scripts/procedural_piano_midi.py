#!/usr/bin/env python3
"""Procedural pop/jazz/ballad/staccato/repedaling/prior-breaker piano MIDI generator.

Generates 100% commercially spotless, rights-free solo piano performances with
exact sample-aligned ground-truth CSV labels for training and evaluating piano
transcription models:

  - ``performance.mid``       : Type-0 MIDI (TPB=4800, 120 BPM -> 9600 ticks/s)
                                shifted by ``+lead_in_sec`` with continuous or
                                binary CC64 sustain curves and clean post-roll.
  - ``performance.csv``       : Raw finger-up note intervals relative to clip
                                start (``time,duration,key,velocity,event_type``)
                                matching ``labels.py`` / ``grain_loader.py``
                                and preserving ``key_frame``/``key_offset``
                                finger-release supervision.
  - ``performance.pedal.csv`` : Sustain pedal hold intervals derived from the
                                exact finalized CC64 stream (``time,duration,value``).
  - ``metadata.json``         : Deterministic provenance and musical plan summary.

Six distinct styles plus a block-stratified ``mix`` sampler:
  1. ``pop_chords``          : Pop/singer-songwriter progressions, repeated block
                               chords (dry & pedaled), syncopations, bass octaves,
                               and upper-register RH hooks.
  2. ``jazz_voicings``       : 7th/9th/11th/13th & rootless drop-2/Bill Evans
                               voicings, walking & stride bass, offbeat comping,
                               swing/straight feel, and quiet ghost grace notes.
  3. ``ballad_arpeggio``     : Flowing LH broken-chord arpeggios, singing wide-
                               register RH melody, legato repedaling, continuous
                               half-pedal CC64 contours, and quiet finger-lifts
                               under sustain.
  4. ``dry_staccato``        : Zero-pedal crisp staccato chords, Alberti/ragtime/
                               boogie ostinatos, alternating-hand hockets, and
                               trills/tremolos/ornaments.
  5. ``repedaling_study``    : Clean chord-change clears, delayed/syncopated
                               legato repedaling, flutter & half-pedal dips,
                               rapid repeated chords across lifts, and explicit
                               finger-release-under-sustain separation.
  6. ``random_prior_breaker``: Uniform 88-key prior-breaker covering extreme
                               registers, atonal clusters, wide leaps, long
                               sustains, quiet inner voices, sparse pp, and
                               rapid same-key restrikes.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import numbers
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import mido
import numpy as np

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from labels import (  # noqa: E402
    MIDI_KEY_MAX,
    MIDI_KEY_MIN,
    NUM_PIANO_KEYS,
    NoteEvent,
    PedalEvent,
    SUSTAIN_PEDAL_CC,
)

GENERATOR_VERSION: str = "1.0.0"

TPB: int = 4800
TEMPO_US: int = 500_000  # 120 BPM -> 9,600 ticks/sec (~0.10417 ms/tick)
TICKS_PER_SEC: float = TPB * 1_000_000.0 / TEMPO_US  # 9600.0

MIN_KEY: int = MIDI_KEY_MIN  # 21 (A0)
MAX_KEY: int = MIDI_KEY_MAX  # 108 (C8)
SUSTAIN_THRESHOLD: int = SUSTAIN_PEDAL_CC  # 64

NOTE_HEADER: Tuple[str, ...] = ("time", "duration", "key", "velocity", "event_type")
PEDAL_HEADER: Tuple[str, ...] = ("time", "duration", "value")

# Structural defaults at 9600 ticks/sec
DEFAULT_MIN_NOTE_DUR_TICKS: int = 48  # 5.0 ms
DEFAULT_MIN_SAME_KEY_GAP_TICKS: int = 48  # 5.0 ms
MIN_ACTIVE_END_SEC: float = 2.0

STYLES: Tuple[str, ...] = (
    "pop_chords",
    "jazz_voicings",
    "ballad_arpeggio",
    "dry_staccato",
    "repedaling_study",
    "random_prior_breaker",
)
StyleName = Literal[
    "pop_chords",
    "jazz_voicings",
    "ballad_arpeggio",
    "dry_staccato",
    "repedaling_study",
    "random_prior_breaker",
    "mix",
]
VALID_STYLES: Tuple[str, ...] = STYLES + ("mix",)

TONIC_NAMES: Tuple[str, ...] = (
    "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"
)


# ---------------------------------------------------------------------------
# Public Configuration & Output Containers
# ---------------------------------------------------------------------------


def _validate_real(name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _validate_tick_aligned(name: str, value: float) -> int:
    ticks_f = value * TICKS_PER_SEC
    ticks_i = int(round(ticks_f))
    if abs(ticks_f - ticks_i) > 1e-6:
        raise ValueError(
            f"{name} ({value!r} s) must align to the {int(TICKS_PER_SEC)} ticks/sec grid "
            f"(error {abs(ticks_f - ticks_i):.3g} ticks); use a multiple of 1/{int(TICKS_PER_SEC)} s "
            "(e.g., 0.005 s or 0.1 s)."
        )
    return ticks_i


@dataclass(frozen=True)
class ClipConfig:
    """Clip timing geometry and CC64 rendering mode.

    All timing boundaries must align to the 9,600 ticks/sec integer grid so
    MIDI track length, lead-in crop origin, and CSV labels agree exactly.
    """

    lead_in_sec: float = 1.0
    clip_dur_sec: float = 30.0
    active_end_sec: float = 29.0
    pedal_close_sec: float = 29.2
    post_roll_sec: float = 2.0
    binarize_cc64: bool = False

    def __post_init__(self) -> None:
        lead_in = _validate_real("lead_in_sec", self.lead_in_sec)
        clip_dur = _validate_real("clip_dur_sec", self.clip_dur_sec)
        active_end = _validate_real("active_end_sec", self.active_end_sec)
        pedal_close = _validate_real("pedal_close_sec", self.pedal_close_sec)
        post_roll = _validate_real("post_roll_sec", self.post_roll_sec)
        if not isinstance(self.binarize_cc64, bool):
            raise ValueError(f"binarize_cc64 must be bool, got {self.binarize_cc64!r}")
        if lead_in < 0.0:
            raise ValueError(f"lead_in_sec must be >= 0, got {lead_in}")
        if post_roll < 0.0:
            raise ValueError(f"post_roll_sec must be >= 0, got {post_roll}")
        if clip_dur <= 0.0:
            raise ValueError(f"clip_dur_sec must be > 0, got {clip_dur}")
        if active_end < MIN_ACTIVE_END_SEC:
            raise ValueError(f"active_end_sec must be >= {MIN_ACTIVE_END_SEC}, got {active_end}")
        if not (active_end <= pedal_close <= clip_dur):
            raise ValueError(
                f"Expected active_end_sec ({active_end}) <= pedal_close_sec ({pedal_close}) "
                f"<= clip_dur_sec ({clip_dur})"
            )
        _validate_tick_aligned("lead_in_sec", lead_in)
        _validate_tick_aligned("clip_dur_sec", clip_dur)
        _validate_tick_aligned("active_end_sec", active_end)
        _validate_tick_aligned("pedal_close_sec", pedal_close)
        _validate_tick_aligned("post_roll_sec", post_roll)

    @property
    def lead_in_ticks(self) -> int:
        return sec_to_tick(self.lead_in_sec)

    @property
    def clip_dur_ticks(self) -> int:
        return sec_to_tick(self.clip_dur_sec)

    @property
    def active_end_ticks(self) -> int:
        return sec_to_tick(self.active_end_sec)

    @property
    def pedal_close_ticks(self) -> int:
        return sec_to_tick(self.pedal_close_sec)

    @property
    def post_roll_ticks(self) -> int:
        return sec_to_tick(self.post_roll_sec)

    @property
    def render_total_ticks(self) -> int:
        return self.lead_in_ticks + self.clip_dur_ticks + self.post_roll_ticks

    @property
    def render_total_sec(self) -> float:
        return self.render_total_ticks / TICKS_PER_SEC


@dataclass(frozen=True)
class RawNote:
    """Intermediate clip-relative note event prior to integer-tick canonicalization."""

    onset_sec: float
    offset_sec: float
    midi_key: int
    velocity: int
    hand: str = "rh"
    voice: str = "melody"
    intended_sec: Optional[float] = None


@dataclass(frozen=True)
class RawCC64:
    """Intermediate clip-relative CC64 sustain control point."""

    time_sec: float
    value: int


@dataclass(frozen=True)
class GeneratedClip:
    """Authoritative generated MIDI, ground-truth labels, and metadata."""

    midi: mido.MidiFile
    gt_notes: Tuple[NoteEvent, ...]
    gt_pedals: Tuple[PedalEvent, ...]
    metadata: Dict[str, Any]


# ---------------------------------------------------------------------------
# Deterministic Seeding & Stratified Samplers
# ---------------------------------------------------------------------------


def derive_stream_seed(seed: int, clip_index: int, stream: str) -> int:
    """Derive a deterministic 64-bit unsigned seed from ``(seed, clip_index, stream)``."""
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, numbers.Integral):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if isinstance(clip_index, (bool, np.bool_)) or not isinstance(clip_index, numbers.Integral):
        raise ValueError(f"clip_index must be an integer, got {clip_index!r}")
    if int(clip_index) < 0:
        raise ValueError(f"clip_index must be >= 0, got {clip_index}")
    h = hashlib.blake2b(digest_size=8)
    h.update(f"proc_piano_v{GENERATOR_VERSION}|{int(seed)}|{int(clip_index)}|{stream}".encode("utf-8"))
    return int.from_bytes(h.digest(), "little")


def _rng(seed: int, clip_index: int, stream: str) -> np.random.Generator:
    return np.random.default_rng(derive_stream_seed(seed, clip_index, stream))


def resolve_style(seed: int, clip_index: int, style: StyleName) -> str:
    """Resolve ``style`` (expanding ``'mix'`` via block-balanced 6-style shuffles)."""
    if style not in VALID_STYLES:
        raise ValueError(f"Unknown style {style!r}; expected one of {VALID_STYLES}")
    if style != "mix":
        return style
    block_idx = int(clip_index) // len(STYLES)
    pos = int(clip_index) % len(STYLES)
    order = list(STYLES)
    _rng(seed, block_idx, "mix_block_order").shuffle(order)
    return order[pos]


def _sample_stratified_tonic(seed: int, clip_index: int, style: str) -> int:
    """Sample a tonic pitch-class in 0..11 with block-balanced coverage across 12 keys."""
    block_idx = int(clip_index) // 12
    pos = int(clip_index) % 12
    bag = list(range(12))
    _rng(seed, block_idx, f"tonic_bag_{style}").shuffle(bag)
    return int(bag[pos])


def _sample_88_key_bag(seed: int, clip_index: int, count: int) -> List[int]:
    """Draw ``count`` anchor pitches from a deterministic shuffled 88-key stream."""
    out: List[int] = []
    start_global = int(clip_index) * count
    for g in range(start_global, start_global + count):
        block_idx = g // NUM_PIANO_KEYS
        pos = g % NUM_PIANO_KEYS
        bag = list(range(MIN_KEY, MAX_KEY + 1))
        _rng(seed, block_idx, "prior_breaker_88_bag").shuffle(bag)
        out.append(int(bag[pos]))
    return out


# ---------------------------------------------------------------------------
# Authoritative Integer-Tick Canonicalizer & MIDI/CSV I/O
# ---------------------------------------------------------------------------


def sec_to_tick(t_sec: float) -> int:
    """Convert seconds to integer ticks at 9,600 ticks/sec."""
    return int(round(float(t_sec) * TICKS_PER_SEC))


def canonicalize_events_to_clip(
    raw_notes: Sequence[RawNote],
    raw_cc64: Sequence[RawCC64],
    *,
    config: ClipConfig = ClipConfig(),
    metadata: Optional[Dict[str, Any]] = None,
    min_dur_ticks: int = DEFAULT_MIN_NOTE_DUR_TICKS,
    min_gap_ticks: int = DEFAULT_MIN_SAME_KEY_GAP_TICKS,
) -> GeneratedClip:
    """Convert clip-relative raw notes & CC64 samples into authoritative MIDI + GT labels.

    Guarantees:
      - Every MIDI note has ``21 <= key <= 108``, ``1 <= vel <= 127``,
        strictly positive duration, and zero same-pitch overlaps.
      - Every note starts and ends within ``[0, config.active_end_sec]``.
      - Every CC64 change lies within ``[0, config.pedal_close_sec]``, closes
        cleanly to ``0`` by ``config.pedal_close_sec``, and has no redundant
        consecutive values.
      - ``gt_notes`` and ``gt_pedals`` are derived directly from the exact
        finalized integer-tick event stream so ``labels.parse_midi_file()``
        (shifted by ``-config.lead_in_sec``) matches ``gt_notes`` and
        ``gt_pedals`` to sub-microsecond exactness.
    """
    if min_dur_ticks < 1 or min_gap_ticks < 1:
        raise ValueError(
            f"min_dur_ticks ({min_dur_ticks}) and min_gap_ticks ({min_gap_ticks}) must be >= 1"
        )

    lead_ticks = config.lead_in_ticks
    active_end_ticks = config.active_end_ticks
    pedal_close_ticks = config.pedal_close_ticks
    clip_dur_ticks = config.clip_dur_ticks
    render_total_ticks = config.render_total_ticks

    # 1. Quantize, resolve same-tick collisions, deduplicate, and close CC64 stream FIRST
    # so note-off shared-tick resolution can guarantee unambiguous MIDI <-> CSV sustain boundaries.
    cc_quantized: List[Tuple[int, int, int]] = []
    for order_idx, rc in enumerate(raw_cc64):
        if not math.isfinite(rc.time_sec):
            continue
        tk = sec_to_tick(rc.time_sec)
        if tk < 0 or tk > pedal_close_ticks:
            continue
        val = max(0, min(127, int(round(rc.value))))
        cc_quantized.append((tk, order_idx, val))
    cc_quantized.sort(key=lambda item: (item[0], item[1]))

    cc_collapsed: List[Tuple[int, int]] = []
    for tk, _order, val in cc_quantized:
        if cc_collapsed and cc_collapsed[-1][0] == tk:
            cc_collapsed[-1] = (tk, val)
        else:
            cc_collapsed.append((tk, val))

    # Avoid an open pedal value at the exact pedal_close_ticks boundary
    if cc_collapsed and cc_collapsed[-1][0] == pedal_close_ticks and cc_collapsed[-1][1] != 0:
        cc_collapsed[-1] = (pedal_close_ticks, 0)

    final_cc64: List[Tuple[int, int]] = []
    last_emit_val = 0
    for tk, raw_val in cc_collapsed:
        emit_val = (127 if raw_val >= SUSTAIN_THRESHOLD else 0) if config.binarize_cc64 else raw_val
        if emit_val != last_emit_val:
            final_cc64.append((tk, emit_val))
            last_emit_val = emit_val

    if last_emit_val != 0:
        close_tk = max(pedal_close_ticks, (final_cc64[-1][0] + 1) if final_cc64 else pedal_close_ticks)
        final_cc64.append((min(close_tk, clip_dur_ticks), 0))
        last_emit_val = 0

    def _extract_pedal_intervals_and_boundaries(
        cc_stream: Sequence[Tuple[int, int]],
    ) -> Tuple[List[Tuple[int, int, float]], set[int], set[int]]:
        intervals: List[Tuple[int, int, float]] = []
        open_ticks: set[int] = set()
        close_ticks: set[int] = set()
        s_down: Optional[Tuple[int, float]] = None
        for tk_c, val_c in cc_stream:
            if s_down is None and val_c >= SUSTAIN_THRESHOLD:
                s_down = (tk_c, val_c / 127.0)
            elif s_down is not None and val_c < SUSTAIN_THRESHOLD:
                p_on, p_val = s_down
                if tk_c > p_on:
                    intervals.append((p_on, tk_c, p_val))
                    open_ticks.add(p_on)
                    close_ticks.add(tk_c)
                s_down = None
        assert s_down is None, "Pedal stream failed to close before clip end"
        return intervals, open_ticks, close_ticks

    _, pedal_open_ticks, pedal_close_ticks_set = _extract_pedal_intervals_and_boundaries(final_cc64)
    pedal_boundary_ticks = pedal_open_ticks | pedal_close_ticks_set

    # 2. Quantize and group valid notes by MIDI key
    notes_by_key: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    for rn in raw_notes:
        key = int(rn.midi_key)
        if not (MIN_KEY <= key <= MAX_KEY):
            continue
        if not (math.isfinite(rn.onset_sec) and math.isfinite(rn.offset_sec)):
            continue
        on_tk = sec_to_tick(rn.onset_sec)
        off_tk = sec_to_tick(rn.offset_sec)
        if on_tk < 0 or on_tk > active_end_ticks - min_dur_ticks:
            continue
        vel = max(1, min(127, int(round(rn.velocity))))
        off_tk = min(active_end_ticks, max(on_tk + min_dur_ticks, off_tk))
        if off_tk <= on_tk:
            continue
        notes_by_key[key].append((on_tk, off_tk, vel))

    # 3. De-overlap per key enforcing BOTH min_dur_ticks and min_gap_ticks, and resolve
    # shared-tick note-off / pedal-crossing ties cleanly (matching MIDI priority note_off < cc64).
    min_onset_sep = min_dur_ticks + min_gap_ticks
    final_notes_by_key: Dict[int, List[Tuple[int, int, int]]] = {}
    unavoidable_open_ties: set[int] = set()

    for key in sorted(notes_by_key.keys()):
        raw_list = sorted(notes_by_key[key], key=lambda item: (item[0], item[1]))
        merged: List[Tuple[int, int, int]] = []
        for on_tk, off_tk, vel in raw_list:
            # Merge strikes too close to fit both min_dur_ticks and min_gap_ticks
            if merged and on_tk < merged[-1][0] + min_onset_sep:
                p_on, p_off, p_vel = merged[-1]
                merged[-1] = (p_on, max(p_off, off_tk), max(p_vel, vel))
            else:
                merged.append((on_tk, off_tk, vel))

        repaired: List[Tuple[int, int, int]] = []
        for idx, (on_tk, off_tk, vel) in enumerate(merged):
            if idx + 1 < len(merged):
                next_on = merged[idx + 1][0]
                off_tk = min(off_tk, next_on - min_gap_ticks)
            assert off_tk - on_tk >= min_dur_ticks, (
                f"Repaired note on key {key} violated min_dur_ticks: {off_tk - on_tk} < {min_dur_ticks}"
            )
            repaired.append((on_tk, off_tk, vel))

        for (on1, off1, _), (on2, _, _) in zip(repaired, repaired[1:]):
            assert on2 - off1 >= min_gap_ticks, (
                f"Repaired notes on key {key} violated min_gap_ticks: {on2 - off1} < {min_gap_ticks}"
            )
        final_notes_by_key[key] = repaired

    # Fixed-point resolution of exact shared-tick ties between note_off and pedal crossings.
    # Guarantees zero notes end on any finalized pedal open/close tick (matching MIDI priority
    # note_off prio 0 < cc64 prio 1/2), even across multi-key chains where shifting one pedal
    # opening by +1 tick lands on another note's offset.
    max_fixpoint_iters = max(16, len(final_cc64) + sum(len(v) for v in final_notes_by_key.values()) + 8)
    for _ in range(max_fixpoint_iters):
        _, pedal_open_ticks, pedal_close_ticks_set = _extract_pedal_intervals_and_boundaries(final_cc64)
        pedal_boundary_ticks = pedal_open_ticks | pedal_close_ticks_set
        unavoidable_open_ties: set[int] = set()
        unavoidable_close_ties: set[int] = set()
        for key, key_notes in final_notes_by_key.items():
            updated_key_notes: List[Tuple[int, int, int]] = []
            for on_tk, off_tk, vel in key_notes:
                while off_tk in pedal_boundary_ticks and off_tk - 1 >= on_tk + min_dur_ticks:
                    off_tk -= 1
                if off_tk in pedal_open_ticks:
                    unavoidable_open_ties.add(off_tk)
                elif off_tk in pedal_close_ticks_set and off_tk < pedal_close_ticks:
                    unavoidable_close_ties.add(off_tk)
                updated_key_notes.append((on_tk, off_tk, vel))
            final_notes_by_key[key] = updated_key_notes

        if not unavoidable_open_ties and not unavoidable_close_ties:
            break

        shifted_cc: List[Tuple[int, int]] = []
        for i_cc, (tk_c, val_c) in enumerate(final_cc64):
            next_tk = final_cc64[i_cc + 1][0] if i_cc + 1 < len(final_cc64) else clip_dur_ticks + 1
            if tk_c in unavoidable_open_ties and val_c >= SUSTAIN_THRESHOLD:
                new_tk = tk_c + 1
                if new_tk < next_tk and new_tk <= pedal_close_ticks:
                    shifted_cc.append((new_tk, val_c))
                # else: a 1-tick pedal press blip swallowed by the tie is omitted cleanly
            elif tk_c in unavoidable_close_ties and val_c < SUSTAIN_THRESHOLD:
                new_tk = tk_c + 1
                if new_tk < next_tk and new_tk <= pedal_close_ticks:
                    shifted_cc.append((new_tk, val_c))
                # else: a 1-tick lift blip colliding with next_tk (e.g. reopen at tk_c+1) merges cleanly
            else:
                shifted_cc.append((tk_c, val_c))
        dedup_cc: List[Tuple[int, int]] = []
        last_v = 0
        for tk_c, val_c in shifted_cc:
            if dedup_cc and dedup_cc[-1][0] == tk_c:
                dedup_cc[-1] = (tk_c, val_c)
            elif val_c != last_v:
                dedup_cc.append((tk_c, val_c))
            last_v = dedup_cc[-1][1] if dedup_cc else 0
        if dedup_cc and dedup_cc[-1][1] != 0:
            dedup_cc.append((min(pedal_close_ticks, max(pedal_close_ticks, dedup_cc[-1][0] + 1)), 0))
        final_cc64 = dedup_cc

    pedal_intervals, final_open_ticks, final_close_ticks = _extract_pedal_intervals_and_boundaries(final_cc64)
    for key, key_notes in final_notes_by_key.items():
        for on_tk, off_tk, _vel in key_notes:
            assert off_tk - on_tk >= min_dur_ticks
            assert off_tk not in final_open_ticks, (
                f"Unresolved note_off == pedal_open tie on key {key} at tick {off_tk}"
            )
            if off_tk < pedal_close_ticks:
                assert off_tk not in final_close_ticks, (
                    f"Unresolved note_off == pedal_close tie on key {key} at tick {off_tk}"
                )

    # 4. Collect finalized MIDI events and ground-truth labels
    midi_events: List[Tuple[int, int, str, int, int]] = []
    gt_notes_list: List[NoteEvent] = []
    for key, key_notes in final_notes_by_key.items():
        for on_tk, off_tk, vel in key_notes:
            midi_events.append((on_tk + lead_ticks, 3, "note_on", key, vel))
            midi_events.append((off_tk + lead_ticks, 0, "note_off", key, 0))
            gt_notes_list.append(
                NoteEvent(
                    onset_sec=on_tk / TICKS_PER_SEC,
                    offset_sec=off_tk / TICKS_PER_SEC,
                    key=key - MIN_KEY,
                    velocity=vel / 127.0,
                )
            )

    for tk_c, emit_val in final_cc64:
        prio = 2 if emit_val >= SUSTAIN_THRESHOLD else 1
        midi_events.append((tk_c + lead_ticks, prio, "cc64", SUSTAIN_PEDAL_CC, emit_val))

    gt_pedals_list: List[PedalEvent] = [
        PedalEvent(
            onset_sec=p_on / TICKS_PER_SEC,
            offset_sec=p_off / TICKS_PER_SEC,
            value=p_val,
        )
        for p_on, p_off, p_val in pedal_intervals
    ]

    # 4. Sort MIDI events and assert strict structural invariants
    midi_events.sort(key=lambda e: (e[0], e[1], e[3]))
    active_keys: set[int] = set()
    for _tk, _prio, kind, a, _b in midi_events:
        if kind == "note_on":
            assert a not in active_keys, f"Same-key overlap detected on MIDI key {a}"
            active_keys.add(a)
        elif kind == "note_off":
            assert a in active_keys, f"Unmatched note_off detected on MIDI key {a}"
            active_keys.discard(a)
    assert not active_keys, f"Unclosed MIDI notes at EOF: {sorted(active_keys)}"

    # 5. Build canonical Type-0 mido.MidiFile
    mf = mido.MidiFile(type=0, ticks_per_beat=TPB)
    tr = mf.add_track()
    tr.append(mido.MetaMessage("set_tempo", tempo=TEMPO_US, time=0))
    tr.append(mido.Message("program_change", channel=0, program=0, time=0))

    cur_tk = 0
    for tk, _prio, kind, a, b in midi_events:
        dt = tk - cur_tk
        assert dt >= 0, f"Non-monotonic MIDI tick: {tk} < {cur_tk}"
        cur_tk = tk
        if kind == "cc64":
            tr.append(mido.Message("control_change", channel=0, control=SUSTAIN_PEDAL_CC, value=b, time=dt))
        else:
            tr.append(mido.Message(kind, channel=0, note=a, velocity=b, time=dt))

    eot_dt = max(0, render_total_ticks - cur_tk)
    tr.append(mido.MetaMessage("end_of_track", time=eot_dt))

    gt_notes_list.sort(key=lambda n: (n.onset_sec, n.key, n.offset_sec))
    gt_pedals_list.sort(key=lambda p: (p.onset_sec, p.offset_sec))

    meta = dict(metadata or {})
    meta.update(
        {
            "generator_version": GENERATOR_VERSION,
            "tpb": TPB,
            "tempo_us": TEMPO_US,
            "lead_in_sec": config.lead_in_sec,
            "clip_dur_sec": config.clip_dur_sec,
            "active_end_sec": config.active_end_sec,
            "pedal_close_sec": config.pedal_close_sec,
            "post_roll_sec": config.post_roll_sec,
            "render_total_sec": config.render_total_sec,
            "binarize_cc64": config.binarize_cc64,
            "num_notes": len(gt_notes_list),
            "num_pedals": len(gt_pedals_list),
            "num_cc64_messages": len(final_cc64),
        }
    )

    return GeneratedClip(
        midi=mf,
        gt_notes=tuple(gt_notes_list),
        gt_pedals=tuple(gt_pedals_list),
        metadata=meta,
    )


def binarize_midi_cc64(
    midi: mido.MidiFile,
    *,
    threshold: int = SUSTAIN_THRESHOLD,
) -> mido.MidiFile:
    """Return a render-only copy of ``midi`` with CC64 binarized to ``0``/``127``.

    Tracks CC64 state independently per MIDI channel. For Type-1 synchronous
    multi-track MIDI files, crossings are evaluated in global playback tick
    order across all tracks so cross-track channel press/release pairs are
    never dropped.
    """
    out = mido.MidiFile(type=midi.type, ticks_per_beat=midi.ticks_per_beat)

    if midi.type == 1 and len(midi.tracks) > 1:
        # Evaluate channel CC64 state in merged global tick order across synchronous tracks
        cc_stream: List[Tuple[int, int, int, int, int]] = []
        for tr_idx, src_tr in enumerate(midi.tracks):
            abs_tk = 0
            for msg_idx, msg in enumerate(src_tr):
                abs_tk += msg.time
                if msg.type == "control_change" and msg.control == SUSTAIN_PEDAL_CC:
                    bval = 127 if msg.value >= threshold else 0
                    cc_stream.append((abs_tk, tr_idx, msg_idx, int(msg.channel), bval))
        cc_stream.sort(key=lambda item: (item[0], item[1], item[2]))

        keep_cc: Dict[Tuple[int, int], int] = {}
        last_by_ch: Dict[int, int] = {}
        for _abs_tk, tr_idx, msg_idx, ch, bval in cc_stream:
            if bval != last_by_ch.get(ch, 0):
                keep_cc[(tr_idx, msg_idx)] = bval
                last_by_ch[ch] = bval

        for tr_idx, src_tr in enumerate(midi.tracks):
            dst_tr = out.add_track()
            pending_dt = 0
            for msg_idx, msg in enumerate(src_tr):
                pending_dt += msg.time
                if msg.type == "control_change" and msg.control == SUSTAIN_PEDAL_CC:
                    if (tr_idx, msg_idx) in keep_cc:
                        dst_tr.append(msg.copy(value=keep_cc[(tr_idx, msg_idx)], time=pending_dt))
                        pending_dt = 0
                else:
                    dst_tr.append(msg.copy(time=pending_dt))
                    pending_dt = 0
        return out

    for src_tr in midi.tracks:
        dst_tr = out.add_track()
        last_cc64_by_ch: Dict[int, int] = {}
        pending_dt = 0
        for msg in src_tr:
            pending_dt += msg.time
            if msg.type == "control_change" and msg.control == SUSTAIN_PEDAL_CC:
                ch = int(msg.channel)
                bval = 127 if msg.value >= threshold else 0
                if bval != last_cc64_by_ch.get(ch, 0):
                    dst_tr.append(msg.copy(value=bval, time=pending_dt))
                    last_cc64_by_ch[ch] = bval
                    pending_dt = 0
            else:
                dst_tr.append(msg.copy(time=pending_dt))
                pending_dt = 0
    return out


_CLIP_FILENAMES: Tuple[str, ...] = (
    "performance.mid",
    "performance.csv",
    "performance.pedal.csv",
    "metadata.json",
)


def _validate_clip_dir_entries(dst: Path, expected_names: Sequence[str], *, overwrite: bool) -> None:
    """Validate destination directory and target file entry types before mutating disk."""
    if dst.is_symlink():
        raise FileExistsError(f"Refusing to write through symlink destination: {dst}")
    if dst.exists() and not dst.is_dir():
        raise FileExistsError(f"Destination exists and is not a directory: {dst}")
    if not dst.exists():
        return
    existing_regular: List[str] = []
    for name in expected_names:
        target = dst / name
        if target.is_symlink():
            raise OSError(f"Refusing to overwrite symlink entry: {target}")
        if target.exists():
            if target.is_dir():
                raise IsADirectoryError(f"Refusing to overwrite directory entry: {target}")
            if not target.is_file():
                raise OSError(f"Refusing to overwrite non-regular file entry: {target}")
            existing_regular.append(name)
    if not overwrite and existing_regular:
        raise FileExistsError(
            f"Refusing to overwrite existing clip files in {dst}: {existing_regular} (pass overwrite=True)"
        )


def write_clip_files(
    clip: GeneratedClip,
    out_dir: Path | str,
    *,
    write_metadata: bool = True,
    overwrite: bool = True,
) -> Dict[str, Path]:
    """Atomically stage and publish ``performance.mid``, ``performance.csv``,
    ``performance.pedal.csv``, and optional ``metadata.json`` into ``out_dir``.

    Validates all target entry types before writing. When overwriting an existing
    clip directory, preserves unrelated entries untouched and rolls back all clip
    files to their previous state if any replacement step fails.
    """
    dst = Path(out_dir)
    expected_names = _CLIP_FILENAMES if write_metadata else _CLIP_FILENAMES[:3]
    _validate_clip_dir_entries(dst, expected_names, overwrite=overwrite)

    dst.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{dst.name}_stage_", dir=str(dst.parent)))
    backup_dir: Optional[Path] = None
    try:
        clip.midi.save(str(stage_dir / "performance.mid"))

        with (stage_dir / "performance.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(NOTE_HEADER)
            for note in clip.gt_notes:
                w.writerow(
                    (
                        f"{note.onset_sec:.9f}",
                        f"{note.duration_sec:.9f}",
                        str(note.midi_key),
                        f"{note.velocity:.9f}",
                        "note",
                    )
                )

        with (stage_dir / "performance.pedal.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(PEDAL_HEADER)
            for ped in clip.gt_pedals:
                w.writerow(
                    (
                        f"{ped.onset_sec:.9f}",
                        f"{ped.duration_sec:.9f}",
                        f"{ped.value:.9f}",
                    )
                )

        if write_metadata:
            (stage_dir / "metadata.json").write_text(
                json.dumps(clip.metadata, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        if not dst.exists():
            os.rename(stage_dir, dst)
        else:
            # Snapshot existing regular clip files so any failure restores the prior complete clip
            # without ever deleting unrelated files/directories or leaving dst absent.
            backup_dir = Path(tempfile.mkdtemp(prefix=f".{dst.name}_bak_", dir=str(dst.parent)))
            backed_up: set[str] = set()
            for name in expected_names:
                src_existing = dst / name
                if src_existing.exists():
                    shutil.copy2(src_existing, backup_dir / name)
                    backed_up.add(name)
            replaced: List[str] = []
            try:
                for name in expected_names:
                    os.replace(stage_dir / name, dst / name)
                    replaced.append(name)
            except Exception:
                # Roll back ONLY entries that were actually replaced so an untouched failing target
                # cannot block cleanup of previously replaced files.
                for name in reversed(replaced):
                    try:
                        if name in backed_up:
                            bak_file = backup_dir / name
                            if bak_file.exists():
                                os.replace(bak_file, dst / name)
                        else:
                            new_file = dst / name
                            if new_file.is_file():
                                new_file.unlink()
                    except OSError:
                        pass
                raise
            shutil.rmtree(backup_dir, ignore_errors=True)
            backup_dir = None
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)

    paths = {
        "midi": dst / "performance.mid",
        "csv": dst / "performance.csv",
        "pedal_csv": dst / "performance.pedal.csv",
    }
    if write_metadata:
        paths["metadata"] = dst / "metadata.json"
    return paths


# ---------------------------------------------------------------------------
# Shared Performance Clock, Dynamics, Voicing, & Continuous Pedal Primitives
# ---------------------------------------------------------------------------


class PerformanceClock:
    """Smooth monotone score-beat to wall-time map with rubato, swing, and correlated jitter."""

    def __init__(
        self,
        *,
        base_bpm: float,
        start_offset_sec: float,
        rubato_depth: float,
        swing_ratio: float,
        beat_jitter_std_sec: float,
        note_jitter_std_sec: float,
        hand_async_std_sec: float,
        timing_rng: np.random.Generator,
        max_beats: int = 240,
    ) -> None:
        self.base_bpm = float(base_bpm)
        self.start_offset_sec = float(start_offset_sec)
        self.swing_ratio = float(swing_ratio)  # 0.50 = straight, 0.56..0.66 = swung 8ths
        self.beat_jitter_std_sec = float(beat_jitter_std_sec)
        self.note_jitter_std_sec = float(note_jitter_std_sec)
        self.hand_async_std_sec = float(hand_async_std_sec)
        self.rng = timing_rng

        # Build smooth monotone beat->time lookup table at 1/16-beat resolution
        self._step = 0.0625
        n_steps = int(max_beats / self._step) + 1
        beats = np.arange(n_steps, dtype=np.float64) * self._step
        period1 = float(timing_rng.uniform(10.0, 22.0))
        period2 = float(timing_rng.uniform(24.0, 44.0))
        phase1 = float(timing_rng.uniform(0.0, 2.0 * math.pi))
        phase2 = float(timing_rng.uniform(0.0, 2.0 * math.pi))
        mod = (
            0.65 * np.sin(2.0 * math.pi * beats / period1 + phase1)
            + 0.35 * np.sin(2.0 * math.pi * beats / period2 + phase2)
        )
        # Instantaneous sec/beat modulation clamped smoothly so clock is strictly monotone
        tempo_mult = np.clip(1.0 + rubato_depth * mod, 0.90, 1.12)
        sec_per_beat = (60.0 / self.base_bpm) * tempo_mult
        dt = 0.5 * (sec_per_beat[:-1] + sec_per_beat[1:]) * self._step
        self._beats = beats
        self._times = np.empty(n_steps, dtype=np.float64)
        self._times[0] = self.start_offset_sec
        self._times[1:] = self.start_offset_sec + np.cumsum(dt)

        # Shared beat-slot displacements (gives positive within-beat correlation across hands/chords)
        self._beat_jitter_cache: Dict[int, float] = {}
        # Slowly varying RH-relative-to-LH asynchrony per bar
        self._hand_offset_cache: Dict[int, float] = {}
        self._hand_state = float(timing_rng.normal(0.0, hand_async_std_sec * 0.5))

    def _apply_swing(self, beat: float) -> float:
        if abs(self.swing_ratio - 0.5) < 1e-4:
            return beat
        whole = math.floor(beat)
        frac = beat - whole
        # Piece-wise linear swing mapping on [0, 0.5] -> [0, swing_ratio] and [0.5, 1] -> [swing_ratio, 1]
        if frac <= 0.5:
            return whole + (frac / 0.5) * self.swing_ratio
        return whole + self.swing_ratio + ((frac - 0.5) / 0.5) * (1.0 - self.swing_ratio)

    def nominal_sec(self, beat: float) -> float:
        """Return rubato + swing wall-clock time for score ``beat`` (before micro-timing jitter)."""
        swung = max(0.0, self._apply_swing(beat))
        idx_f = swung / self._step
        idx = int(idx_f)
        if idx >= len(self._times) - 1:
            extra_beats = swung - self._beats[-1]
            return float(self._times[-1] + extra_beats * (60.0 / self.base_bpm))
        alpha = idx_f - idx
        return float(self._times[idx] * (1.0 - alpha) + self._times[idx + 1] * alpha)

    def beat_slot_jitter(self, beat: float) -> float:
        """Shared micro-timing offset for notes attacking on the same rhythmic grid slot."""
        slot = int(round(beat * 4.0))  # 16th-note grid slot
        if slot not in self._beat_jitter_cache:
            j = float(self.rng.normal(0.0, self.beat_jitter_std_sec))
            self._beat_jitter_cache[slot] = float(np.clip(j, -0.018, 0.018))
        return self._beat_jitter_cache[slot]

    def hand_offset(self, beat: float, hand: str) -> float:
        """Slowly drifting hand asynchrony (RH vs LH offset)."""
        bar = int(math.floor(beat / 2.0))
        if bar not in self._hand_offset_cache:
            self._hand_state = 0.65 * self._hand_state + float(
                self.rng.normal(0.0, self.hand_async_std_sec * 0.75)
            )
            self._hand_offset_cache[bar] = float(np.clip(self._hand_state, -0.020, 0.020))
        offset = self._hand_offset_cache[bar]
        return 0.5 * offset if hand == "rh" else -0.5 * offset

    def attack_sec(self, beat: float, hand: str = "rh", extra_sec: float = 0.0) -> Tuple[float, float]:
        """Return ``(performed_sec, intended_nominal_sec)`` for a note attack."""
        nom = self.nominal_sec(beat)
        residual = float(np.clip(self.rng.normal(0.0, self.note_jitter_std_sec), -0.008, 0.008))
        perf = nom + self.beat_slot_jitter(beat) + self.hand_offset(beat, hand) + residual + extra_sec
        return max(0.0, perf), nom

    def local_beat_sec(self, beat: float) -> float:
        """Approximate duration of 1 beat in seconds around ``beat``."""
        return max(0.20, self.nominal_sec(beat + 1.0) - self.nominal_sec(beat))


class DynamicsCurve:
    """Phrase-arch and voice-role expressive velocity shaper."""

    def __init__(
        self,
        *,
        base_vel: float,
        phrase_amp: float,
        phrase_beats: float,
        dynamics_rng: np.random.Generator,
    ) -> None:
        self.base_vel = float(base_vel)
        self.phrase_amp = float(phrase_amp)
        self.phrase_beats = max(4.0, float(phrase_beats))
        self.rng = dynamics_rng
        self.phase = float(dynamics_rng.uniform(0.0, 2.0 * math.pi))
        self.drift_slope = float(dynamics_rng.uniform(-6.0, 8.0))

    def velocity(
        self,
        beat: float,
        *,
        role_bias: float = 0.0,
        metric_bias: float = 0.0,
        jitter_std: float = 4.0,
        min_vel: int = 14,
        max_vel: int = 124,
    ) -> int:
        arch = self.phrase_amp * math.sin(2.0 * math.pi * beat / self.phrase_beats + self.phase)
        long_arc = self.drift_slope * math.sin(2.0 * math.pi * beat / (self.phrase_beats * 3.0))
        noise = float(self.rng.normal(0.0, jitter_std))
        v = self.base_vel + arch + long_arc + role_bias + metric_bias + noise
        return int(np.clip(round(v), min_vel, max_vel))


class PedalCurveBuilder:
    """Generate realistic continuous CC64 ramps, half-pedal contours, and clean clears."""

    def __init__(self, pedal_rng: np.random.Generator, max_time_sec: float) -> None:
        self.rng = pedal_rng
        self.max_time_sec = float(max_time_sec)
        self.events: List[RawCC64] = []
        self.current_val: int = 0
        self.current_time: float = -1.0

    def _emit(self, t_sec: float, val: int) -> None:
        t = min(self.max_time_sec, max(0.0, float(t_sec)))
        if t < self.current_time:
            t = self.current_time
        v = int(np.clip(round(val), 0, 127))
        self.events.append(RawCC64(time_sec=t, value=v))
        self.current_val = v
        self.current_time = t

    def press(
        self,
        t_cross: float,
        *,
        target_val: int = 112,
        ramp_ms: float = 28.0,
        continuous: bool = True,
    ) -> None:
        """Press pedal so it crosses ``>= 64`` cleanly at ``t_cross``."""
        target = int(np.clip(target_val, 68, 127))
        if not continuous or ramp_ms <= 12.0:
            self._emit(t_cross, target)
            return
        pre_t = max(self.current_time + 0.004, t_cross - 0.012)
        if pre_t < t_cross - 0.002 and self.current_val < 36:
            self._emit(pre_t, int(self.rng.integers(24, 48)))
        # Exact crossing point >= 64
        open_val = int(np.clip(round(self.rng.uniform(66, min(92, target))), 64, target))
        self._emit(t_cross, open_val)
        n_steps = max(1, int(round(ramp_ms / 14.0)))
        for s in range(1, n_steps + 1):
            frac = s / float(n_steps)
            v = int(round(open_val + frac * (target - open_val)))
            self._emit(t_cross + (ramp_ms / 1000.0) * frac, v)

    def modulate_hold(
        self,
        t_start: float,
        t_end: float,
        *,
        low_val: int = 72,
        high_val: int = 122,
        step_ms: float = 110.0,
    ) -> None:
        """Add subtle continuous half-pedal foot motion strictly >= 64 inside a hold."""
        if t_end - t_start < 0.25:
            return
        lo = max(65, int(low_val))
        hi = max(lo + 4, min(127, int(high_val)))
        n = max(2, min(8, int((t_end - t_start) / (step_ms / 1000.0))))
        mid_t = np.linspace(t_start + 0.06, t_end - 0.06, n)
        for i, tm in enumerate(mid_t):
            # Gentle dip in the middle (half-pedal clearing without dropping below 64)
            u = math.sin(math.pi * (i + 1) / (n + 1))
            val = int(round(hi - u * (hi - lo) + float(self.rng.normal(0.0, 3.0))))
            self._emit(float(tm), int(np.clip(val, lo, hi)))

    def release(
        self,
        t_cross: float,
        *,
        floor_val: int = 0,
        ramp_ms: float = 24.0,
        continuous: bool = True,
    ) -> None:
        """Lift pedal so it drops ``< 64`` cleanly at ``t_cross``."""
        floor = int(np.clip(floor_val, 0, 52))
        if not continuous or ramp_ms <= 12.0:
            self._emit(t_cross, floor)
            return
        if self.current_val > 88 and t_cross - 0.014 > self.current_time + 0.002:
            self._emit(t_cross - 0.014, int(self.rng.integers(70, 88)))
        # Exact crossing point < 64
        drop_val = int(np.clip(self.rng.integers(max(floor, 24), 58), floor, 63))
        self._emit(t_cross, drop_val)
        if drop_val > floor:
            self._emit(t_cross + ramp_ms / 1000.0, floor)

    def repedal(
        self,
        t_lift_cross: float,
        *,
        lift_dwell_ms: float = 80.0,
        target_val: int = 114,
        floor_val: int = 0,
        continuous: bool = True,
    ) -> Tuple[float, float]:
        """Lift below 64 at ``t_lift_cross`` and re-press ``>= 64`` after ``lift_dwell_ms``."""
        t_down = t_lift_cross + lift_dwell_ms / 1000.0
        if t_down >= self.max_time_sec - 0.12:
            self.release(t_lift_cross, floor_val=0, continuous=continuous)
            return t_lift_cross, t_down
        self.release(
            t_lift_cross,
            floor_val=floor_val,
            ramp_ms=min(22.0, lift_dwell_ms * 0.35),
            continuous=continuous,
        )
        self.press(
            t_down,
            target_val=target_val,
            ramp_ms=min(30.0, 26.0),
            continuous=continuous,
        )
        return t_lift_cross, t_down


# ---------------------------------------------------------------------------
# Harmonic & Voice-Leading Utilities (Original Procedural Theory Rules)
# ---------------------------------------------------------------------------

CHORD_INTERVALS: Dict[str, Tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "dim": (0, 3, 6),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "add9": (0, 4, 7, 14),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "dom7": (0, 4, 7, 10),
    "m7b5": (0, 3, 6, 10),
    "maj9": (0, 4, 7, 11, 14),
    "min9": (0, 3, 7, 10, 14),
    "dom9": (0, 4, 7, 10, 14),
    "dom13": (0, 4, 7, 10, 14, 21),
    "min11": (0, 3, 7, 10, 14, 17),
    "dom7alt": (0, 4, 8, 10, 13),
    "quartal": (0, 5, 10, 14),
}

MAJOR_SCALE: Tuple[int, ...] = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE: Tuple[int, ...] = (0, 2, 3, 5, 7, 8, 10)
DORIAN_SCALE: Tuple[int, ...] = (0, 2, 3, 5, 7, 9, 10)
MIXOLYDIAN_SCALE: Tuple[int, ...] = (0, 2, 4, 5, 7, 9, 10)
BLUES_SCALE: Tuple[int, ...] = (0, 3, 5, 6, 7, 10)
PENT_MAJOR: Tuple[int, ...] = (0, 2, 4, 7, 9)
PENT_MINOR: Tuple[int, ...] = (0, 3, 5, 7, 10)


def _voice_chord_smooth(
    root_pc: int,
    quality: str,
    *,
    lo: int,
    hi: int,
    prev_voicing: Optional[Sequence[int]],
    max_voices: int = 4,
    rootless: bool = False,
    drop2: bool = False,
    max_span: int = 15,
) -> List[int]:
    """Construct a playable piano voicing within ``[lo, hi]`` with smooth voice leading."""
    intervals = CHORD_INTERVALS[quality]
    if rootless and len(intervals) >= 4:
        # Bill Evans style: omit root, keep 3-5-7-9 or 3-7-9-13 color tones
        pcs = [(root_pc + iv) % 12 for iv in intervals[1:]]
    else:
        pcs = [(root_pc + iv) % 12 for iv in intervals]

    # Deduplicate pitch classes while keeping priority order (3rd/7th/color tones)
    unique_pcs: List[int] = []
    for pc in pcs:
        if pc not in unique_pcs:
            unique_pcs.append(pc)
    chord_pc_set = set(unique_pcs)

    target_center = (
        float(np.mean(prev_voicing)) if prev_voicing else 0.5 * (lo + hi)
    )

    def _search_inversions(target_pcs: Sequence[int], use_drop2: bool) -> Optional[List[int]]:
        best_v: Optional[List[int]] = None
        best_c = float("inf")
        for inv in range(len(target_pcs)):
            ordered = list(target_pcs[inv:]) + list(target_pcs[:inv])
            for base_oct in range(1, 8):
                base_pitch = 12 * base_oct + ordered[0]
                if base_pitch < lo - 4 or base_pitch > hi:
                    continue
                notes = [base_pitch]
                for pc in ordered[1:]:
                    p = notes[-1] + ((pc - notes[-1]) % 12)
                    if p == notes[-1]:
                        p += 12
                    notes.append(p)
                if use_drop2 and len(notes) >= 4:
                    dropped = notes[-2] - 12
                    notes = sorted([dropped] + notes[:-2] + [notes[-1]])
                if notes[0] < lo or notes[-1] > hi:
                    continue
                if notes[-1] - notes[0] > max_span:
                    continue
                center = float(np.mean(notes))
                cost = abs(center - target_center)
                if prev_voicing:
                    cost += 0.6 * abs(notes[-1] - prev_voicing[-1])
                    cost += 0.4 * abs(notes[0] - prev_voicing[0])
                if cost < best_c:
                    best_c = cost
                    best_v = notes
        return best_v

    # Try full requested voice count first; gracefully omit extensions before ever violating
    # register bounds, hand span, or chord pitch-class membership.
    for n_voices in range(min(max_voices, len(unique_pcs)), 0, -1):
        cand_pcs = unique_pcs[:n_voices]
        voicing = _search_inversions(cand_pcs, use_drop2=drop2)
        if voicing is None and drop2:
            voicing = _search_inversions(cand_pcs, use_drop2=False)
        if voicing is not None:
            return voicing

    # Last-resort in-range chord tones strictly belonging to chord_pc_set (never clamp out-of-chord)
    in_range = [p for p in range(max(MIN_KEY, lo), min(MAX_KEY, hi) + 1) if p % 12 in chord_pc_set]
    if in_range:
        in_range.sort(key=lambda p: abs(p - target_center))
        chosen = sorted(in_range[: max(1, min(max_voices, len(in_range)))])
        return chosen
    # Only reachable if [lo, hi] is narrower than one chord interval (e.g., < 3 semitones)
    nearest = min(
        (p for p in range(MIN_KEY, MAX_KEY + 1) if p % 12 in chord_pc_set),
        key=lambda p: abs(p - target_center),
    )
    return [nearest]


def _choose_bass_note(root_pc: int, lo: int, hi: int, prev_bass: Optional[int]) -> int:
    """Choose a bass pitch in ``[lo, hi]`` with smooth voice leading from ``prev_bass``."""
    cands = [p for p in range(lo, hi + 1) if p % 12 == root_pc]
    if not cands:
        return int(np.clip(lo + ((root_pc - lo) % 12), MIN_KEY, MAX_KEY))
    if prev_bass is None:
        return cands[len(cands) // 2]
    return min(cands, key=lambda p: abs(p - prev_bass))


def _scale_pitches(tonic_pc: int, scale: Sequence[int], lo: int, hi: int) -> List[int]:
    pcs = {(tonic_pc + iv) % 12 for iv in scale}
    return [p for p in range(max(MIN_KEY, lo), min(MAX_KEY, hi) + 1) if p % 12 in pcs]


def _emit_rolled_chord(
    notes_out: List[RawNote],
    pitches: Sequence[int],
    *,
    beat: float,
    dur_sec: float,
    clock: PerformanceClock,
    dynamics: DynamicsCurve,
    hand: str,
    voice: str,
    role_bias: float,
    metric_bias: float,
    roll_prob: float,
    roll_range_ms: Tuple[float, float],
    top_boost: float,
    timing_rng: np.random.Generator,
    active_end_sec: float,
    max_note_end_sec: Optional[float] = None,
) -> float:
    """Emit a chord with optional natural roll/arpeggiation and melody-top voicing boost."""
    ordered = sorted(set(int(p) for p in pitches if MIN_KEY <= p <= MAX_KEY))
    if not ordered:
        return clock.nominal_sec(beat)
    do_roll = len(ordered) >= 2 and float(timing_rng.random()) < roll_prob
    roll_span = (
        float(timing_rng.uniform(roll_range_ms[0], roll_range_ms[1])) / 1000.0
        if do_roll
        else 0.0
    )
    reverse = do_roll and float(timing_rng.random()) < 0.12
    seq = list(reversed(ordered)) if reverse else ordered
    end_cap = active_end_sec - 0.06 if max_note_end_sec is None else min(active_end_sec - 0.06, max_note_end_sec)

    earliest = float("inf")
    for idx, pitch in enumerate(seq):
        extra = (roll_span * idx / max(1, len(seq) - 1)) if do_roll else 0.0
        t_on, t_nom = clock.attack_sec(beat, hand=hand, extra_sec=extra)
        if t_on >= end_cap - 0.04:
            continue
        is_top = pitch == ordered[-1]
        is_inner = len(ordered) >= 3 and ordered[0] < pitch < ordered[-1]
        v_bias = role_bias + (top_boost if is_top else (-6.0 if is_inner else 0.0))
        vel = dynamics.velocity(beat, role_bias=v_bias, metric_bias=metric_bias, jitter_std=3.5)
        dur_jitter = dur_sec * float(timing_rng.uniform(0.92, 1.06))
        t_off = min(end_cap, t_on + max(0.035, dur_jitter))
        if t_off <= t_on + 0.015:
            continue
        notes_out.append(
            RawNote(
                onset_sec=t_on,
                offset_sec=t_off,
                midi_key=pitch,
                velocity=vel,
                hand=hand,
                voice=voice,
                intended_sec=t_nom,
            )
        )
        earliest = min(earliest, t_on)
    return earliest if math.isfinite(earliest) else clock.nominal_sec(beat)


# ---------------------------------------------------------------------------
# Style 1: Pop / Singer-Songwriter Chords & Hooks
# ---------------------------------------------------------------------------

POP_PROGRESSIONS_MAJOR: Tuple[Tuple[Tuple[int, str], ...], ...] = (
    ((0, "maj"), (7, "maj"), (9, "min"), (5, "maj")),  # I-V-vi-IV
    ((9, "min"), (5, "maj"), (0, "maj"), (7, "maj")),  # vi-IV-I-V
    ((0, "add9"), (9, "min7"), (5, "maj7"), (7, "sus4")),  # Iadd9-vi7-IVmaj7-Vsus4
    ((0, "maj"), (4, "min"), (5, "maj"), (7, "maj")),  # I-iii-IV-V
    ((5, "maj"), (7, "maj"), (9, "min"), (0, "maj")),  # IV-V-vi-I
    ((0, "maj"), (5, "maj"), (9, "min"), (7, "maj")),  # I-IV-vi-V
    ((2, "min7"), (7, "dom7"), (0, "maj"), (9, "min7")),  # ii7-V7-I-vi7
    ((0, "sus2"), (7, "maj"), (2, "min7"), (5, "add9")),  # Isus2-V-ii7-IVadd9
)

POP_PROGRESSIONS_MINOR: Tuple[Tuple[Tuple[int, str], ...], ...] = (
    ((0, "min"), (8, "maj"), (3, "maj"), (10, "maj")),  # i-VI-III-VII
    ((0, "min7"), (10, "maj"), (8, "maj7"), (7, "sus4")),  # i7-VII-VI-Vsus4
    ((0, "min"), (5, "min"), (8, "maj"), (7, "maj")),  # i-iv-VI-V
    ((8, "maj"), (10, "maj"), (0, "min"), (0, "min7")),  # VI-VII-i-i7
    ((0, "min"), (3, "maj"), (10, "maj"), (5, "min")),  # i-III-VII-iv
)


def _plan_pop_chords(
    *,
    seed: int,
    clip_index: int,
    config: ClipConfig,
    plan_rng: np.random.Generator,
    timing_rng: np.random.Generator,
    dynamics_rng: np.random.Generator,
    pedal_rng: np.random.Generator,
) -> Tuple[List[RawNote], List[RawCC64], Dict[str, Any]]:
    tonic = _sample_stratified_tonic(seed, clip_index, "pop_chords")
    is_minor = bool(plan_rng.random() < 0.35)
    progs = POP_PROGRESSIONS_MINOR if is_minor else POP_PROGRESSIONS_MAJOR
    prog_a = progs[int(plan_rng.integers(0, len(progs)))]
    prog_b = progs[int(plan_rng.integers(0, len(progs)))]
    scale = MINOR_SCALE if is_minor else MAJOR_SCALE
    hook_scale = PENT_MINOR if is_minor else PENT_MAJOR

    bpm = float(plan_rng.uniform(78.0, 130.0))
    clock = PerformanceClock(
        base_bpm=bpm,
        start_offset_sec=min(float(timing_rng.uniform(0.08, 0.35)), config.active_end_sec * 0.08),
        rubato_depth=float(timing_rng.uniform(0.015, 0.035)),
        swing_ratio=0.5,
        beat_jitter_std_sec=float(timing_rng.uniform(0.005, 0.011)),
        note_jitter_std_sec=float(timing_rng.uniform(0.002, 0.004)),
        hand_async_std_sec=float(timing_rng.uniform(0.005, 0.012)),
        timing_rng=timing_rng,
    )
    base_vel = float(dynamics_rng.uniform(44.0, 92.0))
    dynamics = DynamicsCurve(
        base_vel=base_vel,
        phrase_amp=float(dynamics_rng.uniform(8.0, 16.0)),
        phrase_beats=16.0,
        dynamics_rng=dynamics_rng,
    )

    # Pedal policy: mix of dry, half-pedaled, and chord-change repedaled sections
    pedal_mode = str(plan_rng.choice(["chord_repedal", "verse_dry_chorus_ped", "mostly_dry", "half_pedal"]))
    pedal = PedalCurveBuilder(pedal_rng, max_time_sec=config.pedal_close_sec - 0.05)

    # Rhythmic pattern family for RH repeated/syncopated chords
    rhythm_families = (
        # (beat_offset, gate_beats, metric_bias)
        ((0.0, 0.42, 6.0), (0.5, 0.38, -2.0), (1.0, 0.42, 4.0), (1.5, 0.45, 5.0),
         (2.5, 0.42, 6.0), (3.0, 0.42, 3.0), (3.5, 0.40, 4.0)),  # Classic pop 8th-pulse + syncopation
        ((0.0, 0.75, 7.0), (1.0, 0.65, 3.0), (1.5, 0.45, 5.0),
         (2.5, 0.70, 6.0), (3.5, 0.42, 5.0)),  # Syncopated pop anticipation
        ((0.0, 0.46, 6.0), (0.5, 0.42, 0.0), (1.0, 0.46, 4.0), (1.5, 0.42, 2.0),
         (2.0, 0.46, 5.0), (2.5, 0.42, 0.0), (3.0, 0.46, 4.0), (3.5, 0.40, 3.0)),  # Driving repeated 8ths
        ((0.0, 0.85, 8.0), (1.0, 0.75, 4.0), (2.0, 0.85, 6.0), (3.0, 0.65, 3.0),
         (3.5, 0.40, 5.0)),  # Quarter-note piano rock chords + push
    )
    rhythm_a = rhythm_families[int(plan_rng.integers(0, len(rhythm_families)))]
    rhythm_b = rhythm_families[int(plan_rng.integers(0, len(rhythm_families)))]
    use_hook = bool(plan_rng.random() < 0.78)
    use_bass_octaves = bool(plan_rng.random() < 0.75)

    notes: List[RawNote] = []
    rh_lo = int(plan_rng.integers(54, 62))
    rh_hi = rh_lo + int(plan_rng.integers(14, 19))
    hook_pitches = _scale_pitches(tonic, hook_scale, 72, 92)
    hook_motif = [int(plan_rng.integers(0, max(1, len(hook_pitches) - 4))) for _ in range(4)]

    prev_voicing: Optional[List[int]] = None
    prev_bass: Optional[int] = None
    bar_idx = 0
    safe_stop = max(config.active_end_sec * 0.72, config.active_end_sec - 0.75)
    pedal_active = False

    while True:
        bar_beat = bar_idx * 4.0
        bar_start_sec = clock.nominal_sec(bar_beat)
        bar_end_sec = clock.nominal_sec(bar_beat + 4.0)
        if bar_start_sec >= safe_stop:
            break
        is_last_bar = bar_end_sec >= safe_stop

        # Section contrast (verse bars 0-3, chorus bars 4-7, etc.)
        in_chorus = (bar_idx % 8) >= 4
        prog = prog_b if in_chorus else prog_a
        rhythm = rhythm_b if in_chorus else rhythm_a
        deg, qual = prog[bar_idx % len(prog)]
        root_pc = (tonic + deg) % 12

        # Occasionally split bar into 2 chords on turnaround bar
        bar_chords: List[Tuple[float, float, int, str]] = [(0.0, 4.0, root_pc, qual)]
        if not is_last_bar and (bar_idx % 4 == 3) and float(plan_rng.random()) < 0.45:
            next_deg, next_qual = prog[(bar_idx + 1) % len(prog)]
            bar_chords = [
                (0.0, 2.0, root_pc, qual),
                (2.0, 2.0, (tonic + next_deg) % 12, next_qual),
            ]

        for ch_off, ch_len, ch_root, ch_qual in bar_chords:
            ch_beat = bar_beat + ch_off
            ch_sec = clock.nominal_sec(ch_beat)
            if ch_sec >= safe_stop:
                break

            voicing = _voice_chord_smooth(
                ch_root,
                ch_qual,
                lo=rh_lo,
                hi=rh_hi,
                prev_voicing=prev_voicing,
                max_voices=int(plan_rng.choice([3, 4], p=[0.65, 0.35])),
                max_span=12,
            )
            prev_voicing = voicing
            bass_root = _choose_bass_note(ch_root, 31, 47, prev_bass)
            prev_bass = bass_root

            # Determine pedal state for this chord
            want_pedal = (
                pedal_mode == "chord_repedal"
                or pedal_mode == "half_pedal"
                or (pedal_mode == "verse_dry_chorus_ped" and in_chorus)
                or (pedal_mode == "mostly_dry" and in_chorus and (bar_idx % 2 == 0))
            )
            if want_pedal and not is_last_bar:
                target_cc = int(pedal_rng.integers(72, 92)) if pedal_mode == "half_pedal" else int(pedal_rng.integers(98, 125))
                if pedal_active:
                    pedal.repedal(
                        max(0.02, ch_sec - float(pedal_rng.uniform(0.015, 0.035))),
                        lift_dwell_ms=float(pedal_rng.uniform(62.0, 95.0)),
                        target_val=target_cc,
                        continuous=True,
                    )
                else:
                    pedal.press(
                        ch_sec + float(pedal_rng.uniform(0.025, 0.055)),
                        target_val=target_cc,
                        continuous=True,
                    )
                    pedal_active = True
            elif pedal_active:
                pedal.release(max(0.02, ch_sec - 0.02), floor_val=0, continuous=True)
                pedal_active = False

            beat_sec = clock.local_beat_sec(ch_beat)
            section_boost = 9.0 if in_chorus else -3.0

            # LH bass octaves / fifths
            bass_pitches = [bass_root]
            if use_bass_octaves and bass_root - 12 >= MIN_KEY:
                bass_pitches.append(bass_root - 12)
            elif bass_root + 7 <= 54 and float(plan_rng.random()) < 0.55:
                bass_pitches.append(bass_root + 7)

            bass_hits = [0.0] if ch_len <= 2.0 else ([0.0, 2.0] if float(plan_rng.random()) < 0.65 else [0.0, 1.5, 2.5])
            if is_last_bar:
                bass_hits = [0.0]
            for bh_idx, bh in enumerate(bass_hits):
                if bh >= ch_len:
                    continue
                next_bh = bass_hits[bh_idx + 1] if bh_idx + 1 < len(bass_hits) else ch_len
                b_dur = max(0.14, (next_bh - bh) * beat_sec * float(timing_rng.uniform(0.65, 0.88)))
                if is_last_bar:
                    b_dur = min(b_dur, max(0.35, config.active_end_sec - 0.15 - clock.nominal_sec(ch_beat + bh)))
                _emit_rolled_chord(
                    notes,
                    bass_pitches,
                    beat=ch_beat + bh,
                    dur_sec=b_dur,
                    clock=clock,
                    dynamics=dynamics,
                    hand="lh",
                    voice="bass",
                    role_bias=section_boost + 2.0,
                    metric_bias=5.0 if bh == 0.0 else 0.0,
                    roll_prob=0.10,
                    roll_range_ms=(6.0, 14.0),
                    top_boost=2.0,
                    timing_rng=timing_rng,
                    active_end_sec=config.active_end_sec,
                )

            # RH repeated / syncopated block chords
            if is_last_bar:
                # Resolve final cadence cleanly with a held chord
                rem = max(0.30, config.active_end_sec - 0.18 - ch_sec)
                _emit_rolled_chord(
                    notes,
                    voicing,
                    beat=ch_beat,
                    dur_sec=min(rem, beat_sec * 2.5),
                    clock=clock,
                    dynamics=dynamics,
                    hand="rh",
                    voice="chords",
                    role_bias=section_boost - 2.0,
                    metric_bias=4.0,
                    roll_prob=0.55,
                    roll_range_ms=(14.0, 32.0),
                    top_boost=8.0,
                    timing_rng=timing_rng,
                    active_end_sec=config.active_end_sec,
                )
            else:
                for r_off, r_gate, r_metric in rhythm:
                    if r_off < ch_off or r_off >= ch_off + ch_len:
                        continue
                    strike_beat = bar_beat + r_off
                    if clock.nominal_sec(strike_beat) >= safe_stop:
                        break
                    # When dry, slightly crisp; when pedaled, shorter finger-lifts too
                    gate_scale = float(timing_rng.uniform(0.55, 0.88)) if not want_pedal else float(timing_rng.uniform(0.45, 0.78))
                    c_dur = max(0.075, r_gate * beat_sec * gate_scale)
                    _emit_rolled_chord(
                        notes,
                        voicing,
                        beat=strike_beat,
                        dur_sec=c_dur,
                        clock=clock,
                        dynamics=dynamics,
                        hand="rh",
                        voice="chords",
                        role_bias=section_boost - 2.0,
                        metric_bias=r_metric,
                        roll_prob=0.14,
                        roll_range_ms=(6.0, 18.0),
                        top_boost=7.0,
                        timing_rng=timing_rng,
                        active_end_sec=config.active_end_sec,
                    )

            # Upper-register RH melodic hook on alternating bars / chorus
            if use_hook and hook_pitches and not is_last_bar and (in_chorus or bar_idx % 2 == 1):
                hook_beats = (0.5, 1.5, 2.0, 3.0) if ch_len >= 4.0 else (0.5, 1.5)
                for h_i, hb in enumerate(hook_beats):
                    if hb >= ch_len:
                        continue
                    if float(plan_rng.random()) < 0.22:
                        continue
                    m_idx = (hook_motif[(bar_idx + h_i) % len(hook_motif)] + (bar_idx % 3)) % len(hook_pitches)
                    hp = hook_pitches[m_idx]
                    t_on, t_nom = clock.attack_sec(ch_beat + hb, hand="rh")
                    if t_on >= safe_stop:
                        break
                    h_dur = beat_sec * float(timing_rng.uniform(0.35, 0.85))
                    h_vel = dynamics.velocity(
                        ch_beat + hb,
                        role_bias=section_boost + 11.0,
                        metric_bias=4.0 if hb in (0.5, 2.0) else 0.0,
                    )
                    notes.append(
                        RawNote(
                            onset_sec=t_on,
                            offset_sec=min(config.active_end_sec - 0.08, t_on + h_dur),
                            midi_key=hp,
                            velocity=h_vel,
                            hand="rh",
                            voice="hook",
                            intended_sec=t_nom,
                        )
                    )

        bar_idx += 1

    if pedal_active:
        pedal.release(min(config.pedal_close_sec - 0.05, config.active_end_sec + 0.05), floor_val=0, continuous=True)

    meta = {
        "tonic": TONIC_NAMES[tonic],
        "tonic_pc": tonic,
        "mode": "minor" if is_minor else "major",
        "bpm": round(bpm, 2),
        "pedal_mode": pedal_mode,
        "use_hook": use_hook,
        "use_bass_octaves": use_bass_octaves,
    }
    return notes, pedal.events, meta


# ---------------------------------------------------------------------------
# Style 2: Jazz / Neo-Soul Voicings, Walking & Stride Bass, Ghost Notes
# ---------------------------------------------------------------------------

JAZZ_PROGRESSIONS: Tuple[Tuple[Tuple[int, str], ...], ...] = (
    ((2, "min9"), (7, "dom13"), (0, "maj9"), (9, "dom7alt")),  # ii9-V13-Imaj9-VI7alt
    ((2, "min11"), (7, "dom9"), (4, "min9"), (9, "dom7alt")),  # ii11-V9-iii9-VI7alt
    ((0, "maj9"), (9, "min9"), (2, "min9"), (7, "dom13")),  # I-vi-ii-V
    ((2, "m7b5"), (7, "dom7alt"), (0, "min9"), (5, "min11")),  # minor ii-V-i-iv
    ((2, "min9"), (1, "dom9"), (0, "maj9"), (6, "m7b5")),  # tritone sub ii-bII7-I-#iv
    ((0, "min11"), (5, "dom13"), (0, "min9"), (10, "maj9")),  # Dorian vamp + bVII
    ((5, "maj9"), (4, "min9"), (2, "min9"), (0, "maj9")),  # Neo-soul IV-iii-ii-I
    ((0, "quartal"), (2, "quartal"), (5, "maj9"), (7, "dom13")),  # Modal quartal
)


def _plan_jazz_voicings(
    *,
    seed: int,
    clip_index: int,
    config: ClipConfig,
    plan_rng: np.random.Generator,
    timing_rng: np.random.Generator,
    dynamics_rng: np.random.Generator,
    pedal_rng: np.random.Generator,
) -> Tuple[List[RawNote], List[RawCC64], Dict[str, Any]]:
    tonic = _sample_stratified_tonic(seed, clip_index, "jazz_voicings")
    prog_a = JAZZ_PROGRESSIONS[int(plan_rng.integers(0, len(JAZZ_PROGRESSIONS)))]
    prog_b = JAZZ_PROGRESSIONS[int(plan_rng.integers(0, len(JAZZ_PROGRESSIONS)))]

    # Deterministic alternation across clips ensures walking, stride, and neo-soul appear evenly
    bass_styles = ("walking", "stride", "neosoul_groove")
    bass_style = bass_styles[int(clip_index) % len(bass_styles)]
    if bass_style == "neosoul_groove":
        bpm = float(plan_rng.uniform(76.0, 108.0))
        swing_ratio = float(plan_rng.choice([0.50, 0.56, 0.60], p=[0.45, 0.30, 0.25]))
    elif bass_style == "stride":
        bpm = float(plan_rng.uniform(104.0, 158.0))
        swing_ratio = float(plan_rng.uniform(0.58, 0.65))
    else:
        bpm = float(plan_rng.uniform(96.0, 166.0))
        swing_ratio = float(plan_rng.uniform(0.57, 0.65))

    clock = PerformanceClock(
        base_bpm=bpm,
        start_offset_sec=min(float(timing_rng.uniform(0.08, 0.32)), config.active_end_sec * 0.08),
        rubato_depth=float(timing_rng.uniform(0.015, 0.040)),
        swing_ratio=swing_ratio,
        beat_jitter_std_sec=float(timing_rng.uniform(0.005, 0.012)),
        note_jitter_std_sec=float(timing_rng.uniform(0.002, 0.005)),
        hand_async_std_sec=float(timing_rng.uniform(0.006, 0.014)),
        timing_rng=timing_rng,
    )
    base_vel = float(dynamics_rng.uniform(52.0, 84.0))
    dynamics = DynamicsCurve(
        base_vel=base_vel,
        phrase_amp=float(dynamics_rng.uniform(10.0, 18.0)),
        phrase_beats=16.0,
        dynamics_rng=dynamics_rng,
    )
    pedal = PedalCurveBuilder(pedal_rng, max_time_sec=config.pedal_close_sec - 0.05)

    use_rootless = bool(plan_rng.random() < 0.65)
    use_drop2 = bool(plan_rng.random() < 0.50)
    use_light_pedal = bool(plan_rng.random() < 0.45)

    notes: List[RawNote] = []
    solo_scale = _scale_pitches(tonic, DORIAN_SCALE if bass_style == "neosoul_groove" else MAJOR_SCALE, 64, 91)
    blues_pitches = _scale_pitches(tonic, BLUES_SCALE, 64, 88)

    prev_voicing: Optional[List[int]] = None
    prev_bass: Optional[int] = None
    bar_idx = 0
    safe_stop = max(config.active_end_sec * 0.72, config.active_end_sec - 0.75)
    grace_count = 0
    comp_offbeat_count = 0
    comp_total_count = 0
    pedal_active = False

    while True:
        bar_beat = bar_idx * 4.0
        bar_start = clock.nominal_sec(bar_beat)
        bar_end = clock.nominal_sec(bar_beat + 4.0)
        if bar_start >= safe_stop:
            break
        is_last_bar = bar_end >= safe_stop

        prog = prog_b if (bar_idx % 8) >= 4 else prog_a
        deg, qual = prog[bar_idx % len(prog)]
        next_deg, _ = prog[(bar_idx + 1) % len(prog)]
        root_pc = (tonic + deg) % 12
        next_root_pc = (tonic + next_deg) % 12

        voicing = _voice_chord_smooth(
            root_pc,
            qual,
            lo=50,
            hi=74,
            prev_voicing=prev_voicing,
            max_voices=4,
            rootless=use_rootless,
            drop2=use_drop2,
            max_span=15,
        )
        prev_voicing = voicing
        bass_root = _choose_bass_note(root_pc, 29, 46, prev_bass)
        next_bass = _choose_bass_note(next_root_pc, 29, 46, bass_root)
        beat_sec = clock.local_beat_sec(bar_beat)

        # Occasional light color-chord pedal touch
        if use_light_pedal and not is_last_bar and float(pedal_rng.random()) < 0.35:
            p_on = bar_start + float(pedal_rng.uniform(0.04, 0.25))
            p_dur = beat_sec * float(pedal_rng.uniform(1.2, 2.4))
            if p_on + p_dur < config.pedal_close_sec - 0.15:
                pedal.press(p_on, target_val=int(pedal_rng.integers(72, 108)), continuous=True)
                pedal.release(p_on + p_dur, floor_val=0, continuous=True)
                pedal_active = False

        # LH Bass: Walking / Stride / Neo-soul
        if bass_style == "walking":
            # 4 quarter-note walking line with chromatic approach on beat 4
            iv = CHORD_INTERVALS[qual]
            third = bass_root + iv[1]
            fifth = bass_root + iv[2]
            if fifth > 50:
                fifth -= 12
            approach = next_bass - 1 if next_bass > bass_root else next_bass + 1
            approach = int(np.clip(approach, 28, 49))
            walk_pitches = [bass_root, third, fifth, approach]
            if is_last_bar:
                walk_pitches = [bass_root]
            for wb_i, wp in enumerate(walk_pitches):
                t_on, t_nom = clock.attack_sec(bar_beat + wb_i, hand="lh")
                if t_on >= safe_stop:
                    break
                w_dur = beat_sec * (float(timing_rng.uniform(0.75, 0.94)) if not is_last_bar else 1.8)
                vel = dynamics.velocity(bar_beat + wb_i, role_bias=3.0, metric_bias=4.0 if wb_i in (0, 2) else 0.0)
                notes.append(
                    RawNote(
                        onset_sec=t_on,
                        offset_sec=min(config.active_end_sec - 0.08, t_on + w_dur),
                        midi_key=int(np.clip(wp, MIN_KEY, MAX_KEY)),
                        velocity=vel,
                        hand="lh",
                        voice="walking_bass",
                        intended_sec=t_nom,
                    )
                )
            prev_bass = walk_pitches[-1]

        elif bass_style == "stride":
            # Beat 1 & 3 low root/5th (or tenth), Beat 2 & 4 crisp mid-register shell chord
            shell = _voice_chord_smooth(root_pc, qual, lo=48, hi=62, prev_voicing=None, max_voices=3, rootless=True, max_span=10)
            fifth_bass = _choose_bass_note((root_pc + 7) % 12, 28, 44, bass_root)
            steps = [(0.0, [bass_root], 0.45), (1.0, shell, 0.30), (2.0, [fifth_bass], 0.45), (3.0, shell, 0.28)]
            if is_last_bar:
                steps = [(0.0, [bass_root], 1.6)]
            for s_off, s_pitches, s_gate in steps:
                if clock.nominal_sec(bar_beat + s_off) >= safe_stop:
                    break
                _emit_rolled_chord(
                    notes,
                    s_pitches,
                    beat=bar_beat + s_off,
                    dur_sec=beat_sec * s_gate,
                    clock=clock,
                    dynamics=dynamics,
                    hand="lh",
                    voice="stride_lh",
                    role_bias=4.0 if s_off in (0.0, 2.0) else -4.0,
                    metric_bias=6.0 if s_off in (0.0, 2.0) else 2.0,
                    roll_prob=0.12,
                    roll_range_ms=(6.0, 15.0),
                    top_boost=2.0,
                    timing_rng=timing_rng,
                    active_end_sec=config.active_end_sec,
                )
            prev_bass = bass_root

        else:  # neosoul_groove
            groove_hits = [(0.0, bass_root, 1.3), (1.5, bass_root + 12, 0.4), (2.5, bass_root + 7, 1.0)]
            if is_last_bar:
                groove_hits = [(0.0, bass_root, 2.0)]
            for g_off, g_key, g_gate in groove_hits:
                t_on, t_nom = clock.attack_sec(bar_beat + g_off, hand="lh")
                if t_on >= safe_stop:
                    break
                vel = dynamics.velocity(bar_beat + g_off, role_bias=5.0, metric_bias=5.0 if g_off == 0.0 else 1.0)
                notes.append(
                    RawNote(
                        onset_sec=t_on,
                        offset_sec=min(config.active_end_sec - 0.08, t_on + beat_sec * g_gate),
                        midi_key=int(np.clip(g_key, MIN_KEY, MAX_KEY)),
                        velocity=vel,
                        hand="lh",
                        voice="neosoul_bass",
                        intended_sec=t_nom,
                    )
                )
            prev_bass = bass_root

        # RH Syncopated Comping Voicings (heavily offbeat: 0.5, 1.5, 2.5, 3.5)
        comp_patterns = (
            ((0.5, 0.42), (2.0, 0.95), (3.5, 0.45)),
            ((0.0, 0.55), (1.5, 0.85), (3.5, 0.42)),
            ((0.5, 0.90), (2.5, 0.42), (3.0, 0.70)),
            ((1.5, 0.45), (2.5, 1.05)),
        )
        comp = ((0.0, 2.0),) if is_last_bar else comp_patterns[int(plan_rng.integers(0, len(comp_patterns)))]
        for c_off, c_gate in comp:
            if clock.nominal_sec(bar_beat + c_off) >= safe_stop:
                break
            comp_total_count += 1
            if abs(c_off - round(c_off)) > 0.1:
                comp_offbeat_count += 1

            # Ghost grace note crushing into top or inner chord tone (~42% of comp attacks)
            if not is_last_bar and float(plan_rng.random()) < 0.45:
                anchor = voicing[-1]
                grace_key = int(np.clip(anchor - int(plan_rng.choice([1, 2])), MIN_KEY, MAX_KEY))
                anchor_t, _ = clock.attack_sec(bar_beat + c_off, hand="rh")
                g_lead = float(timing_rng.uniform(0.022, 0.048))
                g_on = max(0.01, anchor_t - g_lead)
                g_off = max(g_on + 0.018, anchor_t - 0.006)
                g_vel = dynamics.velocity(
                    bar_beat + c_off,
                    role_bias=-24.0,
                    metric_bias=-4.0,
                    min_vel=14,
                    max_vel=50,
                )
                if g_off < config.active_end_sec - 0.10:
                    notes.append(
                        RawNote(
                            onset_sec=g_on,
                            offset_sec=g_off,
                            midi_key=grace_key,
                            velocity=g_vel,
                            hand="rh",
                            voice="grace",
                        )
                    )
                    grace_count += 1

            _emit_rolled_chord(
                notes,
                voicing,
                beat=bar_beat + c_off,
                dur_sec=beat_sec * c_gate * float(timing_rng.uniform(0.70, 1.05)),
                clock=clock,
                dynamics=dynamics,
                hand="rh",
                voice="comp",
                role_bias=-1.0,
                metric_bias=6.0 if abs(c_off - round(c_off)) > 0.1 else 2.0,
                roll_prob=0.38 if bass_style == "neosoul_groove" else 0.22,
                roll_range_ms=(10.0, 32.0),
                top_boost=8.0,
                timing_rng=timing_rng,
                active_end_sec=config.active_end_sec,
            )

        # Occasional swung 8th melodic lick in upper register
        if not is_last_bar and solo_scale and float(plan_rng.random()) < 0.55:
            lick_pool = blues_pitches if (blues_pitches and float(plan_rng.random()) < 0.4) else solo_scale
            idx_cur = int(plan_rng.integers(0, len(lick_pool)))
            lick_start = float(plan_rng.choice([0.5, 1.0, 2.0]))
            lick_len = int(plan_rng.integers(3, 6))
            for k_i in range(lick_len):
                lb = bar_beat + lick_start + 0.5 * k_i
                if lb >= bar_beat + 3.9:
                    break
                t_on, t_nom = clock.attack_sec(lb, hand="rh")
                if t_on >= safe_stop:
                    break
                pitch = lick_pool[idx_cur]
                idx_cur = int(np.clip(idx_cur + int(plan_rng.choice([-2, -1, 1, 2])), 0, len(lick_pool) - 1))
                l_dur = beat_sec * float(timing_rng.uniform(0.28, 0.48))
                is_ghost = k_i % 2 == 1 and float(dynamics_rng.random()) < 0.30
                l_vel = dynamics.velocity(
                    lb,
                    role_bias=-14.0 if is_ghost else 10.0,
                    metric_bias=3.0 if k_i == 0 else 0.0,
                )
                notes.append(
                    RawNote(
                        onset_sec=t_on,
                        offset_sec=min(config.active_end_sec - 0.08, t_on + l_dur),
                        midi_key=pitch,
                        velocity=l_vel,
                        hand="rh",
                        voice="jazz_melody",
                        intended_sec=t_nom,
                    )
                )

        bar_idx += 1

    if pedal_active:
        pedal.release(min(config.pedal_close_sec - 0.05, config.active_end_sec), floor_val=0, continuous=True)

    meta = {
        "tonic": TONIC_NAMES[tonic],
        "tonic_pc": tonic,
        "bpm": round(bpm, 2),
        "swing_ratio": round(swing_ratio, 3),
        "bass_style": bass_style,
        "use_rootless": use_rootless,
        "use_drop2": use_drop2,
        "grace_notes_planned": grace_count,
        "comp_offbeat_rate": round(comp_offbeat_count / max(1, comp_total_count), 3),
    }
    return notes, pedal.events, meta


# ---------------------------------------------------------------------------
# Style 3: Ballad / Cinematic Arpeggios + Singing Melody + Legato Half-Pedal
# ---------------------------------------------------------------------------

BALLAD_PROGRESSIONS: Tuple[Tuple[Tuple[int, str], ...], ...] = (
    ((0, "add9"), (7, "maj"), (9, "min7"), (5, "maj7"), (0, "maj"), (4, "min7"), (2, "min7"), (7, "sus4")),
    ((9, "min7"), (5, "maj7"), (0, "add9"), (7, "maj"), (9, "min9"), (5, "maj7"), (2, "min7"), (4, "maj")),
    ((0, "maj7"), (5, "maj7"), (0, "add9"), (5, "min"), (0, "maj"), (9, "min7"), (2, "min9"), (7, "sus4")),
    ((0, "min9"), (8, "maj7"), (3, "maj7"), (10, "sus2"), (5, "min7"), (0, "min"), (8, "add9"), (7, "maj")),
    ((5, "maj7"), (7, "sus2"), (4, "min7"), (9, "min7"), (2, "min9"), (7, "dom9"), (0, "maj9"), (0, "add9")),
)


def _plan_ballad_arpeggio(
    *,
    seed: int,
    clip_index: int,
    config: ClipConfig,
    plan_rng: np.random.Generator,
    timing_rng: np.random.Generator,
    dynamics_rng: np.random.Generator,
    pedal_rng: np.random.Generator,
) -> Tuple[List[RawNote], List[RawCC64], Dict[str, Any]]:
    tonic = _sample_stratified_tonic(seed, clip_index, "ballad_arpeggio")
    prog = BALLAD_PROGRESSIONS[int(plan_rng.integers(0, len(BALLAD_PROGRESSIONS)))]
    is_minor = prog[0][1].startswith("min")
    scale = MINOR_SCALE if is_minor else MAJOR_SCALE

    beats_per_bar = int(plan_rng.choice([4, 3, 6], p=[0.55, 0.25, 0.20]))
    bpm = float(plan_rng.uniform(56.0, 86.0)) if beats_per_bar <= 4 else float(plan_rng.uniform(96.0, 128.0))
    clock = PerformanceClock(
        base_bpm=bpm,
        start_offset_sec=min(float(timing_rng.uniform(0.10, 0.35)), config.active_end_sec * 0.08),
        rubato_depth=float(timing_rng.uniform(0.030, 0.055)),
        swing_ratio=0.5,
        beat_jitter_std_sec=float(timing_rng.uniform(0.006, 0.014)),
        note_jitter_std_sec=float(timing_rng.uniform(0.002, 0.005)),
        hand_async_std_sec=float(timing_rng.uniform(0.008, 0.018)),
        timing_rng=timing_rng,
    )
    # Include genuinely intimate pp-mp ballads as well as fuller cinematic swells
    base_vel = float(dynamics_rng.uniform(34.0, 68.0))
    dynamics = DynamicsCurve(
        base_vel=base_vel,
        phrase_amp=float(dynamics_rng.uniform(10.0, 20.0)),
        phrase_beats=beats_per_bar * 4.0,
        dynamics_rng=dynamics_rng,
    )
    pedal = PedalCurveBuilder(pedal_rng, max_time_sec=config.pedal_close_sec - 0.05)

    melody_scale = _scale_pitches(tonic, scale, 64, 90)
    mel_idx = len(melody_scale) // 2

    notes: List[RawNote] = []
    prev_bass: Optional[int] = None
    bar_idx = 0
    safe_stop = max(config.active_end_sec * 0.72, config.active_end_sec - 0.90)
    pedal_active = False

    while True:
        bar_beat = bar_idx * float(beats_per_bar)
        bar_start = clock.nominal_sec(bar_beat)
        bar_end = clock.nominal_sec(bar_beat + beats_per_bar)
        if bar_start >= safe_stop:
            break
        is_last_bar = bar_end >= safe_stop

        deg, qual = prog[bar_idx % len(prog)]
        root_pc = (tonic + deg) % 12
        bass_root = _choose_bass_note(root_pc, 28, 44, prev_bass)
        prev_bass = bass_root
        beat_sec = clock.local_beat_sec(bar_beat)

        # Build sweeping wide-span LH arpeggio (1 - 5 - 8 - 9/10 - 12 ...)
        iv = CHORD_INTERVALS[qual]
        third_iv = iv[1]
        fifth_iv = iv[2]
        arp_tones = [
            bass_root,
            bass_root + fifth_iv,
            bass_root + 12,
            bass_root + 12 + third_iv,
            bass_root + 12 + fifth_iv,
            bass_root + 24,
        ]
        arp_tones = [p for p in arp_tones if MIN_KEY <= p <= 63]
        if len(arp_tones) < 4:
            arp_tones = [bass_root, bass_root + 7, bass_root + 12, bass_root + 16]

        # Expressive legato repedaling + continuous half-pedal CC64 motion within hold
        target_cc = int(pedal_rng.integers(92, 124))
        low_mod = int(pedal_rng.integers(68, 86))
        if pedal_active:
            lift_t = bar_start + float(pedal_rng.uniform(-0.015, 0.015))
            _, down_t = pedal.repedal(
                max(0.02, lift_t),
                lift_dwell_ms=float(pedal_rng.uniform(68.0, 108.0)),
                target_val=target_cc,
                continuous=True,
            )
            hold_end = min(config.pedal_close_sec - 0.10, bar_end - 0.06)
            pedal.modulate_hold(down_t + 0.08, hold_end, low_val=low_mod, high_val=target_cc)
        else:
            p_on = bar_start + float(pedal_rng.uniform(0.03, 0.08))
            pedal.press(p_on, target_val=target_cc, continuous=True)
            pedal_active = True
            hold_end = min(config.pedal_close_sec - 0.10, bar_end - 0.06)
            pedal.modulate_hold(p_on + 0.08, hold_end, low_val=low_mod, high_val=target_cc)

        # LH broken-chord arpeggio with short finger-lifts under sustain (key_frame / key_offset!)
        subdiv = 0.5 if beats_per_bar <= 4 else 1.0
        n_steps = int(round(beats_per_bar / subdiv))
        if is_last_bar:
            n_steps = min(n_steps, 4)
        pattern = (
            [0, 1, 2, 3, 2, 1, 3, 4]
            if n_steps >= 8
            else [0, 1, 2, 3, 2, 1]
        )
        for s_i in range(n_steps):
            ab = bar_beat + s_i * subdiv
            t_on, t_nom = clock.attack_sec(ab, hand="lh")
            if t_on >= safe_stop:
                break
            p_idx = pattern[s_i % len(pattern)] % len(arp_tones)
            pitch = arp_tones[p_idx]
            # Deliberately crisp/short finger-up (0.14-0.42 s) while pedal sustains the full bar!
            key_hold = float(timing_rng.uniform(0.14, 0.42)) if s_i > 0 else float(timing_rng.uniform(0.22, 0.55))
            if is_last_bar and s_i == n_steps - 1:
                key_hold = min(1.2, max(0.30, config.active_end_sec - 0.18 - t_on))
            vel = dynamics.velocity(
                ab,
                role_bias=-12.0 if s_i > 0 else -2.0,
                metric_bias=4.0 if s_i == 0 else -2.0,
                min_vel=14,
                max_vel=78,
            )
            notes.append(
                RawNote(
                    onset_sec=t_on,
                    offset_sec=min(config.active_end_sec - 0.08, t_on + key_hold),
                    midi_key=pitch,
                    velocity=vel,
                    hand="lh",
                    voice="lh_arpeggio",
                    intended_sec=t_nom,
                )
            )

        # Wide-register singing RH melody (with expressive phrasing & occasional quiet releases)
        if melody_scale:
            mel_slots = (
                (0.0, 1.5, 2.5, 3.5)
                if beats_per_bar == 4
                else ((0.0, 1.5, 2.5) if beats_per_bar == 3 else (0.0, 2.0, 4.0))
            )
            if is_last_bar:
                mel_slots = (0.0,)
            for m_i, mb in enumerate(mel_slots):
                if m_i > 0 and float(plan_rng.random()) < 0.25:
                    continue
                cur_beat = bar_beat + mb
                t_on, t_nom = clock.attack_sec(cur_beat, hand="rh")
                if t_on >= safe_stop:
                    break
                # Gravitate toward chord tones on strong beats
                chord_pcs = {(root_pc + x) % 12 for x in iv}
                if m_i == 0:
                    cands = [i for i, p in enumerate(melody_scale) if p % 12 in chord_pcs and abs(i - mel_idx) <= 4]
                    if cands:
                        mel_idx = int(cands[int(plan_rng.integers(0, len(cands)))])
                else:
                    step = int(plan_rng.choice([-2, -1, -1, 0, 1, 1, 2, 3]))
                    mel_idx = int(np.clip(mel_idx + step, 0, len(melody_scale) - 1))
                pitch = melody_scale[mel_idx]

                # Mix singing legato holds and delicate quiet finger-lifts under sustain
                if is_last_bar:
                    m_dur = min(2.0, max(0.35, config.active_end_sec - 0.16 - t_on))
                elif float(plan_rng.random()) < 0.45:
                    # Quiet release under sustain: finger lifts early (0.18-0.45 s) while pedal holds
                    m_dur = float(timing_rng.uniform(0.18, 0.45))
                else:
                    m_dur = beat_sec * float(timing_rng.uniform(0.85, 1.65))

                vel = dynamics.velocity(
                    cur_beat,
                    role_bias=10.0,
                    metric_bias=4.0 if m_i == 0 else 0.0,
                    min_vel=18,
                    max_vel=112,
                )
                notes.append(
                    RawNote(
                        onset_sec=t_on,
                        offset_sec=min(config.active_end_sec - 0.08, t_on + m_dur),
                        midi_key=pitch,
                        velocity=vel,
                        hand="rh",
                        voice="rh_melody",
                        intended_sec=t_nom,
                    )
                )

                # Occasional warm lower 3rd/6th harmony note (quieter inner voice!)
                if not is_last_bar and m_i == 0 and float(plan_rng.random()) < 0.45 and mel_idx >= 2:
                    harm_pitch = melody_scale[mel_idx - int(plan_rng.choice([2, 4])) if mel_idx >= 4 else mel_idx - 2]
                    h_on, h_nom = clock.attack_sec(cur_beat, hand="rh", extra_sec=-float(timing_rng.uniform(0.012, 0.026)))
                    h_dur = float(timing_rng.uniform(0.18, 0.50))
                    h_vel = dynamics.velocity(cur_beat, role_bias=-10.0, min_vel=14, max_vel=64)
                    notes.append(
                        RawNote(
                            onset_sec=h_on,
                            offset_sec=min(config.active_end_sec - 0.08, h_on + h_dur),
                            midi_key=harm_pitch,
                            velocity=h_vel,
                            hand="rh",
                            voice="rh_inner",
                            intended_sec=h_nom,
                        )
                    )

        bar_idx += 1

    if pedal_active:
        pedal.release(min(config.pedal_close_sec - 0.05, config.active_end_sec + 0.08), floor_val=0, continuous=True)

    meta = {
        "tonic": TONIC_NAMES[tonic],
        "tonic_pc": tonic,
        "mode": "minor" if is_minor else "major",
        "beats_per_bar": beats_per_bar,
        "bpm": round(bpm, 2),
    }
    return notes, pedal.events, meta


# ---------------------------------------------------------------------------
# Style 4: Dry / Staccato / Ostinato / Ragtime / Boogie / Ornaments (Zero Pedal)
# ---------------------------------------------------------------------------


def _plan_dry_staccato(
    *,
    seed: int,
    clip_index: int,
    config: ClipConfig,
    plan_rng: np.random.Generator,
    timing_rng: np.random.Generator,
    dynamics_rng: np.random.Generator,
    pedal_rng: np.random.Generator,
) -> Tuple[List[RawNote], List[RawCC64], Dict[str, Any]]:
    del pedal_rng  # Strictly unpedaled style!
    tonic = _sample_stratified_tonic(seed, clip_index, "dry_staccato")

    # Cycle families deterministically across clip_index so every corpus hits all families
    families = ("staccato_chords", "alberti_ornaments", "boogie_ragtime", "alternating_hocket")
    family = families[int(clip_index) % len(families)]

    if family == "boogie_ragtime":
        mode_name = "mixolydian"
        scale = MIXOLYDIAN_SCALE
        prog: Tuple[Tuple[int, str], ...] = (
            (0, "dom7"), (0, "dom7"), (5, "dom7"), (7, "dom7"),
        )
    else:
        is_minor = bool(plan_rng.random() < 0.35)
        mode_name = "minor" if is_minor else "major"
        scale = MINOR_SCALE if is_minor else MAJOR_SCALE
        major_progs = (
            ((0, "maj"), (5, "maj"), (7, "dom7"), (0, "maj")),
            ((0, "maj"), (9, "min"), (2, "min"), (7, "maj")),
        )
        minor_progs = (
            ((0, "min"), (5, "min"), (7, "dom7"), (0, "min")),
            ((0, "min"), (8, "maj"), (5, "min"), (7, "maj")),
        )
        progs = minor_progs if is_minor else major_progs
        prog = progs[int(plan_rng.integers(0, len(progs)))]

    bpm = float(plan_rng.uniform(102.0, 158.0))
    clock = PerformanceClock(
        base_bpm=bpm,
        start_offset_sec=min(float(timing_rng.uniform(0.06, 0.28)), config.active_end_sec * 0.08),
        rubato_depth=float(timing_rng.uniform(0.010, 0.025)),
        swing_ratio=0.5,
        beat_jitter_std_sec=float(timing_rng.uniform(0.004, 0.009)),
        note_jitter_std_sec=float(timing_rng.uniform(0.0015, 0.0035)),
        hand_async_std_sec=float(timing_rng.uniform(0.004, 0.010)),
        timing_rng=timing_rng,
    )
    base_vel = float(dynamics_rng.uniform(42.0, 96.0))
    dynamics = DynamicsCurve(
        base_vel=base_vel,
        phrase_amp=float(dynamics_rng.uniform(10.0, 20.0)),
        phrase_beats=16.0,
        dynamics_rng=dynamics_rng,
    )

    notes: List[RawNote] = []
    rh_scale = _scale_pitches(tonic, scale, 60, 88)
    prev_voicing: Optional[List[int]] = None
    bar_idx = 0
    safe_stop = max(config.active_end_sec * 0.72, config.active_end_sec - 0.65)

    while True:
        bar_beat = bar_idx * 4.0
        if clock.nominal_sec(bar_beat) >= safe_stop:
            break
        deg, qual = prog[bar_idx % len(prog)]
        root_pc = (tonic + deg) % 12
        beat_sec = clock.local_beat_sec(bar_beat)

        if family == "staccato_chords":
            voicing = _voice_chord_smooth(root_pc, qual, lo=55, hi=78, prev_voicing=prev_voicing, max_voices=3, max_span=12)
            prev_voicing = voicing
            bass = _choose_bass_note(root_pc, 33, 47, None)
            fifth = _choose_bass_note((root_pc + 7) % 12, 33, 49, bass)
            # Crisp unpedaled staccato chord stabs (gate ~0.22-0.36 of IOI!)
            slots = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
            for s_i, sb in enumerate(slots):
                if clock.nominal_sec(bar_beat + sb) >= safe_stop:
                    break
                if s_i % 2 == 1 and float(plan_rng.random()) < 0.30:
                    continue
                stac_dur = min(0.11, beat_sec * float(timing_rng.uniform(0.14, 0.24)))
                _emit_rolled_chord(
                    notes,
                    voicing,
                    beat=bar_beat + sb,
                    dur_sec=stac_dur,
                    clock=clock,
                    dynamics=dynamics,
                    hand="rh",
                    voice="staccato_chord",
                    role_bias=2.0,
                    metric_bias=8.0 if sb in (0.0, 2.0) else -2.0,
                    roll_prob=0.0,
                    roll_range_ms=(0.0, 0.0),
                    top_boost=6.0,
                    timing_rng=timing_rng,
                    active_end_sec=config.active_end_sec,
                )
                if sb in (0.0, 1.0, 2.0, 3.0):
                    b_pitch = bass if sb in (0.0, 2.0) else fifth
                    t_on, t_nom = clock.attack_sec(bar_beat + sb, hand="lh")
                    if t_on < safe_stop:
                        vel = dynamics.velocity(bar_beat + sb, role_bias=4.0, metric_bias=6.0 if sb == 0.0 else 0.0)
                        notes.append(
                            RawNote(
                                onset_sec=t_on,
                                offset_sec=min(config.active_end_sec - 0.06, t_on + stac_dur),
                                midi_key=b_pitch,
                                velocity=vel,
                                hand="lh",
                                voice="staccato_bass",
                                intended_sec=t_nom,
                            )
                        )

        elif family == "alberti_ornaments":
            # Crisp Alberti bass (low-high-mid-high 8ths) + RH detached melody with trills/mordents
            iv = CHORD_INTERVALS[qual]
            base = _choose_bass_note(root_pc, 42, 54, None)
            alberti = [base, base + iv[2], base + iv[1], base + iv[2]]
            for s_i in range(8):
                sb = bar_beat + 0.5 * s_i
                t_on, t_nom = clock.attack_sec(sb, hand="lh")
                if t_on >= safe_stop:
                    break
                dur = beat_sec * float(timing_rng.uniform(0.16, 0.26))
                vel = dynamics.velocity(sb, role_bias=-6.0, metric_bias=4.0 if s_i % 4 == 0 else -2.0)
                notes.append(
                    RawNote(
                        onset_sec=t_on,
                        offset_sec=min(config.active_end_sec - 0.06, t_on + dur),
                        midi_key=int(np.clip(alberti[s_i % 4], MIN_KEY, MAX_KEY)),
                        velocity=vel,
                        hand="lh",
                        voice="alberti_lh",
                        intended_sec=t_nom,
                    )
                )
            # RH detached melody + crisp trill/mordent ornament
            if rh_scale:
                idx_m = int(plan_rng.integers(2, max(3, len(rh_scale) - 2)))
                for m_i in range(4):
                    mb = bar_beat + float(m_i)
                    t_on, t_nom = clock.attack_sec(mb, hand="rh")
                    if t_on >= safe_stop:
                        break
                    p_main = rh_scale[idx_m]
                    if m_i == 2 and float(plan_rng.random()) < 0.65 and idx_m + 1 < len(rh_scale):
                        # 4-note crisp trill / mordent ornament
                        p_upper = rh_scale[idx_m + 1]
                        tr_step = min(0.085, beat_sec * 0.18)
                        for tr_i in range(4):
                            tt = t_on + tr_i * tr_step
                            if tt >= safe_stop:
                                break
                            notes.append(
                                RawNote(
                                    onset_sec=tt,
                                    offset_sec=min(config.active_end_sec - 0.06, tt + tr_step * 0.55),
                                    midi_key=p_main if tr_i % 2 == 0 else p_upper,
                                    velocity=dynamics.velocity(mb, role_bias=8.0, metric_bias=3.0 if tr_i == 0 else -2.0),
                                    hand="rh",
                                    voice="ornament",
                                    intended_sec=t_nom if tr_i == 0 else None,
                                )
                            )
                    else:
                        dur = beat_sec * float(timing_rng.uniform(0.22, 0.36))
                        notes.append(
                            RawNote(
                                onset_sec=t_on,
                                offset_sec=min(config.active_end_sec - 0.06, t_on + dur),
                                midi_key=p_main,
                                velocity=dynamics.velocity(mb, role_bias=9.0, metric_bias=4.0 if m_i == 0 else 0.0),
                                hand="rh",
                                voice="staccato_melody",
                                intended_sec=t_nom,
                            )
                        )
                    idx_m = int(np.clip(idx_m + int(plan_rng.choice([-2, -1, 1, 2])), 0, len(rh_scale) - 1))

        elif family == "boogie_ragtime":
            # Crisp boogie-woogie 8th ostinato in LH + punchy syncopated RH dyads/triads
            root_b = _choose_bass_note(root_pc, 28, 41, None)
            boogie_ivs = (0, 4, 7, 9, 10, 9, 7, 4)
            for s_i, biv in enumerate(boogie_ivs):
                sb = bar_beat + 0.5 * s_i
                t_on, t_nom = clock.attack_sec(sb, hand="lh")
                if t_on >= safe_stop:
                    break
                dur = beat_sec * float(timing_rng.uniform(0.15, 0.24))
                vel = dynamics.velocity(sb, role_bias=2.0, metric_bias=5.0 if s_i % 2 == 0 else -2.0)
                notes.append(
                    RawNote(
                        onset_sec=t_on,
                        offset_sec=min(config.active_end_sec - 0.06, t_on + dur),
                        midi_key=int(np.clip(root_b + biv, MIN_KEY, MAX_KEY)),
                        velocity=vel,
                        hand="lh",
                        voice="boogie_lh",
                        intended_sec=t_nom,
                    )
                )
            voicing = _voice_chord_smooth(root_pc, qual, lo=58, hi=79, prev_voicing=prev_voicing, max_voices=3, max_span=11)
            prev_voicing = voicing
            for sb in (0.5, 1.5, 2.5, 3.0):
                if clock.nominal_sec(bar_beat + sb) >= safe_stop:
                    break
                dur = beat_sec * float(timing_rng.uniform(0.14, 0.25))
                _emit_rolled_chord(
                    notes,
                    voicing,
                    beat=bar_beat + sb,
                    dur_sec=dur,
                    clock=clock,
                    dynamics=dynamics,
                    hand="rh",
                    voice="ragtime_rh",
                    role_bias=5.0,
                    metric_bias=4.0,
                    roll_prob=0.0,
                    roll_range_ms=(0.0, 0.0),
                    top_boost=6.0,
                    timing_rng=timing_rng,
                    active_end_sec=config.active_end_sec,
                )

        else:  # alternating_hocket
            # Rapid interlocking L-R-L-R staccato toccata/hocket + occasional tremolo
            voicing = _voice_chord_smooth(root_pc, qual, lo=54, hi=76, prev_voicing=prev_voicing, max_voices=3, max_span=12)
            prev_voicing = voicing
            lh_dyad = [_choose_bass_note(root_pc, 34, 48, None)]
            if lh_dyad[0] + 7 <= 55:
                lh_dyad.append(lh_dyad[0] + 7)
            for s_i in range(8):
                sb = bar_beat + 0.5 * s_i
                if clock.nominal_sec(sb) >= safe_stop:
                    break
                is_lh = s_i % 2 == 0
                dur = beat_sec * float(timing_rng.uniform(0.14, 0.22))
                _emit_rolled_chord(
                    notes,
                    lh_dyad if is_lh else voicing,
                    beat=sb,
                    dur_sec=dur,
                    clock=clock,
                    dynamics=dynamics,
                    hand="lh" if is_lh else "rh",
                    voice="hocket_lh" if is_lh else "hocket_rh",
                    role_bias=3.0 if is_lh else 5.0,
                    metric_bias=5.0 if s_i % 4 == 0 else 0.0,
                    roll_prob=0.0,
                    roll_range_ms=(0.0, 0.0),
                    top_boost=5.0,
                    timing_rng=timing_rng,
                    active_end_sec=config.active_end_sec,
                )

        bar_idx += 1

    meta = {
        "tonic": TONIC_NAMES[tonic],
        "tonic_pc": tonic,
        "mode": mode_name,
        "bpm": round(bpm, 2),
        "staccato_family": family,
    }
    return notes, [], meta


# ---------------------------------------------------------------------------
# Style 5: Repedaling & Finger-Release-Under-Sustain Study
# ---------------------------------------------------------------------------


def _plan_repedaling_study(
    *,
    seed: int,
    clip_index: int,
    config: ClipConfig,
    plan_rng: np.random.Generator,
    timing_rng: np.random.Generator,
    dynamics_rng: np.random.Generator,
    pedal_rng: np.random.Generator,
) -> Tuple[List[RawNote], List[RawCC64], Dict[str, Any]]:
    tonic = _sample_stratified_tonic(seed, clip_index, "repedaling_study")
    bpm = float(plan_rng.uniform(66.0, 114.0))
    clock = PerformanceClock(
        base_bpm=bpm,
        start_offset_sec=min(float(timing_rng.uniform(0.10, 0.30)), config.active_end_sec * 0.08),
        rubato_depth=float(timing_rng.uniform(0.015, 0.035)),
        swing_ratio=0.5,
        beat_jitter_std_sec=float(timing_rng.uniform(0.004, 0.009)),
        note_jitter_std_sec=float(timing_rng.uniform(0.0015, 0.0035)),
        hand_async_std_sec=float(timing_rng.uniform(0.005, 0.012)),
        timing_rng=timing_rng,
    )
    base_vel = float(dynamics_rng.uniform(44.0, 78.0))
    dynamics = DynamicsCurve(
        base_vel=base_vel,
        phrase_amp=float(dynamics_rng.uniform(10.0, 18.0)),
        phrase_beats=16.0,
        dynamics_rng=dynamics_rng,
    )
    pedal = PedalCurveBuilder(pedal_rng, max_time_sec=config.pedal_close_sec - 0.05)

    chords = (
        (0, "maj7"), (5, "maj7"), (2, "min7"), (7, "dom9"),
        (9, "min7"), (4, "min7"), (5, "add9"), (7, "sus4"),
    )
    # Every clip visits all 4 repedaling gesture types in shuffled block order
    gesture_types = [
        "clean_chord_clear",
        "delayed_legato_catch",
        "repeated_chord_through_lift",
        "half_pedal_flutter",
    ]
    plan_rng.shuffle(gesture_types)

    rh_lo = int(plan_rng.integers(46, 58))
    rh_hi = rh_lo + int(plan_rng.integers(24, 31))
    notes: List[RawNote] = []
    prev_voicing: Optional[List[int]] = None
    prev_bass: Optional[int] = None
    gesture_counts: Dict[str, int] = {g: 0 for g in gesture_types}
    pedal_active = False

    step_idx = 0
    beat_cur = 0.0
    safe_stop = max(config.active_end_sec * 0.68, config.active_end_sec - 1.15)
    min_span_sec = min(0.70, config.active_end_sec * 0.30)

    while True:
        t_start = clock.nominal_sec(beat_cur)
        if t_start >= safe_stop:
            break

        gtype = gesture_types[step_idx % len(gesture_types)]
        deg, qual = chords[step_idx % len(chords)]
        root_pc = (tonic + deg) % 12
        voicing = _voice_chord_smooth(
            root_pc,
            qual,
            lo=rh_lo,
            hi=rh_hi,
            prev_voicing=prev_voicing,
            max_voices=4,
            max_span=14,
        )
        prev_voicing = voicing
        bass = _choose_bass_note(root_pc, 26, 48, prev_bass)
        prev_bass = bass
        beat_sec = clock.local_beat_sec(beat_cur)
        if config.active_end_sec < 4.0:
            span_beats = 1.5
        else:
            span_beats = 2.0 if gtype in ("clean_chord_clear", "delayed_legato_catch") else 3.0
        span_sec = min(config.active_end_sec - 0.15 - t_start, span_beats * beat_sec)
        if span_sec < min_span_sec:
            break

        gesture_counts[gtype] += 1
        target_cc = int(pedal_rng.integers(96, 126))
        # Upper bound keeping every note release safely away from the next gesture's pedal downstroke
        next_t_nom = clock.nominal_sec(beat_cur + span_beats)
        gesture_note_end_cap = min(config.active_end_sec - 0.08, next_t_nom - 0.12)

        if gtype == "clean_chord_clear":
            # Lift >= 65 ms below 64 before new chord, fingers release early under sustain!
            if pedal_active:
                lift_t = max(0.02, t_start - 0.055)
                _, down_t = pedal.repedal(
                    lift_t,
                    lift_dwell_ms=float(pedal_rng.uniform(72.0, 105.0)),
                    target_val=target_cc,
                    continuous=True,
                )
            else:
                down_t = t_start + 0.030
                pedal.press(down_t, target_val=target_cc, continuous=True)
                pedal_active = True

            # Strike chord & bass, hold fingers comfortably past down_t (+75..260 ms, well outside 20 ms guard)
            # then lift early under sustain so key_offset diverges cleanly from sustained offset!
            min_clear_hold = max(0.18, (down_t - t_start) + 0.075)
            key_hold = min(max(min_clear_hold, span_sec * 0.40), float(timing_rng.uniform(0.20, 0.42)))
            key_hold = max(min_clear_hold, min(key_hold, max(min_clear_hold, gesture_note_end_cap - t_start)))
            _emit_rolled_chord(
                notes,
                [bass] + voicing,
                beat=beat_cur,
                dur_sec=key_hold,
                clock=clock,
                dynamics=dynamics,
                hand="rh",
                voice="clean_repedal_chord",
                role_bias=-4.0,
                metric_bias=4.0,
                roll_prob=0.35,
                roll_range_ms=(10.0, 26.0),
                top_boost=9.0,
                timing_rng=timing_rng,
                active_end_sec=config.active_end_sec,
                max_note_end_sec=gesture_note_end_cap,
            )

        elif gtype == "delayed_legato_catch":
            # New chord strikes FIRST; pedal lifts right at attack and re-presses 75-110 ms AFTER
            # attack while fingers stay down >= 70 ms PAST the new pedal-down (well beyond 20 ms guard)!
            if pedal_active:
                lift_t = max(0.02, t_start + 0.005)
                dwell_ms = float(pedal_rng.uniform(75.0, 110.0))
                _, down_t = pedal.repedal(
                    lift_t,
                    lift_dwell_ms=dwell_ms,
                    target_val=target_cc,
                    continuous=True,
                )
            else:
                dwell_ms = 85.0
                down_t = t_start + dwell_ms / 1000.0
                pedal.press(down_t, target_val=target_cc, continuous=True)
                pedal_active = True

            # Hold fingers comfortably past down_t (+85 to +220 ms) then lift under sustain!
            min_catch_hold = (down_t - t_start) + 0.085
            catch_hold = max(min_catch_hold, (down_t - t_start) + float(timing_rng.uniform(0.09, 0.22)))
            catch_hold = min(catch_hold, max(min_catch_hold, gesture_note_end_cap - t_start))
            _emit_rolled_chord(
                notes,
                [bass] + voicing,
                beat=beat_cur,
                dur_sec=catch_hold,
                clock=clock,
                dynamics=dynamics,
                hand="rh",
                voice="legato_catch_chord",
                role_bias=-6.0,
                metric_bias=3.0,
                roll_prob=0.25,
                roll_range_ms=(8.0, 20.0),
                top_boost=8.0,
                timing_rng=timing_rng,
                active_end_sec=config.active_end_sec,
                max_note_end_sec=gesture_note_end_cap,
            )

        elif gtype == "repeated_chord_through_lift":
            # Rapid repeated strikes of the exact same voicing:
            # Strike 0 & 1 under sustain (strike 0 capped by strike 1!), then pedal lift cleanly
            # separates strike 1 from strike 2, and strike 2 releases cleanly under the new hold!
            rep_step = float(timing_rng.uniform(0.24, 0.36))
            if not pedal_active:
                down_t0 = t_start + 0.02
                pedal.press(down_t0, target_val=target_cc, continuous=True)
                pedal_active = True
            else:
                down_t0 = t_start

            n_reps = min(4, max(3, int(span_sec / rep_step)))
            lift_idx = 2  # lift pedal right before strike 2
            lift_start_t = clock.nominal_sec(beat_cur + (lift_idx * rep_step) / beat_sec) - 0.065
            lift_dwell = float(pedal_rng.uniform(70.0, 95.0))
            for r_i in range(n_reps):
                r_beat = beat_cur + (r_i * rep_step) / beat_sec
                r_t = clock.nominal_sec(r_beat)
                if r_t >= safe_stop:
                    break
                if r_i == lift_idx:
                    _, down_t_lift = pedal.repedal(
                        max(0.02, lift_start_t),
                        lift_dwell_ms=lift_dwell,
                        target_val=int(pedal_rng.integers(90, 122)),
                        continuous=True,
                    )
                    r_dur = max(0.11, (down_t_lift - r_t) + 0.085)
                    end_cap_i = gesture_note_end_cap
                elif r_i == lift_idx - 1:
                    # Release cleanly before the new pedal-downstroke (inside old hold or lift, never in guard!)
                    r_dur = min(rep_step * 0.50, 0.14)
                    end_cap_i = min(gesture_note_end_cap, lift_start_t + lift_dwell / 1000.0 - 0.030)
                else:
                    r_dur = min(rep_step * 0.58, 0.17)
                    end_cap_i = gesture_note_end_cap
                _emit_rolled_chord(
                    notes,
                    voicing,
                    beat=r_beat,
                    dur_sec=r_dur,
                    clock=clock,
                    dynamics=dynamics,
                    hand="rh",
                    voice="repeated_repedal_chord",
                    role_bias=0.0,
                    metric_bias=5.0 if r_i in (0, lift_idx) else -2.0,
                    roll_prob=0.05,
                    roll_range_ms=(6.0, 12.0),
                    top_boost=6.0,
                    timing_rng=timing_rng,
                    active_end_sec=config.active_end_sec,
                    max_note_end_sec=end_cap_i,
                )
            # Anchor bass on strike 0 (releases well after down_t0 and well before lift)
            b_on, b_nom = clock.attack_sec(beat_cur, hand="lh")
            if b_on < safe_stop:
                b_off = min(gesture_note_end_cap, b_on + 0.22)
                if b_off > b_on + 0.04:
                    notes.append(
                        RawNote(
                            onset_sec=b_on,
                            offset_sec=b_off,
                            midi_key=bass,
                            velocity=dynamics.velocity(beat_cur, role_bias=3.0),
                            hand="lh",
                            voice="repedal_bass",
                            intended_sec=b_nom,
                        )
                    )

        else:  # half_pedal_flutter
            # Continuous above-threshold half-pedal dip (stays >= 64) followed by a quick
            # below-threshold flutter clear (50-75 ms below 64)
            if not pedal_active:
                down_t_h = t_start + 0.025
                pedal.press(down_t_h, target_val=118, continuous=True)
                pedal_active = True
            else:
                _, down_t_h = pedal.repedal(
                    max(0.02, t_start - 0.03),
                    lift_dwell_ms=float(pedal_rng.uniform(55.0, 80.0)),
                    target_val=118,
                    continuous=True,
                )

            # Chord + moving inner melody over half-pedal dip (release cleanly before flutter clear!)
            flut_t = t_start + span_sec * 0.65
            flut_dwell = float(pedal_rng.uniform(50.0, 75.0))
            chord_cap = min(gesture_note_end_cap, flut_t - 0.03)
            min_h_hold = max(0.16, (down_t_h - t_start) + 0.075)
            h_dur = max(min_h_hold, min(0.32, span_sec * 0.30))
            _emit_rolled_chord(
                notes,
                [bass] + voicing,
                beat=beat_cur,
                dur_sec=h_dur,
                clock=clock,
                dynamics=dynamics,
                hand="rh",
                voice="half_pedal_chord",
                role_bias=-8.0,
                metric_bias=3.0,
                roll_prob=0.45,
                roll_range_ms=(12.0, 28.0),
                top_boost=10.0,
                timing_rng=timing_rng,
                active_end_sec=config.active_end_sec,
                max_note_end_sec=chord_cap,
            )
            # Above-threshold half-pedal dip: 118 -> 70 -> 114
            dip_t = t_start + span_sec * 0.36
            pedal.modulate_hold(down_t_h + 0.08, min(flut_t - 0.04, dip_t + 0.25), low_val=68, high_val=118, step_ms=70.0)
            # Fast below-threshold flutter clear at 65% through span
            down_t_flut = flut_t + flut_dwell / 1000.0
            if flut_t < config.pedal_close_sec - 0.25:
                _, down_t_flut = pedal.repedal(
                    flut_t,
                    lift_dwell_ms=flut_dwell,
                    target_val=int(pedal_rng.integers(88, 114)),
                    floor_val=int(pedal_rng.integers(12, 40)),
                    continuous=True,
                )
            # Soft echo note after flutter (releases cleanly >= 75 ms after down_t_flut!)
            echo_beat = beat_cur + span_beats * 0.68
            echo_t = clock.nominal_sec(echo_beat)
            if echo_t < safe_stop:
                echo_dur = max(0.18, (down_t_flut - echo_t) + 0.085)
                _emit_rolled_chord(
                    notes,
                    voicing[-2:],
                    beat=echo_beat,
                    dur_sec=echo_dur,
                    clock=clock,
                    dynamics=dynamics,
                    hand="rh",
                    voice="quiet_echo",
                    role_bias=-18.0,
                    metric_bias=-2.0,
                    roll_prob=0.20,
                    roll_range_ms=(8.0, 18.0),
                    top_boost=5.0,
                    timing_rng=timing_rng,
                    active_end_sec=config.active_end_sec,
                    max_note_end_sec=gesture_note_end_cap,
                )

        beat_cur += span_beats
        step_idx += 1

    if pedal_active:
        pedal.release(min(config.pedal_close_sec - 0.05, config.active_end_sec + 0.05), floor_val=0, continuous=True)

    meta = {
        "tonic": TONIC_NAMES[tonic],
        "tonic_pc": tonic,
        "bpm": round(bpm, 2),
        "gesture_counts": gesture_counts,
    }
    return notes, pedal.events, meta


# ---------------------------------------------------------------------------
# Style 6: Uniform 88-Key Prior-Breaker (Superseding old random_piano)
# ---------------------------------------------------------------------------


def _plan_random_prior_breaker(
    *,
    seed: int,
    clip_index: int,
    config: ClipConfig,
    plan_rng: np.random.Generator,
    timing_rng: np.random.Generator,
    dynamics_rng: np.random.Generator,
    pedal_rng: np.random.Generator,
) -> Tuple[List[RawNote], List[RawCC64], Dict[str, Any]]:
    submodes = (
        "atonal_polyphonic_clusters",
        "compass_extremes",
        "long_sustains_and_finger_lifts",
        "quiet_inner_voices",
        "rapid_restrikes_and_staccato",
        "sparse_quiet_pp",
    )
    # Deterministic cycling ensures every batch hits all 6 prior-breaker submodes
    primary = submodes[int(clip_index) % len(submodes)]
    secondary = submodes[int(plan_rng.integers(0, len(submodes)))]
    split_t = float(plan_rng.uniform(0.45, 0.72)) * config.active_end_sec

    # Stratified 88-key bag guarantees complete 88-key coverage across a 20-clip batch
    anchor_bag = _sample_88_key_bag(seed, clip_index, count=12)
    bag_cursor = 0

    def next_anchor() -> int:
        nonlocal bag_cursor
        if bag_cursor < len(anchor_bag):
            k = anchor_bag[bag_cursor]
            bag_cursor += 1
            return k
        return int(plan_rng.integers(MIN_KEY, MAX_KEY + 1))

    pedal = PedalCurveBuilder(pedal_rng, max_time_sec=config.pedal_close_sec - 0.05)
    notes: List[RawNote] = []
    pedal_active = False

    t = float(timing_rng.uniform(0.08, 0.30))
    safe_stop = config.active_end_sec - 0.35

    while t < safe_stop:
        mode = primary if t < split_t else secondary

        if mode == "atonal_polyphonic_clusters":
            if float(pedal_rng.random()) < 0.28:
                if pedal_active:
                    pedal.release(t, floor_val=0, continuous=True)
                    pedal_active = False
                else:
                    pedal.press(t, target_val=int(pedal_rng.integers(72, 127)), continuous=True)
                    pedal_active = True
            n_notes = int(plan_rng.choice([1, 2, 3, 4, 5, 6], p=[0.18, 0.24, 0.24, 0.16, 0.11, 0.07]))
            anchor = next_anchor()
            span = int(plan_rng.integers(5, 30))
            lo_k = max(MIN_KEY, anchor - span // 2)
            hi_k = min(MAX_KEY, anchor + span // 2)
            if hi_k - lo_k + 1 < n_notes:
                lo_k = max(MIN_KEY, min(lo_k, MAX_KEY - n_notes + 1))
                hi_k = min(MAX_KEY, lo_k + max(span, n_notes - 1))
            pool = [k for k in range(lo_k, hi_k + 1) if k != anchor]
            k_extra = min(n_notes - 1, len(pool))
            keys = {anchor}
            if k_extra > 0:
                chosen = plan_rng.choice(pool, size=k_extra, replace=False)
                keys.update(int(x) for x in chosen.tolist())
            base_vel = int(dynamics_rng.integers(18, 120))
            dur = float(timing_rng.uniform(0.08, 1.55))
            for k in sorted(keys):
                t0 = min(safe_stop - 0.05, t + float(timing_rng.uniform(0.0, 0.028)))
                t1 = min(config.active_end_sec - 0.06, t0 + dur * float(timing_rng.uniform(0.65, 1.15)))
                vel = int(np.clip(base_vel + int(dynamics_rng.integers(-16, 17)), 12, 126))
                notes.append(RawNote(onset_sec=t0, offset_sec=t1, midi_key=k, velocity=vel, hand="both", voice="cluster"))
            t += float(timing_rng.uniform(0.11, 0.54))

        elif mode == "compass_extremes":
            if not pedal_active and float(pedal_rng.random()) < 0.35:
                pedal.press(t, target_val=int(pedal_rng.integers(85, 127)), continuous=True)
                pedal_active = True
            elif pedal_active and float(pedal_rng.random()) < 0.30:
                pedal.repedal(t, lift_dwell_ms=float(pedal_rng.uniform(65.0, 100.0)), target_val=116, continuous=True)
            roll = float(plan_rng.random())
            if roll < 0.36:
                k = int(plan_rng.integers(MIN_KEY, 36))
            elif roll < 0.72:
                k = int(plan_rng.integers(95, MAX_KEY + 1))
            else:
                k = next_anchor()
            n_ch = int(plan_rng.choice([1, 2, 3], p=[0.50, 0.35, 0.15]))
            for j in range(n_ch):
                kj = int(np.clip(k + j * int(plan_rng.choice([-12, -7, 4, 7, 12])), MIN_KEY, MAX_KEY))
                vel = int(dynamics_rng.integers(16, 126))
                dur = float(timing_rng.uniform(0.10, 1.35))
                notes.append(
                    RawNote(
                        onset_sec=t + float(timing_rng.uniform(0.0, 0.015)),
                        offset_sec=min(config.active_end_sec - 0.06, t + dur),
                        midi_key=kj,
                        velocity=vel,
                        hand="both",
                        voice="extreme_compass",
                    )
                )
            t += float(timing_rng.uniform(0.14, 0.48))

        elif mode == "long_sustains_and_finger_lifts":
            hold_dur = float(timing_rng.uniform(1.1, min(4.2, max(1.15, safe_stop - t))))
            is_ped = bool(pedal_rng.random() < 0.60)
            n_ch = int(plan_rng.choice([1, 2, 3, 4], p=[0.22, 0.28, 0.30, 0.20]))
            keys = sorted({next_anchor()} | {int(plan_rng.integers(MIN_KEY, MAX_KEY + 1)) for _ in range(n_ch - 1)})
            vel = int(dynamics_rng.integers(24, 108))
            if is_ped:
                if pedal_active:
                    pedal.repedal(max(0.02, t - 0.04), lift_dwell_ms=80.0, target_val=int(pedal_rng.integers(88, 125)), continuous=True)
                else:
                    pedal.press(t + 0.03, target_val=int(pedal_rng.integers(88, 125)), continuous=True)
                    pedal_active = True
                key_dur = float(timing_rng.uniform(0.16, 0.44))
                for k in keys:
                    notes.append(
                        RawNote(
                            onset_sec=t + float(timing_rng.uniform(0.0, 0.018)),
                            offset_sec=min(config.active_end_sec - 0.08, t + key_dur),
                            midi_key=k,
                            velocity=int(np.clip(vel + int(dynamics_rng.integers(-10, 11)), 14, 124)),
                            hand="both",
                            voice="sustained_lift",
                        )
                    )
                if t + hold_dur < config.pedal_close_sec - 0.10:
                    pedal.release(t + hold_dur, floor_val=0, continuous=True)
                    pedal_active = False
            else:
                if pedal_active:
                    pedal.release(t, floor_val=0, continuous=True)
                    pedal_active = False
                for k in keys:
                    notes.append(
                        RawNote(
                            onset_sec=t + float(timing_rng.uniform(0.0, 0.018)),
                            offset_sec=min(config.active_end_sec - 0.08, t + hold_dur),
                            midi_key=k,
                            velocity=int(np.clip(vel + int(dynamics_rng.integers(-10, 11)), 14, 124)),
                            hand="both",
                            voice="finger_hold",
                        )
                    )
            t += hold_dur + float(timing_rng.uniform(0.22, 0.55))

        elif mode == "quiet_inner_voices":
            bar_dur = float(timing_rng.uniform(1.0, 2.1))
            low_k = int(plan_rng.integers(24, 50))
            high_k = int(plan_rng.integers(72, 102))
            outer_vel = int(dynamics_rng.integers(84, 124))
            use_ped = bool(pedal_rng.random() < 0.50)
            if use_ped:
                if pedal_active:
                    pedal.repedal(max(0.02, t - 0.03), lift_dwell_ms=75.0, target_val=116, continuous=True)
                else:
                    pedal.press(t + 0.02, target_val=116, continuous=True)
                    pedal_active = True
            elif pedal_active:
                pedal.release(t, floor_val=0, continuous=True)
                pedal_active = False

            for k in (low_k, high_k):
                notes.append(
                    RawNote(
                        onset_sec=t,
                        offset_sec=min(config.active_end_sec - 0.08, t + bar_dur * 0.85),
                        midi_key=k,
                        velocity=outer_vel,
                        hand="both",
                        voice="outer_frame",
                    )
                )
            n_inner = int(plan_rng.integers(2, 6))
            for j in range(n_inner):
                ik = next_anchor() if j == 0 else int(plan_rng.integers(low_k + 3, max(low_k + 4, high_k - 2)))
                iv = int(dynamics_rng.integers(12, 42))
                ti = t + j * (bar_dur / (n_inner + 0.5))
                if ti >= safe_stop:
                    break
                di = float(timing_rng.uniform(0.18, max(0.22, bar_dur * 0.50)))
                notes.append(
                    RawNote(
                        onset_sec=ti,
                        offset_sec=min(config.active_end_sec - 0.08, ti + di),
                        midi_key=ik,
                        velocity=iv,
                        hand="both",
                        voice="quiet_inner",
                    )
                )
            t += bar_dur + float(timing_rng.uniform(0.14, 0.40))

        elif mode == "rapid_restrikes_and_staccato":
            if float(plan_rng.random()) < 0.55:
                k = next_anchor()
                n_rep = int(plan_rng.integers(3, 8))
                step = float(timing_rng.uniform(0.10, 0.21))
                use_ped = bool(pedal_rng.random() < 0.45)
                if use_ped:
                    if not pedal_active:
                        pedal.press(t, target_val=118, continuous=True)
                        pedal_active = True
                elif pedal_active:
                    pedal.release(t, floor_val=0, continuous=True)
                    pedal_active = False
                for _ in range(n_rep):
                    if t >= safe_stop:
                        break
                    vel = int(dynamics_rng.integers(28, 120))
                    dur = min(step * 0.62, 0.095)
                    notes.append(
                        RawNote(
                            onset_sec=t,
                            offset_sec=min(config.active_end_sec - 0.06, t + dur),
                            midi_key=k,
                            velocity=vel,
                            hand="rh",
                            voice="rapid_restrike",
                        )
                    )
                    t += step * float(timing_rng.uniform(0.92, 1.08))
                if use_ped and pedal_active and t + 0.06 < config.pedal_close_sec - 0.08:
                    pedal.release(t + 0.06, floor_val=0, continuous=True)
                    pedal_active = False
                t += float(timing_rng.uniform(0.15, 0.35))
            else:
                if pedal_active:
                    pedal.release(t, floor_val=0, continuous=True)
                    pedal_active = False
                for _ in range(int(plan_rng.integers(4, 9))):
                    if t >= safe_stop:
                        break
                    k = next_anchor()
                    vel = int(dynamics_rng.integers(24, 118))
                    dur = float(timing_rng.uniform(0.055, 0.12))
                    notes.append(
                        RawNote(
                            onset_sec=t,
                            offset_sec=min(config.active_end_sec - 0.06, t + dur),
                            midi_key=k,
                            velocity=vel,
                            hand="both",
                            voice="staccato_leap",
                        )
                    )
                    t += float(timing_rng.uniform(0.12, 0.26))
                t += float(timing_rng.uniform(0.12, 0.28))

        else:  # sparse_quiet_pp
            use_ped = bool(pedal_rng.random() < 0.55)
            phrase_len = int(plan_rng.integers(3, 7))
            if use_ped and not pedal_active:
                pedal.press(t, target_val=int(pedal_rng.integers(72, 112)), continuous=True)
                pedal_active = True
            elif not use_ped and pedal_active:
                pedal.release(t, floor_val=0, continuous=True)
                pedal_active = False
            for _ in range(phrase_len):
                if t >= safe_stop:
                    break
                k = next_anchor()
                vel = int(dynamics_rng.integers(12, 48))
                dur = float(timing_rng.uniform(0.22, 1.25))
                notes.append(
                    RawNote(
                        onset_sec=t,
                        offset_sec=min(config.active_end_sec - 0.08, t + dur),
                        midi_key=k,
                        velocity=vel,
                        hand="both",
                        voice="sparse_pp",
                    )
                )
                t += float(timing_rng.uniform(0.28, 0.78))
            if use_ped and pedal_active and t < config.pedal_close_sec - 0.10:
                pedal.release(t, floor_val=0, continuous=True)
                pedal_active = False
            t += float(timing_rng.uniform(0.25, 0.68))

    # Guarantee all stratified 88-key bag anchors were exercised if clip ended early
    if bag_cursor < len(anchor_bag) and notes:
        t_fill = max(0.2, min(safe_stop - 0.4, config.active_end_sec * 0.5))
        while bag_cursor < len(anchor_bag) and t_fill < safe_stop:
            k = anchor_bag[bag_cursor]
            bag_cursor += 1
            notes.append(
                RawNote(
                    onset_sec=t_fill,
                    offset_sec=min(config.active_end_sec - 0.08, t_fill + 0.16),
                    midi_key=k,
                    velocity=int(dynamics_rng.integers(24, 96)),
                    hand="both",
                    voice="bag_anchor",
                )
            )
            t_fill += 0.14

    if pedal_active:
        pedal.release(min(config.pedal_close_sec - 0.05, config.active_end_sec + 0.05), floor_val=0, continuous=True)

    meta = {
        "primary_submode": primary,
        "secondary_submode": secondary,
        "anchor_bag_size": len(anchor_bag),
    }
    return notes, pedal.events, meta


# ---------------------------------------------------------------------------
# Public Entry Point & Quantitative Audit Helper
# ---------------------------------------------------------------------------


_STYLE_PLANNERS = {
    "pop_chords": _plan_pop_chords,
    "jazz_voicings": _plan_jazz_voicings,
    "ballad_arpeggio": _plan_ballad_arpeggio,
    "dry_staccato": _plan_dry_staccato,
    "repedaling_study": _plan_repedaling_study,
    "random_prior_breaker": _plan_random_prior_breaker,
}


def generate_clip(
    *,
    seed: int,
    clip_index: int = 0,
    style: StyleName = "mix",
    config: ClipConfig = ClipConfig(),
) -> GeneratedClip:
    """Generate a deterministic procedural piano clip (MIDI + exact GT notes/pedals + metadata)."""
    resolved = resolve_style(seed, clip_index, style)
    plan_rng = _rng(seed, clip_index, f"{resolved}:plan")
    timing_rng = _rng(seed, clip_index, f"{resolved}:timing")
    dynamics_rng = _rng(seed, clip_index, f"{resolved}:dynamics")
    pedal_rng = _rng(seed, clip_index, f"{resolved}:pedal")

    planner = _STYLE_PLANNERS[resolved]
    style_seq_idx = (int(clip_index) // len(STYLES)) if style == "mix" else int(clip_index)
    raw_notes, raw_cc64, style_meta = planner(
        seed=seed,
        clip_index=style_seq_idx,
        config=config,
        plan_rng=plan_rng,
        timing_rng=timing_rng,
        dynamics_rng=dynamics_rng,
        pedal_rng=pedal_rng,
    )

    # Compute performed-vs-intended micro-timing residual & within-beat correlation summary
    signed_by_slot: Dict[int, List[float]] = defaultdict(list)
    residuals_ms: List[float] = []
    for n in raw_notes:
        if n.intended_sec is not None:
            res_ms = (n.onset_sec - n.intended_sec) * 1000.0
            residuals_ms.append(abs(res_ms))
            signed_by_slot[int(round(n.intended_sec * 1000.0))].append(res_ms)
    timing_summary: Dict[str, Any] = {}
    if residuals_ms:
        arr = np.asarray(residuals_ms, dtype=np.float64)
        timing_summary["timing_residual_median_ms"] = round(float(np.median(arr)), 3)
        timing_summary["timing_residual_p90_ms"] = round(float(np.percentile(arr, 90)), 3)
        xs: List[float] = []
        ys: List[float] = []
        for vals in signed_by_slot.values():
            if len(vals) >= 2:
                xs.append(vals[0])
                ys.append(vals[-1])
        if len(xs) >= 6:
            x_arr = np.asarray(xs, dtype=np.float64)
            y_arr = np.asarray(ys, dtype=np.float64)
            if float(np.std(x_arr)) > 1e-6 and float(np.std(y_arr)) > 1e-6:
                corr = float(np.corrcoef(x_arr, y_arr)[0, 1])
                if math.isfinite(corr):
                    timing_summary["within_beat_timing_corr"] = round(corr, 3)

    metadata: Dict[str, Any] = {
        "seed": int(seed),
        "clip_index": int(clip_index),
        "requested_style": style,
        "style": resolved,
        "style_params": style_meta,
        **timing_summary,
    }
    return canonicalize_events_to_clip(raw_notes, raw_cc64, config=config, metadata=metadata)


def count_repedal_guard_hits(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalEvent],
    *,
    guard_sec: float = 0.020,
) -> int:
    """Count finalized notes that started before a pedal-down and released within ``guard_sec``
    after that pedal-down (the 1-frame decoder repedal-guard zone where training sustain extension
    and decoder repedal-guard suppression can disagree).
    """
    if not notes or not pedals:
        return 0
    hits = 0
    for n in notes:
        for p in pedals:
            if n.onset_sec < p.onset_sec <= n.offset_sec <= p.onset_sec + guard_sec and p.offset_sec > n.offset_sec + 0.05:
                hits += 1
                break
    return hits


def compute_clip_stats(clip: GeneratedClip) -> Dict[str, Any]:
    """Compute quantitative musical & transcription-relevant statistics for a generated clip."""
    from labels import sustain_extend_notes

    notes = clip.gt_notes
    pedals = clip.gt_pedals
    dur_clip = float(clip.metadata.get("clip_dur_sec", 30.0))
    if not notes:
        return {
            "style": clip.metadata.get("style"),
            "num_notes": 0,
            "pedal_intervals": len(pedals),
            "repedal_guard_hits": 0,
        }

    midi_keys = np.array([n.midi_key for n in notes], dtype=np.int32)
    vels = np.array([n.midi_velocity for n in notes], dtype=np.float64)
    durs = np.array([n.duration_sec for n in notes], dtype=np.float64)
    onsets = np.array([n.onset_sec for n in notes], dtype=np.float64)

    # Sustain-extended notes for raw vs sustained divergence (key_frame/key_offset supervision)
    ext_notes = sustain_extend_notes(notes, pedals)
    ext_durs = np.array([n.duration_sec for n in ext_notes], dtype=np.float64)

    # Pedal occupancy & repedaling rate
    ped_dur_total = sum(p.duration_sec for p in pedals)
    pedal_duty = min(1.0, ped_dur_total / max(dur_clip, 1e-6))

    # Polyphony sampled on 20 ms frame grid (both raw finger polyphony and sustained polyphony)
    grid = np.arange(0.0, dur_clip, 0.02, dtype=np.float64)
    raw_poly = np.zeros(len(grid), dtype=np.int32)
    for n in notes:
        i0 = int(np.searchsorted(grid, n.onset_sec, side="left"))
        i1 = int(np.searchsorted(grid, n.offset_sec, side="right"))
        if i1 > i0:
            raw_poly[i0:i1] += 1
    active_poly = raw_poly[raw_poly > 0]
    mean_poly = float(np.mean(active_poly)) if len(active_poly) > 0 else 0.0

    # Quiet releases under sustain: notes with vel <= 56 whose sustained offset exceeds raw offset >= 100 ms
    raw_by_id = sorted(notes, key=lambda n: (n.onset_sec, n.key, n.offset_sec))
    ext_by_id = sorted(ext_notes, key=lambda n: (n.onset_sec, n.key, n.offset_sec))
    quiet_release_under_sustain = 0
    sustain_divergent = 0
    for rn, en in zip(raw_by_id, ext_by_id):
        diff = en.offset_sec - rn.offset_sec
        if diff >= 0.10:
            sustain_divergent += 1
            if rn.midi_velocity <= 56:
                quiet_release_under_sustain += 1

    # Repeated-chord / rapid same-pitch restrike rate (same pitch re-struck within 0.55 s)
    by_key: Dict[int, List[float]] = defaultdict(list)
    for n in notes:
        by_key[n.midi_key].append(n.onset_sec)
    rapid_restrikes = 0
    for ts in by_key.values():
        ts.sort()
        for a, b in zip(ts, ts[1:]):
            if 0.0 < (b - a) <= 0.55:
                rapid_restrikes += 1

    # Chord-attack clustering (onsets within 45 ms of another onset)
    chord_clusters: List[List[int]] = []
    cur_t = -1.0
    for n in raw_by_id:
        if cur_t < 0.0 or (n.onset_sec - cur_t) > 0.045:
            chord_clusters.append([n.midi_key])
            cur_t = n.onset_sec
        else:
            chord_clusters[-1].append(n.midi_key)
    repeated_chord_attacks = 0
    prev_set: Optional[frozenset[int]] = None
    for cl in chord_clusters:
        s = frozenset(cl)
        if len(s) >= 2 and prev_set is not None and len(s & prev_set) >= 2:
            repeated_chord_attacks += 1
        if len(s) >= 2:
            prev_set = s

    # Non-quantized IOI spread (distinct onset clusters)
    cluster_times = []
    last_t = -1.0
    for t_val in onsets:
        if last_t < 0.0 or (t_val - last_t) > 0.045:
            cluster_times.append(float(t_val))
            last_t = float(t_val)
    iois = np.diff(cluster_times) if len(cluster_times) >= 2 else np.array([0.5])

    return {
        "style": clip.metadata.get("style"),
        "num_notes": len(notes),
        "notes_per_sec": len(notes) / max(dur_clip, 1e-6),
        "pitch_min": int(np.min(midi_keys)),
        "pitch_max": int(np.max(midi_keys)),
        "pitch_span": int(np.max(midi_keys) - np.min(midi_keys)),
        "mean_polyphony": mean_poly,
        "vel_mean": float(np.mean(vels)),
        "vel_std": float(np.std(vels)),
        "vel_p10": float(np.percentile(vels, 10)),
        "vel_p90": float(np.percentile(vels, 90)),
        "dur_median": float(np.median(durs)),
        "dur_p90": float(np.percentile(durs, 90)),
        "ext_dur_median": float(np.median(ext_durs)),
        "pedal_intervals": len(pedals),
        "pedal_duty": pedal_duty,
        "repedals_per_min": len(pedals) * (60.0 / max(dur_clip, 1e-6)),
        "rapid_restrike_rate": rapid_restrikes / max(1, len(notes)),
        "repeated_chord_rate": repeated_chord_attacks / max(1, len(chord_clusters)),
        "sustain_divergent_rate": sustain_divergent / max(1, len(notes)),
        "quiet_release_rate": quiet_release_under_sustain / max(1, len(notes)),
        "ioi_median": float(np.median(iois)),
        "repedal_guard_hits": count_repedal_guard_hits(notes, pedals),
        "timing_residual_median_ms": clip.metadata.get("timing_residual_median_ms"),
        "within_beat_timing_corr": clip.metadata.get("within_beat_timing_corr"),
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate commercially clean procedural piano MIDI + exact ground-truth CSVs."
    )
    p.add_argument("--style", choices=VALID_STYLES, default="mix", help="Playing style or stratified 'mix'.")
    p.add_argument("--seed", type=int, default=42, help="Batch PRNG seed.")
    p.add_argument("--start-index", type=int, default=0, help="Starting clip_index.")
    p.add_argument("--count", type=int, default=6, help="Number of clips to generate.")
    p.add_argument("--out", type=Path, required=True, help="Output directory (one subdir per clip).")
    p.add_argument("--lead-in-sec", type=float, default=1.0)
    p.add_argument("--clip-dur-sec", type=float, default=30.0)
    p.add_argument("--active-end-sec", type=float, default=29.0)
    p.add_argument("--pedal-close-sec", type=float, default=29.2)
    p.add_argument("--post-roll-sec", type=float, default=2.0)
    p.add_argument("--binarize-cc64", action="store_true", help="Emit binary 0/127 CC64 in MIDI.")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow atomically replacing existing clip directories and --stats-json.",
    )
    p.add_argument("--stats-json", type=Path, default=None, help="Optional summary statistics JSON output.")
    return p


def _path_is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _check_existing_ancestors_are_dirs(path: Path, label: str) -> None:
    for anc in path.parents:
        if anc.is_symlink() and not anc.exists():
            raise SystemExit(f"{label} ancestor ({anc}) is a dangling symlink")
        if anc.exists() and not anc.is_dir():
            raise SystemExit(f"{label} ancestor ({anc}) exists and is not a directory")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.count <= 0:
        raise SystemExit("--count must be positive")
    if args.start_index < 0:
        raise SystemExit("--start-index must be >= 0")
    cfg = ClipConfig(
        lead_in_sec=args.lead_in_sec,
        clip_dur_sec=args.clip_dur_sec,
        active_end_sec=args.active_end_sec,
        pedal_close_sec=args.pedal_close_sec,
        post_roll_sec=args.post_roll_sec,
        binarize_cc64=bool(args.binarize_cc64),
    )

    out_root: Path = args.out
    _check_existing_ancestors_are_dirs(out_root, "--out")
    out_root_resolved = out_root.resolve()
    planned: List[Tuple[int, str, Path]] = []
    for i in range(args.count):
        clip_idx = args.start_index + i
        resolved_style = resolve_style(args.seed, clip_idx, args.style)
        sub_dir = out_root / f"clip_{clip_idx:05d}_{resolved_style}"
        planned.append((clip_idx, resolved_style, sub_dir))

    # Preflight destination types & --stats-json collisions BEFORE generating or writing any files
    if out_root.is_symlink() or (out_root.exists() and not out_root.is_dir()):
        raise SystemExit(f"--out ({out_root}) exists and is not a regular directory")

    if args.stats_json is not None:
        if args.stats_json.is_symlink() or (args.stats_json.exists() and args.stats_json.is_dir()):
            raise SystemExit(f"--stats-json ({args.stats_json}) must be a file path, not a directory/symlink")
        _check_existing_ancestors_are_dirs(args.stats_json, "--stats-json")
        stats_resolved = args.stats_json.resolve()
        if stats_resolved == out_root_resolved:
            raise SystemExit(f"--stats-json ({args.stats_json}) must not equal --out ({out_root})")
        for _, _, sub_dir in planned:
            sub_resolved = sub_dir.resolve()
            if stats_resolved == sub_resolved or _path_is_within(stats_resolved, sub_resolved):
                raise SystemExit(
                    f"--stats-json ({args.stats_json}) collides with planned clip output directory ({sub_dir})"
                )
        if not args.overwrite and args.stats_json.exists():
            raise SystemExit(
                f"Refusing to overwrite existing --stats-json {args.stats_json} (pass --overwrite)"
            )

    for _, _, sub_dir in planned:
        if sub_dir.is_symlink() or (sub_dir.exists() and not sub_dir.is_dir()):
            raise SystemExit(f"Planned clip destination exists and is not a regular directory: {sub_dir}")
        if sub_dir.exists():
            if not args.overwrite:
                raise SystemExit(
                    f"Refusing to overwrite existing clip directory (pass --overwrite): {sub_dir}"
                )
            try:
                _validate_clip_dir_entries(sub_dir, _CLIP_FILENAMES, overwrite=True)
            except OSError as exc:
                raise SystemExit(str(exc)) from exc

    out_root.mkdir(parents=True, exist_ok=True)
    all_stats: List[Dict[str, Any]] = []

    for clip_idx, _resolved_style, sub_dir in planned:
        clip = generate_clip(seed=args.seed, clip_index=clip_idx, style=args.style, config=cfg)
        write_clip_files(clip, sub_dir, overwrite=bool(args.overwrite))
        all_stats.append(compute_clip_stats(clip))

    if args.stats_json is not None:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_stats = tempfile.mkstemp(prefix=".stats_", suffix=".json", dir=str(args.stats_json.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(json.dumps(all_stats, indent=2) + "\n")
            os.replace(tmp_stats, args.stats_json)
        finally:
            if os.path.exists(tmp_stats):
                os.unlink(tmp_stats)

    print(
        f"Generated {len(all_stats)} clips (style={args.style}, seed={args.seed}) -> {out_root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
