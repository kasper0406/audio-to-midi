"""Prepare a paired dry + offline-FX synthetic piano training pool (pure CPU, deterministic).

Takes any existing synthetic piano dataset folder (`<clip_dir>/performance.{flac,wav}` +
`performance.csv` + optional `performance.pedal.csv`) and produces a clean training pool where:
  - Non-quiet dry clips (`peak > 0.05`) are symlinked zero-copy; quiet dry clips (`peak <= 0.05`)
    are active-RMS normalized to -23 dBFS (peak cap 0.94) so zero clips trip the Rust loader's
    0.05 silence gate (truly silent clips that cannot clear 0.05 raise ValueError).
  - A deterministic stratified `--wet-fraction` (default 0.20) of clips are processed through
    versioned Option 2 v1.1 downstream FX chains (`scripts/offline_fx_chains.py`), keeping
    identical clip names and MIDI labels.
  - Optional `--piano-emulator-bin` + `--presets-dir` re-renders each wet clip cleanly at 48 kHz
    from high-resolution (12,000 TPB, zero same-key overlap) reconstructed MIDI before applying
    the downstream FX chain, preserving exact acoustic lead-in and post-roll.
  - Strict content-fingerprinted `.provenance.json` stamping + staged atomic publication ensure
    safe resumability without stale or partially written clips.
"""
from __future__ import annotations

import argparse
import collections
import csv
from fractions import Fraction
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import mido
import numpy as np
import soundfile as sf

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import offline_fx_chains as fx  # noqa: E402

BUILDER_VERSION = "fx_pool_v2.0.1"
LEAD_IN_SEC = 1.0
POST_ROLL_SEC = 2.5
TICKS_PER_BEAT = 12_000  # @ 120 BPM (500_000 us/beat) -> 24,000 ticks/sec (0.0417 ms/tick)
TICKS_PER_SEC = 24_000.0
QUIET_PEAK_THRESHOLD = 0.05
MIN_SOURCE_ACTIVITY_PEAK = 1e-4
MIN_SOURCE_ACTIVITY_RMS = 1e-5
AUDIO_FILENAMES = ("performance.flac", "performance.wav")
PEDAL_CSV_NAME = "performance.pedal.csv"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def eligible_windows_16k(num_samples: int) -> int:
    """Exact match to rust-plugins/src/python.rs::build_windowed_events_and_audio (5.0s @ 16 kHz)."""
    return (num_samples + 39_999) // 80_000 if num_samples > 40_000 else 0


def find_clip_audio(clip_dir: Path) -> Optional[Path]:
    for name in AUDIO_FILENAMES:
        p = clip_dir / name
        if p.exists():
            return p
    return None


def discover_clips(source_dir: Path) -> List[Path]:
    """Return sorted relative clip directories containing performance.{flac,wav} + performance.csv."""
    source_root = source_dir.resolve()
    clips: List[Path] = []
    for root, dirs, files in os.walk(source_root, followlinks=True):
        dirs.sort()
        file_set = set(files)
        if "performance.csv" in file_set and any(name in file_set for name in AUDIO_FILENAMES):
            rel = Path(root).relative_to(source_root)
            if rel != Path("."):
                clips.append(rel)
    clips.sort(key=lambda p: p.as_posix())
    return clips


def _assert_safe_output_path(
    output_root: Path,
    rel: Path,
    source_root: Path,
    src_clip_real: Path,
) -> Path:
    """Ensure output ancestors are non-symlinks inside `output_root` and source/output never overlap."""
    if (
        src_clip_real == output_root
        or output_root in src_clip_real.parents
        or src_clip_real in output_root.parents
    ):
        raise ValueError(
            f"Refusing to build: source clip '{rel}' resolves to {src_clip_real}, "
            f"which overlaps output_dir {output_root}"
        )
    cur = output_root
    for part in rel.parts[:-1]:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(
                f"Refusing to traverse symlinked output ancestor {cur} -> {cur.resolve()}"
            )
    dst_dir = output_root / rel
    resolved_parent = dst_dir.parent.resolve()
    try:
        resolved_parent.relative_to(output_root)
    except ValueError as exc:
        raise ValueError(
            f"Destination parent {resolved_parent} escapes output_dir {output_root}"
        ) from exc
    if not dst_dir.is_symlink() and dst_dir.exists():
        resolved_dst = dst_dir.resolve()
        for protected in (source_root, src_clip_real):
            if (
                resolved_dst == protected
                or protected in resolved_dst.parents
                or resolved_dst in protected.parents
            ):
                raise ValueError(
                    f"Refusing to mutate destination {dst_dir} overlapping source path {protected}"
                )
    return dst_dir


def csv_to_midi(
    csv_path: Path,
    pedal_csv_path: Optional[Path],
    dst_midi: Path,
    lead_in_sec: float = LEAD_IN_SEC,
) -> Dict[str, Any]:
    """Reconstruct high-resolution MIDI from performance.csv (+ optional pedal CSV) with 0 overlaps.

    Invariants:
      - Exact note & pedal durations with 2 ms floor (`max(0.002, dur)`), except when a tight
        same-key re-strike requires clipping `note_off` to `< next_note_on` (strict non-overlap
        takes precedence over the 2 ms floor, keeping `>= 1 tick` duration).
      - Sorts per-key notes, merges identical-tick duplicate-key strikes (`<= 1 tick = 0.042 ms`),
        clips any remaining same-key overlaps (`t_off = min(t_off, next_onset - 0.002)`), and
        verifies at tick level (`note_off_tick < next_note_on_tick`) that zero overlaps remain.
      - Uses 12,000 TPB @ 500,000 us/beat = 24,000 ticks/sec (+/- 0.021 ms quantization).
    """
    notes_by_key: Dict[int, List[Tuple[float, float, int]]] = collections.defaultdict(list)
    with csv_path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            t_on = float(row["time"])
            dur = max(0.002, float(row["duration"]))
            key = int(round(float(row["key"])))
            vel = max(1, min(127, int(round(float(row["velocity"]) * 127.0))))
            if 21 <= key <= 108:
                notes_by_key[key].append((t_on, t_on + dur, vel))

    events: List[Tuple[int, int, str, int, int]] = []  # (tick, prio, kind, a, b)
    overlaps_clipped = 0
    duplicates_merged = 0
    total_notes = 0
    max_t = 0.0

    for key, nlist in notes_by_key.items():
        nlist.sort(key=lambda item: (item[0], item[1]))
        # Convert to ticks and merge any physically impossible <= 1-tick duplicate-key re-strikes
        raw_ticks: List[Tuple[int, int, int]] = []
        for t_on, t_off, vel in nlist:
            tk_on = max(0, int(round((t_on + lead_in_sec) * TICKS_PER_SEC)))
            tk_off = max(tk_on + 1, int(round((t_off + lead_in_sec) * TICKS_PER_SEC)))
            if raw_ticks and tk_on <= raw_ticks[-1][0] + 1:
                prev_on, prev_off, prev_vel = raw_ticks[-1]
                raw_ticks[-1] = (prev_on, max(prev_off, tk_off), max(prev_vel, vel))
                duplicates_merged += 1
            else:
                raw_ticks.append((tk_on, tk_off, vel))
            max_t = max(max_t, t_off)

        # Guarantee strict tick-level non-overlap with 2 ms separation target when possible
        min_gap_ticks = int(round(0.002 * TICKS_PER_SEC))
        for i, (tk_on, tk_off, vel) in enumerate(raw_ticks):
            if i + 1 < len(raw_ticks):
                next_tk_on = raw_ticks[i + 1][0]
                if tk_off > next_tk_on - min_gap_ticks:
                    tk_off = max(tk_on + 1, min(next_tk_on - 1, next_tk_on - min_gap_ticks))
                    overlaps_clipped += 1
                if tk_off >= next_tk_on:
                    raise AssertionError(
                        f"Same-key overlap remained in {csv_path} key={key}: "
                        f"[{tk_on}, {tk_off}] vs next_on={next_tk_on}"
                    )
            events.append((tk_on, 3, "note_on", key, vel))
            events.append((tk_off, 0, "note_off", key, 0))
            total_notes += 1

    # Sustain pedal intervals (CC64) with 2 ms floor & overlap clipping
    if pedal_csv_path is not None and pedal_csv_path.exists():
        pedals: List[Tuple[float, float, int]] = []
        with pedal_csv_path.open("r", newline="") as f:
            for row in csv.DictReader(f):
                t_on = float(row["time"])
                dur = max(0.002, float(row["duration"]))
                val = max(64, min(127, int(round(float(row["value"]) * 127.0))))
                pedals.append((t_on, t_on + dur, val))
        pedals.sort(key=lambda item: (item[0], item[1]))
        pedal_ticks: List[Tuple[int, int, int]] = []
        for t_on, t_off, val in pedals:
            tk_on = max(0, int(round((t_on + lead_in_sec) * TICKS_PER_SEC)))
            tk_off = max(tk_on + 1, int(round((t_off + lead_in_sec) * TICKS_PER_SEC)))
            if pedal_ticks and tk_on <= pedal_ticks[-1][0]:
                prev_on, prev_off, prev_val = pedal_ticks[-1]
                pedal_ticks[-1] = (prev_on, max(prev_off, tk_off), max(prev_val, val))
            else:
                pedal_ticks.append((tk_on, tk_off, val))
            max_t = max(max_t, t_off)

        min_ped_gap = int(round(0.001 * TICKS_PER_SEC))
        for i, (tk_on, tk_off, val) in enumerate(pedal_ticks):
            if i + 1 < len(pedal_ticks):
                next_tk_on = pedal_ticks[i + 1][0]
                if tk_off > next_tk_on - min_ped_gap:
                    tk_off = max(tk_on + 1, min(next_tk_on, next_tk_on - min_ped_gap))
            events.append((tk_on, 2, "cc", 64, val))
            events.append((tk_off, 1, "cc", 64, 0))

    # Sort by (tick, priority): note_off (0) < cc_off (1) < cc_on (2) < note_on (3)
    events.sort(key=lambda e: (e[0], e[1]))

    active_keys: set[int] = set()
    overlaps_remaining = 0
    for _tk, _prio, kind, a, _b in events:
        if kind == "note_on":
            if a in active_keys:
                overlaps_remaining += 1
            active_keys.add(a)
        elif kind == "note_off":
            active_keys.discard(a)
    if overlaps_remaining != 0:
        raise AssertionError(f"Detected {overlaps_remaining} same-key overlaps in {csv_path}")

    mf = mido.MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))
    cur_tick = 0
    for tick, _prio, kind, a, b in events:
        dt = max(0, tick - cur_tick)
        cur_tick = max(cur_tick, tick)
        if kind == "cc":
            tr.append(mido.Message("control_change", control=a, value=b, time=dt))
        else:
            tr.append(mido.Message(kind, note=a, velocity=b, time=dt))
    tr.append(mido.MetaMessage("end_of_track", time=int(TICKS_PER_SEC)))
    dst_midi.parent.mkdir(parents=True, exist_ok=True)
    mf.save(str(dst_midi))
    return {
        "max_t": max_t,
        "total_notes": total_notes,
        "overlaps_clipped": overlaps_clipped,
        "duplicates_merged": duplicates_merged,
        "overlaps_remaining": overlaps_remaining,
    }


def deterministic_clip_seed(rel_path: str, global_seed: int) -> int:
    digest = hashlib.sha256(f"{global_seed}:{rel_path}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


WeightLike = Union[int, float, Fraction, str]


def _coerce_exact_weight(raw_w: Any, label: str) -> Fraction:
    """Convert an int, finite float, Fraction, or numeric string to exact non-negative Fraction."""
    if isinstance(raw_w, bool):
        raise ValueError(f"Weight for {label!r} must be numeric, got {raw_w!r}")
    if isinstance(raw_w, Fraction):
        frac = raw_w
    elif isinstance(raw_w, int):
        frac = Fraction(raw_w)
    elif isinstance(raw_w, float):
        if not math.isfinite(raw_w):
            raise ValueError(f"Weight for {label!r} must be finite and >= 0, got {raw_w!r}")
        frac = Fraction(raw_w)
    elif isinstance(raw_w, str):
        s = raw_w.strip()
        if not s:
            raise ValueError(f"Empty weight for {label!r}")
        try:
            # Parse directly with Fraction: rejects NaN/Inf literals while supporting exact decimals & >1e308
            frac = Fraction(s)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"Invalid numeric weight {raw_w!r} for {label!r}") from exc
    else:
        raise ValueError(f"Weight for {label!r} must be numeric, got {raw_w!r}")
    if frac < 0:
        raise ValueError(f"Weight for {label!r} must be finite and >= 0, got {raw_w!r}")
    return frac


def _serialize_exact_weight(w: Fraction) -> Union[int, float, str]:
    """Serialize a Fraction losslessly for JSON manifest replay."""
    if w.denominator == 1:
        return int(w.numerator)
    try:
        as_float = float(w)
        if math.isfinite(as_float) and Fraction(as_float) == w:
            return as_float
    except OverflowError:
        pass
    return f"{w.numerator}/{w.denominator}"


def validate_chain_weights(
    chains: Sequence[str],
    chain_weights: Mapping[str, WeightLike],
) -> Dict[str, Fraction]:
    """Validate wet-only relative weights against `chains` preserving exact Fraction precision."""
    if len(set(chains)) != len(chains):
        raise ValueError(f"Duplicate chain IDs in chains: {chains!r}")
    chain_set = set(chains)
    weight_keys = set(chain_weights.keys())
    if weight_keys != chain_set:
        missing = sorted(chain_set - weight_keys)
        extra = sorted(weight_keys - chain_set)
        raise ValueError(
            f"chain_weights keys must exactly match selected chains "
            f"(missing={missing}, extra={extra})"
        )
    validated: Dict[str, Fraction] = {}
    frac_total = Fraction(0)
    for cid in chains:
        frac = _coerce_exact_weight(chain_weights[cid], cid)
        validated[cid] = frac
        frac_total += frac
    if frac_total <= 0:
        raise ValueError("Sum of chain_weights must be > 0")
    return validated


def parse_chain_weights_arg(raw: str, chains: Sequence[str]) -> Dict[str, Fraction]:
    """Parse `--chain-weights 'id=18,id=9,...'` into exact validated relative wet weights."""
    parsed: Dict[str, Fraction] = {}
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--chain-weights must be non-empty")
    for part in parts:
        if "=" not in part:
            raise ValueError(f"Invalid --chain-weights entry {part!r}; expected 'chain_id=weight'")
        cid, raw_val = part.split("=", 1)
        cid = cid.strip()
        raw_val = raw_val.strip()
        if cid in parsed:
            raise ValueError(f"Duplicate chain ID {cid!r} in --chain-weights")
        parsed[cid] = _coerce_exact_weight(raw_val, cid)
    return validate_chain_weights(chains, parsed)


def _largest_remainder_quotas(total: int, weights: Sequence[WeightLike]) -> List[int]:
    """Apportion integer `total` across `weights` via exact rational largest-remainder rounding."""
    n = len(weights)
    if total <= 0 or n == 0:
        return [0] * n
    fracs = [_coerce_exact_weight(w, f"index_{i}") for i, w in enumerate(weights)]
    w_sum = sum(fracs, Fraction(0))
    if w_sum <= 0:
        raise ValueError("Weights must have positive sum")

    floors: List[int] = []
    remainders: List[Fraction] = []
    for f in fracs:
        exact = (f * total) / w_sum
        fl = exact.numerator // exact.denominator
        floors.append(fl)
        remainders.append(exact - fl)
    rem = total - sum(floors)
    order = sorted(range(n), key=lambda i: (-remainders[i], i))
    for i in order[:rem]:
        floors[i] += 1
    if sum(floors) != total:
        raise RuntimeError(f"Largest-remainder quota sum {sum(floors)} != requested total {total}")
    return floors


def _controlled_rounding_matrix(
    row_totals: Sequence[int],
    col_totals: Sequence[int],
) -> List[List[int]]:
    """Deterministic exact-integer controlled rounding of E[g, j] = row[g] * col[j] / N.

    Uses exact integer `divmod(row[g] * col[j], total)` and min-cost max-flow (SPFA) with
    arbitrary-precision integer costs over edges with positive remainder, guaranteeing:
      - `sum_j M[g, j] == row_totals[g]` for all rows `g`,
      - `sum_g M[g, j] == col_totals[j]` for all cols `j`,
      - `floor(E[g, j]) <= M[g, j] <= ceil(E[g, j])` for every cell `(g, j)`.
    """
    n_rows = len(row_totals)
    n_cols = len(col_totals)
    rows_int = [int(r) for r in row_totals]
    cols_int = [int(c) for c in col_totals]
    total = sum(rows_int)
    if total != sum(cols_int):
        raise ValueError(f"Row total ({total}) != col total ({sum(cols_int)})")
    if any(r < 0 for r in rows_int) or any(c < 0 for c in cols_int):
        raise ValueError("Row and column totals must be non-negative")
    if n_rows == 0 or n_cols == 0 or total == 0:
        return [[0] * n_cols for _ in range(n_rows)]

    mat = [[0] * n_cols for _ in range(n_rows)]
    rem_mat = [[0] * n_cols for _ in range(n_rows)]
    for g in range(n_rows):
        for j in range(n_cols):
            fl, rem = divmod(rows_int[g] * cols_int[j], total)
            mat[g][j] = fl
            rem_mat[g][j] = rem

    row_def = [rows_int[g] - sum(mat[g]) for g in range(n_rows)]
    col_def = [cols_int[j] - sum(mat[g][j] for g in range(n_rows)) for j in range(n_cols)]
    deficit = sum(row_def)
    if deficit == 0:
        return mat

    # Build min-cost max-flow graph: S=0, rows=1..R, cols=R+1..R+C, T=R+C+1
    s_node = 0
    t_node = n_rows + n_cols + 1
    n_nodes = t_node + 1
    tie_scale = n_rows * n_cols + 1
    # Edge representation: [to, rev_idx, cap, int_cost]
    graph: List[List[List[int]]] = [[] for _ in range(n_nodes)]

    def _add_edge(u: int, v: int, cap: int, cost: int) -> int:
        fwd_idx = len(graph[u])
        rev_idx = len(graph[v])
        graph[u].append([v, rev_idx, cap, cost])
        graph[v].append([u, fwd_idx, 0, -cost])
        return fwd_idx

    for g, d in enumerate(row_def):
        if d > 0:
            _add_edge(s_node, 1 + g, d, 0)
    for j, d in enumerate(col_def):
        if d > 0:
            _add_edge(1 + n_rows + j, t_node, d, 0)

    cell_edges: List[Tuple[int, int, int]] = []
    for g in range(n_rows):
        if row_def[g] <= 0:
            continue
        for j in range(n_cols):
            if col_def[j] <= 0:
                continue
            rem = rem_mat[g][j]
            if rem > 0:
                # Exact integer cost: prefer larger remainder `rem`, deterministic tie-break on (g, j)
                cost = (total - rem) * tie_scale + (g * n_cols + j)
                e_idx = _add_edge(1 + g, 1 + n_rows + j, 1, cost)
                cell_edges.append((g, j, e_idx))

    flow = 0
    while flow < deficit:
        dist: List[Optional[int]] = [None] * n_nodes
        in_queue = [False] * n_nodes
        parent_node = [-1] * n_nodes
        parent_edge = [-1] * n_nodes
        dist[s_node] = 0
        q: collections.deque[int] = collections.deque([s_node])
        in_queue[s_node] = True
        while q:
            u = q.popleft()
            in_queue[u] = False
            du = dist[u]
            assert du is not None
            for ei, (v, _rev, cap, cost) in enumerate(graph[u]):
                if cap > 0:
                    cand = du + cost
                    dv = dist[v]
                    if dv is None or cand < dv:
                        dist[v] = cand
                        parent_node[v] = u
                        parent_edge[v] = ei
                        if not in_queue[v]:
                            q.append(v)
                            in_queue[v] = True
        if parent_node[t_node] == -1:
            raise RuntimeError("Controlled rounding network failed to route full deficit")
        v = t_node
        while v != s_node:
            u = parent_node[v]
            ei = parent_edge[v]
            rev = graph[u][ei][1]
            graph[u][ei][2] -= 1
            graph[v][rev][2] += 1
            v = u
        flow += 1

    for g, j, e_idx in cell_edges:
        if graph[1 + g][e_idx][2] == 0:
            mat[g][j] += 1
    return mat


def assign_wet_chains(
    clip_rels: Sequence[Path],
    *,
    wet_fraction: float,
    chains: Sequence[str],
    seed: int = 42,
    chain_weights: Optional[Mapping[str, WeightLike]] = None,
) -> Dict[str, Tuple[str, Optional[str], int]]:
    """Deterministically assign a stratified `wet_fraction` of clips to `(chain_id, style, seed)`.

    - When `chain_weights` is None, preserves the exact legacy unweighted assignment algorithm
      (equal chain balance + per-group `pop_stage_bus/v1.1` style stratification).
    - When `chain_weights` is provided, computes exact global per-chain integer quotas via largest
      remainder and distributes them across source strata via controlled rounding with fixed row
      and column totals so rare chains are never systematically rounded to zero in small strata.
    """
    if not (0.0 <= wet_fraction <= 1.0):
        raise ValueError(f"wet_fraction must be in [0, 1], got {wet_fraction}")
    if wet_fraction == 0.0 or not clip_rels:
        return {}
    if not chains:
        raise ValueError("chains must be non-empty when wet_fraction > 0")
    for c in chains:
        if c not in fx.VALID_CHAINS:
            raise ValueError(f"Unknown chain {c!r}; expected one of {fx.VALID_CHAINS}")

    by_group: Dict[str, List[str]] = collections.defaultdict(list)
    for rel in clip_rels:
        posix = rel.as_posix()
        group = rel.parts[0] if len(rel.parts) > 1 else ""
        by_group[group].append(posix)

    if chain_weights is None:
        selected: List[Tuple[str, str]] = []
        for group in sorted(by_group.keys()):
            items = sorted(by_group[group], key=lambda p: deterministic_clip_seed(p, seed))
            n_wet = int(round(len(items) * wet_fraction))
            for posix in items[:n_wet]:
                selected.append((group, posix))

        selected.sort(key=lambda pair: (deterministic_clip_seed(pair[1], seed + 1), pair[1]))

        assignments: Dict[str, Tuple[str, Optional[str], int]] = {}
        pop_style_counter: Dict[str, int] = collections.defaultdict(int)
        for idx, (group, posix) in enumerate(selected):
            chain_id = chains[idx % len(chains)]
            style: Optional[str] = None
            if chain_id == "pop_stage_bus/v1.1":
                style_idx = pop_style_counter[group] % len(fx.VALID_POP_STAGE_STYLES)
                style = fx.VALID_POP_STAGE_STYLES[style_idx]
                pop_style_counter[group] += 1
            clip_seed = deterministic_clip_seed(f"{chain_id}:{style}:{posix}", seed)
            assignments[posix] = (chain_id, style, clip_seed)
        return assignments

    validated_weights = validate_chain_weights(chains, chain_weights)
    groups = sorted(by_group.keys())
    group_sizes = [len(by_group[g]) for g in groups]
    total_clips = sum(group_sizes)
    total_wet = int(round(total_clips * wet_fraction))
    if total_wet <= 0:
        return {}

    row_totals = _largest_remainder_quotas(total_wet, group_sizes)
    col_totals = _largest_remainder_quotas(
        total_wet, [validated_weights[cid] for cid in chains]
    )
    alloc_mat = _controlled_rounding_matrix(row_totals, col_totals)

    assignments = {}
    pop_style_counter = collections.defaultdict(int)
    for g_idx, group in enumerate(groups):
        n_wet_g = row_totals[g_idx]
        if n_wet_g <= 0:
            continue
        shuffled_items = sorted(
            by_group[group], key=lambda p: (deterministic_clip_seed(p, seed), p)
        )
        chosen_clips = shuffled_items[:n_wet_g]
        group_chain_slots: List[str] = []
        for c_idx, cid in enumerate(chains):
            group_chain_slots.extend([cid] * alloc_mat[g_idx][c_idx])
        # Deterministically interleave chain slots within the stratum before pairing with shuffled clips
        slot_order = sorted(
            range(len(group_chain_slots)),
            key=lambda i: (deterministic_clip_seed(f"slot:{group}:{i}:{group_chain_slots[i]}", seed + 1), i),
        )
        for clip_posix, slot_i in zip(chosen_clips, slot_order):
            chain_id = group_chain_slots[slot_i]
            style = None
            if chain_id == "pop_stage_bus/v1.1":
                style_idx = pop_style_counter[group] % len(fx.VALID_POP_STAGE_STYLES)
                style = fx.VALID_POP_STAGE_STYLES[style_idx]
                pop_style_counter[group] += 1
            clip_seed = deterministic_clip_seed(f"{chain_id}:{style}:{clip_posix}", seed)
            assignments[clip_posix] = (chain_id, style, clip_seed)
    return assignments


def provenance_matches(out_dir: Path, expected: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return stored provenance if output FLAC, labels, and `.provenance.json` match `expected`."""
    out_flac = out_dir / "performance.flac"
    out_csv = out_dir / "performance.csv"
    out_ped = out_dir / PEDAL_CSV_NAME
    prov_path = out_dir / ".provenance.json"
    if not (out_flac.exists() and out_csv.exists() and prov_path.exists()):
        return None
    if expected.get("src_pedal_sha256") is not None and not out_ped.exists():
        return None
    if expected.get("src_pedal_sha256") is None and out_ped.exists():
        return None
    try:
        stored = json.loads(prov_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    check_keys = (
        "builder_version",
        "fx_recipe_version",
        "fx_implementation_revision",
        "mode",
        "chain_id",
        "style",
        "seed",
        "src_rel",
        "src_audio_sha256",
        "src_csv_sha256",
        "src_pedal_sha256",
        "emu_bin_sha256",
        "preset_sha256",
        "orig_samples_16k",
    )
    for k in check_keys:
        if stored.get(k) != expected.get(k):
            return None
    if stored.get("metrics_16k", {}).get("peak", 0.0) <= QUIET_PEAK_THRESHOLD:
        return None
    return stored


def _atomic_copy_file(src: Path, dst: Path) -> None:
    """Copy `src` to `dst` atomically without following a destination symlink."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=dst.suffix, dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copyfile(str(src), str(tmp_path))
        os.replace(str(tmp_path), str(dst))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_flac(path: Path, audio_ch_first: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".flac", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        sf.write(str(tmp_path), audio_ch_first.T, sr, subtype="PCM_24")
        os.replace(str(tmp_path), str(path))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(str(tmp_path), str(path))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _publish_clip_atomically(
    src_dir: Path,
    dst_dir: Path,
    out_16k: np.ndarray,
    provenance: Dict[str, Any],
) -> None:
    """Stage the entire clip bundle (audio + labels + provenance) and swap it in as a unit.

    If any write or label copy fails during staging, the staging directory is cleaned up and
    any existing `dst_dir` remains completely untouched (never mixing new audio with old labels).
    """
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=".stage_", dir=str(dst_dir.parent)))
    old_backup: Optional[Path] = None
    try:
        out_arr = np.asarray(out_16k, dtype=np.float32)
        if out_arr.ndim != 2 or out_arr.shape[0] != 2 or out_arr.shape[1] == 0:
            raise ValueError(
                f"Expected non-empty stereo (2, N) audio for publication to {dst_dir}, got shape={out_arr.shape}"
            )
        staged_flac = stage_dir / "performance.flac"
        _atomic_write_flac(staged_flac, out_arr, fx.SR_OUT)
        # Verify post-FLAC quantization integrity (independent stereo check, waveform match, bounds)
        dec_audio, dec_sr = sf.read(str(staged_flac), dtype="float32", always_2d=True)
        expected_audio = out_arr.T
        if dec_sr != fx.SR_OUT or dec_audio.ndim != 2 or dec_audio.shape != (out_arr.shape[1], 2):
            raise ValueError(
                f"Post-FLAC verification shape/sr mismatch for {dst_dir}: "
                f"got shape={dec_audio.shape}, sr={dec_sr}, expected {(out_arr.shape[1], 2)} @ {fx.SR_OUT}"
            )
        if not bool(np.all(np.isfinite(dec_audio))):
            raise ValueError(f"Post-FLAC audio contains non-finite values for {dst_dir}")
        max_err = float(np.max(np.abs(dec_audio - expected_audio))) if dec_audio.size > 0 else 0.0
        if max_err > 1e-5:
            raise ValueError(
                f"Post-FLAC waveform mismatch for {dst_dir}: max_abs_err={max_err:.6e} (> 1e-5 PCM-24 tol)"
            )
        dec_peak = float(np.max(np.abs(dec_audio))) if dec_audio.size > 0 else 0.0
        if dec_peak <= QUIET_PEAK_THRESHOLD or dec_peak > 0.94 + 1e-5:
            raise ValueError(
                f"Post-FLAC peak out of bounds ({dec_peak:.6f}) for {dst_dir}; "
                f"expected ({QUIET_PEAK_THRESHOLD}, 0.94001]"
            )
        _atomic_copy_file(src_dir / "performance.csv", stage_dir / "performance.csv")
        src_ped = src_dir / PEDAL_CSV_NAME
        if src_ped.exists():
            _atomic_copy_file(src_ped, stage_dir / PEDAL_CSV_NAME)
        _atomic_write_json(stage_dir / ".provenance.json", provenance)

        if dst_dir.is_symlink() or dst_dir.exists():
            # Swap via sibling backup path so an install error rolls back without losing dst_dir
            backup_candidate = Path(
                tempfile.mktemp(prefix=".old_", dir=str(dst_dir.parent))
            )
            os.replace(str(dst_dir), str(backup_candidate))
            old_backup = backup_candidate
            try:
                os.replace(str(stage_dir), str(dst_dir))
            except Exception:
                try:
                    os.replace(str(old_backup), str(dst_dir))
                    old_backup = None
                except Exception:
                    # Keep old_backup intact on disk if rollback itself fails
                    old_backup = None
                raise
        else:
            os.replace(str(stage_dir), str(dst_dir))
    except Exception:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    finally:
        if old_backup is not None and (old_backup.is_symlink() or old_backup.exists()):
            if old_backup.is_symlink() or old_backup.is_file():
                old_backup.unlink(missing_ok=True)
            else:
                shutil.rmtree(old_backup, ignore_errors=True)


def _prune_stale_output_clips(
    output_root: Path,
    expected_rels: set[str],
    source_root: Path,
) -> int:
    """Remove previously published clip directories under `output_root` no longer in `expected_rels`."""
    expected_ancestors: set[str] = set()
    for rel_posix in expected_rels:
        parts = Path(rel_posix).parts
        for i in range(1, len(parts)):
            expected_ancestors.add(Path(*parts[:i]).as_posix())

    removed = 0
    stale_dirs: List[Path] = []
    stale_files_in_ancestors: List[Path] = []
    clip_artifact_names = (*AUDIO_FILENAMES, "performance.csv", PEDAL_CSV_NAME, ".provenance.json")

    for root, dirs, files in os.walk(output_root, followlinks=False):
        root_path = Path(root)
        kept_dirs: List[str] = []
        for d in sorted(dirs):
            if d.startswith("."):
                continue
            cand = root_path / d
            if cand.is_symlink():
                rel_posix = cand.relative_to(output_root).as_posix()
                if rel_posix not in expected_rels:
                    stale_dirs.append(cand)
            else:
                kept_dirs.append(d)
        dirs[:] = kept_dirs

        file_set = set(files)
        if root_path != output_root and (
            "performance.csv" in file_set
            or ".provenance.json" in file_set
            or any(name in file_set for name in AUDIO_FILENAMES)
        ):
            rel_posix = root_path.relative_to(output_root).as_posix()
            if rel_posix not in expected_rels:
                if rel_posix in expected_ancestors:
                    # Directory now hosts active child clips; remove only stray parent clip files
                    for fname in clip_artifact_names:
                        fpath = root_path / fname
                        if fpath.is_symlink() or fpath.exists():
                            stale_files_in_ancestors.append(fpath)
                else:
                    stale_dirs.append(root_path)
                    dirs[:] = []

    for fpath in stale_files_in_ancestors:
        fpath.unlink(missing_ok=True)
        removed += 1

    for stale in stale_dirs:
        if stale.is_symlink():
            stale.unlink()
            removed += 1
        elif stale.exists():
            resolved = stale.resolve()
            try:
                resolved.relative_to(output_root)
            except ValueError:
                continue
            if resolved == source_root or source_root in resolved.parents or resolved in source_root.parents:
                continue
            shutil.rmtree(stale)
            removed += 1
        parent = stale.parent
        while parent != output_root:
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent
    return removed


def _read_stereo_float64(audio_path: Path) -> Tuple[np.ndarray, int]:
    data, sr = sf.read(str(audio_path), dtype="float64", always_2d=True)
    if data.shape[1] == 1:
        stereo = np.stack([data[:, 0], data[:, 0]], axis=0)
    else:
        stereo = data[:, :2].T.copy()
    return stereo, int(sr)


def _process_one_clip(task: Dict[str, Any]) -> Dict[str, Any]:
    src_dir = Path(task["src_dir"])
    dst_dir = Path(task["dst_dir"])
    src_rel = str(task["src_rel"])
    chain_id: Optional[str] = task["chain_id"]
    style: Optional[str] = task["style"]
    clip_seed: int = int(task["seed"])
    emu_bin: Optional[Path] = Path(task["emu_bin"]) if task["emu_bin"] else None
    emu_bin_sha: Optional[str] = task["emu_bin_sha"]
    preset_path: Optional[Path] = Path(task["preset_path"]) if task["preset_path"] else None
    preset_sha: Optional[str] = task["preset_sha"]

    src_audio = find_clip_audio(src_dir)
    if src_audio is None:
        raise FileNotFoundError(f"No performance audio found in {src_dir}")
    src_csv = src_dir / "performance.csv"
    src_ped = src_dir / PEDAL_CSV_NAME
    info = sf.info(str(src_audio))
    orig_dur_sec = float(info.frames) / float(info.samplerate)
    orig_samples_16k = int(round(orig_dur_sec * fx.SR_OUT))

    # Dry clip path: symlink zero-copy unless peak <= QUIET_PEAK_THRESHOLD
    if chain_id is None:
        stereo, sr = _read_stereo_float64(src_audio)
        peak = float(np.max(np.abs(stereo))) if stereo.size > 0 else 0.0
        if peak > QUIET_PEAK_THRESHOLD:
            if dst_dir.is_symlink() or dst_dir.is_file():
                dst_dir.unlink()
            elif dst_dir.exists():
                shutil.rmtree(dst_dir)
            dst_dir.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(src_dir.resolve(), dst_dir)
            return {
                "src_rel": src_rel,
                "kind": "dry_symlink",
                "peak": peak,
                "windows_16k": eligible_windows_16k(orig_samples_16k),
            }

        expected_prov = {
            "builder_version": BUILDER_VERSION,
            "fx_recipe_version": fx.RECIPE_VERSION,
            "fx_implementation_revision": fx.IMPLEMENTATION_REVISION,
            "mode": "dry_normalized",
            "chain_id": None,
            "style": None,
            "seed": clip_seed,
            "src_rel": src_rel,
            "src_audio_sha256": sha256_file(src_audio),
            "src_csv_sha256": sha256_file(src_csv),
            "src_pedal_sha256": sha256_file(src_ped) if src_ped.exists() else None,
            "emu_bin_sha256": None,
            "preset_sha256": None,
            "orig_samples_16k": orig_samples_16k,
        }
        existing = provenance_matches(dst_dir, expected_prov)
        if existing is not None:
            return {
                "src_rel": src_rel,
                "kind": "dry_normalized_cached",
                "peak": float(existing["metrics_16k"]["peak"]),
                "windows_16k": eligible_windows_16k(orig_samples_16k),
            }
        stereo_16k = fx.resample_to_sr(stereo, sr, fx.SR_OUT)
        if peak <= MIN_SOURCE_ACTIVITY_PEAK or fx.active_rms(stereo, sr=sr) <= MIN_SOURCE_ACTIVITY_RMS:
            raise ValueError(
                f"Clip '{src_rel}' remained below quiet threshold ({QUIET_PEAK_THRESHOLD}) / "
                f"activity floor (peak={peak:.6e}); refusing to publish silent/noise-floor clip."
            )
        out_16k, out_gain, metrics_16k = fx.finalize_16k_audio(stereo_16k)
        if float(metrics_16k["peak"]) <= QUIET_PEAK_THRESHOLD:
            raise ValueError(
                f"Clip '{src_rel}' remained below quiet threshold ({QUIET_PEAK_THRESHOLD}) "
                f"after normalization (peak={metrics_16k['peak']:.6f}); refusing to publish silent clip."
            )
        expected_prov.update(out_gain_16k=out_gain, metrics_16k=metrics_16k)
        _publish_clip_atomically(src_dir, dst_dir, out_16k, expected_prov)
        return {
            "src_rel": src_rel,
            "kind": "dry_normalized",
            "peak": float(metrics_16k["peak"]),
            "windows_16k": eligible_windows_16k(out_16k.shape[1]),
        }

    # Wet clip path
    mode = "rerender_48k_fx" if (emu_bin is not None and preset_path is not None) else "direct_fx"
    expected_prov = {
        "builder_version": BUILDER_VERSION,
        "fx_recipe_version": fx.chain_recipe_version(chain_id),
        "fx_implementation_revision": fx.IMPLEMENTATION_REVISION,
        "mode": mode,
        "chain_id": chain_id,
        "style": style,
        "seed": clip_seed,
        "src_rel": src_rel,
        "src_audio_sha256": None if mode == "rerender_48k_fx" else sha256_file(src_audio),
        "src_csv_sha256": sha256_file(src_csv),
        "src_pedal_sha256": sha256_file(src_ped) if src_ped.exists() else None,
        "emu_bin_sha256": emu_bin_sha if mode == "rerender_48k_fx" else None,
        "preset_sha256": preset_sha if mode == "rerender_48k_fx" else None,
        "orig_samples_16k": orig_samples_16k,
    }
    existing = provenance_matches(dst_dir, expected_prov)
    if existing is not None:
        return {
            "src_rel": src_rel,
            "kind": "wet_cached",
            "chain_id": chain_id,
            "style": style,
            "peak": float(existing["metrics_16k"]["peak"]),
            "windows_16k": eligible_windows_16k(orig_samples_16k),
        }

    if mode == "rerender_48k_fx":
        assert emu_bin is not None and preset_path is not None
        with tempfile.TemporaryDirectory(prefix="fx_rerender_") as tmpdir:
            tmp_midi = Path(tmpdir) / "input.mid"
            tmp_wav = Path(tmpdir) / "dry_48k.wav"
            csv_to_midi(
                src_csv,
                src_ped if src_ped.exists() else None,
                tmp_midi,
                lead_in_sec=LEAD_IN_SEC,
            )
            render_dur = LEAD_IN_SEC + orig_dur_sec + POST_ROLL_SEC
            cmd = [
                str(emu_bin),
                "render",
                str(tmp_wav),
                str(tmp_midi),
                "--preset", str(preset_path),
                "--duration", f"{render_dur:.4f}",
            ]
            try:
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            except subprocess.CalledProcessError as exc:
                err_text = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"piano-emulator render failed for '{src_rel}' (exit {exc.returncode}): {err_text}"
                ) from exc
            dry_48k, sr_read = _read_stereo_float64(tmp_wav)
            if sr_read != fx.SR_WORK:
                dry_48k = fx.resample_to_sr(dry_48k, sr_read, fx.SR_WORK).astype(np.float64)
    else:
        stereo, sr_read = _read_stereo_float64(src_audio)
        src_peak = float(np.max(np.abs(stereo))) if stereo.size > 0 else 0.0
        src_act_rms = fx.active_rms(stereo, sr=sr_read)
        if src_peak <= MIN_SOURCE_ACTIVITY_PEAK or src_act_rms <= MIN_SOURCE_ACTIVITY_RMS:
            raise ValueError(
                f"Wet clip '{src_rel}' ({chain_id}) native source audio below activity floor "
                f"(peak={src_peak:.6e}, active_rms={src_act_rms:.6e}); refusing to publish silent/noise-floor clip."
            )
        content_48k = fx.resample_to_sr(stereo, sr_read, fx.SR_WORK).astype(np.float64)
        n_lead = int(round(LEAD_IN_SEC * fx.SR_WORK))
        n_post = int(round(POST_ROLL_SEC * fx.SR_WORK))
        dry_48k = np.pad(content_48k, ((0, 0), (n_lead, n_post)))

    s0 = int(round(LEAD_IN_SEC * fx.SR_WORK))
    s1 = min(dry_48k.shape[1], s0 + int(round(orig_dur_sec * fx.SR_WORK)))
    dry_content = dry_48k[:, s0:s1]
    dry_peak = float(np.max(np.abs(dry_content))) if dry_content.size > 0 else 0.0
    dry_act_rms = fx.active_rms(dry_content, sr=fx.SR_WORK)
    if dry_peak <= MIN_SOURCE_ACTIVITY_PEAK or dry_act_rms <= MIN_SOURCE_ACTIVITY_RMS:
        raise ValueError(
            f"Wet clip '{src_rel}' ({chain_id}) source audio below activity floor "
            f"(peak={dry_peak:.6e}, active_rms={dry_act_rms:.6e}); refusing to publish silent/noise-floor clip."
        )
    try:
        wet_48k, chain_params = fx.apply_chain(
            dry_48k,
            chain_id,
            seed=clip_seed,
            style=style,
            content_slice=(s0, s1),
        )
    except Exception as exc:
        raise RuntimeError(f"FX chain '{chain_id}' failed for '{src_rel}': {exc}") from exc

    wet_16k = fx.resample_and_trim_to_16k(
        wet_48k,
        LEAD_IN_SEC,
        orig_dur_sec,
        orig_samples_16k=orig_samples_16k,
    )
    out_16k, out_gain, metrics_16k = fx.finalize_16k_audio(wet_16k)
    if float(metrics_16k["peak"]) <= QUIET_PEAK_THRESHOLD:
        raise ValueError(
            f"Wet clip '{src_rel}' ({chain_id}) remained below quiet threshold "
            f"({QUIET_PEAK_THRESHOLD}) after normalization (peak={metrics_16k['peak']:.6f})."
        )

    expected_prov.update(
        chain_params=chain_params,
        out_gain_16k=out_gain,
        metrics_16k=metrics_16k,
    )
    _publish_clip_atomically(src_dir, dst_dir, out_16k, expected_prov)
    return {
        "src_rel": src_rel,
        "kind": "wet_rendered",
        "chain_id": chain_id,
        "style": style,
        "peak": float(metrics_16k["peak"]),
        "windows_16k": eligible_windows_16k(out_16k.shape[1]),
    }


def build_fx_pool(
    source_dir: Path,
    output_dir: Path,
    *,
    wet_fraction: Optional[float] = None,
    chains: Optional[Sequence[str]] = None,
    chain_weights: Optional[Mapping[str, WeightLike]] = None,
    seed: int = 42,
    workers: int = 4,
    piano_emulator_bin: Optional[Path] = None,
    presets_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build a paired dry + offline-FX pool under `output_dir` and write `fx_pool_manifest.json`."""
    if int(workers) < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if chains is None:
        resolved_chains: Tuple[str, ...] = fx.V2_DEFAULT_CHAINS
        resolved_weights: Optional[Dict[str, Fraction]] = (
            validate_chain_weights(resolved_chains, chain_weights)
            if chain_weights is not None
            else validate_chain_weights(resolved_chains, fx.V2_DEFAULT_WET_WEIGHTS)
        )
        resolved_wet_fraction = (
            fx.V2_DEFAULT_WET_FRACTION if wet_fraction is None else float(wet_fraction)
        )
    else:
        resolved_chains = tuple(chains)
        resolved_weights = (
            validate_chain_weights(resolved_chains, chain_weights)
            if chain_weights is not None
            else None
        )
        resolved_wet_fraction = 0.20 if wet_fraction is None else float(wet_fraction)

    source_root = source_dir.resolve()
    output_root = output_dir.resolve()
    if (
        output_root == source_root
        or source_root in output_root.parents
        or output_root in source_root.parents
    ):
        raise ValueError(
            f"output_dir ({output_root}) and source_dir ({source_root}) must not overlap"
        )
    if (piano_emulator_bin is None) != (presets_dir is None):
        raise ValueError("Specify both --piano-emulator-bin and --presets-dir, or neither.")

    clip_rels = discover_clips(source_root)
    if not clip_rels:
        raise ValueError(f"No clips (performance.flac/wav + performance.csv) found under {source_root}")

    wet_map = assign_wet_chains(
        clip_rels,
        wet_fraction=resolved_wet_fraction,
        chains=resolved_chains,
        seed=seed,
        chain_weights=resolved_weights,
    )

    emu_bin_resolved: Optional[Path] = None
    emu_bin_sha: Optional[str] = None
    preset_shas: Dict[str, Tuple[Path, str]] = {}
    if presets_dir is not None and piano_emulator_bin is not None:
        emu_bin_resolved = piano_emulator_bin.resolve()
        emu_bin_sha = sha256_file(emu_bin_resolved)
        for p in sorted(presets_dir.glob("*.toml")):
            preset_shas[p.stem] = (p.resolve(), sha256_file(p))

    output_root.mkdir(parents=True, exist_ok=True)
    # Validate ALL source clips, source file targets, and destination paths before mutating anything
    tasks: List[Dict[str, Any]] = []
    for rel in clip_rels:
        src_clip_dir = source_root / rel
        src_clip_real = src_clip_dir.resolve()
        dst_dir = _assert_safe_output_path(output_root, rel, source_root, src_clip_real)
        for fname in (*AUDIO_FILENAMES, "performance.csv", PEDAL_CSV_NAME):
            fpath = src_clip_dir / fname
            if fpath.exists() or fpath.is_symlink():
                freal = fpath.resolve()
                if freal == output_root or output_root in freal.parents:
                    raise ValueError(
                        f"Refusing to build: source file '{rel / fname}' resolves to {freal}, "
                        f"which lies inside output_dir {output_root}"
                    )
        posix = rel.as_posix()
        chain_id, style, clip_seed = wet_map.get(posix, (None, None, deterministic_clip_seed(posix, seed)))
        preset_path_str: Optional[str] = None
        preset_sha: Optional[str] = None
        if chain_id is not None and presets_dir is not None:
            preset_name = rel.parts[0] if len(rel.parts) > 1 else ""
            if preset_name not in preset_shas:
                raise FileNotFoundError(
                    f"No matching preset '{preset_name}.toml' in {presets_dir} for clip '{posix}'"
                )
            pp, psha = preset_shas[preset_name]
            preset_path_str = str(pp)
            preset_sha = psha
        tasks.append(
            {
                "src_dir": str(source_root / rel),
                "dst_dir": str(dst_dir),
                "src_rel": posix,
                "chain_id": chain_id,
                "style": style,
                "seed": clip_seed,
                "emu_bin": str(emu_bin_resolved) if emu_bin_resolved else None,
                "emu_bin_sha": emu_bin_sha,
                "preset_path": preset_path_str,
                "preset_sha": preset_sha,
            }
        )

    manifest_path = output_root / "fx_pool_manifest.json"
    if manifest_path.is_symlink() or manifest_path.exists():
        manifest_path.unlink()

    results: List[Dict[str, Any]] = []
    max_workers = int(workers)
    if max_workers == 1:
        for t in tasks:
            results.append(_process_one_clip(t))
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futs = [executor.submit(_process_one_clip, t) for t in tasks]
            try:
                for fut in as_completed(futs):
                    results.append(fut.result())
            except Exception:
                for pending in futs:
                    pending.cancel()
                raise

    expected_rel_set = {rel.as_posix() for rel in clip_rels}
    stale_removed = _prune_stale_output_clips(output_root, expected_rel_set, source_root)

    kind_counts = collections.Counter(r["kind"] for r in results)
    chain_counts = collections.Counter(r.get("chain_id") for r in results if r.get("chain_id"))
    style_counts = collections.Counter(r.get("style") for r in results if r.get("style"))
    total_windows = sum(int(r["windows_16k"]) for r in results)
    wet_windows = sum(int(r["windows_16k"]) for r in results if r.get("chain_id"))
    chain_windows: Dict[str, int] = collections.defaultdict(int)
    for r in results:
        cid = r.get("chain_id")
        if cid:
            chain_windows[str(cid)] += int(r["windows_16k"])
    quiet_clips = sum(1 for r in results if float(r["peak"]) <= QUIET_PEAK_THRESHOLD)

    manifest = {
        "builder_version": BUILDER_VERSION,
        "fx_recipe_version": fx.RECIPE_VERSION,
        "fx_implementation_revision": fx.IMPLEMENTATION_REVISION,
        "source_dir": str(source_root),
        "output_dir": str(output_root),
        "seed": int(seed),
        "wet_fraction_requested": float(resolved_wet_fraction),
        "chains_requested": list(resolved_chains),
        "chain_weights_requested": (
            {cid: _serialize_exact_weight(w) for cid, w in resolved_weights.items()}
            if resolved_weights is not None
            else None
        ),
        "total_clips": len(results),
        "wet_clips": sum(chain_counts.values()),
        "stale_clips_removed": stale_removed,
        "total_windows_16k": total_windows,
        "wet_windows_16k": wet_windows,
        "wet_window_fraction": (wet_windows / total_windows) if total_windows > 0 else 0.0,
        "quiet_clips_le_0_05": quiet_clips,
        "kind_counts": dict(sorted(kind_counts.items())),
        "chain_counts": dict(sorted(chain_counts.items())),
        "chain_windows_16k": dict(sorted(chain_windows.items())),
        "chain_window_fractions": (
            {cid: (w / total_windows) for cid, w in sorted(chain_windows.items())}
            if total_windows > 0
            else {}
        ),
        "pop_stage_style_counts": dict(sorted(style_counts.items())),
    }
    _atomic_write_json(manifest_path, manifest)
    return manifest


def _parse_chains_arg(raw: str) -> Tuple[str, Tuple[str, ...]]:
    """Return `(preset_tag, chains_tuple)` for `--chains`."""
    if raw == "v2_default":
        return "v2_default", fx.V2_DEFAULT_CHAINS
    if raw == "all_v2":
        return "all_v2", fx.V2_CHAINS
    if raw == "all5":
        return "all5", fx.LEGACY_V11_CHAINS
    if raw == "thin_amp":
        return "thin_amp", ("upright_thin_room/v1.1", "amp_cab_tremolo/v1.1")
    parts = tuple(p.strip() for p in raw.split(",") if p.strip())
    if not parts:
        raise argparse.ArgumentTypeError(
            f"--chains must be non-empty; choose 'v2_default', 'all_v2', 'all5', 'thin_amp', "
            f"or comma-separated from {fx.VALID_CHAINS}"
        )
    if len(set(parts)) != len(parts):
        raise argparse.ArgumentTypeError(f"Duplicate chain IDs in --chains: {parts!r}")
    for p in parts:
        if p not in fx.VALID_CHAINS:
            raise argparse.ArgumentTypeError(
                f"Unknown chain {p!r}; choose 'v2_default', 'all_v2', 'all5', 'thin_amp', "
                f"or comma-separated from {fx.VALID_CHAINS}"
            )
    return "explicit", parts


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build a deterministic paired dry + offline-FX synthetic piano training pool."
    )
    parser.add_argument("--source-dir", type=Path, required=True, help="Input dry clip pool directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output paired pool directory.")
    parser.add_argument(
        "--wet-fraction",
        type=float,
        default=None,
        help=(
            "Fraction of clips processed through FX chains "
            "(default: 0.42 for --chains v2_default, 0.20 for legacy/explicit sets)."
        ),
    )
    parser.add_argument(
        "--chains",
        type=_parse_chains_arg,
        default=_parse_chains_arg("v2_default"),
        help=(
            "Chain set: 'v2_default' (default, 7 weighted v2+v1.0 chains), 'all_v2', "
            "'all5' (pinned legacy v1.1), 'thin_amp', or comma-separated chain IDs."
        ),
    )
    parser.add_argument(
        "--chain-weights",
        type=str,
        default=None,
        help=(
            "Optional wet-only relative weights over selected chains as 'id=w,id=w,...' "
            "(keys must match --chains exactly; defaults to v8 weights for v2_default)."
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default: 4).")
    parser.add_argument(
        "--piano-emulator-bin",
        type=Path,
        default=None,
        help="Optional piano-emulator release binary to re-render wet clips at 48 kHz before FX.",
    )
    parser.add_argument(
        "--presets-dir",
        type=Path,
        default=None,
        help="Optional piano-emulator presets/*.toml directory (required with --piano-emulator-bin).",
    )
    args = parser.parse_args(argv)
    preset_tag, chains = args.chains
    wet_fraction = (
        fx.V2_DEFAULT_WET_FRACTION
        if (args.wet_fraction is None and preset_tag == "v2_default")
        else (0.20 if args.wet_fraction is None else float(args.wet_fraction))
    )
    if not math.isfinite(wet_fraction) or not (0.0 <= wet_fraction <= 1.0):
        parser.error("--wet-fraction must be finite and between 0.0 and 1.0.")
    if args.workers < 1:
        parser.error("--workers must be >= 1.")

    chain_weights: Optional[Dict[str, Fraction]] = None
    if args.chain_weights is not None:
        try:
            chain_weights = parse_chain_weights_arg(args.chain_weights, chains)
        except ValueError as exc:
            parser.error(str(exc))
    elif preset_tag == "v2_default":
        chain_weights = validate_chain_weights(chains, fx.V2_DEFAULT_WET_WEIGHTS)

    manifest = build_fx_pool(
        args.source_dir,
        args.output_dir,
        wet_fraction=wet_fraction,
        chains=chains,
        chain_weights=chain_weights,
        seed=args.seed,
        workers=args.workers,
        piano_emulator_bin=args.piano_emulator_bin,
        presets_dir=args.presets_dir,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
