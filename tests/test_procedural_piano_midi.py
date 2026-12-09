"""Comprehensive unit, boundary-fixture, statistical diversity, CLI, and render tests
for ``scripts/procedural_piano_midi.py``.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path
import subprocess
import sys
from typing import Dict, List

import mido
import numpy as np
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from labels import (  # noqa: E402
    MIDI_KEY_MAX,
    MIDI_KEY_MIN,
    NUM_PIANO_KEYS,
    NoteEvent,
    PedalEvent,
    SUSTAIN_PEDAL_CC,
    parse_events_csv,
    parse_midi_file,
    sustain_extend_notes,
)
import procedural_piano_midi as pm  # noqa: E402

PE_REPO = Path("/home/knielsen/.gemini/antigravity-cli/scratch/piano-emulator")
PE_BIN = PE_REPO / "target/release/piano-emulator"
PE_PRESET = PE_REPO / "presets/concert-grand-d.toml"


def _audit_raw_midi_structure(midi_path: Path, cfg: pm.ClipConfig) -> None:
    """Independently scan raw MIDI messages for overlaps, unmatched note_offs, and unclosed states."""
    mid = mido.MidiFile(str(midi_path))
    assert mid.type == 0
    assert mid.ticks_per_beat == pm.TPB
    assert len(mid.tracks) == 1

    active_keys: set[int] = set()
    cur_tick = 0
    last_cc64 = 0
    lead_ticks = pm.sec_to_tick(cfg.lead_in_sec)
    active_end_ticks = pm.sec_to_tick(cfg.lead_in_sec + cfg.active_end_sec)
    pedal_close_ticks = pm.sec_to_tick(cfg.lead_in_sec + cfg.pedal_close_sec)
    expected_total_ticks = pm.sec_to_tick(cfg.render_total_sec)

    for msg in mid.tracks[0]:
        assert msg.time >= 0
        cur_tick += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            assert MIDI_KEY_MIN <= msg.note <= MIDI_KEY_MAX
            assert 1 <= msg.velocity <= 127
            assert msg.note not in active_keys, f"Overlap on key {msg.note} at tick {cur_tick}"
            assert lead_ticks <= cur_tick <= active_end_ticks
            active_keys.add(msg.note)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            assert msg.note in active_keys, f"Unmatched note_off on key {msg.note} at tick {cur_tick}"
            assert lead_ticks <= cur_tick <= active_end_ticks
            active_keys.discard(msg.note)
        elif msg.type == "control_change" and msg.control == SUSTAIN_PEDAL_CC:
            assert 0 <= msg.value <= 127
            assert lead_ticks <= cur_tick <= pedal_close_ticks
            assert msg.value != last_cc64, f"Redundant CC64 value {msg.value} at tick {cur_tick}"
            last_cc64 = msg.value

    assert not active_keys, f"Unclosed notes at EOF: {active_keys}"
    assert last_cc64 == 0, f"Unclosed CC64 sustain at EOF: {last_cc64}"
    assert cur_tick == expected_total_ticks, f"Expected {expected_total_ticks} ticks, got {cur_tick}"


def _assert_midi_csv_exact_parity(clip: pm.GeneratedClip, clip_dir: Path, cfg: pm.ClipConfig) -> None:
    """Verify reloaded MIDI (minus lead-in) and reloaded CSVs match to < 1 us & < 1e-8."""
    paths = pm.write_clip_files(clip, clip_dir)
    _audit_raw_midi_structure(paths["midi"], cfg)

    mid_notes, mid_pedals, mid_has_ped = parse_midi_file(paths["midi"])
    csv_notes, csv_pedals, csv_has_ped = parse_events_csv(paths["csv"], paths["pedal_csv"])

    assert mid_has_ped is True
    assert csv_has_ped is True
    assert len(mid_notes) == len(csv_notes) == len(clip.gt_notes)
    assert len(mid_pedals) == len(csv_pedals) == len(clip.gt_pedals)

    for mn, cn, gn in zip(mid_notes, csv_notes, clip.gt_notes):
        assert mn.key == cn.key == gn.key
        assert 0 <= gn.key < NUM_PIANO_KEYS
        assert gn.duration_sec > 0.0
        assert abs((mn.onset_sec - cfg.lead_in_sec) - cn.onset_sec) < 1e-6
        assert abs((mn.offset_sec - cfg.lead_in_sec) - cn.offset_sec) < 1e-6
        assert abs((mn.onset_sec - cfg.lead_in_sec) - gn.onset_sec) < 1e-6
        assert abs((mn.offset_sec - cfg.lead_in_sec) - gn.offset_sec) < 1e-6
        assert abs(mn.velocity - cn.velocity) < 1e-8
        assert abs(mn.velocity - gn.velocity) < 1e-8

    for mp, cp, gp in zip(mid_pedals, csv_pedals, clip.gt_pedals):
        assert gp.duration_sec > 0.0
        assert abs((mp.onset_sec - cfg.lead_in_sec) - cp.onset_sec) < 1e-6
        assert abs((mp.offset_sec - cfg.lead_in_sec) - cp.offset_sec) < 1e-6
        assert abs((mp.onset_sec - cfg.lead_in_sec) - gp.onset_sec) < 1e-6
        assert abs((mp.offset_sec - cfg.lead_in_sec) - gp.offset_sec) < 1e-6
        assert abs(mp.value - cp.value) < 1e-8
        assert abs(mp.value - gp.value) < 1e-8

    # Sustain-extended labels computed from reloaded MIDI (minus lead-in) and reloaded CSVs
    # MUST also agree to < 1 us on every note (guards against CSV rounding crossing a pedal tick).
    mid_notes_rel = [
        NoteEvent(
            onset_sec=n.onset_sec - cfg.lead_in_sec,
            offset_sec=n.offset_sec - cfg.lead_in_sec,
            key=n.key,
            velocity=n.velocity,
        )
        for n in mid_notes
    ]
    mid_peds_rel = [
        PedalEvent(
            onset_sec=p.onset_sec - cfg.lead_in_sec,
            offset_sec=p.offset_sec - cfg.lead_in_sec,
            value=p.value,
        )
        for p in mid_pedals
    ]
    ext_mid = sustain_extend_notes(mid_notes_rel, mid_peds_rel)
    ext_csv = sustain_extend_notes(csv_notes, csv_pedals)
    assert len(ext_mid) == len(ext_csv)
    for em, ec in zip(ext_mid, ext_csv):
        assert em.key == ec.key
        assert abs(em.onset_sec - ec.onset_sec) < 1e-6
        assert abs(em.offset_sec - ec.offset_sec) < 1e-6


# ---------------------------------------------------------------------------
# 1. Config Validation & Determinism
# ---------------------------------------------------------------------------


def test_config_and_argument_validation() -> None:
    with pytest.raises(ValueError):
        pm.ClipConfig(lead_in_sec=-0.1)
    with pytest.raises(ValueError):
        pm.ClipConfig(active_end_sec=1.5)
    with pytest.raises(ValueError):
        pm.ClipConfig(lead_in_sec=0.00006, clip_dur_sec=2.0, active_end_sec=2.0, pedal_close_sec=2.0, post_roll_sec=0.0)
    with pytest.raises(ValueError):
        pm.ClipConfig(active_end_sec=29.5, pedal_close_sec=29.0)
    with pytest.raises(ValueError):
        pm.ClipConfig(pedal_close_sec=30.5, clip_dur_sec=30.0)
    with pytest.raises(ValueError):
        pm.ClipConfig(lead_in_sec=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        pm.ClipConfig(binarize_cc64=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        pm.generate_clip(seed=42, style="unknown_style")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        pm.generate_clip(seed=True, style="mix")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        pm.generate_clip(seed=42, clip_index=-1, style="mix")


@pytest.mark.parametrize("style", pm.VALID_STYLES)
def test_byte_identical_determinism(tmp_path: Path, style: str) -> None:
    c1 = pm.generate_clip(seed=1337, clip_index=3, style=style)  # type: ignore[arg-type]
    c2 = pm.generate_clip(seed=1337, clip_index=3, style=style)  # type: ignore[arg-type]
    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"
    p1 = pm.write_clip_files(c1, d1)
    p2 = pm.write_clip_files(c2, d2)

    for key in ("midi", "csv", "pedal_csv", "metadata"):
        assert p1[key].read_bytes() == p2[key].read_bytes(), f"{style} {key} not byte-identical"


def test_mix_order_independence_and_block_balance() -> None:
    # Block-stratified mix: every contiguous block of 6 clips contains all 6 styles once
    for block in range(5):
        resolved = [pm.resolve_style(99, block * 6 + j, "mix") for j in range(6)]
        assert set(resolved) == set(pm.STYLES)

    # Generating clip_index=17 directly matches generating after 0..16
    direct = pm.generate_clip(seed=99, clip_index=17, style="mix")
    for idx in range(17):
        _ = pm.generate_clip(seed=99, clip_index=idx, style="mix")
    later = pm.generate_clip(seed=99, clip_index=17, style="mix")
    assert direct.gt_notes == later.gt_notes
    assert direct.gt_pedals == later.gt_pedals
    assert direct.metadata == later.metadata


# ---------------------------------------------------------------------------
# 2. Deterministic Boundary & Repedaling Fixtures
# ---------------------------------------------------------------------------


def test_cc64_threshold_crossing_and_partial_lift_fixtures(tmp_path: Path) -> None:
    cfg = pm.ClipConfig(lead_in_sec=1.0, clip_dur_sec=6.0, active_end_sec=5.0, pedal_close_sec=5.2, post_roll_sec=1.0)
    raw_notes = [pm.RawNote(0.20, 0.80, 60, 80)]
    # Sequence: 63 (not open), 64 (opens interval 1 w/ 64/127), 100 (stays open),
    # 70 (above-threshold partial lift: stays open!), 110 (stays open),
    # 63 (closes interval 1), 64 (opens interval 2), 0 (closes interval 2)
    raw_cc64 = [
        pm.RawCC64(0.10, 63),
        pm.RawCC64(0.30, 64),
        pm.RawCC64(0.50, 100),
        pm.RawCC64(0.90, 70),
        pm.RawCC64(1.20, 110),
        pm.RawCC64(1.50, 63),
        pm.RawCC64(1.70, 64),
        pm.RawCC64(2.40, 0),
    ]
    clip = pm.canonicalize_events_to_clip(raw_notes, raw_cc64, config=cfg)
    assert len(clip.gt_pedals) == 2
    assert abs(clip.gt_pedals[0].onset_sec - 0.30) < 1e-6
    assert abs(clip.gt_pedals[0].offset_sec - 1.50) < 1e-6
    assert abs(clip.gt_pedals[0].value - 64.0 / 127.0) < 1e-8
    assert abs(clip.gt_pedals[1].onset_sec - 1.70) < 1e-6
    assert abs(clip.gt_pedals[1].offset_sec - 2.40) < 1e-6
    assert abs(clip.gt_pedals[1].value - 64.0 / 127.0) < 1e-8

    _assert_midi_csv_exact_parity(clip, tmp_path / "cont", cfg)

    # Render-only binarized copy preserves exact interval boundaries with opening value 1.0
    bin_midi = pm.binarize_midi_cc64(clip.midi)
    bin_path = tmp_path / "bin.mid"
    bin_midi.save(str(bin_path))
    _, bin_pedals, _ = parse_midi_file(bin_path)
    assert len(bin_pedals) == 2
    for bp, gp in zip(bin_pedals, clip.gt_pedals):
        assert abs((bp.onset_sec - cfg.lead_in_sec) - gp.onset_sec) < 1e-6
        assert abs((bp.offset_sec - cfg.lead_in_sec) - gp.offset_sec) < 1e-6
        assert abs(bp.value - 1.0) < 1e-8

    # Direct binarize_cc64=True config also maintains exact MIDI<->CSV parity
    cfg_bin = pm.ClipConfig(
        lead_in_sec=1.0, clip_dur_sec=6.0, active_end_sec=5.0, pedal_close_sec=5.2, post_roll_sec=1.0, binarize_cc64=True
    )
    clip_bin = pm.canonicalize_events_to_clip(raw_notes, raw_cc64, config=cfg_bin)
    _assert_midi_csv_exact_parity(clip_bin, tmp_path / "direct_bin", cfg_bin)
    assert all(abs(p.value - 1.0) < 1e-8 for p in clip_bin.gt_pedals)


def test_repeated_pitch_across_sustain_and_lift_regression_fixture(tmp_path: Path) -> None:
    """Verify raw finger-up, same-key cap under sustain, and clean non-leakage across a pedal lift."""
    cfg = pm.ClipConfig(lead_in_sec=1.0, clip_dur_sec=6.0, active_end_sec=5.0, pedal_close_sec=5.2, post_roll_sec=1.0)
    # Strike 1: [0.20, 0.35] under pedal 1 [0.15, 1.00] -> raw off 0.35, extended capped at strike 2 onset 0.60!
    # Strike 2: [0.60, 1.04] finger-up lands INSIDE pedal lift [1.00, 1.12] -> NOT caught by pedal 2 [1.12, 2.00]!
    # Strike 3: [1.10, 1.25] finger-up lands AFTER pedal 2 down 1.12 -> caught and extended to 2.00!
    raw_notes = [
        pm.RawNote(0.20, 0.35, 64, 82),
        pm.RawNote(0.60, 1.04, 64, 78),
        pm.RawNote(1.10, 1.25, 64, 40),
    ]
    raw_cc64 = [
        pm.RawCC64(0.15, 110),
        pm.RawCC64(1.00, 20),
        pm.RawCC64(1.12, 115),
        pm.RawCC64(2.00, 0),
    ]
    clip = pm.canonicalize_events_to_clip(raw_notes, raw_cc64, config=cfg)
    _assert_midi_csv_exact_parity(clip, tmp_path / "repedal_fixture", cfg)

    raw = clip.gt_notes
    ext = sustain_extend_notes(raw, clip.gt_pedals)
    assert len(raw) == 3 and len(ext) == 3

    # Raw finger-up durations preserved verbatim in performance.csv
    assert abs(raw[0].offset_sec - 0.35) < 1e-4
    assert abs(raw[1].offset_sec - 1.04) < 1e-4
    assert abs(raw[2].offset_sec - 1.25) < 1e-4

    # Sustain-extended offsets:
    # Note 0 capped at Note 1 onset (0.60)
    assert abs(ext[0].offset_sec - 0.60) < 1e-4
    # Note 1 released inside lift [1.00, 1.12] -> NOT extended into pedal 2!
    assert abs(ext[1].offset_sec - 1.04) < 1e-4
    # Note 2 released inside pedal 2 -> extended to 2.00!
    assert abs(ext[2].offset_sec - 2.00) < 1e-4


def test_overlap_repair_and_out_of_range_filtering(tmp_path: Path) -> None:
    cfg = pm.ClipConfig(lead_in_sec=0.5, clip_dur_sec=5.0, active_end_sec=4.0, pedal_close_sec=4.2, post_roll_sec=0.5)
    raw_notes = [
        pm.RawNote(0.10, 0.90, 60, 70),
        pm.RawNote(0.40, 0.80, 60, 90),  # overlaps first note on key 60
        pm.RawNote(0.20, 0.50, 20, 80),  # below A0 -> dropped
        pm.RawNote(0.20, 0.50, 109, 80),  # above C8 -> dropped
        pm.RawNote(0.20, 0.50, 62, 0),  # velocity clamped to 1
        pm.RawNote(0.20, 0.50, 65, 200),  # velocity clamped to 127
    ]
    clip = pm.canonicalize_events_to_clip(raw_notes, [], config=cfg)
    _assert_midi_csv_exact_parity(clip, tmp_path / "repair", cfg)
    c4_notes = [n for n in clip.gt_notes if n.midi_key == 60]
    assert len(c4_notes) == 2
    assert c4_notes[0].offset_sec < c4_notes[1].onset_sec
    d4 = [n for n in clip.gt_notes if n.midi_key == 62][0]
    f4 = [n for n in clip.gt_notes if n.midi_key == 65][0]
    assert d4.midi_velocity == 1
    assert f4.midi_velocity == 127


# ---------------------------------------------------------------------------
# 3. 120-Clip Corpus Invariants & Musical/Statistical Diversity Gates
# ---------------------------------------------------------------------------


def test_120_clip_corpus_invariants_and_style_diversity(tmp_path: Path) -> None:
    cfg = pm.ClipConfig()
    by_style: Dict[str, List[Dict[str, object]]] = collections.defaultdict(list)
    all_keys: set[int] = set()
    prior_breaker_keys: set[int] = set()
    tonics_by_style: Dict[str, set[str]] = collections.defaultdict(set)
    jazz_bass_styles: set[str] = set()
    staccato_families: set[str] = set()
    pop_has_dry_repeated = False
    pop_has_pedaled_repeated = False
    ballad_continuous_cc_clips = 0
    repedal_all_gestures_clips = 0

    for idx in range(120):
        clip = pm.generate_clip(seed=20261209, clip_index=idx, style="mix", config=cfg)
        style = str(clip.metadata["style"])
        assert len(clip.gt_notes) >= 20, f"Too few notes in {style} clip {idx}"

        # Full MIDI<->CSV roundtrip parity on first 36 clips (6 per style) + raw invariants on all 120
        if idx < 36:
            _assert_midi_csv_exact_parity(clip, tmp_path / f"clip_{idx:03d}", cfg)
        else:
            mid_path = tmp_path / f"raw_{idx:03d}.mid"
            clip.midi.save(str(mid_path))
            _audit_raw_midi_structure(mid_path, cfg)

        st = pm.compute_clip_stats(clip)
        by_style[style].append(st)
        for n in clip.gt_notes:
            all_keys.add(n.midi_key)
            if style == "random_prior_breaker":
                prior_breaker_keys.add(n.midi_key)

        sp = clip.metadata["style_params"]
        if "tonic" in sp:
            tonics_by_style[style].add(str(sp["tonic"]))

        if style == "pop_chords":
            if st["repeated_chord_rate"] >= 0.30 and st["pedal_duty"] < 0.15:
                pop_has_dry_repeated = True
            if st["repeated_chord_rate"] >= 0.30 and st["pedal_duty"] > 0.35:
                pop_has_pedaled_repeated = True
        elif style == "jazz_voicings":
            jazz_bass_styles.add(str(sp["bass_style"]))
        elif style == "ballad_arpeggio":
            if clip.metadata["num_cc64_messages"] > 2 * max(1, clip.metadata["num_pedals"]):
                ballad_continuous_cc_clips += 1
        elif style == "dry_staccato":
            assert len(clip.gt_pedals) == 0, f"dry_staccato clip {idx} must have zero sustain pedal!"
            assert clip.metadata["num_cc64_messages"] == 0
            fam = str(sp["staccato_family"])
            staccato_families.add(fam)
            if fam == "boogie_ragtime":
                assert sp["mode"] == "mixolydian"
            else:
                assert sp["mode"] in ("major", "minor")
        elif style == "repedaling_study":
            gcounts = sp["gesture_counts"]
            if all(gcounts.get(g, 0) >= 1 for g in (
                "clean_chord_clear",
                "delayed_legato_catch",
                "repeated_chord_through_lift",
                "half_pedal_flutter",
            )):
                repedal_all_gestures_clips += 1
            # Verify finalized pedal lifts have genuine below-threshold dwell & zero decoder-guard hits
            assert st["repedal_guard_hits"] == 0, (
                f"repedaling_study clip {idx} had {st['repedal_guard_hits']} decoder-guard hits"
            )
            peds = clip.gt_pedals
            lift_gaps = [p2.onset_sec - p1.offset_sec for p1, p2 in zip(peds, peds[1:])]
            assert any(g >= 0.045 for g in lift_gaps), f"Expected clean below-threshold lifts in clip {idx}"
            # Verify actual delayed-legato catches: note onset before pedal down, release >= 40 ms after pedal down
            delayed_catches = 0
            for n in clip.gt_notes:
                for p in peds:
                    if n.onset_sec < p.onset_sec and n.offset_sec >= p.onset_sec + 0.040 and n.offset_sec < p.offset_sec - 0.05:
                        delayed_catches += 1
                        break
            assert delayed_catches >= 1, f"Expected finalized delayed-legato catches in repedaling_study clip {idx}"

    # Balanced 20 clips per style
    for s in pm.STYLES:
        assert len(by_style[s]) == 20, f"Expected 20 clips for {s}, got {len(by_style[s])}"

    # Full 88-key coverage across corpus AND specifically in random_prior_breaker
    assert len(all_keys) == NUM_PIANO_KEYS
    assert len(prior_breaker_keys) == NUM_PIANO_KEYS

    # All 12 tonics covered in every tonal style
    for s in ("pop_chords", "jazz_voicings", "ballad_arpeggio", "dry_staccato", "repedaling_study"):
        assert len(tonics_by_style[s]) == 12, f"{s} covered only {len(tonics_by_style[s])}/12 tonics"

    def med(style_name: str, key: str) -> float:
        vals = [float(r[key]) for r in by_style[style_name] if r[key] is not None]
        return float(np.median(vals))

    # Pop: repeated chords both dry and pedaled + rapid restrikes
    assert pop_has_dry_repeated and pop_has_pedaled_repeated
    assert med("pop_chords", "repeated_chord_rate") >= 0.40
    assert med("pop_chords", "rapid_restrike_rate") >= 0.30

    # Jazz: walking, stride, and neo-soul represented + wide velocity spread
    assert jazz_bass_styles == {"walking", "stride", "neosoul_groove"}
    assert med("jazz_voicings", "vel_std") >= 11.0

    # Ballad: high pedal occupancy, continuous half-pedal CC64 motion, rich quiet-release supervision
    assert med("ballad_arpeggio", "pedal_duty") >= 0.70
    assert med("ballad_arpeggio", "quiet_release_rate") >= 0.35
    assert ballad_continuous_cc_clips >= 18

    # Dry staccato: zero pedal, ultra-crisp durations, all 4 families represented
    assert med("dry_staccato", "pedal_duty") == 0.0
    assert med("dry_staccato", "dur_median") <= 0.14
    assert staccato_families == {"staccato_chords", "alberti_ornaments", "boogie_ragtime", "alternating_hocket"}

    # Repedaling study: high repedaling rate, all 4 gesture families, strong sustain-vs-raw divergence
    assert med("repedaling_study", "repedals_per_min") >= 20.0
    assert med("repedaling_study", "sustain_divergent_rate") >= 0.50
    assert repedal_all_gestures_clips >= 18

    # Prior breaker: huge velocity spread & full compass
    assert med("random_prior_breaker", "vel_std") >= 20.0

    # Humanization & non-quantized timing across all 5 tonal styles
    for s in ("pop_chords", "jazz_voicings", "ballad_arpeggio", "dry_staccato", "repedaling_study"):
        jit = med(s, "timing_residual_median_ms")
        corr = med(s, "within_beat_timing_corr")
        assert 2.0 <= jit <= 20.0, f"{s} timing residual {jit:.2f} ms outside [2, 20] ms"
        assert corr >= 0.15, f"{s} within-beat timing correlation too low: {corr:.3f}"


# ---------------------------------------------------------------------------
# 4. CLI Entry Point Smoke Test
# ---------------------------------------------------------------------------


def test_shared_tick_csv_serialization_and_sustain_extension_parity(tmp_path: Path) -> None:
    """P0/P1 regression: note_off == pedal_on tick (including multi-key shift chains) must NOT diverge."""
    cfg = pm.ClipConfig(lead_in_sec=1.0, clip_dur_sec=3.0, active_end_sec=2.0, pedal_close_sec=2.0, post_roll_sec=1.0)
    # Exact repro from Astra Round 1: note 962..1951, pedal 1951..9600
    raw_notes = [
        pm.RawNote(962 / pm.TICKS_PER_SEC, 1951 / pm.TICKS_PER_SEC, 60, 80),
        # Also test a minimum-duration note (48 ticks) ending on exact pedal-down tick
        pm.RawNote((1951 - 48) / pm.TICKS_PER_SEC, 1951 / pm.TICKS_PER_SEC, 64, 75),
    ]
    raw_cc64 = [
        pm.RawCC64(1951 / pm.TICKS_PER_SEC, 100),
        pm.RawCC64(9600 / pm.TICKS_PER_SEC, 0),
    ]
    clip = pm.canonicalize_events_to_clip(raw_notes, raw_cc64, config=cfg)
    _assert_midi_csv_exact_parity(clip, tmp_path / "shared_tick", cfg)
    ext = sustain_extend_notes(clip.gt_notes, clip.gt_pedals)
    for rn, en in zip(clip.gt_notes, ext):
        assert abs(en.offset_sec - rn.offset_sec) < 1e-6

    # Exact two-key shift-chain repro from Astra Round 2:
    # key 64 at 1902..1950 (min-dur forces pedal 1950 -> 1951), key 60 at 962..1951!
    chain_notes = [
        pm.RawNote(1902 / pm.TICKS_PER_SEC, 1950 / pm.TICKS_PER_SEC, 64, 80),
        pm.RawNote(962 / pm.TICKS_PER_SEC, 1951 / pm.TICKS_PER_SEC, 60, 80),
    ]
    chain_cc64 = [
        pm.RawCC64(1950 / pm.TICKS_PER_SEC, 100),
        pm.RawCC64(9600 / pm.TICKS_PER_SEC, 0),
    ]
    chain_clip = pm.canonicalize_events_to_clip(chain_notes, chain_cc64, config=cfg)
    _assert_midi_csv_exact_parity(chain_clip, tmp_path / "shared_tick_chain", cfg)
    chain_ext = sustain_extend_notes(chain_clip.gt_notes, chain_clip.gt_pedals)
    for rn, en in zip(chain_clip.gt_notes, chain_ext):
        assert abs(en.offset_sec - rn.offset_sec) < 1e-6

    # Exact min-duration note ending on pedal-close tick repros:
    # (a) 1902..1950 with pedal 100..1950 -> pedal close shifts to 1951
    close_clip = pm.canonicalize_events_to_clip(
        [pm.RawNote(1902 / pm.TICKS_PER_SEC, 1950 / pm.TICKS_PER_SEC, 64, 80)],
        [pm.RawCC64(100 / pm.TICKS_PER_SEC, 100), pm.RawCC64(1950 / pm.TICKS_PER_SEC, 0)],
        config=cfg,
    )
    _assert_midi_csv_exact_parity(close_clip, tmp_path / "shared_tick_close", cfg)
    assert pm.sec_to_tick(close_clip.gt_notes[0].offset_sec) != pm.sec_to_tick(close_clip.gt_pedals[0].offset_sec)

    # (b) 1-tick lift blip 1950..1951 with min-dur note ending at 1950 -> merges cleanly into 100..2050
    blip_clip = pm.canonicalize_events_to_clip(
        [pm.RawNote(1902 / pm.TICKS_PER_SEC, 1950 / pm.TICKS_PER_SEC, 64, 80)],
        [
            pm.RawCC64(100 / pm.TICKS_PER_SEC, 100),
            pm.RawCC64(1950 / pm.TICKS_PER_SEC, 0),
            pm.RawCC64(1951 / pm.TICKS_PER_SEC, 100),
            pm.RawCC64(2050 / pm.TICKS_PER_SEC, 0),
        ],
        config=cfg,
    )
    _assert_midi_csv_exact_parity(blip_clip, tmp_path / "shared_tick_close_blip", cfg)

    # (c) min-dur note ending right at configured pedal_close_sec deadline must never exceed pedal_close_ticks
    deadline_cfg = pm.ClipConfig(
        lead_in_sec=0.0, clip_dur_sec=3.0, active_end_sec=2.0, pedal_close_sec=2.0, post_roll_sec=0.0
    )
    deadline_clip = pm.canonicalize_events_to_clip(
        [pm.RawNote((19200 - 48) / pm.TICKS_PER_SEC, 19200 / pm.TICKS_PER_SEC, 64, 80)],
        [pm.RawCC64(100 / pm.TICKS_PER_SEC, 100), pm.RawCC64(19200 / pm.TICKS_PER_SEC, 0)],
        config=deadline_cfg,
    )
    _assert_midi_csv_exact_parity(deadline_clip, tmp_path / "shared_tick_deadline", deadline_cfg)
    assert pm.sec_to_tick(deadline_clip.gt_pedals[0].offset_sec) <= deadline_cfg.pedal_close_ticks


def test_overlap_repair_enforces_both_min_duration_and_min_gap(tmp_path: Path) -> None:
    """P2 regression: strikes at ticks 0 and 49 must never yield a 1-tick note."""
    cfg = pm.ClipConfig(lead_in_sec=0.5, clip_dur_sec=3.0, active_end_sec=2.0, pedal_close_sec=2.0, post_roll_sec=0.5)
    raw_notes = [
        pm.RawNote(0 / pm.TICKS_PER_SEC, 500 / pm.TICKS_PER_SEC, 60, 70),
        pm.RawNote(49 / pm.TICKS_PER_SEC, 600 / pm.TICKS_PER_SEC, 60, 90),  # too close (< 48+48): merges
        pm.RawNote(96 / pm.TICKS_PER_SEC, 500 / pm.TICKS_PER_SEC, 62, 70),  # exact 48+48 apart from 0
        pm.RawNote(0 / pm.TICKS_PER_SEC, 400 / pm.TICKS_PER_SEC, 62, 80),
    ]
    clip = pm.canonicalize_events_to_clip(raw_notes, [], config=cfg)
    _assert_midi_csv_exact_parity(clip, tmp_path / "min_dur_gap", cfg)
    min_dur_s = pm.DEFAULT_MIN_NOTE_DUR_TICKS / pm.TICKS_PER_SEC
    min_gap_s = pm.DEFAULT_MIN_SAME_KEY_GAP_TICKS / pm.TICKS_PER_SEC
    c4 = [n for n in clip.gt_notes if n.midi_key == 60]
    d4 = [n for n in clip.gt_notes if n.midi_key == 62]
    assert len(c4) == 1 and c4[0].duration_sec >= min_dur_s - 1e-9
    assert len(d4) == 2
    assert d4[0].duration_sec >= min_dur_s - 1e-9
    assert d4[1].onset_sec - d4[0].offset_sec >= min_gap_s - 1e-9


def test_voice_chord_smooth_strict_pitch_class_membership() -> None:
    """P2 regression: fallback voicing must never introduce pitches outside the chord."""
    for root in range(12):
        for qual, ivs in pm.CHORD_INTERVALS.items():
            allowed_pcs = {(root + iv) % 12 for iv in ivs}
            for rootless in (False, True):
                for drop2 in (False, True):
                    v = pm._voice_chord_smooth(
                        root, qual, lo=54, hi=68, prev_voicing=None, max_voices=4,
                        rootless=rootless, drop2=drop2, max_span=12,
                    )
                    assert len(v) >= 1
                    assert all((p % 12) in allowed_pcs for p in v), f"Out-of-chord pitch in root={root} {qual}: {v}"
                    assert all(54 <= p <= 68 for p in v), f"Out-of-range pitch in root={root} {qual}: {v}"


def test_multichannel_and_type1_binarize_midi_cc64() -> None:
    """P1 regression: binarize_midi_cc64 tracks channels independently AND across Type-1 tracks."""
    # Type-0 two-channel fixture
    mid = mido.MidiFile(type=0, ticks_per_beat=pm.TPB)
    tr = mid.add_track()
    tr.append(mido.Message("control_change", channel=0, control=64, value=80, time=100))
    tr.append(mido.Message("control_change", channel=1, control=64, value=90, time=100))
    tr.append(mido.Message("control_change", channel=1, control=64, value=20, time=100))
    tr.append(mido.Message("control_change", channel=0, control=64, value=10, time=100))
    tr.append(mido.MetaMessage("end_of_track", time=100))

    bmid = pm.binarize_midi_cc64(mid)
    abs_cc: List[tuple[int, int, int]] = []
    cur = 0
    for msg in bmid.tracks[0]:
        cur += msg.time
        if msg.type == "control_change" and msg.control == 64:
            abs_cc.append((cur, msg.channel, msg.value))
    assert abs_cc == [(100, 0, 127), (200, 1, 127), (300, 1, 0), (400, 0, 0)]
    assert cur == 500

    # Type-1 multi-track fixture: ch0 presses on track 0 at tick 100 and releases on track 1 at tick 200
    t1 = mido.MidiFile(type=1, ticks_per_beat=pm.TPB)
    for tick, val in ((100, 100), (200, 0)):
        tr_i = t1.add_track()
        tr_i.append(mido.Message("control_change", channel=0, control=64, value=val, time=tick))
        tr_i.append(mido.MetaMessage("end_of_track", time=500 - tick))
    bt1 = pm.binarize_midi_cc64(t1)
    events_t1: List[tuple[int, int, int, int]] = []
    for tr_idx, tr_i in enumerate(bt1.tracks):
        t_acc = 0
        for msg in tr_i:
            t_acc += msg.time
            if msg.type == "control_change" and msg.control == 64:
                events_t1.append((tr_idx, t_acc, msg.channel, msg.value))
        assert t_acc == 500
    assert events_t1 == [(0, 100, 0, 127), (1, 200, 0, 0)]


def test_write_clip_files_entry_type_safety(tmp_path: Path) -> None:
    """P1 regression: non-regular target entries must fail before mutating or deleting anything."""
    c = pm.generate_clip(seed=42, clip_index=0, style="pop_chords")
    dst = tmp_path / "clip_bad"
    dst.mkdir()
    (dst / "extra.txt").write_text("keep", encoding="utf-8")
    (dst / "performance.csv").mkdir()
    (dst / "performance.csv" / "retained.txt").write_text("precious", encoding="utf-8")

    with pytest.raises(IsADirectoryError):
        pm.write_clip_files(c, dst, overwrite=True)
    # Must NOT have published performance.mid or deleted retained.txt
    assert not (dst / "performance.mid").exists()
    assert (dst / "performance.csv" / "retained.txt").read_text(encoding="utf-8") == "precious"

    # Even without extra.txt, a directory named performance.csv must never be deleted
    (dst / "extra.txt").unlink()
    with pytest.raises(IsADirectoryError):
        pm.write_clip_files(c, dst, overwrite=True)
    assert (dst / "performance.csv" / "retained.txt").read_text(encoding="utf-8") == "precious"


def test_write_clip_files_rolls_back_only_replaced_files_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 regression: failed replacement on untouched performance.csv must still roll back performance.mid."""
    import os as _os

    c = pm.generate_clip(seed=42, clip_index=0, style="pop_chords")
    dst = tmp_path / "partial_rollback"
    dst.mkdir()
    (dst / "performance.csv").write_text("old_csv_contents\n", encoding="utf-8")

    real_replace = _os.replace

    def flaky_replace(src, target):
        if Path(target) == dst / "performance.csv":
            raise PermissionError("injected permission error on performance.csv")
        return real_replace(src, target)

    monkeypatch.setattr(pm.os, "replace", flaky_replace)
    with pytest.raises(PermissionError):
        pm.write_clip_files(c, dst, overwrite=True)

    # performance.mid must be rolled back (deleted), and untouched performance.csv preserved verbatim
    assert not (dst / "performance.mid").exists()
    assert (dst / "performance.csv").read_text(encoding="utf-8") == "old_csv_contents\n"


@pytest.mark.parametrize("style", pm.STYLES)
def test_minimum_accepted_duration_produces_playable_clip(tmp_path: Path, style: str) -> None:
    """P1 regression: minimum accepted active_end_sec (2.0 s) must never produce empty clips."""
    cfg = pm.ClipConfig(lead_in_sec=0.0, clip_dur_sec=2.0, active_end_sec=2.0, pedal_close_sec=2.0, post_roll_sec=0.0)
    clip = pm.generate_clip(seed=42, clip_index=0, style=style, config=cfg)  # type: ignore[arg-type]
    assert len(clip.gt_notes) >= 2, f"{style} emitted too few notes ({len(clip.gt_notes)}) at minimum duration"
    _assert_midi_csv_exact_parity(clip, tmp_path / f"min_dur_{style}", cfg)


def test_cli_batch_generation_overwrite_and_stats_collision_guard(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_out"
    stats_json = tmp_path / "stats.json"
    base_cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "procedural_piano_midi.py"),
        "--style",
        "mix",
        "--seed",
        "77",
        "--count",
        "6",
        "--out",
        str(out_dir),
        "--stats-json",
        str(stats_json),
    ]
    res = subprocess.run(base_cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"CLI failed: {res.stderr}"
    clip_dirs = sorted(p for p in out_dir.iterdir() if p.is_dir())
    assert len(clip_dirs) == 6
    for cd in clip_dirs:
        assert (cd / "performance.mid").exists()
        assert (cd / "performance.csv").exists()
        assert (cd / "performance.pedal.csv").exists()
        assert (cd / "metadata.json").exists()
    stats = json.loads(stats_json.read_text(encoding="utf-8"))
    assert len(stats) == 6
    assert {row["style"] for row in stats} == set(pm.STYLES)

    # Rerunning without --overwrite must fail cleanly without clobbering
    res_dup = subprocess.run(base_cmd, capture_output=True, text=True, check=False)
    assert res_dup.returncode != 0

    # Rerunning with --overwrite succeeds atomically
    res_ow = subprocess.run(base_cmd + ["--overwrite"], capture_output=True, text=True, check=False)
    assert res_ow.returncode == 0, f"CLI --overwrite failed: {res_ow.stderr}"

    # --stats-json colliding with a generated clip file must be rejected BEFORE writing
    bad_stats = clip_dirs[0] / "performance.mid"
    res_bad = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "procedural_piano_midi.py"),
            "--style",
            "mix",
            "--seed",
            "77",
            "--count",
            "6",
            "--out",
            str(out_dir),
            "--overwrite",
            "--stats-json",
            str(bad_stats),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_bad.returncode != 0
    # Verify the existing performance.mid was NOT overwritten by JSON
    assert bad_stats.read_bytes().startswith(b"MThd")

    # Direct write_clip_files(overwrite=False) refuses overwriting
    c = pm.generate_clip(seed=77, clip_index=0, style="mix")
    with pytest.raises(FileExistsError):
        pm.write_clip_files(c, clip_dirs[0], overwrite=False)

    # P2 regression: --overwrite must still preflight directory --stats-json & non-dir clip paths before writing
    orig_mid0 = (clip_dirs[0] / "performance.mid").read_bytes()
    stats_dir = tmp_path / "stats_is_dir"
    stats_dir.mkdir()
    res_dir_stats = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "procedural_piano_midi.py"),
            "--style",
            "mix",
            "--seed",
            "88",
            "--count",
            "6",
            "--out",
            str(out_dir),
            "--overwrite",
            "--stats-json",
            str(stats_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_dir_stats.returncode != 0
    assert (clip_dirs[0] / "performance.mid").read_bytes() == orig_mid0

    # Regular file at a later planned clip path blocks overwrite BEFORE mutating clip 0
    bad_out = tmp_path / "bad_out"
    bad_out.mkdir()
    first_style = pm.resolve_style(77, 0, "mix")
    second_style = pm.resolve_style(77, 1, "mix")
    c0_dir = bad_out / f"clip_00000_{first_style}"
    pm.write_clip_files(pm.generate_clip(seed=77, clip_index=0, style="mix"), c0_dir)
    c0_orig = (c0_dir / "performance.mid").read_bytes()
    (bad_out / f"clip_00001_{second_style}").write_text("not a dir", encoding="utf-8")
    res_bad_clip = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "procedural_piano_midi.py"),
            "--style",
            "mix",
            "--seed",
            "77",
            "--count",
            "2",
            "--out",
            str(bad_out),
            "--overwrite",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_bad_clip.returncode != 0
    assert (c0_dir / "performance.mid").read_bytes() == c0_orig

    # Nested non-directory ancestor in --stats-json fails preflight BEFORE writing any clip
    nested_out = tmp_path / "nested_stats_out"
    blocker = tmp_path / "blocker_file"
    blocker.write_text("file", encoding="utf-8")
    res_nested = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "procedural_piano_midi.py"),
            "--style",
            "pop_chords",
            "--seed",
            "77",
            "--count",
            "1",
            "--out",
            str(nested_out),
            "--overwrite",
            "--stats-json",
            str(blocker / "nested" / "stats.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_nested.returncode != 0
    assert not nested_out.exists()

    # Dangling symlink ancestor in --stats-json also fails preflight BEFORE writing any clip
    dangling_out = tmp_path / "dangling_stats_out"
    dangling_link = tmp_path / "dangling_anc"
    dangling_link.symlink_to(tmp_path / "does_not_exist", target_is_directory=True)
    res_dangling = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "procedural_piano_midi.py"),
            "--style",
            "pop_chords",
            "--seed",
            "77",
            "--count",
            "1",
            "--out",
            str(dangling_out),
            "--overwrite",
            "--stats-json",
            str(dangling_link / "nested" / "stats.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_dangling.returncode != 0
    assert not dangling_out.exists()


# ---------------------------------------------------------------------------
# 5. End-to-End piano-emulator Audio Render Smoke Test (All 6 Styles)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (PE_BIN.exists() and PE_PRESET.exists()),
    reason="piano-emulator release binary or preset not available in this environment",
)
@pytest.mark.parametrize("style", pm.STYLES)
def test_piano_emulator_render_smoke(tmp_path: Path, style: str) -> None:
    cfg = pm.ClipConfig(
        lead_in_sec=0.5,
        clip_dur_sec=5.0,
        active_end_sec=4.2,
        pedal_close_sec=4.4,
        post_roll_sec=0.5,
    )
    clip = pm.generate_clip(seed=4242, clip_index=0, style=style, config=cfg)  # type: ignore[arg-type]
    paths = pm.write_clip_files(clip, tmp_path / style)
    wav_path = tmp_path / f"{style}.wav"

    cmd = [
        str(PE_BIN),
        "render",
        str(wav_path),
        str(paths["midi"]),
        "--preset",
        str(PE_PRESET),
        "--duration",
        f"{cfg.render_total_sec:.3f}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"piano-emulator failed on {style}: {res.stderr}"
    assert wav_path.exists() and wav_path.stat().st_size > 0

    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    assert sr == 48_000
    assert audio.shape[0] > 0
    assert np.isfinite(audio).all(), f"Non-finite audio samples in {style}"
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    assert 0.005 <= peak <= 1.05, f"Unexpected peak {peak:.5f} for {style}"
    assert rms >= 1e-4, f"Near-silent render RMS {rms:.6f} for {style}"
