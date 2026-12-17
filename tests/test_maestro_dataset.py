import csv
import json
import pickle
import sys
import threading
import time
import types
from pathlib import Path

if "modelutil" not in sys.modules:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

import mido
from mido import Message, MetaMessage, MidiFile, MidiTrack
import numpy as np
import pytest
import soundfile as sf

import audio_to_midi_dataset
import evaluate as evaluate_module
import labels as labels_module
from audio_to_midi_dataset import AudioToMidiDatasetLoader, MIDI_EVENT_VOCCAB_SIZE
from grain_loader import TransformSettings
from labels import (
    FRAME_OFFSET,
    FRAME_SLICE,
    OFFSET_OFFSET,
    OFFSET_SLICE,
    ONSET_OFFSET,
    ONSET_SLICE,
    PACKED_HEAD_DIM,
    PACKED_TARGET_DIM,
    PEDAL_MASK_INDEX,
    PEDAL_OFFSET,
    PEDAL_SLICE,
    VELOCITY_MASK_OFFSET,
    VELOCITY_MASK_SLICE,
    VELOCITY_OFFSET,
    VELOCITY_SLICE,
)
from maestro_dataset import (
    DEFAULT_RMS_CHUNK_SAMPLES,
    MaestroSource,
    apply_maestro_augmentations,
    compute_maestro_piece_rms_scale,
    create_maestro_dataset_loader,
    create_mixed_dataset_loader,
    is_maestro_dir,
    load_maestro_audio,
    load_maestro_audio_window,
    load_maestro_entry_windows,
    load_maestro_metadata,
    load_maestro_window,
    mix_batch_iterators,
    parse_midi_file,
)


def _write_multitrack_midi(path: Path) -> None:
    """Create a multi-track Type 1 MIDI with tempo map, vel-0 note-offs, and CC64 pedal.

    Timeline (ticks_per_beat = 480):
      - Track 0 (tempo map):
          tick 0:   500_000 us/beat (120 BPM -> 0.5 s/beat)
          tick 480: 1_000_000 us/beat (60 BPM -> 1.0 s/beat)  -> t = 0.5 s
      - Track 1 (right hand):
          tick 0..480:    C4 (MIDI 60), vel=80, closed with vel-0 note_on -> [0.0, 0.5]
          tick 480..960:  C4 (MIDI 60), vel=90, closed with note_off      -> [0.5, 1.5]
          tick 0..480:    MIDI 15 (out of 88-key range, must be filtered)
      - Track 2 (left hand + sustain pedal):
          tick 480:       CC64 = 127 (pedal down at t = 0.5 s)
          tick 480..720:  E4 (MIDI 64), vel=70, closed with vel-0 note_on -> [0.5, 1.0] (extended to 2.5 s w/ pedal)
          tick 1440:      CC64 = 0   (pedal up at t = 2.5 s)
    """
    mid = MidiFile(type=1, ticks_per_beat=480)

    tempo_track = MidiTrack()
    tempo_track.append(MetaMessage("set_tempo", tempo=500_000, time=0))
    tempo_track.append(MetaMessage("set_tempo", tempo=1_000_000, time=480))
    mid.tracks.append(tempo_track)

    rh_track = MidiTrack()
    rh_track.append(Message("note_on", note=60, velocity=80, time=0))
    rh_track.append(Message("note_on", note=15, velocity=80, time=0))  # below A0
    rh_track.append(Message("note_on", note=60, velocity=0, time=480))  # vel-0 note-off at t=0.5
    rh_track.append(Message("note_off", note=15, velocity=0, time=0))
    rh_track.append(Message("note_on", note=60, velocity=90, time=0))   # immediate re-attack at t=0.5
    rh_track.append(Message("note_off", note=60, velocity=0, time=480)) # ends at t=1.5 (60 BPM)
    mid.tracks.append(rh_track)

    lh_track = MidiTrack()
    lh_track.append(Message("control_change", control=64, value=127, time=480))  # t=0.5
    lh_track.append(Message("note_on", note=64, velocity=70, time=0))            # t=0.5
    lh_track.append(Message("note_on", note=64, velocity=0, time=240))           # t=1.0
    lh_track.append(Message("control_change", control=64, value=0, time=720))    # t=2.5
    mid.tracks.append(lh_track)

    path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(path))


def _write_sine_audio(path: Path, duration_sec: float, sample_rate: int, channels: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration_sec * sample_rate))
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float32)
    wave = 0.25 * np.sin(2.0 * np.pi * 261.63 * t)
    if channels == 1:
        sf.write(str(path), wave, sample_rate)
    else:
        sf.write(str(path), np.stack([wave, wave * 0.9], axis=1), sample_rate)


def _create_synthetic_maestro_fixture(root: Path) -> Path:
    """Create a tiny synthetic MAESTRO v3.0.0 directory layout with train/val/test splits."""
    root.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "canonical_composer": "Composer A",
            "canonical_title": "Train Piece WAV 44k",
            "split": "train",
            "year": "2004",
            "midi_filename": "2004/train_piece.midi",
            "audio_filename": "2004/train_piece.wav",
            "duration": "6.0",
        },
        {
            "canonical_composer": "Composer B",
            "canonical_title": "Train Piece FLAC Mono",
            "split": "train",
            "year": "2018",
            "midi_filename": "2018/train_flac.midi",
            "audio_filename": "2018/train_flac.wav",  # stored on disk as .flac to test fallback
            "duration": "3.0",
        },
        {
            "canonical_composer": "Composer C",
            "canonical_title": "Val Piece",
            "split": "validation",
            "year": "2004",
            "midi_filename": "2004/val_piece.midi",
            "audio_filename": "2004/val_piece.wav",
            "duration": "3.0",
        },
        {
            "canonical_composer": "Composer D",
            "canonical_title": "Test Piece",
            "split": "test",
            "year": "2018",
            "midi_filename": "2018/test_piece.midi",
            "audio_filename": "2018/test_piece.wav",
            "duration": "3.0",
        },
    ]

    # Write CSV metadata
    csv_path = root / "maestro-v3.0.0.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Also write official columnar-dict JSON metadata
    json_payload = {
        col: {str(i): (int(r[col]) if col == "year" else float(r[col]) if col == "duration" else r[col]) for i, r in enumerate(rows)}
        for col in rows[0].keys()
    }
    (root / "maestro-v3.0.0.json").write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    # Create synthetic audio + MIDI files
    _write_sine_audio(root / "2004/train_piece.wav", duration_sec=6.0, sample_rate=44100, channels=2)
    _write_multitrack_midi(root / "2004/train_piece.midi")

    _write_sine_audio(root / "2018/train_flac.flac", duration_sec=3.0, sample_rate=16000, channels=1)
    _write_multitrack_midi(root / "2018/train_flac.midi")

    _write_sine_audio(root / "2004/val_piece.wav", duration_sec=3.0, sample_rate=16000, channels=2)
    _write_multitrack_midi(root / "2004/val_piece.midi")

    _write_sine_audio(root / "2018/test_piece.wav", duration_sec=3.0, sample_rate=16000, channels=2)
    _write_multitrack_midi(root / "2018/test_piece.midi")

    return root


def test_parse_midi_multitrack_tempo_vel0_and_cc64(tmp_path):
    midi_path = tmp_path / "complex.midi"
    _write_multitrack_midi(midi_path)

    parsed = parse_midi_file(midi_path)
    # 3 valid piano notes (MIDI 15 filtered out)
    assert len(parsed.notes) == 3

    # Note 0: C4 [0.0, 0.5], vel=80 (closed by vel-0 note_on)
    assert parsed.notes[0].pitch == 60
    assert parsed.notes[0].onset_sec == pytest.approx(0.0)
    assert parsed.notes[0].offset_sec == pytest.approx(0.5)
    assert parsed.notes[0].velocity == 80

    # Note 1: C4 [0.5, 1.5], vel=90 (60 BPM after tick 480)
    c4_second = [n for n in parsed.notes if n.pitch == 60][1]
    assert c4_second.onset_sec == pytest.approx(0.5)
    assert c4_second.offset_sec == pytest.approx(1.5)
    assert c4_second.velocity == 90

    # Note 2: E4 [0.5, 1.0], vel=70 (from track 2, also using track 0's tempo change)
    e4 = [n for n in parsed.notes if n.pitch == 64][0]
    assert e4.onset_sec == pytest.approx(0.5)
    assert e4.offset_sec == pytest.approx(1.0)
    assert e4.velocity == 70

    # Sustain pedal CC64 preserved
    assert len(parsed.pedal_events) == 2
    assert parsed.pedal_events[0].time_sec == pytest.approx(0.5)
    assert parsed.pedal_events[0].value == 127
    assert parsed.pedal_events[1].time_sec == pytest.approx(2.5)
    assert parsed.pedal_events[1].value == 0
    assert len(parsed.pedal_intervals) == 1
    assert parsed.pedal_intervals[0][0] == pytest.approx(0.5)
    assert parsed.pedal_intervals[0][1] == pytest.approx(2.5)

    # Sustain-extended notes extend E4 from 1.0 -> 2.5 and second C4 from 1.5 -> 2.5
    ext = parsed.sustain_extended_notes()
    ext_e4 = [n for n in ext if n.pitch == 64][0]
    assert ext_e4.offset_sec == pytest.approx(2.5)
    ext_c4_first = [n for n in ext if n.pitch == 60][0]
    # First C4 cannot extend past second C4 onset at 0.5
    assert ext_c4_first.offset_sec == pytest.approx(0.5)

    # Factored packed frame conversion: 50 fps (dpf = 0.02s), 150 frames (3.0s)
    frames = parsed.to_frame_events(num_frames=150, start_frame=0, duration_per_frame=0.02)
    assert frames.shape == (150, PACKED_TARGET_DIM)
    assert PACKED_TARGET_DIM == MIDI_EVENT_VOCCAB_SIZE == 444

    # Must match labels.parse_midi_file + labels.build_factored_targets bit-for-bit
    direct_notes, direct_pedals, direct_has_pedal = labels_module.parse_midi_file(midi_path)
    assert direct_has_pedal is True
    expected_frames = labels_module.build_factored_targets(
        direct_notes,
        num_frames=150,
        duration_per_frame=0.02,
        pedals=direct_pedals,
        has_pedal=direct_has_pedal,
        window_start_sec=0.0,
        valid_frames=150,
    )
    np.testing.assert_array_equal(frames, expected_frames)

    c4_key = 60 - 21
    e4_key = 64 - 21
    # Onset peaks at frame 0 (C4), frame 25 (C4 re-attack & E4)
    assert frames[0, ONSET_OFFSET + c4_key] == pytest.approx(1.0)
    assert frames[25, ONSET_OFFSET + c4_key] == pytest.approx(1.0)
    assert frames[25, ONSET_OFFSET + e4_key] == pytest.approx(1.0)
    # Offset peaks at frame 25 (C4 #1), frame 50 (E4), frame 75 (C4 #2)
    assert frames[25, OFFSET_OFFSET + c4_key] == pytest.approx(1.0)
    assert frames[50, OFFSET_OFFSET + e4_key] == pytest.approx(1.0)
    assert frames[75, OFFSET_OFFSET + c4_key] == pytest.approx(1.0)
    # Binary active frame rolls
    assert np.all(frames[0:75, FRAME_OFFSET + c4_key] == 1.0)
    assert frames[75, FRAME_OFFSET + c4_key] == 0.0
    assert np.all(frames[25:50, FRAME_OFFSET + e4_key] == 1.0)
    assert frames[50, FRAME_OFFSET + e4_key] == 0.0
    # Normalized velocities on active frames & attack-only velocity_mask
    assert frames[0, VELOCITY_OFFSET + c4_key] == pytest.approx(80.0 / 127.0)
    assert frames[25, VELOCITY_OFFSET + c4_key] == pytest.approx(90.0 / 127.0)
    assert frames[25, VELOCITY_OFFSET + e4_key] == pytest.approx(70.0 / 127.0)
    assert frames[50, VELOCITY_OFFSET + e4_key] == 0.0
    assert frames[0, VELOCITY_MASK_OFFSET + c4_key] == 1.0
    assert frames[25, VELOCITY_MASK_OFFSET + c4_key] == 1.0
    assert frames[10, VELOCITY_MASK_OFFSET + c4_key] == 0.0  # sustain tail
    assert frames[25, VELOCITY_MASK_OFFSET + e4_key] == 1.0
    assert frames[35, VELOCITY_MASK_OFFSET + e4_key] == 0.0  # sustain tail
    # Sustain pedal packed channels + pedal_mask = 1.0
    assert frames[25, PEDAL_OFFSET] == pytest.approx(1.0)      # pedal_onset at 0.5s
    assert frames[125, PEDAL_OFFSET + 1] == pytest.approx(1.0) # pedal_offset at 2.5s
    assert np.all(frames[:25, PEDAL_OFFSET + 2] == 0.0)
    assert np.all(frames[25:125, PEDAL_OFFSET + 2] == 1.0)     # pedal_frame [0.5s, 2.5s)
    assert np.all(frames[125:, PEDAL_OFFSET + 2] == 0.0)
    assert np.all(frames[:, PEDAL_MASK_INDEX] == 1.0)

    # Legacy 1D pedal frame rasterization helper
    pedal_cont = parsed.to_pedal_frames(num_frames=150, start_frame=0, duration_per_frame=0.02)
    assert pedal_cont.shape == (150,)
    assert np.all(pedal_cont[:25] == 0.0)
    assert np.allclose(pedal_cont[25:125], 1.0)
    assert np.all(pedal_cont[125:] == 0.0)


def test_maestro_fixture_yields_exact_packed_labels_with_pedal(tmp_path):
    """MAESTRO loaders default to apply_sustain=True (extending frame/offset targets while keeping pedal intact) and support apply_sustain=False for raw note-offs."""
    maestro_dir = tmp_path / "maestro-packed-labels"
    maestro_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "canonical_composer": "Fixture Composer",
            "canonical_title": "Partial Tail With Sustain Pedal",
            "split": "train",
            "year": "2018",
            "midi_filename": "2018/pedal_piece.midi",
            "audio_filename": "2018/pedal_piece.wav",
            "duration": "3.4",  # 2.0s windows -> window 0 (full 2.0s) + window 1 (partial 1.4s > 1.0s)
        }
    ]
    with open(maestro_dir / "maestro-v3.0.0.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    audio_path = maestro_dir / "2018/pedal_piece.wav"
    midi_path = maestro_dir / "2018/pedal_piece.midi"
    _write_sine_audio(audio_path, duration_sec=3.4, sample_rate=16000, channels=2)
    _write_multitrack_midi(midi_path)

    sample_rate = 16000
    duration = 2.0
    output_divisions = 100  # dpf = 0.02s
    dpf = duration / output_divisions

    direct_notes, direct_pedals, has_pedal = labels_module.parse_midi_file(midi_path)
    parsed_midi = parse_midi_file(midi_path)
    sustain_notes = parsed_midi.sustain_extended_label_notes()
    assert has_pedal is True
    assert len(direct_pedals) == 1

    # 1) Default apply_sustain=True across MaestroSource, load_maestro_window, and load_maestro_entry_windows
    source = MaestroSource(
        maestro_dir=maestro_dir,
        output_divisions=output_divisions,
        sample_rate=sample_rate,
        audio_duration=duration,
        split="train",
    )
    assert source.apply_sustain is True
    assert len(source) == 2

    entry = source.entries[0]
    full_events, _full_audio = load_maestro_entry_windows(
        entry,
        output_divisions=output_divisions,
        sample_rate=sample_rate,
        audio_duration=duration,
    )
    assert full_events.shape == (2, output_divisions, PACKED_TARGET_DIM)

    samples_per_window = int(round(sample_rate * duration))
    for idx in range(len(source)):
        spec = source.window_spec(idx)
        backing_frames = int(np.ceil((spec.samples_to_copy / float(samples_per_window)) * output_divisions))
        expected_sustained = labels_module.build_factored_targets(
            sustain_notes,
            num_frames=output_divisions,
            duration_per_frame=dpf,
            pedals=direct_pedals,
            has_pedal=has_pedal,
            window_start_sec=float(spec.split_idx * output_divisions) * dpf,
            valid_frames=backing_frames,
        )

        win_events, _win_audio = load_maestro_window(
            entry,
            split_idx=spec.split_idx,
            output_divisions=output_divisions,
            sample_rate=sample_rate,
            audio_duration=duration,
            window_spec=spec,
        )
        np.testing.assert_array_equal(win_events, expected_sustained)
        np.testing.assert_array_equal(full_events[spec.split_idx], expected_sustained)

        src_events, _src_audio = source[idx]
        assert src_events.shape == (output_divisions, PACKED_TARGET_DIM)
        np.testing.assert_array_equal(src_events, expected_sustained.astype(np.float16))

        # Verify pedal_mask is 1.0 on all valid frames and 0.0 on padded tail frames
        assert np.all(win_events[:backing_frames, PEDAL_MASK_INDEX] == 1.0)
        if backing_frames < output_divisions:
            assert np.all(win_events[backing_frames:, PEDAL_MASK_INDEX] == 0.0)

    # Under sustain extension: E4 [0.5, 1.0] and C4 #2 [0.5, 1.5] extend to pedal release at 2.5s
    c4_key = 60 - 21
    e4_key = 64 - 21
    assert full_events[0, 50, FRAME_OFFSET + e4_key] == 1.0
    assert full_events[0, 50, OFFSET_OFFSET + e4_key] == 0.0
    assert full_events[0, 75, FRAME_OFFSET + c4_key] == 1.0
    assert full_events[0, 75, OFFSET_OFFSET + c4_key] == 0.0
    # In window 1 [2.0s, 3.4s), both notes remain active until 2.5s (frame 25) where their offsets peak
    assert np.all(full_events[1, :25, FRAME_OFFSET + e4_key] == 1.0)
    assert full_events[1, 25, OFFSET_OFFSET + e4_key] == pytest.approx(1.0)
    assert np.all(full_events[1, :25, FRAME_OFFSET + c4_key] == 1.0)
    assert full_events[1, 25, OFFSET_OFFSET + c4_key] == pytest.approx(1.0)

    # Window 0 covers [0.0s, 2.0s): pedal onset at 0.5s (frame 25) and pedal held through frame 99
    assert full_events[0, 25, PEDAL_OFFSET] == pytest.approx(1.0)
    assert np.all(full_events[0, 25:, PEDAL_OFFSET + 2] == 1.0)
    # Window 1 covers [2.0s, 3.4s) (70 valid frames): pedal held [2.0s, 2.5s) (frames 0..25), offset at 2.5s (frame 25)
    assert np.all(full_events[1, :25, PEDAL_OFFSET + 2] == 1.0)
    assert full_events[1, 25, PEDAL_OFFSET + 1] == pytest.approx(1.0)
    assert np.all(full_events[1, 25:, PEDAL_OFFSET + 2] == 0.0)
    assert np.all(full_events[1, :70, PEDAL_MASK_INDEX] == 1.0)
    assert np.all(full_events[1, 70:, PEDAL_MASK_INDEX] == 0.0)

    # 2) Explicit apply_sustain=False reproduces exact raw note-off targets
    raw_source = MaestroSource(
        maestro_dir=maestro_dir,
        output_divisions=output_divisions,
        sample_rate=sample_rate,
        audio_duration=duration,
        split="train",
        apply_sustain=False,
    )
    raw_full_events, _ = load_maestro_entry_windows(
        entry,
        output_divisions=output_divisions,
        sample_rate=sample_rate,
        audio_duration=duration,
        apply_sustain=False,
    )
    for idx in range(len(raw_source)):
        spec = raw_source.window_spec(idx)
        backing_frames = int(np.ceil((spec.samples_to_copy / float(samples_per_window)) * output_divisions))
        expected_raw = labels_module.build_factored_targets(
            direct_notes,
            num_frames=output_divisions,
            duration_per_frame=dpf,
            pedals=direct_pedals,
            has_pedal=has_pedal,
            window_start_sec=float(spec.split_idx * output_divisions) * dpf,
            valid_frames=backing_frames,
        )
        raw_win_events, _ = load_maestro_window(
            entry,
            split_idx=spec.split_idx,
            output_divisions=output_divisions,
            sample_rate=sample_rate,
            audio_duration=duration,
            window_spec=spec,
            apply_sustain=False,
        )
        raw_src_events, _ = raw_source[idx]
        np.testing.assert_array_equal(raw_win_events, expected_raw)
        np.testing.assert_array_equal(raw_full_events[spec.split_idx], expected_raw)
        np.testing.assert_array_equal(raw_src_events, expected_raw.astype(np.float16))
        # Pedal targets and pedal_mask remain identical between apply_sustain=True and False
        np.testing.assert_array_equal(raw_win_events[:, PEDAL_SLICE], full_events[spec.split_idx][:, PEDAL_SLICE])
        np.testing.assert_array_equal(raw_win_events[:, PEDAL_MASK_INDEX], full_events[spec.split_idx][:, PEDAL_MASK_INDEX])


def test_maestro_metadata_csv_and_json_and_flac_fallback(tmp_path):
    maestro_dir = _create_synthetic_maestro_fixture(tmp_path / "maestro-v3.0.0")
    assert is_maestro_dir(maestro_dir)

    csv_train = load_maestro_metadata(maestro_dir, split="train", metadata_file=maestro_dir / "maestro-v3.0.0.csv")
    json_train = load_maestro_metadata(maestro_dir, split="train", metadata_file=maestro_dir / "maestro-v3.0.0.json")
    assert len(csv_train) == 2
    assert [e.entry_id for e in csv_train] == [e.entry_id for e in json_train]
    # Second train entry resolved .wav -> .flac automatically
    flac_entry = [e for e in csv_train if "train_flac" in e.entry_id][0]
    assert flac_entry.audio_path.suffix == ".flac"
    assert flac_entry.audio_path.exists()

    val_entries = load_maestro_metadata(maestro_dir, split="validation")
    test_entries = load_maestro_metadata(maestro_dir, split="test")
    assert len(val_entries) == 1
    assert len(test_entries) == 1

    # Verify window loading with resampling (44.1 kHz -> 16 kHz) and pedal frames
    wav_entry = [e for e in csv_train if "train_piece" in e.entry_id][0]
    events, audio, pedal = load_maestro_entry_windows(
        wav_entry,
        output_divisions=100,
        sample_rate=16000,
        audio_duration=2.0,
        include_pedal=True,
    )
    # 6.0s audio / 2.0s window = 3 windows
    assert events.shape == (3, 100, MIDI_EVENT_VOCCAB_SIZE)
    assert audio.shape == (3, 2, 32000)
    assert pedal.shape == (3, 100)
    assert np.all(np.isfinite(audio))
    assert float(np.max(events[0])) == pytest.approx(1.0)
    assert float(np.max(pedal[0])) == pytest.approx(1.0)


def test_maestro_grain_loader_and_cotraining_mixer(tmp_path, monkeypatch):
    maestro_dir = _create_synthetic_maestro_fixture(tmp_path / "maestro-v3.0.0")

    # Test pure MAESTRO Grain loader
    maestro_loader = create_maestro_dataset_loader(
        maestro_dir=maestro_dir,
        batch_size=2,
        num_workers=0,
        num_epochs=1,
        split="train",
        sample_rate=8000,
        duration=2.0,
        output_divisions=50,
    )
    maestro_batches = list(maestro_loader)
    # train_piece (6s -> 3 windows) + train_flac (3s -> 1 window, 1s remainder <= half) = 4 windows -> 2 batches
    assert len(maestro_batches) == 2
    for ev, au in maestro_batches:
        assert ev.shape == (2, 50, MIDI_EVENT_VOCCAB_SIZE)
        assert au.shape == (2, 2, 16000)
        assert ev.dtype == np.float16
        assert au.dtype == np.float16

    # Test mix_batch_iterators exact ratios (0.0, 0.25, 0.5, 1.0)
    def _tagged_stream(tag: float, num_items: int):
        for _ in range(num_items):
            yield (
                np.full((1, 4, MIDI_EVENT_VOCCAB_SIZE), tag, dtype=np.float16),
                np.full((1, 2, 16), tag, dtype=np.float16),
            )

    for ratio, expected_m in [(0.0, 0), (0.25, 2), (0.5, 4), (1.0, 8)]:
        mixed = list(
            mix_batch_iterators(
                _tagged_stream(0.0, 20),
                _tagged_stream(1.0, 20),
                batch_size=8,
                maestro_ratio=ratio,
                seed=7,
            )
        )
        assert len(mixed) >= 2
        ev0, au0 = mixed[0]
        assert ev0.shape == (8, 4, MIDI_EVENT_VOCCAB_SIZE)
        assert au0.shape == (8, 2, 16)
        n_maestro = int(np.sum(ev0[:, 0, 0] == 1.0))
        assert n_maestro == expected_m

    # Test create_mixed_dataset_loader end-to-end with synthetic MAESTRO + mocked SwiftMidiBouncer
    monkeypatch.setattr(
        AudioToMidiDatasetLoader,
        "load_sample_names",
        classmethod(lambda cls, d: [f"bouncer_{i}" for i in range(4)]),
    )

    def fake_bouncer_load(dataset_dir, samples, sr, dur, num_frames, skip_cache, apply_sustain=True):
        slen = int(round(sr * dur))
        return (
            [np.full((2, slen), 7.0, dtype=np.float32) for _ in samples],
            [np.full((num_frames, MIDI_EVENT_VOCCAB_SIZE), 0.5, dtype=np.float32) for _ in samples],
            list(samples),
        )

    monkeypatch.setattr(audio_to_midi_dataset.modelutil, "load_events_and_audio", fake_bouncer_load, raising=False)

    mixed_loader = create_mixed_dataset_loader(
        bouncer_dir=Path("/fake_bouncer"),
        maestro_dir=maestro_dir,
        batch_size=4,
        num_workers=0,
        num_epochs=2,
        maestro_ratio=0.5,
        sample_rate=8000,
        duration=2.0,
        output_divisions=50,
        mini_batch_size=4,
    )
    ev, au = next(mixed_loader)
    assert ev.shape == (4, 50, MIDI_EVENT_VOCCAB_SIZE)
    assert au.shape == (4, 2, 16000)
    # Exactly 2 bouncer windows (audio filled with 7.0) and 2 MAESTRO windows (RMS normalized)
    bouncer_count = int(np.sum(np.all(au == 7.0, axis=(1, 2))))
    assert bouncer_count == 2


def test_evaluate_maestro_test_split_smoke(tmp_path, monkeypatch, capsys):
    maestro_dir = _create_synthetic_maestro_fixture(tmp_path / "maestro-v3.0.0")
    dpf = 0.02  # 50 fps
    test_midi = maestro_dir / "2018/test_piece.midi"
    raw_notes, raw_pedals, _ = labels_module.parse_midi_file(test_midi)

    # Model outputs packed (T, 355) factored probabilities matching the raw MIDI notes (no sustain extension).
    # Evaluated through #42's mir_eval path with decode_packed_probs.
    def fake_predict_and_stitch(model, state, windows, window_duration, overlap=0.5):
        num_frames = int(round(window_duration / dpf))
        packed_targets = labels_module.build_factored_targets(
            raw_notes,
            num_frames=num_frames,
            duration_per_frame=dpf,
            pedals=raw_pedals,
            has_pedal=True,
        )
        probs = packed_targets[:, :PACKED_HEAD_DIM]
        return probs[None, ...], probs, dpf

    # Default for MAESTRO evaluation: sustain extension is ON (Onsets & Frames / Kong et al. convention)
    # With unified default pedal_extend_threshold=0.8, the predicted pedal extends E4 & second C4 to 2.5s
    # to match the sustain-extended reference; explicitly disabling pedal_extend drops onset+offset to 1/3.
    summary_default, per_sample = evaluate_module.evaluate_maestro_split(
        model=None,
        state=None,
        maestro_dir=maestro_dir,
        split="test",
        predict_fn=fake_predict_and_stitch,
    )
    assert list(per_sample.keys()) == ["2018/test_piece"]
    assert summary_default.note_onset_f1 == pytest.approx(1.0)
    assert summary_default.note_onset_offset_f1 == pytest.approx(1.0)

    summary_no_ped_ext, _ = evaluate_module.evaluate_maestro_split(
        model=None,
        state=None,
        maestro_dir=maestro_dir,
        split="test",
        decode_config=labels_module.DecodeConfig(pedal_extend_threshold=None),
        predict_fn=fake_predict_and_stitch,
    )
    assert summary_no_ped_ext.note_onset_f1 == pytest.approx(1.0)
    assert summary_no_ped_ext.note_onset_offset_f1 == pytest.approx(1.0 / 3.0)

    # Without sustain extension (with velocity): exact 1.0 onset, onset+offset, onset+offset+velocity, & frame F1
    summary_raw, _ = evaluate_module.evaluate_maestro_split(
        model=None,
        state=None,
        maestro_dir=maestro_dir,
        split="test",
        apply_sustain=False,
        include_velocity=True,
        predict_fn=fake_predict_and_stitch,
    )
    assert summary_raw.note_onset_f1 == pytest.approx(1.0)
    assert summary_raw.note_onset_offset_f1 == pytest.approx(1.0)
    assert summary_raw.note_onset_offset_velocity_f1 == pytest.approx(1.0)
    assert summary_raw.frame_f1 == pytest.approx(1.0)

    # Exercise evaluate.py CLI auto-detection on MAESTRO test split (default sustain ON, factored decode_packed_probs)
    json_out = tmp_path / "maestro_eval.json"
    monkeypatch.setattr(evaluate_module, "load_newest_checkpoint", lambda p: (None, None))
    monkeypatch.setattr(evaluate_module, "predict_and_stitch", fake_predict_and_stitch)

    evaluate_module.main([str(maestro_dir), "--split", "test", "--checkpoint", str(tmp_path), "--json-out", str(json_out)])
    stdout_default = capsys.readouterr().out
    assert "sustain-extended (CC64 >= 64)" in stdout_default
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["dataset_format"] == "maestro"
    assert report["split"] == "test"
    assert report["apply_sustain"] is True
    assert report["reference_offset_mode"] == "sustain_extended"
    assert report["num_samples"] == 1
    assert report["summary"]["note_onset_f1"] == pytest.approx(1.0)
    assert report["summary"]["note_onset_offset_f1"] == pytest.approx(1.0)

    json_out_no_ped = tmp_path / "maestro_eval_no_ped_ext.json"
    evaluate_module.main([
        str(maestro_dir),
        "--split", "test",
        "--no-pedal-extend",
        "--checkpoint", str(tmp_path),
        "--json-out", str(json_out_no_ped),
    ])
    report_no_ped = json.loads(json_out_no_ped.read_text(encoding="utf-8"))
    assert report_no_ped["decode_config"]["pedal_extend_threshold"] is None
    assert report_no_ped["summary"]["note_onset_f1"] == pytest.approx(1.0)
    assert report_no_ped["summary"]["note_onset_offset_f1"] == pytest.approx(1.0 / 3.0)

    # Exercise --no-apply-sustain --include-velocity CLI mode and verify stdout + JSON state raw note-off mode
    json_out_raw = tmp_path / "maestro_eval_raw.json"
    evaluate_module.main([
        str(maestro_dir),
        "--split",
        "test",
        "--no-apply-sustain",
        "--include-velocity",
        "--checkpoint",
        str(tmp_path),
        "--json-out",
        str(json_out_raw),
    ])
    stdout_raw = capsys.readouterr().out
    assert "raw note-off (sustain off)" in stdout_raw
    report_raw = json.loads(json_out_raw.read_text(encoding="utf-8"))
    assert report_raw["apply_sustain"] is False
    assert report_raw["reference_offset_mode"] == "raw_note_off"
    assert report_raw["decode_config"]["pedal_extend_threshold"] is None
    assert report_raw["summary"]["note_onset_offset_f1"] == pytest.approx(1.0)
    assert report_raw["summary"]["note_onset_offset_velocity_f1"] == pytest.approx(1.0)


def _write_modulated_audio(
    path: Path,
    duration_sec: float,
    sample_rate: int,
    channels: int = 2,
    base_freq: float = 220.0,
) -> None:
    """Write non-stationary audio whose amplitude and frequency vary across windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration_sec * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    env = 0.15 + 0.25 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.35 * t))
    left = (env * np.sin(2.0 * np.pi * (base_freq + 30.0 * t) * t)).astype(np.float32)
    if channels == 1:
        sf.write(str(path), left, sample_rate)
    else:
        right = (env * 0.75 * np.cos(2.0 * np.pi * (base_freq * 1.25 + 20.0 * t) * t)).astype(np.float32)
        sf.write(str(path), np.stack([left, right], axis=1), sample_rate)


def _write_single_pitch_midi(path: Path, pitch: int, duration_sec: float, step_sec: float = 0.5) -> None:
    """Write a MIDI file with repeated notes of a single distinct pitch covering ``duration_sec``."""
    mid = MidiFile(type=1, ticks_per_beat=480)
    track = MidiTrack()
    track.append(MetaMessage("set_tempo", tempo=500_000, time=0))  # 120 BPM -> 960 ticks/sec
    num_notes = int(duration_sec / step_sec)
    ticks_on = int(round(step_sec * 0.8 * 960))
    ticks_gap = int(round(step_sec * 0.2 * 960))
    for i in range(num_notes):
        track.append(Message("note_on", note=pitch, velocity=90, time=0 if i == 0 else ticks_gap))
        track.append(Message("note_off", note=pitch, velocity=0, time=ticks_on))
    mid.tracks.append(track)
    path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(path))


def test_maestro_window_item_matches_full_piece_decode(tmp_path, monkeypatch):
    """Per-window seek+resample items must equal the exact corresponding slices of full-piece decode."""
    root = tmp_path / "maestro-window-exact"
    root.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "canonical_composer": "C1",
            "canonical_title": "Stereo 44.1k Partial Tail Kept",
            "split": "train",
            "year": "2018",
            "midi_filename": "2018/p1.midi",
            "audio_filename": "2018/p1.wav",
            "duration": "5.4",  # 2.0s windows -> 2 full + 1.4s (>1.0s) kept = 3 windows
        },
        {
            "canonical_composer": "C2",
            "canonical_title": "Mono 48k FLAC Short Tail Dropped",
            "split": "train",
            "year": "2018",
            "midi_filename": "2018/p2.midi",
            "audio_filename": "2018/p2.wav",  # stored as .flac
            "duration": "4.6",  # 2.0s windows -> 2 full + 0.6s (<=1.0s) skipped = 2 windows
        },
        {
            "canonical_composer": "C3",
            "canonical_title": "Stereo 16k Native SR",
            "split": "train",
            "year": "2018",
            "midi_filename": "2018/p3.midi",
            "audio_filename": "2018/p3.wav",
            "duration": "4.0",  # 2.0s windows -> 2 windows
        },
    ]
    with open(root / "maestro-v3.0.0.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    _write_modulated_audio(root / "2018/p1.wav", duration_sec=5.4, sample_rate=44100, channels=2, base_freq=220.0)
    _write_single_pitch_midi(root / "2018/p1.midi", pitch=60, duration_sec=5.4)

    _write_modulated_audio(root / "2018/p2.flac", duration_sec=4.6, sample_rate=48000, channels=1, base_freq=330.0)
    _write_single_pitch_midi(root / "2018/p2.midi", pitch=64, duration_sec=4.6)

    _write_modulated_audio(root / "2018/p3.wav", duration_sec=4.0, sample_rate=16000, channels=2, base_freq=440.0)
    _write_single_pitch_midi(root / "2018/p3.midi", pitch=67, duration_sec=4.0)

    sample_rate = 16000
    duration = 2.0
    output_divisions = 100

    source = MaestroSource(
        maestro_dir=root,
        output_divisions=output_divisions,
        sample_rate=sample_rate,
        audio_duration=duration,
        split="train",
        include_pedal=True,
    )
    # 3 + 2 + 2 = 7 individual windows indexed across the 3 pieces
    assert len(source) == 7

    # Precompute full-piece decodes for reference
    full_by_entry = {}
    raw_full_audio_by_entry = {}
    for entry_idx, entry in enumerate(source.entries):
        full_by_entry[entry_idx] = load_maestro_entry_windows(
            entry,
            output_divisions=output_divisions,
            sample_rate=sample_rate,
            audio_duration=duration,
            include_pedal=True,
        )
        raw_full_audio_by_entry[entry_idx] = load_maestro_audio(
            entry.audio_path, sample_rate, normalize=False
        )

    # Track SoundFile.read frame counts to prove we never decode an entire multi-window piece
    read_frame_counts = []
    orig_read = sf.SoundFile.read

    def spy_read(self, frames=-1, *args, **kwargs):
        read_frame_counts.append((self.frames, frames))
        return orig_read(self, frames, *args, **kwargs)

    monkeypatch.setattr(sf.SoundFile, "read", spy_read)

    for idx in range(len(source)):
        spec = source.window_spec(idx)
        entry = source.entries[spec.entry_idx]

        # 1) Unnormalized seek+resample must match raw full-piece decode slice in float32
        raw_win = load_maestro_audio_window(
            entry.audio_path,
            sample_rate,
            spec.start_sample,
            spec.samples_to_copy,
            file_sr=spec.file_sr,
            file_frames=spec.file_frames,
            normalize=False,
        )
        raw_ref = raw_full_audio_by_entry[spec.entry_idx][
            :, spec.start_sample : spec.start_sample + spec.samples_to_copy
        ]
        np.testing.assert_allclose(raw_win, raw_ref, rtol=1e-5, atol=1e-5)

        # 2) load_maestro_window (float32) must match full-piece load_maestro_entry_windows slice
        ev_f32, au_f32, ped_f32 = load_maestro_window(
            entry,
            split_idx=spec.split_idx,
            output_divisions=output_divisions,
            sample_rate=sample_rate,
            audio_duration=duration,
            window_spec=spec,
            include_pedal=True,
        )
        full_ev, full_au, full_ped = full_by_entry[spec.entry_idx]
        np.testing.assert_array_equal(ev_f32, full_ev[spec.split_idx])
        np.testing.assert_allclose(au_f32, full_au[spec.split_idx], rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(ped_f32, full_ped[spec.split_idx])

        # 3) MaestroSource[idx] returns a single window in float16 matching the same slice
        ev_item, au_item, ped_item = source[idx]
        assert ev_item.shape == (output_divisions, MIDI_EVENT_VOCCAB_SIZE)
        assert au_item.shape == (2, int(round(sample_rate * duration)))
        assert ped_item.shape == (output_divisions,)
        np.testing.assert_array_equal(ev_item, full_ev[spec.split_idx].astype(np.float16))
        np.testing.assert_allclose(au_item, full_au[spec.split_idx].astype(np.float16), rtol=1e-3, atol=1e-3)
        np.testing.assert_array_equal(ped_item, full_ped[spec.split_idx].astype(np.float16))

    # Every read requested strictly fewer frames than the full piece
    assert len(read_frame_counts) > 0
    assert all(0 < requested < total for total, requested in read_frame_counts)


def test_maestro_batches_mix_multiple_pieces(tmp_path):
    """Window-level shuffling must produce batches containing windows from multiple pieces."""
    root = tmp_path / "maestro-multipiece"
    root.mkdir(parents=True, exist_ok=True)
    pitches = [60, 64, 67, 72]
    rows = []
    for i, pitch in enumerate(pitches):
        rows.append(
            {
                "canonical_composer": f"Composer {i}",
                "canonical_title": f"Piece {i}",
                "split": "train",
                "year": "2018",
                "midi_filename": f"2018/piece_{i}.midi",
                "audio_filename": f"2018/piece_{i}.wav",
                "duration": "8.0",  # 4 windows of 2.0s each -> 16 windows total
            }
        )
        _write_modulated_audio(
            root / f"2018/piece_{i}.wav",
            duration_sec=8.0,
            sample_rate=8000,
            channels=2,
            base_freq=200.0 + 50.0 * i,
        )
        _write_single_pitch_midi(root / f"2018/piece_{i}.midi", pitch=pitch, duration_sec=8.0)

    with open(root / "maestro-v3.0.0.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    loader = create_maestro_dataset_loader(
        maestro_dir=root,
        batch_size=4,
        num_workers=0,
        num_epochs=1,
        split="train",
        sample_rate=8000,
        duration=2.0,
        output_divisions=50,
        seed=123,
    )
    batches = list(loader)
    assert len(batches) == 4  # 16 windows / batch_size 4

    pitch_keys = [p - 21 for p in pitches]
    multi_piece_batches = 0
    total_seen_per_piece = {k: 0 for k in pitch_keys}

    for events_batch, _audio_batch in batches:
        batch_pieces = set()
        for row_idx in range(events_batch.shape[0]):
            active_keys = [k for k in pitch_keys if np.any(events_batch[row_idx, :, FRAME_OFFSET + k] > 0.5)]
            assert len(active_keys) == 1
            batch_pieces.add(active_keys[0])
            total_seen_per_piece[active_keys[0]] += 1
        if len(batch_pieces) > 1:
            multi_piece_batches += 1

    # Every piece contributed all 4 of its windows, and batches mix windows across pieces
    assert all(count == 4 for count in total_seen_per_piece.values())
    assert multi_piece_batches >= 3


def test_mix_batch_iterators_empirical_ratio_without_clamping():
    """Per-sample mixing must hit small ratios like 0.05 at batch_size=8 without clamping to 1/8."""
    def _infinite_tagged(tag: float):
        ev = np.full((4, 4, MIDI_EVENT_VOCCAB_SIZE), tag, dtype=np.float16)
        au = np.full((4, 2, 16), tag, dtype=np.float16)
        while True:
            yield ev, au

    for batch_size, ratio, n_batches in [
        (8, 0.0, 50),
        (8, 0.05, 250),  # old clamp turned this into 1/8 = 0.125
        (8, 0.12, 250),
        (8, 0.25, 100),
        (8, 0.5, 100),
        (8, 0.95, 250),
        (8, 1.0, 50),
        (1, 0.05, 400),
    ]:
        stream = mix_batch_iterators(
            _infinite_tagged(0.0),
            _infinite_tagged(1.0),
            batch_size=batch_size,
            maestro_ratio=ratio,
            seed=17,
        )
        maestro_count = 0
        total_count = 0
        for _ in range(n_batches):
            ev, au = next(stream)
            assert ev.shape == (batch_size, 4, MIDI_EVENT_VOCCAB_SIZE)
            assert au.shape == (batch_size, 2, 16)
            maestro_count += int(np.sum(ev[:, 0, 0] == 1.0))
            total_count += batch_size

        empirical = maestro_count / float(total_count)
        assert empirical == pytest.approx(ratio, abs=0.01)


def test_maestro_augmentation_and_mono_stereo_gating(tmp_path):
    """MAESTRO windows route through TransformSettings while gating pan/channel-switch on mono audio."""
    # 1) Mono-duplicated audio: pan & channel_switch skipped by default, applied when flag is True
    mono_audio = np.ones((16, 2, 64), dtype=np.float32) * 0.75
    events = np.zeros((16, 10, PACKED_TARGET_DIM), dtype=np.float32)
    events[:, 2:5, FRAME_OFFSET + 39] = 1.0
    events[:, 2, ONSET_OFFSET + 39] = 1.0
    events[:, 2:5, VELOCITY_OFFSET + 39] = 0.75
    events[:, :, PEDAL_MASK_INDEX] = 1.0

    stereo_only_cfg = TransformSettings(
        pan_probability=1.0,
        channel_switch_probability=1.0,
        random_erasing_probability=0.0,
        mixup_probability=0.0,
        gain_probability=0.0,
        noise_probability=0.0,
        label_smoothing_alpha=0.02,
        seed=42,
    )

    # Default allow_stereo_augment_on_mono=False -> mono audio untouched by pan/channel-switch,
    # while non-stereo transforms (label smoothing) still apply to binary/triangular heads
    # without altering continuous velocity or pedal_mask.
    ev_blocked, au_blocked = apply_maestro_augmentations(
        events,
        mono_audio,
        stereo_only_cfg,
        is_mono=[True] * 16,
        allow_stereo_augment_on_mono=False,
    )
    np.testing.assert_allclose(au_blocked, mono_audio, atol=1e-6)
    assert float(np.min(ev_blocked[:, :, FRAME_SLICE])) == pytest.approx(0.02, abs=1e-5)
    assert float(np.max(ev_blocked[:, :, FRAME_SLICE])) == pytest.approx(0.98, abs=1e-5)
    np.testing.assert_allclose(ev_blocked[:, :, VELOCITY_SLICE], events[:, :, VELOCITY_SLICE], atol=1e-6)
    np.testing.assert_allclose(ev_blocked[:, :, PEDAL_MASK_INDEX], 1.0, atol=1e-6)

    # Explicit opt-in allow_stereo_augment_on_mono=True -> pan modifies L/R balance on mono audio
    _ev_allowed, au_allowed = apply_maestro_augmentations(
        events,
        mono_audio,
        stereo_only_cfg,
        is_mono=[True] * 16,
        allow_stereo_augment_on_mono=True,
    )
    assert np.any(np.abs(au_allowed[:, 0, :] - au_allowed[:, 1, :]) > 1e-3)

    # Stereo audio with allow_stereo_augment_on_mono=False -> pan/channel-switch DO run
    stereo_audio = np.stack(
        [np.full((16, 64), 0.9, dtype=np.float32), np.full((16, 64), 0.4, dtype=np.float32)],
        axis=1,
    )
    _ev_st, au_st = apply_maestro_augmentations(
        events,
        stereo_audio,
        stereo_only_cfg,
        is_mono=[False] * 16,
        allow_stereo_augment_on_mono=False,
    )
    assert not np.allclose(au_st, stereo_audio, atol=1e-4)

    # Also verify pure-NumPy fallback path (activated when rng is provided) behaves identically
    ev_np_blocked, au_np_blocked = apply_maestro_augmentations(
        events,
        mono_audio,
        stereo_only_cfg,
        is_mono=[True] * 16,
        allow_stereo_augment_on_mono=False,
        rng=np.random.default_rng(0),
    )
    np.testing.assert_allclose(au_np_blocked, mono_audio, atol=1e-6)
    assert float(np.min(ev_np_blocked[:, :, FRAME_SLICE])) == pytest.approx(0.02, abs=1e-5)
    np.testing.assert_allclose(ev_np_blocked[:, :, VELOCITY_SLICE], events[:, :, VELOCITY_SLICE], atol=1e-6)
    np.testing.assert_allclose(ev_np_blocked[:, :, PEDAL_MASK_INDEX], 1.0, atol=1e-6)

    # 2) End-to-end through create_maestro_dataset_loader on mono FLAC vs stereo WAV fixture
    maestro_dir = _create_synthetic_maestro_fixture(tmp_path / "maestro-aug")
    aug_cfg = TransformSettings(
        pan_probability=1.0,
        channel_switch_probability=1.0,
        random_erasing_probability=0.0,
        mixup_probability=0.0,
        gain_probability=1.0,
        noise_probability=0.0,
        label_smoothing_alpha=0.01,
    )
    loader_aug = create_maestro_dataset_loader(
        maestro_dir=maestro_dir,
        batch_size=4,
        num_workers=0,
        num_epochs=1,
        split="train",
        sample_rate=8000,
        duration=2.0,
        output_divisions=50,
        transform_settings=aug_cfg,
        allow_stereo_augment_on_mono=False,
        seed=5,
    )
    ev_aug, au_aug = next(loader_aug)
    assert float(np.min(ev_aug[:, :, FRAME_SLICE])) == pytest.approx(0.01, abs=1e-3)
    assert float(np.max(ev_aug[:, :, FRAME_SLICE])) <= 0.99 + 1e-3
    # pedal_mask must remain exact 1.0 (unsmoothed) on valid frames
    assert np.all(ev_aug[:, :, PEDAL_MASK_INDEX] == 1.0)

    # Verify the mono FLAC window kept L == R (gain scales both channels equally, pan/switch skipped)
    mono_window_matches = [
        i for i in range(au_aug.shape[0]) if np.allclose(au_aug[i, 0], au_aug[i, 1], atol=1e-3)
    ]
    assert len(mono_window_matches) >= 1

    # Verify create_mixed_dataset_loader respects augment_maestro=False vs True
    loader_no_aug = create_mixed_dataset_loader(
        bouncer_dir=None,
        maestro_dir=maestro_dir,
        batch_size=4,
        num_workers=0,
        num_epochs=1,
        maestro_ratio=1.0,
        sample_rate=8000,
        duration=2.0,
        output_divisions=50,
        transform_settings=aug_cfg,
        augment_maestro=False,
        seed=5,
    )
    ev_no_aug, _au_no_aug = next(loader_no_aug)
    assert float(np.min(ev_no_aug[:, :, FRAME_SLICE])) == 0.0
    assert np.all(ev_no_aug[:, :, PEDAL_MASK_INDEX] == 1.0)


def test_maestro_cpu_training_smoke(tmp_path):
    """Run 2 CPU training steps on the synthetic MAESTRO fixture with a tiny DFT model."""
    import equinox as eqx
    import jax
    import optax

    from model import OutputSequenceGenerator, model_config, resolve_config_attention_size
    from rope import precompute_frequencies
    import train as train_module

    maestro_dir = _create_synthetic_maestro_fixture(tmp_path / "maestro-v3.0.0")
    key = jax.random.PRNGKey(0)
    cfg = dict(model_config)
    cfg.update(
        sample_rate=1600,
        dft_fmax=800.0,
        dft_hop_length=5,
        dft_n_fft=64,
        dft_short_n_fft=32,
        dft_backbone_channels=[4, 8],
        dual_axis_dim=16,
        dual_axis_heads=2,
        num_dual_axis_layers=1,
        dual_axis_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 300)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    model_ens, state_ens = make_ens(jax.random.split(key, 1))
    tx = optax.adamw(1e-3)
    opt_state_ens = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(model_ens)

    # Tiny window: 100 samples (0.0625s at 1600 Hz) -> 20 output frames (DFT hop 5)
    sample_rate = 1600
    duration = 100 / sample_rate
    num_frames = 20

    loader = create_maestro_dataset_loader(
        maestro_dir=maestro_dir,
        batch_size=2,
        num_workers=0,
        num_epochs=1,
        split="train",
        sample_rate=sample_rate,
        duration=duration,
        output_divisions=num_frames,
    )

    class DummyWriter:
        def add_scalar(self, *args, **kwargs): pass
        def add_figure(self, *args, **kwargs): pass
        def flush(self): pass

    class DummyCheckpointManager:
        def latest_step(self): return None
        def should_save(self, step): return False

    updated_model, _, _ = train_module.train(
        summary_writer=DummyWriter(),
        model_ensemble=model_ens,
        state_ensemble=state_ens,
        tx=tx,
        data_loader=loader,
        opt_state_ensemble=opt_state_ens,
        checkpoint_manager=DummyCheckpointManager(),
        learning_rate_schedule=lambda s: 1e-3,
        device_mesh=jax.experimental.mesh_utils.create_device_mesh((len(jax.devices()),)),
        num_model_output_frames=num_frames,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=1,
        num_steps=2,
        print_every=1,
        testset_loss_every=100,
        key=key,
    )
    leaves = jax.tree_util.tree_leaves(eqx.filter(updated_model, eqx.is_inexact_array))
    assert all(bool(np.all(np.isfinite(np.asarray(l)))) for l in leaves)



def test_maestro_seeded_augmentation_differs_across_batches():
    """A fixed TransformSettings.seed must not replay identical draws on every MAESTRO batch."""
    settings = TransformSettings(gain_probability=1.0, seed=7)
    rng = np.random.default_rng(0)
    events = np.zeros((4, 10, PACKED_TARGET_DIM), dtype=np.float32)
    batches = [(rng.standard_normal((4, 2, 256)) * 0.3 + 1.0).astype(np.float32) for _ in range(2)]

    gains = []
    for audio in batches:
        _ev, out = apply_maestro_augmentations(events, audio, settings, is_mono=[False] * 4)
        gains.append(out[:, 0, 0] / audio[:, 0, 0])
    assert not np.allclose(gains[0], gains[1])

    # Same batch + same seed stays reproducible
    _ev, again = apply_maestro_augmentations(events, batches[0], settings, is_mono=[False] * 4)
    np.testing.assert_allclose(again[:, 0, 0] / batches[0][:, 0, 0], gains[0])


def test_maestro_per_piece_rms_dynamic_range_parity(tmp_path):
    """Per-piece RMS normalization preserves intra-piece dynamic range and matches eval/full-piece loaders."""
    root = tmp_path / "maestro-dynamic-range"
    root.mkdir(parents=True, exist_ok=True)
    sample_rate = 16000
    duration = 2.0
    output_divisions = 100
    samples_per_window = int(round(sample_rate * duration))

    # 3 windows of 2.0s each: loud (0.8), quiet-above-threshold (0.08), very-quiet-below-threshold (0.025)
    t_win = np.arange(samples_per_window, dtype=np.float64) / float(sample_rate)
    amplitudes = (0.8, 0.08, 0.025)
    left_chunks = []
    right_chunks = []
    for i, amp in enumerate(amplitudes):
        freq = 220.0 * (i + 1)
        left_chunks.append((amp * np.sin(2.0 * np.pi * freq * t_win)).astype(np.float32))
        right_chunks.append((amp * 0.85 * np.cos(2.0 * np.pi * (freq * 1.1) * t_win)).astype(np.float32))
    stereo_raw = np.stack([np.concatenate(left_chunks), np.concatenate(right_chunks)], axis=1)

    audio_path = root / "2018/dynamic_piece.wav"
    midi_path = root / "2018/dynamic_piece.midi"
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(audio_path), stereo_raw, sample_rate)
    _write_single_pitch_midi(midi_path, pitch=60, duration_sec=6.0)

    rows = [
        {
            "canonical_composer": "Dynamic Composer",
            "canonical_title": "Loud Quiet VeryQuiet",
            "split": "train",
            "year": "2018",
            "midi_filename": "2018/dynamic_piece.midi",
            "audio_filename": "2018/dynamic_piece.wav",
            "duration": "6.0",
        }
    ]
    with open(root / "maestro-v3.0.0.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    source = MaestroSource(
        maestro_dir=root,
        output_divisions=output_divisions,
        sample_rate=sample_rate,
        audio_duration=duration,
        split="train",
    )
    assert len(source) == 3
    entry = source.entries[0]

    raw_full = load_maestro_audio(entry.audio_path, sample_rate, normalize=False)
    norm_full = load_maestro_audio(entry.audio_path, sample_rate, normalize=True)
    eval_py_norm = evaluate_module._normalize_stereo_rms(raw_full)
    eval_full = evaluate_module._load_full_audio_fallback(entry.audio_path, sample_rate)
    _entry_ev, entry_au = load_maestro_entry_windows(
        entry,
        output_divisions=output_divisions,
        sample_rate=sample_rate,
        audio_duration=duration,
    )
    piece_scale = compute_maestro_piece_rms_scale(entry.audio_path, sample_rate)
    assert piece_scale > 1.0

    # Always exercise evaluate.py's Python normalizer directly regardless of whether modelutil is installed
    np.testing.assert_allclose(eval_py_norm, norm_full, rtol=1e-6, atol=1e-6)

    # Whole normalized piece has unit RMS
    assert float(np.sqrt(np.mean(norm_full.astype(np.float64) ** 2))) == pytest.approx(1.0, rel=1e-4)

    win_rms = []
    for idx in range(3):
        spec = source.window_spec(idx)
        s0, s1 = spec.start_sample, spec.start_sample + spec.samples_to_copy
        ref_slice = norm_full[:, s0:s1]
        eval_slice = eval_full[:, s0:s1]

        win_audio_auto = load_maestro_audio_window(
            entry.audio_path, sample_rate, s0, spec.samples_to_copy, normalize=True
        )
        win_audio_scaled = load_maestro_audio_window(
            entry.audio_path,
            sample_rate,
            s0,
            spec.samples_to_copy,
            normalize=True,
            rms_scale=piece_scale,
        )
        _ev_win, au_win = load_maestro_window(
            entry,
            split_idx=spec.split_idx,
            output_divisions=output_divisions,
            sample_rate=sample_rate,
            audio_duration=duration,
            window_spec=spec,
        )
        _ev_src, au_src = source[idx]

        np.testing.assert_allclose(entry_au[idx], ref_slice, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(win_audio_auto, ref_slice, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(win_audio_scaled, ref_slice, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(au_win, ref_slice, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(au_src, ref_slice.astype(np.float16), rtol=1e-3, atol=1e-3)
        # evaluate._load_full_audio_fallback may go through modelutil (f16) or soundfile (f32)
        np.testing.assert_allclose(eval_slice, ref_slice, rtol=1e-2, atol=1e-2)

        win_rms.append(float(np.sqrt(np.mean(au_win.astype(np.float64) ** 2))))

    # Quiet 0.08 window stays quiet (RMS well below 1.0, preserving 10x dynamic range vs loud window)
    assert win_rms[0] > 1.0
    assert win_rms[1] < 0.3
    assert win_rms[0] / win_rms[1] == pytest.approx(0.8 / 0.08, rel=1e-3)

    # Very quiet 0.025 window (below 0.05 per-window threshold) IS scaled by the whole-piece factor
    raw_w2_rms = float(
        np.sqrt(np.mean(raw_full[:, 2 * samples_per_window : 3 * samples_per_window].astype(np.float64) ** 2))
    )
    assert win_rms[2] == pytest.approx(raw_w2_rms * piece_scale, rel=1e-4)
    assert win_rms[2] > raw_w2_rms * 2.0
    assert win_rms[0] / win_rms[2] == pytest.approx(0.8 / 0.025, rel=1e-3)


def test_maestro_silent_near_silent_nan_and_early_eof_rms_scale(tmp_path, monkeypatch):
    """Near-silent, silent, non-finite (NaN), and early-EOF pieces return safe RMS scale factors."""
    sample_rate = 16000
    n = sample_rate * 4  # 4.0s
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # 1) Near-silent piece (max_abs = 0.02 <= 0.05) -> scale == 1.0, audio untouched
    quiet_path = tmp_path / "near_silent.wav"
    quiet_wave = (0.02 * np.sin(2.0 * np.pi * 261.63 * t)).astype(np.float32)
    sf.write(str(quiet_path), np.stack([quiet_wave, quiet_wave * 0.9], axis=1), sample_rate)

    assert compute_maestro_piece_rms_scale(quiet_path, sample_rate) == 1.0
    raw_q = load_maestro_audio(quiet_path, sample_rate, normalize=False)
    norm_q = load_maestro_audio(quiet_path, sample_rate, normalize=True)
    win_q = load_maestro_audio_window(quiet_path, sample_rate, 0, sample_rate * 2, normalize=True)
    np.testing.assert_array_equal(norm_q, raw_q)
    np.testing.assert_array_equal(win_q, raw_q[:, : sample_rate * 2])

    # 2) All-zero silent piece -> scale == 1.0
    zero_path = tmp_path / "silent.wav"
    sf.write(str(zero_path), np.zeros((n, 2), dtype=np.float32), sample_rate)
    assert compute_maestro_piece_rms_scale(zero_path, sample_rate) == 1.0

    # 3) Float32 WAV with a NaN sample in a later chunk -> must return 1.0 (not swallowed by max)
    nan_path = tmp_path / "with_nan.wav"
    nan_data = np.stack(
        [
            (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32),
            (0.5 * np.cos(2.0 * np.pi * 440.0 * t)).astype(np.float32),
        ],
        axis=1,
    )
    nan_data[n // 2 + 17, 0] = np.nan
    sf.write(str(nan_path), nan_data, sample_rate, subtype="FLOAT")
    assert compute_maestro_piece_rms_scale(nan_path, sample_rate, chunk_samples=4096) == 1.0
    assert compute_maestro_piece_rms_scale(nan_path, 8000, chunk_samples=2048) == 1.0

    # 4) Early EOF (header/file_frames larger than actual frames) terminates gracefully
    short_path = tmp_path / "short_44k.wav"
    _write_modulated_audio(short_path, duration_sec=2.0, sample_rate=44100, channels=2)
    actual_frames = sf.info(str(short_path)).frames
    exact_scale_native = compute_maestro_piece_rms_scale(short_path, 44100)
    early_eof_native = compute_maestro_piece_rms_scale(
        short_path, 44100, file_frames=actual_frames + 50_000, chunk_samples=8192
    )
    assert early_eof_native == pytest.approx(exact_scale_native, rel=1e-6)

    exact_scale_resamp = compute_maestro_piece_rms_scale(short_path, 16000)
    early_eof_resamp = compute_maestro_piece_rms_scale(
        short_path, 16000, file_frames=actual_frames + 50_000, chunk_samples=4096
    )
    assert early_eof_resamp == pytest.approx(exact_scale_resamp, rel=1e-5)

    # 5) Real truncated FLAC file -> both full-piece decode and streaming RMS / window load reject it
    trunc_flac = tmp_path / "truncated.flac"
    _write_modulated_audio(trunc_flac, duration_sec=4.0, sample_rate=48000, channels=2, base_freq=220.0)
    flac_bytes = trunc_flac.read_bytes()
    trunc_flac.write_bytes(flac_bytes[:-64])
    trunc_midi = tmp_path / "truncated.midi"
    _write_single_pitch_midi(trunc_midi, pitch=60, duration_sec=4.0)
    trunc_entry = load_maestro_metadata_entry_for_test(trunc_flac, trunc_midi)
    with pytest.raises(sf.LibsndfileError):
        load_maestro_audio(trunc_flac, 16000, normalize=True)
    with pytest.raises(sf.LibsndfileError):
        compute_maestro_piece_rms_scale(trunc_flac, 16000)
    with pytest.raises(sf.LibsndfileError):
        load_maestro_window(
            trunc_entry,
            split_idx=0,
            output_divisions=100,
            sample_rate=16000,
            audio_duration=2.0,
        )

    # 6) Simulated clean early EOF where fh.read stops before fh.frames:
    #    - streaming RMS scale matches the exact RMS scale of the decoded prefix
    #    - load_maestro_window restricts pedal_mask / backing_frames to actual_copy
    cutoff_frames = actual_frames // 2
    prefix_raw_native = load_maestro_audio(short_path, 44100, normalize=False)[:, :cutoff_frames]
    expected_prefix_native_scale = float(1.0 / np.sqrt(np.mean(prefix_raw_native.astype(np.float64) ** 2)))

    prefix_path = tmp_path / "short_44k_prefix.wav"
    sf.write(str(prefix_path), prefix_raw_native.T, 44100, subtype="FLOAT")
    prefix_raw_resamp = load_maestro_audio(prefix_path, 16000, normalize=False)
    expected_prefix_resamp_scale = float(1.0 / np.sqrt(np.mean(prefix_raw_resamp.astype(np.float64) ** 2)))

    short_midi = tmp_path / "short_44k.midi"
    _write_single_pitch_midi(short_midi, pitch=60, duration_sec=2.0)
    short_entry = load_maestro_metadata_entry_for_test(short_path, short_midi)

    orig_read = sf.SoundFile.read

    def truncated_read(self, frames=-1, *args, **kwargs):
        pos = self.tell()
        if pos >= cutoff_frames:
            return np.zeros((0, self.channels), dtype=np.float32)
        allow = cutoff_frames - pos
        req = allow if frames < 0 else min(frames, allow)
        return orig_read(self, req, *args, **kwargs)

    monkeypatch.setattr(sf.SoundFile, "read", truncated_read)
    trunc_native = compute_maestro_piece_rms_scale(short_path, 44100, chunk_samples=8192)
    trunc_resamp = compute_maestro_piece_rms_scale(short_path, 16000, chunk_samples=4096)
    assert trunc_native == pytest.approx(expected_prefix_native_scale, rel=1e-6)
    assert trunc_resamp == pytest.approx(expected_prefix_resamp_scale, rel=1e-4)

    # Recoverable short read on a 2.0s window where only ~1.0s (half) is readable ->
    # pedal_mask and active labels must stop at frame 50 (actual_copy), not frame 100 (samples_to_copy)
    short_ev, short_au = load_maestro_window(
        short_entry,
        split_idx=0,
        output_divisions=100,
        sample_rate=44100,
        audio_duration=2.0,
    )
    expected_backing = int(np.ceil((cutoff_frames / float(44100 * 2)) * 100))
    assert expected_backing == 50
    assert np.all(short_ev[:expected_backing, PEDAL_MASK_INDEX] == 1.0)
    assert np.all(short_ev[expected_backing:, PEDAL_MASK_INDEX] == 0.0)
    assert np.all(short_au[:, cutoff_frames:] == 0.0)


def test_maestro_multirate_and_above_nyquist_rms_parity(tmp_path):
    """Streaming RMS scale + window loading match full-piece decode across rates and above-Nyquist energy."""
    target_sr = 16000
    duration = 2.0
    output_divisions = 100

    # 1) 44.1 kHz stereo WAV with strong above-Nyquist (12 kHz) tone + 440 Hz tone
    p_nyq = tmp_path / "nyquist_44k.wav"
    dur_nyq = 5.2
    sr_nyq = 44100
    n_nyq = int(round(dur_nyq * sr_nyq))
    t_nyq = np.arange(n_nyq, dtype=np.float64) / float(sr_nyq)
    # Strong 12 kHz tone (> 8 kHz Nyquist at 16 kHz) that resample_poly removes, plus modulated 440 Hz
    env = np.where(t_nyq < 2.0, 0.25, 0.06)
    l_nyq = (env * np.sin(2.0 * np.pi * 440.0 * t_nyq) + 0.65 * np.sin(2.0 * np.pi * 12000.0 * t_nyq)).astype(
        np.float32
    )
    r_nyq = (env * 0.8 * np.cos(2.0 * np.pi * 550.0 * t_nyq) + 0.65 * np.cos(2.0 * np.pi * 12500.0 * t_nyq)).astype(
        np.float32
    )
    sf.write(str(p_nyq), np.stack([l_nyq, r_nyq], axis=1), sr_nyq)

    # Confirm the 12 kHz tone genuinely made pre-resample RMS much larger than post-resample RMS
    pre_rms = float(np.sqrt(np.mean(np.stack([l_nyq, r_nyq], axis=0).astype(np.float64) ** 2)))
    post_raw = load_maestro_audio(p_nyq, target_sr, normalize=False)
    post_rms = float(np.sqrt(np.mean(post_raw.astype(np.float64) ** 2)))
    assert pre_rms > post_rms * 3.0

    # 2) 48 kHz mono FLAC
    p_48k = tmp_path / "mono_48k.flac"
    _write_modulated_audio(p_48k, duration_sec=4.6, sample_rate=48000, channels=1, base_freq=330.0)

    # 3) 22.05 kHz stereo WAV
    p_22k = tmp_path / "stereo_22k.wav"
    _write_modulated_audio(p_22k, duration_sec=4.4, sample_rate=22050, channels=2, base_freq=260.0)

    # 4) 16 kHz stereo WAV
    p_16k = tmp_path / "stereo_16k.wav"
    _write_modulated_audio(p_16k, duration_sec=4.4, sample_rate=16000, channels=2, base_freq=300.0)

    midi_path = tmp_path / "dummy.midi"
    _write_single_pitch_midi(midi_path, pitch=64, duration_sec=6.0)

    for audio_path in (p_nyq, p_48k, p_22k, p_16k):
        ref_full = load_maestro_audio(audio_path, target_sr, normalize=True)
        raw_full = load_maestro_audio(audio_path, target_sr, normalize=False)
        expected_scale = float(1.0 / np.sqrt(np.mean(raw_full.astype(np.float64) ** 2)))

        scale_default = compute_maestro_piece_rms_scale(audio_path, target_sr)
        scale_small_chunk = compute_maestro_piece_rms_scale(audio_path, target_sr, chunk_samples=4096)
        assert scale_default == pytest.approx(expected_scale, rel=1e-5, abs=1e-5)
        assert scale_small_chunk == pytest.approx(expected_scale, rel=1e-5, abs=1e-5)

        entry = load_maestro_metadata_entry_for_test(audio_path, midi_path)
        _full_ev, full_au = load_maestro_entry_windows(
            entry,
            output_divisions=output_divisions,
            sample_rate=target_sr,
            audio_duration=duration,
        )
        samples_per_window = int(round(target_sr * duration))
        for split_idx in range(full_au.shape[0]):
            s0 = split_idx * samples_per_window
            s1 = min(ref_full.shape[1], s0 + samples_per_window)
            expected_win = np.zeros((2, samples_per_window), dtype=np.float32)
            expected_win[:, : s1 - s0] = ref_full[:, s0:s1]

            _ev_auto, au_auto = load_maestro_window(
                entry,
                split_idx=split_idx,
                output_divisions=output_divisions,
                sample_rate=target_sr,
                audio_duration=duration,
            )
            _ev_cached, au_cached = load_maestro_window(
                entry,
                split_idx=split_idx,
                output_divisions=output_divisions,
                sample_rate=target_sr,
                audio_duration=duration,
                rms_scale=scale_default,
            )
            np.testing.assert_allclose(full_au[split_idx], expected_win, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(au_auto, expected_win, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(au_cached, expected_win, rtol=1e-5, atol=1e-5)


def load_maestro_metadata_entry_for_test(audio_path: Path, midi_path: Path):
    from maestro_dataset import MaestroEntry

    info = sf.info(str(audio_path))
    return MaestroEntry(
        canonical_composer="Test",
        canonical_title=audio_path.stem,
        split="train",
        year=2018,
        midi_path=midi_path,
        audio_path=audio_path,
        duration=float(info.frames) / float(info.samplerate),
        entry_id=audio_path.stem,
    )


def test_maestro_source_caches_piece_rms_scale_and_pickles(tmp_path, monkeypatch):
    """MaestroSource computes each piece's RMS scale at most once and survives pickling."""
    import maestro_dataset as md

    root = tmp_path / "maestro-cache-pickle"
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, sr in enumerate((44100, 48000, 16000)):
        ext = ".flac" if sr == 48000 else ".wav"
        rows.append(
            {
                "canonical_composer": f"Composer {i}",
                "canonical_title": f"Piece {i}",
                "split": "train",
                "year": "2018",
                "midi_filename": f"2018/p_{i}.midi",
                "audio_filename": f"2018/p_{i}{ext}",
                "duration": "6.0",  # 3 windows of 2.0s each
            }
        )
        _write_modulated_audio(
            root / f"2018/p_{i}{ext}",
            duration_sec=6.0,
            sample_rate=sr,
            channels=1 if sr == 48000 else 2,
            base_freq=220.0 + 40.0 * i,
        )
        _write_single_pitch_midi(root / f"2018/p_{i}.midi", pitch=60 + i * 2, duration_sec=6.0)

    with open(root / "maestro-v3.0.0.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    source = MaestroSource(
        maestro_dir=root,
        output_divisions=100,
        sample_rate=16000,
        audio_duration=2.0,
        split="train",
    )
    assert len(source) == 9  # 3 pieces * 3 windows

    calls = []
    orig_compute = md.compute_maestro_piece_rms_scale

    def spy_compute(audio_path, sample_rate, *args, **kwargs):
        calls.append(Path(audio_path).name)
        return orig_compute(audio_path, sample_rate, *args, **kwargs)

    monkeypatch.setattr(md, "compute_maestro_piece_rms_scale", spy_compute)

    assert MaestroSource._MIDI_CACHE_MAXSIZE == 2048

    # Access every window twice -> each of the 3 pieces must compute its RMS scale exactly once
    first_pass = [source[idx] for idx in range(len(source))]
    second_pass = [source[idx] for idx in range(len(source))]
    assert len(calls) == 3
    assert len(set(calls)) == 3
    for (ev1, au1), (ev2, au2) in zip(first_pass, second_pass):
        np.testing.assert_array_equal(ev1, ev2)
        np.testing.assert_array_equal(au1, au2)

    # Pickle and cloudpickle roundtrips (as used by Grain multiprocessing workers):
    # 1) Warm source preserves its computed _rms_scale_cache so workers do 0 recomputation
    import cloudpickle

    for ser_name, dumps_fn, loads_fn in (
        ("pickle", pickle.dumps, pickle.loads),
        ("cloudpickle", cloudpickle.dumps, cloudpickle.loads),
    ):
        restored = loads_fn(dumps_fn(source))
        assert restored._rms_scale_cache == source._rms_scale_cache, ser_name
        assert restored._rms_scale_cache is not source._rms_scale_cache, ser_name
        assert len(restored._rms_scale_cache) == 3, ser_name
        assert len(restored._midi_cache) == 0, ser_name
        calls.clear()
        restored_pass = [restored[idx] for idx in range(len(restored))]
        assert len(calls) == 0, ser_name
        for (ev1, au1), (ev2, au2) in zip(first_pass, restored_pass):
            np.testing.assert_array_equal(ev1, ev2)
            np.testing.assert_array_equal(au1, au2)

    # 2) Cold (lazy) source pickles cleanly with empty cache and lazily computes each piece once
    lazy_source = MaestroSource(
        maestro_dir=root,
        output_divisions=100,
        sample_rate=16000,
        audio_duration=2.0,
        split="train",
    )
    assert lazy_source._rms_scale_cache == {}
    for ser_name, dumps_fn, loads_fn in (
        ("pickle", pickle.dumps, pickle.loads),
        ("cloudpickle", cloudpickle.dumps, cloudpickle.loads),
    ):
        restored_lazy = loads_fn(dumps_fn(lazy_source))
        assert restored_lazy._rms_scale_cache == {}, ser_name
        calls.clear()
        restored_pass = [restored_lazy[idx] for idx in range(len(restored_lazy))]
        restored_repeat = [restored_lazy[idx] for idx in range(len(restored_lazy))]
        assert len(calls) == 3, ser_name
        assert len(set(calls)) == 3, ser_name
        for (ev1, au1), (ev2, au2), (ev3, au3) in zip(first_pass, restored_pass, restored_repeat):
            np.testing.assert_array_equal(ev1, ev2)
            np.testing.assert_array_equal(au1, au2)
            np.testing.assert_array_equal(ev2, ev3)
            np.testing.assert_array_equal(au2, au3)

    # Concurrent cold cache miss on the same piece: two threads hitting windows 0 & 1 simultaneously
    # must serialize per piece and invoke compute_maestro_piece_rms_scale exactly once.
    cold_source = MaestroSource(
        maestro_dir=root,
        output_divisions=100,
        sample_rate=16000,
        audio_duration=2.0,
        split="train",
    )
    assert cold_source.window_spec(0).entry_idx == cold_source.window_spec(1).entry_idx == 0

    concurrent_calls = []
    calls_lock = threading.Lock()
    entered_compute = threading.Event()
    release_compute = threading.Event()

    def gated_compute(audio_path, sample_rate, *args, **kwargs):
        with calls_lock:
            concurrent_calls.append(Path(audio_path).name)
        entered_compute.set()
        release_compute.wait(timeout=5.0)
        return orig_compute(audio_path, sample_rate, *args, **kwargs)

    monkeypatch.setattr(md, "compute_maestro_piece_rms_scale", gated_compute)

    results = {}
    errors = []

    def worker(idx: int) -> None:
        try:
            results[idx] = cold_source[idx]
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t0 = threading.Thread(target=worker, args=(0,))
    t1 = threading.Thread(target=worker, args=(1,))
    t0.start()
    assert entered_compute.wait(timeout=5.0)
    t1.start()
    time.sleep(0.05)
    release_compute.set()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    assert not t0.is_alive() and not t1.is_alive()
    assert not errors
    assert len(concurrent_calls) == 1
    np.testing.assert_array_equal(results[0][1], first_pass[0][1])
    np.testing.assert_array_equal(results[1][1], first_pass[1][1])


def test_maestro_loud_dropped_tail_contributes_to_piece_rms_scale(tmp_path):
    """A loud trailing tail dropped from window indexing still contributes to the piece RMS scale."""
    root = tmp_path / "maestro-loud-tail"
    root.mkdir(parents=True, exist_ok=True)
    sample_rate = 16000
    duration = 2.0
    output_divisions = 100
    n_quiet = int(round(4.0 * sample_rate))
    n_tail = int(round(0.6 * sample_rate))  # 0.6s <= 1.0s half-window -> dropped from window index

    t_q = np.arange(n_quiet, dtype=np.float64) / float(sample_rate)
    t_t = np.arange(n_tail, dtype=np.float64) / float(sample_rate)
    l_q = (0.1 * np.sin(2.0 * np.pi * 220.0 * t_q)).astype(np.float32)
    r_q = (0.1 * np.cos(2.0 * np.pi * 260.0 * t_q)).astype(np.float32)
    l_t = (0.9 * np.sin(2.0 * np.pi * 440.0 * t_t)).astype(np.float32)
    r_t = (0.9 * np.cos(2.0 * np.pi * 550.0 * t_t)).astype(np.float32)
    stereo_raw = np.stack([np.concatenate([l_q, l_t]), np.concatenate([r_q, r_t])], axis=1)

    audio_path = root / "2018/loud_tail.wav"
    midi_path = root / "2018/loud_tail.midi"
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(audio_path), stereo_raw, sample_rate)
    _write_single_pitch_midi(midi_path, pitch=60, duration_sec=4.6)

    rows = [
        {
            "canonical_composer": "Tail Composer",
            "canonical_title": "Quiet Body Loud Dropped Tail",
            "split": "train",
            "year": "2018",
            "midi_filename": "2018/loud_tail.midi",
            "audio_filename": "2018/loud_tail.wav",
            "duration": "4.6",
        }
    ]
    with open(root / "maestro-v3.0.0.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    source = MaestroSource(
        maestro_dir=root,
        output_divisions=output_divisions,
        sample_rate=sample_rate,
        audio_duration=duration,
        split="train",
    )
    # Only the first two 2.0s windows are indexed; the 0.6s tail is dropped
    assert len(source) == 2

    norm_full = load_maestro_audio(audio_path, sample_rate, normalize=True)
    quiet_only_rms = float(np.sqrt(np.mean(np.stack([l_q, r_q], axis=0).astype(np.float64) ** 2)))
    quiet_only_scale = 1.0 / quiet_only_rms
    piece_scale = compute_maestro_piece_rms_scale(audio_path, sample_rate)
    # Loud 0.6s tail significantly increases whole-piece RMS, lowering piece_scale well below quiet_only_scale
    assert piece_scale < quiet_only_scale * 0.5

    _entry_ev, entry_au = load_maestro_entry_windows(
        source.entries[0],
        output_divisions=output_divisions,
        sample_rate=sample_rate,
        audio_duration=duration,
    )
    assert entry_au.shape[0] == 2
    for idx in range(2):
        spec = source.window_spec(idx)
        s0, s1 = spec.start_sample, spec.start_sample + spec.samples_to_copy
        ref_slice = norm_full[:, s0:s1]
        _ev_win, au_win = load_maestro_window(
            source.entries[0],
            split_idx=spec.split_idx,
            output_divisions=output_divisions,
            sample_rate=sample_rate,
            audio_duration=duration,
            window_spec=spec,
        )
        _ev_src, au_src = source[idx]
        np.testing.assert_allclose(entry_au[idx], ref_slice, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(au_win, ref_slice, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(au_src, ref_slice.astype(np.float16), rtol=1e-3, atol=1e-3)
        # Quiet body windows must have RMS well below 1.0 because the loud dropped tail dominated piece RMS
        assert float(np.sqrt(np.mean(au_win.astype(np.float64) ** 2))) < 0.5


def test_maestro_rms_stream_respects_default_chunk_read_bound(tmp_path, monkeypatch):
    """Streaming RMS on a piece longer than DEFAULT_RMS_CHUNK_SAMPLES bounds every sf.SoundFile.read."""
    sample_rate = 16000
    duration_sec = 10.0  # 160,000 samples > DEFAULT_RMS_CHUNK_SAMPLES (65,536)
    audio_path = tmp_path / "long_16k.wav"
    _write_modulated_audio(audio_path, duration_sec=duration_sec, sample_rate=sample_rate, channels=2)
    assert sf.info(str(audio_path)).frames == 160_000
    assert 160_000 > DEFAULT_RMS_CHUNK_SAMPLES

    ref_raw = load_maestro_audio(audio_path, sample_rate, normalize=False)
    expected_scale = float(1.0 / np.sqrt(np.mean(ref_raw.astype(np.float64) ** 2)))

    requested_frames = []
    orig_read = sf.SoundFile.read

    def spy_read(self, frames=-1, *args, **kwargs):
        requested_frames.append(frames)
        return orig_read(self, frames, *args, **kwargs)

    monkeypatch.setattr(sf.SoundFile, "read", spy_read)
    scale = compute_maestro_piece_rms_scale(audio_path, sample_rate)
    assert scale == pytest.approx(expected_scale, rel=1e-6)
    assert len(requested_frames) >= 3  # ceil(160_000 / 65_536) == 3
    assert all(0 < req <= DEFAULT_RMS_CHUNK_SAMPLES for req in requested_frames)


def test_maestro_precompute_rms_and_json_cache(tmp_path, monkeypatch):
    """precompute_rms and rms_cache_path compute scales in parallel, persist across sample rates, and skip recomputation."""
    import maestro_dataset as md

    root = _create_synthetic_maestro_fixture(tmp_path / "maestro-rms-json")
    cache_path = tmp_path / "cache" / "maestro_rms.json"

    calls = []
    orig_compute = md.compute_maestro_piece_rms_scale

    def spy_compute(audio_path, sample_rate, *args, **kwargs):
        calls.append((Path(audio_path).name, int(sample_rate)))
        return orig_compute(audio_path, sample_rate, *args, **kwargs)

    monkeypatch.setattr(md, "compute_maestro_piece_rms_scale", spy_compute)

    # 1) precompute_rms=True with no rms_cache_path computes all pieces upfront in memory without writing files
    mem_source = MaestroSource(
        maestro_dir=root,
        output_divisions=50,
        sample_rate=16000,
        audio_duration=2.0,
        split="train",
        precompute_rms=True,
    )
    assert len(calls) == 2
    assert len(mem_source._rms_scale_cache) == 2
    assert not cache_path.exists()
    calls.clear()
    _ = [mem_source[i] for i in range(len(mem_source))]
    assert len(calls) == 0

    # 2) rms_cache_path computes once and writes JSON
    cached_src_1 = MaestroSource(
        maestro_dir=root,
        output_divisions=50,
        sample_rate=16000,
        audio_duration=2.0,
        split="train",
        rms_cache_path=cache_path,
    )
    assert len(calls) == 2
    assert cache_path.exists()

    # 3) Second source pointing at the same JSON cache makes 0 compute_maestro_piece_rms_scale calls
    calls.clear()
    cached_src_2 = MaestroSource(
        maestro_dir=root,
        output_divisions=50,
        sample_rate=16000,
        audio_duration=2.0,
        split="train",
        rms_cache_path=cache_path,
    )
    assert len(calls) == 0
    assert cached_src_2._rms_scale_cache == cached_src_1._rms_scale_cache
    for i in range(len(cached_src_1)):
        ev1, au1 = cached_src_1[i]
        ev2, au2 = cached_src_2[i]
        np.testing.assert_array_equal(ev1, ev2)
        np.testing.assert_array_equal(au1, au2)

    # 4) Different sample rate computes its own scales and merges into the same JSON without clobbering 16000 Hz
    calls.clear()
    cached_src_8k = MaestroSource(
        maestro_dir=root,
        output_divisions=50,
        sample_rate=8000,
        audio_duration=2.0,
        split="train",
        rms_cache_path=cache_path,
    )
    assert len(calls) == 2
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert "16000" in payload["scales_by_sr"]
    assert "8000" in payload["scales_by_sr"]

    # 5) create_maestro_dataset_loader and create_mixed_dataset_loader forward rms_cache_path
    calls.clear()
    loader = create_mixed_dataset_loader(
        bouncer_dir=None,
        maestro_dir=root,
        batch_size=2,
        num_workers=0,
        num_epochs=1,
        maestro_ratio=1.0,
        sample_rate=16000,
        duration=2.0,
        output_divisions=50,
        rms_cache_path=cache_path,
    )
    _ev, _au = next(loader)
    assert len(calls) == 0


def test_maestro_loader_default_apply_sustain_and_train_cli(tmp_path):
    """create_maestro_dataset_loader / create_mixed_dataset_loader default to apply_sustain=True and train.py exposes the CLI flags."""
    import train as train_module

    maestro_dir = tmp_path / "maestro-sustain-default"
    maestro_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "canonical_composer": "Composer S",
            "canonical_title": "Sustain Default Check",
            "split": "train",
            "year": "2018",
            "midi_filename": "2018/sustain.midi",
            "audio_filename": "2018/sustain.wav",
            "duration": "2.0",
        }
    ]
    with open(maestro_dir / "maestro-v3.0.0.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    _write_sine_audio(maestro_dir / "2018/sustain.wav", duration_sec=2.0, sample_rate=8000, channels=2)
    _write_multitrack_midi(maestro_dir / "2018/sustain.midi")

    e4_key = 64 - 21  # E4 raw [0.5s, 1.0s], sustained to 2.5s (past end of 2.0s window)

    # Default apply_sustain=True via create_mixed_dataset_loader
    ev_default, _ = next(
        create_mixed_dataset_loader(
            bouncer_dir=None,
            maestro_dir=maestro_dir,
            batch_size=1,
            num_workers=0,
            num_epochs=1,
            maestro_ratio=1.0,
            sample_rate=8000,
            duration=2.0,
            output_divisions=100,  # dpf = 0.02s -> frame 50 is t=1.0s
            augment_maestro=False,
        )
    )
    assert ev_default[0, 60, FRAME_OFFSET + e4_key] == 1.0
    assert ev_default[0, 50, OFFSET_OFFSET + e4_key] == 0.0
    assert np.all(ev_default[0, :, PEDAL_MASK_INDEX] == 1.0)
    assert ev_default[0, 60, PEDAL_OFFSET + 2] == 1.0

    # Explicit apply_sustain=False produces raw note-off at t=1.0s (frame 50)
    ev_raw, _ = next(
        create_mixed_dataset_loader(
            bouncer_dir=None,
            maestro_dir=maestro_dir,
            batch_size=1,
            num_workers=0,
            num_epochs=1,
            maestro_ratio=1.0,
            sample_rate=8000,
            duration=2.0,
            output_divisions=100,
            augment_maestro=False,
            apply_sustain=False,
        )
    )
    assert ev_raw[0, 60, FRAME_OFFSET + e4_key] == 0.0
    assert ev_raw[0, 50, OFFSET_OFFSET + e4_key] == pytest.approx(1.0)
    assert np.all(ev_raw[0, :, PEDAL_MASK_INDEX] == 1.0)
    assert ev_raw[0, 60, PEDAL_OFFSET + 2] == 1.0

    # Verify train.py CLI parser defaults, validation, and overrides
    defaults = train_module.parse_args([])
    assert defaults.maestro_apply_sustain is True
    assert defaults.maestro_rms_cache is None
    assert defaults.precompute_maestro_rms is False
    assert defaults.num_steps == 200_000
    assert defaults.warmup_steps == 1000
    assert defaults.checkpoint_every == 20
    assert defaults.print_every == 10
    assert defaults.testset_loss_every == 20
    assert defaults.num_workers == 3

    # Short smoke runs auto-clamp default warmup_steps below --num-steps
    short_run = train_module.parse_args(["--num-steps", "20"])
    assert short_run.num_steps == 20
    assert short_run.warmup_steps == 19
    one_step_run = train_module.parse_args(["--num-steps", "1"])
    assert one_step_run.warmup_steps == 0

    custom = train_module.parse_args([
        "--no-maestro-apply-sustain",
        "--maestro-rms-cache",
        str(tmp_path / "rms.json"),
        "--precompute-maestro-rms",
        "--num-steps",
        "10000",
        "--warmup-steps",
        "500",
        "--checkpoint-every",
        "100",
        "--print-every",
        "50",
        "--testset-loss-every",
        "250",
        "--num-workers",
        "6",
    ])
    assert custom.maestro_apply_sustain is False
    assert custom.maestro_rms_cache == tmp_path / "rms.json"
    assert custom.precompute_maestro_rms is True
    assert custom.num_steps == 10000
    assert custom.warmup_steps == 500
    assert custom.checkpoint_every == 100
    assert custom.print_every == 50
    assert custom.testset_loss_every == 250
    assert custom.num_workers == 6

    # Invalid numeric CLI options must be rejected via parser.error (SystemExit)
    for bad_argv in (
        ["--num-steps", "0"],
        ["--warmup-steps", "-1"],
        ["--checkpoint-every", "0"],
        ["--print-every", "0"],
        ["--testset-loss-every", "0"],
        ["--num-workers", "-1"],
        ["--num-steps", "20", "--warmup-steps", "50"],
        ["--maestro-ratio", "1.5"],
    ):
        with pytest.raises(SystemExit):
            train_module.parse_args(bad_argv)

    # Verify deprecated --xla_gpu_graph_level=0 flag is removed from train.py
    train_src = Path(train_module.__file__).read_text(encoding="utf-8")
    assert "--xla_gpu_graph_level=0" not in train_src


def test_train_configure_worker_rayon_threads(monkeypatch):
    """configure_worker_rayon_threads budgets RAYON_NUM_THREADS per worker without overriding user env."""
    import os
    import train as train_module

    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 32)
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(32)))
    assert train_module.configure_worker_rayon_threads(0) is None
    assert "RAYON_NUM_THREADS" not in os.environ

    budget = train_module.configure_worker_rayon_threads(4)
    assert budget == 8
    assert os.environ["RAYON_NUM_THREADS"] == "8"

    # Explicit user env var must not be overwritten
    monkeypatch.setenv("RAYON_NUM_THREADS", "3")
    assert train_module.configure_worker_rayon_threads(4) is None
    assert os.environ["RAYON_NUM_THREADS"] == "3"


def test_maestro_rms_cache_v2_invalidation_locking_warm_sync_and_compat(tmp_path, monkeypatch):
    """v2 RMS cache validates resolved path + fingerprint, handles bad JSON/versions, locks concurrent saves, syncs warm caches, and loads legacy pickles."""
    import os
    import maestro_dataset as md

    root = _create_synthetic_maestro_fixture(tmp_path / "maestro-rms-v2")
    cache_path = tmp_path / "rms_v2.json"

    calls = []
    orig_compute = md.compute_maestro_piece_rms_scale

    def spy_compute(audio_path, sample_rate, *args, **kwargs):
        calls.append((Path(audio_path).name, int(sample_rate)))
        return orig_compute(audio_path, sample_rate, *args, **kwargs)

    monkeypatch.setattr(md, "compute_maestro_piece_rms_scale", spy_compute)

    src = MaestroSource(
        maestro_dir=root,
        output_divisions=50,
        sample_rate=16000,
        audio_duration=2.0,
        split="train",
        rms_cache_path=cache_path,
    )
    assert len(calls) == 2
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert payload["version"] == 2
    sr_bucket = payload["scales_by_sr"]["16000"]
    wav_key = str((root / "2004/train_piece.wav").resolve())
    assert wav_key in sr_bucket
    assert {"scale", "size", "mtime_ns"} <= set(sr_bucket[wav_key].keys())

    # 1) Modifying an audio file invalidates only that entry
    calls.clear()
    wav_path = root / "2004/train_piece.wav"
    orig_data, orig_sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    sf.write(str(wav_path), orig_data * 0.5, orig_sr)
    st = wav_path.stat()
    os.utime(wav_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    src_mod = MaestroSource(
        maestro_dir=root,
        output_divisions=50,
        sample_rate=16000,
        audio_duration=2.0,
        split="train",
        rms_cache_path=cache_path,
    )
    assert [name for name, _sr in calls] == ["train_piece.wav"]
    assert src_mod._rms_scale_cache[0] == pytest.approx(src._rms_scale_cache[0] * 2.0, rel=1e-2)

    # 2) Switching WAV -> FLAC changes resolved path and invalidates cache entry cleanly
    calls.clear()
    flac_replacement = wav_path.with_suffix(".flac")
    sf.write(str(flac_replacement), orig_data, orig_sr)
    wav_path.unlink()
    src_flac = MaestroSource(
        maestro_dir=root,
        output_divisions=50,
        sample_rate=16000,
        audio_duration=2.0,
        split="train",
        rms_cache_path=cache_path,
    )
    assert [name for name, _sr in calls] == ["train_piece.flac"]
    assert src_flac._rms_scale_cache[0] == pytest.approx(src._rms_scale_cache[0], rel=1e-2)

    # 3) Unknown schema version (e.g. v1 or v99) is ignored cleanly and rewritten as v2
    calls.clear()
    cache_path.write_text(json.dumps({"version": 1, "scales_by_sr": {"16000": {"2004/train_piece": 999.0}}}), encoding="utf-8")
    _ = MaestroSource(
        maestro_dir=root,
        output_divisions=50,
        sample_rate=16000,
        audio_duration=2.0,
        split="train",
        rms_cache_path=cache_path,
    )
    assert len(calls) == 2
    assert json.loads(cache_path.read_text(encoding="utf-8"))["version"] == 2

    # 4) Oversized integer in JSON scale must not raise OverflowError; entry is recomputed
    calls.clear()
    bad_payload = json.loads(cache_path.read_text(encoding="utf-8"))
    flac_key = str(flac_replacement.resolve())
    bad_payload["scales_by_sr"]["16000"][flac_key]["scale"] = 10**400
    cache_path.write_text(json.dumps(bad_payload), encoding="utf-8")
    src_overflow = MaestroSource(
        maestro_dir=root,
        output_divisions=50,
        sample_rate=16000,
        audio_duration=2.0,
        split="train",
        rms_cache_path=cache_path,
    )
    assert [name for name, _sr in calls] == ["train_piece.flac"]
    assert np.isfinite(src_overflow._rms_scale_cache[0])

    # 5) Warm in-memory source writes missing keys to a partial on-disk cache file
    calls.clear()
    partial_cache = tmp_path / "partial_rms.json"
    partial_payload = json.loads(cache_path.read_text(encoding="utf-8"))
    partial_payload["scales_by_sr"]["16000"].pop(flac_key)
    partial_cache.write_text(json.dumps(partial_payload), encoding="utf-8")
    src_overflow.precompute_rms_scales(cache_path=partial_cache)
    assert len(calls) == 0  # already warm in memory
    reloaded_partial = json.loads(partial_cache.read_text(encoding="utf-8"))
    assert flac_key in reloaded_partial["scales_by_sr"]["16000"]

    # 6) Concurrent multi-rate saves preserve both sample-rate buckets without clobbering
    concurrent_cache = tmp_path / "concurrent_rms.json"
    src_16k = MaestroSource(maestro_dir=root, output_divisions=50, sample_rate=16000, audio_duration=2.0, split="train", precompute_rms=True)
    src_8k = MaestroSource(maestro_dir=root, output_divisions=50, sample_rate=8000, audio_duration=2.0, split="train", precompute_rms=True)
    barrier = threading.Barrier(2)
    errors = []

    def save_loop(s: MaestroSource) -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(5):
                s._save_rms_cache_file(concurrent_cache)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=save_loop, args=(src_16k,))
    t2 = threading.Thread(target=save_loop, args=(src_8k,))
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)
    assert not errors
    merged = json.loads(concurrent_cache.read_text(encoding="utf-8"))
    assert "16000" in merged["scales_by_sr"]
    assert "8000" in merged["scales_by_sr"]
    assert len(merged["scales_by_sr"]["16000"]) == 2
    assert len(merged["scales_by_sr"]["8000"]) == 2

    # 7) Pre-commit pickle lacking rms_cache_path attribute unpickles cleanly and supports precompute_rms_scales()
    legacy_state = src_16k.__getstate__()
    legacy_state.pop("rms_cache_path", None)
    legacy_state["_rms_scale_cache"] = {}
    legacy_obj = MaestroSource.__new__(MaestroSource)
    legacy_obj.__setstate__(legacy_state)
    assert legacy_obj.rms_cache_path is None
    scales = legacy_obj.precompute_rms_scales()
    assert len(scales) == 2


def test_parsed_midi_sustain_extended_label_notes_cached(tmp_path):
    """ParsedMidi caches sustain_extended_label_notes() so repeated window queries do not rescan notes/pedals."""
    midi_path = tmp_path / "cached_sustain.midi"
    _write_multitrack_midi(midi_path)
    parsed = parse_midi_file(midi_path)
    assert parsed._sustain_extended_label_notes is None

    first = parsed.sustain_extended_label_notes()
    cached_tuple = parsed._sustain_extended_label_notes
    assert cached_tuple is not None
    assert len(first) == 3

    # Mutating the returned list must not corrupt the cached tuple
    first.clear()
    second = parsed.sustain_extended_label_notes()
    assert len(second) == 3
    assert parsed._sustain_extended_label_notes is cached_tuple

    # Repeated to_frame_events(..., apply_sustain=True) calls reuse the exact cached tuple
    f0 = parsed.to_frame_events(num_frames=50, start_frame=0, duration_per_frame=0.02, apply_sustain=True)
    f1 = parsed.to_frame_events(num_frames=50, start_frame=50, duration_per_frame=0.02, apply_sustain=True)
    assert parsed._sustain_extended_label_notes is cached_tuple
    assert f0.shape == (50, PACKED_TARGET_DIM)
    assert f1.shape == (50, PACKED_TARGET_DIM)

    # Pickle roundtrip preserves functionality
    unpickled = pickle.loads(pickle.dumps(parsed))
    assert unpickled.sustain_extended_label_notes() == second
