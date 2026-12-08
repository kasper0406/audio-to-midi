import csv
import json

import jax
import mido
import numpy as np
import pytest
from scipy.signal import resample_poly
import soundfile as sf

import evaluate
from audio_to_midi_dataset import AudioToMidiDatasetLoader
from eval_metrics import evaluate_notes
from labels import (
    ONSET_SLICE,
    PACKED_TARGET_DIM,
    PEDAL_MASK_INDEX,
    PEDAL_SLICE,
    parse_events_csv,
    parse_midi_file,
)
from scripts.prepare_logic_dataset import HELD_OUT_TIMBRES, main


TICKS_PER_SECOND = 2048  # 500,000 µs/beat at 1,024 ticks/beat.


def make_pair(directory, name, duration, events, extension="aif", rate=48_000):
    directory.mkdir(exist_ok=True)
    time = np.arange(rate * duration) / rate
    audio = np.column_stack((0.3 * np.sin(2 * np.pi * 440 * time), 0.2 * np.cos(2 * np.pi * 311 * time)))
    audio_format = "AIFF" if extension == "aif" else extension.upper()
    sf.write(directory / f"{name}.{extension}", audio, rate, format=audio_format, subtype="PCM_16")
    midi = mido.MidiFile(ticks_per_beat=TICKS_PER_SECOND // 2)
    track = midi.add_track()
    previous = 0
    for seconds, message in sorted(events, key=lambda event: event[0]):
        tick = round(seconds * TICKS_PER_SECOND)
        track.append(message.copy(time=tick - previous))
        previous = tick
    track.append(mido.MetaMessage("end_of_track", time=duration * TICKS_PER_SECOND - previous))
    midi.save(directory / f"{name}.mid")


def note(start, end, pitch, velocity=77):
    return [
        (start, mido.Message("note_on", note=pitch, velocity=velocity)),
        (end, mido.Message("note_on", note=pitch, velocity=0)),
    ]


def pedal(seconds, value):
    return seconds, mido.Message("control_change", control=64, value=value)


def run_converter(source, output, *options):
    main(["--input-dir", str(source), "--output-dir", str(output), *options])
    return json.loads((output / "manifest.json").read_text())


def test_boundary_timing_and_bouncer_round_trip(tmp_path, monkeypatch):
    source, output = tmp_path / "source", tmp_path / "dataset"
    precise_onset = 3 + 1 / TICKS_PER_SECOND
    make_pair(
        source, "Piano & Room", 9,
        [
            *note(1, 2.75, 58),
            *note(2, 2.25, 21),
            *note(precise_onset, 7.25, 108),
            *note(7, 7.5, 65),
            pedal(1.75, 95), pedal(2.5, 42),
            pedal(6.75, 127), pedal(7.5, 0),
        ],
    )
    manifest = run_converter(source, output, "--layout", "eval-all", "--start-sec", "2", "--end-sec", "7")
    root = output / "eval_all"
    [(name, audio_path, csv_path)] = evaluate.discover_dataset_samples(root)
    assert name.split("/")[0] == "piano-room"
    assert AudioToMidiDatasetLoader.load_sample_names(root) == [name]
    assert manifest["chunks"][0]["note_count"] == 2
    assert manifest["chunks"][0]["pedal_count"] == 2

    notes, pedals, has_pedal = parse_events_csv(csv_path)
    assert has_pedal
    assert [(n.midi_key, n.onset_sec, n.offset_sec, n.midi_velocity) for n in notes] == [
        (21, 0.0, 0.25, 77),
        (108, precise_onset - 2, 5.0, 77),
    ]
    assert [(p.onset_sec, p.offset_sec, p.value) for p in pedals] == [
        (0.0, 0.5, 95 / 127), (4.75, 5.0, 1.0),
    ]
    with csv_path.open(newline="") as file:
        assert next(csv.reader(file)) == ["time", "duration", "key", "velocity", "event_type"]
    with csv_path.with_suffix(".pedal.csv").open(newline="") as file:
        assert next(csv.reader(file)) == ["time", "duration", "value"]

    assert jax.default_backend() == "cpu"
    targets, windows, _ = AudioToMidiDatasetLoader.load_samples(root, 500, [name], 16_000, 5, skip_cache=True)
    assert windows.shape == (1, 2, 80_000)
    assert not np.array_equal(windows[:, 0], windows[:, 1])
    assert targets.shape == (1, 500, PACKED_TARGET_DIM)
    assert np.isfinite(targets).all()
    assert (targets[..., PEDAL_MASK_INDEX] == 1).all()
    assert targets[0, 0, PEDAL_SLICE][-1] == 1
    assert targets[0, 0, ONSET_SLICE][0] == 1
    assert not targets[..., ONSET_SLICE][..., 58 - 21].any()

    def evaluate_reference(model, state, path, ref_notes, **kwargs):
        assert path == audio_path
        assert evaluate._load_full_audio_fallback(path, 16_000).shape == (2, 80_000)
        assert ref_notes.intervals.tolist() == [[0.0, 0.5], [precise_onset - 2, 5.0]]
        return evaluate_notes(ref_notes, ref_notes)

    report = tmp_path / "report.json"
    monkeypatch.setattr(evaluate, "load_newest_checkpoint", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(evaluate, "evaluate_sample", evaluate_reference)
    evaluate.main([str(root), "--dataset-format", "bouncer", "--eval-workers", "0", "--json-out", str(report)])
    report_data = json.loads(report.read_text())
    assert report_data["dataset_format"] == "bouncer"
    assert list(report_data["per_sample"]) == [name]


def test_oor_filter_catches_pedal_carry_and_never_folds(tmp_path):
    source = tmp_path / "source"
    make_pair(
        source, "Piano", 8,
        [
            *note(0.5, 1, 60), *note(1.5, 1.75, 20),
            pedal(1.625, 64), pedal(2.75, 0),
            *note(4.5, 5, 109), *note(6.25, 6.5, 67),
        ],
    )
    common = ("--layout", "eval-all", "--end-sec", "8", "--chunk-sec", "2")
    clean = run_converter(source, tmp_path / "clean", *common, "--max-oor-notes-per-chunk", "0")
    assert [c["status"] for c in clean["chunks"]] == ["skipped_oor"] * 3 + ["written"]
    assert [c["oor_onsets_in_chunk"] for c in clean["chunks"]] == [1, 0, 1, 0]
    assert [c["oor_notes_overlapping_chunk"] for c in clean["chunks"]] == [1, 1, 1, 0]
    assert clean["summary"]["eval_all"]["dropped_oor_note_onsets"] == 2
    assert len(evaluate.discover_dataset_samples(tmp_path / "clean" / "eval_all")) == 1

    tolerant = run_converter(source, tmp_path / "tolerant", *common, "--max-oor-notes-per-chunk", "1")
    assert tolerant["summary"]["eval_all"]["dropped_oor_note_onsets_in_written_chunks"] == 2
    pitches = []
    for _, _, csv_path in evaluate.discover_dataset_samples(tmp_path / "tolerant" / "eval_all"):
        notes, _, _ = parse_events_csv(csv_path)
        pitches.extend(n.midi_key for n in notes)
        with csv_path.open(newline="") as file:
            assert all(21 <= int(row["key"]) <= 108 for row in csv.DictReader(file))
    assert pitches == [60, 67]
    parsed, _, _ = parse_midi_file(source / "Piano.mid")
    assert [n.midi_key for n in parsed] == [60, 67]


@pytest.mark.parametrize("extension", ["flac", "wav"])
def test_resampling_preserves_alignment_at_fractional_boundaries(tmp_path, extension):
    source, output = tmp_path / "source", tmp_path / "dataset"
    make_pair(source, "Piano", 2, [], extension=extension, rate=44_100)
    run_converter(
        source, output, "--layout", "eval-all", "--audio-format", extension,
        "--start-sec", "0.53125", "--end-sec", "1.53125", "--chunk-sec", "0",
    )
    [(_, audio_path, csv_path)] = evaluate.discover_dataset_samples(output / "eval_all")
    assert audio_path.suffix == f".{extension}"
    audio, rate = sf.read(audio_path, dtype="float32")
    full, _ = sf.read(source / f"Piano.{extension}", dtype="float32")
    resampled = resample_poly(full, 160, 441, axis=0)
    assert rate == 16_000
    np.testing.assert_allclose(audio, resampled[8500:24500], atol=1 / 32768, rtol=0)
    assert parse_events_csv(csv_path) == ([], [], True)


def test_split_blocks_and_held_out_timbres(tmp_path):
    source, output = tmp_path / "source", tmp_path / "dataset"
    for index, name in enumerate(("Seen Piano", *HELD_OUT_TIMBRES)):
        jitter = index / 256
        make_pair(source, name, 12, [
            *note(2 + jitter, 2.5, 60),
            *note(4 + jitter, 4.125, 61),
            *note(6 + jitter, 6.5, 62),
            *note(8 + jitter, 8.125, 63),
            *note(10 + jitter, 10.5, 64),
        ])
    manifest = run_converter(
        source, output, "--end-sec", "12", "--chunk-sec", "0",
        "--split-start-sec", "0", "--val-start-sec", "4", "--test-start-sec", "8", "--split-guard-sec", "0.25",
    )
    assert manifest["split_hygiene"]["eval_all_overlaps_split"]
    assert manifest["split_hygiene"]["effective_time_blocks_sec"] == {
        "train": [0.0, 3.75], "val": [4.25, 7.75], "test": [8.25, 12.0],
    }
    assert len(evaluate.discover_dataset_samples(output / "eval_all")) == 4
    for split, expected_timbres, expected_pitch in (
        ("train", ["Seen Piano"], 60),
        ("val", ["Seen Piano"], 62),
        ("test", list(HELD_OUT_TIMBRES), 64),
    ):
        summary = manifest["summary"][f"split/{split}"]
        assert summary["timbres_written"] == expected_timbres
        samples = evaluate.discover_dataset_samples(output / "split" / split)
        assert len(samples) == len(expected_timbres)
        for _, _, csv_path in samples:
            notes, _, _ = parse_events_csv(csv_path)
            assert [n.midi_key for n in notes] == [expected_pitch]


def test_split_rejects_sustained_notes_crossing_guard(tmp_path, capsys):
    source, output = tmp_path / "source", tmp_path / "dataset"
    make_pair(source, "Piano", 12, [
        *note(2.5, 3, 60), pedal(2.75, 127), pedal(5, 0),
    ])
    with pytest.raises(SystemExit) as error:
        run_converter(
            source, output, "--layout", "split", "--end-sec", "12", "--split-start-sec", "0",
            "--val-start-sec", "4", "--test-start-sec", "8", "--split-guard-sec", "0.25",
        )
    assert error.value.code == 2
    assert "a sustained note spans the train/val gap" in capsys.readouterr().err
    assert not output.exists()


def test_refuses_to_write_beneath_source(tmp_path, capsys):
    source = tmp_path / "source"
    source.mkdir()
    with pytest.raises(SystemExit) as error:
        run_converter(source, source / "conversion")
    assert error.value.code == 2
    assert "Output must be outside the input directory" in capsys.readouterr().err
    assert list(source.iterdir()) == []
