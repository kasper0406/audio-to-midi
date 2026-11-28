import csv
import json
import sys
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
from audio_to_midi_dataset import AudioToMidiDatasetLoader, MIDI_EVENT_VOCCAB_SIZE
from maestro_dataset import (
    MaestroSource,
    create_maestro_dataset_loader,
    create_mixed_dataset_loader,
    is_maestro_dir,
    load_maestro_entry_windows,
    load_maestro_metadata,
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

    # Frame conversion: 50 fps (dpf = 0.02s), 150 frames (3.0s)
    frames = parsed.to_frame_events(num_frames=150, start_frame=0, duration_per_frame=0.02)
    assert frames.shape == (150, MIDI_EVENT_VOCCAB_SIZE)
    c4_key = 60 - 21
    e4_key = 64 - 21
    assert frames[0, c4_key] == pytest.approx(1.0)
    # Re-attack at frame 25 (0.5s) forces frame 24 to 0.0 and frame 25 to 1.0
    assert frames[24, c4_key] == 0.0
    assert frames[25, c4_key] == pytest.approx(1.0)
    assert frames[25, e4_key] == pytest.approx(1.0)
    # Sustain floor 0.6 at frame 49 (0.98s)
    assert frames[49, e4_key] >= 0.6
    assert frames[50, e4_key] == 0.0

    # Pedal frame rasterization
    pedal_cont = parsed.to_pedal_frames(num_frames=150, start_frame=0, duration_per_frame=0.02)
    assert pedal_cont.shape == (150,)
    assert np.all(pedal_cont[:25] == 0.0)
    assert np.allclose(pedal_cont[25:125], 1.0)
    assert np.all(pedal_cont[125:] == 0.0)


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

    def fake_bouncer_load(dataset_dir, samples, sr, dur, num_frames, skip_cache):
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


def test_evaluate_maestro_test_split_smoke(tmp_path, monkeypatch):
    maestro_dir = _create_synthetic_maestro_fixture(tmp_path / "maestro-v3.0.0")
    dpf = 0.02  # 50 fps

    # Decoder outputs exact raw notes from _write_multitrack_midi:
    # C4 [0.0, 0.5] -> frames 0..25, C4 [0.5, 1.5] -> frames 25..75, E4 [0.5, 1.0] -> frames 25..50
    def fake_predict_and_stitch(model, state, windows, window_duration, overlap=0.5):
        num_frames = int(round(window_duration / dpf))
        probs = np.zeros((num_frames, MIDI_EVENT_VOCCAB_SIZE), dtype=np.float32)
        probs[0:25, 60 - 21] = 0.9
        probs[25:75, 60 - 21] = 0.9
        probs[25:50, 64 - 21] = 0.9
        return probs[None, ...], probs, dpf

    def fake_extract_events(probs):
        return [
            (0, 60 - 21, 25, 7),
            (25, 60 - 21, 50, 7),
            (25, 64 - 21, 25, 7),
        ]

    # Without sustain extension: exact 1.0 onset & onset+offset F1
    summary, per_sample = evaluate_module.evaluate_maestro_split(
        model=None,
        state=None,
        maestro_dir=maestro_dir,
        split="test",
        apply_sustain=False,
        predict_fn=fake_predict_and_stitch,
        extract_events_fn=fake_extract_events,
    )
    assert list(per_sample.keys()) == ["2018/test_piece"]
    assert summary.note_onset_f1 == pytest.approx(1.0)
    assert summary.note_onset_offset_f1 == pytest.approx(1.0)
    assert summary.frame_f1 == pytest.approx(1.0)

    # With sustain extension: E4 & second C4 extend to 2.5s -> onset F1 stays 1.0, onset+offset drops to 1/3
    summary_sus, _ = evaluate_module.evaluate_maestro_split(
        model=None,
        state=None,
        maestro_dir=maestro_dir,
        split="test",
        apply_sustain=True,
        predict_fn=fake_predict_and_stitch,
        extract_events_fn=fake_extract_events,
    )
    assert summary_sus.note_onset_f1 == pytest.approx(1.0)
    assert summary_sus.note_onset_offset_f1 == pytest.approx(1.0 / 3.0)

    # Exercise evaluate.py CLI auto-detection on MAESTRO test split
    json_out = tmp_path / "maestro_eval.json"
    monkeypatch.setattr(evaluate_module, "load_newest_checkpoint", lambda p: (None, None))
    monkeypatch.setattr(evaluate_module, "predict_and_stitch", fake_predict_and_stitch)
    monkeypatch.setattr(evaluate_module.modelutil, "extract_events", fake_extract_events, raising=False)

    evaluate_module.main([str(maestro_dir), "--split", "test", "--checkpoint", str(tmp_path), "--json-out", str(json_out)])
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["dataset_format"] == "maestro"
    assert report["split"] == "test"
    assert report["num_samples"] == 1
    assert report["summary"]["note_onset_f1"] == pytest.approx(1.0)


def test_maestro_cpu_training_smoke(tmp_path):
    """Run 2 CPU training steps on the synthetic MAESTRO fixture with a tiny raw-audio model."""
    import equinox as eqx
    import jax
    import optax

    from model import OutputSequenceGenerator, model_config
    from rope import precompute_frequencies
    import train as train_module

    maestro_dir = _create_synthetic_maestro_fixture(tmp_path / "maestro-v3.0.0")
    key = jax.random.PRNGKey(0)
    cfg = dict(model_config)
    cfg.update(
        dims=[4],
        depths=[1],
        num_transformer_layers=1,
        num_transformer_heads=2,
        attention_size=8,
        compressed_attention_q_size=8,
        compressed_attention_kv_size=8,
        transformer_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    rope = precompute_frequencies(cfg["attention_size"], 300)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    model_ens, state_ens = make_ens(jax.random.split(key, 1))
    tx = optax.adamw(1e-3)
    opt_state_ens = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(model_ens)

    # Tiny window: 100 samples (0.0625s at 1600 Hz) -> 20 output frames (stem stride 5)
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

