import sys
import types
from pathlib import Path

if "modelutil" not in sys.modules:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

import numpy as np
import pytest

import audio_to_midi_dataset
import grain_loader
from audio_to_midi_dataset import AudioToMidiDatasetLoader, MIDI_EVENT_VOCCAB_SIZE, MODEL_AUDIO_LENGTH
from grain_loader import AudioToMidiSource, create_dataset_loader, rebatch_chunks


def _install_fake_dataset(monkeypatch, file_windows: dict[str, int], sample_rate=100, duration=1.0, output_divisions=5):
    """Patch sample listing and Rust loader to return uniquely tagged windows per file."""
    sample_len = int(sample_rate * duration)
    names = sorted(file_windows.keys())

    monkeypatch.setattr(AudioToMidiDatasetLoader, "load_sample_names", classmethod(lambda cls, d: list(names)))

    def fake_load_events_and_audio(dataset_dir, samples, sr, dur, num_frames, skip_cache, apply_sustain=True):
        audio_list = []
        event_list = []
        name_list = []
        for sample in samples:
            file_id = int(sample.split("_")[1])
            for w in range(file_windows[sample]):
                tag = float(file_id * 10 + w)
                audio_list.append(np.full((2, sample_len), tag, dtype=np.float32))
                event_list.append(np.full((num_frames, MIDI_EVENT_VOCCAB_SIZE), tag, dtype=np.float32))
                name_list.append(f"{sample}+{w}")
        return audio_list, event_list, name_list

    monkeypatch.setattr(audio_to_midi_dataset.modelutil, "load_events_and_audio", fake_load_events_and_audio, raising=False)


def test_grain_loader_does_not_drop_multi_window_files(monkeypatch):
    """64 files x 4 windows = 256 windows at batch_size=64 must yield all 256 windows (4 batches), not 64."""
    file_windows = {f"file_{i:03d}": 4 for i in range(64)}
    _install_fake_dataset(monkeypatch, file_windows)

    loader = create_dataset_loader(
        dataset_dir=Path("/fake"),
        batch_size=64,
        num_workers=0,
        num_epochs=1,
        sample_rate=100,
        duration=1.0,
        output_divisions=5,
        mini_batch_size=16,
    )
    batches = list(loader)
    assert len(batches) == 4

    seen_tags = set()
    for events, audio in batches:
        assert events.shape == (64, 5, MIDI_EVENT_VOCCAB_SIZE)
        assert audio.shape == (64, 2, 100)
        assert events.dtype == np.float16
        assert audio.dtype == np.float16
        for row_idx in range(events.shape[0]):
            assert events[row_idx, 0, 0] == audio[row_idx, 0, 0]
            seen_tags.add(float(events[row_idx, 0, 0]))

    expected_tags = {float(i * 10 + w) for i in range(64) for w in range(4)}
    assert seen_tags == expected_tags


def test_grain_source_len_includes_trailing_files(monkeypatch):
    """AudioToMidiSource.__len__ must ceil-divide so trailing < mini_batch_size files are not dropped."""
    # 5 files < mini_batch_size=16 previously gave len == 0
    file_windows = {f"file_{i:03d}": 3 for i in range(5)}
    _install_fake_dataset(monkeypatch, file_windows)

    src = AudioToMidiSource(Path("/fake"), output_divisions=5, sample_rate=100, audio_duration=1.0, mini_batch_size=16)
    assert len(src) == 1

    loader = create_dataset_loader(
        dataset_dir=Path("/fake"),
        batch_size=5,
        num_workers=0,
        num_epochs=1,
        sample_rate=100,
        duration=1.0,
        output_divisions=5,
        mini_batch_size=16,
    )
    batches = list(loader)
    assert len(batches) == 3  # 5 files * 3 windows = 15 windows -> 3 batches of 5


def test_rebatch_chunks_skips_empty_chunks_and_preserves_order():
    chunks = [
        (np.zeros((0, 4), dtype=np.float16), np.zeros((0, 2), dtype=np.float16)),
        (np.arange(12, dtype=np.float16).reshape(3, 4), np.arange(6, dtype=np.float16).reshape(3, 2)),
        (np.arange(12, 32, dtype=np.float16).reshape(5, 4), np.arange(6, 16, dtype=np.float16).reshape(5, 2)),
    ]
    batches = list(rebatch_chunks(iter(chunks), batch_size=3, drop_remainder=False))
    assert [e.shape[0] for e, _ in batches] == [3, 3, 2]
    assert all(e.dtype == np.float16 and a.dtype == np.float16 for e, a in batches)
    concat_e = np.concatenate([e for e, _ in batches], axis=0)
    assert np.array_equal(concat_e, np.arange(32, dtype=np.float16).reshape(8, 4))


def test_load_and_slice_full_audio_short_clip(monkeypatch):
    """Audio shorter than overlap must still produce 1 padded window rather than crashing."""
    short_audio = np.ones((2, 100), dtype=np.float32)  # 6.25ms << 0.25s overlap
    monkeypatch.setattr(audio_to_midi_dataset.modelutil, "load_full_audio", lambda fn, sr: short_audio, raising=False)

    windowed, duration = AudioToMidiDatasetLoader.load_and_slice_full_audio(Path("/fake.wav"), overlap=0.25)
    assert duration == MODEL_AUDIO_LENGTH
    assert windowed.shape == (1, 2, round(MODEL_AUDIO_LENGTH * AudioToMidiDatasetLoader.SAMPLE_RATE))
    assert np.all(windowed[0, :, :100] == 1.0)
    assert np.all(windowed[0, :, 100:] == 0.0)


def test_load_sample_names_supports_wav_flac_and_ignores_pedal_sidecars(tmp_path):
    """load_sample_names must discover .aac/.aif/.wav/.flac files and ignore .pedal.csv sidecars."""
    sub = tmp_path / "piano_a"
    sub.mkdir()
    for rel, ext in [
        ("track_aac", ".aac"),
        ("track_aif", ".aif"),
        ("piano_a/track_wav", ".wav"),
        ("piano_a/track_flac", ".flac"),
    ]:
        (tmp_path / f"{rel}{ext}").write_bytes(b"")
        (tmp_path / f"{rel}.csv").write_text("time,duration,key,velocity\n0.1,0.5,60,80\n")
        (tmp_path / f"{rel}.pedal.csv").write_text("time,duration,value\n0.1,0.5,1.0\n")

    names = AudioToMidiDatasetLoader.load_sample_names(tmp_path)
    assert names == [
        "piano_a/track_flac",
        "piano_a/track_wav",
        "track_aac",
        "track_aif",
    ]


def test_load_samples_wav_and_flac_with_pedal_sidecar_end_to_end(tmp_path):
    """Compiled modelutil.load_events_and_audio resolves .wav/.flac audio and loads .pedal.csv sidecars."""
    import shutil
    import soundfile as sf
    from labels import FRAME_OFFSET, PEDAL_MASK_INDEX, PEDAL_OFFSET

    if not hasattr(audio_to_midi_dataset.modelutil, "load_events_and_audio"):
        pytest.skip("Compiled modelutil extension not available")
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not available")

    sr = 16000
    dur = 2.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
    wave = 0.25 * np.sin(2.0 * np.pi * 261.63 * t)
    stereo = np.stack([wave, wave * 0.9], axis=1)

    for stem, ext in [("bouncer_wav", ".wav"), ("bouncer_flac", ".flac")]:
        sf.write(str(tmp_path / f"{stem}{ext}"), stereo, sr)
        (tmp_path / f"{stem}.csv").write_text("time,duration,key,velocity\n0.2,0.6,60,90\n")
        (tmp_path / f"{stem}.pedal.csv").write_text("time,duration,value\n0.2,1.0,1.0\n")

    names = AudioToMidiDatasetLoader.load_sample_names(tmp_path)
    assert names == ["bouncer_flac", "bouncer_wav"]

    events, audio, loaded_names = AudioToMidiDatasetLoader.load_samples(
        tmp_path,
        num_model_output_frames=100,
        samples=names,
        sample_rate=sr,
        audio_duration=dur,
        skip_cache=True,
    )
    assert len(loaded_names) == 2
    assert audio.shape == (2, 2, int(sr * dur))
    assert events.shape == (2, 100, MIDI_EVENT_VOCCAB_SIZE)
    assert np.all(np.isfinite(audio))
    # C4 (MIDI 60 -> key 39) active around t=0.4s (frame 20), pedal active & pedal_mask == 1.0
    assert np.all(events[:, 20, FRAME_OFFSET + (60 - 21)] == 1.0)
    assert np.all(events[:, 20, PEDAL_OFFSET + 2] == 1.0)
    assert np.all(events[:, :, PEDAL_MASK_INDEX] == 1.0)


def test_load_sample_names_preserves_pedal_stem_and_rejects_ambiguity(tmp_path):
    """Valid `*.pedal.<ext>` audio samples stay discoverable while ambiguous sidecar collisions raise ValueError."""
    # 1) Valid `take.pedal.aif` + `take.pedal.csv` (no `take.aif`) must be preserved as sample "take.pedal"
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    (clean_dir / "take.pedal.aif").write_bytes(b"")
    (clean_dir / "take.pedal.csv").write_text("time,duration,key,velocity\n0.1,0.5,60,80\n")
    (clean_dir / "other.wav").write_bytes(b"")
    (clean_dir / "other.csv").write_text("time,duration,key,velocity\n0.1,0.5,60,80\n")
    (clean_dir / "other.pedal.csv").write_text("time,duration,value\n0.1,0.5,1.0\n")

    assert AudioToMidiDatasetLoader.load_sample_names(clean_dir) == ["other", "take.pedal"]

    # 2) Both `take.aif` and `take.pedal.aif` alongside `take.pedal.csv` is ambiguous -> clear ValueError
    ambig_dir = tmp_path / "ambig"
    ambig_dir.mkdir()
    (ambig_dir / "take.aif").write_bytes(b"")
    (ambig_dir / "take.csv").write_text("time,duration,key,velocity\n0.1,0.5,60,80\n")
    (ambig_dir / "take.pedal.aif").write_bytes(b"")
    (ambig_dir / "take.pedal.csv").write_text("time,duration,key,velocity\n0.1,0.5,60,80\n")

    with pytest.raises(ValueError, match="Ambiguous pedal sidecar"):
        AudioToMidiDatasetLoader.load_sample_names(ambig_dir)
