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

    def fake_load_events_and_audio(dataset_dir, samples, sr, dur, num_frames, skip_cache):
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
