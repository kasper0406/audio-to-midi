import py_compile
import sys
import types
from pathlib import Path

if "modelutil" not in sys.modules:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import audio_to_midi_dataset
import infer
from audio_to_midi_dataset import AudioToMidiDatasetLoader, MIDI_EVENT_VOCCAB_SIZE
from labels import PACKED_HEAD_DIM
from model import TranscriptionHeads
from rope import precompute_frequencies


def test_load_sample_names_handles_trailing_slash(tmp_path):
    sub = tmp_path / "subdir"
    sub.mkdir()
    (sub / "track1.aif").write_bytes(b"")
    (sub / "track1.csv").write_text("")
    (tmp_path / "track2.aac").write_bytes(b"")
    (tmp_path / "track2.csv").write_text("")

    # Trailing slash in string path previously stripped the first character of every sample name
    names_str = AudioToMidiDatasetLoader.load_sample_names(str(tmp_path) + "/")
    names_path = AudioToMidiDatasetLoader.load_sample_names(tmp_path)
    assert names_str == ["subdir/track1", "track2"]
    assert names_path == ["subdir/track1", "track2"]


def test_resolve_checkpoint_model_config_reads_orbax_metadata(tmp_path):
    import orbax.checkpoint as ocp
    from model import model_config

    saved = {k: v for k, v in model_config.items() if k != "stem"}
    saved["sdd_rate"] = 0.123
    manager = ocp.CheckpointManager(
        tmp_path / "ckpt", item_names=("params", "state"), metadata={"model": saved, "data_prep": {}}
    )
    manager.save(1, args=ocp.args.Composite(
        params=ocp.args.StandardSave({"w": jnp.ones(2)}),
        state=ocp.args.StandardSave({"s": jnp.ones(1)}),
    ))
    manager.wait_until_finished()

    metadata = ocp.CheckpointManager(tmp_path / "ckpt", item_names=("params", "state")).metadata()
    resolved = infer.resolve_checkpoint_model_config(metadata)
    assert resolved["sdd_rate"] == 0.123
    assert resolved["stem"] == "dft-harmonic"
    assert resolved["backbone"] == "dual-axis"
    assert resolved["stem_mono"] is False
    assert infer.resolve_checkpoint_model_config(None)["stem"] == model_config["stem"]

    for unsupported_meta in (
        {"model": {**saved, "stem": "dft"}},
        {"model": {**saved, "stem": "dft-multires"}},
        {"model": {**saved, "backbone": "transformer"}},
        {"model": {**saved, "dual_axis_version": 1}},
        {"model": {"dims": [8, 16, 64]}},
    ):
        with pytest.raises(ValueError, match="Unsupported legacy pre-v0.5.0"):
            infer.resolve_checkpoint_model_config(unsupported_meta)


def test_load_newest_checkpoint_missing_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="no checkpoint"):
        infer.load_newest_checkpoint(tmp_path, model_replication=False)


def test_infer_compute_testset_loss_stitches_all_windows(monkeypatch):
    """infer.compute_testset_loss must concatenate all windows from probs_all, not only the last window."""

    class DummyModel(eqx.Module):
        def __call__(self, audio, state, rope_freqs):
            # Return factored TranscriptionHeads (num_frames=4) filled with audio[0, 0]
            val = audio[0, 0]
            packed = jnp.full((4, PACKED_HEAD_DIM), val, dtype=jnp.float32)
            heads = TranscriptionHeads.from_packed(packed)
            return (heads, heads), state

    num_windows = 3
    fake_audios = np.stack([np.full((2, 16), float(w + 1) * 0.1, dtype=np.float32) for w in range(num_windows)])
    fake_events = np.zeros((num_windows, 4, MIDI_EVENT_VOCCAB_SIZE), dtype=np.float32)

    monkeypatch.setattr(infer, "load_test_set", lambda d, nf: [("song1", fake_audios, fake_events)])

    captured = {}

    def fake_detailed_loss(stitched_probs, stitched_events, generate_visualization=False, **kwargs):
        captured["probs_shape"] = stitched_probs.shape
        captured["events_shape"] = stitched_events.shape
        captured["duration_per_frame"] = kwargs.get("duration_per_frame")
        return infer.DetailedEventLoss(0, 0.0, 0.0, 0, 1.0, None)

    monkeypatch.setattr(infer, "detailed_event_loss", fake_detailed_loss)

    rope = precompute_frequencies(8, 30)
    loss_map = infer.compute_testset_loss(DummyModel(), None, rope, Path("/fake"), 4)
    assert "song1" in loss_map
    assert captured["probs_shape"] == (num_windows * 4, PACKED_HEAD_DIM)
    assert captured["events_shape"] == (num_windows * 4, MIDI_EVENT_VOCCAB_SIZE)


@pytest.mark.parametrize("script", [
    "audio_to_midi.py",
    "checkpointing.py",
    "eval_metrics.py",
    "evaluate.py",
    "export.py",
    "infer.py",
    "labels.py",
    "losses.py",
    "model.py",
    "optim_utils.py",
    "stems.py",
    "train.py",
    "train_cli.py",
    "grain_loader.py",
    "audio_to_midi_dataset.py",
])
def test_python_scripts_compile(script):
    py_compile.compile(script, doraise=True)
