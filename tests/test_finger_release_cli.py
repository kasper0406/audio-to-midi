"""Unit tests for calibrated --finger-release decoding and CLI wiring (infer.py / audio_to_midi.py)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import mido
import numpy as np
import pytest

import audio_to_midi as a2m_module
import infer as infer_module
from eval_metrics import decode_packed_with_backend
from labels import (
    FINGER_RELEASE_DECODE_CONFIG,
    FRAME_OFFSET,
    FRAME_SLICE,
    OFFSET_OFFSET,
    OFFSET_SLICE,
    ONSET_OFFSET,
    PACKED_HEAD_DIM,
    PACKED_HEAD_WITH_KEY_RELEASE_DIM,
    PACKED_KEY_FRAME_OFFSET,
    PACKED_KEY_FRAME_SLICE,
    PACKED_KEY_OFFSET_OFFSET,
    PACKED_KEY_OFFSET_SLICE,
    PEDAL_OFFSET,
    VELOCITY_OFFSET,
    build_finger_release_packed_probs,
    decode_finger_release_probs,
    decode_packed_probs,
    validate_decode_config,
)
from model import OutputSequenceGenerator, model_config


def _small_model(finger_release_head: bool) -> tuple[OutputSequenceGenerator, object]:
    cfg = {
        **model_config,
        "stem": "dft-multires",
        "backbone": "dual-axis",
        "stem_mono": False,
        "dual_axis_dim": 32,
        "dual_axis_heads": 2,
        "num_dual_axis_layers": 1,
        "dual_axis_ffn_expansion": 2.0,
        "finger_release_head": finger_release_head,
    }
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(0))
    return eqx.nn.inference_mode(model), state


def _make_pedaled_note_probs_531(num_frames: int = 250) -> np.ndarray:
    """Build synthetic (1, T, 531) probs: note struck at frame 10, finger up at frame 25,
    sustain pedal held frames 8..80 (acoustic frame stays active until frame 80)."""
    probs = np.zeros((1, num_frames, PACKED_HEAD_WITH_KEY_RELEASE_DIM), dtype=np.float32)
    key = 39  # C4
    # Onset at frame 10 (0.20 s)
    probs[0, 10, ONSET_OFFSET + key] = 0.95
    # Velocity
    probs[0, 10:80, VELOCITY_OFFSET + key] = 0.75
    # Acoustic sustain-extended frame (frames 10..80) + offset at frame 80 (1.60 s)
    probs[0, 10:80, FRAME_OFFSET + key] = 0.95
    probs[0, 80, OFFSET_OFFSET + key] = 0.90
    # Sustain pedal active frames 8..80
    probs[0, 8, PEDAL_OFFSET] = 0.95
    probs[0, 80, PEDAL_OFFSET + 1] = 0.95
    probs[0, 8:80, PEDAL_OFFSET + 2] = 0.90
    # Auxiliary finger-release head: finger held frames 10..25 (0.20 s -> 0.50 s),
    # with key_offset peak of 0.22 at frame 25 (triggers at calibrated 0.15, NOT default 0.35)
    probs[0, 10:25, PACKED_KEY_FRAME_OFFSET + key] = 0.85
    probs[0, 25, PACKED_KEY_OFFSET_OFFSET + key] = 0.22
    return probs


def _read_note_durations_and_cc64(midi_path: Path) -> tuple[list[tuple[int, float]], list[tuple[int, int]]]:
    mid = mido.MidiFile(str(midi_path))
    active: dict[int, float] = {}
    notes: list[tuple[int, float]] = []
    cc64: list[tuple[int, int]] = []
    now = 0.0
    for msg in mid:
        now += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            active[msg.note] = now
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            if msg.note in active:
                notes.append((msg.note, now - active.pop(msg.note)))
        elif msg.type == "control_change" and msg.control == 64:
            cc64.append((msg.control, msg.value))
    return notes, cc64


def test_finger_release_preset_constants_and_helper_behavior():
    cfg = FINGER_RELEASE_DECODE_CONFIG
    assert cfg.onset_threshold == pytest.approx(0.40)
    assert cfg.offset_threshold == pytest.approx(0.15)
    assert cfg.frame_threshold == pytest.approx(0.30)
    assert cfg.min_gap_frames == 1
    assert cfg.pedal_extend_threshold is None
    assert cfg.offset_confirm_frames == 0
    assert cfg.offset_confirm_frame_threshold is None
    assert validate_decode_config(cfg) == cfg

    probs_531 = _make_pedaled_note_probs_531(120)[0]
    acoustic = decode_packed_probs(probs_531[:, :PACKED_HEAD_DIM], duration_per_frame=0.02)
    playable = decode_finger_release_probs(probs_531, duration_per_frame=0.02)

    assert len(acoustic.notes) == 1
    assert len(playable.notes) == 1
    assert len(playable.pedals) == 1
    # Acoustic note rings through sustain pedal release (~1.40 s); playable note releases at finger-up (~0.30 s)
    assert acoustic.notes[0].duration_sec == pytest.approx(1.40, abs=0.04)
    assert playable.notes[0].duration_sec == pytest.approx(0.30, abs=0.04)
    assert playable.notes[0].key == acoustic.notes[0].key == 39

    # Rust decoder parity on remapped finger-release probs with calibrated preset
    remapped = build_finger_release_packed_probs(probs_531)
    assert remapped.shape == (120, PACKED_HEAD_DIM)
    rust_decoded = decode_packed_with_backend(
        remapped, duration_per_frame=0.02, config=FINGER_RELEASE_DECODE_CONFIG, decoder="rust"
    )
    assert len(rust_decoded.notes) == len(playable.notes) == 1
    assert rust_decoded.notes[0].onset_sec == pytest.approx(playable.notes[0].onset_sec, abs=1e-5)
    assert rust_decoded.notes[0].offset_sec == pytest.approx(playable.notes[0].offset_sec, abs=1e-5)

    # Empty (0, 531) handled cleanly
    empty_531 = np.zeros((0, PACKED_HEAD_WITH_KEY_RELEASE_DIM), dtype=np.float32)
    assert build_finger_release_packed_probs(empty_531).shape == (0, PACKED_HEAD_DIM)
    empty_dec = decode_finger_release_probs(empty_531, duration_per_frame=0.02)
    assert empty_dec.notes == [] and empty_dec.pedals == []

    # Legacy 355-column array rejected clearly
    with pytest.raises(ValueError, match="531"):
        build_finger_release_packed_probs(probs_531[:, :PACKED_HEAD_DIM])


def test_predict_and_stitch_real_models_default_vs_finger_release():
    model_7h, state_7h = _small_model(finger_release_head=True)
    model_5h, state_5h = _small_model(finger_release_head=False)

    assert infer_module.model_has_finger_release_head(model_7h) is True
    assert infer_module.model_has_finger_release_head(model_5h) is False
    infer_module.require_finger_release_head(model_7h)
    with pytest.raises(ValueError, match="finger-release-head"):
        infer_module.require_finger_release_head(model_5h)

    windows = np.zeros((1, 2, 16_000), dtype=np.float32)

    # Default (acoustic) mode returns 355 channels on BOTH 5-head and 7-head models
    p5, s5, _ = infer_module.predict_and_stitch(model_5h, state_5h, windows, 1.0, batch_size=1)
    p7_def, s7_def, _ = infer_module.predict_and_stitch(model_7h, state_7h, windows, 1.0, batch_size=1)
    assert p5.shape[-1] == s5.shape[-1] == PACKED_HEAD_DIM
    assert p7_def.shape[-1] == s7_def.shape[-1] == PACKED_HEAD_DIM

    # Finger-release mode returns 531 channels on 7-head model and preserves core 355 channels identically
    p7_fr, s7_fr, _ = infer_module.predict_and_stitch(
        model_7h, state_7h, windows, 1.0, batch_size=1, include_finger_release=True
    )
    assert p7_fr.shape[-1] == s7_fr.shape[-1] == PACKED_HEAD_WITH_KEY_RELEASE_DIM
    np.testing.assert_allclose(p7_fr[..., :PACKED_HEAD_DIM], p7_def, atol=1e-6)
    assert np.all(np.isfinite(s7_fr))

    # Finger-release mode fails clearly on legacy 5-head model
    with pytest.raises(ValueError, match="finger-release-head"):
        infer_module.predict_and_stitch(
            model_5h, state_5h, windows, 1.0, batch_size=1, include_finger_release=True
        )


def test_predict_window_batch_gates_auxiliary_heads_and_preserves_fp32_from_bf16_logits():
    model_7h, state_7h = _small_model(finger_release_head=True)
    model_bf16, effective = infer_module.prepare_model_for_eval(
        model_7h, "bf16", backend="cpu", allow_cpu_bf16=True
    )
    assert effective == "bf16"

    windows = np.random.default_rng(7).normal(scale=0.1, size=(1, 2, 16_000)).astype(np.float32)
    rope_freqs = infer_module.get_cached_rope_freqs(
        infer_module.get_model_attention_size(model_bf16),
        infer_module.get_model_rope_length(model_bf16, window_samples=16_000),
    )

    # Default acoustic batch skips materializing auxiliary key_frame/key_offset probabilities
    logits_ac, probs_ac = infer_module._predict_window_batch(
        model_bf16, state_7h, windows, rope_freqs, include_finger_release=False
    )
    assert logits_ac.key_frame.dtype == jnp.bfloat16
    assert logits_ac.key_offset.dtype == jnp.bfloat16
    assert probs_ac.key_frame is None
    assert probs_ac.key_offset is None

    # Finger-release batch computes auxiliary sigmoid strictly in float32 from bfloat16 logits
    logits_fr, probs_fr = infer_module._predict_window_batch(
        model_bf16, state_7h, windows, rope_freqs, include_finger_release=True
    )
    assert logits_fr.key_frame.dtype == jnp.bfloat16
    assert logits_fr.key_offset.dtype == jnp.bfloat16
    assert probs_fr.key_frame is not None and probs_fr.key_frame.dtype == jnp.float32
    assert probs_fr.key_offset is not None and probs_fr.key_offset.dtype == jnp.float32
    np.testing.assert_allclose(
        np.asarray(probs_fr.key_frame),
        np.asarray(jax.nn.sigmoid(logits_fr.key_frame.astype(jnp.float32))),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(probs_fr.key_offset),
        np.asarray(jax.nn.sigmoid(logits_fr.key_offset.astype(jnp.float32))),
        atol=1e-6,
    )

    # Stitched finger-release probs are strictly float32 and finite
    packed_fr, stitched_fr, _ = infer_module.predict_and_stitch(
        model_bf16, state_7h, windows, 1.0, batch_size=1, include_finger_release=True
    )
    assert packed_fr.dtype == np.float32 and stitched_fr.dtype == np.float32
    assert stitched_fr.shape[-1] == PACKED_HEAD_WITH_KEY_RELEASE_DIM
    assert np.all(np.isfinite(stitched_fr))


def test_infer_and_audio_to_midi_cli_default_vs_finger_release(tmp_path: Path, monkeypatch):
    wav_path = tmp_path / "excerpt.wav"
    wav_path.write_bytes(b"RIFF")  # audio loader is monkeypatched below
    sr = 16000
    valid_samples = int(sr * 3.0)  # 150 frames
    probs_531 = _make_pedaled_note_probs_531(250)

    fake_7h_probs = SimpleNamespace(
        to_packed=lambda: probs_531[:, :, :PACKED_HEAD_DIM],
        to_packed_with_key_release=lambda: probs_531,
    )
    fake_5h_probs = SimpleNamespace(
        to_packed=lambda: probs_531[:, :, :PACKED_HEAD_DIM],
    )

    monkeypatch.setattr(infer_module, "load_newest_checkpoint", lambda *a, **kw: (None, None))
    monkeypatch.setattr(infer_module, "get_model_sample_rate", lambda m: sr)
    monkeypatch.setattr(infer_module, "_predict_window_batch", lambda m, s, w, r, **kw: (None, fake_7h_probs))
    monkeypatch.setattr(
        infer_module.modelutil,
        "load_full_audio",
        lambda path, s: np.zeros((2, valid_samples), dtype=np.float32),
    )
    plotted_shapes: list[tuple[int, int]] = []
    monkeypatch.setattr(
        infer_module,
        "plot_output_probs",
        lambda title, dpf, arr: plotted_shapes.append(tuple(arr.shape)),
    )
    monkeypatch.setattr(infer_module.plt, "show", lambda *a, **kw: None)

    # 1. infer.py default acoustic path (unchanged)
    mid_ac = tmp_path / "infer_acoustic.mid"
    infer_module.main([str(wav_path), "--midi", str(mid_ac)])
    notes_ac, cc_ac = _read_note_durations_and_cc64(mid_ac)
    assert len(notes_ac) == 1
    assert notes_ac[0][1] == pytest.approx(1.40, abs=0.04)
    assert cc_ac == []

    # 2. infer.py --finger-release (short key-up duration, CC64 remains opt-in)
    mid_fr = tmp_path / "infer_fr.mid"
    infer_module.main([str(wav_path), "--midi", str(mid_fr), "--finger-release"])
    notes_fr, cc_fr = _read_note_durations_and_cc64(mid_fr)
    assert len(notes_fr) == 1
    assert notes_fr[0][1] == pytest.approx(0.30, abs=0.04)
    assert cc_fr == []

    # 3. infer.py --finger-release --emit-pedal-cc (short playable notes + CC64)
    mid_fr_cc = tmp_path / "infer_fr_cc.mid"
    infer_module.main([str(wav_path), "--midi", str(mid_fr_cc), "--finger-release", "--emit-pedal-cc"])
    notes_fr_cc, cc_fr_cc = _read_note_durations_and_cc64(mid_fr_cc)
    assert len(notes_fr_cc) == 1
    assert notes_fr_cc[0][1] == pytest.approx(0.30, abs=0.04)
    assert len(cc_fr_cc) == 2

    # Plotted array is always 355-col packed probs
    assert plotted_shapes == [(150, PACKED_HEAD_DIM)] * 3

    # 4. audio_to_midi.py default acoustic vs --finger-release
    monkeypatch.setattr(a2m_module, "load_newest_checkpoint", lambda *a, **kw: (None, None))
    monkeypatch.setattr(a2m_module, "get_model_sample_rate", lambda m: sr)
    monkeypatch.setattr(
        a2m_module.modelutil,
        "load_full_audio",
        lambda path, s: np.zeros((2, valid_samples), dtype=np.float32),
    )
    monkeypatch.setattr(a2m_module, "plot_output_probs", lambda *a, **kw: None)
    monkeypatch.setattr(a2m_module.plt, "show", lambda *a, **kw: None)

    a2m_ac = tmp_path / "a2m_acoustic.mid"
    a2m_module.main([str(wav_path), str(a2m_ac)])
    a2m_notes_ac, a2m_cc_ac = _read_note_durations_and_cc64(a2m_ac)
    assert len(a2m_notes_ac) == 1
    assert a2m_notes_ac[0][1] == pytest.approx(1.40, abs=0.04)
    assert a2m_cc_ac == []

    a2m_fr = tmp_path / "a2m_fr.mid"
    a2m_module.main([str(wav_path), str(a2m_fr), "--finger-release", "--emit-pedal-cc"])
    a2m_notes_fr, a2m_cc_fr = _read_note_durations_and_cc64(a2m_fr)
    assert len(a2m_notes_fr) == 1
    assert a2m_notes_fr[0][1] == pytest.approx(0.30, abs=0.04)
    assert len(a2m_cc_fr) == 2

    # 4b. audio_to_midi.py --visualize-audio --finger-release remaps each window to 355 cols
    viz_calls: list[np.ndarray] = []
    monkeypatch.setattr(
        a2m_module,
        "visualize_sample",
        lambda name, samples, events: viz_calls.append(np.asarray(events, dtype=np.float32)),
    )
    a2m_fr_viz = tmp_path / "a2m_fr_viz.mid"
    a2m_module.main([str(wav_path), str(a2m_fr_viz), "--finger-release", "--visualize-audio"])
    assert len(viz_calls) == 1
    assert viz_calls[0].shape == (250, PACKED_HEAD_DIM)
    np.testing.assert_allclose(viz_calls[0][:, FRAME_SLICE], probs_531[0, :, PACKED_KEY_FRAME_SLICE])
    np.testing.assert_allclose(viz_calls[0][:, OFFSET_SLICE], probs_531[0, :, PACKED_KEY_OFFSET_SLICE])

    # 4c. Zero-frame (2, 0) audio through both CLIs with --finger-release writes empty MIDI cleanly
    show_calls: list[str] = []
    monkeypatch.setattr(
        infer_module.modelutil,
        "load_full_audio",
        lambda path, s: np.zeros((2, 0), dtype=np.float32),
    )
    monkeypatch.setattr(
        a2m_module.modelutil,
        "load_full_audio",
        lambda path, s: np.zeros((2, 0), dtype=np.float32),
    )
    monkeypatch.setattr(infer_module.plt, "show", lambda *a, **kw: show_calls.append("infer"))
    monkeypatch.setattr(a2m_module.plt, "show", lambda *a, **kw: show_calls.append("a2m"))

    empty_infer_fr = tmp_path / "empty_infer_fr.mid"
    infer_module.main([str(wav_path), "--midi", str(empty_infer_fr), "--finger-release"])
    empty_notes_i, empty_cc_i = _read_note_durations_and_cc64(empty_infer_fr)
    assert empty_notes_i == [] and empty_cc_i == []

    empty_a2m_fr = tmp_path / "empty_a2m_fr.mid"
    a2m_module.main([str(wav_path), str(empty_a2m_fr), "--finger-release", "--visualize-audio"])
    empty_notes_a, empty_cc_a = _read_note_durations_and_cc64(empty_a2m_fr)
    assert empty_notes_a == [] and empty_cc_a == []
    assert show_calls == []

    # Restore non-empty audio for legacy 5-head checks
    monkeypatch.setattr(
        infer_module.modelutil,
        "load_full_audio",
        lambda path, s: np.zeros((2, valid_samples), dtype=np.float32),
    )
    monkeypatch.setattr(
        a2m_module.modelutil,
        "load_full_audio",
        lambda path, s: np.zeros((2, valid_samples), dtype=np.float32),
    )

    # 5. Legacy 5-head model fails cleanly with --finger-release (both real OutputSequenceGenerator & mock)
    model_5h, state_5h = _small_model(finger_release_head=False)
    monkeypatch.setattr(infer_module, "load_newest_checkpoint", lambda *a, **kw: (model_5h, state_5h))
    with pytest.raises(ValueError, match="finger-release-head"):
        infer_module.main([str(wav_path), "--midi", str(mid_fr), "--finger-release"])

    monkeypatch.setattr(a2m_module, "load_newest_checkpoint", lambda *a, **kw: (model_5h, state_5h))
    with pytest.raises(ValueError, match="finger-release-head"):
        a2m_module.main([str(wav_path), str(a2m_fr), "--finger-release"])

    # Mock without to_packed_with_key_release also raises clear ValueError
    monkeypatch.setattr(infer_module, "load_newest_checkpoint", lambda *a, **kw: (None, None))
    monkeypatch.setattr(infer_module, "_predict_window_batch", lambda m, s, w, r, **kw: (None, fake_5h_probs))
    with pytest.raises(ValueError, match="finger-release-head"):
        infer_module.main([str(wav_path), "--midi", str(mid_fr), "--finger-release"])

    # 6. --finger-release + --validation rejected cleanly by arg parser
    with pytest.raises(SystemExit):
        infer_module.main([str(tmp_path), "--validation", "--finger-release"])
    with pytest.raises(SystemExit):
        a2m_module.main([str(tmp_path), "--validation", "--finger-release"])
