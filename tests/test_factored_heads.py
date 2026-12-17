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
import optax
import pytest

import infer
from export import COREML_OUTPUT_NAMES, export_model_to_stablehlo
from labels import (
    FRAME_OFFSET,
    FRAME_SLICE,
    NUM_PEDAL_CHANNELS,
    NUM_PIANO_KEYS,
    OFFSET_SLICE,
    ONSET_SLICE,
    PACKED_HEAD_DIM,
    PACKED_TARGET_DIM,
    PEDAL_MASK_INDEX,
    PEDAL_SLICE,
    VELOCITY_MASK_OFFSET,
    VELOCITY_MASK_SLICE,
    VELOCITY_OFFSET,
    VELOCITY_SLICE,
    DecodeConfig,
    NoteEvent,
    PedalEvent,
    build_factored_targets,
    decode_factored_heads,
    decode_packed_probs,
    parse_events_csv,
    parse_midi_file,
    velocity_norm_to_midi,
)
from losses import compute_factored_loss_breakdown, compute_transcription_loss
from model import OutputSequenceGenerator, TranscriptionHeads, model_config, resolve_config_attention_size
from rope import precompute_frequencies


def _small_model_config(**overrides):
    cfg = dict(model_config)
    cfg.update(
        stem="dft-harmonic",
        backbone="dual-axis",
        sample_rate=1600,
        dft_fmax=800.0,
        dft_hop_length=10,
        dft_n_fft=64,
        dft_short_n_fft=32,
        dft_backbone_channels=[4, 8],
        dual_axis_dim=16,
        dual_axis_heads=2,
        num_dual_axis_layers=1,
        dual_axis_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    cfg.update(overrides)
    return cfg


def test_factored_model_head_shapes_and_packing():
    cfg = _small_model_config()
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(0))
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 64)
    audio = jax.random.normal(jax.random.PRNGKey(1), (2, 100), dtype=jnp.float32)

    (logits, probs), _ = model(audio, state, rope)
    assert isinstance(logits, TranscriptionHeads)
    assert isinstance(probs, TranscriptionHeads)

    for heads in (logits, probs):
        assert heads.onset.shape == (10, NUM_PIANO_KEYS)
        assert heads.offset.shape == (10, NUM_PIANO_KEYS)
        assert heads.frame.shape == (10, NUM_PIANO_KEYS)
        assert heads.velocity.shape == (10, NUM_PIANO_KEYS)
        assert heads.pedal.shape == (10, NUM_PEDAL_CHANNELS)

    packed = probs.to_packed()
    assert packed.shape == (10, PACKED_HEAD_DIM)
    assert jnp.all((packed >= 0.0) & (packed <= 1.0))

    unpacked = TranscriptionHeads.from_packed(packed)
    assert jnp.array_equal(unpacked.onset, probs.onset)
    assert jnp.array_equal(unpacked.offset, probs.offset)
    assert jnp.array_equal(unpacked.frame, probs.frame)
    assert jnp.array_equal(unpacked.velocity, probs.velocity)
    assert jnp.array_equal(unpacked.pedal, probs.pedal)


@pytest.mark.parametrize("dpf", [0.02, 0.01])  # 50 fps and 100 fps (frame-rate invariance)
def test_label_construction_decode_roundtrip_notes_velocities_repeated_and_pedal(dpf):
    """events -> labels -> decode -> same events within tolerance (incl. fast repeats, velocity, pedal)."""
    num_frames = int(round(4.0 / dpf))
    notes = [
        # Polyphonic chord with distinct velocities
        NoteEvent(onset_sec=0.20, offset_sec=0.60, key=39, velocity=0.20),
        NoteEvent(onset_sec=0.20, offset_sec=0.80, key=43, velocity=0.85),
        # Fast repeated notes only 40 ms apart (impossible for old 6-frame MA state machine at 50 fps)
        NoteEvent(onset_sec=1.00, offset_sec=1.04, key=50, velocity=0.35),
        NoteEvent(onset_sec=1.04, offset_sec=1.24, key=50, velocity=0.95),
        # Off-grid continuous timestamp (tests Kong sub-frame interpolation)
        NoteEvent(onset_sec=2.01, offset_sec=2.31, key=0, velocity=0.60),
        # Highest piano key C8
        NoteEvent(onset_sec=3.00, offset_sec=3.40, key=87, velocity=0.50),
    ]
    pedals = [
        PedalEvent(onset_sec=0.18, offset_sec=0.90, value=1.0),
        PedalEvent(onset_sec=1.50, offset_sec=2.50, value=1.0),
    ]

    targets = build_factored_targets(
        notes,
        num_frames=num_frames,
        duration_per_frame=dpf,
        pedals=pedals,
        has_pedal=True,
    )
    assert targets.shape == (num_frames, PACKED_TARGET_DIM)
    assert np.all(targets[:, PEDAL_MASK_INDEX] == 1.0)

    # Kong triangular onset target is strictly in [0, 1] and peaks at the note onset
    assert float(np.max(targets[:, ONSET_SLICE])) == pytest.approx(1.0, abs=1e-6)
    assert float(np.min(targets[:, ONSET_SLICE])) >= 0.0

    # Disable pedal extension for exact raw-note/pedal target roundtrip verification.
    decoded = decode_packed_probs(
        targets,
        duration_per_frame=dpf,
        config=DecodeConfig(pedal_extend_threshold=None),
    )
    assert len(decoded.notes) == len(notes)
    for orig, dec in zip(notes, decoded.notes):
        assert dec.key == orig.key
        assert abs(dec.onset_sec - orig.onset_sec) < 0.015, f"{orig} vs {dec}"
        assert abs(dec.offset_sec - orig.offset_sec) < 0.015, f"{orig} vs {dec}"
        assert dec.midi_velocity == orig.midi_velocity
        assert dec.midi_velocity != 7  # never hardcoded

    assert len(decoded.pedals) == len(pedals)
    for orig_p, dec_p in zip(pedals, decoded.pedals):
        assert abs(dec_p.onset_sec - orig_p.onset_sec) < 0.015
        assert abs(dec_p.offset_sec - orig_p.offset_sec) < 0.015


def test_csv_parsing_legacy_extended_and_sidecar_pedal(tmp_path):
    # 1. Legacy 4-column SwiftMidiBouncer CSV (no pedal column) -> has_pedal=False, pedal_mask=0
    legacy_csv = tmp_path / "legacy.csv"
    legacy_csv.write_text("time,duration,key,velocity\n0.50,0.40,60,0.75\n1.00,0.20,108,0.50\n")
    notes, pedals, has_pedal = parse_events_csv(legacy_csv)
    assert not has_pedal
    assert len(notes) == 2
    assert pedals == []
    assert notes[0].key == 39 and notes[0].velocity == pytest.approx(0.75)

    tgt_legacy = build_factored_targets(notes, 100, 0.02, pedals=pedals, has_pedal=has_pedal)
    assert np.all(tgt_legacy[:, PEDAL_MASK_INDEX] == 0.0)

    # 2. Extended 5-column CSV with sustain pedal -> has_pedal=True, pedal_mask=1
    ext_csv = tmp_path / "extended.csv"
    ext_csv.write_text(
        "time,duration,key,velocity,event_type\n"
        "0.50,0.40,60,0.80,note\n"
        "0.48,1.20,64,1.00,pedal\n"
    )
    notes_e, pedals_e, has_pedal_e = parse_events_csv(ext_csv)
    assert has_pedal_e
    assert len(notes_e) == 1
    assert len(pedals_e) == 1
    assert pedals_e[0].onset_sec == pytest.approx(0.48)
    assert pedals_e[0].offset_sec == pytest.approx(1.68)

    # 3. Legacy note CSV + companion `.pedal.csv` sidecar -> has_pedal=True
    (tmp_path / "legacy.pedal.csv").write_text("time,duration,value\n0.20,0.60,1.0\n")
    notes_s, pedals_s, has_pedal_s = parse_events_csv(legacy_csv)
    assert has_pedal_s
    assert len(notes_s) == 2
    assert len(pedals_s) == 1
    assert pedals_s[0].onset_sec == pytest.approx(0.20)
    assert pedals_s[0].offset_sec == pytest.approx(0.80)


def test_midi_write_and_parse_roundtrip_with_velocity_and_sustain_pedal(tmp_path):
    """notes + velocities + CC64 pedals -> MIDI -> parse -> labels -> decode -> same events."""
    dpf = 0.02
    orig_notes = [
        NoteEvent(onset_sec=0.20, offset_sec=0.60, key=39, velocity=32 / 127.0),
        NoteEvent(onset_sec=0.60, offset_sec=1.00, key=39, velocity=110 / 127.0),
        NoteEvent(onset_sec=0.40, offset_sec=0.90, key=51, velocity=78 / 127.0),
    ]
    orig_pedals = [PedalEvent(onset_sec=0.18, offset_sec=1.02, value=1.0)]

    midi_path = tmp_path / "roundtrip.mid"
    infer.write_midi_file(orig_notes, dpf, str(midi_path), pedal_events=orig_pedals)

    parsed_notes, parsed_pedals, has_pedal = parse_midi_file(midi_path)
    assert has_pedal
    assert len(parsed_notes) == len(orig_notes)
    assert len(parsed_pedals) == 1

    targets = build_factored_targets(
        parsed_notes, num_frames=100, duration_per_frame=dpf, pedals=parsed_pedals, has_pedal=True
    )
    decoded = decode_packed_probs(
        targets,
        duration_per_frame=dpf,
        config=DecodeConfig(pedal_extend_threshold=None),
    )
    assert len(decoded.notes) == len(orig_notes)
    expected_sorted = sorted(orig_notes, key=lambda n: (n.onset_sec, n.key))
    for orig, dec in zip(expected_sorted, decoded.notes):
        assert dec.key == orig.key
        assert abs(dec.onset_sec - orig.onset_sec) < 0.02
        assert abs(dec.offset_sec - orig.offset_sec) < 0.02
        assert abs(dec.midi_velocity - orig.midi_velocity) <= 1

    assert len(decoded.pedals) == 1
    assert abs(decoded.pedals[0].onset_sec - orig_pedals[0].onset_sec) < 0.02
    assert abs(decoded.pedals[0].offset_sec - orig_pedals[0].offset_sec) < 0.02


def test_velocity_loss_is_attack_masked_and_pedal_mask_gates_pedal_loss():
    targets = jnp.zeros((8, PACKED_TARGET_DIM), dtype=jnp.float32)
    # Single active note: attack at frame 2, sustain frames 3..4, key 10, velocity 0.8
    targets = targets.at[2:5, FRAME_OFFSET + 10].set(1.0)
    targets = targets.at[2:5, VELOCITY_OFFSET + 10].set(0.8)
    targets = targets.at[2, VELOCITY_MASK_OFFSET + 10].set(1.0)
    # pedal_mask = 0 (missing pedal annotations)
    targets = targets.at[:, PEDAL_MASK_INDEX].set(0.0)

    logits = TranscriptionHeads(
        onset=jnp.zeros((8, NUM_PIANO_KEYS)),
        offset=jnp.zeros((8, NUM_PIANO_KEYS)),
        frame=jnp.zeros((8, NUM_PIANO_KEYS)),
        velocity=jnp.zeros((8, NUM_PIANO_KEYS)),
        pedal=jnp.full((8, NUM_PEDAL_CHANNELS), 2.5),
    )

    breakdown = compute_factored_loss_breakdown(logits, targets)
    # Attack-only velocity MSE: (sigmoid(0) - 0.8)^2 = (0.5 - 0.8)^2 = 0.09
    assert float(breakdown.velocity) == pytest.approx(0.09, abs=1e-6)
    # Pedal mask is 0 -> pedal loss is strictly 0.0
    assert float(breakdown.pedal) == pytest.approx(0.0, abs=1e-6)

    # Velocity gradient is non-zero only at the attack frame (frame 2, key 10),
    # and EXACTLY 0.0 on sustain-tail frames (frames 3..4) and all inactive cells!
    grads_attack = jax.grad(lambda l: compute_transcription_loss(l, targets))(logits)
    attack_mask = targets[:, VELOCITY_MASK_SLICE] > 0.5
    assert jnp.all(grads_attack.velocity[~attack_mask] == 0.0)
    assert jnp.all(grads_attack.velocity[attack_mask] != 0.0)
    assert float(grads_attack.velocity[3, 10]) == 0.0
    assert float(grads_attack.velocity[4, 10]) == 0.0
    assert jnp.all(grads_attack.pedal == 0.0)

    # Silent window (zero active notes): velocity loss == 0.0 and all gradients finite
    silent_targets = jnp.zeros((8, PACKED_TARGET_DIM), dtype=jnp.float32)
    silent_loss, silent_grads = jax.value_and_grad(lambda l: compute_transcription_loss(l, silent_targets))(logits)
    assert jnp.isfinite(silent_loss)
    assert all(jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves(silent_grads))
    assert jnp.all(silent_grads.velocity == 0.0)


def test_detailed_event_loss_runs_with_factored_heads():
    dpf = 0.02
    notes = [NoteEvent(onset_sec=0.10, offset_sec=0.30, key=40, velocity=0.7)]
    targets = build_factored_targets(notes, num_frames=40, duration_per_frame=dpf, has_pedal=False)
    detail = infer.detailed_event_loss(targets[:, :PACKED_HEAD_DIM], targets, duration_per_frame=dpf)
    assert detail.hit_rate == pytest.approx(1.0, abs=1e-6)
    assert detail.phantom_notes_diff == 0.0
    assert detail.missed_notes_diff == 0.0


def test_factored_model_jax_export_emits_5_coreml_outputs():
    cfg = _small_model_config()
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(70))
    model = eqx.nn.inference_mode(model)

    jax_exported, hlo_module = export_model_to_stablehlo(
        model,
        state,
        sample_rate=cfg["sample_rate"],
        duration=100.0 / cfg["sample_rate"],
        attention_size=resolve_config_attention_size(cfg),
        max_pos=64,
        dtype=jnp.float32,
    )
    assert hlo_module is not None
    assert len(jax_exported.out_avals) == len(COREML_OUTPUT_NAMES) == 5
    expected_shapes = [(10, 88), (10, 88), (10, 88), (10, 88), (10, 3)]
    assert [aval.shape for aval in jax_exported.out_avals] == expected_shapes
    mlir_text = jax_exported.mlir_module()
    assert "stablehlo.custom_call" not in mlir_text
    assert "stablehlo.scatter" not in mlir_text


def test_pr3_cpu_smoke_train_factored_heads_loss_decreases():
    """Smoke-train all 5 factored heads on targets built from note + pedal events."""
    cfg = _small_model_config()
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(80))
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 64)

    # Build realistic factored targets for 2 synthetic clips of 20 frames (dpf = 0.02s -> 0.4s)
    dpf = 0.02
    tgt_0 = build_factored_targets(
        [
            NoteEvent(0.04, 0.14, key=39, velocity=0.30),
            NoteEvent(0.14, 0.28, key=39, velocity=0.90),
        ],
        num_frames=20,
        duration_per_frame=dpf,
        pedals=[PedalEvent(0.04, 0.30, value=1.0)],
        has_pedal=True,
    )
    tgt_1 = build_factored_targets(
        [NoteEvent(0.08, 0.24, key=48, velocity=0.75)],
        num_frames=20,
        duration_per_frame=dpf,
        pedals=[],
        has_pedal=True,
    )
    y = jnp.asarray(np.stack([tgt_0, tgt_1], axis=0))
    x = jax.random.normal(jax.random.PRNGKey(81), (2, 2, 200), dtype=jnp.float32)  # 200 / 10 = 20 frames

    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=1e-2))
    opt_state = tx.init(eqx.filter(model, eqx.is_inexact_array))

    def loss_fn(m):
        (logits, _), _ = jax.vmap(m, in_axes=(0, None, None), out_axes=(0, None))(x, state, rope)
        return compute_transcription_loss(logits, y)

    @eqx.filter_jit
    def step_fn(m, opt_s):
        loss, grads = eqx.filter_value_and_grad(loss_fn)(m)
        updates, new_opt_s = tx.update(grads, opt_s, eqx.filter(m, eqx.is_inexact_array))
        return eqx.apply_updates(m, updates), new_opt_s, loss

    losses = []
    for _ in range(16):
        model, opt_state, loss = step_fn(model, opt_state)
        losses.append(float(loss))

    assert all(jnp.isfinite(l) for l in losses)
    assert losses[-1] < losses[0] * 0.5, f"expected factored loss to decrease substantially, got {losses}"


def test_decode_ignores_triangle_tails_of_events_outside_window():
    """Onset-triangle tails of events just outside the window must not decode as phantom notes."""
    dpf = 0.02
    notes = [
        NoteEvent(onset_sec=5.0044, offset_sec=5.039, key=35, velocity=0.5),  # starts just after the window
        NoteEvent(onset_sec=4.985, offset_sec=5.10, key=36, velocity=0.5),    # starts in the last frame
        NoteEvent(onset_sec=2.0, offset_sec=2.5, key=40, velocity=0.6),
    ]
    pedals = [PedalEvent(onset_sec=5.004, offset_sec=6.0)]
    targets = build_factored_targets(notes, num_frames=250, duration_per_frame=dpf, pedals=pedals, has_pedal=True)
    decoded = decode_packed_probs(targets, duration_per_frame=dpf)
    keys = sorted(n.key for n in decoded.notes)
    assert keys == [36, 40]
    assert decoded.pedals == []


def test_python_vs_rust_build_factored_targets_444_channel_parity(tmp_path):
    """Python labels.build_factored_targets and Rust build_factored_frame_targets match across all 444 channels."""
    import soundfile as sf

    try:
        import modelutil
    except ImportError:
        pytest.skip("Compiled modelutil extension not available")
    if not hasattr(modelutil, "load_events_and_audio"):
        pytest.skip("Compiled modelutil extension not available")

    assert PACKED_HEAD_DIM == 355
    assert PACKED_TARGET_DIM == 444

    # 8.5s audio at 16 kHz -> window 0: [0.0, 5.0) full 250 frames;
    # window 1: [5.0, 10.0) backed by 3.5s = 175 valid frames + 75 padded frames!
    sr = 16000
    dur_total = 8.5
    t = np.arange(int(sr * dur_total), dtype=np.float32) / float(sr)
    audio = np.stack([0.4 * np.sin(2 * np.pi * 440.0 * t), 0.3 * np.sin(2 * np.pi * 440.0 * t)], axis=1)
    sf.write(str(tmp_path / "parity.wav"), audio, sr)

    # Notes covering:
    # - normal attack + sustain tail in window 0 (C4 at 0.40..1.20)
    # - fast repeated attacks on same key in window 0 (D4 at 1.00..1.04 vel=0.35, 1.04..1.30 vel=0.95)
    # - carry-in note from window 0 into window 1 (E4 at 4.60..5.80 vel=0.60)
    # - in-window attack in window 1 (F4 at 5.50..6.50 vel=0.80)
    # - near-boundary attack in window 1 at 8.495s (onset_pos=174.75 -> clamped to 174 = valid_frames - 1)
    # - note starting in padded region of window 1 (8.60s >= 8.50s -> velocity_mask must be 0!)
    csv_text = (
        "time,duration,key,velocity,event_type\n"
        "0.40,0.80,60,0.70,note\n"
        "1.00,0.04,62,0.35,note\n"
        "1.04,0.26,62,0.95,note\n"
        "4.60,1.20,64,0.60,note\n"
        "5.50,1.00,65,0.80,note\n"
        "8.495,0.20,67,0.55,note\n"
        "8.60,0.30,69,0.90,note\n"
        "0.30,1.50,64,1.00,pedal\n"
        "5.20,2.00,64,1.00,pedal\n"
    )
    csv_path = tmp_path / "parity.csv"
    csv_path.write_text(csv_text)

    num_frames = 250
    model_duration = 5.0
    dpf = model_duration / num_frames

    from maestro_dataset import ParsedMidi

    _rust_audio, rust_events_raw, rust_names = modelutil.load_events_and_audio(
        str(tmp_path), ["parity"], sr, model_duration, num_frames, True, apply_sustain=False
    )
    assert len(rust_events_raw) == 2

    _rust_audio_s, rust_events_sustain, _ = modelutil.load_events_and_audio(
        str(tmp_path), ["parity"], sr, model_duration, num_frames, True
    )
    assert len(rust_events_sustain) == 2

    notes, pedals, has_pedal = parse_events_csv(csv_path)
    assert has_pedal is True
    sustain_notes = ParsedMidi(
        notes=[],
        pedal_events=[],
        pedal_intervals=[(p.onset_sec, p.offset_sec) for p in pedals],
        duration_sec=dur_total,
        label_notes=notes,
        label_pedals=pedals,
        has_pedal=has_pedal,
    ).sustain_extended_label_notes()

    # Window 0: [0.0, 5.0), valid_frames = 250
    py_win0 = build_factored_targets(
        notes,
        num_frames=num_frames,
        duration_per_frame=dpf,
        pedals=pedals,
        has_pedal=has_pedal,
        window_start_sec=0.0,
        valid_frames=250,
    )
    # Window 1: [5.0, 10.0), valid_frames = ceil((3.5 / 5.0) * 250) = 175
    py_win1 = build_factored_targets(
        notes,
        num_frames=num_frames,
        duration_per_frame=dpf,
        pedals=pedals,
        has_pedal=has_pedal,
        window_start_sec=5.0,
        valid_frames=175,
    )

    for win_idx, (rust_ev, py_ev) in enumerate(zip(rust_events_raw, [py_win0, py_win1])):
        assert rust_ev.shape == (num_frames, PACKED_TARGET_DIM)
        assert py_ev.shape == (num_frames, PACKED_TARGET_DIM)
        np.testing.assert_allclose(rust_ev, py_ev, atol=1e-5, err_msg=f"raw window {win_idx} mismatch")
        # Exact bit-for-bit equality on discrete masks & frame roll
        np.testing.assert_array_equal(rust_ev[:, FRAME_SLICE], py_ev[:, FRAME_SLICE])
        np.testing.assert_array_equal(rust_ev[:, PEDAL_MASK_INDEX], py_ev[:, PEDAL_MASK_INDEX])
        np.testing.assert_array_equal(rust_ev[:, VELOCITY_MASK_SLICE], py_ev[:, VELOCITY_MASK_SLICE])

    # Default apply_sustain=True must match ParsedMidi.sustain_extended_label_notes() across all 444 channels
    py_sustain_win0 = build_factored_targets(
        sustain_notes,
        num_frames=num_frames,
        duration_per_frame=dpf,
        pedals=pedals,
        has_pedal=has_pedal,
        window_start_sec=0.0,
        valid_frames=250,
    )
    py_sustain_win1 = build_factored_targets(
        sustain_notes,
        num_frames=num_frames,
        duration_per_frame=dpf,
        pedals=pedals,
        has_pedal=has_pedal,
        window_start_sec=5.0,
        valid_frames=175,
    )
    for win_idx, (rust_ev, py_ev) in enumerate(zip(rust_events_sustain, [py_sustain_win0, py_sustain_win1])):
        np.testing.assert_allclose(rust_ev, py_ev, atol=1e-5, err_msg=f"sustain window {win_idx} mismatch")
        np.testing.assert_array_equal(rust_ev[:, FRAME_SLICE], py_ev[:, FRAME_SLICE])
        np.testing.assert_array_equal(rust_ev[:, PEDAL_MASK_INDEX], py_ev[:, PEDAL_MASK_INDEX])
        np.testing.assert_array_equal(rust_ev[:, VELOCITY_MASK_SLICE], py_ev[:, VELOCITY_MASK_SLICE])

    # Explicit structural assertions on velocity_mask
    c4, d4, e4, f4, g4, a4 = 60 - 21, 62 - 21, 64 - 21, 65 - 21, 67 - 21, 69 - 21
    # Window 0: C4 attack only at frame 20 (0.40 / 0.02), 0 on sustain frames 21..59
    assert py_win0[20, VELOCITY_MASK_OFFSET + c4] == 1.0
    assert np.all(py_win0[:20, VELOCITY_MASK_OFFSET + c4] == 0.0)
    assert np.all(py_win0[21:, VELOCITY_MASK_OFFSET + c4] == 0.0)
    # Window 0: D4 repeated attacks at frames 50 and 52 with distinct velocities
    assert py_win0[50, VELOCITY_MASK_OFFSET + d4] == 1.0
    assert py_win0[52, VELOCITY_MASK_OFFSET + d4] == 1.0
    assert py_win0[51, VELOCITY_MASK_OFFSET + d4] == 0.0
    assert py_win0[50, VELOCITY_OFFSET + d4] == pytest.approx(0.35, abs=1e-6)
    assert py_win0[52, VELOCITY_OFFSET + d4] == pytest.approx(0.95, abs=1e-6)
    # Window 1: E4 carry-in note has frame=1 on [0..40) but velocity_mask == 0 everywhere!
    assert np.all(py_win1[:40, FRAME_OFFSET + e4] == 1.0)
    assert np.all(py_win1[:, VELOCITY_MASK_OFFSET + e4] == 0.0)
    # Window 1: F4 attack at frame 25 only
    assert py_win1[25, VELOCITY_MASK_OFFSET + f4] == 1.0
    assert np.sum(py_win1[:, VELOCITY_MASK_OFFSET + f4]) == 1.0
    # Window 1: G4 near-boundary attack clamped to frame 174 (valid_frames - 1)
    assert py_win1[174, VELOCITY_MASK_OFFSET + g4] == 1.0
    assert py_win1[174, VELOCITY_OFFSET + g4] == pytest.approx(0.55, abs=1e-6)
    # Window 1: padded frames [175..250) and A4 starting in padded region have velocity_mask == 0
    assert np.all(py_win1[175:, VELOCITY_MASK_SLICE] == 0.0)
    assert np.all(py_win1[:, VELOCITY_MASK_OFFSET + a4] == 0.0)


def test_exact_5s_boundary_200_frames_not_duplicated_across_adjacent_windows(tmp_path):
    """Regression test: exact 5.0s attack at 200 frames/window lands strictly in window 1 (never frame 199 of window 0)."""
    import soundfile as sf

    try:
        import modelutil
    except ImportError:
        pytest.skip("Compiled modelutil extension not available")
    if not hasattr(modelutil, "load_events_and_audio"):
        pytest.skip("Compiled modelutil extension not available")

    sr = 16000
    dur_total = 10.0  # 2 full 5.0s windows
    t = np.arange(int(sr * dur_total), dtype=np.float32) / float(sr)
    audio = np.stack([0.4 * np.sin(2 * np.pi * 440.0 * t), 0.4 * np.sin(2 * np.pi * 440.0 * t)], axis=1)
    sf.write(str(tmp_path / "boundary.wav"), audio, sr)

    csv_path = tmp_path / "boundary.csv"
    csv_path.write_text(
        "time,duration,key,velocity,event_type\n"
        "5.0,0.5,60,0.85,note\n"
    )

    num_frames = 200
    model_duration = 5.0
    dpf = model_duration / num_frames  # 0.025 (rounds UP in f32!)

    _rust_audio, rust_events, _names = modelutil.load_events_and_audio(
        str(tmp_path), ["boundary"], sr, model_duration, num_frames, True
    )
    assert len(rust_events) == 2

    notes, pedals, has_pedal = parse_events_csv(csv_path)
    py_win0 = build_factored_targets(
        notes, num_frames=num_frames, duration_per_frame=dpf,
        pedals=pedals, has_pedal=has_pedal, window_start_sec=0.0, valid_frames=num_frames,
    )
    py_win1 = build_factored_targets(
        notes, num_frames=num_frames, duration_per_frame=dpf,
        pedals=pedals, has_pedal=has_pedal, window_start_sec=5.0, valid_frames=num_frames,
    )

    c4 = 60 - 21
    for ev_w0 in (rust_events[0], py_win0):
        assert np.all(ev_w0[:, VELOCITY_MASK_OFFSET + c4] == 0.0)
        assert ev_w0[num_frames - 1, VELOCITY_MASK_OFFSET + c4] == 0.0
    for ev_w1 in (rust_events[1], py_win1):
        assert ev_w1[0, VELOCITY_MASK_OFFSET + c4] == 1.0
        assert ev_w1[0, VELOCITY_OFFSET + c4] == pytest.approx(0.85, abs=1e-6)
        assert np.all(ev_w1[1:, VELOCITY_MASK_OFFSET + c4] == 0.0)

    np.testing.assert_array_equal(rust_events[0][:, VELOCITY_MASK_SLICE], py_win0[:, VELOCITY_MASK_SLICE])
    np.testing.assert_array_equal(rust_events[1][:, VELOCITY_MASK_SLICE], py_win1[:, VELOCITY_MASK_SLICE])


def test_synthetic_pedal_csv_loading_masking_and_value_threshold(tmp_path):
    """Sidecar .pedal.csv sets pedal_mask=1.0 and supervises pedal (filtering CC64<64);
    4-column CSV without .pedal.csv sets pedal_mask=0.0 -> zero pedal loss and zero grad."""
    import soundfile as sf
    from audio_to_midi_dataset import AudioToMidiDatasetLoader
    from labels import PEDAL_MASK_INDEX, PEDAL_OFFSET, PEDAL_SLICE
    from losses import compute_factored_loss_breakdown

    sr = 16_000
    t = np.arange(5 * sr, dtype=np.float32) / float(sr)
    audio = np.stack([0.3 * np.sin(2 * np.pi * 261.63 * t), 0.3 * np.sin(2 * np.pi * 261.63 * t)], axis=1)

    # Clip 1: 4-col CSV + sidecar .pedal.csv with sustained ("0.8" quoted + "" empty -> 1.0),
    # non-sustained (0.25), and malformed ("invalid") values
    sf.write(str(tmp_path / "with_pedal.wav"), audio, sr)
    (tmp_path / "with_pedal.csv").write_text("time,duration,key,velocity\n0.5,0.4,60,0.8\n")
    (tmp_path / "with_pedal.pedal.csv").write_text(
        "time,duration,value\n"
        '0.4,1.2,"0.8"\n'
        '1.8,0.4,""\n'
        "2.5,0.8,0.25\n"
        "3.6,0.5,invalid\n"
        '4.2,0.3,"0.8,0.9"\n'
        '4.6,0.3,""""\n'
    )

    # Clip 2: legacy 4-col CSV with NO .pedal.csv -> pedal_mask must stay 0.0
    sf.write(str(tmp_path / "no_pedal.wav"), audio, sr)
    (tmp_path / "no_pedal.csv").write_text("time,duration,key,velocity\n0.5,0.4,60,0.8\n")

    ev_with, _, _ = AudioToMidiDatasetLoader.load_samples(
        tmp_path, 250, ["with_pedal"], sr, 5.0, skip_cache=True, apply_sustain=True
    )
    ev_without, _, _ = AudioToMidiDatasetLoader.load_samples(
        tmp_path, 250, ["no_pedal"], sr, 5.0, skip_cache=True, apply_sustain=True
    )

    assert np.all(ev_with[0, :, PEDAL_MASK_INDEX] == 1.0)
    # Sustained pedals [0.4, 1.6] (quoted "0.8") and [1.8, 2.2] (quoted "" -> 1.0) are active;
    # non-sustained [2.5, 3.3] and malformed [3.6, 4.1] must both be ignored in Rust & Python
    assert float(ev_with[0, 40, PEDAL_OFFSET + 2]) == 1.0
    assert float(ev_with[0, 95, PEDAL_OFFSET + 2]) == 1.0
    assert float(np.max(ev_with[0, 120:, PEDAL_SLICE])) == 0.0

    # Python build_factored_targets matches Rust bit-for-bit on the sidecar clip
    py_notes, py_pedals, py_has_pedal = parse_events_csv(tmp_path / "with_pedal.csv")
    assert py_has_pedal is True
    from labels import sustain_extend_notes
    py_targets = build_factored_targets(
        sustain_extend_notes(py_notes, py_pedals),
        num_frames=250,
        duration_per_frame=0.02,
        pedals=py_pedals,
        has_pedal=py_has_pedal,
    )
    np.testing.assert_allclose(ev_with[0], py_targets, atol=1e-6)

    # Missing .pedal.csv -> pedal_mask == 0 -> exact zero pedal loss & zero pedal gradient
    assert np.all(ev_without[0, :, PEDAL_MASK_INDEX] == 0.0)
    logits = jnp.ones((1, 250, PACKED_HEAD_DIM), dtype=jnp.float32) * 0.7
    bd = compute_factored_loss_breakdown(logits, jnp.asarray(ev_without))
    assert float(bd.pedal) == 0.0
    g_ped = jax.grad(lambda l: compute_factored_loss_breakdown(l, jnp.asarray(ev_without)).pedal)(logits)
    assert float(jnp.max(jnp.abs(g_ped))) == 0.0
