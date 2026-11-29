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
    FRAME_SLICE,
    NUM_PEDAL_CHANNELS,
    NUM_PIANO_KEYS,
    OFFSET_SLICE,
    ONSET_SLICE,
    PACKED_HEAD_DIM,
    PACKED_TARGET_DIM,
    PEDAL_MASK_INDEX,
    PEDAL_SLICE,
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
from model import OutputSequenceGenerator, TranscriptionHeads, model_config
from rope import precompute_frequencies


def _small_model_config(**overrides):
    cfg = dict(model_config)
    cfg.update(
        stem="raw",
        dims=[4, 8],
        depths=[1, 1],
        num_transformer_layers=2,
        num_transformer_heads=2,
        attention_size=8,
        transformer_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    cfg.update(overrides)
    return cfg


def test_factored_model_head_shapes_and_packing():
    cfg = _small_model_config()
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(0))
    rope = precompute_frequencies(cfg["attention_size"], 64)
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

    decoded = decode_packed_probs(targets, duration_per_frame=dpf, config=DecodeConfig())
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
    decoded = decode_packed_probs(targets, duration_per_frame=dpf)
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


def test_velocity_loss_is_strictly_masked_to_active_notes_and_pedal_mask_gates_pedal_loss():
    targets = jnp.zeros((8, PACKED_TARGET_DIM), dtype=jnp.float32)
    # Single active note: frames 2..5, key 10, velocity 0.8
    targets = targets.at[2:5, 176 + 10].set(1.0)
    targets = targets.at[2:5, 264 + 10].set(0.8)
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
    # Active velocity MSE: (sigmoid(0) - 0.8)^2 = (0.5 - 0.8)^2 = 0.09
    assert float(breakdown.velocity) == pytest.approx(0.09, abs=1e-6)
    # Pedal mask is 0 -> pedal loss is strictly 0.0
    assert float(breakdown.pedal) == pytest.approx(0.0, abs=1e-6)

    # Gradient w.r.t. velocity logits must be EXACTLY zero everywhere notes are inactive,
    # and gradient w.r.t. pedal logits must be EXACTLY zero when pedal_mask == 0
    grads = jax.grad(lambda l: compute_transcription_loss(l, targets))(logits)
    active_mask = targets[:, FRAME_SLICE] > 0.5
    assert jnp.all(grads.velocity[~active_mask] == 0.0)
    assert jnp.all(grads.velocity[active_mask] != 0.0)
    assert jnp.all(grads.pedal == 0.0)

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
        sample_rate=100,
        duration=1.0,
        attention_size=cfg["attention_size"],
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
    rope = precompute_frequencies(cfg["attention_size"], 64)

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

    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=2e-2))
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
    for _ in range(12):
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
