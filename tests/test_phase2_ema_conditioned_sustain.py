"""Comprehensive Phase 2.1 unit and parity tests:

1. FP32 EMA updates, warmup decay, skipped-step protection, BF16 precision preservation,
   Orbax checkpoint save/restore, backward-compat with legacy ('params', 'state') checkpoints,
   and `--use-ema` loading/error handling across infer.py, evaluate.py, and export.py.
2. ANE-friendly onset/pedal-conditioned decoder heads (`ConditionedDecoder`), forward shape &
   finiteness, gradient flow & stop-gradient isolation, legacy metadata defaulting to
   `conditioned_heads=False`, `conditioned_heads=True` metadata round-trip, and
   `export.py` (`unroll_transformer=True` + StableHLO) parity.
3. Rust CSV sustain extension (`sustain_extend_notes`) parity against Python
   `ParsedMidi.sustain_extended_label_notes()` across all edge cases, plus end-to-end
   synthetic WAV + CSV + `.pedal.csv` loading via `grain_loader` and `maestro_dataset`.
"""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import types

import equinox as eqx
import jax
import jax.experimental.mesh_utils as mesh_utils
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import numpy as np
import optax
import orbax.checkpoint as ocp
import pytest
import soundfile as sf

import evaluate as evaluate_module
import export as export_module
from export import COREML_OUTPUT_NAMES, export_model_to_stablehlo
import grain_loader
import infer as infer_module
from labels import (
    FRAME_OFFSET,
    FRAME_SLICE,
    NUM_PEDAL_CHANNELS,
    NUM_PIANO_KEYS,
    OFFSET_OFFSET,
    ONSET_OFFSET,
    PACKED_HEAD_DIM,
    PACKED_TARGET_DIM,
    PEDAL_MASK_INDEX,
    VELOCITY_MASK_SLICE,
    build_factored_targets,
    parse_events_csv,
)
from losses import compute_transcription_loss
from maestro_dataset import ParsedMidi, create_mixed_dataset_loader
from model import (
    ConditionedDecoder,
    Decoder,
    OutputSequenceGenerator,
    TranscriptionHeads,
    count_model_parameters,
    get_model_metadata,
    model_config,
)
from rope import precompute_frequencies
import train as train_module


def _small_config(**overrides):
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


def _small_dft_config(**overrides):
    cfg = dict(model_config)
    cfg.update(
        stem="dft",
        sample_rate=1600,
        dft_n_fft=64,
        dft_hop_length=20,
        dft_n_bins=16,
        dft_fmin=27.5,
        dft_fmax=800.0,
        dft_backbone_channels=[4, 8],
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


class _NoopWriter:
    def add_scalar(self, *args, **kwargs):
        pass

    def add_figure(self, *args, **kwargs):
        pass

    def flush(self):
        pass


# =============================================================================
# 1. FP32 EMA Tests
# =============================================================================


def test_ema_decay_validation_and_warmup_formula():
    assert train_module.validate_ema_decay(0.0) == 0.0
    assert train_module.validate_ema_decay(0.999) == pytest.approx(0.999)

    for bad in (-0.01, 1.0, 1.001, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError):
            train_module.validate_ema_decay(bad)

    # CLI validation
    default_args = train_module.parse_args([])
    assert default_args.ema_decay == pytest.approx(0.999)
    assert train_module.parse_args(["--ema-decay", "0.0"]).ema_decay == 0.0
    assert train_module.parse_args(["--ema-decay", "0.995"]).ema_decay == pytest.approx(0.995)
    for bad_flag in ("-0.1", "1.0", "1.5", "nan", "inf"):
        with pytest.raises(SystemExit):
            train_module.parse_args(["--ema-decay", bad_flag])

    # Warmup-adjusted effective decay: min(ema_decay, (1 + ema_step) / (10 + ema_step))
    for step, expected in [
        (0, 1.0 / 10.0),
        (1, 2.0 / 11.0),
        (5, 6.0 / 15.0),
        (90, 91.0 / 100.0),
        (10000, 0.999),
    ]:
        got = float(train_module.compute_ema_effective_decay(0.999, step))
        assert got == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_ema_preserves_fp32_precision_under_bf16_updates():
    """Small updates must accumulate cleanly in FP32 EMA even if incoming params are BF16."""
    init_bf16 = {"w": jnp.ones((4,), dtype=jnp.bfloat16)}
    ema = train_module.init_ema_params(init_bf16)
    assert ema["w"].dtype == jnp.float32

    # In BF16, 1.0 + 1e-4 == 1.0 (stalls completely because BF16 ULP at 1.0 is ~0.0078).
    # In FP32 EMA, moving toward 1.0 + 0.0078125 with decay=0.999 gives +7.8125e-6 per step.
    shifted_bf16 = {"w": jnp.full((4,), 1.0 + 2.0**-7, dtype=jnp.bfloat16)}
    assert not jnp.array_equal(shifted_bf16["w"], init_bf16["w"])

    ema_step = jnp.int32(10000)  # past warmup -> effective decay = 0.999
    ema_next, step_next = train_module.update_ema_params(ema, shifted_bf16, 0.999, ema_step)
    assert ema_next["w"].dtype == jnp.float32
    assert int(step_next) == 10001
    expected = 1.0 + (1.0 - 0.999) * (float(shifted_bf16["w"][0]) - 1.0)
    np.testing.assert_allclose(np.asarray(ema_next["w"]), expected, rtol=1e-6, atol=1e-7)
    # Verify BF16 arithmetic would have stalled to exactly 1.0 while FP32 EMA advanced
    assert float(jnp.bfloat16(expected)) == 1.0
    assert float(ema_next["w"][0]) > 1.0


def test_ema_training_skipped_step_protection_and_checkpoint_roundtrip(tmp_path):
    """EMA updates only on non-skipped steps, stays FP32, saves/restores cleanly, and errors cleanly when absent."""
    cfg = _small_config(conditioned_heads=True)
    rope = precompute_frequencies(cfg["attention_size"], 64)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    keys = jnp.stack([jax.random.PRNGKey(101)])
    model_ens, state_ens = make_ens(keys)
    model_ens = infer_module.change_fp_precision(model_ens, jnp.float32)

    tx = optax.sgd(0.05)
    opt_state_ens = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(model_ens)

    audio_good = jax.random.normal(jax.random.PRNGKey(102), (2, 2, 100), dtype=jnp.float32)
    events_good = jnp.zeros((2, 10, PACKED_TARGET_DIM), dtype=jnp.float32)
    events_good = events_good.at[:, 2, 10].set(1.0)
    events_good = events_good.at[:, 2:5, FRAME_OFFSET + 10].set(1.0)
    events_good = events_good.at[:, :, PEDAL_MASK_INDEX].set(1.0)

    # Step 1: valid -> ema_step becomes 1, saved at step 1
    # Step 2: NaN audio -> non-finite loss/grads -> skipped! ema_step must stay 1, params & ema unchanged!
    # Step 3: valid -> ema_step becomes 2, saved at step 3
    audio_nan = jnp.full_like(audio_good, jnp.nan)
    batches = [
        (events_good, audio_good),
        (events_good, audio_nan),
        (events_good, audio_good),
    ]

    ckpt_dir = tmp_path / "ema_ckpt"
    ckpt_opts = ocp.CheckpointManagerOptions(max_to_keep=5, save_interval_steps=1)
    ckpt_mgr = ocp.CheckpointManager(
        ckpt_dir,
        options=ckpt_opts,
        item_names=("params", "state", "ema_params", "ema_state"),
        metadata=get_model_metadata(cfg),
    )

    device_mesh = mesh_utils.create_device_mesh((len(jax.devices()),))
    mesh = Mesh(device_mesh, axis_names=("_",))
    sharding = NamedSharding(mesh, PartitionSpec())

    init_params = jax.tree_util.tree_map(
        lambda x: np.array(x, copy=True), eqx.filter(model_ens, eqx.is_inexact_array)
    )

    trained_model, trained_state, _ = train_module.train(
        summary_writer=_NoopWriter(),
        model_ensemble=model_ens,
        state_ensemble=state_ens,
        tx=tx,
        data_loader=batches,
        opt_state_ensemble=opt_state_ens,
        checkpoint_manager=ckpt_mgr,
        learning_rate_schedule=lambda s: 0.05,
        device_mesh=device_mesh,
        num_model_output_frames=10,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=1,
        num_steps=3,
        print_every=100,
        testset_loss_every=100,
        key=jax.random.PRNGKey(103),
        ema_decay=0.999,
    )
    ckpt_mgr.wait_until_finished()

    # Step 2 was skipped, so only steps 1 and 3 were saved!
    assert ckpt_mgr.all_steps() == [1, 3]

    # Restore step 3 via restore_training_checkpoint: ema_step MUST be 2 (NOT 3!)
    fresh_model, fresh_state = make_ens(jnp.stack([jax.random.PRNGKey(999)]))
    restored_m, restored_s, restored_ema, restored_ema_step = train_module.restore_training_checkpoint(
        ckpt_mgr,
        ckpt_dir,
        3,
        fresh_model,
        fresh_state,
        sharding,
        ema_decay=0.999,
    )
    assert int(restored_ema_step[0]) == 2
    for leaf in jax.tree_util.tree_leaves(restored_ema):
        if eqx.is_inexact_array(leaf):
            assert leaf.dtype == jnp.float32

    # Check step 1 and step 3 raw vs EMA via infer.load_newest_checkpoint
    raw_loaded, _ = infer_module.load_newest_checkpoint(ckpt_dir, model_replication=False, use_ema=False)
    ema_loaded, _ = infer_module.load_newest_checkpoint(ckpt_dir, model_replication=False, use_ema=True)

    raw_leaves = jax.tree_util.tree_leaves(eqx.filter(raw_loaded, eqx.is_inexact_array))
    ema_leaves = jax.tree_util.tree_leaves(eqx.filter(ema_loaded, eqx.is_inexact_array))
    init_leaves = jax.tree_util.tree_leaves(init_params)
    trained_leaves = jax.tree_util.tree_leaves(eqx.filter(trained_model, eqx.is_inexact_array))
    restored_ema_leaves = jax.tree_util.tree_leaves(restored_ema)

    # Raw loaded matches final trained weights; EMA loaded matches saved ema_params
    for r_l, t_l in zip(raw_leaves, trained_leaves):
        np.testing.assert_array_equal(np.asarray(r_l), np.asarray(t_l[0]))
    for e_l, re_l in zip(ema_leaves, restored_ema_leaves):
        assert e_l.dtype == jnp.float32
        np.testing.assert_array_equal(np.asarray(e_l), np.asarray(re_l[0]))

    # Raw and EMA weights must differ from each other and from initial weights
    max_raw_vs_ema = max(float(jnp.max(jnp.abs(r - e))) for r, e in zip(raw_leaves, ema_leaves))
    max_ema_vs_init = max(float(jnp.max(jnp.abs(e - i[0]))) for e, i in zip(ema_leaves, init_leaves))
    assert max_raw_vs_ema > 1e-6
    assert max_ema_vs_init > 1e-6


def test_legacy_checkpoint_backward_compat_and_use_ema_loud_error(tmp_path):
    """Legacy ('params', 'state')-only checkpoints without conditioned_heads restore bit-identically,
    resume cleanly with EMA enabled, and fail loudly with ValueError when --use-ema is requested."""
    legacy_cfg = _small_config(conditioned_heads=False)
    legacy_meta_model = dict(legacy_cfg)
    legacy_meta_model.pop("conditioned_heads", None)  # simulate pre-Phase-2 metadata

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_legacy_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(legacy_cfg, k)

    ens, st = make_legacy_ens(jnp.stack([jax.random.PRNGKey(201)]))
    assert isinstance(ens.decoder, Decoder)

    ckpt_dir = tmp_path / "legacy_ckpt"
    legacy_mgr = ocp.CheckpointManager(
        ckpt_dir,
        item_names=("params", "state"),
        metadata={"model": legacy_meta_model},
    )
    legacy_mgr.save(
        10,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(eqx.filter(ens, eqx.is_inexact_array)),
            state=ocp.args.StandardSave(st),
        ),
    )
    legacy_mgr.wait_until_finished()

    # 1. resolve_checkpoint_model_config defaults missing conditioned_heads -> False
    resolved = infer_module.resolve_checkpoint_model_config(legacy_mgr.metadata())
    assert resolved["conditioned_heads"] is False

    # 2. infer.load_newest_checkpoint(use_ema=False) loads legacy Decoder bit-identically
    loaded_raw, _ = infer_module.load_newest_checkpoint(ckpt_dir, model_replication=False, use_ema=False)
    assert loaded_raw.conditioned_heads is False
    assert isinstance(loaded_raw.decoder, Decoder)
    for orig, rest in zip(
        jax.tree_util.tree_leaves(eqx.filter(ens, eqx.is_inexact_array)),
        jax.tree_util.tree_leaves(eqx.filter(loaded_raw, eqx.is_inexact_array)),
    ):
        np.testing.assert_array_equal(np.asarray(orig[0]), np.asarray(rest))

    # 3. infer.load_newest_checkpoint(use_ema=True) fails loudly with ValueError
    with pytest.raises(ValueError, match="ema_params"):
        infer_module.load_newest_checkpoint(ckpt_dir, model_replication=False, use_ema=True)

    # 4. Resuming training with ema_decay=0.999 from legacy checkpoint initializes FP32 EMA from params
    resume_mgr = ocp.CheckpointManager(
        ckpt_dir,
        item_names=("params", "state", "ema_params", "ema_state"),
        metadata={"model": legacy_cfg},
    )
    mesh = Mesh(mesh_utils.create_device_mesh((len(jax.devices()),)), axis_names=("_",))
    sharding = NamedSharding(mesh, PartitionSpec())
    fresh_ens, fresh_st = make_legacy_ens(jnp.stack([jax.random.PRNGKey(999)]))

    resumed_m, _, ema_params, ema_step = train_module.restore_training_checkpoint(
        resume_mgr,
        ckpt_dir,
        10,
        fresh_ens,
        fresh_st,
        sharding,
        ema_decay=0.999,
    )
    assert int(ema_step[0]) == 0
    for orig, res_l, ema_l in zip(
        jax.tree_util.tree_leaves(eqx.filter(ens, eqx.is_inexact_array)),
        jax.tree_util.tree_leaves(eqx.filter(resumed_m, eqx.is_inexact_array)),
        jax.tree_util.tree_leaves(ema_params),
    ):
        assert ema_l.dtype == jnp.float32
        np.testing.assert_array_equal(np.asarray(orig), np.asarray(res_l))
        np.testing.assert_array_equal(np.asarray(orig.astype(jnp.float32)), np.asarray(ema_l))


def test_use_ema_cli_flags_in_infer_evaluate_and_export(tmp_path):
    """--use-ema CLI flag is parsed cleanly by infer.py, evaluate.py, and export.py."""
    assert infer_module.build_arg_parser().parse_args(["in.wav"]).use_ema is False
    assert infer_module.build_arg_parser().parse_args(["in.wav", "--use-ema"]).use_ema is True

    assert evaluate_module.parse_args([str(tmp_path)]).use_ema is False
    assert evaluate_module.parse_args([str(tmp_path), "--use-ema"]).use_ema is True

    assert export_module.build_arg_parser().parse_args([]).use_ema is False
    assert export_module.build_arg_parser().parse_args(["--use-ema"]).use_ema is True


# =============================================================================
# 2. Conditioned Heads Tests
# =============================================================================


def test_conditioned_heads_forward_gradients_stop_gradient_and_metadata_roundtrip(tmp_path):
    """ConditionedDecoder shapes, LayerScale init, onset/pedal conditioning, stop_gradient isolation, and Orbax roundtrip."""
    assert model_config["conditioned_heads"] is True
    assert get_model_metadata()["model"]["conditioned_heads"] is True
    assert train_module.parse_args([]).conditioned_heads is True
    assert train_module.parse_args(["--no-conditioned-heads"]).conditioned_heads is False

    cfg = _small_dft_config(conditioned_heads=True)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(301))
    assert model.conditioned_heads is True
    assert isinstance(model.decoder, ConditionedDecoder)
    np.testing.assert_allclose(np.asarray(model.decoder.cond_gamma), 1e-2, atol=1e-7)

    # Parameter count delta between conditioned_heads=True and False matches exact conv+LN+LayerScale count
    cfg_plain = _small_dft_config(conditioned_heads=False)
    model_plain, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg_plain, jax.random.PRNGKey(301))
    assert isinstance(model_plain.decoder, Decoder)
    d = cfg["dims"][-1]
    expected_delta = d * (d + NUM_PIANO_KEYS + NUM_PEDAL_CHANNELS) * 3 + d + 2 * d + d
    counts_cond = count_model_parameters(model)
    counts_plain = count_model_parameters(model_plain)
    assert counts_cond["decoder"] - counts_plain["decoder"] == expected_delta
    assert counts_cond["trainable_total"] - counts_plain["trainable_total"] == expected_delta

    rope = precompute_frequencies(cfg["attention_size"], 64)
    audio = jax.random.normal(jax.random.PRNGKey(302), (2, 200), dtype=jnp.float32)  # hop=20 -> 10 frames

    (logits, probs), _ = model(audio, state, rope)
    assert isinstance(logits, TranscriptionHeads)
    assert logits.to_packed().shape == (10, PACKED_HEAD_DIM)
    assert probs.to_packed().shape == (10, PACKED_HEAD_DIM)
    for leaf in jax.tree_util.tree_leaves((logits, probs)):
        assert jnp.all(jnp.isfinite(leaf))

    # Conditioning dependence: perturbing onset_head.bias or pedal_head.bias changes frame/offset/velocity logits
    model_onset_bump = eqx.tree_at(
        lambda m: m.decoder.onset_head.bias, model, model.decoder.onset_head.bias + 5.0
    )
    (logits_onset_bump, _), _ = model_onset_bump(audio, state, rope)
    assert float(jnp.max(jnp.abs(logits_onset_bump.frame - logits.frame))) > 1e-5
    assert float(jnp.max(jnp.abs(logits_onset_bump.offset - logits.offset))) > 1e-5
    assert float(jnp.max(jnp.abs(logits_onset_bump.velocity - logits.velocity))) > 1e-5

    model_pedal_bump = eqx.tree_at(
        lambda m: m.decoder.pedal_head.bias, model, model.decoder.pedal_head.bias + 5.0
    )
    (logits_pedal_bump, _), _ = model_pedal_bump(audio, state, rope)
    assert float(jnp.max(jnp.abs(logits_pedal_bump.frame - logits.frame))) > 1e-5

    # Full loss gradient flow: every decoder conditioning & head weight receives non-zero finite grads
    targets = jnp.zeros((10, PACKED_TARGET_DIM), dtype=jnp.float32)
    targets = targets.at[2, ONSET_OFFSET + 39].set(1.0)
    targets = targets.at[6, OFFSET_OFFSET + 39].set(1.0)
    targets = targets.at[2:6, FRAME_OFFSET + 39].set(1.0)
    targets = targets.at[2:6, 3 * NUM_PIANO_KEYS + 39].set(0.75)
    targets = targets.at[2, 356 + 39].set(1.0)  # attack velocity mask
    targets = targets.at[:, PEDAL_MASK_INDEX].set(1.0)

    def total_loss(m):
        (lg, _), _ = m(audio, state, rope)
        return compute_transcription_loss(lg, targets)

    loss_val, grads = eqx.filter_value_and_grad(total_loss)(model)
    assert jnp.isfinite(loss_val)
    for arr in (
        grads.decoder.onset_head.weight,
        grads.decoder.pedal_head.weight,
        grads.decoder.cond_conv.weight,
        grads.decoder.cond_norm.weight,
        grads.decoder.cond_gamma,
        grads.decoder.frame_head.weight,
        grads.decoder.offset_head.weight,
        grads.decoder.velocity_head.weight,
    ):
        assert jnp.all(jnp.isfinite(arr))
        assert float(jnp.linalg.norm(arr)) > 0.0

    # Stop-gradient isolation: frame-only loss must NOT leak gradients into onset_head or pedal_head,
    # while cond_conv / cond_gamma / frame_head / trunk DO receive gradients.
    def frame_only_loss(m):
        (lg, _), _ = m(audio, state, rope)
        return compute_transcription_loss(
            lg,
            targets,
            weights={"onset": 0.0, "offset": 0.0, "frame": 1.0, "velocity": 0.0, "pedal": 0.0},
        )

    _, f_grads = eqx.filter_value_and_grad(frame_only_loss)(model)
    assert float(jnp.max(jnp.abs(f_grads.decoder.onset_head.weight))) == 0.0
    assert float(jnp.max(jnp.abs(f_grads.decoder.onset_head.bias))) == 0.0
    assert float(jnp.max(jnp.abs(f_grads.decoder.pedal_head.weight))) == 0.0
    assert float(jnp.max(jnp.abs(f_grads.decoder.pedal_head.bias))) == 0.0
    assert float(jnp.linalg.norm(f_grads.decoder.cond_conv.weight)) > 0.0
    assert float(jnp.linalg.norm(f_grads.decoder.cond_gamma)) > 0.0
    assert float(jnp.linalg.norm(f_grads.decoder.frame_head.weight)) > 0.0

    # Metadata round-trip with Orbax checkpoint
    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    ens, st = make_ens(jnp.stack([jax.random.PRNGKey(303)]))
    ckpt_dir = tmp_path / "cond_ckpt"
    mgr = ocp.CheckpointManager(
        ckpt_dir,
        item_names=("params", "state"),
        metadata=get_model_metadata(cfg),
    )
    mgr.save(
        1,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(eqx.filter(ens, eqx.is_inexact_array)),
            state=ocp.args.StandardSave(st),
        ),
    )
    mgr.wait_until_finished()

    restored, restored_state = infer_module.load_newest_checkpoint(ckpt_dir, model_replication=False)
    assert restored.conditioned_heads is True
    assert isinstance(restored.decoder, ConditionedDecoder)
    single_orig = jax.tree_util.tree_map(lambda x: x[0] if eqx.is_array(x) else x, ens)
    single_state = jax.tree_util.tree_map(lambda x: x[0] if eqx.is_array(x) else x, st)
    single_orig = eqx.nn.inference_mode(single_orig)
    _, orig_probs = single_orig.predict(single_state, audio, rope)
    _, rest_probs = restored.predict(restored_state, audio, rope)
    np.testing.assert_allclose(np.asarray(orig_probs.to_packed()), np.asarray(rest_probs.to_packed()), atol=1e-6)


def test_conditioned_heads_export_and_unroll_parity():
    """ConditionedDecoder exports cleanly via jax.export (unroll_transformer=True) in FP32 & FP16 with forward parity."""
    cfg = _small_dft_config(conditioned_heads=True)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(401))
    model = eqx.nn.inference_mode(model)

    sample_rate = cfg["sample_rate"]
    duration = 0.25  # 400 samples, hop=20 -> 20 frames
    rope = precompute_frequencies(cfg["attention_size"], 64)
    x_f32 = jax.random.normal(jax.random.PRNGKey(402), (2, int(sample_rate * duration)), dtype=jnp.float32)

    # Normal (lax.scan) vs unroll_transformer=True parity
    logits_scan, probs_scan = model.predict(state, x_f32, rope, unroll_transformer=False)
    logits_unroll, probs_unroll = model.predict(state, x_f32, rope, unroll_transformer=True)
    np.testing.assert_allclose(
        np.asarray(logits_scan.to_packed()), np.asarray(logits_unroll.to_packed()), atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(probs_scan.to_packed()), np.asarray(probs_unroll.to_packed()), atol=1e-5, rtol=1e-5
    )

    for dtype in (jnp.float32, jnp.float16):
        cast_model = infer_module.change_fp_precision(model, dtype)
        x_in = x_f32.astype(dtype)
        jax_exported, hlo_module = export_model_to_stablehlo(
            cast_model,
            state,
            sample_rate=sample_rate,
            duration=duration,
            attention_size=cfg["attention_size"],
            max_pos=64,
            dtype=dtype,
            unroll_transformer=True,
        )
        assert hlo_module is not None
        assert len(jax_exported.out_avals) == len(COREML_OUTPUT_NAMES) == 5
        assert [aval.shape for aval in jax_exported.out_avals] == [
            (20, NUM_PIANO_KEYS),
            (20, NUM_PIANO_KEYS),
            (20, NUM_PIANO_KEYS),
            (20, NUM_PIANO_KEYS),
            (20, NUM_PEDAL_CHANNELS),
        ]
        mlir_text = jax_exported.mlir_module()
        assert "stablehlo.custom_call" not in mlir_text
        assert "stablehlo.scatter" not in mlir_text
        assert "stablehlo.while" not in mlir_text
        assert "stablehlo.convolution" in mlir_text

        # Exported callable matches model.predict directly
        exported_probs = jax_exported.call(x_in)
        _, direct_probs = cast_model.predict(state, x_in, rope, unroll_transformer=True)
        for name in COREML_OUTPUT_NAMES:
            np.testing.assert_allclose(
                np.asarray(getattr(exported_probs, name), dtype=np.float32),
                np.asarray(getattr(direct_probs, name), dtype=np.float32),
                atol=1e-4,
                rtol=1e-4,
            )


# =============================================================================
# 3. Rust CSV Sustain Extension Parity & Loader Plumbing Tests
# =============================================================================


def _require_modelutil():
    import modelutil

    if not hasattr(modelutil, "build_csv_frame_targets"):
        pytest.skip("Compiled Phase 2.1 modelutil extension not available")
    return modelutil


def test_rust_csv_sustain_extension_parity_with_python_maestro(tmp_path):
    """Rust CSV sustain extension matches ParsedMidi.sustain_extended_label_notes() bit-for-bit across all edge cases."""
    modelutil = _require_modelutil()

    # Edge cases:
    # 1. C4 (60): released during pedal 1 -> capped at re-articulated C4 onset (1.00)
    # 2. C4 (60): re-articulated during pedal 1 -> extended to pedal 1 release (1.80)
    # 3. E4 (64): released BEFORE pedal 1 -> untouched (0.15)
    # 4. E4 (64): released DURING pedal 1 -> extended to pedal 1 release (1.80)
    # 5. G4 (67): overlapping same-key notes during pedal 2 -> never shortened below original offset
    # 6. A4 (69): cross-window sustain! starts 4.60, key up 4.80, pedal 4.40..5.80 -> carries into window 1!
    # 7. B4 (71): pedal held past last note -> extended to pedal release (5.80)
    # 8. C5 (72): ends inside sub-threshold CC64=63 (0.496063) -> NOT extended
    # 9. D5 (74): ends inside exact CC64=64 (0.503937) -> extended!
    note_csv = (
        "time,duration,key,velocity,event_type\n"
        "0.20,0.30,60,0.70,note\n"
        "1.00,0.20,60,0.85,note\n"
        "0.05,0.10,64,0.60,note\n"
        "0.40,0.30,64,0.65,note\n"
        "2.10,0.50,67,0.50,note\n"
        "2.40,0.10,67,0.90,note\n"
        "4.60,0.20,69,0.75,note\n"
        "5.10,0.20,71,0.80,note\n"
        "6.10,0.20,72,0.55,note\n"
        "7.10,0.20,74,0.95,note\n"
    )
    pedal_csv = (
        "time,duration,value\n"
        "0.18,1.62,1.000000000\n"
        "2.00,1.50,0.795275591\n"
        "4.40,1.40,1.000000000\n"
        "6.00,0.80,0.496062992\n"
        "7.00,1.20,0.503937008\n"
    )

    csv_path = tmp_path / "perf.csv"
    pedal_path = tmp_path / "perf.pedal.csv"
    csv_path.write_text(note_csv, encoding="utf-8")
    pedal_path.write_text(pedal_csv, encoding="utf-8")

    notes, pedals, has_pedal = parse_events_csv(csv_path, pedal_path)
    assert has_pedal is True

    # Python ParsedMidi reference: CC64 >= 64 pedal intervals only (matching MIDI parser threshold=64)
    cc64_intervals = [
        (p.onset_sec, p.offset_sec) for p in pedals if int(np.floor(p.value * 127.0 + 0.5)) >= 64
    ]
    parsed_py = ParsedMidi(
        notes=[],
        pedal_events=[],
        pedal_intervals=cc64_intervals,
        duration_sec=10.0,
        label_notes=notes,
        label_pedals=pedals,
        has_pedal=True,
    )
    py_sustain_notes = parsed_py.sustain_extended_label_notes()

    dpf = 0.02
    num_frames = 250  # 5.0 s per window

    for win_idx, win_start in enumerate((0.0, 5.0)):
        # apply_sustain=True parity
        rust_sustain = modelutil.build_csv_frame_targets(
            note_csv, num_frames, win_start, dpf, pedal_csv_contents=pedal_csv, apply_sustain=True
        )
        py_sustain = build_factored_targets(
            py_sustain_notes,
            num_frames=num_frames,
            duration_per_frame=dpf,
            pedals=pedals,
            has_pedal=True,
            window_start_sec=win_start,
        )
        np.testing.assert_allclose(rust_sustain, py_sustain, atol=1e-5, err_msg=f"sustain win {win_idx}")
        np.testing.assert_array_equal(rust_sustain[:, FRAME_SLICE], py_sustain[:, FRAME_SLICE])
        np.testing.assert_array_equal(rust_sustain[:, VELOCITY_MASK_SLICE], py_sustain[:, VELOCITY_MASK_SLICE])

        # apply_sustain=False parity
        rust_raw = modelutil.build_csv_frame_targets(
            note_csv, num_frames, win_start, dpf, pedal_csv_contents=pedal_csv, apply_sustain=False
        )
        py_raw = build_factored_targets(
            notes,
            num_frames=num_frames,
            duration_per_frame=dpf,
            pedals=pedals,
            has_pedal=True,
            window_start_sec=win_start,
        )
        np.testing.assert_allclose(rust_raw, py_raw, atol=1e-5, err_msg=f"raw win {win_idx}")
        np.testing.assert_array_equal(rust_raw[:, FRAME_SLICE], py_raw[:, FRAME_SLICE])

    # Cross-window carry-in check on window 1: A4 (key 69-21=48) was released at 4.80s in key-up,
    # but extended to 5.80s -> frame active at frames 0..40 of window 1 ONLY when apply_sustain=True!
    rust_w1_sustain = modelutil.build_csv_frame_targets(
        note_csv, num_frames, 5.0, dpf, pedal_csv_contents=pedal_csv, apply_sustain=True
    )
    rust_w1_raw = modelutil.build_csv_frame_targets(
        note_csv, num_frames, 5.0, dpf, pedal_csv_contents=pedal_csv, apply_sustain=False
    )
    a4_key = 69 - 21
    assert np.all(rust_w1_sustain[:40, FRAME_OFFSET + a4_key] == 1.0)
    assert np.all(rust_w1_raw[:40, FRAME_OFFSET + a4_key] == 0.0)

    # Missing .pedal.csv -> apply_sustain=True and False are identical, pedal_mask == 0
    legacy_csv = "time,duration,key,velocity\n0.20,0.30,60,0.70\n"
    rust_no_ped_t = modelutil.build_csv_frame_targets(legacy_csv, num_frames, 0.0, dpf, apply_sustain=True)
    rust_no_ped_f = modelutil.build_csv_frame_targets(legacy_csv, num_frames, 0.0, dpf, apply_sustain=False)
    np.testing.assert_array_equal(rust_no_ped_t, rust_no_ped_f)
    assert np.all(rust_no_ped_t[:, PEDAL_MASK_INDEX] == 0.0)


def test_grain_loader_and_train_cli_apply_sustain_plumbing(tmp_path):
    """grain_loader and create_mixed_dataset_loader default apply_sustain=True and respect apply_sustain=False."""
    _require_modelutil()

    sr = 16000
    dur = 5.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
    wave = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    sf.write(str(tmp_path / "clip.wav"), np.stack([wave, wave], axis=1), sr)
    (tmp_path / "clip.csv").write_text(
        "time,duration,key,velocity,event_type\n"
        "0.40,0.40,60,0.80,note\n",
        encoding="utf-8",
    )
    (tmp_path / "clip.pedal.csv").write_text(
        "time,duration,value\n"
        "0.30,1.70,1.000000000\n",  # pedal held to 2.00s -> extends C4 from 0.80s (f40) to 2.00s (f100)
        encoding="utf-8",
    )

    c4 = 60 - 21

    # Default apply_sustain=True via grain_loader.create_dataset_loader
    loader_sustain = grain_loader.create_dataset_loader(
        dataset_dir=tmp_path,
        batch_size=1,
        num_workers=0,
        num_epochs=1,
        sample_rate=sr,
        duration=dur,
        output_divisions=250,
    )
    events_sustain, _audio = next(loader_sustain)
    # Frame 80 (1.60s) is active under sustain extension, inactive under raw note-off
    assert float(events_sustain[0, 80, FRAME_OFFSET + c4]) == 1.0
    assert float(events_sustain[0, 100, OFFSET_OFFSET + c4]) == pytest.approx(1.0, abs=1e-2)

    # Explicit apply_sustain=False via grain_loader.create_dataset_loader
    loader_raw = grain_loader.create_dataset_loader(
        dataset_dir=tmp_path,
        batch_size=1,
        num_workers=0,
        num_epochs=1,
        sample_rate=sr,
        duration=dur,
        output_divisions=250,
        apply_sustain=False,
    )
    events_raw, _audio = next(loader_raw)
    assert float(events_raw[0, 80, FRAME_OFFSET + c4]) == 0.0
    assert float(events_raw[0, 40, OFFSET_OFFSET + c4]) == pytest.approx(1.0, abs=1e-2)

    # Mixed loader with maestro_dir=None forwards apply_sustain cleanly
    mixed_sustain = create_mixed_dataset_loader(
        bouncer_dir=tmp_path,
        maestro_dir=None,
        batch_size=1,
        num_workers=0,
        num_epochs=1,
        sample_rate=sr,
        duration=dur,
        output_divisions=250,
        apply_sustain=True,
    )
    ev_mix_s, _ = next(mixed_sustain)
    assert float(ev_mix_s[0, 80, FRAME_OFFSET + c4]) == 1.0

    mixed_raw = create_mixed_dataset_loader(
        bouncer_dir=tmp_path,
        maestro_dir=None,
        batch_size=1,
        num_workers=0,
        num_epochs=1,
        sample_rate=sr,
        duration=dur,
        output_divisions=250,
        apply_sustain=False,
    )
    ev_mix_r, _ = next(mixed_raw)
    assert float(ev_mix_r[0, 80, FRAME_OFFSET + c4]) == 0.0

    # train.py CLI flags align both --apply-sustain and --maestro-apply-sustain (default True)
    assert train_module.parse_args([]).maestro_apply_sustain is True
    assert train_module.parse_args(["--no-apply-sustain"]).maestro_apply_sustain is False
    assert train_module.parse_args(["--no-maestro-apply-sustain"]).maestro_apply_sustain is False
    assert train_module.parse_args(["--apply-sustain"]).maestro_apply_sustain is True


# =============================================================================
# 4. Codex Review Regression Tests (All 4 P1s + All 5 P2s)
# =============================================================================


def test_p1_1_legacy_checkpoint_resume_and_missing_metadata_dict(tmp_path):
    """P1-1: Missing 'model' metadata defaults to conditioned_heads=False, and train.py resolves
    checkpoint architecture before constructing the model (raising clearly on explicit conflicts)."""
    # 1. resolve_checkpoint_model_config with no 'model' dict at all -> conditioned_heads=False
    for meta in (None, {}, {"other_key": 123}, {"model": None}):
        resolved = infer_module.resolve_checkpoint_model_config(meta)
        assert resolved["conditioned_heads"] is False

    # 2. Save a legacy checkpoint with NO 'model' metadata dict (simulating oldest checkpoints)
    legacy_cfg = _small_config(stem="raw", conditioned_heads=False)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_legacy_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(legacy_cfg, k)

    ens, st = make_legacy_ens(jnp.stack([jax.random.PRNGKey(501)]))
    assert isinstance(ens.decoder, Decoder)

    ckpt_no_meta_dir = tmp_path / "oldest_legacy_ckpt"
    mgr_no_meta = ocp.CheckpointManager(ckpt_no_meta_dir, item_names=("params", "state"), metadata={})
    mgr_no_meta.save(
        5,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(eqx.filter(ens, eqx.is_inexact_array)),
            state=ocp.args.StandardSave(st),
        ),
    )
    mgr_no_meta.wait_until_finished()

    # Passing config=None uses resolve_checkpoint_model_config({}) -> conditioned_heads=False.
    # Use a legacy checkpoint whose metadata has custom dims/depths but lacks conditioned_heads
    # to test full default CLI resume through train.resolve_training_model_config + restore.
    legacy_meta_model = dict(legacy_cfg)
    legacy_meta_model.pop("conditioned_heads", None)
    legacy_meta_model.pop("stem", None)
    ckpt_legacy_dir = tmp_path / "legacy_resume_ckpt"
    mgr_legacy = ocp.CheckpointManager(
        ckpt_legacy_dir,
        item_names=("params", "state"),
        metadata={"model": legacy_meta_model},
    )
    mgr_legacy.save(
        7,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(eqx.filter(ens, eqx.is_inexact_array)),
            state=ocp.args.StandardSave(st),
        ),
    )
    mgr_legacy.wait_until_finished()

    # Default CLI args (conditioned_heads=True by default, NOT explicitly passed)
    default_args = train_module.parse_args(["--checkpoint-dir", str(ckpt_legacy_dir)])
    assert default_args.conditioned_heads is True
    assert "conditioned_heads" not in getattr(default_args, "_explicit_args", set())

    active_cfg, existing_step = train_module.resolve_training_model_config(
        default_args.checkpoint_dir,
        stem=default_args.stem,
        conditioned_heads=bool(default_args.conditioned_heads),
        explicit_args=getattr(default_args, "_explicit_args", set()),
    )
    assert existing_step == 7
    assert active_cfg["stem"] == "raw"
    assert active_cfg["conditioned_heads"] is False

    # Construct model from resolved active_cfg and restore cleanly via Orbax (no cond_conv error!)
    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_from_resolved(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(active_cfg, k)

    fresh_ens, fresh_st = make_from_resolved(jnp.stack([jax.random.PRNGKey(999)]))
    assert isinstance(fresh_ens.decoder, Decoder)
    resume_mgr = ocp.CheckpointManager(
        ckpt_legacy_dir,
        item_names=("params", "state", "ema_params", "ema_state"),
        metadata=get_model_metadata(active_cfg),
    )
    mesh = Mesh(mesh_utils.create_device_mesh((len(jax.devices()),)), axis_names=("_",))
    sharding = NamedSharding(mesh, PartitionSpec())
    restored_m, _, ema_p, ema_s = train_module.restore_training_checkpoint(
        resume_mgr,
        ckpt_legacy_dir,
        existing_step,
        fresh_ens,
        fresh_st,
        sharding,
        ema_decay=0.999,
    )
    assert isinstance(restored_m.decoder, Decoder)
    assert int(ema_s[0]) == 0
    for orig, rest in zip(
        jax.tree_util.tree_leaves(eqx.filter(ens, eqx.is_inexact_array)),
        jax.tree_util.tree_leaves(eqx.filter(restored_m, eqx.is_inexact_array)),
    ):
        np.testing.assert_array_equal(np.asarray(orig), np.asarray(rest))

    # Explicit conflicting CLI flags must raise ValueError cleanly!
    conflict_cond_args = train_module.parse_args(
        ["--checkpoint-dir", str(ckpt_legacy_dir), "--conditioned-heads"]
    )
    with pytest.raises(ValueError, match="conditioned_heads"):
        train_module.resolve_training_model_config(
            conflict_cond_args.checkpoint_dir,
            stem=conflict_cond_args.stem,
            conditioned_heads=bool(conflict_cond_args.conditioned_heads),
            explicit_args=getattr(conflict_cond_args, "_explicit_args", set()),
        )

    conflict_stem_args = train_module.parse_args(
        ["--checkpoint-dir", str(ckpt_legacy_dir), "--stem", "dft"]
    )
    with pytest.raises(ValueError, match="stem"):
        train_module.resolve_training_model_config(
            conflict_stem_args.checkpoint_dir,
            stem=conflict_stem_args.stem,
            conditioned_heads=bool(conflict_stem_args.conditioned_heads),
            explicit_args=getattr(conflict_stem_args, "_explicit_args", set()),
        )

    # Matching explicit flag is allowed
    ok_args = train_module.parse_args(
        ["--checkpoint-dir", str(ckpt_legacy_dir), "--no-conditioned-heads", "--stem", "raw"]
    )
    ok_cfg, ok_step = train_module.resolve_training_model_config(
        ok_args.checkpoint_dir,
        stem=ok_args.stem,
        conditioned_heads=bool(ok_args.conditioned_heads),
        explicit_args=getattr(ok_args, "_explicit_args", set()),
    )
    assert ok_step == 7
    assert ok_cfg["conditioned_heads"] is False


def test_p1_2_multi_member_ema_loading_and_index_validation(tmp_path):
    """P1-2: load_newest_checkpoint infers ensemble_size automatically for raw & --use-ema and
    validates 0 <= ensemble_select < ensemble_size instead of clamping out-of-range indices."""
    cfg = _small_config(conditioned_heads=True)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    ens, st = make_ens(jnp.stack([jax.random.PRNGKey(601), jax.random.PRNGKey(602)]))
    raw_params = eqx.filter(ens, eqx.is_inexact_array)
    ema_params = jax.tree_util.tree_map(
        lambda x: (x.astype(jnp.float32) + 0.25) if eqx.is_inexact_array(x) else x,
        raw_params,
    )

    ckpt_dir = tmp_path / "multi_member_ema_ckpt"
    mgr = ocp.CheckpointManager(
        ckpt_dir,
        item_names=("params", "state", "ema_params", "ema_state"),
        metadata=get_model_metadata(cfg),
    )
    mgr.save(
        4,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(raw_params),
            state=ocp.args.StandardSave(st),
            ema_params=ocp.args.StandardSave(ema_params),
            ema_state=ocp.args.JsonSave({"ema_decay": 0.999, "ema_step": [4, 4]}),
        ),
    )
    mgr.wait_until_finished()

    # Default call (no ensemble_size specified!) works for both raw and --use-ema on 2-member checkpoints
    m0_ema, _ = infer_module.load_newest_checkpoint(ckpt_dir, model_replication=False, use_ema=True)
    m1_ema, _ = infer_module.load_newest_checkpoint(
        ckpt_dir, ensemble_select=1, model_replication=False, use_ema=True
    )
    m1_raw, _ = infer_module.load_newest_checkpoint(
        ckpt_dir, ensemble_select=1, model_replication=False, use_ema=False
    )
    ens_ema, _ = infer_module.load_newest_checkpoint(
        ckpt_dir, ensemble_select=None, model_replication=False, use_ema=True
    )

    for ema_orig, loaded0, loaded1, raw_orig, loaded1_raw, loaded_all in zip(
        jax.tree_util.tree_leaves(ema_params),
        jax.tree_util.tree_leaves(eqx.filter(m0_ema, eqx.is_inexact_array)),
        jax.tree_util.tree_leaves(eqx.filter(m1_ema, eqx.is_inexact_array)),
        jax.tree_util.tree_leaves(raw_params),
        jax.tree_util.tree_leaves(eqx.filter(m1_raw, eqx.is_inexact_array)),
        jax.tree_util.tree_leaves(eqx.filter(ens_ema, eqx.is_inexact_array)),
    ):
        np.testing.assert_array_equal(np.asarray(loaded0), np.asarray(ema_orig[0]))
        np.testing.assert_array_equal(np.asarray(loaded1), np.asarray(ema_orig[1]))
        np.testing.assert_array_equal(np.asarray(loaded1_raw), np.asarray(raw_orig[1]))
        np.testing.assert_array_equal(np.asarray(loaded_all), np.asarray(ema_orig))

    # Out-of-range member indices must raise IndexError (never silently clamp like JAX indexing!)
    for bad_idx in (13, 2, -1):
        with pytest.raises(IndexError, match="out of range"):
            infer_module.load_newest_checkpoint(
                ckpt_dir, ensemble_select=bad_idx, model_replication=False, use_ema=True
            )
        with pytest.raises(IndexError, match="out of range"):
            infer_module.load_newest_checkpoint(
                ckpt_dir, ensemble_select=bad_idx, model_replication=False, use_ema=False
            )

    with pytest.raises(ValueError, match="ensemble_select"):
        infer_module.load_newest_checkpoint(
            ckpt_dir, ensemble_select=True, model_replication=False, use_ema=True
        )


def test_p1_3_export_raw_stem_fp16_and_non_default_head_size(tmp_path, monkeypatch):
    """P1-3: export.py casts FP32 loaded weights to match FP16 audio (raw & EMA) and resolves RoPE
    head size from the loaded checkpoint rather than global model_config defaults."""
    # Non-default attention_size=16 (global model_config default is 64) and raw stem
    raw_cfg = _small_config(
        stem="raw",
        conditioned_heads=True,
        dims=[4, 8, 8, 8, 8, 8],  # 6 stages -> stride 5 * 2^5 = 160 -> 500 frames @ 5s 16kHz (<= 512)
        depths=[1, 1, 1, 1, 1, 1],
        num_transformer_layers=1,
        num_transformer_heads=2,
        attention_size=16,
    )
    assert raw_cfg["attention_size"] != model_config["attention_size"]

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(raw_cfg, k)

    ens, st = make_ens(jnp.stack([jax.random.PRNGKey(701)]))
    raw_params = eqx.filter(ens, eqx.is_inexact_array)
    ema_params = train_module.init_ema_params(ens)

    ckpt_dir = tmp_path / "raw_export_ckpt"
    mgr = ocp.CheckpointManager(
        ckpt_dir,
        item_names=("params", "state", "ema_params", "ema_state"),
        metadata=get_model_metadata(raw_cfg),
    )
    mgr.save(
        1,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(raw_params),
            state=ocp.args.StandardSave(st),
            ema_params=ocp.args.StandardSave(ema_params),
            ema_state=ocp.args.JsonSave({"ema_decay": 0.999, "ema_step": [1]}),
        ),
    )
    mgr.wait_until_finished()

    # 1. Direct helper test: FP32 model straight from load_newest_checkpoint (raw AND EMA) exports in FP16
    #    WITHOUT caller casting or manually passing attention_size!
    for use_ema in (False, True):
        loaded_m, loaded_s = infer_module.load_newest_checkpoint(
            ckpt_dir, model_replication=False, use_ema=use_ema
        )
        assert infer_module.get_model_attention_size(loaded_m) == 16
        jax_exported, hlo_module = export_model_to_stablehlo(
            loaded_m,
            loaded_s,
            sample_rate=1600,
            duration=1.0,  # 1600 / 160 = 10 frames
            max_pos=64,
            dtype=jnp.float16,
            unroll_transformer=True,
        )
        assert hlo_module is not None
        x_f16 = jnp.zeros((2, 1600), dtype=jnp.float16)
        out_probs = jax_exported.call(x_f16)
        assert out_probs.frame.shape == (10, NUM_PIANO_KEYS)
        assert jnp.all(jnp.isfinite(out_probs.frame))

    # 2. Full export.py CLI main() path (monkeypatching export_model_to_coreml on Linux to run StableHLO export)
    captured = {}

    class _FakeCoreMLModel:
        input_description = "samples"

        def __init__(self, jax_exported):
            self._jax_exported = jax_exported

        def predict(self, feed):
            probs = self._jax_exported.call(jnp.asarray(feed["samples"], dtype=jnp.float16))
            return {name: np.asarray(getattr(probs, name)) for name in COREML_OUTPUT_NAMES}

    def fake_export_coreml(model, state, **kwargs):
        captured["kwargs"] = kwargs
        # Use a shorter duration to keep CPU StableHLO trace fast while exercising full CLI wiring
        je, _hlo = export_model_to_stablehlo(
            model,
            state,
            sample_rate=kwargs.get("sample_rate", export_module.SAMPLE_RATE),
            duration=0.1,  # 1600 samples -> 10 frames
            attention_size=kwargs.get("attention_size"),
            dtype=kwargs.get("dtype", jnp.float16),
        )
        return _FakeCoreMLModel(je)

    # Temporarily shorten DURATION for fast CPU predict() check in export.main()
    monkeypatch.setattr(export_module, "DURATION", 0.1)
    monkeypatch.setattr(export_module, "export_model_to_coreml", fake_export_coreml)

    out_pkg = tmp_path / "out.mlpackage"
    export_module.main(["--checkpoint", str(ckpt_dir), "--use-ema", "--no-plot", "--output", str(out_pkg)])
    assert captured["kwargs"]["attention_size"] == 16
    assert captured["kwargs"]["dtype"] == jnp.float16
    assert captured["kwargs"]["save_path"] == out_pkg


def test_p1_4_and_p2_5_rust_sustain_boundaries_f64_precision_and_zero_frames(tmp_path):
    """P1-4 & P2-5: Rust matches Python CC64 quantization (0.5 -> 64), f64 timestamps (0.70+0.10 vs 0.80,
    0.01/0.02 -> frame 1), and returns shape (0, 444) when num_frames == 0."""
    modelutil = _require_modelutil()
    from labels import sustain_extend_notes

    # P2-5: Zero-frame target shape must be (0, PACKED_TARGET_DIM) = (0, 444), matching labels.py
    zero_rust = modelutil.build_csv_frame_targets("", 0, 0.0, 0.02)
    zero_py = build_factored_targets([], 0, 0.02)
    assert zero_rust.shape == (0, PACKED_TARGET_DIM) == zero_py.shape
    assert zero_rust.dtype == np.float32

    # P1-4 Case 1: Normalized pedal value 0.5 -> floor(0.5 * 127 + 0.5) = 64 >= 64 -> IS sustained!
    # Also test 0.49999999 -> floor = 63 < 64 -> NOT sustained!
    # P1-4 Case 2: 0.70 + 0.10 in f64 is 0.7999999999999999 < 0.80 -> NOT extended by pedal at 0.80!
    # P1-4 Case 3: Attack at 0.01s with hop 0.02s -> exact 0.5 -> rounds half-up to frame 1 (NOT frame 0)!
    note_csv = (
        "time,duration,key,velocity\n"
        "2.10,0.30,60,0.80\n"  # C4 ends 2.40 inside 0.5 pedal [2.00..3.00] -> extended to 3.00 (frame 150)
        "1.10,0.30,62,0.80\n"  # D4 ends 1.40 inside 0.49999999 pedal [1.00..2.00] -> NOT extended (frame 70)
        "0.70,0.10,64,0.80\n"  # E4 ends 0.70+0.10 < 0.80 -> NOT extended by pedal [0.80..1.00]
        "0.01,0.04,65,0.80\n"  # F4 starts at 0.01s -> 0.01/0.02 = 0.5 -> frame 1!
    )
    pedal_csv = (
        "time,duration,value\n"
        "0.80,0.20,1.0\n"
        "1.00,1.00,0.49999999\n"
        "2.00,1.00,0.5\n"
    )
    csv_path = tmp_path / "edge.csv"
    ped_path = tmp_path / "edge.pedal.csv"
    csv_path.write_text(note_csv, encoding="utf-8")
    ped_path.write_text(pedal_csv, encoding="utf-8")

    notes, pedals, has_pedal = parse_events_csv(csv_path, ped_path)
    py_ext = sustain_extend_notes(notes, pedals)
    dpf = 0.02
    num_frames = 170

    py_targets = build_factored_targets(
        py_ext, num_frames=num_frames, duration_per_frame=dpf, pedals=pedals, has_pedal=has_pedal
    )
    rust_targets = modelutil.build_csv_frame_targets(
        note_csv, num_frames, 0.0, dpf, pedal_csv_contents=pedal_csv, apply_sustain=True
    )

    np.testing.assert_allclose(rust_targets, py_targets, atol=1e-6)
    np.testing.assert_array_equal(rust_targets[:, FRAME_SLICE], py_targets[:, FRAME_SLICE])
    np.testing.assert_array_equal(rust_targets[:, VELOCITY_MASK_SLICE], py_targets[:, VELOCITY_MASK_SLICE])

    # Spot-check each Codex-reproduced boundary directly:
    c4, d4, e4, f4 = 60 - 21, 62 - 21, 64 - 21, 65 - 21
    # C4 extended to frame 150 (3.00s), active at frame 149 (not cut off at raw frame 120)
    assert rust_targets[149, FRAME_OFFSET + c4] == 1.0
    assert rust_targets[150, OFFSET_OFFSET + c4] == pytest.approx(1.0, abs=1e-6)
    # D4 NOT extended past frame 70 (1.40s)
    assert rust_targets[75, FRAME_OFFSET + d4] == 0.0
    # E4 NOT extended past 0.80s (frame 40) by pedal starting at 0.80s
    assert rust_targets[45, FRAME_OFFSET + e4] == 0.0
    # F4 onset at 0.01s lands at frame 1, not frame 0
    assert rust_targets[0, FRAME_OFFSET + f4] == 0.0
    assert rust_targets[1, FRAME_OFFSET + f4] == 1.0
    assert rust_targets[0, 356 + f4] == 0.0
    assert rust_targets[1, 356 + f4] == 1.0


def test_p2_1_ensemble_recombination_resets_ema_for_replaced_members(tmp_path, monkeypatch):
    """P2-1: When ensemble recombination replaces losing members, their EMA weights reset to FP32
    copies of the replacement weights and their ema_step resets to 0, while winners keep EMA history."""
    cfg = _small_config(conditioned_heads=True)
    rope = precompute_frequencies(cfg["attention_size"], 64)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    keys = jnp.stack([jax.random.PRNGKey(800 + i) for i in range(4)])
    model_ens, state_ens = make_ens(keys)
    model_ens = infer_module.change_fp_precision(model_ens, jnp.float32)

    tx = optax.sgd(0.05)
    opt_state_ens = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(model_ens)

    audio = jax.random.normal(jax.random.PRNGKey(810), (2, 2, 100), dtype=jnp.float32)
    events = jnp.zeros((2, 10, PACKED_TARGET_DIM), dtype=jnp.float32)
    events = events.at[:, 2, 10].set(1.0)
    events = events.at[:, 2:5, FRAME_OFFSET + 10].set(1.0)
    events = events.at[:, :, PEDAL_MASK_INDEX].set(1.0)

    # Winners = [0, 1], replaced losers = [2, 3]
    def fake_testset_loss(*args, **kwargs):
        return {
            "loss": np.array([0.1, 0.2, 5.0, 6.0], dtype=np.float32),
            "hit_rate": np.array([0.9, 0.8, 0.1, 0.1], dtype=np.float32),
            "eventized_diff": np.zeros(4, dtype=np.float32),
            "phantom_note_diff": np.zeros(4, dtype=np.float32),
            "missed_note_diff": np.zeros(4, dtype=np.float32),
            "visualizations": [],
            "mir_eval": [],
        }

    sentinel = 3.25

    def fake_evolve(m, scores, k):
        replaced = train_module.get_recombination_replaced_indices(scores)
        assert replaced == [2, 3]

        def _replace_losers(leaf):
            if not eqx.is_inexact_array(leaf):
                return leaf
            return leaf.at[jnp.array(replaced)].set(jnp.asarray(sentinel, dtype=leaf.dtype))

        return jax.tree_util.tree_map(_replace_losers, m)

    monkeypatch.setattr(train_module, "compute_testset_loss", fake_testset_loss)
    monkeypatch.setattr(train_module, "evolve_model_ensemble", fake_evolve)

    ckpt_dir = tmp_path / "recombine_ema_ckpt"
    ckpt_mgr = ocp.CheckpointManager(
        ckpt_dir,
        options=ocp.CheckpointManagerOptions(max_to_keep=5, save_interval_steps=1),
        item_names=("params", "state", "ema_params", "ema_state"),
        metadata=get_model_metadata(cfg),
    )
    device_mesh = mesh_utils.create_device_mesh((len(jax.devices()),))
    mesh = Mesh(device_mesh, axis_names=("_",))
    sharding = NamedSharding(mesh, PartitionSpec())

    # Step 1: all 4 advance -> ema_step=[1,1,1,1]; then recombination replaces [2,3] -> ema reset to sentinel & ema_step=[1,1,0,0]
    # Step 2: all 4 advance -> saved at step 2 with ema_step=[2,2,1,1] and losers' EMA near sentinel (not old random init!)
    train_module.train(
        summary_writer=_NoopWriter(),
        model_ensemble=model_ens,
        state_ensemble=state_ens,
        tx=tx,
        data_loader=[(events, audio), (events, audio)],
        opt_state_ensemble=opt_state_ens,
        checkpoint_manager=ckpt_mgr,
        learning_rate_schedule=lambda s: 0.05,
        device_mesh=device_mesh,
        num_model_output_frames=10,
        rope_freqs=rope,
        testset_dirs={"val": tmp_path},
        minibatch_size=1,
        num_steps=2,
        print_every=100,
        testset_loss_every=1,
        key=jax.random.PRNGKey(811),
        ema_decay=0.999,
    )
    ckpt_mgr.wait_until_finished()

    fresh_m, fresh_s = make_ens(jnp.stack([jax.random.PRNGKey(900 + i) for i in range(4)]))
    rest_m, _, rest_ema, rest_ema_step = train_module.restore_training_checkpoint(
        ckpt_mgr, ckpt_dir, 2, fresh_m, fresh_s, sharding, ema_decay=0.999
    )
    # Winners had 2 EMA updates (steps 1 and 2); replaced losers reset to 0 after step 1, then 1 update on step 2!
    assert list(np.asarray(rest_ema_step)) == [2, 2, 1, 1]
    # Losers' EMA weights should track the replacement sentinel (~3.25), far from winners' small init weights
    ema_bias = np.asarray(rest_ema.decoder.onset_head.bias)
    assert np.all(np.abs(ema_bias[2] - sentinel) < 0.25)
    assert np.all(np.abs(ema_bias[3] - sentinel) < 0.25)
    assert np.all(np.abs(ema_bias[0] - sentinel) > 1.0)


def test_p2_2_partial_invalid_ensemble_step_policy(tmp_path):
    """P2-2: When only a subset of ensemble members have non-finite grads, valid members update,
    invalid members stay untouched, scheduled checkpointing still saves, and NaN never poisons host stats."""
    cfg = _small_config(conditioned_heads=True)
    rope = precompute_frequencies(cfg["attention_size"], 64)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    model_ens, state_ens = make_ens(jnp.stack([jax.random.PRNGKey(821), jax.random.PRNGKey(822)]))
    model_ens = infer_module.change_fp_precision(model_ens, jnp.float32)

    # Corrupt ONLY member 1's decoder onset bias with NaN so member 0 is valid and member 1 is invalid
    model_ens = eqx.tree_at(
        lambda m: m.decoder.onset_head.bias,
        model_ens,
        model_ens.decoder.onset_head.bias.at[1, 0].set(jnp.nan),
    )

    tx = optax.sgd(0.05)
    opt_state_ens = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(model_ens)

    audio = jax.random.normal(jax.random.PRNGKey(823), (2, 2, 100), dtype=jnp.float32)
    events = jnp.zeros((2, 10, PACKED_TARGET_DIM), dtype=jnp.float32)
    events = events.at[:, 2, 10].set(1.0)
    events = events.at[:, 2:5, FRAME_OFFSET + 10].set(1.0)
    events = events.at[:, :, PEDAL_MASK_INDEX].set(1.0)

    init_frame_bias = np.array(model_ens.decoder.frame_head.bias, copy=True)

    ckpt_dir = tmp_path / "partial_valid_ckpt"
    ckpt_mgr = ocp.CheckpointManager(
        ckpt_dir,
        options=ocp.CheckpointManagerOptions(max_to_keep=5, save_interval_steps=1),
        item_names=("params", "state", "ema_params", "ema_state"),
        metadata=get_model_metadata(cfg),
    )
    device_mesh = mesh_utils.create_device_mesh((len(jax.devices()),))
    mesh = Mesh(device_mesh, axis_names=("_",))
    sharding = NamedSharding(mesh, PartitionSpec())

    logged_scalars = []

    class _RecordingWriter(_NoopWriter):
        def add_scalar(self, tag, val, step):
            logged_scalars.append((tag, float(val), step))

    trained_m, _, _ = train_module.train(
        summary_writer=_RecordingWriter(),
        model_ensemble=model_ens,
        state_ensemble=state_ens,
        tx=tx,
        data_loader=[(events, audio)],
        opt_state_ensemble=opt_state_ens,
        checkpoint_manager=ckpt_mgr,
        learning_rate_schedule=lambda s: 0.05,
        device_mesh=device_mesh,
        num_model_output_frames=10,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=1,
        num_steps=1,
        print_every=1,
        testset_loss_every=100,
        key=jax.random.PRNGKey(824),
        ema_decay=0.999,
    )
    ckpt_mgr.wait_until_finished()

    # Scheduled save MUST happen because member 0 progressed!
    assert ckpt_mgr.all_steps() == [1]

    # Member 0 updated; member 1 stayed completely untouched on its untouched leaves
    final_frame_bias = np.asarray(trained_m.decoder.frame_head.bias)
    assert np.max(np.abs(final_frame_bias[0] - init_frame_bias[0])) > 1e-6
    np.testing.assert_array_equal(final_frame_bias[1], init_frame_bias[1])

    # Saved EMA step must be [1, 0]
    fresh_m, fresh_s = make_ens(jnp.stack([jax.random.PRNGKey(901), jax.random.PRNGKey(902)]))
    _, _, _, rest_ema_step = train_module.restore_training_checkpoint(
        ckpt_mgr, ckpt_dir, 1, fresh_m, fresh_s, sharding, ema_decay=0.999
    )
    assert list(np.asarray(rest_ema_step)) == [1, 0]

    # Host logged train loss must be finite (member 1's NaN must not poison loss_sum / best_member_idx)
    train_loss_logs = [v for tag, v, _ in logged_scalars if "loss" in tag.lower()]
    assert train_loss_logs and all(np.isfinite(v) for v in train_loss_logs)


def test_p2_3_csv_validation_and_eval_sustain_consistency(tmp_path):
    """P2-3: train.py validation and evaluate.py apply sustain consistently to both CSV frame
    targets and CSV note-metric reference notes."""
    _require_modelutil()
    from eval_metrics import load_notes_from_csv
    from labels import NoteEvent

    sr = 16000
    dur = 5.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
    wave = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    sf.write(str(tmp_path / "val_clip.wav"), np.stack([wave, wave], axis=1), sr)
    (tmp_path / "val_clip.csv").write_text(
        "time,duration,key,velocity,event_type\n"
        "0.40,0.40,60,0.80,note\n",  # raw: 0.40..0.80
        encoding="utf-8",
    )
    (tmp_path / "val_clip.pedal.csv").write_text(
        "time,duration,value\n"
        "0.30,1.70,1.0\n",  # sustain extends 0.80 -> 2.00!
        encoding="utf-8",
    )

    # 1. load_notes_from_csv honors apply_sustain=True vs False
    notes_raw = load_notes_from_csv(tmp_path / "val_clip.csv", apply_sustain=False)
    notes_sus = load_notes_from_csv(tmp_path / "val_clip.csv", apply_sustain=True)
    np.testing.assert_allclose(notes_raw.intervals[0], [0.40, 0.80], atol=1e-6)
    np.testing.assert_allclose(notes_sus.intervals[0], [0.40, 2.00], atol=1e-6)

    # 2. train.load_test_set honors apply_sustain=True vs False
    c4 = 60 - 21
    train_module.load_test_set.cache_clear()
    b_sus = train_module.load_test_set(tmp_path, 250, None, 1, apply_sustain=True)
    b_raw = train_module.load_test_set(tmp_path, 250, None, 1, apply_sustain=False)
    assert float(b_sus[0][2][0, 80, FRAME_OFFSET + c4]) == 1.0
    assert float(b_raw[0][2][0, 80, FRAME_OFFSET + c4]) == 0.0

    # 3. evaluate.evaluate_dataset honors apply_sustain=True vs False on CSV + .pedal.csv
    dpf = 0.02
    sustain_probs = build_factored_targets(
        [NoteEvent(onset_sec=0.40, offset_sec=2.00, key=c4, velocity=0.80)],
        num_frames=250,
        duration_per_frame=dpf,
    )
    raw_probs = build_factored_targets(
        [NoteEvent(onset_sec=0.40, offset_sec=0.80, key=c4, velocity=0.80)],
        num_frames=250,
        duration_per_frame=dpf,
    )

    def _pred_sustain(model, state, windows, window_duration, overlap=0.5, **kw):
        return sustain_probs[None, ...], sustain_probs, dpf

    def _pred_raw(model, state, windows, window_duration, overlap=0.5, **kw):
        return raw_probs[None, ...], raw_probs, dpf

    sum_sus_match, _ = evaluate_module.evaluate_dataset(
        None, None, tmp_path, apply_sustain=True, predict_fn=_pred_sustain
    )
    sum_sus_mismatch, _ = evaluate_module.evaluate_dataset(
        None, None, tmp_path, apply_sustain=False, predict_fn=_pred_sustain
    )
    sum_raw_match, _ = evaluate_module.evaluate_dataset(
        None, None, tmp_path, apply_sustain=False, predict_fn=_pred_raw
    )
    assert sum_sus_match.note_onset_offset_f1 == pytest.approx(1.0)
    assert sum_sus_mismatch.note_onset_offset_f1 == pytest.approx(0.0)
    assert sum_raw_match.note_onset_offset_f1 == pytest.approx(1.0)

    # 4. train.compute_testset_loss threads apply_sustain consistently to BOTH frame targets and CSV ref_notes
    class _StubModel(eqx.Module):
        probs: jax.Array

        def __call__(self, audio, state, rope_freqs):
            p_f32 = self.probs.astype(jnp.float32)
            p_clip = jnp.clip(p_f32, 1e-3, 1.0 - 1e-3)
            logits = jnp.log(p_clip / (1.0 - p_clip)).astype(audio.dtype)
            return (logits, p_f32.astype(audio.dtype)), state

    stub_sus = eqx.filter_vmap(lambda x: _StubModel(x))(jnp.asarray(sustain_probs[:, :PACKED_HEAD_DIM])[None, ...])
    stub_raw = eqx.filter_vmap(lambda x: _StubModel(x))(jnp.asarray(raw_probs[:, :PACKED_HEAD_DIM])[None, ...])
    rope = precompute_frequencies(8, 32)
    key = jax.random.PRNGKey(830)

    res_sus_on = train_module.compute_testset_loss(
        stub_sus, None, rope, tmp_path, 250, key, sharding=None, apply_sustain=True
    )
    res_sus_off = train_module.compute_testset_loss(
        stub_sus, None, rope, tmp_path, 250, key, sharding=None, apply_sustain=False
    )
    res_raw_off = train_module.compute_testset_loss(
        stub_raw, None, rope, tmp_path, 250, key, sharding=None, apply_sustain=False
    )
    # Matching conventions achieve lower loss AND 1.0 onset+offset F1; mismatched gets 0.0 onset+offset F1!
    assert res_sus_on["mir_eval"][0].note_onset_offset_f1 == pytest.approx(1.0)
    assert res_sus_off["mir_eval"][0].note_onset_offset_f1 == pytest.approx(0.0)
    assert res_raw_off["mir_eval"][0].note_onset_offset_f1 == pytest.approx(1.0)
    assert float(res_sus_on["loss"][0]) < float(res_sus_off["loss"][0])


def test_p2_4_stale_modelutil_fallback_direction(monkeypatch, tmp_path):
    """P2-4: Against a stale modelutil lacking apply_sustain, apply_sustain=True raises RuntimeError
    (never silently returns raw labels), while apply_sustain=False falls back cleanly."""
    import audio_to_midi_dataset as dataset_module

    calls = []

    def legacy_load(dataset_dir, samples, sample_rate, audio_duration, num_frames, skip_cache):
        calls.append(("load", samples))
        return (
            [np.zeros((2, int(sample_rate * audio_duration)), dtype=np.float32)],
            [np.zeros((num_frames, PACKED_TARGET_DIM), dtype=np.float32)],
            list(samples),
        )

    def legacy_load_tx(
        dataset_dir, samples, sample_rate, audio_duration, num_frames, transform_settings, skip_cache
    ):
        calls.append(("load_tx", samples))
        return (
            [np.zeros((2, int(sample_rate * audio_duration)), dtype=np.float32)],
            [np.zeros((num_frames, PACKED_TARGET_DIM), dtype=np.float32)],
            list(samples),
        )

    fake_mod = types.SimpleNamespace(
        load_events_and_audio=legacy_load,
        load_events_and_audio_with_transformations=legacy_load_tx,
    )
    monkeypatch.setattr(dataset_module, "modelutil", fake_mod)

    # apply_sustain=True must fail loudly with RuntimeError (never silently return non-sustained labels)
    with pytest.raises(RuntimeError, match="apply_sustain"):
        dataset_module.AudioToMidiDatasetLoader.load_samples(
            tmp_path, 10, ["s1"], 16000, 1.0, apply_sustain=True
        )
    with pytest.raises(RuntimeError, match="apply_sustain"):
        dataset_module.AudioToMidiDatasetLoader.load_samples_with_transformations(
            tmp_path, 10, ["s1"], 16000, 1.0, object(), apply_sustain=True
        )
    assert calls == []

    # apply_sustain=False falls back cleanly to legacy positional signature
    ev1, au1, names1 = dataset_module.AudioToMidiDatasetLoader.load_samples(
        tmp_path, 10, ["s1"], 16000, 1.0, apply_sustain=False
    )
    ev2, au2, names2 = dataset_module.AudioToMidiDatasetLoader.load_samples_with_transformations(
        tmp_path, 10, ["s1"], 16000, 1.0, object(), apply_sustain=False
    )
    assert ev1.shape == (1, 10, PACKED_TARGET_DIM)
    assert ev2.shape == (1, 10, PACKED_TARGET_DIM)
    assert names1 == ["s1"] and names2 == ["s1"]
    assert calls == [("load", ["s1"]), ("load_tx", ["s1"])]

    # Unrelated TypeError must propagate unchanged
    def broken_load(*args, **kwargs):
        raise TypeError("unrelated internal type bug")

    monkeypatch.setattr(fake_mod, "load_events_and_audio", broken_load)
    with pytest.raises(TypeError, match="unrelated internal type bug"):
        dataset_module.AudioToMidiDatasetLoader.load_samples(
            tmp_path, 10, ["s1"], 16000, 1.0, apply_sustain=False
        )


def test_codex_v2_p2_headerless_csv_and_zero_duration_reattack_sustain_parity(tmp_path):
    """Codex v2 P2: load_notes_from_csv auto-detects headerless CSVs (never drops numeric row 0)
    and preserves zero-duration reattack notes before sustain_extend_notes(), matching Rust frame targets."""
    modelutil = _require_modelutil()
    from eval_metrics import load_notes_from_csv

    # Headerless CSV (no header line!) with:
    # - Row 0 (numeric!): C4 (60) 0.10..0.40 inside pedal [0.00..2.00]
    # - Row 1: zero-duration C4 reattack at 1.00 (dur=0.0) -> must cap row 0 at 1.00 AND extend itself to 2.00!
    # - Row 2: E4 (64) 0.20..0.50 outside pedal? No, also inside pedal -> extends to 2.00
    headerless_csv = (
        "0.10,0.30,60,0.75\n"
        "1.00,0.00,60,0.85\n"
        "0.20,0.30,64,0.60\n"
    )
    pedal_csv = (
        "0.00,2.00,1.0\n"
    )
    csv_path = tmp_path / "headerless.csv"
    ped_path = tmp_path / "headerless.pedal.csv"
    csv_path.write_text(headerless_csv, encoding="utf-8")
    ped_path.write_text(pedal_csv, encoding="utf-8")

    # apply_sustain=False: row 0 MUST be kept (not skipped as a header!); zero-dur row 1 filtered out
    raw_notes = load_notes_from_csv(csv_path, apply_sustain=False)
    assert len(raw_notes) == 2
    np.testing.assert_allclose(raw_notes.intervals[0], [0.10, 0.40], atol=1e-6)
    np.testing.assert_allclose(raw_notes.intervals[1], [0.20, 0.50], atol=1e-6)

    # apply_sustain=True: zero-duration reattack at 1.00 caps row 0 at 1.00 AND extends itself to 2.00!
    sus_notes = load_notes_from_csv(csv_path, apply_sustain=True)
    assert len(sus_notes) == 3
    np.testing.assert_allclose(sus_notes.intervals[0], [0.10, 1.00], atol=1e-6)  # C4 #1 capped at reattack!
    np.testing.assert_allclose(sus_notes.intervals[1], [0.20, 2.00], atol=1e-6)  # E4 extended to pedal end
    np.testing.assert_allclose(sus_notes.intervals[2], [1.00, 2.00], atol=1e-6)  # C4 #2 extended from 0-dur to 2.00!

    # Verify exact agreement with Rust build_csv_frame_targets on the same headerless CSV + pedal
    dpf = 0.02
    rust_targets = modelutil.build_csv_frame_targets(
        headerless_csv, 120, 0.0, dpf, pedal_csv_contents=pedal_csv, apply_sustain=True
    )
    c4 = 60 - 21
    # Row 0 onset at frame 5 (0.10s), offset peak at frame 50 (1.00s), reattack onset at frame 50 (1.00s),
    # extended offset peak at frame 100 (2.00s)
    assert rust_targets[5, ONSET_OFFSET + c4] == pytest.approx(1.0, abs=1e-6)
    assert rust_targets[50, OFFSET_OFFSET + c4] == pytest.approx(1.0, abs=1e-6)
    assert rust_targets[50, ONSET_OFFSET + c4] == pytest.approx(1.0, abs=1e-6)
    assert rust_targets[100, OFFSET_OFFSET + c4] == pytest.approx(1.0, abs=1e-6)
    assert np.all(rust_targets[5:100, FRAME_OFFSET + c4] == 1.0)


def test_codex_v2_p2_dataset_loader_surfaces_worker_exception_without_hanging(monkeypatch, tmp_path):
    """Codex v2 P2: Background worker exceptions in AudioToMidiDatasetLoader propagate immediately
    to the consumer iterator instead of hanging on an empty queue."""
    import audio_to_midi_dataset as dataset_module

    monkeypatch.setattr(
        dataset_module.AudioToMidiDatasetLoader,
        "load_sample_names",
        classmethod(lambda cls, d: ["sample_0", "sample_1"]),
    )

    def legacy_load_without_sustain(dataset_dir, samples, sr, dur, num_frames, skip_cache):
        return [], [], []

    fake_mod = types.SimpleNamespace(
        load_events_and_audio=legacy_load_without_sustain,
        load_events_and_audio_with_transformations=legacy_load_without_sustain,
    )
    monkeypatch.setattr(dataset_module, "modelutil", fake_mod)

    # Worker fails immediately on stale modelutil with apply_sustain=True -> consumer gets RuntimeError promptly
    with dataset_module.AudioToMidiDatasetLoader(
        dataset_dir=tmp_path,
        num_model_output_frames=10,
        batch_size=1,
        prefetch_count=2,
        key=jax.random.PRNGKey(0),
        num_workers=1,
        epochs=2,
        apply_sustain=True,
    ) as loader:
        with pytest.raises(RuntimeError, match="apply_sustain"):
            next(iter(loader))
