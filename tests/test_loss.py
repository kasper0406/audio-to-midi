import math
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
import train as train_module
from labels import (
    FRAME_OFFSET,
    FRAME_SLICE,
    NUM_PEDAL_CHANNELS,
    NUM_PIANO_KEYS,
    NoteEvent,
    OFFSET_SLICE,
    ONSET_OFFSET,
    ONSET_SLICE,
    PACKED_HEAD_DIM,
    PACKED_TARGET_DIM,
    PACKED_TARGET_WITH_KEY_RELEASE_DIM,
    PEDAL_MASK_INDEX,
    PEDAL_OFFSET,
    PEDAL_SLICE,
    PedalEvent,
    VELOCITY_MASK_OFFSET,
    VELOCITY_MASK_SLICE,
    VELOCITY_OFFSET,
    VELOCITY_SLICE,
    build_factored_targets,
)
from losses import (
    DEFAULT_FRAME_PRIOR,
    DEFAULT_LOSS_OPTIONS,
    DEFAULT_LOSS_WEIGHTS,
    DEFAULT_OFFSET_PRIOR,
    DEFAULT_ONSET_PRIOR,
    DEFAULT_PEDAL_FRAME_PRIOR,
    DEFAULT_PEDAL_OFFSET_PRIOR,
    DEFAULT_PEDAL_ONSET_PRIOR,
    DEFAULT_TRAIN_LOSS_OPTIONS,
    DEFAULT_TRAIN_LOSS_WEIGHTS,
    LOSS_HEAD_NAMES,
    MAX_LOSS_OPTION_WEIGHT,
    LossOptions,
    compute_factored_loss_breakdown,
    compute_transcription_loss,
    estimate_class_prior,
    prior_to_bias,
    unpack_packed_targets,
    validate_loss_options,
    validate_loss_weights,
)
from model import (
    DualAxisConditionedDecoder,
    OutputSequenceGenerator,
    TranscriptionHeads,
    model_config,
    resolve_config_attention_size,
)
from rope import precompute_frequencies


def _small_model_config(**overrides):
    cfg = dict(model_config)
    cfg.update(
        stem="dft-harmonic",
        backbone="dual-axis",
        sample_rate=1600,
        dft_hop_length=10,
        dft_n_fft=64,
        dft_short_n_fft=32,
        dft_fmin=27.5,
        dft_fmax=800.0,
        dft_backbone_channels=[4, 8],
        harmonic_bins_per_octave=12,
        harmonic_base_bins=24,
        dual_axis_dim=8,
        dual_axis_heads=2,
        num_dual_axis_layers=2,
        dual_axis_ffn_expansion=2.0,
        dual_axis_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    cfg.update(overrides)
    return cfg


def test_prior_to_bias_values_and_validation():
    b0_default = prior_to_bias(DEFAULT_FRAME_PRIOR)
    assert b0_default == pytest.approx(-math.log(0.96 / 0.04), abs=1e-6)
    assert -3.25 < b0_default < -3.10

    for pi in (0.004, 0.04, 0.25, 0.5, 0.85):
        b = prior_to_bias(pi)
        assert float(jax.nn.sigmoid(b)) == pytest.approx(pi, abs=1e-6)

    for invalid in (-0.1, 0.0, 1.0, 1.5):
        with pytest.raises(ValueError):
            prior_to_bias(invalid)


def test_estimate_class_prior_from_data():
    targets = np.zeros((10, 50, 88), dtype=np.float32)
    targets[:, :, :4] = 1.0  # 4/88 ≈ 0.04545
    assert estimate_class_prior(targets) == pytest.approx(4.0 / 88.0, abs=1e-6)

    # All-zero / all-one clamp away from 0 and 1 so prior_to_bias stays finite
    assert estimate_class_prior(np.zeros((4, 4)), eps=1e-3) == pytest.approx(1e-3)
    assert estimate_class_prior(np.ones((4, 4)), eps=1e-3) == pytest.approx(1.0 - 1e-3)

    with pytest.raises(ValueError):
        estimate_class_prior(np.zeros((0,)))


def test_decoder_initializes_bias_from_class_prior():
    dec_default = DualAxisConditionedDecoder(dim=16, key=jax.random.PRNGKey(0))
    assert jnp.allclose(dec_default.onset_head.bias, prior_to_bias(DEFAULT_ONSET_PRIOR), atol=1e-5)
    assert jnp.allclose(dec_default.offset_head.bias, prior_to_bias(DEFAULT_OFFSET_PRIOR), atol=1e-5)
    assert jnp.allclose(dec_default.frame_head.bias, prior_to_bias(DEFAULT_FRAME_PRIOR), atol=1e-5)
    assert jnp.allclose(dec_default.velocity_head.bias, 0.0, atol=1e-6)
    expected_pedal_b0 = jnp.array(
        [
            prior_to_bias(DEFAULT_PEDAL_ONSET_PRIOR),
            prior_to_bias(DEFAULT_PEDAL_OFFSET_PRIOR),
            prior_to_bias(DEFAULT_PEDAL_FRAME_PRIOR),
        ]
    )
    assert jnp.allclose(dec_default.pedal_head.bias, expected_pedal_b0, atol=1e-5)

    # Onset and pedal priors are applied before the conditioning block.
    # Zero pedal_conv.bias so zero input produces zero pre-head features for pedal_head too.
    dec_zero_pconv = eqx.tree_at(
        lambda d: d.pedal_conv.bias, dec_default, jnp.zeros_like(dec_default.pedal_conv.bias)
    )
    logits, probs = dec_zero_pconv(jnp.zeros((5, NUM_PIANO_KEYS, 16), dtype=jnp.float32))
    assert logits.onset.shape == (5, NUM_PIANO_KEYS)
    assert logits.offset.shape == (5, NUM_PIANO_KEYS)
    assert logits.frame.shape == (5, NUM_PIANO_KEYS)
    assert logits.velocity.shape == (5, NUM_PIANO_KEYS)
    assert logits.pedal.shape == (5, NUM_PEDAL_CHANNELS)
    assert jnp.allclose(probs.onset, DEFAULT_ONSET_PRIOR, atol=1e-5)
    assert jnp.allclose(probs.pedal, jax.nn.sigmoid(expected_pedal_b0), atol=1e-5)

    # Custom data-measured prior flows through model_config
    custom_prior = 0.08
    cfg = _small_model_config(output_frame_prior=custom_prior)
    model, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(1))
    assert jnp.allclose(model.decoder.frame_head.bias, prior_to_bias(custom_prior), atol=1e-5)


def test_loss_values_on_toy_inputs_and_no_pos_weight():
    # Zero logits -> exact log(2) on onset/offset/frame/pedal regardless of target 0 or 1 (unweighted)
    zero_logits = TranscriptionHeads(
        onset=jnp.zeros((4, NUM_PIANO_KEYS)),
        offset=jnp.zeros((4, NUM_PIANO_KEYS)),
        frame=jnp.zeros((4, NUM_PIANO_KEYS)),
        velocity=jnp.zeros((4, NUM_PIANO_KEYS)),  # sigmoid(0) = 0.5
        pedal=jnp.zeros((4, NUM_PEDAL_CHANNELS)),
    )
    tgt_neg = jnp.zeros((4, PACKED_TARGET_DIM), dtype=jnp.float32).at[:, PEDAL_MASK_INDEX].set(1.0)
    b_neg = compute_factored_loss_breakdown(zero_logits, tgt_neg)
    assert float(b_neg.onset) == pytest.approx(math.log(2.0), abs=1e-6)
    assert float(b_neg.offset) == pytest.approx(math.log(2.0), abs=1e-6)
    assert float(b_neg.frame) == pytest.approx(math.log(2.0), abs=1e-6)
    # Pedal BCE is normalized by (T * NUM_PIANO_KEYS) so its 3 channels are not over-weighted 88/3x
    assert float(b_neg.pedal) == pytest.approx(
        (NUM_PEDAL_CHANNELS / NUM_PIANO_KEYS) * math.log(2.0), abs=1e-6
    )
    assert float(b_neg.velocity) == pytest.approx(0.0, abs=1e-6)  # no active notes -> 0

    # Per-element gradient wrt a single pedal logit must equal that of a single frame/onset logit
    grads = jax.grad(lambda l: compute_transcription_loss(l, tgt_neg))(zero_logits)
    assert float(grads.pedal[0, 0]) == pytest.approx(float(grads.frame[0, 0]), rel=1e-6)
    assert float(grads.pedal[0, 0]) == pytest.approx(float(grads.onset[0, 0]), rel=1e-6)

    tgt_pos = jnp.ones((4, PACKED_TARGET_DIM), dtype=jnp.float32)
    tgt_pos = tgt_pos.at[:, VELOCITY_SLICE].set(0.8)  # (0.5 - 0.8)^2 = 0.09
    b_pos = compute_factored_loss_breakdown(zero_logits, tgt_pos)
    assert float(b_pos.onset) == pytest.approx(math.log(2.0), abs=1e-6)
    assert float(b_pos.frame) == pytest.approx(math.log(2.0), abs=1e-6)
    assert float(b_pos.velocity) == pytest.approx(0.09, abs=1e-6)

    # At prior logit b0 = -log((1-pi)/pi), frame loss equals binary entropy H(pi) << log(2)
    pi = 0.04
    b0 = prior_to_bias(pi)
    frame_targets = jnp.zeros((25, NUM_PIANO_KEYS), dtype=jnp.float32).at[0, :].set(1.0)  # exactly 4%
    tgt_prior = jnp.zeros((25, PACKED_TARGET_DIM), dtype=jnp.float32).at[:, FRAME_SLICE].set(frame_targets)
    prior_logits = TranscriptionHeads(
        onset=jnp.full((25, NUM_PIANO_KEYS), prior_to_bias(DEFAULT_ONSET_PRIOR)),
        offset=jnp.full((25, NUM_PIANO_KEYS), prior_to_bias(DEFAULT_OFFSET_PRIOR)),
        frame=jnp.full((25, NUM_PIANO_KEYS), b0),
        velocity=jnp.zeros((25, NUM_PIANO_KEYS)),
        pedal=jnp.zeros((25, NUM_PEDAL_CHANNELS)),
    )
    expected_entropy = -(pi * math.log(pi) + (1.0 - pi) * math.log(1.0 - pi))
    b_prior = compute_factored_loss_breakdown(prior_logits, tgt_prior)
    assert float(b_prior.frame) == pytest.approx(expected_entropy, abs=1e-5)
    assert float(b_prior.frame) < 0.20


def test_loss_is_mean_normalized_and_window_length_invariant():
    key = jax.random.PRNGKey(2)
    logits_packed = jax.random.normal(key, (16, PACKED_HEAD_DIM), dtype=jnp.float32)
    targets = jnp.zeros((16, PACKED_TARGET_DIM), dtype=jnp.float32)
    targets = targets.at[2:6, FRAME_SLICE].set(
        (jax.random.uniform(jax.random.PRNGKey(3), (4, NUM_PIANO_KEYS)) < 0.1).astype(jnp.float32)
    )
    targets = targets.at[:, VELOCITY_SLICE].set(0.7)
    targets = targets.at[:, PEDAL_MASK_INDEX].set(1.0)

    logits_1x = TranscriptionHeads.from_packed(logits_packed)
    logits_2x = TranscriptionHeads.from_packed(jnp.tile(logits_packed, (2, 1)))
    logits_4x = TranscriptionHeads.from_packed(jnp.tile(logits_packed, (4, 1)))

    loss_1x = float(compute_transcription_loss(logits_1x, targets))
    loss_2x = float(compute_transcription_loss(logits_2x, jnp.tile(targets, (2, 1))))
    loss_4x = float(compute_transcription_loss(logits_4x, jnp.tile(targets, (4, 1))))

    assert loss_2x == pytest.approx(loss_1x, abs=1e-6)
    assert loss_4x == pytest.approx(loss_1x, abs=1e-6)


def test_train_validation_and_infer_losses_use_identical_definition(monkeypatch):
    cfg = _small_model_config()
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 64)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    model_ens, state_ens = make_ens(jnp.stack([jax.random.PRNGKey(10)]))
    single_model = jax.tree_util.tree_map(lambda x: x[0] if eqx.is_array(x) else x, model_ens)
    single_state = jax.tree_util.tree_map(lambda x: x[0] if eqx.is_array(x) else x, state_ens)
    inf_single = eqx.nn.inference_mode(single_model)

    audio = jax.random.normal(jax.random.PRNGKey(11), (1, 2, 100), dtype=jnp.float32)
    targets = jnp.zeros((1, 10, PACKED_TARGET_DIM), dtype=jnp.float32)
    targets = targets.at[:, 2, 12].set(1.0)             # onset
    targets = targets.at[:, 5, 88 + 12].set(1.0)        # offset
    targets = targets.at[:, 2:5, 176 + 12].set(1.0)     # frame
    targets = targets.at[:, 2:5, 264 + 12].set(0.75)    # velocity
    targets = targets.at[:, :, PEDAL_MASK_INDEX].set(1.0)

    # 1. Training loss helper (fp32 matching infer.py, and actual train.compute_loss bf16 path)
    (logits_fp32, _), _ = inf_single(audio[0], single_state, rope)
    train_loss_fp32 = float(train_module.compute_loss_from_output(logits_fp32, targets[0]))

    inf_bf16 = infer.change_fp_precision(inf_single, dtype=train_module.FORWARD_DTYPE)
    (train_loss_bf16_arr, _), _ = train_module.compute_loss(
        inf_bf16,
        jax.tree_util.tree_map(jnp.array, single_state),
        jnp.array(audio),
        jax.tree_util.tree_map(jnp.array, rope),
        jnp.array(targets),
        jax.random.PRNGKey(0),
    )
    train_loss_bf16 = float(train_loss_bf16_arr)

    # Stub detailed_event_loss and test set loaders so both val & infer run on the same data
    dummy_detail = infer.DetailedEventLoss(0, 0.0, 0.0, 0, 1.0, None)
    monkeypatch.setattr(train_module, "detailed_event_loss", lambda *a, **kw: dummy_detail)
    monkeypatch.setattr(infer, "detailed_event_loss", lambda *a, **kw: dummy_detail)
    monkeypatch.setattr(train_module, "load_test_set", lambda *a, **kw: [("s1", np.array(audio), np.array(targets))])
    monkeypatch.setattr(infer, "load_test_set", lambda *a, **kw: [("s1", np.array(audio), np.array(targets))])

    # 2. In-training validation loss (train.py, runs forward in FORWARD_DTYPE=bf16)
    val_map = train_module.compute_testset_loss_individual(
        model_ens, state_ens, rope, Path("/fake"), 10, jax.random.PRNGKey(0), sharding=None
    )
    val_loss = float(val_map["s1"]["loss"][0])

    # 3. CLI testset loss (infer.py, runs forward in fp32)
    infer_map = infer.compute_testset_loss(single_model, single_state, rope, Path("/fake"), 10)
    infer_loss = float(infer_map["s1"]["loss"])

    assert val_loss == pytest.approx(train_loss_bf16, abs=1e-4)
    assert infer_loss == pytest.approx(train_loss_fp32, abs=1e-5)
    assert val_loss == pytest.approx(infer_loss, rel=2e-2)


def test_pr2_cpu_smoke_train_loss_decreases():
    """With prior-initialized factored biases and mean loss, initial loss is low and decreases."""
    cfg = _small_model_config()
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(60))
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 64)

    x = jax.random.normal(jax.random.PRNGKey(61), (2, 2, 100), dtype=jnp.float32)
    y = jnp.zeros((2, 10, PACKED_TARGET_DIM), dtype=jnp.float32)
    y = y.at[:, 2, 30:34].set(1.0)           # onset
    y = y.at[:, 6, 88 + 30 : 88 + 34].set(1.0)   # offset
    y = y.at[:, 2:6, 176 + 30 : 176 + 34].set(1.0)  # frame
    y = y.at[:, 2:6, 264 + 30 : 264 + 34].set(0.8)  # velocity
    y = y.at[:, 2, VELOCITY_MASK_OFFSET + 30 : VELOCITY_MASK_OFFSET + 34].set(1.0)  # attack velocity_mask
    y = y.at[:, 1:7, 354].set(1.0)           # pedal frame
    y = y.at[:, :, PEDAL_MASK_INDEX].set(1.0)

    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=1e-2))
    opt_state = tx.init(eqx.filter(model, eqx.is_inexact_array))

    def loss_fn(m):
        (logits, _), _ = jax.vmap(m, in_axes=(0, None, None), out_axes=(0, None))(x, state, rope)
        return train_module.compute_loss_from_output(logits, y)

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
    assert losses[-1] < losses[0] * 0.65, f"expected loss to decrease substantially, got {losses}"


def test_setup_optimizers_uses_standard_adam_eps_for_small_mean_loss_grads():
    """Adam eps=1e-8 prevents effective step shrinkage when mean-loss gradients are O(1e-4)."""
    cfg = _small_model_config()
    model, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(70))
    params = eqx.filter(model, eqx.is_inexact_array)

    tx, _ = train_module.setup_optimizers(
        base_learning_rate=1e-3,
        weight_decay=0.0,
        warmup_steps=0,
        num_steps=100,
        optimizer="adamw",
    )
    opt_state = tx.init(params)

    small_grads = jax.tree_util.tree_map(lambda p: jnp.full_like(p, 1e-4), params)
    updates, _ = tx.update(small_grads, opt_state, params)
    decoder_bias_step = float(jnp.mean(jnp.abs(updates.decoder.frame_head.bias)))
    conv_step = float(jnp.mean(jnp.abs(updates.dft_stem.backbone.blocks[0].conv1.weight)))
    assert decoder_bias_step == pytest.approx(1e-3, rel=0.05)
    assert conv_step == pytest.approx(1e-3, rel=0.05)


def test_startup_prior_estimation_uses_dataset_sample_and_falls_back(tmp_path, monkeypatch):
    # Fallback when max_samples=0 or directory missing
    assert train_module.estimate_prior_from_dataset(tmp_path, 20, max_samples=0) == DEFAULT_FRAME_PRIOR
    assert train_module.estimate_prior_from_dataset(tmp_path / "missing", 20, max_samples=8) == DEFAULT_FRAME_PRIOR

    # Empirical estimation from packed factored targets (reads FRAME_SLICE)
    sample_targets = np.zeros((2, 10, PACKED_TARGET_DIM), dtype=np.float32)
    sample_targets[:, :, FRAME_SLICE][:, :, :8] = 1.0  # 8/88
    seen_subsets = []

    monkeypatch.setattr(
        train_module.AudioToMidiDatasetLoader,
        "load_sample_names",
        classmethod(lambda cls, d: [f"s{i}" for i in range(10)]),
    )

    def fake_load_samples(cls, d, num_frames, samples, sr, dur, skip_cache=False):
        seen_subsets.append(list(samples))
        return sample_targets, np.zeros((2, 2, 100), dtype=np.float32), samples

    monkeypatch.setattr(
        train_module.AudioToMidiDatasetLoader,
        "load_samples",
        classmethod(fake_load_samples),
    )

    est = train_module.estimate_prior_from_dataset(tmp_path, 10, max_samples=3)
    assert seen_subsets == [["s0", "s1", "s2"]]
    assert est == pytest.approx(8.0 / 88.0, abs=1e-6)

    # Applying estimated prior updates decoder frame_head bias across ensemble
    cfg = _small_model_config()
    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)
    model_ens, _ = make_ens(jnp.stack([jax.random.PRNGKey(80)]))
    updated = train_module.apply_output_prior_bias(model_ens, est)
    assert jnp.allclose(updated.decoder.frame_head.bias, prior_to_bias(8.0 / 88.0), atol=1e-5)


def test_validate_loss_weights_and_weighted_gradient_scaling():
    assert DEFAULT_LOSS_WEIGHTS == {
        "onset": 1.0,
        "offset": 1.0,
        "frame": 1.0,
        "velocity": 1.0,
        "pedal": 1.0,
    }
    assert validate_loss_weights(None) == DEFAULT_LOSS_WEIGHTS
    assert validate_loss_weights({"onset": 5.0, "pedal": 0.0}) == {
        "onset": 5.0,
        "offset": 1.0,
        "frame": 1.0,
        "velocity": 1.0,
        "pedal": 0.0,
    }

    for invalid in (
        {"unknown_head": 1.0},
        {"onset": -0.5},
        {"frame": float("nan")},
        {"velocity": float("inf")},
        {"pedal": float("-inf")},
        {"onset": 1e100},
        {"onset": True},
        {"onset": np.bool_(True)},
        {"onset": np.array(True)},
        {"onset": jnp.array(True)},
        {head: 0.0 for head in LOSS_HEAD_NAMES},
        {head: 1e-100 for head in LOSS_HEAD_NAMES},
    ):
        with pytest.raises(ValueError):
            validate_loss_weights(invalid)

    # Breakdown head fields stay raw/unweighted while total and gradients scale with weights
    zero_logits = TranscriptionHeads(
        onset=jnp.zeros((4, NUM_PIANO_KEYS)),
        offset=jnp.zeros((4, NUM_PIANO_KEYS)),
        frame=jnp.zeros((4, NUM_PIANO_KEYS)),
        velocity=jnp.zeros((4, NUM_PIANO_KEYS)),
        pedal=jnp.zeros((4, NUM_PEDAL_CHANNELS)),
    )
    targets = jnp.zeros((4, PACKED_TARGET_DIM), dtype=jnp.float32)
    targets = targets.at[1, ONSET_SLICE].set(1.0)
    targets = targets.at[2, OFFSET_SLICE].set(1.0)
    targets = targets.at[1:3, FRAME_SLICE].set(1.0)
    targets = targets.at[1:3, VELOCITY_SLICE].set(0.8)
    targets = targets.at[1, VELOCITY_MASK_SLICE].set(1.0)
    targets = targets.at[:, PEDAL_MASK_INDEX].set(1.0)

    custom_weights = {"onset": 5.0, "offset": 2.0, "frame": 1.0, "velocity": 0.5, "pedal": 0.0}
    b_default = compute_factored_loss_breakdown(zero_logits, targets)
    b_weighted = compute_factored_loss_breakdown(zero_logits, targets, weights=custom_weights)

    for head in LOSS_HEAD_NAMES:
        assert float(getattr(b_weighted, head)) == pytest.approx(float(getattr(b_default, head)), abs=1e-6)
    expected_total = sum(custom_weights[h] * float(getattr(b_default, h)) for h in LOSS_HEAD_NAMES)
    assert float(b_weighted.total) == pytest.approx(expected_total, abs=1e-6)

    grads_default = jax.grad(lambda l: compute_transcription_loss(l, targets))(zero_logits)
    grads_weighted = jax.grad(lambda l: compute_transcription_loss(l, targets, weights=custom_weights))(zero_logits)
    assert jnp.allclose(grads_weighted.onset, 5.0 * grads_default.onset, atol=1e-6)
    assert jnp.allclose(grads_weighted.offset, 2.0 * grads_default.offset, atol=1e-6)
    assert jnp.allclose(grads_weighted.frame, 1.0 * grads_default.frame, atol=1e-6)
    assert jnp.allclose(grads_weighted.velocity, 0.5 * grads_default.velocity, atol=1e-6)
    assert jnp.allclose(grads_weighted.pedal, 0.0, atol=1e-7)

    # Verify train() threads loss_weights so onset-only weight updates onset_head without moving frame_head
    cfg = _small_model_config()
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 64)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    class _NoopWriter:
        def __init__(self):
            self.scalars = {}

        def add_scalar(self, tag, val, step):
            self.scalars[tag] = float(val)

        def add_figure(self, *args, **kwargs):
            pass

        def flush(self):
            pass

    class _NoopCkpt:
        def latest_step(self):
            return None

        def should_save(self, step):
            return False

    audio = jax.random.normal(jax.random.PRNGKey(91), (2, 2, 100), dtype=jnp.float32)
    batch_targets = jnp.zeros((2, 10, PACKED_TARGET_DIM), dtype=jnp.float32)
    batch_targets = batch_targets.at[:, 2, 10].set(1.0)
    batch_targets = batch_targets.at[:, 2:5, 176 + 10].set(1.0)
    batch_targets = batch_targets.at[:, 2:5, 264 + 10].set(0.75)
    batch_targets = batch_targets.at[:, :, PEDAL_MASK_INDEX].set(1.0)

    tx = optax.sgd(1.0)
    mesh = jax.experimental.mesh_utils.create_device_mesh((len(jax.devices()),))

    def run_one_step(weights):
        m_ens, s_ens = make_ens(jnp.stack([jax.random.PRNGKey(90)]))
        orig_onset_bias = np.array(m_ens.decoder.onset_head.bias, copy=True)
        orig_frame_bias = np.array(m_ens.decoder.frame_head.bias, copy=True)
        o_ens = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(m_ens)
        writer = _NoopWriter()
        m_out, _, _ = train_module.train(
            summary_writer=writer,
            model_ensemble=m_ens,
            state_ensemble=s_ens,
            tx=tx,
            data_loader=[(batch_targets, audio)],
            opt_state_ensemble=o_ens,
            checkpoint_manager=_NoopCkpt(),
            learning_rate_schedule=lambda s: 1.0,
            device_mesh=mesh,
            num_model_output_frames=10,
            rope_freqs=rope,
            testset_dirs={},
            minibatch_size=1,
            num_steps=1,
            print_every=1,
            testset_loss_every=100,
            key=jax.random.PRNGKey(92),
            loss_weights=weights,
        )
        return orig_onset_bias, orig_frame_bias, m_out, writer.scalars

    orig_onset_bias, orig_frame_bias, m_onset_1x, scalars_1x = run_one_step(
        {"onset": 1.0, "offset": 0.0, "frame": 0.0, "velocity": 0.0, "pedal": 0.0}
    )
    _, _, m_onset_5x, scalars_5x = run_one_step(
        {"onset": 5.0, "offset": 0.0, "frame": 0.0, "velocity": 0.0, "pedal": 0.0}
    )

    # Zero-weighted frame head bias receives zero gradient and stays unchanged
    assert np.array_equal(np.asarray(m_onset_1x.decoder.frame_head.bias), orig_frame_bias)
    assert np.array_equal(np.asarray(m_onset_5x.decoder.frame_head.bias), orig_frame_bias)

    # 5x onset weight produces 5x larger SGD delta on onset_head.bias
    delta_1x = np.asarray(m_onset_1x.decoder.onset_head.bias) - orig_onset_bias
    delta_5x = np.asarray(m_onset_5x.decoder.onset_head.bias) - orig_onset_bias
    assert float(np.max(np.abs(delta_1x))) > 0.0
    np.testing.assert_allclose(delta_5x, 5.0 * delta_1x, rtol=2e-2, atol=1e-5)

    # Logged per-head onset loss is raw unweighted, while train/loss reflects the weight
    assert scalars_5x["train/loss_onset"] == pytest.approx(scalars_1x["train/loss_onset"], rel=1e-5)
    assert scalars_5x["train/loss"] == pytest.approx(5.0 * scalars_1x["train/loss"], rel=1e-5)


def test_train_cli_loss_weight_parsing_and_validation():
    defaults = train_module.parse_args([])
    assert defaults.onset_weight == pytest.approx(DEFAULT_TRAIN_LOSS_WEIGHTS["onset"])
    assert defaults.offset_weight == pytest.approx(DEFAULT_TRAIN_LOSS_WEIGHTS["offset"])
    assert defaults.frame_weight == pytest.approx(DEFAULT_TRAIN_LOSS_WEIGHTS["frame"])
    assert defaults.velocity_weight == pytest.approx(DEFAULT_TRAIN_LOSS_WEIGHTS["velocity"])
    assert defaults.pedal_weight == pytest.approx(DEFAULT_TRAIN_LOSS_WEIGHTS["pedal"])

    custom = train_module.parse_args([
        "--onset-weight", "5.0",
        "--offset-weight", "2.5",
        "--frame-weight", "1.0",
        "--velocity-weight", "0.25",
        "--pedal-weight", "0.0",
    ])
    assert custom.onset_weight == pytest.approx(5.0)
    assert custom.offset_weight == pytest.approx(2.5)
    assert custom.frame_weight == pytest.approx(1.0)
    assert custom.velocity_weight == pytest.approx(0.25)
    assert custom.pedal_weight == pytest.approx(0.0)

    for bad_argv in (
        ["--onset-weight", "-0.1"],
        ["--offset-weight", "nan"],
        ["--frame-weight", "inf"],
        ["--velocity-weight", "-inf"],
        ["--pedal-weight", "-1.0"],
        ["--onset-weight", "1e100"],
        [
            "--onset-weight", "0",
            "--offset-weight", "0",
            "--frame-weight", "0",
            "--velocity-weight", "0",
            "--pedal-weight", "0",
        ],
        [
            "--onset-weight", "1e-100",
            "--offset-weight", "1e-100",
            "--frame-weight", "1e-100",
            "--velocity-weight", "1e-100",
            "--pedal-weight", "1e-100",
        ],
    ):
        with pytest.raises(SystemExit):
            train_module.parse_args(bad_argv)


def test_traced_scalar_weights_and_compute_loss_backward_compat():
    """compute_factored_loss_breakdown supports JAX traced weights, and train.compute_loss preserves (loss, state)."""
    zero_logits = TranscriptionHeads(
        onset=jnp.zeros((4, NUM_PIANO_KEYS)),
        offset=jnp.zeros((4, NUM_PIANO_KEYS)),
        frame=jnp.zeros((4, NUM_PIANO_KEYS)),
        velocity=jnp.zeros((4, NUM_PIANO_KEYS)),
        pedal=jnp.zeros((4, NUM_PEDAL_CHANNELS)),
    )
    targets = jnp.zeros((4, PACKED_TARGET_DIM), dtype=jnp.float32)
    targets = targets.at[1, ONSET_SLICE].set(1.0)
    targets = targets.at[1:3, FRAME_SLICE].set(1.0)
    targets = targets.at[:, PEDAL_MASK_INDEX].set(1.0)

    @jax.jit
    def jit_total(w_onset):
        return compute_transcription_loss(zero_logits, targets, weights={"onset": w_onset})

    base_b = compute_factored_loss_breakdown(zero_logits, targets)
    traced_total = jit_total(jnp.float32(4.0))
    expected = (
        4.0 * float(base_b.onset)
        + float(base_b.offset)
        + float(base_b.frame)
        + float(base_b.velocity)
        + float(base_b.pedal)
    )
    assert float(traced_total) == pytest.approx(expected, abs=1e-5)

    # Differentiating wrt a traced scalar weight yields the unweighted onset head loss
    dw = jax.grad(jit_total)(jnp.float32(4.0))
    assert float(dw) == pytest.approx(float(base_b.onset), abs=1e-5)

    # train.compute_loss keeps the exact original (loss, new_state), grads contract
    cfg = _small_model_config()
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(101))
    bf16_model = infer.change_fp_precision(model, dtype=train_module.BACKWARD_DTYPE)
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 64)
    audio = jax.random.normal(jax.random.PRNGKey(102), (1, 2, 100), dtype=jnp.float32)
    y = jnp.zeros((1, 10, PACKED_TARGET_DIM), dtype=jnp.float32)

    (loss_val, new_state), _grads = train_module.compute_loss(
        bf16_model, state, audio, rope, y, jax.random.PRNGKey(103)
    )
    assert jnp.isfinite(loss_val)
    assert jax.tree_util.tree_structure(new_state) == jax.tree_util.tree_structure(state)


def test_weighted_validation_loss_and_ensemble_ranking(monkeypatch):
    """compute_testset_loss and train() score/rank ensemble members with configured loss_weights."""
    class ConstantHeadModel(eqx.Module):
        onset_logit: jax.Array
        frame_logit: jax.Array

        def __call__(self, audio, state, rope_freqs, key=None, enable_dropout=False):
            t = 4
            onset = jnp.full((t, NUM_PIANO_KEYS), self.onset_logit, dtype=audio.dtype)
            offset = jnp.zeros((t, NUM_PIANO_KEYS), dtype=audio.dtype)
            frame = jnp.full((t, NUM_PIANO_KEYS), self.frame_logit, dtype=audio.dtype)
            vel = jnp.zeros((t, NUM_PIANO_KEYS), dtype=audio.dtype)
            pedal = jnp.zeros((t, NUM_PEDAL_CHANNELS), dtype=audio.dtype)
            logits = TranscriptionHeads(onset=onset, offset=offset, frame=frame, velocity=vel, pedal=pedal)
            probs = TranscriptionHeads(
                onset=jax.nn.sigmoid(onset),
                offset=jax.nn.sigmoid(offset),
                frame=jax.nn.sigmoid(frame),
                velocity=jax.nn.sigmoid(vel),
                pedal=jax.nn.sigmoid(pedal),
            )
            return (logits, probs), state

    # Member 0: accurate onset (logit=+4 vs tgt=1), wrong frame (logit=-4 vs tgt=1)
    # Member 1: wrong onset (logit=-4 vs tgt=1), accurate frame (logit=+4 vs tgt=1)
    model_ens = eqx.filter_vmap(lambda o, f: ConstantHeadModel(onset_logit=o, frame_logit=f))(
        jnp.array([4.0, -4.0], dtype=jnp.float32),
        jnp.array([-4.0, 4.0], dtype=jnp.float32),
    )
    state_ens = jnp.zeros((2,), dtype=jnp.float32)
    rope = precompute_frequencies(8, 32)

    fake_audio = np.zeros((1, 2, 16), dtype=np.float32)
    fake_target = np.zeros((1, 4, PACKED_TARGET_DIM), dtype=np.float32)
    fake_target[:, :, ONSET_SLICE] = 1.0
    fake_target[:, :, FRAME_SLICE] = 1.0

    dummy_detail = infer.DetailedEventLoss(0, 0.0, 0.0, 0, 1.0, None)
    monkeypatch.setattr(train_module, "detailed_event_loss", lambda *a, **kw: dummy_detail)
    monkeypatch.setattr(
        train_module,
        "load_test_set",
        lambda *a, **kw: [("s1", fake_audio, fake_target)],
    )

    onset_weights = {"onset": 10.0, "offset": 0.0, "frame": 0.0, "velocity": 0.0, "pedal": 0.0}
    frame_weights = {"onset": 0.0, "offset": 0.0, "frame": 10.0, "velocity": 0.0, "pedal": 0.0}

    res_onset = train_module.compute_testset_loss(
        model_ens, state_ens, rope, Path("/fake"), 4, jax.random.PRNGKey(0), sharding=None, loss_weights=onset_weights
    )
    res_frame = train_module.compute_testset_loss(
        model_ens, state_ens, rope, Path("/fake"), 4, jax.random.PRNGKey(0), sharding=None, loss_weights=frame_weights
    )
    assert float(res_onset["loss"][0]) < float(res_onset["loss"][1])
    assert float(res_frame["loss"][1]) < float(res_frame["loss"][0])

    # Confirm train() passes resolved loss_weights into compute_testset_loss
    seen_eval_losses = []
    real_compute_testset_loss = train_module.compute_testset_loss

    def capture_eval(*args, **kwargs):
        res = real_compute_testset_loss(*args, **kwargs)
        seen_eval_losses.append(np.asarray(res["loss"], dtype=np.float32).copy())
        return res

    monkeypatch.setattr(train_module, "compute_testset_loss", capture_eval)

    class _Writer:
        def add_scalar(self, *a, **kw): pass
        def add_figure(self, *a, **kw): pass
        def flush(self): pass

    class _Ckpt:
        def latest_step(self): return None
        def should_save(self, step): return False

    tx = optax.sgd(0.0)
    opt_state_ens = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(model_ens)
    train_module.train(
        summary_writer=_Writer(),
        model_ensemble=model_ens,
        state_ensemble=state_ens,
        tx=tx,
        data_loader=[(jnp.array(fake_target), jnp.array(fake_audio))],
        opt_state_ensemble=opt_state_ens,
        checkpoint_manager=_Ckpt(),
        learning_rate_schedule=lambda s: 0.0,
        device_mesh=jax.experimental.mesh_utils.create_device_mesh((len(jax.devices()),)),
        num_model_output_frames=4,
        rope_freqs=rope,
        testset_dirs={"val": Path("/fake")},
        minibatch_size=1,
        num_steps=1,
        print_every=1,
        testset_loss_every=1,
        key=jax.random.PRNGKey(0),
        loss_weights=onset_weights,
    )
    assert len(seen_eval_losses) == 1
    assert float(seen_eval_losses[0][0]) < float(seen_eval_losses[0][1])


def test_attack_velocity_masking():
    """Velocity loss has zero gradient on sustain tails."""
    # Note active on frames 2..6 (attack at frame 2, sustain tail at frames 3..5) on key 15.
    # Deliberately give attack frame velocity=0.9 and sustain frames velocity=0.1 so MSE values differ clearly!
    t444 = jnp.zeros((8, PACKED_TARGET_DIM), dtype=jnp.float32)
    t444 = t444.at[2, 15].set(1.0)                         # onset
    t444 = t444.at[2:6, FRAME_OFFSET + 15].set(1.0)        # active frames 2,3,4,5
    t444 = t444.at[2, VELOCITY_OFFSET + 15].set(0.9)       # attack vel (0.5 - 0.9)^2 = 0.16
    t444 = t444.at[3:6, VELOCITY_OFFSET + 15].set(0.1)     # sustain tail vel (0.5 - 0.1)^2 = 0.16
    t444 = t444.at[2, VELOCITY_MASK_OFFSET + 15].set(1.0)  # attack-only mask
    t444 = t444.at[:, PEDAL_MASK_INDEX].set(1.0)

    # Distinct predictions: exact on attack frame (logit->0.9 -> 0 error), wrong on sustain frames (logit=0 -> 0.5 vs 0.1)
    vel_logits = jnp.zeros((8, NUM_PIANO_KEYS), dtype=jnp.float32)
    vel_logits = vel_logits.at[2, 15].set(math.log(0.9 / 0.1))  # sigmoid == 0.9 -> zero error at attack!
    vel_logits = vel_logits.at[3:6, 15].set(2.0)                # huge error on sustain tail!
    logits = TranscriptionHeads(
        onset=jnp.zeros((8, NUM_PIANO_KEYS)),
        offset=jnp.zeros((8, NUM_PIANO_KEYS)),
        frame=jnp.zeros((8, NUM_PIANO_KEYS)),
        velocity=vel_logits,
        pedal=jnp.zeros((8, NUM_PEDAL_CHANNELS)),
    )

    # 1. 'attack' mode: sustain-tail errors produce ZERO loss and EXACT 0.0 gradient!
    b_attack = compute_factored_loss_breakdown(logits, t444)
    assert float(b_attack.velocity) == pytest.approx(0.0, abs=1e-6)
    grads_attack = jax.grad(
        lambda l: compute_transcription_loss(l, t444)
    )(logits)
    assert jnp.all(grads_attack.velocity[3:6, 15] == 0.0)
    assert jnp.all(grads_attack.velocity[:2, :] == 0.0)
    assert jnp.all(grads_attack.velocity[6:, :] == 0.0)

    # Now introduce error ONLY on attack frame -> attack frame gets full gradient, sustain still EXACT 0.0!
    logits_err = TranscriptionHeads(
        onset=logits.onset,
        offset=logits.offset,
        frame=logits.frame,
        velocity=vel_logits.at[2, 15].set(0.0),  # sigmoid(0)=0.5 vs 0.9 -> (0.4)^2 = 0.16
        pedal=logits.pedal,
    )
    b_attack_err = compute_factored_loss_breakdown(logits_err, t444)
    assert float(b_attack_err.velocity) == pytest.approx(0.16, abs=1e-6)
    grads_attack_err = jax.grad(
        lambda l: compute_transcription_loss(l, t444)
    )(logits_err)
    assert abs(float(grads_attack_err.velocity[2, 15])) > 0.1
    assert jnp.all(grads_attack_err.velocity[3:6, 15] == 0.0)

    with pytest.raises(ValueError):
        unpack_packed_targets(jnp.zeros((8, 300), dtype=jnp.float32))


def test_train_cli_phase1_presets_label_smoothing_and_lr_min_ratio(tmp_path):
    # Defaults: pruned CLI flags removed, --rir-dir defaults to None, proven defaults baked in
    defaults = train_module.parse_args([])
    assert defaults.rir_dir is None
    assert not hasattr(defaults, "aug_preset")
    assert not hasattr(defaults, "label_smoothing")
    assert defaults.lr_min_ratio == pytest.approx(0.05)
    assert not hasattr(defaults, "allow_stereo_augment_on_mono")
    assert not hasattr(defaults, "prior_sample_count")
    assert train_module.DEFAULT_LR_MIN_RATIO == pytest.approx(0.05)
    assert train_module.DEFAULT_PRIOR_SAMPLE_COUNT == 32
    assert train_module.DEFAULT_CHANNEL_SWITCH_PROBABILITY == pytest.approx(0.50)
    assert train_module.DEFAULT_MONO_FOLD_PROBABILITY == pytest.approx(0.25)
    assert train_module.DEFAULT_PHONE_MIC_PROBABILITY == pytest.approx(0.20)

    # Default training augmentations: mixup/erasing removed, zero label_smoothing,
    # stereo channel_switch=0.50 + mono_fold=0.25 + phone_mic=0.20 + mild audio ranges
    default_ts = train_module.build_transform_settings()
    assert not hasattr(default_ts, "mixup_probability")
    assert not hasattr(default_ts, "random_erasing_probability")
    assert default_ts.label_smoothing_alpha == 0.0
    assert default_ts.channel_switch_probability == pytest.approx(0.50)
    assert default_ts.mono_fold_probability == pytest.approx(0.25)
    assert default_ts.pan_probability == pytest.approx(0.15)
    assert default_ts.gain_probability == pytest.approx(0.4)
    assert default_ts.noise_probability == pytest.approx(0.25)
    assert default_ts.tuning_jitter_probability == pytest.approx(0.2)
    assert default_ts.reverb_probability == pytest.approx(0.2)
    assert default_ts.eq_probability == pytest.approx(0.25)
    assert default_ts.phone_mic_probability == pytest.approx(0.20)
    assert default_ts.rir_dir is None
    assert default_ts.gain_max_db == pytest.approx(3.0)
    assert default_ts.eq_max_db == pytest.approx(3.0)
    assert default_ts.reverb_min_wet == pytest.approx(0.10)
    assert default_ts.reverb_max_wet == pytest.approx(0.35)
    assert default_ts.reverb_max_rt60 == pytest.approx(0.60)

    # --rir-dir parses cleanly when directory contains at least one .wav and wires into TransformSettings
    rir_dir = tmp_path / "rirs"
    rir_dir.mkdir()
    (rir_dir / "room.wav").write_bytes(b"RIFF")
    parsed = train_module.parse_args(["--rir-dir", str(rir_dir)])
    assert parsed.rir_dir == rir_dir
    ts_with_rir = train_module.build_transform_settings(rir_dir=parsed.rir_dir)
    assert ts_with_rir.rir_dir == str(rir_dir)

    # Empty --rir-dir is rejected so users never silently fall back to synthetic-only RIRs
    empty_rir_dir = tmp_path / "empty_rirs"
    empty_rir_dir.mkdir()

    # Valid --lr-min-ratio parses cleanly
    assert train_module.parse_args(["--lr-min-ratio", "0.10"]).lr_min_ratio == pytest.approx(0.10)

    # Pruned CLI flags, out-of-range --lr-min-ratio, missing --rir-dir, and empty --rir-dir are rejected
    for bad_argv in (
        ["--aug-preset", "mild"],
        ["--aug-preset", "clean"],
        ["--label-smoothing", "0.02"],
        ["--allow-stereo-augment-on-mono"],
        ["--prior-sample-count", "16"],
        ["--lr-min-ratio", "1.5"],
        ["--lr-min-ratio", "-0.1"],
        ["--rir-dir", str(tmp_path / "does_not_exist")],
        ["--rir-dir", str(empty_rir_dir)],
    ):
        with pytest.raises(SystemExit):
            train_module.parse_args(bad_argv)

    # Cosine LR schedule finishes at lr_min_ratio * base_lr
    sched_default = train_module.create_learning_rate_schedule(1e-4, warmup_steps=10, cosine_decay_steps=100)
    assert float(sched_default(0)) == pytest.approx(0.0, abs=1e-9)
    assert float(sched_default(10)) == pytest.approx(1e-4, rel=1e-6)
    assert float(sched_default(110)) == pytest.approx(5e-6, rel=1e-5)

    sched_zero = train_module.create_learning_rate_schedule(
        1e-4, warmup_steps=10, cosine_decay_steps=100, lr_min_ratio=0.0
    )
    assert float(sched_zero(110)) == pytest.approx(0.0, abs=1e-9)

    with pytest.raises(ValueError):
        train_module.create_learning_rate_schedule(1e-4, 10, 100, lr_min_ratio=-0.1)
    with pytest.raises(ValueError):
        train_module.create_learning_rate_schedule(1e-4, 10, 100, lr_min_ratio=1.5)


def test_arms_pv_zero_default_bit_exact_parity():
    """When pedal_frame_edge_boost=0.0 and masked_soft_onset_boost=0.0, loss and grads are bit-exact."""
    rng = np.random.default_rng(2026)
    dt = 0.02
    notes = [
        NoteEvent(onset_sec=0.10, offset_sec=0.30, key=20, velocity=100.0 / 127.0),
        NoteEvent(onset_sec=0.14, offset_sec=0.34, key=45, velocity=35.0 / 127.0),
    ]
    pedals = [PedalEvent(onset_sec=0.08, offset_sec=0.32)]
    tgt_444 = build_factored_targets(notes, num_frames=24, duration_per_frame=dt, pedals=pedals, has_pedal=True)
    tgt_620 = np.zeros((24, PACKED_TARGET_WITH_KEY_RELEASE_DIM), dtype=np.float32)
    tgt_620[:, :PACKED_TARGET_DIM] = tgt_444
    tgt_620[:, PACKED_TARGET_DIM : PACKED_TARGET_DIM + NUM_PIANO_KEYS] = tgt_444[:, OFFSET_SLICE]
    tgt_620[:, PACKED_TARGET_DIM + NUM_PIANO_KEYS :] = tgt_444[:, FRAME_SLICE]

    for batch_shape in ((), (2,)):
        logits_5 = TranscriptionHeads.from_packed(
            jnp.asarray(rng.normal(size=(*batch_shape, 24, PACKED_HEAD_DIM)).astype(np.float32))
        )
        targets_444 = jnp.broadcast_to(
            jnp.asarray(tgt_444), (*batch_shape, 24, PACKED_TARGET_DIM)
        )

        # 1. None vs DEFAULT_LOSS_OPTIONS vs explicit zero boosts (even with different max_weight)
        b_none = compute_factored_loss_breakdown(logits_5, targets_444, loss_options=None)
        b_def = compute_factored_loss_breakdown(logits_5, targets_444, loss_options=DEFAULT_LOSS_OPTIONS)
        b_zero = compute_factored_loss_breakdown(
            logits_5,
            targets_444,
            loss_options=LossOptions(
                pedal_frame_edge_boost=0.0,
                masked_soft_onset_boost=0.0,
                masked_soft_onset_max_weight=5.0,
            ),
        )
        for field in ("total", "onset", "offset", "frame", "velocity", "pedal", "key_release"):
            assert np.array_equal(np.asarray(getattr(b_none, field)), np.asarray(getattr(b_def, field)))
            assert np.array_equal(np.asarray(getattr(b_none, field)), np.asarray(getattr(b_zero, field)))

        g_none = jax.grad(lambda l: compute_transcription_loss(l, targets_444, loss_options=None))(logits_5)
        g_zero = jax.grad(
            lambda l: compute_transcription_loss(
                l,
                targets_444,
                loss_options=LossOptions(
                    pedal_frame_edge_boost=0.0,
                    masked_soft_onset_boost=0.0,
                    masked_soft_onset_max_weight=5.0,
                ),
            )
        )(logits_5)
        for head in ("onset", "offset", "frame", "velocity", "pedal"):
            assert np.array_equal(np.asarray(getattr(g_none, head)), np.asarray(getattr(g_zero, head)))

        # 2. DEFAULT_TRAIN_LOSS_OPTIONS with 7-head (620-ch) targets is unaffected by max_weight when boost=0
        logits_7 = TranscriptionHeads(
            onset=logits_5.onset,
            offset=logits_5.offset,
            frame=logits_5.frame,
            velocity=logits_5.velocity,
            pedal=logits_5.pedal,
            key_offset=jnp.asarray(rng.normal(size=(*batch_shape, 24, NUM_PIANO_KEYS)).astype(np.float32)),
            key_frame=jnp.asarray(rng.normal(size=(*batch_shape, 24, NUM_PIANO_KEYS)).astype(np.float32)),
        )
        targets_620 = jnp.broadcast_to(
            jnp.asarray(tgt_620), (*batch_shape, 24, PACKED_TARGET_WITH_KEY_RELEASE_DIM)
        )
        opts_train_alt_cap = LossOptions(
            **{
                **DEFAULT_TRAIN_LOSS_OPTIONS.__dict__,
                "pedal_frame_edge_boost": 0.0,
                "masked_soft_onset_boost": 0.0,
                "masked_soft_onset_max_weight": 10.0,
            }
        )
        b_train_a = compute_factored_loss_breakdown(
            logits_7, targets_620, weights=DEFAULT_TRAIN_LOSS_WEIGHTS, loss_options=DEFAULT_TRAIN_LOSS_OPTIONS
        )
        b_train_b = compute_factored_loss_breakdown(
            logits_7, targets_620, weights=DEFAULT_TRAIN_LOSS_WEIGHTS, loss_options=opts_train_alt_cap
        )
        for field in ("total", "onset", "offset", "frame", "velocity", "pedal", "key_release"):
            assert np.array_equal(np.asarray(getattr(b_train_a, field)), np.asarray(getattr(b_train_b, field)))
        g_train_a = jax.grad(
            lambda l: compute_transcription_loss(
                l, targets_620, weights=DEFAULT_TRAIN_LOSS_WEIGHTS, loss_options=DEFAULT_TRAIN_LOSS_OPTIONS
            )
        )(logits_7)
        g_train_b = jax.grad(
            lambda l: compute_transcription_loss(
                l, targets_620, weights=DEFAULT_TRAIN_LOSS_WEIGHTS, loss_options=opts_train_alt_cap
            )
        )(logits_7)
        for head in ("onset", "offset", "frame", "velocity", "pedal", "key_offset", "key_frame"):
            assert np.array_equal(np.asarray(getattr(g_train_a, head)), np.asarray(getattr(g_train_b, head)))


def test_arm_p_pedal_frame_edge_boost_scaling_mask_smoothing_and_validation():
    """Arm P (#99.1): pedal_frame scales by 1 + boost * max(ped_on, ped_off), respects mask & label smoothing."""
    # Validation: negative, NaN, inf, >1e6, and bool rejected; 0.0 and positive accepted
    assert validate_loss_options(LossOptions(pedal_frame_edge_boost=0.0)).pedal_frame_edge_boost == 0.0
    assert validate_loss_options(LossOptions(pedal_frame_edge_boost=2.0)).pedal_frame_edge_boost == 2.0
    for bad in (-0.01, -1.0, float("nan"), float("inf"), float("-inf"), MAX_LOSS_OPTION_WEIGHT + 1.0, True, False):
        with pytest.raises(ValueError):
            validate_loss_options(LossOptions(pedal_frame_edge_boost=bad))

    # Build window with sub-frame & exact-frame pedal transitions + an overlapping re-pedal + unannotated tail
    T = 20
    rng = np.random.default_rng(991)
    logits = jnp.asarray((-0.4 + 0.5 * rng.normal(size=(T, PACKED_HEAD_DIM))).astype(np.float32))

    pedals = [PedalEvent(onset_sec=0.08, offset_sec=0.24)]  # frames 4.0 .. 12.0 @ 50 fps (20 ms)
    targets = build_factored_targets([], num_frames=T, duration_per_frame=0.02, pedals=pedals, has_pedal=True)
    # Add closely spaced overlapping transition at frame 15 (ped_on=0.7, ped_off=0.9 -> max=0.9, not 1.6!)
    targets[15, PEDAL_OFFSET + 0] = 0.7
    targets[15, PEDAL_OFFSET + 1] = 0.9
    targets[15, PEDAL_OFFSET + 2] = 1.0
    # Mark frames 17..19 unannotated (pedal_mask=0) with non-zero pedal targets to verify strict masking
    targets[17:, PEDAL_MASK_INDEX] = 0.0
    targets[18, PEDAL_OFFSET + 0] = 1.0
    targets[18, PEDAL_OFFSET + 2] = 1.0
    targets_j = jnp.asarray(targets)

    edge_w = 2.5
    boost = 3.0
    pedal_head_w = 2.5
    weights = {**DEFAULT_LOSS_WEIGHTS, "pedal": pedal_head_w}
    opts_base = LossOptions(pedal_edge_weight=edge_w, pedal_frame_edge_boost=0.0)
    opts_boost = LossOptions(pedal_edge_weight=edge_w, pedal_frame_edge_boost=boost)

    g_base = jax.grad(
        lambda l: compute_transcription_loss(l, targets_j, weights=weights, loss_options=opts_base)
    )(logits)
    g_boost = jax.grad(
        lambda l: compute_transcription_loss(l, targets_j, weights=weights, loss_options=opts_boost)
    )(logits)

    ped_g_base = np.asarray(g_base[:, PEDAL_SLICE])
    ped_g_boost = np.asarray(g_boost[:, PEDAL_SLICE])

    # Channels 0 & 1 (pedal_onset, pedal_offset) remain at pedal_edge_weight=2.5 completely untouched
    np.testing.assert_allclose(ped_g_boost[:17, 0], ped_g_base[:17, 0], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(ped_g_boost[:17, 1], ped_g_base[:17, 1], rtol=1e-6, atol=1e-7)

    # Channel 2 (pedal_frame) scales frame-by-frame by 1.0 + boost * max(ped_on, ped_off) on annotated frames
    expected_e_t = np.maximum(targets[:17, PEDAL_OFFSET + 0], targets[:17, PEDAL_OFFSET + 1])
    expected_w_frame = 1.0 + boost * expected_e_t
    # Exact peak transitions (frames 4 and 12): e_t == 1.0 -> weight == 4.0
    assert expected_w_frame[4] == pytest.approx(1.0 + boost)
    assert expected_w_frame[12] == pytest.approx(1.0 + boost)
    # Tapered triangle neighbors (frames 2,3,5,6 and 10,11,13,14): 0 < e_t < 1
    assert expected_w_frame[3] == pytest.approx(1.0 + 0.6 * boost)
    assert expected_w_frame[2] == pytest.approx(1.0 + 0.2 * boost)
    # Interior sustained pedal (frame 8) & off-pedal (frame 0): e_t == 0.0 -> weight == 1.0
    assert expected_w_frame[8] == pytest.approx(1.0)
    assert expected_w_frame[0] == pytest.approx(1.0)
    # Overlapping re-pedal (frame 15): max(0.7, 0.9) == 0.9 (no double counting)
    assert expected_w_frame[15] == pytest.approx(1.0 + 0.9 * boost)
    np.testing.assert_allclose(ped_g_boost[:17, 2], expected_w_frame * ped_g_base[:17, 2], rtol=1e-5, atol=1e-7)

    # Unannotated tail (pedal_mask == 0): exact zero gradient across all 3 channels
    assert np.all(ped_g_boost[17:, :] == 0.0)

    # Exact scalar pedal loss breakdown check (preserving valid_frames * NUM_PIANO_KEYS normalization & outer weight)
    pred_ped = logits[:17, PEDAL_SLICE]
    tgt_ped = targets_j[:17, PEDAL_SLICE]
    raw_bce = np.asarray(optax.losses.sigmoid_binary_cross_entropy(pred_ped, tgt_ped))
    ch_weights = np.stack(
        [np.full(17, edge_w), np.full(17, edge_w), expected_w_frame], axis=-1
    )
    expected_loss_pedal = float(np.sum(raw_bce * ch_weights) / (17.0 * NUM_PIANO_KEYS))
    bd_boost = compute_factored_loss_breakdown(
        logits, targets_j, weights=weights, loss_options=opts_boost
    )
    bd_base = compute_factored_loss_breakdown(
        logits, targets_j, weights=weights, loss_options=opts_base
    )
    assert float(bd_boost.pedal) == pytest.approx(expected_loss_pedal, rel=1e-5, abs=1e-7)
    assert float(bd_boost.total - bd_base.total) == pytest.approx(
        pedal_head_w * float(bd_boost.pedal - bd_base.pedal), rel=1e-5, abs=1e-7
    )

    # Extreme unannotated logits + max boost must never produce NaN
    extreme_logits = logits.at[17:, PEDAL_SLICE].set(1e35)
    bd_ext = compute_factored_loss_breakdown(
        extreme_logits,
        targets_j,
        loss_options=LossOptions(pedal_frame_edge_boost=MAX_LOSS_OPTION_WEIGHT),
    )
    assert np.isfinite(float(bd_ext.pedal))
    g_ext = jax.grad(
        lambda l: compute_transcription_loss(
            l, targets_j, loss_options=LossOptions(pedal_frame_edge_boost=MAX_LOSS_OPTION_WEIGHT)
        )
    )(extreme_logits)
    assert bool(jnp.all(jnp.isfinite(g_ext)))
    assert bool(jnp.all(g_ext[17:, PEDAL_SLICE] == 0.0))

    # Label smoothing + FP16 target storage (grain_loader.py): python.rs::label_smoothing_sample
    # & maestro_dataset.py clamp to [alpha, 1 - alpha], leaving intermediate ramp values (0.2, 0.6) unchanged!
    alpha = 0.10
    targets_ls = targets.copy()
    targets_ls[:, PEDAL_SLICE] = np.clip(targets_ls[:, PEDAL_SLICE], alpha, 1.0 - alpha)
    targets_ls = targets_ls.astype(np.float16).astype(np.float32)
    targets_ls_j = jnp.asarray(targets_ls)

    g_ls_base = jax.grad(
        lambda l: compute_factored_loss_breakdown(
            l,
            targets_ls_j,
            loss_options=LossOptions(
                pedal_edge_weight=edge_w, pedal_frame_edge_boost=0.0, label_smoothing_alpha=alpha
            ),
        ).pedal
    )(logits)
    g_ls_boost = jax.grad(
        lambda l: compute_factored_loss_breakdown(
            l,
            targets_ls_j,
            loss_options=LossOptions(
                pedal_edge_weight=edge_w, pedal_frame_edge_boost=boost, label_smoothing_alpha=alpha
            ),
        ).pedal
    )(logits)

    # Away from transitions (frames 0 and 8, smoothed ped_on=ped_off=alpha): smoothing floor cleanly removed -> 1.0x
    assert float(g_ls_boost[0, PEDAL_OFFSET + 2]) == pytest.approx(
        float(g_ls_base[0, PEDAL_OFFSET + 2]), rel=1e-6
    )
    assert float(g_ls_boost[8, PEDAL_OFFSET + 2]) == pytest.approx(
        float(g_ls_base[8, PEDAL_OFFSET + 2]), rel=1e-6
    )
    # Intermediate ramp frames (frame 2 -> 0.2, frame 3 -> 0.6) preserved under clamping + FP16 storage!
    assert float(g_ls_boost[2, PEDAL_OFFSET + 2]) == pytest.approx(
        (1.0 + float(np.float16(0.2)) * boost) * float(g_ls_base[2, PEDAL_OFFSET + 2]), rel=1e-5
    )
    assert float(g_ls_boost[3, PEDAL_OFFSET + 2]) == pytest.approx(
        (1.0 + float(np.float16(0.6)) * boost) * float(g_ls_base[3, PEDAL_OFFSET + 2]), rel=1e-5
    )
    # Peak transitions (frames 4 and 12, smoothed ped_on/off = 1 - alpha): inverted to exact 1.0 -> (1 + boost)x
    assert float(g_ls_boost[4, PEDAL_OFFSET + 2]) == pytest.approx(
        (1.0 + boost) * float(g_ls_base[4, PEDAL_OFFSET + 2]), rel=1e-5
    )
    assert float(g_ls_boost[12, PEDAL_OFFSET + 2]) == pytest.approx(
        (1.0 + boost) * float(g_ls_base[12, PEDAL_OFFSET + 2]), rel=1e-5
    )

    # Float16-quantized smoothed floor (matching grain_loader.py float16 target storage) must stay exact 1.0x even at max boost
    for q_alpha in (0.02, 0.15):
        tgt_fp16_floor = (
            jnp.zeros((T, PACKED_TARGET_DIM), dtype=jnp.float32)
            .at[:, PEDAL_MASK_INDEX]
            .set(1.0)
            .at[:, PEDAL_SLICE]
            .set(q_alpha)
            .astype(jnp.float16)
            .astype(jnp.float32)
        )
        g_q_base = jax.grad(
            lambda l: compute_factored_loss_breakdown(
                l,
                tgt_fp16_floor,
                loss_options=LossOptions(pedal_frame_edge_boost=0.0, label_smoothing_alpha=q_alpha),
            ).pedal
        )(logits)
        g_q_max = jax.grad(
            lambda l: compute_factored_loss_breakdown(
                l,
                tgt_fp16_floor,
                loss_options=LossOptions(
                    pedal_frame_edge_boost=MAX_LOSS_OPTION_WEIGHT,
                    label_smoothing_alpha=q_alpha,
                ),
            ).pedal
        )(logits)
        np.testing.assert_allclose(
            np.asarray(g_q_max[:, PEDAL_OFFSET + 2]),
            np.asarray(g_q_base[:, PEDAL_OFFSET + 2]),
            rtol=1e-6,
            atol=1e-7,
        )


def test_arm_v_masked_soft_onset_validation_solo_distance_and_no_wraparound():
    """Arm V (#98): validation, solo loud/soft 0-extra-weight, +/-5 frame window, >=6 cutoff, no circular wrap."""
    # Validation checks
    assert validate_loss_options(LossOptions(masked_soft_onset_boost=0.0)).masked_soft_onset_boost == 0.0
    assert validate_loss_options(LossOptions(masked_soft_onset_boost=2.0)).masked_soft_onset_boost == 2.0
    assert validate_loss_options(LossOptions(masked_soft_onset_max_weight=1.0)).masked_soft_onset_max_weight == 1.0
    assert validate_loss_options(LossOptions(masked_soft_onset_max_weight=3.0)).masked_soft_onset_max_weight == 3.0
    for bad_boost in (-0.01, -1.0, float("nan"), float("inf"), float("-inf"), MAX_LOSS_OPTION_WEIGHT + 1.0, True):
        with pytest.raises(ValueError):
            validate_loss_options(LossOptions(masked_soft_onset_boost=bad_boost))
    for bad_max in (0.99, 0.5, 0.0, -1.0, float("nan"), float("inf"), float("-inf"), MAX_LOSS_OPTION_WEIGHT + 1.0, True):
        with pytest.raises(ValueError):
            validate_loss_options(LossOptions(masked_soft_onset_max_weight=bad_max))

    T = 24
    dt = 0.02
    rng = np.random.default_rng(9801)
    logits = jnp.asarray((-1.2 + 0.4 * rng.normal(size=(T, PACKED_HEAD_DIM))).astype(np.float32))
    opts_base = LossOptions(held_key_onset_weight=2.5, soft_onset_boost=0.0, masked_soft_onset_boost=0.0)
    opts_arm_v = LossOptions(
        held_key_onset_weight=2.5,
        soft_onset_boost=0.0,
        masked_soft_onset_boost=2.0,
        masked_soft_onset_max_weight=4.0,
    )

    # 1. Loud solo note (vel=100 at frame 10 -> pre-attack triangle frames 8, 9 have tgt_velocity == 0!):
    #    MUST receive 0 extra weight across ALL frames including pre-attack triangle frames!
    tgt_loud_solo = build_factored_targets(
        [NoteEvent(onset_sec=10 * dt, offset_sec=16 * dt, key=30, velocity=100.0 / 127.0)],
        num_frames=T,
        duration_per_frame=dt,
    )
    assert tgt_loud_solo[8, ONSET_OFFSET + 30] > 0.1 and tgt_loud_solo[8, VELOCITY_OFFSET + 30] == 0.0
    assert tgt_loud_solo[9, ONSET_OFFSET + 30] > 0.5 and tgt_loud_solo[9, VELOCITY_OFFSET + 30] == 0.0
    tgt_loud_j = jnp.asarray(tgt_loud_solo)
    bd_loud_base = compute_factored_loss_breakdown(logits, tgt_loud_j, loss_options=opts_base)
    bd_loud_v = compute_factored_loss_breakdown(logits, tgt_loud_j, loss_options=opts_arm_v)
    assert float(bd_loud_v.onset) == float(bd_loud_base.onset)
    g_loud_base = jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_loud_j, loss_options=opts_base).onset)(logits)
    g_loud_v = jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_loud_j, loss_options=opts_arm_v).onset)(logits)
    assert np.array_equal(np.asarray(g_loud_v), np.asarray(g_loud_base))

    # 2. Soft solo note (vel=35 at frame 10, no loud note within +/-5 frames): MUST receive 0 extra weight!
    tgt_soft_solo = build_factored_targets(
        [NoteEvent(onset_sec=10 * dt, offset_sec=16 * dt, key=15, velocity=35.0 / 127.0)],
        num_frames=T,
        duration_per_frame=dt,
    )
    tgt_soft_j = jnp.asarray(tgt_soft_solo)
    bd_soft_base = compute_factored_loss_breakdown(logits, tgt_soft_j, loss_options=opts_base)
    bd_soft_v = compute_factored_loss_breakdown(logits, tgt_soft_j, loss_options=opts_arm_v)
    assert float(bd_soft_v.onset) == float(bd_soft_base.onset)
    g_soft_base = jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_soft_j, loss_options=opts_base).onset)(logits)
    g_soft_v = jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_soft_j, loss_options=opts_arm_v).onset)(logits)
    assert np.array_equal(np.asarray(g_soft_v), np.asarray(g_soft_base))

    # 3. Soft note >= 6 frames away from loud note (both +6 and -6): MUST receive 0 extra weight!
    for loud_frame in (4, 16):  # soft note at frame 10 -> |10 - loud_frame| == 6
        tgt_far = jnp.asarray(
            build_factored_targets(
                [
                    NoteEvent(onset_sec=10 * dt, offset_sec=15 * dt, key=15, velocity=35.0 / 127.0),
                    NoteEvent(onset_sec=loud_frame * dt, offset_sec=(loud_frame + 4) * dt, key=50, velocity=100.0 / 127.0),
                ],
                num_frames=T,
                duration_per_frame=dt,
            )
        )
        g_far_base = jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_far, loss_options=opts_base).onset)(logits)
        g_far_v = jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_far, loss_options=opts_arm_v).onset)(logits)
        assert np.array_equal(np.asarray(g_far_v), np.asarray(g_far_base))

    # 4. Boundary contrast & softness thresholds: Delta v <= 25 (e.g. 60 vs 35) or soft vel >= 65 (e.g. 115 vs 65) -> 0 extra weight
    for vel_soft, vel_loud in ((35.0, 60.0), (65.0, 120.0)):
        tgt_thresh = jnp.asarray(
            build_factored_targets(
                [
                    NoteEvent(onset_sec=10 * dt, offset_sec=15 * dt, key=15, velocity=vel_soft / 127.0),
                    NoteEvent(onset_sec=10 * dt, offset_sec=15 * dt, key=50, velocity=vel_loud / 127.0),
                ],
                num_frames=T,
                duration_per_frame=dt,
            )
        )
        g_thr_base = jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_thresh, loss_options=opts_base).onset)(logits)
        g_thr_v = jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_thresh, loss_options=opts_arm_v).onset)(logits)
        assert np.array_equal(np.asarray(g_thr_v), np.asarray(g_thr_base))

    # 5. No circular wraparound between frame 0 and frame T-1 (in either direction)
    for soft_frame, loud_frame in ((0, T - 1), (T - 1, 0), (1, T - 2), (T - 2, 1)):
        tgt_edge = jnp.asarray(
            build_factored_targets(
                [
                    NoteEvent(onset_sec=soft_frame * dt, offset_sec=(soft_frame + 2) * dt, key=12, velocity=35.0 / 127.0),
                    NoteEvent(onset_sec=loud_frame * dt, offset_sec=(loud_frame + 2) * dt, key=60, velocity=100.0 / 127.0),
                ],
                num_frames=T,
                duration_per_frame=dt,
            )
        )
        g_edge_base = jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_edge, loss_options=opts_base).onset)(logits)
        g_edge_v = jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_edge, loss_options=opts_arm_v).onset)(logits)
        assert np.array_equal(np.asarray(g_edge_v), np.asarray(g_edge_base))


def test_arm_v_triangle_propagation_capping_held_keys_restrike_and_batched_jit():
    """Arm V (#98): boosts entire +/-2 onset triangle, caps combined weight, preserves held_key_onset_weight, handles FP16/re-strikes & batched JIT."""
    T = 24
    dt = 0.02
    rng = np.random.default_rng(9802)
    logits = jnp.asarray((-1.0 + 0.35 * rng.normal(size=(T, PACKED_HEAD_DIM))).astype(np.float32))

    # Soft note (vel=35) at frame 10 (held 10..18) on key 15 + loud note (vel=100) at frame 5 (+5 boundary) on key 50 (held 5..18)
    # Contrast = clip((65 - 25)/25, 0, 1) = 1.0; soft_gate = clip((65 - 35)/20, 0, 1) = 1.0 -> bonus = boost
    tgt_np = build_factored_targets(
        [
            NoteEvent(onset_sec=10 * dt, offset_sec=18 * dt, key=15, velocity=35.0 / 127.0),
            NoteEvent(onset_sec=5 * dt, offset_sec=18 * dt, key=50, velocity=100.0 / 127.0),
        ],
        num_frames=T,
        duration_per_frame=dt,
    )
    # Pass velocity column through float16 quantization to verify clean MIDI-bin snapping
    tgt_np[:, VELOCITY_SLICE] = tgt_np[:, VELOCITY_SLICE].astype(np.float16).astype(np.float32)
    tgt_j = jnp.asarray(tgt_np)

    # Verify all 5 Kong triangle frames (8, 9, 10, 11, 12) around frame 10 have tgt_onset > 0.055
    assert np.all(tgt_np[8:13, ONSET_OFFSET + 15] > 0.15)
    assert tgt_np[7, ONSET_OFFSET + 15] == 0.0 and tgt_np[13, ONSET_OFFSET + 15] == 0.0

    # A. Exact triangle boost without hitting cap (soft_onset_boost=0.0, boost=1.5, max_weight=3.0 -> 2.5x on all 5 frames)
    held_w = 2.5
    boost = 1.5
    opts_no_v = LossOptions(held_key_onset_weight=held_w, soft_onset_boost=0.0, masked_soft_onset_boost=0.0)
    opts_with_v = LossOptions(
        held_key_onset_weight=held_w,
        soft_onset_boost=0.0,
        masked_soft_onset_boost=boost,
        masked_soft_onset_max_weight=3.0,
    )
    g_no_v = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_j, loss_options=opts_no_v).onset)(logits)
    )
    g_with_v = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_j, loss_options=opts_with_v).onset)(logits)
    )

    # Entire +/-2 onset triangle (including pre-attack frames 8 & 9 where tgt_velocity == 0!) gets (1 + boost) = 2.5x
    np.testing.assert_allclose(
        g_with_v[8:13, ONSET_OFFSET + 15],
        (1.0 + boost) * g_no_v[8:13, ONSET_OFFSET + 15],
        rtol=1e-5,
        atol=1e-7,
    )
    # Non-attack held frames on BOTH soft key (frames 13..17) and loud key (frames 8..17) stay 100% untouched at held_key_onset_weight=2.5!
    g_unit = np.asarray(jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_j).onset)(logits))
    np.testing.assert_allclose(g_with_v[13:18, ONSET_OFFSET + 15], g_no_v[13:18, ONSET_OFFSET + 15], rtol=1e-6)
    np.testing.assert_allclose(g_with_v[13:18, ONSET_OFFSET + 15], held_w * g_unit[13:18, ONSET_OFFSET + 15], rtol=1e-5)
    np.testing.assert_allclose(g_with_v[:, ONSET_OFFSET + 50], g_no_v[:, ONSET_OFFSET + 50], rtol=1e-6)
    np.testing.assert_allclose(g_with_v[8:18, ONSET_OFFSET + 50], held_w * g_unit[8:18, ONSET_OFFSET + 50], rtol=1e-5)

    # B. Intermediate contrast (Delta v = 45 -> 0.8) & soft_gate (vel = 60 -> 0.25) math check:
    #    soft vel=60, loud vel=105 at frame 10 -> bonus = boost * 0.8 * 0.25 = 0.2 * boost
    tgt_mid = jnp.asarray(
        build_factored_targets(
            [
                NoteEvent(onset_sec=10 * dt, offset_sec=16 * dt, key=15, velocity=60.0 / 127.0),
                NoteEvent(onset_sec=12 * dt, offset_sec=16 * dt, key=50, velocity=105.0 / 127.0),
            ],
            num_frames=T,
            duration_per_frame=dt,
        )
    )
    g_mid_base = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_mid, loss_options=opts_no_v).onset)(logits)
    )
    g_mid_v = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_mid, loss_options=opts_with_v).onset)(logits)
    )
    np.testing.assert_allclose(
        g_mid_v[8:13, ONSET_OFFSET + 15],
        (1.0 + 0.2 * boost) * g_mid_base[8:13, ONSET_OFFSET + 15],
        rtol=1e-5,
        atol=1e-7,
    )

    # C. Capping with soft_onset_boost=1.0 + masked_soft_onset_boost=2.5 and max_weight=3.0
    max_w = 3.0
    opts_capped = LossOptions(
        held_key_onset_weight=held_w,
        soft_onset_boost=1.0,
        masked_soft_onset_boost=2.5,
        masked_soft_onset_max_weight=max_w,
    )
    g_capped = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_j, loss_options=opts_capped).onset)(logits)
    )
    # Every frame in the 5-frame positive triangle (both attack frame 10 with soft_onset_boost and side frames 8,9,11,12) caps at 3.0x unit weight
    np.testing.assert_allclose(
        g_capped[8:13, ONSET_OFFSET + 15],
        max_w * g_unit[8:13, ONSET_OFFSET + 15],
        rtol=1e-5,
        atol=1e-7,
    )

    # Small max_weight below existing soft_onset_boost weight must NEVER reduce existing onset_weight
    opts_small_cap = LossOptions(
        held_key_onset_weight=held_w,
        soft_onset_boost=1.0,
        masked_soft_onset_boost=0.05,
        masked_soft_onset_max_weight=1.1,
    )
    opts_soft_only = LossOptions(held_key_onset_weight=held_w, soft_onset_boost=1.0)
    g_soft_only = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_j, loss_options=opts_soft_only).onset)(logits)
    )
    g_small_cap = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_j, loss_options=opts_small_cap).onset)(logits)
    )
    # At attack frame 10, soft_onset_boost=1.0 already gave weight ~1.4488 > 1.1 -> preserved!
    assert abs(g_small_cap[10, ONSET_OFFSET + 15]) == pytest.approx(
        abs(g_soft_only[10, ONSET_OFFSET + 15]), rel=1e-6
    )

    # D. Complete BCE calibration: at Bayes-optimal logit = log(y / (1 - y)) on sub-frame ramp y=0.6, gradient is exact 0.0!
    y_ramp = float(tgt_np[9, ONSET_OFFSET + 15])
    assert 0.5 < y_ramp < 0.7
    cal_logits = logits.at[9, ONSET_OFFSET + 15].set(math.log(y_ramp / (1.0 - y_ramp)))
    g_cal = jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_j, loss_options=opts_capped).onset)(
        cal_logits
    )
    assert float(g_cal[9, ONSET_OFFSET + 15]) == pytest.approx(0.0, abs=1e-6)

    # E. Same-key re-strike trap: loud note (vel=100) active frames 2..10 on key 15, soft re-strike (vel=35) at frame 10
    #    while key 50 strikes loud (vel=100) at frame 10 -> pre-attack frames 8,9 on key 15 hold vel=100/127,
    #    yet attack-only contrast propagation still boosts frames 8..12 on key 15!
    tgt_restrike = jnp.asarray(
        build_factored_targets(
            [
                NoteEvent(onset_sec=2 * dt, offset_sec=10 * dt, key=15, velocity=100.0 / 127.0),
                NoteEvent(onset_sec=10 * dt, offset_sec=18 * dt, key=15, velocity=35.0 / 127.0),
                NoteEvent(onset_sec=10 * dt, offset_sec=18 * dt, key=50, velocity=100.0 / 127.0),
            ],
            num_frames=T,
            duration_per_frame=dt,
        )
    )
    assert float(tgt_restrike[8, VELOCITY_OFFSET + 15]) == pytest.approx(100.0 / 127.0, abs=1e-5)
    assert float(tgt_restrike[9, VELOCITY_OFFSET + 15]) == pytest.approx(100.0 / 127.0, abs=1e-5)
    g_rs_base = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_restrike, loss_options=opts_no_v).onset)(logits)
    )
    g_rs_v = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_restrike, loss_options=opts_with_v).onset)(logits)
    )
    np.testing.assert_allclose(
        g_rs_v[8:13, ONSET_OFFSET + 15],
        (1.0 + boost) * g_rs_base[8:13, ONSET_OFFSET + 15],
        rtol=1e-5,
        atol=1e-7,
    )

    # Close same-key re-strikes: verify nearest-attack shoulder ownership for 1-frame and 3-frame gaps
    # in BOTH directions (soft->loud and loud->soft), plus fractional-frame 0.04 tail support and half-up rounding!
    #
    # (i) 3-frame gap soft (t=9) -> loud (t=12) on key 15 (with loud companion at t=10 on key 50):
    #     frames 7,8,9,10 belong to soft attack at 9 -> (1 + boost)x; frames 11,12,13,14 belong to loud attack at 12 -> 1.0x!
    tgt_gap3_sl = jnp.asarray(
        build_factored_targets(
            [
                NoteEvent(onset_sec=9 * dt, offset_sec=11 * dt, key=15, velocity=35.0 / 127.0),
                NoteEvent(onset_sec=12 * dt, offset_sec=18 * dt, key=15, velocity=100.0 / 127.0),
                NoteEvent(onset_sec=10 * dt, offset_sec=18 * dt, key=50, velocity=100.0 / 127.0),
            ],
            num_frames=T,
            duration_per_frame=dt,
        )
    )
    assert float(tgt_gap3_sl[10, ONSET_OFFSET + 15]) > 0.1 and float(tgt_gap3_sl[11, ONSET_OFFSET + 15]) > 0.1
    g_g3_sl_base = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_gap3_sl, loss_options=opts_no_v).onset)(logits)
    )
    g_g3_sl_v = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_gap3_sl, loss_options=opts_with_v).onset)(logits)
    )
    np.testing.assert_allclose(
        g_g3_sl_v[7:11, ONSET_OFFSET + 15],
        (1.0 + boost) * g_g3_sl_base[7:11, ONSET_OFFSET + 15],
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        g_g3_sl_v[11:15, ONSET_OFFSET + 15],
        g_g3_sl_base[11:15, ONSET_OFFSET + 15],
        rtol=1e-6,
    )

    # (ii) 3-frame gap loud (t=9) -> soft (t=12) on key 15:
    #      frames 7,8,9,10 belong to loud attack at 9 -> 1.0x; frames 11,12,13,14 belong to soft attack at 12 -> (1 + boost)x!
    tgt_gap3_ls = jnp.asarray(
        build_factored_targets(
            [
                NoteEvent(onset_sec=9 * dt, offset_sec=11 * dt, key=15, velocity=100.0 / 127.0),
                NoteEvent(onset_sec=12 * dt, offset_sec=18 * dt, key=15, velocity=35.0 / 127.0),
                NoteEvent(onset_sec=10 * dt, offset_sec=18 * dt, key=50, velocity=100.0 / 127.0),
            ],
            num_frames=T,
            duration_per_frame=dt,
        )
    )
    g_g3_ls_base = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_gap3_ls, loss_options=opts_no_v).onset)(logits)
    )
    g_g3_ls_v = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_gap3_ls, loss_options=opts_with_v).onset)(logits)
    )
    np.testing.assert_allclose(
        g_g3_ls_v[7:11, ONSET_OFFSET + 15],
        g_g3_ls_base[7:11, ONSET_OFFSET + 15],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        g_g3_ls_v[11:15, ONSET_OFFSET + 15],
        (1.0 + boost) * g_g3_ls_base[11:15, ONSET_OFFSET + 15],
        rtol=1e-5,
    )

    # (iii) 1-frame gap soft (t=9) -> loud (t=10) on key 15:
    #       frames 7,8,9 belong to soft attack at 9 -> (1 + boost)x; frames 10,11,12 belong to loud attack at 10 -> 1.0x!
    tgt_gap1_sl = jnp.asarray(
        build_factored_targets(
            [
                NoteEvent(onset_sec=9 * dt, offset_sec=10 * dt, key=15, velocity=35.0 / 127.0),
                NoteEvent(onset_sec=10 * dt, offset_sec=18 * dt, key=15, velocity=100.0 / 127.0),
            ],
            num_frames=T,
            duration_per_frame=dt,
        )
    )
    g_g1_sl_base = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_gap1_sl, loss_options=opts_no_v).onset)(logits)
    )
    g_g1_sl_v = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_gap1_sl, loss_options=opts_with_v).onset)(logits)
    )
    np.testing.assert_allclose(
        g_g1_sl_v[7:10, ONSET_OFFSET + 15],
        (1.0 + boost) * g_g1_sl_base[7:10, ONSET_OFFSET + 15],
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        g_g1_sl_v[10:13, ONSET_OFFSET + 15],
        g_g1_sl_base[10:13, ONSET_OFFSET + 15],
        rtol=1e-6,
    )

    # (iv) 1-frame gap loud (t=9) -> soft (t=10) on key 15:
    #      frames 7,8,9 belong to loud attack at 9 -> 1.0x; frames 10,11,12 belong to soft attack at 10 -> (1 + boost)x!
    tgt_gap1_ls = jnp.asarray(
        build_factored_targets(
            [
                NoteEvent(onset_sec=9 * dt, offset_sec=10 * dt, key=15, velocity=100.0 / 127.0),
                NoteEvent(onset_sec=10 * dt, offset_sec=18 * dt, key=15, velocity=35.0 / 127.0),
            ],
            num_frames=T,
            duration_per_frame=dt,
        )
    )
    g_g1_ls_base = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_gap1_ls, loss_options=opts_no_v).onset)(logits)
    )
    g_g1_ls_v = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_gap1_ls, loss_options=opts_with_v).onset)(logits)
    )
    np.testing.assert_allclose(
        g_g1_ls_v[7:10, ONSET_OFFSET + 15],
        g_g1_ls_base[7:10, ONSET_OFFSET + 15],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        g_g1_ls_v[10:13, ONSET_OFFSET + 15],
        (1.0 + boost) * g_g1_ls_base[10:13, ONSET_OFFSET + 15],
        rtol=1e-5,
    )

    # (v) Fractional-frame onset at 10.4 frames (tgt_onset[8] == 0.04 <= 0.055) + half-up rounding (64.5/127 -> 65 -> 0 bonus):
    tgt_frac = jnp.asarray(
        build_factored_targets(
            [
                NoteEvent(onset_sec=10.4 * dt, offset_sec=16 * dt, key=15, velocity=35.0 / 127.0),
                NoteEvent(onset_sec=10 * dt, offset_sec=16 * dt, key=50, velocity=100.0 / 127.0),
                # Half-up tie 64.5 / 127.0 rounds UP to MIDI 65 (matching labels.py:235), so soft_gate == 0.0!
                NoteEvent(onset_sec=10 * dt, offset_sec=16 * dt, key=25, velocity=64.5 / 127.0),
            ],
            num_frames=T,
            duration_per_frame=dt,
        )
    )
    assert float(tgt_frac[8, ONSET_OFFSET + 15]) == pytest.approx(0.04, abs=1e-5)
    g_frac_base = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_frac, loss_options=opts_no_v).onset)(logits)
    )
    g_frac_v = np.asarray(
        jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_frac, loss_options=opts_with_v).onset)(logits)
    )
    # All positive triangle frames 8..12 (including the 0.04 fractional tail at frame 8!) get (1 + boost)x
    np.testing.assert_allclose(
        g_frac_v[8:13, ONSET_OFFSET + 15],
        (1.0 + boost) * g_frac_base[8:13, ONSET_OFFSET + 15],
        rtol=1e-5,
    )
    # Half-up rounded 64.5 -> 65 on key 25 receives exact 0 bonus (1.0x)
    np.testing.assert_allclose(
        g_frac_v[:, ONSET_OFFSET + 25],
        g_frac_base[:, ONSET_OFFSET + 25],
        rtol=1e-6,
    )

    # F. Batched (B, T, 88) vs unbatched (T, 88) parity + zero cross-batch bleed under jax.jit + jax.value_and_grad
    tgt_with_pedal = jnp.asarray(
        build_factored_targets(
            [
                NoteEvent(onset_sec=10 * dt, offset_sec=18 * dt, key=15, velocity=35.0 / 127.0),
                NoteEvent(onset_sec=5 * dt, offset_sec=18 * dt, key=50, velocity=100.0 / 127.0),
            ],
            num_frames=T,
            duration_per_frame=dt,
            pedals=[PedalEvent(onset_sec=4 * dt, offset_sec=16 * dt)],
            has_pedal=True,
        )
    )
    tgt_solo_soft = jnp.asarray(
        build_factored_targets(
            [NoteEvent(onset_sec=10 * dt, offset_sec=18 * dt, key=15, velocity=35.0 / 127.0)],
            num_frames=T,
            duration_per_frame=dt,
            has_pedal=True,
        )
    )
    tgt_empty = jnp.zeros((T, PACKED_TARGET_DIM), dtype=jnp.float32).at[:, PEDAL_MASK_INDEX].set(1.0)
    batched_targets = jnp.stack([tgt_with_pedal, tgt_solo_soft, tgt_empty], axis=0)
    batched_logits = jnp.asarray(rng.normal(size=(3, T, PACKED_HEAD_DIM)).astype(np.float32))

    opts_both = LossOptions(
        held_key_onset_weight=2.5,
        soft_onset_boost=1.0,
        pedal_edge_weight=2.5,
        pedal_frame_edge_boost=2.0,
        masked_soft_onset_boost=1.5,
        masked_soft_onset_max_weight=3.0,
    )
    # Test full total loss + grads under jax.jit + jax.value_and_grad
    jit_total_vg = jax.jit(
        jax.value_and_grad(
            lambda l, y: compute_transcription_loss(
                l, y, weights=DEFAULT_TRAIN_LOSS_WEIGHTS, loss_options=opts_both
            )
        )
    )
    total_b, total_grad_b = jit_total_vg(batched_logits, batched_targets)
    assert jnp.isfinite(total_b) and bool(jnp.all(jnp.isfinite(total_grad_b)))

    # On BCE heads (onset, offset, frame, pedal), batched (B, T, ...) matches exact mean of unbatched (T, ...)
    bce_weights = {**DEFAULT_TRAIN_LOSS_WEIGHTS, "velocity": 0.0}
    jit_bce_vg = jax.jit(
        jax.value_and_grad(
            lambda l, y: compute_transcription_loss(
                l, y, weights=bce_weights, loss_options=opts_both
            )
        )
    )
    loss_batched, grad_batched = jit_bce_vg(batched_logits, batched_targets)
    indiv = [jit_bce_vg(batched_logits[b], batched_targets[b]) for b in range(3)]
    expected_mean_loss = float(np.mean([float(v) for v, _ in indiv]))
    assert float(loss_batched) == pytest.approx(expected_mean_loss, rel=1e-5, abs=1e-6)
    for b in range(3):
        np.testing.assert_allclose(
            np.asarray(grad_batched[b]),
            np.asarray(indiv[b][1]) / 3.0,
            rtol=1e-5,
            atol=1e-6,
        )


def test_train_cli_arms_pv_flags_and_vmap_620ch_mixed_pedal_jit():
    """CLI flags parse/validate cleanly and jit(value_and_grad(mean(vmap(...)))) handles mixed pedal validity & 620-ch targets."""
    defaults = train_module.parse_args([])
    assert defaults.pedal_frame_edge_boost == 0.0
    assert defaults.masked_soft_onset_boost == 0.0
    assert defaults.masked_soft_onset_max_weight == pytest.approx(3.0)

    parsed = train_module.parse_args(
        [
            "--pedal-frame-edge-boost",
            "2.0",
            "--masked-soft-onset-boost",
            "1.5",
            "--masked-soft-onset-max-weight",
            "3.5",
        ]
    )
    assert parsed.pedal_frame_edge_boost == pytest.approx(2.0)
    assert parsed.masked_soft_onset_boost == pytest.approx(1.5)
    assert parsed.masked_soft_onset_max_weight == pytest.approx(3.5)

    for bad_argv in (
        ["--pedal-frame-edge-boost", "-0.1"],
        ["--pedal-frame-edge-boost", "nan"],
        ["--pedal-frame-edge-boost", "inf"],
        ["--pedal-frame-edge-boost", "2e6"],
        ["--masked-soft-onset-boost", "-0.1"],
        ["--masked-soft-onset-boost", "nan"],
        ["--masked-soft-onset-boost", "inf"],
        ["--masked-soft-onset-boost", "2e6"],
        ["--masked-soft-onset-max-weight", "0.99"],
        ["--masked-soft-onset-max-weight", "0.0"],
        ["--masked-soft-onset-max-weight", "-1.0"],
        ["--masked-soft-onset-max-weight", "nan"],
        ["--masked-soft-onset-max-weight", "inf"],
    ):
        with pytest.raises(SystemExit):
            train_module.parse_args(bad_argv)

    # Training-loop path: jax.jit(jax.value_and_grad(mean(jax.vmap(...)))) over 7-head 620-ch targets
    # with mixed pedal validity (annotated, partially annotated, and unannotated windows)
    rng = np.random.default_rng(2070)
    T = 20
    dt = 0.02
    w0_444 = build_factored_targets(
        [
            NoteEvent(onset_sec=8 * dt, offset_sec=16 * dt, key=20, velocity=35.0 / 127.0),
            NoteEvent(onset_sec=9 * dt, offset_sec=16 * dt, key=55, velocity=105.0 / 127.0),
        ],
        num_frames=T,
        duration_per_frame=dt,
        pedals=[PedalEvent(onset_sec=6 * dt, offset_sec=15 * dt)],
        has_pedal=True,
    )
    w1_444 = build_factored_targets(
        [NoteEvent(onset_sec=10 * dt, offset_sec=15 * dt, key=32, velocity=40.0 / 127.0)],
        num_frames=T,
        duration_per_frame=dt,
        pedals=[PedalEvent(onset_sec=4 * dt, offset_sec=12 * dt)],
        has_pedal=True,
    )
    w1_444[14:, PEDAL_MASK_INDEX] = 0.0  # partial pedal validity
    w2_444 = build_factored_targets(
        [NoteEvent(onset_sec=6 * dt, offset_sec=14 * dt, key=40, velocity=90.0 / 127.0)],
        num_frames=T,
        duration_per_frame=dt,
        has_pedal=False,  # completely unannotated pedal window
    )

    batch_620 = np.zeros((3, T, PACKED_TARGET_WITH_KEY_RELEASE_DIM), dtype=np.float32)
    for b, w444 in enumerate((w0_444, w1_444, w2_444)):
        batch_620[b, :, :PACKED_TARGET_DIM] = w444
        batch_620[b, :, PACKED_TARGET_DIM : PACKED_TARGET_DIM + NUM_PIANO_KEYS] = w444[:, OFFSET_SLICE]
        batch_620[b, :, PACKED_TARGET_DIM + NUM_PIANO_KEYS :] = w444[:, FRAME_SLICE]
    targets_620 = jnp.asarray(batch_620)

    logits_7 = TranscriptionHeads(
        onset=jnp.asarray(rng.normal(size=(3, T, NUM_PIANO_KEYS)).astype(np.float32)),
        offset=jnp.asarray(rng.normal(size=(3, T, NUM_PIANO_KEYS)).astype(np.float32)),
        frame=jnp.asarray(rng.normal(size=(3, T, NUM_PIANO_KEYS)).astype(np.float32)),
        velocity=jnp.asarray(rng.normal(size=(3, T, NUM_PIANO_KEYS)).astype(np.float32)),
        pedal=jnp.asarray(rng.normal(size=(3, T, NUM_PEDAL_CHANNELS)).astype(np.float32)),
        key_offset=jnp.asarray(rng.normal(size=(3, T, NUM_PIANO_KEYS)).astype(np.float32)),
        key_frame=jnp.asarray(rng.normal(size=(3, T, NUM_PIANO_KEYS)).astype(np.float32)),
    )
    opts_pv = LossOptions(
        **{
            **DEFAULT_TRAIN_LOSS_OPTIONS.__dict__,
            "pedal_frame_edge_boost": 2.0,
            "masked_soft_onset_boost": 1.5,
            "masked_soft_onset_max_weight": 3.0,
        }
    )

    def _per_sample(lg, y):
        return compute_transcription_loss(
            lg, y, weights=DEFAULT_TRAIN_LOSS_WEIGHTS, loss_options=opts_pv
        )

    jit_vmap_vg = jax.jit(
        jax.value_and_grad(lambda lg, y: jnp.mean(jax.vmap(_per_sample)(lg, y)))
    )
    vmap_loss, vmap_grads = jit_vmap_vg(logits_7, targets_620)
    assert jnp.isfinite(vmap_loss)
    for head in ("onset", "offset", "frame", "velocity", "pedal", "key_offset", "key_frame"):
        g_h = getattr(vmap_grads, head)
        assert bool(jnp.all(jnp.isfinite(g_h)))

    # Match per-window individual value_and_grad exactly and verify zero pedal grad where pedal_mask==0
    indiv_vg = [
        jax.value_and_grad(_per_sample)(
            jax.tree_util.tree_map(lambda x, idx=b: x[idx], logits_7),
            targets_620[b],
        )
        for b in range(3)
    ]
    assert float(vmap_loss) == pytest.approx(
        float(np.mean([float(lv) for lv, _ in indiv_vg])), rel=1e-5, abs=1e-6
    )
    assert bool(jnp.all(vmap_grads.pedal[1, 14:, :] == 0.0))
    assert bool(jnp.all(vmap_grads.pedal[2, :, :] == 0.0))
    for b in range(3):
        for head in ("onset", "offset", "frame", "velocity", "pedal", "key_offset", "key_frame"):
            np.testing.assert_allclose(
                np.asarray(getattr(vmap_grads, head)[b]),
                np.asarray(getattr(indiv_vg[b][1], head)) / 3.0,
                rtol=1e-5,
                atol=1e-6,
            )
