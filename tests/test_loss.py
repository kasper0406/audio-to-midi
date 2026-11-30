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
    LEGACY_PACKED_TARGET_DIM,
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
)
from losses import (
    DEFAULT_FRAME_PRIOR,
    DEFAULT_LOSS_WEIGHTS,
    DEFAULT_OFFSET_PRIOR,
    DEFAULT_ONSET_PRIOR,
    DEFAULT_PEDAL_FRAME_PRIOR,
    DEFAULT_PEDAL_OFFSET_PRIOR,
    DEFAULT_PEDAL_ONSET_PRIOR,
    LOSS_HEAD_NAMES,
    compute_factored_loss_breakdown,
    compute_transcription_loss,
    estimate_class_prior,
    prior_to_bias,
    unpack_packed_targets,
    validate_loss_weights,
)
from model import Decoder, OutputSequenceGenerator, TranscriptionHeads, model_config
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
    dec_default = Decoder(dim=16, key=jax.random.PRNGKey(0))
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

    # Zero input passes through LayerNorm -> 0 -> logits == bias -> probs == priors
    logits, probs = dec_default(jnp.zeros((5, 16), dtype=jnp.float32))
    assert logits.onset.shape == (5, NUM_PIANO_KEYS)
    assert logits.offset.shape == (5, NUM_PIANO_KEYS)
    assert logits.frame.shape == (5, NUM_PIANO_KEYS)
    assert logits.velocity.shape == (5, NUM_PIANO_KEYS)
    assert logits.pedal.shape == (5, NUM_PEDAL_CHANNELS)
    assert jnp.allclose(probs.frame, DEFAULT_FRAME_PRIOR, atol=1e-5)
    assert jnp.allclose(probs.onset, DEFAULT_ONSET_PRIOR, atol=1e-5)
    assert jnp.allclose(probs.velocity, 0.5, atol=1e-5)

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
    rope = precompute_frequencies(cfg["attention_size"], 64)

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
    rope = precompute_frequencies(cfg["attention_size"], 64)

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
        model,
        base_learning_rate=1e-3,
        layer_lr_decay=1.0,
        weight_decay=0.0,
        warmup_steps=0,
        num_steps=100,
    )
    opt_state = tx.init(params)

    small_grads = jax.tree_util.tree_map(lambda p: jnp.full_like(p, 1e-4), params)
    updates, _ = tx.update(small_grads, opt_state, params)
    decoder_bias_step = float(jnp.mean(jnp.abs(updates.decoder.frame_head.bias)))
    conv_step = float(jnp.mean(jnp.abs(updates.layers[0].layers[0].conv.weight)))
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
    rope = precompute_frequencies(cfg["attention_size"], 64)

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
    assert defaults.onset_weight == pytest.approx(1.0)
    assert defaults.offset_weight == pytest.approx(1.0)
    assert defaults.frame_weight == pytest.approx(1.0)
    assert defaults.velocity_weight == pytest.approx(1.0)
    assert defaults.pedal_weight == pytest.approx(1.0)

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
    rope = precompute_frequencies(cfg["attention_size"], 64)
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

    # Confirm train() passes resolved loss_weights into compute_testset_loss and ranks via evolve_model_ensemble
    seen_evolve_scores = []

    def capture_evolve(m, scores, k):
        seen_evolve_scores.append(np.asarray(scores, dtype=np.float32).copy())
        return m

    monkeypatch.setattr(train_module, "evolve_model_ensemble", capture_evolve)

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
    assert len(seen_evolve_scores) == 1
    assert float(seen_evolve_scores[0][0]) < float(seen_evolve_scores[0][1])


def test_attack_vs_frame_velocity_masking_and_legacy_355_356_compat():
    """Verify exact 0.0 sustain-tail velocity gradient in 'attack' mode, full active gradient in 'frame' mode, and 355/356 compat."""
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
    b_attack = compute_factored_loss_breakdown(logits, t444, velocity_mask_mode="attack")
    assert float(b_attack.velocity) == pytest.approx(0.0, abs=1e-6)
    grads_attack = jax.grad(
        lambda l: compute_transcription_loss(l, t444, velocity_mask_mode="attack")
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
    b_attack_err = compute_factored_loss_breakdown(logits_err, t444, velocity_mask_mode="attack")
    assert float(b_attack_err.velocity) == pytest.approx(0.16, abs=1e-6)
    grads_attack_err = jax.grad(
        lambda l: compute_transcription_loss(l, t444, velocity_mask_mode="attack")
    )(logits_err)
    assert abs(float(grads_attack_err.velocity[2, 15])) > 0.1
    assert jnp.all(grads_attack_err.velocity[3:6, 15] == 0.0)

    # 2. 'frame' mode: sustain-tail frames DO contribute loss and non-zero gradient!
    b_frame = compute_factored_loss_breakdown(logits, t444, velocity_mask_mode="frame")
    assert float(b_frame.velocity) > 0.1
    grads_frame = jax.grad(
        lambda l: compute_transcription_loss(l, t444, velocity_mask_mode="frame")
    )(logits)
    assert jnp.all(grads_frame.velocity[3:6, 15] != 0.0)
    assert jnp.all(grads_frame.velocity[:2, :] == 0.0)

    # 3. Backward compatibility: legacy 355-dim and 356-dim targets unpack cleanly and fall back to frame > 0.5
    t356 = t444[:, :LEGACY_PACKED_TARGET_DIM]
    t355 = t444[:, :PACKED_HEAD_DIM]
    assert t356.shape == (8, 356)
    assert t355.shape == (8, 355)

    for legacy_tgt in (t355, t356):
        _, _, f_u, _, _, pm_u, vm_u = unpack_packed_targets(legacy_tgt)
        assert pm_u.shape == (8, 1)
        assert vm_u.shape == (8, NUM_PIANO_KEYS)
        assert jnp.array_equal(vm_u, (f_u > 0.5).astype(jnp.float32))
        b_leg = compute_factored_loss_breakdown(logits, legacy_tgt, velocity_mask_mode="attack")
        assert float(b_leg.velocity) == pytest.approx(float(b_frame.velocity), abs=1e-6)

    # 4. Invalid velocity_mask_mode raises ValueError
    with pytest.raises(ValueError):
        compute_factored_loss_breakdown(logits, t444, velocity_mask_mode="invalid")
    with pytest.raises(ValueError):
        compute_transcription_loss(logits, t444, velocity_mask_mode="onset")
    with pytest.raises(ValueError):
        unpack_packed_targets(jnp.zeros((8, 300), dtype=jnp.float32))


def test_train_cli_phase1_presets_velocity_mode_label_smoothing_and_lr_min_ratio():
    # Defaults
    defaults = train_module.parse_args([])
    assert defaults.aug_preset == "mild"
    assert defaults.velocity_mask_mode == "attack"
    assert defaults.label_smoothing is None
    assert defaults.lr_min_ratio == pytest.approx(0.05)

    # Clean preset: all probabilities 0.0 and label_smoothing_alpha == 0.0
    clean_ts = train_module.build_transform_settings("clean")
    assert clean_ts.pan_probability == 0.0
    assert clean_ts.channel_switch_probability == 0.0
    assert clean_ts.random_erasing_probability == 0.0
    assert clean_ts.mixup_probability == 0.0
    assert clean_ts.gain_probability == 0.0
    assert clean_ts.noise_probability == 0.0
    assert clean_ts.label_smoothing_alpha == 0.0
    assert clean_ts.tuning_jitter_probability == 0.0
    assert clean_ts.reverb_probability == 0.0
    assert clean_ts.eq_probability == 0.0

    # Mild preset (default): zero mixup/erasing/channel_switch/label_smoothing, mild audio ranges
    mild_ts = train_module.build_transform_settings("mild")
    assert mild_ts.mixup_probability == 0.0
    assert mild_ts.random_erasing_probability == 0.0
    assert mild_ts.label_smoothing_alpha == 0.0
    assert mild_ts.channel_switch_probability == 0.0
    assert mild_ts.pan_probability == pytest.approx(0.15)
    assert mild_ts.gain_probability == pytest.approx(0.4)
    assert mild_ts.noise_probability == pytest.approx(0.25)
    assert mild_ts.tuning_jitter_probability == pytest.approx(0.2)
    assert mild_ts.reverb_probability == pytest.approx(0.2)
    assert mild_ts.eq_probability == pytest.approx(0.25)
    assert mild_ts.gain_max_db == pytest.approx(3.0)
    assert mild_ts.eq_max_db == pytest.approx(3.0)
    assert mild_ts.reverb_min_wet == pytest.approx(0.10)
    assert mild_ts.reverb_max_wet == pytest.approx(0.35)
    assert mild_ts.reverb_max_rt60 == pytest.approx(0.60)

    # Legacy preset: previous probabilities + wide ranges
    legacy_ts = train_module.build_transform_settings("legacy")
    assert legacy_ts.pan_probability == pytest.approx(0.8)
    assert legacy_ts.channel_switch_probability == pytest.approx(0.5)
    assert legacy_ts.random_erasing_probability == pytest.approx(0.2)
    assert legacy_ts.mixup_probability == pytest.approx(0.6)
    assert legacy_ts.gain_probability == pytest.approx(0.8)
    assert legacy_ts.noise_probability == pytest.approx(0.8)
    assert legacy_ts.label_smoothing_alpha == pytest.approx(0.005)
    assert legacy_ts.tuning_jitter_probability == pytest.approx(0.5)
    assert legacy_ts.reverb_probability == pytest.approx(0.5)
    assert legacy_ts.eq_probability == pytest.approx(0.5)
    assert legacy_ts.gain_max_db == pytest.approx(6.0)
    assert legacy_ts.eq_max_db == pytest.approx(9.0)
    assert legacy_ts.reverb_max_wet == pytest.approx(0.70)
    assert legacy_ts.reverb_max_rt60 == pytest.approx(1.20)

    # Explicit --label-smoothing override (including upper boundary 0.25)
    overridden = train_module.build_transform_settings("mild", label_smoothing=0.01)
    assert overridden.label_smoothing_alpha == pytest.approx(0.01)
    at_max = train_module.build_transform_settings("mild", label_smoothing=0.25)
    assert at_max.label_smoothing_alpha == pytest.approx(0.25)
    legacy_zero = train_module.build_transform_settings("legacy", label_smoothing=0.0)
    assert legacy_zero.label_smoothing_alpha == 0.0
    for bad_ls in (-0.01, 0.25001, 0.49999, 0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            train_module.build_transform_settings("mild", label_smoothing=bad_ls)

    # CLI flags parse cleanly
    parsed = train_module.parse_args([
        "--aug-preset", "clean",
        "--velocity-mask-mode", "frame",
        "--label-smoothing", "0.02",
        "--lr-min-ratio", "0.10",
    ])
    assert parsed.aug_preset == "clean"
    assert parsed.velocity_mask_mode == "frame"
    assert parsed.label_smoothing == pytest.approx(0.02)
    assert parsed.lr_min_ratio == pytest.approx(0.10)

    # Invalid CLI arguments rejected
    for bad_argv in (
        ["--aug-preset", "extreme"],
        ["--velocity-mask-mode", "sustain"],
        ["--label-smoothing", "-0.01"],
        ["--label-smoothing", "0.25001"],
        ["--label-smoothing", "0.49999"],
        ["--label-smoothing", "0.5"],
        ["--label-smoothing", "nan"],
        ["--lr-min-ratio", "-0.01"],
        ["--lr-min-ratio", "1.01"],
        ["--lr-min-ratio", "nan"],
        ["--lr-min-ratio", "inf"],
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


def test_train_make_loss_fn_and_testset_thread_velocity_mask_mode(monkeypatch):
    """make_loss_fn and compute_testset_loss respect velocity_mask_mode ('attack' vs 'frame')."""
    class VelOnlyModel(eqx.Module):
        vel_logits: jax.Array

        def __call__(self, audio, state, rope_freqs, key=None, enable_dropout=False):
            t = 6
            zeros = jnp.zeros((t, NUM_PIANO_KEYS), dtype=audio.dtype)
            zeros_p = jnp.zeros((t, NUM_PEDAL_CHANNELS), dtype=audio.dtype)
            vel = self.vel_logits.astype(audio.dtype)
            logits = TranscriptionHeads(onset=zeros, offset=zeros, frame=zeros, velocity=vel, pedal=zeros_p)
            probs = TranscriptionHeads(
                onset=jax.nn.sigmoid(zeros),
                offset=jax.nn.sigmoid(zeros),
                frame=jax.nn.sigmoid(zeros),
                velocity=jax.nn.sigmoid(vel),
                pedal=jax.nn.sigmoid(zeros_p),
            )
            return (logits, probs), state

    # Zero error at attack frame 1 (vel=0.9), large error at sustain frames 2..5 (vel=0.9 vs pred 0.5)
    vel_init = jnp.zeros((6, NUM_PIANO_KEYS), dtype=jnp.float32).at[1, 10].set(math.log(0.9 / 0.1))
    model = VelOnlyModel(vel_logits=vel_init)
    state = jnp.zeros((), dtype=jnp.float32)
    rope = precompute_frequencies(8, 32)

    audio = jnp.zeros((1, 2, 16), dtype=jnp.float32)
    targets = jnp.zeros((1, 6, PACKED_TARGET_DIM), dtype=jnp.float32)
    targets = targets.at[:, 1:5, FRAME_OFFSET + 10].set(1.0)
    targets = targets.at[:, 1:5, VELOCITY_OFFSET + 10].set(0.9)
    targets = targets.at[:, 1, VELOCITY_MASK_OFFSET + 10].set(1.0)

    vel_only_weights = {"onset": 0.0, "offset": 0.0, "frame": 0.0, "velocity": 1.0, "pedal": 0.0}
    attack_fn = train_module.make_loss_fn(vel_only_weights, velocity_mask_mode="attack")
    frame_fn = train_module.make_loss_fn(vel_only_weights, velocity_mask_mode="frame")

    (loss_atk, (_, heads_atk)), grads_atk = attack_fn(
        model,
        jnp.array(state, copy=True),
        jnp.array(audio, copy=True),
        jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), rope),
        jnp.array(targets, copy=True),
        jax.random.PRNGKey(0),
    )
    (loss_frm, (_, heads_frm)), grads_frm = frame_fn(
        model,
        jnp.array(state, copy=True),
        jnp.array(audio, copy=True),
        jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), rope),
        jnp.array(targets, copy=True),
        jax.random.PRNGKey(0),
    )
    assert float(loss_atk) < 1e-4
    assert float(heads_atk["velocity"]) < 1e-4
    assert jnp.all(grads_atk.vel_logits[2:5, 10] == 0.0)
    assert float(loss_frm) > 0.1
    assert float(heads_frm["velocity"]) > 0.1
    assert jnp.all(grads_frm.vel_logits[2:5, 10] != 0.0)

    # Also verify compute_testset_loss threads velocity_mask_mode
    model_ens = eqx.filter_vmap(lambda v: VelOnlyModel(vel_logits=v))(vel_init[None, ...])
    state_ens = jnp.zeros((1,), dtype=jnp.float32)
    dummy_detail = infer.DetailedEventLoss(0, 0.0, 0.0, 0, 1.0, None)
    monkeypatch.setattr(train_module, "detailed_event_loss", lambda *a, **kw: dummy_detail)
    monkeypatch.setattr(
        train_module,
        "load_test_set",
        lambda *a, **kw: [("s1", np.array(audio), np.array(targets))],
    )
    res_atk = train_module.compute_testset_loss(
        model_ens, state_ens, rope, Path("/fake"), 6, jax.random.PRNGKey(0),
        sharding=None, loss_weights=vel_only_weights, velocity_mask_mode="attack",
    )
    res_frm = train_module.compute_testset_loss(
        model_ens, state_ens, rope, Path("/fake"), 6, jax.random.PRNGKey(0),
        sharding=None, loss_weights=vel_only_weights, velocity_mask_mode="frame",
    )
    assert float(res_atk["loss"][0]) < 1e-4
    assert float(res_frm["loss"][0]) > 0.1
