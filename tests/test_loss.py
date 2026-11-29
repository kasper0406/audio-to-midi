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
from losses import (
    DEFAULT_FRAME_PRIOR,
    compute_transcription_loss,
    estimate_class_prior,
    prior_to_bias,
)
from model import Decoder, OutputSequenceGenerator, model_config
from rope import precompute_frequencies


def _small_model_config(**overrides):
    cfg = dict(model_config)
    cfg.update(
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
    expected_b0 = prior_to_bias(DEFAULT_FRAME_PRIOR)
    assert jnp.allclose(dec_default.decoder_pooling.bias, expected_b0, atol=1e-5)

    # Zero input passes through LayerNorm -> 0 -> logits == bias -> probs == prior
    logits, probs = dec_default(jnp.zeros((5, 16), dtype=jnp.float32))
    assert logits.shape == (5, 90)
    assert probs.shape == (5, 90)
    assert jnp.allclose(logits, expected_b0, atol=1e-5)
    assert jnp.allclose(probs, DEFAULT_FRAME_PRIOR, atol=1e-5)

    # Custom data-measured prior flows through model_config
    custom_prior = 0.08
    cfg = _small_model_config(output_frame_prior=custom_prior)
    model, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(1))
    assert jnp.allclose(model.decoder.decoder_pooling.bias, prior_to_bias(custom_prior), atol=1e-5)


def test_loss_values_on_toy_inputs_and_no_pos_weight():
    # Zero logits -> exact log(2) regardless of target being 0 or 1 (unweighted!)
    zero_logits = jnp.zeros((4, 10), dtype=jnp.float32)
    loss_all_neg = float(compute_transcription_loss(zero_logits, jnp.zeros((4, 10))))
    loss_all_pos = float(compute_transcription_loss(zero_logits, jnp.ones((4, 10))))
    assert loss_all_neg == pytest.approx(math.log(2.0), abs=1e-6)
    assert loss_all_pos == pytest.approx(math.log(2.0), abs=1e-6)

    # At prior logit b0 = -log((1-pi)/pi), loss equals binary entropy H(pi) << log(2)
    pi = 0.04
    b0 = prior_to_bias(pi)
    targets = jnp.zeros((10, 100), dtype=jnp.float32).at[:, :4].set(1.0)
    prior_logits = jnp.full_like(targets, b0)
    expected_entropy = -(pi * math.log(pi) + (1.0 - pi) * math.log(1.0 - pi))
    loss_prior = float(compute_transcription_loss(prior_logits, targets))
    assert loss_prior == pytest.approx(expected_entropy, abs=1e-5)
    assert loss_prior < 0.20  # vs ~0.693 at zero bias


def test_loss_is_mean_normalized_and_window_length_invariant():
    key = jax.random.PRNGKey(2)
    logits = jax.random.normal(key, (16, 90), dtype=jnp.float32)
    targets = (jax.random.uniform(jax.random.PRNGKey(3), (16, 90)) < 0.04).astype(jnp.float32)

    loss_1x = float(compute_transcription_loss(logits, targets))
    loss_2x = float(compute_transcription_loss(jnp.concatenate([logits, logits], axis=0), jnp.concatenate([targets, targets], axis=0)))
    loss_4x = float(compute_transcription_loss(jnp.tile(logits, (4, 1)), jnp.tile(targets, (4, 1))))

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
    targets = jnp.zeros((1, 10, 90), dtype=jnp.float32).at[:, 2:5, 12].set(1.0)

    # 1. Training loss helper (both fp32 matching infer.py and bf16 matching train.py forward dtype)
    (logits_fp32, _), _ = inf_single(audio[0], single_state, rope)
    train_loss_fp32 = float(train_module.compute_loss_from_output(logits_fp32, targets[0]))

    inf_bf16 = infer.change_fp_precision(inf_single, dtype=train_module.FORWARD_DTYPE)
    (logits_bf16, _), _ = inf_bf16(audio[0].astype(train_module.FORWARD_DTYPE), single_state, rope)
    train_loss_bf16 = float(train_module.compute_loss_from_output(logits_bf16.astype(jnp.float32), targets[0]))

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
    """With prior-initialized output bias and mean BCE, initial loss is near H(pi) and decreases."""
    cfg = _small_model_config()
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(60))
    rope = precompute_frequencies(cfg["attention_size"], 64)

    x = jax.random.normal(jax.random.PRNGKey(61), (2, 2, 100), dtype=jnp.float32)
    # ~4% active targets matching prior
    y = jnp.zeros((2, 10, 90), dtype=jnp.float32).at[:, 2:6, 30:39].set(1.0)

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
    assert losses[0] < 0.25, f"prior-init initial loss should be near H(0.04)≈0.168, got {losses[0]}"
    assert losses[-1] < losses[0] * 0.7, f"expected loss to decrease substantially, got {losses}"


def test_setup_optimizers_uses_standard_adam_eps_for_small_mean_loss_grads():
    """Adam eps=1e-8 prevents effective step shrinkage when mean-loss gradients are O(1e-4)."""
    cfg = _small_model_config()
    model, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(70))
    params = eqx.filter(model, eqx.is_inexact_array)

    # Constant LR after 1 warmup step, weight_decay=0 so update magnitude isolates Adam eps behavior
    tx, _ = train_module.setup_optimizers(
        model,
        base_learning_rate=1e-3,
        layer_lr_decay=1.0,
        weight_decay=0.0,
        warmup_steps=0,
        num_steps=100,
    )
    opt_state = tx.init(params)

    # Tiny uniform gradient of 1e-4: with eps=1e-3, step would shrink to ~0.09*lr;
    # with eps=1e-8, Adam normalizes g/(sqrt(g^2)+1e-8) ≈ 1.0 -> full lr step.
    small_grads = jax.tree_util.tree_map(lambda p: jnp.full_like(p, 1e-4), params)
    updates, _ = tx.update(small_grads, opt_state, params)
    decoder_bias_step = float(jnp.mean(jnp.abs(updates.decoder.decoder_pooling.bias)))
    conv_step = float(jnp.mean(jnp.abs(updates.layers[0].layers[0].conv.weight)))
    assert decoder_bias_step == pytest.approx(1e-3, rel=0.05)
    assert conv_step == pytest.approx(1e-3, rel=0.05)


def test_startup_prior_estimation_uses_dataset_sample_and_falls_back(tmp_path, monkeypatch):
    # Fallback when max_samples=0 or directory missing
    assert train_module.estimate_prior_from_dataset(tmp_path, 20, max_samples=0) == DEFAULT_FRAME_PRIOR
    assert train_module.estimate_prior_from_dataset(tmp_path / "missing", 20, max_samples=8) == DEFAULT_FRAME_PRIOR

    # Empirical estimation from dataset sample subset
    sample_targets = np.zeros((2, 10, 90), dtype=np.float32)
    sample_targets[:, :, :9] = 1.0  # 9/90 = 0.10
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
    assert est == pytest.approx(0.10, abs=1e-6)

    # Applying estimated prior updates decoder bias across ensemble
    cfg = _small_model_config()
    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)
    model_ens, _ = make_ens(jnp.stack([jax.random.PRNGKey(80)]))
    updated = train_module.apply_output_prior_bias(model_ens, est)
    assert jnp.allclose(updated.decoder.decoder_pooling.bias, prior_to_bias(0.10), atol=1e-5)
