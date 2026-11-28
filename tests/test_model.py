import sys
import types

# Allow importing model/train without the compiled Rust extension installed
if "modelutil" not in sys.modules:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import pytest

from model import LocalSelfAttention, OutputSequenceGenerator, StochasticDepthDropout, model_config
from rope import precompute_frequencies
from train import setup_optimizers


@pytest.mark.parametrize("seq_len,impulse_pos", [
    (250, 100),  # symmetric padding (3, 3)
    (250, 0),    # boundary start
    (250, 249),  # boundary end (previously dropped!)
    (251, 100),  # asymmetric padding (2, 3)
    (256, 100),  # no padding
    (4, 2),      # shorter than window_size=16
])
def test_local_self_attention_preserves_token_alignment(seq_len, impulse_pos):
    """Impulse at position t must peak at position t, not shifted by +pad_left."""
    key = jax.random.PRNGKey(0)
    lsa = LocalSelfAttention(
        context_length=16,
        input_size=8,
        output_size=8,
        num_heads=2,
        head_dim=4,
        compressed_q_size=8,
        compressed_kv_size=8,
        key=key,
    )
    rope = precompute_frequencies(4, 300)

    zeros = jnp.zeros((seq_len, 8))
    impulse = zeros.at[impulse_pos].set(10.0)

    out_zero = lsa(zeros, rope)
    out_impulse = lsa(impulse, rope)

    assert out_impulse.shape == (seq_len, 8)
    assert jnp.all(jnp.isfinite(out_impulse))

    diff = jnp.linalg.norm(out_impulse - out_zero, axis=-1)
    assert int(jnp.argmax(diff)) == impulse_pos


def _small_model_config(**overrides):
    cfg = dict(model_config)
    cfg.update(
        dims=[4, 8],
        depths=[2, 2],
        num_transformer_layers=1,
        num_transformer_heads=2,
        attention_size=8,
        compressed_attention_q_size=8,
        compressed_attention_kv_size=8,
        transformer_dropout_rate=0.0,
        sdd_rate=0.5,
    )
    cfg.update(overrides)
    return cfg


def test_stochastic_depth_p_is_static_and_not_weight_decayed():
    """StochasticDepthDropout.p must be a static Python float, never updated by AdamW."""
    key = jax.random.PRNGKey(1)
    cfg = _small_model_config(sdd_rate=0.3)
    model, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, key)

    # Verify p is a static Python float on every Block and absent from trainable leaves
    sdd_ps = []
    for stage in model.layers:
        for layer in stage.layers[1:]:
            p = layer.stochastic_depth_dropout.p
            assert isinstance(p, float)
            sdd_ps.append(p)
    assert sdd_ps == pytest.approx([0.0, 0.1, 0.2, 0.3])

    trainable = eqx.filter(model, eqx.is_inexact_array)
    sdd_trainable_leaves = [
        leaf
        for path, leaf in jax.tree_util.tree_leaves_with_path(trainable)
        if "stochastic_depth_dropout" in str(path)
    ]
    assert sdd_trainable_leaves == []

    # Verify AdamW weight decay leaves p untouched
    tx = optax.adamw(learning_rate=0.1, weight_decay=0.5)
    opt_state = tx.init(trainable)
    zero_grads = jax.tree_util.tree_map(jnp.zeros_like, trainable)
    updates, _ = tx.update(zero_grads, opt_state, trainable)
    updated_model = eqx.apply_updates(model, updates)

    updated_ps = [
        layer.stochastic_depth_dropout.p
        for stage in updated_model.layers
        for layer in stage.layers[1:]
    ]
    assert updated_ps == sdd_ps


def test_stochastic_depth_propagates_enable_dropout_and_respects_inference_mode():
    """enable_dropout must reach Blocks inside OutputSequenceGenerator stages."""
    key = jax.random.PRNGKey(2)
    cfg = _small_model_config(sdd_rate=1.0, transformer_dropout_rate=0.0)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, key)
    # Increase gamma so Block residual contributions are clearly visible
    model = eqx.tree_at(
        lambda m: [blk.gamma for stage in m.layers for blk in stage.layers[1:]],
        model,
        [jnp.ones_like(blk.gamma) for stage in model.layers for blk in stage.layers[1:]],
    )
    rope = precompute_frequencies(cfg["attention_size"], 300)
    x = jax.random.normal(key, (2, 400))

    # enable_dropout=False: deterministic, no blocks dropped
    (logits_off_1, _), _ = model(x, state, rope, key=jax.random.PRNGKey(10), enable_dropout=False)
    (logits_off_2, _), _ = model(x, state, rope, key=jax.random.PRNGKey(11), enable_dropout=False)
    assert jnp.allclose(logits_off_1, logits_off_2)

    # enable_dropout=True: SDD is active (blocks with p > 0 drop/scale)
    (logits_on, _), _ = model(x, state, rope, key=jax.random.PRNGKey(10), enable_dropout=True)
    assert not jnp.allclose(logits_on, logits_off_1)

    # eqx.nn.inference_mode disables SDD even if enable_dropout=True is passed
    inf_model = eqx.nn.inference_mode(model)
    (logits_inf, _), _ = inf_model(x, state, rope, key=jax.random.PRNGKey(10), enable_dropout=True)
    assert jnp.allclose(logits_inf, logits_off_1)


def test_setup_optimizers_still_works_with_conv_stages():
    """PyTree structure of OutputSequenceGenerator.layers must remain compatible with setup_optimizers."""
    key = jax.random.PRNGKey(3)
    cfg = _small_model_config()
    model, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, key)
    tx, _ = setup_optimizers(model, 1e-4, 0.7, 0.005, 10, 100)
    opt_state = tx.init(eqx.filter(model, eqx.is_inexact_array))
    assert opt_state is not None

