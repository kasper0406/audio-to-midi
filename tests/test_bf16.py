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

from infer import change_fp_precision
from labels import PACKED_TARGET_DIM
from model import OutputSequenceGenerator, model_config, resolve_config_attention_size
from rope import precompute_frequencies
import train as train_module


def _tiny_model_config():
    cfg = dict(model_config)
    cfg.update(
        sample_rate=1600,
        dft_fmax=800.0,
        dft_hop_length=5,
        dft_n_fft=64,
        dft_short_n_fft=32,
        dft_backbone_channels=[4, 8],
        dual_axis_dim=16,
        dual_axis_heads=2,
        num_dual_axis_layers=1,
        dual_axis_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    return cfg


def _make_single_ensemble(cfg, key):
    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    model_ens, state_ens = make_ens(jax.random.split(key, 1))
    model_ens = change_fp_precision(model_ens, dtype=train_module.MODEL_DTYPE)
    return model_ens, state_ens


class _DummyWriter:
    def add_scalar(self, *args, **kwargs):
        pass

    def add_figure(self, *args, **kwargs):
        pass

    def flush(self):
        pass


class _DummyCheckpointManager:
    def latest_step(self):
        return None

    def should_save(self, step):
        return False


def test_bf16_dtype_constants():
    assert train_module.MODEL_DTYPE == jnp.float32
    assert train_module.FORWARD_DTYPE == jnp.bfloat16
    assert train_module.BACKWARD_DTYPE == jnp.bfloat16


def test_bf16_forward_preserves_dynamic_range_and_fp32_softmax():
    """BF16 dynamic range + FP32 softmax must handle magnitudes that overflow FP16."""
    # Magnitudes around 1e5 overflow fp16 (max ~65504) but stay finite in bf16 (~3.4e38)
    # (seq, heads, head_dim), the layout BatchedSelfAttention passes to jax.nn.dot_product_attention
    q = jnp.full((8, 1, 8), 1e5, dtype=jnp.bfloat16)
    k = jnp.full((8, 1, 8), 1.0, dtype=jnp.bfloat16)
    v = jnp.ones((8, 1, 8), dtype=jnp.bfloat16)
    attn = jax.nn.dot_product_attention(q, k, v, is_causal=False)
    assert attn.dtype == jnp.bfloat16
    assert jnp.all(jnp.isfinite(attn))

    cfg = _tiny_model_config()
    key = jax.random.PRNGKey(0)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, key)
    bf16_model = change_fp_precision(model, dtype=jnp.bfloat16)
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 300)

    x = jax.random.normal(jax.random.PRNGKey(1), (2, 100), dtype=jnp.bfloat16)
    (logits, probs), _ = bf16_model(x, state, rope, key=jax.random.PRNGKey(2), enable_dropout=True)
    for leaf in jax.tree_util.tree_leaves(logits):
        assert leaf.dtype == jnp.bfloat16
        assert jnp.all(jnp.isfinite(leaf))
    for leaf in jax.tree_util.tree_leaves(probs):
        assert leaf.dtype == jnp.bfloat16


def test_compute_loss_uses_bf16_compute_and_fp32_loss():
    cfg = _tiny_model_config()
    key = jax.random.PRNGKey(10)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, key)
    bf16_model = change_fp_precision(model, dtype=jnp.bfloat16)
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 300)

    audio = jax.random.normal(jax.random.PRNGKey(11), (2, 2, 100), dtype=jnp.float16)
    events = jnp.zeros((2, 20, PACKED_TARGET_DIM), dtype=jnp.float16)

    (loss, _new_state), grads = train_module.compute_loss(
        bf16_model, state, audio, rope, events, jax.random.PRNGKey(12)
    )
    assert loss.dtype == jnp.float32
    assert jnp.isfinite(loss)
    grad_leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_inexact_array))
    assert len(grad_leaves) > 0
    assert all(g.dtype == jnp.bfloat16 for g in grad_leaves)
    assert all(jnp.all(jnp.isfinite(g)) for g in grad_leaves)


def test_bf16_train_keeps_fp32_master_weights_and_opt_state():
    cfg = _tiny_model_config()
    key = jax.random.PRNGKey(20)
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 300)
    model_ens, state_ens = _make_single_ensemble(cfg, key)

    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=1e-3))
    opt_state_ens = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(model_ens)
    orig_leaves = [
        jnp.array(leaf, copy=True)
        for leaf in jax.tree_util.tree_leaves(eqx.filter(model_ens, eqx.is_inexact_array))
    ]

    batches = [
        (
            jnp.zeros((2, 20, PACKED_TARGET_DIM), dtype=jnp.float16),
            jax.random.normal(jax.random.PRNGKey(100 + i), (2, 2, 100), dtype=jnp.float16),
        )
        for i in range(3)
    ]

    trained_model, _trained_state, trained_opt_state = train_module.train(
        summary_writer=_DummyWriter(),
        model_ensemble=model_ens,
        state_ensemble=state_ens,
        tx=tx,
        data_loader=batches,
        opt_state_ensemble=opt_state_ens,
        checkpoint_manager=_DummyCheckpointManager(),
        learning_rate_schedule=lambda s: 1e-3,
        device_mesh=jax.experimental.mesh_utils.create_device_mesh((len(jax.devices()),)),
        num_model_output_frames=20,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=1,
        num_steps=3,
        print_every=10,
        testset_loss_every=10,
        key=key,
    )

    model_leaves = jax.tree_util.tree_leaves(eqx.filter(trained_model, eqx.is_inexact_array))
    assert all(leaf.dtype == jnp.float32 for leaf in model_leaves)
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in model_leaves)

    opt_float_leaves = [
        leaf for leaf in jax.tree_util.tree_leaves(trained_opt_state) if eqx.is_inexact_array(leaf)
    ]
    assert len(opt_float_leaves) > 0
    assert all(leaf.dtype == jnp.float32 for leaf in opt_float_leaves)
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in opt_float_leaves)

    # Confirm weights actually moved from initialization
    assert any(not jnp.allclose(a, b) for a, b in zip(orig_leaves, model_leaves))


def test_bf16_train_skips_only_single_nan_step_without_poisoning():
    """A NaN batch skips only that step without rolling back earlier steps or poisoning opt_state."""
    cfg = _tiny_model_config()
    key = jax.random.PRNGKey(30)
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 300)

    tx = optax.adamw(learning_rate=1e-2)

    good_batch_1 = (
        jnp.zeros((2, 20, PACKED_TARGET_DIM), dtype=jnp.float32),
        jax.random.normal(jax.random.PRNGKey(31), (2, 2, 100), dtype=jnp.float32),
    )
    nan_batch = (
        jnp.zeros((2, 20, PACKED_TARGET_DIM), dtype=jnp.float32),
        jnp.full((2, 2, 100), jnp.nan, dtype=jnp.float32),
    )
    good_batch_3 = (
        jnp.zeros((2, 20, PACKED_TARGET_DIM), dtype=jnp.float32),
        jax.random.normal(jax.random.PRNGKey(32), (2, 2, 100), dtype=jnp.float32),
    )

    # Run 1 valid step
    model_ens_1, state_ens_1 = _make_single_ensemble(cfg, key)
    opt_state_ens_1 = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(model_ens_1)
    model_after_1, _state_after_1, opt_after_1 = train_module.train(
        summary_writer=_DummyWriter(),
        model_ensemble=model_ens_1,
        state_ensemble=state_ens_1,
        tx=tx,
        data_loader=[good_batch_1],
        opt_state_ensemble=opt_state_ens_1,
        checkpoint_manager=_DummyCheckpointManager(),
        learning_rate_schedule=lambda s: 1e-2,
        device_mesh=jax.experimental.mesh_utils.create_device_mesh((len(jax.devices()),)),
        num_model_output_frames=20,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=1,
        num_steps=1,
        print_every=10,
        testset_loss_every=10,
        key=key,
    )

    # Run 1 valid step followed by 1 NaN step -> must match step-1 weights & opt_state exactly
    model_ens_2, state_ens_2 = _make_single_ensemble(cfg, key)
    opt_state_ens_2 = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(model_ens_2)
    model_after_nan, _state_after_nan, opt_after_nan = train_module.train(
        summary_writer=_DummyWriter(),
        model_ensemble=model_ens_2,
        state_ensemble=state_ens_2,
        tx=tx,
        data_loader=[good_batch_1, nan_batch],
        opt_state_ensemble=opt_state_ens_2,
        checkpoint_manager=_DummyCheckpointManager(),
        learning_rate_schedule=lambda s: 1e-2,
        device_mesh=jax.experimental.mesh_utils.create_device_mesh((len(jax.devices()),)),
        num_model_output_frames=20,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=1,
        num_steps=2,
        print_every=10,
        testset_loss_every=10,
        key=key,
    )

    leaves_1 = jax.tree_util.tree_leaves(eqx.filter(model_after_1, eqx.is_inexact_array))
    leaves_nan = jax.tree_util.tree_leaves(eqx.filter(model_after_nan, eqx.is_inexact_array))
    for a, b in zip(leaves_1, leaves_nan):
        assert jnp.array_equal(a, b)

    opt_1 = jax.tree_util.tree_leaves(opt_after_1)
    opt_nan = jax.tree_util.tree_leaves(opt_after_nan)
    for a, b in zip(opt_1, opt_nan):
        if eqx.is_array(a):
            assert jnp.array_equal(a, b)

    # Run 1 valid + 1 NaN + 1 valid -> step 3 resumes cleanly with finite weights
    model_ens_3, state_ens_3 = _make_single_ensemble(cfg, key)
    opt_state_ens_3 = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(model_ens_3)
    model_after_3, _state_after_3, opt_after_3 = train_module.train(
        summary_writer=_DummyWriter(),
        model_ensemble=model_ens_3,
        state_ensemble=state_ens_3,
        tx=tx,
        data_loader=[good_batch_1, nan_batch, good_batch_3],
        opt_state_ensemble=opt_state_ens_3,
        checkpoint_manager=_DummyCheckpointManager(),
        learning_rate_schedule=lambda s: 1e-2,
        device_mesh=jax.experimental.mesh_utils.create_device_mesh((len(jax.devices()),)),
        num_model_output_frames=20,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=1,
        num_steps=3,
        print_every=10,
        testset_loss_every=10,
        key=key,
    )
    leaves_3 = jax.tree_util.tree_leaves(eqx.filter(model_after_3, eqx.is_inexact_array))
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in leaves_3)
    assert any(not jnp.allclose(a, b) for a, b in zip(leaves_1, leaves_3))
