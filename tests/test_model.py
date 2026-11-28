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
import train as train_module
from train import evolve_model_ensemble, setup_optimizers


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


def _naive_local_attention(lsa, inputs, rope):
    """Per-position reference: pad, attend every overlapping window, average per token."""
    seq_len = inputs.shape[0]
    window = lsa.context_length
    stride = max(1, window // 2)
    total_pad = 0
    while (seq_len + total_pad) < window or (seq_len + total_pad - window) % stride != 0:
        total_pad += 1
    pad_left = total_pad // 2
    padded = jnp.pad(inputs, ((pad_left, total_pad - pad_left), (0, 0)))
    starts = list(range(0, padded.shape[0] - window + 1, stride))
    window_outs = {s: lsa.self_attention(padded[s:s + window], rope) for s in starts}
    rows = []
    for t in range(seq_len):
        u = t + pad_left
        covering = [window_outs[s][u - s] for s in starts if s <= u < s + window]
        assert covering, f"token {t} not covered by any window"
        rows.append(sum(covering) / len(covering))
    return jnp.stack(rows)


@pytest.mark.parametrize("seq_len", [4, 16, 23, 24, 250, 251, 256])
def test_local_self_attention_matches_naive_reference(seq_len):
    key = jax.random.PRNGKey(7)
    lsa = LocalSelfAttention(
        context_length=16,
        input_size=8,
        output_size=6,
        num_heads=2,
        head_dim=4,
        compressed_q_size=8,
        compressed_kv_size=8,
        key=key,
    )
    rope = precompute_frequencies(4, 300)
    x = jax.random.normal(jax.random.PRNGKey(8), (seq_len, 8))
    out = lsa(x, rope)
    ref = _naive_local_attention(lsa, x, rope)
    assert out.shape == (seq_len, 6)
    assert jnp.allclose(out, ref, atol=1e-5), float(jnp.max(jnp.abs(out - ref)))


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


def test_evolve_model_ensemble_size_3_does_not_hang():
    """Ensemble size 3 has only 1 winner and must return unchanged instead of hanging."""
    key = jax.random.PRNGKey(4)
    ensemble = {"w": jnp.arange(3 * 4, dtype=jnp.float32).reshape(3, 4)}
    evolved = evolve_model_ensemble(ensemble, jnp.array([1.0, 2.0, 3.0]), key)
    assert jnp.array_equal(evolved["w"], ensemble["w"])


def test_evolve_model_ensemble_replaces_bottom_half():
    """For ensemble size >= 4, top half winners are preserved and bottom half recombined."""
    key = jax.random.PRNGKey(5)
    ensemble = {"w": jnp.stack([
        jnp.full((16,), 1.0, dtype=jnp.float32),
        jnp.full((16,), 2.0, dtype=jnp.float32),
        jnp.full((16,), 100.0, dtype=jnp.float32),
        jnp.full((16,), 200.0, dtype=jnp.float32),
    ])}
    scores = jnp.array([0.1, 0.2, 5.0, 6.0])
    evolved = evolve_model_ensemble(ensemble, scores, key)

    # Winners (0, 1) untouched
    assert jnp.array_equal(evolved["w"][0], ensemble["w"][0])
    assert jnp.array_equal(evolved["w"][1], ensemble["w"][1])
    # Losers (2, 3) replaced by recombination of winners
    assert not jnp.allclose(evolved["w"][2], ensemble["w"][2])
    assert not jnp.allclose(evolved["w"][3], ensemble["w"][3])


def test_train_propagates_evolved_model_ensemble(monkeypatch):
    """train() must re-flatten the evolved model_ensemble into flat_model instead of discarding it."""
    key = jax.random.PRNGKey(6)
    cfg = _small_model_config(dims=[4], depths=[1], num_transformer_layers=1)
    rope = precompute_frequencies(cfg["attention_size"], 300)

    ens_keys = jax.random.split(key, 4)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    model_ens, state_ens = make_ens(ens_keys)
    tx = optax.sgd(0.0)  # zero LR so only evolution changes weights
    opt_state_ens = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(model_ens)

    class DummyWriter:
        def add_scalar(self, *args, **kwargs): pass
        def add_figure(self, *args, **kwargs): pass
        def flush(self): pass

    class DummyCheckpointManager:
        def latest_step(self): return None
        def should_save(self, step): return False

    sentinel_value = 1234.5

    def fake_testset_loss(*args, **kwargs):
        return jnp.array([0.1, 0.2, 5.0, 6.0]), jnp.array([0.9] * 4), jnp.array([0.1] * 4), []

    def fake_evolve(m, scores, k):
        return jax.tree_util.tree_map(
            lambda x: jnp.full_like(x, sentinel_value) if eqx.is_inexact_array(x) else x,
            m,
        )

    monkeypatch.setattr(train_module, "compute_testset_loss", fake_testset_loss)
    monkeypatch.setattr(train_module, "evolve_model_ensemble", fake_evolve)

    # 1 step with minibatch_size=1, batch_size=2 (2 minibatches), audio length 100 -> 20 frames
    audio = jnp.zeros((2, 2, 100), dtype=jnp.float32)
    events = jnp.zeros((2, 20, 90), dtype=jnp.float32)

    returned_model, _, _ = train_module.train(
        summary_writer=DummyWriter(),
        model_ensemble=model_ens,
        state_ensemble=state_ens,
        tx=tx,
        data_loader=[(events, audio)],
        opt_state_ensemble=opt_state_ens,
        checkpoint_manager=DummyCheckpointManager(),
        learning_rate_schedule=lambda s: 0.0,
        device_mesh=jax.experimental.mesh_utils.create_device_mesh((len(jax.devices()),)),
        num_model_output_frames=20,
        rope_freqs=rope,
        testset_dirs={"val": "dummy"},
        minibatch_size=1,
        num_steps=1,
        print_every=1,
        testset_loss_every=1,
        key=key,
    )

    leaves = jax.tree_util.tree_leaves(eqx.filter(returned_model, eqx.is_inexact_array))
    assert all(jnp.allclose(leaf, sentinel_value) for leaf in leaves)


