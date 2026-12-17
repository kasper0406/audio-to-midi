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

from labels import PACKED_TARGET_DIM
from losses import compute_transcription_loss
import model as model_module
from export import export_model_to_stablehlo
from model import (
    BatchedSelfAttention,
    DualAxisLayer,
    OutputSequenceGenerator,
    TranscriptionHeads,
    model_config,
)
from rope import calculate_rope, precompute_frequencies
import train as train_module
from train import evolve_model_ensemble


def _manual_bidirectional_mha(sa: BatchedSelfAttention, x: jnp.ndarray, rope):
    """Manual full-rank bidirectional MHA with RoPE reference on `(B, T, C)`."""
    batch, seq_len, _ = x.shape
    q = (x @ jnp.transpose(sa.query_proj.weight)).reshape(batch, seq_len, sa.num_heads, sa.head_dim)
    k = (x @ jnp.transpose(sa.key_proj.weight)).reshape(batch, seq_len, sa.num_heads, sa.head_dim)
    v = (x @ jnp.transpose(sa.value_proj.weight)).reshape(batch, seq_len, sa.num_heads, sa.head_dim)
    q = jax.vmap(calculate_rope, in_axes=(0, None))(q, rope)
    k = jax.vmap(calculate_rope, in_axes=(0, None))(k, rope)

    scale = 1.0 / jnp.sqrt(jnp.array(sa.head_dim, dtype=jnp.float32))
    logits = jnp.einsum("btnh,bsnh->bnts", q.astype(jnp.float32), k.astype(jnp.float32)) * scale
    weights = jax.nn.softmax(logits, axis=-1).astype(x.dtype)
    attn = jnp.einsum("bnts,bsnh->btnh", weights, v).reshape(batch, seq_len, sa.num_heads * sa.head_dim)
    return attn @ jnp.transpose(sa.output_proj.weight)


@pytest.mark.parametrize("seq_len", [1, 16, 250, 500])
def test_self_attention_matches_manual_reference(seq_len):
    key = jax.random.PRNGKey(7)
    sa = BatchedSelfAttention(
        input_size=16,
        output_size=16,
        num_heads=4,
        head_dim=4,
        dropout_rate=0.0,
        key=key,
    )
    rope = precompute_frequencies(4, 512)
    x = jax.random.normal(jax.random.PRNGKey(8), (2, seq_len, 16))

    out = sa(x, rope, enable_dropout=False)
    ref = _manual_bidirectional_mha(sa, x, rope)

    assert out.shape == (2, seq_len, 16)
    assert jnp.all(jnp.isfinite(out))
    assert jnp.allclose(out, ref, atol=1e-5), float(jnp.max(jnp.abs(out - ref)))


def test_self_attention_is_global_and_bidirectional():
    """Perturbing the last token affects the first token and vice versa across 300 frames."""
    seq_len = 300
    sa = BatchedSelfAttention(
        input_size=16,
        output_size=16,
        num_heads=4,
        head_dim=4,
        dropout_rate=0.0,
        key=jax.random.PRNGKey(11),
    )
    rope = precompute_frequencies(4, 512)
    x = jax.random.normal(jax.random.PRNGKey(12), (2, seq_len, 16))
    base_out = sa(x, rope)

    # Perturb last token -> must affect token 0 (non-causal, global)
    x_end = x.at[:, -1].add(10.0)
    out_end = sa(x_end, rope)
    assert float(jnp.linalg.norm(out_end[:, 0] - base_out[:, 0])) > 1e-4

    # Perturb first token -> must affect last token (global)
    x_start = x.at[:, 0].add(10.0)
    out_start = sa(x_start, rope)
    assert float(jnp.linalg.norm(out_start[:, -1] - base_out[:, -1])) > 1e-4


def test_removed_legacy_1d_and_causal_mixers():
    """Legacy 1D Transformer, local/MLA mixers, and pre-v0.5.0 shims must be removed."""
    for removed in (
        "LocalSelfAttention",
        "AlternatingLocalAndGlobalAttention",
        "GeometricMixer",
        "SelfAttention",
        "TransformerLayer",
        "TransformerStack",
        "ConditionedDecoder",
        "FeedForwardBlock",
    ):
        assert not hasattr(model_module, removed)
    assert "compressed_attention_q_size" not in model_config
    assert "compressed_attention_kv_size" not in model_config
    assert "dual_axis_single_ffn" not in model_config

    sa = BatchedSelfAttention(input_size=32, output_size=32, num_heads=4, head_dim=8, key=jax.random.PRNGKey(0))
    assert sa.query_proj.weight.shape == (32, 32)
    assert sa.key_proj.weight.shape == (32, 32)
    assert sa.value_proj.weight.shape == (32, 32)
    assert sa.output_proj.weight.shape == (32, 32)


def test_self_attention_dropout_and_inference_mode():
    sa = BatchedSelfAttention(
        input_size=16,
        output_size=16,
        num_heads=2,
        head_dim=8,
        dropout_rate=0.5,
        key=jax.random.PRNGKey(20),
    )
    rope = precompute_frequencies(8, 64)
    x = jax.random.normal(jax.random.PRNGKey(21), (2, 16, 16))

    det_1 = sa(x, rope, enable_dropout=False, key=jax.random.PRNGKey(1))
    det_2 = sa(x, rope, enable_dropout=False, key=jax.random.PRNGKey(2))
    assert jnp.allclose(det_1, det_2)

    stoch = sa(x, rope, enable_dropout=True, key=jax.random.PRNGKey(1))
    assert not jnp.allclose(stoch, det_1)

    inf_sa = eqx.nn.inference_mode(sa)
    inf_out = inf_sa(x, rope, enable_dropout=True, key=jax.random.PRNGKey(1))
    assert jnp.allclose(inf_out, det_1)


def test_dual_axis_layer_keeps_pre_ln_rope_geglu():
    layer = DualAxisLayer(
        hidden_dim=16,
        num_heads=2,
        head_dim=8,
        intermediate_dim=32,
        dropout_rate=0.0,
        num_keys=8,
        key=jax.random.PRNGKey(30),
    )
    assert isinstance(layer.freq_attn_norm, eqx.nn.LayerNorm)
    assert isinstance(layer.freq_ffn_norm, eqx.nn.LayerNorm)
    assert isinstance(layer.time_attn_norm, eqx.nn.LayerNorm)
    assert isinstance(layer.time_ffn_norm, eqx.nn.LayerNorm)
    # GEGLU doubles the first projection to 2 * intermediate_size
    assert layer.time_ffn.in_proj.weight.shape == (64, 16)
    assert layer.time_ffn.out_proj.weight.shape == (16, 32)

    # RoPE makes identical content at different positions distinguishable
    rope = precompute_frequencies(8, 64)
    x = jax.random.normal(jax.random.PRNGKey(31), (12, 8, 16))
    out_orig = layer(x, rope)
    out_rev = layer(x[::-1], rope)[::-1]
    assert not jnp.allclose(out_orig, out_rev)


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
        num_dual_axis_layers=1,
        dual_axis_ffn_expansion=2.0,
        dual_axis_dropout_rate=0.0,
        sdd_rate=0.5,
    )
    cfg.update(overrides)
    return cfg


def test_jax_export_produces_coreml_friendly_stablehlo():
    """Exporting BatchedSelfAttention and OutputSequenceGenerator via jax.export must emit CoreML-friendly StableHLO."""
    sa = BatchedSelfAttention(input_size=16, output_size=16, num_heads=4, head_dim=4, key=jax.random.PRNGKey(39))
    rope = precompute_frequencies(4, 64)
    sa_exported = jax.export.export(jax.jit(lambda x: sa(x, rope)), platforms=("cpu",))(
        jnp.zeros((2, 32, 16), dtype=jnp.float32)
    )
    sa_mlir = sa_exported.mlir_module()
    assert "stablehlo.custom_call" not in sa_mlir
    assert "stablehlo.dynamic_slice" not in sa_mlir
    assert "stablehlo.scatter" not in sa_mlir

    # Full model export must succeed in both float32 and float16 with no custom_call or scatter
    cfg = _small_model_config(dual_axis_dim=8, dft_hop_length=10, num_dual_axis_layers=2)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(40))
    model = eqx.nn.inference_mode(model)
    head_dim = cfg["dual_axis_dim"] // cfg["dual_axis_heads"]

    for dtype in (jnp.float32, jnp.float16):
        cast_model = jax.tree_util.tree_map(
            lambda leaf: leaf.astype(dtype) if eqx.is_inexact_array(leaf) else leaf,
            model,
        )
        jax_exported, hlo_module = export_model_to_stablehlo(
            cast_model,
            state,
            sample_rate=100,
            duration=1.0,
            attention_size=head_dim,
            max_pos=64,
            dtype=dtype,
            optimize=True,
        )
        mlir_text = jax_exported.mlir_module()
        assert hlo_module is not None
        assert "stablehlo.custom_call" not in mlir_text
        assert "stablehlo.scatter" not in mlir_text


def test_cpu_smoke_train_loss_decreases():
    """A few gradient steps on CPU with synthetic data must reduce the factored training loss."""
    cfg = _small_model_config(dual_axis_dim=8, dft_hop_length=10, num_dual_axis_layers=2, sdd_rate=0.0)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(50))
    rope = precompute_frequencies(cfg["dual_axis_dim"] // cfg["dual_axis_heads"], 64)

    # Synthetic batch: (B=2, C=2, S=100) -> 10 frames (DFT hop 10)
    x = jax.random.normal(jax.random.PRNGKey(51), (2, 2, 100), dtype=jnp.float32)
    y = jnp.zeros((2, 10, PACKED_TARGET_DIM), dtype=jnp.float32)
    y = y.at[:, 2, 40].set(1.0)             # onset
    y = y.at[:, 6, 88 + 40].set(1.0)        # offset
    y = y.at[:, 2:6, 176 + 40].set(1.0)     # frame
    y = y.at[:, 2:6, 264 + 40].set(0.8)     # velocity
    y = y.at[:, :, 355].set(1.0)            # pedal_mask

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
    for _ in range(10):
        model, opt_state, loss = step_fn(model, opt_state)
        losses.append(float(loss))

    assert all(jnp.isfinite(l) for l in losses)
    assert losses[-1] < losses[0] * 0.5, f"expected loss to decrease substantially, got {losses}"


def test_stochastic_depth_p_is_static_and_not_weight_decayed():
    """StochasticDepthDropout.p must be a static Python float, never updated by AdamW."""
    key = jax.random.PRNGKey(1)
    cfg = _small_model_config(sdd_rate=0.3)
    model, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, key)

    sdd_ps = [layer.stochastic_depth_dropout.p for layer in model.dft_stem.backbone.blocks]
    assert all(isinstance(p, float) for p in sdd_ps)
    assert sdd_ps == pytest.approx([0.0, 0.3])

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
        for layer in updated_model.dft_stem.backbone.blocks
    ]
    assert updated_ps == sdd_ps


def test_stochastic_depth_propagates_enable_dropout_and_respects_inference_mode():
    """enable_dropout must reach Blocks into the acoustic backbone."""
    key = jax.random.PRNGKey(2)
    cfg = _small_model_config(sdd_rate=1.0, dual_axis_dropout_rate=0.0)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, key)
    rope = precompute_frequencies(cfg["dual_axis_dim"] // cfg["dual_axis_heads"], 300)
    x = jax.random.normal(key, (2, 400))

    # enable_dropout=False: deterministic, no blocks dropped
    (logits_off_1, _), _ = model(x, state, rope, key=jax.random.PRNGKey(10), enable_dropout=False)
    (logits_off_2, _), _ = model(x, state, rope, key=jax.random.PRNGKey(11), enable_dropout=False)
    assert jnp.allclose(logits_off_1.frame, logits_off_2.frame)

    # enable_dropout=True: SDD is active (blocks with p > 0 drop/scale)
    (logits_on, _), _ = model(x, state, rope, key=jax.random.PRNGKey(10), enable_dropout=True)
    assert not jnp.allclose(logits_on.frame, logits_off_1.frame)

    # eqx.nn.inference_mode disables SDD even if enable_dropout=True is passed
    inf_model = eqx.nn.inference_mode(model)
    (logits_inf, _), _ = inf_model(x, state, rope, key=jax.random.PRNGKey(10), enable_dropout=True)
    assert jnp.allclose(logits_inf.frame, logits_off_1.frame)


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
    cfg = _small_model_config(dual_axis_dim=8, dft_hop_length=5, num_dual_axis_layers=1)
    rope = precompute_frequencies(cfg["dual_axis_dim"] // cfg["dual_axis_heads"], 300)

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
        return {
            "loss": jnp.array([0.1, 0.2, 5.0, 6.0]),
            "hit_rate": jnp.array([0.9] * 4),
            "eventized_diff": jnp.array([0.1] * 4),
            "visualizations": [],
        }

    def fake_evolve(m, scores, k):
        return jax.tree_util.tree_map(
            lambda x: jnp.full_like(x, sentinel_value) if eqx.is_inexact_array(x) else x,
            m,
        )

    monkeypatch.setattr(train_module, "compute_testset_loss", fake_testset_loss)
    monkeypatch.setattr(train_module, "evolve_model_ensemble", fake_evolve)

    # 1 step with minibatch_size=1, batch_size=2 (2 minibatches), audio length 100 -> 20 frames
    audio = jnp.zeros((2, 2, 100), dtype=jnp.float32)
    events = jnp.zeros((2, 20, PACKED_TARGET_DIM), dtype=jnp.float32)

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
