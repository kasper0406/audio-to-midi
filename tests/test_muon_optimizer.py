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
import numpy as np
import optax
import pytest

from infer import change_fp_precision
from labels import PACKED_TARGET_DIM
from losses import compute_transcription_loss
from model import OutputSequenceGenerator, model_config
from rope import precompute_frequencies
import train as train_module


def _collect_routing(params):
    """Return dict[path_str -> (shape, dim_num, wd_mask)] for all array leaves."""
    dim_nums = train_module.build_muon_dimension_numbers(params)
    wd_mask = train_module.build_weight_decay_mask(params)
    audit = {}

    def _record(path, leaf, dn, wd):
        pstr = jax.tree_util.keystr(path)
        audit[pstr] = (leaf.shape, dn, wd)
        return None

    jax.tree_util.tree_map_with_path(_record, params, dim_nums, wd_mask)
    return audit


def _tiny_dual_axis_config():
    cfg = dict(model_config)
    cfg.update(
        stem="dft-multires",
        backbone="dual-axis",
        sample_rate=1600,
        dft_hop_length=20,
        dft_n_fft=64,
        dft_n_bins=16,
        dft_backbone_channels=[8, 16],
        dual_axis_dim=16,
        dual_axis_heads=2,
        num_dual_axis_layers=2,
        transformer_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    return cfg


def _tiny_transformer_config():
    cfg = dict(model_config)
    cfg.update(
        stem="dft",
        backbone="transformer",
        sample_rate=1600,
        dft_hop_length=20,
        dft_n_fft=64,
        dft_n_bins=16,
        dft_backbone_channels=[8, 16],
        transformer_hidden_dim=16,
        attention_size=16,
        num_transformer_layers=2,
        num_transformer_heads=2,
        transformer_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    return cfg


@pytest.mark.parametrize(
    "stem,dim,heads,layers",
    [
        ("dft-multires", 96, 4, 4),
        ("dft-multires", 128, 4, 6),
        ("dft", 96, 4, 4),
    ],
)
def test_dual_axis_muon_routing_and_weight_decay_mask(stem, dim, heads, layers):
    cfg = {
        **model_config,
        "stem": stem,
        "backbone": "dual-axis",
        "dual_axis_dim": dim,
        "dual_axis_heads": heads,
        "num_dual_axis_layers": layers,
    }
    model, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(0))
    params = eqx.filter(model, eqx.is_inexact_array)
    audit = _collect_routing(params)

    stacked_dn = optax.contrib.MuonDimensionNumbers(reduction_axis=-1, output_axis=-2)
    linear_dn = optax.contrib.MuonDimensionNumbers(reduction_axis=1, output_axis=0)
    conv1d_dn = optax.contrib.MuonDimensionNumbers(reduction_axis=(1, 2), output_axis=0)
    conv2d_dn = optax.contrib.MuonDimensionNumbers(reduction_axis=(1, 2, 3), output_axis=0)

    # Stacked 3D dual-axis transformer linear weights -> per-layer Muon
    expected_stacked_muon = [
        ".transformer.layers.freq_attn.query_proj.weight",
        ".transformer.layers.freq_attn.key_proj.weight",
        ".transformer.layers.freq_attn.value_proj.weight",
        ".transformer.layers.freq_attn.output_proj.weight",
        ".transformer.layers.freq_ffn.in_proj.weight",
        ".transformer.layers.freq_ffn.out_proj.weight",
        ".transformer.layers.time_attn.query_proj.weight",
        ".transformer.layers.time_attn.key_proj.weight",
        ".transformer.layers.time_attn.value_proj.weight",
        ".transformer.layers.time_attn.output_proj.weight",
        ".transformer.layers.time_ffn.in_proj.weight",
        ".transformer.layers.time_ffn.out_proj.weight",
        ".dft_stem.backbone.freq_to_key.freq_weight",
    ]
    for path in expected_stacked_muon:
        shape, dn, wd = audit[path]
        assert len(shape) == 3, f"{path} expected 3D, got {shape}"
        assert dn == stacked_dn, f"{path} expected {stacked_dn}, got {dn}"
        assert wd is True, f"{path} expected weight_decay=True"

    # 2D hidden Linear projections -> Muon
    for path in (
        ".dft_stem.backbone.freq_to_key.in_proj.weight",
        ".dft_stem.backbone.freq_to_key.out_proj.weight",
    ):
        _, dn, wd = audit[path]
        assert dn == linear_dn, f"{path} expected {linear_dn}, got {dn}"
        assert wd is True

    # All hidden 2D conv weights -> Muon (including blocks[0].skip_proj)
    for path in (
        ".dft_stem.backbone.blocks[0].conv1.weight",
        ".dft_stem.backbone.blocks[0].conv2.weight",
        ".dft_stem.backbone.blocks[0].skip_proj.weight",
        ".dft_stem.backbone.blocks[1].conv1.weight",
        ".dft_stem.backbone.blocks[1].conv2.weight",
        ".dft_stem.backbone.blocks[1].skip_proj.weight",
        ".dft_stem.backbone.blocks[2].conv1.weight",
        ".dft_stem.backbone.blocks[2].conv2.weight",
        ".dft_stem.backbone.blocks[2].skip_proj.weight",
        ".decoder.cond_conv.weight",
    ):
        _, dn, wd = audit[path]
        assert dn == conv2d_dn, f"{path} expected {conv2d_dn}, got {dn}"
        assert wd is True

    # 3D Conv1d pedal_conv.weight -> Muon
    _, pedal_conv_dn, pedal_conv_wd = audit[".decoder.pedal_conv.weight"]
    assert pedal_conv_dn == conv1d_dn
    assert pedal_conv_wd is True

    # Strictly AdamW (None) and NO weight decay: stacked norms, biases, embeddings, scalars
    expected_adam_no_decay = [
        ".dft_stem.backbone.freq_to_key.freq_bias",
        ".transformer.freq_pos_emb",
        ".transformer.layers.freq_attn_norm.weight",
        ".transformer.layers.freq_attn_norm.bias",
        ".transformer.layers.freq_ffn_norm.weight",
        ".transformer.layers.freq_ffn_norm.bias",
        ".transformer.layers.freq_ffn.in_proj.bias",
        ".transformer.layers.freq_ffn.out_proj.bias",
        ".transformer.layers.time_attn_norm.weight",
        ".transformer.layers.time_attn_norm.bias",
        ".transformer.layers.time_ffn_norm.weight",
        ".transformer.layers.time_ffn_norm.bias",
        ".transformer.layers.time_ffn.in_proj.bias",
        ".transformer.layers.time_ffn.out_proj.bias",
        ".decoder.pedal_conv.bias",
        ".decoder.cond_conv.bias",
        ".decoder.cond_gamma",
        ".decoder.norm.weight",
        ".decoder.norm.bias",
    ]
    for path in expected_adam_no_decay:
        _, dn, wd = audit[path]
        assert dn is None, f"{path} must route to AdamW (None), got {dn}"
        assert wd is False, f"{path} must have weight_decay=False"

    # All final output heads MUST route to AdamW (None); weights decay, biases do not
    for head in ("onset_head", "offset_head", "frame_head", "velocity_head", "pedal_head"):
        _, w_dn, w_wd = audit[f".decoder.{head}.weight"]
        _, b_dn, b_wd = audit[f".decoder.{head}.bias"]
        assert w_dn is None, f".decoder.{head}.weight must route to AdamW"
        assert b_dn is None, f".decoder.{head}.bias must route to AdamW"
        assert w_wd is True
        assert b_wd is False

    # Every single leaf in the model must obey invariants
    for path, (shape, dn, wd) in audit.items():
        if len(shape) < 2 or "bias" in path.split(".")[-1] or "norm" in path or "emb" in path:
            assert dn is None, f"{path} unexpectedly routed to Muon"
            assert wd is False, f"{path} unexpectedly has weight decay"

    muon_count, adamw_count = train_module.summarize_muon_param_routing(params)
    muon_frac = muon_count / (muon_count + adamw_count)
    assert muon_frac > 0.95, f"Expected >95% Dual-Axis params in Muon, got {muon_frac:.4%}"


@pytest.mark.parametrize("stem", ["dft", "dft-multires"])
def test_1d_transformer_muon_routing_and_weight_decay_mask(stem):
    cfg = {**model_config, "stem": stem, "backbone": "transformer"}
    model, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(1))
    params = eqx.filter(model, eqx.is_inexact_array)
    audit = _collect_routing(params)

    stacked_dn = optax.contrib.MuonDimensionNumbers(reduction_axis=-1, output_axis=-2)
    linear_dn = optax.contrib.MuonDimensionNumbers(reduction_axis=1, output_axis=0)
    conv1d_dn = optax.contrib.MuonDimensionNumbers(reduction_axis=(1, 2), output_axis=0)
    conv2d_dn = optax.contrib.MuonDimensionNumbers(reduction_axis=(1, 2, 3), output_axis=0)

    # Stem out_proj 2D -> Muon
    assert audit[".dft_stem.backbone.out_proj.weight"][1] == linear_dn
    assert audit[".dft_stem.backbone.out_proj.weight"][2] is True

    # Stacked 3D 1D-transformer linear weights -> per-layer Muon
    for path in (
        ".transformer.layers.attention_block.query_proj.weight",
        ".transformer.layers.attention_block.key_proj.weight",
        ".transformer.layers.attention_block.value_proj.weight",
        ".transformer.layers.attention_block.output_proj.weight",
        ".transformer.layers.feed_forward_block.attention_to_intermediate_proj.weight",
        ".transformer.layers.feed_forward_block.intermediate_to_attention_proj.weight",
    ):
        shape, dn, wd = audit[path]
        assert len(shape) == 3
        assert dn == stacked_dn, f"{path} expected {stacked_dn}, got {dn}"
        assert wd is True

    # 3D Conv1d decoder.cond_conv.weight -> Muon
    assert audit[".decoder.cond_conv.weight"][1] == conv1d_dn
    assert audit[".decoder.cond_conv.weight"][2] is True

    # All hidden 2D conv weights -> Muon (including blocks[0].skip_proj)
    assert audit[".dft_stem.backbone.blocks[0].conv1.weight"][1] == conv2d_dn
    assert audit[".dft_stem.backbone.blocks[0].skip_proj.weight"][1] == conv2d_dn
    assert audit[".dft_stem.backbone.blocks[1].skip_proj.weight"][1] == conv2d_dn

    # Stacked norms, stacked biases, conv biases, cond_gamma -> AdamW & no weight decay
    for path in (
        ".transformer.layers.attention_norm.weight",
        ".transformer.layers.attention_norm.bias",
        ".transformer.layers.feed_forward_norm.weight",
        ".transformer.layers.feed_forward_norm.bias",
        ".transformer.layers.feed_forward_block.attention_to_intermediate_proj.bias",
        ".transformer.layers.feed_forward_block.intermediate_to_attention_proj.bias",
        ".decoder.cond_conv.bias",
        ".decoder.cond_gamma",
    ):
        _, dn, wd = audit[path]
        assert dn is None, f"{path} must route to AdamW"
        assert wd is False, f"{path} must have weight_decay=False"

    # All 2D output heads (88, 256) and (3, 256) MUST route to AdamW
    for head in ("onset_head", "offset_head", "frame_head", "velocity_head", "pedal_head"):
        assert audit[f".decoder.{head}.weight"][1] is None
        assert audit[f".decoder.{head}.bias"][1] is None
        assert audit[f".decoder.{head}.weight"][2] is True
        assert audit[f".decoder.{head}.bias"][2] is False

    muon_count, adamw_count = train_module.summarize_muon_param_routing(params)
    muon_frac = muon_count / (muon_count + adamw_count)
    assert muon_frac > 0.95, f"Expected >95% 1D Transformer params in Muon, got {muon_frac:.4%}"


@pytest.mark.parametrize(
    "cfg_fn",
    [_tiny_dual_axis_config, _tiny_transformer_config],
    ids=["dual-axis", "transformer"],
)
def test_muon_bf16_unvmapped_and_ensemble_fp32_momentum_and_loss_drop(cfg_fn):
    cfg = cfg_fn()
    tx, _ = train_module.setup_optimizers(
        base_learning_rate=2e-2,
        weight_decay=5e-3,
        warmup_steps=0,
        num_steps=10,
        optimizer="muon",
    )

    # 1. Un-vmapped BF16 params: init + update finite & FP32 momentum accumulators
    model_fp32, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(10))
    bf16_params = eqx.filter(change_fp_precision(model_fp32, dtype=jnp.bfloat16), eqx.is_inexact_array)
    opt_state = tx.init(bf16_params)

    partition_state = opt_state[1]  # index 0 = clip_by_global_norm, index 1 = partition(muon, adam)
    muon_mu_leaves = jax.tree_util.tree_leaves(partition_state.inner_states["muon"].inner_state[0].mu)
    adam_mu_leaves = jax.tree_util.tree_leaves(partition_state.inner_states["adam"].inner_state[0].mu)
    assert len(muon_mu_leaves) > 0
    assert len(adam_mu_leaves) > 0
    assert all(leaf.dtype == jnp.float32 for leaf in muon_mu_leaves)
    assert all(leaf.dtype == jnp.float32 for leaf in adam_mu_leaves)

    bf16_grads = jax.tree_util.tree_map(
        lambda x: jax.random.normal(jax.random.PRNGKey(11), x.shape, dtype=jnp.bfloat16) * 0.05,
        bf16_params,
    )
    updates, next_opt_state = tx.update(bf16_grads, opt_state, bf16_params)
    update_leaves = jax.tree_util.tree_leaves(updates)
    assert len(update_leaves) > 0
    assert all(bool(jnp.all(jnp.isfinite(u))) for u in update_leaves)
    next_muon_mu_leaves = jax.tree_util.tree_leaves(
        next_opt_state[1].inner_states["muon"].inner_state[0].mu
    )
    assert all(leaf.dtype == jnp.float32 for leaf in next_muon_mu_leaves)

    # 2. Ensemble (eqx.filter_vmap) with E=2 BF16 models
    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    ens_model, _ = make_ens(jax.random.split(jax.random.PRNGKey(20), 2))
    ens_bf16_params = eqx.filter(change_fp_precision(ens_model, dtype=jnp.bfloat16), eqx.is_inexact_array)

    @eqx.filter_vmap
    def init_ens_opt(p):
        return tx.init(p)

    @eqx.filter_vmap
    def update_ens_opt(g, s, p):
        return tx.update(g, s, p)

    ens_opt_state = init_ens_opt(ens_bf16_params)
    ens_grads = jax.tree_util.tree_map(lambda x: jnp.full_like(x, 0.01), ens_bf16_params)
    ens_updates, ens_next_state = update_ens_opt(ens_grads, ens_opt_state, ens_bf16_params)
    assert all(bool(jnp.all(jnp.isfinite(u))) for u in jax.tree_util.tree_leaves(ens_updates))
    ens_muon_mu = jax.tree_util.tree_leaves(
        ens_next_state[1].inner_states["muon"].inner_state[0].mu
    )
    assert all(leaf.dtype == jnp.float32 and leaf.shape[0] == 2 for leaf in ens_muon_mu)

    # 3. Synthetic 3-step training with BF16 forward/backward reduces loss cleanly
    attn_size = (
        cfg["dual_axis_dim"] // cfg["dual_axis_heads"]
        if cfg["backbone"] == "dual-axis"
        else cfg["attention_size"]
    )
    rope = precompute_frequencies(attn_size, 64)
    t = np.arange(200, dtype=np.float32) / float(cfg["sample_rate"])
    tone = np.sin(2.0 * np.pi * 261.63 * t)
    x = jnp.asarray(np.stack([np.stack([tone, tone])], axis=0), dtype=jnp.bfloat16)
    y = jnp.zeros((1, 10, PACKED_TARGET_DIM), dtype=jnp.float32).at[:, 2:7, 39].set(1.0)

    def loss_fn(m_bf16):
        (logits, _), _ = jax.vmap(m_bf16, in_axes=(0, None, None), out_axes=(0, None))(x, state, rope)
        return compute_transcription_loss(logits, y)

    model = model_fp32
    opt_s = tx.init(eqx.filter(model, eqx.is_inexact_array))
    losses = []
    for _ in range(3):
        m_bf16 = change_fp_precision(model, dtype=jnp.bfloat16)
        loss, grads_bf16 = eqx.filter_value_and_grad(loss_fn)(m_bf16)
        grads_fp32 = jax.tree_util.tree_map(
            lambda g: g.astype(jnp.float32) if eqx.is_inexact_array(g) else g,
            grads_bf16,
        )
        params_fp32 = eqx.filter(model, eqx.is_inexact_array)
        upd, opt_s = tx.update(grads_fp32, opt_s, params_fp32)
        model = eqx.apply_updates(model, upd)
        losses.append(float(loss))

    assert all(np.isfinite(val) for val in losses)
    assert losses[-1] < losses[0], f"Expected loss to drop over 3 Muon steps, got {losses}"


@pytest.mark.parametrize("optimizer_name", ["muon", "adamw"])
def test_weight_decay_exempts_biases_norms_and_embeddings(optimizer_name):
    cfg = _tiny_dual_axis_config()
    model, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(33))
    params = eqx.filter(model, eqx.is_inexact_array)
    # Set non-zero values on biases/norms/embeddings so weight decay would be observable if applied
    params = jax.tree_util.tree_map(lambda x: jnp.ones_like(x), params)

    tx, _ = train_module.setup_optimizers(
        base_learning_rate=1e-2,
        weight_decay=0.5,
        warmup_steps=0,
        num_steps=10,
        optimizer=optimizer_name,
    )
    opt_state = tx.init(params)
    zero_grads = jax.tree_util.tree_map(jnp.zeros_like, params)
    updates, _ = tx.update(zero_grads, opt_state, params)

    assert all(bool(jnp.all(jnp.isfinite(u))) for u in jax.tree_util.tree_leaves(updates))

    # Biases, norms, embeddings, scalars must receive exact 0 update under zero grads
    assert float(jnp.max(jnp.abs(updates.transformer.freq_pos_emb))) == 0.0
    assert float(jnp.max(jnp.abs(updates.transformer.layers.freq_attn_norm.weight))) == 0.0
    assert float(jnp.max(jnp.abs(updates.transformer.layers.freq_attn_norm.bias))) == 0.0
    assert float(jnp.max(jnp.abs(updates.transformer.layers.freq_ffn.in_proj.bias))) == 0.0
    assert float(jnp.max(jnp.abs(updates.dft_stem.backbone.freq_to_key.freq_bias))) == 0.0
    assert float(jnp.max(jnp.abs(updates.decoder.onset_head.bias))) == 0.0
    assert float(jnp.max(jnp.abs(updates.decoder.cond_gamma))) == 0.0

    # Hidden weight matrices and conv kernels (including blocks[0].skip_proj) MUST decay
    assert float(jnp.mean(jnp.abs(updates.transformer.layers.freq_attn.query_proj.weight))) > 0.0
    assert float(jnp.mean(jnp.abs(updates.dft_stem.backbone.blocks[0].conv1.weight))) > 0.0
    assert float(jnp.mean(jnp.abs(updates.dft_stem.backbone.blocks[0].skip_proj.weight))) > 0.0
    if optimizer_name == "adamw":
        assert float(jnp.mean(jnp.abs(updates.decoder.onset_head.weight))) > 0.0
    else:
        assert float(jnp.max(jnp.abs(updates.decoder.onset_head.weight))) == 0.0


def test_muon_mixed_validity_skip_step_preserves_skipped_member():
    """In a 2-member ensemble with grads_valid=[True, False], member 1 params & Muon state stay intact."""
    cfg = _tiny_dual_axis_config()

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    model_ens, _ = make_ens(jax.random.split(jax.random.PRNGKey(51), 2))
    params_ens = eqx.filter(change_fp_precision(model_ens, dtype=train_module.MODEL_DTYPE), eqx.is_inexact_array)

    tx, _ = train_module.setup_optimizers(
        base_learning_rate=1e-2,
        weight_decay=5e-3,
        warmup_steps=0,
        num_steps=10,
        optimizer="muon",
    )

    @eqx.filter_vmap
    def init_opt(p):
        return tx.init(p)

    opt_state_ens = init_opt(params_ens)

    # Member 0 gets valid finite grads; member 1 gets NaN grads
    grads_ens = jax.tree_util.tree_map(
        lambda x: jnp.stack(
            [
                jnp.full(x.shape[1:], 0.05, dtype=x.dtype),
                jnp.full(x.shape[1:], jnp.nan, dtype=x.dtype),
            ],
            axis=0,
        ),
        params_ens,
    )

    @eqx.filter_vmap
    def guarded_step(params, opt_state, grads):
        grads_valid = jnp.all(
            jnp.array([jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves(grads)])
        )

        def apply_step(_):
            updates, next_opt = tx.update(grads, opt_state, params)
            return eqx.apply_updates(params, updates), next_opt

        def skip_step(_):
            return params, opt_state

        return jax.lax.cond(grads_valid, apply_step, skip_step, operand=None)

    next_params_ens, next_opt_state_ens = guarded_step(params_ens, opt_state_ens, grads_ens)

    # Member 0 updated cleanly
    m0_diff = float(
        jnp.max(
            jnp.abs(
                next_params_ens.transformer.layers.freq_attn.query_proj.weight[0]
                - params_ens.transformer.layers.freq_attn.query_proj.weight[0]
            )
        )
    )
    assert m0_diff > 0.0
    assert int(next_opt_state_ens[1].inner_states["muon"].inner_state[0].count[0]) == 1

    # Member 1 skipped: params and Muon opt_state preserved exactly & strictly finite
    for p_before, p_after in zip(
        jax.tree_util.tree_leaves(params_ens), jax.tree_util.tree_leaves(next_params_ens)
    ):
        assert bool(jnp.all(jnp.isfinite(p_after[1])))
        assert bool(jnp.array_equal(p_before[1], p_after[1]))

    assert int(next_opt_state_ens[1].inner_states["muon"].inner_state[0].count[1]) == 0
    for s_before, s_after in zip(
        jax.tree_util.tree_leaves(opt_state_ens), jax.tree_util.tree_leaves(next_opt_state_ens)
    ):
        assert bool(jnp.all(jnp.isfinite(s_after[1])))
        assert bool(jnp.array_equal(s_before[1], s_after[1]))


def test_optimizer_cli_flag_defaults_and_validation():
    assert train_module.parse_args([]).optimizer == "muon"
    assert train_module.parse_args(["--optimizer", "muon"]).optimizer == "muon"
    assert train_module.parse_args(["--optimizer", "adamw"]).optimizer == "adamw"

    with pytest.raises(SystemExit):
        train_module.parse_args(["--optimizer", "sgd"])

    with pytest.raises(ValueError, match="Unknown optimizer"):
        train_module.setup_optimizers(
            base_learning_rate=1e-4,
            weight_decay=5e-3,
            warmup_steps=0,
            num_steps=10,
            optimizer="sgd",
        )


def test_muon_lr_multiplier_scales_muon_partition_and_keeps_adam_at_base_lr():
    assert train_module.DEFAULT_MUON_LR_MULTIPLIER == 30.0

    # Returned schedule reflects Muon peak LR for muon and base LR for adamw
    _, muon_sched = train_module.setup_optimizers(
        base_learning_rate=1e-4,
        weight_decay=0.0,
        warmup_steps=10,
        num_steps=100,
        optimizer="muon",
    )
    _, adam_sched = train_module.setup_optimizers(
        base_learning_rate=1e-4,
        weight_decay=0.0,
        warmup_steps=10,
        num_steps=100,
        optimizer="adamw",
    )
    assert np.isclose(float(muon_sched(10)), 1e-4 * train_module.DEFAULT_MUON_LR_MULTIPLIER, rtol=1e-6)
    assert np.isclose(float(adam_sched(10)), 1e-4, rtol=1e-6)

    # Comparing multiplier=1.0 vs default (30.0): Muon updates scale by 30x, Adam updates stay identical
    cfg = _tiny_dual_axis_config()
    model, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(77))
    params = eqx.filter(model, eqx.is_inexact_array)
    grads = jax.tree_util.tree_map(
        lambda x: jax.random.normal(jax.random.PRNGKey(78), x.shape, dtype=jnp.float32) * 1e-3,
        params,
    )

    tx_1x, _ = train_module.setup_optimizers(
        base_learning_rate=1e-4,
        weight_decay=0.0,
        warmup_steps=0,
        num_steps=10,
        optimizer="muon",
        muon_lr_multiplier=1.0,
    )
    tx_def, _ = train_module.setup_optimizers(
        base_learning_rate=1e-4,
        weight_decay=0.0,
        warmup_steps=0,
        num_steps=10,
        optimizer="muon",
    )
    upd_1x, _ = tx_1x.update(grads, tx_1x.init(params), params)
    upd_def, _ = tx_def.update(grads, tx_def.init(params), params)

    # Muon-routed matrices scale by DEFAULT_MUON_LR_MULTIPLIER
    for getter in (
        lambda u: u.transformer.layers.freq_attn.query_proj.weight,
        lambda u: u.dft_stem.backbone.blocks[0].conv1.weight,
        lambda u: u.dft_stem.backbone.freq_to_key.freq_weight,
    ):
        u1 = np.asarray(getter(upd_1x))
        ud = np.asarray(getter(upd_def))
        assert float(np.max(np.abs(u1))) > 0.0
        np.testing.assert_allclose(ud, u1 * train_module.DEFAULT_MUON_LR_MULTIPLIER, rtol=1e-5, atol=1e-8)

    # Adam-routed leaves stay pinned to base_learning_rate
    for getter in (
        lambda u: u.decoder.onset_head.weight,
        lambda u: u.decoder.onset_head.bias,
        lambda u: u.transformer.freq_pos_emb,
        lambda u: u.transformer.layers.freq_attn_norm.weight,
    ):
        u1 = np.asarray(getter(upd_1x))
        ud = np.asarray(getter(upd_def))
        assert float(np.max(np.abs(u1))) > 0.0
        np.testing.assert_allclose(ud, u1, rtol=1e-6, atol=1e-8)

    for bad in (0.0, -2.0, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="muon_lr_multiplier"):
            train_module.setup_optimizers(
                base_learning_rate=1e-4,
                weight_decay=5e-3,
                warmup_steps=0,
                num_steps=10,
                optimizer="muon",
                muon_lr_multiplier=bad,
            )


def test_muon_end_to_end_train_loop_with_lax_cond_and_vmap_ensemble():
    """Verify train.train() flattens/unflattens Muon opt_state cleanly inside lax.cond + vmap."""
    cfg = _tiny_dual_axis_config()

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    model_ens, state_ens = make_ens(jax.random.split(jax.random.PRNGKey(41), 1))
    model_ens = change_fp_precision(model_ens, dtype=train_module.MODEL_DTYPE)
    tx, schedule = train_module.setup_optimizers(
        base_learning_rate=1e-3,
        weight_decay=5e-3,
        warmup_steps=0,
        num_steps=2,
        optimizer="muon",
    )

    @eqx.filter_vmap
    def init_opt(m):
        return tx.init(eqx.filter(m, eqx.is_inexact_array))

    opt_state_ens = init_opt(model_ens)
    rope = precompute_frequencies(cfg["dual_axis_dim"] // cfg["dual_axis_heads"], 64)
    device_mesh = jax.experimental.mesh_utils.create_device_mesh((len(jax.devices()),))

    class _DummyWriter:
        def add_scalar(self, *args, **kwargs):
            pass

        def add_figure(self, *args, **kwargs):
            pass

        def flush(self):
            pass

    class _DummyCkptManager:
        def latest_step(self):
            return None

        def should_save(self, step):
            return False

    def _batch_iter():
        audio = np.zeros((2, 2, 200), dtype=np.float32)
        events = np.zeros((2, 10, PACKED_TARGET_DIM), dtype=np.float32)
        while True:
            yield (events, audio)

    updated_model, _, updated_opt_state = train_module.train(
        _DummyWriter(),
        model_ens,
        state_ens,
        tx,
        _batch_iter(),
        opt_state_ens,
        _DummyCkptManager(),
        learning_rate_schedule=schedule,
        device_mesh=device_mesh,
        rope_freqs=rope,
        num_model_output_frames=10,
        testset_dirs={},
        num_steps=2,
        print_every=10,
        key=jax.random.PRNGKey(42),
        testset_loss_every=10,
        minibatch_size=2,
    )
    model_leaves = jax.tree_util.tree_leaves(eqx.filter(updated_model, eqx.is_inexact_array))
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in model_leaves)
    muon_count = updated_opt_state[1].inner_states["muon"].inner_state[0].count
    assert int(np.asarray(muon_count).reshape(-1)[0]) == 2


def test_lr_logging_uses_optimizer_update_count_and_logs_partition_scalars():
    """Verify resume warmup LR logging tracks optimizer update count (not global step) and logs both partitions."""
    cfg = _tiny_dual_axis_config()

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    model_ens, state_ens = make_ens(jax.random.split(jax.random.PRNGKey(81), 1))
    model_ens = change_fp_precision(model_ens, dtype=train_module.MODEL_DTYPE)
    tx, muon_schedule = train_module.setup_optimizers(
        base_learning_rate=1e-4,
        weight_decay=5e-3,
        warmup_steps=10,
        num_steps=100,
        optimizer="muon",
    )
    adam_schedule = train_module.create_learning_rate_schedule(1e-4, 10, 90)

    @eqx.filter_vmap
    def init_opt(m):
        return tx.init(eqx.filter(m, eqx.is_inexact_array))

    opt_state_ens = init_opt(model_ens)
    assert train_module.extract_optimizer_update_count(opt_state_ens, 0) == 0

    rope = precompute_frequencies(cfg["dual_axis_dim"] // cfg["dual_axis_heads"], 64)
    device_mesh = jax.experimental.mesh_utils.create_device_mesh((len(jax.devices()),))

    recorded = {}

    class _RecordingWriter:
        def add_scalar(self, tag, value, step):
            recorded.setdefault(tag, []).append((int(step), float(value)))

        def add_figure(self, *args, **kwargs):
            pass

        def flush(self):
            pass

    class _ResumedCkptManager:
        def latest_step(self):
            return 50

        def should_save(self, step):
            return False

    def _batch_iter():
        audio = np.zeros((2, 2, 200), dtype=np.float32)
        events = np.zeros((2, 10, PACKED_TARGET_DIM), dtype=np.float32)
        while True:
            yield (events, audio)

    _, _, updated_opt_state = train_module.train(
        _RecordingWriter(),
        model_ens,
        state_ens,
        tx,
        _batch_iter(),
        opt_state_ens,
        _ResumedCkptManager(),
        learning_rate_schedule=muon_schedule,
        adam_learning_rate_schedule=adam_schedule,
        device_mesh=device_mesh,
        rope_freqs=rope,
        num_model_output_frames=10,
        testset_dirs={},
        num_steps=52,
        print_every=1,
        key=jax.random.PRNGKey(82),
        testset_loss_every=100,
        minibatch_size=2,
    )
    assert train_module.extract_optimizer_update_count(updated_opt_state, 0) == 2

    # Global steps 51 and 52 executed optimizer updates 0 and 1 (restarted warmup), not schedule(51)/schedule(52)
    assert recorded["train/learning_rate"] == recorded["train/learning_rate_muon"]
    assert len(recorded["train/learning_rate_muon"]) == 2
    assert len(recorded["train/learning_rate_adam"]) == 2
    for idx, expected_step in enumerate((51, 52)):
        step_m, val_m = recorded["train/learning_rate_muon"][idx]
        step_a, val_a = recorded["train/learning_rate_adam"][idx]
        assert step_m == expected_step and step_a == expected_step
        assert np.isclose(val_m, float(muon_schedule(idx)), rtol=1e-6, atol=1e-9)
        assert np.isclose(val_a, float(adam_schedule(idx)), rtol=1e-6, atol=1e-9)

