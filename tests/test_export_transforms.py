"""Export-only CoreML transformations (`export_transforms.py`).

The transformed model must compute the same function as the trained one -- these
rewrites only change how the graph is shaped for Core ML -- and must never touch
the model it was given (training and checkpoints are unaffected).
"""
from __future__ import annotations

import sys
import types

try:
    import modelutil  # noqa: F401
except ImportError:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from export import COREML_OUTPUT_NAMES, export_model_to_coreml, export_model_to_stablehlo
from export_transforms import (
    ExportDualAxisLayer,
    ExportDualAxisTransformerStack,
    ExportSelfAttention,
    attn_res_prepare_fp16_safe,
    calculate_rope_interleaved,
    calculate_rope_rotate_half,
    fp32_input_region,
    fp32_input_region_selector,
    prepare_model_for_coreml_export,
    rotate_half_permutation,
)
from infer import change_fp_precision, get_model_attention_size
from model import (
    BatchedSelfAttention,
    DualAxisLayer,
    DualAxisTransformerStack,
    OutputSequenceGenerator,
    SelfAttention,
    _attn_res_prepare,
    model_config,
)
from rope import calculate_rope, precompute_frequencies

HEADS = ("onset", "offset", "frame", "velocity", "pedal")


def _dual_axis_config(**overrides):
    cfg = dict(model_config)
    cfg.update(
        stem="dft-multires",
        backbone="dual-axis",
        sample_rate=1600,
        dft_n_fft=64,
        dft_short_n_fft=32,
        dft_hop_length=20,
        dft_n_bins=24,
        dft_short_n_bins=16,
        dft_fmin=27.5,
        dft_fmax=800.0,
        dft_backbone_channels=[8, 12],
        dual_axis_dim=16,
        dual_axis_heads=2,
        num_dual_axis_layers=2,
        dual_axis_ffn_expansion=2.0,
        dual_axis_dropout_rate=0.0,
        dual_axis_max_freq_downsamples=2,
        sdd_rate=0.0,
    )
    cfg.update(overrides)
    return cfg


def _transformer_config(**overrides):
    cfg = dict(model_config)
    cfg.update(
        stem="dft",
        backbone="transformer",
        transformer_hidden_dim=16,
        dft_hop_length=10,
        dft_n_fft=64,
        dft_n_bins=16,
        dft_backbone_channels=[4, 8],
        num_transformer_layers=2,
        num_transformer_heads=2,
        attention_size=8,
        transformer_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    cfg.update(overrides)
    return cfg


def _make(cfg, seed):
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(seed))
    return eqx.nn.inference_mode(model), state


def _with_nonzero_v2_params(model, seed: int = 99):
    """Populate realistic non-zero Dual-Axis v2 freq_rel_bias, queries, and value gains."""
    k_bias, k_queries, k_gains = jax.random.split(jax.random.PRNGKey(seed), 3)
    rel_bias = jax.random.normal(k_bias, model.transformer.layers.freq_rel_bias.shape) * 0.5
    q_keys = jax.random.split(k_queries, len(model.transformer.depth_attn_queries))
    queries = tuple(
        jax.random.normal(k, q.shape) * 0.5
        for k, q in zip(q_keys, model.transformer.depth_attn_queries)
    )
    g_keys = jax.random.split(k_gains, len(model.transformer.depth_attn_value_gains))
    gains = tuple(
        jax.random.normal(k, g.shape) * 1.2
        for k, g in zip(g_keys, model.transformer.depth_attn_value_gains)
    )
    model = eqx.tree_at(lambda m: m.transformer.layers.freq_rel_bias, model, rel_bias)
    model = eqx.tree_at(lambda m: m.transformer.depth_attn_queries, model, queries)
    model = eqx.tree_at(lambda m: m.transformer.depth_attn_value_gains, model, gains)
    return model


def _predict(model, state, x, rope):
    return model.predict(state, x, rope, unroll_transformer=True, use_fft_stft=False, attention_implementation="xla")[1]


# -- RoPE reparametrisation -----------------------------------------------------


def test_rotate_half_permutation_is_evens_then_odds_per_head():
    perm = rotate_half_permutation(num_heads=2, head_dim=6)
    np.testing.assert_array_equal(perm, [0, 2, 4, 1, 3, 5, 6, 8, 10, 7, 9, 11])
    with pytest.raises(ValueError):
        rotate_half_permutation(num_heads=1, head_dim=5)


def test_rotate_half_rope_of_permuted_input_is_permuted_interleaved_rope():
    head_dim, seq = 8, 12
    rope = precompute_frequencies(head_dim, 32)
    x = jax.random.normal(jax.random.PRNGKey(0), (seq, 3, head_dim))
    perm = rotate_half_permutation(1, head_dim)

    expected = calculate_rope(x, rope)[..., perm]
    # rotate-half wants (..., seq, head_dim): heads first.
    got = calculate_rope_rotate_half(jnp.transpose(x[..., perm], (1, 0, 2)), rope)
    np.testing.assert_allclose(np.transpose(got, (1, 0, 2)), expected, rtol=1e-6, atol=1e-6)


def test_layout_agnostic_interleaved_rope_matches_rope_module():
    rope = precompute_frequencies(8, 32)
    x = jax.random.normal(jax.random.PRNGKey(1), (10, 2, 8))
    got = calculate_rope_interleaved(jnp.transpose(x, (1, 0, 2)), rope)
    np.testing.assert_allclose(np.transpose(got, (1, 0, 2)), calculate_rope(x, rope), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("rope_layout", ["half", "interleaved"])
@pytest.mark.parametrize("with_rope", [True, False])
def test_batched_attention_is_reproduced(rope_layout, with_rope):
    attn = BatchedSelfAttention(input_size=16, output_size=16, num_heads=2, head_dim=8, key=jax.random.PRNGKey(2))
    export_attn = prepare_model_for_coreml_export(attn, rope_layout=rope_layout)
    assert isinstance(export_attn, ExportSelfAttention)
    rope = precompute_frequencies(8, 32) if with_rope else None
    x = jax.random.normal(jax.random.PRNGKey(3), (5, 12, 16))
    np.testing.assert_allclose(
        export_attn(x, rope), attn(x, rope, attention_implementation="xla"), rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("rope_layout", ["half", "interleaved"])
def test_unbatched_attention_is_reproduced(rope_layout):
    attn = SelfAttention(input_size=16, output_size=16, num_heads=2, head_dim=8, key=jax.random.PRNGKey(4))
    export_attn = prepare_model_for_coreml_export(attn, rope_layout=rope_layout)
    rope = precompute_frequencies(8, 32)
    x = jax.random.normal(jax.random.PRNGKey(5), (12, 16))
    np.testing.assert_allclose(
        export_attn(inputs=x, rope_freqs=rope), attn(inputs=x, rope_freqs=rope, attention_implementation="xla"),
        rtol=1e-5, atol=1e-5,
    )


def test_float16_attention_keeps_the_float32_attention_core():
    """Like the training modules: fp16 Q/K/V are upcast for the attention itself."""
    attn = change_fp_precision(
        BatchedSelfAttention(input_size=16, output_size=16, num_heads=2, head_dim=8, key=jax.random.PRNGKey(6)),
        jnp.float16,
    )
    export_attn = prepare_model_for_coreml_export(attn, rope_layout="interleaved")
    x = jax.random.normal(jax.random.PRNGKey(7), (3, 10, 16)).astype(jnp.float16)
    rope = precompute_frequencies(8, 32)
    got = export_attn(x, rope)
    assert got.dtype == jnp.float16
    np.testing.assert_allclose(
        np.asarray(got, np.float32),
        np.asarray(attn(x, rope, attention_implementation="xla"), np.float32),
        rtol=2e-3, atol=2e-3,
    )


@pytest.mark.parametrize("rope_layout", ["half", "interleaved"])
@pytest.mark.parametrize("with_rope", [True, False])
def test_batched_attention_with_attn_bias_is_reproduced(rope_layout, with_rope):
    attn = BatchedSelfAttention(input_size=16, output_size=16, num_heads=2, head_dim=8, key=jax.random.PRNGKey(21))
    export_attn = prepare_model_for_coreml_export(attn, rope_layout=rope_layout)
    rope = precompute_frequencies(8, 32) if with_rope else None
    x = jax.random.normal(jax.random.PRNGKey(22), (5, 12, 16))
    bias = jax.random.normal(jax.random.PRNGKey(23), (1, 2, 12, 12)) * 1.5

    expected = attn(x, rope, attn_bias=bias, attention_implementation="xla")
    got = export_attn(x, rope, attn_bias=bias)
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)

    # Guard against silently dropping attn_bias.
    unbiased = export_attn(x, rope, attn_bias=None)
    assert float(jnp.max(jnp.abs(got - unbiased))) > 1e-2


def test_bfloat16_attention_matches_xla_precision():
    """BF16 attention gives approximate output parity with JAX XLA dot_product_attention
    (both compute scores & softmax in fp32; JAX XLA rounds softmax probabilities to bf16
    before weights @ v whereas export keeps weights @ v in fp32 before casting back)."""
    attn = change_fp_precision(
        BatchedSelfAttention(input_size=16, output_size=16, num_heads=2, head_dim=8, key=jax.random.PRNGKey(24)),
        jnp.bfloat16,
    )
    export_attn = prepare_model_for_coreml_export(attn, rope_layout="half")
    x = jax.random.normal(jax.random.PRNGKey(25), (3, 10, 16)).astype(jnp.bfloat16)
    rope = precompute_frequencies(8, 32)
    bias = (jax.random.normal(jax.random.PRNGKey(26), (1, 2, 10, 10)) * 0.5).astype(jnp.bfloat16)
    got = export_attn(x, rope, attn_bias=bias)
    want = attn(x, rope, attn_bias=bias, attention_implementation="xla")
    assert got.dtype == jnp.bfloat16
    np.testing.assert_allclose(
        np.asarray(got, np.float32), np.asarray(want, np.float32), rtol=1e-2, atol=1e-2
    )


def test_attn_res_fp16_safe_prepare_matches_fp32_and_avoids_fp16_overflow():
    """Overflow-safe Norm-AttnRes prepare matches model._attn_res_prepare in fp32
    and stays overflow-/NaN-free in pure fp16 across realistic & heterogeneous magnitudes."""
    q = jax.random.normal(jax.random.PRNGKey(30), (6, 128), dtype=jnp.float32) * 0.2
    theta = jax.random.normal(jax.random.PRNGKey(32), (128,), dtype=jnp.float32) * 1.5
    gain = jnp.asarray(1.0, dtype=jnp.float32) + jnp.asarray(0.5, dtype=jnp.float32) * jnp.tanh(theta)
    base = jax.random.normal(jax.random.PRNGKey(31), (8, 16, 128), dtype=jnp.float32)

    # Uniformly scaled activations + heterogeneous spike channel [500, 1, ..., 1] (500:1 ratio)
    hetero = jnp.ones((4, 8, 128), dtype=jnp.float32).at[..., 0].set(500.0)
    cases = [(f"amp={amp}", base * amp) for amp in (0.0, 1e-4, 1.0, 500.0, 15000.0)]
    cases.append(("hetero_500_to_1", hetero))
    for label, v in cases:
        ref_val, ref_logits = _attn_res_prepare(v, q, theta)
        got_val_f32, got_logits_f32 = attn_res_prepare_fp16_safe(v, q, gain)
        np.testing.assert_allclose(
            np.asarray(got_val_f32), np.asarray(ref_val), rtol=1e-5, atol=1e-5, err_msg=f"val/{label}"
        )
        np.testing.assert_allclose(
            np.asarray(got_logits_f32), np.asarray(ref_logits), rtol=1e-5, atol=1e-5, err_msg=f"logits/{label}"
        )

        # Directly exercise production attn_res_prepare_fp16_safe in pure FP16 arithmetic
        got_val_f16, got_logits_f16 = attn_res_prepare_fp16_safe(
            v.astype(jnp.float16), q.astype(jnp.float16), gain.astype(jnp.float16), compute_dtype=jnp.float16
        )
        assert got_val_f16.dtype == jnp.float16 and got_logits_f16.dtype == jnp.float16
        assert bool(jnp.all(jnp.isfinite(got_val_f16))), f"non-finite pure-fp16 value at {label}"
        assert bool(jnp.all(jnp.isfinite(got_logits_f16))), f"non-finite pure-fp16 logits at {label}"
        np.testing.assert_allclose(
            np.asarray(got_val_f16, np.float32), np.asarray(ref_val, np.float32), rtol=2e-2, atol=2e-2, err_msg=f"val16/{label}"
        )
        np.testing.assert_allclose(
            np.asarray(got_logits_f16, np.float32), np.asarray(ref_logits, np.float32), rtol=2e-2, atol=2e-2, err_msg=f"logits16/{label}"
        )

    # Verify the naive formula genuinely overflows in pure fp16 at amp=500 (matching real v0.3.0).
    v_large_f16 = (base * 500.0).astype(jnp.float16)
    assert not bool(jnp.all(jnp.isfinite(jnp.square(v_large_f16))))


# -- whole models -----------------------------------------------------------------


@pytest.mark.parametrize("rope_layout", ["half", "interleaved"])
@pytest.mark.parametrize("make_cfg,seconds", [(_dual_axis_config, 0.25), (_transformer_config, 0.05)])
def test_transformed_model_matches_the_trained_model(make_cfg, seconds, rope_layout):
    cfg = make_cfg()
    model, state = _make(cfg, 11)
    x = jax.random.normal(jax.random.PRNGKey(12), (2, int(cfg["sample_rate"] * seconds))) * 0.1
    rope = precompute_frequencies(get_model_attention_size(model), 256)

    transformed = prepare_model_for_coreml_export(model, rope_layout=rope_layout)
    expected = _predict(model, state, x, rope)
    got = _predict(transformed, state, x, rope)
    for head in HEADS:
        np.testing.assert_allclose(getattr(got, head), getattr(expected, head), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("rope_layout", ["half", "interleaved"])
def test_dual_axis_v2_nonzero_freq_rel_bias_and_attn_res_parity(rope_layout):
    """Dual-Axis v2 with non-zero freq_rel_bias & depth_attn_queries matches JAX exactly
    and exports cleanly to StableHLO with zero gather/while/custom_call/rank-5 ops."""
    cfg = _dual_axis_config(dual_axis_version=2)
    model, state = _make(cfg, 41)
    model = _with_nonzero_v2_params(model, seed=42)
    x = jax.random.normal(jax.random.PRNGKey(43), (2, int(cfg["sample_rate"] * 0.25))) * 0.1
    rope = precompute_frequencies(get_model_attention_size(model), 256)

    transformed = prepare_model_for_coreml_export(model, rope_layout=rope_layout)
    assert isinstance(model.transformer, DualAxisTransformerStack)
    assert isinstance(model.transformer.layers, DualAxisLayer)
    assert isinstance(transformed.transformer, ExportDualAxisTransformerStack)
    assert isinstance(transformed.transformer.layers, ExportDualAxisLayer)
    assert isinstance(transformed.transformer.layers.freq_attn, ExportSelfAttention)
    assert isinstance(transformed.transformer.layers.time_attn, ExportSelfAttention)

    expected = _predict(model, state, x, rope)
    got = _predict(transformed, state, x, rope)
    for head in HEADS:
        np.testing.assert_allclose(getattr(got, head), getattr(expected, head), rtol=1e-5, atol=1e-5)

    # Explicitly prove freq_rel_bias is active (not dropped or zeroed).
    zero_bias_model = eqx.tree_at(
        lambda m: m.transformer.layers.freq_rel_bias,
        model,
        jnp.zeros_like(model.transformer.layers.freq_rel_bias),
    )
    zero_bias_got = _predict(prepare_model_for_coreml_export(zero_bias_model, rope_layout=rope_layout), state, x, rope)
    max_bias_effect = max(
        float(jnp.max(jnp.abs(getattr(got, head) - getattr(zero_bias_got, head)))) for head in HEADS
    )
    assert max_bias_effect > 1e-2

    # Explicitly prove depth_attn_queries is active (not dropped or zeroed).
    zero_q_model = eqx.tree_at(
        lambda m: m.transformer.depth_attn_queries,
        model,
        tuple(jnp.zeros_like(q) for q in model.transformer.depth_attn_queries),
    )
    zero_q_got = _predict(prepare_model_for_coreml_export(zero_q_model, rope_layout=rope_layout), state, x, rope)
    max_q_effect = max(
        float(jnp.max(jnp.abs(getattr(got, head) - getattr(zero_q_got, head)))) for head in HEADS
    )
    assert max_q_effect > 1e-2

    # Explicitly prove depth_attn_value_gains is active (not dropped or zeroed).
    zero_g_model = eqx.tree_at(
        lambda m: m.transformer.depth_attn_value_gains,
        model,
        tuple(jnp.zeros_like(g) for g in model.transformer.depth_attn_value_gains),
    )
    zero_g_got = _predict(prepare_model_for_coreml_export(zero_g_model, rope_layout=rope_layout), state, x, rope)
    max_g_effect = max(
        float(jnp.max(jnp.abs(getattr(got, head) - getattr(zero_g_got, head)))) for head in HEADS
    )
    assert max_g_effect > 1e-2

    if rope_layout == "half":
        kwargs = dict(sample_rate=cfg["sample_rate"], duration=0.25, max_pos=64, dtype=jnp.float16)
        legacy, _ = export_model_to_stablehlo(model, state, optimize=False, **kwargs)
        optimized, _ = export_model_to_stablehlo(model, state, optimize=True, **kwargs)
        opt_mlir = optimized.mlir_module()
        assert "stablehlo.while" not in opt_mlir
        assert "stablehlo.custom_call" not in opt_mlir
        assert "stablehlo.fft" not in opt_mlir
        assert "stablehlo.scatter" not in opt_mlir
        assert "stablehlo.gather" not in opt_mlir
        rank5_opt = sum(
            1 for line in opt_mlir.splitlines()
            if "tensor<" in line and any(t.count("x") >= 5 for t in line.split("tensor<")[1:])
        )
        assert rank5_opt == 0

        x_f16 = x.astype(jnp.float16)
        leg_out, opt_out = legacy.call(x_f16), optimized.call(x_f16)
        for head in HEADS:
            a = np.asarray(getattr(leg_out, head), np.float32)
            b = np.asarray(getattr(opt_out, head), np.float32)
            assert np.all(np.isfinite(b)), head
            np.testing.assert_allclose(a, b, atol=1e-2)


def test_dual_axis_v1_legacy_parity_and_stablehlo_export():
    """Legacy Dual-Axis v1 (no freq_rel_bias, no AttnRes) keeps exact parity and clean export."""
    cfg = _dual_axis_config(dual_axis_version=1)
    model, state = _make(cfg, 44)
    assert model.transformer.depth_attn_queries is None
    assert model.transformer.layers.freq_rel_bias is None
    x = jax.random.normal(jax.random.PRNGKey(45), (2, int(cfg["sample_rate"] * 0.25))) * 0.1
    rope = precompute_frequencies(get_model_attention_size(model), 256)

    transformed = prepare_model_for_coreml_export(model)
    assert isinstance(transformed.transformer, DualAxisTransformerStack)
    assert isinstance(transformed.transformer.layers.time_attn, ExportSelfAttention)
    expected = _predict(model, state, x, rope)
    got = _predict(transformed, state, x, rope)
    for head in HEADS:
        np.testing.assert_allclose(getattr(got, head), getattr(expected, head), rtol=1e-5, atol=1e-5)

    optimized, _ = export_model_to_stablehlo(
        model, state, sample_rate=cfg["sample_rate"], duration=0.25, max_pos=64, dtype=jnp.float16, optimize=True
    )
    opt_mlir = optimized.mlir_module()
    assert "stablehlo.while" not in opt_mlir
    assert "stablehlo.custom_call" not in opt_mlir
    assert "stablehlo.gather" not in opt_mlir
    out = optimized.call(x.astype(jnp.float16))
    for head in HEADS:
        assert np.all(np.isfinite(np.asarray(getattr(out, head), np.float32))), head


def test_transform_does_not_touch_the_trained_model():
    """Training state and checkpoint layout are unaffected: the input pytree keeps
    its structure, module types and (unpermuted) weights."""
    model, _ = _make(_dual_axis_config(), 13)
    structure = jax.tree_util.tree_structure(model)
    leaves = [np.asarray(leaf).copy() for leaf in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))]

    transformed = prepare_model_for_coreml_export(model)

    assert jax.tree_util.tree_structure(model) == structure
    assert isinstance(model.transformer.layers.time_attn, BatchedSelfAttention)
    assert isinstance(transformed.transformer.layers.time_attn, ExportSelfAttention)
    for before, after in zip(leaves, jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))):
        np.testing.assert_array_equal(before, np.asarray(after))
    # Layer-stacked weights are permuted along the output-feature axis only.
    q_before = model.transformer.layers.time_attn.query_proj.weight
    q_after = transformed.transformer.layers.time_attn.query_proj.weight
    assert q_after.shape == q_before.shape
    perm = rotate_half_permutation(model.transformer.layers.time_attn.num_heads,
                                   model.transformer.layers.time_attn.head_dim)
    np.testing.assert_array_equal(q_after, q_before[:, perm, :])


def test_stablehlo_export_of_transformed_model_has_no_rank5_or_strided_ops():
    cfg = _dual_axis_config()
    model, state = _make(cfg, 14)
    kwargs = dict(sample_rate=cfg["sample_rate"], duration=0.25, max_pos=64, dtype=jnp.float16)
    legacy, _ = export_model_to_stablehlo(model, state, **kwargs)
    optimized, _ = export_model_to_stablehlo(model, state, optimize=True, **kwargs)

    def rank5(text):
        return sum(1 for line in text.splitlines() if "tensor<" in line and any(
            t.count("x") >= 5 for t in line.split("tensor<")[1:]))

    legacy_mlir, optimized_mlir = legacy.mlir_module(), optimized.mlir_module()
    assert rank5(optimized_mlir) < rank5(legacy_mlir)
    assert "stablehlo.custom_call" not in optimized_mlir

    x = (jax.random.normal(jax.random.PRNGKey(15), (2, 400)) * 0.1).astype(jnp.float16)
    a, b = legacy.call(x), optimized.call(x)
    for head in HEADS:
        np.testing.assert_allclose(
            np.asarray(getattr(a, head), np.float32), np.asarray(getattr(b, head), np.float32), atol=1e-2
        )


# -- Core ML ---------------------------------------------------------------------------


def _mil_program(optimize, seed=16, fp16_compute=True, dual_axis_version=2):
    """The Core ML MIL program after the export pass pipeline (no compilation)."""
    ct = pytest.importorskip("coremltools")
    pytest.importorskip("stablehlo_coreml")
    from coremltools.converters.mil.mil.passes.pass_pipeline import PassPipelineManager
    from stablehlo_coreml import convert

    from export import build_coreml_pass_pipeline

    cfg = _dual_axis_config(dual_axis_version=dual_axis_version)
    model, state = _make(cfg, seed)
    if dual_axis_version >= 2:
        model = _with_nonzero_v2_params(model, seed=seed + 100)
    _, hlo = export_model_to_stablehlo(
        model, state, sample_rate=cfg["sample_rate"], duration=0.25, max_pos=64,
        dtype=jnp.float16 if fp16_compute else jnp.float32, optimize=optimize,
    )
    program = convert(hlo, minimum_deployment_target=ct.target.iOS18)
    if optimize is None:
        return program
    PassPipelineManager.apply_pipeline(
        program, build_coreml_pass_pipeline(optimize=optimize, fp16_compute=fp16_compute)
    )
    return program


def _ops(program):
    def walk(block):
        for op in block.operations:
            yield op
            for nested in op.blocks:
                yield from walk(nested)

    return [op for op in walk(program.functions["main"]) if op.op_type != "const"]


def test_fp32_input_region_is_the_stft_front_end():
    """The region reachable from the (fp16) input through fp32 values is the
    STFT: the upcast of the samples, the DFT convolutions, the mel filterbank
    matmul and the log magnitude -- and nothing of the network behind the stem's
    cast to the backbone dtype."""
    program = _mil_program(optimize=None)
    from coremltools.converters.mil.mil import types as mil_types

    region = fp32_input_region(program.functions["main"])
    region_types = {op.op_type for op in region}
    assert "conv" in region_types
    assert "log" in region_types
    assert not region_types & {"scaled_dot_product_attention", "softmax", "rsqrt", "gelu"}
    for op in region:
        assert all(out.dtype == mil_types.fp32 for out in op.outputs)
    # The region is closed off by casts to fp16.
    exits = [
        child
        for op in region
        for out in op.outputs
        for child in out.child_ops
        if child not in region
    ]
    assert exits and all(op.op_type == "cast" and op.outputs[0].dtype == mil_types.fp16 for op in exits)


def test_fp32_input_region_selector_answers_per_function():
    program = _mil_program(optimize=None)
    select = fp32_input_region_selector()
    ops = _ops(program)
    region = fp32_input_region(program.functions["main"])
    assert [select(op) for op in ops] == [op not in region for op in ops]
    assert len(select.regions) == 1


@pytest.mark.parametrize("dual_axis_version", [1, 2])
def test_optimized_pipeline_fuses_and_keeps_only_the_stft_in_fp32(dual_axis_version):
    ops = _ops(_mil_program(optimize=True, dual_axis_version=dual_axis_version))
    from coremltools.converters.mil.mil import types as mil_types
    from export import build_coreml_pass_pipeline

    pipeline = build_coreml_pass_pipeline(optimize=True)
    has_ln_fusion = "common::fuse_layernorm" in pipeline.passes
    has_linear_fusion = "common::fuse_matmul_to_linear" in pipeline.passes

    op_types = [op.op_type for op in ops]
    assert "scaled_dot_product_attention" in op_types
    assert "gather" not in op_types
    num_layers = _dual_axis_config(dual_axis_version=dual_axis_version)["num_dual_axis_layers"]
    assert op_types.count("scaled_dot_product_attention") == 2 * num_layers
    if has_ln_fusion:
        assert "layer_norm" in op_types
        if dual_axis_version == 1:
            assert "rsqrt" not in op_types
        else:
            # Only AttnRes's L+1 depth RMSNorms keep an rsqrt; all LayerNorms are fused.
            assert op_types.count("rsqrt") == num_layers + 1
        # Just the stem's two casts (fp16 input -> fp32 STFT -> fp16 network).
        assert op_types.count("cast") == 2
        for op in ops:
            if op.op_type in ("layer_norm", "scaled_dot_product_attention", "gelu", "softmax"):
                assert op.outputs[0].dtype == mil_types.fp16, op.op_type
    if has_linear_fusion:
        assert "linear" in op_types
        assert len([op for op in ops if op.op_type == "linear"]) > 2
        if has_ln_fusion:
            # With fp16 lowering enabled, the only fp32 dense layers are the two STFT filterbanks.
            fp32_linears = [op for op in ops if op.op_type == "linear" and op.outputs[0].dtype == mil_types.fp32]
            assert len(fp32_linears) == 2
    first_convs = [op for op in ops if op.op_type == "conv"][:2]
    assert all(op.outputs[0].dtype == mil_types.fp32 for op in first_convs)


def test_optimized_float32_export_keeps_float32_compute():
    ops = _ops(_mil_program(optimize=True, fp16_compute=False))
    from coremltools.converters.mil.mil import types as mil_types
    from export import build_coreml_pass_pipeline

    pipeline = build_coreml_pass_pipeline(optimize=True, fp16_compute=False)
    assert "common::add_fp16_cast" not in pipeline.passes
    if "common::fuse_layernorm" in pipeline.passes:
        assert "layer_norm" in [op.op_type for op in ops]
    assert all(op.outputs[0].dtype != mil_types.fp16 for op in ops if op.op_type != "cast")


def test_legacy_pipeline_keeps_the_original_graph():
    op_types = [op.op_type for op in _ops(_mil_program(optimize=False))]
    assert "layer_norm" not in op_types
    assert "rsqrt" in op_types
    assert op_types.count("cast") > 2


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML MLModel.predict requires macOS")
@pytest.mark.parametrize(
    "optimize,compute_units,atol",
    [
        (False, "CPU_ONLY", 2e-2),
        (True, "CPU_AND_GPU", 2e-2),
        # The optimised export computes in fp16 everywhere but the STFT, including
        # the attention core that JAX upcasts to fp32; the CPU really computes in
        # fp16 there, so single probabilities of this random model move by up to ~0.1.
        (True, "CPU_ONLY", 0.15),
    ],
)
def test_coreml_export_matches_jax(optimize, compute_units, atol):
    ct = pytest.importorskip("coremltools")
    pytest.importorskip("stablehlo_coreml")
    cfg = _dual_axis_config()
    model, state = _make(cfg, 18)
    model = _with_nonzero_v2_params(model, seed=118)
    cml = export_model_to_coreml(
        model, state, sample_rate=cfg["sample_rate"], duration=0.25, max_pos=64, dtype=jnp.float16,
        save_path=None, compute_units=getattr(ct.ComputeUnit, compute_units), optimize=optimize,
    )
    x = (np.random.default_rng(19).normal(size=(2, 400)) * 0.1).astype(np.float16)
    rope = precompute_frequencies(get_model_attention_size(model), 64)
    expected = _predict(
        change_fp_precision(model, jnp.float32), change_fp_precision(state, jnp.float32),
        jnp.asarray(x, jnp.float32), rope,
    )
    pred = cml.predict({"samples": x})
    assert set(pred) == set(COREML_OUTPUT_NAMES)
    for head in HEADS:
        got = np.asarray(pred[head], np.float32)
        want = np.asarray(getattr(expected, head))
        assert np.all(np.isfinite(got)), head
        np.testing.assert_allclose(got, want, atol=atol, err_msg=head)
        assert np.abs(got - want).mean() < 1e-2, head


@pytest.mark.parametrize("argv,optimize", [([], True), (["--legacy-export"], False)])
def test_cli_exports_optimised_by_default(monkeypatch, argv, optimize):
    import export as export_module

    cfg = _dual_axis_config()
    model, state = _make(cfg, 20)
    calls = []

    class _FakeCoreMLModel:
        input_description = "samples"

        def predict(self, inputs):
            return {"frame": np.zeros((2, 4, 88), np.float32)}

    def fake_export(*args, **kwargs):
        calls.append(kwargs)
        return _FakeCoreMLModel()

    monkeypatch.setattr(export_module, "load_newest_checkpoint", lambda *a, **k: (model, state))
    monkeypatch.setattr(export_module, "export_model_to_coreml", fake_export)
    # main() switches the global PRNG implementation; keep that out of later tests.
    prng_impl = jax.config.jax_default_prng_impl
    try:
        export_module.main(["--checkpoint", "unused", "--no-plot", "--output", "unused.mlpackage", *argv])
    finally:
        jax.config.update("jax_default_prng_impl", prng_impl)
    assert len(calls) == 1
    assert calls[0]["optimize"] is optimize


def test_pass_pipeline_and_remove_fp16_cast_compat(monkeypatch, capsys):
    """Verify build_coreml_pass_pipeline fallback warning & export_model_to_coreml precision kwargs."""
    import export as export_module

    class _FakePipeline:
        def __init__(self, passes):
            self.passes = list(passes)
            self.options = {}

        def set_options(self, name, opts):
            self.options[name] = opts

        def remove_passes(self, names):
            for name in names:
                if name in self.passes:
                    self.passes.remove(name)

    fake_sc = types.ModuleType("stablehlo_coreml")
    monkeypatch.setitem(sys.modules, "stablehlo_coreml", fake_sc)

    # 1. Both fusion passes present -> fp16 cast stays enabled with structural op_selector.
    fake_sc.build_pass_pipeline = lambda: _FakePipeline(
        [
            "common::add_fp16_cast",
            "common::fuse_layernorm",
            "common::fuse_matmul_to_linear",
            "common::loop_invariant_elimination",
        ]
    )
    p_full = export_module.build_coreml_pass_pipeline(optimize=True, unroll_transformer=False)
    assert capsys.readouterr().out == ""
    assert "common::add_fp16_cast" in p_full.passes
    assert "op_selector" in p_full.options["common::add_fp16_cast"]
    assert "common::loop_invariant_elimination" not in p_full.passes

    # 2. Missing fuse_layernorm (e.g. older stablehlo-coreml v0.1.6) -> warns AND disables
    #    common::add_fp16_cast so unfused LayerNorm variance stays safely in float32.
    fake_sc.build_pass_pipeline = lambda: _FakePipeline(
        ["common::add_fp16_cast", "common::loop_invariant_elimination"]
    )
    p_no_ln = export_module.build_coreml_pass_pipeline(optimize=True, unroll_transformer=False)
    captured = capsys.readouterr().out
    assert "WARNING:" in captured and "common::fuse_layernorm" in captured
    assert "common::add_fp16_cast" not in p_no_ln.passes
    assert "common::loop_invariant_elimination" not in p_no_ln.passes

    # 3. Only fuse_matmul_to_linear missing -> warns on size/speed while keeping fp16 compute.
    fake_sc.build_pass_pipeline = lambda: _FakePipeline(
        ["common::add_fp16_cast", "common::fuse_layernorm"]
    )
    p_no_lin = export_module.build_coreml_pass_pipeline(optimize=True)
    captured = capsys.readouterr().out
    assert "WARNING:" in captured and "common::fuse_matmul_to_linear" in captured
    assert "common::add_fp16_cast" in p_no_lin.passes

    p_fp32 = export_module.build_coreml_pass_pipeline(optimize=True, fp16_compute=False)
    assert "common::add_fp16_cast" not in p_fp32.passes

    p_legacy = export_module.build_coreml_pass_pipeline(optimize=False)
    assert "common::add_fp16_cast" not in p_legacy.passes

    # 4. Explicit optimize=False, fp16_compute=True also enforces the LayerNorm safeguard.
    p_legacy_fp16 = export_module.build_coreml_pass_pipeline(optimize=False, fp16_compute=True)
    captured = capsys.readouterr().out
    assert "WARNING:" in captured and "common::fuse_layernorm" in captured
    assert "common::add_fp16_cast" not in p_legacy_fp16.passes

    # Conflicting precision kwargs or fp16_compute=True with dtype=float32 fail loudly.
    with pytest.raises(ValueError, match="at most one"):
        export_module.export_model_to_coreml(
            None, None, fp16_compute=True, remove_fp16_cast=True
        )
    for bad_kwargs in (
        {"dtype": jnp.float32, "fp16_compute": True},
        {"dtype": jnp.float32, "remove_fp16_cast": False},
    ):
        with pytest.raises(ValueError, match="requires dtype=jnp.float16"):
            export_module.export_model_to_coreml(None, None, **bad_kwargs)

    # Verify remove_fp16_cast and fp16_compute resolve cleanly into build_coreml_pass_pipeline.
    class _StopAfterPipeline(Exception):
        pass

    seen_fp16_compute = []
    fake_ct = types.ModuleType("coremltools")
    fake_ct.target = types.SimpleNamespace(iOS18="iOS18")
    fake_sc.convert = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "coremltools", fake_ct)
    monkeypatch.setattr(export_module, "export_model_to_stablehlo", lambda *a, **k: (None, None))

    def _spy_pipeline(*, optimize=True, unroll_transformer=True, fp16_compute=None):
        seen_fp16_compute.append((optimize, fp16_compute))
        raise _StopAfterPipeline()

    monkeypatch.setattr(export_module, "build_coreml_pass_pipeline", _spy_pipeline)
    for kwargs, expected in (
        ({"dtype": jnp.float16}, (True, True)),
        ({"dtype": jnp.float32}, (True, False)),
        ({"dtype": jnp.float16, "remove_fp16_cast": True}, (True, False)),
        ({"dtype": jnp.float16, "remove_fp16_cast": False}, (True, True)),
        ({"dtype": jnp.float16, "fp16_compute": False}, (True, False)),
        ({"dtype": jnp.float16, "optimize": False}, (False, False)),
    ):
        with pytest.raises(_StopAfterPipeline):
            export_module.export_model_to_coreml(None, None, **kwargs)
        assert seen_fp16_compute[-1] == expected


def test_stereo_dual_axis_v2_stablehlo_fp16_parity_stereo_and_mono_duplicated():
    """Default stereo Dual-Axis v2 exports with single FP32 STFT region, shared Conv1d weights,
    rank5=0/gather=0/while=0/0 NaNs, and tight FP16 parity on stereo AND [M, M] mono inputs."""
    cfg = _dual_axis_config(dual_axis_version=2)
    assert cfg["stem_mono"] is False
    model, state = _make(cfg, 71)
    model = _with_nonzero_v2_params(model, seed=171)

    kwargs = dict(sample_rate=cfg["sample_rate"], duration=0.25, max_pos=64, dtype=jnp.float16)
    optimized, _ = export_model_to_stablehlo(model, state, optimize=True, **kwargs)
    mlir = optimized.mlir_module()

    assert "stablehlo.while" not in mlir
    assert "stablehlo.custom_call" not in mlir
    assert "stablehlo.fft" not in mlir
    assert "stablehlo.scatter" not in mlir
    assert "stablehlo.gather" not in mlir
    rank5 = sum(
        1 for line in mlir.splitlines()
        if "tensor<" in line and any(t.count("x") >= 5 for t in line.split("tensor<")[1:])
    )
    assert rank5 == 0

    # Single FP16 -> FP32 entry cast at %arg0 (so BOTH long and short STFT stay inside fp32_input_region)
    # and shared batched (2, 1, L) Conv1d kernels with zero duplicated weights.
    conv_lines = [line for line in mlir.splitlines() if "stablehlo.convolution" in line]
    assert "tensor<2x1x400xf32>, tensor<66x1x64xf32>" in conv_lines[0]
    assert "tensor<2x1x396xf32>, tensor<34x1x32xf32>" in conv_lines[1]
    assert "tensor<1x4x20x24xf16>" in conv_lines[2]
    assert "stablehlo.slice %arg0" not in mlir  # short STFT slices fp32 %0, never fp16 %arg0

    # Verify FP16 parity against FP32 JAX on BOTH true stereo and mono-duplicated [M, M] inputs.
    rng = np.random.default_rng(72)
    stereo_f32 = (rng.normal(size=(2, 400)) * 0.2).astype(np.float32)
    mono_ch = (rng.normal(size=(400,)) * 0.2).astype(np.float32)
    mono_dup_f32 = np.stack([mono_ch, mono_ch], axis=0)
    rope = precompute_frequencies(get_model_attention_size(model), 64)

    for label, x_f32 in (("stereo", stereo_f32), ("mono_dup", mono_dup_f32)):
        ref = _predict(model, state, jnp.asarray(x_f32), rope)
        got = optimized.call(jnp.asarray(x_f32, dtype=jnp.float16))
        for head in HEADS:
            a = np.asarray(getattr(ref, head), dtype=np.float32)
            b = np.asarray(getattr(got, head), dtype=np.float32)
            assert np.all(np.isfinite(b)), f"{label}:{head}"
            assert float(np.max(np.abs(a - b))) < 1e-2, f"{label}:{head}"
            assert float(np.mean(np.abs(a - b))) < 2e-3, f"{label}:{head}"
