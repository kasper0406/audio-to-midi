"""Export-only CoreML transformations (`export_transforms.py`).

The transformed model must compute the same function as the trained one -- these
rewrites only change how the graph is shaped for Core ML -- and must never touch
the model it was given (training and checkpoints are unaffected).
"""
from __future__ import annotations

from pathlib import Path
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

from export import (
    COREML_FINGER_RELEASE_OUTPUT_NAMES,
    COREML_OUTPUT_NAMES,
    build_verification_audio,
    expected_coreml_output_names_for_model,
    export_model_to_coreml,
    export_model_to_stablehlo,
    resolve_expected_coreml_outputs,
    verify_coreml_io_before_rename,
    verify_coreml_prediction_parity,
)
from export_transforms import (
    FP16_MIN_NORMAL,
    FP16_SAFE_LAYERNORM_EPS,
    MAX_EXPORT_LAYERNORM_DIM,
    ExportDualAxisLayer,
    ExportDualAxisTransformerStack,
    ExportLayerNorm,
    ExportSelfAttention,
    attn_res_precompute_logits_fp16_safe,
    calculate_rope_interleaved,
    calculate_rope_rotate_half,
    fp32_input_region,
    fp32_input_region_selector,
    layer_norm_fp16_safe_input,
    prepare_model_for_coreml_export,
    rotate_half_permutation,
)
from infer import change_fp_precision, get_model_attention_size
from model import (
    BatchedSelfAttention,
    DualAxisLayer,
    DualAxisTransformerStack,
    OutputSequenceGenerator,
    _attn_res_precompute_logits,
    model_config,
)
from rope import calculate_rope, precompute_frequencies

HEADS = ("onset", "offset", "frame", "velocity", "pedal")


def _dual_axis_config(**overrides):
    cfg = dict(model_config)
    cfg.update(
        stem="dft-harmonic",
        backbone="dual-axis",
        sample_rate=1600,
        dft_n_fft=64,
        dft_short_n_fft=32,
        dft_hop_length=20,
        dft_fmin=27.5,
        dft_fmax=800.0,
        dft_backbone_channels=[8, 12],
        harmonic_bins_per_octave=12,
        harmonic_base_bins=24,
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


def _make(cfg, seed):
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(seed))
    return eqx.nn.inference_mode(model), state


def _with_nonzero_v2_params(model, seed: int = 99):
    """Populate realistic non-zero Dual-Axis v2 freq_rel_bias and depth_attn_queries."""
    k_bias, k_queries = jax.random.split(jax.random.PRNGKey(seed), 2)
    rel_bias = jax.random.normal(k_bias, model.transformer.layers.freq_rel_bias.shape) * 0.5
    q_keys = jax.random.split(k_queries, len(model.transformer.depth_attn_queries))
    queries = tuple(
        jax.random.normal(k, q.shape) * 0.5
        for k, q in zip(q_keys, model.transformer.depth_attn_queries)
    )
    model = eqx.tree_at(lambda m: m.transformer.layers.freq_rel_bias, model, rel_bias)
    model = eqx.tree_at(lambda m: m.transformer.depth_attn_queries, model, queries)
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


def test_attn_res_fp16_safe_logits_matches_fp32_and_avoids_fp16_overflow():
    """Scale-invariant AttnRes RMSNorm matches model._attn_res_precompute_logits in fp32
    and stays overflow-/NaN-free in pure fp16 across realistic & heterogeneous magnitudes."""
    q = jax.random.normal(jax.random.PRNGKey(30), (6, 128), dtype=jnp.float32) * 0.2
    base = jax.random.normal(jax.random.PRNGKey(31), (8, 16, 128), dtype=jnp.float32)

    def _pure_fp16_safe_logits(v, qm):
        vf = v.astype(jnp.float16)
        qf = qm.astype(jnp.float16)
        floor = jnp.asarray(0.0625, dtype=jnp.float16)
        scale = jnp.maximum(jnp.max(jnp.abs(vf), axis=-1, keepdims=True), floor)
        v_scaled = vf / scale
        eps_term = jnp.square(jnp.asarray(1e-3, dtype=jnp.float16) / scale)
        inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(v_scaled), axis=-1, keepdims=True) + eps_term)
        return jnp.matmul(v_scaled, jnp.transpose(qf)) * inv_rms

    # Uniformly scaled activations + heterogeneous spike channel [500, 1, ..., 1] (500:1 ratio)
    hetero = jnp.ones((4, 8, 128), dtype=jnp.float32).at[..., 0].set(500.0)
    cases = [(f"amp={amp}", base * amp) for amp in (0.0, 1e-4, 1.0, 500.0, 15000.0)]
    cases.append(("hetero_500_to_1", hetero))
    for label, v in cases:
        ref = _attn_res_precompute_logits(v, q)
        got_f32 = attn_res_precompute_logits_fp16_safe(v, q)
        np.testing.assert_allclose(np.asarray(got_f32), np.asarray(ref), rtol=1e-5, atol=1e-5, err_msg=label)

        got_f16 = _pure_fp16_safe_logits(v, q)
        assert bool(jnp.all(jnp.isfinite(got_f16))), f"non-finite pure-fp16 at {label}"
        np.testing.assert_allclose(
            np.asarray(got_f16, np.float32), np.asarray(ref, np.float32), rtol=1e-2, atol=2e-2, err_msg=label
        )

    # Verify the naive formula genuinely overflows in pure fp16 at amp=500 (matching real v0.3.0).
    v_large_f16 = (base * 500.0).astype(jnp.float16)
    assert not bool(jnp.all(jnp.isfinite(jnp.square(v_large_f16))))


def _stepwise_fp16_safe_layernorm(
    x: jax.Array,
    eln: ExportLayerNorm,
    *,
    ftz: bool,
    axis: int = -1,
) -> jax.Array:
    """Step-by-step pure-FP16 (with optional subnormal FTZ) execution of ExportLayerNorm + fused layer_norm.

    Delegates pre-normalization directly to the production `layer_norm_fp16_safe_input` via its
    `_quantize_fn` hook (eliminating any duplicated scaling logic) and then runs the fused
    `layer_norm` in pure float16 sum-then-divide arithmetic.
    """

    def q(a: jax.Array) -> jax.Array:
        y = a.astype(jnp.float16)
        if not ftz:
            return y
        return jnp.where(jnp.abs(y) < jnp.float16(FP16_MIN_NORMAL), jnp.float16(0.0), y)

    zf = layer_norm_fp16_safe_input(
        x,
        orig_eps=eln.orig_eps,
        eff_eps=float(eln.norm.eps),
        mad_scale=eln.mad_scale,
        max_scale=eln.max_scale,
        coarse_scale=eln.coarse_scale,
        axis=axis,
        _quantize_fn=q,
    )
    return _stepwise_naive_fp16_fused_ln(
        zf, eln.weight, eln.bias, float(eln.norm.eps), ftz=ftz, axis=axis
    )


def _stepwise_naive_fp16_fused_ln(
    z: jax.Array,
    weight: jax.Array | None,
    bias: jax.Array | None,
    eps: float,
    *,
    ftz: bool,
    axis: int = -1,
) -> jax.Array:
    def q(a: jax.Array) -> jax.Array:
        y = a.astype(jnp.float16)
        if not ftz:
            return y
        return jnp.where(jnp.abs(y) < jnp.float16(FP16_MIN_NORMAL), jnp.float16(0.0), y)

    zf = q(z)
    n = jnp.float16(zf.shape[axis])
    mean = q(q(jnp.sum(zf, axis=axis, keepdims=True, dtype=jnp.float16)) / n)
    diff = q(zf - mean)
    sq = q(diff * diff)
    var = q(q(jnp.sum(sq, axis=axis, keepdims=True, dtype=jnp.float16)) / n)
    inv = q(jax.lax.rsqrt(q(var + q(jnp.asarray(eps, dtype=jnp.float16)))))
    out = q(diff * inv)
    if weight is not None:
        out = q(out * q(weight))
    if bias is not None:
        out = q(out + q(bias))
    return out


def test_export_layer_norm_fp32_parity_and_pure_fp16_overflow_and_ftz_safety():
    """ExportLayerNorm matches eqx.nn.LayerNorm in FP32 and prevents BOTH high-magnitude
    (RMS=500, max=4500, up to 65000) squaring/sum overflow, adjacent-ULP common-offset distortion,
    AND small-signal (0, 1e-6, 1e-4, 1e-3..5e-3 transition band) subnormal underflow / ANE FTZ error."""
    c = 128
    ln = eqx.nn.LayerNorm(c, eps=1e-5)
    ln = eqx.tree_at(
        lambda m: (m.weight, m.bias),
        ln,
        (
            1.0 + 0.2 * jax.random.normal(jax.random.PRNGKey(301), (c,), dtype=jnp.float32),
            0.1 * jax.random.normal(jax.random.PRNGKey(302), (c,), dtype=jnp.float32),
        ),
    )
    eln = ExportLayerNorm(ln)
    assert eln.shape == (c,)
    assert eln.eps == FP16_SAFE_LAYERNORM_EPS
    assert eln.use_weight is True and eln.use_bias is True
    np.testing.assert_array_equal(np.asarray(eln.weight), np.asarray(ln.weight))
    np.testing.assert_array_equal(np.asarray(eln.bias), np.asarray(ln.bias))

    base = jax.random.normal(jax.random.PRNGKey(303), (24, c), dtype=jnp.float32)
    base_rms = float(jnp.sqrt(jnp.mean(base * base)))
    extreme = (base * (500.0 / base_rms)).at[0, 0].set(4500.0).at[0, 1].set(-4500.0)

    cases = [
        ("zero_silence", jnp.zeros((4, c), dtype=jnp.float32)),
        ("subnormal_1e-6", base * 1e-6),
        ("tiny_1e-4", base * 1e-4),
        ("ftz_band_1e-3", base * 1e-3),
        ("ftz_band_2e-3", base * 2e-3),
        ("ftz_band_3e-3", base * 3e-3),
        ("ftz_band_5e-3", base * 5e-3),
        ("alt_pm_3e-3", jnp.tile(jnp.array([0.003, -0.003], dtype=jnp.float32), (4, c // 2))),
        ("alt_flush_cliff_1.1e-3", jnp.tile(jnp.array([0.0011, -0.0011], dtype=jnp.float32), (4, c // 2))),
        (
            "mixed_ftz_61x1.1e-3_3x5e-3",
            jnp.tile(
                jnp.concatenate(
                    [
                        jnp.tile(jnp.array([0.0011, -0.0011], dtype=jnp.float32), 61),
                        jnp.tile(jnp.array([0.005, -0.005], dtype=jnp.float32), 3),
                    ]
                )[None, :],
                (4, 1),
            ),
        ),
        (
            "mixed_ftz_63x5.5e-4_1x6e-3",
            jnp.tile(
                jnp.concatenate(
                    [
                        jnp.tile(jnp.array([0.00055, -0.00055], dtype=jnp.float32), 63),
                        jnp.array([0.006, -0.006], dtype=jnp.float32),
                    ]
                )[None, :],
                (4, 1),
            ),
        ),
        (
            "mixed_ftz_double_flush_cliff",
            jnp.tile(
                jnp.concatenate(
                    [
                        jnp.tile(jnp.array([0.00054931640625, -0.00054931640625], dtype=jnp.float32), 63),
                        jnp.array([0.00439453125, -0.00439453125], dtype=jnp.float32),
                    ]
                )[None, :],
                (4, 1),
            ),
        ),
        (
            "mixed_ftz_asymmetric_double_flush_supremum",
            jnp.tile(
                jnp.concatenate(
                    [
                        jnp.full((58,), 9.0 / 16384.0, dtype=jnp.float32),
                        jnp.full((69,), -9.0 / 16384.0, dtype=jnp.float32),
                        jnp.array([99.0 / 16384.0], dtype=jnp.float32),
                    ]
                )[None, :],
                (4, 1),
            ),
        ),
        ("faint_1e-2", base * 1e-2),
        ("unit_1.0", base),
        ("extreme_rms500_max4500", extreme),
        ("near_fp16_max_60000", jnp.clip(base * 20000.0, -60000.0, 60000.0)),
        ("const_4500", jnp.full((4, c), 4500.0, dtype=jnp.float32)),
        ("const_65000", jnp.full((4, c), 65000.0, dtype=jnp.float32)),
        ("adj_ulp_768", jnp.tile(jnp.array([768.0, 768.5, 768.5, 769.0], dtype=jnp.float32), (4, c // 4))),
        ("adj_ulp_1536", jnp.tile(jnp.array([1536.0, 1537.0, 1537.0, 1538.0], dtype=jnp.float32), (4, c // 4))),
        ("adj_ulp_3072", jnp.tile(jnp.array([3072.0, 3074.0, 3074.0, 3076.0], dtype=jnp.float32), (4, c // 4))),
        ("large_mean_tiny_var_4096_4100", jnp.full((4, c), 4096.0, dtype=jnp.float32).at[:, 1].set(4100.0)),
        ("one_hot_spike_4500", jnp.zeros((4, c), dtype=jnp.float32).at[:, 0].set(4500.0)),
        ("alternating_pm4500", jnp.tile(jnp.array([4500.0, -4500.0], dtype=jnp.float32), (4, c // 2))),
        ("hetero_500_to_1", jnp.ones((4, c), dtype=jnp.float32).at[:, 0].set(500.0)),
    ]

    for label, x in cases:
        ref_f32 = jax.vmap(ln)(x)
        got_f32 = jax.vmap(eln)(x)
        np.testing.assert_allclose(
            np.asarray(got_f32), np.asarray(ref_f32), rtol=3e-4, atol=3e-4, err_msg=f"FP32:{label}"
        )

        # Compare stepwise-quantized pure-FP16 & FTZ-FP16 against exact FP32 LayerNorm on FP16-quantized input
        ref_q16 = jax.vmap(ln)(x.astype(jnp.float16).astype(jnp.float32))
        got_f16 = _stepwise_fp16_safe_layernorm(x, eln, ftz=False)
        got_ftz = _stepwise_fp16_safe_layernorm(x, eln, ftz=True)
        assert bool(jnp.all(jnp.isfinite(got_f16))), f"non-finite pure-FP16 on {label}"
        assert bool(jnp.all(jnp.isfinite(got_ftz))), f"non-finite FTZ-FP16 on {label}"
        np.testing.assert_allclose(
            np.asarray(got_f16, np.float32), np.asarray(ref_q16), rtol=2e-2, atol=2.5e-2, err_msg=f"FP16:{label}"
        )
        np.testing.assert_allclose(
            np.asarray(got_ftz, np.float32), np.asarray(ref_q16), rtol=3e-2, atol=7.5e-2, err_msg=f"FTZ:{label}"
        )

        # Also exercise the direct float16 JAX helper `layer_norm_fp16_safe_input`
        z_helper = layer_norm_fp16_safe_input(x.astype(jnp.float16))
        assert z_helper.dtype == jnp.float16 and bool(jnp.all(jnp.isfinite(z_helper)))

    # Strict pre-affine (use_weight=False, use_bias=False) checks:
    # (1) Normal-fp16 double-flush variance FTZ supremum 2 - 8/sqrt(17) ~ 0.0597 (< 0.062 with fp16 rounding).
    ln_pre_affine = eqx.nn.LayerNorm(c, eps=1e-5, use_weight=False, use_bias=False)
    eln_pre_affine = ExportLayerNorm(ln_pre_affine)
    a_cliff = 9.0 / 16384.0
    asym_cliff = jnp.concatenate(
        [
            jnp.full((58,), a_cliff, dtype=jnp.float32),
            jnp.full((69,), -a_cliff, dtype=jnp.float32),
            jnp.array([11.0 * a_cliff], dtype=jnp.float32),
        ]
    )[None, :]
    ref_pre = jax.vmap(ln_pre_affine)(asym_cliff.astype(jnp.float16).astype(jnp.float32))
    got_pre_ftz = _stepwise_fp16_safe_layernorm(asym_cliff, eln_pre_affine, ftz=True)
    assert float(jnp.max(jnp.abs(got_pre_ftz.astype(jnp.float32) - ref_pre))) < 0.062

    # (2) Compounded entry-subnormal input FTZ (|x_i| < 2^-14 -> 0) + double-flush variance FTZ:
    #     < 0.062 vs input-FTZ reference, and < 0.080 vs unflushed subnormal-fp16 reference (~0.0651).
    compounded_cliff = jnp.concatenate(
        [
            jnp.full((58,), float(2.0 ** -14 - 2.0 ** -24), dtype=jnp.float32),
            jnp.full((69,), -18.0 / 16384.0, dtype=jnp.float32),
            jnp.array([90.0 / 16384.0], dtype=jnp.float32),
        ]
    )[None, :]
    compounded_q16 = compounded_cliff.astype(jnp.float16)
    compounded_q16_ftz = jnp.where(
        jnp.abs(compounded_q16) < jnp.float16(FP16_MIN_NORMAL), jnp.float16(0.0), compounded_q16
    )
    ref_comp_unflushed = jax.vmap(ln_pre_affine)(compounded_q16.astype(jnp.float32))
    ref_comp_input_ftz = jax.vmap(ln_pre_affine)(compounded_q16_ftz.astype(jnp.float32))
    got_comp_ftz = _stepwise_fp16_safe_layernorm(compounded_cliff, eln_pre_affine, ftz=True)
    assert float(jnp.max(jnp.abs(got_comp_ftz.astype(jnp.float32) - ref_comp_input_ftz))) < 0.062
    assert float(jnp.max(jnp.abs(got_comp_ftz.astype(jnp.float32) - ref_comp_unflushed))) < 0.080

    # Prove naive pure-FP16 LayerNorm silently collapses on extreme_rms500_max4500 and NaNs on FTZ silence & const_4500
    naive_extreme = _stepwise_naive_fp16_fused_ln(extreme, ln.weight, ln.bias, ln.eps, ftz=False)
    ref_extreme = jax.vmap(ln)(extreme.astype(jnp.float16).astype(jnp.float32))
    assert float(jnp.max(jnp.abs(naive_extreme.astype(jnp.float32) - ref_extreme))) > 5.0
    naive_ftz_silence = _stepwise_naive_fp16_fused_ln(jnp.zeros((2, c)), ln.weight, ln.bias, ln.eps, ftz=True)
    assert not bool(jnp.all(jnp.isfinite(naive_ftz_silence)))
    naive_const = _stepwise_naive_fp16_fused_ln(jnp.full((2, c), 4500.0), ln.weight, ln.bias, ln.eps, ftz=False)
    assert not bool(jnp.all(jnp.isfinite(naive_const)))

    # Contract checks: state passthrough, affine-free, multi-D shape, wide dim=2048 forward+FTZ, bounds
    sentinel_state = {"tag": 1}
    out_with_state, ret_state = eln(x[0], sentinel_state)
    assert ret_state is sentinel_state
    np.testing.assert_allclose(np.asarray(out_with_state), np.asarray(eln(x[0])), rtol=0.0, atol=0.0)

    ln_2d_no_affine = eqx.nn.LayerNorm((4, 8), eps=1e-3, use_weight=False, use_bias=False)
    eln_2d = prepare_model_for_coreml_export(ln_2d_no_affine)
    assert isinstance(eln_2d, ExportLayerNorm)
    eln_2d_twice = prepare_model_for_coreml_export(eln_2d)
    assert isinstance(eln_2d_twice, ExportLayerNorm)
    assert isinstance(eln_2d_twice.norm, eqx.nn.LayerNorm)
    assert jax.tree_util.tree_structure(eln_2d_twice) == jax.tree_util.tree_structure(eln_2d)
    x2d = jax.random.normal(jax.random.PRNGKey(304), (4, 8), dtype=jnp.float32) * 800.0
    np.testing.assert_allclose(np.asarray(eln_2d(x2d)), np.asarray(ln_2d_no_affine(x2d)), rtol=1e-5, atol=1e-5)

    # Actual forward normalization at max supported width (dim=2048), including spike & constant 65504 under FTZ
    wide_ln = eqx.nn.LayerNorm(MAX_EXPORT_LAYERNORM_DIM)
    wide_eln = ExportLayerNorm(wide_ln)
    assert MAX_EXPORT_LAYERNORM_DIM * (1.0 / wide_eln.coarse_scale) <= 32768.0
    assert (MAX_EXPORT_LAYERNORM_DIM / wide_eln.mad_scale) * (1.0 / wide_eln.max_scale) <= 32768.0
    wide_spike = jnp.full((2, MAX_EXPORT_LAYERNORM_DIM), -1.0, dtype=jnp.float32).at[:, 0].set(2047.0)
    np.testing.assert_allclose(
        np.asarray(jax.vmap(wide_eln)(wide_spike)),
        np.asarray(jax.vmap(wide_ln)(wide_spike)),
        rtol=2.5e-3,
        atol=2.5e-3,
    )
    wide_const_max = jnp.full((2, MAX_EXPORT_LAYERNORM_DIM), 65504.0, dtype=jnp.float32)
    wide_ftz_out = _stepwise_fp16_safe_layernorm(wide_const_max, wide_eln, ftz=True)
    assert bool(jnp.all(jnp.isfinite(wide_ftz_out)))
    np.testing.assert_allclose(np.asarray(wide_ftz_out, np.float32), 0.0, atol=1e-3)
    assert bool(jnp.all(jnp.isfinite(layer_norm_fp16_safe_input(wide_spike.astype(jnp.float16)))))

    with pytest.raises(ValueError, match="supports feature sizes"):
        ExportLayerNorm(eqx.nn.LayerNorm(MAX_EXPORT_LAYERNORM_DIM + 1))
    with pytest.raises(ValueError, match="requires x.shape"):
        eln(jnp.zeros((c + 1,), dtype=jnp.float32))
    with pytest.raises(ValueError, match="positive eps"):
        ExportLayerNorm(eqx.nn.LayerNorm(8, eps=0.0))


def test_prepare_model_wraps_fp16_layernorms_and_survives_extreme_backbone_norms():
    """All FP16-lowered LayerNorms (stem, transformer, decoder) become ExportLayerNorm while
    B1/Arm C FP32 pre-norm branch-sum LayerNorms stay raw eqx.nn.LayerNorm; stepwise pure-FP16
    + FTZ LayerNorm execution stays finite and accurate even when backbone activations exceed
    RMS > 300, max > 2,500 with distinct per-layer stacked affine weights (where unwrapped
    pure-FP16 LayerNorm catastrophically collapses)."""
    # 1. Legacy 5-head config (no B1/Arm C): every LayerNorm in the model is wrapped
    cfg_5 = _dual_axis_config(dual_axis_version=2)
    m5, st5 = _make(cfg_5, 310)
    m5 = _with_nonzero_v2_params(m5, seed=311)
    t5 = prepare_model_for_coreml_export(m5)
    assert isinstance(t5.dft_stem.backbone.blocks[0].norm1, ExportLayerNorm)
    assert isinstance(t5.dft_stem.backbone.freq_to_key.out_norm, ExportLayerNorm)
    assert isinstance(t5.transformer.layers.freq_attn_norm, ExportLayerNorm)
    assert isinstance(t5.transformer.layers.freq_ffn_norm, ExportLayerNorm)
    assert isinstance(t5.transformer.layers.time_attn_norm, ExportLayerNorm)
    assert isinstance(t5.transformer.layers.time_ffn_norm, ExportLayerNorm)
    assert isinstance(t5.decoder.norm, ExportLayerNorm)
    assert isinstance(t5.decoder.pedal_norm, ExportLayerNorm)
    assert isinstance(t5.decoder.cond_norm, ExportLayerNorm)

    # 2. v0.7 7-head B1+C config with distinct per-layer LayerNorm weights/biases & inflated projections
    cfg_7 = _dual_axis_config(
        dual_axis_version=2,
        decoder_feedback_kernel_size=7,
        finger_release_head=True,
        finger_release_refine=True,
        finger_release_refine_dim=8,
        finger_release_refine_kernel_size=5,
    )
    m7, st7 = _make(cfg_7, 312)
    m7 = _with_nonzero_v2_params(m7, seed=313)
    # Distinct per-layer stacked LayerNorm weights/biases to catch any layer broadcast/permutation bug
    ln_keys = jax.random.split(jax.random.PRNGKey(314), 8)
    l_shape = m7.transformer.layers.freq_attn_norm.weight.shape
    m7 = eqx.tree_at(
        lambda m: (
            m.transformer.layers.freq_attn_norm.weight,
            m.transformer.layers.freq_attn_norm.bias,
            m.transformer.layers.freq_ffn_norm.weight,
            m.transformer.layers.freq_ffn_norm.bias,
            m.transformer.layers.time_attn_norm.weight,
            m.transformer.layers.time_attn_norm.bias,
            m.transformer.layers.time_ffn_norm.weight,
            m.transformer.layers.time_ffn_norm.bias,
            m.dft_stem.backbone.freq_to_key.out_proj.weight,
            m.transformer.layers.time_ffn.out_proj.weight,
        ),
        m7,
        (
            0.8 + 0.5 * jax.random.uniform(ln_keys[0], l_shape),
            0.2 * jax.random.normal(ln_keys[1], l_shape),
            0.7 + 0.6 * jax.random.uniform(ln_keys[2], l_shape),
            0.2 * jax.random.normal(ln_keys[3], l_shape),
            0.9 + 0.4 * jax.random.uniform(ln_keys[4], l_shape),
            0.2 * jax.random.normal(ln_keys[5], l_shape),
            0.85 + 0.5 * jax.random.uniform(ln_keys[6], l_shape),
            0.2 * jax.random.normal(ln_keys[7], l_shape),
            m7.dft_stem.backbone.freq_to_key.out_proj.weight * 4500.0,
            m7.transformer.layers.time_ffn.out_proj.weight * 4500.0,
        ),
    )
    t7 = prepare_model_for_coreml_export(m7)
    assert isinstance(t7.dft_stem.backbone.freq_to_key.out_norm, ExportLayerNorm)
    assert isinstance(t7.transformer.layers.time_ffn_norm, ExportLayerNorm)
    assert isinstance(t7.decoder.norm, ExportLayerNorm)
    assert isinstance(t7.decoder.pedal_norm, ExportLayerNorm)
    assert isinstance(t7.decoder.cond_norm, eqx.nn.LayerNorm)
    assert isinstance(t7.decoder.key_refine_norm, eqx.nn.LayerNorm)

    # Idempotence on full model
    t7_twice = prepare_model_for_coreml_export(t7)
    assert isinstance(t7_twice.decoder.norm, ExportLayerNorm)
    assert not isinstance(t7_twice.decoder.norm.norm, ExportLayerNorm)

    audio = build_verification_audio(sample_rate=cfg_7["sample_rate"], duration=0.25, dtype=np.float32)
    rope = precompute_frequencies(get_model_attention_size(m7), 64)

    # Measure actual pre-out_norm activation RMS & peak to prove extreme FP16-overflow regime (>256)
    spec = m7.dft_stem.extract_spectrogram(jnp.asarray(audio), use_fft=False)
    h_conv = spec
    for blk in m7.dft_stem.backbone.blocks:
        h_conv = blk(h_conv, enable_dropout=False)
    f2k = m7.dft_stem.backbone.freq_to_key
    hf = jax.nn.gelu(jnp.transpose(h_conv, (1, 2, 0)) @ jnp.transpose(f2k.in_proj.weight) + f2k.in_proj.bias)
    h_ctk = jax.lax.dot_general(
        jnp.transpose(hf, (2, 0, 1)),
        jnp.transpose(f2k.freq_weight, (0, 2, 1)),
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
    )
    pre_out_norm = (
        jnp.transpose(h_ctk, (1, 2, 0)) + f2k.freq_bias[None, :, :]
    ) @ jnp.transpose(f2k.out_proj.weight) + f2k.out_proj.bias
    assert float(jnp.sqrt(jnp.mean(pre_out_norm ** 2))) > 300.0
    assert float(jnp.max(jnp.abs(pre_out_norm))) > 1500.0

    ref_probs = _predict(m7, st7, jnp.asarray(audio), rope)
    got_f32_probs = _predict(t7, st7, jnp.asarray(audio), rope)
    for head in COREML_FINGER_RELEASE_OUTPUT_NAMES:
        np.testing.assert_allclose(
            np.asarray(getattr(got_f32_probs, head)),
            np.asarray(getattr(ref_probs, head)),
            rtol=1e-4,
            atol=1e-4,
            err_msg=f"FP32:{head}",
        )

    # Simulate Core ML common::add_fp16_cast + ANE FTZ on every non-FP32-protected LayerNorm:
    # 1) Unwrapped pure-FP16 LayerNorm MUST fail catastrophically;
    # 2) Wrapped ExportLayerNorm MUST stay 100% finite and match FP32 closely!
    class _SimSafeFP16LN(eqx.Module):
        eln: ExportLayerNorm

        def __call__(self, x, state=None, *, key=None):
            del key
            out = _stepwise_fp16_safe_layernorm(x, self.eln, ftz=True, axis=-1).astype(x.dtype)
            return out if state is None else (out, state)

    class _SimNaiveFP16LN(eqx.Module):
        ln: eqx.nn.LayerNorm

        def __call__(self, x, state=None, *, key=None):
            del key
            out = _stepwise_naive_fp16_fused_ln(
                x, self.ln.weight, self.ln.bias, float(self.ln.eps), ftz=True, axis=-1
            ).astype(x.dtype)
            return out if state is None else (out, state)

    t7_f16 = change_fp_precision(t7, jnp.float16)
    st7_f16 = change_fp_precision(st7, jnp.float16)
    is_eln = lambda n: isinstance(n, ExportLayerNorm)
    sim_safe_model = jax.tree_util.tree_map(
        lambda n: _SimSafeFP16LN(n) if is_eln(n) else n, t7_f16, is_leaf=is_eln
    )
    sim_naive_model = jax.tree_util.tree_map(
        lambda n: _SimNaiveFP16LN(n.norm) if is_eln(n) else n, t7_f16, is_leaf=is_eln
    )

    audio_f16 = jnp.asarray(audio, dtype=jnp.float16)
    safe_probs = _predict(sim_safe_model, st7_f16, audio_f16, rope)
    naive_probs = _predict(sim_naive_model, st7_f16, audio_f16, rope)
    worst_naive_diff = 0.0
    for head in COREML_FINGER_RELEASE_OUTPUT_NAMES:
        s_arr = np.asarray(getattr(safe_probs, head), dtype=np.float32)
        n_arr = np.asarray(getattr(naive_probs, head), dtype=np.float32)
        r_arr = np.asarray(getattr(ref_probs, head), dtype=np.float32)
        assert np.all(np.isfinite(s_arr)), f"FTZ-FP16:{head}"
        np.testing.assert_allclose(s_arr, r_arr, atol=4e-2, err_msg=f"FTZ-FP16:{head}")
        assert float(np.mean(np.abs(s_arr - r_arr))) < 4e-3, f"FTZ-FP16:{head}"
        if not np.all(np.isfinite(n_arr)):
            worst_naive_diff = float("inf")
        else:
            worst_naive_diff = max(worst_naive_diff, float(np.max(np.abs(n_arr - r_arr))))
    assert worst_naive_diff > 0.2, f"Expected naive pure-FP16 LayerNorm collapse, got max diff {worst_naive_diff}"

    # Export to FP16 StableHLO and verify zero forbidden ops + tight parity
    exp_hlo, _ = export_model_to_stablehlo(
        m7, st7, sample_rate=cfg_7["sample_rate"], duration=0.25, max_pos=64, dtype=jnp.float16, optimize=True
    )
    got_hlo = exp_hlo.call(audio_f16)
    for head in COREML_FINGER_RELEASE_OUTPUT_NAMES:
        arr = np.asarray(getattr(got_hlo, head), dtype=np.float32)
        ref_arr = np.asarray(getattr(ref_probs, head), dtype=np.float32)
        assert np.all(np.isfinite(arr)), head
        np.testing.assert_allclose(arr, ref_arr, atol=3e-2, err_msg=f"HLO:{head}")
        assert float(np.mean(np.abs(arr - ref_arr))) < 2e-3, head


# -- whole models -----------------------------------------------------------------


@pytest.mark.parametrize("rope_layout", ["half", "interleaved"])
def test_transformed_model_matches_the_trained_model(rope_layout):
    cfg = _dual_axis_config()
    model, state = _make(cfg, 11)
    x = jax.random.normal(jax.random.PRNGKey(12), (2, int(cfg["sample_rate"] * 0.25))) * 0.1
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


def _mil_program(optimize, seed=16, fp16_compute=True):
    """The Core ML MIL program after the export pass pipeline (no compilation)."""
    ct = pytest.importorskip("coremltools")
    pytest.importorskip("stablehlo_coreml")
    from coremltools.converters.mil.mil.passes.pass_pipeline import PassPipelineManager
    from stablehlo_coreml import convert

    from export import build_coreml_pass_pipeline

    cfg = _dual_axis_config()
    model, state = _make(cfg, seed)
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


def test_optimized_pipeline_fuses_and_keeps_only_the_stft_in_fp32():
    ops = _ops(_mil_program(optimize=True))
    from coremltools.converters.mil.mil import types as mil_types
    from export import build_coreml_pass_pipeline

    pipeline = build_coreml_pass_pipeline(optimize=True)
    has_ln_fusion = "common::fuse_layernorm" in pipeline.passes
    has_linear_fusion = "common::fuse_matmul_to_linear" in pipeline.passes

    op_types = [op.op_type for op in ops]
    assert "scaled_dot_product_attention" in op_types
    assert "gather" not in op_types
    num_layers = _dual_axis_config()["num_dual_axis_layers"]
    assert op_types.count("scaled_dot_product_attention") == 2 * num_layers
    if has_ln_fusion:
        assert "layer_norm" in op_types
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


def test_cli_exports_optimised_by_default(monkeypatch):
    import export as export_module

    cfg = _dual_axis_config()
    model, state = _make(cfg, 20)
    calls = []
    seen_inputs = []

    class _FakeCoreMLModel:
        input_description = ["samples"]
        output_description = list(COREML_OUTPUT_NAMES)

        def __init__(self, jax_exported):
            self._jax_exported = jax_exported

        def predict(self, inputs):
            samples = np.asarray(inputs["samples"])
            seen_inputs.append(samples.copy())
            probs = self._jax_exported.call(jnp.asarray(samples, dtype=jnp.float16))
            return {h: np.asarray(getattr(probs, h), np.float32) for h in COREML_OUTPUT_NAMES}

    def fake_export(m, st, **kwargs):
        calls.append(kwargs)
        je, _ = export_model_to_stablehlo(
            m,
            st,
            sample_rate=kwargs["sample_rate"],
            duration=kwargs["duration"],
            attention_size=kwargs["attention_size"],
            max_pos=kwargs.get("max_pos", 64),
            dtype=kwargs["dtype"],
            optimize=kwargs.get("optimize", True),
        )
        return _FakeCoreMLModel(je)

    monkeypatch.setattr(export_module, "DURATION", 0.25)
    monkeypatch.setattr(export_module, "load_newest_checkpoint", lambda *a, **k: (model, state))
    monkeypatch.setattr(export_module, "export_model_to_coreml", fake_export)
    # main() switches the global PRNG implementation; keep that out of later tests.
    prng_impl = jax.config.jax_default_prng_impl
    try:
        export_module.main(["--checkpoint", "unused", "--no-plot", "--output", "unused.mlpackage"])
    finally:
        jax.config.update("jax_default_prng_impl", prng_impl)
    assert len(calls) == 1
    assert calls[0].get("optimize", True) is True
    # main() now verifies BOTH loud dense multi-harmonic stereo audio AND silence
    assert len(seen_inputs) == 2
    loud_in, sil_in = seen_inputs
    assert loud_in.shape == (2, int(0.25 * cfg["sample_rate"]))
    assert float(np.max(np.abs(loud_in))) == pytest.approx(0.95, abs=1e-2)
    assert float(np.sqrt(np.mean(loud_in.astype(np.float32) ** 2))) > 0.15
    assert float(np.max(np.abs(loud_in[0].astype(np.float32) - loud_in[1].astype(np.float32)))) > 0.1
    assert float(np.max(np.abs(sil_in))) == 0.0


def test_export_io_assertions_and_parity_failure_detection(monkeypatch, tmp_path):
    """Verify positional Core ML output count/order/shape validation before renaming, atomic
    rollback of broken .mlpackage on parity failure, and parity rejection of NaNs, missing heads,
    same-shape (T, 88) head permutations, and silent FP16 LayerNorm collapse."""
    import export as export_module
    from model import TranscriptionHeads

    # 1. 5-head & 7-head StableHLO export output resolution + IO verification before renaming
    cfg7 = _dual_axis_config(dual_axis_version=2, finger_release_head=True)
    m7, st7 = _make(cfg7, 330)
    je5, _ = export_model_to_stablehlo(
        m7, st7, sample_rate=cfg7["sample_rate"], duration=0.25, max_pos=64, include_finger_release=False
    )
    je7, _ = export_model_to_stablehlo(
        m7, st7, sample_rate=cfg7["sample_rate"], duration=0.25, max_pos=64, include_finger_release=True
    )
    assert expected_coreml_output_names_for_model(m7, include_finger_release=False) == COREML_OUTPUT_NAMES
    assert expected_coreml_output_names_for_model(m7, include_finger_release=True) == COREML_FINGER_RELEASE_OUTPUT_NAMES

    exp5 = resolve_expected_coreml_outputs(
        je5, include_finger_release=False, expected_output_names=COREML_OUTPUT_NAMES
    )
    exp7 = resolve_expected_coreml_outputs(
        je7, include_finger_release=True, expected_output_names=COREML_FINGER_RELEASE_OUTPUT_NAMES
    )
    assert [n for n, _ in exp5] == COREML_OUTPUT_NAMES
    assert [n for n, _ in exp7] == COREML_FINGER_RELEASE_OUTPUT_NAMES
    assert exp5[4] == ("pedal", (20, 3)) and exp5[0] == ("onset", (20, 88))
    assert exp7[5] == ("key_frame", (20, 88)) and exp7[6] == ("key_offset", (20, 88))

    # 7-head pytree with include_finger_release=False or truncated 5-head tree for 7-head model fails
    with pytest.raises(ValueError, match="include_finger_release=False"):
        resolve_expected_coreml_outputs(je7, include_finger_release=False)
    with pytest.raises(ValueError, match="do not match source model expected heads"):
        resolve_expected_coreml_outputs(
            je5, include_finger_release=True, expected_output_names=COREML_FINGER_RELEASE_OUTPUT_NAMES
        )

    def _make_mock_spec(shapes):
        outs = [
            types.SimpleNamespace(type=types.SimpleNamespace(multiArrayType=types.SimpleNamespace(shape=s)))
            for s in shapes
        ]
        return types.SimpleNamespace(description=types.SimpleNamespace(output=outs))

    mock_cml7 = types.SimpleNamespace(
        input_description=["var_0"],
        output_description=[f"out_{i}" for i in range(7)],
    )
    spec7 = _make_mock_spec([s for _, s in exp7])
    assert verify_coreml_io_before_rename(mock_cml7, spec7, exp7) == COREML_FINGER_RELEASE_OUTPUT_NAMES

    # Wrong input count
    with pytest.raises(ValueError, match="exactly 1 Core ML input"):
        verify_coreml_io_before_rename(
            types.SimpleNamespace(input_description=["a", "b"], output_description=mock_cml7.output_description),
            spec7,
            exp7,
        )
    # Wrong output count (e.g. 6 outputs or 5 outputs when 7 expected)
    for bad_n in (5, 6, 8):
        with pytest.raises(ValueError, match="output count"):
            verify_coreml_io_before_rename(
                types.SimpleNamespace(input_description=["x"], output_description=[f"o{i}" for i in range(bad_n)]),
                spec7,
                exp7,
            )
    # Swapped output order (pedal (20, 3) moved to index 2 where frame (20, 88) is expected!)
    swapped_shapes = [s for _, s in exp7]
    swapped_shapes[2], swapped_shapes[4] = swapped_shapes[4], swapped_shapes[2]
    with pytest.raises(ValueError, match="spec shape"):
        verify_coreml_io_before_rename(mock_cml7, _make_mock_spec(swapped_shapes), exp7)

    # 2. verify_coreml_prediction_parity & same-shape (T, 88) head-swap detection
    loud_audio = build_verification_audio(sample_rate=cfg7["sample_rate"], duration=0.25, dtype=np.float32)
    rope7 = precompute_frequencies(get_model_attention_size(m7), 64)
    real_ref7 = _predict(m7, st7, jnp.asarray(loud_audio), rope7)
    real_pred7 = {h: np.asarray(getattr(real_ref7, h)).copy() for h in COREML_FINGER_RELEASE_OUTPUT_NAMES}
    rep7 = verify_coreml_prediction_parity(
        real_pred7, real_ref7, expected_output_names=COREML_FINGER_RELEASE_OUTPUT_NAMES
    )
    assert all(m["max_abs_diff"] == 0.0 and m["p99_abs_diff"] == 0.0 for m in rep7.values())

    # Same-shape (20, 88) permutation: onset <-> frame and key_frame <-> key_offset caught!
    for h_a, h_b in (("onset", "frame"), ("key_frame", "key_offset")):
        perm_pred = dict(real_pred7)
        perm_pred[h_a], perm_pred[h_b] = perm_pred[h_b], perm_pred[h_a]
        with pytest.raises(RuntimeError, match="Core ML parity failed"):
            verify_coreml_prediction_parity(
                perm_pred, real_ref7, expected_output_names=COREML_FINGER_RELEASE_OUTPUT_NAMES
            )

    ref = TranscriptionHeads(
        onset=jnp.full((20, 88), 0.1, dtype=jnp.float32),
        offset=jnp.full((20, 88), 0.2, dtype=jnp.float32),
        frame=jnp.full((20, 88), 0.6, dtype=jnp.float32),
        velocity=jnp.full((20, 88), 0.5, dtype=jnp.float32),
        pedal=jnp.full((20, 3), 0.3, dtype=jnp.float32),
    )
    good_pred = {h: np.asarray(getattr(ref, h)).copy() for h in COREML_OUTPUT_NAMES}

    # Missing head
    missing_pred = {k: v for k, v in good_pred.items() if k != "pedal"}
    with pytest.raises(RuntimeError, match="prediction keys"):
        verify_coreml_prediction_parity(missing_pred, ref, expected_output_names=COREML_OUTPUT_NAMES)

    # Shape mismatch
    bad_shape_pred = {**good_pred, "pedal": np.zeros((20, 88), dtype=np.float32)}
    with pytest.raises(RuntimeError, match="shape"):
        verify_coreml_prediction_parity(bad_shape_pred, ref, expected_output_names=COREML_OUTPUT_NAMES)

    # NaN output
    nan_pred = {**good_pred, "frame": good_pred["frame"].copy()}
    nan_pred["frame"][0, 0] = np.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        verify_coreml_prediction_parity(nan_pred, ref, expected_output_names=COREML_OUTPUT_NAMES)

    # Silent overflow / collapsed probability drift (like unscaled pure-FP16 LayerNorm!)
    collapsed_pred = {**good_pred, "frame": np.zeros_like(good_pred["frame"])}
    with pytest.raises(RuntimeError, match="max_abs_diff"):
        verify_coreml_prediction_parity(collapsed_pred, ref, expected_output_names=COREML_OUTPUT_NAMES)

    # Isolated p99_abs_tol failure (max=0.10 <= 0.25, mean < 0.01, but 2% of elements shifted by 0.10 -> p99=0.10 > 0.05)
    p99_fail_frame = good_pred["frame"].copy()
    p99_fail_frame[0, :40] += 0.10  # 40 / 1760 = 2.27% of elements
    with pytest.raises(RuntimeError, match="p99_abs_diff"):
        verify_coreml_prediction_parity(
            {**good_pred, "frame": p99_fail_frame}, ref, expected_output_names=COREML_OUTPUT_NAMES
        )

    # Isolated mean_abs_tol failure (max=0.02 <= 0.25, p99=0.02 <= 0.05, but mean=0.02 > 0.01)
    mean_fail_frame = good_pred["frame"].copy() + 0.02
    with pytest.raises(RuntimeError, match="mean_abs_diff"):
        verify_coreml_prediction_parity(
            {**good_pred, "frame": mean_fail_frame}, ref, expected_output_names=COREML_OUTPUT_NAMES
        )

    # End-to-end CLI main():
    # (a) Mock exporter that writes nothing must NOT delete an existing valid .mlpackage!
    cfg5 = _dual_axis_config()
    m5, st5 = _make(cfg5, 331)
    out_pkg = tmp_path / "Audio2Midi.mlpackage"
    out_pkg.mkdir()
    (out_pkg / "valid_marker.txt").write_text("previous_good_export")

    class _NoWriteStubCoreML:
        input_description = "samples"

        def predict(self, _inputs):
            return {"frame": np.zeros((20, 88), dtype=np.float32)}

    monkeypatch.setattr(export_module, "DURATION", 0.25)
    monkeypatch.setattr(export_module, "load_newest_checkpoint", lambda *a, **k: (m5, st5))
    monkeypatch.setattr(export_module, "export_model_to_coreml", lambda *a, **k: _NoWriteStubCoreML())
    prng_impl = jax.config.jax_default_prng_impl
    try:
        export_module.main(["--checkpoint", "unused", "--no-plot", "--output", str(out_pkg)])
    finally:
        jax.config.update("jax_default_prng_impl", prng_impl)
    assert (out_pkg / "valid_marker.txt").read_text() == "previous_good_export"

    # (b) Native sibling staging path preserves `.mlpackage` suffix required by Core ML MLModel.save
    #     and atomically replaces target while preserving prior package on error
    stage_pkg = export_module._build_sibling_staging_path(out_pkg)
    assert stage_pkg.parent == out_pkg.parent
    assert stage_pkg.suffix == ".mlpackage" and stage_pkg.name.startswith(".Audio2Midi.staging.")
    stage_pkg.mkdir()
    (stage_pkg / "new_marker.txt").write_text("verified_new_export")
    export_module._atomic_publish_staged_package(stage_pkg, out_pkg)
    assert not stage_pkg.exists()
    assert (out_pkg / "new_marker.txt").read_text() == "verified_new_export"
    (out_pkg / "valid_marker.txt").write_text("previous_good_export")

    # (c) Broken export fails parity loudly and rolls back to previous valid export (unless --skip-verify)
    class _BrokenCoreMLModel:
        input_description = ["samples"]
        output_description = list(COREML_OUTPUT_NAMES)

        def predict(self, _inputs):
            return {
                h: np.full((20, 3 if h == "pedal" else 88), 0.99, dtype=np.float32)
                for h in COREML_OUTPUT_NAMES
            }

    def _fake_broken_export(*_a, **kw):
        sp = Path(kw["save_path"])
        sp.mkdir(parents=True, exist_ok=True)
        (sp / "broken_marker.txt").write_text("corrupted_export")
        return _BrokenCoreMLModel()

    monkeypatch.setattr(export_module, "export_model_to_coreml", _fake_broken_export)
    try:
        with pytest.raises(RuntimeError, match="Core ML parity failed"):
            export_module.main(["--checkpoint", "unused", "--no-plot", "--output", str(out_pkg)])
        assert (out_pkg / "valid_marker.txt").read_text() == "previous_good_export"
        assert not (out_pkg / "broken_marker.txt").exists()

        # --skip-verify explicitly bypasses runtime prediction check when requested
        export_module.main(
            ["--checkpoint", "unused", "--no-plot", "--skip-verify", "--output", str(out_pkg)]
        )
        assert (out_pkg / "broken_marker.txt").read_text() == "corrupted_export"
    finally:
        jax.config.update("jax_default_prng_impl", prng_impl)


def test_pass_pipeline_and_fp16_compute_validation(monkeypatch, capsys):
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

    # fp16_compute=True with dtype=float32 fails loudly.
    with pytest.raises(ValueError, match="requires dtype=jnp.float16"):
        export_module.export_model_to_coreml(None, None, dtype=jnp.float32, fp16_compute=True)

    # Verify fp16_compute resolves cleanly into build_coreml_pass_pipeline.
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
    assert any("tensor<1x14x20x24xf16>" in line for line in conv_lines)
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
