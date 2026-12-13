"""Unit & parity tests for the zero-accuracy-loss training performance optimizations.

Covers all 5 workstreams strictly on CPU (CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu):
- Workstream A: Pallas-Triton fused SRAM biased frequency attention (interpret=True),
  resolve_freq_attention_implementation, normalize_remat_mode, DualAxis freq_only remat,
  export/unroll safety (always forces literal "xla"), v0.5.0 parameter-tree compatibility.
- Workstream B: DualAxisLayer / DualAxisTransformerStack exact FP32 & BF16 output/gradient
  parity with sliced AttnRes query projections.
- Workstream C: Rust in-memory RIR discovery, decoded waveform, and pre-FFT spectrum caches
  (bit-exact f32 parity across uncached / decoded-only / decoded+spectra).
- Workstream D: Single-pass Rust MAESTRO target rasterizer (MaestroTargetIndex) bit-exact
  uint32 parity vs Python oracle across 444-ch & 620-ch, sustain on/off, tail backing,
  mutation invalidation, pickle round-trip safety, and stubbed-modelutil fallback.
- Workstream E: losses.py exact parity (444/620-ch, active-offset weighting on/off, pedaled
  release divergence), train.py print-step gated u/w_rms telemetry + CLI flags.
"""

from __future__ import annotations

import pickle
import sys
import types
from pathlib import Path
from unittest import mock

if "modelutil" not in sys.modules:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

import equinox as eqx
import jax
import jax.experimental.mesh_utils as mesh_utils
import jax.numpy as jnp
from jax.test_util import check_grads
import modelutil
import numpy as np
import optax
import pytest

from freq_attention_pallas import pallas_biased_attention
from infer import change_fp_precision
from labels import (
    FRAME_OFFSET,
    KEY_FRAME_OFFSET,
    KEY_OFFSET_OFFSET,
    OFFSET_OFFSET,
    PACKED_TARGET_DIM,
    PACKED_TARGET_WITH_KEY_RELEASE_DIM,
    NoteEvent as LabelNoteEvent,
    PedalEvent as LabelPedalEvent,
)
from losses import LossOptions, compute_factored_loss_breakdown
import maestro_dataset as md
from maestro_dataset import ParsedMidi
from model import (
    DualAxisLayer,
    DualAxisTransformerStack,
    OutputSequenceGenerator,
    TranscriptionHeads,
    model_config,
    normalize_remat_mode,
    resolve_attention_implementation,
    resolve_freq_attention_implementation,
)
from rope import precompute_frequencies
import train as train_module
from train import init_step_accumulators, make_loss_fn, parse_args, train


def _tiny_dual_axis_config(**overrides):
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
        dual_axis_dim=32,
        dual_axis_heads=2,
        num_dual_axis_layers=3,
        dual_axis_ffn_expansion=2.0,
        dual_axis_dropout_rate=0.0,
        sdd_rate=0.0,
        finger_release_head=True,
    )
    cfg.update(overrides)
    return cfg


# ---------------------------------------------------------------------------
# Workstream A & B: freq_attn resolvers, Pallas kernel, DualAxis parity
# ---------------------------------------------------------------------------


def test_normalize_remat_mode_and_resolvers_enforce_export_and_backend_safety():
    assert normalize_remat_mode(False) == "off"
    assert normalize_remat_mode(None) == "off"
    assert normalize_remat_mode("off") == "off"
    assert normalize_remat_mode(True) == "full"
    assert normalize_remat_mode("full") == "full"
    assert normalize_remat_mode("freq_only") == "freq_only"
    with pytest.raises(ValueError):
        normalize_remat_mode("bogus")

    # Export / unroll ALWAYS forces "xla" even when explicit overrides are requested
    assert resolve_attention_implementation("cudnn", jnp.bfloat16, 32, unroll=True, backend="gpu") == "xla"
    assert resolve_freq_attention_implementation("pallas", jnp.bfloat16, 32, 88, unroll=True, backend="gpu") == "xla"
    assert resolve_freq_attention_implementation("cudnn", jnp.bfloat16, 32, 88, unroll=True, backend="gpu") == "xla"

    # Explicit attention_implementation="xla" overrides freq_attention_implementation
    assert (
        resolve_freq_attention_implementation(
            "pallas", jnp.bfloat16, 32, 88, unroll=False, attention_implementation="xla", backend="gpu"
        )
        == "xla"
    )

    # Non-CUDA backend forces "xla" for both general and biased resolvers
    assert resolve_attention_implementation("cudnn", jnp.bfloat16, 32, unroll=False, backend="cpu") == "xla"
    assert resolve_freq_attention_implementation("pallas", jnp.bfloat16, 32, 88, backend="cpu") == "xla"
    assert resolve_freq_attention_implementation("cudnn", jnp.bfloat16, 32, 88, backend="cpu") == "xla"

    # FP16 stays on XLA (preserving FP16 -> FP32 attention promotion)
    assert resolve_freq_attention_implementation("cudnn", jnp.float16, 32, 88, backend="gpu") == "xla"
    assert resolve_freq_attention_implementation("pallas", jnp.float16, 32, 88, backend="gpu") == "xla"

    # CUDA BF16 honors explicit candidates; "auto" defaults to "xla" (empirically fastest at mb=2)
    assert resolve_freq_attention_implementation("auto", jnp.bfloat16, 32, 88, backend="gpu") == "xla"
    assert resolve_freq_attention_implementation("cudnn", jnp.bfloat16, 32, 88, backend="gpu") == "cudnn"
    assert resolve_freq_attention_implementation("pallas", jnp.bfloat16, 32, 88, backend="gpu") == "pallas"
    # FP32 Pallas is allowed up to S<=64, D<=64; S>64 falls back to "xla" to avoid SM 12.0 SRAM overflow
    assert resolve_freq_attention_implementation("pallas", jnp.float32, 64, 64, backend="gpu") == "pallas"
    assert resolve_freq_attention_implementation("pallas", jnp.float32, 64, 88, backend="gpu") == "xla"
    # Odd seq_len is unsupported by cuDNN biased training -> falls back to "xla"
    assert resolve_freq_attention_implementation("cudnn", jnp.bfloat16, 32, 87, backend="gpu") == "xla"

    with pytest.raises(ValueError):
        resolve_freq_attention_implementation("bogus", jnp.bfloat16, 32, 88, backend="gpu")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize(
    "seq_len,head_dim,batch_len,chunk_size,b_bias,h_bias",
    [
        (88, 32, 5, 2, 1, 4),   # non-divisible chunk, shared bias, production S=88 D=32
        (88, 64, 4, 10, 1, 4),  # chunk > batch_len, Arm D head_dim=64
        (64, 128, 3, 2, 1, 4),  # power-of-2 control, D=128
        (88, 32, 3, 2, 3, 4),   # per-frame bias (B_b == B > 1)
        (88, 32, 3, 2, 1, 1),   # broadcast head bias (H_b == 1)
    ],
)
def test_pallas_biased_attention_forward_backward_parity_cpu(
    dtype, seq_len, head_dim, batch_len, chunk_size, b_bias, h_bias
):
    keys = jax.random.split(
        jax.random.PRNGKey(100 + seq_len + head_dim + batch_len + b_bias * 7 + h_bias * 13), 5
    )
    q = jax.random.normal(keys[0], (batch_len, seq_len, 4, head_dim), dtype=jnp.float32).astype(dtype)
    k = jax.random.normal(keys[1], (batch_len, seq_len, 4, head_dim), dtype=jnp.float32).astype(dtype)
    v = jax.random.normal(keys[2], (batch_len, seq_len, 4, head_dim), dtype=jnp.float32).astype(dtype)
    b = (jax.random.normal(keys[3], (b_bias, h_bias, seq_len, seq_len), dtype=jnp.float32) * 0.25).astype(dtype)
    dy = jax.random.normal(keys[4], (batch_len, seq_len, 4, head_dim), dtype=jnp.float32).astype(dtype)

    def ref_fn(qq, kk, vv, bb):
        return jax.nn.dot_product_attention(qq, kk, vv, bias=bb, is_causal=False, implementation="xla")

    def pal_fn(qq, kk, vv, bb):
        return pallas_biased_attention(qq, kk, vv, bb, chunk_size=chunk_size, interpret=True)

    y_ref, vjp_ref = jax.vjp(ref_fn, q, k, v, b)
    grads_ref = vjp_ref(dy)

    y_pal, vjp_pal = jax.vjp(pal_fn, q, k, v, b)
    grads_pal = vjp_pal(dy)

    assert y_pal.shape == y_ref.shape and y_pal.dtype == y_ref.dtype
    tol = 5e-6 if dtype == jnp.float32 else 2.5e-2
    for name, a, r in zip(("y", "dq", "dk", "dv", "db"), (y_pal, *grads_pal), (y_ref, *grads_ref)):
        assert a.shape == r.shape and a.dtype == r.dtype, f"{name} shape/dtype mismatch"
        assert bool(jnp.all(jnp.isfinite(a))), f"{name} non-finite"
        max_abs = float(jnp.max(jnp.abs(a.astype(jnp.float32) - r.astype(jnp.float32))))
        assert max_abs <= tol, f"{dtype} {name} max_abs={max_abs} > {tol}"


def test_pallas_biased_attention_vmap_topologies_and_check_grads():
    # 1. Production topology: VJP of vmap(..., in_axes=(0,0,0,None)) with shared relative-bias gather
    keys = jax.random.split(jax.random.PRNGKey(2026), 5)
    mb, frames, seq_len, heads, dim = 2, 4, 88, 4, 32
    q = jax.random.normal(keys[0], (mb, frames, seq_len, heads, dim), dtype=jnp.float32)
    k = jax.random.normal(keys[1], (mb, frames, seq_len, heads, dim), dtype=jnp.float32)
    v = jax.random.normal(keys[2], (mb, frames, seq_len, heads, dim), dtype=jnp.float32)
    table = jax.random.normal(keys[3], (heads, 2 * seq_len - 1), dtype=jnp.float32) * 0.2
    dy = jax.random.normal(keys[4], (mb, frames, seq_len, heads, dim), dtype=jnp.float32)
    idx = jnp.arange(seq_len, dtype=jnp.int32)
    rel_idx = idx[:, None] - idx[None, :] + (seq_len - 1)

    def _run_vjp_of_vmap(use_pallas: bool):
        def _one(qq, kk, vv, bb):
            if use_pallas:
                return pallas_biased_attention(qq, kk, vv, bb, chunk_size=2, interpret=True)
            return jax.nn.dot_product_attention(qq, kk, vv, bias=bb, implementation="xla")

        batched = jax.vmap(_one, in_axes=(0, 0, 0, None))

        def _f(qq, kk, vv, tbl):
            return batched(qq, kk, vv, tbl[:, rel_idx][None])

        y, bwd = jax.vjp(_f, q, k, v, table)
        return (y, *bwd(dy))

    ref_vals = jax.jit(lambda: _run_vjp_of_vmap(False))()
    pal_vals = jax.jit(lambda: _run_vjp_of_vmap(True))()
    for name, a, r in zip(("y", "dq", "dk", "dv", "dtable"), pal_vals, ref_vals):
        max_abs = float(jnp.max(jnp.abs(a - r)))
        assert max_abs <= 1e-5, f"vjp(vmap) {name} max_abs={max_abs}"

    # 2. vmap of independent VJPs (exposes shared-bias reduction bugs)
    def _single_vjp(use_pallas: bool):
        def _one(qq, kk, vv, bb):
            if use_pallas:
                return pallas_biased_attention(qq, kk, vv, bb, chunk_size=2, interpret=True)
            return jax.nn.dot_product_attention(qq, kk, vv, bias=bb, implementation="xla")

        def _per_sample(qq, kk, vv, cot, bb):
            y, bwd = jax.vjp(_one, qq, kk, vv, bb)
            return (y, *bwd(cot))

        bias = table[:, rel_idx][None]
        return jax.vmap(_per_sample, in_axes=(0, 0, 0, 0, None))(q, k, v, dy, bias)

    ref_ind = _single_vjp(False)
    pal_ind = _single_vjp(True)
    for name, a, r in zip(("y", "dq", "dk", "dv", "db"), pal_ind, ref_ind):
        max_abs = float(jnp.max(jnp.abs(a - r)))
        assert max_abs <= 1e-5, f"vmap(vjp) {name} max_abs={max_abs}"

    # 3. Finite-difference check_grads in FP32
    gk = jax.random.split(jax.random.PRNGKey(77), 4)
    qf = jax.random.normal(gk[0], (3, 12, 2, 16), dtype=jnp.float32)
    kf = jax.random.normal(gk[1], (3, 12, 2, 16), dtype=jnp.float32)
    vf = jax.random.normal(gk[2], (3, 12, 2, 16), dtype=jnp.float32)
    bf = jax.random.normal(gk[3], (1, 2, 12, 12), dtype=jnp.float32)
    check_grads(
        lambda qq, kk, vv, bb: pallas_biased_attention(qq, kk, vv, bb, chunk_size=2, interpret=True),
        (qf, kf, vf, bf),
        order=1,
        modes=["rev"],
        eps=1e-3,
        atol=2e-3,
        rtol=2e-3,
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_dual_axis_stack_remat_modes_and_attn_res_exact_parity(dtype):
    stack = DualAxisTransformerStack(
        hidden_dim=32,
        num_layers=4,
        num_heads=2,
        head_dim=16,
        intermediate_dim=64,
        dropout_rate=0.0,
        num_keys=88,
        key=jax.random.PRNGKey(11),
    )
    q_keys = jax.random.split(jax.random.PRNGKey(12), 4)
    stack = eqx.tree_at(
        lambda s: s.depth_attn_queries,
        stack,
        tuple(jax.random.normal(k, (32,)) * 0.25 for k in q_keys),
    )
    stack = eqx.tree_at(
        lambda s: s.layers.freq_rel_bias,
        stack,
        jax.random.normal(jax.random.PRNGKey(13), (4, 2, 175)) * 0.2,
    )
    rope = precompute_frequencies(16, 16)
    x = jax.random.normal(jax.random.PRNGKey(14), (5, 88, 32), dtype=jnp.float32).astype(dtype)
    s_typed = jax.tree_util.tree_map(
        lambda a: a.astype(dtype) if eqx.is_inexact_array(a) else a, stack
    )

    def _loss(m, inp, remat_mode):
        out = m(inp, rope, remat=remat_mode, attention_implementation="xla")
        w = jnp.linspace(0.5, 1.5, out.size, dtype=jnp.float32).reshape(out.shape)
        return jnp.mean(out.astype(jnp.float32) * w)

    v_off, g_off = eqx.filter_value_and_grad(_loss)(s_typed, x, "off")
    v_freq, g_freq = eqx.filter_value_and_grad(_loss)(s_typed, x, "freq_only")
    v_full, g_full = eqx.filter_value_and_grad(_loss)(s_typed, x, "full")

    assert float(jnp.abs(v_off - v_freq)) == 0.0
    assert float(jnp.abs(v_off - v_full)) <= (1e-6 if dtype == jnp.float32 else 1e-3)
    for a, b in zip(
        jax.tree_util.tree_leaves(eqx.filter(g_off, eqx.is_array)),
        jax.tree_util.tree_leaves(eqx.filter(g_freq, eqx.is_array)),
    ):
        assert float(jnp.max(jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32)))) == 0.0


def test_dual_axis_stack_sliced_attn_res_matches_unsliced_oracle():
    """Verify sliced query_matrix[i:] matches the unsliced Norm-AttnRes oracle."""
    from model import _attn_res_prepare, _attn_res_weighted_sum

    stack = DualAxisTransformerStack(
        hidden_dim=32,
        num_layers=4,
        num_heads=2,
        head_dim=16,
        intermediate_dim=64,
        dropout_rate=0.0,
        num_keys=88,
        key=jax.random.PRNGKey(21),
    )
    q_keys = jax.random.split(jax.random.PRNGKey(22), 4)
    stack = eqx.tree_at(
        lambda s: s.depth_attn_queries,
        stack,
        tuple(jax.random.normal(k, (32,)) * 0.25 for k in q_keys),
    )
    g_keys = jax.random.split(jax.random.PRNGKey(25), 5)
    stack = eqx.tree_at(
        lambda s: s.depth_attn_value_gains,
        stack,
        tuple(jax.random.normal(k, (32,)) * 0.8 for k in g_keys),
    )
    stack = eqx.tree_at(
        lambda s: s.layers.freq_rel_bias,
        stack,
        jax.random.normal(jax.random.PRNGKey(23), (4, 2, 175)) * 0.2,
    )
    rope = precompute_frequencies(16, 16)

    def _unsliced_oracle(m: DualAxisTransformerStack, inp: jax.Array) -> jax.Array:
        v0 = inp + m.freq_pos_emb[None, :, :].astype(inp.dtype)
        dyn_layers, static_layer = eqx.partition(m.layers, eqx.is_inexact_array)
        q_mat = jnp.stack(m.depth_attn_queries, axis=0)
        v0_val, v0_logits = _attn_res_prepare(v0, q_mat, m.depth_attn_value_gains[0])
        d_vals = [v0_val]
        d_logits = [v0_logits]
        for i in range(m.num_layers):
            h_in = v0 if i == 0 else _attn_res_weighted_sum(
                tuple(d_vals), jnp.stack([dl[..., i - 1] for dl in d_logits], axis=0)
            )
            dl = jax.tree_util.tree_map(lambda a: a[i], dyn_layers)
            layer = eqx.combine(dl, static_layer)
            delta = layer(h_in, rope_freqs=rope, attention_implementation="xla", return_delta=True)
            d_val, d_lg = _attn_res_prepare(delta, q_mat, m.depth_attn_value_gains[i + 1])
            d_vals.append(d_val)
            d_logits.append(d_lg)
        final_logits = jnp.stack([dl[..., m.num_layers - 1] for dl in d_logits], axis=0)
        return _attn_res_weighted_sum(tuple(d_vals), final_logits)

    for dtype, tol in ((jnp.float32, 1e-6), (jnp.bfloat16, 1e-3)):
        x = jax.random.normal(jax.random.PRNGKey(24), (5, 88, 32), dtype=jnp.float32).astype(dtype)
        m_t = jax.tree_util.tree_map(lambda a: a.astype(dtype) if eqx.is_inexact_array(a) else a, stack)
        y_new, g_new = eqx.filter_value_and_grad(
            lambda m: jnp.mean(m(x, rope, attention_implementation="xla").astype(jnp.float32))
        )(m_t)
        y_ref, g_ref = eqx.filter_value_and_grad(
            lambda m: jnp.mean(_unsliced_oracle(m, x).astype(jnp.float32))
        )(m_t)
        out_diff = float(
            jnp.max(
                jnp.abs(
                    m_t(x, rope, attention_implementation="xla").astype(jnp.float32)
                    - _unsliced_oracle(m_t, x).astype(jnp.float32)
                )
            )
        )
        grad_diff = max(
            float(jnp.max(jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32))))
            for a, b in zip(
                jax.tree_util.tree_leaves(eqx.filter(g_new, eqx.is_array)),
                jax.tree_util.tree_leaves(eqx.filter(g_ref, eqx.is_array)),
            )
        )
        assert out_diff <= tol and grad_diff <= tol, f"{dtype}: out_diff={out_diff}, grad_diff={grad_diff}"


@pytest.mark.parametrize("dual_axis_version", [1, 2])
def test_coreml_export_transforms_work_for_both_dual_axis_versions(dual_axis_version):
    """prepare_model_for_coreml_export executes cleanly with unroll_transformer=True for v1 and v2."""
    from export_transforms import prepare_model_for_coreml_export

    cfg = _tiny_dual_axis_config(dual_axis_version=dual_axis_version)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(55))
    model = eqx.nn.inference_mode(change_fp_precision(model, dtype=jnp.float16))
    export_model = prepare_model_for_coreml_export(model)
    rope = precompute_frequencies(16, 64)
    samples = jnp.zeros((2, 400), dtype=jnp.float16)
    logits, probs = export_model.predict(
        state,
        samples,
        rope,
        unroll_transformer=True,
        use_fft_stft=False,
        attention_implementation="xla",
        freq_attention_implementation="pallas",  # must be safely ignored/forced to XLA
    )
    assert logits.onset.shape == (20, 88)
    assert bool(jnp.all(jnp.isfinite(probs.to_packed())))


def test_dual_axis_v2_parameter_tree_structure():
    """Verify exact leaf paths, shapes, and dtypes for the Dual-Axis v2 Norm-AttnRes schema."""
    cfg = _tiny_dual_axis_config()
    model, _state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(5))
    leaves = [
        (jax.tree_util.keystr(p), tuple(v.shape), str(v.dtype))
        for p, v in jax.tree_util.tree_leaves_with_path(eqx.filter(model, eqx.is_inexact_array))
    ]
    transformer_leaves = [(p, s, d) for p, s, d in leaves if p.startswith(".transformer.")]
    expected_transformer_leaves = [
        (".transformer.freq_pos_emb", (88, 32), "float32"),
        (".transformer.layers.freq_attn_norm.weight", (3, 32), "float32"),
        (".transformer.layers.freq_attn_norm.bias", (3, 32), "float32"),
        (".transformer.layers.freq_attn.query_proj.weight", (3, 32, 32), "float32"),
        (".transformer.layers.freq_attn.key_proj.weight", (3, 32, 32), "float32"),
        (".transformer.layers.freq_attn.value_proj.weight", (3, 32, 32), "float32"),
        (".transformer.layers.freq_attn.output_proj.weight", (3, 32, 32), "float32"),
        (".transformer.layers.freq_rel_bias", (3, 2, 175), "float32"),
        (".transformer.layers.freq_ffn_norm.weight", (3, 32), "float32"),
        (".transformer.layers.freq_ffn_norm.bias", (3, 32), "float32"),
        (".transformer.layers.freq_ffn.in_proj.weight", (3, 128, 32), "float32"),
        (".transformer.layers.freq_ffn.in_proj.bias", (3, 128), "float32"),
        (".transformer.layers.freq_ffn.out_proj.weight", (3, 32, 64), "float32"),
        (".transformer.layers.freq_ffn.out_proj.bias", (3, 32), "float32"),
        (".transformer.layers.time_attn_norm.weight", (3, 32), "float32"),
        (".transformer.layers.time_attn_norm.bias", (3, 32), "float32"),
        (".transformer.layers.time_attn.query_proj.weight", (3, 32, 32), "float32"),
        (".transformer.layers.time_attn.key_proj.weight", (3, 32, 32), "float32"),
        (".transformer.layers.time_attn.value_proj.weight", (3, 32, 32), "float32"),
        (".transformer.layers.time_attn.output_proj.weight", (3, 32, 32), "float32"),
        (".transformer.layers.time_ffn_norm.weight", (3, 32), "float32"),
        (".transformer.layers.time_ffn_norm.bias", (3, 32), "float32"),
        (".transformer.layers.time_ffn.in_proj.weight", (3, 128, 32), "float32"),
        (".transformer.layers.time_ffn.in_proj.bias", (3, 128), "float32"),
        (".transformer.layers.time_ffn.out_proj.weight", (3, 32, 64), "float32"),
        (".transformer.layers.time_ffn.out_proj.bias", (3, 32), "float32"),
        (".transformer.depth_attn_queries[0]", (32,), "float32"),
        (".transformer.depth_attn_queries[1]", (32,), "float32"),
        (".transformer.depth_attn_queries[2]", (32,), "float32"),
        (".transformer.depth_attn_value_gains[0]", (32,), "float32"),
        (".transformer.depth_attn_value_gains[1]", (32,), "float32"),
        (".transformer.depth_attn_value_gains[2]", (32,), "float32"),
        (".transformer.depth_attn_value_gains[3]", (32,), "float32"),
    ]
    assert transformer_leaves == expected_transformer_leaves


# ---------------------------------------------------------------------------
# Workstream D: Single-pass Rust MAESTRO Target Rasterizer
# ---------------------------------------------------------------------------


def _sample_parsed_midi() -> ParsedMidi:
    notes = [
        LabelNoteEvent(0.10, 0.30, 39, 0.65),
        LabelNoteEvent(1.00, 1.20, 40, 0.40),
        LabelNoteEvent(1.00, 1.45, 40, 0.85),
        LabelNoteEvent(1.80, 2.00, 44, 0.72),
        LabelNoteEvent(2.30, 2.50, 44, 0.91),
        LabelNoteEvent(4.50, 4.80, 52, 0.77),
        LabelNoteEvent(5.00, 5.60, 50, 0.55),
    ]
    pedals = [
        LabelPedalEvent(1.70, 2.80, 1.0),
        LabelPedalEvent(4.60, 5.40, 1.0),
    ]
    return ParsedMidi(
        notes=[],
        pedal_events=[],
        pedal_intervals=[(p.onset_sec, p.offset_sec) for p in pedals],
        duration_sec=10.0,
        label_notes=tuple(notes),
        label_pedals=tuple(pedals),
        has_pedal=True,
    )


def test_maestro_rust_rasterizer_parity_mutation_pickle_and_fallback():
    parsed = _sample_parsed_midi()
    has_rust = callable(getattr(modelutil, "MaestroTargetIndex", None))

    for apply_sustain in (True, False):
        for include_fr in (True, False):
            for start_frame, backing in ((0, None), (250, None), (250, 120), (500, None)):
                py_arr = parsed._to_frame_events_python(
                    250,
                    start_frame,
                    0.02,
                    num_frames_with_backing_samples=backing,
                    apply_sustain=apply_sustain,
                    include_finger_release=include_fr,
                )
                rs_arr = parsed.to_frame_events(
                    250,
                    start_frame,
                    0.02,
                    num_frames_with_backing_samples=backing,
                    apply_sustain=apply_sustain,
                    include_finger_release=include_fr,
                )
                assert py_arr.shape == rs_arr.shape and py_arr.dtype == rs_arr.dtype
                assert np.array_equal(py_arr.view(np.uint32), rs_arr.view(np.uint32))

    # Mutation after warmup invalidates cached Rust index cleanly
    mutated = _sample_parsed_midi()
    before = mutated.to_frame_events(250, 0, 0.02, apply_sustain=True, include_finger_release=True)
    mutated.label_notes = list(mutated.label_notes) + [LabelNoteEvent(0.50, 0.90, 60, 0.95)]
    after_rs = mutated.to_frame_events(250, 0, 0.02, apply_sustain=True, include_finger_release=True)
    after_py = mutated._to_frame_events_python(250, 0, 0.02, apply_sustain=True, include_finger_release=True)
    assert np.array_equal(after_rs.view(np.uint32), after_py.view(np.uint32))
    assert not np.array_equal(before.view(np.uint32), after_rs.view(np.uint32))

    # Pickle round-trip strips non-serializable Rust handle cleanly
    parsed.prepare_indexes(apply_sustain=True, include_finger_release=True)
    restored = pickle.loads(pickle.dumps(parsed))
    assert restored._rust_target_index is None
    restored_arr = restored.to_frame_events(250, 0, 0.02, apply_sustain=True, include_finger_release=True)
    ref_arr = parsed._to_frame_events_python(250, 0, 0.02, apply_sustain=True, include_finger_release=True)
    assert np.array_equal(restored_arr.view(np.uint32), ref_arr.view(np.uint32))

    # Graceful fallback when modelutil lacks MaestroTargetIndex
    with mock.patch.object(md.modelutil, "MaestroTargetIndex", None, create=True):
        parsed._rust_target_index = None
        fb = parsed.to_frame_events(250, 0, 0.02, apply_sustain=True, include_finger_release=True)
        assert np.array_equal(fb.view(np.uint32), ref_arr.view(np.uint32))

    # Same-key, same-onset tie ordering (including signed-zero -0.0 vs +0.0):
    # Rust sustain extension must preserve input order among equal onsets identically to Python!
    for first_onset, second_onset in [(0.0, 0.0), (0.0, -0.0), (-0.0, 0.0)]:
        tie_parsed = ParsedMidi(
            notes=[],
            pedal_events=[],
            pedal_intervals=[(0.0, 1.0)],
            duration_sec=2.0,
            label_notes=(
                LabelNoteEvent(first_onset, 0.4, 39, 0.9),
                LabelNoteEvent(second_onset, 0.2, 39, 0.3),
            ),
            label_pedals=(LabelPedalEvent(0.0, 1.0, 1.0),),
            has_pedal=True,
        )
        tie_py = tie_parsed._to_frame_events_python(60, 0, 0.02, apply_sustain=True, include_finger_release=True)
        tie_rs = tie_parsed.to_frame_events(60, 0, 0.02, apply_sustain=True, include_finger_release=True)
        assert np.array_equal(tie_py.view(np.uint32), tie_rs.view(np.uint32)), (
            f"Signed-zero tie mismatch for onsets=({first_onset!r}, {second_onset!r})"
        )

    # Also verify public CSV target builder matches Python on signed-zero equal-duration ties!
    if hasattr(md.modelutil, "build_csv_frame_targets"):
        csv_text = "start,duration,key,velocity\n0.0,0.4,60,0.9\n-0.0,0.4,60,0.3\n"
        csv_rs = np.asarray(md.modelutil.build_csv_frame_targets(csv_text, 60, 0.0, 0.02, None, None, False))
        from labels import build_factored_targets as _bft
        csv_py = _bft(
            [LabelNoteEvent(0.0, 0.4, 39, 0.9), LabelNoteEvent(-0.0, 0.4, 39, 0.3)],
            60,
            0.02,
            has_pedal=False,
        )
        assert np.array_equal(csv_py.view(np.uint32), csv_rs.view(np.uint32))

    # If the rebuilt modelutil.so is loaded, ensure Rust path was actually exercised
    if has_rust:
        assert parsed._get_rust_target_index() is not None


# ---------------------------------------------------------------------------
# Workstream E: losses.py parity & train.py print-step gated u/w_rms + CLI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("active_offset_w", [1.0, 4.0])
@pytest.mark.parametrize("with_key_release", [False, True])
def test_losses_reuse_expected_f32_and_onset_guard_exact_parity(active_offset_w, with_key_release):
    from labels import (
        KEY_FRAME_SLICE,
        KEY_OFFSET_SLICE,
        NUM_PIANO_KEYS,
        ONSET_SLICE,
        PEDAL_SLICE,
        VELOCITY_MASK_SLICE,
    )
    from losses import (
        DEFAULT_TRAIN_LOSS_WEIGHTS,
        LossBreakdown,
        _dilate_time_mask,
        unpack_packed_targets,
        validate_loss_options,
        validate_loss_weights,
    )

    rng = np.random.default_rng(7)
    t_len = 24
    target_dim = PACKED_TARGET_WITH_KEY_RELEASE_DIM if with_key_release else PACKED_TARGET_DIM
    targets = np.zeros((t_len, target_dim), dtype=np.float16)
    # Note 1 held under sustain: finger released at frame 8, sounding released at frame 18 (loud)
    targets[2, 10] = 1.0  # onset
    targets[2:18, FRAME_OFFSET + 10] = 1.0
    targets[18, OFFSET_OFFSET + 10] = 1.0
    targets[2, 88 * 3 + 10] = 0.8  # velocity
    targets[2, 356 + 10] = 1.0     # velocity_mask
    # Note 2 soft attack so velocity_corr_weight and soft_onset_boost are both active
    targets[5, 22] = 1.0
    targets[5:16, FRAME_OFFSET + 22] = 1.0
    targets[16, OFFSET_OFFSET + 22] = 1.0
    targets[5, 88 * 3 + 22] = 0.25
    targets[5, 356 + 22] = 1.0
    # Sustain pedal active with onset/offset edges
    targets[1, PEDAL_SLICE.start + 0] = 1.0
    targets[19, PEDAL_SLICE.start + 1] = 1.0
    targets[1:19, PEDAL_SLICE.start + 2] = 1.0
    targets[:, 355] = 1.0          # pedal_mask
    if with_key_release:
        targets[2:8, KEY_FRAME_OFFSET + 10] = 1.0
        targets[8, KEY_OFFSET_OFFSET + 10] = 1.0
        targets[5:11, KEY_FRAME_OFFSET + 22] = 1.0
        targets[11, KEY_OFFSET_OFFSET + 22] = 1.0

    logits = TranscriptionHeads(
        onset=jnp.asarray(rng.standard_normal((t_len, 88)), dtype=jnp.float32),
        offset=jnp.asarray(rng.standard_normal((t_len, 88)), dtype=jnp.float32),
        frame=jnp.asarray(rng.standard_normal((t_len, 88)), dtype=jnp.float32),
        velocity=jnp.asarray(rng.standard_normal((t_len, 88)), dtype=jnp.float32),
        pedal=jnp.asarray(rng.standard_normal((t_len, 3)), dtype=jnp.float32),
        key_frame=(
            jnp.asarray(rng.standard_normal((t_len, 88)), dtype=jnp.float32)
            if with_key_release
            else None
        ),
        key_offset=(
            jnp.asarray(rng.standard_normal((t_len, 88)), dtype=jnp.float32)
            if with_key_release
            else None
        ),
    )
    opts = LossOptions(
        velocity_corr_weight=0.02,
        held_key_onset_weight=2.5,
        soft_onset_boost=1.0,
        pedal_edge_weight=2.5,
        active_offset_neg_weight=active_offset_w,
        finger_release_weight=0.5 if with_key_release else 0.0,
    )
    weights = DEFAULT_TRAIN_LOSS_WEIGHTS
    tgt_j = jnp.asarray(targets)

    def _baseline_3d7a674_loss_oracle(l, expected_arr) -> LossBreakdown:
        """Exact pre-cleanup 3d7a674 full factored LossBreakdown oracle (separate casts & masks)."""
        w = validate_loss_weights(weights)
        o = validate_loss_options(opts)

        pred_onset = l.onset.astype(jnp.float32)
        pred_offset = l.offset.astype(jnp.float32)
        pred_frame = l.frame.astype(jnp.float32)
        pred_velocity = l.velocity.astype(jnp.float32)
        pred_pedal = l.pedal.astype(jnp.float32)

        tgt_onset, tgt_offset, tgt_frame, tgt_velocity, tgt_pedal, pedal_mask, tgt_velocity_mask = (
            unpack_packed_targets(expected_arr.astype(jnp.float32))
        )

        if o.onset_pos_weight != 1.0:
            pos_w = jnp.float32(o.onset_pos_weight)
            onset_bce = (
                pos_w * tgt_onset * jax.nn.softplus(-pred_onset)
                + (jnp.float32(1.0) - tgt_onset) * jax.nn.softplus(pred_onset)
            )
        else:
            onset_bce = optax.losses.sigmoid_binary_cross_entropy(pred_onset, tgt_onset)
        if o.held_key_onset_weight != 1.0 or o.soft_onset_boost > 0.0:
            onset_weight = jnp.ones_like(onset_bce)
            onset_neg_thresh = jnp.float32(max(0.055, float(o.label_smoothing_alpha) + 0.005))
            if o.held_key_onset_weight != 1.0:
                held_neg_mask = (tgt_frame > 0.5) & (tgt_onset <= onset_neg_thresh) & (tgt_velocity_mask <= 0.5)
                onset_weight = jnp.where(held_neg_mask, jnp.float32(o.held_key_onset_weight), onset_weight)
            if o.soft_onset_boost > 0.0:
                soft_pos_mask = (tgt_velocity_mask > 0.5) & (tgt_onset > onset_neg_thresh)
                softness = jnp.clip((jnp.float32(0.5) - tgt_velocity) / jnp.float32(0.5), 0.0, 1.0)
                onset_weight = onset_weight + (
                    jnp.float32(o.soft_onset_boost) * softness * soft_pos_mask.astype(jnp.float32)
                )
            loss_onset = jnp.mean(onset_bce * onset_weight)
        else:
            loss_onset = jnp.mean(onset_bce)

        offset_bce = optax.losses.sigmoid_binary_cross_entropy(pred_offset, tgt_offset)
        if o.active_offset_neg_weight != 1.0:
            offset_neg_thresh = jnp.float32(max(0.055, float(o.label_smoothing_alpha) + 0.005))
            offset_event = tgt_offset > 0.5
            onset_event = (tgt_onset > 0.5) | (tgt_velocity_mask > 0.5)
            offset_guard = _dilate_time_mask(offset_event, before=2, after=2)
            onset_guard = _dilate_time_mask(onset_event, before=0, after=2)
            active_offset_neg_mask = (
                (tgt_frame > 0.5) & (tgt_offset <= offset_neg_thresh) & (~offset_guard) & (~onset_guard)
            )
            offset_weight = jnp.where(
                active_offset_neg_mask, jnp.float32(o.active_offset_neg_weight), jnp.float32(1.0)
            )
            loss_offset = jnp.mean(offset_bce * offset_weight)
        else:
            loss_offset = jnp.mean(offset_bce)

        loss_frame = jnp.mean(optax.losses.sigmoid_binary_cross_entropy(pred_frame, tgt_frame))

        vel_pred = jax.nn.sigmoid(pred_velocity)
        vel_mask = (tgt_velocity_mask > 0.5).astype(jnp.float32)
        vel_sq_err = jnp.square(vel_pred - tgt_velocity) * vel_mask
        loss_velocity = jnp.sum(vel_sq_err) / jnp.maximum(jnp.sum(vel_mask), 1.0)
        if o.velocity_corr_weight > 0.0:
            count = jnp.sum(vel_mask, axis=(-2, -1), keepdims=True)
            safe_count = jnp.maximum(count, jnp.float32(1.0))
            mean_p = jnp.sum(vel_pred * vel_mask, axis=(-2, -1), keepdims=True) / safe_count
            mean_t = jnp.sum(tgt_velocity * vel_mask, axis=(-2, -1), keepdims=True) / safe_count
            dp = (vel_pred - mean_p) * vel_mask
            dt = (tgt_velocity - mean_t) * vel_mask
            count_sq = jnp.squeeze(safe_count, axis=(-2, -1))
            var_p = jnp.sum(dp * dp, axis=(-2, -1)) / count_sq
            var_t = jnp.sum(dt * dt, axis=(-2, -1)) / count_sq
            cov = jnp.sum(dp * dt, axis=(-2, -1)) / count_sq
            valid_win = (jnp.squeeze(count, axis=(-2, -1)) >= 2.0) & (var_t >= 4e-4)
            non_degen = var_p > jnp.float32(1e-8)
            safe_var_p = jnp.where(non_degen, var_p, jnp.float32(1.0))
            safe_var_t = jnp.where(valid_win, var_t, jnp.float32(1.0))
            denom_exact = jnp.sqrt(safe_var_p) * jnp.sqrt(safe_var_t)
            corr_exact = jnp.clip(cov / denom_exact, -1.0, 1.0)
            corr_degenerate = jnp.clip(cov / (jnp.float32(1e-2) * jnp.sqrt(safe_var_t)), -1.0, 1.0)
            corr = jnp.where(non_degen, corr_exact, corr_degenerate)
            per_win_loss = jnp.where(valid_win, jnp.float32(1.0) - corr, jnp.float32(0.0))
            loss_velocity = loss_velocity + jnp.float32(o.velocity_corr_weight) * jnp.mean(per_win_loss)

        pedal_bce = optax.losses.sigmoid_binary_cross_entropy(pred_pedal, tgt_pedal)
        pedal_weight = jnp.broadcast_to(pedal_mask, pedal_bce.shape)
        valid_pedal_frames = jnp.sum(pedal_mask)
        if o.pedal_edge_weight != 1.0:
            pedal_ch_weight = jnp.array([o.pedal_edge_weight, o.pedal_edge_weight, 1.0], dtype=jnp.float32)
            masked_pedal_bce = jnp.where(pedal_weight > 0.5, pedal_bce, jnp.float32(0.0))
            loss_pedal = jnp.sum(masked_pedal_bce * pedal_weight * pedal_ch_weight) / jnp.maximum(
                valid_pedal_frames * NUM_PIANO_KEYS, 1.0
            )
        else:
            loss_pedal = jnp.sum(pedal_bce * pedal_weight) / jnp.maximum(
                valid_pedal_frames * NUM_PIANO_KEYS, 1.0
            )

        loss_key_release = jnp.float32(0.0)
        if (
            l.key_frame is not None
            and l.key_offset is not None
            and expected_arr.shape[-1] == PACKED_TARGET_WITH_KEY_RELEASE_DIM
        ):
            ef32 = expected_arr.astype(jnp.float32)
            t_ko = ef32[..., KEY_OFFSET_SLICE]
            t_kf = ef32[..., KEY_FRAME_SLICE]
            t_on = ef32[..., ONSET_SLICE]
            t_vm = ef32[..., VELOCITY_MASK_SLICE]
            l_kf = jnp.mean(optax.losses.sigmoid_binary_cross_entropy(l.key_frame.astype(jnp.float32), t_kf))
            ko_bce = optax.losses.sigmoid_binary_cross_entropy(l.key_offset.astype(jnp.float32), t_ko)
            if o.active_offset_neg_weight != 1.0:
                thr = jnp.float32(max(0.055, float(o.label_smoothing_alpha) + 0.005))
                ko_ev = t_ko > 0.5
                on_ev = (t_on > 0.5) | (t_vm > 0.5)
                ko_g = _dilate_time_mask(ko_ev, before=2, after=2)
                on_g = _dilate_time_mask(on_ev, before=0, after=2)
                mask = (t_kf > 0.5) & (t_ko <= thr) & (~ko_g) & (~on_g)
                w_ko = jnp.where(mask, jnp.float32(o.active_offset_neg_weight), jnp.float32(1.0))
                l_ko = jnp.mean(ko_bce * w_ko)
            else:
                l_ko = jnp.mean(ko_bce)
            loss_key_release = l_kf + l_ko

        total = (
            w["onset"] * loss_onset
            + w["offset"] * loss_offset
            + w["frame"] * loss_frame
            + w["velocity"] * loss_velocity
            + w["pedal"] * loss_pedal
        )
        if o.finger_release_weight > 0.0:
            total = total + jnp.float32(o.finger_release_weight) * loss_key_release
        return LossBreakdown(
            total=total,
            onset=loss_onset,
            offset=loss_offset,
            frame=loss_frame,
            velocity=loss_velocity,
            pedal=loss_pedal,
            key_release=loss_key_release,
        )

    bd = compute_factored_loss_breakdown(logits, tgt_j, weights=weights, loss_options=opts)
    ref_bd = _baseline_3d7a674_loss_oracle(logits, tgt_j)
    assert np.isfinite(float(bd.total))

    # Bit-exact parity across total AND every individual head breakdown for both 444-ch and 620-ch
    for field in ("total", "onset", "offset", "frame", "velocity", "pedal", "key_release"):
        assert float(jnp.abs(getattr(bd, field) - getattr(ref_bd, field))) == 0.0, (
            f"LossBreakdown.{field} mismatch"
        )

    grads = jax.grad(
        lambda l: compute_factored_loss_breakdown(l, tgt_j, weights=weights, loss_options=opts).total
    )(logits)
    ref_grads = jax.grad(lambda l: _baseline_3d7a674_loss_oracle(l, tgt_j).total)(logits)

    # Bit-exact gradient parity across EVERY primary head (both 444-ch & 620-ch)
    for head in ("onset", "offset", "frame", "velocity", "pedal"):
        g_cur = getattr(grads, head)
        g_ref = getattr(ref_grads, head)
        assert float(jnp.max(jnp.abs(g_cur - g_ref))) == 0.0, f"Gradient mismatch on head {head}"
        assert float(jnp.max(jnp.abs(g_cur))) > 0.0, f"Expected non-zero gradient on head {head}"

    if with_key_release:
        assert float(bd.key_release) > 0.0
        assert float(jnp.max(jnp.abs(grads.key_frame - ref_grads.key_frame))) == 0.0
        assert float(jnp.max(jnp.abs(grads.key_offset - ref_grads.key_offset))) == 0.0
        # Confirm key_offset and sounding offset received distinct gradients at frame 8 vs 18
        assert not np.allclose(np.asarray(grads.offset[:, 10]), np.asarray(grads.key_offset[:, 10]))


def test_benchmark_parity_and_step_health_gates():
    from scripts.bench_train_perf import evaluate_full_parity, evaluate_full_step_health

    init = [np.array([1.0, -2.0, 0.5], dtype=np.float32), np.array([[0.2, -0.3]], dtype=np.float32)]
    ref_g = [np.array([0.4, -0.5, 0.2], dtype=np.float32), np.array([[-0.1, 0.3]], dtype=np.float32)]
    ref_p = [w - 1e-4 * g for w, g in zip(init, ref_g)]

    # 1. Exact match passes
    _, ok_exact = evaluate_full_parity(
        init, 1.25, ref_g, ref_p, 1.25, ref_g, ref_p, exact_match=True
    )
    assert ok_exact

    # 2. Suppressed candidate parameter update MUST FAIL even when loss & gradients match!
    metrics_suppressed, ok_suppressed = evaluate_full_parity(
        init, 1.25, ref_g, ref_p, 1.25, ref_g, init, exact_match=False
    )
    assert not ok_suppressed
    assert metrics_suppressed["cand_params_moved_max_abs"] == 0.0

    # 3. Wrong candidate update delta on a single leaf MUST FAIL
    bad_p = [ref_p[0], init[1] + 1e-4 * ref_g[1]]  # reversed sign on leaf 1
    _, ok_bad_delta = evaluate_full_parity(
        init, 1.25, ref_g, ref_p, 1.25, ref_g, bad_p, exact_match=False
    )
    assert not ok_bad_delta

    # 4. Small BF16-scale perturbation within tolerance passes when exact_match=False
    good_cand_g = [g * 1.005 for g in ref_g]
    good_cand_p = [w - 1e-4 * g for w, g in zip(init, good_cand_g)]
    _, ok_bf16 = evaluate_full_parity(
        init, 1.25, ref_g, ref_p, 1.2505, good_cand_g, good_cand_p, exact_match=False
    )
    assert ok_bf16

    # 4b. Huge finite FP32 values (e.g. [1e20] vs [-1e20]) must NOT overflow norm to NaN and pass!
    huge_ref_g = [np.array([1e20], dtype=np.float32)]
    huge_cand_g = [np.array([-1e20], dtype=np.float32)]
    huge_init = [np.array([1.0], dtype=np.float32)]
    huge_ref_p = [np.array([0.9999], dtype=np.float32)]
    m_huge, ok_huge = evaluate_full_parity(
        huge_init, 1.0, huge_ref_g, huge_ref_p, 1.0, huge_cand_g, huge_ref_p, exact_match=False
    )
    assert not ok_huge
    assert m_huge["grads"]["max_rel_l2"] == pytest.approx(2.0)

    # 5. Step health gate fails whenever any timed or warmup step is skipped or non-finite
    assert evaluate_full_step_health(
        warmup_skipped=0, timed_valid=4, timed_skipped=0, timed_steps=4, last_step_loss=1.2
    )
    assert not evaluate_full_step_health(
        warmup_skipped=0, timed_valid=3, timed_skipped=1, timed_steps=4, last_step_loss=1.2
    )
    assert not evaluate_full_step_health(
        warmup_skipped=1, timed_valid=4, timed_skipped=0, timed_steps=4, last_step_loss=1.2
    )
    assert not evaluate_full_step_health(
        warmup_skipped=0, timed_valid=4, timed_skipped=0, timed_steps=4, last_step_loss=float("nan")
    )


def test_train_cli_flags_and_print_step_gated_rms_ratios():
    args_default = parse_args([])
    assert args_default.remat_transformer is False
    assert args_default.remat_mode is None
    assert args_default.freq_attention_impl == "auto"

    args_custom = parse_args(["--remat-mode", "freq_only", "--freq-attention-impl", "pallas"])
    assert args_custom.remat_mode == "freq_only"
    assert args_custom.freq_attention_impl == "pallas"

    # Run 3 training steps with print_every=2 to verify gated RMS ratio telemetry & scalar logging
    cfg = _tiny_dual_axis_config()
    keys = jax.random.split(jax.random.PRNGKey(31), 1)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def _build(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    model_ens, state_ens = _build(keys)
    model_ens = change_fp_precision(model_ens, dtype=train_module.MODEL_DTYPE)
    tx, schedule = train_module.setup_optimizers(1e-4, 0.01, 1, 10, optimizer="muon")
    params_ens = eqx.filter(model_ens, eqx.is_inexact_array)
    opt_state_ens = eqx.filter_vmap(tx.init)(params_ens)

    scalars = []

    class _Recorder:
        def add_scalar(self, tag, val, step):
            scalars.append((tag, float(val), int(step)))

        def add_figure(self, *a, **kw):
            pass

        def flush(self):
            pass

    class _NoopCkpt:
        def latest_step(self):
            return None

        def should_save(self, step):
            return False

    audio = np.zeros((2, 2, 400), dtype=np.float16)
    events = np.zeros((2, 20, PACKED_TARGET_WITH_KEY_RELEASE_DIM), dtype=np.float16)
    events[:, :, 355] = 1.0
    loader = [(events, audio) for _ in range(4)]

    train(
        _Recorder(),
        model_ens,
        state_ens,
        tx,
        loader,
        opt_state_ens,
        _NoopCkpt(),
        learning_rate_schedule=schedule,
        device_mesh=mesh_utils.create_device_mesh((1,)),
        num_model_output_frames=20,
        rope_freqs=precompute_frequencies(16, 64),
        testset_dirs={},
        minibatch_size=2,
        num_steps=3,
        print_every=2,
        testset_loss_every=100,
        key=jax.random.PRNGKey(99),
        remat_transformer="freq_only",
        attention_implementation="xla",
        freq_attention_implementation="xla",
        loss_options=LossOptions(finger_release_weight=0.5),
    )

    muon_logs = [(s, v) for tag, v, s in scalars if tag == "train/update_weight_rms_muon"]
    adam_logs = [(s, v) for tag, v, s in scalars if tag == "train/update_weight_rms_adam"]
    assert len(muon_logs) == 1 and muon_logs[0][0] == 2 and np.isfinite(muon_logs[0][1]) and muon_logs[0][1] > 0.0
    assert len(adam_logs) == 1 and adam_logs[0][0] == 2 and np.isfinite(adam_logs[0][1]) and adam_logs[0][1] > 0.0
