"""Fast, comprehensive verification suite for Norm-AttnRes on Dual-Axis v2.

Covers:
1. Exact `_attn_res_prepare` math, bounded value RMS <= 1.5 across magnitudes up to `15000`,
   and finite gradients on all-zero, boundary tie (`|v| == 1e-2`), and huge-scale (`|v| ~ 2000`) inputs.
2. Layer-0 raw `v0` bypass preservation on L=1 (independent multi-layer normalization parity
   at L=1/L=3 lives in `tests/test_training_perf.py` and L=4 query-slicing parity in
   `tests/test_train_perf_opt.py`).
3. Muon vs AdamW parameter routing (all L+1 `depth_attn_value_gains` leaves route to AdamW
   with `weight_decay = 0.0` at strictly positive LR, verified with a decay-eligible positive
   control, for single-member and ensemble `vmap` models).
4. Forward & gradient parity across `remat_mode` (`off`, `freq_only`, `full`), `unroll`
   (`False`, `True`), and microbatch gradient accumulation, plus ensemble `vmap` forward
   parity (FP32 & BF16).
5. Trained-form vs `ExportDualAxisTransformerStack` parity with non-zero `theta` in `[-3, +3]`,
   direct pure-FP16 `attn_res_prepare_fp16_safe(..., compute_dtype=jnp.float16)` verification
   for `|v| > 1000`, plus StableHLO FP16 audit (0 forbidden ops, 0 rank-5+ tensors, finite
   outputs and tight probability parity vs FP32 across `silence`, `faint`, `mono`, `stereo`,
   `clipped`).
6. Orbax checkpoint save/load round-trip at `d=128/4h/L=10` and `d=192/6h/L=10`.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from export import export_model_to_stablehlo
from export_transforms import (
    ExportDualAxisLayer,
    ExportDualAxisTransformerStack,
    attn_res_prepare_fp16_safe,
    prepare_model_for_coreml_export,
)
from infer import change_fp_precision, get_model_attention_size, load_newest_checkpoint
from model import (
    DualAxisTransformerStack,
    OutputSequenceGenerator,
    _attn_res_prepare,
    _attn_res_weighted_sum,
    get_model_metadata,
    model_config,
)
from rope import precompute_frequencies
import train as train_mod

ALL_7_HEADS = ("onset", "offset", "frame", "velocity", "pedal", "key_frame", "key_offset")


def _tiny_dual_axis_cfg(**overrides) -> dict:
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
        dual_axis_version=2,
        dual_axis_single_ffn=True,
        finger_release_head=True,
        decoder_feedback_kernel_size=7,
        finger_release_refine=True,
        finger_release_refine_dim=12,
        finger_release_refine_kernel_size=7,
        sdd_rate=0.0,
    )
    cfg.update(overrides)
    return cfg


def _populate_nonzero_stack(
    stack: DualAxisTransformerStack,
    seed: int = 101,
    theta_range: tuple[float, float] = (-3.0, 3.0),
) -> DualAxisTransformerStack:
    k_bias, k_q, k_g = jax.random.split(jax.random.PRNGKey(seed), 3)
    if stack.layers.freq_rel_bias is not None:
        rb = jax.random.normal(k_bias, stack.layers.freq_rel_bias.shape, dtype=jnp.float32) * 0.4
        stack = eqx.tree_at(lambda s: s.layers.freq_rel_bias, stack, rb)
    if stack.depth_attn_queries is not None:
        q_keys = jax.random.split(k_q, len(stack.depth_attn_queries))
        queries = tuple(
            jax.random.normal(k, q.shape, dtype=jnp.float32) * 0.45
            for k, q in zip(q_keys, stack.depth_attn_queries)
        )
        stack = eqx.tree_at(lambda s: s.depth_attn_queries, stack, queries)
    if stack.depth_attn_value_gains is not None:
        lo, hi = theta_range
        g_keys = jax.random.split(k_g, len(stack.depth_attn_value_gains))
        gains = tuple(
            jax.random.uniform(k, g.shape, minval=lo, maxval=hi, dtype=jnp.float32)
            for k, g in zip(g_keys, stack.depth_attn_value_gains)
        )
        stack = eqx.tree_at(lambda s: s.depth_attn_value_gains, stack, gains)
    return stack


def _populate_nonzero_norm_attn_res(
    model: OutputSequenceGenerator,
    seed: int = 101,
    theta_range: tuple[float, float] = (-3.0, 3.0),
) -> OutputSequenceGenerator:
    assert isinstance(model.transformer, DualAxisTransformerStack)
    new_tr = _populate_nonzero_stack(model.transformer, seed=seed, theta_range=theta_range)
    return eqx.tree_at(lambda m: m.transformer, model, new_tr)


# ---------------------------------------------------------------------------
# 1. Exact math, RMS bounds, and finite gradients across extreme scales
# ---------------------------------------------------------------------------


def test_attn_res_prepare_math_bounds_and_finite_gradients():
    q = jax.random.normal(jax.random.PRNGKey(1), (4, 32), dtype=jnp.float32) * 0.3
    theta_mid = jnp.linspace(-3.0, 3.0, 32, dtype=jnp.float32)
    theta_zero = jnp.zeros((32,), dtype=jnp.float32)
    theta_extreme = jnp.concatenate(
        [jnp.full((16,), -100.0, dtype=jnp.float32), jnp.full((16,), 100.0, dtype=jnp.float32)]
    )

    # Zero-init theta -> exact unit gain (1.0)
    x_unit = jax.random.normal(jax.random.PRNGKey(2), (5, 8, 32), dtype=jnp.float32) * 3.0
    val_zero, logits_zero = _attn_res_prepare(x_unit, q, theta_zero)
    ref_u = x_unit / jnp.sqrt(jnp.mean(x_unit * x_unit, axis=-1, keepdims=True) + 1e-4)
    np.testing.assert_allclose(np.asarray(val_zero), np.asarray(ref_u), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(logits_zero), np.asarray(jnp.matmul(ref_u, q.T)), rtol=1e-6, atol=1e-6
    )

    # Bounded value RMS <= 1.5 across arbitrary raw magnitudes and arbitrary theta
    base = jax.random.normal(jax.random.PRNGKey(3), (6, 10, 32), dtype=jnp.float32)
    tie_at_eps = jnp.full((6, 10, 32), 1e-2, dtype=jnp.float32)
    test_inputs = {
        "all_zero": jnp.zeros((6, 10, 32), dtype=jnp.float32),
        "tie_at_eps": tie_at_eps,
        "tiny_1e-5": base * 1e-5,
        "unit": base,
        "huge_2000": base * 2000.0,
        "huge_15000": base * 15000.0,
    }
    for name, v in test_inputs.items():
        for th_name, th in (
            ("zero", theta_zero),
            ("span_-3_3", theta_mid),
            ("extreme_100", theta_extreme),
        ):
            val, lg = _attn_res_prepare(v, q, th)
            assert bool(jnp.all(jnp.isfinite(val))), f"Non-finite value at {name}/{th_name}"
            assert bool(jnp.all(jnp.isfinite(lg))), f"Non-finite logits at {name}/{th_name}"
            rms = jnp.sqrt(jnp.mean(jnp.square(val.astype(jnp.float32)), axis=-1))
            assert float(jnp.max(rms)) <= 1.5 + 1e-6, (
                f"Cached value RMS exceeded 1.5 at {name}/{th_name}: max={float(jnp.max(rms))}"
            )

    # Finite gradients w.r.t. (v, query_matrix, theta) on all-zero, tie_at_eps, and huge_2000
    def _loss(v, qm, th):
        val, lg = _attn_res_prepare(v, qm, th)
        w = jnp.linspace(0.5, 1.5, val.size, dtype=jnp.float32).reshape(val.shape)
        return jnp.mean(val * w) + jnp.mean(lg * lg)

    grad_fn = jax.value_and_grad(_loss, argnums=(0, 1, 2))
    for name in ("all_zero", "tie_at_eps", "unit", "huge_2000"):
        loss_val, (gv, gq, gth) = grad_fn(test_inputs[name], q, theta_mid)
        assert np.isfinite(float(loss_val)), f"Non-finite loss at {name}"
        assert bool(jnp.all(jnp.isfinite(gv))), f"Non-finite dL/dv at {name}"
        assert bool(jnp.all(jnp.isfinite(gq))), f"Non-finite dL/dq at {name}"
        assert bool(jnp.all(jnp.isfinite(gth))), f"Non-finite dL/dtheta at {name}"
        if name == "all_zero":
            # At x = 0, scale = eps = 1e-2 -> u = x / eps -> dL/dv is finite and nonzero
            assert float(jnp.max(jnp.abs(gv))) > 0.0
        else:
            assert float(jnp.max(jnp.abs(gth))) > 0.0, f"Expected nonzero dL/dtheta at {name}"


# ---------------------------------------------------------------------------
# 2. Layer-0 raw v0 bypass & v1/v2 layout checks
# ---------------------------------------------------------------------------


def test_layer0_preserves_raw_v0_bypass_and_matches_reference():
    rope = precompute_frequencies(8, 16)
    x = jax.random.normal(jax.random.PRNGKey(20), (4, 8, 16), dtype=jnp.float32) * 3.5

    stack1 = DualAxisTransformerStack(
        hidden_dim=16,
        num_layers=1,
        num_heads=2,
        head_dim=8,
        intermediate_dim=32,
        dropout_rate=0.0,
        num_keys=8,
        key=jax.random.PRNGKey(21),
        dual_axis_version=2,
    )
    stack1 = eqx.tree_at(
        lambda s: s.depth_attn_queries,
        stack1,
        (jax.random.normal(jax.random.PRNGKey(22), (16,), dtype=jnp.float32) * 0.5,),
    )
    theta0_a = jnp.full((16,), -2.5, dtype=jnp.float32)
    theta0_b = jnp.full((16,), 2.5, dtype=jnp.float32)
    theta1 = jnp.linspace(-2.0, 2.0, 16, dtype=jnp.float32)

    stack1_a = eqx.tree_at(lambda s: s.depth_attn_value_gains, stack1, (theta0_a, theta1))
    stack1_b = eqx.tree_at(lambda s: s.depth_attn_value_gains, stack1, (theta0_b, theta1))

    v0 = x + stack1.freq_pos_emb[None, :, :]
    dyn_layers, static_layer = eqx.partition(stack1.layers, eqx.is_inexact_array)
    layer0 = eqx.combine(jax.tree_util.tree_map(lambda a: a[0], dyn_layers), static_layer)
    delta0_from_raw_v0 = layer0(
        v0, rope_freqs=rope, enable_dropout=False, attention_implementation="xla", return_delta=True
    )

    q_mat = jnp.stack(stack1.depth_attn_queries, axis=0)
    d0_val, d0_lg = _attn_res_prepare(delta0_from_raw_v0, q_mat[0:], theta1)
    for st, th0 in ((stack1_a, theta0_a), (stack1_b, theta0_b)):
        v0_val, v0_lg = _attn_res_prepare(v0, q_mat, th0)
        expected = _attn_res_weighted_sum(
            (v0_val, d0_val), jnp.stack([v0_lg[..., 0], d0_lg[..., 0]], axis=0)
        )
        got = st(x, rope, enable_dropout=False, attention_implementation="xla")
        np.testing.assert_allclose(np.asarray(got), np.asarray(expected), rtol=1e-5, atol=1e-5)

        # Contrast against a broken version that wrongly feeds v0_val into layer 0
        delta0_from_norm_v0 = layer0(
            v0_val, rope_freqs=rope, enable_dropout=False, attention_implementation="xla", return_delta=True
        )
        wrong_d0_val, wrong_d0_lg = _attn_res_prepare(delta0_from_norm_v0, q_mat[0:], theta1)
        wrong_out = _attn_res_weighted_sum(
            (v0_val, wrong_d0_val), jnp.stack([v0_lg[..., 0], wrong_d0_lg[..., 0]], axis=0)
        )
        assert float(jnp.max(jnp.abs(got - wrong_out))) > 1e-2

    # Legacy v1 keeps depth_attn_queries=None and depth_attn_value_gains=None
    stack_v1 = DualAxisTransformerStack(
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        head_dim=8,
        intermediate_dim=32,
        dropout_rate=0.0,
        num_keys=8,
        key=jax.random.PRNGKey(23),
        dual_axis_version=1,
    )
    assert stack_v1.depth_attn_queries is None
    assert stack_v1.depth_attn_value_gains is None


# ---------------------------------------------------------------------------
# 3. Muon vs AdamW parameter routing (single-member & ensemble vmap)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dim,heads,layers",
    [
        (128, 4, 10),
        (192, 6, 10),
    ],
    ids=["d128_h4_L10", "d192_h6_L10"],
)
def test_muon_routing_all_value_gains_in_adamw_zero_decay(dim: int, heads: int, layers: int):
    cfg = _tiny_dual_axis_cfg(
        dual_axis_dim=dim,
        dual_axis_heads=heads,
        num_dual_axis_layers=layers,
        dual_axis_single_ffn=True,
    )
    model, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(30))
    tr = model.transformer
    assert isinstance(tr, DualAxisTransformerStack)
    assert tr.depth_attn_value_gains is not None
    assert len(tr.depth_attn_value_gains) == layers + 1
    for i, leaf in enumerate(tr.depth_attn_value_gains):
        assert leaf.ndim == 1
        assert leaf.shape == (dim,)
        assert leaf.dtype == jnp.float32
        assert float(jnp.max(jnp.abs(leaf))) == 0.0, f"depth_attn_value_gains[{i}] must init to 0"

    params = eqx.filter(model, eqx.is_inexact_array)
    dim_nums = train_mod.build_muon_dimension_numbers(params)
    wd_mask = train_mod.build_weight_decay_mask(params)

    assert len(dim_nums.transformer.depth_attn_value_gains) == layers + 1
    assert len(wd_mask.transformer.depth_attn_value_gains) == layers + 1
    for i, (dn, wd) in enumerate(
        zip(dim_nums.transformer.depth_attn_value_gains, wd_mask.transformer.depth_attn_value_gains)
    ):
        assert dn is None, f"depth_attn_value_gains[{i}] must route to AdamW (dim_num=None), got {dn}"
        assert wd is False, f"depth_attn_value_gains[{i}] must have weight_decay=0.0 (mask=False)"

    muon_n, adamw_n = train_mod.summarize_muon_param_routing(params)
    total_n = sum(int(x.size) for x in jax.tree_util.tree_leaves(params))
    assert muon_n + adamw_n == total_n
    assert muon_n / total_n > 0.97

    # Ensemble vmap (E=2) with tx.init inside eqx.filter_vmap (exact train.py pattern)
    small_cfg = _tiny_dual_axis_cfg(num_dual_axis_layers=2)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(small_cfg, k)

    ens_keys = jnp.stack([jax.random.PRNGKey(31), jax.random.PRNGKey(32)])
    ens_models, _ens_states = make_ens(ens_keys)

    # Use warmup_steps=0 so step-0 LR is strictly positive (> 0), proving zero decay behaviorally.
    tx, schedule = train_mod.setup_optimizers(
        base_learning_rate=1e-2,
        weight_decay=1e-1,
        warmup_steps=0,
        num_steps=100,
        optimizer="muon",
    )
    assert float(schedule(0)) > 0.0

    @eqx.filter_vmap
    def init_opt(m):
        return tx.init(eqx.filter(m, eqx.is_inexact_array))

    opt_state_ens = init_opt(ens_models)
    single_params = jax.tree_util.tree_map(
        lambda x: x[0], eqx.filter(ens_models, eqx.is_inexact_array)
    )
    single_opt = jax.tree_util.tree_map(lambda x: x[0], opt_state_ens)
    flags = train_mod.build_muon_telemetry_flags(single_params, single_opt)
    paths = [
        jax.tree_util.keystr(p)
        for p, _ in jax.tree_util.tree_leaves_with_path(single_params)
    ]
    gain_flags = [f for p, f in zip(paths, flags) if "depth_attn_value_gains" in p]
    assert len(gain_flags) == 3
    assert all(f is False for f in gain_flags)

    # Behavioral zero-weight-decay check at strictly positive LR + positive control on decay-eligible weight
    nonzero_theta = tuple(jnp.full((16,), 1.5, dtype=jnp.float32) for _ in range(3))
    p_nz = eqx.tree_at(lambda p: p.transformer.depth_attn_value_gains, single_params, nonzero_theta)
    zero_grads = jax.tree_util.tree_map(jnp.zeros_like, p_nz)
    updates, _ = tx.update(zero_grads, single_opt, p_nz)
    for i, upd in enumerate(updates.transformer.depth_attn_value_gains):
        np.testing.assert_array_equal(
            np.asarray(upd),
            np.zeros((16,), dtype=np.float32),
            err_msg=f"depth_attn_value_gains[{i}] must receive zero weight-decay update",
        )
    # Positive control: decay-eligible Muon matrix DOES receive nonzero decay update at step 0
    q_upd = np.asarray(updates.transformer.layers.time_attn.query_proj.weight)
    assert float(np.max(np.abs(q_upd))) > 1e-4, "Positive control: expected nonzero decay on Muon weight"


# ---------------------------------------------------------------------------
# 4. Remat, unroll, ensemble vmap, and microbatch accumulation parity (fast stack-level)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_remat_unroll_ensemble_and_microbatch_parity(dtype):
    stack = DualAxisTransformerStack(
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        head_dim=8,
        intermediate_dim=32,
        dropout_rate=0.0,
        num_keys=8,
        key=jax.random.PRNGKey(40),
        dual_axis_version=2,
        single_ffn=True,
    )
    stack = _populate_nonzero_stack(stack, seed=41, theta_range=(-3.0, 3.0))
    stack_t = change_fp_precision(stack, dtype)
    rope = precompute_frequencies(8, 16)
    x_batch = (jax.random.normal(jax.random.PRNGKey(42), (2, 4, 8, 16), dtype=jnp.float32) * 0.5).astype(dtype)
    w_loss = jnp.linspace(0.5, 1.5, 4 * 8 * 16, dtype=jnp.float32).reshape(4, 8, 16)

    def _loss(s, xb, *, remat_mode="off", unroll=False):
        def _one(xi):
            out = s(
                xi,
                rope,
                enable_dropout=False,
                unroll=unroll,
                remat=remat_mode,
                attention_implementation="xla",
            )
            return jnp.mean(out.astype(jnp.float32) * w_loss)

        return jnp.mean(jax.vmap(_one)(xb))

    prec_ctx = jax.default_matmul_precision("highest") if dtype == jnp.float32 else nullcontext()
    with prec_ctx:
        v_off, g_off = eqx.filter_value_and_grad(_loss)(stack_t, x_batch, remat_mode="off", unroll=False)
        v_freq, g_freq = eqx.filter_value_and_grad(_loss)(stack_t, x_batch, remat_mode="freq_only", unroll=False)
        v_full, g_full = eqx.filter_value_and_grad(_loss)(stack_t, x_batch, remat_mode="full", unroll=False)
        v_unroll, g_unroll = eqx.filter_value_and_grad(_loss)(stack_t, x_batch, remat_mode="off", unroll=True)

        tol_v = 1e-5 if dtype == jnp.float32 else 2e-3
        tol_g = 1e-4 if dtype == jnp.float32 else 2e-2
        for label, v_cmp, g_cmp in (
            ("freq_only", v_freq, g_freq),
            ("full", v_full, g_full),
            ("unroll", v_unroll, g_unroll),
        ):
            assert float(jnp.abs(v_off - v_cmp)) <= tol_v, f"{dtype}/{label}: loss diff"
            for (p, a), (_, b) in zip(
                jax.tree_util.tree_leaves_with_path(eqx.filter(g_off, eqx.is_array)),
                jax.tree_util.tree_leaves_with_path(eqx.filter(g_cmp, eqx.is_array)),
            ):
                a32 = np.asarray(a.astype(jnp.float32))
                b32 = np.asarray(b.astype(jnp.float32))
                assert np.all(np.isfinite(b32)), f"{dtype}/{label}: non-finite grad {jax.tree_util.keystr(p)}"
                np.testing.assert_allclose(
                    b32, a32, rtol=tol_g, atol=tol_g, err_msg=f"{dtype}/{label} {jax.tree_util.keystr(p)}"
                )

        # Nonzero finite gradients on every depth_attn_value_gains leaf
        for idx, gg in enumerate(g_off.depth_attn_value_gains):
            gg_np = np.asarray(gg.astype(jnp.float32))
            assert np.all(np.isfinite(gg_np))
            assert float(np.max(np.abs(gg_np))) > 0.0, f"Zero grad on depth_attn_value_gains[{idx}]"

        # Microbatch accumulation parity (2 microbatches of size 1 vs 1 batch of size 2)
        v_mb0, g_mb0 = eqx.filter_value_and_grad(_loss)(stack_t, x_batch[:1])
        v_mb1, g_mb1 = eqx.filter_value_and_grad(_loss)(stack_t, x_batch[1:])
        v_mb_avg = 0.5 * (v_mb0 + v_mb1)
        g_mb_avg = jax.tree_util.tree_map(
            lambda a, b: 0.5 * (a.astype(jnp.float32) + b.astype(jnp.float32)),
            eqx.filter(g_mb0, eqx.is_array),
            eqx.filter(g_mb1, eqx.is_array),
        )
        assert float(jnp.abs(v_off - v_mb_avg)) <= tol_v
        tol_mb = 1e-4 if dtype == jnp.float32 else 3e-2
        for (p, a), (_, b) in zip(
            jax.tree_util.tree_leaves_with_path(eqx.filter(g_off, eqx.is_array)),
            jax.tree_util.tree_leaves_with_path(g_mb_avg),
        ):
            np.testing.assert_allclose(
                np.asarray(b),
                np.asarray(a.astype(jnp.float32)),
                rtol=tol_mb,
                atol=tol_mb,
                err_msg=f"{dtype}/microbatch {jax.tree_util.keystr(p)}",
            )

        # Ensemble vmap parity (E=2 stacked vs individual calls)
        s2 = DualAxisTransformerStack(
            hidden_dim=16,
            num_layers=2,
            num_heads=2,
            head_dim=8,
            intermediate_dim=32,
            dropout_rate=0.0,
            num_keys=8,
            key=jax.random.PRNGKey(43),
            dual_axis_version=2,
            single_ffn=True,
        )
        s2_t = change_fp_precision(_populate_nonzero_stack(s2, seed=44, theta_range=(-3.0, 3.0)), dtype)
        ens_s = jax.tree_util.tree_map(
            lambda a, b: jnp.stack([a, b], axis=0) if eqx.is_array(a) else a, stack_t, s2_t
        )

        @eqx.filter_vmap(in_axes=(eqx.if_array(0), None, None))
        def _ens_fwd(s, xi, rf):
            return s(xi, rf, enable_dropout=False, attention_implementation="xla")

        ens_out = _ens_fwd(ens_s, x_batch[0], rope)
        ref0 = stack_t(x_batch[0], rope, enable_dropout=False, attention_implementation="xla")
        ref1 = s2_t(x_batch[0], rope, enable_dropout=False, attention_implementation="xla")
        tol_ens = 1e-4 if dtype == jnp.float32 else 2e-2
        np.testing.assert_allclose(
            np.asarray(ens_out[0].astype(jnp.float32)), np.asarray(ref0.astype(jnp.float32)), rtol=tol_ens, atol=tol_ens
        )
        np.testing.assert_allclose(
            np.asarray(ens_out[1].astype(jnp.float32)), np.asarray(ref1.astype(jnp.float32)), rtol=tol_ens, atol=tol_ens
        )


# ---------------------------------------------------------------------------
# 5. Core ML export mirror parity (non-zero theta in [-3, +3]) & StableHLO FP16 audit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rope_layout", ["half", "interleaved"])
def test_export_mirror_parity_with_nonzero_theta_and_fp16_safety(rope_layout: str):
    cfg = _tiny_dual_axis_cfg(num_dual_axis_layers=2)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(50))
    model = eqx.nn.inference_mode(_populate_nonzero_norm_attn_res(model, seed=51, theta_range=(-3.0, 3.0)))

    transformed = prepare_model_for_coreml_export(model, rope_layout=rope_layout)
    assert isinstance(transformed.transformer, ExportDualAxisTransformerStack)
    assert isinstance(transformed.transformer.layers, ExportDualAxisLayer)
    assert len(transformed.transformer.value_gains) == 3
    for g_folded, theta in zip(
        transformed.transformer.value_gains, model.transformer.depth_attn_value_gains
    ):
        expected_gain = 1.0 + 0.5 * jnp.tanh(theta.astype(jnp.float32))
        np.testing.assert_allclose(np.asarray(g_folded), np.asarray(expected_gain), rtol=1e-6, atol=1e-6)
        assert float(jnp.min(g_folded)) >= 0.5 - 1e-6
        assert float(jnp.max(g_folded)) <= 1.5 + 1e-6

    n = int(cfg["sample_rate"] * 0.15)
    rope = precompute_frequencies(get_model_attention_size(model), 32)
    mono = jax.random.normal(jax.random.PRNGKey(52), (n,), dtype=jnp.float32) * 0.2
    stereo = jax.random.normal(jax.random.PRNGKey(53), (2, n), dtype=jnp.float32) * 0.2
    inputs = {
        "silence": jnp.zeros((2, n), dtype=jnp.float32),
        "faint": stereo * 5e-4,
        "mono": jnp.stack([mono, mono], axis=0),
        "stereo": stereo,
        "clipped": jnp.clip(stereo * 20.0, -1.0, 1.0),
    }
    for label, x in inputs.items():
        _, ref = model.predict(
            state, x, rope, unroll_transformer=True, use_fft_stft=False, attention_implementation="xla"
        )
        _, got = transformed.predict(
            state, x, rope, unroll_transformer=True, use_fft_stft=False, attention_implementation="xla"
        )
        for head in ALL_7_HEADS:
            np.testing.assert_allclose(
                np.asarray(getattr(got, head)),
                np.asarray(getattr(ref, head)),
                rtol=1e-5,
                atol=1e-5,
                err_msg=f"{rope_layout}/{label}/{head}",
            )

    # Prove value_gains actively affect exported output
    zero_gains_model = eqx.tree_at(
        lambda m: m.transformer.depth_attn_value_gains,
        model,
        tuple(jnp.zeros_like(g) for g in model.transformer.depth_attn_value_gains),
    )
    _, got_full = transformed.predict(
        state, stereo, rope, unroll_transformer=True, use_fft_stft=False, attention_implementation="xla"
    )
    _, got_zero = prepare_model_for_coreml_export(zero_gains_model, rope_layout=rope_layout).predict(
        state, stereo, rope, unroll_transformer=True, use_fft_stft=False, attention_implementation="xla"
    )
    max_diff = max(
        float(jnp.max(jnp.abs(getattr(got_full, h) - getattr(got_zero, h)))) for h in ALL_7_HEADS
    )
    assert max_diff > 1e-2, f"Expected nonzero value_gains effect in export, got {max_diff}"

    # Directly exercise production attn_res_prepare_fp16_safe in pure FP16 arithmetic at |v| > 1000
    v_huge = jax.random.normal(jax.random.PRNGKey(54), (4, 8, 16), dtype=jnp.float32) * 2000.0
    q_mat = jnp.stack(model.transformer.depth_attn_queries, axis=0)
    ref_val, ref_lg = _attn_res_prepare(v_huge, q_mat, model.transformer.depth_attn_value_gains[0])
    val_huge, lg_huge = attn_res_prepare_fp16_safe(
        v_huge.astype(jnp.float16),
        q_mat.astype(jnp.float16),
        transformed.transformer.value_gains[0].astype(jnp.float16),
        compute_dtype=jnp.float16,
    )
    assert val_huge.dtype == jnp.float16 and lg_huge.dtype == jnp.float16
    assert bool(jnp.all(jnp.isfinite(val_huge)))
    assert bool(jnp.all(jnp.isfinite(lg_huge)))
    np.testing.assert_allclose(np.asarray(val_huge, np.float32), np.asarray(ref_val), rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(np.asarray(lg_huge, np.float32), np.asarray(ref_lg), rtol=2e-2, atol=2e-2)


def test_stablehlo_fp16_audit_and_five_input_prob_parity():
    cfg = _tiny_dual_axis_cfg(num_dual_axis_layers=3)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(60))
    model = eqx.nn.inference_mode(_populate_nonzero_norm_attn_res(model, seed=61, theta_range=(-3.0, 3.0)))

    duration = 0.15
    jax_exported, _ = export_model_to_stablehlo(
        model,
        state,
        sample_rate=cfg["sample_rate"],
        duration=duration,
        max_pos=32,
        dtype=jnp.float16,
        unroll_transformer=True,
        optimize=True,
        include_finger_release=True,
    )
    mlir = jax_exported.mlir_module()
    for forbidden in (
        "stablehlo.gather",
        "stablehlo.scatter",
        "stablehlo.while",
        "stablehlo.fft",
        "stablehlo.custom_call",
    ):
        assert forbidden not in mlir, f"Found forbidden op {forbidden} in StableHLO IR"

    rank5_count = sum(
        1
        for line in mlir.splitlines()
        if "tensor<" in line and any(t.count("x") >= 5 for t in line.split("tensor<")[1:])
    )
    assert rank5_count == 0, f"Found {rank5_count} rank-5+ tensor lines in StableHLO IR"

    n = int(cfg["sample_rate"] * duration)
    rope = precompute_frequencies(get_model_attention_size(model), 32)
    mono = jax.random.normal(jax.random.PRNGKey(62), (n,), dtype=jnp.float32) * 0.2
    stereo = jax.random.normal(jax.random.PRNGKey(63), (2, n), dtype=jnp.float32) * 0.2
    inputs = {
        "silence": jnp.zeros((2, n), dtype=jnp.float32),
        "faint": stereo * 5e-4,
        "mono": jnp.stack([mono, mono], axis=0),
        "stereo": stereo,
        "clipped": jnp.clip(stereo * 20.0, -1.0, 1.0),
    }
    for label, x_f32 in inputs.items():
        exp_out = jax_exported.call(x_f32.astype(jnp.float16))
        _, ref_f32 = model.predict(
            state, x_f32, rope, unroll_transformer=True, use_fft_stft=False, attention_implementation="xla"
        )
        for head in ALL_7_HEADS:
            got = np.asarray(getattr(exp_out, head), np.float32)
            ref = np.asarray(getattr(ref_f32, head), np.float32)
            assert np.all(np.isfinite(got)), f"Non-finite StableHLO FP16 output on {label}/{head}"
            assert float(np.min(got)) >= 0.0 and float(np.max(got)) <= 1.0
            np.testing.assert_allclose(got, ref, atol=1.5e-2, err_msg=f"FP16 vs FP32 {label}/{head}")


# ---------------------------------------------------------------------------
# 6. Orbax checkpoint save/load round-trip (L=10 at d=128/4h and d=192/6h)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,dim,heads,layers",
    [
        ("d128_h4_L10", 128, 4, 10),
        ("d192_h6_L10", 192, 6, 10),
    ],
    ids=["d128_h4_L10", "d192_h6_L10"],
)
def test_checkpoint_save_load_roundtrip_l10(
    tmp_path: Path, label: str, dim: int, heads: int, layers: int
):
    cfg = _tiny_dual_axis_cfg(
        dual_axis_dim=dim,
        dual_axis_heads=heads,
        num_dual_axis_layers=layers,
        dual_axis_single_ffn=True,
        dual_axis_ffn_expansion=2.5,
    )
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(70))
    model = _populate_nonzero_norm_attn_res(model, seed=71, theta_range=(-2.5, 2.5))

    ens_params = jax.tree_util.tree_map(
        lambda x: x[None, ...], eqx.filter(model, eqx.is_inexact_array)
    )
    ens_state = jax.tree_util.tree_map(
        lambda x: x[None, ...] if eqx.is_array(x) else x, state
    )

    ckpt_dir = tmp_path / f"ckpt_{label}"
    mgr = ocp.CheckpointManager(
        ckpt_dir,
        item_names=("params", "state"),
        options=ocp.CheckpointManagerOptions(create=True, max_to_keep=2),
        metadata=get_model_metadata(cfg),
    )
    mgr.save(
        step=1,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(ens_params),
            state=ocp.args.StandardSave(ens_state),
        ),
    )
    mgr.wait_until_finished()

    restored, restored_state = load_newest_checkpoint(ckpt_dir, model_replication=False)
    assert isinstance(restored.transformer, DualAxisTransformerStack)
    assert len(restored.transformer.depth_attn_value_gains) == layers + 1
    for i, (orig_g, rest_g) in enumerate(
        zip(model.transformer.depth_attn_value_gains, restored.transformer.depth_attn_value_gains)
    ):
        np.testing.assert_array_equal(
            np.asarray(rest_g),
            np.asarray(orig_g),
            err_msg=f"{label}: depth_attn_value_gains[{i}] mismatch after restore",
        )

    n = int(cfg["sample_rate"] * 0.10)
    audio = jax.random.normal(jax.random.PRNGKey(72), (2, n), dtype=jnp.float32) * 0.15
    rope = precompute_frequencies(get_model_attention_size(restored), 32)
    _, orig_probs = eqx.nn.inference_mode(model).predict(
        state, audio, rope, attention_implementation="xla"
    )
    _, rest_probs = eqx.nn.inference_mode(restored).predict(
        restored_state, audio, rope, attention_implementation="xla"
    )
    for head in ALL_7_HEADS:
        np.testing.assert_allclose(
            np.asarray(getattr(rest_probs, head)),
            np.asarray(getattr(orig_probs, head)),
            rtol=1e-6,
            atol=1e-6,
            err_msg=f"{label}/{head}",
        )
