"""Comprehensive CPU unit tests for NorMuon (arXiv:2510.05491) optimizer integration."""

from __future__ import annotations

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
from normuon import (
    DEFAULT_NORMUON_BETA2,
    DEFAULT_NORMUON_EPS,
    NorMuonVarianceState,
    normuon,
    scale_by_normuon,
    scale_by_normuon_variance,
    validate_normuon_beta2,
    validate_normuon_eps,
)
from rope import precompute_frequencies
import train as train_module


def _tiny_dual_axis_config():
    cfg = dict(model_config)
    cfg.update(
        stem="dft-harmonic",
        backbone="dual-axis",
        sample_rate=1600,
        dft_fmax=800.0,
        dft_hop_length=20,
        dft_n_fft=64,
        dft_short_n_fft=32,
        dft_backbone_channels=[8, 16],
        dual_axis_dim=16,
        dual_axis_heads=2,
        num_dual_axis_layers=2,
        dual_axis_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    return cfg


def _arm3_dual_axis_config():
    """Real DualAxis v2 Arm 3 (L=10 + B1 + C) configuration."""
    cfg = dict(model_config)
    cfg.update(
        stem="dft-harmonic",
        backbone="dual-axis",
        dual_axis_dim=96,
        dual_axis_heads=3,
        num_dual_axis_layers=10,
        dual_axis_version=2,
        decoder_feedback_kernel_size=5,
        finger_release_head=True,
        finger_release_refine=True,
    )
    return cfg


def _frob_norm(x: jnp.ndarray, axes: tuple[int, ...]) -> np.ndarray:
    return np.asarray(jnp.sqrt(jnp.sum(jnp.square(x.astype(jnp.float32)), axis=axes)))


def test_uniform_row_norms_exact_equivalence_with_optax_muon():
    """When output-neuron norms are uniform, NorMuon matches optax.contrib.muon(consistent_rms=0.2)."""
    # Orthogonal / identity matrices have uniform row norms across all steps.
    eye_2d = jnp.eye(16, dtype=jnp.float32)
    # Stacked 3D (L=3, 8, 8) orthogonal matrices with different per-layer scales
    q0, _ = jnp.linalg.qr(jax.random.normal(jax.random.PRNGKey(1), (8, 8)))
    q1, _ = jnp.linalg.qr(jax.random.normal(jax.random.PRNGKey(2), (8, 8)))
    q2, _ = jnp.linalg.qr(jax.random.normal(jax.random.PRNGKey(3), (8, 8)))
    stacked_3d = jnp.stack([q0 * 0.5, q1 * 2.0, q2 * 4.0], axis=0)
    # 4D Conv2d (4, 4, 3, 3) with identical per-output-channel Frobenius energy
    conv_base = jnp.eye(4, dtype=jnp.float32)[:, :, None, None] * jnp.ones((1, 1, 3, 3), dtype=jnp.float32)
    # 1D bias routed to AdamW
    bias_1d = jnp.linspace(-0.5, 0.5, 16, dtype=jnp.float32)

    params = {
        "linear": jnp.zeros_like(eye_2d),
        "stacked": jnp.zeros_like(stacked_3d),
        "conv2d": jnp.zeros_like(conv_base),
        "bias": jnp.zeros_like(bias_1d),
    }
    dim_nums = {
        "linear": optax.contrib.MuonDimensionNumbers(reduction_axis=1, output_axis=0),
        "stacked": optax.contrib.MuonDimensionNumbers(reduction_axis=-1, output_axis=-2),
        "conv2d": optax.contrib.MuonDimensionNumbers(reduction_axis=(1, 2, 3), output_axis=0),
        "bias": None,
    }

    common = dict(
        learning_rate=3e-3,
        ns_steps=5,
        beta=0.95,
        weight_decay=0.005,
        mu_dtype=jnp.float32,
        nesterov=True,
        adam_b1=0.9,
        adam_b2=0.999,
        adam_weight_decay=0.0,
        adam_learning_rate=1e-4,
        muon_weight_dimension_numbers=dim_nums,
        consistent_rms=0.2,
    )
    tx_muon = optax.contrib.muon(**common)
    tx_normuon = normuon(**common, beta2=0.95)

    st_muon = tx_muon.init(params)
    st_normuon = tx_normuon.init(params)
    p_muon, p_normuon = params, params

    grads = {
        "linear": eye_2d,
        "stacked": stacked_3d,
        "conv2d": conv_base,
        "bias": bias_1d,
    }
    for step in range(4):
        scale = 1.0 + 0.25 * step
        g_step = jax.tree.map(lambda g: g * scale, grads)
        u_m, st_muon = tx_muon.update(g_step, st_muon, p_muon)
        u_nm, st_normuon = tx_normuon.update(g_step, st_normuon, p_normuon)
        for key in params:
            np.testing.assert_allclose(
                np.asarray(u_nm[key]),
                np.asarray(u_m[key]),
                rtol=1e-5,
                atol=1e-6,
                err_msg=f"Mismatch at step {step} for leaf {key!r}",
            )
        p_muon = optax.apply_updates(p_muon, u_m)
        p_normuon = optax.apply_updates(p_normuon, u_nm)

    # Also verify standalone scale_by_normuon(..., consistent_rms=0.2) matches scale_by_muon + scale_by_shape
    lin_dn = optax.contrib.MuonDimensionNumbers(reduction_axis=1, output_axis=0)
    tx_scale_nm = scale_by_normuon(
        weight_dimension_numbers=lin_dn,
        consistent_rms=0.2,
        mu_dtype=jnp.float32,
    )
    tx_scale_m = optax.chain(
        optax.contrib.scale_by_muon(
            weight_dimension_numbers=lambda t: jax.tree.map(lambda _: lin_dn, t),
            mu_dtype=jnp.float32,
        ),
        optax.contrib._muon.scale_by_shape(
            weight_dimension_numbers=lambda t: jax.tree.map(lambda _: lin_dn, t),
            consistent_rms=0.2,
        ),
    )
    u_snm, _ = tx_scale_nm.update(eye_2d, tx_scale_nm.init(eye_2d))
    u_sm, _ = tx_scale_m.update(eye_2d, tx_scale_m.init(eye_2d))
    np.testing.assert_allclose(np.asarray(u_snm), np.asarray(u_sm), rtol=1e-5, atol=1e-6)


def test_skewed_neuron_boost_and_exact_frobenius_norm_preservation():
    """A 100x weaker output neuron row is boosted relative to dominant rows while ||O_final||_F == ||O_t||_F."""
    key = jax.random.PRNGKey(7)
    raw = jax.random.normal(key, (8, 16), dtype=jnp.float32)
    # Normalize every row to unit norm, then shrink row 0 by 100x
    unit_rows = raw / jnp.linalg.norm(raw, axis=1, keepdims=True)
    skewed_O = unit_rows.at[0].set(unit_rows[0] * 0.01)

    dn = optax.contrib.MuonDimensionNumbers(reduction_axis=1, output_axis=0)
    tx = scale_by_normuon_variance(beta2=0.95, eps=1e-10, weight_dimension_numbers=dn)
    state = tx.init(skewed_O)
    assert state.second_moment.shape == (8, 1)
    assert state.second_moment.dtype == jnp.float32

    orig_frob = float(jnp.linalg.norm(skewed_O, ord="fro"))
    orig_row_norms = np.asarray(jnp.linalg.norm(skewed_O, axis=1))
    assert np.isclose(orig_row_norms[0] / orig_row_norms[1], 0.01, rtol=1e-6)

    # Step 1: v_1 = (1 - beta2) * v_mean -> step_size equalizes all rows, Frobenius norm preserved exactly
    out1, state1 = tx.update(skewed_O, state)
    out1_frob = float(jnp.linalg.norm(out1, ord="fro"))
    out1_row_norms = np.asarray(jnp.linalg.norm(out1, axis=1))

    np.testing.assert_allclose(out1_frob, orig_frob, rtol=1e-6, atol=1e-6)
    # Relative to dominant row 1, row 0 was boosted by 100x (ratio went from 0.01 -> 1.0)
    np.testing.assert_allclose(out1_row_norms[0] / out1_row_norms[1], 1.0, rtol=1e-5)
    assert out1_row_norms[0] > 50.0 * orig_row_norms[0]
    assert out1_row_norms[1] < orig_row_norms[1]

    # Multi-step: verify EMA carries history when row 0 suddenly spikes on step 2
    spiked_O = unit_rows.at[0].set(unit_rows[0] * 1.0)
    out2, state2 = tx.update(spiked_O, state1)
    out2_frob = float(jnp.linalg.norm(out2, ord="fro"))
    np.testing.assert_allclose(out2_frob, float(jnp.linalg.norm(spiked_O, ord="fro")), rtol=1e-6)
    # Because row 0 had low historical variance, its step 2 norm is larger than row 1's
    out2_row_norms = np.asarray(jnp.linalg.norm(out2, axis=1))
    assert out2_row_norms[0] > out2_row_norms[1]

    # Verify algebraic invariance to zero-init bias factor (1 - beta2^t) across multiple steps
    # in the sqrt(v_t) >> eps regime against the exact paper Algorithm 1 reference denominator.
    v_ref = jnp.zeros((8, 1), dtype=jnp.float32)
    st_check = tx.init(skewed_O)
    for t, mat in enumerate((skewed_O, spiked_O, skewed_O * 2.0), start=1):
        out_impl, st_check = tx.update(mat, st_check)
        v_mean = jnp.mean(jnp.square(mat), axis=1, keepdims=True)
        v_ref = 0.95 * v_ref + 0.05 * v_mean
        v_hat = v_ref / (1.0 - 0.95 ** t)
        o_prime = mat / (jnp.sqrt(v_hat) + 1e-10)
        out_ref = o_prime * (jnp.linalg.norm(mat, ord="fro") / jnp.linalg.norm(o_prime, ord="fro"))
        np.testing.assert_allclose(np.asarray(out_impl), np.asarray(out_ref), rtol=1e-5, atol=1e-6)


def test_algorithm1_epsilon_placement_mixed_scale_and_fresh_tiny_slices():
    """Verify Algorithm 1 denominator 1/(sqrt(v)+eps) on mixed-scale rows and norm preservation on tiny slices."""
    dn = optax.contrib.MuonDimensionNumbers(reduction_axis=1, output_axis=0)
    tx = scale_by_normuon_variance(beta2=0.95, eps=1e-10, weight_dimension_numbers=dn)

    # Mixed-scale rows [1.0] vs [1e-6]: with 1/(sqrt(v) + 1e-10), weak/strong ratio is ~0.999553
    # (whereas clamping inside rsqrt(max(v, 1e-10)) would wrongly yield ~0.022361).
    mixed = jnp.array([[1.0], [1e-6]], dtype=jnp.float32)
    out_mixed, _ = tx.update(mixed, tx.init(mixed))
    ratio = float(jnp.abs(out_mixed[1, 0]) / jnp.abs(out_mixed[0, 0]))
    expected_denom_weak = np.sqrt(0.05 * (1e-6 ** 2)) + 1e-10
    expected_denom_strong = np.sqrt(0.05 * (1.0 ** 2)) + 1e-10
    expected_ratio = (1e-6 / expected_denom_weak) / (1.0 / expected_denom_strong)
    np.testing.assert_allclose(ratio, expected_ratio, rtol=1e-5, atol=1e-6)
    assert ratio > 0.999
    np.testing.assert_allclose(
        float(jnp.linalg.norm(out_mixed, ord="fro")),
        float(jnp.linalg.norm(mixed, ord="fro")),
        rtol=1e-6,
        atol=1e-7,
    )

    # Fresh-state tiny nonzero slices (dense and sparse) must preserve exact relative Frobenius norm
    for mag in (1e-12, 1e-16, 1e-18):
        tiny_slice = jnp.array([[mag]], dtype=jnp.float32)
        out_tiny, st_tiny = tx.update(tiny_slice, tx.init(tiny_slice))
        assert bool(jnp.all(jnp.isfinite(out_tiny)))
        assert bool(jnp.all(jnp.isfinite(st_tiny.second_moment)))
        np.testing.assert_allclose(
            float(jnp.linalg.norm(out_tiny, ord="fro")),
            mag,
            rtol=1e-5,
            atol=0.0,
        )

    # Sparse (1, 128) tiny slice: row_sq_sum = 1e-36 (normal FP32) even when mean = 7.8e-39 < normal min
    sparse_tiny = jnp.zeros((1, 128), dtype=jnp.float32).at[0, 0].set(1e-18)
    out_sparse, st_sparse = tx.update(sparse_tiny, tx.init(sparse_tiny))
    assert bool(jnp.all(jnp.isfinite(out_sparse)))
    assert bool(jnp.all(jnp.isfinite(st_sparse.second_moment)))
    np.testing.assert_allclose(
        float(jnp.linalg.norm(out_sparse, ord="fro")),
        1e-18,
        rtol=1e-5,
        atol=0.0,
    )

    # Adaptive mode is explicitly rejected so batched layer/ensemble slice independence cannot break
    with pytest.raises(ValueError, match="adaptive=True"):
        scale_by_normuon(adaptive=True)
    with pytest.raises(ValueError, match="adaptive=True"):
        normuon(learning_rate=1e-3, adaptive=True)


def test_stacked_layer_and_ensemble_slice_independence():
    """vmap-stacked (L, out, in) and ensemble (E, L, out, in) normalize & preserve norm independently per slice."""
    key = jax.random.PRNGKey(19)
    k1, k2 = jax.random.split(key)
    dn = optax.contrib.MuonDimensionNumbers(reduction_axis=-1, output_axis=-2)

    # 1. Stacked layers (L=4, out=10, in=12)
    stacked = jax.random.normal(k1, (4, 10, 12), dtype=jnp.float32)
    # Give each layer wildly different overall and row-wise scales
    layer_scales = jnp.array([0.05, 1.0, 5.0, 20.0], dtype=jnp.float32)[:, None, None]
    row_scales = jnp.linspace(0.02, 2.0, 10, dtype=jnp.float32)[None, :, None]
    stacked = stacked * layer_scales * row_scales

    tx_var = scale_by_normuon_variance(beta2=0.95, weight_dimension_numbers=dn)
    st_base = tx_var.init(stacked)
    assert st_base.second_moment.shape == (4, 10, 1)

    out_base, st_base_1 = tx_var.update(stacked, st_base)
    np.testing.assert_allclose(
        _frob_norm(out_base, axes=(-2, -1)),
        _frob_norm(stacked, axes=(-2, -1)),
        rtol=1e-5,
        atol=1e-6,
    )

    # Perturb layer 0 drastically -> layers 1, 2, 3 MUST be bit-for-bit identical!
    stacked_perturbed = stacked.at[0].set(stacked[0] * 1000.0 + 7.5)
    out_pert, st_pert_1 = tx_var.update(stacked_perturbed, st_base)
    assert not bool(jnp.allclose(out_base[0], out_pert[0]))
    for layer_idx in (1, 2, 3):
        assert bool(jnp.array_equal(out_base[layer_idx], out_pert[layer_idx]))
        assert bool(jnp.array_equal(st_base_1.second_moment[layer_idx], st_pert_1.second_moment[layer_idx]))

    # Also test end-to-end scale_by_normuon on stacked (L, out, in)
    tx_full = scale_by_normuon(weight_dimension_numbers=dn, consistent_rms=0.2, mu_dtype=jnp.float32)
    st_full = tx_full.init(stacked)
    u_full_base, _ = tx_full.update(stacked, st_full)
    u_full_pert, _ = tx_full.update(stacked_perturbed, st_full)
    for layer_idx in (1, 2, 3):
        assert bool(jnp.array_equal(u_full_base[layer_idx], u_full_pert[layer_idx]))

    # 2. Explicit 4D ensemble+stacked (E=3, L=4, out=8, in=10)
    ens_stacked = jax.random.normal(k2, (3, 4, 8, 10), dtype=jnp.float32)
    ens_scales = jnp.array([0.1, 1.0, 10.0], dtype=jnp.float32)[:, None, None, None]
    ens_stacked = ens_stacked * ens_scales * jnp.linspace(0.05, 3.0, 8)[None, None, :, None]

    st_ens = tx_var.init(ens_stacked)
    assert st_ens.second_moment.shape == (3, 4, 8, 1)

    out_ens_base, st_ens_1 = tx_var.update(ens_stacked, st_ens)
    np.testing.assert_allclose(
        _frob_norm(out_ens_base, axes=(-2, -1)),
        _frob_norm(ens_stacked, axes=(-2, -1)),
        rtol=1e-5,
        atol=1e-6,
    )

    # Perturb ensemble member 0 only -> members 1 & 2 MUST be bit-for-bit identical!
    ens_perturbed = ens_stacked.at[0].set(jnp.zeros_like(ens_stacked[0]))
    out_ens_pert, st_ens_pert_1 = tx_var.update(ens_perturbed, st_ens)
    assert float(jnp.max(jnp.abs(out_ens_pert[0]))) == 0.0
    for member_idx in (1, 2):
        assert bool(jnp.array_equal(out_ens_base[member_idx], out_ens_pert[member_idx]))
        assert bool(jnp.array_equal(st_ens_1.second_moment[member_idx], st_ens_pert_1.second_moment[member_idx]))

    # Perturb only slice (member=1, layer=2) -> all other (e, l) slices MUST be bit-for-bit identical!
    ens_slice_pert = ens_stacked.at[1, 2].set(ens_stacked[1, 2] * -50.0)
    out_slice_pert, st_slice_pert_1 = tx_var.update(ens_slice_pert, st_ens)
    for e in range(3):
        for l in range(4):
            if (e, l) == (1, 2):
                assert not bool(jnp.allclose(out_ens_base[e, l], out_slice_pert[e, l]))
            else:
                assert bool(jnp.array_equal(out_ens_base[e, l], out_slice_pert[e, l]))
                assert bool(jnp.array_equal(st_ens_1.second_moment[e, l], st_slice_pert_1.second_moment[e, l]))


def test_conv1d_and_conv2d_per_out_channel_variance_and_norm_preservation():
    """3D Conv1d (out, in, k) and 4D Conv2d (out, in, kh, kw) track per-out_channel variance & preserve norm."""
    k1, k2 = jax.random.split(jax.random.PRNGKey(29))

    # 3D Conv1d: (out=6, in=8, k=5)
    conv1d_dn = optax.contrib.MuonDimensionNumbers(reduction_axis=(1, 2), output_axis=0)
    raw_1d = jax.random.normal(k1, (6, 8, 5), dtype=jnp.float32)
    unit_1d = raw_1d / jnp.linalg.norm(raw_1d, axis=(1, 2), keepdims=True)
    skewed_1d = unit_1d.at[0].set(unit_1d[0] * 0.01)

    tx_1d = scale_by_normuon_variance(beta2=0.95, weight_dimension_numbers=conv1d_dn)
    st_1d = tx_1d.init(skewed_1d)
    assert st_1d.second_moment.shape == (6, 1, 1)
    assert st_1d.second_moment.dtype == jnp.float32

    out_1d, st_1d_next = tx_1d.update(skewed_1d, st_1d)
    np.testing.assert_allclose(
        float(jnp.linalg.norm(out_1d)),
        float(jnp.linalg.norm(skewed_1d)),
        rtol=1e-6,
        atol=1e-6,
    )
    ch_norms_1d = np.asarray(jnp.sqrt(jnp.sum(jnp.square(out_1d), axis=(1, 2))))
    np.testing.assert_allclose(ch_norms_1d[0] / ch_norms_1d[1], 1.0, rtol=1e-5)
    expected_v1_1d = 0.05 * jnp.mean(jnp.square(skewed_1d), axis=(1, 2), keepdims=True)
    np.testing.assert_allclose(np.asarray(st_1d_next.second_moment), np.asarray(expected_v1_1d), rtol=1e-6)

    # 4D Conv2d: (out=8, in=4, kh=3, kw=3)
    conv2d_dn = optax.contrib.MuonDimensionNumbers(reduction_axis=(1, 2, 3), output_axis=0)
    raw_2d = jax.random.normal(k2, (8, 4, 3, 3), dtype=jnp.float32)
    unit_2d = raw_2d / jnp.sqrt(jnp.sum(jnp.square(raw_2d), axis=(1, 2, 3), keepdims=True))
    skewed_2d = unit_2d.at[2].set(unit_2d[2] * 0.01)

    tx_2d = scale_by_normuon_variance(beta2=0.95, weight_dimension_numbers=conv2d_dn)
    st_2d = tx_2d.init(skewed_2d)
    assert st_2d.second_moment.shape == (8, 1, 1, 1)
    assert st_2d.second_moment.dtype == jnp.float32

    out_2d, st_2d_next = tx_2d.update(skewed_2d, st_2d)
    np.testing.assert_allclose(
        float(jnp.linalg.norm(out_2d)),
        float(jnp.linalg.norm(skewed_2d)),
        rtol=1e-6,
        atol=1e-6,
    )
    ch_norms_2d = np.asarray(jnp.sqrt(jnp.sum(jnp.square(out_2d), axis=(1, 2, 3))))
    np.testing.assert_allclose(ch_norms_2d[2] / ch_norms_2d[0], 1.0, rtol=1e-5)
    expected_v1_2d = 0.05 * jnp.mean(jnp.square(skewed_2d), axis=(1, 2, 3), keepdims=True)
    np.testing.assert_allclose(np.asarray(st_2d_next.second_moment), np.asarray(expected_v1_2d), rtol=1e-6)


def test_zero_tiny_dead_row_alternating_bf16_and_tuple_pytree_finiteness():
    """0 NaNs/Infs on zero grads, alternating zero/nonzero, dead neuron rows, tiny grads, BF16, and 2-tuples."""
    dn = optax.contrib.MuonDimensionNumbers(reduction_axis=1, output_axis=0)

    # 1. Full normuon on BF16 params with a 2-tuple PyTree (verifies _LeafPair never collides with 2-tuples)
    w_a = jnp.ones((8, 12), dtype=jnp.bfloat16)
    w_b = jnp.ones((6, 10), dtype=jnp.bfloat16)
    params_tuple = (w_a, w_b)

    tx = normuon(
        learning_rate=3e-3,
        beta=0.95,
        beta2=0.95,
        weight_decay=0.0,
        mu_dtype=jnp.float32,
        v_dtype=jnp.float32,
        muon_weight_dimension_numbers=(dn, dn),
        consistent_rms=0.2,
    )
    state = tx.init(params_tuple)

    # Verify BOTH Muon first-moment and NorMuon second-moment states are strictly FP32
    muon_chain_state = state.inner_states["muon"].inner_state
    assert isinstance(muon_chain_state[0], optax.contrib.MuonState)
    assert isinstance(muon_chain_state[1], NorMuonVarianceState)
    assert all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(muon_chain_state[0].mu))
    assert all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(muon_chain_state[1].second_moment))

    zeros = (jnp.zeros_like(w_a), jnp.zeros_like(w_b))
    tiny = (jnp.full_like(w_a, 1e-12), jnp.full_like(w_b, 1e-20))
    nonzero = (
        jax.random.normal(jax.random.PRNGKey(31), w_a.shape, dtype=jnp.bfloat16),
        jax.random.normal(jax.random.PRNGKey(32), w_b.shape, dtype=jnp.bfloat16),
    )
    dead_row = (
        nonzero[0].at[0].set(jnp.bfloat16(0.0)),
        nonzero[1].at[2].set(jnp.bfloat16(0.0)),
    )

    # Step 1: exact all-zero gradients -> exact 0 updates & strictly finite state
    u0, state = tx.update(zeros, state, params_tuple)
    assert isinstance(u0, tuple) and len(u0) == 2
    for u in u0:
        assert bool(jnp.all(jnp.isfinite(u)))
        assert float(jnp.max(jnp.abs(u))) == 0.0

    # Alternating: nonzero -> zero -> dead_row -> tiny -> zero -> nonzero
    for idx, g_step in enumerate((nonzero, zeros, dead_row, tiny, zeros, nonzero)):
        u_step, state = tx.update(g_step, state, params_tuple)
        for leaf in jax.tree.leaves(u_step):
            assert bool(jnp.all(jnp.isfinite(leaf))), f"Non-finite update at step {idx}"
        for leaf in jax.tree.leaves(state):
            assert bool(jnp.all(jnp.isfinite(leaf))), f"Non-finite state at step {idx}"
        muon_st = state.inner_states["muon"].inner_state
        assert all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(muon_st[0].mu))
        assert all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(muon_st[1].second_moment))

    # 2. Standalone scale_by_normuon_variance on BF16 input with an exact dead neuron row
    tx_var = scale_by_normuon_variance(beta2=0.95, eps=1e-10, weight_dimension_numbers=dn)
    bf16_dead = jax.random.normal(jax.random.PRNGKey(33), (8, 12), dtype=jnp.bfloat16).at[3].set(0.0)
    st_v = tx_var.init(bf16_dead)
    assert st_v.second_moment.dtype == jnp.float32
    out_v, st_v_next = tx_var.update(bf16_dead, st_v)
    assert out_v.dtype == jnp.bfloat16
    assert st_v_next.second_moment.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(out_v)))
    assert float(jnp.max(jnp.abs(out_v[3]))) == 0.0
    np.testing.assert_allclose(
        float(jnp.linalg.norm(out_v.astype(jnp.float32), ord="fro")),
        float(jnp.linalg.norm(bf16_dead.astype(jnp.float32), ord="fro")),
        rtol=2e-2,  # BF16 output quantization tolerance
    )


def test_arm3_dual_axis_routing_weight_decay_and_telemetry_parity():
    """Real DualAxis Arm 3 (L=10 + B1 + C) has exact ~98.7% Muon / 1.3% AdamW split & proper weight decay."""
    cfg = _arm3_dual_axis_config()
    model, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(42))
    params = eqx.filter(model, eqx.is_inexact_array)

    muon_count, adamw_count = train_module.summarize_muon_param_routing(params)
    muon_frac = muon_count / (muon_count + adamw_count)
    assert 0.98 <= muon_frac <= 0.995, (
        f"Expected ~98.7% Muon routing on Arm 3 (L=10+B1+C), got {muon_frac:.4%} "
        f"({muon_count:,} Muon / {adamw_count:,} AdamW)"
    )

    tx_muon, sched_muon = train_module.setup_optimizers(
        base_learning_rate=1e-4,
        weight_decay=0.005,
        warmup_steps=10,
        num_steps=100,
        optimizer="muon",
    )
    tx_normuon, sched_normuon = train_module.setup_optimizers(
        base_learning_rate=1e-4,
        weight_decay=0.005,
        warmup_steps=10,
        num_steps=100,
        optimizer="normuon",
        normuon_beta2=0.95,
    )
    assert np.isclose(float(sched_normuon(10)), float(sched_muon(10)), rtol=1e-6)

    # Set non-zero ones on all leaves so weight decay is directly observable under zero gradients
    ones_params = jax.tree.map(jnp.ones_like, params)
    opt_state_muon = tx_muon.init(ones_params)
    opt_state_normuon = tx_normuon.init(ones_params)

    assert train_module.is_muon_opt_state(opt_state_normuon) is True
    assert train_module.build_muon_telemetry_flags(
        ones_params, opt_state_normuon
    ) == train_module.build_muon_telemetry_flags(ones_params, opt_state_muon)

    # Verify NorMuonVarianceState is present and strictly FP32
    nm_var_state = opt_state_normuon[1].inner_states["muon"].inner_state[1]
    assert isinstance(nm_var_state, NorMuonVarianceState)
    nm_v_leaves = jax.tree.leaves(nm_var_state.second_moment)
    assert len(nm_v_leaves) > 0
    assert all(leaf.dtype == jnp.float32 for leaf in nm_v_leaves)

    # Under zero gradients (at warmup=0 so lr > 0), verify exact weight decay masking
    tx_wd, _ = train_module.setup_optimizers(
        base_learning_rate=1e-2,
        weight_decay=0.005,
        warmup_steps=0,
        num_steps=10,
        optimizer="normuon",
    )
    st_wd = tx_wd.init(ones_params)
    zero_grads = jax.tree.map(jnp.zeros_like, ones_params)
    updates, _ = tx_wd.update(zero_grads, st_wd, ones_params)

    assert all(bool(jnp.all(jnp.isfinite(u))) for u in jax.tree.leaves(updates))

    # AdamW partition (adam_weight_decay=0.0): depth_attn_queries, norms, biases, embeddings, heads -> EXACT 0.0
    for q_upd in updates.transformer.depth_attn_queries:
        assert float(jnp.max(jnp.abs(q_upd))) == 0.0
    assert float(jnp.max(jnp.abs(updates.transformer.freq_pos_emb))) == 0.0
    assert float(jnp.max(jnp.abs(updates.transformer.layers.freq_attn_norm.weight))) == 0.0
    assert float(jnp.max(jnp.abs(updates.transformer.layers.freq_attn_norm.bias))) == 0.0
    assert float(jnp.max(jnp.abs(updates.transformer.layers.freq_ffn.in_proj.bias))) == 0.0
    assert float(jnp.max(jnp.abs(updates.decoder.onset_head.weight))) == 0.0
    assert float(jnp.max(jnp.abs(updates.decoder.onset_head.bias))) == 0.0
    assert float(jnp.max(jnp.abs(updates.decoder.key_frame_head.weight))) == 0.0
    assert float(jnp.max(jnp.abs(updates.decoder.key_offset_head.weight))) == 0.0
    assert float(jnp.max(jnp.abs(updates.decoder.cond_gamma))) == 0.0

    # Muon partition (weight_decay=0.005): hidden 2D/3D/4D kernels MUST decay
    expected_decay = 1e-2 * train_module.DEFAULT_MUON_LR_MULTIPLIER * 0.005
    for kernel_upd in (
        updates.transformer.layers.freq_attn.query_proj.weight,
        updates.transformer.layers.time_ffn.in_proj.weight,
        updates.dft_stem.backbone.blocks[0].conv1.weight,
        updates.dft_stem.backbone.blocks[0].skip_proj.weight,
        updates.dft_stem.backbone.freq_to_key.freq_weight,
        updates.decoder.cond_conv.weight,
        updates.decoder.pedal_conv.weight,
    ):
        np.testing.assert_allclose(
            np.asarray(jnp.abs(kernel_upd)),
            expected_decay,
            rtol=1e-5,
            atol=1e-7,
        )


def test_normuon_5step_smoke_training_and_mixed_validity_ensemble():
    """5-step BF16 smoke training drops loss cleanly & ensemble skip_step isolates NorMuon state."""
    cfg = _tiny_dual_axis_config()
    tx, _ = train_module.setup_optimizers(
        base_learning_rate=2e-2,
        weight_decay=5e-3,
        warmup_steps=0,
        num_steps=10,
        optimizer="normuon",
        normuon_beta2=0.95,
    )

    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(55))
    attn_size = cfg["dual_axis_dim"] // cfg["dual_axis_heads"]
    rope = precompute_frequencies(attn_size, 64)
    t = np.arange(200, dtype=np.float32) / float(cfg["sample_rate"])
    tone = np.sin(2.0 * np.pi * 261.63 * t)
    x = jnp.asarray(np.stack([np.stack([tone, tone])], axis=0), dtype=jnp.bfloat16)
    y = jnp.zeros((1, 10, PACKED_TARGET_DIM), dtype=jnp.float32).at[:, 2:7, 39].set(1.0)

    def loss_fn(m_bf16):
        (logits, _), _ = jax.vmap(m_bf16, in_axes=(0, None, None), out_axes=(0, None))(x, state, rope)
        return compute_transcription_loss(logits, y)

    opt_s = tx.init(eqx.filter(model, eqx.is_inexact_array))
    losses = []
    for _ in range(5):
        m_bf16 = change_fp_precision(model, dtype=jnp.bfloat16)
        loss, grads_bf16 = eqx.filter_value_and_grad(loss_fn)(m_bf16)
        grads_fp32 = jax.tree.map(
            lambda g: g.astype(jnp.float32) if eqx.is_inexact_array(g) else g,
            grads_bf16,
        )
        params_fp32 = eqx.filter(model, eqx.is_inexact_array)
        upd, opt_s = tx.update(grads_fp32, opt_s, params_fp32)
        model = eqx.apply_updates(model, upd)
        losses.append(float(loss))

    assert all(np.isfinite(v) for v in losses)
    assert losses[-1] < losses[0], f"Expected 5-step NorMuon loss drop, got {losses}"
    # Verify NorMuon second_moment buffer actually accumulated non-zero variance
    v_leaves = jax.tree.leaves(opt_s[1].inner_states["muon"].inner_state[1].second_moment)
    assert all(leaf.dtype == jnp.float32 for leaf in v_leaves)
    assert any(float(jnp.max(leaf)) > 0.0 for leaf in v_leaves)

    # Mixed-validity E=2 ensemble: member 0 updates, member 1 skipped with NaN grads
    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    ens_model, _ = make_ens(jax.random.split(jax.random.PRNGKey(61), 2))
    ens_params = eqx.filter(change_fp_precision(ens_model, dtype=train_module.MODEL_DTYPE), eqx.is_inexact_array)

    @eqx.filter_vmap
    def init_opt(p):
        return tx.init(p)

    opt_state_ens = init_opt(ens_params)
    grads_ens = jax.tree.map(
        lambda a: jnp.stack(
            [jnp.full(a.shape[1:], 0.05, dtype=a.dtype), jnp.full(a.shape[1:], jnp.nan, dtype=a.dtype)],
            axis=0,
        ),
        ens_params,
    )

    @eqx.filter_vmap
    def guarded_step(params, opt_state, grads):
        valid = jnp.all(jnp.array([jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grads)]))

        def apply_step(_):
            u, ns = tx.update(grads, opt_state, params)
            return eqx.apply_updates(params, u), ns

        return jax.lax.cond(valid, apply_step, lambda _: (params, opt_state), operand=None)

    next_params_ens, next_opt_ens = guarded_step(ens_params, opt_state_ens, grads_ens)
    assert int(next_opt_ens[1].inner_states["muon"].inner_state[0].count[0]) == 1
    assert int(next_opt_ens[1].inner_states["muon"].inner_state[0].count[1]) == 0
    for s0, s1 in zip(jax.tree.leaves(opt_state_ens), jax.tree.leaves(next_opt_ens)):
        assert bool(jnp.all(jnp.isfinite(s1[1])))
        assert bool(jnp.array_equal(s0[1], s1[1]))


def test_normuon_end_to_end_train_loop_telemetry_and_schedule_resume():
    """train.train() logs u/w_rms muon+adam and partition LR schedules cleanly with optimizer='normuon'."""
    cfg = _tiny_dual_axis_config()

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    model_ens, state_ens = make_ens(jax.random.split(jax.random.PRNGKey(71), 1))
    model_ens = change_fp_precision(model_ens, dtype=train_module.MODEL_DTYPE)
    tx, muon_schedule = train_module.setup_optimizers(
        base_learning_rate=1e-4,
        weight_decay=5e-3,
        warmup_steps=10,
        num_steps=100,
        optimizer="normuon",
        normuon_beta2=0.95,
    )
    adam_schedule = train_module.create_learning_rate_schedule(1e-4, 10, 90)

    @eqx.filter_vmap
    def init_opt(m):
        return tx.init(eqx.filter(m, eqx.is_inexact_array))

    opt_state_ens = init_opt(model_ens)
    # Test checkpoint resume schedule-count restoration works identically for NorMuon
    opt_state_ens = train_module.set_optimizer_schedule_count(opt_state_ens, [5])
    assert train_module.extract_optimizer_update_count(opt_state_ens, 0) == 5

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

    class _DummyCkptManager:
        def latest_step(self):
            return 5

        def should_save(self, step):
            return False

    def _batch_iter():
        audio = np.zeros((2, 2, 200), dtype=np.float32)
        events = np.zeros((2, 10, PACKED_TARGET_DIM), dtype=np.float32)
        while True:
            yield (events, audio)

    updated_model, _, updated_opt_state = train_module.train(
        _RecordingWriter(),
        model_ens,
        state_ens,
        tx,
        _batch_iter(),
        opt_state_ens,
        _DummyCkptManager(),
        learning_rate_schedule=muon_schedule,
        adam_learning_rate_schedule=adam_schedule,
        device_mesh=device_mesh,
        rope_freqs=rope,
        num_model_output_frames=10,
        testset_dirs={},
        num_steps=7,
        print_every=1,
        key=jax.random.PRNGKey(72),
        testset_loss_every=100,
        minibatch_size=2,
    )
    assert all(
        bool(jnp.all(jnp.isfinite(x)))
        for x in jax.tree.leaves(eqx.filter(updated_model, eqx.is_inexact_array))
    )
    assert train_module.extract_optimizer_update_count(updated_opt_state, 0) == 7
    assert "train/update_weight_rms_muon" in recorded
    assert "train/update_weight_rms_adam" in recorded
    assert len(recorded["train/update_weight_rms_muon"]) == 2
    assert len(recorded["train/learning_rate_muon"]) == 2
    assert len(recorded["train/learning_rate_adam"]) == 2
    for idx, expected_step in enumerate((6, 7)):
        step_m, val_m = recorded["train/learning_rate_muon"][idx]
        step_a, val_a = recorded["train/learning_rate_adam"][idx]
        assert step_m == expected_step and step_a == expected_step
        assert np.isclose(val_m, float(muon_schedule(5 + idx)), rtol=1e-6, atol=1e-9)
        assert np.isclose(val_a, float(adam_schedule(5 + idx)), rtol=1e-6, atol=1e-9)


def test_normuon_orbax_checkpoint_round_trip_and_resume(tmp_path):
    """Real Orbax save/restore round-trip restores params, state, and NorMuon schedule counts cleanly."""
    cfg = _tiny_dual_axis_config()

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    model_ens, state_ens = make_ens(jax.random.split(jax.random.PRNGKey(91), 1))
    model_ens = change_fp_precision(model_ens, dtype=train_module.MODEL_DTYPE)
    tx, muon_schedule = train_module.setup_optimizers(
        base_learning_rate=1e-3,
        weight_decay=5e-3,
        warmup_steps=5,
        num_steps=20,
        optimizer="normuon",
        normuon_beta2=0.95,
    )
    adam_schedule = train_module.create_learning_rate_schedule(1e-3, 5, 15)

    @eqx.filter_vmap
    def init_opt(m):
        return tx.init(eqx.filter(m, eqx.is_inexact_array))

    # Start with a non-zero schedule count (17) distinct from checkpoint step (2) so restoration
    # must read the persisted count (19) rather than falling back to step == 2.
    opt_state_ens = train_module.set_optimizer_schedule_count(init_opt(model_ens), [17])
    rope = precompute_frequencies(cfg["dual_axis_dim"] // cfg["dual_axis_heads"], 64)
    device_mesh = jax.experimental.mesh_utils.create_device_mesh((len(jax.devices()),))
    _, replicate_everywhere, _ = train_module.create_training_shardings(device_mesh)

    ckpt_dir = tmp_path / "normuon_ckpt"
    ckpt_options = train_module.build_checkpoint_manager_options(
        checkpoint_every=2,
        max_checkpoints_to_keep=2,
    )
    ckpt_mgr = train_module.create_training_checkpoint_manager(
        ckpt_dir,
        active_config=cfg,
        options=ckpt_options,
        item_names=("params", "state"),
    )

    class _DummyWriter:
        def add_scalar(self, *args, **kwargs):
            pass

        def add_figure(self, *args, **kwargs):
            pass

        def flush(self):
            pass

    def _batch_iter():
        audio = np.zeros((2, 2, 200), dtype=np.float32)
        events = np.zeros((2, 10, PACKED_TARGET_DIM), dtype=np.float32)
        while True:
            yield (events, audio)

    # Phase 1: train 2 steps and save real Orbax checkpoint at step 2
    saved_model, saved_state, saved_opt = train_module.train(
        _DummyWriter(),
        model_ens,
        state_ens,
        tx,
        _batch_iter(),
        opt_state_ens,
        ckpt_mgr,
        learning_rate_schedule=muon_schedule,
        adam_learning_rate_schedule=adam_schedule,
        device_mesh=device_mesh,
        rope_freqs=rope,
        num_model_output_frames=10,
        testset_dirs={},
        num_steps=2,
        print_every=10,
        key=jax.random.PRNGKey(92),
        testset_loss_every=100,
        minibatch_size=2,
    )
    ckpt_mgr.wait_until_finished()
    assert ckpt_mgr.latest_step() == 2

    # Phase 2: restore via a fresh CheckpointManager, restore schedule counts, and resume 2 more steps
    restore_mgr = train_module.create_training_checkpoint_manager(
        ckpt_dir,
        active_config=cfg,
        options=ckpt_options,
        item_names=("params", "state"),
        existing_step=2,
    )
    fresh_model, fresh_state = make_ens(jax.random.split(jax.random.PRNGKey(99), 1))
    fresh_model = change_fp_precision(fresh_model, dtype=train_module.MODEL_DTYPE)
    restored_model, restored_state, _, _ = train_module.restore_training_checkpoint(
        restore_mgr,
        ckpt_dir,
        2,
        fresh_model,
        fresh_state,
        replicate_everywhere,
        ema_decay=0.0,
    )
    for orig_leaf, rest_leaf in zip(
        jax.tree.leaves(eqx.filter(saved_model, eqx.is_inexact_array)),
        jax.tree.leaves(eqx.filter(restored_model, eqx.is_inexact_array)),
    ):
        np.testing.assert_allclose(np.asarray(rest_leaf), np.asarray(orig_leaf), rtol=0.0, atol=0.0)

    sidecar = train_module.load_checkpoint_sidecar(ckpt_dir)
    resume_counts = train_module.extract_checkpoint_schedule_counts(
        restore_mgr, 2, ensemble_size=1, sidecar=sidecar
    )
    assert resume_counts == [19]

    resumed_opt = train_module.set_optimizer_schedule_count(init_opt(restored_model), resume_counts)
    assert train_module.extract_optimizer_update_count(resumed_opt, 0) == 19

    final_model, _, final_opt = train_module.train(
        _DummyWriter(),
        restored_model,
        restored_state,
        tx,
        _batch_iter(),
        resumed_opt,
        restore_mgr,
        learning_rate_schedule=muon_schedule,
        adam_learning_rate_schedule=adam_schedule,
        device_mesh=device_mesh,
        rope_freqs=rope,
        num_model_output_frames=10,
        testset_dirs={},
        num_steps=4,
        print_every=10,
        key=jax.random.PRNGKey(93),
        testset_loss_every=100,
        minibatch_size=2,
    )
    restore_mgr.wait_until_finished()
    assert train_module.extract_optimizer_update_count(final_opt, 0) == 21
    assert all(
        bool(jnp.all(jnp.isfinite(x)))
        for x in jax.tree.leaves(eqx.filter(final_model, eqx.is_inexact_array))
    )


def test_normuon_cli_parsing_and_hyperparameter_validation():
    """CLI --optimizer normuon and --normuon-beta2 parse and validate cleanly."""
    args_default = train_module.parse_args([])
    assert args_default.optimizer == "muon"
    assert args_default.normuon_beta2 == DEFAULT_NORMUON_BETA2 == 0.95

    args_nm = train_module.parse_args(["--optimizer", "normuon"])
    assert args_nm.optimizer == "normuon"
    assert args_nm.normuon_beta2 == 0.95

    args_b2 = train_module.parse_args(["--optimizer", "normuon", "--normuon-beta2", "0.9"])
    assert args_b2.optimizer == "normuon"
    assert args_b2.normuon_beta2 == pytest.approx(0.9)

    for bad_str in ("-0.1", "1.0", "1.5", "nan", "inf"):
        with pytest.raises(SystemExit):
            train_module.parse_args(["--optimizer", "normuon", "--normuon-beta2", bad_str])

    for bad_b2 in (-0.01, 1.0, 2.0, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="beta2"):
            validate_normuon_beta2(bad_b2)
        with pytest.raises(ValueError, match="beta2"):
            train_module.setup_optimizers(
                base_learning_rate=1e-4,
                weight_decay=5e-3,
                warmup_steps=0,
                num_steps=10,
                optimizer="normuon",
                normuon_beta2=bad_b2,
            )

    for bad_eps in (0.0, -1e-10, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="eps"):
            validate_normuon_eps(bad_eps)

    assert DEFAULT_NORMUON_EPS == 1e-10
