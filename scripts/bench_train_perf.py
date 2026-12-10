"""Phase 2 RTX 5090 GPU parity & full-step Dual-Axis training throughput benchmark.

Supports four modes:
1. ``--mode core-parity``:
   Verifies forward + backward (y, dQ, dK, dV, dBias, dTable) parity in FP32 and BF16
   for all frequency-attention candidates (``xla_remat``, ``cudnn``, ``pallas`` across chunk sizes)
   against the ``xla`` reference under the exact production ``jax.vmap(..., in_axes=(0,0,0,None))``
   shared relative-bias gather topology. Exits non-zero on any error, non-finite value, or tolerance breach.

2. ``--mode full-parity``:
   Runs a single-step full-model (Dual-Axis Arm B, Muon at nonzero LR, EMA) loss, gradient,
   and updated-parameter parity comparison at matched ``minibatch_size`` against ``xla/off``.
   Kept separate from ``full-step`` timing so the reference never OOMs or pollutes peak VRAM.

3. ``--mode full-step``:
   Benchmarks the production-equivalent compiled training step (donation, finite-grad guard,
   Muon + EMA + StepAccumulators, no gradient-tree return on timed iterations) in an isolated
   process, or spawns isolated child processes with dedicated result JSON files via ``--sweep``.
   Reports compile time, steady-state ``ms/step``, ``samples/s``, RTX 5090 ``MFU%`` (only on
   verified RTX 5090 hardware), XLA compiled memory analysis, and live device peak VRAM.

4. ``--mode cpu-smoke``:
   CPU-only smoke validation of core-parity (Pallas ``interpret=True``), full-parity, and
   full-step timing on a tiny Dual-Axis model. Safe while the RTX 5090 is occupied.

Usage (once RTX 5090 training is finished):
  python -m scripts.bench_train_perf --mode core-parity
  python -m scripts.bench_train_perf --mode full-step --sweep --out-json /tmp/phase2_rtx5090.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import equinox as eqx
import jax
import jax.experimental.mesh_utils as mesh_utils
import jax.numpy as jnp
import numpy as np
import optax

from freq_attention_pallas import pallas_biased_attention
from infer import change_fp_precision
from labels import (
    FRAME_SLICE,
    KEY_FRAME_SLICE,
    KEY_OFFSET_SLICE,
    OFFSET_SLICE,
    ONSET_SLICE,
    PACKED_TARGET_WITH_KEY_RELEASE_DIM,
    PEDAL_MASK_INDEX,
    PEDAL_SLICE,
    VELOCITY_MASK_SLICE,
    VELOCITY_SLICE,
)
from losses import (
    DEFAULT_TRAIN_LOSS_OPTIONS,
    DEFAULT_TRAIN_LOSS_WEIGHTS,
    LOSS_HEAD_NAMES,
)
from model import (
    OutputSequenceGenerator,
    VALID_FREQ_ATTENTION_IMPLEMENTATIONS,
    VALID_REMAT_MODES,
    estimate_model_macs,
    model_config,
    resolve_freq_attention_implementation,
)
from rope import precompute_frequencies
from train import (
    BACKWARD_DTYPE,
    FORWARD_DTYPE,
    MODEL_DTYPE,
    StepAccumulators,
    create_training_shardings,
    init_step_accumulators,
    make_loss_fn,
    setup_optimizers,
    update_ema_params,
)

RTX_5090_BF16_PEAK_TFLOPS = 419.0


def _check_gpu_safe(force: bool, require_done_marker: Optional[str] = None) -> None:
    if force or not require_done_marker:
        return
    marker = Path(require_done_marker)
    if not marker.exists():
        raise SystemExit(
            f"REFUSING GPU BENCHMARK: required completion marker {marker} does not exist. "
            "Wait for active training to finish (or pass --force only after verifying nvidia-smi is idle)."
        )


def _extract_memory_analysis(compiled_obj) -> str:
    for candidate in (
        compiled_obj,
        getattr(compiled_obj, "compiled", None),
        getattr(compiled_obj, "_cached", None),
    ):
        if candidate is None:
            continue
        fn = getattr(candidate, "memory_analysis", None)
        if callable(fn):
            try:
                return str(fn())
            except Exception as exc:
                return f"unavailable ({exc})"
    return "unavailable"


def _arm_b_config(tiny: bool = False) -> Dict[str, Any]:
    cfg = dict(model_config)
    if tiny:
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
            num_dual_axis_layers=2,
            dual_axis_ffn_expansion=2.0,
            dual_axis_dropout_rate=0.0,
            sdd_rate=0.0,
            finger_release_head=True,
        )
        return cfg
    cfg.update(
        stem="dft-harmonic",
        backbone="dual-axis",
        sample_rate=16_000,
        dual_axis_dim=128,
        dual_axis_heads=4,
        num_dual_axis_layers=8,
        dual_axis_ffn_expansion=2.0,
        dual_axis_dropout_rate=0.1,
        sdd_rate=0.1,
        finger_release_head=True,
    )
    return cfg


def _compare_arrays(ref: np.ndarray, cand: np.ndarray) -> Dict[str, Any]:
    if ref.shape != cand.shape or ref.dtype != cand.dtype:
        return {
            "shape_match": ref.shape == cand.shape,
            "dtype_match": ref.dtype == cand.dtype,
            "finite": False,
            "exact_bits": False,
            "max_abs": float("inf"),
            "rel_l2": float("inf"),
        }
    ref_f = ref.astype(np.float64)
    cand_f = cand.astype(np.float64)
    finite = bool(np.all(np.isfinite(ref_f)) and np.all(np.isfinite(cand_f)))
    if not finite:
        return {
            "finite": False,
            "exact_bits": False,
            "max_abs": float("inf"),
            "rel_l2": float("inf"),
        }
    diff = ref_f - cand_f
    abs_diff = np.abs(diff)
    max_abs = float(abs_diff.max()) if abs_diff.size else 0.0
    diff_norm = float(np.linalg.norm(diff))
    ref_norm = float(np.linalg.norm(ref_f))
    denom = max(ref_norm, 1e-12)
    rel_l2 = float(diff_norm / denom) if denom > 0.0 else float("inf")
    if not (np.isfinite(max_abs) and np.isfinite(diff_norm) and np.isfinite(ref_norm) and np.isfinite(rel_l2)):
        return {
            "finite": False,
            "exact_bits": False,
            "max_abs": float("inf"),
            "rel_l2": float("inf"),
        }
    view_dtype = np.uint16 if ref.dtype.itemsize == 2 else (np.uint32 if ref.dtype.itemsize == 4 else np.uint64)
    exact_bits = bool(np.array_equal(ref.view(view_dtype), cand.view(view_dtype)))
    return {
        "finite": True,
        "exact_bits": exact_bits,
        "max_abs": max_abs,
        "rel_l2": rel_l2,
    }


def _compare_trees(ref_leaves: List[np.ndarray], cand_leaves: List[np.ndarray]) -> Dict[str, Any]:
    if len(ref_leaves) != len(cand_leaves):
        return {
            "all_finite": False,
            "max_abs": float("inf"),
            "max_rel_l2": float("inf"),
            "global_rel_l2": float("inf"),
        }
    all_finite = True
    max_abs = 0.0
    max_rel_l2 = 0.0
    tot_diff_sq = 0.0
    tot_ref_sq = 0.0
    for a, b in zip(ref_leaves, cand_leaves):
        m = _compare_arrays(a, b)
        if not m["finite"] or not np.isfinite(m["max_abs"]) or not np.isfinite(m["rel_l2"]):
            all_finite = False
        else:
            if m["max_abs"] > max_abs:
                max_abs = m["max_abs"]
            if m["rel_l2"] > max_rel_l2:
                max_rel_l2 = m["rel_l2"]
            a_f = a.astype(np.float64)
            b_f = b.astype(np.float64)
            d_n = float(np.linalg.norm(a_f - b_f))
            r_n = float(np.linalg.norm(a_f))
            if not (np.isfinite(d_n) and np.isfinite(r_n)):
                all_finite = False
            else:
                tot_diff_sq += d_n * d_n
                tot_ref_sq += r_n * r_n
    if all_finite:
        g_diff = float(np.sqrt(tot_diff_sq))
        g_ref = max(float(np.sqrt(tot_ref_sq)), 1e-12)
        global_rel_l2 = float(g_diff / g_ref)
        if not np.isfinite(global_rel_l2):
            all_finite = False
            global_rel_l2 = float("inf")
    else:
        global_rel_l2 = float("inf")
    return {
        "all_finite": all_finite,
        "max_abs": max_abs if all_finite else float("inf"),
        "max_rel_l2": max_rel_l2 if all_finite else float("inf"),
        "global_rel_l2": global_rel_l2 if all_finite else float("inf"),
    }


def run_core_parity(
    *,
    mb: int,
    frames: int,
    head_dim: int,
    dtypes: List[str],
    impls: List[str],
    pallas_chunks: List[int],
    interpret: bool = False,
) -> Tuple[Dict[str, Any], bool]:
    results: Dict[str, Any] = {}
    all_passed = True
    num_keys = 88
    num_heads = 4
    pitch = jnp.arange(num_keys, dtype=jnp.int32)
    intervals = pitch[:, None] - pitch[None, :] + (num_keys - 1)

    for dtype_name in dtypes:
        dtype = jnp.float32 if dtype_name == "fp32" else jnp.bfloat16
        keys = jax.random.split(jax.random.PRNGKey(42 + head_dim), 5)
        shape = (mb, frames, num_keys, num_heads, head_dim)
        q = jax.random.normal(keys[0], shape, dtype=jnp.float32).astype(dtype)
        k = jax.random.normal(keys[1], shape, dtype=jnp.float32).astype(dtype)
        v = jax.random.normal(keys[2], shape, dtype=jnp.float32).astype(dtype)
        dy = jax.random.normal(keys[3], shape, dtype=jnp.float32).astype(dtype)
        table = (
            jax.random.normal(keys[4], (num_heads, 2 * num_keys - 1), dtype=jnp.float32) * 0.2
        ).astype(dtype)

        def _build_fn(impl_name: str, chunk: int = 10):
            def _one(qq, kk, vv, bb):
                if impl_name == "pallas":
                    return pallas_biased_attention(
                        qq, kk, vv, bb, chunk_size=chunk, interpret=interpret
                    )
                dpa_impl = "xla" if impl_name in ("xla", "xla_remat") else impl_name
                return jax.nn.dot_product_attention(
                    qq, kk, vv, bias=bb, is_causal=False, implementation=dpa_impl
                )

            batched = jax.vmap(
                jax.checkpoint(_one) if impl_name == "xla_remat" else _one,
                in_axes=(0, 0, 0, None),
            )

            @jax.jit
            def _run(qq, kk, vv, tbl, cot):
                bias = tbl[:, intervals][None]
                y, bwd = jax.vjp(batched, qq, kk, vv, bias)
                dq, dk, dv, db = bwd(cot)
                _, g_bwd = jax.vjp(lambda t: t[:, intervals][None], tbl)
                dtable = g_bwd(db)[0]
                return y, dq, dk, dv, db, dtable

            return _run

        ref_out = [np.asarray(x) for x in jax.device_get(_build_fn("xla")(q, k, v, table, dy))]
        dtype_res: Dict[str, Any] = {}

        for impl_name in impls:
            if impl_name == "cudnn" and (dtype == jnp.float32 or interpret):
                dtype_res[impl_name] = {"skipped": "cudnn requires CUDA BF16"}
                continue
            if impl_name == "pallas" and dtype == jnp.float32 and not interpret and num_keys > 64:
                dtype_res[impl_name] = {
                    "skipped": "pallas FP32 S>64 exceeds SM 12.0 99 KiB SRAM (uses BF16 on CUDA)"
                }
                continue
            chunks_to_run = pallas_chunks if impl_name == "pallas" else [0]
            for chunk in chunks_to_run:
                label = f"pallas_c{chunk}" if impl_name == "pallas" else impl_name
                try:
                    t0 = time.perf_counter()
                    fn = _build_fn(impl_name, chunk=chunk)
                    compiled = fn.lower(q, k, v, table, dy).compile()
                    compile_s = time.perf_counter() - t0
                    cand_out = [np.asarray(x) for x in jax.device_get(compiled(q, k, v, table, dy))]
                    metrics = {
                        name: _compare_arrays(r, c)
                        for name, r, c in zip(("y", "dq", "dk", "dv", "db", "dtable"), ref_out, cand_out)
                    }
                    if impl_name == "xla_remat":
                        if interpret:
                            passed = all(m["finite"] and m["exact_bits"] for m in metrics.values())
                        elif dtype == jnp.float32:
                            passed = (
                                metrics["y"]["finite"]
                                and metrics["y"]["exact_bits"]
                                and all(m["finite"] and m["rel_l2"] <= 1e-4 for m in metrics.values())
                            )
                        else:
                            # GPU BF16 scatter_add for dtable is non-associative across threadblocks;
                            # forward y stays exact-bits and direct q/k/v/bias grads stay <= 1e-3.
                            passed = (
                                metrics["y"]["finite"]
                                and metrics["y"]["exact_bits"]
                                and all(
                                    metrics[k]["finite"] and metrics[k]["rel_l2"] <= 1e-3
                                    for k in ("dq", "dk", "dv", "db")
                                )
                                and metrics["dtable"]["finite"]
                                and metrics["dtable"]["rel_l2"] <= 2.5e-2
                            )
                    elif dtype == jnp.float32:
                        passed = all(m["finite"] and m["max_abs"] <= 2e-5 for m in metrics.values())
                    else:
                        passed = all(m["finite"] and m["rel_l2"] <= 2.5e-2 for m in metrics.values())
                    if not passed:
                        all_passed = False

                    reps = 2 if interpret else 8
                    durs = []
                    for _ in range(reps):
                        ts = time.perf_counter()
                        jax.block_until_ready(compiled(q, k, v, table, dy))
                        durs.append((time.perf_counter() - ts) * 1000.0)
                    dtype_res[label] = {
                        "passed": passed,
                        "compile_s": round(compile_s, 3),
                        "median_ms": round(statistics.median(durs), 3),
                        "memory_analysis": _extract_memory_analysis(compiled),
                        "parity": metrics,
                    }
                except Exception as exc:
                    all_passed = False
                    dtype_res[label] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}

        results[dtype_name] = dtype_res
    return results, all_passed


def _make_model_and_data(batch_size: int, tiny: bool):
    cfg = _arm_b_config(tiny=tiny)
    num_samples = 400 if tiny else 80_000
    num_frames = num_samples // (cfg["dft_hop_length"] or 320)
    head_dim = cfg["dual_axis_dim"] // cfg["dual_axis_heads"]
    rope = precompute_frequencies(head_dim, max(512, num_frames * 2))

    key = jax.random.PRNGKey(42)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, key)
    model = change_fp_precision(model, dtype=MODEL_DTYPE)
    if hasattr(model.transformer, "layers") and model.transformer.layers.freq_rel_bias is not None:
        rb = (
            jax.random.normal(
                jax.random.PRNGKey(101),
                model.transformer.layers.freq_rel_bias.shape,
                dtype=MODEL_DTYPE,
            )
            * 0.1
        )
        model = eqx.tree_at(lambda m: m.transformer.layers.freq_rel_bias, model, rb)
    if getattr(model.transformer, "depth_attn_queries", None) is not None:
        q_keys = jax.random.split(jax.random.PRNGKey(102), len(model.transformer.depth_attn_queries))
        qs = tuple(
            jax.random.normal(qk, q.shape, dtype=MODEL_DTYPE) * 0.1
            for qk, q in zip(q_keys, model.transformer.depth_attn_queries)
        )
        model = eqx.tree_at(lambda m: m.transformer.depth_attn_queries, model, qs)

    rng = np.random.default_rng(7)
    audio_np = rng.standard_normal((batch_size, 2, num_samples)).astype(np.float16)
    targets_np = np.zeros(
        (batch_size, num_frames, PACKED_TARGET_WITH_KEY_RELEASE_DIM), dtype=np.float16
    )
    # Construct realistic multi-note sustain-pedal targets exercising every production loss term:
    # onset (soft + loud attacks), velocity MSE + within-window Pearson correlation, held-key
    # onset negatives, active-offset negatives, sustain-extended sounding offsets, earlier finger
    # releases (key_frame / key_offset), and sustain-pedal edges + mask.
    note_specs = [
        (12, 0.25),
        (28, 0.42),
        (44, 0.68),
        (60, 0.90),
    ]
    stride = max(3, (num_frames - 8) // max(1, len(note_specs)))
    for b in range(batch_size):
        key_shift = (b * 3) % 16
        # Sustain pedal active across the middle of the window
        p_on = 1
        p_off = max(p_on + 2, num_frames - 2)
        targets_np[b, p_on, PEDAL_SLICE.start + 0] = 1.0
        targets_np[b, p_off, PEDAL_SLICE.start + 1] = 1.0
        targets_np[b, p_on:p_off, PEDAL_SLICE.start + 2] = 1.0
        targets_np[b, :, PEDAL_MASK_INDEX] = 1.0
        for idx, (base_k, vel) in enumerate(note_specs):
            k = (base_k + key_shift) % 88
            t_on = min(2 + idx * stride, max(2, num_frames - 6))
            t_key_off = min(t_on + max(2, stride // 2), num_frames - 3)
            t_off = min(max(t_key_off + 2, t_on + stride), num_frames - 1)
            targets_np[b, t_on, ONSET_SLICE.start + k] = 1.0
            if t_on + 1 < num_frames:
                targets_np[b, t_on + 1, ONSET_SLICE.start + k] = 0.5
            targets_np[b, t_on, VELOCITY_SLICE.start + k] = np.float16(vel)
            targets_np[b, t_on, VELOCITY_MASK_SLICE.start + k] = 1.0
            targets_np[b, t_on:t_key_off, KEY_FRAME_SLICE.start + k] = 1.0
            targets_np[b, t_key_off, KEY_OFFSET_SLICE.start + k] = 1.0
            targets_np[b, t_on:t_off, FRAME_SLICE.start + k] = 1.0
            targets_np[b, t_off, OFFSET_SLICE.start + k] = 1.0
    macs = estimate_model_macs(model, num_samples=num_samples)
    step_tflops = 3.0 * batch_size * float(macs["total_flops"]) / 1e12
    return cfg, model, state, rope, audio_np, targets_np, step_tflops


def _verify_resolved_freq_impl(
    requested_freq_impl: str,
    attention_impl: str,
    head_dim: int,
    *,
    allow_cpu: bool,
) -> str:
    resolved = resolve_freq_attention_implementation(
        requested_freq_impl,
        FORWARD_DTYPE,
        head_dim,
        88,
        unroll=False,
        attention_implementation=attention_impl,
    )
    if (
        not allow_cpu
        and requested_freq_impl not in ("auto", "xla")
        and resolved != requested_freq_impl
    ):
        raise ValueError(
            f"Requested freq_attention_implementation={requested_freq_impl!r} silently resolved to "
            f"{resolved!r} (attention_impl={attention_impl!r}, backend={jax.default_backend()!r})"
        )
    return resolved


def evaluate_full_parity(
    init_leaves: List[np.ndarray],
    ref_loss: float,
    ref_g_leaves: List[np.ndarray],
    ref_p_leaves: List[np.ndarray],
    cand_loss: float,
    cand_g_leaves: List[np.ndarray],
    cand_p_leaves: List[np.ndarray],
    *,
    exact_match: bool,
) -> Tuple[Dict[str, Any], bool]:
    """Compare reference vs candidate loss, gradients, updated params, and per-leaf update deltas."""
    ref_move = _compare_trees(init_leaves, ref_p_leaves)
    cand_move = _compare_trees(init_leaves, cand_p_leaves)
    grad_cmp = _compare_trees(ref_g_leaves, cand_g_leaves)
    param_cmp = _compare_trees(ref_p_leaves, cand_p_leaves)
    ref_deltas = [
        r.astype(np.float64) - i.astype(np.float64) for i, r in zip(init_leaves, ref_p_leaves)
    ]
    cand_deltas = [
        c.astype(np.float64) - i.astype(np.float64) for i, c in zip(init_leaves, cand_p_leaves)
    ]
    update_delta_cmp = _compare_trees(ref_deltas, cand_deltas)

    loss_finite = bool(np.isfinite(float(ref_loss)) and np.isfinite(float(cand_loss)))
    loss_diff = abs(float(cand_loss) - float(ref_loss)) if loss_finite else float("inf")
    ref_moved = bool(ref_move["all_finite"] and ref_move["max_abs"] > 0.0)
    cand_moved = bool(cand_move["all_finite"] and cand_move["max_abs"] > 0.0)

    if exact_match:
        passed = bool(
            ref_moved
            and cand_moved
            and loss_finite
            and loss_diff == 0.0
            and grad_cmp["all_finite"]
            and grad_cmp["max_abs"] == 0.0
            and param_cmp["all_finite"]
            and param_cmp["max_abs"] == 0.0
            and update_delta_cmp["all_finite"]
            and update_delta_cmp["max_abs"] == 0.0
        )
    else:
        # Non-exact / GPU path: gate per-leaf gradients tightly (<= 5e-2) and gate parameter
        # update deltas globally (<= 5e-2) + max_abs (<= 1e-3 at lr=1e-4) because step-0 AdamW
        # sign(g) normalization amplifies +-1e-6 BF16 scatter-add noise on near-zero 1D bias leaves
        # into +-lr while keeping global L2 and max_abs tightly bounded.
        passed = bool(
            ref_moved
            and cand_moved
            and loss_finite
            and loss_diff <= 1e-2
            and grad_cmp["all_finite"]
            and grad_cmp["max_rel_l2"] <= 5e-2
            and param_cmp["all_finite"]
            and update_delta_cmp["all_finite"]
            and update_delta_cmp["global_rel_l2"] <= 5e-2
            and update_delta_cmp["max_abs"] <= 1e-3
        )

    metrics = {
        "ref_params_moved_max_abs": ref_move["max_abs"],
        "cand_params_moved_max_abs": cand_move["max_abs"],
        "ref_loss": float(ref_loss),
        "cand_loss": float(cand_loss),
        "loss_abs_diff": loss_diff,
        "grads": grad_cmp,
        "updated_params": param_cmp,
        "update_deltas": update_delta_cmp,
        "passed": passed,
    }
    return metrics, passed


def evaluate_full_step_health(
    *,
    warmup_skipped: int,
    timed_valid: int,
    timed_skipped: int,
    timed_steps: int,
    last_step_loss: float,
) -> bool:
    """Verify every measured training step applied a valid finite optimizer update."""
    return bool(
        warmup_skipped == 0
        and timed_skipped == 0
        and timed_valid == timed_steps
        and np.isfinite(float(last_step_loss))
    )


def run_full_parity(
    *,
    batch_size: int,
    minibatch_size: int,
    freq_attn_impl: str,
    remat_mode: str,
    attention_impl: str,
    tiny: bool = False,
) -> Tuple[Dict[str, Any], bool]:
    """Compare 1 full Muon+EMA step at nonzero LR (warmup=0) against xla/off at matched mb."""
    cfg, model, state, rope, audio_np, targets_np, _ = _make_model_and_data(batch_size, tiny=tiny)
    head_dim = cfg["dual_axis_dim"] // cfg["dual_axis_heads"]
    resolved_freq_impl = _verify_resolved_freq_impl(
        freq_attn_impl, attention_impl, head_dim, allow_cpu=tiny
    )

    devices = jax.devices()
    device_mesh = mesh_utils.create_device_mesh((len(devices),))
    _mesh, _rep, batch_sharding = create_training_shardings(device_mesh)

    loss_weights = DEFAULT_TRAIN_LOSS_WEIGHTS
    loss_opts = DEFAULT_TRAIN_LOSS_OPTIONS
    params_init, static_model = eqx.partition(model, eqx.is_inexact_array)
    # Use warmup_steps=0 so step 0 executes at a strictly nonzero learning rate!
    tx, _schedule = setup_optimizers(
        base_learning_rate=1e-4,
        weight_decay=0.01,
        warmup_steps=0,
        num_steps=1000,
        optimizer="muon",
    )
    opt_state_init = tx.init(params_init)

    def _run_once(f_impl: str, r_mode: str):
        loss_fn = make_loss_fn(
            loss_weights,
            loss_options=loss_opts,
            remat_transformer=r_mode,
            attention_implementation=attention_impl,
            freq_attention_implementation=f_impl,
        )

        @eqx.filter_jit
        def _parity_step(params, st, opt_st, audio, expected, step_key):
            m_full = eqx.combine(params, static_model)
            m_bwd = change_fp_precision(m_full, dtype=BACKWARD_DTYPE)
            if minibatch_size == batch_size:
                (loss, (next_st, _)), raw_grads = loss_fn(m_bwd, st, audio, rope, expected, step_key)
                grads = jax.tree_util.tree_map(
                    lambda g: g.astype(MODEL_DTYPE) if eqx.is_inexact_array(g) else g, raw_grads
                )
            else:
                n_mb = batch_size // minibatch_size
                a_mb = audio.reshape((n_mb, minibatch_size) + audio.shape[1:])
                e_mb = expected.reshape((n_mb, minibatch_size) + expected.shape[1:])
                mb_keys = jax.random.split(step_key, n_mb)
                zero_g = jax.tree_util.tree_map(
                    lambda x: jnp.zeros_like(x, dtype=MODEL_DTYPE) if eqx.is_inexact_array(x) else None,
                    params,
                )

                def _body(carry, mb):
                    acc_g, cur_st = carry
                    a_i, e_i, k_i = mb
                    (l_i, (nxt_st, _)), g_i = loss_fn(m_bwd, cur_st, a_i, rope, e_i, k_i)
                    acc_g = jax.tree_util.tree_map(
                        lambda g, ag: ag + g.astype(ag.dtype), g_i, acc_g
                    )
                    return (acc_g, nxt_st), l_i

                (acc_g, next_st), losses = jax.lax.scan(_body, (zero_g, st), (a_mb, e_mb, mb_keys))
                loss = jnp.mean(losses)
                grads = jax.tree_util.tree_map(lambda g: g / jnp.float32(n_mb), acc_g)

            updates, _next_opt = tx.update(grads, opt_st, params)
            next_params = eqx.apply_updates(params, updates)
            return loss, grads, next_params

        audio_dev = jax.device_put(jnp.asarray(audio_np), batch_sharding)
        targets_dev = jax.device_put(jnp.asarray(targets_np), batch_sharding)
        out = _parity_step(params_init, state, opt_state_init, audio_dev, targets_dev, jax.random.PRNGKey(999))
        return jax.device_get(out)

    ref_loss, ref_grads, ref_next_p = _run_once("xla", "off")
    cand_loss, cand_grads, cand_next_p = _run_once(freq_attn_impl, remat_mode)

    init_leaves = [np.asarray(x) for x in jax.device_get(jax.tree_util.tree_leaves(params_init))]
    ref_p_leaves = [np.asarray(x) for x in jax.tree_util.tree_leaves(ref_next_p)]
    cand_p_leaves = [np.asarray(x) for x in jax.tree_util.tree_leaves(cand_next_p)]
    ref_g_leaves = [np.asarray(x) for x in jax.tree_util.tree_leaves(ref_grads)]
    cand_g_leaves = [np.asarray(x) for x in jax.tree_util.tree_leaves(cand_grads)]

    metrics, passed = evaluate_full_parity(
        init_leaves,
        float(ref_loss),
        ref_g_leaves,
        ref_p_leaves,
        float(cand_loss),
        cand_g_leaves,
        cand_p_leaves,
        exact_match=(
            resolved_freq_impl == "xla"
            and remat_mode == "freq_only"
            and jax.default_backend() == "cpu"
        ),
    )

    report = {
        "device": str(devices[0].device_kind),
        "batch_size": batch_size,
        "minibatch_size": minibatch_size,
        "attention_impl": attention_impl,
        "freq_attn_impl_requested": freq_attn_impl,
        "freq_attn_impl_resolved": resolved_freq_impl,
        "remat_mode": remat_mode,
        **metrics,
    }
    return report, passed


def run_full_step_bench(
    *,
    batch_size: int,
    minibatch_size: int,
    freq_attn_impl: str,
    remat_mode: str,
    attention_impl: str,
    warmup_steps: int,
    timed_steps: int,
    tiny: bool = False,
) -> Dict[str, Any]:
    """Time the production-equivalent donated training step (Muon + EMA + grads_valid + StepAccumulators)."""
    cfg, model, state, rope, audio_np, targets_np, step_tflops = _make_model_and_data(
        batch_size, tiny=tiny
    )
    head_dim = cfg["dual_axis_dim"] // cfg["dual_axis_heads"]
    resolved_freq_impl = _verify_resolved_freq_impl(
        freq_attn_impl, attention_impl, head_dim, allow_cpu=tiny
    )

    devices = jax.devices()
    device_mesh = mesh_utils.create_device_mesh((len(devices),))
    _mesh, replicate_everywhere, batch_sharding = create_training_shardings(device_mesh)

    loss_weights = DEFAULT_TRAIN_LOSS_WEIGHTS
    loss_opts = DEFAULT_TRAIN_LOSS_OPTIONS
    params_init, static_model = eqx.partition(model, eqx.is_inexact_array)
    ema_params_init = jax.tree_util.tree_map(
        lambda x: jnp.array(x, copy=True) if eqx.is_array(x) else x, params_init
    )
    ema_step_init = jnp.int32(0)
    tx, _schedule = setup_optimizers(
        base_learning_rate=1e-4,
        weight_decay=0.01,
        warmup_steps=100,
        num_steps=1000,
        optimizer="muon",
    )
    opt_state_init = tx.init(params_init)
    acc_init = init_step_accumulators(1, sharding=replicate_everywhere)

    loss_fn = make_loss_fn(
        loss_weights,
        loss_options=loss_opts,
        remat_transformer=remat_mode,
        attention_implementation=attention_impl,
        freq_attention_implementation=freq_attn_impl,
    )

    @eqx.filter_jit(donate="all-except-first")
    def _prod_step(batch, params, st, opt_st, ema_p, ema_st, acc: StepAccumulators, step_key):
        audio, expected = batch
        m_full = eqx.combine(params, static_model)
        m_bwd = change_fp_precision(m_full, dtype=BACKWARD_DTYPE)
        if minibatch_size == batch_size:
            (loss, (update_st, head_losses)), raw_grads = loss_fn(
                m_bwd, st, audio, rope, expected, step_key
            )
            grads = jax.tree_util.tree_map(
                lambda g: g.astype(MODEL_DTYPE) if eqx.is_inexact_array(g) else g, raw_grads
            )
        else:
            n_mb = batch_size // minibatch_size
            a_mb = audio.reshape((n_mb, minibatch_size) + audio.shape[1:])
            e_mb = expected.reshape((n_mb, minibatch_size) + expected.shape[1:])
            mb_keys = jax.random.split(step_key, n_mb)
            zero_g = jax.tree_util.tree_map(
                lambda x: jnp.zeros_like(x, dtype=MODEL_DTYPE) if eqx.is_inexact_array(x) else None,
                params,
            )

            def _body(carry, mb):
                acc_g, cur_st = carry
                a_i, e_i, k_i = mb
                (l_i, (nxt_st, h_i)), g_i = loss_fn(m_bwd, cur_st, a_i, rope, e_i, k_i)
                acc_g = jax.tree_util.tree_map(lambda g, ag: ag + g.astype(ag.dtype), g_i, acc_g)
                return (acc_g, nxt_st), (l_i, h_i)

            (acc_g, update_st), (losses, scanned_heads) = jax.lax.scan(
                _body, (zero_g, st), (a_mb, e_mb, mb_keys)
            )
            loss = jnp.mean(losses)
            head_losses = jax.tree_util.tree_map(jnp.mean, scanned_heads)
            grads = jax.tree_util.tree_map(lambda g: g / jnp.float32(n_mb), acc_g)

        grads_valid = jnp.isfinite(loss) & jnp.all(
            jnp.array([jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves(grads)])
        )
        grad_norm = optax.tree.norm(grads).astype(jnp.float32)
        grad_clipped = (grad_norm > jnp.float32(1.0)).astype(jnp.int32)

        def _apply(_):
            updates, next_opt = tx.update(grads, opt_st, params)
            next_p = eqx.apply_updates(params, updates)
            next_ema_p, next_ema_st = update_ema_params(ema_p, next_p, 0.999, ema_st)
            return next_p, update_st, next_opt, next_ema_p, next_ema_st

        def _skip(_):
            return params, st, opt_st, ema_p, ema_st

        next_p, next_st, next_opt, next_ema_p, next_ema_st = jax.lax.cond(
            grads_valid, _apply, _skip, operand=None
        )
        valid_vec = jnp.asarray([grads_valid], dtype=jnp.bool_)
        loss_vec = jnp.asarray([loss], dtype=jnp.float32)
        gnorm_vec = jnp.asarray([grad_norm], dtype=jnp.float32)
        clip_vec = jnp.asarray([grad_clipped], dtype=jnp.int32)
        next_acc = StepAccumulators(
            loss_sum=acc.loss_sum + jnp.where(valid_vec, loss_vec, 0.0),
            head_loss_sums={
                name: acc.head_loss_sums[name]
                + jnp.where(valid_vec, jnp.asarray([head_losses[name]], dtype=jnp.float32), 0.0)
                for name in LOSS_HEAD_NAMES
            },
            key_rel_loss_sum=acc.key_rel_loss_sum
            + jnp.where(
                valid_vec,
                jnp.asarray([head_losses.get("key_rel", jnp.float32(0.0))], dtype=jnp.float32),
                0.0,
            ),
            loss_counts=acc.loss_counts + valid_vec.astype(jnp.int32),
            valid_step_count=acc.valid_step_count + grads_valid.astype(jnp.int32),
            all_invalid_skip_count=acc.all_invalid_skip_count + (~grads_valid).astype(jnp.int32),
            partial_skip_count=acc.partial_skip_count,
            last_step_valid=valid_vec,
            last_step_loss=loss_vec,
            grad_norm_sum=acc.grad_norm_sum + jnp.where(valid_vec, gnorm_vec, 0.0),
            grad_norm_max=jnp.maximum(acc.grad_norm_max, jnp.where(valid_vec, gnorm_vec, 0.0)),
            clipped_step_count=acc.clipped_step_count + jnp.where(valid_vec, clip_vec, 0),
            muon_upd_ratio_sum=acc.muon_upd_ratio_sum,
            adam_upd_ratio_sum=acc.adam_upd_ratio_sum,
            rms_ratio_counts=acc.rms_ratio_counts,
        )
        return next_p, next_st, next_opt, next_ema_p, next_ema_st, next_acc

    audio_dev = jax.device_put(jnp.asarray(audio_np), batch_sharding)
    targets_dev = jax.device_put(jnp.asarray(targets_np), batch_sharding)
    batch = (audio_dev, targets_dev)
    step_key = jax.random.PRNGKey(999)

    t_c0 = time.perf_counter()
    compiled = _prod_step.lower(
        batch, params_init, state, opt_state_init, ema_params_init, ema_step_init, acc_init, step_key
    ).compile()
    compile_s = time.perf_counter() - t_c0

    cur_p, cur_st, cur_opt, cur_ema_p, cur_ema_st, cur_acc = (
        params_init,
        state,
        opt_state_init,
        ema_params_init,
        ema_step_init,
        acc_init,
    )
    for i in range(max(1, warmup_steps)):
        k_i = jax.random.fold_in(step_key, i + 1)
        cur_p, cur_st, cur_opt, cur_ema_p, cur_ema_st, cur_acc = compiled(
            batch, cur_p, cur_st, cur_opt, cur_ema_p, cur_ema_st, cur_acc, k_i
        )
        jax.block_until_ready(cur_acc.last_step_loss)

    warmup_valid = int(jax.device_get(cur_acc.valid_step_count))
    warmup_skipped = int(jax.device_get(cur_acc.all_invalid_skip_count))

    step_ms: List[float] = []
    for i in range(timed_steps):
        k_i = jax.random.fold_in(step_key, 1000 + i)
        t0 = time.perf_counter()
        cur_p, cur_st, cur_opt, cur_ema_p, cur_ema_st, cur_acc = compiled(
            batch, cur_p, cur_st, cur_opt, cur_ema_p, cur_ema_st, cur_acc, k_i
        )
        jax.block_until_ready(cur_acc.last_step_loss)
        step_ms.append((time.perf_counter() - t0) * 1000.0)

    timed_valid = int(jax.device_get(cur_acc.valid_step_count)) - warmup_valid
    timed_skipped = int(jax.device_get(cur_acc.all_invalid_skip_count)) - warmup_skipped
    last_step_loss = float(jax.device_get(cur_acc.last_step_loss)[0])
    passed = evaluate_full_step_health(
        warmup_skipped=warmup_skipped,
        timed_valid=timed_valid,
        timed_skipped=timed_skipped,
        timed_steps=timed_steps,
        last_step_loss=last_step_loss,
    )

    median_ms = statistics.median(step_ms)
    achieved_tflops = step_tflops / (median_ms / 1000.0)
    device_kind = str(devices[0].device_kind)
    is_5090 = "5090" in device_kind
    mem_stats = None
    try:
        mem_stats = devices[0].memory_stats()
    except Exception:
        mem_stats = None

    return {
        "device": device_kind,
        "batch_size": batch_size,
        "minibatch_size": minibatch_size,
        "attention_impl": attention_impl,
        "freq_attn_impl_requested": freq_attn_impl,
        "freq_attn_impl_resolved": resolved_freq_impl,
        "remat_mode": remat_mode,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "compile_s": round(compile_s, 2),
        "median_ms_per_step": round(median_ms, 2),
        "min_ms_per_step": round(min(step_ms), 2),
        "samples_per_sec": round(batch_size / (median_ms / 1000.0), 2),
        "step_tflops": round(step_tflops, 2),
        "achieved_tflops": round(achieved_tflops, 2),
        "mfu_pct_5090": round(100.0 * achieved_tflops / RTX_5090_BF16_PEAK_TFLOPS, 2) if is_5090 else None,
        "peak_vram_gib": (
            round(float(mem_stats.get("peak_bytes_in_use", 0)) / (1024**3), 3)
            if isinstance(mem_stats, dict) and "peak_bytes_in_use" in mem_stats
            else None
        ),
        "compiled_memory_analysis": _extract_memory_analysis(compiled),
        "valid_steps": timed_valid,
        "skipped_steps": timed_skipped,
        "warmup_skipped_steps": warmup_skipped,
        "last_step_loss": last_step_loss,
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("core-parity", "full-parity", "full-step", "cpu-smoke"),
        required=True,
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--mb", type=int, default=2)
    parser.add_argument("--frames", type=int, default=250)
    parser.add_argument("--head-dim", type=int, choices=(32, 64, 128), default=32)
    parser.add_argument("--attention-impl", default="auto")
    parser.add_argument(
        "--freq-attn-impl",
        choices=VALID_FREQ_ATTENTION_IMPLEMENTATIONS,
        default="xla",
    )
    parser.add_argument("--remat-mode", choices=VALID_REMAT_MODES, default="off")
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--timed-steps", type=int, default=12)
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Run full Phase 2 RTX 5090 matrix in isolated subprocesses",
    )
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument(
        "--require-done-marker",
        type=str,
        default=None,
        help="Optional path to a DONE marker file that must exist before running GPU benchmarks",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.mode == "cpu-smoke":
        if jax.default_backend() != "cpu":
            raise SystemExit("cpu-smoke must be run with CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu")
        core, core_ok = run_core_parity(
            mb=2,
            frames=4,
            head_dim=32,
            dtypes=["fp32", "bf16"],
            impls=["xla_remat", "pallas"],
            pallas_chunks=[2],
            interpret=True,
        )
        parity, parity_ok = run_full_parity(
            batch_size=4,
            minibatch_size=2,
            freq_attn_impl="xla",
            remat_mode="freq_only",
            attention_impl="xla",
            tiny=True,
        )
        step = run_full_step_bench(
            batch_size=4,
            minibatch_size=2,
            freq_attn_impl="xla",
            remat_mode="freq_only",
            attention_impl="xla",
            warmup_steps=1,
            timed_steps=2,
            tiny=True,
        )
        step_ok = bool(step.get("passed", False))
        out = {
            "mode": "cpu-smoke",
            "core_parity_ok": core_ok,
            "full_parity_ok": parity_ok,
            "full_step_ok": step_ok,
            "core_parity": core,
            "full_parity": parity,
            "full_step": step,
        }
        print(json.dumps(out, indent=2))
        return 0 if (core_ok and parity_ok and step_ok) else 1

    # Check optional active-training marker BEFORE JAX device discovery!
    _check_gpu_safe(args.force, args.require_done_marker)
    if jax.default_backend() != "gpu":
        raise SystemExit(
            f"Phase 2 mode {args.mode!r} requires a CUDA GPU backend, got {jax.default_backend()!r}"
        )

    if args.mode == "core-parity":
        res, ok = run_core_parity(
            mb=args.mb,
            frames=args.frames,
            head_dim=args.head_dim,
            dtypes=["fp32", "bf16"],
            impls=["xla_remat", "cudnn", "pallas"],
            pallas_chunks=[1, 10, 25],
            interpret=False,
        )
        payload = {"passed": ok, "results": res}
        print(json.dumps(payload, indent=2))
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(payload, indent=2))
        return 0 if ok else 1

    if args.mode == "full-parity":
        report, ok = run_full_parity(
            batch_size=args.batch_size,
            minibatch_size=args.mb,
            freq_attn_impl=args.freq_attn_impl,
            remat_mode=args.remat_mode,
            attention_impl=args.attention_impl,
            tiny=False,
        )
        print(json.dumps(report, indent=2))
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(report, indent=2))
        return 0 if ok else 1

    if args.sweep:
        matrix = [
            ("xla", "off", 1, ""),
            ("xla", "off", 2, ""),
            ("xla", "off", 4, ""),
            ("xla", "off", 8, ""),
            ("xla", "freq_only", 4, ""),
            ("xla", "freq_only", 8, ""),
            ("xla", "freq_only", 16, ""),
            ("xla", "full", 8, ""),
            ("xla", "full", 16, ""),
            ("cudnn", "off", 2, ""),
            ("cudnn", "off", 4, ""),
            ("cudnn", "off", 8, ""),
            ("cudnn", "off", 16, ""),
            ("pallas", "off", 2, ""),
            ("pallas", "off", 4, ""),
            ("pallas", "off", 8, ""),
            ("pallas", "off", 16, ""),
            ("xla", "freq_only", 8, "--xla_gpu_enable_latency_hiding_scheduler=true"),
            ("pallas", "off", 8, "--xla_gpu_enable_latency_hiding_scheduler=true"),
            ("cudnn", "off", 8, "--xla_gpu_enable_latency_hiding_scheduler=true"),
        ]
        rows: List[Dict[str, Any]] = []
        any_error = False
        with tempfile.TemporaryDirectory(prefix="a2m_bench_sweep_") as tmpdir:
            for idx, (f_impl, r_mode, mb, xla_flags) in enumerate(matrix):
                child_json = Path(tmpdir) / f"row_{idx:02d}.json"
                env = dict(os.environ)
                if xla_flags:
                    env["XLA_FLAGS"] = xla_flags
                else:
                    env.pop("XLA_FLAGS", None)
                cmd = [
                    sys.executable,
                    "-m",
                    "scripts.bench_train_perf",
                    "--mode",
                    "full-step",
                    "--batch-size",
                    str(args.batch_size),
                    "--mb",
                    str(mb),
                    "--attention-impl",
                    args.attention_impl,
                    "--freq-attn-impl",
                    f_impl,
                    "--remat-mode",
                    r_mode,
                    "--warmup-steps",
                    str(args.warmup_steps),
                    "--timed-steps",
                    str(args.timed_steps),
                    "--out-json",
                    str(child_json),
                ]
                if args.require_done_marker:
                    cmd.extend(["--require-done-marker", args.require_done_marker])
                if args.force:
                    cmd.append("--force")
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
                if proc.returncode == 0 and child_json.is_file():
                    row = json.loads(child_json.read_text(encoding="utf-8"))
                    if not row.get("passed", False):
                        any_error = True
                else:
                    any_error = True
                    if child_json.is_file():
                        row = json.loads(child_json.read_text(encoding="utf-8"))
                        row["returncode"] = proc.returncode
                    else:
                        row = {
                            "freq_attn_impl_requested": f_impl,
                            "remat_mode": r_mode,
                            "minibatch_size": mb,
                            "xla_flags": xla_flags,
                            "passed": False,
                            "returncode": proc.returncode,
                            "error": (proc.stderr or proc.stdout)[-800:],
                        }
                rows.append(row)
                status = "OK" if row.get("passed", False) else "FAIL"
                print(
                    f"[{f_impl:6s} | remat={r_mode:9s} | mb={mb:2d} | flags={'LHS' if xla_flags else 'def'}] "
                    f"-> {status} {row.get('median_ms_per_step', 'ERR')} ms/step, "
                    f"VRAM={row.get('peak_vram_gib', '?')} GiB, "
                    f"MFU={row.get('mfu_pct_5090', '?')}%"
                )
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(rows, indent=2))
        return 1 if any_error else 0

    row = run_full_step_bench(
        batch_size=args.batch_size,
        minibatch_size=args.mb,
        freq_attn_impl=args.freq_attn_impl,
        remat_mode=args.remat_mode,
        attention_impl=args.attention_impl,
        warmup_steps=args.warmup_steps,
        timed_steps=args.timed_steps,
        tiny=False,
    )
    print(json.dumps(row, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(row, indent=2))
    return 0 if row.get("passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
