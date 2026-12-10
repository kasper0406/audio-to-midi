"""Fused SRAM Pallas-Triton scaled dot-product attention with additive bias for small sequences.

Designed for Dual-Axis Transformer frequency attention (`S = K = 88` piano keys, `D in {32, 64, 128}`)
on CUDA GPUs including Blackwell SM 12.0 (RTX 5090), with exact CPU verification via
`pallas_call(..., interpret=True)`.

Key properties:
- Eliminates materializing `(mb, T, H, K, K)` FP32 score and probability activation buffers
  between forward and backward (`124 MB/layer` at `mb=2`, `992 MB/layer` at `mb=16`), keeping
  the entire `S_pad x S_pad` (`128 x 128`) score/softmax tile inside SM SRAM/registers.
- Exact `jax.custom_vjp` backward pass recomputing the identical FP32 softmax in SRAM and
  accumulating `dBias` across frame chunks in FP32 registers before a single non-atomic
  partial-buffer reduction (zero `atomicAdd` contention on shared `(1, H, S, S)` bias).
- Supports both shared `(1, H, S, S)` and per-frame `(B, H, S, S)` additive bias, as well as
  broadcast head dimension `H_b == 1`, and composes cleanly under outer `jax.vmap` (batching
  over `minibatch_size`) and `jax.jit` / `lax.scan`.
"""

from __future__ import annotations

import functools
import math
from typing import Optional

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton
import jax.numpy as jnp
from jaxtyping import Array


DEFAULT_PALLAS_BIAS_CHUNK_SIZE: int = 10
MAX_PALLAS_SMALL_SEQ_LEN: int = 128
MAX_PALLAS_HEAD_DIM: int = 128


def _dot_precision_for_dtype(dtype: jnp.dtype):
    if dtype == jnp.float32:
        return lax.Precision.HIGHEST
    return None


def _compute_probs_tile(
    q_tile: Array,
    k_tile: Array,
    bias_tile: Array,
    *,
    seq_len: int,
    scale: float,
    dot_precision,
) -> tuple[Array, Array]:
    """Compute exact FP32 softmax probabilities and key-dtype cast probabilities in SRAM."""
    s_pad = q_tile.shape[0]
    idx = jnp.arange(s_pad, dtype=jnp.int32)
    q_valid = idx < seq_len
    k_valid = idx < seq_len
    qk_valid = q_valid[:, None] & k_valid[None, :]

    logits = pl.dot(q_tile, k_tile.T, precision=dot_precision)
    logits = logits * jnp.float32(scale) + bias_tile.astype(jnp.float32)

    # Mask only invalid key columns before row-max so padded query rows still see
    # finite column 0 (preventing -inf - (-inf) = NaN in softmax).
    masked_logits = jnp.where(k_valid[None, :], logits, jnp.float32(-jnp.inf))
    row_max = jnp.max(masked_logits, axis=-1, keepdims=True)
    exp_scores = jnp.exp(masked_logits - row_max)
    exp_scores = jnp.where(qk_valid, exp_scores, jnp.float32(0.0))
    denom = jnp.where(
        q_valid[:, None],
        jnp.sum(exp_scores, axis=-1, keepdims=True),
        jnp.float32(1.0),
    )
    probs_f32 = exp_scores / denom
    probs_cast = probs_f32.astype(k_tile.dtype)
    return probs_f32, probs_cast


def _fwd_kernel(
    q_ref,
    k_ref,
    v_ref,
    bias_ref,
    o_ref,
    *,
    seq_len: int,
    scale: float,
    dot_precision,
):
    q_tile = q_ref[:, :]
    k_tile = k_ref[:, :]
    v_tile = v_ref[:, :]
    bias_tile = bias_ref[:, :]

    _, probs_cast = _compute_probs_tile(
        q_tile,
        k_tile,
        bias_tile,
        seq_len=seq_len,
        scale=scale,
        dot_precision=dot_precision,
    )
    out_f32 = pl.dot(probs_cast, v_tile, precision=dot_precision)
    o_ref[:, :] = out_f32.astype(o_ref.dtype)


def _bwd_shared_bias_kernel(
    q_ref,
    k_ref,
    v_ref,
    bias_ref,
    do_ref,
    dq_ref,
    dk_ref,
    dv_ref,
    dbias_partial_ref,
    *,
    batch_len: int,
    chunk_size: int,
    seq_len: int,
    scale: float,
    dot_precision,
):
    chunk_id = pl.program_id(0)
    s_pad = bias_ref.shape[0]
    idx = jnp.arange(s_pad, dtype=jnp.int32)
    qk_valid = (idx[:, None] < seq_len) & (idx[None, :] < seq_len)

    # Load shared bias tile ONCE for the entire frame chunk.
    bias_tile = bias_ref[:, :]
    dbias_init = jnp.zeros((s_pad, s_pad), dtype=jnp.float32)

    def _step_body(step, dbias_acc):
        q_tile = q_ref[step, :, :]
        k_tile = k_ref[step, :, :]
        v_tile = v_ref[step, :, :]
        do_tile = do_ref[step, :, :]

        probs_f32, probs_cast = _compute_probs_tile(
            q_tile,
            k_tile,
            bias_tile,
            seq_len=seq_len,
            scale=scale,
            dot_precision=dot_precision,
        )

        # Match JAX XLA attention VJP: dP passes through probs_f32.astype(k.dtype).
        dv_f32 = pl.dot(probs_cast.T, do_tile, precision=dot_precision)
        dp_f32 = (
            pl.dot(do_tile, v_tile.T, precision=dot_precision)
            .astype(k_tile.dtype)
            .astype(jnp.float32)
        )
        dot_row = jnp.sum(probs_f32 * dp_f32, axis=-1, keepdims=True)
        ds_f32 = jnp.where(qk_valid, probs_f32 * (dp_f32 - dot_row), jnp.float32(0.0))

        frame_idx = chunk_id * chunk_size + step
        frame_valid = frame_idx < batch_len
        ds_f32 = jnp.where(frame_valid, ds_f32, jnp.float32(0.0))

        ds_scaled = (ds_f32 * jnp.float32(scale)).astype(q_tile.dtype)
        dq_f32 = pl.dot(ds_scaled, k_tile, precision=dot_precision)
        dk_f32 = pl.dot(ds_scaled.T, q_tile, precision=dot_precision)

        dq_ref[step, :, :] = dq_f32.astype(dq_ref.dtype)
        dk_ref[step, :, :] = dk_f32.astype(dk_ref.dtype)
        dv_ref[step, :, :] = dv_f32.astype(dv_ref.dtype)
        return dbias_acc + ds_f32

    dbias_acc = lax.fori_loop(0, chunk_size, _step_body, dbias_init)
    dbias_partial_ref[:, :] = dbias_acc


def _bwd_per_frame_bias_kernel(
    q_ref,
    k_ref,
    v_ref,
    bias_ref,
    do_ref,
    dq_ref,
    dk_ref,
    dv_ref,
    dbias_ref,
    *,
    seq_len: int,
    scale: float,
    dot_precision,
):
    s_pad = bias_ref.shape[0]
    idx = jnp.arange(s_pad, dtype=jnp.int32)
    qk_valid = (idx[:, None] < seq_len) & (idx[None, :] < seq_len)

    q_tile = q_ref[:, :]
    k_tile = k_ref[:, :]
    v_tile = v_ref[:, :]
    bias_tile = bias_ref[:, :]
    do_tile = do_ref[:, :]

    probs_f32, probs_cast = _compute_probs_tile(
        q_tile,
        k_tile,
        bias_tile,
        seq_len=seq_len,
        scale=scale,
        dot_precision=dot_precision,
    )

    dv_f32 = pl.dot(probs_cast.T, do_tile, precision=dot_precision)
    dp_f32 = (
        pl.dot(do_tile, v_tile.T, precision=dot_precision)
        .astype(k_tile.dtype)
        .astype(jnp.float32)
    )
    dot_row = jnp.sum(probs_f32 * dp_f32, axis=-1, keepdims=True)
    ds_f32 = jnp.where(qk_valid, probs_f32 * (dp_f32 - dot_row), jnp.float32(0.0))

    ds_scaled = (ds_f32 * jnp.float32(scale)).astype(q_tile.dtype)
    dq_f32 = pl.dot(ds_scaled, k_tile, precision=dot_precision)
    dk_f32 = pl.dot(ds_scaled.T, q_tile, precision=dot_precision)

    dq_ref[:, :] = dq_f32.astype(dq_ref.dtype)
    dk_ref[:, :] = dk_f32.astype(dk_ref.dtype)
    dv_ref[:, :] = dv_f32.astype(dv_ref.dtype)
    dbias_ref[:, :] = ds_f32.astype(dbias_ref.dtype)


def _pad_qkv(x: Array, s_pad: int, d_pad: int) -> Array:
    pad_s = s_pad - x.shape[1]
    pad_d = d_pad - x.shape[3]
    if pad_s == 0 and pad_d == 0:
        return x
    return jnp.pad(x, ((0, 0), (0, pad_s), (0, 0), (0, pad_d)))


def _pad_bias(bias: Array, s_pad: int) -> Array:
    pad_s = s_pad - bias.shape[2]
    if pad_s == 0:
        return bias
    return jnp.pad(bias, ((0, 0), (0, 0), (0, pad_s), (0, pad_s)))


def _validate_inputs(q: Array, k: Array, v: Array, bias: Array) -> tuple[int, int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D Q/K/V (B, S, H, D), got {q.shape}, {k.shape}, {v.shape}")
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError(f"Q/K/V shapes must match, got {q.shape}, {k.shape}, {v.shape}")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(f"Q/K/V dtypes must match, got {q.dtype}, {k.dtype}, {v.dtype}")
    if q.dtype not in (jnp.bfloat16, jnp.float32):
        raise ValueError(f"pallas_biased_attention supports bfloat16/float32, got {q.dtype}")
    batch_len, seq_len, num_heads, head_dim = q.shape
    if seq_len < 1 or seq_len > MAX_PALLAS_SMALL_SEQ_LEN:
        raise ValueError(
            f"pallas_biased_attention expects 1 <= S <= {MAX_PALLAS_SMALL_SEQ_LEN}, got {seq_len}"
        )
    if head_dim < 1 or head_dim > MAX_PALLAS_HEAD_DIM:
        raise ValueError(
            f"pallas_biased_attention expects 1 <= D <= {MAX_PALLAS_HEAD_DIM}, got {head_dim}"
        )
    if bias.ndim != 4:
        raise ValueError(f"Expected 4D bias (B_b, H_b, S, S), got {bias.shape}")
    b_bias, h_bias, bs_q, bs_k = bias.shape
    if b_bias not in (1, batch_len):
        raise ValueError(f"bias batch dim must be 1 or {batch_len}, got {b_bias}")
    if h_bias not in (1, num_heads):
        raise ValueError(f"bias head dim must be 1 or {num_heads}, got {h_bias}")
    if bs_q != seq_len or bs_k != seq_len:
        raise ValueError(f"bias spatial dims must be ({seq_len}, {seq_len}), got ({bs_q}, {bs_k})")
    return batch_len, seq_len, num_heads, head_dim, b_bias, h_bias


def _pallas_fwd_impl(
    q: Array,
    k: Array,
    v: Array,
    bias: Array,
    *,
    scale: float,
    interpret: bool,
    num_warps: int,
    num_stages: int,
) -> Array:
    batch_len, seq_len, num_heads, head_dim, b_bias, h_bias = _validate_inputs(q, k, v, bias)
    s_pad = max(16, pl.next_power_of_2(seq_len))
    d_pad = max(16, pl.next_power_of_2(head_dim))
    dot_precision = _dot_precision_for_dtype(q.dtype)

    q_pad = _pad_qkv(q, s_pad, d_pad)
    k_pad = _pad_qkv(k, s_pad, d_pad)
    v_pad = _pad_qkv(v, s_pad, d_pad)
    bias_pad = _pad_bias(bias, s_pad)

    qkv_spec = pl.BlockSpec(
        block_shape=(None, s_pad, None, d_pad),
        index_map=lambda b, h: (b, 0, h, 0),
    )
    bias_spec = pl.BlockSpec(
        block_shape=(None, None, s_pad, s_pad),
        index_map=lambda b, h: (0 if b_bias == 1 else b, 0 if h_bias == 1 else h, 0, 0),
    )

    kernel = functools.partial(
        _fwd_kernel,
        seq_len=seq_len,
        scale=scale,
        dot_precision=dot_precision,
    )
    compiler_params = (
        None
        if interpret
        else pltriton.CompilerParams(num_warps=num_warps, num_stages=num_stages)
    )
    out_pad = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((batch_len, s_pad, num_heads, d_pad), q.dtype),
        in_specs=[qkv_spec, qkv_spec, qkv_spec, bias_spec],
        out_specs=qkv_spec,
        grid=(batch_len, num_heads),
        compiler_params=compiler_params,
        interpret=interpret,
        name="freq_attn_pallas_fwd",
    )(q_pad, k_pad, v_pad, bias_pad)
    return out_pad[:, :seq_len, :, :head_dim]


def _pallas_bwd_impl(
    q: Array,
    k: Array,
    v: Array,
    bias: Array,
    do: Array,
    *,
    scale: float,
    chunk_size: int,
    interpret: bool,
    num_warps: int,
    num_stages: int,
) -> tuple[Array, Array, Array, Array]:
    batch_len, seq_len, num_heads, head_dim, b_bias, h_bias = _validate_inputs(q, k, v, bias)
    s_pad = max(16, pl.next_power_of_2(seq_len))
    d_pad = max(16, pl.next_power_of_2(head_dim))
    dot_precision = _dot_precision_for_dtype(q.dtype)

    q_pad = _pad_qkv(q, s_pad, d_pad)
    k_pad = _pad_qkv(k, s_pad, d_pad)
    v_pad = _pad_qkv(v, s_pad, d_pad)
    do_pad = _pad_qkv(do.astype(q.dtype), s_pad, d_pad)
    bias_pad = _pad_bias(bias, s_pad)

    compiler_params = (
        None
        if interpret
        else pltriton.CompilerParams(num_warps=num_warps, num_stages=num_stages)
    )

    if b_bias == 1:
        eff_chunk = max(1, min(int(chunk_size), batch_len))
        num_chunks = (batch_len + eff_chunk - 1) // eff_chunk
        b_pad = num_chunks * eff_chunk
        if b_pad > batch_len:
            pad_b = b_pad - batch_len
            q_pad = jnp.pad(q_pad, ((0, pad_b), (0, 0), (0, 0), (0, 0)))
            k_pad = jnp.pad(k_pad, ((0, pad_b), (0, 0), (0, 0), (0, 0)))
            v_pad = jnp.pad(v_pad, ((0, pad_b), (0, 0), (0, 0), (0, 0)))
            do_pad = jnp.pad(do_pad, ((0, pad_b), (0, 0), (0, 0), (0, 0)))

        qkv_chunk_spec = pl.BlockSpec(
            block_shape=(eff_chunk, s_pad, None, d_pad),
            index_map=lambda c, h: (c, 0, h, 0),
        )
        bias_spec = pl.BlockSpec(
            block_shape=(None, None, s_pad, s_pad),
            index_map=lambda c, h: (0, 0 if h_bias == 1 else h, 0, 0),
        )
        dbias_partial_spec = pl.BlockSpec(
            block_shape=(None, None, s_pad, s_pad),
            index_map=lambda c, h: (c, h, 0, 0),
        )

        kernel = functools.partial(
            _bwd_shared_bias_kernel,
            batch_len=batch_len,
            chunk_size=eff_chunk,
            seq_len=seq_len,
            scale=scale,
            dot_precision=dot_precision,
        )
        dq_pad, dk_pad, dv_pad, dbias_partial = pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((b_pad, s_pad, num_heads, d_pad), q.dtype),
                jax.ShapeDtypeStruct((b_pad, s_pad, num_heads, d_pad), k.dtype),
                jax.ShapeDtypeStruct((b_pad, s_pad, num_heads, d_pad), v.dtype),
                jax.ShapeDtypeStruct((num_chunks, num_heads, s_pad, s_pad), jnp.float32),
            ),
            in_specs=[qkv_chunk_spec, qkv_chunk_spec, qkv_chunk_spec, bias_spec, qkv_chunk_spec],
            out_specs=(qkv_chunk_spec, qkv_chunk_spec, qkv_chunk_spec, dbias_partial_spec),
            grid=(num_chunks, num_heads),
            compiler_params=compiler_params,
            interpret=interpret,
            name="freq_attn_pallas_bwd_shared_bias",
        )(q_pad, k_pad, v_pad, bias_pad, do_pad)

        dq = dq_pad[:batch_len, :seq_len, :, :head_dim]
        dk = dk_pad[:batch_len, :seq_len, :, :head_dim]
        dv = dv_pad[:batch_len, :seq_len, :, :head_dim]
        dbias_f32 = jnp.sum(dbias_partial[:, :, :seq_len, :seq_len], axis=0, keepdims=True)
        if h_bias == 1 and num_heads > 1:
            dbias_f32 = jnp.sum(dbias_f32, axis=1, keepdims=True)
        dbias = dbias_f32.astype(bias.dtype)
        return dq, dk, dv, dbias

    # Per-frame bias (b_bias == batch_len > 1)
    qkv_spec = pl.BlockSpec(
        block_shape=(None, s_pad, None, d_pad),
        index_map=lambda b, h: (b, 0, h, 0),
    )
    bias_spec = pl.BlockSpec(
        block_shape=(None, None, s_pad, s_pad),
        index_map=lambda b, h: (b, 0 if h_bias == 1 else h, 0, 0),
    )
    dbias_spec = pl.BlockSpec(
        block_shape=(None, None, s_pad, s_pad),
        index_map=lambda b, h: (b, h, 0, 0),
    )
    kernel = functools.partial(
        _bwd_per_frame_bias_kernel,
        seq_len=seq_len,
        scale=scale,
        dot_precision=dot_precision,
    )
    dq_pad, dk_pad, dv_pad, dbias_pad = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((batch_len, s_pad, num_heads, d_pad), q.dtype),
            jax.ShapeDtypeStruct((batch_len, s_pad, num_heads, d_pad), k.dtype),
            jax.ShapeDtypeStruct((batch_len, s_pad, num_heads, d_pad), v.dtype),
            jax.ShapeDtypeStruct(
                (batch_len, num_heads, s_pad, s_pad),
                jnp.float32 if h_bias == 1 and num_heads > 1 else bias.dtype,
            ),
        ),
        in_specs=[qkv_spec, qkv_spec, qkv_spec, bias_spec, qkv_spec],
        out_specs=(qkv_spec, qkv_spec, qkv_spec, dbias_spec),
        grid=(batch_len, num_heads),
        compiler_params=compiler_params,
        interpret=interpret,
        name="freq_attn_pallas_bwd_per_frame_bias",
    )(q_pad, k_pad, v_pad, bias_pad, do_pad)

    dq = dq_pad[:, :seq_len, :, :head_dim]
    dk = dk_pad[:, :seq_len, :, :head_dim]
    dv = dv_pad[:, :seq_len, :, :head_dim]
    dbias_crop = dbias_pad[:, :, :seq_len, :seq_len]
    if h_bias == 1 and num_heads > 1:
        dbias_crop = jnp.sum(dbias_crop, axis=1, keepdims=True)
    dbias = dbias_crop.astype(bias.dtype)
    return dq, dk, dv, dbias


@functools.partial(jax.custom_vjp, nondiff_argnums=(4, 5, 6, 7, 8))
def _pallas_biased_attention_core(
    q: Array,
    k: Array,
    v: Array,
    bias: Array,
    scale: float,
    chunk_size: int,
    interpret: bool,
    num_warps: int,
    num_stages: int,
) -> Array:
    return _pallas_fwd_impl(
        q,
        k,
        v,
        bias,
        scale=scale,
        interpret=interpret,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def _pallas_biased_attention_fwd(
    q: Array,
    k: Array,
    v: Array,
    bias: Array,
    scale: float,
    chunk_size: int,
    interpret: bool,
    num_warps: int,
    num_stages: int,
):
    out = _pallas_fwd_impl(
        q,
        k,
        v,
        bias,
        scale=scale,
        interpret=interpret,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    # Save only Q, K, V, bias — zero (B, H, S, S) score/probability buffers saved!
    return out, (q, k, v, bias)


def _pallas_biased_attention_bwd(
    scale: float,
    chunk_size: int,
    interpret: bool,
    num_warps: int,
    num_stages: int,
    res,
    do: Array,
):
    q, k, v, bias = res
    return _pallas_bwd_impl(
        q,
        k,
        v,
        bias,
        do,
        scale=scale,
        chunk_size=chunk_size,
        interpret=interpret,
        num_warps=num_warps,
        num_stages=num_stages,
    )


_pallas_biased_attention_core.defvjp(
    _pallas_biased_attention_fwd,
    _pallas_biased_attention_bwd,
)


def pallas_biased_attention(
    query: Array,
    key: Array,
    value: Array,
    bias: Array,
    *,
    scale: Optional[float] = None,
    chunk_size: int = DEFAULT_PALLAS_BIAS_CHUNK_SIZE,
    interpret: bool = False,
    num_warps: Optional[int] = None,
    num_stages: int = 2,
) -> Array:
    """Fused SRAM Pallas-Triton attention `(B, S, H, D)` with additive bias `(B_b, H_b, S, S)`."""
    head_dim = int(query.shape[-1])
    resolved_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    resolved_warps = (4 if head_dim <= 64 else 8) if num_warps is None else int(num_warps)
    return _pallas_biased_attention_core(
        query,
        key,
        value,
        bias,
        resolved_scale,
        int(chunk_size),
        bool(interpret),
        resolved_warps,
        int(num_stages),
    )
