"""Export-only transformations for the CoreML path.

Nothing here is used by training, and nothing here changes a checkpoint: the
functions take an already loaded model and return a *new* model pytree that is
only ever traced for export.

Two kinds of changes live here, and they are kept apart on purpose:

1. ``prepare_model_for_coreml_export`` -- exact rewrites of the forward pass.
   The transformed model computes the same function (up to float rounding) in
   the same precision as the trained model; it is only *shaped* differently so
   that the StableHLO -> Core ML lowering produces a lean graph:

   * Attention is written as explicit ``einsum``s in ``(B, heads, T, head_dim)``
     layout instead of ``jax.nn.dot_product_attention``, whose XLA path emits
     rank-5 grouped-query reshapes/transposes. Optional additive ``attn_bias``
     (e.g. Dual-Axis v2 ``freq_rel_bias``) is added to scaled scores before
     softmax. The einsum form still fuses to Core ML's
     ``scaled_dot_product_attention``.
   * Interleaved RoPE (pairs ``(2i, 2i+1)``) becomes rotate-half RoPE (pairs
     ``(i, i + head_dim/2)``) after permuting each head's query/key projection
     rows to evens-then-odds. Rotating the permuted vector is the permuted
     rotation of the original one, and ``q . k`` is invariant under applying
     the same permutation to both, so attention is unchanged. This removes the
     stride-2 slices and the rank-5 stack/concat of the interleaved form.
   * Dual-Axis v2 relative-interval frequency bias (``freq_rel_bias``) is
     pre-materialized into its static ``(heads, keys, keys)`` table at export
     time (removing runtime ``gather`` ops), AttnRes depth RMSNorm logits use
     an algebraically equivalent scale-invariant form (dividing by
     ``max(max_c |v_c|, 1/16)``) so ``v^2`` never overflows float16 even on
     trained checkpoints with ``|v| > 256``, and every non-FP32-protected
     ``LayerNorm`` is wrapped in :class:`ExportLayerNorm` (centered scale-invariant
     pre-normalization into a fusible ``LayerNorm`` with normal float16 ``eps``)
     so Core ML's fp16 ``layer_norm`` lowering never overflows ``(x - mean)^2``
     on large activations or flushes subnormal ``eps`` to zero on silence.

2. ``fp32_input_region_selector`` -- the precision policy, applied by Core ML's
   ``common::add_fp16_cast`` pass. Everything runs in fp16 except the island of
   fp32 ops that the audio input feeds into: the STFT front end, which
   ``stems.py`` deliberately computes in float32 (``samples.astype(float32)`` ...
   ``.astype(backbone_dtype)``). In fp16 its 2048-tap DFT convolution and
   ``re^2 + im^2`` (up to ~1e6) overflow and lose precision. The selector finds
   that island structurally -- ops reachable from a model input through fp32
   values only -- so it follows the model code, not op names or shapes.
   Other fp32 regions of the traced program (the attention core, which the
   modules upcast to fp32 for fp16 inputs) do become fp16. On the GPU that
   costs nothing measurable; Core ML's CPU backend really computes them in fp16
   and deviates a little more from JAX (see tests/test_export_transforms.py).
"""

from __future__ import annotations

import math
from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from model import (
    BatchedSelfAttention,
    DualAxisConditionedDecoder,
    DualAxisLayer,
    DualAxisTransformerStack,
    _attn_res_weighted_sum,
    _layer_norm_3d,
    _split_key,
)
from rope import RopeFreqs


def rotate_half_permutation(num_heads: int, head_dim: int) -> np.ndarray:
    """Row permutation of a ``(num_heads * head_dim, in)`` projection: per head,
    the even feature indices first, then the odd ones."""
    if head_dim % 2:
        raise ValueError(f"RoPE needs an even head_dim, got {head_dim}")
    per_head = np.concatenate([np.arange(0, head_dim, 2), np.arange(1, head_dim, 2)])
    return np.concatenate([h * head_dim + per_head for h in range(num_heads)])


def calculate_rope_rotate_half(x: jax.Array, rope_freqs: RopeFreqs) -> jax.Array:
    """Rotate-half RoPE over the last two axes ``(seq, head_dim)`` of ``x``.

    Same contract as ``rope.calculate_rope`` (computes in the table dtype and
    returns ``x.dtype``), but rotates the pairs ``(i, i + head_dim/2)``.
    """
    seq_len = x.shape[-2]
    if rope_freqs.sin_freq.shape[0] < seq_len:
        raise ValueError(
            f"rope_freqs max_pos ({rope_freqs.sin_freq.shape[0]}) is smaller than sequence length ({seq_len})"
        )
    cos = rope_freqs.cos_freq[:seq_len]
    sin = rope_freqs.sin_freq[:seq_len]
    half = x.shape[-1] // 2
    xc = x.astype(cos.dtype)
    x1, x2 = xc[..., :half], xc[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1).astype(x.dtype)


def calculate_rope_interleaved(x: jax.Array, rope_freqs: RopeFreqs) -> jax.Array:
    """``rope.calculate_rope`` over the last two axes ``(seq, head_dim)`` of ``x``
    (that one wants ``(seq, heads, head_dim)``)."""
    seq_len = x.shape[-2]
    if rope_freqs.sin_freq.shape[0] < seq_len:
        raise ValueError(
            f"rope_freqs max_pos ({rope_freqs.sin_freq.shape[0]}) is smaller than sequence length ({seq_len})"
        )
    cos = rope_freqs.cos_freq[:seq_len]
    sin = rope_freqs.sin_freq[:seq_len]
    x1 = x[..., 0::2].astype(cos.dtype)
    x2 = x[..., 1::2].astype(cos.dtype)
    rotated = jnp.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
    return rotated.reshape(x.shape).astype(x.dtype)


class ExportSelfAttention(eqx.Module):
    """Inference-only stand-in for ``BatchedSelfAttention``.

    Built by :func:`prepare_model_for_coreml_export`; see the module docstring.
    Numerics follow the original: projections in the model dtype, float16
    Q/K/V upcast to float32 for the attention itself, the result cast back.
    """

    query_proj: eqx.nn.Linear
    key_proj: eqx.nn.Linear
    value_proj: eqx.nn.Linear
    output_proj: eqx.nn.Linear
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    # "half": Q/K rows are permuted (see `rotate_half_permutation`), use rotate-half RoPE.
    # "interleaved": original weights and `rope.calculate_rope`.
    rope_layout: str = eqx.field(static=True)

    def _heads(self, proj: eqx.nn.Linear, x: jax.Array) -> jax.Array:
        batch, seq, _ = x.shape
        y = x @ jnp.transpose(proj.weight)
        return jnp.transpose(y.reshape(batch, seq, self.num_heads, self.head_dim), (0, 2, 1, 3))

    def _rope(self, x: jax.Array, rope_freqs: RopeFreqs) -> jax.Array:
        if self.rope_layout == "half":
            return calculate_rope_rotate_half(x, rope_freqs)
        return calculate_rope_interleaved(x, rope_freqs)

    def __call__(
        self,
        inputs: jax.Array,
        rope_freqs: Optional[RopeFreqs] = None,
        *,
        attn_bias: Optional[jax.Array] = None,
        key=None,
        enable_dropout: bool = False,
        attention_implementation: Optional[str] = None,
        freq_attention_implementation: Optional[str] = "auto",
        remat_attention: bool = False,
        unroll: bool = False,
    ) -> jax.Array:
        del key, attention_implementation, freq_attention_implementation, remat_attention, unroll
        if enable_dropout:
            raise ValueError("ExportSelfAttention is inference-only")
        batch, seq, _ = inputs.shape

        q = self._heads(self.query_proj, inputs)
        k = self._heads(self.key_proj, inputs)
        v = self._heads(self.value_proj, inputs)
        if rope_freqs is not None:
            q = self._rope(q, rope_freqs)
            k = self._rope(k, rope_freqs)

        # Upcast 16-bit Q/K/V/bias to float32 for attention scores, softmax, and
        # value accumulation, then cast back to inputs.dtype. (For bf16, JAX XLA
        # rounds softmax weights to bf16 before weights @ v; keeping weights @ v
        # in fp32 here gives strictly higher precision within ~2e-3 output parity.)
        compute_dtype = jnp.float32 if q.dtype in (jnp.float16, jnp.bfloat16) else q.dtype
        q, k, v = (t.astype(compute_dtype) for t in (q, k, v))
        scale = jnp.asarray(1.0 / np.sqrt(self.head_dim), dtype=compute_dtype)
        scores = jnp.einsum("bnth,bnsh->bnts", q, k) * scale
        if attn_bias is not None:
            scores = scores + attn_bias.astype(compute_dtype)
        weights = jax.nn.softmax(scores, axis=-1)
        attn = jnp.einsum("bnts,bnsh->bnth", weights, v).astype(inputs.dtype)

        attn = jnp.transpose(attn, (0, 2, 1, 3)).reshape(batch, seq, self.num_heads * self.head_dim)
        return attn @ jnp.transpose(self.output_proj.weight)


def _to_export_attention(module: BatchedSelfAttention, rope_layout: str) -> ExportSelfAttention:
    for proj in (module.query_proj, module.key_proj, module.value_proj, module.output_proj):
        if proj.bias is not None:
            raise ValueError("ExportSelfAttention assumes bias-free projections")
    query_proj, key_proj = module.query_proj, module.key_proj
    if rope_layout == "half":
        perm = rotate_half_permutation(module.num_heads, module.head_dim)
        # `[..., perm, :]` also covers layer-stacked weights `(layers, out, in)`.
        query_proj = eqx.tree_at(lambda p: p.weight, query_proj, query_proj.weight[..., perm, :])
        key_proj = eqx.tree_at(lambda p: p.weight, key_proj, key_proj.weight[..., perm, :])
    return ExportSelfAttention(
        query_proj=query_proj,
        key_proj=key_proj,
        value_proj=module.value_proj,
        output_proj=module.output_proj,
        num_heads=int(module.num_heads),
        head_dim=int(module.head_dim),
        rope_layout=rope_layout,
    )


def attn_res_precompute_logits_fp16_safe(v: jax.Array, query_matrix: jax.Array) -> jax.Array:
    """Scale-invariant RMSNorm-scaled AttnRes logits safe under Core ML fp16 lowering.

    Algebraically identical to ``model._attn_res_precompute_logits``:
        dot(v, q) / sqrt(mean(v^2) + eps) == dot(v / s, q) / sqrt(mean((v / s)^2) + (sqrt(eps) / s)^2)
    with ``s = max(max_c |v_c|, 1/16)``. Because ``|v / s| <= 1`` whenever ``max_c |v_c| >= 1/16``,
    ``(v / s)^2`` never overflows float16 even when trained Dual-Axis v2 depth activations
    exceed ``|v| = 256`` (where naive ``v^2 > 65504`` overflows fp16 to ``inf``), and
    ``(1e-3 / s)^2`` stays a normal fp16 value when ``v == 0`` (avoiding subnormal
    flush-to-zero in ``rsqrt``) while cleanly underflowing to 0 without intermediate
    ``inf`` when ``s`` is large. Standard IEEE-754 fp16 dynamic-range limits still apply
    to extreme (>1e4:1) intra-vector channel ratios and outputs near fp16 max (65504);
    callers needing full fp32 AttnRes numerics can pass ``fp16_compute=False``.
    """
    v_f32 = v.astype(jnp.float32)
    q_f32 = query_matrix.astype(jnp.float32)
    floor = jnp.asarray(0.0625, dtype=jnp.float32)  # 2^-4: exact power of 2 in fp16 & fp32
    scale = jnp.maximum(jnp.max(jnp.abs(v_f32), axis=-1, keepdims=True), floor)
    v_scaled = v_f32 / scale
    eps_term = jnp.square(jnp.asarray(1e-3, dtype=jnp.float32) / scale)
    inv_rms_scaled = jax.lax.rsqrt(
        jnp.mean(jnp.square(v_scaled), axis=-1, keepdims=True) + eps_term
    )
    dots_scaled = jnp.matmul(v_scaled, jnp.transpose(q_f32))
    return dots_scaled * inv_rms_scaled


# Smallest positive normal IEEE-754 float16 value (2^-14) and default inner LayerNorm
# epsilon (2^-9 = 32 * 2^-14, exact power of 2 in fp16 & fp32). Choosing 32x above the
# fp16 normal threshold bounds worst-case ANE variance-flush FTZ error across ALL normal-fp16
# vectors in R^128 (excluding entry subnormal flushing of |x_i| < 2^-14) analytically to
# 2 - 8/sqrt(17) ~ 0.0597 (< 0.062 with fp16 intermediate rounding; < 0.080 even when
# compounded with entry subnormal input flushing; <= 0.0027 on uniform small signals) before
# affine weights, while keeping large-signal `r^2 * eff_eps / Var(x)` negligible (~9.7e-6
# for Gaussian activations, <= 1.22e-4 worst-case 1-hot spike at C=128).
FP16_MIN_NORMAL: float = float(2.0 ** -14)
FP16_SAFE_LAYERNORM_EPS: float = float(2.0 ** -9)
MAX_EXPORT_LAYERNORM_DIM: int = 2048
_SENTINEL = object()


def _resolve_fp16_layernorm_scales(dim: int) -> tuple[float, float, float]:
    """Return exact power-of-two ``(mad_scale, max_scale, coarse_scale)`` for feature size ``dim``."""
    if dim < 1 or dim > MAX_EXPORT_LAYERNORM_DIM:
        raise ValueError(
            f"ExportLayerNorm supports feature sizes in [1, {MAX_EXPORT_LAYERNORM_DIM}], got {dim}"
        )
    # 1) |sum_c z_{0,c}| <= dim / coarse_scale <= 32,768 < 65,504
    coarse_z_pow2 = 32.0
    while dim * coarse_z_pow2 > 32768.0 and coarse_z_pow2 > 1.0:
        coarse_z_pow2 *= 0.5

    # 2) sum_c z_c^2 <= (1 / max_scale) * (dim / mad_scale) <= 32,768 < 65,504
    max_z_pow2 = 32.0
    mad_inv_pow2 = 8.0
    while dim * mad_inv_pow2 * max_z_pow2 > 32768.0 and mad_inv_pow2 > 0.5:
        mad_inv_pow2 *= 0.5
    while dim * mad_inv_pow2 * max_z_pow2 > 32768.0 and max_z_pow2 > 1.0:
        max_z_pow2 *= 0.5

    return 1.0 / mad_inv_pow2, 1.0 / max_z_pow2, 1.0 / coarse_z_pow2


def _reduced_dim(shape: tuple[int, ...], axis: int | tuple[int, ...] | None) -> int:
    if axis is None:
        return max(1, int(math.prod(shape)))
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    ndim = len(shape)
    norm_axes = tuple(a if a >= 0 else ndim + a for a in axes)
    return max(1, int(math.prod(shape[a] for a in norm_axes)))


def layer_norm_fp16_safe_input(
    x: jax.Array,
    *,
    orig_eps: float = 1e-5,
    eff_eps: float = FP16_SAFE_LAYERNORM_EPS,
    mad_scale: Optional[float] = None,
    max_scale: Optional[float] = None,
    coarse_scale: Optional[float] = None,
    axis: int | tuple[int, ...] | None = -1,
    _quantize_fn=None,
) -> jax.Array:
    """Centered, scale-invariant pre-normalization safe under pure float16 & ANE-FTZ lowering.

    For supported reduction widths ``1 <= C <= 2048``, produces a zero-mean rescaled tensor ``z``
    such that ``LayerNorm(z; eps=eff_eps)`` closely reproduces ``LayerNorm(x; eps=orig_eps)`` while
    keeping every intermediate sum, difference, and square inside normal float16 range across
    ``[-65504, +65504]``:

    1. **Exact power-of-two coarse rescale** ``z0 = x * inv_s0`` with
       ``inv_s0 in {1, 2^-3, 2^-6, 2^-9, max_z0 / 65536}`` (all normal float16 powers of two
       ``>= 2^-12``) shifts only the IEEE-754 exponent with **zero mantissa rounding error**,
       preserving exact spacing of adjacent representable values with large common offsets
       (e.g. ``[1536, 1537, 1537, 1538]``) while bounding ``|z0| <= max_z0`` and
       ``|sum_c z_{0,c}| <= C * max_z0 <= 32,768 < 65,504`` before centering ``d0 = z0 - mean(z0)``.
    2. **Centered L1 + L_inf rescale**
       ``r = max(max(c0 * inv_s0, 2^-14), mad_scale * mean(|d0|), max_scale * max(|d0|))`` with
       ``c0 = sqrt(orig_eps / eff_eps)`` and ``eff_eps >= 2^-9``:
       - When ``d0`` is zero or small (``silence``, ``1e-6``, ``1e-4``, ``1e-3..5e-3`` uniform or
         mixed-amplitude vectors around ``sqrt(orig_eps)``, or tiny deviations on a large offset),
         ``r == c0 * inv_s0`` (floored at normal ``2^-14`` at ``C = 2048, |x| = 65504`` so ``0 / r == 0``
         even under FTZ), giving exact ``Var(z) + eff_eps == (Var(x) + orig_eps) / c0^2`` while
         amplifying deviations by ``1 / c0 ~ 14x`` so worst-case ANE variance-flush FTZ error over
         normal-fp16 vectors in ``R^128`` (including double-flush mixed small+spike channels,
         excluding entry subnormal flushing of ``|x_i| < 2^-14``) is analytically bounded by
         ``2 - 8 / sqrt(17) ~ 0.0597`` (``< 0.062`` with float16 rounding; ``< 0.080`` when
         compounded with entry subnormal input flushing) before affine weights.
       - When ``d0`` is large, ``|z_c| <= 1 / max_scale`` and undivided
         ``sum_c z_c^2 <= (1 / max_scale) * (C / mad_scale) <= 32,768 < 65,504``. Relative
         denominator drift from ``r^2 * eff_eps`` is bounded by ``0.5 * mad_scale^2 * eff_eps``
         when MAD dominates (``<= 1.53e-5`` at ``C <= 128``) and ``0.5 * C * max_scale^2 * eff_eps``
         on a 1-hot spike (``<= 1.22e-4`` at ``C = 128``, ``<= 1.95e-3`` at ``C = 2048``).

    ``_quantize_fn`` is an internal testing hook (``None`` in production, where ``q`` is the Python
    identity function emitting zero extra StableHLO ops) so unit tests execute stepwise-quantized
    pure-float16 / FTZ arithmetic through this single shared implementation.
    """
    if not (math.isfinite(orig_eps) and orig_eps > 0.0):
        raise ValueError(f"layer_norm_fp16_safe_input requires positive orig_eps, got {orig_eps!r}")
    if not (math.isfinite(eff_eps) and eff_eps > 0.0):
        raise ValueError(f"layer_norm_fp16_safe_input requires positive eff_eps, got {eff_eps!r}")

    dim = _reduced_dim(x.shape, axis)
    if mad_scale is None or max_scale is None or coarse_scale is None:
        def_mad, def_max, def_coarse = _resolve_fp16_layernorm_scales(dim)
        if mad_scale is None:
            mad_scale = def_mad
        if max_scale is None:
            max_scale = def_max
        if coarse_scale is None:
            coarse_scale = def_coarse

    c0 = math.sqrt(float(orig_eps) / float(eff_eps))
    max_z0 = 1.0 / float(coarse_scale)
    min_inv_s0 = max_z0 / 65536.0  # 2^-11 for max_z0=32, 2^-12 for max_z0=16 (always >= 4 * 2^-14)

    q = (lambda t: t) if _quantize_fn is None else _quantize_fn
    xf = q(x)
    dtype = xf.dtype

    def _mean(t: jax.Array) -> jax.Array:
        if _quantize_fn is None:
            return jnp.mean(t, axis=axis, keepdims=True)
        return q(q(jnp.sum(t, axis=axis, keepdims=True, dtype=dtype)) / jnp.asarray(dim, dtype=dtype))

    max_abs_x = q(jnp.max(q(jnp.abs(xf)), axis=axis, keepdims=True))
    inv_s0 = q(
        jnp.where(
            max_abs_x <= jnp.asarray(max_z0, dtype=dtype),
            jnp.asarray(1.0, dtype=dtype),
            jnp.where(
                max_abs_x <= jnp.asarray(max_z0 * 8.0, dtype=dtype),
                jnp.asarray(0.125, dtype=dtype),
                jnp.where(
                    max_abs_x <= jnp.asarray(max_z0 * 64.0, dtype=dtype),
                    jnp.asarray(0.015625, dtype=dtype),
                    jnp.where(
                        max_abs_x <= jnp.asarray(max_z0 * 512.0, dtype=dtype),
                        jnp.asarray(0.001953125, dtype=dtype),
                        jnp.asarray(min_inv_s0, dtype=dtype),
                    ),
                ),
            ),
        )
    )
    z0 = q(xf * inv_s0)
    d0 = q(z0 - _mean(z0))

    abs_d0 = q(jnp.abs(d0))
    mad_d0 = _mean(abs_d0)
    max_d0 = q(jnp.max(abs_d0, axis=axis, keepdims=True))
    r_floor = q(
        jnp.maximum(
            q(jnp.asarray(c0, dtype=dtype) * inv_s0),
            jnp.asarray(FP16_MIN_NORMAL, dtype=dtype),
        )
    )
    r = q(
        jnp.maximum(
            r_floor,
            jnp.maximum(
                q(jnp.asarray(mad_scale, dtype=dtype) * mad_d0),
                q(jnp.asarray(max_scale, dtype=dtype) * max_d0),
            ),
        )
    )
    return q(d0 / r)


class ExportLayerNorm(eqx.Module):
    """FP16-overflow- and FTZ-safe stand-in for ``eqx.nn.LayerNorm`` that still fuses to Core ML ``layer_norm``.

    Pre-normalizes its input via :func:`layer_norm_fp16_safe_input` and delegates the final
    normalization + affine transform to an inner ``eqx.nn.LayerNorm`` with normal-fp16
    ``eps = max(orig_eps, 2^-9)`` so ``stablehlo-coreml``'s ``common::fuse_layernorm`` pass
    continues to fuse every LayerNorm into a native ANE ``layer_norm`` op with zero extra ``rsqrt``
    or ``cast`` ops. Supports feature sizes ``1 <= prod(shape) <= 2048`` and both unstacked ``(C,)``
    and ``filter_vmap`` layer-stacked ``(L, C)`` weight/bias arrays.
    """

    norm: eqx.nn.LayerNorm
    orig_eps: float = eqx.field(static=True)
    mad_scale: float = eqx.field(static=True)
    max_scale: float = eqx.field(static=True)
    coarse_scale: float = eqx.field(static=True)

    def __init__(self, ln: eqx.nn.LayerNorm):
        orig_eps = float(ln.eps)
        if not (math.isfinite(orig_eps) and orig_eps > 0.0):
            raise ValueError(f"ExportLayerNorm requires finite positive eps, got {ln.eps!r}")
        dim = max(1, int(math.prod(ln.shape)))
        mad_scale, max_scale, coarse_scale = _resolve_fp16_layernorm_scales(dim)
        eff_eps = max(orig_eps, FP16_SAFE_LAYERNORM_EPS)

        inner = eqx.nn.LayerNorm(
            shape=ln.shape,
            eps=eff_eps,
            use_weight=ln.use_weight,
            use_bias=ln.use_bias,
        )
        if ln.use_weight and ln.weight is not None:
            inner = eqx.tree_at(lambda m: m.weight, inner, ln.weight)
        if ln.use_bias and ln.bias is not None:
            inner = eqx.tree_at(lambda m: m.bias, inner, ln.bias)

        self.norm = inner
        self.orig_eps = orig_eps
        self.mad_scale = mad_scale
        self.max_scale = max_scale
        self.coarse_scale = coarse_scale

    @property
    def shape(self) -> tuple[int, ...]:
        return self.norm.shape

    @property
    def eps(self) -> float:
        return self.norm.eps

    @property
    def use_weight(self) -> bool:
        return self.norm.use_weight

    @property
    def use_bias(self) -> bool:
        return self.norm.use_bias

    @property
    def weight(self) -> Optional[jax.Array]:
        return self.norm.weight

    @property
    def bias(self) -> Optional[jax.Array]:
        return self.norm.bias

    def __call__(self, x: jax.Array, state=_SENTINEL, *, key=None):
        if x.shape != self.norm.shape:
            raise ValueError(
                f"ExportLayerNorm({self.norm.shape})(x) requires x.shape == {self.norm.shape}, "
                f"got {x.shape}"
            )
        orig_dtype = x.dtype
        with jax.numpy_dtype_promotion("standard"):
            dtype = jnp.result_type(x.dtype, jnp.float32)
        z = layer_norm_fp16_safe_input(
            x.astype(dtype),
            orig_eps=self.orig_eps,
            eff_eps=float(self.norm.eps),
            mad_scale=self.mad_scale,
            max_scale=self.max_scale,
            coarse_scale=self.coarse_scale,
            axis=None,
        )
        if state is _SENTINEL:
            return self.norm(z, key=key).astype(orig_dtype)
        out, state = self.norm(z, state, key=key)
        return out.astype(orig_dtype), state


class ExportDualAxisLayer(eqx.Module):
    """Inference-only stand-in for ``DualAxisLayer`` with pre-materialized ``freq_rel_bias``.

    Replaces the runtime ``freq_rel_bias[:, rel_idx]`` gather with a static
    ``(num_heads, num_keys, num_keys)`` table computed once at export time so
    StableHLO / Core ML see a plain additive bias constant with zero ``gather`` ops.
    """

    freq_attn_norm: eqx.Module
    freq_attn: eqx.Module
    freq_bias_matrix: jax.Array
    freq_ffn_norm: eqx.Module
    freq_ffn: eqx.Module
    time_attn_norm: eqx.Module
    time_attn: eqx.Module
    time_ffn_norm: eqx.Module
    time_ffn: eqx.Module
    num_keys: int = eqx.field(static=True)

    def __call__(
        self,
        inputs: jax.Array,
        rope_freqs: RopeFreqs,
        enable_dropout: bool = False,
        key=None,
        *,
        attention_implementation: Optional[str] = None,
        freq_attention_implementation: Optional[str] = "auto",
        remat_freq_attn: bool = False,
        unroll: bool = False,
        return_delta: bool = False,
    ) -> jax.Array:
        del freq_attention_implementation, remat_freq_attn
        if inputs.shape[1] != self.num_keys:
            raise ValueError(
                f"ExportDualAxisLayer expected key axis of size {self.num_keys}, got {inputs.shape[1]}"
            )
        if enable_dropout:
            raise ValueError("ExportDualAxisLayer is inference-only")
        k_fa, k_ff, k_ta, k_tf = _split_key(key, 4)

        freq_bias = self.freq_bias_matrix[None, :, :, :]
        d_fa = self.freq_attn(
            _layer_norm_3d(self.freq_attn_norm, inputs),
            rope_freqs=None,
            attn_bias=freq_bias,
            enable_dropout=False,
            key=k_fa,
            attention_implementation=attention_implementation,
            unroll=unroll,
        )
        h = inputs + d_fa
        d_ff = self.freq_ffn(
            _layer_norm_3d(self.freq_ffn_norm, h),
            enable_dropout=False,
            key=k_ff,
        )
        h = h + d_ff

        h_kt = jnp.transpose(h, (1, 0, 2))
        d_ta = self.time_attn(
            _layer_norm_3d(self.time_attn_norm, h_kt),
            rope_freqs=rope_freqs,
            enable_dropout=False,
            key=k_ta,
            attention_implementation=attention_implementation,
            unroll=unroll,
        )
        h_kt = h_kt + d_ta
        d_tf = self.time_ffn(
            _layer_norm_3d(self.time_ffn_norm, h_kt),
            enable_dropout=False,
            key=k_tf,
        )
        if return_delta:
            delta_freq = d_fa.astype(jnp.float32) + d_ff.astype(jnp.float32)
            delta_time = jnp.transpose(
                d_ta.astype(jnp.float32) + d_tf.astype(jnp.float32), (1, 0, 2)
            )
            return (delta_freq + delta_time).astype(inputs.dtype)
        return jnp.transpose(h_kt + d_tf, (1, 0, 2))


class ExportDualAxisTransformerStack(eqx.Module):
    """Inference-only stand-in for v2 ``DualAxisTransformerStack`` (AttnRes).

    Uses :func:`attn_res_precompute_logits_fp16_safe` so depth-wise RMSNorm logits
    stay overflow-free when Core ML lowers the post-STFT graph to float16, and
    pre-stacks ``depth_attn_queries`` into a single ``(num_layers, hidden_dim)`` matrix.
    """

    freq_pos_emb: jax.Array
    layers: eqx.Module
    query_matrix: jax.Array
    num_layers: int = eqx.field(static=True)
    num_keys: int = eqx.field(static=True)
    hidden_dim: int = eqx.field(static=True)
    dual_axis_version: int = eqx.field(static=True)

    def __call__(
        self,
        inputs: jax.Array,
        rope_freqs: RopeFreqs,
        enable_dropout: bool = False,
        key=None,
        *,
        unroll: bool = False,
        remat: bool | str = False,
        attention_implementation: Optional[str] = None,
        freq_attention_implementation: Optional[str] = "auto",
    ) -> jax.Array:
        del remat, freq_attention_implementation
        if enable_dropout:
            raise ValueError("ExportDualAxisTransformerStack is inference-only")
        v0 = inputs + self.freq_pos_emb[None, :, :].astype(inputs.dtype)
        dynamic_layers, static_layer = eqx.partition(self.layers, eqx.is_inexact_array)

        if key is None:
            layer_keys = None
        else:
            layer_keys = jnp.stack(_split_key(key, num=self.num_layers))

        depth_values: list[jax.Array] = [v0]
        depth_logits: list[jax.Array] = [attn_res_precompute_logits_fp16_safe(v0, self.query_matrix)]
        for i in range(self.num_layers):
            if i == 0:
                h_in = depth_values[0]
            else:
                logits_i = jnp.stack([dl[..., i - 1] for dl in depth_logits], axis=0)
                h_in = _attn_res_weighted_sum(tuple(depth_values), logits_i)
            dynamic_layer = jax.tree_util.tree_map(lambda a: a[i], dynamic_layers)
            layer_key = None if layer_keys is None else layer_keys[i]
            layer = eqx.combine(dynamic_layer, static_layer)
            delta = layer(
                h_in,
                rope_freqs=rope_freqs,
                enable_dropout=False,
                key=layer_key,
                attention_implementation=attention_implementation,
                freq_attention_implementation="xla",
                unroll=unroll,
                return_delta=True,
            )
            depth_values.append(delta)
            depth_logits.append(attn_res_precompute_logits_fp16_safe(delta, self.query_matrix))

        final_logits = jnp.stack(
            [dl[..., self.num_layers - 1] for dl in depth_logits], axis=0
        )
        return _attn_res_weighted_sum(tuple(depth_values), final_logits)


def _to_export_dual_axis_layer(module: DualAxisLayer) -> ExportDualAxisLayer:
    key_idx = np.arange(module.num_keys, dtype=np.int32)
    rel_idx = (key_idx[:, None] - key_idx[None, :]) + (module.num_keys - 1)
    freq_bias_matrix = module.freq_rel_bias[..., rel_idx]
    return ExportDualAxisLayer(
        freq_attn_norm=module.freq_attn_norm,
        freq_attn=module.freq_attn,
        freq_bias_matrix=freq_bias_matrix,
        freq_ffn_norm=module.freq_ffn_norm,
        freq_ffn=module.freq_ffn,
        time_attn_norm=module.time_attn_norm,
        time_attn=module.time_attn,
        time_ffn_norm=module.time_ffn_norm,
        time_ffn=module.time_ffn,
        num_keys=int(module.num_keys),
    )


def _to_export_dual_axis_stack(module: DualAxisTransformerStack) -> ExportDualAxisTransformerStack:
    return ExportDualAxisTransformerStack(
        freq_pos_emb=module.freq_pos_emb,
        layers=module.layers,
        query_matrix=jnp.stack(module.depth_attn_queries, axis=0),
        num_layers=int(module.num_layers),
        num_keys=int(module.num_keys),
        hidden_dim=int(module.hidden_dim),
        dual_axis_version=int(module.dual_axis_version),
    )


def prepare_model_for_coreml_export(model, *, rope_layout: str = "half"):
    """Return ``model`` rewritten for lean, fp16-safe Core ML export.

    Replaces every attention block with :class:`ExportSelfAttention`, pre-materializes
    Dual-Axis ``freq_rel_bias`` tables via :class:`ExportDualAxisLayer`, swaps Dual-Axis
    AttnRes stacks to :class:`ExportDualAxisTransformerStack` (scale-invariant fp16-safe
    RMSNorm), and wraps every non-FP32-protected ``eqx.nn.LayerNorm`` in
    :class:`ExportLayerNorm` (preserving direct ``add -> layer_norm`` islands protected in
    FP32 by :func:`fp32_prenorm_sum_region`). The input model is not modified.
    ``rope_layout="interleaved"`` keeps the original Q/K weights and RoPE and only switches
    attention to einsums.
    """
    if rope_layout not in ("half", "interleaved"):
        raise ValueError(f"Unknown rope_layout {rope_layout!r}")

    def is_attention(node) -> bool:
        return isinstance(node, BatchedSelfAttention)

    def replace_attention(node):
        return _to_export_attention(node, rope_layout) if is_attention(node) else node

    def is_dual_axis_layer(node) -> bool:
        return isinstance(node, DualAxisLayer)

    def replace_dual_axis_layer(node):
        return _to_export_dual_axis_layer(node) if is_dual_axis_layer(node) else node

    def is_dual_axis_stack(node) -> bool:
        return isinstance(node, DualAxisTransformerStack)

    def replace_dual_axis_stack(node):
        return _to_export_dual_axis_stack(node) if is_dual_axis_stack(node) else node

    transformed = jax.tree_util.tree_map(replace_attention, model, is_leaf=is_attention)
    transformed = jax.tree_util.tree_map(
        replace_dual_axis_layer, transformed, is_leaf=is_dual_axis_layer
    )
    transformed = jax.tree_util.tree_map(
        replace_dual_axis_stack, transformed, is_leaf=is_dual_axis_stack
    )

    # Keep decoder branch-addition LayerNorms (`cond_conv + fb_conv -> cond_norm` and
    # `refine_h + refine_fb -> key_refine_norm`) as raw `eqx.nn.LayerNorm` so
    # `fp32_prenorm_sum_region` sees the direct `add -> [layout ->] layer_norm` chain and
    # keeps those islands in true FP32; wrap all FP16-lowered LayerNorms in ExportLayerNorm.
    fp32_protected_norm_ids: set[int] = set()

    def _collect_fp32_protected_norms(node):
        if isinstance(node, DualAxisConditionedDecoder):
            if node.fb_conv is not None and node.cond_norm is not None:
                fp32_protected_norm_ids.add(id(node.cond_norm))
            if node.key_refine_norm is not None:
                fp32_protected_norm_ids.add(id(node.key_refine_norm))
        return node

    jax.tree_util.tree_map(
        _collect_fp32_protected_norms,
        transformed,
        is_leaf=lambda n: isinstance(n, DualAxisConditionedDecoder),
    )

    def is_layer_norm_leaf(node) -> bool:
        return isinstance(node, (eqx.nn.LayerNorm, ExportLayerNorm))

    def replace_layer_norm(node):
        if isinstance(node, eqx.nn.LayerNorm) and id(node) not in fp32_protected_norm_ids:
            return ExportLayerNorm(node)
        return node

    transformed = jax.tree_util.tree_map(
        replace_layer_norm, transformed, is_leaf=is_layer_norm_leaf
    )
    return transformed


# -----------------------------------------------------------------------------
# Precision policy for Core ML's `common::add_fp16_cast`
# -----------------------------------------------------------------------------


def _root_function(op):
    block = op.enclosing_block
    while getattr(block, "outer_op", None) is not None:
        block = block.outer_op.enclosing_block
    return block


def fp32_input_region(function, *, fp32_dtype=None) -> set:
    """The ops reachable from ``function``'s inputs through fp32 values only.

    Starting at the inputs, an op joins the region when all its outputs are fp32
    tensors/scalars, and the walk continues through those outputs. A ``cast`` to
    fp16 (the stem's ``.astype(backbone_dtype)``) therefore ends the region.
    """
    if fp32_dtype is None:
        from coremltools.converters.mil.mil import types

        fp32_dtype = types.fp32

    region = set()
    stack = list(function.inputs.values())
    while stack:
        var = stack.pop()
        for op in var.child_ops:
            if op in region:
                continue
            if not op.outputs or any(out.dtype != fp32_dtype for out in op.outputs):
                continue
            region.add(op)
            stack.extend(op.outputs)
    return region


_FP32_LAYOUT_OPS = frozenset(
    {"transpose", "reshape", "squeeze", "expand_dims", "slice_by_index", "slice_by_size"}
)
_FP32_PROTECTED_CONSUMERS = frozenset({"layer_norm", "sigmoid"})


def _iter_block_ops(block):
    for op in getattr(block, "operations", ()):
        yield op
        for nested in getattr(op, "blocks", ()):
            yield from _iter_block_ops(nested)


def _get_binary_inputs(op):
    if isinstance(op.inputs, dict):
        return op.inputs.get("x"), op.inputs.get("y")
    in_list = list(op.inputs)
    return (in_list[0], in_list[1]) if len(in_list) >= 2 else (None, None)


def _is_fp32_const_value(var, expected: float, fp32_dtype) -> bool:
    if var is None or getattr(var, "dtype", None) != fp32_dtype:
        return False
    prod = getattr(var, "op", None)
    if prod is not None and prod.op_type != "const":
        return False
    val = getattr(var, "val", None)
    if val is None and prod is not None:
        val_input = prod.inputs.get("val") if isinstance(prod.inputs, dict) else None
        val = getattr(val_input, "val", val_input)
    if val is None:
        return False
    arr = np.asarray(val, dtype=np.float64)
    return arr.size > 0 and bool(np.all(arr == expected))


def _trace_fp32_cast_origin(var, fp32_dtype) -> tuple[bool, Optional[list]]:
    """Trace an fp32 ``add`` operand back through fp32 layout ops to an upcast or const.

    Returns ``(is_cast_origin, fp32_ops_on_path)`` where ``is_cast_origin`` is True iff
    the operand originates from a ``cast`` to fp32, and ``fp32_ops_on_path`` contains every
    fp32 op on the path (or ``None`` if the operand comes from a non-const/non-cast op).
    """
    ops: list = []
    cur = var
    visited: set = set()
    while cur is not None:
        prod = getattr(cur, "op", None)
        if prod is None:
            if getattr(cur, "val", None) is not None and getattr(cur, "dtype", None) == fp32_dtype:
                return False, ops
            return False, None
        if prod in visited:
            return False, None
        visited.add(prod)
        if not prod.outputs or any(out.dtype != fp32_dtype for out in prod.outputs):
            return False, None
        if prod.op_type == "const":
            return False, ops
        if prod.op_type == "cast":
            ops.append(prod)
            return True, ops
        if prod.op_type in _FP32_LAYOUT_OPS:
            ops.append(prod)
            # Follow the primary data tensor input (`x`)
            in_vars = prod.inputs.values() if isinstance(prod.inputs, dict) else prod.inputs
            cur = prod.inputs.get("x") if isinstance(prod.inputs, dict) else next(iter(in_vars), None)
            continue
        return False, None
    return False, None


def _match_decomposed_sigmoid(neg_op, src_var, fp32_dtype) -> list:
    """Match JAX's decomposed fp32 sigmoid ``1 / (1 + exp(-x))`` starting at negation."""
    if not neg_op.outputs or any(out.dtype != fp32_dtype for out in neg_op.outputs):
        return []
    is_neg = False
    if neg_op.op_type == "neg":
        x_in = neg_op.inputs.get("x") if isinstance(neg_op.inputs, dict) else next(iter(neg_op.inputs), None)
        is_neg = x_in is src_var
    elif neg_op.op_type == "sub":
        x_in, y_in = _get_binary_inputs(neg_op)
        is_neg = y_in is src_var and _is_fp32_const_value(x_in, 0.0, fp32_dtype)
    elif neg_op.op_type == "mul":
        x_in, y_in = _get_binary_inputs(neg_op)
        is_neg = (x_in is src_var and _is_fp32_const_value(y_in, -1.0, fp32_dtype)) or (
            y_in is src_var and _is_fp32_const_value(x_in, -1.0, fp32_dtype)
        )
    if not is_neg:
        return []

    matched: list = []
    neg_out = neg_op.outputs[0]
    for exp_op in getattr(neg_out, "child_ops", ()):
        if exp_op.op_type != "exp" or not exp_op.outputs or any(out.dtype != fp32_dtype for out in exp_op.outputs):
            continue
        exp_out = exp_op.outputs[0]
        for add1_op in getattr(exp_out, "child_ops", ()):
            if add1_op.op_type != "add" or not add1_op.outputs or any(out.dtype != fp32_dtype for out in add1_op.outputs):
                continue
            ax, ay = _get_binary_inputs(add1_op)
            if not (
                (ax is exp_out and _is_fp32_const_value(ay, 1.0, fp32_dtype))
                or (ay is exp_out and _is_fp32_const_value(ax, 1.0, fp32_dtype))
            ):
                continue
            add1_out = add1_op.outputs[0]
            for div_op in getattr(add1_out, "child_ops", ()):
                if not div_op.outputs or any(out.dtype != fp32_dtype for out in div_op.outputs):
                    continue
                if div_op.op_type == "real_div":
                    dx, dy = _get_binary_inputs(div_op)
                    if dy is add1_out and _is_fp32_const_value(dx, 1.0, fp32_dtype):
                        matched.extend((neg_op, exp_op, add1_op, div_op))
                elif div_op.op_type == "reciprocal":
                    matched.extend((neg_op, exp_op, add1_op, div_op))
    return matched


def _trace_fp32_protected_consumers(var, fp32_dtype) -> list:
    """Walk forward from an fp32 ``add`` output through fp32 layout ops to ``layer_norm``,
    fused ``sigmoid``, or JAX's decomposed ``1 / (1 + exp(-x))`` sigmoid chain."""
    matched: list = []
    stack = [(var, [])]
    visited: set = set()
    while stack:
        cur_var, path_ops = stack.pop()
        for child in getattr(cur_var, "child_ops", ()):
            if child in visited:
                continue
            visited.add(child)
            if not child.outputs or any(out.dtype != fp32_dtype for out in child.outputs):
                continue
            if child.op_type in _FP32_PROTECTED_CONSUMERS:
                matched.extend(path_ops)
                matched.append(child)
            elif child.op_type in ("sub", "neg", "mul"):
                sig_chain = _match_decomposed_sigmoid(child, cur_var, fp32_dtype)
                if sig_chain:
                    matched.extend(path_ops)
                    matched.extend(sig_chain)
            elif child.op_type in _FP32_LAYOUT_OPS:
                for out in child.outputs:
                    stack.append((out, [*path_ops, child]))
    return matched


def fp32_prenorm_sum_region(function, *, fp32_dtype=None) -> set:
    """FP32-promoted decoder branch additions feeding ``layer_norm`` or ``sigmoid``.

    Identifies the exact structural islands emitted by Arm B1 (``cond_conv + fb_conv -> cond_norm``)
    and Arm C (``refine_h + refine_fb -> key_refine_norm``, ``key_logits + delta -> sigmoid``
    in either fused ``sigmoid`` or JAX's decomposed ``1 / (1 + exp(-x))`` form):
    an fp32 ``add`` whose operands originate from fp16->fp32 ``cast`` (or constant-folded fp32 bias)
    with at least one ``cast`` operand, feeding an fp32 ``layer_norm`` or ``sigmoid`` chain.
    Empty on all legacy models (v1/v2 Dual-Axis and 1D Transformer without B1/Arm C).
    """
    if fp32_dtype is None:
        from coremltools.converters.mil.mil import types

        fp32_dtype = types.fp32

    region: set = set()
    for op in _iter_block_ops(function):
        if op.op_type != "add":
            continue
        if not op.outputs or any(out.dtype != fp32_dtype for out in op.outputs):
            continue
        x_var, y_var = _get_binary_inputs(op)
        if x_var is None or y_var is None:
            continue

        x_is_cast, x_ops = _trace_fp32_cast_origin(x_var, fp32_dtype)
        y_is_cast, y_ops = _trace_fp32_cast_origin(y_var, fp32_dtype)
        if x_ops is None or y_ops is None or not (x_is_cast or y_is_cast):
            continue

        downstream = _trace_fp32_protected_consumers(op.outputs[0], fp32_dtype)
        if not downstream:
            continue

        region.update(x_ops)
        region.update(y_ops)
        region.add(op)
        region.update(downstream)
    return region


def fp32_input_region_selector(*, fp32_dtype=None):
    """``op_selector`` for ``common::add_fp16_cast`` that keeps :func:`fp32_input_region`
    and :func:`fp32_prenorm_sum_region` in fp32.

    The region is computed on the first call, before the pass has changed
    anything; the pass then asks about the original ops of that graph.
    """
    regions = {}

    def select(op) -> bool:
        function = _root_function(op)
        key = id(function)
        if key not in regions:
            protected = fp32_input_region(
                function, fp32_dtype=fp32_dtype
            ) | fp32_prenorm_sum_region(function, fp32_dtype=fp32_dtype)
            regions[key] = (function, protected)
        return op not in regions[key][1]

    select.regions = regions  # for inspection in tests / logs
    return select
