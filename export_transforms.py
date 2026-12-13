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
     time (removing runtime ``gather`` ops), and Norm-AttnRes depth value/logit
     preparation uses the overflow-safe max-rescaled RMSNorm (dividing by
     ``max(max_c |v_c|, 1e-2)``) with pre-folded bounded channel gains
     ``1.0 + 0.5 * tanh(theta)`` so ``v^2`` never overflows float16 and zero
     runtime ``tanh`` ops are emitted.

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

from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from model import (
    BatchedSelfAttention,
    DualAxisLayer,
    DualAxisTransformerStack,
    SelfAttention,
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
    """Inference-only stand-in for ``SelfAttention`` / ``BatchedSelfAttention``.

    Built by :func:`prepare_model_for_coreml_export`; see the module docstring.
    Numerics follow the originals: projections in the model dtype, float16
    Q/K/V upcast to float32 for the attention itself, the result cast back.
    """

    query_proj: eqx.nn.Linear
    key_proj: eqx.nn.Linear
    value_proj: eqx.nn.Linear
    output_proj: eqx.nn.Linear
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    # True: inputs are (batch, seq, dim) like BatchedSelfAttention; False: (seq, dim).
    batched: bool = eqx.field(static=True)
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
        x = inputs if self.batched else inputs[None]
        batch, seq, _ = x.shape

        q = self._heads(self.query_proj, x)
        k = self._heads(self.key_proj, x)
        v = self._heads(self.value_proj, x)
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
            bias = attn_bias if (self.batched or attn_bias.ndim == 4) else attn_bias[None]
            scores = scores + bias.astype(compute_dtype)
        weights = jax.nn.softmax(scores, axis=-1)
        attn = jnp.einsum("bnts,bnsh->bnth", weights, v).astype(inputs.dtype)

        attn = jnp.transpose(attn, (0, 2, 1, 3)).reshape(batch, seq, self.num_heads * self.head_dim)
        out = attn @ jnp.transpose(self.output_proj.weight)
        return out if self.batched else out[0]


def _to_export_attention(module, rope_layout: str) -> ExportSelfAttention:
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
        batched=isinstance(module, BatchedSelfAttention),
        rope_layout=rope_layout,
    )


def attn_res_prepare_fp16_safe(
    v: jax.Array,
    query_matrix: jax.Array,
    gain: jax.Array,
    *,
    compute_dtype=jnp.float32,
) -> tuple[jax.Array, jax.Array]:
    """Overflow-safe FP16 Norm-AttnRes value + logit preparation for Core ML export.

    Algebraically identical to ``model._attn_res_prepare`` with pre-folded
    ``gain = 1.0 + 0.5 * tanh(theta)``:
        scale  = max(max_c |x_c|, 1e-2)
        z      = x / scale
        u      = z * rsqrt(mean(z^2) + (1e-2 / scale)^2)
        logits = matmul(u, query_matrix.T)
        value  = (u * gain).astype(v.dtype)

    Because ``|z| <= 1`` whenever ``max_c |x_c| >= 1e-2``, ``z^2`` never overflows
    float16 even when raw activations exceed ``|v| = 256`` (where naive ``v^2 > 65504``
    overflows fp16 to ``inf``), and ``(1e-2 / scale)^2 == 1.0`` when ``x == 0``
    (avoiding subnormal flush-to-zero in ``rsqrt``) while cleanly underflowing to 0
    without intermediate ``inf`` when ``scale`` is large. Passing
    ``compute_dtype=jnp.float16`` lets tests exercise the exact production formula
    under pure FP16 arithmetic matching Core ML's ``common::add_fp16_cast`` lowering.
    """
    x = v.astype(compute_dtype)
    eps = jnp.asarray(1e-2, dtype=compute_dtype)
    scale = jnp.maximum(jnp.max(jnp.abs(x), axis=-1, keepdims=True), eps)
    z = x / scale
    u = z * jax.lax.rsqrt(
        jnp.mean(z * z, axis=-1, keepdims=True) + jnp.square(eps / scale)
    )
    logits = jnp.matmul(u, jnp.transpose(query_matrix.astype(compute_dtype)))
    value = (u * gain.astype(compute_dtype)).astype(v.dtype)
    return value, logits


class ExportDualAxisLayer(eqx.Module):
    """Inference-only stand-in for ``DualAxisLayer`` with pre-materialized ``freq_rel_bias``.

    Replaces the runtime ``freq_rel_bias[:, rel_idx]`` gather with a static
    ``(num_heads, num_keys, num_keys)`` table computed once at export time so
    StableHLO / Core ML see a plain additive bias constant with zero ``gather`` ops.
    """

    freq_attn_norm: eqx.nn.LayerNorm
    freq_attn: eqx.Module
    freq_bias_matrix: Optional[jax.Array]
    freq_ffn_norm: Optional[eqx.nn.LayerNorm]
    freq_ffn: Optional[eqx.Module]
    time_attn_norm: eqx.nn.LayerNorm
    time_attn: eqx.Module
    time_ffn_norm: eqx.nn.LayerNorm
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

        freq_bias = None if self.freq_bias_matrix is None else self.freq_bias_matrix[None, :, :, :]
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
        d_ff: Optional[jax.Array] = None
        if self.freq_ffn is not None:
            if self.freq_ffn_norm is None:
                raise ValueError("ExportDualAxisLayer.freq_ffn is set without freq_ffn_norm")
            d_ff = self.freq_ffn(
                _layer_norm_3d(self.freq_ffn_norm, h),
                enable_dropout=False,
                key=k_ff,
            )
            h = h + d_ff
        elif self.freq_ffn_norm is not None:
            raise ValueError("ExportDualAxisLayer.freq_ffn_norm is set without freq_ffn")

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
            delta_freq = (
                d_fa.astype(jnp.float32)
                if d_ff is None
                else d_fa.astype(jnp.float32) + d_ff.astype(jnp.float32)
            )
            delta_time = jnp.transpose(
                d_ta.astype(jnp.float32) + d_tf.astype(jnp.float32), (1, 0, 2)
            )
            return (delta_freq + delta_time).astype(inputs.dtype)
        return jnp.transpose(h_kt + d_tf, (1, 0, 2))


class ExportDualAxisTransformerStack(eqx.Module):
    """Inference-only stand-in for v2 ``DualAxisTransformerStack`` (Norm-AttnRes).

    Uses :func:`attn_res_prepare_fp16_safe` with pre-folded ``value_gains``
    (``1.0 + 0.5 * tanh(theta)``) and pre-stacked ``query_matrix`` so depth-wise
    Norm-AttnRes values and logits stay overflow-free when Core ML lowers the
    post-STFT graph to float16 with zero runtime ``tanh``/``gather``/rank-5+ ops.
    """

    freq_pos_emb: jax.Array
    layers: eqx.Module
    query_matrix: jax.Array
    value_gains: tuple[jax.Array, ...]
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
        if len(self.value_gains) != self.num_layers + 1:
            raise ValueError(
                f"ExportDualAxisTransformerStack requires {self.num_layers + 1} "
                f"value_gains leaves, got {len(self.value_gains)}"
            )
        v0 = inputs + self.freq_pos_emb[None, :, :].astype(inputs.dtype)
        dynamic_layers, static_layer = eqx.partition(self.layers, eqx.is_inexact_array)

        if key is None:
            layer_keys = None
        else:
            layer_keys = jnp.stack(_split_key(key, num=self.num_layers))

        v0_val, v0_logits = attn_res_prepare_fp16_safe(v0, self.query_matrix, self.value_gains[0])
        depth_values: list[jax.Array] = [v0_val]
        depth_logits: list[tuple[int, jax.Array]] = [(0, v0_logits)]
        for i in range(self.num_layers):
            if i == 0:
                h_in = v0
            else:
                q_idx = i - 1
                logits_i = jnp.stack(
                    [dl[..., q_idx - offset] for offset, dl in depth_logits],
                    axis=0,
                )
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
            delta_val, delta_logits = attn_res_prepare_fp16_safe(
                delta, self.query_matrix[i:], self.value_gains[i + 1]
            )
            depth_values.append(delta_val)
            depth_logits.append((i, delta_logits))

        final_q_idx = self.num_layers - 1
        final_logits = jnp.stack(
            [dl[..., final_q_idx - offset] for offset, dl in depth_logits],
            axis=0,
        )
        return _attn_res_weighted_sum(tuple(depth_values), final_logits)


def _to_export_dual_axis_layer(module: DualAxisLayer) -> ExportDualAxisLayer:
    freq_bias_matrix = None
    if module.freq_rel_bias is not None:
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
    if (
        module.depth_attn_value_gains is None
        or len(module.depth_attn_value_gains) != int(module.num_layers) + 1
    ):
        raise ValueError(
            f"DualAxisTransformerStack v2 requires {int(module.num_layers) + 1} "
            f"depth_attn_value_gains leaves, got "
            f"{None if module.depth_attn_value_gains is None else len(module.depth_attn_value_gains)}"
        )
    value_gains = tuple(
        (
            jnp.asarray(1.0, dtype=jnp.float32)
            + jnp.asarray(0.5, dtype=jnp.float32) * jnp.tanh(g.astype(jnp.float32))
        )
        for g in module.depth_attn_value_gains
    )
    return ExportDualAxisTransformerStack(
        freq_pos_emb=module.freq_pos_emb,
        layers=module.layers,
        query_matrix=jnp.stack(module.depth_attn_queries, axis=0),
        value_gains=value_gains,
        num_layers=int(module.num_layers),
        num_keys=int(module.num_keys),
        hidden_dim=int(module.hidden_dim),
        dual_axis_version=int(module.dual_axis_version),
    )


def prepare_model_for_coreml_export(model, *, rope_layout: str = "half"):
    """Return ``model`` rewritten for lean, fp16-safe Core ML export.

    Replaces every attention block with :class:`ExportSelfAttention`, pre-materializes
    Dual-Axis v2 ``freq_rel_bias`` tables via :class:`ExportDualAxisLayer`, and swaps
    Dual-Axis v2 AttnRes stacks to :class:`ExportDualAxisTransformerStack` (scale-invariant
    fp16-safe RMSNorm). The input model is not modified. ``rope_layout="interleaved"``
    keeps the original Q/K weights and RoPE and only switches attention to einsums.
    """
    if rope_layout not in ("half", "interleaved"):
        raise ValueError(f"Unknown rope_layout {rope_layout!r}")

    def is_attention(node) -> bool:
        return isinstance(node, (SelfAttention, BatchedSelfAttention))

    def replace_attention(node):
        return _to_export_attention(node, rope_layout) if is_attention(node) else node

    def is_dual_axis_layer_with_bias(node) -> bool:
        return isinstance(node, DualAxisLayer) and node.freq_rel_bias is not None

    def replace_dual_axis_layer(node):
        return _to_export_dual_axis_layer(node) if is_dual_axis_layer_with_bias(node) else node

    def is_dual_axis_stack_v2(node) -> bool:
        return isinstance(node, DualAxisTransformerStack) and node.depth_attn_queries is not None

    def replace_dual_axis_stack(node):
        return _to_export_dual_axis_stack(node) if is_dual_axis_stack_v2(node) else node

    transformed = jax.tree_util.tree_map(replace_attention, model, is_leaf=is_attention)
    transformed = jax.tree_util.tree_map(
        replace_dual_axis_layer, transformed, is_leaf=is_dual_axis_layer_with_bias
    )
    transformed = jax.tree_util.tree_map(
        replace_dual_axis_stack, transformed, is_leaf=is_dual_axis_stack_v2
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
