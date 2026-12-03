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
     rank-5 grouped-query reshapes/transposes. The einsum form still fuses to
     Core ML's ``scaled_dot_product_attention``.
   * Interleaved RoPE (pairs ``(2i, 2i+1)``) becomes rotate-half RoPE (pairs
     ``(i, i + head_dim/2)``) after permuting each head's query/key projection
     rows to evens-then-odds. Rotating the permuted vector is the permuted
     rotation of the original one, and ``q . k`` is invariant under applying
     the same permutation to both, so attention is unchanged. This removes the
     stride-2 slices and the rank-5 stack/concat of the interleaved form.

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

from model import BatchedSelfAttention, SelfAttention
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
        key=None,
        enable_dropout: bool = False,
        attention_implementation: Optional[str] = None,
        unroll: bool = False,
    ) -> jax.Array:
        del key, attention_implementation, unroll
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

        # Same precision policy as the training modules.
        compute_dtype = jnp.float32 if q.dtype == jnp.float16 else q.dtype
        q, k, v = (t.astype(compute_dtype) for t in (q, k, v))
        scale = jnp.asarray(1.0 / np.sqrt(self.head_dim), dtype=compute_dtype)
        weights = jax.nn.softmax(jnp.einsum("bnth,bnsh->bnts", q, k) * scale, axis=-1)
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


def prepare_model_for_coreml_export(model, *, rope_layout: str = "half"):
    """Return ``model`` with every attention block replaced by :class:`ExportSelfAttention`.

    The input model is not modified. ``rope_layout="interleaved"`` keeps the
    original weights and RoPE and only switches the attention to einsums.
    """
    if rope_layout not in ("half", "interleaved"):
        raise ValueError(f"Unknown rope_layout {rope_layout!r}")

    def is_attention(node) -> bool:
        return isinstance(node, (SelfAttention, BatchedSelfAttention))

    def replace(node):
        return _to_export_attention(node, rope_layout) if is_attention(node) else node

    return jax.tree_util.tree_map(replace, model, is_leaf=is_attention)


# -----------------------------------------------------------------------------
# Precision policy for Core ML's `common::add_fp16_cast`
# -----------------------------------------------------------------------------


def _root_function(op):
    block = op.enclosing_block
    while getattr(block, "outer_op", None) is not None:
        block = block.outer_op.enclosing_block
    return block


def fp32_input_region(function) -> set:
    """The ops reachable from ``function``'s inputs through fp32 values only.

    Starting at the inputs, an op joins the region when all its outputs are fp32
    tensors/scalars, and the walk continues through those outputs. A ``cast`` to
    fp16 (the stem's ``.astype(backbone_dtype)``) therefore ends the region.
    """
    from coremltools.converters.mil.mil import types

    region = set()
    stack = list(function.inputs.values())
    while stack:
        var = stack.pop()
        for op in var.child_ops:
            if op in region:
                continue
            if not op.outputs or any(out.dtype != types.fp32 for out in op.outputs):
                continue
            region.add(op)
            stack.extend(op.outputs)
    return region


def fp32_input_region_selector():
    """``op_selector`` for ``common::add_fp16_cast`` that keeps :func:`fp32_input_region` in fp32.

    The region is computed on the first call, before the pass has changed
    anything; the pass then asks about the original ops of that graph.
    """
    regions = {}

    def select(op) -> bool:
        function = _root_function(op)
        key = id(function)
        if key not in regions:
            regions[key] = (function, fp32_input_region(function))
        return op not in regions[key][1]

    select.regions = regions  # for inspection in tests / logs
    return select
