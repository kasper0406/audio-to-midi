"""NorMuon: Neuron-wise Normalized Muon optimizer for JAX / Optax.

Implements NorMuon (*NorMuon: Making Muon more efficient and scalable*,
arXiv:2510.05491) on top of Optax's ``optax.contrib.scale_by_muon`` so that
first-moment Nesterov momentum, 5-step Newton-Schulz orthogonalization,
``MuonDimensionNumbers`` routing, consistent-RMS shape scaling, and the paired
AdamW partition are reused directly without duplication.

Algorithm (per matrix slice defined by ``MuonDimensionNumbers``):
  1. ``O_t = NS_k(mu_hat_t)`` via ``optax.contrib.scale_by_muon``.
  2. Per-output-neuron mean squared update across ``reduction_axes``:
       ``v_mean = mean(O_t^2, axis=reduction_axes, keepdims=True)``
  3. Per-slice pre-normalization Frobenius norm (batch axes NOT reduced):
       ``||O_t||_F = sqrt(sum(v_mean * |reduction_axes|, axis=output_axes, keepdims=True))``
  4. Neuron-wise second-moment EMA (stored in FP32):
       ``v_t = beta2 * v_{t-1} + (1 - beta2) * v_mean``
  5. Neuron-wise inverse-RMS scaling & exact per-slice Frobenius norm preservation:
       ``step_size = 1 / (sqrt(v_t) + eps)``
       ``||O'_t||_F = sqrt(sum((sqrt(v_mean * |reduction_axes|) * step_size)^2, axis=output_axes, keepdims=True))``
       ``O_final = O_t * (step_size * (||O_t||_F / ||O'_t||_F))`` (exact zero if ``||O'_t||_F == 0``)
  6. Shape scaling (``consistent_rms=0.2`` -> ``0.2 * sqrt(max(fan_in, fan_out))``),
     decoupled weight decay, and learning-rate scaling.

Note on RMS scaling vs literal Algorithm 1:
  Preserving ``||O_t||_F`` and applying Optax's ``consistent_rms=0.2`` shape
  multiplier gives elementwise RMS ``0.2 * ||O_t||_F / sqrt(min(m, n))``. This
  matches the authors' norm-preservation formulation and guarantees exact parity
  with ``optax.contrib.muon(..., consistent_rms=0.2)`` under uniform neuron
  norms, coinciding with literal Algorithm 1's ``0.2`` RMS whenever
  ``||O_t||_F == sqrt(min(m, n))``.

Note on zero initialization of ``v_t``:
  At every step ``t >= 1``, ``v_t = (1 - beta2^t) * v_hat_t`` where the bias
  factor ``(1 - beta2^t)`` is uniform across all output neurons in a matrix
  slice. In the regime ``sqrt(v_t) >> eps``, ``(1 - beta2^t)^{-1/2}`` cancels
  algebraically inside the per-slice Frobenius norm-preservation ratio
  ``step_size * (||O_t||_F / ||O'_t||_F)``; near the ``eps`` stabilization floor
  (``sqrt(v_t) <= eps``), the ``+ eps`` denominator follows Algorithm 1 and the
  authors' reference implementation directly while keeping zero-update slices
  at exact zero without ``NaN``.
"""

from __future__ import annotations

import functools
import inspect
import math
from typing import Any, Callable, Literal, NamedTuple, Optional, Sequence, Union

import jax
import jax.numpy as jnp
import optax
from optax._src import base
from optax.contrib import _muon as _optax_muon
from optax.transforms import _masking

DEFAULT_NORMUON_BETA2: float = 0.95
DEFAULT_NORMUON_EPS: float = 1e-10
_DEFAULT_NS_COEFFS = getattr(_optax_muon, "_DEFAULT_NS_COEFFS", (3.4445, -4.7750, 2.0315))
_NS_COEFFS_PRESET_DICT = getattr(
    _optax_muon,
    "_NS_COEFFS_PRESET_DICT",
    {"standard": _DEFAULT_NS_COEFFS},
)
_SCALE_BY_MUON_PARAMS = frozenset(inspect.signature(optax.contrib.scale_by_muon).parameters)

WeightDimNumOrFn = Union[
    optax.contrib.MuonDimensionNumbers,
    base.Params,
    Callable[[base.Params], Any],
]


def _is_weight_dim_nums(x: Any) -> bool:
    return isinstance(x, optax.contrib.MuonDimensionNumbers)


def validate_normuon_beta2(beta2: float) -> float:
    """Validate NorMuon's neuron-wise second-moment EMA decay ``beta2`` in ``[0.0, 1.0)``."""
    if (
        isinstance(beta2, bool)
        or not isinstance(beta2, (int, float))
        or not math.isfinite(beta2)
        or not (0.0 <= float(beta2) < 1.0)
    ):
        raise ValueError(
            f"normuon beta2 must be finite and in [0.0, 1.0), got {beta2!r}"
        )
    return float(beta2)


def validate_normuon_eps(eps: float) -> float:
    """Validate NorMuon's numerical stability floor ``eps > 0``."""
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(eps)
        or float(eps) <= 0.0
    ):
        raise ValueError(f"normuon eps must be finite and > 0, got {eps!r}")
    return float(eps)


def _normalize_axes(
    x: jax.Array, dim_nums: optax.contrib.MuonDimensionNumbers
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Normalize ``MuonDimensionNumbers`` axes to validated non-negative tuples."""
    if x.ndim < 2:
        raise ValueError(
            f"NorMuon parameters must have rank >= 2, got ndim={x.ndim} for shape={x.shape}"
        )
    red_raw = (
        (dim_nums.reduction_axis,)
        if isinstance(dim_nums.reduction_axis, int)
        else tuple(dim_nums.reduction_axis)
    )
    out_raw = (
        (dim_nums.output_axis,)
        if isinstance(dim_nums.output_axis, int)
        else tuple(dim_nums.output_axis)
    )
    if not red_raw or not out_raw:
        raise ValueError(
            f"reduction_axis and output_axis must be non-empty, got {dim_nums!r}"
        )
    for ax in red_raw + out_raw:
        if isinstance(ax, bool) or not isinstance(ax, int):
            raise ValueError(f"Axis must be an int, got {ax!r} in {dim_nums!r}")
        if ax < -x.ndim or ax >= x.ndim:
            raise ValueError(
                f"Axis {ax} out of bounds for shape {x.shape} ({dim_nums!r})"
            )
    reduction_axes = tuple(ax % x.ndim for ax in red_raw)
    output_axes = tuple(ax % x.ndim for ax in out_raw)
    if len(set(reduction_axes)) != len(reduction_axes):
        raise ValueError(
            f"Duplicate axes in reduction_axis={reduction_axes} ({dim_nums!r})"
        )
    if len(set(output_axes)) != len(output_axes):
        raise ValueError(
            f"Duplicate axes in output_axis={output_axes} ({dim_nums!r})"
        )
    if set(reduction_axes) & set(output_axes):
        raise ValueError(
            f"Normalized reduction_axes {reduction_axes} and output_axes {output_axes} "
            f"must be disjoint for shape {x.shape} ({dim_nums!r})"
        )
    return reduction_axes, output_axes


def _resolve_weight_dim_nums(
    tree: Any,
    weight_dimension_numbers: WeightDimNumOrFn | None,
) -> Any:
    """Resolve ``weight_dimension_numbers`` to match ``tree`` (including ``MaskedNode`` leaves)."""
    if weight_dimension_numbers is None:
        default_dn = optax.contrib.MuonDimensionNumbers()
        return jax.tree.map(lambda _: default_dn, tree)
    dim_nums = (
        weight_dimension_numbers(tree)
        if callable(weight_dimension_numbers)
        else weight_dimension_numbers
    )

    def _expand(dn, subtree):
        return jax.tree.map(lambda _: dn, subtree)

    return jax.tree.map(
        _expand,
        dim_nums,
        tree,
        is_leaf=lambda x: x is None or _is_weight_dim_nums(x),
    )


def _scale_by_shape(
    weight_dimension_numbers: WeightDimNumOrFn | None = None,
    consistent_rms: jax.typing.ArrayLike | None = None,
) -> base.GradientTransformation:
    """Apply Optax Muon shape scaling (``consistent_rms`` or width transfer)."""
    optax_scale_by_shape = getattr(_optax_muon, "scale_by_shape", None)
    if optax_scale_by_shape is not None and weight_dimension_numbers is not None:
        return optax_scale_by_shape(
            weight_dimension_numbers=weight_dimension_numbers,
            consistent_rms=consistent_rms,
        )

    def _scale_leaf(update: jax.Array, dim_nums: optax.contrib.MuonDimensionNumbers | None):
        if dim_nums is None:
            return update
        reduction_axes, output_axes = _normalize_axes(update, dim_nums)
        fan_in = math.prod(update.shape[ax] for ax in reduction_axes)
        fan_out = math.prod(update.shape[ax] for ax in output_axes)
        if consistent_rms is not None:
            scale = jnp.sqrt(jnp.maximum(fan_in, fan_out)) * consistent_rms
        else:
            scale = jnp.sqrt(jnp.maximum(1.0, fan_out / max(1, fan_in)))
        return scale * update

    def update_fn(updates, state, params=None):
        del params
        resolved = _resolve_weight_dim_nums(updates, weight_dimension_numbers)
        scaled = jax.tree.map(
            _scale_leaf,
            updates,
            resolved,
            is_leaf=lambda x: x is None or _is_weight_dim_nums(x),
        )
        return scaled, state

    return base.GradientTransformation(base.init_empty_state, update_fn)


class _LeafPair:
    """Internal non-PyTree container to split per-leaf (update, second_moment) outputs safely."""

    __slots__ = ("update", "second_moment")

    def __init__(self, update: jax.Array, second_moment: jax.Array) -> None:
        self.update = update
        self.second_moment = second_moment


class NorMuonVarianceState(NamedTuple):
    """State for NorMuon's per-output-neuron second-moment EMA."""

    second_moment: base.Updates


def scale_by_normuon_variance(
    beta2: float = DEFAULT_NORMUON_BETA2,
    eps: float = DEFAULT_NORMUON_EPS,
    v_dtype: jax.typing.DTypeLike = jnp.float32,
    *,
    weight_dimension_numbers: WeightDimNumOrFn | None = None,
) -> base.GradientTransformation:
    """Neuron-wise second-moment normalization with exact per-slice Frobenius norm preservation.

    For each tensor leaf with ``MuonDimensionNumbers(reduction_axis, output_axis)``:
      - ``reduction_axes`` are reduced to track one adaptive scalar per output neuron
        (e.g. ``(out, 1)`` for 2D ``(out, in)``, ``(L, out, 1)`` for stacked ``(L, out, in)``,
        ``(E, L, out, 1)`` for ensemble+stacked ``(E, L, out, in)``, and ``(out, 1, 1, 1)``
        for 4D Conv2d ``(out, in, kh, kw)``).
      - All remaining axes (implicit batch axes such as stacked layer ``L`` or ensemble ``E``)
        are NEVER reduced, so every matrix slice normalizes and preserves its own Frobenius
        norm completely independently.
      - All second-moment and norm arithmetic executes in FP32; the state buffer is stored in
        ``v_dtype`` (default ``jnp.float32``).
    """
    beta2_val = validate_normuon_beta2(beta2)
    eps_val = validate_normuon_eps(eps)
    v_dtype_canon = jnp.dtype(v_dtype)

    def _init_leaf(param: jax.Array, dim_nums: optax.contrib.MuonDimensionNumbers | None):
        if dim_nums is None:
            return jnp.zeros((), dtype=v_dtype_canon)
        reduction_axes, _ = _normalize_axes(param, dim_nums)
        buf_shape = tuple(
            1 if ax in reduction_axes else dim
            for ax, dim in enumerate(param.shape)
        )
        return jnp.zeros(buf_shape, dtype=v_dtype_canon)

    def init_fn(params):
        resolved = _resolve_weight_dim_nums(params, weight_dimension_numbers)
        second_moment = jax.tree.map(
            _init_leaf,
            params,
            resolved,
            is_leaf=lambda x: x is None or _is_weight_dim_nums(x),
        )
        return NorMuonVarianceState(second_moment=second_moment)

    def _update_leaf(
        update: jax.Array,
        v_prev: jax.Array,
        dim_nums: optax.contrib.MuonDimensionNumbers | None,
    ) -> _LeafPair:
        if dim_nums is None:
            return _LeafPair(update, v_prev)
        reduction_axes, output_axes = _normalize_axes(update, dim_nums)
        red_dim_size = math.prod(update.shape[ax] for ax in reduction_axes)
        if red_dim_size == 0 or update.size == 0:
            return _LeafPair(update, v_prev)

        orig_dtype = update.dtype
        u_f32 = update.astype(jnp.float32)
        v_prev_f32 = v_prev.astype(jnp.float32)
        beta2_f32 = jnp.float32(beta2_val)
        one_minus_beta2_f32 = jnp.float32(1.0 - beta2_val)
        eps_f32 = jnp.float32(eps_val)

        # Per-output-neuron squared norm and mean squared update across reduction (input) axes.
        # Compute row_sq_sum directly before dividing by red_dim_size so sparse tiny slices
        # (e.g. a single 1e-18 entry in a 128-wide row) do not flush to zero on FTZ backends.
        row_sq_sum = jnp.sum(jnp.square(u_f32), axis=reduction_axes, keepdims=True)
        v_mean = row_sq_sum / jnp.float32(red_dim_size)

        # Per-slice pre-scaling Frobenius norm (sum across output_axes; batch axes preserved).
        v_norm = jnp.sqrt(jnp.sum(row_sq_sum, axis=output_axes, keepdims=True))

        # Per-output-neuron second-moment EMA.
        v_new = beta2_f32 * v_prev_f32 + one_minus_beta2_f32 * v_mean

        # Inverse-RMS per-neuron step multiplier matching Algorithm 1: 1 / (sqrt(v_t) + eps).
        step_size = jnp.float32(1.0) / (jnp.sqrt(jnp.maximum(v_new, jnp.float32(0.0))) + eps_f32)

        # Per-slice post-scaling Frobenius norm ||u_f32 * step_size||_F.
        # Multiplying row_norm by step_size before squaring avoids intermediate overflow.
        scaled_row_norm = jnp.sqrt(row_sq_sum) * step_size
        v_norm_new = jnp.sqrt(
            jnp.sum(jnp.square(scaled_row_norm), axis=output_axes, keepdims=True)
        )

        # Zero-specific safe denominator preserves exact Frobenius norm even for tiny nonzero
        # slices (v_norm_new < eps) while mapping exact-zero slices cleanly to 0.
        nonzero_slice = v_norm_new > jnp.float32(0.0)
        safe_v_norm_new = jnp.where(nonzero_slice, v_norm_new, jnp.float32(1.0))
        norm_ratio = jnp.where(nonzero_slice, v_norm / safe_v_norm_new, jnp.float32(0.0))
        final_scale = step_size * norm_ratio
        out = (u_f32 * final_scale).astype(orig_dtype)
        return _LeafPair(out, v_new.astype(v_dtype_canon))

    def update_fn(updates, state: NorMuonVarianceState, params=None):
        del params
        resolved = _resolve_weight_dim_nums(updates, weight_dimension_numbers)

        # Map each leaf to a _LeafPair and split back into two parallel PyTrees.
        pairs = jax.tree.map(
            _update_leaf,
            updates,
            state.second_moment,
            resolved,
            is_leaf=lambda x: x is None or _is_weight_dim_nums(x),
        )
        new_updates = jax.tree.map(lambda p: p.update, pairs)
        new_second_moment = jax.tree.map(lambda p: p.second_moment, pairs)
        return new_updates, NorMuonVarianceState(second_moment=new_second_moment)

    return base.GradientTransformation(init_fn, update_fn)


def _resolve_ns_coeffs(ns_coeffs):
    if isinstance(ns_coeffs, str):
        if ns_coeffs not in _NS_COEFFS_PRESET_DICT:
            raise ValueError(f"Unknown ns_coeff preset string: {ns_coeffs!r}")
        return _NS_COEFFS_PRESET_DICT[ns_coeffs]
    return ns_coeffs


def _build_scale_by_muon(
    *,
    ns_coeffs,
    ns_steps: jax.typing.ArrayLike,
    beta: jax.typing.ArrayLike,
    eps: jax.typing.ArrayLike,
    mu_dtype: Optional[jax.typing.DTypeLike],
    nesterov: bool,
    adaptive: bool,
    preconditioning: Literal["frobenius", "spectral", "aol", "schatten"],
    weight_dimension_numbers: WeightDimNumOrFn | None,
) -> base.GradientTransformation:
    if adaptive:
        raise ValueError(
            "adaptive=True is not supported by NorMuon because Optax's adaptive dual-norm "
            "scaling reduces across the entire tensor leaf and couples batched layer/ensemble "
            "slices; pass adaptive=False."
        )
    kwargs: dict[str, Any] = {
        "ns_coeffs": _resolve_ns_coeffs(ns_coeffs),
        "ns_steps": ns_steps,
        "beta": beta,
        "eps": eps,
        "mu_dtype": mu_dtype,
        "nesterov": nesterov,
        "adaptive": False,
        "weight_dimension_numbers": weight_dimension_numbers,
    }
    if "preconditioning" in _SCALE_BY_MUON_PARAMS:
        kwargs["preconditioning"] = preconditioning
    elif preconditioning != "frobenius":
        raise ValueError(
            f"Installed optax.contrib.scale_by_muon does not support preconditioning={preconditioning!r}"
        )
    return optax.contrib.scale_by_muon(**kwargs)


def scale_by_normuon(
    ns_coeffs: Union[
        tuple[jax.typing.ArrayLike, jax.typing.ArrayLike, jax.typing.ArrayLike],
        Sequence[tuple[jax.typing.ArrayLike, jax.typing.ArrayLike, jax.typing.ArrayLike]],
        str,
    ] = _DEFAULT_NS_COEFFS,
    ns_steps: jax.typing.ArrayLike = 5,
    beta: jax.typing.ArrayLike = 0.95,
    beta2: float = DEFAULT_NORMUON_BETA2,
    eps: jax.typing.ArrayLike = 1e-8,
    normuon_eps: float = DEFAULT_NORMUON_EPS,
    mu_dtype: Optional[jax.typing.DTypeLike] = None,
    v_dtype: jax.typing.DTypeLike = jnp.float32,
    *,
    nesterov: bool = True,
    adaptive: bool = False,
    preconditioning: Literal["frobenius", "spectral", "aol", "schatten"] = "frobenius",
    weight_dimension_numbers: WeightDimNumOrFn | None = None,
    consistent_rms: jax.typing.ArrayLike | None = None,
) -> base.GradientTransformation:
    """Rescale updates according to NorMuon (Muon orthogonalization + neuron-wise normalization).

    When ``consistent_rms`` is provided (e.g. ``0.2``), also chains shape scaling so
    the output matches ``optax.contrib.muon(..., consistent_rms=0.2)``'s exact per-matrix
    RMS scale whenever output neurons have uniform norms.
    """
    resolved_dn_fn = functools.partial(
        _resolve_weight_dim_nums,
        weight_dimension_numbers=weight_dimension_numbers,
    )
    transforms = [
        _build_scale_by_muon(
            ns_coeffs=ns_coeffs,
            ns_steps=ns_steps,
            beta=beta,
            eps=eps,
            mu_dtype=mu_dtype,
            nesterov=nesterov,
            adaptive=adaptive,
            preconditioning=preconditioning,
            weight_dimension_numbers=resolved_dn_fn,
        ),
        scale_by_normuon_variance(
            beta2=beta2,
            eps=normuon_eps,
            v_dtype=v_dtype,
            weight_dimension_numbers=resolved_dn_fn,
        ),
    ]
    if consistent_rms is not None:
        transforms.append(
            _scale_by_shape(
                weight_dimension_numbers=resolved_dn_fn,
                consistent_rms=consistent_rms,
            )
        )
    return optax.chain(*transforms)


def normuon(
    learning_rate: base.ScalarOrSchedule,
    ns_coeffs: Union[
        tuple[jax.typing.ArrayLike, jax.typing.ArrayLike, jax.typing.ArrayLike],
        Sequence[tuple[jax.typing.ArrayLike, jax.typing.ArrayLike, jax.typing.ArrayLike]],
        str,
    ] = _DEFAULT_NS_COEFFS,
    ns_steps: jax.typing.ArrayLike = 5,
    beta: jax.typing.ArrayLike = 0.95,
    beta2: float = DEFAULT_NORMUON_BETA2,
    eps: jax.typing.ArrayLike = 1e-8,
    normuon_eps: float = DEFAULT_NORMUON_EPS,
    weight_decay: jax.typing.ArrayLike = 0.0,
    weight_decay_mask: Optional[Union[Any, Callable[[base.Params], Any]]] = None,
    mu_dtype: Optional[jax.typing.DTypeLike] = None,
    v_dtype: jax.typing.DTypeLike = jnp.float32,
    *,
    nesterov: bool = True,
    adaptive: bool = False,
    preconditioning: Literal["frobenius", "spectral", "aol", "schatten"] = "frobenius",
    adam_b1: jax.typing.ArrayLike = 0.9,
    adam_b2: jax.typing.ArrayLike = 0.999,
    adam_eps_root: jax.typing.ArrayLike = 0.0,
    adam_weight_decay: jax.typing.ArrayLike = 0.0,
    adam_learning_rate: base.ScalarOrSchedule | None = None,
    muon_weight_dimension_numbers: WeightDimNumOrFn | None = None,
    consistent_rms: jax.typing.ArrayLike | None = None,
) -> base.GradientTransformation:
    """Drop-in NorMuon replacement for ``optax.contrib.muon``.

    Partitions parameters identically to ``optax.contrib.muon``:
      - ``'muon'`` partition: ``scale_by_muon`` -> ``scale_by_normuon_variance`` ->
        ``scale_by_shape`` -> ``add_decayed_weights`` -> ``scale_by_learning_rate``.
      - ``'adam'`` partition: ``optax.adamw`` with identical hyperparameters.

    Because ``scale_by_muon`` remains at index 0 of the ``'muon'`` chain,
    ``opt_state`` keeps Optax's ``MuonState`` at the exact same PyTree path as
    ``optax.contrib.muon``, preserving ``train.py`` telemetry (``is_muon_opt_state``,
    ``build_muon_telemetry_flags``) and checkpoint-resume schedule-count restoration
    (``train.py`` persists model params/state/EMA + schedule counts and reinitializes
    optimizer momentum/variance buffers on resume, identically to ``muon``).
    """
    validate_normuon_beta2(beta2)
    validate_normuon_eps(normuon_eps)

    if adam_learning_rate is None:
        adam_learning_rate = learning_rate

    ns_coeffs_ = _resolve_ns_coeffs(ns_coeffs)

    if muon_weight_dimension_numbers is None:
        param_labels = lambda params: jax.tree.map(
            lambda x: "muon" if x.ndim == 2 else "adam", params
        )
        resolved_spec: WeightDimNumOrFn = optax.contrib.MuonDimensionNumbers()
    else:
        resolved_spec = muon_weight_dimension_numbers

        def param_labels(params):
            dim_nums = (
                resolved_spec(params) if callable(resolved_spec) else resolved_spec
            )
            populate_subtree = lambda dim_num, x: jax.tree.map(
                lambda _: "muon" if dim_num is not None else "adam", x
            )
            return jax.tree.map(
                populate_subtree,
                dim_nums,
                params,
                is_leaf=lambda x: x is None or _is_weight_dim_nums(x),
            )

    def muon_weight_dim_nums_fn(params):
        dim_nums = (
            resolved_spec(params) if callable(resolved_spec) else resolved_spec
        )
        mask = jax.tree.map(lambda label: label == "muon", param_labels(params))
        is_leaf = lambda x: (
            x is None
            or _is_weight_dim_nums(x)
            or isinstance(x, _masking.MaskedNode)
        )
        populate_subtree = lambda dn, submask: jax.tree.map(
            lambda m: dn if m else _masking.MaskedNode(), submask
        )
        return jax.tree.map(populate_subtree, dim_nums, mask, is_leaf=is_leaf)

    return optax.partition(
        transforms={
            "muon": optax.chain(
                _build_scale_by_muon(
                    ns_coeffs=ns_coeffs_,
                    ns_steps=ns_steps,
                    beta=beta,
                    eps=eps,
                    mu_dtype=mu_dtype,
                    nesterov=nesterov,
                    adaptive=adaptive,
                    preconditioning=preconditioning,
                    weight_dimension_numbers=muon_weight_dim_nums_fn,
                ),
                scale_by_normuon_variance(
                    beta2=beta2,
                    eps=normuon_eps,
                    v_dtype=v_dtype,
                    weight_dimension_numbers=muon_weight_dim_nums_fn,
                ),
                _scale_by_shape(
                    weight_dimension_numbers=muon_weight_dim_nums_fn,
                    consistent_rms=consistent_rms,
                ),
                optax.add_decayed_weights(weight_decay, weight_decay_mask),
                optax.scale_by_learning_rate(learning_rate),
            ),
            "adam": optax.adamw(
                learning_rate=adam_learning_rate,
                b1=adam_b1,
                b2=adam_b2,
                eps=eps,
                eps_root=adam_eps_root,
                weight_decay=adam_weight_decay,
                mu_dtype=mu_dtype,
                nesterov=nesterov,
            ),
        },
        param_labels=param_labels,
    )
