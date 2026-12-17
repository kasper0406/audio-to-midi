"""Optimizer construction, Muon/NorMuon parameter routing, LR schedules, and telemetry helpers."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax

from normuon import (
    DEFAULT_NORMUON_BETA2,
    NorMuonVarianceState,
    normuon as normuon_optimizer,
    validate_normuon_beta2,
)

VALID_OPTIMIZERS = ("muon", "normuon", "adamw")
MUON_FAMILY_OPTIMIZERS = ("muon", "normuon")
DEFAULT_OPTIMIZER = "muon"
VALID_LR_SCHEDULES = ("cosine", "wsd")
DEFAULT_LR_SCHEDULE = "cosine"
# With consistent_rms=0.2, Muon's elementwise update RMS scales as 0.2 * lr; empirically
# 30x base_learning_rate (3e-3 Muon / 1e-4 AdamW) sits cleanly in the flat optimum with
# >=2x stability headroom below 6e-3 and cuts 1,200-step loss by 58% vs AdamW.
DEFAULT_MUON_LR_MULTIPLIER = 30.0
DEFAULT_LR_MIN_RATIO = 0.05


def create_wsd_learning_rate_schedule(
    base_learning_rate: float,
    warmup_steps: int,
    num_steps: int,
    lr_decay_steps: int,
    lr_min_ratio: float = DEFAULT_LR_MIN_RATIO,
):
    """Build a Warmup-Stable-Decay (WSD) schedule: linear warmup -> constant peak -> cosine cooldown."""
    if not math.isfinite(lr_min_ratio) or not (0.0 <= lr_min_ratio <= 1.0):
        raise ValueError(f"lr_min_ratio must be finite and in [0.0, 1.0], got {lr_min_ratio}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    if lr_decay_steps < 0:
        raise ValueError(f"lr_decay_steps must be >= 0, got {lr_decay_steps}")
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    if warmup_steps + lr_decay_steps > num_steps:
        raise ValueError(
            f"warmup_steps ({warmup_steps}) + lr_decay_steps ({lr_decay_steps}) "
            f"must be <= num_steps ({num_steps})"
        )

    peak = float(base_learning_rate)
    stable_steps = int(num_steps) - int(warmup_steps) - int(lr_decay_steps)
    decay_start = int(num_steps) - int(lr_decay_steps)

    schedules = []
    boundaries = []
    if warmup_steps > 0:
        schedules.append(
            optax.linear_schedule(
                init_value=0.0,
                end_value=peak,
                transition_steps=int(warmup_steps),
            )
        )
        boundaries.append(int(warmup_steps))
    if stable_steps > 0 or lr_decay_steps == 0:
        schedules.append(optax.constant_schedule(peak))
        if lr_decay_steps > 0:
            boundaries.append(decay_start)
    if lr_decay_steps > 0:
        schedules.append(
            optax.cosine_decay_schedule(
                init_value=peak,
                decay_steps=int(lr_decay_steps),
                alpha=float(lr_min_ratio),
            )
        )
    if len(schedules) == 1:
        return schedules[0]
    return optax.join_schedules(schedules=schedules, boundaries=boundaries)


def create_learning_rate_schedule(
    base_learning_rate: float,
    warmup_steps: int,
    cosine_decay_steps: int,
    lr_min_ratio: float = DEFAULT_LR_MIN_RATIO,
    *,
    lr_schedule: str = DEFAULT_LR_SCHEDULE,
    num_steps: Optional[int] = None,
    lr_decay_steps: Optional[int] = None,
):
    if lr_schedule not in VALID_LR_SCHEDULES:
        raise ValueError(
            f"Unknown lr_schedule {lr_schedule!r}; expected one of {VALID_LR_SCHEDULES}"
        )
    if lr_schedule == "wsd":
        total_steps = (
            int(num_steps)
            if num_steps is not None
            else int(warmup_steps) + int(cosine_decay_steps)
        )
        decay_steps = (
            int(lr_decay_steps)
            if lr_decay_steps is not None
            else max(0, min(total_steps - int(warmup_steps), max(1, total_steps // 4)))
        )
        return create_wsd_learning_rate_schedule(
            base_learning_rate,
            warmup_steps=int(warmup_steps),
            num_steps=total_steps,
            lr_decay_steps=decay_steps,
            lr_min_ratio=lr_min_ratio,
        )
    if not math.isfinite(lr_min_ratio) or not (0.0 <= lr_min_ratio <= 1.0):
        raise ValueError(f"lr_min_ratio must be finite and in [0.0, 1.0], got {lr_min_ratio}")
    warmup_fn = optax.linear_schedule(
        init_value=0.0,
        end_value=base_learning_rate,
        transition_steps=warmup_steps,
    )
    cosine_fn = optax.cosine_decay_schedule(
        init_value=base_learning_rate,
        decay_steps=cosine_decay_steps,
        alpha=float(lr_min_ratio),
    )
    return optax.join_schedules(
        schedules=[warmup_fn, cosine_fn],
        boundaries=[warmup_steps],
    )


def _path_parts(path) -> tuple[str, ...]:
    parts = []
    for entry in path:
        if hasattr(entry, "name"):
            parts.append(str(entry.name).lower())
        elif hasattr(entry, "key"):
            parts.append(str(entry.key).lower())
        elif hasattr(entry, "idx"):
            parts.append(str(entry.idx))
        else:
            parts.append(str(entry).lower())
    return tuple(parts)


def _is_no_decay_leaf(parts: tuple[str, ...], leaf) -> bool:
    """Return True for biases, norms, embeddings, scalars/1D, or non-array leaves."""
    if not hasattr(leaf, "ndim") or leaf.ndim < 2:
        return True
    leaf_name = parts[-1] if parts else ""
    if "bias" in leaf_name:
        return True
    if any("norm" in p or "emb" in p for p in parts):
        return True
    return False


def build_weight_decay_mask(params):
    """Boolean PyTree: True for weight matrices/convs, False for biases/norms/embeddings/1D."""
    return jax.tree_util.tree_map_with_path(
        lambda path, leaf: not _is_no_decay_leaf(_path_parts(path), leaf),
        params,
    )


def build_muon_dimension_numbers(params):
    """Explicit MuonDimensionNumbers PyTree for Equinox models (None routes to AdamW).

    Handles eqx.filter_vmap-stacked 3D transformer weights, 3D per-channel
    FreqToKeyProjection.freq_weight, 2D hidden Linear weights, and 3D/4D hidden
    Conv1d/Conv2d kernels while routing stacked LayerNorms, biases, embeddings,
    output heads, and 1D/scalar params to AdamW.
    """
    def _dim_num(path, leaf):
        parts = _path_parts(path)
        if _is_no_decay_leaf(parts, leaf):
            return None
        if any(p.endswith("_head") or p == "head" for p in parts):
            return None

        leaf_name = parts[-1] if parts else ""
        parent_name = parts[-2] if len(parts) >= 2 else ""

        if leaf.ndim == 2:
            return optax.contrib.MuonDimensionNumbers(reduction_axis=1, output_axis=0)

        if leaf.ndim == 3:
            if (
                ("transformer" in parts and "layers" in parts and leaf_name == "weight")
                or leaf_name == "freq_weight"
            ):
                return optax.contrib.MuonDimensionNumbers(reduction_axis=-1, output_axis=-2)
            if "conv" in parent_name and leaf_name == "weight":
                return optax.contrib.MuonDimensionNumbers(reduction_axis=(1, 2), output_axis=0)
            return None

        if leaf.ndim == 4 and leaf_name == "weight" and (
            "conv" in parent_name or "skip_proj" in parent_name
        ):
            return optax.contrib.MuonDimensionNumbers(reduction_axis=(1, 2, 3), output_axis=0)

        return None

    return jax.tree_util.tree_map_with_path(_dim_num, params)


def summarize_muon_param_routing(params) -> tuple[int, int]:
    """Return (muon_param_count, adamw_param_count) for a single-member parameter PyTree."""
    dim_nums = build_muon_dimension_numbers(params)
    muon_count = 0
    adamw_count = 0

    def _accumulate(leaf, dn):
        nonlocal muon_count, adamw_count
        if not hasattr(leaf, "size"):
            return None
        if dn is not None:
            muon_count += int(leaf.size)
        else:
            adamw_count += int(leaf.size)
        return None

    jax.tree_util.tree_map(_accumulate, params, dim_nums)
    return muon_count, adamw_count


def is_muon_opt_state(opt_state) -> bool:
    """Return True if ``opt_state`` contains Optax Muon or NorMuon partition state."""
    muon_state_cls = getattr(optax.contrib, "MuonState", None)
    state_types = tuple(
        cls for cls in (muon_state_cls, NorMuonVarianceState) if cls is not None
    )
    if not state_types:
        return False
    return any(
        isinstance(node, state_types)
        for node in jax.tree_util.tree_leaves(
            opt_state, is_leaf=lambda n: isinstance(n, state_types)
        )
    )


def build_muon_telemetry_flags(single_member_params, opt_state) -> tuple[bool, ...]:
    """Return one boolean per inexact leaf of ``single_member_params`` indicating Muon routing."""
    num_leaves = len(jax.tree_util.tree_leaves(single_member_params))
    if not is_muon_opt_state(opt_state):
        return (False,) * num_leaves
    dim_nums = build_muon_dimension_numbers(single_member_params)
    flags: list[bool] = []

    def _collect(leaf, dn):
        flags.append(dn is not None)
        return None

    jax.tree_util.tree_map(_collect, single_member_params, dim_nums)
    assert len(flags) == num_leaves, f"Expected {num_leaves} telemetry flags, got {len(flags)}"
    return tuple(flags)


def compute_partition_update_weight_rms_ratios(
    updates_tree,
    params_tree,
    muon_leaf_flags: Sequence[bool],
) -> tuple[jax.Array, jax.Array]:
    """Compute (muon_ratio, adam_ratio) update-to-weight RMS ratios inside JIT."""
    u_leaves = jax.tree_util.tree_leaves(updates_tree)
    w_leaves = jax.tree_util.tree_leaves(params_tree)
    muon_u_sq = jnp.float32(0.0)
    muon_w_sq = jnp.float32(0.0)
    adam_u_sq = jnp.float32(0.0)
    adam_w_sq = jnp.float32(0.0)
    has_muon = False
    has_adam = False
    for idx, (u_leaf, w_leaf) in enumerate(zip(u_leaves, w_leaves)):
        u_f32 = u_leaf.astype(jnp.float32)
        w_f32 = w_leaf.astype(jnp.float32)
        u_sq = jnp.sum(u_f32 * u_f32)
        w_sq = jnp.sum(w_f32 * w_f32)
        is_muon = muon_leaf_flags[idx] if idx < len(muon_leaf_flags) else False
        if is_muon:
            muon_u_sq = muon_u_sq + u_sq
            muon_w_sq = muon_w_sq + w_sq
            has_muon = True
        else:
            adam_u_sq = adam_u_sq + u_sq
            adam_w_sq = adam_w_sq + w_sq
            has_adam = True
    muon_ratio = (
        jnp.sqrt(muon_u_sq) / jnp.maximum(jnp.sqrt(muon_w_sq), jnp.float32(1e-8))
        if has_muon
        else jnp.float32(0.0)
    )
    adam_ratio = (
        jnp.sqrt(adam_u_sq) / jnp.maximum(jnp.sqrt(adam_w_sq), jnp.float32(1e-8))
        if has_adam
        else jnp.float32(0.0)
    )
    return muon_ratio, adam_ratio


def extract_optimizer_update_count(opt_state, member_idx: int = 0) -> Optional[int]:
    """Return the Optax schedule update counter for `member_idx` (or None if unavailable)."""
    schedule_states = [
        node
        for node in jax.tree_util.tree_leaves(
            opt_state,
            is_leaf=lambda n: isinstance(n, optax.ScaleByScheduleState),
        )
        if isinstance(node, optax.ScaleByScheduleState)
    ]
    if not schedule_states:
        return None
    counts = np.asarray(jax.device_get(schedule_states[0].count)).reshape(-1)
    if counts.size == 0:
        return None
    idx = min(max(0, int(member_idx)), int(counts.size) - 1)
    return int(counts[idx])


def set_optimizer_schedule_count(opt_state, counts: int | Sequence[int]):
    """Set all Optax ``ScaleByScheduleState.count`` leaves (Muon & AdamW) on checkpoint resume."""
    def _update(node):
        if isinstance(node, optax.ScaleByScheduleState):
            if isinstance(counts, (int, np.integer)):
                arr = jnp.full_like(node.count, max(0, int(counts)))
            else:
                vals = jnp.asarray([max(0, int(c)) for c in counts], dtype=node.count.dtype)
                arr = vals.reshape(node.count.shape)
            return optax.ScaleByScheduleState(count=arr)
        return node

    return jax.tree_util.tree_map(
        _update,
        opt_state,
        is_leaf=lambda n: isinstance(n, optax.ScaleByScheduleState),
    )


def setup_optimizers(
    base_learning_rate: float,
    weight_decay: float,
    warmup_steps: int,
    num_steps: int,
    lr_min_ratio: float = DEFAULT_LR_MIN_RATIO,
    optimizer: str = DEFAULT_OPTIMIZER,
    muon_lr_multiplier: float | None = None,
    lr_schedule: str = DEFAULT_LR_SCHEDULE,
    lr_decay_steps: Optional[int] = None,
    normuon_beta2: float = DEFAULT_NORMUON_BETA2,
):
    if optimizer not in VALID_OPTIMIZERS:
        raise ValueError(
            f"Unknown optimizer {optimizer!r}; expected one of {VALID_OPTIMIZERS}"
        )
    if lr_schedule not in VALID_LR_SCHEDULES:
        raise ValueError(
            f"Unknown lr_schedule {lr_schedule!r}; expected one of {VALID_LR_SCHEDULES}"
        )
    if muon_lr_multiplier is None:
        muon_lr_multiplier = DEFAULT_MUON_LR_MULTIPLIER
    if (
        isinstance(muon_lr_multiplier, bool)
        or not isinstance(muon_lr_multiplier, (int, float))
        or not math.isfinite(muon_lr_multiplier)
        or muon_lr_multiplier <= 0.0
    ):
        raise ValueError(
            f"muon_lr_multiplier must be finite and > 0, got {muon_lr_multiplier!r}"
        )
    normuon_beta2_val = validate_normuon_beta2(normuon_beta2)
    schedule = create_learning_rate_schedule(
        base_learning_rate,
        warmup_steps,
        max(1, num_steps - warmup_steps),
        lr_min_ratio=lr_min_ratio,
        lr_schedule=lr_schedule,
        num_steps=num_steps,
        lr_decay_steps=lr_decay_steps,
    )
    if optimizer in MUON_FAMILY_OPTIMIZERS:
        muon_schedule = create_learning_rate_schedule(
            base_learning_rate * float(muon_lr_multiplier),
            warmup_steps,
            max(1, num_steps - warmup_steps),
            lr_min_ratio=lr_min_ratio,
            lr_schedule=lr_schedule,
            num_steps=num_steps,
            lr_decay_steps=lr_decay_steps,
        )
        common_muon_kwargs = dict(
            learning_rate=muon_schedule,
            ns_steps=5,
            beta=0.95,
            weight_decay=weight_decay,
            weight_decay_mask=build_weight_decay_mask,
            mu_dtype=jnp.float32,
            nesterov=True,
            adam_b1=0.9,
            adam_b2=0.999,
            # Optax muon/normuon do not apply weight_decay_mask to the Adam partition, which is
            # overwhelmingly biases/norms/embeddings; keep adam_weight_decay=0.0 to exempt them.
            adam_weight_decay=0.0,
            adam_learning_rate=schedule,
            muon_weight_dimension_numbers=build_muon_dimension_numbers,
            consistent_rms=0.2,
        )
        inner_tx = (
            normuon_optimizer(**common_muon_kwargs, beta2=normuon_beta2_val)
            if optimizer == "normuon"
            else optax.contrib.muon(**common_muon_kwargs)
        )
        tx = optax.chain(
            optax.clip_by_global_norm(1.0),
            inner_tx,
        )
        return tx, muon_schedule
    else:
        tx = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adamw(
                schedule,
                weight_decay=weight_decay,
                mask=build_weight_decay_mask,
            ),
        )
        return tx, schedule
