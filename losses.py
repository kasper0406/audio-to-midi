from dataclasses import dataclass
import math
from typing import Dict, Mapping, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxtyping import Array

from labels import (
    FRAME_SLICE,
    LEGACY_PACKED_TARGET_DIM,
    NUM_PEDAL_CHANNELS,
    NUM_PIANO_KEYS,
    OFFSET_SLICE,
    ONSET_SLICE,
    PACKED_HEAD_DIM,
    PACKED_TARGET_DIM,
    PEDAL_MASK_INDEX,
    PEDAL_SLICE,
    VELOCITY_MASK_SLICE,
    VELOCITY_SLICE,
)

# Documented default positive class priors for piano transcription heads.
# b0 = -log((1 - pi) / pi):
#   onset / offset: pi = 0.004 -> b0 ≈ -5.517
#   frame:          pi = 0.040 -> b0 ≈ -3.178
#   pedal onset/off: pi = 0.005 -> b0 ≈ -5.293
#   pedal frame:    pi = 0.300 -> b0 ≈ -0.847
DEFAULT_ONSET_PRIOR: float = 0.004
DEFAULT_OFFSET_PRIOR: float = 0.004
DEFAULT_FRAME_PRIOR: float = 0.04
DEFAULT_PEDAL_ONSET_PRIOR: float = 0.005
DEFAULT_PEDAL_OFFSET_PRIOR: float = 0.005
DEFAULT_PEDAL_FRAME_PRIOR: float = 0.30

# Explicit per-head loss weights applied to each per-element normalized head loss.
# All BCE heads (onset, offset, frame, pedal) are normalized per (T * NUM_PIANO_KEYS) element
# so each pedal channel receives the same per-element gradient weight as each key channel
# (avoiding the 88/3 ≈ 29.3x over-weighting that occurs if pedal is averaged over 3 channels).
# Velocity uses active-frame-masked MSE (zero when no notes are active).
DEFAULT_LOSS_WEIGHTS: Dict[str, float] = {
    "onset": 1.0,
    "offset": 1.0,
    "frame": 1.0,
    "velocity": 1.0,
    "pedal": 1.0,
}
LOSS_HEAD_NAMES: Tuple[str, ...] = tuple(DEFAULT_LOSS_WEIGHTS.keys())
VALID_VELOCITY_MASK_MODES: Tuple[str, ...] = ("attack", "frame")
DEFAULT_VELOCITY_MASK_MODE: str = "attack"


def validate_velocity_mask_mode(velocity_mask_mode: str) -> str:
    """Validate velocity loss masking mode ('attack' or 'frame')."""
    if velocity_mask_mode not in VALID_VELOCITY_MASK_MODES:
        raise ValueError(
            f"velocity_mask_mode must be one of {VALID_VELOCITY_MASK_MODES}, got {velocity_mask_mode!r}"
        )
    return velocity_mask_mode


def _is_bool_like(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    dtype = getattr(value, "dtype", None)
    return dtype is not None and (dtype == np.bool_ or dtype == jnp.bool_)


_FLOAT32_MAX: float = float(np.finfo(np.float32).max)


def validate_loss_weights(weights: Optional[Mapping[str, float]]) -> Dict[str, float]:
    """Validate and normalize per-head loss weights into a complete dict of Python floats.

    Ensures all keys are valid head names in ``DEFAULT_LOSS_WEIGHTS``, all values are
    finite in float32 and ``>= 0.0`` (rejecting booleans and float32 overflow), and at
    least one head weight remains strictly ``> 0.0`` in float32.
    """
    if weights is None:
        return dict(DEFAULT_LOSS_WEIGHTS)

    unknown = set(weights.keys()) - set(DEFAULT_LOSS_WEIGHTS.keys())
    if unknown:
        raise ValueError(
            f"Unknown loss weight head(s): {sorted(unknown)}. "
            f"Valid heads are {list(LOSS_HEAD_NAMES)}."
        )

    resolved: Dict[str, float] = dict(DEFAULT_LOSS_WEIGHTS)
    for name, raw_value in weights.items():
        if _is_bool_like(raw_value):
            raise ValueError(
                f"Loss weight for '{name}' must be a finite float >= 0.0, got bool {raw_value!r}"
            )
        value = float(raw_value)
        if not math.isfinite(value) or value < 0.0 or value > _FLOAT32_MAX:
            raise ValueError(
                f"Loss weight for '{name}' must be finite in float32 and >= 0.0, got {raw_value}"
            )
        if not np.isfinite(np.float32(value)):
            raise ValueError(
                f"Loss weight for '{name}' overflows float32: {raw_value}"
            )
        resolved[name] = value

    if not any(float(np.float32(v)) > 0.0 for v in resolved.values()):
        raise ValueError("At least one head loss weight must be > 0.0 in float32")

    return resolved


def _resolve_loss_weights(
    weights: Optional[Mapping[str, Union[float, Array]]],
) -> Mapping[str, Union[float, Array]]:
    """Resolve weights for loss computation, supporting JAX traced scalar weights under jit/grad."""
    if weights is None:
        return DEFAULT_LOSS_WEIGHTS

    unknown = set(weights.keys()) - set(DEFAULT_LOSS_WEIGHTS.keys())
    if unknown:
        raise ValueError(
            f"Unknown loss weight head(s): {sorted(unknown)}. "
            f"Valid heads are {list(LOSS_HEAD_NAMES)}."
        )

    if not any(isinstance(v, jax.core.Tracer) for v in weights.values()):
        return validate_loss_weights(weights)

    resolved: Dict[str, Union[float, Array]] = dict(DEFAULT_LOSS_WEIGHTS)
    for name, raw_value in weights.items():
        if isinstance(raw_value, jax.core.Tracer):
            if _is_bool_like(raw_value):
                raise ValueError(
                    f"Loss weight for '{name}' must be numeric and >= 0.0, got bool tracer"
                )
            resolved[name] = jnp.asarray(raw_value, dtype=jnp.float32)
        else:
            if _is_bool_like(raw_value):
                raise ValueError(
                    f"Loss weight for '{name}' must be a finite float >= 0.0, got bool {raw_value!r}"
                )
            value = float(raw_value)
            if not math.isfinite(value) or value < 0.0 or value > _FLOAT32_MAX:
                raise ValueError(
                    f"Loss weight for '{name}' must be finite in float32 and >= 0.0, got {raw_value}"
                )
            resolved[name] = value
    return resolved


MAX_LOSS_OPTION_WEIGHT: float = 1e6
MAX_LABEL_SMOOTHING_ALPHA: float = 0.25


@dataclass(frozen=True)
class LossOptions:
    velocity_corr_weight: float = 0.0   # >= 0.0, <= 1e6 (recommended: 0.02)
    held_key_onset_weight: float = 1.0  # > 0.0, <= 1e6 (recommended: 2.5)
    soft_onset_boost: float = 0.0       # >= 0.0, <= 1e6 (recommended: 1.0)
    pedal_edge_weight: float = 1.0      # > 0.0, <= 1e6 (recommended: 2.0)
    label_smoothing_alpha: float = 0.0  # in [0.0, 0.25]


DEFAULT_LOSS_OPTIONS: LossOptions = LossOptions()


def _validate_loss_option_float(
    name: str,
    raw_value,
    *,
    strictly_positive: bool,
    max_value: float = MAX_LOSS_OPTION_WEIGHT,
) -> float:
    bound_desc = f"(0.0, {max_value:g}]" if strictly_positive else f"[0.0, {max_value:g}]"
    if _is_bool_like(raw_value):
        raise ValueError(
            f"LossOptions.{name} must be a finite float in {bound_desc}, got bool {raw_value!r}"
        )
    value = float(raw_value)
    if not math.isfinite(value) or value > max_value or value > _FLOAT32_MAX:
        raise ValueError(
            f"LossOptions.{name} must be finite in float32 and in {bound_desc}, got {raw_value}"
        )
    if strictly_positive:
        if value <= 0.0 or float(np.float32(value)) <= 0.0:
            raise ValueError(
                f"LossOptions.{name} must be > 0.0 in float32 and <= {max_value:g}, got {raw_value}"
            )
    else:
        if value < 0.0:
            raise ValueError(
                f"LossOptions.{name} must be in {bound_desc}, got {raw_value}"
            )
    if not np.isfinite(np.float32(value)):
        raise ValueError(
            f"LossOptions.{name} overflows float32: {raw_value}"
        )
    return value


def validate_loss_options(options: Optional[LossOptions]) -> LossOptions:
    """Validate and normalize ``LossOptions`` into float32-safe Python floats."""
    if options is None:
        return DEFAULT_LOSS_OPTIONS
    if not isinstance(options, LossOptions):
        raise TypeError(
            f"loss_options must be a LossOptions instance or None, got {type(options).__name__}"
        )
    return LossOptions(
        velocity_corr_weight=_validate_loss_option_float(
            "velocity_corr_weight", options.velocity_corr_weight, strictly_positive=False
        ),
        held_key_onset_weight=_validate_loss_option_float(
            "held_key_onset_weight", options.held_key_onset_weight, strictly_positive=True
        ),
        soft_onset_boost=_validate_loss_option_float(
            "soft_onset_boost", options.soft_onset_boost, strictly_positive=False
        ),
        pedal_edge_weight=_validate_loss_option_float(
            "pedal_edge_weight", options.pedal_edge_weight, strictly_positive=True
        ),
        label_smoothing_alpha=_validate_loss_option_float(
            "label_smoothing_alpha",
            options.label_smoothing_alpha,
            strictly_positive=False,
            max_value=MAX_LABEL_SMOOTHING_ALPHA,
        ),
    )


@dataclass(frozen=True)
class LossBreakdown:
    total: Array
    onset: Array
    offset: Array
    frame: Array
    velocity: Array
    pedal: Array


def prior_to_bias(prior: float) -> float:
    """Convert a class prior probability pi in (0, 1) to log-odds bias b0 = -log((1 - pi) / pi)."""
    if not (0.0 < prior < 1.0):
        raise ValueError(f"prior must be strictly between 0 and 1, got {prior}")
    return -math.log((1.0 - prior) / prior)


def estimate_class_prior(
    targets,
    *,
    threshold: Optional[float] = 0.5,
    eps: float = 1e-4,
) -> float:
    """Estimate positive class prior pi from label arrays, clamped to [eps, 1 - eps].

    Args:
        targets: Array-like of ground-truth targets in [0, 1].
        threshold: If set, binarize via (targets > threshold) before averaging (avoids
            label-smoothing skew). If None, compute the direct mean of targets.
        eps: Clamping margin away from 0 and 1 so prior_to_bias stays finite.
    """
    arr = np.asarray(targets, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot estimate class prior from empty targets")
    if threshold is not None:
        rate = float(np.mean(arr > threshold))
    else:
        rate = float(np.mean(np.clip(arr, 0.0, 1.0)))
    return float(np.clip(rate, eps, 1.0 - eps))


def unpack_packed_targets(
    packed: Array,
) -> Tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Unpack `(..., T, 355|356|444)` target tensor into `(onset, offset, frame, velocity, pedal, pedal_mask, velocity_mask)`.

    Backward compatibility:
    - `355` (`PACKED_HEAD_DIM`): heads only; `pedal_mask = 1`, `velocity_mask = (frame > 0.5)`.
    - `356` (`LEGACY_PACKED_TARGET_DIM`): heads + `pedal_mask`; `velocity_mask = (frame > 0.5)`.
    - `444` (`PACKED_TARGET_DIM`): heads + `pedal_mask` + explicit attack-only `velocity_mask`.
    """
    last_dim = packed.shape[-1]
    if last_dim not in (PACKED_HEAD_DIM, LEGACY_PACKED_TARGET_DIM, PACKED_TARGET_DIM):
        raise ValueError(
            f"Expected packed targets with last dim {PACKED_HEAD_DIM}, {LEGACY_PACKED_TARGET_DIM}, "
            f"or {PACKED_TARGET_DIM}, got {packed.shape}"
        )
    onset = packed[..., ONSET_SLICE]
    offset = packed[..., OFFSET_SLICE]
    frame = packed[..., FRAME_SLICE]
    velocity = packed[..., VELOCITY_SLICE]
    pedal = packed[..., PEDAL_SLICE]
    if last_dim >= LEGACY_PACKED_TARGET_DIM:
        pedal_mask = packed[..., PEDAL_MASK_INDEX : PEDAL_MASK_INDEX + 1]
    else:
        pedal_mask = jnp.ones(packed.shape[:-1] + (1,), dtype=packed.dtype)
    if last_dim == PACKED_TARGET_DIM:
        velocity_mask = packed[..., VELOCITY_MASK_SLICE]
    else:
        velocity_mask = (frame > 0.5).astype(packed.dtype)
    return onset, offset, frame, velocity, pedal, pedal_mask, velocity_mask


def compute_factored_loss_breakdown(
    logits,
    expected_output,
    *,
    weights: Optional[Mapping[str, float]] = None,
    velocity_mask_mode: str = DEFAULT_VELOCITY_MASK_MODE,
    loss_options: Optional[LossOptions] = None,
) -> LossBreakdown:
    """Compute per-element normalized factored transcription loss across all 5 heads in float32.

    Every BCE head is normalized over `(T * K)` (`K = NUM_PIANO_KEYS = 88`) so that each
    output element across onset, offset, frame, and pedal receives equal per-element weight
    under default weights `1.0` each (preventing the 3-channel pedal head from being weighted
    ~29.3x per element relative to the 88-channel key heads):
    - onset, offset: unweighted mean BCE over `(..., T, 88)` against Kong-style triangular targets
      (with optional held-key negative weighting and soft-attack boosting via `loss_options`)
    - frame: unweighted mean BCE over `(..., T, 88)` against binary active-key targets
    - velocity: masked MSE on `sigmoid(velocity_logits)` over `velocity_mask > 0.5` when
      `velocity_mask_mode == "attack"` (with 444-wide packed targets) or `frame > 0.5` when
      `velocity_mask_mode == "frame"` (or when legacy 355/356 targets lack `velocity_mask`),
      plus optional within-window Pearson correlation term via `loss_options.velocity_corr_weight`
    - pedal: masked BCE over `[pedal_onset, pedal_offset, pedal_frame]` weighted by `pedal_mask`
      (and optional edge channel weight via `loss_options.pedal_edge_weight`) and normalized by
      `(valid_frames * NUM_PIANO_KEYS)` (zero loss & gradient when unannotated)
    """
    validate_velocity_mask_mode(velocity_mask_mode)
    w = _resolve_loss_weights(weights)
    opts = validate_loss_options(loss_options)

    # Unpack predictions (either TranscriptionHeads or packed array)
    if hasattr(logits, "onset") and hasattr(logits, "frame"):
        pred_onset = logits.onset.astype(jnp.float32)
        pred_offset = logits.offset.astype(jnp.float32)
        pred_frame = logits.frame.astype(jnp.float32)
        pred_velocity = logits.velocity.astype(jnp.float32)
        pred_pedal = logits.pedal.astype(jnp.float32)
    else:
        pred_onset, pred_offset, pred_frame, pred_velocity, pred_pedal, _, _ = unpack_packed_targets(
            logits.astype(jnp.float32)
        )

    # Unpack targets (packed array, TranscriptionHeads, or (TranscriptionHeads, pedal_mask[, velocity_mask]))
    tgt_velocity_mask = None
    if isinstance(expected_output, tuple) and len(expected_output) in (2, 3):
        target_heads = expected_output[0]
        pedal_mask = expected_output[1].astype(jnp.float32)
        tgt_onset = target_heads.onset.astype(jnp.float32)
        tgt_offset = target_heads.offset.astype(jnp.float32)
        tgt_frame = target_heads.frame.astype(jnp.float32)
        tgt_velocity = target_heads.velocity.astype(jnp.float32)
        tgt_pedal = target_heads.pedal.astype(jnp.float32)
        if len(expected_output) == 3 and expected_output[2] is not None:
            tgt_velocity_mask = expected_output[2].astype(jnp.float32)
    elif hasattr(expected_output, "onset") and hasattr(expected_output, "frame"):
        tgt_onset = expected_output.onset.astype(jnp.float32)
        tgt_offset = expected_output.offset.astype(jnp.float32)
        tgt_frame = expected_output.frame.astype(jnp.float32)
        tgt_velocity = expected_output.velocity.astype(jnp.float32)
        tgt_pedal = expected_output.pedal.astype(jnp.float32)
        pedal_mask = jnp.ones(tgt_pedal.shape[:-1] + (1,), dtype=jnp.float32)
    else:
        (
            tgt_onset,
            tgt_offset,
            tgt_frame,
            tgt_velocity,
            tgt_pedal,
            pedal_mask,
            unpacked_velocity_mask,
        ) = unpack_packed_targets(expected_output.astype(jnp.float32))
        if expected_output.shape[-1] == PACKED_TARGET_DIM:
            tgt_velocity_mask = unpacked_velocity_mask

    onset_bce = optax.losses.sigmoid_binary_cross_entropy(pred_onset, tgt_onset)
    if opts.held_key_onset_weight != 1.0 or opts.soft_onset_boost > 0.0:
        onset_weight = jnp.ones_like(onset_bce)
        onset_neg_thresh = jnp.float32(max(0.055, float(opts.label_smoothing_alpha) + 0.005))
        if opts.held_key_onset_weight != 1.0:
            held_neg_mask = (tgt_frame > 0.5) & (tgt_onset <= onset_neg_thresh)
            if tgt_velocity_mask is not None:
                held_neg_mask = held_neg_mask & (tgt_velocity_mask <= 0.5)
            onset_weight = jnp.where(
                held_neg_mask, jnp.float32(opts.held_key_onset_weight), onset_weight
            )
        if opts.soft_onset_boost > 0.0:
            if tgt_velocity_mask is not None:
                soft_pos_mask = (tgt_velocity_mask > 0.5) & (tgt_onset > onset_neg_thresh)
            else:
                soft_pos_mask = (tgt_frame > 0.5) & (tgt_onset > 0.5)
            softness = jnp.clip(
                (jnp.float32(0.5) - tgt_velocity) / jnp.float32(0.5), 0.0, 1.0
            )
            onset_weight = onset_weight + (
                jnp.float32(opts.soft_onset_boost)
                * softness
                * soft_pos_mask.astype(jnp.float32)
            )
        loss_onset = jnp.mean(onset_bce * onset_weight)
    else:
        loss_onset = jnp.mean(onset_bce)

    loss_offset = jnp.mean(optax.losses.sigmoid_binary_cross_entropy(pred_offset, tgt_offset))
    loss_frame = jnp.mean(optax.losses.sigmoid_binary_cross_entropy(pred_frame, tgt_frame))

    # Masked velocity regression: attack-only when explicit velocity_mask is present & mode=="attack",
    # otherwise active-frame masked ("frame" mode or legacy 355/356 targets).
    vel_pred = jax.nn.sigmoid(pred_velocity)
    if velocity_mask_mode == "attack" and tgt_velocity_mask is not None:
        vel_mask = (tgt_velocity_mask > 0.5).astype(jnp.float32)
    else:
        vel_mask = (tgt_frame > 0.5).astype(jnp.float32)
    vel_sq_err = jnp.square(vel_pred - tgt_velocity) * vel_mask
    loss_velocity = jnp.sum(vel_sq_err) / jnp.maximum(jnp.sum(vel_mask), 1.0)
    if opts.velocity_corr_weight > 0.0:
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
        corr_degenerate = jnp.clip(
            cov / (jnp.float32(1e-2) * jnp.sqrt(safe_var_t)), -1.0, 1.0
        )
        corr = jnp.where(non_degen, corr_exact, corr_degenerate)
        per_win_loss = jnp.where(valid_win, jnp.float32(1.0) - corr, jnp.float32(0.0))
        loss_vel_corr = jnp.mean(per_win_loss)
        loss_velocity = loss_velocity + jnp.float32(opts.velocity_corr_weight) * loss_vel_corr

    # Masked sustain-pedal BCE normalized per (T * K) element (K = NUM_PIANO_KEYS = 88), matching
    # onset/offset/frame per-element scaling so 3 pedal channels are not over-weighted ~29.3x.
    # Zero loss & zero gradient when dataset lacks pedal annotations (pedal_mask == 0).
    pedal_bce = optax.losses.sigmoid_binary_cross_entropy(pred_pedal, tgt_pedal)
    pedal_weight = jnp.broadcast_to(pedal_mask, pedal_bce.shape)
    valid_pedal_frames = jnp.sum(pedal_mask)
    if opts.pedal_edge_weight != 1.0:
        pedal_ch_weight = jnp.array(
            [opts.pedal_edge_weight, opts.pedal_edge_weight, 1.0], dtype=jnp.float32
        )
        masked_pedal_bce = jnp.where(pedal_weight > 0.5, pedal_bce, jnp.float32(0.0))
        loss_pedal = jnp.sum(masked_pedal_bce * pedal_weight * pedal_ch_weight) / jnp.maximum(
            valid_pedal_frames * NUM_PIANO_KEYS, 1.0
        )
    else:
        loss_pedal = jnp.sum(pedal_bce * pedal_weight) / jnp.maximum(
            valid_pedal_frames * NUM_PIANO_KEYS, 1.0
        )

    total = (
        w["onset"] * loss_onset
        + w["offset"] * loss_offset
        + w["frame"] * loss_frame
        + w["velocity"] * loss_velocity
        + w["pedal"] * loss_pedal
    )
    return LossBreakdown(
        total=total,
        onset=loss_onset,
        offset=loss_offset,
        frame=loss_frame,
        velocity=loss_velocity,
        pedal=loss_pedal,
    )


def compute_transcription_loss(
    logits,
    expected_output,
    *,
    weights: Optional[Mapping[str, float]] = None,
    velocity_mask_mode: str = DEFAULT_VELOCITY_MASK_MODE,
    loss_options: Optional[LossOptions] = None,
) -> Array:
    """Unified mean-normalized factored loss used identically for train, val, and test."""
    return compute_factored_loss_breakdown(
        logits,
        expected_output,
        weights=weights,
        velocity_mask_mode=velocity_mask_mode,
        loss_options=loss_options,
    ).total
