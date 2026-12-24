from dataclasses import dataclass
import math
from typing import Dict, Mapping, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxtyping import Array

from labels import (
    FRAME_SLICE,
    KEY_FRAME_SLICE,
    KEY_OFFSET_SLICE,
    NUM_PIANO_KEYS,
    OFFSET_SLICE,
    ONSET_SLICE,
    PACKED_HEAD_DIM,
    PACKED_TARGET_DIM,
    PACKED_TARGET_WITH_KEY_RELEASE_DIM,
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
# Velocity uses attack-masked MSE (zero when there are no attacks).
DEFAULT_LOSS_WEIGHTS: Dict[str, float] = {
    "onset": 1.0,
    "offset": 1.0,
    "frame": 1.0,
    "velocity": 1.0,
    "pedal": 1.0,
}
# Calibrated v0.4.0 training head weights (balanced per-head gradient norms across
# onset, offset, frame, velocity, and OOD sustain-pedal heads).
DEFAULT_TRAIN_LOSS_WEIGHTS: Dict[str, float] = {
    "onset": 3.0,
    "offset": 2.5,
    "frame": 1.0,
    "velocity": 2.0,
    "pedal": 2.5,
}
LOSS_HEAD_NAMES: Tuple[str, ...] = tuple(DEFAULT_LOSS_WEIGHTS.keys())


def _is_bool(value) -> bool:
    return isinstance(value, (bool, np.bool_)) or getattr(value, "dtype", None) == np.dtype(bool)


def validate_loss_weights(
    weights: Optional[Mapping[str, float | Array]],
) -> Dict[str, float | Array]:
    """Normalize scalar head weights, allowing numeric tracers in compiled losses."""
    resolved = dict(DEFAULT_LOSS_WEIGHTS)
    if weights is None:
        return resolved

    unknown = weights.keys() - DEFAULT_LOSS_WEIGHTS.keys()
    if unknown:
        raise ValueError(f"Unknown loss weight head(s): {sorted(unknown)}. Valid heads are {list(LOSS_HEAD_NAMES)}.")

    for name, value in weights.items():
        error = f"Loss weight for '{name}' must be finite in float32 and >= 0.0, got {value!r}"
        if _is_bool(value):
            raise ValueError(error)
        if isinstance(value, jax.core.Tracer):
            resolved[name] = value.astype(jnp.float32)
        else:
            value = float(value)
            if not 0.0 <= value <= float(np.finfo(np.float32).max):
                raise ValueError(error)
            resolved[name] = value

    if not any(isinstance(v, jax.core.Tracer) or np.float32(v) > 0.0 for v in resolved.values()):
        raise ValueError("At least one head loss weight must be > 0.0 in float32")
    return resolved


MAX_LOSS_OPTION_WEIGHT: float = 1e6
MAX_LABEL_SMOOTHING_ALPHA: float = 0.25


@dataclass(frozen=True)
class LossOptions:
    velocity_corr_weight: float = 0.0           # >= 0.0, <= 1e6 (train default: 0.02)
    held_key_onset_weight: float = 1.0          # > 0.0, <= 1e6 (train default: 2.5)
    soft_onset_boost: float = 0.0               # >= 0.0, <= 1e6 (train default: 1.0)
    pedal_edge_weight: float = 1.0              # > 0.0, <= 1e6 (train default: 2.5)
    label_smoothing_alpha: float = 0.0          # in [0.0, 0.25]
    active_offset_neg_weight: float = 1.0       # > 0.0, <= 1e6 (train default: 2.0)
    onset_pos_weight: float = 1.0               # > 0.0, <= 1e6 (train default: 1.0)
    finger_release_weight: float = 0.5          # >= 0.0, <= 1e6 (train default: 0.5)
    pedal_frame_edge_boost: float = 0.0         # >= 0.0, <= 1e6 (train default: 0.0)
    masked_soft_onset_boost: float = 0.0        # >= 0.0, <= 1e6 (train default: 0.0)
    masked_soft_onset_max_weight: float = 3.0   # >= 1.0, <= 1e6 (train default: 3.0)


DEFAULT_LOSS_OPTIONS: LossOptions = LossOptions()
DEFAULT_TRAIN_LOSS_OPTIONS: LossOptions = LossOptions(
    velocity_corr_weight=0.02,
    held_key_onset_weight=2.5,
    soft_onset_boost=1.0,
    pedal_edge_weight=2.5,
    label_smoothing_alpha=0.0,
    active_offset_neg_weight=2.0,
    onset_pos_weight=1.0,
    finger_release_weight=0.5,
    pedal_frame_edge_boost=0.0,
    masked_soft_onset_boost=0.0,
    masked_soft_onset_max_weight=3.0,
)


def _validate_loss_option_float(
    name: str,
    raw_value,
    *,
    strictly_positive: bool,
    min_value: float = 0.0,
    max_value: float = MAX_LOSS_OPTION_WEIGHT,
) -> float:
    min_desc = f"{min_value:.1f}" if min_value == int(min_value) else f"{min_value:g}"
    bound_desc = f"({min_desc}, {max_value:g}]" if strictly_positive else f"[{min_desc}, {max_value:g}]"
    error = f"LossOptions.{name} must be finite in float32 and in {bound_desc}, got {raw_value!r}"
    if _is_bool(raw_value):
        raise ValueError(error)
    value = float(raw_value)
    if (
        not min_value <= value <= max_value
        or (strictly_positive and np.float32(value) <= np.float32(min_value))
        or (not strictly_positive and np.float32(value) < np.float32(min_value))
    ):
        raise ValueError(error)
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
        onset_pos_weight=_validate_loss_option_float(
            "onset_pos_weight", options.onset_pos_weight, strictly_positive=True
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
        active_offset_neg_weight=_validate_loss_option_float(
            "active_offset_neg_weight",
            options.active_offset_neg_weight,
            strictly_positive=True,
        ),
        finger_release_weight=_validate_loss_option_float(
            "finger_release_weight",
            options.finger_release_weight,
            strictly_positive=False,
        ),
        pedal_frame_edge_boost=_validate_loss_option_float(
            "pedal_frame_edge_boost",
            options.pedal_frame_edge_boost,
            strictly_positive=False,
        ),
        masked_soft_onset_boost=_validate_loss_option_float(
            "masked_soft_onset_boost",
            options.masked_soft_onset_boost,
            strictly_positive=False,
        ),
        masked_soft_onset_max_weight=_validate_loss_option_float(
            "masked_soft_onset_max_weight",
            options.masked_soft_onset_max_weight,
            strictly_positive=False,
            min_value=1.0,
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
    key_release: Optional[Array] = None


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


def _unpack_packed_heads(packed: Array) -> Tuple[Array, Array, Array, Array, Array]:
    return tuple(packed[..., head] for head in (ONSET_SLICE, OFFSET_SLICE, FRAME_SLICE, VELOCITY_SLICE, PEDAL_SLICE))


def unpack_packed_targets(
    packed: Array,
) -> Tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Unpack the five core heads, pedal validity, and attack velocity mask."""
    if packed.ndim < 2 or packed.shape[-1] not in (
        PACKED_TARGET_DIM,
        PACKED_TARGET_WITH_KEY_RELEASE_DIM,
    ):
        raise ValueError(
            f"Expected packed targets with last dim {PACKED_TARGET_DIM} or "
            f"{PACKED_TARGET_WITH_KEY_RELEASE_DIM}, got {packed.shape}"
        )
    return (
        *_unpack_packed_heads(packed),
        packed[..., PEDAL_MASK_INDEX : PEDAL_MASK_INDEX + 1],
        packed[..., VELOCITY_MASK_SLICE],
    )


def _dilate_time_mask(mask: Array, *, before: int, after: int) -> Array:
    """Dilate a boolean ``(..., T, K)`` mask along time axis ``-2`` so an event at ``s`` covers ``[s - before, s + after]``."""
    num_frames = int(mask.shape[-2])
    if num_frames == 0 or (before == 0 and after == 0):
        return mask
    pad_width = [(0, 0)] * mask.ndim
    pad_width[-2] = (after, before)
    padded = jnp.pad(mask, pad_width, mode="constant", constant_values=False)
    out = mask
    for shift in range(-before, after + 1):
        if shift == 0:
            continue
        start = after - shift
        out = out | padded[..., start : start + num_frames, :]
    return out


def _max_pool_time(x: Array, radius: int) -> Array:
    """Zero-padded symmetric 1D max-pool of half-width ``radius`` along time axis ``-2``."""
    if radius < 0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    num_frames = int(x.shape[-2])
    if num_frames == 0 or radius == 0:
        return x
    pad_width = [(0, 0)] * x.ndim
    pad_width[-2] = (radius, radius)
    zero = jnp.array(0.0, dtype=x.dtype)
    padded = jnp.pad(x, pad_width, mode="constant", constant_values=zero)
    out = padded[..., radius : radius + num_frames, :]
    for shift in range(-radius, radius + 1):
        if shift == 0:
            continue
        start = radius - shift
        out = jnp.maximum(out, padded[..., start : start + num_frames, :])
    return out


def compute_factored_loss_breakdown(
    logits,
    expected_output,
    *,
    weights: Optional[Mapping[str, float]] = None,
    loss_options: Optional[LossOptions] = None,
) -> LossBreakdown:
    """Compute per-element normalized factored transcription loss across all 5 heads in float32.

    Every BCE head is normalized over `(T * K)` (`K = NUM_PIANO_KEYS = 88`) so that each
    output element across onset, offset, frame, and pedal receives equal per-element weight
    under default weights `1.0` each (preventing the 3-channel pedal head from being weighted
    ~29.3x per element relative to the 88-channel key heads):
    - onset, offset: unweighted mean BCE over `(..., T, 88)` against Kong-style triangular targets
      (with optional held-key negative weighting, soft-attack boosting, and 50 fps / 20 ms-frame
      relative-velocity-contrast masked soft-onset boosting via `loss_options`)
    - frame: unweighted mean BCE over `(..., T, 88)` against binary active-key targets
    - velocity: masked MSE on `sigmoid(velocity_logits)` over labeled attack frames,
      plus optional within-window Pearson correlation term via `loss_options.velocity_corr_weight`
    - pedal: masked BCE over `[pedal_onset, pedal_offset, pedal_frame]` weighted by `pedal_mask`
      (and optional edge channel weight via `loss_options.pedal_edge_weight` plus transition-
      neighborhood `pedal_frame` boost via `loss_options.pedal_frame_edge_boost`) and normalized by
      `(valid_frames * NUM_PIANO_KEYS)` (zero loss & gradient when unannotated)
    """
    w = validate_loss_weights(weights)
    opts = validate_loss_options(loss_options)

    # Unpack predictions (either TranscriptionHeads or packed array)
    if hasattr(logits, "onset") and hasattr(logits, "frame"):
        pred_onset = logits.onset.astype(jnp.float32)
        pred_offset = logits.offset.astype(jnp.float32)
        pred_frame = logits.frame.astype(jnp.float32)
        pred_velocity = logits.velocity.astype(jnp.float32)
        pred_pedal = logits.pedal.astype(jnp.float32)
    else:
        if logits.ndim < 2 or logits.shape[-1] != PACKED_HEAD_DIM:
            raise ValueError(f"Expected packed logits with last dim {PACKED_HEAD_DIM}, got {logits.shape}")
        pred_onset, pred_offset, pred_frame, pred_velocity, pred_pedal = _unpack_packed_heads(
            logits.astype(jnp.float32)
        )

    expected_f32 = expected_output.astype(jnp.float32)
    tgt_onset, tgt_offset, tgt_frame, tgt_velocity, tgt_pedal, pedal_mask, tgt_velocity_mask = (
        unpack_packed_targets(expected_f32)
    )
    if tgt_onset.size == 0:
        raise ValueError(
            f"Expected non-empty targets with T >= 1 and non-zero batch size, got shape {expected_output.shape}"
        )

    if opts.onset_pos_weight != 1.0:
        pos_w = jnp.float32(opts.onset_pos_weight)
        onset_bce = (
            pos_w * tgt_onset * jax.nn.softplus(-pred_onset)
            + (jnp.float32(1.0) - tgt_onset) * jax.nn.softplus(pred_onset)
        )
    else:
        onset_bce = optax.losses.sigmoid_binary_cross_entropy(pred_onset, tgt_onset)
    if (
        opts.held_key_onset_weight != 1.0
        or opts.soft_onset_boost > 0.0
        or opts.masked_soft_onset_boost > 0.0
    ):
        onset_weight = jnp.ones_like(onset_bce)
        onset_neg_thresh = jnp.float32(max(0.055, float(opts.label_smoothing_alpha) + 0.005))
        if opts.held_key_onset_weight != 1.0:
            held_neg_mask = (tgt_frame > 0.5) & (tgt_onset <= onset_neg_thresh) & (tgt_velocity_mask <= 0.5)
            onset_weight = jnp.where(
                held_neg_mask, jnp.float32(opts.held_key_onset_weight), onset_weight
            )
        if opts.soft_onset_boost > 0.0:
            soft_pos_mask = (tgt_velocity_mask > 0.5) & (tgt_onset > onset_neg_thresh)
            softness = jnp.clip(
                (jnp.float32(0.5) - tgt_velocity) / jnp.float32(0.5), 0.0, 1.0
            )
            onset_weight = onset_weight + (
                jnp.float32(opts.soft_onset_boost)
                * softness
                * soft_pos_mask.astype(jnp.float32)
            )
        if opts.masked_soft_onset_boost > 0.0:
            # Compute contrast strictly at attack frames (tgt_velocity_mask > 0.5), since
            # tgt_velocity is 0 on pre-attack triangle frames or holds the previous note's
            # velocity on a re-strike, then propagate across the Kong onset triangle.
            # Frame radii assume the canonical 50 fps (20 ms/frame) target grid:
            #   - radius=5 -> +/-100 ms local loud-note masking context
            #   - radius=2 -> +/-40 ms frame centers covering Kong's +/-50 ms (2.5-frame) triangle
            atk_mask = tgt_velocity_mask > 0.5
            atk_vel_midi = jnp.where(
                atk_mask,
                jnp.clip(
                    jnp.floor(tgt_velocity * jnp.float32(127.0) + jnp.float32(0.5)),
                    1.0,
                    127.0,
                ),
                jnp.float32(0.0),
            )
            m_t = jnp.max(atk_vel_midi, axis=-1, keepdims=True)
            c_t = _max_pool_time(m_t, radius=5)
            contrast = jnp.clip(
                ((c_t - atk_vel_midi) - jnp.float32(25.0)) / jnp.float32(25.0),
                0.0,
                1.0,
            )
            soft_gate = jnp.clip(
                (jnp.float32(65.0) - atk_vel_midi) / jnp.float32(20.0),
                0.0,
                1.0,
            )
            atk_bonus = jnp.where(
                atk_mask,
                jnp.float32(opts.masked_soft_onset_boost) * contrast * soft_gate,
                jnp.float32(0.0),
            )
            # Nearest-attack precedence across +/-2-frame Kong triangles so rapid same-key
            # re-strikes assign overlapping shoulder frames to the closer attack.
            near = _max_pool_time(atk_mask.astype(jnp.float32), radius=1) > 0.5
            tri_bonus = jnp.where(
                atk_mask,
                atk_bonus,
                jnp.where(near, _max_pool_time(atk_bonus, 1), _max_pool_time(atk_bonus, 2)),
            )
            arm_v_pos_thresh = jnp.float32(
                float(opts.label_smoothing_alpha) + 1e-3
                if opts.label_smoothing_alpha > 0.0
                else 1e-3
            )
            pos_onset_mask = tgt_onset > arm_v_pos_thresh
            boosted = jnp.minimum(
                onset_weight + tri_bonus,
                jnp.float32(opts.masked_soft_onset_max_weight),
            )
            onset_weight = jnp.where(
                pos_onset_mask,
                jnp.maximum(onset_weight, boosted),
                onset_weight,
            )
        loss_onset = jnp.mean(onset_bce * onset_weight)
    else:
        loss_onset = jnp.mean(onset_bce)

    offset_bce = optax.losses.sigmoid_binary_cross_entropy(pred_offset, tgt_offset)
    offset_neg_thresh: Optional[Array] = None
    onset_guard: Optional[Array] = None
    if opts.active_offset_neg_weight != 1.0:
        offset_neg_thresh = jnp.float32(max(0.055, float(opts.label_smoothing_alpha) + 0.005))
        offset_event = tgt_offset > 0.5
        onset_event = (tgt_onset > 0.5) | (tgt_velocity_mask > 0.5)
        offset_guard = _dilate_time_mask(offset_event, before=2, after=2)
        onset_guard = _dilate_time_mask(onset_event, before=0, after=2)
        active_offset_neg_mask = (
            (tgt_frame > 0.5)
            & (tgt_offset <= offset_neg_thresh)
            & (~offset_guard)
            & (~onset_guard)
        )
        offset_weight = jnp.where(
            active_offset_neg_mask,
            jnp.float32(opts.active_offset_neg_weight),
            jnp.float32(1.0),
        )
        loss_offset = jnp.mean(offset_bce * offset_weight)
    else:
        loss_offset = jnp.mean(offset_bce)
    loss_frame = jnp.mean(optax.losses.sigmoid_binary_cross_entropy(pred_frame, tgt_frame))

    vel_pred = jax.nn.sigmoid(pred_velocity)
    vel_mask = (tgt_velocity_mask > 0.5).astype(jnp.float32)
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
    if opts.pedal_frame_edge_boost > 0.0:
        ped_on = tgt_pedal[..., 0]
        ped_off = tgt_pedal[..., 1]
        if opts.label_smoothing_alpha > 0.0:
            # Binary label smoothing in python.rs::label_smoothing_sample & maestro_dataset.py
            # clamps targets to [alpha, 1.0 - alpha], leaving intermediate ramp values unchanged,
            # while grain_loader stores targets in float16 (~1.2e-4 floor / ~2.5e-4 ceiling rounding).
            alpha = float(opts.label_smoothing_alpha)
            floor_tol = jnp.float32(alpha + 1e-3)
            ceil_tol = jnp.float32(1.0 - alpha - 1e-3)
            ped_on_clean = jnp.clip(
                jnp.where(
                    ped_on <= floor_tol,
                    jnp.float32(0.0),
                    jnp.where(ped_on >= ceil_tol, jnp.float32(1.0), ped_on),
                ),
                0.0,
                1.0,
            )
            ped_off_clean = jnp.clip(
                jnp.where(
                    ped_off <= floor_tol,
                    jnp.float32(0.0),
                    jnp.where(ped_off >= ceil_tol, jnp.float32(1.0), ped_off),
                ),
                0.0,
                1.0,
            )
        else:
            ped_on_clean = jnp.clip(ped_on, 0.0, 1.0)
            ped_off_clean = jnp.clip(ped_off, 0.0, 1.0)
        e_t = jnp.maximum(ped_on_clean, ped_off_clean)
        w_frame = jnp.float32(1.0) + jnp.float32(opts.pedal_frame_edge_boost) * e_t
        w_edge = jnp.full_like(w_frame, jnp.float32(opts.pedal_edge_weight))
        pedal_ch_weight = jnp.stack([w_edge, w_edge, w_frame], axis=-1)
        masked_pedal_bce = jnp.where(pedal_weight > 0.5, pedal_bce, jnp.float32(0.0))
        loss_pedal = jnp.sum(masked_pedal_bce * pedal_weight * pedal_ch_weight) / jnp.maximum(
            valid_pedal_frames * NUM_PIANO_KEYS, 1.0
        )
    elif opts.pedal_edge_weight != 1.0:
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

    loss_key_release = jnp.float32(0.0)
    pred_key_frame = getattr(logits, "key_frame", None)
    pred_key_offset = getattr(logits, "key_offset", None)
    if (
        pred_key_frame is not None
        and pred_key_offset is not None
        and expected_output.shape[-1] == PACKED_TARGET_WITH_KEY_RELEASE_DIM
    ):
        tgt_key_offset = expected_f32[..., KEY_OFFSET_SLICE]
        tgt_key_frame = expected_f32[..., KEY_FRAME_SLICE]
        pred_key_frame_f32 = pred_key_frame.astype(jnp.float32)
        pred_key_offset_f32 = pred_key_offset.astype(jnp.float32)

        loss_key_frame = jnp.mean(
            optax.losses.sigmoid_binary_cross_entropy(pred_key_frame_f32, tgt_key_frame)
        )
        key_offset_bce = optax.losses.sigmoid_binary_cross_entropy(
            pred_key_offset_f32, tgt_key_offset
        )
        if opts.active_offset_neg_weight != 1.0:
            assert offset_neg_thresh is not None and onset_guard is not None
            key_offset_event = tgt_key_offset > 0.5
            key_offset_guard = _dilate_time_mask(key_offset_event, before=2, after=2)
            active_key_offset_neg_mask = (
                (tgt_key_frame > 0.5)
                & (tgt_key_offset <= offset_neg_thresh)
                & (~key_offset_guard)
                & (~onset_guard)
            )
            key_offset_weight = jnp.where(
                active_key_offset_neg_mask,
                jnp.float32(opts.active_offset_neg_weight),
                jnp.float32(1.0),
            )
            loss_key_offset = jnp.mean(key_offset_bce * key_offset_weight)
        else:
            loss_key_offset = jnp.mean(key_offset_bce)
        loss_key_release = loss_key_frame + loss_key_offset

    total = (
        w["onset"] * loss_onset
        + w["offset"] * loss_offset
        + w["frame"] * loss_frame
        + w["velocity"] * loss_velocity
        + w["pedal"] * loss_pedal
    )
    if opts.finger_release_weight > 0.0:
        total = total + jnp.float32(opts.finger_release_weight) * loss_key_release
    return LossBreakdown(
        total=total,
        onset=loss_onset,
        offset=loss_offset,
        frame=loss_frame,
        velocity=loss_velocity,
        pedal=loss_pedal,
        key_release=loss_key_release,
    )


def compute_transcription_loss(
    logits,
    expected_output,
    *,
    weights: Optional[Mapping[str, float]] = None,
    loss_options: Optional[LossOptions] = None,
) -> Array:
    """Unified mean-normalized factored loss used identically for train, val, and test."""
    return compute_factored_loss_breakdown(
        logits,
        expected_output,
        weights=weights,
        loss_options=loss_options,
    ).total
