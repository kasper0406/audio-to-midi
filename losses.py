import math
from typing import Optional

import jax.numpy as jnp
import numpy as np
import optax
from jaxtyping import Array

# Documented default positive class prior for piano frame activity (~3.5 active keys / 88 ≈ 4%).
# Gives initial logit bias b0 = -log((1 - pi) / pi) = -log(24) ≈ -3.178.
DEFAULT_FRAME_PRIOR: float = 0.04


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


def compute_transcription_loss(logits: Array, expected_output: Array) -> Array:
    """Unified mean unweighted sigmoid BCE loss in float32.

    Normalizing by mean makes the loss independent of window length and frame rate.
    Used identically across training, validation (train.py), and test evaluation (infer.py).
    """
    logits_f32 = logits.astype(jnp.float32)
    targets_f32 = expected_output.astype(jnp.float32)
    return jnp.mean(optax.losses.sigmoid_binary_cross_entropy(logits_f32, targets_f32))
