from functools import partial, lru_cache
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Sequence
import argparse
import inspect
import json
import math
import numbers
import os
import queue
import shutil
import threading
import time
import sys

import equinox as eqx
import jax
import jax.experimental.mesh_utils as mesh_utils
import jax.flatten_util
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp
from orbax.checkpoint.checkpoint_managers import preservation_policy as ocp_preservation_policy
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from jaxtyping import Array, Float
from functools import reduce
from more_itertools import chunked
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, replace
import einops

from audio_to_midi_dataset import AudioToMidiDatasetLoader, visualize_sample, MODEL_AUDIO_LENGTH
from eval_metrics import aggregate_metrics, load_notes_from_csv
from labels import FRAME_SLICE
from losses import (
    DEFAULT_FRAME_PRIOR,
    DEFAULT_LOSS_OPTIONS,
    DEFAULT_LOSS_WEIGHTS,
    DEFAULT_TRAIN_LOSS_OPTIONS,
    DEFAULT_TRAIN_LOSS_WEIGHTS,
    LOSS_HEAD_NAMES,
    LossOptions,
    compute_factored_loss_breakdown,
    compute_transcription_loss,
    estimate_class_prior,
    prior_to_bias,
    validate_loss_options,
    validate_loss_weights,
)
from model import (
    OutputSequenceGenerator,
    VALID_ATTENTION_IMPLEMENTATIONS,
    VALID_BACKBONES,
    VALID_FREQ_ATTENTION_IMPLEMENTATIONS,
    VALID_REMAT_MODES,
    get_model_metadata,
    model_config,
    normalize_remat_mode,
    resolve_config_attention_size,
    resolve_training_attention_implementation,
    validate_model_config,
)
from stems import DEFAULT_HOP_LENGTH, VALID_STEMS
from infer import (
    change_fp_precision,
    checkpoint_has_item,
    restore_model_parameters,
    detailed_event_loss,
    get_model_attention_size,
    infer_checkpoint_ensemble_size,
    make_sharded_restore_target,
    resolve_checkpoint_model_config,
)
from grain_loader import (
    AudioToMidiSource,
    TransformSettings,
    create_dataset_loader,
    derive_deterministic_seed,
)
from maestro_dataset import create_mixed_dataset_loader
from normuon import (
    DEFAULT_NORMUON_BETA2,
    NorMuonVarianceState,
    normuon as normuon_optimizer,
    validate_normuon_beta2,
)
from rope import precompute_frequencies, RopeFreqs

from metrics import (
    DomainMetrics,
    MonitoringConfig,
    MonitoringState,
    TrainingMetricsLogger,
    compute_alert_flags,
    compute_and_record_diag,
    compute_drift_metrics,
    configure_tensorboard,
    update_eval_history_and_compute_slopes,
)
from tensorboardX import SummaryWriter

MODEL_DTYPE = jnp.float32
FORWARD_DTYPE = jnp.bfloat16
BACKWARD_DTYPE = jnp.bfloat16

VALID_OPTIMIZERS = ("muon", "normuon", "adamw")
MUON_FAMILY_OPTIMIZERS = ("muon", "normuon")
DEFAULT_OPTIMIZER = "muon"
VALID_LR_SCHEDULES = ("cosine", "wsd")
DEFAULT_LR_SCHEDULE = "cosine"
DEFAULT_MAX_CHECKPOINTS_TO_KEEP = 5
DEFAULT_SEED = 42
# With consistent_rms=0.2, Muon's elementwise update RMS scales as 0.2 * lr; empirically
# 30x base_learning_rate (3e-3 Muon / 1e-4 AdamW) sits cleanly in the flat optimum with
# >=2x stability headroom below 6e-3 and cuts 1,200-step loss by 58% vs AdamW.
DEFAULT_MUON_LR_MULTIPLIER = 30.0
DEFAULT_BATCH_SIZE = 64
# L2-cache-resident microbatch default for Dual-Axis (T=250 x K=88 tokens/sample):
# keeps FP32 frequency-attention score buffers (~62 MB) inside the RTX 5090's 96 MB L2
# and uses ~3 GiB VRAM with remat=False while maximizing throughput.
DEFAULT_DUAL_AXIS_MINIBATCH_SIZE = 2
DEFAULT_LR_MIN_RATIO = 0.05
DEFAULT_PRIOR_SAMPLE_COUNT = 32
DEFAULT_CHANNEL_SWITCH_PROBABILITY = 0.50
DEFAULT_MONO_FOLD_PROBABILITY = 0.25
DEFAULT_PHONE_MIC_PROBABILITY = 0.20
DEFAULT_EMA_DECAY = 0.999


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class StepAccumulators:
    """Device-resident training step accumulators updated inside JIT (zero per-step syncs)."""

    loss_sum: Array                   # (E,) float32
    head_loss_sums: Dict[str, Array]  # {head: (E,) float32}
    key_rel_loss_sum: Array           # (E,) float32
    loss_counts: Array                # (E,) int32
    valid_step_count: Array           # () int32
    all_invalid_skip_count: Array     # () int32
    partial_skip_count: Array         # () int32
    last_step_valid: Array            # (E,) bool
    last_step_loss: Array             # (E,) float32
    grad_norm_sum: Array              # (E,) float32
    grad_norm_max: Array              # (E,) float32
    clipped_step_count: Array         # (E,) int32
    muon_upd_ratio_sum: Array         # (E,) float32
    adam_upd_ratio_sum: Array         # (E,) float32
    rms_ratio_counts: Array           # (E,) int32 (print-step gated valid updates)


def create_training_shardings(device_mesh) -> tuple[Mesh, NamedSharding, NamedSharding]:
    """Create unified mesh and shardings (replicated + batch-sharded) sharing a single Mesh."""
    batch_mesh = Mesh(device_mesh, axis_names=("batch",))
    replicate_everywhere = NamedSharding(batch_mesh, PartitionSpec())
    batch_sharding = NamedSharding(batch_mesh, PartitionSpec("batch",))
    return batch_mesh, replicate_everywhere, batch_sharding


def _place_replicated(tree, sharding: NamedSharding):
    """Place all array leaves of ``tree`` onto ``sharding`` while leaving non-array leaves untouched."""
    return jax.tree_util.tree_map(
        lambda x: (
            x
            if (isinstance(x, jax.Array) and x.sharding == sharding)
            else jax.device_put(x, sharding)
        )
        if eqx.is_array(x)
        else x,
        tree,
    )


def init_step_accumulators(
    ensemble_size: int,
    sharding: Optional[NamedSharding] = None,
) -> StepAccumulators:
    """Allocate zeroed device accumulators for an ensemble of size ``ensemble_size``."""
    e = int(ensemble_size)
    acc = StepAccumulators(
        loss_sum=jnp.zeros((e,), dtype=jnp.float32),
        head_loss_sums={name: jnp.zeros((e,), dtype=jnp.float32) for name in LOSS_HEAD_NAMES},
        key_rel_loss_sum=jnp.zeros((e,), dtype=jnp.float32),
        loss_counts=jnp.zeros((e,), dtype=jnp.int32),
        valid_step_count=jnp.zeros((), dtype=jnp.int32),
        all_invalid_skip_count=jnp.zeros((), dtype=jnp.int32),
        partial_skip_count=jnp.zeros((), dtype=jnp.int32),
        last_step_valid=jnp.zeros((e,), dtype=jnp.bool_),
        last_step_loss=jnp.zeros((e,), dtype=jnp.float32),
        grad_norm_sum=jnp.zeros((e,), dtype=jnp.float32),
        grad_norm_max=jnp.zeros((e,), dtype=jnp.float32),
        clipped_step_count=jnp.zeros((e,), dtype=jnp.int32),
        muon_upd_ratio_sum=jnp.zeros((e,), dtype=jnp.float32),
        adam_upd_ratio_sum=jnp.zeros((e,), dtype=jnp.float32),
        rms_ratio_counts=jnp.zeros((e,), dtype=jnp.int32),
    )
    if sharding is not None:
        acc = _place_replicated(acc, sharding)
    return acc


class _DevicePrefetchIterator:
    """Bounded background-thread H2D prefetcher using ``jax.device_put``."""

    _END = object()
    _CLOSED = object()

    def __init__(self, iterable, size: int = 2, device=None):
        self._iterable = iterable
        self._size = int(size)
        self._device = device
        self._closed = False
        self._finished = False
        self._stop_event = threading.Event()
        self._queue: Optional[queue.Queue] = None
        self._thread: Optional[threading.Thread] = None
        self._source_iter = iter(iterable)
        self._sync_iter = None

        if self._size <= 0:
            self._sync_iter = self._source_iter
        else:
            self._queue = queue.Queue(maxsize=self._size)
            self._thread = threading.Thread(
                target=self._worker,
                name="jax-h2d-prefetch",
                daemon=True,
            )
            self._thread.start()

    def _put_with_cancel(self, payload) -> bool:
        assert self._queue is not None
        while not self._stop_event.is_set():
            try:
                self._queue.put(payload, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _worker(self) -> None:
        it = self._source_iter
        try:
            for item in it:
                if self._stop_event.is_set():
                    return
                device_item = (
                    jax.device_put(item)
                    if self._device is None
                    else jax.device_put(item, self._device)
                )
                if not self._put_with_cancel(("item", device_item)):
                    return
        except BaseException as exc:
            if not self._stop_event.is_set():
                self._put_with_cancel(("error", exc))
        else:
            self._put_with_cancel(("end", self._END))
        finally:
            close_fn = getattr(it, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def __iter__(self):
        return self

    def __next__(self):
        if self._closed or self._finished:
            raise StopIteration
        if self._sync_iter is not None:
            item = next(self._sync_iter)
            return (
                jax.device_put(item)
                if self._device is None
                else jax.device_put(item, self._device)
            )
        assert self._queue is not None
        while not self._closed and not self._finished:
            try:
                kind, payload = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if kind == "item":
                if self._closed:
                    raise StopIteration
                return payload
            if kind == "error":
                self._finished = True
                self.close()
                raise payload
            # "end" or "closed"
            self._finished = True
            self.close()
            raise StopIteration
        raise StopIteration

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        if self._queue is not None:
            # Drain buffered items and push a non-blocking closed sentinel so any consumer
            # currently blocked in queue.get() wakes immediately and raises StopIteration.
            for _ in range(4):
                while True:
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        break
                try:
                    self._queue.put_nowait(("closed", self._CLOSED))
                    break
                except queue.Full:
                    continue
        # Close the upstream iterator before joining so a worker blocked in upstream next() unblocks.
        for candidate in (self._source_iter, self._iterable):
            close_fn = getattr(candidate, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def __del__(self):
        try:
            self._stop_event.set()
        except Exception:
            pass


def prefetch_to_device(iterable, size: int = 2, device=None) -> _DevicePrefetchIterator:
    """Prefetch batches from ``iterable`` onto a JAX device in a background daemon thread.

    Maintains up to ``size`` in-flight device-resident batches in a bounded queue so H2D
    transfers overlap with device execution. Worker exceptions propagate cleanly to the
    consumer; call ``close()`` or use as a context manager to shut down cleanly on early exit.
    """
    if size < 0:
        raise ValueError(f"prefetch size must be >= 0, got {size}")
    return _DevicePrefetchIterator(iterable, size=size, device=device)


def validate_ema_decay(ema_decay: float) -> float:
    """Validate EMA decay in [0.0, 1.0); 0.0 disables EMA."""
    if isinstance(ema_decay, (bool, np.bool_)) or not 0.0 <= float(ema_decay) < 1.0:
        raise ValueError(f"ema_decay must be finite and in [0.0, 1.0), got {ema_decay!r}")
    return float(ema_decay)


def init_ema_params(model_or_params):
    """Extract trainable inexact leaves and cast all floating leaves strictly to a fresh FP32 copy.

    Using ``copy=True`` ensures EMA buffers never alias ``params`` buffers under JAX
    ``donate="all-except-first"`` JIT execution when ``params`` are already FP32.
    """
    params = eqx.filter(model_or_params, eqx.is_inexact_array)
    return jax.tree_util.tree_map(
        lambda x: jnp.array(x, dtype=jnp.float32, copy=True) if eqx.is_inexact_array(x) else x,
        params,
    )


def compute_ema_effective_decay(ema_decay: float, ema_step) -> Array:
    """Warmup-adjusted EMA decay: ``min(ema_decay, (1 + ema_step) / (10 + ema_step))`` in FP32."""
    step_f32 = jnp.asarray(ema_step, dtype=jnp.float32)
    warmup_decay = (jnp.float32(1.0) + step_f32) / (jnp.float32(10.0) + step_f32)
    return jnp.minimum(jnp.float32(ema_decay), warmup_decay)


def update_ema_params(ema_params, new_params, ema_decay: float, ema_step):
    """Update FP32 EMA weights from ``new_params`` and increment ``ema_step``.

    All arithmetic and returned leaves are strictly ``jnp.float32`` so small updates
    never stall under BF16 precision.
    """
    decay = compute_ema_effective_decay(ema_decay, ema_step)
    one_minus_decay = jnp.float32(1.0) - decay

    def _update_leaf(ema_leaf, param_leaf):
        if not eqx.is_inexact_array(ema_leaf):
            return ema_leaf
        ema_f32 = ema_leaf.astype(jnp.float32)
        param_f32 = param_leaf.astype(jnp.float32)
        return ema_f32 + one_minus_decay * (param_f32 - ema_f32)

    next_ema_params = jax.tree_util.tree_map(_update_leaf, ema_params, new_params)
    next_ema_step = jnp.asarray(ema_step, dtype=jnp.int32) + jnp.int32(1)
    return next_ema_params, next_ema_step


def _ensemble_size_from_tree(tree) -> int:
    for leaf in jax.tree_util.tree_leaves(tree):
        if eqx.is_inexact_array(leaf) and leaf.ndim >= 1:
            return int(leaf.shape[0])
    return 1


def reset_ema_for_members(
    ema_params_ensemble,
    ema_step_ensemble,
    model_ensemble,
    replaced_indices: Sequence[int],
):
    """Reset FP32 EMA weights and warmup counters (`ema_step = 0`) for replaced ensemble members."""
    indices = [int(i) for i in replaced_indices]
    if not indices:
        return ema_params_ensemble, ema_step_ensemble
    replacement_params = eqx.filter(model_ensemble, eqx.is_inexact_array)
    idx_arr = jnp.asarray(indices, dtype=jnp.int32)

    def _reset_leaf(ema_leaf, param_leaf):
        if not eqx.is_inexact_array(ema_leaf):
            return ema_leaf
        updated = jnp.array(ema_leaf, dtype=jnp.float32, copy=True)
        return updated.at[idx_arr, ...].set(param_leaf[idx_arr, ...].astype(jnp.float32))

    new_ema_params = jax.tree_util.tree_map(_reset_leaf, ema_params_ensemble, replacement_params)
    new_ema_step = jnp.array(ema_step_ensemble, dtype=jnp.int32, copy=True).at[idx_arr].set(jnp.int32(0))
    return new_ema_params, new_ema_step


def clear_stale_root_metadata_if_empty(
    checkpoint_path: Path,
    *,
    step_prefix: Optional[str] = None,
) -> bool:
    """Remove stale Orbax root metadata in a checkpoint dir that has NO saved steps.

    Orbax writes ``<ckpt_dir>/metadata/_ROOT_METADATA`` at CheckpointManager init time
    before any step is saved, and refuses to overwrite it on subsequent runs. If an
    earlier run with a different architecture failed before saving step 1, clearing the
    empty directory's stale root metadata ensures the new architecture's metadata is
    persisted cleanly. Never deletes anything if any saved step exists.
    """
    ckpt_dir = Path(checkpoint_path)
    if not ckpt_dir.exists():
        return False

    probe_mgr = ocp.CheckpointManager(
        ckpt_dir,
        options=ocp.CheckpointManagerOptions(read_only=True, step_prefix=step_prefix),
    )
    if probe_mgr.latest_step() is not None or len(probe_mgr.all_steps()) > 0:
        return False

    # Belt-and-suspenders guard: never clear metadata if any step dir exists on disk.
    prefix_token = f"{step_prefix}_" if step_prefix else None
    for child in ckpt_dir.iterdir():
        if not child.is_dir():
            continue
        if child.name.isdigit():
            return False
        if prefix_token is not None and child.name.startswith(prefix_token):
            suffix = child.name[len(prefix_token):]
            if suffix.isdigit():
                return False

    removed = False
    meta_dir = ckpt_dir / "metadata"
    if meta_dir.exists():
        if meta_dir.is_dir():
            shutil.rmtree(meta_dir)
        else:
            meta_dir.unlink()
        removed = True

    root_meta_file = ckpt_dir / "_ROOT_METADATA"
    if root_meta_file.exists():
        root_meta_file.unlink()
        removed = True

    return removed


def create_training_checkpoint_manager(
    checkpoint_path: Path,
    *,
    active_config: Mapping[str, object],
    options: ocp.CheckpointManagerOptions,
    item_names: Sequence[str],
    existing_step: Optional[int] = None,
) -> ocp.CheckpointManager:
    """Create the training Orbax CheckpointManager, clearing stale root metadata when empty."""
    if existing_step is None:
        clear_stale_root_metadata_if_empty(
            checkpoint_path,
            step_prefix=getattr(options, "step_prefix", None),
        )
    return ocp.CheckpointManager(
        checkpoint_path,
        options=options,
        item_names=tuple(item_names),
        metadata=get_model_metadata(dict(active_config)),
    )


def resolve_training_model_config(
    checkpoint_path: Path,
    *,
    stem: str,
    backbone: Optional[str] = None,
    stem_mono: Optional[bool] = None,
    dual_axis_dim: Optional[int] = None,
    dual_axis_heads: Optional[int] = None,
    num_dual_axis_layers: Optional[int] = None,
    dual_axis_ffn_expansion: Optional[float] = None,
    dual_axis_single_ffn: Optional[bool] = None,
    finger_release_head: Optional[bool] = None,
    decoder_feedback_kernel_size: Optional[int] = None,
    finger_release_refine: Optional[bool] = None,
    finger_release_refine_kernel_size: Optional[int] = None,
    finger_release_refine_dim: Optional[int] = None,
    explicit_args: Sequence[str] | set[str] = (),
) -> tuple[dict, int | None]:
    """Resolve the model config before constructing the model, honoring any existing checkpoint.

    Explicit architecture flags must agree with the saved model configuration.
    """
    explicit = set(explicit_args)
    resolved_backbone = model_config["backbone"] if backbone is None else str(backbone)
    resolved_stem_mono = bool(model_config["stem_mono"]) if stem_mono is None else bool(stem_mono)
    resolved_da_dim = model_config["dual_axis_dim"] if dual_axis_dim is None else int(dual_axis_dim)
    resolved_da_heads = model_config["dual_axis_heads"] if dual_axis_heads is None else int(dual_axis_heads)
    resolved_da_layers = (
        model_config["num_dual_axis_layers"]
        if num_dual_axis_layers is None
        else int(num_dual_axis_layers)
    )
    resolved_da_ffn_exp = (
        float(model_config["dual_axis_ffn_expansion"])
        if dual_axis_ffn_expansion is None
        else float(dual_axis_ffn_expansion)
    )
    def _require_optional_bool(name: str, val, default: bool) -> bool:
        if val is None:
            return bool(default)
        if not isinstance(val, bool):
            raise ValueError(f"{name} must be a bool, got {val!r}")
        return val

    def _require_optional_int(name: str, val, default: int) -> int:
        if val is None:
            return int(default)
        if isinstance(val, bool) or not isinstance(val, numbers.Integral):
            raise ValueError(f"{name} must be an integer, got {val!r}")
        return int(val)

    resolved_da_single_ffn = _require_optional_bool(
        "dual_axis_single_ffn", dual_axis_single_ffn, model_config["dual_axis_single_ffn"]
    )
    resolved_finger_release = _require_optional_bool(
        "finger_release_head", finger_release_head, model_config["finger_release_head"]
    )
    resolved_fb_k = _require_optional_int(
        "decoder_feedback_kernel_size",
        decoder_feedback_kernel_size,
        model_config["decoder_feedback_kernel_size"],
    )
    if resolved_fb_k != 0 and (resolved_fb_k < 5 or resolved_fb_k % 2 == 0):
        raise ValueError(
            f"decoder_feedback_kernel_size must be 0 (disabled) or an odd integer >= 5, got {resolved_fb_k}"
        )
    resolved_fr_refine = _require_optional_bool(
        "finger_release_refine", finger_release_refine, model_config["finger_release_refine"]
    )
    resolved_fr_refine_k = _require_optional_int(
        "finger_release_refine_kernel_size",
        finger_release_refine_kernel_size,
        model_config["finger_release_refine_kernel_size"],
    )
    if resolved_fr_refine_k < 3 or resolved_fr_refine_k % 2 == 0:
        raise ValueError(
            f"finger_release_refine_kernel_size must be an odd integer >= 3, got {resolved_fr_refine_k}"
        )
    resolved_fr_refine_dim = _require_optional_int(
        "finger_release_refine_dim",
        finger_release_refine_dim,
        model_config["finger_release_refine_dim"],
    )
    if resolved_fr_refine_dim < 4:
        raise ValueError(
            f"finger_release_refine_dim must be an integer >= 4, got {resolved_fr_refine_dim}"
        )

    ckpt_dir = Path(checkpoint_path)
    step_to_restore = None
    ckpt_metadata = None
    if ckpt_dir.exists():
        probe_mgr = ocp.CheckpointManager(
            ckpt_dir,
            options=ocp.CheckpointManagerOptions(read_only=True),
        )
        step_to_restore = probe_mgr.latest_step()
        if step_to_restore is not None:
            ckpt_metadata = probe_mgr.metadata()

    if step_to_restore is None:
        active_config = dict(model_config)
        active_config["stem"] = stem
        active_config["backbone"] = resolved_backbone
        active_config["stem_mono"] = resolved_stem_mono
        active_config["dual_axis_dim"] = resolved_da_dim
        active_config["dual_axis_heads"] = resolved_da_heads
        active_config["num_dual_axis_layers"] = resolved_da_layers
        active_config["dual_axis_ffn_expansion"] = resolved_da_ffn_exp
        active_config["dual_axis_single_ffn"] = resolved_da_single_ffn
        active_config["finger_release_head"] = resolved_finger_release
        active_config["decoder_feedback_kernel_size"] = resolved_fb_k
        active_config["finger_release_refine"] = resolved_fr_refine
        active_config["finger_release_refine_kernel_size"] = resolved_fr_refine_k
        active_config["finger_release_refine_dim"] = resolved_fr_refine_dim
        validate_model_config(active_config)
        return active_config, None

    resolved = resolve_checkpoint_model_config(ckpt_metadata)
    if "stem" in explicit and stem != resolved["stem"]:
        raise ValueError(
            f"Cannot resume checkpoint at {ckpt_dir} (step {step_to_restore}) with "
            f"--stem={stem!r}: checkpoint was saved with stem={resolved['stem']!r}."
        )
    if "backbone" in explicit and resolved_backbone != resolved["backbone"]:
        raise ValueError(
            f"Cannot resume checkpoint at {ckpt_dir} (step {step_to_restore}) with "
            f"--backbone={resolved_backbone!r}: checkpoint was saved with backbone={resolved['backbone']!r}."
        )
    if "stem_mono" in explicit and resolved_stem_mono != bool(resolved["stem_mono"]):
        raise ValueError(
            f"Cannot resume checkpoint at {ckpt_dir} (step {step_to_restore}) with "
            f"--stem-mono={resolved_stem_mono}: checkpoint was saved with stem_mono={bool(resolved['stem_mono'])}."
        )
    if "dual_axis_dim" in explicit and resolved_da_dim != int(resolved["dual_axis_dim"]):
        raise ValueError(
            f"Cannot resume checkpoint at {ckpt_dir} (step {step_to_restore}) with "
            f"--dual-axis-dim={resolved_da_dim}: checkpoint was saved with "
            f"dual_axis_dim={resolved['dual_axis_dim']}."
        )
    if "dual_axis_heads" in explicit and resolved_da_heads != int(resolved["dual_axis_heads"]):
        raise ValueError(
            f"Cannot resume checkpoint at {ckpt_dir} (step {step_to_restore}) with "
            f"--dual-axis-heads={resolved_da_heads}: checkpoint was saved with "
            f"dual_axis_heads={resolved['dual_axis_heads']}."
        )
    if "dual_axis_layers" in explicit and resolved_da_layers != int(resolved["num_dual_axis_layers"]):
        raise ValueError(
            f"Cannot resume checkpoint at {ckpt_dir} (step {step_to_restore}) with "
            f"--dual-axis-layers={resolved_da_layers}: checkpoint was saved with "
            f"num_dual_axis_layers={resolved['num_dual_axis_layers']}."
        )
    if "dual_axis_ffn_expansion" in explicit and abs(
        resolved_da_ffn_exp - float(resolved["dual_axis_ffn_expansion"])
    ) > 1e-6:
        raise ValueError(
            f"Cannot resume checkpoint at {ckpt_dir} (step {step_to_restore}) with "
            f"--dual-axis-ffn-expansion={resolved_da_ffn_exp}: checkpoint was saved with "
            f"dual_axis_ffn_expansion={resolved['dual_axis_ffn_expansion']}."
        )
    if "dual_axis_single_ffn" in explicit and resolved_da_single_ffn != bool(
        resolved.get("dual_axis_single_ffn", False)
    ):
        raise ValueError(
            f"Cannot resume checkpoint at {ckpt_dir} (step {step_to_restore}) with "
            f"--dual-axis-single-ffn={resolved_da_single_ffn}: checkpoint was saved with "
            f"dual_axis_single_ffn={bool(resolved.get('dual_axis_single_ffn', False))}."
        )
    if "finger_release_head" in explicit and resolved_finger_release != bool(
        resolved.get("finger_release_head", False)
    ):
        raise ValueError(
            f"Cannot resume checkpoint at {ckpt_dir} (step {step_to_restore}) with "
            f"--finger-release-head={resolved_finger_release}: checkpoint was saved with "
            f"finger_release_head={bool(resolved.get('finger_release_head', False))}."
        )
    if "decoder_feedback_kernel_size" in explicit and resolved_fb_k != int(
        resolved.get("decoder_feedback_kernel_size", model_config["decoder_feedback_kernel_size"])
    ):
        raise ValueError(
            f"Cannot resume checkpoint at {ckpt_dir} (step {step_to_restore}) with "
            f"--decoder-feedback-kernel-size={resolved_fb_k}: checkpoint was saved with "
            f"decoder_feedback_kernel_size={int(resolved.get('decoder_feedback_kernel_size', 0))}."
        )
    if "finger_release_refine" in explicit and resolved_fr_refine != bool(
        resolved.get("finger_release_refine", False)
    ):
        raise ValueError(
            f"Cannot resume checkpoint at {ckpt_dir} (step {step_to_restore}) with "
            f"--finger-release-refine={resolved_fr_refine}: checkpoint was saved with "
            f"finger_release_refine={bool(resolved.get('finger_release_refine', False))}."
        )
    if "finger_release_refine_kernel_size" in explicit and resolved_fr_refine_k != int(
        resolved.get(
            "finger_release_refine_kernel_size",
            model_config["finger_release_refine_kernel_size"],
        )
    ):
        raise ValueError(
            f"Cannot resume checkpoint at {ckpt_dir} (step {step_to_restore}) with "
            f"--finger-release-refine-kernel-size={resolved_fr_refine_k}: checkpoint was saved with "
            f"finger_release_refine_kernel_size={int(resolved.get('finger_release_refine_kernel_size', model_config['finger_release_refine_kernel_size']))}."
        )
    if "finger_release_refine_dim" in explicit and resolved_fr_refine_dim != int(
        resolved.get("finger_release_refine_dim", model_config["finger_release_refine_dim"])
    ):
        raise ValueError(
            f"Cannot resume checkpoint at {ckpt_dir} (step {step_to_restore}) with "
            f"--finger-release-refine-dim={resolved_fr_refine_dim}: checkpoint was saved with "
            f"finger_release_refine_dim={int(resolved.get('finger_release_refine_dim', model_config['finger_release_refine_dim']))}."
        )
    validate_model_config(resolved)
    return resolved, step_to_restore


def restore_training_checkpoint(
    checkpoint_manager: ocp.CheckpointManager,
    checkpoint_path: Path,
    step_to_restore: int,
    audio_to_midi_ensemble,
    model_states,
    sharding: NamedSharding,
    *,
    ema_decay: float = 0.0,
):
    """Restore model params, state, and optional FP32 EMA state from an Orbax checkpoint.

    100% backward-compatible with legacy ``('params', 'state')``-only checkpoints: when
    ``ema_decay > 0.0`` and the checkpoint does not contain ``ema_params``, EMA weights are
    initialized in FP32 from the restored ``params`` with ``ema_step = 0``.
    """
    ema_decay = validate_ema_decay(ema_decay)
    use_ema = ema_decay > 0.0
    ensemble_size = _ensemble_size_from_tree(audio_to_midi_ensemble)

    filtered_model, static_model = eqx.partition(audio_to_midi_ensemble, eqx.is_inexact_array)
    filtered_model_restore = make_sharded_restore_target(filtered_model, sharding)
    model_states_restore = make_sharded_restore_target(model_states, sharding)

    step_prefix = getattr(getattr(checkpoint_manager, "_options", None), "step_prefix", None)
    step_name = f"{step_prefix}_{step_to_restore}" if step_prefix else str(step_to_restore)
    step_dir = Path(checkpoint_path) / step_name
    has_ema_params = use_ema and (step_dir / "ema_params").exists()
    has_ema_state = has_ema_params and (step_dir / "ema_state").exists()

    restored_params = restore_model_parameters(step_dir / "params", filtered_model_restore)
    restore_args = {}
    if jax.tree.leaves(model_states):
        restore_args["state"] = ocp.args.StandardRestore(model_states_restore)
    if has_ema_state:
        restore_args["ema_state"] = ocp.args.JsonRestore()
    restored_map = (
        checkpoint_manager.restore(step_to_restore, args=ocp.args.Composite(**restore_args))
        if restore_args else {}
    )
    restored_model = eqx.combine(restored_params, static_model)
    restored_states = restored_map["state"] if "state" in restore_args else model_states

    if not use_ema:
        return restored_model, restored_states, None, None

    if has_ema_params:
        ema_target = make_sharded_restore_target(init_ema_params(filtered_model), sharding)
        ema_params_ensemble = restore_model_parameters(step_dir / "ema_params", ema_target)
        ema_step_list = None
        if has_ema_state and isinstance(restored_map["ema_state"], dict):
            raw_steps = restored_map["ema_state"].get("ema_step")
            if isinstance(raw_steps, list) and len(raw_steps) == ensemble_size:
                ema_step_list = [int(s) for s in raw_steps]
            elif isinstance(raw_steps, (int, float)):
                ema_step_list = [int(raw_steps)] * ensemble_size
        if ema_step_list is None:
            ema_step_list = [int(step_to_restore)] * ensemble_size
        ema_step_ensemble = jnp.asarray(ema_step_list, dtype=jnp.int32)
    else:
        print(
            f"Checkpoint at step {step_to_restore} has no 'ema_params'; "
            "initializing FP32 EMA weights from restored params."
        )
        ema_params_ensemble = init_ema_params(restored_model)
        ema_step_ensemble = jnp.zeros((ensemble_size,), dtype=jnp.int32)

    return restored_model, restored_states, ema_params_ensemble, ema_step_ensemble


def build_transform_settings(
    *,
    rir_dir: Optional[Path | str] = None,
    channel_switch_probability: float = DEFAULT_CHANNEL_SWITCH_PROBABILITY,
    mono_fold_probability: float = DEFAULT_MONO_FOLD_PROBABILITY,
    phone_mic_probability: float = DEFAULT_PHONE_MIC_PROBABILITY,
    distractor_dir: Optional[Path | str] = None,
    distractor_probability: float = 0.0,
    distractor_negative_probability: float = 0.0,
    farfield_dir: Optional[Path | str] = None,
    farfield_rir_dir: Optional[Path | str] = None,
    farfield_probability: float = 0.0,
    farfield_negative_probability: float = 0.0,
    seed: Optional[int] = None,
) -> TransformSettings:
    """Build default training ``TransformSettings`` with optional RIR, distractor, and far-field overrides."""
    settings = TransformSettings(
        pan_probability=0.15,
        channel_switch_probability=channel_switch_probability,
        mono_fold_probability=mono_fold_probability,
        random_erasing_probability=0.0,
        mixup_probability=0.0,
        gain_probability=0.4,
        noise_probability=0.25,
        label_smoothing_alpha=0.0,
        tuning_jitter_probability=0.2,
        reverb_probability=0.2,
        eq_probability=0.25,
        phone_mic_probability=phone_mic_probability,
        rir_dir=None if rir_dir is None else str(rir_dir),
        seed=None if seed is None else int(seed),
        gain_max_db=3.0,
        eq_max_db=3.0,
        reverb_min_wet=0.10,
        reverb_max_wet=0.35,
        reverb_max_rt60=0.60,
    )

    if (
        distractor_dir is not None
        or distractor_probability != 0.0
        or distractor_negative_probability != 0.0
    ):
        settings = replace(
            settings,
            distractor_dir=None if distractor_dir is None else str(distractor_dir),
            distractor_probability=distractor_probability,
            distractor_negative_probability=distractor_negative_probability,
        )

    if (
        farfield_dir is not None
        or farfield_rir_dir is not None
        or farfield_probability != 0.0
        or farfield_negative_probability != 0.0
    ):
        settings = replace(
            settings,
            farfield_dir=None if farfield_dir is None else str(farfield_dir),
            farfield_rir_dir=None if farfield_rir_dir is None else str(farfield_rir_dir),
            farfield_probability=farfield_probability,
            farfield_negative_probability=farfield_negative_probability,
        )

    return settings

@eqx.filter_jit(donate="all")
def compute_loss_from_output(logits, expected_output):
    return compute_transcription_loss(logits, expected_output)


@eqx.filter_jit(donate="all-except-first")
@eqx.filter_value_and_grad(has_aux=True)
def compute_loss(model_back_precision, state, audio, rope_freqs, expected_outputs, key):
    batch_size = audio.shape[0]
    batched_keys = jax.random.split(key, num=batch_size)
    model_forward = change_fp_precision(model_back_precision, dtype=FORWARD_DTYPE)
    if isinstance(model_forward, OutputSequenceGenerator):
        audio = audio.astype(dtype=jnp.float32)
    else:
        audio = audio.astype(dtype=FORWARD_DTYPE)
    (logits, probs), state = jax.vmap(
        model_forward, in_axes=(0, None, None, 0, None), out_axes=(0, None), axis_name="batch",
    )(audio, state, rope_freqs, batched_keys, True)

    logits = jax.tree_util.tree_map(lambda x: x.astype(dtype=jnp.float32), logits)  # Calculate the actual losses with float32 precision
    expected_outputs = expected_outputs.astype(dtype=jnp.float32)
    loss = jax.vmap(compute_loss_from_output, in_axes=(0, 0))(logits, expected_outputs)
    return jnp.mean(loss), state


def make_loss_fn(
    loss_weights: Optional[Mapping[str, float]] = None,
    *,
    loss_options: Optional[LossOptions] = None,
    remat_transformer: bool | str = False,
    attention_implementation: Optional[str] = "auto",
    freq_attention_implementation: Optional[str] = "auto",
):
    """Build a JIT-compiled `value_and_grad(has_aux=True)` training loss with static head weights.

    Returns `(total_loss, (new_state, head_losses_dict)), grads` where `head_losses_dict`
    contains the raw unweighted per-head losses (`onset`, `offset`, `frame`, `velocity`, `pedal`).
    """
    resolved_weights = validate_loss_weights(loss_weights)
    resolved_loss_options = validate_loss_options(loss_options)
    remat_mode = normalize_remat_mode(remat_transformer)
    if (
        attention_implementation is not None
        and attention_implementation not in VALID_ATTENTION_IMPLEMENTATIONS
    ):
        raise ValueError(
            f"Unknown attention_implementation {attention_implementation!r}; "
            f"expected one of {VALID_ATTENTION_IMPLEMENTATIONS}"
        )
    if (
        freq_attention_implementation is not None
        and freq_attention_implementation not in VALID_FREQ_ATTENTION_IMPLEMENTATIONS
    ):
        raise ValueError(
            f"Unknown freq_attention_implementation {freq_attention_implementation!r}; "
            f"expected one of {VALID_FREQ_ATTENTION_IMPLEMENTATIONS}"
        )
    attn_impl = attention_implementation
    freq_attn_impl = freq_attention_implementation
    # Keep weights as a static closure of Python floats so JAX JIT compiles without tracing them.
    static_weights = tuple((head, float(resolved_weights[head])) for head in LOSS_HEAD_NAMES)
    weights_dict = dict(static_weights)

    def _per_sample_loss_and_heads(logits, expected_output):
        breakdown = compute_factored_loss_breakdown(
            logits,
            expected_output,
            weights=weights_dict,
            loss_options=resolved_loss_options,
        )
        head_losses = {
            "onset": breakdown.onset,
            "offset": breakdown.offset,
            "frame": breakdown.frame,
            "velocity": breakdown.velocity,
            "pedal": breakdown.pedal,
            "key_rel": (
                breakdown.key_release
                if breakdown.key_release is not None
                else jnp.float32(0.0)
            ),
        }
        return breakdown.total, head_losses

    @eqx.filter_jit(donate="all-except-first")
    @eqx.filter_value_and_grad(has_aux=True)
    def _compute_loss(model_back_precision, state, audio, rope_freqs, expected_outputs, key):
        batch_size = audio.shape[0]
        batched_keys = jax.random.split(key, num=batch_size)
        model_forward = change_fp_precision(model_back_precision, dtype=FORWARD_DTYPE)
        if isinstance(model_forward, OutputSequenceGenerator):
            # Promote audio directly to float32 for the FP32 STFT stem (avoids lossy f16->bf16->f32 truncation).
            audio = audio.astype(dtype=jnp.float32)
            (logits, probs), state = jax.vmap(
                lambda a, s, rf, k: model_forward(
                    a,
                    s,
                    rf,
                    k,
                    True,
                    remat_transformer=remat_mode,
                    attention_implementation=attn_impl,
                    freq_attention_implementation=freq_attn_impl,
                ),
                in_axes=(0, None, None, 0),
                out_axes=(0, None),
                axis_name="batch",
            )(audio, state, rope_freqs, batched_keys)
        else:
            audio = audio.astype(dtype=FORWARD_DTYPE)
            (logits, probs), state = jax.vmap(
                model_forward, in_axes=(0, None, None, 0, None), out_axes=(0, None), axis_name="batch",
            )(audio, state, rope_freqs, batched_keys, True)

        logits = jax.tree_util.tree_map(lambda x: x.astype(dtype=jnp.float32), logits)  # Calculate the actual losses with float32 precision
        expected_outputs = expected_outputs.astype(dtype=jnp.float32)
        losses, head_losses = jax.vmap(_per_sample_loss_and_heads, in_axes=(0, 0))(
            logits, expected_outputs
        )
        mean_head_losses = {k: jnp.mean(v) for k, v in head_losses.items()}
        return jnp.mean(losses), (state, mean_head_losses)

    return _compute_loss


_DEFAULT_STEP_LOSS_FN = make_loss_fn()

@eqx.filter_vmap(in_axes=(None, None, None, eqx.if_array(0), eqx.if_array(0), None))
def compute_model_output_frames(batch_size, sample_rate: int, audio_duration: float, model, state, rope_freqs: RopeFreqs):
    # TODO(knielsen): Find a better way of doing this
    (find_shape_output_logits, _), _ = jax.vmap(model, in_axes=(0, None, None), out_axes=(0, None), axis_name="batch")(
        jnp.zeros((batch_size, 2, int(sample_rate * audio_duration))),
        state,
        rope_freqs,
    )
    frame_logits = find_shape_output_logits.frame
    num_model_output_frames = frame_logits.shape[1]  # Output 0 is the batch size
    return num_model_output_frames

@lru_cache
def load_test_set(
    testset_dir: Path,
    num_model_output_frames: int,
    sharding,
    batch_size: int,
    apply_sustain: bool = True,
):
    sample_names = AudioToMidiDatasetLoader.load_sample_names(testset_dir)

    batches = []
    for sample_name in sample_names:
        # print(f"Loading {sample_name}")
        midi_events, audio, _sample_names = AudioToMidiDatasetLoader.load_samples(
            testset_dir,
            num_model_output_frames,
            [sample_name],
            AudioToMidiDatasetLoader.SAMPLE_RATE,
            MODEL_AUDIO_LENGTH,
            skip_cache=True,
            apply_sustain=apply_sustain,
        )
        batches.append((sample_name, audio, midi_events))
    return batches

def compute_testset_loss_individual(
    model_ensemble,
    state_ensemble,
    rope_freqs: RopeFreqs,
    testset_dir: Path,
    num_model_output_frames: int,
    key: jax.random.PRNGKey,
    sharding,
    batch_size: int = 32,
    loss_weights: Optional[Mapping[str, float]] = None,
    apply_sustain: bool = True,
    attention_implementation: Optional[str] = None,
    loss_options: Optional[LossOptions] = None,
):
    resolved_loss_weights = None if loss_weights is None else validate_loss_weights(loss_weights)
    resolved_loss_options = validate_loss_options(loss_options)
    if apply_sustain:
        batches = load_test_set(testset_dir, num_model_output_frames, sharding, batch_size=batch_size)
    else:
        batches = load_test_set(
            testset_dir,
            num_model_output_frames,
            sharding,
            batch_size=batch_size,
            apply_sustain=False,
        )
    print("Loaded test set")

    @eqx.filter_jit(donate="all-except-first")
    def testset_loss_function(logits, expected_output):
        return compute_transcription_loss(
            logits,
            expected_output,
            weights=resolved_loss_weights,
            loss_options=resolved_loss_options,
        )

    @eqx.filter_jit
    @eqx.filter_vmap(
        in_axes=(eqx.if_array(0), eqx.if_array(0), None, None),
        out_axes=(eqx.if_array(0), eqx.if_array(0), eqx.if_array(0))
    )
    def run_inference_single_model(inference_model, state, audio, midi_events):
        # Compute the full batched model, even though we only compute one audio sample
        pretend_batch_audio = jnp.zeros((1, *audio.shape), dtype=FORWARD_DTYPE)
        pretend_batch_audio = pretend_batch_audio.at[0, ...].set(audio.astype(FORWARD_DTYPE))

        pretend_batch_midi_events = jnp.zeros((1, *midi_events.shape), dtype=MODEL_DTYPE)
        pretend_batch_midi_events = pretend_batch_midi_events.at[0, ...].set(midi_events.astype(MODEL_DTYPE))

        if isinstance(inference_model, OutputSequenceGenerator) and attention_implementation is not None:
            (logits, probs), _new_state = jax.vmap(
                lambda a, s, rf: inference_model(
                    a, s, rf, attention_implementation=attention_implementation
                ),
                in_axes=(0, None, None),
                out_axes=(0, None),
                axis_name="batch",
            )(pretend_batch_audio, state, rope_freqs)
        else:
            (logits, probs), _new_state = jax.vmap(
                inference_model, in_axes=(0, None, None), out_axes=(0, None), axis_name="batch"
            )(pretend_batch_audio, state, rope_freqs)
        logits = jax.tree_util.tree_map(lambda x: x.astype(MODEL_DTYPE), logits)
        probs = jax.tree_util.tree_map(lambda x: x.astype(MODEL_DTYPE), probs)
        test_losses = jax.vmap(testset_loss_function)(logits, pretend_batch_midi_events)
        packed_logits = logits.to_packed()
        packed_probs = probs.to_packed()
        return packed_logits[0, ...], packed_probs[0, ...], test_losses[0, ...]

    generate_visualizations = len(batches) < 30

    inference_model = change_fp_precision(model_ensemble, dtype=FORWARD_DTYPE)
    inference_model = eqx.nn.inference_mode(inference_model)
    loss_map = {}
    for sample_name, audios, midi_events in batches:
        logits_all = []
        probs_all = []
        test_losses_all = []
        for audio, midi_event in zip(audios, midi_events):
            logits, probs, test_losses = run_inference_single_model(inference_model, state_ensemble, audio, midi_event)

            if len(logits_all) == 0:
                # TODO: Nicer way to initialize?
                logits_all = [ [] for _i in range(logits.shape[0])]
                probs_all = [ [] for _i in range(logits.shape[0])]
                test_losses_all = [ [] for _i in range(logits.shape[0])]

            for i in range(logits.shape[0]):
                logits_all[i].append(logits[i, ...])
                probs_all[i].append(probs[i, ...])
                test_losses_all[i].append(test_losses[i, ...])

        test_losses = []
        hit_rates = []
        eventized_diffs = []
        phantom_note_diffs = []
        missed_note_diffs = []
        mir_eval_metrics = []
        visualizations = []
        duration_per_frame = MODEL_AUDIO_LENGTH / float(num_model_output_frames)
        csv_path = Path(testset_dir) / f"{sample_name}.csv"
        for _logits, probs, np_test_losses in zip(logits_all, probs_all, test_losses_all):
            stitched_probs = np.concatenate(probs, axis=0)
            stitched_events = np.concatenate(midi_events, axis=0)
            ref_notes = None
            if csv_path.exists():
                max_dur = stitched_events.shape[0] * duration_per_frame
                ref_notes = load_notes_from_csv(
                    csv_path,
                    include_velocity=True,
                    max_duration_sec=max_dur,
                    apply_sustain=apply_sustain,
                )

            detailed_loss = detailed_event_loss(
                stitched_probs,
                stitched_events,
                generate_visualization=generate_visualizations,
                duration_per_frame=duration_per_frame,
                ref_notes=ref_notes,
                apply_sustain=apply_sustain,
            )
            test_losses.append(np.mean(np_test_losses))
            hit_rates.append(detailed_loss.hit_rate)
            eventized_diffs.append(detailed_loss.full_diff)
            phantom_note_diffs.append(detailed_loss.phantom_notes_diff)
            missed_note_diffs.append(detailed_loss.missed_notes_diff)
            mir_eval_metrics.append(detailed_loss.mir_eval_metrics)

            if generate_visualizations:
                visualizations.append(detailed_loss.visualization)

        loss_map[sample_name] = {
            "loss": np.array(test_losses),
            "hit_rate": np.array(hit_rates),
            "eventized_diff": np.array(eventized_diffs),
            "phantom_note_diff": np.array(phantom_note_diffs),
            "missed_note_diff": np.array(missed_note_diffs),
            "mir_eval": mir_eval_metrics,
            "visualizations": visualizations,
        }

    print("Finished evaluating test loss")
    return loss_map

def compute_testset_loss(
    model_ensemble,
    state_ensemble,
    rope_freqs: RopeFreqs,
    testset_dir: Path,
    num_model_output_frames,
    key: jax.random.PRNGKey,
    sharding,
    batch_size: int = 32,
    return_detailed: bool = False,
    loss_weights: Optional[Mapping[str, float]] = None,
    apply_sustain: bool = True,
    attention_implementation: Optional[str] = None,
    loss_options: Optional[LossOptions] = None,
):
    per_sample_map = compute_testset_loss_individual(
        model_ensemble,
        state_ensemble,
        rope_freqs,
        testset_dir,
        num_model_output_frames,
        key,
        sharding,
        batch_size,
        loss_weights=loss_weights,
        apply_sustain=apply_sustain,
        attention_implementation=attention_implementation,
        loss_options=loss_options,
    )

    first_entry = list(per_sample_map.values())[0]
    test_loss = np.zeros_like(first_entry["loss"])
    hit_rate = np.zeros_like(first_entry["hit_rate"])
    eventized_diff = np.zeros_like(first_entry["eventized_diff"])
    phantom_note_diff = np.zeros_like(first_entry["phantom_note_diff"])
    missed_note_diff = np.zeros_like(first_entry["missed_note_diff"])
    visualizations = []
    num_members = len(first_entry["mir_eval"])
    per_member_mir_eval = [[] for _ in range(num_members)]

    count = 0
    for losses in per_sample_map.values():
        test_loss += losses["loss"]
        hit_rate += losses["hit_rate"]
        eventized_diff += losses["eventized_diff"]
        phantom_note_diff += losses["phantom_note_diff"]
        missed_note_diff += losses["missed_note_diff"]
        visualizations += losses["visualizations"]
        for member_idx, m in enumerate(losses["mir_eval"]):
            if m is not None:
                per_member_mir_eval[member_idx].append(m)
        count += 1

    aggregated_mir_eval = [aggregate_metrics(ms) for ms in per_member_mir_eval]
    return {
        "loss": test_loss / count,
        "hit_rate": hit_rate / count,
        "eventized_diff": eventized_diff / count,
        "phantom_note_diff": phantom_note_diff / count,
        "missed_note_diff": missed_note_diff / count,
        "visualizations": visualizations,
        "mir_eval": aggregated_mir_eval,
    }

def train(
    summary_writer: SummaryWriter,
    model_ensemble,
    state_ensemble,
    tx: optax.GradientTransformation,
    data_loader,
    opt_state_ensemble: optax.OptState,
    checkpoint_manager: ocp.CheckpointManager,
    learning_rate_schedule: Callable,
    device_mesh: [],
    num_model_output_frames: int,
    rope_freqs: RopeFreqs,
    testset_dirs: Dict[str, Path],
    minibatch_size: int,
    num_steps: int = 10000,
    print_every: int = 1000,
    testset_loss_every: int = 1000,
    key: Optional[jax.random.PRNGKey] = None,
    loss_weights: Optional[Mapping[str, float]] = None,
    ema_decay: float = 0.0,
    ema_params_ensemble=None,
    ema_step_ensemble=None,
    apply_sustain: bool = True,
    remat_transformer: bool | str = False,
    prefetch_size: int = 2,
    attention_implementation: str = "auto",
    freq_attention_implementation: str = "auto",
    loss_options: Optional[LossOptions] = None,
    adam_learning_rate_schedule: Optional[Callable] = None,
):
    start_time = time.time()
    if int(minibatch_size) < 1:
        raise ValueError(f"minibatch_size must be >= 1, got {minibatch_size}")
    minibatch_size = int(minibatch_size)
    resolved_loss_weights = validate_loss_weights(loss_weights)
    resolved_loss_options = validate_loss_options(loss_options)
    resolved_remat_mode = normalize_remat_mode(remat_transformer)
    if freq_attention_implementation not in VALID_FREQ_ATTENTION_IMPLEMENTATIONS:
        raise ValueError(
            f"Unknown freq_attention_implementation {freq_attention_implementation!r}; "
            f"expected one of {VALID_FREQ_ATTENTION_IMPLEMENTATIONS}"
        )
    ema_decay = validate_ema_decay(ema_decay)
    use_ema = ema_decay > 0.0
    resolved_attn_impl = resolve_training_attention_implementation(
        attention_implementation,
        FORWARD_DTYPE,
        get_model_attention_size(model_ensemble),
    )
    step_compute_loss = make_loss_fn(
        resolved_loss_weights if loss_weights is not None else None,
        loss_options=resolved_loss_options,
        remat_transformer=resolved_remat_mode,
        attention_implementation=resolved_attn_impl,
        freq_attention_implementation=freq_attention_implementation,
    )

    start_step = (
        checkpoint_manager.latest_step() + 1
        if checkpoint_manager.latest_step() is not None
        else 1
    )

    batch_mesh, replicate_everywhere, batch_sharding = create_training_shardings(device_mesh)
    rope_freqs = _place_replicated(rope_freqs, replicate_everywhere)

    ensemble_size = _ensemble_size_from_tree(model_ensemble)
    accumulators = init_step_accumulators(ensemble_size, sharding=replicate_everywhere)

    logger = TrainingMetricsLogger(summary_writer)
    monitoring_config = MonitoringConfig()
    monitoring_state = MonitoringState.create()

    testset_hitrates = {}
    for name in testset_dirs.keys():
        testset_hitrates[name] = sys.float_info.max

    if use_ema:
        ema_params_ensemble = (
            init_ema_params(model_ensemble)
            if ema_params_ensemble is None
            else init_ema_params(ema_params_ensemble)
        )
        if ema_step_ensemble is None:
            ema_step_ensemble = jnp.zeros((ensemble_size,), dtype=jnp.int32)
        else:
            ema_step_ensemble = jnp.asarray(ema_step_ensemble, dtype=jnp.int32).reshape((ensemble_size,))
        flat_ema_params, treedef_ema_params = jax.tree_util.tree_flatten(ema_params_ensemble)
    else:
        flat_ema_params, treedef_ema_params = [], None
        ema_step_ensemble = jnp.zeros((ensemble_size,), dtype=jnp.int32)

    flat_model, treedef_model = jax.tree_util.tree_flatten(model_ensemble)
    flat_state, treedef_state = jax.tree_util.tree_flatten(state_ensemble)
    flat_opt_state, treedef_opt_state = jax.tree_util.tree_flatten(opt_state_ensemble)

    flat_model = _place_replicated(flat_model, replicate_everywhere)
    flat_state = _place_replicated(flat_state, replicate_everywhere)
    flat_opt_state = _place_replicated(flat_opt_state, replicate_everywhere)
    flat_ema_params = _place_replicated(flat_ema_params, replicate_everywhere)
    ema_step_ensemble = _place_replicated(ema_step_ensemble, replicate_everywhere)
    if key is not None:
        # Copy the initial PRNG key once before entering the donated JIT loop so callers
        # reusing their key handle after `train()` never hit a donated-buffer error.
        key = _place_replicated(jnp.array(key, copy=True), replicate_everywhere)

    # Precompute static 1-to-1 per-leaf Muon/AdamW partition flags once outside JIT for
    # zero-overhead update-to-weight RMS ratio telemetry (all-AdamW for AdamW-only runs).
    _single_member_params = jax.tree_util.tree_map(
        lambda x: x[0], eqx.filter(model_ensemble, eqx.is_inexact_array)
    )
    _muon_leaf_flags = build_muon_telemetry_flags(_single_member_params, opt_state_ensemble)
    _has_finger_release = getattr(getattr(model_ensemble, "decoder", None), "key_frame_head", None) is not None
    _pinned_eval_steps = frozenset(
        getattr(getattr(checkpoint_manager, "_options", None), "save_on_steps", None) or ()
    )
    _checkpoint_dir = (
        Path(checkpoint_manager.directory)
        if getattr(checkpoint_manager, "directory", None) is not None
        else None
    )

    def _partition_update_weight_rms_ratios(updates_tree, params_tree):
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
            is_muon = _muon_leaf_flags[idx] if idx < len(_muon_leaf_flags) else False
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

    @eqx.filter_vmap(
        in_axes=(
            None,
            eqx.if_array(0),
            eqx.if_array(0),
            eqx.if_array(0),
            eqx.if_array(0),
            eqx.if_array(0),
            None,
            None,
            None,
            None,
        ),
        out_axes=(
            eqx.if_array(0),
            eqx.if_array(0),
            eqx.if_array(0),
            eqx.if_array(0),
            eqx.if_array(0),
            eqx.if_array(0),
            eqx.if_array(0),
            eqx.if_array(0),
            eqx.if_array(0),
            eqx.if_array(0),
            eqx.if_array(0),
            eqx.if_array(0),
        ),
    )
    def _per_member_step(
        active_loss_fn,
        flat_model_member,
        flat_state_member,
        flat_opt_state_member,
        flat_ema_params_member,
        ema_step,
        audio,
        expected_outputs,
        step_key,
        compute_rms_ratios,
    ):
        model = jax.tree_util.tree_unflatten(treedef_model, flat_model_member)
        state = jax.tree_util.tree_unflatten(treedef_state, flat_state_member)
        opt_state = jax.tree_util.tree_unflatten(treedef_opt_state, flat_opt_state_member)
        ema_params = (
            jax.tree_util.tree_unflatten(treedef_ema_params, flat_ema_params_member)
            if use_ema
            else None
        )

        model_backward_dtype = change_fp_precision(model, dtype=BACKWARD_DTYPE)
        batch_size = int(audio.shape[0])
        if batch_size % minibatch_size != 0:
            raise ValueError(
                f"batch_size ({batch_size}) must be divisible by minibatch_size ({minibatch_size})"
            )

        if minibatch_size == batch_size:
            # Direct full-batch path: bypass lax.scan microbatch loop and jax.checkpoint wrapper.
            audio_sharded, expected_outputs_sharded = jax.device_put(
                (audio, expected_outputs), batch_sharding
            )
            (loss, (update_state, head_losses)), raw_grads = active_loss_fn(
                model_backward_dtype,
                state,
                audio=audio_sharded,
                rope_freqs=jax.tree_util.tree_map(lambda x: x, rope_freqs),
                expected_outputs=expected_outputs_sharded,
                key=step_key,
            )
            grads = jax.tree_util.tree_map(
                lambda g: g.astype(MODEL_DTYPE) if eqx.is_inexact_array(g) else g,
                raw_grads,
            )
        else:
            # Scan over mini-batches (active_loss_fn already differentiates each microbatch)
            def minibatch_scan_body(carry, mb_batch):
                accumulated_grads, mb_state = carry
                audio_minibatch, expected_outputs_minibatch, minibatch_key = mb_batch
                audio_minibatch, expected_outputs_minibatch = jax.device_put(
                    (audio_minibatch, expected_outputs_minibatch), batch_sharding
                )

                (minibatch_loss, (next_mb_state, minibatch_head_losses)), minibatch_grads = active_loss_fn(
                    model_backward_dtype,
                    mb_state,
                    audio=audio_minibatch,
                    rope_freqs=jax.tree_util.tree_map(lambda x: x, rope_freqs),
                    expected_outputs=expected_outputs_minibatch,
                    key=minibatch_key,
                )

                accumulated_grads = jax.tree_util.tree_map(
                    lambda grad, acc_grad: acc_grad + grad.astype(acc_grad.dtype),
                    minibatch_grads,
                    accumulated_grads,
                )

                return (accumulated_grads, next_mb_state), (minibatch_loss, minibatch_head_losses)

            # Keep the accumulated grads in the same precision as the fp32 master weights
            zero_grads = jax.tree_util.tree_map(
                lambda x: None if x is None else jnp.zeros_like(x, dtype=MODEL_DTYPE),
                eqx.filter(model, eqx.is_inexact_array),
            )
            audio_minibatches = einops.rearrange(audio, "(b m) ... -> b m ...", m=minibatch_size)
            expected_outputs_minibatches = einops.rearrange(
                expected_outputs, "(b m) ... -> b m ...", m=minibatch_size
            )
            minibatch_steps = audio_minibatches.shape[0]
            minibatch_keys = jax.random.split(step_key, num=minibatch_steps)
            (accumulated_grads, update_state), (losses, scanned_head_losses) = jax.lax.scan(
                minibatch_scan_body,
                (zero_grads, state),
                (audio_minibatches, expected_outputs_minibatches, minibatch_keys),
            )
            loss = jnp.mean(losses)
            head_losses = jax.tree_util.tree_map(jnp.mean, scanned_head_losses)
            grads = jax.tree_util.tree_map(
                lambda g: g / jnp.float32(minibatch_steps), accumulated_grads
            )

        grads_valid = jnp.isfinite(loss) & jnp.all(
            jnp.array([jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves(grads)])
        )
        grad_norm = optax.tree.norm(grads).astype(jnp.float32)
        grad_clipped = (grad_norm > jnp.float32(1.0)).astype(jnp.int32)

        params, static_model = eqx.partition(model, eqx.is_inexact_array)

        def apply_step(_):
            updates, next_opt_state = tx.update(grads, opt_state, params)
            muon_ratio, adam_ratio = jax.lax.cond(
                compute_rms_ratios,
                lambda _: _partition_update_weight_rms_ratios(updates, params),
                lambda _: (jnp.float32(0.0), jnp.float32(0.0)),
                operand=None,
            )
            next_params = eqx.apply_updates(params, updates)
            if use_ema:
                next_ema_params, next_ema_step = update_ema_params(
                    ema_params, next_params, ema_decay, ema_step
                )
            else:
                next_ema_params, next_ema_step = ema_params, ema_step
            return (
                next_params,
                update_state,
                next_opt_state,
                next_ema_params,
                next_ema_step,
                muon_ratio,
                adam_ratio,
            )

        def skip_step(_):
            return (
                params,
                state,
                opt_state,
                ema_params,
                ema_step,
                jnp.float32(0.0),
                jnp.float32(0.0),
            )

        (
            update_params,
            update_state,
            update_opt_state,
            update_ema_params_tree,
            update_ema_step,
            muon_upd_ratio,
            adam_upd_ratio,
        ) = jax.lax.cond(grads_valid, apply_step, skip_step, operand=None)
        update_model = eqx.combine(update_params, static_model)

        update_flat_model = jax.tree_util.tree_leaves(update_model)
        update_flat_opt_state = jax.tree_util.tree_leaves(update_opt_state)
        update_update_state = jax.tree_util.tree_leaves(update_state)
        update_flat_ema_params = jax.tree_util.tree_leaves(update_ema_params_tree) if use_ema else []

        return (
            loss,
            head_losses,
            update_flat_model,
            update_update_state,
            update_flat_opt_state,
            update_flat_ema_params,
            update_ema_step,
            grads_valid,
            grad_norm,
            grad_clipped,
            muon_upd_ratio,
            adam_upd_ratio,
        )

    def _build_training_step(active_loss_fn):
        @eqx.filter_jit(donate="all-except-first")
        def _compiled_training_step(
            batch,
            flat_model_arg,
            flat_state_arg,
            flat_opt_state_arg,
            flat_ema_params_arg,
            ema_step_arg,
            acc: StepAccumulators,
            step_rng_key,
            compute_rms_ratios,
        ):
            audio, expected_outputs = batch
            step_key, new_key = jax.random.split(step_rng_key)
            (
                loss,
                head_losses,
                update_flat_model,
                update_flat_state,
                update_flat_opt_state,
                update_flat_ema_params,
                update_ema_step,
                grads_valid,
                grad_norm,
                grad_clipped,
                muon_upd_ratio,
                adam_upd_ratio,
            ) = _per_member_step(
                active_loss_fn,
                flat_model_arg,
                flat_state_arg,
                flat_opt_state_arg,
                flat_ema_params_arg,
                ema_step_arg,
                audio,
                expected_outputs,
                step_key,
                compute_rms_ratios,
            )

            # Device-side accumulation & skip tracking (zero per-step host syncs!)
            valid_mask = grads_valid & jnp.isfinite(loss)
            any_valid = jnp.any(valid_mask)
            all_valid = jnp.all(valid_mask)
            is_all_invalid = ~any_valid
            is_partial_skip = any_valid & (~all_valid)

            core_head_losses = {name: head_losses[name] for name in LOSS_HEAD_NAMES}
            key_rel_loss = head_losses.get("key_rel", jnp.zeros_like(loss))
            safe_gnorm = jnp.where(valid_mask, grad_norm, jnp.zeros_like(grad_norm))
            safe_clipped = jnp.where(valid_mask, grad_clipped, jnp.zeros_like(grad_clipped))
            rms_valid_mask = compute_rms_ratios & valid_mask
            safe_muon_r = jnp.where(rms_valid_mask, muon_upd_ratio, jnp.zeros_like(muon_upd_ratio))
            safe_adam_r = jnp.where(rms_valid_mask, adam_upd_ratio, jnp.zeros_like(adam_upd_ratio))

            next_acc = StepAccumulators(
                loss_sum=acc.loss_sum + jnp.where(valid_mask, loss, jnp.zeros_like(loss)),
                head_loss_sums=jax.tree_util.tree_map(
                    lambda a, b: a + jnp.where(valid_mask, b, jnp.zeros_like(b)),
                    acc.head_loss_sums,
                    core_head_losses,
                ),
                key_rel_loss_sum=acc.key_rel_loss_sum
                + jnp.where(valid_mask, key_rel_loss, jnp.zeros_like(key_rel_loss)),
                loss_counts=acc.loss_counts + valid_mask.astype(jnp.int32),
                valid_step_count=acc.valid_step_count + any_valid.astype(jnp.int32),
                all_invalid_skip_count=acc.all_invalid_skip_count + is_all_invalid.astype(jnp.int32),
                partial_skip_count=acc.partial_skip_count + is_partial_skip.astype(jnp.int32),
                last_step_valid=valid_mask,
                last_step_loss=loss,
                grad_norm_sum=acc.grad_norm_sum + safe_gnorm,
                grad_norm_max=jnp.maximum(acc.grad_norm_max, safe_gnorm),
                clipped_step_count=acc.clipped_step_count + safe_clipped,
                muon_upd_ratio_sum=acc.muon_upd_ratio_sum + safe_muon_r,
                adam_upd_ratio_sum=acc.adam_upd_ratio_sum + safe_adam_r,
                rms_ratio_counts=acc.rms_ratio_counts + rms_valid_mask.astype(jnp.int32),
            )

            return (
                update_flat_model,
                update_flat_state,
                update_flat_opt_state,
                update_flat_ema_params,
                update_ema_step,
                next_acc,
                new_key,
            )

        return _compiled_training_step

    compute_training_step = _build_training_step(step_compute_loss)
    step_compiled = False

    prefetch_device = batch_sharding
    prefetched_loader = prefetch_to_device(
        data_loader,
        size=prefetch_size,
        device=prefetch_device,
    )
    try:
        for step, batch in zip(range(start_step, num_steps + 1), prefetched_loader):
            events, audio = batch
            should_save = checkpoint_manager.should_save(step)
            should_print = step % print_every == 0 and step != 0
            should_eval = step % testset_loss_every == 0
            compute_rms_ratios = jnp.bool_(should_print)
            try:
                (
                    flat_model,
                    flat_state,
                    flat_opt_state,
                    flat_ema_params,
                    ema_step_ensemble,
                    accumulators,
                    key,
                ) = compute_training_step(
                    (audio, events),
                    flat_model,
                    flat_state,
                    flat_opt_state,
                    flat_ema_params,
                    ema_step_ensemble,
                    accumulators,
                    key,
                    compute_rms_ratios,
                )
            except Exception as exc:
                if (
                    not step_compiled
                    and attention_implementation == "auto"
                    and resolved_attn_impl == "cudnn"
                ):
                    print(
                        f"WARNING: Full-step cuDNN FlashAttention compilation failed ({exc}); "
                        "re-binding training step and validation with XLA attention."
                    )
                    resolved_attn_impl = "xla"
                    step_compute_loss = make_loss_fn(
                        resolved_loss_weights if loss_weights is not None else None,
                        loss_options=resolved_loss_options,
                        remat_transformer=resolved_remat_mode,
                        attention_implementation="xla",
                        freq_attention_implementation=freq_attention_implementation,
                    )
                    compute_training_step = _build_training_step(step_compute_loss)
                    (
                        flat_model,
                        flat_state,
                        flat_opt_state,
                        flat_ema_params,
                        ema_step_ensemble,
                        accumulators,
                        key,
                    ) = compute_training_step(
                        (audio, events),
                        flat_model,
                        flat_state,
                        flat_opt_state,
                        flat_ema_params,
                        ema_step_ensemble,
                        accumulators,
                        key,
                        compute_rms_ratios,
                    )
                else:
                    raise
            step_compiled = True

            last_step_any_valid: Optional[bool] = None
            if should_save or should_eval:
                last_valid = np.asarray(accumulators.last_step_valid, dtype=bool).reshape(-1)
                last_step_any_valid = bool(np.any(last_valid))

            if should_save:
                is_pinned_step = step in _pinned_eval_steps
                if last_step_any_valid or is_pinned_step:
                    if not last_step_any_valid:
                        print(
                            f"Encountered non-finite loss or gradients at pinned eval step {step}; "
                            "saving last valid model weights."
                        )
                    model_ensemble = jax.tree.unflatten(treedef_model, flat_model)
                    state_ensemble = jax.tree.unflatten(treedef_state, flat_state)
                    filtered_model = eqx.filter(model_ensemble, eqx.is_inexact_array)
                    save_items = {
                        "params": ocp.args.StandardSave(filtered_model),
                        "state": ocp.args.StandardSave(state_ensemble),
                    }
                    if use_ema:
                        ema_params_to_save = jax.tree.unflatten(treedef_ema_params, flat_ema_params)
                        save_items["ema_params"] = ocp.args.StandardSave(ema_params_to_save)
                        save_items["ema_state"] = ocp.args.JsonSave(
                            {
                                "ema_decay": float(ema_decay),
                                "ema_step": [int(x) for x in np.asarray(ema_step_ensemble).reshape(-1)],
                            }
                        )
                    opt_state_for_save = jax.tree.unflatten(treedef_opt_state, flat_opt_state)
                    sched_counts = [
                        extract_optimizer_update_count(opt_state_for_save, i)
                        for i in range(ensemble_size)
                    ]
                    valid_sched_counts = (
                        [int(c) for c in sched_counts]
                        if all(c is not None for c in sched_counts)
                        else None
                    )
                    save_kwargs = {"args": ocp.args.Composite(**save_items)}
                    if valid_sched_counts is not None:
                        try:
                            save_params = inspect.signature(checkpoint_manager.save).parameters
                            if "custom_metadata" in save_params or any(
                                p.kind == inspect.Parameter.VAR_KEYWORD
                                for p in save_params.values()
                            ):
                                save_kwargs["custom_metadata"] = {
                                    "schedule_counts": valid_sched_counts,
                                }
                        except (TypeError, ValueError):
                            pass
                    checkpoint_manager.save(step, **save_kwargs)
                    if _checkpoint_dir is not None and valid_sched_counts is not None:
                        save_checkpoint_sidecar(
                            _checkpoint_dir,
                            schedule_step=step,
                            schedule_counts=valid_sched_counts,
                        )
                else:
                    print(
                        f"Encountered non-finite loss or gradients at step {step}; "
                        "skipping scheduled checkpoint save."
                    )

            if should_print:
                acc_host = jax.device_get(accumulators)
                all_invalid_skips = int(acc_host.all_invalid_skip_count)
                partial_skips = int(acc_host.partial_skip_count)
                valid_steps = int(acc_host.valid_step_count)
                if all_invalid_skips > 0:
                    print(
                        f"Encountered non-finite loss or gradients on {all_invalid_skips} step(s) "
                        f"in window ending at step {step} (last_loss = {acc_host.last_step_loss}). Skipped."
                    )
                if partial_skips > 0:
                    print(
                        f"Encountered partial non-finite ensemble gradients on {partial_skips} step(s) "
                        f"in window ending at step {step}; valid member(s) updated."
                    )

                if valid_steps > 0:
                    loss_counts_np = np.asarray(acc_host.loss_counts, dtype=np.int32)
                    denom = np.maximum(loss_counts_np, 1).astype(np.float32)
                    averaged_loss = np.asarray(acc_host.loss_sum, dtype=np.float32) / denom
                    has_valid = loss_counts_np > 0
                    best_member_idx = (
                        int(np.argmin(np.where(has_valid, averaged_loss, np.inf)))
                        if bool(np.any(has_valid))
                        else 0
                    )
                    opt_state_ensemble = jax.tree.unflatten(treedef_opt_state, flat_opt_state)
                    opt_update_count = extract_optimizer_update_count(opt_state_ensemble, best_member_idx)
                    lr_step = (
                        max(0, opt_update_count - 1)
                        if opt_update_count is not None
                        else max(0, step - 1)
                    )
                    learning_rate = learning_rate_schedule(lr_step)
                    adam_learning_rate = (
                        float(adam_learning_rate_schedule(lr_step))
                        if adam_learning_rate_schedule is not None
                        else None
                    )
                    averaged_head_losses = {
                        name: float(
                            (np.asarray(acc_host.head_loss_sums[name], dtype=np.float32) / denom)[
                                best_member_idx
                            ]
                        )
                        for name in LOSS_HEAD_NAMES
                    }
                    avg_key_rel = float(
                        (np.asarray(acc_host.key_rel_loss_sum, dtype=np.float32) / denom)[
                            best_member_idx
                        ]
                    )
                    if _has_finger_release or avg_key_rel > 0.0:
                        averaged_head_losses["key_rel"] = avg_key_rel

                    mean_grad_norm = float(
                        (np.asarray(acc_host.grad_norm_sum, dtype=np.float32) / denom)[
                            best_member_idx
                        ]
                    )
                    max_grad_norm = float(
                        np.asarray(acc_host.grad_norm_max, dtype=np.float32)[best_member_idx]
                    )
                    clip_frac = float(
                        (np.asarray(acc_host.clipped_step_count, dtype=np.float32) / denom)[
                            best_member_idx
                        ]
                    )
                    rms_counts_np = np.asarray(acc_host.rms_ratio_counts, dtype=np.int32)
                    best_rms_count = int(rms_counts_np[best_member_idx])
                    if best_rms_count > 0:
                        rms_denom = float(best_rms_count)
                        muon_upd_rms_ratio: Optional[float] = float(
                            np.asarray(acc_host.muon_upd_ratio_sum, dtype=np.float32)[
                                best_member_idx
                            ]
                            / rms_denom
                        )
                        adam_upd_rms_ratio: Optional[float] = float(
                            np.asarray(acc_host.adam_upd_ratio_sum, dtype=np.float32)[
                                best_member_idx
                            ]
                            / rms_denom
                        )
                        rms_desc = (
                            f"u/w_rms: muon={muon_upd_rms_ratio:.2e}, "
                            f"adam={adam_upd_rms_ratio:.2e} (print-step)"
                        )
                    else:
                        muon_upd_rms_ratio = None
                        adam_upd_rms_ratio = None
                        rms_desc = "u/w_rms: unavailable (print-step skipped)"
                    total_skips = all_invalid_skips + partial_skips

                    lr_desc = (
                        f"LR = {float(learning_rate)} (adam={adam_learning_rate})"
                        if adam_learning_rate is not None
                        else f"LR = {learning_rate}"
                    )
                    key_rel_desc = (
                        f", key_rel={avg_key_rel:.4f}"
                        if "key_rel" in averaged_head_losses
                        else ""
                    )
                    print(
                        f"Step {step}/{num_steps}, Loss: {averaged_loss}, {lr_desc} | "
                        f"onset={averaged_head_losses['onset']:.4f}, "
                        f"offset={averaged_head_losses['offset']:.4f}, "
                        f"frame={averaged_head_losses['frame']:.4f}, "
                        f"vel={averaged_head_losses['velocity']:.4f}, "
                        f"pedal={averaged_head_losses['pedal']:.4f}{key_rel_desc} | "
                        f"gnorm={mean_grad_norm:.3f} (max={max_grad_norm:.3f}, "
                        f"clip={clip_frac:.1%}, skip={total_skips}) | "
                        f"{rms_desc}"
                    )

                    model_ensemble = jax.tree.unflatten(treedef_model, flat_model)
                    state_ensemble = jax.tree.unflatten(treedef_state, flat_state)

                    # Pos/neg loss diagnostic on a small slice of the current batch (inference-only, no effect on training)
                    if np.any(np.asarray(acc_host.last_step_valid, dtype=bool)):
                        try:
                            diag_metrics = compute_and_record_diag(
                                step=step,
                                model_ensemble=model_ensemble,
                                state_ensemble=state_ensemble,
                                audio=audio,
                                events=events,
                                rope_freqs=rope_freqs,
                                monitoring_state=monitoring_state,
                                config=monitoring_config,
                                forward_dtype=FORWARD_DTYPE,
                            )
                            logger.log_diag(step, diag_metrics)
                        except Exception as e:
                            print(f"  Diagnostic failed: {e}")

                    # Pick the average loss of the best model in the ensemble
                    train_loss = float(averaged_loss[best_member_idx])
                    logger.log_train_step(
                        step,
                        train_loss,
                        float(learning_rate),
                        muon_learning_rate=(
                            float(learning_rate) if adam_learning_rate is not None else None
                        ),
                        adam_learning_rate=adam_learning_rate,
                    )
                    logger.log_head_losses(step, averaged_head_losses)
                    summary_writer.add_scalar("train/grad_norm_mean", mean_grad_norm, step)
                    summary_writer.add_scalar("train/grad_norm_max", max_grad_norm, step)
                    summary_writer.add_scalar("train/grad_clip_frac", clip_frac, step)
                    summary_writer.add_scalar("train/skipped_steps", float(total_skips), step)
                    if muon_upd_rms_ratio is not None and adam_upd_rms_ratio is not None:
                        # Print-step sampled update/weight RMS ratios (gated via dynamic scalar lax.cond)
                        summary_writer.add_scalar(
                            "train/update_weight_rms_muon", muon_upd_rms_ratio, step
                        )
                        summary_writer.add_scalar(
                            "train/update_weight_rms_adam", adam_upd_rms_ratio, step
                        )
                    monitoring_state.train_loss_history.append(train_loss)
                    logger.flush()

                accumulators = init_step_accumulators(ensemble_size, sharding=replicate_everywhere)

            if should_eval and not last_step_any_valid:
                print(
                    f"Encountered non-finite loss or gradients at step {step}; "
                    "skipping scheduled validation and ensemble recombination."
                )
            elif should_eval:
                model_ensemble = jax.tree.unflatten(treedef_model, flat_model)
                state_ensemble = jax.tree.unflatten(treedef_state, flat_state)

                print("Evaluating test losses...")
                testset_losses = []
                per_domain_metrics: dict[str, DomainMetrics] = {}
                eval_sig = inspect.signature(compute_testset_loss)
                eval_has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in eval_sig.parameters.values()
                )
                eval_accepts_attn = (
                    "attention_implementation" in eval_sig.parameters or eval_has_var_kw
                )
                eval_accepts_loss_options = (
                    "loss_options" in eval_sig.parameters or eval_has_var_kw
                )
                for (name, testset_dir) in testset_dirs.items():
                    eval_key, key = jax.random.split(key, num=2)
                    eval_kwargs = dict(
                        return_detailed=True,
                        loss_weights=resolved_loss_weights,
                        apply_sustain=apply_sustain,
                    )
                    if eval_accepts_attn:
                        eval_kwargs["attention_implementation"] = resolved_attn_impl
                    if eval_accepts_loss_options:
                        eval_kwargs["loss_options"] = resolved_loss_options
                    eval_result = compute_testset_loss(
                        model_ensemble,
                        state_ensemble,
                        rope_freqs,
                        testset_dir,
                        num_model_output_frames,
                        eval_key,
                        batch_sharding,
                        **eval_kwargs,
                    )
                    if isinstance(eval_result, dict):
                        testset_loss = eval_result["loss"]
                        hit_rate = eval_result["hit_rate"]
                        eventized_diff = eval_result["eventized_diff"]
                        phantom_note_diff = eval_result.get("phantom_note_diff", np.zeros_like(testset_loss))
                        missed_note_diff = eval_result.get("missed_note_diff", np.zeros_like(testset_loss))
                        visualizations = eval_result["visualizations"]
                        mir_eval_list = eval_result.get("mir_eval")
                    elif len(eval_result) == 6:
                        testset_loss, hit_rate, eventized_diff, phantom_note_diff, missed_note_diff, visualizations = eval_result
                        mir_eval_list = None
                    elif len(eval_result) == 5:
                        testset_loss, hit_rate, eventized_diff, visualizations, mir_eval_list = eval_result
                        phantom_note_diff = np.zeros_like(testset_loss)
                        missed_note_diff = np.zeros_like(testset_loss)
                    else:
                        testset_loss, hit_rate, eventized_diff, visualizations = eval_result
                        phantom_note_diff = np.zeros_like(testset_loss)
                        missed_note_diff = np.zeros_like(testset_loss)
                        mir_eval_list = None

                    if mir_eval_list:
                        primary_metrics = mir_eval_list[0]
                        print(
                            f"Validation [{name}] {primary_metrics.format_summary()} | loss={testset_loss} | "
                            f"eventized_diff={eventized_diff} | phantom_note_diff={phantom_note_diff} | "
                            f"missed_note_diff={missed_note_diff}"
                        )
                        summary_writer.add_scalar(f"val/{name}/note_onset_precision", primary_metrics.note_onset_precision, step)
                        summary_writer.add_scalar(f"val/{name}/note_onset_recall", primary_metrics.note_onset_recall, step)
                        summary_writer.add_scalar(f"val/{name}/note_onset_f1", primary_metrics.note_onset_f1, step)
                        summary_writer.add_scalar(f"val/{name}/note_onset_offset_precision", primary_metrics.note_onset_offset_precision, step)
                        summary_writer.add_scalar(f"val/{name}/note_onset_offset_recall", primary_metrics.note_onset_offset_recall, step)
                        summary_writer.add_scalar(f"val/{name}/note_onset_offset_f1", primary_metrics.note_onset_offset_f1, step)
                        if primary_metrics.note_onset_offset_velocity_f1 is not None:
                            summary_writer.add_scalar(f"val/{name}/note_onset_offset_velocity_f1", primary_metrics.note_onset_offset_velocity_f1, step)
                        summary_writer.add_scalar(f"val/{name}/frame_precision", primary_metrics.frame_precision, step)
                        summary_writer.add_scalar(f"val/{name}/frame_recall", primary_metrics.frame_recall, step)
                        summary_writer.add_scalar(f"val/{name}/frame_f1", primary_metrics.frame_f1, step)
                        summary_writer.add_scalar(f"val/{name}/hit_rate", float(hit_rate[0]), step)
                    else:
                        print(
                            f"Test loss {name}: {testset_loss}, hit_rate = {hit_rate}, eventized_diff = {eventized_diff}, "
                            f"phantom_note_diff = {phantom_note_diff}, missed_note_diff = {missed_note_diff}"
                        )
                    testset_losses.append(testset_loss)

                    domain_metrics = DomainMetrics(
                        loss=float(np.mean(testset_loss)),
                        hit_rate=float(np.mean(hit_rate)),
                        eventized_diff=float(np.mean(eventized_diff)),
                        phantom_note_diff=float(np.mean(phantom_note_diff)),
                        missed_note_diff=float(np.mean(missed_note_diff)),
                    )
                    per_domain_metrics[name] = domain_metrics
                    logger.log_domain_metrics(step, name, domain_metrics, legacy_test_loss=float(testset_loss[0]))
                    logger.log_eval_visualizations(step, name, visualizations)

                if per_domain_metrics:
                    generated_vs_real_loss_ratio, generated_vs_yamaha_hit_rate_delta = compute_drift_metrics(
                        per_domain_metrics, monitoring_config
                    )
                    logger.log_drift(step, generated_vs_real_loss_ratio, generated_vs_yamaha_hit_rate_delta)
                    trend_slopes = update_eval_history_and_compute_slopes(
                        monitoring_state,
                        step,
                        per_domain_metrics,
                        generated_vs_real_loss_ratio,
                        monitoring_config,
                    )
                    if trend_slopes is not None:
                        logger.log_eval_trends(step, trend_slopes[0], trend_slopes[1], trend_slopes[2])
                    alert_flags, warning_messages = compute_alert_flags(
                        monitoring_state, per_domain_metrics, monitoring_config
                    )
                    for warning_message in warning_messages:
                        print(warning_message)
                    logger.log_alerts(step, alert_flags)
                logger.flush()

                # Recombine
                # TODO(knielsen): Refactor this! 
                # TODO: Consider sum of testset losses
                # TODO: Reset optimizer state?
                if testset_losses:
                    recombination_key, key = jax.random.split(key, num=2)
                    ensemble_testset_losses = np.mean(np.stack(testset_losses), axis=0)
                    print(f"Ensemble scores: {ensemble_testset_losses}")
                    replaced_indices = get_recombination_replaced_indices(ensemble_testset_losses)
                    model_ensemble = evolve_model_ensemble(model_ensemble, ensemble_testset_losses, recombination_key)
                    flat_model, treedef_model = jax.tree_util.tree_flatten(model_ensemble)
                    flat_model = _place_replicated(flat_model, replicate_everywhere)
                    if use_ema and replaced_indices:
                        ema_params_ensemble = jax.tree.unflatten(treedef_ema_params, flat_ema_params)
                        ema_params_ensemble, ema_step_ensemble = reset_ema_for_members(
                            ema_params_ensemble,
                            ema_step_ensemble,
                            model_ensemble,
                            replaced_indices,
                        )
                        flat_ema_params, treedef_ema_params = jax.tree_util.tree_flatten(ema_params_ensemble)
                        flat_ema_params = _place_replicated(flat_ema_params, replicate_everywhere)
                        ema_step_ensemble = _place_replicated(ema_step_ensemble, replicate_everywhere)
                key = _place_replicated(key, replicate_everywhere)
    finally:
        prefetched_loader.close()

    final_acc = jax.device_get(accumulators)
    if int(final_acc.all_invalid_skip_count) > 0:
        print(
            f"Encountered non-finite loss or gradients on {int(final_acc.all_invalid_skip_count)} step(s) "
            "after last log. Skipped."
        )
    if int(final_acc.partial_skip_count) > 0:
        print(
            f"Encountered partial non-finite ensemble gradients on {int(final_acc.partial_skip_count)} step(s) "
            "after last log; valid member(s) updated."
        )

    model_ensemble = jax.tree.unflatten(treedef_model, flat_model)
    state_ensemble = jax.tree.unflatten(treedef_state, flat_state)
    opt_state_ensemble = jax.tree.unflatten(treedef_opt_state, flat_opt_state)

    return model_ensemble, state_ensemble, opt_state_ensemble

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
        init_value=0.,
        end_value=base_learning_rate,
        transition_steps=warmup_steps)
    cosine_fn = optax.cosine_decay_schedule(
        init_value=base_learning_rate,
        decay_steps=cosine_decay_steps,
        alpha=float(lr_min_ratio),
    )
    return optax.join_schedules(
        schedules=[warmup_fn, cosine_fn],
        boundaries=[warmup_steps],
    )

def score_by_checkpoint_metrics(metrics):
    mean_score = float(np.mean(np.array(list(metrics.values()))))
    return mean_score

def get_recombination_replaced_indices(ensemble_scores) -> list[int]:
    """Return the losing ensemble member indices replaced by ``evolve_model_ensemble``."""
    sorted_indices = [int(i) for i in np.argsort(ensemble_scores)]
    winner_indices = sorted_indices[0:(len(sorted_indices) // 2)]
    result_indices = sorted_indices[(len(sorted_indices) // 2):]
    if len(winner_indices) < 2:
        return []
    return result_indices


def evolve_model_ensemble(model_ensemble, ensemble_scores, key: jax.random.PRNGKey):
    """
    Genetic algorithm to re-combine models into new models
    """
    def mutate_leaf(leaf: jax.Array, index_to_mutate: int, key: jax.random.PRNGKey, mutation_rate = 0.0005):
        if not eqx.is_array(leaf) or leaf.dtype not in (jnp.bfloat16, jnp.float16, jnp.float32):
            # Do not modify non-numpy arrays
            return leaf

        weights_to_mutate = leaf[index_to_mutate, ...]

        mutation_probs_key, normal_weights_key = jax.random.split(key, 2)
        mutation_probs = jax.random.uniform(mutation_probs_key, weights_to_mutate.shape)
        normal_weights = jax.random.normal(normal_weights_key, weights_to_mutate.shape, dtype=leaf.dtype)
        updated_weights = jax.lax.select(mutation_probs < mutation_rate, normal_weights, weights_to_mutate)

        return leaf.at[index_to_mutate, ...].set(updated_weights)

    def recombine(model_ensemble, parent_a_idx: int, parent_b_idx: int, result_idx: int, key: jax.random.PRNGKey):
        recombination_rate = 0.000001  # 0,0001% chance of recombining

        recombination_steps = 0
        current_parent_idx = 1  # Always start with parent_a weights (inversed in first recombination_steps sampling)

        def recombine_leaf(leaf, *rest):
            if not eqx.is_array(leaf) or leaf.dtype not in (jnp.bfloat16, jnp.float16, jnp.float32):
                # Do not modify non-numpy arrays
                return leaf

            # print(f"Should modify leaf with shape: {leaf.shape}")

            # Flatten the weights for easy copying
            parent_a_weights = leaf[parent_a_idx, ...].flatten()
            parent_b_weights = leaf[parent_b_idx, ...].flatten()

            nonlocal key  # We abuse the key from the outer function as we can not pass it along easily
            nonlocal recombination_steps
            nonlocal current_parent_idx

            counter = 0
            recombined_weights = jnp.zeros_like(parent_a_weights).flatten()
            while counter < parent_a_weights.shape[0]:
                if recombination_steps <= 0:
                    key, recombination_key = jax.random.split(key, 2)
                    recombination_steps = int(jax.random.geometric(recombination_key, recombination_rate, shape=tuple()))
                    current_parent_idx = (current_parent_idx + 1) % 2
                    print(f"Recombining after {recombination_steps} steps")

                # Figure out which parent to copy from
                current_parent = parent_a_weights
                if current_parent_idx != 0:
                    current_parent = parent_b_weights

                # Copy the weights in the recombination slice
                copy_end_idx = min(counter + recombination_steps, parent_a_weights.shape[0])
                indexes = slice(counter, copy_end_idx)
                recombined_weights = recombined_weights.at[indexes].set(current_parent[indexes])

                num_copied_elements = indexes.stop - indexes.start
                recombination_steps -= num_copied_elements
                counter += num_copied_elements

            # Update the leaf with the recombined weights
            recombined_weights = jnp.reshape(recombined_weights, leaf[result_idx, ...].shape)
            recombined_leaf = leaf.at[result_idx, ...].set(recombined_weights)

            key, mutation_key = jax.random.split(key, 2)
            return mutate_leaf(recombined_leaf, result_idx, mutation_key)

        return jax.tree.map(recombine_leaf, model_ensemble)

    sorted_indices = list(np.argsort(ensemble_scores))
    # Keep the half best scoring models, and kill off the bottom half by recombination
    winner_indices = sorted_indices[0:(len(sorted_indices) // 2)]
    result_indices = sorted_indices[(len(sorted_indices) // 2):]
    if len(winner_indices) < 2:
        print("Not recombining due to low population")
        return model_ensemble

    recombined_ensemble = model_ensemble
    winner_array = jnp.array(winner_indices)
    for result_idx in result_indices:
        key, winner_key, recombine_key = jax.random.split(key, 3)

        parents = jax.random.choice(winner_key, winner_array, shape=(2,), replace=False)
        parent_a_idx = int(parents[0])
        parent_b_idx = int(parents[1])
        print(f"Recombining {parent_a_idx} + {parent_b_idx} -> {result_idx}")

        recombined_ensemble = recombine(recombined_ensemble, parent_a_idx=parent_a_idx, parent_b_idx=parent_b_idx, result_idx=result_idx, key=recombine_key)

    return recombined_ensemble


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


def resolve_effective_seeds(
    loader_seed: int,
    aug_seed: int,
    resume_step: Optional[int] = None,
) -> tuple[int, int]:
    """Return deterministic ``(effective_loader_seed, effective_aug_seed)``.

    Fresh runs (``resume_step is None``) use ``(loader_seed, aug_seed)`` directly for paired
    reproducibility across arms; resumed runs deterministically fold ``resume_step`` into both
    seeds so resumed training never replays steps 1..N.
    """
    if resume_step is None or int(resume_step) <= 0:
        return int(loader_seed), int(aug_seed)
    step_int = int(resume_step)
    eff_loader = int(derive_deterministic_seed(int(loader_seed), step_int) & 0x7FFFFFFF)
    eff_aug = int(derive_deterministic_seed(int(aug_seed), step_int))
    return eff_loader, eff_aug


def extract_checkpoint_schedule_counts(
    checkpoint_manager: ocp.CheckpointManager,
    step: int,
    *,
    ensemble_size: int,
    sidecar: Optional[Mapping[str, object]] = None,
) -> list[int]:
    """Read atomic per-step schedule counts from Orbax `_CHECKPOINT_METADATA`, sidecar, or step fallback."""
    def _extract_valid(custom) -> Optional[list[int]]:
        if isinstance(custom, dict):
            raw = custom.get("schedule_counts")
            if (
                isinstance(raw, list)
                and len(raw) == int(ensemble_size)
                and all(isinstance(x, (int, float)) for x in raw)
            ):
                return [int(x) for x in raw]
        return None

    ckpt_dir = getattr(checkpoint_manager, "directory", None)
    if ckpt_dir is not None:
        step_prefix = getattr(getattr(checkpoint_manager, "_options", None), "step_prefix", None)
        step_name = f"{step_prefix}_{int(step)}" if step_prefix else str(int(step))
        meta_file = Path(ckpt_dir) / step_name / "_CHECKPOINT_METADATA"
        if meta_file.is_file():
            try:
                parsed = json.loads(meta_file.read_text(encoding="utf-8"))
                found = _extract_valid(parsed.get("custom_metadata") if isinstance(parsed, dict) else None)
                if found is not None:
                    return found
            except Exception:
                pass
    try:
        step_meta = checkpoint_manager.metadata(int(step))
        found = _extract_valid(getattr(step_meta, "custom_metadata", None))
        if found is not None:
            return found
    except Exception:
        pass
    if sidecar is not None:
        raw_map = sidecar.get("schedule_counts")
        if isinstance(raw_map, dict):
            saved = raw_map.get(str(int(step)))
            if isinstance(saved, list) and len(saved) == int(ensemble_size):
                return [int(x) for x in saved]
    return [int(step)] * int(ensemble_size)


_CHECKPOINT_SIDECAR_NAME = "train_checkpoint_state.json"


def load_checkpoint_sidecar(checkpoint_dir: Path) -> dict:
    """Load persisted eval_save_steps & per-step optimizer schedule counts (returns empty defaults if absent)."""
    sidecar_path = Path(checkpoint_dir) / _CHECKPOINT_SIDECAR_NAME
    if not sidecar_path.is_file():
        return {"eval_save_steps": [], "schedule_counts": {}}
    try:
        data = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {"eval_save_steps": [], "schedule_counts": {}}
        raw_steps = data.get("eval_save_steps", [])
        steps = sorted({int(s) for s in raw_steps if isinstance(s, (int, float)) and int(s) >= 1})
        raw_counts = data.get("schedule_counts", {})
        counts = {}
        if isinstance(raw_counts, dict):
            for k, v in raw_counts.items():
                if isinstance(v, list) and all(isinstance(x, (int, float)) for x in v):
                    counts[str(k)] = [int(x) for x in v]
        return {"eval_save_steps": steps, "schedule_counts": counts}
    except Exception:
        return {"eval_save_steps": [], "schedule_counts": {}}


def save_checkpoint_sidecar(
    checkpoint_dir: Path,
    *,
    eval_save_steps: Optional[Sequence[int]] = None,
    schedule_step: Optional[int] = None,
    schedule_counts: Optional[Sequence[int]] = None,
) -> dict:
    """Atomically merge and persist pinned eval_save_steps and per-step schedule counts."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state = load_checkpoint_sidecar(ckpt_dir)
    if eval_save_steps is not None:
        merged = sorted(
            set(state["eval_save_steps"]) | {int(s) for s in eval_save_steps if int(s) >= 1}
        )
        state["eval_save_steps"] = merged
    if schedule_step is not None and schedule_counts is not None:
        state["schedule_counts"][str(int(schedule_step))] = [int(c) for c in schedule_counts]
    sidecar_path = ckpt_dir / _CHECKPOINT_SIDECAR_NAME
    tmp_path = ckpt_dir / f".{_CHECKPOINT_SIDECAR_NAME}.{os.getpid()}.tmp"
    tmp_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, sidecar_path)
    return state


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


def parse_eval_save_steps(raw: Optional[str]) -> tuple[int, ...]:
    """Parse an optional comma-separated list of positive checkpoint steps to force-save & preserve."""
    if raw is None:
        return ()
    text = str(raw).strip()
    if not text:
        return ()
    steps = set()
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            step = int(token)
        except ValueError as exc:
            raise ValueError(f"--eval-save-steps entries must be positive integers, got {token!r}") from exc
        if step < 1:
            raise ValueError(f"--eval-save-steps entries must be >= 1, got {step}")
        steps.add(step)
    return tuple(sorted(steps))


def build_checkpoint_manager_options(
    *,
    checkpoint_every: int,
    max_checkpoints_to_keep: int = DEFAULT_MAX_CHECKPOINTS_TO_KEEP,
    eval_save_steps: Sequence[int] = (),
) -> ocp.CheckpointManagerOptions:
    """Build Orbax CheckpointManagerOptions guaranteeing ``eval_save_steps`` are saved & never pruned."""
    if int(checkpoint_every) < 1:
        raise ValueError(f"checkpoint_every must be >= 1, got {checkpoint_every}")
    if int(max_checkpoints_to_keep) < 1:
        raise ValueError(f"max_checkpoints_to_keep must be >= 1, got {max_checkpoints_to_keep}")
    pinned = tuple(sorted({int(s) for s in eval_save_steps}))
    if any(s < 1 for s in pinned):
        raise ValueError(f"eval_save_steps must all be >= 1, got {pinned}")
    if pinned:
        return ocp.CheckpointManagerOptions(
            save_interval_steps=int(checkpoint_every),
            save_on_steps=frozenset(pinned),
            preservation_policy=ocp_preservation_policy.AnyPreservationPolicy(
                [
                    ocp_preservation_policy.LatestN(int(max_checkpoints_to_keep)),
                    ocp_preservation_policy.CustomSteps(list(pinned)),
                ]
            ),
            best_mode="max",
        )
    return ocp.CheckpointManagerOptions(
        max_to_keep=int(max_checkpoints_to_keep),
        save_interval_steps=int(checkpoint_every),
        best_mode="max",
    )


def estimate_prior_from_dataset(
    dataset_dir: Path,
    num_model_output_frames: int,
    max_samples: int = 32,
    fallback: float = DEFAULT_FRAME_PRIOR,
    apply_sustain: bool = True,
) -> float:
    """Estimate positive class prior pi from up to `max_samples` training samples.

    Falls back to `fallback` (default 0.04) when `max_samples <= 0`, the dataset is
    missing or empty, or label loading fails.
    """
    if max_samples <= 0:
        return fallback
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        return fallback
    try:
        sample_names = AudioToMidiDatasetLoader.load_sample_names(dataset_path)
        if not sample_names:
            return fallback
        subset = list(sample_names[:max_samples])
        if apply_sustain:
            midi_events, _audio, _names = AudioToMidiDatasetLoader.load_samples(
                dataset_path,
                int(num_model_output_frames),
                subset,
                AudioToMidiDatasetLoader.SAMPLE_RATE,
                MODEL_AUDIO_LENGTH,
                skip_cache=True,
            )
        else:
            midi_events, _audio, _names = AudioToMidiDatasetLoader.load_samples(
                dataset_path,
                int(num_model_output_frames),
                subset,
                AudioToMidiDatasetLoader.SAMPLE_RATE,
                MODEL_AUDIO_LENGTH,
                skip_cache=True,
                apply_sustain=False,
            )
        if midi_events.size == 0:
            return fallback
        return estimate_class_prior(midi_events[..., FRAME_SLICE])
    except Exception as exc:
        print(f"WARNING: Failed to estimate class prior from {dataset_path} ({exc}); using fallback {fallback}")
        return fallback


def apply_output_prior_bias(model_ensemble, prior: float):
    """Initialize decoder frame-head bias from `prior` across the ensemble."""
    b0 = prior_to_bias(prior)
    return eqx.tree_at(
        lambda m: m.decoder.frame_head.bias,
        model_ensemble,
        jnp.full_like(model_ensemble.decoder.frame_head.bias, b0),
    )


def configure_jax_compilation_cache(cache_dir: Optional[Path | str]) -> Optional[Path]:
    """Configure JAX's persistent compilation cache when a non-empty directory is provided."""
    if cache_dir is None or str(cache_dir).strip() == "":
        return None

    resolved = Path(cache_dir).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(resolved))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update(
        "jax_persistent_cache_enable_xla_caches",
        "xla_gpu_per_fusion_autotune_cache_dir",
    )
    return resolved


class _TrackExplicitInt(argparse.Action):
    """Store an option and record that it was explicitly supplied on the CLI."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        explicit = getattr(namespace, "_explicit_args", None)
        if explicit is None:
            explicit = set()
            setattr(namespace, "_explicit_args", explicit)
        explicit.add(self.dest)


class _TrackExplicitBooleanOptionalAction(argparse.BooleanOptionalAction):
    """BooleanOptionalAction that also records explicit CLI presence in ``_explicit_args``."""

    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, values, option_string=option_string)
        explicit = getattr(namespace, "_explicit_args", None)
        if explicit is None:
            explicit = set()
            setattr(namespace, "_explicit_args", explicit)
        explicit.add(self.dest)


def _available_cpu_count() -> int:
    """Return process-available CPU count, honoring ``os.sched_getaffinity(0)`` when supported."""
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    if callable(sched_getaffinity):
        try:
            affinity = sched_getaffinity(0)
            if affinity:
                return len(affinity)
        except OSError:
            pass
    return os.cpu_count() or 1


def configure_worker_rayon_threads(
    num_workers: int,
    *,
    threads_per_worker: int = 1,
) -> Optional[int]:
    """Budget ``RAYON_NUM_THREADS`` per Grain worker unless already set in the environment."""
    if num_workers <= 0 or "RAYON_NUM_THREADS" in os.environ:
        return None
    total_worker_threads = max(1, int(num_workers)) * max(1, int(threads_per_worker))
    budget = max(1, _available_cpu_count() // total_worker_threads)
    os.environ["RAYON_NUM_THREADS"] = str(budget)
    return budget


def should_mono_downmix_before_resample(
    active_config: Mapping[str, object],
    transform_settings: Optional[TransformSettings] = None,
    *,
    augment_maestro: bool = True,
) -> bool:
    """Return True iff the stem averages stereo to mono AND MAESTRO augmentation is disabled.

    Restricted strictly to unaugmented MAESTRO (``not augment_maestro`` or
    ``transform_settings is None``) so stereo-dependent augmentations (pan, channel switch,
    reverb, EQ, tuning jitter, and audio-hash seeding) never diverge when augmentation is enabled.
    """
    return bool(active_config.get("stem_mono", False)) and (
        not augment_maestro or transform_settings is None
    )


def build_arg_parser(current_directory: Optional[Path] = None) -> argparse.ArgumentParser:
    if current_directory is None:
        current_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train the audio-to-midi model.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(os.environ.get("AUDIO_TO_MIDI_DATASET_DIR", current_directory / "dataset")),
        help="Path to the SwiftMidiBouncer training dataset directory (or set AUDIO_TO_MIDI_DATASET_DIR).",
    )
    parser.add_argument(
        "--maestro-dir",
        type=Path,
        default=Path(os.environ["MAESTRO_DATASET_DIR"]) if os.environ.get("MAESTRO_DATASET_DIR") else None,
        help="Optional path to a MAESTRO v3.0.0 directory for co-training (or set MAESTRO_DATASET_DIR).",
    )
    parser.add_argument(
        "--maestro-ratio",
        type=float,
        default=0.5,
        help="Long-run fraction of training windows drawn from MAESTRO when --maestro-dir is set (default: 0.5).",
    )
    parser.add_argument(
        "--maestro-augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply the training augmentation pipeline to MAESTRO windows (default: enabled; pass --no-maestro-augment to disable).",
    )
    parser.add_argument(
        "--maestro-apply-sustain",
        "--apply-sustain",
        dest="maestro_apply_sustain",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Extend note frame/offset targets while sustain pedal CC64 >= 64 is held for both MAESTRO and CSV/bouncer datasets (default: enabled; pass --no-apply-sustain or --no-maestro-apply-sustain for raw note-off targets).",
    )
    parser.add_argument(
        "--maestro-rms-cache",
        type=Path,
        default=None,
        help="Optional JSON file path to load/save precomputed per-piece MAESTRO stereo RMS normalization scales.",
    )
    parser.add_argument(
        "--precompute-maestro-rms",
        action="store_true",
        default=False,
        help="Precompute all MAESTRO piece stereo RMS scales in parallel at startup before spawning data workers.",
    )
    parser.add_argument(
        "--maestro-midi-cache",
        type=Path,
        default=None,
        help="Optional compressed NPZ file path to load/save pre-parsed MAESTRO MIDI data (non-pickle).",
    )
    parser.add_argument(
        "--precompute-maestro-midi",
        action="store_true",
        default=False,
        help="Pre-parse all MAESTRO MIDI files and build interval indexes at startup before spawning data workers.",
    )
    parser.add_argument(
        "--validation-dir",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Validation dataset directory as name=path (repeatable).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=current_directory / "audio_to_midi_checkpoints",
        help="Path to store model checkpoints.",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=200_000,
        help="Total number of training steps (default: 200000).",
    )
    parser.add_argument(
        "--minibatch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        action=_TrackExplicitInt,
        help=(
            f"Microbatch size per gradient accumulation step (default: {DEFAULT_BATCH_SIZE} for "
            f"1D transformer, {DEFAULT_DUAL_AXIS_MINIBATCH_SIZE} for --backbone dual-axis). "
            f"Must divide {DEFAULT_BATCH_SIZE}."
        ),
    )
    parser.add_argument(
        "--remat-transformer",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable jax.checkpoint rematerialization across Transformer layers to reduce VRAM "
            "(default: disabled; pass --remat-transformer to enable)."
        ),
    )
    parser.add_argument(
        "--remat-mode",
        choices=VALID_REMAT_MODES,
        default=None,
        help=(
            "Fine-grained Transformer rematerialization mode: 'off', 'full' (equivalent to "
            "--remat-transformer), or 'freq_only' (checkpoint only biased frequency attention "
            "core to avoid saving 124 MB/layer score buffers). Overrides --remat-transformer when set."
        ),
    )
    parser.add_argument(
        "--attention-impl",
        choices=VALID_ATTENTION_IMPLEMENTATIONS,
        default="auto",
        help=(
            "Attention backend for Transformer layers: 'auto' (probe cuDNN FlashAttention on GPU BF16 "
            "with automatic XLA fallback), 'xla', or 'cudnn' (default: auto)."
        ),
    )
    parser.add_argument(
        "--freq-attention-impl",
        choices=VALID_FREQ_ATTENTION_IMPLEMENTATIONS,
        default="auto",
        help=(
            "Attention backend for biased Dual-Axis frequency attention: 'auto' (currently 'xla'), "
            "'xla', 'cudnn', or 'pallas' (fused SRAM Pallas-Triton kernel with non-atomic dBias)."
        ),
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=1000,
        action=_TrackExplicitInt,
        help="Number of linear learning-rate warmup steps (default: 1000; auto-clamped below --num-steps if not explicitly set).",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=20,
        help="Save a checkpoint every N steps (default: 20).",
    )
    parser.add_argument(
        "--print-every",
        type=int,
        default=10,
        help="Log training loss and diagnostics every N steps (default: 10).",
    )
    parser.add_argument(
        "--testset-loss-every",
        type=int,
        default=20,
        help="Evaluate validation datasets every N steps (default: 20).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=3,
        help="Number of Grain data-loader worker processes (default: 3). When > 0 and RAYON_NUM_THREADS is unset, RAYON_NUM_THREADS is budgeted to max(1, cpu_count // num_workers).",
    )
    default_jax_cache_env = os.environ.get("JAX_COMPILATION_CACHE_DIR")
    default_jax_cache = (
        ""
        if default_jax_cache_env == ""
        else default_jax_cache_env
        if default_jax_cache_env is not None
        else str(current_directory / "jax_cache")
    )
    parser.add_argument(
        "--jax-cache-dir",
        type=str,
        default=default_jax_cache,
        help="Directory for JAX persistent compilation cache (or set JAX_COMPILATION_CACHE_DIR; empty string disables).",
    )
    parser.add_argument(
        "--stem",
        choices=VALID_STEMS,
        default=model_config["stem"],
        action=_TrackExplicitInt,
        help=f"Audio front-end stem architecture (default: {model_config['stem']}).",
    )
    parser.add_argument(
        "--stem-mono",
        action=_TrackExplicitBooleanOptionalAction,
        default=bool(model_config["stem_mono"]),
        help=(
            "Average stereo input to mono before the STFT stem "
            f"(default: {bool(model_config['stem_mono'])}; stereo phase-intact STFT by default)."
        ),
    )
    parser.add_argument(
        "--backbone",
        choices=VALID_BACKBONES,
        default=model_config["backbone"],
        action=_TrackExplicitInt,
        help=f"Sequence mixer backbone: 'transformer' (1D) or 'dual-axis' (Freq+Time) (default: {model_config['backbone']}).",
    )
    parser.add_argument(
        "--dual-axis-dim",
        type=int,
        default=int(model_config["dual_axis_dim"]),
        action=_TrackExplicitInt,
        help=f"Per-key channel width C for --backbone dual-axis (default: {model_config['dual_axis_dim']}).",
    )
    parser.add_argument(
        "--dual-axis-heads",
        type=int,
        default=int(model_config["dual_axis_heads"]),
        action=_TrackExplicitInt,
        help=f"Number of attention heads for --backbone dual-axis (default: {model_config['dual_axis_heads']}).",
    )
    parser.add_argument(
        "--dual-axis-layers",
        type=int,
        default=int(model_config["num_dual_axis_layers"]),
        action=_TrackExplicitInt,
        help=f"Number of Dual-Axis (Freq+Time) blocks for --backbone dual-axis (default: {model_config['num_dual_axis_layers']}).",
    )
    parser.add_argument(
        "--dual-axis-ffn-expansion",
        type=float,
        default=float(model_config["dual_axis_ffn_expansion"]),
        action=_TrackExplicitInt,
        help=(
            "FFN intermediate expansion multiplier (> 0) for --backbone dual-axis "
            f"(default: {model_config['dual_axis_ffn_expansion']})."
        ),
    )
    parser.add_argument(
        "--dual-axis-single-ffn",
        action=_TrackExplicitBooleanOptionalAction,
        default=bool(model_config["dual_axis_single_ffn"]),
        help=(
            "Omit per-layer freq_ffn in Dual-Axis blocks (FreqAttn -> TimeAttn -> time_ffn) "
            "uniformly across all layers (default: disabled)."
        ),
    )
    parser.add_argument(
        "--decoder-feedback-kernel-size",
        type=int,
        default=int(model_config["decoder_feedback_kernel_size"]),
        action=_TrackExplicitInt,
        help=(
            "Optional Arm B1 parallel feedback-only temporal Conv2d kernel size (0 disables, "
            "or odd integer >= 5 such as 7) inside DualAxisConditionedDecoder (default: 0)."
        ),
    )
    parser.add_argument(
        "--finger-release-head",
        action=_TrackExplicitBooleanOptionalAction,
        default=bool(model_config["finger_release_head"]),
        help=(
            "Add lightweight auxiliary raw key-release linear heads (key_frame + key_offset) "
            "supervised by un-extended MIDI targets (default: disabled)."
        ),
    )
    parser.add_argument(
        "--finger-release-refine",
        action=_TrackExplicitBooleanOptionalAction,
        default=bool(model_config["finger_release_refine"]),
        help=(
            "Enable Arm C dedicated playable finger-release refinement residual branch inside "
            "DualAxisConditionedDecoder (requires --finger-release-head; default: disabled)."
        ),
    )
    parser.add_argument(
        "--finger-release-refine-kernel-size",
        type=int,
        default=int(model_config["finger_release_refine_kernel_size"]),
        action=_TrackExplicitInt,
        help=(
            "Temporal kernel size (odd integer >= 3) for Arm C finger-release refinement conv "
            f"(default: {model_config['finger_release_refine_kernel_size']})."
        ),
    )
    parser.add_argument(
        "--finger-release-refine-dim",
        type=int,
        default=int(model_config["finger_release_refine_dim"]),
        action=_TrackExplicitInt,
        help=(
            "Hidden channel width (>= 4) for Arm C finger-release refinement branch "
            f"(default: {model_config['finger_release_refine_dim']})."
        ),
    )
    parser.add_argument(
        "--finger-release-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_OPTIONS.finger_release_weight,
        help=(
            "Auxiliary loss weight >= 0.0 for the finger-release head (key_frame + key_offset) "
            f"(default: {DEFAULT_TRAIN_LOSS_OPTIONS.finger_release_weight})."
        ),
    )
    parser.add_argument(
        "--lr-schedule",
        choices=VALID_LR_SCHEDULES,
        default=DEFAULT_LR_SCHEDULE,
        help=f"Learning rate schedule: 'cosine' or 'wsd' (warmup-stable-decay) (default: {DEFAULT_LR_SCHEDULE}).",
    )
    parser.add_argument(
        "--lr-decay-steps",
        type=int,
        default=None,
        help="Cooldown decay steps at the end of training for --lr-schedule wsd (e.g., 5000 for 15k->20k).",
    )
    parser.add_argument(
        "--lr-min-ratio",
        type=float,
        default=DEFAULT_LR_MIN_RATIO,
        help=f"Minimum LR floor as a fraction of peak LR in [0.0, 1.0] (default: {DEFAULT_LR_MIN_RATIO}).",
    )
    parser.add_argument(
        "--max-checkpoints-to-keep",
        type=int,
        default=DEFAULT_MAX_CHECKPOINTS_TO_KEEP,
        help=f"Maximum number of recent periodic checkpoints to retain (default: {DEFAULT_MAX_CHECKPOINTS_TO_KEEP}).",
    )
    parser.add_argument(
        "--eval-save-steps",
        type=str,
        default=None,
        help="Optional comma-separated training steps to force-save and never prune (e.g. '10000,15000,20000').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic seed for Grain data order, mixing, and training RNG (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--aug-seed",
        type=int,
        default=None,
        help="Optional deterministic seed for per-sample Rust audio augmentations (defaults to --seed).",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=DEFAULT_EMA_DECAY,
        help=(
            f"FP32 exponential moving average decay in [0.0, 1.0) updated after each non-skipped step "
            f"(default: {DEFAULT_EMA_DECAY}; 0.0 disables EMA)."
        ),
    )
    parser.add_argument(
        "--onset-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_WEIGHTS["onset"],
        help=f"Loss weight for the onset head (default: {DEFAULT_TRAIN_LOSS_WEIGHTS['onset']}).",
    )
    parser.add_argument(
        "--offset-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_WEIGHTS["offset"],
        help=f"Loss weight for the offset head (default: {DEFAULT_TRAIN_LOSS_WEIGHTS['offset']}).",
    )
    parser.add_argument(
        "--frame-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_WEIGHTS["frame"],
        help=f"Loss weight for the frame head (default: {DEFAULT_TRAIN_LOSS_WEIGHTS['frame']}).",
    )
    parser.add_argument(
        "--velocity-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_WEIGHTS["velocity"],
        help=f"Loss weight for the velocity head (default: {DEFAULT_TRAIN_LOSS_WEIGHTS['velocity']}).",
    )
    parser.add_argument(
        "--pedal-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_WEIGHTS["pedal"],
        help=f"Loss weight for the pedal head (default: {DEFAULT_TRAIN_LOSS_WEIGHTS['pedal']}).",
    )
    parser.add_argument(
        "--velocity-corr-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_OPTIONS.velocity_corr_weight,
        help=(
            "Weight for within-window Pearson velocity correlation loss >= 0.0 "
            f"(default: {DEFAULT_TRAIN_LOSS_OPTIONS.velocity_corr_weight})."
        ),
    )
    parser.add_argument(
        "--held-key-onset-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_OPTIONS.held_key_onset_weight,
        help=(
            "Onset BCE negative weight > 0.0 while a key is already sustaining "
            f"(default: {DEFAULT_TRAIN_LOSS_OPTIONS.held_key_onset_weight})."
        ),
    )
    parser.add_argument(
        "--soft-onset-boost",
        type=float,
        default=DEFAULT_TRAIN_LOSS_OPTIONS.soft_onset_boost,
        help=(
            "Per-attack onset BCE positive boost in [0.0, 1e6] for soft (pp, velocity < 0.5) "
            f"note attacks (default: {DEFAULT_TRAIN_LOSS_OPTIONS.soft_onset_boost})."
        ),
    )
    parser.add_argument(
        "--onset-pos-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_OPTIONS.onset_pos_weight,
        help=(
            "Positive-class BCE multiplier > 0.0 for the onset head "
            f"(default: {DEFAULT_TRAIN_LOSS_OPTIONS.onset_pos_weight})."
        ),
    )
    parser.add_argument(
        "--active-offset-neg-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_OPTIONS.active_offset_neg_weight,
        help=(
            "Offset BCE negative weight > 0.0 on interior active sustained frames "
            "(excluding +/-2 frames around offsets and +2 frames after onsets; "
            f"default: {DEFAULT_TRAIN_LOSS_OPTIONS.active_offset_neg_weight})."
        ),
    )
    parser.add_argument(
        "--pedal-edge-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_OPTIONS.pedal_edge_weight,
        help=(
            "Channel weight > 0.0 for pedal onset/offset edges relative to pedal frame "
            f"(default: {DEFAULT_TRAIN_LOSS_OPTIONS.pedal_edge_weight})."
        ),
    )
    parser.add_argument(
        "--rir-dir",
        type=Path,
        default=None,
        help=(
            "Optional path to a directory of room impulse response (.wav) files for live "
            "reverb and iPhone-mic augmentation (uses <rir-dir>/train if present)."
        ),
    )
    parser.add_argument(
        "--optimizer",
        choices=VALID_OPTIMIZERS,
        default=DEFAULT_OPTIMIZER,
        help=f"Optimizer for training: 'muon', 'normuon', or 'adamw' (default: {DEFAULT_OPTIMIZER}).",
    )
    parser.add_argument(
        "--normuon-beta2",
        type=float,
        default=DEFAULT_NORMUON_BETA2,
        help=(
            "Per-neuron second-moment EMA decay beta2 in [0.0, 1.0) for --optimizer normuon "
            f"(default: {DEFAULT_NORMUON_BETA2})."
        ),
    )
    parser.add_argument(
        "--distractor-dir",
        type=Path,
        default=None,
        help="Optional path to a prepared phone-noise distractor corpus directory containing manifest.json.",
    )
    parser.add_argument(
        "--distractor-probability",
        type=float,
        default=0.0,
        help="Probability of mixing a phone-noise distractor into a positive piano window in [0.0, 1.0] (default: 0.0).",
    )
    parser.add_argument(
        "--distractor-negative-probability",
        type=float,
        default=0.0,
        help="Probability of replacing a training window with a pure-distractor negative in [0.0, 1.0] (default: 0.0).",
    )
    parser.add_argument(
        "--phone-mic-probability",
        type=float,
        default=DEFAULT_PHONE_MIC_PROBABILITY,
        help=(
            "Probability of applying iPhone MEMS microphone augmentation in [0.0, 1.0] "
            f"(default: {DEFAULT_PHONE_MIC_PROBABILITY})."
        ),
    )
    parser.add_argument(
        "--farfield-dir",
        type=Path,
        default=None,
        help="Optional path to a far-field ambient corpus directory containing manifest.json (falls back to synthetic <500 Hz roar if omitted).",
    )
    parser.add_argument(
        "--farfield-rir-dir",
        type=Path,
        default=None,
        help="Optional path to a directory of large-hall RIR (.wav) files for far-field augmentation (falls back to synthetic RT60 1.2-3.5s RIR if omitted).",
    )
    parser.add_argument(
        "--farfield-probability",
        type=float,
        default=0.0,
        help="Probability of applying the exclusive far-field public-space augmentation profile in [0.0, 1.0] (default: 0.0).",
    )
    parser.add_argument(
        "--farfield-negative-probability",
        type=float,
        default=0.0,
        help="Probability of replacing a training window with a pure far-field ambient negative in [0.0, 1.0] (default: 0.0).",
    )
    return parser


def parse_args(
    argv: Optional[list[str]] = None,
    current_directory: Optional[Path] = None,
) -> argparse.Namespace:
    parser = build_arg_parser(current_directory)
    args = parser.parse_args(argv)

    explicit_args = getattr(args, "_explicit_args", set())

    if "minibatch_size" not in explicit_args and args.backbone == "dual-axis":
        args.minibatch_size = DEFAULT_DUAL_AXIS_MINIBATCH_SIZE

    if args.num_steps < 1:
        parser.error("--num-steps must be >= 1")
    if args.minibatch_size < 1 or args.minibatch_size > DEFAULT_BATCH_SIZE or DEFAULT_BATCH_SIZE % args.minibatch_size != 0:
        parser.error(
            f"--minibatch-size must satisfy 1 <= minibatch_size <= {DEFAULT_BATCH_SIZE} "
            f"and divide {DEFAULT_BATCH_SIZE}, got {args.minibatch_size}"
        )
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be >= 0")
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be >= 1")
    if args.print_every < 1:
        parser.error("--print-every must be >= 1")
    if args.testset_loss_every < 1:
        parser.error("--testset-loss-every must be >= 1")
    if args.num_workers < 0:
        parser.error("--num-workers must be >= 0")
    if not (0.0 <= args.maestro_ratio <= 1.0):
        parser.error("--maestro-ratio must be in [0.0, 1.0]")
    if args.rir_dir is not None:
        rir_root = Path(args.rir_dir).resolve()
        if not rir_root.is_dir():
            parser.error(f"--rir-dir directory not found: {args.rir_dir}")
        train_sub = rir_root / "train"
        if train_sub.exists() or train_sub.is_symlink():
            if train_sub.is_symlink() or not train_sub.is_dir():
                parser.error(f"--rir-dir train/ entry must be a real directory inside {rir_root}")
            resolved_train = train_sub.resolve()
            if not resolved_train.is_relative_to(rir_root):
                parser.error(f"--rir-dir train/ resolves outside {rir_root}")
            # Match Rust discover_rir_files eligibility exactly: non-symlink dirs & non-symlink .wav files
            has_wav = False
            stack = [resolved_train]
            while stack and not has_wav:
                cur = stack.pop()
                try:
                    entries = list(cur.iterdir())
                except OSError:
                    continue
                for entry in entries:
                    if entry.is_symlink():
                        continue
                    try:
                        is_dir = entry.is_dir()
                        is_file = entry.is_file()
                    except OSError:
                        continue
                    if is_dir:
                        if entry.resolve().is_relative_to(resolved_train):
                            stack.append(entry)
                    elif (
                        is_file
                        and entry.suffix.lower() == ".wav"
                        and entry.resolve().is_relative_to(resolved_train)
                    ):
                        has_wav = True
                        break
            if not has_wav:
                parser.error(f"--rir-dir contains no eligible non-symlink .wav files under {resolved_train}")
        else:
            has_wav = any(
                not p.is_symlink()
                and p.is_file()
                and p.suffix.lower() == ".wav"
                and p.resolve().is_relative_to(rir_root)
                for p in rir_root.iterdir()
            )
            if not has_wav:
                parser.error(f"--rir-dir contains no eligible non-symlink .wav files in {rir_root}")
    if not math.isfinite(args.distractor_probability) or not (0.0 <= args.distractor_probability <= 1.0):
        parser.error("--distractor-probability must be finite and in [0.0, 1.0]")
    if not math.isfinite(args.distractor_negative_probability) or not (
        0.0 <= args.distractor_negative_probability <= 1.0
    ):
        parser.error("--distractor-negative-probability must be finite and in [0.0, 1.0]")
    if args.distractor_probability + args.distractor_negative_probability > 1.0:
        parser.error("--distractor-probability + --distractor-negative-probability must be <= 1.0")
    if args.distractor_probability > 0.0 or args.distractor_negative_probability > 0.0:
        if args.distractor_dir is None:
            parser.error(
                "--distractor-dir is required when --distractor-probability > 0 "
                "or --distractor-negative-probability > 0"
            )
        if args.maestro_dir is not None and args.maestro_ratio == 1.0 and not args.maestro_augment:
            parser.error(
                "--distractor-probability / --distractor-negative-probability cannot be enabled "
                "on a MAESTRO-only run (--maestro-ratio 1.0) with --no-maestro-augment"
            )
        manifest_path = Path(args.distractor_dir) / "manifest.json"
        if not manifest_path.is_file():
            parser.error(f"Distractor manifest not found: {manifest_path}")
    if not math.isfinite(args.phone_mic_probability) or not (0.0 <= args.phone_mic_probability <= 1.0):
        parser.error("--phone-mic-probability must be finite and in [0.0, 1.0]")
    if not math.isfinite(args.farfield_probability) or not (0.0 <= args.farfield_probability <= 1.0):
        parser.error("--farfield-probability must be finite and in [0.0, 1.0]")
    if not math.isfinite(args.farfield_negative_probability) or not (
        0.0 <= args.farfield_negative_probability <= 1.0
    ):
        parser.error("--farfield-negative-probability must be finite and in [0.0, 1.0]")
    if args.farfield_probability + args.farfield_negative_probability > 1.0:
        parser.error("--farfield-probability + --farfield-negative-probability must be <= 1.0")
    if args.farfield_probability > 0.0 or args.farfield_negative_probability > 0.0:
        if args.maestro_dir is not None and args.maestro_ratio == 1.0 and not args.maestro_augment:
            parser.error(
                "--farfield-probability / --farfield-negative-probability cannot be enabled "
                "on a MAESTRO-only run (--maestro-ratio 1.0) with --no-maestro-augment"
            )
        if args.farfield_dir is not None:
            ff_root = Path(args.farfield_dir).resolve()
            if any(p.lower() in ("val", "test") for p in ff_root.parts):
                parser.error(f"--farfield-dir must not reference a held-out val/test directory: {args.farfield_dir}")
            ff_manifest = ff_root / "ambient" / "manifest.json"
            if not ff_manifest.is_file():
                ff_manifest = ff_root / "manifest.json"
            if not ff_manifest.is_file():
                parser.error(f"Far-field manifest not found under {ff_root}")
    if args.farfield_rir_dir is not None:
        ff_rir_root = Path(args.farfield_rir_dir).resolve()
        if any(p.lower() in ("val", "test") for p in ff_rir_root.parts):
            parser.error(f"--farfield-rir-dir must not reference a held-out val/test directory: {args.farfield_rir_dir}")
        if not ff_rir_root.is_dir():
            parser.error(f"--farfield-rir-dir directory not found: {args.farfield_rir_dir}")
    try:
        args.ema_decay = validate_ema_decay(args.ema_decay)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        args.normuon_beta2 = validate_normuon_beta2(args.normuon_beta2)
    except ValueError as exc:
        parser.error(str(exc))

    head_weights = {
        "onset": args.onset_weight,
        "offset": args.offset_weight,
        "frame": args.frame_weight,
        "velocity": args.velocity_weight,
        "pedal": args.pedal_weight,
    }
    try:
        validate_loss_weights(head_weights)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        validate_loss_options(
            LossOptions(
                velocity_corr_weight=args.velocity_corr_weight,
                held_key_onset_weight=args.held_key_onset_weight,
                soft_onset_boost=args.soft_onset_boost,
                onset_pos_weight=args.onset_pos_weight,
                pedal_edge_weight=args.pedal_edge_weight,
                label_smoothing_alpha=0.0,
                active_offset_neg_weight=args.active_offset_neg_weight,
                finger_release_weight=args.finger_release_weight,
            )
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.dual_axis_dim <= 0:
        parser.error("--dual-axis-dim must be > 0")
    if args.dual_axis_heads <= 0:
        parser.error("--dual-axis-heads must be > 0")
    if args.dual_axis_layers < 1:
        parser.error("--dual-axis-layers must be >= 1")
    if not math.isfinite(args.dual_axis_ffn_expansion) or args.dual_axis_ffn_expansion <= 0.0:
        parser.error(
            f"--dual-axis-ffn-expansion must be finite and > 0, got {args.dual_axis_ffn_expansion}"
        )
    if args.decoder_feedback_kernel_size != 0 and (
        args.decoder_feedback_kernel_size < 5 or args.decoder_feedback_kernel_size % 2 == 0
    ):
        parser.error(
            "--decoder-feedback-kernel-size must be 0 (disabled) or an odd integer >= 5, "
            f"got {args.decoder_feedback_kernel_size}"
        )
    if args.finger_release_refine_kernel_size < 3 or args.finger_release_refine_kernel_size % 2 == 0:
        parser.error(
            "--finger-release-refine-kernel-size must be an odd integer >= 3, "
            f"got {args.finger_release_refine_kernel_size}"
        )
    if args.finger_release_refine_dim < 4:
        parser.error(
            f"--finger-release-refine-dim must be >= 4, got {args.finger_release_refine_dim}"
        )
    # Only enforce cross-field dim/heads and stem/backbone checks in parse_args when
    # BOTH conflicting flags were explicitly supplied; otherwise defer to
    # resolve_training_model_config() so resuming a saved checkpoint (e.g. dim=160,
    # heads=5 with only `--dual-axis-heads 5`) succeeds cleanly.
    if "dual_axis_dim" in explicit_args and "dual_axis_heads" in explicit_args:
        if args.dual_axis_dim % args.dual_axis_heads != 0:
            parser.error(
                f"--dual-axis-dim ({args.dual_axis_dim}) must be divisible by --dual-axis-heads ({args.dual_axis_heads})"
            )
        if (args.dual_axis_dim // args.dual_axis_heads) % 2 != 0:
            parser.error(
                f"Dual-axis head_dim ({args.dual_axis_dim // args.dual_axis_heads}) must be even for RoPE"
            )
    if "finger_release_refine" in explicit_args and "finger_release_head" in explicit_args:
        if args.finger_release_refine and not args.finger_release_head:
            parser.error("--finger-release-refine requires --finger-release-head")
    if "backbone" in explicit_args and args.backbone != "dual-axis":
        if "dual_axis_single_ffn" in explicit_args and args.dual_axis_single_ffn:
            parser.error("--dual-axis-single-ffn is only valid with --backbone dual-axis")
        if "decoder_feedback_kernel_size" in explicit_args and args.decoder_feedback_kernel_size != 0:
            parser.error("--decoder-feedback-kernel-size > 0 is only valid with --backbone dual-axis")
        if "finger_release_refine" in explicit_args and args.finger_release_refine:
            parser.error("--finger-release-refine is only valid with --backbone dual-axis")

    if not math.isfinite(args.lr_min_ratio) or not (0.0 <= args.lr_min_ratio <= 1.0):
        parser.error(f"--lr-min-ratio must be finite and in [0.0, 1.0], got {args.lr_min_ratio}")
    if args.max_checkpoints_to_keep < 1:
        parser.error(
            f"--max-checkpoints-to-keep must be >= 1, got {args.max_checkpoints_to_keep}"
        )
    try:
        args.eval_save_steps = parse_eval_save_steps(args.eval_save_steps)
    except ValueError as exc:
        parser.error(str(exc))

    if "warmup_steps" in explicit_args:
        if args.warmup_steps > args.num_steps:
            parser.error("--warmup-steps must be <= --num-steps")
    elif args.warmup_steps > args.num_steps:
        args.warmup_steps = min(args.warmup_steps, max(0, args.num_steps - 1))

    if args.lr_schedule == "wsd":
        if args.lr_decay_steps is None:
            args.lr_decay_steps = max(
                0, min(args.num_steps - args.warmup_steps, max(1, args.num_steps // 4))
            )
        if args.lr_decay_steps < 0:
            parser.error("--lr-decay-steps must be >= 0")
        if args.warmup_steps + args.lr_decay_steps > args.num_steps:
            parser.error(
                f"--warmup-steps ({args.warmup_steps}) + --lr-decay-steps ({args.lr_decay_steps}) "
                f"must be <= --num-steps ({args.num_steps})"
            )
    elif args.lr_decay_steps is not None:
        parser.error("--lr-decay-steps is only valid with --lr-schedule wsd")

    return args


def resolve_training_minibatch_size(
    args: argparse.Namespace,
    active_config: Mapping[str, object],
    num_devices: int,
) -> int:
    """Resolve effective microbatch size, auto-selecting L2-resident default for dual-axis."""
    explicit_args = getattr(args, "_explicit_args", set())
    if "minibatch_size" not in explicit_args and active_config.get("backbone") == "dual-axis":
        minibatch_size = DEFAULT_DUAL_AXIS_MINIBATCH_SIZE
        if num_devices > 1 and minibatch_size % num_devices != 0:
            for candidate in (4, 8, 16, 32, DEFAULT_BATCH_SIZE):
                if (
                    candidate >= num_devices
                    and candidate % num_devices == 0
                    and DEFAULT_BATCH_SIZE % candidate == 0
                ):
                    minibatch_size = candidate
                    break
    else:
        minibatch_size = int(args.minibatch_size)
    if num_devices > 1 and minibatch_size % num_devices != 0:
        raise ValueError(
            f"--minibatch-size ({minibatch_size}) must be divisible by num_devices ({num_devices})"
        )
    return minibatch_size


def main():
    current_directory = Path(__file__).resolve().parent
    args = parse_args(current_directory=current_directory)
    maestro_active = args.maestro_dir is not None and args.maestro_ratio > 0.0
    configure_worker_rayon_threads(
        args.num_workers,
        threads_per_worker=2 if maestro_active else 1,
    )

    cache_dir = configure_jax_compilation_cache(args.jax_cache_dir)
    if cache_dir is not None:
        print(f"Using JAX persistent compilation cache at {cache_dir}")

    checkpoint_path = args.checkpoint_dir
    active_config, existing_step = resolve_training_model_config(
        checkpoint_path,
        stem=args.stem,
        backbone=args.backbone,
        stem_mono=bool(args.stem_mono),
        dual_axis_dim=int(args.dual_axis_dim),
        dual_axis_heads=int(args.dual_axis_heads),
        num_dual_axis_layers=int(args.dual_axis_layers),
        dual_axis_ffn_expansion=float(args.dual_axis_ffn_expansion),
        dual_axis_single_ffn=bool(args.dual_axis_single_ffn),
        finger_release_head=bool(args.finger_release_head),
        decoder_feedback_kernel_size=int(args.decoder_feedback_kernel_size),
        finger_release_refine=bool(args.finger_release_refine),
        finger_release_refine_kernel_size=int(args.finger_release_refine_kernel_size),
        finger_release_refine_dim=int(args.finger_release_refine_dim),
        explicit_args=getattr(args, "_explicit_args", set()),
    )
    if existing_step is not None:
        print(
            f"Found existing checkpoint at {checkpoint_path} (step {existing_step}); "
            f"using resolved architecture stem={active_config['stem']}, "
            f"backbone={active_config['backbone']}"
        )

    dataset_dir = args.dataset_dir
    testset_dirs = {}
    for entry in args.validation_dir:
        if "=" in entry:
            name, path_str = entry.split("=", 1)
            testset_dirs[name] = Path(path_str)
        else:
            p = Path(entry)
            testset_dirs[p.name] = p

    num_devices = len(jax.devices())

    batch_size = DEFAULT_BATCH_SIZE
    minibatch_size = resolve_training_minibatch_size(args, active_config, num_devices)
    num_steps = args.num_steps
    warmup_steps = args.warmup_steps
    base_learning_rate = 1 * 1e-4
    weight_decay = 0.005
    if existing_step is not None:
        saved_ensemble_size = infer_checkpoint_ensemble_size(checkpoint_path, existing_step, item_name="params")
        model_init_keys = jnp.stack([jax.random.key(i + 1) for i in range(saved_ensemble_size)])
    else:
        model_init_keys = jnp.stack([
            jax.random.key(1),
            # jax.random.key(2),
            # jax.random.key(3),
            # jax.random.key(4),
            # jax.random.key(5),
        ])

    base_loader_seed = int(args.seed)
    base_aug_seed = int(args.aug_seed) if args.aug_seed is not None else base_loader_seed
    loader_seed, aug_seed = resolve_effective_seeds(
        base_loader_seed,
        base_aug_seed,
        resume_step=existing_step,
    )
    transform_settings = build_transform_settings(
        rir_dir=args.rir_dir,
        phone_mic_probability=args.phone_mic_probability,
        distractor_dir=args.distractor_dir,
        distractor_probability=args.distractor_probability,
        distractor_negative_probability=args.distractor_negative_probability,
        farfield_dir=args.farfield_dir,
        farfield_rir_dir=args.farfield_rir_dir,
        farfield_probability=args.farfield_probability,
        farfield_negative_probability=args.farfield_negative_probability,
        seed=aug_seed,
    )

    checkpoint_every = args.checkpoint_every
    checkpoints_to_keep = int(args.max_checkpoints_to_keep)
    dataset_num_workers = args.num_workers

    main_key = jax.random.PRNGKey(base_loader_seed)
    if existing_step is not None:
        main_key = jax.random.fold_in(main_key, int(existing_step))
    training_key, = jax.random.split(main_key, num=1)

    print(f"Running on {num_devices} devices with an effective batch size of {batch_size} with mini-batches {minibatch_size}")

    loss_weights = validate_loss_weights({
        "onset": args.onset_weight,
        "offset": args.offset_weight,
        "frame": args.frame_weight,
        "velocity": args.velocity_weight,
        "pedal": args.pedal_weight,
    })
    loss_options = validate_loss_options(
        LossOptions(
            velocity_corr_weight=args.velocity_corr_weight,
            held_key_onset_weight=args.held_key_onset_weight,
            soft_onset_boost=args.soft_onset_boost,
            onset_pos_weight=args.onset_pos_weight,
            pedal_edge_weight=args.pedal_edge_weight,
            label_smoothing_alpha=float(transform_settings.label_smoothing_alpha),
            active_offset_neg_weight=args.active_offset_neg_weight,
            finger_release_weight=args.finger_release_weight,
        )
    )

    summary_writer = configure_tensorboard()
    h_params = {
        k: (str(v) if isinstance(v, (list, tuple)) or v is None else v)
        for k, v in active_config.items()
    }
    resolved_remat_mode = (
        normalize_remat_mode(args.remat_mode)
        if getattr(args, "remat_mode", None) is not None
        else normalize_remat_mode(bool(args.remat_transformer))
    )
    h_params["train/batch_size"] = batch_size
    h_params["train/minibatch_size"] = minibatch_size
    h_params["train/remat_transformer"] = resolved_remat_mode
    h_params["train/attention_impl"] = str(args.attention_impl)
    h_params["train/freq_attention_impl"] = str(getattr(args, "freq_attention_impl", "auto"))
    h_params["train/total_steps"] = num_steps
    h_params["train/warmup_steps"] = warmup_steps
    h_params["train/lr_schedule"] = str(args.lr_schedule)
    h_params["train/lr_decay_steps"] = int(args.lr_decay_steps or 0)
    h_params["train/label_smoothing"] = float(transform_settings.label_smoothing_alpha)
    h_params["train/lr_min_ratio"] = float(args.lr_min_ratio)
    h_params["train/seed"] = loader_seed
    h_params["train/aug_seed"] = aug_seed
    h_params["train/channel_switch_probability"] = float(transform_settings.channel_switch_probability)
    h_params["train/mono_fold_probability"] = float(transform_settings.mono_fold_probability)
    h_params["train/phone_mic_probability"] = float(transform_settings.phone_mic_probability)
    h_params["train/rir_dir"] = str(transform_settings.rir_dir or "")
    h_params["train/optimizer"] = str(args.optimizer)
    if args.optimizer in MUON_FAMILY_OPTIMIZERS:
        h_params["train/muon_lr_multiplier"] = float(DEFAULT_MUON_LR_MULTIPLIER)
    if args.optimizer == "normuon":
        h_params["train/normuon_beta2"] = float(args.normuon_beta2)
    h_params["train/distractor_probability"] = float(transform_settings.distractor_probability)
    h_params["train/distractor_negative_probability"] = float(
        transform_settings.distractor_negative_probability
    )
    h_params["train/distractor_dir"] = str(transform_settings.distractor_dir or "")
    h_params["train/farfield_probability"] = float(transform_settings.farfield_probability)
    h_params["train/farfield_negative_probability"] = float(
        transform_settings.farfield_negative_probability
    )
    h_params["train/farfield_dir"] = str(transform_settings.farfield_dir or "")
    h_params["train/farfield_rir_dir"] = str(transform_settings.farfield_rir_dir or "")
    h_params["train/ema_decay"] = float(args.ema_decay)
    h_params["train/apply_sustain"] = bool(args.maestro_apply_sustain)
    for head_name in LOSS_HEAD_NAMES:
        h_params[f"train/weight_{head_name}"] = float(loss_weights[head_name])
    h_params["train/velocity_corr_weight"] = float(loss_options.velocity_corr_weight)
    h_params["train/held_key_onset_weight"] = float(loss_options.held_key_onset_weight)
    h_params["train/soft_onset_boost"] = float(loss_options.soft_onset_boost)
    h_params["train/onset_pos_weight"] = float(loss_options.onset_pos_weight)
    h_params["train/active_offset_neg_weight"] = float(loss_options.active_offset_neg_weight)
    h_params["train/pedal_edge_weight"] = float(loss_options.pedal_edge_weight)
    h_params["train/finger_release_weight"] = float(loss_options.finger_release_weight)
    summary_writer.add_hparams(h_params, {})

    sample_rate = AudioToMidiDatasetLoader.SAMPLE_RATE
    audio_duration = MODEL_AUDIO_LENGTH
    hop_length = int(active_config.get("dft_hop_length") or DEFAULT_HOP_LENGTH)
    rope_max_len = max(
        512,
        int(math.ceil(sample_rate * audio_duration / max(1, hop_length))) + 16,
    )
    rope_freqs = precompute_frequencies(resolve_config_attention_size(active_config), rope_max_len)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ensemble(key):
        init_key_1, _ = jax.random.split(key, num=2)
        model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(active_config, init_key_1)
        return model, state

    audio_to_midi_ensemble, model_states = make_ensemble(model_init_keys)
    audio_to_midi_ensemble = change_fp_precision(audio_to_midi_ensemble, dtype=MODEL_DTYPE)
    print(audio_to_midi_ensemble)

    persisted_sidecar = load_checkpoint_sidecar(checkpoint_path) if existing_step is not None else {
        "eval_save_steps": [],
        "schedule_counts": {},
    }
    effective_eval_save_steps = tuple(
        sorted(set(persisted_sidecar["eval_save_steps"]) | set(args.eval_save_steps))
    )
    if effective_eval_save_steps:
        save_checkpoint_sidecar(checkpoint_path, eval_save_steps=effective_eval_save_steps)

    checkpoint_options = build_checkpoint_manager_options(
        checkpoint_every=checkpoint_every,
        max_checkpoints_to_keep=checkpoints_to_keep,
        eval_save_steps=effective_eval_save_steps,
    )
    checkpoint_item_names = (
        ('params', 'state', 'ema_params', 'ema_state')
        if args.ema_decay > 0.0
        else ('params', 'state')
    )
    checkpoint_manager = create_training_checkpoint_manager(
        checkpoint_path,
        active_config=active_config,
        options=checkpoint_options,
        item_names=checkpoint_item_names,
        existing_step=existing_step,
    )

    # Unify replicated and batch shardings on a single Mesh so XLA/cuDNN sees one mesh program-wide.
    device_mesh = mesh_utils.create_device_mesh((num_devices,))
    _batch_mesh, replicate_everywhere, _batch_sharding = create_training_shardings(device_mesh)

    sample_rate = AudioToMidiDatasetLoader.SAMPLE_RATE
    audio_duration = MODEL_AUDIO_LENGTH
    num_model_output_frames = compute_model_output_frames(1, sample_rate, audio_duration, audio_to_midi_ensemble, model_states, rope_freqs)
    print(f"Model output frames: {num_model_output_frames}")

    # Load latest model
    step_to_restore = checkpoint_manager.latest_step()
    ema_params_ensemble = None
    ema_step_ensemble = None
    if step_to_restore is not None:
        current_metadata = get_model_metadata(active_config)
        saved_metadata = getattr(checkpoint_manager.metadata(), "custom_metadata", checkpoint_manager.metadata())
        if current_metadata != {
            **(saved_metadata or {}), "model": resolve_checkpoint_model_config(saved_metadata)
        }:
            print(f"WARNING: The loaded model has metadata {saved_metadata}")
            print(f"Current configuration is {current_metadata}")

        print(f"Restoring saved model at step {step_to_restore}")
        (
            audio_to_midi_ensemble,
            model_states,
            ema_params_ensemble,
            ema_step_ensemble,
        ) = restore_training_checkpoint(
            checkpoint_manager,
            checkpoint_path,
            step_to_restore,
            audio_to_midi_ensemble,
            model_states,
            replicate_everywhere,
            ema_decay=args.ema_decay,
        )
    else:
        num_frames_scalar = int(np.asarray(num_model_output_frames).reshape(-1)[0])
        estimated_prior = estimate_prior_from_dataset(
            dataset_dir,
            num_frames_scalar,
            max_samples=DEFAULT_PRIOR_SAMPLE_COUNT,
            fallback=model_config.get("output_frame_prior", DEFAULT_FRAME_PRIOR),
            apply_sustain=args.maestro_apply_sustain,
        )
        print(f"Initializing output bias from class prior pi={estimated_prior:.5f} (b0={prior_to_bias(estimated_prior):.3f})")
        audio_to_midi_ensemble = apply_output_prior_bias(audio_to_midi_ensemble, estimated_prior)
        if args.ema_decay > 0.0:
            ema_params_ensemble = init_ema_params(audio_to_midi_ensemble)
            ema_step_ensemble = jnp.zeros((_ensemble_size_from_tree(audio_to_midi_ensemble),), dtype=jnp.int32)

    rope_freqs = _place_replicated(rope_freqs, replicate_everywhere)
    audio_to_midi_ensemble = _place_replicated(audio_to_midi_ensemble, replicate_everywhere)
    model_states = _place_replicated(model_states, replicate_everywhere)
    if ema_params_ensemble is not None:
        ema_params_ensemble = _place_replicated(ema_params_ensemble, replicate_everywhere)
    if ema_step_ensemble is not None:
        ema_step_ensemble = _place_replicated(ema_step_ensemble, replicate_everywhere)

    print("Setting up optimizers...")
    tx, base_learning_rate_schedule = setup_optimizers(
        base_learning_rate,
        weight_decay,
        warmup_steps,
        num_steps,
        lr_min_ratio=float(args.lr_min_ratio),
        optimizer=args.optimizer,
        lr_schedule=args.lr_schedule,
        lr_decay_steps=args.lr_decay_steps,
        normuon_beta2=float(args.normuon_beta2),
    )
    single_member_params = jax.tree_util.tree_map(
        lambda x: x[0], eqx.filter(audio_to_midi_ensemble, eqx.is_inexact_array)
    )
    if args.optimizer in MUON_FAMILY_OPTIMIZERS:
        muon_params, adamw_params = summarize_muon_param_routing(single_member_params)
        total_params = max(1, muon_params + adamw_params)
        beta2_desc = f", beta2={args.normuon_beta2}" if args.optimizer == "normuon" else ""
        print(
            f"Optimizer: {args.optimizer} ({100.0 * muon_params / total_params:.1f}% Muon @ "
            f"{base_learning_rate * DEFAULT_MUON_LR_MULTIPLIER:.2e} / "
            f"{100.0 * adamw_params / total_params:.1f}% AdamW @ {base_learning_rate:.2e}; "
            f"{muon_params:,} Muon / {adamw_params:,} AdamW params{beta2_desc})"
        )
    else:
        total_params = sum(
            int(x.size) for x in jax.tree_util.tree_leaves(single_member_params)
        )
        print(f"Optimizer: adamw ({total_params:,} params)")

    adam_learning_rate_schedule = (
        create_learning_rate_schedule(
            base_learning_rate,
            warmup_steps,
            max(1, num_steps - warmup_steps),
            lr_min_ratio=float(args.lr_min_ratio),
            lr_schedule=args.lr_schedule,
            num_steps=num_steps,
            lr_decay_steps=args.lr_decay_steps,
        )
        if args.optimizer in MUON_FAMILY_OPTIMIZERS
        else None
    )

    @eqx.filter_vmap
    def make_opt_states(model):
        # The filtering is necessary to have the opt-state flattening working
        return tx.init(eqx.filter(model, eqx.is_inexact_array))
    opt_state_ensemble = make_opt_states(audio_to_midi_ensemble)
    if step_to_restore is not None:
        ensemble_size_restored = _ensemble_size_from_tree(audio_to_midi_ensemble)
        resume_counts = extract_checkpoint_schedule_counts(
            checkpoint_manager,
            step_to_restore,
            ensemble_size=ensemble_size_restored,
            sidecar=persisted_sidecar,
        )
        opt_state_ensemble = set_optimizer_schedule_count(opt_state_ensemble, resume_counts)
        print(
            f"Note: optimizer momentum state is reinitialized on checkpoint resume (step {step_to_restore}); "
            f"LR schedule resumes at update count {resume_counts}."
        )
    opt_state_ensemble = _place_replicated(opt_state_ensemble, replicate_everywhere)
    training_key = _place_replicated(training_key, replicate_everywhere)

    print("Setting up dataset loader...")
    mono_downmix_before_resample = should_mono_downmix_before_resample(
        active_config,
        transform_settings,
        augment_maestro=args.maestro_augment,
    )
    include_finger_release = bool(active_config.get("finger_release_head", False))
    if args.maestro_dir is not None:
        bouncer_dir = dataset_dir if args.maestro_ratio < 1.0 else None
        dataset_loader = create_mixed_dataset_loader(
            bouncer_dir=bouncer_dir,
            maestro_dir=args.maestro_dir,
            batch_size=batch_size,
            num_workers=dataset_num_workers,
            num_epochs=100000,
            maestro_ratio=args.maestro_ratio,
            sample_rate=sample_rate,
            duration=audio_duration,
            output_divisions=num_model_output_frames,
            transform_settings=transform_settings,
            augment_maestro=args.maestro_augment,
            allow_stereo_augment_on_mono=False,
            seed=loader_seed,
            apply_sustain=args.maestro_apply_sustain,
            rms_cache_path=args.maestro_rms_cache,
            precompute_rms=args.precompute_maestro_rms,
            midi_cache_path=args.maestro_midi_cache,
            precompute_midi=args.precompute_maestro_midi,
            mono_downmix_before_resample=mono_downmix_before_resample,
            include_finger_release=include_finger_release,
        )
    else:
        dataset_loader = create_dataset_loader(
            dataset_dir=dataset_dir,
            batch_size=batch_size,
            num_workers=dataset_num_workers,
            num_epochs=100000,
            sample_rate=sample_rate,
            duration=audio_duration,
            output_divisions=num_model_output_frames,
            transform_settings=transform_settings,
            seed=loader_seed,
            apply_sustain=args.maestro_apply_sustain,
            include_finger_release=include_finger_release,
        )
    dataset_loader_iter = iter(dataset_loader)

    print(
        f"Starting training with stem_mono={active_config['stem_mono']}, "
        f"dual_axis_ffn_expansion={active_config['dual_axis_ffn_expansion']}, "
        f"dual_axis_single_ffn={active_config.get('dual_axis_single_ffn', False)}, "
        f"decoder_feedback_kernel_size={active_config.get('decoder_feedback_kernel_size', 0)}, "
        f"finger_release_head={include_finger_release}, "
        f"finger_release_refine={active_config.get('finger_release_refine', False)} "
        f"(dim={active_config.get('finger_release_refine_dim', 16)}, "
        f"k={active_config.get('finger_release_refine_kernel_size', 7)}), "
        f"loss weights: {loss_weights}, "
        f"loss_options={loss_options}, "
        f"lr_schedule={args.lr_schedule}, lr_decay_steps={args.lr_decay_steps}, "
        f"label_smoothing={transform_settings.label_smoothing_alpha}, lr_min_ratio={args.lr_min_ratio}, "
        f"seed={loader_seed}, aug_seed={aug_seed}, "
        f"max_checkpoints_to_keep={checkpoints_to_keep}, eval_save_steps={effective_eval_save_steps}, "
        f"channel_switch_probability={transform_settings.channel_switch_probability}, "
        f"mono_fold_probability={transform_settings.mono_fold_probability}, "
        f"phone_mic_probability={transform_settings.phone_mic_probability}, rir_dir={transform_settings.rir_dir}, "
        f"optimizer={args.optimizer}"
        + (f" (beta2={args.normuon_beta2})" if args.optimizer == "normuon" else "")
        + ", "
        f"ema_decay={args.ema_decay}, "
        f"apply_sustain={args.maestro_apply_sustain}, minibatch_size={minibatch_size}, "
        f"remat_transformer={resolved_remat_mode}, "
        f"attention_impl={args.attention_impl}, "
        f"freq_attention_impl={getattr(args, 'freq_attention_impl', 'auto')}, "
        f"mono_downmix_before_resample={mono_downmix_before_resample}"
    )
    audio_to_midi_ensemble, model_states, opt_state = train(
        summary_writer,
        audio_to_midi_ensemble,
        model_states,
        tx,
        dataset_loader_iter,
        opt_state_ensemble,
        checkpoint_manager,
        learning_rate_schedule=base_learning_rate_schedule,
        device_mesh=device_mesh,
        rope_freqs=rope_freqs,
        num_model_output_frames=num_model_output_frames, # TODO: Consider getting rid of this
        testset_dirs=testset_dirs,
        num_steps=num_steps,
        print_every=args.print_every,
        key=training_key,
        testset_loss_every=args.testset_loss_every,
        minibatch_size=minibatch_size,
        loss_weights=loss_weights,
        ema_decay=args.ema_decay,
        ema_params_ensemble=ema_params_ensemble,
        ema_step_ensemble=ema_step_ensemble,
        apply_sustain=args.maestro_apply_sustain,
        remat_transformer=resolved_remat_mode,
        attention_implementation=str(args.attention_impl),
        freq_attention_implementation=str(getattr(args, "freq_attention_impl", "auto")),
        loss_options=loss_options,
        adam_learning_rate_schedule=adam_learning_rate_schedule,
    )

    checkpoint_manager.wait_until_finished()


if __name__ == "__main__":
    os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '.9')
    os.environ.setdefault(
        'XLA_FLAGS',
        (
            '--xla_gpu_enable_triton_gemm=true '
            '--xla_gpu_enable_latency_hiding_scheduler=true '
            '--xla_gpu_enable_highest_priority_async_stream=true '
            '--xla_gpu_all_reduce_combine_threshold_bytes=51200 '
        ),
    )

    # os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    jax.threefry_partitionable(True)
    jax.default_matmul_precision("BF16_BF16_BF16")

    # with jax.profiler.trace("/tmp/jax-trace"):
    main()
