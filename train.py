from functools import partial, lru_cache
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Sequence
import argparse
import inspect
import math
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
from labels import FRAME_SLICE, LEGACY_PACKED_TARGET_DIM, PACKED_HEAD_DIM, PACKED_TARGET_DIM
from losses import (
    DEFAULT_FRAME_PRIOR,
    DEFAULT_LOSS_OPTIONS,
    DEFAULT_LOSS_WEIGHTS,
    DEFAULT_VELOCITY_MASK_MODE,
    LOSS_HEAD_NAMES,
    LossOptions,
    VALID_VELOCITY_MASK_MODES,
    compute_factored_loss_breakdown,
    compute_transcription_loss,
    estimate_class_prior,
    prior_to_bias,
    validate_loss_options,
    validate_loss_weights,
    validate_velocity_mask_mode,
)
from model import (
    BatchedSelfAttention,
    DUAL_AXIS_COMPATIBLE_STEMS,
    OutputSequenceGenerator,
    SelfAttention,
    VALID_ATTENTION_IMPLEMENTATIONS,
    VALID_BACKBONES,
    get_model_metadata,
    model_config,
    resolve_config_attention_size,
    resolve_training_attention_implementation,
    validate_model_config,
)
from stems import DEFAULT_DFT_LR_SCALE, VALID_STEMS, is_dft_frontend_path
from infer import (
    change_fp_precision,
    checkpoint_has_item,
    detailed_event_loss,
    get_model_attention_size,
    infer_checkpoint_ensemble_size,
    make_sharded_restore_target,
    resolve_checkpoint_model_config,
)
from grain_loader import TransformSettings, AudioToMidiSource, create_dataset_loader
from maestro_dataset import create_mixed_dataset_loader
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

VALID_AUG_PRESETS = ("mild", "clean", "legacy")
DEFAULT_AUG_PRESET = "mild"
DEFAULT_BATCH_SIZE = 64
DEFAULT_LR_MIN_RATIO = 0.05
DEFAULT_EMA_DECAY = 0.999


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class StepAccumulators:
    """Device-resident training step accumulators updated inside JIT (zero per-step syncs)."""

    loss_sum: Array                   # (E,) float32
    head_loss_sums: Dict[str, Array]  # {head: (E,) float32}
    loss_counts: Array                # (E,) int32
    valid_step_count: Array           # () int32
    all_invalid_skip_count: Array     # () int32
    partial_skip_count: Array         # () int32
    last_step_valid: Array            # (E,) bool
    last_step_loss: Array             # (E,) float32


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
        loss_counts=jnp.zeros((e,), dtype=jnp.int32),
        valid_step_count=jnp.zeros((), dtype=jnp.int32),
        all_invalid_skip_count=jnp.zeros((), dtype=jnp.int32),
        partial_skip_count=jnp.zeros((), dtype=jnp.int32),
        last_step_valid=jnp.zeros((e,), dtype=jnp.bool_),
        last_step_loss=jnp.zeros((e,), dtype=jnp.float32),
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
    if isinstance(ema_decay, bool):
        raise ValueError(f"ema_decay must be a float in [0.0, 1.0), got bool {ema_decay!r}")
    val = float(ema_decay)
    if not math.isfinite(val) or not (0.0 <= val < 1.0):
        raise ValueError(f"ema_decay must be finite and in [0.0, 1.0), got {ema_decay}")
    return val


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
    conditioned_heads: bool,
    backbone: Optional[str] = None,
    dual_axis_dim: Optional[int] = None,
    dual_axis_heads: Optional[int] = None,
    num_dual_axis_layers: Optional[int] = None,
    explicit_args: Sequence[str] | set[str] = (),
) -> tuple[dict, int | None]:
    """Resolve the model config before constructing the model, honoring any existing checkpoint.

    If ``checkpoint_path`` already contains a saved checkpoint, its saved model metadata
    (with legacy defaults ``stem="raw"``, ``backbone="transformer"``, and
    ``conditioned_heads=False`` when absent) is resolved first so legacy checkpoints
    instantiate a compatible architecture cleanly. If the caller explicitly passed a
    conflicting CLI flag, raises ``ValueError`` with a clear explanation.
    """
    explicit = set(explicit_args)
    resolved_backbone = model_config["backbone"] if backbone is None else str(backbone)
    resolved_da_dim = model_config["dual_axis_dim"] if dual_axis_dim is None else int(dual_axis_dim)
    resolved_da_heads = model_config["dual_axis_heads"] if dual_axis_heads is None else int(dual_axis_heads)
    resolved_da_layers = (
        model_config["num_dual_axis_layers"]
        if num_dual_axis_layers is None
        else int(num_dual_axis_layers)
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
        active_config["conditioned_heads"] = bool(conditioned_heads)
        active_config["dual_axis_dim"] = resolved_da_dim
        active_config["dual_axis_heads"] = resolved_da_heads
        active_config["num_dual_axis_layers"] = resolved_da_layers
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
    if "conditioned_heads" in explicit and bool(conditioned_heads) != bool(resolved["conditioned_heads"]):
        raise ValueError(
            f"Cannot resume checkpoint at {ckpt_dir} (step {step_to_restore}) with "
            f"conditioned_heads={bool(conditioned_heads)}: checkpoint was saved with "
            f"conditioned_heads={bool(resolved['conditioned_heads'])}."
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

    has_ema_params = use_ema and checkpoint_has_item(checkpoint_path, step_to_restore, "ema_params")
    has_ema_state = has_ema_params and checkpoint_has_item(checkpoint_path, step_to_restore, "ema_state")

    restore_args = {
        "params": ocp.args.StandardRestore(filtered_model_restore),
        "state": ocp.args.StandardRestore(model_states_restore),
    }
    if has_ema_params:
        ema_target = init_ema_params(filtered_model)
        restore_args["ema_params"] = ocp.args.StandardRestore(
            make_sharded_restore_target(ema_target, sharding)
        )
    if has_ema_state:
        restore_args["ema_state"] = ocp.args.JsonRestore()

    restored_map = checkpoint_manager.restore(
        step_to_restore,
        args=ocp.args.Composite(**restore_args),
    )
    restored_model = eqx.combine(restored_map["params"], static_model)
    restored_states = restored_map["state"]

    if not use_ema:
        return restored_model, restored_states, None, None

    if has_ema_params:
        ema_params_ensemble = init_ema_params(restored_map["ema_params"])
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
    aug_preset: str = DEFAULT_AUG_PRESET,
    *,
    label_smoothing: Optional[float] = None,
    distractor_dir: Optional[Path | str] = None,
    distractor_probability: float = 0.0,
    distractor_negative_probability: float = 0.0,
) -> TransformSettings:
    """Build ``TransformSettings`` for the requested augmentation preset with optional overrides."""
    if aug_preset not in VALID_AUG_PRESETS:
        raise ValueError(f"aug_preset must be one of {VALID_AUG_PRESETS}, got {aug_preset!r}")

    if aug_preset == "clean":
        settings = TransformSettings(
            pan_probability=0.0,
            channel_switch_probability=0.0,
            random_erasing_probability=0.0,
            mixup_probability=0.0,
            gain_probability=0.0,
            noise_probability=0.0,
            label_smoothing_alpha=0.0,
            tuning_jitter_probability=0.0,
            reverb_probability=0.0,
            eq_probability=0.0,
        )
    elif aug_preset == "mild":
        settings = TransformSettings(
            pan_probability=0.15,
            channel_switch_probability=0.0,
            random_erasing_probability=0.0,
            mixup_probability=0.0,
            gain_probability=0.4,
            noise_probability=0.25,
            label_smoothing_alpha=0.0,
            tuning_jitter_probability=0.2,
            reverb_probability=0.2,
            eq_probability=0.25,
            gain_max_db=3.0,
            eq_max_db=3.0,
            reverb_min_wet=0.10,
            reverb_max_wet=0.35,
            reverb_max_rt60=0.60,
        )
    else:  # "legacy"
        settings = TransformSettings(
            pan_probability=0.8,
            channel_switch_probability=0.5,
            random_erasing_probability=0.2,
            mixup_probability=0.6,
            gain_probability=0.8,
            noise_probability=0.8,
            label_smoothing_alpha=0.005,
            tuning_jitter_probability=0.5,
            reverb_probability=0.5,
            eq_probability=0.5,
            gain_max_db=6.0,
            eq_max_db=9.0,
            reverb_min_wet=0.15,
            reverb_max_wet=0.70,
            reverb_max_rt60=1.20,
        )

    if label_smoothing is not None:
        alpha = float(label_smoothing)
        if not math.isfinite(alpha) or not (0.0 <= alpha <= 0.25):
            raise ValueError(f"label_smoothing must be finite and in [0.0, 0.25], got {label_smoothing}")
        settings = replace(settings, label_smoothing_alpha=alpha)

    if (
        distractor_dir is not None
        or distractor_probability != 0.0
        or distractor_negative_probability != 0.0
    ):
        settings = replace(
            settings,
            distractor_dir=None if distractor_dir is None else str(distractor_dir),
            distractor_probability=float(distractor_probability),
            distractor_negative_probability=float(distractor_negative_probability),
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
    velocity_mask_mode: str = DEFAULT_VELOCITY_MASK_MODE,
    loss_options: Optional[LossOptions] = None,
    remat_transformer: bool = False,
    attention_implementation: Optional[str] = "auto",
):
    """Build a JIT-compiled `value_and_grad(has_aux=True)` training loss with static head weights.

    Returns `(total_loss, (new_state, head_losses_dict)), grads` where `head_losses_dict`
    contains the raw unweighted per-head losses (`onset`, `offset`, `frame`, `velocity`, `pedal`).
    """
    resolved_vel_mode = validate_velocity_mask_mode(velocity_mask_mode)
    is_custom_weights = loss_weights is not None
    resolved_weights = validate_loss_weights(loss_weights)
    resolved_loss_options = validate_loss_options(loss_options)
    use_remat = bool(remat_transformer)
    if (
        attention_implementation is not None
        and attention_implementation not in VALID_ATTENTION_IMPLEMENTATIONS
    ):
        raise ValueError(
            f"Unknown attention_implementation {attention_implementation!r}; "
            f"expected one of {VALID_ATTENTION_IMPLEMENTATIONS}"
        )
    attn_impl = attention_implementation
    # Keep weights as a static closure of Python floats so JAX JIT compiles without tracing them.
    static_weights = tuple((head, float(resolved_weights[head])) for head in LOSS_HEAD_NAMES)
    weights_dict = dict(static_weights)

    def _per_sample_loss_and_heads(logits, expected_output):
        is_factored = (
            (hasattr(logits, "onset") and hasattr(logits, "frame"))
            or (
                hasattr(logits, "shape")
                and len(logits.shape) > 0
                and logits.shape[-1] in (PACKED_HEAD_DIM, LEGACY_PACKED_TARGET_DIM, PACKED_TARGET_DIM)
            )
        )
        if is_factored:
            breakdown = compute_factored_loss_breakdown(
                logits,
                expected_output,
                weights=weights_dict,
                velocity_mask_mode=resolved_vel_mode,
                loss_options=resolved_loss_options,
            )
            head_losses = {
                "onset": breakdown.onset,
                "offset": breakdown.offset,
                "frame": breakdown.frame,
                "velocity": breakdown.velocity,
                "pedal": breakdown.pedal,
            }
            return breakdown.total, head_losses

        # Fallback for legacy non-factored test stubs returning a raw (T, C) tensor
        frame_weight = weights_dict["frame"]
        if is_custom_weights and float(np.float32(frame_weight)) <= 0.0:
            raise ValueError(
                "Legacy non-factored models only expose a frame head; "
                "custom loss_weights cannot set frame weight to 0.0."
            )
        bce = jnp.mean(
            optax.losses.sigmoid_binary_cross_entropy(
                logits.astype(jnp.float32),
                expected_output.astype(jnp.float32),
            )
        )
        zero = jnp.array(0.0, dtype=jnp.float32)
        head_losses = {
            "onset": zero,
            "offset": zero,
            "frame": bce,
            "velocity": zero,
            "pedal": zero,
        }
        return frame_weight * bce, head_losses

    @eqx.filter_jit(donate="all-except-first")
    @eqx.filter_value_and_grad(has_aux=True)
    def _compute_loss(model_back_precision, state, audio, rope_freqs, expected_outputs, key):
        batch_size = audio.shape[0]
        batched_keys = jax.random.split(key, num=batch_size)
        model_forward = change_fp_precision(model_back_precision, dtype=FORWARD_DTYPE)
        audio = audio.astype(dtype=FORWARD_DTYPE)
        if isinstance(model_forward, OutputSequenceGenerator):
            (logits, probs), state = jax.vmap(
                lambda a, s, rf, k: model_forward(
                    a,
                    s,
                    rf,
                    k,
                    True,
                    remat_transformer=use_remat,
                    attention_implementation=attn_impl,
                ),
                in_axes=(0, None, None, 0),
                out_axes=(0, None),
                axis_name="batch",
            )(audio, state, rope_freqs, batched_keys)
        else:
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
    frame_logits = find_shape_output_logits.frame if hasattr(find_shape_output_logits, "frame") else find_shape_output_logits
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
    velocity_mask_mode: str = DEFAULT_VELOCITY_MASK_MODE,
    apply_sustain: bool = True,
    attention_implementation: Optional[str] = None,
    loss_options: Optional[LossOptions] = None,
):
    resolved_loss_weights = None if loss_weights is None else validate_loss_weights(loss_weights)
    resolved_vel_mode = validate_velocity_mask_mode(velocity_mask_mode)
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
            velocity_mask_mode=resolved_vel_mode,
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
        packed_logits = logits.to_packed() if hasattr(logits, "to_packed") else logits
        packed_probs = probs.to_packed() if hasattr(probs, "to_packed") else probs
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
    velocity_mask_mode: str = DEFAULT_VELOCITY_MASK_MODE,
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
        velocity_mask_mode=velocity_mask_mode,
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
    velocity_mask_mode: str = DEFAULT_VELOCITY_MASK_MODE,
    ema_decay: float = 0.0,
    ema_params_ensemble=None,
    ema_step_ensemble=None,
    apply_sustain: bool = True,
    remat_transformer: bool = False,
    prefetch_size: int = 2,
    attention_implementation: str = "auto",
    loss_options: Optional[LossOptions] = None,
):
    start_time = time.time()
    if int(minibatch_size) < 1:
        raise ValueError(f"minibatch_size must be >= 1, got {minibatch_size}")
    minibatch_size = int(minibatch_size)
    resolved_loss_weights = validate_loss_weights(loss_weights)
    resolved_vel_mode = validate_velocity_mask_mode(velocity_mask_mode)
    resolved_loss_options = validate_loss_options(loss_options)
    ema_decay = validate_ema_decay(ema_decay)
    use_ema = ema_decay > 0.0
    resolved_attn_impl = resolve_training_attention_implementation(
        attention_implementation,
        FORWARD_DTYPE,
        get_model_attention_size(model_ensemble),
    )
    step_compute_loss = make_loss_fn(
        resolved_loss_weights if loss_weights is not None else None,
        velocity_mask_mode=resolved_vel_mode,
        loss_options=resolved_loss_options,
        remat_transformer=remat_transformer,
        attention_implementation=resolved_attn_impl,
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
            # Scan over mini-batches
            @partial(jax.checkpoint, policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable)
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

        params, static_model = eqx.partition(model, eqx.is_inexact_array)

        def apply_step(_):
            updates, next_opt_state = tx.update(grads, opt_state, params)
            next_params = eqx.apply_updates(params, updates)
            if use_ema:
                next_ema_params, next_ema_step = update_ema_params(
                    ema_params, next_params, ema_decay, ema_step
                )
            else:
                next_ema_params, next_ema_step = ema_params, ema_step
            return next_params, update_state, next_opt_state, next_ema_params, next_ema_step

        def skip_step(_):
            return params, state, opt_state, ema_params, ema_step

        update_params, update_state, update_opt_state, update_ema_params_tree, update_ema_step = jax.lax.cond(
            grads_valid, apply_step, skip_step, operand=None
        )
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
            )

            # Device-side accumulation & skip tracking (zero per-step host syncs!)
            valid_mask = grads_valid & jnp.isfinite(loss)
            any_valid = jnp.any(valid_mask)
            all_valid = jnp.all(valid_mask)
            is_all_invalid = ~any_valid
            is_partial_skip = any_valid & (~all_valid)

            next_acc = StepAccumulators(
                loss_sum=acc.loss_sum + jnp.where(valid_mask, loss, jnp.zeros_like(loss)),
                head_loss_sums=jax.tree_util.tree_map(
                    lambda a, b: a + jnp.where(valid_mask, b, jnp.zeros_like(b)),
                    acc.head_loss_sums,
                    head_losses,
                ),
                loss_counts=acc.loss_counts + valid_mask.astype(jnp.int32),
                valid_step_count=acc.valid_step_count + any_valid.astype(jnp.int32),
                all_invalid_skip_count=acc.all_invalid_skip_count + is_all_invalid.astype(jnp.int32),
                partial_skip_count=acc.partial_skip_count + is_partial_skip.astype(jnp.int32),
                last_step_valid=valid_mask,
                last_step_loss=loss,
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
                        velocity_mask_mode=resolved_vel_mode,
                        loss_options=resolved_loss_options,
                        remat_transformer=remat_transformer,
                        attention_implementation="xla",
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
                    )
                else:
                    raise
            step_compiled = True

            should_save = checkpoint_manager.should_save(step)
            should_print = step % print_every == 0 and step != 0
            should_eval = step % testset_loss_every == 0

            last_step_any_valid: Optional[bool] = None
            if should_save or should_eval:
                last_valid = np.asarray(accumulators.last_step_valid, dtype=bool).reshape(-1)
                last_step_any_valid = bool(np.any(last_valid))

            if should_save:
                if last_step_any_valid:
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
                    checkpoint_manager.save(
                        step,
                        args=ocp.args.Composite(**save_items),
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
                    learning_rate = learning_rate_schedule(step)
                    loss_counts_np = np.asarray(acc_host.loss_counts, dtype=np.int32)
                    denom = np.maximum(loss_counts_np, 1).astype(np.float32)
                    averaged_loss = np.asarray(acc_host.loss_sum, dtype=np.float32) / denom
                    has_valid = loss_counts_np > 0
                    best_member_idx = (
                        int(np.argmin(np.where(has_valid, averaged_loss, np.inf)))
                        if bool(np.any(has_valid))
                        else 0
                    )
                    averaged_head_losses = {
                        name: float(
                            (np.asarray(acc_host.head_loss_sums[name], dtype=np.float32) / denom)[
                                best_member_idx
                            ]
                        )
                        for name in LOSS_HEAD_NAMES
                    }

                    print(
                        f"Step {step}/{num_steps}, Loss: {averaged_loss}, LR = {learning_rate} | "
                        f"onset={averaged_head_losses['onset']:.4f}, "
                        f"offset={averaged_head_losses['offset']:.4f}, "
                        f"frame={averaged_head_losses['frame']:.4f}, "
                        f"vel={averaged_head_losses['velocity']:.4f}, "
                        f"pedal={averaged_head_losses['pedal']:.4f}"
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
                    logger.log_train_step(step, train_loss, float(learning_rate))
                    logger.log_head_losses(step, averaged_head_losses)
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
                        velocity_mask_mode=resolved_vel_mode,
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

def create_learning_rate_schedule(
    base_learning_rate: float,
    warmup_steps: int,
    cosine_decay_steps: int,
    lr_min_ratio: float = DEFAULT_LR_MIN_RATIO,
):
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


def init_model(model, key: jax.random.PRNGKey):
    head_weight_std = 0.2
    cnn_weight_std = 0.2
    cnn_bias_std = 0.01

    def flatten(lst):
        return [item for sublist in lst for item in sublist]
    
    head_weight_key, head_bias_key, cnn_weight_key, cnn_bias_key = jax.random.split(key, num=4)

    def extract_field(objs, field: str):
        res = []
        for obj in objs:
            if hasattr(obj, field):
                value = getattr(obj, field)
                if value is not None:
                    res.append(value)
        return res

    # Initialize head weights
    def is_self_attention(node):
        return isinstance(node, (SelfAttention, BatchedSelfAttention))
    get_head_weights = lambda m: flatten([
        extract_field([x.query_proj, x.key_proj, x.value_proj, x.output_proj], "weight")
        for x in jax.tree_util.tree_leaves(m, is_leaf=is_self_attention) if is_self_attention(x)
    ])
    head_weights = get_head_weights(model)
    new_head_weights = [
        jax.random.normal(subkey, weight.shape) * head_weight_std
        for weight, subkey in zip(head_weights, jax.random.split(head_weight_key, len(head_weights)))
    ]
    model = eqx.tree_at(get_head_weights, model, new_head_weights)

    # Initialize head biases
    get_head_biases = lambda m: flatten([
        extract_field([x.query_proj, x.key_proj, x.value_proj, x.output_proj], "bias")
        for x in jax.tree_util.tree_leaves(m, is_leaf=is_self_attention) if is_self_attention(x)
    ])
    head_biases = get_head_biases(model)
    new_head_biases = [
        jnp.zeros_like(bias)
        for bias in head_biases
    ]
    model = eqx.tree_at(get_head_biases, model, new_head_biases)

    # Initialize raw 1D CNN weights (only under `model.layers` so DFT front-end kernels are preserved)
    def is_conv_1d(node):
        return isinstance(node, eqx.nn.Conv1d)
    get_cnn_weights = lambda m: flatten([
        [x.weight]
        for x in jax.tree_util.tree_leaves(m.layers, is_leaf=is_conv_1d) if is_conv_1d(x)
    ])
    cnn_weights = get_cnn_weights(model)
    if cnn_weights:
        new_cnn_weights = [
            jax.random.normal(subkey, weight.shape) * cnn_weight_std
            for weight, subkey in zip(cnn_weights, jax.random.split(cnn_weight_key, len(cnn_weights)))
        ]
        model = eqx.tree_at(get_cnn_weights, model, new_cnn_weights)

    # Initialize raw 1D CNN biases
    get_cnn_biases = lambda m: flatten([
        [x.bias]
        for x in jax.tree_util.tree_leaves(m.layers, is_leaf=is_conv_1d)
        if is_conv_1d(x) and x.bias is not None
    ])
    cnn_biases = get_cnn_biases(model)
    if cnn_biases:
        new_cnn_biases = [
            jax.random.normal(subkey, weight.shape) * cnn_bias_std
            for weight, subkey in zip(cnn_biases, jax.random.split(cnn_bias_key, len(cnn_biases)))
        ]
        model = eqx.tree_at(get_cnn_biases, model, new_cnn_biases)

    return model


def build_optimizer_label_fn(depths: Optional[list[int]] = None):
    """Build the optax.multi_transform label function for OutputSequenceGenerator PyTrees.

    Routes:
      - learnable DFT kernels & log-frequency projections -> `"dft_stem|0"`
      - raw 1D ConvNeXt stages (`model.layers`)           -> `"conv_layer|{depth}"`
      - 2D acoustic backbone, transformer, fusion, decoder -> `"default|0"`
    """
    stage_depths = model_config["depths"] if depths is None else depths

    def depth_extracting_label_fn(tree):
        def map_fn(path, value):
            if is_dft_frontend_path(path):
                return "dft_stem|0"
            if len(path) >= 4 and getattr(path[0], "name", None) == "layers":
                # We are inside our raw 1D ConvNeXt blocks
                conv_depth = path[1].idx
                layer_depth = path[3].idx

                # Compute the prefix sum, and add the current layer depth
                computed_depth = 0
                for i in range(conv_depth):
                    computed_depth += stage_depths[i]
                computed_depth += layer_depth

                return f"conv_layer|{computed_depth}"
            return "default|0"

        return jax.tree_util.tree_map_with_path(map_fn, tree)

    return depth_extracting_label_fn


def setup_optimizers(
    model,
    base_learning_rate: float,
    layer_lr_decay: float,
    weight_decay: float,
    warmup_steps: int,
    num_steps: int,
    dft_lr_scale: Optional[float] = None,
    lr_min_ratio: float = DEFAULT_LR_MIN_RATIO,
):
    if not math.isfinite(lr_min_ratio) or not (0.0 <= lr_min_ratio <= 1.0):
        raise ValueError(f"lr_min_ratio must be finite and in [0.0, 1.0], got {lr_min_ratio}")
    # Implement layer learning-rate decay and lower DFT front-end LR via optax.multi_transform
    stage_depths = (
        [max(len(stage.layers) - 1, 1) for stage in model.layers]
        if getattr(model, "layers", None)
        else model_config["depths"]
    )
    depth_extracting_label_fn = build_optimizer_label_fn(stage_depths)

    def max_depth(acc, value: str):
        layername, depth = value.split("|")
        depth = int(depth)

        if layername == "conv_layer":
            return max(acc[0], depth), acc[1]
        return acc

    max_conv_depth, _max_transformer_depth = jax.tree_util.tree_reduce(
        max_depth,
        depth_extracting_label_fn(model), (0, 0),
    )
    print(f"Max conv depth: {max_conv_depth}")

    # Standard Adam eps=1e-8 for all optimizer groups: mean-normalized BCE reduces gradient
    # magnitudes by ~T*C (~22,500x) compared to the old summed loss, so the previous eps=1e-3
    # would dominate sqrt(v) and shrink effective step sizes once grad-norm < 1.
    eps = 1e-8
    b1 = 0.9
    b2 = 0.999

    effective_dft_lr_scale = (
        float(getattr(model, "dft_lr_scale", DEFAULT_DFT_LR_SCALE))
        if dft_lr_scale is None
        else float(dft_lr_scale)
    )

    base_cnn_rate = base_learning_rate
    decay_steps = max(1, num_steps - warmup_steps)
    conv_lr_by_depth = {
        f"conv_layer|{depth}": optax.adamw(
            create_learning_rate_schedule(
                base_cnn_rate * (layer_lr_decay ** (max_conv_depth - depth)),
                warmup_steps,
                decay_steps,
                lr_min_ratio=lr_min_ratio,
            ),
            weight_decay=weight_decay, eps=eps, b1=b1, b2=b2,
        )
        for depth in range(max_conv_depth + 1)
    }
    dft_stem_tx = (
        optax.set_to_zero()
        if effective_dft_lr_scale <= 0.0
        else optax.adamw(
            create_learning_rate_schedule(
                base_learning_rate * effective_dft_lr_scale,
                warmup_steps,
                decay_steps,
                lr_min_ratio=lr_min_ratio,
            ),
            weight_decay=weight_decay, eps=eps, b1=b1, b2=b2,
        )
    )
    dft_lr = {"dft_stem|0": dft_stem_tx}
    default_lr = {
        "default|0": optax.adamw(
            create_learning_rate_schedule(
                base_learning_rate,
                warmup_steps,
                decay_steps,
                lr_min_ratio=lr_min_ratio,
            ),
            weight_decay=weight_decay, eps=eps, b1=b1, b2=b2,
        )
    }
    optimizers_by_depth = conv_lr_by_depth | dft_lr | default_lr
    tx = optax.multi_transform({
        depth: optimizer
        for depth, optimizer in optimizers_by_depth.items()
    }, depth_extracting_label_fn)
    # Clip the raw gradients *before* the optimizer. Clipping after AdamW would clip the
    # (tiny, lr-scaled) updates, which never reach norm 1.0, so it was a no-op.
    tx = optax.chain(optax.clip_by_global_norm(1.0), tx)

    base_lr_schedule = create_learning_rate_schedule(
        base_learning_rate, warmup_steps, decay_steps, lr_min_ratio=lr_min_ratio
    )
    return tx, base_lr_schedule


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
        frame_targets = (
            midi_events[..., FRAME_SLICE]
            if midi_events.shape[-1] >= PACKED_HEAD_DIM
            else midi_events
        )
        return estimate_class_prior(frame_targets)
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
    stem = str(active_config.get("stem", "dft"))
    if stem in ("raw", "hybrid"):
        return False
    if not bool(active_config.get("stem_mono", True)):
        return False
    return (not augment_maestro) or (transform_settings is None)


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
        "--allow-stereo-augment-on-mono",
        action="store_true",
        help="Allow pan and channel-switch augmentations on mono-duplicated MAESTRO audio (default: disabled).",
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
        help=(
            f"Microbatch size per gradient accumulation step (default: {DEFAULT_BATCH_SIZE}, "
            f"matching full batch size to bypass the lax.scan loop). Must divide {DEFAULT_BATCH_SIZE}."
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
        "--attention-impl",
        choices=VALID_ATTENTION_IMPLEMENTATIONS,
        default="auto",
        help=(
            "Attention backend for Transformer layers: 'auto' (probe cuDNN FlashAttention on GPU BF16 "
            "with automatic XLA fallback), 'xla', or 'cudnn' (default: auto)."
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
        "--prior-sample-count",
        type=int,
        default=32,
        help="Number of training samples used to estimate output class prior at startup (0 uses fallback 0.04).",
    )
    parser.add_argument(
        "--stem",
        choices=VALID_STEMS,
        default=model_config["stem"],
        action=_TrackExplicitInt,
        help=f"Audio front-end stem architecture (default: {model_config['stem']}).",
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
        "--conditioned-heads",
        action=_TrackExplicitBooleanOptionalAction,
        default=bool(model_config["conditioned_heads"]),
        help=(
            "Enable ANE-friendly onset/pedal-conditioned frame, offset, and velocity decoder heads "
            "(default: enabled; pass --no-conditioned-heads for independent linear heads)."
        ),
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
        default=DEFAULT_LOSS_WEIGHTS["onset"],
        help=f"Loss weight for the onset head (default: {DEFAULT_LOSS_WEIGHTS['onset']}).",
    )
    parser.add_argument(
        "--offset-weight",
        type=float,
        default=DEFAULT_LOSS_WEIGHTS["offset"],
        help=f"Loss weight for the offset head (default: {DEFAULT_LOSS_WEIGHTS['offset']}).",
    )
    parser.add_argument(
        "--frame-weight",
        type=float,
        default=DEFAULT_LOSS_WEIGHTS["frame"],
        help=f"Loss weight for the frame head (default: {DEFAULT_LOSS_WEIGHTS['frame']}).",
    )
    parser.add_argument(
        "--velocity-weight",
        type=float,
        default=DEFAULT_LOSS_WEIGHTS["velocity"],
        help=f"Loss weight for the velocity head (default: {DEFAULT_LOSS_WEIGHTS['velocity']}).",
    )
    parser.add_argument(
        "--pedal-weight",
        type=float,
        default=DEFAULT_LOSS_WEIGHTS["pedal"],
        help=f"Loss weight for the pedal head (default: {DEFAULT_LOSS_WEIGHTS['pedal']}).",
    )
    parser.add_argument(
        "--velocity-corr-weight",
        type=float,
        default=DEFAULT_LOSS_OPTIONS.velocity_corr_weight,
        help=(
            "Weight for within-window Pearson velocity correlation loss >= 0.0 "
            f"(default: {DEFAULT_LOSS_OPTIONS.velocity_corr_weight}; recommended: 0.02)."
        ),
    )
    parser.add_argument(
        "--held-key-onset-weight",
        type=float,
        default=DEFAULT_LOSS_OPTIONS.held_key_onset_weight,
        help=(
            "Onset BCE negative weight > 0.0 while a key is already sustaining "
            f"(default: {DEFAULT_LOSS_OPTIONS.held_key_onset_weight}; recommended: 2.5)."
        ),
    )
    parser.add_argument(
        "--soft-onset-boost",
        type=float,
        default=DEFAULT_LOSS_OPTIONS.soft_onset_boost,
        help=(
            "Per-attack onset BCE positive boost in [0.0, 1e6] for soft (pp, velocity < 0.5) "
            "note attacks on explicit velocity_mask frames (legacy 355/356 targets fall back to a "
            f"frame/onset heuristic) (default: {DEFAULT_LOSS_OPTIONS.soft_onset_boost}; recommended: 1.0)."
        ),
    )
    parser.add_argument(
        "--pedal-edge-weight",
        type=float,
        default=DEFAULT_LOSS_OPTIONS.pedal_edge_weight,
        help=(
            "Channel weight > 0.0 for pedal onset/offset edges relative to pedal frame "
            f"(default: {DEFAULT_LOSS_OPTIONS.pedal_edge_weight}; recommended: 2.0)."
        ),
    )
    parser.add_argument(
        "--velocity-mask-mode",
        choices=VALID_VELOCITY_MASK_MODES,
        default=DEFAULT_VELOCITY_MASK_MODE,
        help=f"Velocity loss masking mode: 'attack' (attack frames only) or 'frame' (all active frames) (default: {DEFAULT_VELOCITY_MASK_MODE}).",
    )
    parser.add_argument(
        "--aug-preset",
        choices=VALID_AUG_PRESETS,
        default=DEFAULT_AUG_PRESET,
        help=f"Audio/label augmentation preset: 'mild', 'clean', or 'legacy' (default: {DEFAULT_AUG_PRESET}).",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=None,
        help="Optional override for label smoothing alpha in [0.0, 0.25] (default: use --aug-preset value).",
    )
    parser.add_argument(
        "--lr-min-ratio",
        type=float,
        default=DEFAULT_LR_MIN_RATIO,
        help=f"Minimum cosine decay learning-rate ratio in [0.0, 1.0] (default: {DEFAULT_LR_MIN_RATIO}).",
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
    return parser


def parse_args(
    argv: Optional[list[str]] = None,
    current_directory: Optional[Path] = None,
) -> argparse.Namespace:
    parser = build_arg_parser(current_directory)
    args = parser.parse_args(argv)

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
    if args.label_smoothing is not None:
        if not math.isfinite(args.label_smoothing) or not (0.0 <= args.label_smoothing <= 0.25):
            parser.error("--label-smoothing must be finite and in [0.0, 0.25]")
    if not math.isfinite(args.lr_min_ratio) or not (0.0 <= args.lr_min_ratio <= 1.0):
        parser.error("--lr-min-ratio must be finite and in [0.0, 1.0]")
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
    try:
        args.ema_decay = validate_ema_decay(args.ema_decay)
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
                pedal_edge_weight=args.pedal_edge_weight,
                label_smoothing_alpha=(
                    0.0 if args.label_smoothing is None else args.label_smoothing
                ),
            )
        )
    except ValueError as exc:
        parser.error(str(exc))

    explicit_args = getattr(args, "_explicit_args", set())

    if args.dual_axis_dim <= 0:
        parser.error("--dual-axis-dim must be > 0")
    if args.dual_axis_heads <= 0:
        parser.error("--dual-axis-heads must be > 0")
    if args.dual_axis_layers < 1:
        parser.error("--dual-axis-layers must be >= 1")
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
    if (
        "backbone" in explicit_args
        and "stem" in explicit_args
        and args.backbone == "dual-axis"
        and args.stem not in DUAL_AXIS_COMPATIBLE_STEMS
    ):
        parser.error(
            f"--backbone dual-axis requires --stem in {DUAL_AXIS_COMPATIBLE_STEMS}, got {args.stem!r}"
        )

    if "warmup_steps" in explicit_args:
        if args.warmup_steps > args.num_steps:
            parser.error("--warmup-steps must be <= --num-steps")
    elif args.warmup_steps > args.num_steps:
        args.warmup_steps = min(args.warmup_steps, max(0, args.num_steps - 1))

    return args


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
        conditioned_heads=bool(args.conditioned_heads),
        dual_axis_dim=int(args.dual_axis_dim),
        dual_axis_heads=int(args.dual_axis_heads),
        num_dual_axis_layers=int(args.dual_axis_layers),
        explicit_args=getattr(args, "_explicit_args", set()),
    )
    if existing_step is not None:
        print(
            f"Found existing checkpoint at {checkpoint_path} (step {existing_step}); "
            f"using resolved architecture stem={active_config['stem']}, "
            f"backbone={active_config['backbone']}, "
            f"conditioned_heads={active_config['conditioned_heads']}"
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
    minibatch_size = int(args.minibatch_size)
    if num_devices > 1 and minibatch_size % num_devices != 0:
        raise ValueError(
            f"--minibatch-size ({minibatch_size}) must be divisible by num_devices ({num_devices})"
        )
    num_steps = args.num_steps
    warmup_steps = args.warmup_steps
    base_learning_rate = 1 * 1e-4
    # Applied per conv *block* (39 blocks): 0.7 would scale the stem's LR by 0.7**38 ~ 1e-6,
    # effectively freezing the early CNN. kn/local-attention also uses 1.0.
    layer_lr_decay = 1.0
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

    transform_settings = build_transform_settings(
        args.aug_preset,
        label_smoothing=args.label_smoothing,
        distractor_dir=args.distractor_dir,
        distractor_probability=args.distractor_probability,
        distractor_negative_probability=args.distractor_negative_probability,
    )

    checkpoint_every = args.checkpoint_every
    checkpoints_to_keep = 3
    dataset_num_workers = args.num_workers

    main_key = jax.random.PRNGKey(1234)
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
            pedal_edge_weight=args.pedal_edge_weight,
            label_smoothing_alpha=float(transform_settings.label_smoothing_alpha),
        )
    )

    summary_writer = configure_tensorboard()
    h_params = {
        k: (str(v) if isinstance(v, (list, tuple)) or v is None else v)
        for k, v in active_config.items()
    }
    h_params["train/batch_size"] = batch_size
    h_params["train/minibatch_size"] = minibatch_size
    h_params["train/remat_transformer"] = bool(args.remat_transformer)
    h_params["train/attention_impl"] = str(args.attention_impl)
    h_params["train/total_steps"] = num_steps
    h_params["train/warmup_steps"] = warmup_steps
    h_params["train/velocity_mask_mode"] = args.velocity_mask_mode
    h_params["train/aug_preset"] = args.aug_preset
    h_params["train/label_smoothing"] = float(transform_settings.label_smoothing_alpha)
    h_params["train/lr_min_ratio"] = float(args.lr_min_ratio)
    h_params["train/distractor_probability"] = float(transform_settings.distractor_probability)
    h_params["train/distractor_negative_probability"] = float(
        transform_settings.distractor_negative_probability
    )
    h_params["train/distractor_dir"] = str(transform_settings.distractor_dir or "")
    h_params["train/ema_decay"] = float(args.ema_decay)
    h_params["train/apply_sustain"] = bool(args.maestro_apply_sustain)
    for head_name in LOSS_HEAD_NAMES:
        h_params[f"train/weight_{head_name}"] = float(loss_weights[head_name])
    h_params["train/velocity_corr_weight"] = float(loss_options.velocity_corr_weight)
    h_params["train/held_key_onset_weight"] = float(loss_options.held_key_onset_weight)
    h_params["train/soft_onset_boost"] = float(loss_options.soft_onset_boost)
    h_params["train/pedal_edge_weight"] = float(loss_options.pedal_edge_weight)
    summary_writer.add_hparams(h_params, {})

    sample_rate = AudioToMidiDatasetLoader.SAMPLE_RATE
    audio_duration = MODEL_AUDIO_LENGTH
    hop_length = int(active_config.get("dft_hop_length") or 320)
    rope_max_len = max(
        512,
        int(math.ceil(sample_rate * audio_duration / max(1, hop_length))) + 16,
    )
    rope_freqs = precompute_frequencies(resolve_config_attention_size(active_config), rope_max_len)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ensemble(key):
        init_key_1, init_key_2 = jax.random.split(key, num=2)
        model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(active_config, init_key_1)
        # model = init_model(model, key=init_key_2)
        return model, state

    audio_to_midi_ensemble, model_states = make_ensemble(model_init_keys)
    audio_to_midi_ensemble = change_fp_precision(audio_to_midi_ensemble, dtype=MODEL_DTYPE)
    print(audio_to_midi_ensemble)

    checkpoint_options = ocp.CheckpointManagerOptions(
        max_to_keep=checkpoints_to_keep,
        save_interval_steps=checkpoint_every,
        best_mode='max',
        # best_fn=score_by_checkpoint_metrics,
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
        if current_metadata != saved_metadata:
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
            max_samples=args.prior_sample_count,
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
        audio_to_midi_ensemble,
        base_learning_rate,
        layer_lr_decay,
        weight_decay,
        warmup_steps,
        num_steps,
        lr_min_ratio=args.lr_min_ratio,
    )

    @eqx.filter_vmap
    def make_opt_states(model):
        # The filtering is necessary to have the opt-state flattening working
        return tx.init(eqx.filter(model, eqx.is_inexact_array))
    opt_state_ensemble = _place_replicated(make_opt_states(audio_to_midi_ensemble), replicate_everywhere)
    training_key = _place_replicated(training_key, replicate_everywhere)

    print("Setting up dataset loader...")
    mono_downmix_before_resample = should_mono_downmix_before_resample(
        active_config,
        transform_settings,
        augment_maestro=args.maestro_augment,
    )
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
            allow_stereo_augment_on_mono=args.allow_stereo_augment_on_mono,
            apply_sustain=args.maestro_apply_sustain,
            rms_cache_path=args.maestro_rms_cache,
            precompute_rms=args.precompute_maestro_rms,
            midi_cache_path=args.maestro_midi_cache,
            precompute_midi=args.precompute_maestro_midi,
            mono_downmix_before_resample=mono_downmix_before_resample,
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
            apply_sustain=args.maestro_apply_sustain,
        )
    dataset_loader_iter = iter(dataset_loader)

    print(
        f"Starting training with loss weights: {loss_weights}, "
        f"loss_options={loss_options}, "
        f"velocity_mask_mode={args.velocity_mask_mode}, aug_preset={args.aug_preset}, "
        f"label_smoothing={transform_settings.label_smoothing_alpha}, lr_min_ratio={args.lr_min_ratio}, "
        f"ema_decay={args.ema_decay}, conditioned_heads={active_config['conditioned_heads']}, "
        f"apply_sustain={args.maestro_apply_sustain}, minibatch_size={minibatch_size}, "
        f"remat_transformer={bool(args.remat_transformer)}, "
        f"attention_impl={args.attention_impl}, "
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
        velocity_mask_mode=args.velocity_mask_mode,
        ema_decay=args.ema_decay,
        ema_params_ensemble=ema_params_ensemble,
        ema_step_ensemble=ema_step_ensemble,
        apply_sustain=args.maestro_apply_sustain,
        remat_transformer=bool(args.remat_transformer),
        attention_implementation=str(args.attention_impl),
        loss_options=loss_options,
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
