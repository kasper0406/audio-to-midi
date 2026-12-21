"""Unified Orbax checkpointing, metadata resolution, EMA state, and sidecar persistence."""

from __future__ import annotations

import json
import numbers
import os
import shutil
from pathlib import Path
from typing import Mapping, Optional, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from jax.sharding import NamedSharding
from jaxtyping import Array
from orbax.checkpoint.checkpoint_managers import preservation_policy as ocp_preservation_policy

from model import get_model_metadata, model_config, validate_model_config
from optim_utils import set_optimizer_schedule_count

DEFAULT_MAX_CHECKPOINTS_TO_KEEP = 5
DEFAULT_EMA_DECAY = 0.999
_CHECKPOINT_SIDECAR_NAME = "train_checkpoint_state.json"


def make_sharded_restore_target(tree, sharding: NamedSharding):
    """Build an abstract ShapeDtypeStruct PyTree with explicit target sharding for Orbax restore."""
    def to_sharded_struct(leaf):
        abstract = ocp.utils.to_shape_dtype_struct(leaf)
        if isinstance(abstract, jax.ShapeDtypeStruct):
            return abstract.update(sharding=sharding)
        return abstract

    return jax.tree_util.tree_map(to_sharded_struct, tree)


def checkpoint_has_item(checkpoint_path: Path, step: int, item_name: str) -> bool:
    """Return True if the Orbax checkpoint at ``step`` contains ``item_name``."""
    step_dir = Path(checkpoint_path) / str(step)
    meta_file = step_dir / "_CHECKPOINT_METADATA"
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            item_handlers = meta.get("item_handlers")
            if isinstance(item_handlers, dict):
                return item_name in item_handlers
        except Exception:
            pass
    return (step_dir / item_name).exists()


def infer_checkpoint_ensemble_size(
    checkpoint_path: Path,
    step: int,
    item_name: str = "params",
) -> int:
    """Infer the leading ensemble dimension from an Orbax checkpoint's saved parameter metadata."""
    step_dir = Path(checkpoint_path) / str(step)
    candidate_items = [item_name]
    if item_name != "params":
        candidate_items.append("params")

    handler = ocp.StandardCheckpointHandler()
    for name in candidate_items:
        item_dir = step_dir / name
        if not item_dir.exists():
            continue
        try:
            tree_meta = handler.metadata(item_dir)
            tree = getattr(tree_meta, "tree", tree_meta)
            for leaf in jax.tree_util.tree_leaves(tree):
                shape = getattr(leaf, "shape", None)
                if shape is not None and len(shape) >= 1:
                    size = int(shape[0])
                    if size >= 1:
                        return size
        except Exception:
            continue
    return 1


def resolve_checkpoint_model_config(ckpt_metadata) -> dict:
    """Read and validate the model architecture config from checkpoint metadata.

    Supports ``v0.5.0+`` checkpoints (``stem='dft-harmonic'``, ``backbone='dual-axis'``,
    ``dual_axis_version=2``) and raises a clear ``ValueError`` if a pre-``v0.5.0``
    checkpoint is passed.
    """
    metadata = getattr(ckpt_metadata, "custom_metadata", ckpt_metadata) or {}
    saved = metadata.get("model", {})
    if "dims" in saved and "stem" not in saved:
        raise ValueError(
            "Unsupported legacy pre-v0.5.0 raw-conv checkpoint ('dims' metadata): "
            "v0.5.0+ checkpoints require stem='dft-harmonic' and backbone='dual-axis'."
        )
    saved_stem = saved.get("stem")
    if saved_stem in ("dft", "dft-multires"):
        raise ValueError(
            f"Unsupported legacy pre-v0.5.0 checkpoint with stem={saved_stem!r}: "
            "only stem='dft-harmonic' is supported (v0.5.0+)."
        )
    saved_backbone = saved.get("backbone")
    if saved_backbone == "transformer":
        raise ValueError(
            "Unsupported legacy pre-v0.5.0 checkpoint with backbone='transformer': "
            "only backbone='dual-axis' is supported (v0.5.0+)."
        )
    saved_version = saved.get("dual_axis_version")
    if saved_version is not None and int(saved_version) == 1:
        raise ValueError(
            "Unsupported legacy pre-v0.5.0 checkpoint with dual_axis_version=1: "
            "v0.5.0+ checkpoints require dual_axis_version=2."
        )
    return {**model_config, **{key: saved[key] for key in model_config.keys() & saved.keys()}}


def restore_model_parameters(item_path: Path, target):
    """Match saved array paths and shapes, ignoring Orbax's empty module entries."""
    arrays = ocp.tree.serialize_tree(target)
    target_shapes = {key: value.shape for key, value in ocp.tree.to_flat_dict(arrays).items()}
    handler = ocp.PyTreeCheckpointHandler()
    try:
        saved = handler.metadata(item_path).tree
        saved_shapes = {key: value.shape for key, value in ocp.tree.to_flat_dict(saved).items()}
        if saved_shapes != target_shapes:
            missing = target_shapes.keys() - saved_shapes.keys()
            extra = saved_shapes.keys() - target_shapes.keys()
            wrong_shape = {
                key: (saved_shapes[key], target_shapes[key])
                for key in target_shapes.keys() & saved_shapes.keys()
                if saved_shapes[key] != target_shapes[key]
            }
            raise ValueError(
                f"Checkpoint parameter mismatch in {item_path}: "
                f"missing={sorted(missing)}, extra={sorted(extra)}, shapes={wrong_shape}"
            )
        restored = handler.restore(
            item_path,
            args=ocp.args.PyTreeRestore(
                item=arrays,
                restore_args=ocp.checkpoint_utils.construct_restore_args(arrays),
                partial_restore=True,
            ),
        )
    finally:
        handler.close()
    return ocp.tree.deserialize_tree(restored, target)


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


def checkpoint_manager_supports_item(checkpoint_manager: object, item_name: str) -> bool:
    """Return True if ``checkpoint_manager`` can save ``item_name`` under ``Composite`` args.

    Orbax ``CompositeCheckpointHandler`` either:
    - restricts dynamic items to an explicit ``item_names`` whitelist (stored in non-empty
      ``_item_names_without_registered_handlers`` and/or explicit non-``metrics`` handler entries), or
    - allows unrestricted deferred dynamic registration when ``CheckpointManager`` was created
      without ``item_names``/``item_handlers`` (``_item_names_without_registered_handlers`` is empty
      and ``_handler_registry`` contains at most Orbax's built-in ``'metrics'`` handler).
    """
    chk = getattr(checkpoint_manager, "_checkpointer", None)
    handler = getattr(chk, "_handler", None)
    if handler is None:
        return True
    no_reg = getattr(handler, "_item_names_without_registered_handlers", None)
    if isinstance(no_reg, (set, frozenset, tuple, list)) and item_name in no_reg:
        return True
    deferred = getattr(handler, "_items_with_deferred_registration", None)
    if isinstance(deferred, (set, frozenset, tuple, list)) and item_name in deferred:
        return True
    handler_reg = getattr(handler, "_handler_registry", None)
    registered_non_metric_items: set[str] = set()
    if handler_reg is not None and hasattr(handler_reg, "get_all_entries"):
        try:
            for key in handler_reg.get_all_entries().keys():
                if isinstance(key, tuple) and len(key) >= 1 and isinstance(key[0], str):
                    if key[0] == item_name:
                        return True
                    if key[0] != "metrics":
                        registered_non_metric_items.add(key[0])
        except Exception:
            return True
    has_explicit_whitelist = bool(no_reg) or bool(registered_non_metric_items)
    if has_explicit_whitelist:
        return False
    return True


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
    resolved_items = list(item_names)
    if "params" in resolved_items and "opt_state" not in resolved_items:
        resolved_items.append("opt_state")
    return ocp.CheckpointManager(
        checkpoint_path,
        options=options,
        item_names=tuple(dict.fromkeys(resolved_items)),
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
        active_config["finger_release_head"] = resolved_finger_release
        active_config["decoder_feedback_kernel_size"] = resolved_fb_k
        active_config["finger_release_refine"] = resolved_fr_refine
        active_config["finger_release_refine_kernel_size"] = resolved_fr_refine_k
        active_config["finger_release_refine_dim"] = resolved_fr_refine_dim
        validate_model_config(active_config)
        return active_config, None

    resolved = resolve_checkpoint_model_config(ckpt_metadata)
    # Table-driven validation: (explicit_arg_key, cli_flag, config_key, requested_val, saved_val, is_float)
    resume_checks = (
        ("stem", "--stem", "stem", stem, resolved["stem"], False),
        ("backbone", "--backbone", "backbone", resolved_backbone, resolved["backbone"], False),
        ("stem_mono", "--stem-mono", "stem_mono", resolved_stem_mono, bool(resolved["stem_mono"]), False),
        ("dual_axis_dim", "--dual-axis-dim", "dual_axis_dim", resolved_da_dim, int(resolved["dual_axis_dim"]), False),
        ("dual_axis_heads", "--dual-axis-heads", "dual_axis_heads", resolved_da_heads, int(resolved["dual_axis_heads"]), False),
        ("dual_axis_layers", "--dual-axis-layers", "num_dual_axis_layers", resolved_da_layers, int(resolved["num_dual_axis_layers"]), False),
        ("dual_axis_ffn_expansion", "--dual-axis-ffn-expansion", "dual_axis_ffn_expansion", resolved_da_ffn_exp, float(resolved["dual_axis_ffn_expansion"]), True),
        ("finger_release_head", "--finger-release-head", "finger_release_head", resolved_finger_release, bool(resolved.get("finger_release_head", False)), False),
        ("decoder_feedback_kernel_size", "--decoder-feedback-kernel-size", "decoder_feedback_kernel_size", resolved_fb_k, int(resolved.get("decoder_feedback_kernel_size", model_config["decoder_feedback_kernel_size"])), False),
        ("finger_release_refine", "--finger-release-refine", "finger_release_refine", resolved_fr_refine, bool(resolved.get("finger_release_refine", False)), False),
        ("finger_release_refine_kernel_size", "--finger-release-refine-kernel-size", "finger_release_refine_kernel_size", resolved_fr_refine_k, int(resolved.get("finger_release_refine_kernel_size", model_config["finger_release_refine_kernel_size"])), False),
        ("finger_release_refine_dim", "--finger-release-refine-dim", "finger_release_refine_dim", resolved_fr_refine_dim, int(resolved.get("finger_release_refine_dim", model_config["finger_release_refine_dim"])), False),
    )
    for arg_key, flag, cfg_key, req_val, saved_val, is_float in resume_checks:
        if arg_key not in explicit:
            continue
        mismatch = abs(req_val - saved_val) > 1e-6 if is_float else req_val != saved_val
        if mismatch:
            req_str = repr(req_val) if isinstance(req_val, str) else str(req_val)
            saved_str = repr(saved_val) if isinstance(saved_val, str) else str(saved_val)
            raise ValueError(
                f"Cannot resume checkpoint at {ckpt_dir} (step {step_to_restore}) with "
                f"{flag}={req_str}: checkpoint was saved with {cfg_key}={saved_str}."
            )
    validate_model_config(resolved)
    return resolved, step_to_restore


def _place_tree_on_sharding(tree, sharding: Optional[NamedSharding]):
    if sharding is None:
        return tree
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


def _opt_state_array_signature(tree) -> dict[tuple[str, ...], tuple[tuple[int, ...], str]]:
    """Extract a canonical ``{key_path: (shape, dtype_name)}`` signature over all array leaves."""
    flat = ocp.tree.to_flat_dict(tree, keep_empty_nodes=True)
    sig: dict[tuple[str, ...], tuple[tuple[int, ...], str]] = {}
    for key, val in flat.items():
        shape = getattr(val, "shape", None)
        dtype = getattr(val, "dtype", None)
        if shape is not None and dtype is not None:
            sig[tuple(str(k) for k in key)] = (
                tuple(int(s) for s in shape),
                jnp.dtype(dtype).name,
            )
    return sig


def restore_optimizer_state(
    checkpoint_manager: Optional[ocp.CheckpointManager],
    checkpoint_path: Path,
    step_to_restore: int,
    opt_state_template,
    sharding: Optional[NamedSharding],
    *,
    fallback_schedule_counts: Optional[int | Sequence[int]] = None,
) -> tuple[object, bool]:
    """Restore ``opt_state`` from an Orbax checkpoint when present and compatible.

    Falls back gracefully to ``opt_state_template`` (with ``fallback_schedule_counts`` applied
    to ``ScaleByScheduleState.count`` so LR schedules still resume cleanly) and logs a clear
    warning whenever:
    - Resuming a legacy checkpoint saved without an ``opt_state`` item, or
    - Switching optimizers (e.g. ``muon`` -> ``normuon`` / ``adamw``) or PyTree/shape mismatch.

    Returns ``(resolved_opt_state, restored_from_checkpoint)``.
    """
    def _make_fallback(reason: str):
        sched_desc = (
            f" (resuming LR schedule at update count {list(fallback_schedule_counts) if isinstance(fallback_schedule_counts, (list, tuple)) else fallback_schedule_counts})"
            if fallback_schedule_counts is not None
            else ""
        )
        print(
            f"WARNING: {reason}; falling back to fresh optimizer state{sched_desc}."
        )
        fresh = opt_state_template
        if fallback_schedule_counts is not None:
            fresh = set_optimizer_schedule_count(fresh, fallback_schedule_counts)
        return _place_tree_on_sharding(fresh, sharding), False

    step_prefix = getattr(getattr(checkpoint_manager, "_options", None), "step_prefix", None)
    step_name = f"{step_prefix}_{step_to_restore}" if step_prefix else str(step_to_restore)
    step_dir = Path(checkpoint_path) / step_name
    opt_state_dir = step_dir / "opt_state"

    has_opt_item = opt_state_dir.is_dir() or (
        step_prefix is None and checkpoint_has_item(Path(checkpoint_path), int(step_to_restore), "opt_state")
        and opt_state_dir.exists()
    )
    if not has_opt_item:
        return _make_fallback(f"Checkpoint at step {step_to_restore} has no 'opt_state' item")

    expected_sig = _opt_state_array_signature(opt_state_template)
    if not expected_sig:
        return _place_tree_on_sharding(opt_state_template, sharding), True

    handler = ocp.StandardCheckpointHandler()
    try:
        try:
            saved_meta = handler.metadata(opt_state_dir)
            saved_tree = getattr(saved_meta, "tree", saved_meta)
            saved_sig = _opt_state_array_signature(saved_tree)
        except Exception as exc:
            return _make_fallback(
                f"Could not read saved 'opt_state' metadata at step {step_to_restore} ({exc})"
            )

        if saved_sig != expected_sig:
            missing = expected_sig.keys() - saved_sig.keys()
            extra = saved_sig.keys() - expected_sig.keys()
            mismatched = [
                k for k in (expected_sig.keys() & saved_sig.keys()) if saved_sig[k] != expected_sig[k]
            ]
            return _make_fallback(
                f"Saved 'opt_state' at step {step_to_restore} is incompatible with active optimizer "
                f"(missing_leaves={len(missing)}, extra_leaves={len(extra)}, shape_or_dtype_mismatches={len(mismatched)})"
            )

        try:
            restore_target = (
                make_sharded_restore_target(opt_state_template, sharding)
                if sharding is not None
                else jax.tree_util.tree_map(ocp.utils.to_shape_dtype_struct, opt_state_template)
            )
            restored = handler.restore(
                opt_state_dir,
                args=ocp.args.StandardRestore(restore_target),
            )
        except Exception as exc:
            return _make_fallback(
                f"Saved 'opt_state' restore failed at step {step_to_restore} ({exc})"
            )
    finally:
        handler.close()

    if jax.tree_util.tree_structure(restored) != jax.tree_util.tree_structure(opt_state_template):
        return _make_fallback(
            f"Restored 'opt_state' PyTree structure at step {step_to_restore} does not match active optimizer"
        )

    return _place_tree_on_sharding(restored, sharding), True


def restore_training_checkpoint(
    checkpoint_manager: ocp.CheckpointManager,
    checkpoint_path: Path,
    step_to_restore: int,
    audio_to_midi_ensemble,
    model_states,
    sharding: NamedSharding,
    *,
    ema_decay: float = 0.0,
    opt_state_template=None,
    return_opt_state: bool = False,
    fallback_schedule_counts: Optional[int | Sequence[int]] = None,
):
    """Restore model params, state, optional FP32 EMA state, and optional ``opt_state``.

    100% backward-compatible with legacy ``('params', 'state')``-only checkpoints: when
    ``ema_decay > 0.0`` and the checkpoint does not contain ``ema_params``, EMA weights are
    initialized in FP32 from the restored ``params`` with ``ema_step = 0``. When
    ``return_opt_state=True``, also restores ``opt_state`` (falling back gracefully to
    ``opt_state_template`` if missing or optimizer-incompatible) and appends it as a 5th return item.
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
        ema_params_ensemble, ema_step_ensemble = None, None
    elif has_ema_params:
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

    if not return_opt_state:
        return restored_model, restored_states, ema_params_ensemble, ema_step_ensemble

    restored_opt_state = None
    if opt_state_template is not None:
        restored_opt_state, _ = restore_optimizer_state(
            checkpoint_manager,
            checkpoint_path,
            step_to_restore,
            opt_state_template,
            sharding,
            fallback_schedule_counts=fallback_schedule_counts,
        )
    return (
        restored_model,
        restored_states,
        ema_params_ensemble,
        ema_step_ensemble,
        restored_opt_state,
    )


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
