from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional
import inspect
import math
import os
import queue
import threading

import equinox as eqx
import jax
import jax.experimental.mesh_utils as mesh_utils
import jax.flatten_util
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from jaxtyping import Array
import numpy as np
from dataclasses import dataclass
import einops

from audio_to_midi_dataset import AudioToMidiDatasetLoader, MODEL_AUDIO_LENGTH
from checkpointing import (
    DEFAULT_EMA_DECAY,
    DEFAULT_MAX_CHECKPOINTS_TO_KEEP,
    _CHECKPOINT_SIDECAR_NAME,
    _ensemble_size_from_tree,
    build_checkpoint_manager_options,
    checkpoint_has_item,
    checkpoint_manager_supports_item,
    clear_stale_root_metadata_if_empty,
    compute_ema_effective_decay,
    create_training_checkpoint_manager,
    extract_checkpoint_schedule_counts,
    infer_checkpoint_ensemble_size,
    init_ema_params,
    load_checkpoint_sidecar,
    make_sharded_restore_target,
    parse_eval_save_steps,
    resolve_checkpoint_model_config,
    resolve_training_model_config,
    restore_model_parameters,
    restore_optimizer_state,
    restore_training_checkpoint,
    save_checkpoint_sidecar,
    update_ema_params,
    validate_ema_decay,
)
from eval_metrics import aggregate_metrics, load_notes_from_csv
from labels import FRAME_SLICE
from losses import (
    DEFAULT_FRAME_PRIOR,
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
    VALID_FREQ_ATTENTION_IMPLEMENTATIONS,
    get_model_metadata,
    model_config,
    normalize_remat_mode,
    resolve_config_attention_size,
    resolve_training_attention_implementation,
)
from optim_utils import (
    DEFAULT_LR_MIN_RATIO,
    DEFAULT_LR_SCHEDULE,
    DEFAULT_MUON_LR_MULTIPLIER,
    DEFAULT_OPTIMIZER,
    MUON_FAMILY_OPTIMIZERS,
    VALID_LR_SCHEDULES,
    VALID_OPTIMIZERS,
    _is_no_decay_leaf,
    _path_parts,
    build_muon_dimension_numbers,
    build_muon_telemetry_flags,
    build_weight_decay_mask,
    compute_partition_update_weight_rms_ratios,
    create_learning_rate_schedule,
    create_wsd_learning_rate_schedule,
    extract_optimizer_update_count,
    is_muon_opt_state,
    set_optimizer_schedule_count,
    setup_optimizers,
    summarize_muon_param_routing,
)
from stems import DEFAULT_HOP_LENGTH
from infer import (
    change_fp_precision,
    configure_jax_compilation_cache,
    detailed_event_loss,
    get_model_attention_size,
)
from grain_loader import (
    TransformSettings,
    create_dataset_loader,
)
from maestro_dataset import create_mixed_dataset_loader
from rope import precompute_frequencies, RopeFreqs
from train_cli import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CHANNEL_SWITCH_PROBABILITY,
    DEFAULT_DUAL_AXIS_MINIBATCH_SIZE,
    DEFAULT_MONO_FOLD_PROBABILITY,
    DEFAULT_PHONE_MIC_PROBABILITY,
    DEFAULT_PRIOR_SAMPLE_COUNT,
    DEFAULT_SEED,
    _TrackExplicitBooleanOptionalAction,
    _TrackExplicitInt,
    _available_cpu_count,
    build_arg_parser,
    build_transform_settings,
    configure_worker_rayon_threads,
    parse_args,
    resolve_effective_seeds,
    resolve_training_minibatch_size,
    should_mono_downmix_before_resample,
)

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
        # Compute the full batched model, even though we only compute one audio sample.
        # Keep validation audio in float32 into the FP32 STFT frontend (matching training & inference).
        audio_dtype = (
            jnp.float32
            if isinstance(inference_model, OutputSequenceGenerator)
            else FORWARD_DTYPE
        )
        pretend_batch_audio = jnp.zeros((1, *audio.shape), dtype=audio_dtype)
        pretend_batch_audio = pretend_batch_audio.at[0, ...].set(audio.astype(audio_dtype))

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
    _ckpt_read_only = bool(
        getattr(getattr(checkpoint_manager, "_options", None), "read_only", False)
    )
    _can_save_checkpoints = (
        callable(getattr(checkpoint_manager, "save", None)) and not _ckpt_read_only
    )
    _save_opt_state = _can_save_checkpoints and checkpoint_manager_supports_item(
        checkpoint_manager, "opt_state"
    )
    if _can_save_checkpoints and not _save_opt_state:
        print(
            "WARNING: CheckpointManager does not register 'opt_state'; "
            "optimizer momentum will not be saved in checkpoints."
        )
    _total_valid_steps_before_reset = 0
    _total_valid_steps_at_last_save = 0

    def _partition_update_weight_rms_ratios(updates_tree, params_tree):
        return compute_partition_update_weight_rms_ratios(
            updates_tree, params_tree, _muon_leaf_flags
        )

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
            manager_should_save = bool(checkpoint_manager.should_save(step))
            force_final_save = (
                _can_save_checkpoints and (step == num_steps) and not manager_should_save
            )
            should_save = manager_should_save or force_final_save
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
                total_valid_now = _total_valid_steps_before_reset + int(
                    np.asarray(accumulators.valid_step_count)
                )
                has_unsaved_valid_progress = total_valid_now > _total_valid_steps_at_last_save
                save_on_final_fallback = (step == num_steps) and has_unsaved_valid_progress
                if last_step_any_valid or is_pinned_step or save_on_final_fallback:
                    if not last_step_any_valid:
                        step_label = (
                            f"pinned eval step {step}"
                            if is_pinned_step
                            else f"final step {step}"
                        )
                        print(
                            f"Encountered non-finite loss or gradients at {step_label}; "
                            "saving last valid model weights."
                        )
                    model_ensemble = jax.tree.unflatten(treedef_model, flat_model)
                    state_ensemble = jax.tree.unflatten(treedef_state, flat_state)
                    opt_state_for_save = jax.tree.unflatten(treedef_opt_state, flat_opt_state)
                    filtered_model = eqx.filter(model_ensemble, eqx.is_inexact_array)
                    save_items = {
                        "params": ocp.args.StandardSave(filtered_model),
                        "state": ocp.args.StandardSave(state_ensemble),
                    }
                    if _save_opt_state and bool(jax.tree_util.tree_leaves(opt_state_for_save)):
                        save_items["opt_state"] = ocp.args.StandardSave(opt_state_for_save)
                    if use_ema:
                        ema_params_to_save = jax.tree.unflatten(treedef_ema_params, flat_ema_params)
                        save_items["ema_params"] = ocp.args.StandardSave(ema_params_to_save)
                        save_items["ema_state"] = ocp.args.JsonSave(
                            {
                                "ema_decay": float(ema_decay),
                                "ema_step": [int(x) for x in np.asarray(ema_step_ensemble).reshape(-1)],
                            }
                        )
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
                    try:
                        save_params = inspect.signature(checkpoint_manager.save).parameters
                        has_var_kw = any(
                            p.kind == inspect.Parameter.VAR_KEYWORD
                            for p in save_params.values()
                        )
                        if force_final_save and ("force" in save_params or has_var_kw):
                            save_kwargs["force"] = True
                        if valid_sched_counts is not None and (
                            "custom_metadata" in save_params or has_var_kw
                        ):
                            save_kwargs["custom_metadata"] = {
                                "schedule_counts": valid_sched_counts,
                            }
                    except (TypeError, ValueError):
                        pass
                    did_save = checkpoint_manager.save(step, **save_kwargs)
                    if did_save is not False:
                        _total_valid_steps_at_last_save = total_valid_now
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
                _total_valid_steps_before_reset += valid_steps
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
                    testset_loss = eval_result["loss"]
                    hit_rate = eval_result["hit_rate"]
                    eventized_diff = eval_result["eventized_diff"]
                    phantom_note_diff = eval_result.get("phantom_note_diff", np.zeros_like(testset_loss))
                    missed_note_diff = eval_result.get("missed_note_diff", np.zeros_like(testset_loss))
                    visualizations = eval_result["visualizations"]
                    mir_eval_list = eval_result.get("mir_eval")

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
            pedal_frame_edge_boost=args.pedal_frame_edge_boost,
            masked_soft_onset_boost=args.masked_soft_onset_boost,
            masked_soft_onset_max_weight=args.masked_soft_onset_max_weight,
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
    h_params["train/pedal_frame_edge_boost"] = float(loss_options.pedal_frame_edge_boost)
    h_params["train/masked_soft_onset_boost"] = float(loss_options.masked_soft_onset_boost)
    h_params["train/masked_soft_onset_max_weight"] = float(loss_options.masked_soft_onset_max_weight)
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
        ('params', 'state', 'opt_state', 'ema_params', 'ema_state')
        if args.ema_decay > 0.0
        else ('params', 'state', 'opt_state')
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
        opt_state_ensemble, restored_opt_ok = restore_optimizer_state(
            checkpoint_manager,
            checkpoint_path,
            step_to_restore,
            opt_state_ensemble,
            replicate_everywhere,
            fallback_schedule_counts=resume_counts,
        )
        if restored_opt_ok:
            restored_counts = [
                extract_optimizer_update_count(opt_state_ensemble, i)
                for i in range(ensemble_size_restored)
            ]
            print(
                f"Restored optimizer state at step {step_to_restore} "
                f"(schedule update count {restored_counts})."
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
    # with jax.profiler.trace("/tmp/jax-trace"):
    main()
