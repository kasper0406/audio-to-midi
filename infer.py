from functools import lru_cache
from pathlib import Path
import json
import math
import tempfile
from typing import Any, List, Optional, Sequence, Tuple

import os
import equinox as eqx
import jax
import jax.experimental.mesh_utils as mesh_utils
import jax.numpy as jnp
import matplotlib.figure
import matplotlib.pyplot as plt
import orbax.checkpoint as ocp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from jaxtyping import Array, Float
import numpy as np
import mido
from mido import MidiFile, MidiTrack, Message, MetaMessage
from dataclasses import dataclass
import sys
import argparse
import matplotlib
import optax

from losses import compute_transcription_loss
from model import (
    OutputSequenceGenerator,
    TranscriptionHeads,
    disable_cudnn_inference_fallback,
    model_config,
    resolve_eval_attention_implementation,
)
from audio_to_midi_dataset import NUM_VELOCITY_CATEGORIES, MIDI_EVENT_VOCCAB_SIZE, plot_output_probs, AudioToMidiDatasetLoader, MODEL_AUDIO_LENGTH
from labels import (
    FINGER_RELEASE_DECODE_CONFIG,
    FRAME_SLICE,
    MIDI_KEY_MIN,
    NUM_PIANO_KEYS,
    SUSTAIN_PEDAL_CC,
    DecodeConfig,
    NoteEvent,
    PedalEvent,
    build_factored_targets,
    build_finger_release_packed_probs,
    decode_finger_release_probs,
    decode_packed_probs,
)
from eval_metrics import (
    NoteList,
    TranscriptionMetrics,
    aggregate_metrics,
    evaluate_notes,
    factored_notes_to_note_list,
    load_notes_from_csv,
)
import modelutil
from rope import precompute_frequencies, RopeFreqs

VALID_EVAL_PRECISIONS: Tuple[str, ...] = ("auto", "bf16", "fp32")


def change_fp_precision(model, dtype):
    def to_dtype(leaf):
        if eqx.is_inexact_array(leaf):
            return leaf.astype(dtype)
        return leaf
    return jax.tree_util.tree_map(to_dtype, model)


def configure_jax_eval_cache(cache_dir: Optional[Path | str] = None) -> Optional[Path]:
    """Configure JAX's persistent compilation cache for evaluation CLIs with graceful fallback.

    Resolution priority:
      1. Explicit ``cache_dir`` argument (empty/whitespace disables the cache explicitly).
      2. ``JAX_COMPILATION_CACHE_DIR`` environment variable (empty/whitespace disables).
      3. ``$XDG_CACHE_HOME/audio_to_midi/jax_eval_cache`` (or ``~/.cache/audio_to_midi/jax_eval_cache``),
         lazily falling back to ``<tempdir>/audio_to_midi_jax_cache`` only if the primary location
         is unavailable or read-only.
    """
    def _disable_cache() -> None:
        jax.config.update("jax_compilation_cache_dir", "")

    def _try_candidate(candidate: Path) -> Optional[Path]:
        resolved = candidate.expanduser().resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=resolved):
            pass
        jax.config.update("jax_compilation_cache_dir", str(resolved))
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        jax.config.update(
            "jax_persistent_cache_enable_xla_caches",
            "xla_gpu_per_fusion_autotune_cache_dir",
        )
        return resolved

    candidate_factories: List[Any] = []
    if cache_dir is not None:
        raw = str(cache_dir).strip()
        if not raw:
            _disable_cache()
            return None
        candidate_factories.append(lambda p=Path(raw): p)
    elif "JAX_COMPILATION_CACHE_DIR" in os.environ:
        env_raw = os.environ["JAX_COMPILATION_CACHE_DIR"].strip()
        if not env_raw:
            _disable_cache()
            return None
        candidate_factories.append(lambda p=Path(env_raw): p)
    else:
        def _primary_cache_path() -> Path:
            xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
            base_cache = Path(xdg) if xdg else (Path.home() / ".cache")
            return base_cache / "audio_to_midi" / "jax_eval_cache"

        def _fallback_temp_cache_path() -> Path:
            return Path(tempfile.gettempdir()) / "audio_to_midi_jax_cache"

        candidate_factories.append(_primary_cache_path)
        candidate_factories.append(_fallback_temp_cache_path)

    last_exc: Optional[Exception] = None
    for make_candidate in candidate_factories:
        try:
            candidate = make_candidate()
            return _try_candidate(candidate)
        except Exception as exc:
            last_exc = exc
            continue

    _disable_cache()
    print(
        f"WARNING: Could not initialize persistent JAX compilation cache ({last_exc}); "
        "continuing without disk cache.",
        file=sys.stderr,
        flush=True,
    )
    return None


def resolve_eval_precision(
    precision: str = "auto",
    *,
    backend: Optional[str] = None,
    allow_cpu_bf16: bool = False,
) -> str:
    """Resolve ``'auto'``/``'bf16'``/``'fp32'`` to concrete ``'bf16'`` or ``'fp32'``.

    ``'auto'`` enables BF16 on GPU backends (matching training/CoreML precision with FP32 STFT
    stem & FP32 output probabilities) and stays strictly FP32 on CPU. Requesting ``'bf16'`` on
    CPU falls back to ``'fp32'`` with a warning unless ``allow_cpu_bf16=True`` (for unit tests).
    """
    if not isinstance(precision, str) or precision not in VALID_EVAL_PRECISIONS:
        raise ValueError(
            f"precision must be one of {VALID_EVAL_PRECISIONS}, got {precision!r}"
        )
    active_backend = jax.default_backend() if backend is None else str(backend)
    if precision == "fp32":
        return "fp32"
    if precision == "auto":
        return "bf16" if active_backend == "gpu" else "fp32"
    # precision == "bf16"
    if active_backend != "gpu" and not allow_cpu_bf16:
        print(
            f"WARNING: --precision bf16 requested on {active_backend!r} backend; "
            "falling back to fp32 so CPU inference stays strictly FP32.",
            file=sys.stderr,
            flush=True,
        )
        return "fp32"
    return "bf16"


def prepare_model_for_eval(
    model: Any,
    precision: str = "auto",
    *,
    backend: Optional[str] = None,
    allow_cpu_bf16: bool = False,
) -> Tuple[Any, str]:
    """Cast model weights for evaluation precision while keeping STFT stem & outputs in FP32.

    ``DFTStem`` and ``MultiResDFTStem`` compute the Hann-windowed STFT, ``log1p`` magnitude, and
    log-frequency filterbank projection strictly in FP32 regardless of backbone weight dtype, then
    cast only the backbone/transformer/decoder to BF16 when ``effective_precision == 'bf16'``.
    """
    effective = resolve_eval_precision(
        precision, backend=backend, allow_cpu_bf16=allow_cpu_bf16
    )
    if model is None:
        return None, effective
    target_dtype = jnp.bfloat16 if effective == "bf16" else jnp.float32
    prepared = change_fp_precision(model, dtype=target_dtype)
    prepared = eqx.nn.inference_mode(prepared)
    return prepared, effective


def get_model_attention_dtype_and_backend(model: Any) -> Tuple[jnp.dtype, str]:
    """Return the actual attention projection dtype and execution backend of ``model``."""
    transformer = getattr(model, "transformer", None)
    layers = getattr(transformer, "layers", None)
    attn_weight = None
    for attr in ("time_attn", "attention_block", "freq_attn"):
        attn = getattr(layers, attr, None)
        q_proj = getattr(attn, "query_proj", None)
        w = getattr(q_proj, "weight", None)
        if w is not None and hasattr(w, "dtype"):
            attn_weight = w
            break
    if attn_weight is None:
        for leaf in jax.tree_util.tree_leaves(model):
            if eqx.is_inexact_array(leaf):
                attn_weight = leaf
                break
    dtype = jnp.dtype(attn_weight.dtype) if attn_weight is not None else jnp.dtype(jnp.float32)
    backend = str(jax.default_backend())
    if attn_weight is not None:
        try:
            devices = attn_weight.devices()
            if devices:
                platform = getattr(next(iter(devices)), "platform", None)
                if platform:
                    backend = str(platform)
        except Exception:
            pass
    return dtype, backend


def resolve_model_eval_attention_impl(model: Any) -> str:
    """Resolve safe inference attention implementation (``'cudnn'`` or ``'xla'``) for ``model``."""
    if not isinstance(model, OutputSequenceGenerator):
        return "auto"
    attn_dtype, backend = get_model_attention_dtype_and_backend(model)
    head_dim = get_model_attention_size(model)
    return resolve_eval_attention_implementation(
        "auto", attn_dtype, head_dim, backend=backend
    )


@lru_cache(maxsize=32)
def _cached_rope_freqs(attention_size: int, rope_len: int, _backend: str) -> RopeFreqs:
    return precompute_frequencies(int(attention_size), int(rope_len))


def get_cached_rope_freqs(attention_size: int, rope_len: int) -> RopeFreqs:
    """Return cached device-resident RoPE frequencies for ``(attention_size, rope_len)``."""
    return _cached_rope_freqs(int(attention_size), int(rope_len), str(jax.default_backend()))


def make_sharded_restore_target(tree, sharding: NamedSharding):
    """Build an abstract ShapeDtypeStruct PyTree with explicit target sharding for Orbax restore."""
    def to_sharded_struct(leaf):
        abstract = ocp.utils.to_shape_dtype_struct(leaf)
        if isinstance(abstract, jax.ShapeDtypeStruct):
            return abstract.update(sharding=sharding)
        return abstract

    return jax.tree_util.tree_map(to_sharded_struct, tree)

def compute_stitch_layout(
    num_windows: int,
    frames_per_window: int,
    window_samples: int,
    overlap_samples: int,
    valid_samples: Optional[int] = None,
) -> Tuple[List[int], Optional[int]]:
    """Compute exact integer hop-aligned window frame starts and optional valid frame count.

    For example, with 5.0 s windows at 16 kHz (80 000 samples) and 250 frames/window
    (320 samples/frame hop), an overlap of 0.5 s (8 000 samples, step = 72 000 samples)
    yields exact integer frame starts ``[0, 225, 450, ...]`` and trims any zero-padded
    tail to ``round(valid_samples / hop_samples)``.
    """
    if num_windows <= 0 or frames_per_window <= 0:
        return [], (0 if valid_samples is not None else None)
    if window_samples <= 0:
        raise ValueError(f"window_samples must be positive, got {window_samples}")
    hop_samples = float(window_samples) / float(frames_per_window)
    step_samples = max(1, int(window_samples) - max(0, int(overlap_samples)))
    window_frame_starts = [
        int(math.floor((w * step_samples) / hop_samples + 0.5)) for w in range(num_windows)
    ]
    if valid_samples is None:
        return window_frame_starts, None
    valid_samples_int = max(0, int(valid_samples))
    if valid_samples_int == 0:
        valid_frames = 0
    else:
        valid_frames = max(1, int(math.floor(valid_samples_int / hop_samples + 0.5)))
    return window_frame_starts, valid_frames


def stitch_output_probs(
    all_probs,
    duration_per_frame: float,
    overlap: float,
    *,
    valid_frames: Optional[int] = None,
    window_frame_starts: Optional[Sequence[int]] = None,
):
    stacked = np.ascontiguousarray(np.stack(all_probs), dtype=np.float32)
    if window_frame_starts is not None:
        if hasattr(modelutil, "stitch_probs_with_starts"):
            return modelutil.stitch_probs_with_starts(
                stacked, [int(s) for s in window_frame_starts], valid_frames
            )
        stitched = modelutil.stitch_probs(stacked, overlap, duration_per_frame)
        return stitched[:valid_frames] if valid_frames is not None else stitched
    if valid_frames is not None:
        try:
            return modelutil.stitch_probs(
                stacked, overlap, duration_per_frame, valid_frames=int(valid_frames)
            )
        except TypeError:
            stitched = modelutil.stitch_probs(stacked, overlap, duration_per_frame)
            return stitched[:valid_frames]
    return modelutil.stitch_probs(stacked, overlap, duration_per_frame)


def get_model_attention_size(model, default: int | None = None) -> int:
    """Resolve the RoPE per-head time-attention dimension from a loaded model instance."""
    transformer = getattr(model, "transformer", None)
    layers = getattr(transformer, "layers", None)
    # 1D TransformerLayer uses `attention_block`; DualAxisLayer uses `time_attn`
    attn = getattr(layers, "attention_block", None)
    if attn is None:
        attn = getattr(layers, "time_attn", None)
    head_dim = getattr(attn, "head_dim", None)
    if head_dim is not None:
        return int(head_dim)
    if default is not None:
        return int(default)
    return int(model_config["attention_size"])


DEFAULT_INFERENCE_BATCH_SIZE = 8


@eqx.filter_jit
def _predict_window_batch_jit(
    model,
    state,
    windows,
    rope_freqs,
    attention_implementation,
    include_finger_release: bool = False,
):
    def _run_one(sample):
        if isinstance(model, OutputSequenceGenerator):
            logits, _probs = model.predict(
                state,
                sample,
                rope_freqs,
                attention_implementation=attention_implementation,
            )
            packed_probs = jax.nn.sigmoid(logits.to_packed().astype(jnp.float32))
            probs = TranscriptionHeads.from_packed(packed_probs)
            if include_finger_release and logits.key_frame is not None and logits.key_offset is not None:
                probs = TranscriptionHeads(
                    onset=probs.onset,
                    offset=probs.offset,
                    frame=probs.frame,
                    velocity=probs.velocity,
                    pedal=probs.pedal,
                    key_frame=jax.nn.sigmoid(logits.key_frame.astype(jnp.float32)),
                    key_offset=jax.nn.sigmoid(logits.key_offset.astype(jnp.float32)),
                )
            return logits, probs
        return model.predict(state, sample, rope_freqs)

    return jax.vmap(_run_one)(windows)


def model_has_finger_release_head(model: Any) -> bool:
    """Return True if ``model`` includes the auxiliary ``key_frame`` and ``key_offset`` heads."""
    decoder = getattr(model, "decoder", None)
    return (
        getattr(decoder, "key_frame_head", None) is not None
        and getattr(decoder, "key_offset_head", None) is not None
    )


def require_finger_release_head(model: Any) -> None:
    """Raise a clear ValueError if a loaded ``OutputSequenceGenerator`` lacks finger-release heads."""
    if isinstance(model, OutputSequenceGenerator) and not model_has_finger_release_head(model):
        raise ValueError(
            "--finger-release requires a checkpoint trained with --finger-release-head "
            "(key_frame and key_offset heads), but the loaded checkpoint only has the 5 core acoustic heads."
        )


def _predict_window_batch(
    model,
    state,
    windows,
    rope_freqs,
    *,
    include_finger_release: bool = False,
):
    attn_impl = resolve_model_eval_attention_impl(model)
    windows_f32 = jnp.asarray(windows, dtype=jnp.float32)
    try:
        return _predict_window_batch_jit(
            model, state, windows_f32, rope_freqs, attn_impl, include_finger_release
        )
    except Exception as exc:
        if attn_impl != "cudnn":
            raise
        attn_dtype, backend = get_model_attention_dtype_and_backend(model)
        head_dim = get_model_attention_size(model)
        disable_cudnn_inference_fallback(head_dim, attn_dtype, backend=backend)
        print(
            f"WARNING: cuDNN FlashAttention inference failed on batch ({exc}); "
            "caching XLA fallback for remaining inference.",
            file=sys.stderr,
            flush=True,
        )
        return _predict_window_batch_jit(
            model, state, windows_f32, rope_freqs, "xla", include_finger_release
        )


def get_model_sample_rate(model, default: int = AudioToMidiDatasetLoader.SAMPLE_RATE) -> int:
    """Resolve the model's expected audio sample rate from its DFT stem when available."""
    dft_stem = getattr(model, "dft_stem", None)
    sr = getattr(dft_stem, "sample_rate", None)
    if sr is not None and int(sr) > 0:
        return int(sr)
    return int(default)


def get_model_rope_length(
    model,
    window_samples: Optional[int] = None,
    *,
    min_length: int = 512,
) -> int:
    """Compute a safe RoPE table length covering any configured stem hop length."""
    target_len = int(min_length)
    dft_stem = getattr(model, "dft_stem", None)
    hop = None
    if dft_stem is not None:
        stft = getattr(dft_stem, "stft", None) or getattr(dft_stem, "long_stft", None)
        hop = getattr(stft, "hop_length", None)
    if window_samples is None:
        sr = get_model_sample_rate(model)
        window_samples = int(round(MODEL_AUDIO_LENGTH * sr))
    if hop is not None and int(hop) > 0:
        est_frames = int(math.ceil(int(window_samples) / int(hop))) + 16
        target_len = max(target_len, est_frames)
    elif window_samples is not None and int(window_samples) > 0:
        target_len = max(target_len, int(math.ceil(int(window_samples) / 128)) + 16)
    return target_len


def predict_and_stitch(
    model,
    state,
    samples,
    window_duration: float,
    overlap: float = 0.0,
    *,
    valid_samples: Optional[int] = None,
    sample_rate: Optional[int] = None,
    batch_size: int = DEFAULT_INFERENCE_BATCH_SIZE,
    include_finger_release: bool = False,
):
    samples_arr = np.asarray(samples)
    if samples_arr.shape[0] == 0:
        raise ValueError("Expected at least one audio window")
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if include_finger_release:
        require_finger_release_head(model)

    rope_len = get_model_rope_length(model, window_samples=int(samples_arr.shape[-1]))
    rope_freqs = get_cached_rope_freqs(get_model_attention_size(model), rope_len)
    chunk_size = int(batch_size)
    chunks = []
    for start in range(0, int(samples_arr.shape[0]), chunk_size):
        chunk = samples_arr[start : start + chunk_size]
        num_valid = int(chunk.shape[0])
        if num_valid < chunk_size:
            padding = np.zeros((chunk_size - num_valid, *chunk.shape[1:]), dtype=chunk.dtype)
            chunk = np.concatenate([chunk, padding], axis=0)
        if include_finger_release:
            _logits, probs = _predict_window_batch(
                model,
                state,
                jnp.asarray(chunk, dtype=jnp.float32),
                rope_freqs,
                include_finger_release=True,
            )
            if not hasattr(probs, "to_packed_with_key_release"):
                raise ValueError(
                    "--finger-release requires a checkpoint trained with --finger-release-head "
                    "(key_frame and key_offset heads), but the loaded model did not produce finger-release outputs."
                )
            try:
                chunk_packed = probs.to_packed_with_key_release()
            except ValueError as exc:
                raise ValueError(
                    "--finger-release requires a checkpoint trained with --finger-release-head "
                    "(key_frame and key_offset heads), but the loaded checkpoint only produced the 5 core heads."
                ) from exc
        else:
            _logits, probs = _predict_window_batch(
                model, state, jnp.asarray(chunk, dtype=jnp.float32), rope_freqs
            )
            chunk_packed = probs.to_packed()
        chunks.append(np.asarray(chunk_packed, dtype=np.float32)[:num_valid])
    packed_probs = np.concatenate(chunks, axis=0)  # Convert probs to f32 for stitching/decoding
    duration_per_frame = window_duration / packed_probs.shape[1]
    print(f"Duration per frame: {duration_per_frame}")
    if valid_samples is not None:
        window_samples = int(samples_arr.shape[-1])
        sr = int(sample_rate) if sample_rate is not None else int(round(window_samples / window_duration))
        overlap_samples = int(round(overlap * sr))
        window_frame_starts, valid_frames = compute_stitch_layout(
            num_windows=int(packed_probs.shape[0]),
            frames_per_window=int(packed_probs.shape[1]),
            window_samples=window_samples,
            overlap_samples=overlap_samples,
            valid_samples=valid_samples,
        )
        stitched = stitch_output_probs(
            packed_probs,
            duration_per_frame,
            overlap,
            valid_frames=valid_frames,
            window_frame_starts=window_frame_starts,
        )
    else:
        stitched = stitch_output_probs(packed_probs, duration_per_frame, overlap)
    return packed_probs, stitched, duration_per_frame

def write_midi_file(events, duration_per_frame: float, output_file: str, pedal_events=None):
    midi = MidiFile()
    track = MidiTrack()
    midi.tracks.append(track)

    # TODO: Make a model that givne events predicts the time signature and tempo
    #       For now we'll just denote everything as 4/4 in tempo 120.
    tempo = 120
    time_signature = (4, 4)

    track.append(MetaMessage('set_tempo', tempo=mido.bpm2tempo(tempo)))
    track.append(MetaMessage('time_signature', numerator=time_signature[0], denominator=time_signature[1], clocks_per_click=24, notated_32nd_notes_per_beat=8))

    def seconds_to_midi_time(seconds: float) -> int:
        ticks_per_beat = midi.ticks_per_beat
        microseconds_per_quarter_note = mido.bpm2tempo(tempo, time_signature)
        return int(round(mido.second2tick(max(0.0, seconds), ticks_per_beat, microseconds_per_quarter_note)))

    # The actual midi events need to be specified with delta times, so first build the midi events
    # out of order, then we will sort and emit delta times.
    # Sort priority: note_off (0) < cc_off (1) < cc_on (2) < note_on (3) so re-attacks and
    # back-to-back re-pedals close cleanly before new events open at the same tick.
    out_of_order_midi_events = []
    for event in events:
        if isinstance(event, NoteEvent):
            midi_time_attack = seconds_to_midi_time(event.onset_sec)
            midi_time_release = max(midi_time_attack + 1, seconds_to_midi_time(event.offset_sec))
            midi_key = event.midi_key
            midi_velocity = event.midi_velocity
        else:
            attack_frame, key, duration_frame, velocity = event
            midi_time_attack = seconds_to_midi_time(attack_frame * duration_per_frame)
            midi_time_release = max(
                midi_time_attack + 1,
                seconds_to_midi_time((attack_frame + duration_frame) * duration_per_frame),
            )
            midi_key = int(key) + MIDI_KEY_MIN
            midi_velocity = int(min(max(round(float(velocity)), 1), 127))

        out_of_order_midi_events.append((midi_time_attack, 3, 'note_on', midi_key, midi_velocity))
        out_of_order_midi_events.append((midi_time_release, 0, 'note_off', midi_key, 0))

    if pedal_events:
        raw_pedals = []
        for pedal in pedal_events:
            if isinstance(pedal, PedalEvent):
                t_on = seconds_to_midi_time(pedal.onset_sec)
                t_off = max(t_on + 1, seconds_to_midi_time(pedal.offset_sec))
                cc_val = int(min(max(round(pedal.value * 127.0), 64), 127))
            else:
                onset_frame, offset_frame = pedal
                t_on = seconds_to_midi_time(onset_frame * duration_per_frame)
                t_off = max(t_on + 1, seconds_to_midi_time(offset_frame * duration_per_frame))
                cc_val = 127
            raw_pedals.append((t_on, t_off, cc_val))

        # Defensively merge strictly overlapping pedal intervals so a mid-hold CC64=0 cannot
        # cut off an active sustain pedal, while preserving touching [a, b] / [b, c] re-pedals.
        raw_pedals.sort(key=lambda item: (item[0], item[1]))
        merged_pedals = []
        for t_on, t_off, cc_val in raw_pedals:
            if merged_pedals and t_on < merged_pedals[-1][1]:
                prev_on, prev_off, prev_val = merged_pedals[-1]
                merged_pedals[-1] = (prev_on, max(prev_off, t_off), max(prev_val, cc_val))
            else:
                merged_pedals.append((t_on, t_off, cc_val))

        for t_on, t_off, cc_val in merged_pedals:
            out_of_order_midi_events.append((t_on, 2, 'control_change', SUSTAIN_PEDAL_CC, cc_val))
            out_of_order_midi_events.append((t_off, 1, 'control_change', SUSTAIN_PEDAL_CC, 0))

    current_time = 0
    for tick, _priority, event_type, note_or_cc, value in sorted(out_of_order_midi_events):
        delta_time = max(0, tick - current_time)
        if event_type == 'control_change':
            track.append(Message('control_change', control=note_or_cc, value=value, time=delta_time))
        else:
            track.append(Message(event_type, note=note_or_cc, velocity=value, time=delta_time))
        current_time = tick

    midi.save(output_file)

@dataclass
class DetailedEventLoss:
    full_diff: int
    phantom_notes_diff: float
    missed_notes_diff: float
    notes_hit: int
    hit_rate: float
    visualization: matplotlib.figure.Figure | None = None
    mir_eval_metrics: TranscriptionMetrics | None = None

def detailed_event_loss(
    output_probs: Float[Array, "seq_len midi_voccab_size"],
    expected: Float[Array, "seq_len midi_voccab_size"],
    generate_visualization: bool = False,
    duration_per_frame: float | None = 0.02,
    ref_notes: NoteList | None = None,
    include_velocity: bool = True,
    apply_sustain: bool = True,
    decode_config: DecodeConfig | None = None,
) -> DetailedEventLoss:
    """
    Given predicted and expected factored frame arrays, decode note events from
    the factored heads via ``decode_packed_probs`` and compute standard ``mir_eval``
    transcription metrics alongside the legacy frame-level ``hit_rate`` metric.
    """
    output_probs_np = np.asarray(output_probs, dtype=np.float32)
    expected_np = np.asarray(expected, dtype=np.float32)
    dpf = float(duration_per_frame) if duration_per_frame is not None else 0.02

    active_cfg = (
        decode_config
        if decode_config is not None
        else (DecodeConfig() if apply_sustain else DecodeConfig(pedal_extend_threshold=None))
    )
    decoded = decode_packed_probs(output_probs_np, duration_per_frame=dpf, config=active_cfg)
    predicted_packed = build_factored_targets(
        decoded.notes,
        num_frames=output_probs_np.shape[0],
        duration_per_frame=dpf,
        pedals=decoded.pedals,
        has_pedal=True,
    )
    predicted_frame = predicted_packed[:, FRAME_SLICE]
    expected_frame = expected_np[:predicted_frame.shape[0], FRAME_SLICE]
    inferred_frame_probs = output_probs_np[:predicted_frame.shape[0], FRAME_SLICE]

    full_diff = float(np.sum(np.abs(predicted_frame - expected_frame)))

    played_predicted = predicted_frame > 0.5
    played_expected = expected_frame > 0.5

    phantom_notes_diff = float(np.sum(played_predicted & ~played_expected))
    missed_notes_diff = float(np.sum(expected_frame[played_expected & ~played_predicted]))
    notes_hit = int(np.sum(played_predicted & played_expected))

    hit_rate = 1.0
    if notes_hit + phantom_notes_diff + missed_notes_diff > 0:
        hit_rate = float(notes_hit / (notes_hit + phantom_notes_diff + missed_notes_diff))

    mir_eval_metrics = None
    if duration_per_frame is not None:
        est_notes = factored_notes_to_note_list(decoded.notes, include_velocity=include_velocity)
        resolved_ref_notes = ref_notes
        if resolved_ref_notes is None:
            ref_decoded = decode_packed_probs(
                expected_np[:predicted_frame.shape[0]],
                duration_per_frame=dpf,
                config=DecodeConfig(pedal_extend_threshold=None),
            )
            resolved_ref_notes = factored_notes_to_note_list(
                ref_decoded.notes, include_velocity=include_velocity
            )
        mir_eval_metrics = evaluate_notes(
            resolved_ref_notes,
            est_notes,
            ref_frames=expected_frame > 0.5,
            est_frames=predicted_frame > 0.5,
            frame_hop=dpf,
            hit_rate=float(hit_rate),
        )

    visualization = None
    if generate_visualization:
        cmap = 'viridis'
        norm = plt.Normalize(vmin=0.0, vmax=1.0)
        fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1)

        X = jnp.linspace(0.0, predicted_frame.shape[0], predicted_frame.shape[0])
        Y = jnp.arange(NUM_PIANO_KEYS)
        ax1.pcolor(X, Y, jnp.transpose(inferred_frame_probs), cmap=cmap, norm=norm)
        ax1.set(
            ylabel="Inferred frame probs",
        )

        ax2.pcolor(X, Y, jnp.transpose(expected_frame), cmap=cmap, norm=norm)
        ax2.set(
            xlabel="Time [frame]",
            ylabel="Expected frame roll",
        )
        visualization = fig

    return DetailedEventLoss(
        full_diff=full_diff,
        phantom_notes_diff=phantom_notes_diff,
        missed_notes_diff=missed_notes_diff,
        notes_hit=notes_hit,
        hit_rate=hit_rate,
        visualization=visualization,
        mir_eval_metrics=mir_eval_metrics,
    )

def plot_prob_dist(quantity: str, dist: Float[Array, "len"]):
    fig, ax1 = plt.subplots()

    X = jnp.arange(dist.shape[0])
    ax1.plot(X, dist)

    ax1.set(
        xlabel=quantity,
        ylabel="Probability",
        title=f"Probability distribution for {quantity}",
    )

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
    """Read the architecture and translate the dimensions used by older DFT checkpoints."""
    metadata = getattr(ckpt_metadata, "custom_metadata", ckpt_metadata) or {}
    saved = metadata.get("model", {})
    config = {**model_config, **{key: saved[key] for key in model_config.keys() & saved.keys()}}
    if "stem_mono" not in saved:
        config["stem_mono"] = True
    if saved.get("backbone") == "dual-axis" and "dual_axis_version" not in saved:
        config["dual_axis_version"] = 1
    if "dims" in saved:
        if "transformer_hidden_dim" not in saved:
            config["transformer_hidden_dim"] = saved["dims"][-1]
        if config["dft_hop_length"] is None:
            config["dft_hop_length"] = saved.get("raw_stem_kernel_size", 5) * 2 ** (len(saved["dims"]) - 1)
    return config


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


def load_newest_checkpoint(
    checkpoint_path: Path,
    ensemble_size: int | None = None,
    ensemble_select: int | None = 0,
    model_replication=True,
    config: dict | None = None,
    use_ema: bool | None = None,
):
    num_devices = len(jax.devices())
    checkpoint_path = Path(checkpoint_path).resolve()

    checkpoint_manager = ocp.CheckpointManager(
        checkpoint_path,
        item_names=("params", "state", "ema_params", "ema_state"),
        options=ocp.CheckpointManagerOptions(read_only=True, create=False, save_interval_steps=0),
    )
    step_to_restore = checkpoint_manager.latest_step()
    if step_to_restore is None:
        raise FileNotFoundError("There is no checkpoint to load! Inference will be useless")

    has_ema = checkpoint_has_item(checkpoint_path, step_to_restore, "ema_params")
    if use_ema is None:
        resolved_use_ema = has_ema
    elif use_ema and not has_ema:
        raise ValueError(
            f"Checkpoint at {checkpoint_path} (step {step_to_restore}) does not contain "
            "EMA weights ('ema_params'); pass use_ema=False to load raw params."
        )
    else:
        resolved_use_ema = bool(use_ema)

    if ensemble_size is None:
        ensemble_size = infer_checkpoint_ensemble_size(
            checkpoint_path,
            step_to_restore,
            item_name="ema_params" if resolved_use_ema else "params",
        )
    else:
        if isinstance(ensemble_size, bool) or not isinstance(ensemble_size, (int, np.integer)) or int(ensemble_size) < 1:
            raise ValueError(f"ensemble_size must be a positive integer, got {ensemble_size!r}")
        ensemble_size = int(ensemble_size)

    if ensemble_select is not None:
        if isinstance(ensemble_select, bool) or not isinstance(ensemble_select, (int, np.integer)):
            raise ValueError(f"ensemble_select must be an integer or None, got {ensemble_select!r}")
        ensemble_select = int(ensemble_select)
        if not (0 <= ensemble_select < ensemble_size):
            raise IndexError(
                f"ensemble_select={ensemble_select} is out of range for checkpoint with "
                f"ensemble_size={ensemble_size} (valid range: 0..{ensemble_size - 1})."
            )

    ckpt_metadata = checkpoint_manager.metadata()
    # orbax >= 0.11 returns a RootMetadata wrapping the dict passed at save time
    ckpt_metadata = getattr(ckpt_metadata, "custom_metadata", ckpt_metadata)
    saved_raw = (ckpt_metadata or {}).get("model", {}) if isinstance(ckpt_metadata, dict) else {}
    saved_config = resolve_checkpoint_model_config(ckpt_metadata)
    if config is not None:
        override = dict(config)
        if "dims" in override:
            if "transformer_hidden_dim" not in override:
                override["transformer_hidden_dim"] = override["dims"][-1]
            if override.get("dft_hop_length") is None:
                raw_kernel = override.get(
                    "raw_stem_kernel_size", saved_raw.get("raw_stem_kernel_size", 5)
                )
                override["dft_hop_length"] = raw_kernel * 2 ** (len(override["dims"]) - 1)
        merged = {**saved_config, **override}
        active_config = resolve_checkpoint_model_config({"model": merged})
    else:
        active_config = saved_config

    # The randomness does not matter as we will load a checkpoint model anyways
    key = jax.random.PRNGKey(1234)

    # Setup model ensemble
    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ensemble(key):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(active_config, key)
    ensemble_keys = jax.random.split(key, ensemble_size)
    audio_to_midi, state = make_ensemble(ensemble_keys)

    item_name = "ema_params" if resolved_use_ema else "params"
    print(f"Restoring saved model at step {step_to_restore} using {item_name}")
    model_params, static_model = eqx.partition(audio_to_midi, eqx.is_inexact_array)

    if model_replication:
        restore_mesh = Mesh(mesh_utils.create_device_mesh((num_devices,)), axis_names=("_",))
    else:
        restore_mesh = Mesh(mesh_utils.create_device_mesh((1,), devices=[jax.devices()[0]]), axis_names=("_",))
    restore_sharding = NamedSharding(restore_mesh, PartitionSpec())
    params = change_fp_precision(model_params, dtype=jnp.float32) if resolved_use_ema else model_params
    target = make_sharded_restore_target(params, restore_sharding)
    item_path = Path(checkpoint_path) / str(step_to_restore) / item_name
    model_params = restore_model_parameters(item_path, target)
    if jax.tree.leaves(state):
        state = checkpoint_manager.restore(
            step_to_restore,
            args=ocp.args.Composite(
                state=ocp.args.StandardRestore(make_sharded_restore_target(state, restore_sharding)),
            ),
        )["state"]
    checkpoint_manager.close()

    # Select the ensemble member to use
    if ensemble_select is not None:
        def ensemble_selector(path, x):
            if not eqx.is_array(x):
                return x

            return x[ensemble_select, ...]

        model_params = jax.tree.map_with_path(ensemble_selector, model_params)
        state = jax.tree.map_with_path(ensemble_selector, state)

    audio_to_midi = eqx.combine(model_params, static_model)

    if model_replication:
        # Replicate the model on all JAX devices
        device_mesh = mesh_utils.create_device_mesh((num_devices,))
        mesh_replicate_everywhere = Mesh(device_mesh, axis_names=("_",))
        replicate_everywhere = NamedSharding(mesh_replicate_everywhere, PartitionSpec())

        model_params, static_model = eqx.partition(audio_to_midi, eqx.is_inexact_array)
        model_params = jax.device_put(model_params, replicate_everywhere)
        audio_to_midi = eqx.combine(model_params, static_model)

    audio_to_midi = change_fp_precision(audio_to_midi, dtype=jnp.float32)
    audio_to_midi = eqx.nn.inference_mode(audio_to_midi)
    return audio_to_midi, state


def load_test_set(testset_dir: Path, num_model_output_frames: int, apply_sustain: bool = True):
    sample_names = AudioToMidiDatasetLoader.load_sample_names(testset_dir)

    batches = []
    for sample_name in sample_names:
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

def compute_testset_loss(
    model,
    state,
    rope_freqs: RopeFreqs,
    testset_dir: Path,
    num_model_output_frames: int,
    apply_sustain: bool = True,
):
    if apply_sustain:
        batches = load_test_set(testset_dir, num_model_output_frames)
    else:
        batches = load_test_set(testset_dir, num_model_output_frames, apply_sustain=False)
    print("Loaded test set")

    @eqx.filter_jit(donate="all-except-first")
    def testset_loss_function(logits, expected_output):
        return compute_transcription_loss(logits, expected_output)

    @eqx.filter_jit
    def run_inference_single_model(inference_model, state, audio, midi_events):
        # Compute the full batched model, even though we only compute one audio sample
        pretend_batch_audio = jnp.zeros((1, *audio.shape))
        pretend_batch_audio = pretend_batch_audio.at[0, ...].set(audio)

        pretend_batch_midi_events = jnp.zeros((1, *midi_events.shape))
        pretend_batch_midi_events = pretend_batch_midi_events.at[0, ...].set(midi_events)

        (logits, probs), _new_state = jax.vmap(inference_model, in_axes=(0, None, None), out_axes=(0, None), axis_name="batch")(pretend_batch_audio, state, rope_freqs)
        test_losses = jax.vmap(testset_loss_function)(logits, pretend_batch_midi_events)
        packed_logits = logits.to_packed()
        packed_probs = probs.to_packed()
        return packed_logits, packed_probs, test_losses

    generate_visualizations = len(batches) < 30

    inference_model = eqx.nn.inference_mode(model)
    loss_map = {}
    for sample_name, audios, midi_events in batches:
        logits_all = []
        probs_all = []
        test_losses_all = []
        for audio, midi_event in zip(audios, midi_events):
            logits, probs, test_losses = run_inference_single_model(inference_model, state, audio, midi_event)
            logits_all.append(logits)
            probs_all.append(probs)
            test_losses_all.append(test_losses)

        if not probs_all:
            continue

        stitched_probs = np.concatenate([p[0] for p in probs_all], axis=0)
        stitched_events = np.concatenate(midi_events, axis=0)
        duration_per_frame = MODEL_AUDIO_LENGTH / float(num_model_output_frames)

        ref_notes = None
        csv_path = Path(testset_dir) / f"{sample_name}.csv"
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
        loss_map[sample_name] = {
            "loss": np.mean(test_losses_all),
            "hit_rate": detailed_loss.hit_rate,
            "mir_eval": detailed_loss.mir_eval_metrics,
        }

    print("Finished evaluating test loss")
    return loss_map


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Process audio file to generate MIDI data.")
    default_checkpoint = Path(__file__).resolve().parent / "audio_to_midi_checkpoints"
    parser.add_argument("input_file", help="Path to the input audio file.")
    parser.add_argument("--midi", help="Path to the output MIDI file.", default=None)
    parser.add_argument(
        "--emit-pedal-cc",
        action="store_true",
        help=(
            "Also emit decoded sustain pedal (CC64) events in the output MIDI. "
            "Disabled by default because acoustic note durations already include sustain-pedal "
            "ringing, avoiding double-sustain overhang during DAW/synth playback."
        ),
    )
    parser.add_argument(
        "--finger-release",
        action="store_true",
        help=(
            "Decode playable finger-release (raw key-up) note durations from the auxiliary "
            "key_frame and key_offset heads instead of sustain-extended acoustic durations "
            "(calibrated preset: onset=0.40, key_offset=0.15, key_frame=0.30, ocf=0, min_gap=1, "
            "pedal_extend=None). Pair with --emit-pedal-cc to include CC64 sustain pedal events. "
            "Requires a checkpoint trained with --finger-release-head."
        ),
    )
    parser.add_argument("--checkpoint", help="Path to the model checkpoints directory.", type=Path, default=default_checkpoint)
    parser.add_argument("--validation", action="store_true", help="Instruct the CLI to expect a directory and calculate the validation loss", default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.validation and args.finger_release:
        parser.error("--finger-release is only supported for audio-to-MIDI inference (cannot be combined with --validation).")

    # Access the input file path from the parsed arguments
    input_file = args.input_file

    model, state = load_newest_checkpoint(args.checkpoint)
    if args.finger_release:
        require_finger_release_head(model)

    if args.validation:
        # Calculate and report the validation loss for the directory
        print(f"Calculating validation loss for {input_file}")
        rope_freqs = precompute_frequencies(
            get_model_attention_size(model),
            get_model_rope_length(model),
        )
        window_size = int(MODEL_AUDIO_LENGTH * AudioToMidiDatasetLoader.SAMPLE_RATE)
        pred_probs = model.predict(state, jnp.zeros((2, window_size), jnp.float32), rope_freqs)[1]
        num_model_output_frames = pred_probs.frame.shape[0]
        # print(f"Model output frames: {num_model_output_frames}")
        loss_map = compute_testset_loss(
            model,
            state,
            rope_freqs,
            input_file,
            num_model_output_frames,
        )
        losses = np.stack([v["loss"] for v in loss_map.values()])
        mir_list = [v["mir_eval"] for v in loss_map.values() if v.get("mir_eval") is not None]
        if mir_list:
            agg = aggregate_metrics(mir_list)
            print(agg.format_summary("mir_eval:"))
        print("Average loss: ", np.mean(losses))
        return

    # Infer a single file using hop-aligned overlap (0.5 s = 25 frames at 50 fps) and exact tail trimming
    overlap = 0.5
    sample_rate = get_model_sample_rate(model)
    audio_samples = modelutil.load_full_audio(str(input_file), sample_rate)
    valid_samples = int(audio_samples.shape[1])
    window_size = round(MODEL_AUDIO_LENGTH * sample_rate)
    overlap_samples = round(overlap * sample_rate)
    step = window_size - overlap_samples
    n_windows = max(1, math.ceil((valid_samples - overlap_samples) / step))
    windows = []
    for i in range(n_windows):
        chunk = audio_samples[:, i * step : i * step + window_size]
        if chunk.shape[1] < window_size:
            chunk = jnp.pad(chunk, ((0, 0), (0, window_size - chunk.shape[1])), constant_values=(0, 0))
        windows.append(chunk)
    windowed_samples = jnp.stack(windows)
    window_duration = MODEL_AUDIO_LENGTH
    _probs, stitched_probs, duration_per_frame = predict_and_stitch(
        model,
        state,
        windowed_samples,
        window_duration,
        overlap=overlap,
        valid_samples=valid_samples,
        sample_rate=sample_rate,
        include_finger_release=args.finger_release,
    )

    print(f"Frame count: {stitched_probs.shape[0]}")
    stitched_np = np.asarray(stitched_probs, dtype=np.float32)
    if args.finger_release:
        decoded = decode_finger_release_probs(stitched_np, duration_per_frame=duration_per_frame)
        plot_probs = build_finger_release_packed_probs(stitched_np)
    else:
        decoded = decode_packed_probs(stitched_np, duration_per_frame=duration_per_frame)
        plot_probs = stitched_np
    print(f"Decoded {len(decoded.notes)} notes, {len(decoded.pedals)} pedal events")

    if args.midi:
        write_midi_file(
            decoded.notes,
            duration_per_frame,
            args.midi,
            pedal_events=decoded.pedals if args.emit_pedal_cc else None,
        )

    if plot_probs.shape[0] > 0:
        plot_output_probs("Inferred probs", duration_per_frame, plot_probs)
        plt.show(block=True)

    return

if __name__ == "__main__":
    # os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    jax.threefry_partitionable(True)

    # with jax.profiler.trace("/tmp/jax-trace", create_perfetto_link=True):
    main()
