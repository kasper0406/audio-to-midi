"""Standalone evaluation CLI using standard ``mir_eval.transcription`` metrics.

Runs a saved checkpoint over a dataset directory (SwiftMidiBouncer audio + CSV
layout) and reports:
- Note Onset P / R / F1 (50 ms tolerance) — primary metric
- Note Onset + Offset P / R / F1 (offset ratio 0.2, min 50 ms)
- Note Onset + Offset + Velocity P / R / F1 (when velocity predictions are available)
- Frame-level P / R / F1 (88 piano keys)
- Legacy ``hit_rate`` for continuity with earlier runs
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import glob
import inspect
import json
import math
import multiprocessing
import os
from pathlib import Path
import signal
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from eval_metrics import (
    DEFAULT_OFFSET_MIN_TOLERANCE,
    DEFAULT_OFFSET_RATIO,
    DEFAULT_ONSET_TOLERANCE,
    NoteList,
    TranscriptionMetrics,
    aggregate_metrics,
    decode_packed_with_backend,
    init_prefetch_worker,
    load_full_audio_fallback as _load_full_audio_fallback,
    load_notes_from_csv,
    normalize_stereo_rms as _normalize_stereo_rms,
    score_stitched_probs,
)
from labels import (
    DecodeConfig,
    DecodedTranscription,
    PACKED_HEAD_DIM,
    VALID_VELOCITY_READOUTS,
    validate_decode_config,
)

_IS_MAIN_PROCESS = multiprocessing.current_process().name == "MainProcess"

if _IS_MAIN_PROCESS:
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    from audio_to_midi_dataset import AudioToMidiDatasetLoader, MODEL_AUDIO_LENGTH
    from infer import (
        compute_stitch_layout,
        get_model_attention_size,
        get_model_rope_length,
        get_model_sample_rate,
        load_newest_checkpoint,
        stitch_output_probs,
    )
    from maestro_dataset import is_maestro_dir, load_maestro_metadata, parse_midi_file
    from model import model_config
    from rope import precompute_frequencies
    import modelutil

    DEFAULT_SAMPLE_RATE: int = AudioToMidiDatasetLoader.SAMPLE_RATE
    DEFAULT_WINDOW_DURATION: float = MODEL_AUDIO_LENGTH
else:
    # Spawned multiprocessing workers (whether launched from `python evaluate.py` or from
    # an external script importing `evaluate`) skip JAX/CUDA imports so CPU prefetch and
    # scoring workers never initialize JAX or allocate GPU memory.
    DEFAULT_SAMPLE_RATE = 16000
    DEFAULT_WINDOW_DURATION = 5.0

SUPPORTED_AUDIO_EXTENSIONS = (".aif", ".aac", ".wav", ".flac")
DEFAULT_EVAL_BATCH_SIZE = 16
DEFAULT_CLI_EVAL_WORKERS = 4
VALID_DECODERS = ("python", "rust")


def _validate_batch_size(batch_size: int) -> int:
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)):
        raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
    val = int(batch_size)
    if val <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size!r}")
    return val


def _validate_eval_workers(eval_workers: int) -> int:
    if isinstance(eval_workers, (bool, np.bool_)) or not isinstance(eval_workers, (int, np.integer)):
        raise ValueError(f"eval_workers must be a non-negative int, got {eval_workers!r}")
    val = int(eval_workers)
    if val < 0:
        raise ValueError(f"eval_workers must be >= 0, got {eval_workers!r}")
    return val


def _predict_window_batch(model, state, windows, rope_freqs):
    return jax.vmap(model.predict, in_axes=(None, 0, None))(state, windows, rope_freqs)


if _IS_MAIN_PROCESS:
    _predict_window_batch = eqx.filter_jit(_predict_window_batch)


def predict_and_stitch(
    model,
    state,
    windows: np.ndarray,
    window_duration: float,
    overlap: float = 0.0,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    *,
    valid_samples: Optional[int] = None,
    sample_rate: Optional[int] = None,
):
    """Batched variant of ``infer.predict_and_stitch`` returning ``(probs, stitched_probs, dpf)``.

    Runs the model over fixed-size ``batch_size`` chunks of windows (zero-padding any partial
    chunk — including short recordings with fewer than ``batch_size`` windows — and slicing
    back to the valid window count) so XLA compiles a single batch shape across the entire
    evaluation run while maintaining float32 numerical parity (tested to ``rtol=1e-5, atol=1e-5``)
    across batch sizes.
    """
    if windows.shape[0] == 0:
        raise ValueError("Expected at least one audio window")
    chunk_size = _validate_batch_size(batch_size)
    rope_len = get_model_rope_length(model, window_samples=int(windows.shape[-1]))
    rope_freqs = precompute_frequencies(get_model_attention_size(model), rope_len)
    chunks = []
    for start in range(0, windows.shape[0], chunk_size):
        chunk = windows[start : start + chunk_size]
        num_valid = chunk.shape[0]
        if num_valid < chunk_size:
            padding = np.zeros((chunk_size - num_valid, *chunk.shape[1:]), dtype=chunk.dtype)
            chunk = np.concatenate([chunk, padding], axis=0)
        _logits, probs = _predict_window_batch(model, state, jnp.asarray(chunk), rope_freqs)
        packed_probs = probs.to_packed()
        chunks.append(np.asarray(packed_probs, dtype=np.float32)[:num_valid])
    probs = np.concatenate(chunks, axis=0)
    duration_per_frame = window_duration / probs.shape[1]
    if valid_samples is not None:
        window_samples = int(windows.shape[-1])
        sr = int(sample_rate) if sample_rate is not None else int(round(window_samples / window_duration))
        overlap_samples = int(round(overlap * sr))
        window_frame_starts, valid_frames = compute_stitch_layout(
            num_windows=int(probs.shape[0]),
            frames_per_window=int(probs.shape[1]),
            window_samples=window_samples,
            overlap_samples=overlap_samples,
            valid_samples=valid_samples,
        )
        stitched = stitch_output_probs(
            probs,
            duration_per_frame,
            overlap,
            valid_frames=valid_frames,
            window_frame_starts=window_frame_starts,
        )
    else:
        stitched = stitch_output_probs(probs, duration_per_frame, overlap)
    return probs, stitched, duration_per_frame


def discover_dataset_samples(dataset_dir: Path) -> List[Tuple[str, Path, Path]]:
    """Find ``(sample_name, audio_path, csv_path)`` entries under ``dataset_dir``."""
    root = Path(dataset_dir)
    audio_by_name: Dict[str, Path] = {}
    for ext in SUPPORTED_AUDIO_EXTENSIONS:
        for path_str in sorted(glob.glob(f"{root}/**/*{ext}", recursive=True)):
            p = Path(path_str)
            rel = str(p.relative_to(root).with_suffix(""))
            audio_by_name.setdefault(rel, p)

    csv_by_name: Dict[str, Path] = {}
    for path_str in sorted(glob.glob(f"{root}/**/*.csv", recursive=True)):
        p = Path(path_str)
        if p.name.endswith(".pedal.csv"):
            continue
        rel = str(p.relative_to(root).with_suffix(""))
        csv_by_name[rel] = p

    missing_csv = sorted(set(audio_by_name) - set(csv_by_name))
    missing_audio = sorted(set(csv_by_name) - set(audio_by_name))
    if missing_csv or missing_audio:
        raise ValueError(
            f"Mismatched audio and CSV annotations in {root}: "
            f"audio_without_csv={missing_csv[:5]}, csv_without_audio={missing_audio[:5]}"
        )

    return [(name, audio_by_name[name], csv_by_name[name]) for name in sorted(audio_by_name)]


def slice_audio_windows(
    audio_samples: np.ndarray,
    sample_rate: int,
    window_duration: float = DEFAULT_WINDOW_DURATION,
    overlap: float = 0.5,
) -> Tuple[np.ndarray, float]:
    """Slice ``(2, N)`` stereo audio into ``(num_windows, 2, window_samples)``."""
    window_size = round(window_duration * sample_rate)
    overlap_samples = round(overlap * sample_rate)
    step = window_size - overlap_samples
    if step <= 0:
        raise ValueError(f"overlap ({overlap}s) must be smaller than window_duration ({window_duration}s)")

    n_windows = max(1, math.ceil((audio_samples.shape[1] - overlap_samples) / step))
    windows = []
    for i in range(n_windows):
        chunk = audio_samples[:, i * step : i * step + window_size]
        if chunk.shape[1] < window_size:
            chunk = np.pad(chunk, ((0, 0), (0, window_size - chunk.shape[1])), mode="constant")
        windows.append(chunk)
    return np.stack(windows, axis=0).astype(np.float32), window_duration


def _validate_decode_config(cfg: DecodeConfig) -> DecodeConfig:
    """Validate all thresholds and decoder options in ``DecodeConfig``."""
    return validate_decode_config(cfg)


def _validate_decoder(decoder: str) -> str:
    if decoder not in VALID_DECODERS:
        raise ValueError(f"decoder must be one of {VALID_DECODERS}, got {decoder!r}")
    return decoder


def _runner_accepts_kwarg(fn: Callable, kwarg: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if kwarg in params:
        return params[kwarg].kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def coerce_stereo_audio_array(
    audio: np.ndarray,
    *,
    normalize: bool = False,
) -> np.ndarray:
    """Validate and coerce an in-memory audio array to ``(2, N)`` float32 stereo."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        stereo = np.stack([arr, arr], axis=0)
    elif arr.ndim == 2 and arr.shape[0] == 1:
        stereo = np.ascontiguousarray(np.concatenate([arr, arr], axis=0), dtype=np.float32)
    elif arr.ndim == 2 and arr.shape[0] == 2:
        stereo = np.ascontiguousarray(arr, dtype=np.float32)
    else:
        raise ValueError(f"Expected audio array of shape (N,), (1, N), or (2, N), got {arr.shape}")
    if normalize:
        return _normalize_stereo_rms(stereo)
    return stereo


def predict_stitched_audio_array(
    model,
    state,
    audio: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    window_duration: float = DEFAULT_WINDOW_DURATION,
    overlap: float = 0.5,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    predict_fn: Optional[Callable] = None,
    normalize_audio: bool = False,
) -> Tuple[np.ndarray, float, int]:
    """Slice an in-memory audio array into windows, run inference, stitch, and trim tail padding.

    Returns ``(stitched_probs_np, duration_per_frame, valid_samples)``.
    """
    batch_size_int = _validate_batch_size(batch_size)
    stereo = coerce_stereo_audio_array(audio, normalize=normalize_audio)
    valid_samples = int(stereo.shape[1])
    if valid_samples == 0:
        return np.zeros((0, PACKED_HEAD_DIM), dtype=np.float32), float(window_duration) / 250.0, 0

    windows, win_dur = slice_audio_windows(
        stereo, sample_rate, window_duration=window_duration, overlap=overlap
    )

    runner = predict_fn or predict_and_stitch
    extra_kwargs = {}
    if _runner_accepts_kwarg(runner, "valid_samples"):
        extra_kwargs["valid_samples"] = valid_samples
    if _runner_accepts_kwarg(runner, "sample_rate"):
        extra_kwargs["sample_rate"] = sample_rate
    if _runner_accepts_kwarg(runner, "batch_size"):
        extra_kwargs["batch_size"] = batch_size_int
    _individual_probs, stitched_probs, duration_per_frame = runner(
        model, state, windows, win_dur, overlap=overlap, **extra_kwargs
    )
    stitched_probs_np = np.asarray(stitched_probs, dtype=np.float32)
    dpf = float(duration_per_frame)
    if dpf > 0.0 and sample_rate > 0:
        hop_samples = dpf * float(sample_rate)
        valid_frames = max(1, int(math.floor(valid_samples / hop_samples + 0.5)))
        if stitched_probs_np.shape[0] > valid_frames:
            stitched_probs_np = stitched_probs_np[:valid_frames]
    return stitched_probs_np, dpf, valid_samples


def decode_audio_array(
    model,
    state,
    audio: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    window_duration: float = DEFAULT_WINDOW_DURATION,
    overlap: float = 0.5,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    decode_config: Optional[DecodeConfig] = None,
    decoder: str = "python",
    predict_fn: Optional[Callable] = None,
    normalize_audio: bool = False,
) -> Tuple[DecodedTranscription, float, int]:
    """Run stitched inference and factored decoding on an in-memory audio array."""
    active_decode_config = _validate_decode_config(
        decode_config if decode_config is not None else DecodeConfig()
    )
    active_decoder = _validate_decoder(decoder)
    stitched_probs_np, dpf, valid_samples = predict_stitched_audio_array(
        model,
        state,
        audio,
        sample_rate=sample_rate,
        window_duration=window_duration,
        overlap=overlap,
        batch_size=batch_size,
        predict_fn=predict_fn,
        normalize_audio=normalize_audio,
    )
    decoded = decode_packed_with_backend(
        stitched_probs_np,
        duration_per_frame=dpf,
        config=active_decode_config,
        decoder=active_decoder,
    )
    return decoded, dpf, valid_samples


def evaluate_audio_array(
    model,
    state,
    audio: np.ndarray,
    ref_notes: NoteList,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    window_duration: float = DEFAULT_WINDOW_DURATION,
    overlap: float = 0.5,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    include_velocity: bool = False,
    onset_tolerance: float = DEFAULT_ONSET_TOLERANCE,
    offset_ratio: float = DEFAULT_OFFSET_RATIO,
    offset_min_tolerance: float = DEFAULT_OFFSET_MIN_TOLERANCE,
    decode_config: Optional[DecodeConfig] = None,
    decoder: str = "python",
    predict_fn: Optional[Callable] = None,
    normalize_audio: bool = False,
) -> TranscriptionMetrics:
    """Run inference on an in-memory stereo/mono audio array and evaluate against ``ref_notes``."""
    active_decode_config = _validate_decode_config(
        decode_config if decode_config is not None else DecodeConfig()
    )
    active_decoder = _validate_decoder(decoder)
    stitched_probs_np, dpf, _valid_samples = predict_stitched_audio_array(
        model,
        state,
        audio,
        sample_rate=sample_rate,
        window_duration=window_duration,
        overlap=overlap,
        batch_size=batch_size,
        predict_fn=predict_fn,
        normalize_audio=normalize_audio,
    )
    return score_stitched_probs(
        stitched_probs_np,
        dpf,
        ref_notes,
        decode_config=active_decode_config,
        decoder=active_decoder,
        include_velocity=include_velocity,
        onset_tolerance=onset_tolerance,
        offset_ratio=offset_ratio,
        offset_min_tolerance=offset_min_tolerance,
    )


def evaluate_sample(
    model,
    state,
    audio_path: Path,
    ref_notes: NoteList,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    window_duration: float = DEFAULT_WINDOW_DURATION,
    overlap: float = 0.5,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    include_velocity: bool = False,
    onset_tolerance: float = DEFAULT_ONSET_TOLERANCE,
    offset_ratio: float = DEFAULT_OFFSET_RATIO,
    offset_min_tolerance: float = DEFAULT_OFFSET_MIN_TOLERANCE,
    decode_config: Optional[DecodeConfig] = None,
    decoder: str = "python",
    predict_fn: Optional[Callable] = None,
) -> TranscriptionMetrics:
    """Run inference on a single audio file and evaluate against ``ref_notes``."""
    active_decode_config = _validate_decode_config(
        decode_config if decode_config is not None else DecodeConfig()
    )
    active_decoder = _validate_decoder(decoder)
    audio = _load_full_audio_fallback(audio_path, sample_rate)
    return evaluate_audio_array(
        model,
        state,
        audio,
        ref_notes,
        sample_rate=sample_rate,
        window_duration=window_duration,
        overlap=overlap,
        batch_size=batch_size,
        include_velocity=include_velocity,
        onset_tolerance=onset_tolerance,
        offset_ratio=offset_ratio,
        offset_min_tolerance=offset_min_tolerance,
        decode_config=active_decode_config,
        decoder=active_decoder,
        predict_fn=predict_fn,
        normalize_audio=False,
    )


def _terminate_pool_processes(
    pool: ProcessPoolExecutor,
    *,
    kill_process_groups: bool = False,
) -> None:
    """Forcibly terminate and reap worker processes (and optionally their process groups)."""
    processes = list((getattr(pool, "_processes", None) or {}).values())
    result_queue = getattr(pool, "_result_queue", None)
    call_queue = getattr(pool, "_call_queue", None)
    pool.shutdown(wait=False, cancel_futures=True)
    for proc in processes:
        pid = proc.pid
        if (
            kill_process_groups
            and pid is not None
            and hasattr(os, "killpg")
            and hasattr(os, "getpgid")
            and hasattr(os, "getpgrp")
        ):
            try:
                if os.getpgid(pid) == pid and pid != os.getpgrp():
                    os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        if proc.is_alive():
            proc.terminate()
    for proc in processes:
        proc.join(timeout=1.0)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=1.0)
    # Close parent-held pipe ends after all workers are reaped so _ExecutorManagerThread
    # (blocked in result_queue._reader.recv() on a partial write) or call_queue's feeder
    # thread receives immediate EOF / BrokenPipeError instead of hanging at atexit.
    if result_queue is not None:
        writer = getattr(result_queue, "_writer", None)
        if writer is not None:
            try:
                writer.close()
            except OSError:
                pass
    if call_queue is not None:
        reader = getattr(call_queue, "_reader", None)
        if reader is not None:
            try:
                reader.close()
            except OSError:
                pass
        if hasattr(call_queue, "cancel_join_thread"):
            try:
                call_queue.cancel_join_thread()
            except Exception:
                pass


def _evaluate_items(
    model,
    state,
    items: Sequence[Tuple[str, Path, Callable[[], NoteList]]],
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    window_duration: float = DEFAULT_WINDOW_DURATION,
    overlap: float = 0.5,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    eval_workers: int = 0,
    include_velocity: bool = False,
    onset_tolerance: float = DEFAULT_ONSET_TOLERANCE,
    offset_ratio: float = DEFAULT_OFFSET_RATIO,
    offset_min_tolerance: float = DEFAULT_OFFSET_MIN_TOLERANCE,
    decode_config: Optional[DecodeConfig] = None,
    decoder: str = "python",
    predict_fn: Optional[Callable] = None,
) -> Tuple[TranscriptionMetrics, Dict[str, TranscriptionMetrics]]:
    """Evaluate ordered ``(sample_name, audio_path, ref_loader)`` items.

    At matched ``batch_size``, ``eval_workers > 0`` produces bit-exact ``TranscriptionMetrics``
    and identical ``per_sample`` ordering to ``eval_workers == 0``.
    """
    active_decode_config = _validate_decode_config(
        decode_config if decode_config is not None else DecodeConfig()
    )
    active_decoder = _validate_decoder(decoder)
    batch_size_int = _validate_batch_size(batch_size)
    workers_int = _validate_eval_workers(eval_workers)

    per_sample: Dict[str, TranscriptionMetrics] = {}
    if workers_int == 0 or len(items) <= 1:
        for sample_name, audio_path, ref_loader in items:
            ref_notes = ref_loader()
            metrics = evaluate_sample(
                model,
                state,
                audio_path,
                ref_notes,
                sample_rate=sample_rate,
                window_duration=window_duration,
                overlap=overlap,
                batch_size=batch_size_int,
                include_velocity=include_velocity,
                onset_tolerance=onset_tolerance,
                offset_ratio=offset_ratio,
                offset_min_tolerance=offset_min_tolerance,
                decode_config=active_decode_config,
                decoder=active_decoder,
                predict_fn=predict_fn,
            )
            per_sample[sample_name] = metrics
        return aggregate_metrics(list(per_sample.values())), per_sample

    if active_decoder == "rust" and not hasattr(modelutil, "decode_factored_events_rust"):
        raise RuntimeError(
            "decoder='rust' requested, but compiled modelutil.decode_factored_events_rust is unavailable"
        )

    score_workers = min(workers_int, len(items))
    io_workers = min(score_workers, 4)
    prefetch_limit = min(len(items), max(2, io_workers))
    max_in_flight_scores = max(2, score_workers * 2)
    mp_ctx = multiprocessing.get_context("spawn")

    # Run audio prefetch in JAX-free spawned processes with their own process groups so any
    # blocked decoder subprocess (e.g. ffprobe/ffmpeg on a broken file) is cleanly killed on error.
    io_pool = ProcessPoolExecutor(
        max_workers=io_workers,
        mp_context=mp_ctx,
        initializer=init_prefetch_worker,
    )
    score_pool = ProcessPoolExecutor(max_workers=score_workers, mp_context=mp_ctx)
    io_queue: deque = deque()
    pending_scores: deque = deque()
    next_to_submit = 0
    failed = False
    try:
        while next_to_submit < len(items) and len(io_queue) < prefetch_limit:
            s_name, a_path, r_loader = items[next_to_submit]
            io_queue.append(
                (s_name, r_loader, io_pool.submit(_load_full_audio_fallback, a_path, sample_rate))
            )
            next_to_submit += 1

        while io_queue:
            sample_name, ref_loader, io_fut = io_queue.popleft()
            if next_to_submit < len(items):
                s_name, a_path, r_loader = items[next_to_submit]
                io_queue.append(
                    (s_name, r_loader, io_pool.submit(_load_full_audio_fallback, a_path, sample_rate))
                )
                next_to_submit += 1

            audio = io_fut.result()
            ref_notes = ref_loader()

            stitched_probs_np, dpf, _valid_samples = predict_stitched_audio_array(
                model,
                state,
                audio,
                sample_rate=sample_rate,
                window_duration=window_duration,
                overlap=overlap,
                batch_size=batch_size_int,
                predict_fn=predict_fn,
                normalize_audio=False,
            )
            del audio
            probs_snapshot = np.array(stitched_probs_np, dtype=np.float32, copy=True)
            del stitched_probs_np

            score_fut = score_pool.submit(
                score_stitched_probs,
                probs_snapshot,
                dpf,
                ref_notes,
                decode_config=active_decode_config,
                decoder=active_decoder,
                include_velocity=include_velocity,
                onset_tolerance=onset_tolerance,
                offset_ratio=offset_ratio,
                offset_min_tolerance=offset_min_tolerance,
            )
            pending_scores.append((sample_name, score_fut))
            del probs_snapshot
            if len(pending_scores) >= max_in_flight_scores:
                done_name, done_fut = pending_scores.popleft()
                per_sample[done_name] = done_fut.result()

        while pending_scores:
            done_name, done_fut = pending_scores.popleft()
            per_sample[done_name] = done_fut.result()
    except BaseException:
        failed = True
        for _, _, fut in io_queue:
            fut.cancel()
        for _, fut in pending_scores:
            fut.cancel()
        raise
    finally:
        if failed:
            _terminate_pool_processes(io_pool, kill_process_groups=True)
            _terminate_pool_processes(score_pool)
        else:
            io_pool.shutdown(wait=True)
            score_pool.shutdown(wait=True)

    summary = aggregate_metrics(list(per_sample.values()))
    return summary, per_sample


def evaluate_dataset(
    model,
    state,
    dataset_dir: Path,
    *,
    overlap: float = 0.5,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    eval_workers: int = 0,
    include_velocity: bool = False,
    apply_sustain: bool = True,
    max_samples: Optional[int] = None,
    onset_tolerance: float = DEFAULT_ONSET_TOLERANCE,
    offset_ratio: float = DEFAULT_OFFSET_RATIO,
    offset_min_tolerance: float = DEFAULT_OFFSET_MIN_TOLERANCE,
    decode_config: Optional[DecodeConfig] = None,
    decoder: str = "python",
    predict_fn: Optional[Callable] = None,
) -> Tuple[TranscriptionMetrics, Dict[str, TranscriptionMetrics]]:
    """Evaluate a checkpoint over a SwiftMidiBouncer-layout dataset directory.

    By default ``apply_sustain=True``, extending reference note offsets using inline pedal
    rows or companion ``.pedal.csv`` sidecars when present (a no-op on pedal-free 4-column
    CSVs), matching Rust training targets and MAESTRO evaluation.
    """
    resolved_decode_config = (
        _validate_decode_config(decode_config)
        if decode_config is not None
        else (DecodeConfig() if apply_sustain else DecodeConfig(pedal_extend_threshold=None))
    )
    _validate_decoder(decoder)
    _validate_batch_size(batch_size)
    _validate_eval_workers(eval_workers)
    samples = discover_dataset_samples(dataset_dir)
    if max_samples is not None:
        samples = samples[:max_samples]

    items = [
        (
            sample_name,
            audio_path,
            lambda p=csv_path: load_notes_from_csv(p, include_velocity=True, apply_sustain=apply_sustain),
        )
        for sample_name, audio_path, csv_path in samples
    ]
    return _evaluate_items(
        model,
        state,
        items,
        overlap=overlap,
        batch_size=batch_size,
        eval_workers=eval_workers,
        include_velocity=include_velocity,
        onset_tolerance=onset_tolerance,
        offset_ratio=offset_ratio,
        offset_min_tolerance=offset_min_tolerance,
        decode_config=resolved_decode_config,
        decoder=decoder,
        predict_fn=predict_fn,
    )


def evaluate_maestro_split(
    model,
    state,
    maestro_dir: Path,
    *,
    split: str = "test",
    overlap: float = 0.5,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    eval_workers: int = 0,
    include_velocity: bool = False,
    apply_sustain: bool = True,
    max_samples: Optional[int] = None,
    onset_tolerance: float = DEFAULT_ONSET_TOLERANCE,
    offset_ratio: float = DEFAULT_OFFSET_RATIO,
    offset_min_tolerance: float = DEFAULT_OFFSET_MIN_TOLERANCE,
    decode_config: Optional[DecodeConfig] = None,
    decoder: str = "python",
    metadata_file: Optional[Path] = None,
    predict_fn: Optional[Callable] = None,
) -> Tuple[TranscriptionMetrics, Dict[str, TranscriptionMetrics]]:
    """Evaluate a checkpoint over a MAESTRO v3.0.0 split (default: ``test``).

    By default ``apply_sustain=True``, extending reference note offsets while the sustain pedal
    (CC64 >= 64) is held, matching standard published MAESTRO evaluation (Onsets & Frames /
    Kong et al.). Pass ``apply_sustain=False`` to evaluate against raw MIDI note-off offsets.
    """
    resolved_decode_config = (
        _validate_decode_config(decode_config)
        if decode_config is not None
        else (DecodeConfig() if apply_sustain else DecodeConfig(pedal_extend_threshold=None))
    )
    _validate_decoder(decoder)
    _validate_batch_size(batch_size)
    _validate_eval_workers(eval_workers)
    entries = load_maestro_metadata(maestro_dir, split=split, metadata_file=metadata_file)
    if max_samples is not None:
        entries = entries[:max_samples]

    items = [
        (
            entry.entry_id,
            entry.audio_path,
            lambda p=entry.midi_path: parse_midi_file(p).to_note_list(
                apply_sustain=apply_sustain, include_velocity=True
            ),
        )
        for entry in entries
    ]
    return _evaluate_items(
        model,
        state,
        items,
        overlap=overlap,
        batch_size=batch_size,
        eval_workers=eval_workers,
        include_velocity=include_velocity,
        onset_tolerance=onset_tolerance,
        offset_ratio=offset_ratio,
        offset_min_tolerance=offset_min_tolerance,
        decode_config=resolved_decode_config,
        decoder=decoder,
        predict_fn=predict_fn,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    default_checkpoint = Path(__file__).resolve().parent / "audio_to_midi_checkpoints"
    parser = argparse.ArgumentParser(
        description="Evaluate an audio-to-midi checkpoint with standard mir_eval metrics."
    )
    parser.add_argument(
        "dataset_dir",
        type=Path,
        help="Path to dataset directory (SwiftMidiBouncer audio+CSV or MAESTRO v3.0.0).",
    )
    parser.add_argument(
        "--dataset-format",
        choices=("auto", "bouncer", "maestro"),
        default="auto",
        help="Dataset layout format (default: auto-detect MAESTRO metadata CSV/JSON).",
    )
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test"),
        default="test",
        help="MAESTRO split to evaluate (default: test; ignored for SwiftMidiBouncer).",
    )
    parser.add_argument(
        "--apply-sustain",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Extend reference note offsets using the sustain pedal (CC64 >= 64) for both "
            "MAESTRO and CSV/bouncer datasets (when pedal annotations exist), matching standard "
            "Onsets & Frames / Kong et al. evaluation "
            "(default: enabled; pass --no-apply-sustain for raw note-off offsets)."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=default_checkpoint,
        help="Path to the model checkpoint directory.",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.5,
        help="Window overlap in seconds for stitched inference (default: 0.5).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_EVAL_BATCH_SIZE,
        help=(
            "Fixed window batch size per XLA inference call; partial chunks are zero-padded "
            f"to avoid recompilation on short recordings (default: {DEFAULT_EVAL_BATCH_SIZE})."
        ),
    )
    parser.add_argument(
        "--eval-workers",
        type=int,
        default=DEFAULT_CLI_EVAL_WORKERS,
        help=(
            "Number of CPU worker processes for pipelined decoding and mir_eval scoring "
            "(also enables bounded background audio prefetching; 0 runs serially; "
            f"default: {DEFAULT_CLI_EVAL_WORKERS})."
        ),
    )
    parser.add_argument(
        "--include-velocity",
        action="store_true",
        help="Compute onset+offset+velocity F1 (enable once velocity predictions are supported).",
    )
    parser.add_argument(
        "--onset-tolerance",
        type=float,
        default=DEFAULT_ONSET_TOLERANCE,
        help="Onset tolerance in seconds (default: 0.05).",
    )
    parser.add_argument(
        "--offset-ratio",
        type=float,
        default=DEFAULT_OFFSET_RATIO,
        help="Offset tolerance ratio (default: 0.2).",
    )
    parser.add_argument(
        "--offset-min-tolerance",
        type=float,
        default=DEFAULT_OFFSET_MIN_TOLERANCE,
        help="Minimum offset tolerance in seconds (default: 0.05).",
    )
    parser.add_argument(
        "--onset-threshold",
        type=float,
        default=None,
        help=(
            f"Onset probability threshold in (0, 1) for factored decoding "
            f"(default: {DecodeConfig.onset_threshold})."
        ),
    )
    parser.add_argument(
        "--offset-threshold",
        type=float,
        default=None,
        help=(
            f"Offset probability threshold in (0, 1) for factored decoding "
            f"(default: {DecodeConfig.offset_threshold})."
        ),
    )
    parser.add_argument(
        "--frame-threshold",
        type=float,
        default=None,
        help=(
            f"Frame probability threshold in (0, 1) for factored decoding "
            f"(default: {DecodeConfig.frame_threshold})."
        ),
    )
    parser.add_argument(
        "--min-gap-frames",
        type=int,
        default=None,
        help=(
            f"Consecutive below-threshold frames required before closing a note via frame drop "
            f"(default: {DecodeConfig.min_gap_frames})."
        ),
    )
    parser.add_argument(
        "--velocity-readout",
        choices=VALID_VELOCITY_READOUTS,
        default=None,
        help=(
            f"Velocity readout mode for factored decoding "
            f"(default: {DecodeConfig.velocity_readout})."
        ),
    )
    parser.add_argument(
        "--pedal-extend-threshold",
        type=float,
        default=None,
        help=(
            "Optional sustain-pedal frame threshold in (0, 1) to extend note offsets "
            f"ending inside a pedal hold to pedal release (default: {DecodeConfig.pedal_extend_threshold}; "
            "pass --no-pedal-extend to disable)."
        ),
    )
    parser.add_argument(
        "--no-pedal-extend",
        action="store_true",
        help="Disable sustain-pedal note offset extension (overrides default pedal_extend_threshold).",
    )
    parser.add_argument(
        "--offset-confirm-frame-threshold",
        type=float,
        default=None,
        help=(
            "Frame-activity threshold in (0, 1) for offset-peak confirmation hysteresis "
            f"(default: {DecodeConfig.offset_confirm_frame_threshold}; pass --offset-confirm-frames 0 to disable)."
        ),
    )
    parser.add_argument(
        "--offset-confirm-frames",
        type=int,
        default=None,
        help=(
            "Lookahead frames after an offset peak to check for sustained frame activity "
            f"(default: {DecodeConfig.offset_confirm_frames}; 0 disables offset hysteresis)."
        ),
    )
    parser.add_argument(
        "--decoder",
        choices=VALID_DECODERS,
        default="python",
        help="Factored decoder backend to use (default: python; rust uses modelutil.decode_factored_events_rust).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit evaluation to the first N samples (for quick checks).",
    )
    parser.add_argument(
        "--individual",
        action="store_true",
        help="Print per-piece mir_eval metrics.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write JSON evaluation results.",
    )
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    for flag, attr in (
        ("--onset-threshold", "onset_threshold"),
        ("--offset-threshold", "offset_threshold"),
        ("--frame-threshold", "frame_threshold"),
        ("--pedal-extend-threshold", "pedal_extend_threshold"),
        ("--offset-confirm-frame-threshold", "offset_confirm_frame_threshold"),
    ):
        value = getattr(args, attr)
        if value is not None and (not math.isfinite(value) or not (0.0 < value < 1.0)):
            parser.error(f"{flag} must be finite and in (0.0, 1.0), got {value}")
    if args.no_pedal_extend and args.pedal_extend_threshold is not None:
        parser.error("--no-pedal-extend cannot be combined with --pedal-extend-threshold")
    if args.min_gap_frames is not None and args.min_gap_frames < 0:
        parser.error(f"--min-gap-frames must be >= 0, got {args.min_gap_frames}")
    if args.offset_confirm_frames is not None and args.offset_confirm_frames < 0:
        parser.error(f"--offset-confirm-frames must be >= 0, got {args.offset_confirm_frames}")
    if args.batch_size <= 0:
        parser.error(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.eval_workers < 0:
        parser.error(f"--eval-workers must be >= 0, got {args.eval_workers}")
    return args


def build_decode_config(args: argparse.Namespace) -> DecodeConfig:
    defaults = DecodeConfig()
    apply_sustain = bool(getattr(args, "apply_sustain", True))
    no_pedal_extend = bool(getattr(args, "no_pedal_extend", False))
    pedal_extend_arg = getattr(args, "pedal_extend_threshold", None)
    if no_pedal_extend and pedal_extend_arg is not None:
        raise ValueError("--no-pedal-extend cannot be combined with --pedal-extend-threshold")
    if no_pedal_extend:
        resolved_pedal_extend: Optional[float] = None
    elif pedal_extend_arg is not None:
        resolved_pedal_extend = float(pedal_extend_arg)
    elif not apply_sustain:
        resolved_pedal_extend = None
    else:
        resolved_pedal_extend = defaults.pedal_extend_threshold
    return _validate_decode_config(
        DecodeConfig(
            onset_threshold=(
                defaults.onset_threshold if args.onset_threshold is None else float(args.onset_threshold)
            ),
            offset_threshold=(
                defaults.offset_threshold if args.offset_threshold is None else float(args.offset_threshold)
            ),
            frame_threshold=(
                defaults.frame_threshold if args.frame_threshold is None else float(args.frame_threshold)
            ),
            min_gap_frames=(
                defaults.min_gap_frames
                if getattr(args, "min_gap_frames", None) is None
                else int(args.min_gap_frames)
            ),
            velocity_readout=(
                defaults.velocity_readout
                if getattr(args, "velocity_readout", None) is None
                else str(args.velocity_readout)
            ),
            pedal_extend_threshold=resolved_pedal_extend,
            offset_confirm_frame_threshold=(
                defaults.offset_confirm_frame_threshold
                if getattr(args, "offset_confirm_frame_threshold", None) is None
                else float(args.offset_confirm_frame_threshold)
            ),
            offset_confirm_frames=(
                defaults.offset_confirm_frames
                if getattr(args, "offset_confirm_frames", None) is None
                else int(args.offset_confirm_frames)
            ),
        )
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    decode_config = build_decode_config(args)

    jax.threefry_partitionable(True)
    model, state = load_newest_checkpoint(args.checkpoint)

    use_maestro = args.dataset_format == "maestro" or (
        args.dataset_format == "auto" and is_maestro_dir(args.dataset_dir)
    )
    if use_maestro:
        summary, per_sample = evaluate_maestro_split(
            model,
            state,
            args.dataset_dir,
            split=args.split,
            overlap=args.overlap,
            batch_size=args.batch_size,
            eval_workers=args.eval_workers,
            include_velocity=args.include_velocity,
            apply_sustain=args.apply_sustain,
            max_samples=args.max_samples,
            onset_tolerance=args.onset_tolerance,
            offset_ratio=args.offset_ratio,
            offset_min_tolerance=args.offset_min_tolerance,
            decode_config=decode_config,
            decoder=args.decoder,
        )
    else:
        summary, per_sample = evaluate_dataset(
            model,
            state,
            args.dataset_dir,
            overlap=args.overlap,
            batch_size=args.batch_size,
            eval_workers=args.eval_workers,
            include_velocity=args.include_velocity,
            apply_sustain=args.apply_sustain,
            max_samples=args.max_samples,
            onset_tolerance=args.onset_tolerance,
            offset_ratio=args.offset_ratio,
            offset_min_tolerance=args.offset_min_tolerance,
            decode_config=decode_config,
            decoder=args.decoder,
        )

    if args.individual:
        for name, metrics in per_sample.items():
            print(metrics.format_summary(prefix=f"[{name}]"))

    offset_mode_desc = (
        "sustain-extended (CC64 >= 64)" if args.apply_sustain else "raw note-off (sustain off)"
    )
    if use_maestro:
        label = f"{args.dataset_dir} (MAESTRO split={args.split}, reference_offsets={offset_mode_desc})"
    else:
        label = f"{args.dataset_dir} (reference_offsets={offset_mode_desc})"
    print(f"Evaluated {len(per_sample)} sample(s) from {label}")
    print(summary.format_summary(prefix="Summary:"))

    if args.json_out is not None:
        payload = {
            "dataset_dir": str(args.dataset_dir),
            "dataset_format": "maestro" if use_maestro else "bouncer",
            "split": args.split if use_maestro else None,
            "apply_sustain": bool(args.apply_sustain),
            "reference_offset_mode": "sustain_extended" if args.apply_sustain else "raw_note_off",
            "decoder": args.decoder,
            "decode_config": {
                "onset_threshold": decode_config.onset_threshold,
                "offset_threshold": decode_config.offset_threshold,
                "frame_threshold": decode_config.frame_threshold,
                "min_gap_frames": decode_config.min_gap_frames,
                "velocity_readout": decode_config.velocity_readout,
                "pedal_extend_threshold": decode_config.pedal_extend_threshold,
                "offset_confirm_frame_threshold": decode_config.offset_confirm_frame_threshold,
                "offset_confirm_frames": decode_config.offset_confirm_frames,
            },
            "num_samples": len(per_sample),
            "summary": summary.to_dict(),
            "per_sample": {name: m.to_dict() for name, m in per_sample.items()},
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
