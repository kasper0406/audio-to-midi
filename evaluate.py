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
from concurrent.futures import ProcessPoolExecutor, wait as wait_futures
from contextlib import contextmanager
from dataclasses import dataclass, field
import glob
import inspect
import json
import math
import multiprocessing
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from eval_metrics import (
    DEFAULT_OFFSET_MIN_TOLERANCE,
    DEFAULT_OFFSET_RATIO,
    DEFAULT_ONSET_TOLERANCE,
    EvalProgress,
    EvaluationDiagnosticsReport,
    NoteList,
    SampleDiagnostics,
    TranscriptionMetrics,
    VALID_DECODERS,
    VALID_ENSEMBLE_MODES,
    add_decoder_cli_args,
    add_ensemble_cli_args,
    aggregate_metrics,
    aggregate_sample_diagnostics,
    coerce_stereo_audio_array,
    decode_packed_with_backend,
    init_prefetch_worker,
    load_full_audio_fallback as _load_full_audio_fallback,
    load_midi_cc64_frames,
    load_notes_from_csv,
    normalize_stereo_rms as _normalize_stereo_rms,
    pedal_events_to_cc64_frames,
    pool_warmup_noop,
    resolve_ensemble_cli_args,
    score_stitched_probs,
    score_stitched_probs_with_diagnostics,
    slice_audio_windows as _shared_slice_audio_windows,
    validate_decoder_cli_args,
)
from labels import (
    DecodeConfig,
    DecodedTranscription,
    PACKED_HEAD_DIM,
    PACKED_HEAD_WITH_KEY_RELEASE_DIM,
    PedalEvent as LabelPedalEvent,
    parse_events_csv,
    parse_midi_file as labels_parse_midi_file,
    validate_decode_config,
)

_IS_MAIN_PROCESS = multiprocessing.current_process().name == "MainProcess"

if _IS_MAIN_PROCESS:
    import jax
    import jax.numpy as jnp

    from audio_to_midi_dataset import AudioToMidiDatasetLoader, MODEL_AUDIO_LENGTH
    from infer import (
        VALID_EVAL_PRECISIONS,
        _predict_window_batch,
        _stitch_window_probs as _infer_stitch_window_probs,
        compute_stitch_layout,
        configure_jax_eval_cache,
        get_cached_rope_freqs,
        get_ensemble_size,
        get_model_attention_dtype_and_backend,
        get_model_attention_size,
        get_model_rope_length,
        load_checkpoint_for_inference,
        load_newest_checkpoint,
        model_has_finger_release_head,
        predict_and_stitch as _infer_predict_and_stitch,
        prepare_model_for_eval,
        resolve_model_eval_attention_impl,
        stitch_output_probs,
    )
    from maestro_dataset import is_maestro_dir, load_maestro_metadata, parse_midi_file
    import modelutil

    DEFAULT_SAMPLE_RATE: int = AudioToMidiDatasetLoader.SAMPLE_RATE
    DEFAULT_WINDOW_DURATION: float = MODEL_AUDIO_LENGTH
else:
    # Spawned multiprocessing workers (whether launched from `python evaluate.py` or from
    # an external script importing `evaluate`) skip JAX/CUDA imports so CPU prefetch and
    # scoring workers never initialize JAX or allocate GPU memory.
    DEFAULT_SAMPLE_RATE = 16000
    DEFAULT_WINDOW_DURATION = 5.0
    VALID_EVAL_PRECISIONS = ("auto", "bf16", "fp32")

SUPPORTED_AUDIO_EXTENSIONS = (".aif", ".aac", ".wav", ".flac")
DEFAULT_EVAL_BATCH_SIZE = 8
DEFAULT_CLI_EVAL_WORKERS = 4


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


def _stitch_window_probs(
    probs: np.ndarray,
    window_duration: float,
    overlap: float,
    *,
    valid_samples: Optional[int] = None,
    window_samples: Optional[int] = None,
    sample_rate: Optional[int] = None,
    trim_tail: bool = False,
) -> Tuple[np.ndarray, float]:
    """Stitch per-window probabilities into a recording timeline and optionally trim tail frames."""
    return _infer_stitch_window_probs(
        probs,
        window_duration,
        overlap,
        valid_samples=valid_samples,
        window_samples=window_samples,
        sample_rate=sample_rate,
        trim_tail=trim_tail,
        stitch_fn=stitch_output_probs,
    )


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
    include_finger_release: bool = False,
):
    """Batched variant of ``infer.predict_and_stitch`` returning ``(probs, stitched_probs, dpf)``."""
    chunk_size = _validate_batch_size(batch_size)
    return _infer_predict_and_stitch(
        model,
        state,
        windows,
        window_duration,
        overlap=overlap,
        valid_samples=valid_samples,
        sample_rate=sample_rate,
        batch_size=chunk_size,
        include_finger_release=include_finger_release,
        trim_tail=False,
        verbose=False,
        predict_batch_fn=_predict_window_batch,
        stitch_fn=stitch_output_probs,
    )


_DEFAULT_PREDICT_AND_STITCH = predict_and_stitch


def _can_use_packed_predictor(model: Any, predict_fn: Optional[Callable]) -> bool:
    """Return True when the real default model path is active and cross-clip packing is safe."""
    return (
        predict_fn is None
        and predict_and_stitch is _DEFAULT_PREDICT_AND_STITCH
        and model is not None
    )


@dataclass
class _PackedClipState:
    item: Any
    valid_samples: int
    total_windows: int
    window_duration: float
    window_samples: int
    collected_chunks: List[np.ndarray] = field(default_factory=list)
    collected_windows: int = 0


class PackedWindowPredictor:
    """Streaming cross-clip window packer for fixed-shape XLA inference without per-clip pad waste.

    Accumulates audio windows across consecutive clips into exact ``(batch_size, 2, window_samples)``
    GPU batches, dispatches each full batch immediately so RAM stays O(single piece + batch_size),
    stitches each clip with ``_stitch_window_probs`` as soon as its final window finishes, and emits
    ``(item, stitched_probs_np, duration_per_frame, valid_samples)`` in strict FIFO submission order.
    Only the single trailing remainder batch across the entire stream is zero-padded on ``flush()``.
    """

    def __init__(
        self,
        model,
        state,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        window_duration: float = DEFAULT_WINDOW_DURATION,
        overlap: float = 0.5,
        batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
        include_finger_release: bool = False,
    ) -> None:
        self.model = model
        self.state = state
        self.sample_rate = int(sample_rate)
        self.window_duration = float(window_duration)
        self.overlap = float(overlap)
        self.batch_size = _validate_batch_size(batch_size)
        self.include_finger_release = bool(include_finger_release)
        self._window_samples: Optional[int] = None
        self._rope_freqs: Any = None
        self._pending_windows: List[np.ndarray] = []
        self._pending_count: int = 0
        self._active_clips: deque[_PackedClipState] = deque()
        self.batches_executed: int = 0
        self.windows_processed: int = 0
        self.padded_windows: int = 0

    def _ensure_rope_freqs(self, window_samples: int):
        if self._rope_freqs is None or self._window_samples != window_samples:
            rope_len = get_model_rope_length(self.model, window_samples=int(window_samples))
            self._rope_freqs = get_cached_rope_freqs(
                get_model_attention_size(self.model), rope_len
            )
            self._window_samples = int(window_samples)
        return self._rope_freqs

    def _drain_ready_clips(self) -> List[Tuple[Any, np.ndarray, float, int]]:
        completed: List[Tuple[Any, np.ndarray, float, int]] = []
        while self._active_clips:
            head = self._active_clips[0]
            if head.total_windows == 0:
                self._active_clips.popleft()
                out_dim = (
                    PACKED_HEAD_WITH_KEY_RELEASE_DIM
                    if self.include_finger_release
                    else PACKED_HEAD_DIM
                )
                completed.append(
                    (
                        head.item,
                        np.zeros((0, out_dim), dtype=np.float32),
                        float(head.window_duration) / 250.0,
                        0,
                    )
                )
                continue
            if head.collected_windows < head.total_windows:
                break
            self._active_clips.popleft()
            clip_probs = (
                head.collected_chunks[0]
                if len(head.collected_chunks) == 1
                else np.concatenate(head.collected_chunks, axis=0)
            )
            head.collected_chunks.clear()
            stitched_np, dpf = _stitch_window_probs(
                clip_probs,
                head.window_duration,
                self.overlap,
                valid_samples=head.valid_samples,
                window_samples=head.window_samples,
                sample_rate=self.sample_rate,
                trim_tail=True,
            )
            completed.append((head.item, stitched_np, dpf, head.valid_samples))
        return completed

    def _dispatch_pending_batch(self) -> List[Tuple[Any, np.ndarray, float, int]]:
        if self._pending_count == 0:
            return self._drain_ready_clips()
        batch = (
            self._pending_windows[0]
            if len(self._pending_windows) == 1
            else np.concatenate(self._pending_windows, axis=0)
        )
        self._pending_windows.clear()
        num_valid = int(batch.shape[0])
        self._pending_count = 0

        if num_valid < self.batch_size:
            pad_n = self.batch_size - num_valid
            padding = np.zeros((pad_n, *batch.shape[1:]), dtype=batch.dtype)
            batch = np.concatenate([batch, padding], axis=0)
            self.padded_windows += pad_n

        rope_freqs = self._ensure_rope_freqs(int(batch.shape[-1]))
        if self.include_finger_release:
            _logits, probs = _predict_window_batch(
                self.model,
                self.state,
                jnp.asarray(batch, dtype=jnp.float32),
                rope_freqs,
                include_finger_release=True,
            )
            packed_probs = probs.to_packed_with_key_release()
        else:
            _logits, probs = _predict_window_batch(
                self.model, self.state, jnp.asarray(batch, dtype=jnp.float32), rope_freqs
            )
            packed_probs = probs.to_packed()
        batch_probs = np.asarray(packed_probs, dtype=np.float32)[:num_valid]
        self.batches_executed += 1
        self.windows_processed += num_valid

        cursor = 0
        completed: List[Tuple[Any, np.ndarray, float, int]] = []
        while cursor < num_valid:
            # Drain any already-complete or empty leading clips in strict FIFO order
            completed.extend(self._drain_ready_clips())
            clip = self._active_clips[0]
            need = clip.total_windows - clip.collected_windows
            take = min(need, num_valid - cursor)
            clip.collected_chunks.append(batch_probs[cursor : cursor + take].copy())
            clip.collected_windows += take
            cursor += take
            if clip.collected_windows == clip.total_windows:
                completed.extend(self._drain_ready_clips())

        completed.extend(self._drain_ready_clips())
        return completed

    def push(
        self,
        item: Any,
        audio: np.ndarray,
        *,
        normalize_audio: bool = False,
    ) -> List[Tuple[Any, np.ndarray, float, int]]:
        """Add one audio clip and return any clips whose inference & stitching completed."""
        stereo = coerce_stereo_audio_array(audio, normalize=normalize_audio)
        valid_samples = int(stereo.shape[1])
        if valid_samples == 0:
            self._active_clips.append(
                _PackedClipState(
                    item=item,
                    valid_samples=0,
                    total_windows=0,
                    window_duration=self.window_duration,
                    window_samples=0,
                )
            )
            return self._drain_ready_clips()

        windows, win_dur = slice_audio_windows(
            stereo, self.sample_rate, window_duration=self.window_duration, overlap=self.overlap
        )
        n_windows = int(windows.shape[0])
        self._active_clips.append(
            _PackedClipState(
                item=item,
                valid_samples=valid_samples,
                total_windows=n_windows,
                window_duration=float(win_dur),
                window_samples=int(windows.shape[-1]),
            )
        )

        completed: List[Tuple[Any, np.ndarray, float, int]] = []
        offset = 0
        while offset < n_windows:
            space = self.batch_size - self._pending_count
            take = min(space, n_windows - offset)
            chunk_view = windows[offset : offset + take]
            offset += take
            if self._pending_count + take == self.batch_size:
                self._pending_windows.append(chunk_view)
                self._pending_count += take
                completed.extend(self._dispatch_pending_batch())
            else:
                # Copy only the small leftover (< batch_size) slice so the full clip's
                # window allocation is immediately eligible for GC after push() returns.
                self._pending_windows.append(
                    chunk_view.copy() if take < n_windows else chunk_view
                )
                self._pending_count += take
        return completed

    def flush(self) -> List[Tuple[Any, np.ndarray, float, int]]:
        """Pad and execute any final partial batch and return all remaining completed clips."""
        completed = self._dispatch_pending_batch()
        completed.extend(self._drain_ready_clips())
        return completed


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
    return _shared_slice_audio_windows(
        audio_samples, sample_rate, window_duration=window_duration, overlap=overlap
    )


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
    include_finger_release: bool = False,
) -> Tuple[np.ndarray, float, int]:
    """Slice an in-memory audio array into windows, run inference, stitch, and trim tail padding.

    Returns ``(stitched_probs_np, duration_per_frame, valid_samples)``.
    """
    batch_size_int = _validate_batch_size(batch_size)
    stereo = coerce_stereo_audio_array(audio, normalize=normalize_audio)
    valid_samples = int(stereo.shape[1])
    if valid_samples == 0:
        out_dim = (
            PACKED_HEAD_WITH_KEY_RELEASE_DIM if include_finger_release else PACKED_HEAD_DIM
        )
        return np.zeros((0, out_dim), dtype=np.float32), float(window_duration) / 250.0, 0

    windows, win_dur = slice_audio_windows(
        stereo, sample_rate, window_duration=window_duration, overlap=overlap
    )

    runner = predict_fn or predict_and_stitch
    extra_kwargs: Dict[str, Any] = {}
    if _runner_accepts_kwarg(runner, "valid_samples"):
        extra_kwargs["valid_samples"] = valid_samples
    if _runner_accepts_kwarg(runner, "sample_rate"):
        extra_kwargs["sample_rate"] = sample_rate
    if _runner_accepts_kwarg(runner, "batch_size"):
        extra_kwargs["batch_size"] = batch_size_int
    if include_finger_release and _runner_accepts_kwarg(runner, "include_finger_release"):
        extra_kwargs["include_finger_release"] = True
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


def _await_future_with_peers(
    target_fut: Any,
    peer_futures: Sequence[Any] = (),
    *,
    pool: Optional[ProcessPoolExecutor] = None,
    pools: Sequence[Optional[ProcessPoolExecutor]] = (),
    poll_interval_sec: float = 0.25,
) -> Any:
    """Wait for ``target_fut`` while promptly surfacing peer future failures or worker crashes.

    Polls via ``concurrent.futures.wait`` rather than catching ``TimeoutError`` from ``result()``
    so a task's own ``TimeoutError`` always propagates faithfully.
    """
    active_pools: List[ProcessPoolExecutor] = []
    if pool is not None:
        active_pools.append(pool)
    for extra in pools:
        if extra is not None and extra not in active_pools:
            active_pools.append(extra)

    while True:
        done, _ = wait_futures((target_fut,), timeout=poll_interval_sec)
        if target_fut in done:
            return target_fut.result()
        for peer in peer_futures:
            if peer is target_fut or not peer.done():
                continue
            exc = peer.exception()
            if exc is not None:
                raise exc
        for active_pool in active_pools:
            if getattr(active_pool, "_broken", False):
                raise RuntimeError("Worker pool entered broken state while awaiting task")
            for proc in list((getattr(active_pool, "_processes", None) or {}).values()):
                if proc.exitcode not in (None, 0):
                    raise RuntimeError(
                        f"Worker process pid={proc.pid} terminated unexpectedly "
                        f"with exitcode={proc.exitcode}"
                    )


def _terminate_pool_processes(
    pool: ProcessPoolExecutor,
    *,
    kill_process_groups: bool = False,
) -> None:
    """Forcibly terminate and reap worker processes (and optionally their process groups)."""
    processes = list((getattr(pool, "_processes", None) or {}).values())
    recorded_pgids = set(getattr(pool, "_a2m_worker_pgids", ()) or ())
    result_queue = getattr(pool, "_result_queue", None)
    call_queue = getattr(pool, "_call_queue", None)
    pool.shutdown(wait=False, cancel_futures=True)

    parent_pgrp = os.getpgrp() if hasattr(os, "getpgrp") else None
    pgids_to_kill: set[int] = set()
    if kill_process_groups and hasattr(os, "killpg"):
        for pgid in recorded_pgids:
            if parent_pgrp is None or pgid != parent_pgrp:
                pgids_to_kill.add(int(pgid))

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
                    pgids_to_kill.add(int(pid))
            except (ProcessLookupError, PermissionError, OSError):
                pass
        if proc.is_alive():
            proc.terminate()

    if kill_process_groups and hasattr(os, "killpg"):
        for pgid in pgids_to_kill:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass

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


def _warmup_process_pool(
    pool: ProcessPoolExecutor,
    max_workers: int,
    *,
    require_isolated_pgrp: bool = False,
    timeout_sec: float = 30.0,
) -> set[int]:
    """Deterministically spawn all ``max_workers`` processes via a release barrier and record PGIDs."""
    seen_pids: set[int] = set()
    recorded_pgids: set[int] = set()
    parent_pgrp = os.getpgrp() if hasattr(os, "getpgrp") else None

    with tempfile.TemporaryDirectory(prefix="a2m_pool_warmup_") as warmup_dir:
        ready_root = Path(warmup_dir)
        go_file = ready_root / "go"
        futs = [
            pool.submit(pool_warmup_noop, str(ready_root), str(go_file), timeout_sec)
            for _ in range(max_workers)
        ]
        deadline = time.monotonic() + max(1.0, float(timeout_sec))
        try:
            while time.monotonic() < deadline:
                ready_markers = list(ready_root.glob("ready_*"))
                if len(ready_markers) >= max_workers:
                    break
                for fut in futs:
                    if fut.done():
                        exc = fut.exception()
                        if exc is not None:
                            raise exc
                if getattr(pool, "_broken", False):
                    raise RuntimeError("Worker pool broke during pre-spawn warmup handshake")
                time.sleep(0.005)
        finally:
            try:
                go_file.write_text("go\n", encoding="utf-8")
            except OSError:
                pass

        for fut in futs:
            pid, pgid = fut.result(timeout=max(1.0, float(timeout_sec)))
            seen_pids.add(int(pid))
            if pgid is not None:
                recorded_pgids.add(int(pgid))

    if len(seen_pids) < max_workers:
        raise RuntimeError(
            f"Worker pool warmup incomplete: expected {max_workers} distinct workers, "
            f"got {len(seen_pids)}"
        )
    if require_isolated_pgrp and hasattr(os, "setpgrp"):
        if len(recorded_pgids) < max_workers or (
            parent_pgrp is not None and parent_pgrp in recorded_pgids
        ):
            raise RuntimeError(
                f"I/O worker pool failed process-group isolation verification "
                f"(pgids={sorted(recorded_pgids)}, parent_pgrp={parent_pgrp})"
            )
    setattr(pool, "_a2m_worker_pgids", recorded_pgids)
    return recorded_pgids


def create_eval_worker_pools(
    eval_workers: int,
    *,
    num_items: Optional[int] = None,
    with_io_pool: bool = True,
    max_io_workers: int = 4,
) -> Tuple[Optional[ProcessPoolExecutor], Optional[ProcessPoolExecutor]]:
    """Pre-create and pre-spawn JAX-free worker pools BEFORE JAX initializes CUDA.

    Spawning all worker processes prior to ``jax.devices()`` / checkpoint loading guarantees
    no ``fork()``/``vfork()`` ever runs while CUDA/XLA background threads are active (even on
    1-item runs that decode audio via FFmpeg).
    """
    workers_int = _validate_eval_workers(eval_workers)
    if workers_int == 0 or (num_items is not None and num_items <= 0):
        return None, None

    score_workers = workers_int if num_items is None else max(1, min(workers_int, int(num_items)))
    io_workers = max(1, min(score_workers, int(max_io_workers)))
    mp_ctx = multiprocessing.get_context("spawn")
    io_pool: Optional[ProcessPoolExecutor] = None
    score_pool: Optional[ProcessPoolExecutor] = None
    try:
        if with_io_pool:
            io_pool = ProcessPoolExecutor(
                max_workers=io_workers,
                mp_context=mp_ctx,
                initializer=init_prefetch_worker,
            )
            _warmup_process_pool(io_pool, io_workers, require_isolated_pgrp=True)
        score_pool = ProcessPoolExecutor(max_workers=score_workers, mp_context=mp_ctx)
        _warmup_process_pool(score_pool, score_workers, require_isolated_pgrp=False)
    except BaseException:
        if io_pool is not None:
            _terminate_pool_processes(io_pool, kill_process_groups=True)
        if score_pool is not None:
            _terminate_pool_processes(score_pool)
        raise
    return io_pool, score_pool


@contextmanager
def eval_worker_pools(
    eval_workers: int,
    *,
    num_items: Optional[int] = None,
    with_io_pool: bool = True,
    max_io_workers: int = 4,
) -> Iterator[Tuple[Optional[ProcessPoolExecutor], Optional[ProcessPoolExecutor]]]:
    """Context manager for pre-spawned JAX-free eval worker pools with safe error teardown."""
    io_pool, score_pool = create_eval_worker_pools(
        eval_workers,
        num_items=num_items,
        with_io_pool=with_io_pool,
        max_io_workers=max_io_workers,
    )
    failed = False
    try:
        yield io_pool, score_pool
    except BaseException:
        failed = True
        raise
    finally:
        if failed:
            if io_pool is not None:
                _terminate_pool_processes(io_pool, kill_process_groups=True)
            if score_pool is not None:
                _terminate_pool_processes(score_pool)
        else:
            if io_pool is not None:
                io_pool.shutdown(wait=True)
            if score_pool is not None:
                score_pool.shutdown(wait=True)


@dataclass(frozen=True)
class _PedalDiagnosticGroundTruth:
    cc64_frames: np.ndarray
    pedal_events: Tuple[LabelPedalEvent, ...]
    cc64_source: str


def _load_csv_pedal_gt_if_present(
    csv_path: Path,
    num_frames: int,
    duration_per_frame: float,
) -> Optional[_PedalDiagnosticGroundTruth]:
    """Return center-sampled CC64 frames + exact CSV `PedalEvent` intervals when `csv_path` has pedal labels."""
    _notes, pedals, has_pedal = parse_events_csv(csv_path)
    if not has_pedal:
        return None
    cc64 = pedal_events_to_cc64_frames(
        pedals,
        num_frames=num_frames,
        duration_per_frame=duration_per_frame,
    )
    return _PedalDiagnosticGroundTruth(
        cc64_frames=cc64,
        pedal_events=tuple(pedals),
        cc64_source="intervals",
    )


def _load_midi_pedal_gt(
    midi_path: Path,
    num_frames: int,
    duration_per_frame: float,
) -> _PedalDiagnosticGroundTruth:
    """Return center-sampled continuous MIDI CC64 frames + exact MIDI `PedalEvent` intervals."""
    cc64 = load_midi_cc64_frames(
        midi_path,
        num_frames=num_frames,
        duration_per_frame=duration_per_frame,
    )
    _notes, pedals, _has_pedal = labels_parse_midi_file(midi_path)
    return _PedalDiagnosticGroundTruth(
        cc64_frames=cc64,
        pedal_events=tuple(pedals),
        cc64_source="continuous",
    )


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
    apply_sustain: bool = True,
    onset_tolerance: float = DEFAULT_ONSET_TOLERANCE,
    offset_ratio: float = DEFAULT_OFFSET_RATIO,
    offset_min_tolerance: float = DEFAULT_OFFSET_MIN_TOLERANCE,
    decode_config: Optional[DecodeConfig] = None,
    decoder: str = "python",
    predict_fn: Optional[Callable] = None,
    io_pool: Optional[ProcessPoolExecutor] = None,
    score_pool: Optional[ProcessPoolExecutor] = None,
    show_progress: bool = False,
    progress_label: str = "eval",
    pedal_gt_loaders: Optional[
        Mapping[str, Callable[[int, float], Optional[_PedalDiagnosticGroundTruth]]]
    ] = None,
    return_diagnostics: bool = False,
):
    """Evaluate ordered ``(sample_name, audio_path, ref_loader)`` items.

    At matched ``batch_size``, ``eval_workers > 0`` produces bit-exact ``TranscriptionMetrics``
    and identical ``per_sample`` ordering to ``eval_workers == 0``. When using the default
    model path (``predict_fn is None``), windows are packed across clips into full fixed-shape
    ``batch_size`` batches so short-clip datasets incur at most one trailing padded batch.
    When ``return_diagnostics=True``, returns ``(summary, per_sample, diagnostics_report)``.
    """
    active_decode_config = _validate_decode_config(
        decode_config if decode_config is not None else DecodeConfig()
    )
    active_decoder = _validate_decoder(decoder)
    batch_size_int = _validate_batch_size(batch_size)
    workers_int = _validate_eval_workers(eval_workers)
    use_packed = _can_use_packed_predictor(model, predict_fn)
    want_finger_release = bool(
        return_diagnostics
        and model is not None
        and _IS_MAIN_PROCESS
        and model_has_finger_release_head(model)
    )
    progress = EvalProgress(len(items), label=progress_label, enabled=show_progress)

    def _resolve_pedal_gt(
        sample_name: str, num_frames: int, dpf: float
    ) -> Optional[_PedalDiagnosticGroundTruth]:
        if not return_diagnostics or pedal_gt_loaders is None:
            return None
        loader = pedal_gt_loaders.get(sample_name)
        return None if loader is None else loader(int(num_frames), float(dpf))

    def _diag_kwargs_for(pedal_gt: Optional[_PedalDiagnosticGroundTruth]) -> Dict[str, Any]:
        return {
            "cc64_frames": None if pedal_gt is None else pedal_gt.cc64_frames,
            "true_pedal_events": None if pedal_gt is None else pedal_gt.pedal_events,
            "cc64_source": "continuous" if pedal_gt is None else pedal_gt.cc64_source,
            "apply_sustain": bool(apply_sustain),
        }

    per_sample: Dict[str, TranscriptionMetrics] = {}
    per_sample_diag: Dict[str, SampleDiagnostics] = {}
    if workers_int == 0 or len(items) == 0:
        if use_packed and len(items) > 0:
            packer = PackedWindowPredictor(
                model,
                state,
                sample_rate=sample_rate,
                window_duration=window_duration,
                overlap=overlap,
                batch_size=batch_size_int,
                include_finger_release=want_finger_release,
            )

            def _score_completed(completed_list):
                for (done_name, done_ref_notes), stitched_np, dpf, _valid_samples in completed_list:
                    if return_diagnostics:
                        pedal_gt = _resolve_pedal_gt(
                            done_name, int(stitched_np.shape[0]), float(dpf)
                        )
                        m_res, d_res = score_stitched_probs_with_diagnostics(
                            stitched_np,
                            dpf,
                            done_ref_notes,
                            decode_config=active_decode_config,
                            decoder=active_decoder,
                            include_velocity=include_velocity,
                            onset_tolerance=onset_tolerance,
                            offset_ratio=offset_ratio,
                            offset_min_tolerance=offset_min_tolerance,
                            **_diag_kwargs_for(pedal_gt),
                        )
                        per_sample[done_name] = m_res
                        per_sample_diag[done_name] = d_res
                    else:
                        per_sample[done_name] = score_stitched_probs(
                            stitched_np,
                            dpf,
                            done_ref_notes,
                            decode_config=active_decode_config,
                            decoder=active_decoder,
                            include_velocity=include_velocity,
                            onset_tolerance=onset_tolerance,
                            offset_ratio=offset_ratio,
                            offset_min_tolerance=offset_min_tolerance,
                        )
                    progress.update()

            for sample_name, audio_path, ref_loader in items:
                audio = _load_full_audio_fallback(audio_path, sample_rate)
                ref_notes = ref_loader()
                completed = packer.push((sample_name, ref_notes), audio, normalize_audio=False)
                del audio
                _score_completed(completed)
            _score_completed(packer.flush())
            summary_out = aggregate_metrics(list(per_sample.values()))
            if return_diagnostics:
                return summary_out, per_sample, aggregate_sample_diagnostics(per_sample_diag)
            return summary_out, per_sample

        for sample_name, audio_path, ref_loader in items:
            ref_notes = ref_loader()
            if return_diagnostics:
                audio = _load_full_audio_fallback(audio_path, sample_rate)
                stitched_np, dpf, _valid_samples = predict_stitched_audio_array(
                    model,
                    state,
                    audio,
                    sample_rate=sample_rate,
                    window_duration=window_duration,
                    overlap=overlap,
                    batch_size=batch_size_int,
                    predict_fn=predict_fn,
                    normalize_audio=False,
                    include_finger_release=want_finger_release,
                )
                del audio
                pedal_gt = _resolve_pedal_gt(
                    sample_name, int(stitched_np.shape[0]), float(dpf)
                )
                metrics, diag = score_stitched_probs_with_diagnostics(
                    stitched_np,
                    dpf,
                    ref_notes,
                    decode_config=active_decode_config,
                    decoder=active_decoder,
                    include_velocity=include_velocity,
                    onset_tolerance=onset_tolerance,
                    offset_ratio=offset_ratio,
                    offset_min_tolerance=offset_min_tolerance,
                    **_diag_kwargs_for(pedal_gt),
                )
                per_sample[sample_name] = metrics
                per_sample_diag[sample_name] = diag
            else:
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
            progress.update()
        summary_out = aggregate_metrics(list(per_sample.values()))
        if return_diagnostics:
            return summary_out, per_sample, aggregate_sample_diagnostics(per_sample_diag)
        return summary_out, per_sample

    if active_decoder == "rust" and not hasattr(modelutil, "decode_factored_events_rust"):
        raise RuntimeError(
            "decoder='rust' requested, but compiled modelutil.decode_factored_events_rust is unavailable"
        )

    score_workers = min(workers_int, len(items))
    io_workers = min(score_workers, 4)
    prefetch_limit = min(len(items), max(2, io_workers))
    max_in_flight_scores = max(2, score_workers * 2)

    owns_io_pool = io_pool is None
    owns_score_pool = score_pool is None
    if owns_io_pool or owns_score_pool:
        mp_ctx = multiprocessing.get_context("spawn")
        try:
            if owns_io_pool:
                # Run audio prefetch in JAX-free spawned processes with their own process groups so any
                # blocked decoder subprocess (e.g. ffprobe/ffmpeg on a broken file) is cleanly killed on error.
                io_pool = ProcessPoolExecutor(
                    max_workers=io_workers,
                    mp_context=mp_ctx,
                    initializer=init_prefetch_worker,
                )
                _warmup_process_pool(io_pool, io_workers, require_isolated_pgrp=True)
            if owns_score_pool:
                score_pool = ProcessPoolExecutor(max_workers=score_workers, mp_context=mp_ctx)
                _warmup_process_pool(score_pool, score_workers, require_isolated_pgrp=False)
        except BaseException:
            if owns_io_pool and io_pool is not None:
                _terminate_pool_processes(io_pool, kill_process_groups=True)
            if owns_score_pool and score_pool is not None:
                _terminate_pool_processes(score_pool)
            raise

    assert io_pool is not None and score_pool is not None
    packer = (
        PackedWindowPredictor(
            model,
            state,
            sample_rate=sample_rate,
            window_duration=window_duration,
            overlap=overlap,
            batch_size=batch_size_int,
            include_finger_release=want_finger_release,
        )
        if use_packed
        else None
    )

    io_queue: deque = deque()
    pending_scores: deque = deque()
    next_to_submit = 0
    failed = False

    def _record_done_score(done_name: str, res: Any) -> None:
        if return_diagnostics:
            m_res, d_res = res
            per_sample[done_name] = m_res
            per_sample_diag[done_name] = d_res
        else:
            per_sample[done_name] = res
        progress.update()

    def _submit_score(s_name: str, stitched_np: np.ndarray, dpf: float, r_notes: NoteList) -> None:
        probs_snapshot = np.array(stitched_np, dtype=np.float32, copy=True)
        if return_diagnostics:
            pedal_gt = _resolve_pedal_gt(s_name, int(probs_snapshot.shape[0]), float(dpf))
            score_fut = score_pool.submit(
                score_stitched_probs_with_diagnostics,
                probs_snapshot,
                dpf,
                r_notes,
                decode_config=active_decode_config,
                decoder=active_decoder,
                include_velocity=include_velocity,
                onset_tolerance=onset_tolerance,
                offset_ratio=offset_ratio,
                offset_min_tolerance=offset_min_tolerance,
                **_diag_kwargs_for(pedal_gt),
            )
        else:
            score_fut = score_pool.submit(
                score_stitched_probs,
                probs_snapshot,
                dpf,
                r_notes,
                decode_config=active_decode_config,
                decoder=active_decoder,
                include_velocity=include_velocity,
                onset_tolerance=onset_tolerance,
                offset_ratio=offset_ratio,
                offset_min_tolerance=offset_min_tolerance,
            )
        pending_scores.append((s_name, score_fut))
        del probs_snapshot
        while len(pending_scores) >= max_in_flight_scores:
            done_name, done_fut = pending_scores.popleft()
            done_res = _await_future_with_peers(
                done_fut,
                [f for _, _, f in io_queue] + [f for _, f in pending_scores],
                pools=(io_pool, score_pool),
            )
            _record_done_score(done_name, done_res)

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

            audio = _await_future_with_peers(
                io_fut,
                [f for _, _, f in io_queue] + [f for _, f in pending_scores],
                pools=(io_pool, score_pool),
            )
            ref_notes = ref_loader()

            if packer is not None:
                completed = packer.push((sample_name, ref_notes), audio, normalize_audio=False)
                del audio
                for (done_name, done_ref_notes), stitched_np, dpf, _valid_samples in completed:
                    _submit_score(done_name, stitched_np, dpf, done_ref_notes)
            else:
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
                    include_finger_release=want_finger_release,
                )
                del audio
                _submit_score(sample_name, stitched_probs_np, dpf, ref_notes)
                del stitched_probs_np

        if packer is not None:
            for (done_name, done_ref_notes), stitched_np, dpf, _valid_samples in packer.flush():
                _submit_score(done_name, stitched_np, dpf, done_ref_notes)

        while pending_scores:
            done_name, done_fut = pending_scores.popleft()
            done_res = _await_future_with_peers(
                done_fut,
                [f for _, _, f in io_queue] + [f for _, f in pending_scores],
                pools=(io_pool, score_pool),
            )
            _record_done_score(done_name, done_res)
    except BaseException:
        failed = True
        for _, _, fut in io_queue:
            fut.cancel()
        for _, fut in pending_scores:
            fut.cancel()
        raise
    finally:
        if failed:
            if owns_io_pool:
                _terminate_pool_processes(io_pool, kill_process_groups=True)
            if owns_score_pool:
                _terminate_pool_processes(score_pool)
        else:
            if owns_io_pool:
                io_pool.shutdown(wait=True)
            if owns_score_pool:
                score_pool.shutdown(wait=True)

    summary = aggregate_metrics(list(per_sample.values()))
    if return_diagnostics:
        return summary, per_sample, aggregate_sample_diagnostics(per_sample_diag)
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
    io_pool: Optional[ProcessPoolExecutor] = None,
    score_pool: Optional[ProcessPoolExecutor] = None,
    show_progress: bool = False,
    return_diagnostics: bool = False,
):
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
    pedal_gt_loaders = (
        {
            sample_name: (
                lambda nf, dpf, p=csv_path: _load_csv_pedal_gt_if_present(p, nf, dpf)
            )
            for sample_name, _audio_path, csv_path in samples
        }
        if return_diagnostics
        else None
    )
    return _evaluate_items(
        model,
        state,
        items,
        overlap=overlap,
        batch_size=batch_size,
        eval_workers=eval_workers,
        include_velocity=include_velocity,
        apply_sustain=apply_sustain,
        onset_tolerance=onset_tolerance,
        offset_ratio=offset_ratio,
        offset_min_tolerance=offset_min_tolerance,
        decode_config=resolved_decode_config,
        decoder=decoder,
        predict_fn=predict_fn,
        io_pool=io_pool,
        score_pool=score_pool,
        show_progress=show_progress,
        pedal_gt_loaders=pedal_gt_loaders,
        return_diagnostics=return_diagnostics,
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
    io_pool: Optional[ProcessPoolExecutor] = None,
    score_pool: Optional[ProcessPoolExecutor] = None,
    show_progress: bool = False,
    return_diagnostics: bool = False,
):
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
    pedal_gt_loaders = (
        {
            entry.entry_id: (
                lambda nf, dpf, p=entry.midi_path: _load_midi_pedal_gt(p, nf, dpf)
            )
            for entry in entries
        }
        if return_diagnostics
        else None
    )
    return _evaluate_items(
        model,
        state,
        items,
        overlap=overlap,
        batch_size=batch_size,
        eval_workers=eval_workers,
        include_velocity=include_velocity,
        apply_sustain=apply_sustain,
        onset_tolerance=onset_tolerance,
        offset_ratio=offset_ratio,
        offset_min_tolerance=offset_min_tolerance,
        decode_config=resolved_decode_config,
        decoder=decoder,
        predict_fn=predict_fn,
        io_pool=io_pool,
        score_pool=score_pool,
        show_progress=show_progress,
        pedal_gt_loaders=pedal_gt_loaders,
        return_diagnostics=return_diagnostics,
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
    add_decoder_cli_args(parser)
    add_ensemble_cli_args(parser, default_mode="all")
    parser.add_argument(
        "--precision",
        choices=VALID_EVAL_PRECISIONS,
        default="auto",
        help=(
            "Inference compute precision: 'auto' uses BF16 on GPU and FP32 on CPU, "
            "'fp32' forces FP32 everywhere, 'bf16' uses BF16 on GPU (STFT stem and output "
            "probabilities always stay FP32; default: auto)."
        ),
    )
    parser.add_argument(
        "--jax-cache-dir",
        type=str,
        default=None,
        help=(
            "Persistent JAX/XLA compilation cache directory (defaults to JAX_COMPILATION_CACHE_DIR "
            "or ~/.cache/audio_to_midi/jax_eval_cache; pass '' to disable)."
        ),
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        default=False,
        help="Disable periodic evaluation progress logging to stderr.",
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
        "--diagnostics",
        action="store_true",
        default=False,
        help=(
            "Compute and report Issue #98 masked soft-note onset recall diagnostics and "
            "Issue #99 continuous-CC64 pedal frame error & 4-row onset+offset F1 oracle table."
        ),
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
    validate_decoder_cli_args(args, parser)
    resolve_ensemble_cli_args(args, parser)
    if args.batch_size <= 0:
        parser.error(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.eval_workers < 0:
        parser.error(f"--eval-workers must be >= 0, got {args.eval_workers}")
    if args.max_samples is not None and args.max_samples < 0:
        parser.error(f"--max-samples must be >= 0, got {args.max_samples}")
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

    configure_jax_eval_cache(args.jax_cache_dir)

    use_maestro = args.dataset_format == "maestro" or (
        args.dataset_format == "auto" and is_maestro_dir(args.dataset_dir)
    )
    if use_maestro:
        preview_entries = load_maestro_metadata(args.dataset_dir, split=args.split)
        if args.max_samples is not None:
            preview_entries = preview_entries[:args.max_samples]
        num_items = len(preview_entries)
    else:
        preview_samples = discover_dataset_samples(args.dataset_dir)
        if args.max_samples is not None:
            preview_samples = preview_samples[:args.max_samples]
        num_items = len(preview_samples)

    # Pre-spawn JAX-free CPU worker pools BEFORE JAX initializes CUDA so no fork/vfork
    # ever runs while CUDA/XLA background threads are active.
    with eval_worker_pools(args.eval_workers, num_items=num_items) as (io_pool, score_pool):
        jax.threefry_partitionable(True)
        model, state = load_checkpoint_for_inference(
            args.checkpoint,
            ensemble_mode=args.ensemble_mode,
            ensemble_member=args.ensemble_member,
            loader=load_newest_checkpoint,
        )
        ensemble_size = get_ensemble_size(model)
        model, effective_precision = prepare_model_for_eval(model, precision=args.precision)

        diag_report: Optional[EvaluationDiagnosticsReport] = None
        if use_maestro:
            eval_res = evaluate_maestro_split(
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
                io_pool=io_pool,
                score_pool=score_pool,
                show_progress=not args.no_progress,
                return_diagnostics=bool(args.diagnostics),
            )
        else:
            eval_res = evaluate_dataset(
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
                io_pool=io_pool,
                score_pool=score_pool,
                show_progress=not args.no_progress,
                return_diagnostics=bool(args.diagnostics),
            )
        if args.diagnostics:
            summary, per_sample, diag_report = eval_res
        else:
            summary, per_sample = eval_res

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
    if diag_report is not None:
        print()
        print(diag_report.format_summary())

    if args.json_out is not None:
        payload: Dict[str, Any] = {
            "dataset_dir": str(args.dataset_dir),
            "dataset_format": "maestro" if use_maestro else "bouncer",
            "split": args.split if use_maestro else None,
            "apply_sustain": bool(args.apply_sustain),
            "reference_offset_mode": "sustain_extended" if args.apply_sustain else "raw_note_off",
            "decoder": args.decoder,
            "precision": effective_precision,
            "ensemble_mode": args.ensemble_mode,
            "ensemble_size": int(ensemble_size),
            "batch_size": int(args.batch_size),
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
        if diag_report is not None:
            payload["diagnostics"] = diag_report.to_dict(include_per_sample=True)
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
