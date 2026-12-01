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
import glob
import inspect
import json
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from audio_to_midi_dataset import AudioToMidiDatasetLoader, MODEL_AUDIO_LENGTH
from eval_metrics import (
    DEFAULT_OFFSET_MIN_TOLERANCE,
    DEFAULT_OFFSET_RATIO,
    DEFAULT_ONSET_TOLERANCE,
    NoteList,
    TranscriptionMetrics,
    aggregate_metrics,
    evaluate_decoded_events,
    evaluate_notes,
    factored_notes_to_note_list,
    load_notes_from_csv,
    notes_to_frame_roll,
)
from infer import (
    compute_stitch_layout,
    get_model_attention_size,
    get_model_rope_length,
    get_model_sample_rate,
    load_newest_checkpoint,
    stitch_output_probs,
)
from labels import (
    DecodeConfig,
    DecodedTranscription,
    NUM_PIANO_KEYS,
    NoteEvent,
    PACKED_HEAD_DIM,
    PedalEvent,
    VALID_VELOCITY_READOUTS,
    VELOCITY_OFFSET,
    decode_packed_probs,
    validate_decode_config,
)
from maestro_dataset import is_maestro_dir, load_maestro_metadata, parse_midi_file
from model import model_config
from rope import precompute_frequencies
import modelutil

SUPPORTED_AUDIO_EXTENSIONS = (".aif", ".aac", ".wav", ".flac")
DEFAULT_EVAL_BATCH_SIZE = 8
VALID_DECODERS = ("python", "rust")


@eqx.filter_jit
def _predict_window_batch(model, state, windows, rope_freqs):
    return jax.vmap(model.predict, in_axes=(None, 0, None))(state, windows, rope_freqs)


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

    Runs the model over fixed-size chunks of windows (the last chunk zero-padded so every call
    has the same shape) instead of one batch holding every window of the recording, so long
    pieces such as 20+ minute MAESTRO performances fit in memory.
    """
    if windows.shape[0] == 0:
        raise ValueError("Expected at least one audio window")
    rope_len = get_model_rope_length(model, window_samples=int(windows.shape[-1]))
    rope_freqs = precompute_frequencies(get_model_attention_size(model), rope_len)
    chunk_size = max(1, min(int(batch_size), windows.shape[0]))
    chunks = []
    for start in range(0, windows.shape[0], chunk_size):
        chunk = windows[start : start + chunk_size]
        num_valid = chunk.shape[0]
        if num_valid < chunk_size:
            padding = np.zeros((chunk_size - num_valid, *chunk.shape[1:]), dtype=chunk.dtype)
            chunk = np.concatenate([chunk, padding], axis=0)
        _logits, probs = _predict_window_batch(model, state, jnp.asarray(chunk), rope_freqs)
        packed_probs = probs.to_packed() if hasattr(probs, "to_packed") else probs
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


def _normalize_stereo_rms(stereo: np.ndarray) -> np.ndarray:
    """Match ``rust-plugins/src/python.rs::normalize_stereo_samples`` RMS normalization."""
    if stereo.size == 0:
        return stereo.astype(np.float32)
    max_abs = float(np.max(np.abs(stereo)))
    if max_abs <= 0.05 or not np.isfinite(max_abs):
        return stereo.astype(np.float32)
    variance = float(np.mean(stereo.astype(np.float64) ** 2))
    if variance <= 0.0 or not np.isfinite(variance):
        return stereo.astype(np.float32)
    return (stereo.astype(np.float64) * math.sqrt(1.0 / variance)).astype(np.float32)


def _load_full_audio_fallback(audio_path: Path, sample_rate: int) -> np.ndarray:
    """Load stereo ``(2, N)`` float32 audio via ``modelutil`` or ``soundfile``/``wave``."""
    if hasattr(modelutil, "load_full_audio"):
        try:
            return np.asarray(modelutil.load_full_audio(str(audio_path), sample_rate), dtype=np.float32)
        except Exception:
            # Fall back to Python audio decoding when e.g. ffmpeg is unavailable for WAV/FLAC
            if audio_path.suffix.lower() not in (".wav", ".flac", ".aif", ".aiff"):
                raise

    try:
        import soundfile as sf  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            f"Failed to load {audio_path}: modelutil/ffmpeg unavailable and soundfile not installed"
        ) from exc

    data, file_sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    # data has shape (num_samples, channels)
    if data.shape[1] == 1:
        stereo = np.stack([data[:, 0], data[:, 0]], axis=0)
    elif data.shape[1] >= 2:
        stereo = data[:, :2].T.copy()
    else:
        stereo = np.zeros((2, 0), dtype=np.float32)

    if file_sr != sample_rate and stereo.shape[1] > 0:
        from scipy.signal import resample_poly  # type: ignore[import-untyped]

        gcd = math.gcd(int(file_sr), int(sample_rate))
        up = int(sample_rate) // gcd
        down = int(file_sr) // gcd
        left = resample_poly(stereo[0], up, down)
        right = resample_poly(stereo[1], up, down)
        stereo = np.stack([left, right], axis=0).astype(np.float32)

    return _normalize_stereo_rms(stereo)


def slice_audio_windows(
    audio_samples: np.ndarray,
    sample_rate: int,
    window_duration: float = MODEL_AUDIO_LENGTH,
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


def _compute_legacy_hit_rate(
    est_events: Sequence[Tuple[int, int, int, int]],
    ref_notes: NoteList,
    num_frames: int,
    duration_per_frame: float,
) -> float:
    """Compute the legacy frame-IoU ``hit_rate`` for continuity."""
    est_roll = notes_to_frame_roll(
        NoteList.empty() if not est_events else _events_to_quick_notes(est_events, duration_per_frame),
        frame_hop=duration_per_frame,
        num_frames=num_frames,
    )
    ref_roll = notes_to_frame_roll(ref_notes, frame_hop=duration_per_frame, num_frames=num_frames)
    tp = float(np.sum(est_roll & ref_roll))
    fp = float(np.sum(est_roll & ~ref_roll))
    fn = float(np.sum(~est_roll & ref_roll))
    denom = tp + fp + fn
    return 1.0 if denom == 0.0 else float(tp / denom)


def _events_to_quick_notes(
    events: Sequence[Tuple[int, int, int, int]], duration_per_frame: float
) -> NoteList:
    from eval_metrics import events_to_notes

    return events_to_notes(events, duration_per_frame, include_velocity=False)


def _validate_decode_config(cfg: DecodeConfig) -> DecodeConfig:
    """Validate all thresholds and decoder options in ``DecodeConfig``."""
    return validate_decode_config(cfg)


def _validate_decoder(decoder: str) -> str:
    if decoder not in VALID_DECODERS:
        raise ValueError(f"decoder must be one of {VALID_DECODERS}, got {decoder!r}")
    return decoder


def _decode_packed_with_backend(
    stitched_probs_np: np.ndarray,
    *,
    duration_per_frame: float,
    config: DecodeConfig,
    decoder: str,
) -> DecodedTranscription:
    if decoder == "python":
        return decode_packed_probs(
            stitched_probs_np,
            duration_per_frame=duration_per_frame,
            config=config,
        )
    if not hasattr(modelutil, "decode_factored_events_rust"):
        raise RuntimeError(
            "decoder='rust' requested, but compiled modelutil.decode_factored_events_rust is unavailable"
        )
    raw_notes, raw_pedals = modelutil.decode_factored_events_rust(
        np.ascontiguousarray(stitched_probs_np, dtype=np.float32),
        duration_per_frame=float(duration_per_frame),
        onset_threshold=float(config.onset_threshold),
        offset_threshold=float(config.offset_threshold),
        frame_threshold=float(config.frame_threshold),
        pedal_onset_threshold=float(config.pedal_onset_threshold),
        pedal_offset_threshold=float(config.pedal_offset_threshold),
        pedal_frame_threshold=float(config.pedal_frame_threshold),
        min_gap_frames=int(config.min_gap_frames),
        velocity_readout=str(config.velocity_readout),
        pedal_extend_threshold=(
            None if config.pedal_extend_threshold is None else float(config.pedal_extend_threshold)
        ),
    )
    return DecodedTranscription(
        notes=[
            NoteEvent(onset_sec=float(on), offset_sec=float(off), key=int(k), velocity=float(v))
            for on, off, k, v in raw_notes
        ],
        pedals=[PedalEvent(onset_sec=float(on), offset_sec=float(off)) for on, off in raw_pedals],
    )


def _runner_accepts_kwarg(fn: Callable, kwarg: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return kwarg in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def coerce_stereo_audio_array(
    audio: np.ndarray,
    *,
    normalize: bool = False,
) -> np.ndarray:
    """Validate and coerce an in-memory audio array to ``(2, N)`` float32 stereo."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        stereo = np.stack([arr, arr], axis=0)
    elif arr.ndim == 2 and arr.shape[0] == 2:
        stereo = np.ascontiguousarray(arr, dtype=np.float32)
    else:
        raise ValueError(f"Expected audio array of shape (N,) or (2, N), got {arr.shape}")
    if normalize:
        return _normalize_stereo_rms(stereo)
    return stereo


def predict_stitched_audio_array(
    model,
    state,
    audio: np.ndarray,
    *,
    sample_rate: int = AudioToMidiDatasetLoader.SAMPLE_RATE,
    window_duration: float = MODEL_AUDIO_LENGTH,
    overlap: float = 0.5,
    predict_fn: Optional[Callable] = None,
    normalize_audio: bool = False,
) -> Tuple[np.ndarray, float, int]:
    """Slice an in-memory audio array into windows, run inference, stitch, and trim tail padding.

    Returns ``(stitched_probs_np, duration_per_frame, valid_samples)``.
    """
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
    sample_rate: int = AudioToMidiDatasetLoader.SAMPLE_RATE,
    window_duration: float = MODEL_AUDIO_LENGTH,
    overlap: float = 0.5,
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
        predict_fn=predict_fn,
        normalize_audio=normalize_audio,
    )
    decoded = _decode_packed_with_backend(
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
    sample_rate: int = AudioToMidiDatasetLoader.SAMPLE_RATE,
    window_duration: float = MODEL_AUDIO_LENGTH,
    overlap: float = 0.5,
    include_velocity: bool = False,
    onset_tolerance: float = DEFAULT_ONSET_TOLERANCE,
    offset_ratio: float = DEFAULT_OFFSET_RATIO,
    offset_min_tolerance: float = DEFAULT_OFFSET_MIN_TOLERANCE,
    decode_config: Optional[DecodeConfig] = None,
    decoder: str = "python",
    predict_fn: Optional[Callable] = None,
    extract_events_fn: Optional[Callable] = None,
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
        predict_fn=predict_fn,
        normalize_audio=normalize_audio,
    )
    num_frames = int(stitched_probs_np.shape[0])

    if extract_events_fn is None and stitched_probs_np.shape[-1] >= VELOCITY_OFFSET + NUM_PIANO_KEYS:
        decoded = _decode_packed_with_backend(
            stitched_probs_np,
            duration_per_frame=dpf,
            config=active_decode_config,
            decoder=active_decoder,
        )
        est_notes = factored_notes_to_note_list(decoded.notes, include_velocity=include_velocity)
        ref_roll = notes_to_frame_roll(ref_notes, frame_hop=dpf, num_frames=num_frames)
        est_roll = notes_to_frame_roll(est_notes, frame_hop=dpf, num_frames=num_frames)
        tp = float(np.sum(est_roll & ref_roll))
        fp = float(np.sum(est_roll & ~ref_roll))
        fn = float(np.sum(~est_roll & ref_roll))
        denom = tp + fp + fn
        hit_rate = 1.0 if denom == 0.0 else float(tp / denom)
        return evaluate_notes(
            ref_notes,
            est_notes,
            ref_frames=ref_roll,
            est_frames=est_roll,
            frame_hop=dpf,
            onset_tolerance=onset_tolerance,
            offset_ratio=offset_ratio,
            offset_min_tolerance=offset_min_tolerance,
            hit_rate=hit_rate,
        )

    extractor = extract_events_fn or modelutil.extract_events
    est_events = extractor(stitched_probs_np)

    hit_rate = _compute_legacy_hit_rate(est_events, ref_notes, num_frames, dpf)

    ref_roll = notes_to_frame_roll(ref_notes, frame_hop=dpf, num_frames=num_frames)
    est_roll = notes_to_frame_roll(
        _events_to_quick_notes(est_events, dpf),
        frame_hop=dpf,
        num_frames=num_frames,
    )

    return evaluate_decoded_events(
        est_events,
        duration_per_frame=dpf,
        ref_notes=ref_notes,
        ref_frame_targets=ref_roll,
        est_frame_roll=est_roll,
        include_velocity=include_velocity,
        hit_rate=hit_rate,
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
    sample_rate: int = AudioToMidiDatasetLoader.SAMPLE_RATE,
    window_duration: float = MODEL_AUDIO_LENGTH,
    overlap: float = 0.5,
    include_velocity: bool = False,
    onset_tolerance: float = DEFAULT_ONSET_TOLERANCE,
    offset_ratio: float = DEFAULT_OFFSET_RATIO,
    offset_min_tolerance: float = DEFAULT_OFFSET_MIN_TOLERANCE,
    decode_config: Optional[DecodeConfig] = None,
    decoder: str = "python",
    predict_fn: Optional[Callable] = None,
    extract_events_fn: Optional[Callable] = None,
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
        include_velocity=include_velocity,
        onset_tolerance=onset_tolerance,
        offset_ratio=offset_ratio,
        offset_min_tolerance=offset_min_tolerance,
        decode_config=active_decode_config,
        decoder=active_decoder,
        predict_fn=predict_fn,
        extract_events_fn=extract_events_fn,
        normalize_audio=False,
    )


def evaluate_dataset(
    model,
    state,
    dataset_dir: Path,
    *,
    overlap: float = 0.5,
    include_velocity: bool = False,
    apply_sustain: bool = True,
    max_samples: Optional[int] = None,
    onset_tolerance: float = DEFAULT_ONSET_TOLERANCE,
    offset_ratio: float = DEFAULT_OFFSET_RATIO,
    offset_min_tolerance: float = DEFAULT_OFFSET_MIN_TOLERANCE,
    decode_config: Optional[DecodeConfig] = None,
    decoder: str = "python",
    predict_fn: Optional[Callable] = None,
    extract_events_fn: Optional[Callable] = None,
) -> Tuple[TranscriptionMetrics, Dict[str, TranscriptionMetrics]]:
    """Evaluate a checkpoint over a SwiftMidiBouncer-layout dataset directory.

    By default ``apply_sustain=True``, extending reference note offsets using inline pedal
    rows or companion ``.pedal.csv`` sidecars when present (a no-op on pedal-free 4-column
    CSVs), matching Rust training targets and MAESTRO evaluation.
    """
    if decode_config is not None:
        _validate_decode_config(decode_config)
    _validate_decoder(decoder)
    samples = discover_dataset_samples(dataset_dir)
    if max_samples is not None:
        samples = samples[:max_samples]

    per_sample: Dict[str, TranscriptionMetrics] = {}
    for sample_name, audio_path, csv_path in samples:
        ref_notes = load_notes_from_csv(csv_path, include_velocity=True, apply_sustain=apply_sustain)
        metrics = evaluate_sample(
            model,
            state,
            audio_path,
            ref_notes,
            overlap=overlap,
            include_velocity=include_velocity,
            onset_tolerance=onset_tolerance,
            offset_ratio=offset_ratio,
            offset_min_tolerance=offset_min_tolerance,
            decode_config=decode_config,
            decoder=decoder,
            predict_fn=predict_fn,
            extract_events_fn=extract_events_fn,
        )
        per_sample[sample_name] = metrics

    summary = aggregate_metrics(list(per_sample.values()))
    return summary, per_sample


def evaluate_maestro_split(
    model,
    state,
    maestro_dir: Path,
    *,
    split: str = "test",
    overlap: float = 0.5,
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
    extract_events_fn: Optional[Callable] = None,
) -> Tuple[TranscriptionMetrics, Dict[str, TranscriptionMetrics]]:
    """Evaluate a checkpoint over a MAESTRO v3.0.0 split (default: ``test``).

    By default ``apply_sustain=True``, extending reference note offsets while the sustain pedal
    (CC64 >= 64) is held, matching standard published MAESTRO evaluation (Onsets & Frames /
    Kong et al.). Pass ``apply_sustain=False`` to evaluate against raw MIDI note-off offsets.
    """
    if decode_config is not None:
        _validate_decode_config(decode_config)
    _validate_decoder(decoder)
    entries = load_maestro_metadata(maestro_dir, split=split, metadata_file=metadata_file)
    if max_samples is not None:
        entries = entries[:max_samples]

    per_sample: Dict[str, TranscriptionMetrics] = {}
    for entry in entries:
        parsed = parse_midi_file(entry.midi_path)
        ref_notes = parsed.to_note_list(apply_sustain=apply_sustain, include_velocity=True)
        metrics = evaluate_sample(
            model,
            state,
            entry.audio_path,
            ref_notes,
            overlap=overlap,
            include_velocity=include_velocity,
            onset_tolerance=onset_tolerance,
            offset_ratio=offset_ratio,
            offset_min_tolerance=offset_min_tolerance,
            decode_config=decode_config,
            decoder=decoder,
            predict_fn=predict_fn,
            extract_events_fn=extract_events_fn,
        )
        per_sample[entry.entry_id] = metrics

    summary = aggregate_metrics(list(per_sample.values()))
    return summary, per_sample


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
        "--use-ema",
        action="store_true",
        default=False,
        help="Load FP32 EMA weights ('ema_params') from the checkpoint instead of raw params.",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.5,
        help="Window overlap in seconds for stitched inference (default: 0.5).",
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
            "ending inside a pedal hold to pedal release (default: disabled)."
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
    ):
        value = getattr(args, attr)
        if value is not None and (not math.isfinite(value) or not (0.0 < value < 1.0)):
            parser.error(f"{flag} must be finite and in (0.0, 1.0), got {value}")
    if args.min_gap_frames is not None and args.min_gap_frames < 0:
        parser.error(f"--min-gap-frames must be >= 0, got {args.min_gap_frames}")
    return args


def build_decode_config(args: argparse.Namespace) -> DecodeConfig:
    defaults = DecodeConfig()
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
            pedal_extend_threshold=(
                defaults.pedal_extend_threshold
                if getattr(args, "pedal_extend_threshold", None) is None
                else float(args.pedal_extend_threshold)
            ),
        )
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    decode_config = build_decode_config(args)

    jax.threefry_partitionable(True)
    if args.use_ema:
        model, state = load_newest_checkpoint(args.checkpoint, use_ema=True)
    else:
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
            "use_ema": bool(args.use_ema),
            "decode_config": {
                "onset_threshold": decode_config.onset_threshold,
                "offset_threshold": decode_config.offset_threshold,
                "frame_threshold": decode_config.frame_threshold,
                "min_gap_frames": decode_config.min_gap_frames,
                "velocity_readout": decode_config.velocity_readout,
                "pedal_extend_threshold": decode_config.pedal_extend_threshold,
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
