from concurrent.futures import ThreadPoolExecutor
import hashlib
import random
import types
import warnings
import numpy as np
from functools import partial
from pathlib import Path
import os
from scipy.signal import resample_poly
import soundfile as sf

import jax.numpy as jnp
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from jaxtyping import Array, Float, Integer
from numpy.typing import NDArray
from typing import Optional, List, Sequence, Tuple
from threading import Lock
import math
import modelutil
from labels import (
    DEFAULT_ONSET_RADIUS_SECS,
    EventIntervalIndex,
    FRAME_SLICE,
    KEY_FRAME_SLICE,
    KEY_OFFSET_SLICE,
    NUM_PEDAL_CHANNELS,
    NUM_PIANO_KEYS,
    OFFSET_SLICE,
    ONSET_SLICE,
    PACKED_HEAD_DIM,
    PACKED_TARGET_DIM,
    PACKED_TARGET_WITH_KEY_RELEASE_DIM,
    PEDAL_SLICE,
    build_factored_targets,
    parse_events_csv,
    sustain_extend_notes,
    window_event_query_bounds,
)

# Packed target channel count: 88*4 (onset/offset/frame/velocity) + 3 (pedal) + 1 (pedal_mask) + 88 (velocity_mask)
MIDI_EVENT_VOCCAB_SIZE = PACKED_TARGET_DIM

MODEL_AUDIO_LENGTH = 5.0
AUDIO_EXTENSIONS = (".aac", ".aif", ".wav", ".flac")
SOUNDFILE_EXTENSIONS = (".aif", ".wav", ".flac")
NUM_VELOCITY_CATEGORIES = 127
FREQUENCY_CUTOFF = 8_000

def get_data_prep_config():
    return {
        "num_piano_keys": NUM_PIANO_KEYS,
        "num_pedal_channels": NUM_PEDAL_CHANNELS,
        "packed_target_dim": PACKED_TARGET_DIM,
        "onset_radius_secs": DEFAULT_ONSET_RADIUS_SECS,
        "midi_voccab_size": MIDI_EVENT_VOCCAB_SIZE,
        "max_event_timestamp": MODEL_AUDIO_LENGTH,
        "num_velocity_categories": NUM_VELOCITY_CATEGORIES,
    }


def derive_crop_start_sample(
    crop_seed: int,
    clip_idx: int,
    split_idx: int,
    total_samples: int,
    samples_per_window: int,
) -> Tuple[int, int]:
    """Deterministically sample a random training window ``(start_sample, samples_to_copy)``.

    Canonical single Python implementation matching Rust ``python.rs::derive_crop_start_sample``
    bit-for-bit via SHA-256 rejection sampling over ``(crop_seed, clip_idx, split_idx)``:
    - When ``total_samples <= samples_per_window``, returns ``(0, max(0, total_samples))``.
    - When ``total_samples > samples_per_window``, draws a signed offset uniformly from
      ``[-half_window, +half_window]`` around ``anchor = min(split_idx * spw, total_samples - spw)``
      and clamps ``anchor + offset`` to ``[0, total_samples - spw]`` so interior splits remain
      100% continuous uniform while first/last splits visit exact clip-start ``0`` and clip-end
      ``max_start`` ~50% of visits and explore shifted offsets/STFT phases the other ~50%.
    """
    n_total = max(0, int(total_samples))
    spw = int(samples_per_window)
    if spw <= 0 or n_total <= spw:
        return 0, n_total

    base_start = max(0, int(split_idx)) * spw
    max_start = n_total - spw
    half_window = spw // 2
    anchor = min(base_start, max_start)
    span = 2 * half_window + 1
    if span <= 1:
        return min(max(0, anchor), max_start), spw

    mask64 = (1 << 64) - 1
    h = hashlib.sha256()
    h.update((int(crop_seed) & mask64).to_bytes(8, "little"))
    h.update((int(clip_idx) & mask64).to_bytes(8, "little"))
    h.update((int(split_idx) & mask64).to_bytes(8, "little"))
    digest = h.digest()

    two64 = 1 << 64
    limit = two64 - (two64 % span)
    raw_offset: Optional[int] = None
    for byte_off in (0, 8, 16, 24):
        word = int.from_bytes(digest[byte_off : byte_off + 8], "little")
        if word < limit:
            raw_offset = int(word % span) - half_window
            break
    if raw_offset is None:
        fallback = int.from_bytes(digest[:8], "little")
        raw_offset = int(fallback % span) - half_window

    start_sample = min(max(0, anchor + raw_offset), max_start)
    return start_sample, spw


class AudioToMidiDatasetLoader:
    SAMPLE_RATE = 2 * FREQUENCY_CUTOFF
    _warned_legacy_crop_fallback = False
    _preloaded_rust_supports_crop_seed: Optional[bool] = None

    @staticmethod
    def _is_unsupported_apply_sustain_error(exc: TypeError) -> bool:
        msg = str(exc)
        return "apply_sustain" in msg or "unexpected keyword argument" in msg

    @staticmethod
    def _is_unsupported_random_crop_seed_error(exc: TypeError) -> bool:
        msg = str(exc)
        return "random_crop_seed" in msg

    @classmethod
    def _note_legacy_crop_fallback_once(cls) -> None:
        if not cls._warned_legacy_crop_fallback:
            cls._warned_legacy_crop_fallback = True
            warnings.warn(
                "Installed 'modelutil' extension predates 'random_crop_seed'; using Python "
                "random-crop windowing + modelutil.transform_events_and_audio fallback "
                "(rebuild rust-plugins via maturin for native Rust crop slicing).",
                RuntimeWarning,
                stacklevel=3,
            )

    @staticmethod
    def _normalize_stereo_f16_roundtrip(raw_stereo: np.ndarray) -> np.ndarray:
        """Match Rust ``python.rs::normalize_stereo_samples`` + ``f16::to_f32()`` bit-for-bit."""
        if raw_stereo.size == 0 or raw_stereo.shape[1] == 0:
            return np.zeros((2, 0), dtype=np.float32)
        total_max = float(np.max(np.abs(raw_stereo)))
        quiet_cutoff = float(np.float32(0.05))
        if total_max <= quiet_cutoff or not math.isfinite(total_max):
            return raw_stereo.astype(np.float16).astype(np.float32)
        variance = float(np.mean(raw_stereo.astype(np.float64) ** 2))
        if variance <= 0.0 or not math.isfinite(variance):
            return raw_stereo.astype(np.float16).astype(np.float32)
        adjustment = math.sqrt(1.0 / variance)
        return (raw_stereo.astype(np.float64) * adjustment).astype(np.float16).astype(np.float32)

    @staticmethod
    def _sha256_names_u64(names: Sequence[str]) -> int:
        h = hashlib.sha256()
        for name in names:
            h.update(name.encode("utf-8"))
            h.update(b"\x00")
        return int.from_bytes(h.digest()[:8], "little")

    @classmethod
    def _window_preloaded_random_crop_python(
        cls,
        dataset_dir: Path,
        samples: List[str],
        preloaded: List[np.ndarray],
        sample_rate: int,
        audio_duration: float,
        num_model_output_frames: int,
        *,
        apply_sustain: bool,
        include_finger_release: bool,
        random_crop_seed: int,
        transform_settings=None,
        farfield_positive_mask: Optional[np.ndarray] = None,
        already_normalized_flags: Optional[Sequence[bool]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Slice preloaded stereo clips at deterministic random crop offsets and align CSV targets.

        Parses each clip's CSV once per clip into an ``EventIntervalIndex`` and evaluates window
        targets on the exact ``sample_grid=(start_sample, sample_rate, samples_per_window)``,
        routing batch audio augmentations through ``modelutil.transform_events_and_audio``.
        """
        cls._note_legacy_crop_fallback_once()
        root = Path(dataset_dir)
        samples_per_window = int(float(sample_rate) * float(audio_duration))
        num_frames = max(0, int(num_model_output_frames))
        dpf = float(audio_duration) / float(num_frames) if num_frames > 0 else 0.0
        target_dim = (
            PACKED_TARGET_WITH_KEY_RELEASE_DIM if include_finger_release else MIDI_EVENT_VOCCAB_SIZE
        )

        audio_windows: List[np.ndarray] = []
        event_windows: List[np.ndarray] = []
        loaded_names: List[str] = []
        clip_window_counts: List[int] = []

        for clip_idx, (sample_name, raw_stereo) in enumerate(zip(samples, preloaded)):
            is_pre_norm = (
                bool(already_normalized_flags[clip_idx])
                if already_normalized_flags is not None
                else False
            )
            norm_stereo = (
                np.ascontiguousarray(raw_stereo, dtype=np.float32)
                if is_pre_norm
                else cls._normalize_stereo_f16_roundtrip(raw_stereo)
            )
            num_samples = int(norm_stereo.shape[1])
            num_splits = (
                0
                if samples_per_window <= 0
                else int(math.ceil(num_samples / float(samples_per_window)))
            )

            raw_note_idx: Optional[EventIntervalIndex] = None
            active_note_idx: Optional[EventIntervalIndex] = None
            pedal_idx: Optional[EventIntervalIndex] = None
            parsed_has_pedal = False
            has_pedals = False

            if num_splits > 0:
                csv_path = root / f"{sample_name}.csv"
                pedal_path = csv_path.with_suffix(".pedal.csv")
                parsed_notes, parsed_pedals, parsed_has_pedal = parse_events_csv(
                    csv_path, pedal_path if pedal_path.is_file() else None
                )
                has_pedals = bool(parsed_pedals)
                raw_note_idx = EventIntervalIndex.from_notes(parsed_notes, pre_sorted=True)
                if apply_sustain and has_pedals:
                    ext_notes = sustain_extend_notes(parsed_notes, parsed_pedals)
                    active_note_idx = EventIntervalIndex.from_notes(ext_notes, pre_sorted=True)
                else:
                    active_note_idx = raw_note_idx
                pedal_idx = EventIntervalIndex.from_pedals(parsed_pedals, pre_sorted=True)

            sample_file_str = f"{dataset_dir}/{sample_name}"
            clip_count = 0
            for split in range(num_splits):
                base_start = split * samples_per_window
                base_copy = min(samples_per_window, num_samples - base_start)
                if base_copy <= samples_per_window // 2:
                    continue
                start_sample, samples_to_copy = derive_crop_start_sample(
                    int(random_crop_seed),
                    clip_idx,
                    split,
                    num_samples,
                    samples_per_window,
                )
                valid_frames = (
                    0
                    if (samples_to_copy <= 0 or samples_per_window <= 0)
                    else min(
                        num_frames,
                        (samples_to_copy * num_frames + samples_per_window - 1)
                        // samples_per_window,
                    )
                )
                window_start_sec = float(start_sample) / float(sample_rate)
                sample_grid = (start_sample, int(sample_rate), samples_per_window)

                assert active_note_idx is not None and pedal_idx is not None
                (note_lo, note_hi), (pedal_lo, pedal_hi) = window_event_query_bounds(
                    window_start_sec, valid_frames, dpf
                )
                win_notes = active_note_idx.query(note_lo, note_hi)
                win_pedals = pedal_idx.query(pedal_lo, pedal_hi)
                primary = build_factored_targets(
                    win_notes,
                    num_frames=num_frames,
                    duration_per_frame=dpf,
                    pedals=win_pedals,
                    has_pedal=parsed_has_pedal,
                    window_start_sec=window_start_sec,
                    valid_frames=valid_frames,
                    pre_sorted=True,
                    sample_grid=sample_grid,
                )
                if include_finger_release:
                    if apply_sustain and has_pedals:
                        assert raw_note_idx is not None
                        win_raw_notes = raw_note_idx.query(note_lo, note_hi)
                        raw_targets = build_factored_targets(
                            win_raw_notes,
                            num_frames=num_frames,
                            duration_per_frame=dpf,
                            pedals=win_pedals,
                            has_pedal=parsed_has_pedal,
                            window_start_sec=window_start_sec,
                            valid_frames=valid_frames,
                            pre_sorted=True,
                            sample_grid=sample_grid,
                        )
                        win_events = np.concatenate(
                            [primary, raw_targets[:, OFFSET_SLICE], raw_targets[:, FRAME_SLICE]],
                            axis=-1,
                        )
                    else:
                        win_events = np.concatenate(
                            [primary, primary[:, OFFSET_SLICE], primary[:, FRAME_SLICE]],
                            axis=-1,
                        )
                else:
                    win_events = primary

                win_audio = np.zeros((2, samples_per_window), dtype=np.float32)
                if samples_to_copy > 0:
                    win_audio[:, :samples_to_copy] = norm_stereo[
                        :, start_sample : start_sample + samples_to_copy
                    ]

                audio_windows.append(win_audio)
                event_windows.append(np.asarray(win_events, dtype=np.float32))
                loaded_names.append(f"{sample_file_str}+{split}")
                clip_count += 1

            clip_window_counts.append(clip_count)

        if not audio_windows:
            audio_arr = np.zeros((0, 2, samples_per_window), dtype=np.float32)
            events_arr = np.zeros((0, num_frames, target_dim), dtype=np.float32)
        else:
            audio_arr = np.ascontiguousarray(np.stack(audio_windows, axis=0), dtype=np.float32)
            events_arr = np.ascontiguousarray(np.stack(event_windows, axis=0), dtype=np.float32)

        if transform_settings is not None:
            window_ff_mask: Optional[np.ndarray] = None
            if farfield_positive_mask is not None:
                expanded = []
                for eligible, count in zip(farfield_positive_mask, clip_window_counts):
                    expanded.extend([bool(eligible)] * int(count))
                window_ff_mask = np.asarray(expanded, dtype=bool)

            if hasattr(modelutil, "transform_events_and_audio"):
                orig_seed = getattr(transform_settings, "seed", None)
                restore_seed = False
                if orig_seed is not None and audio_arr.shape[0] > 0:
                    real_hash = cls._sha256_names_u64(loaded_names)
                    dummy_hash = cls._sha256_names_u64(
                        [f"sample_{b}" for b in range(audio_arr.shape[0])]
                    )
                    adjusted_seed = (int(orig_seed) ^ real_hash ^ dummy_hash) & ((1 << 64) - 1)
                    try:
                        transform_settings.seed = adjusted_seed
                        restore_seed = True
                    except AttributeError:
                        pass
                try:
                    tf_kw = {}
                    if window_ff_mask is not None:
                        tf_kw["farfield_positive_mask"] = window_ff_mask
                    audio_arr, events_arr = modelutil.transform_events_and_audio(
                        audio_arr,
                        events_arr,
                        transform_settings,
                        allow_stereo_augment_on_mono=True,
                        sample_rate=int(sample_rate),
                        **tf_kw,
                    )
                finally:
                    if restore_seed:
                        transform_settings.seed = orig_seed
            else:
                alpha = float(getattr(transform_settings, "label_smoothing_alpha", 0.0) or 0.0)
                if alpha > 0.0 and events_arr.size > 0:
                    slices = (ONSET_SLICE, OFFSET_SLICE, FRAME_SLICE, PEDAL_SLICE)
                    if events_arr.shape[2] == PACKED_TARGET_WITH_KEY_RELEASE_DIM:
                        slices = (*slices, KEY_OFFSET_SLICE, KEY_FRAME_SLICE)
                    for sl in slices:
                        events_arr[:, :, sl] = np.clip(events_arr[:, :, sl], alpha, 1.0 - alpha)

        return events_arr, audio_arr, loaded_names

    _decode_pool_lock = Lock()
    _decode_pools: dict[int, ThreadPoolExecutor] = {}

    @classmethod
    def _reset_decode_pools_after_fork(cls) -> None:
        """Reset decode thread pools and lock in a forked child without acquiring parent lock."""
        cls._decode_pool_lock = Lock()
        cls._decode_pools = {}

    @classmethod
    def _get_decode_pool(cls, max_workers: int) -> ThreadPoolExecutor:
        with cls._decode_pool_lock:
            pool = cls._decode_pools.get(max_workers)
            if pool is None:
                pool = ThreadPoolExecutor(max_workers=max_workers)
                cls._decode_pools[max_workers] = pool
            return pool

    @staticmethod
    def _decode_audio_soundfile(audio_path: Path, sample_rate: int) -> np.ndarray:
        """Decode a FLAC/WAV/AIF file in-process via libsndfile to C-contiguous ``(2, N)`` float32.

        Channel semantics match native Rust WAV decoding (``distractor.rs::read_plain_wav``) and
        piped FFmpeg:
        - 1 channel (mono): duplicated to L=R at 0 dB.
        - 2 channels (stereo): preserved as ``(L, R)``.
        - >2 channels (multichannel): averaged across all channels to mono and duplicated to L=R
          so center/surround channels are never silently discarded.
        """
        data, file_sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        if data.shape[0] == 0 or data.shape[1] == 0:
            return np.zeros((2, 0), dtype=np.float32)
        if data.shape[1] == 1:
            ch = np.ascontiguousarray(data[:, 0], dtype=np.float32)
            stereo = np.stack([ch, ch], axis=0)
        elif data.shape[1] == 2:
            stereo = np.ascontiguousarray(data.T, dtype=np.float32)
        else:
            mono = np.mean(data, axis=1, dtype=np.float32)
            stereo = np.stack([mono, mono], axis=0)

        target_sr = int(sample_rate)
        if int(file_sr) != target_sr and stereo.shape[1] > 0:
            gcd = math.gcd(int(file_sr), target_sr)
            up = target_sr // gcd
            down = int(file_sr) // gcd
            left = resample_poly(stereo[0], up, down)
            right = resample_poly(stereo[1], up, down)
            stereo = np.ascontiguousarray(np.stack([left, right], axis=0), dtype=np.float32)
        return stereo

    @classmethod
    def _resolve_soundfile_batch(cls, dataset_dir: Path, samples: List[str]) -> Optional[List[Path]]:
        """Resolve each sample to an existing libsndfile-readable path, preserving ``AUDIO_EXTENSIONS`` order."""
        root = Path(dataset_dir)
        resolved: List[Path] = []
        for sample in samples:
            found_path: Optional[Path] = None
            found_ext: Optional[str] = None
            for ext in AUDIO_EXTENSIONS:
                candidate = root / f"{sample}{ext}"
                if candidate.exists():
                    found_path = candidate
                    found_ext = ext
                    break
            if found_path is None or found_ext not in SOUNDFILE_EXTENSIONS:
                return None
            resolved.append(found_path)
        return resolved

    @classmethod
    def _preload_soundfile_batch(
        cls,
        resolved_paths: List[Path],
        sample_rate: int,
    ) -> Optional[List[np.ndarray]]:
        """Decode a batch of FLAC/WAV/AIF clips in-process with zero ffmpeg subprocess spawns."""
        if not resolved_paths:
            return []
        rayon_env = os.environ.get("RAYON_NUM_THREADS", "").strip()
        if rayon_env.isdigit() and int(rayon_env) > 0:
            decode_workers = min(int(rayon_env), 4, len(resolved_paths))
        else:
            decode_workers = min(4, max(1, os.cpu_count() or 1), len(resolved_paths))
        try:
            if decode_workers <= 1 or len(resolved_paths) <= 1:
                return [cls._decode_audio_soundfile(p, sample_rate) for p in resolved_paths]
            pool = cls._get_decode_pool(decode_workers)
            decode_fn = partial(cls._decode_audio_soundfile, sample_rate=sample_rate)
            return list(pool.map(decode_fn, resolved_paths))
        except Exception:
            return None

    @classmethod
    def _preload_any_audio_batch_for_crop(
        cls,
        dataset_dir: Path,
        samples: List[str],
        sample_rate: int,
    ) -> Optional[Tuple[List[np.ndarray], List[bool]]]:
        """Decode all clips in ``samples`` for Python random cropping, supporting AAC via ``load_full_audio``."""
        root = Path(dataset_dir)
        audio_list: List[np.ndarray] = []
        pre_normalized: List[bool] = []
        has_load_full = hasattr(modelutil, "load_full_audio")
        for sample in samples:
            found_path: Optional[Path] = None
            found_ext: Optional[str] = None
            for ext in AUDIO_EXTENSIONS:
                candidate = root / f"{sample}{ext}"
                if candidate.exists():
                    found_path = candidate
                    found_ext = ext
                    break
            if found_path is None:
                return None
            if found_ext in SOUNDFILE_EXTENSIONS:
                try:
                    audio_list.append(cls._decode_audio_soundfile(found_path, int(sample_rate)))
                    pre_normalized.append(False)
                    continue
                except Exception:
                    pass
            if not has_load_full:
                return None
            full_norm = modelutil.load_full_audio(str(found_path), int(sample_rate))
            audio_list.append(np.ascontiguousarray(full_norm, dtype=np.float32))
            pre_normalized.append(True)
        return audio_list, pre_normalized

    @staticmethod
    def _should_use_preloaded_rust(
        legacy_attr: str,
        preloaded_attr: str,
        skip_cache: bool = False,
    ) -> bool:
        """Use the in-process soundfile + preloaded Rust path unless the legacy hook is mocked.

        ``skip_cache`` is retained as an accepted no-op parameter for call-site compatibility
        after removing the legacy bincode disk cache.
        """
        del skip_cache
        if not hasattr(modelutil, preloaded_attr):
            return False
        legacy_fn = getattr(modelutil, legacy_attr, None)
        if legacy_fn is not None and not isinstance(legacy_fn, types.BuiltinFunctionType):
            return False
        return True

    @classmethod
    def load_samples(
        cls,
        dataset_dir: Path,
        num_model_output_frames: int,
        samples: List[str],
        sample_rate: int,
        audio_duration: float,
        skip_cache: bool = False,
        apply_sustain: bool = True,
        include_finger_release: bool = False,
        random_crop_seed: Optional[int] = None,
    ):
        crop_seed_u64 = (
            None if random_crop_seed is None else (int(random_crop_seed) & ((1 << 64) - 1))
        )
        extra_kw: dict = {"include_finger_release": True} if include_finger_release else {}
        if crop_seed_u64 is not None:
            extra_kw["random_crop_seed"] = crop_seed_u64
        target_dim = PACKED_TARGET_WITH_KEY_RELEASE_DIM if include_finger_release else MIDI_EVENT_VOCCAB_SIZE

        legacy_fn = getattr(modelutil, "load_events_and_audio", None)
        legacy_is_mocked = legacy_fn is not None and not isinstance(
            legacy_fn, types.BuiltinFunctionType
        )
        if not legacy_is_mocked and (
            crop_seed_u64 is not None
            or cls._should_use_preloaded_rust(
                "load_events_and_audio",
                "load_events_and_preloaded_audio",
                skip_cache=skip_cache,
            )
        ):
            resolved = cls._resolve_soundfile_batch(Path(dataset_dir), samples)
            if resolved is not None:
                preloaded = cls._preload_soundfile_batch(resolved, int(sample_rate))
                if preloaded is not None:
                    if hasattr(modelutil, "load_events_and_preloaded_audio") and (
                        crop_seed_u64 is None or cls._preloaded_rust_supports_crop_seed is not False
                    ):
                        try:
                            audio_arr, events_arr, sample_names = modelutil.load_events_and_preloaded_audio(
                                str(dataset_dir),
                                samples,
                                preloaded,
                                sample_rate,
                                audio_duration,
                                num_model_output_frames,
                                apply_sustain=apply_sustain,
                                **extra_kw,
                            )
                            if crop_seed_u64 is not None:
                                cls._preloaded_rust_supports_crop_seed = True
                            return events_arr, audio_arr, sample_names
                        except TypeError as exc:
                            if crop_seed_u64 is None or not cls._is_unsupported_random_crop_seed_error(exc):
                                raise
                            cls._preloaded_rust_supports_crop_seed = False
                    if crop_seed_u64 is not None:
                        return cls._window_preloaded_random_crop_python(
                            Path(dataset_dir),
                            samples,
                            preloaded,
                            int(sample_rate),
                            float(audio_duration),
                            int(num_model_output_frames),
                            apply_sustain=apply_sustain,
                            include_finger_release=include_finger_release,
                            random_crop_seed=crop_seed_u64,
                        )
            elif crop_seed_u64 is not None and cls._preloaded_rust_supports_crop_seed is False:
                mixed_preloaded = cls._preload_any_audio_batch_for_crop(
                    Path(dataset_dir), samples, int(sample_rate)
                )
                if mixed_preloaded is not None:
                    pre_audio, pre_norm_flags = mixed_preloaded
                    return cls._window_preloaded_random_crop_python(
                        Path(dataset_dir),
                        samples,
                        pre_audio,
                        int(sample_rate),
                        float(audio_duration),
                        int(num_model_output_frames),
                        apply_sustain=apply_sustain,
                        include_finger_release=include_finger_release,
                        random_crop_seed=crop_seed_u64,
                        already_normalized_flags=pre_norm_flags,
                    )

        try:
            audio_samples, midi_events, sample_names = modelutil.load_events_and_audio(
                str(dataset_dir),
                samples,
                sample_rate,
                audio_duration,
                num_model_output_frames,
                skip_cache,
                apply_sustain=apply_sustain,
                **extra_kw,
            )
        except TypeError as exc:
            if crop_seed_u64 is not None and cls._is_unsupported_random_crop_seed_error(exc):
                cls._preloaded_rust_supports_crop_seed = False
                if not legacy_is_mocked:
                    mixed_preloaded = cls._preload_any_audio_batch_for_crop(
                        Path(dataset_dir), samples, int(sample_rate)
                    )
                    if mixed_preloaded is not None:
                        pre_audio, pre_norm_flags = mixed_preloaded
                        return cls._window_preloaded_random_crop_python(
                            Path(dataset_dir),
                            samples,
                            pre_audio,
                            int(sample_rate),
                            float(audio_duration),
                            int(num_model_output_frames),
                            apply_sustain=apply_sustain,
                            include_finger_release=include_finger_release,
                            random_crop_seed=crop_seed_u64,
                            already_normalized_flags=pre_norm_flags,
                        )
                    raise RuntimeError(
                        "Installed 'modelutil' extension does not support 'random_crop_seed' and "
                        "audio clips could not be preloaded for Python random cropping. "
                        "Rebuild 'rust-plugins' (e.g. via maturin) or pass random_crop=False."
                    ) from exc
                fallback_kw = {"include_finger_release": True} if include_finger_release else {}
                try:
                    audio_samples, midi_events, sample_names = modelutil.load_events_and_audio(
                        str(dataset_dir),
                        samples,
                        sample_rate,
                        audio_duration,
                        num_model_output_frames,
                        skip_cache,
                        apply_sustain=apply_sustain,
                        **fallback_kw,
                    )
                except TypeError as inner_exc:
                    if not cls._is_unsupported_apply_sustain_error(inner_exc) or include_finger_release:
                        raise
                    if apply_sustain:
                        raise RuntimeError(
                            "Installed 'modelutil' extension does not support 'apply_sustain=True'. "
                            "Rebuild the Rust extension (e.g. via maturin) or pass apply_sustain=False / --no-apply-sustain."
                        ) from inner_exc
                    audio_samples, midi_events, sample_names = modelutil.load_events_and_audio(
                        str(dataset_dir),
                        samples,
                        sample_rate,
                        audio_duration,
                        num_model_output_frames,
                        skip_cache,
                    )
            else:
                if not cls._is_unsupported_apply_sustain_error(exc) or include_finger_release:
                    raise
                if apply_sustain:
                    raise RuntimeError(
                        "Installed 'modelutil' extension does not support 'apply_sustain=True'. "
                        "Rebuild the Rust extension (e.g. via maturin) or pass apply_sustain=False / --no-apply-sustain."
                    ) from exc
                audio_samples, midi_events, sample_names = modelutil.load_events_and_audio(
                    str(dataset_dir),
                    samples,
                    sample_rate,
                    audio_duration,
                    num_model_output_frames,
                    skip_cache,
                )
        if len(audio_samples) == 0:
            audio_samples = np.zeros((0, 2, int(sample_rate * audio_duration)), dtype=np.float32)
            midi_events = np.zeros((0, num_model_output_frames, target_dim), dtype=np.float32)
        else:
            audio_samples = np.stack(audio_samples)
            midi_events = np.stack(midi_events)

        return midi_events, audio_samples, sample_names
    
    @staticmethod
    def _validate_optional_bool_mask(
        mask: Optional[Sequence[bool]],
        expected_len: int,
        arg_name: str,
    ) -> Optional[np.ndarray]:
        if mask is None:
            return None
        if isinstance(mask, np.ndarray):
            if mask.ndim != 1:
                raise ValueError(f"{arg_name} must be a 1D bool array, got shape {mask.shape}")
            if mask.dtype != np.bool_:
                raise TypeError(f"{arg_name} must have dtype=bool, got {mask.dtype}")
            arr = np.ascontiguousarray(mask, dtype=bool)
        else:
            vals = list(mask)
            for item in vals:
                if not isinstance(item, (bool, np.bool_)):
                    raise TypeError(f"{arg_name} elements must be bool, got {type(item).__name__}")
            arr = np.asarray(vals, dtype=bool)
        if arr.shape[0] != expected_len:
            raise ValueError(
                f"{arg_name} length {arr.shape[0]} does not match expected length {expected_len}"
            )
        return arr

    @classmethod
    def load_samples_with_transformations(
        cls,
        dataset_dir: Path,
        num_model_output_frames: int,
        samples: List[str],
        sample_rate: int,
        audio_duration: float,
        transform_settings: modelutil.DatasetTransfromSettings,
        skip_cache: bool = False,
        apply_sustain: bool = True,
        include_finger_release: bool = False,
        farfield_positive_mask: Optional[Sequence[bool]] = None,
        random_crop_seed: Optional[int] = None,
    ):
        crop_seed_u64 = (
            None if random_crop_seed is None else (int(random_crop_seed) & ((1 << 64) - 1))
        )
        extra_kw: dict = {"include_finger_release": True} if include_finger_release else {}
        ff_mask_arr = cls._validate_optional_bool_mask(
            farfield_positive_mask, len(samples), "farfield_positive_mask"
        )
        if ff_mask_arr is not None:
            extra_kw["farfield_positive_mask"] = ff_mask_arr
        if crop_seed_u64 is not None:
            extra_kw["random_crop_seed"] = crop_seed_u64
        target_dim = PACKED_TARGET_WITH_KEY_RELEASE_DIM if include_finger_release else MIDI_EVENT_VOCCAB_SIZE

        legacy_fn = getattr(modelutil, "load_events_and_audio_with_transformations", None)
        legacy_is_mocked = legacy_fn is not None and not isinstance(
            legacy_fn, types.BuiltinFunctionType
        )
        if not legacy_is_mocked and (
            crop_seed_u64 is not None
            or cls._should_use_preloaded_rust(
                "load_events_and_audio_with_transformations",
                "load_events_and_preloaded_audio_with_transformations",
                skip_cache=skip_cache,
            )
        ):
            resolved = cls._resolve_soundfile_batch(Path(dataset_dir), samples)
            if resolved is not None:
                preloaded = cls._preload_soundfile_batch(resolved, int(sample_rate))
                if preloaded is not None:
                    if hasattr(modelutil, "load_events_and_preloaded_audio_with_transformations") and (
                        crop_seed_u64 is None or cls._preloaded_rust_supports_crop_seed is not False
                    ):
                        try:
                            audio_arr, events_arr, sample_names = (
                                modelutil.load_events_and_preloaded_audio_with_transformations(
                                    str(dataset_dir),
                                    samples,
                                    preloaded,
                                    sample_rate,
                                    audio_duration,
                                    num_model_output_frames,
                                    transform_settings,
                                    apply_sustain=apply_sustain,
                                    **extra_kw,
                                )
                            )
                            if crop_seed_u64 is not None:
                                cls._preloaded_rust_supports_crop_seed = True
                            return events_arr, audio_arr, sample_names
                        except TypeError as exc:
                            if crop_seed_u64 is None or not cls._is_unsupported_random_crop_seed_error(exc):
                                raise
                            cls._preloaded_rust_supports_crop_seed = False
                    if crop_seed_u64 is not None:
                        return cls._window_preloaded_random_crop_python(
                            Path(dataset_dir),
                            samples,
                            preloaded,
                            int(sample_rate),
                            float(audio_duration),
                            int(num_model_output_frames),
                            apply_sustain=apply_sustain,
                            include_finger_release=include_finger_release,
                            random_crop_seed=crop_seed_u64,
                            transform_settings=transform_settings,
                            farfield_positive_mask=ff_mask_arr,
                        )
            elif crop_seed_u64 is not None and cls._preloaded_rust_supports_crop_seed is False:
                mixed_preloaded = cls._preload_any_audio_batch_for_crop(
                    Path(dataset_dir), samples, int(sample_rate)
                )
                if mixed_preloaded is not None:
                    pre_audio, pre_norm_flags = mixed_preloaded
                    return cls._window_preloaded_random_crop_python(
                        Path(dataset_dir),
                        samples,
                        pre_audio,
                        int(sample_rate),
                        float(audio_duration),
                        int(num_model_output_frames),
                        apply_sustain=apply_sustain,
                        include_finger_release=include_finger_release,
                        random_crop_seed=crop_seed_u64,
                        transform_settings=transform_settings,
                        farfield_positive_mask=ff_mask_arr,
                        already_normalized_flags=pre_norm_flags,
                    )

        try:
            audio_samples, midi_events, sample_names = modelutil.load_events_and_audio_with_transformations(
                str(dataset_dir),
                samples,
                sample_rate,
                audio_duration,
                num_model_output_frames,
                transform_settings,
                skip_cache,
                apply_sustain=apply_sustain,
                **extra_kw,
            )
        except TypeError as exc:
            if crop_seed_u64 is not None and cls._is_unsupported_random_crop_seed_error(exc):
                cls._preloaded_rust_supports_crop_seed = False
                if not legacy_is_mocked:
                    mixed_preloaded = cls._preload_any_audio_batch_for_crop(
                        Path(dataset_dir), samples, int(sample_rate)
                    )
                    if mixed_preloaded is not None:
                        pre_audio, pre_norm_flags = mixed_preloaded
                        return cls._window_preloaded_random_crop_python(
                            Path(dataset_dir),
                            samples,
                            pre_audio,
                            int(sample_rate),
                            float(audio_duration),
                            int(num_model_output_frames),
                            apply_sustain=apply_sustain,
                            include_finger_release=include_finger_release,
                            random_crop_seed=crop_seed_u64,
                            transform_settings=transform_settings,
                            farfield_positive_mask=ff_mask_arr,
                            already_normalized_flags=pre_norm_flags,
                        )
                    raise RuntimeError(
                        "Installed 'modelutil' extension does not support 'random_crop_seed' and "
                        "audio clips could not be preloaded for Python random cropping. "
                        "Rebuild 'rust-plugins' (e.g. via maturin) or pass random_crop=False."
                    ) from exc
                fallback_kw: dict = {"include_finger_release": True} if include_finger_release else {}
                if ff_mask_arr is not None:
                    fallback_kw["farfield_positive_mask"] = ff_mask_arr
                try:
                    audio_samples, midi_events, sample_names = (
                        modelutil.load_events_and_audio_with_transformations(
                            str(dataset_dir),
                            samples,
                            sample_rate,
                            audio_duration,
                            num_model_output_frames,
                            transform_settings,
                            skip_cache,
                            apply_sustain=apply_sustain,
                            **fallback_kw,
                        )
                    )
                except TypeError as inner_exc:
                    if (
                        not cls._is_unsupported_apply_sustain_error(inner_exc)
                        or include_finger_release
                        or ff_mask_arr is not None
                    ):
                        raise
                    if apply_sustain:
                        raise RuntimeError(
                            "Installed 'modelutil' extension does not support 'apply_sustain=True'. "
                            "Rebuild the Rust extension (e.g. via maturin) or pass apply_sustain=False / --no-apply-sustain."
                        ) from inner_exc
                    audio_samples, midi_events, sample_names = (
                        modelutil.load_events_and_audio_with_transformations(
                            str(dataset_dir),
                            samples,
                            sample_rate,
                            audio_duration,
                            num_model_output_frames,
                            transform_settings,
                            skip_cache,
                        )
                    )
            else:
                if (
                    not cls._is_unsupported_apply_sustain_error(exc)
                    or include_finger_release
                    or ff_mask_arr is not None
                ):
                    raise
                if apply_sustain:
                    raise RuntimeError(
                        "Installed 'modelutil' extension does not support 'apply_sustain=True'. "
                        "Rebuild the Rust extension (e.g. via maturin) or pass apply_sustain=False / --no-apply-sustain."
                    ) from exc
                audio_samples, midi_events, sample_names = modelutil.load_events_and_audio_with_transformations(
                    str(dataset_dir),
                    samples,
                    sample_rate,
                    audio_duration,
                    num_model_output_frames,
                    transform_settings,
                    skip_cache,
                )
        if len(audio_samples) == 0:
            audio_samples = np.zeros((0, 2, int(sample_rate * audio_duration)), dtype=np.float32)
            midi_events = np.zeros((0, num_model_output_frames, target_dim), dtype=np.float32)
        else:
            audio_samples = np.stack(audio_samples)
            midi_events = np.stack(midi_events)

        return midi_events, audio_samples, sample_names

    @classmethod
    def load_and_slice_full_audio(cls, filename: Path, overlap: float = 0.5):
        audio_samples = modelutil.load_full_audio(str(filename), AudioToMidiDatasetLoader.SAMPLE_RATE)

        window_size = round(MODEL_AUDIO_LENGTH * AudioToMidiDatasetLoader.SAMPLE_RATE)
        overlap = round(overlap * AudioToMidiDatasetLoader.SAMPLE_RATE)

        step = window_size - overlap
        n_windows = max(1, math.ceil((audio_samples.shape[1] - overlap) / step))
        windows = []
        for i in range(n_windows):
            window_samples = audio_samples[:, i * step:i * step + window_size]
            # Make sure the window has the exact length (i.e. pad the last window if necessary)
            window_samples = jnp.pad(window_samples, ((0,0), (0, window_size - window_samples.shape[1])), constant_values=(0,0))
            windows.append(window_samples)
        windowed = jnp.stack(windows)
        
        return windowed, MODEL_AUDIO_LENGTH

    @classmethod
    def load_sample_names(cls, dataset_dir: Path):
        dataset_root = Path(dataset_dir)
        audio_exts = set(AUDIO_EXTENSIONS)
        audio_names = set()
        csv_stems = []

        def _walk(cur_dir: Path, ancestors: frozenset) -> None:
            try:
                st = os.stat(cur_dir)
            except OSError:
                return
            dir_key = (st.st_dev, st.st_ino)
            if dir_key in ancestors:
                return
            next_ancestors = ancestors | {dir_key}
            try:
                entries = sorted(os.scandir(cur_dir), key=lambda e: e.name)
            except OSError:
                return
            for entry in entries:
                if entry.name.startswith("."):
                    continue
                entry_path = Path(entry.path)
                try:
                    is_dir = entry.is_dir(follow_symlinks=True)
                except OSError:
                    continue
                if is_dir:
                    _walk(entry_path, next_ancestors)
                    continue
                # Match exact lowercase extensions consistent with Rust's audio/CSV resolution.
                suffix = entry_path.suffix
                if suffix in audio_exts:
                    audio_names.add(str(entry_path.relative_to(dataset_root).with_suffix("")))
                elif suffix == ".csv":
                    csv_stems.append(str(entry_path.relative_to(dataset_root).with_suffix("")))

        if dataset_root.exists():
            _walk(dataset_root, frozenset())

        label_names = set()
        for rel_stem in csv_stems:
            if rel_stem.endswith(".pedal"):
                base_stem = rel_stem[: -len(".pedal")]
                if rel_stem in audio_names and base_stem in audio_names:
                    raise ValueError(
                        f"Ambiguous pedal sidecar '{rel_stem}.csv': both '{base_stem}' and '{rel_stem}' audio samples exist"
                    )
                if rel_stem not in audio_names:
                    continue
            label_names.add(rel_stem)

        if audio_names != label_names:
            audio_no_csv = audio_names - label_names
            csv_no_audio = label_names - audio_names
            raise ValueError(f"Did not find the same set of labels and samples!, {audio_no_csv}, {csv_no_audio}")

        return list(sorted(audio_names))


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=AudioToMidiDatasetLoader._reset_decode_pools_after_fork)


def plot_frequency_domain_audio(
    sample_name: str, samples: NDArray[jnp.float32],
    events: Float[Array, "frame_count midi_voccab_size"] = None,
):
    if events is None:
        fig, (ax1) = plt.subplots(nrows=1, ncols=1)
    else:
        fig, (ax1, ax3) = plt.subplots(nrows=2, ncols=1)

    # TODO: Consider showing the FFT again for viewability

    left_samples = samples[0][::5] # Downsample to every 5th sample to make plotting faster
    right_samples = samples[1][::5]
    ax1.plot(left_samples, label="Left")
    ax1.plot(right_samples, label="Right")
    ax1.set(
        ylabel="Amplitude",
        xlabel="Time [s]",
        title=f"Audio signal\n{sample_name}",
    )
    ax1.legend(loc='upper right')
    ax1.set_ylim(-5, 5)
    ax1.set_xlim(0, left_samples.shape[0])
    
    x_time_formatter = ticker.FuncFormatter(lambda x, pos: MODEL_AUDIO_LENGTH *  (x / left_samples.shape[0]))
    ax1.xaxis.set_major_formatter(x_time_formatter)

    ax1_twin = ax1.twiny()
    ax1_twin.set_xlim(0, samples.shape[1])
    ax1_twin.set_xlabel("Sample count")

    if events is not None:
        frame_roll = events[:, FRAME_SLICE] if events.shape[1] >= PACKED_HEAD_DIM else events
        X_events = jnp.arange(frame_roll.shape[0])
        Y_events = jnp.arange(frame_roll.shape[1])
        c_events = ax3.pcolor(X_events, Y_events, jnp.transpose(frame_roll))
        ax3.set(
            xlabel="Frame count",
            ylabel="Piano Key (0..87)",
        )
        fig.colorbar(c_events, orientation='horizontal')

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.08, top=0.90, bottom=0.08)

def plot_output_probs(sample_name: str, duration_per_frame: float, events: Float[Array, "frame_count midi_voccab_size"]):
    fig, ax1 = plt.subplots()

    frame_roll = events[:, FRAME_SLICE] if events.shape[1] >= PACKED_HEAD_DIM else events
    X = jnp.linspace(0.0, duration_per_frame * frame_roll.shape[0], frame_roll.shape[0])
    Y = jnp.arange(frame_roll.shape[1])
    c = ax1.pcolor(X, Y, jnp.transpose(frame_roll))
    ax1.set(
        title=f"Probs {sample_name}",
        xlabel="Time [s]",
        ylabel="Piano Key (0..87)",
    )
    fig.colorbar(c)

    ax1_twin = ax1.twiny()
    ax1_twin.set_xlim(0, frame_roll.shape[0])
    ax1_twin.set_xlabel("Frame count")

    return fig

def visualize_sample(
    sample_name: str,
    samples: Float[Array, "num_samples"],
    events: Integer[Array, "num_frames midi_voccab_size"],
):
    print(f"Sample name: {sample_name}")
    print("Samples shape:", samples.shape)
    print(f"Events shape: {events.shape}")
    plot_frequency_domain_audio(sample_name, samples, events=events)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Visualize samples from an audio-to-midi dataset.")
    parser.add_argument("dataset_dir", type=Path, help="Path to the dataset directory.")
    args = parser.parse_args()

    transform_settings = modelutil.DatasetTransfromSettings(
        pan_probability=0.8,
        channel_switch_probability=0.5,
        gain_probability=0.8,
        noise_probability=0.8,
        label_smoothing_alpha=0.005,
        tuning_jitter_probability=0.5,
        reverb_probability=0.5,
        eq_probability=0.5,
    )

    sample_names = AudioToMidiDatasetLoader.load_sample_names(args.dataset_dir)
    random.Random(42).shuffle(sample_names)
    for num, sample_name in enumerate(sample_names[:200]):
        events, audio, loaded_names = AudioToMidiDatasetLoader.load_samples_with_transformations(
            args.dataset_dir,
            num_model_output_frames=250,
            samples=[sample_name],
            sample_rate=AudioToMidiDatasetLoader.SAMPLE_RATE,
            audio_duration=MODEL_AUDIO_LENGTH,
            transform_settings=transform_settings,
        )
        if audio.shape[0] == 0:
            continue
        print(f"Audio shape {num}:", audio.shape)
        batch_idx = random.randint(0, audio.shape[0] - 1)
        visualize_sample(loaded_names[batch_idx], audio[batch_idx], events[batch_idx])
        plt.show(block=True)
