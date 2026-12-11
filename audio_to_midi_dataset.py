import csv
import glob
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import random
import threading
import time
import types
import numpy as np
from functools import partial
from pathlib import Path
import os
from scipy.signal import resample_poly
import soundfile as sf

import jax
import jax.experimental.mesh_utils as mesh_utils
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from jaxtyping import Array, Float, Integer
from numpy.typing import NDArray
from typing import Optional, List, Sequence
from threading import Lock
import math
import modelutil
from labels import (
    DEFAULT_ONSET_RADIUS_SECS,
    FRAME_SLICE,
    NUM_PEDAL_CHANNELS,
    NUM_PIANO_KEYS,
    PACKED_HEAD_DIM,
    PACKED_TARGET_DIM,
    PACKED_TARGET_WITH_KEY_RELEASE_DIM,
)

# Packed target channel count: 88*4 (onset/offset/frame/velocity) + 3 (pedal) + 1 (pedal_mask) + 88 (velocity_mask)
MIDI_EVENT_VOCCAB_SIZE = PACKED_TARGET_DIM

MODEL_AUDIO_LENGTH = 5.0
AUDIO_EXTENSIONS = (".aac", ".aif", ".wav", ".flac")
SOUNDFILE_EXTENSIONS = (".aif", ".wav", ".flac")
ACTIVE_EVENT_SEPARATOR = 2
BLANK_MIDI_EVENT = -1
BLANK_VELOCITY = 0
BLANK_DURATION = 0
NUM_VELOCITY_CATEGORIES = 127

SAMPLES_PER_FFT = 2 ** 12
WINDOW_OVERLAP = 0.97
COMPRESSION_FACTOR = None
FREQUENCY_CUTOFF = 8_000
LINEAR_SCALING = 180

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

def next_power_of_2(x):
    return 1 if x == 0 else 2 ** (x - 1).bit_length()

class CalculatedFrameDurationInvalid(Exception):
    def __init__(self, calculated, actual):
        super().__init__("Duration per frame mismatch")
        self.calculated_dpf = calculated
        self.actual_dpf = actual

# Overlap is in the percentage of the `window_size`` and should be in ]0;1[
@partial(jax.jit, static_argnames=["window_size", "overlap"])
def fft_audio(
    signal: NDArray[jnp.float32], window_size: int, overlap: float = 0.5
) -> NDArray[jnp.float32]:
    """Computes the spectrogram of an audio signal.
    """
    if window_size != next_power_of_2(window_size):
        raise ValueError("samples_per_fft must be a power of 2")
    hop_size = int(window_size * (1 - overlap))

    # Reshape the signal to match the expected input shape for conv_general_dilated_patches
    # The function expects (batch, spatial_dims..., features), so we add extra dimensions to fit
    signal = signal.reshape(1, -1, 1)  # Batch size = 1, 1 feature

    # Window the input signal and apply a Hann window
    # hann_window = jnp.hanning(window_size)
    fun_window = jnp.arange(window_size) * (-0.001)
    fun_window = jnp.exp(fun_window)

    patches = jax.lax.conv_general_dilated_patches(
        lhs=signal,
        filter_shape=(window_size,),
        window_strides=(hop_size,),
        padding='VALID',
        dimension_numbers=('NWC', 'WIO', 'NWC'),
    )
    windows = patches.squeeze(axis=(0,)) * fun_window

    # Apply the FFT
    @jax.jit
    def complex_absolute_value(complex_numbers):
        # It is pretty lol that coremltools does not currently implement the absolute value
        # of a complex number, so we can not use jnp.absolute.
        # However, it does support extracting the real and imaginary parts, so we calculate the
        # absolute value ourselves
        real = jnp.real(complex_numbers)
        imaginary = jnp.imag(complex_numbers)
        return jnp.sqrt(jnp.square(real) + jnp.square(imaginary))

    fft = jax.vmap(jnp.fft.rfft)(windows)
    absolute_values = jnp.transpose(complex_absolute_value(fft)) / LINEAR_SCALING

    if COMPRESSION_FACTOR is not None:
        # Do a logaritmic compression to emulate human hearing
        absolute_values = (jnp.sign(absolute_values)
            * jnp.log1p(COMPRESSION_FACTOR * jnp.abs(absolute_values))
            / jnp.log1p(COMPRESSION_FACTOR)
        )

    return absolute_values


class AudioToMidiDatasetLoader:
    SAMPLE_RATE = 2 * FREQUENCY_CUTOFF

    def __init__(
        self,
        num_model_output_frames: int,
        dataset_dir: Path,
        batch_size: int,
        prefetch_count: int,
        key: jax.random.PRNGKey,
        num_workers: int = 1,
        epochs: int = 1,
        transform_settings: Optional[modelutil.DatasetTransfromSettings] = None,
        apply_sustain: bool = True,
    ):
        self.num_model_output_frames = num_model_output_frames
        self.dataset_dir = dataset_dir
        self.batch_size = batch_size
        self.prefetch_count = prefetch_count
        self.apply_sustain = bool(apply_sustain)
        self.queue = deque([], prefetch_count + 1)
        self.sample_load_lock = Lock()
        self._queue_cond = threading.Condition()
        self._worker_error: Optional[BaseException] = None
        self._active_workers: int = int(num_workers)
        self._stop_event = threading.Event()
        self._threads = []

        num_devices = len(jax.devices())
        device_mesh = mesh_utils.create_device_mesh((num_devices,))
        batch_mesh = Mesh(device_mesh, ("batch",))
        self.sharding = NamedSharding(
            batch_mesh,
            PartitionSpec(
                "batch",
            ),
        )

        all_sample_names = AudioToMidiDatasetLoader.load_sample_names(dataset_dir)

        worker_keys = jax.random.split(key, num=num_workers)
        for worker_id in range(num_workers):
            worker_thread = threading.Thread(
                target=partial(self._data_load_thread, all_sample_names=all_sample_names, batch_size=batch_size, key=worker_keys[worker_id], epochs=epochs, transform_settings=transform_settings),
                daemon=True,
            )
            self._threads.append(worker_thread)
            worker_thread.start()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        # Signal all threads to stop and wake any blocked producer/consumer
        with self._queue_cond:
            self._stop_event.set()
            self._queue_cond.notify_all()
        for t in self._threads:
            t.join()

    def __iter__(self):
        while True:
            with self._queue_cond:
                while not self.queue:
                    if self._worker_error is not None:
                        raise self._worker_error
                    if self._active_workers <= 0 or self._stop_event.is_set():
                        return
                    self._queue_cond.wait(timeout=1.0)
                    if (
                        not self.queue
                        and self._worker_error is None
                        and self._active_workers > 0
                        and not self._stop_event.is_set()
                    ):
                        print("WARNING: No elements in queue, should not really happen much...")
                if self._worker_error is not None:
                    raise self._worker_error
                item = self.queue.popleft()
                self._queue_cond.notify_all()
            yield item

    @staticmethod
    def _is_unsupported_apply_sustain_error(exc: TypeError) -> bool:
        msg = str(exc)
        return "apply_sustain" in msg or "unexpected keyword argument" in msg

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

    @staticmethod
    def _should_use_preloaded_rust(
        legacy_attr: str,
        preloaded_attr: str,
        skip_cache: bool,
    ) -> bool:
        """Use the in-process soundfile + preloaded Rust path unless mocked or SAMPLE_CACHE_DIR is active."""
        if not hasattr(modelutil, preloaded_attr):
            return False
        if os.environ.get("SAMPLE_CACHE_DIR"):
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
    ):
        extra_kw = {"include_finger_release": True} if include_finger_release else {}
        target_dim = PACKED_TARGET_WITH_KEY_RELEASE_DIM if include_finger_release else MIDI_EVENT_VOCCAB_SIZE
        if cls._should_use_preloaded_rust(
            "load_events_and_audio",
            "load_events_and_preloaded_audio",
            skip_cache=skip_cache,
        ):
            resolved = cls._resolve_soundfile_batch(Path(dataset_dir), samples)
            if resolved is not None:
                preloaded = cls._preload_soundfile_batch(resolved, int(sample_rate))
                if preloaded is not None:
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
                    return events_arr, audio_arr, sample_names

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
    ):
        extra_kw = {"include_finger_release": True} if include_finger_release else {}
        ff_mask_arr = cls._validate_optional_bool_mask(
            farfield_positive_mask, len(samples), "farfield_positive_mask"
        )
        if ff_mask_arr is not None:
            extra_kw["farfield_positive_mask"] = ff_mask_arr
        target_dim = PACKED_TARGET_WITH_KEY_RELEASE_DIM if include_finger_release else MIDI_EVENT_VOCCAB_SIZE
        if cls._should_use_preloaded_rust(
            "load_events_and_audio_with_transformations",
            "load_events_and_preloaded_audio_with_transformations",
            skip_cache=skip_cache,
        ):
            resolved = cls._resolve_soundfile_batch(Path(dataset_dir), samples)
            if resolved is not None:
                preloaded = cls._preload_soundfile_batch(resolved, int(sample_rate))
                if preloaded is not None:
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
                    return events_arr, audio_arr, sample_names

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

    def _data_load_thread(
        self,
        all_sample_names: List[str],
        batch_size: int,
        key: jax.random.PRNGKey,
        epochs: int = 1,
        transform_settings: Optional[modelutil.DatasetTransfromSettings] = None,
    ):
        try:
            idx = 0
            epoch = 0

            # Shuffle all samples to make training see all kinds of data
            key, shuffle_key = jax.random.split(key, num=2)
            all_sample_names = np.array(all_sample_names, dtype=np.object_)
            sample_name_mapping = jax.random.permutation(shuffle_key, len(all_sample_names))

            # TODO: Consider to do this nicer.
            #       Currently needed because load_samples can return more samples than request for longer audio files.
            audio_batch = np.zeros((0, 2, int(MODEL_AUDIO_LENGTH * AudioToMidiDatasetLoader.SAMPLE_RATE)))
            event_batch = np.zeros((0, self.num_model_output_frames, MIDI_EVENT_VOCCAB_SIZE))
            sample_names_batch = []
            while True:
                if self._stop_event.is_set():
                    return

                key, noise_key = jax.random.split(key, num=2)

                # print(f"Loading index {idx} epoch {epoch}")
                sample_indices = sample_name_mapping[idx:idx + batch_size]
                samples_to_load = list(all_sample_names[sample_indices])
                idx = idx + batch_size
                if idx > len(all_sample_names):
                    num_leftover = batch_size - len(samples_to_load)
                    leftovers = list(all_sample_names[sample_name_mapping[0:num_leftover]])
                    samples_to_load += leftovers
                    idx = num_leftover
                    epoch += 1

                    print(f"Starting epoch {epoch}")

                    if epoch >= epochs:
                        print(f"Stopping data loading because {epoch} epochs has been loaded")
                        with self._queue_cond:
                            self._stop_event.set()
                            self._queue_cond.notify_all()
                        return

                # print(f"Loading {len(samples_to_load)} samples")
                # print(f"Actual samplpes: {samples_to_load}")
                if transform_settings is not None:
                    midi_events, audio, sample_names = self.load_samples_with_transformations(self.dataset_dir, self.num_model_output_frames, samples_to_load, AudioToMidiDatasetLoader.SAMPLE_RATE, MODEL_AUDIO_LENGTH, transform_settings, apply_sustain=self.apply_sustain)
                else:
                    midi_events, audio, sample_names = self.load_samples(self.dataset_dir, self.num_model_output_frames, samples_to_load, AudioToMidiDatasetLoader.SAMPLE_RATE, MODEL_AUDIO_LENGTH, apply_sustain=self.apply_sustain)

                audio_batch = np.concatenate([ audio_batch, audio ])
                event_batch = np.concatenate([ event_batch, midi_events ])
                sample_names_batch.extend(sample_names)

                # sample_keys = jax.random.split(batch_key, num=batch_size)
                # selected_audio_frames = jax.vmap(perturb_audio_frames)(frames, sample_keys)

                while audio_batch.shape[0] >= batch_size:
                    next_audio = audio_batch[0:batch_size, ...]
                    next_events = event_batch[0:batch_size, ...]
                    next_sample_names = sample_names_batch[0:batch_size]

                    audio_batch = audio_batch[batch_size:, ...]
                    event_batch = event_batch[batch_size:, ...]
                    sample_names_batch = sample_names_batch[batch_size:]

                    with self._queue_cond:
                        while len(self.queue) >= self.prefetch_count and not self._stop_event.is_set():
                            self._queue_cond.wait(timeout=0.05)
                        if self._stop_event.is_set():
                            return
                        self.queue.append({
                            "audio": next_audio,
                            "events": next_events,
                            "sample_names": next_sample_names,
                        })
                        self._queue_cond.notify_all()
        except BaseException as exc:
            with self._queue_cond:
                if self._worker_error is None:
                    self._worker_error = exc
                self._stop_event.set()
                self._queue_cond.notify_all()
        finally:
            with self._queue_cond:
                self._active_workers -= 1
                self._queue_cond.notify_all()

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
    def load_audio_frames_from_sample_name(cls, dataset_dir: Path, sample_names: [str], sharding = None):
        # HACK: Consider getting rid of this approach by qualifying the sample names
        filenames = []
        for sample in sample_names:
            found = False
            for extension in AUDIO_EXTENSIONS:
                candidate = dataset_dir / f"{sample}{extension}"
                if candidate.exists():
                    filenames.append(candidate)
                    found = True
                    break
            if not found:
                raise ValueError(f"Did not find audio file for sample named {sample}")

        return AudioToMidiDatasetLoader.load_audio_frames(filenames, sharding=sharding)

    @jax.jit
    def _convert_samples(samples: Float[Array, "count channel samples"]):
        # Pad the signals with half the window size on each side to make sure the center of the Hann
        # window hits the full signal.
        padding_width = int(SAMPLES_PER_FFT)
        padded_samples = jnp.pad(samples, ((0, 0), (0,0), (0, padding_width)), mode='constant', constant_values=0)
        left_frames = jax.vmap(fft_audio, (0, None, None))(padded_samples[:, 0, ...], SAMPLES_PER_FFT, WINDOW_OVERLAP)
        right_frames = jax.vmap(fft_audio, (0, None, None))(padded_samples[:, 1, ...], SAMPLES_PER_FFT, WINDOW_OVERLAP)

        duration_per_frame = MODEL_AUDIO_LENGTH / left_frames.shape[2]

        # Select only the lowest FREQUENCY_CUTOFF frequencies
        frame_width_in_secs = SAMPLES_PER_FFT / AudioToMidiDatasetLoader.SAMPLE_RATE
        cutoff_frame = int(FREQUENCY_CUTOFF * frame_width_in_secs)
        left_frames = left_frames[:, 0:cutoff_frame, :]
        right_frames = right_frames[:, 0:cutoff_frame, :]

        # Make the frames on the form (batch, channel, temporal position, frequency)
        frames = jnp.transpose(jnp.stack([left_frames, right_frames]), axes=(1, 0, 3, 2))
        return frames, duration_per_frame, frame_width_in_secs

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


def plot_time_domain_audio(sample_rate: int, samples: NDArray[jnp.float32]):
    time_indices = jnp.linspace(
        0, float(samples.size) / float(sample_rate), samples.size
    )

    fig, ax = plt.subplots()
    ax.plot(time_indices, samples)

    ax.set(
        xlabel="time (s)",
        ylabel="amplitude",
        title="Normalized audio signal in time-domain",
    )
    ax.grid()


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

def plot_embedding(
    sample_name: str, embeddings: Float[Array, "frame_count embedding_size"]
):
    fig, ax1 = plt.subplots()
    X = jnp.arange(embeddings.shape[0]) + 1
    Y = jnp.arange(embeddings.shape[1])
    ax1.pcolor(X, Y, jnp.transpose(embeddings))

    ax1.set(
        xlabel="Frame",
        ylabel="Embedding",
        title=f"Audio frame embeddings\n{sample_name}",
    )

@jax.jit
def calculate_bin(frame, note_frequency, width_in_fft_bin, fft_bandwidth):
    fft_idx = note_frequency / fft_bandwidth
    # start_idx = jnp.int16(fft_idx - width_in_fft_bin)
    # length = jnp.int16(width_in_fft_bin * 2 + 1)
    start_idx = fft_idx
    length = 1
    mask = (jnp.arange(frame.shape[0]) >= start_idx) & (jnp.arange(frame.shape[0]) <= start_idx + length)
    return jnp.sum(frame * mask)

@jax.jit
def calculate_bins_for_frames(frames, note_frequencies, width_in_fft_bins, fft_bandwidth):
    @jax.jit
    def internal_calc(frame):
        return jax.vmap(calculate_bin, (None, 0, 0, None))(frame, note_frequencies[:-1], width_in_fft_bins, fft_bandwidth)
    return jax.vmap(internal_calc)(frames)

@jax.jit
def bin_audio_frames_to_notes(frames: Float[Array, "seq_len frame_size"]):
    bins = jnp.arange(99) + 1
    note_frequencies = jnp.power(2, (bins - 49) / 12) * 440
    # print(f"Note frequencies: {note_frequencies}")
    bin_widths = jnp.diff(note_frequencies) / 2
    # print(f"Bin widths: {bin_widths}")

    fft_bandwidth = FREQUENCY_CUTOFF / frames.shape[1]
    width_in_fft_bins = bin_widths / fft_bandwidth
    return calculate_bins_for_frames(frames, note_frequencies, width_in_fft_bins, fft_bandwidth)

def plot_with_frequency_normalization_domain_audio(
    sample_name: str, duration_per_frame: float, frame_width: float, frames: NDArray[jnp.float32]
):
    fig, ax1 = plt.subplots()

    binned = bin_audio_frames_to_notes(frames)
    X = jnp.linspace(0.0, duration_per_frame * frames.shape[0], frames.shape[0])
    Y = jnp.arange(binned.shape[1])
    ax1.pcolor(X, Y, jnp.transpose(binned))

    ax1.set(
        xlabel="Time [s]",
        ylabel="Note",
        title=f"Audio signal in frequency-domain\n{sample_name}",
    )

    ax2 = ax1.twiny()
    ax2.set_xlim(0, frames.shape[0])
    ax2.set_xlabel("Frame count")

def _remove_zeros(arr: Integer[Array, "len 4"]):
    blank_event = jnp.array([0, BLANK_MIDI_EVENT, BLANK_DURATION, BLANK_VELOCITY], jnp.int16)
    mask = ~(jnp.all(arr == blank_event, axis=1))
    return arr[mask]

def visualize_sample(
    sample_name: str,
    samples: Float[Array, "num_samples"],
    events: Integer[Array, "num_frames midi_voccab_size"],
):
    print(f"Sample name: {sample_name}")
    print("Samples shape:", samples.shape)
    print(f"Events shape: {events.shape}")
    plot_frequency_domain_audio(sample_name, samples, events=events)
    # plot_with_frequency_normalization_domain_audio(sample_name, duration_per_frame_in_secs, frame_width, frames)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Visualize samples from an audio-to-midi dataset.")
    parser.add_argument("dataset_dir", type=Path, help="Path to the dataset directory.")
    args = parser.parse_args()

    # os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    jax.config.update("jax_threefry_partitionable", True)
    key = jax.random.PRNGKey(42)

    transform_settings = modelutil.DatasetTransfromSettings(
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
    )

    dataset_loader = AudioToMidiDatasetLoader(
        num_model_output_frames=150, # Just pick something sort of sensible
        dataset_dir=args.dataset_dir,
        batch_size=1,
        prefetch_count=1,
        transform_settings=transform_settings,
        key=key,
    )
    dataset_loader_iter = iter(dataset_loader)

    # agg_histogram = jnp.zeros(100, dtype=jnp.int32)
    for num, loaded_batch in zip(range(0, 200), dataset_loader_iter):
        print(f"Audio shape {num}:", loaded_batch["audio"].shape)

        # seen_events = loaded_batch["seen_events"][:, :, 1] + 1 # +1 to make the blank event -1 appear as a 0
        # flattened_events = jnp.reshape(seen_events, (seen_events.shape[0] * seen_events.shape[1]))
        # special_mask = flattened_events < 3
        # print(f"Seen events max: {jnp.max(flattened_events)}")
        # print(f"Seen events min: {jnp.min(flattened_events[~special_mask])}")
        # histogram = jnp.bincount(flattened_events, length=agg_histogram.shape[0])
        # agg_histogram = agg_histogram + histogram
        # print(f"Histogram: {agg_histogram}")

        batch_idx = random.randint(0, loaded_batch["audio"].shape[0] - 1)
        visualize_sample(
            loaded_batch["sample_names"][batch_idx],
            loaded_batch["audio"][batch_idx],
            loaded_batch["events"][batch_idx],
        )
        plt.show(block=True)
