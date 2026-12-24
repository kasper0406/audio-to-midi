import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Iterator, Optional, Sequence, Tuple

import grain.python as grain
import numpy as np
import pprint

from audio_to_midi_dataset import AudioToMidiDatasetLoader, derive_crop_start_sample
import modelutil
from dataclasses import dataclass, replace


def derive_deterministic_seed(base_seed: int, index: int) -> int:
    """Derive a reproducible 64-bit unsigned seed from ``(base_seed, index)``."""
    h = hashlib.blake2b(digest_size=8)
    h.update((int(base_seed) & ((1 << 64) - 1)).to_bytes(8, "little"))
    h.update((int(index) & ((1 << 64) - 1)).to_bytes(8, "little"))
    return int.from_bytes(h.digest(), "little")


# Offline FX chains with heavy amp/cab distortion, long plate reverb, or dense modulation that
# should NOT be double-processed through far-field positive large-hall RIR + ambient augmentation.
HEAVY_OFFLINE_FX_PREFIXES: Tuple[str, ...] = (
    # multi_engine_pool_v8 / v8.1 / v8_union part1 (v2.0 heavy chains)
    "amp_cab_overdrive",
    "cinematic_long_plate",
    "modern_layered_mod",
    # multi_engine_pool_v5 / v6 / v7 / v8_union part0 (legacy v1.1 heavy chains)
    "amp_cab_tremolo",
    "soft_wide_plate",
)


def is_heavy_offline_fx_chain(fx_chain: Optional[str]) -> bool:
    """Return True if ``fx_chain`` is a heavy offline FX chain ineligible for far-field positives."""
    if not isinstance(fx_chain, str):
        return False
    normalized = fx_chain.strip().lower()
    if not normalized or normalized == "clean_dry":
        return False
    return any(
        normalized == prefix
        or normalized.startswith(f"{prefix}/")
        or normalized.startswith(f"{prefix}_")
        for prefix in HEAVY_OFFLINE_FX_PREFIXES
    )


def _read_provenance_fx_chain_file(path: Path) -> Tuple[bool, Optional[str]]:
    """Read a ``.provenance.json`` file, returning ``(parsed_ok, fx_chain)``.

    Supports both ``multi_engine_pool_*`` provenance (``fx_chain`` / ``fx_params.chain_id``) and
    ``scripts/prepare_fx_pool.py`` provenance (``chain_id`` / ``chain_params.chain_id``).
    ``parsed_ok=True`` means the file existed and decoded to a JSON object (with ``fx_chain=None``
    indicating an explicit clean/unprocessed declaration). ``parsed_ok=False`` means the file could
    not be read, parsed as a JSON object, or carried an invalid non-null chain field so callers can
    fall back to directory provenance.
    """
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return False, None
    if not isinstance(payload, dict):
        return False, None

    saw_explicit_null = False
    saw_invalid = False
    for key in ("fx_chain", "chain_id"):
        if key in payload:
            val = payload[key]
            if isinstance(val, str) and val.strip():
                return True, val
            if val is None:
                saw_explicit_null = True
            else:
                saw_invalid = True

    for params_key in ("fx_params", "chain_params"):
        if params_key in payload:
            params = payload[params_key]
            if isinstance(params, dict):
                if "chain_id" in params:
                    cid = params["chain_id"]
                    if isinstance(cid, str) and cid.strip():
                        return True, cid
                    if cid is None:
                        saw_explicit_null = True
                    else:
                        saw_invalid = True
            elif params is not None:
                saw_invalid = True

    if saw_explicit_null and not saw_invalid:
        return True, None
    return False, None


def compute_farfield_positive_mask(
    dataset_dir: Path,
    sample_names: Sequence[str],
) -> np.ndarray:
    """Compute a 1D bool eligibility mask for far-field positive augmentation across ``sample_names``.

    Inspects per-clip ``.provenance.json`` sidecars (both ``<sample>.provenance.json`` and
    ``<clip_dir>/.provenance.json`` used by ``multi_engine_pool_v5/v6/v7/v8/v8.1/v8_union``).
    A valid per-sample sidecar takes precedence over the directory dotfile; if the sidecar is
    absent, unreadable, or malformed, falls back to ``<clip_dir>/.provenance.json``.
    Clips rendered with heavy offline FX (``HEAVY_OFFLINE_FX_PREFIXES``) are marked ``False``;
    all ``clean_dry``, light FX, and non-provenance clips remain ``True``.
    """
    root = Path(dataset_dir)
    mask = np.ones(len(sample_names), dtype=bool)
    dir_fx_cache: Dict[Path, Optional[str]] = {}
    for idx, sample_name in enumerate(sample_names):
        sidecar = root / f"{sample_name}.provenance.json"
        fx_chain: Optional[str] = None
        sidecar_ok = False
        if sidecar.is_file():
            sidecar_ok, fx_chain = _read_provenance_fx_chain_file(sidecar)
        if not sidecar_ok:
            clip_dir = root / Path(sample_name).parent
            if clip_dir in dir_fx_cache:
                fx_chain = dir_fx_cache[clip_dir]
            else:
                dir_prov = clip_dir / ".provenance.json"
                if dir_prov.is_file():
                    _, fx_chain = _read_provenance_fx_chain_file(dir_prov)
                else:
                    fx_chain = None
                dir_fx_cache[clip_dir] = fx_chain
        if is_heavy_offline_fx_chain(fx_chain):
            mask[idx] = False
    return mask


# Wrapper around modelutil.DatasetTransfromSettings to make it pickleable
@dataclass(frozen=True)
class TransformSettings:
    pan_probability: float = 0.0
    channel_switch_probability: float = 0.0
    gain_probability: float = 0.0
    noise_probability: float = 0.0
    label_smoothing_alpha: float = 0.0
    tuning_jitter_probability: float = 0.0
    reverb_probability: float = 0.0
    eq_probability: float = 0.0
    rir_dir: Optional[str] = None
    seed: Optional[int] = None
    gain_max_db: float = 3.0
    eq_max_db: float = 3.0
    reverb_min_wet: float = 0.10
    reverb_max_wet: float = 0.35
    reverb_max_rt60: float = 0.60
    distractor_dir: Optional[str] = None
    distractor_probability: float = 0.0
    distractor_negative_probability: float = 0.0
    distractor_split: str = "train"
    phone_mic_probability: float = 0.0
    mono_fold_probability: float = 0.0
    farfield_probability: float = 0.0
    farfield_negative_probability: float = 0.0
    farfield_dir: Optional[str] = None
    farfield_rir_dir: Optional[str] = None
    farfield_split: str = "train"

    def __post_init__(self):
        for name, val in (
            ("channel_switch_probability", self.channel_switch_probability),
            ("tuning_jitter_probability", self.tuning_jitter_probability),
            ("gain_max_db", self.gain_max_db),
            ("eq_max_db", self.eq_max_db),
            ("reverb_min_wet", self.reverb_min_wet),
            ("reverb_max_wet", self.reverb_max_wet),
            ("reverb_max_rt60", self.reverb_max_rt60),
            ("phone_mic_probability", self.phone_mic_probability),
            ("mono_fold_probability", self.mono_fold_probability),
            ("distractor_probability", self.distractor_probability),
            ("distractor_negative_probability", self.distractor_negative_probability),
            ("farfield_probability", self.farfield_probability),
            ("farfield_negative_probability", self.farfield_negative_probability),
        ):
            if isinstance(val, (bool, np.bool_)) or not math.isfinite(float(val)):
                raise ValueError(f"{name} must be a finite float, got {val!r}")
        if not (0.0 <= self.channel_switch_probability <= 1.0):
            raise ValueError(
                f"channel_switch_probability must be in [0.0, 1.0], got {self.channel_switch_probability}"
            )
        if not (0.0 <= self.tuning_jitter_probability <= 1.0):
            raise ValueError(
                f"tuning_jitter_probability must be in [0.0, 1.0], got {self.tuning_jitter_probability}"
            )
        if not (0.0 <= self.phone_mic_probability <= 1.0):
            raise ValueError(
                f"phone_mic_probability must be in [0.0, 1.0], got {self.phone_mic_probability}"
            )
        if not (0.0 <= self.mono_fold_probability <= 1.0):
            raise ValueError(
                f"mono_fold_probability must be in [0.0, 1.0], got {self.mono_fold_probability}"
            )
        if self.gain_max_db < 0.0:
            raise ValueError(f"gain_max_db must be >= 0.0, got {self.gain_max_db}")
        if self.eq_max_db < 0.0:
            raise ValueError(f"eq_max_db must be >= 0.0, got {self.eq_max_db}")
        if not (0.0 <= self.reverb_min_wet <= 1.0):
            raise ValueError(f"reverb_min_wet must be in [0.0, 1.0], got {self.reverb_min_wet}")
        if not (0.0 <= self.reverb_max_wet <= 1.0):
            raise ValueError(f"reverb_max_wet must be in [0.0, 1.0], got {self.reverb_max_wet}")
        if self.reverb_min_wet > self.reverb_max_wet:
            raise ValueError(
                f"reverb_min_wet ({self.reverb_min_wet}) must be <= reverb_max_wet ({self.reverb_max_wet})"
            )
        if self.reverb_max_rt60 <= 0.0:
            raise ValueError(f"reverb_max_rt60 must be > 0.0, got {self.reverb_max_rt60}")
        if not (0.0 <= self.distractor_probability <= 1.0):
            raise ValueError(
                f"distractor_probability must be in [0.0, 1.0], got {self.distractor_probability}"
            )
        if not (0.0 <= self.distractor_negative_probability <= 1.0):
            raise ValueError(
                "distractor_negative_probability must be in [0.0, 1.0], "
                f"got {self.distractor_negative_probability}"
            )
        if self.distractor_probability + self.distractor_negative_probability > 1.0:
            raise ValueError(
                f"distractor_probability ({self.distractor_probability}) + "
                f"distractor_negative_probability ({self.distractor_negative_probability}) must be <= 1.0"
            )
        if self.distractor_probability > 0.0 or self.distractor_negative_probability > 0.0:
            if self.distractor_dir is None or str(self.distractor_dir).strip() == "":
                raise ValueError(
                    "distractor_dir must be provided when distractor_probability > 0 "
                    "or distractor_negative_probability > 0"
                )
            if not isinstance(self.distractor_split, str) or not self.distractor_split.strip():
                raise ValueError(
                    f"distractor_split must be a non-empty string, got {self.distractor_split!r}"
                )
        if not (0.0 <= self.farfield_probability <= 1.0):
            raise ValueError(
                f"farfield_probability must be in [0.0, 1.0], got {self.farfield_probability}"
            )
        if not (0.0 <= self.farfield_negative_probability <= 1.0):
            raise ValueError(
                "farfield_negative_probability must be in [0.0, 1.0], "
                f"got {self.farfield_negative_probability}"
            )
        if self.farfield_probability + self.farfield_negative_probability > 1.0:
            raise ValueError(
                f"farfield_probability ({self.farfield_probability}) + "
                f"farfield_negative_probability ({self.farfield_negative_probability}) must be <= 1.0"
            )
        if self.farfield_split != "train":
            raise ValueError(
                f"farfield_split for training transforms must be 'train', got {self.farfield_split!r}"
            )
        for dir_name, dir_val in (
            ("farfield_dir", self.farfield_dir),
            ("farfield_rir_dir", self.farfield_rir_dir),
        ):
            if dir_val is not None and str(dir_val).strip() != "":
                parts = {p.lower() for p in Path(str(dir_val)).parts}
                if "val" in parts or "test" in parts:
                    raise ValueError(
                        f"{dir_name} ({dir_val!r}) must not reference a held-out val/test split directory"
                    )

    def to_modelutils(self):
        kwargs = dict(
            pan_probability=self.pan_probability,
            channel_switch_probability=self.channel_switch_probability,
            gain_probability=self.gain_probability,
            noise_probability=self.noise_probability,
            label_smoothing_alpha=self.label_smoothing_alpha,
            tuning_jitter_probability=self.tuning_jitter_probability,
            reverb_probability=self.reverb_probability,
            eq_probability=self.eq_probability,
            rir_dir=self.rir_dir,
            seed=self.seed,
            gain_max_db=self.gain_max_db,
            eq_max_db=self.eq_max_db,
            reverb_min_wet=self.reverb_min_wet,
            reverb_max_wet=self.reverb_max_wet,
            reverb_max_rt60=self.reverb_max_rt60,
        )
        # Forward phone_mic_probability and mono_fold_probability when enabled.
        if self.phone_mic_probability > 0.0:
            kwargs["phone_mic_probability"] = self.phone_mic_probability
        if self.mono_fold_probability > 0.0:
            kwargs["mono_fold_probability"] = self.mono_fold_probability
        # Forward distractor kwargs only when distractor mixing is enabled so older compiled
        # modelutil extensions continue to work seamlessly even if distractor_dir is set with p=0.
        if (
            self.distractor_probability > 0.0
            or self.distractor_negative_probability > 0.0
        ):
            kwargs.update(
                distractor_dir=None if self.distractor_dir is None else str(self.distractor_dir),
                distractor_probability=self.distractor_probability,
                distractor_negative_probability=self.distractor_negative_probability,
                distractor_split=self.distractor_split,
            )
        if (
            self.farfield_probability > 0.0
            or self.farfield_negative_probability > 0.0
        ):
            kwargs.update(
                farfield_probability=self.farfield_probability,
                farfield_negative_probability=self.farfield_negative_probability,
                farfield_dir=None if self.farfield_dir is None else str(self.farfield_dir),
                farfield_rir_dir=None if self.farfield_rir_dir is None else str(self.farfield_rir_dir),
                farfield_split=self.farfield_split,
            )
        return modelutil.DatasetTransfromSettings(**kwargs)


class AudioToMidiSource(grain.RandomAccessDataSource):

    dataset_dir: Path
    all_sample_names: np.ndarray
    sample_rate: int
    audio_duration: float
    mini_batch_size: int
    output_divisions: int
    transform_settings: Optional[TransformSettings]
    apply_sustain: bool
    include_finger_release: bool

    def __init__(
            self,
            dataset_dir: Path,
            output_divisions: int,
            sample_rate: int,
            audio_duration: float,
            transform_settings: Optional[TransformSettings] = None,
            mini_batch_size: int = 32,
            apply_sustain: bool = True,
            include_finger_release: bool = False,
    ):
        self.dataset_dir = dataset_dir
        self.sample_rate = sample_rate
        self.audio_duration = audio_duration
        self.mini_batch_size = mini_batch_size
        self.output_divisions = output_divisions
        self.transform_settings = transform_settings
        self.apply_sustain = bool(apply_sustain)
        self.include_finger_release = bool(include_finger_release)

        # Do a deterministic permutation of the sample names
        rng = np.random.default_rng(0xBEEF)
        all_sample_names = np.array(AudioToMidiDatasetLoader.load_sample_names(dataset_dir), dtype=np.object_)
        sample_name_mapping = rng.permutation(len(all_sample_names))
        self.all_sample_names = list(all_sample_names[sample_name_mapping])
        self.all_farfield_eligible: Optional[np.ndarray] = None
        if (
            self.transform_settings is not None
            and self.transform_settings.farfield_probability > 0.0
        ):
            self.all_farfield_eligible = compute_farfield_positive_mask(
                self.dataset_dir, self.all_sample_names
            )

    def load_samples_by_indices(
        self,
        sample_indices: Sequence[int],
        *,
        seed_override: Optional[int] = None,
        random_crop_seed: Optional[int] = None,
    ):
        idx_list = [int(i) for i in sample_indices]
        samples_to_load = [self.all_sample_names[i] for i in idx_list]
        extra_kw: Dict[str, object] = (
            {"include_finger_release": True} if self.include_finger_release else {}
        )
        if random_crop_seed is not None:
            extra_kw["random_crop_seed"] = int(random_crop_seed)

        if self.transform_settings:
            settings = (
                replace(self.transform_settings, seed=seed_override)
                if seed_override is not None
                else self.transform_settings
            )
            if self.all_farfield_eligible is not None and idx_list:
                chunk_mask = self.all_farfield_eligible[np.asarray(idx_list, dtype=np.intp)]
                if not bool(np.all(chunk_mask)):
                    extra_kw["farfield_positive_mask"] = chunk_mask
            midi_events, audio, _sample_names = AudioToMidiDatasetLoader.load_samples_with_transformations(
                self.dataset_dir,
                self.output_divisions,
                samples_to_load,
                self.sample_rate,
                self.audio_duration,
                settings.to_modelutils(),
                apply_sustain=self.apply_sustain,
                **extra_kw,
            )
        else:
            midi_events, audio, _sample_names = AudioToMidiDatasetLoader.load_samples(
                self.dataset_dir,
                self.output_divisions,
                samples_to_load,
                self.sample_rate,
                self.audio_duration,
                apply_sustain=self.apply_sustain,
                **extra_kw,
            )

        # Notice the result may be larger than the mini-batch size
        return midi_events.astype(np.float16), audio.astype(np.float16)

    def load_chunk(
        self,
        idx: int,
        *,
        seed_override: Optional[int] = None,
        random_crop_seed: Optional[int] = None,
    ):
        mini_batch_start_idx = idx * self.mini_batch_size
        mini_batch_end_idx = min(len(self.all_sample_names), mini_batch_start_idx + self.mini_batch_size)
        return self.load_samples_by_indices(
            range(mini_batch_start_idx, mini_batch_end_idx),
            seed_override=seed_override,
            random_crop_seed=random_crop_seed,
        )

    def __getitem__(self, idx):
        return self.load_chunk(idx)

    def __len__(self):
        return math.ceil(len(self.all_sample_names) / self.mini_batch_size)


@dataclass(frozen=True)
class _IndexedBouncerSampleBatchLoader:
    """Pickleable map_with_index transform loading per-epoch shuffled clip mini-batches.

    Also deterministically permutes windows across the loaded clips inside each worker mini-batch
    so even long multi-minute clips interleave immediately before entering the reservoir pool.
    """

    source: AudioToMidiSource
    aug_base_seed: Optional[int] = None
    crop_base_seed: Optional[int] = None
    perm_base_seed: Optional[int] = None

    def __call__(self, global_idx: int, sample_indices):
        chunk_seed = (
            derive_deterministic_seed(self.aug_base_seed, int(global_idx))
            if self.aug_base_seed is not None
            else None
        )
        crop_seed = (
            derive_deterministic_seed(self.crop_base_seed, int(global_idx))
            if self.crop_base_seed is not None
            else None
        )
        events, audio = self.source.load_samples_by_indices(
            sample_indices,
            seed_override=chunk_seed,
            random_crop_seed=crop_seed,
        )
        if self.perm_base_seed is not None and events.shape[0] > 1:
            perm_rng = np.random.default_rng(
                derive_deterministic_seed(self.perm_base_seed, int(global_idx))
            )
            perm = perm_rng.permutation(events.shape[0])
            events = events[perm]
            audio = audio[perm]
        return events, audio


def rebatch_chunks(
    chunk_iter: Iterator[Tuple[np.ndarray, np.ndarray]],
    batch_size: int,
    drop_remainder: bool = True,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Stream variable-sized (events, audio) window chunks into fixed-size batches without dropping windows."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    events_buf = []
    audio_buf = []
    buffered = 0

    for events_chunk, audio_chunk in chunk_iter:
        if events_chunk.shape[0] != audio_chunk.shape[0]:
            raise ValueError(
                f"Mismatched window counts: events={events_chunk.shape[0]}, audio={audio_chunk.shape[0]}"
            )
        if events_chunk.shape[0] == 0:
            continue

        events_buf.append(events_chunk)
        audio_buf.append(audio_chunk)
        buffered += events_chunk.shape[0]

        if buffered >= batch_size:
            events_cat = events_buf[0] if len(events_buf) == 1 else np.concatenate(events_buf, axis=0)
            audio_cat = audio_buf[0] if len(audio_buf) == 1 else np.concatenate(audio_buf, axis=0)

            offset = 0
            total = events_cat.shape[0]
            while offset + batch_size <= total:
                yield events_cat[offset : offset + batch_size], audio_cat[offset : offset + batch_size]
                offset += batch_size

            if offset < total:
                events_buf = [events_cat[offset:]]
                audio_buf = [audio_cat[offset:]]
                buffered = total - offset
            else:
                events_buf = []
                audio_buf = []
                buffered = 0

    if not drop_remainder and buffered > 0:
        events_cat = events_buf[0] if len(events_buf) == 1 else np.concatenate(events_buf, axis=0)
        audio_cat = audio_buf[0] if len(audio_buf) == 1 else np.concatenate(audio_buf, axis=0)
        yield events_cat, audio_cat


def shuffle_and_rebatch_chunks(
    chunk_iter: Iterator[Tuple[np.ndarray, np.ndarray]],
    batch_size: int,
    *,
    seed: int = 42,
    buffer_size: int = 512,
    drop_remainder: bool = True,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Shuffle windows across multi-window clip chunks via a deterministic reservoir pool and emit fixed-size batches.

    Every window from ``chunk_iter`` is emitted once (subject to ``drop_remainder`` at stream end),
    breaking sequential within-clip window runs so batches mix windows across many distinct clips
    while remaining 100% deterministic given ``seed`` and worker-count invariant.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if buffer_size <= 1:
        yield from rebatch_chunks(chunk_iter, batch_size=batch_size, drop_remainder=drop_remainder)
        return

    eff_buf = max(int(batch_size), int(buffer_size))
    rng = np.random.default_rng(int(seed) & ((1 << 64) - 1))
    it = iter(chunk_iter)

    events_pool: Optional[np.ndarray] = None
    audio_pool: Optional[np.ndarray] = None
    filled = 0

    cur_ev: Optional[np.ndarray] = None
    cur_au: Optional[np.ndarray] = None
    cur_pos = 0
    cur_len = 0
    exhausted = False

    def _advance_chunk() -> bool:
        nonlocal cur_ev, cur_au, cur_pos, cur_len, exhausted, events_pool, audio_pool
        while not exhausted:
            try:
                ev_chunk, au_chunk = next(it)
            except StopIteration:
                exhausted = True
                cur_ev = None
                cur_au = None
                cur_pos = 0
                cur_len = 0
                return False
            if ev_chunk.shape[0] != au_chunk.shape[0]:
                raise ValueError(
                    f"Mismatched window counts: events={ev_chunk.shape[0]}, audio={au_chunk.shape[0]}"
                )
            if ev_chunk.shape[0] == 0:
                continue
            if events_pool is None:
                events_pool = np.empty((eff_buf,) + ev_chunk.shape[1:], dtype=ev_chunk.dtype)
                audio_pool = np.empty((eff_buf,) + au_chunk.shape[1:], dtype=au_chunk.dtype)
            else:
                if ev_chunk.shape[1:] != events_pool.shape[1:]:
                    raise ValueError(
                        f"Mismatched event window shapes: expected {events_pool.shape[1:]}, got {ev_chunk.shape[1:]}"
                    )
                assert audio_pool is not None
                if au_chunk.shape[1:] != audio_pool.shape[1:]:
                    raise ValueError(
                        f"Mismatched audio window shapes: expected {audio_pool.shape[1:]}, got {au_chunk.shape[1:]}"
                    )
            cur_ev = ev_chunk
            cur_au = au_chunk
            cur_pos = 0
            cur_len = int(ev_chunk.shape[0])
            return True
        return False

    while filled < eff_buf:
        if cur_pos >= cur_len and not _advance_chunk():
            break
        assert events_pool is not None and audio_pool is not None
        assert cur_ev is not None and cur_au is not None
        take = min(eff_buf - filled, cur_len - cur_pos)
        events_pool[filled : filled + take] = cur_ev[cur_pos : cur_pos + take]
        audio_pool[filled : filled + take] = cur_au[cur_pos : cur_pos + take]
        filled += take
        cur_pos += take

    if filled == 0 or events_pool is None or audio_pool is None:
        return

    ev_tail_shape = events_pool.shape[1:]
    au_tail_shape = audio_pool.shape[1:]
    ev_dtype = events_pool.dtype
    au_dtype = audio_pool.dtype

    while filled >= batch_size:
        out_ev = np.empty((batch_size,) + ev_tail_shape, dtype=ev_dtype)
        out_au = np.empty((batch_size,) + au_tail_shape, dtype=au_dtype)
        for b in range(batch_size):
            idx = int(rng.integers(0, filled))
            out_ev[b] = events_pool[idx]
            out_au[b] = audio_pool[idx]
            if cur_pos < cur_len or _advance_chunk():
                assert cur_ev is not None and cur_au is not None
                events_pool[idx] = cur_ev[cur_pos]
                audio_pool[idx] = cur_au[cur_pos]
                cur_pos += 1
            else:
                last = filled - 1
                if idx != last:
                    events_pool[idx] = events_pool[last]
                    audio_pool[idx] = audio_pool[last]
                filled = last
        yield out_ev, out_au

    if not drop_remainder and filled > 0:
        perm = rng.permutation(filled)
        yield events_pool[perm].copy(), audio_pool[perm].copy()


def create_dataset_loader(
    dataset_dir: Path,
    batch_size: int,
    num_workers: int,
    num_epochs: int,
    sample_rate: int = 16000,
    duration: float = 5.0,
    output_divisions: int = 50,
    transform_settings: Optional[TransformSettings] = None,
    seed: int = 42,
    mini_batch_size: int = 16,
    drop_remainder: bool = True,
    apply_sustain: bool = True,
    include_finger_release: bool = False,
    *,
    random_crop: bool = True,
    window_shuffle_buffer_size: Optional[int] = None,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    source = AudioToMidiSource(
        dataset_dir,
        output_divisions=output_divisions,
        sample_rate=sample_rate,
        audio_duration=duration,
        transform_settings=transform_settings,
        mini_batch_size=mini_batch_size,
        apply_sustain=apply_sustain,
        include_finger_release=include_finger_release,
    )
    num_clips = len(source.all_sample_names)
    if num_clips == 0:
        raise ValueError(f"No audio/CSV samples found in dataset_dir={dataset_dir}")
    if num_epochs <= 0:
        return iter(())

    aug_base_seed = (
        int(transform_settings.seed)
        if (transform_settings is not None and transform_settings.seed is not None)
        else None
    )
    crop_base_seed = (
        derive_deterministic_seed(int(seed), 0xB004_C209)
        if random_crop
        else None
    )
    perm_base_seed = (
        derive_deterministic_seed(int(seed), 0xC119_9E2B)
        if (window_shuffle_buffer_size is None or int(window_shuffle_buffer_size) > 1)
        else None
    )
    dataset = (
        grain.MapDataset.range(num_clips)
        .seed(seed)
        .shuffle()
        .repeat(num_epochs)
        .batch(max(1, int(mini_batch_size)), drop_remainder=False)
        .map_with_index(
            _IndexedBouncerSampleBatchLoader(
                source=source,
                aug_base_seed=aug_base_seed,
                crop_base_seed=crop_base_seed,
                perm_base_seed=perm_base_seed,
            )
        )
    )

    iter_dataset = dataset.to_iter_dataset(grain.ReadOptions(
        num_threads=1,
        prefetch_buffer_size=4,
    ))
    if num_workers > 0:
        iter_dataset = iter_dataset.prefetch(grain.MultiprocessingOptions(
            num_workers=num_workers,
            # enable_profiling=True,
        ))

    if window_shuffle_buffer_size is None:
        eff_window_buf = min(
            max(int(batch_size) * 16, 512),
            max(int(batch_size) * 4, num_clips * 8),
        )
    else:
        eff_window_buf = int(window_shuffle_buffer_size)

    shuffle_seed = derive_deterministic_seed(int(seed), 0x51F7_B0FF)
    return shuffle_and_rebatch_chunks(
        iter(iter_dataset),
        batch_size=batch_size,
        seed=shuffle_seed,
        buffer_size=eff_window_buf,
        drop_remainder=drop_remainder,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Smoke-test the Grain dataset loader.")
    parser.add_argument("dataset_dir", type=Path, help="Path to the dataset directory.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--batches", type=int, default=100)
    args = parser.parse_args()

    iter_dataset = create_dataset_loader(args.dataset_dir, args.batch_size, num_workers=4, num_epochs=1)

    for element, batch_idx in zip(iter_dataset, range(args.batches)):
        events, audio = element
        print("Events:")
        pprint.pprint(events)
        print("Audio:")
        pprint.pprint(audio)
