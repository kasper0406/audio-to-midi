"""CLI argument parsing, validation, and runtime configuration helpers for train.py."""

from __future__ import annotations

import argparse
from dataclasses import replace
import math
import os
from pathlib import Path
from typing import Mapping, Optional

from checkpointing import (
    DEFAULT_EMA_DECAY,
    DEFAULT_MAX_CHECKPOINTS_TO_KEEP,
    parse_eval_save_steps,
    validate_ema_decay,
)
from grain_loader import TransformSettings, derive_deterministic_seed
from losses import (
    DEFAULT_TRAIN_LOSS_OPTIONS,
    DEFAULT_TRAIN_LOSS_WEIGHTS,
    LossOptions,
    validate_loss_options,
    validate_loss_weights,
)
from model import (
    VALID_ATTENTION_IMPLEMENTATIONS,
    VALID_BACKBONES,
    VALID_FREQ_ATTENTION_IMPLEMENTATIONS,
    VALID_REMAT_MODES,
    model_config,
)
from normuon import DEFAULT_NORMUON_BETA2, validate_normuon_beta2
from optim_utils import (
    DEFAULT_LR_MIN_RATIO,
    DEFAULT_LR_SCHEDULE,
    DEFAULT_OPTIMIZER,
    VALID_LR_SCHEDULES,
    VALID_OPTIMIZERS,
)
from stems import VALID_STEMS

DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 64
# L2-cache-resident microbatch default for Dual-Axis (T=250 x K=88 tokens/sample):
# keeps FP32 frequency-attention score buffers (~62 MB) inside the RTX 5090's 96 MB L2
# and uses ~3 GiB VRAM with remat=False while maximizing throughput.
DEFAULT_DUAL_AXIS_MINIBATCH_SIZE = 2
DEFAULT_PRIOR_SAMPLE_COUNT = 32
DEFAULT_CHANNEL_SWITCH_PROBABILITY = 0.50
DEFAULT_MONO_FOLD_PROBABILITY = 0.25
DEFAULT_PHONE_MIC_PROBABILITY = 0.20


def build_transform_settings(
    *,
    rir_dir: Optional[Path | str] = None,
    channel_switch_probability: float = DEFAULT_CHANNEL_SWITCH_PROBABILITY,
    mono_fold_probability: float = DEFAULT_MONO_FOLD_PROBABILITY,
    phone_mic_probability: float = DEFAULT_PHONE_MIC_PROBABILITY,
    distractor_dir: Optional[Path | str] = None,
    distractor_probability: float = 0.0,
    distractor_negative_probability: float = 0.0,
    farfield_dir: Optional[Path | str] = None,
    farfield_rir_dir: Optional[Path | str] = None,
    farfield_probability: float = 0.0,
    farfield_negative_probability: float = 0.0,
    seed: Optional[int] = None,
) -> TransformSettings:
    """Build default training ``TransformSettings`` with optional RIR, distractor, and far-field overrides."""
    settings = TransformSettings(
        pan_probability=0.15,
        channel_switch_probability=channel_switch_probability,
        mono_fold_probability=mono_fold_probability,
        gain_probability=0.4,
        noise_probability=0.25,
        label_smoothing_alpha=0.0,
        tuning_jitter_probability=0.2,
        reverb_probability=0.2,
        eq_probability=0.25,
        phone_mic_probability=phone_mic_probability,
        rir_dir=None if rir_dir is None else str(rir_dir),
        seed=None if seed is None else int(seed),
        gain_max_db=3.0,
        eq_max_db=3.0,
        reverb_min_wet=0.10,
        reverb_max_wet=0.35,
        reverb_max_rt60=0.60,
    )

    if (
        distractor_dir is not None
        or distractor_probability != 0.0
        or distractor_negative_probability != 0.0
    ):
        settings = replace(
            settings,
            distractor_dir=None if distractor_dir is None else str(distractor_dir),
            distractor_probability=distractor_probability,
            distractor_negative_probability=distractor_negative_probability,
        )

    if (
        farfield_dir is not None
        or farfield_rir_dir is not None
        or farfield_probability != 0.0
        or farfield_negative_probability != 0.0
    ):
        settings = replace(
            settings,
            farfield_dir=None if farfield_dir is None else str(farfield_dir),
            farfield_rir_dir=None if farfield_rir_dir is None else str(farfield_rir_dir),
            farfield_probability=farfield_probability,
            farfield_negative_probability=farfield_negative_probability,
        )

    return settings


def resolve_effective_seeds(
    loader_seed: int,
    aug_seed: int,
    resume_step: Optional[int] = None,
) -> tuple[int, int]:
    """Return deterministic ``(effective_loader_seed, effective_aug_seed)``.

    Fresh runs (``resume_step is None``) use ``(loader_seed, aug_seed)`` directly for paired
    reproducibility across arms; resumed runs deterministically fold ``resume_step`` into both
    seeds so resumed training never replays steps 1..N.
    """
    if resume_step is None or int(resume_step) <= 0:
        return int(loader_seed), int(aug_seed)
    step_int = int(resume_step)
    eff_loader = int(derive_deterministic_seed(int(loader_seed), step_int) & 0x7FFFFFFF)
    eff_aug = int(derive_deterministic_seed(int(aug_seed), step_int))
    return eff_loader, eff_aug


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
    return bool(active_config.get("stem_mono", False)) and (
        not augment_maestro or transform_settings is None
    )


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
        action=_TrackExplicitInt,
        help=(
            f"Microbatch size per gradient accumulation step "
            f"(default: {DEFAULT_DUAL_AXIS_MINIBATCH_SIZE}). Must divide {DEFAULT_BATCH_SIZE}."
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
        "--remat-mode",
        choices=VALID_REMAT_MODES,
        default=None,
        help=(
            "Fine-grained Transformer rematerialization mode: 'off', 'full' (equivalent to "
            "--remat-transformer), or 'freq_only' (checkpoint only biased frequency attention "
            "core to avoid saving 124 MB/layer score buffers). Overrides --remat-transformer when set."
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
        "--freq-attention-impl",
        choices=VALID_FREQ_ATTENTION_IMPLEMENTATIONS,
        default="auto",
        help=(
            "Attention backend for biased Dual-Axis frequency attention: 'auto' (currently 'xla'), "
            "'xla', or 'cudnn'."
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
        "--stem",
        choices=VALID_STEMS,
        default=model_config["stem"],
        action=_TrackExplicitInt,
        help=f"Audio front-end stem architecture (default: {model_config['stem']}).",
    )
    parser.add_argument(
        "--stem-mono",
        action=_TrackExplicitBooleanOptionalAction,
        default=bool(model_config["stem_mono"]),
        help=(
            "Average stereo input to mono before the STFT stem "
            f"(default: {bool(model_config['stem_mono'])}; stereo phase-intact STFT by default)."
        ),
    )
    parser.add_argument(
        "--backbone",
        choices=VALID_BACKBONES,
        default=model_config["backbone"],
        action=_TrackExplicitInt,
        help=f"Sequence mixer backbone (default: {model_config['backbone']}).",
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
        "--dual-axis-ffn-expansion",
        type=float,
        default=float(model_config["dual_axis_ffn_expansion"]),
        action=_TrackExplicitInt,
        help=(
            "FFN intermediate expansion multiplier (> 0) for --backbone dual-axis "
            f"(default: {model_config['dual_axis_ffn_expansion']})."
        ),
    )
    parser.add_argument(
        "--decoder-feedback-kernel-size",
        type=int,
        default=int(model_config["decoder_feedback_kernel_size"]),
        action=_TrackExplicitInt,
        help=(
            "Optional Arm B1 parallel feedback-only temporal Conv2d kernel size (0 disables, "
            "or odd integer >= 5 such as 7) inside DualAxisConditionedDecoder (default: 0)."
        ),
    )
    parser.add_argument(
        "--finger-release-head",
        action=_TrackExplicitBooleanOptionalAction,
        default=bool(model_config["finger_release_head"]),
        help=(
            "Add lightweight auxiliary raw key-release linear heads (key_frame + key_offset) "
            "supervised by un-extended MIDI targets (default: disabled)."
        ),
    )
    parser.add_argument(
        "--finger-release-refine",
        action=_TrackExplicitBooleanOptionalAction,
        default=bool(model_config["finger_release_refine"]),
        help=(
            "Enable Arm C dedicated playable finger-release refinement residual branch inside "
            "DualAxisConditionedDecoder (requires --finger-release-head; default: disabled)."
        ),
    )
    parser.add_argument(
        "--finger-release-refine-kernel-size",
        type=int,
        default=int(model_config["finger_release_refine_kernel_size"]),
        action=_TrackExplicitInt,
        help=(
            "Temporal kernel size (odd integer >= 3) for Arm C finger-release refinement conv "
            f"(default: {model_config['finger_release_refine_kernel_size']})."
        ),
    )
    parser.add_argument(
        "--finger-release-refine-dim",
        type=int,
        default=int(model_config["finger_release_refine_dim"]),
        action=_TrackExplicitInt,
        help=(
            "Hidden channel width (>= 4) for Arm C finger-release refinement branch "
            f"(default: {model_config['finger_release_refine_dim']})."
        ),
    )
    parser.add_argument(
        "--finger-release-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_OPTIONS.finger_release_weight,
        help=(
            "Auxiliary loss weight >= 0.0 for the finger-release head (key_frame + key_offset) "
            f"(default: {DEFAULT_TRAIN_LOSS_OPTIONS.finger_release_weight})."
        ),
    )
    parser.add_argument(
        "--lr-schedule",
        choices=VALID_LR_SCHEDULES,
        default=DEFAULT_LR_SCHEDULE,
        help=f"Learning rate schedule: 'cosine' or 'wsd' (warmup-stable-decay) (default: {DEFAULT_LR_SCHEDULE}).",
    )
    parser.add_argument(
        "--lr-decay-steps",
        type=int,
        default=None,
        help="Cooldown decay steps at the end of training for --lr-schedule wsd (e.g., 5000 for 15k->20k).",
    )
    parser.add_argument(
        "--lr-min-ratio",
        type=float,
        default=DEFAULT_LR_MIN_RATIO,
        help=f"Minimum LR floor as a fraction of peak LR in [0.0, 1.0] (default: {DEFAULT_LR_MIN_RATIO}).",
    )
    parser.add_argument(
        "--max-checkpoints-to-keep",
        type=int,
        default=DEFAULT_MAX_CHECKPOINTS_TO_KEEP,
        help=f"Maximum number of recent periodic checkpoints to retain (default: {DEFAULT_MAX_CHECKPOINTS_TO_KEEP}).",
    )
    parser.add_argument(
        "--eval-save-steps",
        type=str,
        default=None,
        help="Optional comma-separated training steps to force-save and never prune (e.g. '10000,15000,20000').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic seed for Grain data order, mixing, and training RNG (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--aug-seed",
        type=int,
        default=None,
        help="Optional deterministic seed for per-sample Rust audio augmentations (defaults to --seed).",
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
        default=DEFAULT_TRAIN_LOSS_WEIGHTS["onset"],
        help=f"Loss weight for the onset head (default: {DEFAULT_TRAIN_LOSS_WEIGHTS['onset']}).",
    )
    parser.add_argument(
        "--offset-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_WEIGHTS["offset"],
        help=f"Loss weight for the offset head (default: {DEFAULT_TRAIN_LOSS_WEIGHTS['offset']}).",
    )
    parser.add_argument(
        "--frame-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_WEIGHTS["frame"],
        help=f"Loss weight for the frame head (default: {DEFAULT_TRAIN_LOSS_WEIGHTS['frame']}).",
    )
    parser.add_argument(
        "--velocity-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_WEIGHTS["velocity"],
        help=f"Loss weight for the velocity head (default: {DEFAULT_TRAIN_LOSS_WEIGHTS['velocity']}).",
    )
    parser.add_argument(
        "--pedal-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_WEIGHTS["pedal"],
        help=f"Loss weight for the pedal head (default: {DEFAULT_TRAIN_LOSS_WEIGHTS['pedal']}).",
    )
    parser.add_argument(
        "--velocity-corr-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_OPTIONS.velocity_corr_weight,
        help=(
            "Weight for within-window Pearson velocity correlation loss >= 0.0 "
            f"(default: {DEFAULT_TRAIN_LOSS_OPTIONS.velocity_corr_weight})."
        ),
    )
    parser.add_argument(
        "--held-key-onset-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_OPTIONS.held_key_onset_weight,
        help=(
            "Onset BCE negative weight > 0.0 while a key is already sustaining "
            f"(default: {DEFAULT_TRAIN_LOSS_OPTIONS.held_key_onset_weight})."
        ),
    )
    parser.add_argument(
        "--soft-onset-boost",
        type=float,
        default=DEFAULT_TRAIN_LOSS_OPTIONS.soft_onset_boost,
        help=(
            "Per-attack onset BCE positive boost in [0.0, 1e6] for soft (pp, velocity < 0.5) "
            f"note attacks (default: {DEFAULT_TRAIN_LOSS_OPTIONS.soft_onset_boost})."
        ),
    )
    parser.add_argument(
        "--onset-pos-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_OPTIONS.onset_pos_weight,
        help=(
            "Positive-class BCE multiplier > 0.0 for the onset head "
            f"(default: {DEFAULT_TRAIN_LOSS_OPTIONS.onset_pos_weight})."
        ),
    )
    parser.add_argument(
        "--active-offset-neg-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_OPTIONS.active_offset_neg_weight,
        help=(
            "Offset BCE negative weight > 0.0 on interior active sustained frames "
            "(excluding +/-2 frames around offsets and +2 frames after onsets; "
            f"default: {DEFAULT_TRAIN_LOSS_OPTIONS.active_offset_neg_weight})."
        ),
    )
    parser.add_argument(
        "--pedal-edge-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_OPTIONS.pedal_edge_weight,
        help=(
            "Channel weight > 0.0 for pedal onset/offset edges relative to pedal frame "
            f"(default: {DEFAULT_TRAIN_LOSS_OPTIONS.pedal_edge_weight})."
        ),
    )
    parser.add_argument(
        "--pedal-frame-edge-boost",
        type=float,
        default=DEFAULT_TRAIN_LOSS_OPTIONS.pedal_frame_edge_boost,
        help=(
            "Transition-neighborhood boost >= 0.0 for pedal_frame BCE around pedal onset/offset "
            f"triangles (1 + boost * max(ped_on, ped_off); default: {DEFAULT_TRAIN_LOSS_OPTIONS.pedal_frame_edge_boost})."
        ),
    )
    parser.add_argument(
        "--masked-soft-onset-boost",
        type=float,
        default=DEFAULT_TRAIN_LOSS_OPTIONS.masked_soft_onset_boost,
        help=(
            "Relative-velocity-contrast onset BCE boost >= 0.0 across +/-2-frame onset triangles "
            "of soft notes (MIDI vel < 65) within +/-5 frames of a louder attack (Delta vel > 25; "
            f"default: {DEFAULT_TRAIN_LOSS_OPTIONS.masked_soft_onset_boost})."
        ),
    )
    parser.add_argument(
        "--masked-soft-onset-max-weight",
        type=float,
        default=DEFAULT_TRAIN_LOSS_OPTIONS.masked_soft_onset_max_weight,
        help=(
            "Upper cap >= 1.0 on onset_weight after adding --masked-soft-onset-boost on positive "
            "onset triangles (never lowers an already-larger onset_weight; excludes --onset-pos-weight; "
            f"default: {DEFAULT_TRAIN_LOSS_OPTIONS.masked_soft_onset_max_weight})."
        ),
    )
    parser.add_argument(
        "--rir-dir",
        type=Path,
        default=None,
        help=(
            "Optional path to a directory of room impulse response (.wav) files for live "
            "reverb and iPhone-mic augmentation (uses <rir-dir>/train if present)."
        ),
    )
    parser.add_argument(
        "--optimizer",
        choices=VALID_OPTIMIZERS,
        default=DEFAULT_OPTIMIZER,
        help=f"Optimizer for training: 'muon', 'normuon', or 'adamw' (default: {DEFAULT_OPTIMIZER}).",
    )
    parser.add_argument(
        "--normuon-beta2",
        type=float,
        default=DEFAULT_NORMUON_BETA2,
        help=(
            "Per-neuron second-moment EMA decay beta2 in [0.0, 1.0) for --optimizer normuon "
            f"(default: {DEFAULT_NORMUON_BETA2})."
        ),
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
    parser.add_argument(
        "--phone-mic-probability",
        type=float,
        default=DEFAULT_PHONE_MIC_PROBABILITY,
        help=(
            "Probability of applying iPhone MEMS microphone augmentation in [0.0, 1.0] "
            f"(default: {DEFAULT_PHONE_MIC_PROBABILITY})."
        ),
    )
    parser.add_argument(
        "--farfield-dir",
        type=Path,
        default=None,
        help="Optional path to a far-field ambient corpus directory containing manifest.json (falls back to synthetic <500 Hz roar if omitted).",
    )
    parser.add_argument(
        "--farfield-rir-dir",
        type=Path,
        default=None,
        help="Optional path to a directory of large-hall RIR (.wav) files for far-field augmentation (falls back to synthetic RT60 1.2-3.5s RIR if omitted).",
    )
    parser.add_argument(
        "--farfield-probability",
        type=float,
        default=0.0,
        help="Probability of applying the exclusive far-field public-space augmentation profile in [0.0, 1.0] (default: 0.0).",
    )
    parser.add_argument(
        "--farfield-negative-probability",
        type=float,
        default=0.0,
        help="Probability of replacing a training window with a pure far-field ambient negative in [0.0, 1.0] (default: 0.0).",
    )
    return parser


def parse_args(
    argv: Optional[list[str]] = None,
    current_directory: Optional[Path] = None,
) -> argparse.Namespace:
    parser = build_arg_parser(current_directory)
    args = parser.parse_args(argv)

    explicit_args = getattr(args, "_explicit_args", set())

    if "minibatch_size" not in explicit_args and args.backbone == "dual-axis":
        args.minibatch_size = DEFAULT_DUAL_AXIS_MINIBATCH_SIZE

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
    if args.rir_dir is not None:
        rir_root = Path(args.rir_dir).resolve()
        if not rir_root.is_dir():
            parser.error(f"--rir-dir directory not found: {args.rir_dir}")
        train_sub = rir_root / "train"
        if train_sub.exists() or train_sub.is_symlink():
            if train_sub.is_symlink() or not train_sub.is_dir():
                parser.error(f"--rir-dir train/ entry must be a real directory inside {rir_root}")
            resolved_train = train_sub.resolve()
            if not resolved_train.is_relative_to(rir_root):
                parser.error(f"--rir-dir train/ resolves outside {rir_root}")
            # Match Rust discover_rir_files eligibility exactly: non-symlink dirs & non-symlink .wav files
            has_wav = False
            stack = [resolved_train]
            while stack and not has_wav:
                cur = stack.pop()
                try:
                    entries = list(cur.iterdir())
                except OSError:
                    continue
                for entry in entries:
                    if entry.is_symlink():
                        continue
                    try:
                        is_dir = entry.is_dir()
                        is_file = entry.is_file()
                    except OSError:
                        continue
                    if is_dir:
                        if entry.resolve().is_relative_to(resolved_train):
                            stack.append(entry)
                    elif (
                        is_file
                        and entry.suffix.lower() == ".wav"
                        and entry.resolve().is_relative_to(resolved_train)
                    ):
                        has_wav = True
                        break
            if not has_wav:
                parser.error(f"--rir-dir contains no eligible non-symlink .wav files under {resolved_train}")
        else:
            has_wav = any(
                not p.is_symlink()
                and p.is_file()
                and p.suffix.lower() == ".wav"
                and p.resolve().is_relative_to(rir_root)
                for p in rir_root.iterdir()
            )
            if not has_wav:
                parser.error(f"--rir-dir contains no eligible non-symlink .wav files in {rir_root}")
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
    if not math.isfinite(args.phone_mic_probability) or not (0.0 <= args.phone_mic_probability <= 1.0):
        parser.error("--phone-mic-probability must be finite and in [0.0, 1.0]")
    if not math.isfinite(args.farfield_probability) or not (0.0 <= args.farfield_probability <= 1.0):
        parser.error("--farfield-probability must be finite and in [0.0, 1.0]")
    if not math.isfinite(args.farfield_negative_probability) or not (
        0.0 <= args.farfield_negative_probability <= 1.0
    ):
        parser.error("--farfield-negative-probability must be finite and in [0.0, 1.0]")
    if args.farfield_probability + args.farfield_negative_probability > 1.0:
        parser.error("--farfield-probability + --farfield-negative-probability must be <= 1.0")
    if args.farfield_probability > 0.0 or args.farfield_negative_probability > 0.0:
        if args.maestro_dir is not None and args.maestro_ratio == 1.0 and not args.maestro_augment:
            parser.error(
                "--farfield-probability / --farfield-negative-probability cannot be enabled "
                "on a MAESTRO-only run (--maestro-ratio 1.0) with --no-maestro-augment"
            )
        if args.farfield_dir is not None:
            ff_root = Path(args.farfield_dir).resolve()
            if any(p.lower() in ("val", "test") for p in ff_root.parts):
                parser.error(f"--farfield-dir must not reference a held-out val/test directory: {args.farfield_dir}")
            ff_manifest = ff_root / "ambient" / "manifest.json"
            if not ff_manifest.is_file():
                ff_manifest = ff_root / "manifest.json"
            if not ff_manifest.is_file():
                parser.error(f"Far-field manifest not found under {ff_root}")
    if args.farfield_rir_dir is not None:
        ff_rir_root = Path(args.farfield_rir_dir).resolve()
        if any(p.lower() in ("val", "test") for p in ff_rir_root.parts):
            parser.error(f"--farfield-rir-dir must not reference a held-out val/test directory: {args.farfield_rir_dir}")
        if not ff_rir_root.is_dir():
            parser.error(f"--farfield-rir-dir directory not found: {args.farfield_rir_dir}")
    try:
        args.ema_decay = validate_ema_decay(args.ema_decay)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        args.normuon_beta2 = validate_normuon_beta2(args.normuon_beta2)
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
                onset_pos_weight=args.onset_pos_weight,
                pedal_edge_weight=args.pedal_edge_weight,
                label_smoothing_alpha=0.0,
                active_offset_neg_weight=args.active_offset_neg_weight,
                finger_release_weight=args.finger_release_weight,
                pedal_frame_edge_boost=args.pedal_frame_edge_boost,
                masked_soft_onset_boost=args.masked_soft_onset_boost,
                masked_soft_onset_max_weight=args.masked_soft_onset_max_weight,
            )
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.dual_axis_dim <= 0:
        parser.error("--dual-axis-dim must be > 0")
    if args.dual_axis_heads <= 0:
        parser.error("--dual-axis-heads must be > 0")
    if args.dual_axis_layers < 1:
        parser.error("--dual-axis-layers must be >= 1")
    if not math.isfinite(args.dual_axis_ffn_expansion) or args.dual_axis_ffn_expansion <= 0.0:
        parser.error(
            f"--dual-axis-ffn-expansion must be finite and > 0, got {args.dual_axis_ffn_expansion}"
        )
    if args.decoder_feedback_kernel_size != 0 and (
        args.decoder_feedback_kernel_size < 5 or args.decoder_feedback_kernel_size % 2 == 0
    ):
        parser.error(
            "--decoder-feedback-kernel-size must be 0 (disabled) or an odd integer >= 5, "
            f"got {args.decoder_feedback_kernel_size}"
        )
    if args.finger_release_refine_kernel_size < 3 or args.finger_release_refine_kernel_size % 2 == 0:
        parser.error(
            "--finger-release-refine-kernel-size must be an odd integer >= 3, "
            f"got {args.finger_release_refine_kernel_size}"
        )
    if args.finger_release_refine_dim < 4:
        parser.error(
            f"--finger-release-refine-dim must be >= 4, got {args.finger_release_refine_dim}"
        )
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
    if "finger_release_refine" in explicit_args and "finger_release_head" in explicit_args:
        if args.finger_release_refine and not args.finger_release_head:
            parser.error("--finger-release-refine requires --finger-release-head")

    if not math.isfinite(args.lr_min_ratio) or not (0.0 <= args.lr_min_ratio <= 1.0):
        parser.error(f"--lr-min-ratio must be finite and in [0.0, 1.0], got {args.lr_min_ratio}")
    if args.max_checkpoints_to_keep < 1:
        parser.error(
            f"--max-checkpoints-to-keep must be >= 1, got {args.max_checkpoints_to_keep}"
        )
    try:
        args.eval_save_steps = parse_eval_save_steps(args.eval_save_steps)
    except ValueError as exc:
        parser.error(str(exc))

    if "warmup_steps" in explicit_args:
        if args.warmup_steps > args.num_steps:
            parser.error("--warmup-steps must be <= --num-steps")
    elif args.warmup_steps > args.num_steps:
        args.warmup_steps = min(args.warmup_steps, max(0, args.num_steps - 1))

    if args.lr_schedule == "wsd":
        if args.lr_decay_steps is None:
            args.lr_decay_steps = max(
                0, min(args.num_steps - args.warmup_steps, max(1, args.num_steps // 4))
            )
        if args.lr_decay_steps < 0:
            parser.error("--lr-decay-steps must be >= 0")
        if args.warmup_steps + args.lr_decay_steps > args.num_steps:
            parser.error(
                f"--warmup-steps ({args.warmup_steps}) + --lr-decay-steps ({args.lr_decay_steps}) "
                f"must be <= --num-steps ({args.num_steps})"
            )
    elif args.lr_decay_steps is not None:
        parser.error("--lr-decay-steps is only valid with --lr-schedule wsd")

    return args


def resolve_training_minibatch_size(
    args: argparse.Namespace,
    active_config: Mapping[str, object],
    num_devices: int,
) -> int:
    """Resolve effective microbatch size, auto-selecting L2-resident default for dual-axis."""
    explicit_args = getattr(args, "_explicit_args", set())
    if "minibatch_size" not in explicit_args and active_config.get("backbone") == "dual-axis":
        minibatch_size = DEFAULT_DUAL_AXIS_MINIBATCH_SIZE
        if num_devices > 1 and minibatch_size % num_devices != 0:
            for candidate in (4, 8, 16, 32, DEFAULT_BATCH_SIZE):
                if (
                    candidate >= num_devices
                    and candidate % num_devices == 0
                    and DEFAULT_BATCH_SIZE % candidate == 0
                ):
                    minibatch_size = candidate
                    break
    else:
        minibatch_size = int(args.minibatch_size)
    if num_devices > 1 and minibatch_size % num_devices != 0:
        raise ValueError(
            f"--minibatch-size ({minibatch_size}) must be divisible by num_devices ({num_devices})"
        )
    return minibatch_size
