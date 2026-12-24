#!/usr/bin/env bash
# ==============================================================================
# Audio-to-Midi v0.7.0 Release Training Recipe (4,375,075 trainable parameters)
# ==============================================================================
# Explicit, self-contained baseline recipe reproducing the published v0.7.0
# checkpoint (`Audio2Midi_JaxCheckpoint_v0.7.0.tgz`):
#   - Architecture: Stereo Harmonic-Contrast DFT stem (`dft-harmonic`) +
#     10-layer Dual-Axis v2 Transformer (`dim=128, heads=4, ffn=2.0`) +
#     Conditioned 7-head decoder (`decoder_feedback_kernel_size=7`,
#     `--finger-release-head --finger-release-refine`, `k=7, dim=16`).
#   - Data & Live Augmentations: 50% MAESTRO v3.0.0 (`train`) + 50% stationary
#     multi-engine piano pool, with live iPhone MEMS mic + MIT RIR (`p=0.15`),
#     phone-noise distractors (`p=0.15` mix + `p=0.06` pure-noise negatives),
#     and far-field large-hall reverb & roar (`p=0.08` + `p=0.02` negatives).
#   - Optimization: Layer-aware Muon (`3e-3`) + AdamW (`1e-4`), FP32 EMA
#     (`0.999`), and 150k-step Warmup-Stable-Decay (`wsd`) schedule
#     (`2,000` warmup -> `118,000` peak plateau -> `30,000` cosine decay to `1%`).
#
# By default writes checkpoints to `./audio_to_midi_checkpoints_v070_baseline`
# (avoiding collision with unpacked release checkpoints in `./audio_to_midi_checkpoints`)
# and refuses to launch into an existing non-empty CHECKPOINT_DIR unless RESUME=1.
#
# Optional M=2 cross-optimizer ensemble second member:
#   OPTIMIZER=normuon SEED=43 CHECKPOINT_DIR=./audio_to_midi_checkpoints_v070_normuon \
#     ./recipes/v070_baseline.sh
#
# Usage:
#   MAESTRO_DIR=/path/to/maestro-v3.0.0 \
#   DATASET_DIR=/path/to/multi_engine_pool \
#   DISTRACTOR_DIR=/path/to/distractor_corpus \
#   RIR_DIR=/path/to/rir_corpus \
#   FARFIELD_DIR=/path/to/farfield_corpus \
#     ./recipes/v070_baseline.sh [extra train.py args...]
#
# Validation / CI dry-run (validates all flags via train_cli.parse_args without
# starting training):
#   ./recipes/v070_baseline.sh --dry-run
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python}"

DRY_RUN=0
PRINT_ARGV_JSON=0
EXTRA_ARGS=()

show_help() {
  sed -n '2,38p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  cat <<'EOF'

Recipe control flags (mutually exclusive):
  --dry-run          Validate all CLI arguments via train_cli.parse_args() and
                     print the resolved command without launching training.
  --print-argv-json  Print the resolved train.py argument vector as a JSON list
                     (requires corpus directory env vars to be set).
  -h, --help         Show this help message and exit.

Overridable environment variables:
  PYTHON_BIN         Python interpreter (default: python)
  MAESTRO_DIR        MAESTRO v3.0.0 root directory (fallback: $MAESTRO_DATASET_DIR)
  DATASET_DIR        Multi-engine dataset directory (fallback: $AUDIO_TO_MIDI_DATASET_DIR)
  DISTRACTOR_DIR     Prepared phone-noise distractor corpus directory (with manifest.json)
  RIR_DIR            MIT room impulse response corpus directory
  FARFIELD_DIR       Far-field ambient corpus directory (with manifest.json)
  FARFIELD_RIR_DIR   Optional large-hall RIR directory for far-field augmentation
  CHECKPOINT_DIR     Output checkpoint directory
                     (default: <repo>/audio_to_midi_checkpoints_v070_baseline)
  RESUME             Set RESUME=1 to allow resuming inside a non-empty CHECKPOINT_DIR
                     (default: 0)
  VALIDATION_DIRS    Optional colon-separated NAME=PATH validation directories
  SEED               Deterministic loader/training RNG seed (default: 42)
  AUG_SEED           Optional separate audio augmentation seed (defaults to SEED)
  OPTIMIZER          Optimizer: muon | normuon | adamw (default: muon)
  EMA_DECAY          FP32 EMA decay in [0, 1) (default: 0.999)
  NUM_WORKERS        Grain data-loader worker processes (default: 3)
  JAX_CACHE_DIR      Optional persistent JAX compilation cache directory
EOF
}

for arg in "$@"; do
  case "${arg}" in
    --dry-run)
      DRY_RUN=1
      ;;
    --print-argv-json)
      PRINT_ARGV_JSON=1
      ;;
    -h|--help)
      show_help
      exit 0
      ;;
    *)
      EXTRA_ARGS+=("${arg}")
      ;;
  esac
done

if [[ "${DRY_RUN}" -eq 1 && "${PRINT_ARGV_JSON}" -eq 1 ]]; then
  echo "ERROR: --dry-run and --print-argv-json cannot be combined." >&2
  exit 2
fi

MAESTRO_DIR="${MAESTRO_DIR:-${MAESTRO_DATASET_DIR:-}}"
DATASET_DIR="${DATASET_DIR:-${AUDIO_TO_MIDI_DATASET_DIR:-}}"
DISTRACTOR_DIR="${DISTRACTOR_DIR:-}"
RIR_DIR="${RIR_DIR:-}"
FARFIELD_DIR="${FARFIELD_DIR:-}"
FARFIELD_RIR_DIR="${FARFIELD_RIR_DIR:-}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${REPO_ROOT}/audio_to_midi_checkpoints_v070_baseline}"
RESUME="${RESUME:-0}"
VALIDATION_DIRS="${VALIDATION_DIRS:-}"
SEED="${SEED:-42}"
AUG_SEED="${AUG_SEED:-}"
OPTIMIZER="${OPTIMIZER:-muon}"
EMA_DECAY="${EMA_DECAY:-0.999}"
NUM_WORKERS="${NUM_WORKERS:-3}"
JAX_CACHE_DIR="${JAX_CACHE_DIR:-}"

STUB_TMPDIR=""
cleanup_stub() {
  if [[ -n "${STUB_TMPDIR}" && -d "${STUB_TMPDIR}" ]]; then
    rm -rf "${STUB_TMPDIR}"
  fi
}
trap cleanup_stub EXIT

if [[ "${DRY_RUN}" -eq 1 ]]; then
  # For --dry-run only, preserve any explicitly supplied paths so user path typos
  # are caught immediately, while creating ephemeral stub files only for unset
  # corpus variables so offline / CI flag validation works without datasets.
  if [[ -z "${MAESTRO_DIR}" || -z "${DATASET_DIR}" || -z "${DISTRACTOR_DIR}" || -z "${RIR_DIR}" || -z "${FARFIELD_DIR}" ]]; then
    STUB_TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/a2m_v070_recipe_stub.XXXXXX")"
    if [[ -z "${MAESTRO_DIR}" ]]; then
      MAESTRO_DIR="${STUB_TMPDIR}/maestro-v3.0.0"
      mkdir -p "${MAESTRO_DIR}"
    fi
    if [[ -z "${DATASET_DIR}" ]]; then
      DATASET_DIR="${STUB_TMPDIR}/multi_engine_pool"
      mkdir -p "${DATASET_DIR}"
    fi
    if [[ -z "${DISTRACTOR_DIR}" ]]; then
      DISTRACTOR_DIR="${STUB_TMPDIR}/distractor_corpus"
      mkdir -p "${DISTRACTOR_DIR}"
      printf '{}\n' > "${DISTRACTOR_DIR}/manifest.json"
    fi
    if [[ -z "${RIR_DIR}" ]]; then
      RIR_DIR="${STUB_TMPDIR}/rir_corpus"
      mkdir -p "${RIR_DIR}/train"
      printf 'RIFF\0\0\0\0WAVE' > "${RIR_DIR}/train/stub.wav"
    fi
    if [[ -z "${FARFIELD_DIR}" ]]; then
      FARFIELD_DIR="${STUB_TMPDIR}/farfield_corpus"
      mkdir -p "${FARFIELD_DIR}"
      printf '{}\n' > "${FARFIELD_DIR}/manifest.json"
    fi
  fi
else
  # Both normal launch and --print-argv-json require real caller-supplied paths
  # (never emitting ephemeral deleted temp paths in --print-argv-json output).
  MISSING_VARS=()
  [[ -z "${MAESTRO_DIR}" ]] && MISSING_VARS+=("MAESTRO_DIR")
  [[ -z "${DATASET_DIR}" ]] && MISSING_VARS+=("DATASET_DIR")
  [[ -z "${DISTRACTOR_DIR}" ]] && MISSING_VARS+=("DISTRACTOR_DIR")
  [[ -z "${RIR_DIR}" ]] && MISSING_VARS+=("RIR_DIR")
  [[ -z "${FARFIELD_DIR}" ]] && MISSING_VARS+=("FARFIELD_DIR")
  if [[ "${#MISSING_VARS[@]}" -gt 0 ]]; then
    echo "ERROR: Missing required corpus environment variable(s): ${MISSING_VARS[*]}" >&2
    echo "Run '${BASH_SOURCE[0]} --help' for usage, or pass '--dry-run' to validate flags." >&2
    exit 2
  fi
fi

# Validate MAESTRO_DIR, DATASET_DIR, and VALIDATION_DIRS exist on disk
if [[ ! -d "${MAESTRO_DIR}" ]]; then
  echo "ERROR: --maestro-dir directory not found: ${MAESTRO_DIR}" >&2
  exit 2
fi
if [[ ! -d "${DATASET_DIR}" ]]; then
  echo "ERROR: --dataset-dir directory not found: ${DATASET_DIR}" >&2
  exit 2
fi

VAL_ARGS=()
if [[ -n "${VALIDATION_DIRS}" ]]; then
  IFS=':' read -r -a VAL_ARRAY <<< "${VALIDATION_DIRS}"
  for val_spec in "${VAL_ARRAY[@]}"; do
    if [[ -n "${val_spec}" ]]; then
      if [[ "${val_spec}" == *=* ]]; then
        val_path="${val_spec#*=}"
      else
        val_path="${val_spec}"
      fi
      if [[ -z "${val_path}" || ! -d "${val_path}" ]]; then
        echo "ERROR: --validation-dir directory not found for '${val_spec}': ${val_path}" >&2
        exit 2
      fi
      VAL_ARGS+=(--validation-dir "${val_spec}")
    fi
  done
fi

# Guard against accidentally resuming or clobbering an existing non-empty checkpoint directory
if [[ "${DRY_RUN}" -eq 0 && "${PRINT_ARGV_JSON}" -eq 0 ]]; then
  if [[ -e "${CHECKPOINT_DIR}" ]]; then
    if [[ ! -d "${CHECKPOINT_DIR}" ]]; then
      echo "ERROR: CHECKPOINT_DIR exists and is not a directory: ${CHECKPOINT_DIR}" >&2
      exit 2
    fi
    if [[ -n "$(ls -A "${CHECKPOINT_DIR}" 2>/dev/null)" && "${RESUME}" != "1" ]]; then
      echo "ERROR: CHECKPOINT_DIR '${CHECKPOINT_DIR}' already exists and is non-empty." >&2
      echo "Set RESUME=1 to resume from '${CHECKPOINT_DIR}', or choose a fresh CHECKPOINT_DIR." >&2
      exit 2
    fi
  fi
fi

TRAIN_ARGS=(
  # Data & 50/50 MAESTRO + multi-engine mixing
  --maestro-dir "${MAESTRO_DIR}"
  --dataset-dir "${DATASET_DIR}"
  --maestro-ratio 0.5
  --maestro-augment
  --maestro-apply-sustain

  # Live room, phone-mic, distractor, and far-field augmentations
  --distractor-dir "${DISTRACTOR_DIR}"
  --distractor-probability 0.15
  --distractor-negative-probability 0.06
  --rir-dir "${RIR_DIR}"
  --phone-mic-probability 0.15
  --farfield-dir "${FARFIELD_DIR}"
  --farfield-probability 0.08
  --farfield-negative-probability 0.02

  # Architecture: 4.38M (4,375,075) Harmonic-Contrast Stereo Dual-Axis v2 (7 heads)
  --stem dft-harmonic
  --no-stem-mono
  --backbone dual-axis
  --dual-axis-dim 128
  --dual-axis-heads 4
  --dual-axis-layers 10
  --dual-axis-ffn-expansion 2.0
  --decoder-feedback-kernel-size 7
  --finger-release-head
  --finger-release-weight 0.5
  --finger-release-refine
  --finger-release-refine-kernel-size 7
  --finger-release-refine-dim 16

  # Factored head loss weights & calibrated loss options
  --onset-weight 3.0
  --offset-weight 2.5
  --frame-weight 1.0
  --velocity-weight 2.0
  --pedal-weight 2.5
  --velocity-corr-weight 0.02
  --held-key-onset-weight 2.5
  --soft-onset-boost 1.0
  --onset-pos-weight 1.0
  --active-offset-neg-weight 2.0
  --pedal-edge-weight 2.5
  --pedal-frame-edge-boost 0.0
  --masked-soft-onset-boost 0.0

  # Optimizer, FP32 EMA, and 150k WSD learning-rate schedule
  --optimizer "${OPTIMIZER}"
  --ema-decay "${EMA_DECAY}"
  --lr-schedule wsd
  --warmup-steps 2000
  --lr-decay-steps 30000
  --lr-min-ratio 0.01
  --num-steps 150000

  # Checkpointing, determinism, and worker runtime
  --checkpoint-dir "${CHECKPOINT_DIR}"
  --eval-save-steps 25000,50000,80000,100000,120000,135000,140000,145000,150000
  --seed "${SEED}"
  --num-workers "${NUM_WORKERS}"
)

if [[ -n "${FARFIELD_RIR_DIR}" ]]; then
  TRAIN_ARGS+=(--farfield-rir-dir "${FARFIELD_RIR_DIR}")
fi

if [[ -n "${AUG_SEED}" ]]; then
  TRAIN_ARGS+=(--aug-seed "${AUG_SEED}")
fi

if [[ -n "${JAX_CACHE_DIR}" ]]; then
  TRAIN_ARGS+=(--jax-cache-dir "${JAX_CACHE_DIR}")
fi

if [[ "${#VAL_ARGS[@]}" -gt 0 ]]; then
  TRAIN_ARGS+=("${VAL_ARGS[@]}")
fi

ALL_ARGS=("${TRAIN_ARGS[@]}")
if [[ "${#EXTRA_ARGS[@]}" -gt 0 ]]; then
  ALL_ARGS+=("${EXTRA_ARGS[@]}")
fi

if [[ "${PRINT_ARGV_JSON}" -eq 1 ]]; then
  PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
    "${PYTHON_BIN}" -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "${ALL_ARGS[@]}"
  exit 0
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
    "${PYTHON_BIN}" - "${REPO_ROOT}" "${ALL_ARGS[@]}" <<'PY'
import shlex
import sys
from pathlib import Path

repo_root = Path(sys.argv[1]).resolve()
argv = sys.argv[2:]
import train_cli

parsed = train_cli.parse_args(argv, current_directory=repo_root)
cmd_str = " ".join(["python", "train.py", *[shlex.quote(a) for a in argv]])
print(cmd_str)
print(
    f"[dry-run OK] stem={parsed.stem} backbone={parsed.backbone} "
    f"d={parsed.dual_axis_dim} heads={parsed.dual_axis_heads} "
    f"L={parsed.dual_axis_layers} ffn={parsed.dual_axis_ffn_expansion} "
    f"fb_k={parsed.decoder_feedback_kernel_size} "
    f"fr_head={parsed.finger_release_head} fr_refine={parsed.finger_release_refine} "
    f"opt={parsed.optimizer} sched={parsed.lr_schedule} "
    f"steps={parsed.num_steps} warmup={parsed.warmup_steps} decay={parsed.lr_decay_steps} "
    f"min_ratio={parsed.lr_min_ratio} ema={parsed.ema_decay}",
    file=sys.stderr,
)
PY
  exit 0
fi

exec "${PYTHON_BIN}" "${REPO_ROOT}/train.py" "${ALL_ARGS[@]}"
