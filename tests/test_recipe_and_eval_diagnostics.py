"""Comprehensive unit and integration tests for:
- Issue #97: Checked-in explicit `v0.7.0` release training recipe (`recipes/v070_baseline.sh`)
- Issue #98: Masked soft-note & overtone-masked soft-note onset recall diagnostics
- Issue #99: Continuous-CC64 sustain-pedal frame error breakdown & 4-row onset+offset F1 oracle
- `evaluate.py --diagnostics` CLI & worker-pool integration (zero default behavior/schema change)
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import types

if "modelutil" not in sys.modules:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

import equinox as eqx
import jax
import jax.numpy as jnp
import mido
import numpy as np
import orbax.checkpoint as ocp
import pytest
import soundfile as sf

from checkpointing import init_ema_params, resolve_training_model_config
import eval_diagnostics as diag_mod
import eval_metrics as metrics_mod
import evaluate as evaluate_mod
from labels import (
    DecodeConfig,
    FRAME_OFFSET,
    OFFSET_OFFSET,
    ONSET_OFFSET,
    PACKED_HEAD_DIM,
    PACKED_HEAD_WITH_KEY_RELEASE_DIM,
    PACKED_KEY_FRAME_OFFSET,
    PACKED_KEY_OFFSET_OFFSET,
    PEDAL_OFFSET,
    PedalEvent as LabelPedalEvent,
    SUSTAIN_PEDAL_CC,
    VELOCITY_OFFSET,
    parse_midi_file as labels_parse_midi_file,
)
from model import OutputSequenceGenerator, count_model_parameters, get_model_metadata, model_config
from optim_utils import DEFAULT_MUON_LR_MULTIPLIER, setup_optimizers
import train_cli

REPO_ROOT = Path(__file__).resolve().parent.parent
RECIPE_PATH = REPO_ROOT / "recipes" / "v070_baseline.sh"

_RECIPE_ENV_VARS_TO_SCRUB = {
    "MAESTRO_DIR",
    "MAESTRO_DATASET_DIR",
    "DATASET_DIR",
    "AUDIO_TO_MIDI_DATASET_DIR",
    "DISTRACTOR_DIR",
    "RIR_DIR",
    "FARFIELD_DIR",
    "FARFIELD_RIR_DIR",
    "CHECKPOINT_DIR",
    "RESUME",
    "VALIDATION_DIRS",
    "SEED",
    "AUG_SEED",
    "OPTIMIZER",
    "EMA_DECAY",
    "NUM_WORKERS",
    "JAX_CACHE_DIR",
    "PYTHON_BIN",
}


def _sanitized_recipe_env(tmp_path: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _RECIPE_ENV_VARS_TO_SCRUB}
    env["PYTHON_BIN"] = sys.executable
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["MPLCONFIGDIR"] = str(tmp_path / "mpl")
    return env


# ==============================================================================
# Part 1 — Issue #97: Checked-In v0.7.0 Release Training Recipe
# ==============================================================================


def _create_recipe_corpus_stubs(base_dir: Path) -> dict[str, Path]:
    maestro_dir = base_dir / "maestro_v3"
    dataset_dir = base_dir / "multi_engine_pool"
    distractor_dir = base_dir / "distractor_corpus"
    rir_dir = base_dir / "rir_corpus"
    farfield_dir = base_dir / "farfield_corpus"

    maestro_dir.mkdir(parents=True)
    dataset_dir.mkdir(parents=True)
    distractor_dir.mkdir(parents=True)
    (distractor_dir / "manifest.json").write_text("{}\n", encoding="utf-8")
    (rir_dir / "train").mkdir(parents=True)
    (rir_dir / "train" / "room0.wav").write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
    farfield_dir.mkdir(parents=True)
    (farfield_dir / "manifest.json").write_text("{}\n", encoding="utf-8")

    return {
        "MAESTRO_DIR": maestro_dir,
        "DATASET_DIR": dataset_dir,
        "DISTRACTOR_DIR": distractor_dir,
        "RIR_DIR": rir_dir,
        "FARFIELD_DIR": farfield_dir,
    }


def test_v070_recipe_dry_run_checkpoint_guards_and_dir_validation(tmp_path: Path):
    assert RECIPE_PATH.is_file(), f"Missing recipe script: {RECIPE_PATH}"
    assert os.access(RECIPE_PATH, os.X_OK), f"Recipe script must be executable: {RECIPE_PATH}"

    clean_env = _sanitized_recipe_env(tmp_path)

    # 1. --dry-run succeeds out-of-the-box with zero corpus env vars set and uses
    #    default audio_to_midi_checkpoints_v070_baseline (NOT audio_to_midi_checkpoints!)
    dry = subprocess.run(
        [str(RECIPE_PATH), "--dry-run"],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert dry.returncode == 0, f"--dry-run failed:\nSTDOUT:\n{dry.stdout}\nSTDERR:\n{dry.stderr}"
    assert "python train.py" in dry.stdout
    assert "audio_to_midi_checkpoints_v070_baseline" in dry.stdout
    assert "[dry-run OK]" in dry.stderr

    # 2. Combining --dry-run and --print-argv-json is rejected
    both_flags = subprocess.run(
        [str(RECIPE_PATH), "--dry-run", "--print-argv-json"],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert both_flags.returncode == 2
    assert "cannot be combined" in both_flags.stderr

    # 3. --print-argv-json without corpus env vars fails cleanly (never leaks deleted temp dirs!)
    print_no_env = subprocess.run(
        [str(RECIPE_PATH), "--print-argv-json"],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert print_no_env.returncode == 2
    for var_name in ("MAESTRO_DIR", "DATASET_DIR", "DISTRACTOR_DIR", "RIR_DIR", "FARFIELD_DIR"):
        assert var_name in print_no_env.stderr

    # 4. Normal launch without corpus env vars fails fast with exit code 2
    no_env = subprocess.run(
        [str(RECIPE_PATH)],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert no_env.returncode == 2

    # 5. --dry-run validates explicitly supplied MAESTRO_DIR, DATASET_DIR, VALIDATION_DIRS, and RIR_DIR
    for env_key, expected_msg in (
        ("MAESTRO_DIR", "--maestro-dir"),
        ("DATASET_DIR", "--dataset-dir"),
        ("RIR_DIR", "--rir-dir"),
    ):
        bad = subprocess.run(
            [str(RECIPE_PATH), "--dry-run"],
            env={**clean_env, env_key: str(tmp_path / f"missing_{env_key}")},
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert bad.returncode != 0
        assert expected_msg in bad.stderr

    bad_val = subprocess.run(
        [str(RECIPE_PATH), "--dry-run"],
        env={**clean_env, "VALIDATION_DIRS": f"val_clean={tmp_path / 'missing_val_dir'}"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert bad_val.returncode == 2
    assert "--validation-dir" in bad_val.stderr

    # 6. Unknown extra CLI flag caught by train_cli.parse_args in --dry-run
    bad_flag = subprocess.run(
        [str(RECIPE_PATH), "--dry-run", "--nonexistent-train-cli-flag"],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert bad_flag.returncode != 0

    # 7. Non-empty CHECKPOINT_DIR refused unless RESUME=1
    stubs = _create_recipe_corpus_stubs(tmp_path / "corpora_guard")
    non_empty_ckpt = tmp_path / "existing_ckpt"
    non_empty_ckpt.mkdir()
    (non_empty_ckpt / "1000").mkdir()

    launch_env = {
        **clean_env,
        **{k: str(v) for k, v in stubs.items()},
        "CHECKPOINT_DIR": str(non_empty_ckpt),
        "PYTHON_BIN": "/bin/true",
    }
    refused = subprocess.run(
        [str(RECIPE_PATH)],
        env=launch_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert refused.returncode == 2
    assert "RESUME=1" in refused.stderr

    resumed = subprocess.run(
        [str(RECIPE_PATH)],
        env={**launch_env, "RESUME": "1"},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert resumed.returncode == 0


def test_v070_recipe_parses_to_exact_v070_architecture_params_and_wsd_schedule(tmp_path: Path):
    stubs = _create_recipe_corpus_stubs(tmp_path / "corpora")
    env = _sanitized_recipe_env(tmp_path)
    env.update({k: str(v) for k, v in stubs.items()})

    proc = subprocess.run(
        [str(RECIPE_PATH), "--print-argv-json"],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    argv = json.loads(proc.stdout)
    args = train_cli.parse_args(argv, current_directory=REPO_ROOT)

    # Verify default checkpoint_dir does NOT collide with ./audio_to_midi_checkpoints
    assert args.checkpoint_dir == REPO_ROOT / "audio_to_midi_checkpoints_v070_baseline"

    # Verify every single v0.7.0 baseline hyperparameter
    assert args.maestro_dir == stubs["MAESTRO_DIR"]
    assert args.dataset_dir == stubs["DATASET_DIR"]
    assert args.distractor_dir == stubs["DISTRACTOR_DIR"]
    assert args.rir_dir == stubs["RIR_DIR"]
    assert args.farfield_dir == stubs["FARFIELD_DIR"]
    assert args.maestro_ratio == pytest.approx(0.5)
    assert args.maestro_augment is True
    assert args.maestro_apply_sustain is True
    assert args.distractor_probability == pytest.approx(0.15)
    assert args.distractor_negative_probability == pytest.approx(0.06)
    assert args.phone_mic_probability == pytest.approx(0.15)
    assert args.farfield_probability == pytest.approx(0.08)
    assert args.farfield_negative_probability == pytest.approx(0.02)

    assert args.stem == "dft-harmonic"
    assert args.stem_mono is False
    assert args.backbone == "dual-axis"
    assert args.dual_axis_dim == 128
    assert args.dual_axis_heads == 4
    assert args.dual_axis_layers == 10
    assert args.dual_axis_ffn_expansion == pytest.approx(2.0)
    assert args.decoder_feedback_kernel_size == 7
    assert args.finger_release_head is True
    assert args.finger_release_weight == pytest.approx(0.5)
    assert args.finger_release_refine is True
    assert args.finger_release_refine_kernel_size == 7
    assert args.finger_release_refine_dim == 16

    assert args.onset_weight == pytest.approx(3.0)
    assert args.offset_weight == pytest.approx(2.5)
    assert args.frame_weight == pytest.approx(1.0)
    assert args.velocity_weight == pytest.approx(2.0)
    assert args.pedal_weight == pytest.approx(2.5)
    assert args.velocity_corr_weight == pytest.approx(0.02)
    assert args.held_key_onset_weight == pytest.approx(2.5)
    assert args.soft_onset_boost == pytest.approx(1.0)
    assert args.onset_pos_weight == pytest.approx(1.0)
    assert args.active_offset_neg_weight == pytest.approx(2.0)
    assert args.pedal_edge_weight == pytest.approx(2.5)
    assert args.pedal_frame_edge_boost == pytest.approx(0.0)
    assert args.masked_soft_onset_boost == pytest.approx(0.0)

    assert args.optimizer == "muon"
    assert args.ema_decay == pytest.approx(0.999)
    assert args.lr_schedule == "wsd"
    assert args.warmup_steps == 2000
    assert args.lr_decay_steps == 30000
    assert args.lr_min_ratio == pytest.approx(0.01)
    assert args.num_steps == 150_000
    assert args.minibatch_size == 2
    assert args.seed == 42
    assert args.eval_save_steps == (
        25000,
        50000,
        80000,
        100000,
        120000,
        135000,
        140000,
        145000,
        150000,
    )

    # Verify resolved model config produces exact v0.7.0 trainable parameter count (4,375,075)
    fresh_ckpt_dir = tmp_path / "fresh_v070_ckpt"
    active_config, existing_step = resolve_training_model_config(
        fresh_ckpt_dir,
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
    assert existing_step is None
    model, _state = eqx.nn.make_with_state(OutputSequenceGenerator)(
        active_config, jax.random.PRNGKey(0)
    )
    param_counts = count_model_parameters(model)
    assert param_counts["trainable_total"] == 4_375_075

    # Verify WSD schedule (2k linear warmup -> 118k constant 3e-3 peak -> 30k cosine decay to 1%)
    base_lr = 1e-4
    peak_muon_lr = base_lr * DEFAULT_MUON_LR_MULTIPLIER  # 3e-3
    _tx, muon_sched = setup_optimizers(
        base_lr,
        weight_decay=0.005,
        warmup_steps=args.warmup_steps,
        num_steps=args.num_steps,
        lr_min_ratio=args.lr_min_ratio,
        optimizer=args.optimizer,
        lr_schedule=args.lr_schedule,
        lr_decay_steps=args.lr_decay_steps,
        normuon_beta2=args.normuon_beta2,
    )
    assert float(muon_sched(0)) == pytest.approx(0.0, abs=1e-12)
    assert float(muon_sched(1000)) == pytest.approx(0.5 * peak_muon_lr, rel=1e-5)
    assert float(muon_sched(2000)) == pytest.approx(peak_muon_lr, rel=1e-6)
    assert float(muon_sched(60_000)) == pytest.approx(peak_muon_lr, rel=1e-6)
    assert float(muon_sched(120_000)) == pytest.approx(peak_muon_lr, rel=1e-6)
    assert float(muon_sched(135_000)) == pytest.approx(0.505 * peak_muon_lr, rel=1e-4)
    assert float(muon_sched(150_000)) == pytest.approx(0.01 * peak_muon_lr, rel=1e-5)

    # Verify env overrides (OPTIMIZER=normuon, SEED=43, AUG_SEED=99, real VALIDATION_DIRS)
    val_a = tmp_path / "va"
    val_b = tmp_path / "vb"
    val_a.mkdir()
    val_b.mkdir()
    env_override = {
        **env,
        "OPTIMIZER": "normuon",
        "SEED": "43",
        "AUG_SEED": "99",
        "CHECKPOINT_DIR": str(tmp_path / "custom_ckpt"),
        "VALIDATION_DIRS": f"val_a={val_a}:val_b={val_b}",
    }
    proc_ov = subprocess.run(
        [str(RECIPE_PATH), "--print-argv-json", "--max-checkpoints-to-keep", "9"],
        env=env_override,
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    args_ov = train_cli.parse_args(json.loads(proc_ov.stdout), current_directory=REPO_ROOT)
    assert args_ov.optimizer == "normuon"
    assert args_ov.seed == 43
    assert args_ov.aug_seed == 99
    assert args_ov.checkpoint_dir == tmp_path / "custom_ckpt"
    assert args_ov.max_checkpoints_to_keep == 9
    assert len(args_ov.validation_dir) == 2


# ==============================================================================
# Part 2.1 — Issue #99: Continuous CC64 Timeline & Bucketed Pedal Frame Error
# ==============================================================================


def test_parse_and_rasterize_continuous_midi_cc64_center_sampling_tempo_and_eof(tmp_path: Path):
    midi_path = tmp_path / "half_pedal.mid"
    mid = mido.MidiFile(ticks_per_beat=480)
    tr0 = mido.MidiTrack()
    tr1 = mido.MidiTrack()
    mid.tracks.extend([tr0, tr1])

    # Track 0: 120 BPM (500_000 us/beat -> 960 ticks/sec) -> 60 BPM (1_000_000 us/beat) at tick 480 (0.50s)
    tr0.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))
    tr0.append(mido.MetaMessage("set_tempo", tempo=1_000_000, time=480))

    tr1.append(mido.Message("note_on", note=60, velocity=80, time=0))
    tr1.append(mido.Message("control_change", control=SUSTAIN_PEDAL_CC, value=20, time=96))   # 0.10s
    tr1.append(mido.Message("control_change", control=SUSTAIN_PEDAL_CC, value=55, time=96))   # 0.20s
    tr1.append(mido.Message("control_change", control=SUSTAIN_PEDAL_CC, value=64, time=96))   # 0.30s
    tr1.append(mido.Message("control_change", control=SUSTAIN_PEDAL_CC, value=0, time=96))    # 0.40s
    tr1.append(mido.Message("control_change", control=SUSTAIN_PEDAL_CC, value=100, time=0))   # 0.40s (same tick)
    tr1.append(mido.Message("control_change", control=SUSTAIN_PEDAL_CC, value=127, time=96))  # 0.50s
    tr1.append(mido.Message("control_change", control=SUSTAIN_PEDAL_CC, value=72, time=48))   # 0.60s (60 BPM)
    tr1.append(mido.Message("control_change", control=SUSTAIN_PEDAL_CC, value=0, time=48))    # 0.70s
    tr1.append(mido.Message("note_off", note=60, velocity=0, time=48))
    mid.save(str(midi_path))

    # labels.parse_midi_file drops intermediate CC64 values (20, 55, 127, 72)
    _notes, bin_pedals, _has_p = labels_parse_midi_file(midi_path)
    assert len(bin_pedals) == 2
    assert bin_pedals[0].onset_sec == pytest.approx(0.30)
    assert bin_pedals[0].offset_sec == pytest.approx(0.40)
    assert bin_pedals[1].onset_sec == pytest.approx(0.40)
    assert bin_pedals[1].offset_sec == pytest.approx(0.70)

    raw_events = metrics_mod.parse_midi_cc64_events(midi_path)
    assert [v for _t, v in raw_events] == [20, 55, 64, 0, 100, 127, 72, 0]

    cc64 = metrics_mod.load_midi_cc64_frames(midi_path, num_frames=40, duration_per_frame=0.02)
    assert cc64.dtype == np.int32 and cc64.shape == (40,)
    assert np.all(cc64[0:5] == 0)
    assert np.all(cc64[5:10] == 20)
    assert np.all(cc64[10:15] == 55)
    assert np.all(cc64[15:20] == 64)
    assert np.all(cc64[20:25] == 100)  # same-tick last-event-wins
    assert np.all(cc64[25:30] == 127)
    assert np.all(cc64[30:35] == 72)
    assert np.all(cc64[35:40] == 0)

    # Half-frame center sampling ((f + 0.5) * 0.02 -> centers at 0.010, 0.030, 0.050, 0.070):
    # - An event at 0.024s (nearest frame = 1) is <= frame 1 center 0.030s -> activates frame 1!
    # - Exact midpoint boundary: 0.030000s activates frame 1; 0.030001s activates frame 2.
    assert metrics_mod.rasterize_cc64_frames(
        [(0.024, 80)], num_frames=4, duration_per_frame=0.02
    ).tolist() == [0, 80, 80, 80]
    assert metrics_mod.rasterize_cc64_frames(
        [(0.030000, 80)], num_frames=4, duration_per_frame=0.02
    ).tolist() == [0, 80, 80, 80]
    assert metrics_mod.rasterize_cc64_frames(
        [(0.030001, 80)], num_frames=4, duration_per_frame=0.02
    ).tolist() == [0, 0, 80, 80]


def test_dense_600_segment_tempo_map_zero_drift_and_unterminated_eof_pedal_close(tmp_path: Path):
    # 1. Dense 600-segment rubato tempo map: exact integer tick*tempo_us accumulation
    dense_path = tmp_path / "dense_rubato.mid"
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)

    exact_tick_us = 0
    tempos = [333_333, 456_789, 612_345, 501_117, 789_013]
    for seg in range(600):
        t_us = tempos[seg % len(tempos)]
        dt = 0 if seg == 0 else (7 + (seg % 11))
        if seg > 0:
            exact_tick_us += dt * prev_tempo  # noqa: F821
        tr.append(mido.MetaMessage("set_tempo", tempo=t_us, time=dt))
        prev_tempo = t_us
    # Final CC64=96 after 13 ticks, then CC64=0 after 17 ticks
    exact_on_us = exact_tick_us + 13 * prev_tempo
    exact_off_us = exact_on_us + 17 * prev_tempo
    tr.append(mido.Message("control_change", control=SUSTAIN_PEDAL_CC, value=96, time=13))
    tr.append(mido.Message("control_change", control=SUSTAIN_PEDAL_CC, value=0, time=17))
    mid.save(str(dense_path))

    denom = 480 * 1_000_000
    events = metrics_mod.parse_midi_cc64_events(dense_path)
    assert len(events) == 2
    assert events[0] == (exact_on_us / denom, 96)
    assert events[1] == (exact_off_us / denom, 0)

    # 2. Unterminated MIDI pedal hold closed at MIDI EOF when audio extends longer than MIDI
    unterm_path = tmp_path / "unterminated_pedal.mid"
    mid_u = mido.MidiFile(ticks_per_beat=480)
    tr_u = mido.MidiTrack()
    mid_u.tracks.append(tr_u)
    tr_u.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))  # 960 ticks/sec
    tr_u.append(mido.Message("note_on", note=60, velocity=80, time=0))
    tr_u.append(mido.Message("control_change", control=SUSTAIN_PEDAL_CC, value=127, time=192))  # 0.20s
    tr_u.append(mido.Message("note_off", note=60, velocity=0, time=768))  # MIDI EOF at 1.00s (no pedal-up!)
    mid_u.save(str(unterm_path))

    # 2.00s audio (100 frames @ 50 fps): pedal active on [0.20, 1.00) = frames 10..49, closed to 0 on frames 50..99!
    cc64_u = metrics_mod.load_midi_cc64_frames(unterm_path, num_frames=100, duration_per_frame=0.02)
    assert np.all(cc64_u[:10] == 0)
    assert np.all(cc64_u[10:50] == 127)
    assert np.all(cc64_u[50:100] == 0)

    # Model predicting pedal down on 10..49 and up on trailing silence 50..99 incurs 0 FN errors!
    pred_u = np.zeros((100,), dtype=bool)
    pred_u[10:50] = True
    diag_u = metrics_mod.compute_pedal_cc64_diagnostics(cc64_u, pred_u)
    assert diag_u.total_errors == 0
    assert diag_u.fn_frames == 0


def test_pedal_cc64_bucket_diagnostics_transitions_bias_and_short_gaps():
    cc64 = np.array(
        [0] * 4
        + [30] * 2
        + [60] * 2
        + [70] * 3
        + [100] * 3
        + [50] * 4
        + [127] * 3
        + [0] * 7
        + [127] * 2,
        dtype=np.int32,
    )
    assert cc64.shape == (30,)

    pred_probs = np.where(cc64 >= 64, 0.9, 0.1).astype(np.float32)
    pred_probs[0] = 0.8        # far FP (CC64=0)
    pred_probs[1] = 0.6        # far FP (CC64=0)
    pred_probs[5] = 0.7        # exact ±3 transition FP (|5-8|=3, CC64=30)
    pred_probs[9] = 0.2        # near-threshold FN (|9-8|=1, CC64=70)
    pred_probs[14:18] = 0.85   # missed 4-frame short re-pedal gap (4 FPs in 44-63)

    diag = metrics_mod.compute_pedal_cc64_diagnostics(cc64, pred_probs, threshold=0.5)
    assert diag.cc64_source == "continuous"
    assert diag.total_frames == 30
    assert diag.total_errors == 8
    assert diag.overall_error_rate == pytest.approx(8.0 / 30.0)
    assert diag.fp_frames == 7
    assert diag.fn_frames == 1
    assert diag.fp_share_of_errors == pytest.approx(7.0 / 8.0)
    assert diag.fn_share_of_errors == pytest.approx(1.0 / 8.0)
    assert diag.net_bias_rate == pytest.approx((7.0 - 1.0) / 30.0)

    disjoint_names = ("0", "1-43", "44-63", "64-83", "84-126", "127")
    assert sum(diag.buckets[k].frames for k in disjoint_names) == 30
    assert sum(diag.buckets[k].errors for k in disjoint_names) == 8
    assert sum(diag.buckets[k].share_of_total_errors for k in disjoint_names) == pytest.approx(1.0)
    assert diag.buckets["44-83"].frames == 9
    assert diag.buckets["44-83"].errors == 5
    assert diag.near_transition_errors == 6
    assert diag.near_transition_error_share == pytest.approx(6.0 / 8.0)
    assert diag.short_pedal_up_gaps == 1
    assert diag.missed_short_pedal_up_gaps == 1
    assert diag.missed_short_pedal_up_gap_rate == pytest.approx(1.0)


def test_pedal_cc64_edge_cases_pedal_free_none_f1_int64_overflow_and_length_checks():
    # 1. Pedal-free piece (both true and predicted pedal all-False) -> pedal P/R/F1 are None (not 0.0!)
    dry_cc64 = np.zeros((25,), dtype=np.int32)
    dry_pred = np.full((25,), 0.05, dtype=np.float32)
    d_dry = metrics_mod.compute_pedal_cc64_diagnostics(dry_cc64, dry_pred)
    assert d_dry.total_errors == 0
    assert d_dry.pedal_frame_precision is None
    assert d_dry.pedal_frame_recall is None
    assert d_dry.pedal_frame_f1 is None
    assert "Pedal Frame F1: N/A" in d_dry.format_summary()

    # Aggregating dry piece with pedaled piece (F1=1.0) does NOT dilute macro Pedal F1 to 0.5!
    bin_mask = np.array([False, False, True, True, True, False], dtype=bool)
    pred_perfect = np.array([0.1, 0.2, 0.8, 0.9, 0.7, 0.1], dtype=np.float32)
    d_ped = metrics_mod.compute_pedal_cc64_diagnostics(bin_mask, pred_perfect)
    assert d_ped.cc64_source == "intervals"
    assert d_ped.pedal_frame_f1 == pytest.approx(1.0)

    agg_ped = metrics_mod.aggregate_pedal_cc64_diagnostics([d_dry, d_ped])
    assert agg_ped.cc64_source == "mixed"
    assert agg_ped.macro["pieces_with_defined_pedal_f1"] == 1
    assert agg_ped.macro["pedal_frame_f1"] == pytest.approx(1.0)

    # 2. Empty 0-frame arrays
    d_empty = metrics_mod.compute_pedal_cc64_diagnostics(
        np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32)
    )
    assert d_empty.total_frames == 0
    assert d_empty.pedal_frame_f1 is None

    # 3. int64 values that would wrap into [0, 127] under int32 truncation MUST raise ValueError!
    for bad_int64 in (np.array([2**32 + 5], dtype=np.int64), np.array([-(2**32) + 10], dtype=np.int64)):
        with pytest.raises(ValueError, match="0, 127"):
            metrics_mod.compute_pedal_cc64_diagnostics(bad_int64, np.array([True]))

    # 4. Unequal frame lengths rejected by default
    with pytest.raises(ValueError, match="length"):
        metrics_mod.compute_pedal_cc64_diagnostics(np.zeros((10,), dtype=np.int32), np.zeros((9,), dtype=bool))

    # 5. Malformed packed widths (e.g. 356, 444, 530) rejected centrally
    for bad_w in (100, 356, 444, 530, 532):
        bad_mat = np.zeros((10, bad_w), dtype=np.float32)
        with pytest.raises(ValueError, match="width"):
            metrics_mod.compute_pedal_cc64_diagnostics(np.zeros((10,), dtype=np.int32), bad_mat)
        with pytest.raises(ValueError, match="width"):
            metrics_mod.score_stitched_probs(
                bad_mat, 0.02, metrics_mod.NoteList.empty(), decode_config=DecodeConfig()
            )


# ==============================================================================
# Part 2.1 — Issue #99: 4-Row Onset+Offset F1 Oracle Table
# ==============================================================================


def _build_repedal_oracle_fixture() -> tuple[
    np.ndarray, np.ndarray, list[LabelPedalEvent], metrics_mod.NoteList, float
]:
    dpf = 0.02
    num_frames = 120
    probs = np.zeros((num_frames, PACKED_HEAD_WITH_KEY_RELEASE_DIM), dtype=np.float32)

    c4, e4 = 39, 43
    probs[10, ONSET_OFFSET + c4] = 0.95
    probs[10:95, VELOCITY_OFFSET + c4] = 0.70
    probs[52, ONSET_OFFSET + e4] = 0.95
    probs[52:95, VELOCITY_OFFSET + e4] = 0.75

    # Main acoustic heads: C4 erroneously rings across merged re-pedal until frame 95
    probs[10:95, FRAME_OFFSET + c4] = 0.92
    probs[95, OFFSET_OFFSET + c4] = 0.90
    probs[52:95, FRAME_OFFSET + e4] = 0.92
    probs[95, OFFSET_OFFSET + e4] = 0.90

    # Predicted pedal: merges [8..48) and [51..95) into one continuous hold [8..95)
    probs[8, PEDAL_OFFSET] = 0.92
    probs[95, PEDAL_OFFSET + 1] = 0.92
    probs[8:95, PEDAL_OFFSET + 2] = 0.88

    # Auxiliary finger-release heads: accurate raw key-up at frame 25 (C4) and frame 68 (E4)
    probs[10:25, PACKED_KEY_FRAME_OFFSET + c4] = 0.88
    probs[25, PACKED_KEY_OFFSET_OFFSET + c4] = 0.24
    probs[52:68, PACKED_KEY_FRAME_OFFSET + e4] = 0.88
    probs[68, PACKED_KEY_OFFSET_OFFSET + e4] = 0.24

    cc64 = np.zeros((num_frames,), dtype=np.int32)
    cc64[8:48] = 127
    cc64[48:51] = 0
    cc64[51:95] = 127
    pedal_events = [
        LabelPedalEvent(onset_sec=0.16, offset_sec=0.96, value=1.0),
        LabelPedalEvent(onset_sec=1.02, offset_sec=1.90, value=1.0),
    ]

    ref_notes = metrics_mod.NoteList.from_midi_notes(
        intervals=[[0.20, 0.96], [1.04, 1.90]],
        midi_pitches=[60, 64],
        velocities=[89.0, 95.0],
    )
    return probs, cc64, pedal_events, ref_notes, dpf


def test_four_row_offset_oracle_same_tick_repedal_legato_subframe_and_subset_aggregation():
    probs_531, cc64, pedal_events, ref_notes, dpf = _build_repedal_oracle_fixture()
    probs_531.flags.writeable = False
    cc64.flags.writeable = False

    cfg = DecodeConfig()
    decoders_to_test = ["python"]
    import modelutil

    if hasattr(modelutil, "decode_factored_events_rust"):
        decoders_to_test.append("rust")

    for backend in decoders_to_test:
        std_metrics = metrics_mod.score_stitched_probs(
            probs_531,
            dpf,
            ref_notes,
            decode_config=cfg,
            decoder=backend,
            include_velocity=True,
        )
        oracle = metrics_mod.compute_offset_oracle_diagnostics(
            probs_531,
            dpf,
            ref_notes,
            cc64,
            true_pedal_events=pedal_events,
            decode_config=cfg,
            decoder=backend,
            include_velocity=True,
        )
        assert oracle.has_all_four_rows is True
        r1 = oracle.rows["main_pred_pedal"]
        r2 = oracle.rows["main_true_pedal"]
        r3 = oracle.rows["key_release_pred_pedal"]
        r4 = oracle.rows["key_release_true_pedal"]
        assert r1 and r2 and r3 and r4
        assert r1.metrics.to_dict() == std_metrics.to_dict()
        assert r1.onset_offset_f1 == pytest.approx(0.5)
        assert r4.onset_offset_f1 == pytest.approx(1.0)
        assert r4.delta_onset_offset_f1 == pytest.approx(0.5)

    # High #3A: Same-tick 0->100 re-pedal lift at t=0.96s (zero frames of CC64<64 on 20ms grid!)
    cc64_no_gap = np.zeros((120,), dtype=np.int32)
    cc64_no_gap[8:48] = 127
    cc64_no_gap[48:95] = 100  # frame grid is >=64 continuously!
    same_tick_pedals = [
        LabelPedalEvent(onset_sec=0.16, offset_sec=0.96, value=1.0),
        LabelPedalEvent(onset_sec=0.96, offset_sec=1.90, value=100.0 / 127.0),
    ]
    oracle_same_tick = metrics_mod.compute_offset_oracle_diagnostics(
        probs_531,
        dpf,
        ref_notes,
        cc64_no_gap,
        true_pedal_events=same_tick_pedals,
        decode_config=cfg,
    )
    assert oracle_same_tick.rows["key_release_true_pedal"].onset_offset_f1 == pytest.approx(1.0)

    # High #3B: Legato syncopated pedal — note starts at frame 24 (0.48s) BEFORE pedal-down at 0.50s,
    # and finger releases within < 1 frame after pedal-down (~0.51s, inside REPEDAL_GUARD_FRAMES=1.0!).
    probs_legato = np.zeros((100, PACKED_HEAD_WITH_KEY_RELEASE_DIM), dtype=np.float32)
    k = 39
    probs_legato[24, ONSET_OFFSET + k] = 0.95
    probs_legato[24:26, VELOCITY_OFFSET + k] = 0.75
    # Main head missed sustain (stopped at 0.52s)
    probs_legato[24:26, FRAME_OFFSET + k] = 0.90
    probs_legato[26, OFFSET_OFFSET + k] = 0.90
    # Key-release head: finger held 24..25, asymmetric offset peak at frame 25..26 -> ~25.3f = 0.506s (< 25 + 1.0f!)
    probs_legato[24:25, PACKED_KEY_FRAME_OFFSET + k] = 0.90
    probs_legato[25, PACKED_KEY_OFFSET_OFFSET + k] = 0.40
    probs_legato[26, PACKED_KEY_OFFSET_OFFSET + k] = 0.25
    # Predicted pedal also down at frame 25..80 (so Row 3 triggers REPEDAL_GUARD_FRAMES and FAILS to extend!)
    probs_legato[25, PEDAL_OFFSET] = 0.95
    probs_legato[80, PEDAL_OFFSET + 1] = 0.95
    probs_legato[25:80, PEDAL_OFFSET + 2] = 0.90

    legato_pedals = [LabelPedalEvent(onset_sec=0.50, offset_sec=1.60, value=1.0)]
    ref_legato = metrics_mod.NoteList.from_midi_notes([[0.48, 1.60]], [60])
    oracle_legato = metrics_mod.compute_offset_oracle_diagnostics(
        probs_legato,
        0.02,
        ref_legato,
        true_pedal_events=legato_pedals,
        decode_config=cfg,
    )
    # Row 3 (predicted-pedal heuristic with REPEDAL_GUARD_FRAMES=1.0) blocks extension -> 0.0 OO F1,
    # while Row 4 (exact labels.sustain_extend_notes) extends cleanly to 1.60s -> 1.0 OO F1!
    assert oracle_legato.rows["key_release_pred_pedal"].onset_offset_f1 == pytest.approx(0.0)
    assert oracle_legato.rows["key_release_true_pedal"].onset_offset_f1 == pytest.approx(1.0)

    # Medium #9: Mixed 5-head (OO=1.0) + 7-head (Row1 OO=0.5, Row4 OO=1.0) aggregation:
    # - has_all_four_rows MUST be False (only 1/2 pieces have rows 3-4)
    # - Row 4 delta MUST be +0.50 against the covered 7-head piece's Row 1 (0.50), NOT +0.25 against overall 0.75!
    probs_5h_perfect = np.zeros((60, PACKED_HEAD_DIM), dtype=np.float32)
    probs_5h_perfect[10, ONSET_OFFSET + k] = 0.95
    probs_5h_perfect[10:30, FRAME_OFFSET + k] = 0.90
    probs_5h_perfect[30, OFFSET_OFFSET + k] = 0.90
    oracle_5h = metrics_mod.compute_offset_oracle_diagnostics(
        probs_5h_perfect,
        0.02,
        metrics_mod.NoteList.from_midi_notes([[0.20, 0.60]], [60]),
        np.zeros((60,), dtype=np.int32),
        true_pedal_events=[],
    )
    assert oracle_5h.has_all_four_rows is False

    agg_mixed = metrics_mod.aggregate_offset_oracle_diagnostics([oracle, oracle_5h])
    assert agg_mixed.has_all_four_rows is False
    assert agg_mixed.macro_rows["main_pred_pedal"]["piece_coverage"] == pytest.approx(1.0)
    assert agg_mixed.macro_rows["main_pred_pedal"]["onset_offset_f1"] == pytest.approx(0.75)
    assert agg_mixed.macro_rows["key_release_true_pedal"]["num_pieces"] == 1
    assert agg_mixed.macro_rows["key_release_true_pedal"]["piece_coverage"] == pytest.approx(0.5)
    assert agg_mixed.macro_rows["key_release_true_pedal"]["onset_offset_f1"] == pytest.approx(1.0)
    assert agg_mixed.macro_rows["key_release_true_pedal"]["delta_onset_offset_f1"] == pytest.approx(
        0.5
    )

    # High #2: Direct oracle call with pedal_extend_threshold=None raises ValueError;
    # score_stitched_probs_with_diagnostics skips oracle when apply_sustain=False or pedal_extend_threshold=None!
    with pytest.raises(ValueError, match="pedal_extend_threshold"):
        metrics_mod.compute_offset_oracle_diagnostics(
            probs_531,
            dpf,
            ref_notes,
            cc64,
            decode_config=DecodeConfig(pedal_extend_threshold=None),
        )
    with pytest.raises(ValueError, match="length"):
        metrics_mod.compute_offset_oracle_diagnostics(
            probs_531, dpf, ref_notes, np.zeros((10,), dtype=np.int32)
        )

    _m_nosus, d_nosus = metrics_mod.score_stitched_probs_with_diagnostics(
        probs_531,
        dpf,
        ref_notes,
        cc64_frames=cc64,
        true_pedal_events=pedal_events,
        apply_sustain=False,
        decode_config=cfg,
    )
    assert d_nosus.pedal_cc64 is not None
    assert d_nosus.offset_oracle is None

    _m_noext, d_noext = metrics_mod.score_stitched_probs_with_diagnostics(
        probs_531,
        dpf,
        ref_notes,
        cc64_frames=cc64,
        true_pedal_events=pedal_events,
        apply_sustain=True,
        decode_config=DecodeConfig(pedal_extend_threshold=None),
    )
    assert d_noext.pedal_cc64 is not None
    assert d_noext.offset_oracle is None


# ==============================================================================
# Part 2.2 — Issue #98: Masked Soft-Note Onset Recall Diagnostics
# ==============================================================================


def test_masked_soft_note_0_19_bin_csv_quantization_boundaries_and_overtones(tmp_path: Path):
    # 1. Verify 6-decimal CSV normalized velocities through load_notes_from_csv:
    #    - 12 / 127 = 0.094488 -> 11.999976 -> rint -> 12 ("0-19" bin, masked by 57 -> 0.448819!)
    #    - 30 / 127 = 0.236220 -> 29.999940 -> rint -> 30 ("30-39" bin, masked by 85 -> 0.669291 = 84.999957 -> 85!)
    #    - 59 / 127 = 0.464567 -> 59.000009 -> rint -> 59 ("50-59" bin, masked by 104 -> 0.818898!)
    #    - 60 / 127 = 0.472441 -> 60.000007 -> rint -> 60 (NOT soft, excluded!)
    csv_path = tmp_path / "quant_6dec.csv"
    csv_path.write_text(
        "time,duration,key,velocity\n"
        "0.200,0.500,48,0.448819\n"  # vel 57
        "0.210,0.500,60,0.094488\n"  # vel 12 -> 0-19, +45=57 -> masked! (+12 overtone!)
        "1.000,0.500,48,0.669291\n"  # vel 85 (84.999957 before rint!)
        "1.050,0.500,67,0.236220\n"  # vel 30 (29.999940 before rint -> 30-39, +55>=45 -> masked, +19 overtone!)
        "3.000,0.500,36,0.818898\n"  # vel 104
        "3.100,0.500,60,0.464567\n"  # vel 59 (+100ms exact, +45=104 -> 50-59 masked, +24 overtone!)
        "3.010,0.500,64,0.472441\n", # vel 60 (excluded!)
        encoding="utf-8",
    )
    csv_ref = metrics_mod.load_notes_from_csv(csv_path, include_velocity=True)
    csv_est = metrics_mod.NoteList.from_midi_notes(
        [[0.200, 0.700], [1.000, 1.500], [1.050, 1.550], [3.000, 3.500], [3.010, 3.510]],
        [48, 48, 67, 36, 64],
    )
    d_csv = metrics_mod.compute_masked_soft_note_diagnostics(csv_ref, csv_est)
    assert d_csv.masked_soft_note_count == 3  # vel 12 (missed), vel 30 (hit), vel 59 (missed)
    assert d_csv.masked_soft_matched_count == 1
    assert d_csv.velocity_context_breakdown["0-19"]["within_100ms"].total == 1
    assert d_csv.velocity_context_breakdown["20-29"]["within_100ms"].total == 0
    assert d_csv.velocity_context_breakdown["30-39"]["within_100ms"].total == 1
    assert d_csv.velocity_context_breakdown["50-59"]["within_100ms"].total == 1
    # Invariant: within_100ms column across all 5 bins sums to masked_soft_note_count!
    assert (
        sum(
            d_csv.velocity_context_breakdown[b]["within_100ms"].total
            for b in metrics_mod.SOFT_VELOCITY_BIN_NAMES
        )
        == d_csv.masked_soft_note_count
    )
    assert d_csv.overtone_masked_note_count == 3

    # 2. Full boundary & overtone partial matrix (+12, +19, +24, +28, +31; release boundary offset_j==onset_i)
    ref = metrics_mod.NoteList.from_midi_notes(
        intervals=[
            [1.000, 3.000],    # 0: loud C3 (48), vel=100
            [1.100, 1.600],    # 1: soft C4 (60), vel=25 (masked, +12 overtone) -> MISSED
            [1.1001, 1.600],   # 2: soft G4 (67), vel=35 (0.1-2.5s, +19 overtone) -> HIT (+50.0ms exact)
            [3.500, 4.000],    # 3: soft E5 (76), vel=45 (2.500s exact -> 0.1-2.5s, C3 ended) -> HIT
            [10.000, 10.500],  # 4: soft C4 (60), vel=59 (+44 neighbor -> none_within_2.5s) -> MISSED
            [10.000, 11.000],  # 5: med-loud C2 (36), vel=103 (+44 vs 59) -> HIT
            [20.000, 20.500],  # 6: soft G5 (79), vel=55 (masked by #7/+45, +31 overtone) -> HIT
            [20.000, 21.000],  # 7: loud C3 (48), vel=100 -> HIT
            [20.010, 20.500],  # 8: vel=60 D5 (74) (NOT soft!) -> MISSED
            [20.000, 20.500],  # 9: loud A1 (33), vel=110 -> HIT
            [21.000, 21.500],  # 10: soft C5 (72=48+24), vel=40 at exact release 21.000s -> HIT (not overtone!)
        ],
        midi_pitches=[48, 60, 67, 76, 60, 36, 79, 48, 74, 33, 72],
        velocities=[100, 25, 35, 45, 59, 103, 55, 100, 60, 110, 40],
    )
    est = metrics_mod.NoteList.from_midi_notes(
        intervals=[
            [1.000, 3.000],
            [1.151, 1.600],
            [1.1501, 1.600],
            [3.500, 4.000],
            [10.000, 10.500],
            [10.000, 11.000],
            [20.000, 20.500],
            [20.000, 21.000],
            [20.000, 20.500],
            [21.000, 21.500],
        ],
        midi_pitches=[48, 60, 67, 76, 61, 36, 79, 48, 33, 72],
    )
    std = metrics_mod.evaluate_notes(ref, est)
    diag = metrics_mod.compute_masked_soft_note_diagnostics(ref, est)
    assert diag.onset_precision == pytest.approx(std.note_onset_precision)
    assert diag.onset_recall == pytest.approx(std.note_onset_recall)
    assert diag.onset_f1 == pytest.approx(std.note_onset_f1)
    assert diag.masked_soft_note_count == 2
    assert diag.masked_soft_recall == pytest.approx(0.5)
    assert diag.overtone_masked_note_count == 3
    assert diag.overtone_masked_recall == pytest.approx(2.0 / 3.0)


def test_masked_soft_note_edge_cases_and_multipiece_aggregation():
    d_empty = metrics_mod.compute_masked_soft_note_diagnostics(
        metrics_mod.NoteList.empty(with_velocity=True),
        metrics_mod.NoteList.empty(),
    )
    assert d_empty.total_ref_notes == 0 and d_empty.masked_soft_recall is None

    with pytest.raises(ValueError, match="velocities"):
        metrics_mod.compute_masked_soft_note_diagnostics(
            metrics_mod.NoteList.from_midi_notes([[0.0, 0.5]], [60]),
            metrics_mod.NoteList.empty(),
        )

    ref_a = metrics_mod.NoteList.from_midi_notes([[0.0, 0.5], [1.0, 1.5]], [60, 64], [75.0, 80.0])
    d_a = metrics_mod.compute_masked_soft_note_diagnostics(ref_a, ref_a)
    ref_b = metrics_mod.NoteList.from_midi_notes([[0.5, 1.0], [0.52, 1.0]], [48, 60], [100.0, 40.0])
    d_b = metrics_mod.compute_masked_soft_note_diagnostics(ref_b, ref_b)
    ref_c = metrics_mod.NoteList.from_midi_notes(
        [[0.5, 1.5], [0.51, 1.0], [0.52, 1.0], [0.53, 1.0]],
        [36, 60, 64, 67],
        [105.0, 30.0, 35.0, 40.0],
    )
    est_c = metrics_mod.NoteList.from_midi_notes([[0.5, 1.5], [0.51, 1.0]], [36, 60])
    d_c = metrics_mod.compute_masked_soft_note_diagnostics(ref_c, est_c)

    agg = metrics_mod.aggregate_masked_soft_note_diagnostics([d_a, d_b, d_c])
    assert agg.micro.masked_soft_note_count == 4
    assert agg.micro.masked_soft_recall == pytest.approx(0.5)
    assert agg.macro["pieces_with_masked_soft_notes"] == 2
    assert agg.macro["masked_soft_recall"] == pytest.approx((1.0 + 1.0 / 3.0) / 2.0)


# ==============================================================================
# Part 3 — evaluate.py End-to-End Integration (--diagnostics & Worker Pools)
# ==============================================================================


def _save_tiny_7head_checkpoint(ckpt_dir: Path) -> None:
    cfg = {
        **model_config,
        "stem": "dft-harmonic",
        "backbone": "dual-axis",
        "sample_rate": 16000,
        "dft_hop_length": 320,
        "dft_n_fft": 64,
        "dft_short_n_fft": 32,
        "dft_backbone_channels": [4, 8],
        "dual_axis_dim": 16,
        "dual_axis_heads": 2,
        "num_dual_axis_layers": 1,
        "dual_axis_dropout_rate": 0.0,
        "sdd_rate": 0.0,
        "finger_release_head": True,
    }

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    ens, st = make_ens(jnp.stack([jax.random.PRNGKey(7)]))
    params = eqx.filter(ens, eqx.is_inexact_array)
    ema_params = init_ema_params(ens)
    mgr = ocp.CheckpointManager(
        ckpt_dir,
        item_names=("params", "state", "ema_params", "ema_state"),
        metadata=get_model_metadata(cfg),
    )
    save_args = {
        "params": ocp.args.StandardSave(params),
        "ema_params": ocp.args.StandardSave(ema_params),
        "ema_state": ocp.args.JsonSave({"ema_step": [1]}),
    }
    if jax.tree.leaves(st):
        save_args["state"] = ocp.args.StandardSave(st)
    mgr.save(1, args=ocp.args.Composite(**save_args))
    mgr.wait_until_finished()
    mgr.close()


def _write_maestro_fixture_with_half_pedal_and_masked_notes(root: Path) -> Path:
    sr = 16000
    year_dir = root / "2018"
    year_dir.mkdir(parents=True)
    rows = []
    for idx in range(2):
        dur_s = 1.6  # 80 frames per piece @ 50 fps
        t = np.arange(int(sr * dur_s), dtype=np.float32) / float(sr)
        sig = (0.25 * np.sin(2.0 * np.pi * (261.63 + 30.0 * idx) * t)).astype(np.float32)
        wav_rel = f"2018/p_{idx}.wav"
        mid_rel = f"2018/p_{idx}.midi"
        sf.write(str(root / wav_rel), np.stack([sig, sig], axis=1), sr, subtype="PCM_16")

        mid = mido.MidiFile(ticks_per_beat=480)
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        tr.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))  # 960 ticks/sec
        # CC64=52 at tick 96 (0.10s = frame 5), CC64=74 at tick 192 (0.20s = frame 10),
        # notes release at ticks 442 & 682, CC64=0 at tick 682 + 278 = 960 (1.00s = frame 50)
        tr.append(mido.Message("control_change", control=SUSTAIN_PEDAL_CC, value=52, time=96))
        tr.append(mido.Message("control_change", control=SUSTAIN_PEDAL_CC, value=74, time=96))
        tr.append(mido.Message("note_on", note=48, velocity=105, time=0))
        tr.append(mido.Message("note_on", note=60, velocity=40, time=10))
        tr.append(mido.Message("note_off", note=60, velocity=0, time=240))
        tr.append(mido.Message("note_off", note=48, velocity=0, time=240))
        tr.append(mido.Message("control_change", control=SUSTAIN_PEDAL_CC, value=0, time=278))
        mid.save(str(root / mid_rel))

        rows.append(
            {
                "canonical_composer": "Fixture",
                "canonical_title": f"Diag Piece {idx}",
                "split": "test",
                "year": "2018",
                "midi_filename": mid_rel,
                "audio_filename": wav_rel,
                "duration": str(dur_s),
            }
        )
    with (root / "maestro-v3.0.0.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return root


def test_evaluate_cli_diagnostics_flag_no_sustain_no_pedal_extend_and_worker_parity(
    tmp_path: Path, capsys
):
    ckpt_dir = tmp_path / "ckpt_7h"
    _save_tiny_7head_checkpoint(ckpt_dir)
    maestro_dir = _write_maestro_fixture_with_half_pedal_and_masked_notes(tmp_path / "maestro")

    json_default = tmp_path / "default.json"
    json_diag_w0 = tmp_path / "diag_w0.json"
    json_diag_w2 = tmp_path / "diag_w2.json"
    json_nosus = tmp_path / "diag_nosus.json"
    json_noext = tmp_path / "diag_noext.json"

    # 1. Default evaluate.py (without --diagnostics): unchanged JSON schema
    evaluate_mod.main(
        [
            str(maestro_dir),
            "--checkpoint",
            str(ckpt_dir),
            "--eval-workers",
            "0",
            "--no-progress",
            "--jax-cache-dir",
            "",
            "--json-out",
            str(json_default),
        ]
    )
    capsys.readouterr()
    payload_def = json.loads(json_default.read_text(encoding="utf-8"))
    assert "diagnostics" not in payload_def

    # 2. evaluate.py --diagnostics with --eval-workers 0 AND --eval-workers 2
    evaluate_mod.main(
        [
            str(maestro_dir),
            "--checkpoint",
            str(ckpt_dir),
            "--eval-workers",
            "0",
            "--no-progress",
            "--jax-cache-dir",
            "",
            "--diagnostics",
            "--json-out",
            str(json_diag_w0),
        ]
    )
    stdout_w0 = capsys.readouterr().out
    assert "Issue #98 Masked Soft-Note Onset Recall Diagnostics" in stdout_w0
    assert "Issue #99 Pedal CC64 Diagnostics" in stdout_w0
    assert "Issue #99 4-Row Onset+Offset F1 Oracle Table" in stdout_w0

    evaluate_mod.main(
        [
            str(maestro_dir),
            "--checkpoint",
            str(ckpt_dir),
            "--eval-workers",
            "2",
            "--no-progress",
            "--jax-cache-dir",
            "",
            "--diagnostics",
            "--json-out",
            str(json_diag_w2),
        ]
    )
    capsys.readouterr()

    p_w0 = json.loads(json_diag_w0.read_text(encoding="utf-8"))
    p_w2 = json.loads(json_diag_w2.read_text(encoding="utf-8"))

    assert p_w0["summary"] == payload_def["summary"] == p_w2["summary"]
    assert p_w0["per_sample"] == payload_def["per_sample"] == p_w2["per_sample"]
    assert p_w0["diagnostics"] == p_w2["diagnostics"]

    diag_json = p_w0["diagnostics"]
    assert diag_json["pedal_cc64"]["cc64_source"] == "continuous"
    # Exact frame counts across 2 pieces x 80 frames = 160 frames:
    # per piece: [0..5)=5f@0, [5..10)=5f@52 (44-63), [10..50)=40f@74 (64-83), [50..80)=30f@0 -> 35f@0
    buckets = diag_json["pedal_cc64"]["micro"]["buckets"]
    assert buckets["0"]["frames"] == 70
    assert buckets["44-63"]["frames"] == 10
    assert buckets["64-83"]["frames"] == 80
    assert buckets["44-83"]["frames"] == 90

    oracle_json = diag_json["offset_oracle"]
    assert oracle_json["has_all_four_rows"] is True
    assert oracle_json["macro_rows"]["main_pred_pedal"]["onset_offset_f1"] == pytest.approx(
        p_w0["summary"]["note_onset_offset_f1"]
    )

    # 3. High #2: --no-apply-sustain AND --no-pedal-extend skip the 4-row sustain oracle cleanly
    for flag, out_path in (("--no-apply-sustain", json_nosus), ("--no-pedal-extend", json_noext)):
        evaluate_mod.main(
            [
                str(maestro_dir),
                "--checkpoint",
                str(ckpt_dir),
                "--eval-workers",
                "0",
                "--no-progress",
                "--jax-cache-dir",
                "",
                flag,
                "--diagnostics",
                "--json-out",
                str(out_path),
            ]
        )
        out_txt = capsys.readouterr().out
        assert "4-Row Onset+Offset F1 Oracle Table: N/A" in out_txt
        rep = json.loads(out_path.read_text(encoding="utf-8"))
        assert rep["diagnostics"]["pedal_cc64"] is not None
        assert rep["diagnostics"]["offset_oracle"] is None

    # 4. SwiftMidiBouncer CSV dataset without and with companion .pedal.csv (cc64_source="intervals")
    bouncer_dir = tmp_path / "bouncer_nop"
    bouncer_dir.mkdir()
    sr = 16000
    wave = np.zeros((sr, 2), dtype=np.float32)
    sf.write(str(bouncer_dir / "clip.wav"), wave, sr)
    (bouncer_dir / "clip.csv").write_text(
        "time,duration,key,velocity\n"
        "0.20,0.50,48,0.85\n"
        "0.22,0.40,60,0.30\n",
        encoding="utf-8",
    )
    _sum_b, _per_b, diag_b = evaluate_mod.evaluate_dataset(
        None,
        None,
        bouncer_dir,
        eval_workers=0,
        predict_fn=lambda m, s, w, wd, overlap=0.5: (
            np.zeros((1, 50, PACKED_HEAD_DIM), dtype=np.float32),
            np.zeros((50, PACKED_HEAD_DIM), dtype=np.float32),
            0.02,
        ),
        return_diagnostics=True,
    )
    assert diag_b.masked_soft_notes.micro.masked_soft_note_count == 1
    assert diag_b.pedal_cc64 is None
    assert diag_b.offset_oracle is None

    (bouncer_dir / "clip.pedal.csv").write_text(
        "time,duration,value\n"
        "0.18,0.60,1.0\n",
        encoding="utf-8",
    )
    probs_531, _cc64, _pe, _ref, _dpf = _build_repedal_oracle_fixture()
    _sum_bp, _per_bp, diag_bp = evaluate_mod.evaluate_dataset(
        None,
        None,
        bouncer_dir,
        eval_workers=0,
        predict_fn=lambda m, s, w, wd, overlap=0.5: (
            probs_531[None, :50, :],
            probs_531[:50, :],
            0.02,
        ),
        return_diagnostics=True,
    )
    assert diag_bp.pedal_cc64 is not None
    assert diag_bp.pedal_cc64.cc64_source == "intervals"
    assert diag_bp.pedal_cc64.micro.buckets["127"].frames == 30
    assert diag_bp.offset_oracle is not None
    assert diag_bp.offset_oracle.has_all_four_rows is True


def test_diagnostics_worker_pool_never_imports_jax_in_spawned_workers(tmp_path: Path):
    """Spawned ProcessPoolExecutor workers running score_stitched_probs_with_diagnostics must stay JAX-free."""
    maestro_dir = _write_maestro_fixture_with_half_pedal_and_masked_notes(tmp_path / "maestro_iso")
    audit_dir = tmp_path / "worker_audit"
    audit_dir.mkdir()
    hook_dir = tmp_path / "hook"
    hook_dir.mkdir()
    (hook_dir / "sitecustomize.py").write_text(
        "import atexit, json, multiprocessing, os, pathlib, sys\n"
        "def _record():\n"
        "    if multiprocessing.current_process().name == 'MainProcess':\n"
        "        return\n"
        "    out_dir = os.environ.get('A2M_DIAG_WORKER_AUDIT')\n"
        "    if not out_dir:\n"
        "        return\n"
        "    p = pathlib.Path(out_dir) / f'worker_{os.getpid()}.json'\n"
        "    p.write_text(json.dumps({\n"
        "        'pid': os.getpid(),\n"
        "        'jax': 'jax' in sys.modules,\n"
        "        'equinox': 'equinox' in sys.modules,\n"
        "        'eval_diagnostics': 'eval_diagnostics' in sys.modules,\n"
        "    }), encoding='utf-8')\n"
        "atexit.register(_record)\n",
        encoding="utf-8",
    )

    caller = tmp_path / "run_diag_workers.py"
    caller.write_text(
        "import pathlib, sys\n"
        "import numpy as np\n"
        "from evaluate import evaluate_maestro_split\n"
        "from labels import PACKED_HEAD_WITH_KEY_RELEASE_DIM\n"
        "def fake_pred(model, state, windows, window_duration, overlap=0.5):\n"
        "    probs = np.zeros((80, PACKED_HEAD_WITH_KEY_RELEASE_DIM), dtype=np.float32)\n"
        "    return probs[None, ...], probs, 0.02\n"
        "if __name__ == '__main__':\n"
        "    s, ps, diag = evaluate_maestro_split(\n"
        "        None, None, pathlib.Path(sys.argv[1]), split='test',\n"
        "        eval_workers=2, predict_fn=fake_pred, return_diagnostics=True,\n"
        "    )\n"
        "    assert len(ps) == 2 and diag.offset_oracle.has_all_four_rows\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["MPLCONFIGDIR"] = str(tmp_path / "mpl")
    env["A2M_DIAG_WORKER_AUDIT"] = str(audit_dir)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{hook_dir}{os.pathsep}{REPO_ROOT}" + (
        f"{os.pathsep}{existing_pp}" if existing_pp else ""
    )

    proc = subprocess.run(
        [sys.executable, str(caller), str(maestro_dir)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"Worker script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    audit_files = sorted(audit_dir.glob("worker_*.json"))
    assert len(audit_files) >= 1
    saw_diag_worker = False
    for af in audit_files:
        info = json.loads(af.read_text(encoding="utf-8"))
        assert info["jax"] is False, f"Worker {info['pid']} imported jax!"
        assert info["equinox"] is False, f"Worker {info['pid']} imported equinox!"
        if info["eval_diagnostics"]:
            saw_diag_worker = True
    assert saw_diag_worker, "Expected at least one scoring worker to import eval_diagnostics"
