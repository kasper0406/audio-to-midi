"""Comprehensive unit & audit tests for the v0.5.0 4-arm WSD scaling experiment branch."""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import mido
import numpy as np
import optax
import orbax.checkpoint as ocp
import pytest

from export import COREML_FINGER_RELEASE_OUTPUT_NAMES, export_model_to_stablehlo
from grain_loader import TransformSettings, create_dataset_loader
from infer import (
    change_fp_precision,
    get_model_attention_size,
    load_newest_checkpoint,
    resolve_checkpoint_model_config,
)
from labels import (
    FRAME_SLICE,
    KEY_FRAME_SLICE,
    KEY_OFFSET_SLICE,
    NUM_PIANO_KEYS,
    OFFSET_SLICE,
    PACKED_HEAD_DIM,
    PACKED_TARGET_DIM,
    PACKED_TARGET_WITH_KEY_RELEASE_DIM,
    PEDAL_MASK_INDEX,
)
from losses import (
    LossOptions,
    compute_factored_loss_breakdown,
    validate_loss_options,
)
from maestro_dataset import (
    create_maestro_dataset_loader,
    create_mixed_dataset_loader,
    parse_midi_file,
)
from model import (
    OutputSequenceGenerator,
    TranscriptionHeads,
    count_model_parameters,
    estimate_model_macs,
    get_model_metadata,
    model_config,
    validate_model_config,
)
from rope import precompute_frequencies
import train as train_mod


SCALING_ARMS = {
    "A": dict(dual_axis_dim=128, dual_axis_heads=4, num_dual_axis_layers=6, dual_axis_ffn_expansion=2.0),
    "B": dict(dual_axis_dim=128, dual_axis_heads=4, num_dual_axis_layers=8, dual_axis_ffn_expansion=2.0),
    "C": dict(dual_axis_dim=128, dual_axis_heads=4, num_dual_axis_layers=6, dual_axis_ffn_expansion=4.0),
    "D": dict(dual_axis_dim=256, dual_axis_heads=4, num_dual_axis_layers=4, dual_axis_ffn_expansion=2.0),
}


def _arm_config(arm_name: str, *, finger_release_head: bool = True) -> dict:
    cfg = dict(model_config)
    cfg.update(
        stem="dft-harmonic",
        backbone="dual-axis",
        sample_rate=16_000,
        stem_mono=False,
        finger_release_head=finger_release_head,
        **SCALING_ARMS[arm_name],
    )
    return cfg


def _small_dual_axis_config(**overrides) -> dict:
    cfg = dict(model_config)
    cfg.update(
        stem="dft-harmonic",
        backbone="dual-axis",
        sample_rate=16_000,
        dft_backbone_channels=[16, 24, 32],
        dual_axis_dim=32,
        dual_axis_heads=2,
        num_dual_axis_layers=2,
        dual_axis_ffn_expansion=2.0,
        dual_axis_dropout_rate=0.0,
        sdd_rate=0.0,
        finger_release_head=True,
    )
    cfg.update(overrides)
    return cfg


def _write_pcm16_wav(path: Path, sr: int, stereo_or_mono: np.ndarray) -> None:
    arr = np.asarray(stereo_or_mono, dtype=np.float32)
    if arr.ndim == 1:
        num_ch = 1
        interleaved = arr
    else:
        assert arr.ndim == 2 and arr.shape[0] == 2
        num_ch = 2
        interleaved = arr.T.reshape(-1)
    pcm = np.clip(np.round(interleaved * 32767.0), -32768, 32767).astype("<i2").tobytes()
    data_size = len(pcm)
    block_align = num_ch * 2
    byte_rate = sr * block_align
    header = (
        b"RIFF"
        + struct.pack("<I", 36 + data_size)
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, num_ch, sr, byte_rate, block_align, 16)
        + b"data"
        + struct.pack("<I", data_size)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + pcm)


def _create_synthetic_bouncer_dir(root: Path, *, num_clips: int = 4, sr: int = 16_000) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    n = int(5.0 * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    for idx in range(num_clips):
        freq = 220.0 * (2.0 ** (idx / 12.0))
        left = 0.25 * np.sin(2.0 * np.pi * freq * t)
        right = 0.20 * np.sin(2.0 * np.pi * (freq * 1.002) * t + 0.3)
        _write_pcm16_wav(root / f"clip_{idx:02d}.wav", sr, np.stack([left, right], axis=0))
        midi_key = 60 + idx
        (root / f"clip_{idx:02d}.csv").write_text(
            f"time,duration,key,velocity\n0.200,0.400,{midi_key},0.80\n",
            encoding="utf-8",
        )
        # Give even clips a sustain pedal extending the note from 0.6s to 2.0s; odd clips have no pedal CSV
        if idx % 2 == 0:
            (root / f"clip_{idx:02d}.pedal.csv").write_text(
                "time,duration,value\n0.100,1.900,1.0\n",
                encoding="utf-8",
            )
    return root


def _create_synthetic_maestro_dir(root: Path, *, num_pieces: int = 2, sr: int = 16_000) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    n = int(10.0 * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    rows = ["canonical_composer,canonical_title,split,year,midi_filename,audio_filename,duration"]
    for idx in range(num_pieces):
        freq = 261.63 * (2.0 ** (idx / 12.0))
        left = 0.25 * np.sin(2.0 * np.pi * freq * t)
        right = 0.22 * np.sin(2.0 * np.pi * (freq * 1.001) * t + 0.2)
        wav_rel = f"2018/piece_{idx}.wav"
        mid_rel = f"2018/piece_{idx}.midi"
        _write_pcm16_wav(root / wav_rel, sr, np.stack([left, right], axis=0))

        mid = mido.MidiFile(ticks_per_beat=480)
        track = mido.MidiTrack()
        mid.tracks.append(track)
        track.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))  # 960 ticks/sec
        # Pedal down at 0.1s (96 ticks), note on at 0.2s (+96), note off at 0.6s (+384), pedal up at 2.0s (+1344)
        track.append(mido.Message("control_change", control=64, value=127, time=96))
        track.append(mido.Message("note_on", note=60 + idx, velocity=96, time=96))
        track.append(mido.Message("note_off", note=60 + idx, velocity=0, time=384))
        track.append(mido.Message("control_change", control=64, value=0, time=1344))
        # Second note in window 2 (5.5s..6.0s) without pedal
        track.append(mido.Message("note_on", note=64 + idx, velocity=80, time=3360))
        track.append(mido.Message("note_off", note=64 + idx, velocity=0, time=480))
        (root / mid_rel).parent.mkdir(parents=True, exist_ok=True)
        mid.save(str(root / mid_rel))
        rows.append(f"Composer,Piece {idx},train,2018,{mid_rel},{wav_rel},10.0")
    (root / "maestro-v3.0.0.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root


def _create_synthetic_distractor_and_farfield(root: Path, sr: int = 16_000) -> tuple[Path, Path]:
    rng = np.random.default_rng(1234)
    n = int(6.0 * sr)

    dist_dir = root / "distractors"
    dist_wav = dist_dir / "train" / "chatter.wav"
    _write_pcm16_wav(dist_wav, sr, 0.25 * rng.normal(size=n).astype(np.float32))
    (dist_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "category_weights": {"chatter": 1.0},
                "entries": [
                    {
                        "path": "train/chatter.wav",
                        "split": "train",
                        "category": "chatter",
                        "mode": "continuous",
                        "snr_db_range": [0.0, 12.0],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    ff_dir = root / "farfield"
    ff_wav = ff_dir / "ambient" / "train" / "hall.wav"
    _write_pcm16_wav(ff_wav, sr, 0.25 * rng.normal(size=n).astype(np.float32))
    (ff_dir / "ambient" / "manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "category_weights": {"hall": 1.0},
                "entries": [
                    {
                        "path": "train/hall.wav",
                        "split": "train",
                        "category": "hall",
                        "mode": "continuous",
                        "snr_db_range": [0.0, 12.0],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return dist_dir, ff_dir


# ---------------------------------------------------------------------------
# 1. All 4 scaling arms (A-D): params, MACs, forward & gradient finiteness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", ["A", "B", "C", "D"])
def test_scaling_arms_params_macs_forward_and_grad_finite(arm: str):
    cfg = _arm_config(arm, finger_release_head=True)
    validate_model_config(cfg)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(0))

    counts = count_model_parameters(model)
    macs = estimate_model_macs(model, num_samples=80_000)
    assert counts["trainable_total"] > 1_000_000
    assert macs["total_macs"] > 0
    assert model.decoder.key_frame_head is not None
    assert model.decoder.key_offset_head is not None

    # Short 1-second (50-frame) forward + backward gradient finiteness check on CPU
    audio = jax.random.normal(jax.random.PRNGKey(1), (2, 16_000), dtype=jnp.float32) * 0.2
    rope = precompute_frequencies(get_model_attention_size(model), 64)
    targets = jnp.zeros((50, PACKED_TARGET_WITH_KEY_RELEASE_DIM), dtype=jnp.float32)
    targets = targets.at[10:20, FRAME_SLICE].set(1.0)
    targets = targets.at[10:15, KEY_FRAME_SLICE].set(1.0)
    targets = targets.at[15, KEY_OFFSET_SLICE].set(1.0)
    targets = targets.at[:, PEDAL_MASK_INDEX].set(1.0)

    def loss_fn(m):
        (logits, probs), _ = m(audio, state, rope, enable_dropout=False, attention_implementation="xla")
        assert logits.to_packed().shape == (50, PACKED_HEAD_DIM)
        assert logits.to_packed_with_key_release().shape == (50, PACKED_HEAD_DIM + 2 * NUM_PIANO_KEYS)
        assert probs.key_frame.shape == (50, NUM_PIANO_KEYS)
        assert probs.key_offset.shape == (50, NUM_PIANO_KEYS)
        bd = compute_factored_loss_breakdown(
            logits,
            targets,
            loss_options=LossOptions(finger_release_weight=0.5),
        )
        return bd.total

    loss_val, grads = eqx.filter_value_and_grad(loss_fn)(model)
    assert bool(jnp.isfinite(loss_val))
    grad_leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_inexact_array))
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grad_leaves)
    # Auxiliary heads must receive non-zero gradients
    assert float(jnp.linalg.norm(grads.decoder.key_frame_head.weight)) > 0.0
    assert float(jnp.linalg.norm(grads.decoder.key_offset_head.weight)) > 0.0


def test_1d_transformer_conditioned_decoder_finger_release_head():
    cfg = dict(model_config)
    cfg.update(
        stem="dft-harmonic",
        backbone="transformer",
        dft_backbone_channels=[16, 24, 32],
        transformer_hidden_dim=64,
        num_transformer_layers=1,
        num_transformer_heads=2,
        attention_size=32,
        sdd_rate=0.0,
        finger_release_head=True,
    )
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(3))
    rope = precompute_frequencies(get_model_attention_size(model), 64)
    audio = jnp.zeros((2, 16_000), dtype=jnp.float32)
    (logits, probs), _ = model(audio, state, rope, enable_dropout=False, attention_implementation="xla")
    assert logits.key_frame.shape == (50, NUM_PIANO_KEYS)
    assert logits.key_offset.shape == (50, NUM_PIANO_KEYS)
    assert probs.core_heads().key_frame is None
    assert logits.to_packed().shape == (50, PACKED_HEAD_DIM)


# ---------------------------------------------------------------------------
# 2. WSD LR Schedule + Checkpoint Retention + Warmup Telemetry
# ---------------------------------------------------------------------------


def test_wsd_lr_schedule_exact_curve_muon_and_adamw_and_validation():
    base_lr = 1e-4
    mult = 30.0
    muon_peak = base_lr * mult

    tx_muon, muon_sched = train_mod.setup_optimizers(
        base_learning_rate=base_lr,
        weight_decay=0.005,
        warmup_steps=2000,
        num_steps=20_000,
        lr_min_ratio=0.05,
        optimizer="muon",
        muon_lr_multiplier=mult,
        lr_schedule="wsd",
        lr_decay_steps=5000,
    )
    tx_adam, adam_sched = train_mod.setup_optimizers(
        base_learning_rate=base_lr,
        weight_decay=0.005,
        warmup_steps=2000,
        num_steps=20_000,
        lr_min_ratio=0.05,
        optimizer="adamw",
        lr_schedule="wsd",
        lr_decay_steps=5000,
    )
    assert tx_muon is not None and tx_adam is not None

    milestones = [
        (0, 0.0),
        (1000, 0.5),
        (2000, 1.0),
        (10_000, 1.0),
        (14_999, 1.0),
        (15_000, 1.0),
        (17_500, 0.525),
        (20_000, 0.05),
        (21_000, 0.05),
    ]
    for step, expected_ratio in milestones:
        got_muon = float(muon_sched(step))
        got_adam = float(adam_sched(step))
        assert np.isclose(got_muon, muon_peak * expected_ratio, rtol=1e-5, atol=1e-9), (
            f"muon step {step}: got {got_muon}, expected {muon_peak * expected_ratio}"
        )
        assert np.isclose(got_adam, base_lr * expected_ratio, rtol=1e-5, atol=1e-10), (
            f"adam step {step}: got {got_adam}, expected {base_lr * expected_ratio}"
        )

    # Validation errors
    with pytest.raises(ValueError):
        train_mod.create_wsd_learning_rate_schedule(1e-4, warmup_steps=16_000, num_steps=20_000, lr_decay_steps=5000)
    with pytest.raises(ValueError):
        train_mod.create_wsd_learning_rate_schedule(1e-4, warmup_steps=-1, num_steps=20_000, lr_decay_steps=5000)
    with pytest.raises(ValueError):
        train_mod.create_wsd_learning_rate_schedule(1e-4, warmup_steps=2000, num_steps=20_000, lr_decay_steps=-1)
    with pytest.raises(ValueError):
        train_mod.create_wsd_learning_rate_schedule(1e-4, warmup_steps=2000, num_steps=20_000, lr_decay_steps=5000, lr_min_ratio=1.5)

    # CLI validation
    parsed = train_mod.parse_args(
        [
            "--num-steps", "20000",
            "--warmup-steps", "2000",
            "--lr-schedule", "wsd",
            "--lr-decay-steps", "5000",
            "--lr-min-ratio", "0.05",
            "--dual-axis-ffn-expansion", "4.0",
            "--finger-release-head",
            "--finger-release-weight", "0.5",
            "--max-checkpoints-to-keep", "5",
            "--eval-save-steps", "10000,15000,20000",
            "--seed", "777",
        ]
    )
    assert parsed.lr_schedule == "wsd"
    assert parsed.lr_decay_steps == 5000
    assert parsed.lr_min_ratio == 0.05
    assert parsed.dual_axis_ffn_expansion == 4.0
    assert parsed.finger_release_head is True
    assert parsed.finger_release_weight == 0.5
    assert parsed.max_checkpoints_to_keep == 5
    assert parsed.eval_save_steps == (10000, 15000, 20000)
    assert parsed.seed == 777
    assert parsed.aug_seed is None

    with pytest.raises(SystemExit):
        train_mod.parse_args(["--lr-schedule", "cosine", "--lr-decay-steps", "5000"])
    with pytest.raises(SystemExit):
        train_mod.parse_args(["--num-steps", "5000", "--warmup-steps", "3000", "--lr-schedule", "wsd", "--lr-decay-steps", "3000"])
    with pytest.raises(SystemExit):
        train_mod.parse_args(["--dual-axis-ffn-expansion", "0"])


def test_eval_save_steps_preserved_without_pruning(tmp_path: Path):
    opts = train_mod.build_checkpoint_manager_options(
        checkpoint_every=2,
        max_checkpoints_to_keep=2,
        eval_save_steps=(3, 5, 10),
    )
    mgr = ocp.CheckpointManager(tmp_path / "ckpts", options=opts, item_names=("meta",))
    for step in range(1, 11):
        if mgr.should_save(step):
            mgr.save(step, args=ocp.args.Composite(meta=ocp.args.JsonSave({"step": step})))
    mgr.wait_until_finished()
    kept = set(mgr.all_steps())
    assert {3, 5, 10}.issubset(kept)
    assert 8 in kept  # LatestN(2) retains 8 and 10 alongside pinned 3 and 5


def test_train_loop_emits_health_telemetry_and_key_rel_loss(tmp_path: Path, capsys):
    cfg = _small_dual_axis_config(dual_axis_ffn_expansion=4.0, finger_release_head=True)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    model_ens, state_ens = make_ens(jnp.stack([jax.random.key(1)]))
    tx, lr_sched = train_mod.setup_optimizers(
        1e-4, 0.005, warmup_steps=2, num_steps=4, optimizer="muon", lr_schedule="wsd", lr_decay_steps=1
    )
    adam_sched = train_mod.create_wsd_learning_rate_schedule(1e-4, 2, 4, 1)

    @eqx.filter_vmap
    def init_opt(m):
        return tx.init(eqx.filter(m, eqx.is_inexact_array))

    opt_state_ens = init_opt(model_ens)
    rope = precompute_frequencies(get_model_attention_size(model_ens), 64)
    ckpt_mgr = train_mod.create_training_checkpoint_manager(
        tmp_path / "ckpt",
        active_config=cfg,
        options=train_mod.build_checkpoint_manager_options(checkpoint_every=2, max_checkpoints_to_keep=3),
        item_names=("params", "state"),
    )

    class _DummyWriter:
        def __init__(self):
            self.scalars = {}

        def add_scalar(self, tag, value, step):
            self.scalars[tag] = float(value)

        def add_figure(self, *args, **kwargs):
            pass

        def flush(self):
            pass

    writer = _DummyWriter()
    events = np.zeros((2, 50, PACKED_TARGET_WITH_KEY_RELEASE_DIM), dtype=np.float32)
    events[:, 10:20, FRAME_SLICE] = 1.0
    events[:, 10:15, KEY_FRAME_SLICE] = 1.0
    events[:, :, PEDAL_MASK_INDEX] = 1.0
    audio = np.random.default_rng(0).normal(scale=0.1, size=(2, 2, 16_000)).astype(np.float32)

    def _loader():
        while True:
            yield events, audio

    train_mod.train(
        writer,
        model_ens,
        state_ens,
        tx,
        _loader(),
        opt_state_ens,
        ckpt_mgr,
        learning_rate_schedule=lr_sched,
        device_mesh=np.array(jax.devices()[:1]),
        num_model_output_frames=50,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=2,
        num_steps=2,
        print_every=2,
        testset_loss_every=99,
        key=jax.random.PRNGKey(0),
        attention_implementation="xla",
        loss_options=LossOptions(finger_release_weight=0.5),
        adam_learning_rate_schedule=adam_sched,
    )
    ckpt_mgr.wait_until_finished()
    out = capsys.readouterr().out
    assert "key_rel=" in out
    assert "gnorm=" in out
    assert "u/w_rms: muon=" in out
    for tag in (
        "train/loss_key_rel",
        "train/grad_norm_mean",
        "train/grad_norm_max",
        "train/grad_clip_frac",
        "train/skipped_steps",
        "train/update_weight_rms_muon",
        "train/update_weight_rms_adam",
    ):
        assert tag in writer.scalars
        assert np.isfinite(writer.scalars[tag])


# ---------------------------------------------------------------------------
# 3. Checkpoint save/restore roundtrip for ffn_expansion=4.0 + finger_release_head
# ---------------------------------------------------------------------------


def test_checkpoint_roundtrip_ffn_expansion_4_and_finger_release_head(tmp_path: Path):
    cfg = _small_dual_axis_config(dual_axis_ffn_expansion=4.0, finger_release_head=True)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    model_ens, state_ens = make_ens(jnp.stack([jax.random.key(7)]))
    ckpt_dir = tmp_path / "ckpt_ffn4_fr"
    mgr = train_mod.create_training_checkpoint_manager(
        ckpt_dir,
        active_config=cfg,
        options=ocp.CheckpointManagerOptions(max_to_keep=2, save_interval_steps=1),
        item_names=("params", "state"),
    )
    mgr.save(
        1,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(eqx.filter(model_ens, eqx.is_inexact_array)),
            state=ocp.args.StandardSave(state_ens),
        ),
    )
    mgr.wait_until_finished()

    # Load back with zero CLI flags via load_newest_checkpoint()
    restored_model, _restored_state = load_newest_checkpoint(ckpt_dir, model_replication=False)
    assert int(restored_model.transformer.layers.freq_ffn.out_proj.in_features) == 32 * 4
    assert restored_model.decoder.key_frame_head is not None
    assert restored_model.decoder.key_offset_head is not None

    orig_member = jax.tree_util.tree_map(
        lambda x: x[0] if eqx.is_array(x) and x.ndim > 0 else x,
        eqx.filter(model_ens, eqx.is_inexact_array),
    )
    rest_params = eqx.filter(restored_model, eqx.is_inexact_array)
    for a, b in zip(jax.tree_util.tree_leaves(orig_member), jax.tree_util.tree_leaves(rest_params)):
        assert np.allclose(np.asarray(a), np.asarray(b), atol=1e-6)

    # Explicit mismatch on resume must raise clearly
    resolved_cfg, step = train_mod.resolve_training_model_config(ckpt_dir, stem="dft")
    assert step == 1
    assert resolved_cfg["dual_axis_ffn_expansion"] == 4.0
    assert resolved_cfg["finger_release_head"] is True

    with pytest.raises(ValueError, match="dual_axis_ffn_expansion"):
        train_mod.resolve_training_model_config(
            ckpt_dir,
            stem="dft-harmonic",
            dual_axis_ffn_expansion=2.0,
            explicit_args={"dual_axis_ffn_expansion"},
        )
    with pytest.raises(ValueError, match="finger_release_head"):
        train_mod.resolve_training_model_config(
            ckpt_dir,
            stem="dft-harmonic",
            finger_release_head=False,
            explicit_args={"finger_release_head"},
        )


# ---------------------------------------------------------------------------
# 4. Deterministic paired loader + Rust augmentation seed bit-exact parity
# ---------------------------------------------------------------------------


def test_deterministic_paired_loaders_bit_exact_across_runs_and_workers(tmp_path: Path):
    bouncer_dir = _create_synthetic_bouncer_dir(tmp_path / "bouncer", num_clips=4)
    maestro_dir = _create_synthetic_maestro_dir(tmp_path / "maestro", num_pieces=2)
    dist_dir, ff_dir = _create_synthetic_distractor_and_farfield(tmp_path / "aug_corpora")

    settings = TransformSettings(
        pan_probability=0.5,
        channel_switch_probability=0.5,
        mono_fold_probability=0.25,
        mixup_probability=0.5,
        gain_probability=0.5,
        noise_probability=0.5,
        tuning_jitter_probability=0.5,
        reverb_probability=0.5,
        eq_probability=0.5,
        phone_mic_probability=0.3,
        distractor_dir=str(dist_dir),
        distractor_probability=0.35,
        distractor_negative_probability=0.15,
        farfield_dir=str(ff_dir),
        farfield_probability=0.25,
        farfield_negative_probability=0.15,
        seed=20260501,
    )

    def _collect_mixed(num_workers: int, seed: int = 999):
        loader = create_mixed_dataset_loader(
            bouncer_dir=bouncer_dir,
            maestro_dir=maestro_dir,
            batch_size=4,
            num_workers=num_workers,
            num_epochs=3,
            maestro_ratio=0.5,
            sample_rate=16_000,
            duration=5.0,
            output_divisions=250,
            transform_settings=settings,
            augment_maestro=True,
            seed=seed,
            mini_batch_size=2,
            apply_sustain=True,
            include_finger_release=True,
        )
        batches = []
        for _ in range(3):
            ev, au = next(loader)
            batches.append((np.array(ev, copy=True), np.array(au, copy=True)))
        return batches

    run_a = _collect_mixed(num_workers=0, seed=999)
    run_b = _collect_mixed(num_workers=0, seed=999)
    run_mp = _collect_mixed(num_workers=2, seed=999)

    for step_idx in range(3):
        ev_a, au_a = run_a[step_idx]
        ev_b, au_b = run_b[step_idx]
        ev_m, au_m = run_mp[step_idx]
        assert ev_a.shape == (4, 250, PACKED_TARGET_WITH_KEY_RELEASE_DIM)
        assert au_a.shape == (4, 2, 80_000)
        assert np.array_equal(ev_a, ev_b), f"step {step_idx} events diverged across identical runs"
        assert np.array_equal(au_a, au_b), f"step {step_idx} audio diverged across identical runs"
        assert np.array_equal(ev_a, ev_m), f"step {step_idx} events diverged across num_workers=0 vs 2"
        assert np.array_equal(au_a, au_m), f"step {step_idx} audio diverged across num_workers=0 vs 2"

    # Also verify epoch 2 receives fresh distinct augmentations on the same underlying clips
    b_loader = create_dataset_loader(
        dataset_dir=bouncer_dir,
        batch_size=4,
        num_workers=0,
        num_epochs=2,
        sample_rate=16_000,
        duration=5.0,
        output_divisions=250,
        transform_settings=settings,
        seed=42,
        mini_batch_size=4,
        include_finger_release=True,
    )
    ep1_ev, ep1_au = next(b_loader)
    ep2_ev, ep2_au = next(b_loader)
    assert not np.array_equal(ep1_au, ep2_au), "Epoch 2 must derive fresh augmentation seeds"


# ---------------------------------------------------------------------------
# 5. Finger-release raw vs sustain-extended targets (MAESTRO + CSV + loss)
# ---------------------------------------------------------------------------


def test_finger_release_targets_maestro_csv_and_loss(tmp_path: Path):
    # MAESTRO MIDI with pedal extending note 60 (key 39) from 0.6s -> 2.0s
    maestro_dir = _create_synthetic_maestro_dir(tmp_path / "maestro", num_pieces=1)
    parsed = parse_midi_file(maestro_dir / "2018" / "piece_0.midi")
    ev_win0 = parsed.to_frame_events(250, 0, 0.02, apply_sustain=True, include_finger_release=True)
    assert ev_win0.shape == (250, PACKED_TARGET_WITH_KEY_RELEASE_DIM)

    # At t=0.4s (frame 20): finger held -> both frame and key_frame == 1.0
    assert ev_win0[20, FRAME_SLICE][39] == 1.0
    assert ev_win0[20, KEY_FRAME_SLICE][39] == 1.0
    # At t=1.0s (frame 50): finger released at 0.6s, pedal held until 2.0s -> frame==1, key_frame==0
    assert ev_win0[50, FRAME_SLICE][39] == 1.0
    assert ev_win0[50, KEY_FRAME_SLICE][39] == 0.0
    # Raw key_offset peaks at 0.6s (frame 30); sustain-extended offset peaks at 2.0s (frame 100)
    assert ev_win0[30, KEY_OFFSET_SLICE][39] > 0.9
    assert ev_win0[30, OFFSET_SLICE][39] == 0.0
    assert ev_win0[100, OFFSET_SLICE][39] > 0.9
    assert ev_win0[100, KEY_OFFSET_SLICE][39] == 0.0

    # Window 1 (5.0s..10.0s, note 64 = key 43 without pedal): raw == sustain-extended
    ev_win1 = parsed.to_frame_events(250, 250, 0.02, apply_sustain=True, include_finger_release=True)
    assert np.array_equal(ev_win1[:, KEY_FRAME_SLICE], ev_win1[:, FRAME_SLICE])
    assert np.array_equal(ev_win1[:, KEY_OFFSET_SLICE], ev_win1[:, OFFSET_SLICE])

    # Bouncer CSV with & without .pedal.csv
    bouncer_dir = _create_synthetic_bouncer_dir(tmp_path / "bouncer", num_clips=2)
    ev_csv, _au, _names = train_mod.AudioToMidiDatasetLoader.load_samples(
        bouncer_dir,
        250,
        ["clip_00", "clip_01"],
        16_000,
        5.0,
        skip_cache=True,
        apply_sustain=True,
        include_finger_release=True,
    )
    assert ev_csv.shape == (2, 250, PACKED_TARGET_WITH_KEY_RELEASE_DIM)
    # clip_00 has .pedal.csv extending key 39 to 2.0s
    assert ev_csv[0, 50, FRAME_SLICE][39] == 1.0
    assert ev_csv[0, 50, KEY_FRAME_SLICE][39] == 0.0
    assert ev_csv[0, 30, KEY_OFFSET_SLICE][39] > 0.9
    assert ev_csv[0, 100, OFFSET_SLICE][39] > 0.9
    # clip_01 has NO .pedal.csv -> raw == sustain-extended everywhere
    assert np.array_equal(ev_csv[1, :, KEY_FRAME_SLICE], ev_csv[1, :, FRAME_SLICE])
    assert np.array_equal(ev_csv[1, :, KEY_OFFSET_SLICE], ev_csv[1, :, OFFSET_SLICE])

    # Loss breakdown with 620-dim targets vs 444-dim targets on a finger_release_head=True model
    T = 250
    logits = TranscriptionHeads(
        onset=jnp.zeros((T, NUM_PIANO_KEYS), dtype=jnp.float32),
        offset=jnp.zeros((T, NUM_PIANO_KEYS), dtype=jnp.float32),
        frame=jnp.zeros((T, NUM_PIANO_KEYS), dtype=jnp.float32),
        velocity=jnp.zeros((T, NUM_PIANO_KEYS), dtype=jnp.float32),
        pedal=jnp.zeros((T, 3), dtype=jnp.float32),
        key_frame=jnp.zeros((T, NUM_PIANO_KEYS), dtype=jnp.float32),
        key_offset=jnp.zeros((T, NUM_PIANO_KEYS), dtype=jnp.float32),
    )
    bd_620 = compute_factored_loss_breakdown(
        logits, jnp.asarray(ev_win0), loss_options=LossOptions(finger_release_weight=0.5)
    )
    bd_444 = compute_factored_loss_breakdown(
        logits, jnp.asarray(ev_win0[:, :PACKED_TARGET_DIM]), loss_options=LossOptions(finger_release_weight=0.5)
    )
    assert float(bd_620.key_release) > 0.0
    assert float(bd_444.key_release) == 0.0
    assert np.isclose(
        float(bd_620.total),
        float(bd_444.total) + 0.5 * float(bd_620.key_release),
        rtol=1e-5,
        atol=1e-6,
    )
    # Setting finger_release_weight=0.0 disables auxiliary loss contribution
    bd_w0 = compute_factored_loss_breakdown(
        logits, jnp.asarray(ev_win0), loss_options=LossOptions(finger_release_weight=0.0)
    )
    assert np.isclose(float(bd_w0.total), float(bd_444.total), rtol=1e-5, atol=1e-6)
    assert validate_loss_options(LossOptions(finger_release_weight=0.5)).finger_release_weight == 0.5


# ---------------------------------------------------------------------------
# 6. Full-scale (2, 80000) FP16 StableHLO export audit for all 4 arms (A-D)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", ["A", "B", "C", "D"])
def test_full_scale_stablehlo_fp16_audit_all_four_arms(arm: str):
    cfg = _arm_config(arm, finger_release_head=True)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(42))
    model = eqx.nn.inference_mode(model)

    jax_exported, _hlo = export_model_to_stablehlo(
        model,
        state,
        sample_rate=16_000,
        duration=5.0,
        dtype=jnp.float16,
        unroll_transformer=True,
        optimize=True,
        include_finger_release=True,
    )
    mlir = jax_exported.mlir_module()
    for forbidden in ("stablehlo.gather", "stablehlo.while", "stablehlo.fft", "stablehlo.scatter", "stablehlo.custom_call"):
        count = len(re.findall(re.escape(forbidden), mlir))
        assert count == 0, f"Arm {arm}: forbidden StableHLO op {forbidden} appeared {count} time(s)"

    # Verify all 7 outputs are exported cleanly with exact shapes and 0 NaNs/Infs
    assert len(jax_exported.out_avals) == len(COREML_FINGER_RELEASE_OUTPUT_NAMES) == 7
    expected_shapes = [(250, 88), (250, 88), (250, 88), (250, 88), (250, 3), (250, 88), (250, 88)]
    assert [tuple(a.shape) for a in jax_exported.out_avals] == expected_shapes

    sample = np.zeros((2, 80_000), dtype=np.float16)
    out = jax_exported.call(sample)
    leaves = jax.tree_util.tree_leaves(out)
    assert len(leaves) == 7
    for leaf in leaves:
        arr = np.asarray(leaf)
        assert np.all(np.isfinite(arr)), f"Arm {arm}: non-finite FP16 export output"

    # Also check strict 5-output v4 ABI mode on Arm A
    if arm == "A":
        jax_exported_v4, _ = export_model_to_stablehlo(
            model,
            state,
            sample_rate=16_000,
            duration=5.0,
            dtype=jnp.float16,
            unroll_transformer=True,
            optimize=True,
            include_finger_release=False,
        )
        assert len(jax_exported_v4.out_avals) == 5


# ---------------------------------------------------------------------------
# 7. Regression tests for Codex P1 findings (resume WSD, paired head aug,
#    exact Muon/AdamW telemetry partition, and pinned eval checkpoint safety)
# ---------------------------------------------------------------------------


def test_p1_wsd_resume_restores_schedule_counts_for_muon_and_adamw():
    cfg = _small_dual_axis_config()
    model, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(0))
    params = eqx.filter(model, eqx.is_inexact_array)

    tx_muon, muon_sched = train_mod.setup_optimizers(
        base_learning_rate=1e-4,
        weight_decay=0.005,
        warmup_steps=2000,
        num_steps=20_000,
        lr_min_ratio=0.05,
        optimizer="muon",
        lr_schedule="wsd",
        lr_decay_steps=5000,
    )
    opt_state = tx_muon.init(params)
    # Simulate resuming at step 15,000 -> both Muon & AdamW schedule counters advance to 15,000
    resumed = train_mod.set_optimizer_schedule_count(opt_state, 15_000)
    sched_nodes = [
        n
        for n in jax.tree_util.tree_leaves(
            resumed, is_leaf=lambda x: isinstance(x, optax.ScaleByScheduleState)
        )
        if isinstance(n, optax.ScaleByScheduleState)
    ]
    assert len(sched_nodes) == 2
    assert all(int(n.count) == 15_000 for n in sched_nodes)
    assert train_mod.extract_optimizer_update_count(resumed, 0) == 15_000
    # After 5000 more updates, schedule lands cleanly at 0.05 * peak
    assert np.isclose(float(muon_sched(15_000 + 5000)), 3e-3 * 0.05, rtol=1e-5)

    # Also verify ensemble-batched per-member count restoration
    batched = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), opt_state)
    resumed_ens = train_mod.set_optimizer_schedule_count(batched, [14_995, 15_000])
    assert train_mod.extract_optimizer_update_count(resumed_ens, 0) == 14_995
    assert train_mod.extract_optimizer_update_count(resumed_ens, 1) == 15_000


def test_p1_finger_release_head_does_not_alter_paired_maestro_or_mixed_augmentations(tmp_path: Path):
    bouncer_dir = _create_synthetic_bouncer_dir(tmp_path / "bouncer", num_clips=4)
    maestro_dir = _create_synthetic_maestro_dir(tmp_path / "maestro", num_pieces=2)
    dist_dir, ff_dir = _create_synthetic_distractor_and_farfield(tmp_path / "aug")

    settings = TransformSettings(
        pan_probability=0.5,
        channel_switch_probability=0.5,
        mono_fold_probability=0.25,
        mixup_probability=0.4,
        gain_probability=0.5,
        noise_probability=0.5,
        tuning_jitter_probability=0.5,
        reverb_probability=0.5,
        eq_probability=0.5,
        phone_mic_probability=0.3,
        distractor_dir=str(dist_dir),
        distractor_probability=0.3,
        distractor_negative_probability=0.1,
        farfield_dir=str(ff_dir),
        farfield_probability=0.2,
        farfield_negative_probability=0.1,
        seed=5555,
    )

    loader_444 = create_mixed_dataset_loader(
        bouncer_dir=bouncer_dir,
        maestro_dir=maestro_dir,
        batch_size=4,
        num_workers=0,
        num_epochs=2,
        maestro_ratio=0.5,
        sample_rate=16_000,
        duration=5.0,
        output_divisions=250,
        transform_settings=settings,
        seed=42,
        mini_batch_size=2,
        include_finger_release=False,
    )
    loader_620 = create_mixed_dataset_loader(
        bouncer_dir=bouncer_dir,
        maestro_dir=maestro_dir,
        batch_size=4,
        num_workers=0,
        num_epochs=2,
        maestro_ratio=0.5,
        sample_rate=16_000,
        duration=5.0,
        output_divisions=250,
        transform_settings=settings,
        seed=42,
        mini_batch_size=2,
        include_finger_release=True,
    )
    for step_idx in range(2):
        ev_444, au_444 = next(loader_444)
        ev_620, au_620 = next(loader_620)
        assert ev_444.shape == (4, 250, PACKED_TARGET_DIM)
        assert ev_620.shape == (4, 250, PACKED_TARGET_WITH_KEY_RELEASE_DIM)
        assert np.array_equal(au_444, au_620), f"step {step_idx}: finger_release_head changed audio draws!"
        assert np.array_equal(ev_444, ev_620[..., :PACKED_TARGET_DIM]), (
            f"step {step_idx}: finger_release_head changed core 444 target draws!"
        )


def test_p1_muon_telemetry_flags_match_param_leaves_1to1_and_adamw_is_all_adam():
    cfg = _small_dual_axis_config(finger_release_head=True)
    model, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(0))
    params = eqx.filter(model, eqx.is_inexact_array)
    leaves = jax.tree_util.tree_leaves(params)

    tx_muon, _ = train_mod.setup_optimizers(1e-4, 0.005, 10, 100, optimizer="muon")
    muon_flags = train_mod.build_muon_telemetry_flags(params, tx_muon.init(params))
    assert len(muon_flags) == len(leaves)
    muon_count, adamw_count = train_mod.summarize_muon_param_routing(params)
    flagged_muon_elems = sum(int(l.size) for l, is_m in zip(leaves, muon_flags) if is_m)
    flagged_adam_elems = sum(int(l.size) for l, is_m in zip(leaves, muon_flags) if not is_m)
    assert flagged_muon_elems == muon_count
    assert flagged_adam_elems == adamw_count

    tx_adamw, _ = train_mod.setup_optimizers(1e-4, 0.005, 10, 100, optimizer="adamw")
    adamw_flags = train_mod.build_muon_telemetry_flags(params, tx_adamw.init(params))
    assert len(adamw_flags) == len(leaves)
    assert not any(adamw_flags)


def test_p1_pinned_eval_step_saved_on_skipped_update_and_sidecar_persists_across_resume(tmp_path: Path):
    ckpt_dir = tmp_path / "pinned_resume_ckpt"
    # Sidecar persists eval_save_steps & per-step schedule counts across resume even if CLI omits them
    train_mod.save_checkpoint_sidecar(ckpt_dir, eval_save_steps=(10000, 15000, 20000))
    train_mod.save_checkpoint_sidecar(ckpt_dir, schedule_step=15000, schedule_counts=[14998])
    loaded = train_mod.load_checkpoint_sidecar(ckpt_dir)
    assert loaded["eval_save_steps"] == [10000, 15000, 20000]
    assert loaded["schedule_counts"]["15000"] == [14998]

    # Pinned step 2 must still save last valid weights even if step 2 has NaN audio
    cfg = _small_dual_axis_config(finger_release_head=False)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    model_ens, state_ens = make_ens(jnp.stack([jax.random.key(1)]))
    tx, lr_sched = train_mod.setup_optimizers(1e-4, 0.005, 1, 4, optimizer="adamw")

    @eqx.filter_vmap
    def init_opt(m):
        return tx.init(eqx.filter(m, eqx.is_inexact_array))

    opt_state_ens = init_opt(model_ens)
    rope = precompute_frequencies(get_model_attention_size(model_ens), 64)
    mgr = train_mod.create_training_checkpoint_manager(
        ckpt_dir / "run",
        active_config=cfg,
        options=train_mod.build_checkpoint_manager_options(
            checkpoint_every=10,
            max_checkpoints_to_keep=2,
            eval_save_steps=(2,),
        ),
        item_names=("params", "state"),
    )

    class _NoopWriter:
        def add_scalar(self, *args, **kwargs): pass
        def add_figure(self, *args, **kwargs): pass
        def flush(self): pass

    valid_ev = np.zeros((2, 50, PACKED_TARGET_DIM), dtype=np.float32)
    valid_ev[:, :, PEDAL_MASK_INDEX] = 1.0
    valid_au = np.random.default_rng(0).normal(scale=0.1, size=(2, 2, 16_000)).astype(np.float32)
    nan_au = np.full_like(valid_au, np.nan)

    batches = [(valid_ev, valid_au), (valid_ev, nan_au)]
    train_mod.train(
        _NoopWriter(),
        model_ens,
        state_ens,
        tx,
        iter(batches),
        opt_state_ens,
        mgr,
        learning_rate_schedule=lr_sched,
        device_mesh=np.array(jax.devices()[:1]),
        num_model_output_frames=50,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=2,
        num_steps=2,
        print_every=10,
        testset_loss_every=99,
        key=jax.random.PRNGKey(0),
        attention_implementation="xla",
    )
    mgr.wait_until_finished()
    assert 2 in mgr.all_steps()
    # Schedule counts commit atomically in Orbax per-step custom_metadata (even without sidecar!)
    atomic_counts = train_mod.extract_checkpoint_schedule_counts(
        mgr, 2, ensemble_size=1, sidecar=None
    )
    assert atomic_counts == [1]
    sidecar = train_mod.load_checkpoint_sidecar(ckpt_dir / "run")
    assert sidecar["schedule_counts"]["2"] == [1]

    # Resume seed offset leaves fresh seeds intact and deterministically advances resumed seeds
    assert train_mod.resolve_effective_seeds(42, 42, resume_step=None) == (42, 42)
    res_l, res_a = train_mod.resolve_effective_seeds(42, 42, resume_step=15_000)
    assert (res_l, res_a) != (42, 42)
    assert train_mod.resolve_effective_seeds(42, 42, resume_step=15_000) == (res_l, res_a)


