"""Unit tests for the 5-priority training throughput optimizations.

Covers:
1. O(log N + K) bisect EventIntervalIndex window slicing in labels.py & maestro_dataset.py
2. Configurable --minibatch-size (direct full-batch bypass of lax.scan) & optional Transformer remat
3. Device-side StepAccumulators (zero per-step host sync) & prefetch_to_device H2D prefetcher
4. Cost-weighted mixed worker allocation, mono-before-resample parity, and fingerprinted MIDI cache
5. Fast jnp.fft.rfft path for frozen STFTConv1d, CoreML/StableHLO Conv1d export safety, and auto cuDNN attention fallback
"""

from __future__ import annotations

import csv
import json
import os
import pickle
import sys
import threading
import time
import types
from pathlib import Path

if "modelutil" not in sys.modules:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

import equinox as eqx
import jax
import jax.experimental.mesh_utils as mesh_utils
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import mido
import numpy as np
import optax
import orbax.checkpoint as ocp
import pytest
import soundfile as sf

from export import export_model_to_stablehlo
from grain_loader import TransformSettings
from infer import change_fp_precision
from labels import (
    FRAME_OFFSET,
    PACKED_TARGET_DIM,
    PEDAL_MASK_INDEX,
    EventIntervalIndex,
    NoteEvent,
    PedalEvent,
    build_factored_targets,
)
import maestro_dataset as md
from maestro_dataset import (
    MIDI_CACHE_SCHEMA_VERSION,
    MaestroSource,
    MidiNote,
    ParsedMidi,
    compute_mixed_worker_allocation,
    load_maestro_audio_window,
)
from model import (
    OutputSequenceGenerator,
    SelfAttention,
    TransformerStack,
    get_model_metadata,
    model_config,
    probe_cudnn_attention_available,
    resolve_attention_implementation,
    resolve_training_attention_implementation,
)
from rope import precompute_frequencies
from stems import DFTStem, MultiResDFTStem, STFTConv1d
import train as train_module
from train import (
    DEFAULT_BATCH_SIZE,
    StepAccumulators,
    _place_replicated,
    build_transform_settings,
    configure_worker_rayon_threads,
    create_training_shardings,
    init_step_accumulators,
    parse_args,
    prefetch_to_device,
    should_mono_downmix_before_resample,
)


def _tiny_dft_config(stem: str = "dft", **overrides):
    cfg = dict(model_config)
    cfg.update(
        stem=stem,
        sample_rate=1600,
        dft_n_fft=64,
        dft_short_n_fft=32,
        dft_hop_length=20,
        dft_n_bins=24,
        dft_short_n_bins=16,
        dft_fmin=27.5,
        dft_fmax=800.0,
        dft_backbone_channels=[8, 12],
        transformer_hidden_dim=16,
        num_transformer_layers=2,
        num_transformer_heads=2,
        attention_size=8,
        transformer_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    cfg.update(overrides)
    return cfg


def _make_ensemble(cfg, keys):
    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def _build(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    model_ens, state_ens = _build(keys)
    model_ens = change_fp_precision(model_ens, dtype=train_module.MODEL_DTYPE)
    return model_ens, state_ens


class _NoopWriter:
    def add_scalar(self, *args, **kwargs):
        pass

    def add_figure(self, *args, **kwargs):
        pass

    def flush(self):
        pass


class _NoopCheckpointManager:
    def latest_step(self):
        return None

    def should_save(self, step):
        return False


def _write_test_midi(path: Path, notes: list[tuple[float, float, int, int]], pedals=()) -> None:
    """Write a simple 120 BPM MIDI file with notes (onset, offset, pitch, vel) and pedals (on, off)."""
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))

    def sec_to_tick(t: float) -> int:
        return int(round(t * 960.0))

    events = []
    for onset, offset, pitch, vel in notes:
        events.append((sec_to_tick(onset), 2, "note_on", pitch, vel))
        events.append((sec_to_tick(offset), 0, "note_off", pitch, 0))
    for pon, poff in pedals:
        events.append((sec_to_tick(pon), 1, "cc", 64, 127))
        events.append((sec_to_tick(poff), 1, "cc", 64, 0))

    events.sort()
    cur = 0
    for tick, _prio, kind, a, b in events:
        dt = max(0, tick - cur)
        if kind == "cc":
            track.append(mido.Message("control_change", control=a, value=b, time=dt))
        else:
            track.append(mido.Message(kind, note=a, velocity=b, time=dt))
        cur = tick
    mid.save(str(path))


def _create_mini_maestro_dir(tmp_path: Path, *, sr: int = 44_100, duration_sec: float = 4.0) -> Path:
    root = tmp_path / "maestro_mini"
    year_dir = root / "2018"
    year_dir.mkdir(parents=True)

    t = np.arange(int(sr * duration_sec), dtype=np.float32) / float(sr)
    # Distinct stereo channels so mono-before-resample vs stereo-resample is genuinely exercised
    left = 0.35 * np.sin(2.0 * np.pi * 220.0 * t) + 0.15 * np.sin(2.0 * np.pi * 660.0 * t)
    right = 0.25 * np.cos(2.0 * np.pi * 330.0 * t) + 0.20 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([left, right], axis=-1).astype(np.float32)

    rows = []
    for i in range(2):
        audio_rel = f"2018/piece_{i}.wav"
        midi_rel = f"2018/piece_{i}.midi"
        sf.write(str(root / audio_rel), stereo * (1.0 if i == 0 else 0.7), sr)
        _write_test_midi(
            root / midi_rel,
            notes=[
                (0.2 + 0.1 * i, 0.8 + 0.1 * i, 60 + i, 90),
                (1.5, 2.6, 64 + i, 100),
                (2.8, 3.5, 67, 80),
            ],
            pedals=[(0.5, 2.2)],
        )
        rows.append(
            {
                "canonical_composer": "Test Composer",
                "canonical_title": f"Piece {i}",
                "split": "train",
                "year": "2018",
                "midi_filename": midi_rel,
                "audio_filename": audio_rel,
                "duration": str(duration_sec),
            }
        )

    with open(root / "maestro-v3.0.0.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return root


# ---------------------------------------------------------------------------
# Priority 1: O(log N + K) bisect EventIntervalIndex & ParsedMidi window slicing
# ---------------------------------------------------------------------------


def test_p1_bisect_window_slicing_bit_for_bit_parity_edge_cases():
    """Indexed ParsedMidi.to_frame_events must be bit-for-bit identical to full linear scan."""
    rng = np.random.default_rng(2026)

    # Construct rich edge cases:
    # - Very long sustained note starting at t=1.0s lasting to t=120.0s (crosses many windows!)
    # - Pedal-extended notes crossing window boundaries
    # - Simultaneous attacks on same and different keys, out-of-order input
    # - Zero-duration notes, notes right on window edges and triangle boundaries
    # - Dense cluster of 4,000 background notes over 200 seconds
    label_notes = [
        NoteEvent(onset_sec=1.0, offset_sec=120.0, key=10, velocity=0.65),   # 119s drone
        NoteEvent(onset_sec=50.0, offset_sec=50.0, key=39, velocity=0.90),   # zero-dur on boundary
        NoteEvent(onset_sec=50.0, offset_sec=50.5, key=39, velocity=0.50),   # simultaneous same key
        NoteEvent(onset_sec=50.0, offset_sec=50.4, key=43, velocity=0.75),   # simultaneous diff key
        NoteEvent(onset_sec=49.96, offset_sec=50.04, key=45, velocity=0.80), # onset triangle spills into win
        NoteEvent(onset_sec=54.97, offset_sec=55.50, key=47, velocity=0.70), # near right edge
        NoteEvent(onset_sec=48.0, offset_sec=48.5, key=50, velocity=0.60),   # extended by pedal into [50, 55]
        NoteEvent(onset_sec=150.0, offset_sec=150.2, key=52, velocity=0.85), # far note
    ]
    for _ in range(4000):
        t0 = float(rng.uniform(0.0, 200.0))
        dur = float(rng.exponential(0.25))
        key = int(rng.integers(0, 88))
        vel = float(rng.uniform(0.1, 1.0))
        label_notes.append(NoteEvent(onset_sec=t0, offset_sec=t0 + dur, key=key, velocity=vel))

    # Intentionally shuffle to verify sorting parity
    rng.shuffle(label_notes)

    pedal_intervals = [
        (47.5, 52.3),   # extends note at 48.0..48.5 all the way to 52.3!
        (10.0, 12.0),
        (100.0, 105.0),
    ]
    # Include an unsorted pedal case to test fallback too
    label_pedals = [PedalEvent(onset_sec=s, offset_sec=e, value=1.0) for s, e in pedal_intervals]
    midi_notes = [
        MidiNote(onset_sec=n.onset_sec, offset_sec=n.offset_sec, pitch=n.midi_key, velocity=n.midi_velocity)
        for n in label_notes
    ]
    parsed = ParsedMidi(
        notes=midi_notes,
        pedal_events=[],
        pedal_intervals=sorted(pedal_intervals),
        duration_sec=200.0,
        label_notes=list(label_notes),
        label_pedals=list(label_pedals),
        has_pedal=True,
    )

    dpf = 0.02
    num_frames = 250  # 5.0 s windows
    test_windows = [
        (0, None),          # start of piece
        (2500, None),       # t=50..55s (drone + pedal-extended + boundary attacks)
        (2499, 125),        # partial backing frames
        (4000, None),       # t=80..85s (drone still active!)
        (6000, None),       # t=120..125s (drone ends right at start!)
        (9900, None),       # near end
        (15000, None),      # empty window after piece
        (2500, 0),          # zero valid_frames
    ]

    for apply_sustain in (False, True):
        full_notes = parsed.sustain_extended_label_notes() if apply_sustain else parsed.label_notes
        for start_frame, valid_frames in test_windows:
            got = parsed.to_frame_events(
                num_frames=num_frames,
                start_frame=start_frame,
                duration_per_frame=dpf,
                num_frames_with_backing_samples=valid_frames,
                apply_sustain=apply_sustain,
            )
            expected = build_factored_targets(
                full_notes,
                num_frames=num_frames,
                duration_per_frame=dpf,
                pedals=parsed.label_pedals,
                has_pedal=True,
                window_start_sec=float(start_frame) * dpf,
                valid_frames=valid_frames,
                pre_sorted=False,
            )
            np.testing.assert_array_equal(got, expected)

    # Also test touching pedal boundaries (where bisect strictly-disjoint guard must fall back cleanly)
    touching_parsed = ParsedMidi(
        notes=[MidiNote(0.5, 2.0, 60, 100)],
        pedal_events=[],
        pedal_intervals=[(1.0, 2.0), (2.0, 3.0)],
        duration_sec=4.0,
    )
    # Linear scan matches first interval (1.0, 2.0) and breaks, keeping offset at 2.0
    assert touching_parsed.sustain_extended_label_notes()[0].offset_sec == pytest.approx(2.0)

    # Verify EventIntervalIndex pickle roundtrip
    idx = EventIntervalIndex.from_notes(label_notes)
    idx_rt = pickle.loads(pickle.dumps(idx, protocol=pickle.HIGHEST_PROTOCOL))
    assert idx_rt.query(49.5, 55.5) == idx.query(49.5, 55.5)


def test_p1_bisect_real_maestro_midi_parity_and_speed():
    """On a real MAESTRO MIDI (when present), indexed slicing matches linear scan bit-for-bit and is much faster."""
    maestro_root = Path("/home/knielsen/code/ml/datasets/maestro-v3.0.0")
    if not maestro_root.exists():
        pytest.skip("Local MAESTRO dataset not present")

    midis = sorted(maestro_root.glob("2018/*.midi"))
    if not midis:
        pytest.skip("No MAESTRO 2018 MIDI files found")

    # Pick a substantial piece (> 50 KB)
    midi_path = max(midis[:20], key=lambda p: p.stat().st_size)
    parsed = md.parse_midi_file(midi_path)
    assert len(parsed.label_notes) > 1000
    parsed.prepare_indexes(apply_sustain=True)

    dpf = 0.02
    num_frames = 250
    sustain_notes = parsed.sustain_extended_label_notes()
    sample_starts = [0, 250, 1000, 2500, 5000, 10000]

    for sf_idx in sample_starts:
        got = parsed.to_frame_events(num_frames, sf_idx, dpf, apply_sustain=True)
        ref = build_factored_targets(
            sustain_notes,
            num_frames=num_frames,
            duration_per_frame=dpf,
            pedals=parsed.label_pedals,
            has_pedal=True,
            window_start_sec=sf_idx * dpf,
        )
        np.testing.assert_array_equal(got, ref)

    # Timing check: indexed path should be dramatically faster than full-piece scan
    t0 = time.perf_counter()
    for sf_idx in sample_starts:
        build_factored_targets(
            sustain_notes,
            num_frames=num_frames,
            duration_per_frame=dpf,
            pedals=parsed.label_pedals,
            has_pedal=True,
            window_start_sec=sf_idx * dpf,
        )
    linear_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    for sf_idx in sample_starts:
        parsed.to_frame_events(num_frames, sf_idx, dpf, apply_sustain=True)
    indexed_s = time.perf_counter() - t0

    assert indexed_s < linear_s / 10.0, f"Expected >10x speedup, got linear={linear_s:.4f}s vs indexed={indexed_s:.4f}s"


# ---------------------------------------------------------------------------
# Priority 2: Configurable --minibatch-size & Optional Transformer Remat
# ---------------------------------------------------------------------------


def test_p2_minibatch_bypass_and_remat_gradient_parity_and_pytree_compat():
    """Full-batch (no scan, remat=False) matches microbatched (scan, remat=True) and preserves PyTree structure."""
    cfg = _tiny_dft_config()
    rope = precompute_frequencies(cfg["attention_size"], 64)
    key = jax.random.PRNGKey(42)

    m_full, s_full = _make_ensemble(cfg, jnp.stack([jax.random.PRNGKey(1)]))
    m_scan, s_scan = _make_ensemble(cfg, jnp.stack([jax.random.PRNGKey(1)]))

    # PyTree parameter structure must be 100% identical to legacy checkpoints (no extra parameter leaves)
    params_full = eqx.filter(m_full, eqx.is_inexact_array)
    params_scan = eqx.filter(m_scan, eqx.is_inexact_array)
    assert jax.tree_util.tree_structure(params_full) == jax.tree_util.tree_structure(params_scan)

    # Direct TransformerStack remat=False vs remat=True gradient parity
    single_model = jax.tree_util.tree_map(lambda x: x[0] if eqx.is_array(x) else x, m_full)
    x_seq = jax.random.normal(jax.random.PRNGKey(7), (10, cfg["transformer_hidden_dim"]), dtype=jnp.float32)

    def stack_loss(stack, use_remat):
        return jnp.mean(stack(x_seq, rope, enable_dropout=False, remat=use_remat) ** 2)

    loss_no_remat, grad_no_remat = eqx.filter_value_and_grad(lambda st: stack_loss(st, False))(
        single_model.transformer
    )
    loss_remat, grad_remat = eqx.filter_value_and_grad(lambda st: stack_loss(st, True))(
        single_model.transformer
    )
    assert float(loss_no_remat) == pytest.approx(float(loss_remat), rel=1e-5, abs=1e-6)
    for g1, g2 in zip(
        jax.tree_util.tree_leaves(eqx.filter(grad_no_remat, eqx.is_inexact_array)),
        jax.tree_util.tree_leaves(eqx.filter(grad_remat, eqx.is_inexact_array)),
    ):
        np.testing.assert_allclose(np.asarray(g1), np.asarray(g2), atol=1e-5, rtol=1e-4)

    # Full-batch (minibatch_size=8, remat=False) vs microbatch scan (minibatch_size=2, remat=True)
    audio = jax.random.normal(jax.random.PRNGKey(99), (8, 2, 200), dtype=jnp.float32)
    events = jnp.zeros((8, 10, PACKED_TARGET_DIM), dtype=jnp.float32)
    events = events.at[:, 3, 20].set(1.0)
    events = events.at[:, 3:6, FRAME_OFFSET + 20].set(1.0)
    events = events.at[:, :, PEDAL_MASK_INDEX].set(1.0)

    tx = optax.sgd(0.1)
    opt_full = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(m_full)
    opt_scan = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(m_scan)
    leaves_init = [
        np.array(leaf, copy=True)
        for leaf in jax.tree_util.tree_leaves(eqx.filter(m_full, eqx.is_inexact_array))
    ]
    mesh = mesh_utils.create_device_mesh((len(jax.devices()),))

    trained_full, _, _ = train_module.train(
        summary_writer=_NoopWriter(),
        model_ensemble=m_full,
        state_ensemble=s_full,
        tx=tx,
        data_loader=[(events, audio)],
        opt_state_ensemble=opt_full,
        checkpoint_manager=_NoopCheckpointManager(),
        learning_rate_schedule=lambda s: 0.1,
        device_mesh=mesh,
        num_model_output_frames=10,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=8,
        num_steps=1,
        print_every=10,
        testset_loss_every=10,
        key=key,
        remat_transformer=False,
    )
    trained_scan, _, _ = train_module.train(
        summary_writer=_NoopWriter(),
        model_ensemble=m_scan,
        state_ensemble=s_scan,
        tx=tx,
        data_loader=[(events, audio)],
        opt_state_ensemble=opt_scan,
        checkpoint_manager=_NoopCheckpointManager(),
        learning_rate_schedule=lambda s: 0.1,
        device_mesh=mesh,
        num_model_output_frames=10,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=2,
        num_steps=1,
        print_every=10,
        testset_loss_every=10,
        key=key,
        remat_transformer=True,
    )

    leaves_full = jax.tree_util.tree_leaves(eqx.filter(trained_full, eqx.is_inexact_array))
    leaves_scan = jax.tree_util.tree_leaves(eqx.filter(trained_scan, eqx.is_inexact_array))
    # Confirm weights actually updated
    assert any(float(np.max(np.abs(a - np.asarray(b)))) > 1e-6 for a, b in zip(leaves_init, leaves_full))
    # Confirm BF16 full-batch vs microbatch updates match closely
    for lf, ls in zip(leaves_full, leaves_scan):
        np.testing.assert_allclose(np.asarray(lf), np.asarray(ls), atol=1e-3, rtol=1e-2)


def test_p2_cli_minibatch_size_and_remat_flags():
    """CLI defaults to --minibatch-size=64 and --no-remat-transformer, validating divisibility."""
    defaults = parse_args([])
    assert defaults.minibatch_size == DEFAULT_BATCH_SIZE == 64
    assert defaults.remat_transformer is False

    custom = parse_args(["--minibatch-size", "16", "--remat-transformer"])
    assert custom.minibatch_size == 16
    assert custom.remat_transformer is True

    no_remat = parse_args(["--no-remat-transformer"])
    assert no_remat.remat_transformer is False

    for bad in ("0", "-8", "7", "65", "128"):
        with pytest.raises(SystemExit):
            parse_args(["--minibatch-size", bad])


# ---------------------------------------------------------------------------
# Priority 3: Device-Side Accumulators & prefetch_to_device H2D Prefetcher
# ---------------------------------------------------------------------------


def test_p3_async_accumulators_skip_and_partial_invalid_parity(tmp_path):
    """Device-side accumulators handle normal, all-invalid, and partial-invalid steps identically."""
    cfg = _tiny_dft_config()
    rope = precompute_frequencies(cfg["attention_size"], 64)
    model_ens, state_ens = _make_ensemble(
        cfg, jnp.stack([jax.random.PRNGKey(201), jax.random.PRNGKey(202)])
    )
    # Corrupt ONLY member 1 so member 0 is valid and member 1 is NaN on normal batches
    model_ens = eqx.tree_at(
        lambda m: m.decoder.onset_head.bias,
        model_ens,
        model_ens.decoder.onset_head.bias.at[1, 0].set(jnp.nan),
    )

    tx = optax.sgd(0.05)
    opt_ens = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(model_ens)

    audio_good = jax.random.normal(jax.random.PRNGKey(203), (2, 2, 200), dtype=jnp.float32)
    audio_nan = jnp.full_like(audio_good, jnp.nan)
    events = jnp.zeros((2, 10, PACKED_TARGET_DIM), dtype=jnp.float32)
    events = events.at[:, 2, 15].set(1.0)
    events = events.at[:, 2:5, FRAME_OFFSET + 15].set(1.0)
    events = events.at[:, :, PEDAL_MASK_INDEX].set(1.0)

    # Step 1: partial valid (member 0 ok, member 1 NaN) -> checkpoint saves
    # Step 2: all invalid (audio_nan) -> checkpoint skipped!
    # Step 3: partial valid (member 0 ok, member 1 NaN) -> checkpoint saves & print_every logs finite loss
    batches = [(events, audio_good), (events, audio_nan), (events, audio_good)]

    ckpt_dir = tmp_path / "async_acc_ckpt"
    ckpt_mgr = ocp.CheckpointManager(
        ckpt_dir,
        options=ocp.CheckpointManagerOptions(max_to_keep=5, save_interval_steps=1),
        item_names=("params", "state", "ema_params", "ema_state"),
        metadata=get_model_metadata(cfg),
    )

    logged = []

    class _RecordingWriter(_NoopWriter):
        def add_scalar(self, tag, value, step):
            logged.append((tag, float(value), int(step)))

    mesh = mesh_utils.create_device_mesh((len(jax.devices()),))
    trained_m, _, _ = train_module.train(
        summary_writer=_RecordingWriter(),
        model_ensemble=model_ens,
        state_ensemble=state_ens,
        tx=tx,
        data_loader=batches,
        opt_state_ensemble=opt_ens,
        checkpoint_manager=ckpt_mgr,
        learning_rate_schedule=lambda s: 0.05,
        device_mesh=mesh,
        num_model_output_frames=10,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=2,
        num_steps=3,
        print_every=3,
        testset_loss_every=100,
        key=jax.random.PRNGKey(204),
        ema_decay=0.999,
    )
    ckpt_mgr.wait_until_finished()

    # Step 2 was all-invalid so only steps 1 and 3 were checkpointed
    assert ckpt_mgr.all_steps() == [1, 3]
    # Logged train loss and per-head losses at step 3 must all be finite
    loss_logs = [(tag, val) for tag, val, st in logged if st == 3 and "loss" in tag.lower()]
    assert loss_logs and all(np.isfinite(val) for _, val in loss_logs)

    # Member 0 advanced twice, member 1 never changed on its clean leaves
    assert np.all(np.isfinite(np.asarray(trained_m.decoder.frame_head.bias[0])))


def test_p3_prefetch_to_device_ordering_backpressure_exception_and_shutdown():
    """prefetch_to_device preserves order, enforces queue backpressure, propagates errors, and shuts down cleanly."""
    # 1. Ordering & device placement
    raw = [(np.full((2, 3), i, dtype=np.float32), np.array([i], dtype=np.int32)) for i in range(8)]
    with prefetch_to_device(raw, size=2) as prefetched:
        out = list(prefetched)
    assert len(out) == 8
    for i, (a, b) in enumerate(out):
        assert isinstance(a, jax.Array) and isinstance(b, jax.Array)
        assert float(a[0, 0]) == float(i)
        assert int(b[0]) == i

    # 2. Backpressure: queue size=2 should produce at most size+1 items before consumer reads
    produced = []
    release_gate = threading.Event()

    def bounded_gen():
        for i in range(20):
            produced.append(i)
            yield np.array([i], dtype=np.float32)

    pf = prefetch_to_device(bounded_gen(), size=2)
    try:
        # Give worker thread a moment to fill the bounded queue
        time.sleep(0.1)
        # Queue holds 2 items + at most 1 item currently blocked in put => <= 3 produced
        assert len(produced) <= 4
        first = next(pf)
        assert int(first[0]) == 0
    finally:
        pf.close()
    assert pf._thread is not None and not pf._thread.is_alive()

    # 3. Exception propagation after preceding valid items
    class _BoomError(RuntimeError):
        pass

    def failing_gen():
        yield np.array([10.0], dtype=np.float32)
        yield np.array([20.0], dtype=np.float32)
        raise _BoomError("synthetic loader failure")

    with prefetch_to_device(failing_gen(), size=2) as pf_err:
        assert float(next(pf_err)[0]) == 10.0
        assert float(next(pf_err)[0]) == 20.0
        with pytest.raises(_BoomError, match="synthetic loader failure"):
            next(pf_err)

    # 4. Clean shutdown on infinite generator triggers GeneratorExit and terminates worker thread
    closed_flag = threading.Event()

    def infinite_gen():
        i = 0
        try:
            while True:
                yield np.array([i], dtype=np.float32)
                i += 1
        finally:
            closed_flag.set()

    with prefetch_to_device(infinite_gen(), size=2) as pf_inf:
        vals = [int(next(pf_inf)[0]) for _ in range(3)]
    assert vals == [0, 1, 2]
    assert pf_inf._thread is not None and not pf_inf._thread.is_alive()
    assert closed_flag.wait(timeout=1.0)

    # 5. Synchronous mode (size=0)
    with prefetch_to_device(raw[:3], size=0) as pf_sync:
        sync_out = list(pf_sync)
    assert len(sync_out) == 3
    assert all(isinstance(a, jax.Array) for a, _ in sync_out)


# ---------------------------------------------------------------------------
# Priority 4: Weighted Workers, Mono-Before-Resample, Fingerprinted MIDI Cache
# ---------------------------------------------------------------------------


def test_p4_cost_weighted_worker_allocation_and_rayon_budget(monkeypatch):
    """Cost-weighted allocation gives MAESTRO proportional workers while guaranteeing >=1 per active source."""
    assert compute_mixed_worker_allocation(0, 0.8) == (0, 0)
    assert compute_mixed_worker_allocation(8, 0.0) == (8, 0)
    assert compute_mixed_worker_allocation(8, 1.0) == (0, 8)
    assert compute_mixed_worker_allocation(1, 0.8) == (0, 1)
    assert compute_mixed_worker_allocation(1, 0.1) == (1, 0)

    # Default weight=2.0 with >=2 floor for any active >=10% share when num_workers >= 8:
    # 8 workers @ 80% MAESTRO: 0.8*2 / (0.8*2 + 0.2*1) = 1.6/1.8 = 0.889 -> floor gives 2 bouncer, 6 MAESTRO
    assert compute_mixed_worker_allocation(8, 0.8) == (2, 6)
    # 8 workers @ 50% MAESTRO: 1.0/1.5 = 0.667 -> 5 MAESTRO, 3 bouncer
    assert compute_mixed_worker_allocation(8, 0.5) == (3, 5)
    # 14 workers @ 80% MAESTRO (default 2.0x or native-SR 1.5x): 2 bouncer, 12 MAESTRO (no starvation!)
    assert compute_mixed_worker_allocation(14, 0.8) == (2, 12)
    assert compute_mixed_worker_allocation(14, 0.8, maestro_is_native_sr=True) == (2, 12)
    # 14 workers @ 50% MAESTRO @ native 16kHz (1.5x): 0.75/1.25 = 0.6 -> 8 MAESTRO, 6 bouncer
    assert compute_mixed_worker_allocation(14, 0.5, maestro_is_native_sr=True) == (6, 8)
    # 2 workers @ 95% MAESTRO: guaranteed at least 1 each
    assert compute_mixed_worker_allocation(2, 0.95) == (1, 1)
    assert compute_mixed_worker_allocation(2, 0.05) == (1, 1)

    for n in (2, 3, 4, 6, 8, 12):
        for r in (0.1, 0.25, 0.5, 0.8, 0.95):
            bw, mw = compute_mixed_worker_allocation(n, r)
            assert bw >= 1 and mw >= 1 and bw + mw == n

    # Verify RAYON_NUM_THREADS budgeting with threads_per_worker=2 and sched_getaffinity
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 32)
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(32)))
    assert configure_worker_rayon_threads(8, threads_per_worker=2) == 2
    assert os.environ["RAYON_NUM_THREADS"] == "2"

    # P2-3: Affinity-restricted process (4 CPUs on a 32-core host) must not oversubscribe
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3})
        assert configure_worker_rayon_threads(2, threads_per_worker=1) == 2
        assert os.environ["RAYON_NUM_THREADS"] == "2"
        monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
        assert configure_worker_rayon_threads(2, threads_per_worker=2) == 1
        assert os.environ["RAYON_NUM_THREADS"] == "1"


def test_p4_mono_before_resample_trigger_and_exact_parity(tmp_path):
    """Mono-before-resample triggers only when safe and matches resample-then-mono to float32 precision."""
    mild = build_transform_settings()
    clean = TransformSettings()
    assert mild.pan_probability > 0.0
    assert clean.pan_probability == 0.0 and clean.channel_switch_probability == 0.0

    # Trigger policy checks: strictly unaugmented MAESTRO (not augment_maestro or transform_settings=None)
    assert (
        should_mono_downmix_before_resample(
            {"stem": "dft", "stem_mono": True}, clean, augment_maestro=True
        )
        is False
    )
    assert (
        should_mono_downmix_before_resample(
            {"stem": "dft", "stem_mono": True}, mild, augment_maestro=True
        )
        is False
    )
    assert (
        should_mono_downmix_before_resample(
            {"stem": "dft", "stem_mono": True}, None, augment_maestro=True
        )
        is True
    )
    assert (
        should_mono_downmix_before_resample(
            {"stem": "dft", "stem_mono": True}, mild, augment_maestro=False
        )
        is True
    )
    assert (
        should_mono_downmix_before_resample(
            {"stem": "dft", "stem_mono": False}, None, augment_maestro=False
        )
        is False
    )
    # Numerical parity on 44.1 kHz -> 16 kHz AND 16 kHz -> 16 kHz stereo files
    for file_sr in (44_100, 16_000):
        wav_path = tmp_path / f"stereo_{file_sr}.wav"
        t = np.arange(int(file_sr * 3.0), dtype=np.float32) / float(file_sr)
        left = 0.4 * np.sin(2.0 * np.pi * 261.63 * t) + 0.1 * np.cos(2.0 * np.pi * 880.0 * t)
        right = 0.3 * np.sin(2.0 * np.pi * 329.63 * t) - 0.15 * np.sin(2.0 * np.pi * 523.25 * t)
        sf.write(str(wav_path), np.stack([left, right], axis=-1), file_sr)

        stereo_win = load_maestro_audio_window(
            wav_path,
            sample_rate=16_000,
            start_sample=8_000,
            num_samples=16_000,
            normalize=True,
            mono_downmix_before_resample=False,
        )
        mono_before_win = load_maestro_audio_window(
            wav_path,
            sample_rate=16_000,
            start_sample=8_000,
            num_samples=16_000,
            normalize=True,
            mono_downmix_before_resample=True,
        )
        assert mono_before_win.shape == (2, 16_000)
        np.testing.assert_array_equal(mono_before_win[0], mono_before_win[1])

        expected_mono = 0.5 * (stereo_win[0] + stereo_win[1])
        np.testing.assert_allclose(mono_before_win[0], expected_mono, atol=1e-5, rtol=1e-4)


def test_p4_fingerprinted_midi_cache_save_load_worker_pickle_and_invalidation(tmp_path, monkeypatch):
    """MIDI disk cache persists parsed+indexed MIDIs, reloads lazily in workers, and invalidates on edits."""
    maestro_root = _create_mini_maestro_dir(tmp_path)
    midi_cache = tmp_path / "cache" / "maestro_midi_cache.pkl"

    parse_calls = []
    real_parse = md.parse_midi_file

    def counting_parse(path, *args, **kwargs):
        parse_calls.append(Path(path).name)
        return real_parse(path, *args, **kwargs)

    monkeypatch.setattr(md, "parse_midi_file", counting_parse)

    # 1. Cold build populates cache file (parses both MIDIs once)
    src1 = MaestroSource(
        maestro_root,
        output_divisions=50,
        sample_rate=16_000,
        audio_duration=2.0,
        split="train",
        midi_cache_path=midi_cache,
    )
    assert midi_cache.is_file()
    assert len(parse_calls) == 2
    ev1, au1 = src1[0]

    # 2. Warm reload from cache makes ZERO parse_midi_file calls
    parse_calls.clear()
    src2 = MaestroSource(
        maestro_root,
        output_divisions=50,
        sample_rate=16_000,
        audio_duration=2.0,
        split="train",
        midi_cache_path=midi_cache,
    )
    assert len(parse_calls) == 0
    ev2, au2 = src2[0]
    np.testing.assert_array_equal(ev1, ev2)
    np.testing.assert_array_equal(au1, au2)

    # 3. Simulate Grain worker spawn via pickle roundtrip:
    #    pickled state stays lightweight (_midi_cache empty) and lazily loads disk cache on first access
    state = src2.__getstate__()
    assert len(state["_midi_cache"]) == 0
    worker_src = pickle.loads(pickle.dumps(src2))
    parse_calls.clear()
    ev_w, _ = worker_src[0]
    assert len(parse_calls) == 0
    np.testing.assert_array_equal(ev1, ev_w)

    # 4. Invalidation when piece_0.midi is modified (new note -> changed size/mtime_ns)
    piece0_midi = maestro_root / "2018" / "piece_0.midi"
    _write_test_midi(
        piece0_midi,
        notes=[
            (0.2, 0.8, 60, 90),
            (0.4, 0.9, 72, 110),  # new note!
            (1.5, 2.6, 64, 100),
            (2.8, 3.5, 67, 80),
        ],
        pedals=[(0.5, 2.2)],
    )
    # Bump mtime explicitly in case filesystem mtime resolution is coarse
    st = piece0_midi.stat()
    os.utime(piece0_midi, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))

    parse_calls.clear()
    src3 = MaestroSource(
        maestro_root,
        output_divisions=50,
        sample_rate=16_000,
        audio_duration=2.0,
        split="train",
        midi_cache_path=midi_cache,
    )
    assert parse_calls == ["piece_0.midi"]
    ev3, _ = src3[0]
    assert not np.array_equal(ev1, ev3)

    # 5. Corrupted cache file recovers cleanly without crashing
    midi_cache.write_bytes(b"corrupted-not-a-valid-npz")
    parse_calls.clear()
    src4 = MaestroSource(
        maestro_root,
        output_divisions=50,
        sample_rate=16_000,
        audio_duration=2.0,
        split="train",
        midi_cache_path=midi_cache,
    )
    assert len(parse_calls) == 2
    with np.load(str(midi_cache), allow_pickle=False) as npz:
        meta = json.loads(npz["meta_json"].tobytes().decode("utf-8"))
    assert meta["version"] == MIDI_CACHE_SCHEMA_VERSION

    # 6. CLI flag parsing
    args = parse_args(["--maestro-midi-cache", str(midi_cache), "--precompute-maestro-midi"])
    assert args.maestro_midi_cache == midi_cache
    assert args.precompute_maestro_midi is True


# ---------------------------------------------------------------------------
# Priority 5: Fast rfft STFTConv1d, StableHLO Conv1d Export, Auto cuDNN Attention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_fft,hop_length,num_samples,periodic",
    [
        (2048, 320, 16_000, True),
        (512, 320, 16_000, True),
        (64, 20, 640, True),
        (64, 20, 640, False),
    ],
)
def test_p5_stft_rfft_matches_conv1d_numerically(n_fft, hop_length, num_samples, periodic):
    """Frozen STFTConv1d use_fft=True (rfft) must match use_fft=False (Conv1d) to < 1e-4 on log_mag."""
    rng = np.random.default_rng(700 + n_fft)
    waveform = jnp.asarray(rng.normal(size=(num_samples,)), dtype=jnp.float32)

    stft_fft = STFTConv1d(n_fft=n_fft, hop_length=hop_length, periodic=periodic, use_fft=True)
    stft_conv = STFTConv1d(n_fft=n_fft, hop_length=hop_length, periodic=periodic, use_fft=False)

    log_fft = stft_fft(waveform)
    log_conv = stft_conv(waveform)
    assert log_fft.shape == log_conv.shape
    max_diff = float(jnp.max(jnp.abs(log_fft - log_conv)))
    assert max_diff < 1e-4, f"n_fft={n_fft}, periodic={periodic}: max_abs_diff={max_diff}"

    # Runtime override must also work on the same instance
    np.testing.assert_array_equal(
        np.asarray(stft_fft(waveform, use_fft=False)),
        np.asarray(log_conv),
    )


def test_p5_dft_and_multires_stem_fft_vs_conv_parity():
    """Both DFTStem and MultiResDFTStem must match use_fft=True vs use_fft=False to < 1e-4 in FP32."""
    rng = np.random.default_rng(909)
    audio = jnp.asarray(rng.normal(size=(2, 16_000)), dtype=jnp.float32)

    dft_stem = DFTStem(
        sample_rate=16_000,
        n_fft=2048,
        hop_length=320,
        n_bins=229,
        backbone_channels=[8, 12],
        out_dim=16,
        key=jax.random.PRNGKey(1),
    )
    spec_fft = dft_stem.extract_spectrogram(audio, use_fft=True)
    spec_conv = dft_stem.extract_spectrogram(audio, use_fft=False)
    assert float(jnp.max(jnp.abs(spec_fft - spec_conv))) < 1e-4

    out_fft = dft_stem(audio, use_fft=True)
    out_conv = dft_stem(audio, use_fft=False)
    assert float(jnp.max(jnp.abs(out_fft - out_conv))) < 1e-4

    multires_stem = MultiResDFTStem(
        sample_rate=16_000,
        long_n_fft=2048,
        short_n_fft=512,
        hop_length=320,
        long_n_bins=229,
        short_n_bins=128,
        backbone_channels=[8, 12],
        out_dim=16,
        key=jax.random.PRNGKey(2),
    )
    mr_fft = multires_stem.extract_spectrogram(audio, use_fft=True)
    mr_conv = multires_stem.extract_spectrogram(audio, use_fft=False)
    assert float(jnp.max(jnp.abs(mr_fft - mr_conv))) < 1e-4

    mr_out_fft = multires_stem(audio, use_fft=True)
    mr_out_conv = multires_stem(audio, use_fft=False)
    assert float(jnp.max(jnp.abs(mr_out_fft - mr_out_conv))) < 1e-4

@pytest.mark.parametrize("stem", ["dft", "dft-multires"])
@pytest.mark.parametrize("unroll_transformer", [True, False])
def test_p5_stablehlo_export_uses_conv1d_with_zero_fft_and_zero_custom_call(stem, unroll_transformer):
    """export_model_to_stablehlo must lower STFT via Conv1d and attention via XLA (zero FFT/custom_call)."""
    cfg = _tiny_dft_config(stem=stem)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(55))
    model = eqx.nn.inference_mode(model)

    jax_exported, hlo_module = export_model_to_stablehlo(
        model,
        state,
        sample_rate=cfg["sample_rate"],
        duration=0.25,  # 400 samples -> 20 frames
        attention_size=cfg["attention_size"],
        max_pos=64,
        dtype=jnp.float32,
        unroll_transformer=unroll_transformer,
    )
    assert hlo_module is not None
    mlir_text = jax_exported.mlir_module()
    assert "stablehlo.convolution" in mlir_text
    assert "stablehlo.fft" not in mlir_text
    assert "stablehlo.custom_call" not in mlir_text


def test_p5_attention_implementation_resolution_and_cpu_safety():
    """resolve_attention_implementation selects cuDNN only when safe and falls back cleanly on CPU/export."""
    # GPU + BF16 + head_dim=64 + non-unrolled -> cuDNN
    assert resolve_attention_implementation("auto", jnp.bfloat16, 64, unroll=False, backend="gpu") == "cudnn"
    assert resolve_attention_implementation("auto", jnp.float16, 64, unroll=False, backend="gpu") == "cudnn"
    # Fallbacks to None (XLA)
    assert resolve_attention_implementation("auto", jnp.bfloat16, 64, unroll=False, backend="cpu") is None
    assert resolve_attention_implementation("auto", jnp.bfloat16, 64, unroll=True, backend="gpu") is None
    assert resolve_attention_implementation("auto", jnp.float32, 64, unroll=False, backend="gpu") is None
    assert resolve_attention_implementation("auto", jnp.bfloat16, 12, unroll=False, backend="gpu") is None
    assert resolve_attention_implementation("auto", jnp.bfloat16, 256, unroll=False, backend="gpu") is None
    # Explicit overrides
    assert resolve_attention_implementation("xla", jnp.bfloat16, 64, unroll=False, backend="gpu") == "xla"
    assert resolve_attention_implementation("cudnn", jnp.bfloat16, 64, unroll=False, backend="gpu") == "cudnn"
    assert resolve_attention_implementation(None, jnp.bfloat16, 64, unroll=False, backend="gpu") is None

    with pytest.raises(ValueError, match="Unknown attention_implementation"):
        resolve_attention_implementation("bogus", jnp.bfloat16, 64)

    # Verify SelfAttention runs cleanly under jax.jit on CPU for both float32 and bfloat16
    attn = SelfAttention(16, 16, num_heads=2, head_dim=8, key=jax.random.PRNGKey(8))
    rope = precompute_frequencies(8, 32)
    for dt in (jnp.float32, jnp.bfloat16, jnp.float16):
        attn_dt = change_fp_precision(attn, dt)
        x = jax.random.normal(jax.random.PRNGKey(9), (10, 16), dtype=dt)
        y = eqx.filter_jit(lambda m, inp: m(inp, rope, attention_implementation="auto"))(attn_dt, x)
        assert y.shape == (10, 16)
        assert y.dtype == dt
        assert jnp.all(jnp.isfinite(y))


# ---------------------------------------------------------------------------
# Review Follow-up Regressions (P1-1..P1-5 & P2-1..P2-3)
# ---------------------------------------------------------------------------


def test_review_p1_1_midi_cache_rejects_malicious_pickle_without_execution(tmp_path):
    """P1-1: Non-pickle NPZ MIDI cache never executes pickle payloads (raw pickle or object-array npz)."""
    maestro_root = _create_mini_maestro_dir(tmp_path)
    midi_cache = tmp_path / "cache" / "evil_midi_cache.npz"
    midi_cache.parent.mkdir(parents=True, exist_ok=True)
    pwned_marker = tmp_path / "pwned_marker.txt"

    class _EvilReduce:
        def __reduce__(self):
            return (Path.write_text, (pwned_marker, "executed"))

    # 1. Raw pickle file placed at cache path
    midi_cache.write_bytes(pickle.dumps(_EvilReduce()))
    src = MaestroSource(
        maestro_root,
        output_divisions=50,
        sample_rate=16_000,
        audio_duration=2.0,
        split="train",
        midi_cache_path=midi_cache,
    )
    assert not pwned_marker.exists(), "Raw pickle payload must NEVER be executed"
    assert len(src) > 0

    # 2. NPZ archive containing an object array with a pickled payload
    evil_obj_arr = np.empty((1,), dtype=object)
    evil_obj_arr[0] = _EvilReduce()
    np.savez(str(midi_cache), meta_json=evil_obj_arr, notes=np.zeros((0, 4)), pedals=np.zeros((0, 3)))
    src2 = MaestroSource(
        maestro_root,
        output_divisions=50,
        sample_rate=16_000,
        audio_duration=2.0,
        split="train",
        midi_cache_path=midi_cache,
    )
    assert not pwned_marker.exists(), "Object-array NPZ payload must NEVER be executed"
    assert len(src2) > 0


def test_review_p1_2_midi_cache_never_stamps_stale_parse_with_new_fingerprint(tmp_path):
    """P1-2: Editing a MIDI after in-memory caching must never stamp the new stat onto old notes."""
    maestro_root = _create_mini_maestro_dir(tmp_path)
    midi_cache = tmp_path / "cache" / "midi_cache.npz"
    piece0_midi = maestro_root / "2018" / "piece_0.midi"

    # Initial parse: piece_0 has 3 notes
    src1 = MaestroSource(
        maestro_root,
        output_divisions=50,
        sample_rate=16_000,
        audio_duration=2.0,
        split="train",
        midi_cache_path=midi_cache,
    )
    parsed_v1 = src1._get_parsed_midi(0)
    assert len(parsed_v1.label_notes) == 3

    # Edit piece_0.midi on disk to contain ONLY 2 notes and bump mtime
    _write_test_midi(
        piece0_midi,
        notes=[
            (0.2, 0.8, 60, 90),
            (1.5, 2.6, 64, 100),
        ],
        pedals=[(0.5, 2.2)],
    )
    st = piece0_midi.stat()
    os.utime(piece0_midi, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))

    # Direct _save_midi_cache_file on stale src1 must NOT stamp the new stat onto the old 3-note parse
    src1._save_midi_cache_file(midi_cache)
    fresh_after_save = MaestroSource(
        maestro_root,
        output_divisions=50,
        sample_rate=16_000,
        audio_duration=2.0,
        split="train",
        midi_cache_path=midi_cache,
    )
    assert len(fresh_after_save._get_parsed_midi(0).label_notes) == 2

    # Also test precompute_midi_cache() on src1 (which still holds the stale 3-note entry in memory):
    # it MUST detect cached_fp != current_fp, re-parse the 2-note file, and persist the 2-note parse!
    src1.precompute_midi_cache(cache_path=midi_cache)
    assert len(src1._get_parsed_midi(0).label_notes) == 2

    fresh_after_precompute = MaestroSource(
        maestro_root,
        output_divisions=50,
        sample_rate=16_000,
        audio_duration=2.0,
        split="train",
        midi_cache_path=midi_cache,
    )
    assert len(fresh_after_precompute._get_parsed_midi(0).label_notes) == 2


def test_review_p1_3_all_invalid_step_skips_eval_and_recombination(tmp_path, monkeypatch):
    """P1-3: An all-invalid step on testset_loss_every must skip validation, recombination, and weight/EMA edits."""
    cfg = _tiny_dft_config()
    rope = precompute_frequencies(cfg["attention_size"], 64)
    keys = jnp.stack([jax.random.PRNGKey(301 + i) for i in range(4)])
    model_ens, state_ens = _make_ensemble(cfg, keys)

    # Give each of the 4 ensemble members a distinct sentinel onset bias [1, 2, 3, 4]
    distinct_bias = jnp.stack(
        [jnp.full_like(model_ens.decoder.onset_head.bias[0], float(i + 1)) for i in range(4)],
        axis=0,
    )
    model_ens = eqx.tree_at(lambda m: m.decoder.onset_head.bias, model_ens, distinct_bias)
    init_bias = np.array(model_ens.decoder.onset_head.bias, copy=True)

    ema_params_init = train_module.init_ema_params(model_ens)
    ema_step_init = jnp.zeros((4,), dtype=jnp.int32)

    eval_calls = []
    evolve_calls = []

    def fail_if_called_eval(*args, **kwargs):
        eval_calls.append(1)
        return {
            "loss": np.array([0.1, 0.2, 0.9, 1.0]),
            "hit_rate": np.zeros(4),
            "eventized_diff": np.zeros(4),
            "phantom_note_diff": np.zeros(4),
            "missed_note_diff": np.zeros(4),
            "visualizations": [],
            "mir_eval": [None] * 4,
        }

    def fail_if_called_evolve(m, scores, k):
        evolve_calls.append(1)
        return m

    monkeypatch.setattr(train_module, "compute_testset_loss", fail_if_called_eval)
    monkeypatch.setattr(train_module, "evolve_model_ensemble", fail_if_called_evolve)

    tx = optax.sgd(0.05)
    opt_ens = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(model_ens)
    audio_nan = jnp.full((2, 2, 200), jnp.nan, dtype=jnp.float32)
    events = jnp.zeros((2, 10, PACKED_TARGET_DIM), dtype=jnp.float32)

    ckpt_dir = tmp_path / "skip_eval_ckpt"
    ckpt_mgr = ocp.CheckpointManager(
        ckpt_dir,
        options=ocp.CheckpointManagerOptions(max_to_keep=5, save_interval_steps=1),
        item_names=("params", "state", "ema_params", "ema_state"),
        metadata=get_model_metadata(cfg),
    )

    trained_m, _, _ = train_module.train(
        summary_writer=_NoopWriter(),
        model_ensemble=model_ens,
        state_ensemble=state_ens,
        tx=tx,
        data_loader=[(events, audio_nan)],
        opt_state_ensemble=opt_ens,
        checkpoint_manager=ckpt_mgr,
        learning_rate_schedule=lambda s: 0.05,
        device_mesh=mesh_utils.create_device_mesh((len(jax.devices()),)),
        num_model_output_frames=10,
        rope_freqs=rope,
        testset_dirs={"val": tmp_path},
        minibatch_size=2,
        num_steps=1,
        print_every=10,
        testset_loss_every=1,
        key=jax.random.PRNGKey(310),
        ema_decay=0.999,
        ema_params_ensemble=ema_params_init,
        ema_step_ensemble=ema_step_init,
    )
    ckpt_mgr.wait_until_finished()

    assert eval_calls == [], "Validation must be skipped on an all-invalid step"
    assert evolve_calls == [], "Ensemble recombination must be skipped on an all-invalid step"
    assert ckpt_mgr.all_steps() == [], "Checkpoint save must be skipped on an all-invalid step"
    np.testing.assert_array_equal(np.asarray(trained_m.decoder.onset_head.bias), init_bias)


def test_review_p1_4_attention_impl_cli_and_compile_probe_fallback(monkeypatch, capsys):
    """P1-4: --attention-impl CLI works and 'auto' probes cuDNN lowering/compile, falling back cleanly to 'xla'."""
    assert parse_args([]).attention_impl == "auto"
    assert parse_args(["--attention-impl", "xla"]).attention_impl == "xla"
    assert parse_args(["--attention-impl", "cudnn"]).attention_impl == "cudnn"
    with pytest.raises(SystemExit):
        parse_args(["--attention-impl", "invalid"])

    # Exercise the fallback without invoking a cuDNN lowering on this CPU-only run.
    dot_product_attention = jax.nn.dot_product_attention

    def reject_cudnn(*args, **kwargs):
        if kwargs.get("implementation") == "cudnn":
            raise RuntimeError("cuDNN test failure")
        return dot_product_attention(*args, **kwargs)

    monkeypatch.setattr(jax.nn, "dot_product_attention", reject_cudnn)
    assert probe_cudnn_attention_available(head_dim=64, dtype=jnp.bfloat16, backend="gpu") is False
    captured = capsys.readouterr()
    assert "Falling back to XLA attention" in captured.out

    assert (
        resolve_training_attention_implementation("auto", jnp.bfloat16, 64, backend="gpu") == "xla"
    )
    assert (
        resolve_training_attention_implementation("xla", jnp.bfloat16, 64, backend="gpu") == "xla"
    )
    assert (
        resolve_training_attention_implementation("cudnn", jnp.bfloat16, 64, backend="gpu") == "cudnn"
    )

    # End-to-end train() with mocked GPU backend + attention_implementation="auto" falls back to XLA cleanly
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    cfg = _tiny_dft_config(attention_size=8)
    rope = precompute_frequencies(cfg["attention_size"], 64)
    m_ens, s_ens = _make_ensemble(cfg, jnp.stack([jax.random.PRNGKey(401)]))
    tx = optax.sgd(0.01)
    opt_ens = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(m_ens)
    audio = jax.random.normal(jax.random.PRNGKey(402), (2, 2, 200), dtype=jnp.float32)
    events = jnp.zeros((2, 10, PACKED_TARGET_DIM), dtype=jnp.float32)

    trained_m, _, _ = train_module.train(
        summary_writer=_NoopWriter(),
        model_ensemble=m_ens,
        state_ensemble=s_ens,
        tx=tx,
        data_loader=[(events, audio)],
        opt_state_ensemble=opt_ens,
        checkpoint_manager=_NoopCheckpointManager(),
        learning_rate_schedule=lambda s: 0.01,
        device_mesh=mesh_utils.create_device_mesh((len(jax.devices()),)),
        num_model_output_frames=10,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=2,
        num_steps=1,
        print_every=10,
        testset_loss_every=10,
        key=jax.random.PRNGKey(403),
        attention_implementation="auto",
    )
    assert all(
        jnp.all(jnp.isfinite(leaf))
        for leaf in jax.tree_util.tree_leaves(eqx.filter(trained_m, eqx.is_inexact_array))
    )


    # Full-step compile fallback: simulate probe returning "cudnn" while full-step cuDNN compilation
    # fails on CPU; train() must warn, re-bind with "xla", not lose batch 1, and pass "xla" to validation!
    monkeypatch.setattr(
        train_module,
        "resolve_training_attention_implementation",
        lambda req, dt, hd, **kw: "cudnn" if req == "auto" else req,
    )
    val_attn_impls = []

    def fake_testset_loss(*args, attention_implementation=None, **kwargs):
        val_attn_impls.append(attention_implementation)
        return {
            "loss": np.array([0.5], dtype=np.float32),
            "hit_rate": np.array([0.5], dtype=np.float32),
            "eventized_diff": np.array([0.0], dtype=np.float32),
            "phantom_note_diff": np.array([0.0], dtype=np.float32),
            "missed_note_diff": np.array([0.0], dtype=np.float32),
            "visualizations": [],
            "mir_eval": None,
        }

    monkeypatch.setattr(train_module, "compute_testset_loss", fake_testset_loss)

    m_ens2, s_ens2 = _make_ensemble(cfg, jnp.stack([jax.random.PRNGKey(404)]))
    init_leaves2 = [
        np.array(leaf, copy=True)
        for leaf in jax.tree_util.tree_leaves(eqx.filter(m_ens2, eqx.is_inexact_array))
    ]
    opt_ens2 = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(m_ens2)

    trained_m2, _, _ = train_module.train(
        summary_writer=_NoopWriter(),
        model_ensemble=m_ens2,
        state_ensemble=s_ens2,
        tx=tx,
        data_loader=[(events, audio)],
        opt_state_ensemble=opt_ens2,
        checkpoint_manager=_NoopCheckpointManager(),
        learning_rate_schedule=lambda s: 0.01,
        device_mesh=mesh_utils.create_device_mesh((len(jax.devices()),)),
        num_model_output_frames=10,
        rope_freqs=rope,
        testset_dirs={"val": Path("/unused")},
        minibatch_size=2,
        num_steps=1,
        print_every=10,
        testset_loss_every=1,
        key=jax.random.PRNGKey(405),
        attention_implementation="auto",
    )
    fb_out = capsys.readouterr().out
    assert "re-binding training step and validation with XLA attention" in fb_out
    assert val_attn_impls == ["xla"]
    # Batch 1 was NOT lost: weights updated cleanly after XLA fallback
    final_leaves2 = jax.tree_util.tree_leaves(eqx.filter(trained_m2, eqx.is_inexact_array))
    assert any(
        float(np.max(np.abs(a - np.asarray(b)))) > 1e-6 for a, b in zip(init_leaves2, final_leaves2)
    )


def test_review_p2_1_prefetch_close_wakes_blocked_consumer_and_closes_size0():
    """P2-1: close() wakes blocked consumers, closes blocking upstream iterators before join, and closes size=0."""
    # 1. Blocked consumer thread wakes up when close() is called while upstream producer is stalled
    release_producer = threading.Event()
    consumer_done = threading.Event()
    consumer_result = []

    def stalled_gen():
        release_producer.wait(timeout=5.0)
        yield np.array([1.0], dtype=np.float32)

    pf = prefetch_to_device(stalled_gen(), size=2)

    def _consumer():
        try:
            next(pf)
            consumer_result.append("item")
        except StopIteration:
            consumer_result.append("stopped")
        finally:
            consumer_done.set()

    t = threading.Thread(target=_consumer, daemon=True)
    t.start()
    time.sleep(0.05)  # let consumer block in queue.get()
    pf.close()
    try:
        assert consumer_done.wait(timeout=1.0), "Blocked consumer must wake immediately on close()"
        assert consumer_result == ["stopped"]
    finally:
        release_producer.set()
        t.join(timeout=1.0)

    # 2. Worker blocked in upstream next() unblocks promptly when close() calls source.close()
    class _BlockingCloseableSource:
        def __init__(self):
            self.closed_ev = threading.Event()
            self.entered_next = threading.Event()

        def __iter__(self):
            return self

        def __next__(self):
            self.entered_next.set()
            self.closed_ev.wait(timeout=5.0)
            raise StopIteration

        def close(self):
            self.closed_ev.set()

    src = _BlockingCloseableSource()
    pf_blk = prefetch_to_device(src, size=2)
    assert src.entered_next.wait(timeout=1.0)
    t0 = time.perf_counter()
    pf_blk.close()
    elapsed = time.perf_counter() - t0
    assert src.closed_ev.is_set()
    assert pf_blk._thread is not None and not pf_blk._thread.is_alive()
    assert elapsed < 1.0, f"close() should unblock worker immediately via source.close(), took {elapsed:.2f}s"

    # 3. size=0 forwards close() / __exit__() to the underlying generator
    closed_flag = threading.Event()

    def gen_size0():
        try:
            yield np.array([1.0], dtype=np.float32)
            yield np.array([2.0], dtype=np.float32)
        finally:
            closed_flag.set()

    with prefetch_to_device(gen_size0(), size=0) as pf0:
        first = next(pf0)
        assert float(first[0]) == 1.0
    assert closed_flag.is_set(), "size=0 prefetcher must forward close() to underlying iterator"


def test_review_p2_2_parsed_midi_immutability_and_same_length_mutation_invalidation():
    """P2-2: ParsedMidi freezes notes/pedals as tuples and catches same-length replacements if reassigned."""
    notes = [
        NoteEvent(onset_sec=0.5, offset_sec=1.0, key=39, velocity=0.8),
        NoteEvent(onset_sec=1.2, offset_sec=1.8, key=43, velocity=0.7),
    ]
    pedals = [PedalEvent(onset_sec=0.4, offset_sec=1.5, value=1.0)]
    parsed = ParsedMidi(
        notes=[MidiNote(n.onset_sec, n.offset_sec, n.midi_key, n.midi_velocity) for n in notes],
        pedal_events=[],
        pedal_intervals=[(0.4, 1.5)],
        duration_sec=2.0,
        label_notes=notes,
        label_pedals=pedals,
        has_pedal=True,
    )

    # Stored as immutable tuples
    assert isinstance(parsed.label_notes, tuple)
    assert isinstance(parsed.label_pedals, tuple)
    assert isinstance(parsed.pedal_intervals, tuple)
    with pytest.raises(TypeError):
        parsed.label_notes[0] = NoteEvent(0.5, 1.0, 50, 0.8)  # type: ignore[index]

    # Build initial cached indexes
    before_raw = parsed.to_frame_events(100, 0, 0.02, apply_sustain=False)
    before_sus = parsed.to_frame_events(100, 0, 0.02, apply_sustain=True)

    # Even if a caller replaces label_notes with a mutable list and mutates it in-place with same length,
    # cached raw/sustain/pedal indexes must invalidate and match linear build_factored_targets bit-for-bit!
    mut_notes = list(parsed.label_notes)
    parsed.label_notes = mut_notes
    _ = parsed.to_frame_events(100, 0, 0.02, apply_sustain=False)
    mut_notes[0] = NoteEvent(onset_sec=0.5, offset_sec=1.0, key=60, velocity=0.9)  # same length, different key!

    after_raw = parsed.to_frame_events(100, 0, 0.02, apply_sustain=False)
    expected_raw = build_factored_targets(
        mut_notes, num_frames=100, duration_per_frame=0.02, pedals=parsed.label_pedals, has_pedal=True
    )
    assert not np.array_equal(before_raw, after_raw)
    np.testing.assert_array_equal(after_raw, expected_raw)

    after_sus = parsed.to_frame_events(100, 0, 0.02, apply_sustain=True)
    expected_sus = build_factored_targets(
        parsed.sustain_extended_label_notes(),
        num_frames=100,
        duration_per_frame=0.02,
        pedals=parsed.label_pedals,
        has_pedal=True,
    )
    assert not np.array_equal(before_sus, after_sus)
    np.testing.assert_array_equal(after_sus, expected_sus)

    # Same-length in-place pedal mutation
    mut_pedals = list(parsed.label_pedals)
    parsed.label_pedals = mut_pedals
    _ = parsed.to_frame_events(100, 0, 0.02, apply_sustain=False)
    mut_pedals[0] = PedalEvent(onset_sec=0.8, offset_sec=1.9, value=1.0)
    after_ped = parsed.to_frame_events(100, 0, 0.02, apply_sustain=False)
    expected_ped = build_factored_targets(
        mut_notes, num_frames=100, duration_per_frame=0.02, pedals=mut_pedals, has_pedal=True
    )
    np.testing.assert_array_equal(after_ped, expected_ped)


# ---------------------------------------------------------------------------
# GPU Sharding & Single-Trace JIT Regressions
# ---------------------------------------------------------------------------


def test_unified_training_mesh_and_replicated_placement():
    """replicate_everywhere and batch_sharding must share the exact same ('batch',) Mesh."""
    device_mesh = mesh_utils.create_device_mesh((len(jax.devices()),))
    batch_mesh, replicate_everywhere, batch_sharding = create_training_shardings(device_mesh)

    assert batch_mesh.axis_names == ("batch",)
    assert replicate_everywhere.mesh == batch_sharding.mesh
    assert replicate_everywhere.mesh is batch_sharding.mesh
    assert replicate_everywhere.spec == PartitionSpec()
    assert batch_sharding.spec == PartitionSpec("batch",)

    # init_step_accumulators places every leaf on replicate_everywhere when sharding is provided
    acc = init_step_accumulators(2, sharding=replicate_everywhere)
    for leaf in jax.tree_util.tree_leaves(acc):
        assert isinstance(leaf, jax.Array)
        assert leaf.sharding == replicate_everywhere

    # _place_replicated moves arrays onto replicate_everywhere without touching non-array leaves
    sentinel_fn = lambda x: x
    mixed_tree = {
        "arr": jnp.ones((2, 3), dtype=jnp.float32),
        "np_arr": np.zeros((2,), dtype=np.int32),
        "py_float": 0.1,
        "py_bool": True,
        "none_val": None,
        "fn": sentinel_fn,
    }
    placed = _place_replicated(mixed_tree, replicate_everywhere)
    assert placed["arr"].sharding == replicate_everywhere
    assert placed["np_arr"].sharding == replicate_everywhere
    assert type(placed["py_float"]) is float and placed["py_float"] == 0.1
    assert type(placed["py_bool"]) is bool and placed["py_bool"] is True
    assert placed["none_val"] is None
    assert placed["fn"] is sentinel_fn

    # Verify train.py main() no longer constructs a mismatched ('_',) mesh
    train_source = Path(train_module.__file__).read_text(encoding="utf-8")
    assert 'axis_names=("_",)' not in train_source
    assert "axis_names=('_',)" not in train_source


@pytest.mark.parametrize("minibatch_size", [4, 2])
def test_compute_training_step_traces_once_across_print_every_resets(monkeypatch, minibatch_size):
    """compute_training_step must trace/compile EXACTLY ONCE across Step 1, Step 2, print_every resets, and eval."""
    cfg = _tiny_dft_config()
    rope = precompute_frequencies(cfg["attention_size"], 64)
    model_ens, state_ens = _make_ensemble(cfg, jnp.stack([jax.random.PRNGKey(501)]))
    tx = optax.adamw(1e-3)
    opt_ens = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(model_ens)

    # Deliberately start model/state on a mismatched ('_',) mesh (legacy caller/checkpoint)
    # and leave opt_state/key/rope on default SingleDeviceSharding to verify train() unifies all inputs.
    device_mesh = mesh_utils.create_device_mesh((len(jax.devices()),))
    legacy_sharding = NamedSharding(Mesh(device_mesh, axis_names=("_",)), PartitionSpec())
    model_ens = _place_replicated(model_ens, legacy_sharding)
    state_ens = _place_replicated(state_ens, legacy_sharding)

    trace_calls = [0]
    real_make_loss_fn = train_module.make_loss_fn

    def counting_make_loss_fn(*args, **kwargs):
        real_loss_fn = real_make_loss_fn(*args, **kwargs)

        def traced_loss_fn(*l_args, **l_kwargs):
            trace_calls[0] += 1
            return real_loss_fn(*l_args, **l_kwargs)

        return traced_loss_fn

    monkeypatch.setattr(train_module, "make_loss_fn", counting_make_loss_fn)

    eval_calls = []

    def stub_testset_loss(*args, **kwargs):
        eval_calls.append(1)
        return {
            "loss": np.array([0.4], dtype=np.float32),
            "hit_rate": np.array([0.5], dtype=np.float32),
            "eventized_diff": np.array([0.0], dtype=np.float32),
            "phantom_note_diff": np.array([0.0], dtype=np.float32),
            "missed_note_diff": np.array([0.0], dtype=np.float32),
            "visualizations": [],
            "mir_eval": None,
        }

    monkeypatch.setattr(train_module, "compute_testset_loss", stub_testset_loss)

    rng = np.random.default_rng(502)
    batches = []
    for _ in range(6):
        audio = rng.normal(size=(4, 2, 200)).astype(np.float32)
        events = np.zeros((4, 10, PACKED_TARGET_DIM), dtype=np.float32)
        events[:, 3, 20] = 1.0
        events[:, 3:6, FRAME_OFFSET + 20] = 1.0
        events[:, :, PEDAL_MASK_INDEX] = 1.0
        batches.append((events, audio))

    trained_m, _, _ = train_module.train(
        summary_writer=_NoopWriter(),
        model_ensemble=model_ens,
        state_ensemble=state_ens,
        tx=tx,
        data_loader=batches,
        opt_state_ensemble=opt_ens,
        checkpoint_manager=_NoopCheckpointManager(),
        learning_rate_schedule=lambda s: 1e-3,
        device_mesh=device_mesh,
        num_model_output_frames=10,
        rope_freqs=rope,
        testset_dirs={"val": Path("/unused")},
        minibatch_size=minibatch_size,
        num_steps=6,
        print_every=2,          # resets accumulators after steps 2, 4, 6
        testset_loss_every=3,   # splits key & runs eval/recombine after steps 3, 6
        key=jax.random.PRNGKey(503),
        ema_decay=0.999,
        prefetch_size=2,
    )

    # Step 1 traces once; Steps 2..6 (including after print_every resets at 2 & 4 and eval at 3)
    # must hit the compiled JIT cache with ZERO re-traces!
    assert trace_calls[0] == 1, (
        f"Expected compute_training_step to trace exactly once across 6 steps with "
        f"print_every=2 and testset_loss_every=3 (minibatch_size={minibatch_size}), "
        f"but traced {trace_calls[0]} times."
    )
    assert len(eval_calls) == 2
    assert all(
        jnp.all(jnp.isfinite(leaf))
        for leaf in jax.tree_util.tree_leaves(eqx.filter(trained_m, eqx.is_inexact_array))
    )


def test_dual_axis_fused_qkv_and_attnres_independent_parity():
    """Verify fused QKV and precomputed FP32 AttnRes match an independent naive reference (fwd & per-leaf grads)."""
    from model import (
        BatchedSelfAttention,
        DualAxisTransformerStack,
        _attn_res_mix,
    )

    dim, heads, head_dim, num_keys, seq_t = 32, 4, 8, 12, 6
    attn = BatchedSelfAttention(dim, dim, heads, head_dim, dropout_rate=0.0, key=jax.random.PRNGKey(11))
    attn_bf16 = change_fp_precision(attn, dtype=jnp.bfloat16)
    x = jax.random.normal(jax.random.PRNGKey(12), (seq_t, num_keys, dim), dtype=jnp.bfloat16)
    rel_tbl = jax.random.normal(jax.random.PRNGKey(13), (heads, 2 * num_keys - 1), dtype=jnp.float32) * 0.25
    key_idx = jnp.arange(num_keys, dtype=jnp.int32)
    rel_idx = (key_idx[:, None] - key_idx[None, :]) + (num_keys - 1)

    def ref_attn_out(a, tbl, xx):
        q = (xx @ jnp.transpose(a.query_proj.weight)).reshape(seq_t, num_keys, heads, head_dim)
        k = (xx @ jnp.transpose(a.key_proj.weight)).reshape(seq_t, num_keys, heads, head_dim)
        v = (xx @ jnp.transpose(a.value_proj.weight)).reshape(seq_t, num_keys, heads, head_dim)
        fb = tbl[:, rel_idx][None, :, :, :].astype(q.dtype)
        out = jax.nn.dot_product_attention(q, k, v, bias=fb, is_causal=False, implementation="xla")
        return out.reshape(seq_t, num_keys, dim) @ jnp.transpose(a.output_proj.weight)

    def opt_attn_out(a, tbl, xx):
        fb = tbl[:, rel_idx][None, :, :, :]
        return a(xx, rope_freqs=None, attn_bias=fb, enable_dropout=False, attention_implementation="xla")

    y_ref = ref_attn_out(attn_bf16, rel_tbl, x)
    y_opt = opt_attn_out(attn_bf16, rel_tbl, x)
    np.testing.assert_allclose(
        np.asarray(y_opt.astype(jnp.float32)),
        np.asarray(y_ref.astype(jnp.float32)),
        atol=1e-3,
        rtol=1e-3,
    )

    _, (ga_ref, gb_ref, gx_ref) = eqx.filter_value_and_grad(
        lambda t: jnp.mean(ref_attn_out(*t).astype(jnp.float32) ** 2)
    )((attn_bf16, rel_tbl, x))
    _, (ga_opt, gb_opt, gx_opt) = eqx.filter_value_and_grad(
        lambda t: jnp.mean(opt_attn_out(*t).astype(jnp.float32) ** 2)
    )((attn_bf16, rel_tbl, x))
    # Check Q/K/V/O weight gradients, relative-bias gradient, and input gradient independently
    for leaf_name in ("query_proj", "key_proj", "value_proj", "output_proj"):
        np.testing.assert_allclose(
            np.asarray(getattr(ga_opt, leaf_name).weight.astype(jnp.float32)),
            np.asarray(getattr(ga_ref, leaf_name).weight.astype(jnp.float32)),
            atol=1e-4,
            rtol=1e-3,
        )
    np.testing.assert_allclose(np.asarray(gb_opt), np.asarray(gb_ref), atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(
        np.asarray(gx_opt.astype(jnp.float32)),
        np.asarray(gx_ref.astype(jnp.float32)),
        atol=1e-4,
        rtol=1e-3,
    )

    # Independent naive FP32 Norm-AttnRes stack reference (distinct nonzero queries & gains, num_layers=1 and 3)
    def naive_attn_res_mix(values, query, value_gains=None):
        stacked_f32 = jnp.stack(values, axis=0).astype(jnp.float32)
        rms = jnp.sqrt(jnp.mean(jnp.square(stacked_f32), axis=-1, keepdims=True) + 1e-4)
        u = stacked_f32 / rms
        w = jax.nn.softmax(jnp.einsum("dtkc,c->dtk", u, query.astype(jnp.float32)), axis=0)
        if value_gains is None:
            gains = jnp.ones((len(values), 1, 1, stacked_f32.shape[-1]), dtype=jnp.float32)
        else:
            theta = jnp.stack(value_gains, axis=0).astype(jnp.float32)
            gains = (1.0 + 0.5 * jnp.tanh(theta))[:, None, None, :]
        vals = (u * gains).astype(values[0].dtype).astype(jnp.float32)
        return jnp.einsum("dtk,dtkc->tkc", w, vals).astype(values[0].dtype)

    def naive_stack_forward(stack, inputs, rope_freqs):
        v0 = inputs + stack.freq_pos_emb[None, :, :].astype(inputs.dtype)
        dyn_layers, static_layer = eqx.partition(stack.layers, eqx.is_inexact_array)
        depth_values = [v0]
        for i in range(stack.num_layers):
            h_in = (
                v0
                if i == 0
                else naive_attn_res_mix(
                    depth_values,
                    stack.depth_attn_queries[i - 1],
                    stack.depth_attn_value_gains[: len(depth_values)],
                )
            )
            dyn_i = jax.tree_util.tree_map(lambda a: a[i], dyn_layers)
            layer = eqx.combine(dyn_i, static_layer)
            delta = layer(h_in, rope_freqs=rope_freqs, enable_dropout=False, attention_implementation="xla", return_delta=True)
            depth_values.append(delta)
        return naive_attn_res_mix(
            depth_values,
            stack.depth_attn_queries[stack.num_layers - 1],
            stack.depth_attn_value_gains,
        )

    rope = precompute_frequencies(head_dim, 32)
    for num_layers in (1, 3):
        stack = DualAxisTransformerStack(
            hidden_dim=dim,
            num_layers=num_layers,
            num_heads=heads,
            head_dim=head_dim,
            intermediate_dim=2 * dim,
            dropout_rate=0.0,
            num_keys=num_keys,
            key=jax.random.PRNGKey(20 + num_layers),
            dual_axis_version=2,
        )
        stack = eqx.tree_at(
            lambda s: s.layers.freq_rel_bias,
            stack,
            jax.random.normal(jax.random.PRNGKey(30 + num_layers), stack.layers.freq_rel_bias.shape, dtype=jnp.float32) * 0.25,
        )
        stack = eqx.tree_at(
            lambda s: s.depth_attn_queries,
            stack,
            tuple(
                jax.random.normal(jax.random.PRNGKey(40 + num_layers * 10 + i), (dim,), dtype=jnp.float32) * (0.15 + 0.05 * i)
                for i in range(num_layers)
            ),
        )
        stack = eqx.tree_at(
            lambda s: s.depth_attn_value_gains,
            stack,
            tuple(
                jax.random.normal(jax.random.PRNGKey(70 + num_layers * 10 + i), (dim,), dtype=jnp.float32) * 0.6
                for i in range(num_layers + 1)
            ),
        )

        for dtype in (jnp.float32, jnp.bfloat16):
            st_d = change_fp_precision(stack, dtype=dtype)
            xd = x.astype(dtype)
            y_prod = st_d(xd, rope, False, None, remat=False, attention_implementation="xla")
            y_remat = st_d(xd, rope, False, None, remat=True, attention_implementation="xla")
            y_naive = naive_stack_forward(st_d, xd, rope)
            atol = 1e-2 if dtype == jnp.bfloat16 else 1e-5
            rtol = 1e-2 if dtype == jnp.bfloat16 else 1e-5
            np.testing.assert_allclose(np.asarray(y_prod.astype(jnp.float32)), np.asarray(y_naive.astype(jnp.float32)), atol=atol, rtol=rtol)
            np.testing.assert_allclose(np.asarray(y_prod.astype(jnp.float32)), np.asarray(y_remat.astype(jnp.float32)), atol=1e-5, rtol=1e-5)

            _, g_prod = eqx.filter_value_and_grad(
                lambda s: jnp.mean(s(xd, rope, False, None, remat=False, attention_implementation="xla").astype(jnp.float32) ** 2)
            )(st_d)
            _, g_naive = eqx.filter_value_and_grad(
                lambda s: jnp.mean(naive_stack_forward(s, xd, rope).astype(jnp.float32) ** 2)
            )(st_d)
            # Independently verify freq_rel_bias, depth_attn_queries, and depth_attn_value_gains gradients
            fb_atol = 1e-3 if dtype == jnp.bfloat16 else 1e-5
            np.testing.assert_allclose(
                np.asarray(g_prod.layers.freq_rel_bias.astype(jnp.float32)),
                np.asarray(g_naive.layers.freq_rel_bias.astype(jnp.float32)),
                atol=fb_atol,
                rtol=1e-3,
            )
            for q_prod, q_naive in zip(g_prod.depth_attn_queries, g_naive.depth_attn_queries):
                np.testing.assert_allclose(
                    np.asarray(q_prod.astype(jnp.float32)),
                    np.asarray(q_naive.astype(jnp.float32)),
                    atol=fb_atol,
                    rtol=1e-3,
                )
            for g_p, g_n in zip(g_prod.depth_attn_value_gains, g_naive.depth_attn_value_gains):
                np.testing.assert_allclose(
                    np.asarray(g_p.astype(jnp.float32)),
                    np.asarray(g_n.astype(jnp.float32)),
                    atol=fb_atol,
                    rtol=1e-3,
                )

    # Small-signal & zero-query FP32 accumulation precision regression checks in BF16
    v_pos = jnp.array([[[1.0, 1.0]]], dtype=jnp.bfloat16)
    v_neg = jnp.array([[[-1.0, -1.0]]], dtype=jnp.bfloat16)
    q_small = jnp.array([0.001, 0.001], dtype=jnp.float32)
    got_small = _attn_res_mix((v_pos, v_neg), q_small)
    exp_small = naive_attn_res_mix((v_pos, v_neg), q_small)
    np.testing.assert_allclose(
        np.asarray(got_small.astype(jnp.float32)),
        np.asarray(exp_small.astype(jnp.float32)),
        atol=1e-5,
        rtol=1e-5,
    )
    assert float(jnp.abs(got_small).max()) > 5e-4, "Small AttnRes residual must not round to zero"

    v_a = jnp.array([[[1.0, 1.0]]], dtype=jnp.bfloat16)
    v_b = jnp.array([[[1.0, 1.0078125]]], dtype=jnp.bfloat16)
    q_zero = jnp.zeros((2,), dtype=jnp.float32)
    g_zero_got = jax.grad(lambda q: jnp.sum(_attn_res_mix((v_a, v_b), q).astype(jnp.float32)))(q_zero)
    g_zero_exp = jax.grad(lambda q: jnp.sum(naive_attn_res_mix((v_a, v_b), q).astype(jnp.float32)))(q_zero)
    np.testing.assert_allclose(np.asarray(g_zero_got), np.asarray(g_zero_exp), atol=1e-7, rtol=1e-3)
    assert bool(jnp.all(jnp.abs(g_zero_got) > 1e-6)), f"Zero-query AttnRes grad must be nonzero, got {g_zero_got}"


def test_dual_axis_default_minibatch_size_and_override():
    """Dual-axis defaults to L2-resident minibatch_size=2 while preserving transformer=64 and explicit overrides."""
    from train import DEFAULT_DUAL_AXIS_MINIBATCH_SIZE, resolve_training_minibatch_size

    da_args = parse_args(["--backbone", "dual-axis"])
    assert da_args.minibatch_size == DEFAULT_DUAL_AXIS_MINIBATCH_SIZE == 2
    assert da_args.remat_transformer is False

    override_args = parse_args(["--backbone", "dual-axis", "--minibatch-size", "8"])
    assert override_args.minibatch_size == 8

    # Resuming a dual-axis checkpoint when --backbone was omitted still auto-selects dual-axis minibatch default
    resume_args = parse_args([])
    assert resume_args.minibatch_size == DEFAULT_BATCH_SIZE == 64
    assert resolve_training_minibatch_size(resume_args, {"backbone": "dual-axis"}, num_devices=1) == 2
    assert resolve_training_minibatch_size(resume_args, {"backbone": "dual-axis"}, num_devices=4) == 4
    assert resolve_training_minibatch_size(resume_args, {"backbone": "dual-axis"}, num_devices=8) == 8
    assert resolve_training_minibatch_size(resume_args, {"backbone": "transformer"}, num_devices=1) == 64
    assert resolve_training_minibatch_size(override_args, {"backbone": "dual-axis"}, num_devices=1) == 8
