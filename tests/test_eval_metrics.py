import json
import sys
import types
from pathlib import Path

if "modelutil" not in sys.modules:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import soundfile as sf

import evaluate as evaluate_module
import infer as infer_module
import train as train_module
from audio_to_midi_dataset import MIDI_EVENT_VOCCAB_SIZE
from labels import PACKED_HEAD_DIM
from eval_metrics import (
    NoteList,
    TranscriptionMetrics,
    aggregate_metrics,
    compute_frame_metrics,
    evaluate_decoded_events,
    evaluate_notes,
    events_to_notes,
    extract_reference_events_from_frames,
    load_notes_from_csv,
)
from model import OutputSequenceGenerator, model_config
from rope import precompute_frequencies


def test_perfect_match_with_and_without_velocity():
    ref = NoteList.from_midi_notes(
        intervals=[[0.0, 0.5], [0.5, 1.0], [1.0, 2.0]],
        midi_pitches=[60, 64, 67],
        velocities=[60.0, 80.0, 100.0],
    )
    est_no_vel = NoteList.from_midi_notes(
        intervals=[[0.0, 0.5], [0.5, 1.0], [1.0, 2.0]],
        midi_pitches=[60, 64, 67],
    )
    m_no_vel = evaluate_notes(ref, est_no_vel)
    assert m_no_vel.note_onset_precision == pytest.approx(1.0)
    assert m_no_vel.note_onset_recall == pytest.approx(1.0)
    assert m_no_vel.note_onset_f1 == pytest.approx(1.0)
    assert m_no_vel.note_onset_offset_precision == pytest.approx(1.0)
    assert m_no_vel.note_onset_offset_recall == pytest.approx(1.0)
    assert m_no_vel.note_onset_offset_f1 == pytest.approx(1.0)
    assert m_no_vel.note_onset_offset_velocity_precision is None
    assert m_no_vel.note_onset_offset_velocity_recall is None
    assert m_no_vel.note_onset_offset_velocity_f1 is None
    assert m_no_vel.frame_precision == pytest.approx(1.0)
    assert m_no_vel.frame_recall == pytest.approx(1.0)
    assert m_no_vel.frame_f1 == pytest.approx(1.0)

    est_with_vel = NoteList.from_midi_notes(
        intervals=[[0.0, 0.5], [0.5, 1.0], [1.0, 2.0]],
        midi_pitches=[60, 64, 67],
        velocities=[60.0, 80.0, 100.0],
    )
    m_vel = evaluate_notes(ref, est_with_vel)
    assert m_vel.note_onset_offset_velocity_precision == pytest.approx(1.0)
    assert m_vel.note_onset_offset_velocity_recall == pytest.approx(1.0)
    assert m_vel.note_onset_offset_velocity_f1 == pytest.approx(1.0)


def test_onset_tolerance_50ms_and_asymmetric_pr():
    # 2 reference notes: note 0 matched within 40 ms, note 1 missed (shifted 80 ms > 50 ms)
    ref = NoteList.from_midi_notes(
        intervals=[[1.0, 1.5], [2.0, 2.5]],
        midi_pitches=[60, 62],
    )
    est = NoteList.from_midi_notes(
        intervals=[[1.04, 1.5], [2.08, 2.5]],
        midi_pitches=[60, 62],
    )
    m = evaluate_notes(ref, est)
    assert m.note_onset_precision == pytest.approx(0.5)
    assert m.note_onset_recall == pytest.approx(0.5)
    assert m.note_onset_f1 == pytest.approx(0.5)
    assert m.note_onset_offset_f1 == pytest.approx(0.5)

    # Asymmetric: 4 ref notes, 2 est notes matching first 2 -> P=1.0, R=0.5, F1=2/3
    ref4 = NoteList.from_midi_notes(
        intervals=[[0.0, 0.5], [1.0, 1.5], [2.0, 2.5], [3.0, 3.5]],
        midi_pitches=[60, 62, 64, 65],
    )
    est2 = NoteList.from_midi_notes(
        intervals=[[0.0, 0.5], [1.0, 1.5]],
        midi_pitches=[60, 62],
    )
    m_asym = evaluate_notes(ref4, est2)
    assert m_asym.note_onset_precision == pytest.approx(1.0)
    assert m_asym.note_onset_recall == pytest.approx(0.5)
    assert m_asym.note_onset_f1 == pytest.approx(2.0 / 3.0)
    assert m_asym.note_onset_offset_f1 == pytest.approx(2.0 / 3.0)


def test_offset_tolerance_ratio_0_2_and_min_50ms():
    # Note 0: dur=1.0s -> offset tol = max(0.2*1.0, 0.05) = 0.20s. Error=0.15s -> PASS.
    # Note 1: dur=1.0s -> offset tol = 0.20s. Error=0.30s -> FAIL offset, PASS onset.
    # Note 2: dur=0.10s -> offset tol = max(0.2*0.10, 0.05) = 0.05s. Error=0.04s -> PASS.
    ref = NoteList.from_midi_notes(
        intervals=[[0.0, 1.0], [2.0, 3.0], [4.0, 4.10]],
        midi_pitches=[60, 64, 67],
    )
    est = NoteList.from_midi_notes(
        intervals=[[0.0, 1.15], [2.0, 3.30], [4.0, 4.14]],
        midi_pitches=[60, 64, 67],
    )
    m = evaluate_notes(ref, est)
    assert m.note_onset_f1 == pytest.approx(1.0)
    assert m.note_onset_offset_precision == pytest.approx(2.0 / 3.0)
    assert m.note_onset_offset_recall == pytest.approx(2.0 / 3.0)
    assert m.note_onset_offset_f1 == pytest.approx(2.0 / 3.0)


def test_velocity_mismatch_reduces_velocity_f1_only():
    # Exact intervals & pitches, but one note's velocity is wildly wrong so even after
    # mir_eval's linear velocity rescaling, 3 of 4 notes match and 1 fails.
    ref = NoteList.from_midi_notes(
        intervals=[[0.0, 0.5], [1.0, 1.5], [2.0, 2.5], [3.0, 3.5]],
        midi_pitches=[60, 62, 64, 65],
        velocities=[20.0, 50.0, 80.0, 110.0],
    )
    est = NoteList.from_midi_notes(
        intervals=[[0.0, 0.5], [1.0, 1.5], [2.0, 2.5], [3.0, 3.5]],
        midi_pitches=[60, 62, 64, 65],
        velocities=[20.0, 50.0, 80.0, 10.0],
    )
    m = evaluate_notes(ref, est)
    assert m.note_onset_f1 == pytest.approx(1.0)
    assert m.note_onset_offset_f1 == pytest.approx(1.0)
    assert m.note_onset_offset_velocity_f1 is not None
    assert m.note_onset_offset_velocity_f1 < 1.0


def test_pitch_mismatch_and_empty_inputs():
    ref = NoteList.from_midi_notes([[0.0, 0.5]], [60])
    est_wrong_pitch = NoteList.from_midi_notes([[0.0, 0.5]], [61])
    m = evaluate_notes(ref, est_wrong_pitch)
    assert m.note_onset_f1 == 0.0
    assert m.note_onset_offset_f1 == 0.0
    assert m.frame_f1 == 0.0

    # Empty estimate vs non-empty ref
    m_empty_est = evaluate_notes(ref, NoteList.empty())
    assert m_empty_est.note_onset_f1 == 0.0
    assert m_empty_est.frame_f1 == 0.0

    # Both empty
    m_both_empty = evaluate_notes(NoteList.empty(), NoteList.empty())
    assert m_both_empty.note_onset_f1 == 0.0
    assert m_both_empty.frame_f1 == 0.0


def test_frame_metrics_and_fragmentation_blind_spot():
    # Direct frame matrix with TP=2, FP=1, FN=2 -> P=2/3, R=2/4=0.5, F1=4/7
    ref_frames = np.zeros((5, 88), dtype=bool)
    est_frames = np.zeros((5, 88), dtype=bool)
    ref_frames[0:4, 39] = True  # 4 active ref frames
    est_frames[0:2, 39] = True  # 2 TP
    est_frames[4, 40] = True    # 1 FP
    p, r, f1 = compute_frame_metrics(ref_frames, est_frames)
    assert p == pytest.approx(2.0 / 3.0)
    assert r == pytest.approx(0.5)
    assert f1 == pytest.approx(4.0 / 7.0)

    # Fragmentation test: 1 long 2.0s note split into 4 x 0.5s notes.
    # Frame F1 is 1.0, but note onset F1 is 2*1 / (1 + 4) = 0.4 and onset+offset F1 is 0.0.
    ref_long = NoteList.from_midi_notes([[0.0, 2.0]], [60])
    est_frag = NoteList.from_midi_notes(
        [[0.0, 0.5], [0.5, 1.0], [1.0, 1.5], [1.5, 2.0]],
        [60, 60, 60, 60],
    )
    m_frag = evaluate_notes(ref_long, est_frag)
    assert m_frag.frame_f1 == pytest.approx(1.0)
    assert m_frag.note_onset_precision == pytest.approx(0.25)
    assert m_frag.note_onset_recall == pytest.approx(1.0)
    assert m_frag.note_onset_f1 == pytest.approx(0.4)
    assert m_frag.note_onset_offset_f1 == pytest.approx(0.0)


def test_decoder_events_and_frame_target_roundtrip():
    # Two notes on key 39 (C4 = MIDI 60) with a zero-gap re-attack, plus unused vocab slot 88
    dpf = 0.02  # 50 fps
    # Frame targets matching rust-plugins convert_to_frame_events
    targets = np.zeros((100, MIDI_EVENT_VOCCAB_SIZE), dtype=np.float32)
    for t in range(10, 30):
        targets[t, 39] = max(np.exp(-0.05 * (t - 10)), 0.6)
    targets[29, 39] = 0.0  # blank before re-attack at frame 30
    for t in range(30, 60):
        targets[t, 39] = max(np.exp(-0.05 * (t - 30)), 0.6)

    ref_events = extract_reference_events_from_frames(targets)
    assert ref_events == [(10, 39, 19, 7), (30, 39, 30, 7)]

    # Include an out-of-range vocab slot 88 which must be ignored
    est_events = [(10, 39, 19, 7), (30, 39, 30, 7), (5, 88, 10, 7)]
    notes = events_to_notes(est_events, dpf, include_velocity=False)
    assert len(notes) == 2
    assert notes.velocities is None

    notes_vel = events_to_notes(est_events, dpf, include_velocity=True)
    assert notes_vel.velocities is not None
    assert notes_vel.velocities[0] == pytest.approx(0.7 * 127.0)

    metrics = evaluate_decoded_events(
        est_events,
        duration_per_frame=dpf,
        ref_frame_targets=targets,
        est_frame_roll=targets > 0.0,
        hit_rate=1.0,
    )
    assert metrics.note_onset_f1 == pytest.approx(1.0)
    assert metrics.note_onset_offset_f1 == pytest.approx(1.0)
    assert metrics.note_onset_offset_velocity_f1 is None
    assert metrics.frame_f1 == pytest.approx(1.0)
    assert metrics.hit_rate == pytest.approx(1.0)


def test_load_notes_from_csv_and_aggregate(tmp_path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text(
        "% comment line\n"
        "time, duration, key, velocity\n"
        "0.5, 0.4, 60, 0.5\n"
        "1.0, 0.2, 10, 0.8\n"   # below piano A0 (21) -> filtered
        "0.1, 0.3, 69, 1.0\n",
        encoding="utf-8",
    )
    notes = load_notes_from_csv(csv_file)
    assert len(notes) == 2
    # Sorted by onset time: 0.1 (MIDI 69 = 440 Hz) then 0.5 (MIDI 60)
    assert notes.intervals[0] == pytest.approx([0.1, 0.4])
    assert notes.pitches_hz[0] == pytest.approx(440.0)
    assert notes.velocities is not None
    assert notes.velocities[0] == pytest.approx(127.0)
    assert notes.velocities[1] == pytest.approx(63.5)

    m1 = TranscriptionMetrics(1.0, 0.5, 2.0 / 3.0, 0.8, 0.4, 0.5, frame_precision=0.9, frame_recall=0.9, frame_f1=0.9, hit_rate=0.8)
    m2 = TranscriptionMetrics(0.5, 1.0, 2.0 / 3.0, 0.6, 0.8, 0.7, frame_precision=0.7, frame_recall=0.7, frame_f1=0.7, hit_rate=0.6)
    agg = aggregate_metrics([m1, m2])
    assert agg.note_onset_precision == pytest.approx(0.75)
    assert agg.note_onset_recall == pytest.approx(0.75)
    assert agg.note_onset_offset_f1 == pytest.approx(0.6)
    assert agg.note_onset_offset_velocity_f1 is None
    assert agg.frame_f1 == pytest.approx(0.8)
    assert agg.hit_rate == pytest.approx(0.7)


def test_batched_predict_and_stitch_matches_single_batch(monkeypatch):
    def fake_stitch(all_probs, duration_per_frame, overlap):
        return np.concatenate(list(np.asarray(all_probs)), axis=0)

    monkeypatch.setattr(infer_module, "stitch_output_probs", fake_stitch)
    monkeypatch.setattr(evaluate_module, "stitch_output_probs", fake_stitch)

    class FakeModel:
        def predict(self, state, samples, rope_freqs):
            frames = samples[0, ::100].reshape(20, 4).mean(axis=1, keepdims=True)
            probs = jax.nn.sigmoid(jnp.tile(frames, (1, PACKED_HEAD_DIM)))
            from model import TranscriptionHeads
            heads = TranscriptionHeads.from_packed(probs)
            return heads, heads

    rng = np.random.default_rng(0)
    windows = rng.standard_normal((7, 2, 8000)).astype(np.float32)
    ref_probs, ref_stitched, ref_dpf = infer_module.predict_and_stitch(FakeModel(), None, windows, 0.5, overlap=0.1)
    probs, stitched, dpf = evaluate_module.predict_and_stitch(FakeModel(), None, windows, 0.5, overlap=0.1, batch_size=3)
    assert dpf == pytest.approx(ref_dpf)
    np.testing.assert_allclose(probs, np.asarray(ref_probs), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(stitched, ref_stitched, rtol=1e-6, atol=1e-6)


def test_evaluate_dataset_smoke_and_json_output(tmp_path, monkeypatch):
    # Create a tiny synthetic WAV + CSV dataset (2 seconds, 16 kHz)
    sr = 16000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    wave = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([wave, wave], axis=1)
    sf.write(str(tmp_path / "clip1.wav"), stereo, sr)
    (tmp_path / "clip1.csv").write_text(
        "time,duration,key,velocity\n"
        "0.20,0.60,69,0.7\n"
        "1.00,0.50,60,0.8\n",
        encoding="utf-8",
    )

    dpf = 0.02  # 50 fps -> 250 frames for 5s window

    def fake_predict_and_stitch(model, state, windows, window_duration, overlap=0.5):
        from labels import NoteEvent, build_factored_targets

        num_frames = int(round(window_duration / dpf))
        probs = build_factored_targets(
            [
                NoteEvent(onset_sec=0.20, offset_sec=0.80, key=69 - 21, velocity=0.7),
                NoteEvent(onset_sec=1.00, offset_sec=1.50, key=60 - 21, velocity=0.8),
            ],
            num_frames=num_frames,
            duration_per_frame=dpf,
        )
        probs = probs[:, :PACKED_HEAD_DIM]
        return probs[None, ...], probs, dpf

    summary, per_sample = evaluate_module.evaluate_dataset(
        model=None,
        state=None,
        dataset_dir=tmp_path,
        overlap=0.5,
        predict_fn=fake_predict_and_stitch,
    )
    assert "clip1" in per_sample
    assert summary.note_onset_f1 == pytest.approx(1.0)
    assert summary.note_onset_offset_f1 == pytest.approx(1.0)
    assert summary.note_onset_offset_velocity_f1 is None
    assert summary.frame_f1 == pytest.approx(1.0)
    assert summary.hit_rate == pytest.approx(1.0)

    # Also exercise factored decode_packed_probs path with real velocities via evaluate_dataset
    summary_vel, _ = evaluate_module.evaluate_dataset(
        model=None,
        state=None,
        dataset_dir=tmp_path,
        overlap=0.5,
        include_velocity=True,
        predict_fn=fake_predict_and_stitch,
    )
    assert summary_vel.note_onset_f1 == pytest.approx(1.0)
    assert summary_vel.note_onset_offset_f1 == pytest.approx(1.0)
    assert summary_vel.note_onset_offset_velocity_f1 == pytest.approx(1.0)

    # Exercise CLI main() with --json-out and --individual
    json_out = tmp_path / "report.json"
    monkeypatch.setattr(evaluate_module, "load_newest_checkpoint", lambda p: (None, None))
    monkeypatch.setattr(evaluate_module, "predict_and_stitch", fake_predict_and_stitch)

    evaluate_module.main([str(tmp_path), "--checkpoint", str(tmp_path), "--individual", "--json-out", str(json_out)])
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["num_samples"] == 1
    assert report["summary"]["note_onset_f1"] == pytest.approx(1.0)
    assert report["summary"]["hit_rate"] == pytest.approx(1.0)


def test_validation_loop_reports_mir_eval_and_hit_rate(monkeypatch):
    """Tiny CPU smoke test verifying train.compute_testset_loss and train() log mir_eval + hit_rate."""
    from labels import DecodedTranscription, NoteEvent, build_factored_targets

    key = jax.random.PRNGKey(0)
    cfg = dict(model_config)
    cfg.update(
        transformer_hidden_dim=4,
        dft_hop_length=5,
        dft_n_fft=64,
        dft_n_bins=16,
        dft_backbone_channels=[4, 8],
        num_transformer_layers=1,
        num_transformer_heads=2,
        attention_size=8,
        transformer_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    rope = precompute_frequencies(cfg["attention_size"], 300)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    model_ens, state_ens = make_ens(jax.random.split(key, 1))

    # Synthetic 1-window factored validation batch (audio len 100 -> 20 frames)
    num_frames = 20
    dpf = train_module.MODEL_AUDIO_LENGTH / float(num_frames)
    ref_note = NoteEvent(onset_sec=2 * dpf, offset_sec=8 * dpf, key=39, velocity=0.75)
    fake_audios = np.zeros((1, 2, 100), dtype=np.float32)
    fake_targets = build_factored_targets([ref_note], num_frames=num_frames, duration_per_frame=dpf)[None, ...]

    monkeypatch.setattr(
        train_module,
        "load_test_set",
        lambda d, nf, sharding, batch_size=32: [("val_song", fake_audios, fake_targets)],
    )
    monkeypatch.setattr(
        infer_module,
        "decode_packed_probs",
        lambda packed, duration_per_frame=0.02, **kw: DecodedTranscription(notes=[ref_note], pedals=[]),
    )

    eval_result = train_module.compute_testset_loss(
        model_ens,
        state_ens,
        rope,
        Path("/nonexistent_val"),
        num_frames,
        key,
        sharding=None,
    )
    assert isinstance(eval_result, dict)
    for required_key in (
        "loss",
        "hit_rate",
        "eventized_diff",
        "phantom_note_diff",
        "missed_note_diff",
        "visualizations",
        "mir_eval",
    ):
        assert required_key in eval_result
    test_loss = eval_result["loss"]
    hit_rate = eval_result["hit_rate"]
    mir_eval_list = eval_result["mir_eval"]
    assert len(mir_eval_list) == 1
    assert mir_eval_list[0].note_onset_f1 == pytest.approx(1.0)
    assert mir_eval_list[0].note_onset_offset_f1 == pytest.approx(1.0)
    assert mir_eval_list[0].frame_f1 == pytest.approx(1.0)
    assert float(hit_rate[0]) == pytest.approx(1.0)
    assert np.isfinite(float(test_loss[0]))

    # Also verify train() logs primary mir_eval metrics + hit_rate to TensorBoard
    import optax
    logged_scalars = {}

    class RecordingWriter:
        def add_scalar(self, tag, value, step):
            logged_scalars[tag] = float(value)
        def add_figure(self, *args, **kwargs):
            pass
        def flush(self):
            pass

    class DummyCheckpointManager:
        def latest_step(self):
            return None
        def should_save(self, step):
            return False

    tx = optax.sgd(0.0)
    opt_state_ens = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(model_ens)
    audio_batch = jnp.zeros((2, 2, 100), dtype=jnp.float32)
    event_batch = jnp.zeros((2, num_frames, MIDI_EVENT_VOCCAB_SIZE), dtype=jnp.float32)

    train_module.train(
        summary_writer=RecordingWriter(),
        model_ensemble=model_ens,
        state_ensemble=state_ens,
        tx=tx,
        data_loader=[(event_batch, audio_batch)],
        opt_state_ensemble=opt_state_ens,
        checkpoint_manager=DummyCheckpointManager(),
        learning_rate_schedule=lambda s: 0.0,
        device_mesh=jax.experimental.mesh_utils.create_device_mesh((len(jax.devices()),)),
        num_model_output_frames=num_frames,
        rope_freqs=rope,
        testset_dirs={"val": Path("/nonexistent_val")},
        minibatch_size=1,
        num_steps=1,
        print_every=1,
        testset_loss_every=1,
        key=key,
    )
    assert logged_scalars["val/val/note_onset_f1"] == pytest.approx(1.0)
    assert logged_scalars["val/val/note_onset_offset_f1"] == pytest.approx(1.0)
    assert logged_scalars["val/val/frame_f1"] == pytest.approx(1.0)
    assert logged_scalars["val/val/hit_rate"] == pytest.approx(1.0)


def test_evaluate_decode_threshold_cli_wiring_validation_and_json_report(tmp_path, monkeypatch):
    """evaluate.py CLI decode threshold flags validate inputs, affect decoding, and appear in JSON."""
    from labels import DecodeConfig, FRAME_SLICE, OFFSET_SLICE, ONSET_SLICE, PACKED_HEAD_DIM, VELOCITY_SLICE

    # 1. Defaults and validation
    default_args = evaluate_module.parse_args([str(tmp_path)])
    assert default_args.onset_threshold is None
    assert default_args.offset_threshold is None
    assert default_args.frame_threshold is None
    default_cfg = evaluate_module.build_decode_config(default_args)
    assert default_cfg == DecodeConfig(
        onset_threshold=0.4,
        offset_threshold=0.35,
        frame_threshold=0.2,
        min_gap_frames=3,
        velocity_readout="peak",
        pedal_extend_threshold=0.6,
        offset_confirm_frame_threshold=0.4,
        offset_confirm_frames=3,
    )
    no_ped_args = evaluate_module.parse_args([str(tmp_path), "--no-pedal-extend"])
    assert evaluate_module.build_decode_config(no_ped_args).pedal_extend_threshold is None
    with pytest.raises(SystemExit):
        evaluate_module.parse_args([str(tmp_path), "--no-pedal-extend", "--pedal-extend-threshold", "0.6"])

    for bad_argv in (
        [str(tmp_path), "--onset-threshold", "0.0"],
        [str(tmp_path), "--onset-threshold", "1.0"],
        [str(tmp_path), "--onset-threshold", "-0.1"],
        [str(tmp_path), "--offset-threshold", "1.2"],
        [str(tmp_path), "--frame-threshold", "nan"],
        [str(tmp_path), "--frame-threshold", "inf"],
    ):
        with pytest.raises(SystemExit):
            evaluate_module.parse_args(bad_argv)

    # 2. Synthetic dataset with a single note whose predicted onset peak is 0.50 and frame prob is 0.55
    sr = 16000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    wave = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    sf.write(str(tmp_path / "clip_thresh.wav"), np.stack([wave, wave], axis=1), sr)
    (tmp_path / "clip_thresh.csv").write_text(
        "time,duration,key,velocity\n0.20,0.60,69,0.7\n",
        encoding="utf-8",
    )

    dpf = 0.02
    key_idx = 69 - 21

    def fake_predict_and_stitch(model, state, windows, window_duration, overlap=0.5):
        num_frames = int(round(window_duration / dpf))
        probs = np.zeros((num_frames, PACKED_HEAD_DIM), dtype=np.float32)
        # Onset peak at frame 10 (0.20s) with confidence 0.50; offset peak at frame 40 (0.80s) with 0.50
        probs[10, ONSET_SLICE.start + key_idx] = 0.50
        probs[40, OFFSET_SLICE.start + key_idx] = 0.50
        probs[10:40, FRAME_SLICE.start + key_idx] = 0.55
        probs[10:40, VELOCITY_SLICE.start + key_idx] = 0.70
        return probs[None, ...], probs, dpf

    # Direct evaluate_dataset wiring: low threshold detects note, high threshold rejects it
    summary_low, _ = evaluate_module.evaluate_dataset(
        model=None,
        state=None,
        dataset_dir=tmp_path,
        decode_config=DecodeConfig(onset_threshold=0.40, offset_threshold=0.40, frame_threshold=0.40),
        predict_fn=fake_predict_and_stitch,
    )
    assert summary_low.note_onset_f1 == pytest.approx(1.0)
    assert summary_low.note_onset_offset_f1 == pytest.approx(1.0)

    summary_high, _ = evaluate_module.evaluate_dataset(
        model=None,
        state=None,
        dataset_dir=tmp_path,
        decode_config=DecodeConfig(onset_threshold=0.70, offset_threshold=0.40, frame_threshold=0.40),
        predict_fn=fake_predict_and_stitch,
    )
    assert summary_high.note_onset_f1 == pytest.approx(0.0)

    # 3. CLI main() end-to-end with default thresholds and custom thresholds written to JSON
    monkeypatch.setattr(evaluate_module, "load_newest_checkpoint", lambda p: (None, None))
    monkeypatch.setattr(evaluate_module, "predict_and_stitch", fake_predict_and_stitch)

    json_default = tmp_path / "report_default.json"
    evaluate_module.main([
        str(tmp_path),
        "--checkpoint", str(tmp_path),
        "--json-out", str(json_default),
    ])
    report_default = json.loads(json_default.read_text(encoding="utf-8"))
    assert report_default["decoder"] == "python"
    assert report_default["decode_config"] == {
        "onset_threshold": pytest.approx(0.4),
        "offset_threshold": pytest.approx(0.35),
        "frame_threshold": pytest.approx(0.2),
        "min_gap_frames": 3,
        "velocity_readout": "peak",
        "pedal_extend_threshold": pytest.approx(0.6),
        "offset_confirm_frame_threshold": pytest.approx(0.4),
        "offset_confirm_frames": 3,
    }
    assert report_default["summary"]["note_onset_f1"] == pytest.approx(1.0)

    json_strict = tmp_path / "report_strict.json"
    evaluate_module.main([
        str(tmp_path),
        "--checkpoint", str(tmp_path),
        "--onset-threshold", "0.75",
        "--offset-threshold", "0.45",
        "--frame-threshold", "0.50",
        "--min-gap-frames", "3",
        "--velocity-readout", "attack_window",
        "--pedal-extend-threshold", "0.60",
        "--json-out", str(json_strict),
    ])
    report_strict = json.loads(json_strict.read_text(encoding="utf-8"))
    assert report_strict["decoder"] == "python"
    assert report_strict["decode_config"] == {
        "onset_threshold": pytest.approx(0.75),
        "offset_threshold": pytest.approx(0.45),
        "frame_threshold": pytest.approx(0.50),
        "min_gap_frames": 3,
        "velocity_readout": "attack_window",
        "pedal_extend_threshold": pytest.approx(0.60),
        "offset_confirm_frame_threshold": pytest.approx(0.4),
        "offset_confirm_frames": 3,
    }
    assert report_strict["summary"]["note_onset_f1"] == pytest.approx(0.0)

    # 4. Direct evaluate_sample / evaluate_dataset callers reject invalid DecodeConfig values
    for bad_cfg in (
        DecodeConfig(onset_threshold=float("nan")),
        DecodeConfig(offset_threshold=0.0),
        DecodeConfig(frame_threshold=1.0),
        DecodeConfig(onset_threshold=float("inf")),
        DecodeConfig(pedal_frame_threshold=-0.2),
        DecodeConfig(min_gap_frames=-1),
        DecodeConfig(velocity_readout="invalid"),
        DecodeConfig(pedal_extend_threshold=0.0),
        DecodeConfig(pedal_extend_threshold=1.0),
        DecodeConfig(offset_confirm_frame_threshold=0.0),
        DecodeConfig(offset_confirm_frame_threshold=1.0),
        DecodeConfig(offset_confirm_frame_threshold=float("nan")),
        DecodeConfig(offset_confirm_frames=-1),
    ):
        with pytest.raises(ValueError):
            evaluate_module.evaluate_sample(
                model=None,
                state=None,
                audio_path=tmp_path / "clip_thresh.wav",
                ref_notes=NoteList.empty(),
                decode_config=bad_cfg,
                predict_fn=fake_predict_and_stitch,
            )
        with pytest.raises(ValueError):
            evaluate_module.evaluate_dataset(
                model=None,
                state=None,
                dataset_dir=tmp_path,
                decode_config=bad_cfg,
                predict_fn=fake_predict_and_stitch,
            )


def test_predict_and_stitch_pads_short_inputs_to_fixed_batch_size(monkeypatch):
    """Short recordings (n_windows < batch_size) pad to fixed batch_size so XLA compiles once."""
    def fake_stitch(all_probs, duration_per_frame, overlap):
        return np.concatenate(list(np.asarray(all_probs)), axis=0)

    monkeypatch.setattr(infer_module, "stitch_output_probs", fake_stitch)
    monkeypatch.setattr(evaluate_module, "stitch_output_probs", fake_stitch)

    observed_batch_shapes = []
    real_predict_window_batch = evaluate_module._predict_window_batch

    def recording_predict_window_batch(model, state, windows, rope_freqs):
        observed_batch_shapes.append(tuple(windows.shape))
        return real_predict_window_batch(model, state, windows, rope_freqs)

    monkeypatch.setattr(evaluate_module, "_predict_window_batch", recording_predict_window_batch)

    class FakeModel:
        def predict(self, state, samples, rope_freqs):
            frames = samples[0, ::100].reshape(20, 4).mean(axis=1, keepdims=True)
            probs = jax.nn.sigmoid(jnp.tile(frames, (1, PACKED_HEAD_DIM)))
            from model import TranscriptionHeads
            heads = TranscriptionHeads.from_packed(probs)
            return heads, heads

    rng = np.random.default_rng(7)
    for n_windows, expected_calls in ((3, 1), (11, 2)):
        observed_batch_shapes.clear()
        windows = rng.standard_normal((n_windows, 2, 8000)).astype(np.float32)
        ref_probs, ref_stitched, ref_dpf = infer_module.predict_and_stitch(
            FakeModel(), None, windows, 0.5, overlap=0.1
        )
        probs, stitched, dpf = evaluate_module.predict_and_stitch(
            FakeModel(), None, windows, 0.5, overlap=0.1, batch_size=8
        )
        assert observed_batch_shapes == [(8, 2, 8000)] * expected_calls
        assert probs.shape[0] == n_windows
        assert dpf == pytest.approx(ref_dpf)
        np.testing.assert_allclose(probs, np.asarray(ref_probs), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(stitched, ref_stitched, rtol=1e-6, atol=1e-6)

    dummy_windows = np.zeros((2, 2, 8000), dtype=np.float32)
    for bad_bs in (0, -2, True):
        with pytest.raises(ValueError):
            evaluate_module.predict_and_stitch(FakeModel(), None, dummy_windows, 0.5, batch_size=bad_bs)


def test_pipelined_eval_workers_bit_identical_to_serial_and_cli_defaults(tmp_path, monkeypatch):
    """eval_workers > 0 matches eval_workers == 0 bit-for-bit on bouncer & MAESTRO datasets."""
    import mido
    from labels import DecodeConfig, NoteEvent, build_factored_targets

    sr = 16000
    dpf = 0.02

    # Build a 4-clip bouncer dataset with varied non-trivial precision/recall/velocity outcomes.
    bouncer_dir = tmp_path / "bouncer"
    bouncer_dir.mkdir()
    clip_specs = [
        ("clip_a", 2.0, [(0.20, 0.80, 60, 0.70), (1.00, 1.50, 64, 0.80)], [(0.20, 0.80, 60, 0.70), (1.00, 1.50, 64, 0.80)]),
        ("clip_b", 2.5, [(0.30, 0.90, 67, 0.65), (1.20, 1.80, 72, 0.90)], [(0.32, 0.88, 67, 0.60), (1.40, 1.80, 72, 0.90)]),
        ("clip_c", 1.8, [(0.10, 0.50, 55, 0.50), (0.70, 1.20, 62, 0.85)], [(0.10, 0.50, 55, 0.50), (0.70, 1.40, 62, 0.85), (1.30, 1.60, 69, 0.40)]),
        ("clip_d", 2.2, [(0.40, 1.00, 65, 0.75)], [(0.40, 1.00, 65, 0.75)]),
    ]
    pred_by_len = {}
    for idx, (name, dur_sec, ref_list, est_list) in enumerate(clip_specs):
        n_samples = int(sr * dur_sec) + idx * 17  # unique sample count identifies each clip deterministically
        t = np.linspace(0.0, dur_sec, n_samples, endpoint=False, dtype=np.float32)
        wave = 0.2 * np.sin(2.0 * np.pi * (220.0 + 40.0 * idx) * t)
        sf.write(str(bouncer_dir / f"{name}.wav"), np.stack([wave, wave], axis=1), sr)
        lines = ["time,duration,key,velocity\n"]
        for onset, offset, midi_k, vel in ref_list:
            lines.append(f"{onset:.3f},{offset - onset:.3f},{midi_k},{vel:.3f}\n")
        (bouncer_dir / f"{name}.csv").write_text("".join(lines), encoding="utf-8")
        pred_by_len[n_samples] = est_list

    observed_batch_sizes = []

    def fake_predict_and_stitch(
        model, state, windows, window_duration, overlap=0.5, batch_size=16, valid_samples=None, sample_rate=None
    ):
        observed_batch_sizes.append(batch_size)
        num_frames = int(round(window_duration / dpf))
        est_list = pred_by_len[int(valid_samples)]
        probs = build_factored_targets(
            [NoteEvent(onset_sec=on, offset_sec=off, key=k - 21, velocity=v) for on, off, k, v in est_list],
            num_frames=num_frames,
            duration_per_frame=dpf,
        )[:, :PACKED_HEAD_DIM]
        return probs[None, ...], probs, dpf

    backends = ["python"]
    try:
        import modelutil as _mu
        if hasattr(_mu, "decode_factored_events_rust"):
            backends.append("rust")
    except ImportError:
        pass

    cfg = DecodeConfig(min_gap_frames=2, velocity_readout="attack_window")
    for backend in backends:
        sum_ser, per_ser = evaluate_module.evaluate_dataset(
            model=None,
            state=None,
            dataset_dir=bouncer_dir,
            batch_size=8,
            eval_workers=0,
            include_velocity=True,
            decode_config=cfg,
            decoder=backend,
            predict_fn=fake_predict_and_stitch,
        )
        sum_par, per_par = evaluate_module.evaluate_dataset(
            model=None,
            state=None,
            dataset_dir=bouncer_dir,
            batch_size=8,
            eval_workers=2,
            include_velocity=True,
            decode_config=cfg,
            decoder=backend,
            predict_fn=fake_predict_and_stitch,
        )
        assert list(per_par.keys()) == list(per_ser.keys()) == [c[0] for c in clip_specs]
        assert per_par == per_ser
        assert sum_par == sum_ser
        assert all(bs == 8 for bs in observed_batch_sizes)

    # Build a tiny 3-piece MAESTRO split and verify eval_workers=0 vs eval_workers=2 parity.
    maestro_dir = tmp_path / "maestro"
    (maestro_dir / "2018").mkdir(parents=True)
    meta_rows = [
        "canonical_composer,canonical_title,split,year,midi_filename,audio_filename,duration\n"
    ]
    for idx, (name, dur_sec, ref_list, _est_list) in enumerate(clip_specs[:3]):
        n_samples = int(sr * dur_sec) + idx * 17
        t = np.linspace(0.0, dur_sec, n_samples, endpoint=False, dtype=np.float32)
        wave = 0.2 * np.sin(2.0 * np.pi * (330.0 + 30.0 * idx) * t)
        wav_rel = f"2018/{name}.wav"
        mid_rel = f"2018/{name}.midi"
        sf.write(str(maestro_dir / wav_rel), np.stack([wave, wave], axis=1), sr)

        mid = mido.MidiFile(ticks_per_beat=500)
        track = mido.MidiTrack()
        mid.tracks.append(track)
        track.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))  # 1000 ticks/sec
        events = []
        for onset, offset, midi_k, vel in ref_list:
            events.append((int(round(onset * 1000)), "note_on", midi_k, max(1, int(round(vel * 127)))))
            events.append((int(round(offset * 1000)), "note_off", midi_k, 0))
        events.sort(key=lambda e: (e[0], 0 if e[1] == "note_off" else 1))
        cur_tick = 0
        for tick, kind, midi_k, vel in events:
            track.append(mido.Message(kind, note=midi_k, velocity=vel, time=tick - cur_tick))
            cur_tick = tick
        mid.save(str(maestro_dir / mid_rel))
        meta_rows.append(f"Composer,Piece {idx},test,2018,{mid_rel},{wav_rel},{dur_sec:.3f}\n")
    (maestro_dir / "maestro-v3.0.0.csv").write_text("".join(meta_rows), encoding="utf-8")

    m_sum_ser, m_per_ser = evaluate_module.evaluate_maestro_split(
        model=None,
        state=None,
        maestro_dir=maestro_dir,
        split="test",
        eval_workers=0,
        include_velocity=True,
        predict_fn=fake_predict_and_stitch,
    )
    m_sum_par, m_per_par = evaluate_module.evaluate_maestro_split(
        model=None,
        state=None,
        maestro_dir=maestro_dir,
        split="test",
        eval_workers=2,
        include_velocity=True,
        predict_fn=fake_predict_and_stitch,
    )
    assert list(m_per_par.keys()) == list(m_per_ser.keys())
    assert m_per_par == m_per_ser
    assert m_sum_par == m_sum_ser

    # Validation for programmatic callers and CLI flags
    for bad_bs in (0, -1, True):
        with pytest.raises(ValueError):
            evaluate_module.evaluate_dataset(None, None, bouncer_dir, batch_size=bad_bs, predict_fn=fake_predict_and_stitch)
    for bad_w in (-1, True):
        with pytest.raises(ValueError):
            evaluate_module.evaluate_dataset(None, None, bouncer_dir, eval_workers=bad_w, predict_fn=fake_predict_and_stitch)

    parsed_default = evaluate_module.parse_args([str(bouncer_dir)])
    assert parsed_default.batch_size == evaluate_module.DEFAULT_EVAL_BATCH_SIZE == 8
    assert parsed_default.eval_workers == 4
    assert parsed_default.precision == "auto"
    for bad_argv in (
        [str(bouncer_dir), "--batch-size", "0"],
        [str(bouncer_dir), "--batch-size", "-4"],
        [str(bouncer_dir), "--eval-workers", "-1"],
    ):
        with pytest.raises(SystemExit):
            evaluate_module.parse_args(bad_argv)

    # CLI main() end-to-end with default --eval-workers=4 and --batch-size=8
    monkeypatch.setattr(evaluate_module, "load_newest_checkpoint", lambda p: (None, None))
    monkeypatch.setattr(evaluate_module, "predict_and_stitch", fake_predict_and_stitch)
    json_out = tmp_path / "pipelined_cli.json"
    evaluate_module.main([
        str(bouncer_dir),
        "--checkpoint", str(bouncer_dir),
        "--batch-size", "8",
        "--include-velocity",
        "--json-out", str(json_out),
    ])
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["num_samples"] == 4
    assert list(report["per_sample"].keys()) == [c[0] for c in clip_specs]
    default_sum_ser, default_per_ser = evaluate_module.evaluate_dataset(
        None, None, bouncer_dir, eval_workers=0, include_velocity=True, predict_fn=fake_predict_and_stitch
    )
    assert report["summary"] == default_sum_ser.to_dict()
    assert report["per_sample"] == {k: v.to_dict() for k, v in default_per_ser.items()}


def test_real_output_sequence_generator_fixed_batch_padding_parity(monkeypatch):
    """Real OutputSequenceGenerator: padding n_windows=3 to batch_size=8 matches batch_size=3 within float32 ULP."""
    def fake_stitch(all_probs, duration_per_frame, overlap):
        return np.concatenate(list(np.asarray(all_probs)), axis=0)

    monkeypatch.setattr(evaluate_module, "stitch_output_probs", fake_stitch)

    cfg = dict(model_config)
    cfg.update(
        transformer_hidden_dim=4,
        dft_hop_length=5,
        dft_n_fft=64,
        dft_n_bins=16,
        dft_backbone_channels=[4, 8],
        num_transformer_layers=1,
        num_transformer_heads=2,
        attention_size=8,
        transformer_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(123))

    rng = np.random.default_rng(123)
    windows = rng.standard_normal((3, 2, 100)).astype(np.float32)

    probs_unpadded, stitched_unpadded, dpf_unpadded = evaluate_module.predict_and_stitch(
        model, state, windows, window_duration=0.4, overlap=0.0, batch_size=3
    )
    probs_padded, stitched_padded, dpf_padded = evaluate_module.predict_and_stitch(
        model, state, windows, window_duration=0.4, overlap=0.0, batch_size=8
    )

    assert probs_padded.shape == probs_unpadded.shape
    assert stitched_padded.shape == stitched_unpadded.shape
    assert dpf_padded == pytest.approx(dpf_unpadded)
    assert np.isfinite(probs_padded).all()
    assert np.isfinite(stitched_padded).all()
    np.testing.assert_allclose(probs_padded, probs_unpadded, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(stitched_padded, stitched_unpadded, rtol=1e-5, atol=1e-5)


def test_runner_accepts_kwarg_snapshot_and_clean_failure_shutdown(tmp_path):
    """Verify positional-only kwarg rejection, mutable-buffer snapshot safety, and fast error cleanup."""
    from labels import NoteEvent, build_factored_targets

    def pos_only_runner(model, state, windows, window_duration, overlap=0.5, batch_size=16, /):
        raise AssertionError("not called")

    def pos_only_with_varkw(batch_size, /, **kwargs):
        raise AssertionError("not called")

    def kw_runner(model, state, windows, window_duration, overlap=0.5, *, batch_size=16):
        raise AssertionError("not called")

    def varkw_runner(model, state, windows, window_duration, **kwargs):
        raise AssertionError("not called")

    assert not evaluate_module._runner_accepts_kwarg(pos_only_runner, "batch_size")
    assert not evaluate_module._runner_accepts_kwarg(pos_only_with_varkw, "batch_size")
    assert evaluate_module._runner_accepts_kwarg(kw_runner, "batch_size")
    assert evaluate_module._runner_accepts_kwarg(varkw_runner, "batch_size")

    sr = 16000
    dpf = 0.02
    dataset_dir = tmp_path / "ds"
    dataset_dir.mkdir()
    clips = [
        ("c0", [(0.20, 0.80, 60, 0.80)]),
        ("c1", [(0.40, 1.00, 64, 0.70)]),
        ("c2", [(0.60, 1.20, 67, 0.90)]),
    ]
    note_by_len = {}
    for idx, (name, notes) in enumerate(clips):
        n_samples = sr * 2 + idx * 13
        t = np.linspace(0.0, 2.0, n_samples, endpoint=False, dtype=np.float32)
        wave = 0.2 * np.sin(2.0 * np.pi * (440.0 + 20.0 * idx) * t)
        sf.write(str(dataset_dir / f"{name}.wav"), np.stack([wave, wave], axis=1), sr)
        lines = ["time,duration,key,velocity\n"]
        for on, off, k, v in notes:
            lines.append(f"{on:.3f},{off - on:.3f},{k},{v:.3f}\n")
        (dataset_dir / f"{name}.csv").write_text("".join(lines), encoding="utf-8")
        note_by_len[n_samples] = notes

    # Predictor that mutates a single shared output buffer in-place across consecutive pieces.
    shared_buf = np.zeros((250, PACKED_HEAD_DIM), dtype=np.float32)

    def mutating_predict(model, state, windows, window_duration, overlap=0.5, valid_samples=None):
        shared_buf.fill(0.0)
        notes = note_by_len[int(valid_samples)]
        built = build_factored_targets(
            [NoteEvent(onset_sec=on, offset_sec=off, key=k - 21, velocity=v) for on, off, k, v in notes],
            num_frames=shared_buf.shape[0],
            duration_per_frame=dpf,
        )[:, :PACKED_HEAD_DIM]
        shared_buf[:] = built
        return shared_buf[None, ...], shared_buf, dpf

    sum_ser, per_ser = evaluate_module.evaluate_dataset(
        None, None, dataset_dir, eval_workers=0, predict_fn=mutating_predict
    )
    sum_par, per_par = evaluate_module.evaluate_dataset(
        None, None, dataset_dir, eval_workers=2, predict_fn=mutating_predict
    )
    assert per_par == per_ser
    assert sum_par == sum_ser
    assert sum_par.note_onset_f1 == pytest.approx(1.0)

    # Mid-run failure in predict_fn must fail promptly and cleanly tear down worker pools.
    calls = 0

    def failing_predict(model, state, windows, window_duration, overlap=0.5, valid_samples=None):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("boom during inference")
        return mutating_predict(model, state, windows, window_duration, overlap=overlap, valid_samples=valid_samples)

    with pytest.raises(RuntimeError, match="boom during inference"):
        evaluate_module.evaluate_dataset(
            None, None, dataset_dir, eval_workers=2, predict_fn=failing_predict
        )


def test_subprocess_evaluate_py_spawned_workers_never_import_jax(tmp_path):
    """Running `python evaluate.py ... --eval-workers 2` must NOT import JAX in spawned scoring workers."""
    import os
    import subprocess
    import orbax.checkpoint as ocp
    from model import get_model_metadata

    repo_root = Path(__file__).resolve().parent.parent
    sr = 16000

    # Save a tiny real OutputSequenceGenerator checkpoint so `python evaluate.py` runs end-to-end.
    cfg = dict(model_config)
    cfg.update(
        transformer_hidden_dim=4,
        dft_hop_length=320,
        dft_n_fft=64,
        dft_n_bins=16,
        dft_backbone_channels=[4, 8],
        num_transformer_layers=1,
        num_transformer_heads=2,
        attention_size=8,
        transformer_dropout_rate=0.0,
        sdd_rate=0.0,
    )

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    ens, st = make_ens(jnp.stack([jax.random.PRNGKey(0)]))
    ckpt_dir = tmp_path / "ckpt"
    mgr = ocp.CheckpointManager(
        ckpt_dir,
        item_names=("params", "state"),
        metadata=get_model_metadata(cfg),
    )
    mgr.save(
        step=1,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(eqx.filter(ens, eqx.is_inexact_array)),
            state=ocp.args.StandardSave(st),
        ),
    )
    mgr.wait_until_finished()

    # Build a 2-clip dataset so `--eval-workers 2` actually spawns worker processes.
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    for idx in range(2):
        t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
        wave = 0.2 * np.sin(2.0 * np.pi * (440.0 + 50.0 * idx) * t)
        sf.write(str(ds_dir / f"clip_{idx}.wav"), np.stack([wave, wave], axis=1), sr)
        (ds_dir / f"clip_{idx}.csv").write_text(
            "time,duration,key,velocity\n0.20,0.40,60,0.80\n",
            encoding="utf-8",
        )

    audit_dir = tmp_path / "worker_audit"
    audit_dir.mkdir()
    hook_dir = tmp_path / "hook"
    hook_dir.mkdir()
    (hook_dir / "sitecustomize.py").write_text(
        "import atexit, json, multiprocessing, os, pathlib, sys\n"
        "def _record_worker_modules():\n"
        "    if multiprocessing.current_process().name == 'MainProcess':\n"
        "        return\n"
        "    out_dir = os.environ.get('A2M_WORKER_AUDIT_DIR')\n"
        "    if not out_dir:\n"
        "        return\n"
        "    p = pathlib.Path(out_dir) / f'worker_{os.getpid()}.json'\n"
        "    p.write_text(json.dumps({\n"
        "        'pid': os.getpid(),\n"
        "        'jax': 'jax' in sys.modules,\n"
        "        'equinox': 'equinox' in sys.modules,\n"
        "    }), encoding='utf-8')\n"
        "atexit.register(_record_worker_modules)\n",
        encoding="utf-8",
    )

    json_out = tmp_path / "cli_out.json"
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["A2M_WORKER_AUDIT_DIR"] = str(audit_dir)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{hook_dir}{os.pathsep}{repo_root}" + (
        f"{os.pathsep}{existing_pp}" if existing_pp else ""
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "evaluate.py"),
            str(ds_dir),
            "--checkpoint",
            str(ckpt_dir),
            "--batch-size",
            "2",
            "--eval-workers",
            "2",
            "--json-out",
            str(json_out),
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"evaluate.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["num_samples"] == 2
    assert list(report["per_sample"].keys()) == ["clip_0", "clip_1"]

    audit_files = sorted(audit_dir.glob("worker_*.json"))
    assert len(audit_files) >= 1, "Expected at least one spawned worker audit file"
    for audit_file in audit_files:
        info = json.loads(audit_file.read_text(encoding="utf-8"))
        assert info["jax"] is False, f"Spawned worker {info['pid']} imported jax!"
        assert info["equinox"] is False, f"Spawned worker {info['pid']} imported equinox!"


@pytest.mark.parametrize("hang_ext", [".wav", ".aac"])
def test_subprocess_evaluate_py_exits_promptly_when_prefetch_blocked_on_fifo(tmp_path, hang_ext):
    """Blocked I/O prefetch (unread WAV or AAC FIFO) must close pipes, exit promptly, and reap decoders."""
    import os
    import subprocess
    import time
    import orbax.checkpoint as ocp
    from model import get_model_metadata

    if not hasattr(os, "mkfifo"):
        pytest.skip("os.mkfifo unavailable on this platform")

    repo_root = Path(__file__).resolve().parent.parent

    # Save a tiny real checkpoint so `python evaluate.py` runs end-to-end as a CLI subprocess.
    cfg = dict(model_config)
    cfg.update(
        transformer_hidden_dim=4,
        dft_hop_length=320,
        dft_n_fft=64,
        dft_n_bins=16,
        dft_backbone_channels=[4, 8],
        num_transformer_layers=1,
        num_transformer_heads=2,
        attention_size=8,
        transformer_dropout_rate=0.0,
        sdd_rate=0.0,
    )

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    ens, st = make_ens(jnp.stack([jax.random.PRNGKey(1)]))
    ckpt_dir = tmp_path / "ckpt"
    mgr = ocp.CheckpointManager(
        ckpt_dir,
        item_names=("params", "state"),
        metadata=get_model_metadata(cfg),
    )
    mgr.save(
        step=1,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(eqx.filter(ens, eqx.is_inexact_array)),
            state=ocp.args.StandardSave(st),
        ),
    )
    mgr.wait_until_finished()

    # Sample 0: corrupt AAC that fails immediately; Sample 1: unread FIFO that blocks indefinitely.
    ds_dir = tmp_path / f"ds_fifo_{hang_ext.lstrip('.')}"
    ds_dir.mkdir()
    (ds_dir / "00_bad.aac").write_bytes(b"not a valid aac stream")
    (ds_dir / "00_bad.csv").write_text("time,duration,key,velocity\n0.1,0.2,60,0.8\n", encoding="utf-8")
    hang_fifo = ds_dir / f"01_hang{hang_ext}"
    os.mkfifo(hang_fifo)
    (ds_dir / "01_hang.csv").write_text("time,duration,key,velocity\n0.1,0.2,60,0.8\n", encoding="utf-8")

    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(repo_root) + (f"{os.pathsep}{existing_pp}" if existing_pp else "")

    # Must fail, close stdout/stderr pipes, and exit non-zero promptly without leaving orphan decoders.
    proc = subprocess.Popen(
        [
            sys.executable,
            str(repo_root / "evaluate.py"),
            str(ds_dir),
            "--checkpoint",
            str(ckpt_dir),
            "--batch-size",
            "2",
            "--eval-workers",
            "2",
        ],
        cwd=str(repo_root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _stdout, stderr = proc.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise

    assert proc.returncode != 0, "Expected non-zero exit on corrupt AAC input"
    assert any(
        token in stderr
        for token in (
            "ParseSampleRateError",
            "Failed to read sample",
            "LibsndfileError",
            "Format not recognised",
            "Failed to load",
        )
    ), f"Expected audio decode error in stderr (not an unrelated failure), got:\n{stderr}"

    # Verify no orphaned ffprobe/ffmpeg process referencing the FIFO survives after CLI exit.
    hang_token = str(hang_fifo)
    deadline = time.monotonic() + 2.0
    lingering = []
    while True:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, check=True)
        lingering = [
            line.strip()
            for line in ps.stdout.splitlines()
            if hang_token in line and ("ffprobe" in line or "ffmpeg" in line)
        ]
        if not lingering or time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    assert not lingering, f"Orphaned decoder process(es) survived CLI exit: {lingering}"


def test_subprocess_caller_script_importing_evaluate_never_imports_jax_in_workers(tmp_path):
    """External script doing top-level `from evaluate import evaluate_dataset` must not import JAX in workers."""
    import os
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    sr = 16000
    ds_dir = tmp_path / "ds_prog"
    ds_dir.mkdir()
    for idx in range(2):
        t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
        wave = 0.2 * np.sin(2.0 * np.pi * (440.0 + 30.0 * idx) * t)
        sf.write(str(ds_dir / f"s_{idx}.wav"), np.stack([wave, wave], axis=1), sr)
        (ds_dir / f"s_{idx}.csv").write_text(
            "time,duration,key,velocity\n0.20,0.40,60,0.80\n",
            encoding="utf-8",
        )

    audit_dir = tmp_path / "worker_audit_prog"
    audit_dir.mkdir()
    hook_dir = tmp_path / "hook_prog"
    hook_dir.mkdir()
    (hook_dir / "sitecustomize.py").write_text(
        "import atexit, json, multiprocessing, os, pathlib, sys\n"
        "def _record():\n"
        "    if multiprocessing.current_process().name == 'MainProcess':\n"
        "        return\n"
        "    out_dir = os.environ.get('A2M_WORKER_AUDIT_DIR')\n"
        "    if not out_dir:\n"
        "        return\n"
        "    p = pathlib.Path(out_dir) / f'worker_{os.getpid()}.json'\n"
        "    p.write_text(json.dumps({\n"
        "        'pid': os.getpid(),\n"
        "        'jax': 'jax' in sys.modules,\n"
        "        'equinox': 'equinox' in sys.modules,\n"
        "    }), encoding='utf-8')\n"
        "atexit.register(_record)\n",
        encoding="utf-8",
    )

    caller_script = tmp_path / "caller_eval.py"
    caller_script.write_text(
        "import pathlib, sys\n"
        "import numpy as np\n"
        "from evaluate import evaluate_dataset\n"
        "from labels import PACKED_HEAD_DIM\n"
        "def fake_pred(model, state, windows, window_duration, overlap=0.5):\n"
        "    probs = np.zeros((250, PACKED_HEAD_DIM), dtype=np.float32)\n"
        "    return probs[None, ...], probs, 0.02\n"
        "if __name__ == '__main__':\n"
        "    summary, per_sample = evaluate_dataset(\n"
        "        None, None, pathlib.Path(sys.argv[1]), eval_workers=2, predict_fn=fake_pred\n"
        "    )\n"
        "    assert len(per_sample) == 2\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["A2M_WORKER_AUDIT_DIR"] = str(audit_dir)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{hook_dir}{os.pathsep}{repo_root}" + (
        f"{os.pathsep}{existing_pp}" if existing_pp else ""
    )

    proc = subprocess.run(
        [sys.executable, str(caller_script), str(ds_dir)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"caller script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    audit_files = sorted(audit_dir.glob("worker_*.json"))
    assert len(audit_files) >= 1, "Expected at least one spawned worker audit file"
    for audit_file in audit_files:
        info = json.loads(audit_file.read_text(encoding="utf-8"))
        assert info["jax"] is False, f"Spawned worker {info['pid']} imported jax!"
        assert info["equinox"] is False, f"Spawned worker {info['pid']} imported equinox!"


def test_subprocess_mid_pipe_transfer_kill_exits_promptly_without_atexit_hang(tmp_path):
    """Killing an I/O worker mid-pipe-transfer on an error must not hang _ExecutorManagerThread at atexit."""
    import os
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    sr = 16000
    ds_dir = tmp_path / "ds_midpipe"
    ds_dir.mkdir()
    # Clip 0 is tiny (fast complete transfer); Clip 1 is 2.0s (~256 KB stereo float32) to trigger
    # deterministic mid-frame pause inside Connection._send in the worker.
    for name, dur_sec in (("00_small", 0.05), ("01_big", 2.0)):
        t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False, dtype=np.float32)
        wave = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
        sf.write(str(ds_dir / f"{name}.wav"), np.stack([wave, wave], axis=1), sr)

    flag_file = tmp_path / "mid_transfer_started"
    hook_dir = tmp_path / "hook_midpipe"
    hook_dir.mkdir()
    (hook_dir / "sitecustomize.py").write_text(
        "import multiprocessing, os, time\n"
        "flag = os.environ.get('A2M_MIDPIPE_FLAG')\n"
        "if flag:\n"
        "    from multiprocessing.connection import Connection\n"
        "    _orig_send = Connection._send\n"
        "    def _slow_send(self, buf, write=os.write):\n"
        "        if multiprocessing.current_process().name != 'MainProcess' and len(buf) > 50_000:\n"
        "            write(self._handle, buf[:1024])\n"
        "            with open(flag, 'w', encoding='utf-8') as f:\n"
        "                f.write(str(os.getpid()))\n"
        "            time.sleep(30.0)\n"
        "            return\n"
        "        return _orig_send(self, buf, write=write)\n"
        "    Connection._send = _slow_send\n",
        encoding="utf-8",
    )

    runner_script = tmp_path / "run_midpipe.py"
    runner_script.write_text(
        "import os, pathlib, sys, time\n"
        "from eval_metrics import NoteList\n"
        "from evaluate import _evaluate_items\n"
        "if __name__ == '__main__':\n"
        "    ds_dir = pathlib.Path(sys.argv[1])\n"
        "    flag = pathlib.Path(sys.argv[2])\n"
        "    def failing_ref_loader():\n"
        "        deadline = time.monotonic() + 5.0\n"
        "        while not flag.exists() and time.monotonic() < deadline:\n"
        "            time.sleep(0.01)\n"
        "        assert flag.exists(), 'worker never reached mid-transfer pause'\n"
        "        time.sleep(0.1)\n"
        "        raise RuntimeError('ref_loader boom mid-transfer')\n"
        "    items = [\n"
        "        ('00_small', ds_dir / '00_small.wav', failing_ref_loader),\n"
        "        ('01_big', ds_dir / '01_big.wav', lambda: NoteList.empty()),\n"
        "    ]\n"
        "    _evaluate_items(None, None, items, eval_workers=2)\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["A2M_MIDPIPE_FLAG"] = str(flag_file)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{hook_dir}{os.pathsep}{repo_root}" + (
        f"{os.pathsep}{existing_pp}" if existing_pp else ""
    )

    proc = subprocess.run(
        [sys.executable, str(runner_script), str(ds_dir), str(flag_file)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode != 0
    assert "ref_loader boom mid-transfer" in proc.stderr, f"Unexpected stderr:\n{proc.stderr}"
