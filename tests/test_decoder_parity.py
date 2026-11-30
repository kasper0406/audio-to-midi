"""Parity and unit tests for the unified Python/Rust decoder, hop-aligned stitching,
valid-length tail trimming, and evaluate.py CLI decoder flags.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import evaluate as evaluate_module
import infer as infer_module
from labels import (
    FRAME_OFFSET,
    OFFSET_OFFSET,
    ONSET_OFFSET,
    PACKED_HEAD_DIM,
    PEDAL_OFFSET,
    VELOCITY_OFFSET,
    DecodeConfig,
    NoteEvent,
    PedalEvent,
    build_factored_targets,
    decode_packed_probs,
)


def _require_modelutil():
    try:
        import modelutil
    except ImportError:
        pytest.skip("Compiled modelutil extension not available")
    if not hasattr(modelutil, "decode_factored_events_rust"):
        pytest.skip("Compiled modelutil.decode_factored_events_rust not available")
    return modelutil


def _assert_py_rust_parity(probs: np.ndarray, dpf: float, cfg: DecodeConfig) -> None:
    modelutil = _require_modelutil()
    py_dec = decode_packed_probs(probs, duration_per_frame=dpf, config=cfg)
    rust_notes, rust_pedals = modelutil.decode_factored_events_rust(
        np.ascontiguousarray(probs, dtype=np.float32),
        duration_per_frame=dpf,
        onset_threshold=cfg.onset_threshold,
        offset_threshold=cfg.offset_threshold,
        frame_threshold=cfg.frame_threshold,
        pedal_onset_threshold=cfg.pedal_onset_threshold,
        pedal_offset_threshold=cfg.pedal_offset_threshold,
        pedal_frame_threshold=cfg.pedal_frame_threshold,
        min_gap_frames=cfg.min_gap_frames,
        velocity_readout=cfg.velocity_readout,
        pedal_extend_threshold=cfg.pedal_extend_threshold,
    )

    assert len(rust_notes) == len(py_dec.notes), (
        f"Note count mismatch for cfg={cfg}: rust={len(rust_notes)} vs py={len(py_dec.notes)}"
    )
    for idx, (pn, rn) in enumerate(zip(py_dec.notes, rust_notes)):
        r_on, r_off, r_key, r_vel = rn
        assert int(r_key) == pn.key, f"note[{idx}] key mismatch: {r_key} vs {pn.key}"
        assert abs(float(r_on) - pn.onset_sec) < 1e-5, (
            f"note[{idx}] onset mismatch for cfg={cfg}: rust={r_on} vs py={pn.onset_sec}"
        )
        assert abs(float(r_off) - pn.offset_sec) < 1e-5, (
            f"note[{idx}] offset mismatch for cfg={cfg}: rust={r_off} vs py={pn.offset_sec}"
        )
        assert abs(float(r_vel) - pn.velocity) < 1e-5, (
            f"note[{idx}] velocity mismatch for cfg={cfg}: rust={r_vel} vs py={pn.velocity}"
        )

    assert len(rust_pedals) == len(py_dec.pedals), (
        f"Pedal count mismatch for cfg={cfg}: rust={len(rust_pedals)} vs py={len(py_dec.pedals)}"
    )
    for idx, (pp, rp) in enumerate(zip(py_dec.pedals, rust_pedals)):
        r_on, r_off = rp
        assert abs(float(r_on) - pp.onset_sec) < 1e-5, (
            f"pedal[{idx}] onset mismatch: rust={r_on} vs py={pp.onset_sec}"
        )
        assert abs(float(r_off) - pp.offset_sec) < 1e-5, (
            f"pedal[{idx}] offset mismatch: rust={r_off} vs py={pp.offset_sec}"
        )


def _build_rich_stress_probs(num_frames: int = 120) -> np.ndarray:
    """Build a synthetic packed (T, 355) probability field exercising every decoder edge case:
    - Asymmetric onset/offset peaks (parabolic sub-frame shifts)
    - 1-frame and 2-frame frame-head dips (bridged by min_gap_frames=2/3)
    - 3-frame gaps (closed & backdated to first low frame even at min_gap_frames=3)
    - Fast repeated notes (2 frames apart) with distinct velocities (tests attack_window capping)
    - Early-peaking onset where frame/velocity ramp up on t+1, t+2 (tests attack_window vs peak)
    - High-confidence sustain pedal [6..65) and medium-confidence pedal [75..105)
    - Same-key re-attack capping pedal extension
    - Track-end active note and track-end 2-frame drop
    - Edge onset peak with inactive frame head (must be ignored)
    """
    probs = np.zeros((num_frames, PACKED_HEAD_DIM), dtype=np.float32)

    # Edge phantom onset at frame 0 (frame inactive -> must be suppressed)
    probs[0, ONSET_OFFSET + 5] = 0.85

    # Key 39: asymmetric onset at 10, velocity ramps up over [10, 11, 12],
    # 2-frame dip at 18..19, true drop at 28..31, re-attack at 45..52
    k1 = 39
    probs[9, ONSET_OFFSET + k1] = 0.35
    probs[10, ONSET_OFFSET + k1] = 0.92
    probs[11, ONSET_OFFSET + k1] = 0.65
    probs[10:28, FRAME_OFFSET + k1] = 0.90
    probs[10:28, VELOCITY_OFFSET + k1] = 0.82
    probs[10, FRAME_OFFSET + k1] = 0.25
    probs[10, VELOCITY_OFFSET + k1] = 0.40
    # 2-frame dip at 18..19
    probs[18:20, FRAME_OFFSET + k1] = 0.12
    # Second note on same key at 45..52 (caps pedal extension of note 1!)
    probs[45, ONSET_OFFSET + k1] = 0.88
    probs[45:52, FRAME_OFFSET + k1] = 0.85
    probs[45:52, VELOCITY_OFFSET + k1] = 0.50
    probs[52, OFFSET_OFFSET + k1] = 0.80

    # Key 50: fast repeated notes only 2 frames apart (60..62 vel=0.30, 62..72 vel=0.95)
    k2 = 50
    probs[60, ONSET_OFFSET + k2] = 0.90
    probs[60:62, FRAME_OFFSET + k2] = 0.95
    probs[60:62, VELOCITY_OFFSET + k2] = 0.30
    probs[62, ONSET_OFFSET + k2] = 0.95
    probs[62:72, FRAME_OFFSET + k2] = 0.95
    probs[62:72, VELOCITY_OFFSET + k2] = 0.95

    # Key 60: 1-frame dip at 82, active until 90, then drops for 2 frames right before track end
    k3 = 60
    probs[78, ONSET_OFFSET + k3] = 0.75
    probs[78:118, FRAME_OFFSET + k3] = 0.80
    probs[78:118, VELOCITY_OFFSET + k3] = 0.65
    probs[82, FRAME_OFFSET + k3] = 0.10
    # Frames 118..119 are 0.0 (2 trailing low frames at end of track)

    # Key 72: active all the way to track end (no trailing low frames)
    k4 = 72
    probs[95, ONSET_OFFSET + k4] = 0.85
    probs[95:120, FRAME_OFFSET + k4] = 0.90
    probs[95:120, VELOCITY_OFFSET + k4] = 0.72

    # Sustain pedal 1: high-confidence (0.85) over [6..65)
    probs[6, PEDAL_OFFSET] = 0.90
    probs[65, PEDAL_OFFSET + 1] = 0.90
    probs[6:65, PEDAL_OFFSET + 2] = 0.85

    # Sustain pedal 2: medium-confidence (0.45) over [75..105) -> active at 0.30, inactive at 0.60!
    probs[75, PEDAL_OFFSET] = 0.85
    probs[105, PEDAL_OFFSET + 1] = 0.85
    probs[75:105, PEDAL_OFFSET + 2] = 0.45

    return probs


def test_python_decoder_min_gap_attack_window_and_pedal_extend_semantics():
    """Verify exact semantics of min_gap_frames, velocity_readout='attack_window', and pedal_extend_threshold."""
    dpf = 0.02
    probs = _build_rich_stress_probs(120)

    # 1. Default config (min_gap=0, peak, no pedal_extend)
    dec_def = decode_packed_probs(probs, duration_per_frame=dpf, config=DecodeConfig())
    k1_notes = [n for n in dec_def.notes if n.key == 39]
    assert len(k1_notes) == 2
    # Closes at frame 18 (first low frame of 2-frame dip)
    assert k1_notes[0].offset_sec == pytest.approx(18 * dpf, abs=1e-6)
    # Peak readout reads vel[10] = 0.40
    assert k1_notes[0].velocity == pytest.approx(0.40, abs=1e-6)

    # 2. min_gap_frames=3 bridges 2-frame dip at 18..19 and backdates close to frame 28
    dec_gap = decode_packed_probs(
        probs,
        duration_per_frame=dpf,
        config=DecodeConfig(min_gap_frames=3),
    )
    k1_gap = [n for n in dec_gap.notes if n.key == 39]
    assert len(k1_gap) == 2
    assert k1_gap[0].offset_sec == pytest.approx(28 * dpf, abs=1e-6)
    # Key 60 dropped at frames 118..119 (end of track) -> backdated to frame 118
    k3_gap = [n for n in dec_gap.notes if n.key == 60]
    assert len(k3_gap) == 1
    assert k3_gap[0].offset_sec == pytest.approx(118 * dpf, abs=1e-6)

    # 3. velocity_readout='attack_window':
    # - Key 39 note 1 weights frames [10, 11, 12] by frame prob (0.25, 0.90, 0.90)
    # - Key 50 fast repeat note 1 (frames [60, 62)) is capped strictly BEFORE frame 62 -> pure 0.30!
    dec_vel = decode_packed_probs(
        probs,
        duration_per_frame=dpf,
        config=DecodeConfig(velocity_readout="attack_window"),
    )
    k1_vel = [n for n in dec_vel.notes if n.key == 39]
    expected_v = (0.25 * 0.40 + 0.90 * 0.82 + 0.90 * 0.82) / (0.25 + 0.90 + 0.90)
    assert k1_vel[0].velocity == pytest.approx(expected_v, abs=1e-6)
    k2_vel = [n for n in dec_vel.notes if n.key == 50]
    assert len(k2_vel) == 2
    assert k2_vel[0].velocity == pytest.approx(0.30, abs=1e-6)
    assert k2_vel[1].velocity == pytest.approx(0.95, abs=1e-6)

    # 4. pedal_extend_threshold=0.60:
    # - Pedal 1 (frame=0.85 >= 0.60) extends key 39 note 1 (ending at 28) -> capped at next same-key onset (45)!
    # - Key 39 note 2 (ending at 52) extends to pedal 1 release (65)!
    # - Pedal 2 (frame=0.45 < 0.60) does NOT extend key 50 note 2 (ending at 72)!
    dec_ped = decode_packed_probs(
        probs,
        duration_per_frame=dpf,
        config=DecodeConfig(min_gap_frames=3, pedal_extend_threshold=0.60),
    )
    k1_ped = [n for n in dec_ped.notes if n.key == 39]
    assert k1_ped[0].offset_sec == pytest.approx(45 * dpf, abs=1e-5)
    assert k1_ped[1].offset_sec == pytest.approx(65 * dpf, abs=1e-5)
    # Returned pedals still use pedal_frame_threshold=0.30 (so both pedals are returned)
    assert len(dec_ped.pedals) == 2


@pytest.mark.parametrize("dpf", [0.02, 0.01])
@pytest.mark.parametrize(
    "thresholds,min_gap,vel_mode,ped_ext",
    list(
        itertools.product(
            [(0.30, 0.30, 0.30), (0.45, 0.25, 0.35)],
            [0, 2, 3],
            ["peak", "attack_window"],
            [None, 0.60],
        )
    ),
)
def test_python_rust_decoder_parity_full_matrix(dpf, thresholds, min_gap, vel_mode, ped_ext):
    """Bit-exact (< 1e-5) parity between Python labels.decode_packed_probs and Rust decode_factored_events_rust."""
    onset_t, offset_t, frame_t = thresholds
    cfg = DecodeConfig(
        onset_threshold=onset_t,
        offset_threshold=offset_t,
        frame_threshold=frame_t,
        min_gap_frames=min_gap,
        velocity_readout=vel_mode,
        pedal_extend_threshold=ped_ext,
    )
    probs = _build_rich_stress_probs(120)
    _assert_py_rust_parity(probs, dpf, cfg)


def test_python_rust_decoder_parity_randomized_dense_probs():
    """Stress-test Python vs Rust parity on randomized multi-key noisy probability fields."""
    rng = np.random.default_rng(2026)
    num_frames = 350
    probs = rng.uniform(0.0, 1.0, size=(num_frames, PACKED_HEAD_DIM)).astype(np.float32)
    # Sparsify onset/offset slightly to create realistic mix of peaks, ties, dips, and pedal holds
    probs[:, ONSET_OFFSET : ONSET_OFFSET + 88] *= (rng.uniform(0.0, 1.0, size=(num_frames, 88)) > 0.75)
    probs[:, OFFSET_OFFSET : OFFSET_OFFSET + 88] *= (rng.uniform(0.0, 1.0, size=(num_frames, 88)) > 0.80)

    for cfg in (
        DecodeConfig(),
        DecodeConfig(
            onset_threshold=0.35,
            offset_threshold=0.40,
            frame_threshold=0.32,
            min_gap_frames=3,
            velocity_readout="attack_window",
            pedal_extend_threshold=0.60,
        ),
        DecodeConfig(
            onset_threshold=0.25,
            offset_threshold=0.50,
            frame_threshold=0.45,
            pedal_frame_threshold=0.35,
            min_gap_frames=2,
            velocity_readout="attack_window",
            pedal_extend_threshold=0.35,
        ),
    ):
        _assert_py_rust_parity(probs, 0.02, cfg)


def test_rust_decoder_input_validation():
    modelutil = _require_modelutil()
    probs = np.zeros((20, PACKED_HEAD_DIM), dtype=np.float32)

    with pytest.raises(ValueError):
        modelutil.decode_factored_events_rust(probs, duration_per_frame=0.0)
    with pytest.raises(ValueError):
        modelutil.decode_factored_events_rust(probs, min_gap_frames=-1)
    with pytest.raises(ValueError):
        modelutil.decode_factored_events_rust(probs, velocity_readout="median")
    with pytest.raises(ValueError):
        modelutil.decode_factored_events_rust(probs, onset_threshold=1.0)
    with pytest.raises(ValueError):
        modelutil.decode_factored_events_rust(probs, pedal_extend_threshold=0.0)
    with pytest.raises(ValueError):
        modelutil.decode_factored_events_rust(probs, pedal_extend_threshold=1.0)
    with pytest.raises(ValueError):
        modelutil.decode_factored_events_rust(np.zeros((20, 90), dtype=np.float32))


def test_hop_aligned_stitching_and_valid_frames_tail_trimming():
    """Verify stitch_probs_with_starts, stitch_probs(..., valid_frames=...), and compute_stitch_layout."""
    modelutil = _require_modelutil()

    # 12.3s audio at 16 kHz -> 196,800 samples, 5.0s window = 80,000 samples, 250 frames/window
    # overlap = 0.5s = 8,000 samples -> step = 72,000 samples = 225 exact frames
    starts, valid_frames = infer_module.compute_stitch_layout(
        num_windows=3,
        frames_per_window=250,
        window_samples=80_000,
        overlap_samples=8_000,
        valid_samples=196_800,
    )
    assert starts == [0, 225, 450]
    assert valid_frames == 615

    # Build 3 windows with exact linear frame index and a fake phantom note in the padded tail (> 615)
    dpf = 0.02
    probs = np.zeros((3, 250, PACKED_HEAD_DIM), dtype=np.float32)
    # Real note at global frame 300..320 (window 1 frames 75..95)
    probs[1, 75, ONSET_OFFSET + 39] = 0.95
    probs[1, 75:95, FRAME_OFFSET + 39] = 0.95
    probs[1, 75:95, VELOCITY_OFFSET + 39] = 0.75
    # Padded-tail hallucination at global frame 650..670 (window 2 frames 200..220)
    probs[2, 200, ONSET_OFFSET + 50] = 0.95
    probs[2, 200:220, FRAME_OFFSET + 50] = 0.95
    probs[2, 200:220, VELOCITY_OFFSET + 50] = 0.80

    stitched_untrimmed = modelutil.stitch_probs(probs, 0.5, dpf)
    assert stitched_untrimmed.shape == (700, PACKED_HEAD_DIM)
    assert len(decode_packed_probs(stitched_untrimmed, duration_per_frame=dpf).notes) == 2

    stitched_trimmed = modelutil.stitch_probs_with_starts(probs, starts, valid_frames)
    assert stitched_trimmed.shape == (615, PACKED_HEAD_DIM)
    # stitch_probs optional kwargs path must match stitch_probs_with_starts bit-for-bit
    stitched_kw = modelutil.stitch_probs(
        probs, 0.5, dpf, valid_frames=valid_frames, window_frame_starts=starts
    )
    np.testing.assert_array_equal(stitched_trimmed, stitched_kw)

    # Tail hallucination is completely eliminated, while real note decodes identically in Python & Rust!
    cfg = DecodeConfig(min_gap_frames=3, velocity_readout="attack_window", pedal_extend_threshold=0.60)
    _assert_py_rust_parity(stitched_trimmed, dpf, cfg)
    dec = decode_packed_probs(stitched_trimmed, duration_per_frame=dpf, config=cfg)
    assert len(dec.notes) == 1
    assert dec.notes[0].key == 39
    assert dec.notes[0].onset_sec == pytest.approx(300 * dpf, abs=1e-5)

    # Validation errors on bad starts / negative valid_frames
    with pytest.raises(ValueError):
        modelutil.stitch_probs_with_starts(probs, [0, 225], None)
    with pytest.raises(ValueError):
        modelutil.stitch_probs_with_starts(probs, [0, 250, 200], None)
    with pytest.raises(ValueError):
        modelutil.stitch_probs_with_starts(probs, [0, 225, 450], -1)


def test_evaluate_cli_new_decoder_flags_rust_backend_and_tail_trimming(tmp_path, monkeypatch):
    """End-to-end test of evaluate.py CLI with --min-gap-frames, --velocity-readout,
    --pedal-extend-threshold, --decoder rust, JSON serialization, and padded-tail trimming.
    """
    _require_modelutil()
    sr = 16000
    dur_sec = 2.0  # 100 valid frames at dpf=0.02 inside a 5.0s (250-frame) padded window
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False, dtype=np.float32)
    wave = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    sf.write(str(tmp_path / "piece.wav"), np.stack([wave, wave], axis=1), sr)
    # Reference note: onset 0.20s, offset extended by sustain pedal to 1.40s, velocity 0.80
    (tmp_path / "piece.csv").write_text(
        "time,duration,key,velocity\n"
        "0.20,1.20,60,0.80\n",
        encoding="utf-8",
    )

    dpf = 0.02
    k = 60 - 21

    def fake_predict_and_stitch(model, state, windows, window_duration, overlap=0.5, **kwargs):
        num_frames = int(round(window_duration / dpf))  # 250 frames (150 frames are zero-padded tail!)
        probs = np.zeros((num_frames, PACKED_HEAD_DIM), dtype=np.float32)
        # Note at frame 10 (0.20s) .. 40 (0.80s) with 2-frame dip at 20..21 and early onset vel dip
        probs[10, ONSET_OFFSET + k] = 0.95
        probs[10:40, FRAME_OFFSET + k] = 0.92
        probs[10:40, VELOCITY_OFFSET + k] = 0.80
        probs[10, FRAME_OFFSET + k] = 0.15
        probs[10, VELOCITY_OFFSET + k] = 0.20
        probs[20:22, FRAME_OFFSET + k] = 0.10
        # High-confidence sustain pedal [8..70) -> extends note offset from 0.80s to 1.40s!
        probs[8, PEDAL_OFFSET] = 0.95
        probs[70, PEDAL_OFFSET + 1] = 0.95
        probs[8:70, PEDAL_OFFSET + 2] = 0.85
        # Phantom false-positive note in the padded tail at frames 180..200 (must be trimmed out!)
        probs[180, ONSET_OFFSET + 50] = 0.95
        probs[180:200, FRAME_OFFSET + 50] = 0.95
        probs[180:200, VELOCITY_OFFSET + 50] = 0.90
        return probs[None, ...], probs, dpf

    # Validate CLI argument rejection
    for bad_argv in (
        [str(tmp_path), "--min-gap-frames", "-1"],
        [str(tmp_path), "--velocity-readout", "invalid"],
        [str(tmp_path), "--pedal-extend-threshold", "0.0"],
        [str(tmp_path), "--pedal-extend-threshold", "1.0"],
        [str(tmp_path), "--decoder", "cpp"],
    ):
        with pytest.raises(SystemExit):
            evaluate_module.parse_args(bad_argv)

    monkeypatch.setattr(evaluate_module, "load_newest_checkpoint", lambda p: (None, None))
    monkeypatch.setattr(evaluate_module, "predict_and_stitch", fake_predict_and_stitch)

    reports = {}
    for backend in ("python", "rust"):
        json_out = tmp_path / f"report_{backend}.json"
        evaluate_module.main([
            str(tmp_path),
            "--checkpoint", str(tmp_path),
            "--include-velocity",
            "--min-gap-frames", "3",
            "--velocity-readout", "attack_window",
            "--pedal-extend-threshold", "0.60",
            "--decoder", backend,
            "--json-out", str(json_out),
        ])
        reports[backend] = json.loads(json_out.read_text(encoding="utf-8"))

    for backend in ("python", "rust"):
        rep = reports[backend]
        assert rep["decoder"] == backend
        assert rep["decode_config"] == {
            "onset_threshold": pytest.approx(0.3),
            "offset_threshold": pytest.approx(0.3),
            "frame_threshold": pytest.approx(0.3),
            "min_gap_frames": 3,
            "velocity_readout": "attack_window",
            "pedal_extend_threshold": pytest.approx(0.60),
        }
        # Tail hallucination trimmed + 2-frame dip bridged + pedal extended to 1.40s + velocity accurate
        assert rep["summary"]["note_onset_f1"] == pytest.approx(1.0)
        assert rep["summary"]["note_onset_offset_f1"] == pytest.approx(1.0)
        assert rep["summary"]["note_onset_offset_velocity_f1"] == pytest.approx(1.0)
        assert rep["summary"]["frame_f1"] == pytest.approx(1.0)

    # Python and Rust CLI summaries match identically
    assert reports["python"]["summary"] == reports["rust"]["summary"]
