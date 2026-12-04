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
        offset_confirm_frame_threshold=cfg.offset_confirm_frame_threshold,
        offset_confirm_frames=cfg.offset_confirm_frames,
    )

    assert len(rust_notes) == len(py_dec.notes), (
        f"Note count mismatch for cfg={cfg}: rust={len(rust_notes)} vs py={len(py_dec.notes)}"
    )
    for idx, (pn, rn) in enumerate(zip(py_dec.notes, rust_notes)):
        r_on, r_off, r_key, r_vel = rn
        assert int(r_key) == pn.key, f"note[{idx}] key mismatch: {r_key} vs {pn.key}"
        assert abs(float(r_on) - pn.onset_sec) < 1e-12, (
            f"note[{idx}] onset mismatch for cfg={cfg}: rust={r_on} vs py={pn.onset_sec}"
        )
        assert abs(float(r_off) - pn.offset_sec) < 1e-12, (
            f"note[{idx}] offset mismatch for cfg={cfg}: rust={r_off} vs py={pn.offset_sec}"
        )
        # Rust velocity_norm is f32 while Python computes f64; compare after f32 representation
        assert abs(float(np.float32(r_vel)) - float(np.float32(pn.velocity))) < 1e-6, (
            f"note[{idx}] velocity mismatch for cfg={cfg}: rust={r_vel} vs py={pn.velocity}"
        )

    assert len(rust_pedals) == len(py_dec.pedals), (
        f"Pedal count mismatch for cfg={cfg}: rust={len(rust_pedals)} vs py={len(py_dec.pedals)}"
    )
    for idx, (pp, rp) in enumerate(zip(py_dec.pedals, rust_pedals)):
        r_on, r_off = rp
        assert abs(float(r_on) - pp.onset_sec) < 1e-12, (
            f"pedal[{idx}] onset mismatch: rust={r_on} vs py={pp.onset_sec}"
        )
        assert abs(float(r_off) - pp.offset_sec) < 1e-12, (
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

    # 1. Explicit raw config (min_gap=0, peak, no pedal_extend)
    dec_raw = decode_packed_probs(
        probs,
        duration_per_frame=dpf,
        config=DecodeConfig(min_gap_frames=0, pedal_extend_threshold=None),
    )
    k1_notes = [n for n in dec_raw.notes if n.key == 39]
    assert len(k1_notes) == 2
    # Closes at frame 18 (first low frame of 2-frame dip)
    assert k1_notes[0].offset_sec == pytest.approx(18 * dpf, abs=1e-6)
    # Peak readout reads vel[10] = 0.40
    assert k1_notes[0].velocity == pytest.approx(0.40, abs=1e-6)

    # 2. min_gap_frames=3 bridges 2-frame dip at 18..19 and backdates close to frame 28
    dec_gap = decode_packed_probs(
        probs,
        duration_per_frame=dpf,
        config=DecodeConfig(min_gap_frames=3, pedal_extend_threshold=None),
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
        config=DecodeConfig(min_gap_frames=0, velocity_readout="attack_window", pedal_extend_threshold=None),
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
        modelutil.decode_factored_events_rust(probs, offset_confirm_frame_threshold=0.0)
    with pytest.raises(ValueError):
        modelutil.decode_factored_events_rust(probs, offset_confirm_frame_threshold=1.0)
    with pytest.raises(ValueError):
        modelutil.decode_factored_events_rust(probs, offset_confirm_frames=-1)
    with pytest.raises(ValueError):
        modelutil.decode_factored_events_rust(probs, offset_confirm_frames=True)
    with pytest.raises(ValueError):
        modelutil.decode_factored_events_rust(probs, min_gap_frames=True)
    with pytest.raises(ValueError):
        modelutil.decode_factored_events_rust(probs, offset_confirm_frames=1 << 32)
    with pytest.raises(ValueError):
        modelutil.decode_factored_events_rust(probs, offset_confirm_frames=1.8)
    with pytest.raises(ValueError):
        modelutil.decode_factored_events_rust(probs, offset_confirm_frames=np.array(3))
    with pytest.raises(ValueError):
        modelutil.decode_factored_events_rust(probs, offset_confirm_frame_threshold="0.4")
    with pytest.raises(ValueError):
        modelutil.decode_factored_events_rust(probs, offset_confirm_frame_threshold=np.array(0.4))
    # NumPy scalar int/float values ARE valid scalars and accepted consistently
    modelutil.decode_factored_events_rust(
        probs,
        offset_confirm_frame_threshold=np.float32(0.4),
        offset_confirm_frames=np.int64(3),
    )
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
            "onset_threshold": pytest.approx(0.4),
            "offset_threshold": pytest.approx(0.35),
            "frame_threshold": pytest.approx(0.2),
            "min_gap_frames": 3,
            "velocity_readout": "attack_window",
            "pedal_extend_threshold": pytest.approx(0.60),
            "offset_confirm_frame_threshold": pytest.approx(0.4),
            "offset_confirm_frames": 3,
        }
        # Tail hallucination trimmed + 2-frame dip bridged + pedal extended to 1.40s + velocity accurate
        assert rep["summary"]["note_onset_f1"] == pytest.approx(1.0)
        assert rep["summary"]["note_onset_offset_f1"] == pytest.approx(1.0)
        assert rep["summary"]["note_onset_offset_velocity_f1"] == pytest.approx(1.0)
        assert rep["summary"]["frame_f1"] == pytest.approx(1.0)

    # Python and Rust CLI summaries match identically
    assert reports["python"]["summary"] == reports["rust"]["summary"]


def test_stitch_rejects_uncovered_gaps_and_nonzero_first_start():
    """Regression (P1 #2): reject uncovered interior gaps [0, 5] and non-zero first starts [1, 3]."""
    modelutil = _require_modelutil()
    small = np.zeros((2, 4, 2), dtype=np.float32)

    with pytest.raises(ValueError, match="uncovered gap"):
        modelutil.stitch_probs_with_starts(small, [0, 5], None)
    with pytest.raises(ValueError, match="must be 0"):
        modelutil.stitch_probs_with_starts(small, [1, 3], None)
    # Contiguous adjacent windows [0, 4] with 4-frame windows succeed
    out = modelutil.stitch_probs_with_starts(small, [0, 4], None)
    assert out.shape == (8, 2)


def test_compute_stitch_layout_half_away_from_zero_matches_rust_0_25s():
    """Regression (P2 #3): 0.25 s at 20 ms/frame tie-breaks identically (half-away-from-zero) to Rust."""
    starts, valid_frames = infer_module.compute_stitch_layout(
        num_windows=5,
        frames_per_window=250,
        window_samples=80_000,
        overlap_samples=4_000,  # 0.25 s -> step = 76_000 / 320 = 237.5 frames
        valid_samples=160,  # 0.5 frames -> half-away-from-zero rounds to 1
    )
    assert starts == [0, 238, 475, 713, 950]
    assert valid_frames == 1


def test_f64_threshold_boundary_parity_python_and_rust():
    """Regression (P2 #4): Python & Rust agree at f64 threshold boundaries 0.30000002 and 0.99999999."""
    modelutil = _require_modelutil()
    probs = np.zeros((20, PACKED_HEAD_DIM), dtype=np.float32)
    k = 39
    val = np.float32(0.30000002)
    probs[5, ONSET_OFFSET + k] = val
    probs[5:12, FRAME_OFFSET + k] = 0.85
    probs[5:12, VELOCITY_OFFSET + k] = 0.70

    # 1. Exact f64 boundary around np.float32(0.30000002) (= 0.30000001192092896 in f64)
    val_f64 = float(val)
    for thr in (val_f64 - 1e-12, val_f64, val_f64 + 1e-12, 0.30000002):
        cfg = DecodeConfig(onset_threshold=thr)
        _assert_py_rust_parity(probs, 0.02, cfg)

    # 2. High f64 threshold 0.99999999 (rounds to 1.0 in f32, valid in f64!)
    probs_hi = np.zeros((20, PACKED_HEAD_DIM), dtype=np.float32)
    probs_hi[5, ONSET_OFFSET + k] = np.float32(1.0)
    probs_hi[5:12, FRAME_OFFSET + k] = np.float32(1.0)
    probs_hi[5:12, VELOCITY_OFFSET + k] = 0.75
    cfg_hi = DecodeConfig(onset_threshold=0.99999999, frame_threshold=0.99999999)
    _assert_py_rust_parity(probs_hi, 0.02, cfg_hi)
    rust_notes, _ = modelutil.decode_factored_events_rust(
        probs_hi, duration_per_frame=0.02, onset_threshold=0.99999999, frame_threshold=0.99999999
    )
    assert len(rust_notes) == 1


def test_repedal_boundary_jitter_vs_syncopated_and_in_pedal_parity():
    """Verify re-pedal chaining guard with full Python <-> Rust parity:
    1. Shared boundary [0, 4) / [4, 14): note starting at 1 (< 4) and ending at 4 does NOT chain into [4, 14).
    2. Small jitter past ped_2.onset (0.5 frames = 10 ms at 50 fps): note ending at 4.5 does NOT chain.
    3. Legitimate syncopated pedaling: note starting at 2 (< 4) and ringing to 6 (> 4 + REPEDAL_GUARD_FRAMES)
       DOES extend through ped_2 release (14).
    4. Short note struck AT ped_2.onset (4..5, onset >= ped_2.onset) DOES extend to 14.
    """
    dpf = 0.02
    probs = np.zeros((20, PACKED_HEAD_DIM), dtype=np.float32)

    # Adjacent pedals [0, 4) and [4, 14) via re-pedal onset peak at frame 4
    probs[0, PEDAL_OFFSET] = 0.95
    probs[4, PEDAL_OFFSET] = 0.95
    probs[14, PEDAL_OFFSET + 1] = 0.95
    probs[0:14, PEDAL_OFFSET + 2] = 0.85

    # 1. Key 39: shared boundary [1, 4) -> must stay at 4.0 (NOT chain to 14.0)
    k_shared = 39
    probs[1, ONSET_OFFSET + k_shared] = 0.95
    probs[1:4, FRAME_OFFSET + k_shared] = 0.90
    probs[1:4, VELOCITY_OFFSET + k_shared] = 0.70

    # 2. Key 41: 10 ms (0.5 frame) jitter past ped_2.onset -> offset peak at 4 with +0.5 shift -> 4.5 -> must NOT chain!
    k_jitter = 41
    probs[1, ONSET_OFFSET + k_jitter] = 0.95
    probs[1:6, FRAME_OFFSET + k_jitter] = 0.90
    probs[1:6, VELOCITY_OFFSET + k_jitter] = 0.70
    probs[3, OFFSET_OFFSET + k_jitter] = 0.10
    probs[4, OFFSET_OFFSET + k_jitter] = 0.90
    probs[5, OFFSET_OFFSET + k_jitter] = 0.89  # positive parabolic shift -> +0.49f (~4.49)

    # 3. Key 43: legitimate syncopated pedaling (onset=2 < 4, offset=7 > 4 + 1.0) -> MUST extend to 14.0!
    k_sync = 43
    probs[2, ONSET_OFFSET + k_sync] = 0.95
    probs[2:7, FRAME_OFFSET + k_sync] = 0.90
    probs[2:7, VELOCITY_OFFSET + k_sync] = 0.70

    # 4. Key 45: short note struck AT ped_2.onset (onset=4, offset=5) -> MUST extend to 14.0!
    k_at_ped = 45
    probs[4, ONSET_OFFSET + k_at_ped] = 0.95
    probs[4:5, FRAME_OFFSET + k_at_ped] = 0.90
    probs[4:5, VELOCITY_OFFSET + k_at_ped] = 0.70

    cfg = DecodeConfig(min_gap_frames=1, pedal_extend_threshold=0.60)
    _assert_py_rust_parity(probs, dpf, cfg)
    dec = decode_packed_probs(probs, duration_per_frame=dpf, config=cfg)
    assert len(dec.pedals) == 2
    assert dec.pedals[0].offset_sec == pytest.approx(4 * dpf, abs=1e-5)
    assert dec.pedals[1].onset_sec == pytest.approx(4 * dpf, abs=1e-5)
    assert dec.pedals[1].offset_sec == pytest.approx(14 * dpf, abs=1e-5)

    by_key = {n.key: n for n in dec.notes}
    assert by_key[k_shared].offset_sec == pytest.approx(4.0 * dpf, abs=1e-5)
    assert 4.3 * dpf < by_key[k_jitter].offset_sec < 4.6 * dpf
    assert by_key[k_sync].offset_sec == pytest.approx(14.0 * dpf, abs=1e-5)
    assert by_key[k_at_ped].offset_sec == pytest.approx(14.0 * dpf, abs=1e-5)

    # 5. Isolated single pedal hold [10, 20): detached note released 0.2f into pedal is NOT dragged,
    #    while legitimate syncopated note ringing 2.0f into the isolated pedal IS extended to 20.
    probs_iso = np.zeros((25, PACKED_HEAD_DIM), dtype=np.float32)
    probs_iso[10, PEDAL_OFFSET] = 0.95
    probs_iso[20, PEDAL_OFFSET + 1] = 0.95
    probs_iso[10:20, PEDAL_OFFSET + 2] = 0.90

    # Detached upbeat note [4, 10.2): offset peak at 10 with slight positive shift (~10.2) -> stays ~10.2
    k_det = 39
    probs_iso[4, ONSET_OFFSET + k_det] = 0.95
    probs_iso[4:12, FRAME_OFFSET + k_det] = 0.90
    probs_iso[4:12, VELOCITY_OFFSET + k_det] = 0.70
    probs_iso[9, OFFSET_OFFSET + k_det] = 0.40
    probs_iso[10, OFFSET_OFFSET + k_det] = 0.90
    probs_iso[11, OFFSET_OFFSET + k_det] = 0.60

    # Syncopated note [4, 12.0): rings 2.0 frames into isolated pedal [10, 20) -> extended to 20.0!
    k_iso_sync = 43
    probs_iso[4, ONSET_OFFSET + k_iso_sync] = 0.95
    probs_iso[4:12, FRAME_OFFSET + k_iso_sync] = 0.90
    probs_iso[4:12, VELOCITY_OFFSET + k_iso_sync] = 0.70

    _assert_py_rust_parity(probs_iso, dpf, cfg)
    dec_iso = decode_packed_probs(probs_iso, duration_per_frame=dpf, config=cfg)
    iso_by_key = {n.key: n for n in dec_iso.notes}
    assert 10.0 * dpf < iso_by_key[k_det].offset_sec < 10.5 * dpf
    assert iso_by_key[k_iso_sync].offset_sec == pytest.approx(20.0 * dpf, abs=1e-5)


def test_pedal_decoder_no_phantom_reopen_and_non_overlapping_parity():
    """Verify Fix 2 in Python and Rust:
    1. After explicit p_offset_peaks closes an active pedal while p_frame stays high,
       do NOT reopen via the inactive frame-only branch until p_frame drops below
       threshold OR a fresh p_onset_peaks triggers.
    2. Emitted pedal intervals are guaranteed monotonically non-overlapping even when
       the frame-only branch opens 1 frame before a negatively shifted p_onset_peaks.
    3. NaN pedal-frame values neither clear reopen suppression nor close an active pedal.
    """
    dpf = 0.02

    # Case 1: phantom reopening suppression + recovery via frame drop and fresh onset
    probs = np.zeros((32, PACKED_HEAD_DIM), dtype=np.float32)
    probs[2, PEDAL_OFFSET] = 0.90
    probs[2:14, PEDAL_OFFSET + 2] = 0.85
    probs[10, PEDAL_OFFSET + 1] = 0.90  # closes while p_frame[10..14] stays 0.85
    # Frames 14..15 drop to 0.0 -> clears suppression
    probs[16:28, PEDAL_OFFSET + 2] = 0.85
    probs[20, PEDAL_OFFSET + 1] = 0.90  # closes while p_frame stays 0.85
    probs[22, PEDAL_OFFSET] = 0.90  # fresh onset peak re-opens immediately
    probs[27, PEDAL_OFFSET + 1] = 0.90

    cfg = DecodeConfig()
    _assert_py_rust_parity(probs, dpf, cfg)
    dec = decode_packed_probs(probs, duration_per_frame=dpf, config=cfg)
    assert len(dec.pedals) == 3
    assert dec.pedals[0].onset_sec == pytest.approx(2 * dpf, abs=1e-5)
    assert dec.pedals[0].offset_sec == pytest.approx(10 * dpf, abs=1e-5)
    assert dec.pedals[1].onset_sec == pytest.approx(16 * dpf, abs=1e-5)
    assert dec.pedals[1].offset_sec == pytest.approx(20 * dpf, abs=1e-5)
    assert dec.pedals[2].onset_sec == pytest.approx(22 * dpf, abs=1e-5)
    assert dec.pedals[2].offset_sec == pytest.approx(27 * dpf, abs=1e-5)

    # Case 2: frame-only open at t=10 followed by negatively shifted p_onset_peaks at t=11
    probs2 = np.zeros((25, PACKED_HEAD_DIM), dtype=np.float32)
    probs2[10, PEDAL_OFFSET] = 0.75
    probs2[11, PEDAL_OFFSET] = 0.80  # local peak with negative parabolic shift (~10.65)
    probs2[12, PEDAL_OFFSET] = 0.30
    probs2[20, PEDAL_OFFSET + 1] = 0.95
    probs2[10:20, PEDAL_OFFSET + 2] = 0.85

    _assert_py_rust_parity(probs2, dpf, cfg)
    dec2 = decode_packed_probs(probs2, duration_per_frame=dpf, config=cfg)
    assert len(dec2.pedals) == 2
    assert dec2.pedals[0].onset_sec == pytest.approx(10.0 * dpf, abs=1e-5)
    assert dec2.pedals[0].offset_sec == pytest.approx(11.0 * dpf, abs=1e-5)
    assert dec2.pedals[1].onset_sec == pytest.approx(11.0 * dpf, abs=1e-5)
    assert dec2.pedals[1].offset_sec == pytest.approx(20.0 * dpf, abs=1e-5)

    # Case 3: NaN pedal-frame neither clears reopen suppression nor prematurely closes an active pedal
    probs_nan = np.zeros((8, PACKED_HEAD_DIM), dtype=np.float32)
    probs_nan[1, PEDAL_OFFSET] = 0.90
    probs_nan[2, PEDAL_OFFSET + 1] = 0.90
    probs_nan[:, PEDAL_OFFSET + 2] = np.array([0.0, 0.9, 0.9, np.nan, 0.9, 0.9, 0.9, 0.0], dtype=np.float32)
    _assert_py_rust_parity(probs_nan, dpf, cfg)
    dec_nan = decode_packed_probs(probs_nan, duration_per_frame=dpf, config=cfg)
    assert len(dec_nan.pedals) == 1
    assert dec_nan.pedals[0].onset_sec == pytest.approx(1.0 * dpf, abs=1e-5)
    assert dec_nan.pedals[0].offset_sec == pytest.approx(2.0 * dpf, abs=1e-5)

    probs_nan2 = np.zeros((6, PACKED_HEAD_DIM), dtype=np.float32)
    probs_nan2[1, PEDAL_OFFSET] = 0.90
    probs_nan2[:, PEDAL_OFFSET + 2] = np.array([0.0, 0.9, 0.9, np.nan, 0.9, 0.0], dtype=np.float32)
    _assert_py_rust_parity(probs_nan2, dpf, cfg)
    dec_nan2 = decode_packed_probs(probs_nan2, duration_per_frame=dpf, config=cfg)
    assert len(dec_nan2.pedals) == 1
    assert dec_nan2.pedals[0].onset_sec == pytest.approx(1.0 * dpf, abs=1e-5)
    assert dec_nan2.pedals[0].offset_sec == pytest.approx(5.0 * dpf, abs=1e-5)


def test_unified_default_decode_config_python_rust_omitted_args_parity():
    """Verify omitted-argument defaults match identically across Python DecodeConfig() and Rust PyO3,
    and inspect.signature() exposes usable default values.
    """
    import inspect

    modelutil = _require_modelutil()
    dpf = 0.02
    probs = _build_rich_stress_probs(120)

    py_dec = decode_packed_probs(probs, duration_per_frame=dpf)
    rust_notes, rust_pedals = modelutil.decode_factored_events_rust(probs, duration_per_frame=dpf)
    assert len(rust_notes) == len(py_dec.notes)
    for pn, (r_on, r_off, r_key, r_vel) in zip(py_dec.notes, rust_notes):
        assert int(r_key) == pn.key
        assert abs(float(r_on) - pn.onset_sec) < 1e-5
        assert abs(float(r_off) - pn.offset_sec) < 1e-5
        assert abs(float(r_vel) - pn.velocity) < 1e-5
    assert len(rust_pedals) == len(py_dec.pedals)
    for pp, (r_on, r_off) in zip(py_dec.pedals, rust_pedals):
        assert abs(float(r_on) - pp.onset_sec) < 1e-5
        assert abs(float(r_off) - pp.offset_sec) < 1e-5

    # Reflected inspect.signature() defaults must be directly forwardable (not Ellipsis!)
    sig = inspect.signature(modelutil.decode_factored_events_rust)
    assert sig.parameters["onset_threshold"].default == pytest.approx(0.4)
    assert sig.parameters["pedal_extend_threshold"].default == pytest.approx(0.6)
    assert sig.parameters["offset_confirm_frame_threshold"].default == pytest.approx(0.4)
    assert sig.parameters["offset_confirm_frames"].default == 3
    bound = sig.bind(probs)
    bound.apply_defaults()
    sig_notes, sig_pedals = modelutil.decode_factored_events_rust(*bound.args, **bound.kwargs)
    assert sig_notes == rust_notes
    assert sig_pedals == rust_pedals

    # Explicit pedal_extend_threshold=None & offset_confirm_frame_threshold=None parity
    cfg_no_ext = DecodeConfig(pedal_extend_threshold=None)
    _assert_py_rust_parity(probs, dpf, cfg_no_ext)
    cfg_no_hyst = DecodeConfig(offset_confirm_frame_threshold=None, pedal_extend_threshold=None)
    _assert_py_rust_parity(probs, dpf, cfg_no_hyst)


def test_midi_export_no_double_sustain_by_default_and_pedal_deoverlap(tmp_path, monkeypatch):
    """Verify Fix 4 + real stitcher tail trimming + empty audio handling + phone CLI --no-pedal-extend:
    - write_midi_file(..., pedal_events=...) defensively merges strictly overlapping pedals at exact ticks.
    - infer.py::main and audio_to_midi.py::main omit redundant CC64 events by default (no double sustain),
      emit them when --emit-pedal-cc is passed, trim padded tail frames via the real stitcher, and handle
      empty (2, 0) audio cleanly without crashing on plotting.
    - scripts/eval_phone_mic.py and scripts/eval_phone_noise.py support --no-pedal-extend.
    """
    from types import SimpleNamespace
    import mido
    import audio_to_midi as a2m_module
    from scripts import eval_phone_mic, eval_phone_noise

    # 1. Defensive overlap merge in write_midi_file (verify exact absolute ticks & ordering)
    dpf = 0.02
    notes = [NoteEvent(onset_sec=0.20, offset_sec=0.80, key=39, velocity=0.75)]
    overlapping_pedals = [
        PedalEvent(onset_sec=0.10, offset_sec=0.60, value=1.0),
        PedalEvent(onset_sec=0.40, offset_sec=1.00, value=1.0),  # overlaps first -> merged into [0.10, 1.00]
        PedalEvent(onset_sec=1.00, offset_sec=1.50, value=1.0),  # touching re-pedal -> distinct [1.00, 1.50]
    ]
    midi_ov = tmp_path / "merged_pedals.mid"
    infer_module.write_midi_file(notes, dpf, str(midi_ov), pedal_events=overlapping_pedals)
    abs_tick = 0
    cc64_events = []
    for msg in mido.MidiFile(str(midi_ov)).tracks[0]:
        abs_tick += msg.time
        if msg.type == "control_change" and msg.control == 64:
            cc64_events.append((abs_tick, msg.value))
    # At 120 BPM & 480 ticks/beat (960 ticks/sec): 0.10s=96, 1.00s=960 (release before press!), 1.50s=1440.
    # No premature release at 0.60s (tick 576)!
    assert cc64_events == [(96, 127), (960, 0), (960, 127), (1440, 0)]

    # 2. CLI callers (infer.py and audio_to_midi.py) exercising REAL predict_and_stitch & stitcher:
    wav_path = tmp_path / "sample.wav"
    sr = 16000
    valid_samples = int(sr * 2.0)  # 2.0s -> 100 valid frames (out of 250-frame padded window)
    sf.write(str(wav_path), np.zeros((valid_samples, 2), dtype=np.float32), sr)

    probs = np.zeros((1, 250, PACKED_HEAD_DIM), dtype=np.float32)
    probs[0, 10, ONSET_OFFSET + 39] = 0.95
    probs[0, 10:40, FRAME_OFFSET + 39] = 0.95
    probs[0, 10:40, VELOCITY_OFFSET + 39] = 0.75
    probs[0, 8, PEDAL_OFFSET] = 0.95
    probs[0, 50, PEDAL_OFFSET + 1] = 0.95
    probs[0, 8:50, PEDAL_OFFSET + 2] = 0.90
    # Phantom note in zero-padded tail (frames 180..200) -> must be trimmed by real stitcher!
    probs[0, 180, ONSET_OFFSET + 50] = 0.95
    probs[0, 180:200, FRAME_OFFSET + 50] = 0.95
    probs[0, 180:200, VELOCITY_OFFSET + 50] = 0.80

    monkeypatch.setattr(infer_module, "load_newest_checkpoint", lambda *a, **kw: (None, None))
    monkeypatch.setattr(infer_module, "get_model_sample_rate", lambda m: sr)
    monkeypatch.setattr(infer_module, "_predict_window_batch", lambda m, s, w, r: (None, SimpleNamespace(to_packed=lambda: probs)))
    monkeypatch.setattr(infer_module.modelutil, "load_full_audio", lambda path, s: np.zeros((2, valid_samples), dtype=np.float32))
    monkeypatch.setattr(infer_module, "plot_output_probs", lambda *a, **kw: None)
    monkeypatch.setattr(infer_module.plt, "show", lambda *a, **kw: None)

    infer_mid_default = tmp_path / "infer_default.mid"
    infer_module.main([str(wav_path), "--midi", str(infer_mid_default)])
    cc_def = [m for m in mido.MidiFile(str(infer_mid_default)).tracks[0] if m.type == "control_change" and m.control == 64]
    notes_def = [m for m in mido.MidiFile(str(infer_mid_default)).tracks[0] if m.type == "note_on" and m.velocity > 0]
    assert cc_def == []
    assert len(notes_def) == 1

    infer_mid_cc = tmp_path / "infer_with_cc.mid"
    infer_module.main([str(wav_path), "--midi", str(infer_mid_cc), "--emit-pedal-cc"])
    cc_opt = [m for m in mido.MidiFile(str(infer_mid_cc)).tracks[0] if m.type == "control_change" and m.control == 64]
    assert len(cc_opt) == 2

    monkeypatch.setattr(a2m_module, "load_newest_checkpoint", lambda *a, **kw: (None, None))
    monkeypatch.setattr(a2m_module, "get_model_sample_rate", lambda m: sr)
    monkeypatch.setattr(a2m_module.modelutil, "load_full_audio", lambda path, s: np.zeros((2, valid_samples), dtype=np.float32))
    monkeypatch.setattr(a2m_module, "plot_output_probs", lambda *a, **kw: None)
    monkeypatch.setattr(a2m_module.plt, "show", lambda *a, **kw: None)

    a2m_mid_default = tmp_path / "a2m_default.mid"
    a2m_module.main([str(wav_path), str(a2m_mid_default)])
    a2m_cc_def = [m for m in mido.MidiFile(str(a2m_mid_default)).tracks[0] if m.type == "control_change" and m.control == 64]
    a2m_notes_def = [m for m in mido.MidiFile(str(a2m_mid_default)).tracks[0] if m.type == "note_on" and m.velocity > 0]
    assert a2m_cc_def == []
    assert len(a2m_notes_def) == 1  # tail phantom note trimmed by real stitcher!

    a2m_mid_cc = tmp_path / "a2m_with_cc.mid"
    a2m_module.main([str(wav_path), str(a2m_mid_cc), "--emit-pedal-cc"])
    a2m_cc_opt = [m for m in mido.MidiFile(str(a2m_mid_cc)).tracks[0] if m.type == "control_change" and m.control == 64]
    assert len(a2m_cc_opt) == 2

    # 3. Empty (2, 0) audio must not crash on plotting, must not invoke plt.show, and must write valid empty MIDI!
    from audio_to_midi_dataset import plot_output_probs as real_plot_output_probs

    show_calls = []
    monkeypatch.setattr(infer_module.modelutil, "load_full_audio", lambda path, s: np.zeros((2, 0), dtype=np.float32))
    monkeypatch.setattr(a2m_module.modelutil, "load_full_audio", lambda path, s: np.zeros((2, 0), dtype=np.float32))
    monkeypatch.setattr(infer_module, "plot_output_probs", real_plot_output_probs)
    monkeypatch.setattr(a2m_module, "plot_output_probs", real_plot_output_probs)
    monkeypatch.setattr(infer_module.plt, "show", lambda *a, **kw: show_calls.append("infer"))
    monkeypatch.setattr(a2m_module.plt, "show", lambda *a, **kw: show_calls.append("a2m"))

    empty_infer_mid = tmp_path / "empty_infer.mid"
    infer_module.main([str(wav_path), "--midi", str(empty_infer_mid)])
    assert empty_infer_mid.exists()
    assert [m for m in mido.MidiFile(str(empty_infer_mid)).tracks[0] if m.type == "note_on"] == []

    empty_a2m_mid = tmp_path / "empty_a2m.mid"
    a2m_module.main([str(wav_path), str(empty_a2m_mid)])
    assert empty_a2m_mid.exists()
    assert [m for m in mido.MidiFile(str(empty_a2m_mid)).tracks[0] if m.type == "note_on"] == []
    assert show_calls == []

    # 4. Phone evaluation CLIs expose --no-pedal-extend and reject conflicting flags
    for mod, req_args in (
        (eval_phone_mic, ["--maestro-dir", str(tmp_path), "--rir-dir", str(tmp_path)]),
        (eval_phone_noise, ["--maestro-dir", str(tmp_path), "--distractor-dir", str(tmp_path)]),
    ):
        p = mod.build_arg_parser()
        ns_def = p.parse_args(req_args)
        assert evaluate_module.build_decode_config(ns_def).pedal_extend_threshold == pytest.approx(0.6)
        ns_off = p.parse_args(req_args + ["--no-pedal-extend"])
        assert evaluate_module.build_decode_config(ns_off).pedal_extend_threshold is None
        with pytest.raises(SystemExit):
            p.parse_args(req_args + ["--no-pedal-extend", "--pedal-extend-threshold", "0.6"])

    # 5. Raw-note validation (apply_sustain=False) in detailed_event_loss disables pedal extension
    from eval_metrics import factored_notes_to_note_list

    raw_notes = [NoteEvent(onset_sec=0.20, offset_sec=0.40, key=39, velocity=0.75)]
    raw_targets = build_factored_targets(
        raw_notes,
        num_frames=60,
        duration_per_frame=dpf,
        pedals=[PedalEvent(onset_sec=0.10, offset_sec=0.80)],
        has_pedal=True,
    )
    raw_refs = factored_notes_to_note_list(raw_notes, include_velocity=True)
    raw_detail = infer_module.detailed_event_loss(
        raw_targets,
        raw_targets,
        duration_per_frame=dpf,
        ref_notes=raw_refs,
        apply_sustain=False,
    )
    assert raw_detail.mir_eval_metrics is not None
    assert raw_detail.mir_eval_metrics.note_onset_offset_f1 == pytest.approx(1.0)
    assert raw_detail.hit_rate == pytest.approx(1.0)


def test_evaluate_sample_routes_352_column_factored_tensors_through_decoder(tmp_path):
    """Regression (P2 #6): 352-column (no pedal) tensors use configurable factored decoder, not legacy extract_events."""
    _require_modelutil()
    from eval_metrics import NoteList

    sr = 16000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    sf.write(str(tmp_path / "no_pedal.wav"), np.stack([0.2 * np.sin(440 * t)] * 2, axis=1), sr)

    dpf = 0.02
    k = 60 - 21
    ref_notes = NoteList.from_midi_notes([[0.20, 0.80]], [60], velocities=[0.80 * 127.0])

    def fake_predict_352(model, state, windows, window_duration, overlap=0.5):
        num_frames = int(round(window_duration / dpf))
        probs = np.zeros((num_frames, VELOCITY_OFFSET + 88), dtype=np.float32)  # 352 cols (no pedal)
        assert probs.shape[1] == 352
        probs[10, ONSET_OFFSET + k] = 0.95
        probs[10:40, FRAME_OFFSET + k] = 0.92
        probs[10:40, VELOCITY_OFFSET + k] = 0.80
        # 2-frame dip at 20..21 — ONLY bridged if DecodeConfig(min_gap_frames=3) is honored!
        probs[20:22, FRAME_OFFSET + k] = 0.10
        # Early onset vel dip — ONLY fixed if velocity_readout='attack_window' is honored!
        probs[10, FRAME_OFFSET + k] = 0.15
        probs[10, VELOCITY_OFFSET + k] = 0.20
        return probs[None, ...], probs, dpf

    cfg = DecodeConfig(min_gap_frames=3, velocity_readout="attack_window")
    for backend in ("python", "rust"):
        m = evaluate_module.evaluate_sample(
            model=None,
            state=None,
            audio_path=tmp_path / "no_pedal.wav",
            ref_notes=ref_notes,
            include_velocity=True,
            decode_config=cfg,
            decoder=backend,
            predict_fn=fake_predict_352,
        )
        assert m.note_onset_f1 == pytest.approx(1.0)
        assert m.note_onset_offset_f1 == pytest.approx(1.0)
        assert m.note_onset_offset_velocity_f1 == pytest.approx(1.0)


def test_pyo3_handles_unaligned_and_non_element_strided_numpy_views():
    """Regression (P2 #7): unaligned buffers and non-element-multiple/negative strides work safely in PyO3."""
    modelutil = _require_modelutil()
    probs = _build_rich_stress_probs(120)
    dpf = 0.02

    # 1. Truly unaligned buffer (offset by +1 byte so ctypes.data % 4 == 1)
    raw = bytearray(1 + probs.nbytes)
    raw[1 : 1 + probs.nbytes] = probs.tobytes()
    unaligned_2d = np.frombuffer(raw, dtype=np.float32, count=probs.size, offset=1).reshape(probs.shape)
    assert unaligned_2d.ctypes.data % 4 == 1

    expected_notes, expected_pedals = modelutil.decode_factored_events_rust(
        probs,
        duration_per_frame=dpf,
        min_gap_frames=3,
        velocity_readout="attack_window",
        pedal_extend_threshold=0.60,
    )
    got_notes, got_pedals = modelutil.decode_factored_events_rust(
        unaligned_2d,
        duration_per_frame=dpf,
        min_gap_frames=3,
        velocity_readout="attack_window",
        pedal_extend_threshold=0.60,
    )
    assert got_notes == expected_notes
    assert got_pedals == expected_pedals
    assert modelutil.extract_events(unaligned_2d) == modelutil.extract_events(probs)
    assert modelutil.extract_factored_events(unaligned_2d) == modelutil.extract_factored_events(probs)

    # 2. Negative-strided view (reversed time axis)
    rev_view = probs[::-1]
    assert rev_view.strides[0] < 0
    assert modelutil.decode_factored_events_rust(rev_view, duration_per_frame=dpf) == (
        modelutil.decode_factored_events_rust(np.ascontiguousarray(rev_view), duration_per_frame=dpf)
    )

    # 3. Unaligned + non-element-multiple byte-strided 3D view for stitch_probs & stitch_probs_with_starts
    w3 = np.stack([probs[:20], probs[15:35]], axis=0)  # (2, 20, 355)
    raw3 = bytearray(1 + w3.nbytes + 16)
    raw3[1 : 1 + w3.nbytes] = w3.tobytes()
    unaligned_3d = np.frombuffer(raw3, dtype=np.float32, count=w3.size, offset=1).reshape(w3.shape)
    assert unaligned_3d.ctypes.data % 4 == 1

    ref_stitched = modelutil.stitch_probs_with_starts(w3, [0, 15], 32)
    got_stitched = modelutil.stitch_probs_with_starts(unaligned_3d, [0, 15], 32)
    np.testing.assert_array_equal(got_stitched, ref_stitched)
    np.testing.assert_array_equal(
        modelutil.stitch_probs(unaligned_3d, 0.10, dpf, valid_frames=32),
        modelutil.stitch_probs(w3, 0.10, dpf, valid_frames=32),
    )

    # Non-element-multiple byte stride (stride = 5 bytes per row for a (2, 4, 1) view)
    buf_odd = bytearray(64)
    for w in range(2):
        for f in range(4):
            off = w * 25 + f * 5
            buf_odd[off : off + 4] = np.float32(w * 10 + f).tobytes()
    odd_strided = np.lib.stride_tricks.as_strided(
        np.frombuffer(buf_odd, dtype=np.float32, count=1),
        shape=(2, 4, 1),
        strides=(25, 5, 4),
    )
    assert odd_strided.strides[1] % 4 != 0
    np.testing.assert_array_equal(
        modelutil.stitch_probs_with_starts(odd_strided, [0, 2], None),
        modelutil.stitch_probs_with_starts(np.ascontiguousarray(odd_strided), [0, 2], None),
    )


def test_offset_confirm_hysteresis_edge_cases_python_rust_parity():
    """Verify offset-confirmation hysteresis semantics and exact Python <-> Rust parity:
    1. Spurious mid-note offset peak suppressed when frame stays >= 0.40 over the next 3 frames.
    2. Real short staccato note (2-3 frames) still releases cleanly on time even before a fast re-attack.
    3. Re-attack on same key closes previous note immediately even while frame >= 0.40 and pedal >= 0.60.
    4. NaN / +inf / -inf in the lookahead window never suppress a release (exact parity).
    5. Buffer-end closure: final-frame offset peak accepted; T-2 offset peak with active final frame suppressed to EOF.
    6. Works cleanly with pedal_extend_threshold=None and disables via None or offset_confirm_frames=0.
    """
    dpf = 0.02
    k = 39
    cfg_noped = DecodeConfig(pedal_extend_threshold=None)
    cfg_nohyst = DecodeConfig(pedal_extend_threshold=None, offset_confirm_frame_threshold=None)
    cfg_zero = DecodeConfig(pedal_extend_threshold=None, offset_confirm_frames=0)

    # 1. Spurious mid-note offset peak at frame 10 while frame[11..14] stays 0.85 >= 0.40
    p1 = np.zeros((30, PACKED_HEAD_DIM), dtype=np.float32)
    p1[4, ONSET_OFFSET + k] = 0.90
    p1[4:24, FRAME_OFFSET + k] = 0.85
    p1[4:24, VELOCITY_OFFSET + k] = 0.70
    p1[10, OFFSET_OFFSET + k] = 0.75  # spurious mid-note peak
    p1[24, OFFSET_OFFSET + k] = 0.80  # true release

    for cfg in (cfg_noped, cfg_nohyst, cfg_zero):
        _assert_py_rust_parity(p1, dpf, cfg)
    dec1 = decode_packed_probs(p1, duration_per_frame=dpf, config=cfg_noped)
    assert len(dec1.notes) == 1
    assert dec1.notes[0].offset_sec == pytest.approx(24 * dpf, abs=1e-6)
    assert decode_packed_probs(p1, duration_per_frame=dpf, config=cfg_nohyst).notes[0].offset_sec == pytest.approx(
        10 * dpf, abs=1e-6
    )
    assert decode_packed_probs(p1, duration_per_frame=dpf, config=cfg_zero).notes[0].offset_sec == pytest.approx(
        10 * dpf, abs=1e-6
    )

    # 2. Short staccato note (2 frames: 5..7) followed by fast re-attack at frame 9
    p2 = np.zeros((20, PACKED_HEAD_DIM), dtype=np.float32)
    p2[5, ONSET_OFFSET + k] = 0.90
    p2[5:7, FRAME_OFFSET + k] = 0.90
    p2[5:7, VELOCITY_OFFSET + k] = 0.70
    p2[7, OFFSET_OFFSET + k] = 0.85
    p2[8, FRAME_OFFSET + k] = 0.05  # confirms staccato release
    p2[9, ONSET_OFFSET + k] = 0.92
    p2[9:13, FRAME_OFFSET + k] = 0.90
    p2[9:13, VELOCITY_OFFSET + k] = 0.75
    p2[13, OFFSET_OFFSET + k] = 0.85

    _assert_py_rust_parity(p2, dpf, cfg_noped)
    dec2 = decode_packed_probs(p2, duration_per_frame=dpf, config=cfg_noped)
    assert len(dec2.notes) == 2
    assert dec2.notes[0].onset_sec == pytest.approx(5 * dpf, abs=1e-6)
    assert dec2.notes[0].offset_sec == pytest.approx(7 * dpf, abs=1e-6)
    assert dec2.notes[1].onset_sec == pytest.approx(9 * dpf, abs=1e-6)
    assert dec2.notes[1].offset_sec == pytest.approx(13 * dpf, abs=1e-6)

    # 3. Same-key re-attack closes previous note immediately even while frame=0.95 & pedal=0.95
    p3 = np.zeros((25, PACKED_HEAD_DIM), dtype=np.float32)
    p3[2, ONSET_OFFSET + k] = 0.90
    p3[8, ONSET_OFFSET + k] = 0.92
    p3[2:16, FRAME_OFFSET + k] = 0.95
    p3[2:16, VELOCITY_OFFSET + k] = 0.70
    p3[1, PEDAL_OFFSET] = 0.95
    p3[20, PEDAL_OFFSET + 1] = 0.95
    p3[1:20, PEDAL_OFFSET + 2] = 0.95

    _assert_py_rust_parity(p3, dpf, DecodeConfig())
    dec3 = decode_packed_probs(p3, duration_per_frame=dpf, config=DecodeConfig())
    assert len(dec3.notes) == 2
    assert dec3.notes[0].offset_sec == pytest.approx(8 * dpf, abs=1e-6)
    assert dec3.notes[1].onset_sec == pytest.approx(8 * dpf, abs=1e-6)
    assert dec3.notes[1].offset_sec == pytest.approx(20 * dpf, abs=1e-6)

    # 4. NaN / +inf / -inf in lookahead window never suppress close (and match Rust bit-for-bit)
    for bad_val in (np.nan, np.inf, -np.inf):
        p_bad = p1.copy()
        p_bad[12, FRAME_OFFSET + k] = bad_val
        _assert_py_rust_parity(p_bad, dpf, cfg_noped)
        dec_bad = decode_packed_probs(p_bad, duration_per_frame=dpf, config=cfg_noped)
        assert dec_bad.notes[0].offset_sec == pytest.approx(10 * dpf, abs=1e-6)

    # 5. Buffer-end closure (T-1 accepted, T-2 suppressed to EOF when final frame is active)
    p_eof1 = np.zeros((10, PACKED_HEAD_DIM), dtype=np.float32)
    p_eof1[2, ONSET_OFFSET + k] = 0.90
    p_eof1[2:10, FRAME_OFFSET + k] = 0.85
    p_eof1[2:10, VELOCITY_OFFSET + k] = 0.70
    p_eof1[9, OFFSET_OFFSET + k] = 0.80
    _assert_py_rust_parity(p_eof1, dpf, cfg_noped)
    assert decode_packed_probs(p_eof1, duration_per_frame=dpf, config=cfg_noped).notes[0].offset_sec == pytest.approx(
        9 * dpf, abs=1e-6
    )

    p_eof2 = np.zeros((10, PACKED_HEAD_DIM), dtype=np.float32)
    p_eof2[2, ONSET_OFFSET + k] = 0.90
    p_eof2[2:10, FRAME_OFFSET + k] = 0.85
    p_eof2[2:10, VELOCITY_OFFSET + k] = 0.70
    p_eof2[8, OFFSET_OFFSET + k] = 0.80
    _assert_py_rust_parity(p_eof2, dpf, cfg_noped)
    assert decode_packed_probs(p_eof2, duration_per_frame=dpf, config=cfg_noped).notes[0].offset_sec == pytest.approx(
        10 * dpf, abs=1e-6
    )

    # 6. 1-frame-separated re-attack: release peak + low frame at frame 7, new onset at frame 8
    #    with high frame[8..12] must NOT suppress the release at frame 7!
    p_adj = np.zeros((16, PACKED_HEAD_DIM), dtype=np.float32)
    p_adj[4, ONSET_OFFSET + k] = 0.90
    p_adj[4:7, FRAME_OFFSET + k] = 0.90
    p_adj[4:7, VELOCITY_OFFSET + k] = 0.70
    p_adj[7, OFFSET_OFFSET + k] = 0.85
    p_adj[7, FRAME_OFFSET + k] = 0.10
    p_adj[8, ONSET_OFFSET + k] = 0.92
    p_adj[8:12, FRAME_OFFSET + k] = 0.90
    p_adj[8:12, VELOCITY_OFFSET + k] = 0.80
    p_adj[12, OFFSET_OFFSET + k] = 0.85
    _assert_py_rust_parity(p_adj, dpf, cfg_noped)
    dec_adj = decode_packed_probs(p_adj, duration_per_frame=dpf, config=cfg_noped)
    assert len(dec_adj.notes) == 2
    assert dec_adj.notes[0].offset_sec == pytest.approx(7 * dpf, abs=1e-12)
    assert dec_adj.notes[1].onset_sec == pytest.approx(8 * dpf, abs=1e-12)
    assert dec_adj.notes[1].offset_sec == pytest.approx(12 * dpf, abs=1e-12)

    # 7. End-to-end hysteresis + re-pedal interaction ([1, 9) and [10, 22))
    p_rep = np.zeros((26, PACKED_HEAD_DIM), dtype=np.float32)
    p_rep[1, PEDAL_OFFSET] = 0.95
    p_rep[9, PEDAL_OFFSET + 1] = 0.95
    p_rep[1:9, PEDAL_OFFSET + 2] = 0.90
    p_rep[10, PEDAL_OFFSET] = 0.95
    p_rep[22, PEDAL_OFFSET + 1] = 0.95
    p_rep[10:22, PEDAL_OFFSET + 2] = 0.90
    # Key 39 released at 7 with low frame[8] -> closes at 7, extends to 9 (NOT 22)
    p_rep[2, ONSET_OFFSET + 39] = 0.90
    p_rep[2:7, FRAME_OFFSET + 39] = 0.90
    p_rep[2:7, VELOCITY_OFFSET + 39] = 0.70
    p_rep[7, OFFSET_OFFSET + 39] = 0.85
    # Key 41 has spurious blip at 7 while finger stays down through re-pedal until 13 -> extends to 22
    p_rep[2, ONSET_OFFSET + 41] = 0.90
    p_rep[2:13, FRAME_OFFSET + 41] = 0.90
    p_rep[2:13, VELOCITY_OFFSET + 41] = 0.70
    p_rep[7, OFFSET_OFFSET + 41] = 0.85
    _assert_py_rust_parity(p_rep, dpf, DecodeConfig())
    dec_rep = decode_packed_probs(p_rep, duration_per_frame=dpf, config=DecodeConfig())
    by_key = {n.key: n for n in dec_rep.notes}
    assert by_key[39].offset_sec == pytest.approx(9 * dpf, abs=1e-12)
    assert by_key[41].offset_sec == pytest.approx(22 * dpf, abs=1e-12)

    # 8. Non-finite neighbor (-inf) next to accepted offset peak -> finite offset with exact parity
    p_inf = np.zeros((16, PACKED_HEAD_DIM), dtype=np.float32)
    p_inf[3, ONSET_OFFSET + k] = 0.90
    p_inf[3:8, FRAME_OFFSET + k] = 0.90
    p_inf[3:8, VELOCITY_OFFSET + k] = 0.70
    p_inf[8, OFFSET_OFFSET + k] = 0.85
    p_inf[9, OFFSET_OFFSET + k] = -np.inf
    _assert_py_rust_parity(p_inf, dpf, cfg_noped)
    dec_inf = decode_packed_probs(p_inf, duration_per_frame=dpf, config=cfg_noped)
    assert dec_inf.notes[0].offset_sec == pytest.approx(8 * dpf, abs=1e-12)

    # 9. Eval backend validation rejects bool, float, str, 0-d ndarray, and > u32::MAX BEFORE coercion
    from eval_metrics import decode_packed_with_backend

    for bad_cfg in (
        DecodeConfig(offset_confirm_frames=True),  # type: ignore[arg-type]
        DecodeConfig(offset_confirm_frames=1.8),  # type: ignore[arg-type]
        DecodeConfig(offset_confirm_frames=np.array(3)),  # type: ignore[arg-type]
        DecodeConfig(offset_confirm_frames=1 << 32),
        DecodeConfig(offset_confirm_frame_threshold="0.4"),  # type: ignore[arg-type]
        DecodeConfig(offset_confirm_frame_threshold=np.array(0.4)),  # type: ignore[arg-type]
        DecodeConfig(min_gap_frames=True),  # type: ignore[arg-type]
        DecodeConfig(min_gap_frames=np.array(3)),  # type: ignore[arg-type]
        DecodeConfig(min_gap_frames=1 << 32),
    ):
        for backend in ("python", "rust"):
            with pytest.raises(ValueError):
                decode_packed_with_backend(p1, duration_per_frame=dpf, config=bad_cfg, decoder=backend)

    # 9b. Scalar normalization parity: Fraction thresholds and np.float32 durations match across backends;
    #     bool durations are rejected everywhere.
    from fractions import Fraction

    p_frac = np.zeros((12, PACKED_HEAD_DIM), dtype=np.float32)
    p_frac[3, ONSET_OFFSET + k] = 0.5
    p_frac[3:8, FRAME_OFFSET + k] = 0.9
    p_frac[3:8, VELOCITY_OFFSET + k] = 0.7
    cfg_frac = DecodeConfig(onset_threshold=Fraction(2**54 + 1, 2**55), pedal_extend_threshold=None)  # type: ignore[arg-type]
    py_frac = decode_packed_with_backend(
        p_frac, duration_per_frame=np.float32(0.02), config=cfg_frac, decoder="python"
    )
    rs_frac = decode_packed_with_backend(
        p_frac, duration_per_frame=np.float32(0.02), config=cfg_frac, decoder="rust"
    )
    assert len(py_frac.notes) == len(rs_frac.notes) == 1
    assert py_frac.notes[0].onset_sec == rs_frac.notes[0].onset_sec
    assert py_frac.notes[0].offset_sec == rs_frac.notes[0].offset_sec
    for backend in ("python", "rust"):
        with pytest.raises(ValueError):
            decode_packed_with_backend(p_frac, duration_per_frame=True, config=cfg_noped, decoder=backend)

    # 10. O(T) worst-case performance & parity with offset_confirm_frames=u32::MAX
    p_long = np.zeros((4000, PACKED_HEAD_DIM), dtype=np.float32)
    p_long[2, ONSET_OFFSET + k] = 0.90
    p_long[2:4000, FRAME_OFFSET + k] = 0.85
    p_long[2:4000, VELOCITY_OFFSET + k] = 0.70
    p_long[4:3998:2, OFFSET_OFFSET + k] = 0.80  # offset peak every other frame
    cfg_max_win = DecodeConfig(pedal_extend_threshold=None, offset_confirm_frames=(1 << 32) - 1)
    _assert_py_rust_parity(p_long, dpf, cfg_max_win)
    assert decode_packed_probs(p_long, duration_per_frame=dpf, config=cfg_max_win).notes[0].offset_sec == pytest.approx(
        4000 * dpf, abs=1e-12
    )

    # 11. All evaluation CLIs (evaluate, eval_phone_mic, eval_phone_noise) support confirmation overrides
    from scripts import eval_phone_mic, eval_phone_noise

    for mod, req_args in (
        (evaluate_module, ["."]),
        (eval_phone_mic, ["--maestro-dir", ".", "--rir-dir", "."]),
        (eval_phone_noise, ["--maestro-dir", ".", "--distractor-dir", "."]),
    ):
        parser = mod.build_arg_parser()
        ns_over = parser.parse_args(
            req_args + ["--offset-confirm-frame-threshold", "0.5", "--offset-confirm-frames", "0"]
        )
        cfg_over = evaluate_module.build_decode_config(ns_over)
        assert cfg_over.offset_confirm_frame_threshold == pytest.approx(0.5)
        assert cfg_over.offset_confirm_frames == 0

