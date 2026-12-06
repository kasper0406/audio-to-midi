"""Unit tests for v0.5.0 harmonic-aligned contrast stem, onset recall calibration, and far-field hooks."""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from export import export_model_to_stablehlo
from export_transforms import fp32_input_region_selector, prepare_model_for_coreml_export
from grain_loader import TransformSettings
from infer import change_fp_precision, get_model_attention_size, resolve_checkpoint_model_config
from labels import (
    FRAME_SLICE,
    NUM_PIANO_KEYS,
    ONSET_SLICE,
    PACKED_TARGET_DIM,
    PEDAL_MASK_INDEX,
    VELOCITY_MASK_SLICE,
    VELOCITY_SLICE,
)
from losses import LossOptions, compute_factored_loss_breakdown, validate_loss_options
from model import (
    OutputSequenceGenerator,
    count_model_parameters,
    estimate_model_macs,
    get_model_metadata,
    model_config,
)
from rope import precompute_frequencies
from stems import (
    DEFAULT_HARMONIC_BASE_BINS,
    DEFAULT_HARMONIC_BINS_PER_OCTAVE,
    HarmonicMultiResDFTStem,
    build_harmonic_filterbank,
    count_valid_harmonic_bins,
    harmonic_bin_centers,
    harmonic_bin_shifts,
    resolve_dft_config,
)
import train as train_mod

try:
    import modelutil

    HAS_RUST_FARFIELD = hasattr(modelutil, "transform_events_and_audio") and hasattr(
        modelutil.DatasetTransfromSettings(), "farfield_probability"
    )
except Exception:
    modelutil = None
    HAS_RUST_FARFIELD = False


def _write_pcm16_wav(path: Path, sr: int, samples: np.ndarray) -> None:
    arr = np.asarray(samples, dtype=np.float32)
    pcm = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2").tobytes()
    data_size = len(pcm)
    header = (
        b"RIFF"
        + struct.pack("<I", 36 + data_size)
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16)
        + b"data"
        + struct.pack("<I", data_size)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + pcm)


def _small_harmonic_dual_axis_config(**overrides):
    cfg = dict(model_config)
    cfg.update(
        stem="dft-harmonic",
        backbone="dual-axis",
        sample_rate=16_000,
        dft_n_fft=2048,
        dft_short_n_fft=512,
        dft_hop_length=320,
        harmonic_bins_per_octave=36,
        harmonic_base_bins=264,
        dft_backbone_channels=[16, 24, 32],
        dual_axis_dim=32,
        dual_axis_heads=2,
        num_dual_axis_layers=2,
        dual_axis_ffn_expansion=2.0,
        dual_axis_dropout_rate=0.0,
        dual_axis_max_freq_downsamples=2,
        sdd_rate=0.0,
    )
    cfg.update(overrides)
    return cfg


def test_harmonic_grid_alignment_and_filterbank_invariants():
    centers = harmonic_bin_centers(DEFAULT_HARMONIC_BASE_BINS)
    assert centers.shape == (264,)
    # Piano key k in 0..87 lands at exact bin 3*k + 1 (A0=27.5 Hz, A4=440 Hz, C8=4186.01 Hz)
    assert np.isclose(centers[1], 27.5, rtol=1e-9)
    assert np.isclose(centers[3 * 48 + 1], 440.0, rtol=1e-9)
    assert np.isclose(centers[3 * 87 + 1], 27.5 * (2.0 ** (87.0 / 12.0)), rtol=1e-9)

    shifts = harmonic_bin_shifts((1, 2, 3), DEFAULT_HARMONIC_BINS_PER_OCTAVE)
    assert shifts == (0, 36, 57)

    n_valid = count_valid_harmonic_bins(264 + 57, fmin=27.5, fmax=8000.0, bins_per_octave=36)
    assert n_valid == 296
    ext_centers = harmonic_bin_centers(n_valid)
    assert ext_centers[-1] <= 8000.0
    assert np.isclose(ext_centers[-1], 7902.1328, atol=1e-3)

    fb = build_harmonic_filterbank(
        sample_rate=16_000,
        n_fft=2048,
        n_bins=n_valid,
        fmin=27.5,
        fmax=8000.0,
        bins_per_octave=36,
    )
    assert fb.shape == (296, 1025)
    assert np.all(np.isfinite(fb))
    assert np.all(fb >= 0.0)
    assert np.allclose(fb.sum(axis=-1), 1.0, atol=1e-5)


def test_harmonic_stem_exact_f_2f_3f_slice_alignment_and_fft_conv_parity():
    stem = HarmonicMultiResDFTStem(
        sample_rate=16_000,
        long_n_fft=2048,
        short_n_fft=512,
        hop_length=320,
        out_dim=32,
        preserve_freq=True,
        key=jax.random.PRNGKey(0),
    )
    sr = 16_000
    t = np.arange(80_000, dtype=np.float32) / float(sr)

    # Test three piano notes with pure f, 2f, 3f harmonics placed on separate channels / tones
    for midi_key in (24, 39, 48):  # A2=110 Hz, C4=261.63 Hz, A4=440 Hz
        f0 = 27.5 * (2.0 ** (midi_key / 12.0))
        expected_bin = 3 * midi_key + 1

        # Left channel carries f0 + 2*f0 + 3*f0; right channel carries 2*f0 only
        left = (
            np.sin(2.0 * np.pi * f0 * t)
            + np.sin(2.0 * np.pi * (2.0 * f0) * t)
            + np.sin(2.0 * np.pi * (3.0 * f0) * t)
        ).astype(np.float32)
        right = np.sin(2.0 * np.pi * (2.0 * f0) * t).astype(np.float32)
        stereo = jnp.asarray(np.stack([left, right], axis=0))

        spec_fft = stem.extract_spectrogram(stereo, use_fft=True)
        assert spec_fft.shape == (14, 250, 264)
        assert spec_fft.dtype == jnp.float32

        # Mid-window frame 125:
        # ch 0: long_raw_h1 L -> peak at expected_bin (f0)
        # ch 2: long_raw_h2 L -> 2*f0 aligns onto expected_bin
        # ch 4: long_raw_h3 L -> 3*f0 aligns onto expected_bin
        # ch 3: long_raw_h2 R -> pure 2*f0 tone on right aligns directly onto expected_bin!
        frame = np.asarray(spec_fft[:, 125, :])
        peak_bin = int(np.argmax(frame[3]))
        if 2.0 * f0 >= 300.0:
            assert peak_bin == expected_bin
        else:
            # Below 300 Hz, df = 7.81 Hz > 1/3-semitone bin step so adjacent bins tie closely
            assert abs(peak_bin - expected_bin) <= 1
        assert frame[3, expected_bin] >= 0.99 * float(np.max(frame[3]))
        assert frame[0, expected_bin] > 3.0
        assert frame[2, expected_bin] > 3.0
        assert frame[4, expected_bin] > 3.0
        # Stereo separation intact: R has no fundamental f0 energy at expected_bin in h1
        assert frame[1, expected_bin] < 0.25

    # Verify Conv1d export path matches FFT training path closely
    rng = np.random.default_rng(7)
    rand_stereo = jnp.asarray(rng.normal(scale=0.3, size=(2, 80_000)), dtype=jnp.float32)
    spec_fft = stem.extract_spectrogram(rand_stereo, use_fft=True)
    spec_conv = stem.extract_spectrogram(rand_stereo, use_fft=False)
    assert float(jnp.max(jnp.abs(spec_fft - spec_conv))) < 2e-3


def test_smooth_floor_contrast_silence_roar_faint_gain_and_sustained_note():
    stem = HarmonicMultiResDFTStem(
        sample_rate=16_000,
        long_n_fft=2048,
        short_n_fft=512,
        hop_length=320,
        out_dim=32,
        preserve_freq=True,
        key=jax.random.PRNGKey(1),
    )
    sr = 16_000
    n = 80_000
    t = np.arange(n, dtype=np.float32) / float(sr)

    # 1. Digital silence -> exact 0.0 on BOTH raw and contrast channels
    silence = jnp.zeros((2, n), dtype=jnp.float32)
    spec_sil = np.asarray(stem.extract_spectrogram(silence, use_fft=True))
    assert np.all(spec_sil == 0.0)

    # 2. Very quiet -70 dBFS hiss -> contrast stays strongly suppressed
    rng = np.random.default_rng(123)
    hiss = rng.normal(scale=10.0 ** (-70.0 / 20.0), size=(2, n)).astype(np.float32)
    spec_hiss = np.asarray(stem.extract_spectrogram(jnp.asarray(hiss), use_fft=True))
    hiss_excess = spec_hiss[8:14]
    assert np.mean(hiss_excess == 0.0) > 0.90
    assert float(np.max(hiss_excess)) < 0.5

    # 3. Stationary <500 Hz roar + 0.6s tone burst at A4 (440 Hz) at 0 dB vs -38 dBFS
    raw_noise = rng.normal(size=(2, n)).astype(np.float64)
    # Simple 2-pole lowpass roar (<400 Hz)
    roar = np.zeros_like(raw_noise)
    alpha = 0.08
    for c in range(2):
        y1 = 0.0
        y2 = 0.0
        for i in range(n):
            y1 = alpha * raw_noise[c, i] + (1.0 - alpha) * y1
            y2 = alpha * y1 + (1.0 - alpha) * y2
            roar[c, i] = y2
    roar = roar / (np.sqrt(np.mean(roar ** 2)) + 1e-12)

    burst = np.zeros(n, dtype=np.float64)
    s0, s1 = int(2.0 * sr), int(2.6 * sr)
    burst[s0:s1] = np.sin(2.0 * np.pi * 440.0 * t[s0:s1])
    mix_0db = (roar + burst[None, :]).astype(np.float32)
    mix_faint = (mix_0db * (10.0 ** (-38.0 / 20.0))).astype(np.float32)

    spec_0db = np.asarray(stem.extract_spectrogram(jnp.asarray(mix_0db), use_fft=True))
    spec_faint = np.asarray(stem.extract_spectrogram(jnp.asarray(mix_faint), use_fft=True))

    a4_bin = 3 * 48 + 1  # 145
    # Inside burst (frame 115 ~ 2.3s) vs outside burst (frame 40 ~ 0.8s)
    # Excess channel 8 = long_excess_h1 L
    raw_0db_peak = spec_0db[0, 115, a4_bin]
    raw_faint_peak = spec_faint[0, 115, a4_bin]
    exc_0db_peak = spec_0db[8, 115, a4_bin]
    exc_faint_peak = spec_faint[8, 115, a4_bin]
    exc_faint_bg = float(np.mean(spec_faint[8, 20:80, :60]))  # <500 Hz stationary roar region

    assert raw_faint_peak < 0.35 * raw_0db_peak, "raw log1p(1*P) collapses at -38 dBFS as expected"
    assert exc_faint_peak > 0.70 * exc_0db_peak, (
        f"contrast excess should stay approximately gain-invariant at -38 dBFS: "
        f"faint={exc_faint_peak:.3f}, 0dB={exc_0db_peak:.3f}"
    )
    assert exc_faint_peak > 4.0 * max(exc_faint_bg, 0.05), (
        f"burst excess ({exc_faint_peak:.3f}) must clearly dominate stationary roar ({exc_faint_bg:.3f})"
    )

    # 4. Full-window 5s sustained tone -> raw channel preserves 100% of sustained energy
    sustained = np.tile(0.5 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32), (2, 1))
    spec_sus = np.asarray(stem.extract_spectrogram(jnp.asarray(sustained), use_fft=True))
    assert float(np.min(spec_sus[0, 10:240, a4_bin])) > 3.5

    # 5. Short window (21 frames -> 14 interior frames < floor_frames=15) never leaks padded edges
    short_tone = np.tile(0.5 * np.sin(2.0 * np.pi * 440.0 * t[: 21 * 320]).astype(np.float32), (2, 1))
    spec_short = np.asarray(stem.extract_spectrogram(jnp.asarray(short_tone), use_fft=True))
    assert np.all(np.isfinite(spec_short))
    assert float(np.max(spec_short[8:14, 4:18, a4_bin])) == 0.0

    # 6. Validation rejects subnormal/underflowing floor_tau, low bins_per_octave, and out-of-range fmax
    with pytest.raises(ValueError):
        HarmonicMultiResDFTStem(floor_tau=1e-40)
    with pytest.raises(ValueError):
        HarmonicMultiResDFTStem(bins_per_octave=1)
    with pytest.raises(ValueError):
        build_harmonic_filterbank(16_000, 2048, n_bins=310, fmin=27.5, fmax=8000.0, bins_per_octave=36)


def test_harmonic_dual_axis_stablehlo_and_fp16_parity():
    cfg = _small_harmonic_dual_axis_config()
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(42))
    model = eqx.nn.inference_mode(model)

    # Verify parameter & MAC estimators and checkpoint metadata roundtrip
    params = count_model_parameters(model)
    macs = estimate_model_macs(model, num_samples=80_000)
    assert params["trainable_total"] > 0
    assert macs["dft_frontend"] > 0 and macs["dft_backbone"] > 0
    meta = get_model_metadata(cfg)
    restored_cfg = resolve_checkpoint_model_config(meta)
    assert restored_cfg["stem"] == "dft-harmonic"
    assert restored_cfg["harmonic_base_bins"] == 264
    assert restored_cfg["harmonic_contrast_scale"] == 20.0

    # Export full (2, 80000) FP16 StableHLO graph
    jax_exported, _hlo_module = export_model_to_stablehlo(
        model,
        state,
        sample_rate=16_000,
        duration=5.0,
        dtype=jnp.float16,
        unroll_transformer=True,
        optimize=True,
    )
    mlir_text = jax_exported.mlir_module()
    for forbidden in (
        "stablehlo.gather",
        "stablehlo.while",
        "stablehlo.fft",
        "stablehlo.scatter",
        "stablehlo.custom_call",
    ):
        assert forbidden not in mlir_text, f"Forbidden StableHLO op found: {forbidden}"
    # Verify zero rank-5+ tensor types anywhere in the exported StableHLO IR
    rank5_matches = re.findall(r"tensor<[^<>]*x[^<>]*x[^<>]*x[^<>]*x[^<>]*x[^<>]*>", mlir_text)
    assert len(rank5_matches) == 0, f"Found rank-5+ tensors in StableHLO: {rank5_matches[:3]}"
    # Verify clean FP32 stem entry and FP32 -> FP16 boundary at (14, 250, 264)
    assert "tensor<2x80000xf16>) -> tensor<2x80000xf32>" in mlir_text
    assert "tensor<14x250x264xf32>) -> tensor<14x250x264xf16>" in mlir_text

    # FP32 stem + FP16 backbone parity on stereo, mono-dup, silence, and faint -38 dBFS audio
    export_model_f16 = prepare_model_for_coreml_export(change_fp_precision(model, jnp.float16))
    export_state_f16 = change_fp_precision(state, jnp.float16)
    rope = precompute_frequencies(get_model_attention_size(model), 512)

    rng = np.random.default_rng(77)
    stereo_f32 = rng.normal(scale=0.2, size=(2, 80_000)).astype(np.float32)
    mono_f32 = np.tile(stereo_f32[:1], (2, 1))
    faint_f32 = (stereo_f32 * (10.0 ** (-38.0 / 20.0))).astype(np.float32)
    silence_f32 = np.zeros((2, 80_000), dtype=np.float32)

    for label, wav in (
        ("stereo", stereo_f32),
        ("mono_dup", mono_f32),
        ("faint_38dbfs", faint_f32),
        ("silence", silence_f32),
    ):
        _, probs_f32 = model.predict(
            state,
            jnp.asarray(wav, dtype=jnp.float32),
            rope,
            unroll_transformer=True,
            use_fft_stft=False,
            attention_implementation="xla",
        )
        _, probs_f16 = export_model_f16.predict(
            export_state_f16,
            jnp.asarray(wav, dtype=jnp.float16),
            rope,
            unroll_transformer=True,
            use_fft_stft=False,
            attention_implementation="xla",
        )
        for head in ("onset", "offset", "frame", "velocity", "pedal"):
            a = np.asarray(getattr(probs_f32, head), dtype=np.float32)
            b = np.asarray(getattr(probs_f16, head), dtype=np.float32)
            assert np.all(np.isfinite(b)), f"Non-finite output in {label}/{head}"
            max_diff = float(np.max(np.abs(a - b)))
            assert max_diff < 5e-3, f"FP16 parity drift in {label}/{head}: max_diff={max_diff:.5f}"


def test_harmonic_dual_axis_coreml_mil_fp32_input_region():
    coremltools = pytest.importorskip("coremltools")
    stablehlo_coreml = pytest.importorskip("stablehlo_coreml")
    from export import build_coreml_pass_pipeline

    cfg = _small_harmonic_dual_axis_config()
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(42))
    model = eqx.nn.inference_mode(model)
    _jax_exported, hlo_module = export_model_to_stablehlo(
        model,
        state,
        sample_rate=16_000,
        duration=5.0,
        dtype=jnp.float16,
        unroll_transformer=True,
        optimize=True,
    )
    mil_program = stablehlo_coreml.convert(
        hlo_module, minimum_deployment_target=coremltools.target.iOS18
    )
    selector = fp32_input_region_selector()
    pass_pipeline = build_coreml_pass_pipeline(
        optimize=True, unroll_transformer=True, fp16_compute=True
    )
    pass_pipeline.set_options("common::add_fp16_cast", {"op_selector": selector})
    _ = coremltools.convert(
        mil_program,
        source="milinternal",
        minimum_deployment_target=coremltools.target.iOS18,
        pass_pipeline=pass_pipeline,
    )
    assert len(selector.regions) >= 1
    _fn, fp32_ops = next(iter(selector.regions.values()))
    fp32_op_types = {op.op_type for op in fp32_ops}
    assert "conv" in fp32_op_types
    assert "exp" in fp32_op_types
    assert "reduce_min" in fp32_op_types


def test_onset_pos_weight_loss_and_validation():
    rng = np.random.default_rng(11)
    T = 16
    logits = jnp.asarray(rng.normal(size=(T, 355)), dtype=jnp.float32)
    targets = np.zeros((T, PACKED_TARGET_DIM), dtype=np.float32)
    targets[4, 10] = 1.0  # positive onset
    targets[4, 88 * 2 + 10] = 1.0  # active frame
    targets[4, 88 * 3 + 10] = 0.4  # velocity
    targets[4, 88 * 4 + 3 + 1 + 10] = 1.0  # velocity_mask
    targets[:, PEDAL_MASK_INDEX] = 1.0
    tgt_arr = jnp.asarray(targets)

    # onset_pos_weight=1.0 must match default exactly
    base = compute_factored_loss_breakdown(logits, tgt_arr, loss_options=LossOptions(onset_pos_weight=1.0))
    default = compute_factored_loss_breakdown(logits, tgt_arr, loss_options=LossOptions())
    assert np.isclose(float(base.onset), float(default.onset), atol=1e-7)

    # onset_pos_weight=1.5 strictly increases onset loss on positive targets, leaves other heads identical
    boosted = compute_factored_loss_breakdown(logits, tgt_arr, loss_options=LossOptions(onset_pos_weight=1.5))
    assert float(boosted.onset) > float(base.onset)
    assert np.isclose(float(boosted.frame), float(base.frame), atol=1e-7)
    assert np.isclose(float(boosted.offset), float(base.offset), atol=1e-7)

    # On pure-negative targets (all zeros), onset_pos_weight leaves onset loss strictly unchanged!
    neg_targets = np.zeros((T, PACKED_TARGET_DIM), dtype=np.float32)
    neg_targets[:, PEDAL_MASK_INDEX] = 1.0
    neg_base = compute_factored_loss_breakdown(
        logits, jnp.asarray(neg_targets), loss_options=LossOptions(onset_pos_weight=1.0)
    )
    neg_boost = compute_factored_loss_breakdown(
        logits, jnp.asarray(neg_targets), loss_options=LossOptions(onset_pos_weight=1.5)
    )
    assert np.isclose(float(neg_boost.onset), float(neg_base.onset), atol=1e-6)

    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            validate_loss_options(LossOptions(onset_pos_weight=bad))


def test_farfield_transform_settings_and_train_cli(tmp_path: Path):
    # TransformSettings validation
    ts = TransformSettings(farfield_probability=0.08, farfield_negative_probability=0.02)
    assert ts.farfield_probability == 0.08
    assert ts.farfield_negative_probability == 0.02
    with pytest.raises(ValueError):
        TransformSettings(farfield_probability=0.7, farfield_negative_probability=0.4)
    with pytest.raises(ValueError):
        TransformSettings(farfield_probability=-0.1)
    # Strict train split confinement: reject val/test splits and held-out directories
    with pytest.raises(ValueError):
        TransformSettings(farfield_probability=0.1, farfield_split="val")
    with pytest.raises(ValueError):
        TransformSettings(farfield_probability=0.1, farfield_rir_dir="/tmp/rirs_stereo/val")
    with pytest.raises(ValueError):
        TransformSettings(farfield_probability=0.1, farfield_dir="/tmp/farfield/test")

    # CLI flags parse cleanly
    ff_dir = tmp_path / "ff"
    ff_dir.mkdir()
    (ff_dir / "manifest.json").write_text(json.dumps({"version": 1, "entries": []}))
    ff_rir = tmp_path / "ff_rir"
    ff_rir.mkdir()
    args = train_mod.parse_args(
        [
            "--stem",
            "dft-harmonic",
            "--backbone",
            "dual-axis",
            "--onset-pos-weight",
            "1.15",
            "--phone-mic-probability",
            "0.05",
            "--farfield-probability",
            "0.08",
            "--farfield-negative-probability",
            "0.02",
            "--farfield-dir",
            str(ff_dir),
            "--farfield-rir-dir",
            str(ff_rir),
        ]
    )
    assert args.stem == "dft-harmonic"
    assert args.onset_pos_weight == 1.15
    assert args.phone_mic_probability == 0.05
    assert args.farfield_probability == 0.08
    assert args.farfield_negative_probability == 0.02


@pytest.mark.skipif(not HAS_RUST_FARFIELD, reason="Compiled Rust modelutil with far-field support required")
def test_rust_farfield_real_corpus_and_rir_integration(tmp_path: Path):
    sr = 16_000
    rng = np.random.default_rng(2026)

    # Build tiny manifest v1 far-field ambient corpus + large-hall RIR
    ff_dir = tmp_path / "farfield_corpus"
    amb_wav = ff_dir / "train" / "airport_01.wav"
    amb = (0.2 * rng.normal(size=sr * 6)).astype(np.float32)
    _write_pcm16_wav(amb_wav, sr, amb)
    manifest = {
        "version": 1,
        "entries": [
            {
                "path": "train/airport_01.wav",
                "category": "ambient",
                "split": "train",
                "mode": "continuous",
            }
        ],
    }
    (ff_dir / "manifest.json").write_text(json.dumps(manifest))

    rir_dir = tmp_path / "hall_rirs"
    t_rir = np.arange(int(2.5 * sr), dtype=np.float32) / float(sr)
    rir = (np.exp(-t_rir / 0.35) * rng.normal(scale=0.1, size=t_rir.shape)).astype(np.float32)
    rir[0] = 1.0
    _write_pcm16_wav(rir_dir / "hall_01.wav", sr, rir)

    # Run positive far-field transform
    t = np.arange(80_000, dtype=np.float32) / float(sr)
    piano = np.tile((0.6 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32), (1, 2, 1))
    events = np.zeros((1, 250, PACKED_TARGET_DIM), dtype=np.float32)
    events[0, 12, 48] = 1.0
    events[0, :, PEDAL_MASK_INDEX] = 1.0

    pos_settings = TransformSettings(
        farfield_probability=1.0,
        farfield_dir=str(ff_dir),
        farfield_rir_dir=str(rir_dir),
        phone_mic_probability=1.0,  # bypassed
        gain_probability=1.0,
        gain_max_db=10.0,
        seed=42,
    )
    aug_audio, aug_events = modelutil.transform_events_and_audio(
        piano, events, pos_settings.to_modelutils(), sample_rate=sr
    )
    assert np.all(np.isfinite(aug_audio))
    np.testing.assert_array_equal(aug_events, events)
    rms = float(np.sqrt(np.mean(aug_audio.astype(np.float64) ** 2)))
    rms_db = 20.0 * np.log10(max(rms, 1e-9))
    assert -41.0 <= rms_db <= -5.5

    # Run negative far-field transform
    neg_settings = TransformSettings(
        farfield_negative_probability=1.0,
        farfield_dir=str(ff_dir),
        label_smoothing_alpha=0.05,  # bypassed
        seed=43,
    )
    neg_audio, neg_events = modelutil.transform_events_and_audio(
        piano, events, neg_settings.to_modelutils(), sample_rate=sr
    )
    assert np.all(np.isfinite(neg_audio))
    assert np.all(neg_events[:, :, :PEDAL_MASK_INDEX] == 0.0)
    assert np.all(neg_events[:, :, PEDAL_MASK_INDEX] == 1.0)
    assert np.all(neg_events[:, :, PEDAL_MASK_INDEX + 1 :] == 0.0)


@pytest.mark.skipif(not HAS_RUST_FARFIELD, reason="Compiled Rust modelutil with far-field support required")
def test_rust_farfield_wires_directly_to_farfield_corpus_root():
    corpus_root = Path("/home/knielsen/code/ml/datasets/farfield_corpus")
    if not corpus_root.is_dir():
        pytest.skip("farfield_corpus not present on this machine")

    sr = 16_000
    t = np.arange(80_000, dtype=np.float32) / float(sr)
    piano = np.tile((0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32), (2, 2, 1))
    events = np.zeros((2, 250, PACKED_TARGET_DIM), dtype=np.float32)
    events[:, 12, 48] = 1.0
    events[:, :, PEDAL_MASK_INDEX] = 1.0

    # Auto-resolves ambient/manifest.json + rirs_stereo/train/ from corpus root!
    pos_settings = TransformSettings(
        farfield_probability=1.0,
        farfield_dir=str(corpus_root),
        seed=501,
    )
    pos_audio, pos_events = modelutil.transform_events_and_audio(
        piano, events, pos_settings.to_modelutils(), sample_rate=sr
    )
    assert np.all(np.isfinite(pos_audio))
    np.testing.assert_array_equal(pos_events, events)
    # Stereo decorrelation preserved from rirs_stereo + stereo ambient roar
    assert not np.allclose(pos_audio[0, 0], pos_audio[0, 1], atol=1e-4)

    neg_settings = TransformSettings(
        farfield_negative_probability=1.0,
        farfield_dir=str(corpus_root),
        seed=502,
    )
    neg_audio, neg_events = modelutil.transform_events_and_audio(
        piano, events, neg_settings.to_modelutils(), sample_rate=sr
    )
    assert np.all(np.isfinite(neg_audio))
    assert not np.allclose(neg_audio[0, 0], neg_audio[0, 1], atol=1e-4)
    assert np.all(neg_events[:, :, :PEDAL_MASK_INDEX] == 0.0)
    assert np.all(neg_events[:, :, PEDAL_MASK_INDEX] == 1.0)
