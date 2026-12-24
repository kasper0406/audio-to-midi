import dataclasses
import numpy as np
import pytest
import soundfile as sf

import grain_loader
from audio_to_midi_dataset import MIDI_EVENT_VOCCAB_SIZE
from grain_loader import TransformSettings

try:
    import modelutil
    HAS_RUST_AUGS = hasattr(modelutil, "apply_augmentations")
except ImportError:
    modelutil = None
    HAS_RUST_AUGS = False


def _make_batch(num_items=3, num_samples=8000, num_frames=50, sample_rate=16000, freq_hz=440.0):
    t = np.arange(num_samples, dtype=np.float32) / float(sample_rate)
    audio_list = []
    events_list = []
    for i in range(num_items):
        wave = 0.5 * np.sin(2.0 * np.pi * freq_hz * t)
        stereo = np.stack([wave, wave * 0.8], axis=0).astype(np.float32)
        ev = np.zeros((num_frames, MIDI_EVENT_VOCCAB_SIZE), dtype=np.float32)
        ev[:, 69 - 21] = 0.8  # A4
        audio_list.append(stereo)
        events_list.append(ev)
    return audio_list, events_list


def test_transform_settings_drops_removed_fields_and_keeps_active_probabilities():
    field_names = {f.name for f in dataclasses.fields(TransformSettings)}
    assert "cut_probability" not in field_names
    assert "rotate_probability" not in field_names
    assert "random_erasing_probability" not in field_names
    assert "mixup_probability" not in field_names
    assert "tuning_jitter_probability" in field_names
    assert "reverb_probability" in field_names
    assert "eq_probability" in field_names
    assert "rir_dir" in field_names
    assert "seed" in field_names

    ts = TransformSettings(
        pan_probability=0.5,
        tuning_jitter_probability=0.4,
        reverb_probability=0.3,
        eq_probability=0.2,
        seed=42,
    )
    assert ts.tuning_jitter_probability == 0.4
    assert ts.reverb_probability == 0.3
    assert ts.eq_probability == 0.2
    assert ts.seed == 42


@pytest.mark.skipif(not HAS_RUST_AUGS, reason="Compiled modelutil extension not available")
def test_zero_probability_is_exact_noop():
    audio_list, events_list = _make_batch(num_items=2, num_samples=4000, num_frames=40)
    settings = TransformSettings(seed=123).to_modelutils()
    out_audio, out_events = modelutil.apply_augmentations(audio_list, events_list, 16000, settings)

    for a_in, a_out, e_in, e_out in zip(audio_list, out_audio, events_list, out_events):
        assert np.array_equal(a_in, a_out)
        assert np.array_equal(e_in, e_out)


@pytest.mark.skipif(not HAS_RUST_AUGS, reason="Compiled modelutil extension not available")
def test_tuning_jitter_shifts_pitch_within_30_cents_and_keeps_keys():
    sr = 16000
    num_samples = 16000  # 1.0s -> 1 Hz FFT resolution
    num_frames = 50
    audio_list, events_list = _make_batch(num_items=3, num_samples=num_samples, num_frames=num_frames, sample_rate=sr, freq_hz=440.0)

    s1 = TransformSettings(tuning_jitter_probability=1.0, seed=101).to_modelutils()
    s2 = TransformSettings(tuning_jitter_probability=1.0, seed=101).to_modelutils()
    out_a1, out_e1 = modelutil.apply_augmentations(audio_list, events_list, sr, s1)
    out_a2, out_e2 = modelutil.apply_augmentations(audio_list, events_list, sr, s2)

    # ±30 cents around 440 Hz -> [432.44 Hz, 447.69 Hz] (+2 Hz FFT bin margin)
    min_hz = 440.0 * (2.0 ** (-30.0 / 1200.0)) - 2.0
    max_hz = 440.0 * (2.0 ** (30.0 / 1200.0)) + 2.0

    for a_in, a1, a2, e1, e2 in zip(audio_list, out_a1, out_a2, out_e1, out_e2):
        assert np.array_equal(a1, a2)
        assert np.array_equal(e1, e2)
        assert a1.shape == (2, num_samples)
        assert e1.shape == (num_frames, MIDI_EVENT_VOCCAB_SIZE)
        assert np.all(np.isfinite(a1))
        assert float(np.max(np.abs(a1))) <= 1.05
        assert not np.allclose(a1, a_in)

        # Dominant frequency stays within ±30 cents of 440 Hz
        spec = np.abs(np.fft.rfft(a1[0] * np.hanning(num_samples)))
        freqs = np.fft.rfftfreq(num_samples, d=1.0 / sr)
        peak_hz = float(freqs[int(np.argmax(spec))])
        assert min_hz <= peak_hz <= max_hz

        # Pitch key index unchanged (only A4 = key 48 is active; zero elsewhere)
        assert np.all(e1[:45, 69 - 21] > 0.5)
        other_keys = np.delete(e1, 69 - 21, axis=1)
        assert np.all(other_keys == 0.0)


@pytest.mark.skipif(not HAS_RUST_AUGS, reason="Compiled modelutil extension not available")
def test_reverb_synthetic_and_real_rir_directory(tmp_path):
    sr = 16000
    num_samples = 8000
    num_frames = 50
    # Impulse audio so reverberation tail is unmistakable
    imp = np.zeros((2, num_samples), dtype=np.float32)
    imp[:, 100] = 0.8
    ev = np.zeros((num_frames, MIDI_EVENT_VOCCAB_SIZE), dtype=np.float32)
    ev[5:20, 39] = 0.9

    # Synthetic exponential-decay RIR
    s_syn_1 = TransformSettings(reverb_probability=1.0, seed=55).to_modelutils()
    s_syn_2 = TransformSettings(reverb_probability=1.0, seed=55).to_modelutils()
    out_a1, out_e1 = modelutil.apply_augmentations([imp], [ev], sr, s_syn_1)
    out_a2, out_e2 = modelutil.apply_augmentations([imp], [ev], sr, s_syn_2)

    assert np.array_equal(out_a1[0], out_a2[0])
    assert np.array_equal(out_e1[0], ev)  # Reverb leaves labels unchanged
    assert out_a1[0].shape == (2, num_samples)
    assert np.all(np.isfinite(out_a1[0]))
    assert float(np.max(np.abs(out_a1[0]))) <= 1.05
    # Reverb tail energy appears after the impulse
    assert float(np.sum(np.abs(out_a1[0][:, 200:2000]))) > 0.01

    # Real WAV RIR directory
    rir_dir = tmp_path / "rirs"
    rir_dir.mkdir()
    rir = np.zeros(1024, dtype=np.float32)
    rir[0] = 1.0
    rir[200] = 0.4
    rir[500] = -0.2
    sf.write(str(rir_dir / "hall.wav"), rir, sr)

    s_real = TransformSettings(reverb_probability=1.0, rir_dir=str(rir_dir), seed=55).to_modelutils()
    out_ra, out_re = modelutil.apply_augmentations([imp], [ev], sr, s_real)
    assert np.array_equal(out_re[0], ev)
    assert out_ra[0].shape == (2, num_samples)
    assert np.all(np.isfinite(out_ra[0]))
    assert float(np.max(np.abs(out_ra[0]))) <= 1.05
    # Reflection at offset +200 -> sample 300 must be non-zero
    assert abs(float(out_ra[0][0, 300])) > 1e-3


@pytest.mark.skipif(not HAS_RUST_AUGS, reason="Compiled modelutil extension not available")
def test_eq_filtering_and_full_pipeline_determinism_and_bounds():
    sr = 16000
    num_samples = 8000
    num_frames = 50
    rng = np.random.default_rng(0)
    # Broadband signal (sum of low, mid, high tones)
    t = np.arange(num_samples, dtype=np.float32) / float(sr)
    sig = (0.25 * np.sin(2 * np.pi * 150 * t) + 0.25 * np.sin(2 * np.pi * 1000 * t) + 0.25 * np.sin(2 * np.pi * 4500 * t)).astype(np.float32)
    audio_list = [np.stack([sig, sig], axis=0) for _ in range(3)]
    events_list = []
    for i in range(3):
        ev = np.zeros((num_frames, MIDI_EVENT_VOCCAB_SIZE), dtype=np.float32)
        ev[5:30, 30 + i] = 0.9
        events_list.append(ev)

    # EQ alone
    s_eq1 = TransformSettings(eq_probability=1.0, seed=2024).to_modelutils()
    s_eq2 = TransformSettings(eq_probability=1.0, seed=2024).to_modelutils()
    eq_a1, eq_e1 = modelutil.apply_augmentations(audio_list, events_list, sr, s_eq1)
    eq_a2, eq_e2 = modelutil.apply_augmentations(audio_list, events_list, sr, s_eq2)

    for a_in, a1, a2, e_in, e1 in zip(audio_list, eq_a1, eq_a2, events_list, eq_e1):
        assert np.array_equal(a1, a2)
        assert np.array_equal(e1, e_in)  # EQ leaves labels unchanged
        assert a1.shape == (2, num_samples)
        assert np.all(np.isfinite(a1))
        assert float(np.max(np.abs(a1))) <= 1.05
        assert not np.allclose(a1, a_in)

    # Full combined augmentation stack with deterministic seed
    full_s1 = TransformSettings(
        pan_probability=0.8,
        channel_switch_probability=0.5,
        gain_probability=0.8,
        noise_probability=0.5,
        label_smoothing_alpha=0.005,
        tuning_jitter_probability=0.8,
        reverb_probability=0.8,
        eq_probability=0.8,
        seed=777,
    ).to_modelutils()
    full_s2 = TransformSettings(
        pan_probability=0.8,
        channel_switch_probability=0.5,
        gain_probability=0.8,
        noise_probability=0.5,
        label_smoothing_alpha=0.005,
        tuning_jitter_probability=0.8,
        reverb_probability=0.8,
        eq_probability=0.8,
        seed=777,
    ).to_modelutils()
    fa1, fe1 = modelutil.apply_augmentations(audio_list, events_list, sr, full_s1)
    fa2, fe2 = modelutil.apply_augmentations(audio_list, events_list, sr, full_s2)

    for a1, a2, e1, e2 in zip(fa1, fa2, fe1, fe2):
        assert np.array_equal(a1, a2)
        assert np.array_equal(e1, e2)
        assert a1.shape == (2, num_samples)
        assert e1.shape == (num_frames, MIDI_EVENT_VOCCAB_SIZE)
        assert np.all(np.isfinite(a1))
        assert np.all(np.isfinite(e1))
        assert float(np.min(e1)) >= 0.0 and float(np.max(e1)) <= 1.0


def test_snr_referenced_noise_rust_and_numpy():
    """Noise scales proportionally to mono-downmix RMS (25-40 dB SNR) and stays tiny on silent windows."""
    from maestro_dataset import _apply_transformations_numpy

    sr = 16000
    n = 16000
    t = np.arange(n, dtype=np.float32) / float(sr)
    unit_sine = (np.sqrt(2.0) * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    quiet_audio = np.stack([0.1 * unit_sine, 0.1 * unit_sine], axis=0)   # mono RMS = 0.1
    loud_audio = np.stack([1.0 * unit_sine, 1.0 * unit_sine], axis=0)    # mono RMS = 1.0
    silent_audio = np.zeros((2, n), dtype=np.float32)                    # mono RMS = 0.0

    audio_batch = np.stack([quiet_audio, loud_audio, silent_audio], axis=0)
    events_batch = np.zeros((3, 50, MIDI_EVENT_VOCCAB_SIZE), dtype=np.float32)
    ts = TransformSettings(noise_probability=1.0, seed=1234)

    def _check_snr(orig, aug):
        for idx, expected_rms in ((0, 0.1), (1, 1.0)):
            diff = aug[idx].astype(np.float64) - orig[idx].astype(np.float64)
            noise_rms = float(np.sqrt(np.mean(diff * diff)))
            snr_db = 20.0 * np.log10(expected_rms / noise_rms)
            assert 24.0 <= snr_db <= 41.0, f"idx={idx}: expected 25-40 dB SNR, got {snr_db:.2f} dB"
        # Silent window stays at continuous 1e-4 floor (~25-40 dB below 1e-4 -> ~1e-6..5.6e-6)
        silent_noise_rms = float(np.sqrt(np.mean(aug[2].astype(np.float64) ** 2)))
        assert 0.9e-6 <= silent_noise_rms <= 6.5e-6, (
            f"silent window noise RMS outside continuous floor: {silent_noise_rms}"
        )

    # 1. NumPy fallback
    _ev_np, au_np = _apply_transformations_numpy(
        events_batch,
        audio_batch,
        ts,
        is_mono=[True, True, True],
        allow_stereo_augment_on_mono=False,
        rng=np.random.default_rng(1234),
    )
    _check_snr(audio_batch, au_np)

    # Continuity across 1e-4 floor (9.99e-5 vs 1.001e-4) in NumPy
    below = np.stack([9.99e-5 * unit_sine, 9.99e-5 * unit_sine], axis=0)[None, ...]
    above = np.stack([1.001e-4 * unit_sine, 1.001e-4 * unit_sine], axis=0)[None, ...]
    ev1 = np.zeros((1, 50, MIDI_EVENT_VOCCAB_SIZE), dtype=np.float32)
    _, au_b_np = _apply_transformations_numpy(ev1, below, ts, [True], False, rng=np.random.default_rng(55))
    _, au_a_np = _apply_transformations_numpy(ev1, above, ts, [True], False, rng=np.random.default_rng(55))
    nr_b_np = float(np.sqrt(np.mean((au_b_np - below).astype(np.float64) ** 2)))
    nr_a_np = float(np.sqrt(np.mean((au_a_np - above).astype(np.float64) ** 2)))
    assert abs(nr_a_np / nr_b_np - 1.0) < 0.02

    # 2. Compiled Rust extension
    if HAS_RUST_AUGS:
        au_rust, _ev_rust = modelutil.transform_events_and_audio(
            audio_batch,
            events_batch,
            ts.to_modelutils(),
            is_mono=[True, True, True],
            allow_stereo_augment_on_mono=False,
            sample_rate=sr,
        )
        _check_snr(audio_batch, au_rust)

        au_b_r, _ = modelutil.transform_events_and_audio(
            below, ev1, ts.to_modelutils(), is_mono=[True], allow_stereo_augment_on_mono=False, sample_rate=sr
        )
        au_a_r, _ = modelutil.transform_events_and_audio(
            above, ev1, ts.to_modelutils(), is_mono=[True], allow_stereo_augment_on_mono=False, sample_rate=sr
        )
        nr_b_r = float(np.sqrt(np.mean((au_b_r - below).astype(np.float64) ** 2)))
        nr_a_r = float(np.sqrt(np.mean((au_a_r - above).astype(np.float64) ** 2)))
        assert abs(nr_a_r / nr_b_r - 1.0) < 0.02


@pytest.mark.skipif(not HAS_RUST_AUGS, reason="Compiled modelutil extension not available")
def test_tuning_jitter_313_isolated_attack():
    """Verify tuning jitter never drops isolated 1-frame attacks."""
    from labels import FRAME_OFFSET, VELOCITY_MASK_OFFSET, VELOCITY_OFFSET

    # Tuning jitter with seed=2 on 313-frame clip must preserve isolated 1-frame velocity_mask attacks
    tj_audio = np.full((1, 2, 8000), 0.3, dtype=np.float32)
    tj_events = np.zeros((1, 313, MIDI_EVENT_VOCCAB_SIZE), dtype=np.float32)
    for src_f in (30, 100, 156, 220):
        tj_events[0, src_f, FRAME_OFFSET + 39] = 1.0
        tj_events[0, src_f, VELOCITY_OFFSET + 39] = 0.73
        tj_events[0, src_f, VELOCITY_MASK_OFFSET + 39] = 1.0
    ts_tj = TransformSettings(tuning_jitter_probability=1.0, seed=2)
    _, tj_out = modelutil.transform_events_and_audio(
        tj_audio, tj_events, ts_tj.to_modelutils(), is_mono=[True], allow_stereo_augment_on_mono=False, sample_rate=16000
    )
    mask_frames = np.where(tj_out[0, :, VELOCITY_MASK_OFFSET + 39] > 0.5)[0]
    assert len(mask_frames) == 4
    np.testing.assert_allclose(tj_out[0, mask_frames, VELOCITY_OFFSET + 39], 0.73, atol=1e-6)


def test_transform_settings_range_validation_rejects_nan_inf_and_invalid_bounds():
    """Invalid range fields raise ValueError in both Python TransformSettings and Rust DatasetTransfromSettings."""
    bad_kwargs_list = [
        {"gain_max_db": float("nan")},
        {"gain_max_db": float("inf")},
        {"gain_max_db": -1.0},
        {"eq_max_db": float("nan")},
        {"eq_max_db": -0.5},
        {"reverb_min_wet": float("nan")},
        {"reverb_min_wet": -0.1},
        {"reverb_max_wet": 1.1},
        {"reverb_min_wet": 0.5, "reverb_max_wet": 0.2},
        {"reverb_max_rt60": 0.0},
        {"reverb_max_rt60": -0.2},
        {"reverb_max_rt60": float("inf")},
    ]
    for bad_kwargs in bad_kwargs_list:
        with pytest.raises(ValueError):
            TransformSettings(**bad_kwargs)
        if HAS_RUST_AUGS:
            with pytest.raises(ValueError):
                modelutil.DatasetTransfromSettings(**bad_kwargs)

    # Small positive reverb_max_rt60 < 0.15 is valid and must not panic
    small_rt60 = TransformSettings(reverb_probability=1.0, reverb_max_rt60=0.05, seed=9)
    if HAS_RUST_AUGS:
        audio = np.full((1, 2, 2000), 0.4, dtype=np.float32)
        events = np.zeros((1, 20, MIDI_EVENT_VOCCAB_SIZE), dtype=np.float32)
        out_a, _ = modelutil.transform_events_and_audio(
            audio, events, small_rt60.to_modelutils(), is_mono=[True], allow_stereo_augment_on_mono=False, sample_rate=16000
        )
        assert np.all(np.isfinite(out_a))


def test_mild_gain_range_and_velocity_mask_under_augmentations():
    """Verify mild ±3 dB gain bounds and velocity_mask invariants in both Rust and NumPy paths."""
    from labels import FRAME_OFFSET, ONSET_OFFSET, PEDAL_MASK_INDEX, VELOCITY_MASK_OFFSET, VELOCITY_MASK_SLICE, VELOCITY_OFFSET
    from maestro_dataset import _apply_transformations_numpy

    sr = 16000
    n = 4000
    num_frames = 40
    base_audio = np.full((8, 2, n), 0.5, dtype=np.float32)
    base_events = np.zeros((8, num_frames, MIDI_EVENT_VOCCAB_SIZE), dtype=np.float32)
    base_events[:, 5:15, FRAME_OFFSET + 39] = 1.0
    base_events[:, 5, ONSET_OFFSET + 39] = 1.0
    base_events[:, 5:15, VELOCITY_OFFSET + 39] = 0.8
    base_events[:, 5, VELOCITY_MASK_OFFSET + 39] = 1.0
    base_events[:, :, PEDAL_MASK_INDEX] = 1.0

    # Mild gain ±3 dB -> scale in [10^(-3/20), 10^(3/20)]
    min_scale = 10.0 ** (-3.0 / 20.0)
    max_scale = 10.0 ** (3.0 / 20.0)
    ts_gain = TransformSettings(gain_probability=1.0, gain_max_db=3.0, label_smoothing_alpha=0.05, seed=77)

    ev_np, au_np = _apply_transformations_numpy(
        base_events,
        base_audio,
        ts_gain,
        is_mono=[False] * 8,
        allow_stereo_augment_on_mono=True,
        rng=np.random.default_rng(77),
    )
    scales_np = au_np[:, 0, 0] / 0.5
    assert np.all((scales_np >= min_scale - 1e-5) & (scales_np <= max_scale + 1e-5))
    # velocity_mask & pedal_mask must NOT be smoothed by label_smoothing_alpha=0.05
    np.testing.assert_array_equal(ev_np[:, :, VELOCITY_MASK_SLICE], base_events[:, :, VELOCITY_MASK_SLICE])
    np.testing.assert_array_equal(ev_np[:, :, PEDAL_MASK_INDEX], base_events[:, :, PEDAL_MASK_INDEX])

    if HAS_RUST_AUGS:
        au_r, ev_r = modelutil.transform_events_and_audio(
            base_audio,
            base_events,
            ts_gain.to_modelutils(),
            is_mono=[False] * 8,
            allow_stereo_augment_on_mono=True,
            sample_rate=sr,
        )
        scales_r = au_r[:, 0, 0] / 0.5
        assert np.all((scales_r >= min_scale - 1e-5) & (scales_r <= max_scale + 1e-5))
        np.testing.assert_array_equal(ev_r[:, :, VELOCITY_MASK_SLICE], base_events[:, :, VELOCITY_MASK_SLICE])
        np.testing.assert_array_equal(ev_r[:, :, PEDAL_MASK_INDEX], base_events[:, :, PEDAL_MASK_INDEX])


def test_mono_fold_augmentation_rust_and_numpy_parity_and_validation():
    """mono_fold_probability duplicates mono [M, M], preserves stereo RMS, guards against
    anti-phase cancellation, respects is_mono, and rejects bool/NaN/out-of-range values
    consistently across TransformSettings, train.build_transform_settings, and Rust modelutil."""
    from maestro_dataset import _apply_transformations_numpy
    import train as train_module

    for field in ("channel_switch_probability", "phone_mic_probability", "mono_fold_probability"):
        for bad_p in (-0.01, 1.01, float("nan"), float("inf"), True, np.bool_(True)):
            with pytest.raises(ValueError):
                TransformSettings(**{field: bad_p})  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                train_module.build_transform_settings(**{field: bad_p})  # type: ignore[arg-type]
            if HAS_RUST_AUGS:
                with pytest.raises(ValueError):
                    modelutil.DatasetTransfromSettings(**{field: bad_p})
                rs = modelutil.DatasetTransfromSettings()
                with pytest.raises(ValueError):
                    setattr(rs, field, bad_p)
        if HAS_RUST_AUGS:
            with pytest.raises(TypeError):
                modelutil.DatasetTransfromSettings(**{field: None})
            rs = modelutil.DatasetTransfromSettings()
            with pytest.raises(TypeError):
                setattr(rs, field, None)

    sr = 16000
    n = 4000
    t = np.arange(n, dtype=np.float32) / float(sr)
    left = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    right = 0.3 * np.cos(2.0 * np.pi * 660.0 * t)
    stereo = np.stack([left, right], axis=0).astype(np.float32)
    antiphase = np.stack([left, -left], axis=0).astype(np.float32)
    orig_rms = float(np.sqrt(np.mean(0.5 * (left.astype(np.float64) ** 2 + right.astype(np.float64) ** 2))))

    audio = np.stack([stereo, stereo, antiphase], axis=0)
    events = np.zeros((3, 40, MIDI_EVENT_VOCCAB_SIZE), dtype=np.float32)
    ts = TransformSettings(mono_fold_probability=1.0, seed=17)

    # NumPy path: item 0 folded to [M, M] with preserved RMS; item 1 is_mono -> untouched;
    # item 2 anti-phase -> cancellation guard skips fold so labeled audio is NOT silenced!
    ev_np, au_np = _apply_transformations_numpy(
        events, audio, ts, is_mono=[False, True, False], allow_stereo_augment_on_mono=False, rng=np.random.default_rng(17)
    )
    np.testing.assert_array_equal(au_np[0, 0], au_np[0, 1])
    np.testing.assert_array_equal(au_np[1], audio[1])
    np.testing.assert_array_equal(au_np[2], antiphase)
    np.testing.assert_array_equal(ev_np, events)
    folded_rms_np = float(np.sqrt(np.mean(au_np[0].astype(np.float64) ** 2)))
    assert folded_rms_np == pytest.approx(orig_rms, rel=1e-4, abs=1e-4)

    if HAS_RUST_AUGS:
        au_r, ev_r = modelutil.transform_events_and_audio(
            audio,
            events,
            ts.to_modelutils(),
            is_mono=[False, True, False],
            allow_stereo_augment_on_mono=False,
            sample_rate=sr,
        )
        np.testing.assert_array_equal(au_r[0, 0], au_r[0, 1])
        np.testing.assert_array_equal(au_r[1], audio[1])
        np.testing.assert_array_equal(au_r[2], antiphase)
        np.testing.assert_array_equal(ev_r, events)
        np.testing.assert_allclose(au_r[0], au_np[0], atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Issue #96: Pre-rasterization Tuning Jitter (Sub-2ms Onset/Offset Alignment,
#            No Silent Tail when ratio > 1, Rust/Python Bitwise Parity)
# ---------------------------------------------------------------------------


def _vlq_bytes(val: int) -> bytes:
    out = [val & 0x7F]
    val >>= 7
    while val > 0:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    return bytes(reversed(out))


def _write_issue96_midi(
    path,
    notes: list[tuple[float, float, int, int]],
    pedals: list[tuple[float, float]],
) -> None:
    """Write a high-resolution format-0 MIDI (9600 TPB @ 120 BPM => 19,200 ticks/s ~ 0.052 ms/tick)."""
    import struct

    ticks_per_beat = 9600
    ticks_per_sec = 19_200.0
    events: list[tuple[int, int, bytes]] = [
        (0, 0, b"\xFF\x51\x03" + (500_000).to_bytes(3, "big"))
    ]
    for onset_s, offset_s, pitch, vel in notes:
        t0 = max(0, int(round(onset_s * ticks_per_sec)))
        t1 = max(t0 + 1, int(round(offset_s * ticks_per_sec)))
        events.append((t0, 2, bytes([0x90, pitch & 0x7F, vel & 0x7F])))
        events.append((t1, 1, bytes([0x80, pitch & 0x7F, 0])))
    for ped_on_s, ped_off_s in pedals:
        t0 = max(0, int(round(ped_on_s * ticks_per_sec)))
        t1 = max(t0 + 1, int(round(ped_off_s * ticks_per_sec)))
        events.append((t0, 0, bytes([0xB0, 64, 127])))
        events.append((t1, 3, bytes([0xB0, 64, 0])))

    events.sort(key=lambda item: (item[0], item[1]))
    body = bytearray()
    prev_tick = 0
    for tick, _prio, msg in events:
        body.extend(_vlq_bytes(tick - prev_tick))
        body.extend(msg)
        prev_tick = tick
    body.extend(b"\x00\xFF\x2F\x00")

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ticks_per_beat)
    track = b"MTrk" + struct.pack(">I", len(body)) + bytes(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + track)


def _decode_target_notes_and_finger_release(events_2d: np.ndarray, dpf: float):
    """Decode both sustain-extended primary notes and raw finger-release notes from target tensor."""
    from dataclasses import replace as dc_replace
    from labels import (
        DecodeConfig,
        FINGER_RELEASE_DECODE_CONFIG,
        FRAME_SLICE,
        KEY_FRAME_SLICE,
        KEY_OFFSET_SLICE,
        OFFSET_SLICE,
        ONSET_SLICE,
        PACKED_HEAD_DIM,
        PACKED_HEAD_WITH_KEY_RELEASE_DIM,
        PACKED_TARGET_WITH_KEY_RELEASE_DIM,
        PEDAL_SLICE,
        VELOCITY_SLICE,
        decode_finger_release_probs,
        decode_packed_probs,
    )

    # Targets already store sustain-extended offsets in OFFSET_SLICE/FRAME_SLICE, so disable
    # post-decode pedal re-extension when reading ground-truth target peak positions directly.
    primary_cfg = DecodeConfig(pedal_extend_threshold=None)
    primary_dec = decode_packed_probs(
        events_2d[:, :PACKED_HEAD_DIM],
        duration_per_frame=dpf,
        config=primary_cfg,
    )
    fr_dec = None
    if events_2d.shape[1] == PACKED_TARGET_WITH_KEY_RELEASE_DIM:
        packed_531 = np.empty((events_2d.shape[0], PACKED_HEAD_WITH_KEY_RELEASE_DIM), dtype=np.float32)
        packed_531[:, ONSET_SLICE] = events_2d[:, ONSET_SLICE]
        packed_531[:, OFFSET_SLICE] = events_2d[:, OFFSET_SLICE]
        packed_531[:, FRAME_SLICE] = events_2d[:, FRAME_SLICE]
        packed_531[:, VELOCITY_SLICE] = events_2d[:, VELOCITY_SLICE]
        packed_531[:, PEDAL_SLICE] = events_2d[:, PEDAL_SLICE]
        packed_531[:, PACKED_HEAD_DIM : PACKED_HEAD_DIM + 88] = events_2d[:, KEY_OFFSET_SLICE]
        packed_531[:, PACKED_HEAD_DIM + 88 : PACKED_HEAD_WITH_KEY_RELEASE_DIM] = events_2d[
            :, KEY_FRAME_SLICE
        ]
        fr_cfg = dc_replace(FINGER_RELEASE_DECODE_CONFIG, pedal_extend_threshold=None)
        fr_dec = decode_finger_release_probs(packed_531, duration_per_frame=dpf, config=fr_cfg)
    return primary_dec, fr_dec


def test_issue96_rust_and_python_rasterizer_bitwise_parity_and_sha256_ratio_parity():
    """Verify bit-exact SHA-256 ratio draws and uint32-exact Rust vs Python rasterization at ±30 cents."""
    from labels import (
        NoteEvent as LabelNoteEvent,
        PedalEvent as LabelPedalEvent,
        sample_tuning_jitter_ratio,
    )
    from maestro_dataset import ParsedMidi, PedalEvent as MaestroPedalEvent

    if HAS_RUST_AUGS and hasattr(modelutil, "sample_tuning_jitter_ratio"):
        for prob in (0.0, 0.2, 0.5, 1.0):
            for seed in range(250):
                py_r = sample_tuning_jitter_ratio(seed, prob, 30.0)
                rs_r = modelutil.sample_tuning_jitter_ratio(seed, prob, 30.0)
                if py_r is None:
                    assert rs_r is None
                else:
                    assert rs_r is not None
                    assert py_r == pytest.approx(rs_r, rel=0.0, abs=1e-15)

    notes = (
        LabelNoteEvent(0.113, 0.347, 39, 0.72),
        LabelNoteEvent(1.018, 1.244, 43, 0.81),  # sustained by pedal [1.15, 1.92]
        LabelNoteEvent(2.337, 2.791, 46, 0.64),
        LabelNoteEvent(4.925, 4.985, 51, 0.88),
        LabelNoteEvent(5.032, 5.081, 55, 0.79),  # pulled into 5.0s window when ratio > 1!
    )
    pedals = (
        LabelPedalEvent(1.150, 1.920, 1.0),
        LabelPedalEvent(4.850, 5.120, 1.0),
    )
    parsed = ParsedMidi(
        notes=[],
        pedal_events=[
            MaestroPedalEvent(1.150, 127),
            MaestroPedalEvent(1.920, 0),
            MaestroPedalEvent(4.850, 110),
            MaestroPedalEvent(5.120, 0),
        ],
        pedal_intervals=[(p.onset_sec, p.offset_sec) for p in pedals],
        duration_sec=10.0,
        label_notes=notes,
        label_pedals=pedals,
        has_pedal=True,
    )

    if HAS_RUST_AUGS and callable(getattr(modelutil, "MaestroTargetIndex", None)):
        for cents in (-30.0, -18.25, 0.0, 14.75, 30.0):
            ratio = float(2.0 ** (cents / 1200.0))
            for start_s, avail_s in ((0, 160_000), (1337, 150_000), (0, 40_500)):
                backing = (
                    250
                    if avail_s >= int(np.ceil(80_000 * ratio))
                    else int(np.ceil((avail_s * 250.0) / (80_000.0 * ratio)))
                )
                grid = (
                    (start_s, 16_000, 80_000)
                    if cents == 0.0 and avail_s >= 80_000
                    else (start_s, 16_000, 80_000, ratio, start_s + avail_s)
                )
                for apply_sustain in (True, False):
                    for include_fr in (True, False):
                        py_ev = parsed._to_frame_events_python(
                            250,
                            0,
                            0.02,
                            num_frames_with_backing_samples=backing,
                            apply_sustain=apply_sustain,
                            include_finger_release=include_fr,
                            window_start_sec=start_s / 16_000.0,
                            sample_grid=grid,
                        )
                        rs_ev = parsed.to_frame_events(
                            250,
                            0,
                            0.02,
                            num_frames_with_backing_samples=backing,
                            apply_sustain=apply_sustain,
                            include_finger_release=include_fr,
                            window_start_sec=start_s / 16_000.0,
                            sample_grid=grid,
                        )
                        assert py_ev.shape == rs_ev.shape
                        assert np.array_equal(py_ev.view(np.uint32), rs_ev.view(np.uint32)), (
                            f"Rust vs Python target mismatch at cents={cents}, grid={grid}, "
                            f"sustain={apply_sustain}, fr={include_fr}"
                        )

    # Also verify `to_pedal_frames(..., ratio=...)` shifts CC64 pedal transitions by `1 / ratio`
    for cents in (-30.0, 30.0):
        ratio = float(2.0 ** (cents / 1200.0))
        ped_frames = parsed.to_pedal_frames(250, 0, 0.02, window_start_sec=0.0, ratio=ratio, binary=True)
        first_on_f = int(np.argmax(ped_frames > 0.5))
        assert abs(first_on_f * 0.02 - (1.150 / ratio)) <= 0.02


def test_issue96_maestro_tuning_jitter_sub_2ms_alignment_and_no_silent_tail(tmp_path):
    """MAESTRO path: decoded onsets/offsets & audio transients match `t / ratio` within <= 2 ms
    on both sides of ratio=1.0, with zero silent tail when ratio > 1 and exact p=0 parity.
    """
    import csv
    from labels import VELOCITY_MASK_OFFSET
    from maestro_dataset import (
        MaestroSource,
        create_maestro_dataset_loader,
        create_mixed_dataset_loader,
        derive_maestro_window_jitter_seed,
        load_maestro_window,
    )

    root = tmp_path / "maestro_issue96"
    sr = 16_000
    dur = 5.0
    spw = int(sr * dur)  # 80,000
    num_frames = 250
    dpf = dur / num_frames  # 0.02s
    total_samples = 2 * spw  # 10.0s -> 2 windows

    # Continuous stereo background carrier + sharp bipolar transient click bursts at each note onset
    t = np.arange(total_samples, dtype=np.float64) / float(sr)
    base_l = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    base_r = 0.22 * np.cos(2.0 * np.pi * 440.0 * t)

    notes_spec = [
        (0.613, 0.941, 60, 100),  # C4 sustained by pedal [0.850, 1.537]
        (2.127, 2.619, 64, 96),   # E4 sub-frame onset & offset
        (3.744, 4.218, 67, 108),  # G4 sub-frame onset & offset
        (5.018, 5.056, 71, 102),  # B4 at [5.018s, 5.056s] -> lands at [4.932s, 4.969s] in split 0 at +30c!
        (6.415, 7.033, 72, 105),  # C5 in split 1
        (8.812, 9.347, 76, 98),   # E5 in split 1
    ]
    pedals_spec = [(0.850, 1.537)]

    # Superimpose a clean high-amplitude click impulse (16 samples = 1 ms) at each note onset
    for onset_s, _offset_s, _pitch, _vel in notes_spec:
        s_idx = int(round(onset_s * sr))
        if s_idx + 16 < total_samples:
            win = np.hanning(16)
            base_l[s_idx : s_idx + 16] += 0.95 * win
            base_r[s_idx : s_idx + 16] += 0.95 * win

    stereo_file = np.stack([base_l, base_r], axis=1).astype(np.float32)
    for sp in ("train", "validation"):
        (root / "2018").mkdir(parents=True, exist_ok=True)
        sf.write(str(root / f"2018/{sp}.wav"), stereo_file, sr, subtype="FLOAT")
        _write_issue96_midi(root / f"2018/{sp}.midi", notes_spec, pedals_spec)

    rows = [
        {
            "canonical_composer": "Test",
            "canonical_title": f"{sp} Piece",
            "split": sp,
            "year": "2018",
            "midi_filename": f"2018/{sp}.midi",
            "audio_filename": f"2018/{sp}.wav",
            "duration": "10.0",
        }
        for sp in ("train", "validation")
    ]
    with open(root / "maestro-v3.0.0.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    src = MaestroSource(
        maestro_dir=root,
        output_divisions=num_frames,
        sample_rate=sr,
        audio_duration=dur,
        split="train",
        apply_sustain=True,
        include_finger_release=True,
    )

    # 1. Direct `load_maestro_window` across explicit ratios on BOTH sides of 1.0
    onset_errs_lt1, offset_errs_lt1 = [], []
    onset_errs_gt1, offset_errs_gt1 = [], []
    for cents in (-30.0, -21.0, -9.5, 9.5, 21.0, 30.0):
        ratio = float(2.0 ** (cents / 1200.0))
        ev, au, ped = load_maestro_window(
            src.entries[0],
            split_idx=0,
            output_divisions=num_frames,
            sample_rate=sr,
            audio_duration=dur,
            parsed_midi=src._get_parsed_midi(0),
            window_spec=src.window_spec(0),
            rms_scale=src._get_piece_rms_scale(0, src.window_spec(0)),
            apply_sustain=True,
            include_pedal=True,
            include_finger_release=True,
            tuning_ratio=ratio,
        )
        assert ev.shape == (num_frames, 620)
        assert au.shape == (2, spw)
        assert ped.shape == (num_frames,)

        # No silent tail in final 100 ms (1,600 samples)
        tail_rms = float(np.sqrt(np.mean(au[:, -1600:].astype(np.float64) ** 2)))
        assert tail_rms > 0.15, f"cents={cents}: silent tail detected (RMS={tail_rms})"

        primary_dec, fr_dec = _decode_target_notes_and_finger_release(ev, dpf)
        assert fr_dec is not None

        # Expected sustain-extended notes in split 0
        expected_split0 = [
            (0.613, 1.537, 60 - 21, 0.941),  # C4 extended to 1.537s; raw finger release 0.941s
            (2.127, 2.619, 64 - 21, 2.619),
            (3.744, 4.218, 67 - 21, 4.218),
        ]
        if cents == 30.0:
            # At +30 cents (ratio ~ 1.01748), 5.018s / ratio = 4.9318s and 5.056s / ratio = 4.9691s!
            expected_split0.append((5.018, 5.056, 71 - 21, 5.056))

        for on_s, ext_off_s, key_idx, raw_off_s in expected_split0:
            exp_on = on_s / ratio
            exp_ext_off = ext_off_s / ratio
            exp_raw_off = raw_off_s / ratio

            p_match = [n for n in primary_dec.notes if n.key == key_idx]
            assert len(p_match) == 1, f"cents={cents} key={key_idx}: got {p_match}"
            on_err = abs(p_match[0].onset_sec - exp_on) * 1000.0
            off_err = abs(p_match[0].offset_sec - exp_ext_off) * 1000.0
            assert on_err <= 2.0, f"cents={cents} key={key_idx}: onset err {on_err:.3f} ms > 2 ms"
            assert off_err <= 2.0, f"cents={cents} key={key_idx}: offset err {off_err:.3f} ms > 2 ms"

            fr_match = [n for n in fr_dec.notes if n.key == key_idx]
            assert len(fr_match) == 1
            fr_off_err = abs(fr_match[0].offset_sec - exp_raw_off) * 1000.0
            assert fr_off_err <= 2.0, (
                f"cents={cents} key={key_idx}: finger-release offset err {fr_off_err:.3f} ms > 2 ms"
            )

            # Audio waveform click peak must ALSO land at `exp_on` within <= 2.0 ms!
            center_s = int(round(exp_on * sr))
            lo_s = max(0, center_s - 400)
            hi_s = min(spw, center_s + 400)
            peak_s = lo_s + int(np.argmax(au[0, lo_s:hi_s]))
            # Click window has Hanning peak at +7.5 samples (+0.47 ms) after onset_s
            expected_click_peak_sec = (on_s + 7.5 / sr) / ratio
            audio_vs_label_ms = abs((peak_s / float(sr)) - (p_match[0].onset_sec + (7.5 / sr) / ratio)) * 1000.0
            audio_abs_ms = abs((peak_s / float(sr)) - expected_click_peak_sec) * 1000.0
            assert audio_abs_ms <= 2.0 and audio_vs_label_ms <= 2.0

            # Velocity mask set at exact rounded onset frame
            vm_frames = np.flatnonzero(ev[:, VELOCITY_MASK_OFFSET + key_idx] > 0.5)
            assert len(vm_frames) == 1
            assert abs(int(vm_frames[0]) * dpf - exp_on) <= dpf * 0.5 + 1e-6

            if ratio < 1.0:
                onset_errs_lt1.append(on_err)
                offset_errs_lt1.append(off_err)
            else:
                onset_errs_gt1.append(on_err)
                offset_errs_gt1.append(off_err)

    assert max(onset_errs_lt1) <= 2.0 and max(offset_errs_lt1) <= 2.0
    assert max(onset_errs_gt1) <= 2.0 and max(offset_errs_gt1) <= 2.0

    # 2. End-to-end `create_maestro_dataset_loader` (random_crop=False & True), determinism across
    #    workers, no double-jitter, and exact `p=0.0` / validation / `--no-maestro-augment` parity!
    base_no_ts = list(
        create_maestro_dataset_loader(
            maestro_dir=root,
            batch_size=2,
            num_workers=0,
            num_epochs=2,
            split="train",
            sample_rate=sr,
            duration=dur,
            output_divisions=num_frames,
            transform_settings=None,
            seed=55,
            include_finger_release=True,
        )
    )
    base_p0 = list(
        create_maestro_dataset_loader(
            maestro_dir=root,
            batch_size=2,
            num_workers=0,
            num_epochs=2,
            split="train",
            sample_rate=sr,
            duration=dur,
            output_divisions=num_frames,
            transform_settings=TransformSettings(tuning_jitter_probability=0.0, seed=999),
            seed=55,
            include_finger_release=True,
        )
    )
    for (e_a, a_a), (e_b, a_b) in zip(base_no_ts, base_p0):
        np.testing.assert_array_equal(e_a, e_b)
        np.testing.assert_array_equal(a_a, a_b)

    # `--no-maestro-augment` (`augment_maestro=False`) keeps jitter completely OFF on MAESTRO
    mixed_no_aug = next(
        create_mixed_dataset_loader(
            bouncer_dir=None,
            maestro_dir=root,
            batch_size=2,
            num_workers=0,
            num_epochs=1,
            maestro_ratio=1.0,
            sample_rate=sr,
            duration=dur,
            output_divisions=num_frames,
            transform_settings=TransformSettings(tuning_jitter_probability=1.0, seed=999),
            augment_maestro=False,
            seed=55,
            include_finger_release=True,
        )
    )
    np.testing.assert_array_equal(mixed_no_aug[0], base_no_ts[0][0])
    np.testing.assert_array_equal(mixed_no_aug[1], base_no_ts[0][1])

    # Seeded determinism with `tuning_jitter_probability=1.0` across `num_workers=0` and `num_workers=2`
    # and across non-random crops (`random_crop=False`), with zero silent tails on ALL windows!
    ts_full = TransformSettings(tuning_jitter_probability=1.0, seed=2026)
    for rc in (False, True):
        b_w0 = list(
            create_maestro_dataset_loader(
                maestro_dir=root,
                batch_size=2,
                num_workers=0,
                num_epochs=3,
                split="train",
                sample_rate=sr,
                duration=dur,
                output_divisions=num_frames,
                transform_settings=ts_full,
                seed=55,
                include_finger_release=True,
                random_crop=rc,
            )
        )
        b_w2 = list(
            create_maestro_dataset_loader(
                maestro_dir=root,
                batch_size=2,
                num_workers=2,
                num_epochs=3,
                split="train",
                sample_rate=sr,
                duration=dur,
                output_divisions=num_frames,
                transform_settings=ts_full,
                seed=55,
                include_finger_release=True,
                random_crop=rc,
            )
        )
        for (e0, a0), (e2, a2) in zip(b_w0, b_w2):
            np.testing.assert_array_equal(e0, e2)
            np.testing.assert_array_equal(a0, a2)
            for item_idx in range(a0.shape[0]):
                tail_rms = float(
                    np.sqrt(np.mean(a0[item_idx, :, -1600:].astype(np.float64) ** 2))
                )
                assert tail_rms > 0.15, f"rc={rc}: silent tail RMS={tail_rms}"

    # Verify non-random crop (`random_crop=False`) through `create_maestro_dataset_loader`
    # does NOT double-jitter: dominant carrier frequency stays strictly within ±30 cents of 440 Hz!
    min_hz = 440.0 * (2.0 ** (-30.0 / 1200.0)) - 1.0
    max_hz = 440.0 * (2.0 ** (30.0 / 1200.0)) + 1.0
    jit_batches = list(
        create_maestro_dataset_loader(
            maestro_dir=root,
            batch_size=2,
            num_workers=0,
            num_epochs=6,
            split="train",
            sample_rate=sr,
            duration=dur,
            output_divisions=num_frames,
            transform_settings=TransformSettings(tuning_jitter_probability=1.0, seed=31415),
            seed=12,
            random_crop=False,
        )
    )
    freqs = np.fft.rfftfreq(spw, d=1.0 / sr)
    hann = np.hanning(spw)
    observed_peaks = []
    for _ev_b, au_b in jit_batches:
        for b in range(2):
            spec = np.abs(np.fft.rfft(au_b[b, 0].astype(np.float64) * hann))
            peak_hz = float(freqs[int(np.argmax(spec))])
            observed_peaks.append(peak_hz)
            assert min_hz <= peak_hz <= max_hz, (
                f"Carrier peak {peak_hz:.2f} Hz outside single ±30 cents [{min_hz:.2f}, {max_hz:.2f}] (double jitter?)"
            )
    assert any(p < 438.0 for p in observed_peaks) and any(p > 442.0 for p in observed_peaks)


@pytest.mark.skipif(not HAS_RUST_AUGS, reason="Compiled modelutil extension not available")
def test_issue96_bouncer_tuning_jitter_sub_2ms_alignment_no_silent_tail_and_farfield(
    tmp_path, monkeypatch
):
    """Synthetic Bouncer path (Rust + Grain + Python fallback): decoded onsets/offsets & audio
    clicks match `(t - s0/sr) / ratio` within <= 2 ms on both sides of ratio=1.0, no silent tail
    when ratio > 1, exact p=0 parity, and clean FarField Negative/Positive interaction.
    """
    from audio_to_midi_dataset import (
        AudioToMidiDatasetLoader,
        derive_bouncer_window_jitter_seed,
    )
    from grain_loader import create_dataset_loader
    from labels import PEDAL_MASK_INDEX, VELOCITY_MASK_OFFSET, sample_tuning_jitter_ratio

    bouncer_dir = tmp_path / "bouncer_issue96"
    bouncer_dir.mkdir(parents=True, exist_ok=True)
    sr = 16_000
    dur = 5.0
    spw = int(sr * dur)  # 80,000
    num_frames = 250
    dpf = dur / num_frames  # 0.02s
    total_samples = 2 * spw  # 10.0s -> 2 windows

    t = np.arange(total_samples, dtype=np.float64) / float(sr)
    base_l = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    base_r = 0.22 * np.cos(2.0 * np.pi * 440.0 * t)

    notes_csv = [
        (0.517, 0.312, 60, 100),  # C4 [0.517, 0.829], extended by pedal [0.750, 1.463]
        (1.934, 0.487, 64, 95),   # E4 [1.934, 2.421]
        (3.611, 0.522, 67, 108),  # G4 [3.611, 4.133]
        (5.032, 0.048, 71, 102),  # B4 [5.032, 5.080] -> pulled into split 0 final ~87ms when ratio > 1.007!
        (6.723, 0.614, 72, 104),  # C5 [6.723, 7.337] in split 1
    ]
    for onset_s, _dur_s, _pitch, _vel in notes_csv:
        s_idx = int(round(onset_s * sr))
        if s_idx + 16 < total_samples:
            win = np.hanning(16)
            base_l[s_idx : s_idx + 16] += 0.95 * win
            base_r[s_idx : s_idx + 16] += 0.95 * win

    sf.write(
        str(bouncer_dir / "clip_0.wav"),
        np.stack([base_l, base_r], axis=1).astype(np.float32),
        sr,
        subtype="FLOAT",
    )
    csv_lines = ["time,duration,key,velocity"] + [
        f"{on_s:.6f},{d_s:.6f},{p},{v}" for on_s, d_s, p, v in notes_csv
    ]
    (bouncer_dir / "clip_0.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    (bouncer_dir / "clip_0.pedal.csv").write_text(
        "time,duration,value\n0.750,0.713,1.0\n", encoding="utf-8"
    )

    # 1. `tuning_jitter_probability=0.0` produces bit-for-bit identical output to `load_samples`
    ev_ref, au_ref, names_ref = AudioToMidiDatasetLoader.load_samples(
        bouncer_dir,
        num_frames,
        ["clip_0"],
        sr,
        dur,
        apply_sustain=True,
        include_finger_release=True,
        random_crop_seed=77,
    )
    ev_p0, au_p0, names_p0 = AudioToMidiDatasetLoader.load_samples_with_transformations(
        bouncer_dir,
        num_frames,
        ["clip_0"],
        sr,
        dur,
        TransformSettings(tuning_jitter_probability=0.0, seed=123).to_modelutils(),
        apply_sustain=True,
        include_finger_release=True,
        random_crop_seed=77,
    )
    assert names_p0 == names_ref
    np.testing.assert_array_equal(ev_p0, ev_ref)
    np.testing.assert_array_equal(au_p0, au_ref)

    # 2. Sweep seeds with `tuning_jitter_probability=1.0` covering BOTH `ratio < 1` and `ratio > 1`
    #    (including a seed with `ratio > 1.011` on split 0 so the 5.032s tail note enters split 0!).
    sample_file_str = f"{bouncer_dir}/clip_0"
    clips_hash = AudioToMidiDatasetLoader._sha256_names_u64([sample_file_str])

    chosen_lt1_seed = None
    chosen_gt1_tail_seed = None
    for cand_seed in range(1, 500):
        j_s0 = derive_bouncer_window_jitter_seed(cand_seed, clips_hash, 0, 0, sample_file_str)
        r0 = sample_tuning_jitter_ratio(j_s0, 1.0, 30.0)
        if r0 is None:
            continue
        if r0 < 0.988 and chosen_lt1_seed is None:
            chosen_lt1_seed = (cand_seed, r0)
        if r0 > 1.015 and chosen_gt1_tail_seed is None:
            chosen_gt1_tail_seed = (cand_seed, r0)
        if chosen_lt1_seed is not None and chosen_gt1_tail_seed is not None:
            break

    assert chosen_lt1_seed is not None and chosen_gt1_tail_seed is not None

    min_hz = 440.0 * (2.0 ** (-30.0 / 1200.0)) - 1.0
    max_hz = 440.0 * (2.0 ** (30.0 / 1200.0)) + 1.0
    freqs = np.fft.rfftfreq(spw, d=1.0 / sr)
    hann = np.hanning(spw)

    for label_side, (aug_seed, ratio) in (("lt1", chosen_lt1_seed), ("gt1", chosen_gt1_tail_seed)):
        ts = TransformSettings(tuning_jitter_probability=1.0, seed=aug_seed).to_modelutils()
        # Test both fixed-grid (random_crop_seed=None) AND Python fallback parity!
        ev_r, au_r, _ = AudioToMidiDatasetLoader.load_samples_with_transformations(
            bouncer_dir,
            num_frames,
            ["clip_0"],
            sr,
            dur,
            ts,
            apply_sustain=True,
            include_finger_release=True,
        )
        assert ev_r.shape == (2, num_frames, 620)
        assert au_r.shape == (2, 2, spw)

        # Neither split 0 nor split 1 (near max_start) has a silent tail!
        for sp_i in (0, 1):
            tail_rms = float(np.sqrt(np.mean(au_r[sp_i, :, -1600:].astype(np.float64) ** 2)))
            assert tail_rms > 0.15, f"{label_side} split={sp_i}: silent tail RMS={tail_rms}"
            spec = np.abs(np.fft.rfft(au_r[sp_i, 0].astype(np.float64) * hann))
            peak_hz = float(freqs[int(np.argmax(spec))])
            assert min_hz <= peak_hz <= max_hz, (
                f"{label_side} split={sp_i}: carrier {peak_hz:.2f} Hz outside ±30c (double jitter?)"
            )

        primary_dec, fr_dec = _decode_target_notes_and_finger_release(ev_r[0], dpf)
        assert fr_dec is not None
        expected_s0 = [
            (0.517, 1.463, 60 - 21, 0.829),  # C4 sustain-extended to 1.463s; raw offset 0.829s
            (1.934, 2.421, 64 - 21, 2.421),
            (3.611, 4.133, 67 - 21, 4.133),
        ]
        if label_side == "gt1":
            # 5.032 / ratio < 4.958s and 5.080 / ratio < 5.005s -> onset + triangle inside split 0!
            expected_s0.append((5.032, 5.080, 71 - 21, 5.080))

        for on_s, ext_off_s, key_idx, raw_off_s in expected_s0:
            exp_on = on_s / ratio
            exp_off = min(dur, ext_off_s / ratio)
            exp_raw_off = min(dur, raw_off_s / ratio)

            p_match = [n for n in primary_dec.notes if n.key == key_idx]
            assert len(p_match) == 1, f"{label_side} key={key_idx}: got {p_match}"
            assert abs(p_match[0].onset_sec - exp_on) * 1000.0 <= 2.0
            if ext_off_s / ratio <= dur - 0.015:
                assert abs(p_match[0].offset_sec - exp_off) * 1000.0 <= 2.0

            fr_match = [n for n in fr_dec.notes if n.key == key_idx]
            assert len(fr_match) == 1
            if raw_off_s / ratio <= dur - 0.015:
                assert abs(fr_match[0].offset_sec - exp_raw_off) * 1000.0 <= 2.0

            # Audio click onset in waveform matches scaled time within <= 2.0 ms
            center_s = int(round(exp_on * sr))
            lo_s = max(0, center_s - 400)
            hi_s = min(spw, center_s + 400)
            peak_s = lo_s + int(np.argmax(au_r[0, 0, lo_s:hi_s]))
            expected_click_peak_sec = (on_s + 7.5 / sr) / ratio
            assert abs((peak_s / float(sr)) - expected_click_peak_sec) * 1000.0 <= 2.0

            # Velocity mask present at attack frame (including the 5.032s tail note when ratio > 1!)
            vm_frames = np.flatnonzero(ev_r[0, :, VELOCITY_MASK_OFFSET + key_idx] > 0.5)
            assert len(vm_frames) == 1

    # 3. Also verify Python random-crop fallback (`_preloaded_rust_supports_crop_seed = False`)
    #    matches native Rust `load_samples_with_transformations(..., random_crop_seed=...)`!
    ts_crop = TransformSettings(tuning_jitter_probability=1.0, seed=chosen_gt1_tail_seed[0])
    ev_rust_crop, au_rust_crop, _ = AudioToMidiDatasetLoader.load_samples_with_transformations(
        bouncer_dir,
        num_frames,
        ["clip_0"],
        sr,
        dur,
        ts_crop.to_modelutils(),
        apply_sustain=True,
        include_finger_release=True,
        random_crop_seed=19,
    )
    monkeypatch.setattr(AudioToMidiDatasetLoader, "_preloaded_rust_supports_crop_seed", False)
    ev_py_crop, au_py_crop, _ = AudioToMidiDatasetLoader.load_samples_with_transformations(
        bouncer_dir,
        num_frames,
        ["clip_0"],
        sr,
        dur,
        ts_crop.to_modelutils(),
        apply_sustain=True,
        include_finger_release=True,
        random_crop_seed=19,
    )
    monkeypatch.setattr(AudioToMidiDatasetLoader, "_preloaded_rust_supports_crop_seed", True)
    np.testing.assert_array_equal(ev_rust_crop, ev_py_crop)
    np.testing.assert_allclose(au_rust_crop, au_py_crop, atol=1e-5, rtol=1e-5)

    # 4. Far-field interaction:
    #    - `FarFieldRole::Negative` with `tuning_jitter_probability=1.0` strictly hard-zeros all
    #      piano/pedal/finger-release targets (`pedal_mask = 1.0`).
    #    - `FarFieldRole::Positive` with `tuning_jitter_probability=1.0` preserves pre-jittered targets.
    ts_ff_neg = TransformSettings(
        tuning_jitter_probability=1.0,
        farfield_negative_probability=1.0,
        label_smoothing_alpha=0.02,
        seed=404,
    )
    ev_neg, au_neg, _ = AudioToMidiDatasetLoader.load_samples_with_transformations(
        bouncer_dir,
        num_frames,
        ["clip_0"],
        sr,
        dur,
        ts_ff_neg.to_modelutils(),
        apply_sustain=True,
        include_finger_release=True,
    )
    assert np.all(np.isfinite(au_neg))
    np.testing.assert_array_equal(ev_neg[:, :, PEDAL_MASK_INDEX], 1.0)
    non_pedal_mask = np.delete(ev_neg, PEDAL_MASK_INDEX, axis=2)
    np.testing.assert_array_equal(non_pedal_mask, 0.0)

    ts_ff_pos = TransformSettings(
        tuning_jitter_probability=1.0,
        farfield_probability=1.0,
        seed=chosen_gt1_tail_seed[0],
    )
    ev_pos, au_pos, _ = AudioToMidiDatasetLoader.load_samples_with_transformations(
        bouncer_dir,
        num_frames,
        ["clip_0"],
        sr,
        dur,
        ts_ff_pos.to_modelutils(),
        apply_sustain=True,
        include_finger_release=True,
    )
    ts_dry = TransformSettings(
        tuning_jitter_probability=1.0,
        seed=chosen_gt1_tail_seed[0],
    )
    ev_dry, _au_dry, _ = AudioToMidiDatasetLoader.load_samples_with_transformations(
        bouncer_dir,
        num_frames,
        ["clip_0"],
        sr,
        dur,
        ts_dry.to_modelutils(),
        apply_sustain=True,
        include_finger_release=True,
    )
    np.testing.assert_array_equal(ev_pos, ev_dry)
    assert np.all(np.isfinite(au_pos))

    # 5. Grain `create_dataset_loader` determinism with `tuning_jitter_probability=1.0`
    g1 = list(
        create_dataset_loader(
            dataset_dir=bouncer_dir,
            batch_size=2,
            num_workers=0,
            num_epochs=2,
            sample_rate=sr,
            duration=dur,
            output_divisions=num_frames,
            transform_settings=TransformSettings(tuning_jitter_probability=1.0, seed=808),
            seed=42,
            mini_batch_size=1,
            include_finger_release=True,
        )
    )
    g2 = list(
        create_dataset_loader(
            dataset_dir=bouncer_dir,
            batch_size=2,
            num_workers=0,
            num_epochs=2,
            sample_rate=sr,
            duration=dur,
            output_divisions=num_frames,
            transform_settings=TransformSettings(tuning_jitter_probability=1.0, seed=808),
            seed=42,
            mini_batch_size=1,
            include_finger_release=True,
        )
    )
    for (e1, a1), (e2, a2) in zip(g1, g2):
        np.testing.assert_array_equal(e1, e2)
        np.testing.assert_array_equal(a1, a2)


def test_issue96_review_edge_cases_fallbacks_short_clips_44k_and_validation(
    tmp_path, monkeypatch
):
    """Targeted regression tests for Opus 5.6 + GPT-6.3-Astra pre-commit review items:
    1. Stale PyO3 `MaestroTargetIndex` `ValueError('expected tuple of length 3...')` fallback
       (while re-raising unrelated `ValueError`s), plus stale Bouncer extension fallback & zero
       in-place mutation of caller `transform_settings`.
    2. Direct `_resample_tuning_jitter_window_numpy` vs Rust `modelutil.resample_tuning_jitter_window`
       numerical parity and `pre_offset + eff_avail` sinc tap bounding against post-EOF samples.
    3. Exact `compute_jittered_backing_frames(65928, 80000, 250, 1.005) == 205` ceiling guard,
       `tuning_jitter_probability` `[0, 1]` non-bool validation, and `N < total < ceil(N * r)` (`start = 0`) branch.
    4. Short clip through BOTH MAESTRO and Bouncer loaders verifying ALL 620 target channels are
       clean past physical EOF (including float-drift `(64002 / 44100) * 44100` exact-EOF events).
    5. MAESTRO 44.1 kHz -> 16 kHz resampling with tuning jitter enabled and validation-split zero-jitter guard.
    """
    import csv
    import warnings
    import audio_to_midi_dataset as a2m_mod
    import maestro_dataset as md_mod
    from audio_to_midi_dataset import (
        AudioToMidiDatasetLoader,
        _resample_tuning_jitter_window_numpy,
    )
    from labels import (
        NoteEvent as LabelNoteEvent,
        PEDAL_MASK_INDEX,
        PedalEvent as LabelPedalEvent,
        compute_jittered_backing_frames,
        resolve_jittered_window_bounds,
    )
    from maestro_dataset import (
        MaestroSource,
        ParsedMidi,
        create_maestro_dataset_loader,
        load_maestro_window,
    )
    import train as train_module

    # --- A) `tuning_jitter_probability` [0, 1] finite non-bool validation parity ---
    for bad_p in (-0.01, 1.01, float("nan"), float("inf"), True, np.bool_(True)):
        with pytest.raises(ValueError):
            TransformSettings(tuning_jitter_probability=bad_p)  # type: ignore[arg-type]
        if HAS_RUST_AUGS:
            with pytest.raises(ValueError):
                modelutil.DatasetTransfromSettings(tuning_jitter_probability=bad_p)
            rs_obj = modelutil.DatasetTransfromSettings()
            with pytest.raises(ValueError):
                rs_obj.tuning_jitter_probability = bad_p
            if hasattr(modelutil, "sample_tuning_jitter_ratio"):
                with pytest.raises(ValueError):
                    modelutil.sample_tuning_jitter_ratio(7, bad_p, 30.0)

    # --- B) Exact backing-frame ceiling guard (`A=65928, N=80000, T=250, r=1.005` -> `205`, NOT `206`) ---
    assert compute_jittered_backing_frames(65_928, 80_000, 250, 1.005) == 205
    assert compute_jittered_backing_frames(65_929, 80_000, 250, 1.005) == 206

    # --- C) `N < total_samples < ceil(N * r)` (`start = 0` clamp branch) ---
    ratio_p30 = float(2.0 ** (30.0 / 1200.0))  # ceil(80000 * r) == 81399
    eff_s, av_s, vf_s, pre_s, rd_s = resolve_jittered_window_bounds(
        500, 80_500, 80_000, 250, ratio_p30
    )
    assert (eff_s, av_s, pre_s, rd_s) == (0, 80_500, 0, 80_500)
    assert vf_s == compute_jittered_backing_frames(80_500, 80_000, 250, ratio_p30)

    mid_dir = tmp_path / "bouncer_between_n_and_nr"
    mid_dir.mkdir(parents=True, exist_ok=True)
    t_mid = np.arange(80_500, dtype=np.float64) / 16_000.0
    sf.write(
        str(mid_dir / "mid.wav"),
        np.stack([0.3 * np.sin(2 * np.pi * 440 * t_mid), 0.3 * np.cos(2 * np.pi * 440 * t_mid)], axis=1).astype(np.float32),
        16_000,
        subtype="FLOAT",
    )
    (mid_dir / "mid.csv").write_text("time,duration,key,velocity\n0.400,0.300,60,100\n", encoding="utf-8")
    # Pick a seed that produces `ratio > 1.01` on `mid` and a `random_crop_seed` that picks `raw_start > 0`
    mid_file_str = f"{mid_dir}/mid"
    mid_hash = AudioToMidiDatasetLoader._sha256_names_u64([mid_file_str])
    from audio_to_midi_dataset import derive_bouncer_window_jitter_seed, derive_crop_start_sample
    from labels import sample_tuning_jitter_ratio

    crop_seed_nonzero = next(
        cs for cs in range(1, 200) if derive_crop_start_sample(cs, 0, 0, 80_500, 80_000)[0] > 0
    )
    aug_seed_gt1 = next(
        s
        for s in range(1, 300)
        if (sample_tuning_jitter_ratio(derive_bouncer_window_jitter_seed(s, mid_hash, 0, 0, mid_file_str), 1.0, 30.0) or 1.0) > 1.012
    )
    ev_mid, au_mid, _ = AudioToMidiDatasetLoader.load_samples_with_transformations(
        mid_dir,
        250,
        ["mid"],
        16_000,
        5.0,
        TransformSettings(tuning_jitter_probability=1.0, seed=aug_seed_gt1).to_modelutils(),
        random_crop_seed=crop_seed_nonzero,
    )
    r_mid = sample_tuning_jitter_ratio(
        derive_bouncer_window_jitter_seed(aug_seed_gt1, mid_hash, 0, 0, mid_file_str), 1.0, 30.0
    )
    assert r_mid is not None
    exp_vf_mid = compute_jittered_backing_frames(80_500, 80_000, 250, r_mid)
    assert ev_mid.shape == (1, 250, 444)
    assert np.all(np.isfinite(au_mid))
    # Because `eff_start` clamped to `0` (not `raw_start > 0`), decoded onset is `0.400 / r_mid` (within <= 2ms)!
    mid_dec, _ = _decode_target_notes_and_finger_release(ev_mid[0], 0.02)
    assert len(mid_dec.notes) == 1
    assert abs(mid_dec.notes[0].onset_sec - (0.400 / r_mid)) * 1000.0 <= 2.0
    if exp_vf_mid < 250:
        np.testing.assert_array_equal(ev_mid[0, exp_vf_mid:, :], 0.0)

    # --- D) Direct NumPy vs Rust 8-tap Hann-sinc parity & `pre_offset + eff_avail` tap bounding ---
    if HAS_RUST_AUGS and hasattr(modelutil, "resample_tuning_jitter_window"):
        rng = np.random.default_rng(96)
        t_sig = np.arange(4200, dtype=np.float64) / 16_000.0
        clean_sig = np.stack(
            [
                0.4 * np.sin(2.0 * np.pi * 330.0 * t_sig) + 0.15 * np.sin(2.0 * np.pi * 1100.0 * t_sig),
                0.35 * np.cos(2.0 * np.pi * 440.0 * t_sig) + 0.1 * rng.standard_normal(4200),
            ],
            axis=0,
        ).astype(np.float32)
        # Poison samples past `pre_offset + avail_after` (3 + 4080 = 4083) with NaN / 1e9 spikes
        poisoned = clean_sig.copy()
        poisoned[:, 4083:] = np.float32("nan")
        for cents in (-30.0, -11.0, 0.0, 14.0, 30.0):
            ratio = float(2.0 ** (cents / 1200.0))
            np_out = _resample_tuning_jitter_window_numpy(
                poisoned, ratio=ratio, out_len=4000, pre_offset=3, avail_after=4080
            )
            rs_out = modelutil.resample_tuning_jitter_window(
                poisoned, ratio, 4000, 3, 4080
            )
            assert np.all(np.isfinite(np_out)) and np.all(np.isfinite(rs_out))
            np.testing.assert_allclose(rs_out, np_out, atol=2e-4, rtol=2e-4)

    # --- E) Stale PyO3 `MaestroTargetIndex` `ValueError` fallback + unrelated `ValueError` re-raise ---
    parsed_fb = ParsedMidi(
        notes=[],
        pedal_events=[],
        pedal_intervals=[(0.5, 1.2)],
        duration_sec=5.0,
        label_notes=(LabelNoteEvent(0.42, 0.85, 39, 0.75),),
        label_pedals=(LabelPedalEvent(0.5, 1.2, 1.0),),
        has_pedal=True,
    )
    calls = {"3tuple": 0, "5tuple": 0}

    class _StalePyO3TargetIndex:
        def to_frame_events(
            self, nf, sf_i, dpf_f, backing=None, sust=False, fr=False, sec=None, grid=None
        ):
            if grid is not None and len(grid) != 3:
                calls["5tuple"] += 1
                raise ValueError(
                    f"expected tuple of length 3, but got tuple of length {len(grid)}"
                )
            calls["3tuple"] += 1
            return parsed_fb._to_frame_events_python(
                nf,
                sf_i,
                dpf_f,
                num_frames_with_backing_samples=backing,
                apply_sustain=sust,
                include_finger_release=fr,
                window_start_sec=sec,
                sample_grid=grid,
            )

    monkeypatch.setattr(md_mod, "_RUST_TARGET_INDEX_GRID_MODE", "grid")
    monkeypatch.setattr(md_mod, "_RUST_TARGET_INDEX_JITTER_GRID_SUPPORTED", None)
    monkeypatch.setattr(md_mod, "_WARNED_LEGACY_MAESTRO_JITTER_GRID", False)
    monkeypatch.setattr(parsed_fb, "_get_rust_target_index", lambda: _StalePyO3TargetIndex())

    with pytest.warns(RuntimeWarning, match="predates tuning-jitter sample_grid"):
        fb_jit = parsed_fb.to_frame_events(
            250,
            0,
            0.02,
            apply_sustain=True,
            include_finger_release=True,
            window_start_sec=0.0,
            sample_grid=(0, 16_000, 80_000, 1.015, 160_000),
        )
    ref_jit = parsed_fb._to_frame_events_python(
        250,
        0,
        0.02,
        apply_sustain=True,
        include_finger_release=True,
        window_start_sec=0.0,
        sample_grid=(0, 16_000, 80_000, 1.015, 160_000),
    )
    assert calls["5tuple"] == 1
    assert np.array_equal(fb_jit.view(np.uint32), ref_jit.view(np.uint32))
    # Unjittered 3-tuple STILL uses the Rust index (`_RUST_TARGET_INDEX_GRID_MODE` remained `'grid'`)!
    _ = parsed_fb.to_frame_events(250, 0, 0.02, window_start_sec=0.0, sample_grid=(0, 16_000, 80_000))
    assert calls["3tuple"] == 1

    # Unrelated ValueError MUST propagate rather than being swallowed!
    class _BrokenTargetIndex:
        def to_frame_events(self, *args, **kwargs):
            raise ValueError("unrelated corruption error")

    monkeypatch.setattr(md_mod, "_RUST_TARGET_INDEX_JITTER_GRID_SUPPORTED", None)
    monkeypatch.setattr(parsed_fb, "_get_rust_target_index", lambda: _BrokenTargetIndex())
    with pytest.raises(ValueError, match="unrelated corruption error"):
        parsed_fb.to_frame_events(
            250, 0, 0.02, window_start_sec=0.0, sample_grid=(0, 16_000, 80_000, 1.015, 160_000)
        )

    # Stale Bouncer extension (missing `resample_tuning_jitter_window`) warns once, routes through
    # corrected Python pre-rasterization fallback, and NEVER mutates caller `settings` in place!
    if HAS_RUST_AUGS:
        monkeypatch.delattr(a2m_mod.modelutil, "resample_tuning_jitter_window", raising=False)
        monkeypatch.setattr(AudioToMidiDatasetLoader, "_warned_legacy_jitter_fallback", False)
        caller_rs_settings = TransformSettings(
            tuning_jitter_probability=1.0, gain_probability=0.5, seed=777
        ).to_modelutils()
        with pytest.warns(RuntimeWarning, match="predates pre-rasterization tuning jitter"):
            ev_stale, au_stale, _ = AudioToMidiDatasetLoader.load_samples_with_transformations(
                mid_dir, 250, ["mid"], 16_000, 5.0, caller_rs_settings
            )
        assert caller_rs_settings.tuning_jitter_probability == 1.0
        assert caller_rs_settings.seed == 777
        assert ev_stale.shape == (1, 250, 444) and np.all(np.isfinite(au_stale))

    # --- F) Short clip through BOTH MAESTRO and Bouncer loaders: ALL 620 channels clean past EOF ---
    # Test with `40,500` samples @ 16 kHz (2.53125s < 5.0s) AND float-drift `64,002 / 44,100` exact-EOF check!
    drift_parsed = ParsedMidi(
        notes=[],
        pedal_events=[],
        pedal_intervals=[(64_002.0 / 44_100.0, 2.0)],
        duration_sec=3.0,
        label_notes=(LabelNoteEvent(64_002.0 / 44_100.0, 1.8, 42, 0.8),),
        label_pedals=(LabelPedalEvent(64_002.0 / 44_100.0, 2.0, 1.0),),
        has_pedal=True,
    )
    drift_vf = compute_jittered_backing_frames(64_002, 44_100 * 5, 250, 0.985)
    for drift_ev in (
        drift_parsed._to_frame_events_python(
            250,
            0,
            0.02,
            num_frames_with_backing_samples=drift_vf,
            apply_sustain=True,
            include_finger_release=True,
            window_start_sec=0.0,
            sample_grid=(0, 44_100, 44_100 * 5, 0.985, 64_002),
        ),
        drift_parsed.to_frame_events(
            250,
            0,
            0.02,
            num_frames_with_backing_samples=drift_vf,
            apply_sustain=True,
            include_finger_release=True,
            window_start_sec=0.0,
            sample_grid=(0, 44_100, 44_100 * 5, 0.985, 64_002),
        ),
    ):
        non_pm = np.delete(drift_ev, PEDAL_MASK_INDEX, axis=1)
        np.testing.assert_array_equal(non_pm, 0.0)
        np.testing.assert_array_equal(drift_ev[drift_vf:, PEDAL_MASK_INDEX], 0.0)

    short_samples = 40_500  # 2.53125s @ 16 kHz
    short_eof_sec = short_samples / 16_000.0
    t_sh = np.arange(short_samples, dtype=np.float64) / 16_000.0
    sh_wav = np.stack(
        [0.3 * np.sin(2 * np.pi * 440 * t_sh), 0.3 * np.cos(2 * np.pi * 440 * t_sh)], axis=1
    ).astype(np.float32)

    # 1) Bouncer short clip with in-bounds note (key 39 @ 0.50s) + post-EOF note (key 50 @ 2.533s) & post-EOF pedal
    sh_bdir = tmp_path / "short_bouncer"
    sh_bdir.mkdir(parents=True, exist_ok=True)
    sf.write(str(sh_bdir / "sh.wav"), sh_wav, 16_000, subtype="FLOAT")
    (sh_bdir / "sh.csv").write_text(
        f"time,duration,key,velocity\n0.500,0.300,60,100\n{short_eof_sec:.6f},0.200,71,105\n2.540,0.200,72,110\n",
        encoding="utf-8",
    )
    (sh_bdir / "sh.pedal.csv").write_text(
        f"time,duration,value\n0.450,0.500,1.0\n{short_eof_sec:.6f},0.400,1.0\n",
        encoding="utf-8",
    )
    sh_ev_b, sh_au_b, _ = AudioToMidiDatasetLoader.load_samples_with_transformations(
        sh_bdir,
        250,
        ["sh"],
        16_000,
        5.0,
        TransformSettings(tuning_jitter_probability=1.0, seed=11).to_modelutils(),
        apply_sustain=True,
        include_finger_release=True,
    )
    assert sh_ev_b.shape == (1, 250, 620)
    sh_valid_mask = sh_ev_b[0, :, PEDAL_MASK_INDEX] > 0.5
    sh_vf = int(np.sum(sh_valid_mask))
    assert 120 <= sh_vf <= 130
    # All frames >= sh_vf are strictly 0 across all 620 channels!
    np.testing.assert_array_equal(sh_ev_b[0, sh_vf:, :], 0.0)
    # Post-EOF keys (71-21=50 and 72-21=51) have strictly 0 across ALL note & finger-release channels on ALL frames!
    for post_key in (50, 51):
        for block_off in (0, 88, 176, 264, 356, 444, 532):
            np.testing.assert_array_equal(sh_ev_b[0, :, block_off + post_key], 0.0)
    # Audio tail well past `ceil(40500 / r_min)` is strictly zero
    np.testing.assert_array_equal(sh_au_b[0, :, 42_000:], 0.0)

    # 2) MAESTRO short clip with post-EOF note & pedal across all 620 channels
    sh_mdir = tmp_path / "short_maestro"
    (sh_mdir / "2018").mkdir(parents=True, exist_ok=True)
    sf.write(str(sh_mdir / "2018/sh.wav"), sh_wav, 16_000, subtype="FLOAT")
    _write_issue96_midi(
        sh_mdir / "2018/sh.midi",
        [(0.500, 0.800, 60, 100), (2.535, 2.800, 71, 105)],
        [(0.450, 0.950), (2.535, 2.900)],
    )
    with open(sh_mdir / "maestro-v3.0.0.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "canonical_composer",
                "canonical_title",
                "split",
                "year",
                "midi_filename",
                "audio_filename",
                "duration",
            ],
        )
        w.writeheader()
        w.writerow(
            {
                "canonical_composer": "Test",
                "canonical_title": "Short",
                "split": "train",
                "year": "2018",
                "midi_filename": "2018/sh.midi",
                "audio_filename": "2018/sh.wav",
                "duration": "2.53",
            }
        )
    sh_msrc = MaestroSource(
        maestro_dir=sh_mdir,
        output_divisions=250,
        sample_rate=16_000,
        audio_duration=5.0,
        split="train",
        apply_sustain=True,
        include_finger_release=True,
    )
    for cents in (-30.0, 30.0):
        r_sh = float(2.0 ** (cents / 1200.0))
        m_ev, m_au = load_maestro_window(
            sh_msrc.entries[0],
            split_idx=0,
            output_divisions=250,
            sample_rate=16_000,
            audio_duration=5.0,
            parsed_midi=sh_msrc._get_parsed_midi(0),
            window_spec=sh_msrc.window_spec(0),
            rms_scale=sh_msrc._get_piece_rms_scale(0, sh_msrc.window_spec(0)),
            apply_sustain=True,
            include_finger_release=True,
            tuning_ratio=r_sh,
        )
        exp_vf_sh = compute_jittered_backing_frames(short_samples, 80_000, 250, r_sh)
        np.testing.assert_array_equal(m_ev[exp_vf_sh:, :], 0.0)
        for block_off in (0, 88, 176, 264, 356, 444, 532):
            np.testing.assert_array_equal(m_ev[:, block_off + (71 - 21)], 0.0)
        np.testing.assert_array_equal(m_au[:, 42_000:], 0.0)

    # --- G) MAESTRO 44.1 kHz -> 16 kHz resampling with tuning jitter + Validation split zero-jitter ---
    m44_dir = tmp_path / "maestro_44k"
    (m44_dir / "2018").mkdir(parents=True, exist_ok=True)
    sr_src = 44_100
    dur_44 = 4.0  # two 2.0s windows @ 16 kHz (spw=32000, num_frames=100)
    total_44 = int(sr_src * dur_44)
    t44 = np.arange(total_44, dtype=np.float64) / float(sr_src)
    w44_l = 0.25 * np.sin(2.0 * np.pi * 440.0 * t44)
    w44_r = 0.22 * np.cos(2.0 * np.pi * 440.0 * t44)
    notes_44 = [(0.413, 0.782, 60, 100), (1.317, 1.711, 64, 96), (2.512, 2.944, 67, 104)]
    for on_s, _off_s, _p, _v in notes_44:
        idx44 = int(round(on_s * sr_src))
        burst = np.hanning(44)
        w44_l[idx44 : idx44 + 44] += 0.95 * burst
        w44_r[idx44 : idx44 + 44] += 0.95 * burst
    for sp_name in ("train", "validation"):
        sf.write(
            str(m44_dir / f"2018/{sp_name}.wav"),
            np.stack([w44_l, w44_r], axis=1).astype(np.float32),
            sr_src,
            subtype="FLOAT",
        )
        _write_issue96_midi(m44_dir / f"2018/{sp_name}.midi", notes_44, [(0.700, 1.100)])
    with open(m44_dir / "maestro-v3.0.0.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "canonical_composer",
                "canonical_title",
                "split",
                "year",
                "midi_filename",
                "audio_filename",
                "duration",
            ],
        )
        w.writeheader()
        for sp_name in ("train", "validation"):
            w.writerow(
                {
                    "canonical_composer": "Test",
                    "canonical_title": sp_name,
                    "split": sp_name,
                    "year": "2018",
                    "midi_filename": f"2018/{sp_name}.midi",
                    "audio_filename": f"2018/{sp_name}.wav",
                    "duration": "4.0",
                }
            )

    src_44 = MaestroSource(
        maestro_dir=m44_dir,
        output_divisions=100,
        sample_rate=16_000,
        audio_duration=2.0,
        split="train",
        apply_sustain=True,
        include_finger_release=True,
    )
    # Shifted start_sample=400 (> 3) exercises `pre_offset=3` AND `post_with_guard` through `resample_poly`!
    for cents in (-30.0, 30.0):
        r44 = float(2.0 ** (cents / 1200.0))
        ev44, au44 = load_maestro_window(
            src_44.entries[0],
            split_idx=0,
            output_divisions=100,
            sample_rate=16_000,
            audio_duration=2.0,
            parsed_midi=src_44._get_parsed_midi(0),
            window_spec=src_44.window_spec(0),
            rms_scale=src_44._get_piece_rms_scale(0, src_44.window_spec(0)),
            apply_sustain=True,
            include_finger_release=True,
            start_sample_override=400,
            tuning_ratio=r44,
        )
        assert au44.shape == (2, 32_000)
        tail_rms_44 = float(np.sqrt(np.mean(au44[:, -1600:].astype(np.float64) ** 2)))
        assert tail_rms_44 > 0.15
        dec44, _ = _decode_target_notes_and_finger_release(ev44, 0.02)
        exp_on_0 = (0.413 - 400.0 / 16_000.0) / r44
        m0 = [n for n in dec44.notes if n.key == 60 - 21]
        assert len(m0) == 1 and abs(m0[0].onset_sec - exp_on_0) * 1000.0 <= 2.0
        c_s = int(round(exp_on_0 * 16_000))
        pk_s = (c_s - 200) + int(np.argmax(au44[0, c_s - 200 : c_s + 200]))
        exp_click_44 = (0.413 + 21.5 / sr_src - 400.0 / 16_000.0) / r44
        assert abs(pk_s / 16_000.0 - exp_click_44) * 1000.0 <= 2.0

    # Validation split stays 100% jitter-free even when `TransformSettings(tuning_jitter_probability=1.0)` is passed!
    val_clean = next(
        create_maestro_dataset_loader(
            maestro_dir=m44_dir,
            batch_size=2,
            num_workers=0,
            num_epochs=1,
            split="validation",
            sample_rate=16_000,
            duration=2.0,
            output_divisions=100,
            transform_settings=None,
            seed=42,
        )
    )
    val_with_tj = next(
        create_maestro_dataset_loader(
            maestro_dir=m44_dir,
            batch_size=2,
            num_workers=0,
            num_epochs=1,
            split="validation",
            sample_rate=16_000,
            duration=2.0,
            output_divisions=100,
            transform_settings=TransformSettings(tuning_jitter_probability=1.0, seed=99),
            seed=42,
        )
    )
    np.testing.assert_array_equal(val_with_tj[0], val_clean[0])
    np.testing.assert_array_equal(val_with_tj[1], val_clean[1])
