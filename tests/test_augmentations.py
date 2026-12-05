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


def test_transform_settings_drops_cut_and_rotate_and_adds_new_probabilities():
    field_names = {f.name for f in dataclasses.fields(TransformSettings)}
    assert "cut_probability" not in field_names
    assert "rotate_probability" not in field_names
    assert "random_erasing_probability" in field_names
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
        random_erasing_probability=0.1,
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
def test_random_erasing_masks_audio_and_labels_consistently():
    num_samples = 4000
    num_frames = 40  # 100 samples/frame
    audio_list = [np.full((2, num_samples), 0.5, dtype=np.float32) for _ in range(4)]
    events_list = []
    for _ in range(4):
        ev = np.zeros((num_frames, MIDI_EVENT_VOCCAB_SIZE), dtype=np.float32)
        ev[:, 39] = 0.85
        events_list.append(ev)

    s1 = TransformSettings(random_erasing_probability=1.0, seed=42).to_modelutils()
    s2 = TransformSettings(random_erasing_probability=1.0, seed=42).to_modelutils()

    out_a1, out_e1 = modelutil.apply_augmentations(audio_list, events_list, 16000, s1)
    out_a2, out_e2 = modelutil.apply_augmentations(audio_list, events_list, 16000, s2)

    for a1, a2, e1, e2 in zip(out_a1, out_a2, out_e1, out_e2):
        assert np.array_equal(a1, a2)
        assert np.array_equal(e1, e2)
        assert a1.shape == (2, num_samples)
        assert e1.shape == (num_frames, MIDI_EVENT_VOCCAB_SIZE)
        assert np.all(np.isfinite(a1))

        erased = 0
        for f in range(num_frames):
            s0 = f * (num_samples // num_frames)
            s1_idx = (f + 1) * (num_samples // num_frames)
            audio_zero = bool(np.all(a1[:, s0:s1_idx] == 0.0))
            label_zero = bool(np.all(e1[f] == 0.0))
            assert audio_zero == label_zero
            if audio_zero:
                erased += 1
        assert 1 <= erased <= 4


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
        random_erasing_probability=0.5,
        mixup_probability=0.5,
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
        random_erasing_probability=0.5,
        mixup_probability=0.5,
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


def test_mixup_sole_attack_over_sustain_tail_and_tuning_jitter_313_isolated_attack():
    """Verify MixUp preserves sole attack velocity over sustain tail, and tuning jitter never drops isolated 1-frame attacks."""
    from labels import FRAME_OFFSET, VELOCITY_MASK_OFFSET, VELOCITY_OFFSET
    from maestro_dataset import _apply_transformations_numpy

    # 1. MixUp: sample 0 attacks key 42 (vel=0.92, mask=1), sample 1 sustains key 42 (vel=0.20, frame=1, mask=0)
    audio = np.full((2, 2, 800), 0.5, dtype=np.float32)
    events = np.zeros((2, 20, MIDI_EVENT_VOCCAB_SIZE), dtype=np.float32)
    events[0, 5, FRAME_OFFSET + 42] = 1.0
    events[0, 5, VELOCITY_OFFSET + 42] = 0.92
    events[0, 5, VELOCITY_MASK_OFFSET + 42] = 1.0
    events[1, 5, FRAME_OFFSET + 42] = 1.0
    events[1, 5, VELOCITY_OFFSET + 42] = 0.20
    # mask on sample 1 is 0.0 (sustain tail)

    ts_mix = TransformSettings(mixup_probability=1.0, seed=42)
    ev_np, _ = _apply_transformations_numpy(
        events, audio, ts_mix, is_mono=[True, True], allow_stereo_augment_on_mono=False,
        rng=np.random.default_rng(42),
    )
    for idx in range(2):
        assert ev_np[idx, 5, VELOCITY_MASK_OFFSET + 42] == 1.0
        assert ev_np[idx, 5, VELOCITY_OFFSET + 42] == pytest.approx(0.92, abs=1e-6)

    if HAS_RUST_AUGS:
        _, ev_r = modelutil.transform_events_and_audio(
            audio, events, ts_mix.to_modelutils(), is_mono=[True, True], allow_stereo_augment_on_mono=False, sample_rate=16000
        )
        for idx in range(2):
            assert ev_r[idx, 5, VELOCITY_MASK_OFFSET + 42] == 1.0
            assert ev_r[idx, 5, VELOCITY_OFFSET + 42] == pytest.approx(0.92, abs=1e-6)

        # 2. Tuning jitter with seed=2 on 313-frame clip must preserve isolated 1-frame velocity_mask attacks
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
