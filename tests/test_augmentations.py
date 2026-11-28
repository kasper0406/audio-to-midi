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
