import sys
import types

if "modelutil" not in sys.modules:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from export import COREML_OUTPUT_NAMES, export_model_to_coreml, export_model_to_stablehlo
from labels import (
    NUM_PEDAL_CHANNELS,
    NUM_PIANO_KEYS,
    ONSET_SLICE,
    NoteEvent,
    PedalEvent,
    build_factored_targets,
)
from losses import compute_transcription_loss
from model import (
    OutputSequenceGenerator,
    TranscriptionHeads,
    count_model_parameters,
    model_config,
)
from rope import precompute_frequencies
from stems import (
    AcousticConv2dBackbone,
    DFTStem,
    LogFreqProjection,
    MultiResDFTStem,
    STFTConv1d,
    VALID_STEMS,
    build_logfreq_filterbank,
    hann_window,
    logfreq_bin_centers,
    resolve_dft_config,
    scale_fft_size,
    stft_frame_padding,
)
from train import build_optimizer_label_fn, init_model, setup_optimizers


def _small_stem_config(stem: str, **overrides):
    """Compact config valid for all 5 stems (hop=20: raw stride 5 * 2^2 = 20)."""
    cfg = dict(model_config)
    cfg.update(
        stem=stem,
        sample_rate=1600,
        dft_n_fft=64,
        dft_short_n_fft=32,
        dft_hop_length=None,  # matches raw hop = 5 * 2^(3-1) = 20
        dft_n_bins=24,
        dft_short_n_bins=16,
        dft_fmin=27.5,
        dft_fmax=800.0,
        dft_backbone_channels=[8, 12],
        dims=[4, 8, 16],
        depths=[1, 1, 1],
        num_transformer_layers=2,
        num_transformer_heads=2,
        attention_size=8,
        transformer_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    cfg.update(overrides)
    return cfg


@pytest.mark.parametrize(
    "n_fft,hop_length,num_samples,periodic",
    [
        (2048, 320, 16_000, True),   # 16 kHz production long window
        (512, 320, 16_000, True),    # 16 kHz multires short window (n_fft/2 < hop)
        (4096, 320, 32_000, True),   # 32 kHz scaled long window
        (64, 16, 640, True),         # small periodic
        (64, 16, 640, False),        # small symmetric Hann
    ],
)
def test_dft_conv_matches_jnp_rfft_on_hann_windowed_frames(n_fft, hop_length, num_samples, periodic):
    """Strided Conv1d DFT must match jnp.fft.rfft on Hann-windowed frames to float32 tolerance."""
    rng = np.random.default_rng(1234 + n_fft)
    waveform = jnp.asarray(rng.normal(size=(num_samples,)), dtype=jnp.float32)

    log_scale = 2.5
    stft_layer = STFTConv1d(
        n_fft=n_fft,
        hop_length=hop_length,
        log_scale=log_scale,
        periodic=periodic,
        trainable=False,
    )
    re, im = stft_layer.stft(waveform)
    mag = stft_layer.magnitude(waveform)
    log_mag = stft_layer(waveform)

    # Reference: manual framing with identical centered padding + Hann window + jnp.fft.rfft
    num_frames, raw_end, pad_left, pad_right = stft_frame_padding(num_samples, n_fft, hop_length)
    assert num_frames == num_samples // hop_length
    padded = jnp.pad(waveform[:raw_end], (pad_left, pad_right), mode="constant")
    window = jnp.asarray(hann_window(n_fft, periodic=periodic), dtype=jnp.float32)

    frame_starts = jnp.arange(num_frames) * hop_length
    offsets = jnp.arange(n_fft)
    frames = padded[frame_starts[:, None] + offsets[None, :]]  # (T, n_fft)
    ref_complex = jnp.fft.rfft(frames * window[None, :], axis=-1)
    ref_re = jnp.real(ref_complex)
    ref_im = jnp.imag(ref_complex)
    ref_mag = jnp.sqrt(ref_re * ref_re + ref_im * ref_im + stft_layer.eps)
    ref_log_mag = jnp.log1p(log_scale * ref_mag)

    assert re.shape == (num_frames, n_fft // 2 + 1)
    assert im.shape == (num_frames, n_fft // 2 + 1)
    assert jnp.allclose(re, ref_re, atol=2e-3, rtol=1e-4), float(jnp.max(jnp.abs(re - ref_re)))
    assert jnp.allclose(im, ref_im, atol=2e-3, rtol=1e-4), float(jnp.max(jnp.abs(im - ref_im)))
    assert jnp.allclose(mag, ref_mag, atol=2e-3, rtol=1e-4), float(jnp.max(jnp.abs(mag - ref_mag)))
    assert jnp.allclose(log_mag, ref_log_mag, atol=1e-4, rtol=1e-4), float(jnp.max(jnp.abs(log_mag - ref_log_mag)))


def test_sample_rate_fft_scaling():
    """n_fft scales proportionally with sample rate (2048 @ 16 kHz, 4096 @ 32 kHz)."""
    assert scale_fft_size(16_000, 2048) == 2048
    assert scale_fft_size(32_000, 2048) == 4096
    assert scale_fft_size(16_000, 512) == 512
    assert scale_fft_size(32_000, 512) == 1024

    cfg_16k = resolve_dft_config({**model_config, "sample_rate": 16_000})
    assert cfg_16k["n_fft"] == 2048
    assert cfg_16k["short_n_fft"] == 512
    assert cfg_16k["hop_length"] == 320
    assert cfg_16k["fmax"] == 8000.0

    cfg_32k = resolve_dft_config({**model_config, "sample_rate": 32_000})
    assert cfg_32k["n_fft"] == 4096
    assert cfg_32k["short_n_fft"] == 1024
    assert cfg_32k["fmax"] == 8000.0

    # Explicit override and Nyquist clamp
    cfg_8k = resolve_dft_config({**model_config, "sample_rate": 8_000, "dft_fmax": 8000.0})
    assert cfg_8k["n_fft"] == 1024
    assert cfg_8k["fmax"] == 4000.0


@pytest.mark.parametrize("scale", ["mel", "cqt"])
@pytest.mark.parametrize(
    "sample_rate,n_fft,n_bins",
    [
        (16_000, 2048, 229),  # default 16 kHz long window
        (16_000, 512, 128),   # multires short window
        (32_000, 4096, 229),  # 32 kHz scaled long window
    ],
)
def test_logfreq_projection_frequency_coverage(scale, sample_rate, n_fft, n_bins):
    """Filterbank must cover 27.5 Hz..8 kHz cleanly with zero dead rows and accurate tone localization."""
    fb = build_logfreq_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_bins=n_bins,
        fmin=27.5,
        fmax=8000.0,
        scale=scale,
    )
    n_freqs = n_fft // 2 + 1
    assert fb.shape == (n_bins, n_freqs)
    assert np.all(np.isfinite(fb))
    assert np.all(fb >= 0.0)
    # Every filter row must be active and normalized to sum to 1.0
    assert np.allclose(fb.sum(axis=-1), 1.0, atol=1e-5)

    # Check center-of-mass frequency coverage from A0 (27.5 Hz) to ~8 kHz
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)
    com_freqs = fb @ fft_freqs
    # Monotonically non-decreasing across all bins
    assert np.all(np.diff(com_freqs) >= -1e-4)
    # Covers piano A0 (27.5 Hz) up to ~8 kHz (within 1 FFT bin of endpoints)
    df = sample_rate / n_fft
    assert abs(com_freqs[0] - 27.5) <= df
    assert com_freqs[-1] >= 7800.0
    assert com_freqs[-1] <= 8000.0 + df

    # Verify LogFreqProjection + STFTConv1d peaks at the expected bin for piano tones (2048/4096)
    if n_fft >= 2048:
        stft = STFTConv1d(n_fft=n_fft, hop_length=320)
        proj = LogFreqProjection(
            sample_rate=sample_rate, n_fft=n_fft, n_bins=n_bins, fmin=27.5, fmax=8000.0, scale=scale
        )
        centers = logfreq_bin_centers(n_bins, 27.5, 8000.0, scale=scale)
        t = np.arange(sample_rate, dtype=np.float32) / float(sample_rate)
        for tone_hz in (27.5, 110.0, 440.0, 4186.0, 7500.0):
            sine = jnp.asarray(np.sin(2.0 * np.pi * tone_hz * t), dtype=jnp.float32)
            spec = proj(stft(sine))  # (T, n_bins)
            mid_frame = spec[spec.shape[0] // 2]
            peak_bin = int(jnp.argmax(mid_frame))
            # Accurate within 1 FFT bin width (df) or 5% of tone frequency
            freq_tol = max(df, 0.05 * tone_hz)
            assert abs(centers[peak_bin] - tone_hz) <= freq_tol, (
                f"scale={scale} tone={tone_hz}Hz: peak_bin={peak_bin} ({centers[peak_bin]:.1f}Hz) "
                f"exceeded tolerance {freq_tol:.1f}Hz"
            )


def test_stereo_to_mono_flag_behavior():
    """stem_mono=True averages stereo to mono first; stem_mono=False preserves stereo channels."""
    rng = np.random.default_rng(99)
    left = rng.normal(size=(640,)).astype(np.float32)
    right = rng.normal(size=(640,)).astype(np.float32)
    stereo = jnp.stack([left, right], axis=0)
    mono_avg = jnp.stack([0.5 * (left + right), 0.5 * (left + right)], axis=0)
    antiphase = jnp.stack([left, -left], axis=0)

    stem_mono = DFTStem(
        sample_rate=1600, n_fft=64, hop_length=20, n_bins=24, fmin=27.5, fmax=800.0,
        mono=True, backbone_channels=[8], out_dim=16, key=jax.random.PRNGKey(0),
    )
    assert stem_mono.backbone.blocks[0].conv1.in_channels == 1
    assert jnp.allclose(stem_mono.extract_spectrogram(stereo), stem_mono.extract_spectrogram(mono_avg), atol=1e-5)
    # Anti-phase stereo averages to exact zero -> spectrogram is constant log1p(sqrt(eps))
    anti_spec = stem_mono.extract_spectrogram(antiphase)
    assert jnp.allclose(anti_spec, jnp.log1p(jnp.sqrt(stem_mono.stft.eps)), atol=1e-5)

    stem_stereo = DFTStem(
        sample_rate=1600, n_fft=64, hop_length=20, n_bins=24, fmin=27.5, fmax=800.0,
        mono=False, backbone_channels=[8], out_dim=16, key=jax.random.PRNGKey(0),
    )
    assert stem_stereo.backbone.blocks[0].conv1.in_channels == 2
    stereo_spec = stem_stereo.extract_spectrogram(antiphase)
    assert stereo_spec.shape == (2, 32, 24)
    # Anti-phase channels do NOT cancel when mono=False
    assert float(jnp.max(stereo_spec)) > 0.5


def test_frame_alignment_matches_pr47_labels():
    """STFT frame centers must align 1-to-1 with PR #47's label frame grid (t_f = f * hop / sr)."""
    sample_rate = 16_000
    hop_length = 320
    duration = 2.0
    num_samples = int(sample_rate * duration)
    num_frames = num_samples // hop_length  # 100 frames
    dpf = hop_length / sample_rate  # 0.02 s

    # Impulse timestamps aligned to exact frame indices
    test_frames = [10, 35, 70]
    notes = [
        NoteEvent(onset_sec=f * dpf, offset_sec=(f + 5) * dpf, key=39, velocity=0.8)
        for f in test_frames
    ]
    targets = build_factored_targets(notes, num_frames=num_frames, duration_per_frame=dpf, has_pedal=False)
    onset_col = targets[:, ONSET_SLICE][:, 39]

    for n_fft in (2048, 512):  # both long and multires short window
        stft = STFTConv1d(n_fft=n_fft, hop_length=hop_length)
        for f_target in test_frames:
            # Verify PR #47 label onset peaks at f_target
            assert onset_col[f_target] == pytest.approx(1.0, abs=1e-6)

            # Place a single-sample impulse at exact event sample n = f_target * hop_length
            impulse = jnp.zeros((num_samples,), dtype=jnp.float32).at[f_target * hop_length].set(1.0)
            mag = stft.magnitude(impulse)  # (T, n_freqs)
            frame_energy = jnp.sum(mag, axis=-1)
            assert frame_energy.shape == (num_frames,)
            assert int(jnp.argmax(frame_energy)) == f_target, (
                f"n_fft={n_fft}, f_target={f_target}: peak at {int(jnp.argmax(frame_energy))}"
            )
            # Symmetric Hann window centered at f_target * hop => neighbors f-1 and f+1 have equal energy
            assert float(frame_energy[f_target - 1]) == pytest.approx(
                float(frame_energy[f_target + 1]), rel=1e-4, abs=1e-4
            )

    # Also verify exact output frame count match across all 5 stems on default 16 kHz model_config hop
    rope = precompute_frequencies(8, 128)
    for stem in VALID_STEMS:
        cfg = _small_stem_config(stem)  # hop = 20 -> 400 samples => 20 frames
        m, s = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(3))
        (logits, _), _ = m(jnp.zeros((2, 400), dtype=jnp.float32), s, rope)
        assert logits.frame.shape[0] == 20


def test_2d_backbone_frequency_translation_equivariance():
    """2D conv blocks share weights along frequency: shifting input by 2^L bins shifts output by 1 bin."""
    backbone = AcousticConv2dBackbone(
        in_channels=1, freq_bins=40, channels=[6, 8], out_dim=16, sdd_rate=0.0, key=jax.random.PRNGKey(10)
    )
    # Two stages of stride (1, 2) => 4x frequency downsample
    x1 = jnp.zeros((1, 12, 40), dtype=jnp.float32).at[:, 5, 16].set(1.0)
    x2 = jnp.zeros((1, 12, 40), dtype=jnp.float32).at[:, 5, 20].set(1.0)  # shifted by +4 bins

    h1, h2 = x1, x2
    for blk in backbone.blocks:
        h1 = blk(h1, enable_dropout=False)
        h2 = blk(h2, enable_dropout=False)
    # Interior slice away from borders must shift identically by +1 frequency bin
    assert jnp.allclose(h1[:, :, 3:7], h2[:, :, 4:8], atol=1e-5)


@pytest.mark.parametrize("stem", VALID_STEMS)
def test_all_stems_shapes_and_param_counts(stem):
    """Every stem produces 5 factored TranscriptionHeads with exact shapes and consistent param counts."""
    assert model_config["stem"] == "dft"
    cfg = _small_stem_config(stem)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(15))
    rope = precompute_frequencies(cfg["attention_size"], 64)

    audio = jax.random.normal(jax.random.PRNGKey(16), (2, 200), dtype=jnp.float32)  # hop=20 -> 10 frames
    (logits, probs), _ = model(audio, state, rope)
    assert isinstance(logits, TranscriptionHeads)
    assert isinstance(probs, TranscriptionHeads)

    for heads in (logits, probs):
        assert heads.onset.shape == (10, NUM_PIANO_KEYS)
        assert heads.offset.shape == (10, NUM_PIANO_KEYS)
        assert heads.frame.shape == (10, NUM_PIANO_KEYS)
        assert heads.velocity.shape == (10, NUM_PIANO_KEYS)
        assert heads.pedal.shape == (10, NUM_PEDAL_CHANNELS)
        for leaf in jax.tree_util.tree_leaves(heads):
            assert jnp.all(jnp.isfinite(leaf))

    counts = count_model_parameters(model)
    assert counts["trainable_total"] == sum(
        int(x.size) for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array))
    )
    if stem == "raw":
        assert counts["raw_cnn"] > 0
        assert counts["dft_frontend"] == 0 and counts["dft_backbone"] == 0 and counts["fixed_buffers"] == 0
    elif stem == "dft":
        assert counts["raw_cnn"] == 0
        assert counts["dft_frontend"] == 0
        assert counts["dft_backbone"] > 0
        assert counts["fixed_buffers"] > 0
    elif stem == "dft-learnable":
        expected_fe = 2 * (cfg["dft_n_fft"] // 2 + 1) * cfg["dft_n_fft"] + cfg["dft_n_bins"] * (
            cfg["dft_n_fft"] // 2 + 1
        )
        assert counts["dft_frontend"] == expected_fe
        assert counts["fixed_buffers"] == 0
    elif stem == "dft-multires":
        assert isinstance(model.dft_stem, MultiResDFTStem)
        assert counts["dft_frontend"] == 0
        assert counts["dft_backbone"] > 0
        assert counts["fixed_buffers"] > 0
    elif stem == "hybrid":
        assert counts["raw_cnn"] > 0
        assert counts["dft_backbone"] > 0
        assert counts["hybrid_fusion"] > 0
        assert counts["dft_frontend"] == 0

    # init_model must not crash and must preserve DFT front-end weights
    if stem in ("dft", "dft-learnable"):
        k_before = model.dft_stem.stft.get_kernel()
        w_before = model.dft_stem.freq_proj.get_weight()
        reinit = init_model(model, jax.random.PRNGKey(17))
        assert jnp.array_equal(reinit.dft_stem.stft.get_kernel(), k_before)
        assert jnp.array_equal(reinit.dft_stem.freq_proj.get_weight(), w_before)


def test_dft_learnable_multi_transform_lower_lr_and_frozen_immutability():
    """dft-learnable routes DFT kernels & projection to 0.1x LR; frozen dft stays strictly unchanged."""
    # 1. Verify optax.multi_transform label routing on dft-learnable
    cfg_learn = _small_stem_config("dft-learnable", dft_lr_scale=0.1)
    model_learn, state_learn = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg_learn, jax.random.PRNGKey(20))
    label_fn = build_optimizer_label_fn()
    labels_tree = label_fn(eqx.filter(model_learn, eqx.is_inexact_array))

    dft_labeled = []
    default_labeled = []
    for path, lbl in jax.tree_util.tree_leaves_with_path(labels_tree):
        if lbl == "dft_stem|0":
            dft_labeled.append(".".join(getattr(p, "name", str(p)) for p in path))
        else:
            default_labeled.append(".".join(getattr(p, "name", str(p)) for p in path))
    assert set(dft_labeled) == {"dft_stem.stft.kernel", "dft_stem.freq_proj.weight"}
    assert any(p.startswith("dft_stem.backbone") for p in default_labeled)
    assert any(p.startswith("transformer") for p in default_labeled)
    assert any(p.startswith("decoder") for p in default_labeled)

    # 2. Verify dft-learnable updates at 0.1x vs 1.0x (and 0.0x freezes it)
    rope = precompute_frequencies(cfg_learn["attention_size"], 64)
    x = jax.random.normal(jax.random.PRNGKey(21), (2, 2, 200), dtype=jnp.float32)
    y = jnp.zeros((2, 10, 356), dtype=jnp.float32).at[:, 2:5, 176 + 39].set(1.0)

    def loss_fn(m):
        (logits, _), _ = jax.vmap(m, in_axes=(0, None, None), out_axes=(0, None))(x, state_learn, rope)
        return compute_transcription_loss(logits, y)

    _, grads = eqx.filter_value_and_grad(loss_fn)(model_learn)
    assert float(jnp.linalg.norm(grads.dft_stem.stft.kernel)) > 0.0
    assert float(jnp.linalg.norm(grads.dft_stem.freq_proj.weight)) > 0.0

    params = eqx.filter(model_learn, eqx.is_inexact_array)
    tx_01, _ = setup_optimizers(model_learn, 1e-2, 1.0, 0.0, warmup_steps=1, num_steps=10, dft_lr_scale=0.1)
    tx_10, _ = setup_optimizers(model_learn, 1e-2, 1.0, 0.0, warmup_steps=1, num_steps=10, dft_lr_scale=1.0)
    tx_00, _ = setup_optimizers(model_learn, 1e-2, 1.0, 0.0, warmup_steps=1, num_steps=10, dft_lr_scale=0.0)

    # Advance 2 steps past warmup_steps=1 (step 0 has lr=0 under linear warmup)
    s01, s10, s00 = tx_01.init(params), tx_10.init(params), tx_00.init(params)
    for _ in range(2):
        u01, s01 = tx_01.update(grads, s01, params)
        u10, s10 = tx_10.update(grads, s10, params)
        u00, s00 = tx_00.update(grads, s00, params)

    # At step 2, DFT front-end update magnitude is 0.1x while backbone/decoder update is 1.0x
    ratio_k = float(jnp.linalg.norm(u01.dft_stem.stft.kernel) / jnp.linalg.norm(u10.dft_stem.stft.kernel))
    ratio_w = float(jnp.linalg.norm(u01.dft_stem.freq_proj.weight) / jnp.linalg.norm(u10.dft_stem.freq_proj.weight))
    ratio_dec = float(jnp.linalg.norm(u01.decoder.frame_head.weight) / jnp.linalg.norm(u10.decoder.frame_head.weight))
    assert ratio_k == pytest.approx(0.1, rel=1e-4)
    assert ratio_w == pytest.approx(0.1, rel=1e-4)
    assert ratio_dec == pytest.approx(1.0, rel=1e-4)
    assert float(jnp.linalg.norm(u00.dft_stem.stft.kernel)) == 0.0
    assert float(jnp.linalg.norm(u00.dft_stem.freq_proj.weight)) == 0.0

    # 3. Verify frozen `dft` kernels and filterbank remain untouched even under heavy weight decay
    cfg_frozen = _small_stem_config("dft")
    model_f, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg_frozen, jax.random.PRNGKey(22))
    k_init = model_f.dft_stem.stft.get_kernel()
    w_init = model_f.dft_stem.freq_proj.get_weight()
    tx_wd = optax.adamw(learning_rate=0.1, weight_decay=0.5)
    f_params = eqx.filter(model_f, eqx.is_inexact_array)
    opt_s = tx_wd.init(f_params)
    zero_g = jax.tree_util.tree_map(jnp.zeros_like, f_params)
    upd, _ = tx_wd.update(zero_g, opt_s, f_params)
    model_f2 = eqx.apply_updates(model_f, upd)
    assert jnp.array_equal(model_f2.dft_stem.stft.get_kernel(), k_init)
    assert jnp.array_equal(model_f2.dft_stem.freq_proj.get_weight(), w_init)


@pytest.mark.parametrize("stem", VALID_STEMS)
def test_cpu_smoke_train_all_stems_loss_decreases(stem):
    """A few CPU gradient steps via setup_optimizers must reduce factored loss for every stem."""
    cfg = _small_stem_config(stem)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(30))
    rope = precompute_frequencies(cfg["attention_size"], 64)

    dpf = 0.02
    tgt_0 = build_factored_targets(
        [NoteEvent(0.04, 0.14, key=39, velocity=0.35), NoteEvent(0.14, 0.28, key=39, velocity=0.85)],
        num_frames=16,
        duration_per_frame=dpf,
        pedals=[PedalEvent(0.04, 0.26, value=1.0)],
        has_pedal=True,
    )
    tgt_1 = build_factored_targets(
        [NoteEvent(0.08, 0.24, key=48, velocity=0.70)],
        num_frames=16,
        duration_per_frame=dpf,
        pedals=[],
        has_pedal=True,
    )
    y = jnp.asarray(np.stack([tgt_0, tgt_1], axis=0))
    # hop=20 -> 16 frames = 320 samples (sr=1600 -> 0.2s clip; synthesize tone bursts matching active windows)
    t_axis = np.arange(320, dtype=np.float32) / float(cfg["sample_rate"])
    clip_0 = np.zeros_like(t_axis)
    clip_0[40:140] = np.sin(2.0 * np.pi * 261.63 * t_axis[40:140])
    clip_0[140:280] = np.sin(2.0 * np.pi * 261.63 * t_axis[140:280]) * 1.5
    clip_1 = np.zeros_like(t_axis)
    clip_1[80:240] = np.sin(2.0 * np.pi * 440.0 * t_axis[80:240])
    x = jnp.asarray(
        np.stack([np.stack([clip_0, clip_0]), np.stack([clip_1, clip_1])], axis=0),
        dtype=jnp.float32,
    )

    tx, _ = setup_optimizers(
        model,
        base_learning_rate=3e-2,
        layer_lr_decay=1.0,
        weight_decay=1e-4,
        warmup_steps=1,
        num_steps=20,
    )
    opt_state = tx.init(eqx.filter(model, eqx.is_inexact_array))

    def loss_fn(m):
        (logits, _), _ = jax.vmap(m, in_axes=(0, None, None), out_axes=(0, None))(x, state, rope)
        return compute_transcription_loss(logits, y)

    @eqx.filter_jit
    def step_fn(m, opt_s):
        loss, grads = eqx.filter_value_and_grad(loss_fn)(m)
        updates, new_opt_s = tx.update(grads, opt_s, eqx.filter(m, eqx.is_inexact_array))
        return eqx.apply_updates(m, updates), new_opt_s, loss

    losses = []
    for _ in range(12):
        model, opt_state, loss = step_fn(model, opt_state)
        losses.append(float(loss))

    assert all(np.isfinite(l) for l in losses)
    assert losses[-1] < losses[0] * 0.65, f"stem={stem}: expected loss to decrease, got {losses}"


def test_dft_model_exports_to_coreml_and_matches_jax():
    """Exporting a `dft` model through jax.export -> stablehlo-coreml must match JAX predictions."""
    ct = pytest.importorskip("coremltools")
    pytest.importorskip("stablehlo_coreml")

    # Use realistic 16 kHz STFT dimensions (n_fft=2048, hop=320, 229 mel bins) with a 1s clip
    cfg = {
        **model_config,
        "stem": "dft",
        "sample_rate": 16_000,
        "dft_n_fft": 2048,
        "dft_hop_length": 320,
        "dft_n_bins": 229,
        "dft_backbone_channels": [16, 24, 32],
        "dims": [4, 8, 16, 32, 64, 128, 64],
        "num_transformer_layers": 2,
        "num_transformer_heads": 2,
        "attention_size": 32,
        "transformer_dropout_rate": 0.0,
        "sdd_rate": 0.0,
    }
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(77))
    model = eqx.nn.inference_mode(model)

    sample_rate = 16_000
    duration = 1.0  # 16_000 samples -> 50 frames
    rope = precompute_frequencies(cfg["attention_size"], 64)

    # First check StableHLO IR uses no FFT op, no custom_call, no scatter
    jax_exported, hlo_module = export_model_to_stablehlo(
        model,
        state,
        sample_rate=sample_rate,
        duration=duration,
        attention_size=cfg["attention_size"],
        max_pos=64,
        dtype=jnp.float32,
    )
    mlir_text = jax_exported.mlir_module()
    assert hlo_module is not None
    assert "stablehlo.fft" not in mlir_text
    assert "stablehlo.custom_call" not in mlir_text
    assert "stablehlo.scatter" not in mlir_text
    assert "stablehlo.convolution" in mlir_text

    # Convert to CoreML via stablehlo-coreml and compare outputs on random stereo waveform
    x_np = np.random.default_rng(77).normal(size=(2, int(sample_rate * duration))).astype(np.float32)
    _, jax_probs = model.predict(state, jnp.asarray(x_np), rope)

    cml_model = export_model_to_coreml(
        model,
        state,
        sample_rate=sample_rate,
        duration=duration,
        attention_size=cfg["attention_size"],
        max_pos=64,
        dtype=jnp.float32,
        save_path=None,
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )
    try:
        pred = cml_model.predict({"samples": x_np})
    finally:
        if getattr(cml_model, "__proxy__", None) is not None:
            cml_model.__proxy__ = None

    assert set(pred.keys()) == set(COREML_OUTPUT_NAMES)
    expected_shapes = {
        "onset": (50, NUM_PIANO_KEYS),
        "offset": (50, NUM_PIANO_KEYS),
        "frame": (50, NUM_PIANO_KEYS),
        "velocity": (50, NUM_PIANO_KEYS),
        "pedal": (50, NUM_PEDAL_CHANNELS),
    }
    for name in COREML_OUTPUT_NAMES:
        jax_arr = np.asarray(getattr(jax_probs, name), dtype=np.float32)
        cml_arr = np.asarray(pred[name], dtype=np.float32)
        assert cml_arr.shape == expected_shapes[name]
        assert np.all(np.isfinite(cml_arr))
        np.testing.assert_allclose(cml_arr, jax_arr, atol=1e-3, rtol=1e-3)

    # Also verify float16 input (as used by iOS CoreML ABI) exports cleanly and matches JAX
    x_fp16 = x_np.astype(np.float16)
    _, jax_probs_fp16 = model.predict(state, jnp.asarray(x_fp16), rope)
    cml_fp16 = export_model_to_coreml(
        model,
        state,
        sample_rate=sample_rate,
        duration=duration,
        attention_size=cfg["attention_size"],
        max_pos=64,
        dtype=jnp.float16,
        save_path=None,
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )
    try:
        pred_fp16 = cml_fp16.predict({"samples": x_fp16})
    finally:
        if getattr(cml_fp16, "__proxy__", None) is not None:
            cml_fp16.__proxy__ = None
    for name in COREML_OUTPUT_NAMES:
        jax_arr = np.asarray(getattr(jax_probs_fp16, name), dtype=np.float32)
        cml_arr = np.asarray(pred_fp16[name], dtype=np.float32)
        assert cml_arr.shape == expected_shapes[name]
        assert np.all(np.isfinite(cml_arr))
        np.testing.assert_allclose(cml_arr, jax_arr, atol=1e-3, rtol=1e-3)
