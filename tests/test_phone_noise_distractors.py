"""Comprehensive tests for phone-noise distractor mixing, corpus prep, and evaluation benchmark."""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import mido
import numpy as np
import pytest
import soundfile as sf

import evaluate
from eval_metrics import NoteList
from grain_loader import TransformSettings
from labels import (
    FRAME_SLICE,
    LEGACY_PACKED_TARGET_DIM,
    NUM_PIANO_KEYS,
    ONSET_SLICE,
    PACKED_HEAD_DIM,
    PACKED_TARGET_DIM,
    PEDAL_MASK_INDEX,
    PEDAL_SLICE,
    VELOCITY_MASK_OFFSET,
    VELOCITY_MASK_SLICE,
    VELOCITY_SLICE,
    DecodeConfig,
    NoteEvent,
    build_factored_targets,
)
from losses import compute_factored_loss_breakdown
import maestro_dataset
import modelutil
import train as train_mod

from scripts import eval_phone_noise, prepare_distractor_corpus


HAS_RUST_DISTRACTOR = (
    hasattr(modelutil, "transform_events_and_audio")
    and hasattr(modelutil, "DatasetTransfromSettings")
)


def _make_factored_batch(
    batch_size: int = 4,
    num_samples: int = 32000,
    num_frames: int = 100,
    sample_rate: int = 16000,
):
    t = np.arange(num_samples, dtype=np.float32) / float(sample_rate)
    audio = np.zeros((batch_size, 2, num_samples), dtype=np.float32)
    events = np.zeros((batch_size, num_frames, PACKED_TARGET_DIM), dtype=np.float32)
    dpf = (num_samples / float(sample_rate)) / float(num_frames)
    for b in range(batch_size):
        freq = 220.0 * (1.0 + 0.1 * b)
        wave = 0.45 * np.sin(2.0 * np.pi * freq * t)
        audio[b, 0] = wave
        audio[b, 1] = wave * 0.85
        note = NoteEvent(onset_sec=0.1, offset_sec=1.5, key=(39 + b) % NUM_PIANO_KEYS, velocity=0.72)
        events[b] = build_factored_targets(
            [note],
            num_frames=num_frames,
            duration_per_frame=dpf,
            has_pedal=True,
        )
    return audio, events


def _write_mini_distractor_bank(
    root: Path,
    *,
    sample_rate: int = 16000,
    entries_spec: list[dict],
    audio_format: str = "wav",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    audio_dir = root / "audio"
    audio_dir.mkdir(exist_ok=True)
    entries = []
    for idx, spec in enumerate(entries_spec):
        dur = float(spec.get("duration_s", 3.5))
        n = int(round(dur * sample_rate))
        t = np.arange(n, dtype=np.float32) / float(sample_rate)
        freq = float(spec.get("freq_hz", 550.0 + 120.0 * idx))
        wave = (0.3 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        fname = f"clip_{idx}.{audio_format}"
        sf.write(str(audio_dir / fname), wave, sample_rate, subtype="PCM_16")
        entries.append(
            {
                "path": f"audio/{fname}",
                "category": spec.get("category", "speech"),
                "mode": spec.get("mode", "continuous"),
                "split": spec.get("split", "train"),
                "source_group": spec.get("source_group", f"grp_{idx}"),
                "duration_s": dur,
                "license": "CC0-1.0",
                "snr_min_db": float(spec.get("snr_min_db", 15.0)),
                "snr_max_db": float(spec.get("snr_max_db", 15.0)),
            }
        )
    manifest = {
        "version": 1,
        "sample_rate": sample_rate,
        "entries": entries,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


def _mono_rms(stereo: np.ndarray) -> float:
    mono = 0.5 * (stereo[0].astype(np.float64) + stereo[1].astype(np.float64))
    return float(np.sqrt(np.mean(mono * mono)))


def _write_test_midi(midi_path: Path, notes: list[tuple[float, float, int, int]]) -> None:
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    tempo = mido.bpm2tempo(120)
    track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))

    raw_events = []
    for onset_s, offset_s, pitch, vel in notes:
        t_on = int(round(mido.second2tick(onset_s, mid.ticks_per_beat, tempo)))
        t_off = max(t_on + 1, int(round(mido.second2tick(offset_s, mid.ticks_per_beat, tempo))))
        raw_events.append((t_on, 1, "note_on", pitch, vel))
        raw_events.append((t_off, 0, "note_off", pitch, 0))

    raw_events.sort()
    now = 0
    for tick, _prio, kind, pitch, vel in raw_events:
        track.append(mido.Message(kind, note=pitch, velocity=vel, time=tick - now))
        now = tick
    mid.save(str(midi_path))


# ---------------------------------------------------------------------------
# 1. Rust distractor mixer, disabled parity, SNR, negatives, velocity grad, Rayon
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_RUST_DISTRACTOR, reason="Compiled modelutil extension unavailable")
def test_distractor_disabled_bit_exact_parity_with_legacy(tmp_path):
    bank_dir = _write_mini_distractor_bank(
        tmp_path / "bank",
        entries_spec=[{"category": "speech", "mode": "continuous", "split": "train"}],
    )
    audio, events = _make_factored_batch(batch_size=4, num_samples=16000, num_frames=50)

    ts_legacy = TransformSettings(
        pan_probability=0.3,
        gain_probability=0.8,
        noise_probability=0.8,
        reverb_probability=0.4,
        eq_probability=0.4,
        label_smoothing_alpha=0.01,
        seed=777,
    )
    ts_disabled_with_dir = TransformSettings(
        pan_probability=0.3,
        gain_probability=0.8,
        noise_probability=0.8,
        reverb_probability=0.4,
        eq_probability=0.4,
        label_smoothing_alpha=0.01,
        seed=777,
        distractor_dir=str(bank_dir),
        distractor_probability=0.0,
        distractor_negative_probability=0.0,
    )

    a1, e1 = modelutil.transform_events_and_audio(audio, events, ts_legacy.to_modelutils(), sample_rate=16000)
    a2, e2 = modelutil.transform_events_and_audio(audio, events, ts_disabled_with_dir.to_modelutils(), sample_rate=16000)
    assert np.array_equal(a1, a2)
    assert np.array_equal(e1, e2)


@pytest.mark.skipif(not HAS_RUST_DISTRACTOR, reason="Compiled modelutil extension unavailable")
@pytest.mark.parametrize("mode,target_snr", [("continuous", 18.0), ("transient", 14.0), ("multi_burst", 20.0)])
def test_distractor_positive_exact_snr_and_label_preservation(tmp_path, mode, target_snr):
    sr = 16000
    bank_dir = _write_mini_distractor_bank(
        tmp_path / f"bank_{mode}",
        sample_rate=sr,
        entries_spec=[
            {
                "category": "speech" if mode != "multi_burst" else "key_clicks",
                "mode": mode,
                "split": "train",
                "snr_min_db": target_snr,
                "snr_max_db": target_snr,
                "duration_s": 4.0,
            }
        ],
    )
    audio, events = _make_factored_batch(batch_size=2, num_samples=sr * 3, num_frames=150, sample_rate=sr)
    # Sample 1 is completely silent -> verify 1e-5 RMS floor safety
    audio[1] = 0.0

    ts = TransformSettings(
        distractor_dir=str(bank_dir),
        distractor_probability=1.0,
        distractor_negative_probability=0.0,
        seed=1234,
    )
    aug_audio, aug_events = modelutil.transform_events_and_audio(
        audio, events, ts.to_modelutils(), sample_rate=sr
    )

    # Positive MIDI labels, velocity, pedal_mask, and velocity_mask MUST be untouched
    assert np.array_equal(aug_events, events)
    assert np.all(np.isfinite(aug_audio))

    # Measure exact mono-downmix SNR over active non-zero diff region
    diff = aug_audio[0] - audio[0]
    active = np.abs(diff[0]) > 1e-8
    assert np.any(active), f"Expected non-zero distractor overlay for mode={mode}"
    piano_rms = _mono_rms(audio[0][:, active])
    noise_rms = _mono_rms(diff[:, active])
    measured_snr = 20.0 * math.log10(piano_rms / noise_rms)
    assert abs(measured_snr - target_snr) < 0.2, (
        f"mode={mode}: expected SNR {target_snr:.2f} dB, got {measured_snr:.3f} dB"
    )

    # Silent piano window must remain tiny (never explode gain)
    silent_rms = _mono_rms(aug_audio[1])
    assert silent_rms <= 1e-5 * (10.0 ** (-target_snr / 20.0)) * 1.25


@pytest.mark.skipif(not HAS_RUST_DISTRACTOR, reason="Compiled modelutil extension unavailable")
def test_distractor_flac_support(tmp_path):
    sr = 16000
    bank_dir = _write_mini_distractor_bank(
        tmp_path / "bank_flac",
        sample_rate=sr,
        audio_format="flac",
        entries_spec=[{"category": "room_hum", "mode": "continuous", "snr_min_db": 22.0, "snr_max_db": 22.0}],
    )
    audio, events = _make_factored_batch(batch_size=1, num_samples=sr * 2, num_frames=100, sample_rate=sr)
    ts = TransformSettings(distractor_dir=str(bank_dir), distractor_probability=1.0, seed=55)
    aug_audio, aug_events = modelutil.transform_events_and_audio(audio, events, ts.to_modelutils(), sample_rate=sr)
    assert np.array_equal(aug_events, events)
    diff = aug_audio[0] - audio[0]
    measured_snr = 20.0 * math.log10(_mono_rms(audio[0]) / _mono_rms(diff))
    assert abs(measured_snr - 22.0) < 0.25


@pytest.mark.skipif(not HAS_RUST_DISTRACTOR, reason="Compiled modelutil extension unavailable")
def test_distractor_negative_hard_zero_targets_and_zero_velocity_gradient(tmp_path):
    sr = 16000
    bank_dir = _write_mini_distractor_bank(
        tmp_path / "bank_neg",
        sample_rate=sr,
        entries_spec=[
            {"category": "speech", "mode": "continuous", "split": "train"},
            {"category": "room_hum", "mode": "continuous", "split": "train"},
        ],
    )
    audio, events = _make_factored_batch(batch_size=4, num_samples=sr * 2, num_frames=50, sample_rate=sr)
    ts = TransformSettings(
        label_smoothing_alpha=0.05,  # MUST be bypassed on negative slots!
        distractor_dir=str(bank_dir),
        distractor_probability=0.0,
        distractor_negative_probability=1.0,
        seed=888,
    )
    aug_audio, aug_events = modelutil.transform_events_and_audio(
        audio, events, ts.to_modelutils(), sample_rate=sr
    )

    assert not np.allclose(aug_audio, audio)
    assert np.all(np.isfinite(aug_audio))
    # All head targets strictly 0.0 (label smoothing bypassed)
    assert np.all(aug_events[:, :, :PACKED_HEAD_DIM] == 0.0)
    # pedal_mask == 1.0 everywhere
    assert np.all(aug_events[:, :, PEDAL_MASK_INDEX] == 1.0)
    # velocity_mask == 0.0 everywhere
    assert np.all(aug_events[:, :, VELOCITY_MASK_SLICE] == 0.0)

    # Verify JAX factored loss gives exact 0 velocity loss & exact 0 velocity logit gradient
    logits = jax.random.normal(jax.random.PRNGKey(0), (4, 50, PACKED_HEAD_DIM), dtype=jnp.float32)
    targets = jnp.asarray(aug_events, dtype=jnp.float32)

    for vel_mode in ("attack", "frame"):
        breakdown = compute_factored_loss_breakdown(logits, targets, velocity_mask_mode=vel_mode)
        assert float(breakdown.velocity) == 0.0
        assert float(breakdown.onset) > 0.0
        assert float(breakdown.pedal) > 0.0

        def _total_loss(lg):
            return compute_factored_loss_breakdown(lg, targets, velocity_mask_mode=vel_mode).total

        grad_logits = jax.grad(_total_loss)(logits)
        assert np.all(np.asarray(grad_logits[:, :, VELOCITY_SLICE]) == 0.0)
        assert float(np.max(np.abs(np.asarray(grad_logits[:, :, ONSET_SLICE])))) > 0.0
        assert float(np.max(np.abs(np.asarray(grad_logits[:, :, PEDAL_SLICE])))) > 0.0


@pytest.mark.skipif(not HAS_RUST_DISTRACTOR, reason="Compiled modelutil extension unavailable")
def test_rayon_thread_count_determinism_1_vs_8(tmp_path):
    sr = 16000
    bank_dir = _write_mini_distractor_bank(
        tmp_path / "bank_det",
        sample_rate=sr,
        entries_spec=[
            {"category": "speech", "mode": "continuous", "split": "train", "snr_min_db": 12.0, "snr_max_db": 25.0},
            {"category": "key_clicks", "mode": "multi_burst", "split": "train", "snr_min_db": 15.0, "snr_max_db": 28.0},
            {"category": "room_hum", "mode": "transient", "split": "train", "snr_min_db": 20.0, "snr_max_db": 32.0},
        ],
    )
    out_1 = tmp_path / "run_t1.npz"
    out_8 = tmp_path / "run_t8.npz"

    snippet = (
        "import numpy as np, modelutil\n"
        "from grain_loader import TransformSettings\n"
        "rng = np.random.default_rng(7)\n"
        "audio = rng.normal(0.0, 0.3, size=(12, 2, 16000)).astype(np.float32)\n"
        "events = np.zeros((12, 50, 444), dtype=np.float32)\n"
        "events[:, 5, 39] = 1.0\n"
        "events[:, 5:20, 176 + 39] = 1.0\n"
        "events[:, 5, 264 + 39] = 0.7\n"
        "events[:, :, 355] = 1.0\n"
        "events[:, 5, 356 + 39] = 1.0\n"
        f"ts = TransformSettings(gain_probability=0.5, noise_probability=0.5, label_smoothing_alpha=0.01, "
        f"distractor_dir={str(bank_dir)!r}, distractor_probability=0.45, distractor_negative_probability=0.25, seed=2026)\n"
        "a, e = modelutil.transform_events_and_audio(audio, events, ts.to_modelutils(), sample_rate=16000)\n"
        "np.savez(OUT_PATH, audio=a, events=e)\n"
    )

    for threads, out_file in (("1", out_1), ("8", out_8)):
        env = os.environ.copy()
        env["RAYON_NUM_THREADS"] = threads
        code = snippet.replace("OUT_PATH", repr(str(out_file)))
        subprocess.run([sys.executable, "-c", code], env=env, check=True)

    d1 = np.load(out_1)
    d8 = np.load(out_8)
    assert np.array_equal(d1["audio"], d8["audio"])
    assert np.array_equal(d1["events"], d8["events"])


# ---------------------------------------------------------------------------
# 2. Validation errors & NumPy fallback guard
# ---------------------------------------------------------------------------

def test_validation_errors_in_python_rust_train_and_numpy_fallback(tmp_path, monkeypatch):
    # TransformSettings validation
    with pytest.raises(ValueError, match="distractor_dir"):
        TransformSettings(distractor_probability=0.15)
    with pytest.raises(ValueError, match="distractor_dir"):
        TransformSettings(distractor_negative_probability=0.03)
    with pytest.raises(ValueError, match="<= 1.0"):
        TransformSettings(
            distractor_dir=str(tmp_path),
            distractor_probability=0.7,
            distractor_negative_probability=0.4,
        )
    with pytest.raises(ValueError, match="distractor_probability"):
        TransformSettings(distractor_dir=str(tmp_path), distractor_probability=-0.1)
    with pytest.raises(ValueError, match="distractor_negative_probability"):
        TransformSettings(distractor_dir=str(tmp_path), distractor_negative_probability=1.2)

    # Rust manifest validation (missing manifest / empty split)
    if HAS_RUST_DISTRACTOR:
        empty_dir = tmp_path / "missing_manifest"
        empty_dir.mkdir()
        audio, events = _make_factored_batch(batch_size=1, num_samples=4000, num_frames=20)
        ts_missing = TransformSettings(distractor_dir=str(empty_dir), distractor_probability=1.0)
        with pytest.raises(ValueError, match="manifest"):
            modelutil.transform_events_and_audio(audio, events, ts_missing.to_modelutils(), sample_rate=16000)

        val_only_dir = _write_mini_distractor_bank(
            tmp_path / "val_only",
            entries_spec=[{"category": "speech", "mode": "continuous", "split": "val"}],
        )
        ts_empty_train = TransformSettings(distractor_dir=str(val_only_dir), distractor_probability=1.0)
        with pytest.raises(ValueError, match="0 entries for split 'train'"):
            modelutil.transform_events_and_audio(audio, events, ts_empty_train.to_modelutils(), sample_rate=16000)

    # train.py CLI validation
    with pytest.raises(SystemExit):
        train_mod.parse_args(["--distractor-probability", "0.15"])
    with pytest.raises(SystemExit):
        train_mod.parse_args(
            ["--distractor-dir", str(tmp_path), "--distractor-probability", "0.7", "--distractor-negative-probability", "0.4"]
        )
    with pytest.raises(SystemExit):
        train_mod.parse_args(
            ["--distractor-dir", str(tmp_path / "no_manifest_here"), "--distractor-probability", "0.15"]
        )

    valid_bank = _write_mini_distractor_bank(
        tmp_path / "cli_bank",
        entries_spec=[{"category": "speech", "mode": "continuous", "split": "train"}],
    )
    args = train_mod.parse_args(
        [
            "--distractor-dir",
            str(valid_bank),
            "--distractor-probability",
            "0.15",
            "--distractor-negative-probability",
            "0.03",
        ]
    )
    ts = train_mod.build_transform_settings(
        args.aug_preset,
        distractor_dir=args.distractor_dir,
        distractor_probability=args.distractor_probability,
        distractor_negative_probability=args.distractor_negative_probability,
    )
    assert ts.distractor_dir == str(valid_bank)
    assert ts.distractor_probability == pytest.approx(0.15)
    assert ts.distractor_negative_probability == pytest.approx(0.03)

    # maestro_dataset.py NumPy fallback MUST raise RuntimeError when distractors enabled
    audio, events = _make_factored_batch(batch_size=2, num_samples=4000, num_frames=20)
    monkeypatch.delattr(maestro_dataset.modelutil, "transform_events_and_audio", raising=False)
    with pytest.raises(RuntimeError, match="NumPy augmentation fallback"):
        maestro_dataset.apply_maestro_augmentations(events, audio, ts, sample_rate=16000)


# ---------------------------------------------------------------------------
# 3. Corpus preparation script (synthetic + external ingestion + zero leakage)
# ---------------------------------------------------------------------------

def test_prepare_distractor_corpus_synthetic_and_external_zero_leakage(tmp_path):
    # Create tiny synthetic local MUSAN, LibriSpeech, and extra-dir fixtures
    musan_root = tmp_path / "musan"
    for spk in range(5):
        p = musan_root / "speech" / "librivox" / f"speech-librivox-{spk:04d}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        t = np.arange(16000, dtype=np.float32) / 16000.0
        sf.write(str(p), 0.25 * np.sin(2.0 * np.pi * (200 + 35 * spk) * t), 16000)

    libri_root = tmp_path / "librispeech"
    for subset, spk_id in (("train-clean-100", "101"), ("dev-clean", "202"), ("test-clean", "303")):
        p = libri_root / subset / spk_id / "0001" / f"{spk_id}-0001-0000.flac"
        p.parent.mkdir(parents=True, exist_ok=True)
        t = np.arange(24000, dtype=np.float32) / 24000.0  # different SR (24 kHz) to verify resampling!
        sf.write(str(p), 0.22 * np.sin(2.0 * np.pi * (300 + int(spk_id)) * t), 24000)

    extra_root = tmp_path / "cough_clips"
    extra_root.mkdir()
    for g in range(4):
        for take in range(2):
            t = np.arange(8000, dtype=np.float32) / 16000.0
            sf.write(
                str(extra_root / f"person{g}_take{take}.wav"),
                0.2 * np.sin(2.0 * np.pi * (400 + 50 * g + 7 * take) * t),
                16000,
            )

    out_dir = tmp_path / "prepared_corpus"
    manifest = prepare_distractor_corpus.prepare_corpus(
        out_dir,
        sample_rate=16000,
        channels=1,
        audio_format="wav",
        include_synthetic=True,
        synthetic_groups_per_category=10,
        synthetic_clips_per_group=1,
        synthetic_duration_s=2.0,
        musan_dir=musan_root,
        librispeech_dir=libri_root,
        extra_dirs=[("cough_clap", extra_root)],
        seed=42,
    )

    assert (out_dir / "manifest.json").is_file()
    entries = manifest["entries"]
    assert len(entries) > 40

    # Verify all 4 synthetic categories + speech + cough_clap exist
    cats = {e["category"] for e in entries}
    assert {"key_clicks", "pedal_thumps", "metronome", "room_hum", "speech", "cough_clap"}.issubset(cats)

    # Verify every synthetic category covers train, val, and test with 8/1/1 split for 10 groups
    for cat in ("key_clicks", "pedal_thumps", "metronome", "room_hum"):
        split_counts = {
            sp: sum(1 for e in entries if e["category"] == cat and e["split"] == sp)
            for sp in ("train", "val", "test")
        }
        assert split_counts == {"train": 8, "val": 1, "test": 1}, f"{cat}: {split_counts}"

    # Verify LibriSpeech forced partitions were respected
    by_group = {e["source_group"]: e["split"] for e in entries}
    assert by_group["librispeech_spk_101"] == "train"
    assert by_group["librispeech_spk_202"] == "val"
    assert by_group["librispeech_spk_303"] == "test"

    # Verify ZERO source_group leakage across splits
    group_splits: dict[str, set[str]] = {}
    for e in entries:
        group_splits.setdefault(e["source_group"], set()).add(e["split"])
        audio_file = out_dir / e["path"]
        assert audio_file.is_file()
        info = sf.info(str(audio_file))
        assert info.samplerate == 16000
    leaked = {g: s for g, s in group_splits.items() if len(s) > 1}
    assert not leaked, f"Source group leakage across splits: {leaked}"

    # Verify Rust bank loads the generated corpus directly for train/val/test!
    if HAS_RUST_DISTRACTOR:
        audio, events = _make_factored_batch(batch_size=4, num_samples=16000, num_frames=50)
        for sp in ("train", "val", "test"):
            ts = TransformSettings(
                distractor_dir=str(out_dir),
                distractor_probability=0.5,
                distractor_negative_probability=0.5,
                distractor_split=sp,
                seed=99,
            )
            aug_a, aug_e = modelutil.transform_events_and_audio(audio, events, ts.to_modelutils(), sample_rate=16000)
            assert np.all(np.isfinite(aug_a))
            assert aug_e.shape == events.shape


# ---------------------------------------------------------------------------
# 4. evaluate.py array seam parity & eval_phone_noise.py 3-part smoke test
# ---------------------------------------------------------------------------

def test_evaluate_array_seam_matches_file_based_evaluate_sample(tmp_path):
    sr = 16000
    dur = 3.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
    wave = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    wav_path = tmp_path / "piece.wav"
    sf.write(str(wav_path), np.stack([wave, wave], axis=1), sr, subtype="PCM_16")

    ref_notes = NoteList.from_midi_notes(
        intervals=np.array([[0.2, 1.2], [1.5, 2.5]], dtype=np.float64),
        midi_pitches=np.array([60.0, 64.0], dtype=np.float64),
        velocities=np.array([80.0, 96.0], dtype=np.float64),
    )

    def dummy_predict(_model, _state, windows, win_dur, overlap=0.0, valid_samples=None, sample_rate=None):
        frames_per_win = 250
        dpf = win_dur / float(frames_per_win)
        # Emit ground-truth-like probabilities from ref_notes across the full stitched length
        n_frames = int(round((valid_samples or windows.shape[0] * windows.shape[-1]) / (dpf * (sample_rate or sr))))
        notes = [
            NoteEvent(onset_sec=0.2, offset_sec=1.2, key=60 - 21, velocity=80.0 / 127.0),
            NoteEvent(onset_sec=1.5, offset_sec=2.5, key=64 - 21, velocity=96.0 / 127.0),
        ]
        stitched = build_factored_targets(notes, num_frames=n_frames, duration_per_frame=dpf, has_pedal=True)[
            :, :PACKED_HEAD_DIM
        ]
        return np.zeros((windows.shape[0], frames_per_win, PACKED_HEAD_DIM), dtype=np.float32), stitched, dpf

    m_file = evaluate.evaluate_sample(
        None,
        None,
        wav_path,
        ref_notes,
        sample_rate=sr,
        include_velocity=True,
        predict_fn=dummy_predict,
    )
    loaded_audio = evaluate._load_full_audio_fallback(wav_path, sr)
    m_arr = evaluate.evaluate_audio_array(
        None,
        None,
        loaded_audio,
        ref_notes,
        sample_rate=sr,
        include_velocity=True,
        predict_fn=dummy_predict,
    )
    assert m_file.to_dict() == m_arr.to_dict()
    assert m_file.note_onset_f1 == pytest.approx(1.0)
    assert m_file.note_onset_offset_f1 == pytest.approx(1.0)


def test_eval_phone_noise_three_part_benchmark_smoke(tmp_path):
    sr = 16000
    # 1. Build tiny synthetic MAESTRO validation split (2 pieces, 6 seconds each)
    maestro_dir = tmp_path / "maestro"
    year_dir = maestro_dir / "2018"
    year_dir.mkdir(parents=True)
    rows = []
    piece_notes = [
        [(0.5, 1.8, 60, 84), (2.2, 3.6, 64, 92), (4.0, 5.2, 67, 76)],
        [(0.4, 1.4, 62, 90), (2.0, 3.5, 65, 88), (3.9, 5.4, 69, 95)],
    ]
    for idx, notes in enumerate(piece_notes):
        dur = 6.0
        t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
        sig = np.zeros_like(t)
        for on, off, pitch, _vel in notes:
            freq = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
            mask = (t >= on) & (t < off)
            sig[mask] += 0.35 * np.sin(2.0 * np.pi * freq * t[mask])
        wav_rel = f"2018/piece_{idx}.wav"
        mid_rel = f"2018/piece_{idx}.midi"
        sf.write(str(maestro_dir / wav_rel), np.stack([sig, sig], axis=1), sr, subtype="PCM_16")
        _write_test_midi(maestro_dir / mid_rel, notes)
        rows.append(
            {
                "canonical_composer": "Test Composer",
                "canonical_title": f"Piece {idx}",
                "split": "validation",
                "year": "2018",
                "midi_filename": mid_rel,
                "audio_filename": wav_rel,
                "duration": str(dur),
            }
        )
    with (maestro_dir / "maestro-v3.0.0.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 2. Build tiny prepared distractor corpus (with val split)
    dist_dir = tmp_path / "distractors"
    prepare_distractor_corpus.prepare_corpus(
        dist_dir,
        sample_rate=sr,
        include_synthetic=True,
        synthetic_groups_per_category=3,
        synthetic_clips_per_group=1,
        synthetic_duration_s=3.0,
        seed=7,
    )

    # 3. Deterministic dummy predictor that emits 1 note at t=0.5s (key 39) whenever audio has energy
    def dummy_predict(_model, _state, windows, win_dur, overlap=0.0, valid_samples=None, sample_rate=None):
        frames_per_win = 250
        dpf = win_dur / float(frames_per_win)
        eff_sr = sample_rate or sr
        n_frames = max(1, int(math.floor((valid_samples or windows.shape[-1]) / (dpf * eff_sr) + 0.5)))
        notes = [NoteEvent(onset_sec=0.5, offset_sec=1.8, key=60 - 21, velocity=84.0 / 127.0)]
        stitched = build_factored_targets(notes, num_frames=n_frames, duration_per_frame=dpf, has_pedal=True)[
            :, :PACKED_HEAD_DIM
        ]
        return np.zeros((windows.shape[0], frames_per_win, PACKED_HEAD_DIM), dtype=np.float32), stitched, dpf

    report = eval_phone_noise.run_phone_noise_benchmark(
        None,
        None,
        maestro_dir=maestro_dir,
        distractor_dir=dist_dir,
        maestro_split="validation",
        snr_db_levels=[20.0, 10.0],
        sample_rate=sr,
        include_velocity=True,
        predict_fn=dummy_predict,
        seed=42,
    )

    assert report["clean_maestro"]["num_pieces"] == 2
    assert set(report["paired_noise_grid"].keys()) == {"20", "10"}
    for snr_key in ("20", "10"):
        block = report["paired_noise_grid"][snr_key]
        assert set(block["by_category"].keys()) == {"key_clicks", "metronome", "pedal_thumps", "room_hum"}
        assert "onset_f1_delta" in block["overall"]["deltas_vs_clean"]
        for cat, cblock in block["by_category"].items():
            assert abs(cblock["mean_realized_snr_db"] - float(snr_key)) < 0.25, f"{cat}@{snr_key}"

    ghost = report["pure_distractor_ghost_notes"]
    # 4 val clips * 3.0 s = 12.0 s = 0.2 min; dummy emits 1 ghost note per clip -> 4 notes / 0.2 min = 20.0/min
    assert ghost["overall"]["num_clips"] == 4
    assert ghost["overall"]["total_audio_seconds"] == pytest.approx(12.0, abs=0.05)
    assert ghost["overall"]["total_false_notes"] == 4
    assert ghost["overall"]["ghost_notes_per_minute"] == pytest.approx(20.0, abs=0.2)
    assert ghost["overall"]["fraction_clips_with_ghost_notes"] == pytest.approx(1.0)

    md = eval_phone_noise.format_markdown_summary(report)
    assert "Clean MAESTRO" in md
    assert "All Noise @ 20 dB" in md
    assert "Ghost Notes / min" in md

    # Verify JSON serializability
    serialized = json.dumps(report)
    assert len(serialized) > 100
