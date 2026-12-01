"""Tests for the fast audio data loader & Rust augmentation speedups.

Covers:
1. Offline MAESTRO 16 kHz pre-resampler (scripts/precompute_maestro_16k.py) + MaestroSource
   metadata caching and zero-resample fast path.
2. In-process soundfile bouncer decoding (.flac/.wav, stereo/mono, 16k/44.1k, pedal sidecars)
   with exact parity vs legacy Rust loader and zero ffmpeg subprocess spawns (verified with PATH="").
3. Rust f32 cached-twiddle FFT reverb & OnceLock windowed-sinc LUT accuracy, edge lengths,
   and Rayon thread-count determinism (1 vs 8 threads).
4. Rebalanced compute_mixed_worker_allocation and single-pass slice-copy mix_batch_iterators.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

import audio_to_midi_dataset
from audio_to_midi_dataset import AudioToMidiDatasetLoader, MIDI_EVENT_VOCCAB_SIZE
from grain_loader import AudioToMidiSource, TransformSettings
from labels import PEDAL_MASK_INDEX
import maestro_dataset
from maestro_dataset import (
    MaestroSource,
    compute_mixed_worker_allocation,
    load_maestro_audio,
    mix_batch_iterators,
)
from scripts.precompute_maestro_16k import precompute_maestro_16k

try:
    import modelutil

    HAS_PRELOADED_RUST = hasattr(modelutil, "load_events_and_preloaded_audio")
    HAS_RUST_AUGS = hasattr(modelutil, "transform_events_and_audio")
except ImportError:  # pragma: no cover
    modelutil = None
    HAS_PRELOADED_RUST = False
    HAS_RUST_AUGS = False


def _write_minimal_midi(path: Path, notes: list[tuple[float, float, int, int]]) -> None:
    """Write a minimal single-track format-0 MIDI file (120 BPM, 480 TPQ)."""
    tpq = 480
    sec_to_tick = tpq * 2.0  # 120 BPM = 2 beats/sec

    def _vlq(n: int) -> bytes:
        out = [n & 0x7F]
        n >>= 7
        while n:
            out.append((n & 0x7F) | 0x80)
            n >>= 7
        return bytes(reversed(out))

    events: list[tuple[int, int, bytes]] = []
    for onset, offset, pitch, vel in notes:
        t0 = max(0, int(round(onset * sec_to_tick)))
        t1 = max(t0 + 1, int(round(offset * sec_to_tick)))
        events.append((t0, 1, bytes([0x90, pitch & 0x7F, vel & 0x7F])))
        events.append((t1, 0, bytes([0x80, pitch & 0x7F, 0])))
    events.sort(key=lambda x: (x[0], x[1]))

    track = bytearray()
    # Set tempo 500,000 us/quarter
    track.extend(b"\x00\xFF\x51\x03\x07\xA1\x20")
    last_tick = 0
    for tick, _order, payload in events:
        track.extend(_vlq(tick - last_tick))
        track.extend(payload)
        last_tick = tick
    track.extend(b"\x00\xFF\x2F\x00")

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpq)
    trk_hdr = b"MTrk" + struct.pack(">I", len(track))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + trk_hdr + bytes(track))


def _create_synthetic_maestro(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    specs = [
        ("train", "2018/train_stereo_44k.wav", "2018/train_stereo_44k.midi", 44100, 2, 3.0),
        ("train", "2017/train_mono_48k.wav", "2017/train_mono_48k.midi", 48000, 1, 2.5),
        ("validation", "2018/val_44k.wav", "2018/val_44k.midi", 44100, 2, 2.0),
        ("test", "2018/test_48k.wav", "2018/test_48k.midi", 48000, 2, 2.0),
    ]
    rows = []
    for idx, (split, rel_wav, rel_midi, sr, ch, dur) in enumerate(specs):
        n = int(round(sr * dur))
        t = np.arange(n, dtype=np.float32) / float(sr)
        base = (0.35 * np.sin(2.0 * np.pi * (220.0 + 55.0 * idx) * t)).astype(np.float32)
        if ch == 1:
            audio = base[:, None]
        else:
            right = (0.30 * np.cos(2.0 * np.pi * (330.0 + 40.0 * idx) * t) + 0.02 * rng.standard_normal(n)).astype(
                np.float32
            )
            audio = np.stack([base, right], axis=1)
        wav_path = root / rel_wav
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wav_path), audio, sr, subtype="PCM_16")
        _write_minimal_midi(root / rel_midi, [(0.2, 1.0, 60 + idx, 90)])
        rows.append(
            {
                "canonical_composer": "Test Composer",
                "canonical_title": f"Piece {idx}",
                "split": split,
                "year": "2018",
                "midi_filename": rel_midi,
                "audio_filename": rel_wav,
                "duration": str(dur),
            }
        )

    with open(root / "maestro-v3.0.0.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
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
        writer.writeheader()
        writer.writerows(rows)
    return root


# ---------------------------------------------------------------------------
# 1. Offline MAESTRO 16 kHz Pre-Resampler & MaestroSource Metadata Caching
# ---------------------------------------------------------------------------


def test_precompute_maestro_16k_accuracy_symlinks_resume_and_zero_resample(tmp_path, monkeypatch):
    src_dir = _create_synthetic_maestro(tmp_path / "maestro_src")
    out_dir = tmp_path / "maestro_16k"

    # Reject in-place overwrite
    with pytest.raises(ValueError, match="distinct"):
        precompute_maestro_16k(src_dir, src_dir, workers=1, quiet=True)

    manifest = precompute_maestro_16k(
        src_dir,
        out_dir,
        splits=["train"],
        sample_rate=16000,
        workers=2,
        resume=False,
        quiet=True,
    )

    assert manifest["counts"]["converted"] == 2
    assert manifest["counts"]["skipped_resume"] == 0
    assert manifest["counts"]["symlinked_audio"] == 2
    assert manifest["counts"]["symlinked_midi"] == 4
    assert (out_dir / "maestro-v3.0.0.csv").is_file()
    assert not (out_dir / "maestro-v3.0.0.csv").is_symlink()
    assert (out_dir / "precompute_16k_manifest.json").is_file()
    assert list(out_dir.rglob("*.tmp")) == []

    # Validation & test WAVs and ALL MIDIs stay symlinked to originals
    for rel in (
        "2018/val_44k.wav",
        "2018/test_48k.wav",
        "2018/train_stereo_44k.midi",
        "2017/train_mono_48k.midi",
        "2018/val_44k.midi",
        "2018/test_48k.midi",
    ):
        p = out_dir / rel
        assert p.is_symlink(), f"Expected symlink for {rel}"
        assert p.resolve() == (src_dir / rel).resolve()

    # Train WAVs are real 16 kHz 2-ch PCM_16 files matching load_maestro_audio(..., normalize=False)
    for rel in ("2018/train_stereo_44k.wav", "2017/train_mono_48k.wav"):
        out_wav = out_dir / rel
        assert out_wav.is_file() and not out_wav.is_symlink()
        info = sf.info(str(out_wav))
        assert info.samplerate == 16000
        assert info.channels == 2
        assert info.subtype == "PCM_16"

        ref = load_maestro_audio(src_dir / rel, 16000, normalize=False)
        got = load_maestro_audio(out_wav, 16000, normalize=False)
        assert got.shape == ref.shape
        # PCM_16 quantization error is <= 1/32768 (~3.1e-5)
        np.testing.assert_allclose(got, ref, atol=1e-4)

    # --resume is idempotent and preserves mtimes
    mtimes_before = {
        rel: (out_dir / rel).stat().st_mtime_ns
        for rel in ("2018/train_stereo_44k.wav", "2017/train_mono_48k.wav")
    }
    manifest_resume = precompute_maestro_16k(
        src_dir,
        out_dir,
        splits=["train"],
        sample_rate=16000,
        workers=1,
        resume=True,
        quiet=True,
    )
    assert manifest_resume["counts"]["converted"] == 0
    assert manifest_resume["counts"]["skipped_resume"] == 2
    for rel, mt in mtimes_before.items():
        assert (out_dir / rel).stat().st_mtime_ns == mt

    # Corrupted output file is automatically re-converted under --resume
    corrupt_path = out_dir / "2018/train_stereo_44k.wav"
    corrupt_path.write_bytes(b"corrupt")
    manifest_repair = precompute_maestro_16k(
        src_dir,
        out_dir,
        splits=["train"],
        sample_rate=16000,
        workers=1,
        resume=True,
        quiet=True,
    )
    assert manifest_repair["counts"]["converted"] == 1
    assert manifest_repair["counts"]["skipped_resume"] == 1
    assert sf.info(str(corrupt_path)).samplerate == 16000

    # MaestroSource on 16k output: native SR detected, zero sf.info and zero resample_poly during __getitem__
    src_16k = MaestroSource(
        maestro_dir=out_dir,
        output_divisions=50,
        sample_rate=16000,
        audio_duration=1.0,
        split="train",
        precompute_rms=True,
    )
    assert src_16k.is_native_sample_rate is True
    assert len(src_16k._audio_meta_cache) == 2

    def _forbid_info(*args, **kwargs):
        raise AssertionError("sf.info should not be called during cached window reads")

    def _forbid_resample(*args, **kwargs):
        raise AssertionError("resample_poly should not be called on native 16k WAVs")

    monkeypatch.setattr(maestro_dataset.sf, "info", _forbid_info)
    monkeypatch.setattr(maestro_dataset, "resample_poly", _forbid_resample)

    for i in range(len(src_16k)):
        ev, au = src_16k[i]
        assert ev.shape == (50, MIDI_EVENT_VOCCAB_SIZE)
        assert au.shape == (2, 16000)
        assert np.all(np.isfinite(au))


# ---------------------------------------------------------------------------
# 2. In-process Soundfile Bouncer Loader Parity & Zero-FFmpeg Verification
# ---------------------------------------------------------------------------


def _create_bouncer_fixture(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    sr_specs = [
        ("clip_flac_stereo_16k", ".flac", 16000, 2, 6.0, True),
        ("clip_wav_stereo_16k", ".wav", 16000, 2, 6.0, True),
        ("clip_flac_mono_16k", ".flac", 16000, 1, 6.0, False),
        ("sub/clip_wav_44k", ".wav", 44100, 2, 3.5, True),
    ]
    for idx, (stem, ext, sr, ch, dur, with_pedal) in enumerate(sr_specs):
        n = int(round(sr * dur))
        t = np.arange(n, dtype=np.float32) / float(sr)
        left = (0.35 * np.sin(2.0 * np.pi * (300.0 + 70.0 * idx) * t)).astype(np.float32)
        if ch == 1:
            data = left[:, None]
        else:
            right = (0.28 * np.cos(2.0 * np.pi * (450.0 + 50.0 * idx) * t)).astype(np.float32)
            data = np.stack([left, right], axis=1)
        audio_path = root / f"{stem}{ext}"
        audio_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(audio_path), data, sr)

        csv_path = root / f"{stem}.csv"
        csv_path.write_text(
            "0.25,60,0.60,96\n1.10,64,0.80,82\n2.40,67,0.50,104\n",
            encoding="utf-8",
        )
        if with_pedal:
            pedal_path = root / f"{stem}.pedal.csv"
            pedal_path.write_text("0.20,1.50,127\n2.30,3.10,100\n", encoding="utf-8")
    return root


@pytest.mark.skipif(not HAS_PRELOADED_RUST, reason="Compiled preloaded modelutil extension not available")
def test_in_process_soundfile_bouncer_parity_and_zero_ffmpeg(tmp_path, monkeypatch):
    bouncer_dir = _create_bouncer_fixture(tmp_path / "bouncer")
    samples = AudioToMidiDatasetLoader.load_sample_names(bouncer_dir)
    assert len(samples) == 4

    # 1. Legacy Rust reference (with ffmpeg available for .flac)
    leg_audio, leg_events, leg_names = modelutil.load_events_and_audio(
        str(bouncer_dir), samples, 16000, 5.0, 250, True, apply_sustain=True
    )
    leg_audio_arr = np.stack(leg_audio)
    leg_events_arr = np.stack(leg_events)

    # 2. Fast in-process soundfile path with PATH="" so ANY ffmpeg/ffprobe spawn would fail hard!
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("SAMPLE_CACHE_DIR", raising=False)

    fast_events, fast_audio, fast_names = AudioToMidiDatasetLoader.load_samples(
        bouncer_dir, 250, samples, 16000, 5.0, skip_cache=True, apply_sustain=True
    )
    assert fast_names == leg_names
    assert fast_events.shape == leg_events_arr.shape
    assert fast_audio.shape == leg_audio_arr.shape
    np.testing.assert_array_equal(fast_events, leg_events_arr)

    # Same-SR 16k stereo FLAC & WAV clips match legacy to float16 precision; pedal_mask == 1.0 on pedal clips
    for i, name in enumerate(fast_names):
        if "16k" in name:
            np.testing.assert_allclose(fast_audio[i], leg_audio_arr[i], rtol=1e-3, atol=2e-3)
        else:
            # 44.1k->16k polyphase vs Blackman-sinc resampler match closely on low-freq sine
            corr = float(np.corrcoef(fast_audio[i].ravel(), leg_audio_arr[i].ravel())[0, 1])
            assert corr > 0.999
        if "mono" not in name:
            assert np.all(fast_events[i, :100, PEDAL_MASK_INDEX] == 1.0)
        else:
            assert np.all(fast_events[i, :, PEDAL_MASK_INDEX] == 0.0)

    # 3. With transformations (seeded) — also zero ffmpeg under PATH=""
    ts = TransformSettings(
        pan_probability=0.5,
        gain_probability=0.5,
        reverb_probability=0.5,
        tuning_jitter_probability=0.5,
        eq_probability=0.5,
        seed=1234,
    )
    ev_t1, au_t1, names_t1 = AudioToMidiDatasetLoader.load_samples_with_transformations(
        bouncer_dir, 250, samples, 16000, 5.0, ts.to_modelutils(), skip_cache=True, apply_sustain=True
    )
    ev_t2, au_t2, names_t2 = AudioToMidiDatasetLoader.load_samples_with_transformations(
        bouncer_dir, 250, samples, 16000, 5.0, ts.to_modelutils(), skip_cache=True, apply_sustain=True
    )
    assert names_t1 == names_t2 == leg_names
    np.testing.assert_array_equal(ev_t1, ev_t2)
    np.testing.assert_array_equal(au_t1, au_t2)
    assert np.all(np.isfinite(au_t1))

    # 4. Direct Rust native WAV reader (without preloaded path) ALSO needs zero ffmpeg under PATH=""
    wav_only = [s for s in samples if "wav" in s]
    w_au, w_ev, w_names = modelutil.load_events_and_audio(
        str(bouncer_dir), wav_only, 16000, 5.0, 250, True, apply_sustain=True
    )
    assert len(w_au) == len(wav_only)
    assert len(w_names) == len(wav_only)

    # 5. AudioToMidiSource end-to-end under PATH=""
    src = AudioToMidiSource(
        bouncer_dir,
        output_divisions=250,
        sample_rate=16000,
        audio_duration=5.0,
        transform_settings=ts,
        mini_batch_size=4,
    )
    ev_src, au_src = src[0]
    assert ev_src.dtype == np.float16
    assert au_src.dtype == np.float16
    assert ev_src.shape[0] == len(leg_names)


def test_load_sample_names_follows_symlinked_subdirs(tmp_path):
    pool_a = _create_bouncer_fixture(tmp_path / "pool_a")
    pool_b = tmp_path / "pool_b"
    pool_b.mkdir()
    sf.write(str(pool_b / "extra.wav"), np.zeros((16000, 2), dtype=np.float32), 16000)
    (pool_b / "extra.csv").write_text("0.1,60,0.4,80\n", encoding="utf-8")

    combined = tmp_path / "combined"
    combined.mkdir()
    (combined / "a").symlink_to(pool_a)
    (combined / "b").symlink_to(pool_b)

    names = AudioToMidiDatasetLoader.load_sample_names(combined)
    assert len(names) == 5
    assert "b/extra" in names
    assert "a/clip_flac_stereo_16k" in names


# ---------------------------------------------------------------------------
# 3. Rust f32 Cached-Twiddle FFT Reverb, LUT Tuning Jitter, & Determinism
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_RUST_AUGS, reason="Compiled modelutil extension not available")
def test_rust_reverb_accuracy_vs_numpy_convolve_and_edge_lengths(tmp_path):
    sr = 16000
    rir_dir = tmp_path / "rirs"
    rir_dir.mkdir()
    # Deterministic real RIR starting with peak at 0 (so no peak-trimming shift)
    rir = np.zeros(512, dtype=np.float32)
    rir[0] = 1.0
    rir[50] = 0.45
    rir[180] = -0.25
    rir[400] = 0.12
    sf.write(str(rir_dir / "room.wav"), rir, sr, subtype="FLOAT")

    rng = np.random.default_rng(11)
    n = 4096
    audio = (0.3 * rng.standard_normal((1, 2, n))).astype(np.float32)
    events = np.zeros((1, 20, MIDI_EVENT_VOCCAB_SIZE), dtype=np.float32)

    # wet = 1.0 (pure wet convolution) so we can verify exact convolution accuracy against NumPy!
    ts = TransformSettings(
        reverb_probability=1.0,
        reverb_min_wet=1.0,
        reverb_max_wet=1.0,
        rir_dir=str(rir_dir),
        seed=99,
    )
    out_audio, _ = modelutil.transform_events_and_audio(
        audio, events, ts.to_modelutils(), is_mono=[False], sample_rate=sr
    )

    rir_norm = rir.astype(np.float64) / np.linalg.norm(rir.astype(np.float64))
    ref_l = np.convolve(audio[0, 0].astype(np.float64), rir_norm)[:n]
    ref_r = np.convolve(audio[0, 1].astype(np.float64), rir_norm)[:n]
    # Match RMS as reverb_sample does
    orig_rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    ref_rms = float(np.sqrt(np.mean(np.stack([ref_l, ref_r]) ** 2)))
    ref = (np.stack([ref_l, ref_r]) * (orig_rms / ref_rms)).astype(np.float32)
    max_peak = max(float(np.max(np.abs(audio))), 1.0)
    ref_peak = float(np.max(np.abs(ref)))
    if ref_peak > max_peak:
        ref *= max_peak / ref_peak

    max_diff = float(np.max(np.abs(out_audio[0] - ref)))
    assert max_diff < 1e-4, f"FFT reverb diff vs NumPy reference too large: {max_diff}"

    # Edge lengths (0, 1, 2, 3, 4, 7, 15, 16, 100): zero panics and finite outputs
    for edge_n in (0, 1, 2, 3, 4, 7, 15, 16, 100):
        a = np.full((2, 2, edge_n), 0.25, dtype=np.float32)
        e = np.zeros((2, 10, MIDI_EVENT_VOCCAB_SIZE), dtype=np.float32)
        ts_edge = TransformSettings(
            reverb_probability=1.0,
            tuning_jitter_probability=1.0,
            eq_probability=1.0,
            reverb_max_rt60=0.2,
            seed=7,
        )
        oa, oe = modelutil.transform_events_and_audio(
            a, e, ts_edge.to_modelutils(), is_mono=[False, False], sample_rate=sr
        )
        assert oa.shape == (2, 2, edge_n)
        assert oe.shape == (2, 10, MIDI_EVENT_VOCCAB_SIZE)
        assert np.all(np.isfinite(oa))
        assert np.all(np.isfinite(oe))


@pytest.mark.skipif(not HAS_RUST_AUGS, reason="Compiled modelutil extension not available")
def test_rust_transform_bit_identical_across_rayon_1_vs_8_threads():
    code = """
import base64, numpy as np, modelutil
from grain_loader import TransformSettings
rng = np.random.default_rng(77)
audio = (0.3 * rng.standard_normal((16, 2, 16000))).astype(np.float32)
events = np.zeros((16, 50, 444), dtype=np.float32)
events[:, 5:25, 2*88 + 40] = 1.0
events[:, 5, 40] = 1.0
ts = TransformSettings(
    pan_probability=0.5,
    channel_switch_probability=0.5,
    tuning_jitter_probability=1.0,
    reverb_probability=1.0,
    reverb_max_rt60=0.6,
    eq_probability=1.0,
    gain_probability=0.8,
    noise_probability=0.5,
    seed=2026,
)
oa, oe = modelutil.transform_events_and_audio(
    audio, events, ts.to_modelutils(), is_mono=[False]*16, sample_rate=16000
)
import hashlib
print(hashlib.sha256(oa.tobytes()).hexdigest(), hashlib.sha256(oe.tobytes()).hexdigest())
"""
    repo_root = str(Path(__file__).resolve().parent.parent)
    hashes = []
    for threads in ("1", "8"):
        env = dict(os.environ, RAYON_NUM_THREADS=threads, JAX_PLATFORMS="cpu", PYTHONPATH=repo_root)
        out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip()
        hashes.append(out)
    assert hashes[0] == hashes[1], f"Non-deterministic across Rayon 1T vs 8T: {hashes}"


# ---------------------------------------------------------------------------
# 4. Rebalanced Mixed Worker Allocation & Single-Pass mix_batch_iterators
# ---------------------------------------------------------------------------


def test_rebalanced_mixed_worker_allocation():
    # Prevents bouncer starvation at 14 workers @ 80% MAESTRO
    assert compute_mixed_worker_allocation(14, 0.80) == (2, 12)
    assert compute_mixed_worker_allocation(14, 0.80, maestro_is_native_sr=True) == (2, 12)
    assert compute_mixed_worker_allocation(14, 0.70, maestro_is_native_sr=True) == (3, 11)
    assert compute_mixed_worker_allocation(14, 0.50, maestro_is_native_sr=True) == (6, 8)
    assert compute_mixed_worker_allocation(14, 0.50, maestro_is_native_sr=False) == (5, 9)

    # Floor of >=2 for any source with >=10% share when num_workers >= 8
    for n in (8, 10, 12, 14, 16):
        bw, mw = compute_mixed_worker_allocation(n, 0.90)
        assert bw >= 2 and mw >= 2 and bw + mw == n
        bw2, mw2 = compute_mixed_worker_allocation(n, 0.10)
        assert bw2 >= 2 and mw2 >= 2 and bw2 + mw2 == n

    # Edge cases
    assert compute_mixed_worker_allocation(0, 0.5) == (0, 0)
    assert compute_mixed_worker_allocation(8, 0.0) == (8, 0)
    assert compute_mixed_worker_allocation(8, 1.0) == (0, 8)
    assert compute_mixed_worker_allocation(2, 0.95) == (1, 1)


def test_optimized_mix_batch_iterators_correctness_edge_cases_and_determinism():
    # 1. Empty chunk skipping, variable chunk sizes, exact tag preservation, and determinism
    def _stream(tag_base: int, chunk_sizes: list[int], dtype=np.float16):
        cursor = 0
        for sz in chunk_sizes:
            if sz == 0:
                yield np.zeros((0, 4, 8), dtype=dtype), np.zeros((0, 2, 16), dtype=dtype)
                continue
            vals = np.arange(cursor, cursor + sz, dtype=np.float32) + float(tag_base)
            ev = np.broadcast_to(vals[:, None, None], (sz, 4, 8)).astype(dtype).copy()
            au = np.broadcast_to(vals[:, None, None], (sz, 2, 16)).astype(dtype).copy()
            cursor += sz
            yield ev, au

    b1 = list(mix_batch_iterators(_stream(0, [0, 3, 5, 4]), _stream(1000, [2, 0, 6, 4]), batch_size=4, maestro_ratio=0.5, seed=7))
    b2 = list(mix_batch_iterators(_stream(0, [0, 3, 5, 4]), _stream(1000, [2, 0, 6, 4]), batch_size=4, maestro_ratio=0.5, seed=7))
    assert len(b1) >= 4
    for (ev1, au1), (ev2, au2) in zip(b1, b2):
        assert ev1.shape == (4, 4, 8)
        assert au1.shape == (4, 2, 16)
        np.testing.assert_array_equal(ev1, ev2)
        np.testing.assert_array_equal(au1, au2)
        # Every sample's event tag must match its audio tag (no cross-sample mismatch!)
        np.testing.assert_array_equal(ev1[:, 0, 0], au1[:, 0, 0])

    # 2. Mixed dtypes (float16 + float32) promote cleanly without silent truncation
    mixed = list(
        mix_batch_iterators(
            _stream(0, [8], dtype=np.float16),
            _stream(1000, [8], dtype=np.float32),
            batch_size=4,
            maestro_ratio=0.5,
            seed=3,
        )
    )
    assert len(mixed) == 4
    assert mixed[0][0].dtype == np.float32
    assert mixed[0][1].dtype == np.float32

    # 3. Mismatched chunk counts raise ValueError
    def _bad_stream():
        yield np.zeros((3, 4, 8), dtype=np.float16), np.zeros((2, 2, 16), dtype=np.float16)

    with pytest.raises(ValueError, match="Mismatched window counts"):
        next(mix_batch_iterators(_bad_stream(), _stream(100, [8]), batch_size=4, maestro_ratio=0.5, seed=1))
