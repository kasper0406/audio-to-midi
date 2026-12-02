"""Fast CPU unit tests for the iPhone microphone & real-room capture pipeline + CLI cleanup."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import struct
import zipfile

import numpy as np
import pytest
import soundfile as sf

import grain_loader
from grain_loader import TransformSettings
from labels import PACKED_HEAD_DIM, PACKED_TARGET_DIM
import maestro_dataset
import train as train_mod
from scripts import eval_phone_mic, prepare_rir_corpus

try:
    import modelutil

    HAS_RUST_PHONE_MIC = hasattr(modelutil, "transform_events_and_audio") and hasattr(
        modelutil.DatasetTransfromSettings(), "phone_mic_probability"
    )
except Exception:
    modelutil = None
    HAS_RUST_PHONE_MIC = False


def _write_test_midi(path: Path, notes: list[tuple[float, float, int, int]]) -> None:
    """Write a minimal single-track SMF MIDI file with tempo 120 BPM (480 ticks/beat)."""
    ticks_per_beat = 480
    us_per_beat = 500_000  # 120 BPM -> 960 ticks/sec
    events: list[tuple[int, bytes]] = [(0, bytes([0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20]))]
    for onset, offset, pitch, vel in notes:
        t_on = int(round(onset * ticks_per_beat * 1_000_000 / us_per_beat))
        t_off = int(round(offset * ticks_per_beat * 1_000_000 / us_per_beat))
        events.append((t_on, bytes([0x90, pitch, vel])))
        events.append((t_off, bytes([0x80, pitch, 0])))
    events.sort(key=lambda item: item[0])

    def _vlq(val: int) -> bytes:
        out = [val & 0x7F]
        val >>= 7
        while val:
            out.append((val & 0x7F) | 0x80)
            val >>= 7
        return bytes(reversed(out))

    track = bytearray()
    prev = 0
    for tick, payload in events:
        track.extend(_vlq(max(0, tick - prev)))
        track.extend(payload)
        prev = tick
    track.extend(b"\x00\xff\x2f\x00")

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ticks_per_beat)
    chunk = b"MTrk" + struct.pack(">I", len(track)) + bytes(track)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + chunk)


def _make_synthetic_rir_file(
    path: Path,
    *,
    sr: int,
    rt60_s: float,
    leading_zeros: int = 120,
    invert_polarity: bool = False,
    channels: int = 1,
    seed: int = 0,
) -> None:
    rng = np.random.default_rng(seed)
    n = int(round(rt60_s * sr)) + leading_zeros
    t = np.arange(max(1, n - leading_zeros), dtype=np.float64) / float(sr)
    tau = max(1e-3, rt60_s / (3.0 * np.log(10.0)))
    ir = np.zeros(n, dtype=np.float64)
    ir[leading_zeros] = -1.0 if invert_polarity else 1.0
    ir[leading_zeros + 1 :] = 0.20 * np.exp(-t[1:] / tau) * rng.standard_normal(t.size - 1)

    path.parent.mkdir(parents=True, exist_ok=True)
    if channels == 1:
        sf.write(str(path), ir.astype(np.float32), sr, subtype="FLOAT")
    else:
        # Multi-channel with secondary channel shifted & attenuated so max-RMS channel is ch0
        ch1 = np.roll(ir, 7) * 0.4
        sf.write(str(path), np.stack([ir, ch1], axis=1).astype(np.float32), sr, subtype="FLOAT")


# ---------------------------------------------------------------------------
# 1. TransformSettings & train.py CLI cleanup
# ---------------------------------------------------------------------------


def test_transform_settings_phone_mic_probability_validation():
    ts_default = TransformSettings()
    assert ts_default.phone_mic_probability == 0.0

    # Positional backward compatibility: rir_dir is still arg #11, seed is arg #12
    ts_pos = TransformSettings(
        0.1, 0.0, 0.0, 0.0, 0.2, 0.1, 0.0, 0.1, 0.2, 0.2, "/tmp/rirs", 123
    )
    assert ts_pos.rir_dir == "/tmp/rirs"
    assert ts_pos.seed == 123
    assert ts_pos.phone_mic_probability == 0.0

    ts_ok = TransformSettings(phone_mic_probability=0.25)
    assert ts_ok.phone_mic_probability == pytest.approx(0.25)

    for bad_p in (-0.01, 1.01, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError, match="phone_mic_probability"):
            TransformSettings(phone_mic_probability=bad_p)


def test_train_cli_pruned_flags_and_rir_dir_wiring(tmp_path):
    args = train_mod.parse_args([])
    assert args.rir_dir is None
    for removed in (
        "aug_preset",
        "label_smoothing",
        "allow_stereo_augment_on_mono",
        "prior_sample_count",
        "lr_min_ratio",
    ):
        assert not hasattr(args, removed), f"Removed flag attribute {removed!r} still present"

    for pruned_argv in (
        ["--aug-preset", "mild"],
        ["--label-smoothing", "0.01"],
        ["--allow-stereo-augment-on-mono"],
        ["--prior-sample-count", "16"],
        ["--lr-min-ratio", "0.05"],
    ):
        with pytest.raises(SystemExit):
            train_mod.parse_args(pruned_argv)

    # --rir-dir validation: missing dir, empty dir, and empty train/ dir all rejected
    with pytest.raises(SystemExit):
        train_mod.parse_args(["--rir-dir", str(tmp_path / "missing_rirs")])
    empty_dir = tmp_path / "empty_rirs"
    empty_dir.mkdir()
    with pytest.raises(SystemExit):
        train_mod.parse_args(["--rir-dir", str(empty_dir)])
    empty_train_dir = tmp_path / "empty_train_rirs"
    (empty_train_dir / "train").mkdir(parents=True)
    (empty_train_dir / "val").mkdir(parents=True)
    _make_synthetic_rir_file(empty_train_dir / "val" / "leak.wav", sr=16000, rt60_s=0.3, seed=1)
    with pytest.raises(SystemExit):
        train_mod.parse_args(["--rir-dir", str(empty_train_dir)])

    # Flat dir containing only a symlinked .wav must also be rejected (matches Rust eligibility)
    symlink_only_dir = tmp_path / "symlink_only_rirs"
    symlink_only_dir.mkdir()
    (symlink_only_dir / "alias.wav").symlink_to(empty_train_dir / "val" / "leak.wav")
    with pytest.raises(SystemExit):
        train_mod.parse_args(["--rir-dir", str(symlink_only_dir)])

    rir_dir = tmp_path / "real_rirs"
    _make_synthetic_rir_file(rir_dir / "train" / "r0.wav", sr=16000, rt60_s=0.3, seed=2)
    parsed = train_mod.parse_args(["--rir-dir", str(rir_dir)])
    assert parsed.rir_dir == rir_dir

    ts = train_mod.build_transform_settings(rir_dir=parsed.rir_dir)
    assert ts.phone_mic_probability == pytest.approx(0.20)
    assert ts.label_smoothing_alpha == 0.0
    assert ts.rir_dir == str(rir_dir)
    assert ts.reverb_probability == pytest.approx(0.20)
    assert ts.eq_probability == pytest.approx(0.25)


def test_numpy_fallback_rejects_phone_mic_probability_without_rust(monkeypatch):
    ts = TransformSettings(phone_mic_probability=0.5, seed=7)
    audio = np.zeros((1, 2, 1600), dtype=np.float32)
    events = np.zeros((1, 10, PACKED_TARGET_DIM), dtype=np.float32)
    monkeypatch.delattr(maestro_dataset.modelutil, "transform_events_and_audio", raising=False)
    with pytest.raises(RuntimeError, match="phone_mic_probability"):
        maestro_dataset.apply_maestro_augmentations(events, audio, ts, sample_rate=16000)


# ---------------------------------------------------------------------------
# 2. prepare_rir_corpus.py (resampling, peak alignment, zero room leakage)
# ---------------------------------------------------------------------------


def test_prepare_rir_corpus_resamples_aligns_peak_and_splits_by_room_zero_leakage(tmp_path):
    raw_dir = tmp_path / "raw_rirs"
    # 10 distinct rooms with 2 mic positions each, mixed sample rates (48k, 44.1k, 16k),
    # inverted polarity, multi-channel, plus 1 silent degenerate file that must be skipped.
    srs = (48000, 44100, 16000)
    for room_idx in range(10):
        room_dir = raw_dir / f"room_{room_idx:02d}"
        for mic_idx in range(2):
            _make_synthetic_rir_file(
                room_dir / f"mic_{mic_idx}.wav",
                sr=srs[(room_idx + mic_idx) % len(srs)],
                rt60_s=0.22 + 0.05 * room_idx,
                leading_zeros=200 + 30 * mic_idx,
                invert_polarity=(mic_idx == 1),
                channels=2 if (room_idx % 2 == 0) else 1,
                seed=100 * room_idx + mic_idx,
            )
    # Degenerate all-zero file
    sf.write(str(raw_dir / "room_00" / "silent.wav"), np.zeros(1024, dtype=np.float32), 16000)

    out_dir = tmp_path / "prepared_rirs"
    manifest = prepare_rir_corpus.prepare_rir_corpus(
        output_dir=out_dir,
        input_dirs=[raw_dir],
        source="local",
        sample_rate=16000,
        max_duration_s=1.5,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )

    assert manifest["version"] == 1
    assert manifest["sample_rate"] == 16000
    assert manifest["skipped_files"] == 1
    assert sum(manifest["split_counts"].values()) == 20
    assert manifest["split_counts"]["train"] > 0
    assert manifest["split_counts"]["val"] > 0
    assert manifest["split_counts"]["test"] > 0
    assert (out_dir / "manifest.json").is_file()

    # Zero room-group overlap across splits
    groups_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for entry in manifest["entries"]:
        split = entry["split"]
        groups_by_split[split].add(entry["room_group"])
        wav_path = out_dir / entry["path"]
        assert wav_path.is_file()
        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        assert sr == 16000
        assert data.ndim == 1
        assert data.size <= int(round(1.5 * 16000))
        # Direct-path peak strictly at sample 0 with positive polarity and unit L2 norm
        assert int(np.argmax(np.abs(data))) == 0
        assert float(data[0]) > 0.0
        assert float(np.linalg.norm(data)) == pytest.approx(1.0, abs=1e-4)
        assert 0.03 <= float(entry["rt60_est_s"]) <= 1.5

    assert groups_by_split["train"].isdisjoint(groups_by_split["val"])
    assert groups_by_split["train"].isdisjoint(groups_by_split["test"])
    assert groups_by_split["val"].isdisjoint(groups_by_split["test"])


def test_prepare_rir_corpus_archive_and_openslr_room_grouping(tmp_path):
    # Verify OpenSLR-28 room group inference keeps different mic angles in the same room together
    g1 = prepare_rir_corpus.infer_room_group(
        Path("RIRS_NOISES/real_rirs_isotropic_noises/RVB2014_type1_rir_largeroom1_far_angla.wav"),
        source="openslr28",
    )
    g2 = prepare_rir_corpus.infer_room_group(
        Path("RIRS_NOISES/real_rirs_isotropic_noises/RVB2014_type1_rir_largeroom1_near_anglb.wav"),
        source="openslr28",
    )
    g3 = prepare_rir_corpus.infer_room_group(
        Path("RIRS_NOISES/real_rirs_isotropic_noises/RVB2014_type1_rir_smallroom2_near_angla.wav"),
        source="openslr28",
    )
    assert g1 == g2
    assert g1 != g3

    # Test --archive zip extraction path for --source mit
    zip_path = tmp_path / "mit_mini.zip"
    staging = tmp_path / "zip_src"
    for idx in range(6):
        _make_synthetic_rir_file(
            staging / f"h{idx:03d}_Room{idx}.wav", sr=32000, rt60_s=0.35, seed=idx + 10
        )
    with zipfile.ZipFile(zip_path, "w") as zf:
        for p in sorted(staging.glob("*.wav")):
            zf.write(p, arcname=f"Audio/{p.name}")

    out_dir = tmp_path / "mit_out"
    manifest = prepare_rir_corpus.prepare_rir_corpus(
        output_dir=out_dir,
        source="mit",
        archive_path=zip_path,
        sample_rate=16000,
    )
    assert sum(manifest["split_counts"].values()) == 6
    assert manifest["room_group_counts"]["train"] >= 1
    assert manifest["room_group_counts"]["val"] >= 1
    assert manifest["room_group_counts"]["test"] >= 1


# ---------------------------------------------------------------------------
# 3. eval_phone_mic.py (all 3 profiles, FFmpeg AAC alignment, held-out RIRs)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile", eval_phone_mic.PHONE_MIC_PROFILES)
def test_eval_phone_mic_profiles_alignment_mono_rms_and_finiteness(profile):
    sr = 16000
    n = 24000  # 1.5 s
    impulse_idx = 8000
    stereo = np.zeros((2, n), dtype=np.float32)
    # High-peak unit-RMS-like impulse + gentle background sine so RMS is realistic
    t = np.arange(n, dtype=np.float32) / float(sr)
    stereo[0] = 0.05 * np.sin(2.0 * np.pi * 660.0 * t)
    stereo[1] = 0.04 * np.sin(2.0 * np.pi * 660.0 * t)
    stereo[0, impulse_idx] += 4.0
    stereo[1, impulse_idx] += 3.6

    degraded = eval_phone_mic.degrade_phone_mic_profile(stereo, profile, sample_rate=sr, seed=123)
    assert degraded.shape == (2, n)
    assert degraded.dtype == np.float32
    assert np.all(np.isfinite(degraded))
    # Exact mono output (L == R)
    assert np.array_equal(degraded[0], degraded[1])

    # Zero impulse onset shift (<= 2 samples @ 16 kHz, including FFmpeg AAC 64k round-trip!)
    peak_idx = int(np.argmax(np.abs(degraded[0])))
    assert abs(peak_idx - impulse_idx) <= 2, (
        f"profile={profile}: impulse peak shifted from {impulse_idx} to {peak_idx}"
    )

    # RMS preservation within reasonable tolerance
    in_rms = float(np.sqrt(np.mean(stereo.astype(np.float64) ** 2)))
    out_rms = float(np.sqrt(np.mean(degraded.astype(np.float64) ** 2)))
    assert abs(out_rms - in_rms) / max(in_rms, 1e-6) < 0.20


def test_eval_phone_mic_ffmpeg_aac_roundtrip_high_peak_alignment():
    sr = 16000
    n = 20000
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Unit-RMS-like waveform with peaks ~5.0 (verifies headroom scaling prevents hard clipping)
    x = 0.8 * np.sin(2.0 * np.pi * 440.0 * t)
    x[6000] += 4.5
    out = eval_phone_mic.apply_ffmpeg_aac_roundtrip(x, sample_rate=sr, bitrate="64k")
    assert out.shape == (n,)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    # Impulse aligned to within <= 1 sample and peak > 2.5 (not clipped to 1.0!)
    peak_idx = int(np.argmax(np.abs(out)))
    assert abs(peak_idx - 6000) <= 1
    assert float(np.max(np.abs(out))) > 2.5


def test_eval_phone_mic_heldout_rirs_never_loads_train_and_runs_benchmark(tmp_path):
    sr = 16000
    # Prepare a tiny RIR corpus with train/val/test
    raw_dir = tmp_path / "raw_rirs"
    for r in range(6):
        _make_synthetic_rir_file(
            raw_dir / f"room_{r}" / "ir.wav",
            sr=sr,
            rt60_s=0.20 + 0.08 * r,
            seed=r + 1,
        )
    rir_corpus = tmp_path / "rir_corpus"
    prepare_rir_corpus.prepare_rir_corpus(
        output_dir=rir_corpus,
        input_dirs=[raw_dir],
        sample_rate=sr,
        seed=42,
    )

    with pytest.raises(ValueError, match="val"):
        eval_phone_mic.load_heldout_rirs(rir_corpus, split="train", sample_rate=sr)

    val_rirs = eval_phone_mic.load_heldout_rirs(rir_corpus, split="val", sample_rate=sr)
    assert len(val_rirs) >= 1
    for label, arr, _rt60 in val_rirs:
        assert label.startswith("val/")
        assert int(np.argmax(np.abs(arr))) == 0

    # Create a tiny synthetic 1-piece MAESTRO validation directory
    maestro_dir = tmp_path / "maestro_mini"
    dur = 3.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
    sig = 0.35 * np.sin(2.0 * np.pi * 440.0 * t)
    wav_path = maestro_dir / "2018" / "p0.wav"
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav_path), np.stack([sig, sig * 0.9], axis=1), sr, subtype="PCM_16")
    _write_test_midi(maestro_dir / "2018" / "p0.midi", [(0.4, 1.8, 69, 88)])
    with (maestro_dir / "maestro-v3.0.0.csv").open("w", encoding="utf-8", newline="") as fh:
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
                "canonical_title": "Piece0",
                "split": "validation",
                "year": "2018",
                "midi_filename": "2018/p0.midi",
                "audio_filename": "2018/p0.wav",
                "duration": str(dur),
            }
        )

    # Stub predictor returning a clean note at A4 (pitch 69 -> key index 48)
    def stub_predict(_model, _state, windows, window_duration, overlap=0.5, **_kwargs):
        num_frames = 250
        dpf = float(window_duration) / float(num_frames)
        probs = np.zeros((num_frames, PACKED_HEAD_DIM), dtype=np.float32)
        key = 69 - 21
        probs[20:23, key] = 0.95        # onset (0.4 s)
        probs[90:93, 88 + key] = 0.95   # offset (1.8 s)
        probs[20:91, 176 + key] = 0.95  # frame
        indiv = np.repeat(probs[None, :, :], max(1, len(windows)), axis=0)
        return indiv, probs, dpf

    report = eval_phone_mic.run_phone_mic_benchmark(
        None,
        None,
        maestro_dir=maestro_dir,
        maestro_split="validation",
        rir_dir=rir_corpus,
        profiles=eval_phone_mic.PHONE_MIC_PROFILES,
        max_pieces=1,
        sample_rate=sr,
        predict_fn=stub_predict,
        seed=42,
    )

    assert report["config"]["rir_split"] == "val"
    assert report["config"]["num_heldout_rirs"] == len(val_rirs)
    assert report["clean_maestro"]["num_pieces"] == 1
    assert set(report["profiles"].keys()) == set(eval_phone_mic.PHONE_MIC_PROFILES)
    for prof in eval_phone_mic.PHONE_MIC_PROFILES:
        block = report["profiles"][prof]
        assert block["num_pieces"] == 1
        assert "onset_f1_delta" in block["deltas_vs_clean"]

    md = eval_phone_mic.format_markdown_summary(report)
    assert "iPhone-Mic & Real-Room Benchmark Summary" in md
    for prof in eval_phone_mic.PHONE_MIC_PROFILES:
        assert prof in md


# ---------------------------------------------------------------------------
# 4. Compiled Rust modelutil Python-binding integration test
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_RUST_PHONE_MIC, reason="Compiled modelutil with phone_mic_probability not loaded")
def test_rust_modelutil_phone_mic_python_binding(tmp_path):
    sr = 16000
    n = 8000
    rir_dir = tmp_path / "split_rirs"
    _make_synthetic_rir_file(rir_dir / "train" / "roomA.wav", sr=sr, rt60_s=0.25, invert_polarity=True, seed=1)
    _make_synthetic_rir_file(rir_dir / "val" / "roomB.wav", sr=sr, rt60_s=0.40, seed=2)

    impulse_idx = 2000
    audio = np.zeros((2, 2, n), dtype=np.float32)
    audio[:, 0, impulse_idx] = 0.9
    audio[:, 1, impulse_idx] = 0.6
    events = np.zeros((2, 50, PACKED_TARGET_DIM), dtype=np.float32)
    events[:, 12, 48] = 1.0

    ts = TransformSettings(
        phone_mic_probability=1.0,
        reverb_probability=1.0,
        eq_probability=1.0,
        rir_dir=str(rir_dir),
        seed=99,
    )
    rs_settings = ts.to_modelutils()
    assert rs_settings.phone_mic_probability == pytest.approx(1.0)

    out_audio, out_events = modelutil.transform_events_and_audio(
        audio, events, rs_settings, is_mono=[False, False], allow_stereo_augment_on_mono=False, sample_rate=sr
    )
    assert out_audio.shape == audio.shape
    assert np.array_equal(out_events, events)
    assert np.all(np.isfinite(out_audio))
    for b in range(2):
        assert np.array_equal(out_audio[b, 0], out_audio[b, 1])
        peak_idx = int(np.argmax(np.abs(out_audio[b, 0])))
        assert abs(peak_idx - impulse_idx) <= 2


# ---------------------------------------------------------------------------
# 5. Review-hardening regression tests (split confinement, overwrite atomicity,
#    OpenSLR rir_list filtering, collision uniqueness, zero-lookahead AGC, paired AAC)
# ---------------------------------------------------------------------------


def test_prepare_rir_corpus_atomic_overwrite_collisions_nested_rooms_dedup_and_ratios(
    tmp_path, monkeypatch
):
    sr = 16000
    # 1. Nested room dirs room_a/mic_1/room.wav, room_a/mic_2/room.wav, room_a/mic_3/room.wav:
    #    all share room group `local:room_a` AND have 3-way filename collision on `room.wav`!
    d1 = tmp_path / "in1"
    for mic in range(3):
        _make_synthetic_rir_file(
            d1 / "room_a" / f"mic_{mic}" / "room.wav",
            sr=sr,
            rt60_s=0.25 + 0.03 * mic,
            seed=10 + mic,
        )
    # Polarity-inverted duplicate containing exact zeros (-0.0 edge case) in another room folder:
    # must canonicalize -0.0 -> +0.0 and deduplicate BEFORE split assignment!
    orig_wave, _ = sf.read(str(d1 / "room_a" / "mic_0" / "room.wav"), dtype="float32")
    inv_wave = -orig_wave.copy()
    inv_wave[1] = -0.0  # force IEEE-754 negative zero
    (d1 / "room_dup").mkdir(parents=True)
    sf.write(str(d1 / "room_dup" / "copy.wav"), inv_wave, sr, subtype="FLOAT")

    # Distinct rooms + an in-root symlink in room_a pointing to room_b/first.wav:
    # room_b's takes must NEVER be split across room_a and room_b!
    _make_synthetic_rir_file(d1 / "room_b" / "first.wav", sr=sr, rt60_s=0.30, seed=101)
    _make_synthetic_rir_file(d1 / "room_b" / "second.wav", sr=sr, rt60_s=0.32, seed=102)
    (d1 / "room_a" / "alias_to_b.wav").symlink_to(d1 / "room_b" / "first.wav")
    for r in ("room_c", "room_d"):
        _make_synthetic_rir_file(d1 / r / "ir.wav", sr=sr, rt60_s=0.30, seed=hash(r) & 0xFFFF)

    # Direct signed-zero canonicalization check on process_rir_audio:
    # keep +0.0 in BOTH inputs while inverting only the nonzero samples, so polarity flip produces
    # -0.0 unless canonicalization converts -0.0 -> +0.0!
    p_arr = np.zeros(32, dtype=np.float64)
    p_arr[[0, 2]] = [0.5, 0.25]
    n_arr = np.zeros(32, dtype=np.float64)
    n_arr[[0, 2]] = [-0.5, -0.25]
    proc_p, _ = prepare_rir_corpus.process_rir_audio(p_arr, sr)
    proc_n, _ = prepare_rir_corpus.process_rir_audio(n_arr, sr)
    assert np.array_equal(proc_p, proc_n)
    assert not bool(np.signbit(proc_n[1]))
    assert proc_p.tobytes() == proc_n.tobytes()

    out_dir = tmp_path / "corp"
    manifest = prepare_rir_corpus.prepare_rir_corpus(
        output_dir=out_dir,
        input_dirs=[d1],
        sample_rate=sr,
        seed=42,
    )
    assert manifest["deduplicated_files"] == 1
    assert len(manifest["entries"]) == 7  # 3 room_a + 2 room_b + room_c + room_d
    paths = [e["path"] for e in manifest["entries"]]
    assert len(set(paths)) == 7, "3-way filename collision must produce 7 unique output WAVs"
    assert all("alias_to_b" not in p for p in paths), "in-root symlink alias must not be emitted"
    # All 3 room_a mics and BOTH room_b takes stay under their canonical room groups & single splits
    room_a_entries = [e for e in manifest["entries"] if e["room_group"] == "local:room_a"]
    room_b_entries = [e for e in manifest["entries"] if e["room_group"] == "local:room_b"]
    assert len(room_a_entries) == 3
    assert len(room_b_entries) == 2
    assert len({e["split"] for e in room_a_entries}) == 1
    assert len({e["split"] for e in room_b_entries}) == 1

    # 2. Failed --overwrite during validation AND during publication MUST keep prior corpus intact!
    prior_manifest_bytes = (out_dir / "manifest.json").read_bytes()
    prior_val_files = sorted(p.name for p in (out_dir / "val").glob("*.wav"))
    with pytest.raises(ValueError, match="Split ratios must sum to 1.0"):
        prepare_rir_corpus.prepare_rir_corpus(
            output_dir=out_dir,
            input_dirs=[d1],
            sample_rate=sr,
            train_ratio=0.5,
            val_ratio=0.15,
            test_ratio=0.15,
            overwrite=True,
        )
    assert (out_dir / "manifest.json").read_bytes() == prior_manifest_bytes

    # Exercise atomic overwrite success (renameat2 RENAME_EXCHANGE on Linux) AND fallback rollback
    prepare_rir_corpus.prepare_rir_corpus(
        output_dir=out_dir,
        input_dirs=[d1],
        sample_rate=sr,
        seed=42,
        overwrite=True,
    )
    assert (out_dir / "manifest.json").is_file()

    # Inject a KeyboardInterrupt on the fallback second os.rename (stage_root -> out_root) to verify rollback!
    monkeypatch.setattr(prepare_rir_corpus, "_try_linux_rename_exchange", lambda _s, _d: False)
    real_rename = prepare_rir_corpus.os.rename
    rename_calls = {"n": 0}

    def failing_rename(src, dst):
        rename_calls["n"] += 1
        if rename_calls["n"] == 2:
            raise KeyboardInterrupt("injected publication interrupt")
        return real_rename(src, dst)

    monkeypatch.setattr(prepare_rir_corpus.os, "rename", failing_rename)
    with pytest.raises(KeyboardInterrupt, match="injected publication interrupt"):
        prepare_rir_corpus.prepare_rir_corpus(
            output_dir=out_dir,
            input_dirs=[d1],
            sample_rate=sr,
            overwrite=True,
        )
    assert (out_dir / "manifest.json").read_bytes() == prior_manifest_bytes
    assert sorted(p.name for p in (out_dir / "val").glob("*.wav")) == prior_val_files

    # 3. Zero split ratio strictly honored (train_ratio=0 -> zero train rooms)
    zero_train_map = prepare_rir_corpus.assign_room_group_splits(
        ["g1", "g2", "g3", "g4"],
        train_ratio=0.0,
        val_ratio=0.5,
        test_ratio=0.5,
        seed=42,
    )
    assert "train" not in zero_train_map.values()
    assert set(zero_train_map.values()) == {"val", "test"}

    two_room_no_val = prepare_rir_corpus.assign_room_group_splits(
        ["g1", "g2"],
        train_ratio=0.8,
        val_ratio=0.0,
        test_ratio=0.2,
        seed=42,
    )
    assert "val" not in two_room_no_val.values()
    assert set(two_room_no_val.values()) == {"train", "test"}


def test_prepare_rir_corpus_openslr28_uses_rir_list_and_excludes_isotropic_noises(tmp_path):
    sr = 16000
    zip_path = tmp_path / "openslr28_mini.zip"
    staging = tmp_path / "slr_stage"
    rir_sub = staging / "RIRS_NOISES" / "real_rirs_isotropic_noises"
    _make_synthetic_rir_file(rir_sub / "RVB2014_type1_rir_smallroom1_a.wav", sr=sr, rt60_s=0.22, seed=1)
    _make_synthetic_rir_file(rir_sub / "RVB2014_type1_rir_smallroom1_b.wav", sr=sr, rt60_s=0.24, seed=2)
    _make_synthetic_rir_file(rir_sub / "RVB2014_type1_rir_mediumroom2_a.wav", sr=sr, rt60_s=0.40, seed=3)
    _make_synthetic_rir_file(rir_sub / "RVB2014_type1_rir_largeroom3_a.wav", sr=sr, rt60_s=0.60, seed=4)
    # Isotropic noise recording living in the SAME directory — must be EXCLUDED!
    _make_synthetic_rir_file(rir_sub / "RVB2014_type1_noise_largeroom3_1.wav", sr=sr, rt60_s=0.50, seed=99)

    rir_list_text = "\n".join(
        [
            "--rir-id rir1 --room-id room_small_1 --receiver-position-id 1 --source-position-id 1 RIRS_NOISES/real_rirs_isotropic_noises/RVB2014_type1_rir_smallroom1_a.wav",
            "--rir-id rir2 --room-id room_small_1 --receiver-position-id 2 --source-position-id 1 RIRS_NOISES/real_rirs_isotropic_noises/RVB2014_type1_rir_smallroom1_b.wav",
            "--rir-id rir3 --room-id room_med_2 --receiver-position-id 1 --source-position-id 1 RIRS_NOISES/real_rirs_isotropic_noises/RVB2014_type1_rir_mediumroom2_a.wav",
            "--rir-id rir4 --room-id room_large_3 --receiver-position-id 1 --source-position-id 1 RIRS_NOISES/real_rirs_isotropic_noises/RVB2014_type1_rir_largeroom3_a.wav",
        ]
    )
    (rir_sub / "rir_list").write_text(rir_list_text + "\n", encoding="utf-8")

    with zipfile.ZipFile(zip_path, "w") as zf:
        for p in sorted(rir_sub.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(staging).as_posix())

    out_dir = tmp_path / "slr_out"
    manifest = prepare_rir_corpus.prepare_rir_corpus(
        output_dir=out_dir,
        source="openslr28",
        archive_path=zip_path,
        sample_rate=sr,
    )
    assert len(manifest["entries"]) == 4
    for entry in manifest["entries"]:
        assert "noise_" not in entry["path"], f"Isotropic noise leaked into RIR corpus: {entry}"
    # Official room_small_1 stays together in one split
    small_splits = {
        e["split"] for e in manifest["entries"] if e["room_group"] == "openslr28:room_small_1"
    }
    assert len(small_splits) == 1


def test_eval_phone_mic_strict_split_confinement_zero_lookahead_agc_and_paired_aac(tmp_path):
    sr = 16000
    # 1. Cross-split manifest entry (`val` entry pointing to `train/r0.wav`) MUST raise ValueError
    bad_manifest_dir = tmp_path / "bad_manifest"
    _make_synthetic_rir_file(bad_manifest_dir / "train" / "r0.wav", sr=sr, rt60_s=0.3, seed=1)
    (bad_manifest_dir / "val").mkdir(parents=True)
    (bad_manifest_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "entries": [{"split": "val", "path": "train/r0.wav", "rt60_est_s": 0.3}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outside designated split"):
        eval_phone_mic.load_heldout_rirs(bad_manifest_dir, split="val", sample_rate=sr)

    # 2. Cross-split symlink without manifest (`val/alias.wav -> ../train/r0.wav`) MUST raise ValueError
    bad_symlink_dir = tmp_path / "bad_symlink"
    _make_synthetic_rir_file(bad_symlink_dir / "train" / "r0.wav", sr=sr, rt60_s=0.3, seed=2)
    (bad_symlink_dir / "val").mkdir(parents=True)
    (bad_symlink_dir / "val" / "alias.wav").symlink_to(bad_symlink_dir / "train" / "r0.wav")
    with pytest.raises(ValueError, match="symlink"):
        eval_phone_mic.load_heldout_rirs(bad_symlink_dir, split="val", sample_rate=sr)

    # 3. Symlinked split dir (`val -> train`) MUST raise ValueError
    bad_split_link = tmp_path / "bad_split_link"
    _make_synthetic_rir_file(bad_split_link / "train" / "r0.wav", sr=sr, rt60_s=0.3, seed=3)
    (bad_split_link / "val").symlink_to(bad_split_link / "train")
    with pytest.raises(ValueError, match="symlink"):
        eval_phone_mic.load_heldout_rirs(bad_split_link, split="val", sample_rate=sr)

    # 4. Strictly zero-lookahead AGC causality: modifying sample t0+1 WITH a massive RMS-changing
    #    burst must cause ZERO change (bit-identical) to output at <= t0!
    n = 4096
    t0 = 1000
    t_ax = np.arange(n, dtype=np.float64) / float(sr)
    x1 = 0.5 * np.sin(2.0 * np.pi * 440.0 * t_ax)
    x2 = x1.copy()
    x2[t0 + 1 :] += 5.0 * np.sin(2.0 * np.pi * 880.0 * t_ax[t0 + 1 :])  # drastically alters clip RMS!
    y1 = eval_phone_mic._apply_zero_lookahead_agc(x1, sample_rate=sr)
    y2 = eval_phone_mic._apply_zero_lookahead_agc(x2, sample_rate=sr)
    assert np.array_equal(y1[: t0 + 1], y2[: t0 + 1]), (
        "AGC leaked future sample or whole-clip RMS into <= t0 output!"
    )

    # 5. voice_memo_aac64 encodes the EXACT living_room_table capture (isolates AAC codec only)
    t = np.arange(16000, dtype=np.float32) / float(sr)
    stereo = np.stack([0.3 * np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=0)
    table = eval_phone_mic.degrade_phone_mic_profile(stereo, "living_room_table", sample_rate=sr, seed=77)
    aac_direct = eval_phone_mic._encode_voice_memo_aac64_from_table_capture(
        table,
        target_rms=eval_phone_mic._stereo_rms(stereo),
        max_allowed_peak=max(float(np.max(np.abs(stereo))), 1.0),
        sample_rate=sr,
    )
    aac_via_profile = eval_phone_mic.degrade_phone_mic_profile(
        stereo, "voice_memo_aac64", sample_rate=sr, seed=77
    )
    assert np.array_equal(aac_direct, aac_via_profile)

