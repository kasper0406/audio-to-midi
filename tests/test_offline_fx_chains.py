import csv
import os
import subprocess
import sys
import types
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

if "modelutil" not in sys.modules:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

from audio_to_midi_dataset import AudioToMidiDatasetLoader  # noqa: E402
import offline_fx_chains as fx  # noqa: E402
import prepare_fx_pool as pool  # noqa: E402


def _make_piano_burst(
    duration_sec: float = 1.5,
    sr: int = fx.SR_WORK,
    scale: float = 0.25,
    f0: float = 261.63,
) -> np.ndarray:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr
    env = np.where(t >= 0.1, np.exp(-(t - 0.1) / 0.25), 0.0)
    tone = (
        np.sin(2.0 * np.pi * f0 * t)
        + 0.5 * np.sin(2.0 * np.pi * (2.0 * f0) * t)
        + 0.25 * np.sin(2.0 * np.pi * (3.0 * f0) * t)
    )
    l = scale * env * tone
    r = scale * 0.9 * env * np.sin(2.0 * np.pi * f0 * t + 0.15)
    return np.stack([l, r], axis=0)


def test_dsp_impulse_real_attack_and_ir_lpf_invariants():
    imp = fx.verify_impulse_alignment()
    assert set(imp.keys()) == set(fx.VALID_CHAINS)
    for cid, (s48, s16) in imp.items():
        lim48, lim16 = fx.impulse_alignment_limits(cid)
        assert abs(s48) <= lim48 and abs(s48) <= 47, f"{cid} 48k impulse shift {s48} (limit {lim48})"
        assert abs(s16) <= lim16 and abs(s16) <= 15, f"{cid} 16k impulse shift {s16} (limit {lim16})"
        if cid in fx.LEGACY_V11_CHAINS:
            assert abs(s48) <= 2, f"legacy {cid} 48k impulse shift {s48}"
            assert abs(s16) <= 1, f"legacy {cid} 16k impulse shift {s16}"

    atk = fx.verify_real_attack_alignment()
    assert set(atk.keys()) == set(fx.VALID_CHAINS)
    for cid, shifts in atk.items():
        lim_atk = 1 if cid in fx.LEGACY_V11_CHAINS else 2
        for label, delta in shifts.items():
            assert abs(delta) <= lim_atk, f"{cid} {label} attack shift {delta} (limit {lim_atk})"

    mono_db_5ms = fx.verify_mono_attack_compatibility(window_ms=5.0)
    assert set(mono_db_5ms.keys()) == set(fx.VALID_CHAINS)
    for cid, db in mono_db_5ms.items():
        assert db >= -3.0, f"{cid} mono-fold 5 ms attack cancellation: {db:+.3f} dB"

    mono_db_150ms = fx.verify_mono_attack_compatibility(window_ms=150.0)
    assert set(mono_db_150ms.keys()) == set(fx.VALID_CHAINS)
    for cid, db in mono_db_150ms.items():
        assert db >= -3.0, f"{cid} mono-fold 150 ms post-return cancellation: {db:+.3f} dB"

    lpf = fx.verify_ir_lpf_damping()
    for key, hf_pct in lpf.items():
        assert hf_pct < 2.0, f"{key} unfiltered HF energy: {hf_pct:.3f}%"


@pytest.mark.parametrize("chain_id", fx.VALID_CHAINS)
def test_apply_chain_outputs_finite_same_length_and_deterministic(chain_id):
    dry = _make_piano_burst(1.2, sr=fx.SR_WORK)
    out_a, params_a = fx.apply_chain(dry, chain_id, seed=1234)
    out_b, params_b = fx.apply_chain(dry, chain_id, seed=1234)

    assert out_a.shape == dry.shape
    assert out_a.dtype == np.float32
    assert bool(np.all(np.isfinite(out_a)))
    assert float(np.max(np.abs(out_a))) <= 0.941
    np.testing.assert_allclose(out_a, out_b, rtol=0.0, atol=1e-6)
    assert params_a == params_b


def test_apply_chain_validation_errors():
    dry = _make_piano_burst(0.5)
    with pytest.raises(ValueError, match="Unknown chain_id"):
        fx.apply_chain(dry, "nonexistent/v1.0", seed=1)
    with pytest.raises(ValueError, match="Expected non-empty stereo"):
        fx.apply_chain(np.zeros((1, 100), dtype=np.float32), fx.VALID_CHAINS[0], seed=1)
    with pytest.raises(ValueError, match="only valid for"):
        fx.apply_chain(dry, "upright_thin_room/v1.1", seed=1, style="bright_mono")
    with pytest.raises(ValueError, match="Unknown pop_stage_bus style"):
        fx.apply_chain(dry, "pop_stage_bus/v1.1", seed=1, style="invalid_style")


def test_compressor_sample_count_boundaries_and_error_handling(monkeypatch):
    dry = _make_piano_burst(0.25)
    n = dry.shape[1]

    # Exact +16 and -16 sample deltas are accepted and aligned to exact input length
    for delta in (-16, 16):
        def _fake_within(*args, _d=delta, **kwargs):
            arr = np.full((n + _d, 2), 0.1, dtype=np.float32)
            return subprocess.CompletedProcess(args[0], 0, stdout=arr.tobytes(), stderr=b"")

        monkeypatch.setattr(fx.subprocess, "run", _fake_within)
        out = fx.apply_linked_rms_compressor(
            dry, ratio=3.0, threshold_db=-24.0, attack_ms=10.0, release_ms=100.0
        )
        assert out.shape == (2, n)

    # +/-17 exceeds max_sample_delta=16 -> RuntimeError
    for delta in (-17, 17):
        def _fake_over(*args, _d=delta, **kwargs):
            arr = np.zeros((n + _d, 2), dtype=np.float32)
            return subprocess.CompletedProcess(args[0], 0, stdout=arr.tobytes(), stderr=b"")

        monkeypatch.setattr(fx.subprocess, "run", _fake_over)
        with pytest.raises(RuntimeError, match="sample-count mismatch"):
            fx.apply_linked_rms_compressor(
                dry, ratio=3.0, threshold_db=-24.0, attack_ms=10.0, release_ms=100.0
            )

    # Non-stereo-aligned byte stream -> RuntimeError
    def _fake_malformed(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 0, stdout=b"\x00\x01\x02", stderr=b"")

    monkeypatch.setattr(fx.subprocess, "run", _fake_malformed)
    with pytest.raises(RuntimeError, match="non-stereo-aligned"):
        fx.apply_linked_rms_compressor(
            dry, ratio=3.0, threshold_db=-24.0, attack_ms=10.0, release_ms=100.0
        )

    # Non-zero FFmpeg exit surfaces stderr in RuntimeError
    def _fake_fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0], stderr=b"mock ffmpeg error detail")

    monkeypatch.setattr(fx.subprocess, "run", _fake_fail)
    with pytest.raises(RuntimeError, match="mock ffmpeg error detail"):
        fx.apply_linked_rms_compressor(
            dry, ratio=3.0, threshold_db=-24.0, attack_ms=10.0, release_ms=100.0
        )


def test_resample_before_trim_eliminates_crop_boundary_transients():
    """Energy crossing both crop boundaries must match continuous 16 kHz sine without edge artifacts."""
    lead_in = 0.5
    orig_dur = 1.0
    post_roll = 0.5
    n_48k = int(round((lead_in + orig_dur + post_roll) * fx.SR_WORK))
    t48 = np.arange(n_48k, dtype=np.float64) / fx.SR_WORK
    # Continuous 1 kHz cosine spanning lead-in, content, and post-roll (non-zero right at crop edges!)
    sig_48k = 0.5 * np.cos(2.0 * np.pi * 1000.0 * t48)
    buf = np.stack([sig_48k, sig_48k], axis=0)

    # Exact continuous 16 kHz reference over [lead_in, lead_in + orig_dur)
    n_16k = int(round(orig_dur * fx.SR_OUT))
    t16 = lead_in + np.arange(n_16k, dtype=np.float64) / fx.SR_OUT
    ref_16k = 0.5 * np.cos(2.0 * np.pi * 1000.0 * t16)

    resampled_first = fx.resample_and_trim_to_16k(buf, lead_in, orig_dur)
    assert resampled_first.shape == (2, n_16k)
    # Boundary error at first/last 16 samples must stay tiny (well below trim-before-resample error)
    s0 = int(round(lead_in * fx.SR_WORK))
    s1 = s0 + int(round(orig_dur * fx.SR_WORK))
    trimmed_first = fx.resample_48k_to_16k(buf[:, s0:s1])

    edge_err_resample_first = float(
        max(
            np.max(np.abs(resampled_first[0, :16] - ref_16k[:16])),
            np.max(np.abs(resampled_first[0, -16:] - ref_16k[-16:])),
        )
    )
    edge_err_trim_first = float(
        max(
            np.max(np.abs(trimmed_first[0, :16] - ref_16k[:16])),
            np.max(np.abs(trimmed_first[0, -16:] - ref_16k[-16:])),
        )
    )
    assert edge_err_resample_first < 1e-3
    assert edge_err_trim_first > edge_err_resample_first * 50.0


def test_finalize_16k_clears_silence_gate():
    burst = _make_piano_burst(1.0, sr=fx.SR_OUT, scale=0.004)
    final, out_gain, metrics = fx.finalize_16k_audio(burst)
    assert final.shape == burst.shape
    assert final.dtype == np.float32
    assert out_gain > 1.0
    assert metrics["peak"] > pool.QUIET_PEAK_THRESHOLD
    assert metrics["peak"] <= 0.941


def test_csv_to_midi_zero_overlaps_2ms_floor_and_absolute_timings(tmp_path):
    note_csv = tmp_path / "performance.csv"
    pedal_csv = tmp_path / pool.PEDAL_CSV_NAME

    with note_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["time", "duration", "key", "velocity"])
        w.writeheader()
        # Overlapping same-key notes + identical-timestamp duplicate on key 60
        w.writerow({"time": 0.100, "duration": 0.500, "key": 60, "velocity": 0.6})
        w.writerow({"time": 0.100, "duration": 0.300, "key": 60, "velocity": 0.8})  # duplicate onset
        w.writerow({"time": 0.250, "duration": 0.100, "key": 60, "velocity": 0.7})  # overlaps prev
        # Isolated 0.5 ms note on key 64 -> must be clamped up to exact 2 ms floor (48 ticks)
        w.writerow({"time": 0.400, "duration": 0.0005, "key": 64, "velocity": 0.9})

    with pedal_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["time", "duration", "value"])
        w.writeheader()
        w.writerow({"time": 0.100, "duration": 0.300, "value": 1.0})
        w.writerow({"time": 0.500, "duration": 0.200, "value": 1.0})

    dst_mid = tmp_path / "out.mid"
    lead_in = 1.0
    stats = pool.csv_to_midi(note_csv, pedal_csv, dst_mid, lead_in_sec=lead_in)
    assert stats["overlaps_remaining"] == 0
    assert stats["duplicates_merged"] == 1
    assert stats["overlaps_clipped"] == 1
    assert stats["total_notes"] == 3  # 4 rows minus 1 merged duplicate

    mf = mido.MidiFile(str(dst_mid))
    assert mf.ticks_per_beat == pool.TICKS_PER_BEAT

    abs_tick = 0
    active: dict[int, int] = {}
    notes_seen: list[tuple[int, int, int]] = []  # (key, on_tick, off_tick)
    cc64_seen: list[tuple[int, int]] = []  # (tick, value)
    for msg in mf.tracks[0]:
        abs_tick += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            assert msg.note not in active, f"Overlap detected on key {msg.note}"
            active[msg.note] = abs_tick
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            on_tk = active.pop(msg.note)
            notes_seen.append((msg.note, on_tk, abs_tick))
        elif msg.type == "control_change" and msg.control == 64:
            cc64_seen.append((abs_tick, msg.value))

    assert len(active) == 0
    # Verify isolated key 64 received exact 2 ms floor (48 ticks @ 24,000 ticks/sec) at t=1.400 s
    k64 = [n for n in notes_seen if n[0] == 64]
    assert len(k64) == 1
    assert k64[0][1] == int(round((lead_in + 0.400) * pool.TICKS_PER_SEC))
    assert k64[0][2] - k64[0][1] == int(round(0.002 * pool.TICKS_PER_SEC))

    # Verify clipped key 60 note ends 2 ms before the 0.250 s re-strike
    k60 = sorted([n for n in notes_seen if n[0] == 60], key=lambda x: x[1])
    assert len(k60) == 2
    assert k60[0][1] == int(round((lead_in + 0.100) * pool.TICKS_PER_SEC))
    assert k60[1][1] == int(round((lead_in + 0.250) * pool.TICKS_PER_SEC))
    assert k60[0][2] == k60[1][1] - int(round(0.002 * pool.TICKS_PER_SEC))

    # Verify CC64 pedal down/up timings
    assert cc64_seen == [
        (int(round((lead_in + 0.100) * pool.TICKS_PER_SEC)), 127),
        (int(round((lead_in + 0.400) * pool.TICKS_PER_SEC)), 0),
        (int(round((lead_in + 0.500) * pool.TICKS_PER_SEC)), 127),
        (int(round((lead_in + 0.700) * pool.TICKS_PER_SEC)), 0),
    ]


def test_assign_wet_chains_stratified_and_pop_stage_2x2_balanced():
    rels = [Path(f"preset_a/clip_{i:03d}") for i in range(50)] + [
        Path(f"preset_b/clip_{i:03d}") for i in range(50)
    ]
    a1 = pool.assign_wet_chains(rels, wet_fraction=0.40, chains=fx.VALID_CHAINS, seed=7)
    a2 = pool.assign_wet_chains(rels, wet_fraction=0.40, chains=fx.VALID_CHAINS, seed=7)
    assert a1 == a2
    assert len(a1) == 40
    assert sum(1 for k in a1 if k.startswith("preset_a/")) == 20
    assert sum(1 for k in a1 if k.startswith("preset_b/")) == 20

    for prefix in ("preset_a/", "preset_b/"):
        styles = [
            st
            for k, (cid, st, _sd) in a1.items()
            if k.startswith(prefix) and cid == "pop_stage_bus/v1.1"
        ]
        if styles:
            assert abs(styles.count("bright_mono") - styles.count("squeeze")) <= 1


def _write_clip(clip_dir: Path, audio_16k: np.ndarray, *, with_pedal: bool = True) -> None:
    clip_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(clip_dir / "performance.flac"), audio_16k.T, fx.SR_OUT, subtype="PCM_24")
    with (clip_dir / "performance.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["time", "duration", "key", "velocity"])
        w.writeheader()
        w.writerow({"time": 0.1, "duration": 0.4, "key": 60, "velocity": 0.7})
    if with_pedal:
        with (clip_dir / pool.PEDAL_CSV_NAME).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["time", "duration", "value"])
            w.writeheader()
            w.writerow({"time": 0.1, "duration": 0.5, "value": 1.0})


def test_build_fx_pool_loader_compat_cache_invalidation_and_pedal_sidecar(tmp_path):
    src = tmp_path / "src_pool"
    dst = tmp_path / "dst_pool"

    for i in range(5):
        scale = 0.004 if i == 0 else 0.30
        audio = _make_piano_burst(1.0, sr=fx.SR_OUT, scale=scale, f0=261.63).astype(np.float32)
        _write_clip(src / "default" / f"clip_{i:02d}", audio, with_pedal=True)

    manifest1 = pool.build_fx_pool(
        src,
        dst,
        wet_fraction=0.40,
        chains=("upright_thin_room/v1.1", "pop_stage_bus/v1.1"),
        seed=99,
        workers=1,
    )
    assert manifest1["total_clips"] == 5
    assert manifest1["wet_clips"] == 2
    assert manifest1["quiet_clips_le_0_05"] == 0
    assert (dst / "fx_pool_manifest.json").exists()

    # Canonical performance.pedal.csv must be preserved on every clip AND accepted by training loader
    for i in range(5):
        assert (dst / "default" / f"clip_{i:02d}" / pool.PEDAL_CSV_NAME).exists()
    loader_samples = AudioToMidiDatasetLoader.load_sample_names(dst)
    assert len(loader_samples) == 5

    # Re-running with identical inputs hits provenance cache
    manifest2 = pool.build_fx_pool(
        src,
        dst,
        wet_fraction=0.40,
        chains=("upright_thin_room/v1.1", "pop_stage_bus/v1.1"),
        seed=99,
        workers=1,
    )
    assert manifest2["kind_counts"].get("wet_cached", 0) == 2
    assert manifest2["kind_counts"].get("wet_rendered", 0) == 0

    # Replacing a wet source clip's audio with a different tone of IDENTICAL length MUST invalidate cache
    wet_rels = sorted(
        pool.assign_wet_chains(
            pool.discover_clips(src),
            wet_fraction=0.40,
            chains=("upright_thin_room/v1.1", "pop_stage_bus/v1.1"),
            seed=99,
        ).keys()
    )
    target_rel = wet_rels[0]
    old_bytes = (dst / target_rel / "performance.flac").read_bytes()
    alt_audio = _make_piano_burst(1.0, sr=fx.SR_OUT, scale=0.30, f0=440.0).astype(np.float32)
    sf.write(str(src / target_rel / "performance.flac"), alt_audio.T, fx.SR_OUT, subtype="PCM_24")

    manifest3 = pool.build_fx_pool(
        src,
        dst,
        wet_fraction=0.40,
        chains=("upright_thin_room/v1.1", "pop_stage_bus/v1.1"),
        seed=99,
        workers=1,
    )
    assert manifest3["kind_counts"].get("wet_rendered", 0) == 1
    assert manifest3["kind_counts"].get("wet_cached", 0) == 1
    assert (dst / target_rel / "performance.flac").read_bytes() != old_bytes


def test_build_fx_pool_rejects_symlinked_output_ancestor_without_mutating_source(tmp_path):
    src = tmp_path / "src_pool"
    dst = tmp_path / "dst_pool"
    audio = _make_piano_burst(1.0, sr=fx.SR_OUT, scale=0.30).astype(np.float32)
    _write_clip(src / "default" / "clip_00", audio, with_pedal=True)

    dst.mkdir()
    os.symlink(src / "default", dst / "default")

    with pytest.raises(ValueError, match="symlinked output ancestor"):
        pool.build_fx_pool(src, dst, wet_fraction=0.0, seed=1, workers=1)

    # Source clip must remain completely intact
    assert (src / "default" / "clip_00" / "performance.flac").exists()
    assert (src / "default" / "clip_00" / "performance.csv").exists()


def test_build_fx_pool_rejects_pure_silent_clip(tmp_path):
    src = tmp_path / "src_pool"
    dst = tmp_path / "dst_pool"
    silent = np.zeros((2, fx.SR_OUT), dtype=np.float32)
    _write_clip(src / "default" / "clip_00", silent, with_pedal=False)

    with pytest.raises(ValueError, match="below quiet threshold"):
        pool.build_fx_pool(src, dst, wet_fraction=0.0, seed=1, workers=1)
    assert not (dst / "fx_pool_manifest.json").exists()


def test_build_fx_pool_rejects_source_clip_symlinked_into_output(tmp_path):
    src = tmp_path / "src_pool"
    dst = tmp_path / "dst_pool"
    src.mkdir()
    audio = _make_piano_burst(1.0, sr=fx.SR_OUT, scale=0.30).astype(np.float32)
    _write_clip(dst / "default" / "clip_00", audio, with_pedal=True)
    (src / "default").mkdir(parents=True)
    os.symlink(dst / "default" / "clip_00", src / "default" / "clip_00")

    with pytest.raises(ValueError, match="overlaps output_dir"):
        pool.build_fx_pool(src, dst, wet_fraction=0.0, seed=1, workers=1)

    assert not (dst / "default" / "clip_00").is_symlink()
    assert (dst / "default" / "clip_00" / "performance.flac").exists()
    assert (dst / "default" / "clip_00" / "performance.csv").exists()


def test_build_fx_pool_interrupted_publish_preserves_prior_clip_unit(tmp_path, monkeypatch):
    src = tmp_path / "src_pool"
    dst = tmp_path / "dst_pool"
    audio1 = _make_piano_burst(1.0, sr=fx.SR_OUT, scale=0.30, f0=261.63).astype(np.float32)
    _write_clip(src / "default" / "clip_00", audio1, with_pedal=True)

    pool.build_fx_pool(src, dst, wet_fraction=1.0, chains=("upright_thin_room/v1.1",), seed=5, workers=1)
    out_dir = dst / "default" / "clip_00"
    prior_flac = (out_dir / "performance.flac").read_bytes()
    prior_csv = (out_dir / "performance.csv").read_text(encoding="utf-8")

    # Mutate source clip and force label copy to fail during staging
    audio2 = _make_piano_burst(1.0, sr=fx.SR_OUT, scale=0.30, f0=523.25).astype(np.float32)
    _write_clip(src / "default" / "clip_00", audio2, with_pedal=True)
    (src / "default" / "clip_00" / "performance.csv").write_text(
        "time,duration,key,velocity\n0.1,0.4,72,0.8\n", encoding="utf-8"
    )
    monkeypatch.setattr(pool, "_atomic_copy_file", lambda *a, **kw: (_ for _ in ()).throw(OSError("boom")))

    with pytest.raises(OSError, match="boom"):
        pool.build_fx_pool(src, dst, wet_fraction=1.0, chains=("upright_thin_room/v1.1",), seed=5, workers=1)

    # Prior clip audio & labels must remain completely matched and intact; no leftover .stage_* dirs
    assert (out_dir / "performance.flac").read_bytes() == prior_flac
    assert (out_dir / "performance.csv").read_text(encoding="utf-8") == prior_csv
    assert not list((dst / "default").glob(".stage_*"))
    assert not (dst / "fx_pool_manifest.json").exists()


def test_build_fx_pool_prunes_stale_removed_clips_on_rebuild(tmp_path):
    src = tmp_path / "src_pool"
    dst = tmp_path / "dst_pool"
    audio = _make_piano_burst(1.0, sr=fx.SR_OUT, scale=0.30).astype(np.float32)
    _write_clip(src / "default" / "clip_00", audio, with_pedal=True)
    _write_clip(src / "default" / "clip_01", audio, with_pedal=True)

    m1 = pool.build_fx_pool(src, dst, wet_fraction=1.0, chains=("upright_thin_room/v1.1",), seed=1, workers=1)
    assert m1["total_clips"] == 2
    assert len(AudioToMidiDatasetLoader.load_sample_names(dst)) == 2

    # Remove clip_01 from source and rebuild into same output
    import shutil
    shutil.rmtree(src / "default" / "clip_01")

    m2 = pool.build_fx_pool(src, dst, wet_fraction=1.0, chains=("upright_thin_room/v1.1",), seed=1, workers=1)
    assert m2["total_clips"] == 1
    assert m2["stale_clips_removed"] == 1
    assert not (dst / "default" / "clip_01").exists()
    assert AudioToMidiDatasetLoader.load_sample_names(dst) == ["default/clip_00/performance"]


def test_build_fx_pool_rejects_source_file_symlinked_inside_output(tmp_path):
    src = tmp_path / "src_pool"
    dst = tmp_path / "dst_pool"
    audio = _make_piano_burst(1.0, sr=fx.SR_OUT, scale=0.30).astype(np.float32)
    _write_clip(dst / "old", audio, with_pedal=False)
    (src / "current").mkdir(parents=True)
    for fname in ("performance.flac", "performance.csv"):
        os.symlink(dst / "old" / fname, src / "current" / fname)

    with pytest.raises(ValueError, match="lies inside output_dir"):
        pool.build_fx_pool(src, dst, wet_fraction=0.0, seed=1, workers=1)
    assert (dst / "old" / "performance.flac").exists()


def test_build_fx_pool_pruning_preserves_child_clip_when_parent_was_old_clip(tmp_path):
    src = tmp_path / "src_pool"
    dst = tmp_path / "dst_pool"
    audio = _make_piano_burst(1.0, sr=fx.SR_OUT, scale=0.30).astype(np.float32)
    _write_clip(dst / "group", audio, with_pedal=False)
    _write_clip(src / "group" / "clip", audio, with_pedal=False)

    manifest = pool.build_fx_pool(src, dst, wet_fraction=0.0, seed=1, workers=1)
    assert manifest["total_clips"] == 1
    assert (dst / "group" / "clip" / "performance.flac").exists()
    assert not (dst / "group" / "performance.flac").exists()
    assert AudioToMidiDatasetLoader.load_sample_names(dst) == ["group/clip/performance"]


def test_publish_clip_atomically_rolls_back_symlink_on_install_failure(tmp_path, monkeypatch):
    src = tmp_path / "src_clip"
    dst = tmp_path / "dst_clip"
    audio = _make_piano_burst(1.0, sr=fx.SR_OUT, scale=0.30).astype(np.float32)
    _write_clip(src, audio, with_pedal=False)
    os.symlink(src, dst)

    real_replace = pool.os.replace

    def _fail_install(old, new):
        if Path(new) == dst and Path(old).name.startswith(".stage_"):
            raise OSError("install failed")
        return real_replace(old, new)

    monkeypatch.setattr(pool.os, "replace", _fail_install)
    with pytest.raises(OSError, match="install failed"):
        pool._publish_clip_atomically(src, dst, audio, {"ok": True})

    assert dst.is_symlink()
    assert dst.resolve() == src.resolve()


def test_cli_argument_validation():
    with pytest.raises(SystemExit):
        fx.main(["--input", "a.wav", "--output", "b.flac", "--chain", fx.VALID_CHAINS[0], "--lead-in", "-0.5"])
    with pytest.raises(SystemExit):
        pool.main(["--source-dir", "a", "--output-dir", "b", "--chains", ""])
    with pytest.raises(SystemExit):
        pool.main(["--source-dir", "a", "--output-dir", "b", "--wet-fraction", "1.5"])
    with pytest.raises(SystemExit):
        pool.main(["--source-dir", "a", "--output-dir", "b", "--chains", "v2_default", "--chain-weights", "bad_key=1"])


def test_registry_constants_and_v8_default_weights():
    assert len(fx.LEGACY_V11_CHAINS) == 5
    assert set(fx.LEGACY_V10_CHAINS) == {"studio_comp_agc/v1.0", "subtle_sustain_damp/v1.0"}
    assert len(fx.V2_CHAINS) == 5
    assert fx.VALID_CHAINS == fx.LEGACY_V11_CHAINS + fx.LEGACY_V10_CHAINS + fx.V2_CHAINS
    assert "clean_dry" not in fx.VALID_CHAINS
    assert sum(fx.DEFAULT_POOL_V8_WEIGHTS.values()) == 100
    assert fx.DEFAULT_POOL_V8_WEIGHTS["clean_dry"] == 58
    assert fx.DEFAULT_POOL_V8_WEIGHTS["amp_cab_overdrive/v2.0"] == 18
    assert abs(fx.V2_DEFAULT_WET_FRACTION - 0.42) < 1e-12
    assert set(fx.V2_DEFAULT_CHAINS) == set(fx.V2_CHAINS) | set(fx.LEGACY_V10_CHAINS)
    # Pool v8.1 weights: clean_dry 67 (+9), amp_cab_overdrive/v2.0 9 (-9), all other chains identical to v8
    assert sum(fx.DEFAULT_POOL_V8_1_WEIGHTS.values()) == 100
    assert set(fx.DEFAULT_POOL_V8_1_WEIGHTS.keys()) == set(fx.DEFAULT_POOL_V8_WEIGHTS.keys())
    assert fx.DEFAULT_POOL_V8_1_WEIGHTS["clean_dry"] == 67
    assert fx.DEFAULT_POOL_V8_1_WEIGHTS["amp_cab_overdrive/v2.0"] == 9
    for cid, weight in fx.DEFAULT_POOL_V8_WEIGHTS.items():
        if cid not in ("clean_dry", "amp_cab_overdrive/v2.0"):
            assert fx.DEFAULT_POOL_V8_1_WEIGHTS[cid] == weight
    # Historical `all5` CLI preset must remain pinned strictly to the 5 legacy v1.1 chains
    tag, parsed_all5 = pool._parse_chains_arg("all5")
    assert tag == "all5"
    assert parsed_all5 == fx.LEGACY_V11_CHAINS


def test_peak_release_envelope_matches_scalar_recurrence():
    rng = np.random.default_rng(2026)
    p = np.abs(rng.standard_normal(12_000)) * (rng.random(12_000) < 0.05)
    p[500] = 1.5
    p[4095] = 0.9
    p[4096] = 0.2
    for rel_ms in (2.0, 25.0, 44.0, 2300.0):
        vec = fx.peak_release_envelope(p, rel_ms, sr=fx.SR_WORK)
        a = np.exp(-1000.0 / (fx.SR_WORK * rel_ms))
        ref = np.empty_like(p)
        prev = 0.0
        for i, val in enumerate(p):
            prev = val if val > a * prev else a * prev
            ref[i] = prev
        np.testing.assert_allclose(vec, ref, rtol=0.0, atol=1e-12)


def test_attack_detector_fails_explicitly_on_silent_or_buried_signal():
    silent = np.zeros(4000, dtype=np.float64)
    with pytest.raises(AssertionError, match="unobservable attack"):
        fx._detect_attack_onset_index(silent, 1000, label="test", chain_id="x", channel="mid")

    rng = np.random.default_rng(7)
    noise_only = 0.2 * rng.standard_normal(4000)
    with pytest.raises(AssertionError, match="not distinguishable"):
        fx._detect_attack_onset_index(noise_only, 1000, label="test", chain_id="x", channel="mid")


@pytest.mark.parametrize("chain_id", fx.VALID_CHAINS)
def test_multiseed_multiphase_alignment_and_finalized_16k_contract(chain_id):
    lim48, lim16 = fx.impulse_alignment_limits(chain_id)
    for idx, sd in enumerate((11, 29, 73, 137, 251)):
        phase = idx % 3
        imp = fx.measure_impulse_shifts_for_chain(
            chain_id, seed=sd, nominal=False, phase_offset_48k=phase, asymmetric=(idx % 2 == 1)
        )
        assert abs(imp["worst_48k"]) <= lim48 and abs(imp["worst_48k"]) <= 47, (
            f"{chain_id} seed={sd} phase={phase} 48k impulse={imp['shifts_48k']}"
        )
        assert abs(imp["worst_16k"]) <= lim16 and abs(imp["worst_16k"]) <= 15, (
            f"{chain_id} seed={sd} phase={phase} 16k impulse={imp['shifts_16k']}"
        )

        atk = fx.measure_real_attack_shifts_for_chain(
            chain_id, seed=sd, nominal=False, phase_offset_48k=phase
        )
        for pos, ch_map in atk.items():
            for ch, delta in ch_map.items():
                assert abs(delta) <= 2 and abs(delta) <= 15, (
                    f"{chain_id} seed={sd} phase={phase} {pos}/{ch} attack shift={delta}"
                )

    # Verify finalized 16 kHz active RMS (-23 dBFS +/- 0.1 dB when unclipped) and peak ceiling
    lead_in, orig_dur, post_roll = 1.0, 2.0, 1.0
    n_48k = int(round((lead_in + orig_dur + post_roll) * fx.SR_WORK))
    burst = _make_piano_burst(orig_dur, sr=fx.SR_WORK, scale=0.25)
    dry_48k = np.zeros((2, n_48k), dtype=np.float64)
    s0 = int(round(lead_in * fx.SR_WORK))
    dry_48k[:, s0 : s0 + burst.shape[1]] = burst
    out_48k, params = fx.apply_chain(dry_48k, chain_id, seed=909, content_slice=(s0, s0 + burst.shape[1]))
    assert params["implementation_revision"] == fx.IMPLEMENTATION_REVISION
    out_16k = fx.resample_and_trim_to_16k(out_48k, lead_in, orig_dur)
    final_16k, _gain, metrics = fx.finalize_16k_audio(out_16k)
    assert final_16k.shape == (2, int(round(orig_dur * fx.SR_OUT)))
    assert bool(np.all(np.isfinite(final_16k)))
    assert pool.QUIET_PEAK_THRESHOLD < metrics["peak"] <= 0.94 + 1e-5
    if metrics["peak"] < 0.9399:
        rms_db = 20.0 * np.log10(max(metrics["active_rms_stereo"], 1e-12))
        assert abs(rms_db - (-23.0)) <= 0.1, f"{chain_id} active RMS {rms_db:.3f} dBFS"


def test_reconstructed_v10_studio_comp_agc_and_subtle_sustain_damp():
    sr = fx.SR_WORK
    n_dr = int(2.0 * sr)
    t_dr = np.arange(n_dr, dtype=np.float64) / sr
    env_loud = np.where((t_dr >= 0.1) & (t_dr < 0.9), np.minimum(1.0, (t_dr - 0.1) / 0.01) * np.exp(-(t_dr - 0.1) / 0.6), 0.0)
    env_soft = np.where((t_dr >= 1.1) & (t_dr < 1.9), np.minimum(1.0, (t_dr - 1.1) / 0.01) * np.exp(-(t_dr - 1.1) / 0.6), 0.0)
    tone_dr = np.sin(2.0 * np.pi * 261.63 * t_dr) + 0.5 * np.sin(2.0 * np.pi * 523.25 * t_dr)
    sig_dr = 0.40 * env_loud * tone_dr + 0.10 * env_soft * tone_dr
    dry = np.stack([sig_dr, sig_dr * 0.95], axis=0)

    def _loud_vs_soft_db(x: np.ndarray) -> float:
        r1 = float(np.sqrt(np.mean(x[:, int(0.2 * sr) : int(0.8 * sr)] ** 2)))
        r2 = float(np.sqrt(np.mean(x[:, int(1.2 * sr) : int(1.8 * sr)] ** 2)))
        return 20.0 * np.log10((r1 + 1e-12) / (r2 + 1e-12))

    dry_dr_db = _loud_vs_soft_db(dry)
    # 1. studio_comp_agc/v1.0: exact 7 provenance parameter keys + strong AGC leveling + peak limit
    comp_out, comp_params = fx.apply_chain(dry, "studio_comp_agc/v1.0", seed=17)
    for k in ("attack_ms", "release_ms", "thresh_db", "ratio", "makeup_db", "shelf_db", "limiter_ceil"):
        assert k in comp_params
    assert float(np.max(np.abs(comp_out))) <= comp_params["limiter_ceil"] + 1e-3
    assert _loud_vs_soft_db(comp_out) < dry_dr_db - 4.0

    # 2. subtle_sustain_damp/v1.0: exact 4 parameter keys + tail damping + loud-to-soft restrike
    n = int(2.0 * fx.SR_WORK)
    t = np.arange(n, dtype=np.float64) / fx.SR_WORK
    # Loud note at t=0.1s (amp 0.4), quiet restrike at t=0.6s (amp 0.08) while slow env still high
    s1 = np.where(t >= 0.1, 0.40 * np.exp(-(t - 0.1) / 0.50) * np.sin(2 * np.pi * 261.63 * t), 0.0)
    s2 = np.where(t >= 0.6, 0.08 * np.exp(-(t - 0.6) / 0.25) * np.sin(2 * np.pi * 523.25 * t), 0.0)
    fixture = np.stack([s1 + s2, (s1 + s2) * 0.95], axis=0)
    damp_out, damp_params = fx.apply_chain(fixture, "subtle_sustain_damp/v1.0", seed=23, nominal=True)
    for k in ("fast_rel_ms", "slow_rel_ms", "exponent", "floor_db"):
        assert k in damp_params
    fixture_cal, _ = fx.normalize_to_active_dbfs(fixture, -23.0, sr=fx.SR_WORK)
    # Initial loud attack peak preserved near unity; tail at t=0.5s attenuated below calibrated dry
    i_atk = int(0.102 * fx.SR_WORK)
    i_tail0, i_tail1 = int(0.45 * fx.SR_WORK), int(0.55 * fx.SR_WORK)
    atk_ratio = float(np.max(np.abs(damp_out[:, i_atk - 200 : i_atk + 200]))) / float(
        np.max(np.abs(fixture_cal[:, i_atk - 200 : i_atk + 200]))
    )
    tail_ratio = float(np.sqrt(np.mean(damp_out[:, i_tail0:i_tail1] ** 2))) / float(
        np.sqrt(np.mean(fixture_cal[:, i_tail0:i_tail1] ** 2))
    )
    assert 0.92 <= atk_ratio <= 1.05
    assert tail_ratio < 0.80
    # Loud-to-soft restrike at t=0.6s remains finite and non-silent (attenuated by slow env, above floor)
    i_re0, i_re1 = int(0.60 * fx.SR_WORK), int(0.65 * fx.SR_WORK)
    re_ratio = float(np.sqrt(np.mean(damp_out[:, i_re0:i_re1] ** 2))) / float(
        np.sqrt(np.mean(fixture_cal[:, i_re0:i_re1] ** 2))
    )
    assert 10.0 ** (damp_params["floor_db"] / 20.0) - 0.05 <= re_ratio <= 0.98


def test_v2_chains_acoustic_thd_wetness_and_distinctness():
    # Pure sine + piano burst fixtures to verify THD, cab rolloff, chorus width, plate tail, silence guard
    sr = fx.SR_WORK
    dur = 2.0
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    sine = 0.20 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo_sine = np.stack([sine, sine], axis=0)

    def _thd_ratio(sig_1d: np.ndarray, f0: float = 440.0) -> float:
        seg = sig_1d[sr // 4 : (3 * sr) // 4] * np.hanning(sr // 2)
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
        p = np.abs(np.fft.rfft(seg)) ** 2
        fund = float(np.sum(p[(freqs >= f0 - 15.0) & (freqs <= f0 + 15.0)])) + 1e-18
        harm = float(np.sum(p[(freqs >= 2 * f0 - 15.0) & (freqs <= 7000.0)]))
        return float(np.sqrt(harm / fund))

    # 1. amp_cab_overdrive/v2.0: ~90% exact 0% bypass, both cab modes exercised, strong THD > v1.1
    bypasses = []
    modes = set()
    opt_flags = {"trem_on": False, "slap_on": False, "room_on": False}
    for sd in range(1, 51):
        _o, p = fx.apply_chain(stereo_sine[:, : sr // 2], "amp_cab_overdrive/v2.0", seed=sd)
        bypasses.append(p["dry_bypass"])
        modes.add(p["cab_mode"])
        for fk in opt_flags:
            opt_flags[fk] = opt_flags[fk] or bool(p[fk])
    zero_bypass_frac = sum(1 for b in bypasses if b == 0.0) / len(bypasses)
    assert zero_bypass_frac >= 0.75, f"Expected ~90% exact 0% bypass, got {zero_bypass_frac:.2f}"
    assert max(bypasses) <= 0.15
    assert modes == set(fx.VALID_AMP_CAB_MODES)
    assert all(opt_flags.values()), f"Expected all optional amp branches active in 50 seeds: {opt_flags}"

    amp_v2, _ = fx.apply_chain(stereo_sine, "amp_cab_overdrive/v2.0", seed=101, nominal=True)
    amp_v1, _ = fx.apply_chain(stereo_sine, "amp_cab_tremolo/v1.1", seed=101, nominal=True)
    thd_v2 = _thd_ratio(amp_v2[0])
    thd_v1 = _thd_ratio(amp_v1[0])
    assert thd_v2 > 0.05 and thd_v2 > thd_v1 * 5.0, f"Expected strong amp THD: v2={thd_v2:.3f}, v1={thd_v1:.3f}"

    # Verify steep speaker cone rolloff above 6 kHz on broadband white-noise burst
    rng_w = np.random.default_rng(12)
    noise = 0.15 * rng_w.standard_normal((2, sr))
    amp_n, _ = fx.apply_chain(noise, "amp_cab_overdrive/v2.0", seed=5, nominal=True)
    f_w, psd_w = fx.signal.welch(amp_n[0], fs=sr, nperseg=4096)
    e_mid = float(np.mean(psd_w[(f_w >= 800.0) & (f_w <= 3000.0)]))
    e_hi = float(np.mean(psd_w[(f_w >= 8000.0) & (f_w <= 16000.0)]))
    assert 10.0 * np.log10((e_hi + 1e-18) / (e_mid + 1e-18)) < -18.0

    # 2. modern_layered_mod/v2.0: mono input gains stereo width from anchored chorus + plate
    dry_mono = _make_piano_burst(1.5, sr=sr, scale=0.25)
    dry_mono[1] = dry_mono[0]
    mod_out, _ = fx.apply_chain(dry_mono, "modern_layered_mod/v2.0", seed=33, nominal=True)
    mod_m = fx.measure_acoustic_metrics(mod_out, sr=sr)
    assert mod_m["side_pct"] > 0.5, f"Expected stereo modulation side energy, got {mod_m['side_pct']:.3f}%"

    # 3. pop_squeeze_comp/v2.0: levels loud-vs-soft dynamic range & boosts presence (>2 kHz)
    t_dr = np.arange(n, dtype=np.float64) / sr
    env_l = np.where((t_dr >= 0.1) & (t_dr < 0.9), np.minimum(1.0, (t_dr - 0.1) / 0.01) * np.exp(-(t_dr - 0.1) / 0.6), 0.0)
    env_s = np.where((t_dr >= 1.1) & (t_dr < 1.9), np.minimum(1.0, (t_dr - 1.1) / 0.01) * np.exp(-(t_dr - 1.1) / 0.6), 0.0)
    tone_p = np.sin(2.0 * np.pi * 261.63 * t_dr) + 0.5 * np.sin(2.0 * np.pi * 523.25 * t_dr) + 0.25 * np.sin(2.0 * np.pi * 2600.0 * t_dr)
    dry_dyn = np.stack([0.40 * env_l * tone_p + 0.10 * env_s * tone_p, (0.40 * env_l * tone_p + 0.10 * env_s * tone_p) * 0.92], axis=0)
    dry_burst = _make_piano_burst(1.5, sr=sr, scale=0.25)
    dry_m = fx.measure_acoustic_metrics(dry_burst, sr=sr)
    pop_dyn, _ = fx.apply_chain(dry_dyn, "pop_squeeze_comp/v2.0", seed=44, nominal=True)
    r_l_dry = float(np.sqrt(np.mean(dry_dyn[:, int(0.2 * sr) : int(0.8 * sr)] ** 2)))
    r_s_dry = float(np.sqrt(np.mean(dry_dyn[:, int(1.2 * sr) : int(1.8 * sr)] ** 2)))
    r_l_pop = float(np.sqrt(np.mean(pop_dyn[:, int(0.2 * sr) : int(0.8 * sr)] ** 2)))
    r_s_pop = float(np.sqrt(np.mean(pop_dyn[:, int(1.2 * sr) : int(1.8 * sr)] ** 2)))
    assert 20.0 * np.log10(r_l_pop / r_s_pop) < 20.0 * np.log10(r_l_dry / r_s_dry) - 4.0
    pop_out, _ = fx.apply_chain(dry_burst, "pop_squeeze_comp/v2.0", seed=44, nominal=True)
    pop_m = fx.measure_acoustic_metrics(pop_out, sr=sr)
    assert pop_m["gt2k_mid_pct"] > dry_m["gt2k_mid_pct"]

    # 4. cinematic_long_plate/v2.0: long tail + second attack over preceding tail stays aligned <= 2 samp
    lead_in, orig_dur, post_roll = 1.0, 3.0, 1.5
    n_cin = int(round((lead_in + orig_dur + post_roll) * sr))
    cin_dry = np.zeros((2, n_cin), dtype=np.float64)
    for t_note, f0 in ((0.20, 261.63), (0.85, 523.25)):
        i0 = int(round((lead_in + t_note) * sr))
        dur_s = int(round(0.35 * sr))
        tt = np.arange(dur_s, dtype=np.float64) / sr
        env = (1.0 - np.exp(-tt / 0.0005)) * np.exp(-tt / 0.10)
        tone = sum((1.0 / (h ** 1.15)) * np.sin(2.0 * np.pi * f0 * h * tt) for h in range(1, 8))
        sig = 0.25 * (env * tone + 0.35 * np.exp(-tt / 0.0025) * np.sin(2.0 * np.pi * 1100.0 * tt))
        cin_dry[0, i0 : i0 + dur_s] += sig
        cin_dry[1, i0 : i0 + dur_s] += sig * 0.92
    c_slice = (int(round(lead_in * sr)), int(round((lead_in + orig_dur) * sr)))
    cin_wet, _ = fx.apply_chain(cin_dry, "cinematic_long_plate/v2.0", seed=55, nominal=True, content_slice=c_slice)
    # Tail energy at t=2.2s (well after both dry notes decayed) must far exceed dry
    t_tail0, t_tail1 = int((lead_in + 2.0) * sr), int((lead_in + 2.5) * sr)
    dry_tail_rms = float(np.sqrt(np.mean(cin_dry[:, t_tail0:t_tail1] ** 2)))
    wet_tail_rms = float(np.sqrt(np.mean(cin_wet[:, t_tail0:t_tail1] ** 2)))
    assert wet_tail_rms > dry_tail_rms * 20.0 + 1e-4
    # Second attack over preceding reverb tail stays aligned within <= 2 samples @ 16 kHz
    cin_dry_16 = fx.finalize_16k_audio(fx.resample_and_trim_to_16k(cin_dry, lead_in, orig_dur))[0]
    cin_wet_16 = fx.finalize_16k_audio(fx.resample_and_trim_to_16k(cin_wet, lead_in, orig_dur))[0]
    exp2 = int(round(0.85 * fx.SR_OUT))
    on_dry2 = fx._detect_attack_onset_index(0.5 * (cin_dry_16[0] + cin_dry_16[1]), exp2, label="note2", chain_id="dry", channel="mid")
    on_wet2 = fx._detect_attack_onset_index(0.5 * (cin_wet_16[0] + cin_wet_16[1]), exp2, label="note2", chain_id="cin", channel="mid")
    assert abs(on_wet2 - on_dry2) <= 2

    # 5. vintage_narrow_upright/v2.0: narrow band + narrow side + strict silence guard
    vin_out, vin_p = fx.apply_chain(dry_burst, "vintage_narrow_upright/v2.0", seed=66, nominal=True)
    vin_m = fx.measure_acoustic_metrics(vin_out, sr=sr)
    assert vin_p["noise_added"] is True
    assert vin_m["side_pct"] < dry_m["side_pct"] * 0.5
    # Pure silent input must NOT have hiss/hum added (so silent sources stay silent!)
    silent = np.zeros((2, sr), dtype=np.float64)
    vin_sil, vin_sil_p = fx.apply_chain(silent, "vintage_narrow_upright/v2.0", seed=66, nominal=False)
    assert vin_sil_p["noise_added"] is False
    assert float(np.max(np.abs(vin_sil))) == 0.0


def test_weighted_controlled_rounding_and_v2_default_pool_build(tmp_path):
    # Test controlled rounding across uneven small & large strata with v8 weights
    rels = (
        [Path(f"small_preset/clip_{i:03d}") for i in range(10)]
        + [Path(f"med_preset/clip_{i:03d}") for i in range(30)]
        + [Path(f"large_preset/clip_{i:03d}") for i in range(60)]
    )
    a1 = pool.assign_wet_chains(
        rels,
        wet_fraction=fx.V2_DEFAULT_WET_FRACTION,
        chains=fx.V2_DEFAULT_CHAINS,
        chain_weights=fx.V2_DEFAULT_WET_WEIGHTS,
        seed=42,
    )
    a2 = pool.assign_wet_chains(
        rels,
        wet_fraction=fx.V2_DEFAULT_WET_FRACTION,
        chains=fx.V2_DEFAULT_CHAINS,
        chain_weights=fx.V2_DEFAULT_WET_WEIGHTS,
        seed=42,
    )
    assert a1 == a2
    assert len(a1) == 42  # exact 42% of 100 clips
    counts = {}
    for cid, _st, _sd in a1.values():
        counts[cid] = counts.get(cid, 0) + 1
    assert counts == {
        "amp_cab_overdrive/v2.0": 18,
        "modern_layered_mod/v2.0": 9,
        "pop_squeeze_comp/v2.0": 3,
        "cinematic_long_plate/v2.0": 4,
        "vintage_narrow_upright/v2.0": 4,
        "studio_comp_agc/v1.0": 2,
        "subtle_sustain_damp/v1.0": 2,
    }
    # Small preset (10 clips -> 4 wet clips) must match exact largest-remainder stratum quota
    small_wet = sum(1 for k in a1 if k.startswith("small_preset/"))
    med_wet = sum(1 for k in a1 if k.startswith("med_preset/"))
    large_wet = sum(1 for k in a1 if k.startswith("large_preset/"))
    assert (small_wet, med_wet, large_wet) == (4, 13, 25)

    # Validate --chain-weights error cases
    with pytest.raises(ValueError, match="must exactly match"):
        pool.parse_chain_weights_arg("amp_cab_overdrive/v2.0=1", fx.V2_CHAINS)
    with pytest.raises(ValueError, match="Duplicate"):
        pool.parse_chain_weights_arg(
            "amp_cab_overdrive/v2.0=1,amp_cab_overdrive/v2.0=2", ("amp_cab_overdrive/v2.0",)
        )
    with pytest.raises(ValueError, match="finite and >= 0"):
        pool.parse_chain_weights_arg("amp_cab_overdrive/v2.0=-1", ("amp_cab_overdrive/v2.0",))
    with pytest.raises(ValueError, match="Sum of chain_weights must be > 0"):
        pool.parse_chain_weights_arg("amp_cab_overdrive/v2.0=0", ("amp_cab_overdrive/v2.0",))

    # End-to-end v2_default build + manifest window counts + implementation_revision cache invalidation
    src = tmp_path / "src_v2"
    dst = tmp_path / "dst_v2"
    audio = _make_piano_burst(5.0, sr=fx.SR_OUT, scale=0.30).astype(np.float32)
    for i in range(10):
        _write_clip(src / "preset_a" / f"clip_{i:02d}", audio, with_pedal=True)

    m1 = pool.build_fx_pool(src, dst, seed=7, workers=1)
    assert m1["builder_version"] == pool.BUILDER_VERSION
    assert m1["fx_implementation_revision"] == fx.IMPLEMENTATION_REVISION
    assert m1["wet_fraction_requested"] == pytest.approx(0.42)
    assert m1["wet_clips"] == 4
    assert m1["total_windows_16k"] == 10
    assert m1["wet_windows_16k"] == 4
    assert sum(m1["chain_windows_16k"].values()) == 4
    assert abs(sum(m1["chain_window_fractions"].values()) - 0.4) < 1e-9

    # Bump fx.IMPLEMENTATION_REVISION -> cache must invalidate and re-render all 4 wet clips
    orig_rev = fx.IMPLEMENTATION_REVISION
    try:
        fx.IMPLEMENTATION_REVISION = "fx_v2.0.1-test"
        m2 = pool.build_fx_pool(src, dst, seed=7, workers=1)
        assert m2["kind_counts"].get("wet_rendered", 0) == 4
        assert m2["kind_counts"].get("wet_cached", 0) == 0
    finally:
        fx.IMPLEMENTATION_REVISION = orig_rev


@pytest.mark.parametrize("chain_id", fx.VALID_CHAINS)
def test_hard_panned_stereo_direct_onset_and_pre_ringing_bounds(chain_id):
    lim48, lim16 = fx.impulse_alignment_limits(chain_id)
    for amp_l, amp_r, dom_ch, quiet_ch in (
        (0.5, 0.005, "L", "R"),
        (0.005, 0.5, "R", "L"),
    ):
        res = fx.measure_impulse_shifts_for_chain(
            chain_id, seed=123, nominal=True, amplitudes=(amp_l, amp_r)
        )
        # Global full-buffer peak stays aligned on dominant channel, mid, and stereo magnitude
        for ch in (dom_ch, "mid", "mag"):
            assert abs(res["shifts_48k"][ch]) <= lim48 and abs(res["shifts_48k"][ch]) <= 47, (
                f"{chain_id} panned ({amp_l}/{amp_r}) global 48k {ch}={res['shifts_48k'][ch]}"
            )
            assert abs(res["shifts_16k"][ch]) <= lim16 and abs(res["shifts_16k"][ch]) <= 15, (
                f"{chain_id} panned ({amp_l}/{amp_r}) global 16k {ch}={res['shifts_16k'][ch]}"
            )
        # Quiet channel's direct-arrival peak stays observable and aligned before wet returns
        assert abs(res["direct_shifts_48k"][quiet_ch]) <= lim48, (
            f"{chain_id} panned ({amp_l}/{amp_r}) direct 48k {quiet_ch}={res['direct_shifts_48k'][quiet_ch]}"
        )
        assert abs(res["direct_shifts_16k"][quiet_ch]) <= lim16, (
            f"{chain_id} panned ({amp_l}/{amp_r}) direct 16k {quiet_ch}={res['direct_shifts_16k'][quiet_ch]}"
        )
        # Pre-onset oversampling ringing stays strictly < -26 dB (< 0.05 of direct peak)
        for ch in (dom_ch, "mid", "mag"):
            assert res["pre_onset_ratio_48k"][ch] < 0.05, (
                f"{chain_id} pre-onset ringing on {ch}: {res['pre_onset_ratio_48k'][ch]:.4f}"
            )


def test_exact_quota_tie_breaking_overflow_safety_and_big_int_controlled_rounding():
    # Exact rational tie-break: remainders are [1/7, 3/7, 3/7] -> index 1 beats index 2
    assert pool._largest_remainder_quotas(2, [1, 3, 10]) == [0, 1, 1]
    # CLI decimal parsing must preserve exact rational precision (0.1, 0.3, 1 == 1, 3, 10)
    c3 = ("amp_cab_overdrive/v2.0", "modern_layered_mod/v2.0", "pop_squeeze_comp/v2.0")
    w_dec = pool.parse_chain_weights_arg(f"{c3[0]}=0.1,{c3[1]}=0.3,{c3[2]}=1", c3)
    assert pool._largest_remainder_quotas(2, [w_dec[c] for c in c3]) == [0, 1, 1]
    # CLI & programmatic large-integer weights above 2^53 preserve exact ordering
    c2 = ("amp_cab_overdrive/v2.0", "modern_layered_mod/v2.0")
    w_int_cli = pool.parse_chain_weights_arg(f"{c2[0]}=9007199254740992,{c2[1]}=9007199254740993", c2)
    assert pool._largest_remainder_quotas(1, [w_int_cli[c] for c in c2]) == [0, 1]
    w_int_prog = pool.validate_chain_weights(c2, {c2[0]: 9007199254740992, c2[1]: 9007199254740993})
    assert pool._largest_remainder_quotas(1, [w_int_prog[c] for c in c2]) == [0, 1]
    # Finite CLI weights beyond float64 max (1e309) parse cleanly via Fraction
    w_huge = pool.parse_chain_weights_arg(f"{c2[0]}=1e309,{c2[1]}=1", c2)
    assert pool._largest_remainder_quotas(1, [w_huge[c] for c in c2]) == [1, 0]
    # Lossless manifest weight round-trip preserves exact tie-breaking for 1 vs 1.0000000000000001
    w_prec = pool.parse_chain_weights_arg(f"{c2[0]}=1,{c2[1]}=1.0000000000000001", c2)
    serialized = {k: pool._serialize_exact_weight(v) for k, v in w_prec.items()}
    replayed = pool.validate_chain_weights(c2, serialized)
    assert pool._largest_remainder_quotas(1, [replayed[c] for c in c2]) == [0, 1]
    # Overflow-safe large float weights
    w_big = pool.validate_chain_weights(
        c2,
        {c2[0]: 1e308, c2[1]: 1e308},
    )
    assert pool._largest_remainder_quotas(10, list(w_big.values())) == [5, 5]
    # Arbitrary-precision integer controlled rounding above float64 exact integer range (2^53)
    big = (1 << 53) + 1
    assert pool._controlled_rounding_matrix([big], [big]) == [[big]]
    # Verify per-cell floor/ceiling bounds on uneven strata
    rows = [4, 13, 25]
    cols = [18, 9, 3, 4, 4, 2, 2]
    mat = pool._controlled_rounding_matrix(rows, cols)
    n = sum(rows)
    assert [sum(r) for r in mat] == rows
    assert [sum(mat[g][j] for g in range(len(rows))) for j in range(len(cols))] == cols
    for g, r in enumerate(rows):
        for j, c in enumerate(cols):
            lo, rem = divmod(r * c, n)
            hi = lo + (1 if rem > 0 else 0)
            assert lo <= mat[g][j] <= hi


def test_vintage_one_lsb_activity_guard_and_content_slice_validation(tmp_path):
    sr = fx.SR_WORK
    one_lsb = np.full((2, sr), 2.0 ** -23, dtype=np.float64)
    out_lsb, p_lsb = fx.apply_chain(one_lsb, "vintage_narrow_upright/v2.0", seed=77, nominal=False)
    assert p_lsb["noise_added"] is False
    assert float(np.max(np.abs(out_lsb))) <= 1e-4

    # Pool builder must refuse to publish a 1-LSB PCM-24 source as an eligible vintage clip
    src = tmp_path / "src_lsb"
    dst = tmp_path / "dst_lsb"
    lsb_16k = np.full((2, 5 * fx.SR_OUT), 2.0 ** -23, dtype=np.float32)
    _write_clip(src / "default" / "clip_00", lsb_16k, with_pedal=False)
    with pytest.raises(ValueError, match="activity floor"):
        pool.build_fx_pool(
            src,
            dst,
            wet_fraction=1.0,
            chains=("vintage_narrow_upright/v2.0",),
            seed=77,
            workers=1,
        )
    assert not (dst / "default" / "clip_00" / "performance.flac").exists()

    # Pool builder must refuse a sub-activity 16 kHz square wave even if 48k upsampling overshoots >1e-4,
    # and must invalidate any stale pre-fix `fx_pool_v2.0` cached provenance instead of reusing it.
    src_sq = tmp_path / "src_sq"
    dst_sq = tmp_path / "dst_sq"
    sq_1d = np.where((np.arange(5 * fx.SR_OUT) // 16) % 2 == 0, 9.5e-5, -9.5e-5).astype(np.float32)
    sq_stereo = np.stack([sq_1d, sq_1d], axis=0)
    _write_clip(src_sq / "default" / "clip_00", sq_stereo, with_pedal=False)
    # Seed a stale pre-fix cache entry with older builder_version="fx_pool_v2.0"
    stale_dir = dst_sq / "default" / "clip_00"
    _write_clip(stale_dir, _make_piano_burst(5.0, sr=fx.SR_OUT, scale=0.30).astype(np.float32), with_pedal=False)
    import json
    (stale_dir / ".provenance.json").write_text(
        json.dumps(
            {
                "builder_version": "fx_pool_v2.0",
                "fx_recipe_version": "v2.0",
                "fx_implementation_revision": fx.IMPLEMENTATION_REVISION,
                "mode": "direct_fx",
                "chain_id": "vintage_narrow_upright/v2.0",
                "style": None,
                "seed": pool.deterministic_clip_seed("vintage_narrow_upright/v2.0:None:default/clip_00", 77),
                "src_rel": "default/clip_00",
                "src_audio_sha256": pool.sha256_file(src_sq / "default" / "clip_00" / "performance.flac"),
                "src_csv_sha256": pool.sha256_file(src_sq / "default" / "clip_00" / "performance.csv"),
                "src_pedal_sha256": None,
                "emu_bin_sha256": None,
                "preset_sha256": None,
                "orig_samples_16k": 5 * fx.SR_OUT,
                "metrics_16k": {"peak": 0.25},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="activity floor"):
        pool.build_fx_pool(
            src_sq,
            dst_sq,
            wet_fraction=1.0,
            chains=("vintage_narrow_upright/v2.0",),
            seed=77,
            workers=1,
        )

    dry = _make_piano_burst(0.5, sr=sr)
    for bad_slice in ((100, 100), (200, 100), (-1, 100), (0, dry.shape[1] + 1)):
        with pytest.raises(ValueError, match="Invalid content_slice"):
            fx.apply_chain(dry, "vintage_narrow_upright/v2.0", seed=1, content_slice=bad_slice)


def test_post_flac_verification_rejects_swapped_channels_and_mono_and_preserves_prior_clip(tmp_path, monkeypatch):
    src = tmp_path / "src_clip"
    dst = tmp_path / "dst_clip"
    audio_orig = _make_piano_burst(1.0, sr=fx.SR_OUT, scale=0.30, f0=261.63).astype(np.float32)
    audio_orig[1] *= 0.5  # distinct L/R channels
    _write_clip(src, audio_orig, with_pedal=False)
    pool._publish_clip_atomically(src, dst, audio_orig, {"ok": "orig"})
    prior_flac = (dst / "performance.flac").read_bytes()

    # Reject non-stereo (1, N) input directly
    mono_buf = audio_orig[:1, :].copy()
    with pytest.raises(ValueError, match="Expected non-empty stereo"):
        pool._publish_clip_atomically(src, dst, mono_buf, {"ok": "mono"})
    assert (dst / "performance.flac").read_bytes() == prior_flac

    real_write = pool._atomic_write_flac

    def _corrupt_swap_channels(path, audio_ch_first, sr):
        swapped = np.stack([audio_ch_first[1], audio_ch_first[0]], axis=0)
        return real_write(path, swapped, sr)

    monkeypatch.setattr(pool, "_atomic_write_flac", _corrupt_swap_channels)
    with pytest.raises(ValueError, match="waveform mismatch"):
        pool._publish_clip_atomically(src, dst, audio_orig, {"ok": "bad"})

    assert (dst / "performance.flac").read_bytes() == prior_flac
