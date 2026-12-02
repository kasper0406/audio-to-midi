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
        assert abs(s48) <= 2, f"{cid} 48k impulse shift {s48}"
        assert abs(s16) <= 1, f"{cid} 16k impulse shift {s16}"

    atk = fx.verify_real_attack_alignment()
    assert set(atk.keys()) == set(fx.VALID_CHAINS)
    for cid, shifts in atk.items():
        for label, delta in shifts.items():
            assert abs(delta) <= 1, f"{cid} {label} attack shift {delta}"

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
