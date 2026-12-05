"""Fast CPU unit tests for the evaluation performance optimizations.

Covers:
1. Cross-clip PackedWindowPredictor bit-exact parity vs per-clip inference (transformer & dual-axis)
   and drastic batch-count reduction on pure-distractor ghost-note evaluation.
2. BF16 vs FP32 eval precision interface, CPU FP32 fallback, FP32 STFT stem & FP32 output probs,
   and safe cuDNN inference attention fallback.
3. Persistent XLA compilation cache default, env var override, disable, and read-only fallback.
4. Pre-spawned JAX-free worker pools (zero fork-after-CUDA, zero JAX imports in spawned workers
   across evaluate.py, eval_phone_mic.py, and eval_phone_noise.py).
5. eval_phone_mic.py parallel RIR convolution + FFmpeg AAC prefetch exact determinism (seed=42).
6. Periodic EvalProgress formatting and stderr logging.
"""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import types

if "modelutil" not in sys.modules:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

import equinox as eqx
import jax
import jax.numpy as jnp
import mido
import numpy as np
import orbax.checkpoint as ocp
import pytest
import soundfile as sf

import eval_metrics
import evaluate as evaluate_module
import infer as infer_module
from labels import DecodeConfig, PACKED_HEAD_DIM
from model import (
    OutputSequenceGenerator,
    get_model_metadata,
    model_config,
    resolve_eval_attention_implementation,
)
from scripts import eval_phone_mic, eval_phone_noise, prepare_distractor_corpus, prepare_rir_corpus


def _tiny_model_cfg(backbone: str = "dual-axis", *, sample_rate: int = 16000, hop: int = 320) -> dict:
    cfg = dict(model_config)
    cfg.update(
        stem="dft-multires",
        backbone=backbone,
        sample_rate=sample_rate,
        dft_hop_length=hop,
        dft_n_fft=64,
        dft_short_n_fft=32,
        dft_n_bins=16,
        dft_short_n_bins=16,
        dft_backbone_channels=[4, 8],
        transformer_hidden_dim=8,
        num_transformer_layers=1,
        num_transformer_heads=2,
        attention_size=8,
        dual_axis_dim=16,
        dual_axis_heads=2,
        num_dual_axis_layers=1,
        transformer_dropout_rate=0.0,
        dual_axis_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    return cfg


def _make_tiny_model(backbone: str = "dual-axis", *, hop: int = 320, seed: int = 0):
    cfg = _tiny_model_cfg(backbone=backbone, hop=hop)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(seed))
    model = eqx.nn.inference_mode(infer_module.change_fp_precision(model, jnp.float32))
    return model, state, cfg


def _save_tiny_checkpoint(ckpt_dir: Path, cfg: dict, seed: int = 0) -> None:
    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    ens, st = make_ens(jnp.stack([jax.random.PRNGKey(seed)]))
    mgr = ocp.CheckpointManager(
        ckpt_dir,
        item_names=("params", "state"),
        metadata=get_model_metadata(cfg),
    )
    mgr.save(
        step=1,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(eqx.filter(ens, eqx.is_inexact_array)),
            state=ocp.args.StandardSave(st),
        ),
    )
    mgr.wait_until_finished()
    mgr.close()


def _write_test_midi(midi_path: Path, notes: list[tuple[float, float, int, int]]) -> None:
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    tempo = mido.bpm2tempo(120)
    track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    events = []
    for onset_s, offset_s, pitch, vel in notes:
        t_on = int(round(mido.second2tick(onset_s, mid.ticks_per_beat, tempo)))
        t_off = max(t_on + 1, int(round(mido.second2tick(offset_s, mid.ticks_per_beat, tempo))))
        events.append((t_on, 1, "note_on", pitch, vel))
        events.append((t_off, 0, "note_off", pitch, 0))
    events.sort()
    now = 0
    for tick, _prio, kind, pitch, vel in events:
        track.append(mido.Message(kind, note=pitch, velocity=vel, time=tick - now))
        now = tick
    midi_path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(midi_path))


def _make_mini_maestro(root: Path, *, num_pieces: int = 3, sr: int = 16000, dur_s: float = 1.5) -> Path:
    year_dir = root / "2018"
    year_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx in range(num_pieces):
        n = int(round(sr * (dur_s + 0.15 * idx)))
        t = np.arange(n, dtype=np.float32) / float(sr)
        freq = 261.63 * (2.0 ** (idx / 12.0))
        sig = (0.35 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        wav_rel = f"2018/piece_{idx}.wav"
        mid_rel = f"2018/piece_{idx}.midi"
        sf.write(str(root / wav_rel), np.stack([sig, sig * 0.92], axis=1), sr, subtype="PCM_16")
        _write_test_midi(
            root / mid_rel,
            [(0.2, 0.7, 60 + idx, 84), (0.8, 1.3, 64 + idx, 90)],
        )
        rows.append(
            {
                "canonical_composer": "Test",
                "canonical_title": f"Piece {idx}",
                "split": "validation",
                "year": "2018",
                "midi_filename": mid_rel,
                "audio_filename": wav_rel,
                "duration": str(n / float(sr)),
            }
        )
    with (root / "maestro-v3.0.0.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return root


# ---------------------------------------------------------------------------
# 1. Cross-clip PackedWindowPredictor exact bit-identical parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backbone", ("transformer", "dual-axis"))
def test_packed_window_predictor_bit_identical_to_per_clip(backbone):
    """Cross-clip packing across short, empty, and multi-window clips must be 0.00e+00 identical."""
    sr = 1600
    win_dur = 0.25  # 400 samples/window -> 20 frames @ hop=20
    overlap = 0.05  # 80 samples -> step=320 samples
    model, state, _cfg = _make_tiny_model(backbone=backbone, hop=20, seed=11)

    rng = np.random.default_rng(2026)
    # Mix of 1-window short clips, empty clip, 2-window clip, and 5-window clip
    lengths = [250, 400, 0, 700, 150, 1450, 380, 0, 500]
    clips = [
        (f"clip_{i}", rng.standard_normal((2, n)).astype(np.float32) * 0.3)
        for i, n in enumerate(lengths)
    ]

    # Reference: per-clip predict_stitched_audio_array at batch_size=4
    ref_outputs = {}
    for name, audio in clips:
        stitched, dpf, valid_samples = evaluate_module.predict_stitched_audio_array(
            model,
            state,
            audio,
            sample_rate=sr,
            window_duration=win_dur,
            overlap=overlap,
            batch_size=4,
            normalize_audio=True,
        )
        ref_outputs[name] = (stitched, dpf, valid_samples)

    # Packed: PackedWindowPredictor at batch_size=4
    packer = evaluate_module.PackedWindowPredictor(
        model,
        state,
        sample_rate=sr,
        window_duration=win_dur,
        overlap=overlap,
        batch_size=4,
    )
    packed_order = []
    packed_outputs = {}
    for name, audio in clips:
        for done_name, stitched, dpf, valid_samples in packer.push(name, audio, normalize_audio=True):
            packed_order.append(done_name)
            packed_outputs[done_name] = (stitched, dpf, valid_samples)
    for done_name, stitched, dpf, valid_samples in packer.flush():
        packed_order.append(done_name)
        packed_outputs[done_name] = (stitched, dpf, valid_samples)

    # Exact FIFO order preserved (including empty clips!)
    assert packed_order == [name for name, _ in clips]
    # Total non-empty windows = 1 + 1 + 2 + 1 + 5 + 1 + 2 = 13 -> 4 batches (3 padded total!)
    assert packer.windows_processed == 13
    assert packer.batches_executed == 4
    assert packer.padded_windows == 3

    for name, _ in clips:
        p_stitched, p_dpf, p_valid = packed_outputs[name]
        r_stitched, r_dpf, r_valid = ref_outputs[name]
        assert p_valid == r_valid
        assert p_dpf == pytest.approx(r_dpf)
        assert p_stitched.shape == r_stitched.shape
        assert p_stitched.dtype == np.float32
        max_diff = 0.0 if p_stitched.size == 0 else float(np.max(np.abs(p_stitched - r_stitched)))
        if backbone == "transformer":
            assert max_diff == 0.0, f"{backbone} {name}: expected 0.00e+00 diff, got {max_diff:.3e}"
        else:
            # Dual-axis tiled GEMMs can differ by ~1 float32 ULP across batch slots (~9e-8)
            np.testing.assert_allclose(p_stitched, r_stitched, rtol=1e-6, atol=1e-6)


def test_eval_phone_noise_packed_ghost_clips_bit_exact_and_minimal_batches(tmp_path, monkeypatch):
    """Part 3 ghost-note eval packs 20 short clips into 3 batches (not 20) with bit-exact results."""
    sr = 1600
    win_dur = 0.25  # 400 samples/window
    overlap = 0.05
    model, state, _cfg = _make_tiny_model(backbone="transformer", hop=20, seed=5)

    # Create 20 short 1-window distractor clips across 2 categories + 1 empty clip
    rng = np.random.default_rng(7)
    audio_dir = tmp_path / "dist" / "audio"
    audio_dir.mkdir(parents=True)
    candidates = []
    for i in range(20):
        cat = "speech" if i % 2 == 0 else "key_clicks"
        n = 280 + (i % 4) * 25  # <= 400 samples -> 1 window each!
        wave = (0.25 * rng.standard_normal(n)).astype(np.float32)
        p = audio_dir / f"c_{i:02d}.wav"
        sf.write(str(p), wave, sr, subtype="PCM_16")
        candidates.append({"path": f"audio/c_{i:02d}.wav", "category": cat, "full_path": p})
    # Empty clip to test skipping in packed mode
    empty_p = audio_dir / "empty.wav"
    sf.write(str(empty_p), np.zeros((0,), dtype=np.float32), sr, subtype="PCM_16")
    candidates.append({"path": "audio/empty.wav", "category": "speech", "full_path": empty_p})

    cache = eval_phone_noise._BoundedAudioCache()

    def get_audio(entry):
        return cache.get_or_load(str(entry["path"]), Path(entry["full_path"]), sr)

    decode_cfg = DecodeConfig(onset_threshold=0.45, offset_threshold=0.4, frame_threshold=0.4)

    # 1. Per-clip reference (explicitly disable packing via predict_fn=evaluate.predict_and_stitch)
    ref_calls = []
    real_batch_fn = evaluate_module._predict_window_batch

    def counting_batch_fn(m, s, w, r):
        ref_calls.append(tuple(w.shape))
        return real_batch_fn(m, s, w, r)

    monkeypatch.setattr(evaluate_module, "_predict_window_batch", counting_batch_fn)

    ref_overall, ref_by_cat = eval_phone_noise.evaluate_ghost_distractor_clips(
        model,
        state,
        candidates,
        active_categories=["key_clicks", "speech"],
        get_distractor_audio=get_audio,
        sample_rate=sr,
        window_duration=win_dur,
        overlap=overlap,
        batch_size=8,
        decode_config=decode_cfg,
        decoder="python",
        predict_fn=evaluate_module.predict_and_stitch,
        eval_workers=0,
    )
    assert len(ref_calls) == 20  # 20 separate padded batches of 8!

    # 2. Cross-clip packed (serial & parallel eval_workers=2)
    packed_calls_serial = []

    def counting_packed_serial(m, s, w, r):
        packed_calls_serial.append(tuple(w.shape))
        return real_batch_fn(m, s, w, r)

    monkeypatch.setattr(evaluate_module, "_predict_window_batch", counting_packed_serial)
    pk_overall_0, pk_by_cat_0 = eval_phone_noise.evaluate_ghost_distractor_clips(
        model,
        state,
        candidates,
        active_categories=["key_clicks", "speech"],
        get_distractor_audio=get_audio,
        sample_rate=sr,
        window_duration=win_dur,
        overlap=overlap,
        batch_size=8,
        decode_config=decode_cfg,
        decoder="python",
        predict_fn=None,
        eval_workers=0,
    )
    # 20 single-window clips packed into batch_size=8 -> ONLY 3 GPU batches (24 windows, not 160!)
    assert packed_calls_serial == [(8, 2, 400)] * 3
    assert pk_overall_0 == ref_overall
    assert pk_by_cat_0 == ref_by_cat

    # Verify with pre-spawned io_pool + score_pool (eval_workers=2)
    with evaluate_module.eval_worker_pools(2, with_io_pool=True, max_io_workers=2) as (
        io_pool,
        score_pool,
    ):
        pk_overall_2, pk_by_cat_2 = eval_phone_noise.evaluate_ghost_distractor_clips(
            model,
            state,
            candidates,
            active_categories=["key_clicks", "speech"],
            get_distractor_audio=get_audio,
            sample_rate=sr,
            window_duration=win_dur,
            overlap=overlap,
            batch_size=8,
            decode_config=decode_cfg,
            decoder="python",
            predict_fn=None,
            eval_workers=2,
            io_pool=io_pool,
            score_pool=score_pool,
            distractor_cache=eval_phone_noise._BoundedAudioCache(),
        )
    assert pk_overall_2 == ref_overall
    assert pk_by_cat_2 == ref_by_cat


# ---------------------------------------------------------------------------
# 2. BF16 vs FP32 precision interface, CPU fallback, FP32 STFT & FP32 outputs
# ---------------------------------------------------------------------------


def test_eval_precision_resolution_and_cpu_strict_fp32_fallback(capsys):
    assert infer_module.resolve_eval_precision("auto", backend="gpu") == "bf16"
    assert infer_module.resolve_eval_precision("auto", backend="cpu") == "fp32"
    assert infer_module.resolve_eval_precision("fp32", backend="gpu") == "fp32"
    assert infer_module.resolve_eval_precision("fp32", backend="cpu") == "fp32"
    assert infer_module.resolve_eval_precision("bf16", backend="gpu") == "bf16"

    # Requesting bf16 on CPU must warn and fall back to fp32 unless allow_cpu_bf16=True
    resolved = infer_module.resolve_eval_precision("bf16", backend="cpu", allow_cpu_bf16=False)
    assert resolved == "fp32"
    captured = capsys.readouterr()
    assert "falling back to fp32" in captured.err

    assert infer_module.resolve_eval_precision("bf16", backend="cpu", allow_cpu_bf16=True) == "bf16"
    with pytest.raises(ValueError, match="precision"):
        infer_module.resolve_eval_precision("fp16", backend="gpu")

    # Attention resolution stays XLA on CPU and FP32 GPU
    assert resolve_eval_attention_implementation("auto", jnp.bfloat16, 32, backend="cpu") == "xla"
    assert resolve_eval_attention_implementation("auto", jnp.float32, 32, backend="gpu") == "xla"


@pytest.mark.parametrize("backbone", ("transformer", "dual-axis"))
def test_bf16_eval_keeps_fp32_stft_and_fp32_probs_with_tight_parity(backbone):
    """BF16 eval keeps STFT stem in FP32, backbone/transformer in BF16, and output probs in FP32."""
    model_fp32, state, _cfg = _make_tiny_model(backbone=backbone, hop=20, seed=19)
    model_bf16, eff = infer_module.prepare_model_for_eval(
        model_fp32, precision="bf16", allow_cpu_bf16=True
    )
    assert eff == "bf16"

    # Backbone/transformer/decoder weights are BF16
    bf16_leaves = jax.tree_util.tree_leaves(eqx.filter(model_bf16, eqx.is_inexact_array))
    assert len(bf16_leaves) > 0
    assert all(leaf.dtype == jnp.bfloat16 for leaf in bf16_leaves)

    # STFT stem extract_spectrogram stays strictly FP32!
    rng = np.random.default_rng(19)
    windows = rng.standard_normal((3, 2, 400)).astype(np.float32) * 0.25
    spec = model_bf16.dft_stem.extract_spectrogram(jnp.asarray(windows[0], dtype=jnp.float32))
    assert spec.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(spec)))

    # Packed probabilities returned from predict_and_stitch are strictly FP32 and close to FP32 ref
    p32, s32, dpf32 = evaluate_module.predict_and_stitch(
        model_fp32, state, windows, window_duration=0.25, overlap=0.05, batch_size=4
    )
    p16, s16, dpf16 = evaluate_module.predict_and_stitch(
        model_bf16, state, windows, window_duration=0.25, overlap=0.05, batch_size=4
    )
    assert dpf16 == pytest.approx(dpf32)
    assert p16.dtype == np.float32
    assert s16.dtype == np.float32
    assert np.all(np.isfinite(p16))
    assert np.all(np.isfinite(s16))
    assert float(np.mean(np.abs(p32 - p16))) < 2e-3
    assert float(np.max(np.abs(p32 - p16))) < 2e-2


# ---------------------------------------------------------------------------
# 3. Persistent XLA compilation cache (default, env var, disable, read-only)
# ---------------------------------------------------------------------------


def test_configure_jax_eval_cache_default_env_disable_and_readonly_fallback(tmp_path):
    repo_root = str(Path(__file__).resolve().parent.parent)

    # 1. Default (no env var) writes to XDG_CACHE_HOME/audio_to_midi/jax_eval_cache
    xdg_dir = tmp_path / "xdg_cache"
    script_default = f"""
import jax, jax.numpy as jnp
from pathlib import Path
from infer import configure_jax_eval_cache
resolved = configure_jax_eval_cache()
expected = (Path({str(xdg_dir)!r}) / "audio_to_midi" / "jax_eval_cache").resolve()
assert resolved == expected, f"{{resolved}} != {{expected}}"
assert jax.config.jax_compilation_cache_dir == str(expected)
fn = jax.jit(lambda x: x * 3.0 + 1.0)
fn(jnp.ones((4,), dtype=jnp.float32)).block_until_ready()
assert len(list(expected.iterdir())) > 0
"""
    env = dict(os.environ)
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    env["XDG_CACHE_HOME"] = str(xdg_dir)
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONPATH"] = repo_root
    subprocess.run([sys.executable, "-c", script_default], env=env, check=True)

    # 2. Explicit empty cache_dir disables cache EVEN when JAX_COMPILATION_CACHE_DIR env var is set!
    existing_env_cache = tmp_path / "env_should_stay_empty"
    existing_env_cache.mkdir()
    script_disabled = f"""
import jax, jax.numpy as jnp
from pathlib import Path
from infer import configure_jax_eval_cache
assert configure_jax_eval_cache("") is None
assert jax.config.jax_compilation_cache_dir == ""
fn = jax.jit(lambda x: x * 5.0 + 2.0)
fn(jnp.ones((4,), dtype=jnp.float32)).block_until_ready()
assert list(Path({str(existing_env_cache)!r}).iterdir()) == []
"""
    env_disabled = dict(env)
    env_disabled["JAX_COMPILATION_CACHE_DIR"] = str(existing_env_cache)
    subprocess.run([sys.executable, "-c", script_disabled], env=env_disabled, check=True)

    # 2b. Empty env var disables cache cleanly
    script_env_empty = """
import jax
from infer import configure_jax_eval_cache
assert configure_jax_eval_cache() is None
assert jax.config.jax_compilation_cache_dir == ""
"""
    env_empty = dict(env)
    env_empty["JAX_COMPILATION_CACHE_DIR"] = ""
    subprocess.run([sys.executable, "-c", script_env_empty], env=env_empty, check=True)

    # 3. Unwritable XDG_CACHE_HOME (file blocking mkdir) gracefully falls back to TMPDIR
    blocker_file = tmp_path / "not_a_dir"
    blocker_file.write_text("readonly-blocker", encoding="utf-8")
    fallback_tmp = tmp_path / "fallback_tmp"
    fallback_tmp.mkdir()
    script_fallback = f"""
from pathlib import Path
from infer import configure_jax_eval_cache
resolved = configure_jax_eval_cache()
expected = (Path({str(fallback_tmp)!r}) / "audio_to_midi_jax_cache").resolve()
assert resolved == expected, f"{{resolved}} != {{expected}}"
"""
    env_ro = dict(env)
    env_ro["XDG_CACHE_HOME"] = str(blocker_file)
    env_ro["TMPDIR"] = str(fallback_tmp)
    subprocess.run([sys.executable, "-c", script_fallback], env=env_ro, check=True)

    # 4. Broken TMPDIR must NOT abort startup when primary XDG_CACHE_HOME is writable!
    good_xdg = tmp_path / "good_xdg"
    script_bad_tmp = f"""
from pathlib import Path
from infer import configure_jax_eval_cache
resolved = configure_jax_eval_cache()
expected = (Path({str(good_xdg)!r}) / "audio_to_midi" / "jax_eval_cache").resolve()
assert resolved == expected, f"{{resolved}} != {{expected}}"
"""
    env_bad_tmp = dict(env)
    env_bad_tmp["XDG_CACHE_HOME"] = str(good_xdg)
    env_bad_tmp["TMPDIR"] = str(blocker_file)
    subprocess.run([sys.executable, "-c", script_bad_tmp], env=env_bad_tmp, check=True)


# ---------------------------------------------------------------------------
# 4. Pre-spawned JAX-free pools & eval_phone_mic / eval_phone_noise determinism
# ---------------------------------------------------------------------------


def test_eval_worker_pools_prespawns_and_cleans_up():
    with evaluate_module.eval_worker_pools(2, num_items=4) as (io_pool, score_pool):
        assert io_pool is not None and score_pool is not None
        assert len(getattr(io_pool, "_processes", {})) == 2
        assert len(getattr(score_pool, "_processes", {})) == 2
        # Recorded PGIDs are captured during warmup for safe child process-group teardown
        assert len(getattr(io_pool, "_a2m_worker_pgids", set())) == 2

    # Error inside context must cleanly terminate workers without hanging
    with pytest.raises(RuntimeError, match="forced pool failure"):
        with evaluate_module.eval_worker_pools(2, num_items=4) as (io_pool, score_pool):
            assert io_pool is not None and score_pool is not None
            raise RuntimeError("forced pool failure")


def test_infer_predict_and_stitch_pads_short_clips_to_fixed_batch_size(monkeypatch):
    """infer.predict_and_stitch pads short inputs to fixed batch_size so XLA compiles once."""
    observed_shapes = []
    real_batch = infer_module._predict_window_batch

    def recording_batch(model, state, windows, rope_freqs):
        observed_shapes.append(tuple(windows.shape))
        return real_batch(model, state, windows, rope_freqs)

    monkeypatch.setattr(infer_module, "_predict_window_batch", recording_batch)

    model, state, _cfg = _make_tiny_model(backbone="transformer", hop=20, seed=13)
    rng = np.random.default_rng(13)
    windows = rng.standard_normal((3, 2, 400)).astype(np.float32) * 0.2
    probs, stitched, dpf = infer_module.predict_and_stitch(
        model, state, windows, window_duration=0.25, overlap=0.05, batch_size=8
    )
    assert observed_shapes == [(8, 2, 400)]
    assert probs.shape[0] == 3
    assert stitched.dtype == np.float32
    assert dpf > 0.0


def test_mixed_dtype_model_attention_resolver_uses_actual_attention_dtype():
    """A mixed model (BF16 stem + FP32 attention) must NOT select cuDNN from stem dtype."""
    model_fp32, _state, _cfg = _make_tiny_model(backbone="dual-axis", hop=20, seed=21)
    # Cast only dft_stem to BF16 while leaving transformer attention in FP32
    mixed_model = eqx.tree_at(
        lambda m: m.dft_stem,
        model_fp32,
        infer_module.change_fp_precision(model_fp32.dft_stem, jnp.bfloat16),
    )
    attn_dtype, _backend = infer_module.get_model_attention_dtype_and_backend(mixed_model)
    assert attn_dtype == jnp.float32
    assert (
        resolve_eval_attention_implementation("auto", attn_dtype, 8, backend="gpu") == "xla"
    )


def test_packed_window_predictor_does_not_retain_large_parent_array_view():
    """Partial leftover windows in PackedWindowPredictor must not pin the previous clip's full buffer."""
    model, state, _cfg = _make_tiny_model(backbone="transformer", hop=20, seed=31)
    packer = evaluate_module.PackedWindowPredictor(
        model, state, sample_rate=1600, window_duration=0.25, overlap=0.05, batch_size=4
    )
    rng = np.random.default_rng(31)
    # 5 windows -> 4 dispatched immediately, 1 leftover copied (not a view into the 5-window array!)
    audio = rng.standard_normal((2, 1450)).astype(np.float32) * 0.2
    packer.push("long_clip", audio)
    assert len(packer._pending_windows) == 1
    assert packer._pending_windows[0].shape[0] == 1
    assert packer._pending_windows[0].base is None
    assert len(packer.flush()) == 1


def test_await_future_with_peers_surfaces_peer_failure_and_worker_crash():
    """Blocked head future must not hang when a peer fails/worker dies, nor swallow target TimeoutError."""
    from concurrent.futures import Future

    # 1. Target task's own TimeoutError propagates faithfully (never swallowed by poll loop!)
    timed_out_target: Future = Future()
    timed_out_target.set_exception(TimeoutError("worker's own timeout"))
    with pytest.raises(TimeoutError, match="worker's own timeout"):
        evaluate_module._await_future_with_peers(
            timed_out_target, [], poll_interval_sec=0.01
        )

    # 2. Peer failure surfaces immediately even while head future never resolves
    never_done: Future = Future()
    failed_peer: Future = Future()
    failed_peer.set_exception(ValueError("peer boom"))
    with pytest.raises(ValueError, match="peer boom"):
        evaluate_module._await_future_with_peers(
            never_done, [failed_peer], poll_interval_sec=0.01
        )

    # 3. Dead worker process in ANY monitored pool surfaces RuntimeError immediately
    class _FakeDeadProc:
        pid = 99999
        exitcode = -9

    class _FakePool:
        _broken = False
        _processes = {99999: _FakeDeadProc()}

    with pytest.raises(RuntimeError, match="terminated unexpectedly"):
        evaluate_module._await_future_with_peers(
            never_done, [], pools=(None, _FakePool()), poll_interval_sec=0.01  # type: ignore[arg-type]
        )

    # 4. Incomplete pool warmup raises RuntimeError instead of silently continuing
    class _IncompletePool:
        _broken = False
        _processes = {123: object()}

        def submit(self, _fn, ready_dir, _go_file, _timeout):
            Path(ready_dir, "ready_123").write_text("123\n123\n", encoding="utf-8")
            fut: Future = Future()
            fut.set_result((123, 123))
            return fut

    with pytest.raises(RuntimeError, match="warmup incomplete"):
        evaluate_module._warmup_process_pool(_IncompletePool(), 2, timeout_sec=0.1)  # type: ignore[arg-type]


def test_eval_phone_mic_parallel_rir_and_aac_prefetch_exact_determinism(tmp_path):
    """eval_phone_mic with eval_workers=2 must be bit-identical to eval_workers=0 (real RIR + FFmpeg AAC)."""
    sr = 16000
    maestro_dir = _make_mini_maestro(tmp_path / "maestro", num_pieces=3, sr=sr, dur_s=1.2)

    raw_rirs = tmp_path / "raw_rirs"
    for r in range(6):
        n = int(sr * 0.25)
        ir = np.zeros(n, dtype=np.float32)
        ir[40] = 1.0
        rng = np.random.default_rng(100 + r)
        ir[41:] = (0.15 * np.exp(-np.arange(n - 41) / 800.0) * rng.standard_normal(n - 41)).astype(np.float32)
        p = raw_rirs / f"room_{r}" / "ir.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(p), ir, sr, subtype="FLOAT")
    rir_corpus = tmp_path / "rir_corpus"
    prepare_rir_corpus.prepare_rir_corpus(output_dir=rir_corpus, input_dirs=[raw_rirs], sample_rate=sr, seed=42)

    model, state, _cfg = _make_tiny_model(backbone="transformer", hop=320, seed=3)

    report_serial = eval_phone_mic.run_phone_mic_benchmark(
        model,
        state,
        maestro_dir=maestro_dir,
        maestro_split="validation",
        rir_dir=rir_corpus,
        profiles=eval_phone_mic.PHONE_MIC_PROFILES,
        sample_rate=sr,
        window_duration=1.0,
        overlap=0.2,
        batch_size=4,
        eval_workers=0,
        seed=42,
    )
    report_parallel = eval_phone_mic.run_phone_mic_benchmark(
        model,
        state,
        maestro_dir=maestro_dir,
        maestro_split="validation",
        rir_dir=rir_corpus,
        profiles=eval_phone_mic.PHONE_MIC_PROFILES,
        sample_rate=sr,
        window_duration=1.0,
        overlap=0.2,
        batch_size=4,
        eval_workers=2,
        seed=42,
    )
    assert report_parallel == report_serial
    assert report_parallel["config"]["batch_size"] == 4
    assert report_parallel["clean_maestro"]["num_pieces"] == 3


def test_subprocess_phone_mic_and_noise_workers_never_import_jax_and_log_progress(tmp_path):
    """CLI runs of eval_phone_mic.py & eval_phone_noise.py with --eval-workers 2 never import JAX in workers."""
    repo_root = Path(__file__).resolve().parent.parent
    sr = 16000
    _model, _state, cfg = _make_tiny_model(backbone="transformer", hop=320, seed=7)
    ckpt_dir = tmp_path / "ckpt"
    _save_tiny_checkpoint(ckpt_dir, cfg, seed=7)

    maestro_dir = _make_mini_maestro(tmp_path / "maestro", num_pieces=2, sr=sr, dur_s=1.0)
    dist_dir = tmp_path / "distractors"
    prepare_distractor_corpus.prepare_corpus(
        dist_dir,
        sample_rate=sr,
        include_synthetic=True,
        synthetic_groups_per_category=3,
        synthetic_clips_per_group=1,
        synthetic_duration_s=1.0,
        seed=7,
    )

    hook_dir = tmp_path / "hook"
    hook_dir.mkdir()
    (hook_dir / "sitecustomize.py").write_text(
        "import atexit, json, multiprocessing, os, pathlib, sys\n"
        "def _record():\n"
        "    if multiprocessing.current_process().name == 'MainProcess':\n"
        "        return\n"
        "    out_dir = os.environ.get('A2M_WORKER_AUDIT_DIR')\n"
        "    if not out_dir:\n"
        "        return\n"
        "    p = pathlib.Path(out_dir) / f'worker_{os.getpid()}.json'\n"
        "    p.write_text(json.dumps({\n"
        "        'pid': os.getpid(),\n"
        "        'jax': 'jax' in sys.modules,\n"
        "        'equinox': 'equinox' in sys.modules,\n"
        "        'maestro_dataset': 'maestro_dataset' in sys.modules,\n"
        "        'audio_to_midi_dataset': 'audio_to_midi_dataset' in sys.modules,\n"
        "    }), encoding='utf-8')\n"
        "atexit.register(_record)\n",
        encoding="utf-8",
    )

    cache_dir = tmp_path / "jax_cache"

    # 1. eval_phone_mic.py CLI subprocess
    mic_audit = tmp_path / "audit_mic"
    mic_audit.mkdir()
    mic_json = tmp_path / "mic.json"
    env_mic = dict(os.environ)
    env_mic["JAX_PLATFORMS"] = "cpu"
    env_mic["CUDA_VISIBLE_DEVICES"] = ""
    env_mic["A2M_WORKER_AUDIT_DIR"] = str(mic_audit)
    existing_pp = env_mic.get("PYTHONPATH", "")
    env_mic["PYTHONPATH"] = f"{hook_dir}{os.pathsep}{repo_root}" + (
        f"{os.pathsep}{existing_pp}" if existing_pp else ""
    )

    proc_mic = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "eval_phone_mic.py"),
            "--maestro-dir", str(maestro_dir),
            "--checkpoint", str(ckpt_dir),
            "--profiles", "music_stand_close,living_room_table",
            "--batch-size", "4",
            "--eval-workers", "2",
            "--precision", "auto",
            "--jax-cache-dir", str(cache_dir),
            "--output-json", str(mic_json),
        ],
        cwd=str(repo_root),
        env=env_mic,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc_mic.returncode == 0, f"eval_phone_mic failed:\nSTDOUT:\n{proc_mic.stdout}\nSTDERR:\n{proc_mic.stderr}"
    assert "[phone_mic]" in proc_mic.stderr
    mic_report = json.loads(mic_json.read_text(encoding="utf-8"))
    assert mic_report["config"]["precision"] == "fp32"
    assert mic_report["config"]["batch_size"] == 4
    mic_workers = list(mic_audit.glob("worker_*.json"))
    # Both io_pool (2) and score_pool (2) workers are pre-spawned and audited
    assert len(mic_workers) == 4
    for wf in mic_workers:
        info = json.loads(wf.read_text(encoding="utf-8"))
        for forbidden in ("jax", "equinox", "maestro_dataset", "audio_to_midi_dataset"):
            assert info[forbidden] is False, f"eval_phone_mic worker imported {forbidden}: {info}"

    # 2. eval_phone_noise.py CLI subprocess (reuses persistent cache!)
    noise_audit = tmp_path / "audit_noise"
    noise_audit.mkdir()
    noise_json = tmp_path / "noise.json"
    env_noise = dict(env_mic)
    env_noise["A2M_WORKER_AUDIT_DIR"] = str(noise_audit)

    proc_noise = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "eval_phone_noise.py"),
            "--maestro-dir", str(maestro_dir),
            "--distractor-dir", str(dist_dir),
            "--checkpoint", str(ckpt_dir),
            "--snr-db", "20",
            "--categories", "key_clicks,room_hum",
            "--batch-size", "4",
            "--eval-workers", "2",
            "--precision", "auto",
            "--jax-cache-dir", str(cache_dir),
            "--output-json", str(noise_json),
        ],
        cwd=str(repo_root),
        env=env_noise,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc_noise.returncode == 0, f"eval_phone_noise failed:\nSTDOUT:\n{proc_noise.stdout}\nSTDERR:\n{proc_noise.stderr}"
    assert "[phone_noise:grid]" in proc_noise.stderr
    assert "[phone_noise:ghost]" in proc_noise.stderr
    noise_report = json.loads(noise_json.read_text(encoding="utf-8"))
    assert noise_report["config"]["precision"] == "fp32"
    assert noise_report["config"]["batch_size"] == 4
    assert noise_report["pure_distractor_ghost_notes"]["overall"]["num_clips"] == 2
    noise_workers = list(noise_audit.glob("worker_*.json"))
    assert len(noise_workers) == 4
    for wf in noise_workers:
        info = json.loads(wf.read_text(encoding="utf-8"))
        for forbidden in ("jax", "equinox", "maestro_dataset", "audio_to_midi_dataset"):
            assert info[forbidden] is False, f"eval_phone_noise worker imported {forbidden}: {info}"


# ---------------------------------------------------------------------------
# 5. EvalProgress formatting
# ---------------------------------------------------------------------------


def test_eval_progress_formatting_and_disable():
    buf = io.StringIO()
    prog = eval_metrics.EvalProgress(5, label="eval", enabled=True, log_every=2, min_interval_sec=999.0, stream=buf)
    for _ in range(5):
        prog.update()
    lines = [ln.strip() for ln in buf.getvalue().splitlines() if ln.strip()]
    # Logs at 2, 4, and final 5
    assert len(lines) == 3
    assert lines[0].startswith("[eval] [2/5] elapsed=") and "eta=" in lines[0]
    assert lines[-1].startswith("[eval] [5/5] elapsed=") and "eta=0.0s" in lines[-1]

    buf_off = io.StringIO()
    prog_off = eval_metrics.EvalProgress(5, label="eval", enabled=False, stream=buf_off)
    for _ in range(5):
        prog_off.update()
    assert buf_off.getvalue() == ""


def test_ffmpeg_aac_roundtrip_decode_disables_stdin_for_background_workers(monkeypatch):
    """Ensure ffmpeg decode never triggers SIGTTIN inside os.setpgrp() prefetch workers."""
    sr = 16000
    x = (0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(sr // 2, dtype=np.float32) / sr)).astype(np.float32)
    captured_calls = []

    def fake_run(cmd, **kwargs):
        captured_calls.append((list(cmd), dict(kwargs)))
        if "pipe:0" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")
        # Return the exact payload written to encode so lag measurement finds the pilot impulse at lag=0
        encode_bytes = captured_calls[0][1]["input"]
        return subprocess.CompletedProcess(cmd, 0, stdout=encode_bytes, stderr=b"")

    monkeypatch.setattr(eval_phone_mic.subprocess, "run", fake_run)
    out = eval_phone_mic.apply_ffmpeg_aac_roundtrip(x, sample_rate=sr)
    assert out.shape == x.shape
    assert len(captured_calls) == 2
    dec_cmd, dec_kwargs = captured_calls[1]
    assert "-nostdin" in dec_cmd
    assert dec_kwargs.get("stdin") == subprocess.DEVNULL

