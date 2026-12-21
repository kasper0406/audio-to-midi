"""Targeted regression tests for training pipeline P1/P2 fixes:
1. Random window crop offsets during training (MAESTRO + SwiftMidiBouncer) with exact audio/MIDI
   alignment, validation fixed-grid determinism, and MaestroTargetIndex / midi_cache_v2 parity.
2. Global cross-clip window-level shuffling in the non-MAESTRO synthetic loader.
3. Optimizer state (opt_state) Orbax save & exact restore on resume (Muon & NorMuon), plus
   graceful fallback on legacy checkpoints without opt_state or optimizer switches (Muon -> NorMuon).
4. Validation forward pass preserves float32 audio into the FP32 STFT frontend (no BF16 truncation).
5. Final training step `num_steps` is always saved even when `num_steps % checkpoint_every != 0`,
   and dead no-op JAX context manager calls are removed from `train.py`.
"""

from __future__ import annotations

import ast
import csv
from pathlib import Path
import struct

import equinox as eqx
import jax
import jax.experimental.mesh_utils as mesh_utils
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import pytest
import soundfile as sf
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from audio_to_midi_dataset import AudioToMidiDatasetLoader, MIDI_EVENT_VOCCAB_SIZE
from checkpointing import (
    build_checkpoint_manager_options,
    checkpoint_has_item,
    create_training_checkpoint_manager,
    extract_checkpoint_schedule_counts,
    restore_optimizer_state,
    restore_training_checkpoint,
)
from grain_loader import (
    create_dataset_loader,
    derive_crop_start_sample,
    shuffle_and_rebatch_chunks,
)
from infer import change_fp_precision
from labels import (
    FRAME_SLICE,
    KEY_FRAME_SLICE,
    KEY_OFFSET_SLICE,
    NoteEvent,
    OFFSET_SLICE,
    PACKED_TARGET_DIM,
    PACKED_TARGET_WITH_KEY_RELEASE_DIM,
    PEDAL_MASK_INDEX,
    build_factored_targets,
    parse_events_csv,
    sustain_extend_notes,
)
from maestro_dataset import (
    MaestroSource,
    create_maestro_dataset_loader,
    create_mixed_dataset_loader,
    load_maestro_audio,
    load_maestro_entry_windows,
    load_maestro_window,
    parse_midi_file,
)
from metrics import MonitoringConfig, MonitoringState, compute_and_record_diag
from model import OutputSequenceGenerator, model_config, resolve_config_attention_size
from optim_utils import extract_optimizer_update_count, setup_optimizers
from rope import precompute_frequencies
import train as train_module


# ---------------------------------------------------------------------------
# Helpers: tiny model config, minimal multi-event MIDI writer, noop TB writer
# ---------------------------------------------------------------------------


def _tiny_config():
    cfg = dict(model_config)
    cfg.update(
        sample_rate=1600,
        dft_fmax=800.0,
        dft_hop_length=5,
        dft_n_fft=64,
        dft_short_n_fft=32,
        dft_backbone_channels=[4, 8],
        harmonic_bins_per_octave=12,
        harmonic_base_bins=24,
        dual_axis_dim=16,
        dual_axis_heads=2,
        num_dual_axis_layers=1,
        dual_axis_ffn_expansion=2.0,
        dual_axis_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    return cfg


class _NoopWriter:
    def add_scalar(self, *args, **kwargs):
        pass

    def add_figure(self, *args, **kwargs):
        pass

    def flush(self):
        pass


def _vlq(val: int) -> bytes:
    out = [val & 0x7F]
    val >>= 7
    while val > 0:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    return bytes(reversed(out))


def _write_test_midi(
    path: Path,
    notes: list[tuple[float, float, int, int]],
    pedals: list[tuple[float, float]],
) -> None:
    """Write a format-0 480-TPB @ 120 BPM (960 ticks/sec) MIDI file with notes and CC64 pedals."""
    ticks_per_beat = 480
    ticks_per_sec = 960.0  # 120 BPM (500,000 us/beat)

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
    track_body = bytearray()
    prev_tick = 0
    for tick, _prio, msg in events:
        track_body.extend(_vlq(tick - prev_tick))
        track_body.extend(msg)
        prev_tick = tick
    track_body.extend(b"\x00\xFF\x2F\x00")

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ticks_per_beat)
    track = b"MTrk" + struct.pack(">I", len(track_body)) + bytes(track_body)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + track)


def _locate_start_sample(window_left_f16: np.ndarray, ref_left_f16: np.ndarray) -> int:
    """Locate the exact start_sample of `window_left_f16` inside a strictly monotonic `ref_left_f16`."""
    wlen = int(window_left_f16.shape[0])
    total = int(ref_left_f16.shape[0])
    # Search candidate positions matching the first sample in float16
    candidates = np.flatnonzero(ref_left_f16[: total - wlen + 1] == window_left_f16[0])
    for cand in candidates.tolist():
        if np.array_equal(ref_left_f16[cand : cand + wlen], window_left_f16):
            return int(cand)
    # Fallback minimal L1 match around the interior midpoint (immune to t=0 resampling Gibbs ringing)
    ref_f32 = ref_left_f16.astype(np.float32)
    win_f32 = window_left_f16.astype(np.float32)
    mid = wlen // 2
    near_mid = np.flatnonzero(
        np.abs(ref_f32[mid : total - wlen + 1 + mid] - win_f32[mid]) < 0.05
    )
    search_indices = near_mid.tolist() if near_mid.size > 0 else list(range(0, total - wlen + 1))
    best_idx = min(
        search_indices,
        key=lambda s: float(np.mean(np.abs(ref_f32[s : s + wlen] - win_f32))),
    )
    np.testing.assert_allclose(
        ref_f32[best_idx : best_idx + wlen],
        win_f32,
        atol=5e-3,
    )
    return int(best_idx)


# ---------------------------------------------------------------------------
# 1. Random Window Crop Offsets + Exact MIDI Alignment + Validation Determinism
# ---------------------------------------------------------------------------


def test_maestro_random_crops_shift_audio_and_align_midi_while_val_stays_fixed(tmp_path: Path):
    """MAESTRO train loader shifts start_sample across epochs/seeds (including 20ms frame phases)
    with exact MIDI note/pedal/finger-release alignment and midi_cache_v2 compatibility,
    while validation/test splits and direct eval loaders stay 100% deterministic on the fixed grid.
    """
    root = tmp_path / "maestro-random-crop"
    sr = 4000
    dur = 2.0  # samples_per_window = 8000
    spw = int(sr * dur)
    num_frames = 100  # dpf = 0.02s = 80 samples/frame
    dpf = dur / float(num_frames)
    total_samples = 3 * spw  # 6.0s -> 3 windows

    # Strictly monotonic ramp in [-0.8, 0.8] (PCM_32 WAV so values round-trip losslessly)
    ramp_l = np.linspace(-0.8, 0.8, total_samples, dtype=np.float32)
    ramp_r = np.linspace(0.75, -0.75, total_samples, dtype=np.float32)
    stereo = np.stack([ramp_l, ramp_r], axis=1)

    notes_spec = [
        (0.35, 0.75, 60, 95),   # C4 sustained by pedal [0.60, 1.40]
        (1.92, 2.35, 64, 105),  # E4 straddling the 2.0s window boundary
        (3.85, 4.30, 67, 88),   # G4 straddling the 4.0s window boundary + pedal [4.10, 4.90]
        (5.10, 5.55, 72, 112),  # C5 inside final split [4.0s, 6.0s]
    ]
    pedals_spec = [(0.60, 1.40), (4.10, 4.90)]

    for split_name in ("train", "validation"):
        wav_rel = f"2018/{split_name}_piece.wav"
        mid_rel = f"2018/{split_name}_piece.midi"
        (root / wav_rel).parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(root / wav_rel), stereo, sr, subtype="FLOAT")
        _write_test_midi(root / mid_rel, notes_spec, pedals_spec)

    rows = [
        {
            "canonical_composer": "Test",
            "canonical_title": f"{sp} Piece",
            "split": sp,
            "year": "2018",
            "midi_filename": f"2018/{sp}_piece.midi",
            "audio_filename": f"2018/{sp}_piece.wav",
            "duration": "6.0",
        }
        for sp in ("train", "validation")
    ]
    with open(root / "maestro-v3.0.0.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    midi_cache_path = tmp_path / "maestro_midi_cache_v2.npz"
    norm_full = load_maestro_audio(root / "2018/train_piece.wav", sr, normalize=True)
    ref_left_f16 = norm_full[0].astype(np.float16)
    parsed = parse_midi_file(root / "2018/train_piece.midi")

    # A) Train loader with midi_cache_v2 + include_finger_release=True across 4 epochs (12 windows)
    train_loader = create_maestro_dataset_loader(
        maestro_dir=root,
        batch_size=3,
        num_workers=0,
        num_epochs=4,
        split="train",
        sample_rate=sr,
        duration=dur,
        output_divisions=num_frames,
        seed=42,
        apply_sustain=True,
        midi_cache_path=midi_cache_path,
        precompute_midi=True,
        include_finger_release=True,
    )
    assert midi_cache_path.is_file()
    train_batches = list(train_loader)
    assert len(train_batches) == 4

    observed_starts: list[int] = []
    for ev_batch, au_batch in train_batches:
        assert ev_batch.shape == (3, num_frames, PACKED_TARGET_WITH_KEY_RELEASE_DIM)
        assert au_batch.shape == (3, 2, spw)
        for b in range(3):
            start_s = _locate_start_sample(au_batch[b, 0], ref_left_f16)
            assert 0 <= start_s <= total_samples - spw
            observed_starts.append(start_s)
            # Audio matches exact slice [start_s : start_s + spw]
            np.testing.assert_array_equal(
                au_batch[b], norm_full[:, start_s : start_s + spw].astype(np.float16)
            )
            # MIDI targets (sustain-extended primary + raw finger-release) match exact sample_grid!
            expected_ev = parsed._to_frame_events_python(
                num_frames,
                start_frame=0,
                duration_per_frame=dpf,
                num_frames_with_backing_samples=num_frames,
                apply_sustain=True,
                include_finger_release=True,
                window_start_sec=float(start_s) / float(sr),
                sample_grid=(start_s, sr, spw),
            ).astype(np.float16)
            np.testing.assert_array_equal(ev_batch[b], expected_ev)

    # Windows move off the fixed {0, 8000, 16000} grid AND shift sub-frame 20ms phases (start % 80 != 0)
    assert any(s not in (0, spw, 2 * spw) for s in observed_starts)
    assert any((s % 80) != 0 for s in observed_starts)
    # Epoch 1 vs Epoch 2 explore distinct start offsets
    assert set(observed_starts[:3]) != set(observed_starts[3:6])

    # Reproducibility: same seed reproduces bit-identically across num_workers=0 and num_workers=2
    for workers in (0, 2):
        again_b0 = next(
            create_maestro_dataset_loader(
                maestro_dir=root,
                batch_size=3,
                num_workers=workers,
                num_epochs=1,
                split="train",
                sample_rate=sr,
                duration=dur,
                output_divisions=num_frames,
                seed=42,
                midi_cache_path=midi_cache_path,
                include_finger_release=True,
            )
        )
        np.testing.assert_array_equal(train_batches[0][0], again_b0[0])
        np.testing.assert_array_equal(train_batches[0][1], again_b0[1])

    diff_seed_b0 = next(
        create_maestro_dataset_loader(
            maestro_dir=root,
            batch_size=3,
            num_workers=0,
            num_epochs=1,
            split="train",
            sample_rate=sr,
            duration=dur,
            output_divisions=num_frames,
            seed=999,
            midi_cache_path=midi_cache_path,
            include_finger_release=True,
        )
    )
    assert not np.array_equal(train_batches[0][1], diff_seed_b0[1])

    # Non-native WAV sample rate (e.g. 8,820 Hz -> resampled to 4,000 Hz) slices post-resample samples
    # and aligns MIDI events cleanly without sample-rate mismatch.
    resample_root = tmp_path / "maestro-resample-crop"
    src_sr = 8820
    src_total = int(src_sr * 6.0)
    src_stereo = np.stack(
        [
            np.linspace(-0.7, 0.7, src_total, dtype=np.float32),
            np.linspace(0.6, -0.6, src_total, dtype=np.float32),
        ],
        axis=1,
    )
    (resample_root / "2018").mkdir(parents=True, exist_ok=True)
    sf.write(str(resample_root / "2018/rs.wav"), src_stereo, src_sr, subtype="FLOAT")
    _write_test_midi(resample_root / "2018/rs.midi", notes_spec, pedals_spec)
    with open(resample_root / "maestro-v3.0.0.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerow(
            {
                "canonical_composer": "Test",
                "canonical_title": "Resampled Piece",
                "split": "train",
                "year": "2018",
                "midi_filename": "2018/rs.midi",
                "audio_filename": "2018/rs.wav",
                "duration": "6.0",
            }
        )
    rs_norm = load_maestro_audio(resample_root / "2018/rs.wav", sr, normalize=True)
    rs_ref_l = rs_norm[0].astype(np.float16)
    rs_ev_b, rs_au_b = next(
        create_maestro_dataset_loader(
            maestro_dir=resample_root,
            batch_size=3,
            num_workers=0,
            num_epochs=1,
            split="train",
            sample_rate=sr,
            duration=dur,
            output_divisions=num_frames,
            seed=77,
            apply_sustain=True,
            precompute_midi=False,
        )
    )
    for b in range(3):
        rs_s0 = _locate_start_sample(rs_au_b[b, 0], rs_ref_l)
        rs_exp = parsed._to_frame_events_python(
            num_frames,
            start_frame=0,
            duration_per_frame=dpf,
            num_frames_with_backing_samples=num_frames,
            apply_sustain=True,
            window_start_sec=float(rs_s0) / float(sr),
            sample_grid=(rs_s0, sr, spw),
        ).astype(np.float16)
        np.testing.assert_array_equal(rs_ev_b[b], rs_exp)

    # B) Validation split & direct MaestroSource / load_maestro_window / load_maestro_entry_windows
    #    MUST remain 100% fixed-grid deterministic on {0, 8000, 16000}!
    val_loader = create_maestro_dataset_loader(
        maestro_dir=root,
        batch_size=3,
        num_workers=0,
        num_epochs=2,
        split="validation",
        sample_rate=sr,
        duration=dur,
        output_divisions=num_frames,
        seed=42,
    )
    for _ep in range(2):
        _val_ev, val_au = next(val_loader)
        val_starts = {_locate_start_sample(val_au[b, 0], ref_left_f16) for b in range(3)}
        assert val_starts == {0, spw, 2 * spw}

    val_src = MaestroSource(
        maestro_dir=root, output_divisions=num_frames, sample_rate=sr, audio_duration=dur, split="validation"
    )
    assert [_locate_start_sample(val_src[i][1][0], ref_left_f16) for i in range(3)] == [0, spw, 2 * spw]
    _e_ev, e_au = load_maestro_entry_windows(val_src.entries[0], num_frames, sample_rate=sr, audio_duration=dur)
    assert [_locate_start_sample(e_au[i, 0].astype(np.float16), ref_left_f16) for i in range(3)] == [
        0,
        spw,
        2 * spw,
    ]
    _w_ev, w_au = load_maestro_window(val_src.entries[0], 1, num_frames, sample_rate=sr, audio_duration=dur)
    assert _locate_start_sample(w_au[0].astype(np.float16), ref_left_f16) == spw


def test_bouncer_random_crops_shift_audio_and_align_csv_targets_while_eval_stays_fixed(tmp_path: Path):
    """Non-MAESTRO CSV/WAV training loader shifts window start_sample across epochs/seeds with exact
    note/pedal/finger-release alignment, while AudioToMidiDatasetLoader.load_samples (validation) stays fixed-grid.
    """
    bouncer_dir = tmp_path / "bouncer_crop"
    bouncer_dir.mkdir(parents=True, exist_ok=True)
    sr = 4000
    dur = 2.0  # spw = 8000
    spw = int(sr * dur)
    num_frames = 100  # dpf = 0.02s
    dpf = dur / float(num_frames)
    total_samples = 3 * spw  # 6.0s -> 3 windows

    ramp_l = np.linspace(-0.8, 0.8, total_samples, dtype=np.float32)
    ramp_r = np.linspace(0.7, -0.7, total_samples, dtype=np.float32)
    sf.write(str(bouncer_dir / "clip_0.wav"), np.stack([ramp_l, ramp_r], axis=1), sr, subtype="FLOAT")
    (bouncer_dir / "clip_0.csv").write_text(
        "time,duration,key,velocity\n"
        "0.40,0.35,60,96\n"
        "1.90,0.40,64,104\n"
        "3.88,0.35,67,90\n"
        "5.05,0.40,72,110\n",
        encoding="utf-8",
    )
    (bouncer_dir / "clip_0.pedal.csv").write_text(
        "time,duration,value\n"
        "0.55,0.95,1.0\n"
        "4.05,0.85,1.0\n",
        encoding="utf-8",
    )

    # Validation path (`load_samples` without `random_crop_seed`) must cut exact {0, 8000, 16000} grid
    fixed_ev, fixed_au, _ = AudioToMidiDatasetLoader.load_samples(
        bouncer_dir, num_frames, ["clip_0"], sr, dur, skip_cache=True, apply_sustain=True
    )
    assert fixed_au.shape == (3, 2, spw)

    norm_full = AudioToMidiDatasetLoader._normalize_stereo_f16_roundtrip(
        np.stack([ramp_l, ramp_r], axis=0)
    )
    ref_left_f16 = norm_full[0].astype(np.float16)
    assert [_locate_start_sample(fixed_au[i, 0].astype(np.float16), ref_left_f16) for i in range(3)] == [
        0,
        spw,
        2 * spw,
    ]

    raw_notes, pedals, has_pedal = parse_events_csv(
        bouncer_dir / "clip_0.csv", bouncer_dir / "clip_0.pedal.csv"
    )
    ext_notes = sustain_extend_notes(raw_notes, pedals)

    # Training loader (`create_dataset_loader`) shifts crop offsets across epochs & aligns CSV targets!
    num_epochs = 8
    loader = create_dataset_loader(
        dataset_dir=bouncer_dir,
        batch_size=3,
        num_workers=0,
        num_epochs=num_epochs,
        sample_rate=sr,
        duration=dur,
        output_divisions=num_frames,
        seed=17,
        mini_batch_size=1,
        apply_sustain=True,
        include_finger_release=True,
        window_shuffle_buffer_size=1,  # preserve epoch grouping for direct per-split inspection
    )
    batches = list(loader)
    assert len(batches) == num_epochs

    observed_starts: list[int] = []
    for ev_b, au_b in batches:
        assert ev_b.shape == (3, num_frames, PACKED_TARGET_WITH_KEY_RELEASE_DIM)
        assert au_b.shape == (3, 2, spw)
        for i in range(3):
            s0 = _locate_start_sample(au_b[i, 0], ref_left_f16)
            assert 0 <= s0 <= total_samples - spw
            observed_starts.append(s0)
            np.testing.assert_array_equal(au_b[i], norm_full[:, s0 : s0 + spw].astype(np.float16))

            win_start_sec = float(s0) / float(sr)
            s_grid = (s0, sr, spw)
            exp_primary = build_factored_targets(
                ext_notes,
                num_frames=num_frames,
                duration_per_frame=dpf,
                pedals=pedals,
                has_pedal=has_pedal,
                window_start_sec=win_start_sec,
                valid_frames=num_frames,
                sample_grid=s_grid,
            )
            exp_raw = build_factored_targets(
                raw_notes,
                num_frames=num_frames,
                duration_per_frame=dpf,
                pedals=pedals,
                has_pedal=has_pedal,
                window_start_sec=win_start_sec,
                valid_frames=num_frames,
                sample_grid=s_grid,
            )
            exp_620 = np.concatenate(
                [exp_primary, exp_raw[:, OFFSET_SLICE], exp_raw[:, FRAME_SLICE]], axis=-1
            ).astype(np.float16)
            np.testing.assert_array_equal(ev_b[i], exp_620)

    # First & final splits visit BOTH exact clip boundaries AND shifted interior offsets, and phases vary!
    split0_starts = [observed_starts[3 * ep] for ep in range(num_epochs)]
    split2_starts = [observed_starts[3 * ep + 2] for ep in range(num_epochs)]
    assert 0 in split0_starts and any(s > 0 for s in split0_starts)
    assert (2 * spw) in split2_starts and any(s < 2 * spw for s in split2_starts)
    assert len(set(split2_starts)) >= 3
    assert any((s % 80) != 0 for s in observed_starts)

    # Cross-language SHA-256 golden test vectors shared with Rust `rust-plugins/src/python.rs`
    golden = [
        ((42, 0, 0, 480_000, 80_000), (31_374, 80_000)),
        ((42, 0, 1, 480_000, 80_000), (77_095, 80_000)),
        ((42, 0, 5, 480_000, 80_000), (400_000, 80_000)),
        ((137, 7, 2, 480_000, 80_000), (186_369, 80_000)),
        ((999, 3, 5, 480_000, 80_000), (366_934, 80_000)),
        ((12_345, 1, 0, 21_500, 8_000), (0, 8_000)),
        ((12_345, 1, 2, 21_500, 8_000), (13_500, 8_000)),
    ]
    for args_tuple, expected in golden:
        assert derive_crop_start_sample(*args_tuple) == expected

    # Verify symmetric ~50% boundary coverage on first (0) and last (max_start) splits
    s0_samples = [derive_crop_start_sample(sd, 0, 0, 24_000, 8_000)[0] for sd in range(200)]
    s2_samples = [derive_crop_start_sample(sd, 0, 2, 24_000, 8_000)[0] for sd in range(200)]
    frac_zero = sum(s == 0 for s in s0_samples) / 200.0
    frac_end = sum(s == 16_000 for s in s2_samples) / 200.0
    assert 0.35 <= frac_zero <= 0.65
    assert 0.35 <= frac_end <= 0.65

    # Also verify derive_crop_start_sample clamping on short / exact / fractional lengths
    assert derive_crop_start_sample(42, 0, 0, 5000, 8000) == (0, 5000)
    assert derive_crop_start_sample(42, 0, 0, 8000, 8000) == (0, 8000)
    for seed in range(25):
        s_mid, c_mid = derive_crop_start_sample(seed, 3, 2, 21_500, 8000)
        assert c_mid == 8000
        assert 0 <= s_mid <= 21_500 - 8000


def test_sample_grid_exact_boundaries_short_clip_aac_crop_and_empty_dir(
    tmp_path: Path, monkeypatch
):
    """Verify zero-ULP sample_grid boundaries, exact integer ceiling backing frames on short clips,
    non-soundfile (.aac) random-crop support without double normalization, and empty-dir ValueError.
    """
    from labels import VELOCITY_MASK_SLICE

    # 1) Exact half-open upper window bound: start_sample=2192, sr=16000, spw=80000 -> end sample 82192 = 5.137s.
    #    An onset at 5.137s lies strictly AT window_end and must NOT leak into velocity_mask!
    key_c4 = 60 - 21
    t_upper = build_factored_targets(
        [NoteEvent(onset_sec=5.137, offset_sec=5.200, key=key_c4, velocity=100.0 / 127.0)],
        num_frames=250,
        duration_per_frame=0.02,
        window_start_sec=2192.0 / 16000.0,
        valid_frames=250,
        sample_grid=(2192, 16000, 80000),
    )
    assert float(np.sum(t_upper[:, VELOCITY_MASK_SLICE])) == 0.0

    # 2) Exact half-frame midpoint rounding: start_sample=16, sr=16000, onset=0.011s (176 samples) ->
    #    (176 - 16) * 250 / 80000 == 0.5 exact -> half-up rounds to frame 1 (not 0).
    t_half = build_factored_targets(
        [NoteEvent(onset_sec=0.011, offset_sec=0.100, key=key_c4, velocity=100.0 / 127.0)],
        num_frames=250,
        duration_per_frame=0.02,
        window_start_sec=16.0 / 16000.0,
        valid_frames=250,
        sample_grid=(16, 16000, 80000),
    )
    assert t_half[0, VELOCITY_MASK_SLICE.start + key_c4] == 0.0
    assert t_half[1, VELOCITY_MASK_SLICE.start + key_c4] == 1.0

    # 3) Exact integer ceiling backing frames: 40,640 samples in 80,000-sample / 250-frame window
    #    is 127 frames exact (`40,640 * 250 / 80,000 == 127`), so frame 127 must be masked out!
    short_dir = tmp_path / "short_40640"
    short_dir.mkdir(parents=True, exist_ok=True)
    sf.write(
        str(short_dir / "short.wav"),
        np.full((40_640, 2), 0.25, dtype=np.float32),
        16_000,
        subtype="FLOAT",
    )
    (short_dir / "short.csv").write_text(
        "time,duration,key,velocity,event_type\n2.540,0.100,60,100,note\n",
        encoding="utf-8",
    )
    short_ev, short_au, _ = AudioToMidiDatasetLoader.load_samples(
        short_dir, 250, ["short"], 16_000, 5.0, random_crop_seed=7
    )
    assert short_ev.shape == (1, 250, PACKED_TARGET_DIM)
    assert short_au.shape == (1, 2, 80_000)
    assert short_ev[0, 126, PEDAL_MASK_INDEX] == 1.0
    assert short_ev[0, 127, PEDAL_MASK_INDEX] == 0.0
    assert short_ev[0, 127, VELOCITY_MASK_SLICE.start + key_c4] == 0.0

    # 4) Non-soundfile (.aac) random crop via `modelutil.load_full_audio` without double normalization
    aac_dir = tmp_path / "aac_crop"
    aac_dir.mkdir(parents=True, exist_ok=True)
    (aac_dir / "clip_aac.aac").write_bytes(b"fake-aac-header")
    (aac_dir / "clip_aac.csv").write_text(
        "time,duration,key,velocity\n0.50,0.30,60,90\n2.20,0.30,64,100\n",
        encoding="utf-8",
    )
    # Pre-normalized stereo buffer whose RMS != 1.0 (e.g. amplitude 0.2) so double-normalization would scale by ~5x!
    aac_sr = 4000
    aac_spw = 8000
    aac_total = 24_000
    pre_norm_stereo = np.stack(
        [
            np.linspace(-0.2, 0.2, aac_total, dtype=np.float32),
            np.linspace(0.2, -0.2, aac_total, dtype=np.float32),
        ],
        axis=0,
    )
    import audio_to_midi_dataset

    monkeypatch.setattr(
        audio_to_midi_dataset.modelutil,
        "load_full_audio",
        lambda path, rate: pre_norm_stereo.copy(),
        raising=False,
    )
    monkeypatch.setattr(
        AudioToMidiDatasetLoader, "_preloaded_rust_supports_crop_seed", False
    )
    aac_ev, aac_au, _ = AudioToMidiDatasetLoader.load_samples(
        aac_dir, 100, ["clip_aac"], aac_sr, 2.0, random_crop_seed=42
    )
    assert aac_au.shape == (3, 2, aac_spw)
    aac_starts = [derive_crop_start_sample(42, 0, sp, aac_total, aac_spw)[0] for sp in range(3)]
    assert any(s != sp * aac_spw for sp, s in enumerate(aac_starts))  # shifted crop, not fixed-grid!
    for sp, exp_s in enumerate(aac_starts):
        np.testing.assert_allclose(
            aac_au[sp], pre_norm_stereo[:, exp_s : exp_s + aac_spw], atol=1e-6
        )
    assert aac_ev.shape == (3, 100, PACKED_TARGET_DIM)

    # 5) Empty dataset directory raises ValueError immediately instead of hanging in infinite loop
    empty_dir = tmp_path / "empty_synth_dir"
    empty_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(ValueError, match="No audio/CSV samples found"):
        create_dataset_loader(
            dataset_dir=empty_dir,
            batch_size=4,
            num_workers=0,
            num_epochs=1,
            sample_rate=4000,
            duration=2.0,
            output_divisions=100,
        )


# ---------------------------------------------------------------------------
# 2. Global Cross-Clip Window-Level Shuffling in Non-MAESTRO Synthetic Half
# ---------------------------------------------------------------------------


def test_non_maestro_synthetic_loader_shuffles_windows_globally_across_clips(
    tmp_path: Path, monkeypatch
):
    """Multi-window synthetic clips (e.g. 6 windows per 30s clip) must be shuffled across clips
    into diverse batches rather than streaming consecutive windows from the same clip into one batch.
    """
    num_clips = 16
    windows_per_clip = 6  # 16 * 6 = 96 windows total
    sample_len = 32
    num_frames = 4
    names = [f"clip_{i:03d}" for i in range(num_clips)]

    monkeypatch.setattr(
        AudioToMidiDatasetLoader,
        "load_sample_names",
        classmethod(lambda cls, d: list(names)),
    )

    def fake_load_events_and_audio(
        dataset_dir, samples, sr, dur, n_frames, skip_cache, apply_sustain=True, **kwargs
    ):
        au_list, ev_list, nm_list = [], [], []
        for s in samples:
            cid = int(s.split("_")[1])
            for w in range(windows_per_clip):
                # Unique float16-exact integer tag <= 2048: cid * 16 + w
                tag = float(cid * 16 + w)
                au_list.append(np.full((2, sample_len), tag, dtype=np.float32))
                ev_list.append(np.full((n_frames, MIDI_EVENT_VOCCAB_SIZE), tag, dtype=np.float32))
                nm_list.append(f"{s}+{w}")
        return au_list, ev_list, nm_list

    import audio_to_midi_dataset

    monkeypatch.setattr(
        audio_to_midi_dataset.modelutil,
        "load_events_and_audio",
        fake_load_events_and_audio,
        raising=False,
    )

    batch_size = 8
    batches = list(
        create_dataset_loader(
            dataset_dir=Path("/fake_synth"),
            batch_size=batch_size,
            num_workers=0,
            num_epochs=1,
            sample_rate=sample_len,
            duration=1.0,
            output_divisions=num_frames,
            seed=42,
            mini_batch_size=4,
            drop_remainder=False,
        )
    )
    # Exact bijection: all 96 windows emitted once across 12 batches of 8
    assert len(batches) == (num_clips * windows_per_clip) // batch_size
    all_tags: list[int] = []
    distinct_clips_per_batch: list[int] = []
    for ev, au in batches:
        assert ev.shape == (batch_size, num_frames, MIDI_EVENT_VOCCAB_SIZE)
        assert au.shape == (batch_size, 2, sample_len)
        np.testing.assert_array_equal(ev[:, 0, 0], au[:, 0, 0])
        tags = [int(x) for x in ev[:, 0, 0].tolist()]
        all_tags.extend(tags)
        clip_ids = {t // 16 for t in tags}
        distinct_clips_per_batch.append(len(clip_ids))
        # No batch of 8 should collapse to 1-2 sequential clips (previously <= 2 clips/batch!)
        assert len(clip_ids) >= 4

    assert sorted(all_tags) == sorted(
        cid * 16 + w for cid in range(num_clips) for w in range(windows_per_clip)
    )
    assert float(np.mean(distinct_clips_per_batch)) >= 6.0

    # Deterministic given seed, and differs across different seeds and across epoch 1 vs epoch 2
    batches_same_seed = list(
        create_dataset_loader(
            dataset_dir=Path("/fake_synth"),
            batch_size=batch_size,
            num_workers=0,
            num_epochs=1,
            sample_rate=sample_len,
            duration=1.0,
            output_divisions=num_frames,
            seed=42,
            mini_batch_size=4,
        )
    )
    for (e1, a1), (e2, a2) in zip(batches, batches_same_seed):
        np.testing.assert_array_equal(e1, e2)
        np.testing.assert_array_equal(a1, a2)

    batches_other_seed = list(
        create_dataset_loader(
            dataset_dir=Path("/fake_synth"),
            batch_size=batch_size,
            num_workers=0,
            num_epochs=1,
            sample_rate=sample_len,
            duration=1.0,
            output_divisions=num_frames,
            seed=137,
            mini_batch_size=4,
        )
    )
    assert not np.array_equal(batches[0][0], batches_other_seed[0][0])

    # Direct unit test of shuffle_and_rebatch_chunks memory independence (no buffer aliasing across yields)
    raw_chunks = [
        (
            np.broadcast_to(np.arange(c * 6, (c + 1) * 6, dtype=np.float16)[:, None], (6, 3)).copy(),
            np.broadcast_to(np.arange(c * 6, (c + 1) * 6, dtype=np.float16)[:, None], (6, 2)).copy(),
        )
        for c in range(10)
    ]
    yielded = list(
        shuffle_and_rebatch_chunks(
            iter(raw_chunks), batch_size=7, seed=99, buffer_size=16, drop_remainder=False
        )
    )
    assert [e.shape[0] for e, _ in yielded] == [7] * 8 + [4]
    flat_ids = np.concatenate([e[:, 0] for e, _ in yielded], axis=0)
    assert sorted(int(x) for x in flat_ids.tolist()) == list(range(60))

    # Long-clip stress check (2 clips x 30 windows = 60 windows in one mini-batch, buffer_size=16):
    # within-chunk window permutation ensures batch 0 already mixes windows from BOTH long clips!
    monkeypatch.setattr(
        AudioToMidiDatasetLoader,
        "load_sample_names",
        classmethod(lambda cls, d: ["long_000", "long_001"]),
    )

    def fake_long_clips(
        dataset_dir, samples, sr, dur, n_frames, skip_cache, apply_sustain=True, **kwargs
    ):
        au_list, ev_list, nm_list = [], [], []
        for s in samples:
            cid = int(s.split("_")[1])
            for w in range(30):
                tag = float(cid * 64 + w)
                au_list.append(np.full((2, sample_len), tag, dtype=np.float32))
                ev_list.append(np.full((n_frames, MIDI_EVENT_VOCCAB_SIZE), tag, dtype=np.float32))
                nm_list.append(f"{s}+{w}")
        return au_list, ev_list, nm_list

    monkeypatch.setattr(
        audio_to_midi_dataset.modelutil,
        "load_events_and_audio",
        fake_long_clips,
        raising=False,
    )
    long_b0_ev, _ = next(
        create_dataset_loader(
            dataset_dir=Path("/fake_long_synth"),
            batch_size=8,
            num_workers=0,
            num_epochs=1,
            sample_rate=sample_len,
            duration=1.0,
            output_divisions=num_frames,
            seed=42,
            mini_batch_size=2,
            window_shuffle_buffer_size=16,
        )
    )
    long_b0_clips = {int(x) // 64 for x in long_b0_ev[:, 0, 0].tolist()}
    assert long_b0_clips == {0, 1}


# ---------------------------------------------------------------------------
# 3. Optimizer State Save & Exact Restore (Muon, NorMuon, AdamW) + Legacy/Switch Fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("optimizer_name", ["muon", "normuon", "adamw"])
def test_opt_state_save_and_exact_restore_matches_uninterrupted_training(
    tmp_path: Path, optimizer_name: str
):
    """Saving at step 2 and resuming steps 3..4 with restored `opt_state` must match an
    uninterrupted 4-step run for `muon`, `normuon`, and `adamw` (including EMA weights).
    """
    cfg = _tiny_config()
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 128)
    device_mesh = mesh_utils.create_device_mesh((len(jax.devices()),))
    mesh = Mesh(device_mesh, axis_names=("batch",))
    sharding = NamedSharding(mesh, PartitionSpec())

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    init_keys = jnp.stack([jax.random.key(11)])

    # 4 deterministic distinct batches so momentum / 2nd-moment state actively steers step 3..4
    batches = []
    for i in range(4):
        ev = np.zeros((2, 20, PACKED_TARGET_DIM), dtype=np.float32)
        ev[:, (2 * i) % 15 : (2 * i) % 15 + 4, FRAME_SLICE.start + 30 + i] = 1.0
        ev[:, :, PEDAL_MASK_INDEX] = 1.0
        au = np.random.default_rng(500 + i).normal(scale=0.2, size=(2, 2, 100)).astype(np.float32)
        batches.append((ev, au))

    # Derive the exact step-2 post-loop PRNG key (train() splits `step_key, key = jax.random.split(key)` per step)
    root_key = jax.random.PRNGKey(777)
    key_after_2 = root_key
    for _ in range(2):
        _, key_after_2 = jax.random.split(key_after_2)

    # 1) Uninterrupted 4-step run
    m_full, s_full = make_ens(init_keys)
    m_full = change_fp_precision(m_full, dtype=jnp.float32)
    tx_full, lr_full = setup_optimizers(1e-3, 0.005, warmup_steps=1, num_steps=4, optimizer=optimizer_name)
    opt_full = eqx.filter_vmap(lambda m: tx_full.init(eqx.filter(m, eqx.is_inexact_array)))(m_full)

    ckpt_full_dir = tmp_path / f"full_{optimizer_name}"
    mgr_full = create_training_checkpoint_manager(
        ckpt_full_dir,
        active_config=cfg,
        options=build_checkpoint_manager_options(checkpoint_every=4, max_checkpoints_to_keep=2),
        item_names=("params", "state", "ema_params", "ema_state"),
    )
    m_full_out, _, opt_full_out = train_module.train(
        summary_writer=_NoopWriter(),
        model_ensemble=m_full,
        state_ensemble=s_full,
        tx=tx_full,
        data_loader=iter(batches),
        opt_state_ensemble=opt_full,
        checkpoint_manager=mgr_full,
        learning_rate_schedule=lr_full,
        device_mesh=device_mesh,
        num_model_output_frames=20,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=2,
        num_steps=4,
        print_every=100,
        testset_loss_every=100,
        key=root_key,
        ema_decay=0.99,
        attention_implementation="xla",
    )
    mgr_full.wait_until_finished()

    # 2) Run steps 1..2, save checkpoint with `opt_state`, then restore & resume steps 3..4
    ckpt_res_dir = tmp_path / f"resume_{optimizer_name}"
    m_part1, s_part1 = make_ens(init_keys)
    m_part1 = change_fp_precision(m_part1, dtype=jnp.float32)
    tx_1, lr_1 = setup_optimizers(1e-3, 0.005, warmup_steps=1, num_steps=4, optimizer=optimizer_name)
    opt_part1 = eqx.filter_vmap(lambda m: tx_1.init(eqx.filter(m, eqx.is_inexact_array)))(m_part1)
    mgr_1 = create_training_checkpoint_manager(
        ckpt_res_dir,
        active_config=cfg,
        options=build_checkpoint_manager_options(checkpoint_every=2, max_checkpoints_to_keep=3),
        item_names=("params", "state", "opt_state", "ema_params", "ema_state"),
    )
    train_module.train(
        summary_writer=_NoopWriter(),
        model_ensemble=m_part1,
        state_ensemble=s_part1,
        tx=tx_1,
        data_loader=iter(batches[:2]),
        opt_state_ensemble=opt_part1,
        checkpoint_manager=mgr_1,
        learning_rate_schedule=lr_1,
        device_mesh=device_mesh,
        num_model_output_frames=20,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=2,
        num_steps=2,
        print_every=100,
        testset_loss_every=100,
        key=root_key,
        ema_decay=0.99,
        attention_implementation="xla",
    )
    mgr_1.wait_until_finished()
    assert checkpoint_has_item(ckpt_res_dir, 2, "opt_state")

    # Fresh model & fresh opt_state template on resume
    m_fresh, s_fresh = make_ens(jnp.stack([jax.random.key(999)]))
    m_fresh = change_fp_precision(m_fresh, dtype=jnp.float32)
    tx_2, lr_2 = setup_optimizers(1e-3, 0.005, warmup_steps=1, num_steps=4, optimizer=optimizer_name)
    opt_template = eqx.filter_vmap(lambda m: tx_2.init(eqx.filter(m, eqx.is_inexact_array)))(m_fresh)

    mgr_2 = create_training_checkpoint_manager(
        ckpt_res_dir,
        active_config=cfg,
        options=build_checkpoint_manager_options(checkpoint_every=2, max_checkpoints_to_keep=3),
        item_names=("params", "state", "opt_state", "ema_params", "ema_state"),
        existing_step=2,
    )
    restored_m, restored_s, restored_ema, restored_ema_step = restore_training_checkpoint(
        mgr_2, ckpt_res_dir, 2, m_fresh, s_fresh, sharding, ema_decay=0.99
    )
    restored_opt, restored_ok = restore_optimizer_state(
        mgr_2, ckpt_res_dir, 2, opt_template, sharding, fallback_schedule_counts=[2]
    )
    assert restored_ok is True
    assert extract_optimizer_update_count(restored_opt, 0) == 2

    m_res_out, _, opt_res_out = train_module.train(
        summary_writer=_NoopWriter(),
        model_ensemble=restored_m,
        state_ensemble=restored_s,
        tx=tx_2,
        data_loader=iter(batches[2:]),
        opt_state_ensemble=restored_opt,
        checkpoint_manager=mgr_2,
        learning_rate_schedule=lr_2,
        device_mesh=device_mesh,
        num_model_output_frames=20,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=2,
        num_steps=4,
        print_every=100,
        testset_loss_every=100,
        key=key_after_2,
        ema_decay=0.99,
        ema_params_ensemble=restored_ema,
        ema_step_ensemble=restored_ema_step,
        attention_implementation="xla",
    )
    mgr_2.wait_until_finished()

    # Exact step-4 parity across model params, opt_state leaves, AND saved EMA params!
    full_leaves = jax.tree_util.tree_leaves(eqx.filter(m_full_out, eqx.is_inexact_array))
    res_leaves = jax.tree_util.tree_leaves(eqx.filter(m_res_out, eqx.is_inexact_array))
    for a, b in zip(full_leaves, res_leaves):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-6)

    for a, b in zip(jax.tree_util.tree_leaves(opt_full_out), jax.tree_util.tree_leaves(opt_res_out)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-6)

    _, _, full_ema_4, _ = restore_training_checkpoint(
        mgr_full, ckpt_full_dir, 4, m_fresh, s_fresh, sharding, ema_decay=0.99
    )
    _, _, res_ema_4, _ = restore_training_checkpoint(
        mgr_2, ckpt_res_dir, 4, m_fresh, s_fresh, sharding, ema_decay=0.99
    )
    for a, b in zip(jax.tree_util.tree_leaves(full_ema_4), jax.tree_util.tree_leaves(res_ema_4)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-6)


def test_opt_state_graceful_fallback_on_legacy_checkpoint_and_optimizer_switch(
    tmp_path: Path, capsys
):
    """Resuming a legacy checkpoint without `opt_state` OR switching optimizer (`muon` -> `normuon` / `adamw`)
    must log a clear warning, preserve the LR schedule step count, and continue training without crashing.
    """
    cfg = _tiny_config()
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 128)
    device_mesh = mesh_utils.create_device_mesh((len(jax.devices()),))
    mesh = Mesh(device_mesh, axis_names=("batch",))
    sharding = NamedSharding(mesh, PartitionSpec())

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    ens, st = make_ens(jnp.stack([jax.random.key(21)]))
    ens = change_fp_precision(ens, dtype=jnp.float32)

    # A) Legacy checkpoint saved WITHOUT `opt_state` (e.g. s42/checkpoints/120000)
    legacy_dir = tmp_path / "legacy_no_opt_state"
    legacy_mgr = ocp.CheckpointManager(
        legacy_dir,
        item_names=("params", "state"),
        metadata={"model": cfg},
    )
    legacy_mgr.save(
        10,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(eqx.filter(ens, eqx.is_inexact_array)),
            state=ocp.args.StandardSave(st),
        ),
    )
    legacy_mgr.wait_until_finished()
    assert not checkpoint_has_item(legacy_dir, 10, "opt_state")

    tx_nm, lr_nm = setup_optimizers(1e-3, 0.005, warmup_steps=2, num_steps=20, optimizer="normuon")
    opt_nm_template = eqx.filter_vmap(lambda m: tx_nm.init(eqx.filter(m, eqx.is_inexact_array)))(ens)

    capsys.readouterr()
    fallback_opt, ok_legacy = restore_optimizer_state(
        legacy_mgr,
        legacy_dir,
        10,
        opt_nm_template,
        sharding,
        fallback_schedule_counts=[10],
    )
    out_legacy = capsys.readouterr().out
    assert ok_legacy is False
    assert "WARNING:" in out_legacy and "no 'opt_state'" in out_legacy
    assert extract_optimizer_update_count(fallback_opt, 0) == 10

    # B) Checkpoint saved WITH `muon` `opt_state`, resumed with `normuon` (and `adamw`)
    muon_dir = tmp_path / "muon_ckpt"
    tx_muon, _ = setup_optimizers(1e-3, 0.005, warmup_steps=2, num_steps=20, optimizer="muon")
    opt_muon = eqx.filter_vmap(lambda m: tx_muon.init(eqx.filter(m, eqx.is_inexact_array)))(ens)
    mgr_muon = create_training_checkpoint_manager(
        muon_dir,
        active_config=cfg,
        options=build_checkpoint_manager_options(checkpoint_every=5, max_checkpoints_to_keep=2),
        item_names=("params", "state", "opt_state"),
    )
    ev = np.zeros((2, 20, PACKED_TARGET_DIM), dtype=np.float32)
    ev[:, :, PEDAL_MASK_INDEX] = 1.0
    au = np.random.default_rng(7).normal(scale=0.1, size=(2, 2, 100)).astype(np.float32)
    train_module.train(
        summary_writer=_NoopWriter(),
        model_ensemble=ens,
        state_ensemble=st,
        tx=tx_muon,
        data_loader=iter([(ev, au)] * 5),
        opt_state_ensemble=opt_muon,
        checkpoint_manager=mgr_muon,
        learning_rate_schedule=lr_nm,
        device_mesh=device_mesh,
        num_model_output_frames=20,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=2,
        num_steps=5,
        print_every=100,
        testset_loss_every=100,
        key=jax.random.PRNGKey(3),
        attention_implementation="xla",
    )
    mgr_muon.wait_until_finished()
    assert checkpoint_has_item(muon_dir, 5, "opt_state")

    capsys.readouterr()
    resume_counts = extract_checkpoint_schedule_counts(mgr_muon, 5, ensemble_size=1)
    assert resume_counts == [5]
    switched_opt, ok_switch = restore_optimizer_state(
        mgr_muon,
        muon_dir,
        5,
        opt_nm_template,
        sharding,
        fallback_schedule_counts=resume_counts,
    )
    out_switch = capsys.readouterr().out
    assert ok_switch is False
    assert "WARNING:" in out_switch and "incompatible" in out_switch
    assert extract_optimizer_update_count(switched_opt, 0) == 5
    assert jax.tree_util.tree_structure(switched_opt) == jax.tree_util.tree_structure(opt_nm_template)

    # Confirm resumed NorMuon training steps 6..7 execute cleanly from restored step-5 params!
    fresh_ens, fresh_st = make_ens(jnp.stack([jax.random.key(999)]))
    fresh_ens = change_fp_precision(fresh_ens, dtype=jnp.float32)
    restored_ens_5, restored_st_5, _, _ = restore_training_checkpoint(
        mgr_muon, muon_dir, 5, fresh_ens, fresh_st, sharding
    )
    trained_nm, _, _ = train_module.train(
        summary_writer=_NoopWriter(),
        model_ensemble=restored_ens_5,
        state_ensemble=restored_st_5,
        tx=tx_nm,
        data_loader=iter([(ev, au)] * 2),
        opt_state_ensemble=switched_opt,
        checkpoint_manager=mgr_muon,
        learning_rate_schedule=lr_nm,
        device_mesh=device_mesh,
        num_model_output_frames=20,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=2,
        num_steps=7,
        print_every=100,
        testset_loss_every=100,
        key=jax.random.PRNGKey(4),
        attention_implementation="xla",
    )
    mgr_muon.wait_until_finished()
    assert 7 in mgr_muon.all_steps()
    restored_nm_7, ok_nm_7 = restore_optimizer_state(
        mgr_muon, muon_dir, 7, opt_nm_template, sharding
    )
    assert ok_nm_7 is True
    assert extract_optimizer_update_count(restored_nm_7, 0) == 7
    assert all(
        bool(np.all(np.isfinite(np.asarray(x))))
        for x in jax.tree_util.tree_leaves(eqx.filter(trained_nm, eqx.is_inexact_array))
    )

    # Also verify `sharding=None` unsharded restore AND switching Muon/NorMuon -> AdamW fallback
    unsharded_nm_7, ok_unsharded = restore_optimizer_state(
        mgr_muon, muon_dir, 7, opt_nm_template, None
    )
    assert ok_unsharded is True
    for a, b in zip(
        jax.tree_util.tree_leaves(restored_nm_7), jax.tree_util.tree_leaves(unsharded_nm_7)
    ):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    tx_aw, _ = setup_optimizers(1e-3, 0.005, warmup_steps=2, num_steps=20, optimizer="adamw")
    opt_aw_template = eqx.filter_vmap(lambda m: tx_aw.init(eqx.filter(m, eqx.is_inexact_array)))(ens)
    switched_aw, ok_aw = restore_optimizer_state(
        mgr_muon, muon_dir, 5, opt_aw_template, None, fallback_schedule_counts=[5]
    )
    assert ok_aw is False
    assert extract_optimizer_update_count(switched_aw, 0) == 5

    # C) Unrestricted `ocp.CheckpointManager(dir)` created WITHOUT `item_names` must also save & restore `opt_state`!
    unrestricted_dir = tmp_path / "unrestricted_mgr"
    unrestricted_mgr = ocp.CheckpointManager(
        unrestricted_dir,
        options=ocp.CheckpointManagerOptions(save_interval_steps=1, max_to_keep=2),
    )
    ens_u, st_u = make_ens(jnp.stack([jax.random.key(41)]))
    ens_u = change_fp_precision(ens_u, dtype=jnp.float32)
    opt_u = eqx.filter_vmap(lambda m: tx_nm.init(eqx.filter(m, eqx.is_inexact_array)))(ens_u)
    train_module.train(
        summary_writer=_NoopWriter(),
        model_ensemble=ens_u,
        state_ensemble=st_u,
        tx=tx_nm,
        data_loader=iter([(ev, au)]),
        opt_state_ensemble=opt_u,
        checkpoint_manager=unrestricted_mgr,
        learning_rate_schedule=lr_nm,
        device_mesh=device_mesh,
        num_model_output_frames=20,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=2,
        num_steps=1,
        print_every=100,
        testset_loss_every=100,
        key=jax.random.PRNGKey(8),
        attention_implementation="xla",
    )
    unrestricted_mgr.wait_until_finished()
    assert checkpoint_has_item(unrestricted_dir, 1, "opt_state")
    rest_u, ok_u = restore_optimizer_state(
        unrestricted_mgr, unrestricted_dir, 1, opt_nm_template, None
    )
    assert ok_u is True
    assert extract_optimizer_update_count(rest_u, 0) == 1


# ---------------------------------------------------------------------------
# 4. Validation Preserves Float32 Audio Into STFT (Zero BF16 Pre-STFT Truncation)
# ---------------------------------------------------------------------------


def test_validation_and_diag_preserve_float32_audio_into_stft(monkeypatch):
    """`compute_testset_loss_individual` and `compute_and_record_diag` must feed `float32`
    waveform audio into `OutputSequenceGenerator.dft_stem` without BF16 pre-STFT truncation.
    """
    cfg = _tiny_config()
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 128)
    device_mesh = mesh_utils.create_device_mesh((len(jax.devices()),))
    _, _, batch_sharding = train_module.create_training_shardings(device_mesh)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    model_ens, state_ens = make_ens(jnp.stack([jax.random.key(5)]))
    model_ens = change_fp_precision(model_ens, dtype=jnp.float32)

    seen_stem_dtypes: list[jnp.dtype] = []
    orig_stem_call = model_ens.dft_stem.__class__.__call__

    def spy_stem_call(self, samples, *args, **kwargs):
        seen_stem_dtypes.append(jnp.dtype(samples.dtype))
        return orig_stem_call(self, samples, *args, **kwargs)

    monkeypatch.setattr(model_ens.dft_stem.__class__, "__call__", spy_stem_call)

    # Base constant 1.0 + sub-BF16-ULP sine wave (`2^-10 = 0.0009765625`, whereas BF16 ULP at 1.0 is `2^-7 = 0.0078125`!).
    # Under the old BF16-before-STFT cast, `1.0 + 2^-10 * sin(...)` collapsed to a flat DC constant `1.0`!
    t = np.arange(100, dtype=np.float32) / 1600.0
    fine_sine = (2.0 ** -10) * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    audio_base = np.ones((1, 2, 100), dtype=np.float32)
    audio_fine = (audio_base + fine_sine[None, None, :]).astype(np.float32)
    # Confirm BF16 cast would completely erase `fine_sine`
    assert jnp.array_equal(
        jnp.asarray(audio_base, dtype=jnp.bfloat16),
        jnp.asarray(audio_fine, dtype=jnp.bfloat16),
    )

    events = np.zeros((1, 20, PACKED_TARGET_DIM), dtype=np.float32)
    events[:, 5:10, FRAME_SLICE.start + 39] = 1.0
    events[:, :, PEDAL_MASK_INDEX] = 1.0

    # Patch load_test_set + detailed_event_loss so compute_testset_loss_individual runs purely on our waveforms
    class _StubDetailed:
        hit_rate = 1.0
        full_diff = 0.0
        phantom_notes_diff = 0.0
        missed_notes_diff = 0.0
        mir_eval_metrics = None
        visualization = None

    monkeypatch.setattr(train_module, "detailed_event_loss", lambda *a, **kw: _StubDetailed())

    monkeypatch.setattr(
        train_module,
        "load_test_set",
        lambda *a, **kw: [("base", audio_base, events), ("fine", audio_fine, events)],
    )
    res = train_module.compute_testset_loss_individual(
        model_ens,
        state_ens,
        rope,
        Path("/nonexistent_val_dir"),
        20,
        jax.random.PRNGKey(0),
        batch_sharding,
        attention_implementation="xla",
    )
    assert seen_stem_dtypes and all(dt == jnp.float32 for dt in seen_stem_dtypes)
    # Because float32 audio reaches the STFT intact, the sub-BF16 220 Hz sine alters STFT bins & loss!
    assert float(res["base"]["loss"][0]) != float(res["fine"]["loss"][0])

    # Also verify `compute_and_record_diag(..., forward_dtype=jnp.bfloat16)` preserves float32 into dft_stem
    seen_stem_dtypes.clear()
    compute_and_record_diag(
        step=1,
        model_ensemble=model_ens,
        state_ensemble=state_ens,
        audio=jnp.asarray(audio_fine),
        events=jnp.asarray(events),
        rope_freqs=rope,
        monitoring_state=MonitoringState.create(),
        config=MonitoringConfig(),
        forward_dtype=jnp.bfloat16,
    )
    assert seen_stem_dtypes and all(dt == jnp.float32 for dt in seen_stem_dtypes)


# ---------------------------------------------------------------------------
# 5. Final Step `num_steps` Always Saved + Dead No-Op JAX Context Managers Removed
# ---------------------------------------------------------------------------


def test_final_step_always_saved_when_not_on_save_interval_and_no_noop_ctx(
    tmp_path: Path,
):
    """Final step `num_steps` must ALWAYS be saved even when `mgr.should_save(num_steps)` is False
    (`(num_steps=3, checkpoint_every=2)` -> `[1, 2, 3]` and `(num_steps=3, checkpoint_every=5)` -> `[1, 3]`,
    where `3 % checkpoint_every != 0`); `train.py` must not contain bare unused
    `jax.threefry_partitionable` / `jax.default_matmul_precision` calls.
    """
    cfg = _tiny_config()
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 128)
    device_mesh = mesh_utils.create_device_mesh((len(jax.devices()),))
    mesh = Mesh(device_mesh, axis_names=("batch",))
    sharding = NamedSharding(mesh, PartitionSpec())

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    ev = np.zeros((2, 20, PACKED_TARGET_DIM), dtype=np.float32)
    ev[:, :, PEDAL_MASK_INDEX] = 1.0
    au = np.random.default_rng(19).normal(scale=0.1, size=(2, 2, 100)).astype(np.float32)

    for num_steps, checkpoint_every, expected_steps in [
        (3, 2, [1, 2, 3]),  # 3 % 2 != 0 -> step 1 (initial), step 2 (interval), + forced final step 3
        (3, 5, [1, 3]),     # 3 % 5 != 0 -> step 1 (initial) + forced final step 3
    ]:
        ens, st = make_ens(jnp.stack([jax.random.key(33)]))
        ens = change_fp_precision(ens, dtype=jnp.float32)
        tx, lr = setup_optimizers(1e-3, 0.005, warmup_steps=1, num_steps=num_steps, optimizer="muon")
        opt_st = eqx.filter_vmap(lambda m: tx.init(eqx.filter(m, eqx.is_inexact_array)))(ens)

        ckpt_dir = tmp_path / f"final_step_{num_steps}_every_{checkpoint_every}"
        mgr = create_training_checkpoint_manager(
            ckpt_dir,
            active_config=cfg,
            options=build_checkpoint_manager_options(
                checkpoint_every=checkpoint_every, max_checkpoints_to_keep=5
            ),
            item_names=("params", "state", "opt_state", "ema_params", "ema_state"),
        )

        trained_ens, _, _ = train_module.train(
            summary_writer=_NoopWriter(),
            model_ensemble=ens,
            state_ensemble=st,
            tx=tx,
            data_loader=iter([(ev, au)] * num_steps),
            opt_state_ensemble=opt_st,
            checkpoint_manager=mgr,
            learning_rate_schedule=lr,
            device_mesh=device_mesh,
            num_model_output_frames=20,
            rope_freqs=rope,
            testset_dirs={},
            minibatch_size=2,
            num_steps=num_steps,
            print_every=100,
            testset_loss_every=100,
            key=jax.random.PRNGKey(9),
            ema_decay=0.999,
            attention_implementation="xla",
        )
        mgr.wait_until_finished()

        assert mgr.all_steps() == expected_steps
        assert mgr.latest_step() == num_steps
        assert checkpoint_has_item(ckpt_dir, num_steps, "params")
        assert checkpoint_has_item(ckpt_dir, num_steps, "opt_state")
        assert checkpoint_has_item(ckpt_dir, num_steps, "ema_params")

        # Verify saved final-step params match the final returned model ensemble
        fresh_ens, fresh_st = make_ens(jnp.stack([jax.random.key(888)]))
        fresh_ens = change_fp_precision(fresh_ens, dtype=jnp.float32)
        rest_m, _, _, rest_ema_step = restore_training_checkpoint(
            mgr, ckpt_dir, num_steps, fresh_ens, fresh_st, sharding, ema_decay=0.999
        )
        assert int(rest_ema_step[0]) == num_steps
        for a, b in zip(
            jax.tree_util.tree_leaves(eqx.filter(trained_ens, eqx.is_inexact_array)),
            jax.tree_util.tree_leaves(eqx.filter(rest_m, eqx.is_inexact_array)),
        ):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    # AST check on train.py: no bare expression calls to jax.threefry_partitionable or jax.default_matmul_precision
    train_py_path = Path(train_module.__file__).resolve()
    tree = ast.parse(train_py_path.read_text(encoding="utf-8"), filename=str(train_py_path))
    forbidden_bare_calls = {"threefry_partitionable", "default_matmul_precision"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            func = node.value.func
            attr_name = func.attr if isinstance(func, ast.Attribute) else None
            assert attr_name not in forbidden_bare_calls, (
                f"Found dead bare context-manager call `{attr_name}(...)` in train.py:{node.lineno}"
            )


def test_final_step_nan_saves_last_valid_progress_and_skips_all_nan_or_readonly(
    tmp_path: Path,
):
    """If the final step hits a transient NaN after earlier unsaved valid updates, `train()` must
    still save the last valid model/EMA/opt_state at `num_steps`; whereas an all-NaN run with zero
    valid updates saves nothing, and a `read_only=True` CheckpointManager is never force-saved.
    """
    cfg = _tiny_config()
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 128)
    device_mesh = mesh_utils.create_device_mesh((len(jax.devices()),))
    mesh = Mesh(device_mesh, axis_names=("batch",))
    sharding = NamedSharding(mesh, PartitionSpec())

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    ev = np.zeros((2, 20, PACKED_TARGET_DIM), dtype=np.float32)
    ev[:, 3:7, FRAME_SLICE.start + 35] = 1.0
    ev[:, :, PEDAL_MASK_INDEX] = 1.0
    good_au = np.random.default_rng(71).normal(scale=0.2, size=(2, 2, 100)).astype(np.float32)
    nan_au = np.full((2, 2, 100), np.nan, dtype=np.float32)

    # 1) Steps 1..2 valid, step 3 NaN, checkpoint_every=10 -> step 1 (InitialSavePolicy) + step 3 (last valid = step 2!)
    ens1, st1 = make_ens(jnp.stack([jax.random.key(51)]))
    ens1 = change_fp_precision(ens1, dtype=jnp.float32)
    tx1, lr1 = setup_optimizers(1e-3, 0.005, warmup_steps=1, num_steps=3, optimizer="muon")
    opt1 = eqx.filter_vmap(lambda m: tx1.init(eqx.filter(m, eqx.is_inexact_array)))(ens1)

    partial_nan_dir = tmp_path / "partial_nan_final"
    mgr_partial = create_training_checkpoint_manager(
        partial_nan_dir,
        active_config=cfg,
        options=build_checkpoint_manager_options(checkpoint_every=10, max_checkpoints_to_keep=5),
        item_names=("params", "state", "opt_state", "ema_params", "ema_state"),
    )
    train_module.train(
        summary_writer=_NoopWriter(),
        model_ensemble=ens1,
        state_ensemble=st1,
        tx=tx1,
        data_loader=iter([(ev, good_au), (ev, good_au), (ev, nan_au)]),
        opt_state_ensemble=opt1,
        checkpoint_manager=mgr_partial,
        learning_rate_schedule=lr1,
        device_mesh=device_mesh,
        num_model_output_frames=20,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=2,
        num_steps=3,
        print_every=100,
        testset_loss_every=100,
        key=jax.random.PRNGKey(12),
        ema_decay=0.99,
        attention_implementation="xla",
    )
    mgr_partial.wait_until_finished()
    assert mgr_partial.all_steps() == [1, 3]

    fresh, fresh_st = make_ens(jnp.stack([jax.random.key(901)]))
    fresh = change_fp_precision(fresh, dtype=jnp.float32)
    rest_m3, _, _, rest_ema_step3 = restore_training_checkpoint(
        mgr_partial, partial_nan_dir, 3, fresh, fresh_st, sharding, ema_decay=0.99
    )
    # Step 3 skipped the NaN update and persisted step 2's valid state (ema_step == 2, finite weights)
    assert int(rest_ema_step3[0]) == 2
    assert all(
        bool(np.all(np.isfinite(np.asarray(x))))
        for x in jax.tree_util.tree_leaves(eqx.filter(rest_m3, eqx.is_inexact_array))
    )

    # 2) All steps NaN -> zero valid updates ever occurred -> nothing saved!
    ens2, st2 = make_ens(jnp.stack([jax.random.key(52)]))
    ens2 = change_fp_precision(ens2, dtype=jnp.float32)
    opt2 = eqx.filter_vmap(lambda m: tx1.init(eqx.filter(m, eqx.is_inexact_array)))(ens2)
    all_nan_dir = tmp_path / "all_nan_final"
    mgr_all_nan = create_training_checkpoint_manager(
        all_nan_dir,
        active_config=cfg,
        options=build_checkpoint_manager_options(checkpoint_every=10, max_checkpoints_to_keep=5),
        item_names=("params", "state", "opt_state", "ema_params", "ema_state"),
    )
    train_module.train(
        summary_writer=_NoopWriter(),
        model_ensemble=ens2,
        state_ensemble=st2,
        tx=tx1,
        data_loader=iter([(ev, nan_au), (ev, nan_au)]),
        opt_state_ensemble=opt2,
        checkpoint_manager=mgr_all_nan,
        learning_rate_schedule=lr1,
        device_mesh=device_mesh,
        num_model_output_frames=20,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=2,
        num_steps=2,
        print_every=100,
        testset_loss_every=100,
        key=jax.random.PRNGKey(13),
        ema_decay=0.99,
        attention_implementation="xla",
    )
    mgr_all_nan.wait_until_finished()
    assert mgr_all_nan.all_steps() == []

    # 3) Read-only CheckpointManager must not attempt force_final_save
    ro_mgr = ocp.CheckpointManager(
        partial_nan_dir,
        options=ocp.CheckpointManagerOptions(read_only=True),
    )
    ens3, st3 = make_ens(jnp.stack([jax.random.key(53)]))
    ens3 = change_fp_precision(ens3, dtype=jnp.float32)
    opt3 = eqx.filter_vmap(lambda m: tx1.init(eqx.filter(m, eqx.is_inexact_array)))(ens3)
    train_module.train(
        summary_writer=_NoopWriter(),
        model_ensemble=ens3,
        state_ensemble=st3,
        tx=tx1,
        data_loader=iter([(ev, good_au)] * 2),
        opt_state_ensemble=opt3,
        checkpoint_manager=ro_mgr,
        learning_rate_schedule=lr1,
        device_mesh=device_mesh,
        num_model_output_frames=20,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=2,
        num_steps=2,
        print_every=100,
        testset_loss_every=100,
        key=jax.random.PRNGKey(14),
        ema_decay=0.99,
        attention_implementation="xla",
    )
    assert ro_mgr.all_steps() == [1, 3]
