#!/usr/bin/env python3
"""Offline MAESTRO v3.0.0 pre-resampler for fast zero-resample training data loading.

Creates a mirror directory of a MAESTRO v3.0.0 dataset where:
- Metadata files (``maestro-v3.0.0.csv``, and ``maestro-v3.0.0.json`` if present) are copied.
- All ``.midi`` files are symlinked to the original dataset.
- Audio files for non-converted splits (by default ``validation`` and ``test``) are symlinked
  to the original 44.1/48 kHz WAVs so evaluation audio remains 100% untouched.
- Audio files for ``--splits`` (default ``train``) are resampled in parallel using the exact
  ``scipy.signal.resample_poly`` pipeline from ``maestro_dataset.py`` and written atomically as
  2-channel stereo 16-bit PCM WAV (``PCM_16``) at ``--sample-rate`` (default ``16000`` Hz).
- Every output WAV is verified (sample rate, 2 channels, frame count & duration within 1 frame),
  and a ``precompute_16k_manifest.json`` summary is written atomically.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maestro_dataset import (
    _frames_to_stereo,
    _resampled_length,
    find_maestro_metadata_file,
    load_maestro_metadata,
)

VALID_SPLITS = ("train", "validation", "test")
MANIFEST_SCHEMA_VERSION = 1


def parse_splits(raw_splits: Sequence[str]) -> Tuple[str, ...]:
    """Parse space- or comma-separated split names and validate against MAESTRO splits."""
    parsed: List[str] = []
    seen: Set[str] = set()
    for token in raw_splits:
        for part in str(token).split(","):
            name = part.strip()
            if not name:
                continue
            if name not in VALID_SPLITS:
                raise ValueError(
                    f"Invalid split {name!r}; expected one of {list(VALID_SPLITS)}"
                )
            if name not in seen:
                seen.add(name)
                parsed.append(name)
    if not parsed:
        raise ValueError("At least one split must be specified via --splits")
    return tuple(parsed)


def _atomic_symlink(target: Path, link_path: Path) -> bool:
    """Create or update a symlink atomically. Returns True if created/updated, False if already valid."""
    resolved_target = target.resolve()
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink():
        try:
            if link_path.resolve() == resolved_target:
                return False
        except OSError:
            pass
    tmp_link = link_path.parent / f".{link_path.name}.{os.getpid()}.{time.time_ns()}.symlink.tmp"
    try:
        os.symlink(str(resolved_target), str(tmp_link))
        os.replace(str(tmp_link), str(link_path))
        return True
    except Exception:
        if tmp_link.is_symlink() or tmp_link.exists():
            try:
                tmp_link.unlink()
            except OSError:
                pass
        raise


def _atomic_copy_file(src: Path, dst: Path) -> None:
    """Atomically copy ``src`` to ``dst`` via temp file in ``dst.parent``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(dst.parent),
            prefix=f".{dst.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            with open(src, "rb") as src_fh:
                shutil.copyfileobj(src_fh, tmp_fh)
        shutil.copystat(src, tmp_path)
        os.replace(str(tmp_path), str(dst))
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _verify_output_wav(
    wav_path: Path,
    *,
    expected_sr: int,
    expected_frames: int,
    src_frames: int,
    src_sr: int,
) -> Dict[str, object]:
    """Verify sample rate, 2-channel stereo PCM_16 layout, frame count, and duration within 1 frame."""
    info = sf.info(str(wav_path))
    out_sr = int(info.samplerate)
    out_ch = int(info.channels)
    out_frames = int(info.frames)
    out_subtype = str(info.subtype)

    if out_sr != int(expected_sr):
        raise ValueError(f"{wav_path}: sample rate mismatch (got {out_sr}, expected {expected_sr})")
    if out_ch != 2:
        raise ValueError(f"{wav_path}: channel count mismatch (got {out_ch}, expected 2)")
    if out_subtype != "PCM_16":
        raise ValueError(f"{wav_path}: subtype mismatch (got {out_subtype!r}, expected 'PCM_16')")
    if abs(out_frames - int(expected_frames)) > 1:
        raise ValueError(
            f"{wav_path}: frame count mismatch (got {out_frames}, expected {expected_frames} +/- 1)"
        )

    src_dur = float(src_frames) / float(src_sr) if src_sr > 0 else 0.0
    out_dur = float(out_frames) / float(out_sr) if out_sr > 0 else 0.0
    frame_tol = (1.0 / float(expected_sr)) + 1e-6
    if abs(out_dur - src_dur) > frame_tol:
        raise ValueError(
            f"{wav_path}: duration mismatch (got {out_dur:.6f}s, source {src_dur:.6f}s, tol {frame_tol:.6f}s)"
        )

    return {
        "samplerate": out_sr,
        "channels": out_ch,
        "subtype": out_subtype,
        "frames": out_frames,
        "duration_sec": out_dur,
        "size_bytes": int(wav_path.stat().st_size),
    }


def _convert_single_audio(
    src_audio_str: str,
    dst_audio_str: str,
    rel_audio: str,
    split: str,
    target_sr: int,
    resume: bool,
) -> Dict[str, object]:
    """Worker entrypoint: resample a single MAESTRO audio file to 2-ch PCM_16 WAV atomically."""
    src_audio = Path(src_audio_str)
    dst_audio = Path(dst_audio_str)
    src_info = sf.info(str(src_audio))
    src_sr = int(src_info.samplerate)
    src_frames = int(src_info.frames)
    expected_frames = _resampled_length(src_frames, src_sr, target_sr)

    if resume and dst_audio.exists() and not dst_audio.is_symlink():
        try:
            verified = _verify_output_wav(
                dst_audio,
                expected_sr=target_sr,
                expected_frames=expected_frames,
                src_frames=src_frames,
                src_sr=src_sr,
            )
            return {
                "rel_path": rel_audio,
                "split": split,
                "status": "skipped_resume",
                "src_sr": src_sr,
                "src_frames": src_frames,
                "expected_frames": expected_frames,
                **verified,
            }
        except Exception:
            # Corrupted or mismatched prior output; fall through and re-convert atomically.
            pass

    data, file_sr = sf.read(str(src_audio), dtype="float32", always_2d=True)
    stereo = _frames_to_stereo(data)

    if int(file_sr) != int(target_sr) and stereo.shape[1] > 0:
        gcd = math.gcd(int(file_sr), int(target_sr))
        up = int(target_sr) // gcd
        down = int(file_sr) // gcd
        left = resample_poly(stereo[0], up, down)
        right = resample_poly(stereo[1], up, down)
        stereo = np.stack([left, right], axis=0).astype(np.float32)

    # Clip to [-1, 1] before PCM_16 quantization to avoid wraparound on slight FIR overshoot.
    out_interleaved = np.clip(stereo.T, -1.0, 1.0).astype(np.float32, copy=False)

    dst_audio.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_audio.parent / f".{dst_audio.name}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        sf.write(
            str(tmp_path),
            out_interleaved,
            int(target_sr),
            format="WAV",
            subtype="PCM_16",
        )
        verified = _verify_output_wav(
            tmp_path,
            expected_sr=target_sr,
            expected_frames=expected_frames,
            src_frames=src_frames,
            src_sr=src_sr,
        )
        os.replace(str(tmp_path), str(dst_audio))
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return {
        "rel_path": rel_audio,
        "split": split,
        "status": "converted",
        "src_sr": src_sr,
        "src_frames": src_frames,
        "expected_frames": expected_frames,
        **verified,
    }


def precompute_maestro_16k(
    input_dir: Path,
    output_dir: Path,
    *,
    splits: Sequence[str] = ("train",),
    sample_rate: int = 16_000,
    workers: int = 16,
    resume: bool = False,
    quiet: bool = False,
) -> Dict[str, object]:
    """Pre-resample selected MAESTRO splits to ``sample_rate`` Hz stereo PCM_16 WAVs."""
    src_root = Path(input_dir).resolve()
    dst_root = Path(output_dir).resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"MAESTRO input directory does not exist: {src_root}")
    if src_root == dst_root:
        raise ValueError("input_dir and output_dir must be distinct directories")
    if int(sample_rate) <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if int(workers) <= 0:
        raise ValueError(f"workers must be positive, got {workers}")

    selected_splits = set(parse_splits(splits))
    meta_file = find_maestro_metadata_file(src_root)
    if meta_file is None:
        raise FileNotFoundError(
            f"No MAESTRO metadata CSV/JSON found in {src_root}"
        )

    dst_root.mkdir(parents=True, exist_ok=True)

    # Copy top-level metadata and documentation files atomically
    copied_metadata: List[str] = []
    for name in ("maestro-v3.0.0.csv", "maestro-v3.0.0.json", "LICENSE", "README"):
        candidate = src_root / name
        if candidate.is_file():
            _atomic_copy_file(candidate, dst_root / name)
            copied_metadata.append(name)
    if meta_file.name not in copied_metadata:
        _atomic_copy_file(meta_file, dst_root / meta_file.name)
        copied_metadata.append(meta_file.name)

    entries = load_maestro_metadata(src_root, split=None, metadata_file=meta_file)
    if not entries:
        raise ValueError(f"No entries found in MAESTRO metadata {meta_file}")

    t_start = time.perf_counter()
    symlinked_midi = 0
    symlinked_audio = 0
    convert_jobs: List[Tuple[str, str, str, str]] = []
    seen_audio_dsts: Set[Path] = set()

    for entry in entries:
        # Symlink MIDI file
        rel_midi = entry.midi_path.relative_to(src_root)
        _atomic_symlink(entry.midi_path, dst_root / rel_midi)
        symlinked_midi += 1

        rel_audio_src = entry.audio_path.relative_to(src_root)
        if entry.split in selected_splits:
            # Always emit .wav for converted splits so PCM_16 WAV matches metadata
            rel_audio_dst = rel_audio_src.with_suffix(".wav")
            dst_audio = dst_root / rel_audio_dst
            if dst_audio not in seen_audio_dsts:
                seen_audio_dsts.add(dst_audio)
                convert_jobs.append(
                    (str(entry.audio_path), str(dst_audio), str(rel_audio_dst), entry.split)
                )
        else:
            _atomic_symlink(entry.audio_path, dst_root / rel_audio_src)
            symlinked_audio += 1

    results: List[Dict[str, object]] = []
    effective_workers = min(int(workers), max(1, len(convert_jobs)))
    if not quiet:
        print(
            f"[precompute_maestro_16k] input={src_root} output={dst_root} "
            f"splits={sorted(selected_splits)} sr={sample_rate} "
            f"convert_jobs={len(convert_jobs)} symlinked_audio={symlinked_audio} "
            f"symlinked_midi={symlinked_midi} workers={effective_workers} resume={resume}",
            flush=True,
        )

    if effective_workers == 1 or len(convert_jobs) <= 1:
        for idx, (src_s, dst_s, rel_s, sp) in enumerate(convert_jobs, start=1):
            rec = _convert_single_audio(src_s, dst_s, rel_s, sp, int(sample_rate), bool(resume))
            results.append(rec)
            if not quiet and (idx % 50 == 0 or idx == len(convert_jobs)):
                print(f"  [{idx}/{len(convert_jobs)}] {rel_s} ({rec['status']})", flush=True)
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=effective_workers, mp_context=mp_ctx) as pool:
            futures = {
                pool.submit(
                    _convert_single_audio,
                    src_s,
                    dst_s,
                    rel_s,
                    sp,
                    int(sample_rate),
                    bool(resume),
                ): rel_s
                for src_s, dst_s, rel_s, sp in convert_jobs
            }
            done_count = 0
            for fut in as_completed(futures):
                rec = fut.result()
                results.append(rec)
                done_count += 1
                if not quiet and (done_count % 50 == 0 or done_count == len(convert_jobs)):
                    print(
                        f"  [{done_count}/{len(convert_jobs)}] {rec['rel_path']} ({rec['status']})",
                        flush=True,
                    )

    results.sort(key=lambda r: str(r["rel_path"]))
    converted_count = sum(1 for r in results if r["status"] == "converted")
    skipped_count = sum(1 for r in results if r["status"] == "skipped_resume")
    total_bytes = sum(int(r["size_bytes"]) for r in results)
    elapsed_sec = time.perf_counter() - t_start

    manifest: Dict[str, object] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "input_dir": str(src_root),
        "output_dir": str(dst_root),
        "target_sample_rate": int(sample_rate),
        "channels": 2,
        "subtype": "PCM_16",
        "splits_converted": sorted(selected_splits),
        "copied_metadata": copied_metadata,
        "counts": {
            "total_entries": len(entries),
            "converted": converted_count,
            "skipped_resume": skipped_count,
            "symlinked_audio": symlinked_audio,
            "symlinked_midi": symlinked_midi,
        },
        "total_converted_bytes": total_bytes,
        "elapsed_sec": round(elapsed_sec, 3),
        "files": results,
    }

    manifest_path = dst_root / "precompute_16k_manifest.json"
    tmp_manifest: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(dst_root),
            prefix=".precompute_16k_manifest.json.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_manifest = Path(tmp_fh.name)
            json.dump(manifest, tmp_fh, indent=2, sort_keys=True)
        os.replace(str(tmp_manifest), str(manifest_path))
    except Exception:
        if tmp_manifest is not None and tmp_manifest.exists():
            try:
                tmp_manifest.unlink()
            except OSError:
                pass
        raise

    if not quiet:
        gib = total_bytes / (1024.0 ** 3)
        print(
            f"[precompute_maestro_16k] Done in {elapsed_sec:.1f}s: "
            f"converted={converted_count}, skipped_resume={skipped_count}, "
            f"symlinked_audio={symlinked_audio}, total_wav={gib:.2f} GiB -> {manifest_path}",
            flush=True,
        )

    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pre-resample MAESTRO training split WAVs to 16 kHz stereo PCM_16."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Path to the source MAESTRO v3.0.0 directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for the 16 kHz mirror dataset.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train"],
        help="Splits to convert (default: train; supports space- or comma-separated values).",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16_000,
        help="Target sample rate in Hz (default: 16000).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Number of parallel worker processes (default: 16).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-converted WAV files that pass header and frame-count verification.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    precompute_maestro_16k(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        splits=args.splits,
        sample_rate=args.sample_rate,
        workers=args.workers,
        resume=args.resume,
        quiet=args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
