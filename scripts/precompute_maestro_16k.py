#!/usr/bin/env python3
"""Offline MAESTRO v3.0.0 pre-resampler for fast zero-resample training data loading.

Creates a mirror directory of a MAESTRO v3.0.0 dataset where:
- Metadata files (``maestro-v3.0.0.csv``, and ``maestro-v3.0.0.json`` if present) are written
  atomically with ``audio_filename`` updated to ``.wav`` for converted splits.
- All ``.midi`` files are symlinked to the original dataset.
- Audio files for non-converted splits (by default ``validation`` and ``test``) are symlinked
  to the original 44.1/48 kHz WAVs so evaluation audio remains 100% untouched.
- Audio files for ``--splits`` (default ``train``) are resampled in parallel using the exact
  ``scipy.signal.resample_poly`` pipeline from ``maestro_dataset.py`` and written atomically as
  2-channel stereo 16-bit PCM WAV (``PCM_16``, container ``WAV``) at ``--sample-rate`` (default
  ``16000`` Hz). Any stale non-WAV symlinks (e.g. ``.flac``) for converted splits are removed.
- Every destination path is verified to stay strictly confined inside ``output_dir`` without
  traversing symlinked subdirectories, preventing accidental writes into ``input_dir`` or outside.
- Every output WAV is verified (container ``WAV``, sample rate, 2 channels, ``PCM_16``, frame
  count & duration within 1 frame), and a ``precompute_16k_manifest.json`` summary recording
  source ``(size, mtime_ns)`` fingerprints is written atomically for safe ``--resume``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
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
    _resolve_maestro_audio_path,
    _resolve_maestro_midi_path,
    find_maestro_metadata_file,
    _parse_maestro_json_rows,
)

VALID_SPLITS = ("train", "validation", "test")
MANIFEST_SCHEMA_VERSION = 2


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


def _validate_relative_path(raw: str | Path, label: str = "path") -> Path:
    """Reject empty, absolute, drive-prefixed, or parent-traversal (``..``) relative paths."""
    raw_str = str(raw).strip()
    if not raw_str or "\x00" in raw_str:
        raise ValueError(f"Invalid empty or NUL {label}: {raw!r}")
    if "\\" in raw_str:
        raise ValueError(f"Backslashes are not allowed in {label}: {raw!r}")
    p = Path(raw_str)
    if p.is_absolute() or p.anchor:
        raise ValueError(f"Absolute {label} is not allowed: {raw!r}")
    if not p.parts or any(part in ("", ".", "..") for part in p.parts):
        raise ValueError(f"Unsafe relative {label} (contains traversal or empty component): {raw!r}")
    return p


def _ensure_confined_destination(
    dst_root: Path,
    rel_path: Path,
    *,
    src_root: Optional[Path] = None,
) -> Path:
    """Ensure ``dst_root / rel_path`` stays strictly inside ``dst_root`` with no symlinked parent dirs.

    Prevents writes or atomic renames from escaping ``output_dir`` or overwriting files inside
    ``input_dir`` via pre-existing directory symlinks or ``..`` path components.
    """
    clean_rel = _validate_relative_path(rel_path, "destination relative path")
    resolved_dst_root = dst_root.resolve()
    resolved_src_root = src_root.resolve() if src_root is not None else None

    cur = resolved_dst_root
    for part in clean_rel.parent.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(
                f"Refusing to traverse symlinked destination directory: {cur}"
            )
        if cur.exists() and not cur.is_dir():
            raise ValueError(f"Destination parent component is not a directory: {cur}")
        if cur.exists():
            resolved_cur = cur.resolve()
            if not resolved_cur.is_relative_to(resolved_dst_root):
                raise ValueError(
                    f"Destination directory {cur} escapes output_dir {resolved_dst_root}"
                )
            if resolved_src_root is not None and (
                resolved_cur == resolved_src_root
                or resolved_cur.is_relative_to(resolved_src_root)
            ):
                raise ValueError(
                    f"Destination directory {cur} resolves inside input_dir {resolved_src_root}"
                )

    dst = resolved_dst_root / clean_rel
    if dst.exists() and not dst.is_symlink() and dst.is_dir():
        raise ValueError(f"Destination file path is a directory: {dst}")

    parent_resolved = dst.parent.resolve()
    if not parent_resolved.is_relative_to(resolved_dst_root):
        raise ValueError(
            f"Destination parent {dst.parent} escapes output_dir {resolved_dst_root}"
        )
    if resolved_src_root is not None and (
        parent_resolved == resolved_src_root
        or parent_resolved.is_relative_to(resolved_src_root)
    ):
        raise ValueError(
            f"Destination parent {dst.parent} resolves inside input_dir {resolved_src_root}"
        )
    return dst


def _ensure_confined_source(src_root: Path, candidate: Path, label: str) -> Path:
    """Verify a resolved source file stays inside ``src_root``."""
    resolved_src_root = src_root.resolve()
    resolved_candidate = candidate.resolve()
    if not resolved_candidate.is_relative_to(resolved_src_root):
        raise ValueError(
            f"Source {label} {candidate} resolves outside input_dir {resolved_src_root}"
        )
    if not resolved_candidate.is_file():
        raise FileNotFoundError(f"Source {label} not found: {candidate}")
    return candidate


def _atomic_symlink(
    target: Path,
    dst_root: Path,
    rel_link: Path,
    *,
    src_root: Optional[Path] = None,
) -> bool:
    """Create or update a confined symlink atomically. Returns True if created/updated."""
    link_path = _ensure_confined_destination(dst_root, rel_link, src_root=src_root)
    resolved_target = target.resolve()
    link_path.parent.mkdir(parents=True, exist_ok=True)
    # Re-verify after mkdir in case of concurrent creation
    link_path = _ensure_confined_destination(dst_root, rel_link, src_root=src_root)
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


def _atomic_copy_file(
    src: Path,
    dst_root: Path,
    rel_dst: Path,
    *,
    src_root: Optional[Path] = None,
) -> None:
    """Atomically copy ``src`` to confined ``dst_root / rel_dst``."""
    dst = _ensure_confined_destination(dst_root, rel_dst, src_root=src_root)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst = _ensure_confined_destination(dst_root, rel_dst, src_root=src_root)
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


def _atomic_write_text(
    dst_root: Path,
    rel_dst: Path,
    text: str,
    *,
    src_root: Optional[Path] = None,
) -> None:
    """Atomically write UTF-8 text to confined ``dst_root / rel_dst``."""
    dst = _ensure_confined_destination(dst_root, rel_dst, src_root=src_root)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst = _ensure_confined_destination(dst_root, rel_dst, src_root=src_root)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=str(dst.parent),
            prefix=f".{dst.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            tmp_fh.write(text)
        os.replace(str(tmp_path), str(dst))
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _write_rewritten_metadata_csv(
    src_csv: Path,
    dst_root: Path,
    rel_name: str,
    audio_rewrites: Dict[str, str],
    *,
    src_root: Path,
) -> None:
    """Copy MAESTRO CSV while rewriting converted split ``audio_filename`` entries to ``.wav``."""
    with open(src_csv, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    for row in rows:
        orig_audio = str(row.get("audio_filename", "")).strip()
        if orig_audio in audio_rewrites:
            row["audio_filename"] = audio_rewrites[orig_audio]

    dst = _ensure_confined_destination(dst_root, Path(rel_name), src_root=src_root)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=str(dst.parent),
            prefix=f".{dst.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            writer = csv.DictWriter(tmp_fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(str(tmp_path), str(dst))
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _write_rewritten_metadata_json(
    src_json: Path,
    dst_root: Path,
    rel_name: str,
    audio_rewrites: Dict[str, str],
    *,
    src_root: Path,
) -> None:
    """Copy MAESTRO JSON (columnar dict or list of dicts) with converted ``audio_filename`` updated."""
    with open(src_json, "r", encoding="utf-8") as fh:
        raw_data = json.load(fh)

    if isinstance(raw_data, list):
        for row in raw_data:
            if isinstance(row, dict) and "audio_filename" in row:
                orig = str(row["audio_filename"]).strip()
                if orig in audio_rewrites:
                    row["audio_filename"] = audio_rewrites[orig]
    elif isinstance(raw_data, dict) and isinstance(raw_data.get("audio_filename"), dict):
        af_col = raw_data["audio_filename"]
        for rid, val in list(af_col.items()):
            orig = str(val).strip()
            if orig in audio_rewrites:
                af_col[rid] = audio_rewrites[orig]

    _atomic_write_text(
        dst_root,
        Path(rel_name),
        json.dumps(raw_data, indent=2, sort_keys=True),
        src_root=src_root,
    )


def _verify_output_wav(
    wav_path: Path,
    *,
    expected_sr: int,
    expected_frames: int,
    src_frames: int,
    src_sr: int,
) -> Dict[str, object]:
    """Verify container WAV, sample rate, 2-channel stereo PCM_16 layout, frame count, and duration."""
    info = sf.info(str(wav_path))
    out_format = str(info.format).upper()
    out_sr = int(info.samplerate)
    out_ch = int(info.channels)
    out_frames = int(info.frames)
    out_subtype = str(info.subtype)

    if out_format != "WAV":
        raise ValueError(f"{wav_path}: container format mismatch (got {out_format!r}, expected 'WAV')")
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
        "format": out_format,
        "samplerate": out_sr,
        "channels": out_ch,
        "subtype": out_subtype,
        "frames": out_frames,
        "duration_sec": out_dur,
        "size_bytes": int(wav_path.stat().st_size),
    }


def _load_prior_manifest_records(manifest_path: Path) -> Dict[str, Dict[str, object]]:
    """Load prior per-file records from ``precompute_16k_manifest.json`` for source-verified resume."""
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return {}
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    if not isinstance(payload, dict) or not isinstance(payload.get("files"), list):
        return {}
    records: Dict[str, Dict[str, object]] = {}
    for rec in payload["files"]:
        if isinstance(rec, dict) and isinstance(rec.get("rel_path"), str):
            records[rec["rel_path"]] = rec
    return records


def _convert_single_audio(
    src_audio_str: str,
    dst_root_str: str,
    src_root_str: str,
    rel_audio: str,
    split: str,
    target_sr: int,
    resume: bool,
    prior_rec: Optional[Dict[str, object]],
) -> Dict[str, object]:
    """Worker entrypoint: resample a single MAESTRO audio file to 2-ch PCM_16 WAV atomically."""
    src_audio = Path(src_audio_str)
    dst_root = Path(dst_root_str)
    src_root = Path(src_root_str)
    rel_path = _validate_relative_path(rel_audio, "audio relative path")
    dst_audio = _ensure_confined_destination(dst_root, rel_path, src_root=src_root)

    src_resolved = src_audio.resolve()
    src_stat = src_resolved.stat()
    src_size = int(src_stat.st_size)
    src_mtime_ns = int(src_stat.st_mtime_ns)

    src_info = sf.info(str(src_audio))
    src_sr = int(src_info.samplerate)
    src_frames = int(src_info.frames)
    expected_frames = _resampled_length(src_frames, src_sr, target_sr)

    if (
        resume
        and prior_rec is not None
        and dst_audio.exists()
        and not dst_audio.is_symlink()
        and prior_rec.get("src_size") == src_size
        and prior_rec.get("src_mtime_ns") == src_mtime_ns
        and prior_rec.get("src_resolved_path") == str(src_resolved)
        and prior_rec.get("samplerate") == int(target_sr)
    ):
        try:
            verified = _verify_output_wav(
                dst_audio,
                expected_sr=target_sr,
                expected_frames=expected_frames,
                src_frames=src_frames,
                src_sr=src_sr,
            )
            if verified["size_bytes"] == prior_rec.get("size_bytes"):
                return {
                    "rel_path": rel_path.as_posix(),
                    "split": split,
                    "status": "skipped_resume",
                    "src_sr": src_sr,
                    "src_frames": src_frames,
                    "src_size": src_size,
                    "src_mtime_ns": src_mtime_ns,
                    "src_resolved_path": str(src_resolved),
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
    # Re-verify confinement right before writing temp file and replacing destination
    dst_audio = _ensure_confined_destination(dst_root, rel_path, src_root=src_root)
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
        "rel_path": rel_path.as_posix(),
        "split": split,
        "status": "converted",
        "src_sr": src_sr,
        "src_frames": src_frames,
        "src_size": src_size,
        "src_mtime_ns": src_mtime_ns,
        "src_resolved_path": str(src_resolved),
        "expected_frames": expected_frames,
        **verified,
    }


def _read_raw_metadata_rows(meta_path: Path) -> List[Dict[str, object]]:
    if meta_path.suffix.lower() == ".json":
        with open(meta_path, "r", encoding="utf-8") as fh:
            return _parse_maestro_json_rows(json.load(fh))
    with open(meta_path, "r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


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
    if dst_root.is_relative_to(src_root):
        raise ValueError(
            f"output_dir ({dst_root}) must not be located inside input_dir ({src_root})"
        )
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
    prior_records = (
        _load_prior_manifest_records(dst_root / "precompute_16k_manifest.json")
        if resume
        else {}
    )

    raw_rows = _read_raw_metadata_rows(meta_file)
    if not raw_rows:
        raise ValueError(f"No entries found in MAESTRO metadata {meta_file}")

    t_start = time.perf_counter()
    symlinked_midi = 0
    symlinked_audio = 0
    convert_jobs: List[Tuple[str, str, str, Optional[Dict[str, object]]]] = []
    seen_audio_rels: Set[str] = set()
    audio_rewrites: Dict[str, str] = {}
    stale_symlinks_to_remove: List[Tuple[Path, Path]] = []

    # Validate every metadata entry upfront before mutating output_dir so partial escapes fail cleanly
    validated_items: List[Tuple[str, Path, Path, str, Path, Path]] = []
    planned_audio_dsts: Dict[str, Path] = {}
    for row in raw_rows:
        row_split = str(row["split"]).strip()
        raw_midi = str(row["midi_filename"]).strip()
        raw_audio = str(row["audio_filename"]).strip()
        _validate_relative_path(raw_midi, "midi_filename")
        _validate_relative_path(raw_audio, "audio_filename")

        src_midi = _ensure_confined_source(
            src_root, _resolve_maestro_midi_path(src_root, raw_midi), "MIDI"
        )
        src_audio = _ensure_confined_source(
            src_root, _resolve_maestro_audio_path(src_root, raw_audio), "audio"
        )
        rel_midi = _validate_relative_path(src_midi.relative_to(src_root), "MIDI relative path")
        rel_audio_src = _validate_relative_path(
            src_audio.relative_to(src_root), "audio relative path"
        )
        # Validate destination confinement for MIDI and audio targets upfront
        _ensure_confined_destination(dst_root, rel_midi, src_root=src_root)
        if row_split in selected_splits:
            rel_audio_dst = rel_audio_src.with_suffix(".wav")
            _ensure_confined_destination(dst_root, rel_audio_dst, src_root=src_root)
            if rel_audio_src != rel_audio_dst:
                _ensure_confined_destination(dst_root, rel_audio_src, src_root=src_root)
        else:
            rel_audio_dst = rel_audio_src
            _ensure_confined_destination(dst_root, rel_audio_src, src_root=src_root)

        dst_key = rel_audio_dst.as_posix()
        prev_src = planned_audio_dsts.get(dst_key)
        if prev_src is not None and prev_src != src_audio:
            raise ValueError(
                f"Destination audio path collision at {dst_key!r}: "
                f"{prev_src} vs {src_audio}"
            )
        planned_audio_dsts[dst_key] = src_audio

        validated_items.append(
            (row_split, src_midi, rel_midi, raw_audio, src_audio, rel_audio_src)
        )

    for row_split, src_midi, rel_midi, raw_audio, src_audio, rel_audio_src in validated_items:
        _atomic_symlink(src_midi, dst_root, rel_midi, src_root=src_root)
        symlinked_midi += 1

        if row_split in selected_splits:
            rel_audio_dst = rel_audio_src.with_suffix(".wav")
            rel_dst_posix = rel_audio_dst.as_posix()
            if raw_audio != rel_dst_posix:
                audio_rewrites[raw_audio] = rel_dst_posix
            if rel_audio_src != rel_audio_dst:
                stale_symlinks_to_remove.append((rel_audio_src, rel_audio_dst))
            if rel_dst_posix not in seen_audio_rels:
                seen_audio_rels.add(rel_dst_posix)
                convert_jobs.append(
                    (
                        str(src_audio),
                        rel_dst_posix,
                        row_split,
                        prior_records.get(rel_dst_posix),
                    )
                )
        else:
            _atomic_symlink(src_audio, dst_root, rel_audio_src, src_root=src_root)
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
        for idx, (src_s, rel_s, sp, prior_rec) in enumerate(convert_jobs, start=1):
            rec = _convert_single_audio(
                src_s,
                str(dst_root),
                str(src_root),
                rel_s,
                sp,
                int(sample_rate),
                bool(resume),
                prior_rec,
            )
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
                    str(dst_root),
                    str(src_root),
                    rel_s,
                    sp,
                    int(sample_rate),
                    bool(resume),
                    prior_rec,
                ): rel_s
                for src_s, rel_s, sp, prior_rec in convert_jobs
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

    # Remove any stale non-WAV symlinks (e.g. .flac from a prior run with different --splits)
    # AFTER the replacement .wav files have been written and verified.
    for rel_stale, rel_wav in stale_symlinks_to_remove:
        stale_dst = _ensure_confined_destination(dst_root, rel_stale, src_root=src_root)
        wav_dst = _ensure_confined_destination(dst_root, rel_wav, src_root=src_root)
        if stale_dst != wav_dst and stale_dst.is_symlink():
            stale_dst.unlink()

    # Copy/rewrite top-level metadata and documentation files atomically AFTER conversions succeed
    copied_metadata: List[str] = []
    for name in ("maestro-v3.0.0.csv", "maestro-v3.0.0.json", "LICENSE", "README"):
        candidate = src_root / name
        if not candidate.is_file():
            continue
        if name.endswith(".csv"):
            _write_rewritten_metadata_csv(
                candidate, dst_root, name, audio_rewrites, src_root=src_root
            )
        elif name.endswith(".json"):
            _write_rewritten_metadata_json(
                candidate, dst_root, name, audio_rewrites, src_root=src_root
            )
        else:
            _atomic_copy_file(candidate, dst_root, Path(name), src_root=src_root)
        copied_metadata.append(name)
    if meta_file.name not in copied_metadata:
        if meta_file.suffix.lower() == ".csv":
            _write_rewritten_metadata_csv(
                meta_file, dst_root, meta_file.name, audio_rewrites, src_root=src_root
            )
        elif meta_file.suffix.lower() == ".json":
            _write_rewritten_metadata_json(
                meta_file, dst_root, meta_file.name, audio_rewrites, src_root=src_root
            )
        else:
            _atomic_copy_file(meta_file, dst_root, Path(meta_file.name), src_root=src_root)
        copied_metadata.append(meta_file.name)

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
        "format": "WAV",
        "channels": 2,
        "subtype": "PCM_16",
        "splits_converted": sorted(selected_splits),
        "copied_metadata": copied_metadata,
        "counts": {
            "total_entries": len(validated_items),
            "converted": converted_count,
            "skipped_resume": skipped_count,
            "symlinked_audio": symlinked_audio,
            "symlinked_midi": symlinked_midi,
        },
        "total_converted_bytes": total_bytes,
        "elapsed_sec": round(elapsed_sec, 3),
        "files": results,
    }

    _atomic_write_text(
        dst_root,
        Path("precompute_16k_manifest.json"),
        json.dumps(manifest, indent=2, sort_keys=True),
        src_root=src_root,
    )

    if not quiet:
        gib = total_bytes / (1024.0 ** 3)
        print(
            f"[precompute_maestro_16k] Done in {elapsed_sec:.1f}s: "
            f"converted={converted_count}, skipped_resume={skipped_count}, "
            f"symlinked_audio={symlinked_audio}, total_wav={gib:.2f} GiB -> "
            f"{dst_root / 'precompute_16k_manifest.json'}",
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
        help="Skip already-converted WAV files that pass header, container, and source fingerprint verification.",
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
