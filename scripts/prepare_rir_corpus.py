#!/usr/bin/env python3
"""Prepare a clean, peak-aligned, room-grouped 16 kHz mono float32 real RIR corpus.

Supports:
  - Local directory ingestion via ``--input-dir PATH`` (repeatable).
    Convention for nested local directories: ``<input-dir>/<room_name>/...`` groups all
    nested mic/position subdirectories under the top-level ``<room_name>`` so takes from
    the same physical room never cross train/val/test splits.
  - Open-license download or local archive extraction:
      * ``--source mit``: MIT Acoustical Reverberation Scene Statistics Survey (~50 MB, CC BY / academic)
      * ``--source openslr28``: OpenSLR-28 RIRS_NOISES real RIRs strictly allowlisted via ``rir_list``
        (excluding isotropic noise recordings; grouped by official ``--room-id``; Apache 2.0)

Output layout:
  <output-dir>/
    train/          # 70% of distinct room groups (used exclusively by Rust live training)
    val/            # 15% of distinct room groups (held-out validation benchmark)
    test/           # 15% of distinct room groups (held-out test benchmark)
    manifest.json   # version=1 metadata, split counts, room groups, RT60 estimates, SHA-256

DSP & safety invariants:
  - Single-channel extraction (max-RMS channel for multi-channel mic arrays, avoiding comb smearing).
  - Polyphase resampling to target sample rate (default 16 kHz) BEFORE peak alignment.
  - Direct-path peak aligned to exact sample 0 with positive polarity (`rir[0] > 0`) so dry+wet
    blends never shift note onsets or cancel the direct path.
  - Truncated to `--max-duration` seconds (default 2.0 s) and L2-normalized as mono IEEE float32 WAV.
  - Deduplication by canonical source path and post-processed waveform SHA-256 BEFORE split assignment.
  - Strict zero-leakage room-group splitting across active splits; atomic staged `--overwrite`.
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple
import urllib.request
import zipfile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

MANIFEST_VERSION = 1
SUPPORTED_AUDIO_EXTENSIONS = (".wav", ".flac", ".aif", ".aiff", ".ogg")
VALID_SOURCES = ("local", "mit", "openslr28")
SPLIT_NAMES = ("train", "val", "test")

MIT_IR_SURVEY_URL = "https://mcdermottlab.mit.edu/Reverb/IRMAudio/Audio.zip"
OPENSLR28_URL = "https://www.openslr.org/resources/28/rirs_noises.zip"

SOURCE_LICENSES = {
    "local": "user-provided-local",
    "mit": "MIT-IR-Survey-Open-Research",
    "openslr28": "Apache-2.0",
}

_SAFE_TOKEN_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_TRAILING_TAKE_RE = re.compile(
    r"(?:[_-](?:pos|mic|take|ch|chan|ang|angle|rir|ir|src|rec|s|m)?\d+[a-z]?)+$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CandidateRir:
    """Discovered source RIR file prior to room-grouped split assignment."""

    source_path: Path
    rel_path: Path
    room_group: str
    source_name: str
    license_str: str


def _sanitize_filename(name: str) -> str:
    cleaned = _SAFE_TOKEN_RE.sub("_", name).strip("._-")
    return cleaned or "rir"


def _validate_split_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    for name, val in (("train_ratio", train_ratio), ("val_ratio", val_ratio), ("test_ratio", test_ratio)):
        if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) < 0.0:
            raise ValueError(f"{name} must be finite and >= 0.0, got {val!r}")
    total_ratio = float(train_ratio) + float(val_ratio) + float(test_ratio)
    if not math.isfinite(total_ratio) or abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got train={train_ratio}, val={val_ratio}, test={test_ratio}"
        )


def parse_openslr28_rir_list(rir_list_path: Path) -> Dict[str, str]:
    """Parse Kaldi/OpenSLR-28 ``rir_list`` into ``{normalized_rel_path: room_id}``.

    Only entries carrying ``--rir-id`` and ``--room-id`` are included, strictly excluding
    isotropic noise files that live in the same ``real_rirs_isotropic_noises/`` folder.
    """
    allowlist: Dict[str, str] = {}
    for raw_line in rir_list_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        if "--rir-id" not in tokens or "--room-id" not in tokens:
            continue
        room_idx = tokens.index("--room-id") + 1
        if room_idx >= len(tokens):
            continue
        room_id = tokens[room_idx].strip().lower()
        rel_audio = tokens[-1].replace("\\", "/").lstrip("./")
        if not room_id or not rel_audio:
            continue
        if Path(rel_audio).suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            continue
        allowlist[rel_audio.lower()] = f"openslr28:{room_id}"
    return allowlist


def infer_room_group(rel_path: Path, source: str = "local") -> str:
    """Infer a stable physical room identifier so multiple takes/mics in one room stay together.

    For local nested directories (``<input-dir>/<room_name>/...``), uses the top-level
    directory ``<room_name>`` so nested mic/position subfolders share one room group.
    """
    parts = [p for p in rel_path.parts if p not in ("", ".")]
    stem = rel_path.stem.lower()

    if source == "openslr28":
        m_rvb = re.search(r"rvb2014_type\d+_rir_([a-z0-9]+)", stem)
        if m_rvb:
            return f"openslr28:rvb2014_{m_rvb.group(1)}"
        m_rwcp = re.search(r"rwcp_type\d+_rir_([a-z0-9]+(?:_[a-z0-9]+)?)", stem)
        if m_rwcp:
            return f"openslr28:rwcp_{m_rwcp.group(1)}"
        m_air = re.search(r"air_(?:binaural_)?([a-z]+)", stem)
        if m_air:
            return f"openslr28:air_{m_air.group(1)}"
        base = _TRAILING_TAKE_RE.sub("", stem).strip("_-") or stem
        return f"openslr28:{base}"

    if source == "mit":
        base = _TRAILING_TAKE_RE.sub("", stem).strip("_-") or stem
        return f"mit:{base}"

    # Local directory: top-level subdirectory under input_dir is the physical room group
    # (`<input-dir>/<room_name>/mic_1/ir.wav` and `<input-dir>/<room_name>/mic_2/ir.wav` -> `local:<room_name>`).
    if len(parts) >= 2:
        return f"local:{parts[0].lower()}"
    base = _TRAILING_TAKE_RE.sub("", stem).strip("_-") or stem
    return f"local:{base}"


def estimate_rt60_seconds(rir: np.ndarray, sample_rate: int, max_rt60_s: float = 2.0) -> float:
    """Estimate RT60 from a peak-aligned mono RIR via Schroeder backward integration (T20)."""
    x = np.asarray(rir, dtype=np.float64)
    if x.size < 16 or sample_rate <= 0:
        return 0.05
    energy = x * x
    total = float(np.sum(energy))
    if not math.isfinite(total) or total <= 1e-18:
        return 0.05
    edc = np.cumsum(energy[::-1])[::-1] / total
    edc_db = 10.0 * np.log10(np.maximum(edc, 1e-12))

    idx_5 = np.flatnonzero(edc_db <= -5.0)
    idx_25 = np.flatnonzero(edc_db <= -25.0)
    if idx_5.size > 0 and idx_25.size > 0 and int(idx_25[0]) > int(idx_5[0]):
        dt_20 = float(int(idx_25[0]) - int(idx_5[0])) / float(sample_rate)
        rt60 = 3.0 * dt_20
    else:
        idx_20 = np.flatnonzero(edc_db <= -20.0)
        if idx_20.size > 0 and int(idx_20[0]) > 0:
            rt60 = 3.0 * float(int(idx_20[0])) / float(sample_rate)
        else:
            rt60 = float(x.size) / float(sample_rate)
    return float(max(0.03, min(max_rt60_s, rt60)))


def process_rir_audio(
    audio: np.ndarray,
    orig_sample_rate: int,
    *,
    target_sample_rate: int = 16000,
    max_duration_s: float = 2.0,
) -> Optional[Tuple[np.ndarray, float]]:
    """Convert raw RIR array to peak-aligned, positive-polarity, L2-normalized mono float32.

    Returns ``(rir_f32, rt60_est_s)`` or ``None`` if the RIR is empty, silent, or non-finite.
    """
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0 or orig_sample_rate <= 0 or target_sample_rate <= 0:
        return None
    if arr.ndim == 1:
        mono = arr.copy()
    elif arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            return None
        ch_rms = np.sqrt(np.mean(arr * arr, axis=0))
        best_ch = int(np.argmax(ch_rms))
        mono = arr[:, best_ch].copy()
    else:
        return None

    if not np.all(np.isfinite(mono)):
        mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)

    if int(orig_sample_rate) != int(target_sample_rate):
        gcd = math.gcd(int(orig_sample_rate), int(target_sample_rate))
        up = int(target_sample_rate) // gcd
        down = int(orig_sample_rate) // gcd
        mono = resample_poly(mono, up, down).astype(np.float64)

    if mono.size == 0:
        return None

    # Direct-path peak alignment to sample 0 AFTER resampling so polyphase pre-ringing cannot shift peak.
    peak_idx = int(np.argmax(np.abs(mono)))
    peak_val = float(abs(mono[peak_idx]))
    if not math.isfinite(peak_val) or peak_val <= 1e-8:
        return None

    trimmed = mono[peak_idx:]
    if trimmed.size < 16:
        trimmed = np.pad(trimmed, (0, 16 - trimmed.size))

    # Enforce positive direct-path polarity so dry+wet blends always reinforce onsets.
    if trimmed[0] < 0.0:
        trimmed = -trimmed

    max_samples = max(16, int(round(float(max_duration_s) * float(target_sample_rate))))
    if trimmed.size > max_samples:
        trimmed = trimmed[:max_samples]

    norm = float(np.linalg.norm(trimmed))
    if not math.isfinite(norm) or norm <= 1e-8:
        return None

    normalized = (trimmed / norm).astype(np.float32)
    # Canonicalize IEEE-754 negative zero (-0.0 -> +0.0) so polarity-flipped copies hash identically.
    normalized = np.where(normalized == 0.0, np.float32(0.0), normalized)
    rt60_est = estimate_rt60_seconds(normalized, target_sample_rate, max_rt60_s=max_duration_s)
    return normalized, rt60_est


def assign_room_group_splits(
    room_groups: Sequence[str],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, str]:
    """Deterministically assign each unique room group to active splits (``ratio > 0``).

    Guarantees:
      - Zero overlap of room groups across splits.
      - Splits with ``ratio == 0.0`` NEVER receive any room groups.
      - When ``len(unique_groups) >= len(active_splits)``, every active split receives >= 1 group.
      - When ``len(unique_groups) < len(active_splits)``, groups are assigned one each to the
        highest-ratio active splits (tie-breaking ``train`` > ``val`` > ``test``).
    """
    _validate_split_ratios(train_ratio, val_ratio, test_ratio)

    unique_groups = sorted(set(room_groups))
    n = len(unique_groups)
    if n == 0:
        return {}

    ordered = sorted(
        unique_groups,
        key=lambda g: hashlib.sha256(f"{seed}|{g}".encode("utf-8")).digest(),
    )

    ratios = {"train": float(train_ratio), "val": float(val_ratio), "test": float(test_ratio)}
    active = [s for s in SPLIT_NAMES if ratios[s] > 0.0]

    # Undersized corpus: assign 1 group each to active splits by descending ratio (train/val/test tie-break)
    if n <= len(active):
        priority = sorted(active, key=lambda s: (-ratios[s], SPLIT_NAMES.index(s)))
        return {ordered[i]: priority[i] for i in range(n)}

    # Largest-remainder allocation with minimum 1 group per active split
    counts: Dict[str, int] = {s: 1 for s in active}
    remaining = n - len(active)
    exact_extra = {s: max(0.0, n * ratios[s] - 1.0) for s in active}
    total_extra = sum(exact_extra.values())
    if remaining > 0 and total_extra > 0.0:
        scaled = {s: exact_extra[s] * (remaining / total_extra) for s in active}
        floors = {s: int(math.floor(scaled[s])) for s in active}
        for s in active:
            counts[s] += floors[s]
        leftover = n - sum(counts.values())
        if leftover > 0:
            rem_order = sorted(
                active,
                key=lambda s: (-(scaled[s] - floors[s]), -ratios[s], SPLIT_NAMES.index(s)),
            )
            for i in range(leftover):
                counts[rem_order[i % len(rem_order)]] += 1

    mapping: Dict[str, str] = {}
    cursor = 0
    for s in active:
        cnt = counts[s]
        for g in ordered[cursor : cursor + cnt]:
            mapping[g] = s
        cursor += cnt
    return mapping


def discover_local_rir_candidates(
    input_dir: Path,
    *,
    source_name: str = "local",
    license_str: Optional[str] = None,
    path_filter: Optional[str] = None,
    openslr_allowlist: Optional[Dict[str, str]] = None,
) -> List[CandidateRir]:
    """Recursively discover confined audio files under ``input_dir``."""
    root = Path(input_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"RIR input directory does not exist: {root}")

    lic = license_str or SOURCE_LICENSES.get(source_name, "unknown")
    candidates: List[CandidateRir] = []
    seen_canonical: set[Path] = set()

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            continue
        rel = path.relative_to(root)
        if any(part.startswith("._") or part == "__MACOSX" for part in rel.parts):
            continue

        # Reject symlinks escaping input_dir; skip in-root file symlinks and always derive room_group
        # from the canonical relative path so cross-room aliases can never split one physical room.
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"RIR file symlink escapes input_dir {root}: {path} -> {resolved}")
        if path.is_symlink():
            continue
        if resolved in seen_canonical:
            continue

        canon_rel = resolved.relative_to(root)
        rel_posix_lower = canon_rel.as_posix().lower()
        if path_filter is not None and path_filter not in rel_posix_lower:
            continue

        if openslr_allowlist is not None:
            matched_group: Optional[str] = openslr_allowlist.get(rel_posix_lower)
            if matched_group is None:
                for allowed_rel, grp in openslr_allowlist.items():
                    if rel_posix_lower.endswith("/" + allowed_rel) or rel_posix_lower == allowed_rel:
                        matched_group = grp
                        break
            if matched_group is None:
                continue
            group = matched_group
        else:
            group = infer_room_group(canon_rel, source=source_name)

        seen_canonical.add(resolved)
        candidates.append(
            CandidateRir(
                source_path=resolved,
                rel_path=canon_rel,
                room_group=group,
                source_name=source_name,
                license_str=lic,
            )
        )
    return candidates


def _should_extract_archive_member(norm_name: str, *, member_filter: Optional[str], include_rir_list: bool) -> bool:
    lower = norm_name.lower()
    if member_filter is not None and member_filter not in lower:
        return False
    p = Path(norm_name)
    if include_rir_list and p.name.lower() == "rir_list":
        return True
    return p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS


def _safe_extract_zip(
    archive_path: Path,
    dest_dir: Path,
    *,
    member_filter: Optional[str] = None,
    include_rir_list: bool = False,
) -> None:
    resolved_dest = dest_dir.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            norm_name = info.filename.replace("\\", "/")
            if not _should_extract_archive_member(
                norm_name, member_filter=member_filter, include_rir_list=include_rir_list
            ):
                continue
            target = (resolved_dest / norm_name).resolve()
            if not target.is_relative_to(resolved_dest):
                raise ValueError(f"Unsafe zip member path escaping destination: {info.filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def _safe_extract_tar(
    archive_path: Path,
    dest_dir: Path,
    *,
    member_filter: Optional[str] = None,
    include_rir_list: bool = False,
) -> None:
    resolved_dest = dest_dir.resolve()
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            norm_name = member.name.replace("\\", "/")
            if not _should_extract_archive_member(
                norm_name, member_filter=member_filter, include_rir_list=include_rir_list
            ):
                continue
            target = (resolved_dest / norm_name).resolve()
            if not target.is_relative_to(resolved_dest):
                raise ValueError(f"Unsafe tar member path escaping destination: {member.name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            extracted = tf.extractfile(member)
            if extracted is not None:
                with extracted, open(target, "wb") as dst:
                    shutil.copyfileobj(extracted, dst)


def download_or_extract_source(
    source: str,
    dest_dir: Path,
    *,
    archive_path: Optional[Path] = None,
    timeout_s: int = 120,
) -> Path:
    """Download (if needed) and extract an open-license RIR archive into ``dest_dir``."""
    if source not in ("mit", "openslr28"):
        raise ValueError(f"Unsupported downloadable source {source!r} (expected 'mit' or 'openslr28')")

    url = MIT_IR_SURVEY_URL if source == "mit" else OPENSLR28_URL
    member_filter = "real_rirs_isotropic_noises" if source == "openslr28" else None
    include_rir_list = source == "openslr28"

    local_archive = archive_path
    if local_archive is None:
        local_archive = dest_dir / f"{source}_download.zip"
        print(f"Downloading {source} RIR corpus from {url} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "audio-to-midi-rir-prep/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp, open(local_archive, "wb") as out:
            shutil.copyfileobj(resp, out)
    else:
        local_archive = Path(local_archive).resolve()
        if not local_archive.is_file():
            raise FileNotFoundError(f"Archive not found: {local_archive}")

    extract_dir = dest_dir / f"{source}_extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(local_archive):
        _safe_extract_zip(
            local_archive,
            extract_dir,
            member_filter=member_filter,
            include_rir_list=include_rir_list,
        )
    elif tarfile.is_tarfile(local_archive):
        _safe_extract_tar(
            local_archive,
            extract_dir,
            member_filter=member_filter,
            include_rir_list=include_rir_list,
        )
    else:
        raise ValueError(f"Unsupported archive format: {local_archive}")
    return extract_dir


def _allocate_unique_rel_path(
    split: str,
    base_stem: str,
    unique_seed: str,
    used_rel_paths: set[str],
) -> str:
    candidate = f"{split}/{base_stem}.wav"
    if candidate not in used_rel_paths:
        used_rel_paths.add(candidate)
        return candidate
    short_h = hashlib.sha256(unique_seed.encode("utf-8")).hexdigest()[:8]
    candidate = f"{split}/{base_stem}_{short_h}.wav"
    counter = 1
    while candidate in used_rel_paths:
        candidate = f"{split}/{base_stem}_{short_h}_{counter}.wav"
        counter += 1
    used_rel_paths.add(candidate)
    return candidate


def _try_linux_rename_exchange(src: Path, dst: Path) -> bool:
    """Attempt an atomic single-syscall Linux ``renameat2(..., RENAME_EXCHANGE)`` swap.

    Returns ``True`` if ``src`` and ``dst`` were atomically exchanged with zero ENOENT window,
    or ``False`` if unsupported on this platform/filesystem (caller falls back to backup+rename).
    """
    if sys.platform != "linux":
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = libc.renameat2
    except (OSError, AttributeError):
        return False
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    AT_FDCWD = -100
    RENAME_EXCHANGE = 2
    rc = renameat2(AT_FDCWD, os.fsencode(src), AT_FDCWD, os.fsencode(dst), RENAME_EXCHANGE)
    if rc == 0:
        return True
    err = ctypes.get_errno()
    if err in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
        return False
    raise OSError(err, os.strerror(err), str(src), None, str(dst))


def _publish_staged_corpus(stage_root: Path, out_root: Path) -> None:
    """Publish ``stage_root`` to ``out_root`` as a single atomic directory generation.

    On Linux filesystems supporting ``renameat2(RENAME_EXCHANGE)``, exchanges ``stage_root`` and
    an existing ``out_root`` in one kernel syscall (zero ENOENT window; the old generation lands
    at ``stage_root`` and is cleaned up by the caller). Falls back to ``BaseException``-safe
    backup+rename+rollback if ``RENAME_EXCHANGE`` is unavailable.
    """
    if not out_root.exists():
        os.rename(stage_root, out_root)
        return

    if _try_linux_rename_exchange(stage_root, out_root):
        return

    backup_root = Path(tempfile.mkdtemp(prefix=".a2m_rir_backup_", dir=str(out_root.parent)))
    backup_root.rmdir()
    os.rename(out_root, backup_root)
    try:
        os.rename(stage_root, out_root)
    except BaseException:
        if backup_root.exists() and not out_root.exists():
            os.rename(backup_root, out_root)
        raise
    else:
        if backup_root.exists():
            shutil.rmtree(backup_root)


def prepare_rir_corpus(
    *,
    output_dir: Path,
    input_dirs: Sequence[Path] = (),
    source: str = "local",
    archive_path: Optional[Path] = None,
    sample_rate: int = 16000,
    max_duration_s: float = 2.0,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    overwrite: bool = False,
) -> Dict[str, object]:
    """Build a prepared, peak-aligned, room-grouped RIR corpus and return its manifest dict.

    Validates all inputs and builds into a staging directory before replacing an existing
    corpus under ``--overwrite``, so a failed run never destroys an existing prepared corpus.
    """
    if source not in VALID_SOURCES:
        raise ValueError(f"source must be one of {VALID_SOURCES}, got {source!r}")
    if isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    if isinstance(max_duration_s, bool) or not math.isfinite(max_duration_s) or max_duration_s <= 0.0:
        raise ValueError(f"max_duration_s must be finite and > 0.0, got {max_duration_s}")
    _validate_split_ratios(train_ratio, val_ratio, test_ratio)

    out_root = Path(output_dir).resolve()
    if out_root.exists() and any(out_root.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory {out_root} is not empty (pass --overwrite to replace)"
        )

    out_root.parent.mkdir(parents=True, exist_ok=True)
    stage_root = Path(tempfile.mkdtemp(prefix=".a2m_rir_stage_", dir=str(out_root.parent)))
    try:
        with tempfile.TemporaryDirectory(prefix="a2m_rir_prep_") as tmp_str:
            tmp_dir = Path(tmp_str)
            candidates: List[CandidateRir] = []

            if source in ("mit", "openslr28"):
                extracted = download_or_extract_source(
                    source, tmp_dir, archive_path=archive_path
                )
                if source == "openslr28":
                    rir_lists = sorted(extracted.rglob("rir_list"))
                    if not rir_lists:
                        raise ValueError(
                            "OpenSLR-28 archive missing 'rir_list' under real_rirs_isotropic_noises; "
                            "refusing to ingest unfiltered directory that mixes isotropic noises with RIRs."
                        )
                    allowlist: Dict[str, str] = {}
                    for rl in rir_lists:
                        allowlist.update(parse_openslr28_rir_list(rl))
                    if not allowlist:
                        raise ValueError(f"OpenSLR-28 rir_list contained zero valid RIR entries: {rir_lists}")
                    candidates.extend(
                        discover_local_rir_candidates(
                            extracted,
                            source_name=source,
                            license_str=SOURCE_LICENSES[source],
                            path_filter="real_rirs_isotropic_noises",
                            openslr_allowlist=allowlist,
                        )
                    )
                else:
                    candidates.extend(
                        discover_local_rir_candidates(
                            extracted,
                            source_name=source,
                            license_str=SOURCE_LICENSES[source],
                        )
                    )

            for local_dir in input_dirs:
                candidates.extend(
                    discover_local_rir_candidates(
                        Path(local_dir),
                        source_name="local",
                        license_str=SOURCE_LICENSES["local"],
                    )
                )

            if not candidates:
                raise ValueError(
                    "No RIR audio files found. Provide --input-dir PATH or --source mit|openslr28."
                )

            # Decode, validate, and deduplicate by canonical path + processed waveform content BEFORE splitting.
            valid_items: List[Tuple[CandidateRir, np.ndarray, float, int]] = []
            seen_paths: set[Path] = set()
            seen_wave_hashes: set[str] = set()
            skipped_count = 0
            deduped_count = 0
            for cand in candidates:
                if cand.source_path in seen_paths:
                    deduped_count += 1
                    continue
                try:
                    data, file_sr = sf.read(str(cand.source_path), dtype="float64", always_2d=True)
                except Exception:
                    skipped_count += 1
                    continue
                processed = process_rir_audio(
                    data,
                    int(file_sr),
                    target_sample_rate=sample_rate,
                    max_duration_s=max_duration_s,
                )
                if processed is None:
                    skipped_count += 1
                    continue
                rir_f32, rt60_est = processed
                wave_hash = hashlib.sha256(np.ascontiguousarray(rir_f32, dtype="<f4").tobytes()).hexdigest()
                if wave_hash in seen_wave_hashes:
                    deduped_count += 1
                    continue
                seen_paths.add(cand.source_path)
                seen_wave_hashes.add(wave_hash)
                valid_items.append((cand, rir_f32, rt60_est, int(file_sr)))

            if not valid_items:
                raise ValueError(
                    f"All {len(candidates)} candidate RIR file(s) failed validation or were silent."
                )

            group_to_split = assign_room_group_splits(
                [cand.room_group for cand, _, _, _ in valid_items],
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                seed=seed,
            )

            for split in SPLIT_NAMES:
                (stage_root / split).mkdir(parents=True, exist_ok=True)

            used_rel_paths: set[str] = set()
            entries: List[Dict[str, object]] = []
            split_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
            groups_by_split: Dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

            for cand, rir_f32, rt60_est, orig_sr in valid_items:
                split = group_to_split[cand.room_group]
                base_stem = _sanitize_filename(cand.rel_path.stem)
                rel_key = _allocate_unique_rel_path(
                    split,
                    base_stem,
                    f"{cand.source_path}|{cand.rel_path.as_posix()}",
                    used_rel_paths,
                )

                out_path = stage_root / rel_key
                sf.write(str(out_path), rir_f32, sample_rate, subtype="FLOAT")
                file_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()

                split_counts[split] += 1
                groups_by_split[split].add(cand.room_group)
                entries.append(
                    {
                        "path": rel_key,
                        "split": split,
                        "room_group": cand.room_group,
                        "source": cand.source_name,
                        "license": cand.license_str,
                        "orig_sample_rate": int(orig_sr),
                        "num_samples": int(rir_f32.size),
                        "duration_s": round(float(rir_f32.size) / float(sample_rate), 6),
                        "rt60_est_s": round(float(rt60_est), 4),
                        "sha256": file_sha,
                    }
                )

            entries.sort(key=lambda e: (str(e["split"]), str(e["path"])))
            assert len({str(e["path"]) for e in entries}) == len(entries)

            manifest: Dict[str, object] = {
                "version": MANIFEST_VERSION,
                "sample_rate": int(sample_rate),
                "max_duration_s": float(max_duration_s),
                "seed": int(seed),
                "split_ratios": {
                    "train": float(train_ratio),
                    "val": float(val_ratio),
                    "test": float(test_ratio),
                },
                "skipped_files": int(skipped_count),
                "deduplicated_files": int(deduped_count),
                "split_counts": split_counts,
                "room_group_counts": {k: len(v) for k, v in groups_by_split.items()},
                "entries": entries,
            }
            (stage_root / "manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )

            # Publish the complete staged corpus as a single atomic directory generation.
            _publish_staged_corpus(stage_root, out_root)
    finally:
        if stage_root.exists():
            shutil.rmtree(stage_root, ignore_errors=True)

    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare a peak-aligned 16 kHz mono float32 real RIR corpus split strictly by "
            "room group into train/ (70%), val/ (15%), test/ (15%) + manifest.json."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for train/, val/, test/, and manifest.json.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        action="append",
        default=[],
        help="Local directory of .wav/.flac/.aif RIR files (repeatable; <input-dir>/<room_name>/... groups rooms).",
    )
    parser.add_argument(
        "--source",
        choices=VALID_SOURCES,
        default="local",
        help="RIR source: 'local' (use --input-dir), 'mit' (MIT IR Survey), or 'openslr28' (default: local).",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="Optional local .zip or .tar.gz archive for --source mit|openslr28 (skips download).",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Target sample rate in Hz (default: 16000).",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=2.0,
        help="Maximum RIR duration in seconds after direct-path peak (default: 2.0).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
        help="Fraction of room groups assigned to train/ (default: 0.70).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Fraction of room groups assigned to val/ (default: 0.15).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="Fraction of room groups assigned to test/ (default: 0.15).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for room-group split assignment (default: 42).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Atomically replace existing train/val/test/manifest.json in --output-dir.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.source == "local" and not args.input_dir:
        parser.error("--input-dir is required when --source local")

    manifest = prepare_rir_corpus(
        output_dir=args.output_dir,
        input_dirs=args.input_dir,
        source=args.source,
        archive_path=args.archive,
        sample_rate=args.sample_rate,
        max_duration_s=args.max_duration,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(
        f"Prepared RIR corpus at {args.output_dir}: "
        f"split_counts={manifest['split_counts']}, "
        f"room_group_counts={manifest['room_group_counts']}, "
        f"skipped={manifest['skipped_files']}, "
        f"deduplicated={manifest['deduplicated_files']}"
    )


if __name__ == "__main__":
    main()
