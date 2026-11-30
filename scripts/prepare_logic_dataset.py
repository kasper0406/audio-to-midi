#!/usr/bin/env python3
"""Convert Logic piano renders to stereo bouncer audio and MIDI-derived labels.

The default writes eval_all for zero-shot evaluation and split/{train,val,test}
for training and evaluation. Point evaluate.py at eval_all or an instrument
directory inside it for overall or per-timbre metrics.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from typing import Iterator, Sequence

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labels import MIDI_KEY_MAX, MIDI_KEY_MIN, NoteEvent, PedalEvent, parse_midi_file, sustain_extend_notes


SAMPLE_RATE = 16_000
AUDIO_EXTENSIONS = {".aif", ".aiff", ".wav", ".flac"}
HELD_OUT_TIMBRES = ("Squeeze Pop", "Steinway Grand Piano", "Vintage Upright")


@dataclass(frozen=True)
class Region:
    """Half-open bounds in output audio frames."""

    start: int
    end: int

    @property
    def start_sec(self) -> float:
        return self.start / SAMPLE_RATE

    @property
    def end_sec(self) -> float:
        return self.end / SAMPLE_RATE

    @property
    def duration_sec(self) -> float:
        return (self.end - self.start) / SAMPLE_RATE

    def chunks(self, frames: int) -> Iterator[Region]:
        step = frames or self.end - self.start
        for start in range(self.start, self.end, step):
            yield Region(start, min(start + step, self.end))


def find_pairs(input_dir: Path) -> Iterator[tuple[str, str, Path, Path]]:
    audio = defaultdict(list)
    midi = defaultdict(list)
    for path in sorted(input_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() in AUDIO_EXTENSIONS:
            audio[path.stem].append(path)
        elif path.suffix.lower() == ".mid":
            midi[path.stem].append(path)
    if not audio and not midi:
        raise ValueError(f"No audio and MIDI pairs in {input_dir}")
    slugs = set()
    for stem in sorted(audio.keys() | midi.keys()):
        if len(audio[stem]) != 1 or len(midi[stem]) != 1:
            raise ValueError(f"Expected exactly one audio file and one MIDI file for {stem!r}")
        slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")
        if not slug or slug in slugs:
            raise ValueError(f"Empty or duplicate instrument slug for {stem!r}: {slug!r}")
        slugs.add(slug)
        yield stem, slug, audio[stem][0], midi[stem][0]


def split_regions(selection: Region, args: argparse.Namespace) -> dict[str, Region]:
    start, val, test, guard = (
        round(sec * SAMPLE_RATE)
        for sec in (args.split_start_sec, args.val_start_sec, args.test_start_sec, args.split_guard_sec)
    )
    if not (0 <= start < val - guard < val + guard < test - guard < test + guard):
        raise ValueError("Split boundaries must be ordered with room for a positive guard on each side")
    blocks = {
        "train": Region(start, val - guard),
        "val": Region(val + guard, test - guard),
        "test": Region(test + guard, selection.end),
    }
    return {
        name: Region(max(selection.start, block.start), min(selection.end, block.end))
        for name, block in blocks.items()
        if max(selection.start, block.start) < min(selection.end, block.end)
    }


def check_split_boundaries(
    blocks: dict[str, Region], sounding_notes: Sequence[NoteEvent], instrument: str
) -> None:
    ordered = list(blocks.items())
    for (left_name, left), (right_name, right) in zip(ordered, ordered[1:]):
        if any(note.onset_sec < left.end_sec and note.offset_sec > right.start_sec for note in sounding_notes):
            raise ValueError(
                f"{instrument}: a sustained note spans the {left_name}/{right_name} gap. "
                "Increase --split-guard-sec or move the split boundary."
            )


def read_chunk(source: sf.SoundFile, region: Region) -> np.ndarray:
    rate = source.samplerate
    count = region.end - region.start
    if rate == SAMPLE_RATE:
        source.seek(region.start)
        samples = source.read(count, dtype="float32", always_2d=True)
    else:
        gcd = math.gcd(rate, SAMPLE_RATE)
        up, down = SAMPLE_RATE // gcd, rate // gcd
        # Align the read origin with both sample clocks and provide FIR context.
        context = math.ceil(10 * max(up, down) / up)
        origin = max(0, (region.start * down // up - context) // down * down)
        stop = min(len(source), (region.end * down + up - 1) // up + context)
        source.seek(origin)
        samples = source.read(stop - origin, dtype="float32", always_2d=True)
        resampled = resample_poly(samples, up, down, axis=0)
        first = region.start - origin * up // down
        samples = resampled[first:first + count]
    if len(samples) != count:
        raise ValueError(f"Expected {count} resampled frames, got {len(samples)}")
    if source.channels == 1:
        samples = np.repeat(samples, 2, axis=1)
    return samples


def write_labels(
    folder: Path, region: Region, notes: Sequence[NoteEvent], pedals: Sequence[PedalEvent]
) -> tuple[int, int]:
    start, end = region.start_sec, region.end_sec
    note_count = pedal_count = 0
    with (folder / "performance.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("time", "duration", "key", "velocity", "event_type"))
        for note in notes:
            if start <= note.onset_sec < end and note.offset_sec > note.onset_sec:
                onset = note.onset_sec - start
                offset = region.duration_sec if note.offset_sec >= end else note.offset_sec - start
                writer.writerow((onset, offset - onset, note.midi_key, note.velocity, "note"))
                note_count += 1
    with (folder / "performance.pedal.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("time", "duration", "value"))
        for pedal in pedals:
            if max(start, pedal.onset_sec) < min(end, pedal.offset_sec):
                onset = max(start, pedal.onset_sec) - start
                offset = region.duration_sec if pedal.offset_sec >= end else pedal.offset_sec - start
                writer.writerow((onset, offset - onset, pedal.value))
                pedal_count += 1
    return note_count, pedal_count


def export_pair(
    output: Path, pair: tuple[str, str, Path, Path], args: argparse.Namespace,
    selection: Region, blocks: dict[str, Region],
) -> list[dict]:
    instrument, slug, audio_path, midi_path = pair
    all_notes, pedals, _ = parse_midi_file(midi_path, include_out_of_range=True)
    notes = []
    oor = []
    for note in all_notes:
        (notes if MIDI_KEY_MIN <= note.midi_key <= MIDI_KEY_MAX else oor).append(note)
    sounding_oor = sustain_extend_notes(oor, pedals, include_out_of_range=True)
    if blocks:
        sounding_notes = sustain_extend_notes(all_notes, pedals, include_out_of_range=True)
        check_split_boundaries(blocks, sounding_notes, instrument)

    regions = {}
    if args.layout != "split":
        regions["eval_all"] = selection
    held_out = instrument in HELD_OUT_TIMBRES
    for name, block in blocks.items():
        if (name == "test") == held_out:
            regions[f"split/{name}"] = block

    records = []
    with sf.SoundFile(audio_path, mode="r") as source:
        if source.channels not in (1, 2):
            raise ValueError(f"Expected mono or stereo audio in {audio_path}")
        audio_end = len(source) * SAMPLE_RATE // source.samplerate
        for subset, region in regions.items():
            capped_end = min(region.end, audio_end)
            if region.start >= capped_end:
                continue
            for chunk in Region(region.start, capped_end).chunks(round(args.chunk_sec * SAMPLE_RATE)):
                overlaps = sum(
                    chunk.start_sec <= note.onset_sec < chunk.end_sec
                    or (note.onset_sec < chunk.start_sec < note.offset_sec + args.oor_tail_sec)
                    for note in sounding_oor
                )
                dropped = sum(chunk.start_sec <= note.onset_sec < chunk.end_sec for note in oor)
                record = {
                    "subset": subset,
                    "instrument": instrument,
                    "instrument_slug": slug,
                    "source_audio": audio_path.name,
                    "source_midi": midi_path.name,
                    "start_sec": chunk.start_sec,
                    "end_sec": chunk.end_sec,
                    "duration_sec": chunk.duration_sec,
                    "oor_notes_overlapping_chunk": overlaps,
                    "oor_onsets_in_chunk": dropped,
                }
                records.append(record)
                if overlaps > args.max_oor_notes_per_chunk:
                    record.update(status="skipped_oor", note_count=0, pedal_count=0)
                    continue
                clip = f"frames-{chunk.start:09d}-{chunk.end:09d}"
                stem = Path(subset) / slug / clip / "performance"
                folder = (output / stem).parent
                folder.mkdir(parents=True)
                samples = read_chunk(source, chunk)
                extension = args.audio_format
                sf.write(output / stem.with_suffix(f".{extension}"), samples, SAMPLE_RATE, subtype="PCM_16")
                note_count, pedal_count = write_labels(folder, chunk, notes, pedals)
                record.update(
                    status="written", sample=stem.as_posix(), note_count=note_count, pedal_count=pedal_count
                )
    return records


def summarize(records, subsets):
    summary = {}
    for subset in subsets:
        candidates = [record for record in records if record["subset"] == subset]
        written = [record for record in candidates if record["status"] == "written"]
        skipped = [record for record in candidates if record["status"] == "skipped_oor"]
        summary[subset] = {
            "chunks_written": len(written),
            "chunks_skipped_oor": len(skipped),
            "timbres_written": sorted({record["instrument"] for record in written}),
            "duration_sec": math.fsum(record["duration_sec"] for record in written),
            "duration_skipped_oor_sec": math.fsum(record["duration_sec"] for record in skipped),
            "note_count": sum(record["note_count"] for record in written),
            "pedal_interval_count": sum(record["pedal_count"] for record in written),
            "dropped_oor_note_onsets": sum(record["oor_onsets_in_chunk"] for record in candidates),
            "dropped_oor_note_onsets_in_written_chunks": sum(record["oor_onsets_in_chunk"] for record in written),
        }
    return summary


def convert(args: argparse.Namespace) -> dict:
    input_dir = args.input_dir.resolve(strict=True)
    output_dir = args.output_dir.resolve()
    if output_dir.is_relative_to(input_dir):
        raise ValueError("Output must be outside the input directory")
    if output_dir.exists():
        raise ValueError(f"Output already exists: {output_dir}")
    pairs = list(find_pairs(input_dir))
    selection = Region(round(args.start_sec * SAMPLE_RATE), round(args.end_sec * SAMPLE_RATE))
    if selection.start >= selection.end:
        raise ValueError("Selected interval must contain at least one output audio frame")
    blocks = split_regions(selection, args) if args.layout != "eval-all" else {}
    subsets = []
    if args.layout != "split":
        subsets.append("eval_all")
    if args.layout != "eval-all":
        subsets.extend(("split/train", "split/val", "split/test"))

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temp:
        staging = Path(temp)
        for subset in subsets:
            (staging / subset).mkdir(parents=True)
        records = []
        for pair in pairs:
            records.extend(export_pair(staging, pair, args, selection, blocks))
        summary = summarize(records, subsets)
        manifest = {
            "version": 1,
            "input_dir": str(input_dir),
            "source_pair_count": len(pairs),
            "sample_rate_hz": SAMPLE_RATE,
            "channels": 2,
            "audio_format": args.audio_format,
            "selection_sec": [selection.start_sec, selection.end_sec],
            "chunk_sec": args.chunk_sec,
            "max_oor_notes_per_chunk": args.max_oor_notes_per_chunk,
            "oor_release_tail_sec": args.oor_tail_sec,
            "split_hygiene": {
                "effective_time_blocks_sec": {
                    name: [region.start_sec, region.end_sec] for name, region in blocks.items()
                },
                "guard_sec_each_side": args.split_guard_sec,
                "test_only_timbres": list(HELD_OUT_TIMBRES),
                "performance_shared_across_timbres": True,
                "eval_all_overlaps_split": "eval_all" in subsets and bool(blocks),
                "eval_all_use": "Zero-shot evaluation before training or tuning on this dataset.",
            },
            "summary": summary,
            "chunks": records,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(output_dir)
    return manifest


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the converted dataset")
    parser.add_argument("--layout", choices=("both", "eval-all", "split"), default="both")
    parser.add_argument("--audio-format", choices=("flac", "wav"), default="flac")
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--end-sec", type=float, default=696.0)
    parser.add_argument("--chunk-sec", type=float, default=60.0, help="Use 0 for one chunk per selected block")
    parser.add_argument(
        "--max-oor-notes-per-chunk", type=int, default=0,
        help="Skip chunks with more out-of-range overlaps. Higher thresholds retain those sounds in the audio.",
    )
    parser.add_argument("--oor-tail-sec", type=float, default=1.0, help="Release tail after out-of-range note or sustain end")
    parser.add_argument("--split-start-sec", type=float, default=96.0)
    parser.add_argument("--val-start-sec", type=float, default=576.0)
    parser.add_argument("--test-start-sec", type=float, default=636.0)
    parser.add_argument("--split-guard-sec", type=float, default=1.0, help="Seconds excluded on each side of a split boundary")
    args = parser.parse_args(argv)
    for name, value in vars(args).items():
        if name.endswith("_sec") and (not math.isfinite(value) or value < 0):
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if args.max_oor_notes_per_chunk < 0:
        parser.error("--max-oor-notes-per-chunk must be nonnegative")
    if 0 < args.chunk_sec < 1 / SAMPLE_RATE:
        parser.error("--chunk-sec must be 0 or at least one audio frame")
    try:
        manifest = convert(args)
    except (OSError, ValueError, sf.LibsndfileError) as error:
        parser.error(str(error))
    print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()
