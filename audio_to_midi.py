import argparse
import math
from pathlib import Path
from typing import Optional, Sequence

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import modelutil
from audio_to_midi_dataset import (
    MODEL_AUDIO_LENGTH,
    AudioToMidiDatasetLoader,
    plot_embedding,
    plot_frequency_domain_audio,
    plot_output_probs,
    visualize_sample,
)
from infer import (
    get_model_attention_size,
    get_model_rope_length,
    get_model_sample_rate,
    load_newest_checkpoint,
    predict_and_stitch,
    require_finger_release_head,
    write_midi_file,
)
from labels import (
    build_finger_release_packed_probs,
    decode_finger_release_probs,
    decode_packed_probs,
)
from model import model_config
from rope import precompute_frequencies
from train import (
    compute_model_output_frames,
    compute_testset_loss,
    compute_testset_loss_individual,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="audio_to_midi a utility to convert piano audio files to midi events."
    )
    parser.add_argument("path", help="The path to the audio file or directory for validation")
    parser.add_argument("output", help="The output MIDI file", nargs="?")
    parser.add_argument(
        "--visualize-audio",
        help="Visualize the audio samples and event probabilities using matplotlib",
        action="store_true",
    )
    parser.add_argument(
        "--validation",
        help="Test the provided validation set on the model",
        action="store_true",
    )
    parser.add_argument(
        "--individual",
        help="Report losses on individual samples in the validation set",
        action="store_true",
    )
    parser.add_argument(
        "--emit-pedal-cc",
        action="store_true",
        help=(
            "Also emit decoded sustain pedal (CC64) events in the output MIDI. "
            "Disabled by default because acoustic note durations already include sustain-pedal "
            "ringing, avoiding double-sustain overhang during DAW/synth playback."
        ),
    )
    parser.add_argument(
        "--finger-release",
        action="store_true",
        help=(
            "Decode playable finger-release (raw key-up) note durations from the auxiliary "
            "key_frame and key_offset heads instead of sustain-extended acoustic durations "
            "(calibrated preset: onset=0.40, key_offset=0.15, key_frame=0.30, ocf=0, min_gap=1, "
            "pedal_extend=None). Pair with --emit-pedal-cc to include CC64 sustain pedal events. "
            "Requires a checkpoint trained with --finger-release-head."
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.validation and args.finger_release:
        parser.error("--finger-release is only supported for audio-to-MIDI inference (cannot be combined with --validation).")

    key = jax.random.PRNGKey(1234)
    current_directory = Path(__file__).resolve().parent
    checkpoint_path = current_directory / "audio_to_midi_checkpoints"
    plotted = False

    if not args.validation:
        audio_to_midi, state = load_newest_checkpoint(checkpoint_path)
        if args.finger_release:
            require_finger_release_head(audio_to_midi)
        audio_file = Path(args.path)
        if not audio_file.exists():
            raise FileNotFoundError(f"The specified audio file {audio_file} does not exist!")

        overlap = 0.5
        sample_rate = get_model_sample_rate(audio_to_midi)
        audio_samples = modelutil.load_full_audio(str(audio_file), sample_rate)
        valid_samples = int(audio_samples.shape[1])
        window_size = round(MODEL_AUDIO_LENGTH * sample_rate)
        overlap_samples = round(overlap * sample_rate)
        step = window_size - overlap_samples
        n_windows = max(1, math.ceil((valid_samples - overlap_samples) / step))
        windows = []
        for i in range(n_windows):
            chunk = audio_samples[:, i * step : i * step + window_size]
            if chunk.shape[1] < window_size:
                chunk = jnp.pad(
                    chunk,
                    ((0, 0), (0, window_size - chunk.shape[1])),
                    constant_values=(0, 0),
                )
            windows.append(chunk)
        sample_windows = jnp.stack(windows)
        window_duration = MODEL_AUDIO_LENGTH
        print("Loaded samples")

        individual_probs, stitched_probs, duration_per_frame = predict_and_stitch(
            audio_to_midi,
            state,
            sample_windows,
            window_duration,
            overlap=overlap,
            valid_samples=valid_samples,
            sample_rate=sample_rate,
            include_finger_release=args.finger_release,
        )

        print(f"Stitched probs shape: {stitched_probs.shape}")
        stitched_np = np.asarray(stitched_probs, dtype=np.float32)
        if args.finger_release:
            decoded = decode_finger_release_probs(
                stitched_np, duration_per_frame=duration_per_frame
            )
            plot_probs = build_finger_release_packed_probs(stitched_np)
        else:
            decoded = decode_packed_probs(stitched_np, duration_per_frame=duration_per_frame)
            plot_probs = stitched_np
        if args.output:
            print(f"Writing MIDI file to {args.output}")
            write_midi_file(
                decoded.notes,
                duration_per_frame,
                args.output,
                pedal_events=decoded.pedals if args.emit_pedal_cc else None,
            )

        if args.visualize_audio and plot_probs.shape[0] > 0:
            for i in range(individual_probs.shape[0]):
                window_plot_probs = (
                    build_finger_release_packed_probs(
                        np.asarray(individual_probs[i], dtype=np.float32)
                    )
                    if args.finger_release
                    else individual_probs[i]
                )
                visualize_sample(args.path, sample_windows[i], window_plot_probs)
                plt.show(block=False)
                plotted = True

        if plot_probs.shape[0] > 0:
            plot_output_probs(args.path, duration_per_frame, plot_probs)
            plt.show(block=False)
            plotted = True

    if args.validation:
        audio_to_midi, state = load_newest_checkpoint(checkpoint_path, ensemble_select=None)
        validation_dir = Path(args.path)
        rope_freqs = precompute_frequencies(
            get_model_attention_size(audio_to_midi),
            get_model_rope_length(audio_to_midi),
        )

        num_model_output_frames = compute_model_output_frames(
            1,
            AudioToMidiDatasetLoader.SAMPLE_RATE,
            MODEL_AUDIO_LENGTH,
            audio_to_midi,
            state,
            rope_freqs,
        )
        if args.individual:
            losses = compute_testset_loss_individual(
                audio_to_midi,
                state,
                rope_freqs,
                validation_dir,
                num_model_output_frames,
                key,
                sharding=None,
            )
            for sample_name, sample_losses in losses.items():
                loss = sample_losses["loss"]
                hit_rate = sample_losses["hit_rate"]
                eventized_diff = sample_losses["eventized_diff"]
                mir_eval_m = sample_losses["mir_eval"][0] if sample_losses.get("mir_eval") else None
                if mir_eval_m is not None:
                    print(
                        f"{sample_name}\t{mir_eval_m.format_summary()}\tloss={loss}\teventized_diff={eventized_diff}"
                    )
                else:
                    phantom_note_diff = sample_losses["phantom_note_diff"]
                    missed_note_diff = sample_losses["missed_note_diff"]
                    print(
                        f"{sample_name}\t{loss}\t{hit_rate}\t{eventized_diff}\t{phantom_note_diff}\t{missed_note_diff}"
                    )
        else:
            eval_result = compute_testset_loss(
                audio_to_midi,
                state,
                rope_freqs,
                validation_dir,
                num_model_output_frames,
                key,
                sharding=None,
            )
            loss = eval_result["loss"]
            hit_rate = eval_result["hit_rate"]
            eventized_diff = eval_result["eventized_diff"]
            mir_eval_metrics = eval_result.get("mir_eval")
            if mir_eval_metrics:
                print(mir_eval_metrics[0].format_summary("mir_eval:"))
            print(f"Validation loss: {loss}")
            print(f"Hit rate (legacy): {hit_rate}")
            print(f"Eventized diff: {eventized_diff}")

    if plotted:
        plt.show()  # Wait for matplotlib


if __name__ == "__main__":
    main()
