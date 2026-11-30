import argparse
from pathlib import Path
from typing import Optional, Sequence

import equinox as eqx
import jax
import equinox.internal as eqxi
from jax._src.lib.mlir import ir
from jax._src.interpreters import mlir as jax_mlir
from jax.export import export
import matplotlib.pyplot as plt

from infer import change_fp_precision, get_model_attention_size, load_newest_checkpoint
from model import model_config
from rope import precompute_frequencies

import jax.numpy as jnp
import numpy as np

# TODO: Figure out a way to not hardcode this
SAMPLE_RATE = 16_000
DURATION = 5.0


def export_model_to_stablehlo(
    model,
    state,
    sample_rate: int = SAMPLE_RATE,
    duration: float = DURATION,
    attention_size: int | None = None,
    max_pos: int = 512,
    dtype=jnp.float16,
    unroll_transformer: bool = True,
):
    """Export model.predict to a parsed StableHLO MLIR module (portable CPU/XLA ops)."""
    context = jax_mlir.make_ir_context()
    input_sample_count = int(duration * sample_rate)
    example_samples = jnp.zeros((2, input_sample_count), dtype=dtype)

    export_model = change_fp_precision(model, dtype)
    export_state = change_fp_precision(state, dtype)

    if attention_size is None:
        attention_size = get_model_attention_size(export_model)
    rope_freqs = precompute_frequencies(attention_size, max_pos)

    @jax.jit
    def infer_fn(samples):
        _logits, probs = eqxi.finalise_fn(
            lambda st, x, rf: export_model.predict(
                st,
                x,
                rf,
                unroll_transformer=unroll_transformer,
                use_fft_stft=False,
                attention_implementation="xla",
            )
        )(export_state, samples, rope_freqs)
        return probs

    # Target portable CPU/XLA StableHLO so dot_product_attention lowers to standard
    # StableHLO ops rather than GPU-only cuDNN custom_calls.
    jax_exported = export(infer_fn, platforms=("cpu",))(example_samples)
    mlir_text = jax_exported.mlir_module()
    hlo_module = ir.Module.parse(mlir_text, context=context)
    return jax_exported, hlo_module


COREML_OUTPUT_NAMES = ["onset", "offset", "frame", "velocity", "pedal"]


def export_model_to_coreml(
    model,
    state,
    *,
    sample_rate: int = SAMPLE_RATE,
    duration: float = DURATION,
    attention_size: int | None = None,
    max_pos: int = 512,
    dtype=jnp.float16,
    save_path: str | Path | None = "Audio2Midi.mlpackage",
    compute_units=None,
    remove_fp16_cast: bool = True,
    unroll_transformer: bool = True,
):
    import coremltools as ct
    from stablehlo_coreml import build_pass_pipeline, convert

    _jax_exported, hlo_module = export_model_to_stablehlo(
        model,
        state,
        sample_rate=sample_rate,
        duration=duration,
        attention_size=attention_size,
        max_pos=max_pos,
        dtype=dtype,
        unroll_transformer=unroll_transformer,
    )

    pass_pipeline = build_pass_pipeline()
    if remove_fp16_cast:
        pass_pipeline.remove_passes(["common::add_fp16_cast"])
    if not unroll_transformer:
        # CoreMLTools' loop_invariant_elimination fails on while_loop constant inputs from lax.scan
        pass_pipeline.remove_passes(["common::loop_invariant_elimination"])

    mil_program = convert(hlo_module, minimum_deployment_target=ct.target.iOS18)
    convert_kwargs = dict(
        source="milinternal",
        minimum_deployment_target=ct.target.iOS18,
        pass_pipeline=pass_pipeline,
    )
    if compute_units is not None:
        convert_kwargs["compute_units"] = compute_units
    coreml_model = ct.convert(mil_program, **convert_kwargs)

    # Rename the input and output fields
    spec = coreml_model.get_spec()
    for input_description, new_name in zip(coreml_model.input_description, ["samples"]):
        ct.utils.rename_feature(spec, input_description, new_name)
    for output_description, new_name in zip(coreml_model.output_description, COREML_OUTPUT_NAMES):
        ct.utils.rename_feature(spec, output_description, new_name)

    weights_dir = coreml_model.weights_dir
    if getattr(coreml_model, "__proxy__", None) is not None:
        coreml_model.__proxy__ = None

    mlmodel_kwargs = {"weights_dir": weights_dir}
    if compute_units is not None:
        mlmodel_kwargs["compute_units"] = compute_units
    coreml_model = ct.models.model.MLModel(spec, **mlmodel_kwargs)

    if save_path is not None:
        coreml_model.save(str(save_path))

    return coreml_model


def plot_output(output):
    fig, ax1 = plt.subplots()

    X = jnp.arange(output.shape[0])
    Y = jnp.arange(output.shape[1])
    c = ax1.pcolor(X, Y, jnp.transpose(output))
    ax1.set(
        title=f"Output",
        xlabel="Temporal",
        ylabel="Features",
    )
    fig.colorbar(c)

    return fig


def build_arg_parser() -> argparse.ArgumentParser:
    default_checkpoint = Path(__file__).resolve().parent / "audio_to_midi_checkpoints"
    parser = argparse.ArgumentParser(description="Export an audio-to-midi checkpoint to CoreML.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=default_checkpoint,
        help="Path to the model checkpoint directory.",
    )
    parser.add_argument(
        "--use-ema",
        action="store_true",
        default=False,
        help="Load FP32 EMA weights ('ema_params') from the checkpoint instead of raw params.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("Audio2Midi.mlpackage"),
        help="Output path for the exported CoreML .mlpackage (default: Audio2Midi.mlpackage).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        default=False,
        help="Skip matplotlib visualization windows after export.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    jax.config.update('jax_default_prng_impl', 'unsafe_rbg')

    export_dtype = jnp.float16
    model, state = load_newest_checkpoint(
        args.checkpoint,
        model_replication=False,  # Disable model sharding as it is not supported by coremlutils
        use_ema=args.use_ema,
    )
    model = change_fp_precision(model, export_dtype)
    state = change_fp_precision(state, export_dtype)

    attention_size = get_model_attention_size(model)
    sample_rate = int(getattr(getattr(model, "dft_stem", None), "sample_rate", SAMPLE_RATE))
    test_samples = np.zeros((2, int(DURATION * sample_rate)), dtype=np.float16)
    rope_freqs = precompute_frequencies(attention_size, 512)
    logits, probs = model.predict(state, test_samples, rope_freqs)
    if not args.no_plot:
        plot_output(probs.frame)

    print("Exporting the model itself...")
    cml_model = export_model_to_coreml(
        model,
        state,
        sample_rate=sample_rate,
        duration=DURATION,
        attention_size=attention_size,
        dtype=export_dtype,
        save_path=args.output,
    )

    print("Done exporting model!")

    print("Attempting to call model...")

    print(f"New input description: {cml_model.input_description}")
    prediction = cml_model.predict({
        "samples": test_samples,
    })
    if not args.no_plot:
        plot_output(prediction["frame"])
        plt.show(block=True)


if __name__ == "__main__":
    main()
