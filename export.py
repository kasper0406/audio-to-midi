import argparse
from pathlib import Path
from typing import Optional, Sequence

import jax
import equinox.internal as eqxi
from jax._src.lib.mlir import ir
from jax._src.interpreters import mlir as jax_mlir
from jax.export import export
import matplotlib.pyplot as plt

from export_transforms import fp32_input_region_selector, prepare_model_for_coreml_export
from infer import change_fp_precision, get_model_attention_size, load_newest_checkpoint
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
    optimize: bool = False,
    include_finger_release: bool = True,
):
    """Export model.predict to a parsed StableHLO MLIR module (portable CPU/XLA ops).

    ``optimize`` traces the export-only, numerically equivalent form of the model
    (einsum attention, rotate-half RoPE; see ``export_transforms``) instead of
    the training forward pass.
    """
    context = jax_mlir.make_ir_context()
    input_sample_count = int(duration * sample_rate)
    example_samples = jnp.zeros((2, input_sample_count), dtype=dtype)

    export_model = change_fp_precision(model, dtype)
    export_state = change_fp_precision(state, dtype)

    if attention_size is None:
        attention_size = get_model_attention_size(export_model)
    # The tables stay float32, like in training: RoPE computes in the table dtype.
    rope_freqs = precompute_frequencies(attention_size, max_pos)
    if optimize:
        export_model = prepare_model_for_coreml_export(export_model)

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
        if not include_finger_release and hasattr(probs, "core_heads"):
            return probs.core_heads()
        return probs

    # Target portable CPU/XLA StableHLO so dot_product_attention lowers to standard
    # StableHLO ops rather than GPU-only cuDNN custom_calls.
    jax_exported = export(infer_fn, platforms=("cpu",))(example_samples)
    mlir_text = jax_exported.mlir_module()
    hlo_module = ir.Module.parse(mlir_text, context=context)
    return jax_exported, hlo_module


COREML_OUTPUT_NAMES = ["onset", "offset", "frame", "velocity", "pedal"]
COREML_FINGER_RELEASE_OUTPUT_NAMES = [*COREML_OUTPUT_NAMES, "key_frame", "key_offset"]

# stablehlo-coreml passes the optimised export relies on (newer releases only).
_GRAPH_FUSION_PASSES = ("common::fuse_layernorm", "common::fuse_matmul_to_linear")


def build_coreml_pass_pipeline(
    *,
    optimize: bool = True,
    unroll_transformer: bool = True,
    fp16_compute: bool | None = None,
):
    """The Core ML pass pipeline for ``export_model_to_coreml``.

    ``optimize=True``: stablehlo-coreml's layer-norm and dense-layer fusions and,
    with ``fp16_compute``, fp16 compute everywhere except the float32 STFT front
    end (``fp32_input_region_selector``). ``optimize=False``: the original export
    -- no fp16 cast pass (unless ``fp16_compute=True``), so every float32 region
    of the JAX program stays float32 -- and without those two fusions, so the
    graph matches older exports.
    """
    from stablehlo_coreml import build_pass_pipeline

    if fp16_compute is None:
        fp16_compute = optimize

    pass_pipeline = build_pass_pipeline()
    if optimize:
        missing = [name for name in _GRAPH_FUSION_PASSES if name not in pass_pipeline.passes]
        if missing and not (fp16_compute and "common::fuse_layernorm" in missing):
            print(
                f"WARNING: the installed stablehlo-coreml has no {', '.join(missing)}; "
                "the exported graph will be larger and slower than intended."
            )
    else:
        pass_pipeline.remove_passes(list(_GRAPH_FUSION_PASSES))

    if fp16_compute and "common::fuse_layernorm" not in pass_pipeline.passes:
        print(
            "WARNING: common::fuse_layernorm is not enabled; "
            "disabling common::add_fp16_cast so unfused LayerNorm stays in float32."
        )
        fp16_compute = False
    if fp16_compute:
        pass_pipeline.set_options("common::add_fp16_cast", {"op_selector": fp32_input_region_selector()})
    else:
        pass_pipeline.remove_passes(["common::add_fp16_cast"])
    if not unroll_transformer:
        # CoreMLTools' loop_invariant_elimination fails on while_loop constant inputs from lax.scan
        pass_pipeline.remove_passes(["common::loop_invariant_elimination"])
    return pass_pipeline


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
    unroll_transformer: bool = True,
    optimize: bool = True,
    fp16_compute: bool | None = None,
    include_finger_release: bool = True,
):
    """Export to Core ML. ``optimize=False`` skips the graph rewrites and fusion passes.

    By default, the optimised export computes in fp16 (STFT front end excepted) only
    for an fp16 export ``dtype``; a float32 export stays float32. Pass ``fp16_compute``
    to control the fp16 cast pass independently of the graph rewrites. Requesting
    ``fp16_compute=True`` requires ``dtype=jnp.float16`` so the stem emits the
    fp32->fp16 STFT boundary.
    """
    if fp16_compute is not None:
        resolved_fp16_compute = bool(fp16_compute)
    else:
        resolved_fp16_compute = bool(optimize and jnp.dtype(dtype) == jnp.float16)
    if resolved_fp16_compute and jnp.dtype(dtype) != jnp.float16:
        raise ValueError(
            f"fp16_compute=True requires dtype=jnp.float16 so the STFT front-end boundary is "
            f"preserved in float32, got dtype={jnp.dtype(dtype)}"
        )

    import coremltools as ct
    from stablehlo_coreml import convert

    _jax_exported, hlo_module = export_model_to_stablehlo(
        model,
        state,
        sample_rate=sample_rate,
        duration=duration,
        attention_size=attention_size,
        max_pos=max_pos,
        dtype=dtype,
        unroll_transformer=unroll_transformer,
        optimize=optimize,
        include_finger_release=include_finger_release,
    )

    pass_pipeline = build_coreml_pass_pipeline(
        optimize=optimize,
        unroll_transformer=unroll_transformer,
        fp16_compute=resolved_fp16_compute,
    )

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
    output_names = (
        COREML_FINGER_RELEASE_OUTPUT_NAMES
        if len(coreml_model.output_description) == len(COREML_FINGER_RELEASE_OUTPUT_NAMES)
        else COREML_OUTPUT_NAMES
    )
    for output_description, new_name in zip(coreml_model.output_description, output_names):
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
        "--output",
        type=Path,
        default=Path("Audio2Midi.mlpackage"),
        help="Output path for the exported CoreML .mlpackage (default: Audio2Midi.mlpackage).",
    )
    parser.add_argument(
        "--ensemble-member",
        type=int,
        default=None,
        help=(
            "0-based ensemble member index to export for single-member Core ML export "
            "(defaults to member 0 with a warning if the checkpoint has M>=2 stacked members)."
        ),
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        default=False,
        help="Skip matplotlib visualization windows after export.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.ensemble_member is not None and args.ensemble_member < 0:
        parser.error(f"--ensemble-member must be >= 0, got {args.ensemble_member}")
    jax.config.update('jax_default_prng_impl', 'unsafe_rbg')

    export_dtype = jnp.float16
    load_kwargs = {"model_replication": False}  # Disable model sharding as it is not supported by coremlutils
    if args.ensemble_member is not None:
        load_kwargs["ensemble_select"] = int(args.ensemble_member)
    # When --ensemble-member is omitted on an M>=2 checkpoint, load_newest_checkpoint emits a loud
    # stderr warning naming --ensemble-member and defaults safely to member 0 for single-member Core ML export.
    model, state = load_newest_checkpoint(args.checkpoint, **load_kwargs)
    model = change_fp_precision(model, export_dtype)
    state = change_fp_precision(state, export_dtype)

    attention_size = get_model_attention_size(model)
    sample_rate = model.dft_stem.sample_rate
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
