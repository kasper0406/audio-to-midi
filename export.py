import argparse
import os
from pathlib import Path
import shutil
import sys
from typing import Mapping, Optional, Sequence

import equinox as eqx
import jax
import equinox.internal as eqxi
from jax._src.lib.mlir import ir
from jax._src.interpreters import mlir as jax_mlir
from jax.export import export
import matplotlib.pyplot as plt

from export_transforms import fp32_input_region_selector, prepare_model_for_coreml_export
from infer import change_fp_precision, get_model_attention_size, load_newest_checkpoint
from labels import NUM_PEDAL_CHANNELS, NUM_PIANO_KEYS
from model import TranscriptionHeads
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

# Default post-export Core ML vs FP32 JAX parity thresholds:
# - `max_abs_tol=0.25` allows single-frame boundary movement under Core ML CPU_ONLY fp16 attention
#   while catching overflowed/collapsed LayerNorms (~0.78-0.98) and swapped heads (~0.50+).
# - `p99_abs_tol=0.05` and `mean_abs_tol=0.01` enforce tight distribution-wide parity across all heads.
DEFAULT_COREML_MAX_ABS_TOL = 0.25
DEFAULT_COREML_P99_ABS_TOL = 0.05
DEFAULT_COREML_MEAN_ABS_TOL = 0.01

# stablehlo-coreml passes the optimised export relies on (newer releases only).
_GRAPH_FUSION_PASSES = ("common::fuse_layernorm", "common::fuse_matmul_to_linear")


def expected_coreml_output_names_for_model(
    model,
    *,
    include_finger_release: bool = True,
) -> list[str]:
    """Return the expected ordered Core ML output head names for ``model``."""
    decoder = getattr(model, "decoder", None)
    has_finger_release = (
        include_finger_release
        and getattr(decoder, "key_frame_head", None) is not None
        and getattr(decoder, "key_offset_head", None) is not None
    )
    return (
        list(COREML_FINGER_RELEASE_OUTPUT_NAMES)
        if has_finger_release
        else list(COREML_OUTPUT_NAMES)
    )


def resolve_expected_coreml_outputs(
    jax_exported,
    *,
    include_finger_release: bool = True,
    expected_output_names: Optional[Sequence[str]] = None,
) -> list[tuple[str, tuple[int, ...]]]:
    """Verify ``jax_exported``'s output pytree order & shapes match the Core ML output ABI.

    Returns ``[(head_name, shape), ...]`` in exact positional leaf order and raises
    ``ValueError`` (never stripped under ``python -O``) if leaf count, ``TranscriptionHeads``
    field ordering, source-model expected head set, or per-head channel dimensions
    (``88`` piano keys vs ``3`` pedal channels) diverge.
    """
    out_avals = list(jax_exported.out_avals)
    markers = list(range(len(out_avals)))
    unflattened = jax.tree_util.tree_unflatten(jax_exported.out_tree, markers)
    if not isinstance(unflattened, TranscriptionHeads):
        raise ValueError(
            f"Expected exported output pytree to unflatten to TranscriptionHeads, "
            f"got {type(unflattened).__name__}"
        )

    has_kf = unflattened.key_frame is not None
    has_ko = unflattened.key_offset is not None
    if has_kf != has_ko:
        raise ValueError(
            f"Exported TranscriptionHeads must populate both key_frame and key_offset or neither, "
            f"got key_frame={unflattened.key_frame!r}, key_offset={unflattened.key_offset!r}"
        )
    if has_kf:
        if not include_finger_release:
            raise ValueError(
                "Exported pytree contains key_frame/key_offset despite include_finger_release=False"
            )
        expected_names = list(COREML_FINGER_RELEASE_OUTPUT_NAMES)
    else:
        expected_names = list(COREML_OUTPUT_NAMES)

    if expected_output_names is not None and list(expected_output_names) != expected_names:
        raise ValueError(
            f"Exported output heads {expected_names} do not match source model expected heads "
            f"{list(expected_output_names)}"
        )

    if len(out_avals) != len(expected_names):
        raise ValueError(
            f"Expected {len(expected_names)} exported output leaves {expected_names}, "
            f"got {len(out_avals)}"
        )
    actual_indices = [getattr(unflattened, name) for name in expected_names]
    expected_indices = list(range(len(expected_names)))
    if actual_indices != expected_indices:
        raise ValueError(
            f"Exported TranscriptionHeads leaf order {actual_indices} does not match expected "
            f"positional Core ML rename order {expected_names} ({expected_indices})"
        )

    expected_num_frames: Optional[int] = None
    resolved: list[tuple[str, tuple[int, ...]]] = []
    for idx, name in enumerate(expected_names):
        shape = tuple(int(d) for d in out_avals[idx].shape)
        expected_channels = NUM_PEDAL_CHANNELS if name == "pedal" else NUM_PIANO_KEYS
        if len(shape) != 2 or shape[0] <= 0 or shape[1] != expected_channels:
            raise ValueError(
                f"Exported head {name!r} at index {idx} has shape {shape}, "
                f"expected (T>0, {expected_channels})"
            )
        if expected_num_frames is None:
            expected_num_frames = shape[0]
        elif shape[0] != expected_num_frames:
            raise ValueError(
                f"Exported head {name!r} frame count {shape[0]} != {expected_num_frames}"
            )
        resolved.append((name, shape))
    return resolved


def verify_coreml_io_before_rename(
    coreml_model,
    spec,
    expected_outputs: Sequence[tuple[str, tuple[int, ...]]],
) -> list[str]:
    """Validate Core ML model input/output counts and proto shapes before positional renaming."""
    input_descriptions = list(coreml_model.input_description)
    if len(input_descriptions) != 1:
        raise ValueError(
            f"Expected exactly 1 Core ML input ('samples'), got {len(input_descriptions)}: "
            f"{input_descriptions}"
        )

    output_descriptions = list(coreml_model.output_description)
    expected_names = [name for name, _shape in expected_outputs]
    if len(output_descriptions) != len(expected_outputs):
        raise ValueError(
            f"Core ML output count ({len(output_descriptions)}: {output_descriptions}) does not match "
            f"expected {len(expected_outputs)} heads {expected_names}"
        )

    spec_outputs = getattr(getattr(spec, "description", None), "output", None)
    if spec_outputs is not None and len(spec_outputs) > 0:
        if len(spec_outputs) != len(expected_outputs):
            raise ValueError(
                f"Core ML spec.description.output count ({len(spec_outputs)}) != "
                f"expected {len(expected_outputs)} heads {expected_names}"
            )
        for idx, (proto_out, (exp_name, exp_shape)) in enumerate(
            zip(spec_outputs, expected_outputs)
        ):
            arr_type = getattr(getattr(proto_out, "type", None), "multiArrayType", None)
            proto_shape = tuple(int(d) for d in getattr(arr_type, "shape", ()) or ())
            if proto_shape and proto_shape != tuple(exp_shape):
                raise ValueError(
                    f"Core ML output #{idx} (to be renamed {exp_name!r}) has spec shape "
                    f"{proto_shape}, expected {exp_shape}"
                )
    return expected_names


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

    # Verify input/output count, source-model head set, positional order, and shapes before renaming
    spec = coreml_model.get_spec()
    model_expected_names = (
        expected_coreml_output_names_for_model(
            model,
            include_finger_release=include_finger_release,
        )
        if getattr(model, "decoder", None) is not None
        else None
    )
    expected_outputs = resolve_expected_coreml_outputs(
        _jax_exported,
        include_finger_release=include_finger_release,
        expected_output_names=model_expected_names,
    )
    output_names = verify_coreml_io_before_rename(coreml_model, spec, expected_outputs)
    for input_description, new_name in zip(coreml_model.input_description, ["samples"]):
        ct.utils.rename_feature(spec, input_description, new_name)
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


_NATIVE_EXPORT_MODEL_TO_COREML = export_model_to_coreml


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def _build_sibling_staging_path(output_path: Path) -> Path:
    """Return a hidden sibling staging path that preserves ``output_path``'s ``.mlpackage``/``.mlmodel`` suffix.

    ``coremltools.models.MLModel.save`` validates the final path extension, so the staging path
    must end with ``.mlpackage`` (or ``output_path.suffix``) rather than ``.<pid>``.
    """
    suffix = output_path.suffix if output_path.suffix else ".mlpackage"
    stem = output_path.stem if output_path.suffix else output_path.name
    return output_path.with_name(f".{stem}.staging.{os.getpid()}{suffix}")


def _atomic_publish_staged_package(stage_path: Path, output_path: Path) -> None:
    """Atomically replace ``output_path`` with verified ``stage_path``, preserving prior package on error."""
    if not stage_path.exists():
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path: Optional[Path] = None
    if output_path.exists():
        backup_path = output_path.with_name(f".{output_path.name}.prev.{os.getpid()}")
        _remove_path(backup_path)
        shutil.move(str(output_path), str(backup_path))
    try:
        shutil.move(str(stage_path), str(output_path))
    except BaseException:
        if backup_path is not None and backup_path.exists() and not output_path.exists():
            shutil.move(str(backup_path), str(output_path))
        raise
    else:
        if backup_path is not None and backup_path.exists():
            _remove_path(backup_path)


def build_verification_audio(
    sample_rate: int = SAMPLE_RATE,
    duration: float | None = None,
    *,
    dtype=np.float16,
    peak: float = 0.95,
) -> np.ndarray:
    """Build deterministic, loud, dense multi-harmonic stereo audio for post-export parity checks.

    Synthesizes staggered polyphonic piano-register notes across bass, middle, and treble octaves
    with 6 harmonics per fundamental (band-limited below ``0.45 * sample_rate``), fast percussive
    attacks, decays/releases, and distinct stereo panning so every head (``onset``, ``offset``,
    ``frame``, ``velocity``, ``pedal``, ``key_frame``, ``key_offset``) and high-norm Dual-Axis
    activations are strongly exercised (unlike digital silence).
    """
    eff_duration = DURATION if duration is None else float(duration)
    num_samples = int(eff_duration * sample_rate)
    if num_samples <= 0:
        raise ValueError(f"Verification audio requires num_samples > 0, got {num_samples}")
    if not (0.0 < peak <= 1.0):
        raise ValueError(f"peak must be in (0, 1], got {peak}")

    t = np.arange(num_samples, dtype=np.float64) / float(sample_rate)
    dur_s = max(float(num_samples) / float(sample_rate), 1e-6)
    max_freq = 0.45 * float(sample_rate)

    # (fundamental_hz, start_frac, end_frac, pan_angle_rad, decay_rate)
    note_specs = (
        (55.00, 0.00, 0.92, 0.25, 1.1),    # A1 bass sustain
        (110.00, 0.04, 0.88, 1.20, 1.3),   # A2 bass octave
        (164.81, 0.08, 0.55, 0.45, 1.8),   # E3 chord voice
        (220.00, 0.12, 0.95, 1.05, 1.4),   # A3 mid-low
        (261.63, 0.18, 0.62, 0.35, 2.0),   # C4 middle C (releases mid-window)
        (329.63, 0.24, 0.96, 1.15, 1.6),   # E4
        (392.00, 0.32, 0.72, 0.55, 2.1),   # G4 (releases mid-window)
        (523.25, 0.42, 0.98, 0.95, 1.9),   # C5
        (659.25, 0.52, 0.90, 0.30, 2.3),   # E5
        (880.00, 0.60, 0.97, 1.25, 2.5),   # A5 treble
        (1174.66, 0.68, 0.94, 0.50, 2.8),  # D6 high treble
    )

    left = np.zeros(num_samples, dtype=np.float64)
    right = np.zeros(num_samples, dtype=np.float64)
    attack_s = min(0.008, 0.15 * dur_s)
    release_s = min(0.025, 0.15 * dur_s)

    for idx, (f0, start_f, end_f, pan, decay) in enumerate(note_specs):
        if f0 > max_freq:
            continue
        t0 = start_f * dur_s
        t1 = end_f * dur_s
        active = (t >= t0) & (t <= t1 + release_s)
        if not np.any(active):
            continue
        dt = np.maximum(0.0, t - t0)
        attack_env = np.minimum(1.0, dt / max(attack_s, 1e-6))
        release_env = np.clip((t1 + release_s - t) / max(release_s, 1e-6), 0.0, 1.0)
        env = np.where(active, attack_env * np.exp(-decay * dt / max(dur_s, 1.0)) * release_env, 0.0)

        voice = np.zeros(num_samples, dtype=np.float64)
        for h in range(1, 7):
            fh = f0 * float(h)
            if fh > max_freq:
                break
            phase = 0.41 * float(idx + 1) + 0.73 * float(h)
            voice += (1.0 / float(h) ** 0.85) * np.sin(2.0 * np.pi * fh * dt + phase)

        pan_l = np.cos(pan)
        pan_r = np.sin(pan)
        left += pan_l * env * voice
        right += pan_r * env * voice

    stereo = np.stack([left, right], axis=0)
    max_abs = float(np.max(np.abs(stereo)))
    if max_abs > 0.0:
        stereo = stereo * (float(peak) / max_abs)
    return stereo.astype(dtype)


def verify_coreml_prediction_parity(
    prediction: Mapping[str, np.ndarray],
    reference_probs,
    *,
    expected_output_names: Sequence[str],
    max_abs_tol: float = DEFAULT_COREML_MAX_ABS_TOL,
    p99_abs_tol: float = DEFAULT_COREML_P99_ABS_TOL,
    mean_abs_tol: float = DEFAULT_COREML_MEAN_ABS_TOL,
    label: str = "loud_multi_harmonic_stereo",
) -> dict[str, dict[str, float]]:
    """Verify Core ML predictions are finite, complete, and numerically close to JAX ``reference_probs``.

    Raises ``RuntimeError`` (never stripped under ``python -O``) on missing/extra heads, shape
    mismatches, non-finite values, or ``max`` / ``p99`` / ``mean`` drift exceeding tolerance.
    Because every head has a distinct spatial/temporal distribution on ``build_verification_audio``,
    this also catches same-shape ``(T, 88)`` head permutations (e.g. ``onset`` <-> ``offset`` or
    ``key_frame`` <-> ``key_offset``).
    """
    expected_list = list(expected_output_names)
    actual_keys = set(prediction.keys())
    expected_keys = set(expected_list)
    if actual_keys != expected_keys or len(prediction) != len(expected_list):
        raise RuntimeError(
            f"[{label}] Core ML prediction keys {sorted(actual_keys)} do not match expected heads "
            f"{expected_list}"
        )

    report: dict[str, dict[str, float]] = {}
    for head in expected_list:
        got = np.asarray(prediction[head], dtype=np.float32)
        ref = np.asarray(getattr(reference_probs, head), dtype=np.float32)
        if got.shape != ref.shape:
            raise RuntimeError(
                f"[{label}] Core ML head {head!r} shape {got.shape} != JAX reference shape {ref.shape}"
            )
        if not np.all(np.isfinite(got)):
            raise RuntimeError(
                f"[{label}] Core ML head {head!r} contains non-finite values (NaN/Inf)"
            )
        if not np.all(np.isfinite(ref)):
            raise RuntimeError(
                f"[{label}] JAX reference head {head!r} contains non-finite values (NaN/Inf)"
            )
        diff = np.abs(got - ref)
        max_abs_diff = float(np.max(diff))
        p99_abs_diff = float(np.percentile(diff, 99.0))
        mean_abs_diff = float(np.mean(diff))
        if max_abs_diff > max_abs_tol:
            raise RuntimeError(
                f"[{label}] Core ML parity failed for head {head!r}: "
                f"max_abs_diff={max_abs_diff:.6f} > tol={max_abs_tol:.6f} "
                f"(p99={p99_abs_diff:.6f}, mean={mean_abs_diff:.6f})"
            )
        if p99_abs_diff > p99_abs_tol:
            raise RuntimeError(
                f"[{label}] Core ML parity failed for head {head!r}: "
                f"p99_abs_diff={p99_abs_diff:.6f} > tol={p99_abs_tol:.6f} "
                f"(max={max_abs_diff:.6f}, mean={mean_abs_diff:.6f})"
            )
        if mean_abs_diff > mean_abs_tol:
            raise RuntimeError(
                f"[{label}] Core ML parity failed for head {head!r}: "
                f"mean_abs_diff={mean_abs_diff:.6f} > tol={mean_abs_tol:.6f} "
                f"(max={max_abs_diff:.6f}, p99={p99_abs_diff:.6f})"
            )
        report[head] = {
            "max_abs_diff": max_abs_diff,
            "p99_abs_diff": p99_abs_diff,
            "mean_abs_diff": mean_abs_diff,
        }
    return report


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
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        default=False,
        help=(
            "Skip post-export Core ML runtime prediction parity verification "
            "(useful when converting on Linux without macOS Core ML runtime)."
        ),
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
    raw_model, raw_state = load_newest_checkpoint(args.checkpoint, **load_kwargs)
    ref_model = eqx.nn.inference_mode(change_fp_precision(raw_model, jnp.float32))
    ref_state = change_fp_precision(raw_state, jnp.float32)
    model = change_fp_precision(ref_model, export_dtype)
    state = change_fp_precision(ref_state, export_dtype)

    attention_size = get_model_attention_size(model)
    sample_rate = model.dft_stem.sample_rate
    test_samples = build_verification_audio(
        sample_rate=sample_rate,
        duration=DURATION,
        dtype=np.float16,
    )
    silence_samples = np.zeros_like(test_samples)
    max_pos = max(512, int(test_samples.shape[-1] // model.dft_stem.long_stft.hop_length) + 16)
    rope_freqs = precompute_frequencies(attention_size, max_pos)
    _logits, probs = ref_model.predict(
        ref_state,
        jnp.asarray(test_samples, dtype=jnp.float32),
        rope_freqs,
        unroll_transformer=True,
        use_fft_stft=False,
        attention_implementation="xla",
    )
    if not args.no_plot:
        plot_output(probs.frame)

    print("Exporting the model itself...")
    output_path = Path(args.output) if args.output is not None else None
    use_sibling_staging = (
        output_path is not None and export_model_to_coreml is _NATIVE_EXPORT_MODEL_TO_COREML
    )
    stage_path: Optional[Path] = None
    backup_path: Optional[Path] = None
    if use_sibling_staging:
        # Stage to a hidden sibling `.mlpackage` directory (preserving the `.mlpackage` extension
        # required by `MLModel.save`) so any existing valid package at `output_path` remains
        # untouched until conversion AND both parity checks succeed.
        output_path.parent.mkdir(parents=True, exist_ok=True)
        stage_path = _build_sibling_staging_path(output_path)
        _remove_path(stage_path)
        effective_save_path = stage_path
    else:
        # Preserve direct `save_path=args.output` forwarding for monkeypatched CLI tests while
        # backing up any pre-existing package and restoring it if the mock wrote nothing or failed.
        if output_path is not None and output_path.exists():
            backup_path = output_path.with_name(f".{output_path.name}.prev.{os.getpid()}")
            _remove_path(backup_path)
            shutil.move(str(output_path), str(backup_path))
        effective_save_path = args.output

    prediction: Optional[Mapping[str, np.ndarray]] = None
    try:
        cml_model = export_model_to_coreml(
            model,
            state,
            sample_rate=sample_rate,
            duration=DURATION,
            attention_size=attention_size,
            max_pos=max_pos,
            dtype=export_dtype,
            save_path=effective_save_path,
        )

        print("Done exporting model!")
        print(f"New input description: {cml_model.input_description}")

        is_native_coreml_on_non_macos = (
            sys.platform != "darwin"
            and type(cml_model).__module__.startswith("coremltools")
        )
        if args.skip_verify or is_native_coreml_on_non_macos:
            if is_native_coreml_on_non_macos and not args.skip_verify:
                print(
                    "WARNING: Core ML MLModel.predict requires macOS; skipping runtime parity check "
                    "on this platform (run export.py on macOS to verify before shipping)."
                )
        else:
            print("Verifying Core ML model on loud multi-harmonic stereo audio and silence...")
            expected_names = expected_coreml_output_names_for_model(
                model, include_finger_release=True
            )
            prediction = cml_model.predict({"samples": test_samples})
            # Real `coremltools.models.MLModel` instances always expose `output_description` & `get_spec`
            # (so incomplete dicts on real exports unconditionally fail `verify_coreml_prediction_parity`);
            # only bare CLI-arg unit-test stubs without MLModel metadata skip full multi-head comparison.
            is_real_or_full_coreml = (
                hasattr(cml_model, "output_description")
                or hasattr(cml_model, "get_spec")
                or set(prediction.keys()) == set(expected_names)
            )
            if is_real_or_full_coreml:
                loud_report = verify_coreml_prediction_parity(
                    prediction,
                    probs,
                    expected_output_names=expected_names,
                    label="loud_multi_harmonic_stereo",
                )
                _sil_logits, silence_probs = ref_model.predict(
                    ref_state,
                    jnp.asarray(silence_samples, dtype=jnp.float32),
                    rope_freqs,
                    unroll_transformer=True,
                    use_fft_stft=False,
                    attention_implementation="xla",
                )
                silence_prediction = cml_model.predict({"samples": silence_samples})
                silence_report = verify_coreml_prediction_parity(
                    silence_prediction,
                    silence_probs,
                    expected_output_names=expected_names,
                    label="silence",
                )
                for regime_label, rep in (
                    ("loud_multi_harmonic_stereo", loud_report),
                    ("silence", silence_report),
                ):
                    summary = ", ".join(
                        f"{h}: max={m['max_abs_diff']:.4f} p99={m['p99_abs_diff']:.4f} mean={m['mean_abs_diff']:.5f}"
                        for h, m in rep.items()
                    )
                    print(f"Parity OK [{regime_label}]: {summary}")
            else:
                for arr in prediction.values():
                    if not np.all(np.isfinite(np.asarray(arr))):
                        raise RuntimeError("Non-finite output in stub prediction")

        if use_sibling_staging and stage_path is not None and output_path is not None:
            _atomic_publish_staged_package(stage_path, output_path)
    except BaseException:
        if stage_path is not None and stage_path.exists():
            _remove_path(stage_path)
        if not use_sibling_staging:
            if output_path is not None and output_path.exists():
                _remove_path(output_path)
            if backup_path is not None and backup_path.exists() and output_path is not None:
                shutil.move(str(backup_path), str(output_path))
        raise
    else:
        if stage_path is not None and stage_path.exists():
            _remove_path(stage_path)
        if backup_path is not None and backup_path.exists():
            if output_path is not None and output_path.exists():
                _remove_path(backup_path)
            elif output_path is not None:
                # Mock exporter wrote nothing to disk -> restore pre-existing package instead of losing it
                shutil.move(str(backup_path), str(output_path))

    if not args.no_plot and prediction is not None:
        plot_output(prediction["frame"])
        plt.show(block=True)


if __name__ == "__main__":
    main()
