"""Export-only CoreML transformations (`export_transforms.py`).

The transformed model must compute the same function as the trained one -- these
rewrites only change how the graph is shaped for Core ML -- and must never touch
the model it was given (training and checkpoints are unaffected).
"""
from __future__ import annotations

import sys
import types

if "modelutil" not in sys.modules:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from export import COREML_OUTPUT_NAMES, export_model_to_coreml, export_model_to_stablehlo
from export_transforms import (
    ExportSelfAttention,
    calculate_rope_interleaved,
    calculate_rope_rotate_half,
    fp32_input_region,
    fp32_input_region_selector,
    prepare_model_for_coreml_export,
    rotate_half_permutation,
)
from infer import change_fp_precision, get_model_attention_size
from model import BatchedSelfAttention, OutputSequenceGenerator, SelfAttention, model_config
from rope import calculate_rope, precompute_frequencies

HEADS = ("onset", "offset", "frame", "velocity", "pedal")


def _dual_axis_config(**overrides):
    cfg = dict(model_config)
    cfg.update(
        stem="dft-multires",
        backbone="dual-axis",
        sample_rate=1600,
        dft_n_fft=64,
        dft_short_n_fft=32,
        dft_hop_length=20,
        dft_n_bins=24,
        dft_short_n_bins=16,
        dft_fmin=27.5,
        dft_fmax=800.0,
        dft_backbone_channels=[8, 12],
        dual_axis_dim=16,
        dual_axis_heads=2,
        num_dual_axis_layers=2,
        dual_axis_ffn_expansion=2.0,
        dual_axis_dropout_rate=0.0,
        dual_axis_max_freq_downsamples=2,
        sdd_rate=0.0,
    )
    cfg.update(overrides)
    return cfg


def _transformer_config(**overrides):
    cfg = dict(model_config)
    cfg.update(
        stem="dft",
        backbone="transformer",
        transformer_hidden_dim=16,
        dft_hop_length=10,
        dft_n_fft=64,
        dft_n_bins=16,
        dft_backbone_channels=[4, 8],
        num_transformer_layers=2,
        num_transformer_heads=2,
        attention_size=8,
        transformer_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    cfg.update(overrides)
    return cfg


def _make(cfg, seed):
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(seed))
    return eqx.nn.inference_mode(model), state


def _predict(model, state, x, rope):
    return model.predict(state, x, rope, unroll_transformer=True, use_fft_stft=False, attention_implementation="xla")[1]


# -- RoPE reparametrisation -----------------------------------------------------


def test_rotate_half_permutation_is_evens_then_odds_per_head():
    perm = rotate_half_permutation(num_heads=2, head_dim=6)
    np.testing.assert_array_equal(perm, [0, 2, 4, 1, 3, 5, 6, 8, 10, 7, 9, 11])
    with pytest.raises(ValueError):
        rotate_half_permutation(num_heads=1, head_dim=5)


def test_rotate_half_rope_of_permuted_input_is_permuted_interleaved_rope():
    head_dim, seq = 8, 12
    rope = precompute_frequencies(head_dim, 32)
    x = jax.random.normal(jax.random.PRNGKey(0), (seq, 3, head_dim))
    perm = rotate_half_permutation(1, head_dim)

    expected = calculate_rope(x, rope)[..., perm]
    # rotate-half wants (..., seq, head_dim): heads first.
    got = calculate_rope_rotate_half(jnp.transpose(x[..., perm], (1, 0, 2)), rope)
    np.testing.assert_allclose(np.transpose(got, (1, 0, 2)), expected, rtol=1e-6, atol=1e-6)


def test_layout_agnostic_interleaved_rope_matches_rope_module():
    rope = precompute_frequencies(8, 32)
    x = jax.random.normal(jax.random.PRNGKey(1), (10, 2, 8))
    got = calculate_rope_interleaved(jnp.transpose(x, (1, 0, 2)), rope)
    np.testing.assert_allclose(np.transpose(got, (1, 0, 2)), calculate_rope(x, rope), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("rope_layout", ["half", "interleaved"])
@pytest.mark.parametrize("with_rope", [True, False])
def test_batched_attention_is_reproduced(rope_layout, with_rope):
    attn = BatchedSelfAttention(input_size=16, output_size=16, num_heads=2, head_dim=8, key=jax.random.PRNGKey(2))
    export_attn = prepare_model_for_coreml_export(attn, rope_layout=rope_layout)
    assert isinstance(export_attn, ExportSelfAttention)
    rope = precompute_frequencies(8, 32) if with_rope else None
    x = jax.random.normal(jax.random.PRNGKey(3), (5, 12, 16))
    np.testing.assert_allclose(
        export_attn(x, rope), attn(x, rope, attention_implementation="xla"), rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("rope_layout", ["half", "interleaved"])
def test_unbatched_attention_is_reproduced(rope_layout):
    attn = SelfAttention(input_size=16, output_size=16, num_heads=2, head_dim=8, key=jax.random.PRNGKey(4))
    export_attn = prepare_model_for_coreml_export(attn, rope_layout=rope_layout)
    rope = precompute_frequencies(8, 32)
    x = jax.random.normal(jax.random.PRNGKey(5), (12, 16))
    np.testing.assert_allclose(
        export_attn(inputs=x, rope_freqs=rope), attn(inputs=x, rope_freqs=rope, attention_implementation="xla"),
        rtol=1e-5, atol=1e-5,
    )


def test_float16_attention_keeps_the_float32_attention_core():
    """Like the training modules: fp16 Q/K/V are upcast for the attention itself."""
    attn = change_fp_precision(
        BatchedSelfAttention(input_size=16, output_size=16, num_heads=2, head_dim=8, key=jax.random.PRNGKey(6)),
        jnp.float16,
    )
    export_attn = prepare_model_for_coreml_export(attn, rope_layout="interleaved")
    x = jax.random.normal(jax.random.PRNGKey(7), (3, 10, 16)).astype(jnp.float16)
    rope = precompute_frequencies(8, 32)
    got = export_attn(x, rope)
    assert got.dtype == jnp.float16
    np.testing.assert_allclose(
        np.asarray(got, np.float32),
        np.asarray(attn(x, rope, attention_implementation="xla"), np.float32),
        rtol=2e-3, atol=2e-3,
    )


# -- whole models -----------------------------------------------------------------


@pytest.mark.parametrize("rope_layout", ["half", "interleaved"])
@pytest.mark.parametrize("make_cfg,seconds", [(_dual_axis_config, 0.25), (_transformer_config, 0.05)])
def test_transformed_model_matches_the_trained_model(make_cfg, seconds, rope_layout):
    cfg = make_cfg()
    model, state = _make(cfg, 11)
    x = jax.random.normal(jax.random.PRNGKey(12), (2, int(cfg["sample_rate"] * seconds))) * 0.1
    rope = precompute_frequencies(get_model_attention_size(model), 256)

    transformed = prepare_model_for_coreml_export(model, rope_layout=rope_layout)
    expected = _predict(model, state, x, rope)
    got = _predict(transformed, state, x, rope)
    for head in HEADS:
        np.testing.assert_allclose(getattr(got, head), getattr(expected, head), rtol=1e-5, atol=1e-5)


def test_transform_does_not_touch_the_trained_model():
    """Training state and checkpoint layout are unaffected: the input pytree keeps
    its structure, module types and (unpermuted) weights."""
    model, _ = _make(_dual_axis_config(), 13)
    structure = jax.tree_util.tree_structure(model)
    leaves = [np.asarray(leaf).copy() for leaf in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))]

    transformed = prepare_model_for_coreml_export(model)

    assert jax.tree_util.tree_structure(model) == structure
    assert isinstance(model.transformer.layers.time_attn, BatchedSelfAttention)
    assert isinstance(transformed.transformer.layers.time_attn, ExportSelfAttention)
    for before, after in zip(leaves, jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))):
        np.testing.assert_array_equal(before, np.asarray(after))
    # Layer-stacked weights are permuted along the output-feature axis only.
    q_before = model.transformer.layers.time_attn.query_proj.weight
    q_after = transformed.transformer.layers.time_attn.query_proj.weight
    assert q_after.shape == q_before.shape
    perm = rotate_half_permutation(model.transformer.layers.time_attn.num_heads,
                                   model.transformer.layers.time_attn.head_dim)
    np.testing.assert_array_equal(q_after, q_before[:, perm, :])


def test_stablehlo_export_of_transformed_model_has_no_rank5_or_strided_ops():
    cfg = _dual_axis_config()
    model, state = _make(cfg, 14)
    kwargs = dict(sample_rate=cfg["sample_rate"], duration=0.25, max_pos=64, dtype=jnp.float16)
    legacy, _ = export_model_to_stablehlo(model, state, **kwargs)
    optimized, _ = export_model_to_stablehlo(model, state, optimize=True, **kwargs)

    def rank5(text):
        return sum(1 for line in text.splitlines() if "tensor<" in line and any(
            t.count("x") >= 5 for t in line.split("tensor<")[1:]))

    legacy_mlir, optimized_mlir = legacy.mlir_module(), optimized.mlir_module()
    assert rank5(optimized_mlir) < rank5(legacy_mlir)
    assert "stablehlo.custom_call" not in optimized_mlir

    x = (jax.random.normal(jax.random.PRNGKey(15), (2, 400)) * 0.1).astype(jnp.float16)
    a, b = legacy.call(x), optimized.call(x)
    for head in HEADS:
        np.testing.assert_allclose(
            np.asarray(getattr(a, head), np.float32), np.asarray(getattr(b, head), np.float32), atol=1e-2
        )


# -- Core ML ---------------------------------------------------------------------------


def _mil_program(optimize, seed=16, fp16_compute=True):
    """The Core ML MIL program after the export pass pipeline (no compilation)."""
    ct = pytest.importorskip("coremltools")
    pytest.importorskip("stablehlo_coreml")
    from coremltools.converters.mil.mil.passes.pass_pipeline import PassPipelineManager
    from stablehlo_coreml import convert

    from export import build_coreml_pass_pipeline

    cfg = _dual_axis_config()
    model, state = _make(cfg, seed)
    _, hlo = export_model_to_stablehlo(
        model, state, sample_rate=cfg["sample_rate"], duration=0.25, max_pos=64,
        dtype=jnp.float16 if fp16_compute else jnp.float32, optimize=optimize,
    )
    program = convert(hlo, minimum_deployment_target=ct.target.iOS18)
    if optimize is None:
        return program
    PassPipelineManager.apply_pipeline(
        program, build_coreml_pass_pipeline(optimize=optimize, fp16_compute=fp16_compute)
    )
    return program


def _ops(program):
    def walk(block):
        for op in block.operations:
            yield op
            for nested in op.blocks:
                yield from walk(nested)

    return [op for op in walk(program.functions["main"]) if op.op_type != "const"]


def test_fp32_input_region_is_the_stft_front_end():
    """The region reachable from the (fp16) input through fp32 values is the
    STFT: the upcast of the samples, the DFT convolutions, the mel filterbank
    matmul and the log magnitude -- and nothing of the network behind the stem's
    cast to the backbone dtype."""
    from coremltools.converters.mil.mil import types as mil_types

    program = _mil_program(optimize=None)
    region = fp32_input_region(program.functions["main"])
    region_types = {op.op_type for op in region}
    assert "conv" in region_types
    assert "log" in region_types
    assert not region_types & {"scaled_dot_product_attention", "softmax", "rsqrt", "gelu"}
    for op in region:
        assert all(out.dtype == mil_types.fp32 for out in op.outputs)
    # The region is closed off by casts to fp16.
    exits = [
        child
        for op in region
        for out in op.outputs
        for child in out.child_ops
        if child not in region
    ]
    assert exits and all(op.op_type == "cast" and op.outputs[0].dtype == mil_types.fp16 for op in exits)


def test_fp32_input_region_selector_answers_per_function():
    program = _mil_program(optimize=None)
    select = fp32_input_region_selector()
    ops = _ops(program)
    region = fp32_input_region(program.functions["main"])
    assert [select(op) for op in ops] == [op not in region for op in ops]
    assert len(select.regions) == 1


def test_optimized_pipeline_fuses_and_keeps_only_the_stft_in_fp32():
    from coremltools.converters.mil.mil import types as mil_types

    ops = _ops(_mil_program(optimize=True))
    op_types = [op.op_type for op in ops]
    for fused in ("layer_norm", "linear", "scaled_dot_product_attention"):
        assert fused in op_types, fused
    assert "rsqrt" not in op_types
    # Just the stem's two casts (fp16 input -> fp32 STFT -> fp16 network).
    assert op_types.count("cast") == 2
    for op in ops:
        if op.op_type in ("layer_norm", "scaled_dot_product_attention", "gelu", "softmax"):
            assert op.outputs[0].dtype == mil_types.fp16, op.op_type
    # The only float32 dense layers are the two STFT filterbanks (long + short window).
    fp32_linears = [op for op in ops if op.op_type == "linear" and op.outputs[0].dtype == mil_types.fp32]
    assert len(fp32_linears) == 2
    assert len([op for op in ops if op.op_type == "linear"]) > 2
    first_convs = [op for op in ops if op.op_type == "conv"][:2]
    assert all(op.outputs[0].dtype == mil_types.fp32 for op in first_convs)


def test_optimized_float32_export_keeps_float32_compute():
    from coremltools.converters.mil.mil import types as mil_types

    from export import build_coreml_pass_pipeline

    pipeline = build_coreml_pass_pipeline(optimize=True, fp16_compute=False)
    assert "common::add_fp16_cast" not in pipeline.passes
    assert "common::fuse_layernorm" in pipeline.passes
    ops = _ops(_mil_program(optimize=True, fp16_compute=False))
    assert "layer_norm" in [op.op_type for op in ops]
    assert all(op.outputs[0].dtype != mil_types.fp16 for op in ops if op.op_type != "cast")


def test_legacy_pipeline_keeps_the_original_graph():
    op_types = [op.op_type for op in _ops(_mil_program(optimize=False))]
    assert "layer_norm" not in op_types
    assert "rsqrt" in op_types
    assert op_types.count("cast") > 2


@pytest.mark.parametrize(
    "optimize,compute_units,atol",
    [
        (False, "CPU_ONLY", 2e-2),
        (True, "CPU_AND_GPU", 2e-2),
        # The optimised export computes in fp16 everywhere but the STFT, including
        # the attention core that JAX upcasts to fp32; the CPU really computes in
        # fp16 there, so single probabilities of this random model move by up to ~0.1.
        (True, "CPU_ONLY", 0.15),
    ],
)
def test_coreml_export_matches_jax(optimize, compute_units, atol):
    ct = pytest.importorskip("coremltools")
    pytest.importorskip("stablehlo_coreml")
    cfg = _dual_axis_config()
    model, state = _make(cfg, 18)
    cml = export_model_to_coreml(
        model, state, sample_rate=cfg["sample_rate"], duration=0.25, max_pos=64, dtype=jnp.float16,
        save_path=None, compute_units=getattr(ct.ComputeUnit, compute_units), optimize=optimize,
    )
    x = (np.random.default_rng(19).normal(size=(2, 400)) * 0.1).astype(np.float16)
    rope = precompute_frequencies(get_model_attention_size(model), 64)
    expected = _predict(
        change_fp_precision(model, jnp.float32), change_fp_precision(state, jnp.float32),
        jnp.asarray(x, jnp.float32), rope,
    )
    pred = cml.predict({"samples": x})
    assert set(pred) == set(COREML_OUTPUT_NAMES)
    for head in HEADS:
        got = np.asarray(pred[head], np.float32)
        want = np.asarray(getattr(expected, head))
        assert np.all(np.isfinite(got)), head
        np.testing.assert_allclose(got, want, atol=atol, err_msg=head)
        assert np.abs(got - want).mean() < 1e-2, head


@pytest.mark.parametrize("argv,optimize", [([], True), (["--legacy-export"], False)])
def test_cli_exports_optimised_by_default(monkeypatch, argv, optimize):
    import export as export_module

    cfg = _dual_axis_config()
    model, state = _make(cfg, 20)
    calls = []

    class _FakeCoreMLModel:
        input_description = "samples"

        def predict(self, inputs):
            return {"frame": np.zeros((2, 4, 88), np.float32)}

    def fake_export(*args, **kwargs):
        calls.append(kwargs)
        return _FakeCoreMLModel()

    monkeypatch.setattr(export_module, "load_newest_checkpoint", lambda *a, **k: (model, state))
    monkeypatch.setattr(export_module, "export_model_to_coreml", fake_export)
    # main() switches the global PRNG implementation; keep that out of later tests.
    prng_impl = jax.config.jax_default_prng_impl
    try:
        export_module.main(["--checkpoint", "unused", "--no-plot", "--output", "unused.mlpackage", *argv])
    finally:
        jax.config.update("jax_default_prng_impl", prng_impl)
    assert len(calls) == 1
    assert calls[0]["optimize"] is optimize
