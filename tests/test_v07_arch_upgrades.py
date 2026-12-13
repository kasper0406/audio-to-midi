"""Comprehensive CPU unit & audit suite for v0.7 opt-in architecture upgrades:

- Arm B1: Feedback-only wider temporal taps (`decoder_feedback_kernel_size`)
- Arm C: Dedicated playable finger-release refinement residual
  (`finger_release_refine`, `finger_release_refine_kernel_size`, `finger_release_refine_dim`)
- Uniform Single-FFN Dual-Axis block (`dual_axis_single_ffn`)
"""

from __future__ import annotations

import os
from pathlib import Path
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
import optax
import orbax.checkpoint as ocp
import pytest

from export import export_model_to_stablehlo
from export_transforms import (
    ExportDualAxisLayer,
    ExportDualAxisTransformerStack,
    ExportSelfAttention,
    _is_fp32_const_value,
    _trace_fp32_cast_origin,
    fp32_input_region_selector,
    fp32_prenorm_sum_region,
    prepare_model_for_coreml_export,
)
from infer import (
    change_fp_precision,
    get_model_attention_size,
    load_newest_checkpoint,
    resolve_checkpoint_model_config,
)
from labels import PACKED_TARGET_WITH_KEY_RELEASE_DIM
from losses import LossOptions, compute_transcription_loss
from model import (
    DualAxisConditionedDecoder,
    DualAxisLayer,
    DualAxisTransformerStack,
    OutputSequenceGenerator,
    count_model_parameters,
    estimate_model_macs,
    get_model_metadata,
    model_config,
    validate_model_config,
)
from rope import precompute_frequencies
import train as train_mod

ALL_7_HEADS = ("onset", "offset", "frame", "velocity", "pedal", "key_frame", "key_offset")
V050_CKPT_ROOT = Path("/home/knielsen/.gemini/antigravity-cli/scratch/run_100k_v050_armB_poolv6/checkpoints")


def _small_dual_axis_cfg(**overrides) -> dict:
    cfg = dict(model_config)
    cfg.update(
        stem="dft-harmonic",
        backbone="dual-axis",
        sample_rate=16_000,
        stem_mono=False,
        dft_backbone_channels=[16, 24, 32],
        dual_axis_dim=32,
        dual_axis_heads=2,
        num_dual_axis_layers=2,
        dual_axis_ffn_expansion=2.0,
        dual_axis_dropout_rate=0.0,
        sdd_rate=0.0,
        finger_release_head=True,
    )
    cfg.update(overrides)
    return cfg


def _tiny_multires_dual_axis_cfg(**overrides) -> dict:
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
        sdd_rate=0.0,
        finger_release_head=True,
    )
    cfg.update(overrides)
    return cfg


def _full_v07_cfg(**overrides) -> dict:
    cfg = dict(model_config)
    cfg.update(
        stem="dft-harmonic",
        backbone="dual-axis",
        sample_rate=16_000,
        stem_mono=False,
        dual_axis_dim=128,
        dual_axis_heads=4,
        num_dual_axis_layers=8,
        dual_axis_ffn_expansion=2.0,
        finger_release_head=True,
    )
    cfg.update(overrides)
    return cfg


def _with_nonzero_v07_weights(model: OutputSequenceGenerator, seed: int = 77) -> OutputSequenceGenerator:
    """Populate realistic nonzero weights in v2 AttnRes/bias + B1 fb_conv + C key_refine_*."""
    keys = jax.random.split(jax.random.PRNGKey(seed), 6)
    tr = model.transformer
    if isinstance(tr, DualAxisTransformerStack):
        if tr.layers.freq_rel_bias is not None:
            rel_bias = jax.random.normal(keys[0], tr.layers.freq_rel_bias.shape) * 0.4
            model = eqx.tree_at(lambda m: m.transformer.layers.freq_rel_bias, model, rel_bias)
        if tr.depth_attn_queries is not None:
            q_keys = jax.random.split(keys[1], len(tr.depth_attn_queries))
            queries = tuple(
                jax.random.normal(k, q.shape) * 0.4
                for k, q in zip(q_keys, tr.depth_attn_queries)
            )
            model = eqx.tree_at(lambda m: m.transformer.depth_attn_queries, model, queries)
    dec = model.decoder
    if isinstance(dec, DualAxisConditionedDecoder):
        if dec.fb_conv is not None:
            fb_w = jax.random.normal(keys[2], dec.fb_conv.weight.shape) * 0.35
            model = eqx.tree_at(lambda m: m.decoder.fb_conv.weight, model, fb_w)
        if dec.key_refine_head is not None:
            ref_w = jax.random.normal(keys[3], dec.key_refine_head.weight.shape) * 0.35
            ref_b = jax.random.normal(keys[4], dec.key_refine_head.bias.shape) * 0.2
            model = eqx.tree_at(
                lambda m: (m.decoder.key_refine_head.weight, m.decoder.key_refine_head.bias),
                model,
                (ref_w, ref_b),
            )
    return model


def _collect_routing(params):
    dim_nums = train_mod.build_muon_dimension_numbers(params)
    wd_mask = train_mod.build_weight_decay_mask(params)
    audit = {}

    def _record(path, leaf, dn, wd):
        audit[jax.tree_util.keystr(path)] = (leaf.shape, dn, wd)
        return None

    jax.tree_util.tree_map_with_path(_record, params, dim_nums, wd_mask)
    return audit


# ---------------------------------------------------------------------------
# 1. Config validation & CLI parsing contracts
# ---------------------------------------------------------------------------


def test_validate_model_config_rejects_invalid_v07_settings():
    base = _small_dual_axis_cfg()
    validate_model_config(base)

    # Valid combinations
    validate_model_config({**base, "decoder_feedback_kernel_size": 5})
    validate_model_config({**base, "decoder_feedback_kernel_size": 7})
    validate_model_config(
        {
            **base,
            "finger_release_refine": True,
            "finger_release_refine_kernel_size": 3,
            "finger_release_refine_dim": 4,
        }
    )
    validate_model_config(
        {
            **base,
            "dual_axis_single_ffn": True,
            "decoder_feedback_kernel_size": 7,
            "finger_release_refine": True,
            "finger_release_refine_kernel_size": 7,
            "finger_release_refine_dim": 16,
        }
    )

    # Invalid decoder_feedback_kernel_size
    for bad_k in (-1, 1, 2, 3, 4, 6, 8, True, 7.0, "7"):
        with pytest.raises(ValueError):
            validate_model_config({**base, "decoder_feedback_kernel_size": bad_k})

    # Invalid finger_release_refine coupling & params
    with pytest.raises(ValueError, match="finger_release_head"):
        validate_model_config({**base, "finger_release_head": False, "finger_release_refine": True})
    with pytest.raises(ValueError):
        validate_model_config({**base, "finger_release_refine": 1})
    for bad_rk in (-3, 0, 1, 2, 4, 6, True, 7.0):
        with pytest.raises(ValueError):
            validate_model_config({**base, "finger_release_refine_kernel_size": bad_rk})
    for bad_rd in (-4, 0, 1, 3, True, 16.0):
        with pytest.raises(ValueError):
            validate_model_config({**base, "finger_release_refine_dim": bad_rd})

    # Invalid dual_axis_single_ffn type or backbone
    with pytest.raises(ValueError):
        validate_model_config({**base, "dual_axis_single_ffn": 1})

    tr_base = {**model_config, "backbone": "transformer", "finger_release_head": True}
    validate_model_config(tr_base)
    with pytest.raises(ValueError, match="dual-axis"):
        validate_model_config({**tr_base, "dual_axis_single_ffn": True})
    with pytest.raises(ValueError, match="dual-axis"):
        validate_model_config({**tr_base, "decoder_feedback_kernel_size": 7})
    with pytest.raises(ValueError, match="dual-axis"):
        validate_model_config({**tr_base, "finger_release_refine": True})

    # Direct DualAxisConditionedDecoder constructor guards & legacy positional key compatibility
    with pytest.raises(ValueError, match="finger_release_head"):
        DualAxisConditionedDecoder(16, finger_release_head=False, finger_release_refine=True)
    with pytest.raises(ValueError):
        DualAxisConditionedDecoder(16, decoder_feedback_kernel_size=4)
    with pytest.raises(ValueError):
        DualAxisConditionedDecoder(16, finger_release_head=True, finger_release_refine=True, finger_release_refine_kernel_size=4)
    with pytest.raises(ValueError):
        DualAxisConditionedDecoder(16, finger_release_head=True, finger_release_refine=True, finger_release_refine_dim=2)

    key = jax.random.PRNGKey(99)
    pos_dec = DualAxisConditionedDecoder(
        16, 0.05, 0.05, 0.1, 0.05, 0.05, 0.1, False, key
    )
    kw_dec = DualAxisConditionedDecoder(
        16,
        onset_prior=0.05,
        offset_prior=0.05,
        frame_prior=0.1,
        pedal_onset_prior=0.05,
        pedal_offset_prior=0.05,
        pedal_frame_prior=0.1,
        finger_release_head=False,
        key=key,
    )
    for (p1, a1), (p2, a2) in zip(
        jax.tree_util.tree_leaves_with_path(eqx.filter(pos_dec, eqx.is_inexact_array)),
        jax.tree_util.tree_leaves_with_path(eqx.filter(kw_dec, eqx.is_inexact_array)),
    ):
        assert p1 == p2
        np.testing.assert_array_equal(np.asarray(a1), np.asarray(a2))

    # Observe the ACTUAL PRNG keys passed to every submodule during DualAxisConditionedDecoder.__init__
    # and assert all constructed submodule keys are pairwise distinct (detects tag collisions directly).
    observed_keys: list[tuple[str, np.ndarray]] = []
    orig_linear = eqx.nn.Linear
    orig_conv1d = eqx.nn.Conv1d
    orig_conv2d = eqx.nn.Conv2d

    def _wrap_ctor(name, ctor):
        def _wrapped(*args, **kwargs):
            k = kwargs.get("key")
            if k is not None:
                observed_keys.append((name, np.asarray(jax.random.key_data(k))))
            return ctor(*args, **kwargs)

        return _wrapped

    orig_attrs = (eqx.nn.Linear, eqx.nn.Conv1d, eqx.nn.Conv2d)
    try:
        eqx.nn.Linear = _wrap_ctor("Linear", orig_linear)
        eqx.nn.Conv1d = _wrap_ctor("Conv1d", orig_conv1d)
        eqx.nn.Conv2d = _wrap_ctor("Conv2d", orig_conv2d)
        DualAxisConditionedDecoder(
            16,
            finger_release_head=True,
            key=key,
            decoder_feedback_kernel_size=7,
            finger_release_refine=True,
            finger_release_refine_kernel_size=7,
            finger_release_refine_dim=16,
        )
    finally:
        eqx.nn.Linear, eqx.nn.Conv1d, eqx.nn.Conv2d = orig_attrs

    # 7 core (5 heads + pedal_conv + cond_conv) + 2 finger_release + 1 fb_conv + 3 Arm C = 13 distinct keys
    assert len(observed_keys) == 13
    for i in range(len(observed_keys)):
        for j in range(i + 1, len(observed_keys)):
            assert not np.array_equal(observed_keys[i][1], observed_keys[j][1]), (
                f"Submodule key collision between #{i} ({observed_keys[i][0]}) "
                f"and #{j} ({observed_keys[j][0]})"
            )


def test_train_cli_parses_and_validates_v07_flags():
    default_args = train_mod.parse_args([])
    assert default_args.dual_axis_single_ffn is False
    assert default_args.decoder_feedback_kernel_size == 0
    assert default_args.finger_release_refine is False
    assert default_args.finger_release_refine_kernel_size == 7
    assert default_args.finger_release_refine_dim == 16

    args = train_mod.parse_args(
        [
            "--backbone",
            "dual-axis",
            "--dual-axis-single-ffn",
            "--decoder-feedback-kernel-size",
            "7",
            "--finger-release-head",
            "--finger-release-refine",
            "--finger-release-refine-kernel-size",
            "5",
            "--finger-release-refine-dim",
            "24",
        ]
    )
    assert args.dual_axis_single_ffn is True
    assert args.decoder_feedback_kernel_size == 7
    assert args.finger_release_refine is True
    assert args.finger_release_refine_kernel_size == 5
    assert args.finger_release_refine_dim == 24
    explicit = getattr(args, "_explicit_args", set())
    assert {
        "dual_axis_single_ffn",
        "decoder_feedback_kernel_size",
        "finger_release_refine",
        "finger_release_refine_kernel_size",
        "finger_release_refine_dim",
    }.issubset(explicit)

    # Single-field invalid values rejected in parse_args
    for bad_argv in (
        ["--decoder-feedback-kernel-size", "4"],
        ["--decoder-feedback-kernel-size", "6"],
        ["--finger-release-refine-kernel-size", "2"],
        ["--finger-release-refine-kernel-size", "4"],
        ["--finger-release-refine-dim", "3"],
        ["--finger-release-refine", "--no-finger-release-head"],
        ["--backbone", "transformer", "--dual-axis-single-ffn"],
        ["--backbone", "transformer", "--decoder-feedback-kernel-size", "7"],
        ["--backbone", "transformer", "--finger-release-refine"],
    ):
        with pytest.raises(SystemExit):
            train_mod.parse_args(bad_argv)


# ---------------------------------------------------------------------------
# 2. Legacy parity & real read-only v0.5.0 EMA checkpoint restore
# ---------------------------------------------------------------------------


def test_legacy_default_pytree_fields_and_no_extra_leaves():
    cfg = _small_dual_axis_cfg()
    model, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(0))
    assert model.decoder.fb_conv is None
    assert model.decoder.key_refine_h_proj is None
    assert model.decoder.key_refine_fb_conv is None
    assert model.decoder.key_refine_norm is None
    assert model.decoder.key_refine_head is None
    assert model.transformer.layers.freq_ffn is not None
    assert model.transformer.layers.freq_ffn_norm is not None

    # No array leaf paths mention fb_conv or key_refine_* when disabled
    params = eqx.filter(model, eqx.is_inexact_array)
    leaf_paths = [jax.tree_util.keystr(p) for p, _ in jax.tree_util.tree_leaves_with_path(params)]
    assert not any("fb_conv" in p or "key_refine" in p for p in leaf_paths)


# Exact serialized Orbax parameter manifest captured from origin/main (c49ed34)
# for _tiny_multires_dual_axis_cfg(finger_release_head=True), ensemble_size=1.
C49ED34_TINY_DUAL_AXIS_MANIFEST: dict[tuple[str, ...], tuple[int, ...]] = {
    ("decoder", "cond_conv", "bias"): (1, 16, 1, 1),
    ("decoder", "cond_conv", "weight"): (1, 16, 20, 3, 1),
    ("decoder", "cond_gamma"): (1, 16),
    ("decoder", "cond_norm", "bias"): (1, 16),
    ("decoder", "cond_norm", "weight"): (1, 16),
    ("decoder", "frame_head", "bias"): (1, 1),
    ("decoder", "frame_head", "weight"): (1, 1, 16),
    ("decoder", "key_frame_head", "bias"): (1, 1),
    ("decoder", "key_frame_head", "weight"): (1, 1, 16),
    ("decoder", "key_offset_head", "bias"): (1, 1),
    ("decoder", "key_offset_head", "weight"): (1, 1, 16),
    ("decoder", "norm", "bias"): (1, 16),
    ("decoder", "norm", "weight"): (1, 16),
    ("decoder", "offset_head", "bias"): (1, 1),
    ("decoder", "offset_head", "weight"): (1, 1, 16),
    ("decoder", "onset_head", "bias"): (1, 1),
    ("decoder", "onset_head", "weight"): (1, 1, 16),
    ("decoder", "pedal_conv", "bias"): (1, 16, 1),
    ("decoder", "pedal_conv", "weight"): (1, 16, 32, 3),
    ("decoder", "pedal_head", "bias"): (1, 3),
    ("decoder", "pedal_head", "weight"): (1, 3, 16),
    ("decoder", "pedal_norm", "bias"): (1, 16),
    ("decoder", "pedal_norm", "weight"): (1, 16),
    ("decoder", "velocity_head", "bias"): (1, 1),
    ("decoder", "velocity_head", "weight"): (1, 1, 16),
    ("dft_stem", "backbone", "blocks", "0", "conv1", "bias"): (1, 8, 1, 1),
    ("dft_stem", "backbone", "blocks", "0", "conv1", "weight"): (1, 8, 4, 3, 3),
    ("dft_stem", "backbone", "blocks", "0", "conv2", "bias"): (1, 8, 1, 1),
    ("dft_stem", "backbone", "blocks", "0", "conv2", "weight"): (1, 8, 8, 3, 3),
    ("dft_stem", "backbone", "blocks", "0", "norm1", "bias"): (1, 8),
    ("dft_stem", "backbone", "blocks", "0", "norm1", "weight"): (1, 8),
    ("dft_stem", "backbone", "blocks", "0", "norm2", "bias"): (1, 8),
    ("dft_stem", "backbone", "blocks", "0", "norm2", "weight"): (1, 8),
    ("dft_stem", "backbone", "blocks", "0", "skip_proj", "weight"): (1, 8, 4, 1, 1),
    ("dft_stem", "backbone", "blocks", "1", "conv1", "bias"): (1, 12, 1, 1),
    ("dft_stem", "backbone", "blocks", "1", "conv1", "weight"): (1, 12, 8, 3, 3),
    ("dft_stem", "backbone", "blocks", "1", "conv2", "bias"): (1, 12, 1, 1),
    ("dft_stem", "backbone", "blocks", "1", "conv2", "weight"): (1, 12, 12, 3, 3),
    ("dft_stem", "backbone", "blocks", "1", "norm1", "bias"): (1, 12),
    ("dft_stem", "backbone", "blocks", "1", "norm1", "weight"): (1, 12),
    ("dft_stem", "backbone", "blocks", "1", "norm2", "bias"): (1, 12),
    ("dft_stem", "backbone", "blocks", "1", "norm2", "weight"): (1, 12),
    ("dft_stem", "backbone", "blocks", "1", "skip_proj", "weight"): (1, 12, 8, 1, 1),
    ("dft_stem", "backbone", "freq_to_key", "freq_bias"): (1, 88, 16),
    ("dft_stem", "backbone", "freq_to_key", "freq_weight"): (1, 16, 88, 6),
    ("dft_stem", "backbone", "freq_to_key", "in_proj", "bias"): (1, 16),
    ("dft_stem", "backbone", "freq_to_key", "in_proj", "weight"): (1, 16, 12),
    ("dft_stem", "backbone", "freq_to_key", "out_norm", "bias"): (1, 16),
    ("dft_stem", "backbone", "freq_to_key", "out_norm", "weight"): (1, 16),
    ("dft_stem", "backbone", "freq_to_key", "out_proj", "bias"): (1, 16),
    ("dft_stem", "backbone", "freq_to_key", "out_proj", "weight"): (1, 16, 16),
    ("transformer", "depth_attn_queries", "0"): (1, 16),
    ("transformer", "depth_attn_queries", "1"): (1, 16),
    ("transformer", "freq_pos_emb"): (1, 88, 16),
    ("transformer", "layers", "freq_attn", "key_proj", "weight"): (1, 2, 16, 16),
    ("transformer", "layers", "freq_attn", "output_proj", "weight"): (1, 2, 16, 16),
    ("transformer", "layers", "freq_attn", "query_proj", "weight"): (1, 2, 16, 16),
    ("transformer", "layers", "freq_attn", "value_proj", "weight"): (1, 2, 16, 16),
    ("transformer", "layers", "freq_attn_norm", "bias"): (1, 2, 16),
    ("transformer", "layers", "freq_attn_norm", "weight"): (1, 2, 16),
    ("transformer", "layers", "freq_ffn", "in_proj", "bias"): (1, 2, 64),
    ("transformer", "layers", "freq_ffn", "in_proj", "weight"): (1, 2, 64, 16),
    ("transformer", "layers", "freq_ffn", "out_proj", "bias"): (1, 2, 16),
    ("transformer", "layers", "freq_ffn", "out_proj", "weight"): (1, 2, 16, 32),
    ("transformer", "layers", "freq_ffn_norm", "bias"): (1, 2, 16),
    ("transformer", "layers", "freq_ffn_norm", "weight"): (1, 2, 16),
    ("transformer", "layers", "freq_rel_bias"): (1, 2, 2, 175),
    ("transformer", "layers", "time_attn", "key_proj", "weight"): (1, 2, 16, 16),
    ("transformer", "layers", "time_attn", "output_proj", "weight"): (1, 2, 16, 16),
    ("transformer", "layers", "time_attn", "query_proj", "weight"): (1, 2, 16, 16),
    ("transformer", "layers", "time_attn", "value_proj", "weight"): (1, 2, 16, 16),
    ("transformer", "layers", "time_attn_norm", "bias"): (1, 2, 16),
    ("transformer", "layers", "time_attn_norm", "weight"): (1, 2, 16),
    ("transformer", "layers", "time_ffn", "in_proj", "bias"): (1, 2, 64),
    ("transformer", "layers", "time_ffn", "in_proj", "weight"): (1, 2, 64, 16),
    ("transformer", "layers", "time_ffn", "out_proj", "bias"): (1, 2, 16),
    ("transformer", "layers", "time_ffn", "out_proj", "weight"): (1, 2, 16, 32),
    ("transformer", "layers", "time_ffn_norm", "bias"): (1, 2, 16),
    ("transformer", "layers", "time_ffn_norm", "weight"): (1, 2, 16),
}


def test_portable_legacy_c49ed34_checkpoint_restore_in_ci(tmp_path: Path):
    """Self-contained CI check: build an Orbax checkpoint directly from the pinned c49ed34
    manifest (independent of current OutputSequenceGenerator) and restore via load_newest_checkpoint."""
    ckpt_dir = tmp_path / "legacy_c49ed34_ckpt"
    cfg = _tiny_multires_dual_axis_cfg(finger_release_head=True)
    legacy_meta = get_model_metadata(cfg)
    for k in (
        "dual_axis_single_ffn",
        "decoder_feedback_kernel_size",
        "finger_release_refine",
        "finger_release_refine_kernel_size",
        "finger_release_refine_dim",
    ):
        legacy_meta["model"].pop(k, None)

    rng = np.random.default_rng(55)
    nested_params: dict = {}
    for path_tuple, shape in C49ED34_TINY_DUAL_AXIS_MANIFEST.items():
        cur = nested_params
        for part in path_tuple[:-1]:
            cur = cur.setdefault(part, {})
        val = (
            np.ones(shape, dtype=np.float32)
            if path_tuple[-1] == "weight" and any("norm" in p for p in path_tuple)
            else rng.normal(scale=0.05, size=shape).astype(np.float32)
        )
        cur[path_tuple[-1]] = val

    # Convert sequence nodes (`blocks` list and `depth_attn_queries` tuple) to match Orbax PyTree structure
    nested_params["dft_stem"]["backbone"]["blocks"] = [
        nested_params["dft_stem"]["backbone"]["blocks"][str(i)] for i in range(2)
    ]
    nested_params["transformer"]["depth_attn_queries"] = tuple(
        nested_params["transformer"]["depth_attn_queries"][str(i)] for i in range(2)
    )

    mgr = ocp.CheckpointManager(
        ckpt_dir,
        item_names=("params", "state"),
        options=ocp.CheckpointManagerOptions(create=True, max_to_keep=2),
        metadata=legacy_meta,
    )
    mgr.save(
        step=1,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(nested_params),
            state=ocp.args.StandardSave({"_empty": np.zeros((1,), dtype=np.float32)}),
        ),
    )
    mgr.wait_until_finished()

    restored, st = load_newest_checkpoint(ckpt_dir, model_replication=False)
    assert restored.decoder.fb_conv is None
    assert restored.decoder.key_refine_head is None
    assert restored.transformer.layers.freq_ffn is not None
    audio = jax.random.normal(jax.random.PRNGKey(56), (2, 400), dtype=jnp.float32) * 0.1
    rope = precompute_frequencies(get_model_attention_size(restored), 64)
    logits, probs = eqx.nn.inference_mode(restored).predict(st, audio, rope, attention_implementation="xla")
    for head in ALL_7_HEADS:
        assert np.all(np.isfinite(np.asarray(getattr(logits, head))))
        assert np.all(np.isfinite(np.asarray(getattr(probs, head))))


def test_restore_real_v050_ema_checkpoint_readonly():
    if not (V050_CKPT_ROOT / "100000" / "ema_params").exists():
        pytest.skip(f"Real v0.5.0 checkpoint not present at {V050_CKPT_ROOT}")

    probe_mgr = ocp.CheckpointManager(
        V050_CKPT_ROOT,
        options=ocp.CheckpointManagerOptions(read_only=True, create=False),
    )
    assert probe_mgr.latest_step() == 100_000
    resolved = resolve_checkpoint_model_config(probe_mgr.metadata())
    assert resolved["backbone"] == "dual-axis"
    assert resolved["finger_release_head"] is True
    assert resolved["dual_axis_single_ffn"] is False
    assert resolved["decoder_feedback_kernel_size"] == 0
    assert resolved["finger_release_refine"] is False

    model, state = load_newest_checkpoint(
        V050_CKPT_ROOT,
        model_replication=False,
        use_ema=True,
    )
    model = eqx.nn.inference_mode(model)
    assert model.decoder.fb_conv is None
    assert model.decoder.key_refine_head is None
    assert model.transformer.layers.freq_ffn is not None

    # Run a short 1-second stereo window on CPU and verify finite outputs across all 7 heads
    audio = jax.random.normal(jax.random.PRNGKey(50), (2, 16_000), dtype=jnp.float32) * 0.1
    rope = precompute_frequencies(get_model_attention_size(model), 128)
    logits, probs = model.predict(state, audio, rope, attention_implementation="xla")
    for head in ALL_7_HEADS:
        l_arr = np.asarray(getattr(logits, head))
        p_arr = np.asarray(getattr(probs, head))
        assert l_arr is not None and p_arr is not None, head
        assert np.all(np.isfinite(l_arr)), f"Non-finite logit in {head}"
        assert np.all(np.isfinite(p_arr)), f"Non-finite prob in {head}"
        assert float(np.min(p_arr)) >= 0.0 and float(np.max(p_arr)) <= 1.0, head


# ---------------------------------------------------------------------------
# 3. Step-0 exact parity & step-1 gradient flow + stop_gradient / live-h isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"decoder_feedback_kernel_size": 7, "finger_release_refine": False},
        {
            "decoder_feedback_kernel_size": 0,
            "finger_release_refine": True,
            "finger_release_refine_dim": 16,
            "finger_release_refine_kernel_size": 7,
        },
        {
            "decoder_feedback_kernel_size": 7,
            "finger_release_refine": True,
            "finger_release_refine_dim": 16,
            "finger_release_refine_kernel_size": 7,
        },
    ],
    ids=["arm_B1", "arm_C", "arm_B1_plus_C"],
)
def test_step0_exact_zero_logit_diff_vs_baseline(overrides):
    key = jax.random.PRNGKey(101)
    base_cfg = _small_dual_axis_cfg()
    upg_cfg = _small_dual_axis_cfg(**overrides)

    base_model, base_state = eqx.nn.make_with_state(OutputSequenceGenerator)(base_cfg, key)
    upg_model, upg_state = eqx.nn.make_with_state(OutputSequenceGenerator)(upg_cfg, key)
    base_model = eqx.nn.inference_mode(base_model)
    upg_model = eqx.nn.inference_mode(upg_model)

    # Confirm all shared baseline leaves are bit-exact identical (zero RNG key drift!)
    base_map = {
        jax.tree_util.keystr(p): np.asarray(v)
        for p, v in jax.tree_util.tree_leaves_with_path(eqx.filter(base_model, eqx.is_inexact_array))
    }
    upg_map = {
        jax.tree_util.keystr(p): np.asarray(v)
        for p, v in jax.tree_util.tree_leaves_with_path(eqx.filter(upg_model, eqx.is_inexact_array))
    }
    for path, arr in base_map.items():
        np.testing.assert_array_equal(upg_map[path], arr, err_msg=f"RNG drift in shared leaf {path}")

    # Forward logits must match bit-for-bit (exact 0.0 diff) across all 7 heads!
    audio = jax.random.normal(jax.random.PRNGKey(102), (2, 8_000), dtype=jnp.float32) * 0.2
    rope = precompute_frequencies(get_model_attention_size(base_model), 128)
    base_logits, _ = base_model.predict(base_state, audio, rope, attention_implementation="xla")
    upg_logits, _ = upg_model.predict(upg_state, audio, rope, attention_implementation="xla")

    for head in ALL_7_HEADS:
        diff = float(jnp.max(jnp.abs(getattr(upg_logits, head) - getattr(base_logits, head))))
        assert diff == 0.0, f"Step-0 logit diff for {head} was {diff}, expected exact 0.0"


def test_step0_and_step1_gradient_flow_and_stop_gradient_contracts():
    cfg = _tiny_multires_dual_axis_cfg(
        dual_axis_single_ffn=True,
        decoder_feedback_kernel_size=7,
        finger_release_refine=True,
        finger_release_refine_dim=16,
        finger_release_refine_kernel_size=7,
    )
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(201))
    params, static = eqx.partition(model, eqx.is_inexact_array)

    audio = jax.random.normal(jax.random.PRNGKey(202), (2, 400), dtype=jnp.float32) * 0.25
    rope = precompute_frequencies(get_model_attention_size(model), 64)
    t_frames = 400 // cfg["dft_hop_length"]
    rng = np.random.default_rng(203)
    targets = jnp.asarray(
        (rng.uniform(size=(t_frames, PACKED_TARGET_WITH_KEY_RELEASE_DIM)) > 0.7).astype(np.float32)
    )
    loss_opts = LossOptions(finger_release_weight=0.5)

    def _loss_fn(p):
        m = eqx.combine(p, static)
        (logits, _probs), _ = m(audio, state, rope, attention_implementation="xla")
        return compute_transcription_loss(logits, targets, loss_options=loss_opts)

    # Step-0 gradients (zero-initialized fb_conv & key_refine_head)
    loss0, grads0 = jax.value_and_grad(_loss_fn)(params)
    assert np.isfinite(float(loss0))
    for leaf in jax.tree_util.tree_leaves(grads0):
        assert bool(jnp.all(jnp.isfinite(leaf)))
    assert float(jnp.linalg.norm(grads0.decoder.fb_conv.weight)) > 0.0
    assert float(jnp.linalg.norm(grads0.decoder.key_refine_head.weight)) > 0.0
    assert float(jnp.linalg.norm(grads0.decoder.key_refine_head.bias)) > 0.0
    assert float(jnp.linalg.norm(grads0.transformer.layers.time_ffn.out_proj.weight)) > 0.0

    # Apply 1 Muon optimizer update -> Step-1 gradients flow into ALL Arm C & B1 & backbone params!
    tx, _ = train_mod.setup_optimizers(
        base_learning_rate=1e-3,
        weight_decay=5e-3,
        warmup_steps=0,
        num_steps=10,
        optimizer="muon",
    )
    opt_state = tx.init(params)
    updates, opt_state = tx.update(grads0, opt_state, params)
    params1 = optax.apply_updates(params, updates)

    loss1, grads1 = jax.value_and_grad(_loss_fn)(params1)
    assert np.isfinite(float(loss1))
    for leaf in jax.tree_util.tree_leaves(grads1):
        assert bool(jnp.all(jnp.isfinite(leaf)))
    for name, arr in (
        ("fb_conv.weight", grads1.decoder.fb_conv.weight),
        ("key_refine_h_proj.weight", grads1.decoder.key_refine_h_proj.weight),
        ("key_refine_fb_conv.weight", grads1.decoder.key_refine_fb_conv.weight),
        ("key_refine_norm.weight", grads1.decoder.key_refine_norm.weight),
        ("key_refine_norm.bias", grads1.decoder.key_refine_norm.bias),
        ("key_refine_head.weight", grads1.decoder.key_refine_head.weight),
        ("key_refine_head.bias", grads1.decoder.key_refine_head.bias),
        ("transformer.time_attn.query_proj", grads1.transformer.layers.time_attn.query_proj.weight),
        ("dft_stem.blocks[0].conv1", grads1.dft_stem.backbone.blocks[0].conv1.weight),
    ):
        assert float(jnp.linalg.norm(arr)) > 0.0, f"Zero step-1 gradient for {name}"

    # Direct isolation test on DualAxisConditionedDecoder:
    # 1. Arm C receives live gradient into `h` (NOT detached)
    # 2. Arm C strictly detaches onset/frame/offset/pedal probs via stop_gradient
    # 3. Arm B1 strictly detaches onset/pedal probs via stop_gradient
    dec = eqx.combine(params1, static).decoder
    x_in = jax.random.normal(jax.random.PRNGKey(204), (12, 88, 16), dtype=jnp.float32)

    # Zero baseline key_frame_head/key_offset_head so key_frame_logits/key_offset_logits == refine_delta ONLY!
    dec_refine_only = eqx.tree_at(
        lambda d: (
            d.key_frame_head.weight,
            d.key_frame_head.bias,
            d.key_offset_head.weight,
            d.key_offset_head.bias,
        ),
        dec,
        (
            jnp.zeros_like(dec.key_frame_head.weight),
            jnp.zeros_like(dec.key_frame_head.bias),
            jnp.zeros_like(dec.key_offset_head.weight),
            jnp.zeros_like(dec.key_offset_head.bias),
        ),
    )

    def _refine_only_loss(d_mod, x):
        lg, _ = d_mod(x)
        return jnp.sum(lg.key_frame ** 2) + jnp.sum(lg.key_offset ** 2)

    grad_dec, grad_x = jax.grad(_refine_only_loss, argnums=(0, 1))(dec_refine_only, x_in)
    # Live h -> x_in MUST get nonzero gradient!
    assert float(jnp.linalg.norm(grad_x)) > 0.0
    # Detached probability heads (onset/pedal/frame/offset) MUST get exact ZERO gradient from Arm C!
    assert float(jnp.max(jnp.abs(grad_dec.onset_head.weight))) == 0.0
    assert float(jnp.max(jnp.abs(grad_dec.pedal_head.weight))) == 0.0
    assert float(jnp.max(jnp.abs(grad_dec.frame_head.weight))) == 0.0
    assert float(jnp.max(jnp.abs(grad_dec.offset_head.weight))) == 0.0
    assert float(jnp.max(jnp.abs(grad_dec.cond_conv.weight))) == 0.0
    assert float(jnp.max(jnp.abs(grad_dec.fb_conv.weight))) == 0.0

    # Also prove Arm B1 fb_conv strictly detaches onset_head & pedal_head:
    dec_b1_active = _with_nonzero_v07_weights(model, seed=205).decoder

    def _frame_only_loss(d_mod):
        lg, _ = d_mod(x_in)
        return jnp.sum(lg.frame ** 2)

    grad_b1 = jax.grad(_frame_only_loss)(dec_b1_active)
    assert float(jnp.linalg.norm(grad_b1.fb_conv.weight)) > 0.0
    assert float(jnp.max(jnp.abs(grad_b1.onset_head.weight))) == 0.0
    assert float(jnp.max(jnp.abs(grad_b1.pedal_head.weight))) == 0.0


# ---------------------------------------------------------------------------
# 4. Muon vs AdamW routing & weight decay mask + BF16/ensemble optimizer step
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_layers", [1, 10])
def test_muon_and_weight_decay_routing_for_b1_c_and_single_ffn(num_layers: int):
    cfg = _full_v07_cfg(
        num_dual_axis_layers=num_layers,
        dual_axis_ffn_expansion=2.5,
        dual_axis_single_ffn=True,
        decoder_feedback_kernel_size=7,
        finger_release_refine=True,
        finger_release_refine_dim=16,
        finger_release_refine_kernel_size=7,
    )
    model, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(301))
    params = eqx.filter(model, eqx.is_inexact_array)
    audit = _collect_routing(params)

    stacked_dn = optax.contrib.MuonDimensionNumbers(reduction_axis=-1, output_axis=-2)
    linear_dn = optax.contrib.MuonDimensionNumbers(reduction_axis=1, output_axis=0)
    conv2d_dn = optax.contrib.MuonDimensionNumbers(reduction_axis=(1, 2, 3), output_axis=0)

    # single_ffn: freq_ffn & freq_ffn_norm completely absent!
    assert not any("freq_ffn" in p for p in audit)

    # Remaining stacked 3D transformer weights -> per-layer Muon + decayed
    for path in (
        ".transformer.layers.freq_attn.query_proj.weight",
        ".transformer.layers.freq_attn.key_proj.weight",
        ".transformer.layers.freq_attn.value_proj.weight",
        ".transformer.layers.freq_attn.output_proj.weight",
        ".transformer.layers.time_attn.query_proj.weight",
        ".transformer.layers.time_attn.key_proj.weight",
        ".transformer.layers.time_attn.value_proj.weight",
        ".transformer.layers.time_attn.output_proj.weight",
        ".transformer.layers.time_ffn.in_proj.weight",
        ".transformer.layers.time_ffn.out_proj.weight",
    ):
        shape, dn, wd = audit[path]
        assert len(shape) == 3 and shape[0] == num_layers
        assert dn == stacked_dn
        assert wd is True

    # Stacked 2D norms/biases -> AdamW (None), no decay (zero accidental 2D filter_vmap misrouting!)
    for path in (
        ".transformer.layers.freq_attn_norm.weight",
        ".transformer.layers.freq_attn_norm.bias",
        ".transformer.layers.time_attn_norm.weight",
        ".transformer.layers.time_attn_norm.bias",
        ".transformer.layers.time_ffn_norm.weight",
        ".transformer.layers.time_ffn_norm.bias",
        ".transformer.layers.time_ffn.in_proj.bias",
        ".transformer.layers.time_ffn.out_proj.bias",
        ".transformer.layers.freq_rel_bias",
    ):
        _, dn, wd = audit[path]
        assert dn is None, f"{path} misrouted to Muon: {dn}"
        assert wd is False, f"{path} unexpectedly decayed"

    # Arm B1 fb_conv -> 4D Conv2d Muon + decayed (bias-free)
    fb_shape, fb_dn, fb_wd = audit[".decoder.fb_conv.weight"]
    assert fb_shape == (128, 4, 7, 1)
    assert fb_dn == conv2d_dn
    assert fb_wd is True
    assert ".decoder.fb_conv.bias" not in audit

    # Arm C hidden projections -> Muon + decayed
    h_shape, h_dn, h_wd = audit[".decoder.key_refine_h_proj.weight"]
    assert h_shape == (16, 128)
    assert h_dn == linear_dn
    assert h_wd is True
    assert ".decoder.key_refine_h_proj.bias" not in audit

    rfb_shape, rfb_dn, rfb_wd = audit[".decoder.key_refine_fb_conv.weight"]
    assert rfb_shape == (16, 6, 7, 1)
    assert rfb_dn == conv2d_dn
    assert rfb_wd is True
    assert ".decoder.key_refine_fb_conv.bias" not in audit

    # Arm C norm -> AdamW + no decay
    for path in (".decoder.key_refine_norm.weight", ".decoder.key_refine_norm.bias"):
        _, dn, wd = audit[path]
        assert dn is None
        assert wd is False

    # Arm C output head -> AdamW partition (where Muon sets adam_weight_decay=0.0)
    w_shape, w_dn, _w_wd = audit[".decoder.key_refine_head.weight"]
    b_shape, b_dn, b_wd = audit[".decoder.key_refine_head.bias"]
    assert w_shape == (2, 16) and b_shape == (2,)
    assert w_dn is None
    assert b_dn is None
    assert b_wd is False

    # Verify actual Muon optimizer runs with adam_weight_decay=0.0 on key_refine_head
    # (zero gradient + nonzero weight => zero update on key_refine_head!)
    small_cfg = _tiny_multires_dual_axis_cfg(
        dual_axis_single_ffn=True,
        decoder_feedback_kernel_size=7,
        finger_release_refine=True,
    )
    sm, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(small_cfg, jax.random.PRNGKey(302))
    sm = _with_nonzero_v07_weights(sm, seed=303)
    sm_bf16 = eqx.filter(change_fp_precision(sm, jnp.bfloat16), eqx.is_inexact_array)
    tx, _ = train_mod.setup_optimizers(
        base_learning_rate=1e-2,
        weight_decay=5e-2,
        warmup_steps=0,
        num_steps=10,
        optimizer="muon",
    )
    opt_state = tx.init(sm_bf16)
    zero_grads = jax.tree_util.tree_map(jnp.zeros_like, sm_bf16)
    updates, _ = tx.update(zero_grads, opt_state, sm_bf16)
    # key_refine_head is in AdamW partition with adam_weight_decay=0.0 -> zero update under zero grad
    assert float(jnp.max(jnp.abs(updates.decoder.key_refine_head.weight))) == 0.0
    # fb_conv is in Muon partition with weight_decay=5e-2 -> nonzero decay update under zero grad
    assert float(jnp.max(jnp.abs(updates.decoder.fb_conv.weight))) > 0.0
    assert float(jnp.max(jnp.abs(updates.decoder.key_refine_h_proj.weight))) > 0.0
    assert float(jnp.max(jnp.abs(updates.decoder.key_refine_fb_conv.weight))) > 0.0


# ---------------------------------------------------------------------------
# 5. Core ML export mirror parity (adversarial inputs) & StableHLO FP16 audit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rope_layout", ["half", "interleaved"])
@pytest.mark.parametrize("dual_axis_version", [2, 1])
def test_coreml_export_mirror_parity_across_adversarial_inputs(rope_layout: str, dual_axis_version: int):
    cfg = _tiny_multires_dual_axis_cfg(
        dual_axis_version=dual_axis_version,
        dual_axis_single_ffn=True,
        decoder_feedback_kernel_size=7,
        finger_release_refine=True,
        finger_release_refine_dim=12,
        finger_release_refine_kernel_size=7,
    )
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(401))
    model = eqx.nn.inference_mode(_with_nonzero_v07_weights(model, seed=402))
    transformed = prepare_model_for_coreml_export(model, rope_layout=rope_layout)

    if dual_axis_version == 2:
        assert isinstance(transformed.transformer, ExportDualAxisTransformerStack)
        assert isinstance(transformed.transformer.layers, ExportDualAxisLayer)
    else:
        assert isinstance(transformed.transformer, DualAxisTransformerStack)
        assert isinstance(transformed.transformer.layers, DualAxisLayer)
    assert transformed.transformer.layers.freq_ffn is None
    assert transformed.transformer.layers.freq_ffn_norm is None
    assert isinstance(transformed.transformer.layers.freq_attn, ExportSelfAttention)
    assert isinstance(transformed.transformer.layers.time_attn, ExportSelfAttention)

    n = int(cfg["sample_rate"] * 0.25)
    rope = precompute_frequencies(get_model_attention_size(model), 128)
    mono = jax.random.normal(jax.random.PRNGKey(403), (n,), dtype=jnp.float32) * 0.2
    stereo = jax.random.normal(jax.random.PRNGKey(404), (2, n), dtype=jnp.float32) * 0.2
    adversarial_inputs = {
        "silence": jnp.zeros((2, n), dtype=jnp.float32),
        "faint": stereo * 5e-4,
        "mono_dup": jnp.stack([mono, mono], axis=0),
        "stereo": stereo,
        "clipped": jnp.clip(stereo * 20.0, -1.0, 1.0),
    }

    for label, x in adversarial_inputs.items():
        _, expected = model.predict(
            state, x, rope, unroll_transformer=True, use_fft_stft=False, attention_implementation="xla"
        )
        _, got = transformed.predict(
            state, x, rope, unroll_transformer=True, use_fft_stft=False, attention_implementation="xla"
        )
        for head in ALL_7_HEADS:
            e = np.asarray(getattr(expected, head))
            g = np.asarray(getattr(got, head))
            assert np.all(np.isfinite(g)), f"{label}/{head}"
            np.testing.assert_allclose(g, e, rtol=1e-5, atol=1e-5, err_msg=f"{label}/{head}")

    # Explicitly prove B1 fb_conv and C key_refine_head are active in the exported model
    x_stereo = adversarial_inputs["stereo"]
    _, got_full = transformed.predict(
        state, x_stereo, rope, unroll_transformer=True, use_fft_stft=False, attention_implementation="xla"
    )
    zero_b1 = eqx.tree_at(
        lambda m: m.decoder.fb_conv.weight,
        transformed,
        jnp.zeros_like(transformed.decoder.fb_conv.weight),
    )
    _, got_no_b1 = zero_b1.predict(
        state, x_stereo, rope, unroll_transformer=True, use_fft_stft=False, attention_implementation="xla"
    )
    assert float(jnp.max(jnp.abs(got_full.frame - got_no_b1.frame))) > 1e-4

    zero_c = eqx.tree_at(
        lambda m: (m.decoder.key_refine_head.weight, m.decoder.key_refine_head.bias),
        transformed,
        (
            jnp.zeros_like(transformed.decoder.key_refine_head.weight),
            jnp.zeros_like(transformed.decoder.key_refine_head.bias),
        ),
    )
    _, got_no_c = zero_c.predict(
        state, x_stereo, rope, unroll_transformer=True, use_fft_stft=False, attention_implementation="xla"
    )
    assert float(jnp.max(jnp.abs(got_full.key_frame - got_no_c.key_frame))) > 1e-3
    assert float(jnp.max(jnp.abs(got_full.key_offset - got_no_c.key_offset))) > 1e-3


@pytest.mark.parametrize(
    "label,overrides",
    [
        (
            "L8_2ffn_B1_C",
            dict(
                num_dual_axis_layers=8,
                dual_axis_ffn_expansion=2.0,
                dual_axis_single_ffn=False,
                decoder_feedback_kernel_size=7,
                finger_release_refine=True,
                finger_release_refine_dim=16,
                finger_release_refine_kernel_size=7,
            ),
        ),
        (
            "L10_singleffn_25x_B1_C",
            dict(
                num_dual_axis_layers=10,
                dual_axis_ffn_expansion=2.5,
                dual_axis_single_ffn=True,
                decoder_feedback_kernel_size=7,
                finger_release_refine=True,
                finger_release_refine_dim=16,
                finger_release_refine_kernel_size=7,
            ),
        ),
    ],
    ids=["L8_2ffn_B1_C", "L10_singleffn_25x_B1_C"],
)
def test_full_scale_stablehlo_fp16_audit_and_parity(label: str, overrides: dict):
    cfg = _full_v07_cfg(**overrides)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(450))
    model = eqx.nn.inference_mode(_with_nonzero_v07_weights(model, seed=451))

    jax_exported, _hlo = export_model_to_stablehlo(
        model,
        state,
        sample_rate=16_000,
        duration=5.0,
        dtype=jnp.float16,
        unroll_transformer=True,
        optimize=True,
        include_finger_release=True,
    )
    mlir = jax_exported.mlir_module()
    for forbidden in (
        "stablehlo.gather",
        "stablehlo.scatter",
        "stablehlo.while",
        "stablehlo.fft",
        "stablehlo.custom_call",
    ):
        assert forbidden not in mlir, f"{label}: found forbidden op {forbidden}"

    rank5_count = sum(
        1
        for line in mlir.splitlines()
        if "tensor<" in line and any(t.count("x") >= 5 for t in line.split("tensor<")[1:])
    )
    assert rank5_count == 0, f"{label}: found {rank5_count} rank-5+ tensor lines in StableHLO"

    # Execute exported StableHLO FP16 module on full (2, 80000) audio and check tight parity vs eager FP16
    x_f16 = (jax.random.normal(jax.random.PRNGKey(452), (2, 80_000), dtype=jnp.float32) * 0.15).astype(
        jnp.float16
    )
    exp_out = jax_exported.call(x_f16)

    eager_f16 = change_fp_precision(model, jnp.float16)
    state_f16 = change_fp_precision(state, jnp.float16)
    rope = precompute_frequencies(get_model_attention_size(eager_f16), 512)
    _, eager_out = eager_f16.predict(
        state_f16, x_f16, rope, unroll_transformer=True, use_fft_stft=False, attention_implementation="xla"
    )

    for head in ALL_7_HEADS:
        got = np.asarray(getattr(exp_out, head), np.float32)
        ref = np.asarray(getattr(eager_out, head), np.float32)
        assert np.all(np.isfinite(got)), f"{label}/{head}: non-finite StableHLO output"
        np.testing.assert_allclose(got, ref, atol=1e-2, err_msg=f"{label}/{head}")


# ---------------------------------------------------------------------------
# 6. remat_mode, ensemble vmap, and microbatch gradient accumulation parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dual_axis_version", [2, 1])
def test_remat_modes_forward_and_grad_parity_single_ffn_b1_c(dual_axis_version: int):
    cfg = _tiny_multires_dual_axis_cfg(
        dual_axis_version=dual_axis_version,
        dual_axis_single_ffn=True,
        decoder_feedback_kernel_size=7,
        finger_release_refine=True,
        finger_release_refine_dim=12,
        finger_release_refine_kernel_size=5,
    )
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(501))
    model = _with_nonzero_v07_weights(model, seed=502)
    params, static = eqx.partition(model, eqx.is_inexact_array)

    audio = jax.random.normal(jax.random.PRNGKey(503), (2, 400), dtype=jnp.float32) * 0.2
    rope = precompute_frequencies(get_model_attention_size(model), 64)
    t_frames = 400 // cfg["dft_hop_length"]
    targets = jnp.asarray(
        (np.random.default_rng(504).uniform(size=(t_frames, PACKED_TARGET_WITH_KEY_RELEASE_DIM)) > 0.7).astype(
            np.float32
        )
    )
    loss_opts = LossOptions(finger_release_weight=0.5)

    def _run(mode: str):
        def _loss_fn(p):
            m = eqx.combine(p, static)
            (lg, _), _ = m(
                audio,
                state,
                rope,
                remat_transformer=mode,
                attention_implementation="xla",
            )
            return compute_transcription_loss(lg, targets, loss_options=loss_opts)

        return jax.value_and_grad(_loss_fn)(params)

    ref_loss, ref_grads = _run("off")
    for mode in ("freq_only", "full"):
        loss, grads = _run(mode)
        np.testing.assert_allclose(float(loss), float(ref_loss), rtol=1e-5, atol=1e-5, err_msg=mode)
        for (p, rg), (_, g) in zip(
            jax.tree_util.tree_leaves_with_path(ref_grads),
            jax.tree_util.tree_leaves_with_path(grads),
        ):
            np.testing.assert_allclose(
                np.asarray(g),
                np.asarray(rg),
                rtol=1e-4,
                atol=1e-5,
                err_msg=f"v{dual_axis_version} remat={mode} {jax.tree_util.keystr(p)}",
            )


def test_ensemble_vmap_and_microbatch_parity_single_ffn_b1_c():
    cfg = _tiny_multires_dual_axis_cfg(
        dual_axis_single_ffn=True,
        decoder_feedback_kernel_size=7,
        finger_release_refine=True,
        finger_release_refine_dim=12,
        finger_release_refine_kernel_size=5,
    )
    ens_keys = jax.random.split(jax.random.PRNGKey(510), 2)

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def _make_ens(k):
        m, st = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)
        return _with_nonzero_v07_weights(m, seed=511), st

    ens_model, ens_state = _make_ens(ens_keys)
    ens_params, ens_static = eqx.partition(ens_model, eqx.is_inexact_array)

    batch_size = 4
    n_samples = 400
    t_frames = n_samples // cfg["dft_hop_length"]
    audios = jax.random.normal(jax.random.PRNGKey(512), (batch_size, 2, n_samples), dtype=jnp.float32) * 0.2
    targets = jnp.asarray(
        (
            np.random.default_rng(513).uniform(size=(batch_size, t_frames, PACKED_TARGET_WITH_KEY_RELEASE_DIM))
            > 0.7
        ).astype(np.float32)
    )
    rope = precompute_frequencies(get_model_attention_size(ens_model), 64)
    loss_opts = LossOptions(finger_release_weight=0.5)

    def _member_batch_loss(member_p, member_st, xs, ys):
        m = eqx.combine(member_p, ens_static)

        def _one(x, y):
            (lg, _), _ = m(x, member_st, rope, attention_implementation="xla")
            return compute_transcription_loss(lg, y, loss_options=loss_opts)

        return jnp.mean(jax.vmap(_one)(xs, ys))

    # Direct full batch across ensemble E=2
    vg_direct = jax.vmap(jax.value_and_grad(_member_batch_loss), in_axes=(0, 0, None, None))
    direct_losses, direct_grads = vg_direct(ens_params, ens_state, audios, targets)

    # Microbatch accumulation (2 microbatches of size 2) across ensemble E=2
    mb_losses_list = []
    mb_grads_acc = jax.tree_util.tree_map(jnp.zeros_like, ens_params)
    for mb_idx in range(2):
        sl = slice(mb_idx * 2, (mb_idx + 1) * 2)
        l_mb, g_mb = vg_direct(ens_params, ens_state, audios[sl], targets[sl])
        mb_losses_list.append(l_mb)
        mb_grads_acc = jax.tree_util.tree_map(lambda a, b: a + b * 0.5, mb_grads_acc, g_mb)
    mb_losses = 0.5 * (mb_losses_list[0] + mb_losses_list[1])

    np.testing.assert_allclose(np.asarray(mb_losses), np.asarray(direct_losses), rtol=1e-5, atol=1e-5)
    for (p, dg), (_, mg) in zip(
        jax.tree_util.tree_leaves_with_path(direct_grads),
        jax.tree_util.tree_leaves_with_path(mb_grads_acc),
    ):
        np.testing.assert_allclose(
            np.asarray(mg),
            np.asarray(dg),
            rtol=1e-4,
            atol=1e-5,
            err_msg=f"microbatch mismatch at {jax.tree_util.keystr(p)}",
        )


# ---------------------------------------------------------------------------
# 7. Orbax checkpoint save/load round-trip & resume config mismatch rejection
# ---------------------------------------------------------------------------


def test_orbax_roundtrip_and_resume_mismatch_rejection(tmp_path: Path):
    ckpt_dir = tmp_path / "v07_ckpt"
    cfg = _tiny_multires_dual_axis_cfg(
        dual_axis_single_ffn=True,
        decoder_feedback_kernel_size=7,
        finger_release_head=True,
        finger_release_refine=True,
        finger_release_refine_kernel_size=5,
        finger_release_refine_dim=12,
    )

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def _make_ens(k):
        m, st = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)
        return _with_nonzero_v07_weights(m, seed=601), st

    ens_model, ens_state = _make_ens(jax.random.split(jax.random.PRNGKey(600), 1))
    params = eqx.filter(ens_model, eqx.is_inexact_array)

    mgr = ocp.CheckpointManager(
        ckpt_dir,
        item_names=("params", "state"),
        options=ocp.CheckpointManagerOptions(create=True, max_to_keep=2),
        metadata=get_model_metadata(cfg),
    )
    mgr.save(
        step=5,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(params),
            state=ocp.args.StandardSave(ens_state),
        ),
    )
    mgr.wait_until_finished()

    # 1. Restore via load_newest_checkpoint (no override & partial override)
    restored, restored_state = load_newest_checkpoint(ckpt_dir, model_replication=False)
    assert restored.transformer.layers.freq_ffn is None
    assert restored.decoder.fb_conv is not None
    assert restored.decoder.fb_conv.kernel_size == (7, 1)
    assert restored.decoder.key_refine_fb_conv is not None
    assert restored.decoder.key_refine_fb_conv.kernel_size == (5, 1)
    assert restored.decoder.key_refine_h_proj.out_features == 12

    orig_single = jax.tree_util.tree_map(lambda a: a[0] if eqx.is_array(a) else a, ens_model)
    orig_state = jax.tree_util.tree_map(lambda a: a[0] if eqx.is_array(a) else a, ens_state)
    audio = jax.random.normal(jax.random.PRNGKey(602), (2, 400), dtype=jnp.float32) * 0.2
    rope = precompute_frequencies(get_model_attention_size(restored), 64)
    orig_logits, _ = eqx.nn.inference_mode(orig_single).predict(orig_state, audio, rope, attention_implementation="xla")
    rest_logits, _ = eqx.nn.inference_mode(restored).predict(restored_state, audio, rope, attention_implementation="xla")
    for head in ALL_7_HEADS:
        np.testing.assert_allclose(
            np.asarray(getattr(rest_logits, head)),
            np.asarray(getattr(orig_logits, head)),
            rtol=0.0,
            atol=0.0,
            err_msg=head,
        )

    # Partial config overrides omitting prerequisites (including {} and {"backbone": "dual-axis"})
    # must merge cleanly onto saved_config and restore without failing validation!
    for override in (
        {},
        {"backbone": "dual-axis"},
        {
            k: v
            for k, v in cfg.items()
            if k
            not in (
                "dual_axis_single_ffn",
                "decoder_feedback_kernel_size",
                "finger_release_refine",
                "finger_release_refine_kernel_size",
                "finger_release_refine_dim",
            )
        },
    ):
        restored_partial, _ = load_newest_checkpoint(
            ckpt_dir, config=override, model_replication=False
        )
        assert restored_partial.transformer.layers.freq_ffn is None
        assert restored_partial.decoder.fb_conv is not None
        assert restored_partial.decoder.key_refine_head is not None

    # Legacy explicit `dims` override on a metadata-free checkpoint still translates width & hop
    legacy_tr_dir = tmp_path / "legacy_dims_ckpt"
    legacy_tr_cfg = {
        **model_config,
        "stem": "dft",
        "backbone": "transformer",
        "stem_mono": True,
        "transformer_hidden_dim": 64,
        "dft_hop_length": 10,
        "dft_n_fft": 64,
        "dft_n_bins": 16,
        "dft_backbone_channels": [4, 8],
        "num_transformer_layers": 1,
        "num_transformer_heads": 2,
        "attention_size": 8,
        "transformer_dropout_rate": 0.0,
        "sdd_rate": 0.0,
    }

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def _make_tr_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(legacy_tr_cfg, k)

    tr_ens, tr_st = _make_tr_ens(jax.random.split(jax.random.PRNGKey(610), 1))
    tr_mgr = ocp.CheckpointManager(
        legacy_tr_dir,
        item_names=("params", "state"),
        options=ocp.CheckpointManagerOptions(create=True, max_to_keep=2),
        metadata={},  # missing metadata: caller must supply legacy `dims` override
    )
    tr_mgr.save(
        step=1,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(eqx.filter(tr_ens, eqx.is_inexact_array)),
            state=ocp.args.StandardSave(tr_st),
        ),
    )
    tr_mgr.wait_until_finished()
    restored_dims, _ = load_newest_checkpoint(
        legacy_tr_dir,
        config={
            "stem": "dft",
            "backbone": "transformer",
            "dims": [32, 64],
            "dft_n_fft": 64,
            "dft_n_bins": 16,
            "dft_backbone_channels": [4, 8],
            "num_transformer_layers": 1,
            "num_transformer_heads": 2,
            "attention_size": 8,
            "transformer_dropout_rate": 0.0,
            "sdd_rate": 0.0,
        },
        model_replication=False,
    )
    assert restored_dims.decoder.onset_head.in_features == 64
    assert restored_dims.dft_stem.stft.hop_length == 10

    # Nonempty saved legacy metadata (dims=[8, 16, 64] -> hop 20) overridden by dims=[32, 64] -> hop 10
    legacy_tr_saved_dir = tmp_path / "legacy_dims_saved_hop_ckpt"
    tr_mgr_saved = ocp.CheckpointManager(
        legacy_tr_saved_dir,
        item_names=("params", "state"),
        options=ocp.CheckpointManagerOptions(create=True, max_to_keep=2),
        metadata={
            "model": {
                "stem": "dft",
                "backbone": "transformer",
                "stem_mono": True,
                "dims": [8, 16, 64],
                "dft_n_fft": 64,
                "dft_n_bins": 16,
                "dft_backbone_channels": [4, 8],
                "num_transformer_layers": 1,
                "num_transformer_heads": 2,
                "attention_size": 8,
                "transformer_dropout_rate": 0.0,
                "sdd_rate": 0.0,
            }
        },
    )
    tr_mgr_saved.save(
        step=1,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(eqx.filter(tr_ens, eqx.is_inexact_array)),
            state=ocp.args.StandardSave(tr_st),
        ),
    )
    tr_mgr_saved.wait_until_finished()
    restored_dims_override, _ = load_newest_checkpoint(
        legacy_tr_saved_dir,
        config={"dims": [32, 64]},
        model_replication=False,
    )
    assert restored_dims_override.decoder.onset_head.in_features == 64
    assert restored_dims_override.dft_stem.stft.hop_length == 10

    # Nonempty saved legacy metadata with nondefault raw_stem_kernel_size=7 (dims=[8,16,64] -> hop 28):
    # repeating dims preserves hop 28, shortening to [32,64] yields hop 14.
    legacy_tr_k7_dir = tmp_path / "legacy_dims_k7_ckpt"
    tr_mgr_k7 = ocp.CheckpointManager(
        legacy_tr_k7_dir,
        item_names=("params", "state"),
        options=ocp.CheckpointManagerOptions(create=True, max_to_keep=2),
        metadata={
            "model": {
                "stem": "dft",
                "backbone": "transformer",
                "stem_mono": True,
                "dims": [8, 16, 64],
                "raw_stem_kernel_size": 7,
                "dft_n_fft": 64,
                "dft_n_bins": 16,
                "dft_backbone_channels": [4, 8],
                "num_transformer_layers": 1,
                "num_transformer_heads": 2,
                "attention_size": 8,
                "transformer_dropout_rate": 0.0,
                "sdd_rate": 0.0,
            }
        },
    )
    tr_mgr_k7.save(
        step=1,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(eqx.filter(tr_ens, eqx.is_inexact_array)),
            state=ocp.args.StandardSave(tr_st),
        ),
    )
    tr_mgr_k7.wait_until_finished()
    restored_k7_same, _ = load_newest_checkpoint(
        legacy_tr_k7_dir, config={"dims": [8, 16, 64]}, model_replication=False
    )
    assert restored_k7_same.dft_stem.stft.hop_length == 28
    restored_k7_short, _ = load_newest_checkpoint(
        legacy_tr_k7_dir, config={"dims": [32, 64]}, model_replication=False
    )
    assert restored_k7_short.dft_stem.stft.hop_length == 14

    # 2. Resume with no explicit flags OR matching explicit flags succeeds
    resolved, step = train_mod.resolve_training_model_config(ckpt_dir, stem="dft-multires")
    assert step == 5
    assert resolved["dual_axis_single_ffn"] is True
    assert resolved["decoder_feedback_kernel_size"] == 7
    assert resolved["finger_release_refine"] is True
    assert resolved["finger_release_refine_kernel_size"] == 5
    assert resolved["finger_release_refine_dim"] == 12

    resolved_match, step_match = train_mod.resolve_training_model_config(
        ckpt_dir,
        stem="dft-multires",
        dual_axis_single_ffn=True,
        decoder_feedback_kernel_size=7,
        finger_release_refine=True,
        finger_release_refine_kernel_size=5,
        finger_release_refine_dim=12,
        explicit_args={
            "dual_axis_single_ffn",
            "decoder_feedback_kernel_size",
            "finger_release_refine",
            "finger_release_refine_kernel_size",
            "finger_release_refine_dim",
        },
    )
    assert step_match == 5 and resolved_match["decoder_feedback_kernel_size"] == 7

    # 3. Resume with mismatched explicit v0.7 flags raises ValueError cleanly
    mismatch_cases = [
        dict(dual_axis_single_ffn=False, explicit_args={"dual_axis_single_ffn"}),
        dict(decoder_feedback_kernel_size=0, explicit_args={"decoder_feedback_kernel_size"}),
        dict(decoder_feedback_kernel_size=5, explicit_args={"decoder_feedback_kernel_size"}),
        dict(finger_release_refine=False, explicit_args={"finger_release_refine"}),
        dict(finger_release_refine_kernel_size=7, explicit_args={"finger_release_refine_kernel_size"}),
        dict(finger_release_refine_dim=16, explicit_args={"finger_release_refine_dim"}),
    ]
    for kwargs in mismatch_cases:
        with pytest.raises(ValueError, match="Cannot resume checkpoint"):
            train_mod.resolve_training_model_config(ckpt_dir, stem="dft-multires", **kwargs)

    # 4. Resolver rejects malformed types BEFORE coercion on both fresh and resumed checkpoints
    fresh_dir = tmp_path / "fresh_empty"
    malformed_cases = [
        dict(decoder_feedback_kernel_size=7.9, explicit_args={"decoder_feedback_kernel_size"}),
        dict(decoder_feedback_kernel_size=True, explicit_args={"decoder_feedback_kernel_size"}),
        dict(dual_axis_single_ffn="False", explicit_args={"dual_axis_single_ffn"}),
        dict(dual_axis_single_ffn=1, explicit_args={"dual_axis_single_ffn"}),
        dict(finger_release_refine="False", explicit_args={"finger_release_refine"}),
        dict(finger_release_refine_kernel_size=5.9, explicit_args={"finger_release_refine_kernel_size"}),
        dict(finger_release_refine_dim=12.9, explicit_args={"finger_release_refine_dim"}),
    ]
    for kwargs in malformed_cases:
        with pytest.raises(ValueError):
            train_mod.resolve_training_model_config(
                ckpt_dir, stem="dft-multires", **kwargs
            )
        with pytest.raises(ValueError):
            train_mod.resolve_training_model_config(
                fresh_dir, stem="dft-multires", backbone="dual-axis", finger_release_head=True, **kwargs
            )


def test_fp16_pre_norm_branch_sums_and_residual_logits_do_not_overflow():
    """Verify DualAxisConditionedDecoder preserves exact FP32 pre-norm branch sums and
    residual release logits across overflow (40000+40000), constant-sum cancellation
    (150-149.875 vs 100-99.875), and low-order signal preservation (128 + [0, 0.0625]),
    and verify fp32_prenorm_sum_region / fp32_input_region_selector protect those exact
    FP32 islands through Core ML's add_fp16_cast pass without affecting legacy graphs."""
    dec = DualAxisConditionedDecoder(
        dim=8,
        finger_release_head=True,
        key=jax.random.PRNGKey(650),
        decoder_feedback_kernel_size=5,
        finger_release_refine=True,
        finger_release_refine_kernel_size=5,
        finger_release_refine_dim=8,
    )
    cc_b = jnp.zeros_like(dec.cond_conv.bias).at[0].set(40_000.0)
    fb_w = jnp.zeros_like(dec.fb_conv.weight).at[0, 0, 2, 0].set(40_000.0)
    rh_w = jnp.zeros_like(dec.key_refine_h_proj.weight).at[0, 0].set(16_000.0)
    rfb_w = jnp.zeros_like(dec.key_refine_fb_conv.weight).at[0, 0, 2, 0].set(40_000.0)
    head_w = jnp.ones_like(dec.key_refine_head.weight) * 0.1
    onset_b = jnp.full_like(dec.onset_head.bias, 10.0)
    kf_b = jnp.full_like(dec.key_frame_head.bias, 40_000.0)
    ko_b = jnp.full_like(dec.key_offset_head.bias, 40_000.0)
    ref_b = jnp.full_like(dec.key_refine_head.bias, 40_000.0)

    dec_hi = eqx.tree_at(
        lambda d: (
            d.onset_head.weight,
            d.onset_head.bias,
            d.cond_conv.weight,
            d.cond_conv.bias,
            d.fb_conv.weight,
            d.key_refine_h_proj.weight,
            d.key_refine_fb_conv.weight,
            d.key_refine_head.weight,
            d.key_refine_head.bias,
            d.key_frame_head.bias,
            d.key_offset_head.bias,
        ),
        dec,
        (
            jnp.zeros_like(dec.onset_head.weight),
            onset_b,
            jnp.zeros_like(dec.cond_conv.weight),
            cc_b,
            fb_w,
            rh_w,
            rfb_w,
            head_w,
            ref_b,
            kf_b,
            ko_b,
        ),
    )
    dec_f16 = change_fp_precision(dec_hi, jnp.float16)
    x = jnp.zeros((6, 88, 8), dtype=jnp.float16).at[:, :, 0].set(jnp.float16(10.0))

    # Sanity-prove naive FP16 sum overflows to inf while individual operands are finite
    assert bool(jnp.isfinite(jnp.float16(40_000.0)))
    assert not bool(jnp.isfinite(jnp.float16(40_000.0) + jnp.float16(40_000.0)))

    logits, probs = dec_f16(x)
    assert logits.key_frame.dtype == jnp.float32
    assert logits.key_offset.dtype == jnp.float32
    assert probs.key_frame.dtype == jnp.float16
    assert probs.key_offset.dtype == jnp.float16
    for head in ALL_7_HEADS:
        l_arr = np.asarray(getattr(logits, head), np.float32)
        p_arr = np.asarray(getattr(probs, head), np.float32)
        assert np.all(np.isfinite(l_arr)), f"FP16 overflow/inf/NaN in {head} logits"
        assert np.all(np.isfinite(p_arr)), f"FP16 overflow/inf/NaN in {head} probs"

    # Precision-loss regression cases on Arm B1 pre-norm sum in FP16:
    # 1) signal_erasure: a=[128]*8, b=[0, 0.0625]*4 (FP16 128+0.0625 rounds to 128, FP32 gives +-0.995)
    # 2) const_sum: a=[150, 100]*4, b=[-149.875, -99.875]*4 (true sum == 0.125 constant -> LN == 0)
    # 3) near_cancel: a=[128]*8, b=[-128, -127]*4 (true sum alternates 0, 1 -> LN == +-0.99998)
    for case_name, a_vals, b_vals in (
        ("signal_erasure", [128.0] * 8, [0.0, 0.0625] * 4),
        ("const_sum_150_100", [150.0, 100.0] * 4, [-149.875, -99.875] * 4),
        ("near_cancel_128", [128.0] * 8, [-128.0, -127.0] * 4),
    ):
        a_arr = jnp.asarray(a_vals, dtype=jnp.float32)
        b_arr = jnp.asarray(b_vals, dtype=jnp.float32)
        dec_case = eqx.tree_at(
            lambda d: (
                d.onset_head.weight,
                d.onset_head.bias,
                d.cond_conv.weight,
                d.cond_conv.bias,
                d.fb_conv.weight,
                d.cond_gamma,
                d.frame_head.weight,
                d.frame_head.bias,
            ),
            dec,
            (
                jnp.zeros_like(dec.onset_head.weight),
                jnp.full_like(dec.onset_head.bias, 20.0),
                jnp.zeros_like(dec.cond_conv.weight),
                a_arr.reshape(dec.cond_conv.bias.shape),
                jnp.zeros_like(dec.fb_conv.weight).at[:, 0, 2, 0].set(b_arr),
                jnp.ones_like(dec.cond_gamma),
                jnp.ones_like(dec.frame_head.weight),
                jnp.zeros_like(dec.frame_head.bias),
            ),
        )
        x_zero = jnp.zeros((5, 88, 8), dtype=jnp.float32)
        lg_f32, _ = dec_case(x_zero)
        lg_f16, _ = change_fp_precision(dec_case, jnp.float16)(x_zero.astype(jnp.float16))
        np.testing.assert_allclose(
            np.asarray(lg_f16.frame, np.float32),
            np.asarray(lg_f32.frame, np.float32),
            rtol=2e-3,
            atol=2e-3,
            err_msg=case_name,
        )

    # Structural verification of fp32_prenorm_sum_region & fp32_input_region_selector on MIL-shaped graph
    class _Var:
        def __init__(self, dtype, op=None, val=None):
            self.dtype = dtype
            self.op = op
            self.val = val
            self.child_ops = []

    class _Op:
        def __init__(self, op_type, inputs, out_dtype, block, val=None):
            self.op_type = op_type
            self.inputs = inputs
            self.enclosing_block = block
            self.blocks = []
            self.outputs = [_Var(out_dtype, op=self, val=val)]
            for v in (inputs.values() if isinstance(inputs, dict) else inputs):
                if v is not None:
                    v.child_ops.append(self)
            block.operations.append(self)

    class _Block:
        def __init__(self):
            self.outer_op = None
            self.inputs = {}
            self.operations = []

    FP16, FP32 = "fp16", "fp32"
    fn = _Block()
    x_in = _Var(FP16)
    fn.inputs["samples"] = x_in
    # STFT input island (fp16 -> cast fp32 -> conv fp32 -> cast fp16)
    stft_cast = _Op("cast", {"x": x_in}, FP32, fn)
    stft_conv = _Op("conv", {"x": stft_cast.outputs[0]}, FP32, fn)
    stft_exit = _Op("cast", {"x": stft_conv.outputs[0]}, FP16, fn)
    # Legacy LayerNorm (single cast -> layer_norm -> cast fp16) MUST NOT be protected
    leg_cast = _Op("cast", {"x": stft_exit.outputs[0]}, FP32, fn)
    leg_ln = _Op("layer_norm", {"x": leg_cast.outputs[0]}, FP32, fn)
    leg_exit = _Op("cast", {"x": leg_ln.outputs[0]}, FP16, fn)
    # Legacy AttnRes delta add (2 casts -> add -> cast fp16, no layer_norm/sigmoid) MUST NOT be protected
    ar_c1 = _Op("cast", {"x": leg_exit.outputs[0]}, FP32, fn)
    ar_c2 = _Op("cast", {"x": leg_exit.outputs[0]}, FP32, fn)
    ar_add = _Op("add", {"x": ar_c1.outputs[0], "y": ar_c2.outputs[0]}, FP32, fn)
    ar_exit = _Op("cast", {"x": ar_add.outputs[0]}, FP16, fn)
    # Arm B1: cond_conv(fp16) + fb_conv(fp16) -> cast(fp32) -> add(fp32) -> transpose(fp32) -> layer_norm(fp32) -> cast(fp16)
    b1_conv1 = _Op("conv", {"x": ar_exit.outputs[0]}, FP16, fn)
    b1_conv2 = _Op("conv", {"x": ar_exit.outputs[0]}, FP16, fn)
    b1_c1 = _Op("cast", {"x": b1_conv1.outputs[0]}, FP32, fn)
    b1_c2 = _Op("cast", {"x": b1_conv2.outputs[0]}, FP32, fn)
    b1_add = _Op("add", {"x": b1_c1.outputs[0], "y": b1_c2.outputs[0]}, FP32, fn)
    b1_tr = _Op("transpose", {"x": b1_add.outputs[0]}, FP32, fn)
    b1_ln = _Op("layer_norm", {"x": b1_tr.outputs[0]}, FP32, fn)
    b1_exit = _Op("cast", {"x": b1_ln.outputs[0]}, FP16, fn)
    b1_gelu = _Op("gelu", {"x": b1_exit.outputs[0]}, FP16, fn)
    # Arm C residual logit (fused sigmoid form): linear(fp16)->cast(fp32) + slice/squeeze->cast(fp32) -> add -> sigmoid -> cast(fp16)
    c_lin1 = _Op("linear", {"x": b1_gelu.outputs[0]}, FP16, fn)
    c_lin2 = _Op("linear", {"x": b1_gelu.outputs[0]}, FP16, fn)
    c_c1 = _Op("cast", {"x": c_lin1.outputs[0]}, FP32, fn)
    c_sl = _Op("slice_by_index", {"x": c_lin2.outputs[0]}, FP16, fn)
    c_sq = _Op("squeeze", {"x": c_sl.outputs[0]}, FP16, fn)
    c_c2 = _Op("cast", {"x": c_sq.outputs[0]}, FP32, fn)
    c_add = _Op("add", {"x": c_c1.outputs[0], "y": c_c2.outputs[0]}, FP32, fn)
    c_sig = _Op("sigmoid", {"x": c_add.outputs[0]}, FP32, fn)
    c_exit = _Op("cast", {"x": c_sig.outputs[0]}, FP16, fn)
    # Arm C residual logit (JAX decomposed 1 / (1 + exp(-x)) form):
    # cast(fp32) + cast(fp32) -> add(fp32) -> sub(0, x) -> exp -> add(1, e) -> real_div(1, d) -> cast(fp16)
    d_c1 = _Op("cast", {"x": c_lin1.outputs[0]}, FP32, fn)
    d_c2 = _Op("cast", {"x": c_sq.outputs[0]}, FP32, fn)
    d_add = _Op("add", {"x": d_c1.outputs[0], "y": d_c2.outputs[0]}, FP32, fn)
    d_sub = _Op("sub", {"x": _Var(FP32, val=0.0), "y": d_add.outputs[0]}, FP32, fn)
    d_exp = _Op("exp", {"x": d_sub.outputs[0]}, FP32, fn)
    d_add1 = _Op("add", {"x": _Var(FP32, val=1.0), "y": d_exp.outputs[0]}, FP32, fn)
    d_div = _Op("real_div", {"x": _Var(FP32, val=1.0), "y": d_add1.outputs[0]}, FP32, fn)
    d_exit = _Op("cast", {"x": d_div.outputs[0]}, FP16, fn)

    prenorm = fp32_prenorm_sum_region(fn, fp32_dtype=FP32)
    assert prenorm == {
        b1_c1, b1_c2, b1_add, b1_tr, b1_ln,
        c_c1, c_c2, c_add, c_sig,
        d_c1, d_c2, d_add, d_sub, d_exp, d_add1, d_div,
    }

    select = fp32_input_region_selector(fp32_dtype=FP32)
    # Protected FP32 ops return False (keep FP32); everything else returns True (cast/keep FP16)
    for op in (
        stft_cast, stft_conv,
        b1_c1, b1_c2, b1_add, b1_tr, b1_ln,
        c_c1, c_c2, c_add, c_sig,
        d_c1, d_c2, d_add, d_sub, d_exp, d_add1, d_div,
    ):
        assert select(op) is False, f"{op.op_type} should stay FP32"
    for op in (
        stft_exit, leg_cast, leg_ln, leg_exit,
        ar_c1, ar_c2, ar_add, ar_exit,
        b1_conv1, b1_conv2, b1_exit, b1_gelu, c_exit, d_exit,
    ):
        assert select(op) is True, f"{op.op_type} should NOT be protected in FP32"

    # Exercise _assert_fp32_release_output_chain on fused, sub(0,x), and mul(-1,x) sigmoids + negative check
    _assert_fp32_release_output_chain(c_exit.outputs[0], FP16, FP32)
    _assert_fp32_release_output_chain(d_exit.outputs[0], FP16, FP32)
    for mul_inputs in (
        {"x": _Var(FP32, val=-1.0), "y": d_add.outputs[0]},
        {"x": d_add.outputs[0], "y": _Var(FP32, val=-1.0)},
    ):
        m_neg = _Op("mul", mul_inputs, FP32, fn)
        m_exp = _Op("exp", {"x": m_neg.outputs[0]}, FP32, fn)
        m_add1 = _Op("add", {"x": m_exp.outputs[0], "y": _Var(FP32, val=1.0)}, FP32, fn)
        m_div = _Op("real_div", {"x": _Var(FP32, val=1.0), "y": m_add1.outputs[0]}, FP32, fn)
        m_exit = _Op("cast", {"x": m_div.outputs[0]}, FP16, fn)
        _assert_fp32_release_output_chain(m_exit.outputs[0], FP16, FP32)
    # Negative check: raw FP32 residual add wrapped in FP16 exit cast (skipping sigmoid) must fail sigmoid check
    bad_exit = _Op("cast", {"x": c_add.outputs[0]}, FP16, fn)
    with pytest.raises(AssertionError, match="sigmoid"):
        _assert_fp32_release_output_chain(bad_exit.outputs[0], FP16, FP32)


def _assert_fp32_release_output_chain(out_var, fp16_dtype, fp32_dtype) -> None:
    """Assert a Core ML release probability output exits an FP32 fused or decomposed sigmoid
    fed by an FP32 residual addition of two FP32 cast/const operands."""
    assert out_var.dtype == fp16_dtype, f"Expected FP16 probability output, got {out_var.dtype}"
    exit_op = out_var.op
    assert exit_op is not None and exit_op.op_type == "cast", (
        f"Expected FP32->FP16 exit cast on release output, got {getattr(exit_op, 'op_type', None)}"
    )
    sig_var = exit_op.inputs["x"]
    assert sig_var.dtype == fp32_dtype, f"Expected FP32 sigmoid output, got {sig_var.dtype}"
    sig_op = sig_var.op
    assert sig_op is not None and sig_op.outputs[0].dtype == fp32_dtype

    if sig_op.op_type == "sigmoid":
        add_var = sig_op.inputs["x"]
    else:
        # Match decomposed 1 / (1 + exp(-x)) strictly in FP32
        if sig_op.op_type == "real_div":
            assert _is_fp32_const_value(sig_op.inputs["x"], 1.0, fp32_dtype)
            add1_var = sig_op.inputs["y"]
        elif sig_op.op_type == "reciprocal":
            add1_var = sig_op.inputs["x"]
        else:
            raise AssertionError(f"Expected fused or decomposed sigmoid, got {sig_op.op_type}")

        add1_op = add1_var.op
        assert add1_op is not None and add1_op.op_type == "add" and add1_var.dtype == fp32_dtype
        ax, ay = add1_op.inputs["x"], add1_op.inputs["y"]
        if _is_fp32_const_value(ax, 1.0, fp32_dtype):
            exp_var = ay
        elif _is_fp32_const_value(ay, 1.0, fp32_dtype):
            exp_var = ax
        else:
            raise AssertionError("Expected add(1.0, exp(-x)) in decomposed sigmoid")

        exp_op = exp_var.op
        assert exp_op is not None and exp_op.op_type == "exp" and exp_var.dtype == fp32_dtype
        neg_var = exp_op.inputs["x"]
        neg_op = neg_var.op
        assert neg_op is not None and neg_var.dtype == fp32_dtype
        if neg_op.op_type == "neg":
            add_var = neg_op.inputs["x"]
        elif neg_op.op_type == "sub":
            assert _is_fp32_const_value(neg_op.inputs["x"], 0.0, fp32_dtype)
            add_var = neg_op.inputs["y"]
        elif neg_op.op_type == "mul":
            mx, my = neg_op.inputs["x"], neg_op.inputs["y"]
            if _is_fp32_const_value(mx, -1.0, fp32_dtype):
                add_var = my
            elif _is_fp32_const_value(my, -1.0, fp32_dtype):
                add_var = mx
            else:
                raise AssertionError("Expected mul(-1.0, x) in decomposed sigmoid")
        else:
            raise AssertionError(f"Expected neg/sub/mul(-1, x) in decomposed sigmoid, got {neg_op.op_type}")

    add_op = add_var.op
    assert add_op is not None and add_op.op_type == "add" and add_var.dtype == fp32_dtype
    x_is_cast, x_ops = _trace_fp32_cast_origin(add_op.inputs["x"], fp32_dtype)
    y_is_cast, y_ops = _trace_fp32_cast_origin(add_op.inputs["y"], fp32_dtype)
    assert x_ops is not None and y_ops is not None and (x_is_cast or y_is_cast), (
        "Expected FP32 residual add of two FP32 cast/const operands"
    )


def test_coreml_mil_conversion_with_nonzero_b1_c_and_single_ffn():
    """Platform-gated Core ML MIL pass & conversion check (skipped when coremltools/stablehlo_coreml absent)."""
    ct = pytest.importorskip("coremltools")
    pytest.importorskip("stablehlo_coreml")
    from coremltools.converters.mil.mil import types as mil_types
    from coremltools.converters.mil.mil.passes.pass_pipeline import PassPipelineManager
    from stablehlo_coreml import convert
    from export import build_coreml_pass_pipeline, export_model_to_coreml

    cfg = _tiny_multires_dual_axis_cfg(
        dual_axis_single_ffn=True,
        decoder_feedback_kernel_size=7,
        finger_release_head=True,
        finger_release_refine=True,
        finger_release_refine_dim=12,
        finger_release_refine_kernel_size=7,
    )
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(680))
    model = eqx.nn.inference_mode(_with_nonzero_v07_weights(model, seed=681))
    _, hlo = export_model_to_stablehlo(
        model,
        state,
        sample_rate=cfg["sample_rate"],
        duration=0.25,
        max_pos=64,
        dtype=jnp.float16,
        unroll_transformer=True,
        optimize=True,
        include_finger_release=True,
    )
    program = convert(hlo, minimum_deployment_target=ct.target.iOS18)
    pipeline = build_coreml_pass_pipeline(optimize=True, fp16_compute=True)
    PassPipelineManager.apply_pipeline(program, pipeline)
    fn = program.functions["main"]
    ops = [op for op in fn.operations if op.op_type != "const"]
    assert "gather" not in {op.op_type for op in ops}

    has_ln_fusion = "common::fuse_layernorm" in pipeline.passes
    has_fp16_cast = "common::add_fp16_cast" in pipeline.passes
    # In both fused and fallback modes, both release outputs must trace back through
    # FP32 sigmoid (fused or decomposed) to their FP32 residual addition.
    for out_var in fn.outputs[-2:]:
        _assert_fp32_release_output_chain(out_var, mil_types.fp16, mil_types.fp32)

    if has_ln_fusion and has_fp16_cast:
        # Both Arm B1 & Arm C pre-norm LayerNorms stay FP32 after common::add_fp16_cast
        fp32_lns = [op for op in ops if op.op_type == "layer_norm" and op.outputs[0].dtype == mil_types.fp32]
        assert len(fp32_lns) == 2
    else:
        # Fallback mode (add_fp16_cast disabled): FP16 backbone ops stay FP16 while both
        # Arm B1 & Arm C pre-norm branch sums feed unfused FP32 LayerNorm (`reduce_mean` + `sub`)
        # rather than AttnRes delta adds (which exit directly to cast/add).
        def _feeds_unfused_fp32_ln(var) -> bool:
            stack = [var]
            visited = set()
            while stack:
                cur = stack.pop()
                children = list(getattr(cur, "child_ops", ()))
                child_types = {
                    c.op_type
                    for c in children
                    if c.outputs and all(o.dtype == mil_types.fp32 for o in c.outputs)
                }
                if "reduce_mean" in child_types and "sub" in child_types:
                    return True
                for c in children:
                    if c in visited:
                        continue
                    visited.add(c)
                    if (
                        c.op_type in ("transpose", "reshape", "squeeze", "expand_dims")
                        and c.outputs
                        and all(o.dtype == mil_types.fp32 for o in c.outputs)
                    ):
                        stack.extend(c.outputs)
            return False

        fp32_prenorm_adds = [
            op
            for op in ops
            if op.op_type == "add"
            and op.outputs[0].dtype == mil_types.fp32
            and op.inputs["x"].dtype == mil_types.fp32
            and op.inputs["y"].dtype == mil_types.fp32
            and _trace_fp32_cast_origin(op.inputs["x"], mil_types.fp32)[1] is not None
            and _trace_fp32_cast_origin(op.inputs["y"], mil_types.fp32)[1] is not None
            and (
                _trace_fp32_cast_origin(op.inputs["x"], mil_types.fp32)[0]
                or _trace_fp32_cast_origin(op.inputs["y"], mil_types.fp32)[0]
            )
            and _feeds_unfused_fp32_ln(op.outputs[0])
        ]
        # Exactly 2 pre-norm branch sums: Arm B1 (cond_conv + fb_conv) and Arm C (refine_h + refine_fb)
        assert len(fp32_prenorm_adds) == 2

    cml = export_model_to_coreml(
        model,
        state,
        sample_rate=cfg["sample_rate"],
        duration=0.25,
        max_pos=64,
        dtype=jnp.float16,
        save_path=None,
        optimize=True,
        include_finger_release=True,
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )
    assert cml is not None


# ---------------------------------------------------------------------------
# 8. Exact GMACs & parameter count estimator verification
# ---------------------------------------------------------------------------


def test_exact_mac_and_parameter_budgets():
    m_base, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(
        _full_v07_cfg(num_dual_axis_layers=8, dual_axis_ffn_expansion=2.0),
        jax.random.PRNGKey(700),
    )
    m_b1, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(
        _full_v07_cfg(
            num_dual_axis_layers=8,
            dual_axis_ffn_expansion=2.0,
            decoder_feedback_kernel_size=7,
        ),
        jax.random.PRNGKey(700),
    )
    m_l8_b1_c, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(
        _full_v07_cfg(
            num_dual_axis_layers=8,
            dual_axis_ffn_expansion=2.0,
            decoder_feedback_kernel_size=7,
            finger_release_refine=True,
            finger_release_refine_dim=16,
            finger_release_refine_kernel_size=7,
        ),
        jax.random.PRNGKey(700),
    )
    m_l10_sffn, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(
        _full_v07_cfg(
            num_dual_axis_layers=10,
            dual_axis_ffn_expansion=2.5,
            dual_axis_single_ffn=True,
            decoder_feedback_kernel_size=7,
            finger_release_refine=True,
            finger_release_refine_dim=16,
            finger_release_refine_kernel_size=7,
        ),
        jax.random.PRNGKey(700),
    )
    m_l10_2ffn, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(
        _full_v07_cfg(
            num_dual_axis_layers=10,
            dual_axis_ffn_expansion=2.0,
            dual_axis_single_ffn=False,
            decoder_feedback_kernel_size=7,
            finger_release_refine=True,
            finger_release_refine_dim=16,
            finger_release_refine_kernel_size=7,
        ),
        jax.random.PRNGKey(700),
    )

    p_base = count_model_parameters(m_base)
    p_b1 = count_model_parameters(m_b1)
    p_l8_b1_c = count_model_parameters(m_l8_b1_c)
    p_l10_sffn = count_model_parameters(m_l10_sffn)
    p_l10_2ffn = count_model_parameters(m_l10_2ffn)

    # Exact delta parameter counts: Arm B1 = +3,584; Arm C (D=16, K=7) = +2,786
    assert p_b1["trainable_total"] - p_base["trainable_total"] == 3_584
    assert p_l8_b1_c["trainable_total"] - p_b1["trainable_total"] == 2_786
    assert p_l10_sffn["trainable_total"] < p_l10_2ffn["trainable_total"]

    g_base = estimate_model_macs(m_base, 80_000)["total_macs"] / 1e9
    g_b1 = estimate_model_macs(m_b1, 80_000)["total_macs"] / 1e9
    g_l8_b1_c = estimate_model_macs(m_l8_b1_c, 80_000)["total_macs"] / 1e9
    g_l10_sffn = estimate_model_macs(m_l10_sffn, 80_000)["total_macs"] / 1e9
    g_l10_2ffn = estimate_model_macs(m_l10_2ffn, 80_000)["total_macs"] / 1e9

    assert g_base == pytest.approx(79.6813, abs=1e-3)
    assert (g_b1 - g_base) == pytest.approx(0.078848, abs=1e-5)
    assert (g_l8_b1_c - g_b1) == pytest.approx(0.060544, abs=1e-5)
    assert g_l8_b1_c == pytest.approx(79.8206, abs=1e-3)
    assert g_l10_sffn == pytest.approx(81.8256, abs=1e-3)
    assert g_l10_2ffn == pytest.approx(98.0458, abs=1e-3)
