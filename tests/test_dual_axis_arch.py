"""Comprehensive CPU-only tests for Phase 2.2: Multi-Resolution DFT + Dual-Axis Attention.

Covers:
1. Production-shape forward pass `(2, 80000) -> (250, 355)` for `dft` and `dft-multires`
   paired with `--backbone dual-axis`, verifying finiteness, exact shapes, and exact
   prior bias initialization on onset/offset/frame/velocity/pedal heads.
2. Frequency-preserving `DFTStem` / channel-fused `MultiResDFTStem` (`use_fft=True` vs
   `use_fft=False` parity) and validation of incompatible stem/backbone configurations.
3. Backward gradient flow across all stem, FreqToKey, Freq/Time attention, FFN, pedal,
   and conditioned per-key head parameters, plus strict `stop_gradient` isolation and
   CPU training step loss decrease.
4. `remat_transformer=True` vs `False` gradient parity and `unroll_transformer=True` vs
   `False` forward parity (`atol <= 1e-4`).
5. Checkpoint metadata save/restore round-trip through `train.py`,
   `infer.load_newest_checkpoint` (both raw and `--use-ema`), and `evaluate.predict_and_stitch`.
6. Full production-shape FP16 CoreML/StableHLO export audit (`float16[2, 80000]` ->
   `4 x float16[250, 88]` + `float16[250, 3]`) asserting zero `stablehlo.custom_call`,
   zero `stablehlo.while`, zero `stablehlo.fft`, zero `stablehlo.scatter`, and
   `stablehlo.convolution` present.
7. Parameter count and MACs/FLOPs accounting vs baseline `dft + transformer`.
"""

from __future__ import annotations

from pathlib import Path
import sys
import types

if "modelutil" not in sys.modules:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

import equinox as eqx
import jax
import jax.experimental.mesh_utils as mesh_utils
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import numpy as np
import orbax.checkpoint as ocp
import pytest

import evaluate as evaluate_module
from export import export_model_to_stablehlo
import infer as infer_module
from labels import (
    NUM_PEDAL_CHANNELS,
    NUM_PIANO_KEYS,
    PACKED_HEAD_DIM,
    NoteEvent,
    PedalEvent,
    build_factored_targets,
)
from losses import (
    DEFAULT_FRAME_PRIOR,
    DEFAULT_OFFSET_PRIOR,
    DEFAULT_ONSET_PRIOR,
    DEFAULT_PEDAL_FRAME_PRIOR,
    DEFAULT_PEDAL_OFFSET_PRIOR,
    DEFAULT_PEDAL_ONSET_PRIOR,
    compute_transcription_loss,
    prior_to_bias,
)
from model import (
    BatchedSelfAttention,
    DualAxisConditionedDecoder,
    DualAxisFeedForward,
    DualAxisLayer,
    DualAxisTransformerStack,
    OutputSequenceGenerator,
    TranscriptionHeads,
    count_model_parameters,
    estimate_model_macs,
    get_model_metadata,
    model_config,
    resolve_config_attention_size,
)
from rope import precompute_frequencies
from stems import DFTStem, FreqToKeyProjection, MultiResDFTStem
import train as train_module


def _small_dual_axis_config(stem: str = "dft-multires", **overrides):
    """Compact dual-axis config for fast CPU unit tests (hop=20 -> 10 frames on 200 samples)."""
    cfg = dict(model_config)
    cfg.update(
        stem=stem,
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


# =============================================================================
# 1. Production-Shape Instantiation, Forward Pass & Prior Bias Init
# =============================================================================


@pytest.mark.parametrize("stem", ["dft", "dft-multires"])
def test_production_dual_axis_forward_shapes_and_prior_biases(stem):
    """Both dft and dft-multires dual-axis models map (2, 80000) -> (250, 355) with exact priors."""
    cfg = {
        **model_config,
        "stem": stem,
        "backbone": "dual-axis",
        "num_dual_axis_layers": 1,  # keep CPU execution fast while preserving exact production shapes
        "dual_axis_dropout_rate": 0.0,
        "sdd_rate": 0.0,
    }
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(101))
    model = eqx.nn.inference_mode(model)

    assert model.backbone_type == "dual-axis"
    assert isinstance(model.transformer, DualAxisTransformerStack)
    assert isinstance(model.decoder, DualAxisConditionedDecoder)
    assert model.dft_stem.preserve_freq is True
    assert model.dft_stem.sample_rate == 16_000
    if stem == "dft-multires":
        assert isinstance(model.dft_stem, MultiResDFTStem)
        assert model.dft_stem.fuse_channels is True
    else:
        assert isinstance(model.dft_stem, DFTStem)

    head_dim = infer_module.get_model_attention_size(model)
    assert head_dim == 32
    assert head_dim == resolve_config_attention_size(cfg)

    # Exact prior bias initialization on all 5 heads
    np.testing.assert_allclose(
        np.asarray(model.decoder.onset_head.bias),
        prior_to_bias(DEFAULT_ONSET_PRIOR),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(model.decoder.offset_head.bias),
        prior_to_bias(DEFAULT_OFFSET_PRIOR),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(model.decoder.frame_head.bias),
        prior_to_bias(DEFAULT_FRAME_PRIOR),
        atol=1e-5,
    )
    np.testing.assert_allclose(np.asarray(model.decoder.velocity_head.bias), 0.0, atol=1e-7)
    np.testing.assert_allclose(
        np.asarray(model.decoder.pedal_head.bias),
        np.array(
            [
                prior_to_bias(DEFAULT_PEDAL_ONSET_PRIOR),
                prior_to_bias(DEFAULT_PEDAL_OFFSET_PRIOR),
                prior_to_bias(DEFAULT_PEDAL_FRAME_PRIOR),
            ],
            dtype=np.float32,
        ),
        atol=1e-5,
    )
    np.testing.assert_allclose(np.asarray(model.decoder.cond_gamma), 1e-2, atol=1e-7)

    # Production 5.0 s @ 16 kHz stereo waveform -> (250, 355)
    rope = precompute_frequencies(head_dim, 512)
    audio = jax.random.normal(jax.random.PRNGKey(102), (2, 80_000), dtype=jnp.float32) * 0.1
    logits, probs = model.predict(state, audio, rope)

    assert isinstance(logits, TranscriptionHeads)
    assert isinstance(probs, TranscriptionHeads)
    assert logits.onset.shape == (250, NUM_PIANO_KEYS)
    assert logits.offset.shape == (250, NUM_PIANO_KEYS)
    assert logits.frame.shape == (250, NUM_PIANO_KEYS)
    assert logits.velocity.shape == (250, NUM_PIANO_KEYS)
    assert logits.pedal.shape == (250, NUM_PEDAL_CHANNELS)
    assert logits.to_packed().shape == (250, PACKED_HEAD_DIM)
    assert probs.to_packed().shape == (250, PACKED_HEAD_DIM)

    for leaf in jax.tree_util.tree_leaves((logits, probs)):
        assert jnp.all(jnp.isfinite(leaf))


def test_multires_channel_fusion_and_fft_conv_parity():
    """Channel-fused MultiResDFTStem aligns long+short onto (2*C, T, F) with FFT==Conv1d parity."""
    rng = np.random.default_rng(202)
    audio = jnp.asarray(rng.normal(size=(2, 16_000)), dtype=jnp.float32)

    stem_mono = MultiResDFTStem(
        sample_rate=16_000,
        long_n_fft=2048,
        short_n_fft=512,
        hop_length=320,
        long_n_bins=229,
        backbone_channels=[8, 12, 16],
        out_dim=24,
        mono=True,
        fuse_channels=True,
        preserve_freq=True,
        out_freq_tokens=NUM_PIANO_KEYS,
        max_freq_downsamples=2,
        key=jax.random.PRNGKey(11),
    )
    spec_fft = stem_mono.extract_spectrogram(audio, use_fft=True)
    spec_conv = stem_mono.extract_spectrogram(audio, use_fft=False)
    assert spec_fft.shape == (2, 50, 229)
    assert float(jnp.max(jnp.abs(spec_fft - spec_conv))) < 1e-4

    feat_fft = stem_mono(audio, use_fft=True)
    feat_conv = stem_mono(audio, use_fft=False)
    assert feat_fft.shape == (50, NUM_PIANO_KEYS, 24)
    assert float(jnp.max(jnp.abs(feat_fft - feat_conv))) < 1e-4
    # 229 -> 115 -> 58 -> 58 (max_freq_downsamples=2 preserves 58 bins before FreqToKey)
    assert stem_mono.backbone.out_freq_bins == 58

    # Stereo channel-fused -> 4 input channels (2 long + 2 short)
    stem_stereo = MultiResDFTStem(
        sample_rate=16_000,
        long_n_fft=2048,
        short_n_fft=512,
        hop_length=320,
        long_n_bins=229,
        backbone_channels=[8, 12],
        out_dim=16,
        mono=False,
        fuse_channels=True,
        preserve_freq=True,
        out_freq_tokens=NUM_PIANO_KEYS,
        key=jax.random.PRNGKey(12),
    )
    assert stem_stereo.extract_spectrogram(audio, use_fft=True).shape == (4, 50, 229)
    assert stem_stereo(audio, use_fft=True).shape == (50, NUM_PIANO_KEYS, 16)


def test_dual_axis_config_validation():
    """Invalid stem/backbone combinations and invalid head dimensions fail loudly."""
    with pytest.raises(ValueError, match="divisible"):
        resolve_config_attention_size({"backbone": "dual-axis", "dual_axis_dim": 64, "dual_axis_heads": 3})

    with pytest.raises(ValueError, match="even"):
        resolve_config_attention_size({"backbone": "dual-axis", "dual_axis_dim": 15, "dual_axis_heads": 5})

    with pytest.raises(ValueError, match="Unknown backbone"):
        eqx.nn.make_with_state(OutputSequenceGenerator)(
            _small_dual_axis_config(backbone="nonexistent"), jax.random.PRNGKey(0)
        )


# =============================================================================
# 2. Backward Gradient Flow, Stop-Gradient Isolation & Smoke Training
# =============================================================================


def test_dual_axis_gradient_flow_and_stop_gradient_isolation():
    """All dual-axis components get finite non-zero grads; stop_gradient isolates onset/pedal heads."""
    cfg = _small_dual_axis_config("dft-multires")
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(201))
    assert isinstance(model.decoder, DualAxisConditionedDecoder)
    rope = precompute_frequencies(infer_module.get_model_attention_size(model), 64)

    audio = jax.random.normal(jax.random.PRNGKey(202), (2, 200), dtype=jnp.float32)  # 10 frames
    target = jnp.asarray(
        build_factored_targets(
            [NoteEvent(0.04, 0.14, key=39, velocity=0.75)],
            num_frames=10,
            duration_per_frame=0.02,
            pedals=[PedalEvent(0.04, 0.16, value=1.0)],
            has_pedal=True,
        ),
        dtype=jnp.float32,
    )

    def full_loss(m):
        (logits, _), _ = m(audio, state, rope)
        return compute_transcription_loss(logits, target)

    loss_val, grads = eqx.filter_value_and_grad(full_loss)(model)
    assert jnp.isfinite(loss_val)

    # Every key component must receive finite, non-zero gradients
    must_be_nonzero = [
        grads.dft_stem.backbone.blocks[0].conv1.weight,
        grads.dft_stem.backbone.freq_to_key.in_proj.weight,
        grads.dft_stem.backbone.freq_to_key.freq_weight,
        grads.dft_stem.backbone.freq_to_key.freq_bias,
        grads.dft_stem.backbone.freq_to_key.out_proj.weight,
        grads.transformer.freq_pos_emb,
        grads.transformer.layers.freq_attn.query_proj.weight,
        grads.transformer.layers.freq_attn.output_proj.weight,
        grads.transformer.layers.freq_ffn.in_proj.weight,
        grads.transformer.layers.time_attn.query_proj.weight,
        grads.transformer.layers.time_attn.output_proj.weight,
        grads.transformer.layers.time_ffn.in_proj.weight,
        grads.decoder.pedal_conv.weight,
        grads.decoder.pedal_head.weight,
        grads.decoder.onset_head.weight,
        grads.decoder.offset_head.weight,
        grads.decoder.frame_head.weight,
        grads.decoder.velocity_head.weight,
    ]
    must_be_nonzero.extend(
        [
            grads.decoder.cond_conv.weight,
            grads.decoder.cond_norm.weight,
            grads.decoder.cond_gamma,
        ]
    )

    for g in must_be_nonzero:
        assert jnp.all(jnp.isfinite(g))
        assert float(jnp.linalg.norm(g)) > 0.0

    # 1. Conditioning dependence: perturbing onset/pedal biases changes frame/offset/velocity logits
    (base_logits, _), _ = model(audio, state, rope)
    m_onset_bump = eqx.tree_at(
        lambda m: m.decoder.onset_head.bias, model, model.decoder.onset_head.bias + 5.0
    )
    (onset_bump_logits, _), _ = m_onset_bump(audio, state, rope)
    assert float(jnp.max(jnp.abs(onset_bump_logits.frame - base_logits.frame))) > 1e-5
    assert float(jnp.max(jnp.abs(onset_bump_logits.offset - base_logits.offset))) > 1e-5

    m_pedal_bump = eqx.tree_at(
        lambda m: m.decoder.pedal_head.bias, model, model.decoder.pedal_head.bias + 5.0
    )
    (pedal_bump_logits, _), _ = m_pedal_bump(audio, state, rope)
    assert float(jnp.max(jnp.abs(pedal_bump_logits.frame - base_logits.frame))) > 1e-5

    # 2. stop_gradient isolation: conditioned-head-only loss has EXACT ZERO grad on onset & pedal heads
    def conditioned_only_loss(m):
        (logits, _), _ = m(audio, state, rope)
        return (
            jnp.mean(logits.frame ** 2)
            + jnp.mean(logits.offset ** 2)
            + jnp.mean(logits.velocity ** 2)
        )

    c_grads = eqx.filter_grad(conditioned_only_loss)(model)
    assert float(jnp.max(jnp.abs(c_grads.decoder.onset_head.weight))) == 0.0
    assert float(jnp.max(jnp.abs(c_grads.decoder.onset_head.bias))) == 0.0
    assert float(jnp.max(jnp.abs(c_grads.decoder.pedal_head.weight))) == 0.0
    assert float(jnp.max(jnp.abs(c_grads.decoder.pedal_head.bias))) == 0.0
    assert float(jnp.max(jnp.abs(c_grads.decoder.pedal_conv.weight))) == 0.0
    # Meanwhile conditioned branch & shared dual-axis trunk still receive non-zero gradients
    assert float(jnp.linalg.norm(c_grads.decoder.cond_conv.weight)) > 0.0
    assert float(jnp.linalg.norm(c_grads.decoder.cond_gamma)) > 0.0
    assert float(jnp.linalg.norm(c_grads.decoder.frame_head.weight)) > 0.0
    assert float(jnp.linalg.norm(c_grads.transformer.layers.time_attn.query_proj.weight)) > 0.0


def test_dual_axis_cpu_smoke_training_reduces_loss():
    """A few default-optimizer steps via train.setup_optimizers must reduce loss on dft-multires + dual-axis."""
    cfg = _small_dual_axis_config("dft-multires")
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(210))
    rope = precompute_frequencies(infer_module.get_model_attention_size(model), 64)

    dpf = 0.02
    tgt = build_factored_targets(
        [NoteEvent(0.04, 0.14, key=39, velocity=0.7)],
        num_frames=10,
        duration_per_frame=dpf,
        pedals=[PedalEvent(0.04, 0.16, value=1.0)],
        has_pedal=True,
    )
    y = jnp.asarray(np.stack([tgt, tgt], axis=0), dtype=jnp.float32)
    t_axis = np.arange(200, dtype=np.float32) / float(cfg["sample_rate"])
    tone = np.sin(2.0 * np.pi * 261.63 * t_axis)
    x = jnp.asarray(
        np.stack([np.stack([tone, tone]), np.stack([tone * 0.8, tone * 0.8])], axis=0),
        dtype=jnp.float32,
    )

    tx, _ = train_module.setup_optimizers(
        base_learning_rate=1e-3,
        weight_decay=1e-4,
        warmup_steps=1,
        num_steps=12,
    )
    opt_state = tx.init(eqx.filter(model, eqx.is_inexact_array))

    def loss_fn(m):
        (logits, _), _ = jax.vmap(m, in_axes=(0, None, None), out_axes=(0, None))(x, state, rope)
        return compute_transcription_loss(logits, y)

    @eqx.filter_jit
    def step_fn(m, opt_s):
        loss, grads = eqx.filter_value_and_grad(loss_fn)(m)
        updates, new_opt_s = tx.update(grads, opt_s, eqx.filter(m, eqx.is_inexact_array))
        return eqx.apply_updates(m, updates), new_opt_s, loss

    losses = []
    for _ in range(8):
        model, opt_state, loss = step_fn(model, opt_state)
        losses.append(float(loss))

    assert all(np.isfinite(l) for l in losses)
    assert losses[-1] < losses[0] * 0.7, f"Expected loss to decrease, got {losses}"


# =============================================================================
# 3. Remat Gradient Parity & Unroll Forward Parity
# =============================================================================


def test_dual_axis_remat_gradient_and_unroll_forward_parity():
    """remat_transformer=True matches False in loss/grads; unroll_transformer=True matches False."""
    cfg = _small_dual_axis_config("dft-multires", num_dual_axis_layers=3)
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(301))
    model = eqx.nn.inference_mode(model)
    rope = precompute_frequencies(infer_module.get_model_attention_size(model), 64)
    audio = jax.random.normal(jax.random.PRNGKey(302), (2, 200), dtype=jnp.float32)

    # Forward parity: unroll=True vs unroll=False
    logits_scan, probs_scan = model.predict(state, audio, rope, unroll_transformer=False)
    logits_unroll, probs_unroll = model.predict(state, audio, rope, unroll_transformer=True)
    for l_scan, l_unroll in zip(
        jax.tree_util.tree_leaves((logits_scan, probs_scan)),
        jax.tree_util.tree_leaves((logits_unroll, probs_unroll)),
    ):
        np.testing.assert_allclose(np.asarray(l_scan), np.asarray(l_unroll), atol=1e-4, rtol=1e-4)

    # Loss & gradient parity: remat_transformer=True vs False
    target = jnp.asarray(
        build_factored_targets(
            [NoteEvent(0.04, 0.14, key=44, velocity=0.6)],
            num_frames=10,
            duration_per_frame=0.02,
            has_pedal=False,
        ),
        dtype=jnp.float32,
    )

    def _loss(m, remat):
        (logits, _), _ = m(audio, state, rope, remat_transformer=remat)
        return compute_transcription_loss(logits, target)

    loss_no_remat, grads_no_remat = eqx.filter_value_and_grad(lambda m: _loss(m, False))(model)
    loss_remat, grads_remat = eqx.filter_value_and_grad(lambda m: _loss(m, True))(model)

    assert float(loss_remat) == pytest.approx(float(loss_no_remat), abs=1e-5)
    for g0, g1 in zip(
        jax.tree_util.tree_leaves(eqx.filter(grads_no_remat, eqx.is_inexact_array)),
        jax.tree_util.tree_leaves(eqx.filter(grads_remat, eqx.is_inexact_array)),
    ):
        np.testing.assert_allclose(np.asarray(g0), np.asarray(g1), atol=1e-4, rtol=1e-4)


# =============================================================================
# 4. Checkpoint Metadata, EMA, train.py / infer.py / evaluate.py Round-Trip
# =============================================================================


def test_dual_axis_cli_checkpoint_ema_and_evaluate_roundtrip(tmp_path):
    """CLI parsing, Orbax metadata + EMA round-trip, infer loading, and evaluate.predict_and_stitch."""
    # CLI parsing & validation
    parsed = train_module.parse_args(
        [
            "--stem",
            "dft-multires",
            "--backbone",
            "dual-axis",
            "--dual-axis-dim",
            "64",
            "--dual-axis-heads",
            "2",
            "--dual-axis-layers",
            "3",
        ]
    )
    assert parsed.stem == "dft-multires"
    assert parsed.backbone == "dual-axis"
    assert parsed.dual_axis_dim == 64
    assert parsed.dual_axis_heads == 2
    assert parsed.dual_axis_layers == 3

    with pytest.raises(SystemExit):
        train_module.parse_args(["--backbone", "dual-axis", "--dual-axis-dim", "64", "--dual-axis-heads", "3"])

    # Build an ensemble checkpoint with raw params AND distinct FP32 EMA params
    cfg = _small_dual_axis_config("dft-multires", dual_axis_dim=16, dual_axis_heads=2, num_dual_axis_layers=2)
    ckpt_dir = tmp_path / "dual_axis_ckpt"

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    ens_raw, ens_state = make_ens(jnp.stack([jax.random.PRNGKey(401)]))
    params_raw = eqx.filter(ens_raw, eqx.is_inexact_array)
    ema_params = jax.tree_util.tree_map(lambda a: (a + 0.05).astype(jnp.float32), params_raw)

    mgr = ocp.CheckpointManager(
        ckpt_dir,
        item_names=("params", "state", "ema_params", "ema_state"),
        metadata=get_model_metadata(cfg),
    )
    mgr.save(
        step=7,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(params_raw),
            state=ocp.args.StandardSave(ens_state),
            ema_params=ocp.args.StandardSave(ema_params),
            ema_state=ocp.args.JsonSave({"ema_decay": 0.999, "ema_step": [42]}),
        ),
    )
    mgr.wait_until_finished()

    # Also verify train.restore_training_checkpoint round-trips raw + EMA state cleanly
    mesh = Mesh(mesh_utils.create_device_mesh((len(jax.devices()),)), axis_names=("_",))
    sharding = NamedSharding(mesh, PartitionSpec())
    fresh_ens, fresh_st = make_ens(jnp.stack([jax.random.PRNGKey(999)]))
    resumed_m, _resumed_st, resumed_ema, resumed_ema_step = train_module.restore_training_checkpoint(
        mgr,
        ckpt_dir,
        7,
        fresh_ens,
        fresh_st,
        sharding,
        ema_decay=0.999,
    )
    assert int(resumed_ema_step[0]) == 42
    for orig, res_l, orig_e, res_e in zip(
        jax.tree_util.tree_leaves(params_raw),
        jax.tree_util.tree_leaves(eqx.filter(resumed_m, eqx.is_inexact_array)),
        jax.tree_util.tree_leaves(ema_params),
        jax.tree_util.tree_leaves(resumed_ema),
    ):
        np.testing.assert_array_equal(np.asarray(orig), np.asarray(res_l))
        np.testing.assert_array_equal(np.asarray(orig_e), np.asarray(res_e))

    # resolve_training_model_config restores saved dual-axis metadata and rejects conflicting flags
    resolved_cfg, step = train_module.resolve_training_model_config(
        ckpt_dir,
        stem="dft",
        backbone="transformer",
        explicit_args=(),
    )
    assert step == 7
    assert resolved_cfg["stem"] == "dft-multires"
    assert resolved_cfg["backbone"] == "dual-axis"
    assert resolved_cfg["dual_axis_dim"] == 16
    assert resolved_cfg["dual_axis_heads"] == 2
    assert resolved_cfg["num_dual_axis_layers"] == 2

    with pytest.raises(ValueError, match="--backbone"):
        train_module.resolve_training_model_config(
            ckpt_dir,
            stem="dft-multires",
            backbone="transformer",
            explicit_args={"backbone"},
        )
    with pytest.raises(ValueError, match="--dual-axis-dim"):
        train_module.resolve_training_model_config(
            ckpt_dir,
            stem="dft-multires",
            backbone="dual-axis",
            dual_axis_dim=32,
            explicit_args={"dual_axis_dim"},
        )

    # infer.load_newest_checkpoint(use_ema=False and use_ema=True)
    loaded_raw, loaded_st = infer_module.load_newest_checkpoint(
        ckpt_dir, model_replication=False, use_ema=False
    )
    loaded_ema, loaded_ema_st = infer_module.load_newest_checkpoint(
        ckpt_dir, model_replication=False, use_ema=True
    )
    assert isinstance(loaded_raw.transformer, DualAxisTransformerStack)
    assert isinstance(loaded_ema.transformer, DualAxisTransformerStack)
    assert infer_module.get_model_attention_size(loaded_raw) == 8
    assert infer_module.get_model_attention_size(loaded_ema) == 8

    for orig, rest in zip(
        jax.tree_util.tree_leaves(params_raw),
        jax.tree_util.tree_leaves(eqx.filter(loaded_raw, eqx.is_inexact_array)),
    ):
        np.testing.assert_allclose(np.asarray(orig[0]), np.asarray(rest), atol=0.0)

    for orig_ema, rest_ema in zip(
        jax.tree_util.tree_leaves(ema_params),
        jax.tree_util.tree_leaves(eqx.filter(loaded_ema, eqx.is_inexact_array)),
    ):
        np.testing.assert_allclose(np.asarray(orig_ema[0]), np.asarray(rest_ema), atol=0.0)

    # evaluate.predict_and_stitch runs end-to-end on the restored dual-axis EMA model
    windows = np.random.default_rng(402).normal(size=(2, 2, 200)).astype(np.float32) * 0.1
    # Provide a pure-Python stitch fallback if modelutil stub is active
    orig_stitch = getattr(evaluate_module, "stitch_output_probs")
    try:
        if not hasattr(evaluate_module.modelutil, "stitch_probs"):
            evaluate_module.stitch_output_probs = (
                lambda all_probs, dpf, overlap, valid_frames=None, window_frame_starts=None: np.concatenate(
                    list(all_probs), axis=0
                )[:valid_frames]
            )
        probs, stitched, dpf = evaluate_module.predict_and_stitch(
            loaded_ema,
            loaded_ema_st,
            windows,
            window_duration=0.2,
            overlap=0.0,
            batch_size=2,
            sample_rate=1600,
        )
    finally:
        evaluate_module.stitch_output_probs = orig_stitch

    assert probs.shape == (2, 10, PACKED_HEAD_DIM)
    assert stitched.shape[-1] == PACKED_HEAD_DIM
    assert np.all(np.isfinite(probs))
    assert np.all(np.isfinite(stitched))
    assert dpf == pytest.approx(0.02)


# =============================================================================
# 5. CoreML / StableHLO FP16 Export Audit (Production Shape!)
# =============================================================================


def test_production_fp16_stablehlo_export_audit_dft_multires_dual_axis():
    """Exporting FP16 dft-multires + dual-axis (2, 80000) yields portable static StableHLO."""
    cfg = {
        **model_config,
        "stem": "dft-multires",
        "backbone": "dual-axis",
        "dual_axis_dropout_rate": 0.0,
        "sdd_rate": 0.0,
    }
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(501))
    model = eqx.nn.inference_mode(model)

    jax_exported, hlo_module = export_model_to_stablehlo(
        model,
        state,
        sample_rate=16_000,
        duration=5.0,
        attention_size=None,  # must auto-resolve to 32 via get_model_attention_size
        max_pos=512,
        dtype=jnp.float16,
        unroll_transformer=True,
    )
    assert hlo_module is not None

    # Verify exact input/output ABI: float16[2, 80000] -> 4 x float16[250, 88] + float16[250, 3]
    assert len(jax_exported.in_avals) == 1
    assert jax_exported.in_avals[0].shape == (2, 80_000)
    assert jax_exported.in_avals[0].dtype == jnp.float16

    expected_out_shapes = [
        (250, NUM_PIANO_KEYS),
        (250, NUM_PIANO_KEYS),
        (250, NUM_PIANO_KEYS),
        (250, NUM_PIANO_KEYS),
        (250, NUM_PEDAL_CHANNELS),
    ]
    assert len(jax_exported.out_avals) == 5
    for aval, exp_shape in zip(jax_exported.out_avals, expected_out_shapes):
        assert aval.shape == exp_shape
        assert aval.dtype == jnp.float16

    # CoreML / ANE op audit
    mlir_text = jax_exported.mlir_module()
    assert "stablehlo.custom_call" not in mlir_text
    assert "stablehlo.while" not in mlir_text
    assert "stablehlo.fft" not in mlir_text
    assert "stablehlo.scatter" not in mlir_text
    assert "stablehlo.convolution" in mlir_text


def test_exported_fp16_dual_axis_numerical_parity():
    """Exported FP16 StableHLO graph matches eager JAX FP16 prediction numerically."""
    cfg = _small_dual_axis_config("dft-multires")
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(505))
    model = eqx.nn.inference_mode(model)

    jax_exported, _ = export_model_to_stablehlo(
        model,
        state,
        sample_rate=cfg["sample_rate"],
        duration=0.25,  # 400 samples -> 20 frames
        attention_size=None,
        max_pos=64,
        dtype=jnp.float16,
        unroll_transformer=True,
    )

    x_fp16 = (jax.random.normal(jax.random.PRNGKey(506), (2, 400)) * 0.1).astype(jnp.float16)
    exported_probs = jax_exported.call(x_fp16)

    m_fp16 = infer_module.change_fp_precision(model, jnp.float16)
    s_fp16 = infer_module.change_fp_precision(state, jnp.float16)
    rope = precompute_frequencies(infer_module.get_model_attention_size(m_fp16), 64)
    _, eager_probs = m_fp16.predict(
        s_fp16,
        x_fp16,
        rope,
        unroll_transformer=True,
        use_fft_stft=False,
        attention_implementation="xla",
    )

    for exp_arr, eager_arr in zip(
        jax.tree_util.tree_leaves(exported_probs),
        jax.tree_util.tree_leaves(eager_probs),
    ):
        assert exp_arr.dtype == jnp.float16
        assert jnp.all(jnp.isfinite(exp_arr))
        np.testing.assert_allclose(
            np.asarray(exp_arr, dtype=np.float32),
            np.asarray(eager_arr, dtype=np.float32),
            atol=1e-3,
            rtol=1e-3,
        )


# =============================================================================
# 6. Parameter Count & MACs/FLOPs Accounting
# =============================================================================


def test_parameter_count_and_macs_accounting():
    """count_model_parameters and estimate_model_macs accurately track dual-axis and 1D models."""
    cfg_1d = {**model_config, "stem": "dft", "backbone": "transformer"}
    cfg_da = {**model_config, "stem": "dft-multires", "backbone": "dual-axis"}

    m_1d, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg_1d, jax.random.PRNGKey(601))
    m_da, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg_da, jax.random.PRNGKey(602))

    for m in (m_1d, m_da):
        counts = count_model_parameters(m)
        exact_trainable = sum(
            int(leaf.size) for leaf in jax.tree_util.tree_leaves(eqx.filter(m, eqx.is_inexact_array))
        )
        assert counts["trainable_total"] == exact_trainable
        assert counts["fixed_buffers"] > 0

        macs = estimate_model_macs(m, num_samples=80_000)
        assert macs["total_macs"] > 0
        assert macs["total_flops"] == 2 * macs["total_macs"]
        assert macs["dft_frontend"] > 0
        assert macs["dft_backbone"] > 0
        assert macs["transformer"] > 0
        assert macs["decoder"] > 0

    # Dual-axis with default C=96, H=3, L=4 should stay very lightweight (< 3M params)
    da_counts = count_model_parameters(m_da)
    assert 500_000 < da_counts["trainable_total"] < 3_000_000


def test_freq_rel_bias_and_attn_res_init_gradients_and_muon_routing():
    """Verify freq_rel_bias & AttnRes depth queries init to zero, receive grads, and route to AdamW no-decay."""
    from model import _attn_res_mix

    # 1. _attn_res_mix uniform at zero query and dynamic per-(t,k) when query is non-zero
    v0 = jnp.ones((4, 8, 16), dtype=jnp.float32) * 2.0
    v1 = jnp.ones((4, 8, 16), dtype=jnp.float32) * -2.0
    zero_q = jnp.zeros((16,), dtype=jnp.float32)
    np.testing.assert_allclose(np.asarray(_attn_res_mix([v0, v1], zero_q)), 0.0, atol=1e-6)
    pos_q = jnp.ones((16,), dtype=jnp.float32) * 5.0
    mixed_pos = np.asarray(_attn_res_mix([v0, v1], pos_q))
    # With Norm-AttnRes, RMS-normalized v0 (+2 -> ~+1.0) dominates at positive query
    assert float(np.mean(mixed_pos)) > 0.9

    # 2. Shapes, zero init, and Muon/weight-decay routing on Dual-Axis 128/4/6
    cfg_prod = {
        **model_config,
        "stem": "dft-multires",
        "backbone": "dual-axis",
        "dual_axis_dim": 128,
        "dual_axis_heads": 4,
        "num_dual_axis_layers": 6,
    }
    m_prod, _ = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg_prod, jax.random.PRNGKey(301))
    assert m_prod.transformer.layers.freq_rel_bias.shape == (6, 4, 2 * NUM_PIANO_KEYS - 1)
    assert float(jnp.max(jnp.abs(m_prod.transformer.layers.freq_rel_bias))) == 0.0
    assert len(m_prod.transformer.depth_attn_queries) == 6
    for q in m_prod.transformer.depth_attn_queries:
        assert q.shape == (128,)
        assert float(jnp.max(jnp.abs(q))) == 0.0
    assert len(m_prod.transformer.depth_attn_value_gains) == 7
    for g in m_prod.transformer.depth_attn_value_gains:
        assert g.shape == (128,)
        assert float(jnp.max(jnp.abs(g))) == 0.0

    params_prod = eqx.filter(m_prod, eqx.is_inexact_array)
    dim_nums = train_module.build_muon_dimension_numbers(params_prod)
    wd_mask = train_module.build_weight_decay_mask(params_prod)
    assert dim_nums.transformer.layers.freq_rel_bias is None
    assert wd_mask.transformer.layers.freq_rel_bias is False
    for dn_q, wd_q in zip(dim_nums.transformer.depth_attn_queries, wd_mask.transformer.depth_attn_queries):
        assert dn_q is None
        assert wd_q is False
    for dn_g, wd_g in zip(
        dim_nums.transformer.depth_attn_value_gains, wd_mask.transformer.depth_attn_value_gains
    ):
        assert dn_g is None
        assert wd_g is False
    muon_n, adamw_n = train_module.summarize_muon_param_routing(params_prod)
    assert muon_n / (muon_n + adamw_n) > 0.98

    # 3. Non-zero finite gradients flow into freq_rel_bias and every depth_attn_queries[i]
    cfg_small = _small_dual_axis_config("dft-multires", num_dual_axis_layers=3)
    m_small, st_small = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg_small, jax.random.PRNGKey(302))
    rope = precompute_frequencies(infer_module.get_model_attention_size(m_small), 64)
    tgt = build_factored_targets(
        [NoteEvent(0.04, 0.14, key=39, velocity=0.7)],
        num_frames=10,
        duration_per_frame=0.02,
        pedals=[PedalEvent(0.04, 0.16, value=1.0)],
        has_pedal=True,
    )
    y = jnp.asarray(tgt[None, ...], dtype=jnp.float32)
    t_axis = np.arange(200, dtype=np.float32) / float(cfg_small["sample_rate"])
    tone = np.sin(2.0 * np.pi * 261.63 * t_axis)
    x = jnp.asarray(np.stack([tone, tone])[None, ...], dtype=jnp.float32)

    def loss_fn(m):
        (logits, _), _ = jax.vmap(m, in_axes=(0, None, None), out_axes=(0, None))(x, st_small, rope)
        return compute_transcription_loss(logits, y)

    loss, grads = eqx.filter_value_and_grad(loss_fn)(m_small)
    assert np.isfinite(float(loss))
    rel_grad = np.asarray(grads.transformer.layers.freq_rel_bias)
    assert bool(np.all(np.isfinite(rel_grad)))
    for layer_idx in range(3):
        assert float(np.max(np.abs(rel_grad[layer_idx]))) > 0.0
    for idx, qg in enumerate(grads.transformer.depth_attn_queries):
        qg_np = np.asarray(qg)
        assert bool(np.all(np.isfinite(qg_np)))
        assert float(np.max(np.abs(qg_np))) > 0.0, f"Zero grad on depth_attn_queries[{idx}]"
    for idx, gg in enumerate(grads.transformer.depth_attn_value_gains):
        gg_np = np.asarray(gg)
        assert bool(np.all(np.isfinite(gg_np)))
        assert float(np.max(np.abs(gg_np))) > 0.0, f"Zero grad on depth_attn_value_gains[{idx}]"


def test_legacy_v1_dual_axis_checkpoint_restore_and_key_validation(tmp_path):
    """Legacy checkpoints omitting dual_axis_version restore cleanly as v1; key count is validated."""
    # 1. Legacy v1 checkpoint round-trip (metadata omits dual_axis_version)
    v1_cfg = _small_dual_axis_config("dft-multires", dual_axis_version=1)
    ckpt_dir = tmp_path / "legacy_v1_ckpt"

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(v1_cfg, k)

    ens, st = make_ens(jnp.stack([jax.random.PRNGKey(801)]))
    legacy_meta = get_model_metadata(v1_cfg)
    legacy_meta["model"].pop("dual_axis_version", None)
    assert "dual_axis_version" not in legacy_meta["model"]

    mgr = ocp.CheckpointManager(
        ckpt_dir,
        item_names=("params", "state"),
        metadata=legacy_meta,
    )
    mgr.save(
        step=1,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(eqx.filter(ens, eqx.is_inexact_array)),
            state=ocp.args.StandardSave(st),
        ),
    )
    mgr.wait_until_finished()

    restored, restored_st = infer_module.load_newest_checkpoint(ckpt_dir, model_replication=False)
    assert restored.transformer.dual_axis_version == 1
    assert restored.transformer.depth_attn_queries is None
    assert restored.transformer.depth_attn_value_gains is None
    assert restored.transformer.layers.freq_rel_bias is None
    rope = precompute_frequencies(infer_module.get_model_attention_size(restored), 64)
    (logits, _), _ = restored(jnp.zeros((2, 200), dtype=jnp.float32), restored_st, rope)
    packed = logits.to_packed()
    assert packed.shape == (10, PACKED_HEAD_DIM)
    assert bool(jnp.all(jnp.isfinite(packed)))

    # 1b. Fresh v2 config omitting dual_axis_version persists version=2 in metadata & restores cleanly
    v2_partial_cfg = _small_dual_axis_config("dft-multires")
    v2_partial_cfg.pop("dual_axis_version", None)
    v2_ckpt_dir = tmp_path / "fresh_v2_omitted_version_ckpt"

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_v2_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(v2_partial_cfg, k)

    v2_ens, v2_st = make_v2_ens(jnp.stack([jax.random.PRNGKey(803)]))
    v2_meta = get_model_metadata(v2_partial_cfg)
    assert v2_meta["model"]["dual_axis_version"] == 2
    v2_mgr = ocp.CheckpointManager(
        v2_ckpt_dir,
        item_names=("params", "state"),
        metadata=v2_meta,
    )
    v2_mgr.save(
        step=1,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(eqx.filter(v2_ens, eqx.is_inexact_array)),
            state=ocp.args.StandardSave(v2_st),
        ),
    )
    v2_mgr.wait_until_finished()
    restored_v2, _ = infer_module.load_newest_checkpoint(v2_ckpt_dir, model_replication=False)
    assert restored_v2.transformer.dual_axis_version == 2
    assert restored_v2.transformer.depth_attn_queries is not None
    assert restored_v2.transformer.depth_attn_value_gains is not None
    assert restored_v2.transformer.layers.freq_rel_bias is not None
    # Passing the original config dict (omitting dual_axis_version) inherits saved version=2
    restored_v2_override, _ = infer_module.load_newest_checkpoint(
        v2_ckpt_dir, config=v2_partial_cfg, model_replication=False
    )
    assert restored_v2_override.transformer.dual_axis_version == 2

    # 2. Positional key slot preserved and mismatched key count rejected
    layer = DualAxisLayer(16, 2, 8, 32, 0.0, jax.random.PRNGKey(802), num_keys=4)
    with pytest.raises(ValueError, match="expected key axis of size 4"):
        layer(jnp.zeros((5, 7, 16), dtype=jnp.float32), rope)

    # 3. BF16 return_delta accumulates branch outputs directly without subtracting inputs
    layer_bf16 = eqx.tree_at(
        lambda m: (
            m.freq_attn.output_proj.weight,
            m.freq_ffn.out_proj.weight,
            m.freq_ffn.out_proj.bias,
            m.time_attn.output_proj.weight,
            m.time_ffn.out_proj.weight,
            m.time_ffn.out_proj.bias,
        ),
        layer,
        (
            jnp.zeros_like(layer.freq_attn.output_proj.weight, dtype=jnp.bfloat16),
            jnp.zeros_like(layer.freq_ffn.out_proj.weight, dtype=jnp.bfloat16),
            jnp.full_like(layer.freq_ffn.out_proj.bias, 1e-3, dtype=jnp.bfloat16),
            jnp.zeros_like(layer.time_attn.output_proj.weight, dtype=jnp.bfloat16),
            jnp.zeros_like(layer.time_ffn.out_proj.weight, dtype=jnp.bfloat16),
            jnp.zeros_like(layer.time_ffn.out_proj.bias, dtype=jnp.bfloat16),
        ),
    )
    layer_bf16 = infer_module.change_fp_precision(layer_bf16, dtype=jnp.bfloat16)
    x_ones = jnp.ones((5, 4, 16), dtype=jnp.bfloat16)
    delta = layer_bf16(x_ones, rope, return_delta=True)
    # In BF16, (1.0 + 1e-3) - 1.0 == 0.0, but direct branch accumulation preserves ~1e-3
    assert float(jnp.mean(jnp.abs(delta.astype(jnp.float32)))) > 5e-4


# =============================================================================
# 7. Codex Review Regression Tests (P1 & P2 Fixes)
# =============================================================================


def test_stale_root_metadata_cleared_on_empty_checkpoint_dir(tmp_path):
    """P1-1: Empty checkpoint dir with stale root metadata writes fresh architecture metadata."""
    ckpt_dir = tmp_path / "interrupted_run_ckpt"

    # Simulate an interrupted first run that initialized dft+transformer metadata but never saved a step
    stale_cfg = {**model_config, "stem": "dft", "backbone": "transformer"}
    stale_mgr = ocp.CheckpointManager(
        ckpt_dir,
        item_names=("params", "state"),
        metadata=get_model_metadata(stale_cfg),
    )
    assert stale_mgr.latest_step() is None
    assert (ckpt_dir / "metadata").exists()

    # Now start a fresh dft-multires + dual-axis run in the same empty checkpoint dir
    active_cfg, existing_step = train_module.resolve_training_model_config(
        ckpt_dir,
        stem="dft-multires",
        backbone="dual-axis",
        dual_axis_dim=16,
        dual_axis_heads=2,
        num_dual_axis_layers=2,
        explicit_args={"stem", "backbone", "dual_axis_dim", "dual_axis_heads", "dual_axis_layers"},
    )
    assert existing_step is None
    active_cfg.update(
        sample_rate=1600,
        dft_n_fft=64,
        dft_short_n_fft=32,
        dft_hop_length=20,
        dft_n_bins=24,
        dft_short_n_bins=16,
        dft_fmax=800.0,
        dft_backbone_channels=[8, 12],
        dual_axis_dropout_rate=0.0,
        sdd_rate=0.0,
    )

    mgr = train_module.create_training_checkpoint_manager(
        ckpt_dir,
        active_config=active_cfg,
        options=ocp.CheckpointManagerOptions(max_to_keep=2),
        item_names=("params", "state"),
        existing_step=existing_step,
    )
    meta = getattr(mgr.metadata(), "custom_metadata", mgr.metadata())
    assert meta["model"]["stem"] == "dft-multires"
    assert meta["model"]["backbone"] == "dual-axis"
    assert meta["model"]["dual_axis_dim"] == 16

    # Save step 1, verify clear_stale_root_metadata_if_empty is now a strict no-op, and restore via infer.py
    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(active_cfg, k)

    ens, st = make_ens(jnp.stack([jax.random.PRNGKey(701)]))
    mgr.save(
        step=1,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(eqx.filter(ens, eqx.is_inexact_array)),
            state=ocp.args.StandardSave(st),
        ),
    )
    mgr.wait_until_finished()

    assert train_module.clear_stale_root_metadata_if_empty(ckpt_dir) is False
    restored, _ = infer_module.load_newest_checkpoint(ckpt_dir, model_replication=False)
    assert isinstance(restored.transformer, DualAxisTransformerStack)
    assert isinstance(restored.dft_stem, MultiResDFTStem)


def test_abi_enforces_88_keys_and_3_pedal_channels():
    """P1-2: OutputSequenceGenerator rejects non-88 key counts or non-3 pedal counts."""
    for backbone in ("dual-axis", "transformer"):
        with pytest.raises(ValueError, match="num_piano_keys"):
            eqx.nn.make_with_state(OutputSequenceGenerator)(
                _small_dual_axis_config("dft", backbone=backbone, num_piano_keys=87),
                jax.random.PRNGKey(710),
            )
        with pytest.raises(ValueError, match="num_pedal_channels"):
            eqx.nn.make_with_state(OutputSequenceGenerator)(
                _small_dual_axis_config("dft", backbone=backbone, num_pedal_channels=2),
                jax.random.PRNGKey(711),
            )


def test_infer_predict_and_stitch_bounded_batching_parity():
    """P1-3: infer.predict_and_stitch chunked batching matches unchunked output exactly."""
    cfg = _small_dual_axis_config("dft-multires")
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(720))
    model = eqx.nn.inference_mode(model)

    # 5 windows: batch_size=2 exercises 2 full chunks + 1 zero-padded partial chunk
    windows = np.random.default_rng(721).normal(size=(5, 2, 200)).astype(np.float32) * 0.1

    orig_stitch = getattr(infer_module, "stitch_output_probs")
    try:
        if not hasattr(infer_module.modelutil, "stitch_probs"):
            infer_module.stitch_output_probs = (
                lambda all_probs, dpf, overlap, valid_frames=None, window_frame_starts=None: np.concatenate(
                    list(all_probs), axis=0
                )[:valid_frames]
            )
        probs_full, stitched_full, dpf_full = infer_module.predict_and_stitch(
            model, state, windows, window_duration=0.2, overlap=0.0, batch_size=5
        )
        probs_chunked, stitched_chunked, dpf_chunked = infer_module.predict_and_stitch(
            model, state, windows, window_duration=0.2, overlap=0.0, batch_size=2
        )
    finally:
        infer_module.stitch_output_probs = orig_stitch

    assert probs_chunked.shape == (5, 10, PACKED_HEAD_DIM)
    assert dpf_chunked == pytest.approx(dpf_full)
    np.testing.assert_allclose(probs_chunked, probs_full, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(stitched_chunked, stitched_full, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError, match="at least one audio window"):
        infer_module.predict_and_stitch(model, state, np.zeros((0, 2, 200), dtype=np.float32), 0.2)
    with pytest.raises(ValueError, match="batch_size"):
        infer_module.predict_and_stitch(model, state, windows, 0.2, batch_size=0)


def test_resume_saved_nondefault_dim_with_only_heads_flag(tmp_path):
    """P2-1: Resuming a (dim=40, heads=5) checkpoint with only `--dual-axis-heads 5` succeeds."""
    cfg = _small_dual_axis_config("dft-multires", dual_axis_dim=40, dual_axis_heads=5, num_dual_axis_layers=1)
    ckpt_dir = tmp_path / "dim40_heads5_ckpt"

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    ens, st = make_ens(jnp.stack([jax.random.PRNGKey(730)]))
    mgr = ocp.CheckpointManager(
        ckpt_dir,
        item_names=("params", "state"),
        metadata=get_model_metadata(cfg),
    )
    mgr.save(
        step=3,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(eqx.filter(ens, eqx.is_inexact_array)),
            state=ocp.args.StandardSave(st),
        ),
    )
    mgr.wait_until_finished()

    # parse_args must NOT reject `--dual-axis-heads 5` against default dim=96 before reading ckpt
    parsed = train_module.parse_args(["--dual-axis-heads", "5"])
    assert parsed.dual_axis_heads == 5
    resolved, step = train_module.resolve_training_model_config(
        ckpt_dir,
        stem=parsed.stem,
        backbone=parsed.backbone,
        dual_axis_dim=parsed.dual_axis_dim,
        dual_axis_heads=parsed.dual_axis_heads,
        num_dual_axis_layers=parsed.dual_axis_layers,
        explicit_args=getattr(parsed, "_explicit_args", set()),
    )
    assert step == 3
    assert resolved["dual_axis_dim"] == 40
    assert resolved["dual_axis_heads"] == 5

    # On an EMPTY dir, passing `--backbone dual-axis --dual-axis-heads 5` (default dim=96) MUST still fail
    empty_dir = tmp_path / "empty_ckpt"
    parsed_fresh = train_module.parse_args(["--backbone", "dual-axis", "--dual-axis-heads", "5"])
    with pytest.raises(ValueError, match="divisible"):
        train_module.resolve_training_model_config(
            empty_dir,
            stem=parsed_fresh.stem,
            backbone=parsed_fresh.backbone,
            dual_axis_dim=parsed_fresh.dual_axis_dim,
            dual_axis_heads=parsed_fresh.dual_axis_heads,
            num_dual_axis_layers=parsed_fresh.dual_axis_layers,
            explicit_args=getattr(parsed_fresh, "_explicit_args", set()),
        )


def test_key_none_safe_construction():
    """P2-2: FreqToKeyProjection and DualAxis modules construct cleanly when key=None."""
    f2k = FreqToKeyProjection(in_channels=8, in_freq_bins=6, out_freq_tokens=88, out_dim=16, key=None)
    x_conv = jnp.zeros((8, 10, 6), dtype=jnp.float32)
    y_f2k = f2k(x_conv)
    assert y_f2k.shape == (10, 88, 16)
    assert jnp.all(jnp.isfinite(y_f2k))

    attn = BatchedSelfAttention(input_size=16, output_size=16, num_heads=2, head_dim=8, key=None)
    ffn = DualAxisFeedForward(hidden_dim=16, intermediate_dim=32, dropout_rate=0.0, key=None)
    layer = DualAxisLayer(hidden_dim=16, num_heads=2, head_dim=8, intermediate_dim=32, dropout_rate=0.0, key=None)
    stack = DualAxisTransformerStack(
        hidden_dim=16, num_layers=2, num_heads=2, head_dim=8, intermediate_dim=32, dropout_rate=0.0, key=None
    )
    rope = precompute_frequencies(8, 32)
    assert jnp.all(jnp.isfinite(attn(y_f2k)))
    assert jnp.all(jnp.isfinite(ffn(y_f2k)))
    assert jnp.all(jnp.isfinite(layer(y_f2k, rope)))
    y_stack = stack(y_f2k, rope)
    assert y_stack.shape == (10, 88, 16)
    assert jnp.all(jnp.isfinite(y_stack))


def test_audio_to_midi_validation_rope_length_at_least_512():
    """P2-3: audio_to_midi.py sizes RoPE dynamically via get_model_rope_length (>= 512)."""
    src = (Path(__file__).resolve().parent.parent / "audio_to_midi.py").read_text(encoding="utf-8")
    assert "get_model_rope_length(audio_to_midi)" in src


def test_key_none_full_dual_axis_model_and_components():
    """R2 P2: key=None works on MultiResDFTStem, DualAxis decoders, and full OutputSequenceGenerator."""
    stem = MultiResDFTStem(
        sample_rate=16000,
        long_n_fft=256,
        short_n_fft=128,
        hop_length=128,
        long_n_bins=32,
        short_n_bins=32,
        backbone_channels=[8, 12],
        out_dim=16,
        fuse_channels=True,
        preserve_freq=True,
        out_freq_tokens=88,
        key=None,
    )
    dec_cond = DualAxisConditionedDecoder(dim=16, key=None)
    x_feat = jnp.zeros((6, 88, 16), dtype=jnp.float32)
    assert jnp.all(jnp.isfinite(dec_cond(x_feat)[1].to_packed()))

    cfg = _small_dual_axis_config(
        "dft-multires",
        sample_rate=16000,
        dft_hop_length=128,
        dft_n_fft=256,
        dft_short_n_fft=128,
    )
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, key=None)
    model = eqx.nn.inference_mode(model)
    assert stem is not None
    assert infer_module.get_model_rope_length(model, window_samples=80000) >= 625
    assert infer_module.get_model_sample_rate(model) == 16000
    # Exercise predict_and_stitch with >512 frames (520 frames at hop=128)
    audio = np.zeros((1, 2, 128 * 520), dtype=np.float32)
    orig_stitch = infer_module.stitch_output_probs
    try:
        if not hasattr(infer_module.modelutil, "stitch_probs"):
            infer_module.stitch_output_probs = (
                lambda all_probs, dpf, overlap, valid_frames=None, window_frame_starts=None: np.concatenate(
                    list(all_probs), axis=0
                )[:valid_frames]
            )
        _, stitched, _ = infer_module.predict_and_stitch(
            model, state, audio, window_duration=520 * 128 / 16000.0, overlap=0.0
        )
    finally:
        infer_module.stitch_output_probs = orig_stitch
    assert stitched.shape == (520, PACKED_HEAD_DIM)
    assert np.all(np.isfinite(stitched))


def test_clear_stale_root_metadata_respects_custom_step_prefix(tmp_path):
    """R2 P2: custom step_prefix checkpoints are never treated as empty by metadata cleanup."""
    ckpt_dir = tmp_path / "prefixed_ckpt"
    opts = ocp.CheckpointManagerOptions(step_prefix="step")
    multires_cfg = {**model_config, "stem": "dft-multires"}
    mgr1 = ocp.CheckpointManager(
        ckpt_dir,
        options=opts,
        item_names=("params",),
        metadata=get_model_metadata(multires_cfg),
    )
    mgr1.save(1, args=ocp.args.Composite(params=ocp.args.StandardSave({"w": jnp.ones((2,))})))
    mgr1.wait_until_finished()

    dft_cfg = {**model_config, "stem": "dft"}
    mgr2 = train_module.create_training_checkpoint_manager(
        ckpt_dir,
        active_config=dft_cfg,
        options=opts,
        item_names=("params",),
        existing_step=None,
    )
    saved_meta = getattr(mgr2.metadata(), "custom_metadata", mgr2.metadata())
    assert saved_meta["model"]["stem"] == "dft-multires"
    assert mgr2.latest_step() == 1
