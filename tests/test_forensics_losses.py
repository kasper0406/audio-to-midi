import sys
import types
from pathlib import Path

if "modelutil" not in sys.modules:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import train as train_module
from labels import (
    FRAME_OFFSET,
    NUM_PEDAL_CHANNELS,
    NUM_PIANO_KEYS,
    OFFSET_OFFSET,
    ONSET_OFFSET,
    PACKED_HEAD_DIM,
    PACKED_TARGET_DIM,
    PEDAL_MASK_INDEX,
    PEDAL_OFFSET,
    VELOCITY_MASK_OFFSET,
    VELOCITY_OFFSET,
)
from losses import (
    DEFAULT_LOSS_OPTIONS,
    DEFAULT_TRAIN_LOSS_OPTIONS,
    LOSS_HEAD_NAMES,
    MAX_LABEL_SMOOTHING_ALPHA,
    MAX_LOSS_OPTION_WEIGHT,
    LossOptions,
    compute_factored_loss_breakdown,
    compute_transcription_loss,
    validate_loss_options,
)
from model import OutputSequenceGenerator, model_config, resolve_config_attention_size
from rope import precompute_frequencies


def _small_model_config(**overrides):
    cfg = dict(model_config)
    cfg.update(
        stem="dft-harmonic",
        backbone="dual-axis",
        sample_rate=1600,
        dft_fmax=800.0,
        dft_hop_length=10,
        dft_n_fft=64,
        dft_short_n_fft=32,
        dft_backbone_channels=[4, 8],
        dual_axis_dim=16,
        dual_axis_heads=2,
        num_dual_axis_layers=1,
        dual_axis_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    cfg.update(overrides)
    return cfg


def _make_random_logits_and_targets(seed: int = 0, batch_shape=(2,), T: int = 16):
    assert T >= 8
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(*batch_shape, T, PACKED_HEAD_DIM)).astype(np.float32)
    targets = np.zeros((*batch_shape, T, PACKED_TARGET_DIM), dtype=np.float32)

    # Populate diverse realistic note events: attacks, ramps, sustains, velocities, pedals
    for idx in np.ndindex(batch_shape):
        # Soft attack (pp) at t=2, key=10, held t=2..6
        targets[idx + (1, ONSET_OFFSET + 10)] = 0.5  # pre-ramp (frame=0, vel=0, vel_mask=0)
        targets[idx + (2, ONSET_OFFSET + 10)] = 1.0
        targets[idx + (3, ONSET_OFFSET + 10)] = 0.5
        targets[idx + (slice(2, 7), FRAME_OFFSET + 10)] = 1.0
        targets[idx + (slice(2, 7), VELOCITY_OFFSET + 10)] = 0.15
        targets[idx + (2, VELOCITY_MASK_OFFSET + 10)] = 1.0
        targets[idx + (6, OFFSET_OFFSET + 10)] = 1.0

        # Loud attack (ff) at t=4, key=40, held t=4..T-2
        end_loud = T - 1
        targets[idx + (4, ONSET_OFFSET + 40)] = 1.0
        targets[idx + (slice(4, end_loud), FRAME_OFFSET + 40)] = 1.0
        targets[idx + (slice(4, end_loud), VELOCITY_OFFSET + 40)] = 0.85
        targets[idx + (4, VELOCITY_MASK_OFFSET + 40)] = 1.0
        targets[idx + (end_loud - 1, OFFSET_OFFSET + 40)] = 1.0

        # Pedal active t=1..T-3 with mask=1 on first T-1 frames
        ped_end = T - 2
        targets[idx + (1, PEDAL_OFFSET + 0)] = 1.0
        targets[idx + (ped_end - 1, PEDAL_OFFSET + 1)] = 1.0
        targets[idx + (slice(1, ped_end), PEDAL_OFFSET + 2)] = 1.0
        targets[idx + (slice(0, T - 1), PEDAL_MASK_INDEX)] = 1.0

    return jnp.asarray(logits), jnp.asarray(targets)


def test_default_loss_options_bit_exact_parity():
    """Default LossOptions() must be 100% bit-exact identical to loss_options=None."""
    for batch_shape in ((), (2,)):
        logits, targets = _make_random_logits_and_targets(seed=7, batch_shape=batch_shape, T=16)
        b_none = compute_factored_loss_breakdown(logits, targets, loss_options=None)
        b_def = compute_factored_loss_breakdown(logits, targets, loss_options=LossOptions())
        b_const = compute_factored_loss_breakdown(
            logits, targets, loss_options=DEFAULT_LOSS_OPTIONS
        )
        for field in ("total", "onset", "offset", "frame", "velocity", "pedal"):
            v_none = np.asarray(getattr(b_none, field))
            v_def = np.asarray(getattr(b_def, field))
            v_const = np.asarray(getattr(b_const, field))
            assert np.array_equal(v_none, v_def)
            assert np.array_equal(v_none, v_const)

        g_none = jax.grad(lambda l: compute_transcription_loss(l, targets, loss_options=None))(
            logits
        )
        g_def = jax.grad(
            lambda l: compute_transcription_loss(l, targets, loss_options=LossOptions())
        )(logits)
        assert np.array_equal(np.asarray(g_none), np.asarray(g_def))


def test_validate_loss_options():
    """validate_loss_options enforces types, finiteness, safe bounds, and sign constraints."""
    assert validate_loss_options(None) == DEFAULT_LOSS_OPTIONS

    normalized = validate_loss_options(
        LossOptions(
            velocity_corr_weight=0,
            held_key_onset_weight=2,
            soft_onset_boost=1,
            pedal_edge_weight=3,
            label_smoothing_alpha=0,
        )
    )
    assert normalized == LossOptions(0.0, 2.0, 1.0, 3.0, 0.0)
    all_fields = (
        "velocity_corr_weight",
        "held_key_onset_weight",
        "soft_onset_boost",
        "pedal_edge_weight",
        "label_smoothing_alpha",
        "active_offset_neg_weight",
    )
    weight_fields = (
        "velocity_corr_weight",
        "held_key_onset_weight",
        "soft_onset_boost",
        "pedal_edge_weight",
        "active_offset_neg_weight",
    )
    assert all(type(getattr(normalized, f)) is float for f in all_fields)

    with pytest.raises(TypeError):
        validate_loss_options({"velocity_corr_weight": 0.02})  # type: ignore[arg-type]

    # Bools rejected on all fields
    for field in all_fields:
        for bad_bool in (True, False, np.bool_(True), jnp.array(True)):
            with pytest.raises(ValueError):
                validate_loss_options(LossOptions(**{field: bad_bool}))

    # NaN, +/-inf, > MAX_LOSS_OPTION_WEIGHT (1e6), float32 overflow, negative values rejected
    for field in weight_fields:
        for bad_val in (
            float("nan"),
            float("inf"),
            float("-inf"),
            MAX_LOSS_OPTION_WEIGHT + 1.0,
            3e38,
            1e39,
            -0.001,
            -1.0,
        ):
            with pytest.raises(ValueError):
                validate_loss_options(LossOptions(**{field: bad_val}))

        # Exact upper bound MAX_LOSS_OPTION_WEIGHT (1e6) is accepted
        ok_max = validate_loss_options(LossOptions(**{field: MAX_LOSS_OPTION_WEIGHT}))
        assert getattr(ok_max, field) == MAX_LOSS_OPTION_WEIGHT

    # Strictly positive (> 0.0 in float32) enforced for held_key_onset_weight, pedal_edge_weight, active_offset_neg_weight
    for field in ("held_key_onset_weight", "pedal_edge_weight", "active_offset_neg_weight"):
        for bad_val in (0.0, 1e-50):
            with pytest.raises(ValueError):
                validate_loss_options(LossOptions(**{field: bad_val}))

    # Zero is allowed for velocity_corr_weight and soft_onset_boost
    zero_ok = validate_loss_options(LossOptions(velocity_corr_weight=0.0, soft_onset_boost=0.0))
    assert zero_ok.velocity_corr_weight == 0.0
    assert zero_ok.soft_onset_boost == 0.0

    # label_smoothing_alpha bounds: [0.0, 0.25]
    for bad_alpha in (float("nan"), float("inf"), float("-inf"), -1e-4, MAX_LABEL_SMOOTHING_ALPHA + 1e-4, 1.0):
        with pytest.raises(ValueError):
            validate_loss_options(LossOptions(label_smoothing_alpha=bad_alpha))
    for ok_alpha in (0.0, 0.005, 0.1, MAX_LABEL_SMOOTHING_ALPHA):
        assert validate_loss_options(LossOptions(label_smoothing_alpha=ok_alpha)).label_smoothing_alpha == ok_alpha


def test_velocity_corr_edge_cases_zero_loss_and_finite_zero_grad():
    """count==0, count==1, and constant target velocity produce exact 0 corr loss & finite 0 grad."""
    T = 12
    rng = np.random.default_rng(11)
    logits = jnp.asarray(rng.normal(size=(T, PACKED_HEAD_DIM)).astype(np.float32))
    opts_corr = LossOptions(velocity_corr_weight=0.5)
    opts_base = LossOptions(velocity_corr_weight=0.0)

    def _corr_only_loss(lg, tgt):
        return (
            compute_factored_loss_breakdown(lg, tgt, loss_options=opts_corr).velocity
            - compute_factored_loss_breakdown(lg, tgt, loss_options=opts_base).velocity
        )

    # 1. count == 0 (pure-distractor empty window)
    tgt_empty = jnp.zeros((T, PACKED_TARGET_DIM), dtype=jnp.float32)
    assert float(_corr_only_loss(logits, tgt_empty)) == 0.0
    g_empty = jax.grad(_corr_only_loss)(logits, tgt_empty)
    assert bool(jnp.all(jnp.isfinite(g_empty)))
    assert bool(jnp.all(g_empty == 0.0))

    # 2. count == 1 (single attack)
    tgt_one = np.zeros((T, PACKED_TARGET_DIM), dtype=np.float32)
    tgt_one[3, FRAME_OFFSET + 20] = 1.0
    tgt_one[3, VELOCITY_OFFSET + 20] = 0.7
    tgt_one[3, VELOCITY_MASK_OFFSET + 20] = 1.0
    tgt_one = jnp.asarray(tgt_one)
    assert float(_corr_only_loss(logits, tgt_one)) == 0.0
    g_one = jax.grad(_corr_only_loss)(logits, tgt_one)
    assert bool(jnp.all(jnp.isfinite(g_one)))
    assert bool(jnp.all(g_one == 0.0))

    # 3. constant target velocity (var_t == 0)
    tgt_const = np.zeros((T, PACKED_TARGET_DIM), dtype=np.float32)
    for t, k in ((2, 10), (5, 25), (8, 40)):
        tgt_const[t, FRAME_OFFSET + k] = 1.0
        tgt_const[t, VELOCITY_OFFSET + k] = 0.6
        tgt_const[t, VELOCITY_MASK_OFFSET + k] = 1.0
    tgt_const = jnp.asarray(tgt_const)
    assert float(_corr_only_loss(logits, tgt_const)) == 0.0
    g_const = jax.grad(_corr_only_loss)(logits, tgt_const)
    assert bool(jnp.all(jnp.isfinite(g_const)))
    assert bool(jnp.all(g_const == 0.0))


def test_velocity_corr_constant_prediction_has_finite_directed_grad():
    """When vel_pred is constant (var_p == 0), gradient must be finite and push loud up, soft down."""
    T = 10
    logits = jnp.zeros((T, PACKED_HEAD_DIM), dtype=jnp.float32)  # sigmoid(0) = 0.5 everywhere
    targets = np.zeros((T, PACKED_TARGET_DIM), dtype=np.float32)
    # Two attacks: soft (0.2) at (2, 10), loud (0.8) at (6, 30)
    targets[2, FRAME_OFFSET + 10] = 1.0
    targets[2, VELOCITY_OFFSET + 10] = 0.2
    targets[2, VELOCITY_MASK_OFFSET + 10] = 1.0
    targets[6, FRAME_OFFSET + 30] = 1.0
    targets[6, VELOCITY_OFFSET + 30] = 0.8
    targets[6, VELOCITY_MASK_OFFSET + 30] = 1.0
    targets_j = jnp.asarray(targets)

    opts_corr = LossOptions(velocity_corr_weight=0.2)
    opts_base = LossOptions(velocity_corr_weight=0.0)

    def _corr_only(lg):
        return (
            compute_factored_loss_breakdown(lg, targets_j, loss_options=opts_corr).velocity
            - compute_factored_loss_breakdown(lg, targets_j, loss_options=opts_base).velocity
        )

    loss_val = float(_corr_only(logits))
    assert np.isfinite(loss_val) and loss_val == pytest.approx(0.2, abs=1e-6)  # corr == 0 -> 1 - 0 = 1

    grad = jax.grad(_corr_only)(logits)
    assert bool(jnp.all(jnp.isfinite(grad)))

    g_soft = float(grad[2, VELOCITY_OFFSET + 10])
    g_loud = float(grad[6, VELOCITY_OFFSET + 30])
    # Gradient descent subtracts grad: soft note must have grad > 0 (push down), loud must have grad < 0 (push up)
    assert g_soft > 0.0
    assert g_loud < 0.0
    assert g_soft == pytest.approx(-g_loud, rel=1e-5)

    # Unmasked positions receive exact 0 gradient
    assert float(grad[4, VELOCITY_OFFSET + 10]) == 0.0


def test_velocity_corr_prefers_affine_order_preserving_over_inverted():
    """Correlation loss is strictly lower when relative ordering is preserved even under affine shift/scale."""
    T = 12
    targets = np.zeros((T, PACKED_TARGET_DIM), dtype=np.float32)
    vel_targets = [0.15, 0.35, 0.55, 0.85]
    positions = [(1, 10), (3, 20), (6, 30), (9, 40)]
    for (t, k), v in zip(positions, vel_targets):
        targets[t, FRAME_OFFSET + k] = 1.0
        targets[t, VELOCITY_OFFSET + k] = v
        targets[t, VELOCITY_MASK_OFFSET + k] = 1.0
    targets_j = jnp.asarray(targets)

    def _prob_to_logit(p: float) -> float:
        return float(np.log(p / (1.0 - p)))

    # Affine shift + compression: p_pos = 0.4 * v + 0.35 (all in [0.41, 0.69], shifted & compressed)
    # Inverted ordering with identical variance: p_neg = -0.4 * v + 0.75 (all in [0.41, 0.69])
    logits_pos = np.zeros((T, PACKED_HEAD_DIM), dtype=np.float32)
    logits_neg = np.zeros((T, PACKED_HEAD_DIM), dtype=np.float32)
    for (t, k), v in zip(positions, vel_targets):
        logits_pos[t, VELOCITY_OFFSET + k] = _prob_to_logit(0.4 * v + 0.35)
        logits_neg[t, VELOCITY_OFFSET + k] = _prob_to_logit(-0.4 * v + 0.75)

    opts_corr = LossOptions(velocity_corr_weight=1.0)
    opts_base = LossOptions(velocity_corr_weight=0.0)

    corr_pos = float(
        compute_factored_loss_breakdown(jnp.asarray(logits_pos), targets_j, loss_options=opts_corr).velocity
        - compute_factored_loss_breakdown(jnp.asarray(logits_pos), targets_j, loss_options=opts_base).velocity
    )
    corr_neg = float(
        compute_factored_loss_breakdown(jnp.asarray(logits_neg), targets_j, loss_options=opts_corr).velocity
        - compute_factored_loss_breakdown(jnp.asarray(logits_neg), targets_j, loss_options=opts_base).velocity
    )
    assert corr_pos < 1.0
    assert corr_neg > 1.0
    assert corr_pos < corr_neg


def test_velocity_corr_exact_zero_bias_at_exact_and_affine_predictions():
    """Exact Pearson corr has 0 loss & 0 grad when vel_pred == tgt_velocity (even [0.47, 0.53]) or a*t+b (a>0)."""
    def _prob_to_logit(p: float) -> float:
        return float(np.log(p / (1.0 - p)))

    opts_corr = LossOptions(velocity_corr_weight=1.0)
    opts_base = LossOptions(velocity_corr_weight=0.0)

    # Case 1: Small-spread exact match [0.47, 0.53] (var_t = 9e-4 >= 4e-4)
    T = 8
    targets_small = np.zeros((T, PACKED_TARGET_DIM), dtype=np.float32)
    logits_small = np.zeros((T, PACKED_HEAD_DIM), dtype=np.float32)
    for (t, k), v in (((2, 10), 0.47), ((5, 20), 0.53)):
        targets_small[t, FRAME_OFFSET + k] = 1.0
        targets_small[t, VELOCITY_OFFSET + k] = v
        targets_small[t, VELOCITY_MASK_OFFSET + k] = 1.0
        logits_small[t, VELOCITY_OFFSET + k] = _prob_to_logit(v)

    tgt_small_j = jnp.asarray(targets_small)
    lg_small_j = jnp.asarray(logits_small)

    def _corr_small(lg):
        return (
            compute_factored_loss_breakdown(lg, tgt_small_j, loss_options=opts_corr).velocity
            - compute_factored_loss_breakdown(lg, tgt_small_j, loss_options=opts_base).velocity
        )

    assert float(_corr_small(lg_small_j)) == pytest.approx(0.0, abs=1e-6)
    g_small = jax.grad(_corr_small)(lg_small_j)
    assert bool(jnp.all(jnp.isfinite(g_small)))
    assert bool(jnp.allclose(g_small, 0.0, atol=1e-6))

    # Case 2: Positive affine shift & compression p = 0.4 * t + 0.35
    targets_aff = np.zeros((T, PACKED_TARGET_DIM), dtype=np.float32)
    logits_aff = np.zeros((T, PACKED_HEAD_DIM), dtype=np.float32)
    for (t, k), v in (((1, 5), 0.15), ((3, 15), 0.35), ((5, 25), 0.55), ((7, 35), 0.85)):
        targets_aff[t, FRAME_OFFSET + k] = 1.0
        targets_aff[t, VELOCITY_OFFSET + k] = v
        targets_aff[t, VELOCITY_MASK_OFFSET + k] = 1.0
        logits_aff[t, VELOCITY_OFFSET + k] = _prob_to_logit(0.4 * v + 0.35)

    tgt_aff_j = jnp.asarray(targets_aff)
    lg_aff_j = jnp.asarray(logits_aff)

    def _corr_aff(lg):
        return (
            compute_factored_loss_breakdown(lg, tgt_aff_j, loss_options=opts_corr).velocity
            - compute_factored_loss_breakdown(lg, tgt_aff_j, loss_options=opts_base).velocity
        )

    assert float(_corr_aff(lg_aff_j)) == pytest.approx(0.0, abs=1e-6)
    g_aff = jax.grad(_corr_aff)(lg_aff_j)
    assert bool(jnp.all(jnp.isfinite(g_aff)))
    assert bool(jnp.allclose(g_aff, 0.0, atol=1e-6))


def test_velocity_corr_batched_vs_unbatched_parity():
    """Batched (B, T, 88) correlation term matches mean of unbatched (T, 88) windows on ALL batches."""
    logits_b, targets_b = _make_random_logits_and_targets(seed=42, batch_shape=(4,), T=16)
    # Mixed 4-window batch: 1 valid + 2 empty distractor + 1 constant-velocity window
    targets_np = np.array(targets_b)
    targets_np[1] = 0.0
    targets_np[2] = 0.0
    targets_np[3] = 0.0
    for t, k in ((2, 10), (5, 25)):
        targets_np[3, t, FRAME_OFFSET + k] = 1.0
        targets_np[3, t, VELOCITY_OFFSET + k] = 0.6
        targets_np[3, t, VELOCITY_MASK_OFFSET + k] = 1.0
    targets_mixed = jnp.asarray(targets_np)

    opts_corr = LossOptions(velocity_corr_weight=0.25)
    opts_base = LossOptions(velocity_corr_weight=0.0)

    def _corr_term(lg, tgt):
        return float(
            compute_factored_loss_breakdown(lg, tgt, loss_options=opts_corr).velocity
            - compute_factored_loss_breakdown(lg, tgt, loss_options=opts_base).velocity
        )

    # All-valid batch
    batched_valid = _corr_term(logits_b[:2], targets_b[:2])
    unbatched_valid = [_corr_term(logits_b[i], targets_b[i]) for i in range(2)]
    assert batched_valid == pytest.approx(np.mean(unbatched_valid), rel=1e-5, abs=1e-6)

    # Mixed batch (1 valid + 3 invalid): mean(per_win_loss) matches mean(unbatched) identically
    batched_mixed = _corr_term(logits_b, targets_mixed)
    unbatched_mixed = [_corr_term(logits_b[i], targets_mixed[i]) for i in range(4)]
    assert unbatched_mixed[1] == 0.0
    assert unbatched_mixed[2] == 0.0
    assert unbatched_mixed[3] == 0.0
    assert batched_mixed == pytest.approx(np.mean(unbatched_mixed), rel=1e-5, abs=1e-6)


def test_velocity_corr_direct_batched_matches_make_loss_fn_on_mixed_batch():
    """Direct batched compute_factored_loss_breakdown matches train.make_loss_fn vmap on a 4-window mixed batch."""
    cfg = _small_model_config()
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(12))
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 64)

    rng = np.random.default_rng(77)
    audio_np = rng.normal(size=(4, 2, 100)).astype(np.float32)
    model_fwd = train_module.change_fp_precision(model, dtype=train_module.FORWARD_DTYPE)
    (batched_logits, _), _ = jax.vmap(
        model_fwd, in_axes=(0, None, None, 0, None), out_axes=(0, None), axis_name="batch"
    )(
        jnp.asarray(audio_np, dtype=jnp.float32),
        state,
        rope,
        jax.random.split(jax.random.PRNGKey(5), 4),
        True,
    )
    batched_logits = jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), batched_logits)
    T = int(batched_logits.onset.shape[1])

    _, targets_b = _make_random_logits_and_targets(seed=88, batch_shape=(4,), T=T)
    targets_np = np.array(targets_b)
    # Ensure window 0 has >= 3 velocity targets (2 points can have trivial Pearson r == +1.0)
    targets_np[0, 3, FRAME_OFFSET + 60] = 1.0
    targets_np[0, 3, VELOCITY_OFFSET + 60] = 0.50
    targets_np[0, 3, VELOCITY_MASK_OFFSET + 60] = 1.0
    # 1 valid window + 2 empty distractor windows + 1 constant-velocity window
    targets_np[1] = 0.0
    targets_np[2] = 0.0
    targets_np[3] = 0.0
    for t, k in ((2, 10), (5, 25)):
        targets_np[3, t, FRAME_OFFSET + k] = 1.0
        targets_np[3, t, VELOCITY_OFFSET + k] = 0.55
        targets_np[3, t, VELOCITY_MASK_OFFSET + k] = 1.0
    targets_mixed = jnp.asarray(targets_np)

    opts_corr = LossOptions(velocity_corr_weight=0.5)
    opts_base = LossOptions(velocity_corr_weight=0.0)

    direct_corr = float(
        compute_factored_loss_breakdown(batched_logits, targets_mixed, loss_options=opts_corr).velocity
        - compute_factored_loss_breakdown(batched_logits, targets_mixed, loss_options=opts_base).velocity
    )

    def _clone_tree(tree):
        return jax.tree_util.tree_map(
            lambda x: jnp.array(x, copy=True) if eqx.is_array(x) else x, tree
        )

    fn_corr = train_module.make_loss_fn(loss_options=opts_corr)
    fn_base = train_module.make_loss_fn(loss_options=opts_base)
    (_, (_, heads_corr)), _ = fn_corr(
        model,
        _clone_tree(state),
        jnp.asarray(audio_np),
        _clone_tree(rope),
        jnp.asarray(targets_np),
        jax.random.PRNGKey(5),
    )
    (_, (_, heads_base)), _ = fn_base(
        model,
        _clone_tree(state),
        jnp.asarray(audio_np),
        _clone_tree(rope),
        jnp.asarray(targets_np),
        jax.random.PRNGKey(5),
    )
    vmap_corr = float(heads_corr["velocity"]) - float(heads_base["velocity"])

    assert direct_corr > 0.0
    assert direct_corr == pytest.approx(vmap_corr, rel=2e-3, abs=1e-4)


def test_held_key_onset_weight_selective_masking():
    """held_key_onset_weight scales ONLY (tgt_frame > 0.5) & (tgt_onset <= 0.05) & (tgt_velocity_mask <= 0.5)."""
    T = 10
    rng = np.random.default_rng(19)
    logits = jnp.asarray(rng.normal(size=(T, PACKED_HEAD_DIM)).astype(np.float32))
    targets = np.zeros((T, PACKED_TARGET_DIM), dtype=np.float32)

    # (A) Held sustain negative: frame=1, onset=0.0, velocity_mask=0 -> MUST scale by 2.5
    targets[5, FRAME_OFFSET + 10] = 1.0
    targets[5, ONSET_OFFSET + 10] = 0.0
    targets[5, VELOCITY_MASK_OFFSET + 10] = 0.0

    # (B) Silent negative: frame=0, onset=0.0, velocity_mask=0 -> MUST stay 1.0
    # (already 0 at (2, 15))

    # (C) True attack positive: frame=1, onset=1.0, velocity_mask=1 -> MUST stay 1.0
    targets[3, FRAME_OFFSET + 10] = 1.0
    targets[3, ONSET_OFFSET + 10] = 1.0
    targets[3, VELOCITY_MASK_OFFSET + 10] = 1.0

    # (D) Onset ramp / re-attack window: frame=1, onset=0.3 (>0.05), velocity_mask=0 -> MUST stay 1.0
    targets[4, FRAME_OFFSET + 10] = 1.0
    targets[4, ONSET_OFFSET + 10] = 0.3
    targets[4, VELOCITY_MASK_OFFSET + 10] = 0.0

    # (E) Attack-masked frame with low onset: frame=1, onset=0.0, velocity_mask=1 -> MUST stay 1.0
    targets[7, FRAME_OFFSET + 20] = 1.0
    targets[7, ONSET_OFFSET + 20] = 0.0
    targets[7, VELOCITY_MASK_OFFSET + 20] = 1.0

    targets_j = jnp.asarray(targets)
    w = 2.5

    g_base = jax.grad(lambda l: compute_factored_loss_breakdown(l, targets_j).onset)(logits)
    g_held = jax.grad(
        lambda l: compute_factored_loss_breakdown(
            l, targets_j, loss_options=LossOptions(held_key_onset_weight=w)
        ).onset
    )(logits)

    assert float(g_held[5, ONSET_OFFSET + 10]) == pytest.approx(w * float(g_base[5, ONSET_OFFSET + 10]), rel=1e-5)
    assert float(g_held[2, ONSET_OFFSET + 15]) == pytest.approx(float(g_base[2, ONSET_OFFSET + 15]), rel=1e-6)
    assert float(g_held[3, ONSET_OFFSET + 10]) == pytest.approx(float(g_base[3, ONSET_OFFSET + 10]), rel=1e-6)
    assert float(g_held[4, ONSET_OFFSET + 10]) == pytest.approx(float(g_base[4, ONSET_OFFSET + 10]), rel=1e-6)
    assert float(g_held[7, ONSET_OFFSET + 20]) == pytest.approx(float(g_base[7, ONSET_OFFSET + 20]), rel=1e-6)

    # P2-3: Tiny positive weight (1e-8) must NOT be cancelled to 0.0 in float32 via (1 + (w - 1))
    tiny_w = 1e-8
    g_tiny = jax.grad(
        lambda l: compute_factored_loss_breakdown(
            l, targets_j, loss_options=LossOptions(held_key_onset_weight=tiny_w)
        ).onset
    )(logits)
    assert float(g_tiny[5, ONSET_OFFSET + 10]) != 0.0
    assert float(g_tiny[5, ONSET_OFFSET + 10]) == pytest.approx(
        tiny_w * float(g_base[5, ONSET_OFFSET + 10]), rel=1e-5
    )


def test_held_key_onset_weight_label_smoothing_and_bf16_safety():
    """held_key_onset_weight works under label_smoothing_alpha=0.10 AND bfloat16 targets smoothed to 0.05."""
    T = 10
    rng = np.random.default_rng(47)
    logits = jnp.asarray((-1.0 + 0.3 * rng.normal(size=(T, PACKED_HEAD_DIM))).astype(np.float32))

    # Case 1: label_smoothing_alpha = 0.10 (zeros smoothed to 0.10, ones smoothed to 0.90)
    alpha = 0.10
    targets_ls = np.zeros((T, PACKED_TARGET_DIM), dtype=np.float32)
    targets_ls[:, ONSET_OFFSET : ONSET_OFFSET + NUM_PIANO_KEYS] = alpha
    targets_ls[:, FRAME_OFFSET : FRAME_OFFSET + NUM_PIANO_KEYS] = alpha
    # Held sustain negative: frame=0.90, onset=0.10, vel_mask=0 -> MUST get 2.5x
    targets_ls[5, FRAME_OFFSET + 10] = 1.0 - alpha
    targets_ls[5, ONSET_OFFSET + 10] = alpha
    # True attack: frame=0.90, onset=0.90, vel_mask=1 -> MUST stay 1.0x
    targets_ls[3, FRAME_OFFSET + 10] = 1.0 - alpha
    targets_ls[3, ONSET_OFFSET + 10] = 1.0 - alpha
    targets_ls[3, VELOCITY_MASK_OFFSET + 10] = 1.0
    # Mid-ramp during held key: frame=0.90, onset=0.40, vel_mask=0 -> MUST stay 1.0x
    targets_ls[4, FRAME_OFFSET + 10] = 1.0 - alpha
    targets_ls[4, ONSET_OFFSET + 10] = 0.40

    tgt_ls_j = jnp.asarray(targets_ls)
    w = 2.5
    g_base_ls = jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_ls_j).onset)(logits)
    g_held_ls = jax.grad(
        lambda l: compute_factored_loss_breakdown(
            l,
            tgt_ls_j,
            loss_options=LossOptions(held_key_onset_weight=w, label_smoothing_alpha=alpha),
        ).onset
    )(logits)
    assert float(g_held_ls[5, ONSET_OFFSET + 10]) == pytest.approx(
        w * float(g_base_ls[5, ONSET_OFFSET + 10]), rel=1e-5
    )
    assert float(g_held_ls[2, ONSET_OFFSET + 15]) == pytest.approx(
        float(g_base_ls[2, ONSET_OFFSET + 15]), rel=1e-6
    )
    assert float(g_held_ls[3, ONSET_OFFSET + 10]) == pytest.approx(
        float(g_base_ls[3, ONSET_OFFSET + 10]), rel=1e-6
    )
    assert float(g_held_ls[4, ONSET_OFFSET + 10]) == pytest.approx(
        float(g_base_ls[4, ONSET_OFFSET + 10]), rel=1e-6
    )

    # Case 2: bfloat16 targets smoothed to 0.05 (rounds up to ~0.0500488 in bf16 -> fp32)
    targets_bf = np.zeros((T, PACKED_TARGET_DIM), dtype=np.float32)
    targets_bf[:, ONSET_OFFSET : ONSET_OFFSET + NUM_PIANO_KEYS] = 0.05
    targets_bf[5, FRAME_OFFSET + 10] = 1.0
    targets_bf[3, FRAME_OFFSET + 10] = 1.0
    targets_bf[3, ONSET_OFFSET + 10] = 1.0
    targets_bf[3, VELOCITY_MASK_OFFSET + 10] = 1.0
    tgt_bf_j = jnp.asarray(targets_bf, dtype=jnp.bfloat16)
    assert float(tgt_bf_j[5, ONSET_OFFSET + 10].astype(jnp.float32)) > 0.05

    g_base_bf = jax.grad(lambda l: compute_factored_loss_breakdown(l, tgt_bf_j).onset)(logits)
    g_held_bf = jax.grad(
        lambda l: compute_factored_loss_breakdown(
            l, tgt_bf_j, loss_options=LossOptions(held_key_onset_weight=w)
        ).onset
    )(logits)
    assert float(g_held_bf[5, ONSET_OFFSET + 10]) == pytest.approx(
        w * float(g_base_bf[5, ONSET_OFFSET + 10]), rel=1e-5
    )
    assert float(g_held_bf[3, ONSET_OFFSET + 10]) == pytest.approx(
        float(g_base_bf[3, ONSET_OFFSET + 10]), rel=1e-6
    )


def test_soft_onset_boost_selective_masking():
    """soft_onset_boost boosts pp attacks (vel < 0.5), ignores ff (vel >= 0.5) & pre-ramp silence."""
    T = 10
    rng = np.random.default_rng(23)
    # Keep logits cleanly negative (typical under low onset prior) so sigmoid(logit) != target
    logits = jnp.asarray((-1.0 + 0.3 * rng.normal(size=(T, PACKED_HEAD_DIM))).astype(np.float32))
    targets = np.zeros((T, PACKED_TARGET_DIM), dtype=np.float32)

    # (A) pp attack: vel=0.1 -> softness = (0.5 - 0.1)/0.5 = 0.8 -> weight = 1 + 0.8*boost
    targets[2, FRAME_OFFSET + 10] = 1.0
    targets[2, ONSET_OFFSET + 10] = 1.0
    targets[2, VELOCITY_OFFSET + 10] = 0.1
    targets[2, VELOCITY_MASK_OFFSET + 10] = 1.0

    # (B) mp attack: vel=0.25 -> softness = 0.5 -> weight = 1 + 0.5*boost
    targets[4, FRAME_OFFSET + 20] = 1.0
    targets[4, ONSET_OFFSET + 20] = 0.8
    targets[4, VELOCITY_OFFSET + 20] = 0.25
    targets[4, VELOCITY_MASK_OFFSET + 20] = 1.0

    # (C) ff attack: vel=0.75 (>= 0.5) -> softness = 0.0 -> weight = 1.0
    targets[6, FRAME_OFFSET + 30] = 1.0
    targets[6, ONSET_OFFSET + 30] = 1.0
    targets[6, VELOCITY_OFFSET + 30] = 0.75
    targets[6, VELOCITY_MASK_OFFSET + 30] = 1.0

    # (D) Pre-ramp silence frame: vel=0.0, frame=0.0, velocity_mask=0.0, onset=0.6 -> MUST NOT boost!
    targets[1, FRAME_OFFSET + 10] = 0.0
    targets[1, ONSET_OFFSET + 10] = 0.6
    targets[1, VELOCITY_OFFSET + 10] = 0.0
    targets[1, VELOCITY_MASK_OFFSET + 10] = 0.0

    # (E) Post-ramp frame: vel=0.1, frame=1.0, velocity_mask=0.0, onset=0.6 -> MUST NOT boost when velocity_mask present
    targets[3, FRAME_OFFSET + 10] = 1.0
    targets[3, ONSET_OFFSET + 10] = 0.6
    targets[3, VELOCITY_OFFSET + 10] = 0.1
    targets[3, VELOCITY_MASK_OFFSET + 10] = 0.0

    targets_j = jnp.asarray(targets)
    boost = 1.5

    g_base = jax.grad(lambda l: compute_factored_loss_breakdown(l, targets_j).onset)(logits)
    g_soft = jax.grad(
        lambda l: compute_factored_loss_breakdown(
            l, targets_j, loss_options=LossOptions(soft_onset_boost=boost)
        ).onset
    )(logits)

    assert float(g_soft[2, ONSET_OFFSET + 10]) == pytest.approx(
        (1.0 + 0.8 * boost) * float(g_base[2, ONSET_OFFSET + 10]), rel=1e-5
    )
    assert float(g_soft[4, ONSET_OFFSET + 20]) == pytest.approx(
        (1.0 + 0.5 * boost) * float(g_base[4, ONSET_OFFSET + 20]), rel=1e-5
    )
    assert float(g_soft[6, ONSET_OFFSET + 30]) == pytest.approx(
        float(g_base[6, ONSET_OFFSET + 30]), rel=1e-6
    )
    assert float(g_soft[1, ONSET_OFFSET + 10]) == pytest.approx(
        float(g_base[1, ONSET_OFFSET + 10]), rel=1e-6
    )
    assert float(g_soft[3, ONSET_OFFSET + 10]) == pytest.approx(
        float(g_base[3, ONSET_OFFSET + 10]), rel=1e-6
    )


def test_pedal_edge_weight_channels_and_mask():
    """pedal_edge_weight scales only channels 0 & 1, leaves channel 2 unchanged, respects pedal_mask."""
    T = 10
    rng = np.random.default_rng(31)
    logits = jnp.asarray(rng.normal(size=(T, PACKED_HEAD_DIM)).astype(np.float32))
    targets = np.zeros((T, PACKED_TARGET_DIM), dtype=np.float32)

    # First 5 frames annotated (pedal_mask=1), last 5 unannotated (pedal_mask=0)
    targets[:5, PEDAL_MASK_INDEX] = 1.0
    targets[1, PEDAL_OFFSET + 0] = 1.0
    targets[4, PEDAL_OFFSET + 1] = 1.0
    targets[1:5, PEDAL_OFFSET + 2] = 1.0
    # Put non-zero pedal targets in unannotated region to verify mask zeros them out
    targets[7, PEDAL_OFFSET + 0] = 1.0
    targets[8, PEDAL_OFFSET + 1] = 1.0
    targets[7:9, PEDAL_OFFSET + 2] = 1.0
    targets_j = jnp.asarray(targets)

    w = 2.0
    g_base = jax.grad(lambda l: compute_factored_loss_breakdown(l, targets_j).pedal)(logits)
    g_edge = jax.grad(
        lambda l: compute_factored_loss_breakdown(
            l, targets_j, loss_options=LossOptions(pedal_edge_weight=w)
        ).pedal
    )(logits)

    pedal_base = g_base[:, PEDAL_OFFSET : PEDAL_OFFSET + NUM_PEDAL_CHANNELS]
    pedal_edge = g_edge[:, PEDAL_OFFSET : PEDAL_OFFSET + NUM_PEDAL_CHANNELS]

    # Annotated frames: ch 0 & 1 scaled by w, ch 2 unchanged
    assert jnp.allclose(pedal_edge[:5, 0], w * pedal_base[:5, 0], rtol=1e-5, atol=1e-7)
    assert jnp.allclose(pedal_edge[:5, 1], w * pedal_base[:5, 1], rtol=1e-5, atol=1e-7)
    assert jnp.allclose(pedal_edge[:5, 2], pedal_base[:5, 2], rtol=1e-6, atol=1e-7)

    # Unannotated frames: exact zero gradient on all channels
    assert bool(jnp.all(pedal_edge[5:, :] == 0.0))

    # Fully unannotated window: zero loss and zero gradient
    targets_unann = targets_j.at[:, PEDAL_MASK_INDEX].set(0.0)
    b_unann = compute_factored_loss_breakdown(
        logits, targets_unann, loss_options=LossOptions(pedal_edge_weight=w)
    )
    assert float(b_unann.pedal) == 0.0
    g_unann = jax.grad(
        lambda l: compute_factored_loss_breakdown(
            l, targets_unann, loss_options=LossOptions(pedal_edge_weight=w)
        ).pedal
    )(logits)
    assert bool(jnp.all(g_unann == 0.0))

    # P2-3: Mask-before-weight prevents NaN even when unannotated frames have extreme logits & max edge weight
    extreme_logits = logits.at[5:, PEDAL_OFFSET : PEDAL_OFFSET + NUM_PEDAL_CHANNELS].set(1e35)
    b_extreme = compute_factored_loss_breakdown(
        extreme_logits,
        targets_j,
        loss_options=LossOptions(pedal_edge_weight=MAX_LOSS_OPTION_WEIGHT),
    )
    assert np.isfinite(float(b_extreme.pedal))
    g_extreme = jax.grad(
        lambda l: compute_factored_loss_breakdown(
            l, targets_j, loss_options=LossOptions(pedal_edge_weight=MAX_LOSS_OPTION_WEIGHT)
        ).pedal
    )(extreme_logits)
    assert bool(jnp.all(jnp.isfinite(g_extreme)))
    assert bool(jnp.all(g_extreme[5:, PEDAL_OFFSET : PEDAL_OFFSET + NUM_PEDAL_CHANNELS] == 0.0))


def test_train_cli_parsing_and_make_loss_fn_smoke():
    """train.py CLI flags parse/validate cleanly and make_loss_fn produces finite grads & exact total invariant."""
    default_args = train_module.parse_args([])
    assert default_args.velocity_corr_weight == DEFAULT_TRAIN_LOSS_OPTIONS.velocity_corr_weight
    assert default_args.held_key_onset_weight == DEFAULT_TRAIN_LOSS_OPTIONS.held_key_onset_weight
    assert default_args.soft_onset_boost == DEFAULT_TRAIN_LOSS_OPTIONS.soft_onset_boost
    assert default_args.active_offset_neg_weight == DEFAULT_TRAIN_LOSS_OPTIONS.active_offset_neg_weight
    assert default_args.pedal_edge_weight == DEFAULT_TRAIN_LOSS_OPTIONS.pedal_edge_weight
    assert default_args.stem_mono is False

    custom_args = train_module.parse_args([
        "--velocity-corr-weight", "0.02",
        "--held-key-onset-weight", "2.5",
        "--soft-onset-boost", "1.0",
        "--active-offset-neg-weight", "2.0",
        "--pedal-edge-weight", "2.5",
        "--stem-mono",
    ])
    assert custom_args.velocity_corr_weight == pytest.approx(0.02)
    assert custom_args.held_key_onset_weight == pytest.approx(2.5)
    assert custom_args.soft_onset_boost == pytest.approx(1.0)
    assert custom_args.active_offset_neg_weight == pytest.approx(2.0)
    assert custom_args.pedal_edge_weight == pytest.approx(2.5)
    assert custom_args.stem_mono is True

    for bad_argv in (
        ["--velocity-corr-weight", "-0.01"],
        ["--velocity-corr-weight", "1e7"],
        ["--held-key-onset-weight", "0.0"],
        ["--held-key-onset-weight", "-1.0"],
        ["--held-key-onset-weight", "3e38"],
        ["--soft-onset-boost", "nan"],
        ["--soft-onset-boost", "2e6"],
        ["--active-offset-neg-weight", "0.0"],
        ["--active-offset-neg-weight", "-1.0"],
        ["--active-offset-neg-weight", "inf"],
        ["--pedal-edge-weight", "0.0"],
        ["--pedal-edge-weight", "inf"],
        ["--pedal-edge-weight", "3e38"],
    ):
        with pytest.raises(SystemExit):
            train_module.parse_args(bad_argv)

    # make_loss_fn smoke test with all 4 options + custom head weights
    cfg = _small_model_config()
    model, state = eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, jax.random.PRNGKey(0))
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 64)

    audio = jnp.zeros((2, 2, 100), dtype=jnp.float32)
    (sample_logits, _), _ = jax.vmap(model, in_axes=(0, None, None), out_axes=(0, None), axis_name="batch")(
        audio, state, rope
    )
    T = int(sample_logits.onset.shape[1])
    _, targets = _make_random_logits_and_targets(seed=99, batch_shape=(2,), T=T)

    weights = {"onset": 1.5, "offset": 0.8, "frame": 1.2, "velocity": 2.0, "pedal": 0.5}
    opts = LossOptions(
        velocity_corr_weight=0.02,
        held_key_onset_weight=2.5,
        soft_onset_boost=1.0,
        pedal_edge_weight=2.0,
    )
    loss_fn = train_module.make_loss_fn(weights, loss_options=opts)
    (total, (_new_state, head_losses)), grads = loss_fn(
        model, state, audio, rope, targets, jax.random.PRNGKey(1)
    )

    assert np.isfinite(float(total))
    expected_total = sum(weights[h] * float(head_losses[h]) for h in LOSS_HEAD_NAMES)
    assert float(total) == pytest.approx(expected_total, rel=1e-5, abs=1e-6)
    grad_leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_inexact_array))
    assert len(grad_leaves) > 0
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grad_leaves)


def test_compute_testset_loss_threads_loss_options(monkeypatch):
    """compute_testset_loss applies loss_options consistently with compute_transcription_loss."""
    cfg = _small_model_config()
    model_ens, state_ens = eqx.filter_vmap(
        lambda k: eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)
    )(jnp.stack([jax.random.PRNGKey(3)]))
    rope = precompute_frequencies(resolve_config_attention_size(cfg), 64)

    audio_single = np.zeros((1, 2, 100), dtype=np.float32)
    # Infer frame count T
    (sample_logits, _), _ = jax.vmap(
        jax.tree_util.tree_map(lambda x: x[0] if eqx.is_array(x) else x, model_ens),
        in_axes=(0, None, None),
        out_axes=(0, None),
        axis_name="batch",
    )(jnp.asarray(audio_single), jax.tree_util.tree_map(lambda x: x[0] if eqx.is_array(x) else x, state_ens), rope)
    T = int(sample_logits.onset.shape[1])
    _, targets_b = _make_random_logits_and_targets(seed=55, batch_shape=(1,), T=T)
    targets_np = np.asarray(targets_b)

    monkeypatch.setattr(
        train_module,
        "load_test_set",
        lambda *args, **kwargs: [("dummy", audio_single, targets_np)],
    )

    opts = LossOptions(
        velocity_corr_weight=0.1,
        held_key_onset_weight=3.0,
        soft_onset_boost=1.5,
        pedal_edge_weight=2.5,
    )
    res_base = train_module.compute_testset_loss(
        model_ens, state_ens, rope, Path("/fake"), T, jax.random.PRNGKey(0), sharding=None
    )
    res_opts = train_module.compute_testset_loss(
        model_ens,
        state_ens,
        rope,
        Path("/fake"),
        T,
        jax.random.PRNGKey(0),
        sharding=None,
        loss_options=opts,
    )
    assert np.isfinite(float(res_base["loss"][0]))
    assert np.isfinite(float(res_opts["loss"][0]))
    assert float(res_opts["loss"][0]) != pytest.approx(float(res_base["loss"][0]), abs=1e-6)


def test_active_offset_neg_weight_mask_geometry_and_guards():
    """active_offset_neg_weight scales ONLY interior sustained frames (frame>0.5, offset<=thresh)
    excluding +/-2 frames around every offset>0.5 and +2 frames after every onset>0.5/vel_mask>0.5."""
    T = 20
    rng = np.random.default_rng(101)
    logits = jnp.asarray(rng.normal(size=(T, PACKED_HEAD_DIM)).astype(np.float32))
    targets = np.zeros((T, PACKED_TARGET_DIM), dtype=np.float32)

    # Key 10: sustained note onset=2, offset=15 -> frame=1 on [2..14]
    #   onset guard [0, +2] -> {2, 3, 4}; offset guard [-2, +2] -> {13, 14, 15, 16, 17}
    #   interior sustained frames upweighted -> strictly {5, 6, 7, 8, 9, 10, 11, 12}
    targets[2, ONSET_OFFSET + 10] = 1.0
    targets[2, VELOCITY_MASK_OFFSET + 10] = 1.0
    targets[2:15, FRAME_OFFSET + 10] = 1.0
    targets[15, OFFSET_OFFSET + 10] = 1.0

    # Key 12: isolated post-offset guard check (frame=1 spans [0..19], offset=10 only, no onset)
    #   offset guard [-2, +2] -> {8, 9, 10, 11, 12} stay 1.0 (proves +1/+2 post-offset guard!),
    #   while {0..7} and {13..19} get w!
    targets[:, FRAME_OFFSET + 12] = 1.0
    targets[10, OFFSET_OFFSET + 12] = 1.0

    # Key 15: isolated onset_target trigger (onset=4 only, vel_mask=0, frame=1 on [0..19])
    #   onset guard [0, +2] -> {4, 5, 6} stay 1.0; all other frames get w
    targets[:, FRAME_OFFSET + 15] = 1.0
    targets[4, ONSET_OFFSET + 15] = 1.0

    # Key 16: isolated velocity_mask trigger (vel_mask=4 only, onset=0, frame=1 on [0..19])
    #   onset guard [0, +2] -> {4, 5, 6} stay 1.0; all other frames get w
    targets[:, FRAME_OFFSET + 16] = 1.0
    targets[4, VELOCITY_MASK_OFFSET + 16] = 1.0

    # Key 20: short note onset=4, offset=8 -> frame=1 on [4..7]
    #   onset guard -> {4, 5, 6}; offset guard -> {6, 7, 8, 9, 10} -> zero interior frames!
    targets[4, ONSET_OFFSET + 20] = 1.0
    targets[4, VELOCITY_MASK_OFFSET + 20] = 1.0
    targets[4:8, FRAME_OFFSET + 20] = 1.0
    targets[8, OFFSET_OFFSET + 20] = 1.0

    # Key 30: inactive everywhere -> zero leakage
    targets_j = jnp.asarray(targets)

    def offset_grad(lg, tg, w: float, alpha: float = 0.0):
        return np.asarray(
            jax.grad(
                lambda l: compute_factored_loss_breakdown(
                    l,
                    tg,
                    loss_options=LossOptions(
                        active_offset_neg_weight=w,
                        label_smoothing_alpha=alpha,
                    ),
                ).offset
            )(lg)
        )[..., OFFSET_OFFSET : OFFSET_OFFSET + NUM_PIANO_KEYS]

    g1 = offset_grad(logits, targets_j, 1.0)
    w = 3.5
    gw = offset_grad(logits, targets_j, w)
    assert np.all(np.isfinite(gw))

    ratios = gw / np.where(np.abs(g1) > 1e-12, g1, 1.0)
    expected_interior_k10 = set(range(5, 13))
    expected_guard_k12 = {8, 9, 10, 11, 12}
    expected_guard_k15_16 = {4, 5, 6}
    for t in range(T):
        assert ratios[t, 10] == pytest.approx(w if t in expected_interior_k10 else 1.0, rel=1e-5, abs=1e-5), f"t={t} key=10"
        assert ratios[t, 12] == pytest.approx(1.0 if t in expected_guard_k12 else w, rel=1e-5, abs=1e-5), f"t={t} key=12"
        assert ratios[t, 15] == pytest.approx(1.0 if t in expected_guard_k15_16 else w, rel=1e-5, abs=1e-5), f"t={t} key=15"
        assert ratios[t, 16] == pytest.approx(1.0 if t in expected_guard_k15_16 else w, rel=1e-5, abs=1e-5), f"t={t} key=16"
        assert ratios[t, 20] == pytest.approx(1.0, rel=1e-5, abs=1e-5), f"t={t} key=20 (short note)"
        assert ratios[t, 30] == pytest.approx(1.0, rel=1e-5, abs=1e-5), f"t={t} key=30 (inactive)"

    # Explicit batched (B=2, T=20) parity check
    logits_b = jnp.stack([logits, logits * 0.5], axis=0)
    targets_b = jnp.stack([targets_j, targets_j], axis=0)
    g1_b = offset_grad(logits_b, targets_b, 1.0)
    gw_b = offset_grad(logits_b, targets_b, w)
    ratios_b = gw_b / np.where(np.abs(g1_b) > 1e-12, g1_b, 1.0)
    for b in range(2):
        for t in range(T):
            assert ratios_b[b, t, 10] == pytest.approx(w if t in expected_interior_k10 else 1.0, rel=1e-5, abs=1e-5)
            assert ratios_b[b, t, 12] == pytest.approx(1.0 if t in expected_guard_k12 else w, rel=1e-5, abs=1e-5)

    # Zero-frame windows (T=0) rejected cleanly instead of returning NaN
    with pytest.raises(ValueError, match="non-empty"):
        compute_factored_loss_breakdown(
            jnp.zeros((0, PACKED_HEAD_DIM), dtype=jnp.float32),
            jnp.zeros((0, PACKED_TARGET_DIM), dtype=jnp.float32),
            loss_options=LossOptions(active_offset_neg_weight=2.0),
        )

    # Short edge-length windows (T=1, T=2) produce finite loss and finite gradients
    for t_edge in (1, 2):
        lg_e = logits[:t_edge]
        tg_e = targets_j[:t_edge]
        bd = compute_factored_loss_breakdown(
            lg_e, tg_e, loss_options=LossOptions(active_offset_neg_weight=2.0)
        )
        g_e = jax.grad(
            lambda l: compute_factored_loss_breakdown(
                l, tg_e, loss_options=LossOptions(active_offset_neg_weight=2.0)
            ).total
        )(lg_e)
        assert np.isfinite(float(bd.offset))
        assert bool(jnp.all(jnp.isfinite(g_e)))

    # Label smoothing (alpha=0.10) + bfloat16 rounding safety
    alpha = 0.10
    tgt_smooth = targets.copy()
    tgt_smooth[:, ONSET_OFFSET : ONSET_OFFSET + NUM_PIANO_KEYS] = np.clip(
        tgt_smooth[:, ONSET_OFFSET : ONSET_OFFSET + NUM_PIANO_KEYS], alpha, 1.0 - alpha
    )
    tgt_smooth[:, OFFSET_OFFSET : OFFSET_OFFSET + NUM_PIANO_KEYS] = np.clip(
        tgt_smooth[:, OFFSET_OFFSET : OFFSET_OFFSET + NUM_PIANO_KEYS], alpha, 1.0 - alpha
    )
    tgt_smooth[:, FRAME_OFFSET : FRAME_OFFSET + NUM_PIANO_KEYS] = np.clip(
        tgt_smooth[:, FRAME_OFFSET : FRAME_OFFSET + NUM_PIANO_KEYS], alpha, 1.0 - alpha
    )
    tgt_smooth_j = jnp.asarray(tgt_smooth, dtype=jnp.bfloat16)
    g1_s = offset_grad(logits, tgt_smooth_j, 1.0, alpha=alpha)
    gw_s = offset_grad(logits, tgt_smooth_j, 2.0, alpha=alpha)
    ratios_s = gw_s / np.where(np.abs(g1_s) > 1e-12, g1_s, 1.0)
    for t in range(T):
        assert ratios_s[t, 10] == pytest.approx(2.0 if t in expected_interior_k10 else 1.0, rel=1e-4, abs=1e-4)
        assert ratios_s[t, 12] == pytest.approx(1.0 if t in expected_guard_k12 else 2.0, rel=1e-4, abs=1e-4)
