import sys
import types

# Allow importing model/train without the compiled Rust extension installed
if "modelutil" not in sys.modules:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from metrics import (
    AlertFlags,
    DiagMetrics,
    DomainMetrics,
    MonitoringConfig,
    MonitoringState,
    TrainingMetricsLogger,
    compute_alert_flags,
    compute_drift_metrics,
    compute_pos_neg_diagnostic,
    update_eval_history_and_compute_slopes,
)
from model import OutputSequenceGenerator, model_config
from rope import precompute_frequencies
import train as train_module


class _RecordingWriter:
    def __init__(self):
        self.scalars: dict[str, list[tuple[int, float]]] = {}
        self.figures: dict[str, list[tuple[int, object]]] = {}
        self.flush_count = 0

    def add_scalar(self, tag, value, step):
        self.scalars.setdefault(tag, []).append((step, float(value)))

    def add_figure(self, tag, figure, step):
        self.figures.setdefault(tag, []).append((step, figure))

    def flush(self):
        self.flush_count += 1


class _DummyCheckpointManager:
    def latest_step(self):
        return None

    def should_save(self, step):
        return False


def test_training_metrics_logger_writes_all_tags():
    writer = _RecordingWriter()
    logger = TrainingMetricsLogger(writer)

    logger.log_train_step(10, 0.5, 1e-4)
    logger.log_head_losses(
        10,
        {"onset": 0.11, "offset": 0.12, "frame": 0.13, "velocity": 0.14, "pedal": 0.05},
    )
    logger.log_diag(10, DiagMetrics(0.8, 0.2, 0.04, 0.6, 0.1, 0.5, 4.0))
    logger.log_domain_metrics(10, "validation_set", DomainMetrics(1.2, 0.85, 12.0, 3.0, 4.0))
    logger.log_eval_visualizations(10, "validation_set", ["fig0"])
    logger.log_drift(10, 1.5, -0.05)
    logger.log_eval_trends(10, -0.1, 0.02, 0.03)
    logger.log_alerts(10, AlertFlags(0.0, 0.0, 1.0, 0.0))
    logger.flush()

    expected_scalar_tags = {
        "train/loss",
        "train/learning_rate",
        "train/loss_onset",
        "train/loss_offset",
        "train/loss_frame",
        "train/loss_velocity",
        "train/loss_pedal",
        "diag/pos_loss",
        "diag/neg_loss",
        "diag/pos_frac",
        "diag/mean_pos_pred",
        "diag/mean_neg_pred",
        "diag/separation_gap",
        "diag/loss_ratio",
        "train/test-loss-validation_set",
        "eval/validation_set/loss",
        "eval/validation_set/hit_rate",
        "eval/validation_set/eventized_diff",
        "eval/validation_set/phantom_note_diff",
        "eval/validation_set/missed_note_diff",
        "eval/drift/generated_vs_real_loss_ratio",
        "eval/drift/generated_vs_yamaha_hit_rate_delta",
        "eval/trends/loss_mean_slope",
        "eval/trends/hit_rate_mean_slope",
        "eval/trends/generated_vs_real_loss_ratio_slope",
        "alerts/class_collapse_low_gap",
        "alerts/class_collapse_trend",
        "alerts/domain_generalization",
        "alerts/optimization_instability",
    }
    assert expected_scalar_tags.issubset(set(writer.scalars.keys()))
    assert "train/test-loss-validation_set-0" in writer.figures
    assert writer.flush_count == 1


def test_compute_pos_neg_diagnostic_values_and_all_negative_safety():
    class ConstantProbModel(eqx.Module):
        prob: float = eqx.field(static=True)

        def __call__(self, audio, state, rope_freqs):
            probs = jnp.full((4, 2), self.prob, dtype=audio.dtype)
            logits = jnp.zeros_like(probs)
            return (logits, probs), state

    model = ConstantProbModel(prob=0.8)
    audio = jnp.zeros((2, 2, 16), dtype=jnp.float32)
    targets = jnp.array([
        [[1.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0]],
        [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
    ], dtype=jnp.float32)

    pos_loss, neg_loss, pos_frac, mean_pos, mean_neg = compute_pos_neg_diagnostic(
        model, None, audio, targets, None, forward_dtype=jnp.float32
    )
    assert float(pos_frac) == pytest.approx(2.0 / 16.0)
    assert float(mean_pos) == pytest.approx(0.8, abs=1e-5)
    assert float(mean_neg) == pytest.approx(0.8, abs=1e-5)
    assert float(pos_loss) == pytest.approx(-np.log(0.8 + 1e-7), abs=1e-5)
    assert float(neg_loss) == pytest.approx(-np.log(0.2 + 1e-7), abs=1e-5)

    # All-negative batch must not produce NaN
    zero_targets = jnp.zeros_like(targets)
    pos_loss_z, neg_loss_z, pos_frac_z, mean_pos_z, mean_neg_z = compute_pos_neg_diagnostic(
        model, None, audio, zero_targets, None, forward_dtype=jnp.float32
    )
    assert float(pos_frac_z) == 0.0
    assert float(pos_loss_z) == 0.0
    assert float(mean_pos_z) == 0.0
    assert np.isfinite(float(neg_loss_z))
    assert float(mean_neg_z) == pytest.approx(0.8, abs=1e-5)

    # Factored TranscriptionHeads-like output (probs.frame) + packed 356-dim targets
    class DummyHeads(eqx.Module):
        frame: jax.Array

    class FactoredConstantModel(eqx.Module):
        prob: float = eqx.field(static=True)

        def __call__(self, audio, state, rope_freqs):
            frame = jnp.full((4, 88), self.prob, dtype=audio.dtype)
            heads = DummyHeads(frame=frame)
            return (heads, heads), state

    packed_targets = jnp.zeros((2, 4, 356), dtype=jnp.float32).at[0, 0, 176].set(1.0)
    pl_f, nl_f, pf_f, mp_f, mn_f = compute_pos_neg_diagnostic(
        FactoredConstantModel(prob=0.8), None, audio, packed_targets, None, forward_dtype=jnp.float32
    )
    assert float(pf_f) == pytest.approx(1.0 / (2 * 4 * 88), abs=1e-6)
    assert float(mp_f) == pytest.approx(0.8, abs=1e-5)
    assert float(mn_f) == pytest.approx(0.8, abs=1e-5)
    assert np.isfinite(float(pl_f)) and np.isfinite(float(nl_f))


def test_drift_trends_and_alert_flags():
    cfg = MonitoringConfig()
    state = MonitoringState.create()

    # 1. Drift & domain generalization alert
    domains = {
        "validation_set": DomainMetrics(1.0, 0.80, 10.0, 2.0, 3.0),
        "validation_set_generated": DomainMetrics(2.5, 0.50, 25.0, 5.0, 8.0),
        "validation_sets_only_yamaha": DomainMetrics(1.1, 0.75, 11.0, 2.0, 4.0),
    }
    loss_ratio, hit_delta = compute_drift_metrics(domains, cfg)
    assert loss_ratio == pytest.approx(2.5, rel=1e-5)
    assert hit_delta == pytest.approx(-0.25, rel=1e-5)

    # First snapshot -> no slopes yet
    assert update_eval_history_and_compute_slopes(state, 10, domains, loss_ratio, cfg) is None

    # 2. Class collapse alerts (low gap + downward trend with rising pos_loss)
    for i, (mp, mn, pl) in enumerate([(0.20, 0.18, 1.5), (0.15, 0.14, 1.8), (0.10, 0.09, 2.2)]):
        state.diag_history.append({
            "step": i + 1,
            "pos_loss": pl,
            "mean_pos_pred": mp,
            "mean_neg_pred": mn,
            "separation_gap": mp - mn,
        })

    # 3. Optimization instability (high train loss CV + non-improving eval loss)
    for loss_val in [1.0, 1.5, 0.8, 1.6, 0.9]:
        state.train_loss_history.append(loss_val)
    for step, eval_loss in [(20, 1.2), (30, 1.1), (40, 1.3), (50, 1.4)]:
        d = {"validation_set": DomainMetrics(eval_loss, 0.7, 10.0, 2.0, 3.0)}
        slopes = update_eval_history_and_compute_slopes(state, step, d, 1.0, cfg)
        assert slopes is not None

    flags, warnings = compute_alert_flags(state, domains, cfg)
    assert flags.class_collapse_low_gap == 1.0
    assert flags.class_collapse_trend == 1.0
    assert flags.domain_generalization == 1.0
    assert flags.optimization_instability == 1.0
    assert len(warnings) == 4


def test_train_logs_diagnostics_without_changing_training_behaviour(monkeypatch):
    """Diagnostics must log to TensorBoard while leaving trained weights bit-for-bit identical."""
    cfg = dict(model_config)
    cfg.update(
        dims=[4],
        depths=[1],
        num_transformer_layers=1,
        num_transformer_heads=2,
        attention_size=8,
        compressed_attention_q_size=8,
        compressed_attention_kv_size=8,
        transformer_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    rope = precompute_frequencies(cfg["attention_size"], 300)
    tx = optax.adamw(learning_rate=1e-3)

    def make_init():
        @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
        def make_ens(k):
            return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

        m, s = make_ens(jax.random.split(jax.random.PRNGKey(99), 1))
        o = eqx.filter_vmap(lambda x: tx.init(eqx.filter(x, eqx.is_inexact_array)))(m)
        return m, s, o

    from audio_to_midi_dataset import MIDI_EVENT_VOCCAB_SIZE
    pos_idx = 176 if MIDI_EVENT_VOCCAB_SIZE >= 352 else 0
    batches = [
        (
            jnp.zeros((2, 20, MIDI_EVENT_VOCCAB_SIZE), dtype=jnp.float32).at[:, 0, pos_idx].set(1.0),
            jax.random.normal(jax.random.PRNGKey(200 + i), (2, 2, 100), dtype=jnp.float32),
        )
        for i in range(2)
    ]

    def fake_testset_loss(*args, **kwargs):
        if kwargs.get("return_detailed"):
            return (
                np.array([1.2]),
                np.array([0.8]),
                np.array([5.0]),
                np.array([1.0]),
                np.array([2.0]),
                [],
            )
        return np.array([1.2]), np.array([0.8]), np.array([5.0]), []

    monkeypatch.setattr(train_module, "compute_testset_loss", fake_testset_loss)

    # Run 1: diagnostics & eval enabled on every step
    writer_diag = _RecordingWriter()
    m1, s1, o1 = make_init()
    trained_with_diag, _, _ = train_module.train(
        summary_writer=writer_diag,
        model_ensemble=m1,
        state_ensemble=s1,
        tx=tx,
        data_loader=batches,
        opt_state_ensemble=o1,
        checkpoint_manager=_DummyCheckpointManager(),
        learning_rate_schedule=lambda step: 1e-3,
        device_mesh=jax.experimental.mesh_utils.create_device_mesh((len(jax.devices()),)),
        num_model_output_frames=20,
        rope_freqs=rope,
        testset_dirs={"validation_set": "dummy_real", "validation_set_generated": "dummy_gen"},
        minibatch_size=1,
        num_steps=2,
        print_every=1,
        testset_loss_every=1,
        key=jax.random.PRNGKey(5),
    )

    # Confirm diagnostics, per-head losses, domain metrics, drift, trends, and alerts were all logged
    for tag in (
        "train/loss",
        "train/learning_rate",
        "train/loss_onset",
        "train/loss_offset",
        "train/loss_frame",
        "train/loss_velocity",
        "train/loss_pedal",
        "diag/pos_loss",
        "diag/neg_loss",
        "diag/separation_gap",
        "eval/validation_set/loss",
        "eval/validation_set/hit_rate",
        "eval/validation_set/phantom_note_diff",
        "eval/validation_set/missed_note_diff",
        "eval/drift/generated_vs_real_loss_ratio",
        "eval/trends/loss_mean_slope",
        "alerts/class_collapse_low_gap",
    ):
        assert tag in writer_diag.scalars, f"Missing expected TensorBoard tag {tag}"

    # Run 2: diagnostics disabled (print_every=999), same eval cadence
    writer_quiet = _RecordingWriter()
    m2, s2, o2 = make_init()
    trained_quiet, _, _ = train_module.train(
        summary_writer=writer_quiet,
        model_ensemble=m2,
        state_ensemble=s2,
        tx=tx,
        data_loader=batches,
        opt_state_ensemble=o2,
        checkpoint_manager=_DummyCheckpointManager(),
        learning_rate_schedule=lambda step: 1e-3,
        device_mesh=jax.experimental.mesh_utils.create_device_mesh((len(jax.devices()),)),
        num_model_output_frames=20,
        rope_freqs=rope,
        testset_dirs={"validation_set": "dummy_real", "validation_set_generated": "dummy_gen"},
        minibatch_size=1,
        num_steps=2,
        print_every=999,
        testset_loss_every=1,
        key=jax.random.PRNGKey(5),
    )

    leaves_1 = jax.tree_util.tree_leaves(eqx.filter(trained_with_diag, eqx.is_inexact_array))
    leaves_2 = jax.tree_util.tree_leaves(eqx.filter(trained_quiet, eqx.is_inexact_array))
    for a, b in zip(leaves_1, leaves_2):
        assert jnp.array_equal(a, b)


def test_train_logs_per_head_losses_for_multi_ensemble_and_legacy_stub(capsys):
    """Per-head loss logging works for multi-member ensembles and legacy raw (T, 90) model stubs."""
    cfg = dict(model_config)
    cfg.update(
        dims=[4],
        depths=[1],
        num_transformer_layers=1,
        num_transformer_heads=2,
        attention_size=8,
        transformer_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    rope = precompute_frequencies(cfg["attention_size"], 300)
    tx = optax.adamw(learning_rate=1e-3)
    mesh = jax.experimental.mesh_utils.create_device_mesh((len(jax.devices()),))

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    m_ens, s_ens = make_ens(jax.random.split(jax.random.PRNGKey(42), 2))
    o_ens = eqx.filter_vmap(lambda x: tx.init(eqx.filter(x, eqx.is_inexact_array)))(m_ens)

    from labels import PACKED_TARGET_DIM

    events = jnp.zeros((2, 20, PACKED_TARGET_DIM), dtype=jnp.float32).at[:, 2, 176 + 39].set(1.0)
    audio = jax.random.normal(jax.random.PRNGKey(43), (2, 2, 100), dtype=jnp.float32)

    writer = _RecordingWriter()
    ret_m, ret_s, ret_o = train_module.train(
        summary_writer=writer,
        model_ensemble=m_ens,
        state_ensemble=s_ens,
        tx=tx,
        data_loader=[(events, audio), (events, audio)],
        opt_state_ensemble=o_ens,
        checkpoint_manager=_DummyCheckpointManager(),
        learning_rate_schedule=lambda step: 1e-3,
        device_mesh=mesh,
        num_model_output_frames=20,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=1,
        num_steps=2,
        print_every=2,
        testset_loss_every=100,
        key=jax.random.PRNGKey(44),
        loss_weights={"onset": 3.0, "offset": 1.0, "frame": 2.0, "velocity": 0.5, "pedal": 1.0},
    )
    assert ret_m is not None and ret_s is not None and ret_o is not None
    for head in ("onset", "offset", "frame", "velocity", "pedal"):
        tag = f"train/loss_{head}"
        assert tag in writer.scalars
        step_logged, val = writer.scalars[tag][0]
        assert step_logged == 2
        assert np.isfinite(val)
    weighted_sum = (
        3.0 * writer.scalars["train/loss_onset"][0][1]
        + 1.0 * writer.scalars["train/loss_offset"][0][1]
        + 2.0 * writer.scalars["train/loss_frame"][0][1]
        + 0.5 * writer.scalars["train/loss_velocity"][0][1]
        + 1.0 * writer.scalars["train/loss_pedal"][0][1]
    )
    assert writer.scalars["train/loss"][0][1] == pytest.approx(weighted_sum, rel=1e-4)

    stdout = capsys.readouterr().out
    assert "onset=" in stdout and "offset=" in stdout and "frame=" in stdout and "vel=" in stdout and "pedal=" in stdout

    # Legacy non-factored test stub returning raw (T, 90) tensor
    class LegacyRawModel(eqx.Module):
        bias: jax.Array

        def __call__(self, x, state, rope_freqs, key=None, enable_dropout=False):
            logits = jnp.broadcast_to(self.bias[None, :], (10, 90)) + jnp.mean(x) * 0.0
            return (logits, jax.nn.sigmoid(logits)), state

    legacy_ens = eqx.filter_vmap(lambda b: LegacyRawModel(bias=b))(jnp.zeros((1, 90), dtype=jnp.float32))
    legacy_state = jnp.zeros((1,), dtype=jnp.float32)
    legacy_opt = eqx.filter_vmap(lambda x: tx.init(eqx.filter(x, eqx.is_inexact_array)))(legacy_ens)
    legacy_events = jnp.zeros((2, 10, 90), dtype=jnp.float32)
    legacy_audio = jnp.zeros((2, 2, 100), dtype=jnp.float32)

    writer_legacy = _RecordingWriter()
    train_module.train(
        summary_writer=writer_legacy,
        model_ensemble=legacy_ens,
        state_ensemble=legacy_state,
        tx=tx,
        data_loader=[(legacy_events, legacy_audio)],
        opt_state_ensemble=legacy_opt,
        checkpoint_manager=_DummyCheckpointManager(),
        learning_rate_schedule=lambda step: 1e-3,
        device_mesh=mesh,
        num_model_output_frames=10,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=1,
        num_steps=1,
        print_every=1,
        testset_loss_every=100,
        key=jax.random.PRNGKey(45),
    )
    assert writer_legacy.scalars["train/loss_frame"][0][1] == pytest.approx(np.log(2.0), abs=1e-4)
    assert writer_legacy.scalars["train/loss"][0][1] == pytest.approx(np.log(2.0), abs=1e-4)

    # Custom frame weight scales legacy loss while keeping raw train/loss_frame unweighted
    legacy_ens_w = eqx.filter_vmap(lambda b: LegacyRawModel(bias=b))(jnp.zeros((1, 90), dtype=jnp.float32))
    legacy_state_w = jnp.zeros((1,), dtype=jnp.float32)
    legacy_opt_w = eqx.filter_vmap(lambda x: tx.init(eqx.filter(x, eqx.is_inexact_array)))(legacy_ens_w)
    writer_legacy_w = _RecordingWriter()
    train_module.train(
        summary_writer=writer_legacy_w,
        model_ensemble=legacy_ens_w,
        state_ensemble=legacy_state_w,
        tx=tx,
        data_loader=[(legacy_events, legacy_audio)],
        opt_state_ensemble=legacy_opt_w,
        checkpoint_manager=_DummyCheckpointManager(),
        learning_rate_schedule=lambda step: 1e-3,
        device_mesh=mesh,
        num_model_output_frames=10,
        rope_freqs=rope,
        testset_dirs={},
        minibatch_size=1,
        num_steps=1,
        print_every=1,
        testset_loss_every=100,
        key=jax.random.PRNGKey(46),
        loss_weights={"frame": 3.0},
    )
    assert writer_legacy_w.scalars["train/loss_frame"][0][1] == pytest.approx(np.log(2.0), abs=1e-4)
    assert writer_legacy_w.scalars["train/loss"][0][1] == pytest.approx(3.0 * np.log(2.0), abs=1e-4)

    # Custom weights with frame=0.0 on a legacy non-factored model must raise ValueError
    legacy_ens_zero = eqx.filter_vmap(lambda b: LegacyRawModel(bias=b))(jnp.zeros((1, 90), dtype=jnp.float32))
    legacy_state_zero = jnp.zeros((1,), dtype=jnp.float32)
    legacy_opt_zero = eqx.filter_vmap(lambda x: tx.init(eqx.filter(x, eqx.is_inexact_array)))(legacy_ens_zero)
    with pytest.raises(ValueError, match="frame"):
        train_module.train(
            summary_writer=_RecordingWriter(),
            model_ensemble=legacy_ens_zero,
            state_ensemble=legacy_state_zero,
            tx=tx,
            data_loader=[(legacy_events, legacy_audio)],
            opt_state_ensemble=legacy_opt_zero,
            checkpoint_manager=_DummyCheckpointManager(),
            learning_rate_schedule=lambda step: 1e-3,
            device_mesh=mesh,
            num_model_output_frames=10,
            rope_freqs=rope,
            testset_dirs={},
            minibatch_size=1,
            num_steps=1,
            print_every=1,
            testset_loss_every=100,
            key=jax.random.PRNGKey(47),
            loss_weights={"onset": 2.0, "frame": 0.0},
        )
