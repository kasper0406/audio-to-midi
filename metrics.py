from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from tensorboardX import SummaryWriter


def configure_tensorboard() -> SummaryWriter:
    now = datetime.now()
    train_time = now.isoformat(timespec="seconds")

    summary_writer = SummaryWriter(f"runs/{train_time}", flush_secs=10)
    return summary_writer


@dataclass
class DomainMetrics:
    loss: float
    hit_rate: float
    eventized_diff: float
    phantom_note_diff: float
    missed_note_diff: float


@dataclass
class EvalSnapshot:
    step: int
    loss_mean: float
    hit_rate_mean: float
    generated_vs_real_loss_ratio: float


@dataclass
class AlertFlags:
    class_collapse_low_gap: float
    class_collapse_trend: float
    domain_generalization: float
    optimization_instability: float


@dataclass
class MonitoringConfig:
    eps: float = 1e-7
    collapse_persist_n: int = 3
    instability_persist_m: int = 5
    trend_window_k: int = 8
    separation_gap_threshold: float = 0.05
    generated_hit_rate_ratio_threshold: float = 0.7
    generated_loss_ratio_threshold: float = 2.0
    train_loss_cv_threshold: float = 0.08


@dataclass
class MonitoringState:
    train_loss_history: deque
    diag_history: deque
    eval_history: deque

    @classmethod
    def create(cls) -> "MonitoringState":
        return cls(
            train_loss_history=deque(maxlen=100),
            diag_history=deque(maxlen=32),
            eval_history=deque(maxlen=64),
        )


@dataclass
class DiagMetrics:
    pos_loss: float
    neg_loss: float
    pos_frac: float
    mean_pos_pred: float
    mean_neg_pred: float
    separation_gap: float
    loss_ratio: float


class TrainingMetricsLogger:
    def __init__(self, summary_writer: SummaryWriter):
        self.summary_writer = summary_writer

    def log_domain_metrics(
        self, step: int, domain_name: str, metrics: DomainMetrics, legacy_test_loss: float | None = None
    ):
        # Keep the pre-existing tag's semantics (ensemble member 0) so old and new runs stay comparable.
        legacy = metrics.loss if legacy_test_loss is None else legacy_test_loss
        self.summary_writer.add_scalar(f"train/test-loss-{domain_name}", legacy, step)
        self.summary_writer.add_scalar(f"eval/{domain_name}/loss", metrics.loss, step)
        self.summary_writer.add_scalar(f"eval/{domain_name}/hit_rate", metrics.hit_rate, step)
        self.summary_writer.add_scalar(f"eval/{domain_name}/eventized_diff", metrics.eventized_diff, step)
        self.summary_writer.add_scalar(f"eval/{domain_name}/phantom_note_diff", metrics.phantom_note_diff, step)
        self.summary_writer.add_scalar(f"eval/{domain_name}/missed_note_diff", metrics.missed_note_diff, step)

    def log_eval_visualizations(self, step: int, domain_name: str, visualizations: list[Any]):
        for i, visualization in enumerate(visualizations):
            self.summary_writer.add_figure(f"train/test-loss-{domain_name}-{i}", visualization, step)

    def log_drift(self, step: int, generated_vs_real_loss_ratio: float, generated_vs_yamaha_hit_rate_delta: float):
        self.summary_writer.add_scalar("eval/drift/generated_vs_real_loss_ratio", generated_vs_real_loss_ratio, step)
        self.summary_writer.add_scalar(
            "eval/drift/generated_vs_yamaha_hit_rate_delta", generated_vs_yamaha_hit_rate_delta, step
        )

    def log_eval_trends(self, step: int, loss_slope: float, hit_rate_slope: float, drift_slope: float):
        self.summary_writer.add_scalar("eval/trends/loss_mean_slope", loss_slope, step)
        self.summary_writer.add_scalar("eval/trends/hit_rate_mean_slope", hit_rate_slope, step)
        self.summary_writer.add_scalar("eval/trends/generated_vs_real_loss_ratio_slope", drift_slope, step)

    def log_diag(self, step: int, diag: DiagMetrics):
        self.summary_writer.add_scalar("diag/pos_loss", diag.pos_loss, step)
        self.summary_writer.add_scalar("diag/neg_loss", diag.neg_loss, step)
        self.summary_writer.add_scalar("diag/pos_frac", diag.pos_frac, step)
        self.summary_writer.add_scalar("diag/mean_pos_pred", diag.mean_pos_pred, step)
        self.summary_writer.add_scalar("diag/mean_neg_pred", diag.mean_neg_pred, step)
        self.summary_writer.add_scalar("diag/separation_gap", diag.separation_gap, step)
        self.summary_writer.add_scalar("diag/loss_ratio", diag.loss_ratio, step)

    def log_train_step(
        self,
        step: int,
        train_loss: float,
        learning_rate: float,
        muon_learning_rate: float | None = None,
        adam_learning_rate: float | None = None,
    ):
        self.summary_writer.add_scalar("train/loss", train_loss, step)
        self.summary_writer.add_scalar("train/learning_rate", learning_rate, step)
        if muon_learning_rate is not None:
            self.summary_writer.add_scalar("train/learning_rate_muon", muon_learning_rate, step)
        if adam_learning_rate is not None:
            self.summary_writer.add_scalar("train/learning_rate_adam", adam_learning_rate, step)

    def log_head_losses(self, step: int, head_losses: Mapping[str, float]):
        for head_name in ("onset", "offset", "frame", "velocity", "pedal", "key_rel"):
            if head_name in head_losses:
                self.summary_writer.add_scalar(
                    f"train/loss_{head_name}", float(head_losses[head_name]), step
                )

    def log_alerts(self, step: int, flags: AlertFlags):
        self.summary_writer.add_scalar("alerts/class_collapse_low_gap", flags.class_collapse_low_gap, step)
        self.summary_writer.add_scalar("alerts/class_collapse_trend", flags.class_collapse_trend, step)
        self.summary_writer.add_scalar("alerts/domain_generalization", flags.domain_generalization, step)
        self.summary_writer.add_scalar("alerts/optimization_instability", flags.optimization_instability, step)

    def flush(self):
        self.summary_writer.flush()


def _cast_inexact_arrays(tree, dtype):
    return jax.tree_util.tree_map(
        lambda leaf: leaf.astype(dtype) if eqx.is_inexact_array(leaf) else leaf,
        tree,
    )


@eqx.filter_jit
def compute_pos_neg_diagnostic(model, state, audio, expected_outputs, rope_freqs, forward_dtype=jnp.float32):
    """Run an inference-mode forward pass on a small batch and compute per-class loss diagnostics."""
    model = _cast_inexact_arrays(model, forward_dtype)
    model = eqx.nn.inference_mode(model)
    audio_dtype = jnp.float32 if hasattr(model, "dft_stem") else forward_dtype
    audio = audio.astype(dtype=audio_dtype)
    (_logits, probs), _ = jax.vmap(
        model, in_axes=(0, None, None), out_axes=(0, None), axis_name="batch",
    )(audio, state, rope_freqs)
    if hasattr(probs, "frame"):
        # Factored TranscriptionHeads output: run pos/neg collapse diagnostics on the 88-key frame head
        probs = probs.frame.astype(jnp.float32)
        if hasattr(expected_outputs, "frame"):
            targets = expected_outputs.frame.astype(jnp.float32)
        elif expected_outputs.shape[-1] >= 352:
            # Packed factored target layout: onset(0:88), offset(88:176), frame(176:264)
            targets = expected_outputs[..., 176:264].astype(jnp.float32)
        else:
            targets = expected_outputs.astype(jnp.float32)
    else:
        probs = probs.astype(jnp.float32)
        targets = expected_outputs.astype(jnp.float32)

    eps = 1e-7
    pos_mask = targets > 0.5
    neg_mask = ~pos_mask

    pos_count = jnp.sum(pos_mask)
    neg_count = jnp.sum(neg_mask)
    total = pos_count + neg_count
    pos_frac = pos_count / jnp.maximum(total, 1.0)

    # Mean -log(p) for positive targets, mean -log(1-p) for negative targets
    pos_loss = jnp.where(
        pos_count > 0,
        -jnp.sum(jnp.where(pos_mask, jnp.log(probs + eps), 0.0)) / jnp.maximum(pos_count, 1.0),
        0.0,
    )
    neg_loss = jnp.where(
        neg_count > 0,
        -jnp.sum(jnp.where(neg_mask, jnp.log(1.0 - probs + eps), 0.0)) / jnp.maximum(neg_count, 1.0),
        0.0,
    )

    mean_pos_pred = jnp.where(
        pos_count > 0, jnp.sum(jnp.where(pos_mask, probs, 0.0)) / jnp.maximum(pos_count, 1.0), 0.0
    )
    mean_neg_pred = jnp.where(
        neg_count > 0, jnp.sum(jnp.where(neg_mask, probs, 0.0)) / jnp.maximum(neg_count, 1.0), 0.0
    )

    return pos_loss, neg_loss, pos_frac, mean_pos_pred, mean_neg_pred


def compute_and_record_diag(
    step: int,
    model_ensemble,
    state_ensemble,
    audio,
    events,
    rope_freqs,
    monitoring_state: MonitoringState,
    config: MonitoringConfig,
    forward_dtype=jnp.float32,
    max_samples: int = 8,
) -> DiagMetrics:
    """Slice member 0 from the ensemble, compute pos/neg diagnostics, and record history."""
    diag_model = jax.tree_util.tree_map(
        lambda x: x[0] if eqx.is_array(x) and x.ndim > 0 else x,
        model_ensemble,
    )
    diag_state = jax.tree_util.tree_map(
        lambda x: x[0] if eqx.is_array(x) and x.ndim > 0 else x,
        state_ensemble,
    )
    diag_n = min(max_samples, audio.shape[0])
    pos_loss, neg_loss, pos_frac, mean_pos_pred, mean_neg_pred = compute_pos_neg_diagnostic(
        diag_model,
        diag_state,
        audio[:diag_n],
        events[:diag_n],
        rope_freqs,
        forward_dtype=forward_dtype,
    )
    separation_gap = float(mean_pos_pred - mean_neg_pred)
    loss_ratio = float(pos_loss / (neg_loss + config.eps))
    monitoring_state.diag_history.append({
        "step": step,
        "pos_loss": float(pos_loss),
        "mean_pos_pred": float(mean_pos_pred),
        "mean_neg_pred": float(mean_neg_pred),
        "separation_gap": separation_gap,
    })
    return DiagMetrics(
        pos_loss=float(pos_loss),
        neg_loss=float(neg_loss),
        pos_frac=float(pos_frac),
        mean_pos_pred=float(mean_pos_pred),
        mean_neg_pred=float(mean_neg_pred),
        separation_gap=separation_gap,
        loss_ratio=loss_ratio,
    )


def _slope(values: list[float], eps: float) -> float:
    if len(values) < 2:
        return 0.0
    xs = np.arange(len(values), dtype=np.float32)
    ys = np.asarray(values, dtype=np.float32)
    x_centered = xs - np.mean(xs)
    y_centered = ys - np.mean(ys)
    denom = np.sum(x_centered * x_centered) + eps
    return float(np.sum(x_centered * y_centered) / denom)


def compute_drift_metrics(
    per_domain_metrics: dict[str, DomainMetrics], config: MonitoringConfig
) -> tuple[float, float]:
    generated_vs_real_loss_ratio = 0.0
    generated_vs_yamaha_hit_rate_delta = 0.0
    if "validation_set_generated" in per_domain_metrics and "validation_set" in per_domain_metrics:
        generated_vs_real_loss_ratio = (
            per_domain_metrics["validation_set_generated"].loss
            / (per_domain_metrics["validation_set"].loss + config.eps)
        )
    if "validation_set_generated" in per_domain_metrics and "validation_sets_only_yamaha" in per_domain_metrics:
        generated_vs_yamaha_hit_rate_delta = (
            per_domain_metrics["validation_set_generated"].hit_rate
            - per_domain_metrics["validation_sets_only_yamaha"].hit_rate
        )
    return generated_vs_real_loss_ratio, generated_vs_yamaha_hit_rate_delta


def update_eval_history_and_compute_slopes(
    monitoring_state: MonitoringState,
    step: int,
    per_domain_metrics: dict[str, DomainMetrics],
    generated_vs_real_loss_ratio: float,
    config: MonitoringConfig,
) -> tuple[float, float, float] | None:
    if len(per_domain_metrics) > 0:
        monitoring_state.eval_history.append(EvalSnapshot(
            step=step,
            loss_mean=float(np.mean([m.loss for m in per_domain_metrics.values()])),
            hit_rate_mean=float(np.mean([m.hit_rate for m in per_domain_metrics.values()])),
            generated_vs_real_loss_ratio=float(generated_vs_real_loss_ratio),
        ))

    if len(monitoring_state.eval_history) < 2:
        return None

    eval_tail = list(monitoring_state.eval_history)[-config.trend_window_k:]
    return (
        _slope([x.loss_mean for x in eval_tail], config.eps),
        _slope([x.hit_rate_mean for x in eval_tail], config.eps),
        _slope([x.generated_vs_real_loss_ratio for x in eval_tail], config.eps),
    )


def compute_alert_flags(
    monitoring_state: MonitoringState,
    per_domain_metrics: dict[str, DomainMetrics],
    config: MonitoringConfig,
) -> tuple[AlertFlags, list[str]]:
    flags = AlertFlags(
        class_collapse_low_gap=0.0,
        class_collapse_trend=0.0,
        domain_generalization=0.0,
        optimization_instability=0.0,
    )
    warning_messages: list[str] = []

    if len(monitoring_state.diag_history) >= config.collapse_persist_n:
        recent_diag = list(monitoring_state.diag_history)[-config.collapse_persist_n:]
        low_gap = all(x["separation_gap"] < config.separation_gap_threshold for x in recent_diag)
        trend_drop = all(
            recent_diag[i]["mean_pos_pred"] < recent_diag[i - 1]["mean_pos_pred"]
            and recent_diag[i]["mean_neg_pred"] < recent_diag[i - 1]["mean_neg_pred"]
            and recent_diag[i]["pos_loss"] > recent_diag[i - 1]["pos_loss"]
            for i in range(1, len(recent_diag))
        )
        flags.class_collapse_low_gap = float(low_gap)
        flags.class_collapse_trend = float(trend_drop)
        if low_gap:
            warning_messages.append(
                f"WARNING: Class-collapse risk: separation_gap persisted below {config.separation_gap_threshold}."
            )
        if trend_drop:
            warning_messages.append(
                "WARNING: Class-collapse risk: pos/neg predictions trending down while pos_loss rises."
            )

    if "validation_set_generated" in per_domain_metrics and "validation_set" in per_domain_metrics:
        generated = per_domain_metrics["validation_set_generated"]
        real = per_domain_metrics["validation_set"]
        low_generated_hit = False
        if real.hit_rate > config.eps:
            low_generated_hit = generated.hit_rate < (config.generated_hit_rate_ratio_threshold * real.hit_rate)
        high_generated_loss = generated.loss > (config.generated_loss_ratio_threshold * real.loss)
        flags.domain_generalization = float(high_generated_loss or low_generated_hit)
        if flags.domain_generalization > 0.0:
            warning_messages.append(
                "WARNING: Domain-generalization risk: generated set underperforming real validation set."
            )

    if (
        len(monitoring_state.eval_history) >= config.instability_persist_m
        and len(monitoring_state.train_loss_history) >= config.instability_persist_m
    ):
        recent_eval = list(monitoring_state.eval_history)[-config.instability_persist_m:]
        recent_train_loss = np.asarray(
            list(monitoring_state.train_loss_history)[-config.instability_persist_m:], dtype=np.float32
        )
        train_loss_cv = float(np.std(recent_train_loss) / (np.mean(recent_train_loss) + config.eps))
        eval_not_improving = recent_eval[-1].loss_mean >= min(x.loss_mean for x in recent_eval[:-1])
        flags.optimization_instability = float(
            train_loss_cv > config.train_loss_cv_threshold and eval_not_improving
        )
        if flags.optimization_instability > 0.0:
            warning_messages.append(
                "WARNING: Optimization instability: oscillating train loss without eval improvement."
            )

    return flags, warning_messages
