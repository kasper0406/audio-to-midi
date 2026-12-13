from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Dict, List, Mapping, Tuple, Optional
import numbers
import types
import json

import equinox as eqx
import jax
import jax.lib
import jax.numpy as jnp
from jaxtyping import Array, Float, Integer, PRNGKeyArray
from rope import calculate_rope, RopeFreqs

from audio_to_midi_dataset import get_data_prep_config
from labels import (
    FRAME_SLICE,
    NUM_PEDAL_CHANNELS,
    NUM_PIANO_KEYS,
    OFFSET_SLICE,
    ONSET_SLICE,
    PACKED_HEAD_DIM,
    PEDAL_SLICE,
    VELOCITY_SLICE,
)
from losses import (
    DEFAULT_FRAME_PRIOR,
    DEFAULT_OFFSET_PRIOR,
    DEFAULT_ONSET_PRIOR,
    DEFAULT_PEDAL_FRAME_PRIOR,
    DEFAULT_PEDAL_OFFSET_PRIOR,
    DEFAULT_PEDAL_ONSET_PRIOR,
    prior_to_bias,
)
from stems import (
    DEFAULT_BACKBONE_CHANNELS,
    DEFAULT_FMAX,
    DEFAULT_FMIN,
    DEFAULT_HARMONIC_BASE_BINS,
    DEFAULT_HARMONIC_BINS_PER_OCTAVE,
    DEFAULT_HARMONIC_CONTRAST_MARGIN,
    DEFAULT_HARMONIC_CONTRAST_SCALE,
    DEFAULT_HARMONIC_FLOOR_FRAMES,
    DEFAULT_HARMONIC_FLOOR_TAU,
    DEFAULT_LOG_SCALE,
    DEFAULT_N_BINS,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_SHORT_N_BINS,
    DFTStem,
    HarmonicMultiResDFTStem,
    MultiResDFTStem,
    resolve_dft_config,
)

VALID_BACKBONES: Tuple[str, ...] = ("transformer", "dual-axis")

model_config = {
    "stem": "dft",
    "backbone": "transformer",
    "sample_rate": DEFAULT_SAMPLE_RATE,
    "stem_mono": False,
    "dft_n_fft": None,          # auto-scaled from sample_rate (2048 @ 16 kHz, 4096 @ 32 kHz)
    "dft_short_n_fft": None,    # auto-scaled for dft-multires (512 @ 16 kHz, 1024 @ 32 kHz)
    "dft_hop_length": None,     # auto-matched to model frame hop (320 -> 20 ms @ 16 kHz)
    "dft_n_bins": DEFAULT_N_BINS,
    "dft_short_n_bins": DEFAULT_SHORT_N_BINS,
    "dft_fmin": DEFAULT_FMIN,
    "dft_fmax": DEFAULT_FMAX,
    "dft_filterbank": "mel",
    "dft_log_scale": DEFAULT_LOG_SCALE,
    "dft_backbone_channels": list(DEFAULT_BACKBONE_CHANNELS),
    "harmonic_bins_per_octave": DEFAULT_HARMONIC_BINS_PER_OCTAVE,
    "harmonic_base_bins": DEFAULT_HARMONIC_BASE_BINS,
    "harmonic_contrast_scale": DEFAULT_HARMONIC_CONTRAST_SCALE,
    "harmonic_floor_frames": DEFAULT_HARMONIC_FLOOR_FRAMES,
    "harmonic_floor_tau": DEFAULT_HARMONIC_FLOOR_TAU,
    "harmonic_contrast_margin": DEFAULT_HARMONIC_CONTRAST_MARGIN,

    "transformer_hidden_dim": 256,

    "num_transformer_layers": 8,
    "num_transformer_heads": 4,
    "attention_size": 64,
    "transformer_dropout_rate": 0.1,
    "transformer_hidden_expansion": 2.0,

    # Dual-axis (Frequency + Time) Transformer defaults:
    # C=96, H=3 -> head_dim=32 (cuDNN FlashAttention & Apple Neural Engine aligned),
    # 4 dual-axis blocks (8 attention+FFN sub-layers), ~1.47M trainable params.
    "dual_axis_dim": 96,
    "dual_axis_heads": 3,
    "num_dual_axis_layers": 4,
    "dual_axis_ffn_expansion": 2.0,
    "dual_axis_dropout_rate": 0.1,
    "dual_axis_max_freq_downsamples": 2,
    # Schema version 1 = legacy residual dual-axis without freq_rel_bias/AttnRes;
    # version 2 (default) = relative-interval frequency bias + depth-wise AttnRes.
    "dual_axis_version": 2,
    "dual_axis_single_ffn": False,

    "sdd_rate": 0.1,
    "num_piano_keys": NUM_PIANO_KEYS,
    "num_pedal_channels": NUM_PEDAL_CHANNELS,
    "finger_release_head": False,
    "decoder_feedback_kernel_size": 0,
    "finger_release_refine": False,
    "finger_release_refine_kernel_size": 7,
    "finger_release_refine_dim": 16,
    "output_onset_prior": DEFAULT_ONSET_PRIOR,
    "output_offset_prior": DEFAULT_OFFSET_PRIOR,
    "output_frame_prior": DEFAULT_FRAME_PRIOR,
    "output_pedal_onset_prior": DEFAULT_PEDAL_ONSET_PRIOR,
    "output_pedal_offset_prior": DEFAULT_PEDAL_OFFSET_PRIOR,
    "output_pedal_frame_prior": DEFAULT_PEDAL_FRAME_PRIOR,
}


def validate_model_config(conf: Mapping[str, any]) -> None:
    """Validate structural invariants of a resolved model configuration."""
    backbone = str(conf.get("backbone", "transformer"))
    if backbone not in VALID_BACKBONES:
        raise ValueError(f"Unknown backbone {backbone!r}; expected one of {VALID_BACKBONES}")

    num_piano_keys = int(conf.get("num_piano_keys", NUM_PIANO_KEYS))
    if num_piano_keys != NUM_PIANO_KEYS:
        raise ValueError(
            f"num_piano_keys must be {NUM_PIANO_KEYS} to match the {PACKED_HEAD_DIM}-column "
            f"transcription ABI, got {num_piano_keys}"
        )

    num_pedal_channels = int(conf.get("num_pedal_channels", NUM_PEDAL_CHANNELS))
    if num_pedal_channels != NUM_PEDAL_CHANNELS:
        raise ValueError(
            f"num_pedal_channels must be {NUM_PEDAL_CHANNELS} to match the {PACKED_HEAD_DIM}-column "
            f"transcription ABI, got {num_pedal_channels}"
        )

    finger_release_head = conf.get("finger_release_head", False)
    if not isinstance(finger_release_head, bool):
        raise ValueError(f"finger_release_head must be a bool, got {finger_release_head!r}")

    raw_fb_k = conf.get("decoder_feedback_kernel_size", model_config["decoder_feedback_kernel_size"])
    if isinstance(raw_fb_k, bool) or not isinstance(raw_fb_k, numbers.Integral):
        raise ValueError(
            f"decoder_feedback_kernel_size must be an int (0 or odd >= 5), got {raw_fb_k!r}"
        )
    fb_k = int(raw_fb_k)
    if fb_k != 0 and (fb_k < 5 or fb_k % 2 == 0):
        raise ValueError(
            f"decoder_feedback_kernel_size must be 0 (disabled) or an odd integer >= 5, got {fb_k}"
        )

    finger_release_refine = conf.get("finger_release_refine", model_config["finger_release_refine"])
    if not isinstance(finger_release_refine, bool):
        raise ValueError(f"finger_release_refine must be a bool, got {finger_release_refine!r}")

    raw_ref_k = conf.get(
        "finger_release_refine_kernel_size", model_config["finger_release_refine_kernel_size"]
    )
    if isinstance(raw_ref_k, bool) or not isinstance(raw_ref_k, numbers.Integral):
        raise ValueError(
            f"finger_release_refine_kernel_size must be an odd int >= 3, got {raw_ref_k!r}"
        )
    ref_k = int(raw_ref_k)
    if ref_k < 3 or ref_k % 2 == 0:
        raise ValueError(
            f"finger_release_refine_kernel_size must be an odd integer >= 3, got {ref_k}"
        )

    raw_ref_dim = conf.get("finger_release_refine_dim", model_config["finger_release_refine_dim"])
    if isinstance(raw_ref_dim, bool) or not isinstance(raw_ref_dim, numbers.Integral):
        raise ValueError(
            f"finger_release_refine_dim must be an int >= 4, got {raw_ref_dim!r}"
        )
    ref_dim = int(raw_ref_dim)
    if ref_dim < 4:
        raise ValueError(f"finger_release_refine_dim must be an integer >= 4, got {ref_dim}")

    if finger_release_refine and not finger_release_head:
        raise ValueError("finger_release_refine=True requires finger_release_head=True")

    dual_axis_single_ffn = conf.get("dual_axis_single_ffn", model_config["dual_axis_single_ffn"])
    if not isinstance(dual_axis_single_ffn, bool):
        raise ValueError(f"dual_axis_single_ffn must be a bool, got {dual_axis_single_ffn!r}")

    if backbone != "dual-axis":
        if dual_axis_single_ffn:
            raise ValueError(
                f"dual_axis_single_ffn=True is only valid with backbone='dual-axis', got {backbone!r}"
            )
        if fb_k != 0:
            raise ValueError(
                f"decoder_feedback_kernel_size > 0 is only valid with backbone='dual-axis', got {backbone!r}"
            )
        if finger_release_refine:
            raise ValueError(
                f"finger_release_refine=True is only valid with backbone='dual-axis', got {backbone!r}"
            )

    if backbone == "dual-axis":
        resolve_config_attention_size(conf)
        dual_axis_dim = int(conf.get("dual_axis_dim", model_config["dual_axis_dim"]))
        dual_axis_layers = int(conf.get("num_dual_axis_layers", model_config["num_dual_axis_layers"]))
        if dual_axis_layers <= 0:
            raise ValueError(f"num_dual_axis_layers must be positive, got {dual_axis_layers}")
        raw_ffn_exp = conf.get("dual_axis_ffn_expansion", model_config["dual_axis_ffn_expansion"])
        if isinstance(raw_ffn_exp, bool):
            raise ValueError(f"dual_axis_ffn_expansion must be a positive float, got {raw_ffn_exp!r}")
        ffn_exp = float(raw_ffn_exp)
        if not (ffn_exp > 0.0) or ffn_exp == float("inf") or int(dual_axis_dim * ffn_exp) < 1:
            raise ValueError(
                f"dual_axis_ffn_expansion must be finite and > 0 (yielding intermediate_dim >= 1), got {raw_ffn_exp!r}"
            )
        dual_axis_version = int(conf.get("dual_axis_version", model_config["dual_axis_version"]))
        if dual_axis_version not in (1, 2):
            raise ValueError(f"dual_axis_version must be 1 or 2, got {dual_axis_version}")


def resolve_config_attention_size(conf: Mapping[str, any]) -> int:
    """Return the RoPE time-attention head dimension implied by a model config dict."""
    backbone = str(conf.get("backbone", "transformer"))
    if backbone not in VALID_BACKBONES:
        raise ValueError(f"Unknown backbone {backbone!r}; expected one of {VALID_BACKBONES}")
    if backbone == "dual-axis":
        dim = int(conf.get("dual_axis_dim", model_config["dual_axis_dim"]))
        heads = int(conf.get("dual_axis_heads", model_config["dual_axis_heads"]))
        if dim <= 0 or heads <= 0 or dim % heads != 0:
            raise ValueError(
                f"dual_axis_dim ({dim}) must be positive and divisible by dual_axis_heads ({heads})"
            )
        head_dim = dim // heads
        if head_dim % 2 != 0:
            raise ValueError(
                f"Dual-axis head_dim ({head_dim} = {dim} // {heads}) must be even for RoPE"
            )
        return head_dim
    return int(conf.get("attention_size", model_config["attention_size"]))

def get_model_metadata(conf: Optional[Dict[str, any]] = None):
    resolved_model = dict(model_config if conf is None else conf)
    if resolved_model.get("backbone") == "dual-axis" and "dual_axis_version" not in resolved_model:
        resolved_model["dual_axis_version"] = int(model_config["dual_axis_version"])
    metadata = {
        'model': resolved_model,
        'data_prep': get_data_prep_config(),
    }
    return metadata

def _split_key(key, num: int = 2):
    if key is None:
        return [ None ] * num
    else:
        return jax.random.split(key, num)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TranscriptionHeads:
    """Factored per-key (88) + sustain-pedal (3) outputs following Kong et al. / Onsets & Frames."""

    onset: Float[Array, "... 88"]
    offset: Float[Array, "... 88"]
    frame: Float[Array, "... 88"]
    velocity: Float[Array, "... 88"]
    pedal: Float[Array, "... 3"]  # [pedal_onset, pedal_offset, pedal_frame]
    key_frame: Optional[Float[Array, "... 88"]] = None
    key_offset: Optional[Float[Array, "... 88"]] = None

    def core_heads(self) -> "TranscriptionHeads":
        """Return only the 5 core v4-ABI heads without optional auxiliary key-release outputs."""
        return TranscriptionHeads(
            onset=self.onset,
            offset=self.offset,
            frame=self.frame,
            velocity=self.velocity,
            pedal=self.pedal,
        )

    def to_packed(self) -> Array:
        """Pack the 5 core heads along the last axis into shape `(..., 355)` for stitching/decoding."""
        return jnp.concatenate(
            [self.onset, self.offset, self.frame, self.velocity, self.pedal],
            axis=-1,
        )

    def to_packed_with_key_release(self) -> Array:
        """Pack the 5 core heads plus auxiliary `[key_offset(88), key_frame(88)]` into `(..., 531)`."""
        if self.key_offset is None or self.key_frame is None:
            raise ValueError("Auxiliary key_frame/key_offset heads are not populated on this TranscriptionHeads")
        return jnp.concatenate(
            [self.onset, self.offset, self.frame, self.velocity, self.pedal, self.key_offset, self.key_frame],
            axis=-1,
        )

    @classmethod
    def from_packed(cls, arr: Array) -> "TranscriptionHeads":
        """Unpack the five core heads from a packed model output."""
        if arr.ndim < 2 or arr.shape[-1] != PACKED_HEAD_DIM:
            raise ValueError(f"Expected packed output with last dim {PACKED_HEAD_DIM}, got {arr.shape}")
        return cls(
            onset=arr[..., ONSET_SLICE],
            offset=arr[..., OFFSET_SLICE],
            frame=arr[..., FRAME_SLICE],
            velocity=arr[..., VELOCITY_SLICE],
            pedal=arr[..., PEDAL_SLICE],
        )


def _linear_with_bias(
    in_features: int,
    out_features: int,
    bias_values: Array,
    key: Optional[jax.random.PRNGKey],
) -> eqx.nn.Linear:
    linear = eqx.nn.Linear(in_features=in_features, out_features=out_features, key=key)
    return eqx.tree_at(lambda layer: layer.bias, linear, bias_values.astype(linear.bias.dtype))


def _apply_head_linear(features: Array, head: eqx.nn.Linear) -> Array:
    """Apply a linear head as `x @ W.T + b` rather than `jax.vmap(linear)`.

    `vmap` lowers to `transpose(dot_general(W, x))`, and Core ML (macOS 26.6, CPU/ANE)
    drops the broadcast bias when several such matmul->transpose->add chains share
    one input, as these heads do. Numerically identical in JAX.
    """
    return features @ jnp.transpose(head.weight) + head.bias


class ConditionedDecoder(eqx.Module):
    """ANE-friendly onset/pedal-conditioned decoder for frame, offset, and velocity heads.

    Computes `onset` and `pedal` logits from the normalized Transformer hidden state `h`,
    concatenates `[h, stop_gradient(sigmoid(onset)), stop_gradient(sigmoid(pedal))]`,
    applies a static kernel_size=3 1D conv + LayerNorm + GELU + LayerScale (1e-2) residual
    block to produce `h_cond`, and predicts `frame`, `offset`, and `velocity` from `h_cond`.
    All output heads use explicit `x @ W.T + b` lowering for Core ML compatibility.
    """

    onset_head: eqx.nn.Linear
    offset_head: eqx.nn.Linear
    frame_head: eqx.nn.Linear
    velocity_head: eqx.nn.Linear
    pedal_head: eqx.nn.Linear
    norm: eqx.nn.LayerNorm
    cond_conv: eqx.nn.Conv1d
    cond_norm: eqx.nn.LayerNorm
    cond_gamma: Array
    key_frame_head: Optional[eqx.nn.Linear]
    key_offset_head: Optional[eqx.nn.Linear]

    def __init__(
        self,
        dim: int,
        onset_prior: float = DEFAULT_ONSET_PRIOR,
        offset_prior: float = DEFAULT_OFFSET_PRIOR,
        frame_prior: float = DEFAULT_FRAME_PRIOR,
        pedal_onset_prior: float = DEFAULT_PEDAL_ONSET_PRIOR,
        pedal_offset_prior: float = DEFAULT_PEDAL_OFFSET_PRIOR,
        pedal_frame_prior: float = DEFAULT_PEDAL_FRAME_PRIOR,
        finger_release_head: bool = False,
        key: Optional[jax.random.PRNGKey] = None,
    ):
        onset_key, offset_key, frame_key, velocity_key, pedal_key, cond_conv_key = _split_key(key, 6)

        self.onset_head = _linear_with_bias(
            dim,
            NUM_PIANO_KEYS,
            jnp.full((NUM_PIANO_KEYS,), prior_to_bias(onset_prior), dtype=jnp.float32),
            onset_key,
        )
        self.offset_head = _linear_with_bias(
            dim,
            NUM_PIANO_KEYS,
            jnp.full((NUM_PIANO_KEYS,), prior_to_bias(offset_prior), dtype=jnp.float32),
            offset_key,
        )
        self.frame_head = _linear_with_bias(
            dim,
            NUM_PIANO_KEYS,
            jnp.full((NUM_PIANO_KEYS,), prior_to_bias(frame_prior), dtype=jnp.float32),
            frame_key,
        )
        self.velocity_head = _linear_with_bias(
            dim,
            NUM_PIANO_KEYS,
            jnp.zeros((NUM_PIANO_KEYS,), dtype=jnp.float32),
            velocity_key,
        )
        pedal_biases = jnp.array(
            [
                prior_to_bias(pedal_onset_prior),
                prior_to_bias(pedal_offset_prior),
                prior_to_bias(pedal_frame_prior),
            ],
            dtype=jnp.float32,
        )
        self.pedal_head = _linear_with_bias(dim, NUM_PEDAL_CHANNELS, pedal_biases, pedal_key)
        self.norm = eqx.nn.LayerNorm(dim)

        cond_in_channels = dim + NUM_PIANO_KEYS + NUM_PEDAL_CHANNELS
        self.cond_conv = eqx.nn.Conv1d(
            in_channels=cond_in_channels,
            out_channels=dim,
            kernel_size=3,
            padding=1,
            key=cond_conv_key,
        )
        self.cond_norm = eqx.nn.LayerNorm(dim)
        self.cond_gamma = jnp.ones((dim,), dtype=jnp.float32) * 1e-2

        if finger_release_head:
            aux_key = None if key is None else jax.random.fold_in(key, 1)
            kf_key, ko_key = _split_key(aux_key, 2)
            self.key_frame_head = _linear_with_bias(
                dim,
                NUM_PIANO_KEYS,
                jnp.full((NUM_PIANO_KEYS,), prior_to_bias(frame_prior), dtype=jnp.float32),
                kf_key,
            )
            self.key_offset_head = _linear_with_bias(
                dim,
                NUM_PIANO_KEYS,
                jnp.full((NUM_PIANO_KEYS,), prior_to_bias(offset_prior), dtype=jnp.float32),
                ko_key,
            )
        else:
            self.key_frame_head = None
            self.key_offset_head = None

    def __call__(
        self,
        x,
        key: Optional[jax.random.PRNGKey] = None,
    ) -> Tuple[TranscriptionHeads, TranscriptionHeads]:
        h = jax.vmap(self.norm)(x.astype(jnp.float32)).astype(x.dtype)

        onset_logits = _apply_head_linear(h, self.onset_head)
        pedal_logits = _apply_head_linear(h, self.pedal_head)
        onset_probs = jax.nn.sigmoid(onset_logits)
        pedal_probs = jax.nn.sigmoid(pedal_logits)

        # Detach predicted onset/pedal probabilities (Onsets & Frames best practice) so dense
        # frame/offset/velocity gradients do not distort calibrated sparse onset/pedal heads,
        # while the shared trunk `h` continues to receive full joint gradients from all 5 heads.
        cond_in = jnp.concatenate(
            [
                h,
                jax.lax.stop_gradient(onset_probs).astype(h.dtype),
                jax.lax.stop_gradient(pedal_probs).astype(h.dtype),
            ],
            axis=-1,
        )
        refined = jnp.transpose(self.cond_conv(jnp.transpose(cond_in, (1, 0))), (1, 0))
        refined = jax.vmap(self.cond_norm)(refined.astype(jnp.float32)).astype(refined.dtype)
        refined = jax.nn.gelu(refined)
        h_cond = h + self.cond_gamma.astype(h.dtype) * refined

        offset_logits = _apply_head_linear(h_cond, self.offset_head)
        frame_logits = _apply_head_linear(h_cond, self.frame_head)
        velocity_logits = _apply_head_linear(h_cond, self.velocity_head)
        if self.key_frame_head is not None and self.key_offset_head is not None:
            key_frame_logits = _apply_head_linear(h_cond, self.key_frame_head)
            key_offset_logits = _apply_head_linear(h_cond, self.key_offset_head)
            key_frame_probs = jax.nn.sigmoid(key_frame_logits)
            key_offset_probs = jax.nn.sigmoid(key_offset_logits)
        else:
            key_frame_logits = None
            key_offset_logits = None
            key_frame_probs = None
            key_offset_probs = None

        logits = TranscriptionHeads(
            onset=onset_logits,
            offset=offset_logits,
            frame=frame_logits,
            velocity=velocity_logits,
            pedal=pedal_logits,
            key_frame=key_frame_logits,
            key_offset=key_offset_logits,
        )
        probs = TranscriptionHeads(
            onset=onset_probs,
            offset=jax.nn.sigmoid(offset_logits),
            frame=jax.nn.sigmoid(frame_logits),
            velocity=jax.nn.sigmoid(velocity_logits),
            pedal=pedal_probs,
            key_frame=key_frame_probs,
            key_offset=key_offset_probs,
        )
        return logits, probs


def _layer_norm_3d(norm: eqx.nn.LayerNorm, x: Array) -> Array:
    """Apply FP32 LayerNorm across the trailing channel axis of a 3D `(A, B, C)` tensor."""
    return jax.vmap(jax.vmap(norm))(x.astype(jnp.float32)).astype(x.dtype)


class DualAxisConditionedDecoder(eqx.Module):
    """ANE-friendly onset/pedal-conditioned per-key decoder for `(T, K=88, C)` dual-axis features.

    1. Predicts per-key `onset` logits `(T, 88)` and pooled `pedal` logits `(T, 3)` from `h`.
    2. Concatenates `[h, stop_gradient(sigmoid(onset))[..., None], broadcast(stop_gradient(sigmoid(pedal)))]`
       -> `(T, 88, C + 4)`.
    3. Applies a static temporal `Conv2d(k=(3, 1))` independently per key + FP32 LayerNorm
       + GELU + LayerScale (`1e-2`) residual to produce `h_cond: (T, 88, C)`.
    4. Predicts per-key `offset`, `frame`, and `velocity` logits from `h_cond` via explicit
       `x @ W.T + b` projections.
    """

    onset_head: eqx.nn.Linear
    offset_head: eqx.nn.Linear
    frame_head: eqx.nn.Linear
    velocity_head: eqx.nn.Linear
    pedal_head: eqx.nn.Linear
    norm: eqx.nn.LayerNorm
    pedal_conv: eqx.nn.Conv1d
    pedal_norm: eqx.nn.LayerNorm
    cond_conv: eqx.nn.Conv2d
    cond_norm: eqx.nn.LayerNorm
    cond_gamma: Array
    key_frame_head: Optional[eqx.nn.Linear]
    key_offset_head: Optional[eqx.nn.Linear]
    fb_conv: Optional[eqx.nn.Conv2d]
    key_refine_h_proj: Optional[eqx.nn.Linear]
    key_refine_fb_conv: Optional[eqx.nn.Conv2d]
    key_refine_norm: Optional[eqx.nn.LayerNorm]
    key_refine_head: Optional[eqx.nn.Linear]

    def __init__(
        self,
        dim: int,
        onset_prior: float = DEFAULT_ONSET_PRIOR,
        offset_prior: float = DEFAULT_OFFSET_PRIOR,
        frame_prior: float = DEFAULT_FRAME_PRIOR,
        pedal_onset_prior: float = DEFAULT_PEDAL_ONSET_PRIOR,
        pedal_offset_prior: float = DEFAULT_PEDAL_OFFSET_PRIOR,
        pedal_frame_prior: float = DEFAULT_PEDAL_FRAME_PRIOR,
        finger_release_head: bool = False,
        key: Optional[jax.random.PRNGKey] = None,
        *,
        decoder_feedback_kernel_size: int = 0,
        finger_release_refine: bool = False,
        finger_release_refine_kernel_size: int = 7,
        finger_release_refine_dim: int = 16,
    ):
        if isinstance(decoder_feedback_kernel_size, bool) or not isinstance(
            decoder_feedback_kernel_size, numbers.Integral
        ):
            raise ValueError(
                f"decoder_feedback_kernel_size must be an int (0 or odd >= 5), got {decoder_feedback_kernel_size!r}"
            )
        fb_k = int(decoder_feedback_kernel_size)
        if fb_k != 0 and (fb_k < 5 or fb_k % 2 == 0):
            raise ValueError(
                f"decoder_feedback_kernel_size must be 0 (disabled) or an odd integer >= 5, got {fb_k}"
            )
        if not isinstance(finger_release_head, bool):
            raise ValueError(f"finger_release_head must be a bool, got {finger_release_head!r}")
        if not isinstance(finger_release_refine, bool):
            raise ValueError(f"finger_release_refine must be a bool, got {finger_release_refine!r}")
        if finger_release_refine and not finger_release_head:
            raise ValueError("finger_release_refine=True requires finger_release_head=True")
        if isinstance(finger_release_refine_kernel_size, bool) or not isinstance(
            finger_release_refine_kernel_size, numbers.Integral
        ):
            raise ValueError(
                f"finger_release_refine_kernel_size must be an odd int >= 3, got {finger_release_refine_kernel_size!r}"
            )
        ref_k = int(finger_release_refine_kernel_size)
        if ref_k < 3 or ref_k % 2 == 0:
            raise ValueError(
                f"finger_release_refine_kernel_size must be an odd integer >= 3, got {ref_k}"
            )
        if isinstance(finger_release_refine_dim, bool) or not isinstance(
            finger_release_refine_dim, numbers.Integral
        ):
            raise ValueError(
                f"finger_release_refine_dim must be an int >= 4, got {finger_release_refine_dim!r}"
            )
        ref_dim = int(finger_release_refine_dim)
        if ref_dim < 4:
            raise ValueError(f"finger_release_refine_dim must be an integer >= 4, got {ref_dim}")

        if key is None:
            key = jax.random.PRNGKey(0)
        (
            onset_key,
            offset_key,
            frame_key,
            velocity_key,
            pedal_key,
            pedal_conv_key,
            cond_conv_key,
        ) = _split_key(key, 7)

        self.onset_head = _linear_with_bias(
            dim,
            1,
            jnp.full((1,), prior_to_bias(onset_prior), dtype=jnp.float32),
            onset_key,
        )
        self.offset_head = _linear_with_bias(
            dim,
            1,
            jnp.full((1,), prior_to_bias(offset_prior), dtype=jnp.float32),
            offset_key,
        )
        self.frame_head = _linear_with_bias(
            dim,
            1,
            jnp.full((1,), prior_to_bias(frame_prior), dtype=jnp.float32),
            frame_key,
        )
        self.velocity_head = _linear_with_bias(
            dim,
            1,
            jnp.zeros((1,), dtype=jnp.float32),
            velocity_key,
        )
        pedal_biases = jnp.array(
            [
                prior_to_bias(pedal_onset_prior),
                prior_to_bias(pedal_offset_prior),
                prior_to_bias(pedal_frame_prior),
            ],
            dtype=jnp.float32,
        )
        self.pedal_head = _linear_with_bias(dim, NUM_PEDAL_CHANNELS, pedal_biases, pedal_key)
        self.norm = eqx.nn.LayerNorm(dim)

        self.pedal_conv = eqx.nn.Conv1d(
            in_channels=2 * dim,
            out_channels=dim,
            kernel_size=3,
            padding=1,
            key=pedal_conv_key,
        )
        self.pedal_norm = eqx.nn.LayerNorm(dim)

        cond_in_channels = dim + 1 + NUM_PEDAL_CHANNELS
        self.cond_conv = eqx.nn.Conv2d(
            in_channels=cond_in_channels,
            out_channels=dim,
            kernel_size=(3, 1),
            stride=(1, 1),
            padding=((1, 1), (0, 0)),
            key=cond_conv_key,
        )
        self.cond_norm = eqx.nn.LayerNorm(dim)
        self.cond_gamma = jnp.ones((dim,), dtype=jnp.float32) * 1e-2

        if finger_release_head:
            kf_key, ko_key = _split_key(jax.random.fold_in(key, 1), 2)
            self.key_frame_head = _linear_with_bias(
                dim,
                1,
                jnp.full((1,), prior_to_bias(frame_prior), dtype=jnp.float32),
                kf_key,
            )
            self.key_offset_head = _linear_with_bias(
                dim,
                1,
                jnp.full((1,), prior_to_bias(offset_prior), dtype=jnp.float32),
                ko_key,
            )
        else:
            self.key_frame_head = None
            self.key_offset_head = None

        if fb_k > 0:
            # Use domain-separated fold_in tags outside the legacy 7-way split (0..6) and tag 1.
            fb_conv_key = jax.random.fold_in(key, 102)
            fb_conv = eqx.nn.Conv2d(
                in_channels=1 + NUM_PEDAL_CHANNELS,
                out_channels=dim,
                kernel_size=(fb_k, 1),
                stride=(1, 1),
                padding=((fb_k // 2, fb_k // 2), (0, 0)),
                use_bias=False,
                key=fb_conv_key,
            )
            self.fb_conv = eqx.tree_at(
                lambda layer: layer.weight,
                fb_conv,
                jnp.zeros_like(fb_conv.weight),
            )
        else:
            self.fb_conv = None

        if finger_release_refine:
            ref_h_key, ref_fb_key, ref_head_key = _split_key(jax.random.fold_in(key, 103), 3)
            self.key_refine_h_proj = eqx.nn.Linear(
                in_features=dim,
                out_features=ref_dim,
                use_bias=False,
                key=ref_h_key,
            )
            self.key_refine_fb_conv = eqx.nn.Conv2d(
                in_channels=3 + NUM_PEDAL_CHANNELS,
                out_channels=ref_dim,
                kernel_size=(ref_k, 1),
                stride=(1, 1),
                padding=((ref_k // 2, ref_k // 2), (0, 0)),
                use_bias=False,
                key=ref_fb_key,
            )
            self.key_refine_norm = eqx.nn.LayerNorm(ref_dim)
            refine_head = eqx.nn.Linear(
                in_features=ref_dim,
                out_features=2,
                use_bias=True,
                key=ref_head_key,
            )
            self.key_refine_head = eqx.tree_at(
                lambda layer: (layer.weight, layer.bias),
                refine_head,
                (jnp.zeros_like(refine_head.weight), jnp.zeros_like(refine_head.bias)),
            )
        else:
            self.key_refine_h_proj = None
            self.key_refine_fb_conv = None
            self.key_refine_norm = None
            self.key_refine_head = None

    def __call__(
        self,
        x: Float[Array, "frames keys dim"],
        key: Optional[jax.random.PRNGKey] = None,
    ) -> Tuple[TranscriptionHeads, TranscriptionHeads]:
        h = _layer_norm_3d(self.norm, x)

        onset_logits = _apply_head_linear(h, self.onset_head)[..., 0]

        h_pool = jnp.concatenate([jnp.mean(h, axis=1), jnp.max(h, axis=1)], axis=-1)
        p = jnp.transpose(self.pedal_conv(jnp.transpose(h_pool, (1, 0))), (1, 0))
        p = jax.vmap(self.pedal_norm)(p.astype(jnp.float32)).astype(p.dtype)
        p = jax.nn.gelu(p)
        pedal_logits = _apply_head_linear(p, self.pedal_head)

        onset_probs = jax.nn.sigmoid(onset_logits)
        pedal_probs = jax.nn.sigmoid(pedal_logits)

        num_frames, num_keys, _ = h.shape
        pedal_bcast = jnp.broadcast_to(
            jax.lax.stop_gradient(pedal_probs)[:, None, :],
            (num_frames, num_keys, NUM_PEDAL_CHANNELS),
        ).astype(h.dtype)
        onset_detached = jax.lax.stop_gradient(onset_probs)[..., None].astype(h.dtype)
        fb_in = jnp.concatenate([onset_detached, pedal_bcast], axis=-1)
        cond_in = jnp.concatenate([h, fb_in], axis=-1)
        # Per-key temporal Conv2d(k=(3, 1)): (C+4, T, K) -> (C, T, K) -> (T, K, C)
        cond_pre = self.cond_conv(jnp.transpose(cond_in, (2, 0, 1)))
        if self.fb_conv is not None:
            # Accumulate parallel branches in FP32 before FP32 LayerNorm to prevent FP16 sum overflow
            cond_pre = cond_pre.astype(jnp.float32) + self.fb_conv(
                jnp.transpose(fb_in, (2, 0, 1))
            ).astype(jnp.float32)
        refined = jnp.transpose(cond_pre, (1, 2, 0))
        refined = _layer_norm_3d(self.cond_norm, refined).astype(h.dtype)
        refined = jax.nn.gelu(refined)
        h_cond = h + self.cond_gamma.astype(h.dtype) * refined

        offset_logits = _apply_head_linear(h_cond, self.offset_head)[..., 0]
        frame_logits = _apply_head_linear(h_cond, self.frame_head)[..., 0]
        velocity_logits = _apply_head_linear(h_cond, self.velocity_head)[..., 0]
        offset_probs = jax.nn.sigmoid(offset_logits)
        frame_probs = jax.nn.sigmoid(frame_logits)

        has_refine = any(
            m is not None
            for m in (
                self.key_refine_h_proj,
                self.key_refine_fb_conv,
                self.key_refine_norm,
                self.key_refine_head,
            )
        )
        if self.key_frame_head is not None and self.key_offset_head is not None:
            key_frame_logits = _apply_head_linear(h_cond, self.key_frame_head)[..., 0]
            key_offset_logits = _apply_head_linear(h_cond, self.key_offset_head)[..., 0]
            if has_refine:
                if (
                    self.key_refine_h_proj is None
                    or self.key_refine_fb_conv is None
                    or self.key_refine_norm is None
                    or self.key_refine_head is None
                ):
                    raise ValueError(
                        "DualAxisConditionedDecoder has partially populated key_refine_* modules"
                    )
                refine_fb_in = jnp.concatenate(
                    [
                        onset_detached,
                        jax.lax.stop_gradient(frame_probs)[..., None].astype(h.dtype),
                        jax.lax.stop_gradient(offset_probs)[..., None].astype(h.dtype),
                        pedal_bcast,
                    ],
                    axis=-1,
                )
                refine_h = h @ jnp.transpose(self.key_refine_h_proj.weight)
                refine_fb = jnp.transpose(
                    self.key_refine_fb_conv(jnp.transpose(refine_fb_in, (2, 0, 1))),
                    (1, 2, 0),
                )
                # Accumulate parallel streams in FP32 before FP32 LayerNorm to prevent FP16 sum overflow
                refine_sum = refine_h.astype(jnp.float32) + refine_fb.astype(jnp.float32)
                refine_stream = _layer_norm_3d(self.key_refine_norm, refine_sum).astype(h.dtype)
                refine_stream = jax.nn.gelu(refine_stream)
                refine_delta = _apply_head_linear(refine_stream, self.key_refine_head)
                # Accumulate residual logits in FP32 so finite FP16/BF16 head + delta never overflow to inf
                key_frame_logits = key_frame_logits.astype(jnp.float32) + refine_delta[
                    ..., 0
                ].astype(jnp.float32)
                key_offset_logits = key_offset_logits.astype(jnp.float32) + refine_delta[
                    ..., 1
                ].astype(jnp.float32)
            key_frame_probs = jax.nn.sigmoid(key_frame_logits).astype(h.dtype)
            key_offset_probs = jax.nn.sigmoid(key_offset_logits).astype(h.dtype)
        else:
            if has_refine:
                raise ValueError(
                    "DualAxisConditionedDecoder has key_refine_* modules without key_frame_head/key_offset_head"
                )
            key_frame_logits = None
            key_offset_logits = None
            key_frame_probs = None
            key_offset_probs = None

        logits = TranscriptionHeads(
            onset=onset_logits,
            offset=offset_logits,
            frame=frame_logits,
            velocity=velocity_logits,
            pedal=pedal_logits,
            key_frame=key_frame_logits,
            key_offset=key_offset_logits,
        )
        probs = TranscriptionHeads(
            onset=onset_probs,
            offset=offset_probs,
            frame=frame_probs,
            velocity=jax.nn.sigmoid(velocity_logits),
            pedal=pedal_probs,
            key_frame=key_frame_probs,
            key_offset=key_offset_probs,
        )
        return logits, probs

class FeedForwardBlock(eqx.Module):
    attention_to_intermediate_proj: eqx.nn.Linear
    intermediate_to_attention_proj: eqx.nn.Linear
    dropout: eqx.nn.Dropout

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        dropout_rate: float,
        key: jax.random.PRNGKey,
    ):
        attention_to_intermediate_key, intermediate_to_attention_key = _split_key(key, 2)
        self.attention_to_intermediate_proj = eqx.nn.Linear(
            in_features=hidden_dim,
            out_features=2 * intermediate_dim,  # x2 due to the glu-like activation
            key=attention_to_intermediate_key,
        )
        self.intermediate_to_attention_proj = eqx.nn.Linear(
            in_features=intermediate_dim,
            out_features=hidden_dim,
            key=intermediate_to_attention_key,
        )

        self.dropout = eqx.nn.Dropout(dropout_rate)

    def __call__(
        self,
        inputs: Float[Array, "attention_size"],
        enable_dropout: bool = False,
        key: Optional[jax.random.PRNGKey] = None,
    ) -> Float[Array, "attention_size"]:
        x = self.attention_to_intermediate_proj(inputs)
        x1, x2 = jnp.split(x, 2, axis=-1)
        h = jax.nn.gelu(x1) * x2  # GLU-like activation with gelu instead of silu

        output = self.intermediate_to_attention_proj(h)
        inference = self.dropout.inference or (not enable_dropout)
        output = self.dropout(output, inference=inference, key=key)
        return output


VALID_ATTENTION_IMPLEMENTATIONS: Tuple[str, ...] = ("auto", "xla", "cudnn")
VALID_FREQ_ATTENTION_IMPLEMENTATIONS: Tuple[str, ...] = ("auto", "xla", "cudnn", "pallas")
VALID_REMAT_MODES: Tuple[str, ...] = ("off", "full", "freq_only")


def normalize_remat_mode(remat: bool | str | None) -> str:
    """Normalize transformer rematerialization option to ``'off'``, ``'full'``, or ``'freq_only'``.

    Preserves full backward compatibility with legacy boolean ``remat_transformer`` callers
    (``False -> 'off'``, ``True -> 'full'``) while supporting selective frequency-attention
    rematerialization (``'freq_only'``).
    """
    if remat is None or remat is False:
        return "off"
    if remat is True:
        return "full"
    if isinstance(remat, str):
        norm = remat.strip().lower()
        if norm in VALID_REMAT_MODES:
            return norm
    raise ValueError(
        f"Unknown remat mode {remat!r}; expected bool or one of {VALID_REMAT_MODES}"
    )


def _is_cuda_backend(backend: Optional[str] = None) -> bool:
    """Return True only when targeting an NVIDIA CUDA GPU backend (never CPU/TPU/ROCm)."""
    if backend is not None:
        return str(backend).lower() in ("gpu", "cuda")
    if jax.default_backend() != "gpu":
        return False
    try:
        devices = jax.devices()
    except Exception:
        return False
    if not devices:
        return False
    kind = str(getattr(devices[0], "device_kind", "")).lower()
    if any(tok in kind for tok in ("rocm", "amd", "radeon", "instinct", "metal", "apple")):
        return False
    return True


def resolve_attention_implementation(
    requested: Optional[str],
    dtype: jnp.dtype,
    head_dim: int,
    *,
    unroll: bool = False,
    backend: Optional[str] = None,
) -> Optional[str]:
    """Resolve ``jax.nn.dot_product_attention`` ``implementation`` safely across backends/export.

    - ``"xla"`` or ``None``: portable XLA lowering (always used for CPU, FP32, and CoreML export).
    - ``"cudnn"``: explicitly requests cuDNN FlashAttention (forced to ``"xla"`` when ``unroll=True``).
    - ``"auto"``: selects ``"cudnn"`` only when NOT unrolling/exporting, running on a CUDA GPU backend,
      using ``bfloat16``/``float16``, and ``head_dim`` is a multiple of 8 in ``[8, 128]``; otherwise
      falls back cleanly to ``None`` (XLA).
    """
    if requested is None:
        return None
    if requested not in VALID_ATTENTION_IMPLEMENTATIONS:
        raise ValueError(
            f"Unknown attention_implementation {requested!r}; "
            f"expected one of {VALID_ATTENTION_IMPLEMENTATIONS}"
        )
    if requested == "xla":
        return "xla"
    if unroll:
        return "xla" if requested == "cudnn" else None
    if requested == "cudnn":
        return "cudnn" if _is_cuda_backend(backend) else "xla"
    if not _is_cuda_backend(backend):
        return None
    if dtype not in (jnp.bfloat16, jnp.float16):
        return None
    if not (8 <= int(head_dim) <= 128 and int(head_dim) % 8 == 0):
        return None
    return "cudnn"


def resolve_freq_attention_implementation(
    requested: Optional[str],
    dtype: jnp.dtype,
    head_dim: int,
    seq_len: int = NUM_PIANO_KEYS,
    *,
    unroll: bool = False,
    attention_implementation: Optional[str] = "auto",
    backend: Optional[str] = None,
) -> str:
    """Resolve biased frequency-attention implementation (``'xla'``, ``'cudnn'``, or ``'pallas'``).

    - Always validates ``requested`` before applying export/backend safety overrides.
    - Forces literal ``'xla'`` for export (``unroll=True``), explicit ``attention_implementation='xla'``,
      non-CUDA backends, or ``float16`` (which uses FP32-promoted XLA attention).
    - ``'auto'`` resolves to ``'xla'``, which Phase 2 RTX 5090 benchmarks confirmed is the fastest
      default at ``minibatch_size=2`` (676.9 ms/step vs 706.6 ms Pallas / 707.5 ms cuDNN, keeping
      ``88x88`` scores hot in L2 cache). Explicit ``'pallas'`` (fastest at ``mb=4/8``) and
      ``'cudnn'`` (lowest VRAM) remain available via ``--freq-attention-impl``.
    - On CUDA, ``'pallas'`` supports BF16 for ``seq_len <= 128`` and FP32 for ``seq_len <= 64``
      (guarding against 128 KiB > 99 KiB SM 12.0 shared-memory overflow on consumer Blackwell).
    """
    eff_req = "auto" if requested is None else requested
    if eff_req not in VALID_FREQ_ATTENTION_IMPLEMENTATIONS:
        raise ValueError(
            f"Unknown freq_attention_implementation {requested!r}; "
            f"expected one of {VALID_FREQ_ATTENTION_IMPLEMENTATIONS}"
        )
    if eff_req == "xla" or unroll or attention_implementation == "xla":
        return "xla"
    if not _is_cuda_backend(backend):
        return "xla"
    if dtype == jnp.float16:
        return "xla"
    if eff_req == "auto":
        return "xla"
    if eff_req == "cudnn":
        if (
            dtype == jnp.bfloat16
            and 8 <= int(head_dim) <= 128
            and int(head_dim) % 8 == 0
            and int(seq_len) % 2 == 0
        ):
            return "cudnn"
        return "xla"
    if eff_req == "pallas":
        if dtype == jnp.bfloat16 and 1 <= int(seq_len) <= 128 and 1 <= int(head_dim) <= 128:
            return "pallas"
        if dtype == jnp.float32 and 1 <= int(seq_len) <= 64 and 1 <= int(head_dim) <= 64:
            return "pallas"
        return "xla"
    return "xla"


def probe_cudnn_attention_available(
    head_dim: int = 64,
    dtype: jnp.dtype = jnp.bfloat16,
    *,
    backend: Optional[str] = None,
) -> bool:
    """Compile a tiny forward+backward cuDNN attention probe to verify backend/driver support.

    Returns ``False`` (logging a clear warning on lowering/compile failure) so callers using
    ``attention_implementation="auto"`` can safely fall back to ``"xla"`` before compiling
    the full training graph.
    """
    resolved = resolve_attention_implementation(
        "auto", dtype, head_dim, unroll=False, backend=backend
    )
    if resolved != "cudnn":
        return False

    q = jax.ShapeDtypeStruct((1, 16, 1, int(head_dim)), dtype)
    k = jax.ShapeDtypeStruct((1, 16, 1, int(head_dim)), dtype)
    v = jax.ShapeDtypeStruct((1, 16, 1, int(head_dim)), dtype)

    @jax.jit
    def _probe_fwd_bwd(q_in, k_in, v_in):
        def _loss(qq, kk, vv):
            out = jax.nn.dot_product_attention(
                qq, kk, vv, is_causal=False, implementation="cudnn"
            )
            return jnp.sum(out.astype(jnp.float32))

        return jax.value_and_grad(_loss, argnums=(0, 1, 2))(q_in, k_in, v_in)

    try:
        _probe_fwd_bwd.lower(q, k, v).compile()
        return True
    except Exception as exc:
        print(
            f"WARNING: cuDNN FlashAttention lowering/compilation probe failed "
            f"(dtype={dtype}, head_dim={head_dim}): {exc}. Falling back to XLA attention."
        )
        return False


def resolve_training_attention_implementation(
    requested: Optional[str],
    dtype: jnp.dtype,
    head_dim: int,
    *,
    backend: Optional[str] = None,
) -> str:
    """Resolve training attention implementation (``'auto'``, ``'xla'``, or ``'cudnn'``) to a concrete backend.

    When ``requested == 'auto'``, probes actual cuDNN forward+backward lowering/compilation so
    unsupported GPU/CUDA/cuDNN environments cleanly fall back to ``'xla'`` instead of crashing.
    """
    if requested is None or requested == "xla":
        return "xla"
    if requested not in VALID_ATTENTION_IMPLEMENTATIONS:
        raise ValueError(
            f"Unknown attention_implementation {requested!r}; "
            f"expected one of {VALID_ATTENTION_IMPLEMENTATIONS}"
        )
    if requested == "cudnn":
        return "cudnn"
    if probe_cudnn_attention_available(head_dim=head_dim, dtype=dtype, backend=backend):
        return "cudnn"
    return "xla"


_CUDNN_INFERENCE_DISABLED_KEYS: set[Tuple[int, str, str]] = set()


@lru_cache(maxsize=32)
def _probe_cudnn_inference_cached(head_dim: int, dtype_name: str, active_backend: str) -> bool:
    dtype = jnp.dtype(dtype_name)
    resolved = resolve_attention_implementation(
        "auto", dtype, head_dim, unroll=False, backend=active_backend
    )
    if resolved != "cudnn":
        return False

    q = jax.ShapeDtypeStruct((1, 16, 1, int(head_dim)), dtype)
    k = jax.ShapeDtypeStruct((1, 16, 1, int(head_dim)), dtype)
    v = jax.ShapeDtypeStruct((1, 16, 1, int(head_dim)), dtype)

    @jax.jit
    def _probe_fwd(q_in, k_in, v_in):
        return jax.nn.dot_product_attention(
            q_in, k_in, v_in, is_causal=False, implementation="cudnn"
        )

    try:
        _probe_fwd.lower(q, k, v).compile()
        return True
    except Exception as exc:
        print(
            f"WARNING: cuDNN FlashAttention inference probe failed "
            f"(dtype={dtype}, head_dim={head_dim}): {exc}. Falling back to XLA attention."
        )
        return False


def disable_cudnn_inference_fallback(
    head_dim: int,
    dtype: jnp.dtype,
    *,
    backend: Optional[str] = None,
) -> None:
    """Record that cuDNN inference failed for ``(head_dim, dtype, backend)`` so future calls use XLA."""
    active_backend = jax.default_backend() if backend is None else str(backend)
    _CUDNN_INFERENCE_DISABLED_KEYS.add((int(head_dim), jnp.dtype(dtype).name, active_backend))


def probe_cudnn_inference_available(
    head_dim: int = 64,
    dtype: jnp.dtype = jnp.bfloat16,
    *,
    backend: Optional[str] = None,
) -> bool:
    """Compile a tiny forward-only cuDNN attention probe (cached per backend/dtype/head_dim)."""
    active_backend = jax.default_backend() if backend is None else str(backend)
    key = (int(head_dim), jnp.dtype(dtype).name, active_backend)
    if key in _CUDNN_INFERENCE_DISABLED_KEYS:
        return False
    return _probe_cudnn_inference_cached(*key)


def resolve_eval_attention_implementation(
    requested: Optional[str],
    dtype: jnp.dtype,
    head_dim: int,
    *,
    backend: Optional[str] = None,
) -> str:
    """Resolve inference attention implementation (``'auto'``, ``'xla'``, or ``'cudnn'``) safely."""
    if requested is None or requested == "xla":
        return "xla"
    if requested not in VALID_ATTENTION_IMPLEMENTATIONS:
        raise ValueError(
            f"Unknown attention_implementation {requested!r}; "
            f"expected one of {VALID_ATTENTION_IMPLEMENTATIONS}"
        )
    if requested == "cudnn":
        return "cudnn"
    if probe_cudnn_inference_available(head_dim=head_dim, dtype=dtype, backend=backend):
        return "cudnn"
    return "xla"


class SelfAttention(eqx.Module, strict=True):
    query_proj: eqx.nn.Linear
    key_proj: eqx.nn.Linear
    value_proj: eqx.nn.Linear
    output_proj: eqx.nn.Linear
    dropout: eqx.nn.Dropout

    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)

    def __init__(
        self,
        input_size: int,
        output_size: int,
        num_heads: int,
        head_dim: int,
        dropout_rate: float = 0.0,
        inference: bool = False,
        *,
        key: Optional[PRNGKeyArray] = None,
    ):
        if key is None:
            key = jax.random.PRNGKey(0)
        q_key, k_key, v_key, out_key = _split_key(key, 4)

        self.query_proj = eqx.nn.Linear(
            input_size,
            num_heads * head_dim,
            key=q_key,
            use_bias=False,
        )
        self.key_proj = eqx.nn.Linear(
            input_size,
            num_heads * head_dim,
            key=k_key,
            use_bias=False,
        )
        self.value_proj = eqx.nn.Linear(
            input_size,
            num_heads * head_dim,
            key=v_key,
            use_bias=False,
        )
        self.output_proj = eqx.nn.Linear(
            num_heads * head_dim,
            output_size,
            key=out_key,
            use_bias=False,
        )
        self.dropout = eqx.nn.Dropout(dropout_rate, inference=inference)

        self.num_heads = num_heads
        self.head_dim = head_dim

    @jax.named_scope("kapper.SelfAttention")
    def __call__(
        self,
        inputs: Float[Array, "q_seq hidden_dim"],
        rope_freqs: RopeFreqs,
        *,
        key: Optional[PRNGKeyArray] = None,
        enable_dropout: bool = False,
        attention_implementation: Optional[str] = "auto",
        unroll: bool = False,
    ) -> Float[Array, "q_seq o_size"]:
        query_seq_length, _ = inputs.shape

        query_heads = calculate_rope(self._project(self.query_proj, inputs), rope_freqs)
        key_heads = calculate_rope(self._project(self.key_proj, inputs), rope_freqs)
        value_heads = self._project(self.value_proj, inputs)

        resolved_impl = resolve_attention_implementation(
            attention_implementation,
            query_heads.dtype,
            self.head_dim,
            unroll=unroll,
        )

        # Upcast float16 Q/K/V to float32 for attention numerical stability and so
        # XLA CPU / portable jax.export don't fail on unsupported F16_F16_F32 dot_general.
        # bfloat16 and float32 pass straight through (preserving native BF16 Flash/cuDNN).
        if query_heads.dtype == jnp.float16:
            fp32_impl = None if resolved_impl == "cudnn" else resolved_impl
            attn = jax.nn.dot_product_attention(
                query_heads.astype(jnp.float32),
                key_heads.astype(jnp.float32),
                value_heads.astype(jnp.float32),
                is_causal=False,
                implementation=fp32_impl,
            ).astype(inputs.dtype)
        elif resolved_impl == "cudnn" and attention_implementation == "auto":
            try:
                attn = jax.nn.dot_product_attention(
                    query_heads,
                    key_heads,
                    value_heads,
                    is_causal=False,
                    implementation="cudnn",
                )
            except (NotImplementedError, RuntimeError):
                attn = jax.nn.dot_product_attention(
                    query_heads,
                    key_heads,
                    value_heads,
                    is_causal=False,
                    implementation=None,
                )
        else:
            attn = jax.nn.dot_product_attention(
                query_heads,
                key_heads,
                value_heads,
                is_causal=False,
                implementation=resolved_impl,
            )
        attn = attn.reshape(query_seq_length, self.num_heads * self.head_dim)

        output = jax.vmap(self.output_proj)(attn)
        inference = self.dropout.inference or (not enable_dropout)
        return self.dropout(output, inference=inference, key=key)

    def _project(self, proj, x):
        seq_length, _ = x.shape
        projection = jax.vmap(proj)(x)
        return projection.reshape(seq_length, self.num_heads, self.head_dim)


class TransformerLayer(eqx.Module):
    attention_norm: eqx.nn.LayerNorm
    attention_block: SelfAttention
    feed_forward_norm: eqx.nn.LayerNorm
    feed_forward_block: FeedForwardBlock

    def __init__(
        self,
        input_size: int,
        attention_size: int,
        intermediate_size: int,
        num_heads: int,
        dropout_rate: float,
        key: Optional[jax.random.PRNGKey] = None,
    ):
        self_attention_key, feed_forward_key = _split_key(key, 2)

        self.attention_block = SelfAttention(
            input_size=input_size,
            output_size=input_size,
            head_dim=attention_size,
            num_heads=num_heads,
            dropout_rate=dropout_rate,
            key=self_attention_key,
        )
        self.attention_norm = eqx.nn.LayerNorm(input_size)

        self.feed_forward_block = FeedForwardBlock(
            hidden_dim=input_size,
            intermediate_dim=intermediate_size,
            dropout_rate=dropout_rate,
            key=feed_forward_key,
        )
        self.feed_forward_norm = eqx.nn.LayerNorm(input_size)

    def __call__(
        self,
        inputs: Float[Array, "seq_len attention_size"],
        rope_freqs: RopeFreqs,
        enable_dropout: bool = False,
        key: Optional[jax.random.PRNGKey] = None,
        *,
        attention_implementation: Optional[str] = "auto",
        unroll: bool = False,
    ) -> Float[Array, "seq_len attention_size"]:
        encoder_attention_key, feed_forward_key = _split_key(key, num=2)

        r = self.attention_block(
            inputs=jax.vmap(self.attention_norm)(inputs.astype(jnp.float32)).astype(inputs.dtype),
            rope_freqs=rope_freqs,
            enable_dropout=enable_dropout,
            key=encoder_attention_key,
            attention_implementation=attention_implementation,
            unroll=unroll,
        )

        h = inputs + r
        normalized_h = jax.vmap(self.feed_forward_norm)(h.astype(jnp.float32)).astype(h.dtype)
        use_ffn_dropout = enable_dropout and (not self.feed_forward_block.dropout.inference)
        if use_ffn_dropout:
            feed_forward_keys = _split_key(feed_forward_key, num=h.shape[0])
            r = jax.vmap(self.feed_forward_block, in_axes=(0, None, 0))(
                normalized_h, enable_dropout, feed_forward_keys,
            )
        else:
            r = jax.vmap(self.feed_forward_block, in_axes=(0, None))(
                normalized_h, False,
            )
        return h + r


class TransformerStack(eqx.Module):
    layers: TransformerLayer
    num_layers: int = eqx.field(static=True)

    def __init__(
        self,
        input_size: int,
        num_layers: int,
        attention_size: int,
        intermediate_size: int,
        num_heads: int,
        dropout_rate: float,
        key: Optional[jax.random.PRNGKey] = None,
    ):
        self.num_layers = num_layers

        def make_layer(layer_key):
            return TransformerLayer(
                input_size=input_size,
                attention_size=attention_size,
                intermediate_size=intermediate_size,
                num_heads=num_heads,
                dropout_rate=dropout_rate,
                key=layer_key,
            )

        keys = _split_key(key, num=num_layers)
        self.layers = eqx.filter_vmap(make_layer)(keys)

    def __call__(
        self,
        inputs: Float[Array, "frames attention_size"],
        rope_freqs: RopeFreqs,
        enable_dropout: bool = False,
        key: Optional[jax.random.PRNGKey] = None,
        *,
        unroll: bool = False,
        remat: bool | str = False,
        attention_implementation: Optional[str] = "auto",
        freq_attention_implementation: Optional[str] = "auto",
    ) -> Float[Array, "seq_len attention_size"]:
        remat_mode = normalize_remat_mode(remat)
        if freq_attention_implementation is not None and freq_attention_implementation not in VALID_FREQ_ATTENTION_IMPLEMENTATIONS:
            raise ValueError(
                f"Unknown freq_attention_implementation {freq_attention_implementation!r}; "
                f"expected one of {VALID_FREQ_ATTENTION_IMPLEMENTATIONS}"
            )
        dynamic_layers, static_layer = eqx.partition(self.layers, eqx.is_inexact_array)

        if key is None:
            layer_keys = None
        else:
            layer_keys = jnp.stack(_split_key(key, num=self.num_layers))

        if unroll:
            x = inputs
            for i in range(self.num_layers):
                dynamic_layer = jax.tree_util.tree_map(lambda a: a[i], dynamic_layers)
                layer_key = None if layer_keys is None else layer_keys[i]
                layer = eqx.combine(dynamic_layer, static_layer)
                x = layer(
                    x,
                    rope_freqs=rope_freqs,
                    enable_dropout=enable_dropout,
                    key=layer_key,
                    attention_implementation=attention_implementation,
                    unroll=True,
                )
            return x

        def _scan_body(x, spec):
            dynamic_layer, layer_key = spec
            layer = eqx.combine(dynamic_layer, static_layer)
            return (
                layer(
                    x,
                    rope_freqs=rope_freqs,
                    enable_dropout=enable_dropout,
                    key=layer_key,
                    attention_implementation=attention_implementation,
                    unroll=False,
                ),
                None,
            )

        f = (
            jax.checkpoint(
                _scan_body,
                policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
            )
            if remat_mode == "full"
            else _scan_body
        )

        output, _ = jax.lax.scan(f, inputs, (dynamic_layers, layer_keys))

        return output


class BatchedSelfAttention(eqx.Module, strict=True):
    """ANE- and cuDNN-FlashAttention-friendly multi-head self-attention on `(batch, seq, dim)`.

    Operates natively on 3D `(B_axis, S, C)` tensors (e.g. `(T=250, K=88, C)` for
    frequency attention or `(K=88, T=250, C)` for time attention). When `rope_freqs` is
    provided (time axis), applies RoPE along `S`. Under training `vmap`, JAX/cuDNN fuses
    `B_train * B_axis` into a single FlashAttention kernel launch; on CoreML export
    (`attention_implementation="xla"`), lowers cleanly to static `stablehlo.dot_general`.
    """

    query_proj: eqx.nn.Linear
    key_proj: eqx.nn.Linear
    value_proj: eqx.nn.Linear
    output_proj: eqx.nn.Linear
    dropout: eqx.nn.Dropout

    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)

    def __init__(
        self,
        input_size: int,
        output_size: int,
        num_heads: int,
        head_dim: int,
        dropout_rate: float = 0.0,
        inference: bool = False,
        *,
        key: Optional[PRNGKeyArray] = None,
    ):
        if key is None:
            key = jax.random.PRNGKey(0)
        q_key, k_key, v_key, out_key = _split_key(key, 4)
        self.query_proj = eqx.nn.Linear(
            input_size, num_heads * head_dim, key=q_key, use_bias=False
        )
        self.key_proj = eqx.nn.Linear(
            input_size, num_heads * head_dim, key=k_key, use_bias=False
        )
        self.value_proj = eqx.nn.Linear(
            input_size, num_heads * head_dim, key=v_key, use_bias=False
        )
        self.output_proj = eqx.nn.Linear(
            num_heads * head_dim, output_size, key=out_key, use_bias=False
        )
        self.dropout = eqx.nn.Dropout(dropout_rate, inference=inference)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)

    def _project_qkv(self, x: Array) -> Tuple[Array, Array, Array]:
        batch_len, seq_len, _ = x.shape
        w_qkv = jnp.concatenate(
            [self.query_proj.weight, self.key_proj.weight, self.value_proj.weight],
            axis=0,
        )
        q_flat, k_flat, v_flat = jnp.split(x @ jnp.transpose(w_qkv), 3, axis=-1)
        shape = (batch_len, seq_len, self.num_heads, self.head_dim)
        return q_flat.reshape(shape), k_flat.reshape(shape), v_flat.reshape(shape)

    @jax.named_scope("kapper.BatchedSelfAttention")
    def __call__(
        self,
        inputs: Float[Array, "batch seq hidden_dim"],
        rope_freqs: Optional[RopeFreqs] = None,
        *,
        attn_bias: Optional[Array] = None,
        key: Optional[PRNGKeyArray] = None,
        enable_dropout: bool = False,
        attention_implementation: Optional[str] = "auto",
        freq_attention_implementation: Optional[str] = "auto",
        remat_attention: bool = False,
        unroll: bool = False,
    ) -> Float[Array, "batch seq o_size"]:
        batch_len, seq_len, _ = inputs.shape

        query_heads, key_heads, value_heads = self._project_qkv(inputs)

        if rope_freqs is not None:
            query_heads = jax.vmap(calculate_rope, in_axes=(0, None))(query_heads, rope_freqs)
            key_heads = jax.vmap(calculate_rope, in_axes=(0, None))(key_heads, rope_freqs)

        resolved_impl = resolve_attention_implementation(
            attention_implementation,
            query_heads.dtype,
            self.head_dim,
            unroll=unroll,
        )

        if attn_bias is not None:
            biased_impl = resolve_freq_attention_implementation(
                freq_attention_implementation,
                query_heads.dtype,
                self.head_dim,
                seq_len,
                unroll=unroll,
                attention_implementation=attention_implementation,
            )

            if query_heads.dtype == jnp.float16:
                fp32_impl = "xla" if unroll else (None if resolved_impl == "cudnn" else resolved_impl)
                bias_fp32 = attn_bias.astype(jnp.float32)

                def _fp16_biased_core(q, k, v, b):
                    return jax.nn.dot_product_attention(
                        q.astype(jnp.float32),
                        k.astype(jnp.float32),
                        v.astype(jnp.float32),
                        bias=b,
                        is_causal=False,
                        implementation=fp32_impl,
                    ).astype(inputs.dtype)

                core_fn = (
                    jax.checkpoint(_fp16_biased_core)
                    if (remat_attention and not unroll)
                    else _fp16_biased_core
                )
                attn = core_fn(query_heads, key_heads, value_heads, bias_fp32)
            elif biased_impl == "pallas":
                from freq_attention_pallas import pallas_biased_attention

                bias_typed = attn_bias.astype(query_heads.dtype)
                attn = pallas_biased_attention(
                    query_heads,
                    key_heads,
                    value_heads,
                    bias_typed,
                )
            else:
                bias_typed = attn_bias.astype(query_heads.dtype)
                dpa_impl = biased_impl  # "xla" or "cudnn"

                def _biased_core(q, k, v, b):
                    return jax.nn.dot_product_attention(
                        q,
                        k,
                        v,
                        bias=b,
                        is_causal=False,
                        implementation=dpa_impl,
                    )

                core_fn = (
                    jax.checkpoint(_biased_core)
                    if (remat_attention and not unroll)
                    else _biased_core
                )
                attn = core_fn(query_heads, key_heads, value_heads, bias_typed)
        elif query_heads.dtype == jnp.float16:
            fp32_impl = None if resolved_impl == "cudnn" else resolved_impl
            attn = jax.nn.dot_product_attention(
                query_heads.astype(jnp.float32),
                key_heads.astype(jnp.float32),
                value_heads.astype(jnp.float32),
                bias=None,
                is_causal=False,
                implementation=fp32_impl,
            ).astype(inputs.dtype)
        elif resolved_impl == "cudnn" and attention_implementation == "auto":
            try:
                attn = jax.nn.dot_product_attention(
                    query_heads,
                    key_heads,
                    value_heads,
                    is_causal=False,
                    implementation="cudnn",
                )
            except (NotImplementedError, RuntimeError):
                attn = jax.nn.dot_product_attention(
                    query_heads,
                    key_heads,
                    value_heads,
                    is_causal=False,
                    implementation=None,
                )
        else:
            attn = jax.nn.dot_product_attention(
                query_heads,
                key_heads,
                value_heads,
                bias=None,
                is_causal=False,
                implementation=resolved_impl,
            )

        attn = attn.reshape(batch_len, seq_len, self.num_heads * self.head_dim)
        output = attn @ jnp.transpose(self.output_proj.weight)
        inference = self.dropout.inference or (not enable_dropout)
        return self.dropout(output, inference=inference, key=key)


class DualAxisFeedForward(eqx.Module):
    """GeGLU feed-forward block operating directly on 3D `(A, B, C)` tensors via `x @ W.T + b`."""

    in_proj: eqx.nn.Linear
    out_proj: eqx.nn.Linear
    dropout: eqx.nn.Dropout

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        dropout_rate: float,
        key: Optional[PRNGKeyArray] = None,
    ):
        if key is None:
            key = jax.random.PRNGKey(0)
        k1, k2 = _split_key(key, 2)
        self.in_proj = eqx.nn.Linear(hidden_dim, 2 * intermediate_dim, key=k1)
        self.out_proj = eqx.nn.Linear(intermediate_dim, hidden_dim, key=k2)
        self.dropout = eqx.nn.Dropout(dropout_rate)

    def __call__(
        self,
        inputs: Float[Array, "a b hidden_dim"],
        enable_dropout: bool = False,
        key: Optional[PRNGKeyArray] = None,
    ) -> Float[Array, "a b hidden_dim"]:
        x = inputs @ jnp.transpose(self.in_proj.weight) + self.in_proj.bias
        x1, x2 = jnp.split(x, 2, axis=-1)
        h = jax.nn.gelu(x1) * x2
        out = h @ jnp.transpose(self.out_proj.weight) + self.out_proj.bias
        inference = self.dropout.inference or (not enable_dropout)
        return self.dropout(out, inference=inference, key=key)


def _attn_res_prepare(v: Array, query_matrix: Array, theta: Array) -> Tuple[Array, Array]:
    """Normalize a depth value with overflow-safe max-rescaled RMSNorm and bounded channel gain.

    Computes:
        scale  = max(max_c |x_c|, 1e-2)
        z      = x / scale
        u      = z * rsqrt(mean(z^2) + (1e-2 / scale)^2)
        logits = matmul(u, query_matrix.T)
        gain   = 1.0 + 0.5 * tanh(theta)      in (0.5, 1.5)
        value  = (u * gain).astype(v.dtype)

    Each depth representation `v_k` is normalized once for both downstream query dot products
    and cached values, bounding cached value RMS <= 1.5 while keeping finite gradients on exact
    zeros and preventing FP16/BF16 overflow on large activations.
    """
    x = v.astype(jnp.float32)
    eps = jnp.asarray(1e-2, dtype=jnp.float32)
    scale = jnp.maximum(jnp.max(jnp.abs(x), axis=-1, keepdims=True), eps)
    z = x / scale
    u = z * jax.lax.rsqrt(
        jnp.mean(z * z, axis=-1, keepdims=True) + jnp.square(eps / scale)
    )
    logits = jnp.matmul(u, query_matrix.astype(jnp.float32).T)
    gain = jnp.asarray(1.0, dtype=jnp.float32) + jnp.asarray(0.5, dtype=jnp.float32) * jnp.tanh(
        theta.astype(jnp.float32)
    )
    value = (u * gain).astype(v.dtype)
    return value, logits


def _attn_res_weighted_sum(values: Tuple[Array, ...], logits_stack: Array) -> Array:
    """Apply FP32 softmax over depth logits and accumulate weighted depth values in FP32 without 5D stacks."""
    weights = jax.nn.softmax(logits_stack, axis=0)
    acc = weights[0, ..., None] * values[0].astype(jnp.float32)
    for j in range(1, len(values)):
        acc = acc + weights[j, ..., None] * values[j].astype(jnp.float32)
    return acc.astype(values[0].dtype)


def _attn_res_mix(
    values: Tuple[Array, ...],
    query: Array,
    value_gains: Optional[Tuple[Array, ...]] = None,
) -> Array:
    """Depth-wise Normalized Attention Residuals (Norm-AttnRes) mixing over prior depth representations.

    Computes per-(frame, key) softmax weights over max-rescaled RMS-normalized depth sources,
    applying bounded per-depth/per-channel learned gains `1.0 + 0.5 * tanh(theta_i)` to the
    normalized cached values:
        u_i            = RMSNorm_safe(v_i, eps=1e-2)
        alpha_i(t, k)  = softmax_i( dot(u_i[t, k], query) )
        val_i          = u_i * (1.0 + 0.5 * tanh(theta_i))
        out[t, k]      = sum_i alpha_i(t, k) * val_i[t, k]
    Zero-initialized `query = 0` yields uniform convex weights `1 / len(values)`,
    and zero-initialized `theta_i = 0` yields unit gain `1.0`.
    """
    q_mat = query[None, :]
    if value_gains is None:
        thetas = tuple(jnp.zeros((values[0].shape[-1],), dtype=jnp.float32) for _ in values)
    else:
        if len(value_gains) != len(values):
            raise ValueError(
                f"Expected {len(values)} value_gains to match values, got {len(value_gains)}"
            )
        thetas = value_gains
    prepared = [_attn_res_prepare(v, q_mat, theta) for v, theta in zip(values, thetas)]
    norm_values = tuple(val for val, _ in prepared)
    logits = jnp.stack([lg[..., 0] for _, lg in prepared], axis=0)
    return _attn_res_weighted_sum(norm_values, logits)


class DualAxisLayer(eqx.Module):
    """Single Dual-Axis Transformer block: Frequency Attention + FFN, then Time Attention + FFN.

    - Frequency Attention runs across the `K=88` piano keys per frame `(T, K, C)` with an optional
      learned per-head relative-interval attention bias (`freq_rel_bias[h, i - j + K - 1]`)
      capturing translation-invariant harmonic overtones and musical intervals.
    - Time Attention runs across the `T=250` frames per key `(K, T, C)` with RoPE along time
      so each key tracks its onset -> sustain -> release trajectory.
    """

    freq_attn_norm: eqx.nn.LayerNorm
    freq_attn: BatchedSelfAttention
    freq_rel_bias: Optional[Array]
    freq_ffn_norm: Optional[eqx.nn.LayerNorm]
    freq_ffn: Optional[DualAxisFeedForward]
    time_attn_norm: eqx.nn.LayerNorm
    time_attn: BatchedSelfAttention
    time_ffn_norm: eqx.nn.LayerNorm
    time_ffn: DualAxisFeedForward
    num_keys: int = eqx.field(static=True)

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        head_dim: int,
        intermediate_dim: int,
        dropout_rate: float,
        key: Optional[PRNGKeyArray] = None,
        *,
        num_keys: int = NUM_PIANO_KEYS,
        use_freq_rel_bias: bool = True,
        single_ffn: bool = False,
    ):
        if key is None:
            key = jax.random.PRNGKey(0)
        k_fa, k_ff, k_ta, k_tf = _split_key(key, 4)
        self.num_keys = int(num_keys)
        self.freq_attn_norm = eqx.nn.LayerNorm(hidden_dim)
        self.freq_attn = BatchedSelfAttention(
            input_size=hidden_dim,
            output_size=hidden_dim,
            num_heads=num_heads,
            head_dim=head_dim,
            dropout_rate=dropout_rate,
            key=k_fa,
        )
        self.freq_rel_bias = (
            jnp.zeros((int(num_heads), 2 * self.num_keys - 1), dtype=jnp.float32)
            if use_freq_rel_bias
            else None
        )
        if single_ffn:
            self.freq_ffn_norm = None
            self.freq_ffn = None
        else:
            self.freq_ffn_norm = eqx.nn.LayerNorm(hidden_dim)
            self.freq_ffn = DualAxisFeedForward(
                hidden_dim=hidden_dim,
                intermediate_dim=intermediate_dim,
                dropout_rate=dropout_rate,
                key=k_ff,
            )
        self.time_attn_norm = eqx.nn.LayerNorm(hidden_dim)
        self.time_attn = BatchedSelfAttention(
            input_size=hidden_dim,
            output_size=hidden_dim,
            num_heads=num_heads,
            head_dim=head_dim,
            dropout_rate=dropout_rate,
            key=k_ta,
        )
        self.time_ffn_norm = eqx.nn.LayerNorm(hidden_dim)
        self.time_ffn = DualAxisFeedForward(
            hidden_dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            dropout_rate=dropout_rate,
            key=k_tf,
        )

    def __call__(
        self,
        inputs: Float[Array, "frames keys hidden_dim"],
        rope_freqs: RopeFreqs,
        enable_dropout: bool = False,
        key: Optional[PRNGKeyArray] = None,
        *,
        attention_implementation: Optional[str] = "auto",
        freq_attention_implementation: Optional[str] = "auto",
        remat_freq_attn: bool = False,
        unroll: bool = False,
        return_delta: bool = False,
    ) -> Float[Array, "frames keys hidden_dim"]:
        if inputs.shape[1] != self.num_keys:
            raise ValueError(
                f"DualAxisLayer expected key axis of size {self.num_keys}, got {inputs.shape[1]}"
            )
        k_fa, k_ff, k_ta, k_tf = _split_key(key, 4)

        # 1. Frequency Attention (with optional relative semitone interval bias) + FFN over (T, K, C)
        freq_bias: Optional[Array] = None
        if self.freq_rel_bias is not None:
            key_idx = jnp.arange(self.num_keys, dtype=jnp.int32)
            rel_idx = (key_idx[:, None] - key_idx[None, :]) + (self.num_keys - 1)
            freq_bias = self.freq_rel_bias[:, rel_idx][None, :, :, :]

        d_fa = self.freq_attn(
            _layer_norm_3d(self.freq_attn_norm, inputs),
            rope_freqs=None,
            attn_bias=freq_bias,
            enable_dropout=enable_dropout,
            key=k_fa,
            attention_implementation=attention_implementation,
            freq_attention_implementation=freq_attention_implementation,
            remat_attention=remat_freq_attn,
            unroll=unroll,
        )
        h = inputs + d_fa
        d_ff: Optional[Array] = None
        if self.freq_ffn is not None:
            if self.freq_ffn_norm is None:
                raise ValueError("DualAxisLayer.freq_ffn is set without freq_ffn_norm")
            d_ff = self.freq_ffn(
                _layer_norm_3d(self.freq_ffn_norm, h),
                enable_dropout=enable_dropout,
                key=k_ff,
            )
            h = h + d_ff
        elif self.freq_ffn_norm is not None:
            raise ValueError("DualAxisLayer.freq_ffn_norm is set without freq_ffn")

        # 2. Time Attention (with RoPE) + FFN over (K, T, C)
        h_kt = jnp.transpose(h, (1, 0, 2))
        d_ta = self.time_attn(
            _layer_norm_3d(self.time_attn_norm, h_kt),
            rope_freqs=rope_freqs,
            enable_dropout=enable_dropout,
            key=k_ta,
            attention_implementation=attention_implementation,
            unroll=unroll,
        )
        h_kt = h_kt + d_ta
        d_tf = self.time_ffn(
            _layer_norm_3d(self.time_ffn_norm, h_kt),
            enable_dropout=enable_dropout,
            key=k_tf,
        )
        if return_delta:
            # Accumulate branch deltas directly in FP32 to prevent BF16/FP16 cancellation on small updates
            delta_freq = (
                d_fa.astype(jnp.float32)
                if d_ff is None
                else d_fa.astype(jnp.float32) + d_ff.astype(jnp.float32)
            )
            delta_time = jnp.transpose(
                d_ta.astype(jnp.float32) + d_tf.astype(jnp.float32), (1, 0, 2)
            )
            return (delta_freq + delta_time).astype(inputs.dtype)
        return jnp.transpose(h_kt + d_tf, (1, 0, 2))


class DualAxisTransformerStack(eqx.Module):
    """Stack of `num_layers` DualAxisLayers with 88-key positional embeddings and Norm-AttnRes.

    Version 2 (default) uses Normalized depth-wise Attention Residuals (`depth_attn_queries` +
    bounded per-depth/per-channel `depth_attn_value_gains`) over the stem representation `v_0`
    and each layer delta `v_1..v_L`, plus per-head relative semitone frequency bias
    (`freq_rel_bias`). Version 1 preserves legacy residual checkpoint compatibility. Supports
    per-layer `jax.checkpoint` (`remat=True`, including depth mixers) for memory-efficient
    training and `unroll=True` for static loop-free CoreML/StableHLO export.
    """

    freq_pos_emb: Array
    layers: DualAxisLayer
    depth_attn_queries: Optional[Tuple[Array, ...]]
    depth_attn_value_gains: Optional[Tuple[Array, ...]]
    num_layers: int = eqx.field(static=True)
    num_keys: int = eqx.field(static=True)
    hidden_dim: int = eqx.field(static=True)
    dual_axis_version: int = eqx.field(static=True)

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        intermediate_dim: int,
        dropout_rate: float,
        num_keys: int = NUM_PIANO_KEYS,
        key: Optional[PRNGKeyArray] = None,
        *,
        dual_axis_version: int = 2,
        single_ffn: bool = False,
    ):
        self.num_layers = int(num_layers)
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        self.num_keys = int(num_keys)
        self.hidden_dim = int(hidden_dim)
        self.dual_axis_version = int(dual_axis_version)
        if self.dual_axis_version not in (1, 2):
            raise ValueError(f"dual_axis_version must be 1 or 2, got {self.dual_axis_version}")
        if not isinstance(single_ffn, bool):
            raise ValueError(f"single_ffn must be a bool, got {single_ffn!r}")
        use_v2 = self.dual_axis_version >= 2

        if key is None:
            key = jax.random.PRNGKey(0)
        pos_key, layers_key = _split_key(key, 2)
        self.freq_pos_emb = (
            jax.random.normal(pos_key, (self.num_keys, self.hidden_dim), dtype=jnp.float32)
            * 0.02
        )

        def make_layer(layer_key):
            return DualAxisLayer(
                hidden_dim=self.hidden_dim,
                num_heads=num_heads,
                head_dim=head_dim,
                intermediate_dim=intermediate_dim,
                dropout_rate=dropout_rate,
                key=layer_key,
                num_keys=self.num_keys,
                use_freq_rel_bias=use_v2,
                single_ffn=single_ffn,
            )

        keys = _split_key(layers_key, num=self.num_layers)
        self.layers = eqx.filter_vmap(make_layer)(keys)
        # 1D zero-initialized depth queries and value gains for v2 (None for legacy v1 checkpoints);
        # kept outside eqx.filter_vmap so every 1D leaf routes to AdamW (weight_decay=0.0).
        self.depth_attn_queries = (
            tuple(jnp.zeros((self.hidden_dim,), dtype=jnp.float32) for _ in range(self.num_layers))
            if use_v2
            else None
        )
        self.depth_attn_value_gains = (
            tuple(
                jnp.zeros((self.hidden_dim,), dtype=jnp.float32)
                for _ in range(self.num_layers + 1)
            )
            if use_v2
            else None
        )

    def __call__(
        self,
        inputs: Float[Array, "frames keys hidden_dim"],
        rope_freqs: RopeFreqs,
        enable_dropout: bool = False,
        key: Optional[PRNGKeyArray] = None,
        *,
        unroll: bool = False,
        remat: bool | str = False,
        attention_implementation: Optional[str] = "auto",
        freq_attention_implementation: Optional[str] = "auto",
    ) -> Float[Array, "frames keys hidden_dim"]:
        remat_mode = "off" if unroll else normalize_remat_mode(remat)
        if freq_attention_implementation is not None and freq_attention_implementation not in VALID_FREQ_ATTENTION_IMPLEMENTATIONS:
            raise ValueError(
                f"Unknown freq_attention_implementation {freq_attention_implementation!r}; "
                f"expected one of {VALID_FREQ_ATTENTION_IMPLEMENTATIONS}"
            )
        use_full_remat = remat_mode == "full"
        use_freq_remat = remat_mode == "freq_only"

        v0 = inputs + self.freq_pos_emb[None, :, :].astype(inputs.dtype)
        dynamic_layers, static_layer = eqx.partition(self.layers, eqx.is_inexact_array)

        if key is None:
            layer_keys = None
        else:
            layer_keys = jnp.stack(_split_key(key, num=self.num_layers))

        # Legacy v1 residual stack (exact compatibility with pre-v2 checkpoints)
        if self.depth_attn_queries is None:
            if unroll:
                x = v0
                for i in range(self.num_layers):
                    dynamic_layer = jax.tree_util.tree_map(lambda a: a[i], dynamic_layers)
                    layer_key = None if layer_keys is None else layer_keys[i]
                    layer = eqx.combine(dynamic_layer, static_layer)
                    x = layer(
                        x,
                        rope_freqs=rope_freqs,
                        enable_dropout=enable_dropout,
                        key=layer_key,
                        attention_implementation=attention_implementation,
                        freq_attention_implementation=freq_attention_implementation,
                        remat_freq_attn=False,
                        unroll=True,
                    )
                return x

            def _scan_body(carry, spec):
                dynamic_layer, layer_key = spec
                layer = eqx.combine(dynamic_layer, static_layer)
                return (
                    layer(
                        carry,
                        rope_freqs=rope_freqs,
                        enable_dropout=enable_dropout,
                        key=layer_key,
                        attention_implementation=attention_implementation,
                        freq_attention_implementation=freq_attention_implementation,
                        remat_freq_attn=use_freq_remat,
                        unroll=False,
                    ),
                    None,
                )

            f = (
                jax.checkpoint(
                    _scan_body,
                    policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
                )
                if use_full_remat
                else _scan_body
            )
            output, _ = jax.lax.scan(f, v0, (dynamic_layers, layer_keys))
            return output

        # Version 2: Norm-AttnRes depth mixing + per-layer checkpointing (incl. mixers when remat='full')
        if (
            self.depth_attn_value_gains is None
            or len(self.depth_attn_value_gains) != self.num_layers + 1
        ):
            raise ValueError(
                f"DualAxisTransformerStack v2 requires {self.num_layers + 1} "
                f"depth_attn_value_gains leaves, got {None if self.depth_attn_value_gains is None else len(self.depth_attn_value_gains)}"
            )

        def _run_layer(dynamic_layer, h_in, layer_key):
            layer = eqx.combine(dynamic_layer, static_layer)
            return layer(
                h_in,
                rope_freqs=rope_freqs,
                enable_dropout=enable_dropout,
                key=layer_key,
                attention_implementation=attention_implementation,
                freq_attention_implementation=freq_attention_implementation,
                remat_freq_attn=use_freq_remat,
                unroll=unroll,
                return_delta=True,
            )

        layer_fn = (
            jax.checkpoint(
                _run_layer,
                policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
            )
            if use_full_remat
            else _run_layer
        )
        prepare_fn = (
            jax.checkpoint(_attn_res_prepare)
            if use_full_remat
            else _attn_res_prepare
        )
        mix_fn = (
            jax.checkpoint(_attn_res_weighted_sum)
            if use_full_remat
            else _attn_res_weighted_sum
        )

        # Normalize each depth value once for both cached values (bounded RMS <= 1.5) and downstream
        # queries (`query_matrix[i:]` for layer `i`'s delta), avoiding dead upper-triangle query dots
        # and zero 5D FP32 activation stacks while preserving the raw `v0` bypass into layer 0.
        query_matrix = jnp.stack(self.depth_attn_queries, axis=0)  # (L, C)
        v0_val, v0_logits = prepare_fn(v0, query_matrix, self.depth_attn_value_gains[0])
        depth_values: list[Array] = [v0_val]
        depth_logits: list[Tuple[int, Array]] = [(0, v0_logits)]
        for i in range(self.num_layers):
            if i == 0:
                h_in = v0
            else:
                q_idx = i - 1
                logits_i = jnp.stack(
                    [dl[..., q_idx - offset] for offset, dl in depth_logits],
                    axis=0,
                )
                h_in = mix_fn(tuple(depth_values), logits_i)
            dynamic_layer = jax.tree_util.tree_map(lambda a: a[i], dynamic_layers)
            layer_key = None if layer_keys is None else layer_keys[i]
            delta = layer_fn(dynamic_layer, h_in, layer_key)
            delta_val, delta_logits = prepare_fn(
                delta, query_matrix[i:], self.depth_attn_value_gains[i + 1]
            )
            depth_values.append(delta_val)
            depth_logits.append((i, delta_logits))

        final_q_idx = self.num_layers - 1
        final_logits = jnp.stack(
            [dl[..., final_q_idx - offset] for offset, dl in depth_logits],
            axis=0,
        )
        return mix_fn(tuple(depth_values), final_logits)


class OutputSequenceGenerator(eqx.Module):
    stem_type: str = eqx.field(static=True)
    backbone_type: str = eqx.field(static=True)
    dft_stem: DFTStem | MultiResDFTStem | HarmonicMultiResDFTStem
    transformer: TransformerStack | DualAxisTransformerStack
    decoder: ConditionedDecoder | DualAxisConditionedDecoder

    def __init__(
        self,
        conf: Dict[str, any],
        key: Optional[jax.random.PRNGKey] = None,
    ):
        validate_model_config(conf)
        if key is None:
            key = jax.random.PRNGKey(0)
        self.backbone_type = str(conf.get("backbone", "transformer"))
        dft_cfg = resolve_dft_config(conf)
        self.stem_type = dft_cfg["stem"]
        # Keep initialization reproducible for existing DFT configurations.
        _, dft_key, _, decoder_key, _, transformer_key = jax.random.split(key, 6)

        is_dual_axis = self.backbone_type == "dual-axis"
        num_piano_keys = int(conf.get("num_piano_keys", NUM_PIANO_KEYS))
        if is_dual_axis:
            dual_axis_dim = int(conf.get("dual_axis_dim", model_config["dual_axis_dim"]))
            dual_axis_heads = int(conf.get("dual_axis_heads", model_config["dual_axis_heads"]))
            dual_axis_head_dim = resolve_config_attention_size(conf)
            dual_axis_layers = int(conf.get("num_dual_axis_layers", model_config["num_dual_axis_layers"]))
            dual_axis_ffn_exp = float(conf.get("dual_axis_ffn_expansion", model_config["dual_axis_ffn_expansion"]))
            dual_axis_dropout = float(conf.get("dual_axis_dropout_rate", model_config["dual_axis_dropout_rate"]))
            dual_axis_max_down = int(
                conf.get("dual_axis_max_freq_downsamples", model_config["dual_axis_max_freq_downsamples"])
            )
            stem_out_dim = dual_axis_dim
        else:
            stem_out_dim = conf.get("transformer_hidden_dim", model_config["transformer_hidden_dim"])

        if self.stem_type == "dft-harmonic":
            self.dft_stem = HarmonicMultiResDFTStem(
                sample_rate=dft_cfg["sample_rate"],
                long_n_fft=dft_cfg["n_fft"],
                short_n_fft=dft_cfg["short_n_fft"],
                hop_length=dft_cfg["hop_length"],
                base_bins=dft_cfg["harmonic_base_bins"],
                bins_per_octave=dft_cfg["harmonic_bins_per_octave"],
                fmin=dft_cfg["fmin"],
                fmax=dft_cfg["fmax"],
                log_scale=dft_cfg["log_scale"],
                contrast_scale=dft_cfg["harmonic_contrast_scale"],
                floor_frames=dft_cfg["harmonic_floor_frames"],
                floor_tau=dft_cfg["harmonic_floor_tau"],
                contrast_margin=dft_cfg["harmonic_contrast_margin"],
                mono=dft_cfg["mono"],
                backbone_channels=dft_cfg["backbone_channels"],
                out_dim=stem_out_dim,
                sdd_rate=conf["sdd_rate"],
                preserve_freq=is_dual_axis,
                out_freq_tokens=num_piano_keys,
                max_freq_downsamples=dual_axis_max_down if is_dual_axis else 2,
                key=dft_key,
            )
        elif self.stem_type == "dft-multires":
            self.dft_stem = MultiResDFTStem(
                sample_rate=dft_cfg["sample_rate"],
                long_n_fft=dft_cfg["n_fft"],
                short_n_fft=dft_cfg["short_n_fft"],
                hop_length=dft_cfg["hop_length"],
                long_n_bins=dft_cfg["n_bins"],
                short_n_bins=dft_cfg["short_n_bins"],
                fmin=dft_cfg["fmin"],
                fmax=dft_cfg["fmax"],
                filterbank=dft_cfg["filterbank"],
                log_scale=dft_cfg["log_scale"],
                mono=dft_cfg["mono"],
                backbone_channels=dft_cfg["backbone_channels"],
                out_dim=stem_out_dim,
                sdd_rate=conf["sdd_rate"],
                fuse_channels=is_dual_axis,
                preserve_freq=is_dual_axis,
                out_freq_tokens=num_piano_keys,
                max_freq_downsamples=dual_axis_max_down if is_dual_axis else 2,
                key=dft_key,
            )
        else:
            self.dft_stem = DFTStem(
                sample_rate=dft_cfg["sample_rate"],
                n_fft=dft_cfg["n_fft"],
                hop_length=dft_cfg["hop_length"],
                n_bins=dft_cfg["n_bins"],
                fmin=dft_cfg["fmin"],
                fmax=dft_cfg["fmax"],
                filterbank=dft_cfg["filterbank"],
                log_scale=dft_cfg["log_scale"],
                mono=dft_cfg["mono"],
                backbone_channels=dft_cfg["backbone_channels"],
                out_dim=stem_out_dim,
                sdd_rate=conf["sdd_rate"],
                preserve_freq=is_dual_axis,
                out_freq_tokens=num_piano_keys,
                max_freq_downsamples=dual_axis_max_down if is_dual_axis else 2,
                key=dft_key,
            )
        if is_dual_axis:
            dual_axis_version = int(
                conf.get("dual_axis_version", model_config["dual_axis_version"])
            )
            dual_axis_single_ffn = bool(
                conf.get("dual_axis_single_ffn", model_config["dual_axis_single_ffn"])
            )
            self.transformer = DualAxisTransformerStack(
                hidden_dim=dual_axis_dim,
                num_layers=dual_axis_layers,
                num_heads=dual_axis_heads,
                head_dim=dual_axis_head_dim,
                intermediate_dim=int(dual_axis_dim * dual_axis_ffn_exp),
                dropout_rate=dual_axis_dropout,
                num_keys=num_piano_keys,
                key=transformer_key,
                dual_axis_version=dual_axis_version,
                single_ffn=dual_axis_single_ffn,
            )
            self.decoder = DualAxisConditionedDecoder(
                stem_out_dim,
                onset_prior=conf.get("output_onset_prior", DEFAULT_ONSET_PRIOR),
                offset_prior=conf.get("output_offset_prior", DEFAULT_OFFSET_PRIOR),
                frame_prior=conf.get("output_frame_prior", DEFAULT_FRAME_PRIOR),
                pedal_onset_prior=conf.get("output_pedal_onset_prior", DEFAULT_PEDAL_ONSET_PRIOR),
                pedal_offset_prior=conf.get("output_pedal_offset_prior", DEFAULT_PEDAL_OFFSET_PRIOR),
                pedal_frame_prior=conf.get("output_pedal_frame_prior", DEFAULT_PEDAL_FRAME_PRIOR),
                finger_release_head=bool(conf.get("finger_release_head", False)),
                decoder_feedback_kernel_size=int(
                    conf.get(
                        "decoder_feedback_kernel_size",
                        model_config["decoder_feedback_kernel_size"],
                    )
                ),
                finger_release_refine=bool(
                    conf.get("finger_release_refine", model_config["finger_release_refine"])
                ),
                finger_release_refine_kernel_size=int(
                    conf.get(
                        "finger_release_refine_kernel_size",
                        model_config["finger_release_refine_kernel_size"],
                    )
                ),
                finger_release_refine_dim=int(
                    conf.get(
                        "finger_release_refine_dim",
                        model_config["finger_release_refine_dim"],
                    )
                ),
                key=decoder_key,
            )
        else:
            self.transformer = TransformerStack(
                input_size=stem_out_dim,
                num_layers=conf["num_transformer_layers"],
                attention_size=conf["attention_size"],
                intermediate_size=int(stem_out_dim * conf["transformer_hidden_expansion"]),
                num_heads=conf["num_transformer_heads"],
                dropout_rate=conf["transformer_dropout_rate"],
                key=transformer_key,
            )
            self.decoder = ConditionedDecoder(
                stem_out_dim,
                onset_prior=conf.get("output_onset_prior", DEFAULT_ONSET_PRIOR),
                offset_prior=conf.get("output_offset_prior", DEFAULT_OFFSET_PRIOR),
                frame_prior=conf.get("output_frame_prior", DEFAULT_FRAME_PRIOR),
                pedal_onset_prior=conf.get("output_pedal_onset_prior", DEFAULT_PEDAL_ONSET_PRIOR),
                pedal_offset_prior=conf.get("output_pedal_offset_prior", DEFAULT_PEDAL_OFFSET_PRIOR),
                pedal_frame_prior=conf.get("output_pedal_frame_prior", DEFAULT_PEDAL_FRAME_PRIOR),
                finger_release_head=bool(conf.get("finger_release_head", False)),
                key=decoder_key,
            )

    def __call__(
        self,
        samples: Float[Array, "frame_seq_len frame_size"],
        state,
        rope_freqs: RopeFreqs,
        key: Optional[jax.random.PRNGKey] = None,
        enable_dropout: bool = False,
        *,
        unroll_transformer: bool = False,
        remat_transformer: bool | str = False,
        use_fft_stft: Optional[bool] = None,
        attention_implementation: Optional[str] = "auto",
        freq_attention_implementation: Optional[str] = "auto",
    ):
        dft_key, transformer_key = _split_key(key, 2)
        h = self.dft_stem(
            samples,
            enable_dropout=enable_dropout,
            key=dft_key,
            use_fft=use_fft_stft,
        )

        # Compute Transformer layers
        transformer_kwargs = {
            "rope_freqs": rope_freqs,
            "enable_dropout": enable_dropout,
            "key": transformer_key,
            "unroll": unroll_transformer,
            "remat": remat_transformer,
            "attention_implementation": attention_implementation,
        }
        if isinstance(self.transformer, (DualAxisTransformerStack, TransformerStack)) or (
            freq_attention_implementation != "auto"
        ):
            transformer_kwargs["freq_attention_implementation"] = freq_attention_implementation
        h = self.transformer(h, **transformer_kwargs)

        # Decode the result
        logits, probs = self.decoder(h)
        return (logits, probs), state

    def predict(
        self,
        state,
        samples,
        rope_freqs: RopeFreqs,
        *,
        unroll_transformer: bool = False,
        use_fft_stft: Optional[bool] = None,
        attention_implementation: Optional[str] = "auto",
        freq_attention_implementation: Optional[str] = "auto",
    ):
        (logits, probs), _state = self(
            samples,
            state,
            rope_freqs,
            None,
            unroll_transformer=unroll_transformer,
            use_fft_stft=use_fft_stft,
            attention_implementation=attention_implementation,
            freq_attention_implementation=freq_attention_implementation,
        )
        return logits, probs


def count_model_parameters(model: OutputSequenceGenerator) -> Dict[str, int]:
    """Return a breakdown of trainable parameter counts and fixed spectral buffers."""
    counts = {
        name: sum(leaf.size for leaf in jax.tree.leaves(eqx.filter(module, eqx.is_inexact_array)))
        for name, module in (
            ("dft_backbone", model.dft_stem.backbone),
            ("transformer", model.transformer),
            ("decoder", model.decoder),
        )
    }
    counts["trainable_total"] = sum(counts.values())
    counts["stem_trainable"] = counts["dft_backbone"]
    counts["fixed_buffers"] = model.dft_stem.num_buffer_elements
    return counts


def estimate_model_macs(
    model: OutputSequenceGenerator,
    num_samples: int = 80_000,
) -> Dict[str, int]:
    """Estimate dense multiply-accumulate ops (MACs) for one forward window (FLOPs = 2 * MACs).

    Covers STFT Conv1d and log-frequency projection, 2D acoustic blocks and readout,
    the 1D or dual-axis Transformer,
    and decoder heads/conditioning.
    """
    macs = {
        "dft_frontend": 0,
        "dft_backbone": 0,
        "transformer": 0,
        "decoder": 0,
    }
    stem = model.dft_stem
    if isinstance(stem, HarmonicMultiResDFTStem):
        dft_frames = int(num_samples) // int(stem.long_stft.hop_length)
        c_audio = 1 if stem.mono else 2
        macs["dft_frontend"] += c_audio * dft_frames * (
            2 * stem.long_stft.n_freqs * stem.long_stft.n_fft
            + stem.long_freq_proj.n_bins * stem.long_freq_proj.n_freqs
            + 2 * stem.short_stft.n_freqs * stem.short_stft.n_fft
            + stem.short_freq_proj.n_bins * stem.short_freq_proj.n_freqs
            + stem.long_valid_bins * stem.floor_frames
        )
        freq_in = stem.base_bins
    elif isinstance(stem, MultiResDFTStem):
        dft_frames = int(num_samples) // int(stem.long_stft.hop_length)
        c_audio = 1 if stem.mono else 2
        macs["dft_frontend"] += c_audio * dft_frames * (
            2 * stem.long_stft.n_freqs * stem.long_stft.n_fft
            + stem.long_freq_proj.n_bins * stem.long_freq_proj.n_freqs
            + 2 * stem.short_stft.n_freqs * stem.short_stft.n_fft
            + stem.short_freq_proj.n_bins * stem.short_freq_proj.n_freqs
        )
        freq_in = (
            stem.long_freq_proj.n_bins
            if stem.fuse_channels
            else stem.long_freq_proj.n_bins + stem.short_freq_proj.n_bins
        )
    else:
        dft_frames = int(num_samples) // int(stem.stft.hop_length)
        c_audio = 1 if stem.mono else 2
        macs["dft_frontend"] += c_audio * dft_frames * (
            2 * stem.stft.n_freqs * stem.stft.n_fft
            + stem.freq_proj.n_bins * stem.freq_proj.n_freqs
        )
        freq_in = stem.freq_proj.n_bins

    freq = int(freq_in)
    for blk in stem.backbone.blocks:
        c_in = int(blk.conv1.in_channels)
        c_out = int(blk.conv1.out_channels)
        k1_h, k1_w = blk.conv1.kernel_size
        k2_h, k2_w = blk.conv2.kernel_size
        f_next = (freq + 1) // 2 if blk.stride_freq == 2 else freq
        macs["dft_backbone"] += dft_frames * freq * k1_h * k1_w * c_in * c_out
        macs["dft_backbone"] += dft_frames * f_next * k2_h * k2_w * c_out * c_out
        macs["dft_backbone"] += dft_frames * f_next * c_in * c_out
        freq = f_next

    if stem.backbone.preserve_freq:
        f2k = stem.backbone.freq_to_key
        c_last = int(f2k.in_proj.in_features)
        c_out = int(f2k.out_dim)
        k_tokens = int(f2k.out_freq_tokens)
        macs["dft_backbone"] += (
            dft_frames * freq * c_last * c_out
            + c_out * dft_frames * freq * k_tokens
            + dft_frames * k_tokens * c_out * c_out
        )
    else:
        macs["dft_backbone"] += (
            dft_frames * int(stem.backbone.out_proj.in_features) * int(stem.backbone.out_proj.out_features)
        )

    num_frames = dft_frames

    if isinstance(model.transformer, DualAxisTransformerStack):
        tr = model.transformer
        n_layers = int(tr.num_layers)
        n_keys = int(tr.num_keys)
        c_dim = int(tr.hidden_dim)
        fa = tr.layers.freq_attn
        qkv_dim = int(fa.num_heads) * int(fa.head_dim)
        inter_dim = int(tr.layers.time_ffn.out_proj.in_features)
        num_ffns_per_layer = 1 if tr.layers.freq_ffn is None else 2
        # Per DualAxisLayer: FreqAttn + (optional FreqFFN) + TimeAttn + TimeFFN
        linear_per_attn = num_frames * n_keys * 4 * c_dim * qkv_dim
        ffn_per_sub = num_frames * n_keys * 3 * c_dim * inter_dim
        freq_sdpa = 2 * num_frames * n_keys * n_keys * qkv_dim
        time_sdpa = 2 * n_keys * num_frames * num_frames * qkv_dim
        macs["transformer"] += n_layers * (
            2 * linear_per_attn + num_ffns_per_layer * ffn_per_sub + freq_sdpa + time_sdpa
        )
    else:
        tr = model.transformer
        n_layers = int(tr.num_layers)
        attn = tr.layers.attention_block
        c_dim = int(attn.query_proj.in_features)
        qkv_dim = int(attn.num_heads) * int(attn.head_dim)
        inter_dim = int(tr.layers.feed_forward_block.intermediate_to_attention_proj.in_features)
        linear_attn = num_frames * 4 * c_dim * qkv_dim
        sdpa = 2 * num_frames * num_frames * qkv_dim
        ffn = num_frames * 3 * c_dim * inter_dim
        macs["transformer"] += n_layers * (linear_attn + sdpa + ffn)

    dec = model.decoder
    has_key_release = getattr(dec, "key_frame_head", None) is not None
    num_key_heads = 6 if has_key_release else 4
    if isinstance(dec, DualAxisConditionedDecoder):
        c_dim = int(dec.onset_head.in_features)
        n_keys = int(model.transformer.num_keys)
        macs["decoder"] += (
            num_frames * 3 * int(dec.pedal_conv.in_channels) * int(dec.pedal_conv.out_channels)
            + num_frames * c_dim * NUM_PEDAL_CHANNELS
            + num_key_heads * num_frames * n_keys * c_dim
        )
        macs["decoder"] += (
            num_frames * n_keys * 3 * int(dec.cond_conv.in_channels) * int(dec.cond_conv.out_channels)
        )
        if getattr(dec, "fb_conv", None) is not None:
            fb_kt, fb_kf = dec.fb_conv.kernel_size
            macs["decoder"] += (
                num_frames
                * n_keys
                * int(fb_kt)
                * int(fb_kf)
                * int(dec.fb_conv.in_channels)
                * int(dec.fb_conv.out_channels)
            )
        if getattr(dec, "key_refine_head", None) is not None:
            ref_kt, ref_kf = dec.key_refine_fb_conv.kernel_size
            macs["decoder"] += (
                num_frames
                * n_keys
                * (
                    int(dec.key_refine_h_proj.in_features) * int(dec.key_refine_h_proj.out_features)
                    + int(ref_kt)
                    * int(ref_kf)
                    * int(dec.key_refine_fb_conv.in_channels)
                    * int(dec.key_refine_fb_conv.out_channels)
                    + int(dec.key_refine_head.in_features) * int(dec.key_refine_head.out_features)
                )
            )
    else:
        c_dim = int(dec.onset_head.in_features)
        macs["decoder"] += num_frames * c_dim * (num_key_heads * NUM_PIANO_KEYS + NUM_PEDAL_CHANNELS)
        macs["decoder"] += (
            num_frames * 3 * int(dec.cond_conv.in_channels) * int(dec.cond_conv.out_channels)
        )

    macs["total_macs"] = sum(macs.values())
    macs["total_flops"] = 2 * macs["total_macs"]
    return macs
