from dataclasses import dataclass
from functools import partial
from typing import Dict, List, Tuple, Optional
import types
import json

import equinox as eqx
import jax
import jax.lib
import jax.numpy as jnp
from jaxtyping import Array, Float, Integer, PRNGKeyArray
import einops
from rope import calculate_rope, RopeFreqs

from audio_to_midi_dataset import get_data_prep_config
from labels import (
    FRAME_SLICE,
    NUM_PEDAL_CHANNELS,
    NUM_PIANO_KEYS,
    OFFSET_SLICE,
    ONSET_SLICE,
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
    DEFAULT_DFT_LR_SCALE,
    DEFAULT_FMAX,
    DEFAULT_FMIN,
    DEFAULT_LOG_SCALE,
    DEFAULT_N_BINS,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_SHORT_N_BINS,
    DFTStem,
    MultiResDFTStem,
    StochasticDepthDropout,
    VALID_STEMS,
    compute_raw_hop_length,
    is_dft_frontend_path,
    resolve_dft_config,
)

@jax.jit
def identity(arg):
    return arg

model_config = {
    "stem": "dft",
    "sample_rate": DEFAULT_SAMPLE_RATE,
    "stem_mono": True,
    "dft_n_fft": None,          # auto-scaled from sample_rate (2048 @ 16 kHz, 4096 @ 32 kHz)
    "dft_short_n_fft": None,    # auto-scaled for dft-multires (512 @ 16 kHz, 1024 @ 32 kHz)
    "dft_hop_length": None,     # auto-matched to model frame hop (320 -> 20 ms @ 16 kHz)
    "dft_n_bins": DEFAULT_N_BINS,
    "dft_short_n_bins": DEFAULT_SHORT_N_BINS,
    "dft_fmin": DEFAULT_FMIN,
    "dft_fmax": DEFAULT_FMAX,
    "dft_filterbank": "mel",
    "dft_log_scale": DEFAULT_LOG_SCALE,
    "dft_lr_scale": DEFAULT_DFT_LR_SCALE,
    "dft_backbone_channels": list(DEFAULT_BACKBONE_CHANNELS),

    "dims": [4 * (2 ** i) for i in range(7)],
    "depths": [3, 3, 3, 3, 3, 21, 3],
    "cnn_hidden_expansion": 2.0,

    "num_transformer_layers": 8,
    "num_transformer_heads": 4,
    "attention_size": 64,
    "transformer_dropout_rate": 0.1,
    "transformer_hidden_expansion": 2.0,

    "sdd_rate": 0.1,
    "conditioned_heads": True,
    "num_piano_keys": NUM_PIANO_KEYS,
    "num_pedal_channels": NUM_PEDAL_CHANNELS,
    "output_onset_prior": DEFAULT_ONSET_PRIOR,
    "output_offset_prior": DEFAULT_OFFSET_PRIOR,
    "output_frame_prior": DEFAULT_FRAME_PRIOR,
    "output_pedal_onset_prior": DEFAULT_PEDAL_ONSET_PRIOR,
    "output_pedal_offset_prior": DEFAULT_PEDAL_OFFSET_PRIOR,
    "output_pedal_frame_prior": DEFAULT_PEDAL_FRAME_PRIOR,
}

def get_model_metadata(conf: Optional[Dict[str, any]] = None):
    metadata = {
        'model': model_config if conf is None else conf,
        'data_prep': get_data_prep_config(),
    }
    return metadata

def _split_key(key, num: int = 2):
    if key is None:
        return [ None ] * num
    else:
        return jax.random.split(key, num)


class Stem(eqx.Module):
    conv: eqx.nn.Conv1d
    norm: eqx.nn.LayerNorm

    def __init__(self, channels: int, kernel_size: int = 5, key: jax.random.PRNGKey = None):
        self.conv = eqx.nn.Conv1d(
            in_channels=2,
            out_channels=channels,
            kernel_size=kernel_size,
            stride=kernel_size,
            key=key,
        )
        self.norm = eqx.nn.LayerNorm(channels)
    
    def __call__(self, x, key: Optional[jax.random.PRNGKey] = None):
        out = self.conv(x)
        return jax.vmap(self.norm, in_axes=1, out_axes=1)(out.astype(jnp.float32)).astype(out.dtype)

class Downsample(eqx.Module):
    conv: eqx.nn.Conv1d
    norm: eqx.nn.LayerNorm

    def __init__(self, in_channels: int, out_channels: int, key: Optional[jax.random.PRNGKey] = None):
        self.conv = eqx.nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=2,
            stride=2,
            key=key,
        )
        self.norm = eqx.nn.LayerNorm(in_channels)
    
    def __call__(self, x, key: Optional[jax.random.PRNGKey] = None):
        out = jax.vmap(self.norm, in_axes=1, out_axes=1)(x.astype(jnp.float32)).astype(x.dtype)
        return self.conv(out)

class Block(eqx.Module):
    depth_conv: eqx.nn.Conv1d
    point_conv_1: eqx.nn.Conv1d
    point_conv_2: eqx.nn.Conv1d
    stochastic_depth_dropout: StochasticDepthDropout
    norm: eqx.nn.LayerNorm
    gamma: Array

    def __init__(self, channels: int, hidden_dim: int, sdd_rate: float, kernel_size: int = 7, key: jax.random.PRNGKey = None):
        depth_conv_key, point_conv_1_key, point_conv_2_key = _split_key(key, 3)

        self.depth_conv = eqx.nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            groups=channels,
            key=depth_conv_key,
            padding="SAME",
        )
        self.norm = eqx.nn.LayerNorm(channels)

        self.point_conv_1 = eqx.nn.Conv1d(
            in_channels=channels,
            out_channels=hidden_dim,
            kernel_size=1,
            key=point_conv_1_key,
        )

        self.point_conv_2 = eqx.nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=channels,
            kernel_size=1,
            key=point_conv_2_key,
        )

        self.stochastic_depth_dropout = StochasticDepthDropout(sdd_rate)

        layer_scale_value = 1e-6
        self.gamma = jnp.ones(channels) * layer_scale_value
    
    def __call__(self, x, enable_dropout: bool = False, key: Optional[jax.random.PRNGKey] = None):
        out = self.depth_conv(x)
        out = jax.vmap(self.norm, in_axes=1, out_axes=1)(out.astype(jnp.float32)).astype(out.dtype)
        out = self.point_conv_1(out)
        out = jax.nn.gelu(out)
        out = self.point_conv_2(out)
        out = self.gamma[:, None] * out  # Layer scale
        inference = self.stochastic_depth_dropout.inference or (not enable_dropout)
        return self.stochastic_depth_dropout(out, inference=inference, key=key) + x

@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TranscriptionHeads:
    """Factored per-key (88) + sustain-pedal (3) outputs following Kong et al. / Onsets & Frames."""

    onset: Float[Array, "... 88"]
    offset: Float[Array, "... 88"]
    frame: Float[Array, "... 88"]
    velocity: Float[Array, "... 88"]
    pedal: Float[Array, "... 3"]  # [pedal_onset, pedal_offset, pedal_frame]

    def to_packed(self) -> Array:
        """Pack the 5 heads along the last axis into shape `(..., 355)` for stitching/decoding."""
        return jnp.concatenate(
            [self.onset, self.offset, self.frame, self.velocity, self.pedal],
            axis=-1,
        )

    @classmethod
    def from_packed(cls, arr: Array) -> "TranscriptionHeads":
        """Unpack a `(..., 355)`, `(..., 356)`, or `(..., 444)` array into a TranscriptionHeads instance."""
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


class Decoder(eqx.Module):
    onset_head: eqx.nn.Linear
    offset_head: eqx.nn.Linear
    frame_head: eqx.nn.Linear
    velocity_head: eqx.nn.Linear
    pedal_head: eqx.nn.Linear
    norm: eqx.nn.LayerNorm

    def __init__(
        self,
        dim: int,
        onset_prior: float = DEFAULT_ONSET_PRIOR,
        offset_prior: float = DEFAULT_OFFSET_PRIOR,
        frame_prior: float = DEFAULT_FRAME_PRIOR,
        pedal_onset_prior: float = DEFAULT_PEDAL_ONSET_PRIOR,
        pedal_offset_prior: float = DEFAULT_PEDAL_OFFSET_PRIOR,
        pedal_frame_prior: float = DEFAULT_PEDAL_FRAME_PRIOR,
        key: Optional[jax.random.PRNGKey] = None,
    ):
        onset_key, offset_key, frame_key, velocity_key, pedal_key = _split_key(key, 5)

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

    def __call__(
        self,
        x,
        key: Optional[jax.random.PRNGKey] = None,
    ) -> Tuple[TranscriptionHeads, TranscriptionHeads]:
        output = jax.vmap(self.norm)(x.astype(jnp.float32)).astype(x.dtype)

        logits = TranscriptionHeads(
            onset=_apply_head_linear(output, self.onset_head),
            offset=_apply_head_linear(output, self.offset_head),
            frame=_apply_head_linear(output, self.frame_head),
            velocity=_apply_head_linear(output, self.velocity_head),
            pedal=_apply_head_linear(output, self.pedal_head),
        )
        probs = jax.tree_util.tree_map(jax.nn.sigmoid, logits)

        return logits, probs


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

    def __init__(
        self,
        dim: int,
        onset_prior: float = DEFAULT_ONSET_PRIOR,
        offset_prior: float = DEFAULT_OFFSET_PRIOR,
        frame_prior: float = DEFAULT_FRAME_PRIOR,
        pedal_onset_prior: float = DEFAULT_PEDAL_ONSET_PRIOR,
        pedal_offset_prior: float = DEFAULT_PEDAL_OFFSET_PRIOR,
        pedal_frame_prior: float = DEFAULT_PEDAL_FRAME_PRIOR,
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

        logits = TranscriptionHeads(
            onset=onset_logits,
            offset=offset_logits,
            frame=frame_logits,
            velocity=velocity_logits,
            pedal=pedal_logits,
        )
        probs = TranscriptionHeads(
            onset=onset_probs,
            offset=jax.nn.sigmoid(offset_logits),
            frame=jax.nn.sigmoid(frame_logits),
            velocity=jax.nn.sigmoid(velocity_logits),
            pedal=pedal_probs,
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
    - ``"cudnn"``: explicitly requests cuDNN FlashAttention.
    - ``"auto"``: selects ``"cudnn"`` only when NOT unrolling/exporting, running on a GPU backend,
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
    if requested == "cudnn":
        return "cudnn"
    if unroll:
        return None
    active_backend = jax.default_backend() if backend is None else backend
    if active_backend != "gpu":
        return None
    if dtype not in (jnp.bfloat16, jnp.float16):
        return None
    if not (8 <= int(head_dim) <= 128 and int(head_dim) % 8 == 0):
        return None
    return "cudnn"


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
        key: PRNGKeyArray,
    ):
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
        remat: bool = False,
        attention_implementation: Optional[str] = "auto",
    ) -> Float[Array, "seq_len attention_size"]:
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
            if remat
            else _scan_body
        )

        output, _ = jax.lax.scan(f, inputs, (dynamic_layers, layer_keys))

        return output


class OutputSequenceGenerator(eqx.Module):
    stem_type: str = eqx.field(static=True)
    dft_lr_scale: float = eqx.field(static=True)
    conditioned_heads: bool = eqx.field(static=True)
    layers: list[eqx.nn.Sequential]
    norm: Optional[eqx.nn.LayerNorm]
    transformer_projection: Optional[eqx.nn.Linear]
    dft_stem: Optional[DFTStem | MultiResDFTStem]
    hybrid_fusion: Optional[eqx.nn.Linear]
    transformer: TransformerStack
    decoder: Decoder | ConditionedDecoder

    def __init__(
        self,
        conf: Dict[str, any],
        key: Optional[jax.random.PRNGKey] = None,
    ):
        dft_cfg = resolve_dft_config(conf)
        self.stem_type = dft_cfg["stem"]
        self.dft_lr_scale = dft_cfg["dft_lr_scale"]
        self.conditioned_heads = bool(conf.get("conditioned_heads", False))

        if self.stem_type == "raw":
            # Preserve exact PR #47 PRNG key stream so `raw` baseline is bit-for-bit identical
            layers_key, decoder_key, transformer_projection_key, transformer_key = _split_key(key, 4)
            dft_key, fusion_key = None, None
        else:
            (
                layers_key,
                dft_key,
                fusion_key,
                decoder_key,
                transformer_projection_key,
                transformer_key,
            ) = _split_key(key, 6)

        dims = conf["dims"]
        transformer_hidden_dim = conf.get("transformer_hidden_dim", dims[-1])

        # Raw 1D ConvNeXt front end (used by "raw" and "hybrid")
        if self.stem_type in ("raw", "hybrid"):
            hidden_dims = [int(d * conf["cnn_hidden_expansion"]) for d in dims]
            depths = conf["depths"]

            self.layers = []
            layer_keys = _split_key(layers_key, len(dims))
            total_depth = sum(depths)
            if total_depth > 1:
                sdd_rates = [conf["sdd_rate"] * idx / (total_depth - 1) for idx in range(total_depth)]
            elif total_depth == 1:
                sdd_rates = [0.0]
            else:
                sdd_rates = []
            depth_count = 0
            for i, layer_key in zip(range(len(dims)), layer_keys):
                downsample_key, blocks_key = _split_key(layer_key, 2)

                if i == 0:
                    downsample_layer = Stem(
                        dims[0],
                        kernel_size=int(conf.get("raw_stem_kernel_size", 5)),
                        key=downsample_key,
                    )
                else:
                    downsample_layer = Downsample(dims[i - 1], dims[i], key=downsample_key)

                block_keys = _split_key(blocks_key, depths[i])

                self.layers.append(eqx.nn.Sequential([
                    downsample_layer,
                    *[
                        Block(dims[i], hidden_dims[i], sdd_rate=sdd_rates[depth_count + j], key=block_key)
                        for j, block_key in enumerate(block_keys)
                    ],
                ]))
                depth_count += depths[i]

            self.norm = eqx.nn.LayerNorm(dims[-1])
            if transformer_hidden_dim != dims[-1]:
                self.transformer_projection = eqx.nn.Linear(
                    dims[-1],
                    transformer_hidden_dim,
                    key=transformer_projection_key,
                )
            else:
                self.transformer_projection = None
        else:
            self.layers = []
            self.norm = None
            self.transformer_projection = None

        # In-graph Fourier-transform front end (used by "dft", "dft-learnable", "dft-multires", "hybrid")
        if self.stem_type == "dft-multires":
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
                trainable_frontend=False,
                backbone_channels=dft_cfg["backbone_channels"],
                out_dim=transformer_hidden_dim,
                sdd_rate=conf["sdd_rate"],
                key=dft_key,
            )
        elif self.stem_type in ("dft", "dft-learnable", "hybrid"):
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
                trainable_frontend=(self.stem_type == "dft-learnable"),
                backbone_channels=dft_cfg["backbone_channels"],
                out_dim=transformer_hidden_dim,
                sdd_rate=conf["sdd_rate"],
                key=dft_key,
            )
        else:
            self.dft_stem = None

        if self.stem_type == "hybrid":
            self.hybrid_fusion = eqx.nn.Linear(
                2 * transformer_hidden_dim,
                transformer_hidden_dim,
                key=fusion_key,
            )
        else:
            self.hybrid_fusion = None

        self.transformer = TransformerStack(
            input_size=transformer_hidden_dim,
            num_layers=conf["num_transformer_layers"],
            attention_size=conf["attention_size"],
            intermediate_size=int(transformer_hidden_dim * conf["transformer_hidden_expansion"]),
            num_heads=conf["num_transformer_heads"],
            dropout_rate=conf["transformer_dropout_rate"],
            key=transformer_key,
        )

        decoder_cls = ConditionedDecoder if self.conditioned_heads else Decoder
        self.decoder = decoder_cls(
            transformer_hidden_dim,
            onset_prior=conf.get("output_onset_prior", DEFAULT_ONSET_PRIOR),
            offset_prior=conf.get("output_offset_prior", DEFAULT_OFFSET_PRIOR),
            frame_prior=conf.get("output_frame_prior", DEFAULT_FRAME_PRIOR),
            pedal_onset_prior=conf.get("output_pedal_onset_prior", DEFAULT_PEDAL_ONSET_PRIOR),
            pedal_offset_prior=conf.get("output_pedal_offset_prior", DEFAULT_PEDAL_OFFSET_PRIOR),
            pedal_frame_prior=conf.get("output_pedal_frame_prior", DEFAULT_PEDAL_FRAME_PRIOR),
            key=decoder_key,
        )

    def _run_raw_branch(
        self,
        samples: Float[Array, "channels num_samples"],
        *,
        key: Optional[jax.random.PRNGKey] = None,
        enable_dropout: bool = False,
    ) -> Array:
        layer_keys = _split_key(key, num=len(self.layers))
        h = samples
        for stage, stage_key in zip(self.layers, layer_keys):
            sub_keys = _split_key(stage_key, num=len(stage.layers))
            for sublayer, sub_key in zip(stage.layers, sub_keys):
                if isinstance(sublayer, Block):
                    h = sublayer(h, enable_dropout=enable_dropout, key=sub_key)
                else:
                    h = sublayer(h, key=sub_key)
        h = jax.vmap(self.norm, in_axes=1, out_axes=1)(h.astype(jnp.float32)).astype(h.dtype)
        h = jnp.transpose(h)
        if self.transformer_projection is not None:
            h = jax.vmap(self.transformer_projection)(h)
        return h

    def __call__(
        self,
        samples: Float[Array, "frame_seq_len frame_size"],
        state,
        rope_freqs: RopeFreqs,
        key: Optional[jax.random.PRNGKey] = None,
        enable_dropout: bool = False,
        *,
        unroll_transformer: bool = False,
        remat_transformer: bool = False,
        use_fft_stft: Optional[bool] = None,
        attention_implementation: Optional[str] = "auto",
    ):
        # samples = samples.astype(jnp.float16)

        print(f"Enable dropout? {enable_dropout}")
        print(f"Sample shape: {samples.shape}")
        if self.stem_type == "raw":
            raw_key, transformer_key = _split_key(key, 2)
            h = self._run_raw_branch(samples, key=raw_key, enable_dropout=enable_dropout)
        elif self.stem_type == "hybrid":
            raw_key, dft_key, transformer_key = _split_key(key, 3)
            h_raw = self._run_raw_branch(samples, key=raw_key, enable_dropout=enable_dropout)
            h_dft = self.dft_stem(
                samples,
                enable_dropout=enable_dropout,
                key=dft_key,
                use_fft=use_fft_stft,
            )
            h = jax.vmap(self.hybrid_fusion)(jnp.concatenate([h_raw, h_dft], axis=-1))
        else:
            dft_key, transformer_key = _split_key(key, 2)
            h = self.dft_stem(
                samples,
                enable_dropout=enable_dropout,
                key=dft_key,
                use_fft=use_fft_stft,
            )

        # Compute Transformer layers
        h = self.transformer(
            h,
            rope_freqs=rope_freqs,
            enable_dropout=enable_dropout,
            key=transformer_key,
            unroll=unroll_transformer,
            remat=remat_transformer,
            attention_implementation=attention_implementation,
        )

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
    ):
        (logits, probs), _state = self(
            samples,
            state,
            rope_freqs,
            None,
            unroll_transformer=unroll_transformer,
            use_fft_stft=use_fft_stft,
            attention_implementation=attention_implementation,
        )
        return logits, probs


def count_model_parameters(model: OutputSequenceGenerator) -> Dict[str, int]:
    """Return a breakdown of trainable parameter counts and fixed spectral buffers."""
    counts = {
        "raw_cnn": 0,
        "dft_frontend": 0,
        "dft_backbone": 0,
        "hybrid_fusion": 0,
        "transformer": 0,
        "decoder": 0,
    }
    trainable = eqx.filter(model, eqx.is_inexact_array)
    for path, leaf in jax.tree_util.tree_leaves_with_path(trainable):
        size = int(leaf.size)
        root = getattr(path[0], "name", "")
        if root in ("layers", "norm", "transformer_projection"):
            counts["raw_cnn"] += size
        elif root == "dft_stem":
            if is_dft_frontend_path(path):
                counts["dft_frontend"] += size
            else:
                counts["dft_backbone"] += size
        elif root == "hybrid_fusion":
            counts["hybrid_fusion"] += size
        elif root == "transformer":
            counts["transformer"] += size
        elif root == "decoder":
            counts["decoder"] += size

    counts["stem_trainable"] = (
        counts["raw_cnn"]
        + counts["dft_frontend"]
        + counts["dft_backbone"]
        + counts["hybrid_fusion"]
    )
    counts["trainable_total"] = sum(
        counts[k] for k in ("raw_cnn", "dft_frontend", "dft_backbone", "hybrid_fusion", "transformer", "decoder")
    )
    counts["fixed_buffers"] = int(model.dft_stem.num_buffer_elements) if model.dft_stem is not None else 0
    return counts
