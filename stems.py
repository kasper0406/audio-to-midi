"""In-graph Fourier-transform stems and 2D log-frequency acoustic backbones.

Implements strided-Conv1d STFT front ends (using fixed or learnable Hann-windowed
cosine/sine kernels), log1p magnitude compression, mel/CQT-style triangular
log-frequency projections, and translation-invariant 2D convolutional backbones
that flatten frequency into channels for the Transformer sequence mixer.

Why Conv1d instead of jnp.fft.rfft:
    stablehlo-coreml has no FFT lowering, and CoreML lowers complex FFTs to DFT
    matmuls internally. Expressing the STFT as a real strided 1D convolution
    exports cleanly through jax.export -> stablehlo-coreml -> CoreML MIL and
    executes efficiently on Apple Neural Engine (ANE).
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray
import numpy as np

VALID_STEMS: Tuple[str, ...] = (
    "raw",
    "dft",
    "dft-learnable",
    "dft-multires",
    "hybrid",
)
VALID_FILTERBANKS: Tuple[str, ...] = ("mel", "cqt")

DEFAULT_SAMPLE_RATE: int = 16_000
DEFAULT_BASE_N_FFT: int = 2048
DEFAULT_BASE_SHORT_N_FFT: int = 512
DEFAULT_N_BINS: int = 229
DEFAULT_SHORT_N_BINS: int = 128
DEFAULT_FMIN: float = 27.5  # A0 (MIDI 21)
DEFAULT_FMAX: float = 8000.0
DEFAULT_LOG_SCALE: float = 1.0
DEFAULT_DFT_LR_SCALE: float = 0.1
DEFAULT_BACKBONE_CHANNELS: Tuple[int, ...] = (32, 48, 64)
STFT_MAG_EPS: float = 1e-8

# Submodule names under `OutputSequenceGenerator.dft_stem` that carry learnable
# DFT kernels and log-frequency projections (routed to a lower LR via optax).
DFT_FRONTEND_SUBMODULES: Tuple[str, ...] = (
    "stft",
    "freq_proj",
    "long_stft",
    "long_freq_proj",
    "short_stft",
    "short_freq_proj",
)


def _split_key(key, num: int = 2):
    if key is None:
        return [None] * num
    return jax.random.split(key, num)


class StochasticDepthDropout(eqx.Module, strict=True):
    p: float = eqx.field(static=True)
    inference: bool

    def __init__(
        self,
        p: float = 0.2,
        inference: bool = False,
    ):
        self.p = float(p)
        self.inference = inference

    @jax.named_scope("kapper.StochasticDepthDropout")
    def __call__(
        self,
        x: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: Optional[bool] = None,
    ) -> Array:
        if inference is None:
            inference = self.inference
        if self.p <= 0.0:
            inference = True
        if inference:
            return x
        if self.p >= 1.0:
            return jnp.zeros_like(x)
        if key is None:
            raise RuntimeError(
                "Dropout requires a key when running in non-deterministic mode."
            )
        rand = jax.random.uniform(key, shape=(1,))
        keep_prob = 1.0 - self.p
        return jnp.where(rand < self.p, jnp.zeros_like(x), x / keep_prob)


def scale_fft_size(
    sample_rate: int,
    base_n_fft: int = DEFAULT_BASE_N_FFT,
    base_sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> int:
    """Scale FFT window size proportionally to sample rate, rounded to a power of 2.

    At 16 kHz: base 2048 -> 2048, base 512 -> 512.
    At 32 kHz: base 2048 -> 4096, base 512 -> 1024.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if base_n_fft < 2:
        raise ValueError(f"base_n_fft must be >= 2, got {base_n_fft}")
    if base_sample_rate <= 0:
        raise ValueError(f"base_sample_rate must be positive, got {base_sample_rate}")
    raw = float(base_n_fft) * (float(sample_rate) / float(base_sample_rate))
    log2_val = max(4, int(round(math.log2(max(raw, 16.0)))))
    return 1 << log2_val


def compute_raw_hop_length(conf: Mapping[str, Any]) -> int:
    """Total sample hop of the raw 1D ConvNeXt front end (`Stem` stride * 2^(stages - 1))."""
    dims = conf["dims"]
    stem_stride = int(conf.get("raw_stem_kernel_size", 5))
    return stem_stride * (2 ** max(len(dims) - 1, 0))


def resolve_dft_config(conf: Mapping[str, Any]) -> Dict[str, Any]:
    """Resolve and validate DFT stem parameters from a model config dict."""
    stem = conf.get("stem", "dft")
    if stem not in VALID_STEMS:
        raise ValueError(f"Unknown stem {stem!r}; expected one of {VALID_STEMS}")

    sample_rate = int(conf.get("sample_rate", DEFAULT_SAMPLE_RATE))
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")

    n_fft_cfg = conf.get("dft_n_fft", None)
    n_fft = (
        scale_fft_size(sample_rate, DEFAULT_BASE_N_FFT, DEFAULT_SAMPLE_RATE)
        if n_fft_cfg is None
        else int(n_fft_cfg)
    )
    if n_fft < 2 or n_fft % 2 != 0:
        raise ValueError(f"dft_n_fft must be an even integer >= 2, got {n_fft}")

    short_n_fft_cfg = conf.get("dft_short_n_fft", None)
    short_n_fft = (
        scale_fft_size(sample_rate, DEFAULT_BASE_SHORT_N_FFT, DEFAULT_SAMPLE_RATE)
        if short_n_fft_cfg is None
        else int(short_n_fft_cfg)
    )
    if short_n_fft < 2 or short_n_fft % 2 != 0:
        raise ValueError(f"dft_short_n_fft must be an even integer >= 2, got {short_n_fft}")

    raw_hop = compute_raw_hop_length(conf)
    hop_cfg = conf.get("dft_hop_length", None)
    hop_length = raw_hop if hop_cfg is None else int(hop_cfg)
    if hop_length <= 0:
        raise ValueError(f"dft_hop_length must be positive, got {hop_length}")
    if stem == "hybrid" and hop_length != raw_hop:
        raise ValueError(
            f"hybrid stem requires dft_hop_length ({hop_length}) to match raw model hop ({raw_hop})"
        )

    n_bins = int(conf.get("dft_n_bins", DEFAULT_N_BINS))
    short_n_bins = int(conf.get("dft_short_n_bins", DEFAULT_SHORT_N_BINS))
    if n_bins <= 0 or short_n_bins <= 0:
        raise ValueError(f"dft_n_bins ({n_bins}) and dft_short_n_bins ({short_n_bins}) must be positive")

    nyquist = sample_rate / 2.0
    fmin = float(conf.get("dft_fmin", DEFAULT_FMIN))
    fmax_cfg = conf.get("dft_fmax", DEFAULT_FMAX)
    fmax = nyquist if fmax_cfg is None else min(float(fmax_cfg), nyquist)
    if not (0.0 < fmin < fmax <= nyquist):
        raise ValueError(
            f"Require 0 < dft_fmin ({fmin}) < dft_fmax ({fmax}) <= nyquist ({nyquist})"
        )

    filterbank = str(conf.get("dft_filterbank", "mel")).lower()
    if filterbank not in VALID_FILTERBANKS:
        raise ValueError(f"Unknown dft_filterbank {filterbank!r}; expected one of {VALID_FILTERBANKS}")

    log_scale = float(conf.get("dft_log_scale", DEFAULT_LOG_SCALE))
    if log_scale <= 0.0:
        raise ValueError(f"dft_log_scale must be positive, got {log_scale}")

    dft_lr_scale = float(conf.get("dft_lr_scale", DEFAULT_DFT_LR_SCALE))
    if dft_lr_scale < 0.0:
        raise ValueError(f"dft_lr_scale must be non-negative, got {dft_lr_scale}")

    mono = bool(conf.get("stem_mono", True))
    backbone_channels = tuple(int(c) for c in conf.get("dft_backbone_channels", DEFAULT_BACKBONE_CHANNELS))
    if len(backbone_channels) == 0 or any(c <= 0 for c in backbone_channels):
        raise ValueError(f"dft_backbone_channels must be a non-empty sequence of positive ints, got {backbone_channels}")

    return {
        "stem": stem,
        "sample_rate": sample_rate,
        "n_fft": n_fft,
        "short_n_fft": short_n_fft,
        "hop_length": hop_length,
        "raw_hop_length": raw_hop,
        "n_bins": n_bins,
        "short_n_bins": short_n_bins,
        "fmin": fmin,
        "fmax": fmax,
        "filterbank": filterbank,
        "log_scale": log_scale,
        "dft_lr_scale": dft_lr_scale,
        "mono": mono,
        "backbone_channels": backbone_channels,
    }


def hann_window(n_fft: int, *, periodic: bool = True) -> np.ndarray:
    """Return a Hann window of length `n_fft` in float64.

    Periodic (`periodic=True`, matching librosa/scipy/PyTorch STFT default) has its
    exact peak `w[n_fft // 2] == 1.0` at integer index `n_fft // 2` and satisfies COLA.
    """
    if n_fft < 2:
        raise ValueError(f"n_fft must be >= 2, got {n_fft}")
    n = np.arange(n_fft, dtype=np.float64)
    denom = float(n_fft) if periodic else float(n_fft - 1)
    return 0.5 * (1.0 - np.cos(2.0 * np.pi * n / denom))


def build_dft_kernels(n_fft: int, *, periodic: bool = True) -> np.ndarray:
    """Build Hann-windowed real/imag DFT 1D conv kernels matching `jnp.fft.rfft`.

    Returns:
        Array of shape `(2 * (n_fft // 2 + 1), 1, n_fft)` in `float32`, where
        the first `n_fft // 2 + 1` channels compute the real part (`w * cos`)
        and the remaining `n_fft // 2 + 1` channels compute the imaginary part
        (`-w * sin`).
    """
    if n_fft < 2 or n_fft % 2 != 0:
        raise ValueError(f"n_fft must be an even integer >= 2, got {n_fft}")
    n_freqs = n_fft // 2 + 1
    n = np.arange(n_fft, dtype=np.float64)[None, :]
    k = np.arange(n_freqs, dtype=np.float64)[:, None]
    w = hann_window(n_fft, periodic=periodic)[None, :]
    angles = 2.0 * np.pi * k * n / float(n_fft)
    cos_k = w * np.cos(angles)
    sin_k = -w * np.sin(angles)
    kernels = np.concatenate([cos_k, sin_k], axis=0)[:, None, :].astype(np.float32)
    return kernels


@lru_cache(maxsize=32)
def _cached_dft_kernels_np(n_fft: int, periodic: bool = True) -> np.ndarray:
    kernels = build_dft_kernels(n_fft, periodic=periodic)
    kernels.setflags(write=False)
    return kernels


@lru_cache(maxsize=32)
def _cached_hann_window_np(n_fft: int, periodic: bool = True) -> np.ndarray:
    window = hann_window(n_fft, periodic=periodic).astype(np.float32)
    window.setflags(write=False)
    return window


def hz_to_mel(freq_hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(freq_hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def logfreq_bin_centers(
    n_bins: int,
    fmin: float = DEFAULT_FMIN,
    fmax: float = DEFAULT_FMAX,
    scale: str = "mel",
) -> np.ndarray:
    """Return the `n_bins` filter center frequencies (Hz) spanning `[fmin, fmax]`."""
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}")
    if not (0.0 < fmin < fmax):
        raise ValueError(f"Require 0 < fmin ({fmin}) < fmax ({fmax})")
    scale = scale.lower()
    if scale == "mel":
        mel_pts = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_bins, dtype=np.float64)
        return np.asarray(mel_to_hz(mel_pts), dtype=np.float64)
    if scale == "cqt":
        log_pts = np.linspace(math.log2(fmin), math.log2(fmax), n_bins, dtype=np.float64)
        return np.asarray(2.0 ** log_pts, dtype=np.float64)
    raise ValueError(f"Unknown scale {scale!r}; expected one of {VALID_FILTERBANKS}")


def build_logfreq_filterbank(
    sample_rate: int,
    n_fft: int,
    n_bins: int = DEFAULT_N_BINS,
    fmin: float = DEFAULT_FMIN,
    fmax: Optional[float] = DEFAULT_FMAX,
    scale: str = "mel",
) -> np.ndarray:
    """Build a row-normalized triangular mel or CQT-style log-frequency filterbank.

    Filter centers span `[fmin, fmax]` inclusively (so A0 = 27.5 Hz sits at bin 0's
    peak rather than its zero toe). When a narrow low-frequency filter (e.g. CQT or
    short-window STFT) falls strictly between adjacent FFT bins, linear interpolation
    between the bracketing bins prevents dead zero rows. Each row is normalized to
    sum to 1.0 so log-magnitude inputs remain uniformly scaled across frequency.

    Returns:
        Array of shape `(n_bins, n_fft // 2 + 1)` in `float32`.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if n_fft < 2 or n_fft % 2 != 0:
        raise ValueError(f"n_fft must be an even integer >= 2, got {n_fft}")
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}")

    nyquist = sample_rate / 2.0
    fmax_eff = nyquist if fmax is None else min(float(fmax), nyquist)
    if not (0.0 < fmin < fmax_eff <= nyquist):
        raise ValueError(f"Require 0 < fmin ({fmin}) < fmax ({fmax_eff}) <= nyquist ({nyquist})")

    scale = scale.lower()
    if scale == "mel":
        mel_centers = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax_eff), n_bins, dtype=np.float64)
        dm = float(mel_centers[1] - mel_centers[0]) if n_bins > 1 else float(hz_to_mel(fmax_eff) - hz_to_mel(fmin))
        mel_edges = np.concatenate([[max(0.0, mel_centers[0] - dm)], mel_centers, [mel_centers[-1] + dm]])
        hz_edges = np.clip(mel_to_hz(mel_edges), 0.0, nyquist)
    elif scale == "cqt":
        log_centers = np.linspace(math.log2(fmin), math.log2(fmax_eff), n_bins, dtype=np.float64)
        dlog = float(log_centers[1] - log_centers[0]) if n_bins > 1 else 1.0 / 12.0
        log_edges = np.concatenate([[log_centers[0] - dlog], log_centers, [log_centers[-1] + dlog]])
        hz_edges = np.clip(2.0 ** log_edges, 0.0, nyquist)
    else:
        raise ValueError(f"Unknown scale {scale!r}; expected one of {VALID_FILTERBANKS}")

    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, nyquist, n_freqs, dtype=np.float64)
    df = float(sample_rate) / float(n_fft)

    fb = np.zeros((n_bins, n_freqs), dtype=np.float64)
    for m in range(n_bins):
        f_left = float(hz_edges[m])
        f_center = float(hz_edges[m + 1])
        f_right = float(hz_edges[m + 2])

        if f_center > f_left:
            rising = (freqs - f_left) / (f_center - f_left)
        else:
            rising = np.where(freqs >= f_center, 1.0, 0.0)

        if f_right > f_center:
            falling = (f_right - freqs) / (f_right - f_center)
        else:
            # Occurs only when f_center == f_right == nyquist
            falling = np.where(freqs <= f_center, 1.0, 0.0)

        tri = np.maximum(0.0, np.minimum(rising, falling))
        weight_sum = float(np.sum(tri))
        if weight_sum <= 0.0:
            # Sub-bin fallback: linearly interpolate between the two bracketing FFT bins
            bin_pos = float(np.clip(f_center / df, 0.0, n_freqs - 1.0))
            k_lo = int(math.floor(bin_pos))
            k_hi = min(k_lo + 1, n_freqs - 1)
            alpha = bin_pos - k_lo
            tri[k_lo] += 1.0 - alpha
            tri[k_hi] += alpha
            weight_sum = float(np.sum(tri))

        fb[m] = tri / weight_sum

    return fb.astype(np.float32)


@lru_cache(maxsize=32)
def _cached_filterbank_np(
    sample_rate: int,
    n_fft: int,
    n_bins: int,
    fmin: float,
    fmax: float,
    scale: str,
) -> np.ndarray:
    fb = build_logfreq_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_bins=n_bins,
        fmin=fmin,
        fmax=fmax,
        scale=scale,
    )
    fb.setflags(write=False)
    return fb


def stft_frame_padding(num_samples: int, n_fft: int, hop_length: int) -> Tuple[int, int, int, int]:
    """Compute centered STFT slice/padding so frame `f` centers on sample `f * hop_length`.

    Matches the label grid in `labels.py` and `rust-plugins/src/common.rs`, where
    frame index `f` represents timestamp `f * duration_per_frame = f * hop_length / sr`.

    Returns:
        `(num_frames, raw_end, pad_left, pad_right)` such that taking
        `x[..., :raw_end]` and zero-padding `(pad_left, pad_right)` before a VALID
        strided-`hop_length` kernel-`n_fft` convolution produces exactly
        `num_frames = num_samples // hop_length` frames, with frame `f` reading
        original samples `[f * hop_length - n_fft // 2, f * hop_length + n_fft // 2)`.
    """
    num_frames = num_samples // hop_length
    if num_frames <= 0:
        raise ValueError(
            f"Input length ({num_samples}) must be >= hop_length ({hop_length})"
        )
    pad_left = n_fft // 2
    needed_len = (num_frames - 1) * hop_length + n_fft
    raw_needed_end = needed_len - pad_left
    if raw_needed_end <= num_samples:
        return num_frames, raw_needed_end, pad_left, 0
    return num_frames, num_samples, pad_left, raw_needed_end - num_samples


class STFTConv1d(eqx.Module):
    """In-graph Hann-windowed STFT with fast ``jnp.fft.rfft`` training path and Conv1d export path.

    When ``trainable=False`` and ``use_fft=True`` (default), computes the exact same
    Hann-windowed STFT via ``jnp.fft.rfft`` in O(N log N) time. When ``trainable=True``
    or ``use_fft=False`` (set explicitly during CoreML/StableHLO export in ``export.py``),
    computes ``(real, imag)`` via ``jax.lax.conv_general_dilated`` so export lowers cleanly
    through standard convolutions with zero FFT ops.

    Magnitude ``sqrt(real^2 + imag^2 + eps)`` and ``log1p(log_scale * mag)`` are always
    computed in float32 to prevent float16 overflow on squared DFT magnitudes.

    When ``trainable=False`` (default), DFT kernels are fetched as compile-time
    constants (``stablehlo.constant`` on export) and excluded from trainable
    PyTree leaves (immune to weight decay and optimizer state allocation).
    When ``trainable=True``, ``kernel`` is a trainable JAX array initialized to the
    exact Hann-windowed cos/sin basis.
    """

    kernel: Optional[Array]
    n_fft: int = eqx.field(static=True)
    hop_length: int = eqx.field(static=True)
    log_scale: float = eqx.field(static=True)
    periodic: bool = eqx.field(static=True)
    trainable: bool = eqx.field(static=True)
    eps: float = eqx.field(static=True)
    use_fft: bool = eqx.field(static=True)

    def __init__(
        self,
        n_fft: int,
        hop_length: int,
        *,
        log_scale: float = DEFAULT_LOG_SCALE,
        periodic: bool = True,
        trainable: bool = False,
        eps: float = STFT_MAG_EPS,
        use_fft: bool = True,
    ):
        if n_fft < 2 or n_fft % 2 != 0:
            raise ValueError(f"n_fft must be an even integer >= 2, got {n_fft}")
        if hop_length <= 0:
            raise ValueError(f"hop_length must be positive, got {hop_length}")
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.log_scale = float(log_scale)
        self.periodic = bool(periodic)
        self.trainable = bool(trainable)
        self.eps = float(eps)
        self.use_fft = bool(use_fft)
        if self.trainable:
            self.kernel = jnp.asarray(build_dft_kernels(self.n_fft, periodic=self.periodic), dtype=jnp.float32)
        else:
            self.kernel = None

    @property
    def n_freqs(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def num_buffer_elements(self) -> int:
        return 0 if self.trainable else 2 * self.n_freqs * self.n_fft

    def get_kernel(self) -> Array:
        if self.kernel is not None:
            return self.kernel.astype(jnp.float32)
        return jnp.asarray(_cached_dft_kernels_np(self.n_fft, self.periodic), dtype=jnp.float32)

    def _stft_conv1d(self, waveform_1d: Float[Array, "num_samples"]) -> Tuple[Array, Array]:
        num_samples = waveform_1d.shape[-1]
        _num_frames, raw_end, pad_left, pad_right = stft_frame_padding(
            num_samples, self.n_fft, self.hop_length
        )
        x = waveform_1d[:raw_end].astype(jnp.float32)[None, None, :]  # (N=1, C=1, L)
        kernels = self.get_kernel()  # (O=2*n_freqs, I=1, W=n_fft)
        y = jax.lax.conv_general_dilated(
            lhs=x,
            rhs=kernels,
            window_strides=(self.hop_length,),
            padding=((pad_left, pad_right),),
            dimension_numbers=("NCW", "OIW", "NCW"),
        )[0]  # (2*n_freqs, T)
        re, im = jnp.split(y, 2, axis=0)
        return jnp.transpose(re, (1, 0)), jnp.transpose(im, (1, 0))

    def _stft_rfft(self, waveform_1d: Float[Array, "num_samples"]) -> Tuple[Array, Array]:
        num_samples = waveform_1d.shape[-1]
        num_frames, raw_end, pad_left, pad_right = stft_frame_padding(
            num_samples, self.n_fft, self.hop_length
        )
        x = waveform_1d[:raw_end].astype(jnp.float32)
        padded = jnp.pad(x, (pad_left, pad_right), mode="constant")
        frame_starts = jnp.arange(num_frames, dtype=jnp.int32) * self.hop_length
        frames = jax.vmap(
            lambda s: jax.lax.dynamic_slice(padded, (s,), (self.n_fft,))
        )(frame_starts)  # (T, n_fft)
        window = jnp.asarray(_cached_hann_window_np(self.n_fft, self.periodic), dtype=jnp.float32)
        spec = jnp.fft.rfft(frames * window[None, :], axis=-1)
        return jnp.real(spec).astype(jnp.float32), jnp.imag(spec).astype(jnp.float32)

    def stft(
        self,
        waveform_1d: Float[Array, "num_samples"],
        *,
        use_fft: Optional[bool] = None,
    ) -> Tuple[Array, Array]:
        """Compute `(real, imag)` of shape `(T, n_freqs)` in float32 for a 1D waveform."""
        effective_use_fft = self.use_fft if use_fft is None else bool(use_fft)
        if effective_use_fft and not self.trainable:
            return self._stft_rfft(waveform_1d)
        return self._stft_conv1d(waveform_1d)

    def magnitude(
        self,
        waveform_1d: Float[Array, "num_samples"],
        *,
        use_fft: Optional[bool] = None,
    ) -> Array:
        """Compute STFT magnitude `sqrt(re^2 + im^2 + eps)` of shape `(T, n_freqs)`."""
        re, im = self.stft(waveform_1d, use_fft=use_fft)
        return jnp.sqrt(re * re + im * im + jnp.asarray(self.eps, dtype=jnp.float32))

    def __call__(
        self,
        waveform_1d: Float[Array, "num_samples"],
        *,
        use_fft: Optional[bool] = None,
    ) -> Array:
        """Compute log-compressed STFT magnitude `log1p(log_scale * mag)` of shape `(T, n_freqs)`."""
        mag = self.magnitude(waveform_1d, use_fft=use_fft)
        return jnp.log1p(jnp.asarray(self.log_scale, dtype=jnp.float32) * mag)


class LogFreqProjection(eqx.Module):
    """Linear projection from linear FFT bins to log-spaced (mel or CQT) bins.

    Initialized to row-normalized triangular filters covering `[fmin, fmax]`
    (default 27.5 Hz .. 8000 Hz, 229 bins). Frozen by default (`trainable=False`).
    """

    weight: Optional[Array]
    sample_rate: int = eqx.field(static=True)
    n_fft: int = eqx.field(static=True)
    n_bins: int = eqx.field(static=True)
    fmin: float = eqx.field(static=True)
    fmax: float = eqx.field(static=True)
    scale: str = eqx.field(static=True)
    trainable: bool = eqx.field(static=True)

    def __init__(
        self,
        sample_rate: int,
        n_fft: int,
        n_bins: int = DEFAULT_N_BINS,
        *,
        fmin: float = DEFAULT_FMIN,
        fmax: Optional[float] = DEFAULT_FMAX,
        scale: str = "mel",
        trainable: bool = False,
    ):
        nyquist = sample_rate / 2.0
        fmax_eff = nyquist if fmax is None else min(float(fmax), nyquist)
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.n_bins = int(n_bins)
        self.fmin = float(fmin)
        self.fmax = float(fmax_eff)
        self.scale = str(scale).lower()
        self.trainable = bool(trainable)

        # Validate early via filterbank construction
        fb = build_logfreq_filterbank(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            n_bins=self.n_bins,
            fmin=self.fmin,
            fmax=self.fmax,
            scale=self.scale,
        )
        if self.trainable:
            self.weight = jnp.asarray(fb, dtype=jnp.float32)
        else:
            self.weight = None

    @property
    def n_freqs(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def num_buffer_elements(self) -> int:
        return 0 if self.trainable else self.n_bins * self.n_freqs

    def get_weight(self) -> Array:
        if self.weight is not None:
            return self.weight.astype(jnp.float32)
        return jnp.asarray(
            _cached_filterbank_np(
                self.sample_rate,
                self.n_fft,
                self.n_bins,
                self.fmin,
                self.fmax,
                self.scale,
            ),
            dtype=jnp.float32,
        )

    def __call__(self, log_mag: Float[Array, "frames n_freqs"]) -> Float[Array, "frames n_bins"]:
        weight = self.get_weight()  # (n_bins, n_freqs)
        return jnp.matmul(log_mag.astype(jnp.float32), jnp.transpose(weight, (1, 0)))


def _channel_layer_norm_2d(norm: eqx.nn.LayerNorm, x: Array) -> Array:
    """Apply channel-wise LayerNorm independently at every `(time, freq)` position."""
    x_tfc = jnp.transpose(x.astype(jnp.float32), (1, 2, 0))
    out_tfc = jax.vmap(jax.vmap(norm))(x_tfc)
    return jnp.transpose(out_tfc, (2, 0, 1)).astype(x.dtype)


class AcousticConv2dBlock(eqx.Module):
    """Residual 2D conv block sharing weights across time and log-frequency.

    Preserves the time dimension (`stride_time = 1`) and optionally downsamples
    frequency by `stride_freq` (default 2: `(T, F) -> (T, (F + 1) // 2)`).
    """

    conv1: eqx.nn.Conv2d
    norm1: eqx.nn.LayerNorm
    conv2: eqx.nn.Conv2d
    norm2: eqx.nn.LayerNorm
    skip_proj: eqx.nn.Conv2d
    stochastic_depth_dropout: StochasticDepthDropout
    stride_freq: int = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        stride_freq: int = 2,
        sdd_rate: float = 0.0,
        key: Optional[PRNGKeyArray] = None,
    ):
        if stride_freq not in (1, 2):
            raise ValueError(f"stride_freq must be 1 or 2, got {stride_freq}")
        self.stride_freq = int(stride_freq)
        k1, k2, k_skip = _split_key(key, 3)
        self.conv1 = eqx.nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=((1, 1), (1, 1)),
            key=k1,
        )
        self.norm1 = eqx.nn.LayerNorm(out_channels)
        self.conv2 = eqx.nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=(3, 3),
            stride=(1, self.stride_freq),
            padding=((1, 1), (1, 1)),
            key=k2,
        )
        self.norm2 = eqx.nn.LayerNorm(out_channels)
        self.skip_proj = eqx.nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(1, 1),
            stride=(1, self.stride_freq),
            padding=((0, 0), (0, 0)),
            use_bias=False,
            key=k_skip,
        )
        self.stochastic_depth_dropout = StochasticDepthDropout(sdd_rate)

    def __call__(
        self,
        x: Float[Array, "channels frames freq"],
        *,
        enable_dropout: bool = False,
        key: Optional[PRNGKeyArray] = None,
    ) -> Float[Array, "out_channels frames out_freq"]:
        h = self.conv1(x)
        h = _channel_layer_norm_2d(self.norm1, h)
        h = jax.nn.gelu(h)

        h = self.conv2(h)
        h = _channel_layer_norm_2d(self.norm2, h)
        h = jax.nn.gelu(h)

        inference = self.stochastic_depth_dropout.inference or (not enable_dropout)
        h = self.stochastic_depth_dropout(h, inference=inference, key=key)
        return h + self.skip_proj(x)


class FreqToKeyProjection(eqx.Module):
    """ANE-friendly harmonic projection from `(C_in, T, F_grid)` to `(T, K, out_dim)`.

    Maps local 2D acoustic features onto `K` piano-key-aligned tokens (e.g. `K = 88`)
    using:
      1. Pointwise channel projection `C_in -> out_dim` (`x @ W.T + b`),
      2. Per-channel learned frequency gathering `(C, T, F_grid) @ (C, F_grid, K)` so
         each feature channel can independently attend to fundamental, upper harmonics,
         and transient bands for every piano key,
      3. Pointwise channel mixing `out_dim -> out_dim` + FP32 LayerNorm.

    Uses only static dense matmuls (single batched `dot_general`) with zero `scatter`
    or dynamic ops for clean CoreML / Apple Neural Engine lowering.
    """

    in_proj: eqx.nn.Linear
    freq_weight: Array
    freq_bias: Array
    out_proj: eqx.nn.Linear
    out_norm: eqx.nn.LayerNorm
    in_freq_bins: int = eqx.field(static=True)
    out_freq_tokens: int = eqx.field(static=True)
    out_dim: int = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        in_freq_bins: int,
        out_freq_tokens: int,
        out_dim: int,
        *,
        key: Optional[PRNGKeyArray] = None,
    ):
        k_in, k_freq, k_out = _split_key(key, 3)
        self.in_freq_bins = int(in_freq_bins)
        self.out_freq_tokens = int(out_freq_tokens)
        self.out_dim = int(out_dim)
        self.in_proj = eqx.nn.Linear(int(in_channels), self.out_dim, key=k_in)
        scale = 1.0 / math.sqrt(max(1, self.in_freq_bins))
        if k_freq is None:
            self.freq_weight = jnp.zeros(
                (self.out_dim, self.out_freq_tokens, self.in_freq_bins), dtype=jnp.float32
            )
        else:
            self.freq_weight = (
                jax.random.normal(
                    k_freq,
                    (self.out_dim, self.out_freq_tokens, self.in_freq_bins),
                    dtype=jnp.float32,
                )
                * scale
            )
        self.freq_bias = jnp.zeros((self.out_freq_tokens, self.out_dim), dtype=jnp.float32)
        self.out_proj = eqx.nn.Linear(self.out_dim, self.out_dim, key=k_out)
        self.out_norm = eqx.nn.LayerNorm(self.out_dim)

    def __call__(
        self,
        x: Float[Array, "in_channels frames in_freq"],
    ) -> Float[Array, "frames out_freq_tokens out_dim"]:
        # (C_in, T, F) -> (T, F, C_in) -> (T, F, C)
        h = jnp.transpose(x, (1, 2, 0))
        h = h @ jnp.transpose(self.in_proj.weight) + self.in_proj.bias
        h = jax.nn.gelu(h)

        # Per-channel frequency gather: (C, T, F) @ (C, F, K) -> (C, T, K) -> (T, K, C)
        h_ctf = jnp.transpose(h, (2, 0, 1))
        w_cfk = jnp.transpose(self.freq_weight, (0, 2, 1)).astype(h.dtype)
        h_ctk = jax.lax.dot_general(
            h_ctf,
            w_cfk,
            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        )
        h_tkc = jnp.transpose(h_ctk, (1, 2, 0)) + self.freq_bias[None, :, :].astype(h.dtype)

        # Channel mix + FP32 LayerNorm
        h_tkc = h_tkc @ jnp.transpose(self.out_proj.weight) + self.out_proj.bias
        return jax.vmap(jax.vmap(self.out_norm))(h_tkc.astype(jnp.float32)).astype(h_tkc.dtype)


class AcousticConv2dBackbone(eqx.Module):
    """2D translation-invariant conv stack along `(time, log-freq)` + readout projection.

    When `preserve_freq=False` (default, 1D Transformer backbone), applies `len(channels)`
    stride-`(1, 2)` `AcousticConv2dBlock` stages, then flattens `(C, F_out)` into per-frame
    vectors `(T, out_dim)`.

    When `preserve_freq=True` (Dual-Axis Transformer backbone), downsamples frequency on
    at most `max_freq_downsamples` stages (default 2, e.g. `229 -> 115 -> 58 -> 58`) to
    retain semitone-scale resolution, then maps `(C_last, T, F_grid)` via
    `FreqToKeyProjection` onto `(T, out_freq_tokens, out_dim)` pitch-aligned tokens.
    """

    blocks: list[AcousticConv2dBlock]
    out_proj: Optional[eqx.nn.Linear]
    out_norm: Optional[eqx.nn.LayerNorm]
    freq_to_key: Optional[FreqToKeyProjection]
    out_freq_bins: int = eqx.field(static=True)
    out_dim: int = eqx.field(static=True)
    preserve_freq: bool = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        freq_bins: int,
        channels: Sequence[int],
        out_dim: int,
        *,
        sdd_rate: float = 0.0,
        preserve_freq: bool = False,
        out_freq_tokens: int = 88,
        max_freq_downsamples: int = 2,
        key: Optional[PRNGKeyArray] = None,
    ):
        num_blocks = len(channels)
        if num_blocks == 0:
            raise ValueError("AcousticConv2dBackbone requires at least one conv stage")
        keys = _split_key(key, num_blocks + 1)
        block_keys = keys[:num_blocks]
        proj_key = keys[-1]

        if num_blocks > 1:
            sdd_rates = [sdd_rate * i / (num_blocks - 1) for i in range(num_blocks)]
        else:
            sdd_rates = [0.0]

        self.preserve_freq = bool(preserve_freq)
        self.blocks = []
        c_in = int(in_channels)
        freq = int(freq_bins)
        for idx, (c_out, block_sdd, b_key) in enumerate(zip(channels, sdd_rates, block_keys)):
            stride_f = 2 if (not self.preserve_freq or idx < int(max_freq_downsamples)) else 1
            self.blocks.append(
                AcousticConv2dBlock(
                    c_in,
                    int(c_out),
                    stride_freq=stride_f,
                    sdd_rate=block_sdd,
                    key=b_key,
                )
            )
            c_in = int(c_out)
            if stride_f == 2:
                freq = (freq + 1) // 2

        self.out_freq_bins = freq
        self.out_dim = int(out_dim)
        if self.preserve_freq:
            self.out_proj = None
            self.out_norm = None
            self.freq_to_key = FreqToKeyProjection(
                in_channels=c_in,
                in_freq_bins=freq,
                out_freq_tokens=int(out_freq_tokens),
                out_dim=self.out_dim,
                key=proj_key,
            )
        else:
            flat_dim = c_in * freq
            self.out_proj = eqx.nn.Linear(flat_dim, self.out_dim, key=proj_key)
            self.out_norm = eqx.nn.LayerNorm(self.out_dim)
            self.freq_to_key = None

    def __call__(
        self,
        spec: Float[Array, "in_channels frames freq"],
        *,
        enable_dropout: bool = False,
        key: Optional[PRNGKeyArray] = None,
    ) -> Array:
        block_keys = _split_key(key, len(self.blocks))
        h = spec
        for block, b_key in zip(self.blocks, block_keys):
            h = block(h, enable_dropout=enable_dropout, key=b_key)
        if self.preserve_freq:
            return self.freq_to_key(h)
        # Flatten (C, T, F_out) -> (T, C * F_out)
        c_out, num_frames, f_out = h.shape
        h = jnp.transpose(h, (1, 0, 2)).reshape(num_frames, c_out * f_out)
        h = jax.vmap(self.out_proj)(h)
        return jax.vmap(self.out_norm)(h.astype(jnp.float32)).astype(h.dtype)


def _prepare_audio_channels(samples: Float[Array, "channels num_samples"], mono: bool) -> Array:
    """Average stereo to mono `(1, L)` when `mono=True`, else keep `(C, L)`."""
    if samples.ndim == 1:
        return samples[None, :]
    if mono:
        return jnp.mean(samples.astype(jnp.float32), axis=0, keepdims=True)
    return samples


class DFTStem(eqx.Module):
    """Single-resolution in-graph STFT -> log1p -> log-freq projection -> 2D conv backbone."""

    stft: STFTConv1d
    freq_proj: LogFreqProjection
    backbone: AcousticConv2dBackbone
    sample_rate: int = eqx.field(static=True)
    mono: bool = eqx.field(static=True)
    trainable_frontend: bool = eqx.field(static=True)
    preserve_freq: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        n_fft: int = DEFAULT_BASE_N_FFT,
        hop_length: int = 320,
        n_bins: int = DEFAULT_N_BINS,
        fmin: float = DEFAULT_FMIN,
        fmax: Optional[float] = DEFAULT_FMAX,
        filterbank: str = "mel",
        log_scale: float = DEFAULT_LOG_SCALE,
        mono: bool = True,
        trainable_frontend: bool = False,
        use_fft: bool = True,
        backbone_channels: Sequence[int] = DEFAULT_BACKBONE_CHANNELS,
        out_dim: int = 256,
        sdd_rate: float = 0.0,
        preserve_freq: bool = False,
        out_freq_tokens: int = 88,
        max_freq_downsamples: int = 2,
        key: Optional[PRNGKeyArray] = None,
    ):
        self.sample_rate = int(sample_rate)
        self.mono = bool(mono)
        self.trainable_frontend = bool(trainable_frontend)
        self.preserve_freq = bool(preserve_freq)
        self.stft = STFTConv1d(
            n_fft=n_fft,
            hop_length=hop_length,
            log_scale=log_scale,
            trainable=self.trainable_frontend,
            use_fft=use_fft,
        )
        self.freq_proj = LogFreqProjection(
            sample_rate=sample_rate,
            n_fft=n_fft,
            n_bins=n_bins,
            fmin=fmin,
            fmax=fmax,
            scale=filterbank,
            trainable=self.trainable_frontend,
        )
        in_channels = 1 if self.mono else 2
        self.backbone = AcousticConv2dBackbone(
            in_channels=in_channels,
            freq_bins=n_bins,
            channels=backbone_channels,
            out_dim=out_dim,
            sdd_rate=sdd_rate,
            preserve_freq=self.preserve_freq,
            out_freq_tokens=out_freq_tokens,
            max_freq_downsamples=max_freq_downsamples,
            key=key,
        )

    @property
    def num_buffer_elements(self) -> int:
        return self.stft.num_buffer_elements + self.freq_proj.num_buffer_elements

    def extract_spectrogram(
        self,
        samples: Float[Array, "channels num_samples"],
        *,
        use_fft: Optional[bool] = None,
    ) -> Array:
        """Compute `(C_audio, T, n_bins)` log-frequency spectrogram in float32."""
        audio = _prepare_audio_channels(samples, self.mono)
        # Apply STFT + log-freq projection identically across each audio channel
        return jax.vmap(lambda ch: self.freq_proj(self.stft(ch, use_fft=use_fft)))(audio)

    def __call__(
        self,
        samples: Float[Array, "channels num_samples"],
        *,
        enable_dropout: bool = False,
        key: Optional[PRNGKeyArray] = None,
        use_fft: Optional[bool] = None,
    ) -> Array:
        backbone_dtype = self.backbone.blocks[0].conv1.weight.dtype
        spec = self.extract_spectrogram(samples, use_fft=use_fft).astype(backbone_dtype)
        return self.backbone(spec, enable_dropout=enable_dropout, key=key)


class MultiResDFTStem(eqx.Module):
    """Dual-resolution (long + short window) STFT stem.

    Pairs the standard long window (2048 @ 16 kHz, 128 ms) for pitch resolution with a
    short window (512 @ 16 kHz, 32 ms) for sharp attack transients. Both resolutions
    share the exact same `hop_length` and sample-centered framing.

    - When `fuse_channels=True` (used by `dual-axis`), both long and short STFTs are
      projected onto the same `long_n_bins` log-frequency grid and stacked along the
      channel axis `(2 * C_audio, T, long_n_bins)` so every `(time, freq)` position
      has aligned pitch and transient evidence with no artificial frequency seam.
    - When `fuse_channels=False` (legacy 1D transformer path), concatenates
      `(long_n_bins + short_n_bins)` along frequency.
    """

    long_stft: STFTConv1d
    long_freq_proj: LogFreqProjection
    short_stft: STFTConv1d
    short_freq_proj: LogFreqProjection
    backbone: AcousticConv2dBackbone
    sample_rate: int = eqx.field(static=True)
    mono: bool = eqx.field(static=True)
    trainable_frontend: bool = eqx.field(static=True)
    fuse_channels: bool = eqx.field(static=True)
    preserve_freq: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        long_n_fft: int = DEFAULT_BASE_N_FFT,
        short_n_fft: int = DEFAULT_BASE_SHORT_N_FFT,
        hop_length: int = 320,
        long_n_bins: int = DEFAULT_N_BINS,
        short_n_bins: int = DEFAULT_SHORT_N_BINS,
        fmin: float = DEFAULT_FMIN,
        fmax: Optional[float] = DEFAULT_FMAX,
        filterbank: str = "mel",
        log_scale: float = DEFAULT_LOG_SCALE,
        mono: bool = True,
        trainable_frontend: bool = False,
        use_fft: bool = True,
        backbone_channels: Sequence[int] = DEFAULT_BACKBONE_CHANNELS,
        out_dim: int = 256,
        sdd_rate: float = 0.0,
        fuse_channels: bool = False,
        preserve_freq: bool = False,
        out_freq_tokens: int = 88,
        max_freq_downsamples: int = 2,
        key: Optional[PRNGKeyArray] = None,
    ):
        self.sample_rate = int(sample_rate)
        self.mono = bool(mono)
        self.trainable_frontend = bool(trainable_frontend)
        self.fuse_channels = bool(fuse_channels)
        self.preserve_freq = bool(preserve_freq)
        effective_short_bins = int(long_n_bins) if self.fuse_channels else int(short_n_bins)
        self.long_stft = STFTConv1d(
            n_fft=long_n_fft,
            hop_length=hop_length,
            log_scale=log_scale,
            trainable=self.trainable_frontend,
            use_fft=use_fft,
        )
        self.long_freq_proj = LogFreqProjection(
            sample_rate=sample_rate,
            n_fft=long_n_fft,
            n_bins=long_n_bins,
            fmin=fmin,
            fmax=fmax,
            scale=filterbank,
            trainable=self.trainable_frontend,
        )
        self.short_stft = STFTConv1d(
            n_fft=short_n_fft,
            hop_length=hop_length,
            log_scale=log_scale,
            trainable=self.trainable_frontend,
            use_fft=use_fft,
        )
        self.short_freq_proj = LogFreqProjection(
            sample_rate=sample_rate,
            n_fft=short_n_fft,
            n_bins=effective_short_bins,
            fmin=fmin,
            fmax=fmax,
            scale=filterbank,
            trainable=self.trainable_frontend,
        )
        base_channels = 1 if self.mono else 2
        in_channels = (2 * base_channels) if self.fuse_channels else base_channels
        freq_bins = int(long_n_bins) if self.fuse_channels else (int(long_n_bins) + effective_short_bins)
        self.backbone = AcousticConv2dBackbone(
            in_channels=in_channels,
            freq_bins=freq_bins,
            channels=backbone_channels,
            out_dim=out_dim,
            sdd_rate=sdd_rate,
            preserve_freq=self.preserve_freq,
            out_freq_tokens=out_freq_tokens,
            max_freq_downsamples=max_freq_downsamples,
            key=key,
        )

    @property
    def num_buffer_elements(self) -> int:
        return (
            self.long_stft.num_buffer_elements
            + self.long_freq_proj.num_buffer_elements
            + self.short_stft.num_buffer_elements
            + self.short_freq_proj.num_buffer_elements
        )

    def extract_spectrogram(
        self,
        samples: Float[Array, "channels num_samples"],
        *,
        use_fft: Optional[bool] = None,
    ) -> Array:
        """Compute multi-resolution spectrogram aligned as channels or concatenated along freq."""
        audio = _prepare_audio_channels(samples, self.mono)
        long_spec = jax.vmap(lambda ch: self.long_freq_proj(self.long_stft(ch, use_fft=use_fft)))(audio)
        short_spec = jax.vmap(lambda ch: self.short_freq_proj(self.short_stft(ch, use_fft=use_fft)))(audio)
        if self.fuse_channels:
            return jnp.concatenate([long_spec, short_spec], axis=0)
        return jnp.concatenate([long_spec, short_spec], axis=-1)

    def __call__(
        self,
        samples: Float[Array, "channels num_samples"],
        *,
        enable_dropout: bool = False,
        key: Optional[PRNGKeyArray] = None,
        use_fft: Optional[bool] = None,
    ) -> Array:
        backbone_dtype = self.backbone.blocks[0].conv1.weight.dtype
        spec = self.extract_spectrogram(samples, use_fft=use_fft).astype(backbone_dtype)
        return self.backbone(spec, enable_dropout=enable_dropout, key=key)


def is_dft_frontend_path(path) -> bool:
    """Return True if a JAX PyTree key path belongs to learnable DFT/projection weights."""
    return (
        len(path) >= 2
        and getattr(path[0], "name", None) == "dft_stem"
        and getattr(path[1], "name", None) in DFT_FRONTEND_SUBMODULES
    )
