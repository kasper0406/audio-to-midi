"""In-graph Fourier-transform stems and 2D log-frequency acoustic backbones.

Implements strided-Conv1d STFT front ends (using fixed Hann-windowed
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

VALID_STEMS = ("dft", "dft-multires", "dft-harmonic")
DEFAULT_HOP_LENGTH = 320
VALID_FILTERBANKS: Tuple[str, ...] = ("mel", "cqt")

DEFAULT_SAMPLE_RATE: int = 16_000
DEFAULT_BASE_N_FFT: int = 2048
DEFAULT_BASE_SHORT_N_FFT: int = 512
DEFAULT_N_BINS: int = 229
DEFAULT_SHORT_N_BINS: int = 128
DEFAULT_FMIN: float = 27.5  # A0 (MIDI 21)
DEFAULT_FMAX: float = 8000.0
DEFAULT_LOG_SCALE: float = 1.0
DEFAULT_BACKBONE_CHANNELS: Tuple[int, ...] = (32, 48, 64)
STFT_MAG_EPS: float = 1e-8

DEFAULT_HARMONIC_BINS_PER_OCTAVE: int = 36
DEFAULT_HARMONIC_BASE_BINS: int = 264  # 88 piano keys * 3 bins/semitone
DEFAULT_HARMONIC_MULTIPLIERS: Tuple[int, ...] = (1, 2, 3)
DEFAULT_HARMONIC_CONTRAST_SCALE: float = 20.0
DEFAULT_HARMONIC_FLOOR_FRAMES: int = 15
DEFAULT_HARMONIC_FLOOR_TAU: float = 0.15
DEFAULT_HARMONIC_CONTRAST_MARGIN: float = 0.15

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

    hop_cfg = conf.get("dft_hop_length", None)
    hop_length = DEFAULT_HOP_LENGTH if hop_cfg is None else int(hop_cfg)
    if hop_length <= 0:
        raise ValueError(f"dft_hop_length must be positive, got {hop_length}")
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

    mono = bool(conf.get("stem_mono", False))
    backbone_channels = tuple(int(c) for c in conf.get("dft_backbone_channels", DEFAULT_BACKBONE_CHANNELS))
    if len(backbone_channels) == 0 or any(c <= 0 for c in backbone_channels):
        raise ValueError(f"dft_backbone_channels must be a non-empty sequence of positive ints, got {backbone_channels}")

    harmonic_bins_per_octave = int(
        conf.get("harmonic_bins_per_octave", DEFAULT_HARMONIC_BINS_PER_OCTAVE)
    )
    if harmonic_bins_per_octave < 12:
        raise ValueError(
            f"harmonic_bins_per_octave must be >= 12, got {harmonic_bins_per_octave}"
        )
    harmonic_base_bins = int(conf.get("harmonic_base_bins", DEFAULT_HARMONIC_BASE_BINS))
    if harmonic_base_bins <= 0:
        raise ValueError(f"harmonic_base_bins must be positive, got {harmonic_base_bins}")
    harmonic_contrast_scale = float(
        conf.get("harmonic_contrast_scale", DEFAULT_HARMONIC_CONTRAST_SCALE)
    )
    if (
        not math.isfinite(harmonic_contrast_scale)
        or not np.isfinite(np.float32(harmonic_contrast_scale))
        or float(np.float32(harmonic_contrast_scale)) <= 0.0
    ):
        raise ValueError(
            f"harmonic_contrast_scale must be finite and positive in float32, got {harmonic_contrast_scale}"
        )
    harmonic_floor_frames = int(conf.get("harmonic_floor_frames", DEFAULT_HARMONIC_FLOOR_FRAMES))
    if harmonic_floor_frames <= 0:
        raise ValueError(f"harmonic_floor_frames must be positive, got {harmonic_floor_frames}")
    harmonic_floor_tau = float(conf.get("harmonic_floor_tau", DEFAULT_HARMONIC_FLOOR_TAU))
    tau_f32 = np.float32(harmonic_floor_tau)
    with np.errstate(over="ignore", divide="ignore"):
        inv_tau_ok = bool(np.isfinite(np.float32(1.0) / tau_f32))
    if (
        not math.isfinite(harmonic_floor_tau)
        or not np.isfinite(tau_f32)
        or float(tau_f32) <= 0.0
        or not inv_tau_ok
    ):
        raise ValueError(
            f"harmonic_floor_tau must have a finite positive float32 value and reciprocal, got {harmonic_floor_tau}"
        )
    harmonic_contrast_margin = float(
        conf.get("harmonic_contrast_margin", DEFAULT_HARMONIC_CONTRAST_MARGIN)
    )
    if (
        not math.isfinite(harmonic_contrast_margin)
        or not np.isfinite(np.float32(harmonic_contrast_margin))
        or float(np.float32(harmonic_contrast_margin)) < 0.0
    ):
        raise ValueError(
            f"harmonic_contrast_margin must be finite and >= 0.0 in float32, got {harmonic_contrast_margin}"
        )

    return {
        "stem": stem,
        "sample_rate": sample_rate,
        "n_fft": n_fft,
        "short_n_fft": short_n_fft,
        "hop_length": hop_length,
        "n_bins": n_bins,
        "short_n_bins": short_n_bins,
        "fmin": fmin,
        "fmax": fmax,
        "filterbank": filterbank,
        "log_scale": log_scale,
        "mono": mono,
        "backbone_channels": backbone_channels,
        "harmonic_bins_per_octave": harmonic_bins_per_octave,
        "harmonic_base_bins": harmonic_base_bins,
        "harmonic_contrast_scale": harmonic_contrast_scale,
        "harmonic_floor_frames": harmonic_floor_frames,
        "harmonic_floor_tau": harmonic_floor_tau,
        "harmonic_contrast_margin": harmonic_contrast_margin,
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


def harmonic_bin_centers(
    n_bins: int,
    fmin: float = DEFAULT_FMIN,
    bins_per_octave: int = DEFAULT_HARMONIC_BINS_PER_OCTAVE,
    *,
    center_offset: int = 1,
) -> np.ndarray:
    """Return constant-ratio geometric bin centers `f[i] = fmin * 2^((i - center_offset) / B)`.

    With defaults (`fmin=27.5 Hz`, `bins_per_octave=36`, `center_offset=1`), every piano key
    `k in 0..87` (MIDI 21..108) lands at exact bin `3 * k + 1` (`1, 4, 7, ..., 262`), and
    harmonics `2f` and `3f` correspond to exact constant integer bin shifts `+36` and `+57`.
    """
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}")
    if fmin <= 0.0:
        raise ValueError(f"fmin must be positive, got {fmin}")
    if bins_per_octave <= 0:
        raise ValueError(f"bins_per_octave must be positive, got {bins_per_octave}")
    idx = np.arange(n_bins, dtype=np.float64)
    return np.asarray(fmin * (2.0 ** ((idx - float(center_offset)) / float(bins_per_octave))), dtype=np.float64)


def harmonic_bin_shifts(
    harmonics: Sequence[int] = DEFAULT_HARMONIC_MULTIPLIERS,
    bins_per_octave: int = DEFAULT_HARMONIC_BINS_PER_OCTAVE,
) -> Tuple[int, ...]:
    """Return constant integer bin shifts `round(B * log2(h))` for each harmonic multiplier `h`."""
    if bins_per_octave <= 0:
        raise ValueError(f"bins_per_octave must be positive, got {bins_per_octave}")
    shifts: list[int] = []
    for h in harmonics:
        h_int = int(h)
        if h_int < 1:
            raise ValueError(f"Harmonic multiplier must be >= 1, got {h}")
        shifts.append(int(round(float(bins_per_octave) * math.log2(float(h_int)))))
    if not shifts:
        raise ValueError("harmonics must be non-empty")
    return tuple(shifts)


def count_valid_harmonic_bins(
    max_bins: int,
    fmin: float,
    fmax: float,
    bins_per_octave: int = DEFAULT_HARMONIC_BINS_PER_OCTAVE,
    *,
    center_offset: int = 1,
) -> int:
    """Count leading bins on the geometric harmonic grid whose center frequency is `<= fmax`."""
    centers = harmonic_bin_centers(
        max_bins,
        fmin=fmin,
        bins_per_octave=bins_per_octave,
        center_offset=center_offset,
    )
    valid = int(np.sum(centers <= float(fmax) + 1e-9))
    return max(1, min(int(max_bins), valid))


def build_harmonic_filterbank(
    sample_rate: int,
    n_fft: int,
    n_bins: int,
    fmin: float = DEFAULT_FMIN,
    fmax: Optional[float] = DEFAULT_FMAX,
    bins_per_octave: int = DEFAULT_HARMONIC_BINS_PER_OCTAVE,
    *,
    center_offset: int = 1,
) -> np.ndarray:
    """Build a row-normalized triangular filterbank on an exact constant-ratio geometric grid.

    Filter centers follow `f[m] = fmin * 2^((m - center_offset) / bins_per_octave)` with
    triangular edges `(f[m - 1], f[m], f[m + 1])` clamped to `[0, nyquist]`. Narrow low-frequency
    filters that fall strictly between adjacent FFT bins fall back to linear interpolation between
    the bracketing FFT bins so every row sums to 1.0 with zero dead rows.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if n_fft < 2 or n_fft % 2 != 0:
        raise ValueError(f"n_fft must be an even integer >= 2, got {n_fft}")
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}")
    if bins_per_octave <= 0:
        raise ValueError(f"bins_per_octave must be positive, got {bins_per_octave}")

    nyquist = sample_rate / 2.0
    fmax_eff = nyquist if fmax is None else min(float(fmax), nyquist)
    if not (0.0 < fmin < fmax_eff <= nyquist):
        raise ValueError(f"Require 0 < fmin ({fmin}) < fmax ({fmax_eff}) <= nyquist ({nyquist})")

    edge_idx = np.arange(-1, n_bins + 1, dtype=np.float64)
    raw_edges = fmin * (2.0 ** ((edge_idx - float(center_offset)) / float(bins_per_octave)))
    if float(raw_edges[-2]) > fmax_eff + 1e-9:
        raise ValueError(
            f"Top harmonic bin center ({raw_edges[-2]:.2f} Hz) exceeds fmax ({fmax_eff:.2f} Hz); "
            "use count_valid_harmonic_bins() to bound n_bins"
        )
    hz_edges = np.clip(raw_edges, 0.0, nyquist)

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
            falling = np.where(freqs <= f_center, 1.0, 0.0)

        tri = np.maximum(0.0, np.minimum(rising, falling))
        weight_sum = float(np.sum(tri))
        if weight_sum <= 0.0:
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
def _cached_harmonic_filterbank_np(
    sample_rate: int,
    n_fft: int,
    n_bins: int,
    fmin: float,
    fmax: float,
    bins_per_octave: int,
    center_offset: int,
) -> np.ndarray:
    fb = build_harmonic_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_bins=n_bins,
        fmin=fmin,
        fmax=fmax,
        bins_per_octave=bins_per_octave,
        center_offset=center_offset,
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

    The FFT path computes the Hann-windowed STFT in O(N log N) time. The
    Conv1d path uses fixed real and imaginary kernels for StableHLO export.
    Magnitude and log compression use float32 to avoid float16 overflow.
    """

    n_fft: int = eqx.field(static=True)
    hop_length: int = eqx.field(static=True)
    log_scale: float = eqx.field(static=True)
    periodic: bool = eqx.field(static=True)
    eps: float = eqx.field(static=True)
    use_fft: bool = eqx.field(static=True)

    def __init__(
        self,
        n_fft: int,
        hop_length: int,
        *,
        log_scale: float = DEFAULT_LOG_SCALE,
        periodic: bool = True,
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
        self.eps = float(eps)
        self.use_fft = bool(use_fft)

    @property
    def n_freqs(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def num_buffer_elements(self) -> int:
        return 2 * self.n_freqs * self.n_fft

    def get_kernel(self) -> Array:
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
        if effective_use_fft:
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

    def linear_magnitude(
        self,
        waveform_1d: Float[Array, "num_samples"],
        *,
        use_fft: Optional[bool] = None,
    ) -> Array:
        """Compute zero-anchored STFT magnitude `max(sqrt(re^2 + im^2 + eps) - sqrt(eps), 0)`.

        Preserves smooth finite gradients near zero while returning exact `0.0` on digital
        silence so high-gain contrast transforms (`log1p(20 * P)`) remain strictly zero.
        """
        mag = self.magnitude(waveform_1d, use_fft=use_fft)
        eps_floor = jnp.asarray(math.sqrt(self.eps), dtype=jnp.float32)
        return jnp.maximum(mag - eps_floor, jnp.float32(0.0))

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
    (default 27.5 Hz .. 8000 Hz, 229 bins). The filters are frozen.
    """

    sample_rate: int = eqx.field(static=True)
    n_fft: int = eqx.field(static=True)
    n_bins: int = eqx.field(static=True)
    fmin: float = eqx.field(static=True)
    fmax: float = eqx.field(static=True)
    scale: str = eqx.field(static=True)

    def __init__(
        self,
        sample_rate: int,
        n_fft: int,
        n_bins: int = DEFAULT_N_BINS,
        *,
        fmin: float = DEFAULT_FMIN,
        fmax: Optional[float] = DEFAULT_FMAX,
        scale: str = "mel",
    ):
        nyquist = sample_rate / 2.0
        fmax_eff = nyquist if fmax is None else min(float(fmax), nyquist)
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.n_bins = int(n_bins)
        self.fmin = float(fmin)
        self.fmax = float(fmax_eff)
        self.scale = str(scale).lower()

        # Validate early via filterbank construction
        _cached_filterbank_np(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            n_bins=self.n_bins,
            fmin=self.fmin,
            fmax=self.fmax,
            scale=self.scale,
        )

    @property
    def n_freqs(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def num_buffer_elements(self) -> int:
        return self.n_bins * self.n_freqs

    def get_weight(self) -> Array:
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


class HarmonicFilterProjection(eqx.Module):
    """Frozen linear projection from linear FFT magnitudes onto an exact geometric harmonic grid."""

    sample_rate: int = eqx.field(static=True)
    n_fft: int = eqx.field(static=True)
    n_bins: int = eqx.field(static=True)
    fmin: float = eqx.field(static=True)
    fmax: float = eqx.field(static=True)
    bins_per_octave: int = eqx.field(static=True)
    center_offset: int = eqx.field(static=True)

    def __init__(
        self,
        sample_rate: int,
        n_fft: int,
        n_bins: int,
        *,
        fmin: float = DEFAULT_FMIN,
        fmax: Optional[float] = DEFAULT_FMAX,
        bins_per_octave: int = DEFAULT_HARMONIC_BINS_PER_OCTAVE,
        center_offset: int = 1,
    ):
        nyquist = sample_rate / 2.0
        fmax_eff = nyquist if fmax is None else min(float(fmax), nyquist)
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.n_bins = int(n_bins)
        self.fmin = float(fmin)
        self.fmax = float(fmax_eff)
        self.bins_per_octave = int(bins_per_octave)
        self.center_offset = int(center_offset)

        _cached_harmonic_filterbank_np(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            n_bins=self.n_bins,
            fmin=self.fmin,
            fmax=self.fmax,
            bins_per_octave=self.bins_per_octave,
            center_offset=self.center_offset,
        )

    @property
    def n_freqs(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def num_buffer_elements(self) -> int:
        return self.n_bins * self.n_freqs

    def get_weight(self) -> Array:
        return jnp.asarray(
            _cached_harmonic_filterbank_np(
                self.sample_rate,
                self.n_fft,
                self.n_bins,
                self.fmin,
                self.fmax,
                self.bins_per_octave,
                self.center_offset,
            ),
            dtype=jnp.float32,
        )

    def __call__(self, lin_mag: Float[Array, "frames n_freqs"]) -> Float[Array, "frames n_bins"]:
        weight = self.get_weight()  # (n_bins, n_freqs)
        return jnp.matmul(lin_mag.astype(jnp.float32), jnp.transpose(weight, (1, 0)))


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
        if key is None:
            key = jax.random.PRNGKey(0)
        k_in, k_freq, k_out = _split_key(key, 3)
        self.in_freq_bins = int(in_freq_bins)
        self.out_freq_tokens = int(out_freq_tokens)
        self.out_dim = int(out_dim)
        self.in_proj = eqx.nn.Linear(int(in_channels), self.out_dim, key=k_in)
        scale = 1.0 / math.sqrt(max(1, self.in_freq_bins))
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
    """Prepare float32 `(C, L)` audio: average to `(1, L)` when `mono=True`, else preserve/duplicate `(2, L)`.

    Upcasting to float32 once at the stem entry ensures every downstream STFT op (including
    short-window slicing on fp16 inputs) stays inside Core ML's FP32 input region.
    """
    samples_f32 = samples.astype(jnp.float32)
    if samples_f32.ndim == 1:
        if mono:
            return samples_f32[None, :]
        return jnp.stack([samples_f32, samples_f32], axis=0)
    if samples_f32.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {samples.shape}")
    if mono:
        return jnp.mean(samples_f32, axis=0, keepdims=True)
    if samples_f32.shape[0] == 1:
        return jnp.concatenate([samples_f32, samples_f32], axis=0)
    if samples_f32.shape[0] == 2:
        return samples_f32
    raise ValueError(f"Expected 1 or 2 audio channels when mono=False, got shape {samples.shape}")


class DFTStem(eqx.Module):
    """Single-resolution in-graph STFT -> log1p -> log-freq projection -> 2D conv backbone."""

    stft: STFTConv1d
    freq_proj: LogFreqProjection
    backbone: AcousticConv2dBackbone
    sample_rate: int = eqx.field(static=True)
    mono: bool = eqx.field(static=True)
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
        mono: bool = False,
        use_fft: bool = True,
        backbone_channels: Sequence[int] = DEFAULT_BACKBONE_CHANNELS,
        out_dim: int = 256,
        sdd_rate: float = 0.0,
        preserve_freq: bool = False,
        out_freq_tokens: int = 88,
        max_freq_downsamples: int = 2,
        key: Optional[PRNGKeyArray] = None,
    ):
        if key is None:
            key = jax.random.PRNGKey(0)
        self.sample_rate = int(sample_rate)
        self.mono = bool(mono)
        self.preserve_freq = bool(preserve_freq)
        self.stft = STFTConv1d(
            n_fft=n_fft,
            hop_length=hop_length,
            log_scale=log_scale,
            use_fft=use_fft,
        )
        self.freq_proj = LogFreqProjection(
            sample_rate=sample_rate,
            n_fft=n_fft,
            n_bins=n_bins,
            fmin=fmin,
            fmax=fmax,
            scale=filterbank,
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
        mono: bool = False,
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
        if key is None:
            key = jax.random.PRNGKey(0)
        self.sample_rate = int(sample_rate)
        self.mono = bool(mono)
        self.fuse_channels = bool(fuse_channels)
        self.preserve_freq = bool(preserve_freq)
        effective_short_bins = int(long_n_bins) if self.fuse_channels else int(short_n_bins)
        self.long_stft = STFTConv1d(
            n_fft=long_n_fft,
            hop_length=hop_length,
            log_scale=log_scale,
            use_fft=use_fft,
        )
        self.long_freq_proj = LogFreqProjection(
            sample_rate=sample_rate,
            n_fft=long_n_fft,
            n_bins=long_n_bins,
            fmin=fmin,
            fmax=fmax,
            scale=filterbank,
        )
        self.short_stft = STFTConv1d(
            n_fft=short_n_fft,
            hop_length=hop_length,
            log_scale=log_scale,
            use_fft=use_fft,
        )
        self.short_freq_proj = LogFreqProjection(
            sample_rate=sample_rate,
            n_fft=short_n_fft,
            n_bins=effective_short_bins,
            fmin=fmin,
            fmax=fmax,
            scale=filterbank,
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


class HarmonicMultiResDFTStem(eqx.Module):
    """Harmonic-aligned + smooth-floor contrast dual-resolution stereo STFT stem.

    Projects zero-anchored linear STFT magnitudes onto an exact constant-ratio geometric grid
    `f[i] = fmin * 2^((i - 1) / B)` (`B = 36` bins/octave = 3 bins/semitone, `base_bins = 264`),
    where harmonics `f`, `2f`, and `3f` align via exact static integer slices (`+0`, `+36`, `+57`
    with ZERO `gather` ops).

    In parallel, computes a stationary-noise-floor contrast branch on the long STFT using a
    15-frame VALID temporal moving average over fully-supported interior frames followed by a
    smooth lower-order reduction (`m - tau * log(mean(exp((m - Y) / tau)))`, ZERO `while` loops),
    giving approximate gain and stationary-roar invariance while the raw `log1p(P)` channels
    preserve sustained notes and clean velocity calibration.

    Channel layout (14 channels for stereo `L/R`, 7 for mono):
        `[long_raw_h1, long_raw_h2, long_raw_h3, short_raw_h1,
          long_excess_h1, long_excess_h2, long_excess_h3]`
    """

    long_stft: STFTConv1d
    long_freq_proj: HarmonicFilterProjection
    short_stft: STFTConv1d
    short_freq_proj: HarmonicFilterProjection
    backbone: AcousticConv2dBackbone
    sample_rate: int = eqx.field(static=True)
    mono: bool = eqx.field(static=True)
    preserve_freq: bool = eqx.field(static=True)
    base_bins: int = eqx.field(static=True)
    bins_per_octave: int = eqx.field(static=True)
    harmonic_shifts: Tuple[int, ...] = eqx.field(static=True)
    long_valid_bins: int = eqx.field(static=True)
    short_valid_bins: int = eqx.field(static=True)
    contrast_scale: float = eqx.field(static=True)
    floor_frames: int = eqx.field(static=True)
    floor_tau: float = eqx.field(static=True)
    contrast_margin: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        long_n_fft: int = DEFAULT_BASE_N_FFT,
        short_n_fft: int = DEFAULT_BASE_SHORT_N_FFT,
        hop_length: int = DEFAULT_HOP_LENGTH,
        base_bins: int = DEFAULT_HARMONIC_BASE_BINS,
        bins_per_octave: int = DEFAULT_HARMONIC_BINS_PER_OCTAVE,
        harmonics: Sequence[int] = DEFAULT_HARMONIC_MULTIPLIERS,
        fmin: float = DEFAULT_FMIN,
        fmax: Optional[float] = DEFAULT_FMAX,
        log_scale: float = DEFAULT_LOG_SCALE,
        contrast_scale: float = DEFAULT_HARMONIC_CONTRAST_SCALE,
        floor_frames: int = DEFAULT_HARMONIC_FLOOR_FRAMES,
        floor_tau: float = DEFAULT_HARMONIC_FLOOR_TAU,
        contrast_margin: float = DEFAULT_HARMONIC_CONTRAST_MARGIN,
        mono: bool = False,
        use_fft: bool = True,
        backbone_channels: Sequence[int] = DEFAULT_BACKBONE_CHANNELS,
        out_dim: int = 256,
        sdd_rate: float = 0.0,
        preserve_freq: bool = False,
        out_freq_tokens: int = 88,
        max_freq_downsamples: int = 2,
        key: Optional[PRNGKeyArray] = None,
    ):
        if key is None:
            key = jax.random.PRNGKey(0)
        if base_bins <= 0:
            raise ValueError(f"base_bins must be positive, got {base_bins}")
        if bins_per_octave < 12:
            raise ValueError(f"bins_per_octave must be >= 12, got {bins_per_octave}")
        if (
            not math.isfinite(contrast_scale)
            or not np.isfinite(np.float32(contrast_scale))
            or float(np.float32(contrast_scale)) <= 0.0
        ):
            raise ValueError(
                f"contrast_scale must be finite and positive in float32, got {contrast_scale}"
            )
        if floor_frames <= 0:
            raise ValueError(f"floor_frames must be positive, got {floor_frames}")
        tau_f32 = np.float32(floor_tau)
        with np.errstate(over="ignore", divide="ignore"):
            inv_tau_ok = bool(np.isfinite(np.float32(1.0) / tau_f32))
        if (
            not math.isfinite(floor_tau)
            or not np.isfinite(tau_f32)
            or float(tau_f32) <= 0.0
            or not inv_tau_ok
        ):
            raise ValueError(
                f"floor_tau must have a finite positive float32 value and reciprocal, got {floor_tau}"
            )
        if (
            not math.isfinite(contrast_margin)
            or not np.isfinite(np.float32(contrast_margin))
            or float(np.float32(contrast_margin)) < 0.0
        ):
            raise ValueError(
                f"contrast_margin must be finite and >= 0.0 in float32, got {contrast_margin}"
            )

        nyquist = sample_rate / 2.0
        fmax_eff = nyquist if fmax is None else min(float(fmax), nyquist)
        shifts = harmonic_bin_shifts(harmonics, bins_per_octave)
        total_ext_bins = int(base_bins) + max(shifts)
        long_valid = count_valid_harmonic_bins(
            total_ext_bins, fmin=fmin, fmax=fmax_eff, bins_per_octave=bins_per_octave
        )
        short_valid = min(int(base_bins), long_valid)

        self.sample_rate = int(sample_rate)
        self.mono = bool(mono)
        self.preserve_freq = bool(preserve_freq)
        self.base_bins = int(base_bins)
        self.bins_per_octave = int(bins_per_octave)
        self.harmonic_shifts = shifts
        self.long_valid_bins = int(long_valid)
        self.short_valid_bins = int(short_valid)
        self.contrast_scale = float(contrast_scale)
        self.floor_frames = int(floor_frames)
        self.floor_tau = float(floor_tau)
        self.contrast_margin = float(contrast_margin)

        self.long_stft = STFTConv1d(
            n_fft=long_n_fft,
            hop_length=hop_length,
            log_scale=log_scale,
            use_fft=use_fft,
        )
        self.long_freq_proj = HarmonicFilterProjection(
            sample_rate=sample_rate,
            n_fft=long_n_fft,
            n_bins=self.long_valid_bins,
            fmin=fmin,
            fmax=fmax_eff,
            bins_per_octave=self.bins_per_octave,
        )
        self.short_stft = STFTConv1d(
            n_fft=short_n_fft,
            hop_length=hop_length,
            log_scale=log_scale,
            use_fft=use_fft,
        )
        self.short_freq_proj = HarmonicFilterProjection(
            sample_rate=sample_rate,
            n_fft=short_n_fft,
            n_bins=self.short_valid_bins,
            fmin=fmin,
            fmax=fmax_eff,
            bins_per_octave=self.bins_per_octave,
        )

        c_audio = 1 if self.mono else 2
        in_channels = c_audio * (2 * len(self.harmonic_shifts) + 1)
        self.backbone = AcousticConv2dBackbone(
            in_channels=in_channels,
            freq_bins=self.base_bins,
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

    def _compute_smooth_floor_contrast(
        self,
        long_lin: Float[Array, "c_audio frames n_valid"],
        num_samples: int,
    ) -> Float[Array, "c_audio frames n_valid"]:
        """Compute parallel FP32 stationary-floor excess over fully-supported interior frames."""
        x_contrast = jnp.log1p(
            jnp.asarray(self.contrast_scale, dtype=jnp.float32) * long_lin
        )
        c_audio, num_frames, n_valid = x_contrast.shape

        half_win = self.long_stft.n_fft // 2
        hop = self.long_stft.hop_length
        edge_left = (half_win + hop - 1) // hop
        last_center = (int(num_frames) - 1) * hop
        right_overhang = max(0, last_center + half_win - int(num_samples))
        edge_right = (right_overhang + hop - 1) // hop
        interior_start = edge_left
        interior_end = int(num_frames) - edge_right
        interior_count = interior_end - interior_start
        if interior_count <= 0:
            return jnp.zeros_like(x_contrast)

        interior = x_contrast[:, interior_start:interior_end, :]
        k_eff = min(self.floor_frames, interior_count)

        t_int = int(interior.shape[1])
        if k_eff > 1:
            x_ncw = jnp.transpose(interior, (0, 2, 1)).reshape(c_audio * n_valid, 1, t_int)
            avg_kernel = jnp.full((1, 1, k_eff), 1.0 / float(k_eff), dtype=jnp.float32)
            y_ncw = jax.lax.conv_general_dilated(
                lhs=x_ncw,
                rhs=avg_kernel,
                window_strides=(1,),
                padding="VALID",
                dimension_numbers=("NCW", "OIW", "NCW"),
            )
            y = y_ncw[:, 0, :].reshape(c_audio, n_valid, -1)
        else:
            y = jnp.transpose(interior, (0, 2, 1))

        m = jnp.min(y, axis=-1, keepdims=True)
        tau = jnp.asarray(self.floor_tau, dtype=jnp.float32)
        inv_tau = jnp.asarray(1.0 / self.floor_tau, dtype=jnp.float32)
        bg = m - tau * jnp.log(jnp.mean(jnp.exp((m - y) * inv_tau), axis=-1, keepdims=True))
        bg_ctf = jnp.transpose(bg, (0, 2, 1))  # (C_audio, 1, n_valid)
        margin = jnp.asarray(self.contrast_margin, dtype=jnp.float32)
        return jax.nn.relu(x_contrast - bg_ctf - margin)

    def extract_spectrogram(
        self,
        samples: Float[Array, "channels num_samples"],
        *,
        use_fft: Optional[bool] = None,
    ) -> Array:
        """Compute 14-channel (stereo) or 7-channel (mono) harmonic + contrast spectrogram in FP32."""
        audio = _prepare_audio_channels(samples, self.mono)
        num_samples = int(audio.shape[-1])
        long_lin = jax.vmap(
            lambda ch: self.long_freq_proj(self.long_stft.linear_magnitude(ch, use_fft=use_fft))
        )(audio)
        short_lin = jax.vmap(
            lambda ch: self.short_freq_proj(self.short_stft.linear_magnitude(ch, use_fft=use_fft))
        )(audio)

        log_scale = jnp.asarray(self.long_stft.log_scale, dtype=jnp.float32)
        long_raw = jnp.log1p(log_scale * long_lin)
        short_raw = jnp.log1p(log_scale * short_lin)
        long_excess = self._compute_smooth_floor_contrast(long_lin, num_samples=num_samples)

        total_ext = self.base_bins + max(self.harmonic_shifts)
        long_pad = total_ext - self.long_valid_bins
        if long_pad > 0:
            long_raw = jnp.pad(
                long_raw, ((0, 0), (0, 0), (0, long_pad)), constant_values=jnp.float32(0.0)
            )
            long_excess = jnp.pad(
                long_excess, ((0, 0), (0, 0), (0, long_pad)), constant_values=jnp.float32(0.0)
            )
        short_pad = self.base_bins - self.short_valid_bins
        if short_pad > 0:
            short_raw = jnp.pad(
                short_raw, ((0, 0), (0, 0), (0, short_pad)), constant_values=jnp.float32(0.0)
            )

        raw_slices = [long_raw[:, :, s : s + self.base_bins] for s in self.harmonic_shifts]
        excess_slices = [long_excess[:, :, s : s + self.base_bins] for s in self.harmonic_shifts]
        return jnp.concatenate([*raw_slices, short_raw, *excess_slices], axis=0)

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
