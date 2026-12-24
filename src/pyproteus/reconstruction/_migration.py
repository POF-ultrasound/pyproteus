"""Shared FFT operations for plane-wave migration on linear arrays."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike
from scipy.fft import fft, fftfreq, ifft
from scipy.signal import resample

from pyproteus.numerics import hilbert

_Remap = Callable[[np.ndarray, np.ndarray, np.ndarray, float, float, float], np.ndarray]


def _interpolate_spectrum(spectrum: np.ndarray, sample: np.ndarray) -> np.ndarray:
    """Interpolate at fractional signed FFT bins, with zeros outside Nyquist."""
    n = spectrum.shape[0]
    valid = np.isfinite(sample) & (np.abs(sample) <= n // 2)
    sample = np.where(valid, sample, 0.0)
    lower = np.floor(sample).astype(np.intp)
    weight = sample - lower
    a = np.take_along_axis(spectrum, lower % n, axis=0)
    b = np.take_along_axis(spectrum, (lower + 1) % n, axis=0)
    return np.where(valid, a * (1 - weight) + b * weight, 0.0)


def _migrate(
    rf: ArrayLike,
    remap: _Remap,
    *,
    fs: float,
    pitch: float,
    c: float,
    angle: float,
    t0: float,
    lateral_upsampling: int,
    shear: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rf = np.asarray(rf)
    if rf.ndim != 2 or not all(rf.shape) or np.iscomplexobj(rf):
        raise ValueError("RF must be a nonempty real array of shape (Nelem, Nt).")
    if not all(math.isfinite(v) and v > 0 for v in (fs, pitch, c)):
        raise ValueError("fs, pitch and c must be positive and finite.")

    n_elements, n_samples = rf.shape
    element_y = (np.arange(n_elements) - (n_elements - 1) / 2) * pitch
    theta = math.radians(angle)
    firing_time = element_y * math.sin(theta) / c
    firing_time -= firing_time.min()
    # RF time is referenced to the first firing. Remove that reference and
    # the steering ramp before applying the dispersion relation.
    shift = t0 - firing_time
    n_shift = math.ceil(np.max(np.abs(shift)) * fs)
    # Double the next power of two for finer frequency interpolation.
    n_time = 2 * (1 << (n_samples + n_shift - 1).bit_length())
    n_lateral = 4 * n_elements
    f = fftfreq(n_time, d=1 / fs)[:, None]
    ky = fftfreq(n_lateral, d=pitch)
    spectrum = fft(rf.T.astype(np.float64, copy=False), n=n_time, axis=0)
    spectrum *= np.exp(-2j * np.pi * f * shift)
    spectrum = fft(spectrum, n=n_lateral, axis=1, overwrite_x=True)

    # Each lateral bin is independent. Bound the interpolation work arrays
    # while keeping one padded spectrum per frame.
    for start in range(0, n_lateral, 32):
        columns = slice(start, start + 32)
        spectrum[:, columns] = remap(spectrum[:, columns], f, ky[columns], fs / n_time, c, theta)

    n_depth = n_samples + max(0, math.ceil(t0 * fs))
    x = np.arange(n_depth) * (c / (2 * fs))
    spectrum = ifft(spectrum, axis=0, overwrite_x=True)[:n_depth]
    if shear:
        for start in range(0, n_lateral, 32):
            columns = slice(start, start + 32)
            spectrum[:, columns] *= np.exp(-2j * np.pi * shear * x[:, None] * ky[columns])

    # Lateral sinc interpolation within the aperture. Keep just the physical
    # interval from the first to the last element, inclusive.
    n_y = (n_elements - 1) * lateral_upsampling + 1
    image = np.empty((n_depth, n_y))
    for start in range(0, n_depth, 128):
        rows = slice(start, start + 128)
        lateral = ifft(spectrum[rows], axis=1).real
        if lateral_upsampling > 1:
            lateral = resample(lateral, n_lateral * lateral_upsampling, axis=1)
        image[rows] = lateral[:, :n_y]
    y = element_y[0] + np.arange(n_y) * (pitch / lateral_upsampling)
    return np.abs(hilbert(image, axis=0)), x, y
