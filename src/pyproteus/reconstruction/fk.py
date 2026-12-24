"""Stolt frequency–wavenumber migration for plane-wave ultrasound."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from ._migration import _interpolate_spectrum, _migrate

__all__ = ["fk_migration"]


def _stolt_remap(
    spectrum: np.ndarray, f: np.ndarray, ky: np.ndarray, df: float, c: float, theta: float
) -> np.ndarray:
    sin_theta, cos_theta = math.sin(theta), math.cos(theta)
    scale = 1 + cos_theta + sin_theta**2
    velocity = c / math.sqrt(scale)
    beta = (1 + cos_theta) ** 1.5 / scale
    kx = 2 * f / (c * beta)
    mapped = np.copysign(velocity * np.hypot(ky, kx), f)
    propagating = np.abs(ky) <= np.abs(f) / c
    migrated = _interpolate_spectrum(np.where(propagating, spectrum, 0), mapped / df)
    weight = np.divide(f, mapped, out=np.zeros_like(mapped), where=mapped != 0)
    return migrated * weight


def fk_migration(
    rf: ArrayLike,
    *,
    fs: float,
    pitch: float,
    c: float,
    angle: float = 0.0,
    t0: float = 0.0,
    lateral_upsampling: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Migrate one real ``(Nelem, Nt)`` RF frame on a uniform linear array.

    ``fs`` is the sample rate [Hz], ``pitch`` the element spacing [m], ``c``
    the sound speed [m/s], and ``angle`` the plane-wave steering [deg] from
    axial toward lateral, between -90 and 90 degrees. ``t0`` is the time [s]
    of the first corrected RF sample relative to first firing.
    ``lateral_upsampling`` is the positive integer number of subdivisions per pitch.

    Returns ``(envelope, x, y)`` with a linear-amplitude image in axial-by-lateral
    order and coordinates [m]. Based on Garcia et al., *Stolt's f-k migration
    for plane wave ultrasound imaging*, IEEE TUFFC (2013).
    """
    theta = math.radians(angle)
    shear = -math.sin(theta) / (2 - math.cos(theta))
    return _migrate(
        rf,
        _stolt_remap,
        fs=fs,
        pitch=pitch,
        c=c,
        angle=angle,
        t0=t0,
        lateral_upsampling=lateral_upsampling,
        shear=shear,
    )
