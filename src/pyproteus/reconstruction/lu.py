"""Lu frequency-domain migration for plane-wave ultrasound."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from ._migration import _interpolate_spectrum, _migrate

__all__ = ["lu_migration"]


def _lu_remap(
    spectrum: np.ndarray, f: np.ndarray, ky: np.ndarray, df: float, c: float, theta: float
) -> np.ndarray:
    kx = 2 * f / c
    denominator = kx * math.cos(theta) + ky * math.sin(theta)
    propagating = np.abs(ky) <= np.abs(kx)
    regular = propagating & (denominator != 0)
    mapped = np.divide(
        c / 2 * (ky**2 + kx**2),
        denominator,
        out=np.full_like(denominator, np.inf),
        where=regular,
    )
    mapped[(kx == 0) & (ky == 0)] = 0
    return _interpolate_spectrum(np.where(propagating, spectrum, 0), mapped / df)


def lu_migration(
    rf: ArrayLike,
    *,
    fs: float,
    pitch: float,
    c: float,
    angle: float = 0.0,
    t0: float = 0.0,
    lateral_upsampling: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Migrate one real ``(Nelem, Nt)`` RF frame using the Lu dispersion relation.

    Uses the same inputs and returns ``(envelope, x, y)`` on the same axial-by-
    lateral grid as :func:`~pyproteus.reconstruction.fk_migration`. Based on
    Cheng and Lu, *Extended high-frame rate imaging method with
    limited-diffraction beams*, IEEE TUFFC (2006).
    """
    return _migrate(
        rf,
        _lu_remap,
        fs=fs,
        pitch=pitch,
        c=c,
        angle=angle,
        t0=t0,
        lateral_upsampling=lateral_upsampling,
    )
