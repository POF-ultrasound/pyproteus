"""Random draws of the streamline module: ports of ``randi_weighted.m``,
``draw_start_position.m`` and ``draw_random_radii.m`` (Nathan Blanken, MIT).

All three take ``rng`` (see :mod:`pyproteus.flow._rng`). Indices are 0-based.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from pyproteus.flow._rng import Rng, as_rng, randint, uniform
from pyproteus.numerics import interp1


def randi_weighted(P: ArrayLike, N: int, M: int = 1, rng: Rng | int | None = None) -> np.ndarray:
    """``(N, M)`` 0-based integers drawn from the discrete distribution ``P`` on ``0..len(P)-1``.

    ``randi_weighted.m``: one uniform ``x`` per entry (``rand(N, M)``, column-major),
    result = first index whose normalised cumulative sum exceeds ``x``. Entries of
    zero probability are never drawn.
    """
    p = np.asarray(P, dtype=np.float64).ravel()
    cml = np.cumsum(p)
    cml = cml / cml[-1]
    x = uniform(as_rng(rng), N, M)
    idx = np.searchsorted(cml, x, side="right")  # first cml > x
    # cml[-1] == 1 > x, so idx < len(p); the clip only guards against NaN input
    return np.minimum(idx, p.size - 1)


def draw_start_position(N: int, vessel: Any, rng: Rng | int | None = None) -> np.ndarray:
    """``(N, 3)`` random positions inside the cells of ``vessel`` (``draw_start_position.m``).

    ``vessel`` has ``points`` (M×3 cell centres), ``cellsize`` (3,) and optionally
    ``density`` (M,) weights; a point is drawn (weighted if ``density`` is given,
    else uniformly) and moved by a uniform offset of ±½ cell, drawn after all
    point indices.
    """
    rng = as_rng(rng)
    points = np.asarray(vessel.points)
    density = getattr(vessel, "density", None)
    if density is not None:
        idx = randi_weighted(density, N, 1, rng)[:, 0]
    else:
        idx = randint(rng, points.shape[0], N, 1)[:, 0]
    return points[idx] + (uniform(rng, N, 3) - 0.5) * np.asarray(vessel.cellsize)


def draw_random_radii(
    P: ArrayLike, R: ArrayLike, N: int, rng: Rng | int | None = None
) -> np.ndarray:
    """``(N,)`` radii drawn from the probability function ``P(R)`` (``draw_random_radii.m``).

    Inverse-transform sampling: the normalised cdf (shifted to start at 0, repeated
    values collapsed to their first entry, as MATLAB ``unique``) is inverted by
    linear ``interp1``. Warns when ``sum(P) - 1 > 0.01`` (one-sided, as PROTEUS).
    """
    p = np.asarray(P, dtype=np.float64).ravel()
    r = np.asarray(R, dtype=np.float64).ravel()
    if p.sum() - 1 > 0.01:
        warnings.warn(
            "Sum of all probabilities unequal to 1. Normalizing probability density function.",
            stacklevel=2,
        )
    cdf = np.cumsum(p)
    cdf = cdf - cdf[0]
    cdf = cdf / cdf[-1]
    cdf, first = np.unique(cdf, return_index=True)
    return interp1(cdf, r[first], uniform(as_rng(rng), 1, N)[0])
