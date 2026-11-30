"""Flow-field interface for the streamline integration, and the PROTEUS grid field.

``generate_streamlines`` and the ODE events work against :class:`FlowField`, not
against the PROTEUS grid, so that other backends (unstructured meshes, time
series) can be plugged in without touching them. :class:`GridFlowField` is the
PROTEUS regular-grid nearest-voxel field (steady: ``t`` is ignored).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike

from pyproteus.flow.vessel import VesselGrid, VesselStruct, get_velocity, get_vtu_indices


@runtime_checkable
class FlowField(Protocol):
    """A velocity field in SI units that bubbles can follow.

    Points are ``(n, 3)`` arrays in metres, ``t`` a time in seconds.
    """

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """``(lo, hi)`` corners (3,) of a box that contains the flow domain."""

    @property
    def time_range(self) -> tuple[float, float]:
        """``(t0, t1)`` over which the field is defined; ``(-inf, inf)`` for a steady field."""

    def velocity(self, points: ArrayLike, t: float = 0.0) -> np.ndarray:
        """Velocity ``(n, 3)``; zero outside the domain."""

    def inside(self, points: ArrayLike, t: float = 0.0) -> np.ndarray:
        """Boolean ``(n,)``: the point is in the flow domain (fluid) at time ``t``."""


class GridFlowField:
    """PROTEUS regular grid, nearest-voxel velocity, steady (``t`` ignored)."""

    def __init__(self, vessel: VesselStruct, grid: VesselGrid) -> None:
        if vessel.velocities is None:
            raise ValueError("the vessel has no velocities")
        self.vessel, self.grid = vessel, grid

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        g = self.grid
        half = np.array([g.dX, g.dY, g.dZ]) / 2
        return (
            np.array([g.X[0], g.Y[0], g.Z[0]]) - half,
            np.array([g.X[-1], g.Y[-1], g.Z[-1]]) + half,
        )

    @property
    def time_range(self) -> tuple[float, float]:
        return (-np.inf, np.inf)

    def velocity(self, points: ArrayLike, t: float = 0.0) -> np.ndarray:
        return get_velocity(points, self.grid, self.vessel.velocities)

    def inside(self, points: ArrayLike, t: float = 0.0) -> np.ndarray:
        return get_vtu_indices(points, self.grid) >= 0


def exit_event(field: FlowField) -> Callable[[float, ArrayLike], tuple[np.ndarray, ...]]:
    """ODE event ``(t, y) -> (value, isterminal, direction)`` that ends a streamline
    when it leaves ``field`` (``value`` is 1 inside and 0 outside, three times, as
    ``exitVesselFcn`` in shape; terminal, either direction)."""

    def event(t: float, y: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        inside = bool(field.inside(np.asarray(y, dtype=np.float64).reshape(1, 3), t)[0])
        return np.full(3, float(inside)), np.ones(3), np.zeros(3)

    return event
