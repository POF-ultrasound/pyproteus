"""Flow-field interface for the streamline integration, and the PROTEUS grid field.

``generate_streamlines`` and the ODE events work against :class:`FlowField`, not
against the PROTEUS grid, so that other backends (unstructured meshes, time
series) can be plugged in without touching them. :class:`GridFlowField` is the
PROTEUS regular-grid nearest-voxel field (steady: ``t`` is ignored).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike

from pyproteus.flow.vessel import VesselGrid, VesselStruct, get_velocity, get_vtu_indices
from pyproteus.numerics import matlab_round, sub2ind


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
    """PROTEUS regular grid, steady (``t`` ignored).

    ``interpolation="nearest"`` is the PROTEUS field (velocity of the nearest
    voxel, piecewise constant). ``"trilinear"`` (D-37) interpolates the velocity
    linearly between the eight surrounding voxel centres; voxels outside the
    vessel count as zero velocity (no slip), so the speed falls to zero over the
    wall layer. ``inside`` is the nearest-voxel test in both modes. Default from
    the compat mode (D-41, B-313): ``"nearest"`` under ``"matlab"``, ``"trilinear"``
    under ``"native"``.

    ``inside_mask`` (optional, bool ``grid.shape``): the flow domain per grid
    node. ``None`` (default) is the PROTEUS rule: a node is inside when it holds
    a cell, and cells with zero velocity were dropped when the vessel was built.
    With a mask, a point is inside when its nearest node is in the grid and in
    the mask (zero-velocity wall nodes stay inside), and the velocity is zero
    outside the mask (D-15; used by :func:`~pyproteus.flow.resample.resample_to_grid`).
    """

    def __init__(
        self,
        vessel: VesselStruct,
        grid: VesselGrid,
        inside_mask: ArrayLike | None = None,
        interpolation: str | None = None,
    ) -> None:
        from pyproteus.config.compat import resolve

        interpolation = resolve("grid_velocity", interpolation)
        if vessel.velocities is None:
            raise ValueError("the vessel has no velocities")
        if interpolation not in ("nearest", "trilinear"):
            raise ValueError("interpolation must be 'nearest' or 'trilinear'")
        self.vessel, self.grid, self.interpolation = vessel, grid, interpolation
        self.inside_mask = None
        if inside_mask is not None:
            mask = np.asarray(inside_mask, dtype=bool)
            if mask.shape != grid.shape:
                raise ValueError(f"inside_mask must have shape {grid.shape}, got {mask.shape}")
            self.inside_mask = mask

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

    # -- grid access (cell_crossing adapters) -------------------------------

    @property
    def origin(self) -> np.ndarray:
        g = self.grid
        return np.array([g.X[0], g.Y[0], g.Z[0]])

    @property
    def spacing(self) -> np.ndarray:
        g = self.grid
        return np.array([g.dX, g.dY, g.dZ])

    def cell_list_index(self, ijk: ArrayLike) -> np.ndarray:
        """0-based cell-list index of grid subscripts ``ijk`` (k×3, 0-based); ``-1`` for a grid
        point that is no vessel cell or lies outside the grid."""
        sub = np.atleast_2d(np.asarray(ijk, dtype=np.intp))
        shape = np.array(self.grid.shape)
        ok = np.all((sub >= 0) & (sub < shape), axis=1)
        ind = sub2ind(self.grid.shape, *np.clip(sub, 0, shape - 1).T)
        ci = self.grid.cell_index
        pos = np.minimum(np.searchsorted(ci, ind), max(ci.size - 1, 0))
        found = ok & (ci[pos] == ind) if ci.size else np.zeros(ind.shape, dtype=bool)
        return np.where(found, self.grid.cell_vtu[pos], -1)

    def cell_velocity(self, ijk: ArrayLike) -> np.ndarray:
        idx = self.cell_list_index(ijk)
        v = np.zeros((idx.size, 3))
        ins = idx >= 0
        v[ins] = self.vessel.velocities[idx[ins]]
        return v

    def cell_inside(self, ijk: ArrayLike) -> np.ndarray:
        if self.inside_mask is not None:
            sub = np.atleast_2d(np.asarray(ijk, dtype=np.intp))
            shape = np.array(self.grid.shape)
            ok = np.all((sub >= 0) & (sub < shape), axis=1)
            c = np.clip(sub, 0, shape - 1)
            return ok & self.inside_mask[c[:, 0], c[:, 1], c[:, 2]]
        return self.cell_list_index(ijk) >= 0

    def negated(self) -> GridFlowField:
        """The same grid with reversed velocities (backpropagation)."""
        v = dataclasses.replace(self.vessel, velocities=-self.vessel.velocities)
        return GridFlowField(v, self.grid, self.inside_mask, self.interpolation)

    # -- FlowField ------------------------------------------------------------

    def velocity(self, points: ArrayLike, t: float = 0.0) -> np.ndarray:
        if self.interpolation == "nearest":
            v = get_velocity(points, self.grid, self.vessel.velocities)
            if self.inside_mask is not None:
                v[~self._in_mask(points)] = 0.0
            return v
        p = np.atleast_2d(np.asarray(points, dtype=np.float64))
        u = (p - self.origin) / self.spacing
        i0 = np.floor(u)
        f = u - i0
        i0 = i0.astype(np.intp)
        out = np.zeros(p.shape)
        for corner in range(8):
            off = np.array([(corner >> d) & 1 for d in range(3)])
            w = np.prod(np.where(off == 1, f, 1 - f), axis=1)
            live = w > 0
            if live.any():
                out[live] += w[live, None] * self.cell_velocity(i0[live] + off)
        return out

    def inside(self, points: ArrayLike, t: float = 0.0) -> np.ndarray:
        if self.inside_mask is not None:
            return self._in_mask(points)
        return get_vtu_indices(points, self.grid) >= 0

    def _in_mask(self, points: ArrayLike) -> np.ndarray:
        """Nearest node (``get_vtu_indices`` rounding) is in the grid and in the mask."""
        p = np.atleast_2d(np.asarray(points, dtype=np.float64))
        g = self.grid
        ok = np.ones(p.shape[0], dtype=bool)
        sub = []
        for d, (axis, h) in enumerate(((g.X, g.dX), (g.Y, g.dY), (g.Z, g.dZ))):
            i = matlab_round((p[:, d] - axis[0]) / h)
            ok &= (i >= 0) & (i <= axis.size - 1)  # False for NaN
            sub.append(np.where(ok, i, 0).astype(np.intp))
        for s in sub:
            s[~ok] = 0
        return ok & self.inside_mask[sub[0], sub[1], sub[2]]


class NegatedField:
    """``field`` with reversed velocities (any :class:`FlowField`)."""

    def __init__(self, field: FlowField) -> None:
        self.field = field

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.field.bounds

    @property
    def time_range(self) -> tuple[float, float]:
        return self.field.time_range

    def velocity(self, points: ArrayLike, t: float = 0.0) -> np.ndarray:
        return -self.field.velocity(points, t)

    def inside(self, points: ArrayLike, t: float = 0.0) -> np.ndarray:
        return self.field.inside(points, t)


def exit_event(field: FlowField) -> Callable[[float, ArrayLike], tuple[np.ndarray, ...]]:
    """ODE event ``(t, y) -> (value, isterminal, direction)`` that ends a streamline
    when it leaves ``field`` (``value`` is 1 inside and 0 outside, three times, as
    ``exitVesselFcn`` in shape; terminal, either direction)."""

    def event(t: float, y: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        inside = bool(field.inside(np.asarray(y, dtype=np.float64).reshape(1, 3), t)[0])
        return np.full(3, float(inside)), np.ones(3), np.zeros(3)

    return event
