"""Vessel flow data on a Cartesian grid: ports of the streamline-module helpers
``load_vessel_data.m``, ``get_vtu_indices.m``, ``get_velocity.m``,
``get_step_size.m`` and ``exitVesselFcn.m`` (Nathan Blanken, Guillaume Lajoinie,
University of Twente, MIT).

The CFD result is a list of cubic cells with a velocity each. PROTEUS keeps a
sparse ``NX*NY*NZ`` vector that maps every grid point to its entry in that list
(0 outside the vessel). pyproteus (D-15) stores only the occupied linear
indices, sorted, and looks queries up with a binary search: the same mapping
in memory proportional to the number of cells rather than to the bounding box.

Indices are 0-based. Where PROTEUS returns the 1-based list index with 0 for
"outside", :func:`get_vtu_indices` returns the 0-based index with ``-1``
for "outside" (the oracle tests convert).
"""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from pyproteus.numerics import matlab_round, sub2ind


@dataclass
class VesselGrid:
    """Cartesian grid of the CFD cells (``Grid`` of ``load_vessel_data.m``), SI units.

    ``X``, ``Y``, ``Z`` are the cell-centre coordinates (1-D, uniform to ``dX`` etc.).
    ``cell_index`` holds the sorted column-major linear grid indices (0-based) of
    the occupied cells and ``cell_vtu`` the matching 0-based entry in the cell list.
    """

    X: np.ndarray
    Y: np.ndarray
    Z: np.ndarray
    dX: float
    dY: float
    dZ: float
    cell_index: np.ndarray
    cell_vtu: np.ndarray

    @property
    def NX(self) -> int:
        return self.X.size

    @property
    def NY(self) -> int:
        return self.Y.size

    @property
    def NZ(self) -> int:
        return self.Z.size

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.NX, self.NY, self.NZ)


@dataclass
class VesselStruct:
    """Cell data of a vessel (``outStruct`` of ``load_vessel_data.m``), SI units.

    ``points`` (N×3) cell centres, ``cellsize`` (3,), ``velocities`` (N×3) cell
    velocities (absent for an inlet). ``density`` (N,) is the optional sampling weight used by
    ``draw_start_position``; an inlet is a ``VesselStruct`` with a density.
    """

    points: np.ndarray
    cellsize: np.ndarray
    velocities: np.ndarray | None = None
    density: np.ndarray | None = None


def build_vessel(
    points: ArrayLike,
    cells: ArrayLike,
    velocities: ArrayLike,
    length_unit: float = 1.0,
    velocity_unit: float = 1.0,
) -> tuple[VesselStruct, VesselGrid]:
    """Cartesian grid and cell list from mesh data (the computation of ``load_vessel_data.m``).

    ``points`` (P×3) are mesh vertices and ``cells`` (N×k) the **0-based** vertex
    indices of each cell; only the first vertex (the minimum corner of a cubic
    cell) is used. Cells with a zero velocity vector are dropped. Grid
    coordinates are the sorted unique first-vertex coordinates, the spacing is
    their mean difference (as PROTEUS), cell centres lie half a cell further.
    """
    points = np.asarray(points, dtype=np.float64)
    cells = np.asarray(cells)
    vel = np.asarray(velocities, dtype=np.float64)

    keep = np.linalg.norm(vel, axis=1) != 0  # logical(vecnorm(v,2,2))
    cells, vel = cells[keep], vel[keep]
    vertices = points[cells[:, 0].astype(np.intp)]

    axes, spacing = [], []
    for d in range(3):
        u = np.unique(vertices[:, d])
        h = np.mean(np.diff(u))
        axes.append(u + h / 2)
        spacing.append(h)
    cellsize = np.array(spacing)
    centres = vertices + cellsize / 2

    sub = [
        matlab_round((centres[:, d] - axes[d][0]) / spacing[d]).astype(np.intp) for d in range(3)
    ]
    ind = sub2ind([a.size for a in axes], *sub)
    order = np.argsort(ind, kind="stable")
    ind_sorted = ind[order]
    if np.any(ind_sorted[1:] == ind_sorted[:-1]):
        raise ValueError("two cells map to the same grid point (cells are not on a regular grid)")

    grid = VesselGrid(
        X=axes[0] * length_unit,
        Y=axes[1] * length_unit,
        Z=axes[2] * length_unit,
        dX=spacing[0] * length_unit,
        dY=spacing[1] * length_unit,
        dZ=spacing[2] * length_unit,
        cell_index=ind_sorted,
        cell_vtu=order.astype(np.intp),
    )
    vessel = VesselStruct(
        points=centres * length_unit,
        cellsize=cellsize * length_unit,
        velocities=vel * velocity_unit,
    )
    return vessel, grid


def load_vessel_data(
    filename: str | PathLike[str], vtu_properties: Any
) -> tuple[VesselStruct, VesselGrid]:
    """Read ``vtu.mat`` (MATLAB struct ``vtuStruct`` of the vtkToolbox) and build the grid.

    ``vtu_properties`` has ``lengthUnit``, ``velocityUnit`` and ``velocityField``
    (the ``vtuProperties`` of ``GeometryProperties.mat``; a dict or an object).
    """
    from pyproteus.flow.matfile import read_vtu_mat

    props = _props(vtu_properties)
    points, cells, velocity = read_vtu_mat(filename, props["velocityField"])
    return build_vessel(points, cells - 1, velocity, props["lengthUnit"], props["velocityUnit"])


def _props(vtu_properties: Any) -> dict[str, Any]:
    def get(name: str) -> Any:
        if isinstance(vtu_properties, dict):
            return vtu_properties[name]
        return getattr(vtu_properties, name)

    return {k: get(k) for k in ("lengthUnit", "velocityUnit", "velocityField")}


def get_vtu_indices(points: ArrayLike, grid: VesselGrid) -> np.ndarray:
    """0-based cell-list index of the grid point nearest to each point; ``-1`` outside.

    ``points`` is N×3 (or a single 3-vector). Rounding is ``matlab_round`` (halves
    away from zero) of ``(p - X[0]) / dX``; a point whose subscript falls outside
    ``0..N-1`` in any dimension is outside, and so is a grid point not covered by
    a cell.
    """
    p = np.atleast_2d(np.asarray(points, dtype=np.float64))
    sub = []
    outside = np.zeros(p.shape[0], dtype=bool)
    for d, (axis, h) in enumerate(((grid.X, grid.dX), (grid.Y, grid.dY), (grid.Z, grid.dZ))):
        i = matlab_round((p[:, d] - axis[0]) / h)
        clipped = np.minimum(axis.size - 1, np.maximum(0, i))
        outside |= clipped != i  # also true for NaN
        sub.append(np.where(np.isnan(clipped), 0, clipped).astype(np.intp))
    ind = sub2ind(grid.shape, *sub)
    pos = np.searchsorted(grid.cell_index, ind)
    pos_c = np.minimum(pos, max(grid.cell_index.size - 1, 0))
    found = (pos < grid.cell_index.size) & (grid.cell_index[pos_c] == ind) & ~outside
    return np.where(found, grid.cell_vtu[pos_c], -1)


def get_velocity(position: ArrayLike, grid: VesselGrid, velocities: ArrayLike) -> np.ndarray:
    """Velocity of the nearest cell for each position (N×3); zero outside the vessel."""
    pos = np.atleast_2d(np.asarray(position, dtype=np.float64))
    idx = get_vtu_indices(pos, grid)
    v = np.zeros(pos.shape)
    inside = idx >= 0
    v[inside] = np.asarray(velocities)[idx[inside]]
    return v


def get_step_size(vessel: VesselStruct, velocity_percentile: float, step_tolerance: float) -> float:
    """Maximum ODE step: ``cellsize[0] / v_ref * step_tolerance``.

    ``v_ref`` is the velocity norm at sorted position ``floor(percentile * Ncells)``
    (1-based, as MATLAB).
    """
    n = vessel.points.shape[0]
    k = int(np.floor(velocity_percentile * n))
    if not 1 <= k <= n:
        raise IndexError(f"velocity percentile {velocity_percentile} selects index {k} of {n}")
    speed = np.partition(np.linalg.norm(vessel.velocities, axis=1), k - 1)[k - 1]
    return float(vessel.cellsize[0] / speed * step_tolerance)


def exit_vessel_fcn(
    t: float, y: ArrayLike, grid: VesselGrid
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ODE event ``(value, isterminal, direction)`` that stops a streamline leaving the vessel.

    ``value`` is the 1-based cell-list index of the nearest grid point repeated
    three times, so it is zero outside the vessel, as ``exitVesselFcn.m``;
    ``isterminal`` is 1 and ``direction`` 0 (a zero crossing either way).
    """
    idx = get_vtu_indices(np.asarray(y, dtype=np.float64).reshape(1, 3), grid)[0]
    value = np.full(3, float(idx + 1))
    return value, np.ones(3), np.zeros(3)
