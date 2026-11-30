"""A tiny synthetic vessel for tests and examples: a straight pipe with Poiseuille flow.

No CFD data needed. It goes through the same :func:`~pyproteus.flow.vessel.build_vessel`
path as the real geometries, with a cell list in the layout of ``vtu.mat``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pyproteus.flow.vessel import VesselGrid, VesselStruct, build_vessel


@dataclass
class SyntheticVessel:
    vessel: VesselStruct
    grid: VesselGrid
    inlet: VesselStruct
    vtu_properties: dict[str, Any]
    #: mesh data the vessel was built from (vertices, 0-based cells, velocity in file units)
    points: np.ndarray
    cells: np.ndarray
    velocity: np.ndarray


def synthetic_pipe(
    n_along: int = 24,
    n_across: int = 8,
    cell: float = 1e-4,
    v_max: float = 0.05,
    length_unit: float = 1.0,
    velocity_unit: float = 1.0,
) -> SyntheticVessel:
    """Pipe along +x of ``n_along × n_across × n_across`` cubic cells of side ``cell``.

    Cells whose centre lies within the radius ``n_across*cell/2`` of the axis are
    part of the vessel. Velocity is ``v_max (1 - (r/R)^2)`` along x (parabolic, zero
    on the wall cells where it vanishes: those cells are dropped, as zero-velocity
    cells are in ``load_vessel_data``). The inlet is the first slab of cells with
    a density proportional to the speed. Coordinates and ``cell`` are in file units
    (``length_unit`` converts to metres).
    """
    c = (np.arange(n_across) + 0.5) * cell
    R = n_across * cell / 2
    ix, iy, iz = np.meshgrid(
        np.arange(n_along), np.arange(n_across), np.arange(n_across), indexing="ij"
    )
    corner = np.stack([ix * cell, iy * cell, iz * cell], axis=-1).reshape(-1, 3)
    r2 = ((c[iy] - R) ** 2 + (c[iz] - R) ** 2).ravel() / R**2
    inside = r2 < 1
    corner = corner[inside]
    speed = v_max * (1 - r2[inside])
    velocity = np.zeros((corner.shape[0], 3))
    velocity[:, 0] = speed
    cells = np.arange(corner.shape[0])[:, None]  # one vertex per cell: its min corner
    vtu_properties = dict(
        lengthUnit=length_unit, velocityUnit=velocity_unit, velocityField="velocity_phy"
    )
    vessel, grid = build_vessel(corner, cells, velocity, length_unit, velocity_unit)
    slab = np.isclose(vessel.points[:, 0], grid.X[0])
    inlet = VesselStruct(
        points=vessel.points[slab],
        cellsize=vessel.cellsize,
        density=np.linalg.norm(vessel.velocities[slab], axis=1),
    )
    return SyntheticVessel(vessel, grid, inlet, vtu_properties, corner, cells, velocity)
