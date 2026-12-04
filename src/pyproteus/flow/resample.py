"""Resample any flow field to a regular grid (D-15 addition): mesh → :class:`GridFlowField`.

The resampled field reuses the PROTEUS nearest-voxel lookup, so it is as fast
as the PROTEUS path; it adds one approximation of resolution ``h`` (a velocity
error up to ``|∇u| h √3/2``, and the domain boundary moves by up to ``h √3/2``).
The domain comes from the field's ``inside`` (mesh containment), not from
``v ≠ 0``, so wall nodes with zero velocity stay inside; it is stored as an
explicit ``inside_mask``.

Memory is proportional to the bounding box over ``h³``: one byte per grid node
for the mask, plus ~64 bytes per node inside the domain (coordinates,
velocity, index). A 2 cm cube at ``h = 20 µm`` is 1e9 nodes = 1 GB of mask;
multi-scale meshes are better used directly (``MeshFlowField``).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from pyproteus.flow.field import FlowField, GridFlowField
from pyproteus.flow.mesh import MeshFlowField
from pyproteus.flow.vessel import VesselGrid, VesselStruct


def _sample(field: FlowField, pts: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(field, MeshFlowField):  # one locate for both
        loc = field.mesh.locate(pts)
        return loc.inside, field.mesh.sample(loc, field.values, field.center)
    inside = np.asarray(field.inside(pts, t), dtype=bool)
    return inside, np.asarray(field.velocity(pts, t), dtype=np.float64)


def resample_to_grid(
    field: FlowField,
    h: float,
    bounds: tuple[ArrayLike, ArrayLike] | None = None,
    *,
    t: float = 0.0,
    max_points: int = 1_000_000,
) -> GridFlowField:
    """Sample ``field`` at time ``t`` on cubic voxels of side ``h`` (metres).

    Voxel centres are ``lo + (i + 1/2) h``, ``i = 0 .. ceil((hi - lo)/h) - 1``
    per axis, with ``(lo, hi) = bounds`` (default ``field.bounds``). Nodes where
    ``field.inside`` is true form the cell list (zero velocities included) and
    the ``inside_mask``. Evaluated in z-slabs of at most ``max_points`` nodes.
    """
    if not h > 0:
        raise ValueError(f"h must be > 0, got {h}")
    lo, hi = (
        np.asarray(b, dtype=np.float64).reshape(3)
        for b in (field.bounds if bounds is None else bounds)
    )
    if np.any(hi < lo):
        raise ValueError("bounds: hi < lo")
    n = np.maximum(np.ceil((hi - lo) / h * (1 - 1e-12)), 1).astype(np.int64)
    axes = [lo[d] + (np.arange(n[d]) + 0.5) * h for d in range(3)]
    mask = np.zeros(tuple(n), dtype=bool)
    ix, iy = np.meshgrid(np.arange(n[0]), np.arange(n[1]), indexing="ij")
    ix, iy = ix.ravel(order="F"), iy.ravel(order="F")  # column-major: x fastest
    slab = max(1, max_points // int(n[0] * n[1]))
    index, centres, velocities = [], [], []
    for z0 in range(0, int(n[2]), slab):
        iz = np.arange(z0, min(z0 + slab, int(n[2])))
        ii = np.tile(ix, iz.size)
        jj = np.tile(iy, iz.size)
        kk = np.repeat(iz, ix.size)
        pts = np.column_stack([axes[0][ii], axes[1][jj], axes[2][kk]])
        inside, vel = _sample(field, pts, t)
        mask[ii[inside], jj[inside], kk[inside]] = True
        index.append(ii[inside] + n[0] * (jj[inside] + n[1] * kk[inside]))
        centres.append(pts[inside])
        velocities.append(vel[inside])
    cell_index = np.concatenate(index).astype(np.int64)  # ascending by construction
    grid = VesselGrid(
        X=axes[0],
        Y=axes[1],
        Z=axes[2],
        dX=float(h),
        dY=float(h),
        dZ=float(h),
        cell_index=cell_index,
        cell_vtu=np.arange(cell_index.size, dtype=np.intp),
    )
    vessel = VesselStruct(
        points=np.concatenate(centres),
        cellsize=np.full(3, float(h)),
        velocities=np.concatenate(velocities),
    )
    return GridFlowField(vessel, grid, inside_mask=mask, interpolation="nearest")
