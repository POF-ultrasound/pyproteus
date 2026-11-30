"""Bubble seeding on a flow mesh: uniform in volume and flux-weighted inlet injection (D-35).

* :func:`uniform_in_volume`: positions uniformly distributed in the mesh volume
  (every cell split into tetrahedra; a tetrahedron is chosen with probability
  proportional to its volume, then a uniform point in it from Dirichlet(1,1,1,1)
  barycentric coordinates).
* :class:`InletInjector`: re-entry positions on the inlet faces with
  probability proportional to the inflow ``max(-u·n, 0) × area`` of each
  boundary triangle, evaluated at the re-entry time (unsteady flow), uniform
  within a triangle (piecewise-constant flux per triangle), moved a tiny
  fraction towards the owning cell's centroid so that the point is inside.
* :func:`bubble_count`: a fixed N or a concentration × volume.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike

from pyproteus.flow._rng import Rng, as_rng
from pyproteus.flow.boundary import Boundary, _cell_centroids
from pyproteus.flow.mesh import UnstructuredMesh
from pyproteus.numerics import matlab_round

__all__ = ["InletInjector", "bubble_count", "cell_volumes", "mesh_volume", "uniform_in_volume"]

#: tetrahedra of each cell type (corner nodes)
_CELL_TETS = {
    "tetra": [(0, 1, 2, 3)],
    "tetra10": [(0, 1, 2, 3)],
    "hexahedron": [
        (0, 1, 2, 6),
        (0, 2, 3, 6),
        (0, 3, 7, 6),
        (0, 7, 4, 6),
        (0, 4, 5, 6),
        (0, 5, 1, 6),
    ],
    "wedge": [(0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)],
    "pyramid": [(0, 1, 2, 4), (0, 2, 3, 4)],
}
#: fraction of the way from a boundary point to its cell centroid for injected bubbles
INSET = 1e-4


def _tets(mesh: UnstructuredMesh) -> tuple[np.ndarray, np.ndarray]:
    """All sub-tetrahedra (K, 4) vertex indices and their owning global cell (K,)."""
    tets, owner = [], []
    for b, (kind, conn) in enumerate(mesh.blocks):
        cid = mesh.block_start[b] + np.arange(conn.shape[0])
        for t in _CELL_TETS[kind]:
            tets.append(conn[:, list(t)])
            owner.append(cid)
    return np.concatenate(tets), np.concatenate(owner)


def _tet_volumes(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    x = points[tets]
    return np.abs(np.linalg.det(x[:, 1:] - x[:, :1])) / 6.0


def cell_volumes(mesh: UnstructuredMesh) -> np.ndarray:
    """Volume of every cell (sum of its tetrahedra; exact for planar faces)."""
    tets, owner = _tets(mesh)
    return np.bincount(owner, weights=_tet_volumes(mesh.points, tets), minlength=mesh.n_cells)


def mesh_volume(mesh: UnstructuredMesh) -> float:
    return float(cell_volumes(mesh).sum())


def bubble_count(
    mesh: UnstructuredMesh, n_bubbles: int | None = None, concentration: float | None = None
) -> int:
    """``n_bubbles``, or ``round(concentration × volume)`` (concentration in bubbles/m³;
    bubbles/mL × 1e6)."""
    if (n_bubbles is None) == (concentration is None):
        raise ValueError("give exactly one of n_bubbles and concentration")
    if n_bubbles is not None:
        n = int(n_bubbles)
    else:
        n = int(matlab_round(float(concentration) * mesh_volume(mesh)))
    if n < 1:
        raise ValueError(f"the bubble count must be at least 1, got {n}")
    return n


def _dirichlet4(rng: Rng, n: int) -> np.ndarray:
    """(n, 4) uniform barycentric coordinates in a tetrahedron."""
    e = -np.log(_uniform(rng, n, 4))
    return e / e.sum(axis=1, keepdims=True)


def _uniform(rng: Rng, n: int, m: int) -> np.ndarray:
    from pyproteus.flow._rng import uniform

    return uniform(rng, n, m)


def uniform_in_volume(mesh: UnstructuredMesh, n: int, rng: Rng | int | None = None) -> np.ndarray:
    """``(n, 3)`` points uniformly distributed in the mesh volume."""
    rng = as_rng(rng)
    tets, _ = _tets(mesh)
    vol = _tet_volumes(mesh.points, tets)
    cdf = np.cumsum(vol)
    cdf /= cdf[-1]
    out = np.empty((n, 3))
    todo = np.arange(n)
    for _ in range(20):  # points of non-planar hex faces may fall just outside
        k = np.minimum(
            np.searchsorted(cdf, _uniform(rng, todo.size, 1)[:, 0], side="right"), tets.shape[0] - 1
        )
        lam = _dirichlet4(rng, todo.size)
        out[todo] = np.einsum("nk,nkd->nd", lam, mesh.points[tets[k]])
        todo = todo[~mesh.inside(out[todo])]
        if todo.size == 0:
            break
    if todo.size:
        warnings.warn(f"{todo.size} seeded points remain outside the mesh", stacklevel=2)
    return out


class InletInjector:
    """Flux-weighted re-entry positions on the inlet triangles of a :class:`Boundary`.

    ``velocity(points, t) -> (n, 3)`` is the flow velocity. The inflow of each
    inlet triangle is ``max(-u·n, 0) × area`` with ``u`` at the triangle
    centroid (moved :data:`INSET` towards the owning cell centroid). If the
    total inflow is zero at a time (flow reversal), ``fallback`` weights are
    used (default: the time-averaged inflow given at construction, else area).
    """

    def __init__(
        self,
        boundary: Boundary,
        velocity: Callable[[np.ndarray, float], np.ndarray],
        *,
        fallback: ArrayLike | None = None,
    ) -> None:
        self.boundary = boundary
        self.velocity = velocity
        self.tri = boundary.triangles_of("inlet")
        if self.tri.size == 0:
            raise ValueError("the boundary has no inlet triangles")
        if boundary.mesh is None:
            raise ValueError("the boundary needs its mesh (build_boundary sets it)")
        self._cc = _cell_centroids(boundary.mesh, boundary.cell[self.tri])
        self._probe = boundary.centroids[self.tri] + INSET * (
            self._cc - boundary.centroids[self.tri]
        )
        self._normals = boundary.normals[self.tri]
        self._areas = boundary.areas[self.tri]
        self.fallback = (
            self._areas / self._areas.sum()
            if fallback is None
            else np.asarray(fallback, dtype=float).ravel()
        )
        self._cache: tuple[float, np.ndarray] | None = None
        self._warned = False
        self.reversed = False

    def inflow(self, t: float) -> np.ndarray:
        """Inflow per inlet triangle (m³/s) at time ``t``."""
        u = np.asarray(self.velocity(self._probe, t), dtype=float)
        un = np.einsum("ij,ij->i", u, self._normals)
        return np.maximum(-un, 0.0) * self._areas

    def weights(self, t: float) -> np.ndarray:
        if self._cache is not None and self._cache[0] == t:
            return self._cache[1]
        w = self.inflow(t)
        s = w.sum()
        self.reversed = not s > 0
        if self.reversed and not self._warned:
            warnings.warn(
                f"no inflow through the inlets at t = {t:.6g} s (flow reversal): "
                "re-entry uses the fallback weights",
                stacklevel=3,
            )
            self._warned = True
        w = self.fallback / self.fallback.sum() if self.reversed else w / s
        self._cache = (float(t), w)
        return w

    def draw(self, n: int, t: float, rng: Rng | int | None = None) -> np.ndarray:
        """``(n, 3)`` positions at time ``t``."""
        rng = as_rng(rng)
        cdf = np.cumsum(self.weights(t))
        cdf /= cdf[-1]
        k = np.minimum(
            np.searchsorted(cdf, _uniform(rng, n, 1)[:, 0], side="right"), self.tri.size - 1
        )
        uv = _uniform(rng, n, 2)
        s = np.sqrt(uv[:, 0])
        bary = np.column_stack([1 - s, s * (1 - uv[:, 1]), s * uv[:, 1]])
        x = self.boundary.points[self.boundary.triangles[self.tri[k]]]
        p = np.einsum("nk,nkd->nd", bary, x)
        return p + INSET * (self._cc[k] - p)

    def draw_times(self, t: ArrayLike, rng: Rng | int | None = None) -> np.ndarray:
        """One position per entry of ``t`` (each at its own time)."""
        rng = as_rng(rng)
        t = np.asarray(t, dtype=float).ravel()
        out = np.empty((t.size, 3))
        for tv in np.unique(t):
            sel = np.flatnonzero(t == tv)
            out[sel] = self.draw(sel.size, float(tv), rng)
        return out
