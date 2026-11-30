"""Flow fields on unstructured meshes (D-15 addition; the PROTEUS grid path is unchanged).

:class:`UnstructuredMesh` holds vertices and cells (meshio type names and node
order, which is VTK's) and finds the cell that contains each query point;
:class:`MeshFlowField` is a :class:`~pyproteus.flow.field.FlowField` on such a
mesh. Pure NumPy, no VTK and no meshio import: the constructors take plain
arrays, as :mod:`pyproteus.flow.source` returns them.

Point location
--------------
A multi-level uniform bucket grid over the cell bounding boxes (no Delaunay
re-triangulation, which ignores the connectivity and fills concave regions):

* each cell goes to the level whose bucket size ``b_L = b_0 4^L`` is closest to
  the geometric mean of its bounding-box extents (``b_0`` = median of that size
  over all cells), so a cell overlaps a bounded number of buckets and a bucket
  holds a bounded number of cells whatever the size ratio between cells (one
  level when all cells are of a similar size, several for graded or adapted
  meshes);
* per level only non-empty buckets are stored (sorted keys + CSR cell lists), so
  memory is proportional to the number of cell-bucket overlaps, not to the
  bounding box of the domain (a vessel tree fills a few % of its box);
* a query looks up its bucket on every level, keeps the candidates whose
  bounding box contains it, and runs the exact test on those, vectorised over
  all (point, candidate) pairs: barycentric coordinates on tetrahedra
  (precomputed inverse edge matrices), Newton iterations on the isoparametric
  map of hexahedra and wedges.

A point is in a cell when its reference coordinates are within ``tol``
(dimensionless, default 1e-10) of the reference element, so points on faces,
edges and vertices are inside. When several cells contain a point (shared
faces), the one where the point is deepest (largest minimum distance to the
reference faces) wins; depths within ``tol`` of a face count as 0, so a point on
a shared face goes to the lowest cell index. Deterministic, and for continuous
point data any choice gives the same value. Locate batches are split so that at
most a few million (point, candidate) pairs are in memory at once.

Supported cell types: ``tetra``, ``hexahedron``, ``wedge`` (linear) and
``pyramid`` (VTK's collapsed-hexahedron interpolation) and ``tetra10`` with
straight edges (quadratic interpolation, the Taylor–Hood P2 velocity). Curved
``tetra10`` raise ``ValueError``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from pyproteus.numerics import matlab_round

#: nodes per supported cell type (meshio names, VTK node order)
CELL_NODES = {"tetra": 4, "tetra10": 10, "hexahedron": 8, "wedge": 6, "pyramid": 5}
_TET_FAMILY = ("tetra", "tetra10")
#: tetra10 mid-edge nodes 4..9 (VTK / meshio order)
_TET10_EDGES = np.array([[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]])
#: hexahedron reference corners in [0, 1]^3 (VTK order)
_HEX_CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=bool,
)
_LEVEL_RATIO = 4.0
_MAX_CELL_BUCKET_PAIRS = 50_000_000
_MAX_QUERY_PAIRS = 4_000_000  # candidate pairs per locate batch (bounds temporaries)
_NEWTON_MAXIT = 20
_NEWTON_TOL = 1e-10  # quadratic convergence: the error after this step is ~tol**2


@dataclass(frozen=True)
class Location:
    """Where query points fall in a mesh.

    ``cell`` (n,) global cell index (block order, as cell data), ``-1`` outside;
    ``ref`` (n, 3) reference coordinates in that cell (NaN outside); ``nodes`` and
    ``weights`` (n, k) the vertex indices and shape-function values for point
    data (padding and outside points have weight 0).
    """

    cell: np.ndarray
    ref: np.ndarray
    nodes: np.ndarray
    weights: np.ndarray

    @property
    def inside(self) -> np.ndarray:
        return self.cell >= 0


@dataclass
class _Level:
    size: float
    dims: np.ndarray  # (3,) int64 buckets per axis
    keys: np.ndarray  # sorted unique non-empty bucket keys
    offsets: np.ndarray  # CSR offsets into cells, len(keys) + 1
    cells: np.ndarray  # cell indices, ascending within a bucket


def _inv3(a: np.ndarray, degenerate: np.ndarray | None = None) -> np.ndarray:
    """Inverse of a stack of 3×3 matrices by cofactors; NaN for singular ones."""
    c00 = a[..., 1, 1] * a[..., 2, 2] - a[..., 1, 2] * a[..., 2, 1]
    c01 = a[..., 1, 2] * a[..., 2, 0] - a[..., 1, 0] * a[..., 2, 2]
    c02 = a[..., 1, 0] * a[..., 2, 1] - a[..., 1, 1] * a[..., 2, 0]
    det = a[..., 0, 0] * c00 + a[..., 0, 1] * c01 + a[..., 0, 2] * c02
    adj = np.empty_like(a)
    adj[..., 0, 0] = c00
    adj[..., 1, 0] = c01
    adj[..., 2, 0] = c02
    adj[..., 0, 1] = a[..., 0, 2] * a[..., 2, 1] - a[..., 0, 1] * a[..., 2, 2]
    adj[..., 1, 1] = a[..., 0, 0] * a[..., 2, 2] - a[..., 0, 2] * a[..., 2, 0]
    adj[..., 2, 1] = a[..., 0, 1] * a[..., 2, 0] - a[..., 0, 0] * a[..., 2, 1]
    adj[..., 0, 2] = a[..., 0, 1] * a[..., 1, 2] - a[..., 0, 2] * a[..., 1, 1]
    adj[..., 1, 2] = a[..., 0, 2] * a[..., 1, 0] - a[..., 0, 0] * a[..., 1, 2]
    adj[..., 2, 2] = a[..., 0, 0] * a[..., 1, 1] - a[..., 0, 1] * a[..., 1, 0]
    bad = det == 0
    if degenerate is not None:
        bad |= degenerate
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = adj / np.where(bad, np.nan, det)[..., None, None]
    return inv


def _hex_shape(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trilinear shape functions (P, 8) and derivatives (P, 8, 3) at ``xi`` (P, 3)."""
    f = np.where(_HEX_CORNERS[None], xi[:, None, :], 1.0 - xi[:, None, :])  # (P, 8, 3)
    df = np.where(_HEX_CORNERS[None], 1.0, -1.0)
    n = f.prod(axis=2)
    dn = np.empty(f.shape)
    dn[..., 0] = df[..., 0] * f[..., 1] * f[..., 2]
    dn[..., 1] = f[..., 0] * df[..., 1] * f[..., 2]
    dn[..., 2] = f[..., 0] * f[..., 1] * df[..., 2]
    return n, dn


_WEDGE_DL = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])  # dL_j/d(r, s)


def _wedge_shape(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Wedge shape functions (P, 6), derivatives (P, 6, 3); ``xi`` = (r, s, t)."""
    r, s, t = xi[:, 0], xi[:, 1], xi[:, 2]
    tri = np.stack([1.0 - r - s, r, s], axis=1)  # (P, 3)
    lay = np.stack([1.0 - t, t], axis=1)  # (P, 2)
    n = (lay[:, :, None] * tri[:, None, :]).reshape(-1, 6)
    dn = np.empty((xi.shape[0], 6, 3))
    for k in range(2):
        sl = slice(3 * k, 3 * k + 3)
        dn[:, sl, 0] = lay[:, k, None] * _WEDGE_DL[None, :, 0]
        dn[:, sl, 1] = lay[:, k, None] * _WEDGE_DL[None, :, 1]
        dn[:, sl, 2] = (1.0 if k else -1.0) * tri
    return n, dn


def _pyramid_shape(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pyramid shape functions (P, 5), derivatives (P, 5, 3); ``xi`` = (r, s, t) in [0, 1]^3.

    VTK's ``vtkPyramid``: the base corners carry the bilinear quad functions times
    ``1 - t``, the apex ``t`` (a hexahedron with its top face collapsed). The map is
    singular at the apex itself (``t = 1``), where Newton does not converge.
    """
    r, s, t = xi[:, 0], xi[:, 1], xi[:, 2]
    rm, sm, tm = 1.0 - r, 1.0 - s, 1.0 - t
    n = np.stack([rm * sm * tm, r * sm * tm, r * s * tm, rm * s * tm, t], axis=1)
    dn = np.zeros((xi.shape[0], 5, 3))
    dn[:, 0] = np.stack([-sm * tm, -rm * tm, -rm * sm], axis=1)
    dn[:, 1] = np.stack([sm * tm, -r * tm, -r * sm], axis=1)
    dn[:, 2] = np.stack([s * tm, r * tm, -r * s], axis=1)
    dn[:, 3] = np.stack([-s * tm, rm * tm, -rm * s], axis=1)
    dn[:, 4, 2] = 1.0
    return n, dn


_ISO_SHAPES = {"hexahedron": _hex_shape, "wedge": _wedge_shape, "pyramid": _pyramid_shape}


def _tet_weights(ref: np.ndarray, quadratic: bool) -> np.ndarray:
    lam = np.column_stack([1.0 - ref.sum(axis=1), ref])
    if not quadratic:
        return lam
    w = np.empty((ref.shape[0], 10))
    w[:, :4] = lam * (2.0 * lam - 1.0)
    w[:, 4:] = 4.0 * lam[:, _TET10_EDGES[:, 0]] * lam[:, _TET10_EDGES[:, 1]]
    return w


def _parse_cells(cells: Any) -> list[tuple[str, np.ndarray]]:
    """``[(type, (M, k) int)]``; also meshio ``CellBlock``-like objects (``.type``, ``.data``)."""
    if isinstance(cells, dict):
        cells = list(cells.items())
    blocks = []
    for block in cells:
        if hasattr(block, "type") and hasattr(block, "data"):
            kind, conn = block.type, block.data
        else:
            kind, conn = block
        kind = str(kind)
        if kind not in CELL_NODES:
            raise ValueError(
                f"cell type {kind!r} is not supported by UnstructuredMesh "
                f"(supported: {', '.join(CELL_NODES)}); convert or split it first"
            )
        conn = np.asarray(conn, dtype=np.int64)
        if conn.ndim != 2 or conn.shape[1] != CELL_NODES[kind]:
            raise ValueError(
                f"{kind} connectivity must be (M, {CELL_NODES[kind]}), got {conn.shape}"
            )
        if conn.shape[0]:
            blocks.append((kind, conn))
    if not blocks:
        raise ValueError("the mesh has no volume cells")
    return blocks


class UnstructuredMesh:
    """Vertices and volume cells with a point locator (see the module docstring).

    ``points`` (N, 3) in metres; ``cells`` a list of ``(type, connectivity)``
    with 0-based vertex indices (meshio names and node order), or meshio
    ``CellBlock`` objects. Global cell indices (and cell data) follow the block
    order. ``tol`` is the containment tolerance on reference coordinates.
    """

    def __init__(self, points: ArrayLike, cells: Any, *, tol: float = 1e-10) -> None:
        self.points = np.ascontiguousarray(points, dtype=np.float64)
        if self.points.ndim != 2 or self.points.shape[1] != 3:
            raise ValueError(f"points must be (N, 3), got {self.points.shape}")
        self.blocks = _parse_cells(cells)
        self.tol = float(tol)
        sizes = [c.shape[0] for _, c in self.blocks]
        self.block_start = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        self.n_cells = int(self.block_start[-1])
        self.max_nodes = max(c.shape[1] for _, c in self.blocks)
        n = self.points.shape[0]
        for kind, conn in self.blocks:
            if conn.min() < 0 or conn.max() >= n:
                raise ValueError(f"{kind} connectivity refers to vertices outside 0..{n - 1}")
        self._last: tuple[np.ndarray, Location] | None = None  # one-entry locate cache
        self._prepare_cells()
        self._build_locator()

    # ------------------------------------------------------------------ setup
    def _prepare_cells(self) -> None:
        lo, hi, self._tet_inv, self._tet_x0 = [], [], {}, {}
        for b, (kind, conn) in enumerate(self.blocks):
            xyz = self.points[conn]  # (M, k, 3)
            lo.append(xyz.min(axis=1))
            hi.append(xyz.max(axis=1))
            if kind in _TET_FAMILY:
                x0 = xyz[:, 0]
                edges = np.stack([xyz[:, 1] - x0, xyz[:, 2] - x0, xyz[:, 3] - x0], axis=2)
                scale = np.abs(edges).max(axis=(1, 2))
                det = np.linalg.det(edges)
                self._tet_inv[b] = _inv3(edges, np.abs(det) <= 1e-12 * scale**3)
                self._tet_x0[b] = x0
            if kind == "tetra10":
                mid = 0.5 * (xyz[:, _TET10_EDGES[:, 0]] + xyz[:, _TET10_EDGES[:, 1]])
                length = np.linalg.norm(
                    xyz[:, _TET10_EDGES[:, 0]] - xyz[:, _TET10_EDGES[:, 1]], axis=2
                )
                off = np.linalg.norm(xyz[:, 4:] - mid, axis=2)
                if np.any(off > 1e-6 * length):
                    raise ValueError(
                        "tetra10 cells with curved edges (or a node order other than "
                        "VTK/meshio's) are not supported"
                    )
        self.cell_lo = np.concatenate(lo)
        self.cell_hi = np.concatenate(hi)
        diag = np.linalg.norm(self.cell_hi - self.cell_lo, axis=1)
        used = np.unique(np.concatenate([conn.ravel() for _, conn in self.blocks]))
        if not np.all(np.isfinite(self.points[used])):
            raise ValueError("cell vertices must have finite coordinates")
        scale = np.abs(self.points[used]).max()
        pad = (8 * self.tol * diag + 64 * np.finfo(float).eps * scale)[:, None]
        self._box_lo = self.cell_lo - pad
        self._box_hi = self.cell_hi + pad

    def _build_locator(self) -> None:
        lo, hi = self._box_lo, self._box_hi
        self._origin = lo.min(axis=0)
        domain = hi.max(axis=0) - self._origin
        ext = hi - lo
        floor_ext = max(domain.max() * 1e-12, np.finfo(float).tiny)
        size = np.cbrt(np.prod(np.maximum(ext, floor_ext), axis=1))
        b0 = float(np.median(size))
        level = matlab_round(np.log(size / b0) / np.log(_LEVEL_RATIO)).astype(np.int64)
        min_bucket = domain.max() / 2.0**20  # keep bucket keys within int64
        self._levels: list[_Level] = []
        for lev in np.unique(level):
            cells = np.flatnonzero(level == lev)
            b = max(b0 * _LEVEL_RATIO ** float(lev), min_bucket)
            self._levels.append(self._bucket_level(cells, b, domain))

    def _bucket_level(self, cells: np.ndarray, b: float, domain: np.ndarray) -> _Level:
        dims = np.floor(domain / b).astype(np.int64) + 1
        i0 = np.floor((self._box_lo[cells] - self._origin) / b).astype(np.int64)
        i1 = np.floor((self._box_hi[cells] - self._origin) / b).astype(np.int64)
        i0 = np.clip(i0, 0, dims - 1)
        i1 = np.clip(i1, 0, dims - 1)
        span = i1 - i0 + 1
        count = span.prod(axis=1)
        total = int(count.sum())
        if total > _MAX_CELL_BUCKET_PAIRS:
            raise MemoryError(
                f"point locator would need {total} cell-bucket entries; the mesh has "
                "extremely anisotropic cells"
            )
        rep = np.repeat(np.arange(cells.size), count)
        k = np.arange(total) - np.repeat(np.cumsum(count) - count, count)
        sx, sy = span[rep, 0], span[rep, 1]
        ix = i0[rep, 0] + k % sx
        iy = i0[rep, 1] + (k // sx) % sy
        iz = i0[rep, 2] + k // (sx * sy)
        key = ix + dims[0] * (iy + dims[1] * iz)
        order = np.argsort(key, kind="stable")  # cells stay ascending within a bucket
        key = key[order]
        start = np.flatnonzero(np.concatenate([[True], key[1:] != key[:-1]]))
        return _Level(
            size=b,
            dims=dims,
            keys=key[start],
            offsets=np.concatenate([start, [total]]).astype(np.int64),
            cells=cells[rep[order]],
        )

    # --------------------------------------------------------------- queries
    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.cell_lo.min(axis=0), self.cell_hi.max(axis=0)

    @property
    def n_levels(self) -> int:
        return len(self._levels)

    def candidates(self, points: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """``(q, c)`` pairs: cell ``c`` is in the bucket of point ``q`` and its
        (padded) bounding box contains the point. Superset of the containing cells."""
        p = np.atleast_2d(np.asarray(points, dtype=np.float64))
        qs, cs = [], []
        for q, start, count, lev in self._lookup(p):
            idx = np.repeat(start - (np.cumsum(count) - count), count) + np.arange(count.sum())
            qs.append(np.repeat(q, count))
            cs.append(lev.cells[idx])
        q = np.concatenate(qs)
        c = np.concatenate(cs)
        pq = p[q]
        keep = np.all((pq >= self._box_lo[c]) & (pq <= self._box_hi[c]), axis=1)
        return q[keep], c[keep]

    def _lookup(self, p: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, _Level]]:
        """Per level: query rows with a non-empty bucket, CSR start and count."""
        out = []
        for lev in self._levels:
            ijk = np.floor((p - self._origin) / lev.size)
            ok = np.all((ijk >= 0) & (ijk < lev.dims), axis=1)  # False for NaN
            ijk = np.where(ok[:, None], ijk, 0).astype(np.int64)
            key = ijk[:, 0] + lev.dims[0] * (ijk[:, 1] + lev.dims[1] * ijk[:, 2])
            pos = np.searchsorted(lev.keys, key)
            pos_c = np.minimum(pos, lev.keys.size - 1)
            q = np.flatnonzero(ok & (pos < lev.keys.size) & (lev.keys[pos_c] == key))
            start = lev.offsets[pos_c[q]]
            out.append((q, start, lev.offsets[pos_c[q] + 1] - start, lev))
        return out

    def _n_pairs(self, p: np.ndarray) -> int:
        return int(sum(int(count.sum()) for _, _, count, _ in self._lookup(p)))

    def _block_of(self, c: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.block_start, c, side="right") - 1

    def _reference(self, p: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Reference coordinates (P, 3) of points ``p`` in cells ``c`` and the
        containment score (min distance to the reference faces; NaN if unknown)."""
        ref = np.full((c.size, 3), np.nan)
        score = np.full(c.size, np.nan)
        block = self._block_of(c)
        for b in np.unique(block):
            sel = np.flatnonzero(block == b)
            kind, conn = self.blocks[b]
            local = c[sel] - self.block_start[b]
            if kind in _TET_FAMILY:
                r = np.einsum(
                    "pij,pj->pi", self._tet_inv[b][local], p[sel] - self._tet_x0[b][local]
                )
                s = np.minimum(r.min(axis=1), 1.0 - r.sum(axis=1))
            else:
                r = self._newton(kind, self.points[conn[local]], p[sel])
                if kind in ("hexahedron", "pyramid"):
                    s = np.minimum(r, 1.0 - r).min(axis=1)
                else:  # wedge
                    s = np.minimum.reduce(
                        [r[:, 0], r[:, 1], 1.0 - r[:, 0] - r[:, 1], r[:, 2], 1.0 - r[:, 2]]
                    )
            ref[sel], score[sel] = r, s
        return ref, score

    def _newton(self, kind: str, xyz: np.ndarray, p: np.ndarray) -> np.ndarray:
        """Invert the isoparametric map of hexahedra / wedges / pyramids by Newton's method.

        Returns NaN rows where it does not converge (points far outside a cell,
        or a degenerate cell); those pairs are not containing pairs.
        """
        shape = _ISO_SHAPES[kind]
        p = p - xyz[:, 0]  # local coordinates: no cancellation far from the origin
        xyz = xyz - xyz[:, :1]
        start = {"hexahedron": 0.5, "wedge": (1 / 3, 1 / 3, 0.5), "pyramid": (0.5, 0.5, 0.25)}[kind]
        xi = np.empty((p.shape[0], 3))
        xi[:] = start
        active = np.arange(p.shape[0])
        converged = np.zeros(p.shape[0], dtype=bool)
        for _ in range(_NEWTON_MAXIT):
            if active.size == 0:
                break
            n, dn = shape(xi[active])
            x = np.einsum("pk,pkd->pd", n, xyz[active])
            jac = np.einsum("pkd,pke->pde", xyz[active], dn)
            step = np.einsum("pde,pe->pd", _inv3(jac), p[active] - x)
            new = np.clip(xi[active] + step, -1.0, 2.0)
            xi[active] = new
            done = np.all(np.abs(step) <= _NEWTON_TOL, axis=1)
            stuck = ~np.all(np.isfinite(step), axis=1)
            converged[active[done]] = True
            active = active[~(done | stuck)]
        # Non-converged pairs are points outside the cell where the extrapolated map
        # folds (no containing pair was ever seen to fail on a valid cell): outside.
        xi[~converged] = np.nan
        return xi

    def locate(self, points: ArrayLike, chunk: int = 32768) -> Location:
        """Containing cell, reference coordinates and point-data weights of each point."""
        p = np.atleast_2d(np.asarray(points, dtype=np.float64))
        if p.shape[-1] != 3:
            raise ValueError(f"points must be (n, 3), got {p.shape}")
        small = p.shape[0] <= 16  # the serial integrator asks velocity and inside per step
        if small and self._last is not None and np.array_equal(self._last[0], p):
            return self._last[1]
        n = p.shape[0]
        cell = np.full(n, -1, dtype=np.int64)
        ref = np.full((n, 3), np.nan)
        pending = [(lo, min(lo + chunk, n)) for lo in range(0, n, chunk)]
        while pending:
            lo, hi = pending.pop()
            pc = p[lo:hi]
            if hi - lo > 1 and self._n_pairs(pc) > _MAX_QUERY_PAIRS:
                mid = (lo + hi) // 2  # bound the temporaries by pairs, not points
                pending += [(lo, mid), (mid, hi)]
                continue
            q, c = self.candidates(pc)
            if q.size == 0:
                continue
            r, s = self._reference(pc[q], c)
            hit = s >= -self.tol  # False for NaN
            q, c, r, s = q[hit], c[hit], r[hit], s[hit]
            # per point: deepest first; within tol of a face counts as a tie -> lowest index
            depth = np.where(s > self.tol, s, 0.0)
            order = np.lexsort((c, -depth, q))
            q, c, r = q[order], c[order], r[order]
            first = np.concatenate([[True], q[1:] != q[:-1]]) if q.size else q.astype(bool)
            cell[lo + q[first]] = c[first]
            ref[lo + q[first]] = r[first]
        loc = Location(cell, ref, *self._weights(cell, ref))
        if small:
            self._last = (p.copy(), loc)
        return loc

    def _weights(self, cell: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nodes = np.zeros((cell.size, self.max_nodes), dtype=np.int64)
        weights = np.zeros((cell.size, self.max_nodes))
        inside = np.flatnonzero(cell >= 0)
        block = self._block_of(cell[inside])
        for b in np.unique(block):
            sel = inside[block == b]
            kind, conn = self.blocks[b]
            k = conn.shape[1]
            cn = conn[cell[sel] - self.block_start[b]]
            nodes[sel, :k] = cn
            nodes[sel, k:] = cn[:, :1]  # padding (weight 0) on the cell's own vertex
            if kind in _TET_FAMILY:
                weights[sel, :k] = _tet_weights(ref[sel], kind == "tetra10")
            else:
                weights[sel, :k] = _ISO_SHAPES[kind](ref[sel])[0]
        return nodes, weights

    def inside(self, points: ArrayLike) -> np.ndarray:
        return self.locate(points).inside

    def sample(self, location: Location, values: np.ndarray, center: str) -> np.ndarray:
        """Point data interpolated with the shape functions, or cell data of the
        containing cell; 0 outside. ``values`` (N, ...) or (n_cells, ...)."""
        if center == "point":
            out = np.einsum("nk,nk...->n...", location.weights, values[location.nodes])
            out[~location.inside] = 0.0
            return out
        if center == "cell":
            out = values[np.maximum(location.cell, 0)].astype(np.float64, copy=True)
            out[~location.inside] = 0.0
            return out
        raise ValueError(f"center must be 'point' or 'cell', got {center!r}")

    def check_values(self, values: Any, center: str, name: str = "values") -> np.ndarray:
        """Validate point or cell data; cell data may be a list of per-block arrays."""
        if center == "cell" and isinstance(values, (list, tuple)):
            values = np.concatenate([np.asarray(v, dtype=np.float64) for v in values])
        values = np.asarray(values, dtype=np.float64)
        expected = {"point": self.points.shape[0], "cell": self.n_cells}
        if center not in expected:
            raise ValueError(f"center must be 'point' or 'cell', got {center!r}")
        if values.shape[0] != expected[center]:
            raise ValueError(
                f"{name}: {center} data needs {expected[center]} rows, got {values.shape[0]}"
            )
        return values


class MeshFlowField:
    """Velocity on an unstructured mesh: a :class:`~pyproteus.flow.field.FlowField`.

    ``velocity`` is (N, 3) point data (``center="point"``: linear interpolation
    on tetrahedra, trilinear on hexahedra, linear×linear on wedges, VTK's
    collapsed-hexahedron functions on pyramids, quadratic on
    ``tetra10``) or (n_cells, 3) cell data (``center="cell"``: piecewise constant;
    also a list of per-block arrays, as meshio's ``cell_data``). The domain is
    the mesh: every cell, including wall cells with zero velocity, is inside;
    velocity is zero outside. Steady (``t`` ignored); see
    :class:`~pyproteus.flow.timefield.TimeInterpolator` for time series.
    """

    def __init__(
        self,
        points: ArrayLike,
        cells: Any,
        velocity: Any,
        center: str = "point",
        *,
        tol: float = 1e-10,
    ) -> None:
        self._init(UnstructuredMesh(points, cells, tol=tol), velocity, center)

    @classmethod
    def on_mesh(cls, mesh: UnstructuredMesh, velocity: Any, center: str = "point") -> MeshFlowField:
        """A field on an existing mesh (shares its locator)."""
        self = cls.__new__(cls)
        self._init(mesh, velocity, center)
        return self

    def _init(self, mesh: UnstructuredMesh, velocity: Any, center: str) -> None:
        self.mesh = mesh
        self.center = center
        self.values = mesh.check_values(velocity, center, "velocity")
        if self.values.ndim != 2 or self.values.shape[1] != 3:
            raise ValueError(f"velocity must have 3 components, got {self.values.shape}")

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.mesh.bounds

    @property
    def time_range(self) -> tuple[float, float]:
        return (-np.inf, np.inf)

    def locate(self, points: ArrayLike) -> Location:
        return self.mesh.locate(points)

    def velocity(self, points: ArrayLike, t: float = 0.0) -> np.ndarray:
        return self.mesh.sample(self.mesh.locate(points), self.values, self.center)

    def inside(self, points: ArrayLike, t: float = 0.0) -> np.ndarray:
        return self.mesh.locate(points).inside
