"""Boundary of a flow mesh: walls, inlets, outlets and the acoustic vessel mask (D-34).

:func:`boundary_faces` extracts the boundary surface of a volume mesh (faces
used by exactly one cell), oriented outwards and triangulated.
:func:`build_boundary` assigns every boundary triangle to a named patch with a
role, ``wall``, ``inlet`` or ``outlet``:

1. patches from the mesh tags (Gmsh physical groups, SimVascular face files,
   OpenFOAM ``boundary``), with roles from their names/types;
2. user overrides (``inlets=``, ``outlets=``, ``walls=``): patch names or
   :class:`Plane` selectors;
3. everything still unknown is detected from the flow: boundary triangles with
   a significant normal velocity are *open*; connected open triangles form a
   patch, an inlet when its net flux enters the domain, an outlet otherwise.
   The rest is wall. Tagged patches with no role hint get their role from their
   net flux the same way.

:class:`Boundary` answers which boundary a bubble left through
(:meth:`Boundary.closest`), gives inlet faces and their flux for re-injection,
and the vessel mask on an acoustic grid (:meth:`Boundary.vessel_mask`), so
``define_medium`` can use the flow mesh instead of an STL.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from pyproteus.flow.mesh import UnstructuredMesh

__all__ = [
    "INLET",
    "OUTLET",
    "WALL",
    "Boundary",
    "Plane",
    "boundary_faces",
    "build_boundary",
]

WALL, INLET, OUTLET = 0, 1, 2
ROLE_CODES = {"wall": WALL, "inlet": INLET, "outlet": OUTLET}
ROLE_NAMES = {v: k for k, v in ROLE_CODES.items()}

#: local faces per cell type (corner nodes, cyclic order)
CELL_FACES: dict[str, list[tuple[int, ...]]] = {
    "tetra": [(0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)],
    "hexahedron": [
        (0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
    ],
    "wedge": [(0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)],
    "pyramid": [(0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)],
}  # fmt: skip
CELL_FACES["tetra10"] = CELL_FACES["tetra"]
_CORNERS = {"tetra": 4, "tetra10": 4, "hexahedron": 8, "wedge": 6, "pyramid": 5}


def _face_keys(faces: np.ndarray) -> np.ndarray:
    """Sorted vertex tuples padded to 4 with -1 (order-independent face identity)."""
    k = np.sort(faces, axis=1, kind="stable")
    if k.shape[1] == 3:
        k = np.concatenate([np.full((k.shape[0], 1), -1, dtype=k.dtype), k], axis=1)
    return k


def _void(keys: np.ndarray) -> np.ndarray:
    keys = np.ascontiguousarray(keys, dtype=np.int64)
    return keys.view(np.dtype((np.void, keys.dtype.itemsize * keys.shape[1]))).ravel()


def _triangulate(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Triangles (and source row) of tris (F, 3) or quads (F, 4): ``(a,b,c), (a,c,d)``."""
    if faces.shape[1] == 3:
        return faces, np.arange(faces.shape[0])
    t = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]], axis=0)
    src = np.concatenate([np.arange(faces.shape[0])] * 2)
    order = np.argsort(src, kind="stable")
    return t[order], src[order]


def boundary_faces(mesh: UnstructuredMesh) -> dict[str, np.ndarray]:
    """Boundary polygons of ``mesh`` (faces of exactly one cell), outward-oriented.

    Returns ``{"faces3": (F3, 3), "faces4": (F4, 4), "cell3": (F3,), "cell4": (F4,)}``
    with vertex indices and the global index of the cell owning each face.
    """
    out = {}
    for nv in (3, 4):
        faces, owner = [], []
        for b, (kind, conn) in enumerate(mesh.blocks):
            cid = mesh.block_start[b] + np.arange(conn.shape[0])
            for lf in CELL_FACES[kind]:
                if len(lf) == nv:
                    faces.append(conn[:, list(lf)])
                    owner.append(cid)
        if not faces:
            out[f"faces{nv}"] = np.zeros((0, nv), dtype=np.int64)
            out[f"cell{nv}"] = np.zeros(0, dtype=np.int64)
            continue
        f = np.concatenate(faces)
        o = np.concatenate(owner)
        _, inv, cnt = np.unique(_void(_face_keys(f)), return_inverse=True, return_counts=True)
        keep = cnt[inv] == 1
        f, o = f[keep], o[keep]
        # outward: normal · (face centroid - cell centroid) > 0
        nrm = _polygon_normal(mesh.points, f)
        cc = _cell_centroids(mesh, o)
        flip = np.einsum("ij,ij->i", nrm, mesh.points[f].mean(axis=1) - cc) < 0
        f[flip] = f[flip, ::-1]
        out[f"faces{nv}"], out[f"cell{nv}"] = f, o
    return out


def _polygon_normal(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted normal (not normalised) of triangles or quads (diagonal cross product)."""
    x = points[faces]
    if faces.shape[1] == 3:
        return 0.5 * np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    return 0.5 * np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1])


def _cell_centroids(mesh: UnstructuredMesh, cells: np.ndarray) -> np.ndarray:
    out = np.empty((cells.size, 3))
    block = np.searchsorted(mesh.block_start, cells, side="right") - 1
    for b in np.unique(block):
        sel = np.flatnonzero(block == b)
        kind, conn = mesh.blocks[b]
        nodes = conn[cells[sel] - mesh.block_start[b], : _CORNERS[kind]]
        out[sel] = mesh.points[nodes].mean(axis=1)
    return out


@dataclass(frozen=True)
class Plane:
    """Selects boundary faces near a plane: centroid within ``tol`` of the plane
    through ``point`` with normal ``normal``, face normal within ~25° of ±``normal``,
    and (if given) within ``radius`` of ``point``. Units of the placed mesh (m)."""

    point: ArrayLike
    normal: ArrayLike
    tol: float = 1e-6
    radius: float | None = None

    def select(self, centroids: np.ndarray, normals: np.ndarray) -> np.ndarray:
        p = np.asarray(self.point, dtype=float).reshape(3)
        n = np.asarray(self.normal, dtype=float).reshape(3)
        n = n / np.linalg.norm(n)
        d = (centroids - p) @ n
        ok = (np.abs(d) <= self.tol) & (np.abs(normals @ n) >= 0.9)
        if self.radius is not None:
            r = np.linalg.norm((centroids - p) - d[:, None] * n, axis=1)
            ok &= r <= self.radius
        return ok


Selector = str | Plane


@dataclass
class Boundary:
    """Boundary triangles of a flow mesh with patches and roles (see the module docstring).

    Arrays per triangle: ``triangles`` (T, 3) outward-oriented vertex indices,
    ``cell`` owning cell, ``normals`` unit outward, ``areas``, ``centroids``,
    ``patch`` index into ``patch_names``/``patch_roles``. ``patch_flux`` is the
    net volume flux (m³/s, positive out) of each patch in the velocity used for
    the detection (NaN without velocity). ``mesh`` is the volume mesh.
    """

    points: np.ndarray
    triangles: np.ndarray
    cell: np.ndarray
    patch: np.ndarray
    patch_names: list[str]
    patch_roles: list[str]
    patch_flux: np.ndarray
    mesh: UnstructuredMesh | None = None
    normals: np.ndarray = field(init=False)
    areas: np.ndarray = field(init=False)
    centroids: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        x = self.points[self.triangles]
        cr = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        a = np.linalg.norm(cr, axis=1)
        self.areas = 0.5 * a
        with np.errstate(invalid="ignore", divide="ignore"):
            self.normals = np.where(a[:, None] > 0, cr / a[:, None], 0.0)
        self.centroids = x.mean(axis=1)
        self._tree: cKDTree | None = None
        # largest centroid-to-vertex distance: bounds the closest-point search
        self._radius = float(np.linalg.norm(x - self.centroids[:, None], axis=2).max(initial=0))

    # ------------------------------------------------------------------ roles
    @property
    def role(self) -> np.ndarray:
        """Role code per triangle (:data:`WALL`, :data:`INLET`, :data:`OUTLET`)."""
        codes = np.array([ROLE_CODES[r] for r in self.patch_roles], dtype=np.int64)
        return codes[self.patch]

    def triangles_of(self, role: str) -> np.ndarray:
        return np.flatnonzero(self.role == ROLE_CODES[role])

    def summary(self) -> list[dict[str, Any]]:
        """One dict per patch: name, role, triangles, area, net flux."""
        return [
            {
                "name": n,
                "role": r,
                "triangles": int(np.sum(self.patch == i)),
                "area": float(self.areas[self.patch == i].sum()),
                "flux": float(self.patch_flux[i]),
            }
            for i, (n, r) in enumerate(zip(self.patch_names, self.patch_roles, strict=True))
        ]

    # --------------------------------------------------------------- queries
    def closest(
        self, points: ArrayLike, triangles: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Closest boundary triangle, closest point on it and distance, per point.

        Exact: candidates are all triangles whose centroid lies within
        ``d0 + r_max`` of the point (``d0`` the nearest-centroid distance,
        ``r_max`` the largest centroid-to-vertex distance). ``triangles``
        restricts the search to a subset (indices).
        """
        p = np.atleast_2d(np.asarray(points, dtype=float))
        if triangles is None:
            if self._tree is None:
                self._tree = cKDTree(self.centroids)
            tree, ids, radius = self._tree, None, self._radius
        else:
            ids = np.asarray(triangles, dtype=np.int64)
            tree = cKDTree(self.centroids[ids])
            x = self.points[self.triangles[ids]]
            radius = float(np.linalg.norm(x - self.centroids[ids, None], axis=2).max(initial=0))
        d0, _ = tree.query(p)
        cand = tree.query_ball_point(p, d0 + radius + 1e-12 * (1 + d0))
        q = np.repeat(np.arange(p.shape[0]), [len(c) for c in cand])
        c = np.concatenate([np.asarray(c, dtype=np.int64) for c in cand])
        if ids is not None:
            c = ids[c]
        cp = _closest_on_triangles(p[q], self.points[self.triangles[c]])
        d = np.linalg.norm(cp - p[q], axis=1)
        order = np.lexsort((c, d, q))
        first = np.concatenate([[True], q[order][1:] != q[order][:-1]])
        sel = order[first]
        return c[sel], cp[sel], d[sel]

    def vessel_mask(
        self,
        grid_x: ArrayLike,
        grid_y: ArrayLike,
        grid_z: ArrayLike,
        *,
        method: str = "voxelise",
        mesh: UnstructuredMesh | None = None,
    ) -> np.ndarray:
        """Boolean ``(Nx, Ny, Nz)`` vessel mask on a rectilinear (acoustic) grid.

        ``method="voxelise"`` ray-casts the closed boundary surface (walls and
        caps) with :func:`pyproteus.geometry.voxelise`, as ``define_medium`` does
        for an STL; ``"locate"`` tests every grid point against the mesh cells
        (exact, needs ``mesh``, slower on large grids).
        """
        gx, gy, gz = (np.asarray(g, dtype=float).ravel() for g in (grid_x, grid_y, grid_z))
        if method == "voxelise":
            from pyproteus.geometry import voxelise

            return np.asarray(voxelise(gx, gy, gz, self.stl_facets()), dtype=bool)
        if method == "locate":
            if mesh is None:
                raise ValueError("method='locate' needs mesh=")
            X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
            pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
            return mesh.inside(pts).reshape(X.shape)
        raise ValueError(f"method must be 'voxelise' or 'locate', got {method!r}")

    def stl_facets(self) -> np.ndarray:
        """Boundary triangles as ``(T, 3, 3)`` facets ``[n, xyz, vertex]``
        (the layout of :func:`pyproteus.geometry.read_stl`)."""
        return np.ascontiguousarray(self.points[self.triangles].transpose(0, 2, 1))


def _closest_on_triangles(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Closest point on each triangle ``tri`` (P, 3, 3) to ``p`` (P, 3)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    nn = np.einsum("ij,ij->i", n, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.einsum("ij,ij->i", p - a, n) / nn
        proj = p - t[:, None] * n
        # barycentric coordinates of the projection
        v0, v1, v2 = ab, ac, proj - a
        d00 = np.einsum("ij,ij->i", v0, v0)
        d01 = np.einsum("ij,ij->i", v0, v1)
        d11 = np.einsum("ij,ij->i", v1, v1)
        d20 = np.einsum("ij,ij->i", v2, v0)
        d21 = np.einsum("ij,ij->i", v2, v1)
        den = d00 * d11 - d01 * d01
        v = (d11 * d20 - d01 * d21) / den
        w = (d00 * d21 - d01 * d20) / den
    inside = (v >= 0) & (w >= 0) & (v + w <= 1) & (nn > 0)
    best = np.where(inside[:, None], proj, np.nan)
    bestd = np.where(inside, np.linalg.norm(proj - p, axis=1), np.inf)
    for s, e in ((a, b), (b, c), (c, a)):
        se = e - s
        ll = np.einsum("ij,ij->i", se, se)
        with np.errstate(invalid="ignore", divide="ignore"):
            u = np.clip(np.einsum("ij,ij->i", p - s, se) / ll, 0.0, 1.0)
        u = np.where(ll > 0, u, 0.0)
        q = s + u[:, None] * se
        dq = np.linalg.norm(q - p, axis=1)
        better = ~inside & (dq < bestd)
        best[better], bestd[better] = q[better], dq[better]
    return best


def _components(triangles: np.ndarray, n_points: int) -> np.ndarray:
    """Connected components of triangles sharing a vertex."""
    t = triangles.shape[0]
    if t == 0:
        return np.zeros(0, dtype=np.int64)
    rows = np.repeat(np.arange(t), 3)
    inc = sparse.csr_matrix((np.ones(3 * t), (rows, triangles.ravel())), shape=(t, n_points))
    adj = inc @ inc.T
    _, lab = connected_components(adj, directed=False)
    return lab.astype(np.int64)


def _grow_coplanar(
    tris: np.ndarray, normals: np.ndarray, opened: np.ndarray, allowed: np.ndarray
) -> np.ndarray:
    """Add to the open set the rim triangles of an opening: allowed triangles that share an
    edge with a coplanar open triangle (normals within ~2.5°) and whose every edge borders
    either an open triangle or a non-coplanar one (they sit between the opening and a
    bend of the surface). Rim triangles of a cap whose vertices all lie on the no-slip
    wall carry no flux but belong to the cap; a flat wall around an opening (a port in a
    plane) does not grow into it, since its triangles border coplanar wall triangles."""
    opened = opened.copy()
    if not opened.any():
        return opened
    e = np.sort(
        np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1, kind="stable"
    )
    owner = np.tile(np.arange(tris.shape[0]), 3)
    key = _void(e)
    order = np.argsort(key, kind="stable")
    key, owner = key[order], owner[order]
    same = key[1:] == key[:-1]
    a, c = owner[:-1][same], owner[1:][same]  # triangle pairs sharing an edge
    a, c = np.concatenate([a, c]), np.concatenate([c, a])
    coplanar = np.einsum("ij,ij->i", normals[a], normals[c]) > 0.999
    nt = tris.shape[0]
    while True:
        # per candidate c: does it touch the opening, and does it border coplanar non-open?
        touch = np.zeros(nt, dtype=bool)
        touch[c[coplanar & opened[a]]] = True
        blocked = np.zeros(nt, dtype=bool)
        blocked[c[coplanar & ~opened[a]]] = True
        add = touch & ~blocked & ~opened & allowed
        if not add.any():
            return opened
        opened[add] = True


def build_boundary(
    mesh: UnstructuredMesh,
    *,
    patches: dict[str, list[tuple[str, np.ndarray]]] | None = None,
    patch_roles: dict[str, str | None] | None = None,
    normal_velocity: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    inlets: Sequence[Selector] | None = None,
    outlets: Sequence[Selector] | None = None,
    walls: Sequence[Selector] | None = None,
    open_threshold: float = 0.01,
) -> Boundary:
    """Boundary with patches and roles (see the module docstring).

    Parameters
    ----------
    mesh
        The volume mesh (placed, SI units).
    patches, patch_roles
        Tagged boundary faces by name (``FlowSource.patches``) and role hints.
    normal_velocity
        ``f(centroids (T, 3), normals (T, 3)) -> (T,)`` outward normal velocity
        at the boundary triangles, used to detect open boundaries and the sign
        of patch fluxes (e.g. the maximum magnitude over a series, signed by
        the mean). ``None``: untagged faces are walls.
    inlets, outlets, walls
        Overrides: patch names, or :class:`Plane` selectors that carve a new
        patch out of the boundary. When inlets or outlets are given, untagged
        faces outside them are walls (no flow-based detection).
    open_threshold
        A triangle is open when ``|u·n|`` exceeds this fraction of the largest
        ``|u·n|`` on the boundary.
    """
    bf = boundary_faces(mesh)
    t3, s3 = _triangulate(bf["faces3"])
    t4, s4 = _triangulate(bf["faces4"])
    tris = np.concatenate([t3, t4]).astype(np.int64)
    cell = np.concatenate([bf["cell3"][s3], bf["cell4"][s4]])
    # face identity of every triangle (for matching tags)
    face_key = np.concatenate(
        [_void(_face_keys(bf["faces3"]))[s3], _void(_face_keys(bf["faces4"]))[s4]]
    )
    tri_key = _void(_face_keys(tris))  # tags given as triangles of quad faces
    names: list[str] = []
    roles: list[str | None] = []
    patch = np.full(tris.shape[0], -1, dtype=np.int64)
    hints = dict(patch_roles or {})
    for name, blocks in (patches or {}).items():
        keys = np.concatenate([_void(_face_keys(np.asarray(c))) for _, c in blocks])
        hit = np.isin(face_key, keys) | np.isin(tri_key, keys)
        if not hit.any():
            warnings.warn(f"patch {name!r} has no face on the mesh boundary", stacklevel=2)
            continue
        names.append(name)
        roles.append(hints.get(name))
        patch[hit & (patch < 0)] = len(names) - 1
    b = Boundary(mesh.points, tris, cell, patch, names, [], np.zeros(0))
    # overrides
    for role, sel in (("inlet", inlets), ("outlet", outlets), ("wall", walls)):
        for k, s in enumerate(sel or []):
            if isinstance(s, Plane):
                hit = s.select(b.centroids, b.normals)
                if not hit.any():
                    raise ValueError(f"{role} plane {s} selects no boundary face")
                names.append(f"{role}_plane{k}")
                roles.append(role)
                patch[hit] = len(names) - 1
            else:
                if s not in names:
                    raise KeyError(f"{role} {s!r} is not a patch; patches: {names}")
                roles[names.index(s)] = role
    # flow-based detection
    un = None
    if normal_velocity is not None:
        un = np.asarray(normal_velocity(b.centroids, b.normals), dtype=float).reshape(-1)
    untagged = patch < 0
    if untagged.any():
        if un is None or inlets or outlets:  # user-given openings: the rest is wall
            names.append("wall")
            roles.append("wall")
            patch[untagged] = len(names) - 1
        else:
            scale = np.abs(un).max(initial=0.0)
            opened = (
                untagged & (np.abs(un) > open_threshold * scale) if scale > 0 else untagged & False
            )
            opened = _grow_coplanar(tris, b.normals, opened, untagged)
            idx = np.flatnonzero(opened)
            lab = _components(tris[idx], mesh.points.shape[0])
            counts = {"inlet": 0, "outlet": 0}
            for comp in range(lab.max(initial=-1) + 1):
                sel = idx[lab == comp]
                flux = float(np.sum(un[sel] * b.areas[sel]))
                role = "inlet" if flux < 0 else "outlet"
                names.append(f"{role}{counts[role]}")
                counts[role] += 1
                roles.append(role)
                patch[sel] = len(names) - 1
            rest = untagged & ~opened
            if rest.any():
                names.append("wall")
                roles.append("wall")
                patch[rest] = len(names) - 1
    flux = np.array(
        [np.sum(un[patch == i] * b.areas[patch == i]) if un is not None else np.nan
         for i in range(len(names))]
    )  # fmt: skip
    # tagged patches without a role: by flux
    for i, r in enumerate(roles):
        if r is None:
            if un is None:
                roles[i] = "wall"
                warnings.warn(
                    f"patch {names[i]!r} has no role and no velocity was given: wall",
                    stacklevel=2,
                )
                continue
            sel = patch == i
            ref = np.abs(un).max(initial=0.0)
            mean_un = abs(flux[i]) / max(b.areas[sel].sum(), np.finfo(float).tiny)
            if ref == 0 or mean_un <= open_threshold * ref:
                roles[i] = "wall"
            else:
                roles[i] = "inlet" if flux[i] < 0 else "outlet"
    out = Boundary(mesh.points, tris, cell, patch, names, [str(r) for r in roles], flux, mesh)
    present = set(out.role.tolist())
    if (inlets or outlets) and not {INLET, OUTLET} <= present:
        warnings.warn(
            "inlets/outlets were given by hand but the boundary has "
            f"{'no outlet' if OUTLET not in present else 'no inlet'}: the other untagged "
            "faces are walls",
            stacklevel=2,
        )
    if INLET not in set(out.role.tolist()):
        warnings.warn(
            "no inlet found on the flow boundary: bubbles that leave cannot re-enter "
            "(give inlets= or a velocity for automatic detection)",
            stacklevel=2,
        )
    return out
