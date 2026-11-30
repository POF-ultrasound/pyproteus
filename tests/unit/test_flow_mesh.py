"""Unit tests of the mesh-backed flow fields (``pyproteus.flow.mesh``, ``timefield``,
``resample``): analytic fields on generated meshes, no data, no MATLAB."""

from __future__ import annotations

import itertools
import time

import numpy as np
import pytest
from scipy.spatial import Delaunay

import pyproteus.flow.mesh as mesh_module
from pyproteus.flow import (
    FlowField,
    GridFlowField,
    MeshFlowField,
    TimeInterpolator,
    UnstructuredMesh,
    resample_to_grid,
    synthetic_pipe,
)

# VTK / meshio node orders, written out here (not imported) so a wrong order in
# the module is not copied into the test meshes
_HEX_CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
)
_TET10_EDGES = np.array([[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]])

RNG = np.random.default_rng(20261130)


# ---------------------------------------------------------------- mesh builders
def grid_points(xs, ys, zs):
    """Vertices of a structured grid, x fastest; ``vid(i, j, k)`` is the index."""
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([X.ravel(order="F"), Y.ravel(order="F"), Z.ravel(order="F")])


def hex_cells(nx, ny, nz):
    """(nx*ny*nz, 8) VTK hexahedra on the grid of ``grid_points`` (x fastest)."""
    i, j, k = (
        a.ravel(order="F") for a in np.meshgrid(*map(np.arange, (nx, ny, nz)), indexing="ij")
    )
    cor = _HEX_CORNERS.astype(int)
    return (i[:, None] + cor[:, 0]) + (nx + 1) * (
        (j[:, None] + cor[:, 1]) + (ny + 1) * (k[:, None] + cor[:, 2])
    )


def kuhn_tets(hexes):
    """6 tetrahedra per hexahedron (Kuhn split along the 0-6 diagonal; conforming)."""
    corner = {tuple(c): n for n, c in enumerate(_HEX_CORNERS.astype(int))}
    tets = []
    for perm in itertools.permutations(range(3)):
        path, c = [corner[(0, 0, 0)]], [0, 0, 0]
        for ax in perm:
            c[ax] = 1
            path.append(corner[tuple(c)])
        if np.linalg.det(np.eye(3)[list(perm)]) < 0:  # odd permutation: fix the orientation
            path[2], path[3] = path[3], path[2]
        tets.append(hexes[:, path])
    return np.concatenate(tets)


def wedges(hexes):
    """2 wedges per hexahedron, split along the 0-2 diagonal of the bottom face."""
    return np.concatenate([hexes[:, [0, 1, 2, 4, 5, 6]], hexes[:, [0, 2, 3, 4, 6, 7]]])


def tet10(points, tets):
    """Straight-edged tetra10 from tetra: shared mid-edge nodes appended to ``points``."""
    e = np.sort(tets[:, _TET10_EDGES], axis=2, kind="stable").reshape(-1, 2)
    uniq, inv = np.unique(e, axis=0, return_inverse=True)
    mid = 0.5 * (points[uniq[:, 0]] + points[uniq[:, 1]])
    pts = np.vstack([points, mid])
    return pts, np.hstack([tets, points.shape[0] + inv.reshape(-1, 6)])


def tet_volumes(points, tets):
    x = points[tets]
    return np.linalg.det(np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]], 2)) / 6


def unit_cube(n, jitter=0.0, rotate=False):
    xs = np.linspace(0.0, 1.0, n + 1)
    pts = grid_points(xs, xs, xs)
    if jitter:
        interior = np.all((pts > 1e-9) & (pts < 1 - 1e-9), axis=1)
        pts[interior] += RNG.uniform(-jitter, jitter, (interior.sum(), 3)) / n
    if rotate:
        q, _ = np.linalg.qr(RNG.normal(size=(3, 3)))
        pts = np.einsum("ij,nj->ni", q, pts) + np.array([0.3, -2.0, 5.0])
        return pts, hex_cells(n, n, n), q
    return pts, hex_cells(n, n, n), np.eye(3)


A = np.array([[0.3, -1.2, 0.7], [2.0, 0.1, -0.4], [-0.6, 0.9, 1.5]])
B = np.array([0.05, -0.2, 0.11])


def linear(x):
    return np.einsum("ij,nj->ni", A, x) + B  # (matmul warns spuriously on Accelerate)


def inside_cube(n, rot=None, shift=0.0):
    q = RNG.uniform(0, 1, (n, 3))
    return q if rot is None else np.einsum("ij,nj->ni", rot, q) + shift


# ------------------------------------------------------------- linear fields
@pytest.mark.parametrize("jitter", [0.0, 0.1])
@pytest.mark.parametrize("kind", ["tetra", "hexahedron", "wedge"])
def test_linear_field_reproduced(kind, jitter):
    pts, hexes, _ = unit_cube(6, jitter)
    cells = {"tetra": kuhn_tets, "hexahedron": lambda h: h, "wedge": wedges}[kind](hexes)
    if kind == "tetra":
        assert tet_volumes(pts, cells).min() > 0
    f = MeshFlowField(pts, [(kind, cells)], linear(pts))
    assert isinstance(f, FlowField)
    q = np.vstack([inside_cube(4000), pts])  # random points and every vertex
    assert f.inside(q).all()
    np.testing.assert_allclose(f.velocity(q), linear(q), rtol=0, atol=1e-12)


def test_rotated_jittered_tets_and_hexes():
    pts, hexes, rot = unit_cube(5, jitter=0.12, rotate=True)
    shift = np.array([0.3, -2.0, 5.0])
    q = inside_cube(3000, rot, shift)
    for kind, cells in (("tetra", kuhn_tets(hexes)), ("hexahedron", hexes)):
        f = MeshFlowField(pts, [(kind, cells)], linear(pts))
        assert f.inside(q).all(), kind
        np.testing.assert_allclose(f.velocity(q), linear(q), atol=1e-12)


def test_irregular_delaunay_mesh_against_find_simplex():
    """A Delaunay tetrahedralisation of random points (irregular cells, slivers) as
    the mesh: on a convex domain ``find_simplex`` is an independent locator."""
    pts = np.vstack([RNG.uniform(0, 1, (3000, 3)), _HEX_CORNERS.astype(float)])
    tri = Delaunay(pts)
    f = MeshFlowField(pts, [("tetra", tri.simplices)], linear(pts))
    q = inside_cube(20000)
    ref = tri.find_simplex(q)
    assert np.all(ref >= 0)
    b = np.einsum("nij,nj->ni", tri.transform[ref, :3], q - tri.transform[ref, 3])
    depth = np.minimum(b.min(axis=1), 1 - b.sum(axis=1))
    clear = depth > 1e-9  # not on a shared face (either cell is right there)
    loc = f.locate(q)
    assert loc.inside.all()
    np.testing.assert_array_equal(loc.cell[clear], ref[clear])
    np.testing.assert_allclose(f.velocity(q), linear(q), atol=1e-11)


def test_reference_coordinates_map_back_on_distorted_hexes():
    pts, hexes, _ = unit_cube(4, jitter=0.15)
    mesh = UnstructuredMesh(pts, [("hexahedron", hexes)])
    q = inside_cube(2000)
    loc = mesh.locate(q)
    assert loc.inside.all()
    assert np.all((loc.ref > -1e-10) & (loc.ref < 1 + 1e-10))
    # x(ref) == q: the weights interpolate the vertex coordinates back to q
    np.testing.assert_allclose(mesh.sample(loc, pts, "point"), q, atol=1e-13)


def test_points_on_faces_edges_vertices():
    pts, hexes, _ = unit_cube(4, jitter=0.1)
    tets = kuhn_tets(hexes)
    f = MeshFlowField(pts, [("tetra", tets)], linear(pts))
    x = pts[tets]
    w = RNG.dirichlet(np.ones(3), size=tets.shape[0])
    face = np.einsum("nk,nkd->nd", w, x[:, 1:])  # on the face opposite vertex 0
    edge = 0.5 * (x[:, 0] + x[:, 2])
    cube_faces = RNG.uniform(0, 1, (600, 3))
    cube_faces[np.arange(600), RNG.integers(0, 3, 600)] = RNG.integers(0, 2, 600)
    corners = _HEX_CORNERS.astype(float)
    for q in (face, edge, pts, cube_faces, corners):
        assert f.inside(q).all()
        np.testing.assert_allclose(f.velocity(q), linear(q), atol=1e-12)
    # same on distorted hexahedra: points on the (non-planar) shared faces
    fh = MeshFlowField(pts, [("hexahedron", hexes)], linear(pts))
    uv = RNG.uniform(0, 1, (hexes.shape[0], 2))
    ref = np.column_stack([np.ones(hexes.shape[0]), uv])
    on_face = fh.mesh.sample(_loc(fh.mesh, ref), pts, "point")  # x(1, u, v) of each cell
    assert fh.inside(on_face).all()
    np.testing.assert_allclose(fh.velocity(on_face), linear(on_face), atol=1e-12)


def _loc(mesh, ref):
    from pyproteus.flow.mesh import Location

    cell = np.arange(ref.shape[0])
    return Location(cell, ref, *mesh._weights(cell, ref))


def test_outside_points():
    pts, hexes, _ = unit_cube(3, jitter=0.1)
    for kind, cells in (
        ("tetra", kuhn_tets(hexes)),
        ("hexahedron", hexes),
        ("wedge", wedges(hexes)),
    ):
        f = MeshFlowField(pts, [(kind, cells)], linear(pts))
        base = RNG.uniform(0.01, 0.99, (300, 3))
        out = []
        for d in range(3):
            for side, off in ((0.0, -1e-7), (1.0, 1e-7)):
                p = base.copy()
                p[:, d] = side + off
                out.append(p)
        out.append(np.array([[5.0, 0.5, 0.5], [-3, -3, -3], [np.nan, 0.5, 0.5], [np.inf, 0, 0]]))
        q = np.vstack(out)
        assert not f.inside(q).any(), kind
        assert np.all(f.velocity(q) == 0), kind
    assert f.velocity(np.array([0.5, 0.5, 0.5])).shape == (1, 3)  # single 3-vector


def test_tetra10_quadratic_poiseuille_exact():
    xs = np.linspace(-1.0, 1.0, 5)
    p1 = grid_points(xs, xs, np.linspace(0, 2, 5))
    pts, cells = tet10(p1, kuhn_tets(hex_cells(4, 4, 4)))

    def poiseuille(x):
        u = np.zeros_like(x)
        u[:, 2] = 0.3 * (1 - x[:, 0] ** 2 - x[:, 1] ** 2)
        return u

    f = MeshFlowField(pts, [("tetra10", cells)], poiseuille(pts))
    q = np.column_stack([RNG.uniform(-1, 1, (3000, 2)), RNG.uniform(0, 2, 3000)])
    assert f.inside(q).all()
    np.testing.assert_allclose(f.velocity(q), poiseuille(q), atol=1e-13)
    # the linear tetra on the same vertices is only second-order accurate
    fl = MeshFlowField(p1, [("tetra", cells[:, :4])], poiseuille(p1))
    err = np.abs(fl.velocity(q) - poiseuille(q)).max()
    assert 1e-3 < err < 0.3 * 0.5**2


def test_curved_tetra10_rejected():
    xs = np.linspace(0, 1, 2)
    pts, cells = tet10(grid_points(xs, xs, xs), kuhn_tets(hex_cells(1, 1, 1)))
    pts[-1] += 0.05
    with pytest.raises(ValueError, match="curved"):
        UnstructuredMesh(pts, [("tetra10", cells)])


# ----------------------------------------------------------- domain shapes
def l_shape(n):
    """[0,2]x[0,2]x[0,1] without the quadrant x>1, y>1 (concave), hexahedra."""
    xs = np.linspace(0, 2, 2 * n + 1)
    pts = grid_points(xs, xs, np.linspace(0, 1, n + 1))
    hexes = hex_cells(2 * n, 2 * n, n)
    c = pts[hexes].mean(axis=1)
    return pts, hexes[~((c[:, 0] > 1) & (c[:, 1] > 1))]


@pytest.mark.parametrize("kind", ["tetra", "hexahedron"])
def test_concave_l_domain(kind):
    pts, hexes = l_shape(3)
    cells = kuhn_tets(hexes) if kind == "tetra" else hexes
    used = np.unique(cells)
    f = MeshFlowField(pts, [(kind, cells)], linear(pts))
    notch = np.column_stack(
        [RNG.uniform(1.001, 2, 500), RNG.uniform(1.001, 2, 500), RNG.uniform(0, 1, 500)]
    )
    arm = np.column_stack([RNG.uniform(0, 1, 500), RNG.uniform(0, 2, 500), RNG.uniform(0, 1, 500)])
    assert not f.inside(notch).any()
    assert np.all(f.velocity(notch) == 0)
    assert f.inside(arm).all()
    np.testing.assert_allclose(f.velocity(arm), linear(arm), atol=1e-12)
    # re-triangulating the vertices (Delaunay) fills the notch: the reason it is not used
    assert (Delaunay(pts[used]).find_simplex(notch) >= 0).mean() > 0.3  # the hull covers half of it


@pytest.mark.parametrize("kind", ["tetra", "hexahedron"])
def test_anisotropic_cells(kind):
    """Cells 1e-2 x 1e-4 x 1e-2 (aspect 100:1), and the same field."""
    xs = np.linspace(0, 0.1, 11)
    ys = np.linspace(0, 1e-3, 11)
    pts = grid_points(xs, ys, xs)
    hexes = hex_cells(10, 10, 10)
    cells = kuhn_tets(hexes) if kind == "tetra" else hexes
    f = MeshFlowField(pts, [(kind, cells)], linear(pts))
    q = RNG.uniform(0, 1, (5000, 3)) * [0.1, 1e-3, 0.1]
    assert f.inside(q).all()
    np.testing.assert_allclose(f.velocity(q), linear(q), atol=1e-12)
    above = q.copy()
    above[:, 1] = 1e-3 + 1e-9  # 1e-5 of a cell above the top face
    assert not f.inside(above).any()


def test_multiscale_graded_mesh_levels_and_brute_force():
    """Cell size grading 1e-3 .. 1e-1 along x (ratio 100): several bucket levels,
    the located cell equals the analytic one."""
    xs = np.concatenate([[0.0], np.cumsum(np.geomspace(1e-3, 1e-1, 40))])
    ys = np.linspace(0, 0.05, 6)
    pts = grid_points(xs, ys, ys)
    nx = xs.size - 1
    hexes = hex_cells(nx, 5, 5)
    mesh = UnstructuredMesh(pts, [("hexahedron", hexes)])
    assert mesh.n_levels >= 3
    q = np.column_stack([RNG.uniform(0, xs[-1], 20000), RNG.uniform(0, 0.05, (20000, 2))])
    loc = mesh.locate(q)
    i = np.searchsorted(xs, q[:, 0], side="right") - 1
    j = np.minimum((q[:, 1] / 0.01).astype(int), 4)
    k = np.minimum((q[:, 2] / 0.01).astype(int), 4)
    np.testing.assert_array_equal(loc.cell, i + nx * (j + 5 * k))
    # candidates per point stay small on every level
    qq, _ = mesh.candidates(q)
    assert np.bincount(qq).max() <= 16


# --------------------------------------------------------- cells and data
def test_cell_data_piecewise_constant_and_ties():
    xs = np.linspace(0, 1, 5)  # h = 0.25, exactly representable faces
    pts = grid_points(xs, xs, xs)
    hexes = hex_cells(4, 4, 4)
    vel = RNG.normal(size=(hexes.shape[0], 3))
    f = MeshFlowField(pts, [("hexahedron", hexes)], vel, center="cell")
    centre = pts[hexes].mean(axis=1)
    jitter = RNG.uniform(-0.1, 0.1, centre.shape)
    np.testing.assert_array_equal(f.velocity(centre + jitter), vel)
    # on the face x = 0.25 between cells 0 and 1: deterministic, lowest index
    face = np.array([[0.25, 0.1, 0.1]])
    assert f.locate(face).cell[0] == 0
    np.testing.assert_array_equal(f.velocity(face), vel[:1])
    # a point inside cell 1 by more than tol is in cell 1 (deepest, not lowest index);
    # within tol of the face it is a tie -> cell 0
    assert f.locate(np.array([[0.25 + 1e-9, 0.1, 0.1]])).cell[0] == 1
    assert f.locate(np.array([[0.25 + 1e-12, 0.1, 0.1]])).cell[0] == 0


def test_mixed_blocks_cell_data_order_and_list_input():
    """Hexahedra for x < 1/2, wedges for x > 1/2 (conforming quad faces)."""
    pts, hexes, _ = unit_cube(4)
    c = pts[hexes].mean(axis=1)
    hx, wd = hexes[c[:, 0] < 0.5], wedges(hexes[c[:, 0] > 0.5])
    cells = [("hexahedron", hx), ("wedge", wd)]
    vh = np.tile([1.0, 0, 0], (hx.shape[0], 1))
    vw = np.tile([0.0, 2.0, 0], (wd.shape[0], 1))
    f1 = MeshFlowField(pts, cells, [vh, vw], center="cell")
    f2 = MeshFlowField(pts, cells, np.vstack([vh, vw]), center="cell")
    q = inside_cube(2000)
    v1 = f1.velocity(q)
    np.testing.assert_array_equal(v1, f2.velocity(q))
    left = q[:, 0] < 0.5 - 1e-9
    right = q[:, 0] > 0.5 + 1e-9
    np.testing.assert_array_equal(v1[left], np.tile([1.0, 0, 0], (left.sum(), 1)))
    np.testing.assert_array_equal(v1[right], np.tile([0.0, 2.0, 0], (right.sum(), 1)))
    fp = MeshFlowField(pts, cells, linear(pts))  # point data across the block interface
    np.testing.assert_allclose(fp.velocity(q), linear(q), atol=1e-12)


def test_wall_cells_with_zero_velocity_are_inside():
    pts, hexes, _ = unit_cube(3)
    vel = np.zeros((hexes.shape[0], 3))
    f = MeshFlowField(pts, [("hexahedron", hexes)], vel, center="cell")
    q = inside_cube(100)
    assert f.inside(q).all()
    assert np.all(f.velocity(q) == 0)


def test_degenerate_cell_never_contains():
    pts, hexes, _ = unit_cube(2)
    tets = kuhn_tets(hexes)
    flat = np.array([[0, 1, 2, 3]])  # four coplanar vertices of the z = 0 face
    f = MeshFlowField(pts, [("tetra", np.vstack([flat, tets]))], linear(pts))
    q = inside_cube(500)
    loc = f.locate(q)
    assert loc.inside.all() and np.all(loc.cell > 0)


def test_errors():
    pts, hexes, _ = unit_cube(1)
    with pytest.raises(ValueError, match="polyhedron"):
        UnstructuredMesh(pts, [("polyhedron", hexes[:, :5])])
    with pytest.raises(ValueError, match=r"\(M, 4\)"):
        UnstructuredMesh(pts, [("tetra", hexes)])
    with pytest.raises(ValueError, match="outside"):
        UnstructuredMesh(pts, [("hexahedron", hexes + 100)])
    with pytest.raises(ValueError, match="rows"):
        MeshFlowField(pts, [("hexahedron", hexes)], np.zeros((3, 3)))
    with pytest.raises(ValueError, match="center"):
        MeshFlowField(pts, [("hexahedron", hexes)], np.zeros((8, 3)), center="face")


def test_meshio_like_cell_blocks():
    class Block:
        def __init__(self, type, data):
            self.type, self.data = type, data

    pts, hexes, _ = unit_cube(2)
    f = MeshFlowField(pts, [Block("hexahedron", hexes)], linear(pts))
    q = inside_cube(50)
    np.testing.assert_allclose(f.velocity(q), linear(q), atol=1e-12)


def test_speed_1e5_points_on_1e5_cells():
    n = 26  # 26^3 * 6 = 105456 tetrahedra
    pts, hexes, _ = unit_cube(n, jitter=0.1)
    tets = kuhn_tets(hexes)
    t0 = time.perf_counter()
    f = MeshFlowField(pts, [("tetra", tets)], linear(pts))
    q = np.vstack([inside_cube(90000), RNG.uniform(-0.2, 1.2, (10000, 3))])
    v = f.velocity(q)
    elapsed = time.perf_counter() - t0
    inside = np.all((q >= 0) & (q <= 1), axis=1)
    np.testing.assert_allclose(v[inside], linear(q[inside]), atol=1e-12)
    assert np.all(v[~inside] == 0)
    assert elapsed < 20, f"build + 1e5 queries took {elapsed:.1f} s"


# ------------------------------------------------------------------ time
def _series(n_steps=4):
    pts, hexes, _ = unit_cube(3)
    mesh = UnstructuredMesh(pts, [("tetra", kuhn_tets(hexes))])
    steps = [(1.0 + k) * linear(pts) + k for k in range(n_steps)]
    return mesh, steps


def test_time_interpolation_linear_exact_steps_and_laziness():
    mesh, steps = _series()
    times = [0.0, 0.1, 0.3, 0.6]
    ti = TimeInterpolator(times, lambda k: steps[k], mesh=mesh)
    q = inside_cube(200)
    exact = [MeshFlowField.on_mesh(mesh, s).velocity(q) for s in steps]
    np.testing.assert_allclose(ti.velocity(q, 0.3), exact[2], atol=1e-12)
    assert ti.loads == 1  # an exact step needs only that step
    np.testing.assert_allclose(ti.velocity(q, 0.2), 0.5 * exact[1] + 0.5 * exact[2], atol=1e-12)
    np.testing.assert_allclose(ti.velocity(q, 0.45), 0.5 * exact[2] + 0.5 * exact[3], atol=1e-12)
    np.testing.assert_allclose(ti.velocity(q, 0.6), exact[3], atol=1e-12)
    np.testing.assert_allclose(ti.velocity(q, 0.0), exact[0], atol=1e-12)
    assert ti.loads == 4  # steps 2, 1, 3 and 0: the window keeps at most 2
    assert len(ti._cache) == 2
    assert ti.time_range == (0.0, 0.6)
    with pytest.raises(ValueError, match="outside"):
        ti.velocity(q, 0.61)
    assert ti.inside(q, 0.2).all()


def test_time_interpolation_periodic_wrap():
    mesh, steps = _series(3)
    q = inside_cube(100)
    exact = [MeshFlowField.on_mesh(mesh, s).velocity(q) for s in steps]
    # cycle stored without its end: period 0.3 > t_last - t0 = 0.2, closing interval to step 0
    ti = TimeInterpolator([0.0, 0.1, 0.2], lambda k: steps[k], mesh=mesh, periodic=True, period=0.3)
    assert ti.time_range == (-np.inf, np.inf)
    np.testing.assert_allclose(ti.velocity(q, 0.25), 0.5 * exact[2] + 0.5 * exact[0], atol=1e-12)
    np.testing.assert_allclose(ti.velocity(q, 0.3), exact[0], atol=1e-12)
    np.testing.assert_allclose(ti.velocity(q, 3.15), 0.5 * exact[1] + 0.5 * exact[2], atol=1e-11)
    np.testing.assert_allclose(ti.velocity(q, -0.05), 0.5 * exact[2] + 0.5 * exact[0], atol=1e-11)
    # cycle stored with its end point (last step = state at t0 + period): period = t_last - t0
    ti2 = TimeInterpolator([0.0, 0.1, 0.2], lambda k: steps[k], mesh=mesh, periodic=True)
    assert ti2.period == pytest.approx(0.2)
    np.testing.assert_allclose(ti2.velocity(q, 0.25), 0.5 * exact[0] + 0.5 * exact[1], atol=1e-11)
    assert ti2.bracket(0.2) == (0, 1, 0.0)
    with pytest.raises(ValueError, match="period"):
        TimeInterpolator([0.0, 0.1, 0.2], lambda k: steps[k], periodic=True, period=0.1)


def test_time_interpolation_over_flow_fields_and_single_step():
    mesh, steps = _series(2)
    fields = [
        (0.0, MeshFlowField.on_mesh(mesh, steps[0])),
        (1.0, MeshFlowField.on_mesh(mesh, steps[1])),
    ]
    ti = TimeInterpolator.from_steps(fields)
    ta = TimeInterpolator([0.0, 1.0], lambda k: steps[k], mesh=mesh)
    q = np.vstack([inside_cube(100), [[2.0, 2.0, 2.0]]])
    np.testing.assert_allclose(ti.velocity(q, 0.7), ta.velocity(q, 0.7), atol=1e-12)
    np.testing.assert_array_equal(ti.inside(q, 0.7), ta.inside(q, 0.7))
    assert not ti.inside(q, 0.7)[-1]
    np.testing.assert_array_equal(ti.bounds[1], mesh.bounds[1])
    steady = TimeInterpolator([5.0], lambda k: steps[0], mesh=mesh)
    assert steady.time_range == (-np.inf, np.inf)
    np.testing.assert_allclose(steady.velocity(q, -100.0), fields[0][1].velocity(q))
    with pytest.raises(ValueError, match="increasing"):
        TimeInterpolator([0.0, 0.0], lambda k: steps[0])


# -------------------------------------------------------------- resample
def test_resample_matches_mesh_within_h():
    pts, hexes, _ = unit_cube(8, jitter=0.1)
    tets = kuhn_tets(hexes)

    def field(x):  # Poiseuille-like profile along z
        u = np.zeros_like(x)
        u[:, 2] = 1 - (2 * x[:, 0] - 1) ** 2 * (2 * x[:, 1] - 1) ** 2
        return u

    f = MeshFlowField(pts, [("tetra", tets)], field(pts))
    h = 1 / 40
    g = resample_to_grid(f, h)
    assert isinstance(g, GridFlowField) and g.inside_mask is not None
    assert g.inside_mask.shape == (40, 40, 40) and g.inside_mask.all()
    q = RNG.uniform(0, 1, (5000, 3))
    grad = 4.0 * 1.05  # |du/dx| <= 4 analytically; P1 adds a little on this mesh
    err = np.abs(g.velocity(q) - f.velocity(q)).max()
    assert err <= grad * np.sqrt(3) / 2 * h
    assert err > 0  # nearest voxel, not a copy
    # outside the box: both outside
    out = np.array([[1.05, 0.5, 0.5], [-0.05, 0.5, 0.5]])
    assert not g.inside(out).any() and not f.inside(out).any()


def test_resample_concave_domain_uses_containment_not_velocity():
    pts, hexes = l_shape(2)
    vel = np.zeros((hexes.shape[0], 3))  # all zero: the PROTEUS rule would drop every cell
    c = pts[hexes].mean(axis=1)
    vel[c[:, 0] < 0.5, 0] = 1.0
    f = MeshFlowField(pts, [("hexahedron", hexes)], vel, center="cell")
    g = resample_to_grid(f, 0.125)
    q = np.column_stack([RNG.uniform(0, 2, (4000, 2)), RNG.uniform(0, 1, 4000)])
    far = np.minimum(np.abs(q[:, :2] - 1).min(axis=1), np.abs(q[:, 0] - 0.5)) > 0.125
    np.testing.assert_array_equal(g.inside(q[far]), f.inside(q[far]))
    np.testing.assert_array_equal(g.velocity(q[far]), f.velocity(q[far]))
    notch = (q[:, 0] > 1.13) & (q[:, 1] > 1.13)
    assert notch.any() and not g.inside(q[notch]).any()
    zero_inside = far & f.inside(q) & (q[:, 0] > 0.65)
    assert g.inside(q[zero_inside]).all()  # zero velocity, still inside
    # without the mask the vessel nodes with zero velocity would still be cells here,
    # but a vessel built by the PROTEUS rule drops them: the mask is what keeps them
    assert g.inside_mask.sum() == g.grid.cell_index.size


def pipe_as_hex_mesh(pipe):
    """The synthetic pipe's cubic cells as a hexahedral mesh with cell velocities."""
    h = float(pipe.vessel.cellsize[0])
    corners = pipe.points[pipe.cells[:, 0]][:, None, :] + h * _HEX_CORNERS.astype(float)[None]
    uniq, inv = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
    return MeshFlowField(uniq, [("hexahedron", inv.reshape(-1, 8))], pipe.velocity, center="cell")


def test_mesh_and_resample_agree_with_grid_flow_field_on_synthetic_pipe():
    pipe = synthetic_pipe(n_along=12, n_across=6, cell=2.0**-12, v_max=0.5)
    grid_field = GridFlowField(pipe.vessel, pipe.grid)
    mesh_field = pipe_as_hex_mesh(pipe)
    h = float(pipe.vessel.cellsize[0])
    lo, hi = grid_field.bounds
    q = RNG.uniform(lo - h, hi + h, (20000, 3))
    frac = (q - lo) / h - np.floor((q - lo) / h)
    away = np.all((frac > 1e-6) & (frac < 1 - 1e-6), axis=1)  # not on a voxel face
    q = q[away]
    np.testing.assert_array_equal(mesh_field.inside(q), grid_field.inside(q))
    np.testing.assert_array_equal(mesh_field.velocity(q), grid_field.velocity(q))
    resampled = resample_to_grid(mesh_field, h, bounds=(lo, hi))
    np.testing.assert_allclose(resampled.grid.X, pipe.grid.X, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(resampled.inside(q), grid_field.inside(q))
    np.testing.assert_array_equal(resampled.velocity(q), grid_field.velocity(q))
    assert resampled.inside(q).mean() > 0.3


def test_grid_flow_field_mask_validation_and_default():
    pipe = synthetic_pipe(n_along=4, n_across=4, cell=1e-4)
    with pytest.raises(ValueError, match="inside_mask"):
        GridFlowField(pipe.vessel, pipe.grid, inside_mask=np.ones((2, 2, 2), bool))
    g = GridFlowField(pipe.vessel, pipe.grid)
    full = GridFlowField(pipe.vessel, pipe.grid, inside_mask=np.ones(pipe.grid.shape, bool))
    q = RNG.uniform(*g.bounds, (2000, 3))
    # a full mask makes every node inside, with zero velocity where there is no cell
    assert full.inside(q).all()
    np.testing.assert_array_equal(full.velocity(q), g.velocity(q))
    assert g.inside_mask is None and not g.inside(q).all()


# ------------------------------------------------------- review regressions
def test_tie_on_oblique_shared_faces_goes_to_lowest_index():
    pts, hexes, _ = unit_cube(3, jitter=0.1, rotate=True)
    tets = kuhn_tets(hexes)
    mesh = UnstructuredMesh(pts, [("tetra", tets)])
    x = pts[tets]
    w = RNG.dirichlet(np.ones(3), size=tets.shape[0])
    face = np.einsum("nk,nkd->nd", w, x[:, 1:])  # on the face opposite vertex 0
    q, c = mesh.candidates(face)
    _, score = mesh._reference(face[q], c)
    ok = score >= -mesh.tol
    lowest = np.full(face.shape[0], np.iinfo(np.int64).max)
    np.minimum.at(lowest, q[ok], c[ok])
    np.testing.assert_array_equal(mesh.locate(face).cell, lowest)


def test_nominal_period_with_rounding():
    mesh, steps = _series(4)
    ti = TimeInterpolator(
        [0.1, 0.2, 0.3, 0.4], lambda k: steps[k], mesh=mesh, periodic=True, period=0.3
    )
    assert ti.period == ti.times[-1] - ti.times[0]
    assert ti._knots.size == 4  # no ~1e-17 closing interval
    assert ti.bracket(0.4) == (0, 1, 0.0)


def test_resample_accepts_array_bounds():
    pts, hexes, _ = unit_cube(2)
    f = MeshFlowField(pts, [("hexahedron", hexes)], linear(pts))
    g = resample_to_grid(f, 0.25, bounds=np.array([[0.0, 0, 0], [1, 1, 1]]))
    assert g.inside_mask.shape == (4, 4, 4)


def test_nan_at_unused_vertex_does_not_leak_into_other_blocks():
    pts, hexes, _ = unit_cube(2)
    c = pts[hexes].mean(axis=1)
    hx, tt = hexes[c[:, 0] < 0.5], kuhn_tets(hexes[c[:, 0] > 0.5])
    vel = linear(pts)
    vel[0] = np.nan  # vertex 0 belongs to hexahedra only
    f = MeshFlowField(pts, [("hexahedron", hx), ("tetra", tt)], vel)
    q = np.column_stack([RNG.uniform(0.6, 1, 200), RNG.uniform(0, 1, (200, 2))])
    np.testing.assert_allclose(f.velocity(q), linear(q), atol=1e-12)


def test_non_finite_vertices():
    pts, hexes, _ = unit_cube(2)
    bad = pts.copy()
    bad[hexes[0, 0]] = np.nan
    with pytest.raises(ValueError, match="finite"):
        UnstructuredMesh(bad, [("hexahedron", hexes)])
    extra = np.vstack([pts, [[np.nan, 0, 0], [1e30, 0, 0]]])  # unused vertices are ignored
    f = MeshFlowField(extra, [("hexahedron", hexes)], linear(extra))
    q = inside_cube(100)
    np.testing.assert_allclose(f.velocity(q), linear(q), atol=1e-12)


def test_distorted_hexes_locate_without_warnings():
    pts, hexes, _ = unit_cube(6, jitter=0.2)
    f = MeshFlowField(pts, [("hexahedron", hexes)], linear(pts))
    q = np.vstack([inside_cube(5000), RNG.uniform(-0.1, 1.1, (2000, 3))])
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        v = f.velocity(q)
    inside = np.all((q >= 0) & (q <= 1), axis=1)
    np.testing.assert_allclose(v[inside], linear(q[inside]), atol=1e-12)
    assert np.all(v[~inside] == 0)


def test_locate_splits_batches_by_pair_count(monkeypatch):
    pts, hexes, _ = unit_cube(5, jitter=0.1)
    f = MeshFlowField(pts, [("tetra", kuhn_tets(hexes))], linear(pts))
    q = inside_cube(3000)
    ref = f.locate(q).cell
    monkeypatch.setattr(mesh_module, "_MAX_QUERY_PAIRS", 50)
    np.testing.assert_array_equal(f.mesh.locate(q, chunk=1000).cell, ref)


def test_locate_cache_returns_same_result_for_small_batches():
    pts, hexes, _ = unit_cube(3)
    f = MeshFlowField(pts, [("hexahedron", hexes)], linear(pts))
    p = np.array([[0.3, 0.4, 0.5]])
    a = f.locate(p)
    assert f.locate(p.copy()) is a
    assert f.locate(np.array([[0.31, 0.4, 0.5]])) is not a


def test_pyramids_of_a_cube():
    """Six pyramids (a face + the centre each) fill the cube; linear data are exact."""
    pts = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        dtype=float,
    )
    pts = np.vstack([pts, [[0.5, 0.5, 0.5]]])
    faces = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    # VTK order: base counter-clockwise seen from the apex
    pyr = np.array([[*f[::-1], 8] for f in faces])
    mesh = UnstructuredMesh(pts, [("pyramid", pyr)])
    q = np.random.default_rng(3).random((2000, 3)) * 0.98 + 0.01
    loc = mesh.locate(q)
    assert loc.inside.all()
    f = MeshFlowField.on_mesh(mesh, linear(pts))
    np.testing.assert_allclose(f.velocity(q), linear(q), atol=1e-12)
    assert not mesh.inside(np.array([[1.2, 0.5, 0.5], [0.5, 0.5, -0.1]])).any()
