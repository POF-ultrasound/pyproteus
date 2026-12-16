"""General-flow trajectory engine (D-33..D-38): boundary, seeding, time, motion, validation.

Analytic references: Poiseuille and Womersley pipe flow on hexahedral and
tetrahedral meshes generated here (``flow_cases``).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy import integrate, stats

from pyproteus.flow.boundary import INLET, OUTLET, WALL, Plane, build_boundary
from pyproteus.flow.mesh import UnstructuredMesh
from pyproteus.flow.model import MeshSeriesField, load_flow
from pyproteus.flow.placement import Placement, rotation_matrix
from pyproteus.flow.seeding import InletInjector, bubble_count, mesh_volume, uniform_in_volume
from pyproteus.flow.trajectories import Reentry, generate_trajectories
from pyproteus.numerics import matlab_round
from tests.unit.flow_cases import (
    pipe_mesh,
    poiseuille,
    source_from_arrays,
    womersley_axial,
)

R, L, U = 1e-3, 4e-3, 0.01
DIST = ([0.25, 0.5, 0.25], [1e-6, 2e-6, 3e-6])
KINDS = ["hexahedron", "tetra"]


def pipe_model(kind="hexahedron", n=8, nz=8, pressure=True, **kw):
    pts, cells = pipe_mesh(R, L, n, nz, kind)
    step = {"velocity": poiseuille(pts, R, U)}
    if pressure:
        step["p"] = 1000.0 - 1e4 * pts[:, 2]
    return load_flow(source_from_arrays(pts, cells, [0.0], [step]), **kw)


# ------------------------------------------------------------------ boundary


@pytest.mark.parametrize("kind", KINDS)
def test_pipe_inlet_outlet_detected(kind):
    m = pipe_model(kind)
    s = {d["role"]: d for d in m.boundary.summary()}
    assert sorted(s) == ["inlet", "outlet", "wall"]
    b = m.boundary
    assert np.allclose(b.centroids[b.role == INLET, 2], 0.0)
    assert np.allclose(b.centroids[b.role == OUTLET, 2], L)
    # outward normals: -z at the inlet, +z at the outlet, radial on the wall
    assert np.allclose(b.normals[b.role == INLET], [0, 0, -1])
    w = b.role == WALL
    radial = b.centroids[w, :2] / np.linalg.norm(b.centroids[w, :2], axis=1, keepdims=True)
    assert np.all(np.einsum("ij,ij->i", b.normals[w, :2], radial) > 0.9)
    # fluxes balance; close to the analytic Q = U pi R^2 / 2 (polygonal section)
    q = U * np.pi * R**2 / 2
    assert s["inlet"]["flux"] == pytest.approx(-s["outlet"]["flux"], rel=1e-9)
    assert s["outlet"]["flux"] == pytest.approx(q, rel=0.06)
    # divergence theorem: sum(x . n dA) = 3 V
    vol = np.sum(np.einsum("ij,ij->i", b.centroids, b.normals) * b.areas) / 3
    assert vol == pytest.approx(mesh_volume(m.mesh), rel=1e-9)


def test_boundary_tags_overrides_and_planes():
    pts, cells = pipe_mesh(R, L, 4, 4)
    mesh = UnstructuredMesh(pts, cells)
    # no velocity, no tags: all wall (with a warning that there is no inlet)
    with pytest.warns(UserWarning, match="no inlet"):
        b = build_boundary(mesh)
    assert set(b.patch_roles) == {"wall"}
    # planes carve inlet/outlet patches
    b = build_boundary(
        mesh, inlets=[Plane([0, 0, 0], [0, 0, 1])], outlets=[Plane([0, 0, L], [0, 0, 1])]
    )
    assert np.allclose(b.centroids[b.role == INLET, 2], 0)
    assert np.allclose(b.centroids[b.role == OUTLET, 2], L)
    # tagged faces: names give the role, unknown names get it from the flux
    bf = b.triangles[b.role == INLET]
    tags = {
        "in_cap": [("triangle", bf)],
        "wall_side": [("triangle", b.triangles[b.role == WALL])],
        "cap2": [("triangle", b.triangles[b.role == OUTLET])],
    }

    def un(c, n):
        return np.where(c[:, 2] > L - 1e-9, 1.0, np.where(c[:, 2] < 1e-9, -1.0, 0.0))

    b2 = build_boundary(mesh, patches=tags, patch_roles={"in_cap": "inlet"}, normal_velocity=un)
    roles = dict(zip(b2.patch_names, b2.patch_roles, strict=True))
    assert roles == {"in_cap": "inlet", "wall_side": "wall", "cap2": "outlet"}
    with pytest.raises(KeyError):
        build_boundary(mesh, patches=tags, outlets=["nope"], normal_velocity=un)


def test_closest_point_exact():
    m = pipe_model(n=4, nz=4)
    rng = np.random.default_rng(0)
    q = rng.normal(size=(200, 3)) * 2e-3 + [0, 0, L / 2]
    _, cp, d = m.boundary.closest(q)
    x = m.boundary.points[m.boundary.triangles]
    from pyproteus.flow.boundary import _closest_on_triangles

    brute = np.array(
        [
            np.linalg.norm(
                _closest_on_triangles(np.repeat(p[None], len(x), 0), x) - p, axis=1
            ).min()
            for p in q
        ]
    )
    np.testing.assert_allclose(d, brute, rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(np.linalg.norm(cp - q, axis=1), d, rtol=1e-12)


def test_vessel_mask_from_mesh():
    m = pipe_model(n=8, nz=4)
    g = np.linspace(-1.2e-3, 1.2e-3, 25) + 1.3e-5  # VOXELISE rays through mesh edges miss
    z = np.linspace(-0.45e-3, 4.55e-3, 11)  # no grid plane on a cap
    vox = m.vessel_mask(g, g, z)
    loc = m.vessel_mask(g, g, z, method="locate")
    assert vox.shape == (25, 25, 11)
    assert np.mean(vox == loc) > 0.995
    X, Y, Z = np.meshgrid(g, g, z, indexing="ij")
    clearly_in = (np.hypot(X, Y) < 0.9 * R) & (Z > 0.1e-3) & (Z < L - 0.1e-3)
    clearly_out = (np.hypot(X, Y) > 1.05 * R) | (Z < -0.1e-3) | (Z > L + 0.1e-3)
    assert vox[clearly_in].all() and not vox[clearly_out].any()


# ------------------------------------------------------------------ placement


def test_placement_matches_stl_placement():
    from pyproteus.geometry import place_vessel_mesh

    geom = {
        "STLunit": 1e-3,
        "BoundingBox": {"Center": [1e-3, 0, 2e-3]},
        "Rotation": rotation_matrix([10, 20, 30]),
        "Center": [0, 0, 0.02],
    }
    pl = Placement.from_geometry(geom)
    x = np.random.default_rng(1).random((5, 3))
    facets = np.repeat(x[:, :, None], 3, axis=2)  # (n, xyz, vertex)
    np.testing.assert_allclose(pl.apply_points(x), place_vessel_mesh(facets, geom)[:, :, 0])
    np.testing.assert_allclose(pl.inverse_points(pl.apply_points(x)), x, atol=1e-15)
    v = pl.apply_vectors(np.array([[1.0, 0, 0]]))
    assert np.linalg.norm(v) == pytest.approx(1e-3)  # mm/s -> m/s by default
    pl2 = Placement.from_settings(
        {"LengthScale": 0.01, "PressureScale": 0.1, "Origin": "bbox_center"}
    )
    assert pl2.vscale == 0.01 and pl2.apply_pressure(10.0) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        Placement(rotation=np.diag([1.0, 1.0, -1.0]))


def test_placed_model_rotated_pipe():
    """A pipe along z placed along x: velocities rotate with it, mm units scale."""
    pts, cells = pipe_mesh(R, L, 4, 4)
    src = source_from_arrays(pts * 1e3, cells, [0.0], [{"velocity": poiseuille(pts, R, U) * 1e3}])
    pl = {"length_scale": 1e-3, "rotation": [0, 90, 0], "center": [0.01, 0, 0]}
    m = load_flow(src, placement=pl)
    c = np.array([[0.01 + 1e-3, 0, 0]])  # half way along the placed pipe axis (x)
    np.testing.assert_allclose(m.field.velocity(c), [[U, 0, 0]], atol=1e-12)


# ------------------------------------------------------------------ seeding


@pytest.mark.parametrize("kind", KINDS)
def test_uniform_in_volume(kind):
    m = pipe_model(kind, n=8, nz=4)
    x = uniform_in_volume(m.mesh, 20000, rng=2)
    assert m.mesh.inside(x).all()
    # z uniform; area fraction of the polygonal section ~ (r/R)^2
    assert stats.kstest(x[:, 2] / L, "uniform").pvalue > 1e-3
    r = np.hypot(x[:, 0], x[:, 1]) / R
    assert stats.kstest(r, lambda s: np.clip(s, 0, 1) ** 2).statistic < 0.02
    assert bubble_count(m.mesh, concentration=1e12) == int(matlab_round(1e12 * mesh_volume(m.mesh)))


@pytest.mark.parametrize("kind", KINDS)
def test_inlet_injection_flux_weighted(kind):
    m = pipe_model(kind, n=16, nz=2)
    inj = InletInjector(m.boundary, m.field.velocity)
    x = inj.draw(30000, 0.0, rng=3)
    assert m.mesh.inside(x).all() and np.all(x[:, 2] < 1e-6)
    r = np.hypot(x[:, 0], x[:, 1]) / R
    # flux CDF of Poiseuille: 2 s^2 - s^4 (piecewise-constant flux per triangle)
    d = stats.kstest(r, lambda s: 2 * np.clip(s, 0, 1) ** 2 - np.clip(s, 0, 1) ** 4).statistic
    assert d < 0.03


# ------------------------------------------------------------------ motion


@pytest.mark.parametrize("kind", KINDS)
def test_poiseuille_trajectories(kind):
    m = pipe_model(kind, n=8, nz=8)
    fr = 200.0
    gt = generate_trajectories(
        m, n_bubbles=300, n_frames=40, frame_rate=fr, size_distribution=DIST, rng=4
    )
    pos = gt.positions[0]
    assert pos.shape == (40, 300, 3) and np.isfinite(pos).all()
    assert m.mesh.inside(pos.reshape(-1, 3)).all()
    same = gt.stream_numbers[0, 1:] == gt.stream_numbers[0, :-1]
    assert (~same).any() and np.all(np.diff(gt.stream_numbers[0], axis=0) >= 0)
    # bubbles that did not re-enter: straight lines at the local Poiseuille speed
    r = np.hypot(pos[..., 0], pos[..., 1])
    dr = np.abs(r[1:] - r[:-1])[same]
    dz = (pos[1:, :, 2] - pos[:-1, :, 2])[same]
    u_mesh = m.field.velocity(pos[:-1][same])[:, 2]
    assert dr.max() < 1e-9
    np.testing.assert_allclose(dz, u_mesh / fr, rtol=1e-6, atol=1e-6 * U / fr)
    # the interpolated field is close to the analytic one
    np.testing.assert_allclose(u_mesh, U * (1 - (r[:-1][same] / R) ** 2), atol=0.06 * U)
    # radii: new radius only on re-entry
    rad = gt.radii[0]
    assert np.all(rad[1:][same] == rad[:-1][same])
    assert rad.min() >= DIST[1][0] and rad.max() <= DIST[1][-1]  # inverse-cdf interpolation
    # velocities and pressure at the bubbles
    np.testing.assert_allclose(gt.velocities[0, 3], m.field.velocity(pos[3]))
    np.testing.assert_allclose(gt.extra["pressure"][0], 1000.0 - 1e4 * pos[..., 2], atol=1e-9)
    assert gt.settings["stats"]["reentries"] == int(np.sum(gt.stream_numbers[0, -1] - 1))


def test_pulses_and_frames_layout():
    m = pipe_model(n=4, nz=4)
    gt = generate_trajectories(
        m,
        n_bubbles=10,
        n_pulses=3,
        n_frames=4,
        frame_rate=100,
        time_between_pulses=1e-4,
        size_distribution=DIST,
        rng=5,
    )
    assert gt.positions.shape == (3, 4, 10, 3)
    np.testing.assert_allclose(gt.acquisition_times[2, 1], 0.01 + 2e-4)
    np.testing.assert_allclose(gt.extra["cfd_time"][2, 1], gt.acquisition_times[2, 1])
    dz = gt.positions[1, 0, :, 2] - gt.positions[0, 0, :, 2]
    ok = gt.stream_numbers[1, 0] == gt.stream_numbers[0, 0]
    np.testing.assert_allclose(dz[ok], gt.velocities[0, 0, ok, 2] * 1e-4, rtol=1e-6)


def test_wall_slide():
    """A field pushing outwards: bubbles reach the wall, slide, stay inside, keep moving."""
    pts, cells = pipe_mesh(R, L, 6, 4)
    u = np.column_stack([pts[:, 0] / R * 2e-3, pts[:, 1] / R * 2e-3, np.full(len(pts), 2e-3)])
    m = load_flow(
        source_from_arrays(pts, cells, [0.0], [{"velocity": u}]),
        inlets=[Plane([0, 0, 0], [0, 0, 1])],
        outlets=[Plane([0, 0, L], [0, 0, 1])],
    )
    gt = generate_trajectories(
        m, n_bubbles=100, n_frames=20, frame_rate=100, size_distribution=DIST, rng=6
    )
    p = gt.positions[0]
    assert m.mesh.inside(p.reshape(-1, 3)).all()
    assert gt.settings["stats"]["wall_contacts"] > 0
    assert gt.extra["wall_contacts"].sum() == gt.settings["stats"]["wall_contacts"]
    r = np.hypot(p[-1, :, 0], p[-1, :, 1])
    assert np.median(r) > 0.95 * R  # pushed to the wall ...
    same = gt.stream_numbers[0, -1] == gt.stream_numbers[0, -2]
    dz = p[-1, same, 2] - p[-2, same, 2]
    assert np.all(dz > 0.5 * 2e-3 / 100)  # ... and still sliding along it
    # PROTEUS-like: a wall contact restarts the bubble
    gt2 = generate_trajectories(
        m, n_bubbles=100, n_frames=20, frame_rate=100, size_distribution=DIST, rng=6, wall="reenter"
    )
    assert gt2.settings["stats"]["wall_contacts"] == 0
    assert gt2.settings["stats"]["reentries"] > gt.settings["stats"]["reentries"]


def test_bolus_and_warmup():
    m = pipe_model(n=6, nz=8)
    gt = generate_trajectories(
        m,
        n_bubbles=200,
        n_frames=2,
        frame_rate=100,
        warmup=0.05,
        initial="inlet",
        size_distribution=DIST,
        rng=7,
    )
    z = gt.positions[0, 0, :, 2]
    # bolus front after 50 ms: z = u(r) * 0.05 <= U * 0.05 = 0.5 mm
    assert z.max() <= U * 0.05 * 1.01 and z.max() > 0.3 * U * 0.05
    assert np.all(gt.stream_numbers == 1)


def test_reentry_delay_reserved():
    with pytest.raises(NotImplementedError):
        Reentry(delay=lambda rng, n: np.zeros(n))


# ------------------------------------------------------------------ time


def womersley_model(kind, nsteps, interpolation="linear", periodic=True, closed=False, period=None):
    pts, cells = pipe_mesh(R, L, 8, 4, kind)
    T = 0.1
    omega, alpha, a0, a1 = 2 * np.pi / T, 4.0, 0.01, 0.008
    n = nsteps + (1 if closed else 0)
    times = np.arange(n) * T / nsteps
    r = np.hypot(pts[:, 0], pts[:, 1])
    steps = []
    for t in times:
        u = np.zeros_like(pts)
        u[:, 2] = womersley_axial(r, t, R, alpha, omega, a0, a1)
        steps.append({"velocity": u})
    m = load_flow(
        source_from_arrays(pts, cells, times, steps),
        periodic=periodic,
        period=period,
        time_interpolation=interpolation,
    )
    return m, (T, omega, alpha, a0, a1)


@pytest.mark.parametrize("kind", KINDS)
def test_womersley_pathlines(kind):
    """Axial displacement over half a cycle vs the time integral of the analytic profile
    (interpolated at mesh nodes: compare with the mesh field's own time integral too)."""
    errs = {}
    for interp in ("linear", "cubic"):
        m, (T, omega, alpha, a0, a1) = womersley_model(kind, 16, interp)
        assert m.field.periodic and m.field.period == pytest.approx(T)
        n_frames = 11
        fr = 1 / (0.05 / (n_frames - 1))
        gt = generate_trajectories(
            m,
            n_bubbles=200,
            n_frames=n_frames,
            frame_rate=fr,
            size_distribution=DIST,
            rng=8,
            time_offset=0.013,
        )
        keep = np.all(gt.stream_numbers[0] == gt.stream_numbers[0, 0], axis=0)
        p = gt.positions[0][:, keep]
        r = np.hypot(p[0, :, 0], p[0, :, 1])
        assert np.abs(np.hypot(p[-1, :, 0], p[-1, :, 1]) - r).max() < 1e-9
        dz = p[-1, :, 2] - p[0, :, 2]
        # same mesh-space profile, exact in time (mesh interpolation of the node values
        # is linear in r: integrate the analytic node values with the bubble's weights)
        loc = m.mesh.locate(p[0])
        node_r = np.hypot(m.mesh.points[:, 0], m.mesh.points[:, 1])

        def u_exact(t, loc=loc, node_r=node_r, alpha=alpha, omega=omega, a0=a0, a1=a1):
            un = womersley_axial(node_r, t, R, alpha, omega, a0, a1)
            return np.einsum("nk,nk->n", loc.weights, un[loc.nodes])

        ref = integrate.quad_vec(u_exact, 0.013, 0.063, epsabs=1e-14)[0]
        errs[interp] = np.abs(dz - ref).max() / np.abs(ref).max()
    assert errs["linear"] < 2e-2  # 16 steps per period: time-interpolation error
    assert errs["cubic"] < 1e-3


def test_periodic_detection_and_series_limits():
    m_open, _ = womersley_model("hexahedron", 16, closed=False)
    m_closed, (T, *_) = womersley_model("hexahedron", 16, closed=True)
    assert m_open.field.period == pytest.approx(T)  # stored without the end point
    assert m_closed.field.period == pytest.approx(T)  # end point stored
    x = np.array([[0, 0, L / 2]])
    np.testing.assert_allclose(m_open.field.velocity(x, 0.3 * T), m_open.field.velocity(x, 1.3 * T))
    np.testing.assert_allclose(
        m_open.field.velocity(x, 0.95 * T), m_closed.field.velocity(x, 0.95 * T), rtol=0.05
    )
    # non-periodic: the series is played once; a run beyond it raises
    m_np, _ = womersley_model("hexahedron", 8, periodic=False, closed=True)
    with pytest.raises(ValueError, match="series covers"):
        generate_trajectories(
            m_np, n_bubbles=5, n_frames=30, frame_rate=100, size_distribution=DIST
        )
    with pytest.raises(ValueError, match="outside the flow series"):
        m_np.field.velocity(x, 2 * T)
    with pytest.warns(UserWarning, match="coarse in time"):  # 8 steps per cycle
        gt = generate_trajectories(
            m_np,
            n_bubbles=5,
            n_frames=5,
            frame_rate=100,
            warmup=0.02,
            random_phase=True,
            size_distribution=DIST,
            rng=1,
        )
    ct = gt.extra["cfd_time"][0]
    assert ct.min() >= 0.02 - 1e-12 and ct.max() <= T + 1e-12
    assert np.ptp(ct[0]) > 0  # bubbles have different phases


def test_mesh_series_field_matches_time_interpolator():
    from pyproteus.flow.timefield import TimeInterpolator

    m, _ = womersley_model("tetra", 8, period=0.1)  # 8 steps: detection unsure
    f = m.field
    ti = TimeInterpolator(
        f.times, lambda k: f.step(k)[0], mesh=f.mesh, periodic=True, period=f.period
    )
    x = uniform_in_volume(f.mesh, 50, rng=0)
    for t in (0.0, 0.031, 0.0999, 0.17):
        np.testing.assert_allclose(f.velocity(x, t), ti.velocity(x, t), rtol=1e-12, atol=1e-15)
    t = np.linspace(0, 0.2, 50)  # one time per point
    want = np.array([ti.velocity(x[i : i + 1], t[i])[0] for i in range(50)])
    np.testing.assert_allclose(f.velocity(x, t), want, rtol=1e-12, atol=1e-15)


def test_cell_data_series_and_steady_errors():
    pts, cells = pipe_mesh(R, L, 4, 4)
    mesh = UnstructuredMesh(pts, cells)
    uc = np.tile([0, 0, 1e-3], (mesh.n_cells, 1))
    f = MeshSeriesField(mesh, [0.0, 1.0], lambda k: (uc * (k + 1), None), center="cell")
    np.testing.assert_allclose(f.velocity(np.array([[0, 0, 1e-3]]), 0.5), [[0, 0, 1.5e-3]])
    assert f.pressure(np.zeros((1, 3))) is None
    with pytest.raises(ValueError):
        MeshSeriesField(mesh, [0.0, 0.0], lambda k: (uc, None), center="cell")


def test_ground_truth_round_trip(tmp_path):
    import pyproteus.io.groundtruth as gtio

    m = pipe_model(n=4, nz=4)
    gt = generate_trajectories(
        m, n_bubbles=10, n_pulses=2, n_frames=3, frame_rate=100, time_between_pulses=1e-4,
        size_distribution=DIST, rng=1, output=tmp_path / "gt.h5",
    )  # fmt: skip
    assert isinstance(gt, gtio.GroundTruth)
    back = gtio.read_ground_truth(tmp_path / "gt.h5")
    np.testing.assert_array_equal(back.positions, gt.positions)
    np.testing.assert_array_equal(back.extra["pressure"], gt.extra["pressure"])
    assert back.seeds == {"generator": "numpy", "seed": 1}


def _box_hexes(n, h):
    """Structured hex box [0, n h]^3 (VTK node order)."""
    g = np.arange(n + 1) * h
    pts = np.array([[x, y, z] for z in g for y in g for x in g])

    def nid(i, j, k):
        return i + (n + 1) * (j + (n + 1) * k)

    hexes = [
        [nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
         nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]
        for k in range(n) for j in range(n) for i in range(n)
    ]  # fmt: skip
    return pts, [("hexahedron", np.array(hexes))]


def test_port_in_flat_wall_is_not_swallowed():
    """An inflow port in the middle of a flat floor: the rest of the floor stays wall."""
    h, n = 1e-4, 8
    pts, cells = _box_hexes(n, h)
    c = n * h / 2
    port = (np.abs(pts[:, 0] - c) < 2.01 * h) & (np.abs(pts[:, 1] - c) < 2.01 * h)
    u = np.zeros_like(pts)
    u[:, 2] = np.where((pts[:, 2] > 0) | port, 1e-3, 0.0)  # floor nodes outside the port at rest
    for kind in ("hexahedron", "tetra"):
        cl = cells
        if kind == "tetra":
            from tests.unit.flow_cases import HEX_TETS

            cl = [("tetra", cells[0][1][:, HEX_TETS].reshape(-1, 4))]
        m = load_flow(source_from_arrays(pts, cl, [0.0], [{"velocity": u}]))
        b = m.boundary
        inlet = b.role == INLET
        assert np.allclose(b.centroids[inlet, 2], 0)
        # open triangles touch the port nodes (port 4h x 4h, plus at most one ring of h)
        assert 16 * h * h <= b.areas[inlet].sum() <= 36 * h * h + 1e-15
        floor = np.isclose(b.centroids[:, 2], 0)
        assert np.sum(floor & (b.role == WALL)) > 0


def test_reversed_inflow_does_not_cascade():
    """Inflow reversal: bubbles re-entering into an outflowing inlet are held, not looped."""
    pts, cells = pipe_mesh(R, L, 4, 4)
    base = poiseuille(pts, R, U)
    steps = [{"velocity": base * f} for f in (1.0, 0.6, -1.0, -1.0)]
    m = load_flow(source_from_arrays(pts, cells, [0.0, 0.1, 0.2, 0.3], steps))
    with pytest.warns(UserWarning):
        gt = generate_trajectories(
            m, n_bubbles=20, n_frames=30, frame_rate=100, size_distribution=DIST, rng=9
        )
    st = gt.settings["stats"]
    assert st["reentries"] <= 20 * 29 * 11
    assert st["frozen"] > 0
    assert m.mesh.inside(gt.positions.reshape(-1, 3)).all()


def test_period_detection_tolerates_imperfect_cycles():
    """A converged cycle whose end differs from its start by 2 % (mid-slope) is closed."""
    pts, cells = pipe_mesh(R, L, 2, 2)
    T, n = 0.1, 9
    times = np.arange(n) * T / (n - 1)
    amp = 1 + 0.5 * np.sin(2 * np.pi * times / T)  # mid-slope at the cycle start
    amp[-1] *= 1.02
    steps = [{"velocity": poiseuille(pts, R, U) * a} for a in amp]
    m = load_flow(source_from_arrays(pts, cells, times, steps), periodic=True)
    assert m.field.period == pytest.approx(T)


@pytest.mark.parametrize("closed", [False, True])
def test_period_detection_cycle_starting_in_a_flat_phase(closed):
    """B-332: a coarse cardiac-like cycle (systolic peak, slow diastolic decay) starting
    in late diastole. Stored without its end point the closing change is a small but
    normal step; the former quadratic-extrapolation rule took it for a repeated end
    point without a warning (extrapolation error 2.2x the closing change)."""
    pts, cells = pipe_mesh(R, L, 2, 2)
    T, n = 0.6, 20
    times = np.arange(n + int(closed)) * T / n

    def amp(t):
        ph = (t / T) % 1.0
        # systolic peak, diastolic ripple (as the VMR 0140 coronary inflow)
        return 0.25 + 2.0 * np.exp(-(((ph - 0.25) / 0.08) ** 2)) + 0.02 * np.cos(8 * np.pi * ph)

    steps = [{"velocity": poiseuille(pts, R, U) * amp(t)} for t in times]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        m = load_flow(source_from_arrays(pts, cells, times, steps), periodic=True)
    assert m.field.period == pytest.approx(T)


def _amp_field(amps, dt, **kw):
    """MeshSeriesField of a Poiseuille profile scaled by ``amps`` (one per step)."""
    pts, cells = pipe_mesh(R, L, 2, 2)
    base = poiseuille(pts, R, U)
    times = np.arange(len(amps)) * dt
    return MeshSeriesField(
        UnstructuredMesh(pts, cells), times, lambda k: (base * amps[k], None), **kw
    )


def _detect(amps, dt):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        f = _amp_field(amps, dt, periodic=True)
    unsure = [x for x in w if "cannot tell" in str(x.message)]
    return f.period, bool(unsure)


@pytest.mark.parametrize("shift", [0.9, 1.0, 1.1])
def test_period_detection_extremum_at_the_seam(shift):
    """An open series whose peak falls between the last and first steps: they are
    (nearly) equal, so the first test says closed; the extrapolation says open, wins,
    and the result is flagged."""
    n = 20
    amps = 1 + 0.5 * np.cos(2 * np.pi * (np.arange(n) + shift - 0.5) / n)
    period, unsure = _detect(amps, 1 / n)
    assert period == pytest.approx(1.0)
    assert unsure


@pytest.mark.parametrize("eps", [0.002, 0.02])
def test_period_detection_flat_start_with_perturbed_end_warns(eps):
    """A closed cycle at rest at both ends whose end point is off by a little: the
    closing change equals the last step change and dwarfs the first; cannot tell."""
    ph = np.arange(21) / 20
    amps = 0.25 + 2 * np.exp(-(((ph - 0.5) / 0.08) ** 2))
    amps[-1] += eps
    assert _detect(amps, 0.05)[1]


def test_period_detection_two_steps_warns():
    assert _detect(np.array([1.0, 2.0]), 0.5) == (pytest.approx(1.0), True)
    assert _detect(np.array([1.0, 1.0]), 0.5) == (pytest.approx(0.5), False)


@pytest.mark.parametrize("n", [5, 8, 12, 20, 40])
def test_period_detection_never_silently_wrong_on_a_sine(n):
    """Open and closed cycles of a sine at 12 phases: right, or flagged."""
    wrong = []
    for ph0 in np.arange(12) / 12:
        for closed in (False, True):
            amps = 1 + 0.5 * np.cos(2 * np.pi * (np.arange(n + closed) / n + ph0))
            period, unsure = _detect(amps, 1 / n)
            if period != pytest.approx(1.0) and not unsure:
                wrong.append((ph0, closed, period))
    assert not wrong


def test_flow_intervals_and_step_change_window():
    """B-334: step_change covers exactly the stored intervals the run's CFD times meet
    (wrapping round the closing interval of a periodic series) and compares with the
    peak speed read so far, not the window's."""
    amps = np.full(10, 0.1)
    amps[6] = 1.0  # one steep interval each side of step 6
    for periodic in (False, True):
        f = _amp_field(amps, 1.0, periodic=periodic, period=10.0 if periodic else None)
        assert f.intervals(0.5, 2.5).tolist() == [0, 1, 2]
        assert f.intervals(5.5, 5.6).tolist() == [5]
        assert f.intervals(2.5, 0.5).tolist() == [0, 1, 2]
        assert f.step_change(0.5, 2.5) == 0.0
        assert f.step_change(4.0, 6.0) == pytest.approx(0.9)
        assert f.step_change(7.0, 8.5) == 0.0  # quiet window, peak already seen
    f = _amp_field(amps, 1.0, periodic=True, period=10.0)
    assert f.intervals(8.5, 11.5).tolist() == [8, 9, 0, 1]
    assert f.intervals(0.0, 25.0).tolist() == list(range(10))
    amps[0] = 1.0  # steep closing interval (step 9 -> step 0)
    f = _amp_field(amps, 1.0, periodic=True, period=10.0)
    assert f.step_change(9.2, 9.8) == pytest.approx(0.9)


def test_step_change_from_rest_and_reads():
    """A flow starting from rest is compared with its peak; a short window in a long
    series reads only its own steps; a long one at most 2 * max_intervals."""
    n = 1000
    amps = np.minimum(np.arange(n) / 100.0, 1.0)  # ramp from rest, then steady
    f = _amp_field(amps, 1e-3)
    f.step(n - 1)  # peak seen (load_flow's detection reads steps across the series)
    assert f.step_change(0.0, 0.01) == pytest.approx(0.01)
    loads = f.loads
    f.step_change(0.5, 0.502)
    assert f.loads - loads == 3
    loads = f.loads
    f.step_change(0.0, 0.999, max_intervals=16)
    assert f.loads - loads <= 32


@pytest.mark.parametrize(("n_steps", "coarse"), [(8, True), (64, False)])
def test_coarse_flow_series_warns(n_steps, coarse):
    """B-334: the run warns when the velocity changes by more than COARSE_STEP_CHANGE
    of the peak speed between stored steps, and records the change."""
    from pyproteus.flow.model import COARSE_STEP_CHANGE

    m, _ = womersley_model("hexahedron", n_steps, period=0.1)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        gt = generate_trajectories(
            m, n_bubbles=5, n_frames=3, frame_rate=100, size_distribution=DIST, rng=1
        )
    hit = [x for x in w if "coarse in time" in str(x.message)]
    change = gt.settings["flow_step_change"]
    assert bool(hit) == coarse
    assert (change > COARSE_STEP_CHANGE) == coarse and change > 0


def test_generator_state_recorded():
    m = pipe_model(n=4, nz=4)
    rng = np.random.default_rng(11)
    state = rng.bit_generator.state
    gt = generate_trajectories(m, n_bubbles=5, n_frames=3, frame_rate=100,
                               size_distribution=DIST, rng=rng)  # fmt: skip
    assert gt.seeds["state"] == state
    gt2 = generate_trajectories(m, n_bubbles=5, n_frames=3, frame_rate=100,
                                size_distribution=DIST, rng=np.random.default_rng(11))  # fmt: skip
    np.testing.assert_array_equal(gt.positions, gt2.positions)
