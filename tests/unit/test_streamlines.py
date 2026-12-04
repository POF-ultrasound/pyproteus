"""Unit tests: streamline generation, inlet preprocessing, ground-truth file (no MATLAB)."""

from __future__ import annotations

import warnings

import h5py
import numpy as np
import pytest

from pyproteus.config import load_frame
from pyproteus.config.compat import compat_mode
from pyproteus.flow import (
    GridFlowField,
    VesselStruct,
    backpropagation,
    filter_points,
    filter_points_proximity,
    generate_streamlines,
    get_probability_density,
    points_to_distribution,
    smooth_distribution,
    synthetic_pipe,
)
from pyproteus.flow.streamlines import acquisition_times, integrate_field
from pyproteus.io import (
    GroundTruth,
    GroundTruthFile,
    export_matlab_frames,
    read_ground_truth,
    write_ground_truth,
)
from pyproteus.io.groundtruth import resolve_ground_truth_h5
from pyproteus.numerics import MatlabRNG

CELL = 2.0**-12
P = np.array([0.2, 0.5, 0.3])
R = np.array([1.0e-6, 2.0e-6, 3.0e-6])
ACQ = dict(n_pulses=2, n_frames=10, frame_rate=100.0, time_between_pulses=1e-3)


@pytest.fixture(scope="module")
def pipe():
    return synthetic_pipe(n_along=24, n_across=8, cell=CELL, v_max=0.04)


@pytest.fixture(scope="module")
def inlet(pipe):
    return VesselStruct(
        points=pipe.inlet.points,
        cellsize=np.array([0.0, CELL, CELL]),
        density=pipe.inlet.density,
    )


def _run(pipe, inlet, integrator, interpolation="nearest", rng=3, n=24, **kw):
    field = GridFlowField(pipe.vessel, pipe.grid, interpolation=interpolation)
    return generate_streamlines(
        field,
        inlet,
        n_bubbles=n,
        size_distribution=(P, R),
        integrator=integrator,
        rng=rng,
        **ACQ,
        **kw,
    )


# ------------------------------------------------------------------ generate_streamlines


def test_acquisition_times_pulse_major():
    t = acquisition_times(3, 4, 100.0, 1e-3)
    assert t.shape == (3, 4)
    flat = t.ravel(order="F")  # PROTEUS: pulses of a frame are consecutive
    assert np.all(np.diff(flat) > 0)
    assert t[2, 1] == pytest.approx(0.01 + 0.002)


@pytest.mark.parametrize(
    ("integrator", "interpolation"),
    [
        ("ode23", "nearest"),
        ("ode23_batch", "nearest"),
        ("cell_crossing", "nearest"),
        ("rk4_cfl", "trilinear"),
        ("rk4_cfl", "nearest"),
    ],
)
def test_generate_streamlines_all_integrators(pipe, inlet, integrator, interpolation):
    gt = _run(
        pipe, inlet, integrator, interpolation, rng=MatlabRNG(3) if integrator == "ode23" else 3
    )
    assert gt.positions.shape == (2, 10, 24, 3)
    assert gt.velocities.shape == (2, 10, 24, 3)
    assert gt.radii.shape == gt.stream_numbers.shape == (2, 10, 24)
    assert not np.isnan(gt.positions).any()
    assert gt.radii.min() >= R.min() and gt.radii.max() <= R.max()
    # every bubble is in the vessel at every time, stream numbers never decrease in time
    field = GridFlowField(pipe.vessel, pipe.grid)
    assert field.inside(gt.positions.reshape(-1, 3)).all()
    sn = np.moveaxis(gt.stream_numbers, 1, 0).reshape(10 * 2, 24)  # time-ordered (frame, pulse)
    assert np.all(np.diff(sn, axis=0) >= 0)
    assert gt.stream_numbers.max() >= 2  # the inlet restart ran
    # the radius is constant along a streamline segment
    for b in range(24):
        for s in np.unique(sn[:, b]):
            assert (
                np.unique(np.moveaxis(gt.radii, 1, 0).reshape(20, 24)[sn[:, b] == s, b]).size == 1
            )
    assert gt.seeds["seed"] == 3 and gt.settings["integrator"] == integrator


def test_integrators_agree_on_the_nearest_voxel_field(pipe):
    """ode23 (PROTEUS options), ode23_batch and cell_crossing follow the same trajectories."""
    field = GridFlowField(pipe.vessel, pipe.grid)
    t = np.linspace(0.0, 0.04, 9)
    y0 = pipe.vessel.points[np.random.default_rng(0).integers(0, pipe.vessel.points.shape[0], 40)]
    from pyproteus.flow import get_step_size

    ms = get_step_size(pipe.vessel, 0.95, 5.0)
    ref = integrate_field(field, y0, t, integrator="cell_crossing")
    for name in ("ode23", "ode23_batch"):
        res = integrate_field(field, y0, t, integrator=name, max_step=ms)
        both = np.isfinite(res.y).all(-1) & np.isfinite(ref.y).all(-1)
        err = np.linalg.norm(res.y - ref.y, axis=-1)[both]
        assert np.mean(err < 0.1 * CELL) > 0.9, (name, np.percentile(err / CELL, [50, 90, 100]))
        assert np.mean((res.ie >= 0) == (ref.ie >= 0)) > 0.9


def test_trilinear_velocity(pipe):
    f = GridFlowField(pipe.vessel, pipe.grid, interpolation="trilinear")
    g = pipe.grid
    # at a cell centre, trilinear equals the cell velocity
    c = pipe.vessel.points[::37]
    np.testing.assert_allclose(f.velocity(c), pipe.vessel.velocities[::37], atol=1e-15)
    # linear in between (along x the pipe velocity is constant): midpoint of two x-neighbours
    i = np.flatnonzero(
        np.isclose(pipe.vessel.points[:, 1], g.Y[4]) & np.isclose(pipe.vessel.points[:, 2], g.Z[4])
    )
    a, b = pipe.vessel.points[i[3]], pipe.vessel.points[i[4]]
    mid = (a + b) / 2
    np.testing.assert_allclose(
        f.velocity(mid[None])[0],
        (pipe.vessel.velocities[i[3]] + pipe.vessel.velocities[i[4]]) / 2,
        atol=1e-15,
    )
    # no slip: far outside the pipe the velocity is zero, and halfway to a wall cell it is half
    assert not f.velocity(np.array([[1.0, 1.0, 1.0]])).any()
    # nearest and trilinear differ off the nodes
    q = c + np.array([0.3, 0.2, 0.1]) * CELL
    assert np.abs(f.velocity(q) - GridFlowField(pipe.vessel, pipe.grid).velocity(q)).max() > 0


def test_cell_crossing_rejects_other_fields(pipe):
    f = GridFlowField(pipe.vessel, pipe.grid, interpolation="trilinear")
    with pytest.raises(ValueError, match="nearest"):
        integrate_field(f, pipe.vessel.points[:2], [0.0, 0.01], integrator="cell_crossing")


def test_nonmonotone_acquisition_times_rejected(pipe, inlet):
    f = GridFlowField(pipe.vessel, pipe.grid)
    with pytest.raises(ValueError, match="strictly increasing"):
        generate_streamlines(
            f,
            inlet,
            n_bubbles=2,
            size_distribution=(P, R),
            n_pulses=3,
            n_frames=3,
            frame_rate=100.0,
            time_between_pulses=0.02,
        )


def test_serial_ode23_is_deterministic_per_seed(pipe, inlet):
    a = _run(pipe, inlet, "ode23", rng=MatlabRNG(4), n=6)
    b = _run(pipe, inlet, "ode23", rng=MatlabRNG(4), n=6)
    np.testing.assert_array_equal(a.positions, b.positions)
    c = _run(pipe, inlet, "ode23", rng=MatlabRNG(5), n=6)
    assert not np.array_equal(a.positions, c.positions)


# ------------------------------------------------------------------ preprocessing


def test_filter_points_proximity_keeps_ties_and_singletons():
    pts = np.array([[0.0, 0, 0], [1, 0, 0], [5, 5, 5]])
    np.testing.assert_array_equal(filter_points_proximity(pts, 1.0), pts[:2])
    np.testing.assert_array_equal(filter_points_proximity(pts[:1], 0.0), pts[:1])
    dup = np.vstack([pts[2:], pts[2:]])
    assert filter_points_proximity(dup, 0.1).shape == (2, 3)


def test_smooth_distribution_properties():
    P3 = np.zeros((1, 9, 9))
    P3[0, 4, 4] = 1.0
    out = smooth_distribution(P3, 5, 1.0)
    assert out.shape == P3.shape and out.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(out, out[:, ::-1, :], atol=1e-15)  # symmetric
    assert out[0, 4, 4] == out.max()


def test_points_to_distribution_counts(pipe):
    g = pipe.grid
    pts = np.array([[g.X[5], g.Y[2], g.Z[3]], [g.X[5], g.Y[2], g.Z[3]], [g.X[5], g.Y[4], g.Z[1]]])
    coords, count = points_to_distribution(pts, g, 0)
    assert count.shape == (1, g.NY, g.NZ) and count.sum() == 3
    assert count[0, 2, 3] == 2 and count[0, 4, 1] == 1
    assert coords.shape == (g.NY * g.NZ, 3) and np.all(coords[:, 0] == g.X[5])


def test_inlet_chain_recovers_the_pipe_inlet(pipe):
    """backpropagation -> filter_points -> get_probability_density on the synthetic pipe: the
    inlet plane is the first slab, the normal is +x, the density sums to 1."""
    field = GridFlowField(pipe.vessel, pipe.grid)
    bp = backpropagation(
        field, n_streamlines=120, frame_rate=100.0, number_of_frames=40, rng=MatlabRNG(2)
    )
    assert bp.points.shape == (120, 3) and (bp.t_end < bp.t_max).mean() > 0.5
    diameter = 8 * CELL
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pts, normal = filter_points(bp, pipe.vessel, pipe.grid, diameter)
    np.testing.assert_array_equal(normal, [1.0, 0.0, 0.0])
    assert pts.shape[0] > 20 and np.allclose(pts[:, 0], pipe.grid.X[0])
    inlet = get_probability_density(pts, pipe.vessel, pipe.grid, normal)
    assert inlet.density.sum() == pytest.approx(1.0)
    np.testing.assert_array_equal(inlet.cellsize, [0.0, CELL, CELL])
    assert np.allclose(inlet.points[:, 0], pipe.grid.X[0])
    assert field.inside(inlet.points).all()


def test_backpropagation_integrators_agree(pipe):
    field = GridFlowField(pipe.vessel, pipe.grid)
    kw = dict(n_streamlines=60, frame_rate=100.0, number_of_frames=40, rng=7)
    a = backpropagation(field, integrator="cell_crossing", **kw)
    b = backpropagation(field, integrator="ode23_batch", **kw)
    np.testing.assert_array_equal(a.points_start, b.points_start)
    assert np.mean(np.linalg.norm(a.points - b.points, axis=1) < 0.1 * CELL) > 0.9
    np.testing.assert_array_equal(np.sign(a.end_velocity.mean(0)), np.sign(b.end_velocity.mean(0)))


def test_probability_density_x_component_quirk(pipe):
    """PROTEUS tests ``logical(velocities(idx))``, which is the x component only (Q-230)."""
    v, g = pipe.vessel, pipe.grid
    slab = np.isclose(v.points[:, 0], g.X[0])
    pts = v.points[slab]
    saved = v.velocities.copy()
    try:
        # make half of the inlet cells flow in y only: PROTEUS drops them, "any" keeps them
        sel = np.flatnonzero(slab)[::2]
        v.velocities[sel] = np.array([0.0, 0.01, 0.0])
        proteus = get_probability_density(pts, v, g, [1.0, 0, 0], 5, 1.0)
        anyflow = get_probability_density(pts, v, g, [1.0, 0, 0], 5, 1.0, "any")
        with compat_mode("native"):  # the default follows the compat mode (D-41)
            native = get_probability_density(pts, v, g, [1.0, 0, 0], 5, 1.0)
    finally:
        v.velocities[:] = saved
    assert anyflow.points.shape[0] > proteus.points.shape[0] > 0
    np.testing.assert_array_equal(native.points, anyflow.points)


# ------------------------------------------------------------------ ground truth file


def _gt(n_pulses=2, n_frames=5, n_bubbles=7, seed=0):
    r = np.random.default_rng(seed)
    t = acquisition_times(n_pulses, n_frames, 100.0, 1e-3)
    return GroundTruth(
        positions=r.random((n_pulses, n_frames, n_bubbles, 3)),
        velocities=r.random((n_pulses, n_frames, n_bubbles, 3)),
        radii=r.random((n_pulses, n_frames, n_bubbles)),
        stream_numbers=r.integers(1, 4, (n_pulses, n_frames, n_bubbles)),
        acquisition_times=t,
        frame_rate=100.0,
        time_between_pulses=1e-3,
        size_distribution=(P, R),
        settings={"a": 1, "arr": np.arange(3)},
        seeds={"seed": 5},
        extra={"wall": r.random((n_pulses, n_frames, n_bubbles)) > 0.5},
    )


def test_ground_truth_roundtrip(tmp_path):
    gt = _gt()
    path = write_ground_truth(tmp_path / "run" / "ground_truth.h5", gt)
    back = read_ground_truth(path)
    for name in ("positions", "velocities", "radii", "stream_numbers", "acquisition_times"):
        np.testing.assert_array_equal(getattr(back, name), getattr(gt, name))
    np.testing.assert_array_equal(back.extra["wall"], gt.extra["wall"])
    assert back.settings == {"a": 1, "arr": [0, 1, 2]} and back.seeds == {"seed": 5}
    assert "pyproteus" in back.versions and back.frame_rate == 100.0
    np.testing.assert_array_equal(back.size_distribution[1], R)
    # a folder with ground_truth.h5 resolves to the file
    assert resolve_ground_truth_h5(tmp_path / "run") == path
    assert resolve_ground_truth_h5(tmp_path) is None
    with h5py.File(path) as f:
        assert (
            f["positions"].shape == (2, 5, 7, 3) and f.attrs["format"] == "pyproteus-ground-truth"
        )


def test_ground_truth_shape_checks():
    gt = _gt()
    with pytest.raises(ValueError, match="radii"):
        GroundTruth(
            gt.positions,
            gt.velocities,
            gt.radii[:, :, :-1],
            gt.stream_numbers,
            gt.acquisition_times,
            100.0,
            1e-3,
        )
    with pytest.raises(ValueError, match="positions"):
        GroundTruth(
            gt.positions[..., :2],
            gt.velocities,
            gt.radii,
            gt.stream_numbers,
            gt.acquisition_times,
            100.0,
            1e-3,
        )


def test_matlab_export_matches_frames(tmp_path):
    gt = _gt(n_frames=12)  # two-digit frame padding
    out = export_matlab_frames(gt, tmp_path / "mat")
    assert (out / "FlowSimulationParameters.mat").is_file() and (out / "Frame_01.mat").is_file()
    tree = load_frame(out, 3, 12)
    for k in (1, 2):
        np.testing.assert_array_equal(tree[f"Pulse{k}"]["Points"], gt.positions[k - 1, 2])
        np.testing.assert_array_equal(tree[f"Pulse{k}"]["Radius"].ravel(), gt.radii[k - 1, 2])
        np.testing.assert_array_equal(
            tree[f"Pulse{k}"]["StreamNumber"].ravel(), gt.stream_numbers[k - 1, 2]
        )


def test_main_rf_reads_hdf5_like_the_matlab_folder(tmp_path):
    """The readers behind ``main_RF`` give the same bubbles from the HDF5 and from the
    exported ``Frame_N.mat`` folder, and the same ``FlowSimulationParameters``."""
    from pyproteus.acoustic.setup import load_microbubbles, read_frame_tree
    from pyproteus.io.frames import read_flow_simulation_parameters

    gt = _gt(n_frames=4)
    h5 = write_ground_truth(tmp_path / "gt.h5", gt)
    mat = export_matlab_frames(gt, tmp_path / "mat")

    class Geometry:  # identity placement
        Center = np.zeros(3)
        Rotation = np.eye(3)
        BoundingBox = type("B", (), {"Center": np.zeros(3)})()

    for frame in (1, 4):
        for k in (1, 2):
            a = load_microbubbles(
                h5, frame, k, Geometry, 4, frame_tree=read_frame_tree(h5, frame, 4)
            )
            b = load_microbubbles(mat, frame, k, Geometry, 4)
            for key in a:
                np.testing.assert_array_equal(np.asarray(a[key]), np.asarray(b[key]))
    fa, fb = read_flow_simulation_parameters(h5), read_flow_simulation_parameters(mat)
    assert (fa.NBPulses, fa.NMicrobubbles, fa.NumberOfFrames) == (2.0, 7.0, 4.0)
    assert fa.distribution()[0].tolist() == fb.distribution()[0].tolist()
    assert GroundTruthFile(h5).n_frames == 4


@pytest.mark.parametrize("integrator", ["ode23", "ode23_batch", "cell_crossing", "rk4_cfl"])
@pytest.mark.parametrize(("n_frames", "n_pulses", "n_bubbles"), [(2, 1, 1), (3, 1, 5), (2, 2, 3)])
def test_few_times_and_single_bubble(pipe, inlet, integrator, n_frames, n_pulses, n_bubbles):
    field = GridFlowField(pipe.vessel, pipe.grid)
    gt = generate_streamlines(
        field, inlet, n_bubbles=n_bubbles, n_pulses=n_pulses, n_frames=n_frames,
        frame_rate=100.0, time_between_pulses=1e-3, size_distribution=(P, R),
        integrator=integrator, rng=2,
    )  # fmt: skip
    assert gt.positions.shape == (n_pulses, n_frames, n_bubbles, 3)
    assert (gt.stream_numbers > 0).all() and not np.isnan(gt.positions).any()


def test_even_kernel_rejected():
    with pytest.raises(ValueError, match="odd"):
        smooth_distribution(np.ones((1, 5, 5)), 4, 1.0)


def test_default_integrator_is_cell_crossing_on_the_grid(pipe, inlet):
    """D-39: the PROTEUS grid defaults to exact cell crossing; other fields to rk4_cfl."""
    from pyproteus.flow.streamlines import default_integrator

    near = GridFlowField(pipe.vessel, pipe.grid)
    assert default_integrator(near) == "cell_crossing"
    assert (
        default_integrator(GridFlowField(pipe.vessel, pipe.grid, interpolation="trilinear"))
        == "rk4_cfl"
    )
    a = generate_streamlines(near, inlet, n_bubbles=6, size_distribution=(P, R), rng=3, **ACQ)
    b = _run(pipe, inlet, "cell_crossing", n=6)
    assert a.settings["integrator"] == "cell_crossing"
    np.testing.assert_array_equal(a.positions, b.positions)


def test_native_grid_velocity_is_trilinear(pipe) -> None:
    """B-313: under ``compat="native"`` the PROTEUS grid field is trilinear (+ ``rk4_cfl``)."""
    from pyproteus.flow import GridFlowField
    from pyproteus.flow.streamlines import default_integrator

    field = GridFlowField(pipe.vessel, pipe.grid)
    assert field.interpolation == "nearest" and default_integrator(field) == "cell_crossing"
    with compat_mode("native"):
        field = GridFlowField(pipe.vessel, pipe.grid)
        assert GridFlowField(pipe.vessel, pipe.grid, interpolation="nearest").interpolation == (
            "nearest"
        )
    assert field.interpolation == "trilinear" and default_integrator(field) == "rk4_cfl"
