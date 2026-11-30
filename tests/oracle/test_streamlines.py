"""Oracle tests: streamline generation and inlet preprocessing vs PROTEUS (D-13).

* The preprocessing helpers (``points_to_distribution``, ``smooth_distribution``,
  ``filter_points_proximity``) and the three scripts (``backpropagation``,
  ``filter_points``, ``get_probability_density``, run through function shims in
  ``tests/oracle/shims``) on a synthetic pipe: same inputs, same results.
* ``generate_streamlines`` (the real MATLAB function on a geometry folder): with
  ``MatlabRNG(seed)`` the serial ``ode23`` path draws the same start positions and radii;
  the tracks agree until the first voxel flip and the distributions agree statistically.

The pipe has a power-of-two cell size so that the grid arithmetic is exact and ties at .5
land on the same side in both languages.
"""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.io

from pyproteus.config import load_frame
from pyproteus.flow import (
    GridFlowField,
    VesselStruct,
    backpropagation,
    filter_points,
    filter_points_proximity,
    generate_streamlines,
    get_probability_density,
    get_step_size,
    load_vessel_data,
    points_to_distribution,
    smooth_distribution,
    synthetic_pipe,
)
from pyproteus.flow.preprocess import Backpropagation
from pyproteus.numerics import MatlabRNG
from tests.oracle.helpers import assert_rel, get, put, row

PRIVATE = [
    "load_vessel_data",
    "get_vtu_indices",
    "get_velocity",
    "get_step_size",
    "exitVesselFcn",
    "randi_weighted",
    "draw_start_position",
    "draw_random_radii",
    "points_to_distribution",
    "smooth_distribution",
    "filter_points_proximity",
]

CELL = 2.0**-12
P_DIST = np.array([0.2, 0.5, 0.3])
R_DIST = np.array([1.0e-6, 2.0e-6, 3.0e-6])


@pytest.fixture(scope="module")
def eng(matlab_engine, oracle, tmp_path_factory):
    folder = tmp_path_factory.mktemp("streamline_private")
    for name in PRIVATE:
        shutil.copy(oracle.path / "streamline-module" / "private" / f"{name}.m", folder)
    matlab_engine.addpath(str(folder), nargout=0)
    yield matlab_engine
    matlab_engine.rmpath(str(folder), nargout=0)


@pytest.fixture(scope="module")
def pipe_case(eng, tmp_path_factory):
    """A geometry folder (vtu.mat, GeometryProperties.mat, inlet.mat) of a synthetic pipe and
    the same data loaded by pyproteus and by MATLAB's ``load_vessel_data``."""
    pipe = synthetic_pipe(n_along=24, n_across=8, cell=CELL, v_max=0.04)
    cell = CELL
    off = (
        np.array(
            [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
        )
        * cell
    )
    verts = (pipe.points[:, None, :] + off[None]).reshape(-1, 3)
    cells8 = np.arange(verts.shape[0]).reshape(-1, 8)
    folder = Path(tmp_path_factory.mktemp("geometry"))
    scipy.io.savemat(
        folder / "vtu.mat",
        {
            "vtuStruct": {
                "points": verts,
                "cells": cells8 + 1.0,
                "cellData": {"velocity_phy": pipe.velocity},
            }
        },
    )
    diameter = 8 * cell
    props = {
        "lengthUnit": 1.0,
        "velocityUnit": 1.0,
        "velocityField": "velocity_phy",
        "inletDiameter": diameter,
    }
    vessel, grid = load_vessel_data(folder / "vtu.mat", props)
    max_step = float(get_step_size(vessel, 0.95, 5.0))
    options = {"MaxStep": max_step, "RelTol": 1e-3, "AbsTol": 1e-6}
    inlet = VesselStruct(
        points=pipe.inlet.points,
        cellsize=np.array([0.0, CELL, CELL]),
        density=pipe.inlet.density,
    )
    scipy.io.savemat(
        folder / "GeometryProperties.mat", {"vtuProperties": props, "options": options}
    )
    scipy.io.savemat(
        folder / "inlet.mat",
        {
            "inlet": {
                "points": inlet.points,
                "cellsize": row(inlet.cellsize).a,
                "density": row(inlet.density).a,
            }
        },
    )
    eng.workspace["vtuProperties"] = {k: props[k] for k in ("lengthUnit", "velocityUnit")} | {
        "velocityField": "velocity_phy"
    }
    eng.eval(
        f"[vtuStruct, Grid] = load_vessel_data('{folder / 'vtu.mat'}', vtuProperties);", nargout=0
    )
    return {
        "folder": folder,
        "vessel": vessel,
        "grid": grid,
        "inlet": inlet,
        "diameter": diameter,
        "options": options,
    }


# --------------------------------------------------------------------------
# helpers of the inlet preprocessing
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 2])
def test_filter_points_proximity(eng, seed):
    r = np.random.default_rng(seed)
    cluster = r.normal(0, 1.0, (60, 3))
    far = np.array([[9.0, 9.0, 9.0], [-9, 8, 0], [0.0, 0.0, 0.0]])  # last: coincident with none
    pts = np.vstack([cluster, far, cluster[:3]])  # duplicates: neighbour at distance 0
    put(eng, pts=pts)
    for prox in (0.3, 0.8, 1.5):
        eng.eval(f"out = filter_points_proximity(pts, {prox!r});", nargout=0)
        np.testing.assert_array_equal(filter_points_proximity(pts, prox), get(eng, "out"))
    # tie at exactly the proximity: points 1 apart, proximity 1 keeps both (distance > proximity)
    grid_pts = np.array([[0.0, 0, 0], [1, 0, 0], [5, 5, 5]])
    put(eng, pts=grid_pts)
    eng.eval("out = filter_points_proximity(pts, 1);", nargout=0)
    np.testing.assert_array_equal(filter_points_proximity(grid_pts, 1.0), get(eng, "out"))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_points_to_distribution(eng, pipe_case, axis):
    grid = pipe_case["grid"]
    r = np.random.default_rng(axis)
    axes = [grid.X, grid.Y, grid.Z]
    n = 400
    pts = np.column_stack([a[r.integers(0, a.size, n)] for a in axes])
    pts[:, axis] = axes[axis][5] + (r.random(n) - 0.5) * 0.4 * [grid.dX, grid.dY, grid.dZ][axis]
    # on-edge points (ties at the bin edges) and the last edge
    for d in range(3):
        if d != axis:
            pts[:5, d] = axes[d][3] - [grid.dX, grid.dY, grid.dZ][d] / 2
    d0 = next(d for d in range(3) if d != axis)
    pts[5, d0] = axes[d0][-1] + [grid.dX, grid.dY, grid.dZ][d0] / 2
    put(eng, pts=pts)
    eng.eval(f"[gc, cnt] = points_to_distribution(pts, Grid, {axis + 1});", nargout=0)
    gc, cnt = get(eng, "gc", "cnt")
    coords, count = points_to_distribution(pts, grid, axis)
    assert_rel(coords, gc, 1e-14)
    np.testing.assert_array_equal(count, cnt.reshape(count.shape))
    assert count.sum() >= n - 10


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("size_sigma", [(5, 1.0), (21, 3.0), (9, 2.0)])
def test_smooth_distribution(eng, axis, size_sigma):
    k, sigma = size_sigma
    shape = [13, 17, 11]
    shape[axis] = 1
    P = np.random.default_rng(3).random(shape) * (np.random.default_rng(4).random(shape) > 0.5)
    put(eng, P=P)
    eng.eval(f"Pc = smooth_distribution(P, {k}, {sigma!r});", nargout=0)
    got = smooth_distribution(P, k, sigma)
    assert_rel(got, get(eng, "Pc").reshape(got.shape), 1e-12)


# --------------------------------------------------------------------------
# the scripts: backpropagation -> filter_points -> get_probability_density
# --------------------------------------------------------------------------

BP = dict(velocity_percentile=0.95, step_tolerance=5.0, frame_rate=100.0, number_of_frames=40)


@pytest.fixture(scope="module")
def backprop(eng, pipe_case):
    n = 150
    eng.eval(
        f"rng(7,'twister'); [bp_pts, bp_t, bp_Tmax, bp_v, bp_start] = proteus_backprop("
        f"vtuStruct, Grid, {n}, 0.95, 5, 100, 40);",
        nargout=0,
    )
    m = get(eng, "bp_pts", "bp_t", "bp_Tmax", "bp_v", "bp_start")
    got = backpropagation(
        GridFlowField(pipe_case["vessel"], pipe_case["grid"]),
        n_streamlines=n,
        rng=MatlabRNG(7),
        **BP,
    )
    return m, got


def test_backpropagation_same_stream(backprop, pipe_case):
    (pts, t, tmax, v, start), got = backprop
    assert float(np.ravel(tmax)[0]) == got.t_max
    # the draws are the same stream
    assert_rel(got.points_start, start, 1e-12)
    h = CELL
    exited = t.ravel() < tmax
    assert exited.sum() > 50  # most bubbles reach the inlet in reverse
    # end points agree to a fraction of a cell for the large majority (voxel flips are rare)
    err = np.linalg.norm(got.points - pts, axis=1)
    assert np.mean(err < 1e-2 * h) >= 0.95, err
    # exit times of slow bubbles near the wall are ill-conditioned: 2 % or a millisecond
    dt = np.abs(got.t_end - t.ravel())
    assert np.mean(dt < 0.02 * t.ravel() + 1e-3) >= 0.9, dt
    # the end velocity is a last-step finite difference (depends on the step sequence): its
    # mean, which gives the inlet normal, agrees in direction and magnitude
    mv, gv = v.mean(axis=0), got.end_velocity.mean(axis=0)
    assert np.argmax(np.abs(mv)) == np.argmax(np.abs(gv))
    assert np.sign(mv[np.argmax(np.abs(mv))]) == np.sign(gv[np.argmax(np.abs(gv))])
    assert np.linalg.norm(gv - mv) < 0.2 * np.linalg.norm(mv)


def test_filter_points(eng, pipe_case, backprop):
    (pts, t, tmax, v, _), _ = backprop
    vessel, grid, d = pipe_case["vessel"], pipe_case["grid"], pipe_case["diameter"]
    put(eng, bp_pts=pts, bp_t=t, bp_v=v)
    tm = float(np.ravel(tmax)[0])
    eng.eval(
        f"[fp, nrm] = proteus_filter_points(bp_pts, bp_t, {tm!r}, bp_v, vtuStruct, "
        f"Grid, {d!r}, 0.1, []);",
        nargout=0,
    )
    fp, nrm = get(eng, "fp", "nrm")
    bp = Backpropagation(pts, t.ravel(), v, float(np.ravel(tmax)[0]), pts)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        points, normal = filter_points(bp, vessel, grid, d)
    np.testing.assert_array_equal(normal, nrm.ravel())
    assert points.shape == fp.shape and points.shape[0] > 20
    assert_rel(points, fp, 1e-12)
    # a given normal that agrees or not changes nothing but the warning
    with pytest.warns(UserWarning, match="Inlet normal discrepancy"):
        again, normal2 = filter_points(bp, vessel, grid, d, inlet_normal=[0.0, 1.0, 0.0])
    np.testing.assert_array_equal(normal2, normal)
    assert_rel(again, points, 1e-14)


@pytest.mark.parametrize("kernel", [(21, 3.0), (7, 1.5)])
def test_get_probability_density(eng, pipe_case, backprop, kernel):
    (pts, t, tmax, v, _), _ = backprop
    vessel, grid, d = pipe_case["vessel"], pipe_case["grid"], pipe_case["diameter"]
    bp = Backpropagation(pts, t.ravel(), v, float(np.ravel(tmax)[0]), pts)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        points, normal = filter_points(bp, vessel, grid, d)
    k, sigma = kernel
    put(eng, ip=points, nrm=row(normal))
    eng.eval(f"inlet = proteus_inlet_density(ip, vtuStruct, Grid, nrm, {k}, {sigma!r});", nargout=0)
    eng.eval("ip = inlet.points; cs = inlet.cellsize; dens = inlet.density;", nargout=0)
    ip, cs, dens = get(eng, "ip", "cs", "dens")
    got = get_probability_density(points, vessel, grid, normal, k, sigma)
    assert got.points.shape == ip.shape
    assert_rel(got.points, ip, 1e-12)
    assert_rel(got.density, dens.ravel(), 1e-12)
    assert_rel(got.cellsize, cs.ravel(), 1e-14)
    assert abs(got.density.sum() - 1) < 1e-12


# --------------------------------------------------------------------------
# generate_streamlines
# --------------------------------------------------------------------------

ACQ = dict(n_pulses=2, n_frames=12, frame_rate=100.0, time_between_pulses=1e-3)


def _matlab_generate(eng, folder, seed, n_bubbles, tmp):
    save = Path(tmp) / "gt"
    p = ", ".join(repr(float(x)) for x in P_DIST)
    r = ", ".join(repr(float(x)) for x in R_DIST)
    eng.eval(
        f"""
        clear Geometry Microbubble Acquisition PATHS
        Geometry.Folder = '{folder.name}';
        PATHS.GeometriesPath = '{folder.parent}';
        PATHS.GroundTruthPath = '{save.parent}';
        Acquisition.FrameRate = {ACQ["frame_rate"]!r};
        Acquisition.NumberOfFrames = {ACQ["n_frames"]};
        Acquisition.NumberOfPulses = {ACQ["n_pulses"]};
        Acquisition.TimeBetweenPulses = {ACQ["time_between_pulses"]!r};
        Microbubble.Number = {n_bubbles};
        Microbubble.Distribution.Probabilities = [{p}];
        Microbubble.Distribution.Radii = [{r}];
        rng({seed},'twister');
        generate_streamlines(Geometry, Microbubble, Acquisition, PATHS, '{save.name}', false);
        """,
        nargout=0,
    )
    return save


def _read_matlab_gt(save: Path):
    nf, npulse = ACQ["n_frames"], ACQ["n_pulses"]
    pos, vel, rad, sn = [], [], [], []
    for m in range(1, nf + 1):
        tree = load_frame(save, m, nf)
        pos.append([tree[f"Pulse{n}"]["Points"] for n in range(1, npulse + 1)])
        vel.append([tree[f"Pulse{n}"]["Velocity"] for n in range(1, npulse + 1)])
        rad.append([np.ravel(tree[f"Pulse{n}"]["Radius"]) for n in range(1, npulse + 1)])
        sn.append([np.ravel(tree[f"Pulse{n}"]["StreamNumber"]) for n in range(1, npulse + 1)])
    # (frames, pulses, ...) -> (pulses, frames, ...)
    return tuple(np.swapaxes(np.asarray(a), 0, 1) for a in (pos, vel, rad, sn))


@pytest.fixture(scope="module")
def serial_pair(eng, pipe_case, tmp_path_factory):
    n = 40
    save = _matlab_generate(eng, pipe_case["folder"], 11, n, tmp_path_factory.mktemp("gtout"))
    mpos, mvel, mrad, msn = _read_matlab_gt(save)
    field = GridFlowField(pipe_case["vessel"], pipe_case["grid"])
    gt = generate_streamlines(
        field,
        pipe_case["inlet"],
        n_bubbles=n,
        size_distribution=(P_DIST, R_DIST),
        ode_options=pipe_case["options"],
        integrator="ode23",
        rng=MatlabRNG(11),
        **ACQ,
    )
    return gt, (mpos, mvel, mrad, msn)


def test_generate_streamlines_same_stream(serial_pair):
    """Serial ode23 with the same stream: the tracks agree until the first voxel flip.

    The first streamline of a bubble starts at the same point; its positions match to a small
    fraction of a cell for the large majority of bubbles. Bubbles whose track flipped a voxel
    differently may diverge afterwards (and then draw different random numbers), so only the
    tracks up to the first mismatch are compared per bubble.
    """
    gt, (mpos, mvel, mrad, msn) = serial_pair
    assert mpos.shape == gt.positions.shape
    h = CELL
    nb = gt.n_bubbles
    diverge = np.full(nb, np.inf)
    n_tracks_total = 0
    for b in range(nb):
        err = np.linalg.norm(gt.positions[:, :, b] - mpos[:, :, b], axis=-1)  # (NP, NF)
        flat = err.ravel(order="F")  # time order
        bad = np.flatnonzero(flat > 1e-2 * h)
        diverge[b] = bad[0] if bad.size else np.inf
        n_tracks_total += gt.positions.shape[0] * gt.positions.shape[1]
    # most bubbles never diverge, and where they agree the stream numbers and radii agree too
    assert np.mean(np.isinf(diverge)) >= 0.8, diverge
    agree = np.isinf(diverge)
    np.testing.assert_array_equal(gt.stream_numbers[:, :, agree], msn[:, :, agree])
    assert_rel(gt.radii[:, :, agree], mrad[:, :, agree], 1e-12)
    assert_rel(gt.velocities[:, :, agree], mvel[:, :, agree], 1e-12)
    assert gt.stream_numbers.max() >= 2  # exercised the inlet restart


def test_generate_streamlines_distributions(serial_pair):
    """Statistical parity (D-13): the stream-number histograms and position distributions."""
    gt, (mpos, _, mrad, msn) = serial_pair
    assert abs(gt.stream_numbers.mean() - msn.mean()) < 0.25 * msn.mean() + 0.2
    for d in range(3):
        a, b = gt.positions[..., d].ravel(), mpos[..., d].ravel()
        assert abs(a.mean() - b.mean()) < 3 * CELL, d
        assert abs(a.std() - b.std()) < 0.2 * b.std() + CELL, d
    np.testing.assert_array_equal(np.unique(gt.radii), np.unique(mrad))


# --------------------------------------------------------------------------
# real geometry (renal tree): needs PYPROTEUS_GEOMETRIES_PATH and `fetch_geometries.py --vtu`
# --------------------------------------------------------------------------


def test_generate_streamlines_renal_tree(eng):
    import os

    from pyproteus.flow import generate_streamlines_from_folder

    root = os.environ.get("PYPROTEUS_GEOMETRIES_PATH")
    folder = Path(root) / "renal_tree" if root else None
    if folder is None or not (folder / "vtu.mat").is_file():
        pytest.skip("renal_tree/vtu.mat not available (tools/fetch_geometries.py --vtu)")
    acq = dict(ACQ, n_frames=300, frame_rate=250.0)
    n = 12
    p = ", ".join(repr(float(x)) for x in P_DIST)
    r = ", ".join(repr(float(x)) for x in R_DIST)
    import tempfile

    out = Path(tempfile.mkdtemp())
    eng.eval(
        f"""
        clear Geometry Microbubble Acquisition PATHS
        Geometry.Folder = 'renal_tree'; PATHS.GeometriesPath = '{root}';
        PATHS.GroundTruthPath = '{out}';
        Acquisition.FrameRate = {acq["frame_rate"]!r};
        Acquisition.NumberOfFrames = {acq["n_frames"]};
        Acquisition.NumberOfPulses = {acq["n_pulses"]};
        Acquisition.TimeBetweenPulses = {acq["time_between_pulses"]!r};
        Microbubble.Number = {n};
        Microbubble.Distribution.Probabilities = [{p}];
        Microbubble.Distribution.Radii = [{r}];
        rng(5,'twister');
        generate_streamlines(Geometry, Microbubble, Acquisition, PATHS, 'gt', false);
        """,
        nargout=0,
    )
    nf, npulse = acq["n_frames"], acq["n_pulses"]
    pos, sn = [], []
    for m in range(1, nf + 1):
        tr = load_frame(out / "gt", m, nf)
        pos.append([tr[f"Pulse{k}"]["Points"] for k in range(1, npulse + 1)])
        sn.append([np.ravel(tr[f"Pulse{k}"]["StreamNumber"]) for k in range(1, npulse + 1)])
    mpos, msn = (np.swapaxes(np.asarray(a), 0, 1) for a in (pos, sn))
    gt = generate_streamlines_from_folder(
        folder,
        n_bubbles=n,
        size_distribution=(P_DIST, R_DIST),
        integrator="ode23",
        rng=MatlabRNG(5),
        **acq,
    )
    assert msn.max() >= 2  # bubbles left the vessel and were replaced
    h = 6e-6
    err = np.linalg.norm(gt.positions - mpos, axis=-1) / h
    same = np.all(err.reshape(-1, n) < 0.05, axis=0)
    assert same.mean() >= 0.8, err.max(axis=(0, 1))
    np.testing.assert_array_equal(gt.stream_numbers[..., same], msn[..., same])
