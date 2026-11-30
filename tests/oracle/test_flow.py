"""Oracle tests: ``pyproteus.flow`` vs the PROTEUS streamline-module private functions.

The MATLAB functions live in ``streamline-module/private`` (callable only from
the parent folder), so the fixture copies them (read-only use of the oracle) to
a temporary folder on the MATLAB path. The vessel is a synthetic pipe written
as a ``vtu.mat`` in the vtkToolbox layout, loaded by both ``load_vessel_data``
implementations. Cell sizes are powers of two so the grid arithmetic is exact
and ties at .5 land on the same side in both languages.

Random draws: ``MatlabRNG(seed)`` reproduces ``rng(seed,'twister')``, so the same
seed gives the same draws (D-13 float class).
"""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.io

from pyproteus.flow import (
    draw_random_radii,
    draw_start_position,
    exit_vessel_fcn,
    get_step_size,
    get_velocity,
    get_vtu_indices,
    load_vessel_data,
    randi_weighted,
    synthetic_pipe,
)
from pyproteus.numerics import rng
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
]


@pytest.fixture(scope="module")
def eng(matlab_engine, oracle, tmp_path_factory):
    folder = tmp_path_factory.mktemp("flow_private")
    for name in PRIVATE:
        shutil.copy(oracle.path / "streamline-module" / "private" / f"{name}.m", folder)
    matlab_engine.addpath(str(folder), nargout=0)
    yield matlab_engine
    matlab_engine.rmpath(str(folder), nargout=0)


@pytest.fixture(scope="module", params=["micrometres", "binary_exact"])
def case(request, eng, tmp_path_factory):
    """Synthetic pipe, shuffled, plus zero-velocity cells.

    ``micrometres``: cell 128 µm, SI units by 1e-6 / 1e-3. ``binary_exact``: cell 2**-12 m and
    unit factors 1, so the grid is exact in binary and queries at k + .5 cells are true ties.
    """
    if request.param == "micrometres":
        cell, lu, vu, vmax = 128.0, 1e-6, 1e-3, 40.0
    else:
        cell, lu, vu, vmax = 2.0**-12, 1.0, 1.0, 0.04
    pipe = synthetic_pipe(
        n_along=10, n_across=6, cell=cell, v_max=vmax, length_unit=lu, velocity_unit=vu
    )
    r = np.random.default_rng(5)
    points, velocity = pipe.points, pipe.velocity
    # extra cells with zero velocity, dropped by load_vessel_data
    extra = np.array([[0, 0, 6], [1, 1, 7], [2, 0, 7.0]]) * cell
    points = np.vstack([points, extra])
    velocity = np.vstack([velocity, np.zeros((3, 3))])
    order = r.permutation(points.shape[0])
    points, velocity = points[order], velocity[order]
    cells = np.arange(points.shape[0])[:, None]
    # a realistic hexahedron: 8 vertices per cell, first = min corner
    off = (
        np.array(
            [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
        )
        * cell
    )
    verts = (points[:, None, :] + off[None]).reshape(-1, 3)
    cells8 = np.arange(verts.shape[0]).reshape(-1, 8)
    path = Path(tmp_path_factory.mktemp("vtu")) / "vtu.mat"
    scipy.io.savemat(
        path,
        {
            "vtuStruct": {
                "points": verts,
                "cells": cells8 + 1.0,
                "cellData": {"velocity_phy": velocity},
            }
        },
    )
    props = pipe.vtu_properties
    eng.workspace["vtuProperties"] = dict(
        lengthUnit=props["lengthUnit"],
        velocityUnit=props["velocityUnit"],
        velocityField="velocity_phy",
    )
    eng.eval(f"[vtuStruct, Grid] = load_vessel_data('{path}', vtuProperties);", nargout=0)
    vessel, grid = load_vessel_data(path, props)
    return vessel, grid, pipe, cells


def test_load_vessel_data(eng, case):
    vessel, grid, _, _ = case
    for name in ("points", "velocities"):
        assert_rel(getattr(vessel, name), np.asarray(eng.eval(f"vtuStruct.{name}")), 1e-12)
    assert_rel(vessel.cellsize, np.asarray(eng.eval("vtuStruct.cellsize")).ravel(), 1e-12)
    for n in "XYZ":
        assert_rel(getattr(grid, n), np.asarray(eng.eval(f"Grid.{n}")).ravel(), 1e-12)
        assert getattr(grid, f"d{n}") == eng.eval(f"Grid.d{n}")
    # the sparse map of the grid points: compare at every grid node
    X, Y, Z = np.meshgrid(grid.X, grid.Y, grid.Z, indexing="ij")
    nodes = np.stack([X.ravel(order="F"), Y.ravel(order="F"), Z.ravel(order="F")], axis=1)
    mat = np.asarray(eng.eval("full(Grid.vtu_indices)")).ravel()
    np.testing.assert_array_equal(get_vtu_indices(nodes, grid) + 1, mat)


def _queries(grid, vessel):
    r = np.random.default_rng(11)
    h = np.array([grid.dX, grid.dY, grid.dZ])
    lo = np.array([grid.X[0], grid.Y[0], grid.Z[0]])
    hi = np.array([grid.X[-1], grid.Y[-1], grid.Z[-1]])
    uniform = lo - 2 * h + r.random((300, 3)) * (hi - lo + 4 * h)
    # ties at .5: halfway between nodes, incl. both ends and the outside
    k = r.integers(-3, [grid.NX + 2, grid.NY + 2, grid.NZ + 2], size=(80, 3))
    ties = lo + (k + 0.5) * h
    negties = lo + (-k - 0.5) * h
    on_node = lo + r.integers(0, [grid.NX, grid.NY, grid.NZ], size=(40, 3)) * h
    special = np.array([[np.nan, lo[1], lo[2]], [np.inf, 0, 0], [-np.inf, 0, 0], [0.0, 0.0, 0.0]])
    return np.vstack([uniform, ties, negties, on_node, vessel.points[:20], special])


def test_get_vtu_indices_and_velocity(eng, case):
    vessel, grid, _, _ = case
    q = _queries(grid, vessel)
    put(eng, q=q)
    eng.eval(
        "ind = get_vtu_indices(q, Grid); vel = get_velocity(q, Grid, vtuStruct.velocities);",
        nargout=0,
    )
    ind, vel = get(eng, "ind", "vel")
    got = get_vtu_indices(q, grid)
    np.testing.assert_array_equal(got + 1, ind.ravel())
    assert (got >= 0).sum() > 50 and (got < 0).sum() > 50  # both branches exercised
    np.testing.assert_array_equal(get_velocity(q, grid, vessel.velocities), vel)


def test_get_step_size(eng, case):
    vessel, _, _, _ = case
    for pct, tol in [(0.9, 0.5), (0.95, 0.1), (1.0, 1.0), (0.5, 0.3), (0.02, 1.0)]:
        eng.eval(f"ms = get_step_size(vtuStruct, {pct!r}, {tol!r});", nargout=0)
        assert_rel(get_step_size(vessel, pct, tol), float(eng.eval("ms")), 1e-12)


def test_exit_vessel_fcn(eng, case):
    vessel, grid, _, _ = case
    q = _queries(grid, vessel)[::7]
    for y in q:
        put(eng, y=y.reshape(3, 1))
        eng.eval("[pos, term, dirn] = exitVesselFcn(0, y, Grid);", nargout=0)
        pos, term, dirn = get(eng, "pos", "term", "dirn")
        value, terminal, direction = exit_vessel_fcn(0.0, y, grid)
        np.testing.assert_array_equal(value, pos.ravel())
        np.testing.assert_array_equal(terminal, term.ravel())
        np.testing.assert_array_equal(direction, dirn.ravel())


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_randi_weighted_same_stream(eng, seed):
    P = np.array([0.0, 0.1, 0.4, 0.0, 0.0, 0.3, 0.2, 0.0])
    N, M = 37, 3
    put(eng, P=row(P))
    eng.eval(f"rng({seed},'twister'); R = randi_weighted(P, {N}, {M});", nargout=0)
    np.testing.assert_array_equal(randi_weighted(P, N, M, rng(seed)) + 1, get(eng, "R"))


@pytest.mark.parametrize("seed", [4, 5])
@pytest.mark.parametrize("weighted", [False, True])
def test_draw_start_position_same_stream(eng, case, seed, weighted):
    vessel, _, pipe, _ = case
    s = pipe.inlet if weighted else vessel
    put(eng, pts=s.points, cs=row(s.cellsize))
    eng.eval("clear vs; vs.points = pts; vs.cellsize = cs;", nargout=0)
    if weighted:
        put(eng, dens=row(s.density))
        eng.eval("vs.density = dens;", nargout=0)
    eng.eval(f"rng({seed},'twister'); pos = draw_start_position(41, vs);", nargout=0)
    assert_rel(draw_start_position(41, s, rng(seed)), get(eng, "pos"), 1e-12)


@pytest.mark.parametrize("seed", [6, 7])
def test_draw_random_radii_same_stream(eng, seed):
    R = np.linspace(1e-6, 8e-6, 15)
    P = np.array([0, 0.02, 0.08, 0.15, 0, 0, 0.2, 0.2, 0.1, 0.1, 0.05, 0.05, 0.03, 0.02, 0.0])
    put(eng, P=row(P), R=row(R))
    eng.eval(f"rng({seed},'twister'); X = draw_random_radii(P, R, 200);", nargout=0)
    assert_rel(draw_random_radii(P, R, 200, rng(seed)), get(eng, "X").ravel(), 1e-12)
    # warning branch: unnormalised P
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        draw_random_radii(P * 2, R, 5, rng(seed))
    assert any("Normalizing" in str(x.message) for x in w)
    eng.eval(f"rng({seed},'twister'); X2 = draw_random_radii(2*P, R, 200);", nargout=0)
    with pytest.warns(UserWarning, match="Normalizing"):
        mine = draw_random_radii(2 * P, R, 200, rng(seed))
    assert_rel(mine, get(eng, "X2").ravel(), 1e-12)
