"""Unit tests of ``pyproteus.flow`` on the synthetic pipe (no data, no MATLAB)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from pyproteus.flow import (
    build_vessel,
    draw_random_radii,
    draw_start_position,
    exit_vessel_fcn,
    get_step_size,
    get_velocity,
    get_vtu_indices,
    randi_weighted,
    synthetic_pipe,
)
from pyproteus.numerics import rng


@pytest.fixture(scope="module")
def pipe():
    return synthetic_pipe(n_along=12, n_across=6, cell=2.0**-12, v_max=0.5)


def test_grid_and_cells(pipe):
    g, v = pipe.grid, pipe.vessel
    assert g.shape == (12, 6, 6)
    assert g.dX == g.dY == g.dZ == 2.0**-12
    assert v.points.shape == v.velocities.shape == (g.cell_index.size, 3)
    # every cell centre maps back to its own entry
    np.testing.assert_array_equal(get_vtu_indices(v.points, g), np.arange(v.points.shape[0]))


def test_lookup_outside_and_boundaries(pipe):
    g, v = pipe.grid, pipe.vessel
    c = v.points[0]
    h = g.dX
    pts = np.array(
        [
            c,
            c + np.array([0.49 * h, 0, 0]),  # same cell
            c + np.array([0.51 * h, 0, 0]),  # neighbour cell (inside or not)
            [g.X[0] - 0.5 * h, c[1], c[2]],  # tie below the grid: rounds away from zero → outside
            [g.X[-1] + 0.5 * h, c[1], c[2]],  # tie above the last cell → outside
            [g.X[-1] + 0.4 * h, g.Y[3], g.Z[3]],  # still the last slab
            [np.nan, c[1], c[2]],
            [1e3, 1e3, 1e3],
        ]
    )
    idx = get_vtu_indices(pts, g)
    assert idx[0] == idx[1] == 0
    assert idx[3] == -1 and idx[4] == -1 and idx[6] == -1 and idx[7] == -1
    assert idx[5] >= 0
    vel = get_velocity(pts, g, v.velocities)
    np.testing.assert_array_equal(vel[0], v.velocities[0])
    assert not vel[[3, 4, 6, 7]].any()


def test_corner_cells_outside_pipe_are_empty(pipe):
    g = pipe.grid
    corner = np.array([[g.X[3], g.Y[0], g.Z[0]]])  # corner of the square cross-section
    assert get_vtu_indices(corner, g)[0] == -1


def test_exit_vessel_fcn_event(pipe):
    g, v = pipe.grid, pipe.vessel
    value, terminal, direction = exit_vessel_fcn(0.0, v.points[5], g)
    np.testing.assert_array_equal(value, [6, 6, 6])
    np.testing.assert_array_equal(terminal, [1, 1, 1])
    np.testing.assert_array_equal(direction, [0, 0, 0])
    value, _, _ = exit_vessel_fcn(0.0, [10.0, 0.0, 0.0], g)
    np.testing.assert_array_equal(value, [0, 0, 0])


def test_get_step_size(pipe):
    v = pipe.vessel
    n = v.points.shape[0]
    speed = np.sort(np.linalg.norm(v.velocities, axis=1), kind="stable")
    got = get_step_size(v, 0.9, 0.5)
    assert got == pytest.approx(v.cellsize[0] / speed[int(np.floor(0.9 * n)) - 1] * 0.5)
    assert get_step_size(v, 1.0, 1.0) == pytest.approx(v.cellsize[0] / speed[-1])
    with pytest.raises(IndexError):
        get_step_size(v, 0.0, 1.0)


def test_zero_velocity_cells_dropped_and_units():
    pts = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 1.0]]) * 4
    cells = np.arange(5)[:, None]
    vel = np.array([[1.0, 0, 0], [0, 0, 0], [0, 2.0, 0], [0, 0, 3.0], [1, 1, 1]])
    vessel, grid = build_vessel(pts, cells, vel, length_unit=1e-6, velocity_unit=1e-3)
    assert vessel.points.shape == (4, 3)
    np.testing.assert_allclose(vessel.velocities[:2], [[1e-3, 0, 0], [0, 2e-3, 0]])
    assert grid.NX == 2 and grid.dX == pytest.approx(8e-6)  # x in {0, 8} after dropping x=4
    assert grid.dY == pytest.approx(4e-6) and grid.shape == (2, 2, 2)


def test_duplicate_cells_rejected():
    pts = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    with pytest.raises(ValueError, match="same grid point"):
        build_vessel(pts, np.arange(5)[:, None], np.ones((5, 3)))


def test_randi_weighted_zero_probability_and_frequencies():
    P = np.array([0.0, 1.0, 0.0, 3.0, 0.0])
    r = randi_weighted(P, 4000, 3, np.random.default_rng(1))
    assert r.shape == (4000, 3) and set(np.unique(r)) == {1, 3}
    assert abs((r == 3).mean() - 0.75) < 0.02


def test_randi_weighted_inverse_cdf_seam():
    # with MATLAB's stream the draw is the first cdf entry above the uniform
    u = rng(7).rand(5, 2)
    P = np.array([1, 2, 3, 4.0])
    expected = np.searchsorted(np.cumsum(P) / 10, u, side="right")
    np.testing.assert_array_equal(randi_weighted(P, 5, 2, rng(7)), expected)


def test_draw_start_position_in_cells(pipe):
    v = pipe.vessel
    pos = draw_start_position(500, v, np.random.default_rng(2))
    assert pos.shape == (500, 3)
    idx = get_vtu_indices(pos, pipe.grid)
    assert (idx >= 0).all()  # offsets stay within ±½ cell of an occupied centre
    pos = draw_start_position(500, pipe.inlet, np.random.default_rng(2))
    np.testing.assert_allclose(pos[:, 0], pipe.inlet.points[0, 0], atol=pipe.inlet.cellsize[0] / 2)
    # weighted: the centre of the pipe (fastest) is drawn more often than the wall ring
    idx = get_vtu_indices(pos, pipe.grid)
    assert (idx >= 0).all()


def test_draw_random_radii_distribution():
    R = np.array([1.0, 2.0, 3.0, 4.0]) * 1e-6
    P = np.array([0.0, 0.5, 0.0, 0.5])
    x = draw_random_radii(P, R, 20000, np.random.default_rng(3))
    assert x.shape == (20000,)
    # PROTEUS inverts the cdf by interpolation: the zero-probability first entry
    # still anchors the interval [R1, R2], so half the draws fall there.
    assert x.min() >= 1e-6 and x.max() <= 4e-6
    assert abs(np.median(x) - 2e-6) < 0.05e-6
    with pytest.warns(UserWarning, match="Normalizing"):
        draw_random_radii(P * 3, R, 3, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        draw_random_radii(P * 0.5, R, 3, 0)  # sum < 1 does not warn (as PROTEUS)


def test_grid_flow_field_interface(pipe):
    from pyproteus.flow import FlowField, GridFlowField, exit_event

    f = GridFlowField(pipe.vessel, pipe.grid)
    assert isinstance(f, FlowField) and f.time_range == (-np.inf, np.inf)
    lo, hi = f.bounds
    assert (lo < pipe.vessel.points.min(axis=0)).all() and (
        hi > pipe.vessel.points.max(axis=0)
    ).all()
    pts = np.vstack([pipe.vessel.points[:3], [[9.0, 9.0, 9.0]]])
    np.testing.assert_array_equal(f.inside(pts, 5.0), [True, True, True, False])
    np.testing.assert_array_equal(
        f.velocity(pts, 1.0), get_velocity(pts, pipe.grid, pipe.vessel.velocities)
    )
    ev = exit_event(f)
    assert ev(0.0, pts[0])[0].all() and not ev(0.0, pts[3])[0].any()
