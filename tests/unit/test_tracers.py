"""Tracer integrators: exact cell crossing and RK4 under a CFL limit (no MATLAB)."""

from __future__ import annotations

import numpy as np
import pytest

from pyproteus.numerics import (
    cell_crossing,
    field_exit_event,
    field_rhs,
    matlab_round,
    ode23_batch,
    rk4_cfl,
)
from tests.oracle.test_ode23 import voxel_case

# ---------------------------------------------------------------------------
# A nearest-voxel grid field, in both forms (cells for cell_crossing, points
# for ode23_batch / rk4_cfl).
# ---------------------------------------------------------------------------


class GridField:
    def __init__(self, origin, spacing, shape, V, mask):
        self.origin = np.asarray(origin, float)
        self.spacing = np.asarray(spacing, float)
        self.shape = np.asarray(shape, int)
        self.V = np.asarray(V, float).reshape(-1, 3)  # column-major cell order
        self.mask = np.asarray(mask, bool).reshape(-1)

    def lin(self, ijk):
        n = self.shape
        return ijk[:, 0] + n[0] * ijk[:, 1] + n[0] * n[1] * ijk[:, 2]

    def cell_velocity(self, ijk):
        return self.V[self.lin(ijk)]

    def cell_inside(self, ijk):
        return self.mask[self.lin(ijk)]

    def _cells(self, Y):
        ijk = matlab_round((Y - self.origin) / self.spacing).astype(int)
        ok = np.all((ijk >= 0) & (ijk < self.shape), axis=1)
        return np.clip(ijk, 0, self.shape - 1), ok

    def inside(self, Y, t=0.0):
        ijk, ok = self._cells(np.atleast_2d(Y))
        return ok & self.cell_inside(ijk)

    def velocity(self, Y, t=0.0):
        ijk, _ = self._cells(np.atleast_2d(Y))
        return self.cell_velocity(ijk) * self.inside(Y)[:, None]

    time_range = (-np.inf, np.inf)

    def crossing(self, t_out, Y0, start=None):
        return cell_crossing(
            self.cell_velocity,
            self.cell_inside,
            self.origin,
            self.spacing,
            self.shape,
            t_out,
            Y0,
            start,
        )


def tube_field(wall_drift=0.0):
    p = voxel_case(wall_drift)
    V = np.stack([p["vx"], p["vy"], p["vz"]], axis=1)
    return GridField(p["x0"], p["dx"], p["n"], V, p["mask"] > 0), p


def uniform_box(v, shape=(7, 5, 6), spacing=(1.0, 2.0, 0.5)):
    n = int(np.prod(shape))
    return GridField([0, 0, 0], spacing, shape, np.tile(v, (n, 1)), np.ones(n, bool))


# ---------------------------------------------------------------------------
# cell_crossing
# ---------------------------------------------------------------------------


def test_uniform_flow_exact_line_and_exit_face() -> None:
    v = np.array([0.7, -0.3, 0.2])
    f = uniform_box(v)
    y0 = np.array([[1.2, 4.1, 1.0]])
    t_out = np.linspace(0, 20, 81)
    r = f.crossing(t_out, y0)
    # Leaves through the face of the first boundary reached (half a cell beyond the centres).
    hi = (f.shape - 0.5) * f.spacing
    lo = -0.5 * f.spacing
    t_exit = np.min(np.where(v > 0, (hi - y0[0]) / v, (lo - y0[0]) / v))
    assert r.te[0] == pytest.approx(t_exit, rel=1e-14)
    np.testing.assert_allclose(r.ye[0], y0[0] + v * t_exit, rtol=1e-14, atol=1e-14)
    k = r.n_out[0]
    np.testing.assert_allclose(r.y[0, :k], y0 + t_out[:k, None] * v, rtol=1e-13, atol=1e-13)
    assert np.all(t_out[:k] < t_exit) and np.all(np.isnan(r.y[0, k:]))


def test_backward_retraces_forward() -> None:
    f, p = tube_field()
    y0 = p["start"][None]
    t_f = np.arange(30) / 300
    fwd = f.crossing(t_f, y0)
    assert np.isnan(fwd.te[0])  # still inside at the end
    back = f.crossing(t_f[::-1], fwd.y[:, -1])
    np.testing.assert_allclose(back.y[0, ::-1], fwd.y[0], rtol=0, atol=1e-15)


def test_matches_ode23_and_converges_to_it() -> None:
    """ode23 on the same field approaches the exact solution as its tolerance tightens."""
    f, p = tube_field()
    rng = np.random.default_rng(4)
    Y0 = p["start"] + rng.uniform(-0.6e-4, 0.6e-4, (8, 3))
    t_out = np.arange(150) / 300
    ex = f.crossing(t_out, Y0)
    assert np.all(np.isfinite(ex.te)) and not ex.failed.any()
    fun, ev = field_rhs(f), field_exit_event(f)
    errs = []
    for rtol, hmax in ((1e-3, 5e-3), (1e-6, 1e-3), (1e-9, 2e-4)):
        r = ode23_batch(
            fun, t_out, Y0, {"RelTol": rtol, "AbsTol": 1e-12, "MaxStep": hmax, "Events": ev}
        )
        valid = ~np.isnan(ex.y[..., 0]) & ~np.isnan(r.y[..., 0])
        dy = np.abs(r.y[valid] - ex.y[valid]).max()
        dt = np.abs(r.te - ex.te).max()
        errs.append((dy, dt))
    # Converges to the exact solution (B-204: at PROTEUS settings some bubbles are off
    # by voxels, so only the tight runs are held to a bound).
    np.testing.assert_array_equal(r.n_out, ex.n_out)
    assert errs[-1][0] < 1e-9 and errs[-1][1] < 1e-7
    assert errs[-1][0] < 1e-3 * errs[0][0] and errs[-1][1] < 1e-3 * errs[0][1]


def test_wall_exit_matches_ode23() -> None:
    f, p = tube_field(wall_drift=6.0)
    Y0 = p["start"][None]
    t_out = np.linspace(0, 0.5, 11)
    ex = f.crossing(t_out, Y0)
    r = ode23_batch(
        field_rhs(f),
        t_out,
        Y0,
        {"RelTol": 1e-9, "AbsTol": 1e-13, "MaxStep": 1e-3, "Events": field_exit_event(f)},
    )
    assert ex.te[0] == pytest.approx(r.te[0], abs=1e-7)
    np.testing.assert_allclose(ex.ye[0], r.ye[0], atol=1e-9)
    assert not f.inside(ex.ye)[0]


def _converging_field():
    """x-cells 0..4 move +x, 5..8 move -x; everything moves +y: a sliding face at x = 4.5."""
    shape = (9, 6, 3)
    ix, _, _ = np.meshgrid(*(np.arange(k) for k in shape), indexing="ij")
    vx = np.where(ix < 5, 1.0, -1.0)
    V = np.stack([vx, np.full(shape, 0.25), np.zeros(shape)], axis=-1)
    V = np.stack([V[..., c].reshape(-1, order="F") for c in range(3)], axis=1)
    return GridField([0, 0, 0], [1.0, 1.0, 1.0], shape, V, np.ones(V.shape[0], bool))


def test_converging_face_slides_filippov() -> None:
    f = _converging_field()
    y0 = np.array([[1.0, 0.0, 1.0]])
    t_out = np.linspace(0, 30, 301)
    r = f.crossing(t_out, y0)
    # Reaches x = 4.5 at t = 3.5, then slides along +y at 0.25 (Filippov: normal parts cancel).
    t_exit = 3.5 + ((6 - 0.5) - (0.0 + 3.5 * 0.25)) / 0.25
    assert r.te[0] == pytest.approx(t_exit, rel=1e-13) and not r.failed[0]
    later = t_out > 3.5
    k = r.n_out[0]
    np.testing.assert_allclose(r.y[0, :k][later[:k], 0], 4.5, rtol=0, atol=1e-14)
    # ode23 chatters across the face and approximates the same sliding motion, at a
    # cost of ~1/RelTol steps (6730 steps at 1e-4 vs 10 face crossings here).
    rtol = 1e-4
    o = ode23_batch(
        field_rhs(f),
        t_out,
        y0,
        {"RelTol": rtol, "AbsTol": 1e-7, "MaxStep": 0.1, "Events": field_exit_event(f)},
    )
    assert abs(o.te[0] - r.te[0]) <= 10 * rtol * t_out[-1]
    assert np.abs(o.y[0, :k] - r.y[0, :k]).max() <= 10 * rtol * np.abs(r.y[0, :k]).max() + 1e-7
    assert o.nsteps[0] > 100 * r.nsteps[0]


def test_start_outside_stays_and_start_index() -> None:
    f, p = tube_field()
    t_out = np.arange(20) / 300
    Y0 = np.stack([p["start"] + [0, 4.5e-4, 0], p["start"], p["start"]])
    r = f.crossing(t_out, Y0, start=[0, 0, 12])
    np.testing.assert_array_equal(r.y[0], np.tile(Y0[0], (20, 1)))
    assert np.isnan(r.te[0]) and r.n_out[0] == 20
    assert np.all(np.isnan(r.y[2, :12])) and np.array_equal(r.y[2, 12], Y0[2])
    # Bubble 2 from t_out[12] equals bubble 1 shifted in time (steady field).
    np.testing.assert_allclose(r.y[2, 12:], r.y[1, :8], rtol=0, atol=1e-15)


def test_edge_sliding_is_flagged() -> None:
    """Converging faces in x and y at once (a corner sink): stopped and flagged."""
    shape = (6, 6, 3)
    ix, iy, _ = np.meshgrid(*(np.arange(k) for k in shape), indexing="ij")
    vx, vy = np.where(ix < 3, 1.0, -1.0), np.where(iy < 3, 0.5, -0.5)
    V = np.stack([a.reshape(-1, order="F") for a in (vx, vy, np.zeros(shape))], axis=1)
    f = GridField([0, 0, 0], [1, 1, 1], shape, V, np.ones(V.shape[0], bool))
    r = f.crossing(np.linspace(0, 10, 11), np.array([[0.0, 0.0, 1.0]]))
    assert r.failed[0] and np.isnan(r.te[0])


# ---------------------------------------------------------------------------
# rk4_cfl
# ---------------------------------------------------------------------------


def _rotation(w=2.0):
    return lambda t, Y: np.stack([-w * Y[:, 1], w * Y[:, 0], np.zeros(len(Y))], axis=1)


def test_rk4_fourth_order_in_cfl() -> None:
    t_out = np.linspace(0, 3, 4)
    Y0 = np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 1.0]])
    exact = np.stack(
        [
            np.stack([np.cos(2 * t_out), np.sin(2 * t_out), 0 * t_out], 1),
            np.stack([-0.5 * np.sin(2 * t_out), 0.5 * np.cos(2 * t_out), 0 * t_out + 1], 1),
        ]
    )
    errs = [
        np.abs(rk4_cfl(_rotation(), t_out, Y0, cell_size=0.1, cfl=c).y - exact).max()
        for c in (0.4, 0.2)
    ]
    assert errs[0] / errs[1] == pytest.approx(16, rel=0.2)


def test_rk4_outputs_exactly_at_t_out_and_time_varying() -> None:
    fun = lambda t, Y: np.stack([np.cos(t), 0 * t, 0 * t], 1)  # noqa: E731  x = sin t
    t_out = np.array([0.0, 0.3, 0.31, 2.0, 5.0])
    r = rk4_cfl(fun, t_out, np.zeros((1, 3)), cell_size=0.05, cfl=0.5)
    np.testing.assert_allclose(r.y[0, :, 0], np.sin(t_out), atol=1e-5)
    r2 = rk4_cfl(fun, t_out[::-1], r.y[:, -1], cell_size=0.05, cfl=0.5)
    np.testing.assert_allclose(r2.y[0, -1], 0.0, atol=1e-5)


def test_rk4_exit_event_located() -> None:
    """Uniform flow leaving a ball: exit time from the event on the Hermite interpolant."""

    class Ball:
        time_range = (-np.inf, np.inf)

        def velocity(self, Y, t=0.0):
            return np.tile([1.0, 0.5, 0.0], (len(Y), 1))

        def inside(self, Y, t=0.0):
            return np.sum(np.atleast_2d(Y) ** 2, axis=1) < 1.0

    ball = Ball()
    Y0 = np.array([[0.0, 0.0, 0.0], [-0.5, 0.2, 0.1]])
    t_out = np.linspace(0, 4, 9)
    r = rk4_cfl(field_rhs(ball), t_out, Y0, cell_size=0.1, events=field_exit_event(ball))
    v = np.array([1.0, 0.5, 0.0])
    for i, y0 in enumerate(Y0):  # |y0 + v t| = 1
        a, b, c = v @ v, 2 * y0 @ v, y0 @ y0 - 1
        t_exit = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
        assert r.te[i] == pytest.approx(t_exit, rel=1e-12)
        assert r.n_out[i] == np.sum(t_out < t_exit)


def test_rk4_close_to_ode23_on_smooth_field() -> None:
    t_out = np.linspace(0, 5, 51)
    Y0 = np.array([[1.0, 0.0, 0.0], [0.3, -0.4, 2.0]])
    a = rk4_cfl(_rotation(1.3), t_out, Y0, cell_size=0.05).y
    b = ode23_batch(_rotation(1.3), t_out, Y0, {"RelTol": 1e-6, "AbsTol": 1e-9}).y
    assert np.abs(a - b).max() <= 10 * 1e-6 * 2 + 1e-9


def test_rk4_zero_velocity_and_max_step() -> None:
    fun = lambda t, Y: np.zeros_like(Y)  # noqa: E731
    r = rk4_cfl(fun, [0, 1, 2], np.ones((3, 3)), cell_size=1.0)
    assert np.all(r.nsteps == 2) and np.all(r.y == 1.0)
    r = rk4_cfl(fun, [0, 1, 2], np.ones((1, 3)), cell_size=1.0, max_step=0.25)
    assert r.nsteps[0] == 8


def test_argument_errors() -> None:
    f = uniform_box([1.0, 0, 0])
    with pytest.raises(ValueError, match="shape"):
        cell_crossing(
            f.cell_velocity, f.cell_inside, f.origin, f.spacing, f.shape, [0, 1], np.zeros((1, 2))
        )
    with pytest.raises(ValueError, match="cell_size"):
        rk4_cfl(_rotation(), [0, 1], np.zeros((1, 3)), cell_size=0)
    with pytest.raises(ValueError, match="terminal"):
        rk4_cfl(
            _rotation(),
            [0, 1],
            np.zeros((1, 3)),
            cell_size=1,
            events=lambda t, Y: (Y[:, :1], [0], [0]),
        )


def _field_from(shape, vfun, mask=None):
    ijk = np.stack(np.meshgrid(*(np.arange(k) for k in shape), indexing="ij"), axis=-1)
    V = vfun(ijk)
    Vf = np.stack([V[..., c].reshape(-1, order="F") for c in range(3)], axis=1)
    m = np.ones(Vf.shape[0], bool) if mask is None else mask(ijk).reshape(-1, order="F")
    return GridField([0, 0, 0], [1.0, 1.0, 1.0], shape, Vf, m)


def test_zero_time_vertex_cycle_is_stopped() -> None:
    """Velocities circling a vertex (+x, +y, -x, -y): stopped quickly, not after max_crossings."""

    def v(ijk):
        i, j = ijk[..., 0], ijk[..., 1]
        out = np.zeros(ijk.shape)
        out[..., 0] = np.where((i == 0) & (j == 0), 1.0, np.where((i == 1) & (j == 1), -1.0, 0))
        out[..., 1] = np.where((i == 1) & (j == 0), 1.0, np.where((i == 0) & (j == 1), -1.0, 0))
        return out

    f = _field_from((2, 2, 1), v)
    r = f.crossing([0, 10], np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 0.0]]))
    assert r.failed[0] and r.nsteps[0] < 100
    assert r.failed[1] and np.isnan(r.te).all()  # reaches the vertex at t = 0.5, then cycles


def test_slide_then_leave_face_into_B_and_exit() -> None:
    """Slide along x = 4.5 (as above) until the cells beyond y = 2.5 flow +x on both sides."""

    def v(ijk):
        i, j = ijk[..., 0], ijk[..., 1]
        vx = np.where(j >= 3, 1.0, np.where(i < 5, 1.0, -1.0))
        return np.stack([vx, np.full(i.shape, 0.25), np.zeros(i.shape)], axis=-1)

    f = _field_from((9, 6, 3), v)
    y0 = np.array([[1.0, 0.0, 1.0]])
    t_out = np.linspace(0, 20, 201)
    r = f.crossing(t_out, y0)
    # x = 4.5 at t = 3.5 (y = 0.875); slide to y = 2.5 at t = 10; then +x to x = 8.5 at t = 14.
    assert r.te[0] == pytest.approx(14.0, rel=1e-13) and not r.failed[0]
    np.testing.assert_allclose(r.ye[0], [8.5, 3.5, 1.0], rtol=1e-13)
    o = ode23_batch(
        field_rhs(f),
        t_out,
        y0,
        {"RelTol": 1e-5, "AbsTol": 1e-8, "MaxStep": 0.05, "Events": field_exit_event(f)},
    )
    assert abs(o.te[0] - r.te[0]) <= 10 * 1e-5 * 20
    k = min(r.n_out[0], o.n_out[0])
    assert np.abs(o.y[0, :k] - r.y[0, :k]).max() <= 10 * 1e-5 * 9 + 1e-8


def test_corner_crossing_goes_diagonal() -> None:
    f = uniform_box([1.0, 1.0, 0.0], shape=(4, 4, 1), spacing=(1.0, 1.0, 1.0))
    r = f.crossing(np.linspace(0, 10, 11), np.array([[0.0, 0.0, 0.0]]))
    assert r.te[0] == pytest.approx(3.5) and r.nsteps[0] == 4  # three vertices, then the exit
    np.testing.assert_allclose(r.ye[0], [3.5, 3.5, 0.0])


def test_exit_exactly_at_t_end_fires() -> None:
    f = uniform_box([1.0, 0.0, 0.0], shape=(4, 1, 1), spacing=(1.0, 1.0, 1.0))
    r = f.crossing([0.0, 1.0, 3.5], np.array([[0.0, 0.0, 0.0]]))
    assert r.te[0] == 3.5 and r.n_out[0] == 2


def test_rk4_step_limit_follows_speed_growth() -> None:
    """v = y from y0 = 1e-6: the start speed alone would allow one 20 s step (result 8e-3)."""
    fun = lambda t, Y: Y.copy()  # noqa: E731
    r = rk4_cfl(fun, [0.0, 20.0], np.full((1, 3), 1e-6), cell_size=1.0, cfl=0.25)
    assert r.y[0, -1, 0] == pytest.approx(1e-6 * np.exp(20.0), rel=1e-3)
    assert r.nfailed[0] > 0 and r.nsteps[0] < 5000


def test_rk4_slow_cell_next_to_fast_cell() -> None:
    """Shear layer: from a nearly still point, the step must not jump into the fast region."""
    fun = lambda t, Y: np.stack([np.tanh(50 * Y[:, 1]) + 1, 0 * t + 0.1, 0 * t], 1)  # noqa: E731
    y0 = np.array([[0.0, -0.3, 0.0]])
    t_out = np.array([0.0, 5.0])
    a = rk4_cfl(fun, t_out, y0, cell_size=0.02, cfl=0.25)
    b = ode23_batch(fun, t_out, y0, {"RelTol": 1e-9, "AbsTol": 1e-12})
    np.testing.assert_allclose(a.y[0, -1], b.y[0, -1], rtol=1e-4, atol=1e-6)


def test_field_without_time_range_is_time_varying() -> None:
    class Moving:
        def velocity(self, Y, t=0.0):
            return np.tile([t, 0.0, 0.0], (len(Y), 1))

        def inside(self, Y, t=0.0):
            return np.ones(len(Y), bool)

    r = rk4_cfl(field_rhs(Moving()), [0.0, 2.0], np.zeros((2, 3)), cell_size=0.1, start=[0, 0])
    np.testing.assert_allclose(r.y[:, -1, 0], 2.0, rtol=1e-12)  # x = t^2 / 2


def test_rk4_exit_with_zero_velocity_outside_does_not_crawl() -> None:
    """B-240: a field that is 0 outside the domain (every FlowField). Stages past the
    outlet see a velocity jump; the step control used to shrink the step towards zero
    instead of letting the exit event fire."""

    class Pipe:  # sheared flow in the slab x < 1, zero outside
        time_range = (-np.inf, np.inf)

        def inside(self, Y, t=0.0):
            return np.atleast_2d(Y)[:, 0] < 1.0

        def velocity(self, Y, t=0.0):
            Y = np.atleast_2d(Y)
            v = np.zeros_like(Y)
            v[:, 0] = 1.0 + 0.5 * Y[:, 1]
            v[~self.inside(Y)] = 0.0
            return v

    p = Pipe()
    Y0 = np.array([[0.0, 0.0, 0.0], [0.93, 0.4, 0.0], [0.5, -0.2, 0.0]])
    t_out = np.linspace(0.0, 2.0, 5)
    r = rk4_cfl(field_rhs(p), t_out, Y0, cell_size=0.1, events=field_exit_event(p), max_steps=500)
    assert not r.failed.any()
    assert np.all(r.nsteps <= 25) and np.all(r.nfailed <= 6)
    t_exit = (1.0 - Y0[:, 0]) / (1.0 + 0.5 * Y0[:, 1])
    # the crossing step follows the start velocity: O((cfl/4 cell)^2 * |dv/dy| ...) small
    np.testing.assert_allclose(r.te, t_exit, rtol=1e-6)
    np.testing.assert_allclose(r.ye[:, 0], 1.0, atol=1e-6)


def test_rk4_exit_accuracy_in_accelerating_flow() -> None:
    """B-240 fix, velocity varying along the path: exit time to O((cfl/4 cell)^2 L)."""

    class Slab:
        time_range = (-np.inf, np.inf)

        def inside(self, Y, t=0.0):
            return np.atleast_2d(Y)[:, 0] < 1.0

        def velocity(self, Y, t=0.0):
            Y = np.atleast_2d(Y)
            v = np.zeros_like(Y)
            v[:, 0] = np.where(self.inside(Y), 1.0 + 0.3 * Y[:, 0], 0.0)
            return v

    s = Slab()
    x0 = np.array([0.0, 0.37, 0.9])
    Y0 = np.column_stack([x0, np.zeros(3), np.zeros(3)])
    r = rk4_cfl(field_rhs(s), [0.0, 3.0], Y0, cell_size=0.1, events=field_exit_event(s))
    t_exit = np.log(1.3 / (1 + 0.3 * x0)) / 0.3
    np.testing.assert_allclose(r.te, t_exit, atol=3e-5)  # ~ (0.0125)^2 * 0.3 * 1.3 / 2
    assert np.all(r.nfailed <= 6)


def test_rk4_backward_exit_does_not_crawl() -> None:
    """B-240 fix integrating backwards (decreasing t_out): exit through x = 0."""

    class Slab:
        time_range = (-np.inf, np.inf)

        def inside(self, Y, t=0.0):
            return np.atleast_2d(Y)[:, 0] > 0.0

        def velocity(self, Y, t=0.0):
            Y = np.atleast_2d(Y)
            v = np.zeros_like(Y)
            v[:, 0] = np.where(self.inside(Y), 1.0 + 0.3 * Y[:, 0], 0.0)
            return v

    s = Slab()
    x0 = np.array([1.0, 0.4])
    Y0 = np.column_stack([x0, np.zeros(2), np.zeros(2)])
    r = rk4_cfl(field_rhs(s), [3.0, 0.0], Y0, cell_size=0.1, events=field_exit_event(s))
    t_exit = 3.0 - np.log(1 + 0.3 * x0) / 0.3  # x(t) back to 0
    np.testing.assert_allclose(r.te, t_exit, atol=3e-5)
    assert np.all(r.nfailed <= 6)
