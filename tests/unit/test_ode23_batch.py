"""``ode23_batch``: per-system results equal ``ode23`` on each system alone (no MATLAB)."""

from __future__ import annotations

import numpy as np
import pytest

from pyproteus.numerics import ode23, ode23_batch, odeset
from tests.oracle.test_ode23 import py_events, py_rhs, voxel_case


def _single(fun_row, t_out, y0, start, opts):
    """ode23 on one system, from t_out[start], output on the rest of t_out."""
    tspan = t_out[start:]
    return ode23(fun_row, tspan, y0, odeset(**opts))


def _batch_fun(fun_row):
    return lambda t, Y: np.stack([fun_row(ti, yi) for ti, yi in zip(t, Y, strict=True)])


def _batch_events(ev_row):
    def ev(t, Y):
        out = [ev_row(ti, yi) for ti, yi in zip(t, Y, strict=True)]
        return np.stack([np.atleast_1d(np.asarray(o[0], float)) for o in out]), out[0][1], out[0][2]

    return ev


def _compare(fun_row, ev_row, t_out, Y0, start, opts, tol=1e-12):
    b_opts = dict(opts)
    if ev_row is not None:
        b_opts["Events"] = _batch_events(ev_row)
    res = ode23_batch(_batch_fun(fun_row), t_out, Y0, b_opts, start=start)
    for i in range(Y0.shape[0]):
        s_opts = dict(opts)
        if ev_row is not None:
            s_opts["Events"] = ev_row
        r = _single(fun_row, t_out, Y0[i], start[i], s_opts)
        # Keep the tspan hits (a 2-point tspan outputs every step), as
        # generate_streamlines does with intersect(t, acquisitionTimes).
        body = slice(0, r.t.size - 1) if r.stopped else slice(0, r.t.size)
        keep = np.isin(r.t[body], t_out[start[i] :])
        n_tspan = int(keep.sum())
        filled = res.y[i, start[i] : start[i] + n_tspan]
        np.testing.assert_allclose(filled, r.y[body][keep], rtol=tol, atol=tol * 1e-3)
        assert res.n_out[i] == start[i] + n_tspan
        assert np.all(np.isnan(res.y[i, res.n_out[i] :]))
        if r.stopped:
            assert res.te[i] == pytest.approx(r.te[-1], rel=tol, abs=1e-15)
            np.testing.assert_allclose(res.ye[i], r.ye[-1], rtol=tol, atol=tol * 1e-3)
            assert res.ie[i] == r.ie[r.te == r.te[-1]][0]
        else:
            assert np.isnan(res.te[i]) and res.ie[i] == -1
        assert res.nsteps[i] == r.stats.nsteps
    return res


def test_matches_single_smooth_forward_and_backward() -> None:
    rot = py_rhs("rot", {"w": 3.0})
    Y0 = np.array([[1.0, 0.0], [0.3, -2.0], [0.0, 1e-3]])
    opts = {"RelTol": 1e-6, "AbsTol": 1e-9}
    for t_out in (np.linspace(0, 4, 41), np.linspace(0, -4, 41)):
        _compare(rot, None, t_out, Y0, np.array([0, 5, 38]), opts)


def test_matches_single_with_events_and_starts() -> None:
    rot = py_rhs("rot", {"w": 2.0})
    ev = py_events("level", dict(ec=[1, 2], el=[0.5, -0.9], eterm=[1, 1], edir=[-1, 0]))
    Y0 = np.array([[1.0, 0.0], [0.2, 0.9], [-1.0, 0.0], [1.0, 0.0]])
    _compare(rot, ev, np.linspace(0, 6, 61), Y0, np.array([0, 3, 10, 59]), {"RelTol": 1e-5})


def test_voxel_streamlines_match_single() -> None:
    p = voxel_case()
    f, ev = py_rhs("voxel", p), py_events("voxel", p)
    rng = np.random.default_rng(1)
    Y0 = p["start"] + rng.uniform(-0.6e-4, 0.6e-4, (6, 3))
    t_out = np.arange(150) / 300
    _compare(f, ev, t_out, Y0, np.array([0, 0, 7, 20, 33, 140]), {"MaxStep": 0.005}, tol=1e-9)


def test_batch_independence() -> None:
    """A system's result does not depend on the other systems of the batch."""
    rot = py_rhs("rot", {"w": 3.0})
    fun = _batch_fun(rot)
    Y0 = np.array([[1.0, 0.0], [5.0, -2.0], [1e-3, 1e-3]])
    t_out = np.linspace(0, 3, 31)
    alone = ode23_batch(fun, t_out, Y0[:1]).y[0]
    together = ode23_batch(fun, t_out, Y0).y[0]
    np.testing.assert_array_equal(alone, together)


def test_vectorised_fun_called_per_stage_not_per_system() -> None:
    calls = []

    def fun(t, Y):
        calls.append(len(t))
        return -Y

    res = ode23_batch(fun, [0, 1], np.ones((50, 3)))
    assert max(calls) == 50 and len(calls) == res.nfevals
    np.testing.assert_allclose(res.y[:, -1], np.exp(-1), rtol=1e-2)


def test_nonterminal_events_rejected_and_bad_args() -> None:
    fun = lambda t, Y: -Y  # noqa: E731
    with pytest.raises(ValueError, match="terminal"):
        ode23_batch(fun, [0, 1], np.ones((2, 1)), {"Events": lambda t, Y: (Y, [0], [0])})
    with pytest.raises(ValueError, match="start"):
        ode23_batch(fun, [0, 1], np.ones((2, 1)), start=[0, 2])
    with pytest.raises(ValueError, match="unsupported"):
        ode23_batch(fun, [0, 1], np.ones((2, 1)), {"Refine": 2})
