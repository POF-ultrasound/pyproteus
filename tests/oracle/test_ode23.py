"""Oracle tests: ``pyproteus.numerics.ode23`` vs MATLAB R2025a ``ode23``, on solutions and events.

Parity policy as for ode45 (``tests/oracle/test_ode45.py``): same Bogacki–Shampine
3(2) pair and error control, not the same step sequence. Class D-13 per component,

    max_t |y_py - y_matlab| <= 10 * RelTol * max_t |y_matlab| + AbsTol

at ``tspan`` points (many-point ``tspan``) or at the final time (2-point
``tspan``). Event times: ``|te_py - te_m| <= 10 * RelTol * max(|te_m|, |t span|) + AbsTol``;
event states with the solution class. Smooth cases are also checked against an
independent reference (SciPy DOP853, ``rtol=1e-13``) with the same bound.

The voxel cases mimic PROTEUS' streamline module: nearest-voxel velocity field
(piecewise constant), ``MaxStep`` below a voxel transit, and an exit-vessel
event whose value is the voxel index (0 outside the vessel or grid).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from pyproteus.numerics import matlab_round, ode23, odeset
from tests import parity
from tests.oracle.helpers import col, from_matlab, row, to_matlab
from tests.oracle.test_ode45 import LAM9, assert_within_tol

# ---------------------------------------------------------------------------
# Problems (Python twins of tests/oracle/shims/ode23_run.m)
# ---------------------------------------------------------------------------


def voxel_case(wall_drift: float = 0.0) -> dict[str, Any]:
    """Tube along x on an odd, non-cubic grid: Poiseuille + swirl (+ radial drift)."""
    n = np.array([23, 11, 9])
    dx = np.array([1e-4, 0.8e-4, 1.1e-4])
    x0 = np.array([-0.3e-4, 0.0, 0.2e-4])
    _, iy, iz = np.meshgrid(*(np.arange(k) for k in n), indexing="ij")
    Y = x0[1] + iy * dx[1]
    Z = x0[2] + iz * dx[2]
    yc = x0[1] + 5 * dx[1]
    zc = x0[2] + 4 * dx[2]
    R = 3.6e-4
    r2 = (Y - yc) ** 2 + (Z - zc) ** 2
    mask = (r2 <= R**2).astype(float)
    vmax, w = 1e-2, 8.0
    vx = vmax * (1 - r2 / R**2) * mask
    vy = (-w * (Z - zc) + wall_drift * (Y - yc)) * mask
    vz = (w * (Y - yc) + wall_drift * (Z - zc)) * mask
    flat = lambda a: a.reshape(-1, order="F")  # noqa: E731
    return dict(
        n=n.astype(float),
        dx=dx,
        x0=x0,
        mask=flat(mask),
        vx=flat(vx),
        vy=flat(vy),
        vz=flat(vz),
        start=np.array([x0[0] + 1.3 * dx[0], yc + 0.7e-4, zc - 0.4e-4]),
    )


def voxel_index(y: np.ndarray, p: dict[str, Any]) -> int:
    """1-based linear index of the nearest voxel (MATLAB order), 0 outside the grid."""
    i = matlab_round((y - p["x0"]) / p["dx"]).astype(int) + 1
    n = p["n"].astype(int)
    if np.any((i < 1) | (i > n)):
        return 0
    return int(i[0] + n[0] * (i[1] - 1) + n[0] * n[1] * (i[2] - 1))


def py_rhs(name: str, p: dict[str, Any]):
    if name == "decay":
        lam = np.asarray(p["lam"], dtype=float).ravel()
        return lambda t, y: -lam * y
    if name == "rot":
        return lambda t, y: np.array([-p["w"] * y[1], p["w"] * y[0]])
    if name == "vdp":
        return lambda t, y: np.array([y[1], p["mu"] * (1 - y[0] ** 2) * y[1] - y[0]])
    if name == "scales":
        return lambda t, y: np.array(
            [-1e3 * (y[0] - np.cos(t)), 1e-6 * y[0] - 0.1 * y[1], y[0] * y[1] * 1e4]
        )
    if name == "const":
        v = np.asarray(p["v"], dtype=float).ravel()
        return lambda t, y: v.copy()
    if name == "voxel":

        def f(t, y):
            ind = voxel_index(y, p)
            if ind == 0 or p["mask"][ind - 1] == 0:
                return np.zeros(3)
            return np.array([p["vx"][ind - 1], p["vy"][ind - 1], p["vz"][ind - 1]])

        return f
    raise KeyError(name)


def py_events(name: str, p: dict[str, Any]):
    if name == "":
        return None
    if name == "level":
        c = np.asarray(p["ec"], dtype=int).ravel() - 1
        lev = np.asarray(p["el"], dtype=float).ravel()
        return lambda t, y: (y[c] - lev, p["eterm"], p["edir"])
    if name == "step":
        c = np.asarray(p["ec"], dtype=int).ravel() - 1
        lev = np.asarray(p["el"], dtype=float).ravel()
        return lambda t, y: ((y[c] > lev).astype(float), p["eterm"], p["edir"])
    if name == "voxel":

        def ev(t, y):
            ind = voxel_index(y, p)
            m = 0.0 if ind == 0 else p["mask"][ind - 1] * ind
            return np.array([m, m, m]), np.ones(3), np.zeros(3)

        return ev
    raise KeyError(name)


# ---------------------------------------------------------------------------
# MATLAB side
# ---------------------------------------------------------------------------


def _mparams(p: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in p.items():
        if k == "start":
            continue
        out[k] = to_matlab(col(np.atleast_1d(np.asarray(v, dtype=float))))
    return out or {"none": 0.0}


def _mopts(opts: dict[str, Any]) -> list[Any]:
    cell: list[Any] = []
    for k, v in opts.items():
        cell.append(k)
        if isinstance(v, np.ndarray | list):
            cell.append(to_matlab(col(np.asarray(v, dtype=float))))
        else:
            cell.append(v if isinstance(v, str) else float(v))
    return cell


def matlab_solve(eng, rhs, tspan, y0, opts, p, ev=""):
    n = len(y0)
    t, y, te, ye, ie = eng.ode23_run(
        rhs,
        to_matlab(row(np.asarray(tspan, dtype=float))),
        to_matlab(col(np.asarray(y0, dtype=float))),
        _mopts(opts),
        _mparams(p),
        ev,
        nargout=5,
    )
    return (
        from_matlab(t).ravel(),
        from_matlab(y).reshape(-1, n),
        from_matlab(te).ravel(),
        from_matlab(ye).reshape(-1, n),
        from_matlab(ie).ravel().astype(int) - 1,
    )


def py_solve(rhs, tspan, y0, opts, p, ev=""):
    o = dict(opts)
    e = py_events(ev, p)
    if e is not None:
        o["Events"] = e
    return ode23(py_rhs(rhs, p), tspan, y0, odeset(**o))


def reference(fun, tspan, y0):
    tspan = np.asarray(tspan, dtype=float)
    t_eval = tspan if tspan.size > 2 else tspan[-1:]
    sol = solve_ivp(
        fun,
        (tspan[0], tspan[-1]),
        np.asarray(y0, dtype=float),
        method="DOP853",
        t_eval=t_eval,
        rtol=1e-13,
        atol=1e-15,
    )
    assert sol.success, sol.message
    return sol.t, sol.y.T


def _check(r_t, r_y, tm, ym, tspan, opts, label) -> None:
    rtol = opts.get("RelTol", 1e-3)
    atol = opts.get("AbsTol", 1e-6)
    if len(tspan) > 2:
        np.testing.assert_array_equal(r_t, tm)
        assert_within_tol(r_y, ym, rtol, atol, label)
    else:
        assert r_t[-1] == tm[-1] == tspan[-1]
        assert_within_tol(r_y[-1:], ym[-1:], rtol, atol, label + " (final value)")


def _check_time(a, b, tspan, opts, label) -> None:
    rtol = opts.get("RelTol", 1e-3)
    atol = float(np.max(opts.get("AbsTol", 1e-6)))
    scale = max(np.max(np.abs(tspan)), abs(tspan[-1] - tspan[0]))
    a, b = np.atleast_1d(a), np.atleast_1d(b)
    assert a.shape == b.shape, f"{label}: {a} vs {b}"
    bound = 10 * rtol * scale + atol
    parity.bounded(np.abs(a - b), bound, "test_ode23:210")
    assert np.all(np.abs(a - b) <= bound), f"{label}: {a} vs {b} (bound {bound:.3g})"


# ---------------------------------------------------------------------------
# Solutions without events
# ---------------------------------------------------------------------------

# (id, rhs, tspan, y0, options, params)
CASES = [
    ("decay-default", "decay", [0, 1], [1.0], {}, {"lam": np.array([1.0])}),
    ("decay9-refine4", "decay", [0, 1], np.ones(9), {"Refine": 4, "RelTol": 1e-4}, {"lam": LAM9}),
    (
        "decay9-tspan",
        "decay",
        np.linspace(0, 3, 301),
        np.ones(9),
        {"RelTol": 1e-6, "AbsTol": 1e-6, "InitialStep": 1e-9},
        {"lam": LAM9},
    ),
    (
        "decay5-backward",
        "decay",
        np.linspace(1, -0.5, 41),
        np.ones(5),
        {"RelTol": 1e-5, "AbsTol": 1e-8},
        {"lam": LAM9[:5]},
    ),
    ("decay3-backward-2pt", "decay", [1, -2], [1, 2, 3.0], {"RelTol": 1e-4}, {"lam": LAM9[:3]}),
    (
        "maxstep-abstol-vector",
        "decay",
        np.linspace(0, 4, 81),
        [1, 1e-3, 5],
        {"MaxStep": 0.05, "AbsTol": [1e-6, 1e-9, 1e-4], "RelTol": 1e-5},
        {"lam": LAM9[:3]},
    ),
    (
        "normcontrol",
        "decay",
        np.linspace(0, 4, 41),
        [1, 1e-3, 5],
        {"NormControl": "on", "RelTol": 1e-5},
        {"lam": LAM9[:3]},
    ),
    (
        "rotation",
        "rot",
        np.linspace(0, 1, 977),
        [1.0, 0.0],
        {"RelTol": 1e-6, "AbsTol": 1e-6},
        {"w": 6.0},
    ),
    ("tspan-sparse", "rot", [0, 1e-3, 0.5, 3], [1.0, 0.0], {"RelTol": 1e-6}, {"w": 3.0}),
    (
        "vdp-mu1",
        "vdp",
        np.linspace(0, 20, 401),
        [2.0, 0.0],
        {"RelTol": 1e-6, "AbsTol": 1e-8},
        {"mu": 1.0},
    ),
    ("vdp-mu5-2pt", "vdp", [0, 6], [2.0, 0.0], {"RelTol": 1e-6, "AbsTol": 1e-8}, {"mu": 5.0}),
    # Stiff-ish: |lambda| = 1e3 over 3 s, step size bounded by stability.
    (
        "scales-stiffish",
        "scales",
        np.linspace(0, 3, 301),
        [0, 1e-3, 1e-5],
        {"RelTol": 1e-5, "AbsTol": 1e-6},
        {},
    ),
    ("vdp-mu30-stiffish-2pt", "vdp", [0, 3], [2.0, 0.0], {"RelTol": 1e-5}, {"mu": 30.0}),
]


@pytest.mark.parametrize(
    ("rhs", "tspan", "y0", "opts", "p"), [c[1:] for c in CASES], ids=[c[0] for c in CASES]
)
def test_solution_matches_matlab(matlab_engine, rhs, tspan, y0, opts, p) -> None:
    tm, ym, te, _, _ = matlab_solve(matlab_engine, rhs, tspan, y0, opts, p)
    assert te.size == 0
    r = py_solve(rhs, tspan, y0, opts, p)
    _check(r.t, r.y, tm, ym, tspan, opts, "pyproteus vs MATLAB")
    ref_t, ref_y = reference(py_rhs(rhs, p), tspan, y0)
    if len(tspan) == 2:
        _check(r.t[-1:], r.y[-1:], ref_t, ref_y, tspan, opts, "pyproteus vs reference")
        _check(tm[-1:], ym[-1:], ref_t, ref_y, tspan, opts, "MATLAB vs reference")
    else:
        _check(r.t, r.y, ref_t, ref_y, tspan, opts, "pyproteus vs reference")
        _check(tm, ym, ref_t, ref_y, tspan, opts, "MATLAB vs reference")


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

_VOX = voxel_case()
_VOX_WALL = voxel_case(wall_drift=6.0)
_VOX_T = np.arange(150) / 300  # frame times (0:N-1)/frameRate, as in generate_streamlines

# (id, rhs, tspan, y0, options, params, event)
EVENT_CASES = [
    (
        "rot-terminal-down-tspan",
        "rot",
        np.linspace(0, 2, 41),
        [1.0, 0.0],
        {"RelTol": 1e-5, "AbsTol": 1e-8},
        dict(w=2.0, ec=[1], el=[0.5], eterm=[1], edir=[-1]),
        "level",
    ),
    (
        "rot-nonterminal-up-2pt",
        "rot",
        [0, 10],
        [1.0, 0.0],
        {"RelTol": 1e-6, "AbsTol": 1e-9},
        dict(w=2.0, ec=[2], el=[0.25], eterm=[0], edir=[1]),
        "level",
    ),
    (
        "rot-two-components",
        "rot",
        np.linspace(0, 6, 61),
        [1.0, 0.0],
        {"RelTol": 1e-5, "AbsTol": 1e-8},
        dict(w=1.5, ec=[1, 2], el=[0.0, -0.9], eterm=[0, 1], edir=[0, -1]),
        "level",
    ),
    (
        "decay-backward-terminal-up",
        "decay",
        np.linspace(0, -3, 31),
        [1.0, 2.0],
        {"RelTol": 1e-5, "AbsTol": 1e-8},
        dict(lam=[1.0, 0.5], ec=[1], el=[4.0], eterm=[1], edir=[1]),
        "level",
    ),
    (
        "decay-backward-direction-filtered",
        "decay",
        [0, -2],
        [1.0],
        {"RelTol": 1e-4},
        dict(lam=[1.0], ec=[1], el=[3.0], eterm=[1], edir=[-1]),
        "level",
    ),
    (
        "step-event-const-2pt",
        "const",
        [0, 2],
        [1.0, 0.0],
        {},
        dict(v=[-1.0, 0.5], ec=[1], el=[0.37], eterm=[1], edir=[0]),
        "step",
    ),
    (
        "step-event-backward-tspan",
        "const",
        np.linspace(0, -2, 11),
        [1.0, 0.0],
        {"MaxStep": 0.03},
        dict(v=[-1.0, 0.5], ec=[1], el=[2.21], eterm=[1], edir=[0]),
        "step",
    ),
    # A terminal event inside the first step stops (only leaving a zero at t0 does not).
    (
        "terminal-in-first-step",
        "const",
        np.linspace(0, 2, 9),
        [1.0, 0.0],
        {"InitialStep": 0.1},
        dict(v=[-1.0, 0.5], ec=[1, 1], el=[0.95, 0.4], eterm=[1, 1], edir=[0, 0]),
        "level",
    ),
    # Event function zero at t0: the 0 -> - change fires in the first step.
    (
        "zero-at-t0",
        "const",
        [0, 1],
        [1.0, 0.0],
        {"InitialStep": 0.1},
        dict(v=[-1.0, 0.5], ec=[1], el=[1.0], eterm=[1], edir=[0]),
        "level",
    ),
    (
        "refine4-terminal-2pt",
        "rot",
        [0, 3],
        [1.0, 0.0],
        {"Refine": 4, "RelTol": 1e-5},
        dict(w=2.0, ec=[1], el=[0.5], eterm=[1], edir=[-1]),
        "level",
    ),
    # Terminal event exactly at a tspan point, and exactly at tfinal.
    (
        "terminal-at-tspan-point",
        "const",
        np.linspace(0, 1, 11),
        [1.0, 0.0],
        {},
        dict(v=[-1.0, 0.5], ec=[1], el=[0.5], eterm=[1], edir=[0]),
        "level",
    ),
    (
        "terminal-at-tfinal",
        "const",
        np.linspace(0, 0.5, 6),
        [1.0, 0.0],
        {},
        dict(v=[-1.0, 0.5], ec=[1], el=[0.5], eterm=[1], edir=[0]),
        "level",
    ),
    (
        "voxel-exit-end-tspan",
        "voxel",
        _VOX_T,
        _VOX["start"],
        {"MaxStep": 0.5 * 1e-4 / 1e-2},
        _VOX,
        "voxel",
    ),
    (
        "voxel-exit-wall-2pt",
        "voxel",
        [0, 0.5],
        _VOX_WALL["start"],
        {"MaxStep": 0.5 * 1e-4 / 1e-2},
        _VOX_WALL,
        "voxel",
    ),
]


@pytest.mark.parametrize(
    ("rhs", "tspan", "y0", "opts", "p", "ev"),
    [c[1:] for c in EVENT_CASES],
    ids=[c[0] for c in EVENT_CASES],
)
def test_events_match_matlab(matlab_engine, rhs, tspan, y0, opts, p, ev) -> None:
    tm, ym, te_m, ye_m, ie_m = matlab_solve(matlab_engine, rhs, tspan, y0, opts, p, ev)
    r = py_solve(rhs, tspan, y0, opts, p, ev)
    np.testing.assert_array_equal(r.ie, ie_m)
    _check_time(r.te, te_m, tspan, opts, "event times")
    if te_m.size:
        assert_within_tol(r.ye, ye_m, opts.get("RelTol", 1e-3), opts.get("AbsTol", 1e-6), "ye")
    terminal = np.atleast_1d(p.get("eterm", [1]))
    stopped_m = (
        te_m.size > 0 and tm[-1] == te_m[-1] and bool(terminal[min(ie_m[-1], terminal.size - 1)])
    )
    assert r.stopped == stopped_m
    if ev == "voxel":
        # PROTEUS-like guards: same exit voxel, exit time within a quarter voxel transit.
        assert voxel_index(r.ye[-1], p) == voxel_index(ye_m[-1], p)
        transit = np.min(p["dx"]) / np.max(np.abs(p["vx"]))
        assert abs(r.te[-1] - te_m[-1]) < 0.25 * transit
    if len(tspan) > 2:
        if stopped_m:
            # tspan points before the event, then the event point.
            np.testing.assert_array_equal(r.t[:-1], tm[:-1])
            assert r.t[-1] == r.te[-1] and tm[-1] == te_m[-1]
            np.testing.assert_array_equal(r.y[-1], r.ye[-1])
            assert_within_tol(
                r.y[:-1], ym[:-1], opts.get("RelTol", 1e-3), opts.get("AbsTol", 1e-6), "y"
            )
        else:
            _check(r.t, r.y, tm, ym, tspan, opts, "pyproteus vs MATLAB")
    else:
        assert r.t[-1] == (r.te[-1] if stopped_m else tspan[-1])
        assert_within_tol(
            r.y[-1:], ym[-1:], opts.get("RelTol", 1e-3), opts.get("AbsTol", 1e-6), "final"
        )


def test_voxel_streamline_restart_like_generate_streamlines(matlab_engine) -> None:
    """generate_streamlines loop: integrate, keep the tspan hits, restart after the exit."""
    p = _VOX
    opts = {"MaxStep": 0.5 * 1e-4 / 1e-2}
    acq = _VOX_T
    tspan = acq
    starts = [p["start"], p["start"] + np.array([0, -1e-4, 0.5e-4])]
    for k in range(2):
        tm, _, te_m, _, _ = matlab_solve(matlab_engine, "voxel", tspan, starts[k], opts, p, "voxel")
        r = py_solve("voxel", tspan, starts[k], opts, p, "voxel")
        assert te_m.size == 3 and r.te.size == 3  # one per component
        hits_m = np.intersect1d(tm, acq)
        hits_p = np.intersect1d(r.t, acq)
        np.testing.assert_array_equal(hits_p, hits_m)
        nxt = np.flatnonzero(acq > r.t[-1])
        nxt_m = np.flatnonzero(acq > tm[-1])
        np.testing.assert_array_equal(nxt, nxt_m)
        tspan = acq[nxt[0] :]


def test_voxel_streamline_edge_restarts(matlab_engine) -> None:
    """2-entry remaining tspan (per-step output) and a start outside the vessel (g = 0 at t0)."""
    p = _VOX
    opts = {"MaxStep": 0.5 * 1e-4 / 1e-2}
    acq = _VOX_T
    inside = p["start"]
    outside = p["start"] + np.array([0.0, 4.5e-4, 0.0])
    for tspan, y0 in ((acq[-2:], inside), (acq[-20:], outside), (acq[:2], outside)):
        tm, ym, te_m, _, _ = matlab_solve(matlab_engine, "voxel", tspan, y0, opts, p, "voxel")
        r = py_solve("voxel", tspan, y0, opts, p, "voxel")
        np.testing.assert_array_equal(r.te.size, te_m.size)
        hits_m, im, _ = np.intersect1d(tm, tspan, return_indices=True)
        hits_p, ip, _ = np.intersect1d(r.t, tspan, return_indices=True)
        np.testing.assert_array_equal(hits_p, hits_m)
        assert_within_tol(r.y[ip], ym[im], 1e-3, 1e-6, "positions at tspan hits")
