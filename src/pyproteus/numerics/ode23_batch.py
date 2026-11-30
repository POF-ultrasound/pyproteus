"""``ode23`` vectorised over many independent systems, each with its own step control.

For M4 streamlines and later flow fields (one bubble = one system of ``m = 3``
position equations): the right-hand side ``fun(t, Y)`` is evaluated once per
stage for all still-active systems (``t`` shape ``(k,)``, ``Y`` shape
``(k, m)``), which matches a flow-field interface ``velocity(points, t)``.
Every system has its own time, step size, error test, accept/reject decision
and terminal event, so a system's result does not depend on the batch (unlike
a stacked system, where all systems would share steps and one terminal event
would stop all).

Same method and choices as :func:`pyproteus.numerics.ode23` (Bogacki–Shampine
3(2), cubic Hermite interpolant, max-norm error test against ``RelTol``,
controller ``0.8 (RelTol/err)^(1/3)`` in [0.2, 10], at most 1 right after a
rejection, landing rule, starting step from Hairer et al. §II.4, event
semantics of B-200). Differences, by design:

- one output grid ``t_out`` shared by all systems; system ``i`` starts at
  ``t_out[start[i]]`` (generate_streamlines restarts a bubble at the first
  acquisition time after the previous one left the vessel);
- events are terminal only (``isterminal`` must be all true): an event stops
  that system; ``te``/``ye``/``ie`` hold its first terminal event. A component
  exactly zero at the system's start is ignored until it becomes nonzero
  (``ode23`` reports that change as a nonterminal event and carries on: the
  trajectory is the same);
- a system whose error test fails at the smallest step stops and is reported
  in ``failed`` (no warning per system).

Sums run elementwise in a fixed order, so the result does not depend on the
other systems of the batch.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .ode23 import _EXPO, _SAFETY
from .ode45 import _EPS, _FACMAX, _FACMIN

__all__ = ["BatchEventResult", "ode23_batch"]

_KNOWN_BATCH = {"RelTol", "AbsTol", "MaxStep", "InitialStep", "Events"}

#: ``events(t, Y) -> (values (k, ne), isterminal (ne,), direction (ne,))``.
BatchEventFcn = Callable[[np.ndarray, np.ndarray], tuple[ArrayLike, ArrayLike, ArrayLike]]


@dataclass
class BatchEventResult:
    """Result of :func:`ode23_batch`.

    ``y[i, j]`` is system ``i`` at ``t_out[j]``: NaN before its start and after
    its terminal event (or failure). ``te[i]`` (NaN if none), ``ye[i]``,
    ``ie[i]`` (first event component, 0-based; -1 if none) describe the
    terminal event; ``n_out[i]`` is one past the last filled output index.
    """

    y: np.ndarray
    te: np.ndarray
    ye: np.ndarray
    ie: np.ndarray
    n_out: np.ndarray
    failed: np.ndarray
    nsteps: np.ndarray
    nfailed: np.ndarray
    nfevals: int = 0  # RHS calls (each for the whole active batch)


def _hermite(y, yn, f0, f1, h, th):
    th = th[:, None]
    th2 = th * th
    th3 = th2 * th
    return (
        (2 * th3 - 3 * th2 + 1) * y
        + (th3 - 2 * th2 + th) * (h[:, None] * f0)
        + (-2 * th3 + 3 * th2) * yn
        + (th3 - th2) * (h[:, None] * f1)
    )


def _crossed(g_left, g_right, direction, armed):
    change = np.sign(g_right) - np.sign(g_left)
    return (change != 0) & (direction * change >= 0) & armed


def _rms(v, sc):
    return np.sqrt(np.mean((v / sc) ** 2, axis=1))


def ode23_batch(
    fun: Callable[[np.ndarray, np.ndarray], ArrayLike],
    t_out: ArrayLike,
    Y0: ArrayLike,
    options: Mapping[str, Any] | None = None,
    start: ArrayLike | None = None,
) -> BatchEventResult:
    """Integrate ``N`` independent systems ``dY/dt = fun(t, Y)`` with output at ``t_out``.

    Parameters
    ----------
    fun
        ``fun(t, Y) -> dY`` with ``t`` shape ``(k,)`` and ``Y`` shape ``(k, m)``
        for the ``k`` active systems (any time dependence is allowed).
    t_out
        Output times, strictly monotone (decreasing: backward integration),
        at least 2 entries.
    Y0
        Initial states, shape ``(N, m)``; system ``i`` starts at ``t_out[start[i]]``.
    options
        ``RelTol`` (1e-3), ``AbsTol`` (1e-6, scalar or ``(m,)``), ``MaxStep``
        (default per system a tenth of ``|t_out[-1] - t_out[start]|``, as
        ``ode23`` on ``t_out[start:]``; scalar or ``(N,)``),
        ``InitialStep`` (automatic; scalar or ``(N,)``), ``Events``
        (terminal only).
    start
        Start index into ``t_out`` per system (default 0). A system starting
        at the last output time is not integrated.
    """
    opts = dict(options or {})
    unknown = set(opts) - _KNOWN_BATCH
    if unknown:
        raise ValueError(f"unsupported ode23_batch options: {sorted(unknown)}")
    t_out = np.asarray(t_out, dtype=np.float64).reshape(-1)
    M = t_out.size
    if M < 2 or not np.all(np.isfinite(t_out)):
        raise ValueError("t_out must have at least 2 finite entries")
    sign = 1.0 if t_out[-1] > t_out[0] else -1.0
    if np.any(sign * np.diff(t_out) <= 0):
        raise ValueError("t_out must be strictly increasing or strictly decreasing")
    Y0 = np.asarray(Y0, dtype=np.float64)
    if Y0.ndim != 2:
        raise ValueError("Y0 must have shape (N, m)")
    N, m = Y0.shape
    start_idx = np.zeros(N, dtype=np.intp) if start is None else np.asarray(start, dtype=np.intp)
    if start_idx.shape != (N,) or np.any((start_idx < 0) | (start_idx >= M)):
        raise ValueError("start must have one index into t_out per system")

    rtol = float(opts.get("RelTol", 1e-3))
    atol = np.broadcast_to(np.asarray(opts.get("AbsTol", 1e-6), dtype=np.float64), (m,)).copy()
    if rtol <= 10 * _EPS or np.any(atol <= 0):
        raise ValueError("RelTol must exceed 10*eps and AbsTol must be positive")
    floor = atol / rtol
    t_end = float(t_out[-1])
    span_sys = np.abs(t_end - t_out[start_idx])
    # Default MaxStep per system: a tenth of its own span, as ode23 on t_out[start:].
    max_step = np.broadcast_to(
        np.asarray(opts.get("MaxStep", 0.1 * span_sys), dtype=np.float64), (N,)
    ).copy()
    max_step[span_sys == 0] = 1.0  # not integrated
    if np.any(max_step <= 0):
        raise ValueError("MaxStep must be positive")
    events: BatchEventFcn | None = opts.get("Events")

    nfevals = 0

    def rhs(t, Y):
        nonlocal nfevals
        nfevals += 1
        out = np.asarray(fun(t, Y), dtype=np.float64)
        if out.shape != Y.shape:
            raise ValueError(f"fun returned shape {out.shape}, expected {Y.shape}")
        return out

    y_out = np.full((N, M, m), np.nan)
    y_out[np.arange(N), start_idx] = Y0
    n_out = start_idx + 1
    te = np.full(N, np.nan)
    ye = np.full((N, m), np.nan)
    ie = np.full(N, -1, dtype=np.intp)
    failed = np.zeros(N, dtype=bool)
    nsteps = np.zeros(N, dtype=np.int64)
    nfailed = np.zeros(N, dtype=np.int64)

    act = np.flatnonzero(start_idx < M - 1)
    t = t_out[start_idx].astype(np.float64)
    y = Y0.copy()
    span = np.abs(t_end - t)
    if act.size == 0:
        return BatchEventResult(y_out, te, ye, ie, n_out, failed, nsteps, nfailed, nfevals)
    if np.any(max_step[act] <= 10 * _EPS * np.maximum(np.abs(t[act]), span[act])):
        raise ValueError("MaxStep is below the smallest representable step on t_out")
    f0 = np.zeros((N, m))
    f0[act] = rhs(t[act], y[act])

    # Starting step (Hairer, Nørsett & Wanner §II.4, exponent 1/3), as ode23.
    step = np.zeros(N)
    if opts.get("InitialStep") is not None:
        step[:] = np.broadcast_to(np.asarray(opts["InitialStep"], dtype=np.float64), (N,))
        if np.any(step[act] <= 0):
            raise ValueError("InitialStep must be positive")
    else:
        a = act
        sc = atol + np.abs(y[a]) * rtol
        d0, d1 = _rms(y[a], sc), _rms(f0[a], sc)
        with np.errstate(divide="ignore", invalid="ignore"):
            h0 = np.where((d0 < 1e-5) | (d1 < 1e-5), 1e-6, 0.01 * d0 / d1)
        h0 = np.minimum(np.minimum(h0, max_step[a]), span[a])
        k1 = rhs(t[a] + sign * h0, y[a] + (sign * h0)[:, None] * f0[a])
        d2 = _rms(k1 - f0[a], sc) / h0
        dm = np.maximum(d1, d2)
        with np.errstate(divide="ignore"):
            h1 = np.where(dm <= 1e-15, np.maximum(1e-6, h0 * 1e-3), (0.01 / dm) ** _EXPO)
        st = np.minimum(100 * h0, h1)
        bad = ~(np.isfinite(d1) & np.isfinite(d2))
        st = np.where(bad, h0, st)
        st = np.where(~np.all(np.isfinite(f0[a]), axis=1), max_step[a], st)
        step[a] = st
    hmin_all = 10 * _EPS * np.maximum(np.abs(t), span)
    step = np.minimum(np.minimum(np.maximum(step, hmin_all), max_step), np.maximum(span, 0))

    if events is not None:
        v, term, direc = events(t[act], y[act].copy())
        v = np.asarray(v, dtype=np.float64)
        ne = v.shape[1]
        if not np.all(np.broadcast_to(np.asarray(term).reshape(-1) != 0, (ne,))):
            raise ValueError("ode23_batch supports terminal events only")
        ev_dir = np.broadcast_to(np.sign(np.asarray(direc, dtype=float).reshape(-1)), (ne,))
        g_prev = np.zeros((N, ne))
        g_prev[act] = v
        armed = np.zeros((N, ne), dtype=bool)
        armed[act] = v != 0

        def g_eval(tq, yq):
            return np.asarray(events(tq, yq)[0], dtype=np.float64).reshape(tq.size, ne)

    rejected = np.zeros(N, dtype=bool)
    while act.size:
        ta, ya, fa = t[act], y[act], f0[act]
        hmin = 10 * _EPS * np.maximum(np.abs(ta), span[act])
        st = np.minimum(max_step[act], np.maximum(hmin, step[act]))
        rem = np.abs(t_end - ta)
        last = ((1.01 * st >= rem) & (rem <= max_step[act])) | (rem - st <= hmin)
        st = np.where(last, rem, st)
        h = sign * st
        k2 = rhs(ta + 0.5 * h, ya + (0.5 * h)[:, None] * fa)
        k3 = rhs(ta + 0.75 * h, ya + (0.75 * h)[:, None] * k2)
        tn = np.where(last, t_end, ta + h)
        h = tn - ta
        yn = ya + h[:, None] * ((2 / 9) * fa + (1 / 3) * k2 + (4 / 9) * k3)
        k4 = rhs(tn, yn)
        est = np.abs(h)[:, None] * (
            (2 / 9 - 7 / 24) * fa + (1 / 3 - 1 / 4) * k2 + (4 / 9 - 1 / 3) * k3 + (-1 / 8) * k4
        )
        den = np.maximum(np.maximum(np.abs(ya), np.abs(yn)), floor)
        err = np.max(np.abs(est) / den, axis=1)
        ok = err <= rtol

        # Rejections: shrink, or stop at the smallest step.
        rj = ~ok
        if rj.any():
            idx = act[rj]
            nfailed[idx] += 1
            dead = st[rj] <= hmin[rj]
            failed[idx[dead]] = True
            with np.errstate(divide="ignore", invalid="ignore"):
                fac = np.where(
                    np.isfinite(err[rj]),
                    np.maximum(_FACMIN, _SAFETY * (rtol / err[rj]) ** _EXPO),
                    _FACMIN,
                )
            step[idx] = np.maximum(hmin[rj], st[rj] * np.minimum(1.0, fac))
            rejected[idx] = True

        if ok.any():
            idx = act[ok]
            nsteps[idx] += 1
            y0a, y1a, f0a, f1a = ya[ok], yn[ok], fa[ok], k4[ok]
            ta_ok, tn_ok, h_ok = ta[ok], tn[ok], h[ok]
            t_lim = tn_ok.copy()  # end of output for this step
            stop = np.zeros(idx.size, dtype=bool)
            if events is not None:
                gn = g_eval(tn_ok, y1a.copy())
                hit = _crossed(g_prev[idx], gn, ev_dir, armed[idx])
                fired = hit.any(axis=1)
                if fired.any():
                    sel = np.flatnonzero(fired)
                    tz, yz, iz = _locate_batch(
                        g_eval,
                        ta_ok[sel],
                        g_prev[idx[sel]],
                        tn_ok[sel],
                        gn[sel],
                        hit[sel],
                        ev_dir,
                        armed[idx[sel]],
                        y0a[sel],
                        y1a[sel],
                        f0a[sel],
                        f1a[sel],
                        h_ok[sel],
                    )
                    te[idx[sel]] = tz
                    ye[idx[sel]] = yz
                    ie[idx[sel]] = iz
                    t_lim[sel] = tz
                    stop[sel] = True
                newly = (gn != 0) & ~armed[idx]
                armed[idx] |= newly
                g_prev[idx] = gn
            # Outputs at t_out within (t, t_lim) (and t_lim = tn itself when not stopped).
            while True:
                j = n_out[idx]
                have = j < M
                tj = t_out[np.minimum(j, M - 1)]
                due = have & ((sign * (t_lim - tj) > 0) | (~stop & (tj == tn_ok)))
                if not due.any():
                    break
                d = np.flatnonzero(due)
                at_end = tj[d] == tn_ok[d]
                th = (tj[d] - ta_ok[d]) / h_ok[d]
                val = _hermite(y0a[d], y1a[d], f0a[d], f1a[d], h_ok[d], th)
                val[at_end] = y1a[d][at_end]
                y_out[idx[d], j[d]] = val
                n_out[idx[d]] += 1
            # Advance accepted systems.
            t[idx] = tn_ok
            y[idx] = y1a
            f0[idx] = f1a
            fac = np.where(
                err[ok] == 0, _FACMAX, _SAFETY * (rtol / np.maximum(err[ok], 1e-300)) ** _EXPO
            )
            grow = np.where(rejected[idx], 1.0, _FACMAX)
            step[idx] = st[ok] * np.minimum(grow, np.maximum(_FACMIN, fac))
            rejected[idx] = False
            done = stop | last[ok]
            done_idx = idx[done]
        else:
            done_idx = np.empty(0, dtype=np.intp)
        finished = np.zeros(N, dtype=bool)
        finished[done_idx] = True
        finished[failed] = True
        act = act[~finished[act]]

    return BatchEventResult(y_out, te, ye, ie, n_out, failed, nsteps, nfailed, nfevals)


def _locate_batch(g_eval, a, g_a, b, g_b, hit, direction, armed, y0, y1, f0, f1, h):
    """Earliest event per system in ``(a, b]`` (vectorised version of ode23's locator)."""
    a = a.copy()
    b = b.copy()
    g_a = g_a.copy()
    g_b = g_b.copy()
    fa = g_a.copy()
    fb = g_b.copy()
    t0 = a.copy()
    y_b = y1.copy()
    tol = 16 * _EPS * np.maximum(np.abs(a), np.abs(b))
    side = np.zeros(a.size)
    w_hist = [np.abs(b - a)]
    live = np.abs(b - a) > tol
    flat = np.zeros(a.size, dtype=bool)  # last probe returned an end value: bisect
    while live.any():
        L = np.flatnonzero(live)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = a[L, None] - fa[L] * (b - a)[L, None] / (fb[L] - fa[L])
        rel = (s - a[L, None]) / (b - a)[L, None]
        rel = np.where(hit[L] & np.isfinite(rel), rel, np.inf)
        k = np.argmin(rel, axis=1)
        r = rel[np.arange(L.size), k]
        tm = a[L] + np.clip(r, 0.0, 1.0) * (b - a)[L]
        margin = 0.5 * tol[L]
        dirn = np.sign(b - a)[L]
        tm = np.where(np.abs(tm - a[L]) < margin, a[L] + dirn * margin, tm)
        tm = np.where(np.abs(b[L] - tm) < margin, b[L] - dirn * margin, tm)
        bis = ~np.isfinite(r) | flat[L]
        if len(w_hist) >= 3:
            bis |= np.abs(b - a)[L] > 0.5 * w_hist[-3][L]
        tm = np.where(bis, a[L] + 0.5 * (b - a)[L], tm)
        ym = _hermite(y0[L], y1[L], f0[L], f1[L], h[L], (tm - t0[L]) / h[L])
        gm = g_eval(tm, ym)
        hk = hit[L]
        flat[L] = np.all((gm == g_a[L]) | ~hk, axis=1) | np.all((gm == g_b[L]) | ~hk, axis=1)
        hm = _crossed(g_a[L], gm, direction, armed[L])
        right = hm.any(axis=1)
        R, Lf = L[right], L[~right]
        b[R], g_b[R], y_b[R], hit[R], fb[R] = tm[right], gm[right], ym[right], hm[right], gm[right]
        fa[R[side[R] == 1]] *= 0.5
        side[R] = 1
        a[Lf], g_a[Lf], fa[Lf] = tm[~right], gm[~right], gm[~right]
        hit[Lf] = _crossed(g_a[Lf], g_b[Lf], direction, armed[Lf])
        fb[Lf[side[Lf] == -1]] *= 0.5
        side[Lf] = -1
        w_hist.append(np.abs(b - a))
        live = np.abs(b - a) > tol
    ie = np.argmax(hit, axis=1)
    return b, y_b, ie
