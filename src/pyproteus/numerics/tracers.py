"""Tracer (bubble trajectory) integrators beyond PROTEUS' ``ode23`` (D-15, D-32).

Both integrate many bubbles at once with the output layout of
:func:`~pyproteus.numerics.ode23_batch` (:class:`BatchEventResult`: positions at
a shared output grid ``t_out``, a start index per bubble, a terminal exit
event). ``ode23`` on the nearest-voxel field stays the PROTEUS-parity default;
these are opt-in.

:func:`cell_crossing`
    Exact integration of a **steady nearest-voxel** field on a regular grid
    (PROTEUS' field). Inside a cell the velocity is constant and the
    trajectory a straight line, so the bubble is advanced from face to face
    (3-D DDA, Amanatides & Woo, "A fast voxel traversal algorithm for ray
    tracing", Eurographics 1987): no tolerance, no ``MaxStep``, cost
    proportional to the cells crossed, exit-vessel time exact at a face.
    Where the velocities on both sides of a face point into the face, the
    discontinuous ODE has a sliding solution (Filippov, *Differential
    Equations with Discontinuous Righthand Sides*, 1988): the bubble moves
    along the face with the convex combination of the two cell velocities
    whose normal component vanishes; adaptive ``ode23`` approximates the same
    motion by chattering across the face with small steps. A bubble that
    would have to slide along two faces at once (an edge) is stopped and
    flagged in ``failed``.

:func:`rk4_cfl`
    Classical 4th-order Runge–Kutta with a per-bubble step from a CFL limit
    ``h = cfl * cell_size / |v|`` (capped by ``max_step`` and landing on every
    output time), for general fields ``fun(t, Y)`` (time-varying, interpolated,
    unstructured). Meant for continuous (e.g. trilinear) fields; on a
    nearest-voxel field it is first order at faces. Terminal events as in
    ``ode23_batch``, located on the cubic Hermite interpolant of the step.

:func:`field_rhs`, :func:`field_exit_event` adapt any object with
``velocity(points, t)`` / ``inside(points, t)`` (the ``pyproteus.flow``
``FlowField`` protocol) to the ``fun(t, Y)`` / ``events(t, Y)`` form.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .ode23_batch import BatchEventResult, _crossed, _locate_batch
from .ode45 import _EPS
from .rounding import matlab_round

__all__ = ["cell_crossing", "field_exit_event", "field_rhs", "rk4_cfl"]


def _check_grid_out(t_out, Y0, start):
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
    N = Y0.shape[0]
    s = np.zeros(N, dtype=np.intp) if start is None else np.asarray(start, dtype=np.intp)
    if s.shape != (N,) or np.any((s < 0) | (s >= M)):
        raise ValueError("start must have one index into t_out per system")
    return t_out, M, sign, Y0, N, s


# ---------------------------------------------------------------------------
# Adapters for the flow-field protocol
# ---------------------------------------------------------------------------


def _is_steady(field: Any) -> bool:
    tr = getattr(field, "time_range", (0.0, 0.0))  # unknown: treat as time-varying
    return not (np.isfinite(tr[0]) or np.isfinite(tr[1]))


def field_rhs(field: Any) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """``fun(t, Y)`` from ``field.velocity(points, t)``.

    A steady field (``time_range == (-inf, inf)``) is called once per stage; a
    time-varying one (or one without ``time_range``) once per distinct time among
    the bubbles (vectorise
    ``velocity`` over time in the field for large batches).
    """
    steady = _is_steady(field)

    def fun(t: np.ndarray, Y: np.ndarray) -> np.ndarray:
        if steady:
            return np.asarray(field.velocity(Y, float(t[0]) if t.size else 0.0), dtype=float)
        out = np.empty_like(Y)
        times, inv = np.unique(t, return_inverse=True)
        for k, tk in enumerate(times):
            sel = inv == k
            out[sel] = field.velocity(Y[sel], float(tk))
        return out

    return fun


def field_exit_event(field: Any) -> Callable[[np.ndarray, np.ndarray], tuple]:
    """Terminal batch event: value 1 inside ``field``, 0 outside (as ``exitVesselFcn``)."""
    steady = _is_steady(field)

    def events(t: np.ndarray, Y: np.ndarray):
        if steady:
            ins = np.asarray(field.inside(Y, float(t[0]) if t.size else 0.0), dtype=bool)
        else:
            ins = np.empty(Y.shape[0], dtype=bool)
            times, inv = np.unique(t, return_inverse=True)
            for k, tk in enumerate(times):
                sel = inv == k
                ins[sel] = field.inside(Y[sel], float(tk))
        return ins.astype(float)[:, None], [1], [0]

    return events


# ---------------------------------------------------------------------------
# Exact cell crossing on a steady nearest-voxel field
# ---------------------------------------------------------------------------


def cell_crossing(
    cell_velocity: Callable[[np.ndarray], ArrayLike],
    cell_inside: Callable[[np.ndarray], ArrayLike],
    origin: ArrayLike,
    spacing: ArrayLike,
    shape: ArrayLike,
    t_out: ArrayLike,
    Y0: ArrayLike,
    start: ArrayLike | None = None,
    max_crossings: int = 1_000_000,
) -> BatchEventResult:
    """Exact trajectories in a steady nearest-voxel field.

    Parameters
    ----------
    cell_velocity
        ``cell_velocity(ijk) -> (k, 3)`` velocity of cells ``ijk`` (``(k, 3)``
        0-based integer subscripts, always inside the grid).
    cell_inside
        ``cell_inside(ijk) -> (k,)`` bool: the cell is fluid (inside the vessel).
    origin, spacing, shape
        Centre of cell ``(0, 0, 0)``, cell size and grid shape (3 each). A point
        belongs to the cell of ``matlab_round((p - origin) / spacing)`` (the
        PROTEUS nearest voxel); outside the grid counts as outside the vessel.
    t_out, Y0, start
        As :func:`~pyproteus.numerics.ode23_batch` (``Y0`` shape ``(N, 3)``);
        decreasing ``t_out`` integrates backwards (motion along ``-v``).
    max_crossings
        Face crossings per bubble before it is stopped and flagged ``failed``.

    Returns
    -------
    BatchEventResult
        ``te``/``ye`` at the face where a bubble leaves the vessel (``ie`` 0);
        ``nsteps`` counts face crossings, ``nfevals`` calls of ``cell_velocity``.
        A bubble starting outside the vessel stays where it is (zero velocity
        outside) and has no event, as with ``ode23`` (B-200). ``ye`` lies on the
        face: by the nearest-voxel tie rule (halves away from zero) the face
        point itself may belong to the fluid cell, so ``inside(ye)`` can be true.
        An output time equal to the exit time is not filled (the event point
        replaces it; ``ode23`` keeps it and fires ~1e-12 later). A crossing
        exactly through an edge or vertex goes straight to the diagonal cell (the
        tie rule's cell; ``ode23``'s round-off may pass through a side cell).
        Bubbles caught in a cycle of crossings that does not advance time
        (velocities circling a vertex) are stopped and flagged ``failed``.
    """
    t_out, M, sign, Y0, N, s0 = _check_grid_out(t_out, Y0, start)
    if Y0.shape[1] != 3:
        raise ValueError("Y0 must have shape (N, 3)")
    origin = np.asarray(origin, dtype=float).reshape(3)
    spacing = np.asarray(spacing, dtype=float).reshape(3)
    shape = np.asarray(shape, dtype=np.intp).reshape(3)
    if np.any(spacing <= 0) or np.any(shape < 1):
        raise ValueError("spacing must be positive and shape at least 1")
    t_end = float(t_out[-1])

    nfev = 0

    def vel(ijk):
        nonlocal nfev
        nfev += 1
        return sign * np.asarray(cell_velocity(ijk), dtype=float).reshape(-1, 3)

    def fluid(ijk):
        ok = np.all((ijk >= 0) & (ijk < shape), axis=1)
        out = np.zeros(ijk.shape[0], dtype=bool)
        if ok.any():
            out[ok] = np.asarray(cell_inside(ijk[ok]), dtype=bool).reshape(-1)
        return out

    y_out = np.full((N, M, 3), np.nan)
    y_out[np.arange(N), s0] = Y0
    n_out = s0 + 1
    te = np.full(N, np.nan)
    ye = np.full((N, 3), np.nan)
    ie = np.full(N, -1, dtype=np.intp)
    failed = np.zeros(N, dtype=bool)
    ncross = np.zeros(N, dtype=np.int64)
    zero_run = np.zeros(N, dtype=np.int64)  # consecutive crossings without time advance

    t = t_out[s0].copy()
    x = Y0.copy()
    ijk = matlab_round((x - origin) / spacing).astype(np.intp)
    w = np.zeros((N, 3))  # motion velocity (sign * v)
    slide = np.full(N, -1, dtype=np.intp)  # sliding axis, -1: none
    sdir = np.zeros(N)  # +-1: side of the face (from cell A = ijk towards B)
    act = np.flatnonzero(s0 < M - 1)
    ins = fluid(ijk[act])
    if ins.any():
        w[act[ins]] = vel(ijk[act[ins]])
    # Bubbles starting outside stay put (w = 0) and never fire.

    def fill_outputs(idx, t_lim, inclusive):
        """Outputs at t_out in (t, t_lim) (and = t_lim if inclusive), linear motion."""
        while True:
            j = n_out[idx]
            have = j < M
            tj = t_out[np.minimum(j, M - 1)]
            ahead = sign * (t_lim - tj)
            due = have & ((ahead > 0) | (inclusive & (ahead == 0)))
            if not due.any():
                return
            d = np.flatnonzero(due)
            tau = sign * (tj[d] - t[idx[d]])
            y_out[idx[d], j[d]] = x[idx[d]] + w[idx[d]] * tau[:, None]
            n_out[idx[d]] += 1

    while act.size:
        xa, wa, ca = x[act], w[act], ijk[act]
        # Time to the next face along each axis (inf if not moving or sliding on it).
        face = np.where(wa > 0, ca + 0.5, ca - 0.5) * spacing + origin
        with np.errstate(divide="ignore", invalid="ignore"):
            dta = np.where(wa != 0, (face - xa) / wa, np.inf)
        dta = np.maximum(dta, 0.0)
        sa = slide[act]
        dta[sa >= 0, sa[sa >= 0]] = np.inf
        dt = dta.min(axis=1)
        rem = np.abs(t_end - t[act])
        ends = dt > rem  # an exit exactly at t_end still fires
        # Finished: no face before t_end.
        if ends.any():
            e = act[ends]
            fill_outputs(e, np.full(e.size, t_end), True)
        cr = np.flatnonzero(~ends)
        if cr.size == 0:
            break
        idx = act[cr]
        dtc = dt[cr]
        axes = dta[cr] <= dtc[:, None] * (1 + 4 * _EPS)  # corner: several faces at once
        t_new = t[idx] + sign * dtc
        x_new = x[idx] + w[idx] * dtc[:, None]
        x_new = np.where(axes, face[cr], x_new)
        step = np.where(axes, np.sign(w[idx]), 0).astype(np.intp)
        ncross[idx] += 1

        sliding = slide[idx] >= 0
        # Candidate cells: B (non-sliding), or the shifted pair A', B' (sliding).
        A2 = ijk[idx] + step
        ax_s = np.where(sliding, slide[idx], 0)
        B2 = A2.copy()
        B2[np.arange(idx.size), ax_s] += np.where(sliding, sdir[idx], 0).astype(np.intp)
        okA = fluid(A2)
        okB = np.where(sliding, fluid(B2), True)
        exit_ = ~(okA & okB)
        # Outputs up to the face (an output exactly at an exit is the event point).
        fill_outputs(idx, t_new, ~exit_)
        t[idx] = t_new
        x[idx] = x_new
        if exit_.any():
            e = idx[exit_]
            te[e], ye[e], ie[e] = t[e], x[e], 0
        go = np.flatnonzero(~exit_)
        stop = exit_.copy()
        if go.size:
            g = idx[go]
            wA = vel(A2[go])
            new_w = wA.copy()
            new_ijk = A2[go].copy()
            new_slide = np.full(go.size, -1, dtype=np.intp)
            new_sdir = np.zeros(go.size)
            # Non-sliding: entering A2 (= B). Converging face if the crossed axis flips.
            ns = ~sliding[go]
            if ns.any():
                n_ax = axes[go][ns].sum(axis=1)
                back = (np.sign(w[g][ns]) * wA[ns] < 0) & axes[go][ns]
                conv = back.any(axis=1)
                single = conv & (n_ax == 1)
                corner_conv = conv & (n_ax > 1)
                if single.any():
                    r = np.flatnonzero(ns)[single]
                    a = np.argmax(back[single], axis=1)
                    wOld, wNew = w[g[r]], wA[r]
                    wo_a = wOld[np.arange(r.size), a]
                    wn_a = wNew[np.arange(r.size), a]
                    ws = (wn_a[:, None] * wOld - wo_a[:, None] * wNew) / (wn_a - wo_a)[:, None]
                    ws[np.arange(r.size), a] = 0.0
                    new_w[r] = ws
                    new_ijk[r] = ijk[g[r]]  # stay in A, on its face
                    new_slide[r] = a
                    new_sdir[r] = np.sign(wo_a)
                if corner_conv.any():
                    r = np.flatnonzero(ns)[corner_conv]
                    failed[g[r]] = True
            sl = sliding[go]
            if sl.any():
                r = np.flatnonzero(sl)
                a = slide[g[r]]
                sd = sdir[g[r]]
                wB = vel(B2[go][r])
                nA = sd * wA[r][np.arange(r.size), a]
                nB = sd * wB[np.arange(r.size), a]
                keep = (nA > 0) & (nB < 0)
                # Diverging face (nA <= 0 <= nB, non-unique): the nearest-voxel tie
                # rule (matlab_round, halves away from zero) picks the side.
                u = (x[g[r], a] - origin[a]) / spacing[a]
                b_by_tie = (np.sign(u) * sd) > 0
                to_B = ((nA > 0) & (nB >= 0)) | ((nA <= 0) & (nB >= 0) & b_by_tie)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ws = (nB[:, None] * wA[r] - nA[:, None] * wB) / (nB - nA)[:, None]
                ws[np.arange(r.size), a] = 0.0
                new_w[r] = np.where(keep[:, None], ws, np.where(to_B[:, None], wB, wA[r]))
                new_ijk[r] = np.where(to_B[:, None], B2[go][r], A2[go][r])
                new_slide[r] = np.where(keep, a, -1)
                new_sdir[r] = np.where(keep, sd, 0.0)
            # A second face pushing back (edge sliding) is not followed: stop.
            pushback = np.any(axes[go] & (np.sign(w[g]) * new_w < 0), axis=1)
            pushback &= ~((new_slide >= 0) & (new_slide == np.argmax(axes[go], axis=1)))
            pushback &= ~failed[g]
            failed[g[pushback]] = True
            w[g], ijk[g], slide[g], sdir[g] = new_w, new_ijk, new_slide, new_sdir
            stop[go] |= failed[g]
        # A cycle of face crossings that never advances time (velocities circling a
        # grid vertex: a sink of the discontinuous field) is stopped.
        zero_run[idx] = np.where(dtc == 0, zero_run[idx] + 1, 0)
        too_many = (ncross[idx] >= max_crossings) | (zero_run[idx] > 16)
        failed[idx[too_many]] = True
        stop |= too_many
        done = np.zeros(N, dtype=bool)
        done[act[ends]] = True
        done[idx[stop]] = True
        act = act[~done[act]]

    return BatchEventResult(
        y=y_out,
        te=te,
        ye=ye,
        ie=ie,
        n_out=n_out,
        failed=failed,
        nsteps=ncross,
        nfailed=np.zeros(N, dtype=np.int64),
        nfevals=nfev,
    )


# ---------------------------------------------------------------------------
# RK4 with a CFL step limit
# ---------------------------------------------------------------------------


def _hermite_rows(y, yn, f0, f1, h, th):
    th = th[:, None]
    th2 = th * th
    th3 = th2 * th
    return (
        (2 * th3 - 3 * th2 + 1) * y
        + (th3 - 2 * th2 + th) * (h[:, None] * f0)
        + (-2 * th3 + 3 * th2) * yn
        + (th3 - th2) * (h[:, None] * f1)
    )


def rk4_cfl(
    fun: Callable[[np.ndarray, np.ndarray], ArrayLike],
    t_out: ArrayLike,
    Y0: ArrayLike,
    *,
    cell_size: float | ArrayLike,
    cfl: float = 0.5,
    max_step: float | None = None,
    events: Callable[[np.ndarray, np.ndarray], tuple] | None = None,
    start: ArrayLike | None = None,
    max_steps: int = 10_000_000,
) -> BatchEventResult:
    """Classical RK4 with per-bubble steps ``cfl * cell_size / |v|``.

    Parameters
    ----------
    fun
        ``fun(t, Y) -> dY`` vectorised (``t`` shape ``(k,)``, ``Y`` ``(k, m)``);
        :func:`field_rhs` adapts a flow field.
    t_out, Y0, start
        As :func:`~pyproteus.numerics.ode23_batch`. Every step lands on the
        output times, so outputs are RK4 values (no interpolation).
    cell_size
        Length scale of the field (smallest cell size; scalar or ``(N,)``).
    cfl
        Courant number: a step moves at most ``cfl`` cells at the speed of its
        start point; a step whose stage or end speeds would move more than
        ``1.5 cfl`` cells, or whose velocity changes too fast for it
        (``h * L > cfl``, ``L`` the velocity gradient along the path estimated
        from the stages), is retried 2-4x shorter (counted in ``nfailed``); a
        step grows at most 4x over the previous one. A step whose end or last
        stage point crosses a terminal event is accepted once it is at most
        ``cfl/4`` cells long (stages past a domain exit see a velocity jump, B-240);
        that step follows the start velocity (Euler, ``O(h^2)``), so its exit time
        and point are accurate to ``O((cfl/4 · cell)^2 L)``. Error ``O(cfl^4)``.
        Explicit time dependence at a fixed point is not seen by these limits:
        give ``max_step`` for unsteady fields.
    max_step
        Upper bound on the step (default: none besides the output times);
        used where the velocity is zero, too.
    events
        Terminal batch events ``(t, Y) -> (values (k, ne), isterminal,
        direction)`` (:func:`field_exit_event`); semantics as ``ode23_batch``.
    max_steps
        Steps per bubble before it is stopped and flagged ``failed``.
    """
    t_out, M, sign, Y0, N, s0 = _check_grid_out(t_out, Y0, start)
    m = Y0.shape[1]
    if not cfl > 0:
        raise ValueError("cfl must be positive")
    csize = np.broadcast_to(np.asarray(cell_size, dtype=float), (N,)).copy()
    if np.any(csize <= 0):
        raise ValueError("cell_size must be positive")
    hmax = np.inf if max_step is None else float(max_step)
    if hmax <= 0:
        raise ValueError("max_step must be positive")
    t_end = float(t_out[-1])

    nfev = 0

    def rhs(t, Y):
        nonlocal nfev
        nfev += 1
        out = np.asarray(fun(t, Y), dtype=np.float64)
        if out.shape != Y.shape:
            raise ValueError(f"fun returned shape {out.shape}, expected {Y.shape}")
        return out

    y_out = np.full((N, M, m), np.nan)
    y_out[np.arange(N), s0] = Y0
    n_out = s0 + 1
    te = np.full(N, np.nan)
    ye = np.full((N, m), np.nan)
    ie = np.full(N, -1, dtype=np.intp)
    failed = np.zeros(N, dtype=bool)
    nsteps = np.zeros(N, dtype=np.int64)
    nrej = np.zeros(N, dtype=np.int64)
    h_prev = np.full(N, np.inf)  # last accepted step: growth at most 4x per step

    t = t_out[s0].copy()
    y = Y0.copy()
    act = np.flatnonzero(s0 < M - 1)
    f0 = np.zeros((N, m))
    if act.size:
        f0[act] = rhs(t[act], y[act])

    if events is not None and act.size:
        v, term, direc = events(t[act], y[act].copy())
        v = np.asarray(v, dtype=np.float64)
        ne = v.shape[1]
        if not np.all(np.broadcast_to(np.asarray(term).reshape(-1) != 0, (ne,))):
            raise ValueError("rk4_cfl supports terminal events only")
        ev_dir = np.broadcast_to(np.sign(np.asarray(direc, dtype=float).reshape(-1)), (ne,))
        g_prev = np.zeros((N, ne))
        g_prev[act] = v
        armed = np.zeros((N, ne), dtype=bool)
        armed[act] = v != 0

        def g_eval(tq, yq):
            return np.asarray(events(tq, yq)[0], dtype=np.float64).reshape(tq.size, ne)

    while act.size:
        ta, ya, k1 = t[act], y[act], f0[act]
        speed = np.sqrt(np.sum(k1[:, :3] ** 2, axis=1)) if m >= 3 else np.abs(k1).max(axis=1)
        with np.errstate(divide="ignore"):
            h_cfl = np.where(speed > 0, cfl * csize[act] / speed, np.inf)
        j = n_out[act]
        to_out = np.abs(t_out[j] - ta)
        hmin = 10 * _EPS * np.maximum(np.abs(ta), np.abs(t_end - t_out[s0[act]]))
        h = np.minimum(np.minimum(np.minimum(h_cfl, hmax), 4 * h_prev[act]), to_out)
        land = (h >= to_out) | (to_out - h <= hmin)
        h = np.where(land, to_out, h)
        n = act.size
        tn, hs = np.empty(n), np.empty(n)
        yn, f1 = np.empty((n, m)), np.empty((n, m))
        todo = np.ones(n, dtype=bool)
        euler = np.zeros(n, dtype=bool)  # accepted event-crossing steps (B-240)
        limit = 1.5 * cfl * csize[act]
        for _ in range(64):
            r = np.flatnonzero(todo)
            hr = sign * h[r]
            k2 = rhs(ta[r] + 0.5 * hr, ya[r] + (0.5 * hr)[:, None] * k1[r])
            k3 = rhs(ta[r] + 0.5 * hr, ya[r] + (0.5 * hr)[:, None] * k2)
            tn[r] = np.where(land[r], t_out[j[r]], ta[r] + hr)
            hs[r] = tn[r] - ta[r]
            y4 = ya[r] + hs[r, None] * k3  # last stage point (the furthest along the step)
            k4 = rhs(tn[r], y4)
            yn[r] = ya[r] + (hs[r] / 6)[:, None] * (k1[r] + 2 * k2 + 2 * k3 + k4)
            f1[r] = rhs(tn[r], yn[r])  # next step's k1 (and the interpolant's end slope)
            # The CFL limit must hold for the speeds met during the step, not only at
            # its start (a slow cell next to a fast one, a growing field), and the
            # velocity may change by at most a fraction cfl over the step:
            # h * L <= cfl with L ~ |dv|/|dy| from the stages (free). Else retry.
            nrm = lambda a: np.sqrt(np.sum(a[:, : min(m, 3)] ** 2, axis=1))  # noqa: E731
            vst = np.max([nrm(k) for k in (k2, k3, k4, f1[r])], axis=0)
            dys = (
                (0.5 * hr)[:, None] * k1[r],
                (0.5 * hr)[:, None] * k2,
                hs[r, None] * k3,
                yn[r] - ya[r],
            )
            dks = (k2 - k1[r], k3 - k1[r], k4 - k1[r], f1[r] - k1[r])
            with np.errstate(divide="ignore", invalid="ignore"):
                L = np.max(
                    [
                        np.where(nrm(d) > 0, nrm(dk) / nrm(d), 0.0)
                        for d, dk in zip(dys, dks, strict=True)
                    ],
                    axis=0,
                )
            bad = ((h[r] * vst > limit[r]) | (h[r] * L > cfl)) & (h[r] > hmin[r])
            if events is not None and bad.any():
                # A step that crosses a terminal event (e.g. leaves the domain, where a
                # field is 0) sees a velocity jump in its stages, so the limits above
                # would shrink it towards zero and the exit never fires (B-240). Accept
                # it once it is within a quarter of the start-point CFL step: the event
                # is then located inside the step.
                # The end point or the last stage point counts (a stage just past the
                # boundary with the end point still inside causes the same rejection).
                ib = np.flatnonzero(bad)
                rb0 = r[ib]
                gp, arm = g_prev[act[rb0]], armed[act[rb0]]
                crossing = _crossed(gp, g_eval(tn[rb0], yn[rb0].copy()), ev_dir, arm).any(axis=1)
                crossing |= _crossed(gp, g_eval(tn[rb0], y4[ib].copy()), ev_dir, arm).any(axis=1)
                acc = ib[crossing & (h[rb0] <= 0.25 * h_cfl[rb0])]
                bad[acc] = False
                euler[r[acc]] = True
            if not bad.any():
                break
            rb = r[bad]
            nrej[act[rb]] += 1
            # Shrink by 2..4 per retry (the stage speeds of an oversized step overrate).
            with np.errstate(divide="ignore"):
                h_want = np.minimum(cfl * csize[act[rb]] / vst[bad], cfl / L[bad])
            h_try = np.clip(h_want, h[rb] / 4, h[rb] / 2)
            h[rb] = np.maximum(h_try, hmin[rb])
            land[rb] = (h[rb] >= to_out[rb]) | (to_out[rb] - h[rb] <= hmin[rb])
            h[rb] = np.where(land[rb], to_out[rb], h[rb])
            todo[:] = False
            todo[rb] = True
        f1_interp = f1
        if euler.any():
            # The RK4 end point of a step whose stages left the domain is corrupted by the
            # zero velocity outside: take the Euler path ya + h k1 instead (O(h^2) at
            # h <= cfl/4 cells), interpolated linearly for the event location.
            e = np.flatnonzero(euler)
            yn[e] = ya[e] + hs[e, None] * k1[e]
            f1[e] = rhs(tn[e], yn[e])
            f1_interp = f1.copy()
            f1_interp[e] = k1[e]
        nsteps[act] += 1
        stop = np.zeros(act.size, dtype=bool)
        if events is not None:
            gn = g_eval(tn, yn.copy())
            hit = _crossed(g_prev[act], gn, ev_dir, armed[act])
            fired = hit.any(axis=1)
            if fired.any():
                sel = np.flatnonzero(fired)
                tz, yz, iz = _locate_batch(
                    g_eval,
                    ta[sel],
                    g_prev[act[sel]],
                    tn[sel],
                    gn[sel],
                    hit[sel],
                    ev_dir,
                    armed[act[sel]],
                    ya[sel],
                    yn[sel],
                    k1[sel],
                    f1_interp[sel],
                    hs[sel],
                )
                te[act[sel]], ye[act[sel]], ie[act[sel]] = tz, yz, iz
                stop[sel] = True
            armed[act] |= gn != 0
            g_prev[act] = gn
        # Output when landing on t_out, unless an event stopped the bubble first.
        out = land & ~stop
        if out.any():
            o = act[out]
            y_out[o, n_out[o]] = yn[out]
            n_out[o] += 1
        # A step shortened to land on an output does not limit the next one.
        h_prev[act] = np.where(land, np.maximum(h_prev[act], np.abs(hs)), np.abs(hs))
        t[act], y[act], f0[act] = tn, yn, f1
        reached = n_out[act] >= M
        too_many = nsteps[act] >= max_steps
        failed[act[too_many & ~reached & ~stop]] = True
        act = act[~(stop | reached | too_many)]

    return BatchEventResult(
        y=y_out,
        te=te,
        ye=ye,
        ie=ie,
        n_out=n_out,
        failed=failed,
        nsteps=nsteps,
        nfailed=nrej,
        nfevals=nfev,
    )
