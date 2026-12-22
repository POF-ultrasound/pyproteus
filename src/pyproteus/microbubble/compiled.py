"""Compiled bubble solver: one bubble at a time with Numba, bubbles spread over threads (D-47).

The method is that of :func:`~pyproteus.microbubble.solver.dopri5_batch` with the right-hand side of
:mod:`~pyproteus.microbubble.dynamics`: Dormand-Prince 5(4), the same tolerances, step rules, output
formula and failure detection, per bubble. Only the arithmetic differs (libm instead of NumPy's
``pow``, the order of some products), so results agree within the tolerance of the solver, not bit
for bit. The NumPy solver spends its time on array overhead: 15 bubbles per batch is few.

The kernel releases the GIL and runs on the threads of :mod:`pyproteus.numerics.parallel`; Numba's
own threading layers are not used (no OpenMP/TBB next to those of k-Wave and BLAS, safe with worker
processes). Results do not depend on the number of threads. It is compiled at the first call and
cached on disk (``NUMBA_CACHE_DIR``); what it needs from other modules is passed as an argument,
because Numba's cache only notices changes of this file.

Numba is optional (extra ``fast``): import this module only where the compiled solver is used.
"""

from __future__ import annotations

import math
from typing import Any

import numba
import numpy as np

from pyproteus.numerics.ode45 import _A, _B, _C, _D, _E
from pyproteus.numerics.parallel import get_num_threads, thread_map

__all__ = ["integrate_bubbles"]

#: Failure codes of the kernel (0: reached the end).
_RADIUS_LE_ZERO, _BLOW_UP, _UNDERFLOW, _UNDERFLOW_NONFINITE, _MAX_STEPS = 1, 2, 3, 4, 5
#: Shell models of the kernel.
_MODELS = {"Marmottant": 0, "Segers": 1, "SegersTable": 2}


def _jit(f: Any) -> Any:
    opts = dict(nogil=True, error_model="numpy")
    try:
        return numba.njit(cache=True, **opts)(f)
    except RuntimeError:  # no writable place for the cache: compile in every process
        return numba.njit(**opts)(f)


@_jit
def _end_slope(h0, h1, d0, d1):
    e = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if math.isnan(e):
        return e
    if np.sign(e) != np.sign(d0):
        return 0.0
    if np.sign(d0) != np.sign(d1) and abs(e) > abs(3 * d0):
        return 3 * d0
    return e


@_jit
def _slopes(x, y):
    """Node slopes of :func:`pyproteus.numerics.interpolation.pchip_slopes` for one signal."""
    n = x.size
    d = np.empty(n)
    if n == 2:
        d[:] = (y[1] - y[0]) / (x[1] - x[0])
        return d
    for k in range(1, n - 1):
        h0, h1 = x[k] - x[k - 1], x[k + 1] - x[k]
        d0, d1 = (y[k] - y[k - 1]) / h0, (y[k + 1] - y[k]) / h1
        if math.isnan(d0) or math.isnan(d1):
            d[k] = np.nan
        elif np.sign(d0) * np.sign(d1) > 0:
            w1, w2 = 2 * h1 + h0, h1 + 2 * h0
            d[k] = (w1 + w2) / (w1 / d0 + w2 / d1)
        else:
            d[k] = 0.0
    h0, h1 = x[1] - x[0], x[2] - x[1]
    d[0] = _end_slope(h0, h1, (y[1] - y[0]) / h0, (y[2] - y[1]) / h1)
    h0, h1 = x[n - 1] - x[n - 2], x[n - 2] - x[n - 3]
    d[n - 1] = _end_slope(h0, h1, (y[n - 1] - y[n - 2]) / h0, (y[n - 2] - y[n - 3]) / h1)
    return d


@_jit
def _tension(R, model, a, b, a_n, sig_l, closed, table_x, table_y):
    """:func:`~pyproteus.microbubble.model.calc_surface_tension` for one radius.

    ``a, b``: elasticity and buckling radius (Marmottant) or the ends of the elastic range.
    ``table_x, table_y``: lookup table, or the polynomial in ``table_y``.
    """
    if model == 0:
        sig = a * (R**2 / b**2 - 1)
        if sig < 0:
            return 0.0
        return sig_l if sig > sig_l else sig
    area = 4 * np.pi * R**2 / a_n
    if model == 1:
        if area < a:
            return 0.0
        if area > b:
            return sig_l
        sig = 0.0
        for c in table_y:
            sig = sig * area + c
        return sig
    if math.isnan(area):
        return area
    if area <= a or (area == b and not closed):  # Q-120
        return 0.0
    if area >= b:
        return sig_l
    k = min(max(np.searchsorted(table_x, area, side="right") - 1, 0), table_x.size - 2)
    x0, y0 = table_x[k], table_y[k]
    return y0 + (area - x0) * ((table_y[k + 1] - y0) / (table_x[k + 1] - x0))


@_jit
def _bubble(par, shell, model, closed, table_x, table_y, tp, p, tq, ctl, max_steps, tab, out):
    """One bubble; ``out`` ``(2, M)`` gets ``x`` and ``xdot``. Returns ``(code, time, steps)``."""
    R0, T, sig_0, Ks, kappa, nu, rhol, P0, c = par
    rtol, floor, first_step, ratio = ctl
    A, B, C, D, E = tab
    eps = 2.220446049250313e-16
    n_p, M = tp.size, tq.size
    d = _slopes(tp, p)
    scale = P0 / rhol / R0**2 * T**2
    gas = 1 + 2 * sig_0 / (R0 * P0)
    gas_loss = 3 * kappa / c / T * R0
    t, tend = tq[0] / T, tq[M - 1] / T
    span = tend - t
    hmax, tfloor = 0.1 * span, 1e-6 * span
    h = min(first_step, hmax)
    x = xd = 0.0
    K = np.empty((7, 2))
    node = 0  # interval of the drive, moved from its last value
    out[:] = np.nan
    out[0, 0] = out[1, 0] = 0.0
    pos, steps, rejected = 1, 0, False
    stage0 = 0
    hi = tn = xn = xdn = 0.0
    last = False
    while True:
        if stage0 == 1:  # start of an attempt
            hi = min(h, hmax)
            remaining = tend - t
            hmin = 16 * eps * max(abs(t), tfloor)
            last = (1.01 * hi >= remaining and remaining <= hmax) or remaining - hi <= hmin
            if last:
                hi = remaining
            hreq = hi
        for s in range(stage0, 1 if stage0 == 0 else 7):
            if s == 0:
                ts, xs, vs = t, x, xd
            else:
                ax = av = 0.0
                if s == 6:
                    tn = tend if last else t + hi
                    hi = tn - t
                    ts = tn
                    for j in range(6):
                        ax += B[j] * K[j, 0]
                        av += B[j] * K[j, 1]
                else:
                    ts = t + C[s] * hi
                    for j in range(s):
                        ax += A[s, j] * K[j, 0]
                        av += A[s, j] * K[j, 1]
                xs, vs = x + hi * ax, xd + hi * av
            time = ts * T
            while node < n_p - 2 and time >= tp[node + 1]:
                node += 1
            while node > 0 and time < tp[node]:
                node -= 1
            hp, u = tp[node + 1] - tp[node], time - tp[node]
            slope = (p[node + 1] - p[node]) / hp
            c2 = (3 * slope - 2 * d[node] - d[node + 1]) / hp
            c3 = (d[node] - 2 * slope + d[node + 1]) / (hp * hp)
            drive = p[node] + u * (d[node] + u * (c2 + u * c3))
            sig = _tension(
                R0 * (1 + xs), model, shell[0], shell[1], shell[2], shell[3], closed, table_x,
                table_y,
            )  # fmt: skip
            r = 1 + xs
            K[s, 0] = vs
            K[s, 1] = (
                -1.5 * vs**2
                + scale
                * (
                    gas * r ** (-3 * kappa) * (1 - gas_loss * vs)
                    - 1
                    - 2 * sig / (R0 * P0) / r
                    - 4 * nu / P0 / T * vs / r
                    - 4 * Ks / P0 / R0 / T * vs / r**2
                    - drive / P0
                )
            ) / r
            if s == 6:
                xn, xdn = xs, vs
        if stage0 == 0:
            stage0 = 1
            continue

        ex = ev = 0.0
        for j in range(7):
            ex += E[j] * K[j, 0]
            ev += E[j] * K[j, 1]
        ex = abs(hi * ex) / max(abs(x), abs(xn), floor)
        ev = abs(hi * ev) / max(abs(xd), abs(xdn), floor)
        finite = math.isfinite(ex) and math.isfinite(ev) and math.isfinite(xn + xdn)
        err = max(ex, ev) if finite else np.inf
        steps += 1
        if err <= rtol:
            t0, t = t, tn
            if xn <= -1:
                return 1, t * T, steps
            if xn + 1 > ratio:
                return 2, t * T, steps
            while pos < M:
                tout = tq[pos] / T if pos < M - 1 else tend
                if tout > tn:
                    break
                if tout == tn:
                    out[0, pos], out[1, pos] = xn, xdn
                else:
                    th = (tout - t0) / hi
                    for i in range(2):
                        y0, y1 = (x, xn) if i == 0 else (xd, xdn)
                        r2 = y1 - y0
                        r3 = hi * K[0, i] - r2
                        r4 = r2 - hi * K[6, i] - r3
                        r5 = 0.0
                        for j in range(7):
                            r5 += D[j] * K[j, i]
                        r5 *= hi
                        out[i, pos] = y0 + th * (r2 + (1 - th) * (r3 + th * (r4 + (1 - th) * r5)))
                pos += 1
            fac = 10.0 if err == 0 else 0.9 * (rtol / err) ** 0.2
            h = hi * min(1.0 if rejected else 10.0, max(0.2, fac))
            rejected = False
            x, xd = xn, xdn
            K[0, 0], K[0, 1] = K[6, 0], K[6, 1]
            if t >= tend:
                return 0, t * T, steps
        else:
            hmin = 16 * eps * max(abs(t), tfloor)
            if hreq <= hmin:
                return (3 if finite else 4), t * T, steps
            fac = max(0.2, 0.9 * (rtol / err) ** 0.2) if finite else 0.2
            h = max(hmin, hreq * min(1.0, fac))
            rejected = True
        if steps >= max_steps:
            return 5, t * T, steps


def _shell_arrays(shell: Any, n: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """``(model, (n, 4) parameters, table_x, table_y)`` of a batch."""
    model = _MODELS[shell.model]
    names = ("chi", "Rb", None, "sig_l") if model == 0 else ("A_m1", "A_m2", "A_N", "sig_l")
    par = np.zeros((n, 4))
    for j, name in enumerate(names):
        if name is not None:
            par[:, j] = getattr(shell, name)
    if model == 1:
        return model, par, np.zeros(2), np.array(shell.coeff, dtype=np.float64).reshape(-1)
    if model == 2:
        if shell.sig.method != "linear":
            raise ValueError("the compiled solver interpolates the shell table linearly")
        x = np.array(shell.sig.grid, dtype=np.float64).reshape(-1)
        return model, par, x, np.array(shell.sig.values, dtype=np.float64).reshape(-1)
    return model, par, np.zeros(2), np.zeros(2)


def integrate_bubbles(
    params: np.ndarray,
    shell: Any,
    t: np.ndarray,
    p: np.ndarray,
    tq: np.ndarray,
    *,
    closed_ends: bool,
    rtol: float,
    atol: float,
    initial_step: float,
    max_steps: int,
    max_radius_ratio: float,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, float, str]]]:
    """``x``, ``xdot`` ``(N, M)`` of ``N`` bubbles, and ``(index, time [s], reason)`` of failures.

    ``params`` ``(N, 9)``: ``R0, T, sig_0, Ks, kappa, nu, rho, P0, c``. ``p`` ``(N, len(t))``:
    driving pressures. ``closed_ends``: Q-120 of the lookup-table shell. The other arguments are
    those of :func:`~pyproteus.microbubble.solver.dopri5_batch`.
    """
    n = params.shape[0]
    if tq.size < 2 or np.any(np.diff(tq) <= 0):
        raise ValueError("output times must be strictly increasing, at least two")
    if t.size < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("t must be strictly increasing with at least two points")
    if p.shape != (n, t.size):  # the kernel does not check bounds
        raise ValueError(f"p has shape {p.shape}, expected {(n, t.size)}: one row per bubble")
    model, shell_par, table_x, table_y = _shell_arrays(shell, n)
    params, p = np.ascontiguousarray(params, np.float64), np.ascontiguousarray(p, np.float64)
    t, tq = np.ascontiguousarray(t, np.float64), np.ascontiguousarray(tq, np.float64)
    ctl = (float(rtol), float(atol / rtol), float(initial_step), float(max_radius_ratio))
    tab = tuple(np.ascontiguousarray(a, np.float64) for a in (_A, _B[:6], _C, _D, _E))
    out = np.empty((n, 2, tq.size))

    def one(i: int) -> tuple[int, float, int]:
        return _bubble(
            tuple(params[i].tolist()), tuple(shell_par[i].tolist()), model, bool(closed_ends),
            table_x, table_y, t, p[i], tq, ctl, int(max_steps), tab, out[i],
        )  # fmt: skip

    codes = [one(0)] if n else []  # the first call compiles
    codes += thread_map(one, range(1, n), get_num_threads())
    reasons = {
        _RADIUS_LE_ZERO: "radius <= 0",
        _BLOW_UP: f"radius above {max_radius_ratio:g} R0 (blow-up)",
        _UNDERFLOW: "step size underflow (error test fails)",
        _UNDERFLOW_NONFINITE: "step size underflow (non-finite state)",
        _MAX_STEPS: f"{max_steps} steps attempted without finishing",
    }
    failures = [(i, when, reasons[code]) for i, (code, when, _) in enumerate(codes) if code]
    return out[:, 0], out[:, 1], failures
