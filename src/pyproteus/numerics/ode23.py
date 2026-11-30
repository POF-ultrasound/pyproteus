"""``ode23``: explicit Runge–Kutta 3(2) (Bogacki–Shampine) with MATLAB's interface.

Written from published sources only:

- P. Bogacki, L. F. Shampine, "A 3(2) pair of Runge-Kutta formulas",
  Appl. Math. Lett. 2 (1989) 321-325: the 4-stage FSAL pair, advanced with the
  3rd-order solution (local extrapolation); the free C1 cubic Hermite
  interpolant on each step (from ``y``, ``ynew`` and the slopes at both ends).
- L. F. Shampine, M. W. Reichelt, "The MATLAB ODE Suite", SIAM J. Sci. Comput.
  18 (1997) 1-22: ode23 is this pair with the cubic Hermite interpolant; event
  location finds zeros of the event functions on the interpolant; the step is
  reduced after a failure and not increased right after one.
- E. Hairer, S. P. Nørsett, G. Wanner, *Solving Ordinary Differential
  Equations I* (2nd ed., Springer 1993), §II.4 (step-size control, starting
  step size).
- MATLAB's public documentation of ``ode23``/``odeset`` for the interface:
  ``tspan`` with 2 entries (output at every step, ``Refine`` points per step,
  default 1 for ode23) versus more entries (output only there); the error test
  ``|e(i)| <= max(RelTol*|y(i)|, AbsTol(i))`` (``NormControl``: on norms);
  ``MaxStep`` default ``|tspan(end) - tspan(1)| / 10``; ``InitialStep``;
  ``Events``: ``[value, isterminal, direction] = events(t, y)``, a zero of
  ``value(i)`` approached in ``direction(i)`` (0: either, 1: increasing,
  -1: decreasing) is an event, a terminal one stops the integration and the
  output ends with the event point (also with a many-point ``tspan``).

Choices the sources leave open (documented here, not tuned to reproduce any
other solver step for step); step control is that of :func:`ode45` with the
order of this pair:

- error measure as in :func:`ode45`: ``err = max_i |h (f @ E)_i| /
  max(|y_i|, |ynew_i|, AbsTol_i/RelTol)``, step accepted when ``err <= RelTol``;
- new step ``h * min(facmax, max(facmin, 0.8 (RelTol/err)^(1/3)))`` (exponent
  1/(q+1) for the embedded order q = 2; safety factor 0.8, one of the standard
  values in Hairer et al. §II.4, chosen over ode45's 0.9 because with 0.9 the
  global error against a high-accuracy reference was ~1.4x larger, at the
  edge of the D-13 class), ``facmin = 0.2``, ``facmax = 10``,
  ``facmax = 1`` right after a rejection; starting step from Hairer et al.
  §II.4 with exponent 1/3; ``InitialStep`` overrides it; same landing,
  smallest-step and validation rules as :func:`ode45`, plus: a step whose
  leftover to ``tfinal`` would be below the smallest step lands on ``tfinal``
  (no eps-sized last step after accumulated round-off);
- events (documented semantics: an event is where ``g_i`` is zero or changes
  sign): ``g_i`` has an event in a step when its sign
  (-1, 0, +1) differs between the left and right ends, ``direction`` filtering
  on the sign of that change (so +1 -> 0 is a decreasing event and 0 -> +1 an
  increasing one). A function that is exactly zero at ``t0`` fires when it
  leaves zero, but that event is never terminal (otherwise every such
  integration would stop at once). It is located on the interpolant by Illinois regula falsi with
  a bisection safeguard (so that piecewise-constant event functions, like
  PROTEUS' exit-vessel index, converge to the jump), to a bracket of
  ``16 eps max(|t|)``; the reported ``te`` is the bracket end where the sign
  has changed, ``ye`` the interpolant there. A component that reaches exactly
  zero through an event and then goes on to the opposite sign (within the
  step or in a later one) makes one crossing, not two; going back to the
  sign it came from is a new event (e.g. re-entering a vessel). Several components changing in
  one step are reported in time order; integration stops at the first
  terminal one. A sign change and back within one step is not seen (as in any
  step-wise detection), so ``MaxStep`` must be below the shortest excursion
  that matters (for streamlines: below a voxel transit, as PROTEUS'
  ``get_step_size`` sets it). ``isterminal`` and ``direction`` are read once,
  at ``t0`` (MATLAB's docs do not say they may change).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .ode45 import _EPS, _FACMAX, _FACMIN, _KNOWN, ODEResult, ODEStats, _scaled_rms

__all__ = ["ode23"]

# Bogacki & Shampine (1989). _A[i, j]: coefficient of slope f_j in stage i.
_C = np.array([0.0, 1 / 2, 3 / 4, 1.0])
_A = np.zeros((4, 4))
_A[1, :1] = [1 / 2]
_A[2, :2] = [0.0, 3 / 4]
_A[3, :3] = [2 / 9, 1 / 3, 4 / 9]
#: 3rd-order weights (equal to the last stage row: first same as last).
_B = _A[3].copy()
#: Error weights b3 - b2 (b2 = [7/24, 1/4, 1/3, 1/8]: embedded 2nd-order weights).
_E = np.array([2 / 9 - 7 / 24, 1 / 3 - 1 / 4, 4 / 9 - 1 / 3, -1 / 8])
#: Controller exponent 1/(q+1), q = 2.
_EXPO = 1 / 3
#: Safety factor 0.8 (one of the standard values in Hairer et al. §II.4).
_SAFETY = 0.8

#: ``events(t, y) -> (value, isterminal, direction)``.
EventFcn = Callable[[float, np.ndarray], tuple[ArrayLike, ArrayLike, ArrayLike]]


def _hermite(y, ynew, f0, f1, h, theta):
    """Cubic Hermite interpolant at ``t + theta*h`` (Bogacki & Shampine 1989)."""
    th2 = theta * theta
    th3 = th2 * theta
    return (
        (2 * th3 - 3 * th2 + 1) * y
        + (th3 - 2 * th2 + theta) * h * f0
        + (-2 * th3 + 3 * th2) * ynew
        + (th3 - th2) * h * f1
    )


def _step_interpolant(t, x, x_next, f0, f1, h):
    """Interpolant on the accepted step ``[t, t + h]`` as a function of time."""
    return lambda tq: _hermite(x, x_next, f0, f1, h, (tq - t) / h)


def _crossed(g_left: np.ndarray, g_right: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Components whose sign changes from left to right, in an allowed direction."""
    change = np.sign(g_right) - np.sign(g_left)
    return (change != 0) & (direction * change >= 0)


def ode23(
    fun: Callable[[float, np.ndarray], ArrayLike],
    tspan: ArrayLike,
    y0: ArrayLike,
    options: Mapping[str, Any] | None = None,
) -> ODEResult:
    """MATLAB-style ``[t, y, te, ye, ie] = ode23(odefun, tspan, y0, options)``.

    Parameters
    ----------
    fun
        ``fun(t, y) -> dy`` with ``y`` a 1-D array of length ``neq``.
    tspan
        ``[t0, tf]`` (output at every step, refined by ``Refine``) or more
        points, strictly monotone (output at exactly those points). ``tf < t0``
        integrates backwards.
    y0
        Initial state (flattened in column-major order like MATLAB's ``y0(:)``).
    options
        :func:`~pyproteus.numerics.odeset` dictionary: ``RelTol`` (1e-3),
        ``AbsTol`` (1e-6, scalar or per component), ``NormControl``
        (``"off"``), ``MaxStep`` (``|tf - t0|/10``), ``InitialStep``
        (automatic), ``Refine`` (1), ``OutputFcn``, ``Events``
        (``events(t, y) -> (value, isterminal, direction)``).

    Returns
    -------
    ODEResult
        ``t, y`` (unpackable) plus ``te``, ``ye``, ``ie`` (0-based event
        component) for located events. After a terminal event the output ends
        with ``(te[-1], ye[-1])`` and ``stopped`` is true.
    """
    opts = dict(options or {})
    unknown = set(opts) - _KNOWN
    if unknown:
        raise ValueError(f"unsupported ode23 options: {sorted(unknown)}")

    tspan = np.asarray(tspan, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(tspan)):
        raise ValueError("tspan must be finite")
    if tspan.size < 2:
        raise ValueError("tspan must have at least 2 elements")
    t_start, t_end = float(tspan[0]), float(tspan[-1])
    if t_start == t_end:
        raise ValueError("the last entry of tspan must differ from the first")
    sign = 1.0 if t_end > t_start else -1.0
    if np.any(sign * np.diff(tspan) <= 0):
        raise ValueError("tspan must be strictly increasing or strictly decreasing")
    x0 = np.asarray(y0, dtype=np.float64).reshape(-1, order="F").copy()
    n = x0.size

    rtol = float(opts.get("RelTol", 1e-3))
    atol = np.asarray(opts.get("AbsTol", 1e-6), dtype=np.float64).reshape(-1)
    if atol.size not in (1, n):
        raise ValueError("AbsTol must be a scalar or have one entry per equation")
    if rtol <= 0 or np.any(atol <= 0):
        raise ValueError("RelTol and AbsTol must be positive")
    if rtol <= 10 * _EPS:
        raise ValueError("RelTol must exceed 10*eps")
    atol = np.broadcast_to(atol, (n,)).copy()
    norm_control = str(opts.get("NormControl", "off")).lower() == "on"
    if norm_control and np.any(atol != atol[0]):
        raise ValueError("NormControl 'on' needs a scalar AbsTol")
    span = abs(t_end - t_start)
    max_step = float(opts.get("MaxStep", 0.1 * span))
    if max_step <= 0:
        raise ValueError("MaxStep must be positive")
    if max_step <= 10 * _EPS * max(abs(t_start), abs(t_end), span):
        raise ValueError("MaxStep is below the smallest representable step on tspan")
    refine = int(opts.get("Refine", 1))
    if refine < 1:
        raise ValueError("Refine must be a positive integer")
    output_fcn = opts.get("OutputFcn")
    events: EventFcn | None = opts.get("Events")
    floor = atol / rtol

    stats = ODEStats()

    def rhs(t: float, x: np.ndarray) -> np.ndarray:
        stats.nfevals += 1
        out = np.asarray(fun(t, x), dtype=np.float64).reshape(-1, order="F")
        if out.size != n:
            raise ValueError(f"odefun returned {out.size} values, expected {n}")
        return out

    def scaled_error(x: np.ndarray, x_next: np.ndarray, est: np.ndarray) -> float:
        if norm_control:
            denom = max(np.linalg.norm(x), np.linalg.norm(x_next), float(floor[0]))
            return float(np.linalg.norm(est)) / denom
        denom = np.maximum(np.maximum(np.abs(x), np.abs(x_next)), floor)
        return float(np.max(np.abs(est) / denom)) if n else 0.0

    def min_step(t: float) -> float:
        return 10 * _EPS * max(abs(t), span)

    n_ev = 0
    if events is not None:

        def eval_events(t: float, x: np.ndarray):
            value, term, direc = events(t, x)
            value = np.asarray(value, dtype=np.float64).reshape(-1)
            if value.size != n_ev:
                raise ValueError(f"Events returned {value.size} values, expected {n_ev}")
            return value, term, direc

        v0, term0, dir0 = events(t_start, x0.copy())
        g_prev = np.asarray(v0, dtype=np.float64).reshape(-1)
        n_ev = g_prev.size
        zero_from = np.zeros(n_ev)
        terminal = np.broadcast_to(np.asarray(term0).reshape(-1) != 0, (n_ev,)).copy()
        ev_dir = np.broadcast_to(
            np.sign(np.asarray(dir0, dtype=np.float64).reshape(-1)), (n_ev,)
        ).copy()

    t = t_start
    x = x0
    k = np.empty((n, 4))
    k[:, 0] = rhs(t, x)

    # Starting step: Hairer, Nørsett & Wanner, §II.4 (order-2 estimate, exponent 1/3).
    if opts.get("InitialStep") is not None:
        step = float(opts["InitialStep"])
        if step <= 0:
            raise ValueError("InitialStep must be positive")
    elif not np.all(np.isfinite(k[:, 0])):
        step = max_step
    else:
        sc = atol + np.abs(x) * rtol
        d0 = _scaled_rms(x, sc)
        d1 = _scaled_rms(k[:, 0], sc)
        h0 = 1e-6 if (d0 < 1e-5 or d1 < 1e-5) else 0.01 * d0 / d1
        h0 = min(h0, max_step, span)
        k1 = rhs(t + sign * h0, x + sign * h0 * k[:, 0])
        d2 = _scaled_rms(k1 - k[:, 0], sc) / h0
        if not (np.isfinite(d1) and np.isfinite(d2)):
            step = h0
        else:
            dm = max(d1, d2)
            h1 = max(1e-6, h0 * 1e-3) if dm <= 1e-15 else (0.01 / dm) ** _EXPO
            step = min(100 * h0, h1)
    step = min(max(step, min_step(t)), max_step, span)

    many = tspan.size > 2
    tout: list[float] = [t_start]
    yout: list[np.ndarray] = [x0.copy()]
    t_steps: list[float] = [t_start]
    y_steps: list[np.ndarray] = [x0.copy()]
    te_list: list[float] = []
    ye_list: list[np.ndarray] = []
    ie_list: list[int] = []
    next_out = 1
    stopped = False
    message = ""
    if output_fcn is not None:
        output_fcn(tspan.copy(), x0.copy(), "init")

    finished = False
    while not finished:
        hmin = min_step(t)
        step = min(max_step, max(hmin, step))
        rejected = False
        while True:
            remaining = abs(t_end - t)
            # Land on t_end when 1.01*step reaches it (within MaxStep), or when the
            # leftover would be below the smallest step (MaxStep exceeded by < hmin).
            last = (1.01 * step >= remaining and remaining <= max_step) or (
                remaining - step <= hmin
            )
            if last:
                step = remaining
            h = sign * step
            for i in range(1, 3):
                k[:, i] = rhs(t + _C[i] * h, x + h * (k[:, :i] @ _A[i, :i]))
            t_next = t_end if last else t + h
            h = t_next - t
            x_next = x + h * (k[:, :3] @ _B[:3])
            k[:, 3] = rhs(t_next, x_next)
            err = scaled_error(x, x_next, abs(h) * (k @ _E))
            if err <= rtol:
                break
            stats.nfailed += 1
            if step <= hmin:
                message = (
                    f"ode23 stopped at t = {t:.6e}: the error test fails even at the "
                    f"smallest allowed step ({hmin:.3e})."
                )
                warnings.warn(message, RuntimeWarning, stacklevel=2)
                break
            rejected = True
            factor = max(_FACMIN, _SAFETY * (rtol / err) ** _EXPO) if np.isfinite(err) else _FACMIN
            step = max(hmin, step * min(1.0, factor))
        if message:
            stopped = True
            break
        stats.nsteps += 1

        interp = _step_interpolant(t, x, x_next, k[:, 0].copy(), k[:, 3].copy(), h)

        # Events in (t, t_next]: located on the interpolant, in time order.
        t_stop = None  # time of a terminal event in this step
        if events is not None:
            g_next = eval_events(t_next, x_next)[0]
            # A component that reached exactly zero through an event (from sign
            # zero_from) and goes on to the opposite sign continues that crossing:
            # not a second event. Going back to zero_from is a new event.
            g_left = g_prev.copy()
            cont = (g_left == 0) & (zero_from != 0) & (np.sign(g_next) == -zero_from)
            g_left[cont] = g_next[cont]
            fired_from = np.zeros(n_ev)  # sign before the event, for components that fired
            a, g_a = t, g_left
            while True:
                hit = _crossed(g_a, g_next, ev_dir)
                if not hit.any():
                    break
                te, ye, comps = _locate(eval_events, interp, a, g_a, t_next, g_next, hit, ev_dir)
                for c in comps:
                    te_list.append(te)
                    ye_list.append(ye)
                    ie_list.append(int(c))
                fired_from[comps] = np.sign(g_a[comps])
                # Leaving an exact zero at t0 is reported but never terminal.
                from_t0_zero = (a == t_start) & (g_a[comps] == 0)
                if (terminal[comps] & ~from_t0_zero).any():
                    t_stop = te
                    x_stop = ye
                    break
                g_te = eval_events(te, ye)[0]
                same = (
                    (g_te[comps] == 0)
                    & (np.sign(g_next[comps]) != 0)
                    & (np.sign(g_next[comps]) != np.sign(g_a[comps]))
                )
                g_te[comps[same]] = g_next[comps[same]]
                a, g_a = te, g_te
            reached_zero = (g_next == 0) & (fired_from != 0)
            zero_from = np.where(g_next != 0, 0.0, np.where(reached_zero, fired_from, zero_from))
            g_prev = g_next

        t_end_step = t_next if t_stop is None else t_stop
        new_t: list[float] = []
        new_y: list[np.ndarray] = []
        if many:
            while next_out < tspan.size and (
                sign * (t_end_step - tspan[next_out]) > 0
                or (t_stop is None and tspan[next_out] == t_next)
            ):
                tq = float(tspan[next_out])
                new_t.append(tq)
                new_y.append(x_next.copy() if tq == t_next else interp(tq))
                next_out += 1
        else:
            for j in range(1, refine):
                tq = t + h * (j / refine)
                if sign * (t_end_step - tq) <= 0:
                    break
                new_t.append(tq)
                new_y.append(interp(tq))
            if t_stop is None:
                new_t.append(t_next)
                new_y.append(x_next.copy())
        if t_stop is not None:
            new_t.append(t_stop)
            new_y.append(x_stop.copy())
        tout.extend(new_t)
        yout.extend(new_y)
        if t_stop is None:
            t_steps.append(t_next)
            y_steps.append(x_next.copy())
        else:
            t_steps.append(t_stop)
            y_steps.append(x_stop.copy())

        finished = last or t_stop is not None
        if t_stop is not None:
            stopped = True
        stop = (
            output_fcn is not None and new_t and output_fcn(np.array(new_t), np.array(new_y).T, "")
        )
        if stop:
            stopped = stopped or not last
            finished = True
        if finished:
            break
        factor = _FACMAX if err == 0 else _SAFETY * (rtol / err) ** _EXPO
        step *= min(1.0 if rejected else _FACMAX, max(_FACMIN, factor))
        t, x = t_next, x_next
        k[:, 0] = k[:, 3]

    if output_fcn is not None:
        output_fcn(np.empty(0), np.empty((n, 0)), "done")

    return ODEResult(
        t=np.array(tout),
        y=np.array(yout).reshape(len(tout), n),
        t_steps=np.array(t_steps),
        y_steps=np.array(y_steps).reshape(len(t_steps), n),
        stats=stats,
        stopped=stopped,
        message=message,
        te=np.array(te_list),
        ye=np.array(ye_list).reshape(len(te_list), n),
        ie=np.array(ie_list, dtype=np.intp),
    )


def _locate(eval_events, interp, a, g_a, b, g_b, hit, direction):
    """Earliest event in ``(a, b]`` among components ``hit``.

    Illinois regula falsi on the earliest secant estimate, with bisection when
    the bracket does not halve over two iterations (piecewise-constant event
    functions). Returns ``(te, ye, components)`` with ``te`` the bracket end
    where the event has happened.
    """
    tol = 16 * _EPS * max(abs(a), abs(b))
    y_b = interp(b)
    g_a = g_a.copy()
    g_b = g_b.copy()
    fa = g_a.copy()  # Illinois-weighted end values
    fb = g_b.copy()
    side = 0  # which end was kept last (-1 left, +1 right)
    width_hist = [abs(b - a)]
    flat = False  # last probe returned an end value: piecewise constant, bisect
    while abs(b - a) > tol:
        # Secant estimate per hit component; take the earliest.
        idx = np.nonzero(hit)[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = a - fa[idx] * (b - a) / (fb[idx] - fa[idx])
        s = s[np.isfinite(s)]
        bisect = flat or (len(width_hist) >= 3 and abs(b - a) > 0.5 * width_hist[-3])
        if bisect or s.size == 0:
            tm = a + 0.5 * (b - a)
        else:
            tm = s[np.argmin((s - a) / (b - a))]
            lo, hi = sorted((a, b))
            tm = min(max(tm, lo), hi)
            margin = 0.5 * tol
            if abs(tm - a) < margin:
                tm = a + np.copysign(margin, b - a)
            elif abs(b - tm) < margin:
                tm = b - np.copysign(margin, b - a)
        y_m = interp(tm)
        g_m = eval_events(tm, y_m)[0]
        flat = bool(np.all(g_m[idx] == g_a[idx]) or np.all(g_m[idx] == g_b[idx]))
        hit_m = _crossed(g_a, g_m, direction)
        if hit_m.any():
            b, g_b, y_b, hit = tm, g_m, y_m, hit_m
            fb = g_m.copy()
            if side == 1:
                fa[idx] *= 0.5
            side = 1
        else:
            a, g_a = tm, g_m
            fa = g_m.copy()
            hit = _crossed(g_a, g_b, direction)
            if side == -1:
                fb[idx] *= 0.5
            side = -1
        width_hist.append(abs(b - a))
    return float(b), y_b, np.nonzero(hit)[0]
