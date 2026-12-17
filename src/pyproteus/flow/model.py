"""A loaded flow: placed mesh, unsteady velocity/pressure field and boundary (D-33, D-36).

:func:`load_flow` turns a flow solution (path or :class:`~pyproteus.flow.source.FlowSource`)
into a :class:`FlowModel`:

* the mesh placed in the simulation frame (:class:`~pyproteus.flow.placement.Placement`),
* a :class:`MeshSeriesField`: velocity (and pressure, if present) in SI units,
  linear in time by default (cubic Hermite optional), non-periodic by default
  (the series is played once), periodic on request with the period given or
  detected; velocity and pressure can be evaluated at a different time per point,
* the :class:`~pyproteus.flow.boundary.Boundary` with walls, inlets, outlets.

Unlike :class:`~pyproteus.flow.timefield.TimeInterpolator` (one time per call),
:class:`MeshSeriesField` takes a time per point, which the trajectory engine
needs (per-bubble times and phases), and carries the pressure.
"""

from __future__ import annotations

import os
import warnings
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from pyproteus.flow.boundary import Boundary, Plane, build_boundary
from pyproteus.flow.mesh import Location, UnstructuredMesh
from pyproteus.flow.placement import Placement
from pyproteus.flow.source import FieldMap, FlowSource, detect_field_names, read_flow_source
from pyproteus.numerics import matlab_round

__all__ = ["FlowModel", "MeshSeriesField", "load_flow"]

#: relative difference between the first and last stored step below which a
#: periodic series is taken to include the cycle's end point
PERIOD_MATCH_TOL = 1e-3
#: closing change (last step → step 0) over the smaller neighbouring step change
#: (step 0 → 1, last-1 → last) below which the last step repeats the first (B-332)
PERIOD_CLOSED_RATIO = 0.25
#: closing change over the smaller neighbouring step change from which, up to
#: :data:`PERIOD_JUMP`, the cycle is stored without its end point; outside, a warning
PERIOD_AMBIGUOUS = 0.5
PERIOD_JUMP = 4.0
#: ratio of quadratic-extrapolation errors (end point stored or not) below which the
#: second opinion is decisive, and below which it makes a contrary verdict unsure
#: (D-43; 0.6-0.7 never silently wrong on test sines and silent on test cycles)
PERIOD_EXTRAPOLATION_RATIO = 0.25
PERIOD_EXTRAPOLATION_VETO = 0.65
#: largest velocity change between consecutive stored steps, relative to the peak
#: speed, above which :func:`~pyproteus.flow.trajectories.generate_trajectories`
#: warns that the series is coarse in time (B-334)
COARSE_STEP_CHANGE = 0.25


def _speed(u: np.ndarray) -> float:
    """Largest pointwise speed of ``u`` (velocity rows, or scalars)."""
    u = np.asarray(u)
    return float(np.linalg.norm(u.reshape(u.shape[0], -1), axis=1).max(initial=0))


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return _speed(np.asarray(a) - np.asarray(b))


def _warn_period(evidence: str, *, without_end: bool) -> None:
    how = "without its end point" if without_end else "with its end point (last step = first)"
    warnings.warn(
        f"periodic series: cannot tell whether the last step repeats the first ({evidence}); "
        f"taken as stored {how}; pass period=",
        stacklevel=5,
    )


def _sub(loc: Location, sel: np.ndarray) -> Location:
    return Location(loc.cell[sel], loc.ref[sel], loc.nodes[sel], loc.weights[sel])


class MeshSeriesField:
    """Velocity (and optional pressure) on a fixed mesh from stored time steps.

    ``load(k)`` returns ``(velocity, pressure or None)`` arrays of step ``k``
    (point or cell data, see ``center``) in SI units. A FlowField: ``velocity``
    and ``inside``; also ``pressure`` and per-point times.

    Time: ``times`` strictly increasing. Non-periodic (default): defined on
    ``[t0, t_last]``, ``ValueError`` outside. Periodic: wrapped into one cycle;
    ``period=None`` detects it: ``t_last - t0`` when the last step repeats the
    first, else ``t_last - t0 + mean step`` (cycle stored without its end point;
    the closing interval interpolates back to step 0); warns when unsure
    (:meth:`_detect_period`). One step: steady.
    ``interpolation="linear"`` (default) or ``"cubic"`` (Hermite with
    finite-difference slopes over the neighbouring steps, C¹ in time).
    """

    def __init__(
        self,
        mesh: UnstructuredMesh,
        times: ArrayLike,
        load: Callable[[int], tuple[np.ndarray, np.ndarray | None]],
        *,
        center: str = "point",
        pressure_center: str | None = None,
        periodic: bool = False,
        period: float | None = None,
        interpolation: str = "linear",
        cache_size: int = 8,
    ) -> None:
        self.mesh = mesh
        self.times = np.asarray(times, dtype=np.float64).ravel()
        if self.times.size == 0 or np.any(np.diff(self.times) <= 0):
            raise ValueError("times must be non-empty and strictly increasing")
        if interpolation not in ("linear", "cubic"):
            raise ValueError(f"interpolation must be 'linear' or 'cubic', got {interpolation!r}")
        self.center = center
        self.pressure_center = pressure_center or center
        self.interpolation = interpolation
        self._load = load
        self._cache: OrderedDict[int, tuple[np.ndarray, np.ndarray | None]] = OrderedDict()
        self._cache_size = max(4, int(cache_size))
        self._loc: tuple[np.ndarray, Location] | None = None
        self.loads = 0
        #: largest speed over the steps read so far
        self.peak_speed = 0.0
        self.periodic = bool(periodic) and self.times.size > 1
        n = self.times.size
        span = float(self.times[-1] - self.times[0])
        if self.periodic:
            if period is None:
                period = self._detect_period(span)
            if not period >= span * (1 - 1e-12) or not period > 0:
                raise ValueError(f"period {period} must be >= t_last - t0 = {span}")
            if abs(period - span) <= 1e-9 * span:
                period = span
            self._knots = (
                self.times if period == span else np.append(self.times, self.times[0] + period)
            )
            # step index of each knot (the closing knot is step 0)
            self._knot_step = np.arange(self._knots.size) % n
            self.period = float(period)
        else:
            self._knots = self.times
            self._knot_step = np.arange(n)
            self.period = span

    def _detect_period(self, span: float) -> float:
        """``span`` if the last stored step repeats the first (cycle stored with its end
        point), else ``span + mean step`` (stored without it). Warns when unsure: give
        ``period=`` for real data.

        Two tests (B-332, D-43), with ``d(a, b)`` the largest pointwise speed of
        ``a - b``:

        * closing change ``d(u_last, u_0)`` against the neighbouring step changes
          ``d(u_1, u_0)`` and ``d(u_last, u_last-1)``. A repeated end point differs from
          step 0 by far less than a step: closed when identical within
          :data:`PERIOD_MATCH_TOL` of the peak speed or below
          :data:`PERIOD_CLOSED_RATIO` of the smaller neighbour. A cycle stored without
          its end point differs by about a step: open from :data:`PERIOD_AMBIGUOUS`
          to :data:`PERIOD_JUMP` times the smaller neighbour. Otherwise (half a step
          or less; a jump at the seam next to a flat step) unsure, taken as open.
        * second opinion (four steps or more): the last three steps extrapolated one
          step forward and the first three one step back (quadratic). Stored without
          its end point the next step is ``u_0`` and the previous ``u_last``; with it,
          ``u_1`` and ``u_last-1``. When the smaller total error is below
          :data:`PERIOD_EXTRAPOLATION_RATIO` of the larger, that hypothesis settles
          an unsure first test, or overrides a sure one (then unsure: an extremum
          between the last and first steps makes them nearly equal). Below
          :data:`PERIOD_EXTRAPOLATION_VETO` against a sure first test, unsure.
        """
        n = self.times.size
        u0, ul = self.step(0)[0], self.step(n - 1)[0]
        ref = max(_speed(u0), _speed(ul))
        d_closed = _dist(ul, u0)
        open_period = span + span / (n - 1)
        if ref == 0:
            return span
        match = d_closed <= PERIOD_MATCH_TOL * ref
        if n < 3:
            if not match:
                _warn_period(f"two steps (change {d_closed:.3g})", without_end=True)
            return span if match else open_period
        u1, um = self.step(1)[0], self.step(n - 2)[0]
        c_first, c_last = _dist(u1, u0), _dist(ul, um)
        small = min(c_first, c_last)
        r_small = d_closed / small if small > 0 else np.inf
        evidence = (
            f"closing change {d_closed:.3g}, neighbouring steps {c_first:.3g} and {c_last:.3g}"
        )
        if match or r_small < PERIOD_CLOSED_RATIO:
            closed, sure = True, True
        elif PERIOD_AMBIGUOUS <= r_small <= PERIOD_JUMP:
            closed, sure = False, True
        else:  # half a step or less, or a jump at the seam
            closed, sure = False, False
        if n >= 4:
            u2, um2 = self.step(2)[0], self.step(n - 3)[0]
            fwd, back = 3 * ul - 3 * um + um2, 3 * u0 - 3 * u1 + u2
            e_open = _dist(fwd, u0) + _dist(back, ul)
            e_closed = _dist(fwd, u1) + _dist(back, um)
            q = min(e_open, e_closed) / max(e_open, e_closed, np.finfo(float).tiny)
            favours_closed = e_closed < e_open
            evidence += (
                f"; extrapolation error {e_open:.3g} without the end point, {e_closed:.3g} with it"
            )
            if q < PERIOD_EXTRAPOLATION_RATIO and not (sure and favours_closed == closed):
                # decisive: settles an unsure first test, contradicts a sure one
                closed, sure = favours_closed, not sure
            elif favours_closed != closed and q < PERIOD_EXTRAPOLATION_VETO:
                sure = False
        if not sure:
            _warn_period(evidence, without_end=not closed)
        return span if closed else open_period

    # ------------------------------------------------------------------ steps
    def step(self, k: int) -> tuple[np.ndarray, np.ndarray | None]:
        if k in self._cache:
            self._cache.move_to_end(k)
            return self._cache[k]
        u, p = self._load(k)
        u = self.mesh.check_values(u, self.center, f"velocity step {k}")
        if p is not None:
            p = self.mesh.check_values(p, self.pressure_center, f"pressure step {k}")
        self.loads += 1
        self.peak_speed = max(self.peak_speed, _speed(u))
        self._cache[k] = (u, p)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return u, p

    @property
    def has_pressure(self) -> bool:
        return self.step(0)[1] is not None

    @property
    def dt_min(self) -> float:
        """Smallest stored time step (``inf`` for a steady field)."""
        return float(np.diff(self._knots).min()) if self._knots.size > 1 else np.inf

    def wrap(self, t: ArrayLike) -> np.ndarray:
        """Time in the stored series (periodic wrap; range check otherwise)."""
        t = np.asarray(t, dtype=np.float64)
        if self.times.size == 1:
            return np.zeros_like(t) + self.times[0]
        t0 = self.times[0]
        if self.periodic:
            tau = t0 + np.mod(t - t0, self.period)
            return np.where(tau < self._knots[-1], tau, t0)
        lo, hi = self.times[0], self.times[-1]
        eps = 1e-9 * max(abs(lo), abs(hi), hi - lo)
        if np.any(t < lo - eps) or np.any(t > hi + eps):
            bad = t[(t < lo - eps) | (t > hi + eps)]
            raise ValueError(
                f"time {bad.ravel()[0]:.6g} s is outside the flow series [{lo:.6g}, {hi:.6g}] s "
                "(non-periodic: set time_offset/warm-up within the series, or periodic=True)"
            )
        return np.clip(t, lo, hi)

    def _bracket(self, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = np.searchsorted(self._knots, tau, side="right") - 1
        k = np.clip(k, 0, self._knots.size - 2)
        a = (tau - self._knots[k]) / (self._knots[k + 1] - self._knots[k])
        return k, np.clip(a, 0.0, 1.0)

    def intervals(self, t_start: float, t_end: float) -> np.ndarray:
        """Knot intervals (``k``: from knot ``k`` to ``k + 1``) that meet the CFD times
        ``[t_start, t_end]``, in time order (wrapped if periodic; all of them once
        the window spans a period)."""
        t_start, t_end = sorted((float(t_start), float(t_end)))
        nk = self._knots.size
        if nk == 1:
            return np.zeros(0, dtype=int)
        if self.periodic and t_end - t_start >= self.period:
            return np.arange(nk - 1)
        tau = float(self.wrap(t_start))
        k0 = int(self._bracket(np.asarray(tau))[0])
        if self.periodic:
            # knots unwrapped over two cycles, walked up to the window end
            ext = np.concatenate([self._knots[:-1], self._knots + self.period])
            end = tau + (t_end - t_start)
            k1 = max(k0, int(np.searchsorted(ext, end, side="left")) - 1)
            return np.arange(k0, k1 + 1) % (nk - 1)
        k1 = int(np.searchsorted(self._knots, self.wrap(t_end), side="left")) - 1
        return np.arange(k0, min(max(k0, k1), nk - 2) + 1)

    def step_change(self, t_start: float, t_end: float, max_intervals: int = 64) -> float:
        """Largest velocity change (pointwise speed of the difference) between
        consecutive stored steps over :meth:`intervals` ``(t_start, t_end)``, relative
        to the largest speed of all steps read so far (these included: a flow
        starting from rest is compared with its peak, not with the quiet window).
        0 for a steady field.

        Reads the two steps of up to ``max_intervals`` intervals, evenly spread over
        the window when it has more (a long window may miss its steepest interval),
        from the last to the first so that the window start stays in the step cache.
        """
        ks = self.intervals(t_start, t_end)
        if ks.size == 0:
            return 0.0
        if ks.size > max_intervals:
            ks = ks[np.unique(matlab_round(np.linspace(0, ks.size - 1, max_intervals)).astype(int))]
        worst = 0.0
        for k in ks[::-1]:
            b = self.step(int(self._knot_step[k + 1]))[0]
            a = self.step(int(self._knot_step[k]))[0]
            worst = max(worst, _dist(b, a))
        return worst / self.peak_speed if self.peak_speed > 0 else 0.0

    def _hermite_terms(self, k: int) -> tuple[list[int], list[float]]:
        """Steps and time spans for the slopes at knots ``k`` and ``k + 1``."""
        nk = self._knots.size
        idx, dts = [], []
        for j in (k, k + 1):
            if self.periodic:
                jm = (j - 1) % (nk - 1)
                jp = (j + 1) % (nk - 1)
                tm = self._knots[j - 1] if j > 0 else self._knots[-2] - self.period
                tp = self._knots[j + 1] if j + 1 < nk else self._knots[1] + self.period
            else:
                jm, jp = max(j - 1, 0), min(j + 1, nk - 1)
                tm, tp = self._knots[jm], self._knots[jp]
            idx += [int(self._knot_step[jm]), int(self._knot_step[jp])]
            dts.append(float(tp - tm))
        return idx, dts

    def _interp(self, loc: Location, t: np.ndarray, which: int) -> np.ndarray:
        n = loc.cell.size
        center = self.center if which == 0 else self.pressure_center
        if self.times.size == 1:
            return self.mesh.sample(loc, self.step(0)[which], center)
        tau = self.wrap(np.broadcast_to(t, (n,)))
        k, a = self._bracket(tau)
        out = None
        for kv in np.unique(k):
            sel = np.flatnonzero(k == kv)
            ls = _sub(loc, sel)
            s0, s1 = int(self._knot_step[kv]), int(self._knot_step[kv + 1])
            f0 = self.mesh.sample(ls, self.step(s0)[which], center)
            f1 = self.mesh.sample(ls, self.step(s1)[which], center)
            av = a[sel].reshape((-1,) + (1,) * (f0.ndim - 1))
            if self.interpolation == "linear":
                val = (1 - av) * f0 + av * f1
            else:
                h = float(self._knots[kv + 1] - self._knots[kv])
                idx, dts = self._hermite_terms(int(kv))
                fs = [self.mesh.sample(ls, self.step(i)[which], center) for i in idx]
                m0 = (fs[1] - fs[0]) / dts[0]
                m1 = (fs[3] - fs[2]) / dts[1]
                a2, a3 = av * av, av * av * av
                val = (
                    (2 * a3 - 3 * a2 + 1) * f0
                    + (a3 - 2 * a2 + av) * h * m0
                    + (-2 * a3 + 3 * a2) * f1
                    + (a3 - a2) * h * m1
                )
            if out is None:
                out = np.zeros((n, *val.shape[1:]))
            out[sel] = val
        return out if out is not None else np.zeros((0,))

    # -------------------------------------------------------------- FlowField
    def locate(self, points: ArrayLike) -> Location:
        """Mesh location with a one-entry cache (the integrator asks velocity and
        inside at the same points)."""
        p = np.atleast_2d(np.asarray(points, dtype=np.float64))
        if (
            self._loc is not None
            and self._loc[0].shape == p.shape
            and np.array_equal(self._loc[0], p)
        ):
            return self._loc[1]
        loc = self.mesh.locate(p)
        self._loc = (p.copy(), loc)
        return loc

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.mesh.bounds

    @property
    def time_range(self) -> tuple[float, float]:
        if self.periodic or self.times.size == 1:
            return (-np.inf, np.inf)
        return (float(self.times[0]), float(self.times[-1]))

    def velocity(self, points: ArrayLike, t: ArrayLike = 0.0) -> np.ndarray:
        """Velocity (n, 3) at ``points``, each at its own time if ``t`` is (n,); 0 outside."""
        loc = self.locate(points)
        if loc.cell.size == 0:
            return np.zeros((0, 3))
        return self._interp(loc, np.asarray(t, dtype=float), 0)

    def pressure(self, points: ArrayLike, t: ArrayLike = 0.0) -> np.ndarray | None:
        """Pressure (n,) at ``points`` (``None`` if the series has none); 0 outside."""
        if not self.has_pressure:
            return None
        loc = self.locate(points)
        if loc.cell.size == 0:
            return np.zeros(0)
        return self._interp(loc, np.asarray(t, dtype=float), 1)

    def inside(self, points: ArrayLike, t: ArrayLike = 0.0) -> np.ndarray:
        return self.locate(points).inside


@dataclass
class FlowModel:
    """A loaded, placed flow: ``mesh``, ``field`` (:class:`MeshSeriesField`),
    ``boundary``, and the inputs (``field_map``, ``placement``, ``source_info``)."""

    mesh: UnstructuredMesh
    field: MeshSeriesField
    boundary: Boundary
    field_map: FieldMap
    placement: Placement
    source_info: dict[str, Any]

    @property
    def has_pressure(self) -> bool:
        return self.field.has_pressure

    def vessel_mask(self, grid_x: ArrayLike, grid_y: ArrayLike, grid_z: ArrayLike,
                    method: str = "voxelise") -> np.ndarray:  # fmt: skip
        """Acoustic vessel mask from the flow mesh boundary (see :meth:`Boundary.vessel_mask`)."""
        return self.boundary.vessel_mask(grid_x, grid_y, grid_z, method=method, mesh=self.mesh)


def _detection_velocity(
    field: MeshSeriesField, n_steps: int
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Outward normal velocity at boundary triangles for the open-boundary detection:
    the largest magnitude over up to ``n_steps`` evenly spaced stored steps, with the
    sign of the mean."""

    def f(centroids: np.ndarray, normals: np.ndarray) -> np.ndarray:
        n = field.times.size
        ks = np.unique(matlab_round(np.linspace(0, n - 1, min(n, max(1, n_steps)))).astype(int))
        # probe just inside the cell owning each triangle
        loc = field.mesh.locate(centroids - 1e-6 * _local_size(field.mesh) * normals)
        miss = ~loc.inside
        if miss.any():  # retry missing ones at the centroid itself (on the face)
            loc2 = field.mesh.locate(centroids[miss])
            loc = Location(
                np.where(miss, -1, loc.cell), loc.ref.copy(), loc.nodes.copy(), loc.weights.copy()
            )
            idx = np.flatnonzero(miss)
            loc.cell[idx] = loc2.cell
            loc.ref[idx], loc.nodes[idx], loc.weights[idx] = loc2.ref, loc2.nodes, loc2.weights
        vals = []
        for k in ks:
            u = field.mesh.sample(loc, field.step(int(k))[0], field.center)
            vals.append(np.einsum("ij,ij->i", u, normals))
        v = np.array(vals)
        mag = np.abs(v).max(axis=0)
        return np.where(v.mean(axis=0) < 0, -mag, mag)

    return f


def _local_size(mesh: UnstructuredMesh) -> float:
    return float(np.median(np.linalg.norm(mesh.cell_hi - mesh.cell_lo, axis=1)))


def load_flow(
    source: FlowSource | str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    placement: Placement | dict[str, Any] | None = None,
    velocity: str | Sequence[str] | None = None,
    pressure: str | bool | None = None,
    periodic: bool = False,
    period: float | None = None,
    time_interpolation: str = "linear",
    inlets: Sequence[str | Plane] | None = None,
    outlets: Sequence[str | Plane] | None = None,
    walls: Sequence[str | Plane] | None = None,
    use_tags: bool = True,
    open_threshold: float = 0.01,
    detect_steps: int = 8,
    read_kwargs: dict[str, Any] | None = None,
) -> FlowModel:
    """Load and place a flow solution, with its boundary (see the module docstring).

    Parameters
    ----------
    source
        A :class:`FlowSource` or anything :func:`read_flow_source` opens.
    placement
        Frame and units (:class:`Placement` or its settings dict).
    velocity, pressure
        Field names (:func:`detect_field_names`; auto-detected when ``None``;
        ``pressure=False`` ignores pressure).
    periodic, period
        Time handling (D-36): non-periodic by default.
    time_interpolation
        ``"linear"`` (default) or ``"cubic"``.
    inlets, outlets, walls, use_tags, open_threshold, detect_steps
        Boundary roles (:func:`~pyproteus.flow.boundary.build_boundary`);
        ``use_tags=False`` ignores the mesh tags; the open-boundary detection
        looks at up to ``detect_steps`` stored steps.
    """
    if not isinstance(source, FlowSource):
        source = read_flow_source(source, **(read_kwargs or {}))
    pl = Placement.from_settings(placement).resolve(source.points)
    fm = detect_field_names(source.fields(0), velocity, pressure)
    points = pl.apply_points(source.points)
    mesh = UnstructuredMesh(points, source.cells)
    f0 = source.fields(0)
    vc = fm.velocity_data(f0).center
    pd0 = fm.pressure_data(f0)
    pc = pd0.center if pd0 is not None else None

    def load(k: int) -> tuple[np.ndarray, np.ndarray | None]:
        f = source.fields(k)
        u = pl.apply_vectors(fm.velocity_data(f).values)
        pdat = fm.pressure_data(f)
        p = None if pdat is None else pl.apply_pressure(pdat.values)
        return u, p

    field = MeshSeriesField(
        mesh,
        pl.apply_times(source.times),
        load,
        center=vc,
        pressure_center=pc,
        periodic=periodic,
        period=None if period is None else float(period),
        interpolation=time_interpolation,
    )
    boundary = build_boundary(
        mesh,
        patches=source.patches if use_tags else None,
        patch_roles=source.patch_roles if use_tags else None,
        normal_velocity=_detection_velocity(field, detect_steps),
        inlets=inlets,
        outlets=outlets,
        walls=walls,
        open_threshold=open_threshold,
    )
    info = {
        "kind": source.kind,
        "n_steps": int(source.n_steps),
        "times": [float(t) for t in field.times],
        "n_points": int(points.shape[0]),
        "n_cells": int(mesh.n_cells),
        "cell_types": [k for k, _ in mesh.blocks],
        "velocity": fm.velocity,
        "pressure": fm.pressure,
        "periodic": field.periodic,
        "period": field.period,
        "time_interpolation": time_interpolation,
        "boundary": boundary.summary(),
    }
    return FlowModel(mesh, field, boundary, fm, pl, info)
