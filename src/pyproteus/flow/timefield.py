"""Time-dependent flow from stored steps: linear in time, optional periodic wrap (D-15 addition).

A series on a fixed geometry is a list of times and a loader ``load(k)`` for
step ``k``. ``load(k)`` returns either

* a velocity array (point or cell data on ``mesh``, an
  :class:`~pyproteus.flow.mesh.UnstructuredMesh`): the points are located once
  per call and both bracketing steps are interpolated with the same weights; or
* any steady :class:`~pyproteus.flow.field.FlowField` (``mesh=None``): the two
  bracketing fields are evaluated and blended.

Only a window of ``cache_size`` (default 2) loaded steps is kept, so a long
series read lazily from disk (``FlowSource.steps(k)``) costs two steps of memory.
The velocity is continuous but only C⁰ in time at stored steps; an integrator
should not step across many data steps at once.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from pyproteus.flow.mesh import UnstructuredMesh


class TimeInterpolator:
    """``u(x, t)`` linear in ``t`` between stored steps (a FlowField).

    ``times`` strictly increasing. Non-periodic: defined on ``[t0, t_last]``
    (``ValueError`` outside). Periodic: ``t`` is wrapped into one cycle
    ``[t0, t0 + period)``; with ``period=None`` the period is ``t_last - t0``
    (the last stored step is the end of the cycle, i.e. the same state as step
    0); with ``period > t_last - t0`` the closing interval ``[t_last, t0 + period]``
    interpolates from the last step back to step 0 (cycle stored without its
    end point). One stored step is a steady field.
    """

    def __init__(
        self,
        times: ArrayLike,
        load: Callable[[int], Any],
        *,
        mesh: UnstructuredMesh | None = None,
        center: str = "point",
        periodic: bool = False,
        period: float | None = None,
        cache_size: int = 2,
    ) -> None:
        self.times = np.asarray(times, dtype=np.float64).ravel()
        if self.times.size == 0:
            raise ValueError("no time steps")
        if np.any(np.diff(self.times) <= 0) or not np.all(np.isfinite(self.times)):
            raise ValueError("times must be finite and strictly increasing")
        self._load, self.mesh, self.center = load, mesh, center
        self.periodic = bool(periodic)
        span = float(self.times[-1] - self.times[0])
        if period is None or abs(period - span) <= 1e-9 * max(abs(period), span):
            period = span  # a nominal period equal to the stored span, up to rounding
        if self.periodic:
            if not period > 0 or period < span:
                raise ValueError(f"period {period} must be > 0 and >= t_last - t0 = {span}")
            # knots of one cycle; the closing knot t0 + period maps to step 0
            knots = self.times if period == span else np.append(self.times, self.times[0] + period)
            self._knots = knots
        self.period = float(period)
        self._cache: OrderedDict[int, Any] = OrderedDict()
        self._cache_size = max(2, int(cache_size))
        self.loads = 0  # number of load() calls (to check laziness)

    @classmethod
    def from_steps(cls, steps: Sequence[tuple[float, Any]], **kwargs: Any) -> TimeInterpolator:
        """From an in-memory list of ``(t, velocity array or FlowField)``."""
        times = [t for t, _ in steps]
        return cls(times, lambda k: steps[k][1], **kwargs)

    # ------------------------------------------------------------------ steps
    def step(self, k: int) -> Any:
        """Step ``k`` (loaded on first use, LRU window of ``cache_size``)."""
        if k in self._cache:
            self._cache.move_to_end(k)
            return self._cache[k]
        data = self._load(k)
        self.loads += 1
        if self.mesh is not None:
            data = self.mesh.check_values(data, self.center, f"step {k}")
        self._cache[k] = data
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return data

    def bracket(self, t: float) -> tuple[int, int, float]:
        """``(k0, k1, a)``: ``u(t) = (1 - a) u_k0 + a u_k1`` with ``0 <= a < 1``."""
        t = float(t)
        n = self.times.size
        if n == 1:
            return 0, 0, 0.0
        if not self.periodic:
            t0, t1 = self.times[0], self.times[-1]
            if not t0 <= t <= t1:
                raise ValueError(f"t = {t} is outside the stored series [{t0}, {t1}]")
            knots, tau = self.times, t
        else:
            knots = self._knots
            tau = self.times[0] + np.mod(t - self.times[0], self.period)
            if not tau < knots[-1]:  # rounding of mod at the cycle end
                tau = float(self.times[0])
        k0 = int(np.searchsorted(knots, tau, side="right")) - 1
        k0 = min(max(k0, 0), knots.size - 2)
        a = float((tau - knots[k0]) / (knots[k0 + 1] - knots[k0]))
        k1 = (k0 + 1) % n
        if a >= 1.0:  # t == t_last of a non-periodic series
            return k1, k1, 0.0
        return k0, k1, a

    # -------------------------------------------------------------- FlowField
    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self.mesh is not None:
            return self.mesh.bounds
        return self.step(0).bounds

    @property
    def time_range(self) -> tuple[float, float]:
        if self.periodic or self.times.size == 1:
            return (-np.inf, np.inf)
        return (float(self.times[0]), float(self.times[-1]))

    def velocity(self, points: ArrayLike, t: float = 0.0) -> np.ndarray:
        k0, k1, a = self.bracket(t)
        if self.mesh is not None:
            loc = self.mesh.locate(points)
            v = self.mesh.sample(loc, self.step(k0), self.center)
            if a:
                v = (1.0 - a) * v + a * self.mesh.sample(loc, self.step(k1), self.center)
            return v
        v = self.step(k0).velocity(points, t)
        if a:
            v = (1.0 - a) * v + a * self.step(k1).velocity(points, t)
        return v

    def inside(self, points: ArrayLike, t: float = 0.0) -> np.ndarray:
        """Fixed geometry: the domain of the mesh (or of the earlier bracketing step)."""
        if self.mesh is not None:
            return self.mesh.locate(points).inside
        return self.step(self.bracket(t)[0]).inside(points, t)
