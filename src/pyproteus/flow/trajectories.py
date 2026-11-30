"""Bubble trajectories in any mesh flow (D-33..D-38): the general-flow ground-truth engine.

A Python-first design, not a PROTEUS port (the PROTEUS path is
:func:`pyproteus.flow.generate_streamlines`). :func:`generate_trajectories`
tracks a constant number of bubbles through a :class:`~pyproteus.flow.model.FlowModel`
and returns the :class:`~pyproteus.io.groundtruth.GroundTruth` of the run.

Model
-----
* **Tracers** (D-37): ``dx/dt = u(x, t)``, integrated for all bubbles at once by
  :func:`~pyproteus.numerics.tracers.rk4_cfl` (CFL 0.5 on the local cell size;
  steps at most half the stored time step for unsteady flow so that no data
  step is skipped). Positions per pulse, no motion within a pulse.
* **Time** (D-36): the run clock ``s`` is the acquisition time (0 at the first
  pulse); bubble ``i`` sees the flow at ``t_cfd = s + time_offset + phase_i``.
  Non-periodic by default: the whole run (warm-up included) must fit in the
  stored series. Periodic on request (``FlowModel`` built with
  ``periodic=True``). One common phase (0) by default, or a random phase per
  bubble.
* **Seeding** (D-35): uniform in volume (default) or a bolus at the inlets
  (``initial="inlet"``), optionally advanced by a ``warmup`` before the first
  pulse. The count is ``n_bubbles`` or ``concentration × volume``.
* **Boundaries** (D-34): a bubble that reaches a wall slides along it: it is
  put back just inside the wall at the contact point and continues with the
  local velocity minus its component into that wall (the wall normal is kept
  until the flow carries the bubble away from the wall at a frame time); one
  that leaves through an outlet (or through an inlet, in backflow) re-enters
  at an inlet at the exit time, flux-weighted at that time, as a new bubble
  with a new radius and the next stream number, so the count stays constant (:class:`Reentry`).
* **Pressure**: when the flow has a pressure field it is sampled at every
  bubble position and stored as ``extra["pressure"]`` (Pa): the local ambient
  pressure per bubble.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from pyproteus.flow.boundary import CELL_FACES, INLET, OUTLET, WALL, _cell_centroids
from pyproteus.flow.model import FlowModel
from pyproteus.flow.sampling import draw_random_radii as _draw_random_radii
from pyproteus.flow.seeding import InletInjector, bubble_count, uniform_in_volume
from pyproteus.numerics.tracers import rk4_cfl

__all__ = ["Reentry", "acquisition_times", "generate_trajectories"]

#: fraction of the way from a wall contact point to the owning cell's centroid
WALL_INSET = 1e-3
#: distinct restart times per integrator call (each call lands on all of them)
_RESTART_CHUNK = 32


@dataclass(frozen=True)
class Reentry:
    """What happens to a bubble that leaves through an outlet (D-34).

    ``mode="inlet"``: it re-enters at an inlet at its exit time, flux-weighted
    (constant bubble count; PROTEUS's semantics with D-35's weighting).
    ``delay`` is reserved for a random re-entry delay ``delay(rng, n) -> (n,)``
    seconds (fluctuating bubble count); not implemented yet.
    """

    mode: str = "inlet"
    delay: Callable[[np.random.Generator, int], np.ndarray] | None = None

    def __post_init__(self) -> None:
        if self.mode != "inlet":
            raise ValueError(f"Reentry mode must be 'inlet', got {self.mode!r}")
        if self.delay is not None:
            raise NotImplementedError(
                "random re-entry delays (fluctuating bubble count) are not implemented yet"
            )


def draw_random_radii(P: np.ndarray, R: np.ndarray, n: int, rng: Any) -> np.ndarray:
    """:func:`pyproteus.flow.sampling.draw_random_radii`, also for a single radius
    (one non-zero probability, where the inverse-cdf interpolation has one point)."""
    nz = np.flatnonzero(P > 0)
    if nz.size == 1:
        return np.full(n, R[nz[0]])
    return _draw_random_radii(P, R, n, rng)


def acquisition_times(
    n_pulses: int, n_frames: int, frame_rate: float, time_between_pulses: float
) -> np.ndarray:
    """``(n_pulses, n_frames)``: ``f / frame_rate + p * time_between_pulses``."""
    p = np.arange(n_pulses)[:, None]
    f = np.arange(n_frames)[None, :]
    return f / float(frame_rate) + p * float(time_between_pulses)


def _cell_sizes(model: FlowModel) -> np.ndarray:
    """Shortest edge of every cell (the CFL length)."""
    mesh = model.mesh
    out = np.empty(mesh.n_cells)
    for b, (kind, conn) in enumerate(mesh.blocks):
        edges = set()
        for f in CELL_FACES[kind]:
            for i in range(len(f)):
                a, c = f[i], f[(i + 1) % len(f)]
                edges.add((min(a, c), max(a, c)))
        e = np.array(sorted(edges))
        x = mesh.points[conn]
        lengths = np.linalg.norm(x[:, e[:, 0]] - x[:, e[:, 1]], axis=2)
        out[mesh.block_start[b] : mesh.block_start[b + 1]] = lengths.min(axis=1)
    return out


def _rng_record(rng: np.random.Generator | int | None) -> tuple[np.random.Generator, dict]:
    if isinstance(rng, np.random.Generator):  # record its state to replay the run
        return rng, {"generator": "numpy", "seed": None, "state": rng.bit_generator.state}
    seed = int(np.random.SeedSequence().entropy % (2**63)) if rng is None else int(rng)
    return np.random.default_rng(seed), {"generator": "numpy", "seed": seed}


def _ground_truth_class() -> Any:
    try:
        from pyproteus.io.groundtruth import GroundTruth
    except ImportError:  # until the streamline session's io.groundtruth is on main
        return _GroundTruth
    return GroundTruth


@dataclass
class _GroundTruth:
    """Stand-in with the fields of ``pyproteus.io.groundtruth.GroundTruth``."""

    positions: np.ndarray
    velocities: np.ndarray
    radii: np.ndarray
    stream_numbers: np.ndarray
    acquisition_times: np.ndarray
    frame_rate: float
    time_between_pulses: float
    size_distribution: tuple[np.ndarray, np.ndarray] | None = None
    settings: dict[str, Any] = field(default_factory=dict)
    seeds: dict[str, Any] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)
    extra: dict[str, np.ndarray] = field(default_factory=dict)


class _Tracker:
    """State and stepping of one run (see :func:`generate_trajectories`)."""

    def __init__(
        self,
        model: FlowModel,
        offset: float,
        rng: np.random.Generator,
        radii_pr: tuple[np.ndarray, np.ndarray],
        *,
        cfl: float,
        max_step: float | None,
        cell_size: str | float,
        wall: str,
        max_wall_contacts: int,
        max_reentries: int,
    ) -> None:
        self.model, self.field, self.boundary = model, model.field, model.boundary
        self.offset, self.rng, self.P, self.R = offset, rng, *radii_pr
        self.cfl, self.max_step, self.wall = cfl, max_step, wall
        self.max_wall_contacts = int(max_wall_contacts)
        self.max_reentries = int(max_reentries)
        self._roles = self.boundary.role
        sizes = _cell_sizes(model)
        if isinstance(cell_size, str):
            if cell_size not in ("local", "min"):
                raise ValueError("cell_size must be 'local', 'min' or a length")
            self.cell_h = sizes if cell_size == "local" else np.full_like(sizes, sizes.min())
        else:
            self.cell_h = np.full_like(sizes, float(cell_size))
        has_inlet = bool(np.any(self._roles == INLET))
        self.injector = (
            InletInjector(self.boundary, lambda p, t: self.field.velocity(p, t))
            if has_inlet
            else None
        )
        self.stats = {"wall_contacts": 0, "reentries": 0, "frozen": 0, "failed": 0}

    # ------------------------------------------------------------ dynamics
    def rhs(self, s: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Velocity of the state ``[x, y, z, phase, nx, ny, nz]``.

        Points outside the mesh (RK stages past a boundary) get the velocity just
        inside the closest boundary point: a zero velocity outside would look like a
        velocity jump to rk4_cfl's step control, which then shrinks the step towards
        zero instead of letting the exit event fire (B-240). A sliding bubble
        (``n`` = outward normal of the wall it touched, else 0) loses the outward
        normal component of its velocity.
        """
        out = np.zeros_like(Y)
        if not Y.shape[0]:
            return out
        X = Y[:, :3]
        t = np.broadcast_to(s + self.offset + Y[:, 3], (X.shape[0],))
        v = self.field.velocity(X, t)
        outside = ~self.field.locate(X).inside
        if outside.any():
            Xi = self.put_inside(X[outside], known_outside=True)
            v[outside] = self.field.velocity(Xi, t[outside])
        n = Y[:, 4:7]
        vn = np.einsum("ij,ij->i", v, n)
        v -= np.maximum(vn, 0.0)[:, None] * n
        out[:, :3] = v
        return out

    def events(self, s: np.ndarray, Y: np.ndarray) -> tuple:
        ins = self.field.inside(Y[:, :3]) if Y.shape[0] else np.zeros(0, dtype=bool)
        return ins.astype(float)[:, None], [1], [0]

    def cfd_time(self, s: ArrayLike, phase: np.ndarray) -> np.ndarray:
        return np.asarray(s, dtype=float) + self.offset + phase

    # ------------------------------------------------------------ boundaries
    def put_inside(self, X: np.ndarray, known_outside: bool = False) -> np.ndarray:
        """Points outside the mesh moved just inside the closest boundary triangle."""
        out = np.ones(X.shape[0], dtype=bool) if known_outside else ~self.field.inside(X)
        if out.any():
            tri, cp, _ = self.boundary.closest(X[out])
            cc = _cell_centroids(self.model.mesh, self.boundary.cell[tri])
            X = X.copy()
            X[out] = cp + WALL_INSET * (cc - cp)
        return X

    def reinject(self, idx: np.ndarray, s: np.ndarray, state: dict) -> np.ndarray:
        """New bubbles at the inlets for slots ``idx`` exiting at run times ``s``."""
        if self.injector is None:
            raise RuntimeError(
                "a bubble left the domain but there is no inlet to re-enter at "
                "(give inlets= to load_flow)"
            )
        t = self.cfd_time(s, state["phase"][idx])
        pos = self.injector.draw_times(t, self.rng)
        state["radius"][idx] = draw_random_radii(self.P, self.R, idx.size, self.rng)
        state["stream"][idx] += 1
        self.stats["reentries"] += idx.size
        return pos

    # ------------------------------------------------------------ stepping
    def advance(self, X: np.ndarray, s0: float, s1: float, state: dict) -> np.ndarray:
        """Move all bubbles from run time ``s0`` to ``s1``; returns the new positions."""
        n = X.shape[0]
        phase = state["phase"]
        X = self.put_inside(X)
        normal = state["normal"]
        if np.any(normal != 0):  # release bubbles that the flow pulls off the wall
            t = self.cfd_time(s0, phase)
            vn = np.einsum("ij,ij->i", self.field.velocity(X, t), normal)
            normal[vn <= 0] = 0.0
        Y = np.column_stack([X, phase, normal])
        start = np.full(n, s0)
        Yend = Y.copy()
        contacts = np.zeros(n, dtype=np.int64)
        exits = np.zeros(n, dtype=np.int64)
        todo = np.arange(n)
        tiny = 1e-12 * max(abs(s0), abs(s1), s1 - s0)
        while todo.size:
            nxt: list[np.ndarray] = []
            uniq = np.unique(start[todo])
            for c0 in range(0, uniq.size, _RESTART_CHUNK):
                chunk = uniq[c0 : c0 + _RESTART_CHUNK]
                sel = todo[np.isin(start[todo], chunk)]
                grid = np.append(chunk, s1)
                loc = self.field.locate(Y[sel, :3])
                cs = self.cell_h[np.maximum(loc.cell, 0)]
                res = rk4_cfl(
                    self.rhs,
                    grid,
                    Y[sel],
                    cell_size=cs,
                    cfl=self.cfl,
                    max_step=self.max_step,
                    events=self.events,
                    start=np.searchsorted(grid, start[sel]),
                )
                stopped = np.isfinite(res.te)
                reached = (res.n_out >= grid.size) & ~stopped
                Yend[sel[reached]] = res.y[reached, -1]
                fail = ~stopped & ~reached
                if fail.any():  # step budget exhausted: keep the last output
                    self.stats["failed"] += int(fail.sum())
                    for k in np.flatnonzero(fail):
                        last = res.y[k, res.n_out[k] - 1]
                        Yend[sel[k]] = last
                if not stopped.any():
                    continue
                k = np.flatnonzero(stopped)
                ids, te, ye = sel[k], res.te[k], res.ye[k, :3]
                tri, cp, _ = self.boundary.closest(ye)
                role = self._roles[tri]
                exit_ = (role == OUTLET) | (role == INLET)
                if self.wall == "reenter":
                    exit_ |= role == WALL
                # wall contact: back inside at the contact point, slide on
                w = np.flatnonzero(~exit_)
                if w.size:
                    cc = _cell_centroids(self.model.mesh, self.boundary.cell[tri[w]])
                    Y[ids[w], :3] = cp[w] + WALL_INSET * (cc - cp[w])
                    Y[ids[w], 4:7] = self.boundary.normals[tri[w]]
                    contacts[ids[w]] += 1
                    self.stats["wall_contacts"] += w.size
                e = np.flatnonzero(exit_)
                if e.size:
                    Y[ids[e], :3] = self.reinject(ids[e], te[e], state)
                    Y[ids[e], 4:7] = 0.0
                    exits[ids[e]] += 1
                start[ids] = te
                # stuck in a no-slip corner, or re-entering into reversed inflow over and over
                frozen = (contacts[ids] > self.max_wall_contacts) | (
                    exits[ids] > self.max_reentries
                )
                done = (te >= s1 - tiny) | frozen
                Yend[ids[done]] = Y[ids[done]]
                self.stats["frozen"] += int(np.sum(frozen & ~(te >= s1 - tiny)))
                nxt.append(ids[~done])
            todo = np.concatenate(nxt) if nxt else np.zeros(0, dtype=np.int64)
        state["contacts"] = contacts
        state["normal"] = Yend[:, 4:7].copy()
        return Yend[:, :3]


def generate_trajectories(
    model: FlowModel,
    *,
    n_bubbles: int | None = None,
    concentration: float | None = None,
    n_pulses: int = 1,
    n_frames: int,
    frame_rate: float,
    time_between_pulses: float = 0.0,
    size_distribution: tuple[ArrayLike, ArrayLike],
    time_offset: float | None = None,
    random_phase: bool = False,
    warmup: float = 0.0,
    initial: str = "uniform",
    reentry: Reentry | None = None,
    wall: str = "slide",
    cfl: float = 0.5,
    max_step: float | None = None,
    cell_size: str | float = "local",
    max_wall_contacts: int = 100,
    max_reentries: int = 10,
    sample_pressure: bool = True,
    rng: np.random.Generator | int | None = None,
    settings: Mapping[str, Any] | None = None,
    output: str | os.PathLike[str] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> Any:
    """Track bubbles through a mesh flow; returns the ground truth (see the module docstring).

    Parameters
    ----------
    model
        :func:`~pyproteus.flow.model.load_flow` result (placed, with boundary).
    n_bubbles, concentration
        Constant bubble count, or a concentration in bubbles/m³ (× mesh volume).
    n_pulses, n_frames, frame_rate, time_between_pulses
        Acquisition (``Acquisition`` fields of PROTEUS); pulse ``p`` of frame
        ``f`` is at ``f / frame_rate + p * time_between_pulses``.
    size_distribution
        ``(P, R)``: probability of each radius (``Microbubble.Distribution``).
    time_offset
        CFD time of the first pulse. Default: the series start plus ``warmup``
        (non-periodic), the series start (periodic), 0 (steady).
    random_phase
        Each bubble gets its own CFD-time phase: uniform over one period
        (periodic), or uniform over the slack the series leaves after the run
        (non-periodic).
    warmup, initial
        Seconds of tracking before the first pulse, from ``initial="uniform"``
        positions (uniform in volume) or ``"inlet"`` (a bolus: all bubbles
        start at the inlets, flux-weighted).
    reentry
        Outlet policy (:class:`Reentry`; default re-entry at an inlet).
    wall
        ``"slide"`` (default, D-34) or ``"reenter"`` (a wall contact counts as an
        exit, as PROTEUS restarts a streamline on any exit).
    cfl, max_step, cell_size
        :func:`~pyproteus.numerics.tracers.rk4_cfl` controls. ``max_step``
        defaults to half the smallest stored time step for an unsteady flow;
        ``cell_size`` is ``"local"`` (shortest edge of the bubble's cell at the
        start of each interval), ``"min"`` (of the mesh) or a length.
    max_wall_contacts, max_reentries
        Wall contacts or re-entries per frame interval after which a bubble stays
        put for the rest of that interval: stuck in a no-slip corner, or injected
        again and again while the inflow is reversed (the inlet then pushes it
        straight out; a re-entry delay, :class:`Reentry`, is the physical fix).
    sample_pressure
        Store the pressure at the bubbles in ``extra["pressure"]`` if the flow has one.
    rng
        Seed or NumPy Generator (recorded in ``seeds``).
    settings
        Extra JSON-able entries for ``GroundTruth.settings``.
    output
        Write the ground truth there (``pyproteus.io.write_ground_truth``).
    progress
        ``progress(done, total)`` after each acquisition time.

    Returns
    -------
    GroundTruth
        ``positions``/``velocities`` (NPulses, NFrames, NBubbles, 3), ``radii``,
        ``stream_numbers`` (NPulses, NFrames, NBubbles) and ``extra``:
        ``"pressure"`` (Pa, if available), ``"cfd_time"`` (s) and
        ``"wall_contacts"`` (contacts in the interval before each pulse).
    """
    reentry = reentry or Reentry()
    if wall not in ("slide", "reenter"):
        raise ValueError(f"wall must be 'slide' or 'reenter', got {wall!r}")
    if initial not in ("uniform", "inlet"):
        raise ValueError(f"initial must be 'uniform' or 'inlet', got {initial!r}")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    fld = model.field
    N = bubble_count(model.mesh, n_bubbles, concentration)
    P, R = (np.asarray(a, dtype=np.float64).ravel() for a in size_distribution)
    rng, seeds = _rng_record(rng)

    times = acquisition_times(n_pulses, n_frames, frame_rate, time_between_pulses)
    t_acq = times.reshape(-1, order="F")  # pulse index runs fastest
    M = t_acq.size
    if M > 1 and np.any(np.diff(t_acq) <= 0):
        raise ValueError(
            "acquisition times must increase: time_between_pulses * (n_pulses - 1) must be "
            "below 1 / frame_rate"
        )
    s_out = t_acq - t_acq[0]
    duration = float(s_out[-1])

    steady = fld.times.size == 1
    t0, t1 = float(fld.times[0]), float(fld.times[-1])
    if time_offset is None:
        time_offset = 0.0 if steady else (t0 if fld.periodic else t0 + warmup)
    phase = np.zeros(N)
    if random_phase and not steady:
        if fld.periodic:
            phase = rng.random(N) * fld.period
        else:
            slack = t1 - (time_offset + duration)
            if slack < 0:
                raise ValueError("no room for random phases: the run already spans the series")
            phase = rng.random(N) * slack
    if not steady and not fld.periodic:
        lo = time_offset - warmup
        hi = time_offset + duration + phase.max(initial=0.0)
        eps = 1e-9 * max(abs(t0), abs(t1), t1 - t0)
        if lo < t0 - eps or hi > t1 + eps:
            raise ValueError(
                f"the run needs flow times [{lo:.6g}, {hi:.6g}] s but the series covers "
                f"[{t0:.6g}, {t1:.6g}] s (non-periodic, D-36): shorten the run or the warm-up, "
                "move time_offset, or load the flow with periodic=True"
            )
    if max_step is None and not steady:
        max_step = 0.5 * fld.dt_min

    tracker = _Tracker(
        model,
        float(time_offset),
        rng,
        (P, R),
        cfl=cfl,
        max_step=max_step,
        cell_size=cell_size,
        wall=wall,
        max_wall_contacts=max_wall_contacts,
        max_reentries=max_reentries,
    )
    state = {
        "phase": phase,
        "radius": draw_random_radii(P, R, N, rng),
        "stream": np.ones(N, dtype=np.int64),
        "contacts": np.zeros(N, dtype=np.int64),
        "normal": np.zeros((N, 3)),
    }
    s_start = -float(warmup)
    if initial == "uniform":
        X = uniform_in_volume(model.mesh, N, rng)
    else:
        if tracker.injector is None:
            raise ValueError("initial='inlet' needs an inlet on the boundary")
        X = tracker.injector.draw_times(tracker.cfd_time(s_start, phase), rng)

    pos = np.empty((M, N, 3))
    vel = np.empty((M, N, 3))
    rad = np.empty((M, N))
    stream = np.empty((M, N), dtype=np.int64)
    cfd = np.empty((M, N))
    contacts = np.zeros((M, N), dtype=np.int32)
    want_p = sample_pressure and model.has_pressure
    pres = np.empty((M, N)) if want_p else None

    s_prev = s_start
    for j in range(M):
        if s_out[j] > s_prev:
            X = tracker.advance(X, s_prev, float(s_out[j]), state)
            contacts[j] = state["contacts"]
        elif j == 0:
            X = tracker.put_inside(X)
        s_prev = float(s_out[j])
        tc = tracker.cfd_time(s_out[j], phase)
        pos[j], rad[j], stream[j], cfd[j] = X, state["radius"], state["stream"], tc
        vel[j] = fld.velocity(X, tc)
        if pres is not None:
            pres[j] = fld.pressure(X, tc)
        if progress is not None:
            progress(j + 1, M)
    if tracker.stats["frozen"] or tracker.stats["failed"]:
        warnings.warn(
            f"{tracker.stats['frozen']} bubble-intervals stopped after {max_wall_contacts} wall "
            f"contacts or {max_reentries} re-entries, {tracker.stats['failed']} hit the step "
            "budget",
            stacklevel=2,
        )

    def to_pf(a: np.ndarray) -> np.ndarray:
        # (M, ...) with M = p + n_pulses * f  ->  (n_pulses, n_frames, ...)
        return a.reshape((n_frames, n_pulses, *a.shape[1:])).swapaxes(0, 1)

    extra = {"cfd_time": to_pf(cfd), "wall_contacts": to_pf(contacts)}
    if pres is not None:
        extra["pressure"] = to_pf(pres)
    run_settings = {
        "generator": "pyproteus.flow.generate_trajectories",
        "n_bubbles": N,
        "concentration": concentration,
        "time_offset": float(time_offset),
        "random_phase": bool(random_phase),
        "warmup": float(warmup),
        "initial": initial,
        "reentry": reentry.mode,
        "wall": wall,
        "integrator": "rk4_cfl",
        "cfl": float(cfl),
        "max_step": None if max_step is None else float(max_step),
        "cell_size": cell_size if isinstance(cell_size, str) else float(cell_size),
        "max_wall_contacts": int(max_wall_contacts),
        "max_reentries": int(max_reentries),
        "placement": model.placement.to_dict(),
        "flow": model.source_info,
        "stats": dict(tracker.stats),
        **dict(settings or {}),
    }
    GT = _ground_truth_class()
    gt = GT(
        positions=to_pf(pos),
        velocities=to_pf(vel),
        radii=to_pf(rad),
        stream_numbers=to_pf(stream),
        acquisition_times=times,
        frame_rate=float(frame_rate),
        time_between_pulses=float(time_between_pulses),
        size_distribution=(P, R),
        settings=run_settings,
        seeds=seeds,
        extra=extra,
    )
    if output is not None:
        try:
            from pyproteus.io.groundtruth import write_ground_truth
        except ImportError as err:  # pragma: no cover - until io.groundtruth is on main
            raise ImportError("writing needs pyproteus.io.groundtruth") from err
        write_ground_truth(output, gt)
    return gt
