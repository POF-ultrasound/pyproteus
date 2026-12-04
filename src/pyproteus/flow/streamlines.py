"""Streamline tracking of microbubbles: port of PROTEUS ``generate_streamlines.m``
(Nathan Blanken, Guillaume Lajoinie, University of Twente, 2023, MIT).

Each bubble starts in the bulk of the vessel and follows the flow; when it leaves
the vessel it is replaced, at the next acquisition time, by a new bubble drawn at
the inlet (``stream_numbers`` counts these refreshes, 1 = the first streamline).
Positions, velocities, stream numbers and radii are recorded at the acquisition
times ``f / FrameRate + p * TimeBetweenPulses`` of every frame ``f`` and pulse ``p``.
A radius is drawn per streamline segment.

The integrator is an argument. Default (``None``): ``"cell_crossing"`` on a
nearest-voxel :class:`GridFlowField` (the PROTEUS grid; D-39: exact path, same exits as
``ode23``, ~20x faster), ``"rk4_cfl"`` on any other field. Pass ``"ode23"`` for the
parity path:

``"ode23"``
    PROTEUS: adaptive Bogacki-Shampine per bubble with a terminal exit event
    (:func:`pyproteus.numerics.ode23`). Bubble by bubble in MATLAB's order, so with
    ``rng=MatlabRNG(seed)`` the draws follow PROTEUS' ``rand`` stream (parity path).
``"ode23_batch"``
    The same method integrating all bubbles at once (:func:`~pyproteus.numerics.ode23_batch`).
``"cell_crossing"``
    Exact face-to-face traversal of the nearest-voxel field
    (:func:`~pyproteus.numerics.cell_crossing`), :class:`GridFlowField` only.
``"rk4_cfl"``
    CFL-limited RK4 (:func:`~pyproteus.numerics.rk4_cfl`), meant for the trilinear
    field (``GridFlowField(..., interpolation="trilinear")``) or any smooth field.

The batch integrators draw all bubbles of a round together, so their random stream is
not PROTEUS' (statistical parity, D-13).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from os import PathLike
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from pyproteus.flow._rng import Rng, as_rng
from pyproteus.flow.field import FlowField, GridFlowField, exit_event
from pyproteus.flow.sampling import draw_random_radii, draw_start_position
from pyproteus.flow.vessel import exit_vessel_fcn, get_step_size
from pyproteus.io.groundtruth import GroundTruth
from pyproteus.numerics import MatlabRNG, ode23, ode23_batch
from pyproteus.numerics.ode23_batch import BatchEventResult
from pyproteus.numerics.tracers import cell_crossing, field_exit_event, field_rhs, rk4_cfl

__all__ = [
    "INTEGRATORS",
    "acquisition_times",
    "generate_streamlines",
    "generate_streamlines_from_folder",
    "integrate_field",
]

Integrator = Literal["ode23", "ode23_batch", "cell_crossing", "rk4_cfl"]
INTEGRATORS = ("ode23", "ode23_batch", "cell_crossing", "rk4_cfl")


def default_integrator(field: FlowField) -> Integrator:
    """``"cell_crossing"`` on a nearest-voxel :class:`GridFlowField`, else ``"rk4_cfl"`` (D-39)."""
    if isinstance(field, GridFlowField) and field.interpolation == "nearest":
        return "cell_crossing"
    return "rk4_cfl"


def acquisition_times(
    n_pulses: int, n_frames: int, frame_rate: float, time_between_pulses: float
) -> np.ndarray:
    """``(NPulses, NFrames)`` times ``f / FrameRate + p * TimeBetweenPulses`` [s]."""
    frames = np.arange(n_frames) / frame_rate
    pulses = np.arange(n_pulses) * time_between_pulses
    return frames[None, :] + pulses[:, None]


# --------------------------------------------------------------------------
# One integration of a set of bubbles over the output times
# --------------------------------------------------------------------------


def _ode23_serial(
    field: FlowField,
    y0: np.ndarray,
    t_out: np.ndarray,
    start: np.ndarray,
    options: Mapping[str, Any],
) -> BatchEventResult:
    """``ode23`` per bubble on ``t_out[start:]``, in :class:`BatchEventResult` layout."""
    N, M = y0.shape[0], t_out.size
    if isinstance(field, GridFlowField) and field.interpolation == "nearest":
        grid = field.grid

        def event(t: float, y: np.ndarray) -> Any:
            return exit_vessel_fcn(t, y, grid)  # PROTEUS' exitVesselFcn

    else:
        event = exit_event(field)

    def fun(t: float, y: np.ndarray) -> np.ndarray:
        return field.velocity(y.reshape(1, 3), t)[0]

    opts = dict(options)
    opts["Events"] = event
    y = np.full((N, M, 3), np.nan)
    te = np.full(N, np.nan)
    ye = np.full((N, 3), np.nan)
    ie = np.full(N, -1, dtype=np.intp)
    n_out = start + 1
    nsteps = np.zeros(N, dtype=np.intp)
    for i in range(N):
        s = int(start[i])
        y[i, s] = y0[i]
        tspan = t_out[s:]
        if tspan.size < 2:  # PROTEUS: a single remaining time is just the start position
            continue
        res = ode23(fun, tspan, y0[i], opts)
        t, Y = np.asarray(res.t), np.asarray(res.y)
        if res.stopped:
            te[i], ye[i], ie[i] = t[-1], Y[-1], int(res.ie[-1]) if len(res.ie) else 0
            t, Y = t[:-1], Y[:-1]
        pos = np.minimum(np.searchsorted(t_out, t), M - 1)
        hit = t_out[pos] == t  # MATLAB intersect: exact matches
        y[i, pos[hit]] = Y[hit]
        n_out[i] = pos[hit].max() + 1 if hit.any() else s + 1
        nsteps[i] = t.size
    return BatchEventResult(
        y=y,
        te=te,
        ye=ye,
        ie=ie,
        n_out=n_out,
        failed=np.zeros(N, dtype=bool),
        nfailed=np.zeros(N, dtype=np.intp),
        nsteps=nsteps,
    )


def integrate_field(
    field: FlowField,
    y0: ArrayLike,
    t_out: ArrayLike,
    start: ArrayLike | None = None,
    *,
    integrator: Integrator | None = None,
    ode_options: Mapping[str, Any] | None = None,
    max_step: float | None = None,
    cell_size: float | None = None,
    cfl: float = 0.5,
) -> BatchEventResult:
    """Trajectories of bubbles released at ``y0`` (``(N, 3)``) at ``t_out[start]`` that end at
    ``t_out[-1]`` or when they leave ``field`` (terminal exit event).

    Returns a :class:`~pyproteus.numerics.BatchEventResult`: ``y[i, j]`` at ``t_out[j]``
    (NaN outside the bubble's life), ``te``/``ye``/``ie`` the exit (``ie >= 0``),
    ``n_out`` one past the last filled output. ``t_out`` may decrease (backward flow).
    ``ode_options`` are MATLAB ``odeset`` names (``RelTol``, ``AbsTol``, ``MaxStep``);
    ``max_step`` overrides ``MaxStep``. ``cell_size``/``cfl`` are for ``rk4_cfl``
    (default: the smallest cell of a :class:`GridFlowField`).
    """
    integrator = default_integrator(field) if integrator is None else integrator
    y0 = np.atleast_2d(np.asarray(y0, dtype=np.float64))
    t_out = np.asarray(t_out, dtype=np.float64).ravel()
    s = (
        np.zeros(y0.shape[0], dtype=np.intp)
        if start is None
        else np.asarray(start, dtype=np.intp).ravel()
    )
    opts = dict(ode_options or {})
    if max_step is not None:
        opts["MaxStep"] = max_step
    if integrator == "ode23":
        return _ode23_serial(field, y0, t_out, s, opts)
    if integrator == "ode23_batch":
        batch_opts = {k: v for k, v in opts.items() if k in ("RelTol", "AbsTol", "MaxStep")}
        batch_opts["Events"] = field_exit_event(field)
        return ode23_batch(field_rhs(field), t_out, y0, batch_opts, s)
    if integrator == "cell_crossing":
        if not (isinstance(field, GridFlowField) and field.interpolation == "nearest"):
            raise ValueError("cell_crossing needs a GridFlowField with nearest-voxel velocity")
        return cell_crossing(
            field.cell_velocity,
            field.cell_inside,
            field.origin,
            field.spacing,
            field.grid.shape,
            t_out,
            y0,
            s,
        )
    if integrator == "rk4_cfl":
        if cell_size is None:
            if not isinstance(field, GridFlowField):
                raise ValueError("rk4_cfl needs cell_size for a field without a grid")
            cell_size = float(np.min(field.spacing))
        return rk4_cfl(
            field_rhs(field),
            t_out,
            y0,
            cell_size=cell_size,
            cfl=cfl,
            max_step=opts.get("MaxStep"),
            events=field_exit_event(field),
            start=s,
        )
    raise ValueError(f"integrator must be one of {INTEGRATORS}, got {integrator!r}")


# --------------------------------------------------------------------------
# generate_streamlines
# --------------------------------------------------------------------------


def _default_max_step(bulk: Any) -> float | None:
    if getattr(bulk, "velocities", None) is None:
        return None
    return get_step_size(bulk, 0.95, 5.0)


def _rng_record(rng: Rng | int | None) -> tuple[Rng, dict[str, Any]]:
    if rng is None:
        seed = int(np.random.SeedSequence().entropy % 2**32)  # type: ignore[operator]
        return np.random.default_rng(seed), {"rng": "numpy.default_rng", "seed": seed}
    if isinstance(rng, MatlabRNG):
        return rng, {"rng": "MatlabRNG", "seed": rng.seed}
    if isinstance(rng, int | np.integer):
        return as_rng(int(rng)), {"rng": "numpy.default_rng", "seed": int(rng)}
    return rng, {"rng": type(rng).__name__, "seed": None}


def generate_streamlines(
    field: FlowField,
    inlet: Any,
    *,
    n_bubbles: int,
    n_pulses: int,
    n_frames: int,
    frame_rate: float,
    time_between_pulses: float = 0.0,
    size_distribution: tuple[ArrayLike, ArrayLike],
    bulk: Any = None,
    integrator: Integrator | None = None,
    ode_options: Mapping[str, Any] | None = None,
    max_step: float | None = None,
    cell_size: float | None = None,
    cfl: float = 0.5,
    rng: Rng | int | None = None,
    settings: Mapping[str, Any] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> GroundTruth:
    """Track ``n_bubbles`` bubbles through ``field``; the :class:`~pyproteus.io.GroundTruth`.

    Parameters
    ----------
    field
        Velocity field and vessel test; :class:`GridFlowField` for PROTEUS data.
    inlet
        Where replacement bubbles start: an object with ``points`` (M×3), ``cellsize`` (3,)
        and optionally ``density`` (M,): ``inlet.mat`` or
        :func:`~pyproteus.flow.get_probability_density`.
    n_bubbles, n_pulses, n_frames, frame_rate, time_between_pulses
        ``Microbubble.Number`` and the ``Acquisition`` fields of PROTEUS.
    size_distribution
        ``(P, R)``: the probability of each radius (``Microbubble.Distribution``).
    bulk
        Where the first bubbles start (default ``field.vessel``: all cells, weighted by
        ``density`` if present).
    integrator, ode_options, max_step, cell_size, cfl
        See :func:`integrate_field`; ``integrator=None`` picks :func:`default_integrator`
        (``"ode23"`` reproduces PROTEUS, with ``rng=MatlabRNG``). ``max_step`` defaults to
        PROTEUS' ``get_step_size(bulk, 0.95, 5)`` when ``bulk`` has velocities and
        ``ode_options`` has no ``MaxStep``.
    rng
        ``MatlabRNG(seed)`` reproduces PROTEUS' ``rand`` stream with ``integrator="ode23"``;
        an int seeds a NumPy generator; ``None`` draws a fresh seed (recorded in the
        ground truth either way).
    settings
        Extra JSON-able entries for ``GroundTruth.settings``.
    """
    integrator = default_integrator(field) if integrator is None else integrator
    if integrator not in INTEGRATORS:
        raise ValueError(f"integrator must be one of {INTEGRATORS}, got {integrator!r}")
    if isinstance(rng, MatlabRNG) and integrator != "ode23":
        warnings.warn(
            f"rng=MatlabRNG with integrator={integrator!r}: draws are batched, so the random "
            "stream is not PROTEUS'; pass integrator='ode23' for the parity path",
            stacklevel=2,
        )
    if bulk is None:
        bulk = getattr(field, "vessel", None)
        if bulk is None:
            raise ValueError("bulk is required for a field without a .vessel")
    P, R = (np.asarray(a, dtype=np.float64).ravel() for a in size_distribution)
    rng, seeds = _rng_record(rng)

    times = acquisition_times(n_pulses, n_frames, frame_rate, time_between_pulses)
    t_acq = times.reshape(-1, order="F")  # pulse index runs fastest, as PROTEUS
    M = t_acq.size
    if M < 2 or np.any(np.diff(t_acq) <= 0):
        raise ValueError(
            "acquisition times must be strictly increasing: TimeBetweenPulses * NumberOfPulses "
            "must be shorter than 1 / FrameRate"
        )

    opts = dict(ode_options or {})
    if max_step is None and "MaxStep" not in opts:
        max_step = _default_max_step(bulk)
    kw = dict(
        integrator=integrator, ode_options=opts, max_step=max_step, cell_size=cell_size, cfl=cfl
    )

    pos = np.zeros((n_bubbles, M, 3))
    stream = np.zeros((n_bubbles, M))
    rad = np.zeros((n_bubbles, M))

    def store(b: int, res: BatchEventResult, k: int, s: int, count: int, radius: float) -> None:
        e = int(res.n_out[k])
        pos[b, s:e] = res.y[k, s:e]
        stream[b, s:e] = count
        rad[b, s:e] = radius

    def next_start(res: BatchEventResult, k: int) -> int | None:
        """Index of the first acquisition time after the exit; None when the bubble ended."""
        if res.ie[k] >= 0:
            te = res.te[k]
        elif res.failed[k]:
            warnings.warn("a streamline integration failed; the bubble is replaced", stacklevel=3)
            te = t_acq[int(res.n_out[k]) - 1]
        else:
            return None
        nxt = int(np.searchsorted(t_acq, te, side="right"))
        return nxt if nxt < M else None

    if integrator == "ode23":
        # bubble by bubble, MATLAB's order of random draws
        for b in range(n_bubbles):
            if progress:
                progress(b, n_bubbles)
            y0 = draw_start_position(1, bulk, rng)
            s, count = 0, 1
            while True:
                res = integrate_field(field, y0, t_acq, np.array([s]), **kw)
                radius = float(draw_random_radii(P, R, 1, rng)[0])
                store(b, res, 0, s, count, radius)
                y0 = draw_start_position(1, inlet, rng)  # drawn even after the last segment
                nxt = next_start(res, 0)
                if nxt is None:
                    break
                s, count = nxt, count + 1
    else:
        y0 = draw_start_position(n_bubbles, bulk, rng)
        start = np.zeros(n_bubbles, dtype=np.intp)
        count = np.ones(n_bubbles, dtype=np.intp)
        active = np.arange(n_bubbles)
        while active.size:
            res = integrate_field(field, y0[active], t_acq, start[active], **kw)
            radii = draw_random_radii(P, R, active.size, rng)
            again = []
            for k, b in enumerate(active):
                store(b, res, k, int(start[b]), int(count[b]), float(radii[k]))
                nxt = next_start(res, k)
                if nxt is not None:
                    start[b], count[b] = nxt, count[b] + 1
                    again.append(b)
            active = np.asarray(again, dtype=np.intp)
            if active.size:
                y0[active] = draw_start_position(active.size, inlet, rng)
            if progress:
                progress(n_bubbles - active.size, n_bubbles)

    # velocity of the field at the recorded positions (nearest voxel for PROTEUS)
    vel = np.zeros_like(pos)
    filled = stream > 0
    if filled.any():
        vel[filled] = field.velocity(pos[filled], 0.0)

    def to_pf(a: np.ndarray) -> np.ndarray:
        # (NBubbles, NPulses*NFrames[, ...]) -> (NPulses, NFrames, NBubbles[, ...])
        a = np.moveaxis(a, 0, 1)  # (M, NB, ...)
        return a.reshape((n_frames, n_pulses, *a.shape[1:])).swapaxes(0, 1)

    info = {
        "integrator": integrator,
        "ode_options": {k: v for k, v in opts.items() if k != "Events"},
        "max_step": max_step,
        "cfl": cfl if integrator == "rk4_cfl" else None,
        "flow_interpolation": getattr(field, "interpolation", None),
        "n_bubbles": n_bubbles,
        **dict(settings or {}),
    }
    return GroundTruth(
        positions=to_pf(pos),
        velocities=to_pf(vel),
        radii=to_pf(rad),
        stream_numbers=to_pf(stream),
        acquisition_times=times,
        frame_rate=float(frame_rate),
        time_between_pulses=float(time_between_pulses),
        size_distribution=(P, R),
        settings=info,
        seeds=seeds,
    )


def generate_streamlines_from_folder(
    geometry_folder: str | PathLike[str],
    *,
    n_bubbles: int,
    n_pulses: int,
    n_frames: int,
    frame_rate: float,
    time_between_pulses: float = 0.0,
    size_distribution: tuple[ArrayLike, ArrayLike],
    interpolation: str | None = None,
    **kwargs: Any,
) -> GroundTruth:
    """:func:`generate_streamlines` on a PROTEUS geometry folder (``vtu.mat``, ``inlet.mat``,
    ``GeometryProperties.mat`` with ``vtuProperties`` and the ODE ``options``)."""
    from pyproteus.flow.matfile import load_geometry_properties, load_inlet
    from pyproteus.flow.vessel import load_vessel_data

    folder = Path(geometry_folder)
    props = load_geometry_properties(folder / "GeometryProperties.mat")
    vessel, grid = load_vessel_data(folder / "vtu.mat", props["vtuProperties"])
    inlet = load_inlet(folder / "inlet.mat")
    options = {
        k: v
        for k, v in dict(props.get("options", {})).items()
        if k in ("RelTol", "AbsTol", "MaxStep", "InitialStep")
    }
    kwargs.setdefault("ode_options", options)
    return generate_streamlines(
        GridFlowField(vessel, grid, interpolation=interpolation),
        inlet,
        n_bubbles=n_bubbles,
        n_pulses=n_pulses,
        n_frames=n_frames,
        frame_rate=frame_rate,
        time_between_pulses=time_between_pulses,
        size_distribution=size_distribution,
        settings={"geometry_folder": str(folder)},
        **kwargs,
    )
