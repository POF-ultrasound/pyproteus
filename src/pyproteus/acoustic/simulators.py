"""The two PROTEUS simulation paths: ports of ``hybrid_simulator.m`` and ``full_simulator.m``.

Both start from the pressure the bubbles sensed in the first k-Wave run
(``sensed_p``, transducer transmit only), iterate the bubble-bubble
interaction ``run_param.N_interactions`` times and return the pressure at the
transducer sensor.

* :func:`hybrid_simulator` (default path): the bubbles radiate through a
  homogeneous medium (:func:`~pyproteus.acoustic.run_simulation_homogeneous`,
  the k-Wave medium averaged); exact bubble-to-bubble distances during the
  interaction, distances rounded to the grid towards the transducer.
* :func:`full_simulator`: every iteration is a k-Wave run with the transducer
  source plus the bubble mass sources (:func:`~pyproteus.acoustic.full.update_source`),
  minus each bubble's self-sensed pressure
  (:func:`~pyproteus.acoustic.full.compute_self_sense_pressure`).

Differences with MATLAB (docs/PARITY.md): no ``addpath``/``rmpath`` of the
microbubble module; the Kramers–Kronig reference frequency of the homogeneous
propagation is the transmit centre frequency (D-23); the self-sense mode is
selectable (D-27, default: impulse responses cached over the iterations of a
frame); ``step_control`` of the bubble solver is passed through (D-22).
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np

from pyproteus.backends.kwave import KGrid
from pyproteus.config.compat import resolve
from pyproteus.numerics import ind2sub

from . import _struct
from .direct_receive import ECHO_TOLERANCE, MAX_BATCH_VALUES, direct_element_pressure
from .full import SelfSenseCache, compute_self_sense_pressure, update_source
from .homogeneous import (
    OOM_RETRY_BLOCK_DIVISOR,
    array_module,
    average_medium,
    is_device_oom,
    real_dtype,
    release_device_memory,
    run_simulation_homogeneous,
    to_numpy,
)
from .mass_source import compute_bubble_mass_source, resolve_block_size
from .rf import receive_impulse_response
from .simulation import run_simulation

__all__ = [
    "SELF_SENSE_MODES",
    "full_simulator",
    "hybrid_element_pressure",
    "hybrid_simulator",
    "record_direct_receive",
    "resolve_direct_receive",
    "self_sense_support",
]

#: ``self_sense`` values of :func:`full_simulator` (D-27).
SELF_SENSE_MODES = ("impulse_response", "strict", "green")

SelfSenseMode = Literal["impulse_response", "strict", "green"]


def _nt(t_end: float, dt: float) -> int:
    """``floor(t_end / dt) + 1``."""
    return math.floor(t_end / dt) + 1


def _rp(run_param: Any, name: str) -> Any:
    v = _struct.get(run_param, name)
    if v is None:
        raise ValueError(f"run_param.{name} is required")
    return v


def _t_end_2(run_param: Any, c0: float) -> float:
    """Interaction time window (both simulators): ``(max_trans_dist + max_dist + 2 L) / c``."""
    return (
        float(_rp(run_param, "max_trans_dist"))
        + float(_rp(run_param, "max_dist"))
        + 2 * float(_rp(run_param, "pulse_length"))
    ) / c0


def _mass_source(
    sensed_p: np.ndarray,
    mb: Any,
    kgrid: Any,
    medium: Any,
    microbubble: Any,
    transmit: Any,
    step_control: str,
    run_param: Any = None,
) -> np.ndarray:
    block = None if run_param is None else _struct.get(run_param, "BubbleBlockSize")
    return compute_bubble_mass_source(
        sensed_p,
        _struct.get(mb, "radii"),
        kgrid,
        medium,
        microbubble,
        transmit,
        step_control=step_control,  # type: ignore[arg-type]
        engine=None if run_param is None else _struct.get(run_param, "BubbleSolver"),
        block_size=resolve_block_size(block),
    )


def _gridded_receive(gridded_receive: bool | None, data_cast: Any) -> bool:
    """D-31: exact on the GPU; gridded (PROTEUS) on the CPU unless native (B-313)."""
    if gridded_receive is not None:
        return bool(gridded_receive)
    on_gpu = str(data_cast).startswith("gpuArray")
    return not (on_gpu or resolve("exact_cpu_receive"))


def resolve_direct_receive(
    simulation_parameters: Any, gridded_receive: bool | None = None
) -> tuple[bool, float]:
    """``(direct, tolerance)`` of the hybrid receive (D-45).

    ``SimulationParameters.DirectReceive`` when set; else voxels when ``gridded_receive`` (an
    option of the voxel receive) is given, else the compat mode's choice (native: direct).
    Always ``False`` in the full simulation, where k-Wave carries the echoes; asking for it
    there is an error.
    """
    given = _struct.get(simulation_parameters, "DirectReceive")
    hybrid = bool(_struct.get(simulation_parameters, "HybridSimulation"))
    tol = _struct.get(simulation_parameters, "EchoTolerance")
    tol = ECHO_TOLERANCE if tol is None else _struct.scalar(tol)
    if not 0 <= tol < 1:
        raise ValueError(f"SimulationParameters.EchoTolerance must be in [0, 1), got {tol!r}")
    if given is not None and bool(given):
        if not hybrid:
            raise ValueError("DirectReceive needs the hybrid simulation (HybridSimulation = true)")
        if gridded_receive is not None:
            raise ValueError("gridded_receive is an option of the voxel receive (DirectReceive)")
        return True, tol
    if given is not None or not hybrid or gridded_receive is not None:
        return False, tol
    return bool(resolve("direct_receive")), tol


def record_direct_receive(simulation_parameters: Any, gridded_receive: bool | None = None) -> None:
    """Write ``DirectReceive = true`` in the settings of a run whose compat mode chose it.

    The RF file and the run folder then say which receive made them: frames of a run started
    with the voxel receive (nothing recorded) are not continued with the direct one.
    """
    if resolve_direct_receive(simulation_parameters, gridded_receive)[0]:
        simulation_parameters.DirectReceive = True


def hybrid_simulator(
    sensor_mask_idx_trans: Any,
    sensed_p_1iter: np.ndarray,
    mb: Any,
    grid: Any,
    medium: Any,
    run_param: Any,
    Medium: Any,
    Microbubble: Any,
    Transmit: Any,
    *,
    step_control: str = "independent",
    gridded_receive: bool | None = None,
) -> dict[str, Any]:
    """Port of ``hybrid_simulator.m``.

    ``sensor_mask_idx_trans``: 0-based column-major indices of the transducer
    sensor voxels; ``sensed_p_1iter``: ``(N_MB, Nt1)`` pressure at the bubbles
    from the first k-Wave run, ``Nt1 = floor(tr(1)/dt) + 1``; ``mb``: the
    frame's bubbles (``points``, ``radii``, from
    :func:`~pyproteus.acoustic.define_sensor_MB`); ``grid``: the PROTEUS grid;
    ``medium``: the k-Wave medium (averaged by the homogeneous propagation);
    ``run_param``: ``tr``, ``max_trans_dist``, ``max_dist``, ``pulse_length``,
    ``N_interactions``, ``DATA_CAST``; ``Medium``/``Microbubble``/``Transmit``:
    the settings groups.

    Interaction ``n``: mass sources from ``sensed_p``
    (``k_max = π/(dt·c_min)``, as MATLAB's ``Grid.k_max``), radiated bubble to
    bubble over ``Nt2 = floor(t_end_2/dt)+1`` samples with exact distances;
    ``sensed_p[:, :Nt1] = p_bubbles[:, :Nt1] + sensed_p_1iter``. Last stage:
    mass sources radiated to the transducer voxel centres over
    ``Nt3 = floor(tr(3)/dt)+1`` samples with gridded distances. Returns
    ``{'p': (n_trans, Nt3)}`` (the transducer's own first-iteration data are
    added by the caller, as in ``main_RF.m``); zeros when the frame has no bubble
    in the grid.

    ``gridded_receive``: distances of the last stage rounded to the time grid
    (``True``, PROTEUS) or exact (``False``); default (``None``) gridded on the
    CPU and exact when ``DATA_CAST`` is ``'gpuArray-*'``, where the exact kernel
    is faster (D-31); exact on the CPU too under ``compat="native"`` (B-313).
    """
    if not _has_bubbles(mb):  # B-331: nothing radiates, the caller adds the transducer's own echo
        nt = _nt(np.asarray(_rp(run_param, "tr"), dtype=float).reshape(-1)[2], float(grid.dt))
        dtype = real_dtype(np.asarray(sensed_p_1iter).dtype)
        return {"p": np.zeros((np.size(sensor_mask_idx_trans), nt), dtype=dtype)}
    ms, points, receive_grid, rp, f0 = _hybrid_mass_source(
        sensed_p_1iter, mb, grid, medium, run_param, Medium, Microbubble, Transmit, step_control
    )
    idx = np.asarray(sensor_mask_idx_trans, dtype=np.int64).reshape(-1)
    i, j, k = ind2sub((grid.Nx, grid.Ny, grid.Nz), idx)
    sensor_points = np.column_stack(
        [np.asarray(grid.x)[i], np.asarray(grid.y)[j], np.asarray(grid.z)[k]]
    )
    rp["gridded"] = _gridded_receive(gridded_receive, rp.get("DATA_CAST", ""))
    return run_simulation_homogeneous(
        rp,
        receive_grid,
        medium,
        {"mass_source": ms, "points": points},
        {"points": sensor_points},
        reference_frequency=f0,
    )


def hybrid_element_pressure(
    transducer: Any,
    sensed_p_1iter: np.ndarray,
    mb: Any,
    grid: Any,
    medium: Any,
    run_param: Any,
    Medium: Any,
    Microbubble: Any,
    Transmit: Any,
    *,
    nt: int,
    tol: float = ECHO_TOLERANCE,
    step_control: str = "independent",
) -> np.ndarray:
    """Bubble part of the element pressure (``N_el × nt``), without transducer voxels (D-45).

    The bubbles and their interactions of :func:`hybrid_simulator`, then
    :func:`~pyproteus.acoustic.direct_receive.direct_element_pressure`: the same homogeneous
    propagation, straight to the element surfaces of ``transducer`` (integration points and
    delays set). On the GPU when ``DATA_CAST`` is ``'gpuArray-*'``; after a device out-of-memory
    error in smaller batches, then on the host (with a ``ResourceWarning``).
    """
    if not _has_bubbles(mb):  # B-331
        n_el = np.shape(_struct.get(transducer, "integration_points"))[0]
        return np.zeros((n_el, nt))
    ms, points, _, rp, f0 = _hybrid_mass_source(
        sensed_p_1iter, mb, grid, medium, run_param, Medium, Microbubble, Transmit, step_control
    )
    avg = average_medium(medium)
    avg["reference_frequency"] = f0
    dt = float(grid.dt)

    def receive(xp: Any, max_batch_values: int | None = None) -> np.ndarray:
        return direct_element_pressure(
            ms,
            points,
            transducer,
            dt=dt,
            nt=nt,
            medium=avg,
            c_lens=_struct.scalar(_struct.get(Medium, "SpeedOfSound")),
            tol=tol,
            impulse_response=receive_impulse_response(transducer, dt),
            max_batch_values=max_batch_values,
            xp=xp,
        )

    xp = array_module(rp.get("DATA_CAST"))
    if xp is np:
        return receive(np)
    for limit in (None, MAX_BATCH_VALUES["gpu"] // OOM_RETRY_BLOCK_DIVISOR):
        try:
            xp.cuda.Device(int(rp.get("DEVICE_NUM") or 0)).use()
            return receive(xp, limit)
        except Exception as exc:
            if not is_device_oom(exc):
                raise
        release_device_memory(xp)
    warnings.warn(
        "Out of memory on GPU device in the direct receive. Switching to CPU.",
        ResourceWarning,
        stacklevel=2,
    )
    return receive(np)


def _has_bubbles(mb: Any) -> bool:
    return np.size(_struct.get(mb, "points")) > 0


def _hybrid_mass_source(
    sensed_p_1iter: np.ndarray, mb: Any, grid: Any, medium: Any, run_param: Any, Medium: Any,
    Microbubble: Any, Transmit: Any, step_control: str,
) -> tuple[np.ndarray, np.ndarray, SimpleNamespace, dict[str, Any], float]:  # fmt: skip
    """Mass sources after the interactions, bubble positions, receive time grid, ``run_param``
    copy and transmit frequency: the part of the hybrid simulation before the receive."""
    tr = np.asarray(_rp(run_param, "tr"), dtype=float).reshape(-1)
    dt = float(grid.dt)
    c0 = _struct.scalar(_struct.get(Medium, "SpeedOfSound"))
    n_interactions = int(_struct.scalar(_rp(run_param, "N_interactions")))
    f0 = _struct.scalar(_struct.get(Transmit, "CenterFrequency"))
    nt1 = _nt(tr[0], dt)
    k_max = math.pi / dt / _struct.scalar(_struct.get(Medium, "SpeedOfSoundMinimum"))
    rp = dict(run_param) if isinstance(run_param, dict) else dict(vars(run_param))

    sensed_p_1iter = np.asarray(sensed_p_1iter)
    sensed_p = sensed_p_1iter.copy()
    points = np.asarray(_struct.get(mb, "points"), dtype=float).reshape(-1, 3)

    for _ in range(n_interactions):
        nt2 = _nt(_t_end_2(rp, c0), dt)
        bubble_grid = SimpleNamespace(dt=dt, k_max=k_max, Nt=nt2)
        ms = _mass_source(
            sensed_p, mb, bubble_grid, Medium, Microbubble, Transmit, step_control, rp
        )
        rp["gridded"] = False
        sd = run_simulation_homogeneous(
            rp,
            bubble_grid,
            medium,
            {"mass_source": ms, "points": points},
            {"points": points},
            reference_frequency=f0,
        )
        p = to_numpy(sd["p"])
        del sd, ms  # B-335: not on the device during the next propagation
        if p.shape[1] < nt1:
            raise IndexError(  # MATLAB: index exceeds the array bounds
                f"interaction window ({p.shape[1]} samples) shorter than the "
                f"transmit window ({nt1})"
            )
        sensed_p[:, :nt1] = p[:, :nt1] + sensed_p_1iter

    nt3 = _nt(tr[2], dt)
    receive_grid = SimpleNamespace(dt=dt, k_max=k_max, Nt=nt3)
    ms = _mass_source(sensed_p, mb, receive_grid, Medium, Microbubble, Transmit, step_control, rp)
    return ms, points, receive_grid, rp, f0


def self_sense_support(Medium: Any, Transmit: Any, grid: Any) -> int:
    """``N_sup = ceil(2·2·c/f0/dx)``: half-width of the self-sense cube (``full_simulator.m``)."""
    c0 = _struct.scalar(_struct.get(Medium, "SpeedOfSound"))
    f0 = _struct.scalar(_struct.get(Transmit, "CenterFrequency"))
    return math.ceil(2 * 2 * c0 / f0 / float(_struct.get(grid, "dx")))


def full_simulator(
    source_transducer: Any,
    sensor_transducer: Any,
    sensor_frame: Any,
    sensor_weights_frame: Any,
    sensor_mask_idx_frame: Any,
    sensed_p: np.ndarray,
    mb: Any,
    kgrid: KGrid,
    grid: Any,
    medium: Any,
    run_param: Any,
    Medium: Any,
    Microbubble: Any,
    Transmit: Any,
    *,
    self_sense: SelfSenseMode = "impulse_response",
    step_control: str = "independent",
    binary_env: Any = None,
    num_threads: int | None = None,
    self_sense_jobs: int = 1,
) -> dict[str, Any]:
    """Port of ``full_simulator.m``.

    ``source_transducer``: the pulse's transducer source
    (:func:`~pyproteus.acoustic.define_source_transducer`, as a
    :class:`~pyproteus.acoustic.Source` or dict); ``sensor_transducer``: the
    transducer sensor; ``sensor_frame``/``sensor_weights_frame``/
    ``sensor_mask_idx_frame``: the frame's bubble sensor, weights
    (``N_MB × nnz``) and 0-based mask indices
    (:func:`~pyproteus.acoustic.define_sensor_MB`); ``sensed_p``: first-run
    pressure at the bubbles; ``kgrid``: :class:`~pyproteus.backends.kwave.KGrid`
    (its ``Nt`` is replaced); ``run_param`` as
    :func:`~pyproteus.acoustic.simulation.run_simulation` plus ``tr``,
    ``max_trans_dist``, ``max_dist``, ``pulse_length``, ``N_interactions``.

    Interaction: mass sources (``k_max`` of the k-Wave grid) added to the
    transducer source, one k-Wave run over ``Nt2`` samples recording at the
    bubbles, ``sensed_p = W·p − self_sense``. Last stage: one k-Wave run over
    ``Nt3`` samples recording at the transducer. Returns k-Wave's
    ``sensor_data`` (``{'p': (n_trans, Nt3)}``).

    ``self_sense`` (D-27): ``"impulse_response"`` (default; impulse responses
    computed once per call, i.e. per frame and pulse, and reused over the
    iterations), ``"strict"`` (MATLAB: one k-Wave run per bubble and
    iteration), ``"green"`` (opt-in homogeneous Green's function, changes
    results). ``self_sense_jobs``: bubbles run concurrently.
    """
    if self_sense not in SELF_SENSE_MODES:
        raise ValueError(f"self_sense must be one of {SELF_SENSE_MODES}, got {self_sense!r}")
    tr = np.asarray(_rp(run_param, "tr"), dtype=float).reshape(-1)
    c0 = _struct.scalar(_struct.get(Medium, "SpeedOfSound"))
    n_interactions = int(_struct.scalar(_rp(run_param, "N_interactions")))
    n_sup = self_sense_support(Medium, Transmit, grid)
    source_transducer = _as_source_dict(source_transducer)
    weights_t = sensor_weights_frame.T
    cache = SelfSenseCache() if self_sense != "strict" else None
    kw = {"binary_env": binary_env, "num_threads": num_threads}
    mb_idx = _struct.get(mb, "idx")
    mb_points = _struct.get(mb, "points")

    sensed_p = np.asarray(sensed_p)
    if not sensed_p.shape[0]:  # no bubble in the grid: only the receive run is needed (B-331)
        n_interactions = 0
    for _ in range(n_interactions):
        kgrid = dataclasses.replace(kgrid, Nt=_nt(_t_end_2(run_param, c0), kgrid.dt))
        ms = _mass_source(
            sensed_p, mb, kgrid, Medium, Microbubble, Transmit, step_control, run_param
        )
        source = update_source(
            source_transducer, ms, weights_t, sensor_mask_idx_frame, grid, medium
        )
        sd = run_simulation(run_param, kgrid, medium, source, sensor_frame, **kw)
        p = np.asarray(sd["p"])
        sensed = np.asarray(sensor_weights_frame @ p.astype(np.float64), dtype=np.float64)
        sensed = sensed.astype(p.dtype)
        ss = compute_self_sense_pressure(
            kgrid,
            grid,
            mb_idx,
            mb_points,
            ms,
            medium,
            n_sup,
            run_param,
            impulse_response=self_sense != "strict",
            cache=cache,
            homogeneous=self_sense == "green",
            n_jobs=self_sense_jobs,
            **kw,
        )
        # MATLAB single - double: the double operand is cast to single first
        sensed_p = sensed - ss.astype(sensed.dtype)

    kgrid = dataclasses.replace(kgrid, Nt=_nt(tr[2], kgrid.dt))
    ms = _mass_source(sensed_p, mb, kgrid, Medium, Microbubble, Transmit, step_control, run_param)
    source = update_source(source_transducer, ms, weights_t, sensor_mask_idx_frame, grid, medium)
    return run_simulation(run_param, kgrid, medium, source, sensor_transducer, **kw)


def _as_source_dict(source: Any) -> dict[str, Any] | None:
    if source is None or isinstance(source, dict):
        return source
    if dataclasses.is_dataclass(source):
        return {
            f.name: getattr(source, f.name)
            for f in dataclasses.fields(source)
            if getattr(source, f.name) is not None
        }
    return dict(vars(source))
