"""Resource estimate of a run (D-40): exact memory from the settings, time from a calibration run.

**Memory** (:func:`estimate_memory`) is computed from the quantities the run itself derives from
the settings: the k-Wave grid (``define_grid``), the transducer integration points and sensor
(``define_sensor_transducer``), the travel times (number of time steps), the sensor voxels of
one bubble (``define_sensor_MB`` on a probe bubble) and, when a ground truth is given, the exact
union of bubble sensor voxels over all frames. Every array that lives for the whole run or for one
frame gets one line (:class:`MemoryItem`), on the CPU (host RAM), the GPU or the disk (temporary
k-Wave files, the first-run recording that workers read per frame). The shared stage also holds
the recording writer's buffers (``acoustic.recording.DEFAULT_BLOCK_BYTES``, twice) while it
converts the k-Wave output; that is not added, as it is freed before the frames run. The k-Wave binary's own working set is ``KWAVE_BYTES_PER_POINT`` per grid point
including PML (single precision) plus a fixed 20 MB, measured on the binary
(``tools/m5/measure_kwave_memory.py``, agrees within 5 % from 0.6 to 5.8 M points).

**Time** (:func:`calibrate_time`) runs the real grid for a few time steps on this machine:
k-Wave is timed at two step counts (the slope removes setup and I/O), and the bubble stage
(``hybrid_simulator``) at a few synthetic bubble counts, then both are extrapolated to the real
number of time steps, pulses, frames and bubbles. PROTEUS's fitted time model is not ported.
"""

# ruff: noqa: E501

from __future__ import annotations

import math
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pyproteus.config import Settings, complete_settings, update_derived_settings

__all__ = [
    "BUBBLE_STAGE_BYTES_PER_SAMPLE",
    "CUDA_CONTEXT_BYTES",
    "CUDA_HOST_BYTES",
    "KWAVE_BASE_BYTES",
    "KWAVE_BYTES_PER_POINT",
    "PYTHON_BASE_BYTES",
    "Estimate",
    "MemoryItem",
    "TimeEstimate",
    "calibrate_time",
    "estimate",
    "estimate_memory",
    "format_bytes",
    "kwave_bytes",
    "needs_derived",
    "resolve_settings",
]

#: Bytes per grid point (core + PML) of the k-Wave C++ binary, single precision, nonlinear and
#: absorbing medium: real 3-D work arrays, FFT temporaries and medium arrays. Measured with
#: ``tools/m5/measure_kwave_memory.py`` (peak RSS 84 / 186 / 362 / 616 MB at 0.59 / 1.56 / 3.24 /
#: 5.83 M points: 108 B/point + a 20 MB baseline fits within 5 %).
KWAVE_BYTES_PER_POINT = 108
KWAVE_BASE_BYTES = 20 * 2**20
#: Resident size of a worker's Python at its peak on the tiny case, bubble stage excluded:
#: interpreter, NumPy/SciPy/h5py/k-Wave (≈ 135 MB after import) and what the first frame loads and
#: allocates (≈ 170 MB more). Measured: 312 MB self peak with 20 bubbles on the 72×48×50 grid.
PYTHON_BASE_BYTES = 300 * 2**20
#: GPU runs: device memory of the CUDA context (CuPy kernels, cuFFT/cuBLAS handles) and the host
#: memory of the CUDA runtime libraries, on top of the arrays. Measured once on an RTX 6000 (peak
#: 0.27 GB device, 1.09 GB host for one worker on the pipe case against 0.04 / 0.36 GB without
#: these items); re-measure with ``tools/bench/scaling.py``.
#: Minimum extra time (s) the longer k-Wave calibration run must add over the shorter one.
KWAVE_CALIBRATION_MIN_SPAN_S = 3.0
CUDA_CONTEXT_BYTES = 250 * 2**20
CUDA_HOST_BYTES = 500 * 2**20
#: Bytes per bubble and microbubble-rate sample of the bubble stage (interpolated pressure, ODE
#: solution, filter temporaries of ``compute_bubble_mass_source``), held for one bubble block at a
#: time; plus a fixed working set (sinc-matrix chunks, one ODE batch). Measured with tracemalloc on
#: the P4-1 case (19 069 samples per bubble): peak 133 MB at 15 bubbles, 167 MB at 400, 116 MB at
#: 400 in blocks of 30 (``tools/perf``, docs/dev/performance-scaling.md).
BUBBLE_STAGE_BYTES_PER_SAMPLE = 24  # = acoustic.mass_source.BYTES_PER_BUBBLE_SAMPLE (block size)
BUBBLE_STAGE_BASE_BYTES = 128 * 2**20
#: Working memory of each further sinc-matrix chunk computed at the same time (three arrays).
SINC_CHUNK_BYTES = 3 * 8 * 2**22
#: Bytes per grid point of the temporary k-Wave HDF5 input (c0, rho0, BonA, alpha_coeff: float32,
#: plus the absorbing/nonlinear coefficient fields).
KWAVE_FILE_BYTES_PER_POINT = 16
_MAX_ARRAY_ELEMENTS = 2**26


def kwave_bytes(grid_points: int) -> int:
    """Peak resident memory of the k-Wave C++ binary for a grid of ``grid_points`` (PML included)."""
    return int(KWAVE_BYTES_PER_POINT * grid_points + KWAVE_BASE_BYTES)


def format_bytes(n: float) -> str:
    """``1.5 GB`` style size (powers of 1024)."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    raise AssertionError  # pragma: no cover


@dataclass(frozen=True)
class MemoryItem:
    """One allocation: where it lives (``"cpu"``, ``"gpu"``, ``"disk"``), how big, and what."""

    name: str
    nbytes: int
    where: str
    note: str = ""


@dataclass
class TimeEstimate:
    """Time from the calibration run (seconds)."""

    kwave_seconds_per_step: float
    kwave_seconds: float
    bubble_seconds_per_pulse: float
    bubble_seconds: float
    total_seconds: float
    calibration_seconds: float
    notes: list[str] = field(default_factory=list)


@dataclass
class Estimate:
    """Memory (per worker) and optionally time of one run."""

    quantities: dict[str, Any]
    items: list[MemoryItem]
    time: TimeEstimate | None = None

    def total(self, where: str) -> int:
        return sum(i.nbytes for i in self.items if i.where == where)

    @property
    def cpu_bytes(self) -> int:
        """Host RAM per worker."""
        return self.total("cpu")

    @property
    def gpu_bytes(self) -> int:
        """Device memory per worker (0 on a CPU run)."""
        return self.total("gpu")

    @property
    def disk_bytes(self) -> int:
        """Temporary k-Wave files per worker (the RF output is listed under ``cpu`` as well)."""
        return self.total("disk")

    def max_workers(self, ram_bytes: float | None = None, gpu_bytes: float | None = None) -> int:
        """Largest worker count whose per-worker RAM (and GPU) fits (at least 0)."""
        n = math.inf
        if ram_bytes is not None and self.cpu_bytes:
            n = min(n, ram_bytes // self.cpu_bytes)
        if gpu_bytes is not None and self.gpu_bytes:
            n = min(n, gpu_bytes // self.gpu_bytes)
        return int(n) if n != math.inf else 0


# ---------------------------------------------------------------------- settings


def needs_derived(settings: Settings) -> bool:
    """True if the derived fields (domain, sampling rate, grid size, delays) are still missing."""
    d = settings.Geometry.Domain if settings.Geometry is not None else None
    sp = settings.SimulationParameters
    return not (
        d is not None
        and d.Xmin is not None
        and d.Vertices is not None
        and sp is not None
        and sp.GridSize is not None
        and settings.Transmit is not None
        and settings.Transmit.Delays is not None
    )


def resolve_settings(settings: Settings) -> Settings:
    """Settings with the computed fields filled in (the same object when all are present).

    Raises :class:`~pyproteus.config.StaleSettingsError` when a present one no longer matches
    the settings it is computed from (B-337).
    """
    if needs_derived(settings):
        return update_derived_settings(settings)
    return complete_settings(settings)


# ------------------------------------------------------------------------ memory


def _setup(settings: Settings, device_number: int | None = None) -> Any:
    from pyproteus.acoustic.setup import setup_run

    return setup_run(
        settings,
        "",
        "",
        device_number=device_number,
        resolve_binary=False,
        check_ground_truth=False,
    )


def _nt(t_end: float, dt: float) -> int:
    return int(np.floor(t_end / dt)) + 1


def _probe_bubble(grid: Any, geometry: Any) -> Any:
    from pyproteus.acoustic.sensor import define_sensor_MB

    # off the grid nodes (a bubble on a node would sense a single voxel)
    c = np.array(
        [
            [
                grid.x[grid.Nx // 2] + 0.37 * grid.dx,
                grid.y[grid.Ny // 2] + 0.41 * grid.dy,
                grid.z[grid.Nz // 2] + 0.23 * grid.dz,
            ]
        ]
    )
    mb = {"points": c, "radii": np.array([1e-6]), "velocities": np.zeros((1, 3))}
    return define_sensor_MB(grid, mb)


def estimate_memory(
    settings: Settings,
    *,
    ground_truth: str | os.PathLike[str] | None = None,
    n_bubbles: int | None = None,
    pml_rounding: str | None = None,
) -> Estimate:
    """Memory per worker for a run of ``settings`` (see the module docstring).

    ``ground_truth`` (HDF5 file or MATLAB folder) gives the exact bubble count and sensor voxels;
    otherwise ``n_bubbles`` (default ``Microbubble.Number``) bubbles are assumed to occupy
    distinct voxels, an upper bound.
    """
    from pyproteus.acoustic import _struct
    from pyproteus.acoustic.grid import define_grid
    from pyproteus.acoustic.mass_source import default_block_size, resolve_block_size
    from pyproteus.acoustic.sensor import define_sensor_transducer
    from pyproteus.acoustic.signals import _CHUNK_ELEMENTS, _CHUNK_THREADS
    from pyproteus.acoustic.simulators import resolve_direct_receive
    from pyproteus.acoustic.transducer_integration import (
        compute_travel_times,
        get_transducer_integration_delays,
        get_transducer_integration_points,
    )
    from pyproteus.numerics.parallel import get_num_threads

    settings = resolve_settings(settings)
    setup = _setup(settings)
    s = setup.settings
    from pyproteus.config.compat import compat_mode

    with compat_mode(s.compat):
        grid = define_grid(s.SimulationParameters, s.Geometry, pml_rounding=pml_rounding)
    T = get_transducer_integration_points(s.Transducer, grid)
    T = get_transducer_integration_delays(T, s.Medium)
    rp = compute_travel_times(setup.run_param, s.Geometry, s.Medium, T, s.Transmit)
    sensor_t, weights = define_sensor_transducer(T, grid)
    probe, w_probe, _, _ = _probe_bubble(grid, s.Geometry)
    vox_per_bubble = int(np.count_nonzero(probe.mask))
    nnz_per_bubble = int(w_probe.nnz)

    dt = float(grid.dt)
    hybrid = bool(_struct.get(s.SimulationParameters, "HybridSimulation"))
    with compat_mode(s.compat):
        direct, _ = resolve_direct_receive(s.SimulationParameters)
    seq = len(setup.sequence)
    acq = s.Acquisition
    n_frames_run = len(setup.frames())
    n_frames = int(_struct.scalar(acq.NumberOfFrames))
    nt1, nt2, nt3 = (_nt(t, dt) for t in rp["tr"])
    nt_kwave = nt3 if hybrid else nt1
    cast = str(rp.get("DATA_CAST", "single"))
    gpu_kwave = setup.config.device == "gpu"
    gpu_rf = str(rp.get("DATA_CAST_RF", "single")).startswith("gpuArray")
    gpu_prop = cast.startswith("gpuArray")
    rf_bytes_el = 4 if "single" in str(rp.get("DATA_CAST_RF", "single")) else 8
    # propagation and RF kernels compute in the data precision: complex64 for single classes
    prop_bytes_el = 4 if "single" in cast else 8

    core = int(np.prod(grid.shape))
    full = int(np.prod(grid.full_size))
    n_el = int(_struct.scalar(s.Transducer.NumberOfElements))
    n_int = int(
        np.shape(
            T.integration_points
            if hasattr(T, "integration_points")
            else _struct.get(T, "integration_points")
        )[1]
    )
    n_points = n_el * n_int
    n_vox_trans = int(np.count_nonzero(sensor_t.mask))

    # bubbles
    if ground_truth is not None:
        nb_pulse, n_vox_bubbles = _ground_truth_counts(setup, grid, ground_truth)
        basis = "ground truth"
    else:
        nb_pulse = int(n_bubbles if n_bubbles is not None else _struct.scalar(s.Microbubble.Number))
        n_vox_bubbles = min(core, vox_per_bubble * nb_pulse * n_frames_run * seq)
        basis = f"{nb_pulse} bubbles, distinct voxels (upper bound)"
    n_sensor = min(core, n_vox_trans + n_vox_bubbles) if hybrid else n_vox_bubbles
    n_sensor = max(n_sensor, 1)

    items: list[MemoryItem] = []

    def add(name: str, nbytes: float, where: str, note: str = "") -> None:
        items.append(MemoryItem(name, math.ceil(nbytes), where, note))

    kw_where = "gpu" if gpu_kwave else "cpu"
    add(
        "k-Wave grid fields",
        kwave_bytes(full),
        kw_where,
        f"{full:,} points incl. PML × {KWAVE_BYTES_PER_POINT} B (single precision) + 20 MB",
    )
    add(
        "Python worker baseline",
        PYTHON_BASE_BYTES,
        "cpu",
        "interpreter, libraries and first-frame allocations (measured)",
    )
    if gpu_kwave or gpu_prop or gpu_rf:
        add(
            "CUDA context",
            CUDA_CONTEXT_BYTES,
            "gpu",
            "CuPy kernels, cuFFT/cuBLAS handles (measured)",
        )
        add(
            "CUDA runtime (host)",
            CUDA_HOST_BYTES,
            "cpu",
            "CUDA libraries resident in the worker (measured)",
        )
    if gpu_kwave:
        add("k-Wave host buffers", 24 * full, "cpu", "input read and output staging")
    add(
        "k-Wave input/output files",
        KWAVE_FILE_BYTES_PER_POINT * full + 4 * n_sensor * nt_kwave,
        "disk",
        "temporary HDF5 in the data path",
    )
    # first k-Wave run, kept on disk (cache/recording): bubble voxels for the one-way window only
    n_vox_trans_run = n_vox_trans if hybrid else 0
    # direct receive (D-45): the transducer rows are read once, when the run is prepared
    n_vox_trans_frame = 0 if direct else n_vox_trans_run
    recording = seq * 4 * (n_vox_bubbles * nt1 + n_vox_trans_run * nt_kwave)
    add(
        "first-run recording",
        recording,
        "disk",
        f"{seq} pulse(s): {n_vox_bubbles:,} bubble voxels × {nt1:,} steps + "
        f"{n_vox_trans_run:,} transducer voxels × {nt_kwave:,} steps, float32 ({basis}); "
        "in the run folder, read per frame",
    )
    add(
        "first-run recording tiles",
        recording / seq,
        "disk",
        "temporary, while one pulse's recording is written",
    )
    # medium arrays in the Python process (float64 in define_medium: c, rho, BonA, alpha)
    add("medium arrays", 4 * 8 * core, "cpu", f"{core:,} core points × 4 float64 fields")
    add(
        "sensor masks",
        3 * core + 8 * n_sensor,
        "cpu",
        "transducer, bubble and union masks + indices",
    )
    add(
        "transducer sensor weights",
        weights.data.nbytes + weights.indices.nbytes + weights.indptr.nbytes,
        "cpu",
        f"CSR {weights.shape[0]} × {weights.shape[1]}",
    )
    vox_frame = min(n_vox_bubbles, vox_per_bubble * nb_pulse)
    add(
        "first-run rows of one frame",
        4 * (vox_frame * nt1 + n_vox_trans_frame * nt_kwave),
        "cpu",
        f"{vox_frame:,} bubble voxels × {nt1:,} steps + {n_vox_trans_frame:,} transducer voxels "
        f"× {nt_kwave:,} steps float32, read from the recording",
    )
    add(
        "transducer pressure (sensor_weights @ p)",
        2 * 8 * n_points * nt_kwave,
        "cpu",
        f"{n_points} integration points × {nt_kwave:,} steps float64",
    )
    add(
        "RF of one frame",
        seq * n_el * rf_bytes_el * int(1.5 * nt3),
        "cpu",
        f"{seq} pulse(s) × {n_el} elements",
    )
    # bubble stage, one bubble block at a time: the mass sources come from the sensed samples,
    # nt1 in the hybrid path, the interaction window nt2 in the full path after an interaction
    n_int = int(_struct.scalar(_struct.get(s.SimulationParameters, "NumberOfInteractions") or 0))
    n_sensed = nt2 if (not hybrid and n_int > 0) else nt1
    fs_mb = float(_struct.scalar(s.Microbubble.SamplingRate))
    m_mb = math.floor((n_sensed - 1) * dt * fs_mb) + 1
    block = resolve_block_size(_struct.get(s.SimulationParameters, "BubbleBlockSize"))
    block_n = default_block_size(m_mb, kwave_samples=n_sensed) if block == "auto" else block
    in_block = min(nb_pulse, block_n)
    chunks = math.ceil(m_mb * n_sensed / _CHUNK_ELEMENTS)
    chunks = min(chunks, _CHUNK_THREADS, get_num_threads())
    add(
        "bubble stage (ODE, filters)",
        BUBBLE_STAGE_BASE_BYTES
        + SINC_CHUNK_BYTES * (chunks - 1)
        + BUBBLE_STAGE_BYTES_PER_SAMPLE * in_block * (m_mb + n_sensed)
        + prop_bytes_el * nb_pulse * m_mb,  # ODE input of every bubble (one product, bit-equal)
        "cpu",
        f"blocks of {in_block} bubble(s) (BubbleBlockSize {'auto: from the available RAM' if block == 'auto' else block}) "
        f"× {m_mb:,} samples at {fs_mb / 1e6:.0f} MHz, plus the ODE input of all bubbles and a fixed working set (measured)",
    )
    if direct:
        from pyproteus.acoustic.direct_receive import BATCH_BYTES_PER_VALUE, MAX_BATCH_VALUES
        from pyproteus.numerics.parallel import get_num_threads

        batch = MAX_BATCH_VALUES["gpu" if gpu_prop else "cpu"]
        batch = max(batch, 3 * n_el * nt3)  # at least one bubble
        threads = 1 if gpu_prop else get_num_threads()
        add(
            "direct receive",
            BATCH_BYTES_PER_VALUE * batch * threads,
            "gpu" if gpu_prop else "cpu",
            f"at most {batch:,} values × {BATCH_BYTES_PER_VALUE} B per batch, {threads} batch(es) at once",
        )
        add(
            "echoes of one frame",
            2 * 8 * n_el * int(1.05 * nt3),
            "cpu",
            f"{n_el} elements, float64",
        )
    elif hybrid:
        echo = prop_bytes_el * n_vox_trans * nt3
        echo_on_gpu = gpu_prop and n_vox_trans * nt3 <= 2**30
        if echo_on_gpu:
            add(
                "bubble echo at the transducer voxels",
                echo,
                "gpu",
                f"{n_vox_trans:,} voxels × {nt3:,} steps, one pulse at a time; kept on the host "
                "instead when it exceeds half the device's free memory (B-335)",
            )
        add(
            "bubble echo on the host",
            2 * echo,
            "cpu",
            f"{n_vox_trans:,} voxels × {nt3:,} steps: the propagated field "
            f"{'gathered from the GPU ' if echo_on_gpu else ''}and its sum with the transducer's "
            "own first-run data",
        )
        cplx = 2 * prop_bytes_el
        interaction = 3 * cplx * min(_MAX_ARRAY_ELEMENTS // 4, nb_pulse * nb_pulse * 64)
        # receive stage: Green's function block, its inverse FFT and cuFFT work area (each within
        # MaxArrayElements/4 complex elements and the field size, about nt3 frequencies per row),
        # plus one bubble's field on the distance grid (at most nt3 rows in the window)
        rows = min(n_vox_trans, nt3)
        receive = 4 * cplx * min(_MAX_ARRAY_ELEMENTS // 4, rows * nt3) + prop_bytes_el * rows * nt3
        add(
            "propagation temporaries",
            max(interaction, receive),
            "gpu" if gpu_prop else "cpu",
            f"bounded by MaxArrayElements = {_MAX_ARRAY_ELEMENTS:,}, complex{8 * cplx} ({cast}), "
            "plus one bubble's field on the distance grid",
        )
        if gpu_prop:
            add("bubble pressure on device", 3 * prop_bytes_el * nb_pulse * nt2, "gpu")
    else:
        add(
            "full-simulation sensor weights",
            12 * nnz_per_bubble * nb_pulse,
            "cpu",
            "w_frame, per frame",
        )
    if gpu_rf and not direct:
        add(
            "RF kernel",
            4 * 2 * rf_bytes_el * n_el * (nt3 + nt2),
            "gpu",
            f"FFT of the integration points, complex{16 * rf_bytes_el}",
        )

    q = {
        "core_grid": grid.shape,
        "full_grid": tuple(grid.full_size),
        "grid_points_full": full,
        "dt": dt,
        "steps_first_run": nt1,
        "steps_bubble_stage": nt2,
        "steps_receive": nt3,
        "steps_kwave": nt_kwave,
        "pulses_per_frame": seq,
        "frames": n_frames_run,
        "frames_total": n_frames,
        "bubbles_per_pulse": nb_pulse,
        "sensor_voxels": n_sensor,
        "hybrid": hybrid,
        "device": setup.config.device,
        "data_cast": cast,
        "basis": basis,
    }
    return Estimate(q, items)


def _ground_truth_counts(setup: Any, grid: Any, ground_truth: Any) -> tuple[int, int]:
    """Bubbles per pulse and exact number of bubble sensor voxels over the whole run."""
    from pyproteus.acoustic.sensor import define_sensor_MB_all
    from pyproteus.acoustic.setup import check_ground_truth_data, load_microbubbles, read_frame_tree

    s = setup.settings
    n_frames = int(s.Acquisition.NumberOfFrames)
    check_ground_truth_data(ground_truth, s.Acquisition, s.Microbubble)
    seq = setup.sequence

    def bubbles():
        for frame in setup.frames():
            tree = read_frame_tree(ground_truth, frame, n_frames)
            for k in range(1, len(seq) + 1):
                yield load_microbubbles(
                    ground_truth, frame, k, s.Geometry, n_frames, frame_tree=tree
                )

    _, idx, max_mb = define_sensor_MB_all(grid, bubbles())
    return int(max_mb), int(idx.size)


# -------------------------------------------------------------------------- time


def calibrate_time(
    settings: Settings,
    est: Estimate | None = None,
    *,
    steps: tuple[int, int] = (10, 40),
    bubble_counts: tuple[int, ...] = (4, 8, 16),
    ground_truth: str | os.PathLike[str] | None = None,
    repeats: int = 2,
    progress: Callable[[str], None] | None = None,
    binary_path: str | os.PathLike[str] | None = None,
    num_threads: int | None = None,
    device_number: int | None = None,
) -> TimeEstimate:
    """Time of the run from a short calibration on this machine (see the module docstring).

    k-Wave: the real grid with homogeneous constants, a point source and one sensor voxel, run
    for ``steps[0]`` and ``steps[1]`` time steps; the slope is the time per step. Bubble stage:
    ``hybrid_simulator`` on synthetic bubbles (counts ``bubble_counts``) at the real step counts,
    fitted as ``a + b·n`` and extrapolated to the real bubble number (the bubble-to-bubble
    propagation is quadratic in the bubble count, so the figure is a lower bound for very large
    bubble numbers; a note says so).
    """
    say = progress or (lambda msg: None)
    est = est or estimate_memory(settings)
    q = est.quantities
    settings = resolve_settings(settings)
    t0 = time.perf_counter()
    notes: list[str] = []

    per_step = _kwave_step_time(
        settings, q, steps, say, binary_path, num_threads, repeats, device_number
    )
    kwave_runs = q[
        "pulses_per_frame"
    ]  # the first runs: once per run, one per pulse of the sequence
    kwave_total = per_step * q["steps_kwave"] * kwave_runs
    notes.append("k-Wave: once per pulse of the sequence (first run), not per frame")

    per_pulse = 0.0
    bubble_total = 0.0
    if q["hybrid"]:
        per_pulse = _bubble_stage_time(settings, q, bubble_counts, say, ground_truth, device_number)
        bubble_total = per_pulse * q["frames"] * q["pulses_per_frame"]
        if q["bubbles_per_pulse"] > 4 * max(bubble_counts):
            how = (
                "from clusters of the real bubbles with a power law"
                if ground_truth is not None
                else "linearly: a lower bound (bubble-to-bubble propagation grows faster)"
            )
            notes.append(
                f"bubble stage extrapolated from {bubble_counts} to {q['bubbles_per_pulse']} bubbles {how}"
            )
    else:
        notes.append(
            "full simulation: only the first k-Wave runs are timed; "
            "per-frame full runs are not calibrated"
        )
    return TimeEstimate(
        kwave_seconds_per_step=per_step,
        kwave_seconds=kwave_total,
        bubble_seconds_per_pulse=per_pulse,
        bubble_seconds=bubble_total,
        total_seconds=kwave_total + bubble_total,
        calibration_seconds=time.perf_counter() - t0,
        notes=notes,
    )


def _kwave_step_time(
    settings: Settings,
    q: dict[str, Any],
    steps: tuple[int, int],
    say: Callable[[str], None],
    binary_path: Any,
    num_threads: int | None,
    repeats: int = 1,
    device_number: int | None = None,
) -> float:
    from pyproteus.acoustic.grid import define_grid
    from pyproteus.acoustic.simulation import run_simulation
    from pyproteus.backends.kwave import KGrid
    from pyproteus.config.compat import compat_mode

    setup = _setup(settings, device_number)
    s = setup.settings
    with compat_mode(s.compat):
        grid = define_grid(s.SimulationParameters, s.Geometry)
    c0 = float(s.Medium.SpeedOfSound)
    shape = grid.shape
    medium = {
        "sound_speed": np.full(shape, c0),
        "density": np.full(shape, float(s.Medium.Density)),
        "BonA": np.full(shape, float(s.Medium.BonA)),
        "alpha_coeff": np.full(shape, float(s.Medium.AttenuationA)),
        "alpha_power": float(s.Medium.AttenuationB),
    }
    rp = setup.config.run_param()
    if binary_path is not None:
        rp["BINARY_PATH"] = str(binary_path)
    elif rp.get("BINARY_PATH") is None:
        rp.pop("BINARY_PATH", None)
    from pyproteus.backends.kwave import binary_path as _binary

    if rp.get("backend") == "cpp" and "BINARY_PATH" not in rp:
        rp["BINARY_PATH"] = str(_binary(rp.get("device", "cpu")))
    rp["PML"] = grid.PML
    rp["record_movie"] = False
    mask = np.zeros(shape, dtype=bool)
    mask[shape[0] // 2, shape[1] // 2, shape[2] // 2] = True
    src = _PointSource(mask, steps[1])
    sensor = {"mask": mask, "record": ("p",)}
    max_steps = max(int(q["steps_kwave"]), steps[1])
    slopes = []
    n_hi = steps[1]
    with tempfile.TemporaryDirectory() as tmp:
        rp["DATA_PATH"] = tmp

        def timed_run(n: int) -> float:
            say(f"k-Wave calibration: {n} steps on {grid.full_size} points")
            src.nt = n
            t0 = time.perf_counter()
            run_simulation(
                rp,
                KGrid(shape, (grid.dx, grid.dy, grid.dz), grid.dt, n),
                medium,
                src.as_dict(),
                sensor,
                num_threads=num_threads,
            )
            return time.perf_counter() - t0

        for _ in range(max(1, repeats)):
            t_lo = timed_run(steps[0])
            t_hi = timed_run(n_hi)
            # a run has about a second of start-up noise: on a fast device (GPU) the step span must
            # be long enough that the noise is small against the time it adds (first repeat decides)
            while t_hi - t_lo < KWAVE_CALIBRATION_MIN_SPAN_S and n_hi < max_steps:
                n_hi = min(max_steps, n_hi * 4)
                t_hi = timed_run(n_hi)
            slope = (t_hi - t_lo) / (n_hi - steps[0])
            if slope <= 0:  # noise on a tiny grid: fall back to the average of the longer run
                slope = t_hi / n_hi
            slopes.append(slope)
    # best of the repeats: a slow slope is a disturbance (another job, a slow first call), not the machine
    return float(min(slopes))


@dataclass
class _PointSource:
    mask: np.ndarray
    nt: int

    def as_dict(self) -> dict[str, Any]:
        t = np.arange(self.nt) * 1.0
        return {"p_mask": self.mask.astype(float), "p": np.sin(0.5 * t)[None, :]}


def _real_bubble_cluster(
    setup: Any, ground_truth: Any, n: int, lo: np.ndarray, hi: np.ndarray
) -> dict[str, np.ndarray] | None:
    """The ``n`` bubbles of frame 1, pulse 1 nearest to its first bubble (local density kept)."""
    from pyproteus.acoustic.setup import check_ground_truth_data, load_microbubbles, read_frame_tree

    s = setup.settings
    n_frames = int(s.Acquisition.NumberOfFrames)
    check_ground_truth_data(ground_truth, s.Acquisition, s.Microbubble)
    frame = setup.frames()[0]
    tree = read_frame_tree(ground_truth, frame, n_frames)
    mb = load_microbubbles(ground_truth, frame, 1, s.Geometry, n_frames, frame_tree=tree)
    pts = np.asarray(mb["points"], dtype=float)
    inside = np.flatnonzero(
        np.all((pts >= lo) & (pts <= hi), axis=1)
    )  # bubbles outside the grid are dropped
    if len(inside) == 0:
        return None
    order = inside[
        np.argsort(np.linalg.norm(pts[inside] - pts[inside[0]], axis=1), kind="stable")[:n]
    ]
    return {k: np.asarray(mb[k])[order] for k in ("points", "radii", "velocities")}


def _bubble_stage_time(
    settings: Settings,
    q: dict[str, Any],
    counts: tuple[int, ...],
    say: Callable[[str], None],
    ground_truth: Any = None,
    device_number: int | None = None,
) -> float:
    """Seconds of the hybrid bubble stage for one pulse at the real bubble count.

    Without a ground truth: random bubbles in the domain, linear fit in the count (a lower bound,
    since random bubbles are far apart). With a ground truth: clusters of the real frame-1 bubbles
    (local density kept) at 4x ``counts``, a power-law fit ``t ~ n^p`` with ``1 <= p <= 2``
    extrapolated to the real count: the bubble-to-bubble propagation makes the cost grow faster
    than linearly.
    """
    from pyproteus.acoustic import _struct
    from pyproteus.acoustic.grid import define_grid
    from pyproteus.acoustic.sensor import define_sensor_MB
    from pyproteus.acoustic.simulators import (
        hybrid_element_pressure,
        hybrid_simulator,
        resolve_direct_receive,
    )
    from pyproteus.acoustic.source import preprocess_transmit
    from pyproteus.acoustic.transducer_integration import (
        compute_travel_times,
        get_transducer_integration_delays,
        get_transducer_integration_points,
    )
    from pyproteus.backends.kwave import KGrid
    from pyproteus.config.compat import compat_mode

    setup = _setup(settings, device_number)
    s = setup.settings
    with compat_mode(s.compat):
        grid = define_grid(s.SimulationParameters, s.Geometry)
    T = get_transducer_integration_delays(
        get_transducer_integration_points(s.Transducer, grid), s.Medium
    )
    rp = compute_travel_times(setup.run_param, s.Geometry, s.Medium, T, s.Transmit)
    rp["PML"] = grid.PML
    kgrid = KGrid(grid.shape, (grid.dx, grid.dy, grid.dz), grid.dt, q["steps_first_run"])
    transmit = preprocess_transmit(s.Transmit, s.Medium, kgrid)
    c0 = float(s.Medium.SpeedOfSound)
    one = (1, 1, 1)  # the propagation averages the medium
    medium = {
        "sound_speed": np.full(one, c0),
        "density": np.full(one, float(s.Medium.Density)),
        "BonA": np.full(one, float(s.Medium.BonA)),
        "alpha_coeff": np.full(one, float(s.Medium.AttenuationA)),
        "alpha_power": float(s.Medium.AttenuationB),
    }
    rng = np.random.default_rng(0)
    lo = np.array([grid.x[0], grid.y[0], grid.z[0]])
    hi = np.array([grid.x[-1], grid.y[-1], grid.z[-1]])
    nt1 = q["steps_first_run"]
    mask_idx_trans = np.flatnonzero(_transducer_mask(T, grid).reshape(-1, order="F"))
    t_axis = np.arange(nt1) * grid.dt
    f0 = float(_struct.scalar(s.Transmit.CenterFrequency))
    pulse = 2e5 * np.sin(2 * np.pi * f0 * t_axis) * np.exp(-(((t_axis - 3 / f0) * f0 / 1.5) ** 2))
    pts: list[tuple[int, float]] = []
    real = bool(ground_truth is not None and q["bubbles_per_pulse"] > max(counts))
    if real:
        counts = tuple(sorted({min(4 * c, q["bubbles_per_pulse"]) for c in counts}))  # 16, 32, 64
    # the first call is a warm-up (imports, first-use setup), not timed
    for k, n in enumerate((counts[0], *counts)):
        mb = _real_bubble_cluster(setup, ground_truth, n, lo, hi) if real else None
        if mb is None:
            points = lo + rng.random((n, 3)) * (hi - lo)
            mb = {"points": points, "radii": np.full(n, 2e-6), "velocities": np.zeros((n, 3))}
        n = len(mb["points"])
        _, _, mb, max_dist = define_sensor_MB(grid, mb)
        rpn = dict(rp)
        rpn["max_dist"] = max_dist
        sensed = np.tile(pulse.astype(np.float32), (len(mb["points"]), 1))
        say(f"bubble-stage calibration: {n} bubbles")
        t0 = time.perf_counter()
        with compat_mode(s.compat):  # native: exact receive on the CPU (B-313)
            direct, tol = resolve_direct_receive(s.SimulationParameters)
            if direct:
                hybrid_element_pressure(
                    T, sensed, mb, grid, medium, rpn, s.Medium, s.Microbubble, transmit,
                    nt=q["steps_receive"], tol=tol,
                )  # fmt: skip
            else:
                hybrid_simulator(
                    mask_idx_trans, sensed, mb, grid, medium, rpn, s.Medium, s.Microbubble, transmit
                )
        if k:
            pts.append((n, time.perf_counter() - t0))
    ns = np.array([p[0] for p in pts], dtype=float)
    ts = np.array([p[1] for p in pts])
    if len(set(ns)) < 2:
        return float(ts.mean() / ns[0] * q["bubbles_per_pulse"])
    if real and (ts > 0).all():
        p_exp = float(np.clip(np.polyfit(np.log(ns), np.log(ts), 1)[0], 1.0, 2.0))
        return float(ts[-1] * (q["bubbles_per_pulse"] / ns[-1]) ** p_exp)
    b, a = np.polyfit(ns, ts, 1)
    b = max(float(b), 0.0)
    a = max(float(a), 0.0)
    return a + b * q["bubbles_per_pulse"]


def _transducer_mask(T: Any, grid: Any) -> np.ndarray:
    from pyproteus.acoustic.sensor import define_sensor_transducer

    sensor, _ = define_sensor_transducer(T, grid)
    return np.asarray(sensor.mask, dtype=bool)


def estimate(
    settings: Settings,
    *,
    ground_truth: str | os.PathLike[str] | None = None,
    n_bubbles: int | None = None,
    calibrate: bool = True,
    progress: Callable[[str], None] | None = None,
    **kwargs: Any,
) -> Estimate:
    """Memory and (unless ``calibrate=False``) time of a run."""
    est = estimate_memory(settings, ground_truth=ground_truth, n_bubbles=n_bubbles)
    if calibrate:
        est.time = calibrate_time(
            settings, est, progress=progress, ground_truth=ground_truth, **kwargs
        )
    return est


# Measured on a shared GPU node (pipe_full, 10 frames, one GPU, 16 CPUs): frame-job speedup was
# 1.64 at 2 workers and 2.43 at 4, i.e. about 0.75 of the ideal frames / ceil(frames / workers).
WORKER_EFFICIENCY = 0.75


def worker_speedup(frames: int, workers: int) -> float:
    """Expected speedup of the frame jobs with ``workers`` workers (shared stage not included)."""
    if workers <= 1 or frames <= 1:
        return 1.0
    n = min(workers, frames)
    return max(1.0, WORKER_EFFICIENCY * frames / -(-frames // n))
