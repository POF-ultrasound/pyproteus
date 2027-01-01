"""``pyproteus.estimate``: memory model against measured peaks, time calibration."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("kwave")

from pyproteus.config import default_settings, load_settings_json
from pyproteus.estimate import (
    calibrate_time,
    estimate,
    estimate_memory,
    format_bytes,
    kwave_bytes,
    needs_derived,
    resolve_settings,
)
from tests.unit.test_simulators import _write_ground_truth

ROOT = Path(__file__).resolve().parents[2]
TINY = Path(__file__).parent / "data" / "main_rf_tiny.json"
WRAPPER = ROOT / "tools" / "kwave_binaries" / "bin" / "macos" / "kspaceFirstOrder-OMP"


def _kwave_binary() -> str | None:
    """A runnable k-Wave OMP binary (``$PYPROTEUS_KWAVE_BINARY``/bundled, else the D-10 macOS
    wrapper), or None."""
    from pyproteus.backends.kwave import binary_path

    for candidate in (None, WRAPPER):
        try:
            path = binary_path("cpu", candidate)
            env = {"KWAVE_PYTHON": sys.executable, **os.environ}
            r = subprocess.run([str(path), "--version"], env=env, capture_output=True, timeout=30)
        except Exception:
            continue
        if r.returncode == 0:
            return str(path)
    return None


needs_binary = pytest.mark.skipif(
    _kwave_binary() is None or importlib.util.find_spec("resource") is None,
    reason="no runnable k-Wave binary, or no `resource` module (Windows) to measure the peak",
)


def _measure_module():
    spec = importlib.util.spec_from_file_location(
        "measure_kwave_memory", ROOT / "tools" / "perf" / "measure_kwave_memory.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_format_bytes() -> None:
    assert format_bytes(512) == "512 B" and format_bytes(3 * 2**20) == "3.0 MB"


def test_derived_detection_and_resolution() -> None:
    s = default_settings()
    assert needs_derived(s)
    r = resolve_settings(s)
    assert not needs_derived(r) and r is not s
    assert resolve_settings(r) is r
    assert needs_derived(s)  # input untouched


def test_memory_model_tiny() -> None:
    s = load_settings_json(TINY)
    est = estimate_memory(s)
    q = est.quantities
    nx, ny, nz = q["full_grid"]
    assert q["grid_points_full"] == nx * ny * nz
    by = {i.name: i for i in est.items}
    assert by["k-Wave grid fields"].nbytes == kwave_bytes(nx * ny * nz)
    assert by["k-Wave grid fields"].where == "cpu"
    # first-run recording on disk: bubble voxels for the one-way window, transducer for all steps
    rec = by["first-run recording"]
    assert rec.where == "disk"
    assert rec.nbytes < q["pulses_per_frame"] * q["sensor_voxels"] * q["steps_kwave"] * 4
    assert by["first-run rows of one frame"].where == "cpu"
    assert by["first-run rows of one frame"].nbytes < rec.nbytes / q["pulses_per_frame"]
    # the bubble stage holds one block: a set block size bounds it
    s.SimulationParameters.BubbleBlockSize = 15.0
    one = {i.name: i for i in estimate_memory(s, n_bubbles=500).items}
    s.SimulationParameters.BubbleBlockSize = 500.0
    all_ = {i.name: i for i in estimate_memory(s, n_bubbles=500).items}
    assert one["bubble stage (ODE, filters)"].nbytes < all_["bubble stage (ODE, filters)"].nbytes
    s.SimulationParameters.rmfield("BubbleBlockSize")
    assert est.cpu_bytes == sum(i.nbytes for i in est.items if i.where == "cpu")
    assert est.gpu_bytes == 0 and est.disk_bytes > 0
    assert est.max_workers(ram_bytes=2 * est.cpu_bytes) == 2
    assert est.max_workers(ram_bytes=est.cpu_bytes - 1) == 0


def test_bubble_stage_constant_matches_block_sizing() -> None:
    from pyproteus.acoustic.mass_source import BYTES_PER_BUBBLE_SAMPLE
    from pyproteus.estimate import BUBBLE_STAGE_BYTES_PER_SAMPLE

    assert BUBBLE_STAGE_BYTES_PER_SAMPLE == BYTES_PER_BUBBLE_SAMPLE


def test_memory_scales_with_bubbles_and_grid() -> None:
    s = load_settings_json(TINY)
    small, big = estimate_memory(s, n_bubbles=5), estimate_memory(s, n_bubbles=200)
    assert big.cpu_bytes > small.cpu_bytes
    assert big.quantities["bubbles_per_pulse"] == 200
    s2 = s.model_copy(deep=True)
    s2.SimulationParameters.PointsPerWavelength = 2 * float(
        s.SimulationParameters.PointsPerWavelength
    )
    s2.SimulationParameters.GridSize = None
    s2.Geometry.Domain.Xmin = None  # re-derive for the finer grid
    bigger = estimate_memory(s2)
    ratio = bigger.quantities["grid_points_full"] / small.quantities["grid_points_full"]
    assert 2.5 < ratio < 12  # the PML padding dilutes the 8× of the core grid


def test_gpu_solver_puts_kwave_on_the_device() -> None:
    s = load_settings_json(TINY)
    s.SimulationParameters.Solver = "3DG"
    s.SimulationParameters.DeviceNumber = 0.0
    est = estimate_memory(s)
    assert est.quantities["device"] == "gpu"
    gpu = {i.name for i in est.items if i.where == "gpu"}
    assert "k-Wave grid fields" in gpu and "RF kernel" in gpu
    assert est.gpu_bytes > 0
    assert est.max_workers(gpu_bytes=3 * est.gpu_bytes) == 3


def test_hybrid_echo_counted_once_on_the_device_and_twice_on_the_host() -> None:
    """B-335: one pulse's field on the GPU at a time; gathered and summed on the host."""
    s = load_settings_json(TINY)
    s.SimulationParameters.Solver = "3DG"
    s.SimulationParameters.DeviceNumber = 0.0
    est = estimate_memory(s)
    assert est.quantities["hybrid"]
    by = {i.name: i for i in est.items}
    dev, host = by["bubble echo at the transducer voxels"], by["bubble echo on the host"]
    assert (dev.where, host.where) == ("gpu", "cpu")
    assert host.nbytes == 2 * dev.nbytes
    # the receive stage's temporaries: within MaxArrayElements, and on the device
    assert by["propagation temporaries"].where == "gpu"
    assert by["propagation temporaries"].nbytes <= 4 * 8 * (2**26 // 4) + dev.nbytes
    cpu = {i.name: i for i in estimate_memory(load_settings_json(TINY)).items}
    assert "bubble echo at the transducer voxels" not in cpu
    assert cpu["bubble echo on the host"].nbytes == host.nbytes


def test_exact_counts_from_ground_truth(tmp_path: Path) -> None:
    s = load_settings_json(TINY)
    gt = tmp_path / "gt"
    _write_ground_truth(gt, s, int(s.Acquisition.NumberOfFrames), int(s.Microbubble.Number))
    exact = estimate_memory(s, ground_truth=gt)
    bound = estimate_memory(s)
    assert exact.quantities["basis"] == "ground truth"
    assert exact.quantities["bubbles_per_pulse"] == int(s.Microbubble.Number)
    assert exact.quantities["sensor_voxels"] <= bound.quantities["sensor_voxels"]
    with pytest.raises(FileNotFoundError):
        estimate_memory(s, ground_truth=tmp_path / "nothing")


@needs_binary
def test_kwave_bytes_vs_measured_binary() -> None:
    """The k-Wave line against the binary's peak RSS at two grid sizes (±15 %)."""
    mod = _measure_module()
    env = dict(os.environ)
    binary = _kwave_binary()
    for n in (64, 96):
        out = subprocess.run(
            [sys.executable, "-c", mod.CODE, str(n), binary],
            capture_output=True, text=True, check=True, env=env,
        ).stdout  # fmt: skip
        r = json.loads(out.strip().splitlines()[-1])
        est = kwave_bytes(r["full_points"])
        assert 0.85 < est / r["peak_bytes"] < 1.15, (n, est, r["peak_bytes"])


@needs_binary
@pytest.mark.slow
def test_total_vs_measured_peak_on_tiny_case(tmp_path: Path) -> None:
    """Whole tiny run (20 bubbles, k-Wave C++ binary) in a fresh process: the estimate (Python
    worker + k-Wave) against the sum of the measured peaks (±35 %)."""
    code = f"""
import json, resource, ssl, sys, warnings, xml.parsers.expat
warnings.simplefilter("ignore")
from pathlib import Path
from pyproteus.config import load_settings_json
from pyproteus.estimate import estimate_memory
from tests.unit.test_simulators import _write_ground_truth
s = load_settings_json({str(TINY)!r})
s.SimulationParameters.Solver = "3DC"
s.Microbubble.Number = 20.0
tmp = Path({str(tmp_path)!r}); gt = tmp / "gt"
_write_ground_truth(gt, s, 2, 20)
est = estimate_memory(s, ground_truth=gt)
from pyproteus.acoustic import main_RF
main_RF(s, gt, tmp / "out", verbose=False, binary_path={_kwave_binary()!r})
own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
k = 1 if sys.platform == "darwin" else 1024
print(json.dumps(dict(measured=(own + child) * k, estimate=est.cpu_bytes)))
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT)]))
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env,
        cwd=ROOT,
    ).stdout  # fmt: skip
    r = json.loads(out.strip().splitlines()[-1])
    assert 0.65 < r["estimate"] / r["measured"] < 1.35, r


@pytest.mark.slow
def test_calibrate_time_tiny() -> None:
    s = load_settings_json(TINY)
    msgs = []
    est = estimate(s, progress=msgs.append, steps=(4, 8), bubble_counts=(2, 4))
    t = est.time
    assert t is not None and t.kwave_seconds_per_step > 0 and t.bubble_seconds_per_pulse > 0
    assert t.total_seconds == pytest.approx(t.kwave_seconds + t.bubble_seconds)
    assert t.kwave_seconds == pytest.approx(
        t.kwave_seconds_per_step
        * est.quantities["steps_kwave"]
        * est.quantities["pulses_per_frame"]
    )
    assert any("k-Wave calibration" in m for m in msgs) and any("bubble-stage" in m for m in msgs)
    assert np.isfinite(t.calibration_seconds)
    no_time = estimate(s, calibrate=False)
    assert no_time.time is None
    again = calibrate_time(s, est, steps=(4, 8), bubble_counts=(2, 4))
    assert np.isfinite(again.total_seconds) and again.total_seconds > 0
    # a second calibration agrees within a loose factor: shared CI runners gave 5x on the
    # tiny grid (B-292); the tight factor-3 check runs locally only
    factor = 10 if os.environ.get("CI") else 3
    assert 1 / factor < again.total_seconds / t.total_seconds < factor
