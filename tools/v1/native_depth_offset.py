"""B-338: depth error of a point target in ``"matlab"`` and ``"native"`` images.

Homogeneous, lossless, linear medium; P4-1 cut to 8 elements of 1 mm height, no
elevation lens, plane wave. Ideal point reflectors on the axis (the echo is a
delayed copy of the incident pressure), one RF frame per reflector:

* transmit: k-Wave with the source of the mode;
* receive: hybrid (Green's function to the transducer voxels) or full (k-Wave from a
  point source), then ``compute_RF_data``;
* the RF goes into a pyproteus RF file with the run's settings and through
  :func:`~pyproteus.reconstruction.das_reconstruction` like any other run.

The reference RF is the same chain with exact Green's functions and analytic delays
(no grid); it is beamformed with the time axis without a k-Wave correction. Its peak
carries what the pulse shape and the aperture do to the image, so the difference of
the two peaks is the depth error left by the correction. "before" keeps PROTEUS's
``dx/(2c)`` for every run (pyproteus before the fix), "after" is the library's axis.

Usage (one case per call, 1-2 minutes each at PPW 6; run them side by side):
    PYTHONPATH=src python tools/v1/native_depth_offset.py OUTDIR PPW matlab|native hybrid|full
"""

from __future__ import annotations

import dataclasses
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.integrate import cumulative_trapezoid

from pyproteus.acoustic import (
    compute_RF_data,
    define_sensor_MB,
    define_source_transducer,
    run_simulation,
    run_simulation_homogeneous,
    update_source,
)
from pyproteus.acoustic.main import _nt, _with_seq_pulse, prepare_simulation
from pyproteus.acoustic.sensor import _find
from pyproteus.acoustic.setup import setup_run
from pyproteus.config import default_settings, refresh_settings, update_derived_settings
from pyproteus.config.compat import compat_mode
from pyproteus.io.frames import RFWriter
from pyproteus.reconstruction import beamform, compute_das_matrix, das_reconstruction

DEPTHS = np.array([5.0, 6.5, 8.0, 9.5, 11.0]) * 1e-3
UP = 64  # cross-correlation upsampling
DOUBLE = {"DATA_CAST": "double", "DATA_CAST_RF": "double"}


def make_settings(ppw: float, hybrid: bool):
    s = default_settings()
    g = s.Geometry
    g.EmbedVessel = False
    g.Rotation = np.eye(3)
    g.BoundingBox.Center = np.zeros((3, 1))
    g.BoundingBox.Diagonal = np.array([[9e-3], [1e-3], [1e-3]])
    g.startDepth = 3.5e-3
    s.Transducer.NumberOfElements = 8
    s.Transducer.ElementHeight = 1e-3
    s.SimulationParameters.PointsPerWavelength = float(ppw)
    s.SimulationParameters.Solver = "3DC"
    s.SimulationParameters.HybridSimulation = hybrid
    s.Acquisition.NumberOfFrames = float(len(DEPTHS))
    s.Acquisition.PulsingScheme = "Standard"
    s.Acquisition.NumberOfPulses = 1.0
    s.Medium.Inhomogeneity = 0.0
    s.Medium.Save = False
    s.Transducer.ElevationFocus = np.inf
    s.Medium.AttenuationA = 0.0
    s.Medium.BonA = 0.0
    return update_derived_settings(refresh_settings(s))


def lag(x: np.ndarray, ref: np.ndarray, dt: float) -> float:
    """Delay of ``x`` relative to ``ref`` [s]: peak of the upsampled cross-correlation."""
    n = 1 << int(np.ceil(np.log2(2 * x.size)))
    cc = np.fft.irfft(np.fft.rfft(x, n) * np.conj(np.fft.rfft(ref, n)), n * UP)
    k = int(np.argmax(cc))
    return (k - cc.size if k > cc.size // 2 else k) * dt / UP


def peak_depth(img_db: np.ndarray, x: np.ndarray, near: float) -> float:
    """Depth of the image peak within 1 mm of ``near`` (axial line through the peak)."""
    amp = 10 ** (img_db / 20)
    amp = np.where(np.abs(x - near)[:, None] < 1e-3, amp, 0)
    i, j = np.unravel_index(np.argmax(amp), amp.shape)
    a, b, c = amp[i - 1 : i + 2, j]
    return float(x[i] + 0.5 * (a - c) / (a - 2 * b + c) * (x[1] - x[0]))


def fine_das(rf: np.ndarray, S, t: np.ndarray, near: float) -> float:
    """Depth of the axial peak: the library's DAS on a 5 um line instead of lambda/5 pixels."""
    c, Fs = float(S.Medium.SpeedOfSound), float(S.SimulationParameters.SamplingRate)
    n, p = rf.shape[0], float(S.Transducer.Pitch)
    x = near + np.arange(-0.6e-3, 0.6e-3, 5e-6)
    y_el = -p / 2 * (n - 1) + np.arange(n) * p
    M = compute_das_matrix(t, np.zeros(1), x, y_el, c, Fs, np.inf, interpolation="linear",
                           abs_depth_angle=True, face_mask=True)  # fmt: skip
    img = beamform.beamform_frames([rf], np.ones(t.size), M)
    return peak_depth(beamform.log_compress(img.reshape(x.size, 1, 1))[:, :, 0], x, near)


def library_time_axis(rf_file: Path):
    """The time axis ``das_reconstruction`` uses for this file, PROTEUS's axis, and the image."""
    seen = []
    real = beamform.das_time_axis

    def spy(*a, **k):
        seen.append(real(*a, **k))
        seen.append(real(*a))  # without native_source: PROTEUS's correction
        return seen[0]

    beamform.das_time_axis = spy
    try:
        img = das_reconstruction(rf_file, cache=False)
    finally:
        beamform.das_time_axis = real
    return seen[0], seen[1], img


def run_case(root: Path, ppw: float, mode: str, hybrid: bool) -> None:
    S = make_settings(ppw, hybrid)
    S.compat = mode
    root.mkdir(parents=True, exist_ok=True)
    setup = setup_run(S, root, root / "out", check_ground_truth=False)
    S = setup.settings
    prep = prepare_simulation(setup)
    grid, rp, T = prep.grid, dict(prep.run_param), prep.transducer
    dt, c = grid.dt, float(S.Medium.SpeedOfSound)
    nt = _nt(rp["tr"][2], dt)
    kgrid = dataclasses.replace(prep.kgrid, Nt=nt)
    pts = np.column_stack([DEPTHS, 0 * DEPTHS, 0 * DEPTHS])
    sensor, w_mb, mb, _ = define_sensor_MB(grid, {"points": pts, "radii": np.ones((len(pts), 1))})
    if len(mb["points"]) != len(DEPTHS):
        raise RuntimeError("reflectors outside the grid")
    with compat_mode(mode):
        pulse = _with_seq_pulse(prep.transmit, "pulse")
        weights, mask_idx = prep.sensor_weights.T, prep.mask_idx_trans
        src = define_source_transducer(T, pulse, S.Medium, grid, weights, mask_idx)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sd = run_simulation(rp, kgrid, prep.medium, src, sensor)
    p_inc = np.asarray(w_mb @ np.asarray(sd["p"], dtype=float))

    # exact incident field: integration points emitting PressureSignal, t = 0 at sample 1
    ip = np.asarray(T.integration_points)
    points = ip.reshape(-1, 3, order="F")
    s = np.asarray(prep.transmit.PressureSignal, dtype=float).reshape(-1)[:nt]
    s = np.pad(s, (0, nt - s.size))
    w = np.broadcast_to(np.asarray(T.integration_weights, float).ravel(order="F"), len(points))
    hom = {"density": float(S.Medium.Density), "sound_speed": c, "alpha_coeff": 0.0,
           "alpha_power": float(S.Medium.AttenuationB)}  # fmt: skip

    def propagate(source_points, q, to, gridded):
        return run_simulation_homogeneous(
            {**DOUBLE, "gridded": gridded}, {"dt": dt, "Nt": nt}, hom,
            {"points": source_points, "mass_source": q}, {"points": to})  # fmt: skip

    ref = np.asarray(propagate(points, w[:, None] * s[None, :], mb["points"], False)["p"])
    tau_tx = np.array([lag(a, b, dt) for a, b in zip(p_inc, ref, strict=True)])

    sub = np.unravel_index(prep.mask_idx_trans, grid.shape, order="F")
    vox = np.column_stack([grid.x[sub[0]], grid.y[sub[1]], grid.z[sub[2]]])
    ident = sp.identity(len(points), format="csr")

    def reflect(p):  # mass source whose echo is a delayed copy of p (zero-phase integral)
        return cumulative_trapezoid(p, dx=dt, initial=0)[None]

    rf_file = root / f"rf_{mode}_{'hybrid' if hybrid else 'full'}_ppw{ppw:g}.h5"
    rf_file.unlink(missing_ok=True)
    writer = RFWriter(rf_file, settings=S, sequence=("pulse",), num_frames=len(DEPTHS))
    rfs, rfs_ref = [], []
    for i in range(len(DEPTHS)):
        pt = mb["points"][i : i + 1]
        q = reflect(p_inc[i])
        if hybrid:
            got = propagate(pt, q, vox, mode == "matlab")
        else:
            w1 = w_mb[i : i + 1]
            col = np.asarray(w1.indices)
            src_k = update_source(None, q, w1[:, col].T, _find(sensor.mask)[col], grid, prep.medium)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                got = run_simulation(rp, kgrid, prep.medium, src_k, prep.sensor_transducer)
        rf = np.asarray(compute_RF_data(T, got, prep.sensor_weights, grid, DOUBLE)[0])
        exact = propagate(pt, reflect(ref[i]), points, False)
        rfs_ref.append(np.asarray(compute_RF_data(T, exact, ident, grid, DOUBLE)[0]))
        writer.write_frame(i + 1, rf[None], dt)
        rfs.append(rf)

    t, t_proteus, (img, x, _) = library_time_axis(rf_file)
    ttp = beamform.time_to_peak(S.Transmit, S.Transducer, zero_based=True)
    t_ref = np.arange(rfs[0].shape[1]) * dt - ttp
    err, before, tau = [], [], []
    for i in range(len(DEPTHS)):
        d = float(mb["points"][i, 0])
        true = fine_das(rfs_ref[i], S, t_ref, d)
        err.append(fine_das(rfs[i], S, t, d) - true)
        before.append(fine_das(rfs[i], S, t_proteus, d) - true)
        n = range(len(rfs[i]))
        tau.append(np.mean([lag(rfs[i][k], rfs_ref[i][k], dt) for k in n]))
    # what the axis assumes the chain is early by, minus what it is: depth error c/2 times this
    chain = float(np.mean(tau))
    left = {k: (a[0] + ttp + chain) * 1e9 for k, a in (("before", t_proteus), ("after", t))}
    print(
        f"ppw {ppw:g} {mode} {'hybrid' if hybrid else 'full'}: dx {grid.dx * 1e6:.1f} um, "
        f"dt {dt * 1e9:.2f} ns, dx/2c {grid.dx / (2 * c) * 1e9:.2f} ns\n"
        f"  lag to exact: transmit {np.mean(tau_tx) * 1e9:.2f} ns, chain {chain * 1e9:.2f} ns\n"
        f"  time left in the axis: before {left['before']:.2f} ns, after {left['after']:.2f} ns "
        f"(depth {left['before'] * c / 2e3:.1f} -> {left['after'] * c / 2e3:.1f} um)\n"
        f"  image peak depth error: before {np.mean(before) * 1e6:.1f} um, after "
        f"{np.mean(err) * 1e6:.1f} um (+- {np.std(err, ddof=1) * 1e6:.1f} over depths)",
        flush=True,
    )
    peaks = [peak_depth(img[:, :, i], x, d) - d for i, d in enumerate(DEPTHS)]
    print("  lambda/5 image peak minus true depth [um]:", *(f"{v * 1e6:.1f}" for v in peaks))


if __name__ == "__main__":
    out, ppw, mode, path = sys.argv[1:]
    run_case(Path(out), float(ppw), mode, path == "hybrid")
