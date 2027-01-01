#!/usr/bin/env python
"""Native mode on a GPU: direct receive (D-45) and compiled solver (D-47) together.

    python tools/perf/native_gpu_check.py case OUT [--bubbles N --frames N --depth M --ppw P]
    python tools/perf/native_gpu_check.py variants OUT [--frames N]
    python tools/perf/native_gpu_check.py compare OUT_A/rf.h5 OUT_B/rf.h5

``case`` writes ``OUT/case.toml`` and ``OUT/gt.h5`` (P4-1, random bubbles). ``variants`` runs k-Wave
once, then the frames with every receive and solver, on the GPU and on the CPU, from that same
recording: differences come from the bubble stage alone. ``compare``: two RF files. Each prints
PASS or FAIL against the limits below and exits 1 on a FAIL. Results: ``OUT/variants.json``.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import ssl  # noqa: F401  (B-1)
import sys
import time
import warnings
import xml.parsers.expat  # noqa: F401
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
#: (variant, reference, largest rms difference relative to the bubble echo)
LIMITS = [
    ("direct+numba gpu", "direct+numba cpu", 1e-5),
    ("direct+numba gpu", "direct+numpy gpu", 5e-3),
    ("direct+numba gpu", "voxel+numba gpu", 6e-2),
]
TOL_RUNS = 1e-5  # two runs: the k-Wave binary does not repeat exactly (B-271)


def verdict(name: str, value: float, limit: float) -> bool:
    ok = bool(value <= limit)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {value:.2e} (limit {limit:g})", flush=True)
    return ok


def cmd_case(a: argparse.Namespace) -> bool:
    from pyproteus.config import save_settings_toml, update_derived_settings
    from pyproteus.config.toml_io import load_settings_toml
    from pyproteus.io.groundtruth import GroundTruth, write_ground_truth

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s = load_settings_toml(HERE / "p41_random_100.toml")
    s.compat = "native"
    s.Microbubble.Number = float(a.bubbles)
    s.Acquisition.NumberOfFrames = float(a.frames)
    s.Geometry.Domain.Xmax = a.depth
    s.SimulationParameters.PointsPerWavelength = a.ppw
    s.SimulationParameters.Solver = a.solver
    s = update_derived_settings(s) or s
    save_settings_toml(s, out / "case.toml")
    g = s.Geometry
    lo = np.array([0.008, -0.02, -0.003])
    hi = np.array([a.depth - 0.005, 0.02, 0.003])
    rng = np.random.default_rng(0)
    pos = lo + (hi - lo) * rng.random((1, a.frames, a.bubbles, 3))
    pos = (pos - np.asarray(g.Center, float).ravel()) @ np.asarray(g.Rotation, float)
    pos = pos + np.asarray(g.BoundingBox.Center, float).ravel()
    radii = np.asarray(s.Microbubble.Distribution.Radii, float).ravel()
    prob = np.asarray(s.Microbubble.Distribution.Probabilities, float).ravel()
    fr = float(s.Acquisition.FrameRate)
    gt = GroundTruth(
        positions=pos,
        velocities=np.zeros_like(pos),
        radii=rng.choice(radii, size=(1, a.frames, a.bubbles), p=prob / prob.sum()),
        stream_numbers=np.zeros((1, a.frames, a.bubbles)),
        acquisition_times=(np.arange(a.frames) / fr)[None, :],
        frame_rate=fr,
        time_between_pulses=float(s.Acquisition.TimeBetweenPulses),
        size_distribution=(prob, radii),
    )
    write_ground_truth(out / "gt.h5", gt)
    return True


def cmd_variants(a: argparse.Namespace) -> bool:
    from pyproteus.acoustic import main as M
    from pyproteus.acoustic import simulators as S
    from pyproteus.acoustic.rf import recorded_element_pressure
    from pyproteus.acoustic.setup import setup_run
    from pyproteus.config.toml_io import load_settings_toml

    out = Path(a.out).resolve()
    s = load_settings_toml(out / "case.toml")
    gpu = str(s.SimulationParameters.Solver) == "3DG"
    s.SimulationParameters.DirectReceive = False  # keeps the transducer voxels for both receives
    work = out / "variants_work"
    work.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    setup = setup_run(s, out / "gt.h5", work, binary_path=a.binary_path)
    frames = list(setup.frames())[: a.frames]
    base = M.prepare_rf_run(setup, frames, verbose=False, recording_dir=work / "recording")
    res: dict = {"kwave_and_setup_s": time.perf_counter() - t0, "nt": int(base.kgrid.Nt)}
    res["grid"] = [int(base.prep.grid.Nx), int(base.prep.grid.Ny), int(base.prep.grid.Nz)]
    print(f"k-Wave and setup: {res['kwave_and_setup_s']:.0f} s, grid {res['grid']}", flush=True)
    tissue = [
        recorded_element_pressure(
            base.prep.transducer, f, base.prep.sensor_weights, base.prep.grid, base.run_param
        )
        for f in base.first
    ]

    spent = {"mass_source": 0.0}
    real = S.compute_bubble_mass_source

    def timed(*args, **kw):
        t = time.perf_counter()
        try:
            return real(*args, **kw)
        finally:
            spent["mass_source"] += time.perf_counter() - t

    S.compute_bubble_mass_source = timed
    rf: dict[str, list[np.ndarray]] = {}
    combos = [(True, "numba"), (True, "numpy"), (False, "numba")]
    places = ["gpu", "cpu"] if gpu else ["cpu"]
    todo = [(d, e, p) for p in places for d, e in combos if p == places[0] or (d, e) == combos[0]]
    for direct, engine, place in todo:
        name = f"{'direct' if direct else 'voxel'}+{engine} {place}"
        rp = {**copy.copy(base.run_param), "BubbleSolver": engine}
        if place == "cpu":
            rp.update(DATA_CAST="single", DATA_CAST_RF="single")
        run = dataclasses.replace(base, run_param=rp, tissue=tissue if direct else None)
        pool = None
        if place == "gpu":
            import cupy

            pool = cupy.get_default_memory_pool()
            pool.free_all_blocks()
        if engine == "numba":
            M.simulate_frame(run, frames[0])  # compile and warm up, not timed
        times, ode, rf[name] = [], [], []
        for frame in frames:
            spent["mass_source"] = 0.0
            t = time.perf_counter()
            data, _ = M.simulate_frame(run, frame)
            times.append(time.perf_counter() - t)
            ode.append(spent["mass_source"])
            rf[name].append(np.stack(data).astype(float))
        res[name] = {
            "frame_s": times,
            "mass_source_s": ode,
            "gpu_pool_gb": None if pool is None else pool.total_bytes() / 2**30,
        }
        print(
            f"{name}: {np.mean(times):.2f} s per frame, of which bubbles {np.mean(ode):.2f} s",
            flush=True,
        )

    def silent(transducer, *args, nt, **kw):
        return np.zeros((len(transducer.integration_points), nt))

    M.hybrid_element_pressure, keep = silent, M.hybrid_element_pressure
    try:
        quiet = [
            np.stack(M.simulate_frame(dataclasses.replace(base, tissue=tissue), f)[0])
            for f in frames
        ]
    finally:
        M.hybrid_element_pressure = keep
    ok = True
    res["rms"] = {}
    for x, y, limit in LIMITS:
        if x not in rf or y not in rf:
            x, y = x.replace("gpu", "cpu"), y.replace("gpu", "cpu")
            if x == y or x not in rf or y not in rf:
                continue
        err = max(
            float(np.linalg.norm(p - q) / np.linalg.norm(q - z))
            for p, q, z in zip(rf[x], rf[y], quiet, strict=True)
        )
        res["rms"][f"{x} vs {y}"] = err
        ok &= verdict(f"{x} vs {y}", err, limit)
    (out / "variants.json").write_text(json.dumps(res, indent=1))
    return ok


def cmd_compare(a: argparse.Namespace) -> bool:
    from pyproteus.io.frames import open_rf

    worst = n = 0
    for f, g in zip(open_rf(a.a), open_rf(a.b), strict=True):
        for x, y in zip(f.rf, g.rf, strict=True):
            worst = max(worst, float(np.abs(x - y).max() / np.abs(x).max()))
            n += 1
    return verdict(f"{n} RF arrays, largest difference relative to the maximum", worst, TOL_RUNS)


def main() -> int:
    warnings.simplefilter("default", ResourceWarning)  # out-of-memory fallbacks are shown
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("case")
    c.add_argument("out")
    c.add_argument("--bubbles", type=int, default=1000)
    c.add_argument("--frames", type=int, default=12)
    c.add_argument("--depth", type=float, default=0.06, help="[m]")
    c.add_argument("--ppw", type=float, default=6.0)
    c.add_argument("--solver", default="3DG")
    v = sub.add_parser("variants")
    v.add_argument("out")
    v.add_argument("--frames", type=int, default=2)
    v.add_argument("--binary-path", help="k-Wave binary or wrapper (default: as pyproteus run)")
    k = sub.add_parser("compare")
    k.add_argument("a")
    k.add_argument("b")
    a = p.parse_args()
    return (
        0 if {"case": cmd_case, "variants": cmd_variants, "compare": cmd_compare}[a.cmd](a) else 1
    )


if __name__ == "__main__":
    sys.exit(main())
