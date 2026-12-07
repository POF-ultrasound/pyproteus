#!/usr/bin/env python
"""Time, RAM peak and output of the hybrid bubble stage alone (no k-Wave), on synthetic bubbles.

    python tools/perf/bubble_stage_bench.py SETTINGS.toml N OUT.npy [--threads T] [--profile]
        [--block B]

``N`` bubbles uniform in the domain, radius 2 µm, all sensing the same 200 kPa Gaussian pulse (as
``pyproteus estimate`` calibrates the bubble stage). Saves the transducer pressure to ``OUT.npy``
so that two code versions can be compared bit for bit; prints a JSON line with the time, the RAM
peak of this process and (``--profile``) the top functions by cumulative time.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import resource
import ssl  # noqa: F401  (B-1)
import sys
import time
import xml.parsers.expat  # noqa: F401

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("settings")
    p.add_argument("n", type=int)
    p.add_argument("out")
    p.add_argument("--threads", type=int)
    p.add_argument("--block", type=int)
    p.add_argument("--profile", action="store_true")
    a = p.parse_args()
    if a.threads:
        from pyproteus.jobs.executor import limit_threads

        limit_threads(a.threads)

    from pyproteus.acoustic import _struct
    from pyproteus.acoustic.grid import define_grid
    from pyproteus.acoustic.sensor import define_sensor_MB, define_sensor_transducer
    from pyproteus.acoustic.simulators import hybrid_simulator
    from pyproteus.acoustic.source import preprocess_transmit
    from pyproteus.acoustic.transducer_integration import (
        compute_travel_times,
        get_transducer_integration_delays,
        get_transducer_integration_points,
    )
    from pyproteus.backends.kwave import KGrid
    from pyproteus.config import update_derived_settings
    from pyproteus.config.toml_io import load_settings_toml
    from pyproteus.estimate import _setup

    s = load_settings_toml(a.settings)
    s = update_derived_settings(s) or s
    s.SimulationParameters.Solver = "3DC"
    setup = _setup(s)
    s = setup.settings
    grid = define_grid(s.SimulationParameters, s.Geometry)
    T = get_transducer_integration_delays(
        get_transducer_integration_points(s.Transducer, grid), s.Medium
    )
    rp = compute_travel_times(setup.run_param, s.Geometry, s.Medium, T, s.Transmit)
    rp["PML"] = grid.PML
    if a.block:
        rp["BubbleBlockSize"] = a.block
    nt1 = int(np.floor(rp["tr"][0] / grid.dt)) + 1
    kgrid = KGrid(grid.shape, (grid.dx, grid.dy, grid.dz), grid.dt, nt1)
    transmit = preprocess_transmit(s.Transmit, s.Medium, kgrid)
    c0 = float(s.Medium.SpeedOfSound)
    one = (1, 1, 1)
    medium = {
        "sound_speed": np.full(one, c0),
        "density": np.full(one, float(s.Medium.Density)),
        "BonA": np.full(one, float(s.Medium.BonA)),
        "alpha_coeff": np.full(one, float(s.Medium.AttenuationA)),
        "alpha_power": float(s.Medium.AttenuationB),
    }
    sensor_t, _ = define_sensor_transducer(T, grid)
    mask_idx_trans = np.flatnonzero(np.asarray(sensor_t.mask).reshape(-1, order="F"))
    rng = np.random.default_rng(0)
    lo = np.array([grid.x[0], grid.y[0], grid.z[0]])
    hi = np.array([grid.x[-1], grid.y[-1], grid.z[-1]])
    t = np.arange(nt1) * grid.dt
    f0 = float(_struct.scalar(s.Transmit.CenterFrequency))
    pulse = 2e5 * np.sin(2 * np.pi * f0 * t) * np.exp(-(((t - 3 / f0) * f0 / 1.5) ** 2))
    mb = {
        "points": lo + rng.random((a.n, 3)) * (hi - lo),
        "radii": np.full(a.n, 2e-6),
        "velocities": np.zeros((a.n, 3)),
    }
    _, _, mb, max_dist = define_sensor_MB(grid, mb)
    rp["max_dist"] = max_dist
    sensed = np.tile(pulse.astype(np.float32), (len(mb["points"]), 1))
    import threading

    import psutil

    proc = psutil.Process()
    rss_start = proc.memory_info().rss
    stage_peak = [rss_start]
    done = threading.Event()

    def sample() -> None:  # resident size during the stage (the process peak includes the setup)
        while not done.wait(0.02):
            stage_peak[0] = max(stage_peak[0], proc.memory_info().rss)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    prof = cProfile.Profile() if a.profile else None
    t0 = time.perf_counter()
    if prof:
        prof.enable()
    sd = hybrid_simulator(
        mask_idx_trans, sensed, mb, grid, medium, rp, s.Medium, s.Microbubble, transmit
    )
    if prof:
        prof.disable()
    elapsed = time.perf_counter() - t0
    done.set()
    sampler.join()
    scale = 1 if sys.platform == "darwin" else 1024
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    np.save(a.out, np.asarray(sd["p"]))
    rec = {
        "n": a.n,
        "threads": a.threads,
        "seconds": elapsed,
        "rss_before": rss0 * scale,
        "rss_peak": rss * scale,
        "stage_rss_start": rss_start,
        "stage_rss_peak": stage_peak[0],
        "stage_rss_delta": stage_peak[0] - rss_start,
        "transducer_voxels": int(mask_idx_trans.size),
        "nt3": int(np.asarray(sd["p"]).shape[1]),
        "block": a.block,
    }
    print(json.dumps(rec))
    if prof:
        buf = io.StringIO()
        pstats.Stats(prof, stream=buf).sort_stats("tottime").print_stats(18)
        print(buf.getvalue())


if __name__ == "__main__":
    main()
