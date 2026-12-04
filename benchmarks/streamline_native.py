"""B-313: streamline cost on the PROTEUS grid, nearest + cell_crossing vs trilinear + rk4_cfl.

Usage::

    PYTHONPATH=src python benchmarks/streamline_native.py <geometries_dir>/renal_tree \\
        [--bubbles 100 1000] [--frames 100] [--frame-rate 500] [--pulses 1]

Runs :func:`pyproteus.flow.generate_streamlines_from_folder` on the same seed with both
(field, integrator) pairs and prints the wall time; the share of a ``main_RF`` run comes from
``pyproteus estimate`` on the same counts.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from pyproteus.config import default_settings
from pyproteus.flow import GridFlowField, generate_streamlines
from pyproteus.flow.matfile import load_geometry_properties, load_inlet
from pyproteus.flow.vessel import load_vessel_data

PAIRS = (("nearest", "cell_crossing"), ("trilinear", "rk4_cfl"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--bubbles", type=int, nargs="+", default=[100, 1000])
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--frame-rate", type=float, default=500.0)
    ap.add_argument("--pulses", type=int, default=1)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    dist = default_settings().Microbubble.Distribution
    size = (np.ravel(dist.Probabilities), np.ravel(dist.Radii))
    folder = Path(a.folder)
    t0 = time.perf_counter()
    props = load_geometry_properties(folder / "GeometryProperties.mat")
    vessel, grid = load_vessel_data(folder / "vtu.mat", props["vtuProperties"])
    inlet = load_inlet(folder / "inlet.mat")
    fields = {i: GridFlowField(vessel, grid, interpolation=i) for i, _ in PAIRS}
    print(f"geometry load (shared by both): {time.perf_counter() - t0:.2f} s")
    print(f"frames {a.frames} at {a.frame_rate} Hz, pulses {a.pulses}")
    for n in a.bubbles:
        times = {}
        for interp, integ in PAIRS:
            t0 = time.perf_counter()
            generate_streamlines(
                fields[interp], inlet, n_bubbles=n, n_pulses=a.pulses, n_frames=a.frames,
                frame_rate=a.frame_rate, time_between_pulses=1e-4, size_distribution=size,
                integrator=integ, rng=a.seed,
            )  # fmt: skip
            times[integ] = time.perf_counter() - t0
            print(f"  {n:6d} bubbles  {interp:8s} + {integ:13s} {times[integ]:8.2f} s", flush=True)
        print(f"  {n:6d} bubbles  ratio rk4_cfl / cell_crossing = "
              f"{times['rk4_cfl'] / times['cell_crossing']:.2f}")  # fmt: skip


if __name__ == "__main__":
    main()
