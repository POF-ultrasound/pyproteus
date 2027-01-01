"""Streamline study on a real PROTEUS geometry: parity with MATLAB and integrator comparison.

Usage (needs the geometry folder from ``tools/fetch_geometries.py --vtu`` and MATLAB)::

    PYTHONPATH=src:. python tools/validation/streamline_study.py <geometries_dir> [renal_tree] \\
        [--bubbles 30] [--frames 40] [--compare 200] [--no-matlab]

1. Parity: MATLAB ``generate_streamlines`` and ``generate_streamlines(integrator="ode23")``
   with the same ``rng(seed)``: per bubble the first time the positions differ by more than
   ``--tol`` cells, plus the position/velocity distributions.
2. Integrators: ``ode23`` (PROTEUS options), ``ode23_batch``, ``cell_crossing`` and ``rk4_cfl`` on
   the nearest-voxel / trilinear field from identical start points: accuracy against the exact
   nearest-voxel trajectory (``cell_crossing``), wall time per bubble.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import os
import ssl  # noqa: F401  (before matlab.engine, B-1)
import tempfile
import time
import xml.parsers.expat  # noqa: F401  (B-11)
from pathlib import Path

import numpy as np

from pyproteus.config import load_frame
from pyproteus.flow import (
    GridFlowField,
    draw_start_position,
    generate_streamlines,
    get_step_size,
    integrate_field,
)
from pyproteus.flow.matfile import load_geometry_properties, load_inlet
from pyproteus.flow.streamlines import acquisition_times
from pyproteus.flow.vessel import load_vessel_data
from pyproteus.numerics import MatlabRNG

ORACLE = Path(
    os.environ.get("PYPROTEUS_ORACLE", Path(__file__).resolve().parents[2].parent / "PROTEUS")
).expanduser()
P = np.array([0.2, 0.5, 0.3])
R = np.array([1.0e-6, 2.0e-6, 3.0e-6])


def matlab_run(geom_root: Path, name: str, n: int, acq: dict, seed: int, out: Path):
    import matlab.engine

    eng = matlab.engine.start_matlab("-nodesktop -nosplash")
    eng.addpath(str(ORACLE / "streamline-module"), nargout=0)
    eng.addpath(str(Path(__file__).resolve().parents[2] / "tests" / "oracle" / "shims"), nargout=0)
    p = ", ".join(repr(float(x)) for x in P)
    r = ", ".join(repr(float(x)) for x in R)
    t0 = time.perf_counter()
    eng.eval(
        f"""
        Geometry.Folder = '{name}'; PATHS.GeometriesPath = '{geom_root}';
        PATHS.GroundTruthPath = '{out}';
        Acquisition.FrameRate = {acq["frame_rate"]!r}; Acquisition.NumberOfFrames = {acq["n_frames"]};
        Acquisition.NumberOfPulses = {acq["n_pulses"]};
        Acquisition.TimeBetweenPulses = {acq["time_between_pulses"]!r};
        Microbubble.Number = {n};
        Microbubble.Distribution.Probabilities = [{p}]; Microbubble.Distribution.Radii = [{r}];
        rng({seed},'twister');
        generate_streamlines(Geometry, Microbubble, Acquisition, PATHS, 'gt', false);
        """,
        nargout=0,
    )
    dt = time.perf_counter() - t0
    eng.quit()
    nf, npulse = acq["n_frames"], acq["n_pulses"]
    pos, vel, sn = [], [], []
    for m in range(1, nf + 1):
        tr = load_frame(out / "gt", m, nf)
        pos.append([tr[f"Pulse{k}"]["Points"] for k in range(1, npulse + 1)])
        vel.append([tr[f"Pulse{k}"]["Velocity"] for k in range(1, npulse + 1)])
        sn.append([np.ravel(tr[f"Pulse{k}"]["StreamNumber"]) for k in range(1, npulse + 1)])
    return [np.swapaxes(np.asarray(a), 0, 1) for a in (pos, vel, sn)], dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("geometries")
    ap.add_argument("name", nargs="?", default="renal_tree")
    ap.add_argument("--bubbles", type=int, default=30)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--rate", type=float, default=250.0)
    ap.add_argument("--compare", type=int, default=200)
    ap.add_argument("--tol", type=float, default=0.05, help="cells")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--no-matlab", action="store_true")
    a = ap.parse_args()

    root = Path(a.geometries)
    folder = root / a.name
    props = load_geometry_properties(folder / "GeometryProperties.mat")
    t0 = time.perf_counter()
    vessel, grid = load_vessel_data(folder / "vtu.mat", props["vtuProperties"])
    print(f"load_vessel_data {time.perf_counter() - t0:.1f} s, {vessel.points.shape[0]} cells")
    inlet = load_inlet(folder / "inlet.mat")
    options = {k: v for k, v in props["options"].items() if k in ("MaxStep", "RelTol", "AbsTol")}
    h = float(grid.dX)
    acq = dict(n_pulses=2, n_frames=a.frames, frame_rate=a.rate, time_between_pulses=1e-3)
    field = GridFlowField(vessel, grid)

    if not a.no_matlab:
        out = Path(tempfile.mkdtemp())
        (mpos, mvel, msn), tm = matlab_run(root, a.name, a.bubbles, acq, a.seed, out)
        t0 = time.perf_counter()
        gt = generate_streamlines(
            field,
            inlet,
            n_bubbles=a.bubbles,
            size_distribution=(P, R),
            ode_options=options,
            integrator="ode23",
            rng=MatlabRNG(a.seed),
            **acq,
        )
        tp = time.perf_counter() - t0
        print(
            f"generate_streamlines: MATLAB {tm:.1f} s (incl. loading), pyproteus ode23 {tp:.1f} s"
        )
        err = np.linalg.norm(gt.positions - mpos, axis=-1) / h  # cells
        flat = np.moveaxis(err, 2, 0).reshape(a.bubbles, -1, order="F")  # (NB, time order)
        first = np.array([np.flatnonzero(r > a.tol)[0] if (r > a.tol).any() else -1 for r in flat])
        n_clean = int((first < 0).sum())
        print(f"bubbles identical within {a.tol} cell over all times: {n_clean}/{a.bubbles}")
        print("first mismatching time index (-1 = none):", first.tolist())
        print(
            f"max error of identical bubbles: {flat[first < 0].max() if n_clean else np.nan:.3g} cells"
        )
        print(f"stream numbers equal: {(gt.stream_numbers == msn).mean():.3f} of entries")
        for d, nm in enumerate("xyz"):
            x, y = gt.positions[..., d].ravel(), mpos[..., d].ravel()
            print(
                f"  {nm}: mean {x.mean():.4e} vs {y.mean():.4e}, std {x.std():.4e} vs {y.std():.4e}"
            )
        vs, vm = np.linalg.norm(gt.velocities, axis=-1), np.linalg.norm(mvel, axis=-1)
        print(
            f"  |v|: mean {vs.mean():.4e} vs {vm.mean():.4e}, std {vs.std():.4e} vs {vm.std():.4e}"
        )

    # ---- integrator comparison from identical start points
    n = a.compare
    t_acq = acquisition_times(
        **{k: acq[k] for k in ("n_pulses", "n_frames")}, frame_rate=a.rate, time_between_pulses=1e-3
    ).reshape(-1, order="F")
    y0 = draw_start_position(n, vessel, np.random.default_rng(1))
    max_step = get_step_size(vessel, 0.95, 5.0)
    runs = {}
    cases = {
        "cell_crossing": dict(integrator="cell_crossing"),
        "ode23 (PROTEUS)": dict(integrator="ode23", max_step=max_step),
        "ode23_batch": dict(integrator="ode23_batch", max_step=max_step),
        "ode23 tight": dict(
            integrator="ode23", max_step=max_step, ode_options={"RelTol": 1e-6, "AbsTol": 1e-9}
        ),
    }
    for name, kw in cases.items():
        t0 = time.perf_counter()
        runs[name] = integrate_field(field, y0, t_acq, **kw)
        print(f"{name:18s} {time.perf_counter() - t0:8.2f} s for {n} bubbles")
    tri = GridFlowField(vessel, grid, interpolation="trilinear")
    t0 = time.perf_counter()
    runs["rk4_cfl trilinear"] = integrate_field(
        tri, y0, t_acq, integrator="rk4_cfl", max_step=max_step
    )
    print(f"{'rk4_cfl trilinear':18s} {time.perf_counter() - t0:8.2f} s for {n} bubbles")
    ref = runs["cell_crossing"]
    print(
        "distance to the exact nearest-voxel trajectory (cell_crossing), in cells, over common outputs:"
    )
    for name, res in runs.items():
        if res is ref:
            continue
        d = np.linalg.norm(res.y - ref.y, axis=-1) / h
        d = d[np.isfinite(d)]
        exit_agree = float(np.mean((res.ie >= 0) == (ref.ie >= 0)))
        both = (res.ie >= 0) & (ref.ie >= 0)
        te = np.abs(res.te[both] - ref.te[both])
        print(
            f"  {name:18s} median {np.median(d):.3g}  95% {np.percentile(d, 95):.3g}  max {d.max():.3g}"
            f"  | exit agreement {exit_agree:.3f}, median |dte| {np.median(te) if te.size else np.nan:.2g} s"
        )


if __name__ == "__main__":
    main()
