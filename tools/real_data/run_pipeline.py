"""Run the pipeline case (geometry → streamlines → RF) in MATLAB and pyproteus; print errors.

Usage: PYTHONPATH=src:. PYPROTEUS_GEOMETRIES_PATH=<dir> \\
       python tools/real_data/run_pipeline.py <work_dir>
       [--no-embed] [--full] [--bubbles N] [--frames N] [--scheme S]
Starts MATLAB (or connects to $PYPROTEUS_MATLAB_SESSION).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kwave_oracle import runners as kt

kt.preload_before_engine()
import matlab.engine  # noqa: E402
import numpy as np  # noqa: E402
from tests.oracle.main_rf_case import (  # noqa: E402
    bubble_errors,
    run_matlab_main_rf,
    run_matlab_transmit_only,
    total_errors,
    transmit_only_rf,
)

from real_data import pipeline_case as pc  # noqa: E402

ORACLE = Path(
    os.environ.get("PYPROTEUS_ORACLE", Path(__file__).resolve().parents[2].parent / "PROTEUS")
).expanduser()
MODS = (
    "GUIfunctions",
    "acoustic-module",
    "microbubble-simulator",
    "streamline-module",
    "delay-and-sum",
    "mesh-voxelisation",
    "time-estimation",
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--bubbles", type=int, default=40)
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--scheme", default="Pulse inversion")
    a = ap.parse_args()
    case = pc.PipelineCase(
        embed_vessel=not a.no_embed,
        hybrid=not a.full,
        n_bubbles=a.bubbles,
        n_frames=a.frames,
        scheme=a.scheme,
    )
    root = a.root
    root.mkdir(parents=True, exist_ok=True)
    session = os.environ.get("PYPROTEUS_MATLAB_SESSION")
    eng = (
        matlab.engine.connect_matlab(session)
        if session
        else matlab.engine.start_matlab("-nodesktop -nosplash")
    )
    eng.addpath(str(ORACLE), nargout=0)
    for m in MODS:
        eng.addpath(eng.genpath(str(ORACLE / m)), nargout=0)
    eng.addpath(str(Path(__file__).resolve().parents[2] / "tests" / "oracle" / "shims"), nargout=0)
    kt.prepare_engine(eng)

    sfile = pc.matlab_settings_file(eng, ORACLE, root, case)
    t = time.time()
    mat_dir = pc.matlab_generate(eng, root, case)
    print(f"MATLAB generate_streamlines {time.time() - t:.1f}s")
    mat = pc.read_matlab_gt(mat_dir, case.n_frames, case.n_seq)
    t = time.time()
    gt = pc.python_generate(sfile, case)
    print(f"pyproteus generate_streamlines {time.time() - t:.1f}s")
    e = pc.ground_truth_errors(gt, mat)
    print(
        "GT position error (voxels) per bubble: max",
        e["err"].max(),
        "n>0.05:",
        (e["err"] > 0.05).sum(),
        "same stream:",
        e["same_stream"].all(),
        "radii equal:",
        e["radii_equal"],
    )

    # MATLAB RF on MATLAB GT, pyproteus RF on pyproteus GT
    lp = pc.local_paths_file(root, ORACLE, kt)
    gtdir = mat_dir
    t = time.time()
    ref = run_matlab_main_rf(eng, sfile, gtdir, root / "results" / case.name, lp, case.seed)
    print(f"MATLAB main_RF {time.time() - t:.1f}s")
    t = time.time()
    py = pc.python_rf(sfile, gt, root / "py", case, kt, step_control="shared")
    print(f"pyproteus main_RF {time.time() - t:.1f}s")
    print(
        "n bubbles in grid per pulse:",
        [[np.asarray(b["radii"]).size for b in f.bubbles] for f in py],
    )
    print("RF total error (frame x pulse):", total_errors(ref, py).ravel())
    t_py = transmit_only_rf(
        sfile, gtdir, binary_path=kt.WRAPPER, binary_env=kt.binary_env(), seed=case.seed
    )
    t_ref = run_matlab_transmit_only(eng, sfile, lp, case.seed)
    print(
        "transmit-only error:",
        max(np.abs(x - y).max() / np.abs(x).max() for x, y in zip(t_ref, t_py, strict=True)),
    )
    print("bubble-part error:", bubble_errors(ref, py, t_py, t_ref).ravel())
    # default tracer (cell_crossing): how far does the RF move?
    gt2 = pc.python_generate(sfile, case, integrator="cell_crossing")
    py2 = pc.python_rf(sfile, gt2, root / "py_cc", case, kt, step_control="shared")
    print(
        "cell_crossing: bubbles in grid",
        [[np.asarray(b["radii"]).size for b in f.bubbles] for f in py2],
    )
    tot, bub = pc.rf_change(py2, py, t_py)
    print(f"cell_crossing vs ode23: total {tot:.2e} of max RF, bubble part {bub:.2e}")


if __name__ == "__main__":
    main()
