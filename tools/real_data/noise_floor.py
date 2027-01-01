"""B-320 check: is the bubble-part error the k-Wave run-to-run floor?

Runs pyproteus' transmit-only RF twice on the same settings and ground truth (no MATLAB) and
prints the run-to-run difference relative to the bubble part of the RF of a finished case.

    PYTHONPATH=src:. python tools/real_data/noise_floor.py <work_dir>/<case> [--rerun | --repeat]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kwave_oracle import runners as kt

kt.preload_before_engine()
from tests.oracle.main_rf_case import transmit_only_rf  # noqa: E402

from pyproteus.io.frames import RFFile  # noqa: E402


def main() -> None:
    root = Path(sys.argv[1])
    name = root.name
    kw = dict(binary_path=kt.WRAPPER, binary_env=kt.binary_env(), seed=7)
    gt = root / "gt" / name
    a = transmit_only_rf(root / f"{name}.mat", gt, **kw)
    b = transmit_only_rf(root / f"{name}.mat", gt, **kw)
    frames = list(RFFile(root / "py" / "rf" / "rf.h5"))
    for k in range(len(a)):
        rf = np.asarray(frames[0].rf[k], float)
        bub = np.abs(rf - a[k]).max()
        d = np.abs(a[k] - b[k]).max()
        print(
            f"pulse {k}: transmit run-to-run {d / np.abs(a[k]).max():.2e} x max,"
            f" = {d / bub:.2e} of the bubble part"
        )


def repeat_transmit(root: Path, n: int = 4) -> None:
    """``n`` identical pyproteus transmit-only runs: spread of the k-Wave binary (B-302)."""
    name = root.name
    kw = dict(binary_path=kt.WRAPPER, binary_env=kt.binary_env(), seed=7)
    runs = [transmit_only_rf(root / f"{name}.mat", root / "gt" / name, **kw) for _ in range(n)]
    for k in range(len(runs[0])):
        m = max(np.abs(a[k]).max() for a in runs)
        d = [np.abs(runs[i][k] - runs[j][k]).max() / m for i in range(n) for j in range(i)]
        print(f"pulse {k}: {n} runs, pairwise max difference {max(d):.2e} x max (min {min(d):.2e})")


def rerun_rf(root: Path) -> None:
    """Second full pyproteus ``main_RF`` on the same ground truth: bubble-part difference of two
    identical runs (the binary's own repeatability, B-302), same measure as B-320."""
    import cases

    from real_data import pipeline_case as pc

    name = root.name
    case = cases.with_center(cases.CASES[name])
    gt = root / "gt" / name
    sfile = root / f"{name}.mat"
    first = list(RFFile(root / "py" / "rf" / "rf.h5"))
    second = pc.python_rf(sfile, gt, root / "py2", case, kt, step_control="shared")
    t = transmit_only_rf(
        sfile, gt, **dict(binary_path=kt.WRAPPER, binary_env=kt.binary_env(), seed=case.seed)
    )
    err = []
    for f, g in zip(first, second, strict=True):
        for k in range(len(t)):
            a, b = np.asarray(f.rf[k], float), np.asarray(g.rf[k], float)
            err.append(np.abs(a - b).max() / np.abs(b - t[k]).max())
    print(f"two identical pyproteus runs, bubble-part difference: max {max(err):.2e}")


if __name__ == "__main__":
    flag = sys.argv[2] if len(sys.argv) > 2 else ""
    if flag == "--repeat":
        repeat_transmit(Path(sys.argv[1]))
    else:
        main()
        if flag == "--rerun":
            rerun_rf(Path(sys.argv[1]))
