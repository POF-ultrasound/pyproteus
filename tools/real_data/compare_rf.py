"""Compare two RF outputs (``rf.h5``, a run folder, or a MATLAB ``Frame_*.mat`` folder).

    python tools/real_data/compare_rf.py A B [--limit 1e-5]

Per frame and pulse ``max|A-B| / max|A|``; prints the worst and exits 1 above ``--limit``
(default 1e-5: CPU vs GPU, k-Wave class; use 1e-3 against MATLAB, D-24).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def load(path: Path) -> list[list[np.ndarray]]:
    from pyproteus.io.frames import RFFile, read_matlab_rf_frame

    path = Path(path)
    if path.is_dir() and not (path / "rf.h5").is_file():
        frames = [read_matlab_rf_frame(f) for f in sorted(path.glob("Frame_*.mat"))]
    else:
        frames = list(RFFile(path / "rf.h5" if path.is_dir() else path))
    return [[np.asarray(p, float) for p in f.rf] for f in frames]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--limit", type=float, default=1e-5)
    a = ap.parse_args()
    fa, fb = load(a.a), load(a.b)
    assert len(fa) == len(fb), f"{len(fa)} frames vs {len(fb)}"
    err = np.array(
        [[np.abs(x - y).max() / np.abs(x).max() for x, y in zip(f, g, strict=True)]
         for f, g in zip(fa, fb, strict=True)]
    )  # fmt: skip
    print(f"{err.shape[0]} frames x {err.shape[1]} pulses: max |A-B|/max|A| = {err.max():.2e}")
    print(err)
    ok = err.max() <= a.limit
    print("PASS" if ok else f"FAIL (limit {a.limit:g})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
