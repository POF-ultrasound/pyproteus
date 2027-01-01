"""Peak memory of the k-Wave C++ binary vs grid size (calibrates ``KWAVE_BYTES_PER_POINT``).

    PYTHONPATH=src python tools/perf/measure_kwave_memory.py [binary]

Runs each grid in a fresh subprocess; the binary's peak RSS is the child's ``ru_maxrss``
(bytes on macOS, KB on Linux). Prints bytes per grid point including the PML.
"""

# ruff: noqa: E501

from __future__ import annotations

import json
import os
import subprocess
import sys

CODE = r"""
import json, resource, sys, ssl, xml.parsers.expat
import numpy as np
from pyproteus.backends.kwave import KGrid, kspace_first_order
n, nt = int(sys.argv[1]), 20
shape = (n, n, n)
pml = 10
medium = {"sound_speed": np.full(shape, 1540.0), "density": np.full(shape, 1000.0),
          "BonA": np.full(shape, 6.0), "alpha_coeff": np.full(shape, 0.75), "alpha_power": 1.5}
mask = np.zeros(shape, bool); mask[n // 2, n // 2, n // 2] = True
src = {"p_mask": mask.astype(float), "p": np.sin(0.3 * np.arange(nt))[None, :]}
kspace_first_order(KGrid(shape, (1e-4,) * 3, 4e-8, nt), medium, src, {"mask": mask, "record": ("p",)},
                   pml_size=(pml,) * 3, backend="cpp", binary=sys.argv[2] if len(sys.argv) > 2 else None)
ru = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
print(json.dumps({"n": n, "full_points": (n + 2 * pml) ** 3,
                  "peak_bytes": ru * (1 if sys.platform == "darwin" else 1024)}))
"""


def main() -> None:
    binary = (
        sys.argv[1] if len(sys.argv) > 1 else "tools/kwave_binaries/bin/macos/kspaceFirstOrder-OMP"
    )
    rows = []
    # the macOS wrapper starts a Python to find the binary: that child would set the baseline
    env = dict(os.environ)
    env.setdefault(
        "KWAVE_BINARY",
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import kwave; print(kwave.BINARY_PATH / 'kspaceFirstOrder-OMP')",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip(),
    )
    for n in (64, 96, 128, 160):
        out = subprocess.run(
            [sys.executable, "-c", CODE, str(n), binary],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        ).stdout
        rows.append(json.loads(out.strip().splitlines()[-1]))
    for r in rows:
        print(
            f"n={r['n']:4d} points={r['full_points']:>10,} peak={r['peak_bytes'] / 2**20:8.1f} MB"
            f"  {r['peak_bytes'] / r['full_points']:6.1f} B/point"
        )
    a, b = rows[-2], rows[-1]
    slope = (b["peak_bytes"] - a["peak_bytes"]) / (b["full_points"] - a["full_points"])
    print(f"slope between the two largest: {slope:.1f} B/point")


if __name__ == "__main__":
    main()
