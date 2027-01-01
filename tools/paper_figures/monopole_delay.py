# ruff: noqa: E501
"""B-336: arrival time of one mass source, analytic propagation (hybrid) vs k-Wave (full), PPW 8.

KWBIN=<kspaceFirstOrder-OMP> TMPDIR=<dir> python tools/paper_figures/monopole_delay.py <attenuation> <dt divisor>
"""

import os
import sys
from types import SimpleNamespace as NS

import numpy as np

from pyproteus.acoustic.full import update_source
from pyproteus.acoustic.homogeneous import run_simulation_homogeneous
from pyproteus.acoustic.simulation import run_simulation
from pyproteus.backends.kwave import KGrid

a, div = float(sys.argv[1]), int(sys.argv[2])
f0 = 2.5e6
dx = 1540 / f0 / 8
dt = 14.6666667e-9 / div
pml = 12
N = (196, 84, 84)
src = (22, 42, 42)
rec = [(22 + i, 42, 42) for i in (39, 78, 117, 156)]
nt = int(13e-3 / 1540 / dt) + int(1.6e-6 / dt)
t = np.arange(nt) * dt
t0 = 1e-6
wd = os.environ["TMPDIR"] + f"/mono_{a}_{div}"
os.makedirs(wd, exist_ok=True)
mask = np.zeros(N, bool)
for p in rec:
    mask[p] = True
med = {
    "sound_speed": np.full(N, 1540.0),
    "density": np.full(N, 1000.0),
    "alpha_coeff": np.full(N, a),
    "alpha_power": 1.5,
}
ms = (1e-9 * np.sin(2 * np.pi * 2.2e6 * (t - t0)) * np.exp(-(((t - t0) * 2.2e6 / 1.1) ** 2)))[
    None
].astype(np.float32)
s = update_source(
    None,
    ms,
    np.ones((1, 1)),
    [np.ravel_multi_index(src, N, order="F")],
    NS(Nx=N[0], Ny=N[1], Nz=N[2], dx=dx, dy=dx, dz=dx),
    med,
)
rp = {
    "solver": "3DC",
    "PML": NS(X_SIZE=pml, Y_SIZE=pml, Z_SIZE=pml, Alpha=2.0),
    "DATA_CAST": "single",
    "record_movie": False,
    "DATA_PATH": wd,
    "BINARY_PATH": os.environ["KWBIN"],
}
k = np.asarray(
    run_simulation(
        rp, KGrid(N, (dx,) * 3, dt, nt), med, s, {"mask": mask, "record": ("p",)}, num_threads=4
    )["p"],
    float,
)
P = np.array(rec) * dx
h = np.asarray(
    run_simulation_homogeneous(
        {"gridded": False, "DATA_CAST": "single"},
        NS(dt=dt, Nt=nt),
        med,
        {"points": np.array(src)[None] * dx, "mass_source": ms},
        {"points": P},
        reference_frequency=f0,
    )["p"],
    float,
)
o = []
for i in range(4):
    d = P[i, 0] - src[0] * dx
    g = np.abs(t - (d / 1540 + t0)) < 1.3e-6
    x, y = h[i] * g, k[i] * g
    n = 2 * nt
    X, Y = np.fft.rfft(x, n), np.fft.rfft(y, n)
    F = np.fft.rfftfreq(n, dt)
    r = []
    for f in (1.9e6, 2.2e6, 2.5e6):
        j = abs(F - f).argmin()
        r.append(-np.angle(X[j] * Y[j].conj()) / (2 * np.pi * F[j]) * 1e9)
    o.append(f"{d * 1e3:.1f}mm " + "/".join(f"{q:.1f}" for q in r))
print(f"a={a} dt={dt * 1e9:.1f}ns hybrid late [ns] at 1.9/2.2/2.5 MHz: " + " | ".join(o))
