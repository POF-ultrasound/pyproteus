"""Analytic pipe flows on generated meshes for the general-flow tests (no files needed)."""

from __future__ import annotations

import numpy as np
from scipy.special import jv

from pyproteus.flow.source import FieldData, FlowSource

#: Kuhn split of a VTK hexahedron around its 0-6 diagonal (conforming on a structured grid)
HEX_TETS = np.array(
    [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]]
)


def pipe_mesh(radius=1e-3, length=4e-3, n=8, nz=8, kind="hexahedron"):
    """Circular pipe along z (z in [0, length]); square grid mapped onto the disk, so the
    boundary nodes lie exactly on r = radius. ``kind``: hexahedron or tetra."""
    s = np.linspace(-1.0, 1.0, n + 1)
    X, Y = np.meshgrid(s, s, indexing="ij")
    u = X * np.sqrt(1 - Y**2 / 2)
    v = Y * np.sqrt(1 - X**2 / 2)
    z = np.linspace(0.0, length, nz + 1)
    pts = np.array(
        [
            [u[i, j] * radius, v[i, j] * radius, zk]
            for zk in z
            for j in range(n + 1)
            for i in range(n + 1)
        ]
    )

    def nid(i, j, k):
        return i + (n + 1) * (j + (n + 1) * k)

    hexes = []
    for k in range(nz):
        for j in range(n):
            for i in range(n):
                hexes.append(
                    [
                        nid(i, j, k),
                        nid(i + 1, j, k),
                        nid(i + 1, j + 1, k),
                        nid(i, j + 1, k),
                        nid(i, j, k + 1),
                        nid(i + 1, j, k + 1),
                        nid(i + 1, j + 1, k + 1),
                        nid(i, j + 1, k + 1),
                    ]
                )
    hexes = np.array(hexes)
    if kind == "hexahedron":
        return pts, [("hexahedron", hexes)]
    return pts, [("tetra", hexes[:, HEX_TETS].reshape(-1, 4))]


def poiseuille(points, radius, umax):
    r2 = (points[:, 0] ** 2 + points[:, 1] ** 2) / radius**2
    u = np.zeros_like(points)
    u[:, 2] = umax * np.clip(1 - r2, 0, None)
    return u


def womersley_axial(r, t, radius, alpha, omega, a0, a1):
    """Axial velocity of pulsatile pipe flow: steady Poiseuille part ``a0 (1 - r²/R²)`` plus
    the Womersley harmonic driven so that its centreline amplitude scale is ``a1``:
    ``Re{a1 [1 - J0(i^{3/2} α r/R) / J0(i^{3/2} α)] e^{iωt}}``."""
    i32 = np.exp(1j * 3 * np.pi / 4)
    prof = 1 - jv(0, i32 * alpha * r / radius) / jv(0, i32 * alpha)
    return a0 * (1 - (r / radius) ** 2) + np.real(a1 * prof * np.exp(1j * omega * t))


def source_from_arrays(points, cells, times, steps, center="point", patches=None, roles=None):
    """In-memory FlowSource; ``steps[k]`` is a dict name -> array."""
    times = np.atleast_1d(np.asarray(times, dtype=float))

    def read(k):
        return {name: FieldData(np.asarray(a), center) for name, a in steps[k].items()}

    return FlowSource(
        np.asarray(points, dtype=float),
        cells,
        times,
        "steady" if times.size == 1 else "series",
        patches=patches,
        patch_roles=roles,
        _read_step=read,
    )
