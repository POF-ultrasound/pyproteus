"""The small case shared by the example notebooks: a straight vessel and tiny settings.

``write_pipe_geometry`` writes what a real case brings from outside pyproteus: a vessel
surface (STL, used to put blood properties into the medium) and a CFD flow solution on a
volume mesh (VTU, used to track the bubbles). ``tiny_settings`` returns settings small
enough for a laptop CPU: 16 elements, 3 points per wavelength, a 1.6 mm x 4 mm x 1.6 mm
box around the vessel. Notebook 01 explains each choice; the others import them from here.

Needs ``meshio`` (``pip install pyproteus[flow]``).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from pyproteus.config import Settings, default_settings, update_derived_settings

__all__ = ["PIPE_LENGTH", "PIPE_RADIUS", "tiny_settings", "write_pipe_geometry"]

PIPE_RADIUS = 0.6e-3  # m
PIPE_LENGTH = 4e-3  # m, along y (lateral: the bubbles cross the image plane x-y)
PIPE_VMAX = 0.03  # m/s, centreline speed (Poiseuille)

#: CI switch (``PYPROTEUS_EXAMPLES_QUICK=1``): a thinner PML (6 instead of 15 points), 8
#: elements, a shallower and narrower box and at most 8 bubbles, so the notebooks run on a small
#: CI runner. Same code paths; the images are poorer, which the CI smoke test does not check.
QUICK = os.environ.get("PYPROTEUS_EXAMPLES_QUICK", "") not in ("", "0")


def _pipe_volume_mesh(radius: float, length: float, n: int = 6, ny: int = 10):
    """Hexahedra filling a circular pipe along y (square grid mapped onto the disk)."""
    s = np.linspace(-1.0, 1.0, n + 1)
    a, b = np.meshgrid(s, s, indexing="ij")
    u = a * np.sqrt(1 - b**2 / 2) * radius
    w = b * np.sqrt(1 - a**2 / 2) * radius
    ys = np.linspace(-length / 2, length / 2, ny + 1)
    pts = np.array([[u[i, j], y, w[i, j]] for y in ys for j in range(n + 1) for i in range(n + 1)])

    def nid(i: int, j: int, k: int) -> int:
        return i + (n + 1) * (j + (n + 1) * k)

    hexes = np.array(
        [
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
            for k in range(ny)
            for j in range(n)
            for i in range(n)
        ]
    )
    return pts, hexes


def _pipe_surface(radius: float, length: float, m: int = 32) -> np.ndarray:
    """Closed triangulated cylinder along y (wall + end caps), ``(n_facets, 3, 3)``."""
    th = np.linspace(0, 2 * np.pi, m + 1)[:-1]

    def ring(y: float) -> np.ndarray:
        return np.stack([radius * np.cos(th), np.full(m, y), radius * np.sin(th)], axis=1)

    lo, hi = ring(-length / 2), ring(length / 2)
    c_lo, c_hi = np.array([0, -length / 2, 0]), np.array([0, length / 2, 0])
    tris = []
    for i in range(m):
        j = (i + 1) % m
        tris += [[lo[i], lo[j], hi[i]], [hi[i], lo[j], hi[j]]]  # wall
        tris += [[c_lo, lo[j], lo[i]], [c_hi, hi[i], hi[j]]]  # caps
    return np.array(tris)


def _write_ascii_stl(path: Path, facets: np.ndarray) -> None:
    lines = ["solid vessel"]
    for t in facets:
        nrm = np.cross(t[1] - t[0], t[2] - t[0])
        nrm = nrm / np.linalg.norm(nrm)
        lines.append(f" facet normal {nrm[0]:e} {nrm[1]:e} {nrm[2]:e}")
        lines.append("  outer loop")
        lines += [f"   vertex {v[0]:e} {v[1]:e} {v[2]:e}" for v in t]
        lines += ["  endloop", " endfacet"]
    lines.append("endsolid vessel")
    path.write_text("\n".join(lines) + "\n")


def write_pipe_geometry(
    geometries: str | Path,
    *,
    radius: float = PIPE_RADIUS,
    length: float = PIPE_LENGTH,
    v_max: float = PIPE_VMAX,
) -> Path:
    """Write ``<geometries>/pipe/pipe.stl`` and ``pipe.vtu``; return the ``pipe`` folder.

    Coordinates are in metres, centred on the pipe (the "vessel frame"); the flow is
    Poiseuille, ``v_y = v_max (1 - r²/R²)``, stored as the point field ``velocity``.
    """
    import meshio

    folder = Path(geometries) / "pipe"
    folder.mkdir(parents=True, exist_ok=True)
    pts, hexes = _pipe_volume_mesh(radius, length)
    vel = np.zeros_like(pts)
    vel[:, 1] = v_max * np.clip(1 - (pts[:, 0] ** 2 + pts[:, 2] ** 2) / radius**2, 0, None)
    meshio.write(
        folder / "pipe.vtu",
        meshio.Mesh(pts, [("hexahedron", hexes)], point_data={"velocity": vel}),
    )
    _write_ascii_stl(folder / "pipe.stl", _pipe_surface(radius, length))
    return folder


def tiny_settings(
    *,
    n_frames: int = 3,
    n_bubbles: int = 20,
    pulsing_scheme: str = "Pulse inversion",
    derived: bool = True,
) -> Settings:
    """Settings of the small pipe case (see notebook 01 for what each line does)."""
    s = default_settings()
    g = s.Geometry
    g.Folder, g.STLfile, g.STLunit = "pipe", "pipe.stl", 1.0
    g.EmbedVessel = True
    g.Rotation = np.eye(3)
    g.BoundingBox.Center = np.zeros((3, 1))
    g.BoundingBox.Diagonal = np.array([[1.6e-3], [PIPE_LENGTH], [1.6e-3]])
    g.startDepth = 3e-3
    s.Transducer.NumberOfElements = 16
    s.Transducer.ElementHeight = 1.5e-3
    s.SimulationParameters.PointsPerWavelength = 3.0
    s.SimulationParameters.Solver = "3DC"
    s.Acquisition.NumberOfFrames = float(n_frames)
    s.Acquisition.FrameRate = 100.0
    n_pulses = {"Standard": 1, "Pulse inversion": 2}.get(pulsing_scheme, 3)
    s.Acquisition.NumberOfPulses = float(n_pulses)
    s.Acquisition.PulsingScheme = pulsing_scheme
    s.Microbubble.Number = float(min(n_bubbles, 8) if QUICK else n_bubbles)
    if QUICK:
        s.SimulationParameters.PMLmin = 6.0
        s.Transducer.NumberOfElements = 8
        g.BoundingBox.Diagonal = np.array([[1.4e-3], [2.4e-3], [1.4e-3]])
        g.startDepth = 2e-3
    return update_derived_settings(s) if derived else s
