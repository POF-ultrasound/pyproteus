"""A generated straight pipe in the PROTEUS geometry-folder format (no Zenodo pipe shipped).

The paper's macroscopic pipe (Part I, Fig. 2c) is not among the files of Zenodo record 10573662
(only ``renal_tree`` and ``mouse_brain``), so the v1 pipe case writes its own folder, read by
MATLAB ``generate_streamlines``/``main_RF`` and pyproteus alike::

    pipe/vtu.mat                 cartesian cells (voxelised cylinder), Poiseuille velocity (v5 .mat)
    pipe/inlet.mat               first slab of cells, density ∝ speed
    pipe/GeometryProperties.mat  as the shipped ones (vtuProperties, options, STL, rotation, ...)
    pipe/pipe.stl                the cylinder surface (binary STL, metres)

The pipe runs along +x of the vessel frame from 0 to ``length``; the cylinder axis is at
``y = z = radius``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io

from pyproteus.flow.synthetic import synthetic_pipe


def write_stl(path: Path, length: float, radius: float, n_seg: int = 96) -> None:
    """Closed cylinder along x (axis at y = z = radius), binary STL."""
    th = np.linspace(0, 2 * np.pi, n_seg, endpoint=False)
    th1 = np.roll(th, -1)
    y0, z0, y1, z1 = (radius + radius * f(t) for t in (th, th1) for f in (np.cos, np.sin))
    tris = []
    for a in range(n_seg):
        p00, p01 = (0, y0[a], z0[a]), (0, y1[a], z1[a])
        p10, p11 = (length, y0[a], z0[a]), (length, y1[a], z1[a])
        tris += [(p00, p10, p11), (p00, p11, p01)]  # side
        c0, c1 = (0, radius, radius), (length, radius, radius)
        tris += [(c0, p01, p00), (c1, p10, p11)]  # caps
    tri = np.asarray(tris, dtype="<f4")  # (n, 3, 3)
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    rec["n"] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    rec["v"] = tri
    with open(path, "wb") as f:
        f.write(b"pyproteus v1 pipe".ljust(80, b" "))
        f.write(np.uint32(len(tri)).tobytes())
        f.write(rec.tobytes())


def write_pipe_geometry(
    root: Path,
    *,
    name: str = "pipe",
    n_along: int = 200,
    n_across: int = 30,
    cell: float = 4e-5,
    v_max: float = 0.1,
    rotation: np.ndarray | None = None,
    embed_vessel: bool = True,
) -> Path:
    """Write ``<root>/<name>/``; returns the folder. Sizes in m (a cell is ``cell`` m)."""
    folder = Path(root) / name
    folder.mkdir(parents=True, exist_ok=True)
    sv = synthetic_pipe(n_along, n_across, cell, v_max)
    n = sv.points.shape[0]
    cells = np.tile(np.arange(1, n + 1, dtype=np.int32)[:, None], (1, 8))  # 1-based, 8 columns
    scipy.io.savemat(
        folder / "vtu.mat",
        {
            "vtuStruct": {
                "points": sv.points,
                "cells": cells,
                "cellTypes": np.full((n, 1), 12, np.uint8),
                "cellData": {"velocity_phy": sv.velocity},
            }
        },
        do_compression=True,
    )
    inl = sv.inlet
    scipy.io.savemat(
        folder / "inlet.mat",
        {
            "inlet": {
                "cellsize": np.array([0.0, cell, cell]),
                "points": inl.points,
                "density": inl.density,
            }
        },
    )
    length, radius = n_along * cell, n_across * cell / 2
    write_stl(folder / f"{name}.stl", length, radius)
    # x <-> y swap: determinant -1 (a mirror); both codes apply the same matrix
    rot = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]]) if rotation is None else rotation
    bb = dict(Xmin=0.0, Xmax=length, Ymin=0.0, Ymax=2 * radius, Zmin=0.0, Zmax=2 * radius)
    scipy.io.savemat(
        folder / "GeometryProperties.mat",
        {
            "BoundingBox": bb,
            "EmbedVessel": int(embed_vessel),
            "Rotation": rot.astype(float),
            "STLfile": f"{name}.stl",
            "STLunit": 1.0,
            "Visualization": {"Image": f"{name}.png", "Fraction": 1.0},
            "vtuProperties": {
                "lengthUnit": 1.0,
                "velocityUnit": 1.0,
                "inletDiameter": 2 * radius,
                "inletNormal": np.array([1, 0, 0], np.uint8),
                "velocityField": "velocity_phy",
            },
            "options": {"MaxStep": 0.5 * cell / v_max},
        },
    )
    return folder
