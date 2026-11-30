"""Readers for the MATLAB data files of a PROTEUS geometry folder (Zenodo 10573662).

``GeometryProperties.mat`` (``vtuProperties``, ``options`` and the rest) and
``inlet.mat`` are MATLAB v5 files (SciPy); ``vtu.mat`` is v7.3 (HDF5, h5py).
"""

from __future__ import annotations

from os import PathLike
from typing import Any

import numpy as np
import scipy.io

from pyproteus.flow.vessel import VesselStruct


def load_geometry_properties(filename: str | PathLike[str]) -> dict[str, Any]:
    """``GeometryProperties.mat`` as nested dicts; use ``["vtuProperties"]`` and ``["options"]``."""
    d = scipy.io.loadmat(filename, simplify_cells=True)
    return {k: v for k, v in d.items() if not k.startswith("__")}


def load_inlet(filename: str | PathLike[str]) -> VesselStruct:
    """``inlet.mat``: inlet cell centres, cell size and sampling density (``inlet`` struct)."""
    inlet = scipy.io.loadmat(filename, simplify_cells=True)["inlet"]
    return VesselStruct(
        points=np.atleast_2d(np.asarray(inlet["points"], dtype=np.float64)),
        cellsize=np.asarray(inlet["cellsize"], dtype=np.float64).ravel(),
        density=np.asarray(inlet["density"], dtype=np.float64).ravel(),
    )


def read_vtu_mat(
    filename: str | PathLike[str], velocity_field: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``vtuStruct`` of a ``vtu.mat``: ``points`` (P×3), first-vertex column of ``cells`` (N×1,
    **1-based**, as in the file) and the cell velocity ``cellData.<velocity_field>`` (N×3).

    The shipped files are v7.3 (HDF5, read with h5py; only the first column of
    ``cells`` is loaded), small test files may be v5.
    """
    try:
        s = scipy.io.loadmat(filename, variable_names=["vtuStruct"], simplify_cells=True)[
            "vtuStruct"
        ]
        return (
            np.asarray(s["points"], dtype=np.float64),
            _first_column(s["cells"]),
            np.asarray(s["cellData"][velocity_field], dtype=np.float64),
        )
    except NotImplementedError:  # MATLAB v7.3
        pass
    import h5py

    with h5py.File(filename, "r") as f:
        s = f["vtuStruct"]
        # HDF5 stores MATLAB arrays transposed (column-major)
        points = np.asarray(s["points"][()], dtype=np.float64).T
        cells = np.asarray(s["cells"][0, :])[:, None]
        velocity = np.asarray(s["cellData"][velocity_field][()], dtype=np.float64).T
    return points, cells, velocity


def _first_column(cells: object) -> np.ndarray:
    """First column of ``cells`` as (N, 1); ``simplify_cells`` squeezes N×1 to 1-D."""
    a = np.asarray(cells)
    return a.reshape(-1, 1) if a.ndim == 1 else a[:, :1]
