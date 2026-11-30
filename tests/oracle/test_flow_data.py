"""The shipped CFD geometries (Zenodo 10573662) through ``pyproteus.flow``.

Needs ``PYPROTEUS_GEOMETRIES_PATH`` (``python -m tools.fetch_geometries [--vtu]``);
tests skip without the files. ``vtu.mat`` is large (renal tree 0.7 GB, 20.6 M cells,
about 3.4 GB RAM while loading).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from pyproteus.flow import get_step_size, get_velocity, get_vtu_indices, load_vessel_data
from pyproteus.flow.matfile import load_geometry_properties, load_inlet
from tests.oracle.helpers import get, put

GEOMETRIES = ["renal_tree", "mouse_brain"]


def _folder(name: str, *files: str) -> Path:
    root = os.environ.get("PYPROTEUS_GEOMETRIES_PATH")
    if not root:
        pytest.skip("PYPROTEUS_GEOMETRIES_PATH not set (python -m tools.fetch_geometries)")
    folder = Path(root) / name
    for f in files:
        if not (folder / f).is_file():
            pytest.skip(f"{name}/{f} not found (python -m tools.fetch_geometries)")
    return folder


@pytest.mark.parametrize("name", GEOMETRIES)
def test_geometry_properties_and_inlet(name: str) -> None:
    folder = _folder(name, "GeometryProperties.mat", "inlet.mat")
    gp = load_geometry_properties(folder / "GeometryProperties.mat")
    vp = gp["vtuProperties"]
    assert {"lengthUnit", "velocityUnit", "velocityField", "inletDiameter", "inletNormal"} <= set(
        vp
    )
    assert gp["options"]["MaxStep"] > 0
    inlet = load_inlet(folder / "inlet.mat")
    assert inlet.points.shape[1] == 3 and inlet.density.shape == (inlet.points.shape[0],)
    assert inlet.cellsize.shape == (3,) and inlet.density.sum() == pytest.approx(1.0)


@pytest.fixture(scope="module", params=GEOMETRIES)
def loaded(request):
    name = request.param
    folder = _folder(name, "GeometryProperties.mat", "inlet.mat", "vtu.mat")
    gp = load_geometry_properties(folder / "GeometryProperties.mat")
    vessel, grid = load_vessel_data(folder / "vtu.mat", gp["vtuProperties"])
    return name, folder, gp, vessel, grid, load_inlet(folder / "inlet.mat")


def test_vessel_data_consistent(loaded) -> None:
    _, _, _, vessel, grid, inlet = loaded
    n = vessel.points.shape[0]
    assert vessel.velocities.shape == (n, 3) and np.linalg.norm(vessel.velocities, axis=1).min() > 0
    # every cell centre maps back to its own entry (sampled), the inlet lies inside the vessel
    s = np.random.default_rng(0).integers(0, n, 20000)
    np.testing.assert_array_equal(get_vtu_indices(vessel.points[s], grid), s)
    assert (get_vtu_indices(inlet.points, grid) >= 0).all()
    assert (get_velocity(inlet.points, grid, vessel.velocities) != 0).any(axis=1).all()


def test_max_step_of_the_geometry_properties(loaded) -> None:
    """``options.MaxStep`` is ``get_step_size(vessel, 0.95, 5)`` (found while porting)."""
    _, _, gp, vessel, _, _ = loaded
    assert get_step_size(vessel, 0.95, 5) == pytest.approx(gp["options"]["MaxStep"], rel=1e-9)


def test_load_vessel_data_matches_matlab(loaded, matlab_engine, oracle, tmp_path) -> None:
    """MATLAB's ``load_vessel_data`` on the real file (minutes, several GB of RAM)."""
    import shutil

    name, folder, gp, vessel, grid, _ = loaded
    if name != "renal_tree":
        pytest.skip("the mouse-brain file (2.8 GB) is only checked for consistency")
    eng = matlab_engine
    for fn in ("load_vessel_data", "get_vtu_indices"):
        shutil.copy(oracle.path / "streamline-module" / "private" / f"{fn}.m", tmp_path)
    eng.addpath(str(tmp_path), nargout=0)
    try:
        eng.workspace["vtuProperties"] = {
            "lengthUnit": float(gp["vtuProperties"]["lengthUnit"]),
            "velocityUnit": float(gp["vtuProperties"]["velocityUnit"]),
            "velocityField": gp["vtuProperties"]["velocityField"],
        }
        eng.eval(
            f"[vtuS, Grid] = load_vessel_data('{folder / 'vtu.mat'}', vtuProperties);", nargout=0
        )
        for n in "XYZ":
            np.testing.assert_allclose(
                getattr(grid, n), np.asarray(eng.eval(f"Grid.{n}")).ravel(), rtol=1e-12
            )
            assert getattr(grid, f"d{n}") == pytest.approx(eng.eval(f"Grid.d{n}"), rel=1e-12)
        r = np.random.default_rng(3)
        lo = np.array([grid.X[0], grid.Y[0], grid.Z[0]])
        hi = np.array([grid.X[-1], grid.Y[-1], grid.Z[-1]])
        h = np.array([grid.dX, grid.dY, grid.dZ])
        inside = (
            vessel.points[r.integers(0, vessel.points.shape[0], 3000)]
            + (r.random((3000, 3)) - 0.5) * h
        )
        q = np.vstack([inside, lo - h + r.random((1000, 3)) * (hi - lo + 2 * h)])
        put(eng, q=q)
        eng.eval("ind = get_vtu_indices(q, Grid);", nargout=0)
        np.testing.assert_array_equal(get_vtu_indices(q, grid) + 1, get(eng, "ind").ravel())
        np.testing.assert_allclose(
            np.asarray(eng.eval("vtuS.velocities(1:1000,:)")), vessel.velocities[:1000], rtol=1e-12
        )
    finally:
        eng.eval("clear vtuS Grid ind q", nargout=0)
        eng.rmpath(str(tmp_path), nargout=0)
