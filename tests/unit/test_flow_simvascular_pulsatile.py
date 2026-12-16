"""Pulsatile SimVascular flow: svPost multi-step VTU reader and the VMR 0140 validation.

The synthetic tests always run. The ``vmr`` tests need the Vascular Model Repository
case 0140_H_CORO_KD under ``$PYPROTEUS_FLOW_SAMPLES_PATH`` (layout and source in
``tools/m4/pulsatile_validation.py``) and skip without it; numbers and discussion in
``docs/dev/flow-pulsatile-validation.md``.
"""

from __future__ import annotations

import importlib.util
import zlib
from pathlib import Path

import numpy as np
import pytest

meshio = pytest.importorskip("meshio")

from pyproteus.flow import generate_trajectories, load_flow, read_flow_source  # noqa: E402
from pyproteus.flow._vtkxml import LazyVTU  # noqa: E402
from pyproteus.flow.source import is_multistep_vtu  # noqa: E402
from tests.unit.flow_cases import pipe_mesh, poiseuille  # noqa: E402
from tests.unit.test_flow_readers import _surface, _write_vtp  # noqa: E402

R, L, U = 1e-3, 4e-3, 0.01
STEPS = (100, 150, 200, 250)

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "m4" / "pulsatile_validation.py"
_spec = importlib.util.spec_from_file_location("pulsatile_validation", _TOOL)
pv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pv)


# ------------------------------------------------------------------ synthetic files


def _blob(a: np.ndarray, compress: bool) -> bytes:
    raw = np.ascontiguousarray(a).tobytes()
    if not compress:
        return np.array([len(raw)], "<u4").tobytes() + raw
    c = zlib.compress(raw)
    return np.array([1, len(raw), len(raw), len(c)], "<u4").tobytes() + c


def _write_appended_vtu(path, pts, tets, point_arrays, compress):
    """svPost-like ``UnstructuredGrid`` with raw appended (optionally zlib) data."""
    _types = {np.dtype("<f8"): "Float64", np.dtype("<i8"): "Int64", np.dtype("u1"): "UInt8",
              np.dtype("<i4"): "Int32"}  # fmt: skip
    blobs, xml_arrays, off = [], {"pd": [], "pts": [], "cells": []}, 0

    def add(group, name, a):
        nonlocal off
        a = np.asarray(a)
        ncomp = a.shape[1] if a.ndim == 2 else 1
        xml_arrays[group].append(
            f'<DataArray type="{_types[a.dtype]}" Name="{name}" NumberOfComponents="{ncomp}" '
            f'format="appended" offset="{off}"/>'
        )
        b = _blob(a, compress)
        blobs.append(b)
        off += len(b)

    for name, a in point_arrays.items():
        add("pd", name, a)
    add("pts", "Points", np.asarray(pts, "<f8"))
    add("cells", "connectivity", np.asarray(tets, "<i8").ravel())
    add("cells", "offsets", np.arange(1, len(tets) + 1, dtype="<i8") * 4)
    add("cells", "types", np.full(len(tets), 10, "u1"))
    comp = ' compressor="vtkZLibDataCompressor"' if compress else ""
    head = (
        f'<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="0.1" '
        f'byte_order="LittleEndian"{comp}>\n<UnstructuredGrid>\n'
        f'<Piece NumberOfPoints="{len(pts)}" NumberOfCells="{len(tets)}">\n'
        f"<PointData>{''.join(xml_arrays['pd'])}</PointData>\n"
        f"<Points>{''.join(xml_arrays['pts'])}</Points>\n"
        f"<Cells>{''.join(xml_arrays['cells'])}</Cells>\n"
        '</Piece>\n</UnstructuredGrid>\n<AppendedData encoding="raw">\n_'
    )
    path.write_bytes(head.encode() + b"".join(blobs) + b"\n</AppendedData>\n</VTKFile>\n")


def _step_arrays(pts):
    gid = np.arange(len(pts), dtype="<i4") + 1
    arrays = {"GlobalNodeID": gid}
    for n in STEPS:
        arrays[f"pressure_{n:05d}"] = pts[:, 2] * n
        arrays[f"velocity_{n:05d}"] = poiseuille(pts, R, U * n / 100)
        arrays[f"vWSS_{n:05d}"] = np.zeros((len(pts), 3))
    return arrays


def _case(tmp_path, fmt):
    pts, cells = pipe_mesh(R, L, 4, 4, "tetra")
    tets = cells[0][1]
    res = tmp_path / "results"
    res.mkdir()
    f = res / "all_results.vtu"
    arrays = _step_arrays(pts)
    if fmt == "meshio":  # inline base64 binary (zlib), not appended
        meshio.write(f, meshio.Mesh(pts, [("tetra", tets)], point_data=arrays), compression="zlib")
    else:
        _write_appended_vtu(f, pts, tets, arrays, compress=fmt == "zlib")
    surf = tmp_path / "mesh-complete" / "mesh-surfaces"
    surf.mkdir(parents=True)
    for name, blocks in _surface(pts, cells).items():
        fc = blocks[0][1]
        used = np.unique(fc)
        _write_vtp(
            surf / f"{'cap_' if name == 'outlet' else ''}{name}.vtp",
            pts[used],
            [("triangle", np.searchsorted(used, fc))],
            {"GlobalNodeID": used + 1},
        )
    (res / "solver.inp").write_text("Time Step Size: 0.002\n")
    return pts, tets, f


@pytest.mark.parametrize("fmt", ["raw", "zlib", "meshio"])
def test_multistep_vtu_reader(tmp_path, fmt):
    """svPost's one-file series: steps from the array suffixes, lazy per-array decoding."""
    pts, tets, f = _case(tmp_path, fmt)
    assert is_multistep_vtu(f)
    for src in (read_flow_source(f), read_flow_source(f.parent)):  # file or results folder
        np.testing.assert_allclose(src.times, np.array(STEPS) * 0.002)  # solver.inp next to it
        assert src.kind == "series" and src.n_steps == len(STEPS)
        np.testing.assert_array_equal(src.points, pts)
        assert src.cells[0][0] == "tetra"
        np.testing.assert_array_equal(src.cells[0][1], tets)
        assert set(src.patches) == {"inflow", "cap_outlet", "wall"}
        assert src.patch_roles["inflow"] == "inlet" and src.patch_roles["wall"] == "wall"
        f2 = src.fields(2)
        assert set(f2) == {"GlobalNodeID", "pressure", "velocity", "vWSS"}
        np.testing.assert_allclose(f2["velocity"].values, poiseuille(pts, R, U * 2.0))
        np.testing.assert_allclose(f2["pressure"].values, pts[:, 2] * 200)
        src.close()
    src = read_flow_source(f, dt=0.01)
    np.testing.assert_allclose(src.times, np.array(STEPS) * 0.01)
    m = load_flow(src)
    fl = {d["name"]: d["flux"] for d in m.boundary.summary()}
    assert fl["inflow"] < 0 < fl["cap_outlet"]
    np.testing.assert_allclose(fl["cap_outlet"], -fl["inflow"], rtol=1e-9)
    u = m.field.velocity(np.array([[0.0, 0.0, L / 2]]), 1.25)  # between steps 100 and 150
    np.testing.assert_allclose(u[0, 2], U * 1.25, rtol=1e-9)


def test_multistep_vtu_decodes_only_what_is_read(tmp_path, monkeypatch):
    _, _, f = _case(tmp_path, "zlib")
    names: list[str] = []
    orig = LazyVTU.point_array

    def spy(self, name):
        names.append(name)
        return orig(self, name)

    monkeypatch.setattr(LazyVTU, "point_array", spy)
    src = read_flow_source(f)
    names.clear()
    fields = src.fields(3)
    assert names == []  # nothing decoded yet
    fields["velocity"]
    assert names == ["velocity_00250"]
    m = load_flow(src, pressure=False, detect_steps=1)
    assert all(n.startswith("velocity_") for n in names)  # pressure and vWSS never decoded
    assert m.field.loads == 1


def test_single_suffixed_array_is_not_a_series(tmp_path):
    pts, cells = pipe_mesh(R, L, 2, 2, "tetra")
    f = tmp_path / "one.vtu"
    meshio.write(f, meshio.Mesh(pts, cells, point_data={"Velocity_1": poiseuille(pts, R, U)}))
    assert not is_multistep_vtu(f)
    src = read_flow_source(f)
    assert src.kind == "steady" and "Velocity_1" in src.fields(0)


# ------------------------------------------------------------------ VMR 0140_H_CORO_KD


@pytest.fixture(scope="module")
def case():
    c = pv.case_dir()
    if not pv.result_file(c).exists() or not pv.surfaces_dir(c).is_dir():
        pytest.skip("VMR 0140_H_CORO_KD not in PYPROTEUS_FLOW_SAMPLES_PATH")
    return c


@pytest.fixture(scope="module")
def model(case):
    return pv.open_model(case)


def test_vmr_series_loads_lazily(case, model):
    assert model.source_info["n_steps"] == 20
    np.testing.assert_allclose(model.field.times[[0, -1]], [4000 * pv.DT, 4950 * pv.DT])
    assert model.field.period == pytest.approx(pv.PERIOD)
    assert model.field.loads <= 8  # boundary detection only (detect_steps=8)
    assert model.mesh.n_cells == 583400


def test_vmr_boundary_roles(model):
    roles = {d["name"]: d["role"] for d in model.boundary.summary()}
    assert roles["inflow"] == "inlet"
    assert all(r == "outlet" for n, r in roles.items() if n.startswith("cap_"))
    assert all(r == "wall" for n, r in roles.items() if n.startswith("wall_"))
    assert len(roles) == 15


def test_vmr_flux_balance_and_physiology(model):
    """Every stored step conserves mass; the mean inflow is the record's cardiac output."""
    f = pv.flux_summary(model)
    assert f["max_abs_imbalance"] < 0.01
    assert f["max_wall_flux_rel"] < 1e-6
    assert f["mean_inflow_l_min"] == pytest.approx(pv.CARDIAC_OUTPUT, rel=0.02)
    assert f["coronary_split_pct"] == pytest.approx(pv.CORONARY_SPLIT, abs=0.3)
    assert f["min_inflow_ml_s"] > 0  # no reversal at the aortic inlet in this case


@pytest.mark.xfail(strict=True, reason="B-332: closing interval in flat late diastole")
def test_vmr_period_detection(case):
    m = pv.open_model(case, period=None)
    assert m.field.period == pytest.approx(pv.PERIOD)


def test_vmr_step_cap(model):
    h, cap = pv.realized_steps(model, n_frames=4, frame_rate=10.0, rng=5)
    half = 0.5 * float(np.diff(model.field.times).min())
    assert cap == pytest.approx(half)
    assert h.max() <= cap * (1 + 1e-9)
    assert h.max() >= 0.999 * cap  # reached: the cap limits the slow bubble's steps


def test_vmr_linear_vs_cubic(case):
    """20 steps per cycle: the two interpolations part by a few % of the path length
    (median; 3.3 % in the note's 300-bubble run), more for bubbles near branches."""
    r = pv.compare_interpolation(case, 60, 40, 100.0)
    assert r["n_compared"] >= 50
    assert 1e-4 < r["diff_rel_path_median"] < 0.1


def test_vmr_tracking_reentry_walls_pressure(case):
    r = pv.tracking(case, 200, 31, 100.0)
    st = r["bench"]["stats"]
    assert st["failed"] == 0 and st["frozen"] == 0
    assert r["inside_fraction"] == 1.0
    assert r["reentry"]["reentries"] > 0 and r["reentry"]["bubbles_reentered"] > 0
    p = r["pressure"]
    assert p["finite"]
    assert p["field_min_pa"] * (1 - 1e-6) <= p["bubble_min_pa"]
    assert p["bubble_max_pa"] <= p["field_max_pa"] * (1 + 1e-6)
    assert r["bench"]["loads"] <= 40  # one cycle at 100 Hz walks the 20 steps about once


def test_vmr_ground_truth_cfd_time_follows_acquisition(model):
    gt = generate_trajectories(
        model, n_bubbles=20, n_frames=5, frame_rate=50.0, size_distribution=pv.SIZES, rng=1
    )
    t = gt.extra["cfd_time"][0][:, 0]
    np.testing.assert_allclose(np.diff(t), 1 / 50.0, rtol=1e-9)
