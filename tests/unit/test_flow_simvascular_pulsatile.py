"""Pulsatile SimVascular flow: svPost multi-step VTU reader and the VMR 0140 validation.

The synthetic tests always run. The ``vmr`` tests need the Vascular Model Repository
case 0140_H_CORO_KD under ``$PYPROTEUS_FLOW_SAMPLES_PATH`` (layout and source in
``tools/validation/pulsatile_validation.py``) and skip without it; numbers and discussion in
``docs/dev/flow-pulsatile-validation.md``.
"""

from __future__ import annotations

import base64
import importlib.util
import lzma
import warnings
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

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "validation" / "pulsatile_validation.py"
_spec = importlib.util.spec_from_file_location("pulsatile_validation", _TOOL)
pv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pv)


# ------------------------------------------------------------------ synthetic files

_VTK_NAMES = {("f", 8): "Float64", ("i", 8): "Int64", ("u", 1): "UInt8", ("i", 4): "Int32"}
#: (name, writer options); "meshio" = meshio's inline base64 zlib (not appended)
FORMATS = {
    "raw": {},
    "zlib": {"comp": "zlib"},
    "zlib-3-blocks": {"comp": "zlib", "nblocks": 3},
    "lzma-base64-uint64-bigendian": {"comp": "lzma", "b64": True, "header": "UInt64",
                                     "endian": ">"},
    "base64-raw": {"b64": True},
    "meshio": None,
}  # fmt: skip


def _encode(a, *, endian="<", header="UInt32", comp=None, nblocks=1, b64=False):
    """One appended DataArray as VTK writes it (header, optional compressed blocks)."""
    a = np.ascontiguousarray(a)
    raw = a.astype(a.dtype.newbyteorder(endian)).tobytes()
    hdt = np.dtype(endian + ("u4" if header == "UInt32" else "u8"))
    if comp is None:
        out = np.array([len(raw)], hdt).tobytes() + raw
        return base64.b64encode(out) if b64 else out
    pack = zlib.compress if comp == "zlib" else lzma.compress
    bs = max(1, -(-len(raw) // nblocks))
    parts = [raw[i : i + bs] for i in range(0, len(raw), bs)]
    cs = [pack(x) for x in parts]
    head = np.array([len(parts), bs, len(parts[-1]), *map(len, cs)], hdt).tobytes()
    body = b"".join(cs)
    return base64.b64encode(head) + base64.b64encode(body) if b64 else head + body


def _write_appended_vtu(path, pts, runs, point_arrays, cell_arrays, **opt):
    """svPost-like ``UnstructuredGrid``, appended data; ``runs`` = [(VTK type, conn)]."""
    blobs, xml, off = [], {"pd": [], "cd": [], "pts": [], "cells": []}, 0

    def add(group, name, a):
        nonlocal off
        a = np.asarray(a)
        ncomp = a.shape[1] if a.ndim == 2 else 1
        typ = _VTK_NAMES[(a.dtype.kind, a.dtype.itemsize)]
        xml[group].append(
            f'<DataArray type="{typ}" Name="{name}" NumberOfComponents="{ncomp}" '
            f'format="appended" offset="{off}"/>'
        )
        blob = _encode(a, **opt)
        blobs.append(blob)
        off += len(blob)

    for name, a in point_arrays.items():
        add("pd", name, a)
    for name, a in cell_arrays.items():
        add("cd", name, a)
    conn = np.concatenate([c.ravel() for _, c in runs]).astype(np.int64)
    sizes = np.concatenate([np.full(len(c), c.shape[1]) for _, c in runs])
    types = np.concatenate([np.full(len(c), t) for t, c in runs]).astype(np.uint8)
    add("pts", "Points", np.asarray(pts, float))
    add("cells", "connectivity", conn)
    add("cells", "offsets", np.cumsum(sizes).astype(np.int64))
    add("cells", "types", types)
    comp = {None: "", "zlib": "vtkZLibDataCompressor", "lzma": "vtkLZMADataCompressor"}[
        opt.get("comp")
    ]
    bo = "BigEndian" if opt.get("endian") == ">" else "LittleEndian"
    enc = "base64" if opt.get("b64") else "raw"
    head = (
        f'<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="1.0" '
        f'byte_order="{bo}" header_type="{opt.get("header", "UInt32")}"'
        + (f' compressor="{comp}"' if comp else "")
        + ">\n<UnstructuredGrid>\n"
        f'<Piece NumberOfPoints="{len(pts)}" NumberOfCells="{len(types)}">\n'
        f"<PointData>{''.join(xml['pd'])}</PointData>\n"
        f"<CellData>{''.join(xml['cd'])}</CellData>\n"
        f"<Points>{''.join(xml['pts'])}</Points>\n"
        f"<Cells>{''.join(xml['cells'])}</Cells>\n"
        f'</Piece>\n</UnstructuredGrid>\n<AppendedData encoding="{enc}">\n_'
    )
    path.write_bytes(head.encode() + b"".join(blobs) + b"\n</AppendedData>\n</VTKFile>\n")


def _case(tmp_path, fmt):
    """Pipe with a permuted node order (``GlobalNodeID`` = original id + 1), four steps,
    wall triangles between two tet runs and a per-cell step array."""
    pts0, cells = pipe_mesh(R, L, 4, 4, "tetra")
    perm = np.random.default_rng(2).permutation(len(pts0))
    inv = np.argsort(perm, kind="stable")
    pts = pts0[perm]  # file node i is original node perm[i]
    tets = inv[cells[0][1]]
    wall = inv[_surface(pts0, cells)["wall"][0][1]]
    point_arrays = {"GlobalNodeID": (perm + 1).astype(np.int32)}
    for n in STEPS:
        point_arrays[f"pressure_{n:05d}"] = pts[:, 2] * n
        point_arrays[f"velocity_{n:05d}"] = poiseuille(pts, R, U * n / 100)
        point_arrays[f"vWSS_{n:05d}"] = np.zeros((len(pts), 3))
    res = tmp_path / "results"
    res.mkdir()
    f = res / "all_results.vtu"
    h = len(tets) // 2
    if fmt == "meshio":  # inline base64 binary (zlib), not appended; tets only
        meshio.write(
            f, meshio.Mesh(pts, [("tetra", tets)], point_data=point_arrays), compression="zlib"
        )
        flags = None
    else:
        runs = [(10, tets[:h]), (5, wall), (10, tets[h:])]
        n_cells = len(tets) + len(wall)
        cell_arrays = {f"flag_{n:05d}": np.arange(n_cells, dtype=float) * n for n in STEPS}
        _write_appended_vtu(f, pts, runs, point_arrays, cell_arrays, **FORMATS[fmt])
        ids = np.r_[np.arange(h), np.arange(h + len(wall), n_cells)]
        flags = ids.astype(float)  # volume cells of the file, in file order
    surf = tmp_path / "mesh-complete" / "mesh-surfaces"
    surf.mkdir(parents=True)
    for name, blocks in _surface(pts0, cells).items():
        fc = blocks[0][1]
        used = np.unique(fc)
        _write_vtp(
            surf / f"{'cap_' if name == 'outlet' else ''}{name}.vtp",
            pts0[used],
            [("triangle", np.searchsorted(used, fc))],
            {"GlobalNodeID": used + 1},
        )
    (res / "solver.inp").write_text("Time Step Size: 0.002\n")
    return pts, tets, flags, f


@pytest.mark.parametrize("fmt", list(FORMATS))
def test_multistep_vtu_reader(tmp_path, fmt):
    """svPost's one-file series: steps from the array suffixes, lazy per-array decoding."""
    pts, tets, flags, f = _case(tmp_path, fmt)
    assert is_multistep_vtu(f)
    for path in (f, f.parent):  # the file or its results folder
        with read_flow_source(path) as src:
            np.testing.assert_allclose(src.times, np.array(STEPS) * 0.002)  # solver.inp
            assert src.kind == "series" and src.n_steps == len(STEPS)
            np.testing.assert_array_equal(src.points, pts)
            assert [t for t, _ in src.cells] == ["tetra"] * len(src.cells)
            np.testing.assert_array_equal(np.concatenate([c for _, c in src.cells]), tets)
            assert set(src.patches) == {"inflow", "cap_outlet", "wall"}
            assert src.patch_roles["inflow"] == "inlet" and src.patch_roles["wall"] == "wall"
            f2 = src.fields(2)
            expect = {"GlobalNodeID", "pressure", "velocity", "vWSS"}
            assert set(f2) == (expect if flags is None else expect | {"flag"})
            np.testing.assert_allclose(f2["velocity"].values, poiseuille(pts, R, U * 2.0))
            np.testing.assert_allclose(f2["pressure"].values, pts[:, 2] * 200)
            if flags is not None:
                assert f2["flag"].center == "cell"
                np.testing.assert_array_equal(f2["flag"].values, flags * 200)
    with read_flow_source(f, dt=0.01) as src:
        np.testing.assert_allclose(src.times, np.array(STEPS) * 0.01)
        m = load_flow(src)
        fl = {d["name"]: d["flux"] for d in m.boundary.summary()}
        assert fl["inflow"] < 0 < fl["cap_outlet"]  # faces mapped through GlobalNodeID
        assert abs(fl["wall"]) < 1e-12 * abs(fl["inflow"])
        np.testing.assert_allclose(fl["cap_outlet"], -fl["inflow"], rtol=1e-9)
        u = m.field.velocity(np.array([[0.0, 0.0, L / 2]]), 1.25)  # between steps 100, 150
        np.testing.assert_allclose(u[0, 2], U * 1.25, rtol=1e-9)


def test_multistep_vtu_decodes_only_what_is_read(tmp_path, monkeypatch):
    _, _, _, f = _case(tmp_path, "zlib")
    names: list[str] = []
    orig = LazyVTU.point_array

    def spy(self, name):
        names.append(name)
        return orig(self, name)

    monkeypatch.setattr(LazyVTU, "point_array", spy)
    with read_flow_source(f) as src:
        names.clear()
        fields = src.fields(3)
        assert names == []  # nothing decoded yet
        fields["velocity"]
        src.fields(3)["velocity"]  # the step's fields are kept: no second decode
        assert names == ["velocity_00250"]
        m = load_flow(src, pressure=False, detect_steps=1)
        assert all(n.startswith("velocity_") for n in names)  # pressure, vWSS never decoded
        assert m.field.loads == 1


def _meshio_vtu(path, point_data):
    """``path`` two folders down: ``_sv_surfaces_dir`` searches up to two levels up and
    their subfolders, which must not reach other tests' ``mesh-surfaces``."""
    path = path.parent / "a" / "b" / path.name
    path.parent.mkdir(parents=True, exist_ok=True)
    pts, cells = pipe_mesh(R, L, 2, 2, "tetra")
    meshio.write(path, meshio.Mesh(pts, cells, point_data=point_data(pts)))
    return path


@pytest.mark.parametrize(
    "arrays",
    [
        lambda p: {"Velocity_1": poiseuille(p, R, U)},
        lambda p: {f"Velocity_{i}": poiseuille(p, R, U)[:, i] for i in range(3)},  # components
        lambda p: {"velocity": poiseuille(p, R, U), "Material_1": p[:, 0], "Material_2": p[:, 1]},
    ],
    ids=["one", "components", "regions"],
)
def test_suffixed_arrays_without_a_vector_series_are_a_snapshot(tmp_path, arrays):
    f = _meshio_vtu(tmp_path / "one.vtu", arrays)
    assert not is_multistep_vtu(f)
    with read_flow_source(f) as src:
        assert src.kind == "steady"
        assert set(arrays(src.points)) <= set(src.fields(0))


def test_incomplete_steps_are_skipped_and_duplicates_raise(tmp_path):
    def partial(p):
        u = poiseuille(p, R, U)
        return {"velocity_00010": u, "velocity_00020": u, "pressure_00010": p[:, 2],
                "pressure_00020": p[:, 2], "pressure_00030": p[:, 2]}  # fmt: skip

    f = _meshio_vtu(tmp_path / "partial.vtu", partial)
    with pytest.warns(UserWarning, match=r"steps \[30\] lack"), read_flow_source(f, dt=1.0) as src:
        np.testing.assert_allclose(src.times, [10.0, 20.0])

    def dup(p):
        u = poiseuille(p, R, U)
        return {"velocity_4000": u, "velocity_04000": u, "velocity_04050": u}

    g = _meshio_vtu(tmp_path / "dup.vtu", dup)
    with pytest.raises(ValueError, match="same step 4000"):
        is_multistep_vtu(g)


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
    assert f["max_abs_imbalance"] < 0.006  # 0.44 % at valve closure
    assert f["max_wall_flux_rel"] < 1e-6
    assert f["mean_inflow_l_min"] == pytest.approx(pv.CARDIAC_OUTPUT, rel=0.02)
    assert f["coronary_split_pct"] == pytest.approx(pv.CORONARY_SPLIT, abs=0.3)
    assert f["min_inflow_ml_s"] > 0  # no reversal at the aortic inlet in this case


def test_vmr_period_detection(case):
    """B-332: the cycle starts in flat late diastole; the closing change (1.6 % of the
    max speed) is a normal step there, not a repeated end point."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        m = pv.open_model(case, period=None)
    assert m.field.period == pytest.approx(pv.PERIOD)


@pytest.mark.filterwarnings("ignore:the flow series is coarse")  # 20 steps per cycle (B-334)
def test_vmr_step_cap(model):
    """Every rk4_cfl call gets max_step = half the stored step, and a slow bubble's
    steps reach it (2 × RHS-time gap is a lower bound of its accepted steps)."""
    h, passed, cap = pv.realized_steps(model, n_frames=4, frame_rate=10.0, rng=5)
    half = 0.5 * float(np.diff(model.field.times).min())
    assert cap == pytest.approx(half)
    assert max(passed) == pytest.approx(half)
    assert h.max() >= 0.999 * cap


@pytest.mark.filterwarnings("ignore:the flow series is coarse")  # 20 steps per cycle (B-334)
def test_vmr_linear_vs_cubic(case):
    """20 steps per cycle: the two interpolations part by a few % of the path length
    (median; 3.3 % in the note's 300-bubble run), more for bubbles near branches."""
    r = pv.compare_interpolation(case, 60, 40, 100.0)
    assert r["n_compared"] >= 50
    assert 1e-4 < r["diff_rel_path_median"] < 0.1


@pytest.mark.filterwarnings("ignore:the flow series is coarse")  # 20 steps per cycle (B-334)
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
    assert r["bench"]["loads"] <= 40  # 0.3 s at 100 Hz: half the cycle, 10 of the 20 steps


def test_vmr_ground_truth_cfd_time_follows_acquisition(model):
    with pytest.warns(UserWarning, match="coarse in time"):  # B-334: 20 steps per cycle
        gt = generate_trajectories(
            model, n_bubbles=20, n_frames=5, frame_rate=50.0, size_distribution=pv.SIZES, rng=1
        )
    assert gt.settings["flow_step_change"] > 0.4
    t = gt.extra["cfd_time"][0][:, 0]
    np.testing.assert_allclose(np.diff(t), 1 / 50.0, rtol=1e-9)
