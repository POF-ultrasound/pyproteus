"""Readers for the general flow loader: PVD, file lists, Gmsh tags, SimVascular, OpenFOAM, VTP."""

from __future__ import annotations

import base64
import struct
import zlib

import numpy as np
import pytest

meshio = pytest.importorskip("meshio")

from pyproteus.flow._openfoam import read_openfoam_mesh  # noqa: E402
from pyproteus.flow._vtkxml import read_vtp  # noqa: E402
from pyproteus.flow.boundary import CELL_FACES, INLET, OUTLET, WALL, boundary_faces  # noqa: E402
from pyproteus.flow.mesh import UnstructuredMesh  # noqa: E402
from pyproteus.flow.model import load_flow  # noqa: E402
from pyproteus.flow.seeding import cell_volumes  # noqa: E402
from pyproteus.flow.source import detect_field_names, read_flow_source  # noqa: E402
from tests.unit.flow_cases import pipe_mesh, poiseuille  # noqa: E402

R, L, U = 1e-3, 4e-3, 0.01


def _surface(pts, cells):
    """Boundary triangles/quads of a volume mesh, split into inlet (z=0), outlet (z=L), wall."""
    mesh = UnstructuredMesh(pts, cells)
    bf = boundary_faces(mesh)
    out = {"inflow": [], "outlet": [], "wall": []}
    for key in ("faces3", "faces4"):
        f = bf[key]
        if not len(f):
            continue
        z = pts[f][:, :, 2]
        name = "triangle" if f.shape[1] == 3 else "quad"
        for part, sel in (("inflow", np.all(z < 1e-12, 1)), ("outlet", np.all(z > L - 1e-12, 1))):
            if sel.any():
                out[part].append((name, f[sel]))
        wall = ~np.all(z < 1e-12, 1) & ~np.all(z > L - 1e-12, 1)
        out["wall"].append((name, f[wall]))
    return out


def _check_roles(model):
    b = model.boundary
    assert np.allclose(b.centroids[b.role == INLET, 2], 0)
    assert np.allclose(b.centroids[b.role == OUTLET, 2], L)
    assert np.sum(b.role == WALL) > 0


# ------------------------------------------------------------------ PVD / lists


def _write_vtus(folder, pts, cells, n, prefix="step_", names=("velocity", "pressure")):
    files = []
    for k in range(n):
        f = folder / f"{prefix}{k:03d}.vtu"
        u = poiseuille(pts, R, U * (1 + k))
        meshio.write(f, meshio.Mesh(pts, cells, point_data={names[0]: u, names[1]: pts[:, 2] * k}))
        files.append(f)
    return files


def test_pvd_series(tmp_path):
    pts, cells = pipe_mesh(R, L, 4, 4)
    files = _write_vtus(tmp_path, pts, cells, 3)
    ds = "".join(
        f'<DataSet timestep="{0.1 * k}" part="0" file="{f.name}"/>' for k, f in enumerate(files)
    )
    (tmp_path / "s.pvd").write_text(
        f'<?xml version="1.0"?><VTKFile type="Collection" version="0.1"><Collection>{ds}'
        "</Collection></VTKFile>"
    )
    with read_flow_source(tmp_path / "s.pvd") as src:
        assert src.kind == "series"
        np.testing.assert_allclose(src.times, [0, 0.1, 0.2])
        np.testing.assert_allclose(src.get("velocity", 2).values, poiseuille(pts, R, 3 * U))
    m = load_flow(tmp_path / "s.pvd", periodic=False)
    assert m.field.has_pressure and m.field_map.pressure == "pressure"
    x = np.array([[0, 0, L / 2]])
    np.testing.assert_allclose(m.field.velocity(x, 0.15)[0, 2], 2.5 * U)
    np.testing.assert_allclose(m.field.pressure(x, 0.2), [L / 2 * 2])
    _check_roles(m)


def test_file_list_times(tmp_path):
    pts, cells = pipe_mesh(R, L, 2, 2)
    files = _write_vtus(tmp_path, pts, cells, 3)
    with read_flow_source(files, dt=0.01) as src:
        np.testing.assert_allclose(src.times, [0, 0.01, 0.02])
    with pytest.warns(UserWarning, match="step index"):
        src = read_flow_source(files)
    np.testing.assert_allclose(src.times, [0, 1, 2])
    with pytest.raises(ValueError, match="increasing"):
        read_flow_source(files, times=[0, 0.2, 0.1])
    meshio.write(tmp_path / "bad.vtu", meshio.Mesh(pts[:-1], [("vertex", np.arange(3)[:, None])]))
    with pytest.raises(ValueError, match="points"):
        read_flow_source([files[0], tmp_path / "bad.vtu"], dt=1.0).fields(1)


def test_field_name_detection():
    from pyproteus.flow.source import FieldData

    n = 5
    f = {"U": FieldData(np.zeros((n, 3)), "point"), "p": FieldData(np.zeros(n), "point")}
    fm = detect_field_names(f)
    assert fm.velocity == "U" and fm.pressure == "p"
    assert detect_field_names(f, pressure=False).pressure is None
    comp = {
        k: FieldData(np.full(n, i), "cell")
        for i, k in enumerate(["Velocity_X", "velocity_y", "VELOCITY_Z"])
    }
    fm2 = detect_field_names(comp)
    assert fm2.velocity == ("Velocity_X", "velocity_y", "VELOCITY_Z")
    np.testing.assert_allclose(fm2.velocity_data(comp).values[0], [0, 1, 2])
    with pytest.raises(KeyError, match="velocity"):
        detect_field_names({"T": FieldData(np.zeros(n), "point")})
    with pytest.raises(KeyError):
        detect_field_names(f, velocity="nope")


# ------------------------------------------------------------------ Gmsh


def test_gmsh_physical_groups(tmp_path):
    pts, cells = pipe_mesh(R, L, 4, 4, "tetra")
    surf = _surface(pts, cells)
    tags = {"inflow": 1, "outlet": 2, "wall": 3}
    tri = np.concatenate([c for k in surf for _, c in surf[k]])
    phys = np.concatenate([np.full(sum(len(c) for _, c in surf[k]), tags[k]) for k in surf])
    blocks = [("triangle", tri), cells[0]]
    cd = {
        "gmsh:physical": [phys, np.full(len(cells[0][1]), 10)],
        "gmsh:geometrical": [phys, np.full(len(cells[0][1]), 10)],
    }
    fd = {
        "inflow": np.array([1, 2]),
        "outlet": np.array([2, 2]),
        "wall": np.array([3, 2]),
        "fluid": np.array([10, 3]),
    }
    mesh = meshio.Mesh(
        pts, blocks, cell_data=cd, field_data=fd, point_data={"u": poiseuille(pts, R, U)}
    )
    meshio.write(tmp_path / "pipe.msh", mesh, file_format="gmsh22", binary=True)
    src = read_flow_source(tmp_path / "pipe.msh")
    assert [k for k, _ in src.cells] == ["tetra"]
    assert set(src.patches) == {"inflow", "outlet", "wall"}
    assert src.patch_roles == {"inflow": "inlet", "outlet": "outlet", "wall": "wall"}
    assert "gmsh:physical" not in src.fields(0)
    m = load_flow(src)
    assert m.boundary.patch_names == ["inflow", "outlet", "wall"]
    _check_roles(m)
    # tags ignored: detected from the flow instead
    _check_roles(load_flow(src, use_tags=False))


# ------------------------------------------------------------------ VTP and SimVascular


def _vtu_to_vtp(vtu_text: str) -> str:
    """meshio writes surface VTUs; PolyData has the same arrays under Polys."""
    t = vtu_text.replace('type="UnstructuredGrid"', 'type="PolyData"')
    t = t.replace("<UnstructuredGrid>", "<PolyData>").replace("</UnstructuredGrid>", "</PolyData>")
    t = t.replace("NumberOfCells=", "NumberOfPolys=").replace("<Cells>", "<Polys>")
    return t.replace("</Cells>", "</Polys>")


def _write_vtp(path, pts, faces, point_data, **kw):
    tmp = path.with_suffix(".tmp.vtu")
    meshio.write(tmp, meshio.Mesh(pts, faces, point_data=point_data), **kw)
    path.write_text(_vtu_to_vtp(tmp.read_text()))
    tmp.unlink()


@pytest.mark.parametrize(
    "kw", [{"binary": False}, {"binary": True}, {"binary": True, "compression": None}]
)
def test_read_vtp_encodings(tmp_path, kw):
    pts = np.random.default_rng(0).random((6, 3))
    faces = [("triangle", np.array([[0, 1, 2], [3, 4, 5]])), ("quad", np.array([[0, 1, 4, 3]]))]
    _write_vtp(tmp_path / "s.vtp", pts, faces, {"GlobalNodeID": np.arange(6) + 7}, **kw)
    d = read_vtp(tmp_path / "s.vtp")
    np.testing.assert_allclose(d["points"], pts, rtol=1e-6)
    assert [t for t, _ in d["faces"]] == ["triangle", "quad"]
    np.testing.assert_array_equal(d["faces"][1][1], [[0, 1, 4, 3]])
    np.testing.assert_array_equal(d["point_data"]["GlobalNodeID"], np.arange(6) + 7)


def test_read_vtp_appended_raw(tmp_path):
    """Appended raw data, UInt64 headers, zlib-compressed (written by hand)."""
    pts = np.arange(9, dtype="<f8").reshape(3, 3)
    arrays = [pts.ravel(), np.array([0, 1, 2], "<i8"), np.array([3], "<i8")]
    blob, offsets = b"", []
    for a in arrays:
        raw = a.tobytes()
        comp = zlib.compress(raw)
        offsets.append(len(blob))
        blob += struct.pack("<4Q", 1, len(raw), len(raw), len(comp)) + comp
    xml = (
        (
            '<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian" header_type="UInt64" '
            'compressor="vtkZLibDataCompressor"><PolyData><Piece NumberOfPoints="3" NumberOfPolys="1">'  # noqa: E501
            f'<Points><DataArray type="Float64" NumberOfComponents="3" format="appended" offset="{offsets[0]}"/></Points>'  # noqa: E501
            f'<Polys><DataArray type="Int64" Name="connectivity" format="appended" offset="{offsets[1]}"/>'  # noqa: E501
            f'<DataArray type="Int64" Name="offsets" format="appended" offset="{offsets[2]}"/></Polys>'  # noqa: E501
            '</Piece></PolyData><AppendedData encoding="raw">_'
        ).encode()
        + blob
        + b"</AppendedData></VTKFile>"
    )
    (tmp_path / "a.vtp").write_bytes(xml)
    d = read_vtp(tmp_path / "a.vtp")
    np.testing.assert_array_equal(d["points"], pts)
    np.testing.assert_array_equal(d["faces"][0][1], [[0, 1, 2]])
    # same, base64-encoded inline (uncompressed, UInt32 header)
    raw = pts.ravel().tobytes()
    b64 = base64.b64encode(struct.pack("<I", len(raw)) + raw).decode()
    conn = base64.b64encode(struct.pack("<I", 24) + np.array([0, 1, 2], "<i8").tobytes()).decode()
    off = base64.b64encode(struct.pack("<I", 8) + np.array([3], "<i8").tobytes()).decode()
    (tmp_path / "b.vtp").write_text(
        '<VTKFile type="PolyData" byte_order="LittleEndian"><PolyData><Piece>'
        f'<Points><DataArray type="Float64" NumberOfComponents="3" format="binary">{b64}</DataArray></Points>'  # noqa: E501
        f'<Polys><DataArray type="Int64" Name="connectivity" format="binary">{conn}</DataArray>'
        f'<DataArray type="Int64" Name="offsets" format="binary">{off}</DataArray></Polys>'
        "</Piece></PolyData></VTKFile>"
    )
    np.testing.assert_array_equal(read_vtp(tmp_path / "b.vtp")["points"], pts)


@pytest.mark.parametrize("layout", ["svsolver", "svmultiphysics"])
def test_simvascular_results_folder(tmp_path, layout):
    pts, cells = pipe_mesh(R, L, 4, 4, "tetra")
    gid = np.arange(len(pts)) + 1
    perm = np.random.default_rng(1).permutation(len(pts))  # node order differs from the faces'
    res = tmp_path / "results"
    res.mkdir()
    prefix, vname = (
        ("all_results_", "velocity") if layout == "svsolver" else ("result_", "Velocity")
    )
    inv = np.argsort(perm, kind="stable")
    vcells = [(cells[0][0], inv[cells[0][1]])]
    for n in (10, 20, 30):
        u = poiseuille(pts[perm], R, U * n / 10)
        meshio.write(
            res / f"{prefix}{n:05d}.vtu",
            meshio.Mesh(
                pts[perm],
                vcells,
                point_data={vname: u, "pressure": pts[perm, 2], "GlobalNodeID": gid[perm]},
            ),
        )
    surf_dir = tmp_path / "mesh-complete" / "mesh-surfaces"
    surf_dir.mkdir(parents=True)
    for name, blocks in _surface(pts, cells).items():
        f = blocks[0][1]
        used = np.unique(f)
        loc = np.searchsorted(used, f)
        _write_vtp(
            surf_dir / f"{'cap_' if name == 'outlet' else ''}{name}.vtp",
            pts[used],
            [("triangle", loc)],
            {"GlobalNodeID": gid[used]},
        )
    if layout == "svsolver":
        (tmp_path / "solver.inp").write_text("Time Step Size: 0.001\nNumber of Timesteps: 30\n")
    else:
        (tmp_path / "solver.xml").write_text("<s><Time_step_size> 0.001 </Time_step_size></s>")
    src = read_flow_source(res)
    np.testing.assert_allclose(src.times, [0.01, 0.02, 0.03])
    assert set(src.patches) == {"inflow", "cap_outlet", "wall"}
    m = load_flow(src)
    roles = dict(zip(m.boundary.patch_names, m.boundary.patch_roles, strict=True))
    assert roles == {"inflow": "inlet", "cap_outlet": "outlet", "wall": "wall"}
    _check_roles(m)
    x = np.array([[0, 0, L / 2]])
    np.testing.assert_allclose(m.field.velocity(x, 0.025)[0, 2], 2.5 * U, rtol=1e-9)


# ------------------------------------------------------------------ OpenFOAM


def _foam(path, cls, body):
    path.write_text(
        "/* test */\nFoamFile\n{\n    version 2.0;\n    format ascii;\n"
        f"    class {cls};\n    object {path.name};\n}}\n// comment\n{body}\n"
    )


def write_openfoam_case(case, pts, cells, fields_by_time):
    """polyMesh from VTK cells (faces oriented out of the owner) and cell-centred fields."""
    mesh = UnstructuredMesh(pts, cells)
    faces, owner = [], []
    for b, (kind, conn) in enumerate(mesh.blocks):
        for c, row in enumerate(conn):
            for lf in CELL_FACES[kind]:
                faces.append(tuple(row[list(lf)]))
                owner.append(mesh.block_start[b] + c)
    key = {}
    for i, f in enumerate(faces):
        key.setdefault(tuple(sorted(f)), []).append(i)
    centroid = {}
    for b, (kind, conn) in enumerate(mesh.blocks):
        nc = 4 if kind == "tetra" else conn.shape[1]
        for c, row in enumerate(conn):
            centroid[mesh.block_start[b] + c] = pts[row[:nc]].mean(0)
    internal, boundary = [], {"inlet": [], "outlet": [], "walls": []}
    for ids in key.values():
        f = np.array(faces[ids[0]])
        x = pts[f]
        n = np.cross(x[1] - x[0], x[2] - x[0])
        if len(ids) == 2:
            o, nb = sorted((owner[ids[0]], owner[ids[1]]))
            if n @ (x.mean(0) - centroid[o]) < 0:
                f = f[::-1]
            internal.append((o, nb, f))
        else:
            o = owner[ids[0]]
            if n @ (x.mean(0) - centroid[o]) < 0:
                f = f[::-1]
            z = x[:, 2]
            part = "inlet" if np.all(z < 1e-12) else "outlet" if np.all(z > L - 1e-12) else "walls"
            boundary[part].append((o, f))
    internal.sort(key=lambda t: (t[0], t[1]))
    allf = [f for _, _, f in internal]
    own = [o for o, _, _ in internal]
    nei = [nb for _, nb, _ in internal]
    starts = {}
    for part in ("inlet", "outlet", "walls"):
        starts[part] = len(allf)
        allf += [f for _, f in boundary[part]]
        own += [o for o, _ in boundary[part]]
    pm = case / "constant" / "polyMesh"
    pm.mkdir(parents=True)
    _foam(
        pm / "points",
        "vectorField",
        f"{len(pts)}\n(\n"
        + "\n".join(f"({float(a):.17g} {float(b):.17g} {float(c):.17g})" for a, b, c in pts)
        + "\n)",
    )
    _foam(
        pm / "faces",
        "faceList",
        f"{len(allf)}\n(\n"
        + "\n".join(f"{len(f)}(" + " ".join(map(str, f)) + ")" for f in allf)
        + "\n)",
    )
    _foam(pm / "owner", "labelList", f"{len(own)}\n(\n" + "\n".join(map(str, own)) + "\n)")
    _foam(pm / "neighbour", "labelList", f"{len(nei)}\n(\n" + "\n".join(map(str, nei)) + "\n)")
    bd = ""
    for part in ("inlet", "outlet", "walls"):
        typ = "wall" if part == "walls" else "patch"
        bd += f"{part}\n{{\n type {typ};\n nFaces {len(boundary[part])};\n startFace {starts[part]};\n}}\n"  # noqa: E501
    _foam(pm / "boundary", "polyBoundaryMesh", f"3\n(\n{bd})")
    (case / "system").mkdir()
    for t, flds in fields_by_time.items():
        d = case / t
        d.mkdir()
        for name, v in flds.items():
            if v.ndim == 2:
                body = (
                    f"List<vector>\n{len(v)}\n(\n"
                    + "\n".join(
                        f"({float(a):.17g} {float(b):.17g} {float(c):.17g})" for a, b, c in v
                    )
                    + "\n)"
                )
                cls = "volVectorField"
            else:
                body = (
                    f"List<scalar>\n{len(v)}\n(\n"
                    + "\n".join(f"{float(a):.17g}" for a in v)
                    + "\n)"
                )
                cls = "volScalarField"
            _foam(
                d / name,
                cls,
                f"dimensions [0 1 -1 0 0 0 0];\ninternalField nonuniform {body};\n"
                "boundaryField\n{\n}\n",
            )
    return centroid


def _wedges(hexes):
    return np.concatenate([hexes[:, [0, 1, 2, 4, 5, 6]], hexes[:, [0, 2, 3, 4, 6, 7]]])


@pytest.mark.parametrize("kind", ["hexahedron", "tetra", "wedge"])
def test_openfoam_case(tmp_path, kind):
    pts, cells = pipe_mesh(R, L, 4, 3, "tetra" if kind == "tetra" else "hexahedron")
    if kind == "wedge":
        cells = [("wedge", _wedges(cells[0][1]))]
    mesh = UnstructuredMesh(pts, cells)
    cc = np.array(
        [pts[c[: 4 if k == "tetra" else c.size]].mean(0) for k, conn in cells for c in conn]
    )
    u = poiseuille(cc, R, U)
    centroid = write_openfoam_case(
        tmp_path,
        pts,
        cells,
        {
            "0": {"U": np.zeros_like(u)},
            "0.5": {"U": u, "p": cc[:, 2]},
            "1": {"U": 2 * u, "p": cc[:, 2]},
        },
    )
    del centroid
    fm = read_openfoam_mesh(tmp_path)
    assert [k for k, _ in fm["cells"]] == [kind]
    got = UnstructuredMesh(fm["points"], fm["cells"])
    np.testing.assert_allclose(cell_volumes(got), cell_volumes(mesh)[fm["cell_order"]], rtol=1e-9)
    src = read_flow_source(tmp_path)
    np.testing.assert_allclose(src.times, [0.5, 1.0])  # 0/ (initial conditions) skipped
    assert src.patch_roles["walls"] == "wall"
    m = load_flow(src)
    x = mesh.points[cells[0][1][5]].mean(0)[None]  # centroid of OpenFOAM cell 5
    np.testing.assert_allclose(m.field.velocity(x, 0.75), 1.5 * u[5:6], rtol=1e-9)
    assert m.field.center == "cell" and m.field.has_pressure
    _check_roles(m)


def test_openfoam_pyramids_and_errors(tmp_path):
    cube = (
        np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
                [0.5, 0.5, 0.5],
            ],
            dtype=float,
        )
        * L
    )
    faces = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    pyr = np.array([[*f, 8] for f in faces])
    write_openfoam_case(tmp_path / "c", cube, [("pyramid", pyr)], {"1": {"U": np.ones((6, 3))}})
    fm = read_openfoam_mesh(tmp_path / "c")
    assert [k for k, _ in fm["cells"]] == ["pyramid"]
    assert cell_volumes(UnstructuredMesh(fm["points"], fm["cells"])).sum() == pytest.approx(L**3)
    pm = tmp_path / "c" / "constant" / "polyMesh" / "points"
    pm.write_text(pm.read_text().replace("format ascii", "format binary"))
    with pytest.raises(ValueError, match="binary"):
        read_openfoam_mesh(tmp_path / "c")


# ------------------------------------------------------------------ real SimVascular sample


def _samples_dir():
    import os
    from pathlib import Path

    root = os.environ.get("PYPROTEUS_FLOW_SAMPLES_PATH")
    root = Path(root) if root else Path.home() / ".cache" / "pyproteus" / "flow-samples"
    case = root / "svmultiphysics_pipe_RCR_3d"
    if not (case / "result_002.vtu").exists():
        pytest.skip("svMultiPhysics pipe_RCR_3d sample not in PYPROTEUS_FLOW_SAMPLES_PATH")
    return case


def test_svmultiphysics_pipe_sample():
    """svMultiPhysics tests/cases/fluid/pipe_RCR_3d (BSD-3-Clause; cm-g-s units)."""
    from pyproteus.flow import generate_trajectories

    case = _samples_dir()
    src = read_flow_source(case)
    np.testing.assert_allclose(src.times, [0.01])  # step 2 x Time_step_size 0.005
    assert src.patch_roles == {
        "lumen_inlet": "inlet",
        "lumen_outlet": "outlet",
        "lumen_wall": "wall",
    }
    m = load_flow(src, placement={"length_scale": 0.01, "pressure_scale": 0.1})
    assert m.field_map.velocity == "Velocity" and m.field_map.pressure == "Pressure"
    flux = {d["name"]: d["flux"] for d in m.boundary.summary()}
    assert flux["lumen_inlet"] < 0 < flux["lumen_outlet"]
    assert abs(flux["lumen_wall"]) < 1e-5 * abs(flux["lumen_inlet"])
    gt = generate_trajectories(m, n_bubbles=200, n_frames=10, frame_rate=500,
                               size_distribution=([1.0], [2e-6]), rng=0)  # fmt: skip
    assert m.mesh.inside(gt.positions.reshape(-1, 3)).all()
    assert np.isfinite(gt.extra["pressure"]).all()
