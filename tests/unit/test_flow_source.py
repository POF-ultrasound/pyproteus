"""Flow-data reader layer: synthetic files written with meshio/h5py (no real data)."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

meshio = pytest.importorskip("meshio")

from pyproteus.flow.source import FieldData, FlowSource, read_flow_source  # noqa: E402

CUBE = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=np.float64,
)
HEX = np.arange(8)[None, :]
# 6 tets of the cube sharing the 0-6 diagonal
TETS = np.array(
    [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]]
)
APEX = np.array([0.5, 0.5, 2.0])


def _vel(points: np.ndarray, step: int) -> np.ndarray:
    return (points * (step + 1.0)).astype(np.float32)


def _mesh(kind: str) -> tuple[np.ndarray, list[tuple[str, np.ndarray]]]:
    if kind == "tet":
        return CUBE, [("tetra", TETS)]
    if kind == "hex":
        return CUBE, [("hexahedron", HEX)]
    pts = np.vstack([CUBE, APEX])  # mixed: hex + tet on its top face
    return pts, [("hexahedron", HEX), ("tetra", np.array([[4, 5, 6, 8]]))]


def _write_series(
    path: Path, kind: str = "tet", n_steps: int = 3, data_format: str = "HDF"
) -> tuple[np.ndarray, list]:
    pts, cells = _mesh(kind)
    with meshio.xdmf.TimeSeriesWriter(str(path), data_format=data_format) as w:
        w.write_points_cells(pts, cells)
        for k in range(n_steps):
            cell_data = {"p_cell": [np.full(len(c[1]), 10.0 * k + i) for i, c in enumerate(cells)]}
            w.write_data(
                0.1 * k, point_data={"u": _vel(pts, k), "p": pts[:, 0] + k}, cell_data=cell_data
            )
    return pts, cells


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # meshio's TimeSeriesWriter drops the .h5 file in the working directory
    monkeypatch.chdir(tmp_path)


def test_steady_vtu(tmp_path: Path) -> None:
    pts, cells = _mesh("tet")
    m = meshio.Mesh(
        pts,
        cells,
        point_data={"u": _vel(pts, 0), "p": pts[:, 1]},
        cell_data={"c": [np.arange(6.0)]},
    )
    f = tmp_path / "a.vtu"
    meshio.write(f, m)
    with read_flow_source(f) as src:
        assert isinstance(src, FlowSource)
        assert src.kind == "steady"
        np.testing.assert_array_equal(src.times, [0.0])
        assert src.points.dtype == np.float64 and src.points.shape == (8, 3)
        assert src.cells[0][0] == "tetra"
        np.testing.assert_array_equal(src.cells[0][1], TETS)
        fl = src.fields()
        assert isinstance(fl["u"], FieldData) and fl["u"].center == "point"
        assert fl["u"].values.shape == (8, 3) and fl["u"].values.dtype == np.float32
        np.testing.assert_array_equal(fl["u"].values, _vel(pts, 0))
        assert fl["c"].center == "cell"
        np.testing.assert_array_equal(fl["c"].values, np.arange(6.0))
    for kind in ("mean", "instantaneous"):
        with read_flow_source(f, kind=kind) as s:
            assert s.kind == kind
    with pytest.raises(ValueError, match="kind"):
        read_flow_source(f, kind="bogus")


@pytest.mark.parametrize("mesh_kind", ["tet", "hex", "mixed"])
@pytest.mark.parametrize("fmt", ["HDF", "XML"])
def test_xdmf_series(tmp_path: Path, mesh_kind: str, fmt: str) -> None:
    pts, cells = _write_series(tmp_path / "s.xdmf", mesh_kind, 3, fmt)
    with read_flow_source(tmp_path / "s.xdmf") as src:
        assert src.kind == "series"
        np.testing.assert_allclose(src.times, [0.0, 0.1, 0.2])
        np.testing.assert_array_equal(src.points, pts)
        assert [t for t, _ in src.cells] == [c[0] for c in cells]
        for (_, got), (_, want) in zip(src.cells, cells, strict=True):
            np.testing.assert_array_equal(got, want)
        for k in range(3):
            fl = src.fields(k)
            assert fl["u"].center == "point"
            np.testing.assert_allclose(fl["u"].values, _vel(pts, k), rtol=1e-6)
            np.testing.assert_allclose(fl["p"].values, pts[:, 0] + k)  # (n,1) squeezed
            assert fl["p"].values.ndim == 1
            assert fl["p_cell"].center == "cell"
            ncell = sum(len(c[1]) for c in cells)
            assert fl["p_cell"].values.shape == (ncell,)
            want = np.concatenate([np.full(len(c[1]), 10.0 * k + i) for i, c in enumerate(cells)])
            np.testing.assert_allclose(fl["p_cell"].values, want)
        np.testing.assert_allclose(src.fields(-1)["p"].values, pts[:, 0] + 2)  # negative index


def test_one_step_series_is_steady(tmp_path: Path) -> None:
    _write_series(tmp_path / "s.xdmf", "tet", 1)
    with read_flow_source(tmp_path / "s.xdmf") as src:
        assert src.kind == "steady"
        assert src.times.shape == (1,)
    with read_flow_source(tmp_path / "s.xdmf", kind="mean") as src:
        assert src.kind == "mean"


def test_kind_conflicts_with_steps(tmp_path: Path) -> None:
    _write_series(tmp_path / "s.xdmf", "tet", 3)
    with pytest.raises(ValueError, match="single time step"):
        read_flow_source(tmp_path / "s.xdmf", kind="steady")
    with read_flow_source(tmp_path / "s.xdmf", kind="series") as s:
        assert s.n_steps == 3


def test_gzip_hdf5(tmp_path: Path) -> None:
    pts, _ = _write_series(tmp_path / "s.xdmf", "tet", 3)
    h5 = tmp_path / "s.h5"
    out = tmp_path / "z.h5"
    with h5py.File(h5, "r") as a, h5py.File(out, "w") as b:
        for name in a:
            b.create_dataset(name, data=a[name][()], compression="gzip", chunks=True)
    xml = (tmp_path / "s.xdmf").read_text().replace("s.h5", "z.h5")
    (tmp_path / "z.xdmf").write_text(xml)
    with h5py.File(out, "r") as b:
        assert any(b[n].compression == "gzip" for n in b)
    with read_flow_source(tmp_path / "z.xdmf") as src:
        np.testing.assert_allclose(src.fields(2)["u"].values, _vel(pts, 2), rtol=1e-6)


def test_missing_filter_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_series(tmp_path / "s.xdmf", "tet", 2)
    with read_flow_source(tmp_path / "s.xdmf") as src:

        def boom(self, k):
            raise OSError("Can't read data (required filter 'blosc' is not registered)")

        monkeypatch.setattr(meshio.xdmf.TimeSeriesReader, "read_data", boom)
        with pytest.raises(RuntimeError, match="hdf5plugin"):
            src.fields(1)


def test_step_reads_only_step_k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_series(tmp_path / "s.xdmf", "tet", 3)
    calls: list[str] = []
    orig = meshio.xdmf.TimeSeriesReader._read_data_item

    def spy(self, item):
        calls.append(item.text.strip())
        return orig(self, item)

    monkeypatch.setattr(meshio.xdmf.TimeSeriesReader, "_read_data_item", spy)
    with read_flow_source(tmp_path / "s.xdmf") as src:
        assert len(calls) == 2  # geometry + topology, once
        open_calls = list(calls)
        calls.clear()
        src.fields(1)
        assert len(calls) == 3  # u, p, p_cell of step 1 only
        assert not set(calls) & set(open_calls)
        step1 = set(calls)
        calls.clear()
        src.fields(2)
        assert len(calls) == 3 and not set(calls) & step1


def test_missing_field_error(tmp_path: Path) -> None:
    _write_series(tmp_path / "s.xdmf", "tet", 2)
    with read_flow_source(tmp_path / "s.xdmf") as src:
        assert src.get("u", 1).values.shape == (8, 3)
        with pytest.raises(KeyError, match=r"velocity.*available.*'u'"):
            src.get("velocity")
        with pytest.raises(IndexError):
            src.fields(2)


def test_2d_vectors_padded_and_closed(tmp_path: Path) -> None:
    pts = CUBE[:4, :2]
    m = meshio.Mesh(pts, [("quad", np.array([[0, 1, 2, 3]]))], point_data={"u": pts + 1.0})
    f = tmp_path / "q.vtu"
    meshio.write(f, m)
    src = read_flow_source(f)
    assert src.points.shape == (4, 3)
    u = src.fields()["u"].values
    assert u.shape == (4, 3) and np.all(u[:, 2] == 0)
    src.close()
    with pytest.raises(ValueError, match="closed"):
        src.fields()


def test_dolfinx_style_xdmf(tmp_path: Path) -> None:
    """Per-step Grids with their own Topology/Geometry (no xpointer include), HDF5 data."""
    pts, cells = _mesh("tet")
    with h5py.File(tmp_path / "f.h5", "w") as h:
        h["geom"] = pts
        h["topo"] = cells[0][1]
        for k in range(2):
            h[f"u{k}"] = _vel(pts, k)
    grids = ""
    for k in range(2):
        grids += f"""
      <Grid Name="mesh" GridType="Uniform">
        <Topology TopologyType="Tetrahedron" NumberOfElements="6" NodesPerElement="4">
          <DataItem Dimensions="6 4" NumberType="Int" Format="HDF">f.h5:/topo</DataItem>
        </Topology>
        <Geometry GeometryType="XYZ">
          <DataItem Dimensions="8 3" Format="HDF">f.h5:/geom</DataItem>
        </Geometry>
        <Time Value="{0.5 * k}"/>
        <Attribute Name="u" AttributeType="Vector" Center="Node">
          <DataItem Dimensions="8 3" Format="HDF">f.h5:/u{k}</DataItem>
        </Attribute>
      </Grid>"""
    (tmp_path / "f.xdmf").write_text(
        f"""<?xml version="1.0"?>
<Xdmf Version="3.0">
  <Domain>
    <Grid Name="TimeSeries" GridType="Collection" CollectionType="Temporal">{grids}
    </Grid>
  </Domain>
</Xdmf>
"""
    )
    with read_flow_source(tmp_path / "f.xdmf") as src:
        np.testing.assert_allclose(src.times, [0.0, 0.5])
        assert src.cells[0][0] == "tetra"
        np.testing.assert_allclose(src.fields(1)["u"].values, _vel(pts, 1), rtol=1e-6)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_flow_source(tmp_path / "nope.vtu")


def test_zero_step_collection_rejected(tmp_path: Path) -> None:
    _write_series(tmp_path / "e.xdmf", "tet", 0)
    with pytest.raises(ValueError, match="no time steps"):
        read_flow_source(tmp_path / "e.xdmf")


def test_snapshot_fields_read_only_and_mixed_blocks(tmp_path: Path) -> None:
    pts, cells = _mesh("mixed")
    m = meshio.Mesh(
        pts,
        cells,
        point_data={"u": _vel(pts, 0)},
        cell_data={"c": [np.array([1.0]), np.array([2.0])]},
    )
    f = tmp_path / "m.vtu"
    meshio.write(f, m)
    with read_flow_source(f) as src:
        assert [t for t, _ in src.cells] == ["hexahedron", "tetra"]
        c = src.fields()["c"].values
        np.testing.assert_array_equal(c, [1.0, 2.0])
        with pytest.raises(ValueError, match="read-only"):
            c[0] = 99.0


def test_close_releases_hdf5_and_is_idempotent(tmp_path: Path) -> None:
    _write_series(tmp_path / "s.xdmf", "tet", 2)
    src = read_flow_source(tmp_path / "s.xdmf")
    src.fields(0)
    src.close()
    src.close()
    with h5py.File(tmp_path / "s.h5", "r+"):  # fails if still open read-only elsewhere
        pass
    assert not h5py.h5f.get_obj_ids(types=h5py.h5f.OBJ_FILE)


def test_kind_error_releases_file(tmp_path: Path) -> None:
    _write_series(tmp_path / "s.xdmf", "tet", 3)
    with pytest.raises(ValueError, match="single time step"):
        read_flow_source(tmp_path / "s.xdmf", kind="mean")
    assert not h5py.h5f.get_obj_ids(types=h5py.h5f.OBJ_FILE)
