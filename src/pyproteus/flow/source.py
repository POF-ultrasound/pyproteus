"""Flow-data readers: points, cells and named fields per time step (meshio backends).

Layer 1 of the general flow loader. ``read_flow_source`` opens a single snapshot
(VTU/VTK/Gmsh/..., via ``meshio.read``) or an XDMF time series (via
``meshio.xdmf.TimeSeriesReader``). Points and cells are read once; ``fields(k)``
reads step ``k`` only, so a long series is never loaded as a whole.

Replaces PROTEUS's external ``vtu2matlab`` conversion step (D-15). Needs the optional
extra ``flow`` (meshio). gzip/lzf-compressed HDF5 work out of the box; blosc/zstd
need ``hdf5plugin``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

Kind = Literal["steady", "mean", "instantaneous", "series"]
_KINDS = ("steady", "mean", "instantaneous", "series")
_XDMF_SUFFIXES = (".xdmf", ".xmf")


@dataclass(frozen=True)
class FieldData:
    """One named array at one time step."""

    values: np.ndarray  # (n,) or (n, 3)
    center: Literal["point", "cell"]  # cell data concatenated over cell blocks, file order


def _import_meshio() -> Any:
    try:
        import meshio
    except ImportError as err:  # pragma: no cover - exercised only without the extra
        raise ImportError("reading flow data needs meshio: pip install 'pyproteus[flow]'") from err
    return meshio


def _filter_hint(err: OSError) -> RuntimeError | None:
    msg = str(err).lower()
    if "required filter" in msg or "not registered" in msg or "filter plugin" in msg:
        return RuntimeError(
            "HDF5 data uses a compression filter that h5py cannot decode "
            "(gzip and lzf are built in; blosc/zstd need `pip install hdf5plugin` and "
            f"`import hdf5plugin` before reading). Original error: {err}"
        )
    return None


def _shape_values(a: np.ndarray) -> np.ndarray:
    """(n,1) -> (n,); 2-D vectors padded to 3; other shapes kept; dtype kept."""
    a = np.asarray(a)
    if a.ndim == 2 and a.shape[1] == 1:
        return a[:, 0]
    if a.ndim == 2 and a.shape[1] == 2:
        return np.concatenate([a, np.zeros((a.shape[0], 1), a.dtype)], axis=1)
    return a


def _build_fields(point_data: dict, cell_data: dict) -> dict[str, FieldData]:
    out: dict[str, FieldData] = {}
    for name, a in point_data.items():
        out[name] = FieldData(_shape_values(a), "point")
    for name, blocks in cell_data.items():
        arrs = [np.asarray(b) for b in blocks]
        out[name] = FieldData(_shape_values(np.concatenate(arrs, axis=0)), "cell")
    return out


def _check_cell_counts(fields: dict[str, FieldData], cells: list) -> None:
    ncell = sum(len(b[1]) for b in cells)
    for name, f in fields.items():
        if f.center == "cell" and len(f.values) != ncell:
            raise ValueError(
                f"cell field {name!r} has {len(f.values)} values for {ncell} cells "
                "(defined on only some cell blocks?)"
            )


def _clean_mesh(points: Any, cells: Any) -> tuple[np.ndarray, list[tuple[str, np.ndarray]]]:
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] not in (2, 3):
        raise ValueError(f"points must be (N,2) or (N,3), got {p.shape}")
    if p.shape[1] == 2:
        p = np.concatenate([p, np.zeros((p.shape[0], 1))], axis=1)
    blocks = [(str(c.type), np.asarray(c.data, dtype=np.int64)) for c in cells]
    return p, blocks


class FlowSource:
    """Points, cells and per-step named fields of a flow solution.

    Do not instantiate directly: use :func:`read_flow_source`. Context manager;
    ``close()`` releases open HDF5 files.
    """

    points: np.ndarray
    cells: list[tuple[str, np.ndarray]]
    times: np.ndarray
    kind: Kind

    def __init__(
        self,
        points: np.ndarray,
        cells: list[tuple[str, np.ndarray]],
        times: np.ndarray,
        kind: Kind,
        *,
        _read_step: Any = None,
        _close: Any = None,
    ) -> None:
        self.points = points
        self.cells = cells
        self.times = np.asarray(times, dtype=np.float64)
        self.kind = kind
        self._read_step = _read_step
        self._close = _close

    @property
    def n_steps(self) -> int:
        return int(self.times.size)

    def fields(self, k: int = 0) -> dict[str, FieldData]:
        """Named fields of step ``k`` (reads that step only)."""
        n = self.n_steps
        if not -n <= k < n:
            raise IndexError(f"step {k} out of range for {n} step(s)")
        if self._read_step is None:
            raise ValueError("FlowSource is closed")
        return self._read_step(k % n)

    def get(self, name: str, k: int = 0) -> FieldData:
        """One field of step ``k``; ``KeyError`` lists the available names."""
        f = self.fields(k)
        if name not in f:
            raise KeyError(f"field {name!r} not found; available: {sorted(f)}")
        return f[name]

    def close(self) -> None:
        close, self._close, self._read_step = self._close, None, None
        if close is not None:
            close()

    def __enter__(self) -> FlowSource:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _resolve_kind(kind: str | None, n_steps: int) -> Kind:
    if kind is None:
        return "steady" if n_steps == 1 else "series"
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS}, got {kind!r}")
    if kind != "series" and n_steps != 1:
        raise ValueError(f"kind={kind!r} needs a single time step, file has {n_steps}")
    return kind  # type: ignore[return-value]


def _open_snapshot(path: str, kind: str | None) -> FlowSource:
    meshio = _import_meshio()
    try:
        mesh = meshio.read(path)
    except OSError as err:
        hint = _filter_hint(err)
        if hint is not None:
            raise hint from err
        raise
    points, cells = _clean_mesh(mesh.points, mesh.cells)
    fields = _build_fields(mesh.point_data, mesh.cell_data)
    _check_cell_counts(fields, cells)
    for f in fields.values():
        f.values.flags.writeable = False  # shared between fields() calls
    return FlowSource(
        points,
        cells,
        np.zeros(1),
        _resolve_kind(kind, 1),
        _read_step=lambda k: dict(fields),
    )


def _open_xdmf_series(path: str, kind: str | None) -> FlowSource | None:
    """XDMF temporal collection via meshio; ``None`` if the file is not a time series."""
    meshio = _import_meshio()
    from meshio._exceptions import ReadError

    try:
        reader = meshio.xdmf.TimeSeriesReader(path)
    except ReadError:
        return None
    try:
        points, cells = reader.read_points_cells()
        pts, blocks = _clean_mesh(points, cells)
        times = []
        for k, grid in enumerate(reader.collection):
            t = grid.find("Time")
            if t is None or t.get("Value") is None:
                raise ValueError(f"time step {k} of {path} has no <Time Value=...>")
            times.append(float(t.get("Value")))
        if not times:
            raise ValueError(f"{path} has a temporal collection with no time steps")
        resolved = _resolve_kind(kind, len(times))
    except OSError as err:
        reader.__exit__()
        hint = _filter_hint(err)
        if hint is not None:
            raise hint from err
        raise
    except BaseException:
        reader.__exit__()
        raise

    def read_step(k: int) -> dict[str, FieldData]:
        try:
            _, point_data, cell_data = reader.read_data(k)
        except OSError as err:
            hint = _filter_hint(err)
            if hint is not None:
                raise hint from err
            raise
        fields = _build_fields(point_data, cell_data)
        _check_cell_counts(fields, blocks)
        return fields

    return FlowSource(
        pts,
        blocks,
        np.asarray(times),
        resolved,
        _read_step=read_step,
        _close=lambda: reader.__exit__(),
    )


def read_flow_source(path: str | os.PathLike[str], kind: str | None = None) -> FlowSource:
    """Open a flow solution file.

    ``.xdmf``/``.xmf`` temporal collections are read lazily, one step per ``fields(k)``;
    everything else meshio reads (VTU, VTK, Gmsh, ...) is a single snapshot. ``kind``
    defaults to ``"steady"`` for one step and ``"series"`` for several; pass ``"mean"``
    or ``"instantaneous"`` to label a single snapshot.
    """
    p = os.fspath(path)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    if p.lower().endswith(_XDMF_SUFFIXES):
        src = _open_xdmf_series(p, kind)
        if src is not None:
            return src
    return _open_snapshot(p, kind)
