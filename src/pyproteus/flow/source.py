"""Flow-data readers: points, cells and named fields per time step.

Layer 1 of the general flow loader. ``read_flow_source`` opens

* a single snapshot (VTU/VTK/Gmsh/..., via ``meshio.read``);
* an XDMF time series (via ``meshio.xdmf.TimeSeriesReader``);
* a ParaView ``.pvd`` collection or a list of snapshot files (one per step);
* a SimVascular results folder (``all_results_NNNNN.vtu`` of svSolver/svPost or
  ``result_NNN.vtu`` of svMultiPhysics, faces from ``mesh-surfaces/*.vtp``), or
  svPost's single multi-step ``.vtu`` (``velocity_04000``, ``pressure_04000``, ...
  arrays in one file, as the Vascular Model Repository ships results), read one
  array at a time from a memory map;
* an OpenFOAM case folder (ASCII, :mod:`pyproteus.flow._openfoam`).

Points and cells are read once; ``fields(k)`` reads step ``k`` only, so a long
series is never loaded as a whole. Only volume cells go to ``cells``; surface
cells carrying tags (Gmsh physical groups, ``CellEntityIds``, ...), SimVascular
face files and OpenFOAM patches become named boundary ``patches`` (used by
:mod:`pyproteus.flow.boundary` for walls, inlets and outlets). Field names are
mapped with :func:`detect_field_names` (auto-detection of common names).

Replaces PROTEUS's external ``vtu2matlab`` conversion step (D-15). Needs the optional
extra ``flow`` (meshio). gzip/lzf-compressed HDF5 work out of the box; blosc/zstd
need ``hdf5plugin``.
"""

from __future__ import annotations

import os
import re
import warnings
import xml.etree.ElementTree as ET
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

Kind = Literal["steady", "mean", "instantaneous", "series"]
_KINDS = ("steady", "mean", "instantaneous", "series")
_XDMF_SUFFIXES = (".xdmf", ".xmf")
#: volume cell types kept in ``FlowSource.cells`` (others are surfaces or lines)
VOLUME_TYPES = frozenset(
    {
        "tetra", "tetra10", "hexahedron", "wedge", "pyramid", "hexahedron20",
        "hexahedron27", "wedge15", "pyramid13", "tetra4",
    }
)  # fmt: skip
#: cell-data arrays that tag surface cells (boundary patches)
_TAG_ARRAYS = ("gmsh:physical", "CellEntityIds", "ModelFaceID", "medit:ref", "cell_tags", "tags")
Patches = dict[str, list[tuple[str, np.ndarray]]]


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


def _build_fields(
    point_data: dict, cell_data: dict, keep: Sequence[int] | None = None
) -> dict[str, FieldData]:
    """Named fields; cell data restricted to the (volume) blocks ``keep``."""
    out: dict[str, FieldData] = {}
    for name, a in point_data.items():
        if name.startswith("gmsh:"):
            continue
        out[name] = FieldData(_shape_values(a), "point")
    for name, blocks in cell_data.items():
        if name.startswith("gmsh:") or name in _TAG_ARRAYS:
            continue
        idx = range(len(blocks)) if keep is None else keep
        arrs = [np.asarray(blocks[i]) for i in idx]
        if not arrs:
            continue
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


def _clean_points(points: Any) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] not in (2, 3):
        raise ValueError(f"points must be (N,2) or (N,3), got {p.shape}")
    if p.shape[1] == 2:
        p = np.concatenate([p, np.zeros((p.shape[0], 1))], axis=1)
    return p


def _clean_mesh(points: Any, cells: Any) -> tuple[np.ndarray, list[tuple[str, np.ndarray]]]:
    p = _clean_points(points)
    blocks = [(str(c.type), np.asarray(c.data, dtype=np.int64)) for c in cells]
    return p, blocks


def _volume_blocks(blocks: list[tuple[str, np.ndarray]]) -> list[int]:
    """Indices of the volume blocks; all blocks when there is no volume cell."""
    vol = [i for i, (t, _) in enumerate(blocks) if t in VOLUME_TYPES]
    return vol if vol else list(range(len(blocks)))


def _tag_patches(
    blocks: list[tuple[str, np.ndarray]], cell_data: dict, field_data: dict, vol: list[int]
) -> tuple[Patches, dict[str, str | None]]:
    """Named patches from tagged surface cells (Gmsh physical groups and the like)."""
    names: dict[int, str] = {}
    for name, val in (field_data or {}).items():
        v = np.asarray(val).ravel()
        if v.size >= 2 and int(v[1]) == 2:  # Gmsh: [tag, dim]
            names[int(v[0])] = str(name)
    patches: Patches = {}
    key = next((k for k in _TAG_ARRAYS if k in cell_data), None)
    for i, (kind, conn) in enumerate(blocks):
        if i in vol or kind not in ("triangle", "quad", "triangle6", "quad8", "quad9"):
            continue
        conn = conn[:, :3] if kind == "triangle6" else conn[:, :4] if kind != "triangle" else conn
        base = "triangle" if kind.startswith("triangle") else "quad"
        if key is None:
            patches.setdefault("surface", []).append((base, conn))
            continue
        tags = np.asarray(cell_data[key][i]).ravel().astype(np.int64)
        for tag in np.unique(tags):
            name = names.get(int(tag), f"{key}={int(tag)}")
            patches.setdefault(name, []).append((base, conn[tags == tag]))
    return patches, {k: _role_hint(k) for k in patches}


def _role_hint(name: str) -> str | None:
    """``"wall"``, ``"inlet"``, ``"outlet"`` from a patch name or type, else ``None``."""
    n = name.lower()
    if "wall" in n:
        return "wall"
    if re.search(r"inlet|inflow", n):
        return "inlet"
    if re.search(r"outlet|outflow", n):
        return "outlet"
    return None


class FlowSource:
    """Points, cells and per-step named fields of a flow solution.

    Do not instantiate directly: use :func:`read_flow_source`. Context manager;
    ``close()`` releases open HDF5 files.
    """

    points: np.ndarray
    cells: list[tuple[str, np.ndarray]]
    times: np.ndarray
    kind: Kind
    #: boundary faces by name, ``[(triangle|quad, (M, 3|4) vertex indices)]``
    patches: Patches
    #: role hint per patch: ``"wall"``, ``"inlet"``, ``"outlet"`` or ``None`` (unknown)
    patch_roles: dict[str, str | None]

    def __init__(
        self,
        points: np.ndarray,
        cells: list[tuple[str, np.ndarray]],
        times: np.ndarray,
        kind: Kind,
        *,
        patches: Patches | None = None,
        patch_roles: dict[str, str | None] | None = None,
        _read_step: Any = None,
        _close: Any = None,
    ) -> None:
        self.points = points
        self.cells = cells
        self.times = np.asarray(times, dtype=np.float64)
        self.kind = kind
        self.patches = dict(patches or {})
        roles = dict(patch_roles or {})
        self.patch_roles = {k: roles.get(k, _role_hint(k)) for k in self.patches}
        self._read_step = _read_step
        self._close = _close

    @property
    def n_steps(self) -> int:
        return int(self.times.size)

    def fields(self, k: int = 0) -> Mapping[str, FieldData]:
        """Named fields of step ``k`` (reads that step only; some readers decode each
        array on first access)."""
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
    points, blocks = _clean_mesh(mesh.points, mesh.cells)
    vol = _volume_blocks(blocks)
    cells = [blocks[i] for i in vol]
    patches, roles = _tag_patches(blocks, mesh.cell_data, mesh.field_data, vol)
    fields = _build_fields(mesh.point_data, mesh.cell_data, vol)
    _check_cell_counts(fields, cells)
    for f in fields.values():
        f.values.flags.writeable = False  # shared between fields() calls
    return FlowSource(
        points,
        cells,
        np.zeros(1),
        _resolve_kind(kind, 1),
        patches=patches,
        patch_roles=roles,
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
        pts, all_blocks = _clean_mesh(points, cells)
        vol = _volume_blocks(all_blocks)
        blocks = [all_blocks[i] for i in vol]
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
        fields = _build_fields(point_data, cell_data, vol)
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


def _snapshot_times(path: str) -> float | None:
    """Time stored in a snapshot's field data (``TimeValue``, ``TIME``), if any."""
    meshio = _import_meshio()
    fd = meshio.read(path).field_data
    for key in ("TimeValue", "TIME", "time", "Time"):
        if key in fd:
            return float(np.asarray(fd[key]).ravel()[0])
    return None


def _open_file_series(
    files: Sequence[str],
    times: Any,
    kind: str | None,
    *,
    patches: Patches | None = None,
    patch_roles: dict[str, str | None] | None = None,
    label: str = "file list",
) -> FlowSource:
    """One snapshot file per step (PVD, list of VTUs, SimVascular); geometry from the first."""
    meshio = _import_meshio()
    files = [os.fspath(f) for f in files]
    if not files:
        raise ValueError(f"{label}: no files")
    for f in files:
        if not os.path.exists(f):
            raise FileNotFoundError(f)
    first = meshio.read(files[0])
    pts, all_blocks = _clean_mesh(first.points, first.cells)
    vol = _volume_blocks(all_blocks)
    blocks = [all_blocks[i] for i in vol]
    if patches is None:
        patches, patch_roles = _tag_patches(all_blocks, first.cell_data, first.field_data, vol)
    if times is None:
        found = [_snapshot_times(f) for f in files] if len(files) > 1 else [0.0]
        if all(t is not None for t in found):
            times = found
        else:
            warnings.warn(
                f"{label}: no time values given or stored; using the step index as time "
                "(pass times= or dt=)",
                stacklevel=3,
            )
            times = np.arange(len(files), dtype=float)
    times = np.asarray(times, dtype=np.float64).ravel()
    if times.size != len(files):
        raise ValueError(f"{label}: {times.size} times for {len(files)} files")
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"{label}: times must be strictly increasing")
    npts = pts.shape[0]

    def read_step(k: int) -> dict[str, FieldData]:
        m = first if k == 0 else meshio.read(files[k])
        if m.points.shape[0] != npts:
            raise ValueError(
                f"{files[k]} has {m.points.shape[0]} points, the first step {npts}: "
                "moving or remeshed geometries are not supported"
            )
        fields = _build_fields(m.point_data, m.cell_data, vol)
        _check_cell_counts(fields, blocks)
        return fields

    return FlowSource(
        pts,
        blocks,
        times,
        _resolve_kind(kind, len(files)),
        patches=patches,
        patch_roles=patch_roles,
        _read_step=read_step,
    )


def _open_pvd(path: str, kind: str | None, part: int | None) -> FlowSource:
    root = ET.parse(path).getroot()
    sets = root.findall(".//DataSet")
    if not sets:
        raise ValueError(f"{path} has no DataSet entries")
    parts = sorted({int(d.get("part", "0")) for d in sets})
    if part is None:
        if len(parts) > 1:
            raise ValueError(f"{path} has several parts {parts}: pass part=")
        part = parts[0]
    base = Path(path).parent
    entries = sorted(
        (float(d.get("timestep", "0")), str(base / d.get("file", "")))
        for d in sets
        if int(d.get("part", "0")) == part
    )
    for _, f in entries:
        if f.lower().endswith((".vtm", ".vtmb", ".pvtu")):
            raise ValueError(
                f"{f}: multiblock/parallel VTK files are not supported; merge them into one "
                "VTU per step (ParaView: Merge Blocks, Save Data)"
            )
    return _open_file_series(
        [f for _, f in entries], [t for t, _ in entries], kind, label=os.path.basename(path)
    )


# ------------------------------------------------------------------ SimVascular

_SV_PREFIXES = ("all_results_", "result_", "results_", "all_results.", "restart_")


def _sv_time_step(folder: Path) -> float | None:
    """Solver time step from ``solver.inp`` (svSolver) or the solver XML (svMultiPhysics)."""
    for d in (folder, folder.parent, folder.parent.parent):
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.inp")):
            m = re.search(r"Time Step Size\s*:\s*([0-9.eE+\-]+)", f.read_text(errors="ignore"))
            if m:
                return float(m.group(1))
        for f in sorted(d.glob("*.xml")):
            m = re.search(
                r"<Time_step_size>\s*([0-9.eE+\-]+)\s*</Time_step_size>",
                f.read_text(errors="ignore"),
            )
            if m:
                return float(m.group(1))
    return None


def _sv_surfaces_dir(folder: Path) -> Path | None:
    for d in (folder, folder.parent, folder.parent.parent):
        for cand in (d / "mesh-surfaces", d / "mesh-complete" / "mesh-surfaces"):
            if cand.is_dir():
                return cand
        if d.is_dir():
            hits = sorted(d.glob("*/mesh-complete/mesh-surfaces")) + sorted(
                d.glob("*/mesh-surfaces")
            )
            if hits:
                return hits[0]
    return None


def _sv_patches(
    surfaces: Path, global_ids: np.ndarray | None, n_points: int | None = None
) -> Patches:
    """Faces of ``mesh-surfaces/*.vtp`` in volume vertex indices (via ``GlobalNodeID``)."""
    from pyproteus.flow._vtkxml import read_vtp

    if global_ids is not None:
        gid = np.asarray(global_ids).astype(np.int64).ravel()
        if gid.min() < 0:
            raise ValueError("negative GlobalNodeID in the volume mesh")
        inv = np.full(int(gid.max()) + 1, -1, dtype=np.int64)
        inv[gid] = np.arange(gid.size)
    patches: Patches = {}
    for f in sorted(surfaces.glob("*.vtp")):
        d = read_vtp(f)
        if "GlobalNodeID" not in d["point_data"]:
            raise ValueError(f"{f} has no GlobalNodeID point array")
        ids = np.asarray(d["point_data"]["GlobalNodeID"]).astype(np.int64).ravel()
        if global_ids is not None:
            ok = (ids >= 0) & (ids < inv.size)
            local = np.where(ok, inv[np.where(ok, ids, 0)], -1)
        else:
            local = ids - 1  # 1-based node numbers
        if np.any(local < 0) or (n_points is not None and np.any(local >= n_points)):
            raise ValueError(f"{f}: GlobalNodeID values not found in the volume mesh")
        blocks = [(t, local[c]) for t, c in d["faces"] if t in ("triangle", "quad")]
        if blocks:
            patches[f.stem] = blocks
    return patches


_STEP_ARRAY = re.compile(r"(.+?)_(\d+)$")
_HEADER_TAG = re.compile(rb"<(/?)(PointData|CellData|Piece|AppendedData|DataArray)\b([^>]*)>")


def _multistep_names(
    arrays: Sequence[tuple[str, int]], label: str = "file"
) -> dict[int, dict[str, str]]:
    """``{step: {base name: array name}}`` of svPost-style ``<base>_<digits>`` arrays.

    ``arrays`` are ``(name, number of components)``. A base counts when stored at two
    or more steps; the file is a series only if one such base is a 3-vector (a
    velocity), so split components (``Velocity_0``, ``Velocity_1``, ``Velocity_2``) or
    region arrays (``Material_1``, ``Material_2``) are not taken for steps. Steps
    missing a base are dropped with a warning; two arrays with the same base and step
    number (``velocity_4000``, ``velocity_04000``) raise.
    """
    by_base: dict[str, dict[int, str]] = {}
    ncomp: dict[str, set[int]] = {}
    for n, nc in arrays:
        m = _STEP_ARRAY.fullmatch(n)
        if not m:
            continue
        base, k = m.group(1), int(m.group(2))
        per = by_base.setdefault(base, {})
        if k in per:
            raise ValueError(f"{label}: arrays {per[k]!r} and {n!r} have the same step {k}")
        per[k] = n
        ncomp.setdefault(base, set()).add(int(nc))
    bases = {b: per for b, per in by_base.items() if len(per) >= 2}
    if not any(ncomp[b] == {3} for b in bases):
        return {}
    every = set.intersection(*(set(per) for per in bases.values()))
    union = set.union(*(set(per) for per in bases.values()))
    if every != union:
        warnings.warn(
            f"{label}: steps {sorted(union - every)} lack some of the arrays "
            f"{sorted(bases)}; they are skipped",
            stacklevel=4,
        )
    return {k: {b: per[k] for b, per in bases.items()} for k in sorted(every)}


def _all_step_arrays(names: Sequence[str]) -> list[list[str]]:
    """Names of every ``<base>_<digits>`` array whose base occurs at two or more steps
    (also at steps skipped by :func:`_multistep_names`: not static fields)."""
    by_base: dict[str, list[str]] = {}
    for n in names:
        m = _STEP_ARRAY.fullmatch(n)
        if m:
            by_base.setdefault(m.group(1), []).append(n)
    return [v for v in by_base.values() if len(v) >= 2]


def _vtu_header_arrays(path: str | os.PathLike[str]) -> list[tuple[str, int]] | None:
    """``(name, components)`` of the point and cell arrays of a VTK XML
    ``UnstructuredGrid``, from its tags only: streamed in 1 MB chunks up to the
    appended data (or the end of the piece for inline data), never decoded or
    XML-parsed. ``None`` if not one."""
    out: list[tuple[str, int]] = []
    section: bytes | None = None
    buf = b""
    first = True
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if first:
                if (
                    b"<VTKFile" not in chunk[:4096]
                    or b'type="UnstructuredGrid"' not in chunk[:4096]
                ):
                    return None
                first = False
            buf += chunk
            last = 0
            for m in _HEADER_TAG.finditer(buf):
                close, tag, attrs = m.groups()
                last = m.end()
                if (tag == b"AppendedData" and not close) or (tag == b"Piece" and close):
                    return out
                if tag in (b"PointData", b"CellData"):
                    section = None if close else tag
                elif tag == b"DataArray" and section is not None:
                    name = re.search(rb'Name="([^"]*)"', attrs)
                    nc = re.search(rb'NumberOfComponents="(\d+)"', attrs)
                    out.append(
                        (name.group(1).decode() if name else "", int(nc.group(1)) if nc else 1)
                    )
            if not chunk:
                return out
            buf = buf[max(last, len(buf) - 4096) :]  # a tag may straddle the chunks


def is_multistep_vtu(path: str | os.PathLike[str]) -> bool:
    """Whether a ``.vtu`` holds several steps as svPost ``<name>_<step>`` arrays
    (see :func:`_multistep_names`); reads the tags only."""
    try:
        arrays = _vtu_header_arrays(path)
    except OSError:
        return False
    if not arrays:
        return False
    return len(_multistep_names(arrays, os.fspath(path))) >= 2


class _LazyFields(Mapping[str, FieldData]):
    """Fields of one step, each array decoded on first access."""

    def __init__(self, load: dict[str, Any]) -> None:
        self._load, self._done = load, {}

    def __getitem__(self, name: str) -> FieldData:
        if name not in self._done:
            self._done[name] = self._load[name]()
        return self._done[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._load)

    def __len__(self) -> int:
        return len(self._load)


def _open_multistep_vtu(
    path: Path,
    kind: str | None,
    dt: float | None,
    times: Any,
    surfaces: str | os.PathLike[str] | None,
    stacklevel: int = 3,
) -> FlowSource:
    """svPost's multi-step ``.vtu``: geometry once, step arrays decoded on demand.

    Step ``k`` holds the ``<base>_<step>`` arrays under their base names
    (``velocity``, ``pressure``, ``vWSS``, ...) plus the arrays without a step suffix,
    unchanged at every step (``GlobalNodeID`` and other point arrays, cell arrays but
    ``GlobalElementID``). Time = step number × ``dt`` (``dt`` from the argument or a
    ``solver.inp`` next to the file). The fields of the last two steps read are kept
    (each array is decoded once per step).
    """
    from pyproteus.flow._vtkxml import LazyVTU

    f = LazyVTU(path)
    try:
        pts = _clean_points(f.points())
        all_blocks = f.cells()
        pnames, cnames = f.point_names, f.cell_names
        label = os.fspath(path)
        both = _multistep_names(
            [(n, f.n_components(n, "point")) for n in pnames]
            + [(n, f.n_components(n, "cell")) for n in cnames],
            label,
        )
        pset = set(pnames)
        psteps = {k: {b: n for b, n in d.items() if n in pset} for k, d in both.items()}
        csteps = {k: {b: n for b, n in d.items() if n not in pset} for k, d in both.items()}
        numbers = sorted(both)
        if len(numbers) < 2:
            raise ValueError(f"{path}: no multi-step <name>_<step> arrays with a vector field")
        stepped = {n for g in (*_all_step_arrays(pnames), *_all_step_arrays(cnames)) for n in g}
        static_p = [n for n in pnames if n not in stepped]
        static_c = [n for n in cnames if n not in stepped]
        vol = _volume_blocks(all_blocks)
        blocks = [all_blocks[i] for i in vol]
        sizes = np.array([len(c) for _, c in all_blocks])
        cell_sel = np.concatenate(
            [np.arange(sizes[:i].sum(), sizes[: i + 1].sum()) for i in vol]
        ) if len(vol) < len(all_blocks) else None  # fmt: skip
        if times is None:
            if dt is None:
                dt = _sv_time_step(path.parent)
            if dt is None:
                warnings.warn(
                    f"{path}: solver time step not found (solver.inp next to the file); "
                    "time = step number (pass dt=)",
                    stacklevel=stacklevel,
                )
                dt = 1.0
            times = np.array(numbers, dtype=float) * float(dt)
        times = np.asarray(times, dtype=np.float64).ravel()
        if times.size != len(numbers):
            raise ValueError(f"{path}: {times.size} times for {len(numbers)} stored steps")
        if np.any(np.diff(times) <= 0):
            raise ValueError(f"{path}: times must be strictly increasing")
        sdir = Path(surfaces) if surfaces is not None else _sv_surfaces_dir(path.parent)
        patches: Patches | None = None
        if sdir is not None:
            gid = f.point_array("GlobalNodeID") if "GlobalNodeID" in pnames else None
            patches = _sv_patches(sdir, gid, pts.shape[0])
        if patches is None:
            patches = {}
    except Exception:
        f.close()
        raise

    def point(name: str) -> Any:
        return lambda: FieldData(_shape_values(f.point_array(name)), "point")

    def cell(name: str) -> Any:
        def get() -> FieldData:
            a = f.cell_array(name)
            return FieldData(_shape_values(a if cell_sel is None else a[cell_sel]), "cell")

        return get

    recent: dict[int, _LazyFields] = {}

    def read_step(k: int) -> Mapping[str, FieldData]:
        if k in recent:
            return recent[k]
        n = numbers[k]
        load: dict[str, Any] = {name: point(name) for name in static_p}
        load.update({name: cell(name) for name in static_c if name != "GlobalElementID"})
        load.update({base: point(a) for base, a in psteps.get(n, {}).items()})
        load.update({base: cell(a) for base, a in csteps.get(n, {}).items()})
        out = _LazyFields(load)
        recent[k] = out
        while len(recent) > 2:
            recent.pop(next(iter(recent)))
        return out

    return FlowSource(
        pts,
        blocks,
        times,
        _resolve_kind(kind, len(numbers)),
        patches=patches,
        _read_step=read_step,
        _close=f.close,
    )


def _open_simvascular(
    folder: Path,
    kind: str | None,
    dt: float | None,
    times: Any,
    surfaces: str | os.PathLike[str] | None,
) -> FlowSource:
    meshio = _import_meshio()
    groups: dict[str, list[tuple[int, Path]]] = {}
    for f in folder.glob("*.vtu"):
        m = re.fullmatch(r"(.*?)(\d+)\.vtu", f.name)
        if m:
            groups.setdefault(m.group(1), []).append((int(m.group(2)), f))
    if not groups:
        single = sorted(folder.glob("*.vtu"))
        multi = [f for f in single if is_multistep_vtu(f)]
        if len(multi) == 1:
            return _open_multistep_vtu(multi[0], kind, dt, times, surfaces, stacklevel=4)
        if len(multi) > 1:
            raise ValueError(
                f"{folder}: several multi-step .vtu files {[f.name for f in multi]}; pass one file"
            )
        raise ValueError(f"{folder}: no numbered .vtu result files")
    prefix = next((p for p in _SV_PREFIXES if p in groups), None)
    if prefix is None:
        if len(groups) > 1:
            raise ValueError(f"{folder}: several result series {sorted(groups)}; pass the files")
        prefix = next(iter(groups))
    steps = sorted(groups[prefix])
    if times is None:
        if dt is None:
            dt = _sv_time_step(folder)
        if dt is None:
            warnings.warn(
                f"{folder}: solver time step not found (solver.inp / solver XML); "
                "time = step number (pass dt=)",
                stacklevel=3,
            )
            dt = 1.0
        times = np.array([n for n, _ in steps], dtype=float) * float(dt)
    sdir = Path(surfaces) if surfaces is not None else _sv_surfaces_dir(folder)
    patches: Patches | None = None
    if sdir is not None:
        first = meshio.read(steps[0][1])
        patches = _sv_patches(sdir, first.point_data.get("GlobalNodeID"), len(first.points))
    return _open_file_series([f for _, f in steps], times, kind, patches=patches, label=str(folder))


# ------------------------------------------------------------------ OpenFOAM


def _open_openfoam(case: Path, kind: str | None, times: Any) -> FlowSource:
    from pyproteus.flow import _openfoam as of

    mesh = of.read_openfoam_mesh(case)
    dirs = of.openfoam_times(case, "U")
    if not dirs:
        raise ValueError(f"{case}: no time directory with a U field")
    if times is None and len(dirs) > 1 and dirs[0][0] == 0.0:
        dirs = dirs[1:]  # 0/ holds initial/boundary conditions, not a solution
    if times is not None:
        want = np.asarray(times, dtype=float).ravel()
        dirs = [d for d in dirs if np.any(np.isclose(d[0], want, rtol=1e-9, atol=0))]
        if len(dirs) != want.size:
            raise ValueError(f"{case}: not all requested times exist")
    order, n_cells = mesh["cell_order"], mesh["n_cells"]
    names_cache: dict[int, list[str]] = {}

    def read_step(k: int) -> dict[str, FieldData]:
        d = dirs[k][1]
        if k not in names_cache:
            names_cache[k] = sorted(
                {f.name.removesuffix(".gz") for f in d.iterdir() if f.is_file()}
            )
        out: dict[str, FieldData] = {}
        for name in names_cache[k]:
            if k == 0 and name == "p" and of.is_kinematic_pressure(d / name):
                warnings.warn(
                    f"{d / name} is kinematic pressure p/rho (m^2/s^2): set "
                    "Placement(pressure_scale=rho) to get Pa",
                    stacklevel=2,
                )
            try:
                v = of.read_internal_field(d / name, n_cells)
            except (ValueError, FileNotFoundError):
                continue  # not a volume field (uniform/ functionObject output)
            out[name] = FieldData(_shape_values(v[order]), "cell")
        return out

    return FlowSource(
        mesh["points"],
        mesh["cells"],
        np.array([t for t, _ in dirs]),
        _resolve_kind(kind, len(dirs)),
        patches=mesh["patches"],
        patch_roles={
            k: ("wall" if t == "wall" else _role_hint(k)) for k, t in mesh["patch_types"].items()
        },
        _read_step=read_step,
    )


def read_flow_source(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    kind: str | None = None,
    *,
    times: Any = None,
    dt: float | None = None,
    surfaces: str | os.PathLike[str] | None = None,
    part: int | None = None,
) -> FlowSource:
    """Open a flow solution.

    ``path`` is

    * a file: ``.xdmf``/``.xmf`` temporal collections are read lazily, one step per
      ``fields(k)``; ``.pvd`` collections one file per step; everything else meshio
      reads (VTU, VTK, Gmsh ``.msh``, ...) is a single snapshot;
    * a list of snapshot files, one per step (``times`` from the argument, from
      ``dt``, from the files' ``TimeValue`` field data, else the step index with a
      warning);
    * a folder: an OpenFOAM case (``constant/polyMesh``) or a SimVascular results
      folder (numbered ``.vtu``; time step from ``dt``, ``solver.inp`` or the
      svMultiPhysics XML; faces from ``surfaces`` or a ``mesh-surfaces`` folder
      found next to it).
    * svPost's multi-step ``.vtu`` (``<name>_<step>`` arrays, e.g. Vascular Model
      Repository results): ``dt`` (or a ``solver.inp`` next to it) gives the
      times, ``surfaces`` the ``mesh-surfaces`` folder; arrays are decoded one at
      a time from a memory map.

    ``kind`` defaults to ``"steady"`` for one step and ``"series"`` for several;
    pass ``"mean"`` or ``"instantaneous"`` to label a single snapshot. ``part``
    selects the part of a multi-part ``.pvd``.
    """
    if dt is not None and times is not None:
        raise ValueError("give times or dt, not both")
    if not isinstance(path, (str, os.PathLike)):
        files = [os.fspath(f) for f in path]
        if times is None and dt is not None:
            times = np.arange(len(files)) * float(dt)
        return _open_file_series(files, times, kind)
    p = os.fspath(path)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    if os.path.isdir(p):
        from pyproteus.flow._openfoam import is_openfoam_case

        if is_openfoam_case(p):
            if dt is not None:
                raise ValueError("OpenFOAM times come from the time directories; dt is not used")
            return _open_openfoam(Path(p), kind, times)
        return _open_simvascular(Path(p), kind, dt, times, surfaces)
    if p.lower().endswith(".pvd"):
        return _open_pvd(p, kind, part)
    if p.lower().endswith(".vtu") and is_multistep_vtu(p):
        return _open_multistep_vtu(Path(p), kind, dt, times, surfaces)
    if p.lower().endswith(_XDMF_SUFFIXES):
        src = _open_xdmf_series(p, kind)
        if src is not None:
            return src
    return _open_snapshot(p, kind)


# ------------------------------------------------------------------ field names

#: auto-detected names, in order of preference (matched case-insensitively)
VELOCITY_NAMES = ("velocity", "u", "vel", "velocities", "v", "flow_velocity", "velocity_field")
PRESSURE_NAMES = ("pressure", "p", "pres", "press", "static_pressure")
_COMPONENT_SUFFIXES = (
    ("u", "v", "w"),
    ("ux", "uy", "uz"),
    ("vx", "vy", "vz"),
    ("velocity_x", "velocity_y", "velocity_z"),
    ("velocity_0", "velocity_1", "velocity_2"),
    ("velocity:0", "velocity:1", "velocity:2"),
    ("u_x", "u_y", "u_z"),
)


@dataclass(frozen=True)
class FieldMap:
    """Which file fields hold the velocity and the (optional) pressure.

    ``velocity`` is a vector field name or three scalar names; ``pressure`` a
    scalar name or ``None`` (no pressure).
    """

    velocity: str | tuple[str, str, str]
    pressure: str | None = None

    def velocity_data(self, fields: Mapping[str, FieldData]) -> FieldData:
        if isinstance(self.velocity, str):
            f = fields[self.velocity]
            if f.values.ndim != 2 or f.values.shape[1] != 3:
                raise ValueError(f"velocity {self.velocity!r} is not a 3-vector field")
            return f
        comps = [fields[n] for n in self.velocity]
        if len({c.center for c in comps}) != 1:
            raise ValueError("velocity components have different centres")
        return FieldData(np.stack([c.values for c in comps], axis=1), comps[0].center)

    def pressure_data(self, fields: Mapping[str, FieldData]) -> FieldData | None:
        if self.pressure is None:
            return None
        f = fields[self.pressure]
        if f.values.ndim != 1:
            raise ValueError(f"pressure {self.pressure!r} is not a scalar field")
        return f


def detect_field_names(
    fields: Mapping[str, FieldData],
    velocity: str | Sequence[str] | None = None,
    pressure: str | bool | None = None,
) -> FieldMap:
    """Field mapping: given names are checked, missing ones auto-detected.

    ``pressure=False`` ignores any pressure field; ``None`` auto-detects it
    (optional: no error if none is found).
    """
    lower = {k.lower(): k for k in fields}

    def pick(cands: Sequence[str], want_vec: bool) -> str | None:
        for c in cands:
            k = lower.get(c)
            if k is None:
                continue
            nd = fields[k].values.ndim
            if (want_vec and nd == 2 and fields[k].values.shape[1] == 3) or (
                not want_vec and nd == 1
            ):
                return k
        return None

    if velocity is None:
        vel: str | tuple[str, str, str] | None = pick(VELOCITY_NAMES, True)
        if vel is None:
            for trip in _COMPONENT_SUFFIXES:
                if all(c in lower and fields[lower[c]].values.ndim == 1 for c in trip):
                    vel = tuple(lower[c] for c in trip)  # type: ignore[assignment]
                    break
        if vel is None:
            raise KeyError(f"no velocity field found; available: {sorted(fields)} (pass velocity=)")
    elif isinstance(velocity, str):
        if velocity not in fields:
            raise KeyError(f"field {velocity!r} not found; available: {sorted(fields)}")
        vel = velocity
    else:
        names = tuple(velocity)
        if len(names) != 3 or any(n not in fields for n in names):
            raise KeyError(f"velocity components {names} not all found in {sorted(fields)}")
        vel = names  # type: ignore[assignment]
    if pressure is False:
        pres = None
    elif pressure is None or pressure is True:
        pres = pick(PRESSURE_NAMES, False)
        if pressure is True and pres is None:
            raise KeyError(f"no pressure field found; available: {sorted(fields)}")
    else:
        if pressure not in fields:
            raise KeyError(f"field {pressure!r} not found; available: {sorted(fields)}")
        pres = str(pressure)
    fm = FieldMap(vel, pres)
    fm.velocity_data(fields)  # validate shapes
    fm.pressure_data(fields)
    return fm
