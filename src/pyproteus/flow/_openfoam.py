"""OpenFOAM case reader (ASCII ``polyMesh`` and volume fields), no OpenFOAM or VTK needed.

Reads ``constant/polyMesh/{points,faces,owner,neighbour,boundary}`` (plain or
``.gz``) and the internal field of named volume fields (``U``, ``p``, ...) in
the time directories. OpenFOAM stores cells as lists of faces; each cell is
rebuilt as a ``tetra``, ``hexahedron``, ``wedge`` or ``pyramid`` from its face
shapes (general polyhedra raise ``ValueError``: D-33). Fields are cell data
(finite volume). Boundary patches come from ``boundary`` with their names and
types (``wall``, ``patch``, ...).

Binary-format cases raise with a hint (``foamFormatConvert -ascii``, or
``foamToVTK`` and read the VTU/PVD output). Written from the OpenFOAM user
guide's description of the file format.
"""

from __future__ import annotations

import gzip
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)


def _read_text(path: Path) -> str:
    if path.exists():
        data = path.read_bytes()
    elif path.with_name(path.name + ".gz").exists():
        data = gzip.decompress(path.with_name(path.name + ".gz").read_bytes())
    else:
        raise FileNotFoundError(str(path))
    text = data.decode("latin-1")
    head = re.search(r"FoamFile\s*\{(.*?)\}", text, re.S)
    if head and re.search(r"format\s+binary", head.group(1)):
        raise ValueError(
            f"{path} is in OpenFOAM binary format, which pyproteus does not read: convert the "
            "case with `foamFormatConvert -ascii`, or export it with `foamToVTK` and read the "
            "VTU files"
        )
    text = _COMMENT.sub(" ", text)
    if head:
        text = text[text.find("}", text.find("FoamFile")) + 1 :]
    return text


def _list_body(text: str, start: int = 0) -> tuple[int, str, int]:
    """Count, body between the outer parentheses, and the end index of the first list."""
    m = re.compile(r"(\d+)\s*\(").search(text, start)
    if m is None:
        raise ValueError("no OpenFOAM list found")
    n = int(m.group(1))
    depth, i = 0, m.end() - 1
    for j in range(i, len(text)):
        c = text[j]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return n, text[i + 1 : j], j + 1
    raise ValueError("unbalanced parentheses in an OpenFOAM list")


def _numbers(body: str, dtype: Any) -> np.ndarray:
    return np.array(body.replace("(", " ").replace(")", " ").split(), dtype=dtype)


def _read_points(path: Path) -> np.ndarray:
    n, body, _ = _list_body(_read_text(path))
    return _numbers(body, np.float64).reshape(n, 3)


def _read_labels(path: Path) -> np.ndarray:
    n, body, _ = _list_body(_read_text(path))
    a = _numbers(body, np.int64)
    if a.size != n:
        raise ValueError(f"{path}: expected {n} labels, got {a.size}")
    return a


def _read_faces(path: Path) -> list[np.ndarray]:
    text = _read_text(path)
    if re.search(r"class\s+faceCompactList", _read_head(path)):
        n_off, body, end = _list_body(text)
        offsets = _numbers(body, np.int64)
        _, body2, _ = _list_body(text, end)
        labels = _numbers(body2, np.int64)
        return [labels[offsets[k] : offsets[k + 1]] for k in range(n_off - 1)]
    n, body, _ = _list_body(text)
    tok = _numbers(body, np.int64)
    faces, pos = [], 0
    for _ in range(n):
        k = int(tok[pos])
        faces.append(tok[pos + 1 : pos + 1 + k])
        pos += 1 + k
    return faces


def _read_head(path: Path) -> str:
    p = path if path.exists() else path.with_name(path.name + ".gz")
    raw = p.read_bytes()
    if p.suffix == ".gz":
        raw = gzip.decompress(raw)
    m = re.search(rb"FoamFile\s*\{(.*?)\}", raw, re.S)
    return m.group(1).decode("latin-1") if m else ""


def _read_boundary(path: Path) -> list[dict[str, Any]]:
    text = _read_text(path)
    _, body, _ = _list_body(text)
    out = []
    for m in re.finditer(r"([\w.:\-]+)\s*\{([^{}]*)\}", body):
        entries = dict(re.findall(r"(\w+)\s+([^;]+);", m.group(2)))
        out.append(
            {
                "name": m.group(1),
                "type": entries.get("type", "patch").strip(),
                "nFaces": int(entries["nFaces"]),
                "startFace": int(entries["startFace"]),
            }
        )
    return out


def read_internal_field(path: Path, n_cells: int) -> np.ndarray:
    """Internal field of a volume field file: ``(n_cells,)`` or ``(n_cells, k)``."""
    text = _read_text(path)
    m = re.search(r"internalField\s+(uniform|nonuniform)", text)
    if m is None:
        raise ValueError(f"{path} has no internalField")
    rest = text[m.end() :]
    if m.group(1) == "uniform":
        val = rest[: rest.find(";")]
        v = _numbers(val, np.float64)
        return np.tile(v, (n_cells, 1)) if v.size > 1 else np.full(n_cells, float(v[0]))
    n, body, _ = _list_body(rest)
    v = _numbers(body, np.float64)
    if n != n_cells:
        raise ValueError(f"{path}: {n} values for {n_cells} cells")
    return v.reshape(n_cells, -1) if v.size != n_cells else v


def _top(base: list[int], adj: dict[int, set[int]]) -> list[int] | None:
    """Vertex across the side edge from each base vertex (hexahedron, wedge)."""
    bset = set(base)
    top = []
    for v in base:
        other = adj[v] - bset
        if len(other) != 1:
            return None
        top.append(next(iter(other)))
    return top


def _cell_shape(faces: list[np.ndarray]) -> tuple[str, list[int]] | None:
    """VTK cell type and node order of a cell given as faces, or ``None`` (polyhedron)."""
    sizes = sorted(len(f) for f in faces)
    adj: dict[int, set[int]] = {}
    for f in faces:
        k = len(f)
        for i in range(k):
            a, b = int(f[i]), int(f[(i + 1) % k])
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
    if sizes == [3, 3, 3, 3]:
        base = [int(v) for v in faces[0]]
        apex = next(iter(set(adj) - set(base)))
        return "tetra", [*base, apex]
    if sizes == [4, 4, 4, 4, 4, 4]:
        base = [int(v) for v in faces[0]]
        top = _top(base, adj)
        return None if top is None else ("hexahedron", base + top)
    if sizes == [3, 3, 4, 4, 4]:
        base = [int(v) for v in next(f for f in faces if len(f) == 3)]
        top = _top(base, adj)
        return None if top is None else ("wedge", base + top)
    if sizes == [3, 3, 3, 3, 4]:
        base = [int(v) for v in next(f for f in faces if len(f) == 4)]
        apex = next(iter(set(adj) - set(base)))
        return "pyramid", [*base, apex]
    return None


def read_openfoam_mesh(case: str | os.PathLike[str]) -> dict[str, Any]:
    """Points, cells (VTK types, block order), boundary patches of an OpenFOAM case.

    ``cell_order`` maps the returned cell order (blocks) to OpenFOAM cell labels,
    so a field ``f`` (in OpenFOAM order) becomes ``f[cell_order]``.
    """
    mesh_dir = Path(case) / "constant" / "polyMesh"
    points = _read_points(mesh_dir / "points")
    faces = _read_faces(mesh_dir / "faces")
    owner = _read_labels(mesh_dir / "owner")
    neighbour = _read_labels(mesh_dir / "neighbour")
    n_cells = int(max(owner.max(), neighbour.max() if neighbour.size else -1)) + 1
    # faces of each cell (CSR)
    fid = np.concatenate([np.arange(owner.size), np.arange(neighbour.size)])
    cid = np.concatenate([owner, neighbour])
    order = np.argsort(cid, kind="stable")
    fid, cid = fid[order], cid[order]
    start = np.searchsorted(cid, np.arange(n_cells + 1))
    kinds: list[str] = []
    conns: list[list[int]] = []
    for c in range(n_cells):
        shape = _cell_shape([faces[f] for f in fid[start[c] : start[c + 1]]])
        if shape is None:
            raise ValueError(
                f"OpenFOAM cell {c} is a general polyhedron, which is not supported (D-33); "
                "use a mesh of tetrahedra, hexahedra, prisms and pyramids"
            )
        kinds.append(shape[0])
        conns.append(shape[1])
    kinds_a = np.array(kinds)
    cells, cell_order = [], []
    for kind in ("tetra", "hexahedron", "wedge", "pyramid"):
        sel = np.flatnonzero(kinds_a == kind)
        if sel.size:
            cells.append((kind, np.array([conns[i] for i in sel], dtype=np.int64)))
            cell_order.append(sel)
    patches, patch_types = {}, {}
    for b in _read_boundary(mesh_dir / "boundary"):
        if b["nFaces"] == 0:
            continue
        fl = faces[b["startFace"] : b["startFace"] + b["nFaces"]]
        blocks = []
        for k, name in ((3, "triangle"), (4, "quad")):
            sel = [f for f in fl if len(f) == k]
            if sel:
                blocks.append((name, np.array(sel, dtype=np.int64)))
        if sum(len(c) for _, c in blocks) != len(fl):
            raise ValueError(f"patch {b['name']!r} has polygonal faces (polyhedral mesh)")
        patches[b["name"]] = blocks
        patch_types[b["name"]] = b["type"]
    return {
        "points": points,
        "cells": cells,
        "cell_order": np.concatenate(cell_order),
        "n_cells": n_cells,
        "patches": patches,
        "patch_types": patch_types,
    }


def openfoam_times(case: str | os.PathLike[str], field: str) -> list[tuple[float, Path]]:
    """``(time, directory)`` of the time directories holding ``field``, sorted by time."""
    out = []
    for d in Path(case).iterdir():
        if not d.is_dir():
            continue
        try:
            t = float(d.name)
        except ValueError:
            continue
        if (d / field).exists() or (d / (field + ".gz")).exists():
            out.append((t, d))
    out.sort(key=lambda x: x[0])
    return out


def is_kinematic_pressure(path: Path) -> bool:
    """The field's ``dimensions`` are m²/s² (incompressible solvers store p/ρ)."""
    try:
        text = _read_text(path)
    except (ValueError, FileNotFoundError):
        return False
    m = re.search(r"dimensions\s*\[([^\]]*)\]", text)
    if m is None:
        return False
    d = m.group(1).split()
    return len(d) >= 3 and [float(x) for x in d[:3]] == [0.0, 2.0, -2.0]


def is_openfoam_case(path: str | os.PathLike[str]) -> bool:
    p = Path(path)
    return p.is_dir() and (p / "constant" / "polyMesh").is_dir()
