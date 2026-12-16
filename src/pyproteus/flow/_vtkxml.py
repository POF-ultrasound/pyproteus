"""Minimal VTK XML readers: ``PolyData`` (``.vtp``) and a lazy ``UnstructuredGrid``.

meshio reads ``.vtu`` but not ``.vtp``; SimVascular stores its mesh faces
(``mesh-complete/mesh-surfaces/*.vtp``) as PolyData with a ``GlobalNodeID``
point array that maps them onto the volume mesh. :class:`LazyVTU` reads one
``.vtu`` array at a time from a memory map: svPost's multi-step output (one file
with ``velocity_04000``, ``velocity_04050``, ... arrays) is not loaded whole.
These readers cover ``ascii``, inline ``binary`` (base64) and ``appended`` (raw
or base64) data arrays, ``UInt32``/``UInt64`` headers, zlib or lzma compression,
either byte order. Written from the VTK file-format documentation.
"""

from __future__ import annotations

import base64
import contextlib
import lzma
import mmap
import os
import xml.etree.ElementTree as ET
import zlib
from typing import Any

import numpy as np

_TYPES = {
    "Int8": "i1",
    "UInt8": "u1",
    "Int16": "i2",
    "UInt16": "u2",
    "Int32": "i4",
    "UInt32": "u4",
    "Int64": "i8",
    "UInt64": "u8",
    "Float32": "f4",
    "Float64": "f8",
}


def _b64size(n: int) -> int:
    """Length of the base64 encoding of ``n`` bytes."""
    return 4 * ((n + 2) // 3)


class _Decoder:
    def __init__(self, root: ET.Element, appended: bytes | None, appended_b64: bool) -> None:
        bo = root.get("byte_order", "LittleEndian")
        self.endian = "<" if bo == "LittleEndian" else ">"
        self.header = np.dtype(self.endian + _TYPES[root.get("header_type", "UInt32")])
        comp = root.get("compressor")
        if comp is None:
            self.decompress = None
        elif comp == "vtkZLibDataCompressor":
            self.decompress = zlib.decompress
        elif comp == "vtkLZMADataCompressor":
            self.decompress = lzma.decompress
        else:
            raise ValueError(f"VTK compressor {comp!r} is not supported (zlib and lzma are)")
        self.appended, self.appended_b64 = appended, appended_b64

    def array(self, el: ET.Element) -> np.ndarray:
        dtype = np.dtype(self.endian + _TYPES[el.get("type", "Float32")])
        ncomp = int(el.get("NumberOfComponents", "1"))
        fmt = el.get("format", "ascii")
        if fmt == "ascii":
            a = np.array((el.text or "").split(), dtype=dtype.newbyteorder("="))
        elif fmt == "binary":
            a = self._binary((el.text or "").strip().encode(), dtype, b64=True)
        elif fmt == "appended":
            if self.appended is None:
                raise ValueError("data array refers to appended data, but the file has none")
            off = int(el.get("offset", "0"))
            a = self._binary(self.appended[off:], dtype, b64=self.appended_b64)
        else:
            raise ValueError(f"unknown DataArray format {fmt!r}")
        a = a.astype(dtype.newbyteorder("="), copy=False)
        return a.reshape(-1, ncomp) if ncomp > 1 else a

    def _binary(self, data: bytes, dtype: np.dtype, b64: bool) -> np.ndarray:
        hs = self.header.itemsize
        if self.decompress is None:
            if b64:
                raw = base64.b64decode(data[: _b64size(hs)])
                n = int(np.frombuffer(raw[:hs], self.header)[0])
                raw = base64.b64decode(data[: _b64size(hs + n)])[hs : hs + n]
            else:
                n = int(np.frombuffer(data[:hs], self.header)[0])
                raw = bytes(data[hs : hs + n])  # a copy: ``data`` may be a memory map
            return np.frombuffer(raw, dtype)
        # compressed: [nblocks, block size, last block size, sizes...] then the blocks
        first = base64.b64decode(data[: _b64size(3 * hs)]) if b64 else data[: 3 * hs]
        nblocks = int(np.frombuffer(first[:hs], self.header)[0])
        head_len = (3 + nblocks) * hs
        head = base64.b64decode(data[: _b64size(head_len)]) if b64 else data[:head_len]
        sizes = np.frombuffer(head[3 * hs : head_len], self.header).astype(np.int64)
        total = int(sizes.sum())
        if b64:  # header and blocks are encoded separately
            hb = _b64size(head_len)
            body = base64.b64decode(data[hb : hb + _b64size(total)])
        else:
            body = data[head_len : head_len + total]
        out, pos = [], 0
        for s in sizes:
            out.append(self.decompress(body[pos : pos + s]))
            pos += int(s)
        return np.frombuffer(b"".join(out), dtype)


def _split_appended(raw: bytes) -> tuple[bytes, bytes | None, bool]:
    """XML text with the appended section removed, the appended bytes, base64 flag."""
    i = raw.find(b"<AppendedData")
    if i < 0:
        return raw, None, False
    j = raw.find(b">", i)
    tag = raw[i : j + 1].decode("latin-1")
    b64 = 'encoding="base64"' in tag
    start = raw.find(b"_", j) + 1  # data begin after the underscore
    end = raw.rfind(b"</AppendedData>")
    data = raw[start:end]
    if b64:
        data = data.strip()
    xml = raw[:i] + b"</VTKFile>"
    return xml, data, b64


def read_vtk_xml(path: str | os.PathLike[str]) -> tuple[ET.Element, _Decoder]:
    """Root element and decoder of a VTK XML file (any dataset type)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    xml, appended, b64 = _split_appended(raw)
    root = ET.fromstring(xml)
    if root.tag != "VTKFile":
        raise ValueError(f"{os.fspath(path)} is not a VTK XML file")
    return root, _Decoder(root, appended, b64)


def read_vtp(path: str | os.PathLike[str]) -> dict[str, Any]:
    """``{"points": (N, 3), "faces": [(type, conn)], "point_data": {...}, "cell_data": {...}}``.

    Polygons with 3 vertices become ``triangle``, with 4 ``quad``; other sizes
    are kept as ``polygonN``. Only the first ``Piece`` is read.
    """
    root, dec = read_vtk_xml(path)
    if root.get("type") != "PolyData":
        raise ValueError(f"{os.fspath(path)}: expected PolyData, got {root.get('type')}")
    piece = root.find("PolyData/Piece")
    if piece is None:
        raise ValueError(f"{os.fspath(path)} has no Piece")
    pts_el = piece.find("Points/DataArray")
    points = np.zeros((0, 3)) if pts_el is None else dec.array(pts_el).reshape(-1, 3).astype(float)
    faces: list[tuple[str, np.ndarray]] = []
    polys = piece.find("Polys")
    cell_sizes = np.zeros(0, dtype=np.int64)
    if polys is not None:
        arrs = {el.get("Name"): el for el in polys.findall("DataArray")}
        conn = dec.array(arrs["connectivity"]).astype(np.int64)
        off = dec.array(arrs["offsets"]).astype(np.int64)
        cell_sizes = np.diff(np.concatenate([[0], off]))
        start = off - cell_sizes
        for k in np.unique(cell_sizes):
            sel = np.flatnonzero(cell_sizes == k)
            idx = start[sel, None] + np.arange(k)[None]
            name = {3: "triangle", 4: "quad"}.get(int(k), f"polygon{int(k)}")
            faces.append((name, conn[idx]))
    point_data = {el.get("Name"): dec.array(el) for el in piece.findall("PointData/DataArray")}
    cell_data_raw = {el.get("Name"): dec.array(el) for el in piece.findall("CellData/DataArray")}
    # cell data in the order of ``faces`` (grouped by polygon size, stable)
    order = np.argsort(cell_sizes, kind="stable")
    cell_data = {k: v[order] for k, v in cell_data_raw.items() if v.shape[0] == cell_sizes.size}
    return {"points": points, "faces": faces, "point_data": point_data, "cell_data": cell_data}


#: VTK cell type id -> meshio cell type (linear and quadratic tetrahedra, linear others)
VTK_CELL_TYPES = {
    1: "vertex", 3: "line", 5: "triangle", 9: "quad", 10: "tetra", 12: "hexahedron",
    13: "wedge", 14: "pyramid", 22: "triangle6", 24: "tetra10", 25: "hexahedron20",
}  # fmt: skip


class LazyVTU:
    """An ``UnstructuredGrid`` ``.vtu`` whose arrays are decoded on demand.

    The XML header is parsed once; the appended data block stays memory-mapped and
    :meth:`point_array`/:meth:`cell_array` decode one named array per call. Files
    with inline data are parsed whole (no memory saving, same interface).
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = os.fspath(path)
        self._fh = open(self.path, "rb")  # noqa: SIM115 - closed in close()
        try:
            self._mm: mmap.mmap | None = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            mm = self._mm
            i = mm.find(b"<AppendedData")
            if i < 0:
                xml, appended, b64 = bytes(mm[:]), None, False
            else:
                j = mm.find(b">", i)
                tag = mm[i : j + 1].decode("latin-1")
                b64 = 'encoding="base64"' in tag
                start = mm.find(b"_", j) + 1
                if b64:
                    while mm[start : start + 1] in (b" ", b"\n", b"\r", b"\t"):
                        start += 1
                xml, appended = bytes(mm[:i]) + b"</VTKFile>", memoryview(mm)[start:]
            root = ET.fromstring(xml)
        except Exception:
            self.close()
            raise
        if root.tag != "VTKFile" or root.get("type") != "UnstructuredGrid":
            self.close()
            raise ValueError(f"{self.path}: not a VTK XML UnstructuredGrid file")
        self._appended = appended
        self._dec = _Decoder(root, appended, b64)
        piece = root.find("UnstructuredGrid/Piece")
        if piece is None:
            self.close()
            raise ValueError(f"{self.path} has no Piece")
        self.n_points = int(piece.get("NumberOfPoints", "0"))
        self.n_cells = int(piece.get("NumberOfCells", "0"))
        self._piece = piece
        self._point = {el.get("Name"): el for el in piece.findall("PointData/DataArray")}
        self._cell = {el.get("Name"): el for el in piece.findall("CellData/DataArray")}

    @property
    def point_names(self) -> list[str]:
        return list(self._point)

    @property
    def cell_names(self) -> list[str]:
        return list(self._cell)

    def n_components(self, name: str, where: str = "point") -> int:
        el = (self._point if where == "point" else self._cell)[name]
        return int(el.get("NumberOfComponents", "1"))

    def _decode(self, el: ET.Element) -> np.ndarray:
        if self._mm is None:
            raise ValueError(f"{self.path} is closed")
        return np.array(self._dec.array(el))  # own the memory (not a view of the map)

    def point_array(self, name: str) -> np.ndarray:
        return self._decode(self._point[name])

    def cell_array(self, name: str) -> np.ndarray:
        return self._decode(self._cell[name])

    def points(self) -> np.ndarray:
        el = self._piece.find("Points/DataArray")
        if el is None:
            return np.zeros((0, 3))
        return self._decode(el).reshape(-1, 3).astype(np.float64)

    def cells(self) -> list[tuple[str, np.ndarray]]:
        """``[(meshio type, (n, k) connectivity)]``, runs of equal type in file order."""
        arrs = {el.get("Name"): el for el in self._piece.findall("Cells/DataArray")}
        conn = self._decode(arrs["connectivity"]).astype(np.int64).ravel()
        off = self._decode(arrs["offsets"]).astype(np.int64).ravel()
        types = self._decode(arrs["types"]).astype(np.int64).ravel()
        start = np.concatenate([[0], off[:-1]])
        cuts = np.flatnonzero(np.diff(types)) + 1
        out: list[tuple[str, np.ndarray]] = []
        for a, b in zip(np.r_[0, cuts], np.r_[cuts, types.size], strict=True):
            t = int(types[a])
            if t not in VTK_CELL_TYPES:
                raise ValueError(f"{self.path}: VTK cell type {t} is not supported")
            k = int(off[a] - start[a])
            if np.any(off[a:b] - start[a:b] != k):
                raise ValueError(f"{self.path}: cells of type {t} with different node counts")
            out.append((VTK_CELL_TYPES[t], conn[start[a:b, None] + np.arange(k)[None]]))
        return out

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        app = getattr(self, "_appended", None)
        self._appended = None
        if getattr(self, "_dec", None) is not None:
            self._dec.appended = None
        if isinstance(app, memoryview):
            app.release()
        if getattr(self, "_mm", None) is not None:
            # a memoryview still alive: the map is released when it is collected
            with contextlib.suppress(BufferError):
                self._mm.close()
            self._mm = None
        fh = getattr(self, "_fh", None)
        if fh is not None and not fh.closed:
            fh.close()
