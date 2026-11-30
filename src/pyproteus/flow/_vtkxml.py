"""Minimal VTK XML reader for ``PolyData`` (``.vtp``): points, polygons and point data.

meshio reads ``.vtu`` but not ``.vtp``; SimVascular stores its mesh faces
(``mesh-complete/mesh-surfaces/*.vtp``) as PolyData with a ``GlobalNodeID``
point array that maps them onto the volume mesh. This reader covers what those
files use: ``ascii``, inline ``binary`` (base64) and ``appended`` (raw or
base64) data arrays, ``UInt32``/``UInt64`` headers, zlib or lzma compression,
either byte order. Written from the VTK file-format documentation.
"""

from __future__ import annotations

import base64
import lzma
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
                raw = data[hs : hs + n]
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
