"""The first k-Wave run's sensor data, split by use and kept on disk (not in PROTEUS).

PROTEUS keeps the whole recording of the first k-Wave run (every sensor voxel,
``Nt`` samples) in memory and cuts it per frame with ``extract_sensor_data``.
Here (D-15, ``docs/PARITY.md``) it is stored as two arrays, in ``find`` order:

* the bubble voxels of every frame, only the ``Nt1 = floor(tr(1)/dt)+1``
  samples that ``extract_sensor_data`` keeps for the bubbles (the one-way
  transmit window; the run itself lasts the round trip ``tr(3)``);
* the transducer voxels, all samples (the tissue echo).

:class:`SensorRecording` holds them in memory or, with a folder, as ``.npy``
files that frame jobs memory-map read-only (shared through the page cache, not
pickled with the run). :meth:`SensorRecording.extract` returns exactly what
``extract_sensor_data`` returns on the full recording.

The k-Wave output is time-major and compressed per time step, so the files are
written by an external transpose with bounded memory: time blocks of all voxels
go to row-major tiles, then row groups are gathered from the tiles into the
final files (:class:`RecordingWriter`).
"""

from __future__ import annotations

import os
import shutil
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["DEFAULT_BLOCK_BYTES", "RecordingWriter", "SensorRecording"]

#: Bytes of k-Wave output read (or gathered) at once while writing a recording.
DEFAULT_BLOCK_BYTES = 256 * 2**20


def _positions(stored: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Positions in ``stored`` (sorted) of ``wanted ∩ stored``, in ascending index order."""
    common = np.intersect1d(stored, wanted)
    return np.searchsorted(stored, common)


def _npy_header(f: Any) -> tuple[tuple[int, ...], np.dtype, int]:
    """Shape, dtype and data offset of an open ``.npy`` file (C order required)."""
    version = np.lib.format.read_magic(f)
    read = (
        np.lib.format.read_array_header_1_0
        if version == (1, 0)
        else np.lib.format.read_array_header_2_0
    )
    shape, fortran, dtype = read(f)
    if fortran:
        raise ValueError(f"{getattr(f, 'name', 'file')}: Fortran-ordered array")
    return tuple(int(n) for n in shape), np.dtype(dtype), f.tell()


def _npy_offset(f: Any) -> int:
    return _npy_header(f)[2]


def _npy_complete(path: Path, shape: tuple[int, int], dtype: Any) -> bool:
    """``path`` is a C-ordered ``.npy`` of ``shape``/``dtype`` with all its data."""
    try:
        with open(path, "rb") as f:
            got, dt, offset = _npy_header(f)
    except (OSError, ValueError):
        return False
    size = int(np.prod(shape)) * np.dtype(dtype).itemsize
    return got == tuple(shape) and dt == np.dtype(dtype) and path.stat().st_size >= offset + size


def _read_rows(path: Path, pos: np.ndarray, n_cols: int, dtype: Any) -> np.ndarray:
    """Rows ``pos`` (ascending) of a C-ordered ``.npy`` matrix with ``n_cols`` columns."""
    dtype = np.dtype(dtype)
    out = np.empty((pos.size, n_cols), dtype=dtype)
    if not pos.size or not n_cols:
        return out
    row_bytes = n_cols * dtype.itemsize
    breaks = np.flatnonzero(np.diff(pos) != 1) + 1  # runs of consecutive rows: one read each
    starts = np.concatenate([[0], breaks])
    stops = np.concatenate([breaks, [pos.size]])
    with open(path, "rb") as f:
        offset = _npy_offset(f)
        for a, b in zip(starts, stops, strict=True):
            f.seek(offset + int(pos[a]) * row_bytes)
            if f.readinto(memoryview(out[a:b]).cast("B")) != (b - a) * row_bytes:
                raise OSError(f"{path} is truncated")
    return out


@dataclass
class SensorRecording:
    """Pressure of the first k-Wave run at the bubble voxels (``nt_mb`` samples) and at the
    transducer voxels (``nt`` samples), rows in ascending linear index (``find``) order.

    ``mb_idx``/``trans_idx``: 0-based column-major indices of the stored rows. ``nt``: samples
    of the k-Wave run. Arrays are in memory (``mb``/``trans``) or in ``.npy`` files
    (``path_mb``/``path_trans``), memory-mapped read-only on first use; pickling keeps the paths
    only.
    """

    mb_idx: np.ndarray
    trans_idx: np.ndarray
    nt_mb: int
    nt: int
    dtype: np.dtype
    path_mb: Path | None = None
    path_trans: Path | None = None
    mb: np.ndarray | None = field(default=None, repr=False)
    trans: np.ndarray | None = field(default=None, repr=False)

    # ------------------------------------------------------------------ storage

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        if self.path_mb is not None:  # on disk: the mapping is reopened by each process
            state["mb"] = None
            state["trans"] = None if self.path_trans is not None else self.trans
        return state

    @property
    def on_disk(self) -> bool:
        return self.path_mb is not None

    def exists(self) -> bool:
        """The arrays are available (always in memory; on disk: both files complete)."""
        if not self.on_disk:
            return True
        return _npy_complete(
            Path(self.path_mb),
            (self.mb_idx.size, self.nt_mb),
            self.dtype,  # type: ignore[arg-type]
        ) and (
            self.path_trans is None  # dropped: not needed any more
            or _npy_complete(Path(self.path_trans), (self.trans_idx.size, self.nt), self.dtype)
        )

    def _rows(self, which: str, pos: np.ndarray | None) -> np.ndarray:
        """Rows ``pos`` (sorted; ``None`` = all) of the bubble (``"mb"``) or transducer array.

        Files are read with plain reads, not memory-mapped, so a worker holds only the rows it
        asked for (mapped pages would count as its resident memory).
        """
        n_cols = self.nt_mb if which == "mb" else self.nt
        n_rows = (self.mb_idx if which == "mb" else self.trans_idx).size
        mem = self.mb if which == "mb" else self.trans
        if mem is not None:
            return np.array(mem if pos is None else mem[pos])
        path = Path(self.path_mb if which == "mb" else self.path_trans)  # type: ignore[arg-type]
        return _read_rows(path, np.arange(n_rows) if pos is None else pos, n_cols, self.dtype)

    @property
    def nbytes(self) -> int:
        """Bytes of the two arrays."""
        size = np.dtype(self.dtype).itemsize
        return size * (self.mb_idx.size * self.nt_mb + self.trans_idx.size * self.nt)

    def delete(self) -> None:
        """Remove the files (on disk) or drop the arrays."""
        self.mb = self.trans = None
        for p in (self.path_mb, self.path_trans):
            if p is not None:
                Path(p).unlink(missing_ok=True)

    # ------------------------------------------------------------------ use

    def drop_transducer(self) -> None:
        """Forget the transducer voxels (and delete their file): only the bubble rows are left."""
        if self.path_trans is not None:
            Path(self.path_trans).unlink(missing_ok=True)
            self.path_trans = None
        self.trans = np.empty((0, self.nt), dtype=self.dtype)
        self.trans_idx = self.trans_idx[:0]

    def transducer_rows(self, pos: np.ndarray) -> np.ndarray:
        """Rows ``pos`` (ascending positions in ``trans_idx``) of the transducer pressure."""
        return self._rows("trans", np.asarray(pos, dtype=np.int64))

    def extract_bubbles(self, mask_idx_mb: Any, nt_mb: int) -> dict[str, np.ndarray]:
        """The bubble part of :meth:`extract` (the transducer voxels are not read)."""
        return self.extract([], mask_idx_mb, nt_mb)[0]

    def extract(
        self, mask_idx_trans: Any, mask_idx_mb: Any, nt_mb: int
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """``extract_sensor_data`` on the full recording: ``({'p': p_mb}, {'p': p_trans})``.

        ``p_mb``: rows of the stored bubble voxels in ``mask_idx_mb``, first ``nt_mb`` samples;
        ``p_trans``: rows of the stored transducer voxels in ``mask_idx_trans``, all samples (both
        in ascending index order). Raises ``IndexError`` when ``nt_mb`` exceeds the samples of the
        run (MATLAB index error), ``ValueError`` when a bubble voxel was not recorded.
        """
        if nt_mb > self.nt:
            raise IndexError(f"need {nt_mb} samples of sensor data, have {self.nt}")
        if nt_mb > self.nt_mb:
            raise ValueError(f"the recording keeps {self.nt_mb} bubble samples, {nt_mb} asked")
        wanted = np.asarray(mask_idx_mb, dtype=np.int64).reshape(-1)
        missing = np.setdiff1d(wanted, self.mb_idx)
        if missing.size:
            raise ValueError(f"{missing.size} bubble voxel(s) of the frame were not recorded")
        p_mb = self._rows("mb", _positions(self.mb_idx, wanted))
        if nt_mb < self.nt_mb:
            p_mb = np.ascontiguousarray(p_mb[:, :nt_mb])
        tr = np.unique(np.asarray(mask_idx_trans, dtype=np.int64).reshape(-1))
        if tr.size == 0:
            return {"p": p_mb}, {"p": np.empty((0, self.nt), dtype=self.dtype)}
        full = np.array_equal(tr, self.trans_idx)
        p_tr = self._rows("trans", None if full else _positions(self.trans_idx, tr))
        return {"p": p_mb}, {"p": p_tr}


class RecordingWriter:
    """Builds a :class:`SensorRecording` from k-Wave's time blocks (the ``p_sink`` of
    :func:`~pyproteus.backends.kwave.kspace_first_order`).

    ``mask_idx``: indices of the run's sensor rows (``find`` order); ``mb_idx``/``trans_idx``:
    the voxels to keep for the bubbles (``nt_mb`` samples) and the transducer (all samples).
    ``directory``: where the ``.npy`` files go (``None``: in memory); ``name``: their stem.
    ``block_bytes`` bounds the memory of the transpose.
    """

    def __init__(
        self,
        mask_idx: Any,
        mb_idx: Any,
        trans_idx: Any,
        nt_mb: int,
        *,
        directory: str | os.PathLike[str] | None = None,
        name: str = "first",
        block_bytes: int = DEFAULT_BLOCK_BYTES,
    ) -> None:
        self.mask_idx = np.asarray(mask_idx, dtype=np.int64).reshape(-1)
        mb_idx = np.asarray(mb_idx, dtype=np.int64).reshape(-1)
        trans_idx = np.asarray(trans_idx, dtype=np.int64).reshape(-1)
        self.mb_idx, self.rows_mb, _ = np.intersect1d(self.mask_idx, mb_idx, return_indices=True)
        self.trans_idx, self.rows_tr, _ = np.intersect1d(
            self.mask_idx, trans_idx, return_indices=True
        )
        self.nt_mb_wanted = int(nt_mb)
        self.directory = None if directory is None else Path(directory)
        self.name = name
        self.block_bytes = int(block_bytes)

    # k-Wave reads time blocks of this many samples (all sensor voxels)
    def block_samples(self, n_sensor: int) -> int:
        return max(1, self.block_bytes // (4 * max(n_sensor, 1)))

    def __call__(
        self, blocks: Iterable[tuple[int, np.ndarray]], n_sensor: int, nt: int
    ) -> SensorRecording:
        """Consume ``(t0, block)`` pairs (``block``: ``n_sensor × nb``, consecutive in time)."""
        if n_sensor != self.mask_idx.size:
            raise ValueError(f"{n_sensor} sensor rows for a mask of {self.mask_idx.size} voxels")
        nt_mb = min(self.nt_mb_wanted, nt)  # extract() raises if more are asked
        if self.directory is None:
            return self._in_memory(blocks, nt, nt_mb)
        return self._on_disk(blocks, nt, nt_mb)

    def from_array(self, p: np.ndarray) -> SensorRecording:
        """The recording of a full ``n_sensor × Nt`` array (e.g. the in-process k-Wave backend)."""
        p = np.asarray(p)
        return self([(0, p)], p.shape[0], p.shape[1])

    def _record(self, nt: int, nt_mb: int, dtype: Any, **kw: Any) -> SensorRecording:
        return SensorRecording(
            mb_idx=self.mb_idx, trans_idx=self.trans_idx, nt_mb=nt_mb, nt=nt,
            dtype=np.dtype(dtype), **kw,
        )  # fmt: skip

    def _in_memory(self, blocks: Iterable[tuple[int, np.ndarray]], nt: int, nt_mb: int):
        mb = trans = None
        for t0, b in blocks:
            if mb is None:
                mb = np.empty((self.rows_mb.size, nt_mb), dtype=b.dtype)
                trans = np.empty((self.rows_tr.size, nt), dtype=b.dtype)
            t1 = t0 + b.shape[1]
            trans[:, t0:t1] = b[self.rows_tr]  # type: ignore[index]
            if t0 < nt_mb:
                mb[:, t0 : min(t1, nt_mb)] = b[self.rows_mb, : nt_mb - t0]  # type: ignore[index]
        if mb is None:  # no samples
            mb, trans = np.zeros((self.rows_mb.size, 0)), np.zeros((self.rows_tr.size, 0))
        return self._record(nt, nt_mb, mb.dtype, mb=mb, trans=trans)

    def _on_disk(self, blocks: Iterable[tuple[int, np.ndarray]], nt: int, nt_mb: int):
        assert self.directory is not None
        self.directory.mkdir(parents=True, exist_ok=True)
        tiles_dir = self.directory / f".tiles_{self.name}_{uuid.uuid4().hex[:8]}"
        tiles_dir.mkdir()
        try:
            # pass 1: row-major tiles; before nt_mb all kept rows, after it the transducer rows
            keep = np.union1d(self.rows_mb, self.rows_tr)
            pos_mb = np.searchsorted(keep, self.rows_mb)
            pos_tr = np.searchsorted(keep, self.rows_tr)
            early: list[Path] = []  # t < nt_mb: rows `keep`
            late: list[Path] = []  # t >= nt_mb: rows `rows_tr`
            dtype = None
            for t0, b in blocks:
                dtype = b.dtype
                t1 = t0 + b.shape[1]
                if t0 < nt_mb:
                    cut = min(t1, nt_mb) - t0
                    early.append(_save_tile(tiles_dir, len(early) + len(late), b[keep, :cut]))
                    if cut < b.shape[1]:
                        late.append(
                            _save_tile(tiles_dir, len(early) + len(late), b[self.rows_tr, cut:])
                        )
                else:
                    late.append(_save_tile(tiles_dir, len(early) + len(late), b[self.rows_tr]))
            dtype = np.dtype(dtype if dtype is not None else np.float32)
            # pass 2: gather row groups from the tiles into the final files
            path_mb = self.directory / f"{self.name}_mb.npy"
            path_tr = self.directory / f"{self.name}_trans.npy"
            group = max(1, self.block_bytes // (dtype.itemsize * max(nt, 1)))
            _gather(path_mb, early, [], pos_mb, None, nt_mb, dtype, group)
            _gather(path_tr, early, late, pos_tr, slice(None), nt, dtype, group)
        finally:
            shutil.rmtree(tiles_dir, ignore_errors=True)
        return self._record(nt, nt_mb, dtype, path_mb=path_mb, path_trans=path_tr)


def _save_tile(folder: Path, i: int, a: np.ndarray) -> Path:
    path = folder / f"{i:06d}.npy"
    np.save(path, np.ascontiguousarray(a))
    return path


def _gather(
    path: Path,
    early: list[Path],
    late: list[Path],
    rows_early: np.ndarray,
    rows_late: slice | None,
    nt: int,
    dtype: np.dtype,
    group: int,
) -> None:
    """Write ``len(rows_early) × nt`` to ``path``: rows of the early tiles, then all late tiles.

    Plain reads and sequential writes (no memory maps), so memory stays at one row group.
    """
    n = rows_early.size
    tmp = path.with_name(path.name + ".partial")
    header = np.lib.format.open_memmap(tmp, mode="w+", dtype=dtype, shape=(n, nt))
    offset = header.offset
    del header  # the file has its header and full size; rows are written below
    widths_e = [_tile_cols(p) for p in early]
    widths_l = [_tile_cols(p) for p in late] if rows_late is not None else []
    with open(tmp, "r+b") as f:
        f.seek(offset)
        for r0 in range(0, n, group):
            r1 = min(r0 + group, n)
            buf = np.empty((r1 - r0, nt), dtype=dtype)
            t = 0
            for p, w in zip(early, widths_e, strict=True):
                buf[:, t : t + w] = _read_rows(p, rows_early[r0:r1], w, dtype)
                t += w
            for p, w in zip(late if rows_late is not None else [], widths_l, strict=True):
                buf[:, t : t + w] = _read_rows(p, np.arange(r0, r1), w, dtype)
                t += w
            if t != nt:  # pragma: no cover - defensive
                raise RuntimeError(f"recording has {t} samples, expected {nt}")
            f.write(memoryview(buf).cast("B"))
    os.replace(tmp, path)


def _tile_cols(path: Path) -> int:
    with open(path, "rb") as f:
        return _npy_header(f)[0][1]
