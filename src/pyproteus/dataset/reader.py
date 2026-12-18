"""Read a sweep dataset: :class:`SweepDataset` (NumPy) and its PyTorch wrapper.

One item per finished sample (``status == "done"`` in the manifest), a dict of arrays:

- ``rf``: ``(F, n_pulses, Nelem, Nt)`` as stored (float32 by default); with
  ``combine=True`` the pulsing scheme applied (``load_RF_data``): ``(F, Nelem, Nt)``;
- ``image``: ``(F, Nx, Ny)`` DAS image [dB] from ``images.h5`` (``outputs.beamform``);
- ``bubbles``: ``(F, N, 3)`` simulated bubble positions of pulse 1 in the domain frame [m]
  (as written with the RF, i.e. what was simulated), NaN padded to the sample's largest
  count, or to ``pad_bubbles`` rows when given (then equal across samples, so the default
  PyTorch collate stacks them); ``bubble_counts`` ``(F,)``;
- ``radii``: ``(F, N)`` bubble radii [m], padded like ``bubbles``;
- always ``index`` (sample number) and ``params`` (``(n_axes,)`` float64, the swept
  values in spec order, NaN for non-numeric ones; :attr:`SweepDataset.param_names`).

``F`` is ``frames_per_sample``. PyTorch is only imported by :meth:`SweepDataset.torch`
(``pip install pyproteus[torch]``).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from os import PathLike
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .manifest import Manifest, read_manifest

__all__ = ["OUTPUTS", "SweepDataset", "TorchSweepDataset"]

OUTPUTS = ("rf", "image", "bubbles", "radii")


def _number(v: Any) -> float:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, int | float | np.integer | np.floating):
        return float(v)
    return float("nan")


class SweepDataset:
    """Samples of a sweep folder (see the module docstring).

    ``outputs``: any of :data:`OUTPUTS`. ``samples``: restrict to these sample indices
    (e.g. a train/validation split); unfinished samples are always left out.
    ``transform``: applied to each item dict. ``h5`` files are opened per process on first
    use, so the dataset can go to DataLoader workers.
    """

    def __init__(
        self,
        root: str | PathLike[str],
        outputs: Sequence[str] = ("rf", "bubbles"),
        *,
        combine: bool = False,
        pad_bubbles: int | None = None,
        samples: Sequence[int] | None = None,
        transform: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.root = Path(root)
        self.outputs = tuple(outputs)
        bad = set(self.outputs) - set(OUTPUTS)
        if bad:
            raise ValueError(f"unknown outputs {sorted(bad)}; choose from {OUTPUTS}")
        self.combine = bool(combine)
        self.pad_bubbles = None if pad_bubbles is None else int(pad_bubbles)
        self.transform = transform
        self.manifest: Manifest = read_manifest(self.root)
        done = [s for s in self.manifest.samples if s.get("status") == "done"]
        if samples is not None:
            wanted = {int(i) for i in samples}
            done = [s for s in done if int(s["index"]) in wanted]
        self.records = sorted(done, key=lambda s: int(s["index"]))
        spec = self.manifest.header.get("spec", {})
        self.param_names = [a["field"] for a in spec.get("grid", []) + spec.get("random", [])]
        self._files: dict[str, h5py.File] = {}
        self._frame_names: dict[str, dict[int, str]] = {}
        self._pid = os.getpid()

    # ------------------------------------------------------------------ files

    def _file(self, path: Path) -> h5py.File:
        if os.getpid() != self._pid:  # forked into a DataLoader worker: fresh handles
            self._files, self._pid = {}, os.getpid()
        key = str(path)
        f = self._files.get(key)
        if f is None or not f.id.valid:
            f = h5py.File(path, "r")
            self._files[key] = f
        return f

    def _rf_frame(self, gdir: Path, frame: int) -> h5py.Group:
        f = self._file(gdir / "rf.h5")
        key = str(gdir)
        names = self._frame_names.get(key)
        if names is None:
            names = {
                int(g.attrs["frame"]): n
                for n, g in f["frames"].items()
                if "frame" in g.attrs and "rf" in g
            }
            self._frame_names[key] = names
        if frame not in names:
            raise KeyError(f"frame {frame} is not in {gdir / 'rf.h5'}")
        return f["frames"][names[frame]]

    def close(self) -> None:
        for f in self._files.values():
            if f.id.valid:
                f.close()
        self._files = {}

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_files"] = {}
        return state

    # ------------------------------------------------------------------ items

    def __len__(self) -> int:
        return len(self.records)

    def info(self, i: int) -> dict[str, Any]:
        """Manifest record of item ``i`` (overrides, seeds, frames, group, timing)."""
        return self.records[i]

    def _pad(self, rows: list[np.ndarray], width: int | None) -> tuple[np.ndarray, np.ndarray]:
        counts = np.array([r.shape[0] for r in rows], dtype=np.int64)
        n = int(counts.max(initial=0)) if width is None else width
        if width is not None and counts.max(initial=0) > width:
            raise ValueError(f"a frame has {counts.max()} bubbles > pad_bubbles = {width}")
        shape = (len(rows), n, *rows[0].shape[1:]) if rows else (0, n)
        out = np.full(shape, np.nan, dtype=np.float64)
        for k, r in enumerate(rows):
            out[k, : r.shape[0]] = r
        return out, counts

    def __getitem__(self, i: int) -> Any:
        if not -len(self) <= i < len(self):
            raise IndexError(i)
        rec = self.records[i]
        gdir = self.root / rec["group"]
        frames = [int(m) for m in rec["frames"]]
        item: dict[str, Any] = {
            "index": int(rec["index"]),
            "params": np.array(
                [_number(rec["overrides"].get(k)) for k in self.param_names], dtype=np.float64
            ),
        }
        if "rf" in self.outputs:
            rf = np.stack([self._rf_frame(gdir, m)["rf"][()] for m in frames])
            if self.combine:
                from pyproteus.reconstruction.rf_data import _apply_scheme

                scheme = str(self._file(gdir / "rf.h5").attrs["pulsing_scheme"])
                out = []
                for fr in rf:
                    cell = np.empty((1, fr.shape[0]), dtype=object)
                    for k in range(fr.shape[0]):
                        cell[0, k] = fr[k]
                    out.append(_apply_scheme(cell, scheme))
                rf = np.stack(out)
            item["rf"] = rf
        if "bubbles" in self.outputs or "radii" in self.outputs:
            pts, rad = [], []
            for m in frames:
                g = self._rf_frame(gdir, m)
                b = g["bubbles"]["pulse_1"] if "bubbles" in g else None
                p = np.asarray(b["points"][()] if b is not None else np.empty((0, 3)), float)
                r = np.asarray(b["radii"][()] if b is not None else np.empty(0), float)
                pts.append(p.reshape(-1, 3))
                rad.append(r.reshape(-1))
            if "bubbles" in self.outputs:
                item["bubbles"], item["bubble_counts"] = self._pad(pts, self.pad_bubbles)
            if "radii" in self.outputs:
                item["radii"], counts = self._pad(rad, self.pad_bubbles)
                item.setdefault("bubble_counts", counts)
        if "image" in self.outputs:
            path = gdir / "images.h5"
            if not path.is_file():
                raise FileNotFoundError(f"{path} is missing: set [outputs] beamform = true")
            f = self._file(path)
            pos = {int(m): k for k, m in enumerate(f["frames"][()])}
            item["image"] = np.stack([f["image"][pos[m]] for m in frames])
        return self.transform(item) if self.transform is not None else item

    def torch(self) -> TorchSweepDataset:
        """This dataset as a ``torch.utils.data.Dataset`` (arrays become tensors)."""
        return TorchSweepDataset(self)


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("the PyTorch reader needs torch: pip install 'pyproteus[torch]'") from exc
    return torch


class TorchSweepDataset:
    """A ``torch.utils.data.Dataset`` over a :class:`SweepDataset` (NumPy arrays → tensors).

    A map-style dataset (``__len__``/``__getitem__``), which is all ``DataLoader`` needs;
    it does not subclass ``torch.utils.data.Dataset`` so this module imports without PyTorch.
    """

    def __init__(self, dataset: SweepDataset | str | PathLike[str], **kwargs: Any) -> None:
        torch = _torch()
        self.dataset = (
            dataset if isinstance(dataset, SweepDataset) else SweepDataset(dataset, **kwargs)
        )
        self._torch = torch

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, i: int) -> Any:
        item = self.dataset[i]
        if not isinstance(item, dict):
            return item
        return {
            k: self._torch.from_numpy(np.ascontiguousarray(v)) if isinstance(v, np.ndarray) else v
            for k, v in item.items()
        }

    def __getstate__(self) -> dict[str, Any]:
        return {"dataset": self.dataset}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.dataset = state["dataset"]
        self._torch = _torch()
