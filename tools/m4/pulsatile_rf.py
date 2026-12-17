"""Pulsatile SimVascular flow → ground truth → hybrid ``main_RF`` → DAS (CPU, laptop grid).

The full chain on the VMR 0140_H_CORO_KD case (data: ``pulsatile_validation.py``):
vessel STL from the CFD mesh boundary (``Boundary.stl_facets``), bubbles tracked
through the pulsatile series, a small box around the left coronary artery, the tiny
16-element settings of the example notebooks, and DAS of each frame. Writes the run
under ``--work`` and a PNG of the DAS frames with the true bubble positions.

Usage::

    python tools/m4/pulsatile_rf.py --work /tmp/vmr_rf [--figure PNG] [--frames 3]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pulsatile_validation as pv


def write_binary_stl(path: Path, facets: np.ndarray) -> None:
    """``facets`` ``(T, xyz, vertex)`` (``read_stl`` layout) as a binary STL."""
    tri = facets.transpose(0, 2, 1).astype("<f4")  # (T, vertex, xyz)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as fh:
        fh.write(b"pyproteus VMR 0140 vessel".ljust(80, b" "))
        fh.write(np.uint32(len(tri)).tobytes())
        fh.write(rec.tobytes())


def coronary_box_center(model) -> np.ndarray:
    """A lumen point of the left coronary (``wall_lca1``): mean of the wall points
    within 2 mm of the middle of that wall."""
    b = model.boundary
    sel = b.patch == b.patch_names.index("wall_lca1")
    c = b.centroids[sel]
    mid = c[np.argmin(np.linalg.norm(c - np.median(c, axis=0), axis=1))]
    near = c[np.linalg.norm(c - mid, axis=1) < 2e-3]
    p = near.mean(axis=0)
    if not model.mesh.inside(p[None])[0]:
        raise RuntimeError("coronary box centre is not inside the lumen")
    return p


def in_box(x: np.ndarray, center: np.ndarray, diag: np.ndarray) -> np.ndarray:
    return np.all(np.abs(x - center) <= diag / 2, axis=-1)


def run(work: Path, n_frames: int, figure: Path | None) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
    from example_case import tiny_settings

    from pyproteus.acoustic import main_RF
    from pyproteus.config import update_derived_settings
    from pyproteus.flow import generate_trajectories
    from pyproteus.io import write_ground_truth
    from pyproteus.io.frames import RFFile
    from pyproteus.reconstruction import das_reconstruction

    res: dict = {}
    case = pv.case_dir()
    model = pv.open_model(case)
    geoms = work / "geometries"
    (geoms / "vmr0140").mkdir(parents=True, exist_ok=True)
    write_binary_stl(geoms / "vmr0140" / "vmr0140.stl", model.boundary.stl_facets())

    center = coronary_box_center(model)
    diag = np.array([2.0e-3, 4.0e-3, 1.6e-3])
    s = tiny_settings(n_frames=n_frames, derived=False)
    g = s.Geometry
    g.Folder, g.STLfile, g.STLunit = "vmr0140", "vmr0140.stl", 1.0
    g.BoundingBox.Center = center.reshape(3, 1)
    g.BoundingBox.Diagonal = diag.reshape(3, 1)
    s = update_derived_settings(s)
    res["box_center_mm"] = (center * 1e3).tolist()
    res["box_mm"] = (diag * 1e3).tolist()

    # bubbles: enough in the whole tree that ~25 sit in the box
    t0 = time.perf_counter()
    n_all = 30000
    dist = s.Microbubble.Distribution
    gt = generate_trajectories(
        model,
        n_bubbles=n_all,
        n_pulses=int(s.Acquisition.NumberOfPulses),
        n_frames=n_frames,
        frame_rate=float(s.Acquisition.FrameRate),
        time_between_pulses=float(s.Acquisition.TimeBetweenPulses),
        size_distribution=(np.ravel(dist.Probabilities), np.ravel(dist.Radii)),
        time_offset=float(model.field.times[0]) + 0.1 * pv.PERIOD,  # early systole
        rng=11,
    )
    res["trajectories_s"] = time.perf_counter() - t0
    keep = np.any(in_box(gt.positions, center, diag + 0.4e-3), axis=(0, 1))
    sub = dataclasses.replace(
        gt,
        positions=gt.positions[:, :, keep],
        velocities=gt.velocities[:, :, keep],
        radii=gt.radii[:, :, keep],
        stream_numbers=gt.stream_numbers[:, :, keep],
        extra={k: v[:, :, keep] for k, v in gt.extra.items()},
    )
    per_frame = in_box(sub.positions[0], center, diag).sum(axis=1)
    res["bubbles_tracked"] = n_all
    res["bubbles_kept"] = int(keep.sum())
    res["bubbles_in_box_per_frame"] = per_frame.tolist()
    if np.any(per_frame == 0):
        raise RuntimeError("a frame has no bubble in the box (B-331); change seed or box")
    s.Microbubble.Number = float(keep.sum())  # main_RF checks it against the ground truth
    gt_file = write_ground_truth(work / "ground_truth.h5", sub)

    t0 = time.perf_counter()
    rf_file = main_RF(s, gt_file, work / "rf", geometries_path=geoms, verbose=False)
    res["main_rf_s"] = time.perf_counter() - t0
    frames = list(RFFile(rf_file))
    res["rf_shape"] = list(np.asarray(frames[0].rf).shape)
    res["grid_spacing_um"] = float(s.SimulationParameters.GridSize) * 1e6
    t0 = time.perf_counter()
    img, x, y = das_reconstruction(rf_file)
    res["das_s"] = time.perf_counter() - t0
    res["das_shape"] = list(img.shape)
    res["rf_finite"] = bool(all(np.isfinite(np.asarray(f.rf)).all() for f in frames))
    if figure is not None:
        plot(img, x, y, frames, sub, model, figure)
    return res


def plot(img, x, y, frames, gt, model, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = img.shape[2]
    fig, axes = plt.subplots(1, k, figsize=(3.1 * k, 3.4), dpi=130, squeeze=False)
    t0 = float(model.field.times[0])
    for i, a in enumerate(axes[0]):
        a.imshow(
            np.maximum(img[:, :, i], -40),
            extent=[y[0] * 1e3, y[-1] * 1e3, x[-1] * 1e3, x[0] * 1e3],
            cmap="gray", vmin=-40, vmax=0,
        )  # fmt: skip
        p = np.asarray(frames[i].bubbles[0]["points"]) * 1e3
        if p.size:
            a.plot(p[:, 1], p[:, 0], "+", color="#e8743b", ms=5, mew=0.8)
        ph = ((float(gt.extra["cfd_time"][0, i, 0]) - t0) % pv.PERIOD) / pv.PERIOD
        a.set_title(f"frame {i + 1}, phase {ph:.2f}", fontsize=9)
        a.set_xlabel("lateral (mm)", fontsize=8)
        if i == 0:
            a.set_ylabel("depth (mm)", fontsize=8)
        a.tick_params(labelsize=7)
    fig.suptitle("VMR 0140 left coronary: DAS (dB), + = bubbles in the grid", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--figure", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    res = run(a.work, a.frames, a.figure)
    text = json.dumps(res, indent=1)
    print(text)
    if a.out is not None:
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
