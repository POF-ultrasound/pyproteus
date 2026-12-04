"""Image figures (Part I Fig. 11 brain, Part II Fig. 4): DAS of each run with its bubbles.

    python tools/v1/figures/images.py <bundle_dir> [--runs a,b] [--out images] [--dynamic-range 40]

For every run of ``runs.json`` (or ``--runs``) the RF in ``<bundle>/run_<name>/`` goes through
``das_reconstruction`` (pulsing scheme from the run's settings; frames summed in linear
magnitude) and is shown in dB with the frame's bubble positions (axial, lateral) on top.
Writes ``<out>.png`` and ``<out>.npz`` (images, axes, bubble positions).
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np


def image(run: Path) -> dict[str, Any]:
    """Linear DAS magnitude (frames summed), axes and the bubble positions of frame 1."""
    from pyproteus.io.frames import RFFile
    from pyproteus.reconstruction import das_reconstruction

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        img, x, y = das_reconstruction(run)
    lin = (10.0 ** (np.asarray(img, np.float64) / 20.0)).sum(axis=2) if img.ndim == 3 else img
    frame = next(iter(RFFile(run / "rf.h5")))
    pts = np.asarray(frame.bubbles[0]["points"], np.float64) if frame.bubbles else np.zeros((0, 3))
    return {"img": lin / lin.max(), "x": np.ravel(x), "y": np.ravel(y), "points": pts}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--runs", help="comma-separated run names (default: all in runs.json)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--dynamic-range", type=float, default=40.0)
    a = ap.parse_args(argv)
    info = json.loads((a.bundle / "runs.json").read_text())
    names = a.runs.split(",") if a.runs else [r["name"] for r in info["runs"]]
    stem = a.out or a.bundle / f"{info['figure']}_images"
    res = {n: image(a.bundle / f"run_{n}") for n in names}
    np.savez_compressed(
        stem.with_suffix(".npz"),
        **{f"{n}_{k}": v for n, r in res.items() for k, v in r.items()},
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4.5), squeeze=False)
    for ax, n in zip(axes[0], names, strict=True):
        r = res[n]
        db = 20 * np.log10(np.maximum(r["img"], 1e-12))
        ext = (r["y"][0] * 1e3, r["y"][-1] * 1e3, r["x"][-1] * 1e3, r["x"][0] * 1e3)
        ax.imshow(db, cmap="gray", vmin=-a.dynamic_range, vmax=0, extent=ext, aspect="equal")
        if r["points"].size:
            ax.plot(r["points"][:, 1] * 1e3, r["points"][:, 0] * 1e3, "r+", ms=5, mew=0.8)
        ax.set_title(n, fontsize=9)
        ax.set_xlabel("lateral (mm)")
        ax.set_ylabel("depth (mm)")
    fig.suptitle(f"{info['figure']}: DAS ({a.dynamic_range:g} dB), + = ground truth", fontsize=10)
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".png"), dpi=150)
    print(f"figure: {stem.with_suffix('.png')}")


if __name__ == "__main__":
    main()
