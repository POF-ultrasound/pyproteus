"""Image figures (Part I Fig. 11, Part II Fig. 4) in the layout of the published ones.

    python tools/paper_figures/images.py <bundle_dir> [--out images]

Each run's RF in ``<bundle>/run_<name>/`` goes through ``das_reconstruction``; depth is horizontal,
as in the papers. ``fig11_*``: the full-aperture pulse alone and the amplitude-modulation image (the
paper doesn't state its scheme), 40 dB below the brightest echo of the vessel region.
``p2_fig4``: bubble positions and AM images of 10 (left) and 1000 (right) bubbles on one common
60 dB scale. Writes ``<out>.png`` and ``<out>.npz`` (linear images, axes, positions).
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

#: published axes [mm]: depth, lateral (top to bottom)
AXES = {
    "fig11_brain": ((0, 6), (-6, 6)),
    "fig11_renal": ((0, 30), (-22, 22)),
    "p2_fig4": ((38, 72), (15, -15)),
}
BLUE, RED = "#3b7dbf", "#d9363e"


def image(run: Path, scheme: str | None = None) -> dict[str, Any]:
    """DAS magnitude of frame 1 (not normalised), axes [m] and bubble positions [m].

    ``scheme="full pulse"``: the full-aperture (third) pulse of an amplitude-modulation run.
    """
    from pyproteus.config import load_settings_toml
    from pyproteus.io.frames import RFFile
    from pyproteus.reconstruction import beamform, rf_data

    s = load_settings_toml(run / "settings.toml")
    patches = [mock.patch.object(beamform, "log_compress", np.abs)]  # keep the common scale
    if scheme == "full pulse":
        if s.Acquisition.PulsingScheme != "Amplitude modulation":
            raise ValueError(f"{run}: not an amplitude-modulation run")
        patches.append(
            mock.patch.object(rf_data, "_apply_scheme", lambda c, _: rf_data._pulse(c, 3))
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for q in patches:
            q.start()
        try:
            img, x, y = beamform.das_reconstruction(run)
        finally:
            for q in patches:
                q.stop()
    frame = next(iter(RFFile(run / "rf.h5")))
    pts = np.asarray(frame.bubbles[0]["points"], np.float64)
    img = np.asarray(img, np.float64)
    return {
        "img": img.reshape(len(np.ravel(x)), -1),
        "x": np.ravel(x),
        "y": np.ravel(y),
        "points": pts,
    }


def show(ax: Any, r: dict[str, Any], ref: float, dyn: float, figure: str) -> Any:
    db = 20 * np.log10(np.maximum(r["img"] / ref, 1e-12))
    x, y = r["x"] * 1e3, r["y"] * 1e3
    dx, dy = (x[1] - x[0]) / 2, (y[1] - y[0]) / 2
    im = ax.imshow(
        db.T, cmap="gray", vmin=-dyn, vmax=0, origin="lower", interpolation="bilinear",
        extent=(x[0] - dx, x[-1] + dx, y[0] - dy, y[-1] + dy),
    )  # fmt: skip
    limits(ax, figure)
    return im


def limits(ax: Any, figure: str) -> None:
    (x0, x1), (y0, y1) = AXES[figure]
    ax.set(xlim=(x0, x1), ylim=(y1, y0), aspect="equal")


def fig11(figure: str, run: Path, png: Path) -> dict[str, Any]:
    import matplotlib.pyplot as plt

    res = {"full_pulse": image(run, "full pulse"), "am": image(run)}
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 5.6), layout="constrained")
    for ax, (k, r) in zip(axes, res.items(), strict=False):
        near = r["points"][:, 0].min() * 0.9  # reference: the vessel region, not the ringdown
        ref = r["img"][r["x"] > near].max()
        im = show(ax, r, ref, 40, figure)
        ax.set_title({"full_pulse": "Single pulse", "am": "Amplitude modulation"}[k], fontsize=10)
        ax.set_xlabel("depth (mm)")
    fig.colorbar(im, ax=axes[:2], label="Image intensity (dB)", shrink=0.7)
    p = r["points"] * 1e3
    axes[2].plot(p[:, 0], p[:, 1], "x", ms=3, mew=0.5, color=BLUE)
    limits(axes[2], figure)
    axes[2].set_title("Bubble positions", fontsize=10)
    axes[2].set_xlabel("depth (mm)")
    axes[0].set_ylabel("lateral distance (mm)")
    fig.savefig(png, dpi=200)
    return res


def part2_fig4(bundle: Path, png: Path) -> dict[str, Any]:
    import matplotlib.pyplot as plt

    counts = [n for n in (10, 1000) if (bundle / f"run_mono_{n}" / "rf.h5").is_file()]
    if not counts:
        raise SystemExit(f"{bundle}: no finished runs")
    res = {f"{p}_{n}": image(bundle / f"run_{p}_{n}") for n in counts for p in ("poly", "mono")}
    ref = max(r["img"][r["x"] >= AXES["p2_fig4"][0][0] * 1e-3].max() for r in res.values())
    fig, axes = plt.subplots(
        3, len(counts), figsize=(3.7 * len(counts), 9.4), squeeze=False, layout="constrained"
    )
    for col, n in zip(axes.T, counts, strict=True):
        for p, c in (("poly", BLUE), ("mono", RED)):
            q = res[f"{p}_{n}"]["points"] * 1e3
            col[0].plot(q[:, 0], q[:, 1], "x", ms=4, mew=0.8, color=c, label=f"{p}disperse")
        limits(col[0], "p2_fig4")
        col[0].legend(fontsize=8, loc="upper center", ncols=2)
        col[0].set_title(f"{n} microbubbles", fontsize=11)
        for ax, p in zip(col[1:], ("poly", "mono"), strict=True):
            im = show(ax, res[f"{p}_{n}"], ref, 60, "p2_fig4")
            ax.text(0.5, 0.93, f"{p.capitalize()}disperse", color="w", ha="center", va="center",
                    transform=ax.transAxes, fontweight="bold")  # fmt: skip
        col[-1].set_xlabel("Image depth (mm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Image width (mm)")
    fig.colorbar(im, ax=axes[-1], location="bottom", label="dB below the maximum (all images)")
    fig.savefig(png, dpi=200)
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    info = json.loads((a.bundle / "runs.json").read_text())
    figure = info["figure"]
    stem = a.out or a.bundle / f"{figure}_images"
    png = stem.with_suffix(".png")
    if figure == "p2_fig4":
        res = part2_fig4(a.bundle, png)
    else:
        res = fig11(figure, a.bundle / f"run_{info['runs'][0]['name']}", png)
    np.savez_compressed(
        stem.with_suffix(".npz"),
        **{f"{n}_{k}": v for n, r in res.items() for k, v in r.items()},
    )
    print(f"figure: {png}")


if __name__ == "__main__":
    main()
