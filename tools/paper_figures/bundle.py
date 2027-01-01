"""Bundle of a paper figure: settings of every run, the shared ground truth, the vessel files.

    python tools/paper_figures/bundle.py <figure> <out_dir> --geometries-path <dir>
        [--solver 3DG|3DC] [--ppw P] [--frames N] [--force]

``<figure>``: a key of ``FIGURES`` in ``cases.py`` (``fig10``, ``fig11_brain``, ...).
No MATLAB needed. The bundle (copy it to the GPU node as a whole)::

    <out>/runs.json                    figure, runs, seeds, the commands to run each
    <out>/<run>.toml                   settings of each run (solver --solver, default 3DG)
    <out>/ground_truth*.h5             bubble tracks (``pyproteus streamlines``, --seed flow_seed)
    <out>/geometries/<geometry>/       vessel STL + GeometryProperties.mat (the flow field is
                                       used for the tracks, not copied)

Every run then is ``pyproteus run <run>.toml --ground-truth <gt> --geometries-path geometries
--seed <seed> --out run_<run> --devices <gpu>`` (``runs.json`` holds the exact lines).
``--ppw`` lowers the grid resolution for a quick local check of the bundle (not the figure).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases

#: kept in the bundle (what ``pyproteus run`` reads) / used only to track the bubbles
GEOMETRY_FILES = ("GeometryProperties.mat",)
FLOW_FILES = ("vtu.mat", "inlet.mat")


def run_command(fig: cases.Figure, run: cases.Run, gridded: bool = True) -> str:
    """``pyproteus run`` line of ``run`` inside the bundle (device left as ``$GPU``)."""
    receive = " --gridded-receive" if gridded else ""
    return (
        f"pyproteus run {run.name}.toml --ground-truth {run.ground_truth} --geometries-path "
        f"geometries --seed {fig.seed}{receive} --devices $GPU --out run_{run.name}"
    )


def plain(v: object) -> object:
    """JSON form of an edited settings value (array, settings model or scalar)."""
    if hasattr(v, "model_dump"):
        return v.model_dump(exclude_none=True)
    return v.tolist() if hasattr(v, "tolist") else v


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("figure", choices=sorted(cases.FIGURES))
    ap.add_argument("out", type=Path)
    ap.add_argument("--geometries-path", type=Path, required=True)
    ap.add_argument("--solver", default="3DG", choices=("3DG", "3DC"))
    ap.add_argument("--ppw", type=float, help="override PointsPerWavelength (local checks)")
    ap.add_argument("--frames", type=int, help="override NumberOfFrames")
    ap.add_argument("--force", action="store_true", help="overwrite an existing bundle")
    a = ap.parse_args(argv)

    from pyproteus.config import save_settings_toml

    fig = cases.FIGURES[a.figure]
    out: Path = a.out
    if out.exists() and any(out.iterdir()) and not a.force:
        raise SystemExit(f"{out} is not empty (use --force)")
    out.mkdir(parents=True, exist_ok=True)
    if a.frames:
        fig = dataclasses.replace(fig, base={**fig.base, "Acquisition.NumberOfFrames": a.frames})

    src = a.geometries_path / fig.geometry
    dst = out / "geometries" / fig.geometry
    dst.mkdir(parents=True, exist_ok=True)
    tomls = {}
    for run in fig.runs:
        s = cases.build_settings(fig, run, solver=a.solver, ppw=a.ppw)
        tomls[run.name] = out / f"{run.name}.toml"
        save_settings_toml(s, tomls[run.name])
    stl = s.Geometry.STLfile
    for f in (*GEOMETRY_FILES, stl):
        shutil.copy2(src / f, dst / f)
    flow = [f for f in FLOW_FILES if (src / f).is_file()]
    for f in flow:  # the flow field (large) only for the streamlines below
        shutil.copy2(src / f, dst / f)

    firsts = {}  # ground truth -> the first run that uses it
    for run in fig.runs:
        firsts.setdefault(run.ground_truth, run)
    flow_seeds = {gt: fig.flow_seed + i for i, gt in enumerate(firsts)}
    for gt, run in firsts.items():
        subprocess.run(
            [
                sys.executable, "-m", "pyproteus", "streamlines", str(tomls[run.name]),
                "--geometries-path", str(out / "geometries"), "--seed", str(flow_seeds[gt]),
                "--out", str(out / gt),
            ],
            check=True,
        )  # fmt: skip
    for f in flow:
        (dst / f).unlink()

    info = {
        "figure": fig.name,
        "note": fig.note,
        "geometry": fig.geometry,
        "flow_seeds": flow_seeds,
        "seed": fig.seed,
        "solver": a.solver,
        "ppw_override": a.ppw,
        "runs": [
            {
                "name": r.name,
                "settings": f"{r.name}.toml",
                "ground_truth": r.ground_truth,
                "edit": {k: plain(v) for k, v in r.edit.items()},
                "command": run_command(fig, r),
            }
            for r in fig.runs
        ],
    }
    (out / "runs.json").write_text(json.dumps(info, indent=2))
    print(f"bundle: {out} ({len(fig.runs)} runs)")
    return out


if __name__ == "__main__":
    main()
