"""Cluster bundle of a v1 case: everything a GPU node needs, no MATLAB on the cluster.

    python tools/real_data/bundle.py <case_root> <out_dir>

``<case_root>`` is ``<work>/<case>`` of ``run_case.py`` (``<case>.mat`` settings and
``gt/<case>/`` MATLAB ground truth; ``run_case.py <case> <work> --prepare-only`` writes just
those). The bundle, to copy to the cluster (``scp -r`` / ``rsync -a``)::

    <out>/settings_cpu.toml   Solver 3DC (OMP binary)
    <out>/settings_gpu.toml   Solver 3DG (CUDA binary + CuPy)
    <out>/ground_truth.h5     the MATLAB ground truth, converted
    <out>/geometries/<geom>/  vessel STL + GeometryProperties.mat (what the medium needs)
    <out>/reference/          RF of the Mac runs, when the case was run there (MATLAB Frame_*.mat
                              and pyproteus CPU rf.h5), for ``compare_rf.py``
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path


def main(root: Path, out: Path) -> None:
    name = root.name
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable, "-m", "pyproteus", "import-matlab", str(root / f"{name}.mat"),
            "--ground-truth", str(root / "gt" / name), "--out", str(out / "_import"), "--force",
        ],
        check=True,
    )  # fmt: skip
    toml = (out / "_import" / "settings.toml").read_text()
    for solver, fname in (("3DC", "settings_cpu.toml"), ("3DG", "settings_gpu.toml")):
        new, n = re.subn(r'(?m)^(Solver\s*=\s*)"[^"]*"', rf'\1"{solver}"', toml)
        assert n == 1, "Solver line not found in the converted settings"
        (out / fname).write_text(new)
    shutil.move(out / "_import" / "ground_truth.h5", out / "ground_truth.h5")
    shutil.rmtree(out / "_import")
    geom = re.search(r'(?m)^Folder\s*=\s*"([^"]+)"', toml)
    stl = re.search(r'(?m)^STLfile\s*=\s*"([^"]+)"', toml)
    assert geom and stl, "Geometry.Folder / STLfile not found"
    gsrc = None
    for cand in (
        root.parent / "geometries",
        Path(__import__("os").environ.get("PYPROTEUS_GEOMETRIES_PATH", ".")),
    ):
        if (cand / geom.group(1) / stl.group(1)).is_file():
            gsrc = cand / geom.group(1)
            break
    assert gsrc is not None, f"{geom.group(1)}/{stl.group(1)} not found (PYPROTEUS_GEOMETRIES_PATH)"
    gdst = out / "geometries" / geom.group(1)
    gdst.mkdir(parents=True, exist_ok=True)
    for f in (stl.group(1), "GeometryProperties.mat"):
        shutil.copy2(gsrc / f, gdst / f)
    ref = out / "reference"
    if (root / "results" / name).is_dir():
        shutil.copytree(root / "results" / name, ref / "matlab", dirs_exist_ok=True)
    if (root / "py" / "rf" / "rf.h5").is_file():
        (ref / "pyproteus_cpu").mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / "py" / "rf" / "rf.h5", ref / "pyproteus_cpu" / "rf.h5")
    print(f"bundle: {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
