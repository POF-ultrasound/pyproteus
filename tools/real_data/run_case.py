"""Run one real-data case through MATLAB PROTEUS and pyproteus; print and save the numbers.

    PYPROTEUS_GEOMETRIES_PATH=<dir with renal_tree/ mouse_brain/> \\
    PYTHONPATH=src:. python tools/real_data/run_case.py <case> <work_dir> [--no-das] [--bubbles N]
        [--frames N] [--find-center]

``<case>``: a key of ``CASES`` in ``tools/real_data/cases.py`` (``renal_ci``, ``brain_ci``,
``pipe_ci``, ``*_full``).
``--find-center`` prints the box centre (vessel frame) of a case and exits. The pipe geometry is
generated into ``<work_dir>/geometries/pipe``. Starts MATLAB (or ``$PYPROTEUS_MATLAB_SESSION``).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kwave_oracle import runners as kt

kt.preload_before_engine()
import cases  # noqa: E402
import pipe_geometry  # noqa: E402


def prepare(case: cases.RealDataCase, root: Path) -> cases.RealDataCase:
    """Geometry folder for the pipe; box centre from the table."""
    if case.geometry == "pipe":
        gp = root / "geometries"
        if not (gp / "pipe" / "vtu.mat").is_file():
            pipe_geometry.write_pipe_geometry(gp)
        case = dataclasses.replace(case, geometries_path=gp)
    return case


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=sorted(cases.CASES))
    ap.add_argument("root", type=Path)
    ap.add_argument("--no-das", action="store_true")
    ap.add_argument("--bubbles", type=int)
    ap.add_argument("--frames", type=int)
    ap.add_argument("--find-center", action="store_true")
    ap.add_argument(
        "--prepare-only", action="store_true", help="settings + MATLAB ground truth only"
    )
    a = ap.parse_args()
    case = prepare(cases.CASES[a.case], a.root)
    if a.bubbles:
        case = dataclasses.replace(case, n_bubbles=a.bubbles)
    if a.frames:
        case = dataclasses.replace(case, n_frames=a.frames)
    if a.find_center:
        print(a.case, cases.find_center(case))
        return
    case = cases.with_center(case)
    eng = cases.start_engine(kt)
    if a.prepare_only:
        cases.prepare_only(case, a.root / case.name, eng, kt)
        return
    res = cases.run_case(case, a.root / case.name, eng, kt, das=not a.no_das)
    print(json.dumps({k: v for k, v in res.items() if k != "case"}, indent=1))
    print("verdict:", cases.verdict(res))


if __name__ == "__main__":
    main()
