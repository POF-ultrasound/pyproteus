"""1.0 piece B: real-data pipeline cases (geometry → streamlines → ``main_RF`` → DAS) vs MATLAB.

Builds on ``tools/m4/pipeline_case.py`` (``PipelineCase``): same stages, bigger cases, real
geometries (renal tree, mouse brain) and a generated pipe (``pipe_geometry.py``).

Case sizes (``CASES``): ``small`` is the M4 case; ``*_ci`` are the pytest sizes (minutes on a
laptop CPU); ``*_full`` are larger runs for the developer's machine or cluster (see
``docs/dev/v1-real-data.md`` for the commands). The box is a cube of the vessel tree
(``box_center`` in the vessel frame, found with ``find_center``) embedded in the medium.
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.oracle.main_rf_case import (
    bubble_errors,
    run_matlab_main_rf,
    run_matlab_transmit_only,
    total_errors,
    transmit_only_rf,
)

from m4 import pipeline_case as pc

#: MATLAB PROTEUS oracle checkout (read-only): ``$PYPROTEUS_ORACLE``, else a sibling checkout
#: ``../PROTEUS-cleaning/PROTEUS-oracle`` next to this repository.
ORACLE = Path(
    os.environ.get(
        "PYPROTEUS_ORACLE",
        Path(__file__).resolve().parents[2].parent / "PROTEUS-cleaning" / "PROTEUS-oracle",
    )
)
MODS = (
    "GUIfunctions",
    "acoustic-module",
    "microbubble-simulator",
    "streamline-module",
    "delay-and-sum",
    "mesh-voxelisation",
    "time-estimation",
)

#: D-13 classes used by the report
GT_ABS = 1e-9  # ground truth positions, m, same stream, ode23 (D-42, B-321)
RF_REL = 1e-3  # end-to-end RF (D-24)
BUBBLE_PART = 1e-3  # bubble-part error relative to the total RF max (D-42); the bubble-relative
# error ("bubble_part_error") is logged as a diagnostic only
DAS_SINGLE = 1e-6  # DAS image of the same single-precision RF, linear magnitude (D-18)
DAS_END_TO_END = 1e-2  # no D-13 class: RF 1e-3 × max through the DAS gain; informative


@dataclass
class V1Case(pc.PipelineCase):
    """A pipeline case plus the element count/size knobs of a realistic transducer."""

    cell: float = 6e-6  # vessel mesh cell (m), unit of the ground-truth error


def _case(name, geometry, **kw) -> V1Case:
    return V1Case(name=name, geometry=geometry, **kw)


CASES: dict[str, V1Case] = {
    # renal tree (rat, shipped), 9L-D 5.3 MHz as in the paper (Part I, Fig. 11b)
    "renal_ci": _case(
        "renal_ci",
        "renal_tree",
        transducer="9L-D",
        n_el=32,
        element_height=3e-3,
        ppw=4.0,
        box=6e-3,
        n_bubbles=120,
        n_frames=3,
        start_depth=4e-3,
    ),
    "renal_full": _case(
        "renal_full",
        "renal_tree",
        transducer="9L-D",
        n_el=96,
        element_height=6e-3,
        ppw=6.0,
        box=10e-3,
        n_bubbles=500,
        n_frames=10,
        start_depth=6e-3,
    ),
    # mouse brain arteriole (the paper's; no rat brain in Zenodo 10573662), L22-14v 18 MHz.
    # The vessel's bounding box is 0.3 x 0.3 x 1.2 mm, hence the small box.
    "brain_ci": _case(
        "brain_ci",
        "mouse_brain",
        transducer="L22-14v",
        n_el=32,
        element_height=1.6e-3,
        ppw=4.0,
        box=1.6e-3,
        n_bubbles=40,
        n_frames=3,
        start_depth=2e-3,
        frame_rate=250.0,
        cell=1.28e-7,
    ),
    "brain_full": _case(
        "brain_full",
        "mouse_brain",
        transducer="L22-14v",
        n_el=128,
        element_height=1.6e-3,
        ppw=6.0,
        box=2e-3,
        n_bubbles=100,
        n_frames=10,
        start_depth=3e-3,
        cell=1.28e-7,
    ),
    # generated straight pipe (1.2 mm diameter, 8 mm long, Poiseuille 0.1 m/s), P4-1 2.5 MHz
    "pipe_ci": _case(
        "pipe_ci",
        "pipe",
        n_el=32,
        element_height=3e-3,
        ppw=4.0,
        box=6e-3,
        n_bubbles=60,
        n_frames=3,
        start_depth=4e-3,
        cell=4e-5,
    ),
    "pipe_full": _case(
        "pipe_full",
        "pipe",
        n_el=96,
        element_height=8e-3,
        ppw=6.0,
        box=8e-3,
        n_bubbles=300,
        n_frames=10,
        start_depth=6e-3,
        cell=4e-5,
    ),
}
# vessel-frame centres of the boxes: set by ``find_center`` (see ``set_centers`` below)
CENTERS: dict[str, tuple[float, float, float]] = {
    "renal_ci": (0.0125001, 0.0073001, 0.0115501),
    "brain_ci": (0.0005944, 0.0001694, 0.0006817),
    "renal_full": (0.0117201, 0.0077378, 0.0124816),
    "brain_full": (0.0005876, 0.0001176, 0.0006542),
}


def pipe_center(length: float = 8e-3, radius: float = 6e-4) -> tuple[float, float, float]:
    return (length / 2, radius, radius)


def find_center(case: V1Case, n: int = 400, frames: int = 3, seed: int = 5) -> tuple:
    """Box centre (vessel frame) holding the most bubbles, from a quick ``cell_crossing`` run."""
    from scipy.spatial import cKDTree

    from pyproteus.flow import generate_streamlines_from_folder

    gt = generate_streamlines_from_folder(
        case.gp / case.geometry,
        n_bubbles=n,
        n_pulses=1,
        n_frames=frames,
        frame_rate=case.frame_rate,
        size_distribution=([0.5, 0.5], [1e-6, 3e-6]),
        integrator="cell_crossing",
        rng=seed,
    )
    pts = gt.positions.reshape(-1, 3)
    tree = cKDTree(pts)
    r = 0.4 * case.box  # keep the bubbles 10 % of the box away from its faces
    counts = np.array([len(x) for x in tree.query_ball_point(pts, r, p=np.inf)])
    return tuple(float(f"{v:.7f}") for v in pts[counts.argmax()])


def with_center(case: V1Case) -> V1Case:
    c = CENTERS.get(case.name)
    if case.geometry == "pipe":
        c = pipe_center()
    if c is None:
        raise KeyError(f"no box centre for {case.name}: run tools/v1/run_case.py --find-center")
    return dataclasses.replace(case, box_center=c)


def start_engine(kt: Any) -> Any:
    """MATLAB engine (or ``$PYPROTEUS_MATLAB_SESSION``) with the PROTEUS paths and k-Wave."""
    import os

    kt.preload_before_engine()
    import matlab.engine

    session = os.environ.get("PYPROTEUS_MATLAB_SESSION")
    eng = (
        matlab.engine.connect_matlab(session)
        if session
        else matlab.engine.start_matlab("-nodesktop -nosplash")
    )
    eng.addpath(str(ORACLE), nargout=0)
    for m in MODS:
        eng.addpath(eng.genpath(str(ORACLE / m)), nargout=0)
    eng.addpath(str(Path(__file__).resolve().parents[2] / "tests" / "oracle" / "shims"), nargout=0)
    kt.prepare_engine(eng)
    return eng


def linear_image(img: np.ndarray) -> np.ndarray:
    """Log-compressed ``IMG`` (dB) back to linear magnitude (1 at the peak)."""
    return 10.0 ** (np.asarray(img, dtype=np.float64) / 20.0)


def matlab_das(eng: Any, folder: Path, settings: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eng.eval(
        f"[pyp_I__, pyp_x__, pyp_y__] = DAS_reconstruction('{folder}', '{settings}');", nargout=0
    )
    out = tuple(
        np.asarray(eng.workspace[k], dtype=np.float64) for k in ("pyp_I__", "pyp_x__", "pyp_y__")
    )
    eng.eval("clear pyp_I__ pyp_x__ pyp_y__", nargout=0)
    # MATLAB drops a trailing singleton dimension: one frame comes back 2-D (B-322)
    return (np.atleast_3d(out[0]), out[1], out[2])


def bubble_errors_vs_total(ref: list, py: list, t_py: list, t_ref: list) -> np.ndarray:
    """``max|(RF_m - T_m) - (RF_p - T_p)| / max|RF_m|`` per frame and pulse (D-42): the error of
    the bubble part (each code's transmit-only RF removed) relative to the total RF maximum."""
    out = np.zeros((len(ref), len(t_py)))
    for m, (r, q) in enumerate(zip(ref, py, strict=True)):
        for k in range(len(t_py)):
            a = np.asarray(r.rf[k], float)
            b = np.asarray(q.rf[k], float)
            out[m, k] = np.abs((a - t_ref[k]) - (b - t_py[k])).max() / np.abs(a).max()
    return out


def prepare_only(case: V1Case, root: Path, eng: Any, kt: Any) -> None:
    """Settings ``<root>/<name>.mat`` and the MATLAB ground truth ``<root>/gt/<name>`` only."""
    root.mkdir(parents=True, exist_ok=True)
    pc.matlab_settings_file(eng, ORACLE, root, case)
    pc.matlab_generate(eng, root, case)
    print(f"prepared {root}")


def gt_stats(gt: Any, mat: tuple, cell: float) -> dict[str, Any]:
    e = pc.ground_truth_errors(gt, mat, cell)
    vel = np.abs(gt.velocities - mat[1])
    return {
        "max_position_error_cells": float(e["err"].max()),
        "max_position_error_m": float(e["err"].max() * cell),
        "n_bubbles_over_1e-9": int((e["err"] > 1e-9).sum()),
        "same_stream_numbers": bool(e["same_stream"].all()),
        "radii_equal": bool(e["radii_equal"]),
        "max_stream_number": int(gt.stream_numbers.max()),
        "max_velocity_error": float(vel.max()),
    }


def run_case(
    case: V1Case, root: Path, eng: Any, kt: Any, *, das: bool = True, log: Any = print
) -> dict[str, Any]:
    """MATLAB and pyproteus through all stages; returns the measured numbers (JSON-able)."""
    t0 = time.time()
    res: dict[str, Any] = {"case": dataclasses.asdict(case), "timing_s": {}}
    res["case"]["geometries_path"] = str(case.gp)

    def stamp(name: str) -> None:
        res["timing_s"][name] = float(f"{time.time() - t0:.1f}")
        log(f"[{case.name}] {name} done at {res['timing_s'][name]} s")

    root.mkdir(parents=True, exist_ok=True)
    lp = pc.local_paths_file(root, ORACLE, kt, case.gp)
    sfile = pc.matlab_settings_file(eng, ORACLE, root, case)
    mat_dir = pc.matlab_generate(eng, root, case)
    stamp("matlab_streamlines")
    mat = pc.read_matlab_gt(mat_dir, case.n_frames, case.n_seq)
    gt = pc.python_generate(sfile, case)
    stamp("python_streamlines")
    res["ground_truth"] = gt_stats(gt, mat, case.cell)

    ref = run_matlab_main_rf(eng, sfile, mat_dir, root / "results" / case.name, lp, case.seed)
    stamp("matlab_main_rf")
    py = pc.python_rf(sfile, gt, root / "py", case, kt, step_control="shared")
    stamp("python_main_rf")
    n_in = [[int(np.asarray(b["radii"]).size) for b in f.bubbles] for f in py]
    n_ref = [[int(np.asarray(b["radii"]).size) for b in f.bubbles] for f in ref]
    t_py = transmit_only_rf(
        sfile, mat_dir, binary_path=kt.WRAPPER, binary_env=kt.binary_env(), seed=case.seed
    )
    t_ref = run_matlab_transmit_only(eng, sfile, lp, case.seed)
    stamp("transmit_only")
    res["rf"] = {
        "bubbles_in_grid_python": n_in,
        "bubbles_in_grid_matlab": n_ref,
        "same_bubble_count": n_in == n_ref,
        "total_error": total_errors(ref, py).tolist(),
        "bubble_part_error": bubble_errors(ref, py, t_py, t_ref).tolist(),  # diagnostic
        "bubble_part_error_vs_total": bubble_errors_vs_total(ref, py, t_py, t_ref).tolist(),
        "transmit_only_error": float(
            max(np.abs(a - b).max() / np.abs(a).max() for a, b in zip(t_ref, t_py, strict=True))
        ),
        "dt_rel_diff": float(max(abs(q.dt / r.dt - 1) for r, q in zip(ref, py, strict=True))),
        "bubble_part_over_total": float(
            max(
                np.abs(np.asarray(q.rf[k], float) - t_py[k]).max()
                / np.abs(np.asarray(q.rf[k], float)).max()
                for q in py
                for k in range(case.n_seq)
            )
        ),
    }
    # RF numbers kept if the DAS stage fails; "partial" is dropped by the final write
    (root / f"{case.name}_result.json").write_text(json.dumps({**res, "partial": True}, indent=2))
    if das:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from pyproteus.reconstruction import das_reconstruction

            img_m, xm, ym = matlab_das(eng, root / "results" / case.name, sfile)
            stamp("matlab_das")
            # (i) same RF (MATLAB's) through both beamformers: the DAS parity itself
            img_pm, xp, yp = das_reconstruction(
                root / "results" / case.name, sfile, proteus_compat=True
            )
            # (ii) end to end: pyproteus RF through pyproteus DAS vs MATLAB RF through MATLAB DAS
            img_pp, _, _ = das_reconstruction(root / "py" / "rf", sfile, proteus_compat=True)
        stamp("python_das")
        lm = linear_image(img_m)
        # Pixels at depth exactly 0 are left out: their apodization is an ulp tie (Q-243, B-323)
        deep = np.asarray(xm).ravel() > 0
        res["das"] = {
            "shape": list(lm.shape),
            "axes_equal": bool(np.allclose(xp, xm.ravel()) and np.allclose(yp, ym.ravel())),
            "same_rf_max_abs": float(np.abs(linear_image(img_pm) - lm)[deep].max()),
            "end_to_end_max_abs": float(np.abs(linear_image(img_pp) - lm)[deep].max()),
        }
        np.savez_compressed(
            root / f"{case.name}_images.npz", matlab=img_m, py_same_rf=img_pm, py=img_pp, x=xm, y=ym
        )
    res["timing_s"]["total"] = float(f"{time.time() - t0:.1f}")
    (root / f"{case.name}_result.json").write_text(json.dumps(res, indent=2))
    return res


def verdict(res: dict[str, Any]) -> dict[str, bool]:
    """Pass/fail per stage against the D-13 classes."""
    gt, rf = res["ground_truth"], res["rf"]
    out = {
        "ground_truth": gt["max_position_error_m"] < GT_ABS
        and gt["same_stream_numbers"]
        and gt["radii_equal"],
        "rf_total": max(np.ravel(rf["total_error"])) <= RF_REL and rf["same_bubble_count"],
        "rf_bubble_part": max(np.ravel(rf["bubble_part_error_vs_total"])) <= BUBBLE_PART,
    }
    if "das" in res:
        out["das_same_rf"] = (
            res["das"]["same_rf_max_abs"] <= DAS_SINGLE and res["das"]["axes_equal"]
        )
        out["das_end_to_end"] = res["das"]["end_to_end_max_abs"] <= DAS_END_TO_END
    return out
