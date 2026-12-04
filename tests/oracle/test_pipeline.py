"""Full pipeline vs MATLAB PROTEUS: geometry → streamlines → ``main_RF`` (M4 "Done when").

Case: ``tools/m4/pipeline_case.py`` (renal tree, a 4 mm box of the vessel tree embedded in the
medium, 40 bubbles, 2 frames, pulse inversion, 4-element transducer, PPW 3).

* ground truth: MATLAB ``generate_streamlines`` and pyproteus ``integrator="ode23"`` with
  ``MatlabRNG(seed)`` and the same settings: positions to 1e-9 voxel, same stream numbers
  and radii (D-13);
* RF: MATLAB ``main_RF`` on its ground truth, pyproteus ``main_RF`` on its own (HDF5, D-38):
  ≤ 1e-3 × max (D-24), and the bubble part (RF minus the transducer's transmit) in the same class;
* ``cell_crossing`` (the default tracer, D-39): runs end to end; the RF change is printed.

Needs ``renal_tree/vtu.mat`` and ``maa.stl`` under ``PYPROTEUS_GEOMETRIES_PATH``
(``tools/fetch_geometries.py --vtu``), k-wave-python's binary and MATLAB k-Wave.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests import parity
from tests.oracle.main_rf_case import (
    bubble_errors,
    run_matlab_main_rf,
    run_matlab_transmit_only,
    total_errors,
    transmit_only_rf,
)

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
try:  # conda's shared libraries before matlab.engine (B-1, B-11)
    from tracer_bullet import kwave_tracer as kt

    kt.preload_before_engine()
    HAVE_KWAVE = True
except ImportError:
    HAVE_KWAVE = False

from m4 import pipeline_case as pc  # noqa: E402

RF_REL = 1e-3  # D-24

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not pc.have_geometry(),
        reason="renal_tree vtu.mat/maa.stl not under PYPROTEUS_GEOMETRIES_PATH "
        "(tools/fetch_geometries.py --vtu)",
    ),
]

CASE = pc.PipelineCase()


@pytest.fixture(scope="module")
def keng(matlab_engine: Any, oracle: Any) -> Any:
    if not HAVE_KWAVE:
        pytest.skip("k-wave-python needed")
    if not (kt.KWAVE_MATLAB / "kspaceFirstOrder3DC.m").is_file():
        pytest.skip(f"MATLAB k-Wave not found at {kt.KWAVE_MATLAB} (set KWAVE_MATLAB_PATH)")
    if not kt.binary_available():
        pytest.skip("k-Wave binary does not start: run tools/tracer_bullet/setup_libs.sh")
    kt.prepare_engine(matlab_engine)
    yield matlab_engine
    matlab_engine.rmpath(str(kt.KWAVE_MATLAB), nargout=0)


@pytest.fixture(scope="module")
def run(keng: Any, oracle: Any, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """MATLAB and pyproteus results of the case, computed once."""
    root = tmp_path_factory.mktemp("pipeline")
    lp = pc.local_paths_file(root, oracle.path, kt)
    sfile = pc.matlab_settings_file(keng, oracle.path, root, CASE)
    mat_dir = pc.matlab_generate(keng, root, CASE)
    mat = pc.read_matlab_gt(mat_dir, CASE.n_frames, CASE.n_seq)
    gt = pc.python_generate(sfile, CASE)
    ref = run_matlab_main_rf(keng, sfile, mat_dir, root / "results" / CASE.name, lp, CASE.seed)
    py = pc.python_rf(sfile, gt, root / "py", CASE, kt, step_control="shared")
    t_ref = run_matlab_transmit_only(keng, sfile, lp, CASE.seed)
    t_py = transmit_only_rf(
        sfile, mat_dir, binary_path=kt.WRAPPER, binary_env=kt.binary_env(), seed=CASE.seed
    )
    return dict(root=root, sfile=sfile, mat=mat, gt=gt, ref=ref, py=py, t_ref=t_ref, t_py=t_py)


def test_ground_truth(run: dict) -> None:
    """Same stream, ode23: positions agree to rounding, same stream numbers, radii, velocities."""
    gt, mat = run["gt"], run["mat"]
    assert gt.stream_numbers.max() >= 1
    e = pc.ground_truth_errors(gt, mat)
    assert e["err"].max() < 1e-9, e["err"]  # voxels (cell = pc.CELL)
    assert e["same_stream"].all()
    assert e["radii_equal"]
    np.testing.assert_allclose(gt.velocities, mat[1], rtol=1e-9, atol=1e-12)


def test_rf(run: dict) -> None:
    ref, py = run["ref"], run["py"]
    assert len(ref) == len(py) == CASE.n_frames
    n_in = [[np.asarray(b["radii"]).size for b in f.bubbles] for f in py]
    assert [[np.asarray(b["radii"]).size for b in f.bubbles] for f in ref] == n_in
    assert min(map(min, n_in)) >= 5  # the box holds bubbles in every frame and pulse
    for r, q in zip(ref, py, strict=True):
        assert q.dt == pytest.approx(r.dt, rel=1e-12)
    t_err = max(
        np.abs(a - b).max() / np.abs(a).max()
        for a, b in zip(run["t_ref"], run["t_py"], strict=True)
    )
    parity.record("transmit-only RF vs MATLAB (k-Wave class)", t_err, 1e-5)
    assert t_err <= 1e-5
    tot = float(total_errors(ref, py).max())
    bub = float(bubble_errors(ref, py, run["t_py"], run["t_ref"]).max())
    print(f"pipeline RF: total {tot:.2e}, bubble part {bub:.2e}")
    sig = max(
        np.abs(np.asarray(q.rf[k], float) - run["t_py"][k]).max()
        / np.abs(np.asarray(q.rf[k], float)).max()
        for q in py
        for k in range(CASE.n_seq)
    )
    print(f"bubble part / total RF: {sig:.2e}")
    assert sig > 1e-5  # the bubble echoes are a real part of the signal
    parity.record("end-to-end RF, × max|RF| (D-24)", tot, RF_REL)
    assert tot <= RF_REL
    parity.record("bubble echoes in the RF, × max (D-24)", bub, RF_REL)
    assert bub <= RF_REL


def test_cell_crossing_default(run: dict, keng: Any) -> None:
    """The default tracer runs end to end; report how much the RF moves (informative)."""
    gt2 = pc.python_generate(run["sfile"], CASE, integrator="cell_crossing")
    assert gt2.positions.shape == run["gt"].positions.shape
    py2 = pc.python_rf(run["sfile"], gt2, run["root"] / "py_cc", CASE, kt, step_control="shared")
    tot, bub = pc.rf_change(py2, run["py"], run["t_py"])
    print(f"cell_crossing vs ode23: total {tot:.2e} of max RF, bubble part {bub:.2e}")
    assert len(py2) == CASE.n_frames
