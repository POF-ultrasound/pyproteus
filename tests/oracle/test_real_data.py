"""Full pipeline vs MATLAB PROTEUS on real data (1.0 piece B): geometry → streamlines →
``main_RF`` → DAS, for the renal tree, the mouse brain and a generated pipe.

Cases: ``tools/v1/cases.py`` (``*_ci`` sizes: minutes each on a laptop CPU; the ``*_full``
sizes are run by hand, see ``docs/dev/v1-real-data.md``). Per stage, against D-13:

* ground truth: positions ≤ 1e-9 m (D-42), same stream numbers and radii;
* RF: ≤ 1e-3 × max (D-24) on the total; the bubble part (RF minus the transducer's transmit)
  relative to the total RF max (D-42; the bubble-relative error is logged, B-320);
* DAS: the same RF through both beamformers ≤ 1e-6 (linear image, D-18); the end-to-end
  image difference is reported (no D-13 class, bound 1e-2).

Needs the geometries under ``PYPROTEUS_GEOMETRIES_PATH`` (``renal_tree/``, ``mouse_brain/``
with ``vtu.mat``: ``tools/fetch_geometries.py --vtu``; the pipe is generated), MATLAB with
k-Wave, and k-wave-python's binary.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "v1"))
try:  # conda's shared libraries before matlab.engine (B-1, B-11)
    from tracer_bullet import kwave_tracer as kt

    kt.preload_before_engine()
    HAVE_KWAVE = True
except ImportError:
    HAVE_KWAVE = False

import cases  # noqa: E402

pytestmark = pytest.mark.slow

NAMES = ["renal_ci", "brain_ci", "pipe_ci"]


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
def results(keng: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict]:
    """Case results, computed on first use (one MATLAB session for all)."""
    cache: dict[str, dict] = {}
    root = tmp_path_factory.mktemp("v1")

    def get(name: str) -> dict:
        if name not in cache:
            from pipe_geometry import write_pipe_geometry

            case = cases.CASES[name]
            if case.geometry == "pipe":
                import dataclasses

                gp = root / "geometries"
                if not (gp / "pipe").is_dir():
                    write_pipe_geometry(gp)
                case = dataclasses.replace(case, geometries_path=gp)
            elif not all(
                (case.gp / case.geometry / f).is_file()
                for f in ("vtu.mat", "inlet.mat", "GeometryProperties.mat")
            ):
                pytest.skip(f"{case.geometry}/vtu.mat not under PYPROTEUS_GEOMETRIES_PATH")
            cache[name] = cases.run_case(
                cases.with_center(case), root / name, keng, kt, log=lambda *_: None
            )
            print(f"\n{name}: " + json.dumps({k: v for k, v in cache[name].items() if k != "case"}))
        return cache[name]

    return get  # type: ignore[return-value]


@pytest.mark.parametrize("name", NAMES)
def test_ground_truth(results: Any, name: str) -> None:
    gt = results(name)["ground_truth"]
    assert gt["max_stream_number"] >= 1
    assert gt["same_stream_numbers"] and gt["radii_equal"]
    assert gt["max_position_error_m"] <= cases.GT_ABS, gt  # 1e-9 m (D-42)


@pytest.mark.parametrize("name", NAMES)
def test_rf_bubble_part(results: Any, name: str) -> None:
    """Bubble-part error (transmit-only RF removed in both codes) ≤ 1e-3 × the total RF max (D-42);
    the error relative to the bubble part itself is logged only (B-320)."""
    rf = results(name)["rf"]
    err = np.max(rf["bubble_part_error_vs_total"])
    print(
        f"{name}: bubble part {err:.2e} of the RF max; relative to the bubble part "
        f"{np.max(rf['bubble_part_error']):.2e} (diagnostic)"
    )
    assert err <= cases.BUBBLE_PART, rf["bubble_part_error_vs_total"]


@pytest.mark.parametrize("name", NAMES)
def test_rf(results: Any, name: str) -> None:
    rf = results(name)["rf"]
    assert rf["same_bubble_count"], rf["bubbles_in_grid_python"]
    assert min(map(min, rf["bubbles_in_grid_python"])) >= 5  # bubbles in every frame and pulse
    assert rf["transmit_only_error"] <= 1e-5
    assert rf["bubble_part_over_total"] > 1e-5  # the bubble echoes are a real part of the signal
    assert np.max(rf["total_error"]) <= cases.RF_REL, rf["total_error"]


@pytest.mark.parametrize("name", NAMES)
def test_das(results: Any, name: str) -> None:
    das = results(name)["das"]
    assert das["axes_equal"]
    assert das["same_rf_max_abs"] <= cases.DAS_SINGLE, das
    assert das["end_to_end_max_abs"] <= cases.DAS_END_TO_END, das
