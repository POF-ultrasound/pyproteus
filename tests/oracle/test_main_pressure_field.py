"""``main_pressure_field`` end to end vs MATLAB PROTEUS (1.0 mode audit, D-41).

MATLAB runs ``main_pressure_field.m`` unchanged (oracle 8d37938, k-Wave MATLAB
1.4.1, ``kspaceFirstOrder3DC`` on the D-10 binary) on settings it writes itself
(``tests/oracle/main_rf_case.py``) after ``rng(seed, 'twister')``; pyproteus runs
:func:`pyproteus.acoustic.main_pressure_field` on the same file with
``MatlabRNG(seed)``. The peak positive and negative pressure maps in the planes
``z ≈ 0`` and ``y ≈ 0`` are compared at the k-Wave class (1e-5 × max).
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pyproteus.numerics import MatlabRNG
from tests import parity
from tests.oracle.main_rf_case import Case, build, write_local_paths

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
try:  # conda's shared libraries before matlab.engine (B-1, B-11)
    from tracer_bullet import kwave_tracer as kt

    kt.preload_before_engine()
    HAVE_KWAVE = True
except ImportError:
    HAVE_KWAVE = False

KWAVE_REL = 1e-5
CASES = {
    "tiny-linear": Case(name="pf_tiny"),
    "small-linear": Case(name="pf_small", n_el=8, ppw=4.0, element_height=2e-3, seed=3),
}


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


def run_matlab(eng: Any, settings_file: Path, save: Path, local_paths: Path, seed: int) -> dict:
    from pyproteus.config import loadmat

    saved = eng.path(nargout=1)
    old_env = eng.getenv("PROTEUS_LOCAL_PATHS", nargout=1)
    try:
        eng.setenv("PROTEUS_LOCAL_PATHS", str(local_paths), nargout=0)
        eng.eval(
            f"rng({seed}, 'twister'); warning('off','all');"
            f"pyp_log__ = evalc(\"main_pressure_field('{settings_file}', '{save.name}')\");"
            "warning('on','all');",
            nargout=0,
        )
    finally:
        eng.setenv("PROTEUS_LOCAL_PATHS", old_env, nargout=0)
        eng.path(saved, nargout=0)
        eng.eval("clear pyp_log__", nargout=0)
    return loadmat(save / "pressure_maps.mat", ["sensor_data_xy", "sensor_data_xz"])


@pytest.mark.parametrize("key", list(CASES))
def test_main_pressure_field(keng: Any, oracle: Any, tmp_path: Path, key: str) -> None:
    from pyproteus.acoustic import main_pressure_field

    case = replace(CASES[key])
    lp = write_local_paths(tmp_path, kt.KWAVE_MATLAB, kt.WRAPPER_DIR, oracle.path)
    settings_file, _ = build(keng, oracle.path, tmp_path, case)
    ref = run_matlab(keng, settings_file, tmp_path / "results" / case.name, lp, case.seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        maps = main_pressure_field(
            settings_file, tmp_path / "py", rng=MatlabRNG(case.seed), binary_path=kt.WRAPPER,
            binary_env=kt.binary_env(),
        )  # fmt: skip
    pairs = {
        "xy p_max": (maps.xy_p_max, ref["sensor_data_xy"]["p_max"]),
        "xy p_min": (maps.xy_p_min, ref["sensor_data_xy"]["p_min"]),
        "xz p_max": (maps.xz_p_max, ref["sensor_data_xz"]["p_max"]),
        "xz p_min": (maps.xz_p_min, ref["sensor_data_xz"]["p_min"]),
    }
    for name, (py, mat) in pairs.items():
        mat = np.asarray(mat, dtype=np.float64)
        py = np.asarray(py, dtype=np.float64)
        assert py.shape == mat.shape, name
        scale = np.abs(mat).max()
        assert scale > 0, name
        err = np.abs(py - mat).max() / scale
        parity.record(f"pressure map {name}, × max", err, KWAVE_REL, cls="k-Wave 1e-5 rel")
        assert err <= KWAVE_REL, (name, err)
