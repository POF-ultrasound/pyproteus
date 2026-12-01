"""``update_derived_settings`` vs MATLAB's ``update_derived_settings``/``write_to_file`` chain."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from pyproteus import config
from pyproteus.config import update_derived_settings
from tests.oracle.main_rf_case import Case, matlab_settings

CASES = [
    Case(name="a"),
    Case(name="b", n_el=16, ppw=6.0, element_height=3e-3, start_depth=10e-3, diagonal=(6e-3,) * 3),
]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_update_derived_settings(matlab_engine, oracle, tmp_path, case) -> None:
    matlab_settings(matlab_engine, oracle.path, replace(case))
    f = tmp_path / "S.mat"
    matlab_engine.eval(f"save('{f}', '-struct', 'S');", nargout=0)
    ref = config.load_settings_mat(f)
    # the same inputs from Python: strip every derived field, derive again
    s = ref.model_copy(deep=True)
    s.SimulationParameters.SamplingRate = None
    s.SimulationParameters.GridSize = None
    s.Transmit.Delays = None
    s.Transmit.Apodization = None
    for k in ("Xmin", "Xmax", "Ymin", "Ymax", "Zmin", "Zmax", "Vertices"):
        setattr(s.Geometry.Domain, k, None)
    s.Geometry.Domain.Margin = None
    out = update_derived_settings(s)
    for k in ("Xmin", "Xmax", "Ymin", "Ymax", "Zmin", "Zmax", "Margin"):
        assert getattr(out.Geometry.Domain, k) == pytest.approx(getattr(ref.Geometry.Domain, k))
    np.testing.assert_allclose(out.Geometry.Domain.Vertices, ref.Geometry.Domain.Vertices)
    np.testing.assert_allclose(out.Geometry.Center, ref.Geometry.Center)
    assert out.SimulationParameters.SamplingRate == pytest.approx(
        ref.SimulationParameters.SamplingRate, rel=1e-12
    )
    assert out.SimulationParameters.GridSize == pytest.approx(
        ref.SimulationParameters.GridSize, rel=1e-12
    )
    np.testing.assert_allclose(out.Transmit.Delays, ref.Transmit.Delays, rtol=1e-12, atol=1e-18)
    np.testing.assert_array_equal(out.Transmit.Apodization, ref.Transmit.Apodization)
    # derived settings are idempotent
    again = update_derived_settings(out)
    assert again.model_dump() is not None
    assert again.SimulationParameters.SamplingRate == out.SimulationParameters.SamplingRate
