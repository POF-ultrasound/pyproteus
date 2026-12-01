"""``update_derived_settings`` (no MATLAB; the oracle comparison is in tests/oracle)."""

from __future__ import annotations

import numpy as np

from pyproteus.config import default_settings, update_derived_settings


def test_default_settings_in_fresh_process() -> None:
    """B-262: the first call in a process must not hit the medium/acoustic import cycle."""
    import subprocess
    import sys

    code = "from pyproteus.config import default_settings; default_settings('renal_tree')"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]


def test_defaults_become_runnable() -> None:
    s = default_settings("renal_tree")
    out = update_derived_settings(s)
    assert s.SimulationParameters.SamplingRate is None  # input untouched
    sp, med, tx = out.SimulationParameters, out.Medium, out.Transmit
    assert sp.GridSize == np.float64(
        med.SpeedOfSound / (tx.CenterFrequency * sp.PointsPerWavelength)
    )
    assert out.Geometry.Domain.Xmax > out.Geometry.Domain.Xmin
    assert np.shape(out.Geometry.Domain.Vertices) == (8, 3)
    assert np.shape(tx.Delays)[-1] == out.Transducer.NumberOfElements
    again = update_derived_settings(out)
    assert again.SimulationParameters.SamplingRate == sp.SamplingRate
    np.testing.assert_array_equal(again.Geometry.Domain.Vertices, out.Geometry.Domain.Vertices)
