"""``hybrid_simulator.m`` on a frame without bubbles (B-331).

MATLAB runs PROTEUS's function unchanged with ``0 x Nt`` sensed pressure, as
``main_RF.m`` passes it when no bubble of a frame lies inside the grid.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pyproteus.acoustic.simulators import hybrid_simulator
from tests.oracle.helpers import from_matlab
from tests.oracle.test_mass_source import keng, settings  # noqa: F401  (fixture)


@pytest.mark.parametrize("n_interactions", [0, 1])
def test_hybrid_simulator_without_bubbles(keng, oracle, tmp_path, n_interactions) -> None:  # noqa: F811
    medium, microbubble = settings(keng, tmp_path, "Marmottant", False)
    dt, n1, n3 = 2.5e-8, 101, 201
    keng.eval(
        f"dt = {dt}; G = struct('dt', dt, 'Nx', 6, 'Ny', 5, 'Nz', 4, 'x', (0:5)*1e-4,"
        " 'y', (0:4)*1e-4, 'z', (0:3)*1e-4);"
        "med = struct('density', 1000, 'sound_speed', 1500, 'alpha_coeff', 0.5,"
        " 'alpha_power', 1.5);"
        f"rp = struct('tr', [{n1 - 0.5} 0 {n3 - 0.5}]*dt, 'max_trans_dist', 5e-3, 'max_dist', 0,"
        f" 'pulse_length', 0, 'N_interactions', {n_interactions}, 'DATA_CAST', 'single',"
        f" 'MicrobubblePath', '{oracle.path / 'microbubble-simulator'}');"
        "MB = struct('points', zeros(0,3), 'radii', zeros(0,1));"
        "S.Microbubble.BatchSize = 15; S.Microbubble.UseParfor = 'off';"
        "Tx = struct('CenterFrequency', 2.5e6); pyp_path = path; pyp_err = '';"
        "try; evalc(['pyp_sd = hybrid_simulator([1; 4; 8], zeros(0,"
        f"{n1}" + ",''single''), MB, G, med, rp, S.Medium, S.Microbubble, Tx);']);"
        "catch e; pyp_err = getReport(e, 'basic'); end; path(pyp_path);",
        nargout=0,
    )
    assert keng.eval("pyp_err") == ""
    ref = from_matlab(keng.eval("pyp_sd.p"))
    grid = SimpleNamespace(
        Nx=6, Ny=5, Nz=4, dt=dt, x=np.arange(6) * 1e-4, y=np.arange(5) * 1e-4, z=np.arange(4) * 1e-4
    )
    got = hybrid_simulator(
        [0, 3, 7],
        np.zeros((0, n1), np.float32),
        {"points": np.zeros((0, 3)), "radii": np.zeros((0, 1))},
        grid,
        {},
        {"tr": np.array([n1 - 0.5, 0, n3 - 0.5]) * dt, "max_trans_dist": 5e-3, "max_dist": 0.0,
         "pulse_length": 0.0, "N_interactions": n_interactions, "DATA_CAST": "single"},
        medium,
        microbubble,
        SimpleNamespace(CenterFrequency=2.5e6),
    )["p"]  # fmt: skip
    assert got.shape == ref.shape == (3, n3) and got.dtype == ref.dtype
    np.testing.assert_array_equal(got, ref)
