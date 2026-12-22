"""B-338: the DAS k-Wave correction follows the source the RF file was simulated with."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from pyproteus.config.compat import compat_mode
from pyproteus.config.readers import load_settings_mat
from pyproteus.io.frames import RFWriter, iter_rf_source
from pyproteus.reconstruction import (
    beamform,
    das_reconstruction,
    das_reconstruction_general,
    das_time_axis,
    general,
    rf_has_native_source,
)
from tests.unit.test_reconstruction import general_settings, write_case

DX, FS, C = 1e-4, 50e6, 1500.0
HALF_CELL = DX / (2 * C)


@pytest.mark.parametrize(("hybrid", "steps"), [(True, 1.0), (False, 1.5)])
@pytest.mark.parametrize("ambient", ["matlab", "native"])
def test_time_axis_correction_per_source(hybrid, steps, ambient) -> None:
    sim = {"SamplingRate": FS, "GridSize": DX, "HybridSimulation": hybrid}
    pulse = np.zeros((1, 40))
    pulse[0, 10] = 1.0
    tx = {"PressureSignal": pulse, "SamplingRate": FS}
    tr = {"ReceiveImpulseResponse": np.ones((1, 1)), "SamplingRate": FS,
          "ElementHeight": 5e-3, "ElevationFocus": np.inf}  # fmt: skip
    with compat_mode(ambient):  # the ambient mode sets the time to peak (Q-100), nothing else
        ttp = (11 if ambient == "matlab" else 10) / FS
        proteus = das_time_axis(8, sim, tr, tx, C)
        native = das_time_axis(8, sim, tr, tx, C, native_source=True)
    t = np.arange(8) / FS
    np.testing.assert_allclose(proteus, t - ttp + HALF_CELL + steps / FS, rtol=0, atol=1e-18)
    np.testing.assert_allclose(native, t - ttp + steps / FS, rtol=0, atol=1e-18)


def _rf_file(tmp_path: Path, S, data: Path, compat: str | None) -> Path:
    S = S.model_copy(deep=True)
    S.compat = compat
    out = tmp_path / f"rf_{compat}.h5"
    out.unlink(missing_ok=True)
    w = RFWriter(out, settings=S, sequence=("pulse",), num_frames=2)
    for frame in iter_rf_source(data):
        w.write_frame(frame.frame, frame.rf, frame.dt)
    return out


@pytest.mark.parametrize("which", ["reference", "general"])
def test_the_rf_file_decides_not_the_ambient_mode(tmp_path, monkeypatch, which) -> None:
    if which == "reference":
        data, path, _ = write_case(tmp_path)
        das, module = das_reconstruction, beamform
    else:
        data, path = general_settings(tmp_path)[:2]
        das, module = das_reconstruction_general, general
    S = load_settings_mat(path) if isinstance(path, Path) else path
    seen = []
    real = das_time_axis

    def spy(*args, **kwargs):
        seen.append(kwargs.get("native_source", False))
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "das_time_axis", spy)
    other = S.model_copy(deep=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for stored, expected in (("native", True), ("matlab", False), (None, False)):
            f = _rf_file(tmp_path, S, data, stored)
            assert rf_has_native_source(f) is expected
            for ambient in ("matlab", "native"):
                other.compat = ambient
                with compat_mode(ambient):
                    das(f, cache=False)
                    das(f, compat=ambient, cache=False)
                    das(f, other, cache=False)  # settings given by hand: the file still decides
            assert seen == [expected] * 6
            seen.clear()
        # a MATLAB results folder has PROTEUS's source, even beamformed in native mode
        other.compat = "native"
        das(data, other, cache=False)
        assert seen == [False]


@pytest.mark.parametrize("group", ["Transducer", "SimulationParameters"])
def test_native_transducer_on_the_grid_keeps_the_correction(tmp_path, group) -> None:
    """The native source does not shift on-grid points, so DAS still corrects dx/(2c)."""
    data, path, _ = write_case(tmp_path)
    S = load_settings_mat(path)
    name = "OnGrid" if group == "Transducer" else "TransducerOnGrid"
    for value, expected in ((0.0, True), (1.0, False)):
        setattr(getattr(S, group), name, value)
        assert rf_has_native_source(_rf_file(tmp_path, S, data, "native")) is expected


def _lag(x: np.ndarray, ref: np.ndarray, dt: float, up: int = 64) -> float:
    n = 1 << int(np.ceil(np.log2(2 * x.size)))
    cc = np.fft.irfft(np.fft.rfft(x, n) * np.conj(np.fft.rfft(ref, n)), n * up)
    k = int(np.argmax(cc))
    return (k - cc.size if k > cc.size // 2 else k) * dt / up


@pytest.mark.slow
@pytest.mark.parametrize(
    ("mode", "on_grid", "finer"),
    [("matlab", 0, 1), ("native", 0, 1), ("native", 1, 1), ("native", 1, 1.37)],
)  # at 1.37 x the PPW a shifted on-grid source would snap a whole cell away
def test_depth_of_a_point_target_with_the_kwave_source(tmp_path, mode, on_grid, finer) -> None:
    """The correction equals the head start of the mode's k-Wave transmit, so depth is right.

    Reference: the exact field of the integration points. The time left over, times
    ``c/2``, is the depth error; the wrong term would leave ``dx/4``.
    """
    from pyproteus.acoustic import (
        define_sensor_MB,
        define_source_transducer,
        run_simulation,
        run_simulation_homogeneous,
    )
    from pyproteus.acoustic.main import _with_seq_pulse, prepare_simulation
    from pyproteus.acoustic.setup import setup_run
    from pyproteus.config import refresh_settings, update_derived_settings
    from pyproteus.config.json_io import load_settings_json
    from tests.unit.test_simulators import TINY

    s = load_settings_json(TINY)
    s.compat = mode
    s.Medium.Save = False
    s.Medium.Inhomogeneity = 0.0
    s.Medium.AttenuationA = 0.0
    s.Medium.BonA = 0.0
    s.Transducer.ElevationFocus = np.inf
    s.SimulationParameters.TransducerOnGrid = on_grid
    s.SimulationParameters.PointsPerWavelength *= finer
    s = update_derived_settings(refresh_settings(s))
    setup = setup_run(s, tmp_path, tmp_path / "out", check_ground_truth=False)
    prep = prepare_simulation(setup)
    grid, T, s = prep.grid, prep.transducer, setup.settings
    c, dt, nt = float(s.Medium.SpeedOfSound), grid.dt, prep.kgrid.Nt
    depth = 0.5 * float(grid.x[-1])
    sensor, w, mb, _ = define_sensor_MB(
        grid, {"points": np.array([[depth, 0.0, 0.0]]), "radii": np.ones((1, 1))}
    )
    with compat_mode(mode):
        src = define_source_transducer(
            T, _with_seq_pulse(prep.transmit, "pulse"), s.Medium, grid,
            prep.sensor_weights.T, prep.mask_idx_trans,
        )  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        field = run_simulation(prep.run_param, prep.kgrid, prep.medium, src, sensor)
    p = np.asarray(w @ np.asarray(field["p"], float))[0]

    points = np.asarray(T.integration_points).reshape(-1, 3, order="F")
    pulse = np.asarray(prep.transmit.PressureSignal, float).reshape(-1)[:nt]
    pulse = np.pad(pulse, (0, nt - pulse.size))
    exact = run_simulation_homogeneous(
        {"gridded": False, "DATA_CAST": "double"},
        {"dt": dt, "Nt": nt},
        {"density": float(s.Medium.Density), "sound_speed": c, "alpha_coeff": 0.0,
         "alpha_power": float(s.Medium.AttenuationB)},
        {"points": points, "mass_source": np.tile(pulse, (len(points), 1))},
        {"points": mb["points"]},
    )["p"]  # fmt: skip
    early = -_lag(p, np.asarray(exact)[0], dt)

    sim = {"SamplingRate": 1 / dt, "GridSize": grid.dx, "HybridSimulation": True}
    RFWriter(tmp_path / "rf.h5", settings=s, sequence=("pulse",), num_frames=1)
    native_source = rf_has_native_source(tmp_path / "rf.h5")  # from the settings of the run
    assert native_source is (mode == "native" and not on_grid)
    axis = das_time_axis(1, sim, s.Transducer, s.Transmit, c, native_source=native_source)
    correction = float(axis[0]) + beamform.time_to_peak(s.Transmit, s.Transducer)
    depth_error = (correction - early) * c / 2
    assert abs(depth_error) < 0.35 * grid.dx / 4
