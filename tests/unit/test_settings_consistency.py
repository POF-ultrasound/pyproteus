"""Edited settings reach the simulation, or are refused (B-337)."""

import re
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from pyproteus.acoustic.setup import setup_run
from pyproteus.cli.main import app
from pyproteus.config import (
    StaleSettingsError,
    UnusedSettingWarning,
    complete_settings,
    default_settings,
    load_settings_json,
    load_settings_toml,
    refresh_settings,
    save_settings_toml,
    strip_computed,
    update_derived_settings,
)
from pyproteus.config.toml_io import save_editable_toml
from pyproteus.estimate import resolve_settings

TINY = Path(__file__).parent / "data" / "main_rf_tiny.json"
runner = CliRunner()


def _set(s, path: str, value) -> None:
    *parts, last = path.split(".")
    obj = s
    for q in parts:
        obj = getattr(obj, q)
    setattr(obj, last, value)


def _get(s, path: str):
    for q in path.split("."):
        s = getattr(s, q)
    return s


def _edit(path: Path, table: str, key: str, value: str) -> None:
    """Edit (or uncomment) ``key`` of ``[table]`` as a person would."""
    head, sep, rest = path.read_text().partition(f"\n[{table}]\n")
    assert sep
    body, nxt, tail = rest.partition("\n[")
    body, n = re.subn(rf"(?m)^(# )?{key} = .*$", f"{key} = {value}", body)
    assert n == 1, key
    path.write_text(head + sep + body + nxt + tail)


# --------------------------------------------------------------- the editable file


def test_new_file_gives_the_defaults_bit_for_bit(tmp_path: Path) -> None:
    f = tmp_path / "s.toml"
    assert runner.invoke(app, ["settings", "new", str(f)]).exit_code == 0
    text = f.read_text()
    assert "PressureSignal" not in text and "# Pitch = 0.000295" in text
    assert len(text.splitlines()) < 200
    s = default_settings()
    s.compat = "matlab"
    want, got = update_derived_settings(s), resolve_settings(load_settings_toml(f))

    def leaves(tree, p=""):
        for k, v in tree.items():
            if isinstance(v, dict):
                yield from leaves(v, f"{p}{k}.")
            else:
                yield p + k, v

    a, b = dict(leaves(want.to_tree())), dict(leaves(got.to_tree()))
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(b[k], a[k], err_msg=k)


@pytest.mark.parametrize(
    ("table", "key", "value", "check"),
    [
        ("Transmit", "AcousticPressure", "400000.0",
         lambda s: np.min(s.Transmit.PressureSignal) == pytest.approx(-400e3)),
        ("Transmit", "NumberOfCycles", "8.0", lambda s: s.Transmit.VoltageSignal.size == 800),
        ("Transmit", "CenterFrequency", "2000000.0",
         lambda s: s.Transmit.VoltageSignal.size == 250),
        ("Transducer", "Type", '"L22-14v"', lambda s: s.Transducer.Pitch == 100e-6),
        ("Transducer", "Type", '"C1-6D"', lambda s: s.Transducer.Configuration == "Curved"),
        ("Transducer", "NumberOfElements", "32.0", lambda s: s.Transmit.Delays.size == 32),
        ("Medium", "Tissue", '"Fat"', lambda s: s.Medium.SpeedOfSound != 1540),
        ("Medium", "Inhomogeneity", "0.05",
         lambda s: s.Medium.SpeedOfSoundMaximum == pytest.approx(1694)),
        ("Medium.Vessel", "Tissue", '"Water"', lambda s: s.Medium.Vessel.Temperature == 293),
        ("Microbubble.Gas", "Type", '"Perfluorobutane"',
         lambda s: s.Microbubble.Gas.MolarMass > 0.2),
    ],
)  # fmt: skip
def test_edits_of_the_new_file_take_effect(tmp_path: Path, table, key, value, check) -> None:
    f = tmp_path / "s.toml"
    save_editable_toml(default_settings(), f)
    assert not check(resolve_settings(load_settings_toml(f)))
    _edit(f, table, key, value)
    assert check(resolve_settings(load_settings_toml(f)))


def test_gaussian_sizes(tmp_path: Path) -> None:
    s = strip_computed(default_settings())
    s.Microbubble.Distribution.MeanRadius = 1e-6
    with pytest.warns(UnusedSettingWarning, match="MeanRadius is only used"):
        complete_settings(s)
    s.Microbubble.Type = "Gaussian"
    d = complete_settings(s).Microbubble.Distribution
    assert d.Radii.ravel()[np.argmax(d.Probabilities)] == pytest.approx(1e-6, rel=0.01)

    r = np.linspace(0.5e-6, 6e-6, 701)[None, :]  # the same sizes on another grid are not stale
    s.Microbubble.Distribution.Radii = r
    s.Microbubble.Distribution.Probabilities = np.exp(-0.5 * ((r - 1e-6) / 5e-8) ** 2)
    assert complete_settings(s).Microbubble.Distribution.Radii.size == 701
    s.Microbubble.Distribution.PDI = 5.5
    with pytest.raises(StaleSettingsError, match="MeanRadius and PDI"):
        complete_settings(s)


# --------------------------------------------------------------- complete files


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("Transmit.AcousticPressure", 400e3, "Transmit.PressureSignal does not match"),
        ("Transmit.NumberOfCycles", 8.0, "Transmit.VoltageSignal/PressureSignal"),
        ("Transmit.CenterFrequency", 2e6, "Transmit.VoltageSignal/PressureSignal"),
        ("Transmit.AmplitudeMode", "Voltage", "Transmit.PressureSignal|AcousticPressure"),
        ("Transducer.Type", "L22-14v", "those of 'P4-1'"),
        ("Transducer.BandwidthHigh", 4e6, "Transducer.TransmitImpulseResponse"),
        ("Medium.Tissue", "Fat", "those of 'General tissue'"),
        ("Medium.Vessel.Tissue", "Water", "those of 'Blood'"),
        ("Medium.SpeedOfSound", 1600.0, "Medium.SpeedOfSoundMinimum/SpeedOfSoundMaximum"),
        ("Medium.Inhomogeneity", 0.05, "Medium.SpeedOfSoundMinimum/SpeedOfSoundMaximum"),
        ("Microbubble.Gas.Type", "Perfluorobutane", "those of 'Sulfur hexafluoride'"),
        ("Microbubble.Type", "Gaussian", "Microbubble.Distribution.Radii/Probabilities"),
    ],
)
def test_stale_values_are_refused_and_refreshed(path: str, value, message: str) -> None:
    s = default_settings()
    _set(s, path, value)
    for f in (complete_settings, update_derived_settings, resolve_settings):
        with pytest.raises(StaleSettingsError, match=message):
            f(s)
    r = refresh_settings(s)
    assert _get(r, path) == value
    assert complete_settings(r) is r
    update_derived_settings(r)
    assert _get(s, path) == value and s.Transmit.PressureSignal is not None  # input untouched


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("Geometry.startDepth", 0.05, "Geometry.Domain.Xmax"),
        ("Transmit.Angle", 10.0, "Geometry.Domain.*Delays"),
        ("SimulationParameters.CFL", 0.2, "SimulationParameters.SamplingRate"),
        ("SimulationParameters.PointsPerWavelength", 8.0, "SamplingRate/GridSize"),
        ("Transducer.NumberOfElements", 32.0, "Delays"),
    ],
)
def test_stale_derived_fields_of_a_resolved_file(path: str, value, message: str) -> None:
    s = update_derived_settings(default_settings())
    assert complete_settings(s) is s
    _set(s, path, value)
    with pytest.raises(StaleSettingsError, match=f"(?s){message}"):
        resolve_settings(s)
    update_derived_settings(s)  # recomputes exactly these fields
    assert resolve_settings(refresh_settings(s)).Transmit.Delays is not None


def test_consistent_files_are_returned_unchanged() -> None:
    s = load_settings_json(TINY)  # written by MATLAB PROTEUS
    assert complete_settings(s) is s
    d = default_settings()
    assert complete_settings(d) is d


def test_own_data_is_kept() -> None:
    s = default_settings()
    chirp = np.sin(np.linspace(0, 40, 500) ** 1.1)[None, :] * 1e5
    s.Transmit.Type = "Custom (pressure)"
    s.Transmit.AcousticPressure = float(-chirp.min())
    s.Transmit.PressureSignal = chirp
    s.Transducer.NumberOfElements = 32.0  # a P4-1 with fewer elements is not stale
    s.Microbubble.Type = "Custom"
    s.Microbubble.Distribution.Radii = np.array([[1e-6, 2e-6]])
    s.Microbubble.Distribution.Probabilities = np.array([[0.5, 0.5]])
    s.Medium.Tissue = "Custom"
    s.Medium.Density = 1100.0
    r = refresh_settings(s)
    for out in (complete_settings(s), r, complete_settings(strip_computed(s))):
        np.testing.assert_allclose(out.Transmit.PressureSignal, chirp, rtol=1e-12)
        assert out.Transducer.NumberOfElements == 32
        assert out.Microbubble.Distribution.Radii.size == 2
        assert out.Medium.Density == 1100
    s.Transmit.DelayType = "Load delays"
    s.Transmit.Delays = np.arange(32.0)[None, :] * 1e-8
    for out in (update_derived_settings(s), update_derived_settings(refresh_settings(s))):
        np.testing.assert_array_equal(out.Transmit.Delays, s.Transmit.Delays)


# --------------------------------------------------------------- command line and runs


def test_cli_refuses_then_refreshes(tmp_path: Path) -> None:
    f = tmp_path / "full.toml"
    save_settings_toml(default_settings(), f)
    _edit(f, "Transmit", "AcousticPressure", "400000.0")
    res = runner.invoke(app, ["settings", "validate", str(f)])
    assert res.exit_code == 1 and "settings refresh" in res.output
    before = f.read_bytes()
    assert runner.invoke(app, ["settings", "refresh", str(f)]).exit_code == 0
    assert (tmp_path / "full.toml.bak").read_bytes() == before
    s = resolve_settings(load_settings_toml(f))
    assert np.min(s.Transmit.PressureSignal) == pytest.approx(-400e3)
    res = runner.invoke(app, ["settings", "refresh", str(f)])
    assert res.exit_code == 1 and "--force" in res.output  # keeps the first backup


def test_refreshed_probe_keeps_the_edited_name_in_a_short_file(tmp_path: Path) -> None:
    f, g = tmp_path / "full.toml", tmp_path / "short.toml"
    save_settings_toml(update_derived_settings(default_settings()), f)
    _edit(f, "Transducer", "Type", '"L22-14v"')
    assert runner.invoke(app, ["settings", "refresh", str(f), "--out", str(g)]).exit_code == 0
    s = resolve_settings(load_settings_toml(g))
    assert (s.Transducer.NumberOfElements, s.Transducer.BandwidthHigh) == (128, 22e6)
    assert s.Transmit.CenterFrequency == 2.5e6  # an input of its own


def test_jobs_run_refuses_stale_settings(tmp_path: Path) -> None:
    from pyproteus import jobs

    s = load_settings_json(TINY)
    s.Transmit.AcousticPressure = 2 * s.Transmit.AcousticPressure
    with pytest.raises(StaleSettingsError, match="PressureSignal"):
        jobs.run(s, tmp_path / "run")


# --------------------------------------------------------------- review of the fix


def test_python_runs_refuse_a_stale_pulse(tmp_path: Path) -> None:
    s = update_derived_settings(default_settings())
    s.Transmit.AcousticPressure = 4e5
    with pytest.raises(StaleSettingsError, match="PressureSignal"):
        setup_run(s, "", tmp_path, check_ground_truth=False, resolve_binary=False)


def test_loaded_impulse_response_survives_a_new_probe() -> None:
    s = default_settings()
    own = np.array([[0.0, 1.0, 0.5]])
    s.Transducer.ImpulseResponseType = "Load file"
    s.Transducer.TransmitImpulseResponse = own
    for probe in ("L22-14v", "C1-6D"):
        s.Transducer.Type = probe
        r = refresh_settings(s).Transducer
        assert r.ImpulseResponseType == "Load file"
        np.testing.assert_array_equal(r.TransmitImpulseResponse, own)


def test_refresh_keeps_a_value_of_your_own_next_to_a_new_name() -> None:
    s = default_settings()
    s.Medium.Density = 1100.0
    s.Medium.Tissue = "Fat"
    r = refresh_settings(s).Medium
    assert r.Density == 1100.0
    assert r.SpeedOfSound != default_settings().Medium.SpeedOfSound


def test_renamed_probe_with_many_own_values_is_still_stale() -> None:
    s = default_settings()
    T = s.Transducer
    T.NumberOfElements, T.Pitch, T.ElementWidth = 64.0, 4e-4, 3.5e-4
    T.ElementHeight, T.ElevationFocus = 0.012, 0.09
    complete_settings(refresh_settings(s))  # a customised P4-1 is fine
    T.Type = "L22-14v"
    with pytest.raises(StaleSettingsError, match="P4-1"):
        complete_settings(s)
    r = refresh_settings(s).Transducer
    assert (r.BandwidthHigh, r.NumberOfElements) == (22e6, 64.0)


def test_missing_vertices_do_not_hide_stale_delays() -> None:
    s = update_derived_settings(default_settings())
    s.Geometry.Domain.Vertices = None
    s.Transmit.Angle = 10.0
    with pytest.raises(StaleSettingsError, match="Delays"):
        complete_settings(s)


@pytest.mark.parametrize("values", [{"AttenuationA": 0.0, "BonA": 0.0}, "Fat"])
def test_a_few_tissue_values_of_your_own_in_a_short_file(tmp_path: Path, values) -> None:
    if values == "Fat":  # typed by hand, equal to another tissue by chance
        fat = default_settings()
        fat.Medium.Tissue = "Fat"
        fat = refresh_settings(fat).Medium
        values = {"SpeedOfSound": fat.SpeedOfSound, "Density": fat.Density}
    f = tmp_path / "s.toml"
    save_editable_toml(default_settings(), f)
    for k, v in values.items():
        _edit(f, "Medium", k, repr(float(v)))
    s = load_settings_toml(f)
    for out in (complete_settings(s), refresh_settings(s)):
        assert {k: getattr(out.Medium, k) for k in values} == values
        assert out.Medium.Tissue == "General tissue"


@pytest.mark.parametrize("compat", ["matlab", "native"])
def test_a_tissue_name_of_your_own_with_all_its_values(compat: str) -> None:
    s = update_derived_settings(default_settings())
    s.compat = compat
    s.Medium.Tissue, s.Medium.Vessel.Tissue = "My phantom", "Plasma"
    assert complete_settings(s) is s
    s.Medium.Density = None
    with pytest.raises(ValueError, match="not found"):
        complete_settings(s)
