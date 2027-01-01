"""Paper-figure tools (``tools/paper_figures``): run definitions, settings, Fig. 10 metric."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

FIGDIR = Path(__file__).resolve().parents[2] / "tools" / "paper_figures"


@pytest.fixture(scope="module")
def figmods():
    sys.path.insert(0, str(FIGDIR))
    saved = sys.modules.pop("cases", None)  # tools/real_data/cases.py has the same module name
    try:
        yield importlib.import_module("cases"), importlib.import_module("fig10")
    finally:
        sys.path.remove(str(FIGDIR))
        for m in ("cases", "fig10"):
            sys.modules.pop(m, None)
        if saved is not None:
            sys.modules["cases"] = saved


def test_fig10_runs(figmods) -> None:
    cases, _ = figmods
    fig = cases.FIGURES["fig10"]
    names = [r.name for r in fig.runs]
    assert names[:6] == [f"{m}_inh{h}" for h in ("00", "02", "05") for m in ("hybrid", "full")]
    assert names[6:] == ["hybrid_inh00_half_dt", "full_inh00_half_dt"]
    assert cases.build_settings(fig, fig.runs[6]).SimulationParameters.CFL == 0.15
    for run in fig.runs[:6]:
        s = cases.build_settings(fig, run)
        hybrid = run.name.startswith("hybrid")
        assert bool(s.SimulationParameters.HybridSimulation) is hybrid
        assert s.SimulationParameters.PointsPerWavelength == 8.0
        assert s.SimulationParameters.Solver == "3DG"
        assert s.Acquisition.PulsingScheme == "Amplitude modulation with pulse inversion"
        assert s.Acquisition.NumberOfPulses == 3.0
        h = float(run.name[-2:]) / 100
        assert s.Medium.Inhomogeneity == h
        # extrema follow the inhomogeneity (compute_sound_speed_extrema)
        assert s.Medium.SpeedOfSoundMaximum == pytest.approx(max(1540.0 * (1 + 2 * h), 1584.0))
        # the MainGUI defaults the paper relies on
        assert s.Transducer.Type == "P4-1" and s.Transducer.NumberOfElements == 96
        assert s.Transmit.CenterFrequency == 2.5e6 and s.Transmit.NumberOfCycles == 2
        assert s.Transmit.AcousticPressure == 200e3
        assert s.Microbubble.Number == 10 and s.Geometry.startDepth == 25e-3


def test_fig10_pairs_differ_only_in_pipeline(figmods) -> None:
    """Hybrid and full at one inhomogeneity: identical settings apart from HybridSimulation."""
    from pyproteus.config import settings_to_toml

    cases, _ = figmods
    fig = cases.FIGURES["fig10"]
    runs = {r.name: r for r in fig.runs}
    for h in ("00", "02", "05"):
        hyb, full = (cases.build_settings(fig, runs[f"{m}_inh{h}"]) for m in ("hybrid", "full"))
        full.SimulationParameters.HybridSimulation = hyb.SimulationParameters.HybridSimulation
        assert settings_to_toml(hyb) == settings_to_toml(full)


def test_image_figures_have_the_papers_settings(figmods) -> None:
    cases, _ = figmods
    built = {
        (f, r.name): cases.build_settings(cases.FIGURES[f], r)
        for f in ("fig11_brain", "fig11_renal", "p2_fig4")
        for r in cases.FIGURES[f].runs
    }
    for s in built.values():
        v = s.Medium.Vessel
        assert (v.Density, v.SpeedOfSound, v.AttenuationA, v.AttenuationB) == (
            1060,
            1584,
            0.14,
            1.5,
        )
        assert (s.Medium.Density, s.Medium.SpeedOfSound) == (1000, 1540)
        assert (s.Medium.AttenuationA, s.Medium.AttenuationB) == (0.75, 1.5)
        assert np.linalg.det(np.asarray(s.Geometry.Rotation, float)) == pytest.approx(1)
    brain, renal = built["fig11_brain", "brain"], built["fig11_renal", "renal"]
    assert brain.Transducer.Type == "L22-14v" and brain.Transmit.CenterFrequency == 18e6
    assert brain.Transmit.AcousticPressure == 500e3 and brain.Microbubble.Number == 500
    assert renal.Transducer.Type == "9L-D" and renal.Transducer.NumberOfElements == 192
    assert renal.Transmit.CenterFrequency == 5.3e6 and renal.Microbubble.Number == 2000
    assert renal.Transmit.AcousticPressure == 200e3
    for s, depth, ppw in ((brain, 5e-3, 6), (renal, 9e-3, 6)):
        assert s.Geometry.startDepth == depth
        assert s.SimulationParameters.PointsPerWavelength == ppw
    # depth, lateral of the inlet (vessel frame, from the box centre): deep side; lateral for brain
    inlet = np.asarray(brain.Geometry.Rotation) @ [0, 0, -1]
    np.testing.assert_array_equal(inlet, [0, 1, 0])
    inlet = np.asarray(renal.Geometry.Rotation) @ [1, 0, 0]
    np.testing.assert_array_equal(inlet, [1, 0, 0])
    assert brain.Medium.Inhomogeneity == renal.Medium.Inhomogeneity == 0
    assert {n for f, n in built if f == "p2_fig4"} == {
        "poly_10",
        "mono_10",
        "poly_1000",
        "mono_1000",
    }
    for (f, n), s in built.items():
        if f != "p2_fig4":
            continue
        assert s.Transducer.Type == "P4-1" and s.Transmit.CenterFrequency == 2.5e6
        assert s.Medium.Inhomogeneity == 0.02 and s.Microbubble.Number == int(n.split("_")[1])
        assert s.Transmit.AcousticPressure == 200e3 and s.Geometry.startDepth == 52e-3
        assert s.SimulationParameters.PointsPerWavelength == 8
        gas = "Perfluorobutane" if n.startswith("mono") else "Sulfur hexafluoride"
        assert s.Microbubble.Gas.Type == gas
        assert (s.Microbubble.Gas.MolarMass > 0.2) is n.startswith("mono")
        d = s.Microbubble.Distribution
        r, p = np.ravel(d.Radii), np.ravel(d.Probabilities)
        mean = (r * p).sum()
        pdi = np.sqrt(((r - mean) ** 2 * p).sum()) / mean
        assert p.sum() == pytest.approx(1)
        if n.startswith("mono"):
            assert mean == pytest.approx(2.14e-6, rel=1e-3) and pdi == pytest.approx(0.05, rel=1e-2)
        else:
            assert pdi > 0.3
    gts = [r.ground_truth for r in cases.FIGURES["p2_fig4"].runs]
    assert len(set(gts)) == 4  # one per run, each with its own flow seed


def test_simulated_pulse_follows_the_settings(figmods) -> None:
    """``PressureSignal`` is what is simulated: its peak negative pressure is the one set."""
    cases, _ = figmods
    for fig in cases.FIGURES.values():
        for run in fig.runs:
            tx = cases.build_settings(fig, run).Transmit
            p = np.asarray(tx.PressureSignal)
            assert -p.min() == pytest.approx(tx.AcousticPressure, rel=1e-9), run.name


def test_fig10_delay(figmods) -> None:
    _, fig10 = figmods
    dt = 14e-9
    t = np.arange(4000) * dt

    def rf(shift):
        x = t - 44e-6 - shift
        return np.tile(np.sin(2 * np.pi * 2.5e6 * x) * np.exp(-((x / 1e-6) ** 2)), (1, 3, 2, 1))

    assert fig10.delay_ns(rf(17e-9), rf(0), dt) == pytest.approx(17, abs=0.5)


def test_fig10_metric(figmods) -> None:
    _, fig10 = figmods
    rng = np.random.default_rng(2)
    full = rng.standard_normal((1, 3, 4, 50))
    m = fig10.metrics(full.copy(), full)
    assert m["pulses"] == 0 and m["combined"] == 0 and m["per_pulse"] == [0, 0, 0]
    d = np.zeros_like(full)
    d[0, 1] = 0.1  # constant offset on pulse 2 only
    m = fig10.metrics(full + d, full)
    assert m["per_pulse"][0] == 0 and m["per_pulse"][2] == 0
    assert m["per_pulse"][1] == pytest.approx(0.1 / np.abs(full[:, 1]).max())
    assert m["pulses"] == pytest.approx(np.sqrt(0.01 / 3) / np.abs(full).max())
    assert m["combined"] == pytest.approx(0.1 / np.abs(full.sum(axis=1)).max())
    m = fig10.metrics(full + d, full, gate=20)
    assert m["gate_sample"] == 20
    assert m["combined_gated"] == pytest.approx(0.1 / np.abs(full.sum(axis=1)[..., 20:]).max())
    with pytest.raises(ValueError, match="shapes differ"):
        fig10.metrics(full[:, :2], full)


def test_every_figure_run_has_consistent_settings(figmods) -> None:
    """Edited inputs (pressure, probe, size table) reach the simulated values (B-337)."""
    from pyproteus.config import complete_settings

    cases, _ = figmods
    for fig in cases.FIGURES.values():
        for run in fig.runs:
            complete_settings(cases.build_settings(fig, run))
