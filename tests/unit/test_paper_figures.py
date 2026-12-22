"""Paper-figure tools (``tools/v1/figures``): run definitions, settings, Fig. 10 metric."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

FIGDIR = Path(__file__).resolve().parents[2] / "tools" / "v1" / "figures"


@pytest.fixture(scope="module")
def figmods():
    sys.path.insert(0, str(FIGDIR))
    saved = sys.modules.pop("cases", None)  # tools/v1/cases.py has the same module name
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
    assert names == [f"{m}_inh{h}" for h in ("00", "02", "05") for m in ("hybrid", "full")]
    for run in fig.runs:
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
        assert s.Medium.SpeedOfSoundMaximum == pytest.approx(max(1540.0 * (1 + 2 * h), 1575.0))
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


def test_other_figures_build(figmods) -> None:
    cases, _ = figmods
    s = cases.build_settings(cases.FIGURES["fig11_brain"], cases.FIGURES["fig11_brain"].runs[0])
    assert s.Transducer.Type == "L22-14v" and s.Transmit.CenterFrequency == 18e6
    assert s.Geometry.Folder == "mouse_brain" and s.Microbubble.Number == 500
    fig = cases.FIGURES["p2_fig4"]
    poly, mono = (cases.build_settings(fig, r, solver="3DC", ppw=3) for r in fig.runs)
    assert poly.Transducer.Type == mono.Transducer.Type == "9L-D"
    assert np.ravel(mono.Microbubble.Distribution.Radii).tolist() == [cases.MONO_RADIUS]
    assert np.ravel(poly.Microbubble.Distribution.Radii).size > 100
    assert (
        poly.SimulationParameters.PointsPerWavelength == 3
        and poly.SimulationParameters.Solver == "3DC"
    )


def test_monodisperse_ground_truth_keeps_positions(figmods) -> None:
    cases, _ = figmods
    from pyproteus.io.groundtruth import GroundTruth

    n = (3, 1, 4)
    gt = GroundTruth(
        positions=np.random.default_rng(0).random((*n, 3)),
        velocities=np.zeros((*n, 3)),
        radii=np.full(n, 1.5e-6),
        stream_numbers=np.ones(n, int),
        acquisition_times=np.zeros(n[:2]),
        frame_rate=100.0,
        time_between_pulses=1e-4,
        size_distribution=(np.array([0.5, 0.5]), np.array([1e-6, 2e-6])),
    )
    mono = cases.FIGURES["p2_fig4"].derived_ground_truths["ground_truth_mono.h5"](gt)
    np.testing.assert_array_equal(mono.positions, gt.positions)
    assert np.all(mono.radii == cases.MONO_RADIUS)
    assert mono.size_distribution[1].tolist() == [cases.MONO_RADIUS]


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
