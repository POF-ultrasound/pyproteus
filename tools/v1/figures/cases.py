"""1.0 piece C: run definitions of the reproduced T-UFFC figures (PROTEUS Part I and II).

Every figure is a set of runs that share one ground truth. Settings are built natively
(``default_settings`` = MainGUI defaults, then the figure's changes; no MATLAB), so a bundle can
be made on any machine and run with ``pyproteus run`` on a GPU node (``bundle.py``).

Figures (``FIGURES``):

- ``fig10`` — Part I Fig. 10: hybrid vs full pipeline at tissue inhomogeneity 0, 2 and 5 %
  (renal tree at 25 mm, P4-1 96 elements, 2.5 MHz 2-cycle 200 kPa, 10 polydisperse SonoVue
  bubbles, amplitude modulation with pulse inversion, λ/8 grid). These are the MainGUI defaults
  apart from PPW, scheme and inhomogeneity, so the paper's other parameters are PROTEUS's
  defaults. 6 runs, one ground truth.
- ``fig11_brain`` — Part I Fig. 11c: mouse-brain arteriole, L22-14v, 500 bubbles (draft
  parameters: scheme, frames and PPW are not taken from the paper).
- ``p2_fig4`` — Part II Fig. 4: amplitude-modulation imaging of 10 polydisperse vs 10
  monodisperse bubbles in the renal tree (draft: 9L-D stands in for the paper's L12-3-class
  probe, which PROTEUS's catalogue does not have). Two runs; the monodisperse ground truth is the
  polydisperse one with every radius set to ``MONO_RADIUS`` (same positions).

``scale`` (``bundle.py --ppw``) lowers PPW for a local smoke test of a bundle.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: tissue inhomogeneities of Fig. 10 (std of the sound speed / density maps) and the paper's
#: RMS(difference)/max of the RF for each (Part I, Fig. 10 text)
FIG10_INHOMOGENEITY = (0.0, 0.02, 0.05)
FIG10_PAPER = {0.0: 0.01, 0.02: 0.03, 0.05: 0.30}
#: monodisperse radius of Part II Fig. 4 (m): SonoVue's mean radius in PROTEUS's defaults
MONO_RADIUS = 2.14e-6


def inh_tag(h: float) -> str:
    """Run-name tag of an inhomogeneity: 0.02 → ``inh02``."""
    from pyproteus.numerics import matlab_round

    return f"inh{int(matlab_round(100 * h)):02d}"


@dataclass
class Run:
    """One ``pyproteus run`` of a figure."""

    name: str
    edit: dict[str, Any]  # dotted MATLAB field name → value
    ground_truth: str = "ground_truth.h5"


@dataclass
class Figure:
    name: str
    geometry: str
    base: dict[str, Any]  # dotted field → value, applied to every run
    runs: list[Run]
    flow_seed: int = 10  # seed of ``pyproteus streamlines``
    seed: int = 7  # acoustic medium seed of ``pyproteus run`` (same for every run)
    #: extra ground truths derived from the first: file name → function(GroundTruth) → GroundTruth
    derived_ground_truths: dict[str, Callable[[Any], Any]] = field(default_factory=dict)
    note: str = ""


def _mono(gt: Any) -> Any:
    from dataclasses import replace

    radii = np.full_like(gt.radii, MONO_RADIUS)
    return replace(
        gt,
        radii=radii,
        size_distribution=(np.array([1.0]), np.array([MONO_RADIUS])),
        settings={**gt.settings, "monodisperse_radius": MONO_RADIUS},
    )


FIGURES: dict[str, Figure] = {
    "fig10": Figure(
        name="fig10",
        geometry="renal_tree",
        base={
            "SimulationParameters.PointsPerWavelength": 8.0,
            "Acquisition.PulsingScheme": "Amplitude modulation with pulse inversion",
            "Acquisition.NumberOfPulses": 3.0,
            "Acquisition.NumberOfFrames": 1.0,
        },
        runs=[
            Run(
                f"{mode}_{inh_tag(h)}",
                {
                    "SimulationParameters.HybridSimulation": mode == "hybrid",
                    "Medium.Inhomogeneity": h,
                },
            )
            for h in FIG10_INHOMOGENEITY
            for mode in ("hybrid", "full")
        ],
        note="paper: RMS(hybrid - full)/max = 1 %, 3 %, 30 % at inhomogeneity 0, 2, 5 %",
    ),
    "fig11_brain": Figure(
        name="fig11_brain",
        geometry="mouse_brain",
        base={
            "Transducer.Type": "L22-14v",
            "Microbubble.Number": 500.0,
            "SimulationParameters.PointsPerWavelength": 6.0,
            "Acquisition.PulsingScheme": "Pulse inversion",
            "Acquisition.NumberOfPulses": 2.0,
            "Acquisition.NumberOfFrames": 1.0,
            "Geometry.startDepth": 3e-3,
        },
        runs=[Run("brain", {})],
        note="draft parameters (scheme, frames, PPW, depth): confirm against the paper",
    ),
    "p2_fig4": Figure(
        name="p2_fig4",
        geometry="renal_tree",
        base={
            "Transducer.Type": "9L-D",
            # 22 mm aperture over the 13 mm tree (all 192 elements: 113 M grid points)
            "Transducer.NumberOfElements": 96.0,
            "SimulationParameters.PointsPerWavelength": 6.0,
            "Acquisition.PulsingScheme": "Amplitude modulation",
            "Acquisition.NumberOfPulses": 3.0,
            "Acquisition.NumberOfFrames": 1.0,
            "Geometry.startDepth": 10e-3,
        },
        runs=[
            Run("polydisperse", {}),
            Run(
                "monodisperse",
                {
                    "Microbubble.Type": "Custom",  # own size table (one radius)
                    "Microbubble.Distribution.Radii": np.array([[MONO_RADIUS]]),
                    "Microbubble.Distribution.Probabilities": np.array([[1.0]]),
                    "Microbubble.Distribution.MeanRadius": MONO_RADIUS,
                },
                ground_truth="ground_truth_mono.h5",
            ),
        ],
        derived_ground_truths={"ground_truth_mono.h5": _mono},
        note=(
            "draft: 9L-D (96 of 192 elements) instead of an L12-3-class probe; depth and PPW "
            "not from the paper"
        ),
    ),
}


def _set(obj: Any, dotted: str, value: Any) -> None:
    *path, last = dotted.split(".")
    for p in path:
        obj = getattr(obj, p)
    setattr(obj, last, value)


def build_settings(fig: Figure, run: Run, *, solver: str = "3DG", ppw: float | None = None) -> Any:
    """Settings of ``run`` (MainGUI defaults + the figure's and the run's edits)."""
    from pyproteus.config import default_settings
    from pyproteus.config.defaults import reset_transmit
    from pyproteus.medium.properties import compute_sound_speed_extrema
    from pyproteus.transducer import estimate_impulse_response, get_transducer_properties

    s = default_settings(fig.geometry)
    s.compat = "matlab"
    edits = {**fig.base, **run.edit}
    if "Transducer.Type" in edits:  # as MainGUI on a type change: catalogue, IR, transmit
        s.Transducer.Type = edits.pop("Transducer.Type")
        s.Transducer = get_transducer_properties(s.Transducer)
        if s.Transducer.ImpulseResponseType == "Estimate":
            s.Transducer.SamplingRate = 250e6
            s.Transducer = estimate_impulse_response(s.Transducer)
        s.Transmit = reset_transmit(s.Transducer)
    for k, v in edits.items():
        _set(s, k, v)
    if ppw is not None:
        s.SimulationParameters.PointsPerWavelength = float(ppw)
    s.Medium = compute_sound_speed_extrema(s.Medium)  # c_min/c_max follow the inhomogeneity
    s.SimulationParameters.Solver = solver
    return s
