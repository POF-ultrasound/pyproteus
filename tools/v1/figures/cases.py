"""1.0 piece C: run definitions of the reproduced T-UFFC figures (PROTEUS Part I and II).

Every figure is a set of runs that share one ground truth. Settings are built natively
(``default_settings`` = MainGUI defaults, then the figure's changes; no MATLAB), so a bundle can
be made on any machine and run with ``pyproteus run`` on a GPU node (``bundle.py``).

Figures (``FIGURES``), with the settings of the papers' text, tables and axes (what they don't state
is a MainGUI default and is listed as an assumption in ``docs/dev/v1-paper-figure.md``). All use the
blood and tissue of Part I Table II (``PAPER_MEDIUM``; today's PROTEUS defaults differ for blood):

- ``fig10``: Part I Fig. 10, hybrid vs full pipeline at tissue inhomogeneity 0, 2 and 5 % (renal
  tree at 25 mm, P4-1, 2.5 MHz 2-cycle 200 kPa, 10 SonoVue bubbles, amplitude modulation with pulse
  inversion, λ/8 grid). 6 runs, one ground truth, plus the homogeneous pair at half the time step
  (``*_half_dt``, not in the paper: halves the time-step part of B-336's delay).
- ``fig11_brain``: Part I Fig. 11c, mouse-brain arteriole at 5 mm, L22-14v 18 MHz 500 kPa, 500
  bubbles, λ/6, homogeneous tissue.
- ``fig11_renal``: Part I Fig. 11b, renal tree at 9 mm, 9L-D (192 elements) 5.3 MHz 200 kPa, 2000
  bubbles, homogeneous tissue; λ/6 instead of λ/8 to fit 24 GB.
- ``p2_fig4``: Part II Fig. 4, renal tree at 52 mm, P4-1 2.5 MHz 200 kPa, 2 % inhomogeneity, 10 and
  1000 bubbles, polydisperse and monodisperse (2.14 µm, PDI 5 %), positions drawn independently.

The image figures run amplitude modulation: its third pulse alone is the full-aperture single pulse,
so one run gives both images (``images.py``).

``scale`` (``bundle.py --ppw``) lowers PPW for a local smoke test of a bundle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

#: tissue inhomogeneities of Fig. 10 (std of the sound speed / density maps) and the paper's
#: RMS(difference)/max of the RF for each (Part I, Fig. 10 text)
FIG10_INHOMOGENEITY = (0.0, 0.02, 0.05)
FIG10_PAPER = {0.0: 0.01, 0.02: 0.03, 0.05: 0.30}
#: monodisperse population (Part I Sec. IV): Gaussian, mean radius (m) and std / mean
MONO_RADIUS, MONO_PDI = 2.14e-6, 0.05
#: Part I Table II (tissue equals the MainGUI defaults)
PAPER_MEDIUM = {
    "Medium.Vessel.Density": 1060.0,
    "Medium.Vessel.SpeedOfSound": 1584.0,
    "Medium.Vessel.AttenuationA": 0.14,
    "Medium.Vessel.AttenuationB": 1.5,
}
AM = {
    "Acquisition.PulsingScheme": "Amplitude modulation",
    "Acquisition.NumberOfPulses": 3.0,
    "Acquisition.NumberOfFrames": 1.0,
}


def inh_tag(h: float) -> str:
    """Run-name tag of an inhomogeneity: 0.02 → ``inh02``."""
    from pyproteus.numerics import matlab_round

    return f"inh{int(matlab_round(100 * h)):02d}"


@dataclass
class Run:
    """One ``pyproteus run`` of a figure."""

    name: str
    edit: dict[str, Any]  # dotted MATLAB field name → value
    ground_truth: str = "ground_truth.h5"  # runs with the same name share the bubbles


@dataclass
class Figure:
    name: str
    geometry: str
    base: dict[str, Any]  # dotted field → value, applied to every run
    runs: list[Run]
    flow_seed: int = 10  # seed of ``pyproteus streamlines`` (+1 per further ground truth)
    seed: int = 7  # acoustic medium seed of ``pyproteus run`` (same for every run)
    note: str = ""


def mono_distribution() -> dict[str, Any]:
    """Monodisperse population as MicrobubblesGUI sets type Gaussian: sizes and gas (C4F10)."""
    from pyproteus.config import default_settings
    from pyproteus.config.models import Gas
    from pyproteus.microbubble import get_gas_properties

    r = np.asarray(default_settings().Microbubble.Distribution.Radii, float).reshape(1, -1)
    p = np.exp(-0.5 * ((r - MONO_RADIUS) / (MONO_PDI * MONO_RADIUS)) ** 2)
    return {
        "Microbubble.Type": "Gaussian",
        "Microbubble.Gas": get_gas_properties(Gas(Type="Perfluorobutane")),
        "Microbubble.Distribution.Radii": r,
        "Microbubble.Distribution.Probabilities": p / p.sum(),
        "Microbubble.Distribution.MeanRadius": MONO_RADIUS,
        "Microbubble.Distribution.PDI": 100 * MONO_PDI,
    }


FIGURES: dict[str, Figure] = {
    "fig10": Figure(
        name="fig10",
        geometry="renal_tree",
        base={
            **PAPER_MEDIUM,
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
        ]
        + [
            Run(
                f"{mode}_inh00_half_dt",
                {
                    "SimulationParameters.HybridSimulation": mode == "hybrid",
                    "Medium.Inhomogeneity": 0.0,
                    "SimulationParameters.CFL": 0.15,  # default 0.3
                },
            )
            for mode in ("hybrid", "full")
        ],
        note="paper: RMS(hybrid - full)/max = 1 %, 3 %, 30 % at inhomogeneity 0, 2, 5 %",
    ),
    "fig11_brain": Figure(
        name="fig11_brain",
        geometry="mouse_brain",
        base={
            **PAPER_MEDIUM,
            **AM,
            "Transducer.Type": "L22-14v",
            "Transmit.AcousticPressure": 500e3,
            "Medium.Inhomogeneity": 0.0,
            "Microbubble.Number": 500.0,
            "SimulationParameters.PointsPerWavelength": 6.0,
            "Geometry.startDepth": 5e-3,
            # vessel axis along the array, inlet at positive lateral (published image)
            "Geometry.Rotation": np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]),
        },
        runs=[Run("brain", {})],
        note="Part I Fig. 11c; pulsing scheme not stated (single pulse and AM from one run)",
    ),
    "fig11_renal": Figure(
        name="fig11_renal",
        geometry="renal_tree",
        base={
            **PAPER_MEDIUM,
            **AM,
            "Transducer.Type": "9L-D",
            "Transducer.NumberOfElements": 192.0,
            "Medium.Inhomogeneity": 0.0,
            "Microbubble.Number": 2000.0,
            # λ/8 as published is 221 M points, too large for a 24 GB GPU with today's k-Wave
            "SimulationParameters.PointsPerWavelength": 6.0,
            "Geometry.startDepth": 9e-3,
            # inlet at the deep side (published image; which lateral side is a guess)
            "Geometry.Rotation": np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]),
        },
        runs=[Run("renal", {})],
        note="Part I Fig. 11b; pulsing scheme not stated (single pulse and AM from one run)",
    ),
    "p2_fig4": Figure(
        name="p2_fig4",
        geometry="renal_tree",
        base={
            **PAPER_MEDIUM,
            **AM,
            "Medium.Inhomogeneity": 0.02,
            "SimulationParameters.PointsPerWavelength": 8.0,
            "Geometry.startDepth": 52e-3,
        },
        runs=[
            Run(
                f"{pop}_{n}",
                {"Microbubble.Number": float(n), **(mono_distribution() if pop == "mono" else {})},
                ground_truth=f"ground_truth_{pop}_{n}.h5",
            )
            for n in (10, 1000)
            for pop in ("poly", "mono")
        ],
        note="Part II Fig. 4; frequency and pressure as in the other experiments, 2 cycles assumed",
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
    from pyproteus.transmit import get_pressure_signal, get_voltage_signal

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
    # the simulated pulse is stored next to the pressure and cycles it comes from (B-337)
    s.Transmit = get_pressure_signal(get_voltage_signal(s.Transmit), s.Transducer)
    s.Medium = compute_sound_speed_extrema(s.Medium)  # c_min/c_max follow the inhomogeneity
    s.SimulationParameters.Solver = solver
    return s
