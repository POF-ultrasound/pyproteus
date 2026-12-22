"""Derived settings: what MainGUI's ``updateParameters`` and ``write_to_file`` add to the structs.

``default_settings()`` returns the seven ``reset_*`` structs. Before a run the settings also
need the simulation domain, the sampling rate, the grid size and the transmit delays; PROTEUS
computes them in the GUI. :func:`update_derived_settings` does it in one call (Python-first
workflow: ``default_settings()`` → edit fields → ``update_derived_settings`` → ``main_RF``).
"""

from __future__ import annotations

from .models import Settings

__all__ = ["update_derived_settings"]


def update_derived_settings(settings: Settings) -> Settings:
    """Settings with the derived fields filled in (the argument is not modified).

    Port of the MATLAB chain run by the GUI and ``write_to_file`` (as used to build the
    ``main_RF`` settings files of the M3/M4 oracle cases):

    * ``Geometry.Domain.Margin = 2 c / f0``, then ``compute_simulation_domain``
      (``Domain`` limits and vertices, ``Geometry.Center``);
    * ``update_simulation_parameters``: ``SamplingRate = f0 ppw c_max / (c CFL)`` for
      ``IndependentVariable == 'CFL'``, else ``CFL`` from the given ``SamplingRate``;
    * ``SimulationParameters.GridSize = c / (f0 ppw)`` and ``Transducer.Configuration``
      (``'Linear'`` when unset);
    * ``Transmit.Delays`` (``compute_delays``, ``DelayType == 'Compute delays'``, or zeros for
      ``'No delays'``) and ``Transmit.Apodization`` (ones for uniform apodization).

    First, absent computed fields (pulse signals, impulse responses, size table, catalogue
    values) are filled in; ones that no longer match their inputs raise
    :class:`~pyproteus.config.consistency.StaleSettingsError` (B-337).
    """
    from .consistency import complete_settings

    # the derived fields are recomputed here, so only their inputs are checked
    return _derive(complete_settings(settings, derived=False))


def _derive(settings: Settings) -> Settings:
    """The derivation itself, on complete settings (no check)."""
    import numpy as np

    from pyproteus.transducer.delays import compute_delays
    from pyproteus.transducer.domain import compute_simulation_domain

    S = settings.model_copy(deep=True)
    c = float(S.Medium.SpeedOfSound)
    f0 = float(S.Transmit.CenterFrequency)
    S.Geometry.Domain.Margin = 2 * c / f0
    S.Geometry = compute_simulation_domain(S.Geometry, S.Transducer, S.Transmit)

    sp = S.SimulationParameters
    ppw = float(sp.PointsPerWavelength) * float(S.Medium.SpeedOfSoundMaximum) / c
    if sp.IndependentVariable == "CFL":
        sp.SamplingRate = f0 * ppw / float(sp.CFL)
    elif sp.IndependentVariable == "Sampling rate":
        sp.CFL = f0 * ppw / float(sp.SamplingRate)
    sp.GridSize = c / (f0 * float(sp.PointsPerWavelength))

    if S.Transducer.Configuration is None:
        S.Transducer.Configuration = "Linear"
    n = int(S.Transducer.NumberOfElements)
    if S.Transmit.DelayType == "Compute delays":
        S.Transmit = compute_delays(S.Transmit, S.Transducer, S.Medium)
    elif S.Transmit.DelayType == "No delays":
        S.Transmit.Delays = np.zeros((1, n))
    if S.Transmit.ApodizationType == "Uniform apodization":
        S.Transmit.Apodization = np.ones((1, n))
    return S
