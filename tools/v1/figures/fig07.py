"""Part I Fig. 7: radial response R(t) of one bubble and the spectrum of its echo.

    python tools/v1/figures/fig07.py [--out fig07] [--amplitude 250e3] [--cycles 1] [--matlab]

The single-bubble simulator of PROTEUS (``microbubble-simulator/main.m``, ported as
``pyproteus.microbubble.single_bubble_response``): a 2.14 µm bubble (Segers shell, initial
surface tension 10 mN/m, Prosperetti thermal model) driven at 1.7 MHz by the P4-1 pulse, echo at
1 cm. The paper's caption gives 2.14 µm, 1.7 MHz, 250 kPa; the cycles (1) and shell are
``main.m``'s. Writes ``<out>.png`` (R(t), driving pulse, echo spectrum) and ``<out>.json``
(peak radii, expansion ratio, spectral peaks at f0, 2f0, 3f0).

``--matlab`` runs ``main.m``'s chain in MATLAB PROTEUS (engine) on the same pulse and reports the
difference (bubble-radius class, D-22).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PAPER = {"R0": 2.14e-6, "f": 1.7e6, "amplitude": 250e3}
#: zero-padded FFT length of the echo spectrum (30 kHz bins at 250 MHz; the echo is ~6 µs long)
N_FFT = 8192


def harmonics(f: np.ndarray, S: np.ndarray, f0: float, n: int = 3) -> list[dict[str, float]]:
    """Spectral magnitude at the bins nearest ``k f0`` (k = 1..n), relative to the fundamental."""
    out = []
    for k in range(1, n + 1):
        i = int(np.argmin(np.abs(f - k * f0)))
        out.append({"k": k, "f": float(f[i]), "S": float(S[i])})
    for h in out:
        h["dB_re_f0"] = float(20 * np.log10(h["S"] / out[0]["S"]))
    return out


def summary(res: Any) -> dict[str, Any]:
    R = res.response.R[0]
    f, S = res.spectrum(N_FFT)
    half = f.size // 2
    return {
        "R0_um": float(R[0] * 1e6),
        "R_max_um": float(R.max() * 1e6),
        "R_min_um": float(R.min() * 1e6),
        "expansion_ratio": float(R.max() / R[0]),
        "compression_ratio": float(R.min() / R[0]),
        "peak_pressure_Pa": float(np.abs(res.pulse.p).max()),
        "echo_peak_Pa": float(np.abs(res.p_scatter).max()),
        "spectrum_peak_MHz": float(f[np.argmax(S[1:half]) + 1] / 1e6),
        "harmonics": harmonics(f[:half], S[:half], float(res.pulse.f)),
        "n_samples": int(R.size),
    }


def matlab_check(res: Any, cycles: int, amplitude: float) -> dict[str, float]:
    """``main.m``'s chain in MATLAB PROTEUS on the same settings (radius class, D-22)."""
    import os

    root = Path(__file__).resolve().parents[3]
    for p in (root, root / "tools"):
        sys.path.insert(0, str(p))
    from tracer_bullet import kwave_tracer as kt

    kt.preload_before_engine()
    import matlab.engine
    from tests.oracle.conftest import ORACLE_MODULES, oracle_path
    from tests.oracle.test_microbubble_model import (
        ode_errors,
        put_materials,
        put_shells,
        run_matlab_response,
    )
    from tests.oracle.test_single_bubble import matlab_pulse

    session = os.environ.get("PYPROTEUS_MATLAB_SESSION")
    eng = (
        matlab.engine.connect_matlab(session)
        if session
        else matlab.engine.start_matlab("-nodesktop -nosplash")
    )
    for m in ORACLE_MODULES:  # $PYPROTEUS_ORACLE, else the developer's checkout
        eng.addpath(eng.genpath(str(oracle_path() / m)), nargout=0)
    R0 = np.array([float(res.response.R[0, 0])])
    put_materials(eng, res.liquid, res.gas)
    put_shells(eng, R0, res.shell.model, float(np.ravel(res.shell.sig_0)[0]))
    matlab_pulse(eng, float(res.pulse.f), cycles, amplitude, 4e-6)
    R_ref, Rd_ref, _ = run_matlab_response(eng)
    T = float(np.sqrt(res.liquid.rho * R0[0] ** 2 / res.liquid.P0))
    err = ode_errors(R0, T, res.response.R, res.response.Rdot, R_ref, Rd_ref)
    return {
        "radius_max_abs_diff_m": float(np.abs(res.response.R - R_ref).max()),
        "radius_class_fraction": float(err[0].max()),  # <= 1 passes (1e-3 max|x| + 3e-5)
        "velocity_class_fraction": float(err[1].max()),
        "matlab_R_max_um": float(R_ref.max() * 1e6),
    }


def plot(res: Any, png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = res.response.t * 1e6
    f, S = res.spectrum(N_FFT)
    half = f.size // 2
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    ax[0].plot(t, res.pulse.p[0] / 1e3, lw=0.9)
    ax[0].set(xlabel="time (µs)", ylabel="pressure (kPa)", title="driving pulse (P4-1)")
    ax[1].plot(t, res.response.R[0] * 1e6, lw=0.9)
    ax[1].set(xlabel="time (µs)", ylabel="radius (µm)", title="radial response")
    ax[2].plot(f[:half] / 1e6, 20 * np.log10(S[:half] / S[:half].max()), lw=0.9)
    ax[2].set(
        xlabel="frequency (MHz)", ylabel="echo spectrum (dB)", title="spectrum of the echo",
        xlim=(0, 6 * res.pulse.f / 1e6), ylim=(-60, 3),
    )  # fmt: skip
    for k in (1, 2, 3):
        ax[2].axvline(k * res.pulse.f / 1e6, color="0.7", lw=0.6, ls=":")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(png, dpi=150)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    from pyproteus.microbubble import single_bubble_response

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("fig07"))
    ap.add_argument("--radius", type=float, default=PAPER["R0"])
    ap.add_argument("--frequency", type=float, default=PAPER["f"])
    ap.add_argument("--amplitude", type=float, default=PAPER["amplitude"])
    ap.add_argument("--cycles", type=int, default=1)
    ap.add_argument("--matlab", action="store_true", help="compare with MATLAB PROTEUS")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    res = single_bubble_response(a.radius, a.frequency, a.amplitude, a.cycles)
    out = {"settings": vars(a) | {"out": str(a.out)}, "result": summary(res)}
    if a.matlab:
        out["matlab"] = matlab_check(res, a.cycles, a.amplitude)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["result"] | ({"matlab": out["matlab"]} if a.matlab else {}), indent=1))
    if not a.no_plot:
        plot(res, a.out.with_suffix(".png"))
        print(f"figure: {a.out.with_suffix('.png')}")
    return out


if __name__ == "__main__":
    main()
