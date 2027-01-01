"""Part I Fig. 10: hybrid vs full pipeline, RMS(difference)/max of the RF per inhomogeneity.

    python tools/paper_figures/fig10.py <bundle_dir> [--out fig10] [--element N]

Reads ``<bundle>/run_<mode>_inh<NN>/rf.h5`` (``bundle.py fig10``, then the six ``pyproteus run``
lines of ``runs.json``) and writes ``<out>.json`` (numbers) and ``<out>.png`` (figure).

Metric (per inhomogeneity, full pipeline as the reference)::

    e = rms(RF_hybrid - RF_full) / max|RF_full|

over all elements, time samples, frames and pulses, for the raw pulses (``per_pulse``: one value
per pulse, and ``pulses``: all pulses together) and for the AMPI-combined RF (``combined``:
pulse 1 + 2 + 3, how ``DAS_reconstruction`` sums them; the linear tissue echo cancels there).
Both pipelines run the same tissue k-Wave simulation, so the raw pulses (tissue-dominated) agree to
~1e-6 and only the bubble part differs. The combined RF still holds the transmit's AMPI residue at
the start (larger than the bubble echoes), so ``combined_gated`` (the headline number) starts at
``GATE`` × the two-way time to the vessel box (``2 startDepth / c``). Which of these the paper's
1 / 3 / 30 % is, the paper text must say (open question, ``docs/dev/paper-figures.md``); the
values are in ``cases.FIG10_PAPER``. The figure shows, per inhomogeneity, the combined RF of one
element (hybrid, full, difference), the gate and the metrics next to the paper's.

``<out>_paper.png`` redraws it in the layout of the published Fig. 10: AMPI RF of one channel over
``PAPER_WINDOW`` (left) and a 2 µs zoom (right), numerical = full, semi-analytical = hybrid.
``paper_window`` holds rms(difference)/max|full| per channel over that window (median, min, max).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases


def load_run(path: Path) -> tuple[np.ndarray, float]:
    """RF of a run folder as ``(n_frames, n_pulses, n_elements, n_t)`` float64, and ``dt``."""
    from pyproteus.io.frames import RFFile

    f = path / "rf.h5" if path.is_dir() else path
    frames = list(RFFile(f))
    rf = np.stack([np.stack([np.asarray(p, np.float64) for p in fr.rf]) for fr in frames])
    return rf, float(frames[0].dt)


#: gate start as a fraction of the two-way time to the top of the vessel box
GATE = 0.8


def gate_index(run: Path, dt: float) -> int:
    """First sample of the gated window: ``GATE · 2 startDepth / c`` from the run's settings."""
    from pyproteus.config import load_settings_toml

    s = load_settings_toml(run / "settings.toml")
    t0 = GATE * 2 * float(s.Geometry.startDepth) / float(s.Medium.SpeedOfSound)
    return int(np.floor(t0 / dt))


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def metrics(hybrid: np.ndarray, full: np.ndarray, gate: int = 0) -> dict[str, Any]:
    """RMS(difference)/max(full), raw pulses and AMPI-combined (see module docstring);
    ``combined_gated`` uses the samples from ``gate`` on."""
    if hybrid.shape != full.shape:
        raise ValueError(f"RF shapes differ: hybrid {hybrid.shape}, full {full.shape}")
    d = hybrid - full
    ch, cf = hybrid.sum(axis=1), full.sum(axis=1)
    gh, gf = ch[..., gate:], cf[..., gate:]
    return {
        "combined_gated": _rms(gh - gf) / float(np.abs(gf).max()),
        "gate_sample": int(gate),
        "per_pulse": [_rms(d[:, k]) / float(np.abs(full[:, k]).max()) for k in range(d.shape[1])],
        "pulses": _rms(d) / float(np.abs(full).max()),
        "combined": _rms(ch - cf) / float(np.abs(cf).max()),
        "max_abs_diff_over_max": float(np.abs(d).max() / np.abs(full).max()),
        "shape": list(full.shape),
    }


#: time axis of the published Fig. 10a (s)
PAPER_WINDOW = (36e-6, 52e-6)


def paper_window_metric(hybrid: np.ndarray, full: np.ndarray, dt: float) -> dict[str, float]:
    """Per-channel rms(hybrid - full)/max|full| of the AMPI RF of frame 1 in ``PAPER_WINDOW``."""
    s = slice(int(PAPER_WINDOW[0] / dt), int(PAPER_WINDOW[1] / dt))
    h, f = hybrid[0].sum(axis=0)[:, s], full[0].sum(axis=0)[:, s]
    e = np.sqrt(np.mean((h - f) ** 2, axis=1)) / np.abs(f).max(axis=1)
    return {"median": float(np.median(e)), "min": float(e.min()), "max": float(e.max())}


def delay_ns(hybrid: np.ndarray, full: np.ndarray, dt: float) -> float:
    """Delay of the hybrid AMPI RF in ``PAPER_WINDOW`` that fits the full one best, all channels."""
    s = slice(int(PAPER_WINDOW[0] / dt), int(PAPER_WINDOW[1] / dt))
    h, f = (x[0].sum(axis=0)[:, s] for x in (hybrid, full))
    n = 2 * f.shape[1]
    cross = (np.fft.rfft(h, n) * np.fft.rfft(f, n).conj()).sum(axis=0)
    shift = np.arange(-100, 100.5, 0.5) * 1e-9
    c = (cross * np.exp(2j * np.pi * np.fft.rfftfreq(n, dt) * shift[:, None])).real.sum(axis=1)
    return float(shift[int(c.argmax())] * 1e9)


def _done(run: Path) -> bool:
    return (run / "rf.h5").is_file()


def compare(bundle: Path) -> dict[str, Any]:
    """Metrics of every inhomogeneity whose two runs are finished (others listed as missing)."""
    out: dict[str, Any] = {
        "paper": {str(k): v for k, v in cases.FIG10_PAPER.items()},
        "runs": {},
        "missing": [],
    }
    half = [("0.0_half_dt", "inh00_half_dt")]  # B-336: not in the paper
    for key, tag in [(str(h), cases.inh_tag(h)) for h in cases.FIG10_INHOMOGENEITY] + half:
        pair = [bundle / f"run_{m}_{tag}" for m in ("hybrid", "full")]
        if not all(_done(p) for p in pair):
            out["missing"] += [p.name for p in pair if not _done(p)]
            continue
        rh, dt = load_run(bundle / f"run_hybrid_{tag}")
        rf, dt_f = load_run(bundle / f"run_full_{tag}")
        if not np.isclose(dt, dt_f, rtol=1e-12):
            raise ValueError(f"{tag}: dt differs (hybrid {dt}, full {dt_f})")
        gate = gate_index(bundle / f"run_full_{tag}", dt)
        out["runs"][key] = {
            **metrics(rh, rf, gate),
            "paper_window": paper_window_metric(rh, rf, dt),
            "delay_ns": delay_ns(rh, rf, dt),
            "dt": dt,
        }
    return out


def plot(bundle: Path, res: dict[str, Any], png: Path, element: int | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hs = [h for h in cases.FIG10_INHOMOGENEITY if str(h) in res["runs"]]
    if not hs:
        raise FileNotFoundError(f"no finished hybrid/full pair in {bundle}")
    fig, axes = plt.subplots(len(hs), 1, figsize=(8, 2.6 * len(hs)), sharex=True)
    for ax, h in zip(np.atleast_1d(axes), hs, strict=True):
        tag = cases.inh_tag(h)
        rh, dt = load_run(bundle / f"run_hybrid_{tag}")
        rf, _ = load_run(bundle / f"run_full_{tag}")
        ch, cf = rh[0].sum(axis=0), rf[0].sum(axis=0)  # frame 1, AMPI-combined
        m = res["runs"][str(h)]
        g = m["gate_sample"]
        el = int(np.abs(cf[:, g:]).max(axis=1).argmax()) if element is None else element
        t = np.arange(cf.shape[1]) * dt * 1e6
        scale = np.abs(cf[:, g:]).max()
        ax.plot(t, cf[el] / scale, lw=0.8, label="full")
        ax.plot(t, ch[el] / scale, lw=0.8, ls="--", label="hybrid")
        ax.plot(t, (ch[el] - cf[el]) / scale, lw=0.8, color="0.4", label="difference")
        ax.axvline(t[g], color="r", lw=0.6, ls=":")
        ax.set_ylim(-1.3, 1.3)
        ax.set_title(
            f"inhomogeneity {100 * h:g} %: RMS(diff)/max = {100 * m['combined_gated']:.2g} % "
            f"(AMPI, gated at the red line; ungated {100 * m['combined']:.2g} %); "
            f"paper {100 * cases.FIG10_PAPER[h]:g} %",
            fontsize=8,
        )
        ax.set_ylabel(f"RF el. {el + 1} (norm.)")
    np.atleast_1d(axes)[0].legend(fontsize=8, loc="upper right")
    np.atleast_1d(axes)[-1].set_xlabel("time (µs)")
    fig.tight_layout()
    fig.savefig(png, dpi=150)


def plot_paper(bundle: Path, res: dict[str, Any], png: Path, element: int | None = None) -> None:
    """The published Fig. 10 layout; same channel and zoom for every row."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pyproteus.numerics import matlab_round

    titles = {
        0.0: "Homogeneous",
        0.02: "Moderate\ninhomogeneity (2%)",
        0.05: "Strong\ninhomogeneity (5%)",
    }
    hs = [h for h in cases.FIG10_INHOMOGENEITY if str(h) in res["runs"]]
    lines = []
    for h in hs:
        tag = cases.inh_tag(h)
        rf, dt = load_run(bundle / f"run_full_{tag}")
        rh, _ = load_run(bundle / f"run_hybrid_{tag}")
        t = np.arange(rf.shape[-1]) * dt
        w = (t >= PAPER_WINDOW[0]) & (t <= PAPER_WINDOW[1])
        lines.append((t[w] * 1e6, rf[0].sum(axis=0)[:, w], rh[0].sum(axis=0)[:, w]))
    t0, f0, _ = lines[0]
    el = int(np.abs(f0).max(axis=1).argmax()) if element is None else element
    centre = int(matlab_round(t0[np.abs(f0[el]).argmax()]))
    zoom = (centre - 1, centre + 1)
    ymax = 1.15 * max(np.abs(x[el]).max() for _, f, y in lines for x in (f, y))

    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 12})
    fig, axes = plt.subplots(len(hs), 2, figsize=(7.6, 3 * len(hs)), sharex="col", squeeze=False)
    for row, h, (t, f, y) in zip(axes, hs, lines, strict=True):
        for ax in row:
            ax.plot(t, f[el], color="#3b7dbf", lw=1.3, label="Numerical")
            ax.plot(t, y[el], color="#e0525a", lw=1.3, label="Semi-analytical")
            ax.set_ylim(-ymax, ymax)
            ax.grid(color="0.85", lw=0.8)
            ax.tick_params(direction="in", top=True, right=True)
        row[0].axvspan(*zoom, color="0.88", zorder=0)
        row[0].set_title(titles[h], fontweight="bold", fontsize=12)
        row[0].set_ylabel("Voltage (a.u.)")
        row[0].set_xlim(PAPER_WINDOW[0] * 1e6, PAPER_WINDOW[1] * 1e6)
        row[0].set_xticks([40, 45, 50])
        row[1].set_xlim(*zoom)
        row[1].set_xticks([zoom[0], centre, zoom[1]])
        row[1].tick_params(labelleft=False)
    for ax, tag in zip(axes[0], "ab", strict=True):
        ax.text(-0.02, 1.04, f"({tag})", transform=ax.transAxes, ha="right", family="serif")
        axes[-1][0 if tag == "a" else 1].set_xlabel("Time (µs)")
    axes[0][1].legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=10, fancybox=False, edgecolor="k"
    )
    fig.tight_layout()
    fig.savefig(png, dpi=200)
    print(f"figure: {png} (element {el + 1})")


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--out", type=Path, help="output stem (default <bundle>/fig10)")
    ap.add_argument("--element", type=int, help="0-based element to plot (default: loudest)")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    stem = a.out or a.bundle / "fig10"
    res = compare(a.bundle)
    stem.with_suffix(".json").write_text(json.dumps(res, indent=2))
    if res["missing"]:
        print(f"not finished (skipped): {', '.join(res['missing'])}")
    for h, m in res["runs"].items():
        print(
            f"inhomogeneity {h}: paper window {m['paper_window']['median']:.3e}, "
            f"hybrid late by {m['delay_ns']:.1f} ns, gated {m['combined_gated']:.3e}, "
            f"combined {m['combined']:.3e}, pulses {m['pulses']:.3e}"
            f", per pulse {', '.join(f'{e:.3e}' for e in m['per_pulse'])}; "
            f"paper {res['paper'].get(h, '-')}"
        )
    if not a.no_plot:
        plot(a.bundle, res, stem.with_suffix(".png"), a.element)
        print(f"figure: {stem.with_suffix('.png')}")
        plot_paper(a.bundle, res, stem.with_name(stem.name + "_paper.png"), a.element)
    return res


if __name__ == "__main__":
    main()
