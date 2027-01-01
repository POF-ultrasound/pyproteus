"""Run times of pyproteus next to the published PROTEUS ones (Part I Fig. 9).

    python tools/paper_figures/runtimes.py [--bench fig9_bench.json] [--out-dir docs/dev/figures]

Writes ``fig9_paper.png`` (the four panels of the published Fig. 9: bars = pyproteus, estimated;
diamonds = PROTEUS, published) and ``runtimes.png`` (measured runs next to their estimate, and
estimates against frames and bubbles).

Estimates add up unit costs as the pipelines call them (:func:`pulse_seconds`), without start-up,
file I/O, set-up and the final receive filtering (``compute_RF_data``).
``--bench`` takes the unit costs of ``tools/bench/fig9_bench.py``: the minimum of the repeats, or
for k-Wave and propagation the faster rate of ``PROVISIONAL`` if there is one (same node, and load
only adds time); whiskers go to the median (usual node load). Without it all costs are
``PROVISIONAL``: k-Wave and propagation at the fastest rate seen in earlier runs on the node, the
bubble ODE from a laptop CPU, the self-sense runs assumed.

PROTEUS values were read off the published figure (about ±10 %): MATLAB, on a Quadro RTX 6000, the
GPU model of the node used here, for :data:`PUB_FRAMES` frames.
Its case is the 1024 x 432 x 270 grid; the number of time steps is not published and is scaled here
from the Fig. 10 case by depth.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Units:
    """Unit costs [s]."""

    kwave: float  # per grid point and time step
    mass_poly: float  # per bubble and time step (ODE and mass source, CPU)
    mass_mono: float
    propagate: float  # per source-receiver pair and time step (receive)
    pairs: float  # the same, bubble to bubble
    self_start: float  # self-sense: per bubble (local k-Wave run)
    self_step: float  # self-sense: per bubble and time step


PROVISIONAL = Units(
    kwave=0.0623 / 74_649_600,  # `estimate` on the node, Fig. 10 hybrid
    mass_poly=5.40 / 256 / 2816,  # Apple M5 Pro (CPU code), Fig. 10 case
    mass_mono=3.01 / 256 / 2816,
    propagate=441.7 / (2 * 500 * 102_265 * 7057),  # Fig. 11 brain run, whole bubble stage
    pairs=441.7 / (2 * 500 * 102_265 * 7057),  # same kernel
    self_start=1.0,  # assumed
    self_step=1.15e-9 * 54**3,  # assumed: small-grid k-Wave rate, 54^3 points
)


@dataclass(frozen=True)
class Case:
    points: int
    first: int  # steps: one-way window (bubbles), interactions, round trip
    inter: int
    receive: int
    voxels: int  # transducer voxels


#: Fig. 10 case, and the published grid (steps x 980/596, the ratio of the depths)
FIG10 = Case(74_649_600, 2863, 3973, 5272, 77_625)
PAPER = Case(1024 * 432 * 270, 4700, 5800, 8650, 77_625)


def pulse_seconds(
    c: Case, u: Units, bubbles: int, inter: int, hybrid: bool, mono: bool = False
) -> tuple[float, float]:
    """``(once per run, once per frame)`` seconds of one pulse."""
    ode = (u.mass_mono if mono else u.mass_poly) * bubbles
    step = u.kwave * c.points
    if hybrid:  # the bubble drive keeps the one-way length
        each = inter * (c.first * ode + c.inter * u.pairs * bubbles**2)
        each += c.first * ode + c.receive * u.propagate * bubbles * c.voxels
        return step * c.receive, each
    # the drive has the one-way length first, the interaction window's afterwards
    each = (c.first + inter * c.inter) * ode + step * (inter * c.inter + c.receive)
    if inter:  # impulse responses once per frame and pulse
        each += bubbles * (u.self_start + c.inter * u.self_step)
    return step * c.first, each


def minutes(c, u, bubbles, inter, hybrid, mono=False, pulses=1, frames=1) -> float:
    once, each = pulse_seconds(c, u, bubbles, inter, hybrid, mono)
    return pulses * (once + frames * each) / 60


def units_from_bench(rep: dict, stat) -> Units:
    s, c = rep["samples"], rep["case"]

    def slope(name: str) -> float:
        n = sorted(s.get(name, {"0": []}), key=int)
        lo, hi = n[0], n[-1]
        if lo == hi:
            raise SystemExit(f"{name}: timed for one bubble count only; run fig9_bench.py again")
        return max((stat(s[name][hi]) - stat(s[name][lo])) / (int(hi) - int(lo)), 0.0)

    n = max(s["pairs"], key=int)
    first, inter = c["steps_first_run"], c["steps_bubble_stage"]
    long = slope("self_sense")
    # per step, at most what the whole run costs (the difference of two noisy times)
    self_step = min(max((long - slope("self_sense_first")) / (inter - first), 0.0), long / inter)
    return Units(
        kwave=stat([t / int(points) for points, v in s["kwave"].items() for t in v]),
        mass_poly=slope("mass_poly") / first,
        mass_mono=slope("mass_mono") / first,
        propagate=slope("receive") / (c["transducer_voxels"] * c["steps_receive"]),
        pairs=stat(s["pairs"][n]) / (int(n) ** 2 * inter),
        self_start=long - inter * self_step,
        self_step=self_step,
    )


# ------------------------------------------------------------------ published Fig. 9 [minutes]

N3 = (100, 1000, 10_000)
PUB_FRAMES = 2  # "two frames were simulated"
PUB_SEMI = {0: (20, 23, 52), 1: (20, 26, 127), 2: (21, 28, 205), 5: (21, 36, None)}
PUB_NUM = {0: (50, 52, 71), 1: (98, 300, 2150), 2: (150, 560, None), 5: (300, None, None)}
PUB_C = {
    "Semi-analytical, polydisperse": (21, 30, 180),
    "Semi-analytical, monodisperse": (20, 26, 127),
    "Numerical, polydisperse": (98, 290, 2250),
    "Numerical, monodisperse": (97, 300, 2150),
}
SCHEMES = {"none": 1, "AM": 3, "PI": 2, "AMPI": 3}
PUB_D = {"Semi-analytical": (26, 74, 50, 74), "Numerical": (300, 860, 575, 870)}

REDS = ("#7a1518", "#c4242b", "#ef5a5a", "#f7b9b9")
BLUES = ("#252a6b", "#1673b8", "#6cb2e2", "#c3def2")

#: measured runs, 1 frame: (label, case, bubbles, pulses, interactions, hybrid, measured minutes)
_RENAL = Case(36_864_000, 2361, 3600, 4368, 56_949)
_PIPE = Case(9_331_200, 1460, 1928, 2580, 21_791)
_BRAIN = Case(69_984_000, 3927, 4769, 7316, 102_265)
_BRAIN11 = Case(49_766_400, 3797, 4115, 7057, 102_265)
_AM = Case(59_719_680, 2986, 4751, 5619, 56_949)
MEASURED = [
    ("Pipe, 300 bubbles, 2 pulses", _PIPE, 300, 2, 1, True, (4.9,)),
    ("Renal, 401 bubbles, 2 pulses", _RENAL, 401, 2, 1, True, (9.9,)),
    ("Brain, 500 bubbles, 2 pulses", _BRAIN11, 500, 2, 0, True, (30.4,)),
    ("Brain, 100 bubbles, 2 pulses", _BRAIN, 100, 2, 1, True, (39.3,)),
    ("Renal 9L-D, 10 bubbles, 3 pulses", _AM, 10, 3, 0, True, (35.6, 37.3)),
    ("Renal P4-1, 10 bubbles, 3 pulses", FIG10, 10, 3, 0, True, (80.3, 81.5, 93.3)),
    ("Renal P4-1, 10 bubbles, 3 pulses", FIG10, 10, 3, 0, False, (70.9, 78.0, 84.9)),
]


def human(m: float) -> str:
    if m < 100:
        return f"{m:.0f} min"
    return f"{m / 60:.0f} h" if m < 72 * 60 else f"{m / 1440:.0f} d"


def style(ax) -> None:
    ax.grid(axis="y", which="major", color="0.85")
    ax.grid(axis="y", which="minor", color="0.88", ls=":")
    ax.set_axisbelow(True)
    ax.tick_params(which="both", direction="in", right=True)


def panel(ax, groups, series, ylim) -> None:
    """``series``: (label, colour, values, usual-load values or None, published values)."""
    w = 0.84 / len(series)
    for k, (label, color, val, load, pub) in enumerate(series):
        x = np.arange(len(groups)) + (k - (len(series) - 1) / 2) * w
        ok = np.array([p is not None for p in pub])
        v = np.array(val, float)
        ax.bar(x[ok], v[ok], 0.88 * w, color=color, ec="k", lw=0.7, label=label)
        if load is not None:
            up = np.maximum(np.array(load, float) - v, 0)
            ax.errorbar(x[ok], v[ok], yerr=[0 * up[ok], up[ok]], fmt="none", ecolor="0.35", lw=1)
        y = np.array([p for p in pub if p is not None], float)
        ax.plot(x[ok], y, "D", ms=6, mfc="w", mec="k", mew=1.2, zorder=5)
    ax.set(yscale="log", ylim=ylim, ylabel="Runtime (minutes)", xlim=(-0.6, len(groups) - 0.4))
    ax.set_xticks(range(len(groups)), groups)
    style(ax)


def fig9(u: Units, load: Units | None, note: str, png: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(10.4, 9.2))
    ticks = ["$10^2$", "$10^3$", "$10^4$"]

    def sweep(color, label, pub, **kw):
        f = [
            [minutes(PAPER, q, n, frames=PUB_FRAMES, **kw) for n in N3] if q else None
            for q in (u, load)
        ]
        return (label, color, *f, pub)

    for a, pubs, colors, hyb, ylim in (
        (ax[0, 0], PUB_SEMI, REDS, True, (5, 3e3)),
        (ax[0, 1], PUB_NUM, BLUES, False, (5, 3e4)),
    ):
        ser = [
            sweep(c, f"{i} interaction{'s' * (i != 1)}", p, inter=i, hybrid=hyb, mono=True)
            for c, (i, p) in zip(colors, pubs.items(), strict=True)
        ]
        panel(a, ticks, ser, ylim)
        a.set_xlabel("Number of bubbles")
    ser = [
        sweep(c, k, p, inter=1, hybrid="Semi" in k, mono="mono" in k)
        for c, (k, p) in zip((REDS[3], REDS[2], BLUES[3], BLUES[1]), PUB_C.items(), strict=True)
    ]
    panel(ax[1, 0], ticks, ser, (5, 1e5))
    ax[1, 0].set_xlabel("Number of bubbles")
    ser = []
    for c, (k, p) in zip((REDS[2], BLUES[1]), PUB_D.items(), strict=True):
        f = [
            [minutes(PAPER, q, 1000, 1, "Semi" in k, True, n, PUB_FRAMES) for n in SCHEMES.values()]
            if q
            else None
            for q in (u, load)
        ]
        ser.append((k, c, *f, p))
    panel(ax[1, 1], list(SCHEMES), ser, (5, 1e4))
    ax[1, 1].set_xlabel("Pulsing scheme")
    for a, tag, title in zip(
        ax.flat, "abcd", ("Semi-analytical", "Numerical", None, None), strict=True
    ):
        leg = a.legend(
            title=title, loc="upper left", fontsize=8.5, fancybox=False, edgecolor="k",
            framealpha=1, alignment="left",
        )  # fmt: skip
        leg.get_title().set(fontweight="bold", fontsize=9)
        a.text(-0.12, 1.0, f"({tag})", transform=a.transAxes, ha="right", family="serif", size=13)
    fig.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, fc="0.6", ec="k", label=f"pyproteus, estimated ({note})"),
            plt.Line2D([], [], ls="", marker="D", ms=6, mfc="w", mec="k", mew=1.2,
                       label="PROTEUS, published (Fig. 9)"),
        ],
        loc="upper center", ncols=2, frameon=False, fontsize=11,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(png, dpi=200)
    print(f"figure: {png}")


def overview(u: Units, note: str, png: Path) -> None:
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 6.2), width_ratios=(1.05, 1))
    y = np.arange(len(MEASURED))[::-1]
    for yi, (_, case, n, pulses, inter, hyb, runs) in zip(y, MEASURED, strict=True):
        est = minutes(case, u, n, inter, hyb, pulses=pulses)
        a.barh(yi + 0.19, max(runs), 0.34, color=REDS[2] if hyb else BLUES[1], ec="k", lw=0.7)
        a.barh(
            yi - 0.19, est, 0.34, color="w", ec=REDS[2] if hyb else BLUES[1], lw=1.4, hatch="///"
        )
        span = human(min(runs))[:-4] + "–" if len(runs) > 1 else ""
        a.text(max(runs) * 1.06, yi + 0.19, span + human(max(runs)), va="center", fontsize=9)
        a.text(est * 1.06, yi - 0.19, human(est), va="center", fontsize=9, color="0.35")
    a.set_yticks(y, [m[0] for m in MEASURED])
    a.set(xscale="log", xlim=(0.8, 260), xlabel="Runtime (minutes), 1 frame")
    a.set_title("(a) Runs on the shared GPU node", loc="left", fontweight="bold", fontsize=11)
    box = plt.Rectangle
    a.legend(
        handles=[
            box((0, 0), 1, 1, fc=REDS[2], ec="k", label="Semi-analytical, measured"),
            box((0, 0), 1, 1, fc=BLUES[1], ec="k", label="Numerical, measured"),
            box((0, 0), 1, 1, fc="w", ec="0.4", hatch="///", label=f"Estimated, free GPU{note}"),
        ],
        loc="upper right", fontsize=9,
    )  # fmt: skip
    frames = (PUB_FRAMES, 10, 100, 1000)
    rows = [(100, True), (1000, True), (10_000, True), (1000, False)]
    colors = (REDS[3], REDS[2], REDS[0], BLUES[1])
    w = 0.2
    for k, ((n, hyb), c) in enumerate(zip(rows, colors, strict=True)):
        v = [minutes(PAPER, u, n, 0, hyb, frames=f) for f in frames]
        x = np.arange(4) + (k - 1.5) * w
        name = f"Semi-analytical, {n:,} bubbles" if hyb else "Numerical, 1,000 bubbles"
        b.bar(x, v, 0.9 * w, color=c, ec="k", lw=0.7, label=name)
        pub = (PUB_SEMI if hyb else PUB_NUM)[0][N3.index(n)]
        for f, xi, vi in zip(frames, x, v, strict=True):
            top = max(vi, 1.12 * pub) if f == PUB_FRAMES else vi  # clear of the published marker
            b.text(
                xi, top * 1.12, human(vi).replace(" ", "\n"), ha="center", va="bottom", fontsize=8
            )
        b.plot(x[0], pub, "D", ms=6, mfc="w", mec="k", mew=1.2, zorder=5,
               label="PROTEUS, published (2 frames)" if k == 3 else None)  # fmt: skip
    b.set(yscale="log", ylim=(5, 3e6), ylabel="Runtime (minutes)", xlabel="Number of frames")
    b.set_xticks(range(4), [f"{f:,}" for f in frames])
    b.set_title(f"(b) Estimated, free GPU{note}, published grid, 1 pulse, 1 worker", loc="left",
                fontweight="bold", fontsize=11)  # fmt: skip
    b.legend(loc="upper left", fontsize=9)
    style(b)
    a.grid(axis="x", which="major", color="0.85")
    a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(png, dpi=200)
    print(f"figure: {png}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bench", type=Path, help="JSON of tools/bench/fig9_bench.py")
    ap.add_argument("--out-dir", type=Path, default=Path("docs/dev/figures"))
    a = ap.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11})
    u, load, note = PROVISIONAL, None, "provisional unit costs"
    if a.bench:
        rep = json.loads(a.bench.read_text())
        u, load = units_from_bench(rep, min), units_from_bench(rep, np.median)
        seen = {k: getattr(PROVISIONAL, k) for k in ("kwave", "propagate", "pairs")}
        u = replace(u, **{k: min(v, getattr(u, k)) for k, v in seen.items()})
        note = "whisker: usual node load"
    print(u, load, sep="\n")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    fig9(u, load, note, a.out_dir / "fig9_paper.png")
    overview(u, "" if a.bench else " (provisional)", a.out_dir / "runtimes.png")
    for name, case, n, pulses, inter, hyb, runs in MEASURED:
        est = [minutes(case, q, n, inter, hyb, pulses=pulses) for q in (u, load) if q]
        print(f"{name}: measured {runs} min, estimated", *(f"{x:.1f}" for x in est))
    for n in N3:
        print(n, "bubbles, 0 interactions [min]:",
              {("semi" if h else "num", f): f"{minutes(PAPER, u, n, 0, h, frames=f):.1f}"
               for h in (True, False) for f in (PUB_FRAMES, 1000)})  # fmt: skip


if __name__ == "__main__":
    main()
