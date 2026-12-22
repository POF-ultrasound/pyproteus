"""Run times of the two pipelines on one 24 GB Quadro RTX 6000, in the layout of Part I Fig. 9.

    python tools/v1/figures/runtimes.py [--out docs/dev/figures/runtimes]

(a), (b): estimates against bubbles per frame and number of frames, for the P4-1 case of
``docs/dev/performance-scaling.md`` section 3 (124 M grid points, 1 pulse, no interactions, one
worker).
From two ``pyproteus estimate`` calibrations on the node (2026-12-22):

- semi-analytical = one k-Wave run (7593 steps) + frames x bubble stage;
- numerical = first k-Wave run (3967 steps, one-way) + frames x one k-Wave run (7593 steps). Bubble
  ODEs are not included, so this is a lower bound and does not depend on the bubble count.

Both use the faster of the two k-Wave rates (114 and 395 ms/step; the node is shared).

(c), (d): measured wall times (``run.log``/``timing.json``, 2026-12-18 to 21), 1 frame each, on the
same shared node: load moves them by a factor 1.3-3 or more.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

KWAVE_S_PER_STEP = 0.114
STEPS_ROUND_TRIP, STEPS_ONE_WAY = 7593, 3967
#: bubble stage, seconds per frame: 16 h 18 min and 171 h 02 min for 1000 frames
BUBBLE_S_PER_FRAME = {100: 58.68, 1000: 615.72}
FRAMES = (1, 10, 100, 1000)

#: Fig. 10 case (10 bubbles, AMPI): inhomogeneity -> (semi-analytical, numerical) seconds.
#: numerical at 0 %: first runs 1690 s (12:39:37-13:07:47) + resumed frame 3406 s
FIG10_S = {"0%": (5600.0, 5096.0), "2%": (4815.7, 4254.5), "5%": (4889.1, 4678.5)}
#: semi-analytical runs: label -> (k-Wave and set-up, bubble stage) seconds
HYBRID_S = {
    "Renal\n10": (2009.2, 224.9),
    "Brain\n100": (2064.2, 286.7),
    "Pipe\n300": (145.6, 150.0),
    "Renal\n401": (439.4, 154.8),
    "Brain\n500": (1380.6, 441.7),
}

REDS = ("#7a1518", "#c4242b", "#ef5a5a", "#f7b9b9")
BLUES = ("#252a6b", "#1673b8", "#6cb2e2", "#c3def2")


def semi_analytical(bubbles: int, frames: int) -> float:
    return KWAVE_S_PER_STEP * STEPS_ROUND_TRIP + frames * BUBBLE_S_PER_FRAME[bubbles]


def numerical(frames: int) -> float:
    return KWAVE_S_PER_STEP * (STEPS_ONE_WAY + frames * STEPS_ROUND_TRIP)


def bars(ax, groups, series, colors, title, ylim, hatch=None) -> None:
    """Grouped bars of ``series`` (label -> seconds per group), in minutes on a log axis."""
    w = 0.8 / len(series)
    for k, ((label, sec), c) in enumerate(zip(series.items(), colors, strict=True)):
        x = np.arange(len(groups)) + (k - (len(series) - 1) / 2) * w
        ax.bar(x, np.array(sec) / 60, 0.88 * w, color=c, ec="k", lw=0.7, hatch=hatch, label=label)
    ax.set(yscale="log", ylim=ylim, ylabel="Runtime (minutes)", xlim=(-0.6, len(groups) - 0.4))
    ax.set_xticks(range(len(groups)), groups)
    ax.grid(axis="y", which="major", color="0.85")
    ax.grid(axis="y", which="minor", color="0.88", ls=":")
    ax.set_axisbelow(True)
    ax.tick_params(which="both", direction="in", right=True)
    leg = ax.legend(
        title=title, loc="upper left", fontsize=9, fancybox=False, edgecolor="k", framealpha=1,
        alignment="left", ncols=2 if len(series) > 2 else 1,
    )  # fmt: skip
    leg.get_title().set(fontweight="bold", fontsize=9)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("docs/dev/figures/runtimes"))
    a = ap.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11})
    fig, ax = plt.subplots(2, 2, figsize=(10, 8.4))
    n = tuple(BUBBLE_S_PER_FRAME)
    names = [f"{f} frame{'s' * (f > 1)}" for f in FRAMES]
    sa = {k: [semi_analytical(b, f) for b in n] for k, f in zip(names, FRAMES, strict=True)}
    nu = {k: [numerical(f)] * len(n) for k, f in zip(names, FRAMES, strict=True)}
    ticks = ["$10^2$", "$10^3$"]
    bars(ax[0, 0], ticks, sa, REDS, "Semi-analytical, estimated", (10, 2e5))
    bars(ax[0, 1], ticks, nu, BLUES, "Numerical, estimated (lower bound)", (10, 2e5))
    pair = {
        "Semi-analytical": [v[0] for v in FIG10_S.values()],
        "Numerical": [v[1] for v in FIG10_S.values()],
    }
    bars(ax[1, 0], list(FIG10_S), pair, (REDS[2], BLUES[1]), "Measured, Fig. 10 case", (1, 1e3))
    split = {
        "k-Wave and set-up": [v[0] for v in HYBRID_S.values()],
        "Bubble stage": [v[1] for v in HYBRID_S.values()],
    }
    bars(ax[1, 1], list(HYBRID_S), split, (REDS[0], REDS[2]), "Measured, semi-analytical", (1, 1e3))
    for x in ax[0]:
        x.set_xlabel("Number of bubbles")
    ax[1, 0].set_xlabel("Tissue inhomogeneity (10 bubbles, 3 pulses, 1 frame)")
    ax[1, 1].set_xlabel("Geometry and number of bubbles (1 frame)")
    for x, tag in zip(ax.flat, "abcd", strict=True):
        x.text(-0.13, 1.0, f"({tag})", transform=x.transAxes, ha="right", family="serif", size=13)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out.with_suffix(".png"), dpi=200)
    print(f"figure: {a.out.with_suffix('.png')}")
    for k in names:
        print(
            k,
            "| semi-analytical",
            [f"{v / 3600:.2f} h" for v in sa[k]],
            "| numerical",
            f"{nu[k][0] / 3600:.2f} h",
        )


if __name__ == "__main__":
    main()
