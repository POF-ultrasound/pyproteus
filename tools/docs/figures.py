#!/usr/bin/env python
"""Draw the figures of the documentation site into ``docs/assets/figures/``.

    PYTHONPATH=src python tools/docs/figures.py [name ...]

Every figure is written twice, ``<name>-light.svg`` and ``<name>-dark.svg`` (the pages show one with
Material's ``#only-light`` / ``#only-dark``). Nothing here runs k-Wave or MATLAB. Where the content comes from:

* ``pipeline``, ``scene``, ``hardware``: drawn by hand below;
* ``packages``, ``libraries``: the import statements of ``src/pyproteus``;
* ``compat``: ``pyproteus.config.compat.OPTIONS``, sorted by stage in :data:`COMPAT_STAGES`;
* ``parity``: the "Summary per module" table of ``docs/parity-report.md``;
* ``real-data``, ``runtime``: ``tools/docs/measured.json`` (update it with the source named on the page);
* ``bubble``: ``pyproteus.microbubble.single_bubble_response``, run here.
"""

# ruff: noqa: E501
from __future__ import annotations

import ast
import json
import math
import re
import sys
from collections.abc import Callable
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "pyproteus"
OUT = ROOT / "docs" / "assets" / "figures"

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#ffffff", "ink": "#191919", "mute": "#666666", "line": "#8a8a8a", "grid": "#e4e4e4",
        "panel": "#f5f5f5", "file": "#ebebeb",
        "c1": "#257de0", "c2": "#f47230", "c3": "#00b894",
    },
    "dark": {
        "bg": "#1e2129", "ink": "#efefef", "mute": "#a6a8ae", "line": "#8a8d96", "grid": "#3b404d",
        "panel": "#272b35", "file": "#343946",
        "c1": "#338ced", "c2": "#e76624", "c3": "#00a888",
    },
}  # fmt: skip

#: Package layers, top to bottom: a package imports (at load time) only from the rows below it.
LAYERS: list[tuple[str, list[tuple[str, str]]]] = [
    ("Run", [
        ("cli", "pyproteus command"), ("jobs", "workers, resume, merge"),
        ("estimate", "memory and time"),
    ]),
    ("Simulate", [
        ("flow", "CFD, bubble tracks"), ("acoustic", "k-Wave runs, RF"),
        ("reconstruction", "delay-and-sum"),
    ]),
    ("Model", [
        ("geometry", "vessel mask"), ("medium", "tissue maps"), ("transducer", "probe"),
        ("transmit", "pulse"), ("microbubble", "bubble ODE"), ("io", "HDF5 files"),
    ]),
    ("Base", [
        ("config", "settings, compat"), ("numerics", "MATLAB semantics"),
        ("data", "constants"), ("backends", "k-Wave adapter"),
    ]),
]  # fmt: skip

#: ``OPTIONS`` by pipeline stage. ``CHECK_ONLY``: valid input gives the same numbers in both builds.
COMPAT_STAGES: list[tuple[str, list[str]]] = [
    ("Bubble tracks", ["grid_velocity", "nonzero_velocity"]),
    ("Grid and medium", ["pml_rounding", "rng", "exact_tissue_names"]),
    ("Probe and pulse", ["staggered_source", "double_ir_scaling", "strict_catalogue_keys",
                         "validate_pulse_amplitude"]),
    ("Bubbles and RF", ["exact_cpu_receive", "local_self_sense_period", "segers_table_closed_ends",
                        "validate_size_distribution"]),
    ("Image", ["interpolation", "zero_based_time_to_peak", "das_abs_depth_angle", "das_face_mask"]),
]  # fmt: skip
CHECK_ONLY = {
    "exact_tissue_names", "strict_catalogue_keys", "validate_pulse_amplitude",
    "validate_size_distribution",
}  # fmt: skip

FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"


class Svg:
    """A few drawing helpers over a list of SVG elements."""

    def __init__(self, w: int, h: int, t: dict[str, str], title: str) -> None:
        self.w, self.h, self.t, self.title = w, h, t, title
        self.css: list[str] = []
        self.el: list[str] = []

    def add(self, s: str) -> None:
        self.el.append(s)

    def text(
        self, x: float, y: float, s: str, size: float = 13, fill: str = "ink", *,
        weight: int = 400, anchor: str = "start", mono: bool = False, extra: str = "",
    ) -> None:  # fmt: skip
        family = f' font-family="{MONO}"' if mono else ""
        self.add(
            f'<text x="{x:g}" y="{y:g}" font-size="{size:g}" fill="{self.t[fill]}"'
            f' font-weight="{weight}" text-anchor="{anchor}"{family} {extra}>{escape(s)}</text>'
        )

    def rect(
        self, x: float, y: float, w: float, h: float, fill: str, *, r: float = 6,
        stroke: str | None = None, extra: str = "",
    ) -> None:  # fmt: skip
        s = f' stroke="{self.t[stroke]}"' if stroke else ""
        self.add(
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r:g}"'
            f' fill="{self.t.get(fill, fill)}"{s} {extra}/>'
        )

    def arrow(self, *pts: tuple[float, float]) -> None:
        d = "M" + " L".join(f"{x:g} {y:g}" for x, y in pts)
        self.add(
            f'<path d="{d}" fill="none" stroke="{self.t["line"]}" stroke-width="1.5"'
            ' stroke-linejoin="round" marker-end="url(#a)"/>'
        )

    def box(
        self, x: float, y: float, w: float, h: float, title: str, lines: list[str], code: str = "",
        color: str | None = None,
    ) -> None:  # fmt: skip
        """A step (coloured bar: where it runs) or, without ``color``, a file."""
        if color:
            self.rect(x, y, w, h, "bg", stroke="grid")
            self.rect(x, y, 5, h, color, r=2)
        else:
            self.rect(x, y, w, h, "file")
        tx = x + 14
        self.text(tx, y + 22, title, 14, weight=600, mono=color is None and "." in title)
        for i, s in enumerate(lines):
            self.text(tx, y + 41 + 16 * i, s, 12, "mute")
        if code:
            self.text(tx, y + h - 11, code, 11.5, "ink", mono=True)

    def legend(self, x: float, y: float, items: list[tuple[str | None, str]]) -> None:
        for color, label in items:
            self.rect(x, y - 10, 12, 12, color or "file", r=2)
            self.text(x + 18, y, label, 12.5)
            x += 18 + 6.7 * len(label) + 26

    def render(self) -> str:
        style = f"<style>{''.join(self.css)}</style>" if self.css else ""
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}"'
            f' width="{self.w}" height="{self.h}" font-family="{FONT}" role="img">'
            f"<title>{escape(self.title)}</title>{style}"
            '<defs><marker id="a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7"'
            f' markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" fill="{self.t["line"]}"/>'
            f'</marker></defs><rect width="{self.w}" height="{self.h}" fill="{self.t["bg"]}"/>'
            + "\n".join(self.el)
            + "</svg>\n"
        )


RUNS_ON = [
    ("c1", "Python on the CPU"),
    ("c3", "NumPy on the CPU or CuPy on the GPU"),
    ("c2", "k-Wave binary, CPU or GPU"),
    (None, "file on disk"),
]


def pipeline(t: dict[str, str]) -> str:
    s = Svg(960, 520, t, "The pyproteus pipeline, from settings and flow to images")
    w, h, xs = 164, 92, [24 + 186 * i for i in range(5)]
    rows = [(52, "1  Before the run"), (212, "2  Shared stage: once per run"), (372, "3  Frames: every frame and pulse")]  # fmt: skip
    for y, label in rows:
        s.text(xs[0], y - 12, label, 13, weight=600)
    s.rect(xs[0] - 10, rows[2][0] - 32, 3 * 186 - 2, h + 42, "panel", r=8)
    s.text(xs[0], rows[2][0] - 12, rows[2][1], 13, weight=600)
    s.text(xs[4], rows[2][0] - 12, "4  Afterwards", 13, weight=600)
    y = rows[0][0]
    s.box(xs[1], y, w, h, "Vessel and flow", ["CFD mesh, pulsatile", "series or PROTEUS grid"])
    s.box(xs[2], y, w, h, "Bubble tracks", ["positions and radii at", "every frame and pulse"], "flow", "c1")  # fmt: skip
    s.box(xs[3], y, w, h, "ground_truth.h5", ["true bubble positions,", "sizes and speeds"])
    y = rows[1][0]
    s.box(xs[0], y, w, h, "settings.toml", ["probe, tissue, bubbles,", "acquisition, solver"])
    s.box(xs[1], y, w, h, "Grid and tissue", ["sound speed, density,", "vessel on the grid"], "medium", "c1")  # fmt: skip
    s.box(xs[2], y, w, h, "Probe and pulse", ["elements, delays,", "pressure waveform"], "transducer, transmit", "c1")  # fmt: skip
    s.box(xs[3], y, w, h, "Transmit wave", ["one 3-D k-Wave run", "per pulse"], "backends.kwave", "c2")  # fmt: skip
    s.box(xs[4], y, w, h, "cache/", ["pressure at each bubble,", "tissue echo at the probe"])
    y = rows[2][0]
    s.box(xs[0], y, w, h, "Bubble response", ["radius over time (ODE),", "sound source strength"], "microbubble", "c1")  # fmt: skip
    s.box(xs[1], y, w, h, "Back to the probe", ["hybrid: Green's function", "full: k-Wave"], "acoustic", "c3")  # fmt: skip
    s.box(xs[2], y, w, h, "Element signals", ["add tissue echo, lens,", "receive response"], "acoustic", "c3")  # fmt: skip
    s.box(xs[3], y, w, h, "rf.h5", ["RF per element, frame", "and pulse"])
    s.box(xs[4], y, w, h, "Image", ["delay-and-sum", "beamforming"], "reconstruction", "c1")
    for r, cols in ((0, (1, 2)), (1, (0, 1, 2, 3)), (2, (0, 1, 2, 3))):
        for c in cols:
            m = rows[r][0] + h / 2
            s.arrow((xs[c] + w + 2, m), (xs[c + 1] - 3, m))
    x3, x4 = xs[3] + w / 2, xs[4] + w / 2
    s.arrow((x3, rows[0][0] + h + 2), (x3, rows[1][0] - 3))
    s.text(x3 + 8, rows[0][0] + h + 26, "where to record", 12, "mute")
    gap = rows[1][0] + h + 14
    s.arrow((x4, rows[1][0] + h + 2), (x4, gap), (xs[0] - 17, gap), (xs[0] - 17, rows[2][0] + h / 2), (xs[0] - 3, rows[2][0] + h / 2))  # fmt: skip
    s.legend(xs[0], 503, RUNS_ON)
    return s.render()


def scene(t: dict[str, str]) -> str:
    s = Svg(960, 440, t, "What is simulated: a plane wave crosses the vessel, the bubbles echo")
    x0, y0, w, h = 210, 58, 470, 330
    dur = 9
    vy, vh = y0 + 185, 74
    bubbles = [(262, 261, 5), (318, 286, 7), (392, 268, 4), (455, 292, 6), (520, 263, 6), (592, 283, 5)]  # fmt: skip
    k = lambda sec: f"{100 * sec / dur:.1f}%"  # noqa: E731
    s.css += [
        f"@keyframes wave{{0%,{k(0.4)}{{transform:translateY(0);opacity:1}}"
        f"{k(3.4)}{{transform:translateY({h - 34}px);opacity:.5}}{k(3.6)},100%{{transform:translateY({h - 34}px);opacity:0}}}}",
        f"@keyframes echo{{0%,{k(0.05)}{{transform:scale(.05);opacity:0}}{k(0.1)}{{transform:scale(.05);opacity:.9}}"
        f"{k(2.6)}{{transform:scale(1);opacity:0}}100%{{transform:scale(1);opacity:0}}}}",
        "@keyframes drift{from{transform:translateX(0)}to{transform:translateX(34px)}}",
        f"@keyframes s1{{0%,{k(3.2)}{{opacity:1}}{k(3.4)},{k(8.8)}{{opacity:.35}}100%{{opacity:1}}}}",
        f"@keyframes s2{{0%,{k(1.6)}{{opacity:.35}}{k(1.9)},{k(4.4)}{{opacity:1}}{k(4.7)},100%{{opacity:.35}}}}",
        f"@keyframes s3{{0%,{k(3.6)}{{opacity:.35}}{k(4.0)},{k(6.6)}{{opacity:1}}{k(7)},100%{{opacity:.35}}}}",
        f"@keyframes el{{0%,{k(3.7)}{{opacity:0}}{k(4.3)},{k(6)}{{opacity:1}}{k(7)},100%{{opacity:0}}}}",
        f".wave{{animation:wave {dur}s linear infinite}}",
        f".echo{{opacity:0;transform-box:fill-box;transform-origin:center;animation:echo {dur}s ease-out infinite backwards}}",
        f".drift{{animation:drift {dur}s linear infinite}}",
        f".s1{{animation:s1 {dur}s infinite}}.s2{{animation:s2 {dur}s infinite}}.s3{{animation:s3 {dur}s infinite}}",
        f".el{{opacity:0;animation:el {dur}s infinite}}",
        "@media (prefers-reduced-motion:reduce){*{animation:none!important}"
        ".wave{transform:translateY(120px)}.echo{opacity:.5;transform:scale(.35)}}",
    ]  # fmt: skip
    s.rect(x0, y0, w, h, "panel", r=2, stroke="line", extra='stroke-dasharray="5 4"')
    s.rect(x0 + 16, y0 + 16, w - 32, h - 32, "bg", r=0, stroke="grid")
    # tissue: fixed pseudo-random specks
    seed = 7
    for _ in range(190):
        seed = (seed * 16807) % 2147483647
        px = x0 + 22 + seed % (w - 44)
        seed = (seed * 16807) % 2147483647
        py = y0 + 40 + seed % (h - 62)
        s.add(f'<circle cx="{px}" cy="{py}" r="1.3" fill="{t["line"]}" opacity=".45"/>')
    s.add(f'<clipPath id="d"><rect x="{x0 + 16}" y="{y0 + 16}" width="{w - 32}" height="{h - 32}"/></clipPath>')  # fmt: skip
    s.rect(x0 + 16, vy, w - 32, vh, "file", r=0)
    for yy in (vy, vy + vh):
        s.add(f'<path d="M{x0 + 16} {yy}h{w - 32}" stroke="{t["line"]}" stroke-width="2"/>')
    s.arrow((x0 + 30, vy + vh - 12), (x0 + 74, vy + vh - 12))
    s.text(x0 + 80, vy + vh - 8, "flow", 12, "mute")
    # probe
    n = 24
    ew = (w - 110) / n
    for i in range(n):
        ex = x0 + 55 + i * ew
        s.rect(ex, y0 + 20, ew - 3, 12, "ink", r=1)
        s.rect(ex, y0 + 20, ew - 3, 12, "c2", r=1, extra=f'class="el" style="animation-delay:{abs(i - n / 2 + 0.5) * 0.04:.2f}s"')  # fmt: skip
    s.add('<g clip-path="url(#d)">')
    s.add(f'<g class="wave"><rect x="{x0 + 55}" y="{y0 + 36}" width="{w - 113}" height="4" fill="{t["c1"]}"/>'
          f'<rect x="{x0 + 55}" y="{y0 + 28}" width="{w - 113}" height="3" fill="{t["c1"]}" opacity=".4"/></g>')  # fmt: skip
    for bx, by, _ in bubbles:
        hit = 0.4 + (by - (y0 + 36)) / (h - 34) * 3.0  # when the wave gets there
        s.add(f'<g class="drift"><circle class="echo" style="animation-delay:{hit:.2f}s" cx="{bx}" cy="{by}" r="230"'
              f' fill="none" stroke="{t["c2"]}" stroke-width="2.5" vector-effect="non-scaling-stroke"/></g>')  # fmt: skip
    for bx, by, r in bubbles:
        s.add(f'<g class="drift"><circle cx="{bx}" cy="{by}" r="{r}" fill="{t["c2"]}" stroke="{t["bg"]}" stroke-width="2"/></g>')  # fmt: skip
    s.add("</g>")
    # labels
    s.text(x0 - 14, y0 + 31, "Probe elements", 13, weight=600, anchor="end")
    s.text(x0 - 14, y0 + 112, "Tissue", 13, weight=600, anchor="end")
    s.text(x0 - 14, y0 + 128, "random scatterers", 12, "mute", anchor="end")
    s.text(x0 - 14, vy + 34, "Vessel", 13, weight=600, anchor="end")
    s.text(x0 - 14, vy + 50, "blood and microbubbles", 12, "mute", anchor="end")
    s.text(x0 - 14, y0 + h - 14, "Absorbing layer (PML)", 13, weight=600, anchor="end")
    s.text(x0 - 14, y0 + h + 2, "dashed: k-Wave grid", 12, "mute", anchor="end")
    # axes
    ax, ay = x0 + w + 26, y0 + 26
    s.arrow((ax, ay), (ax, ay + 56))
    s.arrow((ax, ay), (ax + 56, ay))
    s.add(
        f'<circle cx="{ax}" cy="{ay}" r="5" fill="{t["bg"]}" stroke="{t["line"]}" stroke-width="1.5"/>'
    )
    s.add(f'<circle cx="{ax}" cy="{ay}" r="1.8" fill="{t["line"]}"/>')
    s.text(ax + 8, ay + 58, "x  depth", 12)
    s.text(ax + 62, ay + 4, "y  lateral", 12)
    s.text(ax + 10, ay - 10, "z  elevation", 12)
    # steps
    sx = x0 + w + 26
    for i, (cls, c, head, a, b) in enumerate([
        ("s1", "c1", "1  Transmit", "plane, focused or steered", "wave (k-Wave)"),
        ("s2", "c2", "2  Bubbles vibrate", "each one radiates its", "own nonlinear echo"),
        ("s3", "c2", "3  Echoes arrive", "bubbles and tissue, as", "RF on every element"),
    ]):  # fmt: skip
        yy = y0 + 142 + 68 * i
        s.add(f'<g class="{cls}">')
        s.rect(sx, yy - 13, 4, 50, c, r=2)
        s.text(sx + 14, yy, head, 14, weight=600)
        s.text(sx + 14, yy + 17, a, 12, "mute")
        s.text(sx + 14, yy + 33, b, 12, "mute")
        s.add("</g>")
    s.text(24, 28, "Schematic, not to scale", 12, "mute")
    return s.render()


def hardware(t: dict[str, str]) -> str:
    s = Svg(960, 500, t, "Which process and which hardware runs each part of a GPU run")
    s.rect(20, 40, 590, 340, "panel", r=8)
    s.text(36, 64, "CPU and system memory", 14, weight=600)
    s.rect(640, 40, 300, 340, "panel", r=8)
    s.text(656, 64, "GPU", 14, weight=600)
    s.text(690, 64, 'only with Solver = "3DG"', 12, "mute")
    # parent
    s.rect(36, 80, 258, 284, "bg", stroke="line")
    s.text(52, 104, "Main process", 14, weight=600)
    s.text(52, 121, "pyproteus run, once", 12, "mute")
    s.box(52, 134, 226, 58, "Settings, grid, tissue", ["probe, pulse"], color="c1")
    s.box(52, 204, 226, 58, "Starts k-Wave", ["transmit run of each pulse"], color="c2")
    s.box(52, 290, 226, 58, "Merges the parts", ["checks, writes the final RF"], color="c1")
    # workers
    for i in (2, 1, 0):
        s.rect(322 + 8 * i, 80 + 8 * i, 256, 268, "bg", stroke="line")
    s.text(338, 104, "Workers 1 to N", 14, weight=600)
    s.text(338, 121, "one process per range of frames", 12, "mute")
    s.box(338, 134, 224, 58, "Bubble response", ["always NumPy"], color="c1")
    s.box(338, 204, 224, 58, "Back to the probe, RF", ["NumPy threads, or CuPy"], color="c3")
    s.box(338, 274, 224, 58, "Starts k-Wave", ["only for full simulation"], color="c2")
    s.arrow((280, 163), (308, 163), (308, 163), (335, 163))
    # gpu
    s.box(656, 134, 268, 58, "CuPy arrays", ["propagation, element signals"], color="c3")
    s.box(656, 230, 268, 76, "k-Wave CUDA binary", ["separate program; one GPU", "per worker with --devices 0,1"], color="c2")  # fmt: skip
    s.text(656, 340, 'Without a GPU (Solver = "3DC") k-Wave', 12, "mute")
    s.text(656, 356, "runs as an OpenMP program on the CPU.", 12, "mute")
    s.arrow((564, 233), (622, 233), (622, 163), (653, 163))
    s.arrow((564, 303), (622, 303), (622, 268), (653, 268))
    # disk
    s.rect(20, 404, 920, 56, "file", r=8)
    s.text(36, 428, "Run folder on disk", 14, weight=600)
    s.text(36, 446, "resume and status read this", 12, "mute")
    for x, name, what in ((240, "cache/", "shared stage"), (420, "rf_01-06.h5 ...", "one part per worker"),
                          (620, "rf.h5", "all frames"), (780, "run.json, timing.json", "seed, versions, times")):  # fmt: skip
        s.text(x, 428, name, 12.5, mono=True)
        s.text(x, 446, what, 12, "mute")
    s.legend(24, 486, RUNS_ON[:3])
    return s.render()


# -- packages ---------------------------------------------------------------------------------


def imports() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Per package: names imported at load time, and names imported only inside functions."""
    top: dict[str, set[str]] = {}
    lazy: dict[str, set[str]] = {}
    for f in sorted(SRC.rglob("*.py")):
        rel = f.relative_to(SRC)
        pkg = rel.parts[0].removesuffix(".py")
        if pkg.startswith("_"):
            continue
        tree = ast.parse(f.read_text(encoding="utf-8"))
        late = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) or (
                isinstance(n, ast.If) and "TYPE_CHECKING" in ast.dump(n.test)
            ):
                late |= {id(x) for x in ast.walk(n)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom):
                base = ["pyproteus", *rel.parts[:-1]][: len(rel.parts) - n.level + 1]
                mod = [*base, n.module or ""] if n.level else [n.module or ""]
                name = ".".join(mod).strip(".")
                names = [f"{name}.{a.name}" for a in n.names] if name == "pyproteus" else [name]
            else:
                continue
            for name in names:
                parts = name.split(".")
                own = parts[0] == "pyproteus"
                if own and (len(parts) < 2 or parts[1].startswith("_") or parts[1] == pkg):
                    continue
                if not own and parts[0] in sys.stdlib_module_names:
                    continue
                key = parts[1] if own else f"ext:{parts[0]}"
                (lazy if id(n) in late else top).setdefault(pkg, set()).add(key)
    return top, {p: v - top.get(p, set()) for p, v in lazy.items()}


def layer_violations() -> list[str]:
    """Load-time imports that do not go to a lower row of :data:`LAYERS`."""
    level = {p: i for i, (_, row) in enumerate(LAYERS) for p, _ in row}
    top, _ = imports()
    bad = [f"{p} is in no layer" for p in top if p not in level]
    return bad + [
        f"{p} -> {q}" for p, qs in top.items() for q in qs
        if p in level and not q.startswith("ext:") and level.get(q, -1) <= level[p]
    ]  # fmt: skip


def packages(t: dict[str, str]) -> str:
    if bad := layer_violations():
        raise SystemExit(f"LAYERS no longer matches the imports: {bad}")
    s = Svg(960, 440, t, "Packages of pyproteus in layers; imports go downwards")
    lx, width = 130, 806
    for i, (label, row) in enumerate(LAYERS):
        y = 24 + 98 * i
        s.rect(16, y, 928, 80, "panel", r=8)
        s.text(32, y + 45, label, 14, weight=600)
        gap = 10
        w = (width - gap * (len(row) - 1)) / len(row)
        for j, (name, what) in enumerate(row):
            x = lx + j * (w + gap)
            s.rect(x, y + 12, w, 56, "bg", stroke="grid")
            s.text(
                x + w / 2, y + 36, name, 12.5 if len(row) > 5 else 14, anchor="middle", mono=True
            )
            s.text(x + w / 2, y + 54, what, 12, "mute", anchor="middle")
        if i < len(LAYERS) - 1:
            s.arrow((lx + width / 2, y + 81), (lx + width / 2, y + 96))
    s.text(32, 428, "At load time a package imports only from the rows below it.", 12.5, "mute")
    return s.render()


LIBRARIES = [
    ("numpy", "arrays"), ("scipy", "interpolation, statistics, sparse"), ("h5py", "HDF5 files"),
    ("pydantic", "settings models"), ("typer", "command line"), ("kwave", "k-Wave (k-wave-python)"),
    ("pooch", "downloads"), ("cupy", "GPU arrays, optional"), ("meshio", "mesh formats, optional"),
    ("psutil", "free memory, optional"), ("threadpoolctl", "BLAS threads, optional"),
]  # fmt: skip


def libraries(t: dict[str, str]) -> str:
    top, lazy = imports()
    pkgs = [p for _, row in LAYERS for p, _ in row]
    used = {x[4:] for d in (top, lazy) for v in d.values() for x in v if x.startswith("ext:")}
    if missing := used - {n for n, _ in LIBRARIES}:
        raise SystemExit(f"libraries not in LIBRARIES: {missing}")
    x0, y0, dx, dy = 330, 118, 36.5, 27
    s = Svg(960, y0 + dy * len(LIBRARIES) + 40, t, "Which package uses which library")
    for j, p in enumerate(pkgs):
        x = x0 + dx * j + dx / 2
        s.text(
            x + 4, y0 - 12, p, 12.5, mono=True, extra=f'transform="rotate(-45 {x + 4:g} {y0 - 12})"'
        )
    for i, (lib, what) in enumerate(LIBRARIES):
        y = y0 + dy * i
        if i % 2 == 0:
            s.rect(16, y, 928, dy, "panel", r=0)
        s.text(24, y + 18, lib, 12.5, mono=True)
        s.text(136, y + 18, what, 12, "mute")
        for j, p in enumerate(pkgs):
            cx, cy = x0 + dx * j + dx / 2, y + dy / 2
            if f"ext:{lib}" in top.get(p, ()):
                s.add(f'<circle cx="{cx:g}" cy="{cy:g}" r="6" fill="{t["c1"]}"/>')
            elif f"ext:{lib}" in lazy.get(p, ()):
                s.add(f'<circle cx="{cx:g}" cy="{cy:g}" r="5" fill="none" stroke="{t["c1"]}" stroke-width="2"/>')  # fmt: skip
    y = y0 + dy * len(LIBRARIES) + 24
    s.add(f'<circle cx="30" cy="{y - 4}" r="6" fill="{t["c1"]}"/>')
    s.text(44, y, "imported when the package loads", 12.5)
    s.add(f'<circle cx="270" cy="{y - 4}" r="5" fill="none" stroke="{t["c1"]}" stroke-width="2"/>')
    s.text(284, y, "imported only when a function needs it", 12.5)
    return s.render()


def compat(t: dict[str, str]) -> str:
    from pyproteus.config.compat import OPTIONS

    names = [n for _, ns in COMPAT_STAGES for n in ns]
    if sorted(names) != sorted(OPTIONS):
        raise SystemExit(f"COMPAT_STAGES does not match OPTIONS: {set(names) ^ set(OPTIONS)}")
    s = Svg(960, 330, t, "The options behind the compat switch, by pipeline stage")
    w, pitch = 180, 186
    for i, (stage, opts) in enumerate(COMPAT_STAGES):
        x = 17 + pitch * i
        s.text(x + 2, 34, stage, 14, weight=600)
        if i:
            s.arrow((x - 32, 29), (x - 8, 29)) if len(COMPAT_STAGES[i - 1][0]) < 13 else None
        for j, o in enumerate(opts):
            y = 52 + 58 * j
            check = o in CHECK_ONLY
            s.rect(x, y, w, 48, "bg", stroke="grid")
            s.rect(x, y, 5, 48, "line" if check else "c1", r=2)
            s.text(x + 11, y + 20, o, 10.4, mono=True)
            a, b = OPTIONS[o]
            v = {True: "on", False: "off"}
            s.text(x + 12, y + 37, f"{v.get(a, a) if isinstance(a, bool) else a} → {v.get(b, b) if isinstance(b, bool) else b}", 11.5, "mute")  # fmt: skip
    s.legend(19, 312, [("c1", "changes results"), ("line", "only refuses invalid input")])
    s.text(500, 312, "matlab value → native value", 12.5, "mute")
    return s.render()


# -- bubble -----------------------------------------------------------------------------------


def bubble(t: dict[str, str]) -> str:
    """The paper's Fig. 7 bubble (2.14 µm, 1.7 MHz, 250 kPa, one cycle), slowed down."""
    import numpy as np

    from pyproteus.microbubble import single_bubble_response

    res = single_bubble_response(2.14e-6, 1.7e6, 250e3, 1)
    tt = res.response.t * 1e6
    R = res.response.R[0] * 1e6
    p = np.interp(tt, tt[: res.pulse.p.shape[1]], res.pulse.p[0][: tt.size]) / 1e3
    t1 = 4.0
    on = tt <= t1
    tt, R, p = tt[on], R[on], p[on]
    s = Svg(960, 380, t, "A 2.14 µm bubble driven by a 1.7 MHz, 250 kPa pulse")
    dur = 12
    n = 160
    i = np.linspace(0, tt.size - 1, n + 1).round().astype(int)
    frames = "".join(
        f"{100 * k / n:.2f}%{{transform:scale({R[j] / R[0]:.3f})}}" for k, j in enumerate(i)
    )
    px, pw = 420, 500
    s.css += [
        f"@keyframes r{{{frames}}}",
        f"@keyframes c{{from{{transform:translateX(0)}}to{{transform:translateX({pw}px)}}}}",
        f".r{{transform-box:fill-box;transform-origin:center;animation:r {dur}s linear infinite}}",
        f".c{{animation:c {dur}s linear infinite}}",
        "@media (prefers-reduced-motion:reduce){.r,.c{animation:none}.c{opacity:0}}",
    ]
    scale = 32.0  # px per µm
    cx, cy = 180, 176
    s.add(f'<circle class="r" cx="{cx}" cy="{cy}" r="{R[0] * scale:.1f}" fill="{t["c2"]}" fill-opacity=".3" stroke="{t["c2"]}" stroke-width="2.5"/>')  # fmt: skip
    s.add(f'<circle cx="{cx}" cy="{cy}" r="{R[0] * scale:.1f}" fill="none" stroke="{t["line"]}" stroke-dasharray="4 4"/>')  # fmt: skip
    s.text(cx, 324, f"dashed: size at rest, {R[0]:.2f} µm radius", 12.5, "mute", anchor="middle")
    s.text(cx, 342, f"{dur / t1:g} million times slower than real time", 12.5, "mute", anchor="middle")  # fmt: skip

    def trace(y: float, h: float, v: Any, lo: float, hi: float, ticks: list[float], color: str, name: str) -> None:  # fmt: skip
        s.text(px, y - 10, name, 13, weight=600)
        for k in ticks:
            yy = y + h * (hi - k) / (hi - lo)
            s.add(f'<path d="M{px} {yy:.1f}h{pw}" stroke="{t["grid"]}"/>')
            s.text(px - 8, yy + 4, f"{k:g}", 12, "mute", anchor="end")
        pts = " ".join(f"{px + pw * a / t1:.1f},{y + h * (hi - b) / (hi - lo):.1f}" for a, b in zip(tt, v, strict=True))  # fmt: skip
        s.add(f'<polyline points="{pts}" fill="none" stroke="{t[color]}" stroke-width="2" stroke-linejoin="round"/>')  # fmt: skip

    step = slice(None, None, max(1, tt.size // 500))
    tt, R, p = tt[step], R[step], p[step]
    trace(42, 110, p, -300, 300, [-200, 0, 200], "c1", "Driving pressure (kPa)")
    trace(202, 120, R, 0.5, 3.5, [1, 2, 3], "c2", "Bubble radius (µm)")
    for k in range(5):
        s.text(px + pw * k / t1, 342, f"{k}", 12, "mute", anchor="middle")
    s.text(px + pw / 2, 364, "time (µs)", 12.5, "mute", anchor="middle")
    s.add(f'<path class="c" d="M{px} 42V322" stroke="{t["ink"]}" stroke-width="1.5"/>')
    return s.render()


# -- plots ------------------------------------------------------------------------------------


def _plt(t: dict[str, str]) -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcdefaults()
    plt.rcParams.update({
        "svg.hashsalt": "pyproteus", "font.family": ["Helvetica", "Arial", "DejaVu Sans"], "figure.facecolor": t["bg"], "axes.facecolor": t["bg"],
        "axes.edgecolor": t["grid"], "axes.labelcolor": t["mute"], "text.color": t["ink"],
        "xtick.color": t["mute"], "ytick.color": t["mute"], "ytick.labelcolor": t["ink"],
        "grid.color": t["grid"], "font.size": 10.5, "axes.spines.top": False, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": t["ink"],
        "axes.spines.right": False, "axes.spines.left": False, "xtick.bottom": False,
        "ytick.left": False, "axes.axisbelow": True,
    })  # fmt: skip
    return plt


def _svg(plt: Any, fig: Any) -> str:
    import io

    b = io.StringIO()
    fig.savefig(b, format="svg", metadata={"Date": None})
    plt.close(fig)
    return re.sub(r"[ \t]+$", "", b.getvalue(), flags=re.M)


def _exact_axis(ax: Any, lo: float, exact: float, t: dict[str, str]) -> None:
    """Log axis of fractions of the limit, with a place for exactly equal results."""
    ax.set_xscale("log")
    ax.set_xlim(exact / 3, 5)
    decades = [10.0**k for k in range(lo, 1, 2)]
    ax.set_xticks([exact, *decades], ["equal", *["limit" if d == 1 else f"$10^{{{round(math.log10(d))}}}$" for d in decades]])  # fmt: skip
    ax.minorticks_off()
    ax.grid(axis="x", lw=0.8)
    ax.axvline(1, color=t["ink"], lw=1.5)


def parity_rows() -> dict[str, list[float]]:
    """Worst ratio (measured / tolerance) of every test module, by package."""
    text = (ROOT / "docs" / "parity-report.md").read_text(encoding="utf-8")
    table = text.split("## Summary per module")[1].split("## Per test")[0]
    out: dict[str, list[float]] = {}
    for line in table.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != 6 or not cells[0].startswith("`"):
            continue
        name = cells[0].split("`")[1]
        if name.startswith("tests."):
            continue
        if "end-to-end" in cells[1]:
            pkg = "whole chain (RF)"
        elif name == "single_bubble":
            pkg = "microbubble"
        else:
            pkg = re.split(r"[.,\s]", name)[0]
        out.setdefault(pkg, []).append(float(cells[-2]))
    return out


def parity(t: dict[str, str]) -> str:
    plt = _plt(t)
    rows = parity_rows()
    order = sorted(rows, key=lambda k: (k != "whole chain (RF)", -max(rows[k])))
    fig, ax = plt.subplots(figsize=(8.8, 4.6), layout="constrained")
    exact = 1e-9
    for i, k in enumerate(order):
        v = [x or exact for x in rows[k]]
        ax.plot([exact / 3, 5], [i, i], color=t["grid"], lw=0.8, zorder=0)
        ax.scatter(v, [i] * len(v), s=62, color=t["c1"], edgecolor=t["bg"], lw=1.2, zorder=3)
    _exact_axis(ax, -7, exact, t)
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_xlabel("largest difference from MATLAB, as a fraction of the allowed limit")
    return _svg(plt, fig)


def real_data(t: dict[str, str]) -> str:
    plt = _plt(t)
    d = json.loads((ROOT / "tools/docs/measured.json").read_text())["real_data"]
    fig, ax = plt.subplots(figsize=(8.8, 3.8), layout="constrained")
    marks = ["o", "s", "D"]
    exact = 1e-7
    for g, name in enumerate(d["geometries"]):
        x = [max(c["values"][g] / c["limit"], exact) for c in d["checks"]]
        y = [i + 0.2 * (g - 1) for i in range(len(x))]
        ax.scatter(x, y, s=52, marker=marks[g], color=t[f"c{g + 1}"], edgecolor=t["bg"], lw=1, zorder=3, label=name)  # fmt: skip
    _exact_axis(ax, -4, exact, t)
    ax.set_xticks([exact, 1e-4, 1e-3, 1e-2, 1e-1, 1], ["below $10^{-7}$", "$10^{-4}$", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$", "limit"])  # fmt: skip
    ax.set_yticks(range(len(d["checks"])), [c["label"] for c in d["checks"]])
    ax.invert_yaxis()
    ax.set_xlabel("difference from MATLAB, as a fraction of the allowed limit")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3, frameon=False)
    return _svg(plt, fig)


def runtime(t: dict[str, str]) -> str:
    plt = _plt(t)
    d = json.loads((ROOT / "tools/docs/measured.json").read_text())["runtime"]
    fig, axs = plt.subplots(
        1, 3, figsize=(9.6, 3.1), layout="constrained", width_ratios=[1, 1, 1.5]
    )
    b = d["bubble_stage_bubbles"]
    ax = axs[0]
    ax.plot(b["bubbles"], b["seconds"], "-o", color=t["c1"], lw=2, ms=7)
    ax.set(title="Bubble stage", yticks=[0, 5, 10, 15, 20], xticks=[0, 50, 100, 200], xlabel="bubbles (16 threads)", ylabel="seconds per frame and pulse", xlim=(0, 215), ylim=(0, 22))  # fmt: skip
    ax.annotate(f"{b['seconds'][-1]:.0f} s", (b["bubbles"][-1], b["seconds"][-1]), xytext=(-8, 4), textcoords="offset points", ha="right")  # fmt: skip
    ax.grid(axis="y", lw=0.8)
    h = d["bubble_stage_threads"]
    ax = axs[1]
    bars = ax.bar([str(n) for n in h["threads"]], h["seconds"], width=0.55, color=t["c1"])
    ax.bar_label(bars, [f"{v:.0f} s" for v in h["seconds"]], padding=3, color=t["ink"])
    ax.set(title="Bubble stage", xlabel="CPU threads (100 bubbles)", yticks=[], ylim=(0, 22))
    q = d["streamlines"]
    ax = axs[2]
    bars = ax.barh(q["labels"], q["seconds"], height=0.5, color=t["c1"])
    ax.bar_label(bars, [f"{v:.2g} s" for v in q["seconds"]], padding=4, color=t["ink"])
    ax.invert_yaxis()
    ax.set(title="Bubble tracks (100 bubbles)", xticks=[], xlim=(0, 1.2 * max(q["seconds"])))
    return _svg(plt, fig)


FIGURES: dict[str, Callable[[dict[str, str]], str]] = {
    "pipeline": pipeline, "scene": scene, "hardware": hardware, "packages": packages,
    "libraries": libraries, "compat": compat, "bubble": bubble, "parity": parity,
    "real-data": real_data, "runtime": runtime,
}  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    names = (sys.argv[1:] if argv is None else argv) or list(FIGURES)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        for mode, t in THEMES.items():
            (OUT / f"{name}-{mode}.svg").write_text(FIGURES[name](t), encoding="utf-8")
        print(name)


if __name__ == "__main__":
    main()
