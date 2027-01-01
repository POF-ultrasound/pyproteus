"""Pulsatile SimVascular validation: VMR 0140_H_CORO_KD (rigid wall, svSolver/svPost).

Runs the time-varying flow checks of ``docs/dev/flow-pulsatile-validation.md`` on the
Vascular Model Repository case and prints/writes the numbers (JSON) and the figure
of bubble paths coloured by cardiac phase.

Data (not in the repo; VMR licence: research use, keep the copyright notice, cite
Wilson et al. 2013, J. Med. Devices 7(4) 040923), under
``$PYPROTEUS_FLOW_SAMPLES_PATH`` (default ``~/.cache/pyproteus/flow-samples``)::

    vmr_0140_H_CORO_KD/
      results/KDR13_rigid.vtu      # svresults/0140_H_CORO_KD/0140_H_CORO_KD_3D_RIGID_VTU.zip
      0140_H_CORO_KD/              # svprojects/0140_H_CORO_KD.zip (Images/ not needed)
        Meshes/mesh-complete/mesh-surfaces/*.vtp
        Simulations/Rigid/solver.inp, coronaryModel.txt

Both zips from https://www.vascularmodel.com/ (index: ``dataset/dataset-svresults.csv``).

Usage::

    python tools/validation/pulsatile_validation.py [--quick] [--out DIR] [--figure PNG]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

#: svSolver time step (``solver.inp``) and heart cycle (``coronaryModel.txt``) of the case
DT = 0.000603
PERIOD = 0.603
#: cardiac output (L/min) and coronary split (%) of ``0140_H_CORO_KD_ClinicalData.csv`` /
#: ``coronary.csv``
CARDIAC_OUTPUT = 1.85
CORONARY_SPLIT = 4.0
PLACEMENT = {"length_scale": 0.01, "pressure_scale": 0.1}  # cm-g-s -> SI
CORONARY_CAPS = ("cap_lca1", "cap_lca2", "cap_rca1")
SIZES = ([1.0], [1.5e-6])


def case_dir() -> Path:
    root = os.environ.get("PYPROTEUS_FLOW_SAMPLES_PATH")
    root_p = Path(root) if root else Path.home() / ".cache" / "pyproteus" / "flow-samples"
    return root_p / "vmr_0140_H_CORO_KD"


def result_file(case: Path) -> Path:
    return case / "results" / "KDR13_rigid.vtu"


def surfaces_dir(case: Path) -> Path:
    return case / "0140_H_CORO_KD" / "Meshes" / "mesh-complete" / "mesh-surfaces"


def open_source(case: Path):
    from pyproteus.flow import read_flow_source

    return read_flow_source(result_file(case), dt=DT, surfaces=surfaces_dir(case))


def open_model(case: Path, *, interpolation: str = "linear", period: float | None = PERIOD):
    from pyproteus.flow import load_flow

    return load_flow(
        open_source(case),
        placement=PLACEMENT,
        periodic=True,
        period=period,
        time_interpolation=interpolation,
    )


def peak_rss_mb() -> float:
    """Peak resident memory of this process (MB); NaN where ``resource`` is missing
    (Windows)."""
    try:
        import resource
    except ImportError:
        return float("nan")
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def patch_fluxes(model) -> dict[str, np.ndarray]:
    """Net flux (m³/s, positive out) of each patch at each stored step (P1 exact)."""
    b = model.boundary
    out = {n: np.zeros(model.field.times.size) for n in b.patch_names}
    for k in range(model.field.times.size):
        u = model.field.step(k)[0]
        un = (u[b.triangles].mean(axis=1) * b.normals).sum(axis=1) * b.areas
        for i, n in enumerate(b.patch_names):
            out[n][k] = un[b.patch == i].sum()
    return out


def flux_summary(model) -> dict:
    q = patch_fluxes(model)
    qin = -sum(
        v
        for n, v in q.items()
        if model.boundary.patch_roles[model.boundary.patch_names.index(n)] == "inlet"
    )
    qout = sum(
        v
        for n, v in q.items()
        if model.boundary.patch_roles[model.boundary.patch_names.index(n)] == "outlet"
    )
    qwall = sum(
        v
        for n, v in q.items()
        if model.boundary.patch_roles[model.boundary.patch_names.index(n)] == "wall"
    )
    imb = (qout - qin) / np.maximum(np.abs(qin), np.abs(qout))
    qcor = sum(q[n] for n in CORONARY_CAPS)
    return {
        "inflow_ml_s": (qin * 1e6).tolist(),
        "outflow_ml_s": (qout * 1e6).tolist(),
        "coronary_ml_s": (qcor * 1e6).tolist(),
        "max_abs_imbalance": float(np.abs(imb).max()),
        "max_wall_flux_rel": float(np.abs(qwall).max() / np.abs(qin).max()),
        "mean_inflow_l_min": float(qin.mean() * 6e4),
        "coronary_split_pct": float(100 * qcor.mean() / qin.mean()),
        "min_inflow_ml_s": float(qin.min() * 1e6),
        "min_patch_outflow_ml_s": {n: float(q[n].min() * 1e6) for n in CORONARY_CAPS},
        "peak_speed_m_s": float(
            max(np.linalg.norm(model.field.step(k)[0], axis=1).max() for k in range(len(qin)))
        ),
    }


def realized_steps(model, **kw) -> tuple[np.ndarray, list[float], float]:
    """Step check of one bubble: ``(2 × gaps between its RHS times, max_step values
    passed to rk4_cfl, the run's max_step)``.

    RK4 evaluates at t, t+h/2, t+h. Rejected (longer) attempts add times that split
    later gaps, so ``2 × gap`` is a lower bound of the accepted steps, not an upper
    one: it shows the steps reach the cap; that no step exceeds it rests on the
    ``max_step`` passed to every ``rk4_cfl`` call (recorded here) and its contract.
    """
    import pyproteus.flow.trajectories as tr
    from pyproteus.flow import generate_trajectories

    seen: list[np.ndarray] = []
    passed: list[float] = []
    orig = tr.rk4_cfl

    def spy(fun, t_out, Y0, **k):
        passed.append(float(k.get("max_step") or np.inf))

        def f(s, Y):
            seen.append(np.array(s, dtype=float))
            return fun(s, Y)

        return orig(f, t_out, Y0, **k)

    tr.rk4_cfl = spy
    try:
        gt = generate_trajectories(model, n_bubbles=1, size_distribution=SIZES, **kw)
    finally:
        tr.rk4_cfl = orig
    s = np.unique(np.concatenate(seen))
    return 2 * np.diff(s), passed, float(gt.settings["max_step"])


def memory_split(case: Path) -> dict:
    """Peak RSS (MB) after each stage, in this (fresh) process: read, all steps decoded,
    mesh + point locator built. ``ru_maxrss`` is a process peak, so run alone."""
    from pyproteus.flow.mesh import UnstructuredMesh

    out = {"start": peak_rss_mb()}
    src = open_source(case)
    out["read"] = peak_rss_mb()
    steps = [
        (src.fields(k)["velocity"].values, src.fields(k)["pressure"].values)
        for k in range(src.n_steps)
    ]
    out["all_steps_decoded"] = peak_rss_mb()
    out["steps_mb_float64"] = sum(u.nbytes + p.nbytes for u, p in steps) / 1e6
    mesh = UnstructuredMesh(src.points * PLACEMENT["length_scale"], src.cells)
    mesh.locate(src.points[:10] * PLACEMENT["length_scale"])
    out["mesh_and_locator"] = peak_rss_mb()
    n_cells = sum(len(c) for _, c in src.cells)
    out["mesh_kb_per_cell"] = (out["mesh_and_locator"] - out["all_steps_decoded"]) * 1e3 / n_cells
    return out


def compare_interpolation(case: Path, n_bubbles: int, n_frames: int, frame_rate: float) -> dict:
    """Same seeds, linear vs cubic time interpolation; bubbles without re-entry."""
    from pyproteus.flow import generate_trajectories

    out = {}
    gts = {}
    for interp in ("linear", "cubic"):
        m = open_model(case, interpolation=interp)
        t0 = time.perf_counter()
        gts[interp] = generate_trajectories(
            m, n_bubbles=n_bubbles, n_frames=n_frames, frame_rate=frame_rate,
            size_distribution=SIZES, rng=3,
        )  # fmt: skip
        out[f"time_{interp}_s"] = time.perf_counter() - t0
    a, b = gts["linear"], gts["cubic"]
    sa, sb = a.stream_numbers[0], b.stream_numbers[0]  # (frames, bubbles)
    # last frame before the first re-entry in either run (re-entries draw new random
    # positions, so the runs part there)
    changed = (sa != sa[:1]) | (sb != sb[:1])
    last = np.where(changed.any(axis=0), changed.argmax(axis=0) - 1, sa.shape[0] - 1)
    ok = last >= 1
    idx = np.flatnonzero(ok)
    pa, pb = a.positions[0], b.positions[0]
    d_end = np.linalg.norm(pa[last[idx], idx] - pb[last[idx], idx], axis=-1)
    seg = np.linalg.norm(np.diff(pa, axis=0), axis=-1)  # (F-1, N)
    path = np.array([seg[: last[i], i].sum() for i in idx])
    rel = d_end / np.maximum(path, 1e-12)
    dur = last[idx] / frame_rate
    out.update(
        n_compared=int(idx.size),
        tracked_s_median=float(np.median(dur)),
        diff_um_median=float(np.median(d_end) * 1e6),
        diff_um_p95=float(np.percentile(d_end, 95) * 1e6),
        diff_um_max=float(d_end.max() * 1e6),
        diff_rel_path_median=float(np.median(rel)),
        diff_rel_path_p95=float(np.percentile(rel, 95)),
        path_mm_median=float(np.median(path) * 1e3),
    )
    return out


def run(quick: bool = False, figure: Path | None = None) -> dict:

    case = case_dir()
    if not result_file(case).exists():
        raise SystemExit(f"VMR 0140_H_CORO_KD not found under {case} (see the module docstring)")
    res: dict = {"case": "VMR 0140_H_CORO_KD rigid", "dt": DT, "period_known": PERIOD}
    vtu = result_file(case)
    res["file_mb"] = vtu.stat().st_size / 1e6

    # --- lazy loading
    rss0 = peak_rss_mb()
    t0 = time.perf_counter()
    src = open_source(case)
    res["read_s"] = time.perf_counter() - t0
    res["n_steps"], res["n_points"] = src.n_steps, int(src.points.shape[0])
    res["n_cells"] = int(sum(len(c) for _, c in src.cells))
    res["steps_mb_uncompressed"] = src.n_steps * src.points.shape[0] * 4 * 8 / 1e6
    t0 = time.perf_counter()
    model = open_model(case)
    res["load_flow_s"] = time.perf_counter() - t0
    res["loads_after_load_flow"] = model.field.loads
    res["rss_after_load_flow_mb"] = peak_rss_mb()
    res["rss_before_mb"] = rss0

    # --- boundary roles and flux balance
    res["roles"] = {d["name"]: d["role"] for d in model.boundary.summary()}
    res["flux"] = flux_summary(model)

    # --- period detection
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", UserWarning)
        detected = open_model(case, period=None).field.period
    res["period_detected"] = detected
    res["period_warnings"] = [str(x.message) for x in w if issubclass(x.category, UserWarning)]

    # --- step cap (slow diastolic flow, long frame intervals)
    h, passed, cap = realized_steps(model, n_frames=4, frame_rate=10.0, rng=5)
    res["step_cap"] = {
        "max_step": cap,
        "half_cfd_step": 0.5 * float(np.diff(model.field.times).min()),
        "max_step_passed_to_rk4": max(passed),
        "largest_step_lower_bound": float(h.max()),
        "fraction_of_rhs_gaps_at_cap": float(np.mean(h >= 0.999 * cap)),
        "n_rhs_gaps": int(h.size),
    }

    # --- linear vs cubic
    res["interp"] = compare_interpolation(case, 100 if quick else 300, 60, 100.0)

    # --- re-entry, wall contacts, pressure: one cycle at 100 Hz
    res.update(tracking(case, 300, 61, 100.0, figure))
    return res


def tracking(case: Path, n_b: int, n_f: int, fr: float, figure: Path | None = None) -> dict:
    """One ``generate_trajectories`` run: time, memory, re-entries, walls, pressure."""
    from pyproteus.flow import generate_trajectories

    res: dict = {}
    m = open_model(case)
    rss0 = peak_rss_mb()
    t0 = time.perf_counter()
    gt = generate_trajectories(
        m, n_bubbles=n_b, n_frames=n_f, frame_rate=fr, size_distribution=SIZES, rng=7
    )
    res["bench"] = {
        "n_bubbles": n_b,
        "n_frames": n_f,
        "frame_rate": fr,
        "seconds": time.perf_counter() - t0,
        "peak_rss_before_mb": rss0,
        "peak_rss_mb": peak_rss_mb(),
        "loads": m.field.loads,
        "stats": gt.settings["stats"],
    }
    pos = gt.positions[0].reshape(-1, 3)
    res["inside_fraction"] = float(m.mesh.inside(pos).mean())
    p = gt.extra["pressure"][0]
    fp = np.array([m.field.step(k)[1] for k in range(m.field.times.size)])
    res["pressure"] = {
        "bubble_min_pa": float(p.min()),
        "bubble_max_pa": float(p.max()),
        "field_min_pa": float(fp.min()),
        "field_max_pa": float(fp.max()),
        "finite": bool(np.isfinite(p).all()),
    }
    sn = gt.stream_numbers[0]
    res["reentry"] = {
        "reentries": int(gt.settings["stats"]["reentries"]),
        "bubbles_reentered": int(np.any(sn != sn[:1], axis=0).sum()),
        "frozen": int(gt.settings["stats"]["frozen"]),
    }
    res["wall_contacts"] = {
        "total": int(gt.settings["stats"]["wall_contacts"]),
        "bubbles_with_contact": int((gt.extra["wall_contacts"][0].sum(axis=0) > 0).sum()),
    }
    if figure is not None:
        plot_paths(m, gt, flux_summary(m), figure)
    return res


def plot_paths(model, gt, flux: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    t0 = float(model.field.times[0])
    cfd = gt.extra["cfd_time"][0]  # (frames, bubbles)
    phase = ((cfd - t0) % PERIOD) / PERIOD
    pos = gt.positions[0] * 1e3  # mm
    sn = gt.stream_numbers[0]
    cmap = plt.get_cmap("twilight")
    fig = plt.figure(figsize=(9, 4.2), dpi=130)
    ax = fig.add_axes([0.06, 0.12, 0.5, 0.8])
    ax2 = fig.add_axes([0.66, 0.55, 0.3, 0.35])
    # mesh outline: wall triangle centroids, light grey
    c = model.boundary.centroids[model.boundary.role == 0] * 1e3
    ax.scatter(c[::3, 0], c[::3, 1], s=0.2, c="#d0d0d0", lw=0, rasterized=True)
    segs, cols = [], []
    nb = min(pos.shape[1], 400)
    for b in range(nb):
        for f in range(pos.shape[0] - 1):
            if sn[f, b] != sn[f + 1, b]:
                continue  # re-entry: no segment across the jump
            segs.append(pos[f : f + 2, b, :2])
            cols.append(phase[f, b])
    lc = LineCollection(segs, cmap=cmap, norm=plt.Normalize(0, 1), lw=0.6)
    lc.set_array(np.asarray(cols))
    ax.add_collection(lc)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set(xlabel="x (mm, image frame)", ylabel="y (mm, image frame)")
    ax.set_title("bubble paths (projection on x-y), colour = cardiac phase", fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    q = np.asarray(flux["inflow_ml_s"])
    tt = np.arange(q.size) / q.size
    ax2.plot(np.append(tt, 1.0), np.append(q, q[0]), color="#555555", lw=1.2)
    ax2.scatter(tt, q, c=cmap(tt), s=18, zorder=3, edgecolors="white", linewidths=0.5)
    ax2.set(xlabel="cardiac phase (cycle = 0.603 s)", ylabel="aortic inflow (mL/s)")
    ax2.tick_params(labelsize=7)
    ax2.xaxis.label.set_size(8)
    ax2.yaxis.label.set_size(8)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    cax = fig.add_axes([0.66, 0.2, 0.3, 0.04])
    cb = fig.colorbar(lc, cax=cax, orientation="horizontal")
    cb.set_label("cardiac phase", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="100 bubbles in the interpolation check")
    ap.add_argument(
        "--bench", action="store_true",
        help="only the 1000 bubbles x 200 frames tracking run (fresh process: peak RSS)",
    )  # fmt: skip
    ap.add_argument("--memory", action="store_true", help="only the memory split (fresh process)")
    ap.add_argument("--out", type=Path, default=None, help="write the numbers as JSON here")
    ap.add_argument("--figure", type=Path, default=None, help="PNG of the bubble paths")
    a = ap.parse_args()
    if a.memory:
        res = memory_split(case_dir())
    elif a.bench:
        case = case_dir()
        res = {"rss_start_mb": peak_rss_mb(), **tracking(case, 1000, 200, 100.0)}
    else:
        res = run(a.quick, a.figure)
    text = json.dumps(res, indent=1, default=float)
    print(text)
    if a.out is not None:
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
