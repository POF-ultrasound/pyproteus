#!/usr/bin/env python
"""RAM peak and time of the shared stage and of frame jobs, as ``pyproteus run`` does them.

Two phases, each in its own process (``ru_maxrss`` is the process peak):

    python tools/perf/memory_benchmark.py prepare SETTINGS.toml GT.h5 OUT [--solver 3DC]
        [--kwave-cache DIR]
    python tools/perf/memory_benchmark.py frames OUT --frames 1,2 [--threads N]
    python tools/perf/memory_benchmark.py compare OUT_A OUT_B

``prepare`` runs ``prepare_rf_run`` for every frame of the settings (grid, medium, the first k-Wave
run over the bubbles of all frames) and pickles it like ``jobs.run`` (``OUT/cache/context.pkl``).
``frames`` loads that pickle in a fresh process (as a worker does) and simulates the frames given,
saving their RF to ``OUT/rf_<frame>.npy``. ``compare`` checks two outputs bit for bit.

``--kwave-cache DIR`` keeps each k-Wave output file under the SHA-256 of its input file and replays
it on the next run with the same input, so the code before and after a change can be measured
without repeating hours of k-Wave (the k-Wave time of the first run is reported).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import pickle
import resource
import shutil
import ssl  # noqa: F401  (B-1)
import sys
import time
import xml.parsers.expat  # noqa: F401
from pathlib import Path

import numpy as np


def _rss_peak(who: int = resource.RUSAGE_SELF) -> int:
    """Peak resident set size in bytes (macOS reports bytes, Linux KiB)."""
    r = resource.getrusage(who).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


def _sha(path: str) -> str:
    """SHA-256 of the datasets of an HDF5 file (names, dtypes, shapes, values; attributes such as
    creation dates left out, so the same k-Wave input written twice has the same key)."""
    import h5py

    h = hashlib.sha256()
    with h5py.File(path, "r") as f:
        names: list[str] = []
        f.visit(lambda n: names.append(n) if isinstance(f[n], h5py.Dataset) else None)
        for n in sorted(names):
            d = f[n]
            h.update(f"{n}|{d.dtype}|{d.shape}".encode())
            h.update(np.ascontiguousarray(d[()]).tobytes())
    return h.hexdigest()


def _patch_kwave(cache: Path | None, stats: dict) -> None:
    """Time the k-Wave binary; replay cached outputs keyed by the input file's hash."""
    import subprocess

    import pyproteus.backends.kwave as kw

    real = subprocess.run

    def run(cmd, *a, **k):
        if not (isinstance(cmd, list) and "-i" in cmd and "-o" in cmd):
            return real(cmd, *a, **k)
        inp, out = cmd[cmd.index("-i") + 1], cmd[cmd.index("-o") + 1]
        key = _sha(inp) if cache is not None else None
        hit = cache / f"{key}.h5" if key else None
        if hit is not None and hit.is_file():
            shutil.copyfile(hit, out)
            stats["kwave_replayed"] = stats.get("kwave_replayed", 0) + 1
            return subprocess.CompletedProcess(cmd, 0, "", "")
        t0 = time.perf_counter()
        r = real(cmd, *a, **k)
        stats["kwave_s"] = stats.get("kwave_s", 0.0) + time.perf_counter() - t0
        if r.returncode == 0 and hit is not None:
            cache.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(out, hit)
        return r

    kw.subprocess.run = run  # the backend calls subprocess.run through its module


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.is_dir() else 0


def cmd_prepare(a: argparse.Namespace) -> None:
    from pyproteus.acoustic.main import prepare_rf_run
    from pyproteus.acoustic.setup import setup_run
    from pyproteus.config import update_derived_settings
    from pyproteus.config.toml_io import load_settings_toml

    out = Path(a.out).resolve()
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    stats: dict = {"phase": "prepare"}
    _patch_kwave(Path(a.kwave_cache).resolve() if a.kwave_cache else None, stats)
    s = load_settings_toml(a.settings)
    s = update_derived_settings(s) or s
    if a.solver:
        s.SimulationParameters.Solver = a.solver
    t0 = time.perf_counter()
    setup = setup_run(s, Path(a.ground_truth).resolve(), cache)
    frames = list(setup.frames())
    kw = {"verbose": False, "use_medium_cache": False}
    if "recording_dir" in inspect.signature(prepare_rf_run).parameters:
        kw["recording_dir"] = cache / "recording"
    run = prepare_rf_run(setup, frames, **kw)
    stats["prepare_s"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    with open(cache / "context.pkl", "wb") as f:
        pickle.dump({"key": "bench", "run": run}, f, protocol=pickle.HIGHEST_PROTOCOL)
    stats["pickle_s"] = time.perf_counter() - t1
    stats.update(
        frames=len(frames),
        rss_peak=_rss_peak(),
        kwave_rss_peak=_rss_peak(resource.RUSAGE_CHILDREN),
        context_bytes=_size(cache / "context.pkl"),
        recording_bytes=_size(cache / "recording"),
        sensor_voxels=int(np.count_nonzero(run.sensor.mask)),
        nt_kwave=int(run.kgrid.Nt),
    )
    (out / "prepare.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def cmd_frames(a: argparse.Namespace) -> None:
    if a.threads:
        from pyproteus.jobs.executor import limit_threads

        limit_threads(a.threads)
    from pyproteus.acoustic.main import simulate_frame

    out = Path(a.out).resolve()
    t0 = time.perf_counter()
    with open(out / "cache" / "context.pkl", "rb") as f:
        run = pickle.load(f)["run"]
    stats: dict = {"phase": "frames", "threads": a.threads}
    stats["load_s"] = time.perf_counter() - t0
    stats["rss_after_load"] = _rss_peak()
    if a.threads:
        run.num_threads = a.threads
    times = {}
    for frame in [int(x) for x in a.frames.split(",")]:
        t = time.perf_counter()
        rf, _ = simulate_frame(run, frame)
        times[frame] = time.perf_counter() - t
        np.save(out / f"rf_{frame}.npy", np.stack(rf))
    stats.update(frame_s=times, rss_peak=_rss_peak())
    tag = f"frames_t{a.threads or 0}.json"
    (out / tag).write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def cmd_compare(a: argparse.Namespace) -> None:
    A, B = Path(a.a), Path(a.b)
    worst = 0.0
    for fa in sorted(A.glob("rf_*.npy")):
        x, y = np.load(fa), np.load(B / fa.name)
        same = x.shape == y.shape and np.array_equal(x, y)
        d = (
            float(np.max(np.abs(x - y)) / max(np.max(np.abs(x)), 1e-300))
            if x.shape == y.shape
            else 1
        )
        worst = max(worst, d)
        print(f"{fa.name}: {'bit-equal' if same else f'max diff {d:.3g} x max'}")
    print(f"worst {worst:.3g}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("settings")
    pp.add_argument("ground_truth")
    pp.add_argument("out")
    pp.add_argument("--solver")
    pp.add_argument("--kwave-cache")
    pf = sub.add_parser("frames")
    pf.add_argument("out")
    pf.add_argument("--frames", default="1")
    pf.add_argument("--threads", type=int)
    pc = sub.add_parser("compare")
    pc.add_argument("a")
    pc.add_argument("b")
    a = p.parse_args()
    {"prepare": cmd_prepare, "frames": cmd_frames, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
