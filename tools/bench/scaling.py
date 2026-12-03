#!/usr/bin/env python
# ruff: noqa: E501
"""Scaling benchmark and estimate-vs-measured check of ``pyproteus run`` on one node.

Answers three questions on a fixed CPU (and optional GPU) budget:

1. k-Wave: how does the time per step scale with the thread count (CPU) and what is it on the GPU?
2. Workers: how do the stages of a run (shared stage = grid, medium, transmit k-Wave runs, serial;
   frame jobs = bubble stage, split over workers; merge) scale with ``--workers``?
3. Estimate: how far are ``pyproteus estimate`` (host RAM, GPU memory, k-Wave time, bubble time,
   total) from what the same run measures?

Every measured command is pinned with ``taskset`` to the CPU list given, so other users of a shared
node do not change the CPU count pyproteus sees. Peak host RAM (sum over the process tree, Linux
``/proc``) and peak GPU memory (``nvidia-smi``, device ``--device``) are sampled every 0.5 s.

    python tools/bench/scaling.py --out bench_out --synthetic --frames 48 --bubbles 40 \\
        --cpus 0-15 [--device 1] [--stages kwave,workers,estimate] \\
        [--threads-list 1,2,4,8,16] [--workers-list 1,2,4,8]
    python tools/bench/scaling.py --out bench_out --settings S.toml --ground-truth GT.h5 --cpus 0-15

Output: ``<out>/report.json`` (all numbers) and ``<out>/report.md`` (tables). Frames of the workers
stage are run ``--no-resume`` into fresh folders; results of every worker count are compared with the
1-worker run (limit 1e-5 x max, the k-Wave repeatability class).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEED = 7
TOL_SAME = 1e-5


# ------------------------------------------------------------------------------ helpers


def parse_cpus(spec: str) -> list[int]:
    """``"0-15"`` or ``"0,2,4-7"`` -> sorted CPU ids."""
    out: set[int] = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return sorted(out)


def cpu_arg(cpus: list[int]) -> str:
    return ",".join(map(str, cpus))


def _children(pid: int) -> list[int]:
    try:
        out = subprocess.run(
            ["pgrep", "-P", str(pid)], capture_output=True, text=True, check=False
        ).stdout
    except OSError:
        return []
    return [int(x) for x in out.split()]


def _tree_rss(pid: int) -> int:
    """Resident bytes of ``pid`` and all its descendants (Linux; 0 elsewhere)."""
    total, stack = 0, [pid]
    while stack:
        p = stack.pop()
        try:
            for line in Path(f"/proc/{p}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) * 1024
                    break
        except OSError:
            continue
        stack.extend(_children(p))
    return total


def _gpu_used(device: int) -> int | None:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                f"--id={device}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        ).stdout.strip()
        return int(float(out)) * 1024 * 1024
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def measure(cmd: list[str], cpus: list[int], log: Path, device: int | None, env=None) -> dict:
    """Run ``cmd`` pinned to ``cpus``; wall time, peak RSS and peak GPU memory (above idle)."""
    full = ["taskset", "-c", cpu_arg(cpus), *cmd] if shutil.which("taskset") else cmd
    state = machine_state(cpus, device)
    if state["busy"]:
        print(
            f"  WARNING: machine busy before start (CPU {100 * (state['cpu_busy'] or 0):.0f} %, "
            f"GPU util {state.get('gpu_util')}): timings include other users' load",
            flush=True,
        )
    base_gpu = _gpu_used(device) if device is not None else None
    peak = {"rss": 0, "gpu": base_gpu or 0}
    stop = threading.Event()

    def sample():
        while not stop.wait(0.5):
            peak["rss"] = max(peak["rss"], _tree_rss(proc.pid))
            if device is not None:
                g = _gpu_used(device)
                if g is not None:
                    peak["gpu"] = max(peak["gpu"], g)

    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with log.open("w") as fh:
        proc = subprocess.Popen(
            full, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}
        )
        th = threading.Thread(target=sample, daemon=True)
        th.start()
        rc = proc.wait()
    stop.set()
    th.join()
    return {
        "rc": rc,
        "wall_s": time.perf_counter() - t0,
        "peak_rss_bytes": peak["rss"],
        "peak_gpu_bytes": max(0, peak["gpu"] - (base_gpu or 0)) if device is not None else None,
        "log": str(log),
        "state_before": state,
    }


def _cpu_times() -> dict[int, tuple[int, int]]:
    """Per-CPU (busy, total) jiffies from /proc/stat (Linux; empty elsewhere)."""
    out = {}
    try:
        for line in Path("/proc/stat").read_text().splitlines():
            f = line.split()
            if f[0].startswith("cpu") and f[0] != "cpu":
                v = list(map(int, f[1:9]))
                out[int(f[0][3:])] = (sum(v) - v[3] - v[4], sum(v))  # minus idle, iowait
    except (OSError, ValueError):
        pass
    return out


def machine_state(cpus: list[int], device: int | None, seconds: float = 2.0) -> dict:
    """How busy the pinned CPUs and the GPU are right now (other users' load, not ours)."""
    a = _cpu_times()
    time.sleep(seconds)
    b = _cpu_times()
    busy = [(b[c][0] - a[c][0]) / max(b[c][1] - a[c][1], 1) for c in cpus if c in a and c in b]
    st: dict = {
        "cpu_busy": sum(busy) / len(busy) if busy else None,
        "load1": os.getloadavg()[0],
    }
    if device is not None:
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={device}",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            ).stdout.split(",")
            st["gpu_util"], st["gpu_mem_mb"] = float(out[0]), float(out[1])
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            pass
    st["busy"] = bool((st["cpu_busy"] or 0) > 0.15 or (st.get("gpu_util") or 0) > 10)
    return st


def pyproteus(*args) -> list[str]:
    return [sys.executable, "-m", "pyproteus", *map(str, args)]


def child_env() -> dict[str, str]:
    return {
        "PYTHONPATH": os.pathsep.join(
            filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])
        )
    }


# ------------------------------------------------------------------------------ the case


def synthetic_case(work: Path, frames: int, bubbles: int, gpu: bool) -> tuple[Path, Path]:
    """The smoke-test case (tools/validate_install.py) with ``frames`` frames and ``bubbles`` bubbles."""
    import tools.validate_install as vi

    vi.N_FRAMES, vi.N_BUBBLES = frames, bubbles
    work.mkdir(parents=True, exist_ok=True)
    toml, vtu = vi.write_case(work)
    gt = work / "ground_truth.h5"
    r = subprocess.run(
        pyproteus("streamlines", toml, "--flow", vtu, "--out", gt, "--seed", vi.SEED_FLOW),
        env={**os.environ, **child_env()},
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode:
        raise SystemExit(f"streamlines failed:\n{r.stdout}\n{r.stderr}")
    return (work / "case_gpu.toml" if gpu else toml), gt


# ------------------------------------------------------------------------------ stages


def stage_estimate(args, settings: Path, gt: Path, cpus: list[int], out: Path) -> dict:
    """``estimate`` (memory + calibration), pinned, as one JSON line from a child process."""
    code = (
        "import json,sys;from pyproteus.config import load_settings_toml as load_settings;"
        "from pyproteus import estimate as E;"
        "s=load_settings(sys.argv[1]);"
        f"e=E.estimate(s,ground_truth=sys.argv[2],num_threads={len(cpus)});"
        "t=e.time;print('JSON'+json.dumps({'cpu_bytes':e.cpu_bytes,'gpu_bytes':e.gpu_bytes,"
        "'disk_bytes':e.disk_bytes,'kwave_s':t.kwave_seconds,'kwave_s_per_step':t.kwave_seconds_per_step,"
        "'bubble_s':t.bubble_seconds,'total_s':t.total_seconds,'calibration_s':t.calibration_seconds,"
        "'quantities':{k:v for k,v in e.quantities.items() if isinstance(v,(int,float,str,bool))}}))"
    )
    m = measure(
        [sys.executable, "-c", code, str(settings), str(gt)],
        cpus,
        out / "estimate.log",
        args.device,
        child_env(),
    )
    line = [x for x in Path(m["log"]).read_text().splitlines() if x.startswith("JSON")]
    est = json.loads(line[-1][4:]) if line else {}
    return {"measure": m, "estimate": est}


def stage_kwave(args, settings: Path, gt: Path, cpus: list[int], out: Path) -> list[dict]:
    """k-Wave seconds per step vs thread count (same calibration code as ``estimate``)."""
    code = (
        "import json,sys;from pyproteus.config import load_settings_toml as load_settings;"
        "from pyproteus import estimate as E;"
        "s=load_settings(sys.argv[1]);q=E.estimate_memory(s,ground_truth=sys.argv[2]).quantities;"
        "import os;n0,n1,rep=int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]);"
        "ts=[];l0=os.getloadavg()[0]\n"
        "for _ in range(rep): ts.append(E._kwave_step_time(s,q,(n0,n1),lambda m:None,None,int(sys.argv[3])))\n"
        "print('JSON'+json.dumps({'samples':ts,'load_before':l0,'load_after':os.getloadavg()[0]}))"
    )
    rows = []
    for t in args.threads_list:
        if t > len(cpus):
            continue
        m = measure(
            [
                sys.executable,
                "-c",
                code,
                str(settings),
                str(gt),
                str(t),
                str(args.kwave_steps[0]),
                str(args.kwave_steps[1]),
                str(args.repeats),
            ],
            cpus[:t],
            out / f"kwave_t{t}.log",
            args.device,
            child_env(),
        )
        line = [x for x in Path(m["log"]).read_text().splitlines() if x.startswith("JSON")]
        res = json.loads(line[-1][4:]) if line else {}
        if not line:
            tail = Path(m["log"]).read_text().strip().splitlines()[-8:]
            print(
                f"  k-Wave {t} thread(s): FAILED, last log lines:\n    " + "\n    ".join(tail),
                flush=True,
            )
        smp = sorted(res.get("samples", []))
        res["s_per_step"] = smp[len(smp) // 2] if smp else float("nan")  # median
        res["min"], res["max"] = (smp[0], smp[-1]) if smp else (float("nan"),) * 2
        rows.append({"threads": t, **res, **m})
        print(
            f"  k-Wave {t:>2} thread(s): median {rows[-1]['s_per_step']:.4f} s/step "
            f"(min {rows[-1]['min']:.4f}, max {rows[-1]['max']:.4f}; load {rows[-1].get('load_before', float('nan')):.1f})",
            flush=True,
        )
    return rows


def stage_workers(args, settings: Path, gt: Path, cpus: list[int], out: Path) -> list[dict]:
    """Whole runs with 1..N workers on the full CPU budget (and the device, if any)."""
    from tools.validate_install import rel_diff, rf_arrays

    rows, ref = [], None
    for w in args.workers_list:
        d = out / f"run_w{w}"
        shutil.rmtree(d, ignore_errors=True)
        extra = ["--devices", ",".join([str(args.device)] * w)] if args.device is not None else []
        m = measure(
            pyproteus(
                "run",
                settings,
                "--ground-truth",
                gt,
                "--out",
                d,
                "--workers",
                w,
                "--seed",
                SEED,
                "--no-resume",
                *extra,
            ),
            cpus,
            out / f"run_w{w}.log",
            args.device,
            child_env(),
        )
        row: dict = {"workers": w, **m}
        if m["rc"] != 0:
            tail = Path(m["log"]).read_text().strip().splitlines()[-8:]
            print(
                f"  workers={w}: FAILED (exit {m['rc']}), last log lines:\n    "
                + "\n    ".join(tail),
                flush=True,
            )
        if m["rc"] == 0:
            tj = json.loads((d / "timing.json").read_text())["runs"][-1]
            row.update(
                {k: tj.get(k) for k in ("shared_s", "jobs_s", "merge_s", "total_s", "threads")}
            )
            rf = rf_arrays(d / "rf.h5")
            if ref is None:
                ref = rf
            row["rf_vs_w1"] = rel_diff(rf, ref)
        rows.append(row)
        print(
            f"  workers={w}: total {row.get('total_s', float('nan')):.1f} s "
            f"(shared {row.get('shared_s', float('nan')):.1f}, jobs {row.get('jobs_s', float('nan')):.1f}, "
            f"merge {row.get('merge_s', float('nan')):.1f}); peak RSS {m['peak_rss_bytes'] / 1e9:.2f} GB",
            flush=True,
        )
    return rows


# ------------------------------------------------------------------------------ report


def _gb(x) -> str:
    return "n/a" if not x else f"{x / 1e9:.2f} GB"


def report_md(rep: dict) -> str:
    L = [
        f"# Scaling benchmark\n\nCPUs `{rep['cpus']}`, device {rep['device']}, case {rep['case']}\n"
    ]
    if rep.get("kwave"):
        L += [
            "## k-Wave time per step vs threads\n",
            "| threads | median s/step | min | max | load | speedup | efficiency |",
            "|---|---|---|---|---|---|---|",
        ]
        base = rep["kwave"][0]
        for r in rep["kwave"]:
            sp = (
                base["s_per_step"] * base["threads"] / r["s_per_step"]
                if r.get("s_per_step")
                else float("nan")
            )
            L.append(
                f"| {r['threads']} | {r.get('s_per_step', float('nan')):.4f} | {r.get('min', float('nan')):.4f} "
                f"| {r.get('max', float('nan')):.4f} | {r.get('load_before', float('nan')):.1f} | {sp:.2f} "
                f"| {sp / r['threads'] * base['threads']:.2f} |"
            )
    if rep.get("workers"):
        L += [
            "\n## Run stages vs workers (fixed CPU budget)\n",
            "| workers | threads each | shared s | jobs s | merge s | total s | speedup (jobs) | speedup (total) | peak RSS | peak GPU | RF vs 1 worker |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        b = rep["workers"][0]
        for r in rep["workers"]:
            sj = (b.get("jobs_s") or 0) / r["jobs_s"] if r.get("jobs_s") else float("nan")
            st = (b.get("total_s") or 0) / r["total_s"] if r.get("total_s") else float("nan")
            L.append(
                f"| {r['workers']} | {r.get('threads')} | {r.get('shared_s', float('nan')):.1f} | {r.get('jobs_s', float('nan')):.1f} "
                f"| {r.get('merge_s', float('nan')):.1f} | {r.get('total_s', float('nan')):.1f} | {sj:.2f} | {st:.2f} "
                f"| {_gb(r['peak_rss_bytes'])} | {_gb(r['peak_gpu_bytes'])} | {r.get('rf_vs_w1', float('nan')):.1e} |"
            )
    if rep.get("estimate") and rep.get("workers"):
        e = rep["estimate"]["estimate"]
        r1 = rep["workers"][0]
        L += [
            "\n## Estimate vs measured (1 worker)\n",
            "| quantity | estimate | measured | measured / estimate |",
            "|---|---|---|---|",
        ]
        pairs = [
            ("host RAM per worker", e.get("cpu_bytes"), r1["peak_rss_bytes"], _gb),
            ("GPU memory per worker", e.get("gpu_bytes"), r1["peak_gpu_bytes"], _gb),
            (
                "k-Wave stage = shared stage [s]",
                e.get("kwave_s"),
                r1.get("shared_s"),
                lambda x: f"{x:.1f}",
            ),
            (
                "bubble stage = frame jobs [s]",
                e.get("bubble_s"),
                r1.get("jobs_s"),
                lambda x: f"{x:.1f}",
            ),
            ("total [s]", e.get("total_s"), r1.get("total_s"), lambda x: f"{x:.1f}"),
        ]
        for name, est, meas, fmt in pairs:
            ratio = f"{meas / est:.2f}" if est and meas else "n/a"
            L.append(
                f"| {name} | {fmt(est) if est else 'n/a'} | {fmt(meas) if meas else 'n/a'} | {ratio} |"
            )
        L.append(f"\nCalibration itself took {e.get('calibration_s', float('nan')):.1f} s.")
        L.append(
            "The shared stage also includes grid/medium setup, so measured > estimate there is expected; large ratios are findings."
        )
    busy = [
        f"{stage} {r.get('workers') or r.get('threads')}"
        for stage in ("kwave", "workers")
        for r in rep.get(stage, [])
        if isinstance(r, dict) and r.get("state_before", {}).get("busy")
    ]
    if busy:
        L.append(
            "\n**Warning:** the machine was busy (other users' CPU or GPU load) before: "
            + ", ".join(busy)
            + ". Those rows include that load; rerun on an idle node before drawing conclusions."
        )
    else:
        measured = any(
            r.get("state_before", {}).get("cpu_busy") is not None
            for stage in ("kwave", "workers")
            for r in rep.get(stage, [])
            if isinstance(r, dict)
        )
        L.append(
            "\nThe pinned CPUs and the GPU were idle before every measured run."
            if measured
            else "\nMachine load could not be measured on this OS (needs Linux /proc)."
        )
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cpus", default="0-15", help="CPU ids to pin to, e.g. 0-15 (default)")
    ap.add_argument(
        "--device",
        type=int,
        default=None,
        help="GPU index (uses a 3DG settings file); default: CPU",
    )
    ap.add_argument("--settings", type=Path)
    ap.add_argument("--ground-truth", type=Path)
    ap.add_argument(
        "--synthetic", action="store_true", help="smoke-test pipe case (needs the flow extra)"
    )
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--bubbles", type=int, default=40)
    ap.add_argument("--stages", default="estimate,kwave,workers")
    ap.add_argument("--threads-list", default="1,2,4,8,16")
    ap.add_argument("--kwave-steps", default="20,100", help="steps of the two timing runs (slope)")
    ap.add_argument(
        "--repeats", type=int, default=3, help="k-Wave slope measurements per thread count"
    )
    ap.add_argument("--workers-list", default="1,2,4,8")
    args = ap.parse_args()
    args.threads_list = [int(x) for x in args.threads_list.split(",")]
    args.kwave_steps = [int(x) for x in args.kwave_steps.split(",")]
    args.workers_list = [int(x) for x in args.workers_list.split(",")]
    cpus = parse_cpus(args.cpus)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        settings, gt = synthetic_case(
            out / "case", args.frames, args.bubbles, args.device is not None
        )
        case = f"synthetic pipe, {args.frames} frames, {args.bubbles} bubbles"
    elif args.settings and args.ground_truth:
        settings, gt, case = (
            args.settings.resolve(),
            args.ground_truth.resolve(),
            str(args.settings),
        )
    else:
        ap.error("give --synthetic or --settings and --ground-truth")

    rep: dict = {"cpus": args.cpus, "device": args.device, "case": case, "n_cpus": len(cpus)}
    stages = args.stages.split(",")
    for name, fn in (
        ("estimate", stage_estimate),
        ("kwave", stage_kwave),
        ("workers", stage_workers),
    ):
        if name in stages:
            print(f"[{name}]", flush=True)
            rep[name] = fn(args, settings, gt, cpus, out)
            (out / "report.json").write_text(json.dumps(rep, indent=1))
    (out / "report.md").write_text(report_md(rep))
    print((out / "report.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
