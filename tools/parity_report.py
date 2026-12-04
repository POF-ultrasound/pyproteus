"""Parity report (D-41): measured error vs tolerance of every MATLAB oracle comparison.

Usage (from the repository root, MATLAB + oracle available):

    PYTHONPATH=src python tools/parity_report.py --run            # full oracle run, then report
    python tools/parity_report.py --json parity.json              # report from an earlier run
    PYTHONPATH=src python tools/parity_report.py --run -- -k das  # extra pytest arguments

``--run`` runs ``pytest tests/oracle --parity-json <json>`` (``tests/parity.py`` records
each ``assert_allclose`` / ``assert_array_equal`` / ``assert_rel`` and every explicit
``parity.record``), then writes ``docs/parity-report.md``: a summary per pyproteus
module (comparison class, tests, worst measured/tolerance ratio, pass) and one row
per test function (parametrised cases merged: the worst case is shown).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

#: test file -> (pyproteus module(s), comparison class (CONTEXT.md / ROADMAP §4))
MODULES: dict[str, tuple[str, str]] = {
    "test_acoustic_grid": ("acoustic.grid", "float 1e-9 rel; sizes exact"),
    "test_acoustic_integration_points": ("acoustic.transducer_integration", "float 1e-9 rel"),
    "test_acoustic_signals": ("acoustic.signals", "float 1e-9 rel"),
    "test_acoustic_transducer": ("acoustic.transducer_integration", "float 1e-9 rel"),
    "test_config": ("config, medium/transducer/microbubble properties", "exact; signals 1e-7"),
    "test_das": ("reconstruction (DAS)", "float 1e-9; single images 1e-6 abs (D-18)"),
    "test_data": ("data", "exact"),
    "test_derived_settings": ("config.derived", "float 1e-9 rel"),
    "test_end_to_end_rf": ("acoustic (hybrid, homogeneous)", "end-to-end RF 1e-3 × max (D-24)"),
    "test_flow": ("flow (vessel, sampling)", "float / exact (same stream)"),
    "test_flow_data": ("flow (PROTEUS geometry data)", "exact"),
    "test_frames_setup": ("acoustic.setup, io.frames", "exact / float"),
    "test_full_pieces": ("acoustic.full, acoustic.simulation", "k-Wave 1e-5 rel"),
    "test_geometry_voxelise": ("geometry", "statistical ≥ 99.9 % equal"),
    "test_homogeneous": ("acoustic.homogeneous", "float 1e-9; single 1e-6"),
    "test_kwave_backend": ("backends.kwave", "k-Wave 1e-5 rel"),
    "test_kwave_signal": ("backends.kwave (filter_time_series)", "float 1e-9 rel"),
    "test_kwave_tracer": ("backends.kwave (tracer)", "k-Wave 1e-5 rel"),
    "test_main_pressure_field": ("acoustic.main (main_pressure_field)", "k-Wave 1e-5 rel"),
    "test_main_rf": ("acoustic.main (main_RF), jobs", "end-to-end RF 1e-3 × max (D-24)"),
    "test_mass_source": ("acoustic.mass_source", "bubble 1e-3·max + 3e-5 (D-22)"),
    "test_medium_define": ("medium.define", "float 1e-9 rel"),
    "test_medium_random": ("medium.random", "float 1e-9 rel"),
    "test_medium_voxelize": ("medium.voxelize", "exact / statistical"),
    "test_microbubble_distribution": ("microbubble.properties", "float 1e-9 rel"),
    "test_microbubble_model": ("microbubble", "bubble 1e-3·max + 3e-5 (D-22)"),
    "test_numerics_harness": ("tests.oracle.helpers", "exact (harness)"),
    "test_numerics_interp": ("numerics.interpolation", "float 1e-9 rel"),
    "test_numerics_random": ("numerics.random", "exact (same stream)"),
    "test_numerics_round_sort_index": ("numerics (round, sort, index)", "exact"),
    "test_numerics_signal": ("numerics (conv, hilbert, ifft)", "float 1e-9 rel"),
    "test_numerics_trig": ("numerics.trig", "float 1e-9 rel"),
    "test_ode23": ("numerics.ode23", "ODE 10·RelTol + AbsTol"),
    "test_ode45": ("numerics.ode45", "ODE 10·RelTol + AbsTol"),
    "test_pipeline": ("flow → acoustic.main (pipeline)", "end-to-end RF 1e-3 × max (D-24)"),
    "test_real_data": ("flow → acoustic.main (real data)", "end-to-end RF 1e-3 × max (D-24)"),
    "test_reference_export": ("io.reference", "exact"),
    "test_rf": ("acoustic.rf", "float 1e-9; single 1e-6"),
    "test_sensor": ("acoustic.sensor", "float 1e-9; masks exact"),
    "test_source": ("acoustic.source", "float 1e-9 rel"),
    "test_streamlines": ("flow.streamlines, flow.preprocess", "float / statistical"),
    "test_transducer_domain_delays": ("transducer.domain, transducer.delays", "float 1e-9 rel"),
    "test_transducer_geometry": ("transducer.geometry", "float 1e-9 rel"),
    "test_transmit_signals": ("transmit, transducer.impulse_response", "float; IR 1e-7 (D-17)"),
}


def _fmt(x: float | None) -> str:
    if x is None:
        return "—"
    if x == 0:
        return "0"
    if x == float("inf"):
        return "∞"
    return f"{x:.2g}"


def _tolerance(rec: dict[str, Any]) -> str:
    kind = rec.get("kind")
    if kind == "equal":
        return "exact"
    if kind == "allclose":
        rtol, atol = rec.get("rtol", 0.0), rec.get("atol", 0.0)
        parts = [f"rtol {_fmt(rtol)}"] if rtol else []
        if atol:
            parts.append(f"atol {_fmt(atol)}")
        return ", ".join(parts) or "exact"
    if kind == "rel":
        return f"{_fmt(rec['tolerance'])} × max"
    return _fmt(rec.get("tolerance")) + (f" {rec['unit']}" if rec.get("unit") else "")


def _measured(rec: dict[str, Any]) -> str:
    kind = rec.get("kind")
    if kind == "equal":
        return "equal" if not rec.get("unequal") else f"{rec['unequal']}/{rec['n']} differ"
    if kind == "allclose":
        return f"{_fmt(rec.get('max_abs'))} abs ({_fmt(rec.get('max_rel_to_max'))} × max)"
    return _fmt(rec.get("measured"))


def _worst(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Most demanding record: highest ratio; ties prefer non-exact, then custom checks."""
    if not records:
        return None
    rank = {"custom": 3, "rel": 2, "allclose": 1, "equal": 0}

    def key(r: dict[str, Any]) -> tuple[float, int]:
        ratio = r.get("ratio")
        return (float("inf") if ratio is None else ratio, rank.get(r.get("kind", ""), 0))

    return max(records, key=key)


def _func(nodeid: str) -> tuple[str, str]:
    path, _, name = nodeid.partition("::")
    return Path(path).stem, re.sub(r"\[.*\]$", "", name)


def build_report(doc: dict[str, Any]) -> str:
    tests = doc["tests"]
    meta = doc.get("meta", {})
    by_func: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for t in tests:
        by_func[_func(t["nodeid"])].append(t)

    rows, per_module = [], defaultdict(lambda: {"tests": 0, "cmp": 0, "worst": 0.0,
                                                "fail": 0, "skip": 0})  # fmt: skip
    for (file, func), cases in sorted(by_func.items()):
        records = [r for c in cases for r in c["records"]]
        w = _worst(records)
        outcomes = [c["outcome"] for c in cases]
        n_pass = outcomes.count("passed")
        n_fail = sum(o in ("failed", "error") for o in outcomes)
        n_skip = outcomes.count("skipped")
        module, cls = MODULES.get(file, (file.removeprefix("test_"), "—"))
        if w is not None and w.get("cls"):
            cls = w["cls"]
        if n_fail:
            status = f"❌ {n_fail} failed"
        elif n_pass == 0:
            status = "skipped"
        else:
            status = "✅" + (f" ({n_skip} skipped)" if n_skip else "")
        ratio = None if w is None else w.get("ratio")
        rows.append({
            "file": file, "func": func, "module": module, "cls": cls, "cases": len(cases),
            "cmp": len(records), "tol": "—" if w is None else _tolerance(w),
            "meas": "no recorded comparison" if w is None else _measured(w),
            "label": "" if w is None or not w.get("label") else w["label"],
            "ratio": ratio, "status": status,
        })  # fmt: skip
        m = per_module[(file, module, cls)]
        m["tests"] += len(cases)
        m["cmp"] += len(records)
        m["fail"] += n_fail
        m["skip"] += n_skip
        if ratio is not None and n_pass:
            m["worst"] = max(m["worst"], ratio)

    total = len(tests)
    n_failed = sum(t["outcome"] in ("failed", "error") for t in tests)
    n_skipped = sum(t["outcome"] == "skipped" for t in tests)
    n_cmp = sum(len(t["records"]) for t in tests)
    out = [
        "# Parity report: pyproteus vs MATLAB PROTEUS",
        "",
        "> Generated by `tools/parity_report.py` from a full oracle run; do not edit by hand.",
        "",
        f"- Oracle: PROTEUS `{meta.get('oracle_commit', '?')}` (MATLAB R2025a); run "
        f"{meta.get('date', '?')}, Python {meta.get('python', '?')}, {meta.get('platform', '?')}"
        + (f"; partial re-runs {', '.join(meta['reruns'])}." if meta.get("reruns") else "."),
        f"- {total} oracle test cases: {total - n_failed - n_skipped} passed, {n_failed} failed, "
        f"{n_skipped} skipped; {n_cmp} recorded comparisons.",
        "- Comparison classes: `docs/dev/CONTEXT.md` (ROADMAP §4, D-13, D-22, D-24, D-18).",
        "- *ratio* = measured / tolerance of the most demanding comparison of a test "
        "(≤ 1 passes); exact comparisons count unequal elements. Parametrised cases are merged "
        '(worst case shown). All run with `compat="matlab"` (D-41).',
        "",
        "## Summary per module",
        "",
        "| Module | Comparison class | Test cases | Comparisons | Worst ratio | Pass |",
        "|---|---|---|---|---|---|",
    ]
    for (file, module, cls), m in sorted(per_module.items(), key=lambda kv: kv[0][1]):
        status = f"❌ {m['fail']} failed" if m["fail"] else (
            "skipped" if m["skip"] == m["tests"] else "✅")  # fmt: skip
        out.append(f"| `{module}` ({file}) | {cls} | {m['tests']} | {m['cmp']} | "
                   f"{_fmt(m['worst'])} | {status} |")  # fmt: skip
    out += [
        "",
        "## Per test",
        "",
        "| Test | Module | Class | Cases | Tolerance | Measured | Ratio | Pass |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        meas = r["meas"] + (f" ({r['label']})" if r["label"] else "")
        out.append(
            f"| `{r['file']}::{r['func']}` | `{r['module']}` | {r['cls']} | {r['cases']} | "
            f"{r['tol']} | {meas} | {_fmt(r['ratio'])} | {r['status']} |"
        )
    skipped = [t for t in tests if t["outcome"] == "skipped" and t.get("reason")]
    if skipped:
        reasons: dict[str, int] = defaultdict(int)
        for t in skipped:
            reasons[t["reason"]] += 1
        out += ["", "## Skip reasons", ""]
        out += [f"- {n} × {reason}" for reason, n in sorted(reasons.items(), key=lambda x: -x[1])]
    return "\n".join(out) + "\n"


def run_oracle(json_path: Path, extra: list[str]) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, "-m", "pytest", "tests/oracle", "-p", "no:cacheprovider", "-q",
           f"--parity-json={json_path}", *extra]  # fmt: skip
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT, env=env)


def merge_runs(doc: dict, reruns: list[dict]) -> dict:
    """Tests of later runs replace those of ``doc`` with the same node id (a partial re-run)."""
    tests = {t["nodeid"]: t for t in doc["tests"]}
    for r in reruns:
        tests.update({t["nodeid"]: t for t in r["tests"]})
    meta = dict(doc["meta"])
    if reruns:
        meta["reruns"] = [r["meta"].get("date") for r in reruns]
        failed = any(t["outcome"] in ("failed", "error") for t in tests.values())
        meta["exitstatus"] = 1 if failed else 0
    return {"meta": meta, "tests": list(tests.values())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", action="store_true", help="run the oracle tests first")
    ap.add_argument("--json", type=Path, default=ROOT / "parity.json", help="records file")
    ap.add_argument(
        "--merge", type=Path, nargs="*", default=[],
        help="re-run records files: their tests replace those of --json (same node id)",
    )  # fmt: skip
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "parity-report.md")
    ap.add_argument("pytest_args", nargs="*", help="extra pytest arguments (after --)")
    args = ap.parse_args(argv)
    code = 0
    if args.run:
        code = run_oracle(args.json, args.pytest_args)
    reruns = [json.loads(p.read_text()) for p in args.merge]
    doc = merge_runs(json.loads(args.json.read_text()), reruns)
    args.out.write_text(build_report(doc), encoding="utf-8")
    print(f"wrote {args.out}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
