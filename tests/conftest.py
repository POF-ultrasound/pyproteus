"""Shared pytest configuration."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

# Hypothesis profiles: "dev" (default) is quick; "ci" explores more; "oracle"
# keeps example counts low because each example batch costs an engine call.
settings.register_profile("dev", max_examples=100, deadline=None)
settings.register_profile("ci", max_examples=300, deadline=None, derandomize=True)
settings.register_profile(
    "oracle",
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))


def pytest_report_header(config) -> list[str]:
    from tests.oracle.conftest import DEFAULT_COMMIT, oracle_path

    path = oracle_path()
    if not path.is_dir():
        return [f"oracle: not found at {path} (oracle tests will skip)"]
    try:
        commit = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short=12", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    expected = os.environ.get("PYPROTEUS_ORACLE_COMMIT", DEFAULT_COMMIT)
    return [f"oracle: {Path(path)} @ {commit} (expected {expected})"]


# ------------------------------------------------- parity report (D-41, tests/parity.py)

_PARITY_ENTRIES: list[dict] = []


def pytest_addoption(parser) -> None:
    parser.addoption(
        "--parity-json",
        default=None,
        help="Write the measured error vs tolerance of every oracle comparison to this JSON "
        "file (tools/parity_report.py turns it into docs/parity-report.md).",
    )


@pytest.fixture(autouse=True)
def _parity_capture(request, monkeypatch):
    """Record the comparisons of oracle tests (only with ``--parity-json``)."""
    if request.config.getoption("--parity-json") is None or not request.node.get_closest_marker(
        "oracle"
    ):
        yield
        return
    from tests import parity

    parity.wrap_numpy(monkeypatch)
    parity.start(request.node.nodeid)
    try:
        yield
    finally:
        entry = parity.stop()
        if entry is not None:
            request.node._parity_entry = entry


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if item.config.getoption("--parity-json") is None or not item.get_closest_marker("oracle"):
        return
    if rep.when == "setup" and rep.skipped:
        _PARITY_ENTRIES.append(
            {"nodeid": item.nodeid, "outcome": "skipped", "records": [],
             "reason": str(rep.longrepr[-1]) if isinstance(rep.longrepr, tuple) else ""}
        )  # fmt: skip
    elif rep.when == "setup" and rep.failed:  # e.g. the engine did not start: not silent
        _PARITY_ENTRIES.append({"nodeid": item.nodeid, "outcome": "error", "records": []})
    elif rep.when == "call":
        item._parity_outcome = "skipped" if rep.skipped else rep.outcome
        item._parity_duration = rep.duration
    elif rep.when == "teardown" and hasattr(item, "_parity_outcome"):
        entry = getattr(item, "_parity_entry", None) or {"records": []}
        _PARITY_ENTRIES.append(
            {"nodeid": item.nodeid, "outcome": item._parity_outcome,
             "duration": float(f"{item._parity_duration:.3f}"), "records": entry["records"]}
        )  # fmt: skip


def pytest_sessionfinish(session, exitstatus) -> None:
    path = session.config.getoption("--parity-json")
    if path is None:
        return
    import datetime
    import platform

    from tests import parity
    from tests.oracle.conftest import DEFAULT_COMMIT, oracle_path

    meta = {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "oracle": str(oracle_path()),
        "oracle_commit": os.environ.get("PYPROTEUS_ORACLE_COMMIT", DEFAULT_COMMIT),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "exitstatus": int(exitstatus),
    }
    parity.write(path, _PARITY_ENTRIES, meta)
