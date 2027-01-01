"""Live progress of a run: k-Wave's output, ``progress.json``, terminal display (D-48)."""

from __future__ import annotations

import datetime as dt
import io
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from pyproteus import progress
from pyproteus.backends import kwave as kw
from pyproteus.cli import live
from pyproteus.jobs import progress as jp
from pyproteus.jobs import read_progress

# What k-Wave 1.4.1 prints into a pipe (captured from the OpenMP binary; spaces shortened).
TABLE = """\
│ Reading simulation configuration:                        Done │
│ Number of CPU threads:                                      4 │
│ Elapsed time:                                           0.61s │
├──────────┬────────────────┬──────────────┬────────────────────┤
│ Progress │  Elapsed time  │  Time to go  │  Est. finish time  │
├──────────┼────────────────┼──────────────┼────────────────────┤
│     5%   │        0.992s  │     18.328s  │  01/01/27 13:11:47 │
│    50%   │        8.847s  │      8.800s  │  01/01/27 13:11:45 │
│    95%   │       16.591s  │      0.849s  │  01/01/27 13:11:45 │
│ Elapsed time:                                          17.42s │
"""


@pytest.fixture
def events():
    seen: list[dict] = []
    with progress.listen(seen.append):
        yield seen


def _fake(tmp_path, body: str) -> list[str]:
    script = tmp_path / "fake_kwave.py"
    script.write_text("import sys, time\n" + body, encoding="utf-8")
    return [sys.executable, str(script)]


def _print_table(extra: str = "") -> str:
    return f"sys.stdout.buffer.write({TABLE!r}.encode()); sys.stdout.flush()\n{extra}"


# --------------------------------------------------------------------- k-Wave output


def test_kwave_rows_become_updates(tmp_path, events) -> None:
    r = kw._run_binary(_fake(tmp_path, _print_table()), dict(os.environ))
    assert r.returncode == 0
    assert [e["percent"] for e in events] == [0, 5, 50, 95, 100]
    assert [e["step_left_s"] for e in events[1:4]] == [18.328, 8.8, 0.849]
    assert r.args[-2:] == ["-r", "1"]


def test_updates_arrive_while_the_binary_runs(tmp_path) -> None:
    """The point of it all: a row is passed on at once, not when the binary ends."""
    go = tmp_path / "go"
    body = _print_table(
        f"import os\nt = time.time()\n"
        f"while not os.path.exists({str(go)!r}):\n"
        "    time.sleep(0.02)\n"
        "    if time.time() - t > 60: sys.exit(3)\n"
    )

    def on_update(fields):
        if fields["percent"] == 95:
            go.write_text("")  # the binary only ends after its last row was seen

    with progress.listen(on_update):
        assert kw._run_binary(_fake(tmp_path, body), dict(os.environ)).returncode == 0


def test_failure_keeps_the_whole_output(tmp_path, events) -> None:
    """Both streams are drained (more than a pipe holds) and returned for the error message."""
    body = _print_table("sys.stderr.write('x' * 300_000 + ' Not enough memory'); sys.exit(7)\n")
    r = kw._run_binary(_fake(tmp_path, body), dict(os.environ))
    assert r.returncode == 7 and len(r.stderr) > 300_000 and "17.42s" in r.stdout
    assert kw._out_of_memory_hint(r.stderr, "cpu", None)
    assert events[-1]["percent"] == 95  # no 100 % for a failed run


def test_interrupt_stops_the_binary(tmp_path) -> None:
    def interrupt(fields):
        if fields["percent"] == 50:
            raise KeyboardInterrupt

    t0 = time.monotonic()
    with progress.listen(interrupt), pytest.raises(KeyboardInterrupt):
        kw._run_binary(_fake(tmp_path, _print_table("time.sleep(60)\n")), dict(os.environ))
    assert time.monotonic() - t0 < 30


def test_nobody_listening_runs_as_before(monkeypatch) -> None:
    calls = []

    def fake_run(cmd, **k):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(kw.subprocess, "run", fake_run)
    kw._run_binary(["k-wave", "-i", "x"], {})
    assert calls == [["k-wave", "-i", "x"]]


def test_counted_steps_hide_the_inner_runs(events) -> None:
    with progress.counted("self-sense", 4) as tick:
        assert not progress.listening()
        progress.update(percent=12.0)  # an inner k-Wave run
        threads = [threading.Thread(target=tick) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert progress.listening()
    assert [e["percent"] for e in events] == [0, 25, 50, 75, 100]
    with pytest.raises(RuntimeError), progress.counted("again", 1):
        raise RuntimeError
    assert progress.listening()


def test_two_threads_do_not_mix() -> None:
    """Two runs in one process: each listener gets its own updates, none is left behind."""
    seen: dict[str, list] = {"a": [], "b": []}
    a_in, b_in, a_out = (threading.Event() for _ in range(3))

    def a() -> None:
        with progress.listen(seen["a"].append):
            a_in.set()
            b_in.wait(20)
            progress.update(frames_done=1)
        a_out.set()

    def b() -> None:
        a_in.wait(20)
        with progress.listen(seen["b"].append):
            b_in.set()
            a_out.wait(20)
            progress.update(frames_done=2)

    threads = [threading.Thread(target=f) for f in (a, b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen == {"a": [{"frames_done": 1}], "b": [{"frames_done": 2}]}
    assert not progress.listening()


# --------------------------------------------------------------------- progress.json


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(jp, "TICK_S", 0.01)


def _wait(run_dir, condition):
    t0 = time.monotonic()
    while time.monotonic() - t0 < 20:
        state = read_progress(run_dir)
        if state and condition(state):
            return state
        time.sleep(0.01)
    raise AssertionError(f"never reached: {read_progress(run_dir)}")


def test_file_follows_the_run(tmp_path, fast) -> None:
    seen = []
    with jp.ProgressFile(
        tmp_path / "progress.json", mode="rf", total=5, done=1, callback=seen.append
    ) as live_file:
        live_file.stage("shared")
        progress.update(step="transmit pulse 1 of 1")
        progress.update(percent=40.0, step_left_s=3.0)
        s = _wait(tmp_path, lambda s: s["workers"][0]["percent"] == 40)
        assert (s["state"], s["stage"], s["pid"]) == ("running", "shared", os.getpid())
        assert s["workers"][0]["step"] == "transmit pulse 1 of 1"
        assert s["frames"] == {"total": 5, "done": 1, "left_s": None}
        live_file.stage("frames")
        progress.update(frames_done=0, frame=2, step="bubbles")
        s = _wait(tmp_path, lambda s: s["workers"][0]["frame"] == 2)
        assert s["workers"][0]["percent"] is None  # a new step starts without a percentage
        progress.update(frames_done=2, frame=4)
        s = _wait(tmp_path, lambda s: s["frames"]["done"] == 3)
        assert s["frames"]["left_s"] is not None
        progress.update(frames_done=4)
        live_file.stage("merge")  # takes the last count along
        assert read_progress(tmp_path)["frames"]["done"] == 5
    s = read_progress(tmp_path)
    assert (s["state"], s["stage"], s["workers"], s["error"]) == ("finished", None, [], None)
    assert seen[-1]["state"] == "finished" and not progress.listening()
    assert not list(tmp_path.glob("*.partial"))


def test_workers_are_added_up(tmp_path, fast) -> None:
    (tmp_path / "cache").mkdir()
    stale = jp.worker_progress(tmp_path, 0)
    stale.write_text(json.dumps({"frames_done": 9}))  # of an earlier run
    with jp.ProgressFile(tmp_path / "progress.json", mode="rf", total=6) as live_file:
        live_file.stage("frames", workers=2)
        assert not stale.exists()
        assert read_progress(tmp_path)["frames"]["done"] == 0
        for i, n in enumerate((1, 2)):
            reporter = jp.WorkerReporter(jp.worker_progress(tmp_path, i))
            with reporter.reporting():
                progress.update(frames_done=n, frame=i + 1)
                progress.update(step="bubble echoes")
        s = _wait(tmp_path, lambda s: s["frames"]["done"] == 3)
        assert [(w["worker"], w["frame"]) for w in s["workers"]] == [(0, 1), (1, 2)]
        stale.write_text("{")  # unreadable for a moment: the count does not go back
        live_file._tick()
        assert read_progress(tmp_path)["frames"]["done"] == 3


@pytest.mark.parametrize(
    ("exc", "state", "error"),
    [(KeyboardInterrupt(), "stopped", None), (ValueError("bad grid"), "failed", "bad grid")],
)
def test_how_a_run_ends(tmp_path, exc, state, error) -> None:
    with (
        pytest.raises(type(exc)),
        jp.ProgressFile(tmp_path / "progress.json", mode="rf", total=1) as live_file,
    ):
        live_file.stage("shared")
        raise exc
    s = read_progress(tmp_path)
    assert s["state"] == state and s["stage"] == "shared"
    assert s["error"] is None if error is None else error in s["error"]


def test_long_error_keeps_its_cause(tmp_path) -> None:
    with (
        pytest.raises(RuntimeError),
        jp.ProgressFile(tmp_path / "progress.json", mode="rf", total=1),
    ):
        raise RuntimeError("k-Wave binary failed (1)\n" + "│ 5% │\n" * 5000 + "Not enough memory")
    error = read_progress(tmp_path)["error"]
    assert error.startswith("RuntimeError: k-Wave binary failed (1)")
    assert error.endswith("Not enough memory") and len(error) < 6000


@pytest.mark.parametrize(
    ("workers", "done", "since_last", "left"),
    [(1, 2, 0, 300), (1, 2, 20, 280), (4, 1, 0, 200), (4, 4, 0, 100), (1, 2, 400, None),
     (1, 8, 0, None)],
)  # fmt: skip
def test_time_left(tmp_path, monkeypatch, workers, done, since_last, left) -> None:
    """8 frames, the last of ``done`` finished 100 s after the start."""
    now = [0.0]
    monkeypatch.setattr(jp.time, "monotonic", lambda: now[0])
    (tmp_path / "cache").mkdir()
    f = jp.ProgressFile(tmp_path / "progress.json", mode="rf", total=8)
    f.stage("frames", workers=workers)
    now[0] = 100.0
    jp.worker_progress(tmp_path, 0).write_text(json.dumps({"frames_done": done}))
    f._tick()
    now[0] += since_last
    f._tick()
    assert read_progress(tmp_path)["frames"]["left_s"] == left


def test_killed_run_is_lost(tmp_path) -> None:
    f = tmp_path / "progress.json"
    assert read_progress(tmp_path) is None
    old = dt.datetime.now(dt.UTC) - dt.timedelta(minutes=5)
    f.write_text(json.dumps({"state": "running", "updated_utc": old.isoformat()}))
    s = read_progress(tmp_path)
    assert s["state"] == "lost" and 299 < s["age_s"] < 360
    f.write_text(json.dumps({"state": "finished", "updated_utc": old.isoformat()}))
    assert read_progress(tmp_path)["state"] == "finished"
    f.write_text("{")
    assert read_progress(tmp_path) is None


def test_heartbeat_moves_without_news(tmp_path, fast, monkeypatch) -> None:
    monkeypatch.setattr(jp, "HEARTBEAT_S", 0.05)
    written = []
    real = jp._write
    monkeypatch.setattr(jp, "_write", lambda p, d: written.append(d) or real(p, d))
    with jp.ProgressFile(tmp_path / "progress.json", mode="rf", total=1):
        t0 = time.monotonic()
        while len(written) < 4 and time.monotonic() - t0 < 20:
            time.sleep(0.01)
    assert len(written) >= 4


def test_trouble_never_stops_the_run(tmp_path, fast) -> None:
    def broken(state):
        raise RuntimeError("display")

    missing = tmp_path / "gone" / "progress.json"  # cannot be written
    with jp.ProgressFile(missing, mode="rf", total=1, callback=broken) as live_file:
        live_file.stage("shared")
        progress.update(step="x")
        time.sleep(0.05)
    assert not missing.exists()


# --------------------------------------------------------------------- terminal


def _state(**kw_) -> dict:
    w = {"worker": 0, "frame": 4, "pulse": 2, "pulses": 3, "step": "bubble echoes",
         "percent": 45.0, "step_left_s": 12.3}  # fmt: skip
    return {"state": "running", "mode": "rf", "stage": "frames", "workers": [w],
            "frames": {"total": 20, "done": 3, "left_s": 412}, **kw_}  # fmt: skip


def test_describe() -> None:
    assert live.describe(_state()) == [
        "3/20 frame(s) finished, about 7 min left",
        "frame 4, pulse 2/3: bubble echoes, 45 %, about 13 s left",
    ]
    assert live.describe(_state(stage="merge"))[-1] == "merging the RF files"
    assert live.describe(_state(mode="pressure_field", workers=[{"step": None}])) == ["starting"]
    assert [live.duration(s) for s in (0, 59.5, 61, 3600, 7500)] == [
        "0 s", "1 min", "2 min", "1 h 00 min", "2 h 05 min",
    ]  # fmt: skip


def test_lines_without_a_terminal(capsys, monkeypatch) -> None:
    monkeypatch.setenv("FORCE_COLOR", "1")  # set by many CI and batch systems
    with live.show() as on_progress:
        on_progress(_state(workers=[{"step": None}]))  # nothing to say yet
        on_progress(_state())
        on_progress(_state())  # same frame: once per minute only
        on_progress(_state(frames={"total": 20, "done": 4, "left_s": None}))
        on_progress(_state(state="finished"))
    out = capsys.readouterr()
    assert out.out == "" and [x[:4] for x in out.err.splitlines()] == ["3/20", "4/20"]


def test_bars_in_a_terminal() -> None:
    from rich.console import Console

    buf = io.StringIO()
    console = Console(file=buf, force_terminal=True, width=120)
    two = _state(workers=[{**_state()["workers"][0], "worker": i} for i in range(2)])
    shared = _state(stage="shared", workers=[{"worker": 0, "step": "grid and medium"}])
    with live.show(console) as on_progress:
        for s in (shared, two, _state(stage="merge"), _state(state="finished", workers=[])):
            on_progress(s)
            on_progress._bars.refresh()
    text = buf.getvalue()
    for part in ("grid and medium", "worker 1, frame 4, pulse 2/3", "45%", "about 7 min left"):
        assert part in text
