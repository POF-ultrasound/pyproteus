"""B-338: RF files of native on-grid runs from before the fix are not resumed or merged."""

from __future__ import annotations

import copy

import h5py
import numpy as np
import pytest

from pyproteus.config.json_io import load_settings_json
from pyproteus.io.frames import SOURCE_ATTR, RFFile, RFFileSet, RFWriter, merge_rf_files
from tests.unit.test_simulators import TINY


def _settings(compat: str | None, on_grid: float, source_type: str | None = None):
    s = load_settings_json(TINY)
    s.compat = compat
    s.SimulationParameters.TransducerOnGrid = on_grid
    assert getattr(s.Transducer, "OnGrid", None) is None  # a settings file; a run sets it
    if source_type is not None:
        s.Transducer.SourceType = source_type
    return s


def _write(path, s, frames, *, marker="keep"):
    w = RFWriter(path, settings=s, sequence=("pulse",), num_frames=4)
    for m in frames:
        w.write_frame(m, [np.full((2, 3), m, np.float32)], 1e-8)
    if marker != "keep":
        with h5py.File(path, "a") as f:
            if marker is None:
                f.attrs.pop(SOURCE_ATTR)  # a file from before B-338
            else:
                f.attrs[SOURCE_ATTR] = marker
    return path


def _resume(path, s):
    return RFWriter(path, settings=s, sequence=("pulse",), num_frames=4, mode="resume")


#: runs whose source did not change with B-338: no marker, files of any age are fine
UNMARKED = [("matlab", 1.0, None), (None, 1.0, None), ("matlab", 0.0, None),
            ("native", 0.0, None), ("native", 1.0, "dipole")]  # fmt: skip


@pytest.mark.parametrize(("compat", "on_grid", "source_type"), UNMARKED)
def test_other_runs_have_no_marker_and_resume_and_merge(
    tmp_path, compat, on_grid, source_type
) -> None:
    s = _settings(compat, on_grid, source_type)
    a = _write(tmp_path / "rf_1-2.h5", s, [1, 2])
    b = _write(tmp_path / "rf_3-4.h5", s, [3, 4])
    assert SOURCE_ATTR not in RFFile(a).attrs
    assert _resume(a, s).remaining_frames() == [3, 4]
    assert RFFile(merge_rf_files([a, b], tmp_path / "rf.h5")).frames == [1, 2, 3, 4]


@pytest.mark.parametrize("recorded", [False, True])  # by a run: Transducer.OnGrid is set too
def test_native_on_grid_files_carry_the_marker(tmp_path, recorded) -> None:
    s = _settings("native", 1.0)
    if recorded:
        s.Transducer.OnGrid = 1.0
    a = _write(tmp_path / "rf_1-2.h5", s, [1, 2])
    b = _write(tmp_path / "rf_3-4.h5", s, [3, 4])
    assert RFFile(a).attrs[SOURCE_ATTR] == "unshifted"
    _resume(a, s).write_frame(3, [np.ones((2, 3), np.float32)], 1e-8)
    out = merge_rf_files([a, b], tmp_path / "rf.h5")
    assert RFFile(out).attrs[SOURCE_ATTR] == "unshifted"
    assert _resume(out, s).remaining_frames() == []


@pytest.mark.parametrize("marker", [None, "other"])
def test_native_on_grid_without_the_marker_is_refused(tmp_path, marker) -> None:
    s = _settings("native", 1.0)
    old = _write(tmp_path / "rf_1-2.h5", s, [1, 2], marker=marker)
    new = _write(tmp_path / "rf_3-4.h5", s, [3, 4])
    with pytest.raises(ValueError, match=r"cannot resume.*B-338"):
        _resume(old, s)
    for mixed in ([old, new], [new, old]):
        with pytest.raises(ValueError, match="B-338"):
            RFFileSet(mixed)
    with pytest.raises(ValueError, match="B-338"):
        merge_rf_files([new, old], tmp_path / "rf.h5")
    with pytest.raises(ValueError, match=r"cannot merge.*B-338"):  # all old: also refused
        merge_rf_files([old], tmp_path / "rf.h5")
    assert not (tmp_path / "rf.h5").exists()
    assert RFFile(old).frames == [1, 2]  # still readable, nothing deleted
    RFWriter(old, settings=s, sequence=("pulse",), num_frames=4, mode="overwrite")
    assert RFFile(old).attrs[SOURCE_ATTR] == "unshifted"


@pytest.mark.slow
def test_run_folder_refuses_old_on_grid_frames_before_computing(tmp_path, monkeypatch) -> None:
    from pyproteus.jobs import run, runner
    from tests.unit.test_simulators import _write_ground_truth

    s = _settings("native", 1.0)
    _write_ground_truth(tmp_path / "gt", s, 2, int(s.Microbubble.Number))
    kw = {"run_dir": tmp_path / "run", "ground_truth": tmp_path / "gt", "verbose": False}
    first = run(copy.deepcopy(s), **kw)
    assert RFFile(first.output).attrs[SOURCE_ATTR] == "unshifted"
    assert run(copy.deepcopy(s), **kw).completed == []  # resumes
    with h5py.File(first.output, "a") as f:
        del f.attrs[SOURCE_ATTR]
        del f["frames/Frame_2"]

    def never(*a, **k):
        raise AssertionError("must refuse before simulating")

    monkeypatch.setattr(runner, "_shared_stage", never)
    with pytest.raises(ValueError, match=r"cannot resume.*B-338"):
        run(copy.deepcopy(s), **kw)
    assert RFFile(first.output).frames == [1]
