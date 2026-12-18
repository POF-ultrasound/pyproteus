"""``pyproteus.dataset.SweepDataset`` (and its PyTorch wrapper) on a mocked tiny sweep."""

from __future__ import annotations

import pickle
from pathlib import Path

import h5py
import numpy as np
import pytest

from pyproteus.dataset import SweepDataset, read_manifest, run_sweep
from pyproteus.io.frames import RFFile
from tests.unit.test_dataset_sweep import FakeRun, make_spec


def fake_beamform(gdir, beamformer="das"):
    frames = RFFile(Path(gdir) / "rf.h5").frames
    with h5py.File(Path(gdir) / "images.h5", "w") as f:
        f["image"] = np.stack([np.full((4, 5), m, np.float32) for m in frames])
        f["x"], f["y"] = np.arange(4.0), np.arange(5.0)
        f["frames"] = np.asarray(frames)
    return Path(gdir) / "images.h5"


@pytest.fixture
def dataset(tmp_path: Path, monkeypatch) -> tuple[Path, object]:
    monkeypatch.setattr("pyproteus.dataset.sweep.beamform_group", fake_beamform)
    sp = make_spec(frames_per_sample=2, realizations=2, outputs={"beamform": True})
    run_sweep(sp, tmp_path, run_fn=FakeRun(fail_points={"p0002"}))
    return tmp_path, sp


def test_items_shapes_and_values(dataset) -> None:
    root, sp = dataset
    ds = SweepDataset(root, outputs=("rf", "bubbles", "radii", "image"))
    failed = {s.index for s in sp.samples_of(2)}
    assert len(ds) == sp.n_samples - len(failed)
    assert all(ds.info(i)["index"] not in failed for i in range(len(ds)))
    item = ds[3]
    rec = ds.info(3)
    p = sp.point(rec["point"])
    n_bub = p.overrides["Microbubble.Number"]
    assert item["rf"].shape == (2, 2, 3, 7) and item["rf"].dtype == np.float32
    # FakeRun's rf: medium seed + 10·frame + pulse, frames of this realisation
    m0 = rec["frames"][0]
    assert rec["frames"] == [2 * rec["realization"] + 1, 2 * rec["realization"] + 2]
    assert item["rf"][0, 1, 0, 0] == np.float32(p.medium_seed % 1000 + 10 * m0 + 1)
    assert item["bubbles"].shape == (2, n_bub, 3) and item["bubbles"].dtype == np.float64
    np.testing.assert_array_equal(item["bubble_counts"], [n_bub, n_bub])
    assert item["radii"].shape == (2, n_bub)
    assert item["image"].shape == (2, 4, 5)
    np.testing.assert_array_equal(item["image"][:, 0, 0], rec["frames"])
    assert ds.param_names == ["Transmit.CenterFrequency", "Microbubble.Number"]
    np.testing.assert_array_equal(item["params"], [p.overrides[k] for k in ds.param_names])
    assert item["index"] == rec["index"]


def test_combine_padding_subset_transform(dataset) -> None:
    root, _ = dataset
    ds = SweepDataset(root, outputs=("rf", "bubbles"), combine=True, pad_bubbles=10)
    item = ds[0]
    assert item["rf"].shape == (2, 3, 7)  # pulse inversion: pulse 1 + pulse 2
    raw = SweepDataset(root, outputs=("rf",))[0]["rf"]
    np.testing.assert_array_equal(item["rf"], raw[:, 0] + raw[:, 1])
    assert item["bubbles"].shape == (2, 10, 3)
    n = int(item["bubble_counts"][0])
    assert np.isnan(item["bubbles"][0, n:]).all() and not np.isnan(item["bubbles"][0, :n]).any()
    with pytest.raises(ValueError, match="pad_bubbles"):
        SweepDataset(root, outputs=("bubbles",), pad_bubbles=1)[0]
    sub = SweepDataset(root, samples=[1, 4, 6, 99], transform=lambda d: d["index"])
    assert [sub[i] for i in range(len(sub))] == [1, 6]  # 4 failed (point 2)
    with pytest.raises(ValueError, match="unknown outputs"):
        SweepDataset(root, outputs=("rf", "pressure"))
    with pytest.raises(IndexError):
        sub[2]


def test_pickles_for_dataloader_workers(dataset) -> None:
    root, _ = dataset
    ds = SweepDataset(root, outputs=("rf",))
    a = ds[0]["rf"]
    ds2 = pickle.loads(pickle.dumps(ds))  # open h5 handles are not pickled
    np.testing.assert_array_equal(ds2[0]["rf"], a)
    ds.close()
    ds2.close()


def test_missing_images(tmp_path: Path) -> None:
    run_sweep(make_spec(), tmp_path, run_fn=FakeRun())
    assert read_manifest(tmp_path).counts == {"done": 12}
    with pytest.raises(FileNotFoundError, match="beamform"):
        SweepDataset(tmp_path, outputs=("image",))[0]


def test_torch_wrapper(dataset) -> None:
    torch = pytest.importorskip("torch")
    root, _ = dataset
    tds = SweepDataset(root, outputs=("rf", "bubbles"), pad_bubbles=8).torch()
    loader = torch.utils.data.DataLoader(tds, batch_size=2)
    batch = next(iter(loader))
    assert batch["rf"].shape == (2, 2, 2, 3, 7) and batch["rf"].dtype == torch.float32
    assert batch["bubbles"].shape == (2, 2, 8, 3)


def test_torch_wrapper_converts_arrays(dataset, monkeypatch) -> None:
    """Without PyTorch installed: a stand-in module checks the array → tensor conversion."""
    import sys
    import types

    fake = types.ModuleType("torch")
    fake.from_numpy = lambda a: ("tensor", a.shape, a.flags["C_CONTIGUOUS"])
    monkeypatch.setitem(sys.modules, "torch", fake)
    root, _ = dataset
    tds = SweepDataset(root, outputs=("rf",)).torch()
    item = tds[0]
    assert len(tds) == 6  # 4 points × 2 realisations, point 2 failed
    assert item["rf"] == ("tensor", (2, 2, 3, 7), True) and isinstance(item["index"], int)
    tds2 = pickle.loads(pickle.dumps(tds))
    assert tds2[0]["rf"][1] == (2, 2, 3, 7)
