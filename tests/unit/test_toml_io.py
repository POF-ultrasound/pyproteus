"""TOML settings I/O (D-40): lossless round trip with JSON and ``Settings``."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from pyproteus.config import (
    default_settings,
    load_settings_json,
    load_settings_toml,
    save_settings_toml,
    settings_from_json,
    settings_from_toml,
    settings_to_json,
    settings_to_toml,
)
from pyproteus.config.json_io import tree_from_jsonable, tree_to_jsonable
from pyproteus.config.matfile import StructArray
from pyproteus.config.toml_io import default_comments, dumps_toml

TINY = Path(__file__).parent / "data" / "main_rf_tiny.json"


def tree_equal(a, b) -> bool:
    """Equal value trees: same keys, dtypes, shapes and values (NaN equal); field order ignored."""
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(tree_equal(a[k], b[k]) for k in a)
    if isinstance(a, StructArray):
        return (
            isinstance(b, StructArray)
            and a.fields == b.fields
            and tree_equal(a.elements, b.elements)
        )
    if isinstance(a, str):
        return a == b
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype == object:
        return (
            b.dtype == object
            and a.shape == b.shape
            and all(tree_equal(x, y) for x, y in zip(a.ravel(), b.ravel(), strict=True))
        )
    nan_ok = a.dtype.kind in "fc"
    return (
        a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=nan_ok))
    )


@pytest.mark.parametrize("which", ["defaults", "tiny"])
def test_settings_toml_json_roundtrip(which: str) -> None:
    s = default_settings() if which == "defaults" else load_settings_json(TINY)
    via_toml = settings_from_toml(settings_to_toml(s))
    assert tree_equal(s.to_tree(), via_toml.to_tree())
    # TOML → JSON → Settings and JSON → TOML → Settings
    via_json = settings_from_json(settings_to_json(via_toml))
    assert tree_equal(s.to_tree(), via_json.to_tree())
    back = settings_from_toml(settings_to_toml(settings_from_json(settings_to_json(s))))
    assert tree_equal(s.to_tree(), back.to_tree())


def test_inf_nan_none_and_arrays(tmp_path: Path) -> None:
    s = default_settings()
    assert s.Transmit.LateralFocus == np.inf
    s.Transmit.Angle = float("nan")
    s.Transmit.Delays = np.array([[0.0, -0.0, 1e-9, 5e-07]])  # row
    s.Transducer.Extra = np.arange(6.0).reshape(3, 2)  # matrix, extra field
    s.Transducer.Col = np.arange(3.0).reshape(3, 1)  # column
    s.Transducer.Empty = np.zeros((0, 0))
    s.Transducer.Flag = True
    assert s.Geometry.Domain.Xmin is None  # absent field (None) stays absent
    path = tmp_path / "s.toml"
    save_settings_toml(s, path)
    text = path.read_text()
    assert "LateralFocus = inf" in text and "Angle = nan" in text
    back = load_settings_toml(path)
    assert back.Transmit.LateralFocus == np.inf and np.isnan(back.Transmit.Angle)
    assert back.Geometry.Domain.Xmin is None
    assert tree_equal(s.to_tree(), back.to_tree())
    assert np.signbit(back.Transmit.Delays[0, 1])  # -0.0 survives
    assert back.Transducer.Col.shape == (3, 1) and back.Transducer.Extra.shape == (3, 2)


def test_tagged_values_roundtrip() -> None:
    cell = np.empty((1, 2), dtype=object)
    cell[0, 0], cell[0, 1] = np.array([[1.0, 2.0]]), "txt"
    tree = {
        "ints": np.arange(6, dtype=np.int32).reshape(2, 3),
        "cplx": np.array([[1 + 2j, 3 - 1j]]),
        "chars": np.array(["ab", "cd"]),
        "cell": cell,
        "flags": np.array([[True, False]]),
        "nd": np.arange(8.0).reshape(2, 2, 2),
        "single": np.array([[1.5]], dtype=np.float32),
        "nested": {"a": np.array([[1.0]]), "weird key": 'é\n"q"', "k.1": "x"},
    }
    text = dumps_toml(tree_to_jsonable(tree))
    back = tree_from_jsonable(tomllib.loads(text))
    assert tree_equal(tree, back)


def test_float_text_forms() -> None:
    doc = {"a": 1e-05, "b": 1.0, "c": 1e20, "d": -2.5e-300, "e": 12345678.9, "f": 0.1}
    back = tomllib.loads(dumps_toml(doc))
    assert back == doc and all(isinstance(v, float) for v in back.values())


def test_flat_list_is_a_row_and_ints_are_doubles() -> None:
    s = settings_from_toml(
        "[Transducer]\nNumberOfElements = 4\nPitch = 3e-4\nBw = [1, 2, 3]\ncalibrated = true\n"
    )
    assert s.Transducer.NumberOfElements == 4.0 and isinstance(s.Transducer.NumberOfElements, float)
    assert s.Transducer.Bw.shape == (1, 3)
    assert s.Transducer.calibrated is True


def test_errors() -> None:
    with pytest.raises(ValueError, match="invalid TOML"):
        settings_from_toml("[Transducer\n")
    with pytest.raises(ValueError, match="unknown settings groups"):
        settings_from_toml("[Bogus]\nx = 1\n")
    with pytest.raises(ValueError, match="format"):
        settings_from_toml('format = "other"\n')
    with pytest.raises(ValueError, match="version"):
        settings_from_toml("version = 9\n")
    with pytest.raises(ValueError, match="rows"):
        settings_from_toml("[Transducer]\nM = [[1, 2], [3]]\n")


def test_comments_and_valid_toml() -> None:
    text = settings_to_toml(default_settings(), default_comments(), header="# head\n")
    assert text.startswith("# head")
    assert "# Courant number; the sampling rate follows\nCFL = 0.3" in text
    doc = tomllib.loads(text)
    assert set(doc) >= {"format", "version", "Transducer", "Geometry"}
    assert "Domain" in doc["Geometry"]
    # comments name real fields
    s = default_settings()
    s.compat = "matlab"  # top-level key, written by `pyproteus settings new`
    for path in default_comments():
        node: object = s
        for part in path.split("."):
            node = getattr(node, part)
        assert node is not None, path


def test_json_text_is_still_json() -> None:
    assert json.loads(settings_to_json(default_settings()))["format"] == "pyproteus-settings"
