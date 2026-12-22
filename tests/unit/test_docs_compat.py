"""The docs cover every compat option of both builds; figures match their sources (D-41, D-44)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from pyproteus.config.compat import OPTIONS

DOCS = Path(__file__).resolve().parents[2] / "docs"
PAGES = ("native/index.md", "matlab-compat/index.md")
# Options whose default is already native: their MATLAB mode is an explicit choice (config.compat).
EXPLICIT = ("step_control", "self_sense", "proteus_compat")


@pytest.mark.parametrize("page", PAGES)
def test_every_compat_option_is_documented(page: str) -> None:
    text = (DOCS / page).read_text(encoding="utf-8")
    missing = [name for name in (*OPTIONS, *EXPLICIT) if f"`{name}" not in text]
    assert not missing, f"{page} does not name: {missing}"


@pytest.fixture(scope="module")
def figures():
    path = Path(__file__).parents[2] / "tools" / "docs" / "figures.py"
    spec = importlib.util.spec_from_file_location("docs_figures", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_compat_figure_shows_every_option(figures):
    shown = [o for _, options in figures.COMPAT_STAGES for o in options]
    assert sorted(shown) == sorted(OPTIONS)
    assert set(shown) >= figures.CHECK_ONLY


def test_package_figure_matches_the_imports(figures):
    assert figures.layer_violations() == []


def test_parity_figure_reads_the_whole_report(figures):
    rows = figures.parity_rows()
    assert sum(map(len, rows.values())) >= 44  # one per module of the report
    assert max(map(max, rows.values())) <= 1


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_figures_are_committed(figures, mode):
    for name in figures.FIGURES:
        assert (figures.OUT / f"{name}-{mode}.svg").is_file(), name
