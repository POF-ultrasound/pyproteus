"""The documentation of the two builds covers every compat option (D-41, D-44)."""

from __future__ import annotations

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
