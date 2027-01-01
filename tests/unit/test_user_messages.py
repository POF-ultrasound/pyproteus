"""Messages and help texts stand on their own: no internal codes, no retired folder names."""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE = re.compile(r"(?<![\w/-])(?:[DB]-\d+|Q-\d+|M[0-7](?! Pro))(?![\w.-])")
RETIRED = re.compile(
    r"tools[/.](?:m[0-9]|v1|tracer_bullet)\b|\btracer_bullet\b"
    r"|tools\"\s*/\s*\"(?:m[0-9]|v1)\"|\bfrom m[0-9][. ]"
)


def _tracked(*folders: str, suffixes: set[str]) -> list[Path]:
    """Files under version control (not the libraries a setup script installs)."""
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z", *folders], cwd=ROOT, capture_output=True, check=True
        ).stdout.decode()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("needs a git checkout")
    files = [ROOT / f for f in out.split("\0") if f]
    return [p for p in files if p.suffix in suffixes and p.is_file()]


def _strings(path: Path) -> list[tuple[int, str]]:
    """String constants of a module, without docstrings unless they serve as help text."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    bare = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
    if "__doc__" in source and tree.body and isinstance(tree.body[0], ast.Expr):
        bare.discard(id(tree.body[0].value))
    return [
        (n.lineno, n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in bare
    ]


def test_no_internal_codes_in_messages() -> None:
    bad = [
        f"{p.relative_to(ROOT)}:{line}: {text[:80]}"
        for p in _tracked("src", "tools", suffixes={".py"})
        for line, text in _strings(p)
        if CODE.search(text)
    ]
    assert not bad, "\n".join(bad)


def test_no_retired_folder_names() -> None:
    suffixes = {".py", ".m", ".sh", ".md", ".yml", ".ipynb"}
    files = [p for p in _tracked(suffixes=suffixes) if p != Path(__file__).resolve()]
    bad = [
        f"{p.relative_to(ROOT)}:{i}"
        for p in files
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if RETIRED.search(line)
    ]
    assert not bad, "\n".join(bad)
