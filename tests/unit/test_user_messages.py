"""Messages and help texts stand on their own: no internal codes, no retired folder names."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = re.compile(r"(?<![\w/-])(?:[DB]-\d+|Q-\d+|M[0-7])(?![\w.-])")
RETIRED = re.compile(
    r"tools[/.](?:m[0-9]|v1|tracer_bullet)\b|\btracer_bullet\b"
    r"|tools\"\s*/\s*\"(?:m[0-9]|v1)\"|\bfrom m[0-9][. ]"
)


def _strings(path: Path) -> list[tuple[int, str]]:
    """String constants of a module that are not docstrings or bare string statements."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bare = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
    return [
        (n.lineno, n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in bare
    ]


def test_no_internal_codes_in_messages() -> None:
    bad = [
        f"{p.relative_to(ROOT)}:{line}: {text[:80]}"
        for p in sorted((ROOT / "src").rglob("*.py"))
        for line, text in _strings(p)
        if CODE.search(text)
    ]
    assert not bad, "\n".join(bad)


def test_no_retired_folder_names() -> None:
    files = [
        p
        for d in ("src", "tools", "tests", "examples", "docs", ".github")
        for p in sorted((ROOT / d).rglob("*"))
        if p.suffix in {".py", ".m", ".sh", ".md", ".yml", ".ipynb"} and p != Path(__file__)
    ]
    bad = [
        f"{p.relative_to(ROOT)}:{i}"
        for p in files
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if RETIRED.search(line)
    ]
    assert not bad, "\n".join(bad)
