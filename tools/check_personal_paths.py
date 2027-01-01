"""Fail if a tracked file holds a personal path or a private assistant file is tracked.

The repository is public: machine-specific paths belong in environment
variables and private files in ``.git/info/exclude`` (see CONTRIBUTING.md,
"Environment variables"). Scans the files tracked in the repository the current
directory belongs to.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

# Patterns built from pieces so that this file does not match itself.
PATTERN = re.compile(
    "/"
    + "Users/[A-Za-z]|/"
    + "home/[A-Za-z]"
    + "|[A-Za-z]:"
    + r"(\\{1,2}|/)"
    + "Users"
    + r"(\\{1,2}|/)[A-Za-z]"
    + "|(~|\\$HOME)/"
    + "(miniconda|anaconda|miniforge)",
    re.IGNORECASE,
)
#: Instructions and settings of coding assistants: local to each developer.
PRIVATE = re.compile(r"(^|/)(CLAUDE(\.local)?\.md|AGENTS\.md|\.claude/.*|\.cursor/.*)$")
SELF = "tools/check_personal_paths.py"


def main() -> int:
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    files = subprocess.check_output(["git", "ls-files", "-z"], text=True, cwd=root).split("\0")
    bad = [f"{f}: private file, keep it out of the repository" for f in files if PRIVATE.search(f)]
    for f in filter(None, files):
        if f == SELF:
            continue
        try:
            text = (root / f).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        bad += [
            f"{f}:{n}: {line.strip()[:100]}"
            for n, line in enumerate(text.splitlines(), 1)
            if PATTERN.search(line)
        ]
    if bad:
        print(
            "Personal paths or files in the repository (use env vars, .git/info/exclude):",
            *bad,
            sep="\n  ",
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
