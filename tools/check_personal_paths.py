"""Fail if a tracked file contains a personal absolute path (home directories).

The repository is public: machine-specific paths belong in environment
variables (see CONTRIBUTING.md, "Environment variables"). Run from the repo root.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

# Patterns built from pieces so that this file does not match itself.
PATTERN = re.compile("/" + "Users/[A-Za-z]|/" + "home/[A-Za-z]|C:" + r"\\\\Users")
SELF = "tools/check_personal_paths.py"


def main() -> int:
    files = subprocess.check_output(["git", "ls-files", "-z"], text=True).split("\0")
    bad = []
    for f in filter(None, files):
        if f == SELF:
            continue
        try:
            text = Path(f).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        bad += [
            f"{f}:{n}: {line.strip()[:100]}"
            for n, line in enumerate(text.splitlines(), 1)
            if PATTERN.search(line)
        ]
    if bad:
        print("Personal absolute paths in tracked files (use env vars):", *bad, sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
