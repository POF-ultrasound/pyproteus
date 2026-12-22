"""MkDocs hooks of the documentation site (``mkdocs.yml``, D-44).

* Short heading anchors in the project records: ``QUIRKS.md#q-90``, ``PARITY.md#compat-inventory``.
  A heading that starts with an id (``Q-90 — ...``, ``D-21 ...``, ``B-120 ...``) gets that id; any
  other heading of ``PARITY.md`` gets the slug of its text before the first `` (``. The files stay
  plain Markdown on GitHub; the ids are added at build time only.
* Sphinx roles in docstrings (``:func:`~pyproteus.x.y` ``) are shown as code (``y``): mkdocstrings
  renders Markdown and leaves the role text otherwise.
"""

from __future__ import annotations

import re
from typing import Any

_ANCHORED = ("QUIRKS.md", "PARITY.md")
_HEADING = re.compile(r"^(#{2,6})\s+(.+?)\s*$")
_ID = re.compile(r"^`?([QDB]-\d+)\b")
_ROLE = re.compile(r":(?:func|class|mod|meth|data|attr|exc|obj|py:\w+):<code>~?([^<]+)</code>")


def _slug(text: str) -> str:
    text = re.sub(r"[`*_]", "", text).lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")


def _anchor(text: str, page: str) -> str | None:
    if "{#" in text:
        return None
    m = _ID.match(text)
    if m:
        return m.group(1).lower()
    if page == "PARITY.md":
        return _slug(text.split(" (", 1)[0])
    return None


def on_page_markdown(markdown: str, page: Any, **_: Any) -> str:
    """Add ``{#id}`` to the headings of the anchored pages (outside code fences)."""
    name = page.file.src_uri
    if name not in _ANCHORED:
        return markdown
    out, fenced, seen = [], False, set()
    for line in markdown.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        m = None if fenced else _HEADING.match(line)
        if m:
            anchor = _anchor(m.group(2), name)
            if anchor and anchor not in seen:
                seen.add(anchor)
                line = f"{line} {{#{anchor}}}"
        out.append(line)
    return "\n".join(out) + "\n"


def on_page_content(html: str, **_: Any) -> str:
    """Show Sphinx cross-reference roles as code with the short name."""
    return _ROLE.sub(lambda m: f"<code>{m.group(1).rsplit('.', 1)[-1]}</code>", html)
