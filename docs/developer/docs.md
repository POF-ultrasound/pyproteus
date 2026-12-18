# Documentation

The site is built with [MkDocs](https://www.mkdocs.org/), the Material theme and mkdocstrings (D-44).

```bash
pip install -e ".[docs]"
mkdocs build --strict      # warnings are errors, as in CI
mkdocs serve               # live preview at http://127.0.0.1:8000
```

CI builds the site with `--strict` on every pull request (workflow `docs`); deployment to GitHub Pages is a 1.1
release step.

## Layout

| Path | Content |
|---|---|
| `mkdocs.yml` | site configuration and navigation |
| `docs/getting-started/`, `docs/guide/` | install, first simulation, run modes; concepts per pipeline stage |
| `docs/native/`, `docs/matlab-compat/` | the two builds of 1.0 |
| `docs/api/` | one page per public package (`::: pyproteus.<package>`), rendered from the docstrings |
| `docs/developer/` | this guide |
| `docs/CLI.md`, `PARITY.md`, `QUIRKS.md`, `parity-report.md`, `REFERENCE_DATA.md`, `ROADMAP.md` | existing documents, published as they are |
| `docs/dev/` | internal development records (log, bugs, decisions, milestones): kept in the repository, excluded from the site |
| `tools/docs/hooks.py` | build hooks: short anchors for `Q-n`/`D-n`/`B-n` headings and `PARITY.md` sections; Sphinx roles in docstrings shown as code |

## Conventions

- Derive every statement from the code or an existing document; link to a quirk or parity entry by id
  (`[Q-90](../QUIRKS.md#q-90)`, `[compat inventory](../PARITY.md#compat-inventory)`) instead of copying it.
- Each fact lives in one place: the command reference in `CLI.md`, the inventory in `PARITY.md`, a quirk in
  `QUIRKS.md`. Pages link to it.
- Behaviour that differs between the builds is stated for both, with the comparison class
  ([MATLAB-compat build](../matlab-compat/index.md)).
- No personal paths, host names or cluster details.
- Files in the repository outside `docs/` (notebooks, `CONTRIBUTING.md`, tools) are linked by their GitHub URL.
