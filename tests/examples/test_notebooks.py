"""Execute the example notebooks from a fresh kernel (``-m notebooks``; CI: ubuntu only).

Needs the ``notebooks`` extra (``pip install -e ".[dev,notebooks]"``) and the k-Wave binary.
Each notebook runs with ``examples/`` as working directory; outputs are discarded. The
renal-tree notebook (``end_to_end.ipynb``) needs the downloaded geometry and is skipped
without ``PYPROTEUS_GEOMETRIES_PATH``.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
NOTEBOOKS = sorted(EXAMPLES.glob("*.ipynb"))
#: notebooks that need data the package does not download by itself
NEEDS_GEOMETRY = {"end_to_end.ipynb"}

pytestmark = pytest.mark.notebooks


def test_notebooks_found() -> None:
    names = {p.name for p in NOTEBOOKS}
    assert {f"0{i}_" for i in range(1, 7)} <= {n[:3] for n in names}


def _kernel_config(folder: str):
    """Unix sockets instead of TCP ports on Linux.

    Jupyter picks free ports before the kernel binds them, so another program can take one in
    between ("Address already in use", "Kernel died"), e.g. with ``pytest -n 2``.
    """
    from traitlets.config import Config

    c = Config()
    if sys.platform == "linux":
        c.ConnectionFileMixin.transport = "ipc"
        c.ConnectionFileMixin.ip = f"{folder}/k"  # socket path prefix, one folder per kernel
    return c


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.stem for p in NOTEBOOKS])
def test_notebook_runs(path: Path) -> None:
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    if path.name in NEEDS_GEOMETRY:
        geo = os.environ.get("PYPROTEUS_GEOMETRIES_PATH")
        if not geo or not (Path(geo) / "renal_tree" / "vtu.mat").is_file():
            pytest.skip("needs the renal-tree geometry (python -m tools.fetch_geometries --vtu)")
    nb = nbformat.read(path, as_version=4)
    assert all(not c.get("outputs") for c in nb.cells if c.cell_type == "code"), (
        f"{path.name}: commit notebooks without outputs"
    )
    with tempfile.TemporaryDirectory() as folder:  # not tmp_path: socket paths must be short
        client = nbclient.NotebookClient(
            nb,
            timeout=900,
            kernel_name="python3",
            resources={"metadata": {"path": str(EXAMPLES)}},
            config=_kernel_config(folder),
        )
        client.execute()
