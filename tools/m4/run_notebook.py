"""Smoke-run the code cells of a notebook in one namespace (Agg backend), without Jupyter.

python tools/m4/run_notebook.py examples/end_to_end.ipynb
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
ns: dict = {}
with open(sys.argv[1]) as f:
    cells = json.load(f)["cells"]
for cell in cells:
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), "<cell>", "exec"), ns)
print("ok")
