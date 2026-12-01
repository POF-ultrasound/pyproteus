"""Smoke-run the code cells of a notebook in one namespace (Agg backend), without Jupyter.

python tools/m4/run_notebook.py examples/end_to_end.ipynb
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
ns: dict = {}
for cell in json.load(open(sys.argv[1]))["cells"]:
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), "<cell>", "exec"), ns)
print("ok")
