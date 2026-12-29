"""Run the bundled L0–L6 notebook from the shell, without a Jupyter server."""
import json
import os
from pathlib import Path

NOTEBOOK = Path(__file__).with_name("levir_whu_local_hier.ipynb")


def main():
    os.environ.setdefault("MPLBACKEND", "Agg")
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__"}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        name = f"{NOTEBOOK.name}#{cell['id']}"
        print(f"Running {name}", flush=True)
        exec(compile(source, name, "exec"), namespace)


if __name__ == "__main__":
    main()
