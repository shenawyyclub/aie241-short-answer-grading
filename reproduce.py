"""Execute all notebook cells and save a separate local copy for inspection."""
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent


def main():
    source = ROOT / "notebooks/main_experiments.ipynb"
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    client = NotebookClient(notebook, timeout=300, kernel_name="python3")
    # Use this interpreter even when another Jupyter kernel is installed globally.
    client.create_kernel_manager()
    client.km.kernel_spec.argv[0] = sys.executable
    client.execute(cwd=str(ROOT))
    target = source.with_name("main_experiments_rerun.ipynb")
    nbformat.write(notebook, target)
    print(f"Finished {len(notebook.cells)} cells. Saved {target.name}.")


if __name__ == "__main__":
    main()
