"""Execute the checked-in notebook in a fresh kernel without storing wall-clock times."""

import asyncio
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    path = Path(__file__).with_name("covid_analysis.ipynb")
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        cell.metadata.pop("execution", None)
    NotebookClient(notebook, timeout=600, record_timing=False).execute(cwd=str(path.parent))
    nbformat.validate(notebook)
    path.write_text(nbformat.writes(notebook) + "\n", encoding="utf-8", newline="\n")
    print(f"Executed and validated {path.name}.")
