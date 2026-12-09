"""Execute the tutorial notebooks and check key outputs (no network needed)."""

import asyncio
import sys
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")
pytest.importorskip("ipykernel")

if sys.platform == "win32":  # pyzmq needs the selector loop on Windows
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"

EXPECTED = {
    "01_quickstart.ipynb": [
        "6.6743e-11",
        "27.77777777777778 m/s",
        "refused:",
        "(2, 3)",
        "mean 5.0",
    ],
    "02_simulations.ipynb": [
        "range in vacuum: 91.77 m",
        "underdamped",
        "overdamped",
        "refused:",
    ],
    "03_statistics.ipynb": [
        "slope = 1.990",
        "chi2 = 13.4",
        "ApproximationWarning",
        "F = 3.0",
    ],
    "04_uncertainty.ipynb": [
        "compatible within 2 sigma:",
        "first order: 1.0",
        "Monte Carlo: 1.25",
    ],
}


def _output_text(notebook) -> str:
    chunks = []
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            chunks.append(output.get("text", ""))
    return "".join(chunks)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_notebook_runs_and_prints_expected_values(name):
    notebook = nbformat.read(NOTEBOOKS / name, as_version=4)
    client = nbclient.NotebookClient(
        notebook,
        timeout=180,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOKS)}},
    )
    client.execute()
    text = _output_text(notebook)
    for fragment in EXPECTED[name]:
        assert fragment in text, f"{fragment!r} missing from {name} output:\n{text}"


def test_every_notebook_is_covered():
    on_disk = {p.name for p in NOTEBOOKS.glob("*.ipynb")}
    assert on_disk == set(EXPECTED)
