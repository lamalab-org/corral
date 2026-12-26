"""Reproduce the five panels of Figure 4 without a paper checkout or Git history."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

FIGURE = Path(__file__).resolve().parents[1] / "figures/hypothesis-falsification"


@pytest.fixture
def standalone(tmp_path):
    target = tmp_path / FIGURE.name
    for folder in ("scripts", "data"):
        shutil.copytree(
            FIGURE / folder,
            target / folder,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    shared = Path("epistemic-annotation/five-panel-source-data")
    (tmp_path / shared).mkdir(parents=True)
    for module in ("figure_style.py", "vector_pdf.py"):
        shutil.copy(FIGURE.parent / shared / module, tmp_path / shared)
    return target


def test_rebuild_evidence_from_trial_tables(standalone):
    subprocess.run(
        [sys.executable, "-S", "scripts/figure4.py", "--json-only"],
        cwd=standalone,
        check=True,
    )
    actual = (standalone / "evidence.json").read_bytes()
    assert actual == (FIGURE / "evidence.json").read_bytes()
    data = json.loads(actual)
    assert data["WetLab"]["all_judged"]["judged"] == 150
    assert data["Spectra"]["all_judged"]["judged"] == 149
    assert data["Spectra"]["all_judged"]["verified"] == 5
    assert data["Spectra"]["all_judged"]["verified_any"] == 12
    replay = data["WetLab"]["replay"]
    assert replay["ruled_out"][4] == 138
    assert replay["identified"][4] == 11
    assert replay["ruled_out"][-1] == replay["runs"] == 220
    assert replay["identified"][-1] == 149


def test_figure4_artwork_and_paper_export(standalone):
    pytest.importorskip("matplotlib")
    pytest.importorskip("fontTools")
    pytest.importorskip("lama_aesthetics")
    subprocess.run(
        [sys.executable, "scripts/figure4.py", "--output-dir", "out"],
        cwd=standalone,
        check=True,
    )
    output = standalone / "out"
    assert (output / "fig4-evidence.pdf").read_bytes().startswith(b"%PDF")
    root = ET.parse(output / "fig4-evidence.svg").getroot()
    ids = {e.get("id") for e in root.iter()}
    assert {f"panel-{letter}" for letter in "abcde"} <= ids
    text = list(root.iter("{http://www.w3.org/2000/svg}text"))
    assert all("CMU Sans Serif" in e.get("style", "") for e in text)
    labels = {"".join(e.itertext()) for e in text}
    assert {"Submitted mixture ruled out", "Correct mixture identified"} <= labels
    assert labels.isdisjoint(
        {
            "Water substituted for the reagent",
            "Mass spectrum from a different molecule",
            "Qualitative analysis",
            "Spectroscopy",
        }
    )
    # The paper export must also work from the saved counts alone.
    paper = standalone / "paper"
    (paper / "data/figures").mkdir(parents=True)
    shutil.copy(output / "evidence.json", paper / "data/figures")
    (standalone / "data").rename(standalone / "unused")
    subprocess.run(
        [sys.executable, "scripts/figure5.py", "--from-json", "--paper-dir", paper],
        cwd=standalone,
        check=True,
    )
    for ext in ("svg", "pdf"):
        assert (paper / f"figures/fig5-evidence.{ext}").read_bytes() == (
            output / f"fig4-evidence.{ext}"
        ).read_bytes()
