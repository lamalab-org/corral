"""Shared typography, CSV input and vector export for supplementary figures S4 to S7."""

import argparse
import csv
import subprocess
import sys
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import draw
from sources import DATA_DIR, HERE

sys.path.append(str(HERE.parents[1]))

# isort: split
# Import draw first to locate the shared annotation figure style.
from category_panels import HEADING, INK
from matplotlib import pyplot as plt
from prevalence import copy_to_paper
from scripts.export_paper_results import export_results
from vector_pdf import save_pdf

NAVY = draw.symbol(2)["color"]


def text(ax, x, y, value, *, size=None, align="left", bold=False, color=INK):
    ax.text(
        x,
        y,
        value,
        ha=align,
        va="center",
        size=size,
        color=color,
        **(HEADING if bold else {}),
    )


def save(fig, path, title):
    info = {"Title": title, "Creator": "Corral Mini \N{MIDDLE DOT} Matplotlib"}
    svg = StringIO()
    fig.savefig(svg, format="svg", metadata={**info, "Date": None})
    path.with_suffix(".svg").write_text(
        "".join(line.rstrip() + "\n" for line in svg.getvalue().splitlines())
    )
    save_pdf(fig, path.with_suffix(".pdf"), info)
    plt.close(fig)


def read_csv(data_dir, name):
    """Read an exported source table, leaving identifiers and levels as strings."""
    path = data_dir / f"agent_{name}.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def update_results(paper_dir, name, counts, percentages):
    """Keep caption numbers in the paper's results snapshot and prose in the section."""
    namespace = f"agent_{name}"
    entries = [
        {
            "id": f"{namespace}.{key}",
            "command": f"Agent{key}",
            "value": value,
            "formatted": f"{value:,}",
            "unit": "count",
        }
        for key, value in counts.items()
    ]
    for key, pct in percentages.items():
        precision = 0 if isinstance(pct, int) else 1
        entries.append(
            {
                "id": f"{namespace}.{key}",
                "command": f"Agent{key}",
                "value": float(pct) / 100,
                "formatted": rf"{pct:.{precision}f}\%",
                "unit": "percent",
                "precision": precision,
            }
        )
    export_results(
        paper_dir / "results/results.json",
        namespace,
        source={"figure": f"figures/epistemic-scaffold/scripts/draw_{name}.py"},
        entries=entries,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    subprocess.run(
        [
            sys.executable,
            "scripts/results_generate_tex.py",
            "results/results.json",
            "generated/results_commands.tex",
        ],
        cwd=paper_dir,
        check=True,
    )


def publish(name, fig, title, output_dir, paper_dir, *, counts, percentages=None):
    """Export the two vector formats and refresh results in a paper checkout."""
    stem = output_dir / f"agent_{name}"
    output_dir.mkdir(parents=True, exist_ok=True)
    save(fig, stem, title)
    if paper_dir is not None and (paper_dir / "results/results.json").is_file():
        update_results(paper_dir, name, counts, percentages or {})
    copy_to_paper(
        paper_dir,
        "figures/appendix",
        stem.with_suffix(".svg"),
        stem.with_suffix(".pdf"),
    )


def run(build, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory containing the agent CSV files.",
    )
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument(
        "--paper-dir",
        type=Path,
        help="Copy the figure and refresh the caption numbers in this corral-paper checkout.",
    )
    build(**vars(parser.parse_args()))
