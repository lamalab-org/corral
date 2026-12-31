"""Shared typography, CSV input and vector export for supplementary figures S4 to S7."""

import argparse
import csv
import sys
from io import StringIO
from pathlib import Path

import draw
from sources import DATA_DIR, HERE, release

sys.path.append(str(HERE.parents[1]))

# isort: split
# Import draw first to locate the shared annotation figure style.
from category_panels import HEADING, INK
from matplotlib import pyplot as plt
from scripts.export_paper_results import count, percent, publish_figure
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


def publish(name, fig, title, output_dir, paper_dir, *, counts, percentages=None):
    """Export the two vector formats and refresh results in a paper checkout."""
    stem = output_dir / f"agent_{name}"
    output_dir.mkdir(parents=True, exist_ok=True)
    save(fig, stem, title)
    if paper_dir is None:
        return
    namespace = f"agent_{name}"
    entries = [
        count(namespace, key, value, prefix="Agent") for key, value in counts.items()
    ]
    for key, pct in (percentages or {}).items():
        precision = 0 if isinstance(pct, int) else 1
        entries.append(
            percent(namespace, key, float(pct) / 100, precision, prefix="Agent")
        )
    publish_figure(
        paper_dir,
        namespace,
        HERE / "scripts" / f"draw_{name}.py",
        entries,
        stem.with_suffix(".pdf"),
        stem.with_suffix(".svg"),
        source={
            "datasets": release.provenance(release.REPORTS, release.MINI, release.EPI)
        },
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
