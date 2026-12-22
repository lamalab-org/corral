"""Draw supplementary Figure S3 from human and automated annotations.

python figures/human-annotation/draw.py --paper-dir corral-paper

Run reports/human_annotation/analysis/compute_agreement.py after changing
annotations to refresh the agreement.csv and coverage.csv inputs.
"""

import argparse
import csv
import shutil
import sys
from io import StringIO
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import lama_aesthetics as lama
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "epistemic-annotation/five-panel-source-data"))
from vector_pdf import save_pdf  # noqa: E402

DATA = HERE.parents[1] / "reports/human_annotation/analysis"
FIRST_ROW = 22
STEP = 18
GUIDE_LEFT, GUIDE_WIDTH = 169, 123
WIDTH = GUIDE_LEFT + GUIDE_WIDTH + 12

# Match the category panels without importing their dataset or model dependencies.
INK, MUTED = "#192532", "#475e6d"
HEADING = {"weight": "bold", "stretch": "expanded"}
METRICS = (
    ("Node F1", "Node F1 (%)", "o", "#91b5b7"),
    ("Edge F1", "Edge F1 (%)", "^", "#458789"),
    ("Per-trace checks", "Per-trace check agreement (%)", "s", "#154e57"),
)


def read_rows(name):
    with (DATA / name).open(encoding="utf-8") as stream:
        return {row["Environment"]: row for row in csv.DictReader(stream)}


def label(ax, x, y, text, *, size=7.4, color=INK, ha="center", **kwargs):
    ax.text(x, y, text, ha=ha, va="center", size=size, color=color, **kwargs)


def marker(ax, x, y, index):
    _, _, shape, color = METRICS[index]
    ax.plot(
        x,
        y,
        marker=shape,
        ms=4.7,
        color=color,
        mec="white",
        mew=0.4,
        ls="none",
        zorder=3,
    )


def headings(ax):
    label(ax, 3, 6, "Environment", ha="left", color=MUTED)
    label(ax, 107, 6, "Labeled", color=MUTED)
    label(ax, 141, 6, "Paired", color=MUTED)
    for i, x in enumerate((GUIDE_LEFT, 207, 244)):
        marker(ax, x, 6, i)
        label(ax, x + 5, 6, METRICS[i][0], ha="left", size=7.1)


def score_row(ax, y, row, scale):
    if not any(row[key] for _, key, _, _ in METRICS):
        label(
            ax,
            GUIDE_LEFT + GUIDE_WIDTH / 2,
            y,
            "No matching Mini graphs",
            color=MUTED,
            size=7,
        )
        return

    ax.plot(
        [GUIDE_LEFT, GUIDE_LEFT + GUIDE_WIDTH],
        [y, y],
        color="#cedbde",
        lw=0.65,
        solid_capstyle="butt",
    )
    for fraction in scale.values():
        x = GUIDE_LEFT + GUIDE_WIDTH * fraction
        ax.plot([x, x], [y - 2, y + 2], color="#b7c8ca", lw=0.5)

    # Offset the three markers vertically so close values remain distinguishable.
    for i, (_, key, _, _) in enumerate(METRICS):
        value = float(row[key])
        if not 0 <= value <= 100:
            raise ValueError(f"{key} must be a percentage")
        fraction = (value - min(scale)) / (100 - min(scale))
        marker(ax, GUIDE_LEFT + GUIDE_WIDTH * fraction, y + (i - 1) * 4.5, i)


def draw():
    scores = read_rows("agreement.csv")
    coverage = read_rows("coverage.csv")
    if set(scores) != {*coverage, "Overall"}:
        raise ValueError(
            "Coverage and score tables must describe the same environments"
        )
    counts = {
        name: (int(row["Human graphs"]), int(row["Paired graphs"]))
        for name, row in coverage.items()
    }
    counts["Overall"] = tuple(map(sum, zip(*counts.values(), strict=True)))

    values = (
        float(row[key])
        for row in scores.values()
        for _, key, _, _ in METRICS
        if row[key]
    )
    low = 50 if all(value >= 50 for value in values) else 0
    scale = {low + i * ((100 - low) // 5): i / 5 for i in range(6)}

    lama.get_style("main")
    mpl.rcParams.update(
        {
            "font.size": 6.25,
            "svg.fonttype": "none",
            "svg.hashsalt": "corral-mini",
            "pdf.fonttype": 42,
            "lines.scale_dashes": False,
        }
    )
    # Coordinates are in points, with the origin at top left.
    total_y = FIRST_ROW + STEP * len(coverage) + 5
    height = total_y + 21
    fig = plt.figure(figsize=(WIDTH / 72, height / 72), dpi=144)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
    ax.set_axis_off()
    ax.set_gid("agreement")
    headings(ax)
    for i, (name, (n, paired)) in enumerate(counts.items()):
        overall = name == "Overall"
        y = total_y if overall else FIRST_ROW + STEP * i
        label(ax, 3, y, name, ha="left", size=7.7, **HEADING)
        for x, count in zip((107, 141), (n, paired), strict=True):
            label(ax, x, y, str(count), **(HEADING if overall else {}))
        score_row(ax, y, scores[name], scale)
    for tick, fraction in scale.items():
        x = GUIDE_LEFT + GUIDE_WIDTH * fraction
        label(ax, x, total_y + 15, f"{tick}%", size=6.8, color=MUTED)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--paper-dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context():
        fig = draw()
        svg = StringIO()
        fig.savefig(
            svg,
            format="svg",
            metadata={
                "Date": None,
                "Creator": "Corral Mini · Matplotlib",
            },
        )
        lines = (line.rstrip() for line in svg.getvalue().splitlines())
        (args.output_dir / "agreement.svg").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        pdf = args.output_dir / "human_agreement.pdf"
        save_pdf(
            fig,
            pdf,
            {
                "Title": "Agreement between human and automated annotations",
                "Creator": "Corral Mini · Matplotlib",
            },
        )
        plt.close(fig)
    if args.paper_dir is not None:
        destination = args.paper_dir / "figures/appendix"
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(pdf, destination / pdf.name)
