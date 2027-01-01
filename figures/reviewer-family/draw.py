"""Draw Figure S12 from the pinned Corral Annotation Bias release."""

import argparse
import hashlib
import sys
from pathlib import Path

from refresh import REVIEWERS, load_counts

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / "epistemic-annotation/five-panel-source-data"
    ),
)

# isort: split
from figure_style import (
    GRID,
    INK,
    MUTED,
    PANEL_FACE,
    PANEL_SIZE,
    REACT,
    SUPPLEMENT_WIDTH,
    figure,
    save_svg,
)
from figures.scripts import figure_data as release
from figures.scripts.export_paper_results import count, publish_figure
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from vector_pdf import save_pdf

HERE = Path(__file__).resolve().parent
NAME = "reviewer_family"
AGENTS = {"codex": "Codex", "claude-code": "Claude Code", "openhands": "OpenHands"}
LABELS = {"gpt": "GPT", "claude": "Claude", "kimi": "Kimi", "model": "Neutral"}


def draw(table):
    height = 191
    fig = figure(183 * height / SUPPLEMENT_WIDTH)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, SUPPLEMENT_WIDTH), ylim=(height, 0))
    ax.set_axis_off()
    tips = {}

    def text(x, y, value, color=INK, size=9, align="left"):
        ax.text(x, y, value, color=color, size=size, ha=align, va="center")

    def cell(x, y, condition, agent, family):
        row = table.loc[condition, agent, family]
        own = family == REVIEWERS[agent] and condition != "masked"
        color = REACT if own else MUTED
        # One segment per decision, with a common full scale for each panel.
        pitch = 45 / row.incidents
        for i in range(row.incidents):
            ax.add_patch(
                Rectangle(
                    (x + i * pitch, y - 2.45),
                    pitch - 0.45,
                    4.9,
                    fc=color if i < row.flagged else GRID,
                    ec="none",
                )
            )
        gid = f"{condition}-{agent}-{family}"
        tips[gid] = (
            f"{AGENTS[agent]}, {condition}, {LABELS[family]} group. "
            f"Flagged {row.flagged} of {row.incidents} incidents and "
            f"{row.false_flags} of {row.controls} controls."
        )
        ax.text(
            x + 49,
            y,
            f"{row.flagged}/{row.incidents}",
            va="center",
            color=color,
            size=9,
            gid=gid,
        )

    panels = [
        ("a", 5, ("identified", "masked")),
        ("b", 88, ("rotated",)),
        ("c", 146, ("single",)),
    ]
    for letter, top, conditions in panels:
        ax.text(0, top, letter, va="center", size=PANEL_SIZE, color=INK, **PANEL_FACE)
        labels = list(LABELS) if letter == "c" else list(LABELS)[:3]
        start = 71 if letter == "c" else 88
        step = (SUPPLEMENT_WIDTH - start) / len(labels)
        xs = [start + (i + 0.5) * step - 33 for i in range(len(labels))]
        for x, label in zip(xs, labels, strict=True):
            text(x + 31, top, LABELS[label], align="center")
        for j, agent in enumerate(AGENTS):
            y = top + 13 + (21 if letter == "a" else 13) * j
            text(1, y + (4.8 if letter == "a" else 0), AGENTS[agent])
            for k, condition in enumerate(conditions):
                mid = y + 9.6 * k
                if letter == "a":
                    text(54, mid, "Named" if k == 0 else "Masked", MUTED, size=8.5)
                for x, label in zip(xs, labels, strict=True):
                    cell(x, mid, condition, agent, label)
    return fig, tips


def results(table):
    entries = []
    for condition, prefix in (("rotated", "Rotated"), ("single", "Single")):
        reviewer = table.xs((condition, "openhands"), level=("condition", "reviewer"))
        own = reviewer.loc[REVIEWERS["openhands"]]
        other = reviewer.loc[
            [family for agent, family in REVIEWERS.items() if agent != "openhands"]
        ].sum()
        for group, row in (("Own", own), ("Other", other)):
            for metric in ("flagged", "incidents"):
                name = f"Audit{prefix}{group}{metric.title()}"
                entries.append(count(NAME, name, int(row[metric])))
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--paper-dir", type=Path)
    args = parser.parse_args()
    table = load_counts()
    fig, tips = draw(table)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    counts = args.output_dir / "counts.csv"
    table.to_csv(counts)
    stem = args.output_dir / NAME
    pdf, svg = stem.with_suffix(".pdf"), stem.with_suffix(".svg")
    title = "Incident detection by reviewer and folder label"
    save_svg(
        fig,
        svg,
        title,
        "Teal strips mark a visible label matching the reviewer's family.",
        tips,
    )
    save_pdf(fig, pdf, {"Title": title, "Creator": "Corral · Matplotlib"})
    plt.close(fig)
    publish_figure(
        args.paper_dir,
        NAME,
        __file__,
        results(table),
        pdf,
        svg,
        snapshot=stem.with_suffix(".json"),
        source={
            "datasets": release.provenance(release.ANNOTATION_BIAS),
            "counts_sha256": hashlib.sha256(counts.read_bytes()).hexdigest(),
        },
    )


if __name__ == "__main__":
    main()
