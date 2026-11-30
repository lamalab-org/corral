"""Compare Opus 4.7 Pass@5 across four scaffolds."""

import argparse
import csv
import logging
from collections import defaultdict
from pathlib import Path
from statistics import mean

import lama_aesthetics as lama
import matplotlib.pyplot as plt
from common import DATA_CSV, output_path, save

SCAFFOLDS = {
    "claude-code": "Native coding",
    "react": "ReAct",
    "ai-scientist": "AI Scientist",
    "denario": "Denario",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_CSV)
    args = parser.parse_args()
    levels = defaultdict(dict)
    with args.data.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["model"] == "claude-opus-4-7" and row["agent"] in SCAFFOLDS:
                levels[row["environment"], row["agent"]][row["level"]] = float(
                    row["pass_at_5"]
                )

    scores = {}
    for environment in sorted({environment for environment, _ in levels}):
        groups = [levels.get((environment, agent), {}) for agent in SCAFFOLDS]
        if len(groups[0]) == 2 and all(
            group.keys() == groups[0].keys() for group in groups
        ):
            scores[environment] = [100 * mean(group.values()) for group in groups]

    average = [mean(values) for values in zip(*scores.values(), strict=True)]
    series = (
        (
            "Spectroscopy",
            scores["spectra_elucidation"],
            "#3F6073",
            "o",
            "-",
            True,
            6,
            9,
        ),
        (
            f"{len(scores)}-environment mean",
            average,
            "#46505B",
            "o",
            "--",
            False,
            -6,
            9,
        ),
        ("Wet lab", scores["wetlab"], "#8A2747", "s", "-", False, 0, -10),
    )
    lama.get_style("main")
    fig, ax = plt.subplots(figsize=(lama.TWO_COL_WIDTH, 2.85))
    columns = range(len(SCAFFOLDS))
    for column in columns:
        ax.axvline(column, color="#D6DEE3", lw=0.8, zorder=0)
    for (
        label,
        values,
        color,
        marker,
        linestyle,
        filled,
        first_label_y,
        middle_label_y,
    ) in series:
        ax.plot(
            columns,
            values,
            color=color,
            linestyle=linestyle,
            lw=1.45,
            marker=marker,
            markersize=5,
            markerfacecolor=color if filled else "white",
            markeredgewidth=1,
        )
        for column, score in enumerate(values):
            if column == 0:
                offset, align = (-8, first_label_y), "right"
            elif column == len(SCAFFOLDS) - 1:
                offset, align = (8, 0), "left"
            else:
                offset, align = (0, middle_label_y), "center"
            ax.annotate(
                f"{score:.1f}%"
                + (f"  {label}" if column == len(SCAFFOLDS) - 1 else ""),
                (column, score),
                xytext=offset,
                textcoords="offset points",
                ha=align,
                va="center",
                color=color,
                fontsize=8,
            )

    ax.set_title("Pass@5 · Claude Opus 4.7", loc="left", fontsize=11, pad=10)
    ax.set_xticks(columns, SCAFFOLDS.values(), fontsize=9, fontweight="bold")
    ax.tick_params(axis="x", length=0, pad=9)
    ax.set_xlim(-0.15, 3.08)
    low, high = (
        min(min(values) for _, values, *_ in series),
        max(max(values) for _, values, *_ in series),
    )
    ax.set_ylim(max(0, low - 10), min(100, high + 10))
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    fig.subplots_adjust(left=0.13, right=0.75, top=0.83, bottom=0.18)
    save(fig, output_path("pass_at_5_scaffold_slopes"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
