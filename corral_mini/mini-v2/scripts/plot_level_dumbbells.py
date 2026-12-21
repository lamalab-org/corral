"""Compare Pass@5 and Pass⁵ across the two Mini v2 levels in each environment."""

from __future__ import annotations

import argparse
import csv
import logging
from collections import defaultdict
from pathlib import Path
from statistics import mean

import lama_aesthetics as lama
import matplotlib.pyplot as plt
from common import (
    CSV_METRICS,
    DATA_CSV,
    ENVIRONMENTS,
    FAMILIES,
    GENERATIONS,
    METRICS,
    PANELS,
    TAXONOMY_LABELS,
    output_path,
    save,
)
from matplotlib.lines import Line2D

SCAFFOLD_COLORS = {"Native agents": "#331E38", "ReAct": "#4E858A"}
PLOT_METRICS = ("pass_at_k", "pass_hat_k")


def level_scores(path: Path, metric: str) -> tuple[dict, dict]:
    """Keep levels separate and give each of the three model families equal weight."""
    observed_levels = defaultdict(set)
    with path.open(newline="") as stream:
        runs = {}
        for row in csv.DictReader(stream):
            if row["panel"] not in PANELS:
                continue
            environment, level = row["environment"], int(row["level"])
            key = environment, row["agent"], row["model"], level
            score = float(row[CSV_METRICS[metric]])
            if key in runs or not 0 <= score <= 1:
                raise ValueError(f"Duplicate or invalid {metric} result for {key}")
            runs[key] = score
            observed_levels[environment].add(level)

    level_ids = {env: sorted(observed_levels[env]) for env in ENVIRONMENTS}
    for env, levels in level_ids.items():
        if len(levels) != 2:
            raise ValueError(f"Expected two levels for {env}, got {levels}")

    scores = {}
    for generation in range(len(GENERATIONS)):
        for environment in ENVIRONMENTS:
            for panel in PANELS:
                levels = []
                for level in level_ids[environment]:
                    keys = [
                        (
                            environment,
                            family["native"] if panel == "Native agents" else "react",
                            family["models"][generation],
                            level,
                        )
                        for family in FAMILIES.values()
                    ]
                    missing = [key for key in keys if key not in runs]
                    if missing:
                        raise ValueError(f"Missing {metric} results for {missing}")
                    levels.append(100 * mean(runs[key] for key in keys))
                scores[generation, environment, panel] = tuple(levels)
    return scores, level_ids


def plot(scores: dict, level_ids: dict, metric: str):
    lama.get_style("main")
    fig, axes = plt.subplots(
        1,
        len(GENERATIONS),
        sharex=True,
        sharey=True,
        figsize=(lama.TWO_COL_WIDTH, 4.55),
    )
    for generation, (ax, title) in enumerate(zip(axes, GENERATIONS, strict=True)):
        for index, environment in enumerate(ENVIRONMENTS):
            if index % 2:
                ax.axhspan(index - 0.5, index + 0.5, color="#F6F5F8", zorder=0)
            for (panel, color), offset in zip(
                SCAFFOLD_COLORS.items(), (-0.18, 0.18), strict=True
            ):
                first, second = scores[generation, environment, panel]
                y = index + offset
                ax.hlines(y, first, second, color=color, alpha=0.56, lw=1.15, zorder=2)
                ax.scatter(
                    first,
                    y,
                    s=22,
                    facecolor="white",
                    edgecolor=color,
                    lw=0.95,
                    zorder=3,
                )
                ax.scatter(second, y, s=11, color=color, edgecolor="none", zorder=4)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlim(-4, 104)
        ax.set_ylim(len(ENVIRONMENTS) - 0.5, -0.5)
        ax.grid(axis="x", color="#E4E2E9", linewidth=0.6)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="both", length=0, labelsize=8, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    labels = []
    for env in ENVIRONMENTS:
        name = TAXONOMY_LABELS[env].replace("\n", " ")
        lower, higher = level_ids[env]
        if (lower, higher) != (1, 2):
            name += f"  (L{lower}/L{higher})"
        labels.append(name)
    axes[0].set_yticks(range(len(labels)), labels)
    fig.supxlabel(METRICS[metric], y=0.113, fontsize=9, x=0.59)
    level_handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=4.8,
            markerfacecolor="white",
            markeredgecolor="#414149",
            label="Lower level",
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=3.5,
            color="#414149",
            label="Higher level",
        ),
    ]
    scaffold_handles = [
        Line2D([], [], color=color, lw=1.6, label=PANELS[panel])
        for panel, color in SCAFFOLD_COLORS.items()
    ]
    fig.legend(
        handles=level_handles + scaffold_handles,
        loc="lower center",
        bbox_to_anchor=(0.59, 0.022),
        ncol=4,
        frameon=False,
        fontsize=8,
    )
    fig.subplots_adjust(left=0.23, right=0.99, bottom=0.22, top=0.9, wspace=0.13)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_CSV)
    args = parser.parse_args()
    for metric in PLOT_METRICS:
        fig = plot(*level_scores(args.data, metric), metric)
        output = output_path(f"{CSV_METRICS[metric]}_level_dumbbells")
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output.with_suffix(".pdf"))
        save(fig, output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
