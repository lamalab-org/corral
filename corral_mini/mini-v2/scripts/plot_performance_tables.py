"""Compare Corral-Mini model and scaffold combinations by environment."""

import argparse
import csv
import logging
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean

import lama_aesthetics as lama
import matplotlib.pyplot as plt
import numpy as np
from common import (
    DATA_CSV,
    FAMILIES,
    RESEARCH_AGENTS,
    TAXONOMY,
    TAXONOMY_LABELS,
    output_path,
    save,
)
from matplotlib.colors import LinearSegmentedColormap

AGENTS = {
    "react": "ReAct",
    "codex": "Codex",
    "claude-code": "Claude Code",
    "openhands": "OpenHands",
    **RESEARCH_AGENTS,
}
ENV_ORDER = tuple(env for _, environments in TAXONOMY for env in environments)
METRICS = {
    "pass_at_5": "Pass@5 · At least one success in five",
    "pass_pow_5": "Pass$^5$ · All five successful",
}
INK = "#000500"
MUTED = "#52566A"
NO_RUN = "\N{EN DASH}"


def load_scores(path: Path):
    with path.open(newline="") as stream:
        runs = list(csv.DictReader(stream))
    levels = defaultdict(list)
    labels = {}
    for run in runs:
        model, agent, environment = (
            run[key] for key in ("model", "agent", "environment")
        )
        if (model, agent) == ("claude-opus-5-5", "ai-scientist"):
            continue
        levels[model, agent, environment].append(run)
        labels[model] = run["model_label"]

    model_order = [model for family in FAMILIES.values() for model in family["models"]]
    systems = sorted(
        {(model, agent) for model, agent, _ in levels},
        key=lambda pair: (model_order.index(pair[0]), list(AGENTS).index(pair[1])),
    )
    row_indices = {system: row for row, system in enumerate(systems)}
    column_indices = {environment: col for col, environment in enumerate(ENV_ORDER)}
    scores = {
        metric: np.full((len(systems), len(ENV_ORDER)), np.nan) for metric in METRICS
    }
    for (model, agent, environment), observed in levels.items():
        if len(observed) != 2 or len({run["level"] for run in observed}) != 2:
            raise ValueError(f"Expected two levels for {environment}/{model}/{agent}")
        row, col = row_indices[model, agent], column_indices[environment]
        for metric, matrix in scores.items():
            matrix[row, col] = 100 * mean(float(run[metric]) for run in observed)
    return systems, labels, scores


def draw(systems, labels, scores, metric: str) -> None:
    fig, ax = plt.subplots(figsize=(lama.TWO_COL_WIDTH, 5.15), facecolor="white")
    fig.subplots_adjust(left=0.243, right=0.978, top=0.865, bottom=0.115)
    cmap = LinearSegmentedColormap.from_list(
        "mini_performance", ["#F8F7FE", "#D1D0EF", "#8886DA", "#3932A3"]
    )
    cmap.set_bad("#EDEDF0")
    matrix = ax.imshow(
        scores, aspect="auto", interpolation="none", cmap=cmap, vmin=0, vmax=100
    )
    for row, (_, agent) in enumerate(systems):
        ax.text(
            -0.02,
            row,
            AGENTS[agent],
            ha="right",
            va="center",
            transform=ax.get_yaxis_transform(),
            fontsize=7,
            color=INK,
        )
        for col, score in enumerate(scores[row]):
            missing = np.isnan(score)
            ax.text(
                col,
                row,
                NO_RUN if missing else f"{score:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color=MUTED if missing else ("white" if score >= 76 else INK),
            )

    for model, rows in groupby(enumerate(systems), key=lambda entry: entry[1][0]):
        positions = [position for position, _ in rows]
        ax.text(
            -0.29,
            mean(positions),
            labels[model],
            ha="left",
            va="center",
            transform=ax.get_yaxis_transform(),
            fontsize=7,
            color=INK,
        )
        if positions[0]:
            ax.axhline(positions[0] - 0.5, color="white", lw=1.6)

    names = [TAXONOMY_LABELS[env] for env in ENV_ORDER]
    names[ENV_ORDER.index("afm")] = "AFM"
    names[ENV_ORDER.index("retrosynthesis")] = "Retro-\nsynthesis"
    ax.set_xticks(range(len(ENV_ORDER)), names)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=5, labelsize=6.5, colors=INK)
    ax.set_yticks([])
    ax.set_xticks(np.arange(len(ENV_ORDER) - 1) + 0.5, minor=True)
    ax.set_yticks(np.arange(len(systems) - 1) + 0.5, minor=True)
    ax.grid(which="major", visible=False)
    ax.grid(which="minor", color="white", linewidth=0.55)
    ax.tick_params(which="minor", length=0)
    ax.spines[:].set_visible(False)

    fig.text(0.03, 0.96, METRICS[metric], fontsize=10, fontweight="bold", color=INK)
    fig.text(0.978, 0.96, "Corral-Mini", ha="right", fontsize=8, color=MUTED)
    fig.text(0.03, 0.896, "Model", fontsize=7, color=MUTED)
    fig.text(0.228, 0.896, "Scaffold", ha="right", fontsize=7, color=MUTED)
    fig.text(0.243, 0.053, f"{NO_RUN}  No run", fontsize=6.5, color=MUTED)
    color_ax = fig.add_axes((0.58, 0.055, 0.34, 0.015))
    colorbar = fig.colorbar(
        matrix,
        cax=color_ax,
        orientation="horizontal",
        ticks=[0, 25, 50, 75, 100],
        format="{x:.0f}%",
    )
    colorbar.ax.tick_params(which="major", labelsize=6.5, length=2, colors=MUTED)
    colorbar.ax.minorticks_off()
    colorbar.outline.set_visible(False)
    save(fig, output_path(f"{metric}_performance_table"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_CSV)
    args = parser.parse_args()
    systems, labels, scores = load_scores(args.data)
    lama.get_style("main")
    for metric, matrix in scores.items():
        draw(systems, labels, matrix, metric)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
