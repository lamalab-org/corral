"""Compare Mini v2 research agents with the best Opus 4.7 coding scaffold."""

import argparse
import csv
import logging
from collections import defaultdict
from pathlib import Path
from statistics import mean

import lama_aesthetics as lama
import matplotlib.pyplot as plt
from common import CSV_METRICS, DATA_CSV, ENVIRONMENTS, METRICS, output_path, save


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_CSV)
    args = parser.parse_args()
    with args.data.open(newline="") as handle:
        runs = defaultdict(list)
        for row in csv.DictReader(handle):
            runs[row["agent"], row["model"], row["environment"]].append(row)

    styles = {
        (("ai-scientist",), "claude-opus-4-7"): (
            "AI Scientist · Opus 4.7",
            "#437B93",
            "o",
            -0.22,
        ),
        (("ai-scientist",), "claude-opus-5-5"): (
            "AI Scientist · Opus 5.5",
            "#437B93",
            "D",
            -0.22,
        ),
        (("denario",), "claude-opus-4-7"): (
            "Denario · Opus 4.7",
            "#AA5476",
            "s",
            0.0,
        ),
        (("claude-code", "react"), "claude-opus-4-7"): (
            "Best of Claude Code / ReAct · Opus 4.7",
            "#52643A",
            "^",
            0.22,
        ),
    }
    lama.get_style("main")
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(lama.TWO_COL_WIDTH, 4))
    for ax, (metric, label) in zip(axes, METRICS.items(), strict=True):
        score_column = CSV_METRICS[metric]
        for (agents, model), (name, color, marker, offset) in styles.items():
            points = []
            for i, environment in enumerate(ENVIRONMENTS):
                groups = [runs.get((agent, model, environment)) for agent in agents]
                if all(groups):
                    score = max(
                        mean(float(row[score_column]) for row in group)
                        for group in groups
                    )
                    points.append((100 * score, i + offset))
            if points:
                scores, positions = zip(*points, strict=True)
                ax.scatter(
                    scores, positions, color=color, marker=marker, s=26, label=name
                )
        ax.set_title(label)
        ax.set_xlim(-4, 104)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

    axes[0].set_yticks(range(len(ENVIRONMENTS)), list(ENVIRONMENTS.values()))
    axes[0].set_ylim(len(ENVIRONMENTS) - 0.5, -0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.25, right=0.98, top=0.90, bottom=0.22, wspace=0.2)
    save(fig, output_path("research_agents"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
