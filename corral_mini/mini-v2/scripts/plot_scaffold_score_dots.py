"""Compare selected Mini v2 scaffolds with one score per environment."""

import argparse
import csv
import logging
from collections import defaultdict
from pathlib import Path
from statistics import mean

import lama_aesthetics as lama
import matplotlib.pyplot as plt
from common import DATA_CSV, FAMILIES, TAXONOMY, TAXONOMY_LABELS, output_path, save
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

MODELS = {
    "Claude": ("claude-opus-5-5", "Opus 5.5", "#C8553D"),
    "OpenAI": ("gpt-5.6-sol", "GPT-5.6 Sol", "#588B8B"),
    "Kimi": ("kimi-k3.1-pro", "Kimi K3.1 Pro", "#473BF0"),
}
MARKERS = {
    "ReAct": "o",
    "Native coding": "^",
    "AI Scientist": "s",
    "Denario": "D",
}
METRICS = (
    ("pass_at_5", "At least one correct in five"),
    ("pass_pow_5", "All five correct"),
)
ENV_ORDER = tuple(env for _, environments in TAXONOMY for env in environments)
INK = "#000500"
GRID = "#ACADBC"
HIGHLIGHT = "#9B9ECE"


def load_runs(path: Path) -> dict:
    runs = defaultdict(list)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            runs[row["environment"], row["model"], row["agent"]].append(row)
    return runs


def draw_scores(ax, runs: dict, metric: str, *, mean_line: bool = False) -> None:
    for boundary in range(1, len(ENV_ORDER)):
        ax.axvline(boundary - 0.5, color=GRID, alpha=0.45, lw=0.6, zorder=0)
    for score in (0, 50, 100):
        ax.axhline(score, color=GRID, lw=0.65, ls=":" if score == 50 else "-", zorder=0)

    for index, environment in enumerate(ENV_ORDER):
        systems = []
        scores = []
        for family, (model, _, color) in MODELS.items():
            systems.extend(
                [
                    (model, "react", "ReAct", color),
                    (model, FAMILIES[family]["native"], "Native coding", color),
                ]
            )
            if family == "Claude":
                scientist = (
                    "claude-opus-5-5" if environment == "afm" else "claude-opus-4-7"
                )
                systems.append((scientist, "ai-scientist", "AI Scientist", color))
                systems.append(("claude-opus-4-7", "denario", "Denario", color))
        for slot, (model, agent, scaffold, color) in enumerate(systems):
            levels = runs.get((environment, model, agent), [])
            if not levels and agent == "denario":
                continue
            if len(levels) != 2 or len({row["level"] for row in levels}) != 2:
                raise ValueError(
                    f"Expected two levels for {environment}/{model}/{agent}"
                )
            score = 100 * mean(float(row[metric]) for row in levels)
            scores.append(score)
            ax.scatter(
                index + (slot - (len(systems) - 1) / 2) * 0.11,
                score,
                marker=MARKERS[scaffold],
                s=17,
                color=color,
                linewidths=0,
                zorder=2,
            )
        if mean_line:
            ax.hlines(
                mean(scores),
                index - 0.43,
                index + 0.43,
                color="#6B7280",
                alpha=0.48,
                lw=1.0,
                zorder=-1,
            )
            continue
        above = sum(score > 50 for score in scores)
        below = sum(score < 50 for score in scores)
        if above != below:
            ax.add_patch(
                Rectangle(
                    (index - 0.5, 50 if above > below else 0),
                    width=1,
                    height=50,
                    facecolor=HIGHLIGHT,
                    edgecolor="none",
                    alpha=0.23,
                    zorder=-1,
                )
            )
    ax.spines[:].set_visible(False)
    ax.set_xlim(-0.5, len(ENV_ORDER) - 0.5)
    ax.set_ylim(-5, 105)
    ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
    ax.tick_params(axis="both", length=0, labelsize=7.5, colors=INK)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_CSV)
    parser.add_argument(
        "--mean-line",
        action="store_true",
        help="Draw a horizontal mean line within each environment",
    )
    args = parser.parse_args()
    runs = load_runs(args.data)

    lama.get_style("main")
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(lama.TWO_COL_WIDTH, 3.35))
    fig.set_facecolor("white")
    fig.subplots_adjust(left=0.065, right=0.987, top=0.889, bottom=0.28, hspace=0.49)

    for ax, (metric, title) in zip(axes, METRICS, strict=True):
        ax.set_facecolor("white")
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold", color=INK, pad=5)
        draw_scores(ax, runs, metric, mean_line=args.mean_line)
    axes[-1].set_xticks(range(len(ENV_ORDER)), [TAXONOMY_LABELS[e] for e in ENV_ORDER])
    axes[0].set_title(
        (
            "Mini v2 · horizontal lines show environment means"
            if args.mean_line
            else "Mini v2 · shading marks the half with more scores"
        ),
        loc="right",
        fontsize=7.5,
        color=INK,
        pad=5,
    )

    fig.legend(
        handles=[
            Patch(color=color, label=label) for _, label, color in MODELS.values()
        ],
        loc="lower left",
        bbox_to_anchor=(0.065, 0.083),
        ncol=len(MODELS),
        fontsize=7.5,
        frameon=False,
        handlelength=0.9,
        columnspacing=1.1,
        borderaxespad=0,
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                linestyle="none",
                marker=marker,
                markerfacecolor=INK,
                markeredgecolor=INK,
                markeredgewidth=0.85,
                markersize=4.2,
                label=label,
            )
            for label, marker in MARKERS.items()
        ],
        loc="lower right",
        bbox_to_anchor=(0.987, 0.083),
        ncol=len(MARKERS),
        fontsize=7.5,
        frameon=False,
        handlelength=0.9,
        columnspacing=1.1,
        borderaxespad=0,
    )
    fig.text(
        0.065,
        0.045,
        "AI Scientist and Denario use Opus 4.7. On AFM, AI Scientist uses Opus 5.5 and Denario has no run.",
        color=INK,
        fontsize=5.5,
    )
    suffix = (
        "scaffold_score_dots_mean_line" if args.mean_line else "scaffold_score_dots"
    )
    save(fig, output_path(suffix))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
