"""Compare selected Mini v2 scaffolds with one score per environment."""

import argparse
import csv
import logging
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import mean, pstdev
from typing import NamedTuple

import lama_aesthetics as lama
import matplotlib.pyplot as plt
from common import (
    COMPARISON_COLORS,
    DATA_CSV,
    FAMILIES,
    TAXONOMY,
    TAXONOMY_LABELS,
    output_path,
    save,
)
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
MEAN_COLOR = "#6B7280"


class ScorePoint(NamedTuple):
    offset: float
    score: float
    scaffold: str
    color: str
    model: str


def load_runs(path: Path) -> dict:
    runs = defaultdict(list)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            runs[row["environment"], row["model"], row["agent"]].append(row)
    return runs


def environment_points(runs: dict, metric: str, models: dict) -> list[list[ScorePoint]]:
    environments = []
    for environment in ENV_ORDER:
        systems = []
        for family, (model, _, color) in models.items():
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
        points = []
        for slot, (model, agent, scaffold, color) in enumerate(systems):
            levels = runs.get((environment, model, agent), [])
            if not levels and agent == "denario":
                continue
            if len(levels) != 2 or len({row["level"] for row in levels}) != 2:
                raise ValueError(
                    f"Expected two levels for {environment}/{model}/{agent}"
                )
            score = 100 * mean(float(row[metric]) for row in levels)
            offset = (slot - (len(systems) - 1) / 2) * 0.11
            points.append(ScorePoint(offset, score, scaffold, color, model))
        environments.append(points)
    return environments


def draw_scores(
    ax, environments: list[list[ScorePoint]], mode: str, limit: int
) -> None:
    for boundary in range(1, len(ENV_ORDER)):
        ax.axvline(boundary - 0.5, color=GRID, alpha=0.45, lw=0.6, zorder=0)
    relative = mode == "relative"
    ticks = list(range(-limit, limit + 1, 25)) if relative else [0, 50, 100]
    for tick in ticks:
        if relative and tick == 0:
            ax.axhline(0, color=MEAN_COLOR, alpha=0.48, lw=1.0, zorder=-1)
        else:
            linestyle = ":" if relative or tick == 50 else "-"
            ax.axhline(tick, color=GRID, lw=0.65, ls=linestyle, zorder=0)

    for index, points in enumerate(environments):
        scores = [point.score for point in points]
        with_mean = mode in ("mean_line", "variance")
        baseline = mean(scores) if relative or with_mean else 0
        for point in points:
            ax.scatter(
                index + point.offset,
                point.score - baseline if relative else point.score,
                marker=MARKERS[point.scaffold],
                s=17,
                color=point.color,
                linewidths=0,
                zorder=2,
            )
        if relative:
            by_model = defaultdict(list)
            for point in points:
                by_model[point.model].append(point)
            for group in by_model.values():
                if len(group) < 2:
                    continue
                ax.vlines(
                    index + mean(point.offset for point in group),
                    min(point.score for point in group) - baseline,
                    max(point.score for point in group) - baseline,
                    color=group[0].color,
                    alpha=0.58,
                    lw=1.1,
                    zorder=1,
                )
            continue
        if mode == "variance":
            spread = pstdev(scores)
            ax.add_patch(
                Rectangle(
                    (index - 0.43, max(baseline - spread, 0)),
                    width=0.86,
                    height=min(baseline + spread, 100) - max(baseline - spread, 0),
                    facecolor=MEAN_COLOR,
                    edgecolor="none",
                    alpha=0.13,
                    zorder=-2,
                )
            )
        if with_mean:
            ax.hlines(
                baseline,
                index - 0.43,
                index + 0.43,
                color=MEAN_COLOR,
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
    if relative:
        ax.set_ylim(-limit - 3, limit + 3)
        ax.set_yticks(ticks, [f"{tick:+d}" if tick else "0" for tick in ticks])
    else:
        ax.set_ylim(-5, 105)
        ax.set_yticks(ticks, [f"{tick}%" for tick in ticks])
    ax.tick_params(axis="both", length=0, labelsize=7.5, colors=INK)


def draw_agent_spread(ax, environments: list[list[ScorePoint]]) -> None:
    """Summarise each agent across environments: mean with a ±1 SD whisker."""
    by_agent = defaultdict(list)
    for points in environments:
        for point in points:
            by_agent[point.color, point.scaffold].append(point.score)
    for tick in (0, 50, 100):
        ax.axhline(tick, color=GRID, lw=0.65, ls=":" if tick == 50 else "-", zorder=0)
    for slot, ((color, scaffold), scores) in enumerate(by_agent.items()):
        center, spread = mean(scores), pstdev(scores)
        ax.vlines(
            slot,
            max(center - spread, 0),
            min(center + spread, 100),
            color=color,
            alpha=0.55,
            lw=1.3,
            zorder=1,
        )
        ax.scatter(
            slot,
            center,
            marker=MARKERS[scaffold],
            s=19,
            color=color,
            linewidths=0,
            zorder=2,
        )
    ax.spines[:].set_visible(False)
    ax.set_xlim(-0.8, len(by_agent) - 0.2)
    ax.set_ylim(-5, 105)
    ax.set_xticks([])
    ax.tick_params(axis="both", length=0, labelleft=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_CSV)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument(
        "--mean-line",
        dest="mode",
        action="store_const",
        const="mean_line",
        default="shaded",
        help="Draw a horizontal mean line within each environment",
    )
    variants.add_argument(
        "--relative-to-mean",
        dest="mode",
        action="store_const",
        const="relative",
        help="Plot percentage-point differences from each environment mean",
    )
    variants.add_argument(
        "--variance",
        dest="mode",
        action="store_const",
        const="variance",
        help="Mean line with ±1 SD across agents per environment, plus a "
        "margin showing each agent's mean ±1 SD across environments",
    )
    args = parser.parse_args()
    runs = load_runs(args.data)
    mode = args.mode
    models = MODELS
    if mode in ("mean_line", "variance"):
        models = {
            family: (model, label, COMPARISON_COLORS[family])
            for family, (model, label, _) in MODELS.items()
        }
    panels = [environment_points(runs, metric, models) for metric, _ in METRICS]
    order = list(range(len(ENV_ORDER)))
    if mode in ("mean_line", "variance"):
        pass_at_five, pass_all_five = panels
        gaps = [
            mean(point.score for point in at_least_one)
            - mean(point.score for point in all_five)
            for at_least_one, all_five in zip(pass_at_five, pass_all_five, strict=True)
        ]
        if mode == "variance":
            # Both panels share the x axis: rank by the agent SD averaged over metrics.
            spreads = [
                mean(pstdev(point.score for point in points) for points in metric)
                for metric in zip(pass_at_five, pass_all_five, strict=True)
            ]
            order.sort(key=spreads.__getitem__)
        else:
            order.sort(key=gaps.__getitem__)
        panels = [[panel[index] for index in order] for panel in panels]
    limit = 0
    if mode == "relative":
        max_deviation = 0.0
        for environments in panels:
            for points in environments:
                scores = [point.score for point in points]
                center = mean(scores)
                for score in scores:
                    max_deviation = max(max_deviation, abs(score - center))
        limit = 25 * max(1, ceil(max_deviation / 25))

    lama.get_style("main")
    if mode == "variance":
        fig, grid = plt.subplots(
            2,
            2,
            sharex="col",
            sharey="row",
            figsize=(lama.TWO_COL_WIDTH, 3.35),
            gridspec_kw={"width_ratios": (9, 1.25), "wspace": 0.05},
        )
        axes, margins = grid[:, 0], grid[:, 1]
    else:
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(lama.TWO_COL_WIDTH, 3.35))
        margins = None
    fig.set_facecolor("white")
    fig.subplots_adjust(left=0.065, right=0.987, top=0.889, bottom=0.28, hspace=0.49)

    for ax, (_, title), points in zip(axes, METRICS, panels, strict=True):
        ax.set_facecolor("white")
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold", color=INK, pad=5)
        draw_scores(ax, points, mode, limit)
    if margins is not None:
        for margin, points in zip(margins, panels, strict=True):
            margin.set_facecolor("white")
            draw_agent_spread(margin, points)
        for margin in margins:
            margin.set_title(
                "Agent mean ±1 SD\nacross environments",
                fontsize=6.5,
                color=INK,
                pad=3,
                linespacing=0.95,
            )
    axes[-1].set_xticks(
        range(len(order)), [TAXONOMY_LABELS[ENV_ORDER[index]] for index in order]
    )
    axes[0].set_title(
        {
            "relative": "Mini v2 · difference from environment mean (percentage points)",
            "mean_line": "Mini v2 · horizontal lines show environment means",
            "variance": "Mini v2 · line: environment mean · band: ±1 SD across agents",
            "shaded": "Mini v2 · shading marks the half with more scores",
        }[mode],
        loc="right",
        fontsize=7.5,
        color=INK,
        pad=5,
    )

    fig.legend(
        handles=[
            Patch(color=color, label=label) for _, label, color in models.values()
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
    note = "AI Scientist and Denario use Opus 4.7. On AFM, AI Scientist uses Opus 5.5 and Denario has no run."
    if mode == "variance":
        note += (
            " Bands and whiskers: ±1 population SD. Environments ordered by agent SD"
            " (mean of both panels), lowest first."
        )
    fig.text(
        0.065,
        0.045,
        note,
        color=INK,
        fontsize=5.5,
    )
    suffix = {
        "relative": "scaffold_score_dots_relative_to_mean",
        "mean_line": "scaffold_score_dots_mean_line",
        "variance": "scaffold_score_dots_variance",
        "shaded": "scaffold_score_dots",
    }[mode]
    save(fig, output_path(suffix))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
