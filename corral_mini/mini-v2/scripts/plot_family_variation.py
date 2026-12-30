"""One-column comparison of score variation across environments vs agents per family.

For each model family:
- across environments: each agent's SD over environments (one value per agent);
- across agents: each environment's SD over that family's agents (one value per
  environment).
Only ReAct and native coding agents are used, so every family is compared
over the same two scaffolds. Small dots are the individual SDs, the large marker is their mean.
"""

import argparse
import logging
from collections import defaultdict
from statistics import mean, pstdev

import lama_aesthetics as lama
import matplotlib.pyplot as plt
from common import COMPARISON_COLORS, DATA_CSV, output_path, save
from matplotlib.lines import Line2D
from plot_scaffold_score_dots import (
    GRID,
    INK,
    METRICS,
    MODELS,
    environment_points,
    load_runs,
)

SCAFFOLDS = ("ReAct", "Native coding")
KINDS = (
    ("environments", "Across environments (one SD per agent)", -0.17),
    ("agents", "Across agents (one SD per environment)", 0.17),
)


def family_spreads(environments, family_of_color: dict) -> dict:
    """Return {family: {"environments": [sd...], "agents": [sd...]}}."""
    per_agent = defaultdict(list)
    per_env = defaultdict(list)
    for index, points in enumerate(environments):
        for point in points:
            if point.scaffold not in SCAFFOLDS:
                continue
            family = family_of_color[point.color]
            per_agent[family, point.scaffold].append(point.score)
            per_env[family, index].append(point.score)
    spreads = defaultdict(lambda: {"environments": [], "agents": [], "by_scaffold": {}})
    for (family, scaffold), scores in per_agent.items():
        spreads[family]["environments"].append(pstdev(scores))
        spreads[family]["by_scaffold"][scaffold] = pstdev(scores)
    for (family, _), scores in per_env.items():
        if len(scores) > 1:
            spreads[family]["agents"].append(pstdev(scores))
    return spreads


def draw_cross(
    runs, models: dict, family_of_color: dict, metric: str, title: str
) -> None:
    """One figure per metric, one cross per family (dot = means, arms = ranges).

    x: mean over agents of each agent's SD across environments.
    y: mean over environments of the ReAct vs native coding SD within that environment.
    """
    fig, ax = plt.subplots(figsize=(lama.ONE_COL_WIDTH, 3.25))
    fig.set_facecolor("white")
    ax.set_facecolor("white")
    fig.subplots_adjust(left=0.2, right=0.96, top=0.91, bottom=0.3)
    spreads = family_spreads(environment_points(runs, metric, models), family_of_color)
    xs, ys = [], []
    for family, (_, _label, color) in models.items():
        across_env = spreads[family]["environments"]
        within_env = spreads[family]["agents"]
        x, y = mean(across_env), mean(within_env)
        xs.extend(across_env)
        ys.extend(within_env)
        arm = {"color": color, "lw": 1.1, "alpha": 0.7, "zorder": 2}
        ax.hlines(y, min(across_env), max(across_env), **arm)
        ax.vlines(x, min(within_env), max(within_env), **arm)
        ax.scatter(x, y, s=40, color=color, linewidths=0, zorder=3)
    # Same scale on both axes so a point of SD reads the same in either direction.
    upper = max(*xs, *ys)
    lama.range_frame(ax, [0, upper], [0, upper], pad=0.04)
    ax.set_aspect("equal")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK)
    ax.spines[["left", "bottom"]].set_linewidth(0.6)
    ax.tick_params(axis="both", labelsize=7, colors=INK)
    ax.set_xlabel(
        "Variation across environments\n(SD of one agent over environments, pp)",
        fontsize=6.5,
        color=INK,
        linespacing=1.1,
    )
    ax.set_ylabel(
        "ReAct vs native coding gap\n(SD within one environment, pp)",
        fontsize=6.5,
        color=INK,
        linespacing=1.1,
    )
    ax.set_title(title, loc="left", fontsize=8, fontweight="bold", color=INK, pad=6)
    fig.legend(
        handles=[
            Line2D(
                [], [], ls="none", marker="o", markersize=5, color=color, label=label
            )
            for _, label, color in models.values()
        ],
        loc="lower left",
        bbox_to_anchor=(0.02, 0.06),
        ncol=3,
        fontsize=6.2,
        frameon=False,
        handlelength=0.8,
        columnspacing=0.9,
        borderaxespad=0,
    )
    fig.text(
        0.02,
        0.012,
        "Dot: family mean over its two agents (x) and nine environments (y). Lines: range\n"
        "of those SDs. ReAct and native coding only; scores averaged over both levels.",
        fontsize=4.8,
        color=INK,
        linespacing=1.1,
    )
    save(fig, output_path(f"family_variation_cross_{metric}"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DATA_CSV)
    parser.add_argument(
        "--cross",
        action="store_true",
        help="One scatter: x = spread across environments, y = spread across agents",
    )
    args = parser.parse_args()
    runs = load_runs(args.data)
    models = {
        family: (model, label, COMPARISON_COLORS[family])
        for family, (model, label, _) in MODELS.items()
    }
    family_of_color = {color: family for family, (_, _, color) in models.items()}
    families = list(models)

    lama.get_style("main")
    if args.cross:
        for metric, title in METRICS:
            draw_cross(runs, models, family_of_color, metric, title)
        return
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(lama.ONE_COL_WIDTH, 3.1))
    fig.set_facecolor("white")
    fig.subplots_adjust(left=0.25, right=0.97, top=0.92, bottom=0.25, hspace=0.42)

    upper = 0.0
    for ax, (metric, title) in zip(axes, METRICS, strict=True):
        spreads = family_spreads(
            environment_points(runs, metric, models), family_of_color
        )
        ax.set_facecolor("white")
        for row, family in enumerate(families):
            color = models[family][2]
            centers = []
            for kind, _, offset in KINDS:
                values = spreads[family][kind]
                upper = max(upper, *values)
                y = row + offset
                ax.scatter(
                    values,
                    [y] * len(values),
                    s=7,
                    color=color,
                    alpha=0.35,
                    linewidths=0,
                    zorder=2,
                )
                center = mean(values)
                centers.append((center, y))
                filled = kind == "environments"
                ax.scatter(
                    center,
                    y,
                    s=34,
                    marker="o",
                    facecolor=color if filled else "white",
                    edgecolor=color,
                    linewidths=1.2,
                    zorder=3,
                )
            ax.plot(
                *zip(*centers, strict=False), color=color, lw=0.8, alpha=0.6, zorder=1
            )
        ax.set_yticks(range(len(families)), [models[f][1] for f in families])
        ax.set_ylim(len(families) - 0.5, -0.5)
        ax.set_title(title, loc="left", fontsize=8, fontweight="bold", color=INK, pad=4)
        ax.grid(axis="x", color=GRID, lw=0.5, alpha=0.6)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, labelsize=7, colors=INK)
    axes[-1].set_xlim(0, 5 * (int(upper) // 5 + 2))
    axes[-1].set_xlabel("Standard deviation (percentage points)", fontsize=7, color=INK)

    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                ls="none",
                marker="o",
                markersize=5,
                markerfacecolor=INK if kind == "environments" else "white",
                markeredgecolor=INK,
                markeredgewidth=1.1,
                label=label,
            )
            for kind, label, _ in KINDS
        ],
        loc="lower left",
        bbox_to_anchor=(0.02, 0.055),
        ncol=1,
        fontsize=6.5,
        frameon=False,
        handlelength=0.8,
        borderaxespad=0,
    )
    fig.text(
        0.02,
        0.015,
        "Agents: ReAct and native coding for each model. Large marker: mean SD;\n"
        "small dots: individual SDs. Scores averaged over both levels.",
        fontsize=4.8,
        color=INK,
        linespacing=1.1,
    )
    save(fig, output_path("family_variation_environments_vs_agents"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
