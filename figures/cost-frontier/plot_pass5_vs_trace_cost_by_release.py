"""Plot Pass^5 against mean token cost per trace for each model release.

Each point uses the highest-scoring agent for that release on 42 Corral Mini v2
tasks across seven environments. With --average-agents, both coordinates are
means across all agents that completed those tasks for the release. Rings mark
Pareto-optimal releases. The dashed line shows the highest Pass^5 available
at each per-trace budget.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt

FAMILIES = {
    "Claude Opus": ("#AC4F2C", "s"),
    "GPT": ("#116D7B", "o"),
    "Kimi": ("#7052A0", "^"),
}


def plot_budget_frontier(ax, best, xmax, **style):
    frontier = best[best.pareto].sort_values("mean_usd_per_trace")
    # At larger budgets the last observed frontier release remains affordable.
    ax.step(
        [*frontier.mean_usd_per_trace, xmax],
        [*(100 * frontier.pass_hat_5), 100 * frontier.pass_hat_5.iloc[-1]],
        where="post",
        **style,
    )
    return frontier


def save_supplementary_figure(points, path, *, compare_to=None):
    import lama_aesthetics as lama

    with mpl.rc_context():
        lama.get_style("main")
        mpl.rcParams["mathtext.default"] = "regular"
        fig, ax = plt.subplots(
            figsize=(lama.TWO_COL_WIDTH, lama.TWO_COL_HEIGHT), layout="constrained"
        )
        cost = points.mean_usd_per_trace
        score = 100 * points.pass_hat_5
        bounds = points if compare_to is None else pd.concat([points, compare_to])
        lama.range_frame(
            ax, bounds.mean_usd_per_trace, 100 * bounds.pass_hat_5, pad=0.02
        )
        edge = mpl.rcParams["axes.edgecolor"]
        plot_budget_frontier(
            ax, points, ax.get_xticks()[-1], color=edge, ls="--", zorder=1
        )
        palette = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
        # Orange squares, blue circles and purple triangles keep the families distinct.
        for (family, (_, marker)), color in zip(
            FAMILIES.items(), (palette[2], palette[0], palette[4]), strict=True
        ):
            mask = points.family.eq(family)
            ax.scatter(
                cost[mask], score[mask], marker=marker, s=24, color=color, zorder=3
            )
        ax.scatter(
            cost[points.pareto],
            score[points.pareto],
            s=68,
            facecolors="none",
            edgecolors=palette[5],
            linewidths=0.7,
            zorder=4,
        )
        offsets = {
            "kimi-k2.5": (-1, 13),
            "kimi-k2-0905": (6, -2),
            "kimi-k3.1-pro": (6, -5),
            "gpt-5-2025-08-07": (-2, 15),
            "gpt-6.1-sol": (-7, 1),
            "claude-opus-5-5": (-6, -5),
        }
        if compare_to is not None:
            offsets.update(
                {
                    "kimi-k2.5": (-4, 16),
                    "kimi-k2-0905": (7, -4),
                    "kimi-k3.1-pro": (6, 8),
                    "gpt-5-2025-08-07": (7, 8),
                    "gpt-5.6-sol": (-7, 1),
                    "claude-opus-5-5": (6, 5),
                    "claude-opus-4-7": (-6, 5),
                }
            )
        for row in points.itertuples():
            dx, dy = offsets.get(row.model, (6, 6))
            label = f"Claude {row.label}" if row.family == "Claude Opus" else row.label
            ax.annotate(
                label,
                (row.mean_usd_per_trace, 100 * row.pass_hat_5),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="right" if dx < 0 else "left",
                va="center",
                fontsize=9,
                color=palette[5],
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4},
                arrowprops={"arrowstyle": "-", "color": edge, "lw": 0.5, "shrinkB": 4}
                if row.model == "kimi-k2.5"
                else None,
            )
        ylabel = (
            r"Pass$^5$ (%)"
            if compare_to is None
            else r"Mean Pass$^5$ across agents (%)"
        )
        ax.set(xlabel="Average cost per trace (USD)", ylabel=ylabel)
        fig.savefig(path)
        plt.close(fig)


def frontier_points():
    """Return both series on the shared seven-environment task set."""
    directory = Path(__file__).resolve().parent
    results = pd.read_csv(directory / "agent_results.csv")
    selected = results[results.cohort.eq("mini-v2-shared-seven") & results.selected]
    return selected, pd.read_csv(directory / "average-across-agents.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--average-agents",
        action="store_true",
        help="Draw the equal-weight agent averages",
    )
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    selected, means = frontier_points()
    if args.average_agents:
        save_supplementary_figure(
            means, directory / "average-across-agents.pdf", compare_to=selected
        )
    else:
        save_supplementary_figure(
            selected, directory / "pass5-vs-trace-cost-best-agent-per-release.pdf"
        )


if __name__ == "__main__":
    main()
