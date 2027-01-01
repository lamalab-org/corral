"""Plot Pass^5 against mean token cost per trace for each model release.

Each point uses the highest-scoring Mini agent for that release on 54 tasks
across nine environments. With --average-agents, both coordinates are means
across that release's Mini agents. Both plots exclude the Epistemic scaffold. Rings mark
Pareto-optimal releases. The dashed line shows the highest Pass^5 available
at each per-trace budget.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from figures.scripts import figure_data as release
from figures.scripts.pass_metrics import pass_pow_k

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
                    "gpt-5.6-sol": (7, 1),
                    "claude-opus-5-5": (6, 8),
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
        fig.savefig(path, metadata={"CreationDate": None})
        plt.close(fig)


def pareto(points):
    """Mark releases not dominated on both price and pass rate."""
    return [
        not (
            (points.mean_usd_per_trace <= r.mean_usd_per_trace)
            & (points.pass_hat_5 >= r.pass_hat_5)
            & (
                (points.mean_usd_per_trace < r.mean_usd_per_trace)
                | (points.pass_hat_5 > r.pass_hat_5)
            )
        ).any()
        for r in points.itertuples()
    ]


def frontier_tables():
    data = pd.DataFrame(release.outcomes().values())
    data = data[data.study.eq("mini")]
    if len(data) != 5400 or data.agent.eq("epistemic").any():
        raise ValueError("Expected 5,400 Mini trials without the Epistemic scaffold")
    by = ["model", "agent"]
    tasks = data.groupby([*by, "environment", "level", "task_id"]).success.agg(
        ["size", "mean"]
    )
    if not tasks["size"].eq(5).all():
        raise ValueError("Expected five attempts per task")
    agents = data.groupby(by).agg(
        traces=("execution_id", "size"),
        input_tokens=("input_tokens", "sum"),
        output_tokens=("output_tokens", "sum"),
        mean_usd_per_trace=("estimated_cost_usd", "mean"),
    )
    agents["pass_hat_5"] = pass_pow_k(tasks["mean"]).groupby(level=by).mean()
    agents["tasks"] = tasks.groupby(level=by).size()
    if len(agents) != 20 or not agents.tasks.eq(54).all():
        raise ValueError("Missing or repeated agent tasks")
    models = pd.DataFrame(release.report_rows("models"))
    models["release_month"] = models.release_date.str[:7]
    models["family"] = (
        models.model.str.split("-")
        .str[0]
        .map({"gpt": "GPT", "kimi": "Kimi", "claude": "Claude Opus"})
    )
    models["label"] = models.label.replace("Kimi K2-0905", "Kimi K2")
    agents = agents.reset_index().merge(models, on="model", validate="many_to_one")
    agents["cohort"] = "mini-v2"
    agents["selected"] = ~agents.sort_values(
        ["pass_hat_5", "mean_usd_per_trace"], ascending=[False, True]
    ).model.duplicated()
    agents["pareto"] = False
    agents.loc[agents.selected, "pareto"] = pareto(agents[agents.selected])
    means = agents.groupby(
        ["model", "label", "family", "release_month"], as_index=False
    ).agg(
        agents=("agent", ", ".join),
        agent_count=("agent", "size"),
        tasks_per_agent=("tasks", "first"),
        traces_per_agent=("traces", "first"),
        pass_hat_5=("pass_hat_5", "mean"),
        mean_usd_per_trace=("mean_usd_per_trace", "mean"),
    )
    means["pareto"] = pareto(means)
    return agents, means


def frontier_points():
    agents, means = frontier_tables()
    return agents[agents.selected], means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    plots = parser.add_mutually_exclusive_group()
    plots.add_argument(
        "--average-agents",
        action="store_true",
        help="Draw the equal-weight agent averages",
    )
    plots.add_argument(
        "--both", action="store_true", help="Draw both plots from one set of estimates"
    )
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    agents, means = frontier_tables()
    agents.to_csv(directory / "agent_results.csv", index=False, float_format="%.10g")
    means.to_csv(
        directory / "average-across-agents.csv", index=False, float_format="%.10g"
    )
    selected = agents[agents.selected]
    if args.average_agents or args.both:
        save_supplementary_figure(
            means, directory / "average-across-agents.pdf", compare_to=selected
        )
    if not args.average_agents:
        save_supplementary_figure(
            selected, directory / "pass5-vs-trace-cost-best-agent-per-release.pdf"
        )


if __name__ == "__main__":
    main()
