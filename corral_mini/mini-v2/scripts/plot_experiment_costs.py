"""Compare coverage, token usage, runtime, cost, and activity across experiments."""

import logging
from math import fsum
from typing import NamedTuple

import lama_aesthetics as lama
import matplotlib.pyplot as plt
from common import load_token_prices, output_path, save
from experiment_data import Trial, load_experiments
from matplotlib.patches import Rectangle

INK = "#000500"
MUTED = "#52566A"


class Summary(NamedTuple):
    environments: int
    models: int
    scaffolds: int
    pairs: int
    runs: int
    trials: int
    input_tokens: int
    output_tokens: int
    hours: float
    cost: float


def summarize(trials: list[Trial], prices: dict[str, tuple[float, float]]) -> Summary:
    if not trials or len(trials) != len({trial.execution for trial in trials}):
        raise ValueError("An experiment has no trials or contains duplicate executions")
    cost = (
        fsum(
            trial.input_tokens * prices[trial.model][0]
            + trial.output_tokens * prices[trial.model][1]
            for trial in trials
        )
        / 1_000_000
    )
    return Summary(
        len({trial.environment for trial in trials}),
        len({trial.model for trial in trials}),
        len({trial.scaffold for trial in trials}),
        len({(trial.model, trial.scaffold) for trial in trials}),
        len({(trial.environment, trial.run) for trial in trials}),
        len(trials),
        sum(trial.input_tokens for trial in trials),
        sum(trial.output_tokens for trial in trials),
        fsum(trial.seconds for trial in trials) / 3600,
        cost,
    )


def draw_table(
    ax, title, columns, rows, bars=(), *, text_columns=1, group_breaks=(2, 5)
) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(len(rows) - 0.5, -1.6)
    ax.set_axis_off()
    ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold", color=INK, pad=2)
    positions, headings = zip(*columns, strict=True)
    for i, (x, heading) in enumerate(columns):
        ax.text(
            x,
            -0.98,
            heading,
            ha="left" if i < text_columns else "right",
            va="center",
            color=MUTED,
            fontsize=6.9,
        )
    ax.axhline(-0.5, color="#666A7E", lw=0.65)

    for y, row in enumerate(rows):
        if y % 2 == 0:
            ax.add_patch(Rectangle((0, y - 0.5), 1, 1, facecolor="#F5F5FB", lw=0))
        if y in group_breaks:
            ax.axhline(y - 0.5, color="#CDCFE0", lw=0.65)
        for i, (x, label) in enumerate(zip(positions, row, strict=True)):
            ax.text(
                x,
                y,
                label,
                ha="left" if i < text_columns else "right",
                va="center",
                color=INK,
                fontsize=7.1,
            )
    for left, width, values, color in bars:
        max_value = max(values)
        ax.barh(
            range(len(rows)),
            [width * v / max_value for v in values],
            left=left,
            height=0.26,
            color=color,
            linewidth=0,
        )
    ax.axhline(len(rows) - 0.5, color="#666A7E", lw=0.65, clip_on=False)


def draw(summaries: dict[str, Summary], cohorts: dict, interactions: dict) -> None:
    lama.get_style("main")
    fig, (coverage, cost, activity) = plt.subplots(
        3, 1, figsize=(lama.TWO_COL_WIDTH, 6.9)
    )
    fig.set_facecolor("white")
    fig.subplots_adjust(left=0.034, right=0.978, bottom=0.026, top=0.954, hspace=0.22)
    draw_table(
        coverage,
        "Coverage and tokens",
        (
            (0.012, "Experiment"),
            (0.336, "Envs."),
            (0.423, "Models"),
            (0.521, "Scaffolds"),
            (0.607, "Pairs"),
            (0.679, "Runs"),
            (0.765, "Trials"),
            (0.875, "Input\n(M tok.)"),
            (0.986, "Output\n(M tok.)"),
        ),
        [
            (
                name,
                *(f"{value:,}" for value in s[:6]),
                f"{s.input_tokens / 1e6:,.1f}",
                f"{s.output_tokens / 1e6:,.1f}",
            )
            for name, s in summaries.items()
        ],
    )
    draw_table(
        cost,
        "Runtime and estimated API cost",
        (
            (0.012, "Experiment"),
            (0.424, "Total trial\ntime (h)"),
            (0.529, "Mean trial\ntime (min)"),
            (0.752, "Est. total\ncost (USD)"),
            (0.856, "USD per\ntrial"),
            (0.986, "USD per\ntrial hour"),
        ),
        [
            (
                name,
                f"{s.hours:,.0f}",
                f"{60 * s.hours / s.trials:.1f}",
                f"${s.cost:,.0f}",
                f"${s.cost / s.trials:.2f}",
                f"${s.cost / s.hours:.2f}",
            )
            for name, s in summaries.items()
        ],
        bars=(
            (0.275, 0.073, [s.hours for s in summaries.values()], "#588B8B"),
            (0.555, 0.11, [s.cost for s in summaries.values()], "#6665DD"),
        ),
    )
    draw_table(
        activity,
        "Agent interactions",
        (
            (0.012, "Experiment"),
            (0.401, "Agent \N{MULTIPLICATION SIGN} env.\ncombinations"),
            (0.542, "Tool calls"),
            (0.685, "LLM calls"),
            (0.837, "Recorded\nsteps"),
            (0.986, "Trial hours"),
        ),
        [
            (
                name,
                f"{len({(t.scaffold, t.environment) for t in trials}):,}",
                f"{interactions[name].tool_calls:,}",
                f"{interactions[name].llm_calls:,}",
                f"{interactions[name].steps:,}",
                f"{interactions[name].trial_hours:,.0f}",
            )
            for name, trials in cohorts.items()
        ],
    )
    save(fig, output_path("experiment_coverage_runtime_cost"))


if __name__ == "__main__":
    from plot_agent_environment_activity import collect_activity

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    prices = load_token_prices()
    cohorts = load_experiments()
    summaries = {label: summarize(trials, prices) for label, trials in cohorts.items()}
    draw(summaries, cohorts, collect_activity(cohorts, by_experiment=True))
