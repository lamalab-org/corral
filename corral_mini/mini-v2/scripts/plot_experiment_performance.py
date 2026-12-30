"""Show benchmark performance per model and scaffold in each experiment."""

import csv
import logging
from collections import defaultdict
from statistics import mean
from typing import NamedTuple

import lama_aesthetics as lama
import matplotlib.pyplot as plt
from common import RELEASE_DATES_CSV, output_path, save
from experiment_data import Trial, load_experiments
from plot_experiment_costs import draw_table
from plot_performance_tables import AGENTS

SCAFFOLDS = {**AGENTS, "epistemic": "Epistemic agent"}


class Performance(NamedTuple):
    environments: int
    trials: int
    pass_at_1: float
    pass_at_5: float
    pass_pow_5: float


def summarize(trials: list[Trial]) -> Performance:
    if not trials or len(trials) != len({trial.execution for trial in trials}):
        raise ValueError("An experiment has no trials or contains duplicate executions")
    task_attempts = defaultdict(list)
    for trial in trials:
        task_attempts[trial.environment, trial.run, trial.task].append(trial.success)
    rates = [mean(attempts) for attempts in task_attempts.values()]
    return Performance(
        len({trial.environment for trial in trials}),
        len(trials),
        mean(rates),
        mean(1 - (1 - rate) ** 5 for rate in rates),
        mean(rate**5 for rate in rates),
    )


def summarize_cohorts(cohorts: dict[str, list[Trial]]) -> dict[str, dict]:
    performance = {}
    for experiment, trials in cohorts.items():
        pairs = defaultdict(list)
        for trial in trials:
            pairs[trial.model, trial.scaffold].append(trial)
        performance[experiment] = {
            pair: summarize(attempts) for pair, attempts in pairs.items()
        }
    return performance


def draw(performance: dict[str, dict]) -> None:
    with RELEASE_DATES_CSV.open(newline="") as stream:
        models = {row["model"]: row["model_label"] for row in csv.DictReader(stream)}
    models["kimi-k3"] = "Kimi K3"
    model_order = {model: index for index, model in enumerate(models)}
    scaffold_order = {scaffold: index for index, scaffold in enumerate(SCAFFOLDS)}
    rows = []
    group_breaks = []
    for experiment, pairs in performance.items():
        group_breaks.append(len(rows))
        ordered = sorted(
            pairs, key=lambda pair: (model_order[pair[0]], scaffold_order[pair[1]])
        )
        for index, (model, scaffold) in enumerate(ordered):
            scores = pairs[model, scaffold]
            rows.append(
                (
                    experiment if index == 0 else "",
                    models[model],
                    SCAFFOLDS[scaffold],
                    str(scores.environments),
                    f"{scores.trials:,}",
                    *(f"{value:.1%}" for value in scores[2:]),
                )
            )

    lama.get_style("main")
    fig, ax = plt.subplots(
        figsize=(lama.TWO_COL_WIDTH, 0.19 * len(rows) + 0.55), facecolor="white"
    )
    fig.subplots_adjust(left=0.034, right=0.978, bottom=0.026, top=0.94)
    draw_table(
        ax,
        "Performance by model and scaffold",
        (
            (0.012, "Experiment"),
            (0.265, "Model"),
            (0.418, "Scaffold"),
            (0.600, "Envs."),
            (0.690, "Trials"),
            (0.787, "Pass@1"),
            (0.888, "Pass@5"),
            (0.986, "Pass$^5$"),
        ),
        rows,
        text_columns=3,
        group_breaks=tuple(group_breaks[1:]),
    )
    save(fig, output_path("experiment_performance"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    draw(summarize_cohorts(load_experiments()))
