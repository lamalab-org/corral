"""Measure unseen ranking reversals across three generations of circuit agents."""

import csv
import logging
from collections import defaultdict
from statistics import mean

import lama_aesthetics as lama
import matplotlib.pyplot as plt
from common import FAMILIES, RELEASE_DATES_CSV, output_path, save
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, PercentFormatter
from plot_circuit_search_timeline import GRID, MUTED, read_stdout
from plot_circuit_selection_density import (
    circuit_trials,
    error_ratio,
    native_stdout,
    recover_batches,
)

FAMILY_COLORS = {"OpenAI": "#331E38", "Claude": "#70A0AF", "Kimi": "#A01A7D"}
STYLES = {"ReAct": ("o", "-"), "Native coding": ("s", "--")}


def collect_trials():
    with RELEASE_DATES_CSV.open(newline="") as stream:
        dates = {row["model"]: row for row in csv.DictReader(stream)}
    models = {
        model: (family, generation)
        for family, settings in FAMILIES.items()
        for generation, model in enumerate(settings["models"], 1)
    }
    labels = {model: dates[model]["model_label"] for model in models}
    model_ids = {label: model for model, label in labels.items()}
    for native, scaffold in zip((False, True), STYLES, strict=True):
        read = native_stdout if native else read_stdout
        for label, agent, level, task, readings, trial in circuit_trials(
            native, model_labels=labels
        ):
            model = model_ids[label]
            family, generation = models[model]
            batches = recover_batches(trial, task, readings, read)
            fraction = (
                mean(
                    mean(
                        error_ratio(unseen, values[0][1]) < 1 - 1e-10
                        for _, unseen in values[1:]
                    )
                    for _, values in batches
                )
                if batches
                else None
            )
            yield {
                "family": family,
                "generation": generation,
                "model": model,
                "model_label": label,
                "release_date": dates[model]["release_date"],
                "scaffold": scaffold,
                "agent": agent,
                "task": f"L{level[-1]} {task['id']}",
                "trace_id": trial["trial_id"],
                "eligible_batches": len(batches),
                "rival_comparisons": sum(len(values) - 1 for _, values in batches),
                "reversal_fraction": fraction,
            }


def summarize(trials):
    groups = defaultdict(list)
    for row in trials:
        groups[row["family"], row["scaffold"], row["generation"]].append(row)

    for family in FAMILIES:
        for scaffold in STYLES:
            generations = [groups[family, scaffold, number] for number in (1, 2, 3)]
            task_rates = []
            for group in generations:
                if len(group) != 30 or len({row["trace_id"] for row in group}) != 30:
                    raise ValueError(f"Unexpected cohort for {family} on {scaffold}")
                by_task = defaultdict(list)
                for row in group:
                    if row["reversal_fraction"] is not None:
                        by_task[row["task"]].append(row["reversal_fraction"])
                task_rates.append(
                    {task: mean(rates) for task, rates in by_task.items()}
                )
            shared_tasks = set.intersection(*(set(rates) for rates in task_rates))
            for index, (group, rates) in enumerate(
                zip(generations, task_rates, strict=True)
            ):
                eligible = [
                    row for row in group if row["reversal_fraction"] is not None
                ]
                previous = task_rates[index - 1] if index else {}
                paired = sorted(rates.keys() & previous.keys())
                yield {
                    **{
                        key: group[0][key]
                        for key in (
                            "family",
                            "generation",
                            "model",
                            "model_label",
                            "release_date",
                            "scaffold",
                            "agent",
                        )
                    },
                    "screened_trials": len(group),
                    "eligible_trials": len(eligible),
                    "eligible_tasks": len(rates),
                    "eligible_batches": sum(
                        row["eligible_batches"] for row in eligible
                    ),
                    "rival_comparisons": sum(
                        row["rival_comparisons"] for row in eligible
                    ),
                    "trial_weighted_reversal": mean(
                        row["reversal_fraction"] for row in eligible
                    )
                    if eligible
                    else None,
                    "common_tasks": len(shared_tasks),
                    "common_task_weighted_reversal": mean(
                        rates[task] for task in sorted(shared_tasks)
                    )
                    if shared_tasks
                    else None,
                    "tasks_shared_with_previous_generation": len(paired),
                    "previous_generation_on_shared_tasks": mean(
                        previous[task] for task in paired
                    )
                    if paired
                    else None,
                    "current_generation_on_shared_tasks": mean(
                        rates[task] for task in paired
                    )
                    if paired
                    else None,
                }


def draw(summary):
    lama.get_style("main")
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(7.1, 4.65),
        sharex="col",
        sharey="row",
        gridspec_kw={"height_ratios": [1.4, 1]},
    )
    fig.subplots_adjust(
        left=0.135, right=0.975, top=0.83, bottom=0.17, wspace=0.14, hspace=0.29
    )
    for col, (family, color) in enumerate(FAMILY_COLORS.items()):
        rate_ax, coverage_ax = axes[:, col]
        rate_ax.set_title(family, loc="left", fontsize=9, color=color, pad=5)
        for scaffold, (marker, line) in STYLES.items():
            group = [
                r
                for r in summary
                if r["family"] == family and r["scaffold"] == scaffold
            ]
            x = [r["generation"] for r in group]
            style = {
                "marker": marker,
                "linestyle": line,
                "color": color,
                "markerfacecolor": color if scaffold == "ReAct" else "white",
                "lw": 1.15,
                "markersize": 4.5,
            }
            rate_ax.plot(x, [r["trial_weighted_reversal"] for r in group], **style)
            coverage_ax.plot(x, [r["eligible_trials"] for r in group], **style)
            for row in group:
                n = row["eligible_trials"]
                if 0 < n <= 3:
                    rate = row["trial_weighted_reversal"]
                    rate_ax.annotate(
                        f"n={n}",
                        (row["generation"], rate),
                        xytext=(5, -8 if rate > 0.9 else 4),
                        textcoords="offset points",
                        fontsize=6.2,
                        color=MUTED,
                    )
        labels = [r["model_label"].replace("Kimi ", "") for r in group]
        coverage_ax.set_xticks([1, 2, 3], labels=labels)
        coverage_ax.set_xlim(0.7, 3.3)
        for ax in (rate_ax, coverage_ax):
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, labelsize=7)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel(
        "Comparisons where the rival\npredicted unseen readings better", fontsize=8
    )
    axes[0, 0].set_ylim(-0.055, 1.055)
    axes[0, 0].yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1, 0].set_ylabel("Eligible trials (of 30)", fontsize=8)
    axes[1, 0].set_ylim(-1.3, 30.8)
    axes[1, 0].set_yticks([0, 10, 20, 30])
    fig.text(
        0.135,
        0.96,
        "Did unseen rank reversals change across model generations?",
        fontsize=11,
        va="top",
    )
    fig.text(
        0.135,
        0.905,
        "Corral-Mini v2 · Six circuit tasks · Five repeats per task",
        fontsize=7.8,
        color=MUTED,
        va="top",
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=MUTED,
                linewidth=1.2,
                marker=marker,
                linestyle=line,
                markerfacecolor=MUTED if scaffold == "ReAct" else "white",
                label=scaffold,
                markersize=4.5,
            )
            for scaffold, (marker, line) in STYLES.items()
        ],
        loc="lower center",
        bbox_to_anchor=(0.55, 0.025),
        ncols=2,
        frameon=False,
        fontsize=8,
    )
    return fig


def main():
    trials = list(collect_trials())
    summary = list(summarize(trials))
    output = output_path("circuit_selection_generations")
    for path, rows in (
        (output.with_suffix(".csv"), summary),
        (
            output_path("circuit_selection_generations_trials").with_suffix(".csv"),
            trials,
        ),
    ):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
    fig = draw(summary)
    fig.savefig(output.with_suffix(".pdf"))
    save(fig, output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
