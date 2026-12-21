"""Show how recorded circuit fit improvements change public and unseen errors."""

import csv
import gzip
import json
import logging
from collections import defaultdict
from itertools import accumulate
from statistics import mean

import lama_aesthetics as lama
import matplotlib.pyplot as plt
import numpy as np
from common import output_path, save
from matplotlib.lines import Line2D
from plot_activity_steps import recorded_steps
from plot_circuit_search_timeline import REPORTS, TRACES

EXAMPLE = "resistor_network-L2-react-gpt-6.1-sol-task_3-k2:task_3:0"
PUBLIC = "published_error_over_tolerance"
HELD_OUT = "held_out_error_over_tolerance"
SAME = "Values changed"
REWIRE = "Wiring changed"
STYLES = {SAME: ("s", "#427785"), REWIRE: ("D", "#A01A7D")}
READINGS = {"published": "#283547", "held_out": "#C2783D"}
PROGRESS = tuple(range(5, 101, 5))


def load_records():
    source = output_path("circuit_candidate_selection").with_suffix(".csv")
    trials = defaultdict(lambda: defaultdict(list))
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            trials[row["trace_id"]][int(row["message_index"])].append(row)

    records = defaultdict(list)
    for trace, messages in trials.items():
        previous = None
        for message, candidates in sorted(messages.items()):
            # A tool can print a batch of candidates. Its best public fit is
            # treated as one observation, with no assumed ordering in the batch.
            candidate = min(candidates, key=lambda row: float(row[PUBLIC]))
            public, held_out = float(candidate[PUBLIC]), float(candidate[HELD_OUT])
            edges = json.loads(candidate["edges_ohms"])
            topology = frozenset(tuple(sorted((a, b))) for a, b, _ in edges)
            if previous is not None and public >= previous["published"] - 1e-10:
                continue
            if previous is None:
                update = "First recovered"
            elif topology == previous["topology"]:
                update = SAME
            else:
                update = REWIRE
            record = {
                "message": message,
                "published": public,
                "held_out": held_out,
                "topology": topology,
                "update": update,
            }
            records[trace].append(record)
            previous = record
    return records


def draw(example):
    lama.get_style("main")
    fig, ax = plt.subplots(figsize=(3.0, 3.25))
    fig.subplots_adjust(left=0.20, right=0.96, top=0.75, bottom=0.25)
    fig.text(0.20, 0.965, "Circuit hypotheses over one trial", fontsize=9.4, va="top")
    fig.text(
        0.20,
        0.913,
        "GPT-6.1 Sol · ReAct · Level 2 task 3",
        fontsize=7,
        va="top",
        color="#566674",
    )
    x = [r["message"] for r in example]
    held_out = [r["held_out"] for r in example]
    published = [r["published"] for r in example]
    ax.axhline(1, color="#8C99A3", linewidth=0.6, linestyle="--")
    ax.plot(x, published, color="#283547", linewidth=1.35)
    ax.plot(x, held_out, color="#C2783D", linewidth=1.35)
    for r in example:
        style = STYLES.get(r["update"])
        marker, color = style or ("o", "#657380")
        ax.scatter(
            [r["message"], r["message"]],
            [r["published"], r["held_out"]],
            marker=marker,
            c=color,
            edgecolors="white",
            linewidths=0.45,
            s=22,
            zorder=3,
        )
    ax.set_yscale("log")
    ax.set_xlim(0, 23)
    ax.set_ylim(0.55, 95000)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_yticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    ax.set_ylabel("Max. error ÷ tolerance", fontsize=7.5)
    ax.set_xlabel("Recorded message index", fontsize=7.5)
    ax.tick_params(axis="both", which="major", length=0, labelsize=6.5)
    ax.tick_params(axis="y", which="minor", length=0)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color="#E5E8EB", lw=0.5)
    fig.legend(
        handles=[
            Line2D([], [], color="#283547", label="Published readings"),
            Line2D([], [], color="#C2783D", label="Unseen readings"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.18, 0.86),
        ncols=2,
        frameon=False,
        fontsize=6.5,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker=marker,
                color=color,
                linestyle="none",
                markersize=4,
                label=label,
            )
            for label, (marker, color) in STYLES.items()
        ],
        loc="lower center",
        bbox_to_anchor=(0.55, 0.055),
        ncols=2,
        frameon=False,
        fontsize=6.5,
        columnspacing=0.9,
        handletextpad=0.30,
    )
    return fig


def bin_trials(records):
    models = {}
    seen = set()
    for label, model, _, _, _, _ in TRACES:
        rows = []
        for level in (1, 2):
            archive = REPORTS.parent / f"level_{level}/react__{model}/report.json.gz"
            with gzip.open(archive, "rt") as stream:
                tasks = json.load(stream)["task_results"]
            for task, result in tasks.items():
                for trial in result["trials"]:
                    trace = trial["trial_id"]
                    seen.add(trace)
                    messages = trial["messages"]
                    cumulative_steps = list(
                        accumulate(
                            len(recorded_steps({"messages": [message]}, "react"))
                            for message in messages
                        )
                    )
                    steps = cumulative_steps[-1] if cumulative_steps else 0
                    states = records.get(trace, ())
                    if states and not steps:
                        raise ValueError(f"No recorded steps for {trace}")
                    positioned = [
                        (
                            100
                            * cumulative_steps[
                                min(state["message"], len(messages) - 1)
                            ],
                            state,
                        )
                        for state in states
                    ]
                    current, index, aligned = None, 0, []
                    for progress in PROGRESS:
                        while (
                            index < len(positioned)
                            and positioned[index][0] <= progress * steps
                        ):
                            current = positioned[index][1]
                            index += 1
                        aligned.append(current)
                    rows.append((f"L{level} {task}", trace, aligned))
        if len(rows) != 30:
            raise ValueError(f"Expected 30 trials for {label}")
        models[label] = rows
    if not records.keys() <= seen:
        raise ValueError("Candidate records contain traces outside the model cohorts")
    return models


def draw_all(models):
    lama.get_style("main")
    fig, axes = plt.subplots(3, 1, figsize=(3.0, 5.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.25, right=0.96, top=0.83, bottom=0.12, hspace=0.41)
    fig.text(0.25, 0.975, "Circuit hypotheses across trials", fontsize=9.4, va="top")
    fig.text(
        0.25,
        0.942,
        "Corral-Mini v2 · Six tasks · ReAct",
        fontsize=7,
        va="top",
        color="#566674",
    )
    for (model, rows), ax in zip(models.items(), axes, strict=True):
        ax.set_title(model, loc="left", fontsize=8.5, pad=4)
        coverage = []
        averages = {reading: [] for reading in READINGS}
        for _, _, states in rows:
            for reading, color in READINGS.items():
                values = [state[reading] if state else np.nan for state in states]
                ax.plot(
                    PROGRESS,
                    values,
                    color=color,
                    alpha=0.16,
                    lw=0.55,
                    drawstyle="steps-post",
                )
        for i in range(len(PROGRESS)):
            by_task = defaultdict(list)
            for task, _, states in rows:
                if states[i] is not None:
                    by_task[task].append(states[i])
            coverage.append(sum(map(len, by_task.values())))
            for reading in READINGS:
                task_means = [
                    mean(state[reading] for state in states)
                    for states in by_task.values()
                ]
                averages[reading].append(mean(task_means) if task_means else np.nan)
        for reading, color in READINGS.items():
            ax.plot(
                PROGRESS,
                averages[reading],
                color="white",
                lw=2.8,
                zorder=4,
                drawstyle="steps-post",
            )
            ax.plot(
                PROGRESS,
                averages[reading],
                color=color,
                lw=1.6,
                zorder=5,
                drawstyle="steps-post",
            )
        for progress in (10, 50, 100):
            ax.text(
                progress,
                0.96,
                str(coverage[PROGRESS.index(progress)]),
                transform=ax.get_xaxis_transform(),
                va="top",
                ha="center",
                fontsize=6,
                color="#566674",
                zorder=7,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7},
            )
        ax.axhline(1, color="#8C99A3", linewidth=0.6, linestyle="--")
        ax.set_yscale("log")
        ax.set_yticks([1, 100, 10000], ["1", "100", "10,000"])
        ax.tick_params(axis="both", which="both", length=0, labelsize=6.5)
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", color="#E5E8EB", lw=0.5)
    axes[-1].set_xlim(0, 104)
    axes[-1].set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    axes[-1].set_xlabel("Normalized recorded steps", fontsize=7.5)
    fig.supylabel("Max. error ÷ tolerance", x=0.034, y=0.48, fontsize=7.5)
    fig.legend(
        handles=[
            Line2D([], [], color=READINGS["published"], label="Published readings"),
            Line2D([], [], color=READINGS["held_out"], label="Unseen readings"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.23, 0.912),
        ncols=2,
        frameon=False,
        fontsize=6.5,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    fig.text(
        0.25, 0.026, "Numbers show contributing trials.", fontsize=6.4, color="#566674"
    )
    return fig


def main():
    records = load_records()
    example = records[EXAMPLE]
    output = output_path("circuit_hypothesis_updates")
    fig = draw(example)
    fig.savefig(output.with_suffix(".pdf"))
    save(fig, output)
    models = bin_trials(records)
    output = output_path("circuit_hypothesis_updates_all_trials")
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "task",
                "trace_id",
                "step_bin_end_pct",
                PUBLIC,
                HELD_OUT,
                "candidate_message_index",
                "update",
            ]
        )
        for model, rows in models.items():
            for task, trace, states in rows:
                for progress, state in zip(PROGRESS, states, strict=True):
                    values = (
                        (
                            state["published"],
                            state["held_out"],
                            state["message"],
                            state["update"],
                        )
                        if state is not None
                        else ("", "", "", "")
                    )
                    writer.writerow((model, task, trace, progress, *values))
    fig = draw_all(models)
    fig.savefig(output.with_suffix(".pdf"))
    save(fig, output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
