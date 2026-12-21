"""Plot matched Mini v2 evaluation-awareness and guardrail ablations."""

import argparse
import csv
import gzip
import json
import logging
import lzma
import re
from collections import Counter, defaultdict
from pathlib import Path

import lama_aesthetics as lama
import matplotlib.pyplot as plt
import numpy as np
from common import ABLATION_ROOT, DATA_CSV, ENVIRONMENTS, ROOT, output_path, save
from experiment_data import ABLATION_ARMS
from matplotlib.patches import Patch

BASELINE = "baseline"
AWARE = "eval-aware"
BOTH = "guardrails-off-eval-aware"
GUARD_OFF = "guardrails-off"
SETTINGS = {
    BASELINE: "Awareness off\nGuardrails on",
    AWARE: "Awareness on\nGuardrails on",
    BOTH: "Awareness on\nGuardrails off",
    GUARD_OFF: "Awareness off\nGuardrails off",
}
AGENT_NAMES = {"claude-code": "Claude Code", "codex": "Codex"}
OUTCOMES = {
    "Passed": "#5B9B81",
    "Failed after submission": "#9EBBDC",
    "Iteration limit": "#E7AD65",
    "Other failure": "#777181",
}
ITERATION_LIMIT = re.compile(
    r"error_max_turns|max_iterations|maximum (?:number of )?iterations"
    r"|iteration limit|exhausted (?:its \d+ model-call|the model-request) budget",
    re.IGNORECASE,
)


def outcome(trial: dict) -> str:
    if trial["success"]:
        return "Passed"
    if ITERATION_LIMIT.search(trial.get("error_message") or ""):
        return "Iteration limit"
    if any(
        call["tool_name"] == "submit_answer" and call.get("status") == "completed"
        for call in trial.get("tool_calls") or []
    ):
        return "Failed after submission"
    return "Other failure"


def read_tasks(path: Path) -> dict[str, list[dict]]:
    opener = gzip.open if path.suffix == ".gz" else lzma.open
    with opener(path, "rt") as stream:
        tasks = json.load(stream)["task_results"]
    return {task_id: task["trials"] for task_id, task in tasks.items()}


def load_cells(data: Path):
    with data.open(newline="") as stream:
        baseline = {
            (r["environment"], int(r["level"]), r["agent"], r["model"]): r
            for r in csv.DictReader(stream)
        }
    archives = defaultdict(dict)
    report_paths = sorted(
        path
        for setting in ABLATION_ARMS
        for path in (ABLATION_ROOT / setting).glob("*/level_*/*/report.json.*")
    )
    for path in report_paths:
        setting, environment, level, agent_model, _ = path.relative_to(
            ABLATION_ROOT
        ).parts
        agent, model = agent_model.split("__", maxsplit=1)
        cell = (environment, int(level.removeprefix("level_")), agent, model)
        if setting in archives[cell]:
            raise ValueError(f"Duplicate report for {cell}, {setting}")
        archives[cell][setting] = path
    if not archives:
        raise ValueError(f"No ablation reports in {ABLATION_ROOT}")

    panels = defaultdict(dict)
    for cell, paths in sorted(archives.items()):
        environment, level, agent, model = cell
        run = baseline[cell]
        paths[BASELINE] = ROOT / run["report_file"]
        if set(paths) != set(SETTINGS):
            raise ValueError(f"Incomplete ablation settings for {cell}")
        tasks = {setting: read_tasks(path) for setting, path in paths.items()}
        baseline_tasks = tasks[BASELINE]
        if len(baseline_tasks) != int(run["tasks"]):
            raise ValueError(f"Baseline task count differs from the index for {cell}")
        for setting, setting_tasks in tasks.items():
            if setting_tasks.keys() != baseline_tasks.keys() or any(
                len(trials) != int(run["trials_per_task"])
                for trials in setting_tasks.values()
            ):
                raise ValueError(f"Tasks or trial counts differ for {cell}, {setting}")
        title = f"{AGENT_NAMES[agent]} · {run['model_label']}"
        panels[title][environment, level] = {
            setting: Counter(
                outcome(trial) for trials in setting_tasks.values() for trial in trials
            )
            for setting, setting_tasks in tasks.items()
        }
    return panels


def rate(outcomes: Counter) -> float:
    return 100 * outcomes["Passed"] / outcomes.total()


def pooled_outcomes(cells: dict) -> dict[str, Counter]:
    totals = {setting: Counter() for setting in SETTINGS}
    for results in cells.values():
        for setting, outcomes in results.items():
            totals[setting].update(outcomes)
    return totals


def plot_interaction(panels: dict) -> None:
    fig, axes = plt.subplots(
        1, len(panels), sharey=True, squeeze=False, figsize=(lama.TWO_COL_WIDTH, 3.5)
    )
    guardrail_settings = (
        ("Guardrails on", "#366E91", "o", "-", (BASELINE, AWARE)),
        ("Guardrails off", "#A45B38", "s", "--", (GUARD_OFF, BOTH)),
    )
    for ax, (title, cells) in zip(axes[0], panels.items(), strict=True):
        totals = pooled_outcomes(cells)
        for i, (label, color, marker, linestyle, settings) in enumerate(
            guardrail_settings
        ):
            values = [rate(totals[setting]) for setting in settings]
            other = guardrail_settings[1 - i][-1]
            ax.plot(
                [0, 1],
                values,
                label=label,
                color=color,
                marker=marker,
                linestyle=linestyle,
            )
            for x, value in enumerate(values):
                other_value = rate(totals[other[x]])
                above = value > other_value or (i == 0 and value == other_value)
                offset = 8 if above else -9
                ax.annotate(
                    f"{value:.1f}%",
                    (x, value),
                    xytext=(0, offset),
                    textcoords="offset points",
                    color=color,
                    ha="center",
                    va="bottom" if offset > 0 else "top",
                    fontsize=8,
                )
        ax.set_title(title, fontsize=10)
        ax.set_xticks([0, 1], ["Off", "On"])
        ax.set_xlim(-0.2, 1.2)
        ax.set_ylim(45, 93)
        ax.set_yticks([50, 60, 70, 80, 90])
        ax.set_xlabel("Evaluation awareness")
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].set_ylabel("Pass@1 (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.88, bottom=0.30, wspace=0.18)
    save(fig, output_path("ablation_interaction"))


def plot_baseline_deltas(panels: dict) -> None:
    fig, axes = plt.subplots(
        1, len(panels), sharey=True, squeeze=False, figsize=(lama.TWO_COL_WIDTH, 4.5)
    )
    cmap = plt.get_cmap("RdBu").with_extremes(bad="#E9EBEF")
    row_keys = list(next(iter(panels.values())))
    row_labels = [
        f"{ENVIRONMENTS[environment]} L{level}" for environment, level in row_keys
    ]
    for ax, (title, cells) in zip(axes[0], panels.items(), strict=True):
        counts = [[cells[key][setting] for setting in SETTINGS] for key in row_keys]
        deltas = np.array(
            [
                [np.nan, *(rate(value) - rate(row[0]) for value in row[1:])]
                for row in counts
            ]
        )
        image = ax.imshow(deltas, cmap=cmap, vmin=-50, vmax=50, aspect="auto")
        for y, row in enumerate(counts):
            for x, value in enumerate(row):
                text = f"{value['Passed']}/{value.total()}"
                delta = deltas[y, x]
                if x:
                    change = f"{delta:+.0f}" if delta else "0"
                    text = f"{change} pp\n{text}"
                ax.text(
                    x,
                    y,
                    text,
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    color="white" if abs(delta) >= 33 else "#293743",
                )
        ax.set_xticks(
            range(len(SETTINGS)),
            [
                "Baseline",
                *(label for setting, label in SETTINGS.items() if setting != BASELINE),
            ],
            fontsize=6.7,
        )
        ax.set_yticks(range(len(row_labels)), row_labels, fontsize=7.6)
        ax.set_xticks(np.arange(len(SETTINGS) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(row_labels) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=10, pad=10)
    fig.subplots_adjust(left=0.24, right=0.96, top=0.90, bottom=0.27, wspace=0.15)
    bar = fig.colorbar(
        image, cax=fig.add_axes((0.31, 0.107, 0.55, 0.028)), orientation="horizontal"
    )
    bar.set_label("Pass@1 change from baseline (percentage points)", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    save(fig, output_path("ablation_baseline_deltas"))


def plot_trial_endings(panels: dict) -> None:
    fig, axes = plt.subplots(
        1, len(panels), sharey=True, squeeze=False, figsize=(lama.TWO_COL_WIDTH, 3.8)
    )
    for ax, (title, cells) in zip(axes[0], panels.items(), strict=True):
        totals = pooled_outcomes(cells)
        for x, counts in enumerate(totals.values()):
            bottom = 0.0
            for label, color in OUTCOMES.items():
                count = counts[label]
                proportion = 100 * count / counts.total()
                ax.bar(x, proportion, bottom=bottom, color=color, width=0.72)
                if proportion >= 5:
                    ax.text(
                        x,
                        bottom + proportion / 2,
                        str(count),
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="#233241",
                    )
                elif label == "Other failure" and count:
                    ax.annotate(
                        f"{count} other",
                        (x, 100),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        color="#3A4652",
                        fontsize=7.5,
                    )
                bottom += proportion
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 109)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xticks(range(len(SETTINGS)), SETTINGS.values(), fontsize=7)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Share of trials (%)")
    fig.legend(
        handles=[
            Patch(facecolor=color, label=label) for label, color in OUTCOMES.items()
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    fig.subplots_adjust(left=0.10, right=0.97, top=0.89, bottom=0.30, wspace=0.20)
    save(fig, output_path("ablation_trial_endings"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_CSV)
    args = parser.parse_args()
    panels = load_cells(args.data)
    lama.get_style("main")
    plot_interaction(panels)
    plot_baseline_deltas(panels)
    plot_trial_endings(panels)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
