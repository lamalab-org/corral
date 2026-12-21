"""Compare earliest and latest Mini v2 generations on success and recorded steps."""

import argparse
import csv
import gzip
import json
import logging
import lzma
from collections import defaultdict
from pathlib import Path
from statistics import correlation, mean

import lama_aesthetics as lama
import matplotlib.pyplot as plt
from common import (
    COMPARISON_COLORS,
    DATA_CSV,
    FAMILIES,
    GENERATIONS,
    PANELS,
    ROOT,
    TAXONOMY,
    TAXONOMY_LABELS,
    output_path,
    save,
)
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from plot_activity_steps import recorded_steps

GENERATIONS_TO_COMPARE = (1, len(GENERATIONS))
ENV_ORDER = tuple(env for _, environments in TAXONOMY for env in environments)
MARKERS = ("o", "s", "^", "D", "P", "v", "X", "h", "<")
COLORS = (
    "#4E858A",
    "#8860A7",
    "#A45126",
    "#3279A7",
    "#9E3F72",
    "#52692C",
    "#344253",
    "#A17010",
    "#C75258",
)


def collect():
    with DATA_CSV.open(newline="") as stream:
        runs = list(csv.DictReader(stream))
    samples = defaultdict(dict)
    labels = {}
    for run in runs:
        generation = int(run["generation"])
        panel = run["panel"]
        if generation not in GENERATIONS_TO_COMPARE or panel not in PANELS:
            continue
        environment, family, agent = run["environment"], run["family"], run["agent"]
        key = panel, family, environment, generation
        labels[family, generation] = run["model_label"]
        level = int(run["level"])
        path = ROOT / run["report_file"]
        reader = gzip.open if path.suffix == ".gz" else lzma.open
        with reader(path, "rt") as stream:
            tasks = json.load(stream)["task_results"]
        level_scores = []
        for task_id, task in tasks.items():
            trials = task["trials"]
            if len(trials) != 5:
                raise ValueError(
                    f"{path}/{task_id} has {len(trials)} attempts, expected five"
                )
            p = mean(trial["success"] for trial in trials)
            steps = [
                len(recorded_steps(trial, agent, ordered=False)) for trial in trials
            ]
            task_key = level, task_id
            if task_key in samples[key]:
                raise ValueError(f"Duplicate task for {key}/{task_key}")
            level_scores.append(1 - (1 - p) ** 5)
            samples[key][task_key] = level_scores[-1], mean(steps), steps.count(0)
        if (
            len(tasks) != int(run["tasks"])
            or abs(mean(level_scores) - float(run["pass_at_5"])) > 0.0001
        ):
            raise ValueError(
                f"Recomputed Pass@5 disagrees with the run index for {path}"
            )

    rows = []
    for panel in PANELS:
        for family in FAMILIES:
            for env in ENV_ORDER:
                before, after = (
                    samples[panel, family, env, generation]
                    for generation in GENERATIONS_TO_COMPARE
                )
                if len(before) != 6 or before.keys() != after.keys():
                    raise ValueError(
                        f"Expected six matched tasks across generations for {panel}/{family}/{env}"
                    )
                before_pass, after_pass = [
                    100 * mean(task[0] for task in group.values())
                    for group in (before, after)
                ]
                before_steps, after_steps = [
                    mean(task[1] for task in group.values())
                    for group in (before, after)
                ]
                if before_steps == 0:
                    raise ValueError(
                        f"Baseline has no recorded steps for {panel}/{family}/{env}"
                    )
                rows.append(
                    {
                        "scaffold": PANELS[panel],
                        "agent": FAMILIES[family]["native"]
                        if panel == "Native agents"
                        else "react",
                        "family": family,
                        "environment": env,
                        "earliest_model": labels[family, GENERATIONS_TO_COMPARE[0]],
                        "latest_model": labels[family, GENERATIONS_TO_COMPARE[1]],
                        "earliest_pass_at_5_pct": before_pass,
                        "latest_pass_at_5_pct": after_pass,
                        "pass_at_5_change_pp": after_pass - before_pass,
                        "pass_at_5_change_pct": 100 * (after_pass / before_pass - 1)
                        if before_pass
                        else None,
                        "earliest_mean_steps": before_steps,
                        "latest_mean_steps": after_steps,
                        "steps_change_pct": 100 * (after_steps / before_steps - 1),
                        "earliest_zero_step_trials": sum(
                            task[2] for task in before.values()
                        ),
                        "latest_zero_step_trials": sum(
                            task[2] for task in after.values()
                        ),
                        "trials_per_model": len(before) * 5,
                    }
                )
    return rows


def fmt_percent(value, _):
    return "0" if value == 0 else f"{value:+g}".replace("-", "\N{MINUS SIGN}")


def average_families(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["scaffold"], row["environment"]].append(row)

    averages = []
    for (scaffold, environment), group in groups.items():
        if sorted(row["family"] for row in group) != sorted(FAMILIES):
            raise ValueError(
                f"Expected all three families for {scaffold}/{environment}"
            )
        values = {
            metric: mean(row[metric] for row in group)
            for metric in (
                "earliest_pass_at_5_pct",
                "latest_pass_at_5_pct",
                "earliest_mean_steps",
                "latest_mean_steps",
            )
        }
        averages.append(
            {
                "scaffold": scaffold,
                "environment": environment,
                **values,
                "pass_at_5_change_pp": (
                    values["latest_pass_at_5_pct"] - values["earliest_pass_at_5_pct"]
                ),
                "steps_change_pct": 100
                * (values["latest_mean_steps"] / values["earliest_mean_steps"] - 1),
            }
        )
    return averages


def draw_family_average(rows):
    lama.get_style("main")
    fig, axes = plt.subplots(
        2, 1, sharex=True, sharey=True, figsize=(lama.ONE_COL_WIDTH, 3.65)
    )
    fig.subplots_adjust(left=0.20, right=0.94, top=0.92, bottom=0.29, hspace=0.31)
    styles = dict(zip(ENV_ORDER, zip(COLORS, MARKERS, strict=True), strict=True))
    for ax, scaffold in zip(axes, ("ReAct", "Native coding"), strict=True):
        points = [row for row in rows if row["scaffold"] == scaffold]
        x = [row["steps_change_pct"] for row in points]
        y = [row["pass_at_5_change_pp"] for row in points]
        ax.set_title(scaffold, loc="left", fontsize=9, weight="bold", pad=4)
        ax.set_title(f"Pearson $r$ = {correlation(x, y):+.2f}", loc="right", fontsize=7)
        ax.grid(axis="y", color="#E4E4EA", linewidth=0.5)
        ax.grid(axis="x", visible=False)
        ax.axhline(0, color="#93939D", linewidth=0.65)
        ax.axvline(0, color="#93939D", linewidth=0.65)
        ax.tick_params(axis="both", labelsize=7)
        ax.xaxis.set_major_formatter(FuncFormatter(fmt_percent))
        for row in points:
            color, marker = styles[row["environment"]]
            ax.scatter(
                row["steps_change_pct"],
                row["pass_at_5_change_pp"],
                color=color,
                marker=marker,
                s=26,
                edgecolors="white",
                linewidths=0.4,
                zorder=3,
            )
    min_x = min(row["steps_change_pct"] for row in rows)
    max_x = max(row["steps_change_pct"] for row in rows)
    min_y = min(row["pass_at_5_change_pp"] for row in rows)
    max_y = max(row["pass_at_5_change_pp"] for row in rows)
    axes[0].set_xlim(min(min_x, 0) - 5, max(max_x, 0) + 5)
    axes[0].set_ylim(min(min_y, 0) - 5, max(max_y, 0) + 7)
    axes[-1].set_xlabel("Change in mean steps per attempt (%)", fontsize=8)
    fig.supylabel("Pass@5 change (pp)", x=0.052, y=0.61, fontsize=8)
    short_labels = {"afm": "AFM", "corral_md": "Molecular dynamics"}
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                linestyle="none",
                marker=marker,
                markersize=4.5,
                color=color,
                label=short_labels.get(env, TAXONOMY_LABELS[env].replace("\n", " ")),
            )
            for env, (color, marker) in styles.items()
        ],
        loc="lower center",
        bbox_to_anchor=(0.50, 0.015),
        ncols=2,
        frameon=False,
        fontsize=6.5,
        columnspacing=1.2,
        handletextpad=0.35,
    )
    return fig


def draw(rows, scaffold):
    lama.get_style("main")
    fig, grid = plt.subplots(
        2,
        3,
        sharex=True,
        sharey="row",
        figsize=(lama.TWO_COL_WIDTH, 3.8),
        gridspec_kw={"height_ratios": [1, 5]},
    )
    fig.subplots_adjust(
        left=0.105, right=0.987, top=0.83, bottom=0.255, hspace=0.10, wspace=0.10
    )
    fig.text(0.105, 0.965, scaffold, fontsize=11, weight="bold", va="top")
    colors = dict(zip(ENV_ORDER, COLORS, strict=True))
    markers = dict(zip(ENV_ORDER, MARKERS, strict=True))
    x_values = [0, *(r["steps_change_pct"] for r in rows)]
    y_values = [
        0,
        *(
            r["pass_at_5_change_pct"]
            for r in rows
            if r["pass_at_5_change_pct"] is not None
        ),
    ]
    axes = grid[1]
    for index, (family, color) in enumerate(COMPARISON_COLORS.items()):
        ax, strip = axes[index], grid[0, index]
        points = [
            r for r in rows if r["scaffold"] == scaffold and r["family"] == family
        ]
        strip.set_title(family, fontsize=9, color=color, pad=5)
        strip.set_facecolor("#F1F1F4")
        strip.set_ylim(-9, 109)
        strip.set_yticks([0, 100])
        strip.tick_params(axis="both", labelsize=6, length=0)
        for spine in strip.spines.values():
            spine.set_visible(False)
        ax.set_yscale("symlog", linthresh=25)
        ax.yaxis.set_major_locator(FixedLocator([-40, -25, 0, 25, 100, 400, 800]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_percent))
        ax.xaxis.set_major_formatter(FuncFormatter(fmt_percent))
        ax.grid(axis="y", color="#E4E4EA", linewidth=0.5)
        ax.grid(axis="x", visible=False)
        ax.axhline(0, color="#93939D", linewidth=0.7)
        for axis in (ax, strip):
            axis.axvline(0, color="#93939D", linewidth=0.7)
        ax.tick_params(axis="both", labelsize=7)
        for row in points:
            env = row["environment"]
            change = row["pass_at_5_change_pct"]
            target, y = (
                (strip, row["latest_pass_at_5_pct"]) if change is None else (ax, change)
            )
            target.scatter(
                row["steps_change_pct"],
                y,
                color=colors[env],
                marker=markers[env],
                s=26,
                edgecolors="white",
                linewidths=0.4,
                zorder=3,
            )
    axes[0].set_xlim(min(x_values) - 7, max(x_values) + 7)
    axes[0].set_ylim(min(y_values) - 9, max(y_values) * 1.24)
    grid[0, 0].set_ylabel(
        "Pass@5 from\nzero (%)",
        fontsize=6.5,
        rotation=0,
        ha="right",
        va="center",
        labelpad=5,
    )
    fig.supylabel("Pass@5 change (%)", x=0.018, y=0.48, fontsize=9)
    fig.supxlabel("Change in mean recorded steps per attempt (%)", y=0.169, fontsize=9)
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=markers[env],
            markersize=4.5,
            color=colors[env],
            label="AFM" if env == "afm" else TAXONOMY_LABELS[env].replace("\n", " "),
        )
        for env in ENV_ORDER
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.044),
        ncols=5,
        frameon=False,
        fontsize=7,
        columnspacing=1.0,
        handletextpad=0.35,
    )
    fig.text(
        0.5,
        0.023,
        "Earliest to latest release · Relative changes · Pass@5 change uses a symmetric log scale",
        fontsize=6.5,
        ha="center",
    )
    return fig


def write_rows(rows, output):
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-csv",
        type=Path,
        help="Redraw from an exported family-level comparison CSV.",
    )
    args = parser.parse_args()
    if args.summary_csv:
        with args.summary_csv.open(newline="") as stream:
            rows = [
                {
                    key: (float(value) if value else None)
                    if key.endswith(("_pct", "_pp", "_mean_steps"))
                    else value
                    for key, value in row.items()
                }
                for row in csv.DictReader(stream)
            ]
    else:
        rows = collect()
    write_rows(rows, output_path("generation_steps_tradeoff"))
    for suffix, scaffold in (("react", "ReAct"), ("native", "Native coding")):
        fig = draw(rows, scaffold)
        output = output_path(f"generation_steps_tradeoff_{suffix}")
        fig.savefig(output.with_suffix(".pdf"))
        save(fig, output)

    averages = average_families(rows)
    output = output_path("generation_steps_tradeoff_family_average")
    write_rows(averages, output)
    fig = draw_family_average(averages)
    fig.savefig(output.with_suffix(".pdf"))
    save(fig, output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
