"""Compare Opus 4.7 Pass@5 across four scaffolds."""

import argparse
import csv
import logging
from collections import defaultdict
from math import isnan
from pathlib import Path
from statistics import mean

import lama_aesthetics as lama
import matplotlib.pyplot as plt
from common import DATA_CSV, ENVIRONMENTS, output_path, save

SCAFFOLDS = {
    "claude-code": "Native coding",
    "react": "ReAct",
    "ai-scientist": "AI Scientist",
    "denario": "Denario",
}


def load_scores(data: Path) -> dict[str, list[float]]:
    levels = defaultdict(dict)
    with data.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["model"] == "claude-opus-4-7" and row["agent"] in SCAFFOLDS:
                levels[row["environment"], row["agent"]][row["level"]] = float(
                    row["pass_at_5"]
                )

    scores = {}
    for environment in ENVIRONMENTS:
        groups = [levels.get((environment, agent), {}) for agent in SCAFFOLDS]
        expected_levels = set().union(*groups)
        if len(expected_levels) == 2 and any(
            group.keys() == expected_levels for group in groups
        ):
            scores[environment] = [
                100 * mean(group.values())
                if group.keys() == expected_levels
                else float("nan")
                for group in groups
            ]
    return scores


def plot_examples(
    scores: dict[str, list[float]], average: list[float], count: int
) -> None:
    series = (
        (
            "Spectroscopy",
            scores["spectra_elucidation"],
            "#3F6073",
            "o",
            "-",
            True,
            6,
            9,
        ),
        (
            f"{count}-environment mean",
            average,
            "#46505B",
            "o",
            "--",
            False,
            -6,
            9,
        ),
        ("Wet lab", scores["wetlab"], "#8A2747", "s", "-", False, 0, -10),
    )
    fig, ax = plt.subplots(figsize=(lama.TWO_COL_WIDTH, 2.85))
    columns = range(len(SCAFFOLDS))
    for column in columns:
        ax.axvline(column, color="#D6DEE3", lw=0.8, zorder=0)
    for (
        label,
        values,
        color,
        marker,
        linestyle,
        filled,
        first_label_y,
        middle_label_y,
    ) in series:
        ax.plot(
            columns,
            values,
            color=color,
            linestyle=linestyle,
            lw=1.45,
            marker=marker,
            markersize=5,
            markerfacecolor=color if filled else "white",
            markeredgewidth=1,
        )
        for column, score in enumerate(values):
            if column == 0:
                offset, align = (-8, first_label_y), "right"
            elif column == len(SCAFFOLDS) - 1:
                offset, align = (8, 0), "left"
            else:
                offset, align = (0, middle_label_y), "center"
            ax.annotate(
                f"{score:.1f}%"
                + (f"  {label}" if column == len(SCAFFOLDS) - 1 else ""),
                (column, score),
                xytext=offset,
                textcoords="offset points",
                ha=align,
                va="center",
                color=color,
                fontsize=8,
            )

    ax.set_title("Pass@5 · Claude Opus 4.7", loc="left", fontsize=11, pad=10)
    ax.set_xticks(columns, SCAFFOLDS.values(), fontsize=9, fontweight="bold")
    ax.tick_params(axis="x", length=0, pad=9)
    ax.set_xlim(-0.15, 3.08)
    low, high = (
        min(min(values) for _, values, *_ in series),
        max(max(values) for _, values, *_ in series),
    )
    ax.set_ylim(max(0, low - 10), min(100, high + 10))
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    fig.subplots_adjust(left=0.13, right=0.75, top=0.83, bottom=0.18)
    save(fig, output_path("pass_at_5_scaffold_slopes"))


def plot_all_environments(
    scores: dict[str, list[float]], average: list[float], count: int
) -> None:
    colors = {
        "afm": "#546E7A",
        "corral_md": "#006D57",
        "inference_opt": "#8D5C35",
        "psychometrics": "#6B4E9C",
        "resistor_network": "#3D65AA",
        "retrosynthesis": "#68702C",
        "spectra_elucidation": "#3F6073",
        "stargazer": "#AD5C13",
        "wetlab": "#8A2747",
    }
    labels = {"spectra_elucidation": "Spectroscopy", "wetlab": "Wet lab"}
    fig, ax = plt.subplots(figsize=(lama.TWO_COL_WIDTH, 4.2))
    columns = range(len(SCAFFOLDS))
    for column in columns:
        ax.axvline(column, color="#D6DEE3", lw=0.8, zorder=0)

    endpoints = []
    for environment, values in scores.items():
        color = colors[environment]
        label = labels.get(environment, ENVIRONMENTS[environment])
        ax.plot(columns, values, color=color, lw=1.35, marker="o", markersize=3.5)
        end = max(i for i, score in enumerate(values) if not isnan(score))
        if end == columns[-1]:
            endpoints.append((values[end], label, color))
        else:
            ax.annotate(
                f"{label} {values[end]:.1f}%",
                (end, values[end]),
                xytext=(7, -3),
                textcoords="offset points",
                color=color,
                fontsize=8,
            )

    mean_color = "#303944"
    ax.plot(
        columns,
        average,
        color=mean_color,
        linestyle="--",
        lw=1.6,
        marker="o",
        markersize=4,
        markerfacecolor="white",
        zorder=4,
    )
    endpoints.append((average[-1], f"{count}-environment mean", mean_color))
    label_y = 0.0
    for score, label, color in sorted(endpoints):
        label_y = max(score, label_y + 6.5)
        ax.plot(
            [columns[-1], columns[-1] + 0.18],
            [score, label_y],
            color=color,
            lw=0.6,
            alpha=0.65,
            clip_on=False,
        )
        ax.text(
            columns[-1] + 0.21,
            label_y,
            f"{label}  {score:.1f}%",
            ha="left",
            va="center",
            color=color,
            fontsize=8,
            clip_on=False,
        )

    ax.set_title("Pass@5 · Claude Opus 4.7", loc="left", fontsize=11, pad=10)
    ax.set_xticks(columns, SCAFFOLDS.values(), fontsize=9, fontweight="bold")
    ax.tick_params(axis="x", length=0, pad=9)
    ax.set_xlim(-0.15, 3.08)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(axis="y", length=0, labelsize=8, pad=6)
    ax.grid(axis="y", color="#ECEFF1", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    fig.subplots_adjust(left=0.10, right=0.72, top=0.87, bottom=0.17)
    fig.text(
        0.10,
        0.035,
        "AFM has Opus 4.7 results for Native coding, ReAct, and AI Scientist.",
        fontsize=8,
    )
    save(fig, output_path("pass_at_5_scaffold_slopes_all_environments"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_CSV)
    args = parser.parse_args()
    scores = load_scores(args.data)
    complete = [values for values in scores.values() if not any(map(isnan, values))]
    average = [mean(values) for values in zip(*complete, strict=True)]
    lama.get_style("main")
    plot_examples(scores, average, len(complete))
    plot_all_environments(scores, average, len(complete))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
