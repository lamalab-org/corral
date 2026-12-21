"""Compare ReAct and native coding for the latest Corral-Mini models."""

import csv
import logging
from collections import defaultdict
from statistics import mean

import lama_aesthetics as lama
import matplotlib.pyplot as plt
from common import (
    COMPARISON_COLORS,
    ENVIRONMENTS,
    FAMILIES,
    GENERATIONS,
    RELEASE_DATES_CSV,
    TAXONOMY_LABELS,
    collect_rows,
    output_path,
    save,
)
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

SCAFFOLD_LABELS = {
    "claude-code": "Claude Code",
    "codex": "Codex",
    "openhands": "OpenHands",
}
INK = "#202631"
DOT = "#456172"
RULE = "#BDC7CC"
METRIC_MARKERS = (
    ("pass_at_1", "Single attempt", "o", True),
    ("pass_at_k", "At least one of five", "o", False),
    ("pass_hat_k", "All five", "s", True),
)


def latest_pairs():
    with RELEASE_DATES_CSV.open(newline="") as stream:
        labels = {row["model"]: row["model_label"] for row in csv.DictReader(stream)}
    scores = {
        (row["family"], row["agent"], row["environment"]): row
        for row in collect_rows()
        if row["generation"] == len(GENERATIONS)
    }
    pairs = []
    for family, color in COMPARISON_COLORS.items():
        native = FAMILIES[family]["native"]
        keys = [
            (family, agent, env) for agent in ("react", native) for env in ENVIRONMENTS
        ]
        missing = [key for key in keys if key not in scores]
        if missing:
            raise ValueError(
                f"Latest scaffold comparison is missing results for {missing}"
            )
        model = labels[FAMILIES[family]["models"][-1]]
        react_rows = [scores[family, "react", env] for env in ENVIRONMENTS]
        native_rows = [scores[family, native, env] for env in ENVIRONMENTS]
        pairs.append((model, SCAFFOLD_LABELS[native], react_rows, native_rows, color))
    return pairs


def base_figure(height, left, right, bottom, top, title):
    fig, ax = plt.subplots(figsize=(lama.ONE_COL_WIDTH, height))
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    fig.text(0.04, 0.96, title, fontsize=10, weight="bold", color=INK, va="top")
    ax.set_yticks([])
    ax.grid(visible=False)
    ax.tick_params(axis="x", labelsize=8, length=0, pad=5, colors=DOT)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return fig, ax


def plot_success(pairs):
    fig, ax = base_figure(
        3.25, 0.33, 0.94, 0.19, 0.78, "Success across repeated attempts"
    )
    handles = [
        Line2D(
            [],
            [],
            marker=marker,
            linestyle="none",
            markersize=4.8,
            markerfacecolor=DOT if filled else "white",
            markeredgecolor=DOT,
            markeredgewidth=1.1,
            label=label,
        )
        for _, label, marker, filled in METRIC_MARKERS
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.895),
        ncols=3,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.9,
        handlelength=0.9,
        handletextpad=0.35,
    )
    axis_text = ax.get_yaxis_transform()
    label_x = -0.46
    for index, (model, scaffold, react, native, color) in enumerate(pairs):
        first = 2.75 * index
        ax.text(
            label_x,
            first,
            model,
            transform=axis_text,
            va="center",
            color=INK,
            fontsize=8.5,
            weight="bold",
        )
        if index:
            ax.hlines(
                first - 0.43,
                label_x,
                1.0,
                transform=axis_text,
                color=RULE,
                lw=0.6,
                clip_on=False,
            )
        for tick in (0, 50, 100):
            ax.vlines(
                tick,
                first + 0.35,
                first + 1.96,
                color=RULE,
                lw=0.65,
                linestyle=":" if tick == 50 else "-",
            )
        for y, label, rows in (
            (first + 0.65, "ReAct", react),
            (first + 1.6, scaffold, native),
        ):
            ax.text(
                label_x + 0.07,
                y,
                label,
                transform=axis_text,
                va="center",
                color=INK,
                fontsize=8,
            )
            metrics = [
                100 * mean(row[key] for row in rows) for key, *_ in METRIC_MARKERS
            ]
            ax.hlines(y, min(metrics), max(metrics), color=RULE, lw=1.3, zorder=2)
            for value, (_, _, marker, filled) in zip(
                metrics, METRIC_MARKERS, strict=True
            ):
                ax.scatter(
                    value,
                    y,
                    marker=marker,
                    s=24,
                    facecolor=color if filled else "white",
                    edgecolor=color,
                    lw=0.9,
                    zorder=3,
                )
    ax.set_xticks([0, 50, 100])
    ax.set_xlim(-2, 102)
    ax.set_ylim((len(pairs) - 1) * 2.75 + 2.0, -0.30)
    ax.set_xlabel("Estimated success (%)", fontsize=8.5, labelpad=6, color=INK)
    return fig


def signed(value, decimals=0):
    if abs(value) < 0.5 * 10**-decimals:
        return "0"
    return f"{value:+.{decimals}f}".replace("-", "\N{MINUS SIGN}")


def plot_deltas(pairs):
    fig, ax = base_figure(
        3.05, 0.07, 0.95, 0.24, 0.77, "Scaffold differences by environment"
    )
    fig.text(
        0.04,
        0.855,
        "Single-attempt success, native coding \N{MINUS SIGN} ReAct",
        fontsize=8,
        color=DOT,
    )
    axis_text = ax.get_yaxis_transform()
    for y, (model, scaffold, react, native, color) in enumerate(pairs):
        for tick in range(-40, 41, 20):
            ax.vlines(
                tick,
                y - 0.15,
                y + 0.15,
                color=RULE,
                lw=0.8 if tick == 0 else 0.6,
                linestyle="-" if tick == 0 else ":",
            )
        deltas = [
            100 * (coding["pass_at_1"] - baseline["pass_at_1"])
            for baseline, coding in zip(react, native, strict=True)
        ]
        pooled = mean(deltas)
        environments_at = defaultdict(list)
        for row, delta in zip(native, deltas, strict=True):
            env = row["environment"]
            name = "AFM" if env == "afm" else TAXONOMY_LABELS[env].replace("\n", " ")
            environments_at[round(delta, 1)].append(name)
        low, high = min(environments_at), max(environments_at)
        ax.text(
            0,
            y - 0.36,
            f"{scaffold} ({model})",
            transform=axis_text,
            va="center",
            color=INK,
            fontsize=8,
            weight="bold",
        )
        ax.text(
            1,
            y - 0.36,
            f"Mean {signed(pooled, 1)}",
            transform=axis_text,
            ha="right",
            va="center",
            color=INK,
            fontsize=8,
        )
        ax.hlines(y, low, high, color=RULE, lw=1.15, zorder=2)
        ax.vlines(pooled, y - 0.14, y + 0.14, color=INK, lw=1.35, zorder=3)
        for value, names in sorted(environments_at.items()):
            count = len(names)
            offsets = [y + 0.16 * (i - (count - 1) / 2) for i in range(count)]
            ax.scatter(
                [value] * count,
                offsets,
                s=19,
                color=color,
                edgecolor="white",
                lw=0.45,
                zorder=4,
            )
            if value in (low, high):
                ax.annotate(
                    " / ".join(names),
                    (value, offsets[-1]),
                    xytext=(0, -5),
                    textcoords="offset points",
                    ha="left" if value == low else "right",
                    va="top",
                    fontsize=7,
                    color=DOT,
                )
    ax.set_xticks(range(-40, 41, 20))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: signed(value)))
    ax.set_xlim(-47, 47)
    ax.set_ylim(len(pairs) - 0.5, -0.54)
    ax.set_xlabel("Difference (percentage points)", fontsize=8.5, labelpad=5, color=INK)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                markersize=5,
                color=DOT,
                label="One environment",
            ),
            Line2D(
                [],
                [],
                marker="|",
                linestyle="none",
                markersize=10,
                markeredgewidth=1.5,
                color=INK,
                label="Equal-weight environment mean",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.50, 0.025),
        ncols=2,
        fontsize=7.5,
        columnspacing=1.05,
        handlelength=0.9,
        frameon=False,
    )
    return fig


def main():
    pairs = latest_pairs()
    lama.get_style("main")
    for suffix, plot in (
        ("latest_scaffold_success", plot_success),
        ("latest_scaffold_environment_deltas", plot_deltas),
    ):
        output = output_path(suffix)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig = plot(pairs)
        fig.savefig(output.with_suffix(".pdf"))
        save(fig, output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
