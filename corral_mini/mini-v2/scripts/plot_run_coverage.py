"""Show trial coverage and API-equivalent token cost for the Mini v2 benchmark."""

import argparse
import csv
import logging
from itertools import groupby
from math import ceil, floor, log10
from pathlib import Path

import lama_aesthetics as lama
import matplotlib.pyplot as plt
import numpy as np
from common import (
    DATA_CSV,
    FAMILIES,
    ROOT,
    TAXONOMY,
    TAXONOMY_LABELS,
    load_token_prices,
    output_path,
    save,
)
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import FixedLocator, StrMethodFormatter

AGENTS = {
    "react": "ReAct",
    "claude-code": "Claude Code",
    "codex": "Codex",
    "openhands": "OpenHands",
    "ai-scientist": "AI Scientist",
    "denario": "Denario",
}
ENV_ORDER = tuple(env for _, environments in TAXONOMY for env in environments)
INK = "#000500"
MUTED = "#52566A"
NO_RUN = "\N{EN DASH}"


def load_coverage(data: Path):
    with data.open(newline="") as stream:
        runs = [
            row
            for row in csv.DictReader(stream)
            if (row["agent"], row["model"]) != ("ai-scientist", "claude-opus-5-5")
        ]
    prices = load_token_prices()
    indexes = {}
    for environment in ENV_ORDER:
        path = ROOT / "reports" / environment / "mini-v2/runs.csv"
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                indexes[
                    (path.parent / row["report_file"]).relative_to(ROOT).as_posix()
                ] = row

    model_order = [model for family in FAMILIES.values() for model in family["models"]]
    systems = sorted(
        {(run["model"], run["agent"]) for run in runs},
        key=lambda pair: (model_order.index(pair[0]), list(AGENTS).index(pair[1])),
    )
    labels = {row["model"]: row["model_label"] for row in runs}
    trials = np.zeros((len(systems), len(ENV_ORDER)), dtype=int)
    costs = np.zeros(trials.shape)
    for run in runs:
        indexed = indexes[run["report_file"]]
        if (indexed["run_id"], indexed["trials"]) != (run["run_id"], run["trials"]):
            raise ValueError(
                f"Run index disagrees with plot data for {run['report_file']}"
            )
        model = run["model"]
        row = systems.index((model, run["agent"]))
        col = ENV_ORDER.index(run["environment"])
        trials[row, col] += int(run["trials"])
        input_rate, output_rate = prices[model]
        costs[row, col] += (
            int(indexed["input_tokens"]) * input_rate
            + int(indexed["output_tokens"]) * output_rate
        ) / 1_000_000
    return systems, labels, trials, costs


def draw(systems, labels, trials, costs) -> None:
    lama.get_style("main")
    fig = plt.figure(figsize=(lama.TWO_COL_WIDTH, 5.4), facecolor="white")
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=(4.8, 1.15),
        left=0.217,
        right=0.98,
        top=0.9,
        bottom=0.15,
        wspace=0.065,
    )
    ax = fig.add_subplot(grid[0])
    total_ax = fig.add_subplot(grid[1], sharey=ax)
    cmap = LinearSegmentedColormap.from_list(
        "mini_cost", ["#F1F0FC", "#BEBDEE", "#6665DD", "#38329B"]
    )
    cmap.set_bad("#EDEDF0")
    positive = costs[costs > 0]
    low, high = floor(log10(positive.min())), ceil(log10(positive.max()))
    norm = LogNorm(10**low, 10**high)
    matrix = ax.imshow(
        np.ma.masked_where(trials == 0, costs),
        aspect="auto",
        interpolation="none",
        cmap=cmap,
        norm=norm,
        origin="upper",
    )
    for row, (_, agent) in enumerate(systems):
        ax.text(
            -0.022,
            row,
            AGENTS[agent],
            ha="right",
            va="center",
            transform=ax.get_yaxis_transform(),
            fontsize=6.6,
            color=INK,
        )
        for col, n in enumerate(trials[row]):
            cost = costs[row, col]
            ax.text(
                col,
                row,
                f"${cost:,.0f}" if n else NO_RUN,
                ha="center",
                va="center",
                fontsize=6.6,
                color="white" if n and norm(cost) >= 0.63 else INK,
            )

    for model, rows in groupby(enumerate(systems), key=lambda entry: entry[1][0]):
        positions = [position for position, _ in rows]
        ax.text(
            -0.31,
            (positions[0] + positions[-1]) / 2,
            labels[model],
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=6.6,
            color=INK,
        )
        if positions[0]:
            ax.axhline(positions[0] - 0.5, color="white", lw=1.6)
            total_ax.axhline(positions[0] - 0.5, color="#E5E5EC", lw=0.65)

    names = [TAXONOMY_LABELS[env] for env in ENV_ORDER]
    names[ENV_ORDER.index("afm")] = "AFM"
    names[ENV_ORDER.index("retrosynthesis")] = "Retro-\nsynthesis"
    ax.set_xticks(range(len(ENV_ORDER)), names)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=6, labelsize=6, colors=INK)
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.set_yticks([])
    ax.set_xticks(np.arange(len(ENV_ORDER) - 1) + 0.5, minor=True)
    ax.set_yticks(np.arange(len(systems) - 1) + 0.5, minor=True)
    ax.grid(which="major", visible=False)
    ax.grid(which="minor", color="white", linewidth=0.7)
    ax.tick_params(which="minor", length=0)
    ax.spines[:].set_visible(False)

    totals = costs.sum(axis=1)
    total_ax.barh(range(len(systems)), totals, color="#9B9ECE", height=0.53)
    span = totals.max()
    for row, total in enumerate(totals):
        total_ax.text(
            total + span * 0.045,
            row,
            f"${total:,.0f}",
            va="center",
            fontsize=6.5,
            color=INK,
        )
    total_ax.set_xlim(0, span * 1.55)
    total_ax.set_title(
        "Est. cost by system", loc="left", fontsize=6.8, color=INK, pad=7
    )
    total_ax.set_axis_off()

    totals_y = -0.046
    ax.text(
        -0.65,
        totals_y,
        "Est. cost by environment",
        transform=ax.get_xaxis_transform(),
        ha="right",
        va="center",
        fontsize=6.5,
        color=MUTED,
    )
    for col, total in enumerate(costs.sum(axis=0)):
        ax.text(
            col,
            totals_y,
            f"${total:,.0f}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="center",
            fontsize=6.5,
            color=INK,
        )

    color_ax = fig.add_axes((0.36, 0.046, 0.32, 0.015))
    colorbar = fig.colorbar(matrix, cax=color_ax, orientation="horizontal")
    colorbar.locator = FixedLocator([10**power for power in range(low, high + 1)])
    colorbar.formatter = StrMethodFormatter("${x:,.0f}")
    colorbar.update_ticks()
    colorbar.ax.tick_params(which="major", labelsize=6.5, length=2, colors=MUTED)
    colorbar.ax.minorticks_off()
    colorbar.outline.set_visible(False)
    colorbar.ax.set_title(
        "Estimated token cost per cell (log scale)",
        loc="left",
        fontsize=6.5,
        color=INK,
        pad=5,
    )

    fig.text(0.03, 0.935, "Model", fontsize=6.8, color=MUTED)
    fig.text(0.203, 0.935, "Agent", ha="right", fontsize=6.8, color=MUTED)
    save(fig, output_path("run_coverage_cost"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_CSV)
    args = parser.parse_args()
    draw(*load_coverage(args.data))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
