"""Audit which readings distinguish circuit candidates and the fit of submissions."""

import csv
import json
import logging
from dataclasses import asdict, dataclass

import lama_aesthetics as lama
import matplotlib.pyplot as plt
import numpy as np
from common import output_path, save
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from plot_circuit_candidate_selection import recover, task_readings
from plot_circuit_search_timeline import (
    ENVIRONMENT,
    GRID,
    MUTED,
    predict_resistances,
    read_stdout,
)
from plot_circuit_selection_density import circuit_trials, native_stdout
from plot_circuit_selection_round import TASK
from plot_circuit_selection_round import collect as collect_shortlist

COLORS = {
    "Opus 5.5": "#70A0AF",
    "GPT-6.1 Sol": "#331E38",
    "Kimi K3.1 Pro": "#A01A7D",
}


@dataclass
class Decision:
    trace_id: str
    task: str
    model: str
    agent: str
    scaffold: str
    benchmark_pass: bool
    status: str
    rival_wirings: int
    ruled_out_wirings: int
    submitted_error: float | None
    best_observed_error: float | None

    @property
    def gap(self):
        return self.submitted_error - self.best_observed_error


def collect_decisions():
    rows = []
    for native in (False, True):
        for model, agent, level, task, readings, trial in circuit_trials(native):
            candidates, submitted = recover(
                trial, task, readings, native_stdout if native else read_stdout
            )
            candidates = [
                candidate for candidate in candidates if candidate.values_allowed
            ]
            rivals = {}
            if submitted is None:
                status = "No recoverable submission"
            elif not submitted.values_allowed:
                status = "Submission outside value pool"
            else:
                submitted_wiring = tuple((a, b) for a, b, _ in submitted.edges)
                for candidate in candidates:
                    wiring = tuple((a, b) for a, b, _ in candidate.edges)
                    if wiring != submitted_wiring:
                        rivals[wiring] = min(
                            candidate.published, rivals.get(wiring, float("inf"))
                        )
                status = "Included" if rivals else "No distinct eligible rival"
                if submitted.message == len(trial["messages"]):
                    raise ValueError(
                        f"Unknown submission position for {trial['trial_id']}"
                    )

            rows.append(
                Decision(
                    trial["trial_id"],
                    f"L{level[-1]} {task['id']}",
                    model,
                    agent,
                    "Native coding" if native else "ReAct",
                    trial["success"],
                    status,
                    len(rivals),
                    sum(error > 1 for error in rivals.values()),
                    submitted.published if submitted else None,
                    min([submitted.published] + [c.published for c in candidates])
                    if submitted and submitted.values_allowed
                    else None,
                )
            )
    return rows


def collect_readings():
    trace, n_public, _, stages = collect_shortlist()
    [task] = json.loads(
        (ENVIRONMENT.parent / "level_1" / f"tasks_json/{TASK}.json").read_text()
    )
    nodes, pairs, targets, _ = task_readings(task)
    fits = stages["Initial screen"]
    predictions = np.stack(
        [predict_resistances(fit.edges, nodes, pairs) for fit in fits]
    )
    tolerance = task["scoring_params"]["measurement_tolerance"]
    return trace, pairs, targets, predictions, tolerance, n_public


def draw(readings, decisions):
    _, pairs, targets, predictions, tolerance, n_public = readings
    errors = abs(predictions - targets) / tolerance
    lama.get_style("main")
    fig = plt.figure(figsize=(7.1, 6.35))
    grid = fig.add_gridspec(
        2,
        2,
        left=0.135,
        right=0.96,
        top=0.856,
        bottom=0.147,
        hspace=0.92,
        wspace=0.17,
        height_ratios=(1.03, 1),
    )
    ax = fig.add_subplot(grid[0, :])
    cmap = plt.get_cmap("Purples").with_extremes(under="#F3F4F6")
    upper = 10 ** np.ceil(np.log10(errors.max()))
    mesh = ax.imshow(
        errors.clip(min=1e-10),
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        norm=LogNorm(vmin=1, vmax=upper),
        extent=(0, len(pairs), len(errors), 0),
    )
    ax.axvline(n_public, color="white", lw=1.6)
    ax.axhspan(0, 1, fill=False, edgecolor=COLORS["Kimi K3.1 Pro"], lw=1.15)
    for x, label in (
        (n_public / 2, f"{n_public} published readings"),
        ((n_public + len(pairs)) / 2, f"{len(pairs) - n_public} unseen readings"),
    ):
        ax.text(
            x,
            1.03,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8,
            color=MUTED,
        )
    ax.set_xticks([])
    ax.set_yticks([0.5, 4.5, 9.5, 14.5], labels=["1", "5", "10", "15"])
    ax.set_ylabel("Initial fit rank", fontsize=8)
    ax.tick_params(axis="y", labelsize=7.5, length=0)
    ax.grid(visible=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cax = fig.add_axes((0.522, 0.531, 0.20, 0.012))
    cbar = fig.colorbar(
        mesh,
        cax=cax,
        orientation="horizontal",
        extend="min",
        ticks=[1, 100, int(upper)],
        format=FuncFormatter(lambda value, _: f"{value:,.0f}\u00d7"),
    )
    cbar.ax.tick_params(labelsize=7, length=2)
    cbar.ax.xaxis.set_minor_locator(NullLocator())
    fig.text(
        0.135,
        0.532,
        "Outlined row  Wiring carried forward",
        fontsize=7.5,
        color=COLORS["Kimi K3.1 Pro"],
        va="center",
    )
    fig.text(0.75, 0.532, "Absolute error / tolerance", fontsize=7.5, va="center")
    fig.text(0.038, 0.957, "a", fontsize=10, fontweight="bold")
    fig.text(0.135, 0.957, "Which readings distinguish the circuits?", fontsize=12)
    fig.text(
        0.135,
        0.920,
        "Kimi K3.1 Pro · ReAct · Level 1 task 5, repeat 3",
        fontsize=8,
        color=MUTED,
    )

    fig.text(0.038, 0.453, "b", fontsize=10, fontweight="bold")
    fig.text(0.135, 0.453, "Did the agent submit its best fit?", fontsize=12)
    left = fig.add_subplot(grid[1, 0])
    right = fig.add_subplot(grid[1, 1], sharey=left)
    largest_gap = max(row.gap for row in decisions if row.status == "Included")
    highest = max(1, int(np.ceil(np.log10(1 + largest_gap))))
    ticks = [0] + [10**exponent for exponent in range(highest + 1)]
    ticks = [tick for tick in ticks if tick <= max(1, largest_gap * 1.35)]
    for ax, scaffold in zip((left, right), ("ReAct", "Native coding"), strict=True):
        group = [row for row in decisions if row.scaffold == scaffold]
        included = [row for row in group if row.status == "Included"]
        ax.set_title(
            f"{scaffold} · {len(included)} of {len(group)} trials",
            loc="left",
            fontsize=8,
            pad=5,
        )
        ax.set_xscale("function", functions=(np.log1p, np.expm1))
        ax.set_xlim(0.75, 58)
        ax.set_xticks([1, 2, 5, 10, 20, 50])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yscale("function", functions=(np.log1p, np.expm1))
        ax.set_ylim(-0.55, max(1.3, largest_gap * 1.38))
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        ax.axhline(0, color=MUTED, lw=0.75, zorder=1)
        ax.grid(axis="both", color=GRID, lw=0.55)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", labelsize=7.5, length=0)
        # Exact ties share a position. A count label preserves the number of trials.
        positions = {}
        for row in included:
            key = row.ruled_out_wirings, round(row.gap, 8)
            positions.setdefault(key, []).append(row)
        for (x, y), rows in positions.items():
            for offset, row in zip(
                np.linspace(-0.09, 0.09, len(rows)) if len(rows) > 1 else [0],
                sorted(rows, key=lambda row: row.model),
                strict=True,
            ):
                ax.scatter(
                    np.expm1(np.log1p(x) + offset),
                    y,
                    s=22,
                    color=COLORS[row.model],
                    marker="o" if row.benchmark_pass else "x",
                    linewidths=0.8,
                    alpha=0.8,
                    zorder=3,
                )
            if len(rows) > 1:
                ax.annotate(
                    f"{len(rows)}",
                    (x, y),
                    xytext=(0, 6),
                    ha="center",
                    textcoords="offset points",
                    fontsize=6.5,
                    color=MUTED,
                )
    right.tick_params(labelleft=False)
    left.set_ylabel("Extra maximum error\n(in scoring tolerances)", fontsize=8)
    fig.supxlabel(
        "Number of rival wirings ruled out by published readings",
        x=0.55,
        y=0.077,
        fontsize=8.5,
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                color=color,
                label=model,
                markersize=4.5,
            )
            for model, color in COLORS.items()
        ]
        + [
            Line2D(
                [],
                [],
                marker=marker,
                linestyle="none",
                color=MUTED,
                label=label,
                markersize=4.5,
            )
            for marker, label in (("o", "Pass"), ("x", "Fail"))
        ],
        loc="lower center",
        bbox_to_anchor=(0.55, 0.016),
        ncols=5,
        frameon=False,
        fontsize=7.5,
        handletextpad=0.3,
        columnspacing=1.1,
    )
    return fig


def main():
    readings = collect_readings()
    decisions = collect_decisions()
    output = output_path("circuit_evidence_decisions")
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(asdict(decisions[0])), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(map(asdict, decisions))
    trace, pairs, targets, predictions, tolerance, n_public = readings
    with output.with_name(output.stem + "_readings.csv").open(
        "w", newline=""
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "trace_id",
                "initial_rank",
                "carried_forward",
                "published",
                "node_a",
                "node_b",
                "reference_ohm",
                "predicted_ohm",
                "tolerance_ohm",
            ]
        )
        for rank, predicted in enumerate(predictions, 1):
            writer.writerows(
                (
                    trace,
                    rank,
                    rank == 1,
                    i < n_public,
                    pair["node_a"],
                    pair["node_b"],
                    target,
                    value,
                    tolerance,
                )
                for i, (pair, target, value) in enumerate(
                    zip(pairs, targets, predicted, strict=True)
                )
            )
    fig = draw(readings, decisions)
    fig.savefig(output.with_suffix(".pdf"))
    save(fig, output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
