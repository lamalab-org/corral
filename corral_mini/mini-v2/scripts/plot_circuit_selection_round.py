"""Replot a logged two-edge replacement shortlist and the circuit carried forward."""

import csv
import gzip
import json
import logging
from dataclasses import dataclass

import lama_aesthetics as lama
import matplotlib.pyplot as plt
import numpy as np
from common import output_path, save
from matplotlib.lines import Line2D
from plot_circuit_candidate_selection import task_readings
from plot_circuit_search_timeline import (
    ENVIRONMENT,
    GRID,
    MUTED,
    REPORTS,
    candidate_edges,
    fingerprint,
    predict_resistances,
)

TASK = "task_5"
REPEAT = 3
ROUND_OUTPUT = 41
FOLLOW_UP = 42
CARRIED_COLOR = "#AB536E"
UNSEEN_COLOR = "#387A8B"


@dataclass(frozen=True)
class Fit:
    rank: int
    published: float
    unseen: float
    recorded_published: float
    edges: tuple


def collect():
    [task] = json.loads(
        (ENVIRONMENT.parent / "level_1" / f"tasks_json/{TASK}.json").read_text()
    )
    archive = REPORTS.parent / "level_1/react__kimi-k3.1-pro/report.json.gz"
    with gzip.open(archive, "rt") as stream:
        trial = json.load(stream)["task_results"][TASK]["trials"][REPEAT - 1]
    result = json.loads(trial["messages"][ROUND_OUTPUT]["content"])
    follow_up = json.loads(
        trial["messages"][FOLLOW_UP]["tool_calls"][0]["function"]["arguments"]
    )
    if "two0.json" not in follow_up["command"]:
        raise ValueError(
            f"Missing evidence for the circuit carried forward in {trial['trial_id']}"
        )
    if result["truncated"] or result["exit_code"] != 0:
        raise ValueError(f"Incomplete candidate round for {trial['trial_id']}")
    nodes, pairs, targets, n_public = task_readings(task)

    def evaluate(rank, edges, recorded):
        candidate = fingerprint(edges, nodes, task["num_resistors"])
        if candidate is None:
            raise ValueError(f"Invalid circuit at initial rank {rank}")
        prediction = predict_resistances(candidate, nodes, pairs)
        if prediction is None:
            raise ValueError(f"Could not simulate initial rank {rank}")
        residuals = prediction - targets
        public = float(np.sqrt(np.mean(residuals[:n_public] ** 2)))
        unseen = float(np.sqrt(np.mean(residuals[n_public:] ** 2)))
        if not np.isclose(public, recorded, atol=1e-6, rtol=0):
            raise ValueError(
                f"Recomputed public RMSE differs from the solver for rank {rank}"
            )
        return Fit(rank, public, unseen, recorded, candidate)

    stages = {"Initial screen": [], "After refitting": []}
    lines = result["output"].strip().splitlines()
    for initial, refined in zip(lines[::2], lines[1::2], strict=True):
        index, loss, _ = initial.split(maxsplit=2)
        rank = int(index) + 1
        [edges] = candidate_edges(initial, task["num_resistors"])
        if not refined.strip().startswith("refined "):
            raise ValueError(f"No refitted values for rank {rank}")
        refined_loss, values = refined.strip().removeprefix("refined ").split(" ", 1)
        refitted = [
            (a, b, value)
            for (a, b, _), value in zip(edges, json.loads(values), strict=True)
        ]
        stages["Initial screen"].append(evaluate(rank, edges, float(loss)))
        stages["After refitting"].append(evaluate(rank, refitted, float(refined_loss)))
    if [p.rank for p in stages["Initial screen"]] != list(range(1, 16)):
        raise ValueError("Expected the complete 15-candidate shortlist")
    return trial["trial_id"], n_public, len(pairs) - n_public, stages


def draw(stages):
    lama.get_style("main")
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.1, 3.28))
    fig.subplots_adjust(left=0.105, right=0.974, top=0.765, bottom=0.238, wspace=0.16)
    fig.text(
        0.105,
        0.965,
        "Which rewiring did the agent carry forward?",
        fontsize=13,
        va="top",
    )
    fig.text(
        0.105,
        0.884,
        "Kimi K3.1 Pro · ReAct · Level 1 task 5, repeat 3 · 15 shortlisted circuits",
        fontsize=8,
        va="top",
        color=MUTED,
    )
    for ax, (stage, fits) in zip(axes, stages.items(), strict=True):
        carried = fits[0]
        best_unseen = min(fits, key=lambda fit: fit.unseen)
        ax.set_title(stage, loc="left", fontsize=9, pad=5, fontweight="bold")
        ax.scatter(
            [fit.published for fit in fits],
            [fit.unseen for fit in fits],
            color="#93A0AC",
            s=20,
            linewidths=0,
            zorder=2,
        )
        ax.scatter(
            carried.published,
            carried.unseen,
            marker="*",
            color=CARRIED_COLOR,
            s=92,
            edgecolors="white",
            linewidths=0.55,
            zorder=3,
        )
        ax.scatter(
            best_unseen.published,
            best_unseen.unseen,
            marker="D",
            color=UNSEEN_COLOR,
            s=33,
            edgecolors="white",
            linewidths=0.55,
            zorder=3,
        )
        ax.grid(axis="both", color=GRID, lw=0.55)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", labelsize=7.5, length=0)
        if stage == "After refitting":
            best_published = min(fits, key=lambda fit: fit.published)
            ax.annotate(
                "Lowest published error",
                (best_published.published, best_published.unseen),
                xytext=(12, 12),
                textcoords="offset points",
                fontsize=7,
                color=MUTED,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.55},
            )
    axes[0].set_xlim(0.58, 3.18)
    axes[0].set_ylim(3.2, 22)
    axes[0].set_xticks([1, 2, 3])
    axes[0].set_yticks([5, 10, 15, 20])
    axes[0].set_ylabel("Unseen RMSE (Ω)", fontsize=8)
    fig.supxlabel("Published RMSE (Ω)", fontsize=8, y=0.132)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                color="#93A0AC",
                markersize=4,
                label="Other shortlisted circuit",
            ),
            Line2D(
                [],
                [],
                marker="*",
                linestyle="none",
                color=CARRIED_COLOR,
                markersize=8,
                label="Circuit carried forward",
            ),
            Line2D(
                [],
                [],
                marker="D",
                linestyle="none",
                color=UNSEEN_COLOR,
                markersize=4.5,
                label="Lowest unseen error",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.54, 0.026),
        ncols=3,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.2,
        fontsize=7.5,
    )
    return fig


def main():
    trace, public_pairs, unseen_pairs, stages = collect()
    output = output_path("circuit_selection_round")
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "trace_id",
                "stage",
                "initial_screen_rank",
                "carried_forward",
                "published_pairs",
                "unseen_pairs",
                "published_rmse_ohm",
                "unseen_rmse_ohm",
                "recorded_published_rmse_ohm",
                "edges_ohms",
            ]
        )
        for stage, fits in stages.items():
            writer.writerows(
                (
                    trace,
                    stage,
                    fit.rank,
                    fit.rank == 1,
                    public_pairs,
                    unseen_pairs,
                    fit.published,
                    fit.unseen,
                    fit.recorded_published,
                    json.dumps(fit.edges),
                )
                for fit in fits
            )
    fig = draw(stages)
    fig.savefig(output.with_suffix(".pdf"))
    save(fig, output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
