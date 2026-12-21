"""Show the unseen error of logged alternatives relative to their public-fit winner."""

import argparse
import csv
import gzip
import json
import logging
import lzma
import re
from dataclasses import dataclass

import lama_aesthetics as lama
import matplotlib.pyplot as plt
import numpy as np
from common import FAMILIES, ROOT, output_path, save
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter
from plot_circuit_candidate_selection import task_readings
from plot_circuit_search_timeline import (
    ENVIRONMENT,
    MUTED,
    REPORTS,
    TRACES,
    candidate_edges,
    fingerprint,
    predict_resistances,
    read_stdout,
)


@dataclass(frozen=True)
class Comparison:
    trial: str
    task: str
    model: str
    message: int
    rank: int
    published: float
    unseen: float
    best_published: float
    best_unseen: float
    weight: float


def native_stdout(message):
    """Unwrap the terminal output saved by each native scaffold."""
    if message["role"] != "tool":
        return ""
    name = message.get("name")
    content = message.get("content")
    if not isinstance(content, str):
        return ""
    if name == "Bash":
        return content
    if name == "commandExecution":
        return json.loads(content).get("aggregated_output") or ""
    if name != "terminal":
        return ""
    if content.lstrip().startswith("{"):
        return read_stdout(message)
    if "\x1b[?2004l" in content:
        # A PTY result may begin with echoed commands and heredoc source.
        # The final command output begins after bracketed paste is disabled.
        output = content.rsplit("\x1b[?2004l", 1)[-1].split("\x1b[?2004h", 1)[0]
        return re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", output)
    return ""


def recover_batches(trial, task, readings, read_output):
    nodes, pairs, targets, n_public = readings
    seen = set()
    batches = []
    for index, message in enumerate(trial["messages"]):
        candidates = set()
        for edges in candidate_edges(read_output(message), task["num_resistors"]):
            if candidate := fingerprint(edges, nodes, task["num_resistors"]):
                candidates.add(candidate)
        # Repeated polling can reprint an identical set of netlists.
        key = frozenset(candidates)
        if len(key) < 2 or key in seen:
            continue
        seen.add(key)
        by_wiring = {}
        for candidate in sorted(candidates):
            predictions = predict_resistances(candidate, nodes, pairs)
            if predictions is None:
                continue
            squared_errors = (predictions - targets) ** 2
            public = float(np.sqrt(np.mean(squared_errors[:n_public])))
            unseen = float(np.sqrt(np.mean(squared_errors[n_public:])))
            wiring = tuple((a, b) for a, b, _ in candidate)
            if wiring not in by_wiring or public < by_wiring[wiring][0]:
                by_wiring[wiring] = public, unseen
        if len(by_wiring) >= 2:
            batches.append((index, sorted(by_wiring.values(), key=lambda fit: fit[0])))
    return batches


def circuit_trials(native=False, *, include_readings=True, model_labels=None):
    if model_labels is None:
        model_labels = {model: name for name, model, _, _, _, _ in TRACES}
    manifest = json.loads((ROOT / "src/corral/subsets/corral_mini_v2.json").read_text())
    levels = manifest["tasks_by_environment"]["resistor_network"]
    for level, ids in levels.items():
        tasks = {
            task_id: json.loads(
                (ENVIRONMENT.parent / level / f"tasks_json/{task_id}.json").read_text()
            )[0]
            for task_id in ids
        }
        readings = (
            {task_id: task_readings(task) for task_id, task in tasks.items()}
            if include_readings
            else {}
        )
        for model, name in model_labels.items():
            agent = (
                next(f["native"] for f in FAMILIES.values() if model in f["models"])
                if native
                else "react"
            )
            [archive] = (REPORTS.parent / level / f"{agent}__{model}").glob(
                "report.json.*"
            )
            opener = gzip.open if archive.suffix == ".gz" else lzma.open
            with opener(archive, "rt") as stream:
                report = json.load(stream)["task_results"]
            if set(report) != set(ids) or any(
                len(result["trials"]) != 5 for result in report.values()
            ):
                raise ValueError(f"Unexpected Mini cohort for {level}/{model}")
            for task_id, result in report.items():
                for trial in result["trials"]:
                    yield (
                        name,
                        agent,
                        level,
                        tasks[task_id],
                        readings.get(task_id),
                        trial,
                    )


def collect(native=False):
    comparisons = []
    cohort = set()
    for name, _, level, task, readings, trial in circuit_trials(native):
        trace = trial["trial_id"]
        cohort.add(trace)
        batches = recover_batches(
            trial, task, readings, native_stdout if native else read_stdout
        )
        for message, values in batches:
            best_public, winner_unseen = values[0]
            weight = 1 / (len(batches) * (len(values) - 1))
            for rank, (public, unseen) in enumerate(values[1:], 2):
                comparisons.append(
                    Comparison(
                        trace,
                        f"L{level[-1]} {task['id']}",
                        name,
                        message,
                        rank,
                        public,
                        unseen,
                        best_public,
                        winner_unseen,
                        weight,
                    )
                )
    return comparisons, len(cohort)


def error_ratio(numerator, denominator):
    return max(1e-10, numerator) / max(1e-10, denominator)


def comparison_ratios(comparisons):
    return (
        np.array(
            [error_ratio(row.published, row.best_published) for row in comparisons]
        ),
        np.array([error_ratio(row.unseen, row.best_unseen) for row in comparisons]),
    )


def density_edges(x, y):
    left = 1.0
    right = 10 ** max(1, np.ceil(np.log10(x.max())))
    lower = 10 ** min(-1, np.floor(np.log10(y.min())))
    upper = 10 ** max(1, np.ceil(np.log10(y.max())))
    x_edges = np.geomspace(left, right, 22)
    y_edges = np.concatenate(
        (np.geomspace(lower, 1, 16), np.geomspace(1, upper, 16)[1:])
    )
    return x_edges, y_edges


def draw_density(ax, comparisons, edges):
    x, y = comparison_ratios(comparisons)
    trials = {row.trial for row in comparisons}
    weights = np.array([row.weight for row in comparisons]) / len(trials)
    x_edges, y_edges = edges
    density, _, _ = np.histogram2d(x, y, bins=(x_edges, y_edges), weights=100 * weights)
    if not np.isclose(density.sum(), 100):
        raise ValueError("Density must account for all included comparisons")
    mesh = ax.pcolormesh(
        x_edges,
        y_edges,
        np.ma.masked_equal(density.T, 0),
        cmap="Purples",
        norm=LogNorm(vmin=0.009, vmax=40),
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhline(1, color="#586270", ls="--", lw=1.0)
    ax.set_xlim(x_edges[0], x_edges[-1])
    ax.set_ylim(y_edges[0], y_edges[-1])
    ax.tick_params(axis="both", which="major", labelsize=7)
    ax.grid(visible=False)
    share = 100 * weights[y < 1 - 1e-10].sum()
    ax.text(
        0.96,
        0.055,
        f"{share:.0f}% predicted unseen readings better",
        transform=ax.transAxes,
        ha="right",
        fontsize=7.5,
        color="#343047",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2},
    )
    return mesh


def draw(comparisons, cohort_size, scaffold):
    lama.get_style("main")
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    fig.subplots_adjust(left=0.16, right=0.85, top=0.79, bottom=0.18)
    eligible = {row.trial for row in comparisons}
    batches = {(row.trial, row.message) for row in comparisons}
    mesh = draw_density(ax, comparisons, density_edges(*comparison_ratios(comparisons)))
    fig.colorbar(
        mesh, ax=ax, pad=0.045, format=FuncFormatter(lambda v, _: f"{v:g}%")
    ).set_label("Weighted comparisons per cell", fontsize=7)
    ax.set_xlabel("Published RMSE relative to the best public fit", fontsize=8.5)
    ax.set_ylabel("Unseen RMSE relative to the best public fit", fontsize=8.5)
    fig.text(
        0.16, 0.965, "How often did alternatives predict better?", fontsize=12, va="top"
    )
    fig.text(
        0.16,
        0.904,
        f"{scaffold} · {len(eligible)} of {cohort_size} trials · {len(batches)} logged batches",
        fontsize=8,
        va="top",
        color=MUTED,
    )
    fig.text(
        0.16,
        0.039,
        "Each comparison stays within a logged batch. Trials receive equal weight.",
        fontsize=6.9,
        color=MUTED,
    )
    return fig


def draw_both():
    groups = [collect(native) for native in (False, True)]
    pooled = [row for comparisons, _ in groups for row in comparisons]
    edges = density_edges(*comparison_ratios(pooled))
    lama.get_style("main")
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.1, 3.05))
    fig.subplots_adjust(left=0.115, right=0.84, top=0.77, bottom=0.24, wspace=0.11)
    for ax, (comparisons, total), scaffold in zip(
        axes, groups, ("ReAct", "Native coding"), strict=True
    ):
        mesh = draw_density(ax, comparisons, edges)
        trials = {row.trial for row in comparisons}
        ax.set_title(
            f"{scaffold} · {len(trials)} of {total} trials", fontsize=9, loc="left"
        )
        ax.set_xticks([1, 100, 1e4, 1e6])
        ax.set_yticks([1e-4, 1e-2, 1, 1e2, 1e4])
    cax = fig.add_axes((0.867, 0.24, 0.019, 0.53))
    bar = fig.colorbar(
        mesh,
        cax=cax,
        ticks=[0.01, 0.1, 1, 10, 40],
        format=FuncFormatter(lambda v, _: f"{v:g}%"),
    )
    bar.ax.tick_params(labelsize=7, length=2)
    bar.ax.minorticks_off()
    bar.set_label("Weighted comparisons per cell", fontsize=7.5)
    fig.text(
        0.115,
        0.96,
        "When did a rival circuit predict unseen readings better?",
        fontsize=11,
        va="top",
    )
    fig.supxlabel(
        "Published RMSE ratio (rival / public-fit winner)",
        x=0.477,
        y=0.08,
        fontsize=8.5,
    )
    axes[0].set_ylabel("Unseen RMSE ratio\n(rival / public-fit winner)", fontsize=8.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--native",
        action="store_true",
        help="Use the native coding scaffold for each model.",
    )
    mode.add_argument(
        "--both", action="store_true", help="Draw both scaffolds side by side."
    )
    args = parser.parse_args()
    if args.both:
        output = output_path("circuit_selection_density_both")
        fig = draw_both()
        fig.savefig(output.with_suffix(".pdf"))
        save(fig, output)
        return
    native = args.native
    comparisons, total = collect(native)
    output = output_path(
        "circuit_selection_density_native" if native else "circuit_selection_density"
    )
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "trace_id",
                "task",
                "model",
                "message_index",
                "published_rank",
                "published_rmse_ohm",
                "unseen_rmse_ohm",
                "winner_published_rmse_ohm",
                "winner_unseen_rmse_ohm",
                "published_ratio",
                "unseen_ratio",
                "trial_weight",
            ]
        )
        writer.writerows(
            (
                row.trial,
                row.task,
                row.model,
                row.message,
                row.rank,
                row.published,
                row.unseen,
                row.best_published,
                row.best_unseen,
                error_ratio(row.published, row.best_published),
                error_ratio(row.unseen, row.best_unseen),
                row.weight,
            )
            for row in comparisons
        )
    fig = draw(comparisons, total, "Native coding" if native else "ReAct")
    fig.savefig(output.with_suffix(".pdf"))
    save(fig, output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
