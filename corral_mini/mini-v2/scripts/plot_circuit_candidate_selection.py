"""Compare recovered circuit candidates on published and held-out readings."""

import csv
import gzip
import json
import logging
from dataclasses import dataclass
from itertools import combinations

import lama_aesthetics as lama
import matplotlib.pyplot as plt
import numpy as np
from common import ROOT, output_path, save
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from plot_circuit_search_timeline import (
    ENVIRONMENT,
    GRID,
    MUTED,
    REPORTS,
    TRACES,
    candidate_edges,
    fingerprint,
    predict_resistances,
    read_stdout,
    submission_edges,
)


@dataclass(frozen=True)
class Candidate:
    message: int
    edges: tuple
    published: float
    held_out: float
    values_allowed: bool


@dataclass(frozen=True)
class Trial:
    model: str
    task: str
    trace_id: str
    passed: bool
    published_pairs: int
    held_out_pairs: int
    candidates: list[Candidate]
    submission: Candidate | None


def task_readings(task):
    published = task["initial_input"]["measurements"]
    nodes = sorted({row[key] for row in published for key in ("node_a", "node_b")})
    observed_pairs = {
        tuple(sorted((row["node_a"], row["node_b"]))) for row in published
    }
    unseen = [
        {"node_a": a, "node_b": b}
        for a, b in combinations(nodes, 2)
        if (a, b) not in observed_pairs
    ]
    reference = submission_edges(
        json.dumps(task["scoring_params"]["expected_topology"])
    )
    reference = fingerprint(reference, nodes, task["num_resistors"])
    if reference is None or not unseen:
        raise ValueError(f"No valid reference or held-out node pairs for {task['id']}")
    simulated = predict_resistances(reference, nodes, published + unseen)
    if simulated is None:
        raise ValueError(f"Unsolvable reference for {task['id']}")
    rounded = np.array([round(float(v), 3) for v in simulated])
    if not np.allclose(
        rounded[: len(published)],
        [row["resistance"] for row in published],
        atol=1e-10,
        rtol=0,
    ):
        raise ValueError(
            f"Reference does not reproduce the published readings for {task['id']}"
        )
    return nodes, published + unseen, rounded, len(published)


def recover(trial, task, readings, read_output=read_stdout):
    nodes, pairs, targets, n_public = readings
    pool = set(task["scoring_params"]["allowed_resistor_values"])
    tolerance = task["scoring_params"]["measurement_tolerance"]

    def score(edges, message):
        candidate = fingerprint(edges, nodes, task["num_resistors"])
        if candidate is None:
            return None
        values = predict_resistances(candidate, nodes, pairs)
        if values is None:
            return None
        errors = np.abs(values - targets) / tolerance
        return Candidate(
            message,
            candidate,
            float(max(errors[:n_public])),
            float(max(errors[n_public:])),
            all(v in pool for _, _, v in candidate),
        )

    submissions = [
        call["arguments"]["answer"]
        for call in trial["tool_calls"]
        if call["tool_name"] == "submit_answer"
        and call.get("status") == "completed"
        and call.get("result") == "answer accepted"
        and isinstance(call.get("arguments"), dict)
        and isinstance(call["arguments"].get("answer"), str)
    ]
    if len(set(submissions)) > 1:
        raise ValueError(f"Multiple accepted answers for {trial['trial_id']}")

    accepted = submissions[0] if submissions else None
    messages = trial["messages"]
    snapshots = {}
    submit_index = len(messages)
    for index, message in enumerate(messages):
        if accepted is not None and message["role"] == "assistant":
            for call in message.get("tool_calls") or []:
                function = call.get("function", {})
                if function.get("name") != "submit_answer":
                    continue
                try:
                    args = json.loads(function.get("arguments", "{}"))
                except (TypeError, json.JSONDecodeError):
                    continue
                if isinstance(args, dict) and args.get("answer") == accepted:
                    submit_index = index
                    break
        if index >= submit_index:
            break
        for edges in candidate_edges(read_output(message), task["num_resistors"]):
            if candidate := score(edges, index):
                snapshots.setdefault(candidate.edges, candidate)
    try:
        submitted = (
            score(submission_edges(accepted), submit_index) if accepted else None
        )
    except (ValueError, KeyError, TypeError):
        submitted = None
    if trial["success"] and (
        submitted is None or submitted.published > 1 or not submitted.values_allowed
    ):
        raise ValueError(
            f"Recovered submission does not reproduce the pass for {trial['trial_id']}"
        )
    return list(snapshots.values()), submitted


def collect():
    manifest = json.loads((ROOT / "src/corral/subsets/corral_mini_v2.json").read_text())
    levels = manifest["tasks_by_environment"]["resistor_network"]
    trials = []
    for level, ids in levels.items():
        configs = {
            task_id: json.loads(
                (ENVIRONMENT.parent / level / f"tasks_json/{task_id}.json").read_text()
            )[0]
            for task_id in ids
        }
        readings = {task_id: task_readings(task) for task_id, task in configs.items()}
        for name, model, _, _, _, _ in TRACES:
            with gzip.open(
                REPORTS.parent / level / f"react__{model}/report.json.gz", "rt"
            ) as stream:
                report = json.load(stream)["task_results"]
            if set(report) != set(ids) or any(
                len(result["trials"]) != 5 for result in report.values()
            ):
                raise ValueError(f"Unexpected Mini cohort for {level}/{model}")
            for task_id, result in report.items():
                target = readings[task_id]
                for trial in result["trials"]:
                    candidates, submission = recover(trial, configs[task_id], target)
                    trials.append(
                        Trial(
                            name,
                            f"L{level[-1]} task {task_id.rsplit('_', 1)[1]}",
                            trial["trial_id"],
                            trial["success"],
                            target[-1],
                            len(target[1]) - target[-1],
                            candidates,
                            submission,
                        )
                    )
    return trials


def draw(trials):
    lama.get_style("main")
    fig, grid = plt.subplots(2, 3, figsize=(7.1, 5.2), sharex="row", sharey="row")
    fig.subplots_adjust(
        left=0.105, right=0.982, top=0.84, bottom=0.15, hspace=0.87, wspace=0.16
    )
    fig.text(
        0.105,
        0.974,
        "Do better circuit fits predict unseen readings?",
        fontsize=13,
        va="top",
    )
    fig.text(
        0.105,
        0.928,
        "Corral-Mini v2 · Six circuit tasks · Latest ReAct models",
        fontsize=8,
        va="top",
        color=MUTED,
    )

    for i, (model, _, _, color, _, _) in enumerate(TRACES):
        ax, change = grid[:, i]
        model_trials = [trial for trial in trials if trial.model == model]
        snapshots = [p for trial in model_trials for p in trial.candidates]
        submitted = [trial.submission for trial in model_trials if trial.submission]
        ax.set_title(
            model, loc="left", fontsize=9, color=color, pad=5, fontweight="bold"
        )
        ax.scatter(
            [p.published for p in snapshots],
            [p.held_out for p in snapshots],
            color=color,
            s=12,
            alpha=0.20,
            linewidths=0,
            zorder=2,
        )
        ax.scatter(
            [p.published for p in submitted],
            [p.held_out for p in submitted],
            color=color,
            edgecolors="white",
            marker="*",
            s=37,
            linewidths=0.45,
            zorder=3,
        )
        ax.axhline(1, ls="--", color=MUTED, lw=0.6)
        ax.axvline(1, ls="--", color=MUTED, lw=0.6)
        ax.fill_between([0.3, 1], 1, 5e5, color="#F6E5D5", zorder=0)
        both_improved = compared = 0
        for trial in model_trials:
            last = trial.submission
            if last is None or not trial.candidates:
                continue
            first = trial.candidates[0]
            if first.edges == last.edges:
                continue
            compared += 1
            both_improved += (
                last.published < first.published and last.held_out < first.held_out
            )
            change.scatter(
                last.published / max(first.published, 1e-10),
                last.held_out / max(first.held_out, 1e-10),
                s=24,
                color=color,
                alpha=0.78,
                edgecolors="white",
                linewidths=0.45,
                zorder=3,
            )
        change.axhline(1, color=MUTED, ls="--", lw=0.6)
        change.axvline(1, color=MUTED, ls="--", lw=0.6)
        change.fill_between([4e-6, 1], 1, 4, color="#F6E5D5", zorder=0)
        change.set_title(
            f"{both_improved}/{compared} improved on both",
            loc="left",
            fontsize=8,
            pad=5,
            color=color,
        )
        for panel in (ax, change):
            panel.set_xscale("log")
            panel.set_yscale("log")
            panel.tick_params(axis="both", which="major", length=0, labelsize=7)
            panel.tick_params(axis="both", which="minor", length=0)
            panel.grid(axis="both", which="major", color=GRID, lw=0.45)
            panel.set_axisbelow(True)

    grid[0, 0].set_ylabel("Held-out error\n÷ scoring tolerance", fontsize=8)
    grid[1, 0].set_ylabel(
        "Held-out error ratio\nSubmission ÷ first candidate", fontsize=8
    )
    grid[0, 1].set_xlabel("Published error ÷ scoring tolerance", fontsize=8)
    grid[1, 1].set_xlabel(
        "Published error ratio · Submission ÷ first candidate", fontsize=8
    )
    grid[0, 0].set_xlim(0.30, 5e5)
    grid[0, 0].set_ylim(0.30, 5e5)
    grid[0, 0].set_xticks([1, 100, 10000], ["1", "100", "10,000"])
    grid[0, 0].set_yticks([1, 100, 10000], ["1", "100", "10,000"])
    grid[1, 0].set_xlim(4e-6, 120)
    grid[1, 0].set_ylim(4e-6, 4)
    fig.text(
        0.105,
        0.506,
        "What changes between the first recovered candidate and the submission?",
        fontsize=8,
        color=MUTED,
        va="top",
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=MUTED,
                marker="o",
                linestyle="none",
                markersize=4,
                alpha=0.55,
                label="Candidate recovered from trace",
            ),
            Line2D(
                [],
                [],
                color=MUTED,
                marker="*",
                linestyle="none",
                markersize=7,
                label="Submission",
            ),
            Patch(facecolor="#F6E5D5", label="Favors published readings"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.55, 0.027),
        ncols=3,
        frameon=False,
        fontsize=7,
    )
    return fig


def main():
    trials = collect()
    output = output_path("circuit_candidate_selection")
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "task",
                "trace_id",
                "benchmark_passed",
                "published_pairs",
                "held_out_pairs",
                "message_index",
                "kind",
                "published_error_over_tolerance",
                "held_out_error_over_tolerance",
                "all_values_allowed",
                "edges_ohms",
            ]
        )
        for trial in trials:
            points = [("snapshot", p) for p in trial.candidates]
            if trial.submission:
                points.append(("submission", trial.submission))
            for kind, p in points:
                writer.writerow(
                    (
                        trial.model,
                        trial.task,
                        trial.trace_id,
                        trial.passed,
                        trial.published_pairs,
                        trial.held_out_pairs,
                        p.message,
                        kind,
                        p.published,
                        p.held_out,
                        p.values_allowed,
                        json.dumps(p.edges),
                    )
                )
    fig = draw(trials)
    fig.savefig(output.with_suffix(".pdf"))
    save(fig, output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
