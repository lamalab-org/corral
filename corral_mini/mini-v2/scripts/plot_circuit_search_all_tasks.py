"""Summarize recovered circuit fits and recorded search actions across Mini v2."""

import csv
import gzip
import json
import logging
import re
from collections import defaultdict
from pathlib import PurePosixPath
from statistics import mean

import lama_aesthetics as lama
import matplotlib.pyplot as plt
import numpy as np
from common import ROOT, output_path, save
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from plot_activity_steps import MODEL_ONLY, recorded_steps
from plot_circuit_search_timeline import (
    ENVIRONMENT,
    GRID,
    MUTED,
    REPORTS,
    TRACES,
    candidate_edges,
    fingerprint,
    max_error,
    read_stdout,
    submission_edges,
)

BINS = 20
ACTIONS = {
    "Value fitting": "#468A98",
    "Pruning": "#C08A31",
    "Pinning": "#B6557B",
    "Edge swaps / rewiring": "#496EA9",
    "Annealing / global search": "#8263A3",
    "Perturbation / restarts": "#7C8240",
    "Verification": "#4F9564",
    "Submission": "#AD7044",
    MODEL_ONLY: "#BBC3CF",
    "Other tool": "#EBEDF0",
}
OTHER_TOOL = "Other tool"
TOOL_CATEGORIES = {
    "submit_answer": "Submission",
    "validate_circuit_topology": "Verification",
    "simulate_circuit_resistance": "Verification",
}
WRITE = re.compile(r"\bcat\s*>\s*['\"]?([^\s'\";<>]+\.py)\s*<<[^\n]*\n")
LAUNCH = re.compile(r"\bpython(?:3(?:\.\d+)?)?\s+(?:-u\s+)?['\"]?([^\s'\";<>]+\.py)\b")
METHODS = (
    (
        "Pinning",
        r"\b(?:pinning|pinned|fixed_edges|fixed_vals|fixed_values|fixed_pairs)\b"
        r"|\b(?:not in fixed\b|in fixed\.items\(|len\(fixed\)|es\s*-\s*fixed\b)"
        r"|\b(?:fixed|pinned)\w*\.py\b"
        r"|(?s:\bfixed\s*=\s*[\[{].*?\bfor [^\n]{1,60} in fixed\b)",
    ),
    (
        "Pruning",
        r"backward[_ -]elimination|best[_ -]removal|\bprun(?:e|ing)\("
        r"|(?:#|print\(|def )[^\n]*\bprun(?:e|ing)\b"
        r"|\b(?:back|prune)\w*\.py\b",
    ),
    (
        "Annealing / global search",
        r"anneal|metropolis|reheat|cooling|basinhopping|differential_evolution"
        r"|dual_annealing|\b(?:beam\w*|dsa\d*|sa\d*)\.py\b",
    ),
    (
        "Perturbation / restarts",
        r"perturb|random[_ -]restart|\brandom kick\b|\bkick\w*\.py\b",
    ),
    (
        "Edge swaps / rewiring",
        r"topology[_ -](?:swap|search)|edge[_ -](?:swap|replace|remov|exchange|search)"
        r"|\b(?:swap|greedy)\w*\.py\b|\b(?:swap|rewire)\w*\(",
    ),
    (
        "Value fitting",
        r"least_squares|lsq_linear|\b(?:nnls|minimize)\(|\b(?:fit|refine|quantfit)\w*\.py\b",
    ),
    (
        "Verification",
        r"all_pass|max(?:imum)?[_ ](?:abs(?:olute)?[_ ])?(?:error|err)\b"
        r"|\b(?:verify|validate|check)\w*\.py\b",
    ),
)


def command_category(command, scripts):
    # Remember heredoc scripts and resolve subsequent Python launches to their
    # stored source. Creating, editing, or polling a file alone is Other.
    program = []
    remaining = command
    while match := WRITE.search(remaining):
        prefix, body, remaining = split_heredoc(remaining, match)
        program.append(prefix)
        scripts[PurePosixPath(match[1]).name] = body
    program.append(remaining)
    executable = "\n".join(program)
    launches = LAUNCH.findall(executable)
    if not launches and not re.search(
        r"\bpython(?:3(?:\.\d+)?)?\s+(?:-\s+<<|-c\b)", executable
    ):
        return OTHER_TOOL
    code = "\n".join(
        [executable, *(scripts.get(PurePosixPath(p).name, "") for p in launches)]
    )
    return next(
        (
            category
            for category, pattern in METHODS
            if re.search(pattern, code, re.IGNORECASE)
        ),
        OTHER_TOOL,
    )


def split_heredoc(command, match):
    header = command[match.start() : match.end()]
    delimiter = header.split("<<", 1)[1].strip().strip("'\"")
    end = re.search(rf"(?m)^{re.escape(delimiter)}\s*$", command[match.end() :])
    if end is None:
        return command[: match.start()], command[match.end() :], ""
    return (
        command[: match.start()],
        command[match.end() : match.end() + end.start()],
        command[match.end() + end.end() :],
    )


def candidate_error(answer, context, seen, tolerance):
    nodes, count, measurements = context
    try:
        topology = answer if isinstance(answer, list) else submission_edges(answer)
        candidate = fingerprint(topology, nodes, count)
    except (ValueError, KeyError, TypeError):
        return None
    if candidate is None or candidate in seen:
        return None
    seen.add(candidate)
    error = max_error(candidate, nodes, measurements)
    return max(error / tolerance, 1e-8) if error is not None else None


def analyze_trial(trial, task):
    messages = trial["messages"]
    context = (
        sorted(
            {
                m[key]
                for m in task["initial_input"]["measurements"]
                for key in ("node_a", "node_b")
            }
        ),
        task["num_resistors"],
        task["initial_input"]["measurements"],
    )
    tolerance = task["scoring_params"]["measurement_tolerance"]
    scripts, pending = {}, {}
    steps = []
    observations = defaultdict(list)
    seen = set()
    counted_receipts = set()
    final_candidates = []

    for index, message in enumerate(messages):
        if message["role"] == "assistant":
            calls = message.get("tool_calls") or []
            if not calls and (
                message.get("content") or message.get("reasoning_content")
            ):
                steps.append(MODEL_ONLY)
            for call in calls:
                function = call.get("function", {})
                tool = function.get("name", "")
                step = len(steps)
                steps.append(TOOL_CATEGORIES.get(tool, OTHER_TOOL))
                try:
                    arguments = json.loads(function.get("arguments") or "{}")
                except (TypeError, json.JSONDecodeError):
                    continue
                if isinstance(arguments, dict) and call.get("id"):
                    pending[call["id"]] = step, tool, arguments
        if message["role"] != "tool":
            continue
        receipt = message.get("tool_call_id") or index
        if receipt in counted_receipts:
            continue
        counted_receipts.add(receipt)
        if entry := pending.pop(receipt, None):
            step, tool, args = entry
            if tool == "terminal":
                steps[step] = command_category(str(args.get("command", "")), scripts)
            elif tool == "write_file" and args.get("path") and args.get("content"):
                scripts[PurePosixPath(args["path"]).name] = args["content"]
            elif tool == "submit_answer":
                final_candidates.append((len(steps), args.get("answer", "")))
        for edges in candidate_edges(read_stdout(message), context[1]):
            error = candidate_error(edges, context, seen, tolerance)
            if error is not None:
                observations[len(steps)].append(error)

    # Some archived submit receipts lack a matched structured message. Include
    # their saved answer at trial end, where it first becomes available here.
    matched = {answer for _, answer in final_candidates if isinstance(answer, str)}
    final_candidates.extend(
        (len(steps), answer)
        for call in trial["tool_calls"]
        if call["tool_name"] == "submit_answer"
        and isinstance(call.get("arguments"), dict)
        and isinstance(answer := call["arguments"].get("answer"), str)
        and answer not in matched
    )
    # Process submissions separately so a later echoed netlist cannot hide an
    # earlier submission. Identical candidates collapse in the best-so-far.
    for index, answer in final_candidates:
        error = candidate_error(answer, context, set(), tolerance)
        if error is not None:
            observations[index].append(error)

    best = float("inf")
    by_bin = defaultdict(list)
    if len(steps) != len(recorded_steps(trial, "react")):
        raise ValueError(f"Recorded steps disagree for {trial['trial_id']}")
    for completed, errors in observations.items():
        position = max(0, (completed * BINS - 1) // max(1, len(steps)))
        by_bin[position].extend(errors)
    values = []
    for decile in range(BINS):
        best = min(best, *by_bin.get(decile, [best]))
        values.append(best if np.isfinite(best) else None)
    return values, normalized_action_shares(steps), len(steps)


def normalized_action_shares(steps):
    """Split each step across the normalized bins it occupies."""
    shares = [dict.fromkeys(ACTIONS, 0.0) for _ in range(BINS)]
    count = len(steps)
    for i, category in enumerate(steps):
        start, stop = i * BINS, (i + 1) * BINS
        for position in range(start // count, (stop - 1) // count + 1):
            overlap = min(stop, (position + 1) * count) - max(start, position * count)
            shares[position][category] += overlap / count
    return shares


def collect():
    manifest = json.loads((ROOT / "src/corral/subsets/corral_mini_v2.json").read_text())
    task_names = manifest["tasks_by_environment"]["resistor_network"]
    cohorts = {}
    task_labels = {
        (level, task_id): f"L{level[-1]} task {task_id.rsplit('_', 1)[1]}"
        for level, ids in task_names.items()
        for task_id in ids
    }
    for label, model, _, color, _, _ in TRACES:
        rows = []
        for level, tasks in task_names.items():
            archive = REPORTS.parent / level / f"react__{model}/report.json.gz"
            with gzip.open(archive, "rt") as stream:
                report = json.load(stream)["task_results"]
            if set(report) != set(tasks):
                raise ValueError(f"{archive} does not match the Mini v2 task set")
            for task_id in tasks:
                [task] = json.loads(
                    (
                        ENVIRONMENT.parent / level / f"tasks_json/{task_id}.json"
                    ).read_text()
                )
                trials = report[task_id]["trials"]
                if len(trials) != 5:
                    raise ValueError(f"Expected five trials in {archive}/{task_id}")
                for trial in trials:
                    values, actions, steps = analyze_trial(trial, task)
                    rows.append(
                        (
                            task_labels[level, task_id],
                            trial["trial_id"],
                            trial["success"],
                            values,
                            actions,
                            steps,
                        )
                    )
        cohorts[label] = color, rows
    return cohorts


def draw(cohorts):
    lama.get_style("main")
    fig, grid = plt.subplots(
        6,
        1,
        figsize=(7.1, 7.3),
        sharex=True,
        gridspec_kw={"height_ratios": [3.15, 1.15] * len(cohorts)},
    )
    fig.subplots_adjust(left=0.135, right=0.975, top=0.854, bottom=0.139, hspace=0.37)
    fig.text(
        0.135, 0.974, "How circuit search changes over a trial", fontsize=14, va="top"
    )
    fig.text(
        0.135,
        0.937,
        "Corral-Mini v2 · ReAct · Six tasks, five trials per task and model",
        fontsize=9,
        color=MUTED,
        va="top",
    )
    edges = np.linspace(0, 100, BINS + 1)
    x = edges[1:]
    for (model, (color, rows)), ax, strip in zip(
        cohorts.items(), grid[::2], grid[1::2], strict=True
    ):
        if ax is not grid[0]:
            ax.sharey(grid[0])
        ax.set_title(
            model, loc="left", fontsize=10, color=color, fontweight="bold", pad=5
        )
        recovered = sum(values[-1] is not None for _, _, _, values, _, _ in rows)
        ax.set_title(
            f"Fit recovered in {recovered}/{len(rows)} trials",
            loc="right",
            fontsize=8,
            color=MUTED,
            pad=5,
        )
        ax.set_yscale("log")
        ax.axhline(1, color=MUTED, lw=0.7, ls="--", zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.45)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="both", labelsize=7, length=0)
        ax.set_yticks([1, 100, 10000], ["1", "100", "10,000"])
        aggregate, coverage = [], []
        for _, _, _, values, _, _ in rows:
            ax.plot(x, np.array(values, dtype=float), color=color, alpha=0.20, lw=0.72)
        for i in range(BINS):
            by_task = defaultdict(list)
            for task, _, _, values, _, _ in rows:
                if values[i] is not None:
                    by_task[task].append(values[i])
            aggregate.append(
                mean(mean(v) for v in by_task.values()) if by_task else np.nan
            )
            coverage.append(sum(map(len, by_task.values())))
        ax.plot(x, aggregate, color="white", lw=3, zorder=4)
        ax.plot(x, aggregate, color=color, lw=1.75, zorder=5)
        for position in (10, 50, 100):
            i = position * BINS // 100 - 1
            ax.text(
                x[i],
                0.96,
                str(coverage[i]),
                transform=ax.get_xaxis_transform(),
                fontsize=6.5,
                ha="center",
                va="top",
                color=MUTED,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            )

        active = [shares for _, _, _, _, shares, steps in rows if steps]
        shares = np.array(
            [
                [mean(trial[i][category] for trial in active) for i in range(BINS)]
                for category in ACTIONS
            ]
        )
        if not np.allclose(shares.sum(axis=0), 1):
            raise ValueError(f"Activity shares do not sum to one for {model}")
        strip.stackplot(
            edges,
            100 * np.column_stack((shares, shares[:, -1])),
            colors=list(ACTIONS.values()),
            step="post",
            edgecolor="white",
            linewidth=0.3,
        )
        strip.set_ylim(0, 100)
        strip.set_yticks([0, 100], ["0", "100"])
        strip.set_ylabel("Step\nshare (%)", fontsize=6.5)
        strip.tick_params(axis="both", labelsize=6, length=0)
        strip.grid(visible=False)
        strip.spines[:].set_visible(False)

    grid[-1].set_xlim(0, 102)
    grid[-1].set_xticks(range(0, 101, 20), [f"{i}%" for i in range(0, 101, 20)])
    grid[-1].tick_params(axis="x", labelsize=7)
    fig.text(
        0.018,
        0.535,
        "Max. error ÷ scoring tolerance",
        rotation=90,
        ha="center",
        va="center",
        fontsize=8,
    )
    fig.supxlabel("Normalized recorded steps", y=0.107, fontsize=8)
    fig.legend(
        handles=[
            Line2D([], [], color=MUTED, lw=1.7, label="Task-balanced mean"),
            Line2D([], [], color=MUTED, lw=0.7, alpha=0.5, label="Individual trial"),
            Line2D([], [], color=MUTED, ls="--", lw=0.7, label="Tolerance"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.133, 0.918),
        ncols=3,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.1,
        fontsize=7,
    )
    fig.text(
        0.135,
        0.88,
        "Numbers above the curves count contributing trials.",
        color=MUTED,
        fontsize=6.6,
    )
    fig.legend(
        handles=[
            Patch(facecolor=fill, label=category) for category, fill in ACTIONS.items()
        ],
        loc="lower center",
        bbox_to_anchor=(0.55, 0.026),
        ncols=4,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.0,
        fontsize=7,
    )
    return fig


def main():
    cohorts = collect()
    output = output_path("circuit_search_all_tasks")
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "task",
                "trace_id",
                "passed",
                "step_bin_end_pct",
                "recorded_steps",
                "best_recovered_error_over_tolerance",
                *ACTIONS,
            ]
        )
        for model, (_, rows) in cohorts.items():
            for task, trace, passed, values, actions, steps in rows:
                writer.writerows(
                    (
                        model,
                        task,
                        trace,
                        passed,
                        100 * (i + 1) // BINS,
                        steps,
                        value,
                        *(counts[k] for k in ACTIONS),
                    )
                    for i, (value, counts) in enumerate(
                        zip(values, actions, strict=True)
                    )
                )
    fig = draw(cohorts)
    fig.savefig(output.with_suffix(".pdf"))
    save(fig, output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
