"""Freeze observable circuit choices before scoring them on withheld node pairs."""

import csv
import json
import logging
import re

import lama_aesthetics as lama
import matplotlib.pyplot as plt
import numpy as np
from common import output_path, save
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
from plot_circuit_candidate_selection import task_readings
from plot_circuit_search_timeline import (
    GRID,
    MUTED,
    candidate_edges,
    fingerprint,
    predict_resistances,
    read_stdout,
)
from plot_circuit_selection_density import circuit_trials, native_stdout
from plot_circuit_selection_round import FOLLOW_UP, ROUND_OUTPUT

KNOWN_RELOAD = "resistor_network-L1-react-kimi-k3.1-pro-task_5-k3:task_5:0"
COLORS = {"ReAct": "#706993", "Native coding": "#588B8B"}


def netlists(content, nodes, count):
    for edges in candidate_edges(content, count):
        if candidate := fingerprint(edges, nodes, count):
            yield candidate
    # Reports also include compact netlists after a prefix such as FOUND.
    for start in re.finditer(r'\{\s*"(?:resistors|connections)"\s*:', content):
        try:
            topology, _ = json.JSONDecoder().raw_decode(content[start.start() :])
            edges = [
                (a, b, topology["resistors"][rid])
                for a, b, rid in topology["connections"]
            ]
            if candidate := fingerprint(edges, nodes, count):
                yield candidate
        except (ValueError, KeyError, TypeError):
            continue


def tool_inputs(message):
    for call in message.get("tool_calls") or []:
        function = call.get("function", {})
        try:
            args = json.loads(function.get("arguments", "{}"))
        except (TypeError, ValueError):
            continue
        if isinstance(args, dict):
            yield function.get("name"), args


def verified_reload(messages, nodes, count):
    # This file-backed choice was verified against its logged shortlist and load.
    follow_up = dict(tool_inputs(messages[FOLLOW_UP]))["terminal"]["command"]
    if "json.load(open('/workspace/two0.json'))" not in follow_up:
        raise ValueError("The reviewed shortlist reload is missing")
    output = read_stdout(messages[ROUND_OUTPUT]).strip().splitlines()
    shortlist = []
    for initial, refined in zip(output[::2], output[1::2], strict=True):
        [edges] = candidate_edges(initial, count)
        tag, _, values = refined.strip().split(maxsplit=2)
        if tag != "refined":
            raise ValueError("Expected printed refitted values")
        candidate = fingerprint(
            [(a, b, v) for (a, b, _), v in zip(edges, json.loads(values), strict=True)],
            nodes,
            count,
        )
        if candidate is None:
            raise ValueError("Incomplete refitted shortlist")
        shortlist.append(candidate)
    if len(shortlist) != 15:
        raise ValueError("Expected all 15 refitted circuits")
    # Verify the selected file against the loss and edge values printed by the load.
    replay = read_stdout(messages[FOLLOW_UP + 1])
    loaded = re.findall(
        r"\('([^']+)-([^']+)', (?:np\.float64\()?([\d.eE+-]+)\)?\)", replay
    )
    if fingerprint(loaded, nodes, count) != shortlist[0]:
        raise ValueError("Loaded file differs from the frozen shortlisted circuit")
    return shortlist[0], set(shortlist)


def freeze_trial(trial, task, native):
    public = task["initial_input"]["measurements"]
    nodes = sorted({row[key] for row in public for key in ("node_a", "node_b")})
    count = task["num_resistors"]
    read_output = native_stdout if native else read_stdout
    accepted = {
        call["arguments"]["answer"]
        for call in trial["tool_calls"]
        if call["tool_name"] == "submit_answer"
        and call.get("status") == "completed"
        and call.get("result") == "answer accepted"
        and isinstance(call.get("arguments", {}).get("answer"), str)
    }
    batches = []
    choices = {}
    final = None
    for index, message in enumerate(trial["messages"]):
        if message["role"] == "tool":
            candidates = set(netlists(read_output(message), nodes, count))
            if len({wiring(candidate) for candidate in candidates}) > 1:
                batches.append((index, candidates))
            continue
        if message["role"] != "assistant":
            continue
        direct = []
        for name, args in tool_inputs(message):
            if name == "submit_answer" and args.get("answer") in accepted:
                final = next(netlists(args["answer"], nodes, count), None)
                if final:
                    choices["Submission"] = match(
                        batches, final, index, "Accepted submission"
                    )
                return bool(batches), choices, final
            if name in {
                "validate_measurements",
                "validate_circuit_topology",
                "simulate_circuit_resistance",
            } and isinstance(args.get("topology"), str):
                direct.extend(netlists(args["topology"], nodes, count))
            if name in {
                "Bash",
                "terminal",
                "commandExecution",
                "exec_command",
            } and isinstance(args.get("command"), str):
                direct.extend(netlists(args["command"], nodes, count))
        if (
            "Follow-up" not in choices
            and len(set(direct)) == 1
            and (
                observed := match(
                    batches, direct[0], index, "Exact netlist in tool input"
                )
            )
        ):
            choices["Follow-up"] = observed
        if index == FOLLOW_UP and trial["trial_id"] == KNOWN_RELOAD:
            chosen, candidates = verified_reload(trial["messages"], nodes, count)
            choices.setdefault(
                "Follow-up",
                (
                    ROUND_OUTPUT,
                    index,
                    "Verified file reload",
                    chosen,
                    sorted(candidates),
                ),
            )
    return bool(batches), choices, final


def wiring(candidate):
    return tuple((a, b) for a, b, _ in candidate)


def match(batches, chosen, index, evidence):
    for batch_index, candidates in reversed(batches):
        if chosen in candidates:
            return batch_index, index, evidence, chosen, sorted(candidates)
    return None


def freeze(path):
    tasks = {}
    with path.open("w") as stream:
        for native, scaffold in zip((False, True), COLORS, strict=True):
            for model, agent, level, task, _, trial in circuit_trials(
                native, include_readings=False
            ):
                task_id = f"L{level[-1]} {task['id']}"
                tasks[task_id] = task
                shortlist, choices, final = freeze_trial(trial, task, native)
                stream.write(
                    json.dumps(
                        {
                            "trace_id": trial["trial_id"],
                            "task": task_id,
                            "model": model,
                            "agent": agent,
                            "scaffold": scaffold,
                            "shortlist": shortlist,
                            "benchmark_pass": trial["success"],
                            "submission": final,
                            "choices": {k: v for k, v in choices.items() if v},
                        }
                    )
                    + "\n"
                )
    return tasks


def fit_errors(candidate, readings, pool, tolerance):
    nodes, pairs, targets, n_public = readings
    absolute = abs(predict_resistances(candidate, nodes, pairs) - targets)
    return (
        float(np.sqrt(np.mean(absolute[:n_public] ** 2))),
        float(np.sqrt(np.mean(absolute[n_public:] ** 2))),
        bool(max(absolute[n_public:]) <= tolerance),
        all(v in pool for _, _, v in candidate),
    )


def score_frozen(path, tasks):
    rows = []
    finals = []
    readings = {key: task_readings(task) for key, task in tasks.items()}
    for line in path.read_text().splitlines():
        trial = json.loads(line)
        task = tasks[trial["task"]]
        reference = readings[trial["task"]]
        pool = set(task["scoring_params"]["allowed_resistor_values"])
        tolerance = task["scoring_params"]["measurement_tolerance"]

        final = (
            fit_errors(trial["submission"], reference, pool, tolerance)
            if trial["submission"]
            else None
        )
        finals.append(
            {
                **{
                    key: trial[key]
                    for key in (
                        "trace_id",
                        "task",
                        "model",
                        "scaffold",
                        "benchmark_pass",
                    )
                },
                "final_public_rmse": final[0] if final else None,
                "final_unseen_rmse": final[1] if final else None,
                "final_unseen_pass": final[2] if final else None,
                "final_allowed": final[3] if final else None,
            }
        )
        for stage, (batch, action, evidence, chosen, candidates) in trial[
            "choices"
        ].items():
            chosen_public, chosen_unseen, _, allowed = fit_errors(
                chosen, reference, pool, tolerance
            )
            # Represent each rival by its best frozen fit on published readings.
            rivals = {}
            allowed_rivals = {}
            for candidate in candidates:
                if wiring(candidate) == wiring(chosen):
                    continue
                public, unseen, _, rival_allowed = fit_errors(
                    candidate, reference, pool, tolerance
                )
                key = wiring(candidate)
                if key not in rivals or public < rivals[key][0]:
                    rivals[key] = (public, unseen, rival_allowed)
                if (
                    allowed
                    and rival_allowed
                    and (key not in allowed_rivals or public < allowed_rivals[key][0])
                ):
                    allowed_rivals[key] = (public, unseen, rival_allowed)
            for analysis, (public, unseen, rival_allowed) in [
                *(("All candidates", fit) for fit in rivals.values()),
                *(("Allowed values only", fit) for fit in allowed_rivals.values()),
            ]:
                rows.append(
                    {
                        "trace_id": trial["trace_id"],
                        "task": trial["task"],
                        "scaffold": trial["scaffold"],
                        "model": trial["model"],
                        "stage": stage,
                        "analysis": analysis,
                        "evidence": evidence,
                        "batch_message": batch,
                        "action_message": action,
                        "chosen_public_rmse": chosen_public,
                        "chosen_unseen_rmse": chosen_unseen,
                        "rival_public_rmse": public,
                        "rival_unseen_rmse": unseen,
                        "chosen_allowed": allowed,
                        "rival_allowed": rival_allowed,
                        "benchmark_pass": trial["benchmark_pass"],
                        "final_unseen_rmse": final[1] if final else None,
                        "final_unseen_pass": final[2] if final else None,
                    }
                )
    return rows, finals


def draw(path, rows):
    lama.get_style("main")
    fig, (coverage, errors) = plt.subplots(2, 1, figsize=(7.1, 5.2))
    fig.subplots_adjust(left=0.16, right=0.96, top=0.84, bottom=0.17, hspace=1.30)
    trials = [json.loads(line) for line in path.read_text().splitlines()]
    steps = ("Screened", "Logged shortlist", "Exact follow-up", "Exact submission")
    for scaffold, color in COLORS.items():
        cohort = [trial for trial in trials if trial["scaffold"] == scaffold]
        counts = [
            len(cohort),
            sum(trial["shortlist"] for trial in cohort),
            sum("Follow-up" in trial["choices"] for trial in cohort),
            sum("Submission" in trial["choices"] for trial in cohort),
        ]
        offset = -0.17 if scaffold == "ReAct" else 0.17
        y = np.arange(len(steps)) + offset
        coverage.barh(y, counts, height=0.28, color=color)
        for pos, count in zip(y, counts, strict=True):
            coverage.text(count + 1, pos, str(count), va="center", fontsize=7.5)
    coverage.set_yticks(range(len(steps)), labels=steps)
    coverage.invert_yaxis()
    coverage.set_xlim(0, 100)
    coverage.set_xticks([0, 30, 60, 90])
    coverage.set_xlabel("Trials", fontsize=8)
    coverage.set_title(
        "How often can we verify a choice?", loc="left", fontsize=11, pad=9
    )
    coverage.grid(axis="x", color=GRID, lw=0.55)

    # Plot each actual decision against its strongest recorded rival on published fit.
    best_rivals = {}
    for row in rows:
        if row["analysis"] != "All candidates":
            continue
        key = row["trace_id"], row["stage"]
        if (
            key not in best_rivals
            or row["rival_public_rmse"] < best_rivals[key]["rival_public_rmse"]
        ):
            best_rivals[key] = row
    plotted_y = []
    plotted_x = []
    for row in best_rivals.values():
        x = np.log10(
            max(row["chosen_public_rmse"], 1e-10) / max(row["rival_public_rmse"], 1e-10)
        )
        y = np.log10(
            max(row["chosen_unseen_rmse"], 1e-10) / max(row["rival_unseen_rmse"], 1e-10)
        )
        plotted_y.append(y)
        plotted_x.append(x)
        marker = "D" if row["stage"] == "Follow-up" else "o"
        errors.scatter(
            x,
            y,
            marker=marker,
            s=22,
            alpha=0.82,
            color=COLORS[row["scaffold"]],
            edgecolors="white",
            linewidths=0.45,
        )
    if not plotted_y:
        raise ValueError("No verifiable choices")
    errors.axhline(0, color=MUTED, lw=0.75)
    errors.axvline(0, color=MUTED, lw=0.75)
    errors.set_xlabel("Published RMSE ratio (chosen / rival)", fontsize=8)
    errors.set_ylabel("Unseen RMSE ratio\n(chosen / rival)", fontsize=8)
    errors.set_title(
        "Did the chosen circuit predict unseen readings better?",
        loc="left",
        fontsize=11,
        pad=11,
    )
    ratio_format = FuncFormatter(lambda value, _: f"{10**value:g}")
    for axis, values, set_limits in (
        (errors.xaxis, plotted_x, errors.set_xlim),
        (errors.yaxis, plotted_y, errors.set_ylim),
    ):
        lower = min(0, *values)
        upper = max(0, *values)
        set_limits(lower - 0.22, upper + 0.22)
        axis.set_major_locator(
            FixedLocator(np.arange(np.ceil(lower), np.floor(upper) + 1))
        )
        axis.set_major_formatter(ratio_format)
    errors.grid(color=GRID, lw=0.55)
    for ax in (coverage, errors):
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=7.5)
    fig.legend(
        handles=[
            Line2D(
                [], [], marker="s", ls="none", color=color, label=scaffold, markersize=5
            )
            for scaffold, color in COLORS.items()
        ]
        + [
            Line2D(
                [],
                [],
                marker=marker,
                ls="none",
                color=MUTED,
                label=label,
                markersize=4.5,
            )
            for marker, label in (("D", "Follow-up"), ("o", "Submission"))
        ],
        loc="lower center",
        bbox_to_anchor=(0.55, 0.02),
        ncols=4,
        fontsize=8,
        frameon=False,
    )
    return fig


def main():
    frozen = output_path("circuit_observed_choices_frozen").with_suffix(".jsonl")
    tasks = freeze(frozen)
    rows, finals = score_frozen(frozen, tasks)
    output = output_path("circuit_observed_choices")
    for path, records in (
        (output.with_suffix(".csv"), rows),
        (
            output_path("circuit_observed_choices_submissions").with_suffix(".csv"),
            finals,
        ),
    ):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(records[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(records)
    fig = draw(frozen, rows)
    fig.savefig(output.with_suffix(".pdf"))
    save(fig, output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
