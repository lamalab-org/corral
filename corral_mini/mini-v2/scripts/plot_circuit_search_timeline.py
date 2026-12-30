"""Replot comparable circuit fit and executed search phases for three Mini v2 traces."""

import csv
import gzip
import json
import logging
import math
import re
from collections import defaultdict

import lama_aesthetics as lama
import matplotlib.pyplot as plt
import numpy as np
from common import ROOT, output_path, save
from matplotlib.lines import Line2D

TASK = "task_5"
ENVIRONMENT = ROOT / "tasks/resistor_network/environments/level_2"
REPORTS = ROOT / "reports/resistor_network/mini-v2/level_2"
TRACES = (
    (
        "GPT-6.1 Sol",
        "gpt-6.1-sol",
        4,
        "#331E38",
        40,
        (
            (0, "Sparse fit", "values"),
            (4, "Edge swaps", "both"),
            (24, "Discrete anneal", "both"),
            (30, "Anneal + refit", "both"),
            (36, "Snap to pool", "values"),
        ),
    ),
    (
        "Opus 5.5",
        "claude-opus-5-5",
        2,
        "#427785",
        70,
        (
            (6, "Fit + prune", "both"),
            (18, "Restarts", "both"),
            (22, "Anneal", "both"),
            (26, "Beam pruning", "both"),
            (42, "Discrete anneal", "both"),
            (68, "Check final fit", "check"),
        ),
    ),
    (
        "Kimi K3.1 Pro",
        "kimi-k3.1-pro",
        4,
        "#A01A7D",
        None,
        (
            (24, "Sparse fit", "values"),
            (34, "Prune / swap", "both"),
            (48, "Anneal", "both"),
            (64, "Beam search", "both"),
            (74, "Value anneal", "values"),
            (90, "Vary edge count", "both"),
        ),
    ),
)
NODE = r"(?:A|B|N\d+)"
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
EDGE_LINE = rf"[ \t]*(?:\d+[ \t]+)?({NODE})[ \t]+({NODE})[ \t]+({NUMBER})[ \t]*"
EDGE_TUPLE = re.compile(rf"\('({NODE})', '({NODE})', (?:np\.float64\()?({NUMBER})\)?\)")
PHASE_MARKERS = {"both": "D", "values": "v", "check": "|"}
GRID = "#E0E2E7"
MUTED = "#536371"


def read_stdout(message):
    if message["role"] != "tool":
        return ""
    content = message["content"]
    if isinstance(content, str) and content.lstrip().startswith("{"):
        try:
            return json.loads(content).get("output", "")
        except json.JSONDecodeError:
            return ""
    return ""


def candidate_edges(stdout, count):
    # The archived terminal outputs print either contiguous netlist rows or
    # a Python repr of a list of (node, node, resistance) tuples.
    blocks = re.finditer(rf"(?m)(?:^{EDGE_LINE}(?:\n|$))+", stdout)
    for block in blocks:
        edges = re.findall(rf"(?m)^{EDGE_LINE}$", block[0])
        if len(edges) == count:
            yield edges
    for block in re.findall(r"\[\('.*?\)\]", stdout, flags=re.DOTALL):
        edges = EDGE_TUPLE.findall(block)
        if len(edges) == count:
            yield edges
    for line in stdout.splitlines():
        if line.startswith('{"resistors"'):
            try:
                yield submission_edges(line)
            except (ValueError, KeyError, TypeError):
                continue


def submission_edges(answer):
    topology = json.loads(answer)
    return [(a, b, topology["resistors"][rid]) for a, b, rid in topology["connections"]]


def fingerprint(edges, nodes, count):
    pairs = {}
    for a, b, raw_value in edges:
        value = float(raw_value)
        pair = tuple(sorted((a, b)))
        if a == b or pair in pairs or not math.isfinite(value) or value <= 0:
            return None
        pairs[pair] = value
    if len(pairs) != count or {node for pair in pairs for node in pair} != set(nodes):
        return None
    reachable = {nodes[0]}
    for _ in nodes:
        reachable |= {b for a, b in pairs if a in reachable}
        reachable |= {a for a, b in pairs if b in reachable}
    if len(reachable) != len(nodes):
        return None
    return tuple(sorted((a, b, value) for (a, b), value in pairs.items()))


def predict_resistances(candidate, nodes, measurements):
    index = {node: i for i, node in enumerate(nodes)}
    conductance = np.zeros((len(nodes), len(nodes)))
    for a, b, value in candidate:
        i, j = index[a], index[b]
        g = 1 / value
        conductance[i, i] += g
        conductance[j, j] += g
        conductance[i, j] -= g
        conductance[j, i] -= g
    currents = np.zeros((len(nodes), len(measurements)))
    for column, measurement in enumerate(measurements):
        currents[index[measurement["node_a"]], column] = 1
        currents[index[measurement["node_b"]], column] = -1
    try:
        # Ground the last node and solve for all terminal pairs together.
        voltage = np.vstack(
            [
                np.linalg.solve(conductance[:-1, :-1], currents[:-1]),
                np.zeros(len(measurements)),
            ]
        )
    except np.linalg.LinAlgError:
        return None
    predictions = np.sum(currents * voltage, axis=0)
    if np.any(~np.isfinite(predictions)) or np.any(predictions <= 0):
        return None
    return predictions


def max_error(candidate, nodes, measurements):
    predictions = predict_resistances(candidate, nodes, measurements)
    if predictions is None:
        return None
    return float(np.max(np.abs(predictions - [m["resistance"] for m in measurements])))


def collect():
    [task] = json.loads((ENVIRONMENT / f"tasks_json/{TASK}.json").read_text())
    measurements = task["initial_input"]["measurements"]
    nodes = sorted({m[key] for m in measurements for key in ("node_a", "node_b")})
    pool = set(task["scoring_params"]["allowed_resistor_values"])
    tolerance = task["scoring_params"]["measurement_tolerance"]
    count = task["num_resistors"]
    series = []
    for label, model, repeat, color, submit_index, phases in TRACES:
        with gzip.open(REPORTS / f"react__{model}/report.json.gz", "rt") as stream:
            trial = json.load(stream)["task_results"][TASK]["trials"][repeat - 1]
        messages = trial["messages"]
        points = []
        seen = set()
        for index, message in enumerate(messages):
            for edges in candidate_edges(read_stdout(message), count):
                candidate = fingerprint(edges, nodes, count)
                if candidate is None or candidate in seen:
                    continue
                seen.add(candidate)
                error = max_error(candidate, nodes, measurements)
                if error is not None:
                    points.append(
                        (
                            index,
                            error,
                            all(v in pool for _, _, v in candidate),
                            "snapshot",
                            candidate,
                        )
                    )
        submissions = [
            c for c in trial["tool_calls"] if c["tool_name"] == "submit_answer"
        ]
        if submit_index is not None:
            [submission] = submissions
            assert "submit_answer" in messages[submit_index]["content"]
            candidate = fingerprint(
                submission_edges(submission["arguments"]["answer"]), nodes, count
            )
            assert candidate is not None
            error = max_error(candidate, nodes, measurements)
            allowed = all(v in pool for _, _, v in candidate)
            assert error is not None
            assert (allowed and error <= tolerance) == trial["success"]
            points.append((submit_index, error, allowed, "submission", candidate))
        else:
            assert not submissions
        assert points
        assert all(messages[i]["role"] == "assistant" for i, _, _ in phases)
        outcome = (
            "Passed"
            if trial["success"]
            else ("Submitted · Failed" if submissions else "No submission")
        )
        series.append(
            (label, color, trial["trial_id"], len(messages), points, phases, outcome)
        )
    return series, tolerance


def draw(series, tolerance):
    lama.get_style("main")
    fig, grid = plt.subplots(
        len(series) * 2,
        1,
        sharex=True,
        figsize=(7.1, 6.0),
        gridspec_kw={"height_ratios": [3.15, 1] * len(series)},
    )
    fig.subplots_adjust(left=0.135, right=0.975, top=0.847, bottom=0.095, hspace=0.56)
    fig.text(0.135, 0.974, "How agents search for a circuit", fontsize=15, va="top")
    fig.text(
        0.135,
        0.924,
        "Corral-Mini v2 · Circuits Level 2, task 5 · ReAct",
        fontsize=9,
        color=MUTED,
        va="top",
    )
    for (label, color, _, length, points, phases, outcome), ax, lane in zip(
        series, grid[::2], grid[1::2], strict=True
    ):
        ax.set_title(
            label, loc="left", fontsize=10, pad=5, fontweight="bold", color=color
        )
        ax.set_title(outcome, loc="right", fontsize=8, pad=5, color=MUTED)
        ax.set_yscale("log")
        ax.set_ylim(0.00020, 70)
        ax.set_yticks([0.0005, 0.01, 1, 10], ["0.0005", "0.01", "1", "10"])
        ax.tick_params(axis="both", labelsize=7)
        ax.grid(axis="y", color=GRID, linewidth=0.55)
        ax.grid(axis="x", visible=False)
        ax.axhline(tolerance, color=MUTED, ls="--", lw=0.75)
        ax.axvline(length - 1, color=GRID, lw=0.8)
        snapshots = defaultdict(list)
        for i, error, allowed, kind, _ in points:
            if kind == "snapshot":
                snapshots[i].append(error)
                ax.scatter(
                    i,
                    error,
                    s=22,
                    facecolors=color if allowed else "white",
                    edgecolors=color,
                    linewidths=0.8,
                    zorder=3,
                )
            else:
                ax.scatter(i, error, s=45, marker="*", color=color, zorder=4)
        indices = sorted(snapshots)
        if indices:
            best = np.minimum.accumulate([min(snapshots[i]) for i in indices])
            ax.step(indices, best, where="post", color=color, lw=1.1, alpha=0.72)
        lane.set_ylim(0, 1)
        lane.set_yticks([])
        lane.tick_params(axis="x", bottom=False)
        lane.grid(visible=False)
        lane.spines[:].set_visible(False)
        lane.hlines(0.78, 0, length - 1, lw=0.75, color=GRID)
        for j, (index, phase, kind) in enumerate(phases):
            lane.scatter(
                index, 0.78, color=color, marker=PHASE_MARKERS[kind], s=18, zorder=3
            )
            stagger = j in {"GPT-6.1 Sol": (1, 3), "Opus 5.5": (2,)}.get(label, ())
            y = 0.10 if stagger else 0.49
            lane.text(index, y, phase, va="top", fontsize=6.7, color=MUTED)
    grid[-1].set_xlim(-2, 104)
    grid[-1].set_xticks(range(0, 101, 20))
    grid[-1].tick_params(axis="x", labelsize=8, pad=0)
    fig.supylabel("Maximum absolute measurement error (Ω)", x=0.026, y=0.50, fontsize=9)
    fig.supxlabel("Recorded message index", fontsize=8, y=0.043)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=MUTED,
                marker=PHASE_MARKERS[kind],
                ls="none",
                ms=4,
                label=caption,
            )
            for kind, caption in (
                ("both", "Topology and values"),
                ("values", "Values only"),
                ("check", "Verification"),
            )
        ],
        loc="lower center",
        bbox_to_anchor=(0.55, 0.008),
        ncols=3,
        frameon=False,
        fontsize=6.5,
    )
    legend = [
        Line2D([], [], color=MUTED, lw=1.1, label="Best recovered fit"),
        Line2D(
            [],
            [],
            marker="o",
            markerfacecolor="white",
            markeredgecolor=MUTED,
            ms=4,
            ls="none",
            label="Outside value pool",
        ),
        Line2D(
            [], [], marker="o", color=MUTED, ms=4, ls="none", label="Allowed values"
        ),
        Line2D([], [], marker="*", color=MUTED, ms=6, ls="none", label="Submitted"),
        Line2D([], [], color=MUTED, ls="--", lw=0.8, label="Scoring tolerance"),
    ]
    fig.legend(
        handles=legend,
        loc="upper right",
        bbox_to_anchor=(0.982, 0.918),
        ncols=5,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.2,
        fontsize=7,
    )
    return fig


def main():
    series, tolerance = collect()
    output = output_path("circuit_search_timeline")
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "trace_id",
                "model",
                "message_index",
                "event",
                "max_error_ohm",
                "all_values_allowed",
                "method",
                "search_target",
                "trace_outcome",
                "edges_ohms",
            ]
        )
        for label, _, trace_id, _, points, phases, outcome in series:
            rows = [
                (i, kind, error, allowed, "", "", outcome, json.dumps(edges))
                for i, error, allowed, kind, edges in points
            ] + [
                (i, "strategy", "", "", phase, kind, outcome, "")
                for i, phase, kind in phases
            ]
            writer.writerows((trace_id, label, *row) for row in sorted(rows))
    fig = draw(series, tolerance)
    fig.savefig(output.with_suffix(".pdf"))
    save(fig, output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
