"""Plot Pass@5 or Pass⁵ frontiers with and without an evidence-link requirement."""

import argparse
import csv
import hashlib
import json
import logging
import subprocess
import tarfile
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import mean, stdev

import lama_aesthetics as lama
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from common import FAMILIES, RELEASE_DATES_CSV, ROOT, output_path, save
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from plot_release_frontier import frontier_records

from corral.epistemic_analysis.context import is_submission_call
from corral.epistemic_analysis.graph import validate_support_quotes
from corral.epistemic_analysis.ontology import relation_allowed
from corral.epistemic_analysis.patterns import analyze_answer_provenance

SUFFIX = "submission_evidence_by_release"
LOGGER = logging.getLogger(__name__)
FAMILY_COLORS = {"Claude": "#70A0AF", "OpenAI": "#331E38", "Kimi": "#A01A7D"}
LINE_COLOR = "#737373"
LINE_ALPHA = 0.6
LABEL_COLOR = "#331E38"


def assess_submission(graph, receipt_state):
    messages = graph["messages"]
    sources = graph.get("message_sources", [])
    submissions = [
        index
        for index, message in enumerate(messages)
        if is_submission_call(message, sources[index] if index < len(sources) else None)
    ]
    if not submissions:
        return "submission_not_identified", 0, 0, 0
    cutoff = submissions[-1]

    nodes = {node["node_id"]: node for node in graph["nodes"]}
    finals = {
        node_id: node
        for node_id, node in nodes.items()
        if node["type"] == "F"
        and node["time"] == cutoff
        and any(quote["msg_idx"] == cutoff for quote in node["support"])
        and all(quote["msg_idx"] <= cutoff for quote in node["support"])
        and node.get("claim_scope") != "nonclaim"
    }
    if not finals:
        status = (
            "later_submission_unassessed"
            if len(submissions) > 1
            else "final_claim_not_identified"
        )
        return status, 0, 0, 0

    links = {
        path["evidence_id"]
        for claim in analyze_answer_provenance(graph)["claims"]
        if claim["node_id"] in finals
        for path in claim["evidence_paths"]
    }
    if links:
        tool_observations = {
            node_id
            for node_id in links
            if nodes[node_id]["evidence_origin"] == "tool_observation"
        }
        test_observations = {
            edge["dst"]
            for edge in graph["edges"]
            if edge["relation"] == "observes"
            and edge["dst"] in tool_observations
            and edge["src"] in nodes
            and relation_allowed("observes", nodes[edge["src"]], nodes[edge["dst"]])
            and all(
                item["time"] <= cutoff
                and item["support"]
                and all(quote["msg_idx"] <= cutoff for quote in item["support"])
                and validate_support_quotes(messages, item["support"])[0]
                for item in (edge, nodes[edge["src"]])
            )
        }
        return "linked", len(links), len(tool_observations), len(test_observations)

    if (
        receipt_state == "complete"
        and graph["annotation_status"] == graph["reconstruction_status"] == "complete"
        and all(
            final.get("claim_scope") == "single"
            and validate_support_quotes(messages, final["support"])[0]
            for final in finals.values()
        )
    ):
        return "no_detected_link", 0, 0, 0
    return "link_unassessed", 0, 0, 0


def read_graph_results(archive: Path, index: Path) -> dict:
    with index.open() as stream:
        entries = [json.loads(line) for line in stream]
    wanted = {row["graph"]: row for row in entries}
    if len(wanted) != len(entries):
        raise ValueError("Duplicate graph paths in the trace index")
    results = {}
    with subprocess.Popen(
        ["zstd", "-dc", "--", str(archive.resolve(strict=True))], stdout=subprocess.PIPE
    ) as decompressed:
        assert decompressed.stdout is not None
        with tarfile.open(
            fileobj=decompressed.stdout, mode="r|", bufsize=1024**2
        ) as bundle:
            for member in bundle:
                # The archive has a single top-level directory.
                relative = member.name.removeprefix("./").partition("/")[2]
                if relative not in wanted or not member.isfile():
                    continue
                entry = wanted.pop(relative)
                source = bundle.extractfile(member)
                assert source is not None
                with source:
                    data = source.read()
                if hashlib.sha256(data).hexdigest() != entry["graph_sha256"]:
                    raise ValueError(f"Graph checksum mismatch for {entry['id']}")
                graph = json.loads(data)
                status, evidence, tool_observations, test_observations = (
                    assess_submission(graph, entry["state"])
                )
                execution = entry["origin"]["execution_id"]
                if execution in results:
                    raise ValueError(f"Duplicate execution ID for {entry['id']}")
                results[execution] = {
                    "graph_id": entry["id"],
                    "receipt_state": entry["state"],
                    "graph_status": graph["annotation_status"],
                    "submission_evidence": status,
                    "linked_evidence_nodes": evidence,
                    "linked_tool_observation_nodes": tool_observations,
                    "linked_test_observation_nodes": test_observations,
                }
        # Drain the tar padding so the decompressor can finish and check its checksum.
        while decompressed.stdout.read(1024**2):
            pass
        if decompressed.wait():
            raise RuntimeError("Graph archive decompression failed")
    if wanted:
        raise ValueError(f"Graph archive is missing {len(wanted)} indexed members")
    return results


def load_trials(graphs: dict):
    systems = {
        (model, agent): family
        for family, options in FAMILIES.items()
        for model in options["models"]
        for agent in ("react", options["native"])
    }
    with RELEASE_DATES_CSV.open(newline="") as stream:
        releases = {row["model"]: row for row in csv.DictReader(stream)}
    trials = []
    for path in sorted((ROOT / "reports").glob("*/mini-v2/trials.csv")):
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                system = row["model"], row["agent"]
                if system not in systems:
                    continue
                results = graphs.get(row["execution_id"], {})
                trials.append(
                    {
                        **{
                            key: row[key]
                            for key in (
                                "environment",
                                "level",
                                "task_id",
                                "trial",
                                "execution_id",
                                "model",
                                "agent",
                            )
                        },
                        "family": systems[system],
                        "release_date": releases[row["model"]]["release_date"],
                        "success": row["success"] == "True",
                        "graph_id": results.get("graph_id", ""),
                        "receipt_state": results.get("receipt_state", ""),
                        "graph_status": results.get("graph_status", ""),
                        "submission_evidence": results.get(
                            "submission_evidence", "graph_unavailable"
                        ),
                        "linked_evidence_nodes": results.get(
                            "linked_evidence_nodes", 0
                        ),
                        "linked_tool_observation_nodes": results.get(
                            "linked_tool_observation_nodes", 0
                        ),
                        "linked_test_observation_nodes": results.get(
                            "linked_test_observation_nodes", 0
                        ),
                        "in_plot": row["environment"] != "stargazer",
                    }
                )
    matched = {trial["execution_id"] for trial in trials if trial["graph_id"]}
    if len(matched) != len(graphs):
        raise ValueError(
            f"{len(graphs) - len(matched)} exported graphs did not match a Mini trial"
        )
    return trials


def summarize(trials, *, all_five=False):
    groups = defaultdict(list)
    for trial in trials:
        if trial["in_plot"]:
            groups[trial["model"], trial["agent"]].append(trial)

    with RELEASE_DATES_CSV.open(newline="") as stream:
        labels = {row["model"]: row["model_label"] for row in csv.DictReader(stream)}
    assignments = set()
    summaries = []
    metric = "pass_pow_5" if all_five else "pass_at_5"
    for (model, agent), rows in groups.items():
        keys = frozenset(
            (r["environment"], r["level"], r["task_id"], r["trial"]) for r in rows
        )
        if len(keys) != len(rows):
            raise ValueError(f"Duplicate assignments for {model}/{agent}")
        assignments.add(keys)
        by_task = defaultdict(list)
        for row in rows:
            by_task[row["environment"], row["level"], row["task_id"]].append(row)
        by_environment = defaultdict(list)
        for (environment, _, _), attempts in by_task.items():
            if len(attempts) != 5:
                raise ValueError(f"Expected five attempts per task for {model}/{agent}")
            passed = [r for r in attempts if r["success"]]
            linked = sum(r["submission_evidence"] == "linked" for r in passed)
            estimates = tuple(
                (count / 5) ** 5 if all_five else 1 - (1 - count / 5) ** 5
                for count in (len(passed), linked)
            )
            by_environment[environment].append(estimates)
        pass_scores, linked_scores = zip(
            *(
                tuple(100 * mean(scores) for scores in zip(*tasks, strict=True))
                for tasks in by_environment.values()
            ),
            strict=True,
        )
        summaries.append(
            {
                "model": model,
                "label": labels[model],
                "release_date": date.fromisoformat(rows[0]["release_date"]),
                "family": rows[0]["family"],
                "scaffold": "ReAct" if agent == "react" else "Native coding",
                metric: mean(pass_scores),
                f"{metric}_sd": stdev(pass_scores),
                f"linked_{metric}": mean(linked_scores),
                f"linked_{metric}_sd": stdev(linked_scores),
            }
        )
    if len(assignments) != 1 or len(groups) != 18:
        raise ValueError("The plotted systems must share the same assignments")
    return summaries


def draw(summaries, *, all_five=False):
    lama.get_style("main")
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(lama.TWO_COL_WIDTH, 3.8))
    fig.subplots_adjust(left=0.102, right=0.979, top=0.88, bottom=0.31, wspace=0.16)
    metric = "pass_pow_5" if all_five else "pass_at_5"
    metric_label = "Pass$^5$" if all_five else "Pass@5"
    series = (
        (metric, metric_label, True),
        (f"linked_{metric}", f"{metric_label} with a detected evidence link", False),
    )
    dates = [mdates.date2num(row["release_date"]) for row in summaries]
    ticks = [
        date(2025, 8, 1),
        date(2025, 11, 1),
        date(2026, 2, 1),
        date(2026, 5, 1),
        date(2026, 8, 1),
        date(2026, 11, 1),
    ]
    # The September releases are one week apart. Place their labels on opposite sides.
    label_offsets = {
        "gpt-5-2025-08-07": (7, 4, "left"),
        "kimi-k2-0905": (8, -1, "left"),
        "claude-opus-5-5": (-4, 8, "right"),
        "gpt-6.1-sol": (4, -11, "left"),
        "gpt-5.6-sol": (-2, 8, "right"),
    }
    linked_label_offsets = {
        "gpt-5-2025-08-07": (-4, -7, "right"),
        "kimi-k2-0905": (5, -6, "left"),
        "claude-opus-4-5-20251101": (4, -10, "left"),
        "gpt-5.6-sol": (-2, 8, "right"),
        "claude-opus-5-5": (5, -8, "left"),
    }
    y_min, y_max = 0.0, 100.0
    for ax, scaffold in zip(axes, ("Native coding", "ReAct"), strict=True):
        points = sorted(
            (row for row in summaries if row["scaffold"] == scaffold),
            key=lambda row: row["release_date"],
        )
        for metric, _, filled in series:
            frontier = frontier_records(points, metric)
            x = [row["release_date"] for row in frontier]
            y = [row[metric] for row in frontier]
            if not all_five:
                deviations = [row[f"{metric}_sd"] for row in frontier]
                y_min = min(
                    y_min,
                    *(score - sd for score, sd in zip(y, deviations, strict=True)),
                )
                y_max = max(
                    y_max,
                    *(score + sd for score, sd in zip(y, deviations, strict=True)),
                )
                ax.errorbar(
                    x,
                    y,
                    yerr=deviations,
                    fmt="none",
                    ecolor=to_rgba(LINE_COLOR, 0.65),
                    elinewidth=0.7,
                    capsize=2,
                    capthick=0.7,
                    zorder=1,
                )
            ax.plot(
                x,
                y,
                color=LINE_COLOR,
                linestyle="-",
                lw=1.1,
                alpha=LINE_ALPHA,
                zorder=2,
            )
            colors = [FAMILY_COLORS[row["family"]] for row in frontier]
            ax.scatter(
                x,
                y,
                marker="o",
                s=30,
                edgecolors=colors,
                facecolors=colors if filled else "white",
                linewidths=1.0,
                zorder=3,
            )
            for row in frontier:
                offsets, default = (
                    (label_offsets, (-4, 7, "right"))
                    if filled
                    else (linked_label_offsets, (4, -10, "left"))
                )
                dx, dy, align = offsets.get(row["model"], default)
                if all_five and not filled and row["model"] == "kimi-k2-0905":
                    dy = -13
                ax.annotate(
                    row["label"],
                    (row["release_date"], row[metric]),
                    (dx, dy),
                    textcoords="offset points",
                    ha=align,
                    va="center",
                    fontsize=6.6,
                    color=LABEL_COLOR,
                )
        ax.set_title(scaffold, loc="left", pad=10)
        lama.range_frame(ax, mdates.date2num(ticks), [0, 100], nice=False, pad=0)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlim(min(dates) - 25, max(dates) + 60)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
        ax.tick_params(axis="both", labelsize=8)
        ax.tick_params(axis="x", labelrotation=28)
        ax.set_xlabel("Model release date", fontsize=9, labelpad=5)
    axes[0].set_ylabel("Percent", fontsize=9)
    axes[0].set_ylim(y_min - 3, y_max + 4)

    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                linestyle="-",
                color=to_rgba(LINE_COLOR, LINE_ALPHA),
                label=label,
                marker="o",
                markerfacecolor=LINE_COLOR if filled else "white",
                markeredgecolor=LINE_COLOR,
                markersize=4.5,
            )
            for _, label, filled in series
        ]
        + [
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                markersize=4.5,
                color=color,
                label=family,
            )
            for family, color in FAMILY_COLORS.items()
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.058),
        ncol=5,
        handletextpad=0.4,
        columnspacing=1.1,
        fontsize=7.3,
    )
    fig.text(
        0.5,
        0.026,
        "Unassessed links receive no credit."
        if all_five
        else "Bars show ±1 SD across environments. Unassessed links receive no credit.",
        ha="center",
        fontsize=6.5,
    )
    save(fig, output_path(f"{SUFFIX}_pass_pow_5" if all_five else SUFFIX))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--trace-index", type=Path)
    parser.add_argument(
        "--pass-pow-5",
        action="store_true",
        help="Plot all-five success without SD bars",
    )
    args = parser.parse_args()
    if (args.archive is None) != (args.trace_index is None):
        parser.error("--archive and --trace-index must be supplied together")

    destination = output_path(SUFFIX).with_suffix(".csv")
    if args.archive is not None:
        trials = load_trials(read_graph_results(args.archive, args.trace_index))
        with destination.open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(trials[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(trials)
        LOGGER.info("Saved %s", destination)
    else:
        with destination.open(newline="") as stream:
            trials = list(csv.DictReader(stream))
        for trial in trials:
            trial["in_plot"] = trial["in_plot"] == "True"
            trial["success"] = trial["success"] == "True"
    draw(summarize(trials, all_five=args.pass_pow_5), all_five=args.pass_pow_5)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
