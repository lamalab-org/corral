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
SCAFFOLDS = ("Native coding", "ReAct")
AVERAGE_LABEL = "Native coding and ReAct average"
CONTRADICTION_SUFFIX = "_contradiction_screen"


def submitted_hypothesis_contradictions(graph, nodes, finals, cutoff):
    """Find grounded contradictions of hypotheses carried into the final claims."""
    messages = graph["messages"]
    incoming = defaultdict(list)

    def grounded(item):
        support = item["support"]
        return (
            item["time"] <= cutoff
            and bool(support)
            and all(quote["msg_idx"] <= cutoff for quote in support)
            and validate_support_quotes(messages, support)[0]
        )

    for edge in graph["edges"]:
        relation = edge["relation"]
        if relation not in {"informs", "submitted_as", "contradicts"}:
            continue
        src, dst = nodes.get(edge["src"]), nodes.get(edge["dst"])
        if (
            src is not None
            and dst is not None
            and relation_allowed(relation, src, dst)
            and all(grounded(item) for item in (edge, src, dst))
        ):
            incoming[edge["dst"]].append(edge)

    pending = list(finals)
    seen = set()
    hypotheses = set()
    contradicted = set()
    while pending:
        node_id = pending.pop()
        if node_id in seen:
            continue
        seen.add(node_id)
        if nodes[node_id]["type"] == "H":
            hypotheses.add(node_id)
        for edge in incoming[node_id]:
            if edge["relation"] == "contradicts":
                contradicted.add(node_id)
            else:
                pending.append(edge["src"])
    return len(hypotheses), len(contradicted)


def assess_submission(graph, receipt_state):
    messages = graph["messages"]
    sources = graph.get("message_sources", [])
    submissions = [
        index
        for index, message in enumerate(messages)
        if is_submission_call(message, sources[index] if index < len(sources) else None)
    ]
    if not submissions:
        return "submission_not_identified", 0, 0, 0, 0, 0, []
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
        return status, 0, 0, 0, 0, 0, []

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
        hypotheses, contradicted = submitted_hypothesis_contradictions(
            graph, nodes, finals, cutoff
        )
        tool_call_ids = sorted(
            {
                sources[quote["msg_idx"]]["tool_call_id"]
                for node_id in tool_observations
                for quote in nodes[node_id]["support"]
                if quote["msg_idx"] < len(sources)
                and messages[quote["msg_idx"]]["role"] == "tool"
                and sources[quote["msg_idx"]].get("tool_call_id")
            }
        )
        return (
            "linked",
            len(links),
            len(tool_observations),
            len(test_observations),
            hypotheses,
            contradicted,
            tool_call_ids,
        )

    if (
        receipt_state == "complete"
        and graph["annotation_status"] == graph["reconstruction_status"] == "complete"
        and all(
            final.get("claim_scope") == "single"
            and validate_support_quotes(messages, final["support"])[0]
            for final in finals.values()
        )
    ):
        return "no_detected_link", 0, 0, 0, 0, 0, []
    return "link_unassessed", 0, 0, 0, 0, 0, []


def graph_result(data: bytes, graph_id: str, checksum: str, state: str) -> dict:
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"Graph checksum mismatch for {graph_id}")
    graph = json.loads(data)
    (
        status,
        evidence,
        tool_observations,
        test_observations,
        hypotheses,
        contradicted,
        tool_call_ids,
    ) = assess_submission(graph, state)
    return {
        "graph_id": graph_id,
        "graph_sha256": checksum,
        "receipt_state": state,
        "graph_status": graph["annotation_status"],
        "submission_evidence": status,
        "linked_evidence_nodes": evidence,
        "linked_tool_observation_nodes": tool_observations,
        "linked_test_observation_nodes": test_observations,
        "submission_hypotheses": hypotheses,
        "contradicted_submission_hypotheses": contradicted,
        "linked_tool_call_ids": tool_call_ids,
    }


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
                execution = entry["origin"]["execution_id"]
                if execution in results:
                    raise ValueError(f"Duplicate execution ID for {entry['id']}")
                results[execution] = graph_result(
                    data, entry["id"], entry["graph_sha256"], entry["state"]
                )
        # Drain the tar padding so the decompressor can finish and check its checksum.
        while decompressed.stdout.read(1024**2):
            pass
        if decompressed.wait():
            raise RuntimeError("Graph archive decompression failed")
    if wanted:
        raise ValueError(f"Graph archive is missing {len(wanted)} indexed members")
    return results


def read_parquet_graph_results(export: Path) -> dict:
    import pyarrow.parquet as pq

    with (export / "traces.jsonl").open() as stream:
        indexed = [json.loads(line) for line in stream]
    wanted = {row["trace_id"]: row for row in indexed}
    if not indexed or len(wanted) != len(indexed):
        raise ValueError("Empty trace index or duplicate graph IDs")
    columns = [
        "trace_id",
        "execution_id",
        "annotation_state",
        "graph_sha256",
        "input_fingerprint",
        "graph_json",
    ]
    results = {}
    for shard in sorted((export / "parquet").rglob("*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=8, columns=columns):
            for row in batch.to_pylist():
                graph_id = row["trace_id"]
                entry = wanted.pop(graph_id, None)
                execution = row["execution_id"]
                if (
                    entry is None
                    or not execution
                    or execution in results
                    or any(
                        row[key] != entry[key]
                        for key in ("graph_sha256", "input_fingerprint")
                    )
                ):
                    raise ValueError(
                        f"Index or execution identity mismatch for {graph_id}"
                    )
                results[execution] = graph_result(
                    row["graph_json"].encode("utf-8"),
                    graph_id,
                    entry["graph_sha256"],
                    row["annotation_state"],
                )
    if wanted:
        raise ValueError(f"Parquet export is missing {len(wanted)} indexed graphs")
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
                        "graph_sha256": results.get("graph_sha256", ""),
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
                        "submission_hypotheses": results.get(
                            "submission_hypotheses", 0
                        ),
                        "contradicted_submission_hypotheses": results.get(
                            "contradicted_submission_hypotheses", 0
                        ),
                        "linked_tool_call_ids": json.dumps(
                            results.get("linked_tool_call_ids", [])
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


def score_summary(by_environment, metric):
    pass_scores, linked_scores = zip(*by_environment.values(), strict=True)
    return {
        metric: mean(pass_scores),
        f"{metric}_sd": stdev(pass_scores),
        f"linked_{metric}": mean(linked_scores),
        f"linked_{metric}_sd": stdev(linked_scores),
    }


def summarize(
    trials, *, all_five=False, average_scaffolds=False, screen_contradictions=False
):
    groups = defaultdict(list)
    for trial in trials:
        if trial["in_plot"]:
            groups[trial["model"], trial["agent"]].append(trial)

    with RELEASE_DATES_CSV.open(newline="") as stream:
        labels = {row["model"]: row["model_label"] for row in csv.DictReader(stream)}
    assignments = set()
    summaries = []
    model_scores = defaultdict(dict)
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
            linked = sum(
                r["submission_evidence"] == "linked"
                and (
                    not screen_contradictions
                    or int(r["contradicted_submission_hypotheses"]) == 0
                )
                for r in passed
            )
            estimates = tuple(
                (count / 5) ** 5 if all_five else 1 - (1 - count / 5) ** 5
                for count in (len(passed), linked)
            )
            by_environment[environment].append(estimates)
        scores = {
            env: tuple(100 * mean(values) for values in zip(*tasks, strict=True))
            for env, tasks in by_environment.items()
        }
        scaffold = "ReAct" if agent == "react" else "Native coding"
        metadata = {
            "model": model,
            "label": labels[model],
            "release_date": date.fromisoformat(rows[0]["release_date"]),
            "family": rows[0]["family"],
        }
        if average_scaffolds:
            model_scores[model][scaffold] = metadata, scores
        else:
            summaries.append(
                {**metadata, "scaffold": scaffold, **score_summary(scores, metric)}
            )
    if len(assignments) != 1 or len(groups) != 18:
        raise ValueError("The plotted systems must share the same assignments")
    for model, scaffolds in model_scores.items():
        if scaffolds.keys() != set(SCAFFOLDS):
            raise ValueError(f"Expected both scaffolds for {model}")
        (metadata, native), (_, react) = (scaffolds[s] for s in SCAFFOLDS)
        if native.keys() != react.keys():
            raise ValueError(f"Scaffold environments differ for {model}")
        averaged = {
            env: tuple(mean(pair) for pair in zip(native[env], react[env], strict=True))
            for env in native
        }
        summaries.append(
            {**metadata, "scaffold": AVERAGE_LABEL, **score_summary(averaged, metric)}
        )
    return summaries


def draw(
    summaries,
    *,
    all_five=False,
    average_scaffolds=False,
    by_family=False,
    single_column=False,
    screen_contradictions=False,
):
    lama.get_style("main")
    panels = (AVERAGE_LABEL,) if average_scaffolds else SCAFFOLDS
    panel_key = "family" if by_family else "scaffold"
    if by_family:
        panels = tuple(FAMILY_COLORS)
    show_sd = not all_five and not average_scaffolds
    width = lama.ONE_COL_WIDTH if single_column else lama.TWO_COL_WIDTH
    fig, grid = plt.subplots(
        1, len(panels), squeeze=False, sharey=True, figsize=(width, 3.8)
    )
    axes = grid[0]
    fig.subplots_adjust(left=0.102, right=0.979, top=0.88, bottom=0.31, wspace=0.16)
    if single_column:
        fig.subplots_adjust(left=0.19, right=0.975, top=0.965, bottom=0.29)
    metric = "pass_pow_5" if all_five else "pass_at_5"
    metric_label = "Pass$^5$" if all_five else "Pass@5"
    evidence_label = "with a detected evidence link"
    if screen_contradictions:
        evidence_label += " and no detected contradiction"
    series = (
        (metric, metric_label, True),
        (f"linked_{metric}", f"{metric_label} {evidence_label}", False),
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
    if by_family or single_column:
        ticks = [ticks[i] for i in (0, 2, 4, 5)]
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
    for index, (ax, panel) in enumerate(zip(axes, panels, strict=True)):
        points = sorted(
            (row for row in summaries if row[panel_key] == panel),
            key=lambda row: row["release_date"],
        )
        pass_frontier_models = {
            row["model"] for row in frontier_records(points, metric)
        }
        for metric, _, filled in series:
            frontier = frontier_records(points, metric)
            x = [row["release_date"] for row in frontier]
            y = [row[metric] for row in frontier]
            if show_sd:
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
            markers = points if by_family else frontier
            colors = [FAMILY_COLORS[row["family"]] for row in markers]
            ax.scatter(
                [row["release_date"] for row in markers],
                [row[metric] for row in markers],
                marker="o",
                s=30,
                edgecolors=colors,
                facecolors=colors if filled else "white",
                linewidths=1.0,
                zorder=3,
            )
            for row in markers:
                if (
                    single_column
                    and not filled
                    and row["model"] in pass_frontier_models
                ):
                    continue
                offsets, default = (
                    (label_offsets, (-4, 7, "right"))
                    if filled
                    else (linked_label_offsets, (4, -10, "left"))
                )
                dx, dy, align = offsets.get(row["model"], default)
                if average_scaffolds and filled and row["model"] == "gpt-5-2025-08-07":
                    dx, dy, align = -6, 8, "right"
                if not all_five and not filled and row["model"] == "claude-opus-5-5":
                    dx, dy, align = -5, 7, "right"
                if all_five and not filled and row["model"] == "kimi-k2-0905":
                    dy = -13
                if by_family:
                    dx, dy, align = 0, (8 if filled else -8), "center"
                if single_column and not filled:
                    dx, dy, align = 1, 10, "right"
                if single_column and row["model"] == "gpt-5-2025-08-07":
                    dx, dy, align = 1, 17, "left"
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
        if not single_column:
            ax.set_title(panel, loc="left", pad=10)
        lama.range_frame(ax, mdates.date2num(ticks), [0, 100], nice=False, pad=0)
        if by_family and index > 0:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", left=False, labelleft=False)
        ax.set_xlim(min(dates) - 25, max(dates) + 60)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
        ax.tick_params(axis="both", labelsize=8)
        ax.tick_params(axis="x", labelrotation=0 if single_column else 28)
        if not by_family:
            ax.set_xlabel("Model release date", fontsize=9, labelpad=5)
    if by_family:
        fig.supxlabel("Model release date", y=0.16, fontsize=9)
    axes[0].set_yticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel(
        f"{metric_label} (%)"
        if single_column or by_family
        else "Estimated probability (%)",
        fontsize=9,
    )
    axes[0].set_ylim(y_min - 3, y_max + 4)

    metric_handles = [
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
    family_handles = [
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
        if not by_family
    ]
    if single_column or by_family:
        evidence_handle = metric_handles[1]
        evidence_handle.set_label(evidence_label.capitalize())
        evidence_handle.set_linestyle("none")
        legends = (
            [([evidence_handle], 0.112), (family_handles, 0.057)]
            if single_column
            else [([evidence_handle], 0.058)]
        )
        for handles, y in legends:
            fig.legend(
                handles=handles,
                loc="lower center",
                bbox_to_anchor=(0.5, y),
                ncol=len(handles),
                handletextpad=0.4,
                columnspacing=1.1,
                fontsize=7.1,
                frameon=False,
            )
    else:
        fig.legend(
            handles=metric_handles + family_handles,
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
        "Bars show ±1 SD across environments. Unassessed links receive no credit."
        if show_sd
        else "Native coding and ReAct weighted equally. Unassessed links receive no credit."
        if by_family
        else "Unassessed links receive no credit.",
        ha="center",
        fontsize=6.5,
    )
    suffix = f"{SUFFIX}_pass_pow_5" if all_five else SUFFIX
    if average_scaffolds:
        suffix += "_scaffold_average"
    if by_family:
        suffix += "_by_family"
    if screen_contradictions:
        suffix += CONTRADICTION_SUFFIX
    if single_column:
        suffix += "_single_column"
    if single_column or screen_contradictions:
        fig.savefig(output_path(suffix).with_suffix(".pdf"))
    save(fig, output_path(suffix))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path)
    source.add_argument(
        "--parquet-export",
        type=Path,
        help="Revised graph directory with traces.jsonl and parquet/",
    )
    parser.add_argument("--trace-index", type=Path)
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument(
        "--average-scaffolds",
        action="store_true",
        help="Plot one frontier panel with Native coding and ReAct weighted equally",
    )
    layout.add_argument(
        "--by-family",
        action="store_true",
        help="Plot one panel per model family, with Native coding and ReAct weighted equally",
    )
    parser.add_argument(
        "--pass-pow-5",
        action="store_true",
        help="Plot all-five success without SD bars",
    )
    parser.add_argument(
        "--single-column",
        action="store_true",
        help="Export the combined panel at single-column width",
    )
    parser.add_argument(
        "--screen-contradictions",
        action="store_true",
        help="Require a detected evidence link and no detected contradiction of a submitted hypothesis",
    )
    args = parser.parse_args()
    if (args.archive is None) != (args.trace_index is None):
        parser.error("--archive and --trace-index must be supplied together")
    if args.single_column and args.by_family:
        parser.error("--single-column uses the combined panel")

    suffix = SUFFIX + CONTRADICTION_SUFFIX if args.screen_contradictions else SUFFIX
    destination = output_path(suffix).with_suffix(".csv")
    if args.archive is not None or args.parquet_export is not None:
        graphs = (
            read_parquet_graph_results(args.parquet_export)
            if args.parquet_export is not None
            else read_graph_results(args.archive, args.trace_index)
        )
        trials = load_trials(graphs)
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
    options = {
        "all_five": args.pass_pow_5,
        "average_scaffolds": args.average_scaffolds
        or args.by_family
        or args.single_column,
        "screen_contradictions": args.screen_contradictions,
    }
    draw(
        summarize(trials, **options),
        by_family=args.by_family,
        single_column=args.single_column,
        **options,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
