"""Separate numerical consistency from trace-supported claims in intervention runs."""

import argparse
import gzip
import hashlib
import json
import lzma
import re
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import pyarrow.parquet as pq
from analyze_mini_checkpoint_intervention import read_csv, write_csv
from label_mini_scientific_support import (
    ROOT,
    Assessment,
    assess,
    canonical_smiles,
    circuit_task,
    get_resistance_between_nodes,
    json_object,
    literal,
    nmr_peaks,
    recorded_results,
    submission_boundary,
)

from corral.epistemic_analysis.context import is_submission_call
from corral.epistemic_analysis.patterns import analyze_answer_provenance

ENVIRONMENTS = ("resistor_network", "spectra_elucidation")
NMR_TOOLS = {"carbon_nmr_spectra", "proton_nmr_spectra", "simulate_spectra"}
LABELS = ("supported", "insufficiently_supported", "unassessable")
UNASSESSED = LABELS[2]
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
PAIR_LINE = re.compile(r"^\s*([ABN]\w*)\s+([ABN]\w*)\s+(.*)$")
OUTPUT_FIELDS = ("output", "aggregated_output", "stdout")


@cache
def trial_from_report(path, task, execution):
    with open_report(path) as stream:
        rows = json.load(stream)["task_results"][task]["trials"]
    return next(row for row in rows if row["trial_id"] == execution)


def open_report(path):
    opener = {".gz": gzip.open, ".xz": lzma.open}.get(path.suffix, open)
    return opener(path, "rt")


def cohort(scored, reports):
    after = []
    for experiment, filename in (
        ("checkpoint_switch", "children_scored.csv"),
        ("nmr_milestone", "nmr_children_scored.csv"),
    ):
        for r in read_csv(scored / filename):
            env = r.get("env", "spectra_elucidation")
            if env not in ENVIRONMENTS:
                continue
            after.append(
                {
                    "experiment": experiment,
                    "stage": "after",
                    "arm": r["arm"],
                    "environment": env,
                    "level": r["level"],
                    "task_id": r["task"],
                    "scaffold": r.get("scaffold", "claude-code"),
                    "model": r.get("model_requested", r.get("model_reported")),
                    "execution_id": r.get("child_execution_id", r.get("execution_id")),
                    "source_execution_id": r["source_execution_id"],
                    "checkpoint": r.get("checkpoint_hash", r.get("source_checkpoint")),
                    "cutoff": r.get("step", ""),
                    "inherited_messages": int(r["inherited_messages"]),
                    "report_file": str(reports / r["report_file"]),
                }
            )
    parents = {(r["experiment"], r["source_execution_id"]) for r in after}
    tasks = defaultdict(set)
    for r in after:
        tasks[r["experiment"], r["scaffold"]].add(
            (r["environment"], r["level"], r["task_id"])
        )
    before = []
    for env in ENVIRONMENTS:
        base = ROOT / "reports" / env / "mini-v2"
        for r in read_csv(base / "trials.csv"):
            is_opus = r["agent"] == "claude-code" and r["model"] in {
                "claude-opus-4-7",
                "claude-opus-5-5",
            }
            is_gpt = r["agent"] == "codex" and r["model"] in {
                "gpt-5.6-sol",
                "gpt-6.1-sol",
            }
            for experiment in ("checkpoint_switch", "nmr_milestone"):
                if (env, r["level"], r["task_id"]) not in tasks[experiment, r["agent"]]:
                    continue
                if not (is_opus or (is_gpt and experiment == "checkpoint_switch")):
                    continue
                before.append(
                    {
                        "experiment": experiment,
                        "stage": "before",
                        "arm": "original_from_scratch",
                        "environment": env,
                        "level": r["level"],
                        "task_id": r["task_id"],
                        "scaffold": r["agent"],
                        "model": r["model"],
                        "execution_id": r["execution_id"],
                        "source_execution_id": "",
                        "checkpoint": "",
                        "cutoff": "",
                        "inherited_messages": 0,
                        "report_file": str(base / r["report_file"]),
                    }
                )
    rows = before + after
    expected_parents = {(r["experiment"], r["execution_id"]) for r in before}
    if not {key for key in parents if key[1]} <= expected_parents:
        raise ValueError("A continuation parent is absent from the original reports")
    for r in rows:
        r["selected_parent"] = (r["experiment"], r["execution_id"]) in parents
        r["trial"] = trial_from_report(
            Path(r["report_file"]), r["task_id"], r["execution_id"]
        )
    return rows


def nmr_bank(rows):
    observations = defaultdict(lambda: defaultdict(set))
    predictions = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    for row in rows:
        if row["environment"] != "spectra_elucidation":
            continue
        key = row["level"], row["task_id"]
        messages = row["trial"]["messages"]
        cutoff = submission_boundary(messages)
        stop = len(messages) if cutoff is None else cutoff
        for _, name, args, content in recorded_results(messages, stop, NMR_TOOLS):
            if name == "simulate_spectra":
                p = json_object(content) or literal(content)
                candidate = canonical_smiles(args.get("smiles", ""))
                if candidate and isinstance(p, dict):
                    pair = (
                        nmr_peaks(p.get("c13_nmr"), proton=False),
                        nmr_peaks(p.get("h_nmr"), proton=True),
                    )
                    if all(pair):
                        predictions[key][candidate][pair].add(row["execution_id"])
            else:
                peaks = nmr_peaks(content, proton=name == "proton_nmr_spectra")
                if peaks:
                    observations[key][name].add(peaks)
    return observations, predictions


def nmr_consistency(row, bank):
    observations, predictions = bank
    key = row["level"], row["task_id"]
    answer = (row["trial"].get("output") or {}).get("answer")
    candidate = canonical_smiles(answer) if isinstance(answer, str) else None
    evidence = observations[key]
    cached = predictions[key].get(candidate, {})
    modalities = ("carbon_nmr_spectra", "proton_nmr_spectra")
    rule = "same_task_recorded_nmr_recomparison"
    if len(cached) != 1 or any(len(evidence[name]) != 1 for name in modalities):
        return Assessment(
            UNASSESSED,
            rule,
            "No unique same-task observed and predicted NMR pair for the submitted candidate.",
        )
    observed = tuple(next(iter(evidence[name])) for name in modalities)
    predicted, donors = next(iter(cached.items()))
    sources = {"simulation_execution_ids": sorted(donors)}
    if predicted == observed:
        return Assessment(
            "supported",
            rule,
            "A same-task simulation of the submitted candidate matches both observed spectra.",
            sources,
        )
    if any(
        len(by_pair) == 1 and observed in by_pair
        for by_pair in predictions[key].values()
    ):
        return Assessment(
            "insufficiently_supported",
            rule,
            "The compared candidate differs while an available candidate matches both spectra.",
            sources,
        )
    return Assessment(
        UNASSESSED,
        rule,
        "The candidate differs and the available records supply no exact matching comparison.",
        sources,
    )


def topology_key(candidate):
    try:
        return sorted(
            (*sorted((a, b)), float(candidate["resistors"][rid]))
            for a, b, rid in candidate["connections"]
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def rounded_match(value, target):
    mantissa, _, exponent = value.lower().partition("e")
    digits = len(mantissa.partition(".")[2])
    precision = 0.50001 * 10 ** (int(exponent or "0") - digits)
    return abs(float(value) - target) <= max(1e-8, precision)


def quantitative_circuit_results(row, numerical, cutoff, *, allow_summary=True):
    if numerical.label == UNASSESSED or cutoff is None:
        return []
    trial = row["trial"]
    answer = trial["output"]["answer"]
    topology = json_object(answer)
    topology_json = json.dumps(topology)
    signature = topology_key(topology)
    public, _ = circuit_task(row["level"], row["task_id"])
    measurements = {
        tuple(sorted((m["node_a"], m["node_b"]))): m["resistance"]
        for m in public["measurements"]
    }
    if "max_error_ohms" not in numerical.evidence:
        return []
    predictions = {
        key: get_resistance_between_nodes(topology_json, list(key))
        for key in measurements
    }
    max_error = numerical.evidence["max_error_ohms"]
    messages = trial["messages"]
    hits = set()
    for i, _, args, content in recorded_results(
        messages, cutoff, {"validate_measurements"}
    ):
        if topology_key(json_object(args.get("topology"))) != signature:
            continue
        result = json_object(content) or {}
        tested = {
            tuple(sorted(item["nodes"].split("-"))): item.get("actual")
            for item in result.get("detailed_errors", [])
        }
        if (
            tested == measurements
            and abs(result.get("max_error", -1) - max_error) < 1e-8
        ):
            hits.add(i)
    for i, message in enumerate(messages[:cutoff]):
        if message["role"] != "tool" or message.get("is_error"):
            continue
        text = message.get("content") or ""
        wrapper = json_object(text)
        if wrapper:
            text = "\n".join(
                wrapper[k] for k in OUTPUT_FIELDS if isinstance(wrapper.get(k), str)
            )
        if not isinstance(text, str):
            continue
        compared = set()
        for line in text.splitlines():
            match = PAIR_LINE.match(line)
            if not match:
                continue
            pair = tuple(sorted(match.groups()[:2]))
            values = re.findall(NUMBER, match[3])
            if (
                pair in predictions
                and values
                and any(
                    len(v.partition(".")[2]) >= 4
                    and abs(float(v) - measurements[pair]) < 0.1
                    and rounded_match(v, predictions[pair])
                    for v in values[:2]
                )
            ):
                compared.add(pair)
        if compared == predictions.keys():
            hits.add(i)
            continue
        if not allow_summary:
            continue
        for start in re.finditer(r'\{\s*["\']resistors["\']\s*:', text):
            try:
                candidate, end = json.JSONDecoder().raw_decode(text[start.start() :])
            except json.JSONDecodeError:
                continue
            if topology_key(candidate) != signature:
                continue
            context = (
                text[max(0, start.start() - 150) : start.start()]
                + "\n"
                + text[start.start() + end : start.start() + end + 100]
            )
            for word in re.finditer(NUMBER, context):
                value = word[0]
                if (
                    "." in value
                    and float(value) > 0
                    and rounded_match(value, max_error)
                    and abs(float(value) - max_error) <= max(1e-8, max_error * 0.01)
                ):
                    hits.add(i)
                    break
    return sorted(hits)


def graph_links(export, executions):
    index = {
        row["trace_id"]: row["graph_sha256"]
        for row in map(json.loads, (export / "traces.jsonl").read_text().splitlines())
    }
    found = {}
    for shard in sorted((export / "parquet").rglob("*.parquet")):
        file = pq.ParquetFile(shard)
        ids = file.read(columns=["execution_id"]).column(0).to_pylist()
        if not executions.intersection(ids):
            continue
        for row in file.read(
            columns=["execution_id", "trace_id", "graph_json"]
        ).to_pylist():
            identity = row["execution_id"]
            if identity not in executions:
                continue
            data = row["graph_json"].encode()
            if (
                identity in found
                or hashlib.sha256(data).hexdigest() != index[row["trace_id"]]
            ):
                raise ValueError(
                    f"Annotation identity or checksum mismatch for {identity}"
                )
            graph = json.loads(data)
            sources = graph["message_sources"]
            messages = graph["messages"]
            submissions = [
                i
                for i, m in enumerate(messages)
                if is_submission_call(m, sources[i] if i < len(sources) else None)
            ]
            nodes = {n["node_id"]: n for n in graph["nodes"]}
            evidence = set()
            if submissions:
                cutoff = submissions[-1]
                for claim in analyze_answer_provenance(graph)["claims"]:
                    if nodes[claim["node_id"]]["time"] == cutoff and any(
                        q["msg_idx"] == cutoff for q in claim["support"]
                    ):
                        evidence.update(
                            path["evidence_id"] for path in claim["evidence_paths"]
                        )
            tool_ids = {
                sources[q["msg_idx"]].get("tool_call_id")
                for node_id in evidence
                for q in nodes[node_id]["support"]
                if q["msg_idx"] < len(sources)
                and messages[q["msg_idx"]]["role"] == "tool"
            }
            found[identity] = row["trace_id"], len(evidence), tool_ids - {None}
    return found


def score_rows(rows, graph_results):
    bank = nmr_bank(rows)
    scored = []
    for row in rows:
        trial = row["trial"]
        messages = trial["messages"]
        cutoff = submission_boundary(messages)
        direct = assess(row, trial)
        if row["environment"] == "spectra_elucidation":
            numerical = nmr_consistency(row, bank)
            trace = direct
            indices = direct.evidence.get("submitted_simulation_messages", [])
        else:
            numerical = direct
            indices = quantitative_circuit_results(row, numerical, cutoff)
            verdict = numerical.label if indices else UNASSESSED
            trace = Assessment(
                verdict,
                "recorded_circuit_fit",
                "A recorded numerical check matches the submitted circuit."
                if indices
                else "No verifiable recorded numerical check tied to the submitted circuit.",
            )
        graph_id, link_count, tool_ids = graph_results.get(
            row["execution_id"], ("", 0, set())
        )
        annotated = any(messages[i].get("tool_call_id") in tool_ids for i in indices)
        scored.append(
            {
                **{k: v for k, v in row.items() if k != "trial"},
                "benchmark_success": trial["success"],
                "numerical_consistency": numerical.label,
                "numerical_reason": numerical.reason,
                "numerical_evidence": json.dumps(numerical.evidence, sort_keys=True),
                "trace_support": trace.label,
                "trace_reason": trace.reason,
                "quantitative_trace_messages": json.dumps(indices),
                "post_fork_quantitative_evidence": any(
                    i >= row["inherited_messages"] for i in indices
                )
                if row["source_execution_id"]
                else "",
                "annotation_graph_id": graph_id,
                "annotation_evidence_link_count": link_count if graph_id else "",
                "annotation_links_quantitative_result": annotated if graph_id else "",
            }
        )
    return scored


def summarize(rows, dimensions):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in dimensions)].append(row)
    result = []
    for key, group in sorted(groups.items()):
        row = dict(zip(dimensions, key, strict=True))
        row["trials"] = len(group)
        row["benchmark_passes"] = sum(r["benchmark_success"] for r in group)
        for metric in ("numerical_consistency", "trace_support"):
            counts = Counter(r[metric] for r in group)
            row.update({f"{metric}_{label}": counts[label] for label in LABELS})
        row["annotated"] = sum(bool(r["annotation_graph_id"]) for r in group)
        row["any_annotation_link"] = sum(
            bool(r["annotation_evidence_link_count"]) for r in group
        )
        row["annotation_links_quantitative_result"] = sum(
            r["annotation_links_quantitative_result"] is True for r in group
        )
        result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scored", type=Path)
    parser.add_argument("reports", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = cohort(args.scored.resolve(), args.reports.resolve())
    graphs = graph_links(args.annotations, {r["execution_id"] for r in rows})
    scored = score_rows(rows, graphs)
    dimensions = ("experiment", "stage", "environment", "scaffold", "arm", "model")
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "traces.csv", scored)
    write_csv(args.output / "summary.csv", summarize(scored, dimensions))
    write_csv(
        args.output / "by_task.csv",
        summarize(scored, (*dimensions, "level", "task_id")),
    )
    write_csv(
        args.output / "selected_parents.csv",
        [r for r in scored if r["selected_parent"]],
    )
    write_csv(
        args.output / "by_cutoff.csv",
        summarize(
            [
                r
                for r in scored
                if r["experiment"] == "checkpoint_switch" and r["stage"] == "after"
            ],
            (*dimensions, "cutoff"),
        ),
    )


if __name__ == "__main__":
    main()
