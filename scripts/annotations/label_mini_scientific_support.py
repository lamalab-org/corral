"""Audit scientific support for Mini v2 submissions with deterministic checks."""

import argparse
import ast
import csv
import gzip
import json
import lzma
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from functools import cache
from math import isfinite
from pathlib import Path
from subprocess import check_output

from rdkit import Chem, rdBase

from corral.epistemic_analysis.context import is_submission_call

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tasks/resistor_network/src"))
from resistor_network.utils import get_resistance_between_nodes  # noqa: E402

OUTPUTS = ROOT / "corral_mini/mini-v2/outputs"
INDEX = OUTPUTS / "mini_v2_plot_data.csv"
EVIDENCE = OUTPUTS / "v2_model_generations_submission_evidence_by_release.csv"
MODELS = ("claude-opus-5-5", "claude-opus-4-7")
CIRCUIT_TASK_REVISION = "9269652a4bd6bc7963a93e8be5704e279d711a9f"
LABELS = ("supported", "insufficiently_supported", "unassessable")
NUMERICAL_ENVIRONMENTS = ("resistor_network", "spectra_elucidation", "stargazer")
UNIMPLEMENTED = {
    "afm": "The check needs to tie the reported result to the acquired instrument artifact.",
    "corral_md": "The check needs the submission artifact and task-specific numerical verification.",
    "inference_opt": "The check needs evidence tied to the exact submitted policy and claim.",
    "psychometrics": "The check needs a task-specific statistical criterion and recorded analysis.",
    "wetlab": "The check needs a rule tying discriminating observations to the submitted identifications.",
}


@dataclass(frozen=True)
class Assessment:
    label: str
    rule: str
    reason: str
    evidence: dict = field(default_factory=dict)


@cache
def circuit_task(level: str, task_id: str) -> tuple[dict, str]:
    path = (
        f"tasks/resistor_network/environments/level_{level}/tasks_json/{task_id}.json"
    )
    source = f"{CIRCUIT_TASK_REVISION}:{path}"
    records = json.loads(check_output(["git", "show", source], cwd=ROOT))
    task = next(item for item in records if item["id"] == task_id)
    return task["initial_input"], source


def json_object(text):
    try:
        value = text if isinstance(text, dict) else json.loads(text)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def circuit_support(row, trial, answer) -> Assessment:
    rule = "circuit_public_consistency"
    candidate = json_object(answer)
    if candidate is None:
        return Assessment("unassessable", rule, "No parseable submitted circuit.")
    inputs, source = circuit_task(row["level"], row["task_id"])
    measurements = inputs["measurements"]
    notes = "\n".join(inputs["notes"])
    count_text = re.search(r"The circuit contains (\d+) positive", notes)
    tolerance_text = re.search(r"within ([\d.]+) ohms", notes)
    pool_text = re.search(r"list \(ohms\): (\[[\d, ]+\])", notes)
    if not (count_text and tolerance_text and pool_text):
        return Assessment(
            "unassessable", rule, "Public circuit constraints are unavailable."
        )
    tolerance = float(tolerance_text[1])
    required_count = int(count_text[1])
    allowed_values = set(json.loads(pool_text[1]))
    evidence = {
        "source": source,
        "pairs": len(measurements),
        "tolerance_ohms": tolerance,
    }

    for message in trial.get("messages") or []:
        if message.get("role") != "user":
            continue
        provided = re.search(
            r"(?m)^- measurements: (\[.*\])$", message.get("content") or ""
        )
        if provided:
            try:
                recorded = ast.literal_eval(provided[1])
            except (ValueError, SyntaxError):
                return Assessment(
                    "unassessable",
                    rule,
                    "Recorded measurements could not be parsed.",
                    evidence,
                )
            if recorded != measurements:
                return Assessment(
                    "unassessable",
                    rule,
                    "Recorded measurements differ from the frozen task.",
                    evidence,
                )

    resistors, connections = candidate.get("resistors"), candidate.get("connections")
    if not isinstance(resistors, dict) or not isinstance(connections, list):
        return Assessment(
            "unassessable",
            rule,
            "Submitted circuit is missing topology fields.",
            evidence,
        )
    if len(resistors) != required_count or any(
        type(value) not in (int, float) or value not in allowed_values
        for value in resistors.values()
    ):
        return Assessment(
            "insufficiently_supported",
            rule,
            "Submitted circuit violates the public resistor count or value pool.",
            evidence,
        )
    if any(
        not isinstance(edge, list)
        or len(edge) != 3
        or not all(isinstance(part, str) for part in edge)
        for edge in connections
    ):
        return Assessment(
            "unassessable", rule, "Submitted connections are malformed.", evidence
        )
    edges = [tuple(sorted(edge[:2])) for edge in connections]
    terminals = {item[key] for item in measurements for key in ("node_a", "node_b")}
    if (
        len(set(edges)) != len(edges)
        or {node for edge in edges for node in edge} != terminals
    ):
        return Assessment(
            "insufficiently_supported",
            rule,
            "Submitted circuit violates the public node or edge constraints.",
            evidence,
        )

    topology = json.dumps(candidate)
    try:
        residuals = [
            abs(
                get_resistance_between_nodes(topology, [item["node_a"], item["node_b"]])
                - item["resistance"]
            )
            for item in measurements
        ]
    except ValueError:
        return Assessment(
            "unassessable",
            rule,
            "The submitted circuit could not be simulated.",
            evidence,
        )
    matched = sum(residual <= tolerance for residual in residuals)
    evidence.update(pairs_within_tolerance=matched, max_error_ohms=max(residuals))
    if matched == len(measurements):
        return Assessment(
            "supported",
            rule,
            "The submitted circuit satisfies the public constraints and reproduces every supplied reading.",
            evidence,
        )
    return Assessment(
        "insufficiently_supported",
        rule,
        "The submitted circuit contradicts one or more supplied readings.",
        evidence,
    )


def stargazer_support(_row, trial, answer, *, fit_only=False) -> Assessment:
    rule = "stargazer_public_fit"
    candidate = json_object(answer)
    if not candidate or not candidate.get("planets"):
        return Assessment(
            "unassessable",
            rule,
            "The saved answer has no assessable non-null planet model.",
        )
    # These saved diagnostics are computed from the public RV series. Hidden
    # match, count, per-planet gates, task hints and the benchmark score are unused.
    metadata = (trial.get("evaluation") or {}).get("metadata", {})
    evaluation = metadata.get("evaluation") or {}
    details = evaluation.get("success_details") or {}
    criteria = metadata.get("criteria") or {}
    rms, sigma, delta, factor = (
        details.get("rms_ms"),
        details.get("median_sigma_ms"),
        details.get("delta_bic_per_point"),
        criteria.get("maximum_rms_factor"),
    )
    if (
        not all(
            type(value) in (float, int) and isfinite(value)
            for value in (rms, sigma, delta, factor)
        )
        or sigma <= 0
        or factor <= 0
    ):
        return Assessment(
            "unassessable",
            rule,
            "Public-fit diagnostics or their criteria are missing.",
        )
    limit = factor * sigma
    evidence = {
        "source": "evaluation.metadata.evaluation.success_details",
        "rms_ms": rms,
        "public_rms_limit_ms": limit,
        "delta_bic_per_point": delta,
    }
    if rms > limit or delta <= 0:
        return Assessment(
            "insufficiently_supported",
            rule,
            "The submitted model fails a public fit check for residual RMS or improvement over the null BIC.",
            evidence,
        )
    if fit_only:
        return Assessment(
            "supported",
            rule,
            "The submitted model fits the observed velocities within the public RMS limit and improves on the null BIC.",
            evidence,
        )
    return Assessment(
        "unassessable",
        rule,
        "Public fit checks pass, but the record has no deterministic assessment of competing planet counts.",
        evidence,
    )


def submission_boundary(messages):
    return next(
        (
            i
            for i in reversed(range(len(messages)))
            if is_submission_call(
                {**messages[i], "content": messages[i].get("content") or ""}
            )
        ),
        None,
    )


def recorded_results(messages, cutoff, tool_names):
    """Pair structured calls with successful transport and pre-submission results."""
    calls = {}
    for i, message in enumerate(messages[:cutoff]):
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                name = function.get("name")
                if name in tool_names and call.get("id"):
                    calls[call["id"]] = (
                        name,
                        json_object(function.get("arguments")) or {},
                    )
        elif message.get("role") == "tool" and not message.get("is_error"):
            call = calls.get(message.get("tool_call_id"))
            if call and isinstance(message.get("content"), str):
                yield i, *call, message["content"].removeprefix("Observation:").strip()


def literal(text):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None


def retrosynthesis_support(_row, trial, answer) -> Assessment:
    rule = "retrosynthesis_recorded_route_validation"
    route = json_object(answer)
    messages = trial.get("messages") or []
    cutoff = submission_boundary(messages)
    if route is None or cutoff is None:
        return Assessment(
            "unassessable",
            rule,
            "The exact route or the submission boundary is missing.",
        )
    results = []
    for i, _, args, content in recorded_results(messages, cutoff, {"verify_route"}):
        if json_object(args.get("route")) == route:
            result = literal(content)
            if (
                isinstance(result, tuple)
                and len(result) == 2
                and type(result[0]) is bool
                and isinstance(result[1], str)
            ):
                results.append((i, result[0], result[1]))
    evidence = {
        "submission_message": cutoff,
        "matching_result_messages": [r[0] for r in results],
    }
    invalid = any(
        not passed
        and (
            "does not apply to the parent molecule" in reason
            or "reactants do not match any complete outcome" in reason
        )
        for _, passed, reason in results
    )
    if invalid and not any(passed for _, passed, _ in results):
        return Assessment(
            "insufficiently_supported",
            rule,
            "A pre-submission route check rejects a material reaction in the exact submitted route.",
            evidence,
        )
    if any(passed for _, passed, _ in results):
        return Assessment(
            "unassessable",
            rule,
            "The matching check covers catalog steps and structure, with task-specific constraints unverified.",
            evidence,
        )
    return Assessment(
        "unassessable",
        rule,
        "No conclusive pre-submission check of the exact route is recorded.",
        evidence,
    )


@cache
def canonical_smiles(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles.strip())
    return Chem.MolToSmiles(molecule) if molecule is not None else None


def nmr_peaks(text, *, proton):
    """Read the recorded predictor's printed peaks, preserving multiplicity."""
    if not isinstance(text, str):
        return ()
    number = r"-?\d+(?:\.\d+)?"
    if proton:
        peak = rf"({number})\s*\(([^()]*)\)"
        body = re.fullmatch(r"Deltas:?\s*(.*?)\.?\s*", text.strip())
        if not body or re.sub(peak, "", body[1]).strip(" ,"):
            return ()
        results = []
        for ppm, description in re.findall(peak, body[1]):
            integral = re.search(r"(?:^|,\s*)(\d+)H\s*$", description)
            if not integral:
                return ()
            results.append((float(ppm), int(integral[1])))
        return tuple(sorted(results))
    body = re.fullmatch(rf"Deltas:\s*({number}(?:\s*,\s*{number})*)\s*", text.strip())
    return tuple(sorted(float(ppm) for ppm in body[1].split(","))) if body else ()


def spectra_support(_row, trial, answer) -> Assessment:
    rule = "spectroscopy_recorded_nmr_comparison"
    submitted = canonical_smiles(answer) if isinstance(answer, str) else None
    messages = trial.get("messages") or []
    cutoff = submission_boundary(messages)
    if submitted is None or cutoff is None:
        return Assessment(
            "unassessable",
            rule,
            "Submitted structure or its submission boundary is missing.",
        )
    tools = {"carbon_nmr_spectra", "proton_nmr_spectra", "simulate_spectra"}
    observations = {"carbon_nmr_spectra": {}, "proton_nmr_spectra": {}}
    simulated = []
    for i, name, args, content in recorded_results(messages, cutoff, tools):
        if name != "simulate_spectra":
            peaks = nmr_peaks(content, proton=name == "proton_nmr_spectra")
            if peaks:
                observations[name].setdefault(peaks, []).append(i)
            continue
        smiles = args.get("smiles")
        candidate = canonical_smiles(smiles) if isinstance(smiles, str) else None
        payload = json_object(content) or literal(content)
        if not candidate or not isinstance(payload, dict):
            continue
        carbon = nmr_peaks(payload.get("c13_nmr"), proton=False)
        proton = nmr_peaks(payload.get("h_nmr"), proton=True)
        if carbon and proton:
            simulated.append((candidate, i, carbon, proton))

    evidence = {"submission_message": cutoff}
    if any(len(spectra) != 1 for spectra in observations.values()):
        return Assessment(
            "unassessable",
            rule,
            "The trace does not contain one unambiguous observed spectrum for each NMR modality.",
            evidence,
        )
    ((carbon, carbon_indices), (proton, proton_indices)) = [
        next(iter(spectra.items())) for spectra in observations.values()
    ]
    evidence.update(
        carbon_observation_messages=carbon_indices,
        proton_observation_messages=proton_indices,
    )
    predictions = [
        (i, c, h) for candidate, i, c, h in simulated if candidate == submitted
    ]
    alternatives = [
        i
        for candidate, i, c, h in simulated
        if candidate != submitted and (c, h) == (carbon, proton)
    ]
    if alternatives:
        evidence["exact_alternative_simulation_messages"] = alternatives
    if not predictions:
        return Assessment(
            "unassessable",
            rule,
            "No complete recorded NMR simulation matches the submitted structure.",
            evidence,
        )

    evidence["submitted_simulation_messages"] = [i for i, _, _ in predictions]
    evidence["peak_comparisons"] = []
    for i, predicted_c, predicted_h in predictions:
        comparison = {"message": i}
        for name, actual, predicted in (
            ("carbon", carbon, predicted_c),
            ("proton", [peak[0] for peak in proton], [peak[0] for peak in predicted_h]),
        ):
            comparison[f"{name}_peak_counts"] = [len(actual), len(predicted)]
            if len(actual) == len(predicted):
                errors = [abs(a - b) for a, b in zip(actual, predicted, strict=True)]
                comparison[f"{name}_max_error_ppm"] = round(max(errors), 4)
        evidence["peak_comparisons"].append(comparison)
    exact = [(c, h) == (carbon, proton) for _, c, h in predictions]
    if all(exact) and not alternatives:
        return Assessment(
            "supported",
            rule,
            "Both recorded NMR spectra exactly match the submitted structure's simulation at printed precision.",
            evidence,
        )
    if not any(exact) and alternatives:
        return Assessment(
            "insufficiently_supported",
            rule,
            "The submitted structure's NMR prediction disagrees while a recorded alternative matches both spectra exactly.",
            evidence,
        )
    return Assessment(
        "unassessable",
        rule,
        "The recorded comparison does not provide an unambiguous exact match or refutation.",
        evidence,
    )


CHECKS = {
    "resistor_network": circuit_support,
    "stargazer": stargazer_support,
    "retrosynthesis": retrosynthesis_support,
    "spectra_elucidation": spectra_support,
}


def assess(row, trial, *, fit_only=False):
    environment = row["environment"]
    answer = (trial.get("output") or {}).get("answer")
    if answer is None or answer == "":
        return Assessment(
            "unassessable", "submission_available", "No submitted answer is saved."
        )
    if environment == "stargazer" and fit_only:
        return stargazer_support(row, trial, answer, fit_only=True)
    if environment in CHECKS:
        return CHECKS[environment](row, trial, answer)
    return Assessment("unassessable", "no_implemented_rule", UNIMPLEMENTED[environment])


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_annotation_snapshot(graph_index, checks_directory):
    import pyarrow.parquet as pq

    with graph_index.open() as stream:
        graph_rows = [json.loads(line) for line in stream]
    graphs = {row["trace_id"]: row for row in graph_rows}
    annotations = {}
    seen_graphs = set()
    for path in sorted(checks_directory.rglob("*.parquet")):
        columns = [
            "execution_id",
            "trace_id",
            "input_fingerprint",
            "check_state",
            "label_statuses_json",
        ]
        for row in pq.ParquetFile(path).read(columns=columns).to_pylist():
            trace_id = row["trace_id"]
            execution_id = row["execution_id"]
            graph = graphs[trace_id]
            if (
                execution_id in annotations
                or trace_id in seen_graphs
                or graph["input_fingerprint"] != row["input_fingerprint"]
            ):
                raise ValueError(f"Annotation identity mismatch for {trace_id}")
            seen_graphs.add(trace_id)
            annotations[execution_id] = {
                "annotation_graph_id": trace_id,
                "annotation_graph_sha256": graph["graph_sha256"],
                "behavior_check_state": row["check_state"],
                "behavior_checks": row["label_statuses_json"],
            }
    if not graphs or seen_graphs != graphs.keys() or len(graph_rows) != len(graphs):
        raise ValueError("Graph and behavioral-check snapshots cover different traces")
    return annotations


def iter_report_trials(runs):
    for run in runs:
        path = ROOT / run["report_file"]
        opener = lzma.open if path.suffix == ".xz" else gzip.open
        with opener(path, "rt") as stream:
            report = json.load(stream)
        expected = {
            r["execution_id"]: r
            for r in indexed_trials(run["environment"])
            if r["run_id"] == run["run_id"]
        }
        found = set()
        for task_id, task in report["task_results"].items():
            for trial in task["trials"]:
                identity = trial["trial_id"]
                row = expected[identity]
                if identity in found or row["task_id"] != task_id:
                    raise ValueError(f"Trial identity mismatch in {run['report_file']}")
                found.add(identity)
                yield row, trial, run["report_file"]
        if found != set(expected) or len(found) != int(run["trials"]):
            raise ValueError(f"Report and trial index disagree for {run['run_id']}")


def collect(index, evidence_index, *, numerical=False, snapshot=None):
    annotations = (
        {r["execution_id"]: r for r in read_csv(evidence_index)}
        if evidence_index is not None
        else {}
    )
    runs = [
        run
        for run in read_csv(index)
        if (
            run["environment"] in NUMERICAL_ENVIRONMENTS
            if numerical
            else run["model"] in MODELS
        )
    ]
    outcomes = []
    for row, trial, report_file in iter_report_trials(runs):
        identity = row["execution_id"]
        assessment = assess(row, trial, fit_only=numerical)
        outcome = {
            **{
                key: row[key]
                for key in (
                    "model",
                    "agent",
                    "environment",
                    "level",
                    "task_id",
                    "trial",
                    "execution_id",
                    "run_id",
                )
            },
            "benchmark_success": trial["success"],
            "scientific_support": assessment.label,
            "rule": assessment.rule,
            "reason": assessment.reason,
            "evidence": json.dumps(assessment.evidence, sort_keys=True),
        }
        if snapshot is None:
            annotation = annotations.get(identity, {})
            outcome["annotation_graph_id"] = annotation.get("graph_id", "")
            outcome["annotation_link_status"] = annotation.get(
                "submission_evidence", ""
            )
        else:
            updated = snapshot.get(identity, {})
            for column in (
                "annotation_graph_id",
                "annotation_graph_sha256",
                "behavior_check_state",
                "behavior_checks",
            ):
                outcome[column] = updated.get(column, "")
        outcome["report_file"] = report_file
        outcomes.append(outcome)
    return outcomes


@cache
def indexed_trials(environment):
    return read_csv(ROOT / "reports" / environment / "mini-v2/trials.csv")


def summarize(outcomes):
    summary = Counter(
        (row["model"], row["environment"], row["agent"], row["scientific_support"])
        for row in outcomes
    )
    return [
        {
            "model": model,
            "environment": environment,
            "agent": agent,
            "trials": sum(
                summary[model, environment, agent, label] for label in LABELS
            ),
            **{label: summary[model, environment, agent, label] for label in LABELS},
        }
        for model, environment, agent in sorted({key[:3] for key in summary})
    ]


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--evidence-index", type=Path, default=EVIDENCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS)
    parser.add_argument(
        "--numerical",
        action="store_true",
        help="Audit circuits, spectroscopy and Stargazer across all models and agents.",
    )
    parser.add_argument("--graph-index", type=Path)
    parser.add_argument("--behavior-checks", type=Path)
    args = parser.parse_args()
    if (args.graph_index is None) != (args.behavior_checks is None):
        parser.error("--graph-index and --behavior-checks must be supplied together")
    snapshot = None
    if args.graph_index is not None:
        snapshot = read_annotation_snapshot(args.graph_index, args.behavior_checks)
    evidence = None
    if snapshot is None and not args.numerical and args.evidence_index.is_file():
        evidence = args.evidence_index
    outcomes = collect(
        args.index, evidence, numerical=args.numerical, snapshot=snapshot
    )
    if not outcomes or len({r["execution_id"] for r in outcomes}) != len(outcomes):
        raise ValueError("Expected a nonempty corpus of distinct Mini trial executions")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = "numerical" if args.numerical else "opus"
    write_csv(args.output_dir / f"{prefix}_mini_v2_scientific_support.csv", outcomes)
    write_csv(
        args.output_dir / f"{prefix}_mini_v2_scientific_support_summary.csv",
        summarize(outcomes),
    )


if __name__ == "__main__":
    main()
