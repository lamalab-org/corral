"""Sample a blind annotation study from the published AFM Mini v2 graphs."""

import argparse
import gzip
import json
import lzma
import random
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest, sha256
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from corral.epistemic_analysis.context import (  # noqa: E402
    is_submission_call,
    is_tool_result,
    task_message_indices,
)
from corral.epistemic_analysis.decision_applicability import (  # noqa: E402
    SAVED_FIELDS,
    ValidationPolicy,
    extract_facts,
)
from corral.epistemic_analysis.epistemic_prompts import (  # noqa: E402
    RELATION_DESCRIPTIONS,
)
from corral.epistemic_analysis.graph import is_runtime_notice  # noqa: E402
from corral.epistemic_analysis.ontology import (  # noqa: E402
    ALLOWED_EDGE_TYPE_COMBOS,
    EDGE_RELATIONS,
    NODE_CRITERIA,
    NODE_TYPES,
    relation_allowed,
)
from corral.epistemic_analysis.sources.inputs import CheckInput  # noqa: E402

STUDY_ID = "afm-mini-v2-20261209"
SEED = 20261209
PREFERRED_QUOTAS = {"codex": 3, "claude-code": 3, "openhands": 3, "react": 1}
CODING_SCAFFOLDS = ("codex", "claude-code", "openhands")
LABELS = {
    "H": "Hypothesis",
    "T": "Test",
    "E": "Evidence",
    "J": "Judgment",
    "C": "Commitment",
    "N": "Neutral",
    "F": "Final answer",
}


class Ineligible(ValueError):
    pass


def require(test, reason):
    if not test:
        raise Ineligible(reason)


def digest(data):
    return sha256(data).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


@lru_cache(maxsize=36)
def load_report(path):
    compressed = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(compressed)
    elif path.suffix == ".xz":
        raw = lzma.decompress(compressed)
    else:
        raw = compressed
    provenance = json.loads((path.parent / "provenance.json").read_bytes())
    return json.loads(raw), provenance, digest(raw)


def source_span(span, messages):
    msg, quote = span.get("msg_idx"), span.get("quote")
    if (
        type(msg) is not int
        or msg not in messages
        or not isinstance(quote, str)
        or not quote
    ):
        raise Ineligible("uncitable_automatic_span")
    content = messages[msg]["content"]
    start, end = span.get("start"), span.get("end")
    if type(start) is int and type(end) is int and 0 <= start < end <= len(content):
        require(content[start:end] == quote, "automatic_span_mismatch")
    else:
        start = content.find(quote)
        require(
            start >= 0 and content.find(quote, start + 1) == -1,
            "ambiguous_automatic_span",
        )
        end = start + len(quote)
    return {"msg_idx": msg, "start": start, "end": end, "quote": quote}


def tool_error(result):
    output = result.split(SAVED_FIELDS, 1)[0].strip()
    if re.match(
        r"^(?:❌\s*)?(?:Traceback \(|Error:|Execution error:|Tool execution failed|Script failed(?:\s|:)|Timed out)",
        output,
        re.I,
    ):
        return True
    try:
        value = json.loads(output)
    except ValueError:
        return False
    if not isinstance(value, dict):
        return False
    return bool(
        value.get("error")
        or value.get("timed_out")
        or (isinstance(value.get("exit_code"), int) and value["exit_code"] != 0)
    )


def eligible(row):
    require(
        row["environment"] == "afm" and row["agent"] in PREFERRED_QUOTAS, "scaffold"
    )
    origin = json.loads(row["origin_json"])
    relative = origin["report_file"].removeprefix("source/main/")
    require(relative.startswith("reports/afm/mini-v2/"), "non_mini_v2_collection")
    report, provenance, report_hash = load_report(ROOT / relative)
    require(
        provenance["original_task_subset"] == {"name": "corral-mini", "version": 2},
        "reused_v1",
    )
    require(
        report_hash
        == origin["source_report_sha256"]
        == provenance["source_report_sha256"],
        "report_hash",
    )
    trial = report["task_results"][origin["task_id"]]["trials"][origin["trial"]]
    require(
        trial["trial_id"] == row["execution_id"] == origin["execution_id"],
        "trial_identity",
    )
    require(
        not any(
            trial.get(k)
            for k in (
                "error_message",
                "evaluation_error",
                "surrendered",
            )
        ),
        "trial_execution_or_evaluation_error",
    )
    require(digest(row["graph_json"].encode()) == row["graph_sha256"], "graph_hash")
    require(digest(row["trace_json"].encode()) == row["input_sha256"], "trace_hash")
    graph = json.loads(row["graph_json"])
    captured = json.loads(row["trace_json"])["trace"]
    require(
        graph["messages"] == captured["messages"]
        and graph["message_sources"] == captured["message_sources"],
        "trace_alignment",
    )
    qc = graph["qc"]
    require(graph["completion_status"] == "complete", "capture_completion")
    require(
        not qc["review_issues"]
        and not qc["context_coverage"]["reduced_context"]
        and not qc.get("native_window_reductions"),
        "graph_or_context_issues",
    )
    messages = graph["messages"]
    sources = graph["message_sources"]
    end = graph["provenance"]["graph_scope"]["message_count"]
    require(
        0 < end <= len(messages)
        and is_submission_call(messages[end - 1], sources[end - 1]),
        "submission_cutoff",
    )
    recorded = {
        idx: msg
        for idx, (msg, source) in enumerate(
            zip(messages[:end], sources[:end], strict=True)
        )
        if not str(source.get("origin", "")).startswith("reconstructed")
    }
    task_indices = task_message_indices(messages)
    archived_users = {
        msg.get("content")
        for msg in trial["messages"]
        if msg["role"] == "user" and isinstance(msg.get("content"), str)
    }
    require(
        any(
            msg["role"] == "user"
            and idx in task_indices
            and msg["content"].split(SAVED_FIELDS, 1)[0] in archived_users
            for idx, msg in recorded.items()
        ),
        "no_original_task_message",
    )
    events = extract_facts(CheckInput.from_document(graph), ValidationPolicy())[
        "events"
    ]
    events = [event for event in events if event["call_index"] in recorded]
    observations = {
        idx for idx, msg in recorded.items() if is_tool_result(msg, sources[idx])
    }
    require(
        any(
            event["call_index"] == end - 1 and event.get("accepted") for event in events
        ),
        "acceptance_pair",
    )
    require(
        all("result_index" in event for event in events)
        and observations <= {event["result_index"] for event in events},
        "unpaired_tool_io",
    )
    require(
        not any(tool_error(event["output"]) for event in events), "tool_execution_error"
    )
    require(
        not any(is_runtime_notice(msg["content"]) for msg in recorded.values()),
        "runtime_notice",
    )
    # Keep offsets and support in the original message coordinate system.
    nodes, edges = [], []
    for node in graph["nodes"]:
        if node["time"] not in recorded:
            continue
        support = [
            source_span(span, recorded)
            for span in node["support"]
            if span["msg_idx"] in recorded
        ]
        require(bool(support), "missing_recorded_node_support")
        nodes.append(
            {k: node[k] for k in ("node_id", "type", "time")}
            | {"support": support}
            | {
                k: node[k]
                for k in ("evidence_origin", "shared_support_id")
                if k in node
            }
        )
    by_id = {node["node_id"]: node for node in nodes}
    require(
        len(nodes) == len(by_id) and any(n["type"] == "F" for n in nodes),
        "automatic_node_integrity",
    )
    for edge in graph["edges"]:
        src, dst, rel = edge["src"], edge["dst"], edge["relation"]
        if src in by_id and dst in by_id:
            support = [
                source_span(span, recorded)
                for span in edge["support"]
                if span["msg_idx"] in recorded
            ]
            if support:
                require(
                    src != dst and relation_allowed(rel, by_id[src], by_id[dst]),
                    "automatic_edge_integrity",
                )
                edges.append(
                    {"src": src, "dst": dst, "relation": rel, "support": support}
                )
    calls = {event["call_index"] for event in events}
    paired_calls = {event["result_index"]: event["call_index"] for event in events}
    shown = []
    for idx, msg in recorded.items():
        kind = []
        evidence_origin = None
        if idx in observations or idx in task_indices:
            kind.append("E")
            evidence_origin = (
                "tool_observation" if idx in observations else "task_given"
            )
        elif msg["role"] == "assistant":
            kind.extend(("H", "T", "J", "C"))
            if idx == end - 1:
                kind.append("F")
            elif idx in calls:
                kind.append("N")
        shown.append(
            {
                **msg,
                "msg_idx": idx,
                "allowed_types": kind,
                "evidence_origin": evidence_origin,
                "tool_name": sources[idx].get("name") if idx in observations else None,
                "call_message": paired_calls.get(idx),
            }
        )
    return {
        "trace_id": row["trace_id"],
        "agent": row["agent"],
        "model": row["model"],
        "level": row["level"],
        "task_id": origin["task_id"],
        "execution_id": row["execution_id"],
        "report": relative,
        "source_report_sha256": report_hash,
        "graph_sha256": row["graph_sha256"],
        "graph_annotation_status": row["graph_annotation_status"],
        "startup_reconstruction_flag": row["requires_review"],
        "source_messages": len(recorded),
        "accepted_submission_message": end - 1,
        "excluded_startup_messages": end - len(recorded),
        "benchmark_score": trial["score"],
        "benchmark_passed": trial["success"],
        "nodes": nodes,
        "edges": edges,
        "messages": shown,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release",
        type=Path,
        required=True,
        help="Local copy of the published Corral graph release",
    )
    parser.add_argument(
        "--revision",
        required=True,
        help="Verified Hugging Face revision of that release",
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / ".corral/afm-human-review-20261209"
    )
    args = parser.parse_args()
    require(
        not (args.out / "human-annotations.json").exists(),
        "Existing human annotations. Use another output directory.",
    )
    manifest = json.loads((args.release / "manifest.json").read_bytes())
    buckets = defaultdict(list)
    rejected = Counter()
    for artifact in manifest["files"]:
        if not artifact["path"].startswith("parquet/afm/"):
            continue
        path = args.release / artifact["path"]
        with path.open("rb") as stream:
            require(
                file_digest(stream, "sha256").hexdigest() == artifact["sha256"],
                "shard_hash",
            )
        columns = [
            "trace_id",
            "environment",
            "agent",
            "model",
            "level",
            "execution_id",
            "graph_json",
            "trace_json",
            "graph_sha256",
            "input_sha256",
            "origin_json",
            "graph_annotation_status",
            "requires_review",
        ]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=columns):
            for row in batch.to_pylist():
                try:
                    candidate = eligible(row)
                except Ineligible as exc:
                    rejected[str(exc)] += 1
                else:
                    buckets[row["agent"]].append(candidate)
    rng = random.Random(SEED)
    sample = []
    quotas = {
        agent: min(count, len(buckets[agent]))
        for agent, count in PREFERRED_QUOTAS.items()
    }
    for agent in CODING_SCAFFOLDS * 10:
        if sum(quotas.values()) == 10:
            break
        if quotas[agent] < len(buckets[agent]):
            quotas[agent] += 1
    require(sum(quotas.values()) == 10, "Fewer than ten eligible traces")
    for agent, count in quotas.items():
        candidates = sorted(buckets[agent], key=lambda row: row["trace_id"])
        groups = defaultdict(list)
        for row in candidates:
            groups[row["model"]].append(row)
        models = sorted(groups)
        rng.shuffle(models)
        require(
            len(candidates) >= count, f"Only {len(candidates)} eligible {agent} traces"
        )
        for i in range(count):
            if i < len(models):
                picked = rng.choice(groups[models[i]])
            else:
                picked = rng.choice(candidates)
            candidates.remove(picked)
            sample.append(picked)
    rng.shuffle(sample)
    source = {
        "dataset": "MrtinoRG/corral-annotations",
        "revision": args.revision,
        "configuration": "afm",
        "graph_release": "corral-mini/20261208-reannotated",
        "scope": "Recorded task dialogue through the first accepted submission, with original message offsets.",
    }
    catalog = {
        "id": STUDY_ID,
        "title": "AFM human annotation",
        "scope": "Recorded task dialogue through submission. Original SDK startup instructions are unavailable.",
        "traces": [],
        "node_types": {
            kind: {"label": LABELS[kind], "definition": NODE_CRITERIA[kind]}
            for kind in NODE_TYPES
        },
        "relations": {
            kind: RELATION_DESCRIPTIONS.get(
                kind, "The hypothesis is the claim the agent submits."
            )
            for kind in EDGE_RELATIONS
        },
        "allowed_relations": sorted(ALLOWED_EDGE_TYPE_COMBOS),
    }
    reference, metadata = {}, []
    for i, trace in enumerate(sample, 1):
        identity, title = f"afm-{i:02}", f"AFM {i:02}"
        catalog["traces"].append(
            {"id": identity, "title": title, "messages": trace["source_messages"]}
        )
        write(
            args.out / "traces" / f"{identity}.json",
            {"id": identity, "messages": trace["messages"]},
        )
        reference[identity] = {
            k: trace[k] for k in ("trace_id", "graph_sha256", "nodes", "edges")
        }
        metadata.append(
            {
                "id": identity,
                **{
                    k: v
                    for k, v in trace.items()
                    if k not in {"messages", "nodes", "edges"}
                },
            }
        )
    write(args.out / "study.json", catalog)
    write(
        args.out / "automatic-reference.json",
        {"study_id": STUDY_ID, "source": source, "traces": reference},
    )
    write(
        args.out / "sample-manifest.json",
        {
            "seed": SEED,
            "source": source,
            "sampling": "Stratified by scaffold and sampled across available model variants.",
            "scaffold_counts": quotas,
            "eligibility": "Original Mini v2 reports, a recorded task prompt, accepted submission, paired tool calls, and no detected execution or coverage issues. Benchmark outcome is unrestricted.",
            "eligible_by_scaffold": {k: len(v) for k, v in buckets.items()},
            "excluded": dict(rejected),
            "sample": metadata,
        },
    )
    print(  # noqa: T201
        json.dumps(
            {
                "eligible": {k: len(v) for k, v in buckets.items()},
                "excluded": rejected,
                "selected": [
                    (row["id"], row["agent"], row["model"], row["source_messages"])
                    for row in metadata
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
