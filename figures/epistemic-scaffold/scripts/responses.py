"""Align visible reviewer messages with actions in the reviewed Epistemic traces."""

import gzip
import re
import subprocess
from collections import defaultdict

import orjson
import sources as s
from metrics import EXCLUDED_EVIDENCE

ROOT = s.HERE.parents[1]
COLUMNS = [
    "trace_id",
    "model",
    "environment",
    "task_id",
    "level",
    "trial",
    "source_trial_id",
    "report_path",
    "report_sha256",
    "filter_audit_json",
    "graph_scope_json",
    "nodes_json",
    "edges_json",
]


def read_report(path, sha, *, uncompressed_sha=None):
    """Use the exact original bytes, including local Git LFS objects for large reports."""
    raw = subprocess.check_output(["git", "show", f"{s.TRIALS}:{path}"], cwd=ROOT)
    if raw.startswith(b"version https://git-lfs.github.com/spec/"):
        if f"oid sha256:{sha}".encode() not in raw:
            raise ValueError(f"Unexpected LFS pointer for {path}")
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"], cwd=ROOT, text=True
        )
        raw = (
            ROOT / common.strip() / "lfs/objects" / sha[:2] / sha[2:4] / sha
        ).read_bytes()
    if s.digest(raw) != sha:
        raise ValueError(f"Wrong trial report for {path}")
    content = gzip.decompress(raw)
    if uncompressed_sha and s.digest(content) != uncompressed_sha:
        raise ValueError(f"Run index disagrees with uncompressed report for {path}")
    return orjson.loads(content)["task_results"]


def test_results(row, positions):
    """Pair a dispatched test with its receipt and first later evidence-based judgement."""
    nodes = {n["node_id"]: n for n in orjson.loads(row["nodes_json"])}
    results = []
    used = defaultdict(list)
    for edge in orjson.loads(row["edges_json"]):
        if edge.get("support_role") == "context_only":
            continue
        a, b = nodes[edge["src"]], nodes[edge["dst"]]
        if a["time"] >= b["time"]:
            continue
        match a["type"], edge["relation"], b["type"]:
            case "T", "observes", "E":
                if (
                    a.get("test_execution") == "dispatched"
                    and a.get("result_time") == b["time"]
                    and a.get("postprocessing") != "test_over_neutral"
                    and not b.get("neutral_tool_call_id")
                    and b.get("evidence_role") not in EXCLUDED_EVIDENCE
                ):
                    results.append((positions[a["time"]], edge["dst"]))
            case "E", "informs", "J":
                used[edge["src"]].append(positions[b["time"]])
    return [(t, min(used[e], default=None)) for t, e in results]


def answer(message):
    proposal = message["metadata"]["submission_proposal"]
    value = orjson.loads(proposal["function"]["arguments"])["answer"].strip()
    try:
        # Ignore formatting and key order in structured answers.
        return orjson.loads(value)
    except orjson.JSONDecodeError:
        return value


def events(row, trial):
    messages = trial["messages"]
    audit = orjson.loads(row["filter_audit_json"])
    scope = orjson.loads(row["graph_scope_json"])
    # The filtered graph starts with the system prompt and task, absent in the raw log.
    positions = [None, None, *audit["retained_original_indices"]][
        : scope["message_count"]
    ]
    if (
        audit["original_messages"] != len(messages)
        or len(positions) != scope["message_count"]
    ):
        raise ValueError(f"Mismatched messages for {row['trace_id']}")
    tests = test_results(row, positions)
    excluded = {
        item["index"]
        for item in audit["excluded"]
        if item["name"] == "epistemic_report"
    }
    retained = set(audit["retained_original_indices"])
    annotated = {positions[n["time"]] for n in orjson.loads(row["nodes_json"])}
    rounds, proposals, reviews, holds = [], [], [], []
    turn = 0
    for i, m in enumerate(messages):
        meta = m.get("metadata") or {}
        if m["role"] == "assistant":
            # Mirror _completed_actor_rounds for older split tool batches.
            starts = meta.get("epistemic_round_start")
            if starts is None:
                starts = not turn or bool(m.get("content")) or not m.get("tool_calls")
            turn += int(starts)
        rounds.append(turn)
        if m.get("name") == "submission_proposal":
            proposals.append(i)
        if m.get("name") == "epistemic_submission_review":
            holds.append(i - 1)
        if m.get("name") == "epistemic_report" and meta["agent_visible"]:
            reviews.append(i)
    if not set(holds) <= set(reviews) or not {i - 1 for i in holds} <= set(proposals):
        raise ValueError(f"Unpaired held submission in {row['trace_id']}")
    cutoff = proposals[0] if proposals else len(messages)
    for i in reviews:
        # Some GPT spectroscopy reruns retained visible reports as user messages.
        # They must not be interpreted as actions or evidence in the reviewed graph.
        if (i in retained) == (i in excluded) or i in annotated:
            raise ValueError(
                f"Unexpected feedback alignment in {row['trace_id']} at {i}"
            )
        hold = i in holds
        phase = "held" if hold else "retry"
        if i < cutoff:
            phase = "early" if 2 * rounds[i] <= rounds[cutoff - 1] else "late"
        following = next((p for p in proposals if p > i), None)
        stop = following if following is not None else len(messages)
        # Stop at the next proposal. Its justification can interpret a test, but
        # a later submission review must not count towards this response.
        subsequent = [(t, j) for t, j in tests if i < t < stop]
        flags = re.findall(r"^([a-z_]+):", messages[i]["content"], re.MULTILINE)
        yield {
            "trace_id": row["trace_id"],
            "environment": row["environment"],
            "model": row["model"],
            "level": row["level"],
            "task_id": row["task_id"],
            "trial": row["trial"],
            "message": i,
            "retained_in_transcript": i in retained,
            "flags": "|".join(dict.fromkeys(flags)),
            "phase": phase,
            "turn": rounds[i],
            "preproposal_turns": rounds[cutoff - 1],
            "turns_left": rounds[min(stop, len(messages) - 1)] - rounds[i],
            "next_test": min(
                (rounds[t] - rounds[i] for t, _ in subsequent), default=None
            ),
            "interpreted": min(
                (
                    rounds[j] - rounds[i]
                    for _, j in subsequent
                    if j is not None and j <= stop
                ),
                default=None,
            ),
            "revised": answer(messages[i - 1]) != answer(messages[following])
            if hold and following is not None
            else None,
            "resubmitted": following is not None,
            "held_again": following is not None and following + 1 in holds,
            "success": bool(trial["success"]),
        }


def responses():
    by_report = defaultdict(list)
    info = s.manifest(s.EPI)
    for row in s.table(s.EPI, info["configs"]["default"], COLUMNS):
        by_report[row["report_path"], row["report_sha256"]].append(row)
    for (path, sha), rows in sorted(by_report.items()):
        tasks = read_report(path, sha)
        for row in rows:
            trial = tasks[row["task_id"]]["trials"][row["trial"]]
            if trial["trial_id"] != row["source_trial_id"]:
                raise ValueError(f"Unmatched trial in {path}")
            yield from events(row, trial)
        del tasks


def first_reports(events):
    """Pair within trials, including just one observation per half and one per first hold."""
    first = {phase: {} for phase in ("early", "late", "held")}
    for r in events:
        if r["phase"] in first:
            first[r["phase"]].setdefault(r["trace_id"], r)
    paired = [
        (a, first["late"][tid])
        for tid, a in first["early"].items()
        if tid in first["late"]
    ]
    return paired, list(first["held"].values())


def full_windows(pair):
    """Two complete, non-overlapping response windows before the first proposal."""
    early, late = pair
    return (
        late["turn"] - early["turn"] >= 3
        and late["preproposal_turns"] - late["turn"] >= 3
    )


def outcome(event):
    if event["interpreted"] is not None and event["interpreted"] <= 3:
        return "interpreted"
    if event["next_test"] is not None and event["next_test"] <= 3:
        return "test_only"
    return "no_test"
