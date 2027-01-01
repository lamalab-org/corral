"""One execution roster for scaffold outcomes, reviewed indicators and graph measures."""

import sys
from collections import defaultdict
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
DATA_DIR = HERE / "data"
REFERENCE = HERE.parent / "epistemic-annotation/five-panel-source-data"
sys.path.append(str(REFERENCE))
from aggregate import MODELS as ALL_MODELS  # noqa: E402
from aggregate import release  # noqa: E402
from environment_names import ENVIRONMENTS  # noqa: E402

MODELS = {
    key: f"{family}{'-' if family == 'GPT' else ' '}{version}"
    for family, version, key, _ in ALL_MODELS
    if family in {"Claude Opus", "GPT"}
}
NATIVE = {key: agent for _, _, key, agent in ALL_MODELS if key in MODELS}
AGENTS = ("react", "native", "epistemic")
OPUS_55 = "claude-opus-5-5"
ERRORS = (
    "insufficient_validation",
    "known_invalid_submission",
    "validation_submission_mismatch",
)


def arm(row):
    return "native" if row["agent"] == NATIVE.get(row["model"]) else row["agent"]


def trial_index(env):
    for rows in (release.mini_trials(), release.epistemic_trials()):
        for row in rows:
            if row["environment"] == env:
                yield row


@cache
def reviewed_refusals():
    """Verify the reviewed Circuit Inference trial without changing the provider flags."""
    import orjson

    (trial,) = [
        r
        for r in release.mini_trials()
        if r["environment"] == "resistor_network"
        and str(r["level"]) == "2"
        and r["model"] == OPUS_55
        and r["agent"] == "react"
        and r["task_id"] == "task_0"
        and r["trial"] == 4
    ]
    eid = trial["source_trial_id"]
    (trace,) = [
        r
        for r in release.report_rows(
            "traces", "execution_id", "messages_json", part="mini-resistor_network"
        )
        if r["execution_id"] == eid
    ]
    empty = sum(
        m["role"] == "assistant"
        and not (m.get("content") or "").strip()
        and not m.get("tool_calls")
        for m in orjson.loads(trace["messages_json"])
    )
    if empty != 44 or trial["success"] or "interaction budget" not in trial["error"]:
        raise ValueError(f"Check the reviewed Circuit Inference refusal for {eid}")
    return {
        eid: {
            "model": trial["model"],
            "environment": trial["environment"],
            "level": trial["level"],
            "task_id": trial["task_id"],
            "status": "refusal",
            "trial_index": trial["trial"],
            "empty_replies": empty,
            "excluded": False,
        }
    }


def refused(row):
    """Count each trial once in S5, Table S7 and the Figure 5c exclusion rule."""
    return (
        row["provider_refusal"]
        or row["content_filter"]
        or row["source_trial_id"] in reviewed_refusals()
    )


@cache
def task_scores():
    trials = defaultdict(lambda: defaultdict(list))
    for env in ENVIRONMENTS:
        for r in trial_index(env):
            model, agent = r["model"], arm(r)
            if model in MODELS and agent in AGENTS:
                trials[model, env, r["level"], r["task_id"]][agent].append(r)
    result = []
    for key, groups in sorted(trials.items()):
        row = dict(zip(("model", "environment", "level", "task_id"), key, strict=True))
        for agent in AGENTS:
            runs = groups[agent]
            if sorted(r["trial"] for r in runs) != list(range(5)):
                raise ValueError(f"Expected repeats 0 through 4 for {key}, {agent}")
            row[agent + "_passes"] = sum(r["success"] for r in runs)
            row[agent + "_refusals"] = sum(refused(r) for r in runs)
        result.append(row)
    return result


@cache
def graph_measures():
    """Reduce graphs one shard at a time. Never link nodes across scientist workers."""
    import orjson
    from metrics import hypothesis_counts

    results = {}
    for name in (release.MINI, release.EPI):
        for row in release.table(name, "graphs_json"):
            if not row.get("annotation_available", True):
                continue
            if row["model"] not in MODELS:
                continue
            counts = [
                hypothesis_counts(g["nodes"], g["edges"])
                for g in orjson.loads(row["graphs_json"])
            ]
            total = sum(x[0] for x in counts)
            used = sum(x[1] for x in counts)
            depth = max(x[2] for x in counts)
            results[row["trace_id"]] = (total, used, depth)
    return results


def matched_traces():
    """All available annotations in the three arms tested on each of the six models."""
    for rows in (release.mini_trials(), release.epistemic_trials()):
        for row in rows:
            if (
                row["model"] in MODELS
                and arm(row) in AGENTS
                and row.get("annotation_available", True)
            ):
                yield row, graph_measures()[row["trace_id"]]
