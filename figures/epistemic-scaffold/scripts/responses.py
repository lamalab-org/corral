"""Align visible reviewer messages with actions in the reviewed Epistemic traces."""

from collections import defaultdict

import orjson
import sources as s

# isort: split
from graph_rules import checked_graph
from metrics import observed_test


def test_results(graph, positions):
    """Pair a dispatched test with its receipt and first later evidence-based judgement."""
    nodes, edges = checked_graph(graph["nodes"], graph["edges"], reasoning=True)
    results = []
    used = defaultdict(list)
    for edge in edges:
        if edge.get("support_role") == "context_only":
            continue
        a, b = nodes[edge["src"]], nodes[edge["dst"]]
        if a["time"] >= b["time"]:
            continue
        match a["type"], edge["relation"], b["type"]:
            case "T", "observes", "E":
                if observed_test(a, b):
                    results.append((positions[a["time"]], edge["dst"]))
            case "E", "informs", "J":
                used[edge["src"]].append(positions[b["time"]])
    return [(t, min(used[e], default=None)) for t, e in results]


def events(row, trial):
    from bisect import bisect_right

    (graph,) = orjson.loads(row["graphs_json"])
    meta = orjson.loads(row["review_metadata_json"])
    removed = meta["removed_feedback_messages"]
    reviews = {int(i): flags for i, flags in trial["reviews"].items()}
    hidden = set(trial["feedback"])
    if len(hidden) != removed:
        hidden -= reviews.keys()
        hidden.difference_update(i + 1 for i in trial["holds"])
    if len(hidden) != removed:
        raise ValueError(
            f"Unmatched feedback count for {row['trace_id']}: expected {removed}, found {len(hidden)}"
        )
    length = trial["messages"]
    retained = set(range(length)) - hidden
    count = graph["scope"]["message_count"]
    positions = [None, None, *sorted(retained)][:count]
    if len(positions) != count:
        raise ValueError(f"Incomplete message mapping for {row['trace_id']}")
    tests = test_results(graph, positions)
    annotated = {positions[n["time"]] for n in graph["nodes"]}
    rounds = [bisect_right(trial["starts"], i) for i in range(length)]
    proposals, holds = trial["proposals"], trial["holds"]
    if not set(holds) <= set(reviews) or not {i - 1 for i in holds} <= set(proposals):
        raise ValueError(f"Unpaired held submission in {row['trace_id']}")
    cutoff = proposals[0] if proposals else length
    for i, flags in reviews.items():
        # Some GPT spectroscopy reruns retained visible reports as user messages.
        # They must not be interpreted as actions or evidence in the reviewed graph.
        if i in annotated:
            raise ValueError(
                f"Unexpected feedback alignment in {row['trace_id']} at {i}"
            )
        hold = i in holds
        phase = "held" if hold else "retry"
        if i < cutoff:
            phase = "early" if 2 * rounds[i] <= rounds[cutoff - 1] else "late"
        following = next((p for p in proposals if p > i), None)
        stop = following if following is not None else length
        # Stop at the next proposal. Its justification can interpret a test, but
        # a later submission review must not count towards this response.
        subsequent = [(t, j) for t, j in tests if i < t < stop]
        yield {
            "trace_id": row["trace_id"],
            "environment": row["environment"],
            "model": row["model"],
            "level": row["level"],
            "task_id": row["task_id"],
            "trial": row["trial"],
            "message": i,
            "retained_in_transcript": i in retained,
            "flags": flags,
            "phase": phase,
            "turn": rounds[i],
            "preproposal_turns": rounds[cutoff - 1],
            "turns_left": rounds[min(stop, length - 1)] - rounds[i],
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
            "revised": trial["changed"][proposals.index(i - 1)]
            if hold and following is not None
            else None,
            "resubmitted": following is not None,
            "held_again": following is not None and following + 1 in holds,
            "success": row["success"],
        }


def responses():
    from report_timing import read

    timing = read()
    for row in s.release.table(s.release.EPI, "graphs_json", "review_metadata_json"):
        if row["annotation_available"]:
            yield from events(row, timing[row["source_trial_id"]])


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
