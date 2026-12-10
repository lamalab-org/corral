"""Select the nodes and edges eligible for structural motif scoring."""

import re
from collections import defaultdict

from .decision_applicability import ValidationPolicy, extract_facts
from .graph import build_index
from .sources.inputs import CheckInput

NON_REASONING_EVIDENCE_ROLES = {
    "operational_feedback",
    "operational_or_incidental",
    "incidental",
    "duplicate_receipt",
}


def matches_call(node, event):
    """Recognize a dispatch by the tool name in its recorded support."""
    if node["time"] != event["call_index"]:
        return False
    name = re.escape(event["name"])
    text = " ".join(span.get("quote", "") for span in node.get("support", []))
    return bool(
        re.search(r"<action>\s*" + name + r"\s*</action>", text)
        or re.search(r'"(?:name|tool_name)"\s*:\s*"' + name + r'"', text)
        or re.search(r"<\|tool_call_begin\|>(?:functions\.)?" + name + r"[:<]", text)
    )


def _neutral_dispatch(node, events):
    if len(events) == 1:
        return events[0]
    quote = " ".join(span.get("quote", "") for span in node.get("support", []))
    by_id = [event for event in events if event["call_id"] in quote]
    matches = by_id or [event for event in events if matches_call(node, event)]
    return matches[0] if len(matches) == 1 else None


def paired_neutral_results(nodes, events):
    """Map recorded result messages to their neutral dispatch IDs."""
    by_call = defaultdict(list)
    for event in events:
        by_call[event["call_index"]].append(event)
    by_result = {}
    for node in nodes:
        if node["type"] != "N":
            continue
        event = _neutral_dispatch(node, by_call[node["time"]])
        if event and "result_index" in event:
            by_result[event["result_index"]] = event["call_id"]
    return by_result


def mark_neutral_tool_results(nodes, inputs):
    """Annotate every evidence span of an exactly paired neutral dispatch."""
    if not any(node["type"] == "N" for node in nodes):
        return nodes
    by_result = paired_neutral_results(
        nodes, extract_facts(inputs, ValidationPolicy())["events"]
    )
    return [
        {**node, "neutral_tool_call_id": by_result[node["time"]]}
        if node["type"] == "E" and node["time"] in by_result
        else node
        for node in nodes
    ]


def saved_pattern_nodes(graph):
    """Apply neutral dispatch scope to historical graphs with saved messages."""
    nodes = [
        {**node, "type": "N"}
        if node["type"] == "T" and node.get("postprocessing") == "test_over_neutral"
        else node
        for node in graph["nodes"]
    ]
    if graph.get("messages") and any(node["type"] == "N" for node in nodes):
        return mark_neutral_tool_results(nodes, CheckInput.from_document(graph))
    return nodes


def pattern_index(nodes, edges):
    """Index the scoring view while retaining annotations in the saved graph."""
    eligible = [
        node
        for node in nodes
        if node.get("type") != "N"
        and not (
            node.get("type") == "E"
            and (
                node.get("neutral_tool_call_id")
                or node.get("evidence_role") in NON_REASONING_EVIDENCE_ROLES
            )
        )
    ]
    ids = {node.get("node_id") for node in eligible}
    return build_index(
        eligible,
        [edge for edge in edges if edge.get("src") in ids and edge.get("dst") in ids],
    )
