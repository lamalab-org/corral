"""Agreement for source-anchored human and automatic annotations."""

from collections import Counter, defaultdict

from corral.epistemic_analysis.pattern_scope import paired_neutral_results

SPAN_IOU = 0.5
SYMMETRIC_RELATIONS = {"tests", "competes_with"}


def span_iou(left, right):
    if left["msg_idx"] != right["msg_idx"]:
        return 0
    overlap = max(
        0, min(left["end"], right["end"]) - max(left["start"], right["start"])
    )
    if not overlap:
        return 0
    return overlap / (
        max(left["end"], right["end"]) - min(left["start"], right["start"])
    )


def match_nodes(human, automatic):
    """Find a maximum one-to-one matching of same-type, overlapping spans."""
    candidates = defaultdict(list)
    for node in automatic:
        for index in {s["msg_idx"] for s in node["support"]}:
            candidates[node["type"], index].append(node)
    choices = {}
    for h in human:
        possible = {}
        for span in h["support"]:
            for a in candidates[h["type"], span["msg_idx"]]:
                iou = max(span_iou(span, target) for target in a["support"])
                if iou >= SPAN_IOU:
                    possible[a["node_id"]] = max(possible.get(a["node_id"], 0), iou)
        choices[h["node_id"]] = sorted(possible, key=lambda a: (-possible[a], a))

    owners = {}

    def assign(h, seen):
        for a in choices[h]:
            if a in seen:
                continue
            seen.add(a)
            if a not in owners or assign(owners[a], seen):
                owners[a] = h
                return True
        return False

    for h in sorted(choices, key=lambda node: (len(choices[node]), node)):
        assign(h, set())
    return {h: a for a, h in owners.items()}


def relation_key(edge):
    src, dst = edge["src"], edge["dst"]
    if edge["relation"] in SYMMETRIC_RELATIONS and dst < src:
        src, dst = dst, src
    return src, dst, edge["relation"]


def metrics(human=0, automatic=0, matched=0):
    return {
        "human": human,
        "automatic": automatic,
        "matched": matched,
        "precision": matched / human if human else None,
        "recall": matched / automatic if automatic else None,
        "f1": 2 * matched / (human + automatic) if human + automatic else None,
    }


def kappa(n, human, automatic, overlap):
    if not n:
        return None
    observed = (n - human - automatic + 2 * overlap) / n
    p, q = human / n, automatic / n
    expected = p * q + (1 - p) * (1 - q)
    return (observed - expected) / (1 - expected) if expected < 1 else None


def compare(annotations, reference, traces, node_types, relations, tool_events):
    by_trace = []
    node_totals = defaultdict(Counter)
    edge_totals = defaultdict(Counter)
    message_totals = defaultdict(Counter)
    neutral_totals = Counter()
    for identity, trace in traces.items():
        human, automatic = annotations[identity], reference[identity]
        matched = match_nodes(human["nodes"], automatic["nodes"])
        node_types_by_id = {n["node_id"]: n["type"] for n in human["nodes"]}
        h_nodes = Counter(node_types_by_id.values())
        a_nodes = Counter(n["type"] for n in automatic["nodes"])
        hits = Counter(node_types_by_id[h] for h in matched)
        h_edges = {relation_key(e) for e in human["edges"]}
        a_edges = {relation_key(e) for e in automatic["edges"]}
        mapped = {
            relation_key({"src": matched[src], "dst": matched[dst], "relation": rel})
            for src, dst, rel in h_edges
            if src in matched and dst in matched
        }
        edge_hits = mapped & a_edges
        events = tool_events[identity]
        human_neutral = paired_neutral_results(human["nodes"], events)
        automatic_neutral = paired_neutral_results(automatic["nodes"], events)
        neutral = {
            "human": len(human_neutral),
            "automatic": len(automatic_neutral),
            "matched": len(human_neutral.keys() & automatic_neutral.keys()),
        }
        neutral_totals.update(neutral)
        neutral_totals["paired_results"] += sum(
            "result_index" in event for event in events
        )
        by_trace.append(
            {
                "trace": identity,
                "nodes": metrics(
                    sum(h_nodes.values()), sum(a_nodes.values()), len(matched)
                ),
                "edges": metrics(len(h_edges), len(a_edges), len(edge_hits)),
                "neutral_results": metrics(**neutral),
            }
        )
        for kind in node_types:
            node_totals[kind].update(
                human=h_nodes[kind], automatic=a_nodes[kind], matched=hits[kind]
            )
            h_msgs = {
                s["msg_idx"]
                for n in human["nodes"]
                if n["type"] == kind
                for s in n["support"]
            }
            a_msgs = {
                s["msg_idx"]
                for n in automatic["nodes"]
                if n["type"] == kind
                for s in n["support"]
            }
            message_totals[kind].update(
                n=len(trace["messages"]),
                human=len(h_msgs),
                automatic=len(a_msgs),
                overlap=len(h_msgs & a_msgs),
            )
        for relation in relations:
            edge_totals[relation].update(
                human=sum(r == relation for _, _, r in h_edges),
                automatic=sum(r == relation for _, _, r in a_edges),
                matched=sum(r == relation for _, _, r in edge_hits),
            )

    return {
        "method": {
            "node_span_iou_threshold": SPAN_IOU,
            "nodes": "Maximum one-to-one matching by node type and source-span intersection over union in the same message.",
            "edges": "A relation matches when both endpoints match and the relation agrees. Tests and competes_with are symmetric.",
            "precision_recall": "Precision uses the human count as its denominator. Recall uses the automatic count.",
            "kappa": "Binary per-node-type Cohen's kappa over the displayed messages.",
            "neutral_results": "A tool result is neutral when its recorded dispatch is labeled N. Agreement is measured over paired tool-result messages.",
        },
        "overall": {
            "nodes": metrics(**sum(node_totals.values(), Counter())),
            "edges": metrics(**sum(edge_totals.values(), Counter())),
            "neutral_results": {
                **metrics(
                    neutral_totals["human"],
                    neutral_totals["automatic"],
                    neutral_totals["matched"],
                ),
                "paired_results": neutral_totals["paired_results"],
                "message_kappa": kappa(
                    neutral_totals["paired_results"],
                    neutral_totals["human"],
                    neutral_totals["automatic"],
                    neutral_totals["matched"],
                ),
            },
        },
        "by_node_type": {
            kind: {**metrics(**counts), "message_kappa": kappa(**message_totals[kind])}
            for kind, counts in node_totals.items()
        },
        "by_relation": {
            kind: metrics(**counts) for kind, counts in edge_totals.items()
        },
        "by_trace": by_trace,
    }
