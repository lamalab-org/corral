"""Apply the paper's Corral main rules to saved graphs without editing the release."""

from main_ontology import NODE_CRITERIA, NON_REASONING_EVIDENCE_ROLES, relation_allowed


def node_type(node):
    """Match saved_pattern_nodes on main for historical double-labelled calls."""
    if node["type"] == "T" and node.get("postprocessing") == "test_over_neutral":
        return "N"
    return node["type"]


def reasoning_node(node):
    """Match pattern_index on main, using the released evidence annotations."""
    kind = node_type(node)
    return kind != "N" and not (
        kind == "E"
        and (
            node.get("neutral_tool_call_id")
            or node.get("evidence_role") in NON_REASONING_EVIDENCE_ROLES
        )
    )


def checked_graph(nodes, edges, *, reasoning):
    """Check original links, then remove links to nodes excluded from scoring.

    Agreement includes neutral labels. The scientific reasoning measures also
    exclude neutral receipts and operational evidence. No edge is redirected.
    """
    raw = {n["node_id"]: n for n in nodes}
    if len(raw) != len(nodes):
        raise ValueError("Duplicate node ID within a reasoning graph")
    selected = {}
    for key, node in raw.items():
        kind = node_type(node)
        if kind not in NODE_CRITERIA:
            raise ValueError(f"Unknown node type {kind!r}")
        if reasoning and not reasoning_node(node):
            continue
        selected[key] = node if kind == node["type"] else {**node, "type": kind}

    links = []
    for edge in edges:
        src, dst = edge["src"], edge["dst"]
        if src not in raw or dst not in raw:
            raise ValueError(f"Missing endpoint in {src} -> {dst}")
        if not relation_allowed(edge["relation"], raw[src], raw[dst]):
            raise ValueError(f"Invalid {edge['relation']} edge from {src} to {dst}")
        if (
            src in selected
            and dst in selected
            and "N" not in (selected[src]["type"], selected[dst]["type"])
        ):
            links.append(edge)
    return selected, links
