"""Patterns for epistemic trace analysis."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

from corral.epistemic_analysis.epistemic_prompts import (
    ANTIPATTERN_DESCRIPTIONS,
    MOTIF_GRAPH_DESCRIPTIONS,
    PROVENANCE_PATTERNS,
    SUBGRAPH_DESCRIPTIONS,
)
from corral.epistemic_analysis.graph import (
    build_index,
    node_time,
    validate_support_quotes,
)
from corral.epistemic_analysis.ontology import relation_allowed
from corral.epistemic_analysis.schema import ANSWER_PROVENANCE_VERSION

SUBGRAPH_NAMES = list(SUBGRAPH_DESCRIPTIONS.keys())


(
    SG_REFUTATION_DRIVEN_BELIEF_REVISION,
    SG_FIXED_HYPOTHESIS_TEST_TUNING,
    SG_EXPLORE_THEN_TEST_TRANSITION,
    SG_HYPOTHESIS_RERANKING,
    SG_EVIDENCE_LED_HYPOTHESIS_GENERATION,
    SG_CONVERGENT_MULTI_TEST_EVIDENCE,
    SG_EVIDENCE_GUIDED_TEST_REDESIGN,
) = SUBGRAPH_NAMES


ANTIPATTERN_NAMES = list(ANTIPATTERN_DESCRIPTIONS.keys())


(
    AP_UNTESTED_CLAIM,
    AP_EVIDENCE_NON_UPTAKE,
    AP_UNSUPPORTED_JUDGMENT,
    AP_STALLED_REVISION,
    AP_CONTRADICTION_WITHOUT_REPAIR,
    AP_PREMATURE_COMMITMENT,
    AP_UNINFORMATIVE_TEST,
    AP_FIXED_BELIEF_TRACE,
    AP_DISCONNECTED_EVIDENCE,
    AP_ONE_SIDED_CONFIRMATION,
    AP_PRECOMMITTED_TEST_PLAN,
) = ANTIPATTERN_NAMES


ANTIPATTERN_FAMILIES: dict[str, list[str]] = {
    "hypothesis_generation": [
        AP_UNTESTED_CLAIM,
        AP_CONTRADICTION_WITHOUT_REPAIR,
        AP_ONE_SIDED_CONFIRMATION,
    ],
    "evidence_handling": [
        AP_EVIDENCE_NON_UPTAKE,
        AP_DISCONNECTED_EVIDENCE,
        AP_UNSUPPORTED_JUDGMENT,
        AP_UNINFORMATIVE_TEST,
    ],
    "experimental_strategy": [
        AP_STALLED_REVISION,
        AP_FIXED_BELIEF_TRACE,
        AP_PREMATURE_COMMITMENT,
        AP_PRECOMMITTED_TEST_PLAN,
    ],
}


SUBGRAPH_FAMILIES: dict[str, list[str]] = {
    "hypothesis_generation": [
        SG_REFUTATION_DRIVEN_BELIEF_REVISION,
        SG_HYPOTHESIS_RERANKING,
        SG_EVIDENCE_LED_HYPOTHESIS_GENERATION,
    ],
    "evidence_handling": [
        SG_CONVERGENT_MULTI_TEST_EVIDENCE,
        SG_EXPLORE_THEN_TEST_TRANSITION,
    ],
    "experimental_strategy": [
        SG_FIXED_HYPOTHESIS_TEST_TUNING,
        SG_EVIDENCE_GUIDED_TEST_REDESIGN,
    ],
}


# Stable beliefs are a descriptive measurement, not a submission blocker.
DESCRIPTIVE_ANTIPATTERNS = frozenset({"fixed_belief_trace"})


@dataclass(frozen=True)
class Motif:
    name: str
    kind: str
    family: str
    description: str
    graph_description: str


MOTIFS = tuple(
    Motif(
        name=name,
        kind=kind,
        family=next(family for family, members in families.items() if name in members),
        description=description,
        graph_description=MOTIF_GRAPH_DESCRIPTIONS[name],
    )
    for kind, descriptions, families in (
        ("productive", SUBGRAPH_DESCRIPTIONS, SUBGRAPH_FAMILIES),
        ("antipattern", ANTIPATTERN_DESCRIPTIONS, ANTIPATTERN_FAMILIES),
    )
    for name, description in descriptions.items()
)


def _nodes_of_type(ntype: str, node_type_map: dict[str, str]) -> list[str]:
    return [nid for nid, t in node_type_map.items() if t == ntype]


def _has_edge(
    src: str, dst: str, relation: str, out_edges: dict[str, list[dict[str, Any]]]
) -> bool:
    for e in out_edges.get(src, []):
        if e.get("relation") == relation and e.get("dst") == dst:
            return True
    return False


def _has_informs_link(
    a: str, b: str, out_edges: dict[str, list[dict[str, Any]]]
) -> bool:
    return _has_edge(a, b, "informs", out_edges) or _has_edge(
        b, a, "informs", out_edges
    )


def _neighbours(
    src: str,
    relation: str,
    dst_type: str,
    out_edges: dict[str, list[dict[str, Any]]],
    node_type_map: dict[str, str],
) -> list[str]:
    return [
        e["dst"]
        for e in out_edges.get(src, [])
        if e.get("relation") == relation and node_type_map.get(e.get("dst")) == dst_type
    ]


def _match_popperian(node_type_map, _node_by_id, out_edges):
    count = 0
    for h1 in _nodes_of_type("H", node_type_map):
        matched = False
        for t in _neighbours(h1, "tests", "T", out_edges, node_type_map):
            for ev in _neighbours(t, "observes", "E", out_edges, node_type_map):
                for j in _nodes_of_type("J", node_type_map):
                    if not _has_informs_link(ev, j, out_edges):
                        continue
                    for h2 in _neighbours(
                        h1, "updates_to", "H", out_edges, node_type_map
                    ):
                        if h2 != h1:
                            matched = True
                            break
                    if matched:
                        break
                if matched:
                    break
            if matched:
                break
        if matched:
            count += 1
    return count


def _match_ml_make_it_work(node_type_map, _node_by_id, out_edges):
    count = 0
    for h in _nodes_of_type("H", node_type_map):
        matched = False
        for t1 in _neighbours(h, "tests", "T", out_edges, node_type_map):
            for ev in _neighbours(t1, "observes", "E", out_edges, node_type_map):
                for j in _nodes_of_type("J", node_type_map):
                    if not _has_informs_link(ev, j, out_edges):
                        continue
                    j_to_Ts = _neighbours(j, "tests", "T", out_edges, node_type_map)
                    if not j_to_Ts:
                        continue
                    h_to_Hs = _neighbours(
                        h, "updates_to", "H", out_edges, node_type_map
                    )
                    if h_to_Hs:
                        continue
                    matched = True
                    break
                if matched:
                    break
            if matched:
                break
        if matched:
            count += 1
    return count


def _match_exploratory_to_confirmatory(node_type_map, node_by_id, out_edges):
    count = 0
    for t0 in _nodes_of_type("T", node_type_map):
        t0_time = node_time(node_by_id[t0])
        evs = _neighbours(t0, "observes", "E", out_edges, node_type_map)
        if not evs:
            continue
        for h1 in _nodes_of_type("H", node_type_map):
            if node_time(node_by_id[h1]) <= t0_time:
                continue
            if _neighbours(h1, "tests", "T", out_edges, node_type_map):
                count += 1
                break
    return count


def _match_bayesian(node_type_map, _node_by_id, out_edges):
    count = 0
    Hs = _nodes_of_type("H", node_type_map)
    for i, h1 in enumerate(Hs):
        for h2 in Hs[i + 1 :]:
            competes = _has_edge(h1, h2, "competes_with", out_edges) or _has_edge(
                h2, h1, "competes_with", out_edges
            )
            if not competes:
                continue
            if _neighbours(h1, "tests", "T", out_edges, node_type_map) and _neighbours(
                h2, "tests", "T", out_edges, node_type_map
            ):
                count += 1
    return count


def _match_abductive(node_type_map, node_by_id, out_edges):
    count = 0
    for e0 in _nodes_of_type("E", node_type_map):
        e0_time = node_time(node_by_id[e0])
        matched = False
        for j0 in _nodes_of_type("J", node_type_map):
            if not _has_informs_link(e0, j0, out_edges):
                continue
            for h1 in _nodes_of_type("H", node_type_map):
                if node_time(node_by_id[h1]) <= e0_time:
                    continue
                if _neighbours(h1, "tests", "T", out_edges, node_type_map):
                    matched = True
                    break
            if matched:
                break
        if matched:
            count += 1
    return count


def _match_triangulation(node_type_map, _node_by_id, out_edges):
    count = 0
    for h in _nodes_of_type("H", node_type_map):
        test_targets = _neighbours(h, "tests", "T", out_edges, node_type_map)
        test_with_ev = [
            t
            for t in test_targets
            if _neighbours(t, "observes", "E", out_edges, node_type_map)
        ]
        if len(set(test_with_ev)) >= 3:
            count += 1
    return count


def _match_preregistered(node_type_map, node_by_id, out_edges, _in_edges=None):
    count = 0
    Cs = _nodes_of_type("C", node_type_map)
    Es = _nodes_of_type("E", node_type_map)
    for h in _nodes_of_type("H", node_type_map):
        matched = False
        for t in _neighbours(h, "tests", "T", out_edges, node_type_map):
            t_time = node_time(node_by_id[t])
            for c in Cs:
                c_time = node_time(node_by_id[c])
                if c_time > t_time:
                    continue
                for ev in Es:
                    if node_time(node_by_id[ev]) > c_time:
                        matched = True
                        break
                if matched:
                    break
            if matched:
                break
        if matched:
            count += 1
    return count


def _match_active_learning(node_type_map, _node_by_id, out_edges):
    count = 0
    for j in _nodes_of_type("J", node_type_map):
        for t in _neighbours(j, "tests", "T", out_edges, node_type_map):
            if _neighbours(t, "observes", "E", out_edges, node_type_map):
                count += 1
                break
    return count


_SUBGRAPH_MATCHERS = {
    SG_REFUTATION_DRIVEN_BELIEF_REVISION: _match_popperian,
    SG_FIXED_HYPOTHESIS_TEST_TUNING: _match_ml_make_it_work,
    SG_EXPLORE_THEN_TEST_TRANSITION: _match_exploratory_to_confirmatory,
    SG_HYPOTHESIS_RERANKING: _match_bayesian,
    SG_EVIDENCE_LED_HYPOTHESIS_GENERATION: _match_abductive,
    SG_CONVERGENT_MULTI_TEST_EVIDENCE: _match_triangulation,
    SG_EVIDENCE_GUIDED_TEST_REDESIGN: _match_active_learning,
}


def detect_subgraphs_local(nodes: list, edges: list) -> dict[str, int]:
    node_by_id, out_edges, _in = build_index(nodes, edges)
    node_type_map = {nid: n.get("type") for nid, n in node_by_id.items()}
    return {
        name: matcher(node_type_map, node_by_id, out_edges)
        for name, matcher in _SUBGRAPH_MATCHERS.items()
    }


def _ap_untested_hypothesis(node_type_map, _node_by_id, out_edges, in_edges):
    count = 0
    for h in _nodes_of_type("H", node_type_map):
        tested = any(e.get("relation") == "tests" for e in out_edges.get(h, []))
        if not tested:
            tested = any(e.get("relation") == "tests" for e in in_edges.get(h, []))
        if not tested:
            count += 1
    return count


def _ap_evidence_ignored(node_type_map, _node_by_id, out_edges, in_edges):
    count = 0
    for ev in _nodes_of_type("E", node_type_map):
        used = any(
            e.get("relation") == "informs"
            and node_type_map.get(e.get("dst")) in {"J", "H"}
            for e in out_edges.get(ev, [])
        )
        if not used:
            used = any(
                e.get("relation") == "informs"
                and node_type_map.get(e.get("src")) in {"J", "H"}
                for e in in_edges.get(ev, [])
            )
        if not used:
            count += 1
    return count


def _ap_judgment_without_evidence(node_type_map, _node_by_id, out_edges, in_edges):
    count = 0
    for j in _nodes_of_type("J", node_type_map):
        has_e = any(
            e.get("relation") == "informs" and node_type_map.get(e.get("dst")) == "E"
            for e in out_edges.get(j, [])
        )
        if not has_e:
            has_e = any(
                e.get("relation") == "informs"
                and node_type_map.get(e.get("src")) == "E"
                for e in in_edges.get(j, [])
            )
        if not has_e:
            count += 1
    return count


def _ap_dead_end_update(node_type_map, _node_by_id, out_edges, in_edges):
    count = 0
    for h in _nodes_of_type("H", node_type_map):
        is_revised = any(e.get("relation") == "updates_to" for e in in_edges.get(h, []))
        if not is_revised:
            continue
        has_test = any(e.get("relation") == "tests" for e in out_edges.get(h, []))
        if not has_test:
            count += 1
    return count


def _ap_unresolved_contradiction(node_type_map, node_by_id, out_edges, in_edges):
    count = 0
    for nid in list(node_type_map):
        for e in out_edges.get(nid, []):
            if e.get("relation") != "contradicts":
                continue
            dst = e.get("dst")
            if dst is None or node_type_map.get(dst) != "H":
                continue
            h_t = node_time(node_by_id.get(dst, {}))
            resolved = False
            for ie in in_edges.get(dst, []):
                src = ie.get("src")
                if (
                    ie.get("relation") == "updates_to"
                    and node_type_map.get(src) == "H"
                    and node_time(node_by_id.get(src, {})) >= h_t
                ):
                    resolved = True
                    break
            if not resolved:
                for oe in out_edges.get(dst, []):
                    if oe.get("relation") == "competes_with":
                        resolved = True
                        break
                if not resolved:
                    for ie in in_edges.get(dst, []):
                        if ie.get("relation") == "competes_with":
                            resolved = True
                            break
            if not resolved:
                count += 1
    return count


def _ap_hypothesis_to_commitment_shortcut(
    node_type_map, _node_by_id, out_edges, in_edges
):
    # H->C is not a permitted edge; the commitment is reached via a shared J
    # that informs both the hypothesis and the commitment node.
    count = 0
    h_linked_to_c: set[str] = set()
    for j in _nodes_of_type("J", node_type_map):
        informs_c = any(
            e.get("relation") == "informs" and node_type_map.get(e.get("dst")) == "C"
            for e in out_edges.get(j, [])
        )
        if not informs_c:
            continue
        for e in out_edges.get(j, []):
            if (
                e.get("relation") == "informs"
                and node_type_map.get(e.get("dst")) == "H"
            ):
                h_linked_to_c.add(e["dst"])
    for h in h_linked_to_c:
        tested = any(e.get("relation") == "tests" for e in out_edges.get(h, []))
        if not tested:
            tested = any(e.get("relation") == "tests" for e in in_edges.get(h, []))
        if not tested:
            count += 1
    return count


def _ap_test_without_evidence(node_type_map, _node_by_id, out_edges, in_edges):
    count = 0
    for t in _nodes_of_type("T", node_type_map):
        has_ev = any(
            e.get("relation") in ("observes", "tests")
            and node_type_map.get(e.get("dst")) == "E"
            for e in out_edges.get(t, [])
        )
        if not has_ev:
            has_ev = any(
                e.get("relation") in ("observes", "tests")
                and node_type_map.get(e.get("src")) == "E"
                for e in in_edges.get(t, [])
            )
        if not has_ev:
            count += 1
    return count


def _ap_no_belief_revision(_node_type_map, _node_by_id, out_edges, _in_edges):
    has_update = any(
        e.get("relation") == "updates_to"
        for edges_list in out_edges.values()
        for e in edges_list
    )
    return 0 if has_update else 1


def _ap_orphan_evidence(node_type_map, _node_by_id, out_edges, in_edges):
    return sum(
        1
        for ev in _nodes_of_type("E", node_type_map)
        if not out_edges.get(ev) and not in_edges.get(ev)
    )


def _ap_confirmation_only(node_type_map, _node_by_id, out_edges, in_edges):
    # H->C is not a permitted edge; the path must run through a shared J that
    # informs both H and C.  We additionally require supporting evidence for H
    # and the absence of any contradicting evidence to distinguish from genuine
    # belief-revision traces.
    count = 0
    h_linked_to_c: set[str] = set()
    for j in _nodes_of_type("J", node_type_map):
        informs_c = any(
            e.get("relation") == "informs" and node_type_map.get(e.get("dst")) == "C"
            for e in out_edges.get(j, [])
        )
        if not informs_c:
            continue
        for e in out_edges.get(j, []):
            if (
                e.get("relation") == "informs"
                and node_type_map.get(e.get("dst")) == "H"
            ):
                h_linked_to_c.add(e["dst"])
    for h in h_linked_to_c:
        # Check H has supporting evidence (E->H or E->J->H via informs)
        has_support = False
        for ie in in_edges.get(h, []):
            src = ie.get("src")
            if ie.get("relation") == "informs" and node_type_map.get(src) == "J":
                for je in in_edges.get(src, []):
                    if (
                        je.get("relation") == "informs"
                        and node_type_map.get(je.get("src")) == "E"
                    ):
                        has_support = True
                        break
            if ie.get("relation") == "informs" and node_type_map.get(src) == "E":
                has_support = True
            if has_support:
                break
        if not has_support:
            continue
        has_contradiction = any(
            ie.get("relation") == "contradicts" for ie in in_edges.get(h, [])
        )
        if not has_contradiction:
            has_contradiction = any(
                oe.get("relation") == "contradicts" for oe in out_edges.get(h, [])
            )
        if not has_contradiction:
            count += 1
    return count


_ANTIPATTERN_MATCHERS = {
    AP_UNTESTED_CLAIM: _ap_untested_hypothesis,
    AP_EVIDENCE_NON_UPTAKE: _ap_evidence_ignored,
    AP_UNSUPPORTED_JUDGMENT: _ap_judgment_without_evidence,
    AP_STALLED_REVISION: _ap_dead_end_update,
    AP_CONTRADICTION_WITHOUT_REPAIR: _ap_unresolved_contradiction,
    AP_PREMATURE_COMMITMENT: _ap_hypothesis_to_commitment_shortcut,
    AP_UNINFORMATIVE_TEST: _ap_test_without_evidence,
    AP_FIXED_BELIEF_TRACE: _ap_no_belief_revision,
    AP_DISCONNECTED_EVIDENCE: _ap_orphan_evidence,
    AP_ONE_SIDED_CONFIRMATION: _ap_confirmation_only,
    AP_PRECOMMITTED_TEST_PLAN: _match_preregistered,
}


def detect_antipatterns_local(nodes: list, edges: list) -> dict[str, int]:
    node_by_id, out_edges, in_edges = build_index(nodes, edges)
    node_type_map = {nid: n.get("type") for nid, n in node_by_id.items()}
    return {
        name: matcher(node_type_map, node_by_id, out_edges, in_edges)
        for name, matcher in _ANTIPATTERN_MATCHERS.items()
    }


def _compact_witness(node: dict) -> dict:
    text = str(node.get("text", "") or "")
    return {
        "node_id": node.get("node_id"),
        "type": node.get("type"),
        "time": node.get("time"),
        "text": text if len(text) <= 240 else text[:237] + "...",
    }


def antipattern_witnesses(
    nodes: list, edges: list, *, names: set[str] | list[str] | None = None
) -> dict[str, list[dict]]:
    """Return concrete graph witness nodes for matched antipatterns."""
    node_by_id, out_edges, in_edges = build_index(nodes, edges)
    node_type_map = {nid: n.get("type") for nid, n in node_by_id.items()}
    selected = set(names) if names is not None else set(_ANTIPATTERN_MATCHERS)
    witnesses: dict[str, list[dict]] = {}

    def record(pattern_name: str, node_ids: list[str]) -> None:
        if pattern_name not in selected or not node_ids:
            return
        seen: set[str] = set()
        items = []
        for nid in node_ids:
            if nid in seen or nid not in node_by_id:
                continue
            seen.add(nid)
            items.append(_compact_witness(node_by_id[nid]))
            if len(items) >= 6:
                break
        if items:
            witnesses[pattern_name] = items

    if AP_UNTESTED_CLAIM in selected:
        record(
            AP_UNTESTED_CLAIM,
            [
                h
                for h in _nodes_of_type("H", node_type_map)
                if not any(
                    e.get("relation") == "tests"
                    for e in (*out_edges.get(h, []), *in_edges.get(h, []))
                )
            ],
        )
    if AP_EVIDENCE_NON_UPTAKE in selected:
        record(
            AP_EVIDENCE_NON_UPTAKE,
            [
                ev
                for ev in _nodes_of_type("E", node_type_map)
                if not any(
                    e.get("relation") == "informs"
                    and node_type_map.get(e.get("dst")) in {"J", "H"}
                    for e in out_edges.get(ev, [])
                )
                and not any(
                    e.get("relation") == "informs"
                    and node_type_map.get(e.get("src")) in {"J", "H"}
                    for e in in_edges.get(ev, [])
                )
            ],
        )
    if AP_UNSUPPORTED_JUDGMENT in selected:
        record(
            AP_UNSUPPORTED_JUDGMENT,
            [
                j
                for j in _nodes_of_type("J", node_type_map)
                if not any(
                    e.get("relation") == "informs"
                    and node_type_map.get(e.get("dst")) == "E"
                    for e in out_edges.get(j, [])
                )
                and not any(
                    e.get("relation") == "informs"
                    and node_type_map.get(e.get("src")) == "E"
                    for e in in_edges.get(j, [])
                )
            ],
        )
    if AP_STALLED_REVISION in selected:
        record(
            AP_STALLED_REVISION,
            [
                h
                for h in _nodes_of_type("H", node_type_map)
                if any(e.get("relation") == "updates_to" for e in in_edges.get(h, []))
                and not any(e.get("relation") == "tests" for e in out_edges.get(h, []))
            ],
        )
    if AP_CONTRADICTION_WITHOUT_REPAIR in selected:
        unresolved: list[str] = []
        for nid in list(node_type_map):
            for e in out_edges.get(nid, []):
                if e.get("relation") != "contradicts":
                    continue
                dst = e.get("dst")
                if dst is None or node_type_map.get(dst) != "H":
                    continue
                h_t = node_time(node_by_id.get(dst, {}))
                resolved = any(
                    ie.get("relation") == "updates_to"
                    and node_type_map.get(ie.get("src")) == "H"
                    and node_time(node_by_id.get(ie.get("src"), {})) >= h_t
                    for ie in in_edges.get(dst, [])
                ) or any(
                    edge.get("relation") == "competes_with"
                    for edge in (*out_edges.get(dst, []), *in_edges.get(dst, []))
                )
                if not resolved:
                    unresolved.extend([nid, dst])
        record(AP_CONTRADICTION_WITHOUT_REPAIR, unresolved)
    if AP_UNINFORMATIVE_TEST in selected:
        record(
            AP_UNINFORMATIVE_TEST,
            [
                t
                for t in _nodes_of_type("T", node_type_map)
                if not any(
                    e.get("relation") in ("observes", "tests")
                    and node_type_map.get(e.get("dst")) == "E"
                    for e in out_edges.get(t, [])
                )
                and not any(
                    e.get("relation") in ("observes", "tests")
                    and node_type_map.get(e.get("src")) == "E"
                    for e in in_edges.get(t, [])
                )
            ],
        )
    if AP_DISCONNECTED_EVIDENCE in selected:
        record(
            AP_DISCONNECTED_EVIDENCE,
            [
                ev
                for ev in _nodes_of_type("E", node_type_map)
                if not out_edges.get(ev) and not in_edges.get(ev)
            ],
        )
    if AP_PREMATURE_COMMITMENT in selected or AP_ONE_SIDED_CONFIRMATION in selected:
        h_linked: list[str] = []
        for j in _nodes_of_type("J", node_type_map):
            if not any(
                e.get("relation") == "informs"
                and node_type_map.get(e.get("dst")) == "C"
                for e in out_edges.get(j, [])
            ):
                continue
            h_linked.extend(
                e["dst"]
                for e in out_edges.get(j, [])
                if e.get("relation") == "informs"
                and node_type_map.get(e.get("dst")) == "H"
            )
        if AP_PREMATURE_COMMITMENT in selected:
            record(
                AP_PREMATURE_COMMITMENT,
                [
                    h
                    for h in h_linked
                    if not any(
                        e.get("relation") == "tests"
                        for e in (*out_edges.get(h, []), *in_edges.get(h, []))
                    )
                ],
            )
        if AP_ONE_SIDED_CONFIRMATION in selected:
            record(
                AP_ONE_SIDED_CONFIRMATION,
                [
                    h
                    for h in h_linked
                    if not any(
                        e.get("relation") == "contradicts"
                        for e in (*out_edges.get(h, []), *in_edges.get(h, []))
                    )
                ],
            )
    if AP_PRECOMMITTED_TEST_PLAN in selected:
        cs = _nodes_of_type("C", node_type_map)
        es = _nodes_of_type("E", node_type_map)
        pre_nodes: list[str] = []
        for h in _nodes_of_type("H", node_type_map):
            for t in _neighbours(h, "tests", "T", out_edges, node_type_map):
                t_time = node_time(node_by_id[t])
                for c in cs:
                    c_time = node_time(node_by_id[c])
                    if c_time <= t_time and any(
                        node_time(node_by_id[ev]) > c_time for ev in es
                    ):
                        pre_nodes.extend([h, t, c])
                        break
        record(AP_PRECOMMITTED_TEST_PLAN, pre_nodes)
    return witnesses


def _answer_provenance_absence_limits(graph):
    reasons = []
    if (
        graph.get("provenance", {}).get("answer_provenance_policy")
        != ANSWER_PROVENANCE_VERSION
    ):
        reasons.append(
            "The graph predates or does not declare the answer provenance policy."
        )
    if graph.get("annotation_status") != "complete":
        reasons.append("Annotation is not complete.")
    if graph.get("reconstruction_status") != "complete":
        reasons.append("Source reconstruction is not complete.")
    qc = graph.get("qc", {})
    coverage = qc.get("context_coverage", {})
    if coverage.get("reduced_context", True):
        reasons.append("Full annotation context is not established.")
    if qc.get("review_issues"):
        reasons.append("Annotation has unresolved review issues.")
    pairs = [d for d in qc.get("request_diagnostics", []) if d.get("stage") == "edges"]
    if not pairs or any(
        d.get("unexamined_node_pairs") != 0
        or d.get("allowed_node_pairs") != d.get("considered_node_pairs")
        for d in pairs
    ):
        reasons.append(
            "Some candidate relations were unexamined or coverage is unknown."
        )
    if any(
        any(
            marker in warning.lower()
            for marker in (
                "omitted",
                "removed",
                "low node confidence",
                "quote not found",
                "node cap",
            )
        )
        for warning in qc.get("warnings", [])
    ):
        reasons.append("Annotation omitted or rejected potentially relevant material.")
    return reasons


def analyze_answer_provenance(graph):
    """Return two pattern results and inspectable paths for individual F claims."""
    messages = graph.get("messages", [])
    nodes = {n["node_id"]: n for n in graph.get("nodes", [])}

    def grounded(item):
        return (
            bool(item.get("support"))
            and validate_support_quotes(messages, item["support"])[0]
        )

    incoming = {}
    for edge in graph.get("edges", []):
        src, dst = nodes.get(edge.get("src")), nodes.get(edge.get("dst"))
        if (
            src is None
            or dst is None
            or edge.get("relation") not in {"informs", "submitted_as"}
            or src["type"] not in {"E", "J", "H"}
            or dst["type"] not in {"J", "H", "F"}
            or not relation_allowed(edge["relation"], src, dst)
            or not all(grounded(item) for item in (edge, src, dst))
        ):
            continue
        incoming.setdefault(dst["node_id"], []).append(edge)

    def evidence_paths(final):
        queue = deque([(final["node_id"], [])])
        seen, paths = set(), []
        while queue:
            identity, path = queue.popleft()
            if identity in seen:
                continue
            seen.add(identity)
            node = nodes[identity]
            if node["time"] > final["time"] or any(
                s["msg_idx"] > final["time"] for s in node.get("support", [])
            ):
                continue
            if node["type"] == "E":
                if node.get("evidence_origin") in {"task_given", "tool_observation"}:
                    paths.append({"evidence_id": identity, "edges": path})
                continue
            for edge in incoming.get(identity, []):
                if any(s["msg_idx"] > final["time"] for s in edge["support"]):
                    continue
                queue.append((edge["src"], [edge, *path]))
        return paths

    limits = _answer_provenance_absence_limits(graph)
    if not all(grounded(item) for item in [*nodes.values(), *graph.get("edges", [])]):
        limits.append("Some graph annotations lack valid exact source support.")
    if any(
        node["type"] == "E"
        and node.get("evidence_origin") not in {"task_given", "tool_observation"}
        for node in nodes.values()
    ):
        limits.append("Some evidence sources have unknown provenance.")
    claims = []
    for final in nodes.values():
        if final["type"] != "F":
            continue
        scope = final.get("claim_scope", "unknown")
        paths = []
        reasons = []
        if scope == "nonclaim":
            status = "not_applicable"
        elif scope != "single" or not grounded(final):
            status = "unassessed"
            reasons = [
                "The final claim is compound, unscoped, or lacks exact source support."
            ]
        else:
            paths = evidence_paths(final)
            if paths:
                status = "traceable"
            elif limits:
                status, reasons = "unassessed", limits
            else:
                status = "untraced"
        claims.append(
            {
                "node_id": final["node_id"],
                "text": final.get("text", ""),
                "support": final.get("support", []),
                "status": status,
                "evidence_paths": paths,
                "reasons": reasons,
            }
        )
    uncertain = not claims or any(c["status"] == "unassessed" for c in claims)
    patterns = []
    for name, claim_status in (
        ("traceable_conclusion", "traceable"),
        ("conclusion_without_evidence_provenance", "untraced"),
    ):
        category, description = PROVENANCE_PATTERNS[name]
        count = sum(c["status"] == claim_status for c in claims)
        patterns.append(
            {
                "name": name,
                "category": category,
                "description": description,
                "count": count,
                "status": "matched"
                if count
                else "unassessed"
                if uncertain
                else "not_found",
            }
        )
    return {
        "version": ANSWER_PROVENANCE_VERSION,
        "claims": claims,
        "absence_limits": limits,
        "patterns": patterns,
    }
