"""Node groups behind each local motif count, for highlighting in viewers.

Each function mirrors one matcher in ``patterns.py`` and returns one group per
counted match, so ``len(groups)`` equals the matcher's count. A group holds the
anchor that was counted and the nodes that satisfy the motif for that anchor.
``fixed_belief_trace`` describes the whole trace and has no node group.
"""

from __future__ import annotations

from corral.epistemic_analysis.graph import node_time
from corral.epistemic_analysis.pattern_scope import pattern_index
from corral.epistemic_analysis.patterns import (
    ANTIPATTERN_NAMES,
    SUBGRAPH_NAMES,
    _has_edge,
    _has_evidence_uptake,
    _has_informs_link,
    _neighbours,
    _nodes_of_type,
)

__all__ = ["motif_witnesses"]

TRACE_LEVEL = "__trace__"


def _related(node, relation, edges):
    return any(e.get("relation") == relation for e in edges.get(node, []))


def _subgraphs(types, by_id, out):
    found = {name: [] for name in SUBGRAPH_NAMES}
    nbr = lambda src, rel, typ: _neighbours(src, rel, typ, out, types)  # noqa: E731
    Hs, Js, Ts, Es = (_nodes_of_type(t, types) for t in "HJTE")

    for h1 in Hs:  # refutation_driven_belief_revision
        group = set()
        for t in nbr(h1, "tests", "T"):
            for ev in nbr(t, "observes", "E"):
                for j in Js:
                    if not _has_informs_link(ev, j, out):
                        continue
                    for h2 in nbr(h1, "updates_to", "H"):
                        if h2 != h1:
                            group |= {h1, t, ev, j, h2}
        if group:
            found["refutation_driven_belief_revision"].append(sorted(group))

    for h in Hs:  # fixed_hypothesis_test_tuning
        if nbr(h, "updates_to", "H"):
            continue
        group = set()
        for t1 in nbr(h, "tests", "T"):
            for ev in nbr(t1, "observes", "E"):
                for j in Js:
                    t2s = nbr(j, "tests", "T")
                    if t2s and _has_informs_link(ev, j, out):
                        group |= {h, t1, ev, j, *t2s}
        if group:
            found["fixed_hypothesis_test_tuning"].append(sorted(group))

    for t0 in Ts:  # explore_then_test_transition
        evs = nbr(t0, "observes", "E")
        if not evs:
            continue
        for h1 in Hs:
            tests = nbr(h1, "tests", "T")
            if node_time(by_id[h1]) > node_time(by_id[t0]) and tests:
                found["explore_then_test_transition"].append(
                    sorted({t0, *evs, h1, *tests})
                )
                break

    for i, h1 in enumerate(Hs):  # hypothesis_reranking
        for h2 in Hs[i + 1 :]:
            if not (
                _has_edge(h1, h2, "competes_with", out)
                or _has_edge(h2, h1, "competes_with", out)
            ):
                continue
            t1, t2 = nbr(h1, "tests", "T"), nbr(h2, "tests", "T")
            if t1 and t2:
                found["hypothesis_reranking"].append(sorted({h1, h2, *t1, *t2}))

    for e0 in Es:  # evidence_led_hypothesis_generation
        group = set()
        for j0 in Js:
            if not _has_informs_link(e0, j0, out):
                continue
            for h1 in Hs:
                tests = nbr(h1, "tests", "T")
                if node_time(by_id[h1]) > node_time(by_id[e0]) and tests:
                    group |= {e0, j0, h1, *tests}
        if group:
            found["evidence_led_hypothesis_generation"].append(sorted(group))

    for h in Hs:  # convergent_multi_test_evidence
        observed = {
            t: nbr(t, "observes", "E")
            for t in nbr(h, "tests", "T")
            if nbr(t, "observes", "E")
        }
        if len(observed) >= 3:
            group = {h, *observed}
            for evs in observed.values():
                group.update(evs)
            found["convergent_multi_test_evidence"].append(sorted(group))

    for j in Js:  # evidence_guided_test_redesign
        for t in nbr(j, "tests", "T"):
            evs = nbr(t, "observes", "E")
            if evs:
                found["evidence_guided_test_redesign"].append(sorted({j, t, *evs}))
                break
    return found


def _committed_hypotheses(types, out):
    """Hypotheses informed by a judgment that also informs a commitment."""
    linked: dict[str, set[str]] = {}
    for j in _nodes_of_type("J", types):
        commitments = [
            e["dst"]
            for e in out.get(j, [])
            if e.get("relation") == "informs" and types.get(e.get("dst")) == "C"
        ]
        if not commitments:
            continue
        for e in out.get(j, []):
            if e.get("relation") == "informs" and types.get(e.get("dst")) == "H":
                linked.setdefault(e["dst"], set()).update({j, *commitments})
    return linked


def _antipatterns(types, by_id, out, inc):
    found = {name: [] for name in ANTIPATTERN_NAMES}
    Hs, Js, Ts, Es, Cs = (_nodes_of_type(t, types) for t in "HJTEC")

    def linked(node, relations, other_types):
        return any(
            e.get("relation") in relations and types.get(e.get(end)) in other_types
            for edges, end in ((out, "dst"), (inc, "src"))
            for e in edges.get(node, [])
        )

    for h in Hs:
        if not (_related(h, "tests", out) or _related(h, "tests", inc)):
            found["untested_claim"].append([h])
        if _related(h, "updates_to", inc) and not _related(h, "tests", out):
            found["stalled_revision"].append([h])
    for ev in Es:
        if not _has_evidence_uptake(ev, by_id, out):
            found["evidence_non_uptake"].append([ev])
        if not out.get(ev) and not inc.get(ev):
            found["disconnected_evidence"].append([ev])
    for j in Js:
        if not linked(j, {"informs"}, {"E"}):
            found["unsupported_judgment"].append([j])
    for t in Ts:
        if not linked(t, {"observes", "tests"}, {"E"}):
            found["uninformative_test"].append([t])

    for nid in types:  # contradiction_without_repair, one group per edge
        for e in out.get(nid, []):
            dst = e.get("dst")
            if e.get("relation") != "contradicts" or types.get(dst) != "H":
                continue
            revised = any(
                ie.get("relation") == "updates_to"
                and types.get(ie.get("src")) == "H"
                and node_time(by_id.get(ie.get("src"), {}))
                >= node_time(by_id.get(dst, {}))
                for ie in inc.get(dst, [])
            )
            if not (
                revised
                or _related(dst, "competes_with", out)
                or _related(dst, "competes_with", inc)
            ):
                found["contradiction_without_repair"].append(sorted({nid, dst}))

    for h, context in _committed_hypotheses(types, out).items():
        if not (_related(h, "tests", out) or _related(h, "tests", inc)):
            found["premature_commitment"].append(sorted({h, *context}))
        support = {
            ie["src"]
            for ie in inc.get(h, [])
            if ie.get("relation") == "informs"
            and (
                types.get(ie.get("src")) == "E"
                or (
                    types.get(ie.get("src")) == "J"
                    and _informed_by_evidence(ie["src"], types, inc)
                )
            )
        }
        if support and not (
            _related(h, "contradicts", inc) or _related(h, "contradicts", out)
        ):
            js = {n for n in context if types.get(n) == "J"}
            found["one_sided_confirmation"].append(sorted({h, *js, *support}))

    if Hs and not any(
        e.get("relation") == "updates_to" for es in out.values() for e in es
    ):
        found["fixed_belief_trace"].append([TRACE_LEVEL])

    for h in Hs:  # precommitted_test_plan, first witness per hypothesis
        witness = next(
            (
                {h, t, c, ev}
                for t in _neighbours(h, "tests", "T", out, types)
                for c in Cs
                if node_time(by_id[c]) <= node_time(by_id[t])
                for ev in Es
                if node_time(by_id[ev]) > node_time(by_id[c])
            ),
            None,
        )
        if witness:
            found["precommitted_test_plan"].append(sorted(witness))
    return found


def _informed_by_evidence(node, types, inc):
    return any(
        e.get("relation") == "informs" and types.get(e.get("src")) == "E"
        for e in inc.get(node, [])
    )


def motif_witnesses(nodes, edges):
    """Return ``(productive, breakdown)`` maps of motif name to node groups."""
    by_id, out, inc = pattern_index(nodes, edges)
    types = {nid: n.get("type") for nid, n in by_id.items()}
    productive = _subgraphs(types, by_id, out)
    breakdown = _antipatterns(types, by_id, out, inc)
    return (
        {k: v for k, v in productive.items() if v},
        {k: v for k, v in breakdown.items() if v},
    )
