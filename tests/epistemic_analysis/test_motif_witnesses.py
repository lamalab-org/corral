import itertools
import random

import pytest

from corral.epistemic_analysis.motif_witnesses import motif_witnesses
from corral.epistemic_analysis.ontology import ALLOWED_EDGE_TYPE_COMBOS, NODE_TYPES
from corral.epistemic_analysis.patterns import (
    detect_antipatterns_local,
    detect_subgraphs_local,
)


def random_graph(seed):
    rng = random.Random(seed)
    nodes = [
        {"node_id": f"N{i}", "type": rng.choice(NODE_TYPES), "time": rng.randrange(20)}
        for i in range(rng.randrange(2, 25))
    ]
    edges = [
        {"src": a["node_id"], "dst": b["node_id"], "relation": relation}
        for a, b in itertools.permutations(nodes, 2)
        for relation, src, dst in ALLOWED_EDGE_TYPE_COMBOS
        if (a["type"], b["type"]) == (src, dst) and rng.random() < 0.15
    ]
    return nodes, edges


@pytest.mark.parametrize("seed", range(300))
def test_one_group_per_counted_match(seed):
    nodes, edges = random_graph(seed)
    productive, breakdown = motif_witnesses(nodes, edges)
    ids = {node["node_id"] for node in nodes} | {"__trace__"}
    for counts, groups in (
        (detect_subgraphs_local(nodes, edges), productive),
        (detect_antipatterns_local(nodes, edges), breakdown),
    ):
        assert {k: v for k, v in counts.items() if v} == {
            k: len(v) for k, v in groups.items()
        }
        assert all(set(group) <= ids for v in groups.values() for group in v)


def test_hypothesis_revision_group():
    nodes = [
        {"node_id": "h1", "type": "H", "time": 1},
        {"node_id": "t1", "type": "T", "time": 2},
        {"node_id": "e1", "type": "E", "time": 3},
        {"node_id": "j1", "type": "J", "time": 4},
        {"node_id": "h2", "type": "H", "time": 5},
    ]
    edges = [
        {"src": "h1", "dst": "t1", "relation": "tests"},
        {"src": "t1", "dst": "e1", "relation": "observes"},
        {"src": "e1", "dst": "j1", "relation": "informs"},
        {"src": "h1", "dst": "h2", "relation": "updates_to"},
    ]
    productive, breakdown = motif_witnesses(nodes, edges)
    assert productive["refutation_driven_belief_revision"] == [
        ["e1", "h1", "h2", "j1", "t1"]
    ]
    assert breakdown["untested_claim"] == [["h2"]]
    assert "fixed_belief_trace" not in breakdown
