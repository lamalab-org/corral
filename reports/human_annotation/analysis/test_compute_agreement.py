"""Regression cases for message-level presence and averaging."""

from collections import Counter
from statistics import mean

import pytest
from reports.human_annotation.analysis.compute_agreement import (
    check_pairs,
    exact_agreement,
    message_graph,
    summarize,
)


def test_repeated_types_and_relations_collapse_after_message_mapping():
    record = {
        "nodes": [
            {"node_id": "e", "time": 0, "type": "E"},
            {"node_id": "a", "time": 1, "type": "J"},
            {"node_id": "b", "time": 1, "type": "J"},
            {"node_id": "c", "time": 1, "type": "H"},
        ],
        "edges": [
            {"src": "e", "dst": target, "relation": "informs"}
            for target in ("a", "b", "c")
        ]
        + [{"src": "a", "dst": "c", "relation": "informs"}],
    }
    nodes, edges = message_graph(record, {"0": 1, "1": 3})
    assert nodes == {(1, "E"), (3, "J"), (3, "H")}
    assert edges == {(1, 3, "informs"), (3, 3, "informs")}


def test_only_shared_checks_are_scored():
    human = {"shared": "present", "missing": "present", "extra": "absent", "null": None}
    mini = {
        "shared": "present",
        "extra": "present",
        "unrated": "absent",
        "null": "absent",
    }
    assert check_pairs(human, mini) == {
        "shared": ("present", "present"),
        "extra": ("absent", "present"),
    }


def test_shared_absences_receive_full_credit():
    pairs = Counter({("absent", "absent"): 5})
    assert exact_agreement(pairs) == 1
    pairs.update(
        {("present", "present"): 1, ("absent", "present"): 1, ("present", "absent"): 1}
    )
    assert exact_agreement(pairs) == 6 / 8


def test_counts_pool_within_traces_but_environments_have_equal_weight():
    def case(env, src_time, dst_time, rating):
        draft = {
            "nodes": [
                {"node_id": "e", "time": 0, "type": "E"},
                {"node_id": "j", "time": 1, "type": "J"},
            ],
            "edges": [{"src": "e", "dst": "j", "relation": "informs"}],
        }
        mini = {
            **draft,
            "nodes": [
                {"node_id": "e", "time": src_time, "type": "E"},
                {"node_id": "j", "time": dst_time, "type": "J"},
            ],
            "environment": env,
            "checks": {"flag": rating},
        }
        return mini, draft, {"flag": "present"}

    rows, overall, coverage, by_check = summarize(
        [
            case("afm", 0, 1, "present"),
            case("afm", 1, 0, "absent"),
            case("wetlab", 0, 1, "present"),
        ]
    )
    assert coverage == (3, 3, 0)
    assert by_check["flag"] == {("present", "present"): 2, ("present", "absent"): 1}
    assert rows["afm"][:3] == pytest.approx((0.5, 0.5, 0.5))
    assert rows["wetlab"] == (1, 1, 1, 1)
    assert overall[:3] == pytest.approx((0.75, 0.75, 0.75))
    assert overall[3] == pytest.approx(mean(overall[:3]))
