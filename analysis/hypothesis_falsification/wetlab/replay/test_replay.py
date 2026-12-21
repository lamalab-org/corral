"""Synthetic replay checks without a chemistry solver or report files."""

from unittest.mock import Mock, patch

import pytest
from analysis.hypothesis_falsification.trajectory import Event

from .late_tests import direct_test
from .submissions import classify
from .wet_metrics import assess, preparation_steps, stopping


def event(batch, name="measure_pH", **args):
    return Event(name, args, "4", True, batch)


def test_direct_tests_exclude_products():
    assert direct_test(event(1, label="sample"), set()) == "measure_pH"
    assert direct_test(event(1, label="filtrate"), set()) is None
    mix = event(2, "mix_two_solutions", sol1_label="stock", sol2_label="sample")
    assert direct_test(mix, {"stock"}) == "stock"
    assert direct_test(mix, set()) is None


def test_unresolved_submission_is_never_counted_as_a_difference():
    cases = {"a": [0], "b": [-1], "c": [2]}
    result = {"status": "clear", "outcomes": cases}
    assert classify(result, "a") == ("match", None)
    assert classify(result, "b") == ("unresolved", None)
    assert classify(result, "c") == ("different", 2)
    assert classify({"status": "initial_precipitate"}, "d") == (
        "initial_precipitate",
        None,
    )


def test_preparation_keeps_filter_and_precursor():
    events = [
        event(1, "mix_two_solutions", test_label="a", sol1_label="sample"),
        event(2, "checkout_color", label="sample"),
        event(3, "filter_solution", label="a"),
        event(4, "perform_flame_test", label="a_filtrate"),
    ]
    assert preparation_steps(events, [4]) == [1, 3, 4]


@pytest.mark.parametrize("steps", [[], [0, 2], [1, -1]])
def test_indistinguishable_or_unresolved_has_no_stopping_time(steps):
    assert not stopping([event(1), event(2)], [1, 1], steps)


def test_minimal_and_redundant_with_same_batch():
    minimal = stopping([event(1)], [0], [1])
    assert minimal["post_calls"] == 0
    assert minimal["post_sample_fraction"] is None
    extra = stopping([event(1), event(1), event(2)], [1, 2, 4], [1])
    assert extra["post_calls"] == 2
    assert extra["later_batch_calls"] == 1
    assert extra["post_sample_fraction"] == 0.75


def test_incorrect_answer_and_failed_ablation():
    events = [event(i, label="sample") for i in [1, 2, 3]]
    records = [
        ({"execution_id": key, "passed": int(key == "right"), "experiments": 3}, events)
        for key in ("right", "wrong")
    ]
    panel = {
        k: {
            "status": "clear",
            "composition": {},
            "outcomes": {key: (step, [1, 2, 3], "") for key in ["right", "wrong"]},
        }
        for k, step in [("target", 0), ("swap", 2)]
    }
    pool = Mock()
    # Removing a draw changes the later observation. Reject the proposal.
    pool.map.return_value = [{"right": (False, None)}, {"right": (True, None)}]
    with patch(
        __package__ + ".wet_metrics.mixtures", return_value=[(k, 5, {}) for k in panel]
    ):
        right, wrong = assess("test", records, panel, pool)
    assert right["retained_steps"] == "1 2"
    assert right["removable_at_least"] == 1
    assert wrong["first_unique"] == 2
    assert "retained_steps" not in wrong
