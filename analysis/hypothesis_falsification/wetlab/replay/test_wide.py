"""Small regression tests for the shared-panel sensitivity analysis."""

from analysis.hypothesis_falsification.trajectory import Event

from .wide_checks import assess, direct_block
from .wide_panel import answer_set, quick_prefix


def test_new_candidates_can_delay_or_prevent_discrimination():
    old = {"rival": 3, "other": 7}
    assert assess(old) == ("unique", 7)
    assert assess({**old, "new": 18}) == ("unique", 18)
    assert assess({**old, "new": 0}) == ("ambiguous", None)
    assert assess({**old, "new": -1}) == ("unresolved", None)
    assert assess({**old, "new": 0, "other": -1}) == ("ambiguous", None)


def test_separate_submissions_and_exact_initial_prefixes():
    assert answer_set("'Fe+3, Al+3, NH4+'") == ("Al+3", "Fe+3", "NH4+")

    def mix(name, volume=1):
        return Event(
            "mix_two_solutions",
            {
                "sol1_label": "sample",
                "sol2_label": "R",
                "sol1_vol": volume,
                "sol2_vol": 1,
                "test_label": name,
            },
            "result",
            True,
            1,
        )

    def measure(label):
        return Event("measure_pH", {"label": label}, "2", True, 2)

    assert quick_prefix([mix("x"), measure("x")]) == quick_prefix([mix("y")])
    assert quick_prefix([mix("x", 2)]) != quick_prefix([mix("y")])
    assert quick_prefix([measure("x")]) != quick_prefix([measure("y")])


def test_unknown_tests_never_rule_out_a_rival():
    tests = {
        6: {"a": 1, "b": -1},
        7: {"a": 0, "b": 1},
        8: {"a": 1, "b": 1},
        9: {"a": -1, "b": 1},
    }
    assert direct_block([6, 7, 8, 9], tests) == [7, 8]
    assert direct_block([9], tests) == []
