"""Small tests of the follow-up rules that need no chemical solver."""

from collections import Counter

from analysis.hypothesis_falsification.trajectory import Event

from .answer_sensitivity import assignments, status
from .verification import lineage


def test_permutations_preserve_concentration_multiset_acid_and_charge():
    recipe = {"Li+": 0.05, "Ca+2": 0.02, "Mg+2": 0.02, "H+": 0.005, "NO3-": 0.135}
    mixtures = list(assignments(["K+", "Ag+", "Fe+3"], recipe))
    assert len(mixtures) == 3
    assert {m["NO3-"] for m in mixtures} == {0.135, 0.195}
    for mix in mixtures:
        assert mix["H+"] == 0.005
        assert sorted(mix[k] for k in ("K+", "Ag+", "Fe+3")) == [0.02, 0.02, 0.05]


def test_unresolved_paths_are_never_counted_as_conflicts():
    assert status(Counter(match=1, unresolved=1, different=2)) == "compatible"
    assert status(Counter(unresolved=1, different=2)) == "unresolved"
    assert status(Counter(solver_failure=1)) == "unresolved"
    assert status(Counter(initial_precipitate=4)) == "no_clear_start"
    assert status(Counter(initial_precipitate=2, different=2)) == "conflict"


def test_late_material_must_be_free_of_all_earlier_products():
    def mix(first, second, output, i):
        return Event(
            "mix_two_solutions",
            {"sol1_label": first, "sol2_label": second, "test_label": output},
            "test",
            True,
            i,
        )

    events = [
        mix("sample", "stock", "before", 1),
        Event("measure_pH", {"label": "sample"}, "4", True, 2),
        Event(
            "filter_solution",
            {"label": "before"},
            "The solution was successfully filtered!",
            True,
            3,
        ),
        mix("before_filtrate", "stock", "mixed", 4),
        Event("checkout_color", {"label": "before_precipitate"}, "test", True, 5),
        mix("sample", "stock", "new", 6),
        mix("new", "stock", "new2", 7),
        mix("new2", "mixed", "both", 8),
    ]
    outputs = lineage(events, 2, {"stock"})
    assert [r["fresh"] for r in outputs] == [0, 0, 0, 1, 1, 0]
    assert [r["direct"] for r in outputs] == [0, 0, 0, 1, 0, 0]
    assert outputs[-1]["ancestors"] == "1 3 4 6 7"
