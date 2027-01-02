"""Regression checks using the archived Mini v2 outputs. No scorer install required."""

import pandas as pd

from . import OUT
from .timing import identify, timing


def read(name):
    return pd.read_csv(OUT / name)


def test_simple_structure_and_extensions():
    simple = "A =~ HSNS1 + HSNS2\nB =~ HSNS3 + HSNS4"
    assert identify(simple) == {"basic"}
    assert identify(simple + "\nHSNS1 ~~ HSNS2") == {"correlated_uniqueness"}
    assert identify(simple + "\nHSNS1 ~ gender") == {"item_bias"}
    assert identify(simple + " + HSNS1") == {"cross_loading"}
    assert identify(simple + " + 0*HSNS1") == {"basic"}
    assert not identify("A =~ HSNS1")


def test_event_order():
    basic = {"basic": 1, "extended": 0, "batch": 1}
    extended = {"basic": 0, "extended": 1, "batch": 2}
    assert timing([basic, extended]) == ("basic_then_extended", basic, extended)
    assert timing([basic, dict(extended, batch=1)])[0] == "same_batch"
    assert timing([extended, dict(basic, batch=3)])[0] == "extended_first_detected"
    assert timing([])[0] == "unknown"


def test_replay_and_event_denominators():
    originals = read("original_scores.csv")
    assert len(originals) == originals.execution_id.nunique() == 570
    assert (originals.archived == originals.replayed).all()
    runs = read("timing.csv")
    assert len(runs) == 630
    submitted = runs.query("submitted == 1")
    assert len(submitted) == 540
    assert set(submitted.execution_id) == set(
        originals.query('trace == "ordered"').execution_id
    )
    events = read("fit_events.csv")
    steps = events.query("extended == 1").groupby("execution_id").step.min()
    assert runs.first_extended.equals(runs.execution_id.map(steps))
    assert submitted.first_extended.count() == 220
    moved = submitted.query('status == "basic_then_extended"')
    assert len(moved) == 101
    assert (moved.first_extended > moved.first_basic).all()
    assert moved.first_extended.median() == 5
    assert submitted.strict_status.eq("basic_then_extended").sum() == 24


def test_panel_and_distinct_pass_counts():
    panel = read("panel.csv")
    assert len(panel) == 380
    assert not panel.duplicated(["task_id", "dataset", "syntax"]).any()
    assert len(panel.drop_duplicates(["task_id", "candidate"])) == 193
    scores = read("substitutions.csv.gz")
    passed = scores.query('passed == 1 and family != "BIC"')
    failures = read("failures.csv")
    assert len(failures) == failures.execution_id.nunique() == 340
    assert passed.execution_id.nunique() == 222
    assert set(passed.execution_id) == set(failures[failures.can_pass].execution_id)
    replace = passed[passed["mode"] == "replace"]
    assert replace.execution_id.nunique() == 115
    assert set(replace.execution_id) == set(failures[failures.model_only].execution_id)
    sets = passed.groupby("family").execution_id.apply(set)
    assert len(sets["S-1"]) == 12
    assert sets["S-1"] == sets["item_bias"]
    assert sets["any"] == sets["local"]
    assert len(sets["local"]) == 64
    assert len(sets["format_factor"]) == 82
    assert sets["RIIFA"] - sets["item_bias"] == set(
        failures[failures.new_vs_controls].execution_id
    )
    assert "SI-1" not in sets
    assert failures.new_vs_controls.sum() == 76
    assert set(failures.loc[failures.new_vs_controls, "task_id"]) == {
        "psy_l1_t09_careless_responding"
    }


def test_fit_comparisons_and_fixed_policy():
    gains = read("fit_gains.csv.gz")
    assert gains.execution_id.nunique() == 280
    assert gains[gains.improved].execution_id.nunique() == 246
    assert (
        gains[gains.improved & gains.pass_solution.eq(True)].execution_id.nunique()
        == 205
    )
    policy = read("selection.csv")
    assert len(policy) == policy.execution_id.nunique() == 540
    cols = ["passed", "frozen", "updated", "use_replication"]
    assert policy[cols].isin([0, 1]).all().all()
    assert policy[cols].sum().tolist() == [200, 278, 385, 422]
    assert len(policy.query("passed == 0 and updated == 1")) == 188
    assert len(policy.query("passed == 1 and updated == 0")) == 3
    assert (
        policy.loc[policy.updated != policy.use_replication, "task_id"]
        .str.startswith("psy_l2_t08")
        .all()
    )
    methods = read("response_methods.csv").set_index("method")
    assert methods.pass_score.to_dict() == {
        "raw": 0,
        "drop_constant": 1,
        "RIIFA": 1,
        "mixture": 1,
    }
