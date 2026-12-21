"""Cross-check the exported Mini v2 results without running the simulator."""

from collections import Counter

import pandas as pd

from . import DATA
from .analysis import models, summary
from .replay.answer_sensitivity import status
from .replay.wide_checks import assess


def test_identification_from_all_candidate_replays():
    trials = pd.read_csv(DATA / "trials.csv").set_index(
        "execution_id", verify_integrity=True
    )
    candidates = pd.read_csv(DATA / "candidates.csv")
    clear = candidates[
        candidates.status.eq("clear") & candidates.substitution.ne("target")
    ]
    panels = clear.groupby("task_id").substitution.agg(set)
    replay = pd.read_csv(DATA / "replay.csv.gz")
    assert set(replay.execution_id) == set(trials.dropna(subset=["alternatives"]).index)
    assert not replay.duplicated(["execution_id", "substitution"]).any()
    for eid, group in replay.groupby("execution_id"):
        trial = trials.loc[eid]
        steps = dict(zip(group.substitution, group.first_difference, strict=True))
        assert steps.keys() == panels[trial.task_id]
        assert len(steps) == trial.alternatives
        assert group.first_difference.eq(0).sum() == trial.survivors
        assert group.first_difference.lt(0).sum() == trial.unknown
        evidence, first = assess(steps)
        assert trial.evidence == evidence
        if first is None:
            assert pd.isna(trial.first_unique)
            assert pd.isna(trial.post_calls)
        else:
            assert trial.first_unique == first
            assert trial.post_calls == trial.experiments - first


def test_wrong_answers_from_concentration_assignments():
    checks = pd.read_csv(DATA / "answer_permutations.csv")
    trials = pd.read_csv(DATA / "trials.csv").set_index("execution_id")
    actual = checks.groupby("execution_id").status.agg(
        lambda rows: status(Counter(rows))
    )
    assert trials.expanded.dropna().to_dict() == actual.to_dict()
    assert actual.value_counts().to_dict() == {
        "conflict": 236,
        "compatible": 12,
        "no_clear_start": 8,
    }


def test_expanded_panel_summary():
    trials = pd.read_csv(DATA / "trials.csv")
    table = summary(trials)
    assert list(table.n) == [455, 301, 248, 288, 232, 232, 288]
    assert list(table.numerator[:-1]) == [167, 13, 236, 166, 203, 29]
    assert list(table.value) == [36.7, 4.3, 95.2, 57.6, 87.5, 12.5, 10]
    pd.testing.assert_frame_equal(
        table, pd.read_csv(DATA / "summary.csv").convert_dtypes()
    )


def test_generations_uses_balanced_subset():
    trials = pd.read_csv(DATA / "trials.csv")
    assert (len(trials), trials.passed.sum(), trials.submitted.sum()) == (660, 304, 592)
    counts = models(trials)
    assert counts.attempts.sum() == 540
    assert counts.audited_answers.sum() == 479
    assert list(counts.correct) == [17, 41, 58, 17, 16, 53, 6, 11, 23]
    assert list(counts.expanded_conflict) == [28, 18, 2, 40, 35, 7, 18, 37, 35]
    pd.testing.assert_frame_equal(counts, pd.read_csv(DATA / "models.csv"))
