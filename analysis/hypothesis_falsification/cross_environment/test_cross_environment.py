"""Reconcile figure counts with the underlying candidate replay and task inputs."""

from importlib import import_module
from xml.etree import ElementTree as ET

import pandas as pd
from analysis.hypothesis_falsification.trajectory import ROOT
from analysis.hypothesis_falsification.wetlab.replay.wet_replay import traces

from . import DATA, HERE, MODELS
from .analysis import PRIMARY, inputs, metrics


def test_current_report_indexes():
    fields = ["task_id", "trial", "agent", "model", "passed"]
    for folder, report, filename in [
        ("wetlab", "wetlab", "trials.csv"),
        ("spectra", "spectra_elucidation", "runs.csv"),
        ("psyco", "psychometrics", "runs.csv"),
    ]:
        source = pd.read_csv(ROOT / "reports" / report / "mini-v2/trials.csv")
        source["passed"] = source.success.astype(int)
        saved = pd.read_csv(HERE.parent / folder / "data" / filename)
        pd.testing.assert_frame_equal(
            saved.set_index("execution_id", verify_integrity=True)[fields].sort_index(),
            source.set_index("execution_id", verify_integrity=True)[
                fields
            ].sort_index(),
        )
    combined = pd.concat(inputs(), ignore_index=True)
    primary = combined[combined.analysis.eq(combined.environment.map(PRIMARY))]
    pd.testing.assert_frame_equal(
        primary.reset_index(drop=True),
        pd.read_csv(DATA / "trials.csv"),
        check_dtype=False,
    )


def test_wetlab_experiments_have_distinct_decision_batches():
    """The WetLab timing calculation counts one batch per successful experiment."""
    data = pd.read_csv(DATA / "trials.csv").query('environment=="WetLab"')
    expected = data.set_index("execution_id").calls.to_dict()
    for group in traces().values():
        for row, events in group:
            eid = row["execution_id"]
            if eid in expected:
                batches = [event.batch for event in events]
                assert len(batches) == expected.pop(eid)
                assert batches == sorted(set(batches))
    assert not expected


def test_model_rows_match_paper_totals():
    figure = import_module("figures.hypothesis-falsification.standard")
    table = figure.standard_counts()
    pooled = pd.read_csv(DATA / "challenge_summary.csv").set_index("environment")
    models = {model for versions in MODELS.values() for model in versions}
    svg = ET.parse(ROOT / "figures/hypothesis-falsification/standard.svg")
    ids = {node.get("id") for node in svg.iter()}
    for env in ["WetLab", "Spectra"]:
        rows = table.loc[env]
        assert set(rows.index) == models | {"All"}
        assert rows.loc["All", "pairs"] == 21
        for field in figure.COLUMNS:
            assert (
                rows.drop("All")[field].sum()
                == rows.loc["All", field]
                == pooled.loc[env, field]
            )
        for model in rows.index:
            for panel in ["b", "d"]:
                assert f"{panel}-{env}-{model}" in ids


def test_first_difference_clock():
    combined = pd.read_csv(DATA / "trials.csv")
    assert len(combined) == 1669
    for env, group in combined.groupby("environment"):
        filename = "replay.csv" if env == "Psyco" else "replay.csv.gz"
        evidence = pd.read_csv(HERE.parent / env.lower() / "data" / filename)
        clock = evidence.groupby("execution_id").first_difference.agg(["min", "max"])
        joined = group.set_index("execution_id", verify_integrity=True).join(clock)
        assert joined["min"].notna().all()
        assert joined["min"].gt(0).equals(joined.evidence.eq("unique"))
        expected = joined["max"].where(joined["min"].gt(0))
        assert joined.first_unique.equals(expected)
        assert joined.post_calls.equals(joined.calls - expected)


def test_nested_totals():
    combined = pd.read_csv(DATA / "trials.csv")
    panel = pd.read_csv(DATA / "figure_data.csv")
    assert panel[
        ["eligible", "resolved", "failed_resolved", "later_failed"]
    ].to_numpy().tolist() == [
        [557, 455, 167, 153],
        [572, 289, 167, 137],
        [540, 72, 27, 26],
    ]
    assert panel[["conflict", "checked_failures"]].to_numpy().tolist() == [
        [236, 248],
        [251, 251],
        [55, 69],
    ]
    for row in panel.to_dict("records"):
        assert row == metrics(
            row["environment"],
            row["analysis"],
            combined[combined.environment == row["environment"]],
        )
    tasks = pd.read_csv(DATA / "by_task.csv")
    contributing = tasks[tasks.failed_resolved.gt(0)]
    assert len(tasks) == 18
    assert len(contributing) == 12
    assert (contributing.later_failed * 3 >= contributing.failed_resolved * 2).all()


def test_selection_and_unavailable_comparisons():
    data = pd.read_csv(DATA / "sensitivity.csv").set_index("analysis")
    assert data.loc[
        "single_swap", ["resolved", "checked_failures", "conflict"]
    ].tolist() == [456, 175, 166]
    assert data.loc["printed", "resolved"] == 0
    assert pd.isna(data.loc["printed", "failure_pct"])
    assert data.loc["valid_answers", "failed_resolved"] == 131
    assert data.loc["bifactor", "later_failed"] == 26
    assert data.loc["scored_only", "later_failed"] == 124
    omitted = pd.read_csv(DATA / "leave_one_task_out.csv")
    assert omitted.groupby("environment").size().tolist() == [6, 6, 6]
    assert omitted.continuation_pct.min() == 78.3


def test_psyco_checks():
    from .psyco_checks import visibility

    rows = pd.read_csv(HERE.parent / "psyco/data/trials.csv").query(
        'analysis=="available" and submitted==1 and evidence!="unpaired"'
    )
    pd.testing.assert_frame_equal(
        pd.DataFrame(visibility(rows)), pd.read_csv(DATA / "psyco_visibility.csv")
    )
    continued = rows[
        rows.evidence.eq("unique") & rows.passed.eq(0) & rows.later_batches.gt(0)
    ]
    follow = pd.read_csv(DATA / "psyco_followup.csv")
    calls = pd.read_csv(DATA / "psyco_later_calls.csv")
    assert (
        set(continued.execution_id)
        == set(follow.execution_id)
        == set(calls.execution_id)
    )
    assert len(follow) == 26
    assert follow.rechecked.sum() == 3
    assert follow.later_own_comparable.sum() == 8
    assert follow.later_own_conflict.sum() == 0


def test_paper_figure_measurements():
    svg = ET.parse(HERE / "evidence-followup.svg")
    labels = [node.text for node in svg.iter("{http://www.w3.org/2000/svg}text")]
    intervals = pd.read_csv(DATA / "intervals.csv")
    assert len(intervals) == 15
    for r in intervals.itertuples():
        assert f"{r.numerator}/{r.denominator}" in labels
        assert f"{r.numerator / r.denominator:.1%}" in labels
    counts = pd.read_csv(DATA / "challenge_summary.csv")
    for r in counts.itertuples():
        assert f"{r.checked_failures}/{r.failed_total} checked" in labels
        assert f"Median {r.median_later:g}" in labels
    assert counts[
        ["failed_total", "checked_failures", "conflict", "after_one"]
    ].sum().tolist() == [951, 568, 542, 516]
