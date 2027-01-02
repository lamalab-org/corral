"""Cross-check the panel results using only the exported tables."""

import pandas as pd
import pytest

from .evidence import profile, summary
from .psyco import DATA as PSY
from .psyco.analysis import compared, defeats
from .spectra import DATA as SPE
from .spectra.analysis import compare, discriminate


def test_new_suffix_starts_empty():
    events = [
        {"batch": i, "reject": k}
        for i, k in [(1, {"a"}), (2, {"b", "c"}), (2, {"b"}), (3, {"a"})]
    ]
    result, first = profile(events, {"a", "b", "c"}, discriminate)
    assert first == {"a": 1, "b": 2, "c": 2}
    assert result["post_calls"] == 2
    assert result["later_batches"] == 1
    assert result["rechecked"] == 1
    assert result["fresh_full"] == 0


def test_unavailable_never_eliminates_a_rival():
    e = [{"batch": 1, "reject": {"a"}}]
    result, _ = profile(e, {"a", "b"}, discriminate, {"b"})
    assert result["evidence"] == "unresolved"
    assert result["survivors"] == 0
    assert "first_unique" not in result
    assert compare("h", "Deltas 3.40 (s, 1H).", "") == "unknown"
    assert (
        compare("c", "Deltas: 122.50, 42.24", "Deltas: 42.24, 122.82", True) == "match"
    )
    assert compare("c", "Deltas: 122.50, 42.24", "Deltas: 42.24", True) == "different"


def test_fit_comparisons_require_both_models_in_the_same_sample():
    best = {"admissible": "1", "BIC": "130"}
    worse = {"admissible": "1", "BIC": "150"}
    assert defeats(best, worse, 10)
    assert not defeats(best, worse, 20)
    assert not defeats({"admissible": "0", "BIC": "100"}, worse, 10)
    panel = {k: {"a": best, "b": worse} for k in ("dev", "rep")}
    winners = {"dev": "a", "rep": "a"}

    def fit(ds, k):
        return {"hits": {(ds, k)}, "matrices": []}

    calls = [fit("dev", "a"), fit("rep", "b")]
    assert compared(calls, panel, winners, 10)[0] == set()
    calls.append(fit("dev", "b"))
    assert compared(calls, panel, winners, 10)[0] == {("dev", "b")}
    # A matrix that does not reproduce the raw separation cannot decide.
    rounded = {"a": best, "b": {"admissible": "1", "BIC": "132"}}
    event = {"hits": set(), "matrices": [("rep", rounded)]}
    assert compared([event], panel, winners, 10) == (set(), {("rep", "b")})


@pytest.mark.parametrize(
    ("folder", "name", "nums", "ns"),
    [
        (SPE, "full", [167, 0, 251, 9, 85, 14], [289, 122, 251, 122, 94, 94, 122]),
        (PSY, "available", [27, 0, 55, 29, 5, 3], [72, 45, 69, 45, 44, 44, 45]),
    ],
)
def test_results_and_timing(folder, name, nums, ns):
    data = pd.read_csv(folder / "trials.csv")
    primary = data[data.analysis == name].set_index(
        "execution_id", verify_integrity=True
    )
    assert len(primary) == 660
    assert primary.evidence.ne("unpaired").sum() == 630
    table = pd.read_csv(folder / "summary.csv")
    assert table.n.tolist() == ns
    assert table.numerator.tolist()[:-1] == nums
    assert table.value.tolist() == [r["value"] for r in summary(primary)]
    assert table.value.iloc[-1] == 2
    diff = pd.read_csv(folder / ("replay.csv" if folder == PSY else "replay.csv.gz"))
    counts = diff.groupby("execution_id").first_difference.agg(["min", "max", "size"])
    assert counts.index.to_list() == sorted(
        primary[primary.evidence != "unpaired"].index
    )
    assert counts["size"].eq(primary.loc[counts.index, "alternatives"]).all()
    stops = counts.loc[counts["min"] > 0, "max"]
    assert set(stops.index) == set(primary.dropna(subset=["first_unique"]).index)
    assert stops.eq(primary.loc[stops.index, "first_unique"]).all()
    assert (
        primary.loc[stops.index, "post_calls"]
        .eq(primary.loc[stops.index, "calls"] - stops)
        .all()
    )


def test_spectra_replay_matches_archived_measurements():
    panel = pd.read_csv(SPE / "candidates.csv", keep_default_na=False).set_index(
        "candidate", verify_integrity=True
    )
    assert len(panel) == 2357
    targets = panel[panel.source.str.contains("target")].set_index(
        "task_id", verify_integrity=True
    )
    assert len(targets) == 5
    readings = pd.read_csv(SPE / "observations.csv").merge(
        pd.read_csv(SPE / "runs.csv")[["task_id", "execution_id"]],
        on="execution_id",
        validate="m:1",
    )
    for mode in ["h", "c", "ms"]:
        selected = readings[readings["mode"] == mode]
        assert selected["observed"].eq(selected.task_id.map(targets[mode])).all()
    pairs = pd.read_csv(SPE / "self_checks.csv")
    assert (pairs.batch_prediction > pairs.batch_sample).all()
    assert pairs[pairs.passed == 0].execution_id.nunique() == 148
    assert pairs[pairs.passed == 1].execution_id.nunique() == 159
    assert pairs.conflict.eq(pairs.passed.eq(0)).all()
    assert pairs.loose_conflict.eq("different").equals(pairs.conflict)


def test_psyco_panel_winners_and_replay():
    panel = pd.read_csv(PSY / "comparisons.csv")
    keys = ["task_id", "dataset"]
    assert len(panel) == 194
    assert not panel.duplicated([*keys, "candidate"]).any()
    winners = panel[panel.candidate == panel.winner]
    assert len(winners) == panel.groupby(keys).ngroups == 15
    assert winners.admissible.eq(1).all()
    assert panel.delta_BIC.eq((panel.BIC - panel.winner_BIC).round(3)).all()
    assert panel.disfavoured.eq(panel.admissible.eq(0) | panel.delta_BIC.gt(10)).all()
    replay = pd.read_csv(PSY / "replay.csv").merge(
        pd.read_csv(PSY / "runs.csv")[["execution_id", "task_id"]],
        on="execution_id",
        validate="m:1",
    )
    observed = replay.merge(
        panel.rename(columns={"candidate": "rival"}),
        on=[*keys, "winner", "rival"],
        how="left",
        validate="m:1",
    )
    assert observed.disfavoured.notna().all()
    assert observed.loc[observed.first_difference.gt(0), "disfavoured"].eq(1).all()


def test_population_classification_and_model_scores_are_separate():
    runs = pd.read_csv(PSY / "trials.csv")
    checks = pd.read_csv(PSY / "population_checks.csv")
    assert checks.passed.eq(checks.refit_pass).all()
    selected = checks.merge(
        runs.query("analysis=='available' and evidence=='unique'")[["execution_id"]],
        on="execution_id",
        validate="1:1",
    )
    assert len(selected) == 25
    assert selected[["case_1", "case_2", "case_3"]].eq("PASS").all().all()
    assert selected.model_population_c.eq("FAIL").sum() == 20
    assert selected.passed.sum() == 5
    strict = runs.query("analysis=='printed'")
    assert not strict.evidence.eq("unique").any()
    assert summary(strict)[0]["value"] is None
