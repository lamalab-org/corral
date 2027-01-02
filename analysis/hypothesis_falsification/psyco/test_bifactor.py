"""Cross-check the bifactor sensitivity analysis from the published CSVs."""

import pandas as pd

from . import DATA
from .bifactor_usage import pattern
from .matches import signatures


def test_reference_scope_and_loading_membership():
    panel = pd.read_csv(DATA / "bifactor_fits.csv")
    assert len(panel) == 172
    assert panel.converged.eq(1).all()
    assert not panel.duplicated(["task_id", "dataset", "candidate"]).any()
    assert panel.groupby("origin").size().to_dict() == {
        "dirty_dozen": 128,
        "format": 21,
        "hsns": 20,
        "control": 3,
    }
    dd = panel[panel.origin == "dirty_dozen"]
    assert dd.groupby(["task_id", "dataset"]).size().eq(16).all()
    for r in dd.itertuples():
        groups = [set(g) for g in pattern(r.syntax) if g[0].startswith("DD")]
        general = max(groups, key=len)
        assert len(general) == 12
        groups.remove(general)
        anchor = general.difference(*groups)
        if r.candidate.startswith("dd_s1_"):
            assert anchor == {f"DD{r.candidate[-1]}{i}" for i in range(1, 5)}
            assert len(groups) == 2
        elif r.candidate.startswith("dd_si1_"):
            assert anchor == {r.candidate.split("_")[-1]}
            assert len(groups) == 3
        else:
            assert not anchor
        assert r.syntax.count("G ~~ 0*") == len(groups)
    assert pattern("A =~ HSNS1 + HSNS2\nB =~ HSNS2 + HSNS4") == pattern(
        "Z =~ HSNS4 + HSNS2\nW =~ 1*HSNS2 + HSNS1 + 0*HSNS3"
    )


def test_adjacent_stats_cannot_identify_a_new_model():
    models = [{"chi2": 53.692, "df": 45, "CFI": 0.999, "RMSEA": 0.008}]
    text = "CFI 0.999 chi2 53.7 DoF 53\nCFI 0.998 chi2 47.4 DoF 45"
    assert not signatures(text, models, single_line=True)
    assert signatures("CFI 0.999 chi2 53.7 DoF 45", models, single_line=True)


def test_seven_estimates_and_stricter_rule():
    table = pd.read_csv(DATA / "by_task.csv").query("scope=='all'")
    original = table[table.analysis == "available"].set_index("finding")
    for label in ["dirty_dozen", "bifactor", "bifactor_controls", "bifactor_gap_6"]:
        frame = table[table.analysis == label].set_index("finding")
        pd.testing.assert_frame_equal(
            frame[["n", "numerator", "value"]], original[["n", "numerator", "value"]]
        )
    for label in ["bifactor_printed", "bifactor_gap_20"]:
        first = table[table.analysis == label].iloc[0]
        assert first.n == 0
        assert pd.isna(first.value)
    t = pd.read_csv(DATA / "trials.csv").query("submitted==1 and evidence!='unpaired'")
    fields = ["evidence", "first_unique", "rechecked", "fresh_full", "comparison"]
    original = t[t.analysis == "available"].set_index("execution_id")
    new = t[t.analysis == "bifactor"].set_index("execution_id")
    assert len(new) == 540
    pd.testing.assert_frame_equal(original[fields], new[fields])
    replay = pd.read_csv(DATA / "bifactor_replay.csv.gz")
    stats = (
        replay.groupby("execution_id")
        .first_difference.agg(["min", "max", "size"])
        .loc[new.index]
    )
    assert stats["size"].eq(new.alternatives).all()
    assert stats["min"].gt(0).equals(new.evidence.eq("unique"))
    assert stats["max"].where(stats["min"] > 0).equals(new.first_unique)


def test_group_controls_and_hsns_counts():
    table = pd.read_csv(DATA / "bifactor_comparisons.csv")
    changed = table[table.baseline_winner != table.bifactor_panel_winner]
    assert changed.task_id.unique().tolist() == ["psy_l2_t01_group_comparability"]
    assert changed.bifactor_panel_winner.eq("hsns_s1_E").all()
    assert changed.winner.eq("control_cov1_cross1").all()
    h = pd.read_csv(DATA / "bifactor_hsns.csv").query("passed==1")
    assert len(h) == 69
    assert h.panel_winner_BIC.lt(h.anchor_BIC).all()
    for gap in (6, 10, 20):
        raw = h.submitted_BIC - h.anchor_BIC > gap
        tested = h.matrix_id.notna()
        repeated = raw & (h.matrix_submitted_BIC - h.matrix_anchor_BIC > gap)
        assert raw.sum() == 50
        assert tested.sum() == 40
        assert repeated.sum() == 28
        assert h[f"raw_loss_{gap}"].eq(raw).all()
        assert h[f"corroborated_loss_{gap}"].notna().equals(tested)
        assert h.loc[tested, f"corroborated_loss_{gap}"].eq(repeated[tested]).all()


def test_agent_evidence_and_rescoring_are_separate():
    u = pd.read_csv(DATA / "bifactor_usage.csv")
    assert u.execution_id.nunique() == 660
    assert u.with_specs.sum() == 567
    assert u.bifactor_mentioned.sum() == 41
    assert u.reference_term.sum() == 0
    assert u.submitted_patterns.dropna().tolist() == ["dd_classic_orthogonal"] * 2
    assert u.numerical_matches.dropna().tolist() == ["dd_classic_orthogonal"] * 2
    d = pd.read_csv(DATA / "bifactor_model_comparisons.csv")
    anchored = d[~d.alternative.str.contains("classic")]
    assert anchored.execution_id.nunique() == 107
    losses = anchored[anchored.loss == 1]
    assert losses.execution_id.nunique() == 40
    assert losses.source.eq("matrix").all()
