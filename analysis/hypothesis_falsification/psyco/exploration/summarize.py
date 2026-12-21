"""Unique-execution denominators for transitions, counterfactual passes, and fit gains."""

import pandas as pd
from analysis.hypothesis_falsification.psyco import DATA

from . import OUT

ID = "execution_id"
SPECIALIZED = {
    "orthogonal_bifactor",
    "S-1",
    "SI-1",
    "restricted_S-1",
    "higher_order",
    "RIIFA",
    "two_tier",
    "correlated_uniqueness",
}


def read(name):
    return pd.read_csv(OUT / name)


def by_scope(frame):
    yield "all", frame
    yield from frame.groupby("task_id")


def fit_pairs(fail, panel):
    submitted = pd.read_csv(DATA / "submitted_fits.csv").query('status=="fit"')
    submitted = submitted[
        submitted[ID].isin(fail[ID]) & ~submitted.task_id.str.startswith("psy_l2_t08")
    ]
    submitted = submitted[
        submitted.dataset.eq("data") | submitted.dataset.str.startswith("population_")
    ]
    cols = [ID, "task_id", "dataset", "n", "BIC", "admissible"]
    match = submitted[cols].merge(
        panel[["task_id", "dataset", "n", "family", "candidate", "BIC", "admissible"]],
        on=["task_id", "dataset", "n"],
        suffixes=("_own", ""),
    )
    rep = read("replication_fits.csv").merge(fail[[ID, "task_id"]], on=ID)
    own = rep[rep.candidate == "submitted"]
    other = rep[rep.candidate != "submitted"].merge(
        panel[["task_id", "candidate", "family"]].drop_duplicates(),
        on=["task_id", "candidate"],
        validate="m:1",
    )
    key = [ID, "task_id", "n"]
    comp = own[[*key, "BIC", "admissible"]].merge(
        other[[*key, "candidate", "family", "BIC", "admissible"]],
        on=key,
        suffixes=("_own", ""),
    )
    comp["dataset"] = "replication"
    both = pd.concat([match, comp], ignore_index=True)
    both = both[(both.admissible_own == 1) & (both.admissible == 1)].copy()
    both["gain"] = (both.BIC_own - both.BIC).round(3)
    both["improved"] = both.gain.gt(10)
    return both


def main():
    timing = read("timing.csv").query("submitted==1")
    selection = read("selection.csv")
    d = timing.merge(
        selection.drop(columns=["passed", "task_id"]), on=ID, validate="1:1"
    )
    fail = d[d.passed == 0].copy()
    raw = read("substitutions.csv.gz")
    candidates = read("panel.csv")
    correct = raw[raw.passed.eq(1) & raw.family.ne("BIC")]
    estimates = read("estimate_only.csv")
    for flag, z in [
        ("model_only", correct[correct["mode"].eq("replace")]),
        ("can_pass", correct),
        ("basic_pass", correct[correct.family.isin(["basic", "factor_split"])]),
        ("estimates_only", estimates[estimates.numbers_only == 1]),
        ("additional_family", correct[correct.family.isin(SPECIALIZED)]),
    ]:
        fail[flag] = fail[ID].isin(z[ID])
    fail["extra_from_numbers"] = fail.can_pass & ~fail.model_only
    fail["not_basic"] = fail.can_pass & ~fail.basic_pass
    controls = correct[~correct.family.isin(SPECIALIZED | {"any"})]
    fail["new_vs_controls"] = fail.additional_family & ~fail[ID].isin(controls[ID])
    pairs = fit_pairs(fail, candidates)
    # Match the exact winning alternative to a component on the same respondents.
    solutions = []
    for r in correct.itertuples():
        if r.task_id.startswith("psy_l2_t03"):
            for e in r.candidate.split("|"):
                ds, name = e.split("=")
                solutions.append((r.execution_id, ds, name))
        else:
            solutions.append(
                (
                    r.execution_id,
                    "replication" if r.task_id.startswith("psy_l2_t08") else "data",
                    r.candidate,
                )
            )
    sols = pd.DataFrame(
        solutions, columns=[ID, "dataset", "candidate"]
    ).drop_duplicates()
    rich = pairs[~pairs.family.isin(["basic", "factor_split"])].merge(
        sols.assign(pass_solution=True),
        on=[ID, "dataset", "candidate"],
        how="left",
        validate="m:1",
    )
    fail["comparable"] = fail[ID].isin(rich[ID])
    fail["fit_gain"] = fail[ID].isin(rich[rich.improved][ID])
    fail["gain_and_pass"] = fail[ID].isin(
        rich[rich.improved & rich.pass_solution.eq(True)][ID]
    )
    rich.to_csv(
        OUT / "fit_gains.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    fail.to_csv(OUT / "failures.csv", index=False)
    by = []
    for name, g in by_scope(d):
        f = fail[fail[ID].isin(g[ID])]
        by.append(
            {
                "task_id": name,
                "submitted": len(g),
                "original_passes": g.passed.sum(),
                "failed": len(f),
                "model_only": f.model_only.sum(),
                "extra_from_numbers": f.extra_from_numbers.sum(),
                "any_pass": f.can_pass.sum(),
                "basic_pass": f.basic_pass.sum(),
                "estimates_only": f.estimates_only.sum(),
                "incremental_vs_basic": f.not_basic.sum(),
                "incremental_vs_local": f.new_vs_controls.sum(),
                "no_pass": (~f.can_pass).sum(),
                "matched_fit": f.comparable.sum(),
                "fit_gain": f.fit_gain.sum(),
                "gain_and_pass": f.gain_and_pass.sum(),
                "selected_frozen": g.frozen.sum(),
                "selected_reestimated": g.updated.sum(),
                "selected_using_replication": g.use_replication.sum(),
                "selected_gain": f.updated.sum(),
                "selected_lost": ((g.passed == 1) & (g.updated == 0)).sum(),
            }
        )
    pd.DataFrame(by).to_csv(OUT / "task_summary.csv", index=False)
    roll = []
    for family, b in candidates.groupby("family"):
        eligible = fail[fail.task_id.isin(b.task_id)]
        alt = correct[correct.family == family]
        fit = pairs[pairs.family == family]
        roll.append(
            {
                "family": family,
                "task_specs": len(b.drop_duplicates(["task_id", "candidate"])),
                "fits": len(b),
                "admissible": b.admissible.sum(),
                "failed_on_covered_tasks": len(eligible),
                "comparable": fit[ID].nunique(),
                "lower_BIC_by_10": fit[fit.improved][ID].nunique(),
                "model_only": alt[alt["mode"] == "replace"][ID].nunique(),
                "with_estimates": alt[ID].nunique(),
                "also_basic_or_local": alt.loc[
                    alt[ID].isin(controls[ID]), ID
                ].nunique(),
                "extra_vs_basic_and_local": alt.loc[
                    ~alt[ID].isin(controls[ID]), ID
                ].nunique(),
            }
        )
    pd.DataFrame(roll).to_csv(OUT / "family_summary.csv", index=False)
    grouped = []
    for var in ["status", "model", "agent"]:
        for name, g in d.groupby(var):
            moved = g[g.status == "basic_then_extended"]
            f = fail[fail[ID].isin(g[ID])]
            grouped.append(
                {
                    "group": var,
                    "name": name,
                    "n": len(g),
                    "observed_extended": g.first_extended.notna().sum(),
                    "transitions": len(moved),
                    "median_call": moved.first_extended.median()
                    if len(moved)
                    else None,
                    "unknown": g.status.eq("unknown").sum(),
                    "passed": g.passed.sum(),
                    "failed": len(f),
                    "model_only": f.model_only.sum(),
                    "can_pass": f.can_pass.sum(),
                    "incremental_vs_basic": f.not_basic.sum(),
                    "incremental_vs_local": f.new_vs_controls.sum(),
                    "comparable": f.comparable.sum(),
                    "fit_gain": f.fit_gain.sum(),
                    "gain_and_pass": f.gain_and_pass.sum(),
                    "selected_gain": f.updated.sum(),
                    "selected_loss": ((g.passed == 1) & (g.updated == 0)).sum(),
                }
            )
    pd.DataFrame(grouped).to_csv(OUT / "by_group.csv", index=False)


if __name__ == "__main__":
    main()
