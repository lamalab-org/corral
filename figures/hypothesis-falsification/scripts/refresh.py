"""Rebuild Figure 4 and S4 inputs from the published reports and intervention annotations."""

import json
import sys
from pathlib import Path

import pandas as pd
from figure4 import DATA, audit_counts
from replay_ai_scientist import ENVIRONMENTS, replay, write_scientists

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from figures.scripts import figure_data as release

INTERVENTION_ENVS = {"wet_lab": "wetlab", "spectroscopy": "spectra_elucidation"}


def summary(group):
    later = group.loc[group.comparison.eq("conflict"), "subsequent_calls"]
    if later.isna().any():
        raise ValueError("Missing follow-up count")
    resolved = group.loc[group.evidence.eq("unique")]
    failed = resolved.loc[~resolved.success]
    passed = resolved.loc[resolved.success]
    counts = audit_counts(group.to_dict("records"))
    if counts["conflict"] != len(later):
        raise ValueError("Unexpected contradiction on successful submission")
    return dict(
        **counts,
        later_failed=failed.later_batches.gt(0).sum(),
        later_failed_conflict=(
            failed.later_batches.gt(0) & failed.comparison.eq("conflict")
        ).sum(),
        passed_resolved=len(passed),
        later_passed=passed.later_batches.gt(0).sum(),
        after_one=later.ge(1).sum(),
        after_three=later.ge(3).sum(),
        median_later=later.median(),
        mean_later=later.mean(),
        q25_later=later.quantile(0.25),
        q75_later=later.quantile(0.75),
    )


def refresh():
    filename = "figure4/tool_corruption_trials.csv"
    labels = release.verified(release.INTERVENTION, filename).read_bytes()
    reports = release.outcomes()
    for r in release.table(release.INTERVENTION, "success", "judged"):
        original = reports[r["source_trial_id"]]
        if (
            original["study"] != "intervention"
            or release.slot(original)
            != (INTERVENTION_ENVS[r["environment"]], *release.slot(r)[1:])
            or r["success"] != original["success"]
            or not r["judged"]
        ):
            raise ValueError("Unexpected intervention outcome or missing review")
    records = replay()
    frame = pd.DataFrame(records).convert_dtypes()
    selected = frame[frame.eligible].copy()
    selected["passed"] = selected.success.astype(int).astype(str)
    selected["environment"] = selected.environment.map(ENVIRONMENTS)
    selected["analysis"] = selected.environment.map(
        {"WetLab": "expanded", "Spectra": "pooled_predictions"}
    )
    selected["source"] = selected.environment.map(
        {"WetLab": "mixture_replay", "Spectra": "pooled_predictions"}
    )
    selected["level"] = "level_" + selected.level.astype(str)
    cols = [
        "environment",
        "analysis",
        "execution_id",
        "level",
        "task_id",
        "agent",
        "model",
        "passed",
        "evidence",
        "comparison",
        "calls",
        "first_unique",
        "post_calls",
        "later_batches",
    ]
    challenges = selected[selected.comparison.eq("conflict")]
    summaries = [
        dict(environment=env, **summary(selected[selected.environment.eq(env)]))
        for env in ENVIRONMENTS.values()
    ]
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "tool_corruption_trials.csv").write_bytes(labels)
    selected[cols].to_csv(DATA / "trials.csv", index=False)
    challenges[
        [*cols, "first_challenge", "source", "subsequent_calls", "subsequent_batches"]
    ].to_csv(DATA / "first_challenge.csv", index=False)
    pd.DataFrame(summaries).to_csv(DATA / "challenge_summary.csv", index=False)
    write_scientists(records)
    (DATA / "sources.json").write_text(
        json.dumps(
            release.provenance(
                release.REPORTS, release.INTERVENTION, release.SIMULATIONS
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    refresh()
