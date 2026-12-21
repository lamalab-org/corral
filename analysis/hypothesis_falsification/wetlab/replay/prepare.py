"""Consolidate the task replays into a single expanded panel and one row per trial."""

import shutil

import pandas as pd
from analysis.hypothesis_falsification.wetlab import DATA

from . import OUT

ID = "execution_id"


def panel_table(tasks, name):
    return pd.concat(
        [pd.read_csv(OUT / "wide_panel" / f"{task}_{name}.csv") for task in tasks],
        ignore_index=True,
    )


def main():
    submissions = pd.read_csv(
        OUT / "wet_submissions.csv",
        usecols=[
            "task_id",
            "agent",
            "model",
            "trial",
            ID,
            "passed",
            "submitted",
            "answer",
            "evidence",
        ],
    )
    counts = pd.read_csv(OUT / "wet_trials.csv", usecols=[ID, "experiments"])
    trials = submissions.merge(counts, on=ID, validate="1:1", how="left")
    tasks = sorted(trials.task_id.unique())
    panel = panel_table(tasks, "trials")
    # Use the first stage only to identify exclusions. All timing and evidence
    # for the remaining trials must come from the full panel.
    eligible = trials.evidence.isin(["unique", "ambiguous"])
    if set(trials.loc[eligible, ID]) != set(panel[ID]):
        raise ValueError("Incomplete panel coverage")
    excluded = trials.pop("evidence").where(~eligible)
    trials = trials.merge(
        panel[
            [
                "task_id",
                ID,
                "evidence",
                "alternatives",
                "survivors",
                "unknown",
                "first_unique",
                "post_calls",
                "last_rivals",
                "rechecked",
                "fresh_full",
                "direct_ids",
                "block_ends",
                "retained_steps",
                "removable",
            ]
        ],
        on=["task_id", ID],
        validate="1:1",
        how="left",
    )
    trials["evidence"] = trials.evidence.fillna(excluded)
    checks = pd.read_csv(OUT / "extension/answer_results.csv", usecols=[ID, "expanded"])
    trials = trials.merge(checks, on=ID, how="left", validate="1:1")
    if trials.evidence.isna().any() or not trials.expanded.notna().equals(
        eligible & trials.submitted.eq(1) & trials.passed.eq(0)
    ):
        raise ValueError("Missing or unexpected answer checks")

    candidates = panel_table(tasks, "candidates")[
        ["task_id", "substitution", "status", "composition"]
    ]
    base = pd.read_csv(
        OUT / "source_data/replay.csv", usecols=[ID, "substitution", "first_difference"]
    )
    replay = pd.concat([base[base[ID].isin(panel[ID])], panel_table(tasks, "extra")])
    DATA.mkdir(exist_ok=True)
    trials.to_csv(DATA / "trials.csv", index=False, float_format="%.0f")
    candidates.to_csv(DATA / "candidates.csv", index=False)
    replay.sort_values([ID, "substitution"]).to_csv(
        DATA / "replay.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    shutil.copyfile(
        OUT / "extension/answer_permutations.csv", DATA / "answer_permutations.csv"
    )


if __name__ == "__main__":
    main()
