"""Common counts for three Mini v2 evidence audits. Keep environments separate."""

import json

import pandas as pd
from analysis.hypothesis_falsification.wetlab import DATA as WETLAB
from analysis.hypothesis_falsification.wetlab.analysis import audited_answers
from analysis.hypothesis_falsification.wetlab.replay.wide_panel import answer_set

from . import DATA, HERE

PRIMARY = {"WetLab": "expanded", "Spectra": "full", "Psyco": "available"}
COLUMNS = [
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


def single_swap(runs):
    """Repeat the audit with just the clear one-cation substitutions."""
    panel = pd.read_csv(WETLAB / "candidates.csv")
    panel = panel[panel.status.eq("clear") & panel.substitution.str.contains(" -> ")]
    ions = panel.set_index(["task_id", "substitution"]).composition.map(
        lambda text: frozenset(json.loads(text)) - {"NO3-", "H+"}
    )
    replay = pd.read_csv(WETLAB / "replay.csv.gz")
    events = replay.merge(
        runs[["execution_id", "task_id"]], on="execution_id", validate="m:1"
    ).join(ions.rename("ions"), on=["task_id", "substitution"], how="inner")
    clock = events.groupby("execution_id").first_difference.agg(["min", "max", "size"])
    subset = runs.set_index("execution_id", verify_integrity=True).copy()
    assert (
        clock["size"]
        .reindex(subset.index)
        .eq(subset.task_id.map(panel.groupby("task_id").size()))
        .all()
    )
    subset["analysis"] = "single_swap"
    subset["evidence"] = "unresolved"
    subset.loc[clock["min"].gt(0), "evidence"] = "unique"
    subset.loc[
        events.loc[events.first_difference.eq(0), "execution_id"], "evidence"
    ] = "ambiguous"
    subset["first_unique"] = clock["max"].where(clock["min"].gt(0))
    subset["post_calls"] = subset.calls - subset.first_unique
    subset["later_batches"] = subset.post_calls

    # Compare an incorrect submission only with assignments of its own ion set.
    answers = subset.loc[subset.passed.eq(0), "answer"].map(
        lambda text: frozenset(answer_set(text))
    )
    same = events[events.ions.eq(events.execution_id.map(answers))]
    subset.loc[answers.index, "comparison"] = "unknown"
    first = same.groupby("execution_id").first_difference.min()
    subset.loc[first[first.gt(0)].index, "comparison"] = "conflict"
    subset.loc[same.loc[same.first_difference.eq(0), "execution_id"], "comparison"] = (
        "compatible"
    )
    return subset.reset_index()[COLUMNS]


def wetlab():
    trials = pd.read_csv(WETLAB / "trials.csv")
    runs = trials[audited_answers(trials)].copy()
    runs["environment"] = "WetLab"
    runs["analysis"] = PRIMARY["WetLab"]
    runs["level"] = "level_" + runs.task_id.str.extract(r"lvl(\d+)", expand=False)
    runs["calls"] = runs.experiments.astype(int)
    # Successful experiments in the audited reports occur in distinct batches.
    runs["later_batches"] = runs.post_calls
    runs["comparison"] = runs.expanded.replace(
        {"no_clear_start": "unknown", "unresolved": "unknown"}
    ).fillna("not_applicable")
    yield runs[COLUMNS]
    yield single_swap(runs)


def inputs():
    yield from wetlab()
    for env in ["Spectra", "Psyco"]:
        frame = pd.read_csv(HERE.parent / env.lower() / "data/trials.csv")
        frame = frame[frame.submitted.eq(1) & frame.evidence.ne("unpaired")].copy()
        frame["environment"] = env
        yield frame[COLUMNS]


def counts(rows):
    resolved = rows[rows.evidence.eq("unique")]
    failures = rows[rows.passed.eq(0)]
    failed = resolved[resolved.passed.eq(0)]
    passed = resolved[resolved.passed.eq(1)]
    checked = failures[failures.comparison.isin(["conflict", "compatible"])]
    return {
        "eligible": len(rows),
        "resolved": len(resolved),
        "failed_resolved": len(failed),
        "later_failed": failed.later_batches.gt(0).sum(),
        "later_failed_conflict": (
            failed.later_batches.gt(0) & failed.comparison.eq("conflict")
        ).sum(),
        "passed_resolved": len(passed),
        "later_passed": passed.later_batches.gt(0).sum(),
        "failed_total": len(failures),
        "checked_failures": len(checked),
        "conflict": checked.comparison.eq("conflict").sum(),
    }


def metrics(env, label, sub):
    out = dict(environment=env, analysis=label, **counts(sub))
    for name, num, den in [
        ("resolution", "resolved", "eligible"),
        ("failure", "failed_resolved", "resolved"),
        ("continuation", "later_failed", "failed_resolved"),
        ("failure_among_continued", "later_failed", None),
        ("continuation_passed", "later_passed", "passed_resolved"),
        ("conflict", "conflict", "checked_failures"),
    ]:
        n = out[den] if den else out["later_passed"] + out["later_failed"]
        out[name + "_pct"] = round(100 * out[num] / n, 1) if n else None
    return out


def main():
    combined = pd.concat(inputs(), ignore_index=True)
    assert not combined.duplicated(["environment", "analysis", "execution_id"]).any()
    mask = combined.evidence.eq("unique")
    assert combined.first_unique.notna().equals(mask)
    assert combined[mask].later_batches.between(0, combined[mask].post_calls).all()
    primary = combined[combined.analysis.eq(combined.environment.map(PRIMARY))].copy()
    for col in ["calls", "first_unique", "post_calls", "later_batches"]:
        primary[col] = primary[col].astype("Int64")
    primary.to_csv(DATA / "trials.csv", index=False)
    all_rows, task_rows, omitted = [], [], []
    for (env, label), group in combined.groupby(
        ["environment", "analysis"], sort=False
    ):
        all_rows.append(metrics(env, label, group))
        if PRIMARY[env] != label:
            continue
        for (level, tid), sub in group.groupby(["level", "task_id"]):
            task_rows.append(dict(level=level, task_id=tid, **metrics(env, label, sub)))
            omitted.append(
                dict(
                    excluded_level=level,
                    excluded_task=tid,
                    **metrics(env, label, group.drop(index=sub.index)),
                )
            )
    summary = pd.DataFrame(all_rows)
    summary.to_csv(DATA / "sensitivity.csv", index=False)
    summary[summary.analysis.eq(summary.environment.map(PRIMARY))].to_csv(
        DATA / "figure_data.csv", index=False
    )
    pd.DataFrame(task_rows).to_csv(DATA / "by_task.csv", index=False)
    pd.DataFrame(omitted).to_csv(DATA / "leave_one_task_out.csv", index=False)


if __name__ == "__main__":
    main()
