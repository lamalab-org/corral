"""Shared denominator definitions for candidate-based evidence audits."""

from statistics import median

import pandas as pd

LABELS = [
    "Incorrect despite panel discrimination",
    "Correct with at least one surviving alternative",
    "Evaluable wrong submissions in conflict",
    "At least three later calls",
    "Later calls distinguish at least one last rival",
    "Later calls alone discriminate the panel",
    "Median call at discrimination",
]


def profile(events, universe, rejected, unknown=None):
    """Apply a set-valued rejection rule to prefixes and to each fresh suffix.

    For statistical comparisons the rule may require a pair of earlier outputs.
    Both later checks start from the post-identification outputs alone.
    """
    if not universe:
        raise ValueError("A panel needs an alternative")
    eliminated = set()
    first = {}
    for step in range(1, len(events) + 1):
        now = rejected(events[:step])
        if not eliminated <= now <= universe:
            raise ValueError("Rejection must be cumulative and limited to the panel")
        first.update(dict.fromkeys(now - eliminated, step))
        eliminated = now
        if universe == eliminated:
            break
    unresolved = (unknown or set()) - eliminated
    survivors = universe - eliminated - unresolved
    row = {
        "calls": len(events),
        "alternatives": len(universe),
        "survivors": len(survivors),
        "unknown": len(unresolved),
        "evidence": "ambiguous"
        if survivors
        else ("unresolved" if unresolved else "unique"),
    }
    if eliminated == universe:
        stop = max(first.values())
        last = {k for k, v in first.items() if v == stop}
        later = events[stop:]
        row.update(
            first_unique=stop,
            post_calls=len(later),
            last_rivals=len(last),
            later_batches=sum(e["batch"] > events[stop - 1]["batch"] for e in later),
        )
        if later:
            fresh = rejected(later)
            row.update(
                rechecked=int(bool(fresh & last)), fresh_full=int(fresh == universe)
            )
    return row, first


def summary(data):
    """No percentage for an empty denominator. Keep coverage separate from failures."""
    full = data.reindex(
        columns=[
            "submitted",
            "passed",
            "evidence",
            "comparison",
            "post_calls",
            "first_unique",
            "rechecked",
            "fresh_full",
            "later_batches",
        ]
    )
    submissions = full[full.submitted.eq(1)]
    unique = submissions[submissions.evidence.eq("unique")]
    correct = submissions[
        submissions.passed.eq(1) & submissions.evidence.isin(["unique", "ambiguous"])
    ]
    wrong = submissions[
        submissions.passed.eq(0)
        & submissions.comparison.isin(["conflict", "compatible"])
    ]
    right = unique[unique.passed.eq(1)]
    continued = right[right.post_calls.gt(0)]
    rows = []
    for label, values in zip(
        LABELS[:-1],
        [
            unique.passed.eq(0),
            correct.evidence.eq("ambiguous"),
            wrong.comparison.eq("conflict"),
            right.post_calls.ge(3),
            continued.rechecked.eq(1),
            continued.fresh_full.eq(1),
        ],
        strict=True,
    ):
        rows.append(
            {
                "finding": label,
                "numerator": int(values.sum()),
                "n": len(values),
                "value": round(100 * values.mean(), 1) if len(values) else None,
                "unit": "%",
            }
        )
    rows.append(
        {
            "finding": LABELS[-1],
            "numerator": None,
            "n": len(right),
            "value": median(right.first_unique) if len(right) else None,
            "unit": "call",
        }
    )
    return rows


def save_tables(data, folder, primary):
    trials = pd.DataFrame(data)
    if trials.duplicated(["analysis", "execution_id"]).any():
        raise ValueError("Duplicate execution in a panel")
    trials.to_csv(folder / "trials.csv", index=False, float_format="%.8g")
    results = []
    coverage = []
    for label, g in trials.groupby("analysis", sort=False):
        for scope, sub in [("all", g), *list(g.groupby(["level", "task_id"]))]:
            name = scope if isinstance(scope, str) else "/".join(scope)
            results.extend(dict(analysis=label, scope=name, **r) for r in summary(sub))
            ordered = sub[sub.evidence.ne("unpaired")]
            sent = ordered[ordered.submitted.eq(1)]
            correct = sent[sent.passed.eq(1)]
            wrong = sent[sent.passed.eq(0)]
            coverage.append(
                {
                    "analysis": label,
                    "scope": name,
                    "attempts": len(sub),
                    "ordered": len(ordered),
                    "submitted": len(sent),
                    "correct": len(correct),
                    "wrong": len(wrong),
                    "unresolved_correct": correct.evidence.eq("unresolved").sum(),
                    "unresolved_wrong": wrong.evidence.eq("unresolved").sum(),
                    "unparseable_wrong": wrong.comparison.eq("unparseable").sum(),
                    "identified": len(sent[sent.evidence.eq("unique")]),
                    "evaluable_wrong": wrong.comparison.isin(
                        ["conflict", "compatible"]
                    ).sum(),
                }
            )
    pd.DataFrame(coverage).to_csv(folder / "coverage.csv", index=False)
    pd.DataFrame(results).to_csv(folder / "by_task.csv", index=False, float_format="%g")
    table = pd.DataFrame(summary(trials[trials.analysis.eq(primary)]))
    if folder.parent.name == "psyco":
        table.loc[2, "finding"] = (
            "Wrong submissions with a disfavoured model component (proxy)"
        )
        table.loc[3, "finding"] = "At least three later computation calls"
        table.loc[6, "unit"] = "computation"
    else:
        table.loc[3, "finding"] = "At least three later spectral acquisitions"
        table.loc[6, "unit"] = "acquisition"
    table.to_csv(folder / "summary.csv", index=False, float_format="%g")
    return trials
