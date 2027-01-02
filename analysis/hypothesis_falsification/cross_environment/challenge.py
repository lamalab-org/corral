"""When could the audit first challenge the eventual incorrect submission?"""

from math import sqrt
from statistics import NormalDist

import pandas as pd
from analysis.hypothesis_falsification.psyco import DATA as PSYCO
from analysis.hypothesis_falsification.spectra import DATA as SPECTRA
from analysis.hypothesis_falsification.wetlab import DATA as WETLAB

from . import DATA
from .analysis import counts
from .psyco_checks import observations

ID = "execution_id"
RATES = {
    "a": ("resolved", "eligible"),
    "b": ("failed_resolved", "resolved"),
    "c1": ("after_one", "conflict"),
    "c3": ("after_three", "conflict"),
    "d": ("conflict", "checked_failures"),
}


def wilson(successes, n):
    """Two-sided 95% Wilson score interval for a submission-level proportion."""
    if not n:
        return float("nan"), float("nan")
    assert 0 <= successes <= n
    z = NormalDist().inv_cdf(0.975)
    centre = (successes + z**2 / 2) / (n + z**2)
    radius = z * sqrt(successes * (1 - successes / n) + z**2 / 4) / (n + z**2)
    return (
        0 if not successes else centre - radius,
        1 if successes == n else centre + radius,
    )


def wetlab(subset):
    checks = pd.read_csv(WETLAB / "answer_permutations.csv")
    clear = checks[
        checks[ID].isin(subset.index) & checks.status.ne("initial_precipitate")
    ]
    assert clear.status.eq("different").all()
    assert clear.first_difference.gt(0).all()
    # The answer specifies ion identities only. All clear assignments must disagree.
    first = clear.groupby(ID).first_difference.max()
    for eid, row in subset.iterrows():
        yield (
            eid,
            int(first.loc[eid]),
            list(range(1, int(row.calls) + 1)),
            "mixture_replay",
        )


def spectra(subset):
    runs = pd.read_csv(SPECTRA / "trials.csv").query('analysis=="full"').set_index(ID)
    obs = pd.read_csv(SPECTRA / "observations.csv").groupby(ID).batch.apply(list)
    replay = pd.read_csv(SPECTRA / "replay.csv.gz")
    for eid, group in replay.groupby(ID):
        if eid not in subset.index:
            continue
        answer = runs.loc[eid, "submitted_candidate"]
        first = group.loc[group.candidate.eq(answer), "first_difference"].item()
        yield eid, first, obs[eid], "pooled_predictions"


def psyco(subset):
    pairs = pd.read_csv(PSYCO / "model_comparisons.csv").groupby(ID).loss.sum()
    for eid, events, compare in observations(subset):
        batches = [event["batch"] for event in events]
        steps = []
        for i in range(1, len(events) + 1):
            compared = compare(events[:i])
            defeated = [c for c in compared if c["loss"]]
            if defeated:
                steps.append((i, "+".join(sorted({c["source"] for c in defeated}))))
        # Check the final prefix against the independent full-trace audit.
        assert len(defeated) == pairs[eid]
        assert len(steps) == len(events) - steps[0][0] + 1
        yield eid, steps[0][0], batches, steps[0][1]


def reconstruct(trials):
    bad = trials[trials.passed.eq(0) & trials.comparison.eq("conflict")].copy()
    results = {}
    for env, reader in [("WetLab", wetlab), ("Spectra", spectra), ("Psyco", psyco)]:
        subset = bad[bad.environment.eq(env)]
        for eid, first, batches, source in reader(subset):
            assert eid not in results
            assert len(batches) == int(subset.loc[eid, "calls"])
            assert 1 <= first <= len(batches)
            assert batches == sorted(batches)
            cutoff = batches[first - 1]
            later = [b for b in batches if b > cutoff]
            results[eid] = {
                "first_challenge": first,
                "source": source,
                "subsequent_calls": len(later),
                "subsequent_batches": len(set(later)),
            }
    assert set(results) == set(bad.index)
    return bad.join(pd.DataFrame.from_dict(results, orient="index"))


def summary(group):
    later = group.subsequent_calls.dropna()
    row = counts(group)
    assert row["conflict"] == len(later)
    return dict(
        **row,
        after_one=later.ge(1).sum(),
        after_three=later.ge(3).sum(),
        median_later=later.median(),
        mean_later=later.mean(),
        q25_later=later.quantile(0.25),
        q75_later=later.quantile(0.75),
    )


def main():
    trials = pd.read_csv(DATA / "trials.csv").set_index(ID, verify_integrity=True)
    records = reconstruct(trials)
    records.to_csv(DATA / "first_challenge.csv")
    trials = trials.join(records.subsequent_calls)
    stats, task_counts, ranges = [], [], []
    for env, group in trials.groupby("environment", sort=False):
        totals = summary(group)
        stats.append(dict(environment=env, **totals))
        omitted = []
        for (level, tid), sub in group.groupby(["level", "task_id"]):
            task_counts.append(
                dict(environment=env, level=level, task_id=tid, **summary(sub))
            )
            omitted.append(summary(group.drop(index=sub.index)))
        for panel, (num, den) in RATES.items():
            n, d = totals[num], totals[den]
            low, high = wilson(n, d)
            proportions = [r[num] / r[den] for r in omitted if r[den]]
            ranges.append(
                {
                    "environment": env,
                    "panel": panel,
                    "metric": num,
                    "numerator": n,
                    "denominator": d,
                    "estimate": n / d,
                    "wilson_low": low,
                    "wilson_high": high,
                    "omit_low": min(proportions),
                    "omit_high": max(proportions),
                }
            )
    pd.DataFrame(stats).to_csv(DATA / "challenge_summary.csv", index=False)
    pd.DataFrame(task_counts).to_csv(DATA / "challenge_by_task.csv", index=False)
    pd.DataFrame(ranges).to_csv(
        DATA / "intervals.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    main()
