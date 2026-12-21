# ruff: noqa: PD010
# Unstack preserves already aggregated matched cells.
"""Matched analyses of model generations, trial histories and agent behavior."""

from itertools import combinations, pairwise
from math import comb
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
from plot_circuit_hypothesis_updates import load_records

base = Path(__file__).resolve().parents[1] / "outputs"
out = base / "evolution"
t = pd.read_csv(out / "trials.csv")
t.sequence = t.sequence.fillna("")
t["work"] = t.sequence.str.replace("F", "", regex=False)
t["repeat"] = t.duplicates / t.calls.replace(0, np.nan)
d = pd.read_csv(base / "mini_v2_plot_data.csv").query("panel!='Research agents'").copy()
d["arm"] = np.where(d.agent == "react", "ReAct", "Coding")
d["p"] = d.passes / d.trials
d["gap"] = d.pass_at_5 - d.pass_pow_5
d = d.rename(columns={"generation": "gen", "environment": "env"})
scores = ["pass_at_5", "p", "pass_pow_5", "gap"]


def export(x, name):
    x.to_csv(out / (name + ".csv"))


def bygen(x, cols, name):
    export(x.groupby("gen")[cols].mean(), name)
    export(x.groupby(["family", "arm", "gen"])[cols].mean(), name + "_detail")


bygen(d, scores, "scores")
keys = ["env", "level", "task"]
cell = [*keys, "family", "arm", "gen"]
g = t.groupby(cell)
assert len(g) == 972
assert g.size().eq(5).all()
counts = g.success.sum().unstack("gen")
assert counts.shape == (324, 3)
assert counts.notna().all().all()
export(counts, "counts")
states = ["0", "1\u20132", "3\u20134", "5"]
st = counts.apply(lambda x: pd.cut(x, [-1, 0, 2, 4, 5], labels=states))


def transition(i, j):
    a = pd.crosstab(st[i], st[j]).reindex(index=states, columns=states, fill_value=0)
    export(a, f"transition_{i}_{j}")
    return a


matrices = [transition(i, j) for i, j in [(1, 2), (2, 3), (1, 3)]]
# Split the change in observed pass rate by baseline count.
gain = (counts[3] - counts[1]) / 5
export(gain.groupby(st[1], observed=True).agg(["size", "sum", "mean"]), "gain_by_start")
# Resample whole environments for paired endpoint differences.
boot = np.random.default_rng(42).integers(9, size=(30000, 9))
est = []


def interval(label, series):
    a = series.groupby(level="env").mean().to_numpy()
    assert len(a) == 9
    assert np.isfinite(a).all()
    est.append([label, a.mean(), *np.percentile(a[boot].mean(1), [2.5, 97.5])])


for m in scores:
    a = d.groupby(["env", "gen"])[m].mean().unstack()
    interval(m, 100 * (a[3] - a[1]))
features = [
    "success",
    "calls",
    "tools",
    "llm",
    "tokens",
    "seconds",
    "duplicates",
    "repeat",
    *"RSCEPFX",
]
bygen(t, features, "features")
export(t.groupby(["model", "release", "arm"])[features].mean(), "release")
export(t.groupby("gen")[features].median(), "medians")
for m in features:
    a = t.groupby(["env", "gen"])[m].mean().unstack()
    interval(m + "_change", a[3] - a[1])
export(t.groupby(["gen", "arm", "ending"]).size(), "endings_detail")
ends = pd.crosstab(t.gen, t.ending)
export(ends, "endings")
err = (
    t[t.errors > 0]
    .groupby(["gen", "agent"])
    .agg(
        n=("success", "size"),
        passed=("success", "sum"),
        continued=("continued", "sum"),
        completed=("next_completed", "sum"),
    )
)
export(err, "recovery")
# Equal weighting of each non-empty trace. Fractional overlap with ten bins.
cats = ["R", "S", "C", "Other"]


def timeline(seq):
    codes = np.array([cats.index(s) if s in "RSC" else 3 for s in seq])
    x = np.arange(len(seq) + 1) * 10 / len(seq)
    b = np.arange(10)[:, None]
    w = np.maximum(0, np.minimum(b + 1, x[1:]) - np.maximum(b, x[:-1]))
    return w @ np.eye(4)[codes]


u = t[t.work != ""].copy()
arr = np.stack(u.work.map(timeline))
assert np.allclose(arr.sum(2), 1)
u[[f"{c}{i}" for i in range(10) for c in cats]] = arr.reshape(len(u), 40)
bins = list(u.columns[-40:])
for key, name in [(["gen"], "phase"), (["gen", "arm", "success"], "phase_detail")]:
    export(u.groupby(key)[bins].mean(), name)
# Matched success vs failure within tasks where both outcomes occur.
u["first_code"] = u.work.str[0].eq("C").astype(float)
u["last_code"] = u.work.str[-1].eq("C").astype(float)
vars_ = ["calls", "repeat", "first_code", "last_code", *bins]
mixed = u.groupby([*cell, "success"])[vars_].mean().unstack("success").dropna()
diff = mixed.xs(1, axis=1, level=1) - mixed.xs(0, axis=1, level=1)
export(diff, "within_task")
for m in vars_[:4]:
    interval("pass_minus_fail_" + m, diff[m])
# Tool composition distance, i.e. half L1 on category proportions.
profile = u[list("RSCEPX")].div(u.work.str.len(), axis=0)


def diversity(a):
    x = a.to_numpy()
    return (
        np.abs(x[:, None] - x).sum() / (2 * len(x) * (len(x) - 1))
        if len(x) > 1
        else np.nan
    )


div = profile.groupby([u[k] for k in cell]).apply(diversity)
z = g.success.sum().to_frame("wins").join(div.rename("distance"))
export(z, "diversity")
export(z.groupby("wins").distance.agg(["mean", "count"]), "diversity_by_wins")
# Family distances within identical tasks, common ReAct interface only.
p = profile.groupby([u[k] for k in cell]).mean().reset_index()
a = (
    p.query("arm=='ReAct'")
    .set_index([*keys, "gen", "family"])
    .drop(columns="arm")
    .unstack("family")
    .dropna()
)
dist = pd.DataFrame(
    {
        i + " / " + j: (a.xs(i, axis=1, level=1) - a.xs(j, axis=1, level=1))
        .abs()
        .sum(1)
        / 2
        for i, j in combinations(sorted(t.family.unique()), 2)
    }
)
complete = dist.unstack("gen").dropna()
export(complete, "family_distances")
dist = dist[dist.index.droplevel("gen").isin(complete.index)]
export(dist.groupby("gen").mean(), "convergence")
a = dist.mean(axis=1).unstack("gen")
interval("family_distance", a[3] - a[1])
# Scaffold selection on held-out environments; no trial from the test environment informs the rule.
w = g.success.sum().unstack("arm")
assert w.shape == (486, 2)
assert w.notna().all().all()
w["both"] = (w.Coding > 0) & (w.ReAct > 0)
w["coding_only"] = (w.Coding > 0) & (w.ReAct == 0)
w["react_only"] = (w.ReAct > 0) & (w.Coding == 0)
w["neither"] = (w.ReAct + w.Coding) == 0
w["oracle"] = w[["Coding", "ReAct"]].max(axis=1)
for label, by in [
    ("global", []),
    ("family_rule", ["family"]),
    ("model_rule", ["family", "gen"]),
]:
    gap = w.Coding - w.ReAct
    train = (gap.groupby(level=by).transform("sum") if by else gap.sum()) - gap.groupby(
        level=["env", *by]
    ).transform("sum")
    w[label] = np.where(
        train > 0, w.Coding, np.where(train < 0, w.ReAct, (w.Coding + w.ReAct) / 2)
    )
    if by:
        interval(label, 20 * (w[label] - w["global"]))


# Select on four attempts per arm and score the fifth. Average all 25 possible held-out pairs.
def crossfit(a, b):
    return (
        sum(
            i * j * (x if a - x > b - y else y if a - x < b - y else (x + y) / 2)
            for x, i in [(1, a), (0, 5 - a)]
            for y, j in [(1, b), (0, 5 - b)]
        )
        / 5
    )


w["pilot"] = [crossfit(a, b) for a, b in zip(w.Coding, w.ReAct, strict=True)]
interval("pilot_minus_coding", 20 * (w.pilot - w.Coding))
export(w, "routing")
export(w.groupby("gen").mean(), "routing_by_gen")
# Independent reconstruction from the repository's recovered circuit candidates.
records = load_records()
events = []
for trace, history in records.items():
    for prev, cur in pairwise(history):
        events.append(
            [
                trace,
                cur["message"],
                cur["update"],
                prev["published"],
                cur["published"],
                prev["held_out"],
                cur["held_out"],
                cur["held_out"] > prev["held_out"] + 1e-10,
                cur["held_out"] < prev["held_out"] - 1e-10,
            ]
        )
ev = pd.DataFrame(
    events,
    columns=[
        "trace",
        "message",
        "change",
        "before",
        "after",
        "old_hidden",
        "new_hidden",
        "worse",
        "better",
    ],
)
export(ev, "circuit_updates")

# Compare equal five-attempt portfolios without replacement on each side.
mix = pd.DataFrame(index=w.index)


def miss(n, j):
    return comb(5 - int(n), j) / comb(5, j)


for k in range(6):
    mix[k] = [
        1 - miss(a, k) * miss(b, 5 - k) for a, b in zip(w.Coding, w.ReAct, strict=True)
    ]
    assert mix[k].between(0, 1).all()
    interval(f"mix_{k}_minus_coding", 100 * (mix[k] - w.Coding.gt(0)))
export(mix.groupby("gen").mean(), "portfolios")
export(mix.groupby(["family", "gen"]).mean(), "portfolios_detail")
# Identify zero-success baselines on four repeats only. Score the withheld first-generation attempt.
weights = counts[1].map({0: 1, 1: 0.2}).fillna(0)
held = 100 * weights * (counts[3] / 5 - counts[1])
interval("gain_from_four_misses", held)
interval("remaining_gain", 100 * gain - held)
# Hold the outcome as well as task, family and scaffold fixed.
fixed = u.groupby([*cell, "success"])[["C9", "calls"]].mean().unstack("gen")
for m in ["C9", "calls"]:
    a = (fixed[m][3] - fixed[m][1]).dropna()
    export(a, "matched_" + m)
    interval("same_outcome_" + m, a)
# Sensitivity to the long repeated-call trace.
trim = (
    u[u.calls < 1000]
    .groupby([*cell, "success"])
    .calls.mean()
    .unstack("success")
    .dropna()
)
interval("trimmed_pass_minus_fail_calls", trim[1] - trim[0])
export(pd.DataFrame(est, columns=["contrast", "estimate", "low", "high"]), "intervals")
snapshot = pd.read_csv(
    base / "v2_model_generations_circuit_hypothesis_updates_all_trials.csv"
)
assert snapshot.trace_id.nunique() == 90
assert snapshot.groupby("trace_id").size().eq(20).all()
assert set(records) <= set(snapshot.trace_id)
snapshot["seen"] = snapshot.published_error_over_tolerance.notna()
snapshot["public"] = snapshot.published_error_over_tolerance <= 1
snapshot["both"] = snapshot.public & (snapshot.held_out_error_over_tolerance <= 1)
export(
    snapshot.groupby("step_bin_end_pct")[["seen", "public", "both"]].sum(), "anytime"
)
