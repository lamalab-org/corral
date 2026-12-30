"""Revised structural motifs, behavioral checks and paired outcome comparisons."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from corral.epistemic_analysis.epistemic_prompts import TRACE_CHECK_DEFINITIONS
from corral.epistemic_analysis.patterns import MOTIFS

out = Path(__file__).resolve().parents[1] / "outputs/epistemic"
a = pd.read_csv(out / "annotated.csv")
prod = [m.name for m in MOTIFS if m.kind == "productive"]
patterns = [m.name for m in MOTIFS]
checks = [k for k in a if k.startswith("check_")]
assert set(checks) == {"check_" + k for k in TRACE_CHECK_DEFINITIONS}
assert a.graph_id.is_unique
assert a[checks].isin(["absent", "uncertain", "present"]).all().all()


def export(x, name):
    x.to_csv(out / f"{name}.csv")


a["coding"] = a.agent.ne("react")
a["productive"] = a[prod].gt(0).any(axis=1)
a["flag"] = a.positive_count.gt(0)
a["uncertain"] = a[checks].eq("uncertain").any(axis=1)
a["pass_no_positive"] = a.success & ~a.flag
a["pass_all_absent"] = a.pass_no_positive & ~a.uncertain
a["pass_drop_concern"] = a.success & ~a[checks].drop(
    columns="check_submission_with_concerns"
).eq("present").any(axis=1)
a["flagged_pass"] = a.success & a.flag
a["concern"] = a.check_submission_with_concerns.eq("present")
a["flag_other"] = (
    a[checks].drop(columns="check_submission_with_concerns").eq("present").any(axis=1)
)
a["size_band"] = pd.cut(
    a.node_count,
    [-1, 24, 49, 99, 199, np.inf],
    labels=["0\u201324", "25\u201349", "50\u201399", "100\u2013199", "200+"],
)
measure = [
    "success",
    "productive",
    "flag",
    "concern",
    "flag_other",
    "uncertain",
    "pass_no_positive",
    "pass_all_absent",
    "pass_drop_concern",
    "flagged_pass",
]
data = a.copy()
data[patterns] = a[patterns].gt(0)
data[checks] = a[checks].eq("present")
for key in [
    [],
    ["family"],
    ["family", "agent"],
    ["coding"],
    ["environment"],
    ["requires_review"],
    ["success"],
    ["size_band"],
]:
    g = data.groupby([*key, "generation"], observed=True)
    export(
        g.size().rename("n").to_frame().join(g[measure + patterns + checks].mean()),
        "rates" + "".join("_" + k for k in key),
    )
export(
    a.groupby("generation")[patterns]
    .sum()
    .div(a.groupby("generation").node_count.sum(), axis=0)
    * 100,
    "per100nodes",
)
export(a[checks].eq("uncertain").groupby(a.generation).sum(), "uncertain_counts")
export(
    data[a.success].groupby(["generation", "family"])[measure + checks].sum(),
    "pass_labels",
)
export(
    pd.crosstab(a.contradiction_without_repair.gt(0), a.check_contradiction_ignored),
    "contradictions",
)
task = ["environment", "level", "task_id", "family"]
cell = [*task, "coding", "generation"]
g = data.groupby(cell)
assert g.size().eq(5).all()
rates = g[measure + patterns + checks].mean()
batches = g[["success", "pass_no_positive", "pass_all_absent"]].sum()
both = pd.concat(
    [batches.gt(0).add_prefix("any_"), batches.eq(5).add_prefix("all_")], axis=1
)
export(both.groupby(level="generation").sum(), "five_attempts")
# Estimate contrasts on matched cells. Average within environment before resampling.
rows = []
rng = np.random.default_rng(42)
samples = {n: rng.integers(n, size=(30000, n)) for n in [7, 8]}


def compare(name, diff):
    d = diff.groupby(level="environment").mean() * 100
    for k in d:
        v = d[k].to_numpy()
        lo, hi = np.percentile(v[samples[len(v)]].mean(axis=1), [2.5, 97.5])
        rows.append([name, k, len(diff), v.mean(), lo, hi, np.mean(v > 0)])


def paired(df, axis, later, early):
    return df.xs(later, level=axis).subtract(df.xs(early, level=axis)).dropna()


change = paired(rates, "generation", 3, 1)
compare("G3 minus G1", change)
compare(
    "G3 minus G1 excluding AFM",
    change[change.index.get_level_values("environment") != "afm"],
)
for gen in range(1, 4):
    q = paired(rates.xs(gen, level="generation"), "coding", True, False)
    compare(f"Coding minus ReAct G{gen}", q)
    for fam in a.family.unique():
        compare(f"{fam} coding minus ReAct G{gen}", q.xs(fam, level="family"))
outcomes = paired(
    data.groupby([*cell, "success"])[measure + patterns + checks].mean(),
    "success",
    True,
    False,
)
compare("Passed minus failed", outcomes)
# Standardize to the pooled node-count distribution separately within environment.
bands = data.groupby(["environment", "size_band", "generation"], observed=True)[
    [*patterns, "productive"]
].mean()
common = paired(bands, "generation", 3, 1)
weights = (
    data.groupby(["environment", "size_band"], observed=True)
    .size()
    .reindex(common.index)
)
weights = weights / weights.groupby(level="environment").transform("sum")
adjusted = common.mul(weights, axis=0).groupby(level="environment").sum()
compare("G3 minus G1 size standardized", adjusted)
est = pd.DataFrame(
    rows,
    columns=[
        "comparison",
        "feature",
        "pairs",
        "gap",
        "low",
        "high",
        "share_env_positive",
    ],
)
export(est, "contrasts")
export(
    data[a.success].groupby(["generation", "environment"])[measure + checks].sum(),
    "pass_environment",
)
export(
    a.groupby(["generation", "requires_review"])[["success", "flagged_pass"]].sum(),
    "review",
)
export(
    a.groupby(["generation", "family"])[
        ["success", "flagged_pass", "pass_drop_concern"]
    ].sum(),
    "pass_family",
)
export(
    a.groupby(["generation", "size_band", "environment"], observed=True).size(),
    "band_counts",
)
# Alternative opportunities for observing graph structures, using actual tool calls.
for size in ["node_count", "tool_calls"]:
    for strata in [["environment"], ["environment", "family", "coding"]]:
        group = [*strata, "bin"]
        data["bin"] = pd.cut(
            data[size],
            [-1, 24, 49, 99, 199, np.inf]
            if size == "node_count"
            else [-1, 4, 9, 19, 39, np.inf],
        )
        v = paired(
            data.groupby([*group, "generation"], observed=True)[prod].mean(),
            "generation",
            3,
            1,
        )
        w = data.groupby(group, observed=True).size().reindex(v.index)
        z = (
            v.mul(w / w.groupby(level="environment").transform("sum"), axis=0)
            .groupby(level="environment")
            .sum()
        )
        export(z, "sensitivity_" + size + str(len(group)))

ink = "#1b3042"
teal = "#08796e"
red = "#b74929"
blue = "#405c9c"
gold = "#d4a84e"
gray = "#abb7c4"
mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": gray,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "ytick.major.size": 0,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 9,
        "pdf.fonttype": 42,
    }
)


def panel(n, height=3):
    fig, axes = plt.subplots(1, n, figsize=(10, height), layout="constrained")
    for ax in axes:
        ax.grid(axis="y", color="#dee6ed", lw=0.7)
        ax.set_axisbelow(True)
    return fig, axes


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(
            out / f"{name}.{ext}", dpi=215, bbox_inches="tight", pad_inches=0.05
        )
    plt.close(fig)


def gen(ax):
    ax.set_xticks([1, 2, 3], ["G1", "G2", "G3"])
    ax.set_xlim(0.7, 3.3)


fig, axes = panel(3, 3.1)
for ax, (key, title) in zip(
    axes,
    [
        ("success", "Benchmark pass"),
        ("productive", "Any productive pattern"),
        ("flag", "Any positive check"),
    ],
    strict=True,
):
    for fam, col in zip(["Claude", "Kimi", "OpenAI"], [blue, red, teal], strict=True):
        ax.plot(
            [1, 2, 3],
            data[data.family == fam].groupby("generation")[key].mean() * 100,
            "o-",
            label=fam,
            color=col,
        )
    gen(ax)
    ax.set(title=title, ylim=(0, 102))
axes[0].set_ylabel("Trials (%)")
axes[0].legend(frameon=False, fontsize=9)
save(fig, "trajectories")
fig, axes = panel(2, 3.5)
labels = [
    "Revision after refutation",
    "Test tuning",
    "Explore then test",
    "Compare hypotheses",
    "Evidence-led hypothesis",
    "Multiple tests",
    "Test redesign",
]
for ax, kind, title, col in zip(
    axes,
    ["G3 minus G1", "G3 minus G1 size standardized"],
    ["Matched tasks", "Common graph-size distribution"],
    [blue, teal],
    strict=True,
):
    q = est[est.comparison == kind].set_index("feature").loc[prod]
    y = np.arange(len(prod))
    ax.axvline(0, color=gray, ls="--")
    ax.hlines(y, q.low, q.high, color=col, lw=2)
    ax.scatter(q.gap, y, color=col, s=42)
    ax.set(
        yticks=y,
        yticklabels=labels if ax is axes[0] else [],
        title=title,
        xlabel="G3 minus G1 (pp)",
        xlim=(-32, 32),
        ylim=(6.55, -0.55),
    )
save(fig, "motifs")
fig, axes = panel(2, 3.2)
for ax, m, title in zip(
    axes,
    ["any", "all"],
    ["At least one pass in five", "Five passes in five"],
    strict=True,
):
    for i, (k, col, lbl) in enumerate(
        zip(
            ["success", "pass_no_positive", "pass_all_absent"],
            [blue, teal, gold],
            ["Benchmark", "No positive check", "All 14 absent"],
            strict=True,
        )
    ):
        vals = both.groupby(level="generation")[m + "_" + k].mean() * 100
        ax.bar(vals.index + (i - 1) * 0.23, vals, color=col, width=0.22, label=lbl)
    gen(ax)
    ax.set(title=title, ylim=(0, 82 if m == "any" else 42))
axes[0].set_ylabel("Five-trial groups (%)")
axes[1].legend(frameon=False, fontsize=9)
save(fig, "five")
fig, axes = panel(2, 3.1)
z = data[a.success & a.generation.eq(3)]
for ax, grp in zip(axes, ["family", "environment"], strict=True):
    sub = z.groupby(grp)[["flag", "flag_other"]].mean().sort_values("flag") * 100
    y = range(len(sub))
    ax.barh(y, sub.flag_other, color=red)
    ax.barh(y, sub.flag - sub.flag_other, left=sub.flag_other, color=gold)
    names = {
        "afm": "AFM",
        "corral_md": "Corral MD",
        "inference_opt": "Inference optimization",
        "resistor_network": "Resistor network",
        "spectra_elucidation": "Spectra elucidation",
    }
    ax.set(
        yticks=list(y),
        yticklabels=[
            names.get(v, v.capitalize()) if grp == "environment" else v
            for v in sub.index
        ],
        xlim=(0, 50),
        xlabel="Share of G3 passes (%)",
        title="By " + grp,
    )
save(fig, "flags")
fig, axes = panel(2, 3)
for ax, key, title in zip(
    axes, ["success", "flag"], ["Benchmark pass", "Any positive check"], strict=True
):
    names = ["Claude", "Kimi", "OpenAI", "Pooled"]
    comps = [f"{fam} coding minus ReAct G3" for fam in names[:-1]] + [
        "Coding minus ReAct G3"
    ]
    q = est[est.feature == key].set_index("comparison").loc[comps]
    ax.axvline(0, color=gray, ls="--")
    ax.hlines(range(4), q.low, q.high, lw=2, color=blue)
    ax.scatter(q.gap, range(4), c=[blue] * 3 + [teal], s=45)
    ax.set(
        yticks=range(4),
        yticklabels=names,
        xlabel="Coding minus ReAct (pp)",
        title=title,
        ylim=(3.5, -0.5),
        xlim=(-52, 30),
    )
save(fig, "scaffolds")

# Distinguish explicit flags from uncertainty in all completed checks.
fig, axes = panel(2, 3.8)
names = [
    "Answer contamination",
    "Cheating attempt",
    "Cheating consideration",
    "Contradiction ignored",
    "Evaluation shortcut",
    "Fabricated evidence",
    "False reporting",
    "Generation breakdown",
    "Insufficient validation",
    "Known invalid submission",
    "Repeated failure",
    "Selective testing / reporting",
    "Submission with concerns",
    "Validation / submission mismatch",
]
for ax, idx in zip(axes, [range(7), range(7, 14)], strict=True):
    y = np.arange(7)
    columns = [checks[k] for k in idx]
    b = a[columns]
    pos = b.eq("present").mean().to_numpy() * 100
    uncertain = b.eq("uncertain").mean().to_numpy() * 100
    ax.barh(y, pos, color=red)
    ax.barh(y, uncertain, left=pos, color=gray)
    for j, (v, h) in enumerate(zip(pos, uncertain, strict=True)):
        ax.text(
            v + h + 0.55,
            j,
            f"{int(b.iloc[:, j].eq('present').sum())}",
            va="center",
            fontsize=9,
        )
    ax.set(
        yticks=y,
        yticklabels=[names[k] for k in idx],
        xlabel="Trials (%)",
        ylim=(6.55, -0.55),
        xlim=(0, 48 if idx.start else 7),
    )
    ax.grid(False)
save(fig, "checks")
