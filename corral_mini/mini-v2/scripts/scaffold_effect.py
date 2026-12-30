"""Run with the repo Python. Rebuilds the paired mini-v2 analysis."""
# Series.unstack preserves the unique matched cells without aggregation.
# ruff: noqa: PD010

import gzip
import json
import lzma
from itertools import product
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parents[1]
out = base / "outputs/scaffold_effect"
out.mkdir(exist_ok=True)
d = pd.read_csv(base / "outputs/mini_v2_plot_data.csv")
d["score"] = d.passes / d.trials
d["errors"] = d.error_trials / d.trials
d["tier"] = d.groupby("environment")["level"].transform(
    lambda x: np.where(x == x.min(), "Lower", "Higher")
)
tasks = {}
noise = []
for row in d.itertuples():
    path = base.parents[1] / row.report_file
    with (gzip.open if path.suffix == ".gz" else lzma.open)(path) as f:
        results = json.load(f)["task_results"]
    key = row.environment, row.level
    assert tasks.setdefault(key, set(results)) == set(results), row.run_id
    y = np.array([[t["success"] for t in r["trials"]] for r in results.values()], float)
    assert y.shape == (3, 5), row.run_id
    assert y.sum() == row.passes, row.run_id
    noise.append(y.var(axis=1, ddof=1).sum() / 45)
d["noise"] = noise
d.to_csv(out / "verified.csv", index=False)

# Pair before aggregation. Each environment contributes both tiers together.
models = d.sort_values(["family", "generation"]).model_label.unique()
metrics = ["score", "pass_at_5", "pass_pow_5", "errors", "noise"]
idx = ["family", "model_label", "environment_label", "tier", "level"]
a = d[d.panel == "Native agents"].set_index(idx)[metrics]
b = d[d.panel == "ReAct"].set_index(idx)[metrics].reindex(a.index)
assert len(a) == 162
assert a.index.is_unique
assert not b.isna().any().any()
delta = (a - b) * 100
delta["noise"] = (a.noise + b.noise) * 10000
delta.join(a.score.rename("native")).join(b.score.rename("react")).to_csv(
    out / "pairs.csv"
)
rng = np.random.default_rng(42)
samples = rng.integers(9, size=(30000, 9))
rows = []


def summarize(label, frame):
    env = frame.groupby("environment_label").score.mean().to_numpy()
    lo, hi = np.percentile(env[samples].mean(axis=1), [2.5, 97.5])
    loo = (env.sum() - env) / 8
    rows.append(
        [
            label,
            100 * b.loc[frame.index].score.mean(),
            100 * a.loc[frame.index].score.mean(),
            *frame[metrics[:-1]].mean(),
            lo,
            hi,
            loo.min(),
            loo.max(),
        ]
    )


summarize("Overall", delta)
for key in ["family", "tier", "model_label"]:
    for name, group in delta.groupby(level=key):
        summarize(name, group)
summary = pd.DataFrame(
    rows,
    columns=[
        "group",
        "ReAct",
        "Native",
        "gap",
        "at5_gap",
        "pow5_gap",
        "error_gap",
        "low",
        "high",
        "loo_min",
        "loo_max",
    ],
).set_index("group")
summary.to_csv(out / "effects.csv")

# Orthogonal projections onto the seven nonconstant factorial subspaces.
Y = np.stack(
    [
        x.score.unstack(["environment_label", "tier", "level"]).to_numpy()
        for x in (b, a)
    ],
    axis=-1,
)
parts = {}
for mask in product([False, True], repeat=3):
    if not any(mask):
        continue
    z = Y.copy()
    dof = 1
    for axis, keep in enumerate(mask):
        avg = z.mean(axis=axis, keepdims=True)
        z = z - avg if keep else avg
        if keep:
            dof *= Y.shape[axis] - 1
    name = " \u00d7 ".join(np.array(["Model", "Setting", "Scaffold"])[list(mask)])
    # Balanced projections have constant diagonal df/N, even with unequal cell noise.
    parts[name] = [dof, (z * z).mean(), dof / Y.size * delta.noise.mean() / 20000]
v = pd.DataFrame.from_dict(
    parts, orient="index", columns=["df", "variance", "sampling"]
)
assert np.isclose(v.variance.sum(), Y.var())
v["percent"] = 100 * v.variance / Y.var()
v["adjusted_percent"] = (
    100 * (v.variance - v.sampling) / (v.variance - v.sampling).sum()
)
v.to_csv(out / "variance.csv")
research = d[(d.model_label == "Opus 4.7") & (d.environment != "afm")]
assert research.groupby(idx).agent.nunique().eq(4).sum() == 16
r = research.groupby("agent")[metrics[:-1]].mean() * 100
r.to_csv(out / "research.csv")


def contrast(key, first, second):
    table = delta.score.groupby([key, "environment_label"]).mean().unstack()
    diff = (table.loc[first] - table.loc[second]).to_numpy()
    return [diff.mean(), *np.percentile(diff[samples].mean(1), [2.5, 97.5])]


contrasts = pd.DataFrame(
    {
        f"{x} minus {y}": contrast(k, x, y)
        for k, x, y in [
            ("tier", "Lower", "Higher"),
            ("family", "Claude", "Kimi"),
            ("family", "Claude", "OpenAI"),
            ("family", "OpenAI", "Kimi"),
        ]
    },
    index=["gap", "low", "high"],
).T
contrasts.to_csv(out / "contrasts.csv")

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "font.size": 10,
        "text.color": "#182e40",
    }
)


def save(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.7), layout="constrained")
labels = ["Overall", "Claude", "Kimi", "OpenAI", "Lower", "Higher"]
pos = [6, 4.7, 3.7, 2.7, 1.3, 0.3]
ax.axvline(0, color="#82919a", ls="--")
for i, label in zip(pos, labels, strict=True):
    q = summary.loc[label]
    ax.plot([q.low, q.high], [i, i], lw=3, color="#94b7c5")
    ax.scatter(q.gap, i, color="#124966", s=65, zorder=3)
    ax.text(12, i, f"{q.gap:+.1f}", va="center", weight="bold")
ax.set(
    yticks=pos,
    yticklabels=labels,
    ylim=(-0.4, 6.7),
    xlim=(-7, 15),
    xlabel="Native minus ReAct  (percentage points)",
)
ax.set_title("Pass@1 by family and level", loc="left", weight="bold", pad=16)
ax.tick_params(axis="y", length=0)
w = v.sort_values("percent", ascending=False)
for i, (label, q) in enumerate(w.iterrows()):
    color = "#ae4b22" if "Scaffold" in label else "#356880"
    bx.barh(i, q.percent, color=color, height=0.34)
    bx.text(0, i - 0.27, label, va="bottom")
    bx.text(q.percent + 0.45, i, f"{q.percent:.2f}%", va="center", color=color)
bx.set(
    yticks=[],
    ylim=(6.55, -0.95),
    xlim=(0, 42),
    xlabel="Share of observed score variance (%)",
)
bx.set_title("Variance across 324 run scores", loc="left", weight="bold", pad=16)
fig.supxlabel(
    "Intervals resample nine environments (95%).    Setting = environment and level.    Orange terms involve scaffold.",
    fontsize=10,
)
save(fig, "overview")

fig, axes = plt.subplots(2, 1, figsize=(12, 8), layout="constrained")
for ax, tier in zip(axes, ["Lower", "Higher"], strict=True):
    h = (
        delta.score.xs(tier, level="tier")
        .droplevel(["family", "level"])
        .unstack("environment_label")
        .loc[models]
    )
    lim = abs(delta.score).max()
    im = ax.imshow(h, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(9), [s.replace(" ", "\n") for s in h.columns])
    ax.set_yticks(range(9), models)
    ax.tick_params(length=0, pad=6)
    for i, j in np.ndindex(h.shape):
        val = h.iloc[i, j]
        ax.text(
            j,
            i,
            f"{val:+.1f}" if val else "·",
            ha="center",
            va="center",
            color="white" if abs(val) > 0.56 * lim else "#162e40",
        )
    for y in [2.5, 5.5]:
        ax.axhline(y, color="#84909b", lw=0.8)
    ax.set_title(tier + " level", loc="left", weight="bold")
fig.colorbar(im, ax=axes, label="Native minus ReAct (pp)", shrink=0.8)
fig.suptitle("Pass@1 differences by model and setting", weight="bold", fontsize=16)
fig.supxlabel(
    "Blue favors the family's coding scaffold. Red favors ReAct. Dots mark ties. Each score uses 15 attempts.",
    fontsize=10,
)
save(fig, "settings")
