"""Render manuscript figures from the evolution analysis tables."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import DateFormatter, MonthLocator
from matplotlib.patches import Patch

out = Path(__file__).resolve().parents[1] / "outputs/evolution"


def read(name):
    return pd.read_csv(out / (name + ".csv"))


ink = "#17354b"
teal = "#087d74"
red = "#bd502b"
blue = "#4266a7"
gold = "#deb05c"
gray = "#a3afbf"
colors = [blue, red, teal]
families = ["Claude", "Kimi", "OpenAI"]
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


def save(fig, name):
    for suffix in ["png", "pdf"]:
        fig.savefig(
            out / f"{name}.{suffix}", bbox_inches="tight", dpi=215, pad_inches=0.06
        )
    plt.close(fig)


def panel(n, height=3):
    fig, axes = plt.subplots(1, n, figsize=(10, height), layout="constrained")
    for ax in axes:
        ax.grid(axis="y", color="#dee6ed", lw=0.7)
        ax.set_axisbelow(True)
    return fig, axes


def generations(ax):
    ax.set_xticks([1, 2, 3], ["G1", "G2", "G3"])
    ax.set_xlim(0.7, 3.3)


d = read("scores_detail")
fig, axes = panel(3, 3.1)
for ax, fam in zip(axes, families, strict=True):
    for arm, col, marker in [("ReAct", blue, "o"), ("Coding", red, "s")]:
        a = d[(d.family == fam) & (d.arm == arm)]
        x, y = a.pass_at_5.to_numpy() * 100, a.pass_pow_5.to_numpy() * 100
        ax.plot(x, y, "-", lw=1.6, color=col, label=arm)
        ax.scatter(
            x, y, s=[28, 62, 115], color=col, marker=marker, edgecolor="white", zorder=3
        )
    ax.set(title=fam, xlim=(0, 90), ylim=(-2, 65), xlabel="Pass@5 (%)")
axes[0].set_ylabel("Pass⁵ (%)")
axes[1].legend(frameon=False, loc="upper left")
save(fig, "capability")

fig, axes = panel(3, 2.7)
for ax, (i, j) in zip(axes, [(1, 2), (2, 3), (1, 3)], strict=True):
    a = read(f"transition_{i}_{j}").iloc[:, 1:]
    ax.grid(False)
    ax.imshow(np.log1p(a), vmin=0, vmax=5, cmap="Blues", aspect="auto")
    for (r, c), v in np.ndenumerate(a.to_numpy()):
        ax.text(
            c,
            r,
            str(v),
            ha="center",
            va="center",
            color="white" if v > 16 else ink,
            weight="bold",
        )
    ax.set(
        xticks=range(4),
        yticks=range(4),
        xticklabels=a.columns,
        yticklabels=a.columns,
        title=f"G{i} → G{j}",
        xlabel="Later wins out of five",
    )
axes[0].set_ylabel("Earlier wins out of five")
save(fig, "transitions")

t = read("trials")
fig, axes = panel(3, 3.1)
for ax, (key, title) in zip(
    axes,
    [
        ("success", "Pass@1 (%)"),
        ("calls", "Mean tool calls"),
        ("tokens", "Median output tokens (k)"),
    ],
    strict=True,
):
    for fam, col in zip(families, colors, strict=True):
        sub = t[t.family == fam].groupby("release")[key]
        a = (
            sub.median() / 1000
            if key == "tokens"
            else sub.mean() * (100 if key == "success" else 1)
        )
        ax.plot(pd.to_datetime(a.index), a, "o-", color=col, label=fam)
    ax.set_title(title)
    ax.xaxis.set_major_locator(MonthLocator(bymonth=[9, 3]))
    ax.xaxis.set_major_formatter(DateFormatter("%b \u2019%y"))
    ax.set_ylim(bottom=0)
axes[0].legend(frameon=False, fontsize=9)
save(fig, "calendar")

fig, axes = panel(3, 3.2)
a = read("phase")
for j, ax in enumerate(axes):
    bottom = np.zeros(10)
    for c, col in zip(["R", "S", "C", "Other"], [blue, teal, gold, gray], strict=True):
        vals = a.loc[j, [f"{c}{i}" for i in range(10)]].to_numpy(float) * 100
        ax.bar(range(10), vals, bottom=bottom, color=col, width=0.94)
        bottom += vals
    ax.set(
        xticks=[0, 4.5, 9],
        xticklabels=["Start", "Middle", "End"],
        ylim=(0, 100),
        title=f"G{j + 1}",
    )
axes[0].set_ylabel("Share of calls (%)")
fig.legend(
    handles=[
        Patch(color=c, label=label)
        for c, label in zip(
            [blue, teal, gold, gray],
            ["Read / search", "Scientific tool", "Shell / code", "Other"],
            strict=True,
        )
    ],
    loc="outside lower center",
    ncols=4,
    frameon=False,
)
save(fig, "phases")

fig, axes = panel(3, 3)
a = read("phase_detail")
for j, ax in enumerate(axes):
    for row in a[a.gen == j + 1].itertuples():
        ax.plot(
            np.arange(10) * 10 + 5,
            [getattr(row, "C" + str(i)) * 100 for i in range(10)],
            color=teal if row.success else red,
            ls="-" if row.arm == "Coding" else "--",
        )
    ax.set(
        ylim=(0, 65),
        xticks=[5, 50, 95],
        xticklabels=["Start", "Middle", "End"],
        title=f"G{j + 1}",
    )
axes[0].set_ylabel("Shell / code share (%)")
save(fig, "outcomes")

fig, axes = panel(3, 3)
a = read("endings")
bottom = np.zeros(3)
for c, col, label in zip(
    ["Passed", "Submitted", "Limit", "Error"],
    [teal, blue, gold, red],
    ["Passed", "Failed after submission", "Budget limit", "Other error"],
    strict=True,
):
    vals = a[c].to_numpy() * 100 / 1620
    axes[0].bar(a.gen, vals, bottom=bottom, color=col, label=label)
    bottom += vals
axes[0].set(title="Trial endings (%)", ylim=(0, 100))
generations(axes[0])
a = read("recovery").groupby("gen").sum(numeric_only=True)
axes[1].bar(a.index, a.passed / a.n * 100, color=teal, width=0.65)
for i, r in a.iterrows():
    axes[1].text(i, r.passed / r.n * 100 + 2, f"{r.passed:.0f}/{r.n:.0f}", ha="center")
axes[1].set(title="Pass after a tool error (%)", ylim=(0, 65))
generations(axes[1])
a = read("circuit_updates")
ax = axes[2]
ax.scatter(
    a.before / a.after,
    a.old_hidden / a.new_hidden,
    c=np.where(a.worse, red, teal),
    alpha=0.68,
    s=22,
    linewidths=0,
)
ax.set(
    xscale="log",
    yscale="log",
    title="Circuit fit changes",
    xlabel="Public improvement factor",
    ylabel="Held-out factor",
)
ax.axhline(1, lw=1, color=ink, ls="--")
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="outside lower center",
    ncols=4,
    frameon=False,
)
save(fig, "feedback")

fig, axes = panel(3, 2.8)
a = read("diversity_by_wins")
axes[0].bar(a.wins, a["mean"], color=teal)
axes[0].set(
    title="Within five attempts",
    xlabel="Wins out of five",
    ylabel="Mean distance",
    ylim=(0, 0.27),
    xticks=range(6),
)
a = read("convergence")
for c, col in zip(a.columns[1:], colors, strict=True):
    axes[1].plot(a.gen, a[c], "o-", label=c, color=col)
axes[1].set(title="Between families · ReAct", ylim=(0, 0.28))
axes[1].legend(frameon=False, fontsize=8, loc="lower left")
generations(axes[1])
a = read("portfolios")
for i, r in a.iterrows():
    vals = r.iloc[1:].to_numpy()
    axes[2].plot(
        range(6), 100 * (vals - vals[-1]), "o-", color=colors[i], label=f"G{i + 1}"
    )
axes[2].axhline(0, color=ink, lw=0.8)
axes[2].set(
    title="Gain over all coding (pp)",
    xlabel="Coding attempts out of five",
    xticks=range(6),
)
axes[2].legend(frameon=False, fontsize=8, loc="lower right")
save(fig, "diversity")

a = read("anytime")
fig, axes = panel(2, 2.9)
for key, col, label in [
    ("seen", gray, "Candidate visible"),
    ("public", blue, "Public fit"),
    ("both", teal, "Both fits"),
]:
    axes[0].step(a.step_bin_end_pct, a[key], where="post", color=col, label=label, lw=2)
axes[0].set(
    title="Best public fit recorded so far",
    xlabel="Recorded steps completed (%)",
    ylabel="Trials out of 90",
    ylim=(0, 90),
    xlim=(0, 101),
)
axes[0].legend(frameon=False, fontsize=9)
a = read("circuit_updates")
ex = a[a.trace == "resistor_network-L1-react-gpt-6.1-sol-task_5-k2:task_5:0"]
for x, y, col, label in [
    ("before", "after", blue, "Public"),
    ("old_hidden", "new_hidden", red, "Held out"),
]:
    axes[1].plot(
        range(len(ex) + 1), [ex[x].iloc[0], *ex[y]], "o-", color=col, label=label
    )
axes[1].set(
    yscale="log",
    title="One GPT-6.1 Sol trial",
    xlabel="Successive best public fits",
    ylabel="Error / tolerance",
    xticks=range(len(ex) + 1),
)
axes[1].legend(frameon=False, fontsize=9)
save(fig, "circuits")
