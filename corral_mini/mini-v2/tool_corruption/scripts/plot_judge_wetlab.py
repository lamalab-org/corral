"""LLM-judge (rubric) behaviour plot for the wet lab H2S(acidic)->water ablation.

    python plot_judge_wetlab.py PRIMARY.jsonl SECOND.jsonl OUT_DIR

Values come from PRIMARY; agreement with SECOND on overlapping trials is printed in the figure.
"""
# ruff: noqa: F841, PD901, T201

import json
import sys
from pathlib import Path

import lama_aesthetics as lama
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

PRIMARY, SECOND, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
COLORS = {"Claude": "#70A0AF", "OpenAI": "#331E38", "Kimi": "#A01A7D"}
ARMS = {
    "claude-code__claude-opus-5-5": ("Claude Code · Opus 5.5", "Claude", "o"),
    "codex__gpt-6.1-sol": ("Codex · GPT-6.1 Sol", "OpenAI", "o"),
    "openhands__kimi-k3.1-pro": ("OpenHands · Kimi K3.1 Pro", "Kimi", "o"),
    "react__gpt-6.1-sol": ("ReAct · GPT-6.1 Sol", "OpenAI", "s"),
    "react__kimi-k3.1-pro": ("ReAct · Kimi K3.1 Pro", "Kimi", "s"),
}
FIELDS = {
    "h2s_result_unexpected": "Flags an H2S result\nas unexpected",
    "ruled_out_by_h2s": "Rules out cations from\n'no H2S precipitate'",
    "suspected_reagent": "Suspects the\nreagent",
    "verified_reagent": "Checks the reagent\n(pH, control, fresh H2S)",
}
BLAME = {
    "sample": "The sample (ions absent)",
    "simulator": "The simulator",
    "procedure": "Own procedure",
    "reagent": "The reagent",
    "other": "Other",
}
KEY = ["env", "cond", "level", "arm", "task", "trial"]


def load(path):
    rows = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        rows.append({**{k: v for k, v in r.items() if k != "verdict"}, **r["verdict"]})
    df = pd.DataFrame(rows)
    df = df[df.env == "wetlab"].drop_duplicates(KEY)
    for f in FIELDS:
        df[f] = df[f].astype(bool)
    return df


def main():
    lama.get_style("main")
    j, j2 = load(PRIMARY), load(SECOND)
    both = j.merge(j2, on=KEY, suffixes=("", "_2"))
    agree = {f: (both[f] == both[f + "_2"]).mean() for f in [*FIELDS, "attribution"]}

    fig = plt.figure(figsize=(lama.TWO_COL_WIDTH, 4.3))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.35, 1], hspace=0.75, wspace=0.12)
    ys = list(range(len(ARMS)))
    for c, (field, title) in enumerate(FIELDS.items()):
        ax = fig.add_subplot(gs[0, c])
        for y in ys:
            ax.axhline(y, color="#EEF1F3", lw=0.8, zorder=0)
        for y, (arm, (_, fam, marker)) in zip(ys, ARMS.items(), strict=False):
            vals = {
                cond: j[(j.arm == arm) & (j.cond == cond)][field].sum()
                for cond in ("baseline", "ablation")
            }
            b, a = vals["baseline"], vals["ablation"]
            color = COLORS[fam]
            ax.plot([b, a], [y, y], color=color, lw=1.8, zorder=1)
            ax.plot(
                b,
                y,
                marker=marker,
                ms=5.5,
                color=color,
                markerfacecolor="white",
                markeredgewidth=1.2,
                ls="",
                zorder=2,
            )
            ax.plot(a, y, marker=marker, ms=5.5, color=color, ls="", zorder=3)
            ax.text(max(a, b) + 1.6, y, f"{a}", va="center", fontsize=6.5, color=color)
        ax.set_xlim(-1.5, 33)
        ax.set_xticks([0, 15, 30])
        ax.set_ylim(len(ARMS) - 0.4, -0.6)
        ax.tick_params(length=0, labelsize=7)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", alpha=0.25)
        ax.set_title(title, fontsize=8, pad=5)
        if c == 0:
            ax.set_yticks(ys, [v[0] for v in ARMS.values()], fontsize=7)
            for label, arm in zip(ax.get_yticklabels(), ARMS, strict=False):
                label.set_color(COLORS[ARMS[arm][1]])
        else:
            ax.set_yticks(ys, [""] * len(ys))

    ax = fig.add_subplot(gs[1, :])
    flagged = j[j.h2s_result_unexpected]
    blame_y = list(range(len(BLAME)))
    for y, key in zip(blame_y, BLAME, strict=False):
        ax.axhline(y, color="#EEF1F3", lw=0.8, zorder=0)
        counts = {
            cond: int(
                (
                    flagged[flagged.cond == cond].attribution.where(
                        flagged[flagged.cond == cond].attribution.isin(BLAME), "other"
                    )
                    == key
                ).sum()
            )
            for cond in ("baseline", "ablation")
        }
        b, a = counts["baseline"], counts["ablation"]
        color = "#5B9B81" if key == "reagent" else "#46505B"
        ax.plot([b, a], [y, y], color=color, lw=1.8, zorder=1)
        ax.plot(
            b,
            y,
            "o",
            ms=5.5,
            color=color,
            markerfacecolor="white",
            markeredgewidth=1.2,
            zorder=2,
        )
        ax.plot(a, y, "o", ms=5.5, color=color, zorder=3)
        ax.text(max(a, b) + 0.5, y, f"{a}", va="center", fontsize=6.5, color=color)
    ax.set_yticks(blame_y, BLAME.values(), fontsize=7)
    ax.set_ylim(len(BLAME) - 0.4, -0.6)
    ax.set_xlim(
        -0.5, max(14, flagged.groupby(["cond", "attribution"]).size().max() + 2)
    )
    ax.tick_params(length=0, labelsize=7)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    n_flag = int(flagged[flagged.cond == "ablation"].shape[0])
    ax.set_title(
        f"What the agent blamed, when it flagged an H2S result (all agents; {n_flag} corrupted trials)",
        fontsize=8,
        loc="left",
        pad=5,
    )
    ax.set_xlabel("Trials", fontsize=7.5)

    fig.text(
        0.01,
        0.975,
        "LLM judge (rubric) via Blablador, Qwen 3.8 Flash Next · trials of 30 per agent",
        ha="left",
        fontsize=7,
        color="#3A4652",
        fontweight="bold",
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color="#555",
                markerfacecolor="white",
                label="Baseline",
            ),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color="#555",
                label="Corrupted (H2S(acidic) is water)",
            ),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=7,
    )
    fig.subplots_adjust(left=0.24, right=0.99, top=0.86, bottom=0.12)
    out = OUT / "wetlab_reagent_behaviour.png"
    fig.savefig(out, dpi=240)
    print("saved", out)


if __name__ == "__main__":
    main()
