"""Dumbbell plot of regex-detected doubt per agent: baseline -> corrupted, wet lab and spectroscopy.

python plot_regex_doubt.py regex_doubt.csv OUT_DIR
"""
# ruff: noqa: T201

import sys
from pathlib import Path

import lama_aesthetics as lama
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
COLORS = {"Claude": "#70A0AF", "OpenAI": "#331E38", "Kimi": "#A01A7D"}
ARMS = {
    "claude-code__claude-opus-5-5": ("Claude Code · Opus 5.5", "Claude", "o"),
    "codex__gpt-6.1-sol": ("Codex · GPT-6.1 Sol", "OpenAI", "o"),
    "openhands__kimi-k3.1-pro": ("OpenHands · Kimi K3.1 Pro", "Kimi", "o"),
    "react__gpt-6.1-sol": ("ReAct · GPT-6.1 Sol", "OpenAI", "s"),
    "react__kimi-k3.1-pro": ("ReAct · Kimi K3.1 Pro", "Kimi", "s"),
}
# Agents whose traces hold almost no visible reasoning text (regex cannot see their doubt).
TERSE = {"codex__gpt-6.1-sol", "openhands__kimi-k3.1-pro"}
CATS = ["Inconsistent data", "Doubts tool or simulator", "Doubts given data or reagent"]
CAT_TITLES = {
    "Inconsistent data": "Notes data that\ndoesn't fit",
    "Doubts tool or simulator": "Doubts the tool\nor simulator",
    "Doubts given data or reagent": "Doubts the given\ndata / reagent",
}
ENVS = {"wetlab": "Wet lab", "spectra": "Spectroscopy"}


def main():
    lama.get_style("main")
    d = pd.read_csv(DATA)
    fig, axes = plt.subplots(
        2, 3, figsize=(lama.TWO_COL_WIDTH, 4.4), sharex=True, sharey=True
    )
    ys = list(range(len(ARMS)))
    for r, env in enumerate(ENVS):
        sub = d[d.env == env]
        for c, cat in enumerate(CATS):
            ax = axes[r, c]
            for y in ys:
                ax.axhline(y, color="#EEF1F3", lw=0.8, zorder=0)
            for y, (arm, (_, fam, marker)) in zip(ys, ARMS.items(), strict=False):
                pct = {
                    cond: 100
                    * (sub[(sub.arm == arm) & (sub.cond == cond)][cat] > 0).mean()
                    for cond in ("baseline", "ablation")
                }
                color = COLORS[fam]
                alpha = 0.4 if arm in TERSE else 1.0
                b, a = pct["baseline"], pct["ablation"]
                ax.plot(
                    [b, a],
                    [y, y],
                    color=color,
                    lw=1.8,
                    alpha=alpha,
                    zorder=1,
                    solid_capstyle="butt",
                )
                ax.plot(
                    b,
                    y,
                    marker=marker,
                    ms=5.5,
                    color=color,
                    markerfacecolor="white",
                    markeredgewidth=1.2,
                    alpha=alpha,
                    zorder=2,
                    ls="",
                )
                ax.plot(
                    a,
                    y,
                    marker=marker,
                    ms=5.5,
                    color=color,
                    alpha=alpha,
                    zorder=3,
                    ls="",
                )
                if round(a - b):
                    ax.text(
                        max(a, b) + 5,
                        y,
                        f"{a - b:+.0f}",
                        va="center",
                        fontsize=6.3,
                        color=color,
                        alpha=alpha,
                    )
            ax.set_xlim(-5, 118)
            ax.set_xticks([0, 50, 100])
            ax.tick_params(axis="both", length=0, labelsize=7)
            ax.spines[:].set_visible(False)
            ax.grid(axis="x", alpha=0.25)
            if r == 0:
                ax.set_title(CAT_TITLES[cat], fontsize=8.5, pad=6)
            if r == 1:
                ax.set_xlabel("Trials with a match (%)", fontsize=7.5)
        axes[r, 0].text(
            -0.95,
            0.5,
            ENVS[env],
            transform=axes[r, 0].transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="#3A4652",
        )
    axes[0, 0].set_yticks(ys, [v[0] for v in ARMS.values()], fontsize=7)
    for ax in axes[:, 0]:
        for label, arm in zip(ax.get_yticklabels(), ARMS, strict=False):
            label.set_color(COLORS[ARMS[arm][1]])
    axes[0, 0].set_ylim(len(ARMS) - 0.4, -0.6)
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
            Line2D([], [], marker="o", ls="", color="#555", label="Corrupted"),
            Line2D(
                [],
                [],
                color="#555",
                alpha=0.4,
                lw=1.8,
                label="Faded: agent shows almost no reasoning text (Codex, OpenHands)",
            ),
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=7,
        bbox_to_anchor=(0.6, 0.0),
    )
    fig.text(
        0.01,
        0.965,
        "Regex-based: keyword patterns over the agent's visible text (not tool output)",
        ha="left",
        fontsize=7,
        color="#3A4652",
        fontweight="bold",
    )
    fig.text(
        0.995,
        0.965,
        "labels: change in percentage points",
        ha="right",
        fontsize=6.5,
        color="#666",
    )
    fig.subplots_adjust(
        left=0.27, right=0.99, top=0.87, bottom=0.17, wspace=0.12, hspace=0.15
    )
    fig.savefig(OUT / "corruption_regex_doubt.png", dpi=240)
    print("saved", OUT / "corruption_regex_doubt.png")


if __name__ == "__main__":
    main()
