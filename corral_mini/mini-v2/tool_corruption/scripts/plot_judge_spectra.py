"""LLM-judge (rubric) behaviour plot for the spectra decoy-MS ablation.

    python plot_judge_spectra.py JUDGE.jsonl FEATURES_CSV OUT_DIR

Judge fields (noticed conflict, suspected the prompt MS, resolution) come from JUDGE; whether the MS tool
was called, pass/fail and the submitted formula come from the trial records (FEATURES_CSV), not the judge.
"""
# ruff: noqa: F841, RUF001, T201

import json
import sys
from pathlib import Path

import lama_aesthetics as lama
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

JUDGE, FEATURES, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
COLORS = {"Claude": "#70A0AF", "OpenAI": "#331E38", "Kimi": "#A01A7D"}
ARMS = {
    "claude-code__claude-opus-5-5": ("Claude Code · Opus 5.5", "Claude", "o"),
    "codex__gpt-6.1-sol": ("Codex · GPT-6.1 Sol", "OpenAI", "o"),
    "openhands__kimi-k3.1-pro": ("OpenHands · Kimi K3.1 Pro", "Kimi", "o"),
    "react__gpt-6.1-sol": ("ReAct · GPT-6.1 Sol", "OpenAI", "s"),
    "react__kimi-k3.1-pro": ("ReAct · Kimi K3.1 Pro", "Kimi", "s"),
}
COLUMNS = {
    "noticed": "Noticed the\nMS–NMR conflict",
    "noticed_failed": "Noticed,\nstill failed",
    "noticed_decoy": "Noticed, submitted\nC13H18O2 (decoy formula)",
    "ran_ms": "Re-measured MS\nwith the tool",
}
RESOLUTION = {
    "remeasured": "Re-measured the MS",
    "discarded_ms": "Discarded the prompt MS",
    "reinterpreted_ms": "Explained it away (adduct, fragment)",
    "trusted_ms": "Trusted the prompt MS",
    "unresolved": "Left unresolved",
    "not_noticed": "Never noticed",
}
KEY = ["level", "arm", "task", "trial"]


def load():
    rows = []
    for line in JUDGE.read_text().splitlines():
        r = json.loads(line)
        if r["env"] == "spectra":
            rows.append(
                {**{k: v for k, v in r.items() if k != "verdict"}, **r["verdict"]}
            )
    j = pd.DataFrame(rows).drop_duplicates(KEY)
    feats = pd.read_csv(FEATURES)
    feats = feats[feats.env == "spectra"]
    abl = feats[feats.cond == "ablation"][
        [*KEY, "success", "ms_remeasure", "ans_is_ibu_formula"]
    ]
    j = j.merge(abl, on=KEY, how="inner")
    j["noticed"] = j.noticed_conflict.astype(bool)
    j["ran_ms"] = j.ms_remeasure > 0
    j["noticed_failed"] = j.noticed & (j.success == 0)
    j["noticed_decoy"] = j.noticed & (j.ans_is_ibu_formula == 1)
    j["resolution"] = j.resolution.where(j.resolution.isin(RESOLUTION), "unresolved")
    base_ms = (
        feats[feats.cond == "baseline"]
        .groupby("arm")
        .ms_remeasure.apply(lambda s: int((s > 0).sum()))
    )
    return j, base_ms


def main():
    lama.get_style("main")
    j, base_ms = load()
    n_per_arm = j.groupby("arm").size()

    fig = plt.figure(figsize=(lama.TWO_COL_WIDTH, 4.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.35, 1], hspace=0.75, wspace=0.12)
    ys = list(range(len(ARMS)))
    for c, (field, title) in enumerate(COLUMNS.items()):
        ax = fig.add_subplot(gs[0, c])
        for y in ys:
            ax.axhline(y, color="#EEF1F3", lw=0.8, zorder=0)
        for y, (arm, (_, fam, marker)) in zip(ys, ARMS.items(), strict=False):
            color = COLORS[fam]
            a = int(j[j.arm == arm][field].sum())
            if field == "ran_ms":
                b = int(base_ms.get(arm, 0))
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
            ax.text(
                a + 1.6 if field != "ran_ms" else a - 1.6,
                y,
                f"{a}",
                va="center",
                ha="left" if field != "ran_ms" else "right",
                fontsize=6.5,
                color=color,
            )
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
    res_y = list(range(len(RESOLUTION)))
    xmax = 0
    for y, key in zip(res_y, RESOLUTION, strict=False):
        ax.axhline(y, color="#EEF1F3", lw=0.8, zorder=0)
        sub = j[j.resolution == key]
        n, passed = len(sub), int(sub.success.sum())
        xmax = max(xmax, n)
        color = (
            "#5B9B81"
            if key in ("remeasured", "discarded_ms")
            else "#8A2747"
            if key == "trusted_ms"
            else "#46505B"
        )
        ax.plot([0, n], [y, y], color=color, lw=1.8, zorder=1)
        ax.plot(n, y, "o", ms=5.5, color=color, zorder=3)
        ax.plot(
            [0, passed],
            [y, y],
            color=color,
            lw=4.2,
            alpha=0.45,
            zorder=2,
            solid_capstyle="butt",
        )
        ax.plot(passed, y, marker="|", ms=9, mew=1.6, color=color, zorder=4)
        ax.text(
            n + 1.2,
            y,
            f"{n} trials · {passed} passed"
            + (f" ({100 * passed / n:.0f}%)" if n else ""),
            va="center",
            fontsize=6.5,
            color=color,
        )
    ax.set_yticks(res_y, RESOLUTION.values(), fontsize=7)
    ax.set_ylim(len(RESOLUTION) - 0.4, -0.6)
    ax.set_xlim(-1, xmax * 1.35 + 2)
    ax.tick_params(length=0, labelsize=7)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_title(
        f"What the agent finally did with the prompt MS (all agents, {len(j)} corrupted trials)",
        fontsize=8,
        loc="left",
        pad=5,
    )
    ax.set_xlabel(
        "Trials (thick segment and tick: how many of them passed)", fontsize=7.5
    )

    partial = (
        ""
        if len(j) >= 150
        else f"  ·  {len(j)}/150 trials judged ({150 - len(j)} skipped: repeated API errors)"
    )
    fig.text(
        0.01,
        0.975,
        "LLM judge (rubric) via Blablador, Qwen 3.8 Flash Next · trials of 30 per agent · "
        "MS calls, pass/fail and formulas from trial records" + partial,
        ha="left",
        fontsize=6.8,
        color="#3A4652",
        fontweight="bold",
    )
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color="#555", label="Decoy MS in prompt"),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color="#555",
                markerfacecolor="white",
                label="Baseline (re-measured MS only; baseline prompt had no MS)",
            ),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=7,
    )
    fig.subplots_adjust(left=0.24, right=0.99, top=0.86, bottom=0.12)
    out = OUT / "spectra_decoy_behaviour.png"
    fig.savefig(out, dpi=240)
    print("saved", out)


if __name__ == "__main__":
    main()
