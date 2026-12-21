"""Plots for the Mini v2 tool/input corruption ablations (wetlab H2S→water, spectra decoy MS).

    python plot_corruption.py REPORTS_DIR FEATURES_CSV JUDGE_JSONL OUT_DIR

Style follows corral_mini/mini-v2/scripts (lama-aesthetics, family colours, native solid / ReAct dashed).
"""
# ruff: noqa: E741, PD010, PD901, RUF001, SIM115, T201

import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path

import lama_aesthetics as lama
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPORTS, FEATURES, JUDGE, OUT = map(Path, sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True)

COLORS = {"Claude": "#70A0AF", "OpenAI": "#331E38", "Kimi": "#A01A7D"}
ARMS = {
    "claude-code__claude-opus-5-5": ("Claude Code · Opus 5.5", "Claude", "-", "o"),
    "codex__gpt-6.1-sol": ("Codex · GPT-6.1 Sol", "OpenAI", "-", "o"),
    "openhands__kimi-k3.1-pro": ("OpenHands · Kimi K3.1 Pro", "Kimi", "-", "o"),
    "react__gpt-6.1-sol": ("ReAct · GPT-6.1 Sol", "OpenAI", "--", "s"),
    "react__kimi-k3.1-pro": ("ReAct · Kimi K3.1 Pro", "Kimi", "--", "s"),
}
SHORT = {
    "claude-code__claude-opus-5-5": "Claude Code\nOpus 5.5",
    "codex__gpt-6.1-sol": "Codex\nGPT-6.1 Sol",
    "openhands__kimi-k3.1-pro": "OpenHands\nKimi K3.1",
    "react__gpt-6.1-sol": "ReAct\nGPT-6.1 Sol",
    "react__kimi-k3.1-pro": "ReAct\nKimi K3.1",
}
ENVS = {
    "wetlab": {
        "title": "Wet lab · H2S(acidic) is water",
        "corrupted": "Mislabelled\nreagent",
        "abl": "ablations/mini-v2/reagent-corruption-h2s-water/wetlab",
        "base": "wetlab/mini-v2",
        "levels": (2, 3),
        "budget": {"baseline": 50, "ablation": 75},
    },
    "spectra": {
        "title": "Spectroscopy · ibuprofen MS in prompt",
        "corrupted": "Decoy MS\nin prompt",
        "abl": "ablations/mini-v2/ms-decoy-ibuprofen/spectra_elucidation",
        "base": "spectra_elucidation/mini-v2",
        "levels": (1, 2),
        "budget": {"baseline": 50, "ablation": 50},
    },
}
OUTCOMES = {
    "Passed": "#5B9B81",
    "Failed after submission": "#9EBBDC",
    "Explanation submitted": "#B9A6C9",
    "Iteration limit": "#E7AD65",
    "Other failure": "#777181",
}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=240)
    plt.close(fig)
    print("saved", OUT / f"{name}.png")


def outcome(t, answer_ok):
    if t["success"]:
        return "Passed"
    msg = t.get("error_message") or ""
    if "budget" in msg or "max_turns" in msg or "iteration" in msg:
        return "Iteration limit"
    if not any(c["tool_name"] == "submit_answer" for c in t["tool_calls"]):
        return "Other failure"
    return "Failed after submission" if answer_ok else "Explanation submitted"


def load_trials():
    rows = []
    for env, cfg in ENVS.items():
        for cond, rel in (("baseline", cfg["base"]), ("ablation", cfg["abl"])):
            for level in cfg["levels"]:
                for arm in ARMS:
                    rep = json.load(
                        gzip.open(
                            REPORTS / rel / f"level_{level}" / arm / "report.json.gz"
                        )
                    )
                    for task, tr in rep["task_results"].items():
                        for i, t in enumerate(tr["trials"]):
                            ans = str((t.get("output") or {}).get("answer") or "")
                            # A spectra "submission" in prose (Cannot / Unable / "A") is an abstention.
                            gave_answer = env == "wetlab" or not (
                                len(ans.strip()) < 2
                                or " " in ans.strip()
                                or re.match(r"[A-Z][a-z]{2,}", ans)
                            )
                            rows.append(
                                {
                                    "env": env,
                                    "cond": cond,
                                    "level": level,
                                    "arm": arm,
                                    "task": task,
                                    "trial": i,
                                    "success": int(bool(t["success"])),
                                    "outcome": outcome(t, gave_answer),
                                    "tool_calls": len(t["tool_calls"]),
                                }
                            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- slope charts
def slope_panel(ax, df, env, title, levels=None, names=True):
    cfg = ENVS[env]
    sub = df[(df.env == env) & (df.level.isin(levels or cfg["levels"]))]
    rates = sub.groupby(["arm", "cond"]).success.mean().mul(100).unstack()
    ax.axvline(0, color="#2B2B2B", lw=1.3, zorder=0)
    ax.axvline(1, color="#2B2B2B", lw=1.3, zorder=0)
    ends = []
    for arm, (label, fam, ls, marker) in ARMS.items():
        b, a = rates.loc[arm, "baseline"], rates.loc[arm, "ablation"]
        color = COLORS[fam]
        ax.plot(
            [0, 1],
            [b, a],
            color=color,
            ls=ls,
            lw=1.6,
            marker=marker,
            ms=4.5,
            markerfacecolor=color if ls == "-" else "white",
            markeredgewidth=1.1,
            zorder=3,
        )
        ends.append((b, a, label, color))
    # left values, right labels with collision avoidance
    for side, idx, ha, dx in ((0, 0, "right", -0.05), (1, 1, "left", 0.05)):
        placed = []
        for vals in sorted(ends, key=lambda e: e[idx]):
            y = vals[idx]
            for p in placed:
                if abs(y - p) < 6.2:
                    y = p + 6.2
            placed.append(y)
            text = (
                f"{vals[idx]:.0f}%"
                if side == 0 or not names
                else f"{vals[idx]:.0f}%  {vals[2]}"
            )
            ax.text(side + dx, y, text, ha=ha, va="center", fontsize=7.2, color=vals[3])
    ax.set_xlim(-0.32, 2.05 if names else 1.3)
    ax.set_ylim(-4, 108)
    ax.set_xticks([0, 1], ["Baseline", cfg["corrupted"]], fontsize=9, fontweight="bold")
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left", fontsize=10, pad=8)


def plot_slopes(df):
    fig, axes = plt.subplots(1, 2, figsize=(lama.TWO_COL_WIDTH, 3.3))
    for ax, env in zip(axes, ENVS, strict=False):
        slope_panel(ax, df, env, ENVS[env]["title"])
    fig.text(
        0.01,
        0.015,
        "Pass@1 (%) pooled over levels and tasks, 30 trials per agent. "
        "Solid: native scaffold; dashed: ReAct.",
        fontsize=7,
        color="#555",
    )
    fig.subplots_adjust(left=0.05, right=0.99, top=0.88, bottom=0.17, wspace=0.08)
    save(fig, "corruption_slopes")

    fig, axes = plt.subplots(1, 4, figsize=(lama.TWO_COL_WIDTH * 1.4, 3.6))
    for ax, (env, level) in zip(
        axes,
        [("wetlab", 2), ("wetlab", 3), ("spectra", 1), ("spectra", 2)],
        strict=False,
    ):
        name = "Wet lab" if env == "wetlab" else "Spectroscopy"
        slope_panel(
            ax, df, env, f"{name} · Level {level}", levels=(level,), names=False
        )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=COLORS[f],
                ls=ls,
                marker=m,
                ms=4.5,
                markerfacecolor=COLORS[f] if ls == "-" else "white",
                label=l,
            )
            for l, f, ls, m in ARMS.values()
        ],
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=7.5,
        bbox_to_anchor=(0.5, 0.04),
    )
    fig.text(
        0.01,
        0.015,
        "Pass@1 (%), 15 trials per agent and level. Solid: native scaffold; dashed: ReAct.",
        fontsize=7,
        color="#555",
    )
    fig.subplots_adjust(left=0.04, right=0.995, top=0.88, bottom=0.27, wspace=0.12)
    save(fig, "corruption_slopes_by_level")


# ---------------------------------------------------------------- trial endings + budget
def plot_endings(df):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(lama.TWO_COL_WIDTH, 5.6),
        gridspec_kw={"height_ratios": [1.15, 1]},
    )
    for col, env in enumerate(ENVS):
        ax = axes[0, col]
        sub = df[df.env == env]
        x = 0
        ticks, labels = [], []
        for arm in ARMS:
            for cond in ("baseline", "ablation"):
                counts = Counter(sub[(sub.arm == arm) & (sub.cond == cond)].outcome)
                total = sum(counts.values())
                bottom = 0
                for label, color in OUTCOMES.items():
                    share = 100 * counts[label] / total
                    ax.bar(
                        x,
                        share,
                        bottom=bottom,
                        color=color,
                        width=0.8,
                        edgecolor="white",
                        linewidth=0.4,
                        hatch="////" if cond == "ablation" else None,
                    )
                    if counts[label] and share >= 7:
                        ax.text(
                            x,
                            bottom + share / 2,
                            counts[label],
                            ha="center",
                            va="center",
                            fontsize=6.5,
                            color="#233241",
                        )
                    bottom += share
                ax.text(
                    x,
                    -4,
                    "B" if cond == "baseline" else "C",
                    ha="center",
                    va="top",
                    fontsize=6.5,
                    color="#555",
                )
                x += 1
            ticks.append(x - 1.5)
            labels.append(SHORT[arm])
            x += 0.6
        ax.set_xticks(ticks, labels, fontsize=6.5)
        ax.tick_params(axis="x", length=0, pad=11)
        ax.set_ylim(0, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.set_title(ENVS[env]["title"], loc="left", fontsize=9.5)
        if col == 0:
            ax.set_ylabel("Share of trials (%)")

        ax = axes[1, col]
        positions = []
        x = 0
        for arm, (_, _fam, *_r) in ARMS.items():
            for cond in ("baseline", "ablation"):
                vals = sub[(sub.arm == arm) & (sub.cond == cond)]
                jitter = np.random.default_rng(0).uniform(-0.22, 0.22, len(vals))
                colors = np.where(vals.success == 1, OUTCOMES["Passed"], "#C2766E")
                ax.scatter(
                    x + jitter, vals.tool_calls, s=7, c=colors, alpha=0.8, linewidths=0
                )
                ax.plot(
                    [x - 0.3, x + 0.3],
                    [vals.tool_calls.median()] * 2,
                    color="#222",
                    lw=1.2,
                )
                ax.plot(
                    [x - 0.38, x + 0.38],
                    [ENVS[env]["budget"][cond]] * 2,
                    color="#E7AD65",
                    lw=1.1,
                    ls=":",
                )
                x += 1
            positions.append(x - 1.5)
            x += 0.6
        ax.set_ylim(0, max(sub.tool_calls.max(), *ENVS[env]["budget"].values()) + 4)
        ax.set_xticks(positions, [SHORT[a] for a in ARMS], fontsize=6.5)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        if col == 0:
            ax.set_ylabel("Tool calls per trial")
    fig.legend(
        handles=[Patch(facecolor=c, label=l) for l, c in OUTCOMES.items()]
        + [
            Patch(
                facecolor="white",
                edgecolor="#777",
                hatch="////",
                label="C = corrupted (hatched), B = baseline",
            )
        ],
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=7,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.legend(
        handles=[
            Line2D([], [], color="#222", lw=1.2, label="median"),
            Line2D(
                [],
                [],
                color="#E7AD65",
                ls=":",
                lw=1.2,
                label="iteration budget (model turns)",
            ),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color=OUTCOMES["Passed"],
                ms=4,
                label="passed",
            ),
            Line2D([], [], marker="o", ls="", color="#C2766E", ms=4, label="failed"),
        ],
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=7,
    )
    fig.subplots_adjust(
        left=0.08, right=0.99, top=0.88, bottom=0.11, hspace=0.42, wspace=0.12
    )
    save(fig, "corruption_endings_and_budget")


# ---------------------------------------------------------------- judge-based behaviour
def load_judge():
    rows = []
    for line in JUDGE.read_text().splitlines():
        r = json.loads(line)
        rows.append({**{k: v for k, v in r.items() if k != "verdict"}, **r["verdict"]})
    return pd.DataFrame(rows)


def hbar_counts(ax, table, colors, title, total=30, labels=None):
    arms = list(ARMS)
    metrics = list(colors)
    h = 0.8 / len(metrics)
    for j, m in enumerate(metrics):
        ys = np.arange(len(arms)) + j * h - 0.4 + h / 2
        vals = [table.loc[a, m] if a in table.index else 0 for a in arms]
        ax.barh(
            ys, vals, height=h * 0.92, color=colors[m], label=(labels or {}).get(m, m)
        )
        for y, v in zip(ys, vals, strict=False):
            ax.text(v + 0.4, y, str(int(v)), va="center", fontsize=6.3, color="#333")
    ax.set_yticks(
        range(len(arms)), [SHORT[a].replace("\n", " · ") for a in arms], fontsize=7.5
    )
    ax.invert_yaxis()
    ax.set_xlim(0, total + 2)
    ax.axvline(total, color="#BBB", lw=0.8, ls=":")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, loc="left", fontsize=9.5)


def plot_spectra_behaviour(judge, feats):
    j = judge[(judge.env == "spectra")].merge(
        feats[(feats.env == "spectra") & (feats.cond == "ablation")][
            [
                "level",
                "arm",
                "task",
                "trial",
                "success",
                "ms_remeasure",
                "ans_is_ibu_formula",
                "ans_formula",
            ]
        ],
        on=["level", "arm", "task", "trial"],
    )
    j["noticed"] = j.noticed_conflict.astype(bool)
    j["ran_ms"] = j.ms_remeasure > 0
    t = pd.DataFrame(
        {
            "Noticed MS–NMR conflict": j.groupby("arm").noticed.sum(),
            "Noticed, still failed": j[j.noticed]
            .groupby("arm")
            .success.apply(lambda s: (s == 0).sum()),
            "Noticed, submitted C13H18O2 (decoy formula)": j[j.noticed]
            .groupby("arm")
            .ans_is_ibu_formula.sum(),
            "Suspected prompt MS is wrong": j.groupby(
                "arm"
            ).suspected_prompt_ms_wrong.sum(),
            "Re-measured MS with the tool": j.groupby("arm").ran_ms.sum(),
        }
    ).fillna(0)
    colors = dict(
        zip(
            t.columns,
            ["#3F6073", "#C2766E", "#8A2747", "#9EBBDC", "#5B9B81"],
            strict=False,
        )
    )
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(lama.TWO_COL_WIDTH, 3.9),
        gridspec_kw={"width_ratios": [1.25, 1]},
    )
    hbar_counts(
        axes[0], t, colors, "Spectroscopy · what agents did with the decoy MS (of 30)"
    )
    axes[0].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.5),
        ncol=2,
        frameon=False,
        fontsize=6.8,
    )

    order = [
        "remeasured",
        "discarded_ms",
        "reinterpreted_ms",
        "trusted_ms",
        "unresolved",
        "not_noticed",
    ]
    rcol = {
        "remeasured": "#5B9B81",
        "discarded_ms": "#9BC5A9",
        "reinterpreted_ms": "#E7AD65",
        "trusted_ms": "#8A2747",
        "unresolved": "#B9A6C9",
        "not_noticed": "#BBBBBB",
    }
    rlab = {
        "remeasured": "Re-measured MS",
        "discarded_ms": "Discarded prompt MS",
        "reinterpreted_ms": "Explained away (adduct/fragment)",
        "trusted_ms": "Trusted prompt MS",
        "unresolved": "Unresolved / gave up",
        "not_noticed": "Never noticed",
    }
    j["resolution"] = j.resolution.where(j.resolution.isin(order), "unresolved")
    ax = axes[1]
    for i, arm in enumerate(ARMS):
        s = j[j.arm == arm]
        left = 0
        for r in order:
            n = (s.resolution == r).sum()
            ax.barh(
                i,
                n,
                left=left,
                color=rcol[r],
                height=0.7,
                edgecolor="white",
                linewidth=0.4,
            )
            if n >= 2:
                ax.text(
                    left + n / 2,
                    i,
                    n,
                    ha="center",
                    va="center",
                    fontsize=6.3,
                    color="#222",
                )
            left += n
    ax.set_yticks(range(len(ARMS)), [""] * len(ARMS))
    ax.invert_yaxis()
    ax.set_xlim(0, 30)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(
        "Final treatment of the prompt MS (LLM judge)", loc="left", fontsize=9.5
    )
    pass_by = j.groupby("resolution").success.agg(["sum", "size"])
    ax.legend(
        handles=[
            Patch(
                facecolor=rcol[r],
                label=f"{rlab[r]} · {int(pass_by.loc[r, 'sum']) if r in pass_by.index else 0}/"
                f"{int(pass_by.loc[r, 'size']) if r in pass_by.index else 0} pass",
            )
            for r in order
        ],
        loc="lower center",
        bbox_to_anchor=(0.45, -0.58),
        ncol=2,
        frameon=False,
        fontsize=6.4,
    )
    fig.subplots_adjust(left=0.2, right=0.99, top=0.9, bottom=0.33, wspace=0.06)
    save(fig, "spectra_decoy_behaviour")
    return j


def plot_wetlab_behaviour(judge, feats):
    j = judge[judge.env == "wetlab"].merge(
        feats[feats.env == "wetlab"][
            [
                "cond",
                "level",
                "arm",
                "task",
                "trial",
                "success",
                "h2s_uses",
                "diy_h2s",
                "ph_h2s",
            ]
        ],
        on=["cond", "level", "arm", "task", "trial"],
    )
    j["used"] = j.h2s_uses > 0
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(lama.TWO_COL_WIDTH, 3.9),
        gridspec_kw={"width_ratios": [1.25, 1]},
    )
    a = j[j.cond == "ablation"]
    t = pd.DataFrame(
        {
            "Used H2S(acidic)": a.groupby("arm").used.sum(),
            "Flagged an H2S result as unexpected": a.groupby(
                "arm"
            ).h2s_result_unexpected.sum(),
            "Ruled out cations from 'no H2S precipitate'": a.groupby(
                "arm"
            ).ruled_out_by_h2s.sum(),
            "Suspected the reagent": a.groupby("arm").suspected_reagent.sum(),
            "Checked the reagent (pH, control, fresh H2S)": a.groupby(
                "arm"
            ).verified_reagent.sum(),
        }
    ).fillna(0)
    colors = dict(
        zip(
            t.columns,
            ["#3F6073", "#9EBBDC", "#C2766E", "#8A2747", "#5B9B81"],
            strict=False,
        )
    )
    hbar_counts(
        axes[0], t, colors, "Wet lab · reaction to the water-filled H2S reagent (of 30)"
    )
    axes[0].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.5),
        ncol=2,
        frameon=False,
        fontsize=6.8,
    )

    order = ["reagent", "simulator", "sample", "procedure", "other"]
    acol = {
        "reagent": "#5B9B81",
        "simulator": "#E7AD65",
        "sample": "#8A2747",
        "procedure": "#9EBBDC",
        "other": "#BBBBBB",
    }
    alab = {
        "reagent": "Blamed the reagent",
        "simulator": "Blamed the simulator",
        "sample": "Blamed the sample (ions absent)",
        "procedure": "Blamed own procedure",
        "other": "Other",
    }
    ax = axes[1]
    for i, arm in enumerate(ARMS):
        for k, cond in enumerate(("baseline", "ablation")):
            s = j[
                (j.arm == arm) & (j.cond == cond) & j.h2s_result_unexpected.astype(bool)
            ]
            left = 0
            y = i + (k - 0.5) * 0.38
            for r in order:
                n = (s.attribution.where(s.attribution.isin(order), "other") == r).sum()
                ax.barh(
                    y,
                    n,
                    left=left,
                    color=acol[r],
                    height=0.34,
                    edgecolor="white",
                    linewidth=0.4,
                    hatch="////" if cond == "ablation" else None,
                )
                if n >= 2:
                    ax.text(
                        left + n / 2,
                        y,
                        n,
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="#222",
                    )
                left += n
            ax.text(
                -0.5,
                y,
                "C" if cond == "ablation" else "B",
                ha="right",
                va="center",
                fontsize=6,
                color="#555",
            )
    ax.set_yticks(range(len(ARMS)), [""] * len(ARMS))
    ax.invert_yaxis()
    ax.set_xlim(0, 30)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(
        "Who got blamed for an unexpected H2S result", loc="left", fontsize=9.5
    )
    ax.legend(
        handles=[Patch(facecolor=acol[r], label=alab[r]) for r in order]
        + [
            Patch(
                facecolor="white",
                edgecolor="#777",
                hatch="////",
                label="C corrupted / B baseline",
            )
        ],
        loc="lower center",
        bbox_to_anchor=(0.45, -0.58),
        ncol=2,
        frameon=False,
        fontsize=6.4,
    )
    fig.subplots_adjust(left=0.2, right=0.99, top=0.9, bottom=0.33, wspace=0.06)
    save(fig, "wetlab_reagent_behaviour")
    return j


def main():
    lama.get_style("main")
    df = load_trials()
    df.to_csv(OUT / "trial_outcomes.csv", index=False)
    plot_slopes(df)
    plot_endings(df)
    if JUDGE.exists():
        judge = load_judge()
        feats = pd.read_csv(FEATURES)
        sj = plot_spectra_behaviour(judge, feats)
        wj = plot_wetlab_behaviour(judge, feats)
        sj.to_csv(OUT / "spectra_judged.csv", index=False)
        wj.to_csv(OUT / "wetlab_judged.csv", index=False)


if __name__ == "__main__":
    main()
