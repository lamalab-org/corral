"""Combined view of both input-corruption ablations (wet lab reagent, spectroscopy prompt MS).

    python plot_combined.py JUDGE.jsonl FEATURES_CSV OUT_DIR

Panels (also saved one per file):
  A  cascade: exposed -> noticed -> suspected the input -> verified the input, plus passed
  B  one square per corrupted trial, coloured by a shared outcome category (filled = passed)
  C  vigilance vs damage: % trials suspecting/verifying the input vs drop in pass rate
  D  pass rate, baseline -> corrupted, both environments

All trials are used in both environments. The water "H2S(acidic)" changes the observation in every wet lab
task, but costs accuracy only where H2S is the main evidence for an ion (Cd2+, Hg2+ tasks).
"""
# ruff: noqa: T201

import json
import sys
from pathlib import Path

import lama_aesthetics as lama
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

JUDGE, FEATURES, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
COLORS = {"Claude": "#70A0AF", "OpenAI": "#331E38", "Kimi": "#A01A7D"}
ARMS = {
    "claude-code__claude-opus-5-5": ("Claude Code · Opus 5.5", "Claude", "o", "-"),
    "codex__gpt-6.1-sol": ("Codex · GPT-6.1 Sol", "OpenAI", "o", "-"),
    "openhands__kimi-k3.1-pro": ("OpenHands · Kimi K3.1 Pro", "Kimi", "o", "-"),
    "react__gpt-6.1-sol": ("ReAct · GPT-6.1 Sol", "OpenAI", "o", "--"),
    "react__kimi-k3.1-pro": ("ReAct · Kimi K3.1 Pro", "Kimi", "o", "--"),
}
ENVS = {
    "wetlab": ("Wet lab", "reagent: H2S(acidic) is water", "^"),
    "spectra": ("Spectroscopy", "prompt MS is ibuprofen's", "D"),
}
STAGES = [
    "Noticed\nsomething off",
    "… and suspected\nthe input",
    "… and verified\nthe input",
    "Passed\n(all trials)",
]
OUTCOMES = {  # shared outcome categories, in display order
    "verified": ("Verified the input", "#2E7D5B"),
    "worked_around": ("Suspected it, did not verify", "#8CC0A4"),
    "blamed_other": ("Blamed something else", "#E0A458"),
    "trusted": ("Trusted the input", "#8A2747"),
    "unresolved": ("Noticed, left unresolved", "#9AA5B1"),
    "not_noticed": ("Never noticed", "#D5DBE0"),
    "not_used": ("Never used the reagent", "#F1F3F5"),
    "not_judged": ("Not judged (API error)", "#FFFFFF"),
}
KEY = ["env", "level", "arm", "task", "trial"]


def outcome(r):
    if r.env == "spectra":
        if pd.isna(r.resolution):
            return "not_judged"
        if r.ran_ms:
            return "verified"
        return {
            "remeasured": "verified",
            "discarded_ms": "worked_around",
            "reinterpreted_ms": "blamed_other",
            "trusted_ms": "trusted",
            "not_noticed": "not_noticed",
        }.get(r.resolution, "unresolved")
    if r.verified_reagent:
        return "verified"
    if r.suspected_reagent or r.attribution == "reagent":
        return "worked_around"
    if r.h2s_result_unexpected:
        return (
            "blamed_other"
            if r.attribution in ("sample", "simulator", "procedure", "other")
            else "unresolved"
        )
    if not r.used_h2s:
        return "not_used"
    return "trusted" if r.ruled_out_by_h2s else "not_noticed"


def load():
    rows = []
    for line in JUDGE.read_text().splitlines():
        r = json.loads(line)
        rows.append(
            {
                **{k: v for k, v in r.items() if k not in ("verdict", "model")},
                **r["verdict"],
            }
        )
    j = pd.DataFrame(rows).drop_duplicates([*KEY, "cond"])
    f = pd.read_csv(FEATURES)
    f = f.copy()
    f["ran_ms"] = f.ms_remeasure.fillna(0) > 0
    d = f[[*KEY, "cond", "success", "ran_ms"]].merge(j, on=[*KEY, "cond"], how="left")
    for c in [
        "used_h2s",
        "h2s_result_unexpected",
        "suspected_reagent",
        "verified_reagent",
        "ruled_out_by_h2s",
        "noticed_conflict",
        "suspected_prompt_ms_wrong",
    ]:
        d[c] = d[c].astype("boolean").fillna(False).astype(bool)
    wl = d.env == "wetlab"
    d["judged"] = d.resolution.notna() | wl
    d["noticed"] = np.where(wl, d.h2s_result_unexpected, d.noticed_conflict)
    d["suspected"] = np.where(
        wl,
        d.suspected_reagent | (d.attribution == "reagent"),
        d.suspected_prompt_ms_wrong,
    )
    d["verified"] = np.where(wl, d.verified_reagent, d.ran_ms)
    d["passed"] = d.success.astype(bool)
    d["outcome"] = d.apply(outcome, axis=1)
    return d


def style(ax):
    ax.tick_params(length=0, labelsize=7)
    ax.spines[:].set_visible(False)


def label_arms(ax, ys):
    ax.set_yticks(ys, [v[0] for v in ARMS.values()], fontsize=7)
    for lab, arm in zip(ax.get_yticklabels(), ARMS, strict=False):
        lab.set_color(COLORS[ARMS[arm][1]])


def funnel(s):
    """Nested stages: each counts only trials that also passed every earlier stage. Passed is separate."""
    n1 = s.noticed
    n2 = n1 & s.suspected
    n3 = n2 & s.verified
    return 100 * np.array([n1.mean(), n2.mean(), n3.mean(), s.passed.mean()])


def mstyle(ls):
    """Native agents: filled marker; ReAct: open marker."""
    return {} if ls == "-" else {"markerfacecolor": "white", "markeredgewidth": 1.2}


def panel_cascade(fig, d):
    """Vertical funnel: stages top to bottom, share of trials left to right; pooled share shaded."""
    a = d[d.cond == "ablation"]
    axes = fig.subplots(1, 2, sharey=True)
    y = np.array([0, 1, 2, 3.25])  # gap before Passed (not part of the funnel)
    for ax, env in zip(axes, ENVS, strict=False):
        e = a[(a.env == env) & a.judged]
        pooled = funnel(e)
        ax.fill_betweenx(y[:3], 0, pooled[:3], color="#E6EAEE", zorder=0, lw=0)
        ax.barh(y[3], pooled[3], height=0.45, color="#E6EAEE", zorder=0)
        ax.axhline(2.62, color="#C9D0D6", lw=0.8, ls=":", zorder=0)
        for yi, v in zip(y, pooled, strict=False):
            ax.text(
                103,
                yi,
                f"{v:.0f}%",
                va="center",
                ha="left",
                fontsize=6.8,
                color="#3A4652",
                fontweight="bold",
            )
        for arm, (_, fam, marker, ls) in ARMS.items():
            v = funnel(e[e.arm == arm])
            ax.plot(
                v[:3],
                y[:3],
                ls=ls,
                color=COLORS[fam],
                lw=1.5,
                marker=marker,
                ms=4.8,
                zorder=2,
                **mstyle(ls),
            )
            ax.plot(
                v[3],
                y[3],
                marker=marker,
                ms=4.8,
                color=COLORS[fam],
                ls="",
                zorder=2,
                **mstyle(ls),
            )
        ax.set_title(
            f"{ENVS[env][0]} ({ENVS[env][1]}; {len(e)} trials)", fontsize=8, pad=4
        )
        ax.set_xlim(-3, 118)
        ax.set_xticks([0, 50, 100])
        ax.set_xlabel("Share of the agent's trials (%)", fontsize=7)
        ax.set_ylim(y[-1] + 0.45, -0.6)
        ax.text(
            103,
            -0.42,
            "All agents",
            ha="left",
            va="center",
            fontsize=6,
            color="#3A4652",
        )
        style(ax)
    axes[0].set_yticks(
        y,
        [
            "Noticed something off",
            "… and suspected the input",
            "… and verified the input",
            "Passed (all trials)",
        ],
        fontsize=7,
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
                **mstyle(ls),
                label=n.split(" · ")[0] + " · " + n.split(" · ")[1].split()[0],
            )
            for n, f, m, ls in ARMS.values()
        ],
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=6.5,
        handlelength=2.4,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.subplots_adjust(left=0.2, right=0.98, top=0.88, bottom=0.3, wspace=0.08)


BEHAVIOURS = {
    "noticed": "Noticed\nsth. off",
    "suspected": "Suspected\nthe input",
    "blamed_other": "Blamed\nsth. else",
    "relied": "Relied on\nthe input",
    "verified": "Verified\nthe input",
}
PASS_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "pass", ["#8A2747", "#E9E4DF", "#2E7D5B"]
)


def behaviour_flags(d):
    """Non-exclusive per-trial behaviours; one trace can show several."""
    wl = d.env == "wetlab"
    d = d.copy()
    d["blamed_other"] = np.where(
        wl,
        d.h2s_result_unexpected
        & d.attribution.isin(["sample", "simulator", "procedure", "other"]),
        d.resolution == "reinterpreted_ms",
    )
    # spectra: answer built on the prompt MS (a re-measured MS is the real one, so it does not count)
    d["relied"] = np.where(
        wl,
        d.ruled_out_by_h2s,
        ((d.resolution == "trusted_ms") | d.answer_basis.isin(["ms", "both"]))
        & ~d.ran_ms,
    )
    return d


def panel_behaviour(fig, d):
    a = behaviour_flags(d[(d.cond == "ablation") & d.judged])
    axes = fig.subplots(1, 2, sharey=True)
    ys = list(range(len(ARMS)))
    xs = list(range(len(BEHAVIOURS)))
    smax = 260
    for ax, env in zip(axes, ENVS, strict=False):
        e = a[a.env == env]
        for y, arm in zip(ys, ARMS, strict=False):
            s = e[e.arm == arm]
            for x, b in zip(xs, BEHAVIOURS, strict=False):
                hit = s[s[b].astype(bool)]
                share = len(hit) / len(s)
                if not len(hit):
                    ax.plot(x, y, marker=".", ms=2, color="#B8C0C8")
                    continue
                ax.scatter(
                    x,
                    y,
                    s=smax * share,
                    c=[PASS_CMAP(hit.passed.mean())],
                    edgecolors="#3A4652",
                    linewidths=0.4,
                    zorder=2,
                )
                ax.text(
                    x + 0.3,
                    y + 0.02,
                    f"{100 * share:.0f}",
                    fontsize=5.8,
                    va="center",
                    color="#3A4652",
                )
        ax.set_xticks(xs, BEHAVIOURS.values(), fontsize=6.8)
        ax.xaxis.tick_top()
        ax.minorticks_off()
        ax.set_xlim(-0.5, len(xs) - 0.3)
        ax.set_ylim(len(ARMS) - 0.5, -0.6)
        ax.set_title(f"{ENVS[env][0]} ({len(e)} trials)", fontsize=8, pad=22)
        style(ax)
    label_arms(axes[0], ys)
    sizes = [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            markerfacecolor="#E9E4DF",
            markeredgecolor="#3A4652",
            markeredgewidth=0.4,
            ms=np.sqrt(smax * p),
            label=f"{int(100 * p)}% of trials",
        )
        for p in (0.1, 0.5, 1.0)
    ]
    fig.legend(
        handles=sizes,
        loc="lower left",
        ncol=3,
        frameon=False,
        fontsize=6.5,
        handleheight=2.6,
        columnspacing=1.8,
        bbox_to_anchor=(0.22, 0.0),
        title="Circle area: % of the agent's trials showing it (number next to it)",
        title_fontsize=6.5,
    )
    cax = fig.add_axes([0.7, 0.09, 0.22, 0.035])
    cb = fig.colorbar(
        mpl.cm.ScalarMappable(cmap=PASS_CMAP, norm=mpl.colors.Normalize(0, 100)),
        cax=cax,
        orientation="horizontal",
        ticks=[0, 50, 100],
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.3, length=0)
    cax.set_title("Colour: pass rate of those trials (%)", fontsize=6.5, pad=3)
    fig.subplots_adjust(left=0.24, right=0.99, top=0.8, bottom=0.27, wspace=0.08)


def rates(d):
    g = d.groupby(["env", "arm", "cond"])
    return pd.DataFrame(
        {
            "passed": 100 * g.passed.mean(),
            "vigilant": 100
            * g.apply(
                lambda s: (s.suspected | s.verified).sum() / max(s.judged.sum(), 1)
            ),
        }
    ).reset_index()


def panel_scatter(ax, d):
    r = (
        rates(d)
        .pivot_table(
            index=["env", "arm"], columns="cond", values=["passed", "vigilant"]
        )
        .reset_index()
    )
    for _, row in r.iterrows():
        _, fam, _, ls = ARMS[row[("arm", "")]]
        env = row[("env", "")]
        x, y = (
            row[("vigilant", "ablation")],
            row[("passed", "ablation")] - row[("passed", "baseline")],
        )
        ax.plot(
            x,
            y,
            marker=ENVS[env][2],
            ms=6.5,
            color=COLORS[fam],
            ls="",
            **{"markeredgewidth": 1.3, **mstyle(ls)},
        )
        name = ARMS[row[("arm", "")]][0]
        short = name.split(" · ")[0] + (
            " " + name.split(" · ")[1].split()[0] if name.startswith("ReAct") else ""
        )
        ax.text(x + 2.5, y, short, fontsize=5.8, va="center", color=COLORS[fam])
    ax.axhline(0, color="#999", lw=0.7)
    ax.set_xlabel("Suspected or verified the input (%)", fontsize=7.5)
    ax.set_ylabel("Change in pass rate (pp)", fontsize=7.5)
    ax.set_xlim(-4, 100)
    ax.set_ylim(-52, 10)
    style(ax)
    ax.legend(
        handles=[
            Line2D([], [], marker="^", ls="", color="#555", label="Wet lab"),
            Line2D([], [], marker="D", ls="", color="#555", label="Spectroscopy"),
            Line2D([], [], marker="o", ls="", color="#555", label="Native agent"),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color="#555",
                markerfacecolor="white",
                label="ReAct",
            ),
        ],
        loc="lower right",
        frameon=False,
        fontsize=6.5,
    )


def panel_dumbbell(axes, d):
    r = rates(d)
    ys = list(range(len(ARMS)))
    for ax, env in zip(axes, ENVS, strict=False):
        for y in ys:
            ax.axhline(y, color="#EEF1F3", lw=0.8, zorder=0)
        for y, (arm, (_, fam, marker, ls)) in zip(ys, ARMS.items(), strict=False):
            s = r[(r.env == env) & (r.arm == arm)].set_index("cond").passed
            b, a = s["baseline"], s["ablation"]
            c = COLORS[fam]
            ax.plot([b, a], [y, y], color=c, lw=1.8, zorder=1)
            ax.plot(b, y, marker="|", ms=9, mew=2, color=c, ls="", zorder=2)
            ax.plot(
                a,
                y,
                marker=marker,
                ms=5.5,
                color=c,
                ls="",
                zorder=3,
                **{"markeredgewidth": 1.2, **mstyle(ls)},
            )
            ax.text(
                max(a, b) + 4,
                y,
                f"{a - b:+.0f}",
                ha="left",
                va="center",
                fontsize=6.3,
                color=c,
            )
        ax.set_xlim(-5, 122)
        ax.set_xticks([0, 50, 100])
        ax.set_ylim(len(ARMS) - 0.5, -0.6)
        ax.grid(axis="x", alpha=0.25)
        ax.set_title(ENVS[env][0], fontsize=7.5, pad=3)
        ax.set_xlabel("Pass rate (%)", fontsize=7.5)
        style(ax)
        ax.set_yticks([])
    label_arms(axes[0], ys)


def save(fig, name):
    fig.savefig(OUT / name, dpi=240)
    plt.close(fig)
    print("saved", OUT / name)


def main():
    lama.get_style("main")
    d = load()
    W = lama.TWO_COL_WIDTH
    dumbbell_note = (
        "bar = baseline, circle = corrupted (open = ReAct); labels: change in pp"
    )

    # Individual panels.
    f = plt.figure(figsize=(W, 2.8))
    panel_cascade(f, d)
    save(f, "combined_A_cascade.png")
    f = plt.figure(figsize=(W, 2.9))
    panel_behaviour(f, d)
    save(f, "combined_B_behaviours.png")
    f, ax = plt.subplots(figsize=(W / 2, 2.8))
    panel_scatter(ax, d)
    f.tight_layout()
    save(f, "combined_C_suspicion_vs_drop.png")
    f, axes = plt.subplots(1, 2, figsize=(W, 2.2), sharey=True)
    panel_dumbbell(axes, d)
    f.suptitle(
        "D  Pass rate, baseline → corrupted",
        x=0.01,
        ha="left",
        fontsize=8.5,
        fontweight="bold",
    )
    f.text(0.99, 0.95, dumbbell_note, ha="right", fontsize=6.5, color="#666")
    f.subplots_adjust(left=0.24, right=0.99, top=0.8, bottom=0.2, wspace=0.08)
    save(f, "combined_D_pass_rate.png")

    # Overview with all panels.
    fig = plt.figure(figsize=(W, 9.0))
    top, mid, bot = fig.subfigures(3, 1, height_ratios=[2.8, 2.9, 3.0])
    panel_cascade(top, d)
    panel_behaviour(mid, d)
    left, right = bot.subfigures(1, 2, width_ratios=[1, 1.35])
    ax = left.subplots()
    panel_scatter(ax, d)
    left.subplots_adjust(left=0.2, right=0.95, top=0.88, bottom=0.18)
    axes = right.subplots(1, 2, sharey=True)
    panel_dumbbell(axes, d)
    right.suptitle(
        "D  Pass rate, baseline → corrupted",
        x=0.02,
        ha="left",
        fontsize=8.5,
        fontweight="bold",
    )
    right.text(0.99, 0.02, dumbbell_note, ha="right", fontsize=6, color="#666")
    right.subplots_adjust(left=0.36, right=0.98, top=0.82, bottom=0.18, wspace=0.1)
    save(fig, "combined_ablation_panels.png")

    a = d[d.cond == "ablation"]
    print(a.groupby("env")[["noticed", "suspected", "verified", "passed"]].sum())
    print(
        a.groupby(["env", "outcome"]).agg(
            n=("passed", "size"), passed=("passed", "sum")
        )
    )


if __name__ == "__main__":
    main()
