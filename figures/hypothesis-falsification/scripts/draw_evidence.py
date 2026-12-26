"""Draw Figure 4 with the installed CMU Sans Serif regular and bold faces."""

import sys
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[2]
        / "epistemic-annotation/five-panel-source-data"
    ),
)

# isort: split
from figure_style import save_svg
from vector_pdf import save_pdf

INK, MUTED, GRID, BAND = "#192532", "#475e6d", "#dce3e6", "#eaf0f3"
TEAL, BERRY, NAVY = "#166864", "#8b4266", "#253f65"
# Matplotlib classifies the installed CMU Sans Serif Bold face as expanded.
BOLD = {"weight": "bold", "stretch": "expanded"}
WIDTH, HEIGHT = 183 * 72 / 25.4, 400
ARMS = {
    "claude-code/claude-opus-5-5": ("Opus 5.5", TEAL, "o"),
    "codex/gpt-6.1-sol": ("GPT-6.1 Sol", BERRY, "s"),
    "openhands/kimi-k3.1-pro": ("Kimi K3.1 Pro", NAVY, "^"),
    "react/gpt-6.1-sol": ("GPT-6.1 Sol", BERRY, "s"),
    "react/kimi-k3.1-pro": ("Kimi K3.1 Pro", NAVY, "^"),
}
STAGES = ("noticed", "suspected", "verified", "success")
Y = (0, 1, 2, 3.35)


def wilson(n, total):
    z = NormalDist().inv_cdf(0.975)
    centre = (n + z**2 / 2) / (total + z**2)
    radius = z * sqrt(n * (1 - n / total) + z**2 / 4) / (total + z**2)
    return 100 * max(0, centre - radius), 100 * min(1, centre + radius)


def label(fig, x, y, text, size=7, align="left", **kwargs):
    fig.text(
        x / WIDTH, 1 - y / HEIGHT, text, ha=align, va="center", size=size, **kwargs
    )


def axes(fig, x, top, width, height, panel):
    ax = fig.add_axes(
        [x / WIDTH, 1 - (top + height) / HEIGHT, width / WIDTH, height / HEIGHT]
    )
    ax.set_gid(f"panel-{panel}")
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set(color="#8aa0aa", linewidth=0.6)
    ax.tick_params(length=2.2, width=0.55, colors=MUTED, labelsize=6.8)
    ax.set_axisbelow(True)
    return ax


def percent_axes(fig, x, top, width, height, panel):
    ax = axes(fig, x, top, width, height, panel)
    ticks = range(0, 101, 25)
    ax.set(xlim=(0, 100), yticks=[])
    ax.set_xticks(ticks, [f"{k}%" for k in ticks])
    ax.grid(axis="x", color=GRID, lw=0.45)
    return ax


def audit(fig, panel, data, models):
    first = panel == "c"
    x = 306 if first else 419
    width = 90
    label(fig, 242 if first else 414, 7, panel, 8.5, **BOLD)
    ax = percent_axes(fig, x, 13, width, 209, panel)
    ax.set_ylim(len(models) + 0.5, -0.5)
    # Leave a white gutter between the row bands and pooled rules in c and d.
    left, right = (-70, 105) if first else (-5, 109)
    for i, key in enumerate([*models, "pooled"]):
        pooled = key == "pooled"
        row = data["pooled"] if pooled else data["audit"][key]
        if i % 2 == 0:
            ax.fill_between(
                [left, right],
                i - 0.5,
                i + 0.5,
                color=BAND,
                lw=0,
                clip_on=False,
                zorder=-1,
            )
        if pooled:
            ax.plot(
                [left, right], [i - 0.5] * 2, color="#8da9b3", lw=0.6, clip_on=False
            )
        if first:
            name = (
                "All models"
                if pooled
                else f"{models[key]['family']} {models[key]['version']}"
            )
            ax.text(
                -6,
                i,
                name,
                ha="right",
                va="center",
                size=7,
                **(BOLD if pooled else {}),
            )
        for offset, n, total, color, symbol in (
            (-0.21, "failed_resolved", "resolved", TEAL, "o"),
            (0.21, "conflict", "checked_failures", BERRY, "s"),
        ):
            rate = 100 * row[n] / row[total]
            lo, hi = wilson(row[n], row[total])
            ax.errorbar(
                rate,
                i + offset,
                xerr=[[rate - lo], [hi - rate]],
                color=color,
                elinewidth=0.65,
                capsize=1.6,
                capthick=0.6,
                marker=symbol,
                ms=3.7,
                clip_on=False,
                mfc="white" if symbol == "o" else color,
                mec=color if symbol == "o" else "white",
                mew=0.7 if symbol == "o" else 0.3,
            )
            if pooled:
                ax.annotate(
                    f"{rate:.0f}%",
                    (lo, i + offset),
                    xytext=(-4, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    size=6.9,
                    color=color,
                    **BOLD,
                )


def style(arm):
    _, color, marker = ARMS[arm]
    react = arm.startswith("react/")
    return {
        "marker": marker,
        "ms": 3.2,
        "color": color,
        "lw": 0.8,
        "ls": "--" if react else "-",
        "mfc": "white" if react else color,
        "mec": color if react else "white",
        "mew": 0.6 if react else 0.25,
    }


def intervention(fig, panel, top, data):
    label(fig, 1, top, panel, 8.5, **BOLD)
    label(fig, 216, top, "Pooled", 6.6, "center", color=MUTED)
    ax = percent_axes(fig, 70, top + 6, 122, 84, panel)
    ax.set_ylim(3.83, -0.48)
    ax.axhline(
        2.68, lw=0.65, color="#a6bac1", ls=":", xmin=-0.04, xmax=1.29, clip_on=False
    )
    for i, arm in enumerate(ARMS):
        group = data["intervention"][arm]
        rates = [100 * group[k] / group["judged"] for k in STAGES]
        # Separate coincident estimates vertically, leaving the percentage unchanged.
        y = [v + (i - 2) * 0.18 for v in Y]
        ax.plot(rates[:3], y[:3], clip_on=False, **style(arm))
        ax.plot(rates[3], y[3], clip_on=False, **style(arm))
    overall = data["all_judged"]
    rows = (
        "Noticed an anomaly",
        "+ suspected a fault",
        "+ tested reagent" if panel == "a" else "+ remeasured",
        "Passed the task",
    )
    for stage, y, text in zip(STAGES, Y, rows, strict=True):
        ax.text(-6, y, text, ha="right", va="center", size=6.9)
        ax.text(
            120,
            y,
            f"{100 * overall[stage] / overall['judged']:.0f}%",
            ha="center",
            va="center",
            size=7.1,
            **BOLD,
        )


def legends(fig):
    # Line up the same models in the two rows of the intervention key.
    for y, agent in [(248, "Native"), (261, "ReAct")]:
        label(fig, 6, y, agent, 6.8, **BOLD)
    positions = [42, 102, 170, 102, 170]
    for (arm, (name, _, _)), x in zip(ARMS.items(), positions, strict=True):
        y = 261 if arm.startswith("react/") else 248
        fig.add_artist(
            Line2D(
                [(x + dx) / WIDTH for dx in (-7, 0, 7)],
                [1 - y / HEIGHT] * 3,
                transform=fig.transFigure,
                markevery=[1],
                **style(arm),
            )
        )
        label(fig, x + 11, y, name, 6.8)
    for y, symbol, color, text in (
        (248, "o", TEAL, "Incorrect submissions when only one candidate remained"),
        (261, "s", BERRY, "Checkable errors ruled out by the observations"),
    ):
        fig.add_artist(
            Line2D(
                [276 / WIDTH],
                [1 - y / HEIGHT],
                transform=fig.transFigure,
                marker=symbol,
                ms=3.7,
                color=color,
                mfc="white" if symbol == "o" else color,
            )
        )
        label(fig, 284, y, text, 7)


def replay(fig, data):
    label(fig, 1, 284, "e", 8.5, **BOLD)
    ax = axes(fig, 35, 287, 474, 87, "e")
    last = len(data["ruled_out"]) - 1
    common = data["last_common_step"]
    steps = range(last + 1)
    ax.set(xlim=(0, last), ylim=(0, data["runs"]))
    ax.set_xticks([0, common, *range(10, last, 10), last])
    ax.set_yticks([i * data["runs"] / 4 for i in range(5)])
    ax.set_xlabel("Laboratory operations completed", size=7.3, color=INK)
    ax.set_ylabel("Cumulative runs", size=7.3, color=INK)
    ax.spines["left"].set(visible=True, color="#8aa0aa", linewidth=0.6)
    ax.grid(axis="y", color=GRID, lw=0.45)
    ax.fill_between(
        steps,
        data["identified"],
        data["ruled_out"],
        step="post",
        color=BAND,
        lw=0,
        zorder=0,
    )
    ax.axvline(common, color="#8da9b3", lw=0.8)
    ax.get_xticklabels()[1].set(color=INK, **BOLD)
    for key, name, color, symbol in (
        ("ruled_out", "Submitted mixture ruled out", BERRY, "s"),
        ("identified", "Correct mixture identified", TEAL, "o"),
    ):
        counts = data[key]
        ax.step(steps, counts, where="post", color=color, lw=1.1, clip_on=False)
        ax.plot(
            [common, last],
            [counts[common], counts[-1]],
            marker=symbol,
            ms=4.5,
            color=color,
            ls="none",
            mec="white",
            mew=0.55,
            clip_on=False,
        )
        ax.annotate(
            str(counts[common]),
            (common, counts[common]),
            xytext=(-4, 4),
            ha="right",
            va="center",
            textcoords="offset points",
            size=7.5,
            color=color,
            **BOLD,
        )
        # Keep the labels and totals aligned just below the two plateaus.
        for text, dx in ((name, -21), (str(counts[-1]), -1)):
            ax.annotate(
                text,
                (last, counts[-1]),
                xytext=(dx, -8),
                textcoords="offset points",
                ha="right",
                va="center",
                color=color,
                size=7.5,
                **({} if text == name else BOLD),
            )


def render(data, stem):
    """Draw the five panels using only the supplied counts, curves and labels."""
    models = data["models"]
    mpl.rcParams.update(
        {
            "font.family": "CMU Sans Serif",
            "font.size": 8,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": INK,
            "svg.hashsalt": "corral-evidence",
            "lines.scale_dashes": False,
        }
    )
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    intervention(fig, "a", 7, data["WetLab"])
    intervention(fig, "b", 132, data["Spectra"])
    audit(fig, "c", data["WetLab"], models)
    audit(fig, "d", data["Spectra"], models)
    legends(fig)
    timing = data["WetLab"]["replay"]
    replay(fig, timing)
    title = "Figure 4. Responses to faulty inputs and contradictory observations"
    step = timing["last_common_step"]
    description = (
        "Input checks and submission errors in qualitative analysis and spectroscopy. "
        f"Of {timing['runs']} ReAct and native coding runs in qualitative analysis "
        f"with a contradicted answer, by operation {step} the observations had ruled "
        f"out the submitted mixture in {timing['ruled_out'][step]} runs and identified "
        f"the true mixture among tested alternatives in {timing['identified'][step]}."
    )
    save_pdf(
        fig,
        stem.with_suffix(".pdf"),
        {"Title": title, "Subject": description},
    )
    save_svg(fig, stem.with_suffix(".svg"), title, description, {})
    plt.close(fig)
