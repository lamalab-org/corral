"""Draw Figure 4 with the installed CMU Sans Serif regular and bold faces."""

import sys
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.transforms import Affine2D

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[2]
        / "epistemic-annotation/five-panel-source-data"
    ),
)

# isort: split
from environment_names import ENVIRONMENTS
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
# Centre and half-height of each row in panels a and b, in points from the top.
ROWS = ((9, 9), (28.5, 9.5), (51, 12), (75, 9))
ACCENT = "#125f5c"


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


def row_positions(rates, centre, half_height):
    """Stack tied markers symmetrically without shifting their percentages."""
    ties = {}
    for arm, rate in rates.items():
        ties.setdefault(rate, []).append(arm)
    positions = {}
    for arms in ties.values():
        # Leave room for each marker's outline at both edges of the band.
        span = len(arms) - 1
        spacing = min(4.25, (2 * half_height - 4) / max(1, span))
        for i, arm in enumerate(arms):
            positions[arm] = centre + spacing * (i - span / 2)
    return positions


def stage_guide(ax, layout):
    """Number the three nested checks. Task success is a separate outcome."""
    guide = "#6b8792"
    fills = ("#f1f5f7", "#e6edf1", "#dcefea")
    common = {"transform": layout, "clip_on": False}
    for i, fill in enumerate(fills):
        y, radius = ROWS[i]
        ax.add_patch(
            Rectangle(
                (1, y - radius),
                230,
                2 * radius,
                ec="none",
                fc=fill,
                zorder=-2,
                **common,
            )
        )
        final = i == len(fills) - 1
        if not final:
            mid = (y + ROWS[i + 1][0]) / 2
            ax.add_line(
                Line2D(
                    [7.5, 7.5],
                    [y + 4.4, mid + 2],
                    color=guide,
                    lw=0.65,
                    solid_capstyle="butt",
                    zorder=2,
                    **common,
                )
            )
            ax.add_patch(
                Polygon(
                    [(5.9, mid + 1), (9.1, mid + 1), (7.5, mid + 4)],
                    ec="none",
                    fc=guide,
                    zorder=3,
                    **common,
                )
            )
        ax.add_patch(
            Circle(
                (7.5, y),
                4.35,
                ec=ACCENT if final else guide,
                fc=ACCENT if final else "white",
                lw=0.6,
                zorder=3,
                **common,
            )
        )
        ax.text(
            7.5,
            y,
            str(i + 1),
            ha="center",
            va="center",
            size=6,
            color="white" if final else MUTED,
            zorder=4,
            **BOLD,
            **common,
        )
    ax.add_line(
        Line2D(
            [1, 231],
            [65, 65],
            color="#8da9b3",
            lw=0.55,
            solid_capstyle="butt",
            zorder=1,
            **common,
        )
    )


def intervention(fig, panel, top, data):
    label(fig, 1, top, panel, 8.5, **BOLD)
    label(fig, 216, top, "Pooled", 6.6, "center", color=MUTED)
    left, width, height = 80, 113, 84
    ax = percent_axes(fig, left, top + 6, width, height, panel)
    ax.set_ylim(height, 0)
    # Row guides span the labels and pooled column in points. Markers use percentages.
    layout = (
        Affine2D().scale(100 / width, 1).translate(-100 * left / width, 0)
        + ax.transData
    )
    stage_guide(ax, layout)
    labels = (
        "Noticed an anomaly",
        "Suspected a fault",
        "Tested reagent" if panel == "a" else "Remeasured",
        "Passed the task",
    )
    overall = data["all_judged"]
    groups = data["intervention"]
    points = {arm: [] for arm in ARMS}
    for stage, (y, radius), text in zip(STAGES, ROWS, labels, strict=True):
        color = ACCENT if stage == "verified" else INK
        ax.text(
            15,
            y,
            text,
            transform=layout,
            va="center",
            ha="left",
            size=6.9,
            color=color,
            **(BOLD if stage == "verified" else {}),
        )
        ax.text(
            216,
            y,
            f"{100 * overall[stage] / overall['judged']:.0f}%",
            transform=layout,
            va="center",
            ha="center",
            size=7.1,
            color=color,
            **BOLD,
        )
        rates = {arm: 100 * groups[arm][stage] / groups[arm]["judged"] for arm in ARMS}
        positions = row_positions(rates, y, radius)
        for arm in ARMS:
            points[arm].append((rates[arm], positions[arm]))

    # Keep every connector behind the markers and stop at direct verification.
    for i, (arm, series) in enumerate(points.items()):
        params = style(arm)
        line_color = tuple(0.78 * c + 0.22 for c in mpl.colors.to_rgb(params["color"]))
        x, y = zip(*series[:3], strict=True)
        ax.plot(
            x, y, ls=params["ls"], lw=0.72, color=line_color, clip_on=False, zorder=2
        )
        params.update(ms=3, lw=0, ls="none")
        for stage, (rate, position) in zip(STAGES, series, strict=True):
            ax.plot(
                [rate],
                [position],
                gid=f"point-{panel}-{i}-{stage}",
                clip_on=False,
                zorder=4,
                **params,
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
        f"Input checks and submission errors in {ENVIRONMENTS['wetlab']} and {ENVIRONMENTS['spectra_elucidation']}. "
        f"Of {timing['runs']} runs in {ENVIRONMENTS['wetlab']} "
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
