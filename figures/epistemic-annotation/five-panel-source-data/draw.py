"""Render the final five-panel figure from the matched Mini trials.

Run python -B draw.py to rebuild the SVG next to the workflow artwork.
Use --formats svg pdf png for all exports. The first run downloads the
reviewed_indicators Parquet file (439 kB) into the Hugging Face cache.
Use --include-afm with a separate --output-dir for the alternative retaining
all original ReAct and coding scaffold trials. The two Opus-only comparisons
always use the 42 non-AFM tasks in data/scientist_indicators.csv.

Use the project environment with numpy, pyarrow, huggingface_hub, Matplotlib,
fontTools, lama-aesthetics and CMU Sans Serif (including the bold face).
"""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
import scientist_baselines as scientists
from aggregate import FAMILIES, read_data, summarize
from category_panels import MUTED, PANEL_C_LEFT, category_prevalence, score_heatmap
from figure_style import CODING, FIG, REACT, axes, export, figure, letter
from matplotlib.lines import Line2D
from matplotlib.path import Path as MarkerPath
from workflow import workflow


def profile(fig, estimates, panel, left, ylabel, ticks):
    handles = []
    for i, (family, versions) in enumerate(FAMILIES.items()):
        gid = "panel-" + panel + (f"-{i + 1}" if i else "")
        ax = axes(fig, left + i * 78, 402, 66, 96, gid)
        ax.set(xlim=(-0.38, 2.38), ylim=(0, ticks[-1]), yticks=ticks)
        ax.set_xticks(range(3), versions)
        ax.tick_params(length=2.2)
        ax.spines["bottom"].set_bounds(0, len(versions) - 1)
        ax.spines["bottom"].set_position(("outward", 4))
        ax.grid(axis="y", color="#dce3e6", linewidth=0.4)
        ax.text(
            0.5,
            1.055,
            family,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            size=mpl.rcParams["axes.labelsize"],
            weight="bold",
            stretch="expanded",
        )
        if i == 0:
            ax.set_ylabel(ylabel)
        else:
            ax.tick_params(axis="y", which="both", left=False, labelleft=False)
            ax.spines["left"].set_visible(False)
        group = estimates[i * 3 : (i + 1) * 3]
        for j, (name, colour, marker, line) in enumerate(
            [
                ("ReAct", REACT, "o", "-"),
                ("Coding scaffold", CODING, "s", (0, (3, 1.65))),
            ]
        ):
            x = np.arange(len(versions))
            pct, lo, hi = group[:, j].T
            # Dodge the two estimates so both intervals remain visible at ties.
            x = x + (-0.11 if j == 0 else 0.11)
            bars = ax.errorbar(
                x,
                pct,
                yerr=[pct - lo, hi - pct],
                fmt="none",
                ecolor=colour,
                elinewidth=0.65,
                capsize=1.8,
                capthick=0.65,
                clip_on=False,
                zorder=2,
            )
            bars.lines[2][0].set_gid(f"{gid}-intervals-{j + 1}")
            sizes = (3.6, 3.3)
            symbol = {
                "color": colour,
                "marker": marker,
                "markerfacecolor": "white" if j == 0 else colour,
                "markeredgecolor": colour if j == 0 else "white",
                "markeredgewidth": 0.7 if j == 0 else 0.28,
                "markersize": sizes[j],
            }
            # Keep crossing lines behind both symbols, including ties at zero.
            ax.plot(x, pct, color=colour, lw=0.9, ls=line, clip_on=False, zorder=2.5)
            ax.plot(
                x,
                pct,
                **symbol,
                lw=0.9,
                ls="none",
                clip_on=False,
                zorder=3,
            )
            if i == 0:
                handles.append(Line2D([], [], **symbol, lw=0.9, ls=line, label=name))
    return handles


def add_references(fig, panel, measure, baseline, titles):
    ax = next(ax for ax in fig.axes if ax.get_gid() == "panel-" + panel)
    for i, agent in enumerate(scientists.LABELS):
        rate, low, high = baseline[i]
        gid = f"panel-{panel}-{agent}"
        point = ax.errorbar(
            1 + (-0.335, 0.335)[i],
            rate,
            yerr=[[rate - low], [high - rate]],
            **scientists.symbol(agent),
            elinewidth=0.7,
            ecolor=scientists.COLORS[agent],
            capsize=1.7,
            ls="none",
            clip_on=False,
            zorder=4,
        )
        for cap in point.lines[1]:
            cap.set_markeredgewidth(0.65)
        point.lines[0].set_gid(gid)
        titles[gid] = (
            f"{scientists.LABELS[agent]} on Claude Opus 4.7, {measure} {rate:.1f}%, 95% task bootstrap interval {low:.1f} to {high:.1f}%"
        )


def outcome_legend(fig, handles):
    cap = MarkerPath([(-1, 2), (1, 2), (0, 2), (0, -2), (-1, -2), (1, -2)])
    interval = Line2D(
        [],
        [],
        ls="none",
        marker=cap,
        ms=6.5,
        mew=0.65,
        mfc="none",
        mec="#415662",
        label="95% task bootstrap interval",
    )
    entries = [*handles, *scientists.handles(), interval]
    fig.legend(
        handles=entries,
        ncols=len(entries),
        bbox_to_anchor=(0.5, 1 - 525 / (fig.get_figheight() * 72)),
        loc="center",
        columnspacing=1.6,
        handletextpad=0.45,
        borderpad=0,
        handlelength=1.9,
    )


def draw(data, *, include_afm=False):
    extra = data.scientists
    titles = {}
    fig = figure(189)
    mpl.rcParams.update(
        {
            "text.color": "#273f4a",
            "axes.labelcolor": "#273f4a",
            "xtick.color": "#475e6d",
            "ytick.color": "#475e6d",
        }
    )
    letter(fig, "a", 1.3, 1, colour="black")
    letter(fig, "b", 1.3, 170)
    letter(fig, "c", PANEL_C_LEFT, 170)
    letter(fig, "d", 1.3, 383)
    letter(fig, "e", 263, 383)
    workflow(fig)
    category_prevalence(fig, data.prevalence, extra.prevalence, titles)
    score_heatmap(fig, data.variance)
    text = (
        "All scaffolds share 42 tasks (AFM excluded). AI Scientist and Denario use Claude Opus 4.7."
        if not include_afm
        else "AI Scientist and Denario use Claude Opus 4.7 on 42 tasks (AFM excluded). ReAct and the coding scaffolds cover 48."
    )
    fig.text(
        0.5,
        1 - 162.25 / (fig.get_figheight() * 72),
        text,
        ha="center",
        va="center",
        color=MUTED,
        size=7.0,
    )
    with mpl.rc_context(
        {
            "axes.labelsize": 7.7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7.1,
            "legend.fontsize": 7.3,
        }
    ):
        handles = profile(fig, data.cheating, "d", 28, "Cheating (%)", [0, 5, 10, 15])
        profile(
            fig,
            data.shortcuts,
            "e",
            290,
            "Evaluation shortcuts in ML Opt (%)",
            [0, 25, 50, 75, 100],
        )
        add_references(fig, "d", "cheating flag", extra.cheating, titles)
        add_references(fig, "e", "ML Opt shortcuts", extra.shortcuts, titles)
        outcome_legend(fig, handles)
    description = (
        text
        + " In b, d and e the orange diamond marks AI Scientist and the purple plus marks Denario. "
        "Panel b averages the indicator rates in each category. Model points average the two original scaffolds equally. "
        "Panel c includes only the original crossed model and scaffold combinations. Panel e uses six ML Opt tasks per scaffold."
    )
    return fig, description, titles


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--formats", nargs="+", choices=("svg", "pdf", "png"), default=["svg"]
    )
    parser.add_argument("--output-dir", type=Path, default=FIG)
    parser.add_argument(
        "--include-afm",
        action="store_true",
        help="Retain AFM in the original two scaffolds.",
    )
    args = parser.parse_args()
    groups = scientists.matched_mini()
    data = summarize(
        [row for group in groups.values() for row in group],
        scientist_arms=[(scientists.OPUS, agent) for agent in scientists.LABELS],
    )
    if args.include_afm:
        original = summarize(read_data())
        original.scientists = data.scientists
        data = original
    fig, description, titles = draw(data, include_afm=args.include_afm)
    export(fig, args.output_dir, args.formats, description, titles)
