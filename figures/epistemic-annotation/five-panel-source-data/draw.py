"""Render the final five-panel figure from MrtinoRG/corral-annotations.

Run python -B draw.py to rebuild the SVG next to the workflow artwork.
Use --formats svg pdf png for all exports. The first run downloads the
reviewed_indicators Parquet file (439 kB) into the Hugging Face cache.

Use the project environment with numpy, pyarrow, huggingface_hub, Matplotlib,
fontTools, lama-aesthetics and CMU Sans Serif (including the bold face).
"""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
from aggregate import FAMILIES, read_data, summarize
from category_panels import PANEL_C_LEFT, category_prevalence, score_heatmap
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
    )
    fig.legend(
        [*handles, interval],
        ["ReAct", "Coding scaffold", "95% task bootstrap interval"],
        loc="lower center",
        ncols=3,
        borderaxespad=0.55,
        columnspacing=3,
        handlelength=2.6,
    )


def draw(data):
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
    category_prevalence(fig, data.prevalence)
    score_heatmap(fig, data.variance)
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
        outcome_legend(fig, handles)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--formats", nargs="+", choices=("svg", "pdf", "png"), default=["svg"]
    )
    parser.add_argument("--output-dir", type=Path, default=FIG)
    args = parser.parse_args()
    export(draw(summarize(read_data())), args.output_dir, args.formats)
