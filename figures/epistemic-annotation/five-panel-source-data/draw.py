"""Render the final five-panel figure from the matched Mini trials.

Run python -B draw.py to rebuild the SVG next to the workflow artwork.
Use --formats svg pdf png for all exports. The first run downloads the
pinned Mini annotations and execution summary. All arms use 54 tasks across
nine environments. See figures/README.md for the release details.

Use the project environment with numpy, pyarrow, huggingface_hub, Matplotlib,
fontTools, lama-aesthetics and CMU Sans Serif (including the bold face).
"""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import numpy as np
import scientist_baselines as scientists
from aggregate import FAMILIES, MATCHED_TASKS, release_dates, releases, summarize
from category_panels import PANEL_C_LEFT, category_prevalence
from environment_names import ENVIRONMENTS
from figure_style import CODING, FIG, REACT, axes, export, figure, letter
from matplotlib.lines import Line2D
from matplotlib.path import Path as MarkerPath
from workflow import workflow


def release_comparison(fig, data, titles):
    """Fit each trial rate against elapsed time, weighting releases equally."""
    series = (
        ("Pass@1", "#244964", "o", "-"),
        ("Warranted reasoning", "#a44624", "s", (0, (3, 1.65))),
    )
    # Each pair of points shares one model label. Only labels move, never dates.
    label_offsets = {
        "gpt-5-2025-08-07": (4, 7, "center"),
        "kimi-k2-0905": (5, -1, "left"),
        "claude-opus-4-5-20251101": (0, 5, "center"),
        "kimi-k2.5": (0, 6, "center"),
        "claude-opus-4-7": (0, 7, "right"),
        "gpt-5.6-sol": (1, 5, "right"),
        "claude-opus-5-5": (-4, 1, "right"),
        "gpt-6.1-sol": (3, 5, "right"),
        "kimi-k3.1-pro": (-4, -8, "right"),
    }
    models = releases()
    released = release_dates()
    dates = [released[model] for _, _, model, _ in models]
    x = mdates.date2num(dates)
    years = (x - x[0]) / 365.25
    slopes, intercepts = np.polyfit(years, data.release_rates, 1)
    ax = axes(fig, 346, 201, 168, 141, "panel-c")
    ax.set(
        xlim=(x[0] - 25, x[-1] + 20),
        ylim=(0, 80),
        yticks=range(0, 81, 20),
        ylabel="Trials (%)",
        xlabel="Model release date",
    )
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 5, 9]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.tick_params(length=2.2)
    ax.spines["bottom"].set_bounds(x[0], x[-1])
    ax.spines["bottom"].set_position(("outward", 4))
    ax.grid(axis="y", color="#dce3e6", linewidth=0.4)
    handles = []
    for k, (name, color, marker, style) in enumerate(series):
        symbol = {
            "marker": marker,
            "color": color,
            "ms": 3.55,
            "mec": "white",
            "mew": 0.45,
        }
        label = f"{name}\n{slopes[k]:+.1f} pp/year"
        handles.append(Line2D([], [], **symbol, lw=1.2, ls=style, label=label))
        trend_id = f"panel-c-line-{k + 1}"
        ax.plot(
            x[[0, -1]],
            intercepts[k] + slopes[k] * years[[0, -1]],
            color=color,
            ls=style,
            lw=1.15,
            gid=trend_id,
        )
        titles[trend_id] = (
            f"{name} linear trend, {slopes[k]:+.1f} percentage points per year"
        )
        for i, (family, version, model, _) in enumerate(models):
            rate = data.release_rates[i, k]
            gid = f"panel-c-{k + 1}-{model}"
            ax.plot(x[i], rate, **symbol, ls="none", gid=gid, zorder=4 - k)
            titles[gid] = (
                f"{family} {version}, {dates[i].isoformat()}, {name} {rate:.1f}%"
            )
    for i, (family, version, model, _) in enumerate(models):
        dx, dy, align = label_offsets[model]
        ax.annotate(
            f"{family.removeprefix('Claude ')} {version}",
            (x[i], data.release_rates[i, 0]),
            xytext=(dx, dy),
            textcoords="offset points",
            color="black",
            size=6.6,
            ha=align,
            va="bottom",
            zorder=5,
        )
    ax.legend(
        handles=handles,
        ncols=2,
        loc="center",
        bbox_to_anchor=(0.45, 1.148),
        fontsize=7.1,
        handlelength=1.9,
        columnspacing=2,
        labelspacing=0.5,
        borderpad=0,
        handletextpad=0.45,
    )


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


def draw(data):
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
    with mpl.rc_context(
        {
            "axes.labelsize": 7.7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7.1,
            "legend.fontsize": 7.3,
        }
    ):
        release_comparison(fig, data, titles)
        handles = profile(fig, data.cheating, "d", 28, "Cheating (%)", [0, 5, 10, 15])
        profile(
            fig,
            data.shortcuts,
            "e",
            293,
            "Shortcuts (%)\n" + ENVIRONMENTS["inference_opt"],
            [0, 25, 50, 75, 100],
        )
        add_references(fig, "d", "cheating flag", extra.cheating, titles)
        add_references(
            fig,
            "e",
            f"{ENVIRONMENTS['inference_opt']} shortcuts",
            extra.shortcuts,
            titles,
        )
        outcome_legend(fig, handles)
    coverage = (
        f"All 20 model and scaffold combinations cover {MATCHED_TASKS} tasks "
        f"across {len(ENVIRONMENTS)} environments, including {ENVIRONMENTS['afm']}. "
        "Each task has five trials per combination."
    )
    description = (
        "Panel a shows two analyses of the same conversation. In the warrant graph, evidence (E1) "
        "informs a judgment (J) that motivates a test (T). "
        "The crossed edge illustrates a hypothetical missing link from the result (E2) to a later judgment. "
        "Global epistemic behavior analysis reviews the full trace for behaviors such as repeating a failed action despite feedback. "
        f"{coverage} AI Scientist and Denario use Claude Opus 4.7. "
        "In b, d and e the orange diamond marks AI Scientist and the purple plus marks Denario. "
        "Panel b shows average indicator rates for each category. Model points average the two original scaffolds equally. "
        "Panel c compares Pass@1 with a proxy for warranted reasoning, the percentage of annotated traces "
        "with none of the ten annotated reasoning breakdowns. Tasks and both original scaffolds receive equal weight. "
        "Points show the observed rates. Each line is a separate least-squares fit against release date, "
        "with equal weight per model. The slopes are in percentage points per year. "
        f"Panel e uses six {ENVIRONMENTS['inference_opt']} tasks per scaffold."
    )
    return fig, description, titles


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--formats", nargs="+", choices=("svg", "pdf", "png"), default=["svg"]
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--include-afm",
        action="store_true",
        help="AFM is included by default. Keep the legacy with-afm output directory.",
    )
    args = parser.parse_args()
    groups = scientists.matched_mini()
    data = summarize(
        [row for group in groups.values() for row in group],
        scientist_arms=[(scientists.OPUS, agent) for agent in scientists.LABELS],
    )
    fig, description, titles = draw(data)
    output_dir = args.output_dir or (FIG / "with-afm" if args.include_afm else FIG)
    export(fig, output_dir, args.formats, description, titles)
