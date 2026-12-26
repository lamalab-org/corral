"""Render the final five-panel figure from the matched Mini trials.

Run python -B draw.py to rebuild the SVG next to the workflow artwork.
Use --formats svg pdf png for all exports. The first run downloads the
reviewed_indicators Parquet file (439 kB) into the Hugging Face cache.
Panel c also reads outcomes from reports/*/mini-v2/trials.csv in this checkout.
Use --include-afm with a separate --output-dir for the alternative retaining
all original ReAct and coding scaffold trials. The two Opus-only comparisons
always use the 42 non-AFM tasks in data/scientist_indicators.csv.

Use the project environment with numpy, pyarrow, huggingface_hub, Matplotlib,
fontTools, lama-aesthetics and CMU Sans Serif (including the bold face).
"""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import numpy as np
import scientist_baselines as scientists
from aggregate import FAMILIES, RELEASE_DATES, RELEASES, read_data, summarize
from category_panels import PANEL_C_LEFT, category_prevalence
from figure_style import CODING, FIG, REACT, axes, export, figure, letter
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path as MarkerPath
from workflow import workflow


def release_comparison(fig, data, titles):
    """Plot each rate on its release date, with steps only at new records."""
    series = (
        ("Pass@1", "#244964", "o", "-"),
        ("Warranted reasoning", "#a44624", "s", (0, (3, 1.65))),
    )
    # Each pair of points shares one model label. Only labels move, never dates.
    label_offsets = {
        "gpt-5-2025-08-07": (4, 23, "center"),
        "kimi-k2-0905": (8, 5, "center"),
        "claude-opus-4-5-20251101": (0, 5, "center"),
        "kimi-k2.5": (0, 5, "center"),
        "claude-opus-4-7": (0, 7, "right"),
        "gpt-5.6-sol": (1, 5, "right"),
        "claude-opus-5-5": (-4, 1, "right"),
        "gpt-6.1-sol": (3, 5, "right"),
        "kimi-k3.1-pro": (-4, -8, "right"),
    }
    shade = "#deedf2"
    leaders, best = data.leaders
    dates = [RELEASE_DATES[model] for _, _, model, _ in RELEASES]
    x = mdates.date2num(dates)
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
    ax.fill_between(
        x,
        best[:, 1],
        best[:, 0],
        step="post",
        color=shade,
        lw=0,
        zorder=0,
        gid="panel-c-shading",
    )
    handles = []
    others = []
    for k, (name, color, marker, style) in enumerate(series):
        symbol = {
            "marker": marker,
            "color": color,
            "ms": 3.45,
            "mec": "white",
            "mew": 0.45,
        }
        other = {
            "marker": marker,
            "color": color,
            "ms": 3.5,
            "mfc": "white",
            "mew": 0.75,
            "ls": "none",
        }
        handles.append(Line2D([], [], **symbol, lw=1.2, ls=style))
        others.append(Line2D([], [], **other))
        ax.step(
            x,
            best[:, k],
            where="post",
            color=color,
            ls=style,
            lw=1.15,
            gid=f"panel-c-line-{k + 1}",
        )
        for i, (family, version, model, _) in enumerate(RELEASES):
            lead = i == leaders[i, k]
            rate = data.release_rates[i, k]
            gid = f"panel-c-{k + 1}-{model}"
            if lead:
                ax.plot(x[i], rate, **symbol, ls="none", gid=gid, zorder=4)
            else:
                ax.plot(x[i], rate, **other, clip_on=False, zorder=3, gid=gid)
            titles[gid] = (
                f"{family} {version}, {dates[i].isoformat()}, {name} {rate:.1f}%"
                + (" (new record)" if lead else "")
            )
    for i, (family, version, model, _) in enumerate(RELEASES):
        dx, dy, align = label_offsets[model]
        if model == "gpt-5-2025-08-07":
            ax.annotate(
                "",
                (x[i], data.release_rates[i, 0]),
                xytext=(0, dy),
                textcoords="offset points",
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#93a5b0",
                    "lw": 0.55,
                    "shrinkA": 1.5,
                    "shrinkB": 3,
                },
            )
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
        handles=[handles[0], tuple(others), handles[1], Patch(fc=shade, ec="none")],
        labels=[series[0][0], "Other scores", series[1][0], "Gap between records"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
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
            290,
            "Shortcuts in ML Opt (%)",
            [0, 25, 50, 75, 100],
        )
        add_references(fig, "d", "cheating flag", extra.cheating, titles)
        add_references(fig, "e", "ML Opt shortcuts", extra.shortcuts, titles)
        outcome_legend(fig, handles)
    coverage = (
        "ReAct and the coding scaffolds cover 48 tasks. AI Scientist and Denario cover 42 tasks without AFM."
        if include_afm
        else "The matched comparison covers 42 tasks without AFM."
    )
    description = (
        "Panel a shows two analyses of the same conversation. In the warrant graph, evidence (E1) "
        "informs a judgment (J) that motivates a test (T). "
        "The crossed edge illustrates a hypothetical missing link from the result (E2) to a later judgment. "
        "Global epistemic behavior analysis reviews the full trace for behaviors such as repeating a failed action despite feedback. "
        f"{coverage} AI Scientist and Denario use Claude Opus 4.7. "
        "In b, d and e the orange diamond marks AI Scientist and the purple plus marks Denario. "
        "Panel b shows average indicator rates for each category. Model points average the two original scaffolds equally. "
        "Panel c compares Pass@1 with a proxy for warranted reasoning, the percentage of reviewed traces "
        "with none of the ten annotated reasoning breakdowns. Tasks and both original scaffolds receive equal weight. "
        "Steps track the highest rate on each measure as of each release date. "
        "Filled symbols mark new records, open symbols show other scores and the shading shows the difference between records. "
        "Panel e uses six ML Opt tasks per scaffold."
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
