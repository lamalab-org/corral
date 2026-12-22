"""Layout, scaffold styles, performance and testing depth for feedback.py."""

from metrics import THRESHOLDS
from sources import AGENTS, MODELS

# isort: split
# sources locates the sibling annotation figure's plotting modules.
import matplotlib as mpl
import numpy as np
import scientist_baselines as scientists
from category_panels import HEADING as BOLD
from category_panels import INK, MUTED
from figure_style import CODING, REACT, W, axes, figure, letter
from matplotlib.lines import Line2D

GRID = "#dce3e6"
LABELS = {"react": "ReAct", "native": "Native", "epistemic": "Epistemic"}


OPUS_ROW = list(MODELS).index(scientists.OPUS)
MODEL_NAMES = [*MODELS.values(), "Mean"]
HEIGHT = 116
TOP = 155
# Reserve space for the two additional Opus 4.7 rows in both panels.
ROW_HEIGHTS = [27.2 if m == scientists.OPUS else 14.2 for m in MODELS]
EDGES = np.r_[0, np.cumsum([*ROW_HEIGHTS, 17.8])]
CENTRES = (EDGES[1:] + EDGES[:-1]) / 2
MEAN_ROW = len(MODELS)
LINE = "#b7cbd0"
BAND = "#ebf1f4"
SHADED_ROWS = range(0, MEAN_ROW, 2)


def symbol(j):
    """Keep the original baseline markers and use navy triangles for Epistemic."""
    color = (REACT, CODING, "#253f65")[j]
    return {
        "color": color,
        "marker": ("o", "s", "^")[j],
        "markerfacecolor": "white" if j == 0 else color,
        "markeredgecolor": color if j == 0 else "white",
        "markeredgewidth": (0.7, 0.28, 0.32)[j],
        "markersize": (3.6, 3.3, 4.8)[j],
    }


def key(fig, handles, centre, top, **kwargs):
    return fig.legend(
        handles=handles,
        ncols=len(handles),
        loc="center",
        bbox_to_anchor=(
            centre / (fig.get_figwidth() * 72),
            1 - top / (fig.get_figheight() * 72),
        ),
        columnspacing=1.5,
        handletextpad=0.45,
        borderpad=0,
        **kwargs,
    )


def signed(value):
    return (
        "0.0" if abs(value) < 0.05 else f"{value:+.1f}".replace("-", "\N{MINUS SIGN}")
    )


def model_bands(ax, xmin=0, xmax=1):
    """Align the background behind each model's labels and estimates in c and d."""
    for i in SHADED_ROWS:
        ax.axhspan(
            EDGES[i],
            EDGES[i + 1],
            xmin=xmin,
            xmax=xmax,
            fc=BAND,
            linewidth=0,
            clip_on=False,
            zorder=0,
            gid=f"{ax.get_gid()}-band-{i}",
        )


def scaffold_key(fig):
    main = [
        Line2D([], [], **symbol(j), ls="none", label=LABELS[arm])
        for j, arm in enumerate(AGENTS)
    ]
    key(fig, [*main, *scientists.handles()], W / 2, 137, handlelength=1, fontsize=7.35)


def performance_panel(fig, performance, extra, titles):
    letter(fig, "c", 1.3, 145)
    ax = axes(fig, 67, TOP, 168, HEIGHT, "panel-c")
    ax.set(
        xlim=(-10, 50),
        xticks=range(-10, 51, 10),
        ylim=(HEIGHT, 0),
        yticks=[],
        xlabel=r"Pass$\,^5$ difference (percentage points)",
    )
    ax.text(
        20,
        -5.7,
        "Epistemic minus each baseline",
        size=7.1,
        va="center",
        ha="center",
        **BOLD,
    )
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=2.2)
    ax.grid(axis="x", color=GRID, linewidth=0.4)
    ax.axvline(0, color="#758d99", lw=0.65, zorder=1.7)
    xmin, xmax = -0.375, 1.10
    model_bands(ax, xmin, xmax)
    ax.axhline(
        EDGES[MEAN_ROW], color=LINE, lw=0.55, xmin=xmin, xmax=xmax, clip_on=False
    )
    for i, (name, centre) in enumerate(zip(MODEL_NAMES, CENTRES, strict=True)):
        opts = BOLD if i == MEAN_ROW else {}
        ax.text(
            -0.055,
            centre,
            name,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            color=INK,
            size=7.1,
            **opts,
        )
        agents = list(AGENTS[:2])
        if i == OPUS_ROW:
            agents.extend(scientists.LABELS)
        for j, agent in enumerate(agents):
            if j < 2:
                arm = LABELS[agent]
                rate, lo, hi = [v[i, j] for v in performance]
                style = symbol(j)
            else:
                rate, lo, hi = extra["performance"][:, j - 2]
                arm = scientists.LABELS[agent]
                style = scientists.symbol(agent)
            y = centre + (j - (len(agents) - 1) / 2) * (6.45 if i == OPUS_ROW else 6.85)
            if not -10 <= lo <= rate <= hi <= 50:
                raise ValueError(f"Check axis limits for {name} in panel c")
            bar = ax.errorbar(
                rate,
                y,
                xerr=[[rate - lo], [hi - rate]],
                **style,
                ls="none",
                elinewidth=0.65,
                ecolor=style["color"],
                capsize=1.75,
                capthick=0.65,
                zorder=3,
            )
            for cap in bar.lines[1]:
                cap.set_markeredgewidth(0.65)
            gid = f"panel-c-interval-{i}-{j}"
            bar.lines[2][0].set_gid(gid)
            titles[gid] = (
                f"{name}, Epistemic minus {arm} {signed(rate)} pp, paired 95% interval {signed(lo)} to {signed(hi)} pp"
            )
            ax.annotate(
                signed(rate),
                (hi, y),
                xytext=(3.6, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                color=style["color"],
                size=6.7,
                bbox={
                    "boxstyle": "square,pad=0.01",
                    "fc": BAND if i in SHADED_ROWS else "white",
                    "ec": "none",
                },
                **opts,
            )


def curve_axes(ax):
    """End the axes and grid at the outer ticks, with room for offset markers."""
    first, last = ax.get_xticks()[[0, -1]]
    ax.spines["bottom"].set_bounds(first, last)
    ax.spines["left"].set_bounds(*ax.get_yticks()[[0, -1]])
    ax.spines["bottom"].set_position(("outward", 3))
    ax.tick_params(length=2.2)
    ax.grid(axis="y", color=GRID, linewidth=0.4)
    left, right = ax.get_xlim()
    for line in ax.get_ygridlines():
        line.set_xdata([0, (last - left) / (right - left)])


def series(ax, j, x, y, low, high, label):
    """Draw the testing depth curve and its pointwise interval."""
    style = symbol(j)
    ax.fill_between(
        x,
        low,
        high,
        color=style["color"],
        alpha=0.2,
        linewidth=0,
    )
    if j < 2:
        # Separate overlapping baseline markers only. Keep both lines and
        # their confidence bands centered on the actual test thresholds.
        offset = (0.1, -0.1)[j] * (x > 1)
        ax.plot(x + offset, y, **style, ls="none", clip_on=False, zorder=5)
        style["markevery"] = []
    (line,) = ax.plot(
        x,
        y,
        **style,
        lw=0.94,
        ls=(0, (3, 1.65)) if AGENTS[j] == "native" else "-",
        label=label,
        gid=f"panel-f-{AGENTS[j]}",
        clip_on=False,
        zorder=4,
    )
    return line


def testing_depth(fig, estimates):
    """Show the fraction reaching each minimum on at least one hypothesis."""
    means, low, high = estimates
    left = 262
    letter(fig, "f", left + 1.3, 306)
    ax = axes(fig, left + 36, 329, 205, 100, "panel-f")
    ax.set(
        xlim=(THRESHOLDS[0] - 0.35, THRESHOLDS[-1] + 0.35),
        ylim=(-2, 100),
        yticks=range(0, 101, 20),
        ylabel="Percentage of traces (%)",
        xlabel="Tests of one hypothesis linked to later judgments",
    )
    ax.set_xticks(THRESHOLDS, [f"{k}+" for k in THRESHOLDS])
    curve_axes(ax)
    handles = []
    for j, agent in enumerate(AGENTS):
        handles.append(
            series(ax, j, THRESHOLDS, means[j], low[j], high[j], LABELS[agent])
        )
    legend = key(fig, handles, left + 143, 311, handlelength=2.2, fontsize=7.25)
    for agent, label in zip(AGENTS, legend.get_texts(), strict=True):
        label.set_gid(f"panel-f-label-{agent}")


def canvas():
    fig = figure(162)
    mpl.rcParams.update(
        {
            "text.color": "#273f4a",
            "axes.labelcolor": "#273f4a",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.labelsize": 7.7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7.1,
            "legend.fontsize": 7.3,
        }
    )
    return fig


def testing_titles(depth):
    means, lo, hi = depth
    titles = {}
    for j, agent in enumerate(AGENTS):
        rates = [
            f"{k}+ tests of the same hypothesis, {means[j, i]:.1f}%, "
            f"95% interval {lo[j, i]:.1f} to {hi[j, i]:.1f}%"
            for i, k in enumerate(THRESHOLDS)
        ]
        titles[f"panel-f-{agent}"] = " · ".join([LABELS[agent], *rates])
    return titles
