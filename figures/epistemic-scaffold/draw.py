"""Layout, scaffold styles, performance and testing depth for feedback.py."""

from metrics import THRESHOLDS
from sources import AGENTS, MODELS

# isort: split
# sources locates the sibling annotation figure's plotting modules.
import matplotlib as mpl
from category_panels import HEADING as BOLD
from category_panels import INK, MUTED
from figure_style import CODING, REACT, axes, figure, letter
from matplotlib.lines import Line2D

GRID = "#dce3e6"
LABELS = {"react": "ReAct", "native": "Native", "epistemic": "Epistemic"}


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


def performance_panel(fig, estimates):
    ticks = range(-10, 51, 10)
    means, lo, hi = estimates
    letter(fig, "c", 1.3, 139)
    handles = [
        Line2D([], [], **symbol(j), ls="none", label=name)
        for j, name in enumerate(("vs ReAct", "vs Native"))
    ]
    key(fig, handles, 143, 144, handlelength=1, fontsize=7.3)
    ax = axes(fig, 67, 155, 168, 116, "panel-c")
    names = [*MODELS.values(), "Mean"]
    ax.set(
        xlim=(ticks[0], ticks[-1]),
        xticks=ticks,
        ylim=(len(names) - 0.5, -0.5),
        yticks=[],
        xlabel=r"Pass$\,^5$ difference (percentage points)",
    )
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=2.2)
    ax.grid(axis="x", color=GRID, linewidth=0.4)
    ax.axvline(0, color="#758d99", lw=0.65, zorder=1.7)
    ax.axhline(5.5, color="#b7cbd0", lw=0.55, xmin=-0.365, xmax=1.08, clip_on=False)
    for i, name in enumerate(names):
        opts = BOLD if name == "Mean" else {}
        ax.text(
            -0.055,
            i,
            name,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            color=INK,
            size=7.1,
            **opts,
        )
        for j, color in enumerate((REACT, CODING)):
            x, a, b = means[i, j], lo[i, j], hi[i, j]
            if not ticks[0] <= a <= x <= b <= ticks[-1]:
                raise ValueError(f"Check axis limits for {name} in panel c")
            y = i + (-0.218 if j == 0 else 0.218)
            interval = ax.errorbar(
                x,
                y,
                xerr=[[x - a], [b - x]],
                **symbol(j),
                ls="none",
                elinewidth=0.65,
                ecolor=color,
                capsize=1.8,
                capthick=0.65,
                zorder=3,
            )
            # Matplotlib shares markeredgewidth between the point and the caps.
            for cap in interval.lines[1]:
                cap.set_markeredgewidth(0.65)
            interval.lines[2][0].set_gid(f"panel-c-interval-{i}-{j}")
            ax.annotate(
                signed(x),
                (b, y),
                xytext=(3.6, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                color=color,
                size=6.75,
                bbox={"boxstyle": "square,pad=0.01", "fc": "white", "ec": "none"},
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
