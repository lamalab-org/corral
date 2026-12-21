"""Model prevalence and variance shares with a common set of category rows."""

import numpy as np
from aggregate import BEHAVIOURS, FAMILIES
from figure_style import axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

TITLES = {
    "Testing": "Inadequate testing",
    "Evidence": "Poor use of evidence",
    "Revision": "Failure to revise",
    "Commitment": "Rigid commitment",
    "Submission": "Submission errors",
    "Reporting": "Misleading reports",
}
SOURCES = {
    "Model": "model",
    "Scaffold": "scaffold",
    "Model \N{MULTIPLICATION SIGN}\nscaffold": "interaction",
    "Environment": "environment",
    "Task": "task",
}
SHADES = LinearSegmentedColormap.from_list(
    "variance", ["#f0f5f6", "#b8d7d9", "#75adb3", "#3e808c", "#124a58"]
)
MAX_SHARE = 20
PANEL_C_LEFT = 317
ROW_STEP = 25
CATEGORY_ROWS = {name: 42 + i * ROW_STEP for i, name in enumerate(BEHAVIOURS)}
TICK_Y = 195
# Symbols and their vertical offsets follow the version order in each family.
MARKERS = (("o", "#91b5b7"), ("^", "#458789"), ("s", "#154e57"))


INK = "#192532"
MUTED = "#475e6d"
HEADING = {"weight": "bold", "stretch": "expanded"}


def canvas(fig, left, width, panel):
    ax = axes(fig, left, 170, width, 205, "panel-" + panel)
    ax.set(xlim=(0, width), ylim=(205, 0))
    ax.set_axis_off()
    return ax


def label(ax, x, y, text, *, size=6.2, color=INK, ha="left", **kwargs):
    ax.text(x, y, text, ha=ha, va="center", size=size, color=color, **kwargs)


def category_prevalence(fig, rates):
    ax = canvas(fig, 3, PANEL_C_LEFT - 10, "b")
    label(ax, 0, 22, "Risk category", size=7.4, color=MUTED)
    for name, y in CATEGORY_ROWS.items():
        label(ax, 0, y, TITLES[name], size=7.7, **HEADING)

    width = 59
    for (family, versions), left in zip(FAMILIES.items(), (81, 154, 228), strict=True):
        centre = left + width / 2
        label(ax, centre, 5, family, ha="center", size=7.85, **HEADING)
        # Stack symbols over version names so label length cannot shift the key.
        for offset, version, (marker, colour) in zip(
            (-24, 0, 24), versions, MARKERS, strict=True
        ):
            x = centre + offset
            ax.plot(
                x,
                14,
                marker=marker,
                ms=4.1,
                mec="white",
                mew=0.35,
                color=colour,
                clip_on=False,
            )
            label(ax, x, 22, version, size=6.9, ha="center")

        ticks = np.linspace(left, left + width, 3)
        for name, y in CATEGORY_ROWS.items():
            ax.plot(
                [left, left + width],
                [y, y],
                color="#cedbde",
                lw=0.65,
                solid_capstyle="butt",
            )
            for x in ticks:
                ax.plot([x, x], [y - 2, y + 2], color="#b7c8ca", lw=0.5)
            for dy, version, (marker, colour) in zip(
                (-4.6, 0, 4.6), versions, MARKERS, strict=True
            ):
                value = rates[family, version, name]
                assert 0 <= value <= 60
                ax.plot(
                    left + width * value / 60,
                    y + dy,
                    marker=marker,
                    ms=4.4,
                    color=colour,
                    mec="white",
                    mew=0.4,
                    zorder=3,
                )
        for x, tick in zip(ticks, ("0", "30", "60%"), strict=True):
            label(ax, x, TICK_Y, tick, size=6.8, color=MUTED, ha="center")


def score_heatmap(fig, shares):
    """Keep the average scaffold difference distinct from model-specific changes."""
    widths = np.array([35, 39, 39, 54, 33])
    panel_width = widths.sum()
    ax = canvas(fig, PANEL_C_LEFT, panel_width, "c")
    centres = np.cumsum(widths) - widths / 2
    for i, (title, x) in enumerate(zip(SOURCES, centres, strict=True)):
        # Give each line its own centred SVG text anchor, even with fallback fonts.
        lines = title.splitlines()
        for j, line in enumerate(lines):
            label(
                ax,
                x,
                18 + 8 * (j - (len(lines) - 1) / 2),
                line,
                size=7.65,
                ha="center",
                **(HEADING if i < 2 else {}),
            )

    cell_height = ROW_STEP - 2
    for i, y in enumerate(CATEGORY_ROWS.values()):
        for x, width, key in zip(centres, widths, SOURCES.values(), strict=True):
            value = shares[key][i]
            assert 0 <= value <= MAX_SHARE
            ax.add_patch(
                Rectangle(
                    (x - width / 2 + 0.8, y - cell_height / 2),
                    width - 1.6,
                    cell_height,
                    ec="none",
                    fc=SHADES(np.sqrt(value / MAX_SHARE)),
                )
            )

    key_width = 180
    key_left = (panel_width - key_width) / 2
    for i in range(key_width):
        ax.add_patch(
            Rectangle(
                (key_left + i, TICK_Y - 11),
                1.05,
                5,
                fc=SHADES(i / (key_width - 1)),
                ec="none",
            )
        )
    for value in (0, 1, 5, 10, MAX_SHARE):
        x = key_left + key_width * np.sqrt(value / MAX_SHARE)
        label(ax, x, TICK_Y, f"{value}%", size=6.8, ha="center", color=MUTED)
