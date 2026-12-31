"""Model and scaffold prevalence by category."""

import numpy as np
import scientist_baselines as scientists
from aggregate import BEHAVIOURS, FAMILIES, TRIALS_PER_ARM
from figure_style import axes

TITLES = {
    "Testing": "Inadequate testing",
    "Evidence": "Poor use of evidence",
    "Revision": "Failure to revise",
    "Commitment": "Rigid commitment",
    "Submission": "Submission errors",
    "Reporting": "Misleading reports",
}
PANEL_C_LEFT = 317
ROW_STEP = 25
CATEGORY_ROWS = {name: 42 + i * ROW_STEP for i, name in enumerate(BEHAVIOURS)}
# Clear the lowest baseline marker in the final row.
TICK_Y = max(CATEGORY_ROWS.values()) + 17
# Symbols and their vertical offsets follow the version order in each family.
MARKERS = (("o", "#91b5b7"), ("^", "#458789"), ("s", "#154e57"))


INK = "#192532"
MUTED = "#475e6d"
HEADING = {"weight": "bold", "stretch": "expanded"}


def label(ax, x, y, text, *, size=6.2, color=INK, ha="left", **kwargs):
    ax.text(x, y, text, ha=ha, va="center", size=size, color=color, **kwargs)


def category_prevalence(fig, rates, extra, titles):
    width = PANEL_C_LEFT - 10
    ax = axes(fig, 3, 170, width, 205, "panel-b")
    ax.set(xlim=(0, width), ylim=(205, 0))
    ax.set_axis_off()
    for k, (agent, name) in enumerate(scientists.LABELS.items()):
        y = 9.5 + 10 * k
        ax.plot(14.5, y, **scientists.symbol(agent))
        label(ax, 20, y, name, size=7)
    for index, (cat, y) in enumerate(CATEGORY_ROWS.items()):
        if index % 2 == 0:
            ax.axhspan(
                y - (ROW_STEP - 2) / 2,
                y + (ROW_STEP - 2) / 2,
                xmin=-0.005,
                xmax=0.99,
                clip_on=False,
                fc="#eff4f6",
                ec="none",
                zorder=0,
            )
        label(ax, 0, y, TITLES[cat], size=7.65, **HEADING)
    width = 60
    for i, ((family, versions), left) in enumerate(
        zip(FAMILIES.items(), (81, 156, 231), strict=True)
    ):
        centre = left + width / 2
        label(ax, centre, 5, family, ha="center", size=7.85, **HEADING)
        for offset, version, (marker, colour) in zip(
            (-24, 0, 24), versions, MARKERS, strict=True
        ):
            ax.plot(
                centre + offset,
                14,
                marker=marker,
                ms=4.2,
                mec="white",
                mew=0.35,
                color=colour,
            )
            label(ax, centre + offset, 22, version, size=6.9, ha="center")
        ticks = np.linspace(left, left + width, 3)
        for j, (cat, y) in enumerate(CATEGORY_ROWS.items()):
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
                (-4.15, 0, 4.15), versions, MARKERS, strict=True
            ):
                value = rates[family, version, cat]
                gid = f"risk-{i}-{version.split(' ')[0]}-{j}"
                ax.plot(
                    left + width * value / 100,
                    y + dy,
                    marker=marker,
                    ms=4.4,
                    color=colour,
                    mec="white",
                    mew=0.4,
                    zorder=3,
                    gid=gid,
                )
                titles[gid] = (
                    f"{family} {version}, {TITLES[cat]}, mean of ReAct and coding scaffold {value:.1f}%"
                )
            if i == 0:
                for k, agent in enumerate(scientists.LABELS):
                    offset = (-8.3, 8.3)[k]
                    val = extra[k, j]
                    gid = f"risk-{agent}-{j}"
                    ax.plot(
                        left + width * val / 100,
                        y + offset,
                        **scientists.symbol(agent),
                        zorder=4,
                        gid=gid,
                    )
                    titles[gid] = (
                        f"{scientists.LABELS[agent]} on Claude Opus 4.7, "
                        f"{TITLES[cat]} {val:.1f}%, {TRIALS_PER_ARM} trials"
                    )
        for x, tick in zip(ticks, ("0", "50", "100%"), strict=True):
            label(ax, x, TICK_Y, tick, size=6.8, color=MUTED, ha="center")
