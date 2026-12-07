"""Compact environment-column Pass@5 trajectories from the master CSV."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import lama_aesthetics as lama
import matplotlib.pyplot as plt
from common import (
    COLORS,
    DATA_CSV,
    ENVIRONMENT_SHORT_LABELS,
    ENVIRONMENTS,
    FAMILIES,
    collect_rows,
    output_path,
    save,
)
from matplotlib.lines import Line2D

LOGGER = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_CSV)
    args = parser.parse_args()
    lama.get_style("main")
    rows = collect_rows(args.data)
    fig, ax = plt.subplots(figsize=(lama.TWO_COL_WIDTH, 4.2))
    offsets = dict(zip(FAMILIES, (-0.29, 0, 0.29), strict=True))
    for index, environment in enumerate(ENVIRONMENTS):
        if index % 2:
            ax.axvspan(index - 0.5, index + 0.5, color="#F7F9FA", zorder=0)
        if index:
            ax.axvline(index - 0.5, color="#E6E9EC", lw=0.6, zorder=1)
        for family in FAMILIES:
            for panel in ("ReAct", "Native agents"):
                points = sorted(
                    (
                        r
                        for r in rows
                        if r["environment"] == environment
                        and r["family"] == family
                        and r["panel"] == panel
                    ),
                    key=lambda r: r["generation"],
                )
                if not points:
                    continue
                native = panel == "Native agents"
                x = [
                    index
                    + offsets[family]
                    + (r["generation"] - 2) * 0.075
                    + (-0.008 if native else 0.008)
                    for r in points
                ]
                y = [100 * r["pass_at_k"] for r in points]
                ax.plot(
                    x,
                    y,
                    color=COLORS[family],
                    linestyle="-" if native else "--",
                    lw=1.15,
                    zorder=3,
                    alpha=0.95,
                )
                ax.scatter(
                    x,
                    y,
                    s=[12 if r["generation"] < 3 else 28 for r in points],
                    facecolors=COLORS[family] if native else "white",
                    edgecolors=COLORS[family],
                    linewidths=0.9,
                    zorder=4,
                )
    for y in (0, 25, 50, 75, 100):
        ax.axhline(y, color="#ECEFF1", linestyle="--", lw=0.65, zorder=1)
    ax.set_xlim(-0.52, len(ENVIRONMENTS) - 0.48)
    ax.set_ylim(-4, 105)
    ax.set_xticks(
        range(len(ENVIRONMENTS)), [ENVIRONMENT_SHORT_LABELS[e] for e in ENVIRONMENTS]
    )
    ax.tick_params(axis="x", length=0, pad=8, labelsize=8)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=8)
    ax.set_ylabel("Pass@5 (%)", fontsize=10, labelpad=6)
    ax.spines["left"].set_bounds(0, 100)
    ax.spines["bottom"].set_visible(False)
    ax.set_title(
        "Earlier → Middle → Latest within each family", loc="left", fontsize=9, pad=13
    )
    family_handles = [
        Line2D([], [], color=color, lw=2, label=family)
        for family, color in COLORS.items()
    ]
    fig.legend(
        handles=family_handles,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.12),
        ncol=3,
        fontsize=8.5,
        frameon=False,
        columnspacing=2.6,
    )
    panel_handles = [
        Line2D(
            [],
            [],
            color="#546E7A",
            marker="o",
            markersize=4,
            lw=1.15,
            label="Native coding",
            linestyle="-",
        ),
        Line2D(
            [],
            [],
            color="#546E7A",
            marker="o",
            markersize=4,
            lw=1.15,
            label="ReAct",
            linestyle="--",
            markerfacecolor="white",
        ),
    ]
    fig.legend(
        handles=panel_handles,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.035),
        ncol=2,
        fontsize=8.5,
        frameon=False,
        columnspacing=2.6,
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.34)
    save(fig, output_path("pass_at_5_environment_trajectories"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
