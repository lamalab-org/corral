"""Plot yearly counts of AI-scientist papers (strict and expanded definitions).

Reads yearly_counts.csv and produces:
- individual strict / expanded line plots and cumulative versions
- a dual-axis comparison plot (log scale) showing strict vs expanded counts
  together with the annual strict-to-expanded ratio

Usage:
  python figures/openalex/plot_ai_scientists_yearly.py
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

import lama_aesthetics
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lama_aesthetics import TWO_COL_HEIGHT, TWO_COL_WIDTH
from lama_aesthetics.plotutils import range_frame
from matplotlib.ticker import MaxNLocator, NullLocator

lama_aesthetics.get_style("main")
plt.rcParams["font.size"] = 10
plt.rcParams["mathtext.default"] = "regular"

ROOT = Path(__file__).resolve().parents[2]
COUNTS_PATH = Path(__file__).with_name("yearly_counts.csv")
OUTPUT_DIR = ROOT / ".corral/openalex/figures"

STRICT_COLOR = "#7150e0"
EXPANDED_COLOR = "#50b0e0"
RATIO_COLOR = "#e05050"
RATIO_COLOR_CUM = "#e0a030"


def _save_plot(fig: Figure, output_path: Path, note: str) -> None:
    if note:
        fig.text(0.5, 0.02, note, ha="center", color="#45515c", fontsize=9)
    fig.tight_layout(rect=(0, 0.06 if note else 0, 1, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path, dpi=300, bbox_inches="tight", metadata={"CreationDate": None}
    )
    plt.close(fig)


def _plot_yearly(
    years: np.ndarray,
    counts: np.ndarray,
    ylabel: str,
    output_path: Path,
    note: str = "",
    color: str = STRICT_COLOR,
) -> None:
    fig, ax = plt.subplots(
        figsize=(TWO_COL_WIDTH, TWO_COL_HEIGHT),
    )

    ax.plot(
        years,
        counts,
        marker="o",
        linewidth=2,
        color=color,
        markersize=5,
        markeredgecolor="white",
        markeredgewidth=0.4,
    )
    ax.set_xlabel("Year")
    ax.set_ylabel(ylabel)
    range_frame(ax, x=years.astype(float), y=counts.astype(float), pad=0.03)
    ax.set_xticks(years, years.astype(int))
    ax.yaxis.set_major_formatter("{x:,.0f}")

    _save_plot(fig, output_path, note)


def _frame_log_dual(
    ax_left: Axes,
    ax_right: Axes,
    years: np.ndarray,
    counts: np.ndarray,
    ratio: np.ndarray,
) -> None:
    """Apply Tufte-style range-frame to a dual-axis plot with log-scale left y."""
    # --- X axis: use range_frame for x only (nice ticks on years) ---
    x_min, x_max = float(years.min()), float(years.max())
    ax_left.set_xticks(years)
    ax_left.spines["bottom"].set_bounds(x_min, x_max)
    ax_left.spines["bottom"].set_position(("outward", 10))
    span = max(1, x_max - x_min)
    # Leave space for the last year's values between the markers and the right axis.
    ax_left.set_xlim(x_min - 0.03 * span, x_max + 0.13 * span)

    # --- Left y axis: log-scale ticks aligned to decade powers ---
    pos_counts = counts[counts > 0]
    lo = 10 ** math.floor(math.log10(pos_counts.min()))
    hi = 10 ** math.ceil(math.log10(pos_counts.max()))
    yticks = [
        10**e
        for e in range(int(math.log10(lo)), int(math.log10(hi)) + 1)
        if lo <= 10**e <= hi
    ]
    ax_left.set_yticks(yticks, minor=False)
    ax_left.set_yticklabels([f"$10^{{{int(math.log10(t))}}}$" for t in yticks])
    ax_left.yaxis.set_minor_locator(NullLocator())
    ax_left.set_ylim(lo * 0.5, hi * 2)
    ax_left.spines["left"].set_bounds(lo, hi)
    ax_left.spines["left"].set_position(("outward", 10))

    # Hide top/right spines on the left axis
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)

    # --- Right y axis (ratio) ---
    locator = MaxNLocator(nbins=5)
    r_ticks = locator.tick_values(0, float(ratio.max()) * 1.1)
    r_lo, r_hi = float(r_ticks[0]), float(r_ticks[-1])
    ax_right.set_yticks(r_ticks)
    r_pad = 0.03 * (r_hi - r_lo) if r_hi > r_lo else 0.1
    ax_right.set_ylim(r_lo - r_pad, r_hi + r_pad)
    ax_right.spines["right"].set_visible(True)
    ax_right.spines["right"].set_bounds(r_lo, r_hi)
    ax_right.spines["right"].set_position(("outward", 10))
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["left"].set_visible(False)
    ax_right.spines["bottom"].set_visible(False)


def _label_latest(ax_left: Axes, ax_right: Axes) -> None:
    """Show the latest counts and share in the units of their respective axes."""
    for ax, fmt in ((ax_left, "{:,.0f}"), (ax_right, "{:.2f}%")):
        for line in ax.lines:
            year, value = line.get_xydata()[-1]
            ax.annotate(
                fmt.format(value),
                (year, value),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                color=line.get_color(),
                fontsize=9,
            )


def _plot_comparison(
    years: np.ndarray,
    strict: np.ndarray,
    expanded: np.ndarray,
    output_path: Path,
    note: str = "",
) -> None:
    """Dual-axis log-scale plot: counts on the left, strict/expanded ratio on the right."""
    ratio = strict / np.where(expanded > 0, expanded, 1) * 100  # percentage

    # Match the approved 725 by 448 pixel canvas on both headless and Retina displays.
    fig, ax1 = plt.subplots(figsize=(TWO_COL_WIDTH, round(TWO_COL_HEIGHT, 2)), dpi=100)

    # Left axis — paper counts (log scale)
    ax1.semilogy(
        years,
        expanded,
        marker="s",
        linewidth=2,
        color=EXPANDED_COLOR,
        markersize=5,
        markeredgecolor="white",
        markeredgewidth=0.4,
        label="AI/ML for chemistry and materials",
    )
    ax1.semilogy(
        years,
        strict,
        marker="o",
        linewidth=2,
        color=STRICT_COLOR,
        markersize=5,
        markeredgecolor="white",
        markeredgewidth=0.4,
        label="AI scientist",
    )
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Number of papers (log scale)")

    # Right axis — ratio
    ax2 = ax1.twinx()
    ax2.plot(
        years,
        ratio,
        marker="D",
        linewidth=2,
        color=RATIO_COLOR,
        markersize=4,
        markeredgecolor="white",
        markeredgewidth=0.4,
        linestyle="--",
        label="Annual AI-scientist share (%)",
    )
    ax2.set_ylabel("AI-scientist share of AI/ML papers (%)", color=RATIO_COLOR)
    ax2.tick_params(axis="y", labelcolor=RATIO_COLOR)

    # --- Manual spine framing for dual-axis log plot ---
    all_counts = np.concatenate([strict, expanded])
    _frame_log_dual(
        ax1,
        ax2,
        years.astype(float),
        all_counts,
        ratio,
    )

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=10)
    _label_latest(ax1, ax2)

    _save_plot(fig, output_path, note)


def _plot_comparison_cumulative(
    years: np.ndarray,
    strict: np.ndarray,
    expanded: np.ndarray,
    output_path: Path,
    note: str = "",
) -> None:
    """Dual-axis log-scale plot with cumulative counts and yearly share."""
    cum_strict = np.cumsum(strict)
    cum_expanded = np.cumsum(expanded)
    ratio = strict / np.where(expanded > 0, expanded, 1) * 100  # yearly share

    fig, ax1 = plt.subplots(figsize=(TWO_COL_WIDTH, TWO_COL_HEIGHT))

    # Left axis — cumulative paper counts (log scale)
    ax1.semilogy(
        years,
        cum_expanded,
        marker="s",
        linewidth=2,
        color=EXPANDED_COLOR,
        markersize=5,
        markeredgecolor="white",
        markeredgewidth=0.4,
        label="AI/ML for chemistry and materials (cumulative)",
    )
    ax1.semilogy(
        years,
        cum_strict,
        marker="o",
        linewidth=2,
        color=STRICT_COLOR,
        markersize=5,
        markeredgecolor="white",
        markeredgewidth=0.4,
        label="AI scientist (cumulative)",
    )
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Cumulative papers (log scale)")

    # Right axis — yearly ratio
    ax2 = ax1.twinx()
    ax2.plot(
        years,
        ratio,
        marker="D",
        linewidth=2,
        color=RATIO_COLOR_CUM,
        markersize=4,
        markeredgecolor="white",
        markeredgewidth=0.4,
        linestyle="--",
        label="Annual AI-scientist share (%)",
    )
    ax2.set_ylabel("AI-scientist share of AI/ML papers (%)", color=RATIO_COLOR_CUM)
    ax2.tick_params(axis="y", labelcolor=RATIO_COLOR_CUM)

    # --- Manual spine framing for dual-axis log plot ---
    all_counts = np.concatenate([cum_strict, cum_expanded])
    _frame_log_dual(
        ax1,
        ax2,
        years.astype(float),
        all_counts,
        ratio,
    )

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=10)
    _label_latest(ax1, ax2)

    _save_plot(fig, output_path, note)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path, default=COUNTS_PATH)
    parser.add_argument(
        "--comparison-output",
        type=Path,
        help="Write only the annual comparison figure to this PDF.",
    )
    args = parser.parse_args()
    counts_df = pd.read_csv(args.counts).sort_values("publication_year")
    if counts_df["publication_year"].duplicated().any():
        raise ValueError("Expected one row per publication year")
    note = ""
    if "provisional" in counts_df:
        pending = counts_df.loc[counts_df["provisional"].eq(True)]
        if not pending.empty:
            labels = ", ".join(pending["publication_year"].astype(str))
            retrieved = pd.to_datetime(pending["retrieved_on"]).max()
            note = f"Provisional counts for {labels} · OpenAlex records retrieved {retrieved:%d %B %Y}"

    years = counts_df["publication_year"].to_numpy()
    strict = counts_df["strict_papers"].to_numpy()
    expanded = counts_df["expanded_papers"].to_numpy()

    if args.comparison_output:
        _plot_comparison(years, strict, expanded, args.comparison_output, note)
        return

    _plot_yearly(
        years,
        strict,
        ylabel="AI-scientist papers",
        note=note,
        output_path=OUTPUT_DIR / "yearly_strict_counts.pdf",
    )

    _plot_yearly(
        years,
        expanded,
        ylabel="AI/ML papers in chemistry and materials",
        color=EXPANDED_COLOR,
        note=note,
        output_path=OUTPUT_DIR / "yearly_expanded_counts.pdf",
    )

    _plot_yearly(
        years,
        np.cumsum(strict),
        ylabel="Cumulative AI-scientist papers",
        note=note,
        output_path=OUTPUT_DIR / "yearly_strict_counts_cumulative.pdf",
    )

    _plot_yearly(
        years,
        np.cumsum(expanded),
        ylabel="Cumulative AI/ML papers in chemistry and materials",
        color=EXPANDED_COLOR,
        note=note,
        output_path=OUTPUT_DIR / "yearly_expanded_counts_cumulative.pdf",
    )

    # Comparison: strict vs expanded on log scale + ratio
    _plot_comparison(
        years,
        strict,
        expanded,
        note=note,
        output_path=OUTPUT_DIR / "yearly_strict_vs_expanded.pdf",
    )

    # Cumulative comparison
    _plot_comparison_cumulative(
        years,
        strict,
        expanded,
        note=note,
        output_path=OUTPUT_DIR / "yearly_strict_vs_expanded_cumulative.pdf",
    )


if __name__ == "__main__":
    main()
