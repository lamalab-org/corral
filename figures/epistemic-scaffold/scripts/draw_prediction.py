"""Draw Figure S9 from the held-out predictions for Figure 5d.

python figures/epistemic-scaffold/scripts/draw_prediction.py --paper-dir corral-paper
"""

import numpy as np
from agent_plots import publish, read_csv, run, text
from feedback import FACTORS, ROW_LABELS, VARIANCE_NORM
from metrics import CATEGORIES

# isort: split
import matplotlib as mpl
from figure_style import (
    CODING,
    GRID,
    INK,
    MUTED,
    NEUTRAL_FILL,
    PANEL_FACE,
    PANEL_SIZE,
    REACT,
    SUPPLEMENT_WIDTH,
    TEAL_SHADES,
    figure,
    plot_area,
)
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter


def error_reductions(ax, stats):
    """Align the overall comparison and incremental gains on the same seven rows."""
    top, step = 25, 14
    axis = plot_area(ax, 75, top, 78, step * len(stats))
    folds = np.array([[r[f"repeat_{j}"] for j in range(5)] for r in stats])
    lo = min(0, 10 * np.floor(folds.min() / 10))
    hi = max(10, 10 * np.ceil(folds.max() / 10))
    axis.set(
        xlim=(lo, hi), ylim=(len(stats), 0), yticks=[], xticks=np.linspace(lo, hi, 4)
    )
    axis.xaxis.tick_top()
    axis.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axis.tick_params(axis="x", pad=6.5)
    axis.minorticks_off()
    axis.spines[["left", "bottom"]].set_visible(False)
    axis.grid(axis="x", color=GRID)
    text(ax, 171, 15, "Fit", align="center")
    text(ax, 193, 15, "Test", align="center", color=REACT)
    edges = [207, 237, 270, 307, 355, 385]
    centers = np.mean([edges[1:], edges[:-1]], axis=0)
    for x, label in zip(centers, FACTORS.values(), strict=True):
        text(ax, x, 15, label, align="center")

    for i, row in enumerate(stats):
        y = top + (i + 0.5) * step
        if i % 2 == 0:
            ax.add_patch(
                Rectangle((0, y - step / 2), 205, step, fc=NEUTRAL_FILL, ec="none")
            )
        text(ax, 1, y, ROW_LABELS[row["category"]])
        axis.plot([folds[i].min(), folds[i].max()], [i + 0.5] * 2, color=MUTED, lw=1)
        axis.plot(
            row["pooled"], i + 0.5, "o", ms=4.2, color=REACT, mec="white", mew=0.4
        )
        text(ax, 171, y, f"{row['fitted']:.1f}", align="center")
        text(ax, 193, y, f"{row['pooled']:.1f}", align="center", color=REACT)
        for j, factor in enumerate(FACTORS):
            gain = row[factor]
            shade = VARIANCE_NORM(gain)
            color = TEAL_SHADES(shade) if gain >= 0 else CODING
            ax.add_patch(
                Rectangle(
                    (edges[j], y - step / 2),
                    edges[j + 1] - edges[j],
                    step,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=1,
                )
            )
            text(
                ax,
                centers[j],
                y,
                f"{gain:.2f}",
                align="center",
                color="white" if gain < 0 or shade > 0.69 else INK,
            )


def calibration_plots(ax, bins):
    """Plot observed and predicted means for ten equally sized groups per outcome."""
    for i, category in enumerate(CATEGORIES):
        row, col = divmod(i, 4)
        left, top = 23 + col * 94, 144 + row * 100
        text(ax, left + 35, top - 9, ROW_LABELS[category], align="center")
        axis = plot_area(ax, left, top, 70, 70)
        upper = 50 if row == 0 else 30
        ticks = [0, upper / 2, upper]
        limits = (-5, upper)
        axis.set(xlim=limits, ylim=limits, xticks=ticks, yticks=ticks)
        axis.tick_params(pad=2)
        axis.grid(color=GRID, lw=0.5)
        axis.axvspan(-5, 0, color=NEUTRAL_FILL, lw=0)
        axis.plot(limits, limits, ls="--", color=MUTED, lw=0.7)
        group = [r for r in bins if r["category"] == category]
        x, y = np.array([(r["predicted"], r["observed"]) for r in group]).T * 100
        axis.plot(x, y, "o", color=REACT, ms=3.8, mec="white", mew=0.35, gid=category)
    ax.text(
        6, 229, "Observed score (%)", ha="center", va="center", rotation=90, color=INK
    )
    text(ax, 192, 335, "Predicted score (%)", align="center")
    ax.plot(313, 262, "o", color=REACT, ms=3.8)
    text(ax, 324, 262, "Decile mean")
    ax.plot([308, 318], [276, 276], ls="--", color=MUTED, lw=0.7)
    text(ax, 324, 276, "Equal scores")
    ax.add_patch(Rectangle((308, 286), 10, 8, fc=NEUTRAL_FILL, ec="none"))
    text(ax, 324, 290, "Prediction < 0")


@mpl.rc_context()
def build(data_dir, output_dir, paper_dir=None):
    stats = read_csv(data_dir, "prediction")
    bins = read_csv(data_dir, "calibration")
    for row in stats + bins:
        for key in row.keys() - {"category"}:
            row[key] = float(row[key])
    if tuple(r["category"] for r in stats) != CATEGORIES:
        raise ValueError("Expected the seven Figure 5d categories in order")
    trials = int(stats[0]["trials"])
    for row in stats:
        group = [r for r in bins if r["category"] == row["category"]]
        if (
            [r["decile"] for r in group] != list(range(1, 11))
            or sum(r["trials"] for r in group) != trials
            or row["trials"] != trials
        ):
            raise ValueError("Inconsistent held-out trial counts")
        np.testing.assert_allclose(
            sum(row[k] for k in FACTORS), row["pooled"], atol=1e-7
        )

    # Use Figure 5's type sizes at the supplement's actual print width.
    height = 341
    fig = figure(height * 25.4 / 72)
    fig.set_figwidth(SUPPLEMENT_WIDTH / 72)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, SUPPLEMENT_WIDTH), ylim=(height, 0))
    ax.set_axis_off()
    for label, x, y in (("a", 1, 5), ("b", 207, 5), ("c", 1, 133)):
        ax.text(x, y, label, va="center", size=PANEL_SIZE, color=INK, **PANEL_FACE)
    error_reductions(ax, stats)
    calibration_plots(ax, bins)
    publish(
        "prediction",
        ax.figure,
        "Prediction of reasoning scores on held-out repeats",
        output_dir,
        paper_dir,
        counts={"PredictionTrials": trials},
        percentages={
            **{"Prediction" + row["category"]: row["pooled"] for row in stats},
            "NegativeCheatingPredictions": 100 * stats[-1]["negative"] / trials,
        },
    )


if __name__ == "__main__":
    run(build, __doc__)
