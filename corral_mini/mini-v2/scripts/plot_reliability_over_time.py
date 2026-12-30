"""Pass@5 vs Pass^5 frontiers on mini-v2 by model release date (one column).

Only record-setting models are drawn, with a least-squares line through them: for each metric, a model appears when its
score beats every model released before it. Scores average the environment
means of the better of the ReAct and native coding runs, chosen separately for
each metric. Each frontier is annotated with a
least-squares slope through its record points, in percentage points per year.

Uncertainty: the nine environments are resampled with replacement and the whole
pipeline (better scaffold, record-setters, line fit) is rerun per draw. Bands
are the central 95% of the fitted lines; the footnote reports the slope
difference with its 95% interval.
"""

from __future__ import annotations

import argparse
import csv
import logging
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import lama_aesthetics as lama
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from common import (
    COMPARISON_COLORS,
    DATA_CSV,
    collect_rows,
    environment_averages,
    output_path,
    save,
)
from matplotlib.lines import Line2D

LOGGER = logging.getLogger(__name__)
INK = "#000500"
MUTED = "#4A5A6A"
GRID = "#ACADBC"
FAMILY_LABELS = {"Claude": "Opus", "OpenAI": "GPT", "Kimi": "Kimi"}
LABELS = {
    "gpt-5-2025-08-07": "GPT-5",
    "gpt-5.6-sol": "GPT-5.6 Sol",
    "gpt-6.1-sol": "GPT-6.1 Sol",
    "claude-opus-4-5-20251101": "Opus 4.5",
    "claude-opus-4-7": "Opus 4.7",
    "claude-opus-5-5": "Opus 5.5",
    "kimi-k2-0905": "Kimi K2",
    "kimi-k2.5": "Kimi K2.5",
    "kimi-k3.1-pro": "Kimi K3.1 Pro",
}
METRICS = (
    ("at", "At least one correct in five", True),
    ("all", "All five correct", False),
)
# Label placement in points, keyed by (metric, model). Dates are never shifted.
OFFSETS = {
    ("at", "gpt-5-2025-08-07"): (-6, -11),
    ("at", "kimi-k2-0905"): (2, 6),
    ("at", "claude-opus-4-5-20251101"): (-22, 6),
    ("at", "claude-opus-4-7"): (-22, 6),
    ("at", "gpt-5.6-sol"): (-34, 6),
    ("at", "claude-opus-5-5"): (-24, 6),
    ("all", "gpt-5-2025-08-07"): (2, -10),
    ("all", "claude-opus-4-5-20251101"): (3, -10),
    ("all", "claude-opus-4-7"): (3, -10),
    ("all", "gpt-5.6-sol"): (-40, 3),
    ("all", "claude-opus-5-5"): (-4, -11),
    ("all", "gpt-6.1-sol"): (5, 2),
}


DRAWS = 5000


def load_table(data: Path) -> tuple[dict, list[str], dict]:
    """Per-environment scores keyed by (family, model, panel)."""
    rows = collect_rows(data)
    _, environments = environment_averages(rows)
    LOGGER.info("Environments: %s", ", ".join(environments))
    with data.open(newline="") as handle:
        releases = {
            r["model"]: date.fromisoformat(r["release_date"])
            for r in csv.DictReader(handle)
        }
    table = defaultdict(dict)
    for row in rows:
        if row["environment"] in environments:
            table[row["family"], row["model"], row["panel"]][row["environment"]] = (
                100 * row["pass_at_k"],
                100 * row["pass_hat_k"],
            )
    return table, environments, releases


def model_scores(table: dict, sample: list[str], releases: dict) -> list[dict]:
    """Mean over the sampled environments, then the better scaffold per metric."""
    by_model = defaultdict(dict)
    for (family, model, panel), scores in table.items():
        values = np.array([scores[env] for env in sample])
        by_model[family, model][panel] = values.mean(axis=0)
    models = []
    for (family, model), panels in by_model.items():
        if len(panels) != 2:
            raise ValueError(f"Expected ReAct and native rows for {model}")
        best_at = max(panels, key=lambda p: panels[p][0])
        best_all = max(panels, key=lambda p: panels[p][1])
        models.append(
            {
                "family": family,
                "model": model,
                "date": releases[model],
                "at": float(panels[best_at][0]),
                "all": float(panels[best_all][1]),
                "at_scaffold": best_at,
                "all_scaffold": best_all,
            }
        )
    return sorted(models, key=lambda m: m["date"])


def bootstrap_fits(table, environments, releases) -> dict[str, np.ndarray]:
    """(slope, intercept) per draw and metric from resampled environments."""
    rng = np.random.default_rng(42)
    fits = {key: np.empty((DRAWS, 2)) for key, _, _ in METRICS}
    for draw in range(DRAWS):
        sample = list(rng.choice(environments, size=len(environments)))
        models = model_scores(table, sample, releases)
        for key, values in fits.items():
            values[draw] = fit_line(records(models, key), key)
    return fits


def records(models: list[dict], key: str) -> list[dict]:
    """Models whose score beats everything released before them."""
    best, kept = -1.0, []
    for m in sorted(models, key=lambda m: (m["date"], -m[key])):
        if m[key] > best + 1e-9:
            kept.append(m)
            best = m[key]
    return kept


def fit_line(points: list[dict], key: str) -> tuple[float, float]:
    """Least-squares line through the record points: (slope per year, intercept)."""
    years = np.array([p["date"].toordinal() for p in points]) / 365.25
    slope, intercept = np.polyfit(years, [p[key] for p in points], 1)
    return float(slope), float(intercept)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_CSV)
    args = parser.parse_args()
    table, environments, releases = load_table(args.data)
    models = model_scores(table, environments, releases)
    fits = bootstrap_fits(table, environments, releases)
    difference = fits["at"][:, 0] - fits["all"][:, 0]
    low, high = np.percentile(difference, [2.5, 97.5])

    lama.get_style("main")
    fig, ax = plt.subplots(figsize=(lama.ONE_COL_WIDTH, 3.25))
    fig.set_facecolor("white")
    ax.set_facecolor("white")
    fig.subplots_adjust(left=0.15, right=0.97, top=0.96, bottom=0.38)

    all_dates = []
    for key, label, filled in METRICS:
        points = records(models, key)
        slope, intercept = fit_line(points, key)
        LOGGER.info(
            "%s frontier: %s | %.1f pp/year",
            label,
            ", ".join(
                f"{LABELS[p['model']]} {p[key]:.1f} ({p[key + '_scaffold']})"
                for p in points
            ),
            slope,
        )
        dates = [p["date"] for p in points]
        all_dates += dates
        ends = [dates[0], dates[-1]]
        fitted = [slope * d.toordinal() / 365.25 + intercept for d in ends]
        grid = np.linspace(ends[0].toordinal(), ends[-1].toordinal(), 60)
        lines = fits[key][:, :1] * grid / 365.25 + fits[key][:, 1:]
        band_low, band_high = np.percentile(lines, [2.5, 97.5], axis=0)
        grid_dates = [date.fromordinal(round(g)) for g in grid]
        ax.fill_between(
            grid_dates,
            np.clip(band_low, 0, 100),
            np.clip(band_high, 0, 100),
            color=GRID,
            alpha=0.22 if filled else 0.16,
            linewidth=0,
            zorder=0,
        )
        slope_low, slope_high = np.percentile(fits[key][:, 0], [2.5, 97.5])
        LOGGER.info("  slope 95%% interval %.1f to %.1f", slope_low, slope_high)
        ax.plot(
            ends,
            fitted,
            color=GRID,
            lw=1.1,
            zorder=1,
            ls="-" if filled else (0, (3, 1.6)),
        )
        for p in points:
            color = COMPARISON_COLORS[p["family"]]
            ax.scatter(
                p["date"],
                p[key],
                s=24,
                facecolor=color if filled else "white",
                edgecolor=color,
                linewidths=1.1,
                zorder=3,
            )
            ax.annotate(
                LABELS[p["model"]],
                (p["date"], p[key]),
                xytext=OFFSETS[key, p["model"]],
                textcoords="offset points",
                fontsize=5.4,
                color=MUTED,
            )
        ax.annotate(
            f"{slope:+.0f} pp/yr",
            (ends[-1], fitted[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            fontsize=6.2,
            color=INK,
            va="center",
            fontweight="bold",
        )

    lama.range_frame(
        ax,
        mdates.date2num([min(all_dates), max(all_dates)]),
        [0, 100],
        nice=False,
        pad=0.04,
    )
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlim(ax.get_xlim()[0], mdates.date2num(max(all_dates) + timedelta(days=135)))
    ticks = [date(2025, 9, 1), date(2026, 1, 1), date(2026, 5, 1), date(2026, 9, 1)]
    ax.set_xticks(mdates.date2num(ticks), [t.strftime("%b %y") for t in ticks])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK)
    ax.spines[["left", "bottom"]].set_linewidth(0.6)
    ax.tick_params(labelsize=7, colors=INK)
    ax.set_xlabel("Model release date", fontsize=7.5, color=INK)
    ax.set_ylabel("Best score so far", fontsize=7.5, color=INK)

    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                ls="none",
                marker="s",
                markersize=4.5,
                color=COMPARISON_COLORS[f],
                label=FAMILY_LABELS[f],
            )
            for f in ("Claude", "OpenAI", "Kimi")
        ],
        loc="lower left",
        bbox_to_anchor=(0.02, 0.125),
        ncol=3,
        fontsize=6.2,
        frameon=False,
        handlelength=0.8,
        columnspacing=1.0,
        borderaxespad=0,
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=GRID,
                lw=1.0,
                marker="o",
                markersize=4,
                markerfacecolor=MUTED,
                markeredgecolor=MUTED,
                label="At least one correct",
            ),
            Line2D(
                [],
                [],
                color=GRID,
                lw=1.0,
                ls=(0, (3, 1.6)),
                marker="o",
                markersize=4,
                markerfacecolor="white",
                markeredgecolor=MUTED,
                label="All five correct",
            ),
        ],
        loc="lower right",
        bbox_to_anchor=(0.98, 0.1),
        ncol=1,
        fontsize=6.2,
        frameon=False,
        handlelength=1.8,
        borderaxespad=0,
    )
    LOGGER.info(
        "Slope difference %.1f pp/yr (95%% interval %.1f to %.1f), positive in %.0f%% of draws",
        np.median(difference),
        low,
        high,
        100 * (difference > 0).mean(),
    )
    point_difference = (
        fit_line(records(models, "at"), "at")[0]
        - fit_line(records(models, "all"), "all")[0]
    )
    fig.text(
        0.02,
        0.008,
        "Points: models that set a new best score (better of ReAct and native coding, mean\n"
        "over nine environments). Lines: least-squares fit through the record points; bands:\n"
        f"95% range over {DRAWS:,} resamples of the environments. Slope difference "
        f"{point_difference:+.0f} pp/yr\n(95% interval {low:+.0f} to {high:+.0f}).",
        fontsize=4.8,
        color=INK,
        linespacing=1.1,
    )
    save(fig, output_path("reliability_over_time"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
