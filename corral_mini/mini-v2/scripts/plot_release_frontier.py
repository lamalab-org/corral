"""Plot mini-v2 Pass@5 against public model release dates."""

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
from common import (
    COLORS,
    DATA_CSV,
    PANELS,
    collect_rows,
    environment_averages,
    output_path,
    save,
)
from matplotlib.lines import Line2D

LOGGER = logging.getLogger(__name__)


def draw_frontier_line(ax, dates, scores, end, *, connected: bool, **kwargs):
    if connected:
        return ax.plot(dates, scores, **kwargs)
    return ax.step([*dates, end], [*scores, scores[-1]], where="post", **kwargs)


def draw_environment_background(
    ax, rows: list[dict], panel: str, alpha: float, end: date, connected: bool = False
) -> None:
    """One faint release frontier per environment, across model families."""
    groups = defaultdict(list)
    for row in rows:
        if row["panel"] == panel:
            groups[row["environment"]].append(row)
    for group in groups.values():
        points = frontier_records(group)
        dates = [date.fromisoformat(r["release_date"]) for r in points]
        scores = [100 * r["pass_at_k"] for r in points]
        draw_frontier_line(
            ax,
            dates,
            scores,
            end,
            connected=connected,
            color="black",
            alpha=alpha,
            linewidth=0.7,
            linestyle="-" if panel == "Native agents" else "--",
            zorder=1,
        )
        for row in points:
            color = COLORS[row["family"]]
            ax.scatter(
                date.fromisoformat(row["release_date"]),
                100 * row["pass_at_k"],
                s=8,
                facecolors=color if panel == "Native agents" else "white",
                edgecolors=color,
                linewidths=0.65,
                alpha=alpha,
                zorder=1.1,
            )


def frontier_records(points: list[dict]) -> list[dict]:
    """Earlier release is preferred; a later model must strictly improve score."""
    records = []
    best = -1.0
    for row in sorted(points, key=lambda r: (r["release_date"], -r["pass_at_k"])):
        if row["pass_at_k"] > best + 1e-12:
            records.append(row)
            best = row["pass_at_k"]
    return records


def plot_single_column(
    rows: list[dict], environment_rows: list[dict], connected: bool = False
) -> None:
    """Overlay scaffolds; circle fill encodes scaffold, never frontier status."""
    fig, ax = plt.subplots(figsize=(lama.ONE_COL_WIDTH, 3.8))
    earliest = min(date.fromisoformat(r["release_date"]) for r in rows)
    end = max(date.fromisoformat(r["release_date"]) for r in rows) + timedelta(days=45)
    for panel in ("ReAct", "Native agents"):
        draw_environment_background(
            ax, environment_rows, panel, alpha=0.10, end=end, connected=connected
        )
        points = [r for r in rows if r["panel"] == panel]
        native = panel == "Native agents"
        records = frontier_records(points)
        dates = [date.fromisoformat(r["release_date"]) for r in records]
        scores = [100 * r["pass_at_k"] for r in records]
        draw_frontier_line(
            ax,
            dates,
            scores,
            end,
            connected=connected,
            color="#474747",
            linestyle="-" if native else "--",
            linewidth=0.85,
            alpha=0.85,
            zorder=2,
        )
        for row in points:
            color = COLORS[row["family"]]
            ax.scatter(
                date.fromisoformat(row["release_date"]),
                100 * row["pass_at_k"],
                s=22 if native else 34,
                facecolors=color if native else "white",
                edgecolors=color,
                linewidths=1.05,
                zorder=5 if native else 4,
            )
    # One label per model, anchored to the higher of its two scaffold scores.
    offsets = {
        "gpt-5-2025-08-07": (4, -14),
        "gpt-5.6-sol": (-16, -17),
        "gpt-6.1-sol": (3, 4),
        "claude-opus-4-5-20251101": (-9, 9),
        "claude-opus-4-7": (-20, 9),
        "claude-opus-5-5": (-60, 24),
        "kimi-k2-0905": (0, 12),
        "kimi-k2.5": (3, -15),
        "kimi-k3.1-pro": (-30, -36),
    }
    for model, offset in offsets.items():
        point = max(
            (r for r in rows if r["model"] == model), key=lambda r: r["pass_at_k"]
        )
        label = point["model_label"].replace("GPT-", "").replace("Kimi ", "")
        if model == "gpt-5-2025-08-07":
            label = "GPT-5"
        ax.annotate(
            label,
            (date.fromisoformat(point["release_date"]), 100 * point["pass_at_k"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=6.4,
            color="#474747",
            arrowprops={"arrowstyle": "-", "color": "#AAAAAA", "lw": 0.4},
        )
    ax.set_xlim(earliest - timedelta(days=24), end)
    ax.set_ylim(0, 106)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines["left"].set_bounds(0, 100)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[8, 11, 2, 5]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.tick_params(labelsize=7)
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", color="#ECEFF1", linewidth=0.5)
    ax.set_ylabel("Pass@5 (%)", fontsize=9, labelpad=5)
    ax.set_xlabel("Model release date", fontsize=8, labelpad=5)
    family_handles = [Line2D([], [], color=c, lw=2, label=f) for f, c in COLORS.items()]
    fig.legend(
        handles=family_handles,
        loc="lower center",
        bbox_to_anchor=(0.57, 0.10),
        ncol=3,
        fontsize=7,
        columnspacing=0.85,
        handlelength=1.3,
    )
    scaffold_handles = [
        Line2D(
            [],
            [],
            color="#474747",
            marker="o",
            linestyle="-",
            markersize=4,
            linewidth=0.85,
            label="Native coding",
        ),
        Line2D(
            [],
            [],
            color="#474747",
            marker="o",
            linestyle="--",
            markersize=4,
            markerfacecolor="white",
            linewidth=0.85,
            label="ReAct",
        ),
    ]
    fig.legend(
        handles=scaffold_handles,
        loc="lower center",
        bbox_to_anchor=(0.57, 0.03),
        ncol=2,
        fontsize=7,
        columnspacing=1.5,
    )
    fig.subplots_adjust(left=0.15, right=0.96, top=0.95, bottom=0.33)
    suffix = "_connected" if connected else ""
    save(fig, output_path(f"release_frontier_single_column{suffix}"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_CSV)
    parser.add_argument(
        "--connected",
        action="store_true",
        help="Join frontier points with straight lines instead of steps",
    )
    args = parser.parse_args()
    lama.get_style("main")
    environment_rows = collect_rows(args.data)
    averages, environments = environment_averages(environment_rows)
    with args.data.open(newline="") as handle:
        releases = {r["model"]: r for r in csv.DictReader(handle)}
    for row in [*averages, *environment_rows]:
        for key in ("model_label", "release_date", "release_source_url", "date_notes"):
            row[key] = releases[row["model"]][key]
    for row in environment_rows:
        row["include_in_environment_average"] = row["environment"] in environments
        row["on_environment_frontier"] = False
        row["environment_frontier_order"] = ""
    grouped = defaultdict(list)
    for row in environment_rows:
        grouped[(row["environment"], row["panel"])].append(row)
    for group in grouped.values():
        for index, row in enumerate(frontier_records(group), start=1):
            row["on_environment_frontier"] = True
            row["environment_frontier_order"] = index
    fig, axes = plt.subplots(1, 2, figsize=(lama.TWO_COL_WIDTH, 3.8), sharey=True)
    earliest = min(date.fromisoformat(r["release_date"]) for r in averages)
    latest = max(date.fromisoformat(r["release_date"]) for r in averages)
    end = latest + timedelta(days=30)
    for ax, (panel, title) in zip(axes, PANELS.items(), strict=True):
        draw_environment_background(
            ax, environment_rows, panel, alpha=0.16, end=end, connected=args.connected
        )
        points = [r for r in averages if r["panel"] == panel]
        records = frontier_records(points)
        record_models = {r["model"] for r in records}
        x = [date.fromisoformat(r["release_date"]) for r in records]
        y = [100 * r["pass_at_k"] for r in records]
        draw_frontier_line(
            ax, x, y, end, connected=args.connected, color="#474747", lw=1.15, zorder=2
        )
        for row in points:
            on_frontier = row["model"] in record_models
            row["on_release_frontier"] = on_frontier
            d = date.fromisoformat(row["release_date"])
            score = 100 * row["pass_at_k"]
            color = COLORS[row["family"]]
            ax.scatter(
                d,
                score,
                s=38,
                facecolors=color if on_frontier else "white",
                edgecolors=color,
                linewidths=1.3,
                zorder=4,
            )
            # Label placement only; the underlying dates are never offset.
            offsets = {
                "gpt-5-2025-08-07": (6, -15),
                "gpt-5.6-sol": (-4, -16),
                "gpt-6.1-sol": (2, 4),
                "claude-opus-4-5-20251101": (-8, 9),
                "claude-opus-4-7": (-8, 9),
                "claude-opus-5-5": (-62, 21) if panel == "Native agents" else (-46, 14),
                "kimi-k2-0905": (3, -20),
                "kimi-k2.5": (2, -16),
                "kimi-k3.1-pro": (-45, -17),
            }
            label = row["model_label"].replace("GPT-", "").replace("Kimi ", "")
            if row["model"] == "gpt-5-2025-08-07":
                label = "GPT-5"
            ax.annotate(
                label,
                (d, score),
                xytext=offsets[row["model"]],
                textcoords="offset points",
                fontsize=6.8,
                color="#474747",
                arrowprops={"arrowstyle": "-", "color": "#9E9E9E", "lw": 0.45},
                zorder=5,
            )
        ax.set_title(title, loc="left", fontsize=11, pad=12)
        ax.set_xlim(earliest - timedelta(days=23), end)
        ax.set_ylim(0, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.spines["left"].set_bounds(0, 100)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[8, 11, 2, 5]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
        ax.tick_params(labelsize=7.5)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", color="#ECEFF1", linewidth=0.6)
        ax.set_xlabel("Model release date", fontsize=9, labelpad=6)
    axes[0].set_ylabel("Pass@5 (%)", fontsize=10, labelpad=7)
    handles = [
        Line2D([], [], marker="o", linestyle="none", color=c, markersize=5, label=f)
        for f, c in COLORS.items()
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.105),
        ncol=3,
        fontsize=8.5,
        columnspacing=2,
    )
    fig.legend(
        handles=[
            Line2D(
                [], [], color="#474747", lw=1.15, label="Best score by release date"
            ),
            Line2D(
                [],
                [],
                marker="o",
                color="#474747",
                linestyle="none",
                markerfacecolor="white",
                markersize=5,
                label="Below frontier",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.54, 0.025),
        ncol=2,
        fontsize=8,
    )
    fig.subplots_adjust(left=0.085, right=0.98, top=0.89, bottom=0.34, wspace=0.16)
    suffix = "_connected" if args.connected else ""
    output = output_path(f"release_frontier{suffix}")
    save(fig, output)
    if args.connected:
        plot_single_column(averages, environment_rows, connected=True)
        return
    table = output.with_suffix(".csv")
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(averages[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(averages)
    background_table = output_path("release_frontier_environments", "csv")
    with background_table.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(environment_rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(environment_rows)
    LOGGER.info(
        "Release frontier over %s; plotted data: %s", ", ".join(environments), table
    )
    plot_single_column(averages, environment_rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
