"""Rebuild both Corral Mini appendix figures from public Hugging Face releases.

python figures/mini-selection/draw.py --paper-dir corral-paper
"""

import argparse
import hashlib
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / "epistemic-annotation/five-panel-source-data"
    ),
)

# isort: split

from environment_names import ENVIRONMENTS
from figure_style import (
    GRID,
    INK,
    MUTED,
    PANEL_FACE,
    PANEL_SIZE,
    REACT,
    SUPPLEMENT_WIDTH,
    figure,
    plot_area,
    save_svg,
)
from figures.scripts.export_paper_results import (
    count,
    paper_export,
    percent,
    publish_figure,
)
from matplotlib import pyplot as plt
from selection import COLUMNS, DATA, compare, correlation, release
from vector_pdf import save_pdf

HERE = Path(__file__).resolve().parent
SELECTION = "mini_selection"
SCORES = "mini_scores"
FULL = "#adc0cd"
MINI = REACT


def canvas(height):
    fig = figure(183 * height / SUPPLEMENT_WIDTH)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, SUPPLEMENT_WIDTH), ylim=(height, 0))
    ax.set_axis_off()
    return ax


def label(ax, x, y, text, *, color=INK, align="left", size=8.5):
    ax.text(x, y, text, ha=align, va="center", color=color, size=size)


def heading(ax, x, y, letter, title):
    ax.text(x, y, letter, size=PANEL_SIZE, va="center", color=INK, **PANEL_FACE)
    label(ax, x + 10, y, title, size=9.5)


def scale(page, x, top, width, n, step, limits, ticks, ticklabels):
    ax = plot_area(page, x, top, width, n * step)
    ax.set(ylim=(n, 0), xlim=limits, yticks=[])
    ax.set_xticks(ticks, ticklabels)
    ax.minorticks_off()
    ax.tick_params(axis="x", labelsize=8, length=2, pad=2)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    return ax


def shade_row(page, y, half_height, panels):
    """Keep row shading aligned across panels with white space between them."""
    for left, right in panels:
        page.axhspan(
            y - half_height,
            y + half_height,
            xmin=left / SUPPLEMENT_WIDTH,
            xmax=right / SUPPLEMENT_WIDTH,
            color="#f0f4f6",
            lw=0,
        )


def draw_selection(levels):
    top, step = 32, 10.6
    n = len(levels)
    page = canvas(top + n * step + 14)
    tips = {}
    heading(page, 0, 6, "a", "Three-task sets")
    heading(page, 175, 6, "b", "Token cost (USD)")
    heading(page, 310, 6, "c", r"Spearman $\rho$")
    columns = (101, 125, 149)
    for x, name in zip(columns, ("Level", "Eligible", "Best"), strict=True):
        label(page, x, 22, name, color=MUTED, align="center")
    label(page, 0, 22, "Environment", color=MUTED)
    for x, color, name in [(176, FULL, "Full"), (206, MINI, "Mini")]:
        page.plot([x, x + 9], [22, 22], lw=4, color=color, solid_capstyle="butt")
        label(page, x + 12, 22, name)
    page.plot(239, 22, "|", color=INK, ms=6)
    label(page, 244, 22, "Mean of best")
    label(page, 320, 22, "Full vs Mini", color=MUTED)
    cost = scale(
        page,
        176,
        top,
        116,
        n,
        step,
        (0, 3000),
        [0, 1000, 2000, 3000],
        ["0", "1,000", "2,000", "3,000"],
    )
    rank = scale(
        page,
        311,
        top,
        68,
        n,
        step,
        (0, 1),
        [0, 0.25, 0.5, 0.75, 1],
        ["0", "0.25", "0.5", "0.75", "1"],
    )
    for i, (env, name) in enumerate(ENVIRONMENTS.items()):
        group = levels[levels.environment == env].sort_values("level")
        y = top + (2 * i + 1) * step
        if i % 2 == 0:
            shade_row(page, y, step, ((0, 160), (176, 292), (308, SUPPLEMENT_WIDTH)))
        label(
            page,
            0,
            y,
            name.replace(" Structure ", " Structure\n").replace(
                " Qualitative ", " Qualitative\n"
            ),
            size=8.3,
        )
        for j, r in enumerate(group.itertuples()):
            pos = 2 * i + j + 0.5
            values = (r.level, r.eligible_sets, r.best_rank_sets)
            for x, value in zip(columns, values, strict=True):
                label(page, x, top + step * pos, str(value), align="center")
            gid = f"{env}-{r.level}"
            cost.barh(pos, r.full_usd, height=0.54, color=FULL, edgecolor="none")
            cost.barh(
                pos, r.mini_usd, height=0.54, color=MINI, edgecolor="none", gid=gid
            )
            tips[gid] = (
                f"{name} L{r.level} · Full ${r.full_usd:,.2f} · "
                f"Mini ${r.mini_usd:,.2f} · Mean of best ${r.mean_best_usd:,.2f}"
            )
            if r.best_rank_sets > 1:
                cost.plot(r.mean_best_usd, pos, "|", color=INK, ms=8, mew=1)
            if np.isfinite(r.spearman):
                rank.plot(
                    r.spearman,
                    pos,
                    "o",
                    ms=5,
                    color=MINI,
                    mec="white",
                    mew=0.4,
                    clip_on=False,  # Keep the entire marker visible at rho = 1.
                    gid="rank-" + gid,
                )
                tips["rank-" + gid] = f"{name} L{r.level} · Spearman {r.spearman:.4f}"
            else:
                label(rank, 0.5, pos, "All tied", align="center", color=MUTED)
    return page.figure, tips


def draw_scores(scores):
    page = canvas(273)
    tips = {}
    for x, color, marker, name in [
        (108, MUTED, "o", "Full pool"),
        (163, MINI, "s", "Corral Mini"),
    ]:
        page.plot(
            x, 6, marker, ms=5, color=color, mfc="white" if marker == "o" else color
        )
        label(page, x + 6, 6, name)
    label(page, 228, 6, "Change in percentage points", color=MUTED)
    for row, (field, names, top) in enumerate(
        [("configuration", COLUMNS, 34), ("environment", ENVIRONMENTS, 152)]
    ):
        means = scores.groupby(field).mean(numeric_only=True)
        n, step = len(names), 11.75
        for i, name in enumerate(names.values()):
            y = top + (i + 0.5) * step
            if i % 2 == 0:
                shade_row(page, y, step / 2, ((0, 238), (254, SUPPLEMENT_WIDTH)))
            label(page, 0, y, name, size=8.3)
        for col, (metric, title, x) in enumerate(
            [("reliability", "Pass⁵", 107), ("success", "Pass@5", 254)]
        ):
            heading(page, x, top - 9, "abcd"[row * 2 + col], title.replace("⁵", "$^5$"))
            label(page, x + 128, top - 9, "Change", align="right", color=MUTED)
            ax = scale(
                page,
                x,
                top,
                102,
                n,
                step,
                (-0.025, 1.025),
                [0, 0.25, 0.5, 0.75, 1],
                ["0", "0.25", "0.5", "0.75", "1"],
            )
            for i, key in enumerate(names):
                full = means.loc[key, "full_" + metric]
                mini = means.loc[key, "mini_" + metric]
                y = i + 0.5
                ax.plot([full, mini], [y, y], color=MUTED, lw=0.9)
                ax.plot(full, y, "o", mfc="white", mec=MUTED, mew=1, ms=5.1)
                gid = f"{key}-{metric}"
                ax.plot(mini, y, "s", color=MINI, ms=4, mec="white", mew=0.35, gid=gid)
                tips[gid] = (
                    f"{names[key]} · {title} · Full {full:.4f} · Mini {mini:.4f}"
                )
                diff = f"{100 * (mini - full):+.1f}".replace("-", "\N{MINUS SIGN}")
                label(page, x + 128, top + y * step, diff, align="right")
    return page.figure, tips


def number(group, name, value, unit="Spearman correlation", precision=3):
    entry = count(group, name, float(value), unit)
    entry.update(precision=precision, formatted=f"{value:,.{precision}f}")
    return entry


def selection_results(levels):
    full, mini = levels.full_usd.sum(), levels.mini_usd.sum()
    if not levels.cheapest_sets.eq(1).all():
        raise ValueError("A rank tie remained after applying cost")
    return [
        count(SELECTION, "SelectionPool", int(levels.tasks.sum()), "tasks"),
        count(
            SELECTION,
            "SelectionTrials",
            int(levels.tasks.sum()) * len(COLUMNS) * 5,
            "attempts",
        ),
        count(SELECTION, "SelectionLevels", len(levels), "levels"),
        count(
            SELECTION, "SelectionTies", int((levels.best_rank_sets > 1).sum()), "levels"
        ),
        count(
            SELECTION, "SelectionInformative", int(levels.spearman.count()), "levels"
        ),
        count(
            SELECTION,
            "SelectionHeldOut",
            int(levels.held_out_losses.ne("").sum()),
            "levels",
        ),
        number(SELECTION, "SelectionFullCost", full, "USD", 0),
        number(SELECTION, "SelectionMiniCost", mini, "USD", 0),
        number(
            SELECTION,
            "SelectionTieSavings",
            levels.mean_best_usd.sum() - mini,
            "USD",
            0,
        ),
        percent(SELECTION, "SelectionSavings", 1 - mini / full),
        number(SELECTION, "SelectionMeanRank", levels.spearman.mean()),
    ]


def score_results(scores):
    by_agent = scores.groupby("configuration").mean(numeric_only=True)
    entries = []
    for metric in ("reliability", "success"):
        full, mini = by_agent["full_" + metric], by_agent["mini_" + metric]
        name = "Selection" + metric.title()
        entries.extend(
            [
                percent(SCORES, name + "Full", full.mean()),
                percent(SCORES, name + "Mini", mini.mean()),
                number(SCORES, name + "Rank", correlation(full, mini)),
            ]
        )
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--paper-dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    levels, scores = compare()
    with paper_export(args.paper_dir) if args.paper_dir else nullcontext() as stage:
        for name, table, draw, results, title, description in [
            (
                SELECTION,
                levels,
                draw_selection,
                selection_results,
                "Selecting Corral Mini",
                "Eligible sets, rank ties, estimated cost and rank agreement by environment level.",
            ),
            (
                SCORES,
                scores,
                draw_scores,
                score_results,
                "Corral Mini and full-pool scores",
                "Pass⁵ and Pass@5 by configuration and environment. Squares show Mini, circles the full pool.",
            ),
        ]:
            stem = args.output_dir / name
            csv, pdf, svg = (stem.with_suffix(ext) for ext in (".csv", ".pdf", ".svg"))
            table.to_csv(csv, index=False, float_format="%.12f")
            fig, tips = draw(table)
            save_svg(fig, svg, title, description, tips)
            save_pdf(fig, pdf, {"Title": title, "Creator": "Corral · Matplotlib"})
            plt.close(fig)
            publish_figure(
                stage,
                name,
                __file__,
                results(table),
                pdf,
                svg,
                snapshot=stem.with_suffix(".json"),
                source={
                    "datasets": release.provenance(DATA, release.TASKS),
                    "csv_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
                },
            )


if __name__ == "__main__":
    main()
