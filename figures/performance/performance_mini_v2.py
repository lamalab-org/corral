"""Reproduce the artwork and numerical results for Figure 2 from the pinned Hugging Face releases.

Run python figures/performance/performance_mini_v2.py from the Corral checkout.
The default estimator uses task-level probabilities from five independent draws.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path
from statistics import mean

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as PlotPath
from matplotlib.transforms import blended_transform_factory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from figures.scripts import figure_data as release  # noqa: E402
from figures.scripts.export_task_scores import scores  # noqa: E402

sys.path.insert(0, str(HERE.parent / "epistemic-annotation/five-panel-source-data"))
# isort: split
import scientist_baselines as scientists  # noqa: E402
from environment_names import ENVIRONMENTS  # noqa: E402
from figure_style import (  # noqa: E402
    BODY_SIZE,
    GRID,
    INK,
    MUTED,
    NEUTRAL_FILL,
    PANEL_FACE,
    PANEL_SIZE,
    RELEASE_FORMAT,
    RELEASE_TICKS,
    SUCCESS,
    TEAL_SHADES,
    W,
    figure,
    save_svg,
    scaffold_symbol,
)
from vector_pdf import save_pdf  # noqa: E402

# Figure 1c sets the left-to-right order. The last field is the gap in points
# between environments in a group, allowing for their different label widths.
ENVIRONMENT_GROUPS = (
    ("Execution & simulation", ("afm", "corral_md"), 5.6),
    (
        "Experimental inference",
        ("wetlab", "resistor_network", "spectra_elucidation"),
        4.85,
    ),
    ("Observational inference", ("stargazer", "psychometrics"), 6.3),
    ("Planning & optimization", ("retrosynthesis", "inference_opt"), 8.25),
)
GROUP_FILL = "#e1e9ed"
ENVIRONMENT_WIDTH = 33.2
GROUP_PADDING = 2.85
# Preserve the order of the environment estimates in the paper results.
ENVIRONMENT_IDS = (
    "afm",
    "stargazer",
    "wetlab",
    "resistor_network",
    "corral_md",
    "psychometrics",
    "retrosynthesis",
    "spectra_elucidation",
    "inference_opt",
)
MODEL_NAMES = {
    "kimi-k3.1-pro": "Kimi K3.1 Pro",
    "kimi-k2.5": "Kimi K2.5",
    "kimi-k2-0905": "Kimi K2-0905",
    "gpt-6.1-sol": "GPT-6.1 Sol",
    "gpt-5.6-sol": "GPT-5.6 Sol",
    "gpt-5-2025-08-07": "GPT-5",
    "claude-opus-5-5": "Opus 5.5",
    "claude-opus-4-7": "Opus 4.7",
    "claude-opus-4-5-20251101": "Opus 4.5",
}
AGENT_NAMES = {
    "react": "ReAct",
    "codex": "Codex",
    "openhands": "OpenHands",
    "claude-code": "Claude Code",
    **scientists.LABELS,
}
RESEARCH_MODEL = scientists.OPUS
NATIVE = {"Claude": "claude-code", "OpenAI": "codex", "Kimi": "openhands"}
# Keep zero visible against both the white and the shaded model rows.
STRIP_COLOURS = TEAL_SHADES([0.1, 0.27, 0.44, 0.61, 0.79, 1])
SPINE, ZERO_LINE = "#8aa0aa", "#758d99"
DETAIL_SIZE = 6.25
PLOT_BOTTOM, PLOT_TOP, TITLE_Y = 0.155, 0.87, 0.066
WIDTHS = (2.37, 2.42, 2.41)
HEIGHTS = (3.80, 0.08, 2.72)


def agents(model, family):
    pair = ("react", NATIVE[family])
    return pair + release.SCIENCE if model == RESEARCH_MODEL else pair


def summarise(rows, estimator):
    """Build the full model/scaffold by task grid, and two means per environment."""
    successes, models = {}, {}
    samples = defaultdict(list)
    tasks = set()
    for r in rows:
        model, agent = r["model"], r["agent"]
        info = (r["family"], r["generation"])
        if models.setdefault(model, info) != info or agent not in agents(
            model, info[0]
        ):
            raise ValueError(f"Unexpected model or scaffold: {model}, {agent}")
        # Some task IDs occur at both levels, even within the same environment.
        task = r["environment"], int(r["level"]), r["task_id"]
        key = (model, agent), task
        if key in successes or r["trials"] != 5 or not 0 <= r["successes"] <= 5:
            raise ValueError(f"Duplicate or invalid cell: {key}")
        wins = r["successes"]
        successes[key] = wins
        tasks.add(task)
        if estimator == "observed":
            # Subset estimator with n = k = 5, as in the original plate.
            values = (wins > 0, wins == 5)
        else:
            # Release rates were checked against raw successes in export_task_scores.
            values = r["pass_at_5"], r["pass_pow_5"]
        samples[task[0], model, agent].append(values)
    expected = {(m, a) for m, (family, _) in models.items() for a in agents(m, family)}
    if (
        models.keys() != MODEL_NAMES.keys()
        or len(tasks) != 54
        or {t[0] for t in tasks} != set(ENVIRONMENT_IDS)
        or len(successes) != 1080
        or any(((m, a), t) not in successes for m, a in expected for t in tasks)
        or any(len(group) != 6 for group in samples.values())
    ):
        raise ValueError(
            "Expected 54 distinct tasks for each of 20 model/scaffold combinations"
        )
    means = {k: np.mean(group, axis=0) * 100 for k, group in samples.items()}
    return models, successes, tasks, means


def strip_order(models, successes, tasks):
    """Order models within generations and tasks within each environment by success."""
    core = [
        (m, a) for m, (family, _) in models.items() for a in ("react", NATIVE[family])
    ]
    envs = [env for _, members, _ in ENVIRONMENT_GROUPS for env in members]
    task_mean = defaultdict(int)
    for (_, task), count in successes.items():
        task_mean[task] += count

    def natural(s):
        return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)]

    columns = sorted(
        tasks, key=lambda t: (envs.index(t[0]), -task_mean[t], t[1], natural(t[2]))
    )

    def model_order(m):
        total = sum(successes[pair, t] for pair in core if pair[0] == m for t in tasks)
        return -models[m][1], -total, m

    rows = [
        (m, a) for m in sorted(models, key=model_order) for a in agents(m, models[m][0])
    ]
    return rows, columns


def model_scores(means, models, envs):
    """Choose the stronger scaffold per metric after averaging over selected environments."""
    return {
        m: np.maximum.reduce(
            [
                np.mean([means[e, m, a] for e in envs], axis=0)
                for a in ("react", NATIVE[family])
            ]
        )
        for m, (family, _) in models.items()
    }


def fits(models, dates, values):
    """Least-squares fits in percentage points per year, anchored at the first date."""
    years = np.array([(dates[m] - dates[models[0]]).days / 365.25 for m in models])
    slopes, intercepts = np.polyfit(years, [values[m] for m in models], 1)
    return slopes, intercepts + np.outer(years, slopes)


def family_trends(values, models, dates):
    """The record points and fitted lines in panel b, separately for each family."""
    trends = {}
    for family in NATIVE:
        own = sorted((m for m in models if models[m][0] == family), key=dates.get)
        records = np.maximum.accumulate([values[m] for m in own], axis=0)
        rates, fitted = fits(own, dates, dict(zip(own, records, strict=True)))
        trends[family] = own, records, rates, fitted
    return trends


def slopes_by_environment(means, models, dates):
    rates = {}
    for env in ENVIRONMENT_IDS:
        values = model_scores(means, models, [env])
        (at_least_one, all_five), _ = fits(sorted(models, key=dates.get), dates, values)
        rates[env] = (all_five, at_least_one - all_five, -at_least_one)
    return rates


def differences(means, models):
    """Pair every scaffold with ReAct on the same second-generation model."""
    for family in NATIVE:
        (model,) = (m for m, info in models.items() if info == (family, 2))
        for agent in agents(model, family)[1:]:
            yield (
                model,
                agent,
                {
                    env: means[env, model, agent][1] - means[env, model, "react"][1]
                    for env in ENVIRONMENT_IDS
                },
            )


def agent_symbol(agent):
    if agent in scientists.LABELS:
        return scientists.symbol(agent)
    return scaffold_symbol("native" if agent in NATIVE.values() else agent)


def letter(fig, char, width, height):
    fig.text(
        0.02 / width,
        1 - 0.035 / height,
        char,
        fontsize=PANEL_SIZE,
        color=INK,
        va="top",
        **PANEL_FACE,
    )


def strip_layout(columns, width):
    """Lay out task cells, environment labels and heading bands in print points."""
    inner = sum((len(envs) - 1) * gap for _, envs, gap in ENVIRONMENT_GROUPS)
    remaining = width - len(ENVIRONMENT_IDS) * ENVIRONMENT_WIDTH - inner
    group_gap = remaining / (len(ENVIRONMENT_GROUPS) - 1)
    edges, cells, centres, bands = [0.0], [], {}, []
    for name, members, gap in ENVIRONMENT_GROUPS:
        for i, env in enumerate(members):
            if cells:
                # Empty mesh columns keep the task and label positions aligned.
                cells.append(None)
                edges.append(edges[-1] + (gap if i else group_gap))
            left = edges[-1]
            if i == 0:
                start = left - GROUP_PADDING
            centres[env] = left + ENVIRONMENT_WIDTH / 2
            tasks = [task for task in columns if task[0] == env]
            cells.extend(tasks)
            edges.extend(
                np.linspace(left, left + ENVIRONMENT_WIDTH, len(tasks) + 1)[1:]
            )
        bands.append((name, start, edges[-1] + GROUP_PADDING))
    return edges, cells, centres, bands


def task_strip(fig, models, successes, tasks, releases):
    width = sum(WIDTHS)
    letter(fig, "a", width, HEIGHTS[0])
    rows, columns = strip_order(models, successes, tasks)
    left, right = 1.48 / width, 1 - 0.53 / width
    inch = 1 / (width * (right - left))
    grid_width = W * (right - left)
    edges, cells, centres, bands = strip_layout(columns, grid_width)
    grid = np.array(
        [[successes[row, t] if t else np.nan for t in cells] for row in rows]
    )
    # End the model bands at the 100% edge of the success track.
    start, span = 1 + 0.08 * inch, 0.34 * inch
    # Wider gaps separate model generations.
    ax = fig.add_axes([left, 0.05, right - left, 0.74])
    rows_y = []
    y = 0.0
    for i, row in enumerate(rows):
        if i and row[0] != rows[i - 1][0]:
            same = models[row[0]][1] == models[rows[i - 1][0]][1]
            y += 0.3 if same else 0.8
        rows_y.append(y)
        y += 1
    cmap = ListedColormap(STRIP_COLOURS)
    # One band per model, including both extra scaffold rows for Opus 4.7.
    shaded = True
    shares = []
    for i, top in enumerate(rows_y):
        ax.pcolormesh(
            edges,
            [top + 0.06, top + 0.94],
            grid[i : i + 1],
            cmap=cmap,
            vmin=-0.5,
            vmax=5.5,
            edgecolors="white",
            linewidth=0.28,
            rasterized=False,
        )
        model, agent = rows[i]
        if i == 0 or rows[i - 1][0] != model:
            n_rows = sum(r[0] == model for r in rows)
            if shaded:
                ax.axhspan(
                    top - 0.13,
                    top + n_rows + 0.13,
                    xmin=-1.46 * inch,
                    xmax=start + span,
                    fc=NEUTRAL_FILL,
                    ec="none",
                    clip_on=False,
                    zorder=0,
                    gid=f"model-band-{model}",
                )
            shaded = not shaded
            x_name = -1.40 * inch
            released = releases[model]
            # With release dates, the date goes under the model name.
            ax.text(
                x_name,
                top + n_rows / 2 - 0.42,
                MODEL_NAMES[model],
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                color=INK,
                fontsize=BODY_SIZE,
            )
            ax.text(
                x_name,
                top + n_rows / 2 + 0.5,
                f"{released:%b %Y}",
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=DETAIL_SIZE,
                color=MUTED,
            )
        ax.plot(
            -0.07 * inch,
            top + 0.5,
            transform=ax.get_yaxis_transform(),
            clip_on=False,
            ls="none",
            **agent_symbol(agent),
        )
        ax.text(
            -0.14 * inch,
            top + 0.5,
            AGENT_NAMES[agent],
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=DETAIL_SIZE,
            color=INK,
        )
        values = grid[i][~np.isnan(grid[i])]
        share = values.mean() / 5
        shares.append(share)
    # One sparkline down the rows: each row's success, 0% at the left of the
    # track and 100% at its right, so the line climbs towards stronger rows.
    centres_y = np.array(rows_y) + 0.5
    xs = start + span * np.array(shares)
    for edge in (start, start + span):
        ax.plot(
            [edge] * 2,
            [centres_y[0] - 0.5, centres_y[-1] + 0.6],
            color="#b7cbd0",
            lw=0.4,
            transform=ax.get_yaxis_transform(),
            clip_on=False,
        )
    ax.plot(
        xs,
        centres_y,
        color=SUCCESS,
        lw=0.8,
        solid_joinstyle="round",
        transform=ax.get_yaxis_transform(),
        clip_on=False,
    )
    ax.scatter(
        xs,
        centres_y,
        s=9,
        color=SUCCESS,
        edgecolor="white",
        lw=0.35,
        transform=ax.get_yaxis_transform(),
        clip_on=False,
        zorder=3,
    )
    for value, edge in ((0, start), (100, start + span)):
        # Below the track, clear of the environment names.
        ax.text(
            edge,
            centres_y[-1] + 0.75,
            f"{value}%",
            ha="center",
            va="top",
            fontsize=DETAIL_SIZE,
            color=MUTED,
            transform=ax.get_yaxis_transform(),
        )
    for env, centre in centres.items():
        # Use the same names and line breaks as Figure 1c.
        name = ENVIRONMENTS[env].replace(" ", "\n", 1 if env == "stargazer" else -1)
        ax.text(
            centre,
            -1.45,
            name,
            ha="center",
            va="center",
            linespacing=1.05,
            fontsize=DETAIL_SIZE,
            color=INK,
        )
    # Carry the gaps between Figure 1c's heading bands through the shaded rows.
    for (_, _, end), (_, begin, _) in pairwise(bands):
        ax.axvspan(
            end,
            begin,
            ymin=-0.01,
            ymax=1.01,
            fc="white",
            ec="none",
            clip_on=False,
            zorder=0.5,
        )
    # Position both the bands and their labels relative to the top of panel a.
    height = HEIGHTS[0] * 72
    heading = blended_transform_factory(ax.transData, fig.transSubfigure)
    band_bottom = 1 - 32.1 / height
    for name, begin, end in bands:
        ax.add_patch(
            plt.Rectangle(
                (begin, band_bottom),
                end - begin,
                11.8 / height,
                transform=heading,
                fc=GROUP_FILL,
                ec="none",
                clip_on=False,
            )
        )
        ax.text(
            (begin + end) / 2,
            band_bottom + 2.235 / height,
            name,
            transform=heading,
            ha="center",
            va="bottom",
            color=INK,
            fontsize=BODY_SIZE,
        )
    ax.text(
        start + span / 2,
        -1.45,
        "Success",
        transform=ax.get_yaxis_transform(),
        ha="center",
        va="center",
        fontsize=DETAIL_SIZE,
        color=INK,
    )
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(rows_y[-1] + 1, 0)
    ax.axis("off")
    key_handles = [
        Line2D([], [], ls="none", **scaffold_symbol("react"), label="ReAct"),
        Line2D([], [], ls="none", **scaffold_symbol("native"), label="Native coding"),
        *scientists.handles(),
    ]
    fig.legend(
        handles=key_handles,
        loc="center left",
        bbox_to_anchor=(0.045, 0.961),
        ncols=4,
        handlelength=1,
        columnspacing=1.25,
        handletextpad=0.4,
        fontsize=BODY_SIZE,
        frameon=False,
        borderpad=0,
    )
    # Key: successes out of five.
    key = fig.add_axes([right - 1.55 / width, 0.946, 1.55 / width, 0.03])
    for n, colour in enumerate(STRIP_COLOURS):
        key.add_patch(plt.Rectangle((n, 0), 0.4, 1, fc=colour, ec="none"))
        key.text(n + 0.5, 0.5, str(n), va="center", fontsize=BODY_SIZE, color=INK)
    key.text(
        -0.2,
        0.5,
        "Successful attempts out of five",
        ha="right",
        va="center",
        fontsize=BODY_SIZE,
        color=INK,
    )
    key.set_xlim(0, 6)
    key.set_ylim(0, 1)
    key.axis("off")


def score_style(filled):
    """Keep the success curves distinct from the scaffold symbols in a and d."""
    return {
        "color": SUCCESS,
        "ls": "-" if filled else (0, (3, 1.65)),
        "lw": 1.0,
        "marker": "o",
        "markersize": 4,
        "markerfacecolor": SUCCESS if filled else "white",
        "markeredgecolor": "white" if filled else SUCCESS,
        "markeredgewidth": 0.4 if filled else 0.8,
    }


def reliability(fig, trends, dates):
    width = WIDTHS[0]
    letter(fig, "b", width, HEIGHTS[2])
    families = (("Claude", "Claude Opus"), ("OpenAI", "GPT"), ("Kimi", "Kimi"))
    left, right, gap = 0.51 / width, 1 - 0.12 / width, 0.26 / width
    span = (right - left - 2 * gap) / 3
    # Reserve room for the full edge markers, including the open circle outlines.
    start = min(dates.values()) - timedelta(days=75)
    end = max(dates.values()) + timedelta(days=75)
    ticks = (RELEASE_TICKS[0], RELEASE_TICKS[-1])
    fig.legend(
        handles=[
            Line2D([], [], **score_style(True), label="At least one correct"),
            Line2D([], [], **score_style(False), label="All five correct"),
        ],
        loc="center",
        bbox_to_anchor=(0.55, 0.955),
        ncols=2,
        fontsize=BODY_SIZE,
        frameon=False,
        handlelength=1.75,
        columnspacing=0.9,
        handletextpad=0.45,
    )
    first_ax = None
    for index, (family, name) in enumerate(families):
        ax = fig.add_axes(
            [left + index * (span + gap), PLOT_BOTTOM, span, PLOT_TOP - PLOT_BOTTOM],
            sharex=first_ax,
            sharey=first_ax,
        )
        own, records, _, fitted = trends[family]
        released = [dates[m] for m in own]
        for k, filled in enumerate([True, False]):
            style = score_style(filled)
            ax.plot(released, fitted[:, k], **style, markevery=[])
            style["ls"] = "none"
            ax.plot(released, records[:, k], **style, clip_on=False, zorder=3)
        ax.set_title(name, fontsize=BODY_SIZE, color=INK, pad=5, weight="normal")
        if index == 0:
            first_ax = ax
            ax.set_ylim(-5, 100)
            ax.set_xlim(mdates.date2num(start), mdates.date2num(end))
            ax.set_xticks(mdates.date2num(ticks))
            ax.xaxis.set_major_formatter(mdates.DateFormatter(RELEASE_FORMAT))
            ax.set_yticks(range(0, 101, 25), [f"{n}%" for n in range(0, 101, 25)])
        # Clip only the axis lines to the outer ticks. The points retain their margins.
        ax.spines["bottom"].set_bounds(*ax.get_xticks()[[0, -1]])
        ax.spines["left"].set_bounds(*ax.get_yticks()[[0, -1]])
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(SPINE)
        ax.spines[["left", "bottom"]].set_linewidth(0.55)
        ax.grid(False)
        ax.tick_params(
            labelsize=DETAIL_SIZE, colors=MUTED, length=2, pad=1.5, direction="out"
        )
        if index == 0:
            ax.set_ylabel("Best score so far", fontsize=BODY_SIZE, labelpad=2)
        else:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", left=False, labelleft=False)
    fig.text(
        (left + right) / 2,
        TITLE_Y,
        "Model release date",
        ha="center",
        va="center",
        fontsize=BODY_SIZE,
    )


def rounded_bar(ax, row, value, height, **style):
    """Round only the two corners at the measured end of a horizontal bar."""
    # Match the corner radii on paper and keep short bars flat at zero.
    xscale, yscale = np.abs(ax.transData.get_matrix().diagonal()[:2])
    radius = min(height * yscale / 4, abs(value) * xscale * 0.65)
    dx = np.sign(value) * radius / xscale
    dy = radius / yscale
    top, bottom = row - height / 2, row + height / 2
    path = PlotPath(
        [
            (0, top),
            (value - dx, top),
            (value, top),
            (value, top + dy),
            (value, bottom - dy),
            (value, bottom),
            (value - dx, bottom),
            (0, bottom),
            (0, top),
        ],
        [
            PlotPath.MOVETO,
            PlotPath.LINETO,
            PlotPath.CURVE3,
            PlotPath.CURVE3,
            PlotPath.LINETO,
            PlotPath.CURVE3,
            PlotPath.CURVE3,
            PlotPath.LINETO,
            PlotPath.CLOSEPOLY,
        ],
    )
    ax.add_patch(PathPatch(path, **style))


def environment_slopes(fig, rates):
    width = WIDTHS[1]
    letter(fig, "c", width, HEIGHTS[2])
    order = sorted(rates, key=lambda env: -rates[env][0])
    left, right, gap = 0.86 / width, 1 - 0.08 / width, 0.165 / width
    span = (right - left - 2 * gap) / 3
    # Equal widths and 50 pp between ticks keep lengths comparable across columns.
    outcomes = (
        ("All 5", STRIP_COLOURS[5], (0, 50, 100)),
        ("Some", TEAL_SHADES(0.55), (-50, 0, 50)),
        ("None", STRIP_COLOURS[0], (-100, -50, 0)),
    )
    rows = np.arange(len(order))
    first_ax = None
    for index, (label, colour, ticks) in enumerate(outcomes):
        ax = fig.add_axes(
            [left + index * (span + gap), PLOT_BOTTOM, span, PLOT_TOP - PLOT_BOTTOM],
            sharey=first_ax,
            facecolor="none",
        )
        if index == 0:
            first_ax = ax
            # Keep each row to two lines, with AFM alongside Experiment.
            labels = [
                "\n".join(ENVIRONMENTS[env].rsplit(" ", 1))
                if env == "afm"
                else ENVIRONMENTS[env].replace(" ", "\n", 1)
                for env in order
            ]
            ax.set_yticks(rows, labels, va="center", linespacing=0.98)
            ax.set_ylim(len(order) - 0.5, -0.5)
            for row in rows[::2]:
                ax.axhspan(
                    row - 0.5,
                    row + 0.5,
                    xmin=(0.02 / width - left) / span,
                    xmax=(1 - 0.06 / width - left) / span,
                    fc=NEUTRAL_FILL,
                    ec="none",
                    clip_on=False,
                    zorder=0,
                    gid=f"environment-band-{order[row]}",
                )
        ax.set_title(label, fontsize=BODY_SIZE, color=INK, pad=5, weight="normal")
        ax.set_xticks(ticks)
        ax.set_xlim(ticks[0], ticks[-1])
        for row, env in enumerate(order):
            rounded_bar(
                ax,
                row,
                rates[env][index],
                height=0.62,
                facecolor=colour,
                edgecolor=SPINE if index == 2 else "none",
                lw=0.4,
            )
        ax.axvline(0, color=ZERO_LINE, lw=0.55, clip_on=False)
        ax.tick_params(
            axis="y",
            labelleft=index == 0,
            length=0,
            pad=3,
            labelsize=DETAIL_SIZE,
            colors=INK,
        )
        ax.tick_params(
            axis="x",
            labelsize=DETAIL_SIZE,
            length=2,
            width=0.5,
            pad=1.5,
            colors=MUTED,
            direction="out",
        )
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set(color=SPINE, linewidth=0.5)
        ax.grid(False)
    fig.text(
        (left + right) / 2,
        TITLE_Y,
        "Change in share per year (pp)",
        ha="center",
        va="center",
        fontsize=BODY_SIZE,
    )


def dodge(values, radius, height):
    """Separate nearby markers horizontally without moving their quantitative y positions."""
    placed = []
    for y in values:
        for i in range(len(values) + 1):
            x = ((i + 1) // 2) * radius * (1 if i % 2 else -1)
            if all(
                abs(y - py) > height or abs(x - px) > radius * 0.99 for px, py in placed
            ):
                placed.append((x, y))
                break
    offsets = np.array([p[0] for p in placed])
    return offsets - (offsets.max() + offsets.min()) / 2


def difference_panel(fig, columns):
    width = WIDTHS[2]
    letter(fig, "d", width, HEIGHTS[2])
    fig.legend(
        handles=[Line2D([], [], color="black", lw=1.6, label="Mean over environments")],
        loc="center",
        bbox_to_anchor=(0.55, 0.955),
        fontsize=BODY_SIZE,
        frameon=False,
        handlelength=1.65,
        handletextpad=0.5,
    )
    # Panel d needs extra space for two lines of scaffold names.
    bottom = 0.224
    ax = fig.add_axes([0.48 / width, bottom, 1 - 0.52 / width, PLOT_TOP - bottom])
    # Keep scaffolds for the same model together, allowing for wider labels.
    widths = {"ai-scientist": 1.15, "openhands": 1.52}
    positions, spans = [], {}
    right = 0
    for model, agent, _ in columns:
        if model not in spans:
            right += 0.38 if spans else 0
            spans[model] = right, right
        column_width = widths.get(agent, 1.0)
        positions.append(right + column_width / 2)
        right += column_width
        spans[model] = spans[model][0], right
    ax.axhline(0, color=ZERO_LINE, lw=0.7, zorder=1)
    # Match the original axis break only if the omitted band has no points or means.
    values = [v for _, _, d in columns for v in [*d.values(), mean(d.values())]]
    split = min(values) < -75 and not any(-75 < v < -55 for v in values)

    def ordinate(value):
        return value + 12 if split and value <= -75 else value

    ax.set_xlim(-0.07, right)
    ax.set_ylim(ordinate(min(-100, min(values) - 13)), max(46, max(values) + 14))
    # A single band spans all scaffolds paired with a model.
    for col, (model, (start, end)) in enumerate(spans.items()):
        if col % 2 == 0:
            ax.axvspan(
                start,
                end,
                ymin=-0.14,
                ymax=1,
                fc=NEUTRAL_FILL,
                ec="none",
                clip_on=False,
                zorder=0,
                gid=f"contrast-band-{model}",
            )
    for x, (_, agent, deltas) in zip(positions, columns, strict=True):
        y = np.sort(list(deltas.values()))
        style = agent_symbol(agent)
        style["markersize"] *= 0.83
        # A diamond spans its diagonal. Convert the mark's size in points to axis units.
        size = style["markersize"] * (np.sqrt(2) if style["marker"] == "D" else 1)
        clearance = (size + 0.45) * ax.figure.dpi / 72
        dx = dodge(
            y,
            clearance / ax.transData.get_matrix()[0, 0],
            clearance / ax.transData.get_matrix()[1, 1],
        )
        ax.plot(
            [x - 0.4, x + 0.4], [ordinate(y.mean())] * 2, c="black", lw=1.6, zorder=2
        )
        ax.plot(
            x + dx,
            [ordinate(v) for v in y],
            **style,
            ls="none",
            zorder=3,
        )
    ticks = [
        t
        for t in range(-100, 101, 20)
        if ax.get_ylim()[0] <= ordinate(t) <= ax.get_ylim()[1]
        and not (split and t == -60)
    ]
    ax.set_yticks(
        [ordinate(t) for t in ticks],
        [f"{n:+d}".replace("-", "\N{MINUS SIGN}") if n else "0" for n in ticks],
    )
    ax.tick_params(
        axis="y",
        labelsize=DETAIL_SIZE,
        width=0.5,
        length=2,
        pad=1.5,
        colors=MUTED,
        direction="out",
    )
    ax.set_xticks(positions, [AGENT_NAMES[a].replace(" ", "\n") for _, a, _ in columns])
    ax.tick_params(axis="x", pad=3, length=0, labelsize=DETAIL_SIZE, colors=INK)
    ax.set_ylabel("Difference, all five (pp)", fontsize=BODY_SIZE, labelpad=-0.6)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_bounds(*ax.get_yticks()[[0, -1]])
    if split:
        trans = ax.get_yaxis_transform()
        ax.plot(
            [0, 0],
            [-55, -63],
            color="white",
            lw=1.5,
            clip_on=False,
            transform=trans,
            zorder=4,
        )
        for y in (-60.4, -57.6):
            ax.plot(
                [-0.015, 0.015],
                [y - 1.3, y + 1.3],
                color=MUTED,
                lw=0.75,
                clip_on=False,
                transform=trans,
                zorder=5,
            )
    ax.spines["left"].set_linewidth(0.5)
    ax.spines["left"].set_color(SPINE)
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    for model, (start, end) in spans.items():
        ax.text(
            (start + end) / 2,
            TITLE_Y,
            MODEL_NAMES[model].replace(" ", "\n"),
            ha="center",
            va="center",
            fontsize=BODY_SIZE,
            color=INK,
            transform=blended_transform_factory(ax.transData, fig.transSubfigure),
        )


@dataclass
class Measurements:
    """The task grid and fitted quantities used by both the panels and the paper."""

    estimator: str
    rows: list[dict]
    models: dict
    successes: dict
    tasks: set
    dates: dict
    values: dict
    trends: dict
    slopes: dict
    contrasts: list


def measurements(estimator="rates") -> Measurements:
    rows = scores()
    models, successes, tasks, means = summarise(rows, estimator)
    dates = {
        r["model"]: date.fromisoformat(r["release_date"])
        for r in release.report_rows("models", "model", "release_date")
    }
    if dates.keys() != models.keys():
        raise ValueError("Model releases do not match the benchmark")
    values = model_scores(means, models, ENVIRONMENT_IDS)
    trends = family_trends(values, models, dates)
    slopes = slopes_by_environment(means, models, dates)
    contrasts = list(differences(means, models))
    return Measurements(
        estimator,
        rows,
        models,
        successes,
        tasks,
        dates,
        values,
        trends,
        slopes,
        contrasts,
    )


def draw(data: Measurements, output: Path):
    """Render the four panels from a single set of measurements."""
    fig = figure(sum(HEIGHTS) * 25.4)
    mpl.rcParams.update(
        {
            "svg.hashsalt": "corral-figure-2",
            "savefig.bbox": None,
            "figure.subplot.left": 0,
            "figure.subplot.right": 1,
            "figure.subplot.bottom": 0,
            "figure.subplot.top": 1,
        }
    )
    top, _, bottom = fig.subfigures(3, 1, height_ratios=HEIGHTS, hspace=0)
    b, c, d = bottom.subfigures(1, 3, width_ratios=WIDTHS, wspace=0)
    task_strip(top, data.models, data.successes, data.tasks, data.dates)
    reliability(b, data.trends, data.dates)
    environment_slopes(c, data.slopes)
    difference_panel(d, data.contrasts)
    output.mkdir(parents=True, exist_ok=True)
    pdf = output / "fig2-performance.pdf"
    svg = output / "fig2-performance.svg"
    title = "Task success and reliability across models, scaffolds and environments"
    description = (
        "Darker teal cells show more successful attempts out of five. "
        "In panels a and d, open circles mark ReAct, squares native coding, "
        "diamonds AI Scientist and plus signs Denario. "
        "Panel b compares the best scores to date for at least one success "
        "and for five successes. Panel c shows annual changes for all five, some or no "
        "successes in three aligned columns at the same percentage-point scale. "
        "Panel d shows reliability with each scaffold minus reliability with ReAct "
        "for the same model and environment."
    )
    save_pdf(fig, pdf, {"Title": title, "Subject": description, "ModDate": None})
    save_svg(fig, svg, title, description, {})
    plt.close(fig)


def render(output, estimator, paper_dir=None):
    if estimator != "rates" and (
        paper_dir or output.resolve() == HERE or (output / "performance.json").exists()
    ):
        raise ValueError(
            "Observed counts need a separate output directory without a paper snapshot"
        )
    data = measurements(estimator)
    draw(data, output)
    if estimator == "rates":
        # The single-figure command uses the same result group as the full build.
        from figures.scripts.export_paper_results import publish_figure
        from figures.scripts.main_figure_results import performance_figure

        namespace, source, entries = performance_figure(data, output)
        publish_figure(
            paper_dir,
            namespace,
            __file__,
            entries,
            output / source["pdf"],
            output / "fig2-performance.svg",
            source=source,
            main=True,
            snapshot=output / f"{namespace}.json",
        )
    sys.stdout.write(
        f"Figure 2: {len(data.tasks)} tasks, {len(data.successes)} cells, "
        f"{5 * len(data.successes)} trials ({estimator})\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument(
        "--paper-dir",
        type=Path,
        help="Install the artwork and results in a paper checkout or export directory",
    )
    parser.add_argument(
        "--estimator",
        choices=("rates", "observed"),
        default="rates",
        help="Use the paper's probability estimates (default), or count observed any/all successes.",
    )
    args = parser.parse_args()
    try:
        render(args.output_dir, args.estimator, args.paper_dir)
    except ValueError as exc:
        parser.error(str(exc))
