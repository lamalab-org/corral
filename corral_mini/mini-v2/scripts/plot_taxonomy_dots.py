"""Taxonomy-ordered score dots for all Mini v2 model generations."""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import lama_aesthetics as lama
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from common import (
    COLORS,
    DATA_CSV,
    GENERATION_SIZES,
    LEVEL_BACKGROUNDS,
    PANELS,
    TAXONOMY,
    TAXONOMY_LABELS,
    output_path,
    save,
)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

LOGGER = logging.getLogger(__name__)


def draw(rows: list[dict], output: Path, metric: str) -> list[dict]:
    env_order = [
        e
        for _, envs in TAXONOMY
        for e in envs
        if any(r["environment"] == e for r in rows)
    ]
    fig, ax = plt.subplots(figsize=(lama.TWO_COL_WIDTH, 4.6))
    exported = []
    for env_index, environment in enumerate(env_order):
        levels = sorted(
            {int(r["level"]) for r in rows if r["environment"] == environment}
        )
        if len(levels) != 2:
            raise ValueError(f"Expected two levels: {environment}")
        ax.axvspan(env_index - 0.5, env_index, color=LEVEL_BACKGROUNDS[0], zorder=0)
        ax.axvspan(env_index, env_index + 0.5, color=LEVEL_BACKGROUNDS[1], zorder=0)
        if env_index:
            ax.axvline(env_index - 0.5, color="#E6E9EC", lw=0.6, zorder=1)
        placed = []
        points = sorted(
            (r for r in rows if r["environment"] == environment),
            key=lambda r: (
                -float(r[metric]),
                int(r["level"]),
                r["family"],
                r["agent"],
            ),
        )
        for row in points:
            level_index = levels.index(int(row["level"]))
            color = COLORS[row["family"]]
            score = 100 * float(row[metric])
            dot_size = GENERATION_SIZES[int(row["generation"])]
            # Pack using rendered marker radii, keeping exact y values.
            x_scale = lama.TWO_COL_WIDTH * 72 * 0.91 / len(env_order)
            y_scale = 4.6 * 72 * 0.60 / 146
            radius = dot_size**0.5 / 2 + 0.175
            center = env_index + (-0.25 if level_index == 0 else 0.25)
            candidates = [0.0] + [
                sign * step * 0.005 for step in range(1, 47) for sign in (-1, 1)
            ]
            candidates = [o for o in candidates if abs(o) + radius / x_scale < 0.248]

            def overlap(
                offset,
                center=center,
                radius=radius,
                x_scale=x_scale,
                score=score,
                y_scale=y_scale,
                placed=placed,
            ):
                x = center + offset
                penalty = sum(
                    max(
                        0,
                        radius
                        + pr
                        - (((x - px) * x_scale) ** 2 + ((score - py) * y_scale) ** 2)
                        ** 0.5,
                    )
                    ** 2
                    for px, py, pr in placed
                )
                return penalty + 1e-6 * abs(offset)

            offset = min(candidates, key=overlap)
            x = center + offset
            placed.append((x, score, radius))
            ax.scatter(
                x,
                score,
                s=dot_size,
                marker="o",
                facecolors=[color],
                edgecolors="white",
                linewidths=0.35,
                zorder=7 - int(row["generation"]),
            )
            exported.append(
                {
                    **row,
                    "score_pct": score,
                    "dot_x": x,
                    "level_shade": (
                        "lighter_background"
                        if level_index == 0
                        else "darker_background"
                    ),
                    "point_color": mcolors.to_hex(color),
                    "dot_size_pt2": dot_size,
                }
            )
    for environment in env_order:
        points = [r for r in exported if r["environment"] == environment]
        highest = max(r["score_pct"] for r in points)
        lowest = min(r["score_pct"] for r in points)
        top = [r for r in points if abs(r["score_pct"] - highest) < 1e-8]
        bottom = [r for r in points if abs(r["score_pct"] - lowest) < 1e-8]
        for kind, selected in (("highest", top), ("lowest", bottom)):
            if len({p["model"] for p in selected}) > 2:
                continue
            names = []
            for family in COLORS:
                models = list(
                    dict.fromkeys(
                        r["model_label"] for r in selected if r["family"] == family
                    )
                )
                if not models:
                    continue
                if family == "OpenAI":
                    names.append(
                        "GPT-"
                        + " / ".join(
                            m.replace("GPT-", "").replace(" Sol", "") for m in models
                        )
                    )
                elif family == "Claude":
                    names.append(
                        "Opus " + " / ".join(m.replace("Opus ", "") for m in models)
                    )
                else:
                    names.append(
                        "Kimi "
                        + " / ".join(
                            m.replace("Kimi ", "")
                            .replace(" Pro", "")
                            .replace("K2-0905", "2-0905")
                            .replace("K2.5", "2.5")
                            .replace("K3.1", "3.1")
                            for m in models
                        )
                    )
            center = env_order.index(environment)
            label_y = highest + 6 if kind == "highest" else lowest - 7
            ax.text(
                center,
                label_y,
                "\n".join(names),
                fontsize=5.8,
                ha="center",
                va="bottom" if kind == "highest" else "top",
                color="#37474F",
                zorder=5,
            )
            for point in selected:
                ax.plot(
                    [point["dot_x"], center],
                    [point["score_pct"] + (1 if kind == "highest" else -1), label_y],
                    color="#90A4AE",
                    lw=0.55,
                    zorder=2,
                )
                point["extreme_label"] = kind
    for row in exported:
        row.setdefault("extreme_label", "")
    for y in (0, 25, 50, 75, 100):
        ax.axhline(y, color="#ECEFF1", linestyle="--", linewidth=0.6, zorder=1)
    ax.set_xlim(-0.52, len(env_order) - 0.48)
    ax.set_ylim(-28, 118)
    ax.set_xticks(range(len(env_order)), [TAXONOMY_LABELS[e] for e in env_order])
    ax.tick_params(axis="x", length=0, pad=9, labelsize=7.5)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=8)
    ax.set_ylabel("Pass@5 (%)" if metric == "pass_at_5" else "Pass$^5$ (%)", fontsize=9)
    ax.spines["left"].set_bounds(0, 100)
    ax.spines["bottom"].set_visible(False)
    for title, environments in TAXONOMY:
        indices = [env_order.index(e) for e in environments if e in env_order]
        if not indices:
            continue
        left, right = min(indices) - 0.45, max(indices) + 0.45
        ax.plot(
            [left, right],
            [1.065, 1.065],
            transform=ax.get_xaxis_transform(),
            color="#B0BEC5",
            lw=0.8,
            clip_on=False,
        )
        # Wrap the single-environment inference category at mini-v2 coverage.
        text = (
            title
            if len(indices) > 1
            else title.replace(" from observations", "\nfrom observations")
        )
        ax.text(
            (left + right) / 2,
            1.09,
            text,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=7.1,
            fontweight="bold",
        )
    fig.text(0.075, 0.95, "Hypothesis-driven inquiry", fontsize=8, va="center")
    fig.text(0.985, 0.95, "Prescribed workflows", fontsize=8, ha="right", va="center")
    ax.annotate(
        "",
        xy=(0.71, 0.95),
        xytext=(0.39, 0.95),
        xycoords=fig.transFigure,
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#546E7A"},
    )
    handles = [
        Line2D([], [], color=c, marker="o", linestyle="none", label=f, markersize=4)
        for f, c in COLORS.items()
    ]
    handles.extend(
        [
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                color="#657680",
                label=label,
                markersize=size**0.5,
            )
            for size, label in zip(
                GENERATION_SIZES.values(),
                ("Earlier", "Middle", "Latest"),
                strict=True,
            )
        ]
    )
    handles.extend(
        [
            Patch(facecolor=c, edgecolor="#E6E9EC", linewidth=0.5, label=label)
            for c, label in zip(
                LEVEL_BACKGROUNDS,
                ("Lower level", "Higher level"),
                strict=True,
            )
        ]
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.035),
        ncol=8,
        fontsize=6.3,
        columnspacing=0.8,
        handletextpad=0.35,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.81, bottom=0.21)
    save(fig, output)
    return exported


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_CSV)
    args = parser.parse_args()
    lama.get_style("main")
    with args.data.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["panel"] in PANELS]
    for metric in ("pass_at_5", "pass_pow_5"):
        output = output_path(f"{metric}_taxonomy_dots_all_generations")
        exported = draw(rows, output, metric)
        with output.with_suffix(".csv").open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(exported[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(exported)
        LOGGER.info("Plotted %s scores for %s", len(exported), metric)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
