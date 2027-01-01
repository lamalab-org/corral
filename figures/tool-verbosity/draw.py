"""Reproduce Figure S13 from the preprint evaluation reports on Hugging Face.

python figures/tool-verbosity/draw.py --paper-dir corral-paper
"""

import argparse
import hashlib
import sys
from itertools import product
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / "epistemic-annotation/five-panel-source-data"
    ),
)

# isort: split
from figure_style import (
    GRID,
    INK,
    MUTED,
    PANEL_FACE,
    PANEL_SIZE,
    SUPPLEMENT_WIDTH,
    figure,
    plot_area,
    save_svg,
)
from figures.scripts import figure_data as release
from figures.scripts.export_paper_results import count, publish_figure
from matplotlib import pyplot as plt
from vector_pdf import save_pdf

HERE = Path(__file__).resolve().parent
NAME = "tool_verbosity"
# Increasing detail uses progressively darker slates, independent of scaffold.
COLORS = {"brief": "#b7cbd0", "workflow": "#758d99", "comprehensive": MUTED}
LABELS = {
    "environment": {
        "wetlab": "Inorganic qualitative analysis",
        "spectra": "Spectroscopic structure\nelucidation",
        "retro": "Retrosynthetic planning",
        "resistor": "Circuit inference",
        "ml": "ML-based property prediction",
        "md": "Molecular simulation",
        "catalyst": "Adsorption surface construction",
        "afm": "AFM experiment execution",
    },
    "model": {
        "gpt-oss-120b": "GPT-OSS-120B",
        "gpt-4o": "GPT-4o",
        "claude-4.5": "Claude Sonnet 4.5",
    },
    "agent_type": {"tool_calling": "Tool calling", "react": "ReAct"},
}


def load_reports():
    """Fetch only the 23 historical model/environment configurations."""
    name = release.VERBOSITY
    columns = [*LABELS, "Tool Verbosity", "Average Score"]
    reports = pd.concat(
        pd.read_parquet(release.verified(name, path), columns=columns)
        for path in release.checksums(name)
    ).rename(columns={"Tool Verbosity": "verbosity", "Average Score": "score"})
    # GPT-OSS-120B had no AFM reports in the preprint sample.
    expected = {
        cell
        for cell in product(*LABELS.values(), COLORS)
        if cell[:2] != ("afm", "gpt-oss-120b")
    }
    cells = set(reports.groupby([*LABELS, "verbosity"]).groups)
    if len(reports) != 590 or cells != expected:
        raise ValueError("Unexpected coverage for the preprint verbosity comparison")
    if reports.isna().any().any() or not reports.score.between(0, 1).all():
        raise ValueError("Missing or invalid preprint report values")
    return reports


def summarize(reports):
    """Average report scores with equal weight for each task or subtask report."""
    groups = {}
    for field in LABELS:
        stats = reports.groupby([field, "verbosity"]).score.agg(
            reports="size", mean_score="mean"
        )
        brief = stats.xs("brief", level="verbosity").mean_score
        stats["change_from_brief"] = stats.mean_score.sub(brief, level=field)
        groups[field] = stats.rename_axis(["category", "verbosity"])
    return pd.concat(groups, names=["group"])


def draw(table):
    height = 268
    fig = figure(183 * height / SUPPLEMENT_WIDTH)
    canvas = fig.add_axes((0, 0, 1, 1), xlim=(0, SUPPLEMENT_WIDTH), ylim=(height, 0))
    canvas.set_axis_off()
    tips = {}

    for char, x, y in (("a", 0, 6), ("b", 247, 6), ("c", 0, 191), ("d", 203, 191)):
        canvas.text(x, y, char, size=PANEL_SIZE, va="center", color=INK, **PANEL_FACE)
    for x, level in zip((45, 98, 160), COLORS, strict=True):
        canvas.plot(
            [x, x + 10], [6, 6], lw=4, color=COLORS[level], solid_capstyle="butt"
        )
        canvas.text(x + 14, 6, level.title(), va="center", size=9, color=INK)

    def panel(field, x, y, width, height, *, changes=False):
        labels = LABELS[field]
        ax = plot_area(canvas, x, y, width, height)
        ax.set_ylim(len(labels), 0)
        ax.set_yticks([])
        ax.minorticks_off()
        ax.tick_params(axis="x", labelsize=8, length=2, pad=2)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        if changes:
            ax.set_xlim(-0.05, 0.05)
            ax.set_xticks(
                [-0.05, -0.025, 0, 0.025, 0.05],
                ["\N{MINUS SIGN}0.05", "\N{MINUS SIGN}0.025", "0", "+0.025", "+0.05"],
            )
            ax.axvline(0, color=MUTED, lw=0.8)
            ax.set_xlabel("Change from brief", size=9)
        else:
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
            ax.set_xlabel("Mean score", size=9)
        for i, (key, label) in enumerate(labels.items()):
            center = i + 0.5
            if not changes:
                ax.annotate(
                    label,
                    (0, center),
                    xytext=(-5, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    color=INK,
                    size=9,
                )
            for j, (level, color) in enumerate(COLORS.items()):
                row = table.loc[field, key, level]
                gid = f"{'change' if changes else field}-{key}-{level}"
                if changes:
                    if level == "brief":
                        continue
                    marker, offset = (
                        ("D", -0.15) if level == "workflow" else ("o", 0.15)
                    )
                    ax.plot(
                        row.change_from_brief,
                        center + offset,
                        marker,
                        color=color,
                        ms=5.5,
                        mec="white",
                        mew=0.4,
                        gid=gid,
                    )
                else:
                    bar = ax.barh(
                        center + (j - 1) * 0.24,
                        row.mean_score,
                        height=0.19,
                        color=color,
                        edgecolor="none",
                    )
                    bar[0].set_gid(gid)
                tips[gid] = (
                    f"{label.replace(chr(10), ' ')} · {level.title()} · "
                    f"{row.mean_score:.4f} ({row.change_from_brief:+.4f} vs brief), "
                    f"{int(row.reports)} reports"
                )

    panel("environment", 100, 15, 135, 144)
    panel("environment", 259, 15, 116, 144, changes=True)
    panel("model", 61, 194, 123, 51)
    panel("agent_type", 248, 194, 127, 51)
    return fig, tips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--paper-dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = load_reports()
    table = summarize(reports)
    scores = args.output_dir / "scores.csv"
    table.to_csv(scores, float_format="%.10f")
    fig, tips = draw(table)
    stem = args.output_dir / NAME
    pdf, svg = stem.with_suffix(".pdf"), stem.with_suffix(".svg")
    title = "Tool description verbosity and agent performance"
    save_svg(
        fig,
        svg,
        title,
        "Mean report scores by environment, model and scaffold, "
        "and score changes relative to brief descriptions.",
        tips,
    )
    save_pdf(fig, pdf, {"Title": title, "Creator": "Corral · Matplotlib"})
    plt.close(fig)

    largest = float(table.loc["environment"].change_from_brief.abs().max())
    entries = [
        count(NAME, "VerbosityReports", len(reports), "reports"),
        {
            "id": f"{NAME}.VerbosityMaxChange",
            "command": "VerbosityMaxChange",
            "value": largest,
            "formatted": f"{largest:.3f}",
            "precision": 3,
            "unit": "score points",
            "description": "Largest absolute change from brief across environments and both longer descriptions.",
        },
    ]
    publish_figure(
        args.paper_dir,
        NAME,
        __file__,
        entries,
        pdf,
        svg,
        snapshot=stem.with_suffix(".json"),
        source={
            "datasets": release.provenance(release.VERBOSITY),
            "wetlab_revision": release.WETLAB_REVISION,
            "scores_sha256": hashlib.sha256(scores.read_bytes()).hexdigest(),
        },
    )


if __name__ == "__main__":
    main()
