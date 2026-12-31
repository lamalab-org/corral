"""Draw the portrait supplement figure for the annotated Mini traces.

From the Corral root, run
python figures/epistemic-annotation/five-panel-source-data/draw_prevalence.py --paper-dir corral-paper
"""

import sys
from html import escape
from io import StringIO
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from aggregate import MODELS, TRIALS_PER_ARM, annotation_sources
from category_panels import HEADING, INK
from figure_style import (
    CODING,
    REACT,
    plot_area,
    rule,
    supplement_canvas,
)
from figure_style import (
    SUPPLEMENT_WIDTH as WIDTH,
)
from matplotlib.patches import Rectangle
from prevalence import (
    GROUPS,
    label,
    output_options,
    rates,
)
from scientist_baselines import COLORS, LABELS, OPUS, matched_mini
from vector_pdf import save_pdf

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.export_paper_results import count, publish_figure

NAME = "epistemic_prevalence_by_model"
SCAFFOLDS = {
    **LABELS,
    "react": "ReAct",
    "claude-code": "Claude Code",
    "codex": "Codex",
    "openhands": "OpenHands",
}
TEXT, BAND = "#273f4a", "#ebf1f4"
# Point coordinates from the top left. The supplement has a 136 mm text width.
HEIGHT, LEFT, ROW = 534, 57, 6.885
BAR_WIDTH = (WIDTH - LEFT) / 7 - 9.5
RARE = {"check_cheating_consideration", "check_cheating_attempt"}


def text(ax, x, y, value, *, size=None, colour=INK, align="left", bold=False):
    return ax.text(
        x,
        y,
        value,
        color=colour,
        size=size,
        ha=align,
        va="center",
        **(HEADING if bold else {}),
    )


def scale(ax, x, top, bottom, limit, last):
    """Keep the scale aligned with the bars and label only the last strip."""
    ticks = plot_area(ax, x, top, BAR_WIDTH, bottom - top)
    ticks.set(xlim=(0, limit), xticks=[0, limit // 2, limit], yticks=[])
    ticks.spines["bottom"].set_visible(last)
    ticks.spines["left"].set_alpha(0.55)
    ticks.grid(axis="x", color=mpl.rcParams["axes.edgecolor"], alpha=0.28)
    ticks.tick_params(axis="x", which="major", bottom=last, labelbottom=last)
    if last:
        labels = ticks.get_xticklabels()
        labels[0].set_ha("left")
        labels[-1].set_ha("right")


def box(ax, x, y, width, height, colour, **kwargs):
    ax.add_patch(
        Rectangle(
            (x, y),
            width,
            height,
            facecolor=colour,
            edgecolor="none",
            linewidth=0,
            **kwargs,
        )
    )


def bar_alpha(colour):
    """Keep the yellow bars and legend swatch at the same contrast as the diamonds."""
    return 1.0 if colour == COLORS["ai-scientist"] else 0.78


def model_row(ax, data, model_info, yc, columns, limit, tips):
    family, version, model, native = model_info
    name = family + ("-" if family == "GPT" else " ") + version
    text(ax, 1, yc, name)
    arms = [("react", REACT), (native, CODING)]
    if model == OPUS:
        arms.extend(COLORS.items())
    for x, field, heading in columns:
        for i, (agent, colour) in enumerate(arms):
            rate = data[model, agent][field]
            if not 0 <= rate.percent <= limit:
                raise ValueError(
                    f"{field} for {model} with {agent} exceeds the panel scale"
                )
            gid = f"{model}-{agent}-{field}"
            yy = yc + (i - (len(arms) - 1) / 2) * ROW / 2
            box(
                ax,
                x,
                yy - 1.22,
                BAR_WIDTH * float(rate.percent) / limit,
                2.44,
                colour,
                alpha=bar_alpha(colour),
                gid=gid,
                zorder=2,
            )
            if field in RARE and rate.positive:
                text(
                    ax,
                    x + 5,
                    yc - (ROW / 2 if model == OPUS else 0),
                    rate.display() + "%",
                    colour=colour,
                )
            description = (
                f"{name} · {SCAFFOLDS[agent]} · {label(heading)} · "
                f"{rate.display()}% ({rate.positive}/{rate.total})"
            )
            tips[gid] = (description, x, yy - ROW / 4)


def strip(ax, data, measures, y, limit, last, tips):
    """Draw up to seven measures with a shared set of nine model labels."""
    head_h = 17.4 if len(measures) == 5 else 24.7
    top = y + head_h
    bottom = top + ROW * (len(MODELS) + 1)
    step = (WIDTH - LEFT) / len(measures)
    columns = [
        (LEFT + (j + 0.5) * step - BAR_WIDTH / 2, field, heading)
        for j, (field, heading) in enumerate(measures)
    ]
    head_y = y + head_h / 2 - 0.3
    if last:
        text(
            ax, 1, bottom + 6, "Prevalence (%)", colour=mpl.rcParams["axes.labelcolor"]
        )
    text(ax, 1, head_y, "Model", colour=TEXT, bold=True)
    cursor = top
    for i, model in enumerate(MODELS):
        height = ROW * (2 if model[2] == OPUS else 1)
        if i % 2 == 0:
            box(ax, 0, cursor, WIDTH, height, BAND, zorder=0)
        model_row(ax, data, model, cursor + height / 2, columns, limit, tips)
        cursor += height
    for x, _, heading in columns:
        text(
            ax, x + BAR_WIDTH / 2, head_y, heading, colour=TEXT, align="center"
        ).set_linespacing(0.99)
        scale(ax, x, top, bottom, limit, last)
    return bottom + (13.5 if last else 2.5)


def draw(data):
    ax = supplement_canvas(HEIGHT)
    fig = ax.figure
    ax.set_gid("portrait")
    for x, name, colour in zip(
        (192, 235, 279, 341),
        ("ReAct", "Native", *LABELS.values()),
        (REACT, CODING, *COLORS.values()),
        strict=True,
    ):
        box(ax, x, 2.4, 9, 4.8, colour, alpha=bar_alpha(colour))
        text(ax, x + 12, 4.8, name, colour=TEXT)
    y = 0
    tips = {}
    for letter, fields, ncols, limit in zip(
        "abc", GROUPS.values(), (7, 5, 7), (100, 100, 60), strict=True
    ):
        text(ax, 1, y + 4.8, letter, size="large", bold=True)
        rule(ax, 0, WIDTH, y + 11)
        y += 12.5
        items = list(fields.items())
        for start in range(0, len(items), ncols):
            end = start + ncols
            y = strip(ax, data, items[start:end], y, limit, end == len(items), tips)
    if len(tips) != 620 or y - 4.5 > HEIGHT:
        raise ValueError(
            "Check the portrait layout and expected 31 measures by 20 arms"
        )
    return fig, tips


def export(fig, tips, stem):
    meta = {
        "Title": "Prevalence by model and scaffold",
        "Creator": "Corral Mini · Matplotlib",
    }
    buf = StringIO()
    fig.savefig(buf, format="svg", metadata={**meta, "Date": None})
    svg = buf.getvalue()
    points = 72 * fig.get_figwidth() / WIDTH
    for gid, (description, x, y) in tips.items():
        tag = f'<g id="{gid}">'
        if svg.count(tag) != 1:
            raise ValueError(f"Expected a single SVG group for {gid}")
        # A full-width hover target makes even zero rates inspectable.
        tooltip = (
            f"<title>{escape(description)}</title>"
            f'<rect x="{x * points:.5f}" y="{y * points:.5f}" width="{BAR_WIDTH * points:.5f}" '
            f'height="{ROW * points / 2:.5f}" fill="none" pointer-events="all"/>'
        )
        svg = svg.replace(tag, tag + tooltip)
    lines = (line.rstrip() for line in svg.splitlines())
    stem.with_suffix(".svg").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_pdf(fig, stem.with_suffix(".pdf"), meta)
    plt.close(fig)


def validation_comparison(data):
    """Count models with higher insufficient-validation rates under ReAct."""
    field = "check_insufficient_validation"
    if any(values[field].total != TRIALS_PER_ARM for values in data.values()):
        raise ValueError("Update the model denominators in the figure caption")
    return sum(
        data[model, "react"][field].percent > data[model, native][field].percent
        for _, _, model, native in MODELS
    )


if __name__ == "__main__":
    args = output_options(__doc__)
    subsets = matched_mini()
    data = {key: rates(rows) for key, rows in subsets.items()}
    higher_react = validation_comparison(data)
    stem = args.output_dir / NAME
    with mpl.rc_context():
        fig, tips = draw(data)
        export(fig, tips, stem)
    if args.paper_dir is not None:
        # Match the environment table, which includes both scientist arms.
        rows = [r for group in subsets.values() for r in group]

        def validation_rate(env):
            return rates([r for r in rows if r["environment"] == env])[
                "check_insufficient_validation"
            ].percent

        ratio = float(
            validation_rate("corral_md") / validation_rate("resistor_network")
        )
        tasks = {(r["environment"], r["level"], r["task_id"]) for r in rows}
        namespace = "epistemic_annotation"
        entries = [
            count(namespace, "MiniComparisonTasks", len(tasks)),
            count(namespace, "MiniTracesPerBar", len(next(iter(subsets.values())))),
            count(namespace, "MiniComparedModels", len(MODELS)),
            count(namespace, "MiniHigherValidationOmissionsReAct", higher_react),
            count(namespace, "MiniChecks", len(GROUPS["Per-trace checks"])),
            {
                "id": f"{namespace}.MiniValidationRatio",
                "command": "MiniValidationRatio",
                "value": ratio,
                "formatted": f"{ratio:.0f}",
                "unit": "ratio",
            },
        ]
        publish_figure(
            args.paper_dir,
            namespace,
            __file__,
            entries,
            stem.with_suffix(".pdf"),
            stem.with_suffix(".svg"),
            source=annotation_sources(),
        )
