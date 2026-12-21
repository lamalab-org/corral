"""Render the two evidence measures using the manuscript figure style.

Run .venv/bin/python -B figures/hypothesis-falsification/draw.py from the repo root.
The standard.py loader reads one set of counts for each model and environment
from the cross-environment audit, plus the pooled counts.
"""

import sys
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import lama_aesthetics as lama
import matplotlib as mpl
import matplotlib.pyplot as plt
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
from matplotlib.font_manager import findfont
from matplotlib.lines import Line2D
from matplotlib.text import Text

mpl.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.hypothesis_falsification.cross_environment.challenge import RATES, wilson

INK, MUTED = "#192532", "#475e6d"
BOLD = {"weight": "bold", "stretch": "expanded"}
# The keys refer to the original audit panels and their distinct denominators.
MEASURES = {
    "b": {
        "label": "Incorrect submission when the evidence favored one answer",
        "color": "#166864",
        "marker": "o",
        "ms": 3.8,
        "mfc": "white",
        "mew": 0.75,
    },
    "d": {
        "label": "Evidence contradicted the submission (checkable errors only)",
        "color": "#8b4266",
        "marker": "s",
        "ms": 3.6,
        "mec": "white",
        "mew": 0.3,
    },
}
PAGE_WIDTH = 183 * 72 / 25.4
LEFT = 85
WIDTH = 184
PANEL_GAP = 54
ROW_HEIGHT = 22
TOP = 34


def new_figure(height_mm):
    lama.get_style("main")
    # Keep the style's fonts, colours, ticks and spines at double-column print size.
    mpl.rcParams.update(
        {
            "font.size": 6.25,
            "axes.labelcolor": "#273f4a",
            "axes.labelsize": 7.7,
            "xtick.color": MUTED,
            "xtick.labelsize": 7,
            "ytick.labelsize": 6.0,
            "xtick.major.pad": 3,
            "ytick.major.pad": 3,
            "legend.fontsize": 6.25,
            "axes.labelpad": 3.5,
            "svg.fonttype": "none",
            "svg.hashsalt": "corral-mini",
            "pdf.fonttype": 42,
            "lines.scale_dashes": False,
        }
    )
    return plt.figure(figsize=(PAGE_WIDTH / 72, height_mm / 25.4), dpi=144)


def axes(fig, x, top, width, height, gid):
    """Lay out panels in points measured from the top left of the page."""
    h = fig.get_figheight() * 72
    ax = fig.add_axes(
        (x / PAGE_WIDTH, 1 - (top + height) / h, width / PAGE_WIDTH, height / h)
    )
    ax.set_gid(gid)
    return ax


def truetype(path, folder):
    # The PDF Type 42 backend requires quadratic outlines. CMU Sans ships as CFF.
    with TTFont(path, recalcTimestamp=False) as font:
        if "CFF " not in font:
            return path
        outlines = {}
        for name, glyph in font.getGlyphSet().items():
            pen = TTGlyphPen(None)
            glyph.draw(Cu2QuPen(pen, max_err=1, reverse_direction=True))
            outlines[name] = pen.glyph()
        del font["CFF "]
        if "TeX " in font:
            del font["TeX "]
        font.sfntVersion = "\x00\x01\x00\x00"
        font["post"].formatType = 3.0
        builder = FontBuilder(font=font)
        builder.isTTF = True
        builder.setupGlyf(outlines)
        builder.setupMaxp()
        target = Path(folder) / (Path(path).stem + ".ttf")
        font.save(target)
    return str(target)


def save_pdf(fig, output, metadata):
    """Use temporary font copies for PDF only, leaving installed fonts untouched."""
    fig.canvas.draw()  # Materialise ticks before selecting fonts.
    originals = {}
    files = {}
    with TemporaryDirectory() as folder:
        try:
            for label in fig.findobj(Text):
                if not label.get_text():
                    continue
                props = label.get_fontproperties().copy()
                originals[label] = props.copy()
                path = findfont(props)
                if path not in files:
                    files[path] = truetype(path, folder)
                props.set_file(files[path])
                label.set_fontproperties(props)
            fig.savefig(
                output, format="pdf", metadata={**metadata, "CreationDate": None}
            )
        finally:
            for label, props in originals.items():
                label.set_fontproperties(props)


def export(fig, out):
    svg = StringIO()
    fig.savefig(svg, format="svg", metadata={"Date": None})
    lines = (line.rstrip() for line in svg.getvalue().splitlines())
    out.with_suffix(".svg").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fig.savefig(out.with_suffix(".png"), dpi=450)
    save_pdf(fig, out.with_suffix(".pdf"), {"Creator": "Corral Mini · Matplotlib"})
    plt.close(fig)


def row_backgrounds(ax, rows, first_panel, env):
    """Align the shaded rows but leave the space between panels clear."""
    pad = 8 / WIDTH
    for i, (family, model, _) in enumerate(rows):
        pooled = model == "All"
        if i and family != rows[i - 1][0]:
            ax.axhline(
                i - 0.5,
                xmin=-83 / WIDTH if first_panel else -pad,
                xmax=1 + pad,
                color="#91abb5" if pooled else "#ccd9de",
                lw=0.65 if pooled else 0.45,
                clip_on=False,
                zorder=1,
            )
        if i % 2 == 0:
            ax.axhspan(
                i - 0.5,
                i + 0.5,
                xmin=-38 / WIDTH if first_panel else -pad,
                xmax=1 + pad,
                facecolor="#eaf0f3",
                edgecolor="none",
                clip_on=False,
                zorder=0,
                gid=f"band-{env}-{model}",
            )


def panel(fig, table, env, rows, left, *, first_panel):
    ax = axes(fig, left, TOP, WIDTH, ROW_HEIGHT * len(rows), "panel-" + env)
    ax.set(xlim=(0, 100), ylim=(len(rows) - 0.5, -0.5), yticks=[])
    row_backgrounds(ax, rows, first_panel, env)
    ticks = range(0, 101, 25)
    ax.set_xticks(ticks, [f"{tick}%" for tick in ticks])
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=2.2)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce3e6", linewidth=0.4)

    def label(x, y, text, color=INK, size=7.1, align="right", **style):
        ax.text(
            x / WIDTH,
            y,
            text,
            transform=ax.get_yaxis_transform(),
            ha=align,
            va="center",
            size=size,
            color=color,
            **style,
        )

    label(WIDTH / 2, -0.99, env, size=8.25, align="center", **BOLD)
    for i, (family, model, version) in enumerate(rows):
        if first_panel:
            if model != "All" and (not i or family != rows[i - 1][0]):
                centre = i + (sum(f == family for f, _, _ in rows) - 1) / 2
                label(-81, centre, family, size=7.25, align="left", **BOLD)
            label(-7, i, version, **(BOLD if model == "All" else {}))
        row = table.loc[env, model]
        for (key, marker), offset in zip(MEASURES.items(), (-0.21, 0.21), strict=True):
            numerator, denominator = RATES[key]
            n, total = row[numerator], row[denominator]
            y = i + offset
            if not total:
                label(
                    4,
                    y,
                    "No failures"
                    if key == "d" and not row.failed_total
                    else "No eligible trials",
                    marker["color"],
                    6.75,
                    "left",
                )
                continue
            p = n / total
            low, high = wilson(n, total)
            point, caps, intervals = ax.errorbar(
                100 * p,
                y,
                xerr=[[100 * (p - low)], [100 * (high - p)]],
                **marker,
                ls="none",
                elinewidth=0.7,
                capsize=1.85,
                clip_on=False,
                zorder=3,
            )
            for cap in caps:
                cap.set_markeredgewidth(0.65)
            point.set_gid(f"{key}-{env}-{model}")
            intervals[0].set_gid(f"{key}-{env}-{model}-interval")


def render(table, out):
    environments = table.index.unique("environment")
    models = table.loc[environments[0]]
    rows = list(zip(models.family, models.index, models.version, strict=True))
    height = TOP + ROW_HEIGHT * len(rows) + 18
    fig = new_figure(height * 25.4 / 72)
    fig.legend(
        handles=[Line2D([], [], **style, ls="none") for style in MEASURES.values()],
        loc="center",
        bbox_to_anchor=(0.5, 1 - 7.5 / height),
        fontsize=7.4,
        ncols=2,
        frameon=False,
        borderpad=0,
        columnspacing=2.2,
        handlelength=0.9,
        handletextpad=0.5,
        labelcolor=INK,
    )
    fig.text(
        0.08,
        1 - 23.2 / height,
        "95% Wilson intervals",
        ha="center",
        va="center",
        size=6.9,
        color=MUTED,
    )
    for i, env in enumerate(environments):
        panel(fig, table, env, rows, LEFT + i * (WIDTH + PANEL_GAP), first_panel=i == 0)
    export(fig, out)


if __name__ == "__main__":
    from standard import main

    main(render)
