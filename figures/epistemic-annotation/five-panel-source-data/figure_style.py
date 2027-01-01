"""Print dimensions, Matplotlib style and vector export."""

from datetime import date
from io import StringIO
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib as mpl

mpl.use("Agg")

import lama_aesthetics as lama
import matplotlib.pyplot as plt
from vector_pdf import save_pdf

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
W = 183 * 72 / 25.4
BODY_SIZE, PANEL_SIZE = 7, 8
# Only panel letters use bold. Matplotlib classifies CMU Sans Bold as expanded.
PANEL_FACE = {"weight": "bold", "stretch": "expanded"}
INK, MUTED, GRID = "#192532", "#475e6d", "#dce3e6"
SUCCESS = "#244964"
REACT, CODING = "#166864", "#8b4266"
TEAL_SHADES = mpl.colors.LinearSegmentedColormap.from_list(
    "teal", ["#f0f5f6", "#b8d7d9", "#75adb3", "#3e808c", "#124a58"]
)
# Backgrounds for the schematics and row bands, independent of plot series.
NEUTRAL_FILL, PASS_FILL, FLAG_FILL = "#f0f2f4", "#e7efef", "#f8ebeb"
# Shared time scale for model releases in Figures 2b and 3c.
RELEASE_FORMAT = "%b \N{RIGHT SINGLE QUOTATION MARK}%y"
RELEASE_TICKS = (
    date(2025, 8, 1),
    date(2026, 1, 1),
    date(2026, 6, 1),
    date(2026, 11, 1),
)

# The supplement is laid out in a 385-point text column. Draw at the package's
# two-column width so LaTeX scales the typography, marks and axes together.
SUPPLEMENT_WIDTH = 385


def scaffold_symbol(arm):
    """Use the same baseline markers in the performance, annotation and review plots."""
    color, marker, size, edge = {
        "react": (REACT, "o", 3.6, 0.7),
        "native": (CODING, "s", 3.3, 0.28),
        "epistemic": ("#253f65", "^", 4.8, 0.32),
    }[arm]
    return {
        "color": color,
        "marker": marker,
        "markerfacecolor": "white" if arm == "react" else color,
        "markeredgecolor": color if arm == "react" else "white",
        "markeredgewidth": edge,
        "markersize": size,
    }


def supplement_canvas(height):
    """Use the unmodified main style for supplementary figures, with editable vector text."""
    lama.get_style("main")
    mpl.rcParams.update(
        {"svg.fonttype": "none", "svg.hashsalt": "corral-mini", "pdf.fonttype": 42}
    )
    width = lama.TWO_COL_WIDTH
    fig = plt.figure(figsize=(width, width * height / SUPPLEMENT_WIDTH))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, SUPPLEMENT_WIDTH), ylim=(height, 0))
    ax.set_axis_off()
    return ax


def supplement_letter(ax, x, y, char):
    """Reserve the bold CMU Sans face for panel letters in the supplement."""
    ax.text(
        x,
        y,
        char,
        ha="left",
        va="center",
        color=INK,
        size="large",
        **PANEL_FACE,
    )


def plot_area(canvas, left, top, width, height):
    """Place a native Matplotlib axis in the supplement's top-down layout."""
    total = canvas.get_ylim()[0]
    return canvas.figure.add_axes(
        (
            left / SUPPLEMENT_WIDTH,
            1 - (top + height) / total,
            width / SUPPLEMENT_WIDTH,
            height / total,
        ),
        facecolor="none",
    )


def rule(ax, x1, x2, y, *, alpha=0.55):
    """Use the main axis stroke for horizontal rules in text panels."""
    ax.plot(
        [x1, x2],
        [y, y],
        color=mpl.rcParams["axes.edgecolor"],
        lw=mpl.rcParams["axes.linewidth"],
        alpha=alpha,
        solid_capstyle="butt",
    )


def figure(height_mm):
    lama.get_style("main")
    # Keep the style's fonts, colours, ticks and spines at double-column print size.
    mpl.rcParams.update(
        {
            "font.family": "CMU Sans Serif",
            "font.size": BODY_SIZE,
            "axes.labelsize": BODY_SIZE,
            "xtick.labelsize": BODY_SIZE,
            "ytick.labelsize": BODY_SIZE,
            "text.color": "#273f4a",
            "axes.labelcolor": "#273f4a",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.pad": 3,
            "ytick.major.pad": 3,
            "legend.fontsize": BODY_SIZE,
            "axes.labelpad": 3.5,
            "svg.fonttype": "none",
            "svg.hashsalt": "corral-mini",
            "pdf.fonttype": 42,
            "lines.scale_dashes": False,
        }
    )
    return plt.figure(figsize=(W / 72, height_mm / 25.4), dpi=144)


def axes(fig, x, top, width, height, gid):
    """Lay out panels in points measured from the top left of the page."""
    h = fig.get_figheight() * 72
    ax = fig.add_axes((x / W, 1 - (top + height) / h, width / W, height / h))
    ax.set_gid(gid)
    return ax


def letter(fig, char, x, top, *, colour=INK):
    fig.text(
        x / W,
        1 - top / (fig.get_figheight() * 72),
        char,
        va="top",
        color=colour,
        size=PANEL_SIZE,
        gid="letter-" + char,
        **PANEL_FACE,
    )


def save_svg(fig, path, title, description, tips):
    """Provide an accessible description and hover text on individual marks."""
    stream = StringIO()
    fig.savefig(
        stream,
        format="svg",
        metadata={"Title": title, "Description": description, "Date": None},
    )
    svg = stream.getvalue().replace(
        "</title>", f"</title>\n <desc>{escape(description)}</desc>", 1
    )
    # MathText marks regular CMU Sans glyphs as medium in SVG. Match the PDF.
    svg = svg.replace("font-weight: 500; ", "")
    for gid, label in tips.items():
        group = f'<g id="{gid}">'
        if svg.count(group) != 1:
            raise ValueError(f"Missing or ambiguous target {gid}")
        svg = svg.replace(group, group + f"<title>{escape(label)}</title>")
    path.write_text(
        "\n".join(line.rstrip() for line in svg.splitlines()) + "\n", encoding="utf-8"
    )


def export(fig, output_dir, formats, description, tips):
    output_dir.mkdir(parents=True, exist_ok=True)
    name = output_dir / "epistemic-annotation-five-panel-categories"
    title = "Epistemic patterns across models and scaffolds with Opus 4.7 baselines"
    info = {"Title": title, "Creator": "Corral Mini · Matplotlib"}
    if "svg" in formats:
        save_svg(fig, name.with_suffix(".svg"), title, description, tips)
    if "png" in formats:
        fig.savefig(name.with_suffix(".png"), dpi=600, metadata=info)
    if "pdf" in formats:
        save_pdf(fig, name.with_suffix(".pdf"), {**info, "Subject": description})
    plt.close(fig)
