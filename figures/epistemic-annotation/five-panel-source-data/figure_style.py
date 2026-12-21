"""Print dimensions, Matplotlib style and vector export."""

from io import StringIO
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import lama_aesthetics as lama
import matplotlib.pyplot as plt
from vector_pdf import save_pdf

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
W = 183 * 72 / 25.4
REACT, CODING = "#166864", "#8b4266"


def figure(height_mm):
    lama.get_style("main")
    # Keep the style's fonts, colours, ticks and spines at double-column print size.
    mpl.rcParams.update(
        {
            "font.size": 6.25,
            "axes.labelsize": 6.75,
            "xtick.labelsize": 6.0,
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
    return plt.figure(figsize=(W / 72, height_mm / 25.4), dpi=144)


def axes(fig, x, top, width, height, gid):
    """Lay out panels in points measured from the top left of the page."""
    h = fig.get_figheight() * 72
    ax = fig.add_axes((x / W, 1 - (top + height) / h, width / W, height / h))
    ax.set_gid(gid)
    return ax


def letter(fig, char, x, top, *, colour="#192532"):
    fig.text(
        x / W,
        1 - top / (fig.get_figheight() * 72),
        char,
        va="top",
        color=colour,
        weight="bold",
        stretch="expanded",
        size=8.5,
        gid="letter-" + char,
    )


def export(fig, output_dir, formats):
    output_dir.mkdir(parents=True, exist_ok=True)
    name = output_dir / "epistemic-annotation-five-panel-categories"
    info = {
        "Title": "Epistemic patterns across models and scaffolds (reviewed, categories)",
        "Creator": "Corral Mini · Matplotlib",
    }
    if "svg" in formats:
        svg = StringIO()
        fig.savefig(svg, format="svg", metadata={**info, "Date": None})
        lines = (line.rstrip() for line in svg.getvalue().splitlines())
        name.with_suffix(".svg").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if "png" in formats:
        fig.savefig(name.with_suffix(".png"), dpi=600, metadata=info)
    if "pdf" in formats:
        save_pdf(fig, name.with_suffix(".pdf"), info)
    plt.close(fig)
