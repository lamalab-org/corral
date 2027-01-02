"""A 183 mm vector figure with matched PDF, SVG and PNG exports."""

from html import escape
from subprocess import run

from matplotlib import font_manager
from reportlab.lib.colors import HexColor
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

WIDTH = 183 * mm
INK, MUTED, GRID = "#172831", "#4c5c65", "#dce3e6"
FAIL, BOTH = "#AA461E", "#285E8B"


class Vector:
    """Draw the same text and geometric primitives to both vector formats."""

    def __init__(self, path, height, title):
        self.path = path
        self.height = height
        self.family = (
            "Arial"
            if any(f.name == "Arial" for f in font_manager.fontManager.ttflist)
            else "Liberation Sans"
        )
        for weight in ("normal", "bold"):
            font = font_manager.findfont(
                font_manager.FontProperties(family=self.family, weight=weight)
            )
            pdfmetrics.registerFont(TTFont("sans-" + weight, font))
        self.pdf = Canvas(
            str(path.with_suffix(".pdf")),
            pagesize=(WIDTH, height),
            invariant=True,
            initialFontName="sans-normal",
        )
        self.pdf.setTitle(title)
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="183mm" height="{height / mm:.4f}mm" viewBox="0 0 {WIDTH} {height}">',
            f"<title>{escape(title)}</title>",
            '<rect width="100%" height="100%" fill="white"/>',
        ]

    def text(self, x, y, label, size=7, color=INK, bold=False, anchor="start"):
        weight = "bold" if bold else "normal"
        self.pdf.setFillColor(HexColor(color))
        self.pdf.setFont("sans-" + weight, size)
        draw = {
            "start": self.pdf.drawString,
            "middle": self.pdf.drawCentredString,
            "end": self.pdf.drawRightString,
        }
        draw[anchor](x, self.height - y, label)
        self.svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="{self.family}, Arial, sans-serif" font-weight="{weight}" font-size="{size}" fill="{color}">{escape(label)}</text>'
        )

    def line(self, x, y, u, v, color, width):
        self.pdf.setStrokeColor(HexColor(color))
        self.pdf.setLineWidth(width)
        self.pdf.line(x, self.height - y, u, self.height - v)
        self.svg.append(
            f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-width="{width}"/>'
        )

    def point(self, x, y, color, radius=2.85):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.setStrokeColor(HexColor("#ffffff"))
        self.pdf.setLineWidth(0.48)
        self.pdf.circle(x, self.height - y, radius, stroke=1, fill=1)
        self.svg.append(
            f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}" stroke="white" stroke-width=".48"/>'
        )

    def interval(self, x1, x2, y):
        self.line(x1, y, x2, y, MUTED, 1.05)
        for end in (x1, x2):
            self.line(end, y - 2.2, end, y + 2.2, MUTED, 0.85)

    def save(self):
        self.pdf.showPage()
        self.pdf.save()
        self.path.with_suffix(".svg").write_text("\n".join([*self.svg, "</svg>", ""]))
        run(
            [
                "pdftoppm",
                "-r",
                "300",
                "-singlefile",
                "-png",
                str(self.path.with_suffix(".pdf")),
                str(self.path),
            ],
            check=True,
        )
