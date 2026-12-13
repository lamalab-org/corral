"""Shared SVG styling and file locations for the manuscript figures."""

import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
W = 183 * 72 / 25.4
S = "{http://www.w3.org/2000/svg}"
ET.register_namespace("", S[1:-1])
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
INK, MUTED, GRID = "#172634", "#435566", "#ced9de"
REACT, CODING = "#166864", "#8b4266"
FAMILIES = ("Claude Opus", "GPT", "Kimi")


def fmt(value):
    return (
        f"{value:.5f}".rstrip("0").rstrip(".")
        if isinstance(value, float)
        else str(value)
    )


def obj(parent, name, **attrs):
    return ET.SubElement(
        parent, S + name, {k.replace("_", "-"): fmt(v) for k, v in attrs.items()}
    )


def text(g, x, y, words, size=5.8, colour=INK, anchor="start", bold=False):
    t = obj(g, "text", x=x, y=y, font_size=size, fill=colour, text_anchor=anchor)
    if bold:
        t.set("font-weight", "bold")
    t.text = str(words)
    return t


def line(g, x1, y1, x2, y2, stroke=GRID, lw=0.4, dash=None):
    t = obj(g, "line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=stroke, stroke_width=lw)
    if dash:
        t.set("stroke-dasharray", dash)
    return t


def rect(g, x, y, w, h, fill, **kw):
    return obj(g, "rect", x=x, y=y, width=w, height=h, fill=fill, **kw)


def symbol(g, x, y, colour, box=False, r=1.6, solid=True):
    if box:
        return rect(
            g,
            x - r,
            y - r,
            2 * r,
            2 * r,
            colour if solid else "#ffffff",
            stroke=colour,
            stroke_width=0.72,
        )
    return obj(
        g,
        "circle",
        cx=x,
        cy=y,
        r=r,
        fill=colour if solid else "#ffffff",
        stroke=colour,
        stroke_width=0.72,
    )


def panel(root, letter, x, y, label):
    g = obj(root, "g", id="panel-" + letter, role="group", aria_label=label)
    text(g, x, y, letter, 8, bold=True)
    if letter != "a":
        text(g, x + 11, y, label, 7, bold=True)
    return g
