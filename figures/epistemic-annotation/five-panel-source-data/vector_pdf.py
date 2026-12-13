"""Write the figure's small SVG vocabulary as vector paths and live PDF text."""

import os
import re
from pathlib import Path

from reportlab.graphics.svgpath import SvgPath
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


def register_fonts():
    folder = Path(os.environ.get("ARIAL_DIR", "/System/Library/Fonts/Supplemental"))
    for face, filename in [("Arial", "Arial.ttf"), ("ArialBold", "Arial Bold.ttf")]:
        pdfmetrics.registerFont(TTFont(face, str(folder / filename)))


def colour(value):
    if len(value) == 4:
        value = "#" + "".join(s * 2 for s in value[1:])
    return HexColor(value)


def write_pdf(root, out, width, height):
    register_fonts()
    pdf = Canvas(
        out if hasattr(out, "write") else str(out),
        pagesize=(width, height),
        invariant=1,
        pageCompression=1,
        initialFontName="Arial",
        initialFontSize=6,
    )
    pdf.setTitle(root[0].text)
    pdf.setAuthor("Corral")
    pdf.setSubject(root[1].text)
    pdf.translate(0, height)
    pdf.scale(1, -1)
    ids = {x.get("id"): x for x in root.iter() if x.get("id")}
    fonts = []

    def paint(element, parent, scale=1):
        name = element.tag.rsplit("}", 1)[-1]
        if name in {"defs", "title", "desc", "metadata"}:
            return
        a = element.attrib
        attrs = parent | {
            k: v
            for k, v in a.items()
            if k.startswith(("stroke", "font-", "fill", "text-"))
        }
        pdf.saveState()
        for func, args in re.findall(r"(\w+)\(([^)]*)\)", a.get("transform", "")):
            vals = list(map(float, args.replace(",", " ").split()))
            if func == "translate":
                pdf.translate(*vals)
            elif func == "rotate":
                assert len(vals) == 1
                pdf.rotate(vals[0])
            elif func == "scale":
                assert len(vals) == 1
                pdf.scale(vals[0], vals[0])
                scale *= vals[0]
            else:
                raise ValueError(func)
        x, y = float(a.get("x", 0)), float(a.get("y", 0))
        fill = attrs.get("fill", "#000")
        stroke = attrs.get("stroke", "none")
        flags = {"fill": int(fill != "none"), "stroke": int(stroke != "none")}
        if flags["fill"]:
            pdf.setFillColor(colour(fill))
        if flags["stroke"]:
            pdf.setStrokeColor(colour(stroke))
            pdf.setLineWidth(float(attrs.get("stroke-width", 1)))
            pdf.setLineCap(
                {"butt": 0, "round": 1, "square": 2}[
                    attrs.get("stroke-linecap", "butt")
                ]
            )
            pdf.setLineJoin(
                {"miter": 0, "round": 1, "bevel": 2}[
                    attrs.get("stroke-linejoin", "miter")
                ]
            )
            if attrs.get("stroke-dasharray"):
                pdf.setDash(
                    [
                        float(s)
                        for s in attrs["stroke-dasharray"].replace(",", " ").split()
                    ]
                )
        if name in {"svg", "g"}:
            for child in element:
                paint(child, attrs, scale)
        elif name == "use":
            pdf.translate(x, y)
            paint(ids[a["href"][1:]], attrs, scale)
        elif name == "text":
            face = (
                "ArialBold"
                if attrs.get("font-weight") in {"bold", "600", "700"}
                else "Arial"
            )
            size = float(attrs["font-size"])
            fonts.append(size * scale)
            pdf.translate(x, y)
            pdf.scale(1, -1)
            pdf.setFont(face, size)
            draw = {
                "middle": pdf.drawCentredString,
                "end": pdf.drawRightString,
                "start": pdf.drawString,
            }
            draw[attrs.get("text-anchor", "start")](0, 0, element.text)
        elif name == "path":
            shape = SvgPath(a["d"])
            points = iter(shape.points)
            path = pdf.beginPath()
            for op in shape.operators:
                fn, n = (
                    (path.moveTo, 2),
                    (path.lineTo, 2),
                    (path.curveTo, 6),
                    (path.close, 0),
                )[op]
                fn(*(next(points) for _ in range(n)))
            pdf.drawPath(path, **flags)
        elif name == "rect":
            w, h = float(a["width"]), float(a["height"])
            if "rx" in a:
                pdf.roundRect(x, y, w, h, float(a["rx"]), **flags)
            else:
                pdf.rect(x, y, w, h, **flags)
        elif name == "circle":
            pdf.circle(
                float(a.get("cx", 0)), float(a.get("cy", 0)), float(a["r"]), **flags
            )
        elif name == "line":
            pdf.line(*[float(a[k]) for k in ("x1", "y1", "x2", "y2")])
        else:
            raise ValueError(name)
        pdf.restoreState()

    paint(root, {})
    assert min(fonts) >= 4.999
    assert max(fonts) <= 8.001
    assert sum(s > 7.001 for s in fonts) == sum(k.startswith("panel-") for k in ids)
    pdf.showPage()
    pdf.save()
