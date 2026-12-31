"""Read the supplied workflow artwork into a Matplotlib axes without rasterising it."""

import xml.etree.ElementTree as ET
from functools import cache

from figure_style import FIG, axes
from fontTools.pens.recordingPen import RecordingPen
from fontTools.svgLib.path import parse_path
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from matplotlib.transforms import Affine2D


def svg_path(data):
    pen = RecordingPen()
    parse_path(data, pen)
    commands = {
        "moveTo": Path.MOVETO,
        "lineTo": Path.LINETO,
        "curveTo": Path.CURVE4,
        "qCurveTo": Path.CURVE3,
    }
    vertices, codes = [], []
    for op, points in pen.value:
        if op == "closePath":
            vertices.append((0, 0))
            codes.append(Path.CLOSEPOLY)
        elif op != "endPath":
            vertices.extend(points)
            codes.extend([commands[op]] * len(points))
    return Path(vertices, codes)


@cache
def workflow_svg():
    return ET.parse(FIG / "panel-a-wetlab-annotation-workflow.svg").getroot()


def artwork(root):
    """Expand the shared SVG icons at their positions in the conversation and graph."""
    icons = {g.get("id"): g for g in root.findall("./{*}defs/{*}g")}
    for node in root.find("./{*}g[@id='panel-a']").iter():
        if node.tag.endswith("}use"):
            href = node.get("{http://www.w3.org/1999/xlink}href")
            for part in icons[href.removeprefix("#")]:
                yield part, float(node.get("x")), float(node.get("y"))
        elif not node.tag.endswith("}g"):
            yield node, 0, 0


def workflow(fig):
    """Use the standalone artwork at print size. The figure adds its own letter."""
    root = workflow_svg()
    bounds = root.find(".//{*}clipPath[@id='workflow-bounds']/{*}rect")
    left, top, width, height = (
        float(bounds.get(k)) for k in ("x", "y", "width", "height")
    )
    ax = axes(fig, left, top, width, height, "panel-a")
    ax.set(xlim=(left, left + width), ylim=(top + height, top))
    ax.set_axis_off()

    align = {"middle": "center", "start": "left", "end": "right"}
    for node, dx, dy in artwork(root):
        tag = node.tag.split("}")[-1]
        if tag == "text":
            ax.text(
                float(node.get("x")) + dx,
                float(node.get("y")) + dy,
                node.text,
                color=node.get("fill", root.get("fill")),
                ha=align[node.get("text-anchor", "start")],
                va="baseline",
                size=float(node.get("font-size")),
                weight="bold"
                if node.get("font-weight") in {"700", "bold"}
                else "normal",
                stretch=node.get("font-stretch", "normal"),
                zorder=1,
            )
        elif tag == "path":
            dashes = node.get("stroke-dasharray")
            ax.add_patch(
                PathPatch(
                    svg_path(node.get("d")).transformed(Affine2D().translate(dx, dy)),
                    facecolor=node.get("fill", "none"),
                    edgecolor=node.get("stroke", "none"),
                    linewidth=float(node.get("stroke-width", "1")),
                    capstyle=node.get("stroke-linecap", "butt"),
                    joinstyle=node.get("stroke-linejoin", root.get("stroke-linejoin")),
                    linestyle=(0, list(map(float, dashes.split())))
                    if dashes
                    else "solid",
                )
            )
        else:
            raise ValueError(f"Unknown SVG element {tag}")
