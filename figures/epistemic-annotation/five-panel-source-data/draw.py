"""Render the main figure with the trace prevalence comparison as panel b.

The original filename is kept for compatibility with existing manuscript links.
"""

import argparse
import csv
import itertools
import subprocess
import xml.etree.ElementTree as ET

from figure_style import (
    CODING,
    FAMILIES,
    FIG,
    GRID,
    HERE,
    INK,
    MUTED,
    REACT,
    S,
    W,
    line,
    obj,
    panel,
    rect,
    symbol,
    text,
)
from markers import comparison
from vector_pdf import write_pdf

HEIGHT_MM = 189
H = HEIGHT_MM * 72 / 25.4
COMPARISON_Y = 167
OUTCOMES_Y = 400


def workflow(root):
    g = panel(root, "a", 1.3, 9, "Epistemic annotation workflow")
    original = ET.parse(FIG / "panel-a-wetlab-annotation-workflow.svg").getroot()
    assert original.get("viewBox") == "0 0 552 177"
    scale = (W - 10) / 552
    diagram = obj(
        g,
        "g",
        id="workflow",
        transform=f"translate(9.7 0) scale({scale:.8f})",
        fill=original.get("fill"),
    )
    for e in original:
        if e.tag in (S + "title", S + "desc") or (
            e.tag == S + "text" and e.text == "a"
        ):
            continue
        diagram.append(e)
    # Keep the source artwork intact and limit its labels to 7 pt at print size.
    for e in diagram.iter():
        if "font-size" in e.attrib:
            pt = (
                7
                if e.get("font-weight") == "bold"
                else min(6.5, float(e.get("font-size")) * scale)
            )
            e.set("font-size", f"{pt / scale:.6f}")
    return g


def profile(root, rows, integrity):
    left = 1.3 if integrity else 264.2
    letter = "c" if integrity else "d"
    title = (
        "Evaluation integrity"
        if integrity
        else "Execution reliability in inference optimisation"
    )
    subtitle = (
        "Traces with an integrity flag across eight environments (%)"
        if integrity
        else "Traces with repeated failure or generation breakdown (%)"
    )
    g = panel(root, letter, left, 11.6, title)
    text(g, left + 11, 21.7, subtitle, 5.85, MUTED)
    ticks = (0, 5, 10, 15) if integrity else (0, 25, 50, 75, 100)
    ytop, ybot = 39, 102.6

    def yy(v):
        return ybot - float(v) / ticks[-1] * (ybot - ytop)

    assert len(rows) == 18
    for j, fam in enumerate(FAMILIES):
        x = left + 24.5 + j * 78.5
        w = 65
        text(g, x + w / 2, 33.3, fam, 5.9, INK, "middle", True)
        for t in ticks:
            line(g, x, yy(t), x + w, yy(t), GRID, 0.4)
            if j == 0:
                text(g, x - 4, yy(t) + 1.85, t, 5.4, MUTED, "end")
        points = (x + 8.8, x + w / 2, x + w - 8.8)
        values = [a for a in rows if a["family"] == fam]
        for k, r in enumerate(values[::2]):
            text(g, points[k], 111.7, r["model_version"], 5.35, MUTED, "middle")
        for is_code, colour in enumerate([REACT, CODING]):
            series = values[is_code::2]
            offset = 2.05 if is_code else -2.05
            loc = []
            for center_x, r in zip(points, series, strict=True):
                assert (r["scaffold"] != "react") == bool(is_code)
                px = center_x + offset
                low, high = yy(r["low_pct"]), yy(r["high_pct"])
                assert ytop - 0.01 <= high <= low <= ybot + 0.01
                tint = "#b17e98" if is_code else "#73a19f"
                if low - high > 0.001:
                    line(g, px, low, px, high, tint, 0.55)
                    for sy in (low, high):
                        line(g, px - 1.65, sy, px + 1.65, sy, tint, 0.55)
                loc.append((px, yy(r["pct"])))
            for a, b in itertools.pairwise(loc):
                line(g, *a, *b, colour, 0.85, "2.5 1.65" if is_code else None)
            for (px, py), r in zip(loc, series, strict=False):
                mark = symbol(g, px, py, colour, box=bool(is_code), r=1.62, solid=False)
                obj(
                    mark, "title"
                ).text = f"{fam} {r['model_version']} · {r['scaffold']} · {r['hits']}/{r['n']} ({float(r['pct']):.2f}%)"


def draw(source):
    def load(file):
        with (HERE / file).open() as fp:
            return [r for r in csv.DictReader(fp) if r["source"] == source]

    rates = load("scaffold-rates.csv")
    name = "epistemic-annotation-five-panel" + (
        "-published" if source == "published" else ""
    )
    root = ET.Element(
        S + "svg",
        {
            "width": "183mm",
            "height": f"{HEIGHT_MM}mm",
            "viewBox": f"0 0 {W:.7f} {H:.7f}",
            "font-family": "Arial, Helvetica, sans-serif",
            "role": "img",
            "aria-labelledby": "title desc",
        },
    )
    obj(
        root, "title", id="title"
    ).text = "Epistemic patterns across models and agent scaffolds"
    obj(root, "desc", id="desc").text = (
        f"Corral Mini v2, {source} annotations. The workflow is followed by a "
        "comparison of model versions and scaffolds. Each measure counts at most once per trace. "
        "The scatter shows relative differences in prevalence and the bars show marker shares. "
        "Lower panels show integrity and reliability flag rates with 95% task bootstrap intervals."
    )
    rect(root, 0, 0, W, H, "#ffffff")
    workflow(root)
    middle = obj(
        root,
        "g",
        id="panel-b",
        role="group",
        aria_label="Model and scaffold comparison",
        transform=f"translate(0 {COMPARISON_Y})",
    )
    comparison(middle, source, "presence", combined=True)
    lower = obj(root, "g", id="outcomes", transform=f"translate(0 {OUTCOMES_Y})")
    line(lower, 1.3, 0, W - 2, 0, "#b7c8ce", 0.54)
    profile(lower, [r for r in rates if r["outcome"] == "integrity"], True)
    profile(lower, [r for r in rates if r["outcome"] == "reliability"], False)
    legend = obj(lower, "g", id="scaffold-key")
    for x, t, c, is_code in [
        (146, "ReAct", REACT, False),
        (205, "Coding scaffold", CODING, True),
    ]:
        line(legend, x, 126.3, x + 16, 126.3, c, 0.86, "2.5 1.65" if is_code else None)
        symbol(legend, x + 8, 126.3, c, box=is_code, r=1.62, solid=False)
        text(legend, x + 20, 128.3, t, 5.9)
    for y in (122.3, 130.3):
        line(legend, 284, y, 289, y, MUTED, 0.6)
    line(legend, 286.5, 122.3, 286.5, 130.3, MUTED, 0.6)
    text(legend, 294, 128.3, "95% task bootstrap interval", 5.9)
    ids = [e.get("id") for e in root.iter() if e.get("id")]
    assert len(set(ids)) == len(ids)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(
        FIG / (name + ".svg"), encoding="utf-8", xml_declaration=True
    )
    write_pdf(root, FIG / (name + ".pdf"), W, H)
    subprocess.run(
        [
            "pdftoppm",
            "-r",
            "600",
            "-png",
            "-singlefile",
            str(FIG / (name + ".pdf")),
            str(FIG / name),
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--published",
        action="store_true",
        help="Render the original published annotations",
    )
    draw("published" if parser.parse_args().published else "reviewed")
