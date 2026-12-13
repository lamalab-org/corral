"""Reproduce the two-panel marker comparison from the aggregate CSVs."""

import csv
import io
import math
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict

from figure_style import (
    FAMILIES,
    FIG,
    GRID,
    HERE,
    INK,
    MUTED,
    S,
    W,
    line,
    obj,
    panel,
    rect,
    text,
)
from pypdf import PdfReader, PdfWriter
from vector_pdf import write_pdf

NAME = "epistemic-annotation-model-scaffold"
HEIGHT_MM = 82
H = HEIGHT_MM * 72 / 25.4
Y0, Y1 = 36, 180
X0 = 30
SIDE = Y1 - Y0
AXIS = "#82949f"
WHITE = "#ffffff"
PRODUCTIVE, BREAKDOWNS, CHECKS = (
    "Productive patterns",
    "Graph breakdowns",
    "Per-trace checks",
)
COLOURS = {PRODUCTIVE: "#346da1", BREAKDOWNS: "#bd512d", CHECKS: "#717173"}


def collect(file, source, unit):
    with (HERE / file).open() as fp:
        return [
            r for r in csv.DictReader(fp) if r["source"] == source and r["unit"] == unit
        ]


def mark(g, x, y, section, size=1.89):
    attrs = {"stroke": WHITE, "stroke_width": 0.43}
    col = COLOURS[section]
    if section == PRODUCTIVE:
        return obj(g, "circle", cx=x, cy=y, r=size, fill=col, **attrs)
    if section == BREAKDOWNS:
        a = size * 1.21
        path = f"M{x:.5f} {y - a:.5f} L{x + a:.5f} {y + 0.79 * a:.5f} L{x - a:.5f} {y + 0.79 * a:.5f} Z"
        return obj(g, "path", d=path, fill=col, **attrs)
    assert section == CHECKS
    r = size * 0.90
    return rect(g, x - r, y - r, 2 * r, 2 * r, col, **attrs)


def vertical(g, x, y, label):
    axis = obj(g, "g", transform=f"translate({x} {y}) rotate(-90)")
    text(axis, 0, 0, label, 6, INK, "middle")


def scatter(root, rows, source, raw, combined):
    title = "Variation in counts per trace" if raw else "Variation in trace prevalence"
    if combined:
        text(root, 1.3, 9, "b", 8, bold=True)
        g = obj(root, "g", id="prevalence-scatter", role="group", aria_label=title)
    else:
        g = panel(root, "a", 1.3, 9, title)
    text(g, 12.3, 9, title, 7, bold=True)
    text(g, 12.3, 20.5, "Above the line, model differences are larger.", 5.65, MUTED)
    vertical(g, 7, (Y0 + Y1) / 2, "Relative difference across model versions")
    text(
        g, X0 + SIDE / 2, 201, "Relative difference between scaffolds", 6, INK, "middle"
    )
    line(g, X0, Y1, X0 + SIDE, Y0, "#8d9da7", 0.62, "2.5 2")
    line(g, X0, Y1, X0, Y0, AXIS, 0.5)
    line(g, X0, Y1, X0 + SIDE, Y1, AXIS, 0.5)
    for i in range(5):
        x, y = X0 + i * SIDE / 4, Y1 - i * SIDE / 4
        label = f"{i / 2:.1f}"
        line(g, x, Y1, x, Y1 + 2.3, AXIS, 0.48)
        line(g, X0 - 2.3, y, X0, y, AXIS, 0.48)
        text(g, x, Y1 + 9, label, 5.65, MUTED, "middle")
        text(g, X0 - 4.5, y + 1.9, label, 5.65, MUTED, "end")
    # Coincident checks share a symbol labelled with their multiplicity.
    groups = defaultdict(list)
    pos = {}
    for r in rows:
        if not r["model_difference"]:
            assert int(r["count"]) == 0
            continue
        s, m = float(r["scaffold_difference"]), float(r["model_difference"])
        x, y = round(X0 + s * SIDE / 2, 5), round(Y1 - m * SIDE / 2, 5)
        pos[r["measure"]] = (x, y)
        groups[(x, y, r["section"])].append(r)
    for (x, y, section), members in groups.items():
        entry = obj(
            g,
            "g",
            id="point-" + members[0]["measure"],
            data_measures=" ".join(r["measure"] for r in members),
        )
        mark(entry, x, y, section)
        caption = " / ".join(r["label"] for r in members)
        r = members[0]
        obj(entry, "title").text = (
            f"{caption} · models {float(r['model_difference']):.3f}, "
            f"scaffolds {float(r['scaffold_difference']):.3f}"
        )
        if len(members) > 1:
            text(
                g,
                x - 4.8,
                y - 1,
                f"\N{MULTIPLICATION SIGN}{len(members)}",
                5.45,
                MUTED,
                "end",
            )

    def label(key, words, dx, dy, anchor="start"):
        x, y = pos[key]
        tx, ty = x + dx, y + dy
        inset = 2.6 / math.hypot(dx, dy)
        line(g, x + inset * dx, y + inset * dy, tx, ty, "#97a8b2", 0.4)
        text(
            g,
            tx + (2 if anchor == "start" else -2),
            ty + 1.8,
            words,
            5.3,
            MUTED,
            anchor,
        )

    if source == "reviewed":
        label("known_invalid_submission", "Known invalid submission", -14, -13)
        label("fabricated_evidence", "Fabricated evidence", -13, -12, "end")
        if raw:
            label("unsupported_judgment", "Unsupported judgement", 5, 37, "end")
            label("stalled_revision", "Stalled revision", -10, 15, "end")
        else:
            label("unsupported_judgment", "Unsupported judgement", 17, -2)
            label("stalled_revision", "Stalled revision", 13, 7)
        label("fixed_belief_trace", "Fixed belief", 11, 6)
    else:
        label("known_invalid_submission", "Known invalid submission", -20, -13)
        label(
            "stalled_revision",
            "Stalled revision",
            10,
            25 if raw else 13,
            "end" if raw else "start",
        )
        label("fixed_belief_trace", "Fixed belief", 9, 8)


def bars(root, rows, raw, combined):
    title = "Marker composition by model and scaffold"
    if combined:
        g = obj(root, "g", id="marker-composition", role="group", aria_label=title)
        text(g, 201.5, 9, title, 7, bold=True)
    else:
        g = panel(root, "b", 190.5, 9, title)
    note = (
        "Each graph match counts. Each per-trace check counts once if flagged."
        if raw
        else "Each measure counts once per trace if present, regardless of repetitions."
    )
    text(g, 201.5, 20.5, note, 5.65, MUTED)
    vertical(g, 195.9, (Y0 + Y1) / 2, "Share of markers (%)")
    start = 217.6
    line(g, start, Y0, start, Y1, AXIS, 0.5)
    for t in range(0, 101, 20):
        y = Y1 - t * SIDE / 100
        text(g, start - 4.3, y + 1.9, t, 5.65, MUTED, "end")
        line(g, start - 2, y, start, y, AXIS, 0.5)
        line(g, start + 0.2, y, 517, y, GRID, 0.34)
    assert len(rows) == 18
    for i, family in enumerate(FAMILIES):
        first = 222.4 + i * 100.1
        text(g, first + 45.7, 30.9, family, 6.1, INK, "middle", True)
        for j in range(3):
            x = first + j * 31.85
            pair = rows[6 * i + 2 * j : 6 * i + 2 * j + 2]
            assert all(
                r["family"] == family and r["model"] == pair[0]["model"] for r in pair
            )
            for idx, r in enumerate(pair):
                assert (r["scaffold"] == "react") == (idx == 0)
                w, left = 13.15, x + idx * 14.75
                bar = obj(g, "g", id=f"bar-{i}-{j}-{idx}")
                text(g, left + w / 2, 189, "RC"[idx], 5.55, MUTED, "middle")
                bottom = Y1
                for category, section in (
                    ("productive", PRODUCTIVE),
                    ("checks", CHECKS),
                    ("breakdowns", BREAKDOWNS),
                ):
                    pct = float(r[category + "_pct"])
                    h = pct * SIDE / 100
                    tile = rect(bar, left, bottom - h, w, h, COLOURS[section])
                    obj(tile, "title").text = (
                        f"{family} {r['model_version']} · {r['scaffold']} · "
                        f"{section} · {r[category]}/{r['total']} ({pct:.2f}%)"
                    )
                    if pct >= 4:
                        text(
                            bar,
                            left + w / 2,
                            bottom - h / 2 + 1.84,
                            f"{pct:.0f}%",
                            5.05,
                            WHITE,
                            "middle",
                            True,
                        )
                    bottom -= h
                assert abs(bottom - Y0) < 0.001
            line(g, x, 192.4, x + 27.9, 192.4, AXIS, 0.4)
            text(g, x + 13.95, 201, pair[0]["model_version"], 5.6, INK, "middle")


def comparison(root, source, unit, combined=False):
    """Draw the same two views in the standalone PDF and the main figure."""
    raw = unit == "occurrences"
    points = collect("marker-differences.csv", source, unit)
    composition = collect("marker-composition.csv", source, unit)
    assert len(points) == 31
    assert sum(int(p["count"]) > 0 for p in points) == 30
    scatter(root, points, source, raw, combined)
    bars(root, composition, raw, combined)
    legend = obj(root, "g", id="key")
    line(legend, 1.3, 210, W - 1.3, 210, GRID, 0.45)
    for x, section in [(9, PRODUCTIVE), (81, BREAKDOWNS), (152, CHECKS)]:
        mark(legend, x, 221, section, 2.45)
        text(legend, x + 5, 223, section, 5.85)
    for x, key, note in [(230, "R", "ReAct"), (268, "C", "Coding scaffold")]:
        text(legend, x, 223, key, 5.85, INK, bold=True)
        text(legend, x + 6.6, 223, note, 5.85)
    text(
        legend,
        514.7,
        223,
        f"{source.capitalize()} annotations  ·  4,313 traces",
        5.65,
        MUTED,
        "end",
    )


def render(source, unit):
    raw = unit == "occurrences"
    name = (
        NAME
        + ("" if raw else "-presence")
        + ("" if source == "reviewed" else "-published")
    )
    title = (
        source.capitalize()
        + " annotations, "
        + ("all occurrences" if raw else "one count per measure per trace")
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
    obj(root, "title", id="title").text = "Model and scaffold differences. " + title
    obj(root, "desc", id="desc").text = (
        "Corral Mini v2. Above the diagonal, average relative differences "
        "between versions in the same model family exceed differences between scaffolds. "
        "Stacked bars show marker shares for each of the 18 combinations. "
        "R denotes ReAct and C denotes the family\N{RIGHT SINGLE QUOTATION MARK}s coding scaffold."
    )
    rect(root, 0, 0, W, H, WHITE)
    comparison(root, source, unit)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(
        FIG / (name + ".svg"), encoding="utf-8", xml_declaration=True
    )
    buf = io.BytesIO()
    write_pdf(root, buf, W, H)
    subprocess.run(
        ["pdftoppm", "-r", "600", "-png", "-singlefile", "-", str(FIG / name)],
        input=buf.getvalue(),
        check=True,
    )
    return title, PdfReader(buf)


if __name__ == "__main__":
    pdf = PdfWriter()
    pdf.add_metadata(
        {"/Title": "Epistemic markers across models and scaffolds", "/Author": "Corral"}
    )
    for source in ("reviewed", "published"):
        for unit in ("occurrences", "presence"):
            label, page = render(source, unit)
            pdf.append(page, outline_item=label)
    pdf.write(FIG / (NAME + ".pdf"))
