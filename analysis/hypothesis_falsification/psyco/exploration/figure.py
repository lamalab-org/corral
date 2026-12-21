"""Draw the task-level comparison from saved counts."""

from io import StringIO

import matplotlib as mpl
import pandas as pd
from analysis.hypothesis_falsification.plotting import (
    AMBER,
    BLUE,
    FAINT,
    INK,
    MUTED,
    TEAL,
    WHITE,
    block,
    text,
)
from analysis.hypothesis_falsification.psyco import HERE
from matplotlib.figure import Figure

from . import OUT

LABELS = {
    "psy_l1_t01_hsns_structure": "HSNS structure",
    "psy_l1_t05_defensible_comparisons": "Defensible comparisons",
    "psy_l1_t09_careless_responding": "Cross-instrument correlations",
    "psy_l2_t01_group_comparability": "Group comparability",
    "psy_l2_t03_population_classification": "Population classification",
    "psy_l2_t08_misfit_replication": "Misfit replication",
    "all": "All six tasks",
}
OBSERVED = (TEAL, "#76BEB3", "#9EADBC", FAINT)
REPLAY = (BLUE, AMBER, FAINT)


def stacked(ax, x, y, counts, total, colors):
    assert sum(counts) == total
    for value, color in zip(counts, colors, strict=True):
        width = 300 * value / total
        block(ax, x, y, width, 23, color)
        x += width


def key(ax, left, title, labels, colors):
    text(ax, left, 98, title, 19, INK, True)
    for (offset, label), color in zip(labels, colors, strict=True):
        block(ax, left + offset, 133, 12, 12, color)
        text(ax, left + offset + 16, 133, label, 14, MUTED)


def draw():
    timing = pd.read_csv(OUT / "timing_summary.csv")
    timing = timing[timing["sample"].eq("submitted")].set_index("scope")
    scores = pd.read_csv(OUT / "task_summary.csv").set_index("task_id")
    fig = Figure(figsize=(12.2, 6.5), facecolor=WHITE)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1220), ylim=(650, 0))
    ax.set_axis_off()
    text(
        ax, 27, 38, "Psyco   /   Model exploration and rescoring by task", 28, INK, True
    )
    text(ax, 1190, 40, "CORRAL MINI V2", 15, TEAL, True, "right")
    block(ax, 28, 68, 1162, 1, FAINT)
    key(
        ax,
        275,
        "a    Observed fits across 540 submissions",
        [
            (0, "Basic → extended"),
            (152, "Other extended"),
            (293, "Basic only"),
            (397, "Unclear"),
        ],
        OBSERVED,
    )
    key(
        ax,
        780,
        "b    Rescoring the 340 failures",
        [(0, "Model alone"), (120, "Also update estimates"), (308, "Still failed")],
        REPLAY,
    )
    for x, label in [
        (28, "Task"),
        (275, "Share of submissions"),
        (780, "Share of failures"),
    ]:
        text(ax, x, 176, label, 15, MUTED, True)
    for x, label in [(662, "Moved"), (733, "Call"), (1190, "Passed")]:
        text(ax, x, 176, label, 15, MUTED, True, "right")
    block(ax, 28, 194, 1162, 1, FAINT)
    for i, (tid, label) in enumerate(LABELS.items()):
        t, s = timing.loc[tid], scores.loc[tid]
        assert s.submitted == t.n
        total = tid == "all"
        y = 221 + i * 46 + 10 * total
        if total:
            block(ax, 28, y - 29, 1162, 1, FAINT)
        text(ax, 28, y, label, 16, INK, total)
        stacked(
            ax,
            275,
            y,
            [
                t.basic_then_extended,
                t.extended_first + t.same_batch,
                t.basic_only,
                t.unknown,
            ],
            t.n,
            OBSERVED,
        )
        stacked(
            ax,
            780,
            y,
            [s.model_only, s.extra_from_numbers, s.no_pass],
            s.failed,
            REPLAY,
        )
        median = t.median_transition_call
        text(ax, 662, y, f"{t.basic_then_extended}/{t.n}", 16, INK, total, "right")
        text(
            ax,
            733,
            y,
            f"{median:g}" if pd.notna(median) else "—",
            16,
            INK,
            total,
            "right",
        )
        text(ax, 1190, y, f"{s.any_pass}/{s.failed}", 16, INK, total, "right")
    block(ax, 28, 541, 1162, 1, FAINT)
    for y, line in enumerate(
        [
            "a   Moved counts a basic fit followed by an extended fit in a later batch. Call is the median computation at that transition.",
            "     Other extended includes extended fits seen first or alongside the first basic fit. Unclear means no fit could be classified.",
            "b   Passed counts failures with any passing alternative. The gold segment adds cases that required recalculated estimates.",
        ]
    ):
        text(ax, 28, 568 + y * 27, line, 16, MUTED)
    return fig


def main():
    with mpl.rc_context(
        {"font.family": "DejaVu Sans", "svg.fonttype": "none", "svg.hashsalt": "psyco"}
    ):
        fig = draw()
        path = HERE / "figures" / "model-exploration"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path.with_suffix(".png"), dpi=160)
        svg = StringIO()
        fig.savefig(svg, format="svg", metadata={"Date": None})
        lines = (line.rstrip() for line in svg.getvalue().splitlines())
        path.with_suffix(".svg").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
