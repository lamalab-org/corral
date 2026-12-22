"""Draw supplementary Figure S7 (responses to feedback within trials) from local CSV data.

python figures/epistemic-scaffold/scripts/draw_responses.py --paper-dir corral-paper
"""

from collections import Counter

from agent_plots import NAVY, publish, read_csv, run, text
from responses import first_reports, full_windows, outcome

# isort: split
import matplotlib as mpl
from figure_style import supplement_canvas
from matplotlib.patches import PathPatch
from matplotlib.path import Path


def feedback(pairs):
    """Alluvial chart. A ribbon follows the same trials between the two time windows."""
    ax = supplement_canvas(202)
    colors = [NAVY, "#519594", "#ad7794"]
    names = ["Test interpreted", "Test only", "No test"]
    index = {"interpreted": 0, "test_only": 1, "no_test": 2}
    counts = Counter((index[outcome(a)], index[outcome(b)]) for a, b in pairs)
    unit = 136 / len(pairs)
    starts = [[], []]
    for side, (x, heading) in enumerate([(94, "First half"), (291, "Second half")]):
        y = 18
        text(
            ax,
            x,
            6,
            heading,
            size=mpl.rcParams["axes.labelsize"],
            align="center",
            bold=True,
        )
        for c, name in enumerate(names):
            n = sum(v for pair, v in counts.items() if pair[side] == c)
            h = n * unit
            starts[side].append(y)
            ax.fill_between(
                [x - 2.4, x + 2.4], y, y + h, color=colors[c], lw=0, zorder=2
            )
            center = max(y + h / 2, y + 1.5)
            align = "left" if side else "right"
            dx = 10 if side else -10
            text(ax, x + dx, center - 4.8, name, align=align, bold=True)
            text(
                ax,
                x + dx,
                center + 5.0,
                f"{n}  ({100 * n / len(pairs):.1f}%)",
                align=align,
                color=None,
            )
            y += h + 17
    for (i, j), n in sorted(counts.items()):
        a, b = starts[0][i], starts[1][j]
        h = unit * n
        starts[0][i] += h
        starts[1][j] += h
        points = [
            (96, a),
            (180, a),
            (205, b),
            (289, b),
            (289, b + h),
            (205, b + h),
            (180, a + h),
            (96, a + h),
            (96, a),
        ]
        path = Path(
            points,
            [
                Path.MOVETO,
                *[Path.CURVE4] * 3,
                Path.LINETO,
                *[Path.CURVE4] * 3,
                Path.CLOSEPOLY,
            ],
        )
        ax.add_patch(
            PathPatch(
                path,
                facecolor=colors[i],
                alpha=0.33 if i == j else 0.54,
                lw=0,
                gid=f"pair-{i}-{j}",
            )
        )
        if i == j == 0:
            text(
                ax,
                192.5,
                (a + b + h) / 2,
                f"{n} in both halves",
                align="center",
                bold=True,
                color=NAVY,
            )
    return ax.figure


@mpl.rc_context()
def build(data_dir, output_dir, paper_dir=None):
    events = read_csv(data_dir, "feedback_events")
    for event in events:
        for key in ("turn", "preproposal_turns", "next_test", "interpreted", "message"):
            event[key] = int(event[key]) if event[key] else None
    events.sort(key=lambda r: (r["trace_id"], r["message"]))
    pairs, _ = first_reports(events)
    full = [pair for pair in pairs if full_windows(pair)]
    early, late = (
        sum(outcome(pair[i]) == "interpreted" for pair in full) for i in range(2)
    )
    both = sum(all(outcome(event) == "interpreted" for event in pair) for pair in pairs)
    title = f"Agents interpreted new test results after both early and late feedback in {both} of {len(pairs)} trials"
    publish(
        "responses",
        feedback(pairs),
        title,
        output_dir,
        paper_dir,
        counts={
            "InterpretedBoth": both,
            "PairedTrials": len(pairs),
            "CompleteWindowsTrials": len(full),
            "InterpretedEarly": early,
            "InterpretedLate": late,
        },
    )


if __name__ == "__main__":
    run(build, __doc__)
