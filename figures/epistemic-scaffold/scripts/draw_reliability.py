"""Draw supplementary Figure S5 (success across repeated trials) from local CSV data.

python figures/epistemic-scaffold/scripts/draw_reliability.py --paper-dir corral-paper
"""

import draw
import numpy as np
from agent_data import pass_rates
from agent_plots import NAVY, publish, read_csv, run, text
from metrics import task as task_key
from sources import AGENTS, MODELS

# isort: split
import matplotlib as mpl
from figure_style import SUPPLEMENT_WIDTH as WIDTH
from figure_style import rule, supplement_canvas
from matplotlib.patches import Circle, Wedge
from scientist_baselines import COLORS, LABELS, OPUS

REFUSAL = "#bd402e"


def task_symbol(ax, x, y, wins, color, radius=2.55):
    """Fill one fifth of the circle for each successful attempt, clockwise from noon."""
    ax.add_patch(
        Circle(
            (x, y),
            radius,
            facecolor=color if wins == 5 else "white",
            edgecolor=color if wins else "#b1c1c9",
            lw=mpl.rcParams["axes.linewidth"],
        )
    )
    if 0 < wins < 5:
        ax.add_patch(Wedge((x, y), radius, -90, -90 + 72 * wins, color=color, lw=0))


def refusal_ring(ax, x, y):
    ax.add_patch(
        Circle((x, y), 2.52, facecolor="none", edgecolor=REFUSAL, lw=0.65, zorder=4)
    )


def reliability(means, tasks, refusals):
    """Show the underlying task counts and the two tails of the success distribution."""
    ax = supplement_canvas(450)
    extension = 16.6 * len(LABELS)
    labels = {**draw.LABELS, **LABELS}

    def identity(r):
        return tuple(r[k] for k in ("model", "environment", "level", "task_id"))

    text(ax, 0, 6, "Passes per task", size=mpl.rcParams["axes.labelsize"])
    for n in range(6):
        x = 70 + 19.5 * n
        task_symbol(ax, x, 6, n, NAVY, 3.55)
        text(ax, x + 6, 6, str(n))
    for x, title in [(242, "Pass@k (%)"), (337, r"Pass$^k$ (%)")]:
        text(ax, x, 6, title, align="center")
    text(ax, 0, 20, "Scaffold", color=None)
    text(ax, 112, 20, "Tasks ordered by passes", align="center", color=None)
    for k in range(5):
        text(
            ax,
            201 + 20.5 * k,
            20,
            f"k = {k + 1}" if not k else str(k + 1),
            align="center",
            color=None,
        )
        if k:
            text(
                ax,
                286 + 20.5 * k,
                20,
                f"k = {k + 1}" if k == 1 else str(k + 1),
                align="center",
                color=None,
            )
    for i, (model, name) in enumerate(MODELS.items()):
        group = [t for t in tasks if t["model"] == model]
        flagged = {identity(t): t for t in refusals if t["model"] == model}
        y = 33 + i * 62 + (extension if i > list(MODELS).index(OPUS) else 0)
        rule(ax, 0, WIDTH, y - 6)
        text(ax, 0, y, name, size=mpl.rcParams["axes.labelsize"])
        coverage = f"{len(group)} tasks"
        text(ax, 178, y, coverage, align="right", color=None)
        arms = (*AGENTS, *LABELS) if model == OPUS else AGENTS
        for j, agent in enumerate(arms):
            color = COLORS[agent] if agent in LABELS else draw.symbol(j)["color"]
            center = y + 12.5 + j * 16.6
            text(ax, 0, center, labels[agent], color="black")
            ordered = sorted(group, key=lambda r: r[agent], reverse=True)
            for k, task in enumerate(ordered):
                col, row = divmod(k, 2)
                x, cy = 44 + col * 5.12, center - 3.1 + row * 6.2
                task_symbol(ax, x, cy, task[agent], color, radius=2.05)
                info = flagged.get(identity(task), {})
                if info.get(agent + "_refusals", 0):
                    refusal_ring(ax, x, cy)
            if agent in LABELS:
                series = np.mean(
                    [[pass_rates(t[agent], k) for k in range(1, 6)] for t in group],
                    axis=0,
                )
            else:
                series = means[i, j]
            for k in range(5):
                text(
                    ax,
                    209 + 20.5 * k,
                    center,
                    f"{series[k, 0]:.1f}",
                    align="right",
                )
                if k:
                    text(
                        ax,
                        294 + 20.5 * k,
                        center,
                        f"{series[k, 1]:.1f}",
                        align="right",
                    )
    rule(ax, 0, WIDTH, 400 + extension)
    refusal_ring(ax, 159, 409 + extension)
    text(ax, 166, 409 + extension, "At least one refusal")
    return ax.figure


def performance(tasks):
    """Average per-task probabilities within each model, then weight models equally."""
    rates = np.array([[pass_rates(n, k) for k in range(1, 6)] for n in range(6)])
    means = []
    for model in MODELS:
        wins = np.array([[r[a] for a in AGENTS] for r in tasks if r["model"] == model])
        if not wins.size or np.any((wins < 0) | (wins > 5)):
            raise ValueError(f"Check task counts for {model}")
        means.append(rates[wins].mean(axis=0))
    return np.array([*means, np.mean(means, axis=0)])


def add_scientist_passes(tasks, rows):
    """Join only the S5 display rows. The model means still use the three shared arms."""
    opus = {task_key(t): t for t in tasks if t["model"] == OPUS}
    if (
        len(opus) != 54
        or len(rows) != len(opus)
        or {task_key(r) for r in rows} != opus.keys()
    ):
        raise ValueError("Expected exactly the 54 matched Opus 4.7 tasks for S5")
    for row in rows:
        for agent in LABELS:
            wins = int(row[agent])
            if row["model"] != OPUS or not 0 <= wins <= 5:
                raise ValueError(f"Invalid S5 pass count for {agent}, {task_key(row)}")
            opus[task_key(row)][agent] = wins


@mpl.rc_context()
def build(data_dir, output_dir, paper_dir=None):
    tasks = read_csv(data_dir, "matched_tasks")
    refusals = read_csv(data_dir, "refusals")
    flags = read_csv(data_dir, "react_flags")
    for group, suffix in ((tasks, ""), (refusals, "_refusals")):
        for row in group:
            for arm in AGENTS:
                row[arm + suffix] = int(row[arm + suffix])
    (circuit,) = flags
    if (
        circuit["environment"] != "resistor_network"
        or circuit["status"] != "refusal"
        or not any(
            r["model"] == circuit["model"]
            and task_key(r) == task_key(circuit)
            and r["react_refusals"] > 0
            for r in refusals
        )
    ):
        raise ValueError("Check the ReAct refusal annotation against the caption.")
    curves = performance(tasks)
    sensitivity = performance(
        [t for t in tasks if t["environment"] != "spectra_elucidation"]
    )
    epi, native, react = (AGENTS.index(a) for a in ("epistemic", "native", "react"))
    add_scientist_passes(tasks, read_csv(data_dir, "scientist_passes"))
    title = "Pass@k and Pass^k across repeated trials by model and scaffold"
    publish(
        "reliability",
        reliability(curves, tasks, refusals),
        title,
        output_dir,
        paper_dir,
        counts={
            "CircuitEmptyReplies": int(circuit["empty_replies"]),
            "ComparisonTasks": len({task_key(t) for t in tasks}),
            "ComparisonPairs": len(tasks),
        },
        percentages={
            "EpistemicPassAtFive": curves[-1, epi, 4, 0],
            "NativePassAtFive": curves[-1, native, 4, 0],
            "EpistemicPassAllFive": curves[-1, epi, 4, 1],
            "NativePassAllFive": curves[-1, native, 4, 1],
            "ReActPassAllFive": curves[-1, react, 4, 1],
            # S13 counts observed five-for-five outcomes on the full S5 roster.
            **{
                f"{label}ObservedAllFive": 100 * np.mean([t[arm] == 5 for t in tasks])
                for arm, label in (
                    ("react", "ReAct"),
                    ("native", "Native"),
                    ("epistemic", "Epistemic"),
                )
            },
            "EpistemicPassAllWithoutSpectroscopy": sensitivity[-1, epi, 4, 1],
            "NativePassAllWithoutSpectroscopy": sensitivity[-1, native, 4, 1],
        },
    )


if __name__ == "__main__":
    run(build, __doc__)
