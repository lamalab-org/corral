"""Draw supplementary Figure S4 (success across repeated trials) from local CSV data.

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
from prevalence import copy_to_paper
from scientist_baselines import COLORS, LABELS, OPUS

REFUSAL = "#bd402e"
SUSPECTED = "#bd7005"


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


def excluded_symbol(ax, x, y, refused):
    """Distinguish a refusal from the matching exclusion, even in greyscale."""
    color = REFUSAL if refused else "#94a4ae"
    ax.add_patch(
        Circle(
            (x, y),
            2.55,
            facecolor=color if refused else "white",
            edgecolor=color,
            lw=mpl.rcParams["axes.linewidth"],
        )
    )
    ax.plot(
        [x - 1.6, x + 1.6],
        [y + 1.6, y - 1.6],
        color="white" if refused else color,
    )


def suspected_symbol(ax, x, y, excluded):
    """Opus ReAct had empty replies. The slash alone denotes a matched exclusion."""
    ax.plot(
        x,
        y,
        marker="D",
        ms=5.3,
        mec=SUSPECTED,
        mew=0.8,
        mfc=SUSPECTED if excluded else "white",
        zorder=3,
    )
    if excluded:
        ax.plot([x - 1.3, x + 1.3], [y + 1.3, y - 1.3], color="white", zorder=4)


def reliability(means, tasks, exclusions, react_flags):
    """Show the underlying task counts and the two tails of the success distribution."""
    ax = supplement_canvas(450)
    extension = 16.6 * len(LABELS)
    labels = {**draw.LABELS, **LABELS}

    def identity(r):
        return tuple(r[k] for k in ("model", "environment", "level", "task_id"))

    flags = {identity(r): r["status"] for r in react_flags}
    text(ax, 0, 6, "Passes per task", size=mpl.rcParams["axes.labelsize"], bold=True)
    for n in range(6):
        x = 70 + 19.5 * n
        task_symbol(ax, x, 6, n, NAVY, 3.55)
        text(ax, x + 6, 6, str(n))
    for x, title in [(242, "At least one pass (%)"), (337, "All pass (%)")]:
        text(ax, x, 6, title, align="center", bold=True)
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
        omitted = [t for t in exclusions if t["model"] == model]
        y = 33 + i * 62 + (extension if i > list(MODELS).index(OPUS) else 0)
        rule(ax, 0, WIDTH, y - 6)
        text(ax, 0, y, name, size=mpl.rcParams["axes.labelsize"], bold=True)
        coverage = (
            f"{len(group)} included, {len(omitted)} excluded"
            if omitted
            else f"{len(group)} tasks"
        )
        text(ax, 178, y, coverage, align="right", color=None)
        arms = (*AGENTS, *LABELS) if model == OPUS else AGENTS
        for j, agent in enumerate(arms):
            color = COLORS[agent] if agent in LABELS else draw.symbol(j)["color"]
            center = y + 12.5 + j * 16.6
            text(ax, 0, center, labels[agent], color=color, bold=(j == 2))
            ordered = sorted(group, key=lambda r: r[agent], reverse=True)
            for k, task in enumerate(ordered + omitted):
                col, row = divmod(k, 2)
                x, cy = 44 + col * 6.55, center - 3.1 + row * 6.2
                excluded = k >= len(ordered)
                flag = flags.get(identity(task)) if agent == "react" else None
                if flag == "suspected_refusal":
                    suspected_symbol(ax, x, cy, excluded)
                elif excluded:
                    excluded_symbol(ax, x, cy, task[agent + "_refusals"] > 0)
                else:
                    task_symbol(ax, x, cy, task[agent], color)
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
                    bold=k == 4,
                )
                if k:
                    text(
                        ax,
                        294 + 20.5 * k,
                        center,
                        f"{series[k, 1]:.1f}",
                        align="right",
                        bold=k == 4,
                    )
    rule(ax, 0, WIDTH, 400 + extension)
    excluded_symbol(ax, 45, 409 + extension, True)
    text(ax, 52, 409 + extension, "Refusal")
    suspected_symbol(ax, 156, 409 + extension, True)
    text(ax, 163, 409 + extension, "Suspected refusal")
    excluded_symbol(ax, 283, 409 + extension, False)
    text(ax, 290, 409 + extension, "Matched exclusion")
    return ax.figure


def performance(tasks):
    """Average over subsets of trials, then tasks within a model, then models."""
    rates = np.array([[pass_rates(n, k) for k in range(1, 6)] for n in range(6)])
    means = []
    for model in MODELS:
        wins = np.array([[r[a] for a in AGENTS] for r in tasks if r["model"] == model])
        if not wins.size or np.any((wins < 0) | (wins > 5)):
            raise ValueError(f"Check task counts for {model}")
        means.append(rates[wins].mean(axis=0))
    return np.array([*means, np.mean(means, axis=0)])


def add_scientist_passes(tasks, rows):
    """Join only the S4 display rows. The model means still use the three shared arms."""
    opus = {task_key(t): t for t in tasks if t["model"] == OPUS}
    if (
        len(opus) != 42
        or len(rows) != len(opus)
        or {task_key(r) for r in rows} != opus.keys()
    ):
        raise ValueError("Expected exactly the 42 matched Opus 4.7 tasks for S4")
    for row in rows:
        for agent in LABELS:
            wins = int(row[agent])
            if row["model"] != OPUS or not 0 <= wins <= 5:
                raise ValueError(f"Invalid S4 pass count for {agent}, {task_key(row)}")
            opus[task_key(row)][agent] = wins


@mpl.rc_context()
def build(data_dir, output_dir, paper_dir=None):
    tasks = read_csv(data_dir, "matched_tasks")
    exclusions = read_csv(data_dir, "refusal_exclusions")
    flags = read_csv(data_dir, "react_flags")
    for group, suffix in ((tasks, ""), (exclusions, "_refusals")):
        for row in group:
            for arm in AGENTS:
                row[arm + suffix] = int(row[arm + suffix])
    (circuit,) = flags
    if (
        circuit["environment"] != "resistor_network"
        or circuit["status"] != "suspected_refusal"
    ):
        raise ValueError("Check the ReAct refusal annotation against the caption.")
    curves = performance(tasks)
    sensitivity = performance(
        [t for t in tasks if t["environment"] != "spectra_elucidation"]
    )
    epi, native = (AGENTS.index(a) for a in ("epistemic", "native"))
    if curves[-1, epi, 4, 1] <= max(
        curves[-1, native, 4, 1], curves[-1, AGENTS.index("react"), 4, 1]
    ):
        raise ValueError(
            "Check the comparison of five-trial success in the S4 caption."
        )
    add_scientist_passes(tasks, read_csv(data_dir, "scientist_passes"))
    title = "Success across repeated trials by model and scaffold"
    publish(
        "reliability",
        reliability(curves, tasks, exclusions, flags),
        title,
        output_dir,
        paper_dir,
        counts={"CircuitEmptyReplies": int(circuit["empty_replies"])},
        percentages={
            "EpistemicPassAtFive": curves[-1, epi, 4, 0],
            "NativePassAtFive": curves[-1, native, 4, 0],
            "EpistemicPassAllFive": curves[-1, epi, 4, 1],
            "NativePassAllFive": curves[-1, native, 4, 1],
            "EpistemicPassAllWithoutSpectroscopy": sensitivity[-1, epi, 4, 1],
            "NativePassAllWithoutSpectroscopy": sensitivity[-1, native, 4, 1],
        },
    )
    subdir = "data/figures/epistemic-scaffold"
    if paper_dir is not None and data_dir.resolve() != (paper_dir / subdir).resolve():
        copy_to_paper(paper_dir, subdir, data_dir / "agent_scientist_passes.csv")


if __name__ == "__main__":
    run(build, __doc__)
