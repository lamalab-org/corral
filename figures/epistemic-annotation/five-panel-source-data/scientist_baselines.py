"""AI Scientist and Denario indicators on the 54 shared Mini tasks.

Load every arm from the same released Mini trials.
"""

from collections import defaultdict

from aggregate import MATCHED_TASKS, MODELS, release
from matplotlib.lines import Line2D

OPUS = "claude-opus-4-7"
LABELS = {"ai-scientist": "AI Scientist", "denario": "Denario"}
COLORS = {"ai-scientist": "#d2a323", "denario": "#6b4ba1"}


def symbol(agent):
    """Figures 2, 3 and 5 distinguish the Opus-only scaffolds by shape and colour."""
    marker, size = {"ai-scientist": ("D", 4.05), "denario": ("P", 5.2)}[agent]
    return {
        "color": COLORS[agent],
        "marker": marker,
        "markerfacecolor": COLORS[agent],
        "markeredgewidth": 0 if agent == "ai-scientist" else 0.4,
        "markeredgecolor": "none" if agent == "ai-scientist" else "white",
        "markersize": size,
    }


def handles():
    return [
        Line2D([], [], **symbol(agent), ls="none", label=name)
        for agent, name in LABELS.items()
    ]


def slot(row):
    return row["environment"], str(row["level"]), row["task_id"], int(row["trial"])


def matched_mini():
    """Match the main annotation figure and S2 by task and replicate."""
    groups = defaultdict(list)
    for row in release.mini_trials():
        groups[row["model"], row["agent"]].append(row)

    expected = {(m, a) for _, _, m, native in MODELS for a in ("react", native)}
    expected.update((OPUS, a) for a in LABELS)
    tasks = {slot(r)[:3] for r in groups[OPUS, "react"]}
    if groups.keys() != expected or len(tasks) != MATCHED_TASKS:
        raise ValueError(
            f"Check scaffold coverage and the {MATCHED_TASKS} shared Mini tasks"
        )
    slots = {(*t, trial) for t in tasks for trial in range(5)}
    for arm, runs in groups.items():
        if len(runs) != len(slots) or {slot(r) for r in runs} != slots:
            raise ValueError(f"Missing, duplicate or unmatched trials for {arm}")
    if len({r["trace_id"] for runs in groups.values() for r in runs}) != len(
        groups
    ) * len(slots):
        raise ValueError("Duplicate Mini trace IDs")
    return groups
