"""Split the two main-figure falsification rates by model and agent.

Run from the Corral checkout:
    python figures/hypothesis-falsification/scripts/draw_by_agent.py --paper-dir corral-paper

The main rows use h_falsification, commit 8bc4ad33ee555483af1f4cdda21d59bfc39a57de.
The AI Scientist rows use the same panels with timestamped action records.
To refresh, run replay_ai_scientist.py, then pass the main figure's
--trials analysis/hypothesis_falsification/cross_environment/data/trials.csv.
"""

import argparse
import sys
from io import StringIO
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import pandas as pd

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[2]
        / "epistemic-annotation/five-panel-source-data"
    ),
)

# isort: split
from figure_style import SUPPLEMENT_WIDTH, rule, supplement_canvas
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from vector_pdf import save_pdf

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.export_paper_results import count, percent, publish_figure

HERE = Path(__file__).resolve().parents[1]
CONFIDENCE_LEVEL = 0.95
NAME = "falsification_by_agent"
DATA = HERE / "data" / f"{NAME}.csv"
AI_TRIALS = DATA.with_name("ai_scientist_trials.csv")
ENVIRONMENTS = {"WetLab": "Wet lab", "Spectra": "Spectroscopy"}
MODELS = {
    "claude-opus-4-5-20251101": "Claude Opus 4.5",
    "claude-opus-4-7": "Claude Opus 4.7",
    "claude-opus-5-5": "Claude Opus 5.5",
    "gpt-5-2025-08-07": "GPT-5",
    "gpt-5.6-sol": "GPT-5.6 Sol",
    "gpt-6.1-sol": "GPT-6.1 Sol",
    "kimi-k2-0905": "Kimi K2",
    "kimi-k2.5": "Kimi K2.5",
    "kimi-k3.1-pro": "Kimi K3.1 Pro",
}
AGENTS = {
    "react": "ReAct",
    "claude-code": "Claude Code",
    "codex": "Codex",
    "openhands": "OpenHands",
    "epistemic": "Epistemic",
    "denario": "Denario",
    "ai-scientist": "AI Scientist",
}
KEYS = ["environment", "model", "agent"]
INK, MUTED = "#192532", "#475e6d"
MEASURES = (
    ("Task failure", "failed_resolved", "resolved", "#166864", "o"),
    ("Contradiction", "conflict", "checked_failures", "#8b4266", "s"),
)


def aggregate(trials):
    """Apply the main analysis's conditioning rules to each eligible trial once."""
    main = pd.read_csv(trials)
    extra = pd.read_csv(AI_TRIALS)
    extra = extra[
        extra.environment.ne("WetLab") | extra.evidence.isin(["unique", "ambiguous"])
    ]
    data = pd.concat([main, extra]).set_index("execution_id", verify_integrity=True)
    data = data.loc[data.environment.isin(ENVIRONMENTS)].copy()
    if not data.passed.isin([0, 1]).all() or data[KEYS].isna().any().any():
        raise ValueError("Missing or invalid trial metadata")
    failed = data.passed.eq(0)
    data["failed_total"] = failed
    data["unparseable"] = failed & data.comparison.eq("unparseable")
    data["resolved"] = data.evidence.eq("unique")
    data["failed_resolved"] = failed & data.resolved
    data["checked_failures"] = failed & data.comparison.isin(["conflict", "compatible"])
    data["conflict"] = failed & data.comparison.eq("conflict")
    columns = [
        "failed_resolved",
        "resolved",
        "conflict",
        "checked_failures",
        "failed_total",
        "unparseable",
    ]
    return data.groupby(KEYS)[columns].sum()


def interval(k, n):
    """Submission-level 95% Wilson interval, as in the main figure."""
    z = NormalDist().inv_cdf((1 + CONFIDENCE_LEVEL) / 2)
    centre = (k + z**2 / 2) / (n + z**2)
    radius = z * sqrt(k * (1 - k / n) + z**2 / 4) / (n + z**2)
    return max(0, centre - radius), min(1, centre + radius)


def draw(table):
    pairs = set(table.index.droplevel("environment"))
    groups = {
        model: [agent for agent in AGENTS if (model, agent) in pairs]
        for model in MODELS
    }
    expected = {
        (env, model, agent)
        for env in ENVIRONMENTS
        for model, agents in groups.items()
        for agent in agents
    }
    if expected != set(table.index) or not all(groups.values()):
        raise ValueError("Check model and agent coverage for both environments.")

    top, step, gap = 38, 13, 4
    bottom = top + len(pairs) * step + (len(groups) - 1) * gap
    ax = supplement_canvas(bottom + 18)

    def label(x, y, value, *, align="left", color=INK, bold=False, size=None):
        ax.text(
            x,
            y,
            value,
            ha=align,
            va="center",
            color=color,
            size=size,
            **({"weight": "bold", "stretch": "expanded"} if bold else {}),
        )

    label(1, 25, "Model", bold=True)
    label(61, 25, "Agent", bold=True)
    width = 39
    columns = []
    for j, (env, title) in enumerate(ENVIRONMENTS.items()):
        start = 107 + 143 * j
        label(start + 65, 6, title, bold=True, align="center", size="large")
        rule(ax, start - 3, start + 134, 14)
        for m, (heading, num, den, color, marker) in enumerate(MEASURES):
            left = start + m * 70
            columns.append((left, env, num, den, color, marker))
            label(left + 30, 25, heading, align="center", color=color, bold=True)
            for tick in (0, 0.5, 1):
                x = left + width * tick
                ax.plot([x, x], [top, bottom], color="#d5e0e5", lw=0.5, zorder=1)
                label(
                    x,
                    bottom + 8,
                    f"{tick:.0%}",
                    align="center",
                    color=MUTED,
                    size="small",
                )

    rule(ax, 0, SUPPLEMENT_WIDTH, top - 4)
    y = top
    for i, (model, agents) in enumerate(groups.items()):
        height = len(agents) * step
        background = "#eaf0f3" if i % 2 == 0 else "white"
        if i % 2 == 0:
            ax.add_patch(
                Rectangle(
                    (0, y), SUPPLEMENT_WIDTH, height, fc=background, ec="none", zorder=0
                )
            )
        label(1, y + height / 2, MODELS[model], bold=True)
        for agent in agents:
            mid = y + step / 2
            label(61, mid, AGENTS[agent])
            for left, env, num, den, color, marker in columns:
                row = table.loc[env, model, agent]
                k, n = int(row[num]), int(row[den])
                if not 0 <= k <= n:
                    raise ValueError(f"Invalid count for {env}, {model}, {agent}")
                if not n:
                    reason = "No eligible trials"
                    if den == "checked_failures":
                        if row.failed_total == 0:
                            reason = "No assessable errors"
                        elif row.unparseable == row.failed_total:
                            reason = "Unparseable"
                        else:
                            reason = "Not assessable"
                    ax.add_patch(
                        Rectangle(
                            (left - 2, y), 66, step, fc=background, ec="none", zorder=2
                        )
                    )
                    label(
                        left + 31,
                        mid,
                        reason,
                        align="center",
                        color=MUTED,
                        size="small",
                    )
                    continue
                label(left + 63, mid, f"{k}/{n}", align="right")
                lo, hi = interval(k, n)
                ax.plot(
                    [left + lo * width, left + hi * width],
                    [mid, mid],
                    color=color,
                    solid_capstyle="butt",
                )
                ax.plot(
                    left + k / n * width,
                    mid,
                    marker=marker,
                    ms=4.5,
                    mew=1,
                    color=color,
                    mfc="white" if marker == "o" else color,
                )
            y += step
        y += gap
    rule(ax, 0, SUPPLEMENT_WIDTH, bottom)
    return ax.figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trials",
        type=Path,
        help="Recompute counts from the main figure's trial table.",
    )
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--paper-dir", type=Path)
    args = parser.parse_args()
    table = (
        aggregate(args.trials)
        if args.trials
        else pd.read_csv(DATA).set_index(KEYS, verify_integrity=True)
    )
    fig = draw(table)
    if args.trials:
        DATA.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(DATA)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / NAME
    svg, pdf = stem.with_suffix(".svg"), stem.with_suffix(".pdf")
    buf = StringIO()
    fig.savefig(buf, format="svg", metadata={"Date": None})
    svg.write_text(
        "".join(line.rstrip() + "\n" for line in buf.getvalue().splitlines())
    )
    save_pdf(fig, pdf, {"Creator": "Corral Mini · Matplotlib"})
    plt.close(fig)
    if args.paper_dir:
        namespace = "falsification"
        agents = (
            table.xs("claude-opus-5-5", level="model")
            .index.get_level_values("agent")
            .unique()
        )
        entries = [
            percent(namespace, "FalsificationConfidenceLevel", CONFIDENCE_LEVEL, 0),
            count(namespace, "FalsificationOpusScaffolds", len(agents)),
        ]
        publish_figure(args.paper_dir, namespace, __file__, entries, pdf, svg)


if __name__ == "__main__":
    main()
