"""Draw supplementary Figure S5 (epistemic patterns and checks on matched tasks) from local CSV data.

python figures/epistemic-scaffold/scripts/draw_contrasts.py --paper-dir corral-paper
"""

import draw
import metrics
from agent_plots import NAVY, publish, read_csv, run, text
from sources import AGENTS, MODELS

# isort: split
import matplotlib as mpl
from figure_style import SUPPLEMENT_WIDTH as WIDTH
from figure_style import plot_area, rule, supplement_canvas
from matplotlib.lines import Line2D
from prevalence import GROUPS, label


def key(ax, left, top, arms=AGENTS):
    keys = [
        Line2D(
            [],
            [],
            **draw.symbol(i),
            ls="none",
            label=("" if len(arms) == 3 else "vs ") + draw.LABELS[arm],
        )
        for i, arm in enumerate(arms)
    ]
    ax.legend(
        handles=keys,
        loc="center",
        bbox_to_anchor=(left / WIDTH, 1 - top / ax.get_ylim()[0]),
        ncols=len(keys),
        columnspacing=1.5,
        handlelength=1,
        handletextpad=0.45,
        borderpad=0,
    )


def contrasts(stats):
    """Show absolute rates alongside paired differences with a shared zero line."""
    data = {r["indicator"]: r for r in stats if r["model"] == "mean"}
    ax = supplement_canvas(466)
    key(ax, 302, 18, AGENTS[:2])
    text(
        ax,
        302,
        5,
        "Epistemic difference (percentage points)",
        align="center",
        bold=True,
    )
    text(ax, 169, 5, "Traces (%)", align="center", bold=True)
    columns = [137, 166, 200]
    for j, arm in enumerate(AGENTS):
        text(
            ax,
            columns[j],
            19,
            draw.LABELS[arm],
            bold=True,
            align="center",
            color=draw.symbol(j)["color"],
        )

    # Keep the intervals in data coordinates. The left-hand numbers and
    # right-hand points share the same vertical positions in the layout.
    top, bottom = 41, 465
    axis = plot_area(ax, 222.2, top, 155.2, bottom - top)
    axis.set(xlim=(-20, 60), ylim=(bottom, top), xticks=range(-20, 61, 20), yticks=[])
    axis.xaxis.tick_top()
    axis.spines[["left", "bottom"]].set_visible(False)
    edge = mpl.rcParams["axes.edgecolor"]
    axis.grid(axis="x", color=edge, alpha=0.3)
    axis.axvline(0, color=edge, zorder=0)
    y = 34
    for title, measures in GROUPS.items():
        text(
            ax, 0, y, title, bold=True, size=mpl.rcParams["axes.labelsize"], color=NAVY
        )
        for field, heading in measures.items():
            y += 12.5
            text(ax, 0, y, label(heading))
            r = data[field]
            for j, arm in enumerate(AGENTS):
                text(
                    ax,
                    columns[j] + 7,
                    y,
                    f"{r[arm + '_pct']:.1f}",
                    align="right",
                    bold=(j == 2),
                )
                if j == 2:
                    continue
                center = y + (j - 0.5) * 4.5
                prefix = "vs_" + arm
                a, b = r[prefix + "_lower_95"], r[prefix + "_upper_95"]
                axis.plot([a, b], [center] * 2, color=draw.symbol(j)["color"])
                axis.plot(
                    r[prefix + "_pp"],
                    center,
                    ls="none",
                    **draw.symbol(j),
                    gid=f"{field}-{arm}",
                )
        if title != "Per-trace checks":
            rule(ax, 0, WIDTH, y + 8, alpha=0.35)
        y += 19
    return ax.figure


@mpl.rc_context()
def build(data_dir, output_dir, paper_dir=None):
    stats = read_csv(data_dir, "indicator_contrasts")
    for row in stats:
        for field in row.keys() - {"indicator", "model"}:
            row[field] = float(row[field])
    counts = read_csv(data_dir, "indicator_counts")
    sizes = {
        sum(
            int(r["traces"])
            for r in counts
            if r["sample"] == "matched" and r["agent"] == agent
        )
        for agent in AGENTS
    }
    if len(sizes) != 1:
        raise ValueError("The matched samples differ in size across scaffolds.")
    n = sizes.pop()
    multi = [
        r
        for r in stats
        if r["model"] != "mean"
        and r["indicator"] == "pattern_convergent_multi_test_evidence"
    ]
    if {r["model"] for r in multi} != set(MODELS) or any(
        r["epistemic_pct"] <= 2 * max(r["react_pct"], r["native_pct"]) for r in multi
    ):
        raise ValueError("Check the twofold comparison for each model in S5.")
    retained = {
        r["trace_id"]
        for r in read_csv(data_dir, "feedback_events")
        if r["retained_in_transcript"] == "True"
    }
    title = "Repeated testing of the same hypothesis is more frequent with the Epistemic scaffold"
    publish(
        "contrasts",
        contrasts(stats),
        title,
        output_dir,
        paper_dir,
        counts={
            "ComparedModels": len(multi),
            "MatchedTraces": n,
            "BootstrapSamples": metrics.BOOTSTRAP_SAMPLES,
            "RetainedCommentsTraces": len(retained),
        },
        percentages={"ConfidenceLevel": metrics.CONFIDENCE_LEVEL},
    )


if __name__ == "__main__":
    run(build, __doc__)
