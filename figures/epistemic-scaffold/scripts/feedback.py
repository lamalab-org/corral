"""Rebuild the scaffold figure with python -B figures/epistemic-scaffold/scripts/feedback.py.

The project environment needs Matplotlib, fontTools, lama-aesthetics and CMU
Sans Serif (including bold), numpy, pyarrow, huggingface_hub, requests and orjson.
The first run needs access to the pinned Hugging Face releases and a GitHub CLI
login with read access to lamalab-org/corral. Once cached, the figure can be
rebuilt offline with HF_HUB_OFFLINE=1. The two Opus-only comparisons use
data/agent_scientist_passes.csv and data/agent_scientist_hypotheses.csv.
Pass --output-dir to save the SVG outside this directory.
"""

import argparse
from pathlib import Path

import draw
import numpy as np
import schematics
from metrics import measurements
from sources import AGENTS, ERRORS, HERE

# isort: split
import scientist_baselines as scientists
from category_panels import HEADING, INK
from figure_style import axes, letter, save_svg
from matplotlib import patheffects
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation

OUTPUT = HERE / "scaffold-and-trial-feedback.svg"


def evidence_panel(fig, panels, extra, titles):
    letter(fig, "d", 263.3, 145)
    rows = axes(fig, 265, draw.TOP, 250, draw.HEIGHT, "panel-d")
    rows.set(xlim=(0, 250), ylim=(draw.HEIGHT, 0))
    rows.set_axis_off()
    draw.model_bands(rows)
    for i, (name, y) in enumerate(zip(draw.MODEL_NAMES, draw.CENTRES, strict=True)):
        rows.text(
            55,
            y,
            name,
            ha="right",
            va="center",
            color=INK,
            size=7.1,
            **(HEADING if i == draw.MEAN_ROW else {}),
        )
    rows.axhline(draw.EDGES[draw.MEAN_ROW], color=draw.LINE, lw=0.55)
    rows.text(
        127,
        draw.HEIGHT + 18.55,
        "Mean share of hypotheses per trial (%)",
        ha="center",
        va="center",
        size=7.7,
    )
    for x, scope, label, cmp in (
        (331.5, "interpreted", "Test result interpreted", panels[0]),
        (419.5, "followup", "Led to a further test", panels[1]),
    ):
        ax = axes(fig, x, draw.TOP, 88, draw.HEIGHT, "panel-d-" + scope)
        ax.patch.set_visible(False)
        ax.set(
            xlim=(0, 100), xticks=range(0, 101, 25), ylim=(draw.HEIGHT, 0), yticks=[]
        )
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=2.2, labelsize=6.7)
        left = scope == "interpreted"
        end = ax.get_xticklabels()[-1 if left else 0]
        end.set_ha("right" if left else "left")
        end.set_transform(
            end.get_transform()
            + ScaledTranslation((-2 if left else 2) / 72, 0, fig.dpi_scale_trans)
        )
        ax.text(50, -5.7, label, va="center", ha="center", size=7.1, **HEADING)
        for tick in ax.get_xticks():
            if tick == (100 if left else 0):
                top, bottom = (
                    (0, draw.HEIGHT) if left else (draw.HEIGHT, draw.HEIGHT + 12)
                )
                ax.vlines(tick, top, bottom, color="#91abb5", lw=0.6, clip_on=False)
            else:
                ax.vlines(tick, 0, draw.HEIGHT, color=draw.GRID, lw=0.4)
        for i, (name, centre) in enumerate(
            zip(draw.MODEL_NAMES, draw.CENTRES, strict=True)
        ):
            agents = list(AGENTS) + (
                list(scientists.LABELS) if i == draw.OPUS_ROW else []
            )
            for j, arm in enumerate(agents):
                if j < 3:
                    rate, lo, hi = (s[i, j] for s in cmp.rates)
                    style = draw.symbol(j)
                    label_arm = draw.LABELS[arm]
                else:
                    rate, lo, hi = extra[scope][:, j - 3]
                    style = scientists.symbol(arm)
                    label_arm = scientists.LABELS[arm]
                y = centre + (j - (len(agents) - 1) / 2) * (
                    5.15 if i == draw.OPUS_ROW else 4.45
                )
                gid = f"panel-d-{scope}-{i}-{arm}"
                titles[gid] = (
                    f"{label}, {name}, {label_arm} {rate:.1f}%, 95% interval {lo:.1f} to {hi:.1f}%."
                )
                if j < 2:
                    delta, a, c = (draw.signed(v[i, j]) for v in cmp.gaps)
                    titles[gid] += (
                        f" Epistemic minus {label_arm} {delta} pp, paired 95% interval {a} to {c} pp."
                    )
                if i == draw.MEAN_ROW:
                    before = left and j < 2
                    ax.annotate(
                        f"{rate:.1f}",
                        (lo if before else hi, y),
                        xytext=(-3.2 if before else 3.2, (0.15, -1.15, 0)[j]),
                        textcoords="offset points",
                        ha="right" if before else "left",
                        va="center",
                        size=6.5,
                        color=style["color"],
                        bbox={
                            "boxstyle": "square,pad=.01",
                            "fc": "white",
                            "ec": "none",
                        },
                        **HEADING,
                    )
                bar = ax.errorbar(
                    rate,
                    y,
                    xerr=[[rate - lo], [hi - rate]],
                    **style,
                    elinewidth=0.85,
                    zorder=3,
                    clip_on=False,
                )
                bar.lines[0].set_gid(gid)


def validation_panel(fig, checks, titles):
    """Show the individual validation and submission checks, without pooling failures."""
    letter(fig, "e", 1.3, 306)
    labels = (
        "Missed a key\nvalidation step",
        "Submitted despite\na known violation",
        "Validated a\ndifferent answer",
    )
    ax = axes(fig, 31, 329, 220, 100, "panel-e")
    centers = np.arange(len(labels))
    ax.set(
        xlim=(-0.51, 2.51),
        ylim=(0, 35),
        yticks=range(0, 36, 5),
        ylabel="Trials flagged (%)",
    )
    ax.set_xticks(centers, labels)
    ax.tick_params(axis="x", length=0, pad=5, labelsize=7.1)
    ax.tick_params(axis="y", length=2.2)
    ax.grid(axis="y", color=draw.GRID, lw=0.4)
    ax.set_axisbelow(True)
    handles = []
    for j, arm in enumerate(AGENTS):
        color = draw.symbol(j)["color"]
        face = to_rgba(color, 0.78 if j < 2 else 0.95)
        handles.append(Patch(facecolor=face, label=draw.LABELS[arm]))
        for i, (name, cmp) in enumerate(zip(ERRORS, checks, strict=True)):
            x = i + (j - 1) * 0.251
            rate, lo, hi = (v[-1, j] for v in cmp.rates)
            gid = f"panel-e-{name}-{arm}"
            bar = ax.bar(x, rate, width=0.205, color=face, edgecolor="none", zorder=2)
            bar[0].set_gid(gid)
            interval = ax.errorbar(
                x,
                rate,
                yerr=[[rate - lo], [hi - rate]],
                fmt="none",
                color=INK,
                elinewidth=0.65,
                capsize=1.85,
                capthick=0.65,
                zorder=3,
            )
            # Keep the lower whisker legible inside the darker bars.
            for artist in (*interval.lines[1], *interval.lines[2]):
                artist.set_path_effects(
                    [patheffects.withStroke(linewidth=1.3, foreground="white")]
                )
            label = labels[i].replace("\n", " ")
            titles[gid] = (
                f"{label}, {draw.LABELS[arm]} {rate:.1f}%, "
                f"95% interval {lo:.1f} to {hi:.1f}%."
            )
            if j < 2:
                delta, a, b = (draw.signed(v[-1, j]) for v in cmp.gaps)
                titles[gid] += (
                    f" Epistemic minus {draw.LABELS[arm]} {delta} pp, paired 95% interval {a} to {b} pp."
                )
            ax.annotate(
                f"{rate:.1f}",
                (x, hi),
                xytext=(0, 2.1),
                textcoords="offset points",
                va="bottom",
                ha="center",
                size=6.9,
                color=color,
                bbox={"boxstyle": "square,pad=0.02", "fc": "white", "ec": "none"},
                **HEADING,
            )
    draw.key(fig, handles, 138, 311, handlelength=1.1, fontsize=7.25)


def preview():
    performance, panels, checks, depth, extra = measurements()
    fig = draw.canvas()
    titles = {}
    schematics.agent(fig)
    schematics.example(fig)
    draw.scaffold_key(fig)
    draw.performance_panel(fig, performance, extra, titles)
    evidence_panel(fig, panels, extra, titles)
    validation_panel(fig, checks, titles)
    draw.testing_depth(fig, depth)
    titles.update(draw.testing_titles(depth))
    return fig, titles


def save(fig, titles, output_dir=None):
    path = OUTPUT if output_dir is None else output_dir / OUTPUT.name
    path.parent.mkdir(exist_ok=True, parents=True)
    save_svg(
        fig,
        path,
        "Scaffold performance, hypothesis evaluation, submission checks and testing depth",
        "AI Scientist and Denario appear exclusively on the Claude Opus 4.7 row of c and d. "
        "Panel c shows Epistemic minus each baseline on 42 shared tasks with five trials each. "
        "Panel d counts each hypothesis once if a test result informed a later judgment and if the judgment also led to a further test with a result. "
        "The Opus 4.7 estimates use 38 shared tasks with hypotheses in every scaffold. "
        "Intervals are pointwise 95% task bootstrap intervals. The means and the six-model summaries in e and f exclude the two single-model baselines.",
        titles,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    save(*preview(), output_dir=args.output_dir)
