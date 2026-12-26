"""Rebuild the scaffold figure with python -B figures/epistemic-scaffold/scripts/feedback.py.

The project environment needs Matplotlib, fontTools, lama-aesthetics and CMU
Sans Serif (including bold), numpy, pyarrow, huggingface_hub, requests and orjson.
The first run needs access to the pinned Hugging Face releases and a GitHub CLI
login with read access to lamalab-org/corral. Once cached, the figure can be
rebuilt offline with HF_HUB_OFFLINE=1. The two Opus-only comparisons use
data/agent_scientist_passes.csv and data/agent_scientist_hypotheses.csv.
Panel g uses the matched replay counts in data/feedback_evidence.csv, including
the Claude spectroscopy reruns. It does not depend on the trace annotations.
Pass --output-dir to save the SVG outside this directory.

Panel c computes Pass⁵ as (successes / 5) ** 5 for each task and scaffold.
It averages 100 times the paired difference (Epistemic minus baseline) over
retained tasks. For Opus 5.5 a refusal in any scaffold excludes that task
from both comparisons. Each bootstrap draw samples tasks with replacement
within each environment and level, preserving stratum sizes and sharing
draws across scaffolds and models with the same eligible tasks. The mean
row weights models equally within each draw. Error bars extend one sample
standard deviation of the 50,000 replicate means on either side of the
observed mean.
"""

import argparse
import csv
from collections import Counter
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import draw
import numpy as np
import schematics
from metrics import CATEGORIES, PERFORMANCE_SAMPLES, measurements
from sources import AGENTS, HERE

# isort: split
import scientist_baselines as scientists
from category_panels import HEADING, INK, TITLES, label
from figure_style import REACT, W, axes, letter, save_svg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

OUTPUT = HERE / "scaffold-and-trial-feedback.svg"
SHADES = LinearSegmentedColormap.from_list(
    "variance", ["#f0f5f6", "#b8d7d9", "#75adb3", "#3e808c", "#124a58"]
)
FACTORS = {
    "model": "Model",
    "scaffold": "Scaffold",
    "interaction": "Model \N{MULTIPLICATION SIGN}\nscaffold",
    "environment": "Environment",
    "task": "Task",
}
ROW_LABELS = {**TITLES, "Cheating": "Cheating (any flag)"}


def category_panel(fig, summary, titles):
    """Show five shares of total trial variance on a common scale."""
    letter(fig, "d", 263.3, draw.TOP - 10)
    ax = axes(fig, 265, draw.TOP - 23, 250, 162, "panel-d")
    ax.set(xlim=(0, 250), ylim=(162, 0))
    ax.set_axis_off()
    edges = np.array([74, 103, 136, 172, 221, 250])
    label(
        ax,
        (edges[0] + edges[-1]) / 2,
        5,
        "Share of total variance (%)",
        ha="center",
        size=7.15,
        **HEADING,
    )
    ax.hlines(11, edges[0], edges[-1], lw=0.55, color=draw.LINE)
    centres = (edges[:-1] + edges[1:]) / 2
    for x, name in zip(centres, FACTORS.values(), strict=True):
        label(ax, x, 20, name, size=7, ha="center", linespacing=1)

    step = 110 / len(CATEGORIES)
    for i, category in enumerate(CATEGORIES):
        y = 29 + step * (i + 0.5)
        if i % 2 == 0:
            ax.axhspan(y - step / 2, y + step / 2, fc=draw.BAND, ec="none", zorder=0)
        name = ROW_LABELS[category]
        label(ax, 2, y, name, size=7.05, **HEADING)
        for j, (factor, heading) in enumerate(FACTORS.items()):
            value = summary.variance[factor][i]
            gid = f"panel-d-{category.lower()}-{factor}"
            # Use the annotation heatmap's square-root scale to resolve small shares.
            shade = np.sqrt(value / 20)
            ax.add_patch(
                Rectangle(
                    (edges[j], y - step / 2),
                    edges[j + 1] - edges[j],
                    step,
                    fc=SHADES(shade),
                    ec="white",
                    lw=1.2,
                    gid=gid,
                )
            )
            label(
                ax,
                centres[j],
                y,
                f"{value:.1f}",
                ha="center",
                size=7.15,
                color="white" if shade > 0.69 else INK,
            )
            source = " ".join(heading.splitlines()).lower()
            if factor == "task":
                source = "task within environment"
            titles[gid] = (
                f"{name}, {source} accounts for {value:.2f}% of total variance."
            )


def evidence_panel(fig, panels, extra, titles):
    letter(fig, "e", 1.3, draw.LOWER_TOP - 21)
    draw.scaffold_key(fig, evidence=True)
    rows = axes(fig, 3, draw.LOWER_TOP, 250, 110, "panel-e")
    rows.set(xlim=(0, 250), ylim=(draw.HEIGHT, 0))
    rows.set_axis_off()
    rows.set_zorder(2)  # Keep the model names above the first plot's row bands.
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
    rows.text(
        127,
        draw.HEIGHT + 19.55,
        "Mean share of hypotheses per trial (%)",
        ha="center",
        va="center",
        size=7.7,
    )
    width = 81
    for x, scope, measure, cmp in (
        (65, "interpreted", "Test result interpreted", panels[0]),
        (169, "followup", "Led to a further test", panels[1]),
    ):
        ax = axes(fig, x, draw.LOWER_TOP, width, 110, "panel-e-" + scope)
        ax.patch.set_visible(False)
        ax.set(
            xlim=(0, 100), xticks=range(0, 101, 25), ylim=(draw.HEIGHT, 0), yticks=[]
        )
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=2.2, labelsize=6.7)
        ax.text(50, -5.7, measure, va="center", ha="center", size=7.1, **HEADING)
        # Stop the bands and mean rule at each plot, leaving the gutter blank.
        xmin = (3 - x) / width if scope == "interpreted" else -3 / width
        xmax = 1 + 3 / width
        draw.model_bands(ax, xmin, xmax)
        ax.axhline(
            draw.EDGES[draw.MEAN_ROW],
            xmin=xmin,
            xmax=xmax,
            color=draw.LINE,
            lw=0.55,
            clip_on=False,
        )
        ax.vlines(ax.get_xticks()[1:-1], 0, draw.HEIGHT, color=draw.GRID, lw=0.4)
        # Keep each model on one horizontal level unless baseline intervals overlap.
        _, low, high = cmp.rates
        overlap = (low[:, 0] <= high[:, 1]) & (low[:, 1] <= high[:, 0])
        ys = np.repeat(
            draw.CENTRES[:, None], len(AGENTS) + len(scientists.LABELS), axis=1
        )
        ys[overlap, :2] += [2.5, -2.5]
        ys[draw.OPUS_ROW, 3:] += [-8, 8]
        # The mean is a summary, and the two Opus-only baselines are single points.
        for j, arm in enumerate(AGENTS):
            ax.plot(
                cmp.rates[0][: draw.MEAN_ROW, j],
                ys[: draw.MEAN_ROW, j],
                color=draw.symbol(j)["color"],
                lw=1 if arm == "epistemic" else 0.85,
                ls=draw.scaffold_line(arm),
                alpha=0.9 if arm == "epistemic" else 0.75,
                zorder=2,
                gid=f"panel-e-{scope}-{arm}-connector",
            )
        for i, name in enumerate(draw.MODEL_NAMES):
            agents = list(AGENTS)
            if i == draw.OPUS_ROW:
                agents.extend(scientists.LABELS)
            for j, arm in enumerate(agents):
                if j < 3:
                    rate, lo, hi = (s[i, j] for s in cmp.rates)
                    style = draw.symbol(j)
                    label_arm = draw.LABELS[arm]
                else:
                    rate, lo, hi = extra[scope][:, j - 3]
                    style = scientists.symbol(arm)
                    label_arm = scientists.LABELS[arm]
                gid = f"panel-e-{scope}-{i}-{arm}"
                titles[gid] = (
                    f"{measure}, {name}, {label_arm} {rate:.1f}%, 95% interval {lo:.1f} to {hi:.1f}%."
                )
                if j < 2:
                    delta, a, c = (draw.signed(v[i, j]) for v in cmp.gaps)
                    titles[gid] += (
                        f" Epistemic minus {label_arm} {delta} pp, paired 95% interval {a} to {c} pp."
                    )
                bar = ax.errorbar(
                    rate,
                    ys[i, j],
                    xerr=[[rate - lo], [hi - rate]],
                    **style,
                    elinewidth=0.85,
                    zorder=4 if arm == "epistemic" else 3,
                    clip_on=False,
                )
                bar.lines[0].set_gid(gid)


def submission_panel(fig, top, titles):
    """Panel g pools submissions for which the replay identified one candidate."""
    wrong, submitted = Counter(), Counter()
    with (HERE / "data/feedback_evidence.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["environment"], row["scaffold"]
            n = int(row["incorrect_identified"])
            total = int(row["submitted_identified"])
            if not 0 <= n <= total or total + int(
                row["no_submission_identified"]
            ) != int(row["identified"]):
                raise ValueError(
                    f"Inconsistent replay counts for {key}, {row['model']}"
                )
            wrong[key] += n
            submitted[key] += total

    letter(fig, "g", 1.3, top)
    labels = axes(fig, 0, top, W, 51, "panel-g")
    labels.set(xlim=(0, W), ylim=(51, 0))
    labels.set_axis_off()
    z = NormalDist().inv_cdf(0.975)
    for x, env, heading in (
        (66, "wetlab", "Qualitative analysis"),
        (324, "spectra_elucidation", "Spectroscopy"),
    ):
        label(labels, x + 61, 5, heading, ha="center", size=7, **HEADING)
        ax = axes(fig, x, top + 11, 122, 30, "panel-g-" + env)
        ax.set(xlim=(0, 100), ylim=(2.5, -0.5), yticks=[])
        ticks = range(0, 101, 25)
        ax.set_xticks(ticks, [f"{i}%" for i in ticks])
        ax.tick_params(length=0, pad=2, colors=draw.MUTED, labelsize=6.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=draw.GRID, lw=0.5)
        ax.spines[:].set_visible(False)
        for i, arm in enumerate(AGENTS):
            n, total = wrong[env, arm], submitted[env, arm]
            if not total:
                raise ValueError(f"No eligible submissions for {env}, {arm}")
            rate = 100 * n / total
            # Wilson interval on the pooled number of submissions, as in Fig. 4c,d.
            centre = 100 * (n + z**2 / 2) / (total + z**2)
            radius = 100 * z * sqrt(n * (1 - n / total) + z**2 / 4) / (total + z**2)
            lo, hi = max(0, centre - radius), min(100, centre + radius)
            name = "Native coding" if arm == "native" else draw.LABELS[arm]
            label(labels, x - 56, 16 + 10 * i, name, size=7)
            label(
                labels,
                x + 162,
                16 + 10 * i,
                f"{rate:.1f}% ({n}/{total})",
                ha="center",
                size=7,
            )
            bar = ax.errorbar(
                rate,
                i,
                xerr=[[rate - lo], [hi - rate]],
                fmt="o",
                color=REACT,
                mfc="white",
                ms=3.8,
                mew=0.8,
                elinewidth=0.7,
                capsize=1.6,
                clip_on=False,
            )
            gid = f"panel-g-{env}-{arm}"
            bar.lines[0].set_gid(gid)
            titles[gid] = (
                f"{heading}, {name}. {n} of {total} submissions were incorrect "
                f"({rate:.1f}%, 95% Wilson interval {lo:.1f} to {hi:.1f}%)."
            )


def preview(data=None, *, include_g=False):
    performance, panels, _, depth, extra, categories = (
        measurements() if data is None else data
    )
    fig = draw.canvas()
    if include_g:
        # Reserve space before placing a-f, whose positions are measured from the top.
        top_g = fig.get_figheight() * 72 + 10
        fig.set_figheight((top_g + 51) / 72)
    titles = {}
    schematics.agent(fig)
    schematics.example(fig)
    draw.scaffold_key(fig)
    draw.performance_panel(fig, performance, extra, titles)
    category_panel(fig, categories, titles)
    evidence_panel(fig, panels, extra, titles)
    draw.testing_depth(fig, depth)
    titles.update(draw.testing_titles(depth))
    if include_g:
        submission_panel(fig, top_g, titles)
    return fig, titles


def save(fig, titles, output_dir=None):
    path = OUTPUT if output_dir is None else output_dir / OUTPUT.name
    path.parent.mkdir(exist_ok=True, parents=True)
    save_svg(
        fig,
        path,
        "Scaffold performance, variance in reasoning errors, hypothesis evaluation and testing depth",
        "AI Scientist and Denario appear exclusively on the Claude Opus 4.7 row of c and e. "
        "In panel c, points indicate mean paired differences in Pass⁵ between the epistemic "
        "agent and each baseline. Error bars denote ±1 standard error estimated from "
        f"{PERFORMANCE_SAMPLES:,} paired bootstrap resamples of tasks, stratified by environment "
        "and difficulty level. The overall mean weights each model equally. "
        "Panel c includes the Claude spectroscopy reruns and uses 42 tasks with five trials "
        "each, reduced to 21 for Opus 5.5 after excluding tasks with a refusal under any scaffold. "
        "Panels d through f use the previously reviewed traces. "
        "Panel d uses 22 shared tasks for all six models and three scaffolds. "
        "The first six categories average the indicators in each trial. A trial receives a "
        "cheating flag for considering or attempting to cheat, exposure to answers or an "
        "evaluation shortcut. A flag alone does not establish intent. "
        "The heatmap shows the shares of total trial variance associated with the model, "
        "scaffold, their interaction, environment and task within environment. "
        "Interactions with tasks and variation across repeats are included in the total but omitted from the heatmap. "
        "The model share exceeds the scaffold share in all six reasoning categories. "
        "The model by scaffold interaction exceeds the scaffold share in all seven rows. "
        "A spectroscopy tool error disclosed the target structure in some Claude Epistemic trials, contributing to the cheating flags. "
        "Panel e shows the share of hypotheses whose test results informed a judgment "
        "and the share for which that judgment led to a further test with a result. "
        "Each line connects one scaffold's estimates across the six models. "
        "Epistemic has the highest estimate on both measures for each model. "
        "Opus 4.7 estimates in e use 38 shared tasks with hypotheses in every scaffold. "
        "Panel f shows testing depth. Panels e and f use pointwise 95% task bootstrap intervals. "
        "The means and the summaries in d and f exclude the two single-model baselines. "
        "Panel g shows the fraction of incorrect submissions when observations singled out "
        "the correct candidate in qualitative analysis and spectroscopy. Trials without "
        "an answer are excluded. Whiskers show 95% Wilson intervals.",
        titles,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    # The manuscript exporter calls preview separately and appends g in LaTeX.
    save(*preview(include_g=True), output_dir=args.output_dir)
