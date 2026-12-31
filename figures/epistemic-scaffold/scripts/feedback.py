"""Rebuild the scaffold figure with python -B figures/epistemic-scaffold/scripts/feedback.py.

The project environment needs Matplotlib, fontTools, lama-aesthetics and CMU
Sans Serif (including bold), numpy, pyarrow, huggingface_hub, requests and orjson.
See figures/README.md for the pinned Hugging Face releases and replay inputs.
Use --pdf to also save a PDF of all seven panels and --output-dir to select the destination.

Panel c computes Pass⁵ as (successes / 5) ** 5 for each task and scaffold.
It averages 100 times the paired difference (Epistemic minus baseline) over
the matched tasks for each model. For Opus 5.5 only, a recorded refusal in
any of the three scaffolds removes that task from both comparisons.
The excluded tasks and their refusal counts are in data/agent_refusal_exclusions.csv.
Each bootstrap draw samples tasks with replacement
within each environment and level, preserving stratum sizes and sharing
draws across scaffolds and models with the same eligible tasks. The mean
row weights models equally within each draw. Error bars extend one sample
standard deviation of the 50,000 replicate means on either side of the
observed mean.

Panel d shows the variance shares on a square-root color scale. Panel e
compares hypothesis interpretation and follow-up testing. Panels e and f
use pointwise 95% task bootstrap intervals. Panel g is drawn directly from
the released replay records matched to the Mini v2 trial reports. Its error
rates exclude unanswered trials. No standalone panel artwork is required.
"""

import argparse
import csv
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import draw
import numpy as np
import schematics
import sources as s
from metrics import CATEGORIES, PERFORMANCE_SAMPLES, measurements, panel_c_excluded_rows
from sources import AGENTS, HERE

# isort: split
import scientist_baselines as scientists
from category_panels import HEADING, INK, TITLES, label
from environment_names import ENVIRONMENTS
from figure_style import REACT, W, axes, letter, save_svg
from matplotlib.colorbar import Colorbar
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Rectangle

OUTPUT = HERE / "scaffold-and-trial-feedback.svg"
SHADES = LinearSegmentedColormap.from_list(
    "variance", ["#f0f5f6", "#b8d7d9", "#75adb3", "#3e808c", "#124a58"]
)
VARIANCE_NORM = PowerNorm(gamma=0.5, vmin=0, vmax=20)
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
    letter(fig, "d", 263.3, draw.TOP - 14)
    ax = axes(fig, 265, draw.TOP - 23, 250, 162, "panel-d")
    ax.set(xlim=(0, 250), ylim=(162, 0))
    ax.set_axis_off()
    edges = np.array([74, 103, 136, 172, 221, 250])
    label(ax, 2, 150, "Share of total variance", size=6.85)
    centres = (edges[:-1] + edges[1:]) / 2
    for x, name in zip(centres, FACTORS.values(), strict=True):
        label(ax, x, 13, name, size=7, ha="center", linespacing=1)

    step = draw.HEIGHT / len(CATEGORIES)
    for i, category in enumerate(CATEGORIES):
        y = 23 + step * (i + 0.5)
        if i % 2 == 0:
            ax.axhspan(y - step / 2, y + step / 2, fc=draw.BAND, ec="none", zorder=0)
        name = ROW_LABELS[category]
        label(ax, 2, y, name, size=7.05, **HEADING)
        for j, (factor, heading) in enumerate(FACTORS.items()):
            value = summary.variance[factor][i]
            gid = f"panel-d-{category.lower()}-{factor}"
            # Use the annotation heatmap's square-root scale to resolve small shares.
            shade = VARIANCE_NORM(value)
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


def variance_key(fig):
    """Match the square-root mapping used for the heatmap, including the tick positions."""
    ax = axes(fig, 339, draw.TOP + 121, 176, 4.5, "panel-d-scale")
    ticks = [0, 1, 5, 10, 15, 20]
    scale = Colorbar(
        ax, cmap=SHADES, norm=VARIANCE_NORM, orientation="horizontal", ticks=ticks
    )
    scale.outline.set_visible(False)
    # Overlap adjacent vector patches to avoid hairline seams in PDF viewers.
    scale.solids.set_rasterized(False)
    scale.solids.set_edgecolor("face")
    ax.set_xticklabels([f"{t}%" for t in ticks])
    ax.get_xticklabels()[-1].set_ha("right")
    ax.tick_params(
        direction="out",
        length=1.8,
        width=0.45,
        pad=1.8,
        labelsize=6.5,
        colors=draw.MUTED,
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
        ax.set_xlabel(f"{measure} (%)", fontsize=7.1)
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


def submission_counts():
    """Apply the same conditioning as Fig. 4 within each of the six matched models."""
    groups = defaultdict(list)
    for r in s.release.evidence():
        if r["model"] in s.MODELS and s.arm(r) in AGENTS:
            groups[r["environment"], r["model"], s.arm(r)].append(r)
    if len(groups) != 36 or any(len(rows) != 30 for rows in groups.values()):
        raise ValueError("Incomplete panel g replay")
    result = []
    for (env, model, arm), rows in sorted(groups.items()):
        identified = [r for r in rows if r["evidence"] == "unique"]
        submitted = [r for r in identified if r["eligible"]]
        wrong = sum(not r["success"] for r in submitted)
        result.append(
            {
                "environment": env,
                "model": model,
                "scaffold": arm,
                "trials": len(rows),
                "passed": sum(r["success"] for r in rows),
                "identified": len(identified),
                "submitted_identified": len(submitted),
                "incorrect_identified": wrong,
                "correct_identified": len(submitted) - wrong,
                "no_submission_identified": len(identified) - len(submitted),
            }
        )
    return result


def submission_panel(fig, top, titles):
    """Panel g pools submissions for which the replay identified one candidate."""
    wrong, submitted = Counter(), Counter()
    for row in submission_counts():
        key = row["environment"], row["scaffold"]
        wrong[key] += row["incorrect_identified"]
        submitted[key] += row["submitted_identified"]

    letter(fig, "g", 1.3, top)
    labels = axes(fig, 0, top, W, 41, "panel-g")
    labels.set(xlim=(0, W), ylim=(41, 0))
    labels.set_axis_off()
    z = NormalDist().inv_cdf(0.975)
    for x, env in ((66, "wetlab"), (324, "spectra_elucidation")):
        heading = ENVIRONMENTS[env]
        ax = axes(fig, x, top + 1, 122, 30, "panel-g-" + env)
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
            label(labels, x - 56, 6 + 10 * i, name, size=7)
            label(
                labels,
                x + 162,
                6 + 10 * i,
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


def preview(data=None, *, include_g=True):
    performance, panels, _, depth, extra, categories = (
        measurements() if data is None else data
    )
    fig = draw.canvas()
    if include_g:
        # Reserve space before placing a-f, whose positions are measured from the top.
        top_g = fig.get_figheight() * 72 + 4
        fig.set_figheight((top_g + 41) / 72)
    titles = {}
    schematics.agent(fig)
    schematics.example(fig)
    draw.scaffold_key(fig)
    draw.performance_panel(fig, performance, extra, titles)
    category_panel(fig, categories, titles)
    variance_key(fig)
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
        "In panel c, a recorded refusal in any scaffold excludes that task for Opus 5.5 "
        "across all three scaffolds. The other models use all 54 tasks. "
        "Panels d through f use all available annotations. The 16 attempts stopped before the first "
        "assistant message have no graph. "
        "The first six categories average the indicators in each trial. A trial receives a "
        "cheating flag for considering or attempting to cheat, exposure to answers or an "
        "evaluation shortcut. A flag alone does not establish intent. "
        "The heatmap shows the shares of total trial variance associated with the model, "
        "scaffold, their interaction, environment and task within environment. "
        "Interactions with tasks and variation across repeats are included in the total but omitted from the heatmap. "
        "Each variance share is the incremental explained variance in the displayed order. "
        "The color scale spans 0 to 20% of total variance with a square-root transformation. "
        "Panel e shows the share of hypotheses whose test results informed a judgment "
        "and the share for which that judgment led to a further test with a result. "
        "Each line connects one scaffold's estimates across the six models. "
        "Trial fractions require at least one hypothesis and are averaged within task and scaffold. "
        "Panel f shows testing depth. Panels e and f use pointwise 95% task bootstrap intervals. "
        "The means and the summaries in d and f exclude the two single-model baselines. "
        "Panel g shows the fraction of incorrect submissions when observations singled out "
        f"the correct candidate in {ENVIRONMENTS['wetlab']} (left) and {ENVIRONMENTS['spectra_elucidation']} (right). Trials without "
        "an answer are excluded. Whiskers show 95% Wilson intervals.",
        titles,
    )


def render(output_dir, *, data=None, pdf=True):
    """Draw the same complete seven-panel figure in Corral and the paper checkout."""
    fig, titles = preview(data, include_g=True)
    save(fig, titles, output_dir=output_dir)
    if pdf:
        from vector_pdf import save_pdf

        save_pdf(
            fig,
            output_dir / OUTPUT.with_suffix(".pdf").name,
            {"Title": "Epistemic feedback and hypothesis testing"},
        )


def write_panel_c_exclusions(data_dir):
    """Record the exact tasks omitted from both Opus 5.5 comparisons, including bootstrap draws."""
    fields = [
        "environment",
        "level",
        "model",
        "task_id",
        *(a + "_refusals" for a in AGENTS),
    ]
    with (data_dir / "agent_refusal_exclusions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(panel_c_excluded_rows())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument(
        "--pdf", action="store_true", help="Also write a complete vector PDF."
    )
    args = parser.parse_args()
    rows = submission_counts()
    data_dir = args.output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / "feedback_evidence.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    render(args.output_dir, pdf=args.pdf)
    write_panel_c_exclusions(data_dir)
