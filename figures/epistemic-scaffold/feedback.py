"""Rebuild the scaffold figure with python -B figures/epistemic-scaffold/feedback.py.

The project environment needs Matplotlib, fontTools, lama-aesthetics and CMU
Sans Serif (including bold), numpy, pyarrow, huggingface_hub, requests and orjson.
The first run needs access to the pinned Hugging Face releases and a GitHub CLI
login with read access to lamalab-org/corral. Once cached, the figure can be
rebuilt offline with HF_HUB_OFFLINE=1.
"""

from io import StringIO
from xml.sax.saxutils import escape

import draw
import numpy as np
import schematics
from metrics import measurements
from sources import AGENTS, ERRORS, HERE, MODELS

# isort: split
from category_panels import HEADING, INK
from figure_style import axes, letter
from matplotlib import patheffects
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation

OUTPUT = HERE / "scaffold-and-trial-feedback.svg"


def evidence_panel(fig, panels, titles):
    """Align the same six models as panel c and use identical scales in both views."""
    letter(fig, "d", 263.3, 139)
    handles = [
        Line2D([], [], **draw.symbol(j), ls="none", label=draw.LABELS[arm])
        for j, arm in enumerate(AGENTS)
    ]
    draw.key(fig, handles, 393, 141, handlelength=1, fontsize=7.1)
    # This backdrop covers both plots and their common row labels.
    rows = axes(fig, 265, 155, 250, 116, "panel-d")
    rows.set(xlim=(0, 250), ylim=(6.5, -0.5))
    rows.set_axis_off()
    for i, name in enumerate([*MODELS.values(), "Mean"]):
        if i < len(MODELS) and i % 2 == 0:
            rows.axhspan(
                i - 0.5,
                i + 0.5,
                facecolor="#ebf1f4",
                linewidth=0,
                gid=f"panel-d-band-{i}",
            )
        rows.text(
            55,
            i,
            name,
            ha="right",
            va="center",
            color=INK,
            size=7.1,
            **(HEADING if name == "Mean" else {}),
        )
    rows.axhline(5.5, color="#b7cbd0", lw=0.55)
    rows.text(
        127,
        7.62,
        "Mean share of hypotheses per trial (%)",
        ha="center",
        va="center",
        size=7.7,
    )

    divider, width = 419.5, 88
    for x, scope, label, comparison in (
        (divider - width, "interpreted", "Test result interpreted", panels[0]),
        (divider, "followup", "Led to a further test", panels[1]),
    ):
        ax = axes(fig, x, 155, width, 116, "panel-d-" + scope)
        ax.patch.set_visible(False)
        ax.set(xlim=(0, 100), xticks=range(0, 101, 25), ylim=(6.5, -0.5), yticks=[])
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=2.2, labelsize=6.7)
        # Both axes meet at the divider. Keep the 100 and 0 labels on their own sides.
        left = scope == "interpreted"
        end = ax.get_xticklabels()[-1 if left else 0]
        end.set_ha("right" if left else "left")
        end.set_transform(
            end.get_transform()
            + ScaledTranslation((-2 if left else 2) / 72, 0, fig.dpi_scale_trans)
        )
        ax.text(50, -0.84, label, va="center", ha="center", size=7, **HEADING)
        for tick in ax.get_xticks():
            if tick == (100 if left else 0):
                # Extend the shared edge through the tick labels.
                top, bottom = (-0.5, 6.5) if left else (6.5, 7.23)
                ax.vlines(tick, top, bottom, color="#91abb5", lw=0.6, clip_on=False)
            else:
                ax.vlines(tick, -0.5, 6.5, color=draw.GRID, lw=0.4)
        for i, name in enumerate([*MODELS.values(), "Mean"]):
            for j, arm in enumerate(AGENTS):
                rate, lo, hi = (s[i, j] for s in comparison.rates)
                gid = f"panel-d-{scope}-{i}-{arm}"
                titles[gid] = (
                    f"{label}, {name}, {draw.LABELS[arm]} {rate:.1f}%, "
                    f"95% interval {lo:.1f} to {hi:.1f}%"
                )
                titles[gid] += (
                    " · Share of hypotheses tested with a result that informed a later judgment."
                )
                if scope == "followup":
                    titles[gid] += (
                        " Here the judgment must also guide another test that returned a result."
                    )
                if j < 2:
                    delta, a, b = (draw.signed(v[i, j]) for v in comparison.gaps)
                    titles[gid] += (
                        f" · Epistemic minus {draw.LABELS[arm]} {delta} pp, paired 95% interval {a} to {b} pp"
                    )
                style = draw.symbol(j)
                y = i + (j - 1) * 0.27
                if name == "Mean":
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
                            "boxstyle": "square,pad=0.01",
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
    performance, panels, checks, depth = measurements()
    fig = draw.canvas()
    titles = {}
    schematics.agent(fig)
    schematics.example(fig)
    draw.performance_panel(fig, performance)
    evidence_panel(fig, panels, titles)
    validation_panel(fig, checks, titles)
    draw.testing_depth(fig, depth)
    titles.update(draw.testing_titles(depth))
    for i, name in enumerate([*MODELS.values(), "Mean"]):
        for j, arm in enumerate(AGENTS[:2]):
            delta, low, high = (draw.signed(v[i, j]) for v in performance)
            titles[f"panel-c-interval-{i}-{j}"] = (
                f"{name}, Epistemic minus {draw.LABELS[arm]} {delta} pp, "
                f"paired 95% interval {low} to {high} pp"
            )
    return fig, titles


def save(fig, titles):
    desc = (
        "Panel d counts each hypothesis once if a test result informed a later judgment "
        "(left) and if that judgment also led to another test that returned a result "
        "(right). Trial fractions are averaged over 222 shared model-task pairs with "
        "1,045 ReAct, 1,044 Native and 1,101 Epistemic trials containing hypotheses. "
        "Alternating shading separates models. Panel e shows three selected validation "
        "and submission checks from the 14 per-trial checks. Lower rates indicate fewer "
        "flags on these checks. "
        "Panel f shows the percentage of traces with at least the indicated number of tests "
        "of one hypothesis, each with a distinct result that informed a later judgment. "
        "Panels c, e and f include 1,160 trials per scaffold. All four panels weight "
        "the six models equally. Whiskers and ribbons show pointwise 95% task bootstrap intervals."
    )
    stream = StringIO()
    fig.savefig(
        stream,
        format="svg",
        metadata={
            "Date": None,
            "Description": desc,
            "Title": "Scaffold performance, hypothesis evaluation, submission checks and testing depth",
        },
    )
    svg = stream.getvalue().replace(
        "</title>", f"</title>\n <desc>{escape(desc)}</desc>", 1
    )
    for gid, label in titles.items():
        group = f'<g id="{gid}">'
        if svg.count(group) != 1:
            raise ValueError(f"Missing or ambiguous target {gid}")
        svg = svg.replace(group, group + f"<title>{escape(label)}</title>")
    OUTPUT.write_text(
        "\n".join(line.rstrip() for line in svg.splitlines()) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    save(*preview())
