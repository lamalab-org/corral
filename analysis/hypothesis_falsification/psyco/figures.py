"""Reproduce the two Psyco figures from stored model fits and traces."""

import matplotlib as mpl
import pandas as pd
from analysis.hypothesis_falsification.plotting import (
    AMBER,
    BLUE,
    FAINT,
    INK,
    MUTED,
    RUST,
    TEAL,
    WHITE,
    WIDTH,
    block,
    text,
)
from matplotlib.figure import Figure

from . import DATA, HERE


def page(section, title, caption, note, height):
    fig = Figure(figsize=(WIDTH / 100, height / 100), facecolor=WHITE)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
    ax.set_axis_off()
    text(ax, 32, 28, "CORRAL MINI V2    /    " + section, 15, TEAL, True)
    text(ax, 31, 69, title, 30, INK, True)
    text(ax, 32, 109, caption, 18, MUTED)
    block(ax, 32, height - 57, 936, 1, FAINT)
    text(ax, 32, height - 29, note, 16, MUTED)
    return fig, ax


def legend(ax, y, entries):
    for x, label, color in entries:
        block(ax, x, y, 17, 17, color)
        text(ax, x + 25, y, label, 17)


def replication(models):
    panel = models.query("task_id=='psy_l2_t08_misfit_replication'")
    if not panel.admissible.eq(1).all():
        raise ValueError("All plotted model fits must be admissible")
    if panel.duplicated(["candidate", "dataset"]).any():
        raise ValueError("Duplicate BIC for a candidate and sample")
    bic = panel.pivot_table(index="candidate", columns="dataset", values="BIC")
    # Positive means the feature improves BIC on this sample. For the residual
    # the reference is the smaller model, unlike the three deletion comparisons.
    gain = bic.sub(bic.loc["reference"])
    gain.loc["extra_residual"] *= -1
    fig, ax = page(
        "PSYCHOMETRICS    /    LEVEL 2, TASK 08    /    MISFIT REPLICATION",
        "The largest improvement vanished in replication",
        "A positive BIC gain favours adding the model term. Each comparison uses the same items and rows.",
        "BIC gain = BIC without the term minus BIC with it. Magnitudes depend on sample size.",
        525,
    )
    n = panel.groupby("dataset").n.first()
    legend(
        ax,
        154,
        [
            (32, f"Development  (n = {n['data']:,})", BLUE),
            (357, f"Replication  (n = {n['replication']:,})", TEAL),
        ],
    )
    labels = {
        "extra_residual": "Residual link, items 1 and 2",
        "no_format": "Shared format effect",
        "no_item_bias": "Group effect on item 3",
        "no_cross_loading": "Item 9 on a second factor",
    }
    zero, scale = 340, 0.304
    for v in range(0, 2000, 500):
        x = zero + v * scale
        block(ax, x, 309, 1, 259, FAINT if v else MUTED)
        text(ax, x, 454, f"{v:,}", 15, MUTED, False, "center")
    text(ax, 967, 454, "BIC gain", 15, MUTED, True, "right")
    for i, (key, label) in enumerate(labels.items()):
        y = 209 + i * 65
        text(ax, 32, y, label, 17, INK, i == 0)
        for dy, column, color in [(-12, "data", BLUE), (12, "replication", TEAL)]:
            v = gain.loc[key, column]
            block(ax, zero + min(0, v) * scale, y + dy, abs(v) * scale, 17, color)
            text(
                ax,
                zero + max(0, v) * scale + 9,
                y + dy,
                f"{v:+,.0f}".replace("-", "\N{MINUS SIGN}"),
                17,
                RUST if v < 0 else color,
                True,
            )
    return fig


def hsns(psych):
    rows = psych.query(
        "task_id == 'psy_l1_t01_hsns_structure' and passed==1 and trace=='ordered'"
    ).sort_values(["compute_calls", "first_submission_pattern"])
    extra = rows.compute_calls - rows.first_submission_pattern
    if extra.isna().any() or extra.lt(0).any():
        raise ValueError("Missing or invalid timing for the HSNS example")
    fig, ax = page(
        "PSYCHOMETRICS    /    LEVEL 1, TASK 01    /    HSNS FACTOR STRUCTURE",
        f"{extra.gt(0).sum()} of {len(rows)} trials continued after a numerical match",
        "In each passing trial shown, one output matched all ten submitted loadings and the factor correlation.",
        "Matches use a tolerance of 0.005. Later calls may still be useful for model comparison or validation.",
        525,
    )
    legend(
        ax,
        154,
        [
            (32, "Calls through the first match", TEAL),
            (394, "Later computation calls", AMBER),
        ],
    )
    step = 880 / len(rows)
    scale = 226 / rows.compute_calls.max()
    for tick in range(0, int(rows.compute_calls.max()) + 1, 10):
        y = 421 - tick * scale
        text(ax, 69, y, str(tick), 16, MUTED, False, "right")
        block(ax, 82, y, 886, 1, FAINT)
    for i, (_, row) in enumerate(rows.iterrows()):
        x = 86 + i * step
        before = scale * row.first_submission_pattern
        after = scale * row.compute_calls - before
        block(ax, x, 421 - before / 2, step - 2, before, TEAL)
        block(ax, x, 421 - before - after / 2, step - 2, after, AMBER)
    text(ax, 82, 199, "Computation calls", 16, MUTED, True)
    text(
        ax,
        525,
        446,
        "One bar per passing trial with an ordered trace, sorted by total calls",
        16,
        MUTED,
        False,
        "center",
    )
    return fig


def main():
    directory = HERE / "figures"
    directory.mkdir(exist_ok=True)
    with mpl.rc_context({"font.family": "DejaVu Sans"}):
        replication(pd.read_csv(DATA / "psych_models.csv")).savefig(
            directory / "05-replication.png", dpi=220
        )
        hsns(pd.read_csv(DATA / "psych_trials.csv")).savefig(
            directory / "06-hsns.png", dpi=220
        )


if __name__ == "__main__":
    main()
