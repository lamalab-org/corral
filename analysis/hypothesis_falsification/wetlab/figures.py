"""Reproduce the matched WetLab model comparison."""

import lama_aesthetics as lama
import matplotlib as mpl
import numpy as np
import pandas as pd
from analysis.hypothesis_falsification.plotting import BLUE, FAINT, INK, RUST, TEAL
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from . import DATA, HERE
from .analysis import FAMILIES

NAMES = [
    "GPT-5",
    "GPT-5.6 Sol",
    "GPT-6.1 Sol",
    "Opus 4.5",
    "Opus 4.7",
    "Opus 5.5",
    "K2",
    "K2.5",
    "K3.1 Pro",
]
GREY = "#A8BCC7"
FIG = HERE / "figures"


def generations():
    order = [model for _, models in FAMILIES.values() for model in models]
    data = pd.read_csv(DATA / "models.csv", index_col="model").loc[order]
    assert data.attempts.eq(60).all()
    assert data.audited_answers.gt(0).all()

    with mpl.rc_context():
        lama.get_style("main")
        fig = Figure(figsize=(lama.TWO_COL_WIDTH, 3.5), layout="constrained")
        outcomes, conflicts = fig.subplots(1, 2, gridspec_kw={"wspace": 0.065})

        # Leave extra space between model families on both axes.
        family = pd.factorize(data.family)[0]
        y = np.arange(len(data)) + 0.6 * family
        for ax, panel, xmax in [(outcomes, "a", 60), (conflicts, "b", 1)]:
            lama.range_frame(ax, [0, xmax], y, pad_x=0.045, pad_y=0, nice=False)
            ax.set_yticks(y, labels=NAMES)
            ax.invert_yaxis()
            ax.tick_params(axis="y", which="both", pad=4)
            ax.annotate(
                panel,
                xy=(0, 1),
                xycoords="axes fraction",
                xytext=(-66, 11),
                textcoords="offset points",
                va="center",
                weight="bold",
                fontsize=12,
                color=INK,
            )
            for i in np.flatnonzero(np.diff(family)):
                ax.axhline((y[i] + y[i + 1]) / 2, color=FAINT, lw=0.5)

        left = np.zeros(len(data))
        for column, label, color in [
            ("correct", "Correct", TEAL),
            ("wrong", "Incorrect", RUST),
            ("no_answer", "No answer", GREY),
        ]:
            values = data[column].to_numpy()
            outcomes.barh(y, values, height=0.58, left=left, color=color, label=label)
            left += values
        outcomes.set_xticks(range(0, 61, 10))

        # Conflict rates use audited answers as the denominator.
        rate = data.expanded_conflict / data.audited_answers
        conflicts.hlines(y, 0, rate, color=BLUE, lw=1.5)
        conflicts.plot(rate, y, "o", color=BLUE, markersize=5)
        conflicts.set_xticks(np.linspace(0, 1, 5))
        conflicts.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        conflicts.grid(axis="x", color=FAINT)

        legend = {
            "loc": "lower center",
            "bbox_to_anchor": (0.5, 1),
            "borderaxespad": 0.2,
            "handlelength": 1.1,
            "handletextpad": 0.4,
        }
        outcomes.legend(ncols=3, columnspacing=1, **legend)
        key = Line2D(
            [],
            [],
            color=BLUE,
            marker="o",
            markersize=5,
            lw=1.5,
            label="Audited answers contradicting data",
        )
        conflicts.legend(handles=[key], **legend)
        FIG.mkdir(exist_ok=True)
        fig.savefig(FIG / "09-generations.png", dpi=600)


if __name__ == "__main__":
    generations()
