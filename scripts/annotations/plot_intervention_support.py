"""Plot numerical consistency and trace support for both Mini v2 interventions."""

import argparse
import csv
from pathlib import Path

import lama_aesthetics as lama
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = (
    ROOT / "corral_mini/mini-v2/outputs/checkpoint_intervention_dec10/support_audit"
)
LABELS = {
    "supported": ("#508478", "Verified"),
    "insufficiently_supported": ("#AD5969", "Insufficiently supported"),
    "unassessable": ("#DEDAE7", "Unassessable"),
}
METRICS = (
    ("numerical_consistency", "Numerical consistency"),
    ("trace_support", "Trace support"),
)
SWITCH_PAIRS = (
    ("resistor_network", "claude-code", "Circuits · Claude Code"),
    ("resistor_network", "codex", "Circuits · Codex"),
    ("spectra_elucidation", "claude-code", "Spectroscopy · Claude Code"),
    ("spectra_elucidation", "codex", "Spectroscopy · Codex"),
)
STARTS = (
    ("fresh55", "5.5 from scratch"),
    ("c47to55", "4.7 → 5.5"),
    ("c55to55", "5.5 → 5.5"),
)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def axes_for(metrics, height):
    fig, grid = plt.subplots(
        1,
        len(metrics),
        figsize=(lama.TWO_COL_WIDTH, height),
        sharey=True,
        squeeze=False,
    )
    for ax, (_, title) in zip(grid[0], metrics, strict=True):
        ax.set_title(title, fontsize=11, pad=10)
        ax.set_xlim(0, 115)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Trials (%)", fontsize=8)
        ax.grid(axis="x", linewidth=0.55, color="#E5E3EA", zorder=0)
        ax.grid(axis="y", visible=False)
        ax.tick_params(length=0, labelsize=7.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    return fig, grid[0]


def plot_bar(ax, y, row, metric):
    total = int(row["trials"])
    if metric == "benchmark_passes":
        passed = int(row[metric])
        segments = [(passed, "#68637D"), (total - passed, "#EFEDF3")]
    else:
        counts = {label: int(row[f"{metric}_{label}"]) for label in LABELS}
        passed = counts["supported"]
        segments = [(counts[label], color) for label, (color, _) in LABELS.items()]
    if sum(count for count, _ in segments) != total:
        raise ValueError(f"{metric} counts disagree with trial count for {row}")
    left = 0
    for count, color in segments:
        width = 100 * count / total
        ax.barh(y, width, left=left, height=0.66, color=color, zorder=2)
        left += width
    ax.text(103, y, f"{passed}/{total}", va="center", fontsize=7.4, color="#373346")


def verdict_legend(fig, *, benchmark=False):
    handles = [Patch(color=color, label=label) for color, label in LABELS.values()]
    if benchmark:
        handles.append(Patch(color="#68637D", label="Benchmark pass"))
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.56, 0.02),
        frameon=False,
        ncol=len(handles),
        fontsize=7.2,
        columnspacing=1.2,
    )


def save(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=240)
    fig.savefig(directory / f"{name}.pdf")
    plt.close(fig)


def plot_checkpoint_switch(summary, directory):
    cells = {
        (r["environment"], r["scaffold"], r["arm"]): r
        for r in summary
        if r["experiment"] == "checkpoint_switch" and r["stage"] == "after"
    }
    fig, axes = axes_for(METRICS, height=4.25)
    names = []
    labels = {"control": "Older model", "intervention": "Newer model"}
    for group, (env, scaffold, title) in enumerate(SWITCH_PAIRS):
        header = group * 3
        names.append((header, title))
        for offset, (arm, role) in enumerate(labels.items(), start=1):
            y = header + offset
            names.append((y, role))
            for ax, (metric, _) in zip(axes, METRICS, strict=True):
                plot_bar(ax, y, cells[(env, scaffold, arm)], metric)
    axes[0].set_yticks([y for y, _ in names], [name for _, name in names])
    for label, (y, _) in zip(axes[0].get_yticklabels(), names, strict=True):
        if y % 3 == 0:
            label.set_fontweight("bold")
    axes[0].set_ylim(names[-1][0] + 0.65, -0.5)
    fig.suptitle("Changing the model at the same checkpoint", fontsize=13, y=0.96)
    verdict_legend(fig)
    fig.subplots_adjust(left=0.25, right=0.99, bottom=0.17, top=0.83, wspace=0.18)
    save(fig, directory, "checkpoint_switch_two_support_measures")


def plot_nmr_starts(summary, by_task, directory):
    cells = {
        (r.get("task_id", "all"), r["arm"]): r
        for r in (*summary, *by_task)
        if r["experiment"] == "nmr_milestone" and r["stage"] == "after"
    }
    metrics = (("benchmark_passes", "Benchmark pass"), *METRICS)
    fig, axes = axes_for(metrics, height=5.1)
    tasks = (
        ("10_15227_orgsyn_096_0036", "Task 096_0036"),
        ("66_66666_orgsyn_666_6666", "Task 66_66666"),
        ("55_55555_orgsyn_555_5555", "Task 55_55555"),
        ("all", "All three tasks"),
    )
    names = []
    for group, (task, title) in enumerate(tasks):
        header = group * 4
        names.append((header, title))
        for offset, (arm, label) in enumerate(STARTS, start=1):
            y = header + offset
            names.append((y, label))
            for ax, (metric, _) in zip(axes, metrics, strict=True):
                plot_bar(ax, y, cells[(task, arm)], metric)
    axes[0].set_yticks([y for y, _ in names], [name for _, name in names])
    for label, (y, _) in zip(axes[0].get_yticklabels(), names, strict=True):
        if y % 4 == 0:
            label.set_fontweight("bold")
    axes[0].set_ylim(names[-1][0] + 0.65, -0.5)
    fig.suptitle("What does an NMR prefix change for Opus 5.5?", fontsize=13, y=0.96)
    verdict_legend(fig, benchmark=True)
    fig.subplots_adjust(left=0.22, right=0.99, bottom=0.15, top=0.85, wspace=0.25)
    save(fig, directory, "nmr_starts_two_support_measures")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT)
    args = parser.parse_args()
    lama.get_style("main")
    summary = read_csv(args.data_dir / "summary.csv")
    by_task = read_csv(args.data_dir / "by_task.csv")
    plot_checkpoint_switch(summary, args.data_dir)
    plot_nmr_starts(summary, by_task, args.data_dir)


if __name__ == "__main__":
    main()
