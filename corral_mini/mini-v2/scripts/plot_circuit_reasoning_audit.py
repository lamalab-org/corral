"""Summarize circuit test severity, unseen rank reversals, and submission gaps."""

import csv
import logging
from collections import Counter, defaultdict
from math import comb

import lama_aesthetics as lama
import matplotlib.pyplot as plt
import numpy as np
from common import output_path, save
from matplotlib.ticker import PercentFormatter
from plot_circuit_candidate_selection import recover
from plot_circuit_search_timeline import GRID, MUTED, predict_resistances, read_stdout
from plot_circuit_selection_density import circuit_trials, native_stdout

SCAFFOLDS = ("ReAct", "Native coding")
SCAFFOLD_COLORS = ("#706993", "#588B8B")
OUTCOMES = (
    "No recoverable submission",
    "No eligible rival",
    "Tied best fit",
    "Worse fit",
)
OUTCOME_COLORS = ("#E4E6EB", "#BEC4D1", "#588B8B", "#A01A7D")


def load_csv(suffix):
    with output_path(suffix).with_suffix(".csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def decision_outcome(row):
    if row["status"] == "Included":
        gap = float(row["submitted_error"]) - float(row["best_observed_error"])
        return "Worse fit" if gap > 1e-8 else "Tied best fit"
    if row["status"] == "No recoverable submission":
        return row["status"]
    if row["status"] == "No distinct eligible rival":
        return "No eligible rival"
    return "Ineligible submission"


def severity_rows(decisions):
    eligible = {
        row["trace_id"]
        for row in decisions
        if row["status"] == "Included" and row["benchmark_pass"] == "True"
    }
    for native, scaffold in zip((False, True), SCAFFOLDS, strict=True):
        for _, _, level, task, readings, trial in circuit_trials(native):
            if trial["trial_id"] not in eligible:
                continue
            candidates, submitted = recover(
                trial, task, readings, native_stdout if native else read_stdout
            )
            nodes, pairs, _, n_public = readings
            threshold = 2 * task["scoring_params"]["measurement_tolerance"]
            submission = predict_resistances(submitted.edges, nodes, pairs)
            submission_wiring = tuple((a, b) for a, b, _ in submitted.edges)
            rivals = {}
            for candidate in candidates:
                if not candidate.values_allowed:
                    continue
                wiring = tuple((a, b) for a, b, _ in candidate.edges)
                if wiring == submission_wiring:
                    continue
                if (
                    wiring not in rivals
                    or candidate.published < rivals[wiring].published
                ):
                    rivals[wiring] = candidate
            for rival in rivals.values():
                prediction = predict_resistances(rival.edges, nodes, pairs)
                separates = abs(prediction - submission) > threshold
                for source, mask in (
                    ("Published pairs", separates[:n_public]),
                    ("Unseen pairs", separates[n_public:]),
                ):
                    n = len(mask)
                    m = int(mask.sum())
                    for k in range(1, 7):
                        yield {
                            "trace_id": trial["trial_id"],
                            "task": f"L{level[-1]} {task['id']}",
                            "scaffold": scaffold,
                            "pool": source,
                            "pairs_checked": k,
                            "available_pairs": n,
                            "separating_pairs": m,
                            "probability": 1 - comb(n - m, k) / comb(n, k),
                        }


def reversal_rows():
    for scaffold, suffix in zip(SCAFFOLDS, ("", "_native"), strict=True):
        grouped = defaultdict(list)
        for row in load_csv("circuit_selection_density" + suffix):
            grouped[row["trace_id"]].append(row)
        for trace_id, rows in grouped.items():
            fraction = sum(
                float(row["trial_weight"])
                for row in rows
                if float(row["unseen_ratio"]) < 1 - 1e-10
            )
            yield {
                "trace_id": trace_id,
                "task": rows[0]["task"],
                "scaffold": scaffold,
                "reversal_fraction": fraction,
            }


def draw(
    severity,
    reversals,
    decisions,
    *,
    paper=False,
    single_column=False,
    side_by_side=False,
):
    lama.get_style("main")
    count = 2 if paper else 3
    size = (3.35, 4.12) if single_column else (7.1, 5.0 if paper else 7.0)
    if side_by_side:
        fig, axes = plt.subplots(1, count, figsize=(7.1, 2.85))
        fig.subplots_adjust(left=0.105, right=0.955, top=0.78, bottom=0.22, wspace=0.27)
    elif single_column:
        fig, axes = plt.subplots(count, 1, figsize=size)
        fig.subplots_adjust(
            left=0.215, right=0.94, top=0.873, bottom=0.135, hspace=1.03
        )
    else:
        fig, axes = plt.subplots(count, 1, figsize=size)
        fig.subplots_adjust(
            left=0.15,
            right=0.95,
            top=0.86 if paper else 0.894,
            bottom=0.13 if paper else 0.11,
            hspace=0.95 if paper else 1.10,
        )
    titles = (
        ("Can a reading distinguish the circuits?", "When did rivals predict better?")
        if single_column or side_by_side
        else (
            "How many readings would distinguish two circuits?",
            "How often did a rival predict unseen readings better?",
            "Did a better public fit appear before submission?",
        )[:count]
    )
    compact = single_column or side_by_side
    label_size = 7 if compact else 8
    for letter, ax, title in zip(
        "abc"[:count],
        axes,
        titles,
        strict=True,
    ):
        ax.set_title(
            title,
            fontsize=8.5 if compact else 11,
            loc="left",
            pad=18 if compact else 23,
        )
        ax.text(
            -0.17 if compact else -0.15,
            1.22,
            letter,
            transform=ax.transAxes,
            fontsize=8.5 if compact else 10,
            fontweight="bold",
        )
        ax.set_axisbelow(True)
        ax.grid(visible=False)
        ax.tick_params(labelsize=label_size, length=0)
        ax.spines[["top", "right"]].set_visible(False)

    ax = axes[0]
    grouped = defaultdict(list)
    for row in severity:
        grouped[row["pool"], row["pairs_checked"], row["trace_id"]].append(
            row["probability"]
        )
    for source, color, marker in zip(
        ("Published pairs", "Unseen pairs"), SCAFFOLD_COLORS, ("o", "s"), strict=True
    ):
        means = [
            np.mean(
                [
                    np.mean(values)
                    for (pool, k, _), values in grouped.items()
                    if pool == source and k == count
                ]
            )
            for count in range(1, 7)
        ]
        ax.plot(
            range(1, 7),
            means,
            color=color,
            marker=marker,
            markersize=3.5,
            linewidth=1.3,
            label=source,
        )
    ax.set_xlim(0.85, 6.15)
    ax.set_ylim(0.88, 1.01)
    ax.set_yticks([0.90, 0.95, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylabel("Chance of separating\nthe two circuits", fontsize=label_size)
    ax.set_xlabel("Node pairs checked at random", fontsize=label_size)
    ax.set_xticks(range(1, 7))
    ax.grid(axis="y", color=GRID, lw=0.65)
    ax.legend(
        loc="lower right",
        frameon=False,
        fontsize=label_size,
        ncols=2,
        columnspacing=0.85,
        handlelength=1.5,
    )
    trials = len({r["trace_id"] for r in severity})
    ax.text(
        0,
        1.045,
        f"Offline replay · {trials} trials"
        if compact
        else f"Offline replay of passing submissions and logged rivals · {trials} trials",
        transform=ax.transAxes,
        fontsize=label_size,
        color=MUTED,
    )

    ax = axes[1]
    bin_edges = np.linspace(0, 1, 11)
    for i, (scaffold, color) in enumerate(zip(SCAFFOLDS, SCAFFOLD_COLORS, strict=True)):
        fractions = [
            r["reversal_fraction"] for r in reversals if r["scaffold"] == scaffold
        ]
        counts, _ = np.histogram(np.clip(fractions, 0, 1), bins=bin_edges)
        mean = float(np.mean(fractions))
        ax.bar(
            bin_edges[:-1] + 0.025 + i * 0.038,
            counts,
            width=0.034,
            color=color,
            label=f"{scaffold} ({len(fractions)}, mean {mean:.0%})"
            if compact
            else f"{scaffold} ({len(fractions)} trials, mean {mean:.0%})",
        )
        ax.axvline(mean, color=color, lw=0.9, linestyle="--")
    ax.set_xlim(0, 1)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylabel("Trials", fontsize=label_size)
    if side_by_side:
        ax.set_yticks([0, 5, 10, 15, 20])
        ax.set_ylim(0, 22)
    ax.set_xlabel(
        "Comparisons favoring the rival\non unseen readings"
        if compact
        else "Share of within-trial comparisons favoring the rival on unseen readings",
        fontsize=label_size,
    )
    ax.grid(axis="y", color=GRID, lw=0.65)
    ax.legend(loc="upper right", frameon=False, fontsize=label_size, handlelength=1.5)
    ax.text(
        0,
        1.045,
        "Dashed lines show scaffold means"
        if compact
        else "Latest models · Dashed lines show scaffold means",
        transform=ax.transAxes,
        fontsize=label_size,
        color=MUTED,
    )

    if paper:
        return fig
    ax = axes[2]
    all_outcomes = {decision_outcome(row) for row in decisions}
    if all_outcomes - set(OUTCOMES):
        raise ValueError(f"Unplotted outcomes: {all_outcomes - set(OUTCOMES)}")
    for y, scaffold in enumerate(SCAFFOLDS):
        counts = Counter(
            decision_outcome(row) for row in decisions if row["scaffold"] == scaffold
        )
        start = 0
        for outcome, color in zip(OUTCOMES, OUTCOME_COLORS, strict=True):
            count = counts[outcome]
            ax.barh(
                y,
                count,
                left=start,
                color=color,
                height=0.42,
                label=outcome if y == 0 else None,
            )
            if count:
                ax.text(
                    start + count / 2 if count > 4 else start + count + 1,
                    y,
                    str(count),
                    ha="center" if count > 4 else "left",
                    va="center",
                    fontsize=8,
                    color="white" if outcome == "Tied best fit" else "#242733",
                )
            start += count
    ax.set_ylim(1.6, -0.6)
    ax.set_xlim(0, 96)
    ax.set_yticks([0, 1], labels=SCAFFOLDS)
    ax.set_xticks([0, 30, 60, 90])
    ax.set_xlabel("Trials screened", fontsize=8)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.42),
        frameon=False,
        fontsize=7.6,
        ncols=4,
        handletextpad=0.35,
        columnspacing=0.9,
    )
    ax.text(
        0,
        1.045,
        "Latest models · Six tasks · Five repeats per task and model",
        transform=ax.transAxes,
        fontsize=8,
        color=MUTED,
    )
    return fig


def main():
    decisions = load_csv("circuit_evidence_decisions")
    severity = list(severity_rows(decisions))
    reversals = list(reversal_rows())
    for name, rows in (("severity", severity), ("rank_reversals", reversals)):
        with (
            output_path(f"circuit_reasoning_audit_{name}")
            .with_suffix(".csv")
            .open("w", newline="") as stream
        ):
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
    for paper, single_column, side_by_side, suffix in (
        (False, False, False, ""),
        (True, False, False, "_paper"),
        (True, True, False, "_paper_one_column"),
        (True, False, True, "_paper_row"),
    ):
        fig = draw(
            severity,
            reversals,
            decisions,
            paper=paper,
            single_column=single_column,
            side_by_side=side_by_side,
        )
        output = output_path("circuit_reasoning_audit" + suffix)
        fig.savefig(output.with_suffix(".pdf"))
        save(fig, output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
