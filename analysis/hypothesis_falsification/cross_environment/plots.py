"""One panel per question about the evidence in a submitted trace."""

import pandas as pd

from . import DATA, HERE
from .challenge import wilson
from .figure import BOTH, FAIL, GRID, INK, MUTED, WIDTH, Vector

ENVIRONMENTS = ["WetLab", "Spectra", "Psyco"]
PANELS = [
    (
        "a",
        (
            "How often did the evidence favor one answer",
            "over every alternative we tested?",
        ),
        "All {n:,} eligible runs",
        "resolved",
        "eligible",
    ),
    (
        "b",
        (
            "How often did agents submit an incorrect answer",
            "even though the evidence pointed to one answer?",
        ),
        "{n:,} runs with a single favored answer",
        "failed_resolved",
        "resolved",
    ),
    (
        "c",
        (
            "How often did agents keep testing after the first",
            "result that went against their final answer?",
        ),
        "{n:,} incorrect answers challenged by the evidence",
        "after_one",
        "conflict",
    ),
    (
        "d",
        (
            "How often did the evidence go against the answer",
            "the agent actually submitted?",
        ),
        "We could check {n:,} of {failed:,} incorrect answers",
        "conflict",
        "checked_failures",
    ),
]


def challenge_figure():
    estimates = (
        pd.read_csv(DATA / "challenge_summary.csv")
        .set_index("environment")
        .loc[ENVIRONMENTS]
    )
    heading = "What did the evidence show before agents submitted their answers?"
    c = Vector(HERE / "evidence-followup", height=345, title=heading)
    c.text(4, 13, heading, 11.6, INK, True)
    c.line(4, 21, WIDTH - 5, 21, GRID, 0.65)
    for j, (letter, title, group, num, den) in enumerate(PANELS):
        x = 4 + 264 * (j % 2)
        top = 25 + 148 * (j // 2)
        colour = BOTH if j == 0 else FAIL
        population = group.format(
            n=int(estimates[den].sum()), failed=int(estimates.failed_total.sum())
        )
        c.text(x, top + 9, letter, 10.8, INK, True)
        c.text(x + 13, top + 9, population, 7.7, BOTH if j < 2 else FAIL, True)
        for i, line in enumerate(title):
            c.text(x + 13, top + 22 + i * 10.8, line, 9.0, INK, True)
        top += 14
        start = x + 54
        span = 126
        for k in range(5):
            pos = start + k * span / 4
            c.line(pos, top + 29, pos, top + 104, GRID, 0.5)
            c.text(pos, top + 114, f"{25 * k}%", 6.7, MUTED, anchor="middle")
        c.line(start, top + 104, start + span, top + 104, MUTED, 0.5)
        for i, (env, row) in enumerate(estimates.iterrows()):
            y = top + 41.5 + i * 25
            two_lines = letter in {"c", "d"}
            c.text(x, y - 1 if two_lines else y + 2.6, env, 7.8, INK, True)
            values = [(num, 0, colour)]
            if letter == "d":
                c.text(
                    x,
                    y + 7.5,
                    f"{int(row.checked_failures)}/{int(row.failed_total)} checked",
                    6.45,
                    MUTED,
                )
            if letter == "c":
                c.text(x, y + 7.5, f"Median {row.median_later:g}", 6.55, MUTED)
                values = [("after_one", -5, INK), ("after_three", 5, FAIL)]
            for field, dy, col in values:
                n, d = int(row[field]), int(row[den])
                p = n / d
                lo, hi = wilson(n, d)
                h = y + dy
                if letter == "c":
                    c.text(
                        x + 46, h + 2.4, "1+" if dy < 0 else "3+", 6.9, col, True, "end"
                    )
                c.interval(start + span * lo, start + span * hi, h)
                c.point(start + span * p, h, col, 2.4 if letter == "c" else 2.85)
                c.text(x + 213, h + 2.6, f"{p:.1%}", 7.9, col, True, "end")
                c.text(x + 246, h + 2.4, f"{n}/{d}", 6.95, MUTED, anchor="end")
    c.line(4, 307, WIDTH - 5, 307, GRID, 0.6)
    c.point(7, 316.5, INK, 2.6)
    c.text(14, 319, "Percentage of runs", 7, INK)
    c.interval(90, 105, 316.5)
    c.text(111, 319, "95% Wilson confidence interval", 7, INK)
    c.text(
        WIDTH - 5,
        319,
        "Panel c counts at least one (1+) or three (3+) more tests. Medians include zeros.",
        7,
        MUTED,
        anchor="end",
    )
    c.text(
        4,
        330,
        "Tests are experiments in WetLab, spectral measurements in Spectra and computations in Psyco. In Psyco, support is based on model fit.",
        7,
        MUTED,
    )
    c.text(
        4,
        341,
        "Panel a compares the answers we tested. Panel d checks the submitted answer even when several alternatives remain possible.",
        7,
        MUTED,
    )
    c.save()


if __name__ == "__main__":
    challenge_figure()
