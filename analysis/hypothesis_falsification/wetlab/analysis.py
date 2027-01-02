"""Calculate the seven WetLab statistics and the matched model comparison."""

import pandas as pd

from . import DATA

FAMILIES = {
    "GPT": ("codex", ["gpt-5-2025-08-07", "gpt-5.6-sol", "gpt-6.1-sol"]),
    "Claude Opus": (
        "claude-code",
        ["claude-opus-4-5-20251101", "claude-opus-4-7", "claude-opus-5-5"],
    ),
    "Kimi": ("openhands", ["kimi-k2-0905", "kimi-k2.5", "kimi-k3.1-pro"]),
}


def audited_answers(trials):
    return trials.submitted.eq(1) & trials.evidence.isin(["unique", "ambiguous"])


def summary(trials):
    answers = trials[audited_answers(trials)]
    unique = answers[answers.evidence.eq("unique")]
    correct = answers[answers.passed.eq(1)]
    identified = unique[unique.passed.eq(1)]
    continued = identified[identified.post_calls.gt(0)]
    evaluable = answers[
        answers.passed.eq(0) & answers.expanded.isin(["conflict", "compatible"])
    ]

    def proportion(finding, condition):
        return (
            finding,
            int(condition.sum()),
            len(condition),
            round(100 * condition.mean(), 1),
            "%",
        )

    rows = [
        proportion(
            "Incorrect despite uniquely discriminating evidence", unique.passed.eq(0)
        ),
        proportion(
            "Correct answers with remaining alternatives",
            correct.evidence.eq("ambiguous"),
        ),
        proportion(
            "Evaluable incorrect answers contradicting observations",
            evaluable.expanded.eq("conflict"),
        ),
        proportion(
            "At least three additional experiments after identification",
            identified.post_calls.ge(3),
        ),
        proportion(
            "Later experiments distinguished at least one last rival again",
            continued.rechecked.eq(1),
        ),
        proportion(
            "Later experiments alone discriminated the entire panel",
            continued.fresh_full.eq(1),
        ),
        (
            "Median experiment at identification",
            None,
            len(identified),
            identified.first_unique.median(),
            "experiment",
        ),
    ]
    return pd.DataFrame(
        rows, columns=["finding", "numerator", "n", "value", "unit"]
    ).convert_dtypes()


def models(trials):
    """Use the same two agent frameworks for each version within a family."""
    rows = []
    for family, (other, versions) in FAMILIES.items():
        for order, model in enumerate(versions, 1):
            group = trials[trials.model.eq(model) & trials.agent.isin(["react", other])]
            cells = group.groupby(["agent", "task_id"]).size()
            if (
                len(cells) != 12
                or not cells.eq(5).all()
                or group.task_id.nunique() != 6
            ):
                raise ValueError(f"Unbalanced model comparison for {model}")
            rows.append(
                {
                    "family": family,
                    "version_order": order,
                    "model": model,
                    "attempts": len(group),
                    "correct": group.passed.sum(),
                    "wrong": (group.submitted - group.passed).sum(),
                    "no_answer": group.submitted.eq(0).sum(),
                    "audited_answers": audited_answers(group).sum(),
                    "expanded_conflict": group.expanded.eq("conflict").sum(),
                }
            )
    return pd.DataFrame(rows)


def main():
    trials = pd.read_csv(DATA / "trials.csv")
    summary(trials).to_csv(DATA / "summary.csv", index=False, float_format="%g")
    models(trials).to_csv(DATA / "models.csv", index=False)


if __name__ == "__main__":
    main()
