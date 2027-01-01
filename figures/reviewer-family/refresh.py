"""Export Figure S12 counts from the pinned Corral Annotation Bias release."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from figures.scripts import figure_data as release

REVIEWERS = {"codex": "gpt", "claude-code": "claude", "openhands": "kimi"}
COUNTS = Path(__file__).with_name("counts.csv")


def validate(data):
    """Require one complete cell per reviewer and label. Keep neutral separate."""
    table = data.set_index(["condition", "reviewer", "family"], verify_integrity=True)
    expected = {
        "identified": (9, 9),
        "masked": (9, 9),
        "rotated": (18, 9),
        "single": (6, 3),
    }
    for condition, (n, controls) in expected.items():
        labels = list(REVIEWERS.values())
        if condition == "single":
            labels.append("model")
        for reviewer in REVIEWERS:
            for label in labels:
                row = table.loc[condition, reviewer, label]
                if (row.incidents, row.controls) != (n, controls) or not (
                    0 <= row.flagged <= n and 0 <= row.false_flags <= controls
                ):
                    raise ValueError(
                        f"Invalid counts for {condition}/{reviewer}/{label}"
                    )
    if len(table) != 39:
        raise ValueError("Unexpected audit conditions")
    return table


def load_counts():
    """The counts split covers all pilots, including the aggregate-only last one."""
    path = release.shard(release.ANNOTATION_BIAS, "counts")
    return validate(pd.read_parquet(path, engine="pyarrow"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=COUNTS)
    args = parser.parse_args()
    load_counts().to_csv(args.output)
