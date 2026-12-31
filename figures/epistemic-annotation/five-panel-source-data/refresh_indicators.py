"""Export inspection copies of the indicators. The figures load the release directly."""

import csv
from pathlib import Path

from prevalence import GROUPS
from scientist_baselines import LABELS, matched_mini

DEST = Path(__file__).resolve().parents[1] / "data"


def refresh():
    arms = matched_mini()
    DEST.mkdir(parents=True, exist_ok=True)
    columns = [
        "trace_id",
        "agent",
        "model",
        "environment",
        "level",
        "trial",
        "task_id",
        *(key for section in GROUPS.values() for key in section),
        "source_trial_id",
        "success",
    ]
    for name in ("scientist", "retrosynthesis"):
        with (DEST / f"{name}_indicators.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, columns, extrasaction="ignore", lineterminator="\n"
            )
            writer.writeheader()
            for (_, agent), rows in sorted(arms.items()):
                for row in rows:
                    if (name == "scientist" and agent in LABELS) or (
                        name == "retrosynthesis"
                        and agent not in LABELS
                        and row["environment"] == name
                    ):
                        writer.writerow(row)


if __name__ == "__main__":
    refresh()
