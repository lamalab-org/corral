"""Reviewed AI Scientist and Denario traces for the Mini comparison.

Plotting reads the checked-in indicators only. To refresh them from the
December 21 review, run this script with the reviewed-annotations.parquet
export as its argument. Counts include all worker graphs in the same trial.
"""

import argparse
import csv
import json
from pathlib import Path

from aggregate import MODELS
from matplotlib.lines import Line2D
from prevalence import GROUPS, reviewed_traces_by
from pyarrow import parquet

OPUS = "claude-opus-4-7"
LABELS = {"ai-scientist": "AI Scientist", "denario": "Denario"}
COLORS = {"ai-scientist": "#b45713", "denario": "#6b4ba1"}
INDICATORS = Path(__file__).resolve().parents[1] / "data/scientist_indicators.csv"
FIELDS = [field for measures in GROUPS.values() for field in measures]


def symbol(agent):
    """Both main figures distinguish the two Opus-only scaffolds by shape and colour."""
    marker, size = {"ai-scientist": ("D", 4.05), "denario": ("P", 5.2)}[agent]
    return {
        "color": COLORS[agent],
        "marker": marker,
        "markerfacecolor": COLORS[agent],
        "markeredgewidth": 0.4,
        "markeredgecolor": "white",
        "markersize": size,
    }


def handles():
    return [
        Line2D([], [], **symbol(agent), ls="none", label=name)
        for agent, name in LABELS.items()
    ]


def slot(row):
    return row["environment"], str(row["level"]), row["task_id"], int(row["trial"])


def matched_mini():
    """Match the main annotation figure and S2 by task and replicate."""
    groups = reviewed_traces_by(lambda r: (r["model"], r["agent"]))
    groups = {
        k: [r for r in rows if r["environment"] != "afm"] for k, rows in groups.items()
    }
    for agent in LABELS:
        groups[OPUS, agent] = []
    with INDICATORS.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["model"] != OPUS or row["agent"] not in LABELS:
                raise ValueError(f"Unexpected baseline for {row['trace_id']}")
            for field in FIELDS:
                if field.startswith("pattern_"):
                    row[field] = int(row[field])
                elif row[field] not in ("present", "absent", "uncertain"):
                    raise ValueError(f"Invalid {field} in {row['trace_id']}")
            groups[OPUS, row["agent"]].append(row)

    expected = {(m, a) for _, _, m, native in MODELS for a in ("react", native)}
    expected.update((OPUS, a) for a in LABELS)
    tasks = {slot(r)[:3] for r in groups[OPUS, "react"]}
    if groups.keys() != expected or len(tasks) != 42:
        raise ValueError("Check scaffold coverage and the 42 shared Mini tasks")
    slots = {(*t, trial) for t in tasks for trial in range(5)}
    for arm, runs in groups.items():
        if len(runs) != len(slots) or {slot(r) for r in runs} != slots:
            raise ValueError(f"Missing, duplicate or unmatched trials for {arm}")
    if len({r["trace_id"] for runs in groups.values() for r in runs}) != len(
        groups
    ) * len(slots):
        raise ValueError("Duplicate Mini trace IDs")
    return groups


def extract(review):
    """Export the reviewed graph counts and checks without any trace text."""
    names = {name: key for key, name in LABELS.items()}
    keys = ["trace_id", "agent", "model", "environment", "level", "task", "trial"]
    columns = [*keys, "reviewed_counts_json", "checks_json"]
    records = []
    for row in parquet.ParquetFile(review).read(columns=columns).to_pylist():
        if row["model"] != "Opus 4.7" or row["environment"] in ("afm", "stargazer"):
            continue
        record = {k: row[k] for k in keys}
        record.update(model=OPUS, agent=names[row["agent"]], task_id=record.pop("task"))
        counts = json.loads(row["reviewed_counts_json"])
        checks = json.loads(row["checks_json"])
        for field in FIELDS:
            kind, key = field.split("_", 1)
            record[field] = counts[key] if kind == "pattern" else checks[key]["status"]
        records.append(record)
    if len(records) != 420 or len({(r["agent"], slot(r)) for r in records}) != 420:
        raise ValueError("Expected 210 distinct trials per scientist scaffold")
    INDICATORS.parent.mkdir(exist_ok=True, parents=True)
    with INDICATORS.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(records[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda r: (r["agent"], slot(r))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    extract(parser.parse_args().review)
