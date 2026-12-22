"""Refresh the checked-in panel d counts for AI Scientist and Denario.

Pass the reviewed-annotations.parquet export and the directory of per-trace
observed-claim-coverage-v2 graph archives. Only the resulting CSV is needed
for plotting. Trial success for panel c comes from the separate S4 table.
"""

import argparse
import gzip
from pathlib import Path

import numpy as np
import orjson
from agent_data import write_csv
from metrics import hypothesis_counts, matched_tasks, task
from pyarrow import parquet
from sources import DATA_DIR

# isort: split
from scientist_baselines import LABELS, OPUS


def extract(review, graph_dir):
    tasks, _, _ = matched_tasks()
    names = {name: key for key, name in LABELS.items()}
    columns = ["trace_id", "agent", "model", "environment", "level", "task", "trial"]
    records = []
    for row in parquet.ParquetFile(review).read(columns=columns).to_pylist():
        row["task_id"] = row.pop("task")
        if row["model"] != "Opus 4.7" or task(row) not in tasks:
            continue
        row.update(model=OPUS, agent=names[row["agent"]])
        total, used = 0, np.zeros(2, dtype=int)
        with gzip.open(graph_dir / (row["trace_id"] + ".gz")) as stream:
            for graph in orjson.loads(stream.read()):
                count, events, _ = hypothesis_counts(graph["nodes"], graph["edges"])
                total += count
                used += events
        row.update(hypotheses=total, interpreted=used[0], followup=used[1])
        records.append(row)

    expected = {(agent, t, j) for agent in LABELS for t in tasks for j in range(5)}
    actual = {(r["agent"], task(r), int(r["trial"])) for r in records}
    if actual != expected or len(records) != len(expected):
        raise ValueError("Missing or repeated scientist trials")
    return sorted(records, key=lambda r: (r["agent"], task(r), r["trial"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("graph_dir", type=Path)
    args = parser.parse_args()
    write_csv(
        DATA_DIR / "agent_scientist_hypotheses.csv",
        extract(args.review, args.graph_dir),
    )
