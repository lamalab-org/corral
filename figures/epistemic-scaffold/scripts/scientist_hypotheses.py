"""Reduce every released Opus 4.7 scientist component graph within its own trial."""

import sources as s
from scientist_baselines import LABELS, OPUS


def extract():
    records = []
    for row in s.release.mini_trials():
        if row["agent"] not in LABELS:
            continue
        if row["model"] != OPUS:
            raise ValueError("Unexpected scientist model")
        count, used, _ = s.graph_measures()[row["trace_id"]]
        record = {k: row[k] for k in ("trace_id", *s.release.KEY)}
        records.append(
            dict(record, hypotheses=count, interpreted=used[0], followup=used[1])
        )
    if len(records) != 540:
        raise ValueError("Expected 270 trials for each scientist scaffold")
    return records


if __name__ == "__main__":
    from agent_data import write_csv

    write_csv(s.DATA_DIR / "agent_scientist_hypotheses.csv", extract())
