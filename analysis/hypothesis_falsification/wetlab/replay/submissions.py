"""Compare the cations actually submitted with the recorded WetLab observations."""

import csv
from collections import Counter

from analysis.hypothesis_falsification.trajectory import ROOT, trials, write_csv

from . import OUT
from .wet_replay import mixtures


def classify(result, eid):
    if result["status"] != "clear":
        return result["status"], None
    step = result["outcomes"][eid][0]
    if step < 0:
        return "unresolved", None
    if step == 0:
        return "match", None
    return "different", step


def by_id(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    data = {r["execution_id"]: r for r in rows}
    if len(data) != len(rows):
        raise ValueError(f"Duplicate execution ID in {path}")
    return data


def collect():
    wet = by_id(OUT / "wet_trials.csv")
    index = by_id(ROOT / "reports/wetlab/mini-v2/trials.csv")
    rows, panels = {}, {}
    # Reuse the initial substitution replays. The per-answer stage below
    # independently checks those assignments while testing every permutation.
    with (OUT / "source_data/replay.csv").open() as f:
        differences = {
            (r["execution_id"], r["substitution"]): int(r["first_difference"])
            for r in csv.DictReader(f)
        }
    with (OUT / "wet_mixtures.csv").open() as f:
        conditions = {
            (r["task_id"], r["substitution"]): r["status"] for r in csv.DictReader(f)
        }
    for row, trial in trials("wetlab"):
        eid, tid = row["execution_id"], row["task_id"]
        record = wet[eid]
        if any(
            str(row[k]) != record[k]
            for k in ("task_id", "agent", "model", "trial", "passed")
        ):
            raise ValueError(f"Stale replay for {eid}")
        if tid not in panels:
            panels[tid] = {frozenset(m[2]) - {"H+", "NO3-"}: m for m in mixtures(tid)}
        answer = (trial.get("output") or {}).get("answer")
        accepted = sum(
            m.get("content") == "answer accepted"
            for m in trial["messages"]
            if m["role"] == "tool" and m.get("name") == "submit_answer"
        )
        if accepted != int(bool(answer)) or bool(index[eid]["error"]) == bool(answer):
            raise ValueError(f"Check accepted submission and error fields for {eid}")
        ions = frozenset(x.strip() for x in answer.split(",")) if answer else None
        mix = panels[tid].get(ions)
        if bool(row["passed"]) != bool(mix and mix[0] == "target"):
            raise ValueError(f"Answer and score disagree for {eid}")
        row.update(
            evidence=record["evidence"],
            answer=answer,
            submitted=accepted,
            substitution=mix[0] if mix else None,
        )
        rows[eid] = row
        if record["evidence"] not in {"unique", "ambiguous"}:
            row["comparison"] = "excluded"
        elif not answer:
            row["comparison"] = "no_answer"
        elif row["passed"]:
            row["comparison"] = "correct"
        elif not mix:
            row["comparison"] = "outside_panel"
        else:
            state = conditions[tid, mix[0]]
            if state != "clear":
                row["comparison"] = state
                continue
            step = differences[eid, mix[0]]
            row["comparison"] = (
                "match" if step == 0 else ("different" if step > 0 else "unresolved")
            )
            if step > 0:
                row["first_difference"] = step
    if rows.keys() != wet.keys() or rows.keys() != index.keys():
        raise ValueError("Inconsistent trial coverage")
    return rows


def main():
    rows = collect()
    write_csv(OUT / "wet_submissions.csv", list(rows.values()))
    print(Counter(r["comparison"] for r in rows.values()))  # noqa: T201


if __name__ == "__main__":
    main()
