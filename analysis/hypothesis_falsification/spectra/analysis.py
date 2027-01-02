"""Replay observed spectra against a fixed task-specific panel."""

import csv
import re
from collections import defaultdict
from functools import lru_cache

import pandas as pd
from analysis.hypothesis_falsification.evidence import profile, save_tables

from . import DATA

MODES = ("ms", "h", "c")


def read(name):
    with (DATA / f"{name}.csv").open() as f:
        yield from csv.DictReader(f)


@lru_cache(None)
def shifts(mode, text):
    if mode == "h":
        v = re.findall(r"(-?\d+\.\d+)\s*\(", text)
        if len(v) != text.count("("):
            return ()
    else:
        v = text.removeprefix("Deltas:").split(",")
    try:
        return tuple(sorted(map(float, v)))
    except ValueError:
        return ()


def compare(mode, target, test, coarse=False):
    if not test:
        return "unknown"
    if test == target:
        return "match"
    if not coarse or mode == "ms":
        return "different"
    a, b = shifts(mode, target), shifts(mode, test)
    if not a or not b:
        return "unknown"
    margin = 0.1 if mode == "h" else 1.0
    return (
        "match"
        if len(a) == len(b)
        and all(abs(x - y) <= margin + 1e-8 for x, y in zip(a, b, strict=True))
        else "different"
    )


def differences(panel, target, coarse):
    return {
        k: {mode: compare(mode, target[mode], c[mode], coarse) for mode in MODES}
        for k, c in panel.items()
    }


def discriminate(seq):
    return set().union(*(e["reject"] for e in seq))


def self_checks():
    """Compare the submitted molecule's own simulation with prior sample measurements."""
    runs = pd.read_csv(DATA / "runs.csv", keep_default_na=False)
    obs = pd.read_csv(DATA / "observations.csv")
    predictions = pd.read_csv(DATA / "prediction_sources.csv")
    table = predictions.merge(
        runs[["execution_id", "answer", "passed"]], on="execution_id", validate="m:1"
    )
    table = table[table.smiles == table.answer].merge(
        obs, on=["execution_id", "mode"], suffixes=("_prediction", "_sample")
    )
    table = table[table.batch_prediction > table.batch_sample].copy()
    table["conflict"] = table.prediction != table["observed"]
    table["loose_conflict"] = [
        compare(r.mode, r.observed, r.prediction, True) for r in table.itertuples()
    ]
    table.to_csv(DATA / "self_checks.csv", index=False)


def audit():
    samples = defaultdict(list)
    for x in read("observations"):
        samples[x["execution_id"]].append(x)
    panels = defaultdict(dict)
    for c in read("candidates"):
        panels[c["task_id"]][int(c["candidate"])] = c
    inputs = list(read("runs"))
    results = []
    replay = []
    comparisons = []
    for tid, panel in panels.items():
        (target,) = [c for c in panel.values() if "target" in c["source"]]
        ids = {c["smiles"]: k for k, c in panel.items()}
        rivals = set(panel) - {ids[target["smiles"]]}
        complete = {k for k in rivals if all(panel[k][mode] for mode in MODES)}
        exact = differences(panel, target, False)
        coarse = differences(panel, target, True)
        comparisons.extend(
            dict(
                task_id=tid,
                candidate=k,
                **exact[k],
                **{"loose_" + m: v for m, v in coarse[k].items()},
            )
            for k in sorted(rivals)
        )
        for name, all_ids, tests in [
            ("full", rivals, exact),
            ("complete", complete, exact),
            ("loose_shifts", rivals, coarse),
            (
                "submitted",
                {k for k in rivals if "submitted" in panel[k]["source"]},
                exact,
            ),
            ("valid_answers", rivals, exact),
            ("scored_only", rivals, exact),
            ("decision_batches", rivals, exact),
        ]:
            drop = {
                m: {k for k in all_ids if tests[k][m] == "different"} for m in MODES
            }
            missing = {
                m: {k for k in all_ids if tests[k][m] == "unknown"} for m in MODES
            }
            for run in inputs:
                if run["task_id"] != tid:
                    continue
                eid = run["execution_id"]
                row = {
                    k: run[k]
                    for k in ("execution_id", "task_id", "level", "agent", "model")
                }
                row.update(
                    analysis=name,
                    passed=int(run["passed"]),
                    submitted=int(run["submitted"]),
                    comparison="not_applicable",
                )
                results.append(row)
                answer = ids.get(run["answer"])
                row["submitted_candidate"] = answer
                if run["trace"] == "unpaired":
                    row.update(evidence="unpaired")
                    continue
                if name == "valid_answers" and row["submitted"] and answer is None:
                    row.update(evidence="unparseable")
                    continue
                seq = []
                unavailable = set()
                for x in samples[eid]:
                    mode = x["mode"]
                    if mode not in MODES and name == "scored_only":
                        continue
                    if mode in MODES:
                        assert x["observed"] == target[mode]
                        unavailable |= missing[mode]
                    item = {
                        "mode": mode,
                        "batch": int(x["batch"]),
                        "reject": drop.get(mode, set()),
                    }
                    if (
                        name == "decision_batches"
                        and seq
                        and seq[-1]["batch"] == item["batch"]
                    ):
                        seq[-1]["reject"] = seq[-1]["reject"] | item["reject"]
                        seq[-1]["mode"] += "+" + mode
                    else:
                        seq.append(item)
                info, first = profile(seq, all_ids, discriminate, unavailable)
                row.update(info)
                row["sequence"] = " ".join(e["mode"] for e in seq)
                if info.get("post_calls", 0):
                    end = info["first_unique"]
                    later = [e for e in seq[end:] if e["batch"] > seq[end - 1]["batch"]]
                    row["later_unscored"] = sum(
                        e["mode"] not in MODES for e in seq[end:]
                    )
                    row["fresh_later_batch"] = int(discriminate(later) == all_ids)
                if row["submitted"] and not row["passed"]:
                    if answer is None:
                        row["comparison"] = "unparseable"
                    elif answer not in all_ids:
                        row["comparison"] = "outside"
                    elif answer in first:
                        row["comparison"] = "conflict"
                    elif answer in unavailable:
                        row["comparison"] = "unknown"
                    else:
                        row["comparison"] = "compatible"
                if name == "full":
                    replay.extend(
                        (eid, k, first.get(k, -1 if k in unavailable else 0))
                        for k in sorted(all_ids)
                    )
    pd.DataFrame(comparisons).to_csv(DATA / "comparisons.csv", index=False)
    pd.DataFrame(
        replay, columns=["execution_id", "candidate", "first_difference"]
    ).to_csv(
        DATA / "replay.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    save_tables(results, DATA, "full")
    self_checks()


if __name__ == "__main__":
    audit()
