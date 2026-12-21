"""Re-test last rivals and replay branches begun after panel discrimination."""

import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from analysis.hypothesis_falsification.trajectory import write_csv

from . import OUT
from .late_tests import direct_test
from .wet_replay import init_worker, mixtures, replay, setup, traces


def read(name):
    with (OUT / name).open() as f:
        yield from csv.DictReader(f)


def lineage(events, first, stocks):
    """Trace material by producer, including both outputs of a separation."""
    origins = {**{k: set() for k in stocks}, "sample": set()}
    steps = []
    for i, e in enumerate(events, 1):
        inputs = [
            v for k, v in e.args.items() if k.endswith("label") and k != "test_label"
        ]
        ancestors = set().union(*(origins[v] for v in inputs))
        if "test_label" in e.args:
            origins[e.args["test_label"]] = ancestors | {i}
        if e.name == "filter_solution" and "successfully filtered" in e.result:
            for suffix in ("_filtrate", "_precipitate"):
                origins[e.args["label"] + suffix] = ancestors | {i}
        if i > first:
            # Exclude chains using *any* product prepared at or before first.
            steps.append(
                {
                    "step": i,
                    "tool": e.name,
                    "arguments": json.dumps(e.args, sort_keys=True),
                    "observed": e.result.strip(),
                    "ancestors": " ".join(map(str, sorted(ancestors))),
                    "fresh": int(all(a > first for a in ancestors)),
                    "direct": int(direct_test(e, stocks) is not None),
                    "later_batch": int(e.batch > events[first - 1].batch),
                }
            )
    return steps


def follow(initial, events, first):
    """Continue after disagreement. Once an action fails, the remaining path is unknown."""
    from wetlab import tools

    sample, reagents = initial
    inventory = {**reagents, "sample": sample.clone()}
    result = []
    failed = ""
    for i, e in enumerate(events, 1):
        value = ""
        if not failed:
            try:
                value = str(
                    getattr(tools, e.name).execute(wetlab=inventory, **e.args)
                ).strip()
            except (
                RuntimeError,
                ValueError,
                ArithmeticError,
                KeyError,
                TypeError,
                AssertionError,
            ) as exc:
                failed = f"{i} {e.name} {type(exc).__name__}"
        if i <= first and (failed or (value != e.result.strip()) != (i == first)):
            raise ValueError(
                f"Original first discrepancy did not reproduce at {i} / {first} {failed}"
            )
        if i >= first:
            result.append(
                {
                    "step": i,
                    "predicted": value,
                    "issue": failed,
                    "different": "" if failed else int(value != e.result.strip()),
                }
            )
    return result


def run_job(job):
    mixture, group = job
    label = mixture[0]
    initial = setup(mixture)
    checks = []
    paths = []
    for base, events, first, used, fresh, rivals in group:
        last = label in rivals
        keys = {**base, "substitution": label, "last_rival": int(last)}
        if last:
            paths.extend({**keys, **x} for x in follow(initial, events, first))
        if label == "target" and replay(initial, events, True)[0] != 0:
            raise ValueError(base)
        if fresh:
            sample, reagents = initial
            raw = sample.clone()
            if used:
                _ = used * raw
            diff, _, issue = replay(
                (raw, reagents), [events[i - 1] for i in fresh], False
            )
            if label == "target" and diff != 0:
                raise ValueError(f"Fresh target mismatch {base} {diff} {issue}")
            checks.append(
                {
                    **keys,
                    "first_late_difference": fresh[diff - 1] if diff > 0 else diff,
                    "issue": issue if diff < 0 else "",
                }
            )
    return paths, checks


def main():
    from wetlab.env import REAGENTS_1

    (OUT / "extension").mkdir(parents=True, exist_ok=True)
    passing = {
        r["execution_id"]: r
        for r in read("wet_trials.csv")
        if r["passed"] == "1" and r["evidence"] == "unique" and int(r["post_calls"]) > 0
    }
    last = defaultdict(set)
    for r in read("source_data/replay.csv"):
        key = r["execution_id"]
        if key in passing and r["first_difference"] == passing[key]["first_unique"]:
            last[key].add(r["substitution"])
    clear = {
        (r["task_id"], r["substitution"])
        for r in read("wet_mixtures.csv")
        if r["status"] == "clear"
    }
    actions = []
    paths = []
    checks = []
    with ProcessPoolExecutor(max_workers=4, initializer=init_worker) as pool:
        for tid, records in traces().items():
            group = []
            for row, events in records:
                key = row["execution_id"]
                if key not in passing:
                    continue
                run = passing[key]
                first = int(run["first_unique"])
                assert last[key]
                assert len(events) == int(run["experiments"])
                info = lineage(events, first, REAGENTS_1)
                base = {"task_id": tid, "execution_id": key, "first_unique": first}
                actions.extend({**base, **x} for x in info)
                used = float(run["cumulative_sample_ml"].split()[first - 1])
                fresh = [x["step"] for x in info if x["fresh"]]
                group.append((base, events, first, used, fresh, last[key]))
            jobs = [
                (
                    m,
                    [
                        rec
                        for rec in group
                        if rec[4] or m[0] in rec[5] or m[0] == "target"
                    ],
                )
                for m in mixtures(tid)
                if (tid, m[0]) in clear
            ]
            for a, b in pool.map(run_job, jobs):
                paths.extend(a)
                checks.extend(b)
            print(tid, len(actions), len(paths), len(checks), flush=True)  # noqa: T201
    write_csv(OUT / "extension/late_actions.csv", actions)
    write_csv(OUT / "extension/last_rivals.csv", paths)
    write_csv(OUT / "extension/fresh_replay.csv", checks)


if __name__ == "__main__":
    main()
