"""Replay direct tests of the original sample after the first unique match."""

import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from analysis.hypothesis_falsification.trajectory import write_csv

from . import OUT
from .wet_replay import init_worker, mixtures, replay, setup, traces


def direct_test(event, stocks):
    """Keep only actions without a dependency on an experimental product."""
    args = event.args
    if event.name in {"checkout_color", "perform_flame_test", "measure_pH"}:
        return event.name if args["label"] == "sample" else None
    if event.name in {"mix_two_solutions", "add_a_solution"}:
        labels = [args["sol1_label"], args["sol2_label"]]
        if labels.count("sample") == 1:
            labels.remove("sample")
            if labels[0] in stocks:
                return labels[0]
    return None


def run_tests(job):
    mixture, events = job
    sample, reagents = setup(mixture)
    outcomes = []
    for event, previous_ml in events:
        raw = sample.clone()
        if previous_ml:
            # Draw down to the actual volume still available at this step.
            _ = previous_ml * raw
        diff, _, issue = replay((raw, reagents), [event], False)
        if mixture[0] == "target" and diff != 0:
            raise ValueError(f"Original test did not reproduce: {event.name} {issue}")
        outcomes.append(diff)
    return mixture[0], outcomes


def main():
    from wetlab.env import REAGENTS_1

    with (OUT / "wet_trials.csv").open() as f:
        resolved = {
            r["execution_id"]: r
            for r in csv.DictReader(f)
            if r["passed"] == "1" and r["evidence"] == "unique"
        }
    with (OUT / "wet_mixtures.csv").open() as f:
        clear = {
            (r["task_id"], r["substitution"])
            for r in csv.DictReader(f)
            if r["status"] == "clear"
        }
    rows = []
    with ProcessPoolExecutor(max_workers=4, initializer=init_worker) as pool:
        for tid, group in traces().items():
            tests = []
            details = []
            for record, events in group:
                eid = record["execution_id"]
                if eid not in resolved:
                    continue
                trial = resolved[eid]
                first = int(trial["first_unique"])
                used = [0, *map(float, trial["cumulative_sample_ml"].split())]
                if len(events) != int(trial["experiments"]):
                    raise ValueError(eid)
                for step, event in enumerate(events[first:], first + 1):
                    kind = direct_test(event, REAGENTS_1)
                    if kind is None:
                        continue
                    tests.append((event, used[step - 1]))
                    details.append(
                        {
                            "task_id": tid,
                            "execution_id": eid,
                            "step": step,
                            "after": step - first,
                            "test": kind,
                            "tool": event.name,
                            "arguments": json.dumps(event.args, sort_keys=True),
                            "observed": event.result.strip(),
                            "prior_sample_used_ml": used[step - 1],
                        }
                    )
            if not tests:
                continue
            jobs = [(m, tests) for m in mixtures(tid) if (tid, m[0]) in clear]
            outcomes = dict(pool.map(run_tests, jobs))
            outcomes.pop("target")
            remaining = defaultdict(set(outcomes).copy)
            for i, detail in enumerate(details):
                eid = detail["execution_id"]
                if len(outcomes) != int(resolved[eid]["alternatives"]):
                    raise ValueError(f"Missing panel member for {tid}")
                matches = {k for k, v in outcomes.items() if v[i] == 0}
                unknown = {k for k, v in outcomes.items() if v[i] < 0}
                remaining[eid].intersection_update(matches | unknown)
                rows.append(
                    {
                        **detail,
                        "alternatives": len(outcomes),
                        "matching_alternatives": len(matches),
                        "unresolved": len(unknown),
                        "remaining_after_direct_tests": len(remaining[eid]),
                        "compatible_swaps": " | ".join(sorted(matches)),
                        "unresolved_swaps": " | ".join(sorted(unknown)),
                    }
                )
            print(tid, len(tests), "direct tests", flush=True)  # noqa: T201
    write_csv(OUT / "wet_late_tests.csv", rows)


if __name__ == "__main__":
    main()
