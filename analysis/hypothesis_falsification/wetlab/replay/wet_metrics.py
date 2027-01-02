"""Measure discrimination, prefix cost, and replay-verified WetLab reductions."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from analysis.hypothesis_falsification.trajectory import write_csv

from . import OUT
from .wet_replay import WORK, init_worker, mixtures, replay, setup, traces


def preparation_steps(events, informative):
    """Propose an ablation, keeping the producers of referenced inventory labels.

    This graph alone cannot establish equivalence. Removing a draw may change
    later volumes, so the shorter sequence needs counterfactual replay.
    """
    needed = set()
    keep = set(informative)
    for i in range(max(keep), 0, -1):
        event = events[i - 1]
        args = event.args
        outputs = set()
        if "test_label" in args:
            outputs.add(args["test_label"])
        if event.name == "filter_solution":
            outputs.update(
                args["label"] + suffix for suffix in ("_filtrate", "_precipitate")
            )
        if i in keep or outputs & needed:
            keep.add(i)
            needed -= outputs
            needed.update(
                v for k, v in args.items() if k.endswith("label") and k != "test_label"
            )
    return sorted(keep)


def stopping(events, used, divergences):
    """One-based step of the final elimination, plus a decision-batch sensitivity."""
    if not divergences or min(divergences) <= 0:
        return {}
    first = max(divergences)
    batch = events[first - 1].batch
    after = sum(e.batch > batch for e in events[first:])
    return {
        "first_unique": first,
        "post_calls": len(events) - first,
        "later_batch_calls": after,
        "post_fraction": round((len(events) - first) / len(events), 6),
        "post_sample_ml": used[-1] - used[first - 1],
        "post_sample_fraction": round(1 - used[first - 1] / used[-1], 6)
        if used[-1]
        else None,
    }


def verify(job):
    mixture, candidates = job
    initial = setup(mixture)
    results = {}
    for eid, events in candidates:
        target = mixture[0] == "target"
        diff, used, _ = replay(initial, events, target)
        results[eid] = (diff == 0 if target else diff > 0, used[-1] if used else None)
    return results


def assess(tid, records, panel, pool):
    mixtures_by_name = {m[0]: m for m in mixtures(tid)}
    if panel.keys() != mixtures_by_name.keys() or any(
        p["composition"] != mixtures_by_name[label][2] for label, p in panel.items()
    ):
        raise ValueError(f"{tid} has an incomplete or stale replay panel")
    target = panel["target"]["outcomes"]
    clear = {
        label: p["outcomes"]
        for label, p in panel.items()
        if label != "target" and p["status"] == "clear"
    }
    failed = sum(p["status"] == "solver_failure" for p in panel.values())
    if not clear or panel["target"]["status"] != "clear":
        raise ValueError(f"{tid} needs a valid target and at least one alternative")
    jobs = defaultdict(list)
    proposals = {}
    rows = []
    for row, events in records:
        eid = row["execution_id"]
        rows.append(row)
        row["alternatives"] = len(clear)
        if events is None:
            row["evidence"] = "unpaired"
            continue
        diff, used, issue = target[eid]
        if diff != 0:
            row.update(evidence="target_mismatch", issue=issue)
            continue
        row["sample_ml"] = used[-1] if used else 0
        steps = {k: results[eid][0] for k, results in clear.items()}
        survivors = [k for k, d in steps.items() if d == 0]
        unknown = failed + sum(d < 0 for d in steps.values())
        row.update(
            compatible_swaps=" | ".join(sorted(survivors)),
            unknown=unknown,
            evidence="ambiguous"
            if survivors
            else ("unresolved" if unknown else "unique"),
            tool_sequence=" ".join(e.name for e in events),
            cumulative_sample_ml=" ".join(f"{v:g}" for v in used),
        )
        if unknown:
            continue
        row["remaining_including_target"] = " ".join(
            str(1 + sum(d == 0 or d > i for d in steps.values()))
            for i in range(1, len(events) + 1)
        )
        row.update(stopping(events, used, list(steps.values())))
        if survivors or not row["passed"]:
            continue
        # The complete prefix is already a verified sufficient subset.
        first = row["first_unique"]
        row.update(
            retained_calls=first,
            retained_sample_ml=used[first - 1],
            retained_steps=" ".join(map(str, range(1, first + 1))),
            ablation="prefix",
        )
        keep = preparation_steps(events, steps.values())
        if len(keep) == first:
            continue
        proposals[eid] = keep
        shortened = [events[i - 1] for i in keep]
        jobs["target"].append((eid, shortened))
        removed = min(set(range(1, first + 1)) - set(keep))
        for label, step in steps.items():
            # A candidate already eliminated before the first deletion sees
            # exactly the same prefix. All remaining candidates are rerun.
            if step >= removed:
                jobs[label].append((eid, shortened))

    invalid = set()
    volumes = {}
    work = [(mixtures_by_name[label], seq) for label, seq in jobs.items()]
    for results in pool.map(verify, work):
        for eid, (ok, volume) in results.items():
            if not ok:
                invalid.add(eid)
            if volume is not None:
                volumes[eid] = volume
    for row in rows:
        eid = row["execution_id"]
        if eid in proposals and eid not in invalid:
            keep = proposals[eid]
            row.update(
                retained_calls=len(keep),
                retained_sample_ml=volumes[eid],
                retained_steps=" ".join(map(str, keep)),
                ablation="shortened",
            )
        elif eid in invalid:
            row["ablation"] = "prefix_after_failed_recheck"
        if "retained_calls" in row:
            row["removable_at_least"] = row["experiments"] - row["retained_calls"]
            row["efficiency_upper_bound"] = round(
                row["retained_calls"] / row["experiments"], 6
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    panels = defaultdict(dict)
    for path in sorted(WORK.glob("qualysis_*.json")):
        entry = json.loads(path.read_text())
        panel = panels[entry["task_id"]]
        if entry["label"] in panel:
            raise ValueError(f"Duplicate cache entry {path}")
        panel[entry["label"]] = entry
    rows, mixtures_table = [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
        for tid, records in traces().items():
            for label, p in panels[tid].items():
                mixtures_table.append(
                    {
                        "task_id": tid,
                        "substitution": label,
                        "status": p["status"],
                        "composition": json.dumps(p["composition"], sort_keys=True),
                    }
                )
            group = assess(tid, records, panels[tid], pool)
            print(  # noqa: T201 - command-line progress
                tid,
                sum(r.get("ablation") == "shortened" for r in group),
                "shortened",
                flush=True,
            )
            rows.extend(group)
    # The expanded panel reuses these first differences for the original mixtures.
    differences = [
        {"execution_id": eid, "substitution": label, "first_difference": result[0]}
        for panel in panels.values()
        for label, candidate in panel.items()
        if label != "target" and candidate["status"] == "clear"
        for eid, result in candidate["outcomes"].items()
    ]
    write_csv(OUT / "source_data/replay.csv", differences)
    write_csv(OUT / "wet_mixtures.csv", mixtures_table)
    write_csv(OUT / "wet_trials.csv", rows)


if __name__ == "__main__":
    main()
