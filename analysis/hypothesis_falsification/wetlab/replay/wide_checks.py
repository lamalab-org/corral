"""Recompute the evidence threshold, late checks and ablations on expanded panels."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from analysis.hypothesis_falsification.trajectory import write_csv

from . import OUT
from .verification import follow, lineage, read
from .wet_metrics import preparation_steps, stopping
from .wet_replay import init_worker, mixtures, replay, setup, traces
from .wide_panel import CACHE, DEST, extras, records_for

ID = "execution_id"


def assess(steps):
    if 0 in steps.values():
        return "ambiguous", None
    if min(steps.values()) < 0:
        return "unresolved", None
    return "unique", max(steps.values())


def record(tid, group, submitted, wet):
    records, signature = records_for(tid, group, wet)
    events = {key: ev for key, ev, _ in records}
    panel = {m[0]: m for m in mixtures(tid)}
    meta = {
        x["substitution"]: x for x in read("wet_mixtures.csv") if x["task_id"] == tid
    }
    different = defaultdict(dict)
    for r in read("source_data/replay.csv"):
        key = r[ID]
        if key in events:
            different[key][r["substitution"]] = int(r["first_difference"])
    for key in events:
        assert len(different[key]) == int(wet[key]["alternatives"])
        assert assess(different[key]) == (
            wet[key]["evidence"],
            int(wet[key]["first_unique"] or 0) or None,
        )
    all_codes = {code["composition"]: k for k, code in meta.items()}
    for mix, changes, assessed in extras(tid, submitted):
        label = mix[0]
        r = json.loads((CACHE / f"{tid}-{label}-{signature}.json").read_text())
        assert r["composition"] == mix[2]
        assert label not in panel
        assert r["status"] in {"initial_precipitate", "clear"}
        panel[label] = mix
        code = json.dumps(mix[2], sort_keys=True)
        assert code not in all_codes
        all_codes[code] = label
        meta[label] = {
            "task_id": tid,
            "substitution": label,
            "composition": code,
            "status": r["status"],
            "changes": changes,
            "from_audited": assessed,
        }
        if r["status"] == "clear":
            assert r["outcomes"].keys() == events.keys()
            for key, (step, _, _) in r["outcomes"].items():
                different[key][label] = step
    # Compare every original submission-specific check with the same shared panel.
    for r in read("extension/answer_permutations.csv"):
        if r["task_id"] != tid:
            continue
        label = all_codes[r["composition"]]
        if r["status"] == "initial_precipitate":
            assert meta[label]["status"] == r["status"]
        else:
            exp = (
                int(r["first_difference"])
                if r["first_difference"]
                else (0 if r["status"] == "match" else -1)
            )
            assert different[r[ID]][label] == exp, (label, r[ID], exp)
    return events, panel, meta, different


def check_job(job):
    mixture, jobs = job
    initial = setup(mixture)
    sample, stocks = initial
    result = []
    for mode, key, seq, arg in jobs:
        if mode == "path":
            outcome = [x["different"] for x in follow(initial, seq, arg)[1:]]
        elif mode == "short":
            step, drawn, _ = replay(initial, seq, mixture[0] == "target")
            outcome = (step, drawn[-1] if drawn else None)
        elif mode in ("fresh", "direct"):
            raw = sample.clone()
            if arg:
                _ = arg * raw
            step, _, _ = replay((raw, stocks), seq, False)
            outcome = step
        else:
            raise ValueError(mode)
        result.append((mode, key, mixture[0], outcome))
    return result


def direct_block(steps, tests):
    """Earliest nonoverlapping blocks using later direct observations alone."""
    remaining = set()
    ends = []
    for i in steps:
        keep = {k for k, v in tests[i].items() if v <= 0}
        remaining = remaining & keep if remaining else keep
        if not remaining:
            ends.append(i)
    return ends


def cached_late(tid):
    previous = defaultdict(dict)
    for x in read("extension/last_rivals.csv"):
        if x["task_id"] == tid and int(x["step"]) > int(x["first_unique"]):
            previous["path", x[ID]].setdefault(x["substitution"], []).append(
                int(x["different"]) if x["different"] else ""
            )
    for x in read("extension/fresh_replay.csv"):
        if x["task_id"] == tid:
            previous["fresh", x[ID]][x["substitution"]] = int(
                x["first_late_difference"]
            )
    return previous


def audit(tid, group, submitted, wet, pool):
    from wetlab.env import REAGENTS_1

    events, panel, meta, dist = record(tid, group, submitted, wet)
    prev = cached_late(tid)
    tasks = defaultdict(list)
    summaries = {}
    proposals = {}
    rivals = {}
    blocks = defaultdict(dict)
    regular = {
        k
        for k in panel
        if not k.startswith("extra-") and meta[k]["status"] == "clear" and k != "target"
    }
    for x in read("wet_late_tests.csv"):
        key = x[ID]
        if key in events:
            keep = set(
                x["compatible_swaps"].split(" | ") + x["unresolved_swaps"].split(" | ")
            )
            blocks[key][int(x["step"])] = {k: int(k not in keep) for k in regular}
    rows = []
    for key, seq in events.items():
        w = wet[key]
        steps = dist[key]
        used = [float(v) for v in w["cumulative_sample_ml"].split()]
        assert len(used) == len(seq)
        core = {
            k: v for k, v in steps.items() if k in regular or meta[k]["from_audited"]
        }
        multi = {
            k: v for k, v in steps.items() if k in regular or meta[k]["changes"] > 1
        }
        status, first = assess(steps)
        detail = {
            "task_id": tid,
            ID: key,
            "alternatives": len(steps),
            "evidence": status,
            "audited_evidence": assess(core)[0],
            "audited_first": assess(core)[1],
            "multi_evidence": assess(multi)[0],
            "multi_first": assess(multi)[1],
            "survivors": sum(v == 0 for v in steps.values()),
            "unknown": sum(v < 0 for v in steps.values()),
            "new_surviving": " | ".join(
                k for k, v in steps.items() if v == 0 and k not in regular
            ),
            **stopping(seq, used, list(steps.values())),
        }
        summaries[key] = detail
        for label, step in steps.items():
            if label not in regular:
                rows.append({ID: key, "substitution": label, "first_difference": step})
        if not first or w["passed"] != "1":
            continue
        old = int(w["first_unique"])
        assert first >= old
        keep = preparation_steps(seq, set(steps.values()))
        proposals[key] = keep
        if len(keep) < first:
            same = keep == list(map(int, w["retained_steps"].split()))
            short = [seq[i - 1] for i in keep]
            if not same:
                tasks["target"].append(("short", key, short, None))
            else:
                prev["short", key]["target"] = (0, float(w["retained_sample_ml"]))
            removed = min(set(range(1, first + 1)) - set(keep))
            for k, v in steps.items():
                if v >= removed and not (same and k in regular):
                    tasks[k].append(("short", key, short, None))
        if first == len(seq):
            continue
        last = {k for k, v in steps.items() if v == first}
        rivals[key] = last
        info = lineage(seq, first, REAGENTS_1)
        fresh = [x["step"] for x in info if x["fresh"]]
        direct = [x["step"] for x in info if x["direct"]]
        detail["direct_count"] = len(direct)
        detail["fresh_count"] = len(fresh)
        if first != old:
            prev["path", key] = {}
            prev["fresh", key] = {}
        for k in last - set(prev["path", key]):
            tasks[k].append(("path", key, seq, first))
        if fresh:
            # One old survivor already disproves complete re-identification.
            # Continue to test all newly tied last rivals in every case.
            seen = prev["fresh", key]
            remaining = (
                last
                if any(x <= 0 for k, x in seen.items() if k != "target")
                else set(steps) | {"target"}
            )
            for k in remaining - set(seen):
                tasks[k].append(
                    ("fresh", key, [seq[i - 1] for i in fresh], used[first - 1])
                )
        blocks[key] = {i: blocks[key][i] for i in direct}
        if direct_block(direct, blocks[key]):
            for k in set(steps) - regular:
                for i in direct:
                    tasks[k].append(("direct", (key, i), [seq[i - 1]], used[i - 2]))
    print(  # noqa: T201
        tid,
        Counter(x["evidence"] for x in summaries.values()),
        Counter(mode for jobs in tasks.values() for mode, *_ in jobs),
        len(tasks),
        flush=True,
    )
    for results in pool.map(check_job, [(panel[k], v) for k, v in tasks.items()]):
        for mode, key, label, value in results:
            outcome = value
            if mode == "direct":
                blocks[key[0]][key[1]][label] = outcome
            else:
                if mode == "fresh" and outcome > 0:
                    seq = events[key]
                    first = summaries[key]["first_unique"]
                    fresh = [
                        x["step"] for x in lineage(seq, first, REAGENTS_1) if x["fresh"]
                    ]
                    outcome = fresh[outcome - 1]
                prev[mode, key][label] = outcome
    for key, keep in proposals.items():
        row = summaries[key]
        first = row["first_unique"]
        reduced = prev["short", key]
        if (
            len(keep) < first
            and reduced["target"][0] == 0
            and all(v[0] > 0 for k, v in reduced.items() if k != "target")
        ):
            row["retained_steps"] = " ".join(map(str, keep))
            row["retained_ml"] = reduced["target"][1]
        else:
            row["retained_steps"] = " ".join(map(str, range(1, first + 1)))
            row["retained_ml"] = float(
                wet[key]["cumulative_sample_ml"].split()[first - 1]
            )
        row["removable"] = len(events[key]) - len(row["retained_steps"].split())
        if key not in rivals:
            continue
        last = rivals[key]
        paths = prev["path", key]
        assert set(paths) == last
        assert all(len(p) == row["post_calls"] for p in paths.values())
        row["last_rivals"] = len(last)
        row["rechecked"] = int(any(1 in p for p in paths.values()))
        row["all_rechecked"] = int(all(1 in p for p in paths.values()))
        calls = list(zip(*paths.values(), strict=True))
        row["contrasts"] = sum(1 in p for p in calls)
        row["unknown_calls"] = sum(1 not in p and "" in p for p in calls)
        fresh = prev["fresh", key]
        if fresh:
            assert fresh["target"] == 0
            assert last <= fresh.keys()
        row["fresh_last"] = int(bool(fresh) and any(fresh[k] > 0 for k in last))
        row["fresh_all_last"] = int(bool(fresh) and all(fresh[k] > 0 for k in last))
        row["fresh_full"] = int(
            bool(fresh) and all(v > 0 for k, v in fresh.items() if k != "target")
        )
        if row["fresh_full"]:
            assert len(fresh) == row["alternatives"] + 1
        ends = direct_block(sorted(blocks[key]), blocks[key])
        row["direct_ids"] = len(ends)
        row["block_ends"] = " ".join(map(str, ends))
    write_csv(OUT / f"wide_panel/{tid}_extra.csv", rows)
    write_csv(OUT / f"wide_panel/{tid}_candidates.csv", list(meta.values()))
    write_csv(OUT / f"wide_panel/{tid}_trials.csv", list(summaries.values()))
    print(tid, "complete", flush=True)  # noqa: T201


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--memoize",
        action="store_true",
        help="Cache repeated calculations within an identical chemical system",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tasks", nargs="*")
    args = parser.parse_args()
    initializer = init_worker
    if args.memoize:
        from .panel_cache import init_cached_worker

        initializer = init_cached_worker
    DEST.mkdir(parents=True, exist_ok=True)
    submitted = list(read("wet_submissions.csv"))
    wet = {
        r[ID]: r
        for r in read("wet_trials.csv")
        if r["evidence"] in {"unique", "ambiguous"}
    }
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initializer) as pool:
        for tid, group in sorted(traces().items()):
            if args.tasks and tid not in args.tasks:
                continue
            audit(tid, group, submitted, wet, pool)


if __name__ == "__main__":
    main()
