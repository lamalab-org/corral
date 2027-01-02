"""Cross every Mini v2 WetLab trace with the same task-specific expanded panel."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from time import monotonic

from analysis.hypothesis_falsification.trajectory import ROOT

from . import OUT
from .answer_sensitivity import assignments
from .verification import read
from .wet_replay import init_worker, mixtures, replay, setup, traces

DEST = OUT / "wide_panel"
CACHE = ROOT / ".corral/scientific-efficiency/wide_panel"
SYMBOLS = {
    "Hg2+2": "Hg(+1)",
    "Hg+2": "Hg(+2)",
    "NH4+": "N",
    "Fe+2": "Fe(+2)",
    "Fe+3": "Fe(+3)",
}


def answer_set(raw):
    if raw.startswith("'") and raw.endswith("'"):
        raw = raw[1:-1]
    return tuple(sorted(x.strip() for x in raw.split(",")))


def extras(tid, submissions):
    from wetlab.tools import CATIONS

    base = list(mixtures(tid))
    _, vol, orig, _ = base[0]
    target = set(orig) & set(CATIONS)
    observed = {
        answer_set(row["answer"])
        for row in submissions
        if row["task_id"] == tid and row["submitted"] == "1" and row["passed"] == "0"
    }
    assessed = {
        answer_set(row["answer"])
        for row in submissions
        if row["task_id"] == tid
        and row["submitted"] == "1"
        and row["passed"] == "0"
        and row["evidence"] in {"unique", "ambiguous"}
    }
    original = {json.dumps(x[2], sort_keys=True) for x in base}
    seen = set()
    for ions in sorted(observed):
        assert len(ions) == len(target) == len(set(ions))
        assert set(ions) <= set(CATIONS)
        assert set(ions) != target
        elements = " ".join(SYMBOLS.get(k, k.split("+")[0]) for k in ions)
        for comp in assignments(ions, orig):
            code = json.dumps(comp, sort_keys=True)
            if code in original:
                continue
            assert code not in seen
            seen.add(code)
            key = "extra-" + hashlib.sha256(code.encode()).hexdigest()[:16]
            yield (
                (key, vol, comp, elements),
                len(target - set(ions)),
                int(ions in assessed),
            )


def quick_prefix(events):
    # Reuse a first discrepancy only for identical initial actions including
    # their observed strings. The output name of a final mix is immaterial.
    result = []
    for e in events:
        if e.name not in {
            "measure_pH",
            "checkout_color",
            "perform_flame_test",
            "mix_two_solutions",
        }:
            break
        args = {k: v for k, v in e.args.items() if k != "test_label"}
        result.append((e.name, json.dumps(args, sort_keys=True), e.result.strip()))
        if e.name == "mix_two_solutions":
            break
    return tuple(result)


def run(job):
    from wetlab.engine import NotEquilibratedError

    tid, mix, changes, audited, records, signature = job
    path = CACHE / f"{tid}-{mix[0]}-{signature}.json"
    if path.exists():
        return
    try:
        initial = setup(mix)
    except NotEquilibratedError:
        state = "solver_failure"
    else:
        state = "initial_precipitate" if initial is None else "clear"
    result = {
        "task_id": tid,
        "label": mix[0],
        "status": state,
        "composition": mix[2],
        "changes": changes,
        "audited": audited,
        "outcomes": {},
    }
    if state == "clear":
        cache = {}
        for eid, events, pre in records:
            hit = next(
                (cache[pre[:i]] for i in range(1, len(pre) + 1) if pre[:i] in cache),
                None,
            )
            if hit is None:
                detail = {}
                step, _, issue = replay(initial, events, False, detail)
                hit = (step, issue, detail.get("predicted", ""))
                if 0 < step <= len(pre):
                    cache[pre[:step]] = hit
            result["outcomes"][eid] = hit
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    tmp.replace(path)


def records_for(tid, group, used):
    records = [
        (r["execution_id"], events, quick_prefix(events))
        for r, events in group
        if r["execution_id"] in used
    ]
    assert len(records) == sum(
        r["task_id"] == tid and r["evidence"] in {"unique", "ambiguous"}
        for r in used.values()
    )
    signature = hashlib.sha256(repr(records).encode()).hexdigest()[:12]
    return records, signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--memoize",
        action="store_true",
        help="Cache repeated calculations within an identical chemical system",
    )
    parser.add_argument("--workers", type=int, default=5)
    options = parser.parse_args()
    initializer = init_worker
    if options.memoize:
        from .panel_cache import init_cached_worker

        initializer = init_cached_worker
    CACHE.mkdir(parents=True, exist_ok=True)
    DEST.mkdir(parents=True, exist_ok=True)
    submitted = list(read("wet_submissions.csv"))
    used = {
        r["execution_id"]: r
        for r in submitted
        if r["evidence"] in {"unique", "ambiguous"}
    }
    groups = traces()
    start = monotonic()
    with ProcessPoolExecutor(
        max_workers=options.workers, initializer=initializer
    ) as pool:
        for tid, group in sorted(groups.items()):
            records, signature = records_for(tid, group, used)
            jobs = [(tid, *x, records, signature) for x in extras(tid, submitted)]
            print(tid, len(jobs), signature, "start", flush=True)  # noqa: T201
            for i, _ in enumerate(
                pool.map(run, jobs, buffersize=options.workers * 3), 1
            ):
                if i % 20 == 0 or i == len(jobs):
                    print(tid, i, len(jobs), round(monotonic() - start, 1), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
