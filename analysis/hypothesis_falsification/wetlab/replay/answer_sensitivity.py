"""Test actual wrong answers with all assignments of the task concentration multiset."""

import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations

from analysis.hypothesis_falsification.trajectory import write_csv

from . import OUT
from .submissions import by_id, classify
from .wet_replay import init_worker, mixtures, run_mixture, traces


def assignments(ions, original):
    """Deduplicate concentration permutations and balance nitrate at fixed acid."""
    source = sorted(k for k in original if k not in {"NO3-", "H+"})
    assert len(ions) == len(source) == len(set(ions))
    for amounts in sorted(set(permutations(original[k] for k in source))):
        composition = dict(zip(sorted(ions), amounts, strict=True))
        if "H+" in original:
            composition["H+"] = original["H+"]
        composition["NO3-"] = round(
            sum(v * int(k.split("+")[1] or "1") for k, v in composition.items()), 12
        )
        yield composition


def status(counts):
    if counts["match"]:
        return "compatible"
    if counts["solver_failure"] or counts["unresolved"]:
        return "unresolved"
    if counts["different"]:
        return "conflict"
    return "no_clear_start"


def make_jobs():
    from wetlab.tools import CATIONS

    sub = by_id(OUT / "wet_submissions.csv")
    grouped = defaultdict(list)
    inputs = {}
    for tid, records in traces().items():
        panel = list(mixtures(tid))
        _, vol, orig, _ = panel[0]
        target = set(orig) & set(CATIONS)
        nominal = {m[0]: m for m in panel}
        for row, events in records:
            eid = row["execution_id"]
            s = sub[eid]
            if (
                s["passed"] == "1"
                or s["submitted"] != "1"
                or s["evidence"] not in {"unique", "ambiguous"}
            ):
                continue
            raw = s["answer"]
            unquoted = raw[1:-1] if raw.startswith("'") and raw.endswith("'") else raw
            ions = tuple(sorted(x.strip() for x in unquoted.split(",")))
            assert set(ions) <= set(CATIONS)
            assert events is not None
            changes = len(target - set(ions))
            assert (changes == 1) == bool(s["substitution"] or unquoted != raw)
            names = {
                "Hg2+2": "Hg(+1)",
                "Hg+2": "Hg(+2)",
                "NH4+": "N",
                "Fe+2": "Fe(+2)",
                "Fe+3": "Fe(+3)",
            }
            elements = " ".join(names.get(k, k.split("+")[0]) for k in ions)
            for i, comp in enumerate(assignments(ions, orig), 1):
                key = tid, ions, i, unquoted != raw
                exact = (
                    bool(s["substitution"]) and nominal[s["substitution"]][2] == comp
                )
                # Preserve the original simulator element ordering for the baseline.
                mixture = (
                    nominal[s["substitution"]]
                    if exact
                    else ("permutation", vol, comp, elements)
                )
                inputs[key] = (tid, mixture, changes, exact)
                grouped[key].append((row, events))
    return [(inputs[k], v) for k, v in grouped.items()], sub


def main():
    (OUT / "extension").mkdir(parents=True, exist_ok=True)
    jobs, sub = make_jobs()
    counts = defaultdict(Counter)
    details = []
    checked = set()
    with ProcessPoolExecutor(max_workers=4, initializer=init_worker) as pool:
        results = pool.map(run_mixture, [(tid, m, rs) for (tid, m, _, _), rs in jobs])
        for ((tid, m, changes, exact), rs), result in zip(jobs, results, strict=True):
            for row, events in rs:
                key = row["execution_id"]
                outcome, step = classify(result, key)
                if exact:
                    assert sub[key]["comparison"] == outcome, (
                        key,
                        outcome,
                        sub[key]["comparison"],
                    )
                    assert (sub[key]["first_difference"] or "") == str(step or "")
                    checked.add(key)
                counts[key][outcome] += 1
                details.append(
                    dict(
                        execution_id=key,
                        task_id=tid,
                        replacements=changes,
                        composition=json.dumps(m[2], sort_keys=True),
                        baseline=int(exact),
                        status=outcome,
                        first_difference=step,
                        tool=events[step - 1].name if step else "",
                        **result["differences"].get(key, {}),
                    )
                )
    summary = []
    for key, c in counts.items():
        s = sub[key]
        assert bool(s["substitution"]) == (key in checked)
        summary.append(
            dict(
                execution_id=key,
                task_id=s["task_id"],
                answer=s["answer"],
                comparison=s["comparison"],
                unquoted=int(s["answer"].startswith("'")),
                expanded=status(c),
                assignments=c.total(),
                **{
                    k: c[k]
                    for k in (
                        "match",
                        "different",
                        "initial_precipitate",
                        "unresolved",
                        "solver_failure",
                    )
                },
            )
        )
    write_csv(OUT / "extension/answer_permutations.csv", details)
    write_csv(OUT / "extension/answer_results.csv", summary)
    print(len(details), len(checked), Counter(r["expanded"] for r in summary))  # noqa: T201


if __name__ == "__main__":
    main()
