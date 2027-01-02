"""Replay observed WetLab experiments against a one-cation substitution panel."""

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from analysis.hypothesis_falsification.trajectory import ROOT, timeline, trials

WORK = Path(
    os.environ.get("CORRAL_PILOT_REPLAY", ROOT / ".corral/scientific-efficiency/replay")
)
EXPERIMENTS = {
    "checkout_color",
    "perform_flame_test",
    "measure_pH",
    "filter_solution",
    "mix_two_solutions",
    "add_a_solution",
    "add_precipitate_to_solution",
}


def traces():
    groups = defaultdict(list)
    for row, trial in trials("wetlab"):
        events = timeline(trial, EXPERIMENTS)
        if events is None:
            row["trace"] = "unpaired"
        else:
            row["trace"] = "ordered"
            row["failed_calls"] = sum(not e.ok for e in events)
            events = [e for e in events if e.ok]
            row["experiments"] = len(events)
        groups[row["task_id"]].append((row, events))
    return groups


def mixtures(tid):
    from wetlab.tools import CATIONS

    _, level, number = tid.split("_")
    path = (
        ROOT
        / f"tasks/wetlab/wetlab/tasks_json/level_{level[-1]}/task_{int(number)}.json"
    )
    task = json.loads(path.read_text())[0]
    (sample,) = task["input"]["samples"]
    original = sample["composition"]
    ions = [ion for ion in original if ion in CATIONS]
    if (
        task["id"] != tid
        or task["input"]["reagent_set"] != "R1"
        or set(original) - set(ions) - {"H+", "NO3-"}
        or set(ions) != set(task["output"][0]["target"].split(", "))
    ):
        raise ValueError(f"Unexpected WetLab task {tid}")
    yield "target", sample["vol"], original, task["input"]["sys"]

    symbols = {
        "Hg2+2": "Hg(+1)",
        "Hg+2": "Hg(+2)",
        "NH4+": "N",
        "Fe+2": "Fe(+2)",
        "Fe+3": "Fe(+3)",
    }
    for old in ions:
        for new in CATIONS:
            if new in ions:
                continue
            composition = dict(original)
            composition[new] = composition.pop(old)
            # Keep starting molarity and added acid fixed. Equilibrium pH can change.
            composition["NO3-"] = round(
                sum(
                    value * int(key.split("+")[1] or "1")
                    for key, value in composition.items()
                    if "+" in key
                ),
                12,
            )
            elements = " ".join(
                symbols.get(i, i.split("+")[0]) for i in composition if i in CATIONS
            )
            yield f"{old} -> {new}", sample["vol"], composition, elements


def init_worker():
    # Cache only the pure hex -> colour-name mapping in this worker.
    from wetlab import engine

    engine.closest_color_names = lru_cache(maxsize=16384)(engine.closest_color_names)


def setup(mixture):
    from wetlab.engine import ChemicalSystemSpec, WetlabEngine
    from wetlab.env import REAGENTS_1, SYS_1

    _, volume, composition, elements = mixture
    engine = WetlabEngine(ChemicalSystemSpec(elements=f"{SYS_1} {elements}"))
    sample = engine.solution(
        composition=composition, volume=volume, description="unknown"
    )
    if abs(sample.state.charge()) > 1e-10:
        raise ValueError(f"Unbalanced {composition}")
    sample.equilibrate()
    if sample.has_precipitate:
        return None
    return sample, {k: r.clone(engine=engine) for k, r in REAGENTS_1.items()}


def replay(initial, events, target, discrepancy=None):
    """Return first divergence, or 0 for an exact match and -1 for an unknown."""
    from wetlab import tools

    sample, reagents = initial
    # Stock reagents are immutable on draw. Mutable products are local to one trial.
    inventory = {**reagents, "sample": sample.clone()}
    used = []
    for step, event in enumerate(events, 1):
        try:
            if event.name not in EXPERIMENTS:
                raise ValueError(event.name)
            value = getattr(tools, event.name).execute(wetlab=inventory, **event.args)
        except (
            RuntimeError,
            ValueError,
            ArithmeticError,
            KeyError,
            TypeError,
            AssertionError,
        ) as exc:
            return -1, used, f"{step} {event.name} {type(exc).__name__}"
        if str(value).strip() != event.result.strip():
            if discrepancy is not None:
                discrepancy.update(
                    observed=event.result.strip(), predicted=str(value).strip()
                )
            return step, used, f"{step} {event.name} mismatch"
        if target:
            used.append(sample.volume - inventory["sample"].volume)
    return 0, used, ""


def run_mixture(job):
    from wetlab.engine import NotEquilibratedError

    tid, mixture, records = job
    label = mixture[0]
    result = {
        "task_id": tid,
        "label": label,
        "composition": mixture[2],
        "status": "clear",
        "outcomes": {},
        "differences": {},
    }
    try:
        initial = setup(mixture)
    except NotEquilibratedError:
        result["status"] = "solver_failure"
    else:
        if initial is None:
            result["status"] = "initial_precipitate"
        else:
            for row, events in records:
                if events is not None:
                    eid = row["execution_id"]
                    difference = {}
                    result["outcomes"][eid] = replay(
                        initial, events, label == "target", difference
                    )
                    if difference:
                        result["differences"][eid] = difference
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    groups = traces()
    WORK.mkdir(exist_ok=True, parents=True)
    jobs = [
        (tid, mix, records) for tid, records in groups.items() for mix in mixtures(tid)
    ]
    jobs.sort(key=lambda job: job[1][0] != "target")
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
        for i, result in enumerate(pool.map(run_mixture, jobs)):
            tid = result["task_id"]
            (WORK / f"{tid}_{i:03}.json").write_text(json.dumps(result))
            if i < len(groups) or i % 20 == 0:
                matches = sum(v[0] == 0 for v in result["outcomes"].values())
                print(  # noqa: T201 - command-line progress
                    f"{i + 1}/{len(jobs)} {tid} {result['label']} {result['status']} {matches} matches",
                    flush=True,
                )


if __name__ == "__main__":
    main()
