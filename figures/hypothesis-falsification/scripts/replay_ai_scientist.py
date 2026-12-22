"""Reconstruct the two S8 measures from AI Scientist's timestamped tool records.

Use the main figure's frozen panels and replay code. From the Corral checkout:
    src=$(mktemp -d)
    git archive 8bc4ad33ee analysis/hypothesis_falsification | tar -xf - -C "$src"
    PYTHONPATH="$src:$PWD/src:$PWD/tasks/wetlab" PYTHONHASHSEED=0 conda run -n wetlab \
        python figures/hypothesis-falsification/scripts/replay_ai_scientist.py
Then refresh draw_by_agent.py with --trials from that same archive.
"""

import csv
import gzip
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from analysis.hypothesis_falsification import trajectory
from analysis.hypothesis_falsification.spectra import DATA as SPECTRA
from analysis.hypothesis_falsification.spectra.analysis import MODES, differences
from analysis.hypothesis_falsification.wetlab import DATA as WETLAB
from analysis.hypothesis_falsification.wetlab.replay import wet_replay
from analysis.hypothesis_falsification.wetlab.replay.panel_cache import (
    init_cached_worker,
)
from analysis.hypothesis_falsification.wetlab.replay.wide_panel import (
    answer_set,
    extras,
)

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "data/ai_scientist_trials.csv"
# Load task definitions from the checkout when the analysis lives in a separate archive.
wet_replay.ROOT = ROOT
TOOLS = {
    "mass_spectrometry_spectra": "ms",
    "proton_nmr_spectra": "h",
    "carbon_nmr_spectra": "c",
}


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def records(env, index, tools):
    """Each tool record contains its own arguments, result and timestamp.

    The submission appears first in tool_calls and has no timestamp there.
    Its request time comes from the assistant's submit_answer message.
    """
    expected = {r["execution_id"]: r for r in index if r["agent"] == "ai-scientist"}
    for path in sorted(
        (ROOT / "reports" / env / "mini-v2").glob(
            "*/ai-scientist__claude-opus-4-7/report.json.gz"
        )
    ):
        with gzip.open(path) as stream:
            tasks = json.load(stream)["task_results"]
        for task, result in tasks.items():
            for trial in result["trials"]:
                eid = trial["trial_id"]
                row = expected.pop(eid)
                calls = trial["tool_calls"]
                (submission,) = (c for c in calls if c["tool_name"] == "submit_answer")
                (cutoff,) = (
                    datetime.fromisoformat(m["chronology"]["occurred_at"])
                    for m in trial["messages"]
                    for c in m.get("tool_calls") or []
                    if c["function"]["name"] == "submit_answer"
                )
                if (
                    task != row["task_id"]
                    or int(row["passed"]) != trial["success"]
                    or submission["status"] != "completed"
                    or submission["arguments"]["answer"] != trial["output"]["answer"]
                    or trial["output"]["answer"] != row.get("raw_answer", row["answer"])
                ):
                    raise ValueError(f"Submission mismatch: {eid}")
                successful = [
                    c
                    for c in calls
                    if c["tool_name"] in tools and c["status"] == "completed"
                ]
                times = [datetime.fromisoformat(c["timestamp"]) for c in successful]
                if not times or len(times) != len(set(times)) or max(times) >= cutoff:
                    raise ValueError(f"Unverified chronology: {eid}")
                events = [
                    trajectory.Event(
                        c["tool_name"], c["arguments"], c["result"], True, i
                    )
                    for i, (_, c) in enumerate(
                        sorted(zip(times, successful, strict=True)), 1
                    )
                ]
                yield row, events
    if expected:
        raise ValueError(f"Missing reports for {len(expected)} trials in {env}")


def classify(outcomes):
    """A matching rival survives. A missing comparison cannot exclude a rival."""
    if "match" in outcomes:
        return "compatible"
    if not outcomes or "unknown" in outcomes:
        return "unknown"
    return "conflict"


def result(env, row, outcomes, submitted):
    status = classify(set(outcomes.values()))
    return {
        "environment": env,
        "model": row["model"],
        "agent": row["agent"],
        "execution_id": row["execution_id"],
        "passed": row["passed"],
        "evidence": {
            "compatible": "ambiguous",
            "conflict": "unique",
            "unknown": "unresolved",
        }[status],
        "comparison": "not_applicable" if int(row["passed"]) else classify(submitted),
    }


def spectra():
    panels = defaultdict(dict)
    for c in read(SPECTRA / "candidates.csv"):
        panels[c["task_id"]][c["smiles"]] = c
    for row, events in records(
        "spectra_elucidation", read(SPECTRA / "runs.csv"), TOOLS
    ):
        panel = panels[row["task_id"]]
        (ref,) = [c for c in panel.values() if "target" in c["source"]]
        if any(e.result != ref[TOOLS[e.name]] for e in events):
            raise ValueError(f"Spectral reference mismatch: {row['execution_id']}")
        observed = {TOOLS[e.name] for e in events}
        rivals = {k: v for k, v in panel.items() if k != ref["smiles"]}
        outcomes = {}
        for key, tests in differences(rivals, ref, False).items():
            compared = {tests[m] for m in MODES if m in observed}
            outcomes[key] = (
                "different"
                if "different" in compared
                else "unknown"
                if "unknown" in compared
                else "match"
            )
        yield result("Spectra", row, outcomes, {outcomes.get(row["answer"], "unknown")})


def wetlab():
    index = read(WETLAB / "trials.csv")
    groups = defaultdict(list)
    for row, events in records("wetlab", index, wet_replay.EXPERIMENTS):
        groups[row["task_id"]].append((row, events))
    panel = {
        (r["task_id"], r["substitution"]): r for r in read(WETLAB / "candidates.csv")
    }
    with ProcessPoolExecutor(max_workers=4, initializer=init_cached_worker) as pool:
        for task, trials in groups.items():
            mixes = list(wet_replay.mixtures(task)) + [
                m for m, _, _ in extras(task, index)
            ]
            jobs = []
            for mix in mixes:
                cached = panel.pop((task, mix[0]))
                if json.loads(cached["composition"]) != mix[2]:
                    raise ValueError(f"Candidate mismatch: {task} {mix[0]}")
                if cached["status"] == "clear":
                    jobs.append((task, mix, trials))
            outcomes = defaultdict(dict)
            for run in pool.map(wet_replay.run_mixture, jobs):
                if run["status"] != "clear":
                    raise ValueError(f"Candidate replay failed: {task} {run['label']}")
                for eid, (step, _, _) in run["outcomes"].items():
                    if run["label"] == "target":
                        if step != 0:
                            raise ValueError(f"Wet lab reference mismatch: {eid}")
                        continue
                    ions = frozenset(run["composition"]) - {"H+", "NO3-"}
                    outcomes[eid][run["label"]] = (
                        ions,
                        "match"
                        if step == 0
                        else "different"
                        if step > 0
                        else "unknown",
                    )
            for row, _ in trials:
                checks = outcomes[row["execution_id"]]
                answer = set(answer_set(row["answer"]))
                submitted = {
                    outcome for ions, outcome in checks.values() if ions == answer
                }
                yield result(
                    "WetLab", row, {k: v for k, (_, v) in checks.items()}, submitted
                )
    if panel:
        raise ValueError("Incomplete wet lab candidate coverage")


if __name__ == "__main__":
    trajectory.write_csv(OUT, [*spectra(), *wetlab()])
