"""Audit every Mini v2 Epistemic trial used for the appendix, including empty traces.

Run python figures/epistemic-scaffold/scripts/audit_trials.py --paper-dir corral-paper.
Requires the same Git, LFS and HF snapshots as agent_appendix.py.
The trial columns and the lists of missing indices use zero-based numbering.
"""

import argparse
import csv
import io
import logging
import subprocess
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import sources as s
from agent_data import write_csv
from responses import read_report

# isort: split
from prevalence import copy_to_paper

KEY = ("environment", "level", "model", "task_id")


def index(env, name):
    path = f"reports/{env}/mini-v2/{name}.csv"
    data = subprocess.check_output(
        ["git", "show", f"{s.TRIALS}:{path}"], cwd=s.HERE, text=True
    )
    return [r for r in csv.DictReader(io.StringIO(data)) if r["agent"] == "epistemic"]


def key(row):
    return tuple(str(row[col]) for col in KEY)


def status(trial):
    error = trial.get("error_message") or ""
    if "content_filter" in error:
        return "content_filter"
    if "interaction budget" in error:
        return "budget"
    if (
        "maximum context length" in error
        or "prompt is too long" in error
        or "text input size" in error
    ):
        return "input_limit"
    if error or trial.get("evaluation_error"):
        return "other_error"
    return "submitted_pass" if trial["success"] else "submitted_fail"


def audit():
    columns = [*KEY, "trial", "source_trial_id", "report_path", "report_sha256"]
    compressed = {}
    reviewed = {}
    for row in s.table(s.EPI, s.manifest(s.EPI)["configs"]["default"], columns):
        slot = (*key(row), int(row["trial"]))
        if slot in reviewed:
            raise ValueError(f"Duplicate annotation for {slot}")
        reviewed[slot] = (
            row["source_trial_id"],
            row["report_path"],
            row["report_sha256"],
        )
        compressed[row["report_path"]] = row["report_sha256"]
    ids = set()
    audit_rows = []
    for env in s.ENVIRONMENTS:
        runs = index(env, "runs")
        trials = index(env, "trials")
        levels = ("2", "3") if env in ("wetlab", "retrosynthesis") else ("1", "2")
        if Counter((r["level"], r["model"]) for r in runs) != Counter(
            product(levels, s.MODELS)
        ):
            raise ValueError(f"Missing, extra or duplicate runs in {env}")
        tasks = defaultdict(set)
        indexed = {}
        for row in trials:
            slot = (*key(row), int(row["trial"]))
            tasks[row["level"]].add(row["task_id"])
            if slot in indexed or row["execution_id"] in ids:
                raise ValueError(f"Duplicate trial in {slot}")
            indexed[slot] = row
            ids.add(row["execution_id"])
        for run in sorted(runs, key=lambda r: (r["level"], r["model"])):
            level = run["level"]
            path = f"reports/{env}/mini-v2/{run['report_file']}"
            raw = read_report(
                path, compressed[path], uncompressed_sha=run["report_sha256"]
            )
            if len(raw) != 3 or set(raw) != tasks[level]:
                raise ValueError(f"Inconsistent task coverage in {path}")
            for task, result in sorted(raw.items()):
                if len(result["trials"]) != 5:
                    raise ValueError(f"Expected five attempts in {path}, {task}")
                record = {
                    "environment": env,
                    "level": level,
                    "model": run["model"],
                    "task_id": task,
                }
                empty, missing, submitted = [], [], []
                for i, trial in enumerate(result["trials"]):
                    slot = (*key(record), i)
                    entry = indexed.pop(slot)
                    if (
                        entry["report_file"] != run["report_file"]
                        or entry["run_id"] != run["run_id"]
                        or trial["trial_id"] != entry["execution_id"]
                        or float(entry["score"]) != trial["score"]
                        or entry["success"] != str(trial["success"])
                    ):
                        raise ValueError(f"Report and trial index disagree for {slot}")
                    annotation = reviewed.pop(slot, None)
                    if annotation is None:
                        missing.append(i)
                    elif annotation != (trial["trial_id"], path, compressed[path]):
                        raise ValueError(
                            f"Wrong trial or revision in annotation for {slot}"
                        )
                    if not any(m["role"] == "assistant" for m in trial["messages"]):
                        empty.append(i)
                    if any(
                        m.get("name") == "submit_answer" and m["role"] == "tool"
                        for m in trial["messages"]
                    ):
                        submitted.append(i)
                    outcome = status(trial)
                    if outcome.startswith("submitted_") != (i in submitted):
                        raise ValueError(f"Check termination for {slot}")
                    record[f"trial_{i}"] = outcome
                record.update(
                    submissions=len(submitted),
                    reviewed=5 - len(missing),
                    no_assistant_turn=" ".join(map(str, empty)),
                    unannotated=" ".join(map(str, missing)),
                )
                audit_rows.append(record)
            del raw
        if indexed:
            raise ValueError(f"Unmatched trial records in {env}")
    if reviewed:
        raise ValueError(f"Unmatched reviewed traces: {len(reviewed)}")
    return audit_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-dir", type=Path)
    args = parser.parse_args()
    results = audit()
    s.DATA_DIR.mkdir(exist_ok=True)
    path = s.DATA_DIR / "agent_trial_audit.csv"
    write_csv(path, results)
    copy_to_paper(args.paper_dir, "data/figures/epistemic-scaffold", path)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger = logging.getLogger(__name__)
    logger.info(
        f"{len(results)} model-task combinations, {sum(r['submissions'] for r in results)} submitted answers, {sum(r['reviewed'] for r in results)} reviewed trials"
    )
    logger.info(Counter(r[f"trial_{i}"] for r in results for i in range(5)))
