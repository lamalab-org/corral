"""Read the indexed Mini v2 trials without treating tool_calls as a timeline."""

import csv
import gzip
import json
import lzma
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = ROOT / "src/corral/subsets/corral_mini_v2.json"


def tasks(env):
    return json.loads(MANIFEST.read_text())["tasks_by_environment"][env]


@dataclass(frozen=True)
class Event:
    name: str
    args: dict
    result: str
    ok: bool
    batch: int


def timeline(trial, names):
    """Pair requests and observations by ID, checking coverage against the report.

    Only require completeness for the selected tools. Stop at accepted submission.
    Same-message requests share a batch (there is no decision between them).
    """
    pending = {}
    events = []
    batch = 0
    submitted = False
    for msg in trial["messages"]:
        calls = msg.get("tool_calls") or []
        if calls:
            batch += 1
        for call in calls:
            fn = call["function"]
            if fn["name"] in names:
                if call["id"] in pending:
                    return None
                pending[call["id"]] = fn, batch
        if msg["role"] != "tool":
            continue
        meta = msg.get("metadata") or {}
        ok = meta.get("success", not msg.get("is_error", False))
        if msg.get("name") == "submit_answer" and ok:
            submitted = True
        if msg.get("name") not in names:
            continue
        pair = pending.pop(msg.get("tool_call_id"), None)
        if not pair or submitted or pair[0]["name"] != msg["name"]:
            return None
        fn, group = pair
        args = fn["arguments"]
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                if ok:
                    return None
                args = {}
        if not isinstance(args, dict):
            return None
        events.append(Event(msg["name"], args, str(msg["content"]), ok, group))

    logged = Counter(
        (c["tool_name"], str(c["result"]))
        for c in trial["tool_calls"]
        if c["tool_name"] in names
    )
    if pending or logged != Counter((e.name, e.result) for e in events):
        return None
    return events


def trials(env):
    base = ROOT / "reports" / env / "mini-v2"
    by_file = defaultdict(list)
    manifest = tasks(env)
    seen = set()
    with (base / "trials.csv").open() as f:
        for index in csv.DictReader(f):
            tid, eid = index["task_id"], index["execution_id"]
            if (
                index["environment"] != env
                or tid not in manifest["level_" + index["level"]]
                or eid in seen
            ):
                raise ValueError(f"Unexpected or duplicate Mini v2 trial {eid}")
            seen.add(eid)
            by_file[index["report_file"]].append(index)
    for path, indexes in by_file.items():
        opener = {".xz": lzma.open, ".gz": gzip.open, ".json": open}[Path(path).suffix]
        with opener(base / path, "rt") as f:
            results = json.load(f)["task_results"]
        for index in indexes:
            trial = results[index["task_id"]]["trials"][int(index["trial"])]
            if (
                trial["trial_id"] != index["execution_id"]
                or str(trial["success"]) != index["success"]
            ):
                raise ValueError(f"Trial index disagrees with report in {path}")
            row = {
                k: index[k]
                for k in (
                    "task_id",
                    "agent",
                    "model",
                    "trial",
                    "execution_id",
                    "input_tokens",
                    "output_tokens",
                    "duration_s",
                )
            }
            row["passed"] = int(trial["success"])
            yield row, trial


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
