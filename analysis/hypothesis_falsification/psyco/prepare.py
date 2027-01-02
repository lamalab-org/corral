"""Reconstruct compute calls and extract declarative model syntax without running agent code."""

import gzip
import json

from analysis.hypothesis_falsification.trajectory import (
    ROOT,
    timeline,
    trials,
    write_csv,
)

from corral.utils.json_text import parse_json_text

from . import DATA
from .traces import COMPUTE, observation

CACHE = ROOT / ".corral/scientific-efficiency/psyco_calls.jsonl.gz"


def main():
    rows = []
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(CACHE, "wt") as f:
        for record, t in trials("psychometrics"):
            row = {
                k: record[k]
                for k in (
                    "execution_id",
                    "task_id",
                    "agent",
                    "model",
                    "trial",
                    "passed",
                )
            }
            tid = row["task_id"]
            row["level"] = "level_" + tid[5]
            answer = (t.get("output") or {}).get("answer")
            row["submitted"] = int(bool(answer))
            try:
                obj = parse_json_text(answer) if isinstance(answer, str) else answer
            except (TypeError, ValueError):
                obj = None
            obj = obj if isinstance(obj, dict) else {}
            specs = (
                obj.get("models")
                if tid.startswith("psy_l2_t03")
                else {"data": obj.get("model_syntax")}
            )
            if not isinstance(specs, dict):
                specs = {}
            row["specs"] = json.dumps(
                {k: v for k, v in specs.items() if isinstance(v, str) and v},
                sort_keys=True,
            )
            if tid.startswith("psy_l2_t03"):
                row["classifications"] = json.dumps(
                    obj.get("classifications"), sort_keys=True
                )
            events = timeline(t, COMPUTE)
            row["trace"] = "unpaired" if events is None else "ordered"
            rows.append(row)
            if events is None:
                continue
            messages = t["messages"]
            submits = [
                i
                for i, m in enumerate(messages)
                if any(
                    c["function"]["name"] == "submit_answer"
                    for c in m.get("tool_calls") or []
                )
            ]
            positions = [
                i
                for i, m in enumerate(messages)
                if m.get("role") == "tool" and m.get("name") in COMPUTE
            ]
            if answer and not submits:
                raise ValueError(row["execution_id"])
            step = 0
            for i, (pos, event) in enumerate(zip(positions, events, strict=True), 1):
                if answer and pos >= max(submits):
                    continue
                text = observation(event)
                if not text.strip():
                    continue
                step += 1
                entry = {
                    "execution_id": row["execution_id"],
                    "task_id": tid,
                    "step": step,
                    "original_call": i,
                    "batch": event.batch,
                    "tool": event.name,
                    "text": text,
                }
                f.write(json.dumps(entry) + "\n")
    write_csv(DATA / "runs.csv", rows)


if __name__ == "__main__":
    main()
