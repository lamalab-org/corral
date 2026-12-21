"""Keep agent source and responses as inert text for paired, pre-submission calls."""

import gzip
import json

from analysis.hypothesis_falsification.psyco.matches import read
from analysis.hypothesis_falsification.psyco.traces import COMPUTE, observation
from analysis.hypothesis_falsification.trajectory import timeline, trials

from corral.utils.json_text import parse_json_text

from . import ANSWERS, CALLS


def main():
    index = {x["execution_id"]: x for x in read("runs")}
    with ANSWERS.open("w") as a, gzip.open(CALLS, "wt") as c:
        for record, t in trials("psychometrics"):
            eid = record["execution_id"]
            row = index[eid]
            raw = (t.get("output") or {}).get("answer")
            if raw:
                try:
                    obj = parse_json_text(raw) if isinstance(raw, str) else raw
                except (TypeError, ValueError):
                    obj = None
                a.write(
                    json.dumps(
                        {
                            "execution_id": eid,
                            "task_id": row["task_id"],
                            "passed": int(row["passed"]),
                            "trace": row["trace"],
                            "answer": obj,
                            "raw": raw,
                        }
                    )
                    + "\n"
                )
            events = timeline(t, COMPUTE)
            if events is None:
                continue
            messages = t["messages"]
            stops = [
                i
                for i, m in enumerate(messages)
                if any(
                    x["function"]["name"] == "submit_answer"
                    for x in m.get("tool_calls") or []
                )
            ]
            positions = [
                i
                for i, m in enumerate(messages)
                if m.get("role") == "tool" and m.get("name") in COMPUTE
            ]
            step = 0
            for i, (pos, e) in enumerate(zip(positions, events, strict=True), 1):
                if raw and pos >= max(stops):
                    continue
                result = observation(e)
                if not result.strip():
                    continue
                step += 1
                c.write(
                    json.dumps(
                        {
                            "execution_id": eid,
                            "task_id": row["task_id"],
                            "step": step,
                            "original_call": i,
                            "batch": e.batch,
                            "tool": e.name,
                            "args": e.args,
                            "result": result,
                        }
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
