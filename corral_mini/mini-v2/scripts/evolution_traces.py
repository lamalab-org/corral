"""Validate mini-v2 and reduce trials to non-text trace features."""

import gzip
import json
import lzma
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from plot_ablations import ITERATION_LIMIT
from plot_activity_steps import TOOL_ACTIVITY

base = Path(__file__).resolve().parents[1]
out = base / "outputs/evolution"
out.mkdir(exist_ok=True)
runs = pd.read_csv(base / "outputs/mini_v2_plot_data.csv")
groups = dict(
    zip(
        [
            "Read, inspect or search",
            "Run scientific tools",
            "Run shell or code",
            "Write or edit files",
            "Explicit planning or workflow",
            "Submit or finish",
        ],
        "RSCEPF",
        strict=True,
    )
)
rows = []
statuses = Counter()
tasks = {}
for r in runs[runs.panel != "Research agents"].itertuples():
    path = base.parents[1] / r.report_file
    with (gzip.open if path.suffix == ".gz" else lzma.open)(path) as stream:
        results = json.load(stream)["task_results"]
    assert tasks.setdefault((r.environment, r.level), set(results)) == set(results)
    start = len(rows)
    for task, record in results.items():
        for k, t in enumerate(record["trials"]):
            calls = t.get("tool_calls") or []
            names = [c["tool_name"].casefold() for c in calls]
            statuses.update(c.get("status") for c in calls)
            seq = "".join(groups.get(TOOL_ACTIVITY.get(n), "X") for n in names)
            err = [
                i
                for i, c in enumerate(calls)
                if c.get("error_message") or c.get("status") in ("failed", "error")
            ]
            first = err[0] if err else -1
            actions = [
                (n, json.dumps(c.get("arguments"), sort_keys=True))
                for n, c in zip(names, calls, strict=True)
            ]
            u = t.get("token_usage") or {}
            msg = t.get("error_message") or ""

            end = (
                "Passed"
                if t["success"]
                else "Limit"
                if ITERATION_LIMIT.search(msg)
                or re.search(r"exhausted its [0-9]+ interaction budget", msg)
                else "Error"
                if msg
                else "Surrender"
                if t.get("surrendered")
                else "Submitted"
                if any(
                    n in ("submit_answer", "submit_policy", "functions.submit_answer")
                    and c.get("status") == "completed"
                    for n, c in zip(names, calls, strict=True)
                )
                else "Other"
            )
            rows.append(
                dict(
                    env=r.environment,
                    level=r.level,
                    task=task,
                    trial=k,
                    family=r.family,
                    gen=r.generation,
                    model=r.model_label,
                    release=r.release_date,
                    agent=r.agent,
                    arm="ReAct" if r.agent == "react" else "Coding",
                    success=int(t["success"]),
                    ending=end,
                    seconds=t.get("duration"),
                    tokens=u.get("output_tokens"),
                    llm=u.get("llm_calls"),
                    calls=len(seq),
                    tools=len(set(names)),
                    duplicates=len(actions) - len(set(actions)),
                    sequence=seq,
                    errors=len(err),
                    first_error=first,
                    continued=int(len(seq) > first + 1) if err else np.nan,
                    next_completed=int(calls[first + 1]["status"] == "completed")
                    if err and len(seq) > first + 1
                    else np.nan,
                    **{s: seq.count(s) for s in "RSCEPFX"},
                )
            )
    assert len(rows) - start == 15
    assert sum(x["success"] for x in rows[start:]) == r.passes
assert len(rows) == 4860
pd.DataFrame(rows).to_csv(out / "trials.csv", index=False)
pd.Series(statuses).to_csv(out / "statuses.csv")
