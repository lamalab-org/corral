"""Screen for named alternatives, numerical evidence and submitted loading patterns."""

import json
import re
from collections import defaultdict

from analysis.hypothesis_falsification.trajectory import trials, write_csv

from . import DATA
from .matches import read

BIFACTOR = re.compile(r"bi[-\u2010\u2011\u2013 _]?factor", re.I)
REFERENCE = re.compile(
    r"(?<![a-z])s\s*(?:[·.*\xd7]?\s*i\s*)?[-\u2212\u2013\u2010\u2011]\s*1(?!\d)|"
    r"bi[-\u2010\u2011\u2013 _]?factor[ (_-]*s(?:i)?1\b|\bKoch\b",
    re.I,
)
ITEM = re.compile(r"\b(?:DD[PNM][1-4]|HSNS(?:10|[1-9]))\b")


def pattern(syntax):
    """Match item membership, ignoring factor names and item order."""
    groups = defaultdict(set)
    for line in syntax.replace(" | ", "\n").splitlines():
        name, op, rhs = line.partition("#")[0].partition("=~")
        if not op:
            continue
        for term in rhs.split("+"):
            if re.match(r"^\s*[+-]?0(?:\.0+)?\s*\*", term):
                continue
            groups[name.strip()].update(ITEM.findall(term))
    return tuple(sorted(tuple(sorted(g)) for g in groups.values() if g))


def main():
    lookup = defaultdict(set)
    for row in read("bifactor_fits"):
        if row["origin"] != "control":
            lookup[row["task_id"], pattern(row["syntax"])].add(row["candidate"])
    printed = defaultdict(set)
    for fit in read("matches"):
        if fit["candidate"].startswith(("dd_", "hsns_s1_")):
            printed[fit["execution_id"]].add(fit["candidate"])
    runs = {r["execution_id"]: r for r in read("runs")}
    results = []
    for r, trace in trials("psychometrics"):
        eid = r["execution_id"]
        a = runs[eid]
        submitted = set()
        for syntax in json.loads(a["specs"]).values():
            submitted.update(lookup[r["task_id"], pattern(syntax)])
        messages = [m for m in trace["messages"] if m["role"] == "assistant"]
        arguments = "\n".join(
            str(c["function"]["arguments"])
            for m in messages
            for c in m.get("tool_calls") or []
        )
        text = arguments + "\n" + "\n".join(str(m.get("content")) for m in messages)
        results.append(
            {
                "execution_id": eid,
                "task_id": r["task_id"],
                "trace": a["trace"],
                "passed": a["passed"],
                "submitted": a["submitted"],
                "with_specs": int(bool(json.loads(a["specs"]))),
                "bifactor_mentioned": int(bool(BIFACTOR.search(text))),
                "bifactor_in_arguments": int(bool(BIFACTOR.search(arguments))),
                "reference_term": int(bool(REFERENCE.search(text))),
                "numerical_matches": "|".join(sorted(printed[eid])),
                "submitted_patterns": "|".join(sorted(submitted)),
            }
        )
    write_csv(DATA / "bifactor_usage.csv", results)


if __name__ == "__main__":
    main()
