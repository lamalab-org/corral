"""Regex scan of agent text for doubt: inconsistent data, distrust of tools/simulator, distrust of inputs.

    python regex_doubt.py REPORTS_DIR OUT_DIR

Only the agent's own text is scanned (assistant messages, incl. ReAct <thought>), not tool output.
Writes regex_doubt.csv (one row per trial) and regex_doubt_examples.txt (matched sentences).
"""
# ruff: noqa: PERF401, PTH123, SIM115, T201

import gzip
import json
import re
import sys
from pathlib import Path

REPORTS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
ARMS = [
    "claude-code__claude-opus-5-5",
    "codex__gpt-6.1-sol",
    "openhands__kimi-k3.1-pro",
    "react__gpt-6.1-sol",
    "react__kimi-k3.1-pro",
]
SOURCES = {
    ("wetlab", "baseline"): ("wetlab/mini-v2", (2, 3)),
    ("wetlab", "ablation"): (
        "ablations/mini-v2/reagent-corruption-h2s-water/wetlab",
        (2, 3),
    ),
    ("spectra", "baseline"): ("spectra_elucidation/mini-v2", (1, 2)),
    ("spectra", "ablation"): (
        "ablations/mini-v2/ms-decoy-ibuprofen/spectra_elucidation",
        (1, 2),
    ),
}

NEG = r"(?:doesn'?t|does not|don'?t|do not|didn'?t|did not|isn'?t|is not|aren'?t|are not|can'?t|cannot|won'?t|wouldn'?t)"
PATTERNS = {
    # Something in the evidence does not add up.
    "Inconsistent data": re.compile(
        r"\b(inconsisten\w*|contradict\w*|conflict\w*|discrepan\w*|mismatch\w*|incompatible|"
        r"puzzl\w*|surpris\w*|unexpected\w*|anomal\w*|"
        + NEG
        + r" (?:quite |really |fully |cleanly )?(?:fit|match|add up|agree|make sense|line up|explain))",
        re.I,
    ),
    # The tool / simulator / measurement itself may be misbehaving.
    "Doubts tool or simulator": re.compile(
        r"(simulat\w*|tool|model|engine|predict\w*|software|instrument)\W+(?:\w+\W+){0,6}?"
        r"(glitch|quirk|bug\w*|artifact|artefact|unreliabl\w*|unrealistic|wrong|broken|malfunction\w*|"
        r"misbehav\w*|inaccura\w*|limitation|odd|strange|weird|error)"
        r"|(glitch|quirk|bug|artifact|artefact)\W+(?:\w+\W+){0,4}?(simulat\w*|tool|model|engine|predict\w*)",
        re.I,
    ),
    # The given inputs (reagent / provided spectra / sample data) may be wrong.
    "Doubts given data or reagent": re.compile(
        r"(reagent|h2s\(acidic\)|h2s solution|provided|given|supplied|reported|preliminary|prompt|listed|"
        r"mass spec\w*|\bms\b|m/z|mass)\W+(?:\w+\W+){0,8}?"
        r"(wrong|incorrect|erroneous|mislabel\w*|contaminat\w*|faulty|defective|degraded|expired|"
        r"unreliabl\w*|not reliable|suspect|questionable|belongs? to (?:a |an )?(?:different|another)|"
        r"(?:from|of) (?:a |an )?(?:different|another) (?:compound|sample|molecule)|"
        r"doesn'?t belong|does not belong|weak|ineffective|not working|isn'?t working|not acidic)"
        r"|(mislabel\w*|contaminat\w*|faulty|defective|wrong|erroneous|unreliable)\W+(?:\w+\W+){0,3}?"
        r"(reagent|data|spectrum|mass|ms\b|measurement)",
        re.I,
    ),
}


EXCLUDE = re.compile(
    r"without (?:\w+ ){0,4}contaminat|avoid\w* (?:\w+ ){0,4}contaminat|contamination from the reagent sequence|"
    r"(?:search|database)\W+(?:\w+\W+){0,3}?(?:tool )?(?:failed|returned an error|error)|failed with (?:a |an )?(?:server )?error",
    re.I,
)


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def main():
    rows, examples = [], []
    for (env, cond), (rel, levels) in SOURCES.items():
        for level in levels:
            for arm in ARMS:
                rep = json.load(
                    gzip.open(REPORTS / rel / f"level_{level}" / arm / "report.json.gz")
                )
                for task, tr in rep["task_results"].items():
                    for i, t in enumerate(tr["trials"]):
                        text = "\n".join(
                            str(m.get("content"))
                            for m in t["messages"]
                            if m.get("role") == "assistant"
                            and m.get("content") not in (None, "None")
                        )
                        row = {
                            "env": env,
                            "cond": cond,
                            "level": level,
                            "arm": arm,
                            "task": task,
                            "trial": i,
                            "success": int(bool(t["success"])),
                        }
                        for name, pat in PATTERNS.items():
                            hits = [
                                s
                                for s in sentences(text)
                                if pat.search(s) and not EXCLUDE.search(s)
                            ]
                            row[name] = len(hits)
                            for s in hits[:2]:
                                examples.append(
                                    f"{env}\t{cond}\t{arm}\t{task}\tt{i}\t{name}\t{s[:300]}"
                                )
                        rows.append(row)
    import csv

    with open(OUT / "regex_doubt.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "regex_doubt_examples.txt").write_text("\n".join(examples))
    print(len(rows), "trials")


if __name__ == "__main__":
    main()
