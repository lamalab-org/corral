"""Generate the five-column message-level agreement table from the review exports."""

import csv
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
if not __package__:  # Also support running the file directly from any directory.
    sys.path.insert(0, str(HERE.parents[2]))

from reports.human_annotation.agreement import edge, graph, load_cases  # noqa: E402

ENVIRONMENTS = {
    "afm": "AFM",
    "corral_md": "CORRAL MD",
    "inference_opt": "Inference optimization",
    "psychometrics": "Psychometrics",
    "resistor_network": "Resistor network",
    "retrosynthesis": "Retrosynthesis",
    "spectra_elucidation": "Spectra elucidation",
    "stargazer": "Stargazer",
    "wetlab": "Wetlab",
}
HEADERS = ("Environment", "Node F1", "Edge F1", "Per-trace check agreement", "Average")


def message_graph(record, message_map=None):
    """Collapse repeats within one trace, after mapping to source messages."""
    nodes, edges = graph(record, message_map)
    links = {edge(nodes[u][0], nodes[v][0], relation) for u, v, relation in edges}
    return set(nodes.values()), links


def check_pairs(human, mini):
    """Keep both decisions for every shared check with two recorded ratings."""
    return {
        key: (human[key], mini[key])
        for key in human.keys() & mini.keys()
        if human[key] is not None and mini[key] is not None
    }


def exact_agreement(pairs):
    """Give each rated trace/check pair one vote, regardless of its status."""
    if not pairs:
        raise ValueError("No shared check ratings")
    return sum(n for (h, m), n in pairs.items() if h == m) / pairs.total()


@dataclass
class Counts:
    matched: int = 0
    total: int = 0

    def add(self, human, mini):
        self.matched += len(human & mini)
        self.total += len(human) + len(mini)

    def f1(self):
        if not self.total:
            raise ValueError(
                "Undefined F1 for a measure with no positives on either side"
            )
        return 2 * self.matched / self.total


def summarize(cases):
    totals = defaultdict(lambda: (Counts(), Counts(), Counter()))
    by_check = defaultdict(Counter)
    graphs = rated_traces = missing = 0
    for mini, draft, human_checks in cases:
        env = mini["environment"]
        if env not in ENVIRONMENTS:
            raise ValueError(f"Unknown environment {env}")
        nodes, edges, checks = totals[env]
        hn, he = message_graph(draft, mini.get("message_map"))
        mn, me = message_graph(mini)
        nodes.add(hn, mn)
        edges.add(he, me)
        rated = check_pairs(human_checks, mini["checks"])
        checks.update(rated.values())
        for label, decision in rated.items():
            by_check[label][decision] += 1
        graphs += 1
        rated_traces += bool(rated)
        missing += len(mini["checks"]) - len(rated)

    # Pool counts within an environment, then weight environments equally.
    rows = {}
    for env, (nodes, edges, checks) in totals.items():
        scores = (nodes.f1(), edges.f1(), exact_agreement(checks))
        rows[env] = (*scores, mean(scores))
    overall = tuple(mean(column) for column in zip(*rows.values(), strict=True))
    return rows, overall, (graphs, rated_traces, missing), by_check


def write_check_counts(by_check):
    """Expose the numerator and denominator for each check across all traces."""
    with (HERE / "check_counts.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["Check", "Human", "Mini", "Traces", "Agrees"])
        for label, counts in sorted(by_check.items()):
            for (human, mini), number in sorted(counts.items()):
                writer.writerow([label, human, mini, number, human == mini])


def main():
    rows, overall, (graphs, rated_traces, missing), by_check = summarize(load_cases())
    write_check_counts(by_check)
    pooled = sum(by_check.values(), Counter())
    matches = sum(n for (h, m), n in pooled.items() if h == m)
    table = [(label, rows.get(env)) for env, label in ENVIRONMENTS.items()]
    table.append(("Overall", overall))
    markdown = [
        "# Human and Mini agreement by environment",
        "",
        "| " + " | ".join(HEADERS) + " |",
        "|---|---:|---:|---:|---:|",
    ]
    with (HERE / "agreement.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow([HEADERS[0], *(f"{name} (%)" for name in HEADERS[1:])])
        for label, scores in table:
            values = [f"{100 * v:.2f}" for v in scores] if scores else [""] * 4
            writer.writerow([label, *values])
            cells = [label, *(v + "%" if v else "—" for v in values)]
            if label == "Overall":
                cells = [f"**{v}**" for v in cells]
            markdown.append("| " + " | ".join(cells) + " |")

    markdown.append(f"""
The comparison covers {graphs} human draft graphs, including the Stargazer
supplement, and {pooled.total():,} shared check ratings across {rated_traces} traces.
Inference optimization has no human graph and contributes no score.

**Average** gives the three measures equal weight. **Overall** gives each of
the {len(rows)} scored environments equal weight. All averages use unrounded scores.

We match within each trace before pooling counts by environment. For nodes
and edges, F1 is twice the number of matches divided by the combined human
and Mini counts. Quotes and character offsets play no role.

- **Nodes** count a type once per message, even if it appears several times.
- **Edges** count a relation once per source and destination message pair.
  Endpoint node types do not enter the edge score. Direction matters except
  for `tests` and `competes_with`. Within-message links are included.
- **Per-trace check agreement** is the percentage of identical decisions across
  all {len(by_check)} shared checks. Each `absent`/`absent` or `present`/`present` pair
  earns one match. Each disagreement earns zero. We exclude {missing} missing
  ratings. The human-only `scientific_support` field has no Mini counterpart.

Pooling all rated checks directly gives {matches:,} matches out of {pooled.total():,}
({exact_agreement(pooled):.2%}), including {pooled["absent", "absent"]:,} shared absences
and {pooled["present", "present"]:,} shared presences. This pooled rate weights individual
ratings equally. The overall row weights environments equally.

[Download the table](agreement.csv) · [Counts by check](check_counts.csv) · [Human exports](../human/) · [Mini graphs](../mini.jsonl) · [Data sources and scope](../README.md)

Run `python reports/human_annotation/analysis/compute_agreement.py` from the
repository root to regenerate this page and both CSVs using Python 3.10 or later.
""")
    (HERE / "README.md").write_text("\n".join(markdown), encoding="utf-8")


if __name__ == "__main__":
    main()
