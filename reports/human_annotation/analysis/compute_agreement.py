"""Generate the five-column message-level agreement table from the review exports."""

import csv
import sys
from collections import defaultdict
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
HEADERS = ("Environment", "Node F1", "Edge F1", "Per-trace check F1", "Average")


def message_graph(record, message_map=None):
    """Collapse repeats within one trace, after mapping to source messages."""
    nodes, edges = graph(record, message_map)
    links = {edge(nodes[u][0], nodes[v][0], relation) for u, v, relation in edges}
    return set(nodes.values()), links


def positive_checks(human, mini):
    """Compare only labels rated on both sides of this trace."""
    rated = human.keys() & mini.keys()
    return tuple({k for k in rated if side[k] == "present"} for side in (human, mini))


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
    totals = defaultdict(lambda: (Counts(), Counts(), Counts()))
    graphs = rated_traces = ratings = 0
    for mini, draft, human_checks in cases:
        env = mini["environment"]
        if env not in ENVIRONMENTS:
            raise ValueError(f"Unknown environment {env}")
        nodes, edges, checks = totals[env]
        hn, he = message_graph(draft, mini.get("message_map"))
        mn, me = message_graph(mini)
        nodes.add(hn, mn)
        edges.add(he, me)
        checks.add(*positive_checks(human_checks, mini["checks"]))
        graphs += 1
        rated = human_checks.keys() & mini["checks"].keys()
        rated_traces += bool(rated)
        ratings += len(rated)

    # Pool counts within an environment, then weight environments equally.
    rows = {}
    for env, stats in totals.items():
        scores = tuple(c.f1() for c in stats)
        rows[env] = (*scores, mean(scores))
    overall = tuple(mean(column) for column in zip(*rows.values(), strict=True))
    return rows, overall, (graphs, rated_traces, ratings)


def main():
    rows, overall, (graphs, rated_traces, ratings) = summarize(load_cases())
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
supplement, and {ratings:,} shared check ratings across {rated_traces} traces.
Inference optimization has no human graph and contributes no score.

**Average** gives the three F1 scores equal weight. **Overall** gives each of
the {len(rows)} scored environments equal weight. All averages use unrounded scores.

Within each environment, F1 is twice the number of matches divided by the
combined number of human and Mini positives. We match within each trace
before pooling counts across traces. Quotes and character offsets play no role.

- **Nodes** count a type once per message, even if it appears several times.
- **Edges** count a relation once per source and destination message pair.
  Endpoint node types do not enter the edge score. Direction matters except
  for `tests` and `competes_with`. Within-message links are included.
- **Per-trace checks** count a positive for each `present` rating. Only checks
  rated on both sides enter the comparison. Shared absences add no matches.

[Download the table](agreement.csv) · [Human exports](../human/) · [Mini graphs](../mini.jsonl) · [Data sources and scope](../README.md)

Run `python reports/human_annotation/analysis/compute_agreement.py` from the
repository root to regenerate this page and the CSV using Python 3.10 or later.
""")
    (HERE / "README.md").write_text("\n".join(markdown), encoding="utf-8")


if __name__ == "__main__":
    main()
