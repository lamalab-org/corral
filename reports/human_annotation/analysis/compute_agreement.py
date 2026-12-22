"""Generate the agreement and coverage CSVs for the human annotation figure."""

import csv
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
if not __package__:  # Also support running the file directly from any directory.
    sys.path.insert(0, str(HERE.parents[2]))

from reports.human_annotation.agreement import (  # noqa: E402
    edge,
    graph,
    human_exports,
    load_cases,
)

ENVIRONMENTS = {
    "afm": "AFM",
    "corral_md": "MD",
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
    """Yield both decisions for every shared check with two recorded ratings."""
    for key in human.keys() & mini.keys():
        if human[key] is not None and mini[key] is not None:
            yield human[key], mini[key]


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
    for mini, draft, human_checks in cases:
        env = mini["environment"]
        if env not in ENVIRONMENTS:
            raise ValueError(f"Unknown environment {env}")
        nodes, edges, checks = totals[env]
        hn, he = message_graph(draft, mini.get("message_map"))
        mn, me = message_graph(mini)
        nodes.add(hn, mn)
        edges.add(he, me)
        checks.update(check_pairs(human_checks, mini["checks"]))

    # Pool counts within an environment, then weight environments equally.
    rows = {}
    for env, (nodes, edges, checks) in totals.items():
        scores = (nodes.f1(), edges.f1(), exact_agreement(checks))
        rows[env] = (*scores, mean(scores))
    overall = tuple(mean(column) for column in zip(*rows.values(), strict=True))
    return rows, overall


def review_counts(cases):
    """Include human-only graphs in coverage without assigning comparison scores."""
    paired = Counter(mini["environment"] for mini, _, _ in cases)
    seen = {mini.get("source_trial_id", mini["trace_id"]) for mini, _, _ in cases}
    human_only = Counter()
    for env, doc in human_exports(human_only=True):
        if env not in ENVIRONMENTS:
            raise ValueError(f"Unknown environment {env}")
        for name, draft in doc["traces"].items():
            if not draft["nodes"]:
                continue
            source = doc["source_trace_ids"][name]
            if source in seen:
                raise ValueError(f"Duplicate review for {source}")
            seen.add(source)
            graph(draft)
            human_only[env] += 1
    return paired, human_only


def main():
    cases = list(load_cases())
    paired, human_only = review_counts(cases)
    rows, overall = summarize(cases)
    with (HERE / "coverage.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["Environment", "Human graphs", "Paired graphs", "Human only"])
        for env, label in ENVIRONMENTS.items():
            writer.writerow(
                [label, paired[env] + human_only[env], paired[env], human_only[env]]
            )
    table = [(label, rows.get(env)) for env, label in ENVIRONMENTS.items()]
    table.append(("Overall", overall))
    with (HERE / "agreement.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow([HEADERS[0], *(f"{name} (%)" for name in HEADERS[1:])])
        for label, scores in table:
            values = [f"{100 * v:.2f}" for v in scores] if scores else [""] * 4
            writer.writerow([label, *values])


if __name__ == "__main__":
    main()
