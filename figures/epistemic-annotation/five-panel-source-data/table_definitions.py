"""Generate Tables S1 to S5 from the released Mini graphs and the paper's glossary."""

import re
import textwrap
from collections import defaultdict
from pathlib import Path

import orjson
from aggregate import release
from graph_rules import checked_graph
from main_ontology import ALLOWED_EDGE_TYPE_COMBOS, NODE_CRITERIA
from prevalence import GROUPS, copy_to_paper, label, output_options

TEMPLATES = Path(__file__).resolve().parents[1] / "table-templates"
TABLES = (
    "epistemic_nodes",
    "epistemic_edges",
    "productive_motifs",
    "reasoning_breakdowns",
    "per_trace_checks",
)
PLACEHOLDER = re.compile(r"@([a-zA-Z_]+(?::[A-Z])?)@")


def vocabulary(rows):
    """Use local node IDs within each graph. Keep edge direction and relation."""
    types, triples = set(), set()
    fields = {field for group in GROUPS.values() for field in group}
    for row in rows:
        if missing := fields.difference(row):
            raise ValueError(f"Missing Mini indicators: {missing}")
        for graph in orjson.loads(row["graphs_json"]):
            nodes, edges = checked_graph(
                graph["nodes"], graph["edges"], reasoning=False
            )
            types.update(n["type"] for n in nodes.values())
            triples.update(
                (e["relation"], nodes[e["src"]]["type"], nodes[e["dst"]]["type"])
                for e in edges
            )
    if types != NODE_CRITERIA.keys() or triples != ALLOWED_EDGE_TYPE_COMBOS:
        raise ValueError(
            "Released Mini vocabulary differs from the paper's Corral main ontology"
        )
    return types, triples


def node_row(code):
    """Keep the original prompt text, including spelling and punctuation."""
    title, description = NODE_CRITERIA[code].split(": ", 1)
    description = (
        description.replace("_", r"\_")
        .replace("'", r"\textquotesingle{}")
        .replace("\x60", r"\textasciigrave{}")
    )
    return textwrap.fill(
        rf"\textbf{{{code}}} & \textbf{{{title}:}} {description} \\",
        width=100,
        subsequent_indent="  ",
        break_long_words=False,
        break_on_hyphens=False,
    )


def pairs(triples):
    """Use the table's reading order and split the two 'informs' rows by source."""
    order = "HEJTCF"
    groups = defaultdict(list)
    for relation, src, dst in triples:
        key = f"informs:{src}" if relation == "informs" else relation
        groups[key].append((src, dst))
    for key, edges in groups.items():
        edges.sort(key=lambda pair: (order.index(pair[0]), order.index(pair[1])))
        if key == "tests":
            # Keep each forward link next to the corresponding reverse link.
            edges.sort(
                key=lambda pair: (
                    pair[1] if pair[0] == "T" else pair[0],
                    pair[0] == "T",
                )
            )
        items = [rf"\epair{{{a}}}{{{b}}}" for a, b in edges]
        value = ", ".join(items)
        if len(items) == 4:
            value = ", ".join(items[:2]) + r",\newline " + ", ".join(items[2:])
        yield key, value


def render(name, values):
    template = (TEMPLATES / f"{name}.tex.in").read_text(encoding="utf-8")
    keys = PLACEHOLDER.findall(template)
    if sorted(keys) != sorted(values):
        raise ValueError(f"Check the glossary entries in {name}")
    return PLACEHOLDER.sub(lambda match: values[match[1]], template)


def main():
    args = output_options(__doc__)
    types, triples = vocabulary(release.table(release.MINI, "graphs_json"))
    # The manuscript defines a selected set of patterns. In particular S4 does
    # not include the additional evidence_non_uptake field in the Parquet files.
    values = [
        {f"node:{code}": node_row(code) for code in types},
        dict(pairs(triples)),
        *(
            {
                key: label(title).replace("\N{EN DASH}", r"\textendash{}")
                for key, title in group.items()
            }
            for group in GROUPS.values()
        ),
    ]
    outputs = []
    for name, entries in zip(TABLES, values, strict=True):
        path = args.output_dir / f"{name}.tex"
        path.write_text(render(name, entries), encoding="utf-8")
        outputs.append(path)
    copy_to_paper(args.paper_dir, "tables", *outputs)


if __name__ == "__main__":
    main()
