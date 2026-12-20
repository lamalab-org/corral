"""Reproduce the Mini comparison from human JSON and quote-free machine graphs."""

import csv
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYMMETRIC = {"tests", "competes_with"}


def edge(src, dst, relation):
    if relation in SYMMETRIC and src > dst:
        src, dst = dst, src
    return src, dst, relation


def graph(record, message_map=None):
    """Use only the source message and type, keeping repeated nodes distinct."""
    nodes = {}
    for n in record["nodes"]:
        time = n["time"]
        if message_map is not None:
            time = message_map[str(time)]
        if n["node_id"] in nodes:
            raise ValueError("Duplicate node ID")
        nodes[n["node_id"]] = (time, n["type"])
    edges = {edge(e["src"], e["dst"], e["relation"]) for e in record["edges"]}
    if any(s not in nodes or t not in nodes or s == t for s, t, _ in edges):
        raise ValueError("Missing or repeated endpoint")
    return nodes, edges


def buckets(nodes):
    groups = defaultdict(list)
    for node, key in nodes.items():
        groups[key].append(node)
    return groups


def align(human, mini):
    """Maximize node matches, then shared edges, then saved-order matches."""
    h, he = human
    m, me = mini
    left, right = buckets(h), buckets(m)
    groups = [(ids, right[key]) for key, ids in left.items() if key in right]
    ordered = {i: j for a, b in groups for i, j in zip(a, b, strict=False)}
    if all(len(a) == len(b) == 1 for a, b in groups):
        return ordered, ordered

    # The message-level analysis reuses the data loader without this solver.
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    # Binary variables x[i,j] select a single global pairing for this trace.
    # Within each group, every node on the smaller side must be paired.
    pair = {p: k for k, p in enumerate(p for a, b in groups for p in product(a, b))}
    cost = [-int(ordered.get(i) == j) for i, j in pair]
    row, col, data, lower, upper = [], [], [], [], []

    def constrain(coefficients, lo, hi):
        for k, v in coefficients.items():
            row.append(len(lower))
            col.append(k)
            data.append(v)
        lower.append(lo)
        upper.append(hi)

    for a, b in groups:
        for i in a:
            constrain({pair[i, j]: 1 for j in b}, int(len(a) <= len(b)), 1)
        for j in b:
            constrain({pair[i, j]: 1 for i in a}, int(len(b) <= len(a)), 1)

    # Each compatible edge contributes only if BOTH endpoint pairs are selected.
    # One shared edge outweighs every possible improvement in the order tie-break.
    mini_edges = sorted(me)
    for i, j, rel in sorted(he):
        for s, t, other in mini_edges:
            if rel != other:
                continue
            for u, v in [(s, t), (t, s)] if rel in SYMMETRIC else [(s, t)]:
                if (i, u) in pair and (j, v) in pair:
                    y = len(cost)
                    cost.append(-len(ordered) - 1)
                    for x in (pair[i, u], pair[j, v]):
                        constrain({y: 1, x: -1}, -np.inf, 0)
    matrix = coo_matrix((data, (row, col)), shape=(len(lower), len(cost)))
    result = milp(
        cost,
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, lower, upper),
        options={"mip_rel_gap": 0.0},
    )
    if not result.success:
        raise RuntimeError(result.message)
    best = {i: j for (i, j), k in pair.items() if result.x[k] > 0.5}
    if len(best) != len(ordered) or len(set(best.values())) != len(best):
        raise ValueError("Invalid one-to-one assignment")
    return best, ordered


def matched_edges(human_edges, mini_edges, mapping):
    mapped = {
        edge(mapping[s], mapping[t], rel)
        for s, t, rel in human_edges
        if s in mapping and t in mapping
    }
    return mapped & mini_edges


def compare(human, mini):
    """Yield counts by label for structural matching and the order sensitivity."""
    best, ordered = align(human, mini)
    (h, he), (m, me) = human, mini
    for kind in sorted({k for _, k in [*h.values(), *m.values()]}):
        yield (
            ("nodes", kind),
            (
                sum(k == kind for _, k in h.values()),
                sum(k == kind for _, k in m.values()),
                sum(h[i][1] == kind for i in best),
            ),
        )
    # Also isolate disagreements about links between already matched nodes.
    paired = set(best.values())
    human_subgraph = {e for e in he if e[0] in best and e[1] in best}
    mini_subgraph = {e for e in me if e[0] in paired and e[1] in paired}
    for metric, mapping, left, right in (
        ("edges", best, he, me),
        ("edges_order", ordered, he, me),
        ("edges_paired", best, human_subgraph, mini_subgraph),
    ):
        shared = matched_edges(left, right, mapping)
        counts = [Counter(r for _, _, r in es) for es in (left, right, shared)]
        for label in sorted(counts[0].keys() | counts[1].keys()):
            yield (metric, label), tuple(c[label] for c in counts)


def load_cases():
    directory = HERE / "human"
    docs = {p.stem: json.loads(p.read_bytes()) for p in directory.glob("*.json")}
    expected = {
        (env, name)
        for env, d in docs.items()
        for name, trace in d["traces"].items()
        if trace["nodes"]
    }
    seen = set()
    for line in (HERE / "mini.jsonl").read_text().splitlines():
        mini = json.loads(line)
        env, name = mini["environment"], mini["case_id"]
        expected.remove((env, name))
        source = docs[env]["source_trace_ids"][name]
        if (
            source != mini.get("source_trial_id", mini["trace_id"])
            or mini["trace_id"] in seen
        ):
            raise ValueError(f"Trace mismatch or duplicate for {name}")
        seen.add(mini["trace_id"])
        draft = docs[env]["traces"][name]
        ratings = draft["checks"]
        if name == "wetlab-02":
            earlier = json.loads((directory / "earlier/wetlab-02.json").read_bytes())
            if (
                ratings
                or earlier["source_trace_id"] != source
                or earlier["case_id"] != name
            ):
                raise ValueError("Inconsistent Wetlab supplement")
            ratings = earlier["checks"]
        yield mini, draft, ratings
    if expected:
        raise ValueError(f"Unpaired human graphs {expected}")


def percent(numerator, denominator):
    return f"{100 * numerator / denominator:.2f}" if denominator else ""


def summarize(group):
    h, m, match, rated, exact = map(sum, zip(*group.values(), strict=True))
    return {
        "traces": len(group),
        "human": h,
        "mini": m,
        "matched": match,
        "precision_pct": percent(match, m),
        "recall_pct": percent(match, h),
        "f1_pct": percent(2 * match, h + m),
        "ratings": rated or "",
        "exact_pct": percent(exact, rated),
    }


def write_csv(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    summary = defaultdict(dict)
    traces = []
    for mini, draft, ratings in load_cases():
        env, name = mini["environment"], mini["case_id"]
        sample = "supplement" if env == "stargazer" else "mini"
        human = graph(draft, mini.get("message_map"))
        scores = {key: (*values, 0, 0) for key, values in compare(human, graph(mini))}
        for label, status in ratings.items():
            if label not in mini["checks"]:
                continue
            pred = mini["checks"][label]
            scores["checks", label] = (
                int(status == "present"),
                int(pred == "present"),
                int(status == pred == "present"),
                1,
                int(status == pred),
            )
        for (measure, label), values in scores.items():
            summary[sample, "all", measure, label][name] = values
        for measure in ("nodes", "edges", "edges_order", "edges_paired", "checks"):
            cells = [v for (k, _), v in scores.items() if k == measure]
            if not cells and measure == "checks":
                continue
            counts = tuple(map(sum, zip(*cells, strict=True))) if cells else (0,) * 5
            for group in ("all", env):
                summary[sample, group, measure, "all"][name] = counts
            traces.append(
                dict(
                    sample=sample,
                    environment=env,
                    case_id=name,
                    trace_id=mini["trace_id"],
                    measure=measure,
                    **summarize({name: counts}),
                )
            )
    write_csv(
        "agreement.csv",
        [
            dict(sample=s, environment=e, measure=m, label=k, **summarize(g))
            for (s, e, m, k), g in sorted(summary.items())
        ],
    )
    write_csv("by_trace.csv", traces)


if __name__ == "__main__":
    main()
