"""Load and validate human and Mini annotations for message-level agreement."""

import json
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


def human_exports():
    for path in (HERE / "human").glob("*.json"):
        yield path.stem, json.loads(path.read_bytes())


def load_cases():
    directory = HERE / "human"
    docs = dict(human_exports())
    expected = {
        (env, name)
        for env, d in docs.items()
        for name, trace in d["traces"].items()
        if trace["nodes"]
    }
    seen = set()
    seen_sources = set()
    for line in (HERE / "mini.jsonl").read_text().splitlines():
        mini = json.loads(line)
        env, name = mini["environment"], mini["case_id"]
        expected.remove((env, name))
        source = docs[env]["source_trace_ids"][name]
        if (
            source != mini.get("source_trial_id", mini["trace_id"])
            or mini["trace_id"] in seen
            or source in seen_sources
        ):
            raise ValueError(f"Trace mismatch or duplicate for {name}")
        seen.add(mini["trace_id"])
        seen_sources.add(source)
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
