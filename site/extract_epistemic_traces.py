"""Seed the Explainers tab with traces from a local annotation checkpoint.

Selects a few annotated traces for every environment and level in the
checkpoint, computes graph motif counts with ``corral.epistemic_analysis``,
and writes ``site/epistemic_traces.js`` (``TRACE_DATA`` and ``EPISTEMIC_META``).

    uv run python site/extract_epistemic_traces.py /path/to/annotation/runs
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from pathlib import Path

from serve_annotations import Checkpoint, motif_fields

from corral.epistemic_analysis.epistemic_prompts import (
    ANTIPATTERN_DESCRIPTIONS,
    SUBGRAPH_DESCRIPTIONS,
)
from corral.epistemic_analysis.motif_witnesses import motif_witnesses

logger = logging.getLogger(__name__)
SITE = Path(__file__).resolve().parent
NODE_TEXT = 600  # node text shown in the panel; cited spans stay complete
MESSAGE_CLIP = 3_000  # characters kept beyond the last cited span
CHECK_DEFINITION = re.compile(r"Definition of `[^`]+`:\n(.+?)(?:\n\n|$)", re.S)


def check_definitions(root: Path) -> dict[str, str]:
    """First paragraph of each check definition; later runs override earlier ones."""
    definitions = {}
    for path in sorted(root.glob("*/checks/check-definitions.json")):
        for name, entry in json.loads(path.read_bytes()).items():
            match = CHECK_DEFINITION.search(entry.get("instructions", ""))
            if match:
                definitions[name] = " ".join(match.group(1).split())
    return definitions


def score(trace: dict) -> tuple:
    """Prefer traces with present checks, varied node types, and motifs."""
    present = sum(check["status"] == "present" for check in trace["checks"])
    types = len({node["type"] for node in trace["nodes"]})
    motifs = sum(1 for count in trace["subgraph_counts"].values() if count) + sum(
        1 for count in trace["antipattern_counts"].values() if count
    )
    return (present > 0, types + motifs + min(present, 4), -trace["n_nodes"])


def compact(nodes: list, edges: list, messages: list) -> list[dict]:
    """Clip unreferenced message tails and replace exact quotes with offsets.

    The explorer rebuilds each quote as ``content.slice(start, end)``. Quotes
    that do not match their recorded range are kept verbatim.
    """
    keep = [MESSAGE_CLIP] * len(messages)
    supports = [s for item in (*nodes, *edges) for s in item.get("support") or []]
    for s in supports:
        if isinstance(s.get("end"), int) and 0 <= s["msg_idx"] < len(messages):
            keep[s["msg_idx"]] = max(keep[s["msg_idx"]], s["end"])
    clipped = []
    for limit, message in zip(keep, messages, strict=True):
        content = message["content"]
        if len(content) > limit:
            content = (
                f"{content[:limit]}\n… [{len(content) - limit:,} characters omitted]"
            )
        clipped.append({**message, "content": content})
    for s in supports:
        start, end = s.get("start"), s.get("end")
        if (
            isinstance(start, int)
            and isinstance(end, int)
            and 0 <= s["msg_idx"] < len(messages)
            and messages[s["msg_idx"]]["content"][start:end] == s["quote"]
        ):
            del s["quote"]
    return clipped


def record(checkpoint: Checkpoint, identity: str, max_chars: int) -> dict | None:
    trace = checkpoint.trace(identity)
    nodes, edges = trace["nodes"], trace["edges"]
    if not nodes or not 6 <= len(nodes) <= 90:
        return None
    # Graph support offsets refer to the graph conversation when it differs.
    messages = compact(nodes, edges, trace["graph_messages"] or trace["messages"])
    if sum(len(message["content"]) for message in messages) > max_chars:
        return None
    meta = trace["metadata"]
    return {
        "id": identity,
        "model": meta["model"],
        "agent": meta["agent"],
        "env": meta["environment"],
        "level": str(meta["level"]),
        "task_id": meta["task_id"],
        "trial": meta["trial"],
        "n_nodes": len(nodes),
        "n_edges": len(edges),
        "nodes": [
            {
                **n,
                "text": n["text"]
                if len(n["text"]) <= NODE_TEXT
                else n["text"][:NODE_TEXT] + " …",
            }
            for n in nodes
        ],
        "edges": edges,
        "messages": [
            {"role": m["role"], "content": m["content"], "label": m["label"]}
            for m in messages
        ],
        "checks": trace["checks"],
        **motif_fields(*motif_witnesses(nodes, edges)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs",
        type=Path,
        help="Extracted annotation checkpoint (or its runs/ directory)",
    )
    parser.add_argument("--per-level", type=int, default=2)
    parser.add_argument("--max-chars", type=int, default=60_000)
    parser.add_argument("--out", type=Path, default=SITE / "epistemic_traces.js")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    checkpoint = Checkpoint(args.runs)
    groups = defaultdict(list)
    for row in checkpoint.catalog:
        if row["has_graph"]:
            groups[row["environment"], str(row["level"])].append(row)

    selected = []
    for (env, level), rows in sorted(groups.items()):
        candidates = []
        for row in sorted(rows, key=lambda row: row["id"]):
            trace = record(checkpoint, row["id"], args.max_chars)
            if trace:
                candidates.append(trace)
        candidates.sort(key=score, reverse=True)
        chosen, models = [], set()
        for trace in candidates:  # one trace per model where possible
            if trace["model"] not in models:
                chosen.append(trace)
                models.add(trace["model"])
            if len(chosen) == args.per_level:
                break
        logger.info("%s level %s: %d of %d graphs", env, level, len(chosen), len(rows))
        selected += chosen

    catalog = checkpoint.catalog
    meta = {
        "source": checkpoint.root.parent.name,
        "n_traces": len(catalog),
        "n_graphs": sum(row["has_graph"] for row in catalog),
        "environments": sorted({row["environment"] for row in catalog}),
        "models": sorted({row["model"] for row in catalog}),
        "check_definitions": check_definitions(checkpoint.root),
        "motif_descriptions": {**SUBGRAPH_DESCRIPTIONS, **ANTIPATTERN_DESCRIPTIONS},
        "productive_motifs": list(SUBGRAPH_DESCRIPTIONS),
        "breakdown_motifs": list(ANTIPATTERN_DESCRIPTIONS),
    }
    dump = lambda value: json.dumps(value, ensure_ascii=False, separators=(",", ":"))  # noqa: E731
    args.out.write_text(
        "// Generated by site/extract_epistemic_traces.py; do not edit.\n"
        f"const TRACE_DATA = {dump(selected)};\n"
        f"const EPISTEMIC_META = {dump(meta)};\n",
        encoding="utf-8",
    )
    logger.info(
        "Wrote %d traces to %s (%.1f MB)",
        len(selected),
        args.out,
        args.out.stat().st_size / 1e6,
    )


if __name__ == "__main__":
    main()
