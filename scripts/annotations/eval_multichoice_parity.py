"""Compare binary pairwise vs. multi-choice graph extraction parity.

Computes per-type node F1 (including dual-label spans and Commitment `C`),
per-relation edge F1 (including high-fan-in `informs` recall), and downstream
antipattern agreement (exact match, F1, and Cohen's kappa) between reference
binary-extracted graphs and multi-choice graphs.
"""

from __future__ import annotations

# CLI reports are intentionally printed to stdout.
# ruff: noqa: T201
import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from corral.epistemic_analysis.patterns import (
    DESCRIPTIVE_ANTIPATTERNS,
    detect_antipatterns_local,
)


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (
        2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _cohen_kappa(pairs: list[tuple[bool, bool]]) -> float:
    if not pairs:
        return 1.0
    n = len(pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    pa_pos = sum(1 for a, _ in pairs if a) / n
    pb_pos = sum(1 for _, b in pairs if b) / n
    pe = pa_pos * pb_pos + (1.0 - pa_pos) * (1.0 - pb_pos)
    if pe >= 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def _node_sig(node: dict[str, Any]) -> tuple[int, str, str]:
    text = " ".join(str(node.get("text", "")).split()).casefold()[:120]
    return (int(node.get("time", -1)), str(node.get("type", "")), text)


def _edge_sigs(
    nodes: list[dict[str, Any]], edges: list[dict[str, Any]]
) -> Counter[tuple[int, str, str, int, str]]:
    by_id = {n["node_id"]: n for n in nodes if "node_id" in n}
    sigs: Counter[tuple[int, str, str, int, str]] = Counter()
    for edge in edges:
        src = by_id.get(edge.get("src"))
        dst = by_id.get(edge.get("dst"))
        if src is None or dst is None:
            continue
        sigs[
            (
                int(src.get("time", -1)),
                str(src.get("type", "")),
                str(edge.get("relation", "")),
                int(dst.get("time", -1)),
                str(dst.get("type", "")),
            )
        ] += 1
    return sigs


def compare_graph_pairs(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    """Compare (binary_graph, multichoice_graph) pairs across traces."""
    node_counts: dict[str, list[int]] = {}
    edge_counts: dict[str, list[int]] = {}
    ap_pairs: list[tuple[bool, bool]] = []
    ap_tp = ap_fp = ap_fn = 0

    for ref_graph, cand_graph in pairs:
        ref_nodes = ref_graph.get("nodes", [])
        cand_nodes = cand_graph.get("nodes", [])
        ref_edges = ref_graph.get("edges", [])
        cand_edges = cand_graph.get("edges", [])

        ref_n_by_type: dict[str, Counter[tuple[int, str, str]]] = {}
        cand_n_by_type: dict[str, Counter[tuple[int, str, str]]] = {}
        for n in ref_nodes:
            sig = _node_sig(n)
            ref_n_by_type.setdefault(sig[1], Counter())[sig] += 1
        for n in cand_nodes:
            sig = _node_sig(n)
            cand_n_by_type.setdefault(sig[1], Counter())[sig] += 1

        for ntype in sorted(set(ref_n_by_type) | set(cand_n_by_type)):
            r_c = ref_n_by_type.get(ntype, Counter())
            c_c = cand_n_by_type.get(ntype, Counter())
            tp = sum((r_c & c_c).values())
            fp = sum((c_c - r_c).values())
            fn = sum((r_c - c_c).values())
            acc = node_counts.setdefault(ntype, [0, 0, 0])
            acc[0] += tp
            acc[1] += fp
            acc[2] += fn

        r_e = _edge_sigs(ref_nodes, ref_edges)
        c_e = _edge_sigs(cand_nodes, cand_edges)
        rels = {sig[2] for sig in r_e} | {sig[2] for sig in c_e}
        for rel in sorted(rels):
            r_sub = Counter({k: v for k, v in r_e.items() if k[2] == rel})
            c_sub = Counter({k: v for k, v in c_e.items() if k[2] == rel})
            tp = sum((r_sub & c_sub).values())
            fp = sum((c_sub - r_sub).values())
            fn = sum((r_sub - c_sub).values())
            acc = edge_counts.setdefault(rel, [0, 0, 0])
            acc[0] += tp
            acc[1] += fp
            acc[2] += fn

        ref_ap = detect_antipatterns_local(ref_nodes, ref_edges)
        cand_ap = detect_antipatterns_local(cand_nodes, cand_edges)
        for name in sorted(set(ref_ap) | set(cand_ap)):
            if name in DESCRIPTIVE_ANTIPATTERNS:
                continue
            r_active = bool(ref_ap.get(name, 0))
            c_active = bool(cand_ap.get(name, 0))
            ap_pairs.append((r_active, c_active))
            if r_active and c_active:
                ap_tp += 1
            elif not r_active and c_active:
                ap_fp += 1
            elif r_active and not c_active:
                ap_fn += 1

    return {
        "traces": len(pairs),
        "nodes_by_type": {k: _prf(*v) for k, v in sorted(node_counts.items())},
        "edges_by_relation": {k: _prf(*v) for k, v in sorted(edge_counts.items())},
        "actionable_antipatterns": {
            **_prf(ap_tp, ap_fp, ap_fn),
            "cohen_kappa": _cohen_kappa(ap_pairs),
            "exact_agreement": (
                sum(1 for a, b in ap_pairs if a == b) / len(ap_pairs)
                if ap_pairs
                else 1.0
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary-dir", type=Path, required=True)
    parser.add_argument("--multichoice-dir", type=Path, required=True)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    pairs = []
    for ref_path in sorted(args.binary_dir.glob("*.json")):
        cand_path = args.multichoice_dir / ref_path.name
        if cand_path.exists():
            pairs.append(
                (
                    json.loads(ref_path.read_text(encoding="utf-8")),
                    json.loads(cand_path.read_text(encoding="utf-8")),
                )
            )
    if not pairs:
        raise SystemExit("No matching graph JSON filenames found between directories.")
    report = compare_graph_pairs(pairs)
    if args.as_json:
        print(json.dumps(report, indent=2))
        return
    ap = report["actionable_antipatterns"]
    print(
        f"Compared {report['traces']} traces | Actionable Antipatterns: "
        f"F1={ap['f1']:.3f} kappa={ap['cohen_kappa']:.3f} agree={ap['exact_agreement']:.1%}"
    )
    for section in ("nodes_by_type", "edges_by_relation"):
        print(f"\n{section}:")
        for key, stats in report[section].items():
            print(
                f"  {key:14s} P={stats['precision']:.3f} R={stats['recall']:.3f} "
                f"F1={stats['f1']:.3f} (tp={stats['tp']} fp={stats['fp']} fn={stats['fn']})"
            )


if __name__ == "__main__":
    main()
