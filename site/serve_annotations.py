"""Browse an extracted CORRAL annotation checkpoint on the local machine.

Serves the site with its Explainers tab connected to the checkpoint, and an API
that the published explainer can also connect to from the browser:

    uv run python site/serve_annotations.py /path/to/annotation/runs
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

try:  # Motif counts are optional when the corral package is not installed.
    from corral.epistemic_analysis.motif_witnesses import motif_witnesses
except ImportError:  # pragma: no cover
    motif_witnesses = None

logger = logging.getLogger(__name__)
SITE = Path(__file__).resolve().parent
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".png": "image/png",
}
PUBLISHED_ORIGIN = "https://lamalab-org.github.io"
LOCAL_ORIGIN = re.compile(r"http://(127\.0\.0\.1|localhost)(:\d+)?")
API_CSP = "default-src 'none'; frame-ancestors 'none'"
TRACE_ID = re.compile(r"[a-f0-9]{24}")
METADATA = ("environment", "task_id", "model", "agent", "level", "trial")


def read(path):
    return json.loads(path.read_bytes())


def completed(path):
    if not path.is_file():
        return None
    receipt = read(path)
    return receipt if receipt["state"] in {"complete", "requires_review"} else None


def under(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Checkpoint reference leaves the run directory")
    return path


def project_messages(messages, sources):
    return [
        {
            "role": message["role"],
            "content": message["content"],
            "label": source.get("tool_name") or source.get("name"),
        }
        for message, source in zip(messages, sources, strict=True)
    ]


def motif_fields(productive, breakdown):
    """Counts and highlightable node groups in the explorer's trace format."""
    return {
        "subgraph_counts": {k: len(v) for k, v in productive.items()},
        "subgraph_nodes": productive,
        "antipattern_counts": {k: len(v) for k, v in breakdown.items()},
        "antipattern_nodes": breakdown,
    }


class Checkpoint:
    def __init__(self, root):
        self.root = root.resolve()
        # Accept the checkpoint directory as well as its runs/ subdirectory.
        if (self.root / "runs").is_dir() and not any(
            self.root.glob("mini-v2-complete-*")
        ):
            self.root = self.root / "runs"
        runs = {}
        for prefix in (
            "mini-v2-complete-",
            "mini-v2-checks-update-",
            "mini-v2-additions-",
        ):
            matches = sorted(self.root.glob(f"{prefix}*/manifest.json"))
            if len(matches) != 1:
                raise ValueError(f"Expected one {prefix} run under {self.root}")
            runs[prefix] = matches[0].parent
        original = runs["mini-v2-complete-"]
        updated = runs["mini-v2-checks-update-"]
        additions = runs["mini-v2-additions-"]
        self.traces = {}
        for source, batch in (
            (original, updated / "combined"),
            (additions, additions / "checks"),
        ):
            for job in read(source / "manifest.json")["selection"]:
                identity = job["id"]
                if not TRACE_ID.fullmatch(identity) or identity in self.traces:
                    raise ValueError(f"Invalid or duplicate trace ID: {identity}")
                graph = completed(source / "graphs" / "completed" / f"{identity}.json")
                evidence = completed(
                    batch / "completed" / "evidence" / f"{identity}.json"
                )
                row = {
                    "id": identity,
                    **{key: job["origin"].get(key, "") for key in METADATA},
                    "has_graph": graph is not None,
                    "has_evidence": bool(evidence and evidence["evidence"]),
                }
                self.traces[identity] = row, source, batch, graph, evidence
        # Non-absent check statuses for the Checks tab; absent is implied.
        for identity, (row, *_rest) in self.traces.items():
            row["checks"] = {
                name: status
                for name, status in self.check_statuses(identity)
                if status != "absent"
            }

        self.catalog = sorted(
            (entry[0] for entry in self.traces.values()),
            key=lambda row: (
                not row["has_graph"] or not row["has_evidence"],
                row["environment"],
                row["task_id"],
                row["id"],
            ),
        )

    def artifact(self, batch, receipt, kind, fingerprint):
        if not re.fullmatch(r"[a-f0-9]{64}", fingerprint):
            raise ValueError("Invalid annotation artifact fingerprint")
        path = (
            Path("artifacts")
            / f"gpu-{int(receipt['gpu'])}"
            / kind
            / f"{fingerprint}.json"
        )
        # Combined results can use symlinks into either historical run.
        return read(under(self.root, batch.relative_to(self.root) / path))

    def check_statuses(self, identity):
        _row, _source, batch, _graph, _evidence = self.traces[identity]
        labels = completed(batch / "completed" / "labels" / f"{identity}.json")
        if labels is None:
            return []
        return [
            (name, self.artifact(batch, labels, "labels", fingerprint)["status"])
            for name, fingerprint in labels["labels"].items()
        ]

    def trace(self, identity):
        row, source, batch, graph_receipt, evidence_receipt = self.traces[identity]
        original = read(source / "inputs" / f"{identity}.json")["trace"]
        messages = project_messages(original["messages"], original["message_sources"])
        labels = completed(batch / "completed" / "labels" / f"{identity}.json")
        if labels is None:
            raise ValueError(f"No completed label receipt for {identity}")
        evidence_keys = evidence_receipt["evidence"] if evidence_receipt else {}
        checks = []
        for name, fingerprint in labels["labels"].items():
            label = self.artifact(batch, labels, "labels", fingerprint)
            explanation = ""
            support = label.get("support") or []
            if name in evidence_keys:
                evidence = self.artifact(
                    batch, evidence_receipt, "evidence", evidence_keys[name]
                )
                explanation = evidence.get("explanation", "")
                support = evidence.get("evidence") or support
            check = {
                "name": name,
                "status": label["status"],
                "explanation": explanation,
            }
            # Check and graph transcripts can differ. Carry the quoted text so
            # the reader can verify it against the conversation on display.
            quotes = [s for s in support if isinstance(s, dict) and s.get("quote")]
            if quotes:
                check["support"] = quotes
            checks.append(check)

        nodes, edges, graph_messages, motifs = None, [], None, {}
        if graph_receipt:
            graph_root = source / "graphs"
            graph = read(under(graph_root, graph_receipt["graph"]))
            nodes = [
                {
                    key: node[key]
                    for key in ("node_id", "type", "text", "time", "support")
                }
                for node in graph["nodes"]
            ]
            edges = [
                {key: edge[key] for key in ("src", "dst", "relation", "support")}
                for edge in graph["edges"]
            ]
            if graph["messages"] != original["messages"]:
                graph_messages = project_messages(
                    graph["messages"], graph["message_sources"]
                )
            if motif_witnesses:
                motifs = motif_fields(*motif_witnesses(nodes, edges))
        return {
            "id": identity,
            "metadata": row,
            "messages": messages,
            "graph_messages": graph_messages,
            "checks": checks,
            "nodes": nodes,
            "edges": edges,
            **motifs,
        }


def static_file(path):
    """Top-level site files only; "/" is the site's index page."""
    name = path.lstrip("/") or "index.html"
    if "/" in name or name.startswith("."):
        return None
    file = SITE / name
    content_type = CONTENT_TYPES.get(file.suffix)
    return (file, content_type) if content_type and file.is_file() else None


def handler_for(checkpoint, allowed_origins):
    catalog = json.dumps(checkpoint.catalog, ensure_ascii=False).encode()

    class Handler(BaseHTTPRequestHandler):
        def cors_headers(self):
            origin = self.headers.get("Origin", "")
            if origin in allowed_origins or LOCAL_ORIGIN.fullmatch(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                # Chrome's Private Network Access preflight for public pages.
                self.send_header("Access-Control-Allow-Private-Network", "true")

        def send_data(self, data, content_type, csp=None):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if csp:
                self.send_header("Content-Security-Policy", csp)
            self.cors_headers()
            self.end_headers()
            self.wfile.write(data)

        def trusted_host(self):
            port = self.server.server_port
            if self.headers.get("Host", "") in {
                f"127.0.0.1:{port}",
                f"localhost:{port}",
            }:
                return True
            self.send_error(403)
            return False

        def do_OPTIONS(self):
            if not self.trusted_host():
                return
            self.send_response(204)
            self.cors_headers()
            self.send_header("Access-Control-Allow-Methods", "GET")
            self.send_header("Access-Control-Allow-Headers", "Accept")
            self.send_header("Access-Control-Max-Age", "600")
            self.end_headers()

        def do_GET(self):
            if not self.trusted_host():
                return
            path = urlsplit(self.path).path
            if path == "/api/catalog":
                self.send_data(catalog, "application/json", API_CSP)
            elif path.startswith("/api/traces/"):
                identity = path.removeprefix("/api/traces/")
                if identity not in checkpoint.traces:
                    self.send_error(404)
                    return
                try:
                    data = json.dumps(
                        checkpoint.trace(identity), ensure_ascii=False
                    ).encode()
                except (OSError, KeyError, ValueError) as error:
                    self.log_error("Could not read trace %s: %s", identity, error)
                    self.send_error(500, "Could not read the checkpoint trace")
                    return
                self.send_data(data, "application/json", API_CSP)
            elif static := static_file(path):
                file, content_type = static
                self.send_data(file.read_bytes(), content_type)
            else:
                self.send_error(404)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs",
        type=Path,
        help="Extracted annotation checkpoint (or its runs/ directory)",
    )
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[PUBLISHED_ORIGIN],
        help="Site origin allowed to read the API (default: the published site)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("Loading the checkpoint and its check labels…")
    checkpoint = Checkpoint(args.runs)
    counts = Counter(row["has_graph"] for row in checkpoint.catalog)
    with ThreadingHTTPServer(
        ("127.0.0.1", args.port), handler_for(checkpoint, set(args.allow_origin))
    ) as server:
        logger.info(
            "Browse %s traces (%s graphs) at http://127.0.0.1:%s/#explainers",
            f"{len(checkpoint.catalog):,}",
            f"{counts[True]:,}",
            server.server_port,
        )
        server.serve_forever()


if __name__ == "__main__":
    main()
