"""Browse an extracted CORRAL annotation checkpoint on the local machine."""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)
ASSETS = Path(__file__).resolve().with_name("epistemic")
STATIC = {
    "/": (ASSETS / "index.html", "text/html; charset=utf-8"),
    "/app.js": (ASSETS / "app.js", "text/javascript; charset=utf-8"),
    "/styles.css": (ASSETS / "styles.css", "text/css; charset=utf-8"),
    "/corral_logo.png": (ASSETS.parent / "corral_logo.png", "image/png"),
}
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


class Checkpoint:
    def __init__(self, root):
        self.root = root.resolve()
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
            if name in evidence_keys:
                evidence = self.artifact(
                    batch, evidence_receipt, "evidence", evidence_keys[name]
                )
                explanation = evidence.get("explanation", "")
            checks.append(
                {"name": name, "status": label["status"], "explanation": explanation}
            )

        nodes, edges, graph_messages = None, [], None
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
        return {
            "id": identity,
            "metadata": row,
            "messages": messages,
            "graph_messages": graph_messages,
            "checks": checks,
            "nodes": nodes,
            "edges": edges,
        }


def handler_for(checkpoint):
    catalog = json.dumps(checkpoint.catalog, ensure_ascii=False).encode()

    class Handler(BaseHTTPRequestHandler):
        def send_data(self, data, content_type):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'self'; style-src 'self'; "
                "img-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            host = self.headers.get("Host", "")
            port = self.server.server_port
            if host not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                self.send_error(403)
                return
            path = urlsplit(self.path).path
            if path in STATIC:
                file, content_type = STATIC[path]
                self.send_data(file.read_bytes(), content_type)
            elif path == "/api/catalog":
                self.send_data(catalog, "application/json")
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
                self.send_data(data, "application/json")
            else:
                self.send_error(404)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Extracted annotation/runs directory")
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    checkpoint = Checkpoint(args.runs)
    counts = Counter(row["has_graph"] for row in checkpoint.catalog)
    with ThreadingHTTPServer(
        ("127.0.0.1", args.port), handler_for(checkpoint)
    ) as server:
        logger.info(
            "Browse %s traces (%s graphs) at http://127.0.0.1:%s/",
            f"{len(checkpoint.catalog):,}",
            f"{counts[True]:,}",
            server.server_port,
        )
        server.serve_forever()


if __name__ == "__main__":
    main()
