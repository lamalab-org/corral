"""Run the blind Corral human annotation app on loopback."""

import argparse
import json
import os
import sys
import tempfile
from collections import defaultdict
from contextlib import suppress
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[3]
WEB = Path(__file__).resolve().parent / "web"
DEFAULT_STUDY = ROOT / ".corral/afm-human-review-20261209"
sys.path.insert(0, str(ROOT / "src"))
from agreement import compare  # noqa: E402
from transcript import display_message, split_saved_fields  # noqa: E402

from corral.epistemic_analysis.epistemic_prompts import (  # noqa: E402
    EDGE_ONTOLOGY,
    NODE_ONTOLOGY,
    NODE_RULES,
    PASS_A_SYSTEM,
    TRACE_CHECK_DEFINITIONS,
    TRACE_CHECK_STATUSES,
    graph_edge_question,
)
from corral.epistemic_analysis.ontology import relation_allowed  # noqa: E402
from corral.epistemic_analysis.pattern_scope import paired_neutral_results  # noqa: E402

ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
MAX_BODY = 24 * 1024 * 1024


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tool_events(messages):
    """Recover call IDs from the study's already verified call/result pairs."""
    by_dispatch = defaultdict(list)
    results = []
    for message in messages:
        _, _, fields = split_saved_fields(message["content"])
        index = message["msg_idx"]
        if message["role"] == "assistant":
            for call in fields.get("tool_calls", []):
                by_dispatch[index].append(
                    {
                        "call_index": index,
                        "call_id": call["id"],
                        "name": call["function"]["name"],
                    }
                )
        if message["call_message"] is not None:
            results.append((message, fields.get("tool_call_id")))
    for message, call_id in results:
        matches = [
            event
            for event in by_dispatch[message["call_message"]]
            if event["call_id"] == call_id and event["name"] == message["tool_name"]
        ]
        if len(matches) == 1:
            matches[0]["result_index"] = message["msg_idx"]
    return [event for events in by_dispatch.values() for event in events]


def write_json(path, data):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, encoding="utf-8", mode="w", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class Conflict(ValueError):
    pass


class Study:
    def __init__(self, path, output=None):
        self.catalog = read_json(path / "study.json")
        self.catalog["annotation_prompts"] = {
            "nodes": f"{PASS_A_SYSTEM.strip()}\n\n{NODE_ONTOLOGY.strip()}\n\n{NODE_RULES}",
            "edges": "\n\n".join(
                (
                    EDGE_ONTOLOGY.strip(),
                    graph_edge_question("<source_id>", "<target_id>", [])[
                        "instructions"
                    ],
                )
            ),
        }
        self.ids = tuple(t["id"] for t in self.catalog["traces"])
        self.traces = {
            identity: read_json(path / "traces" / f"{identity}.json")
            for identity in self.ids
        }
        self.messages = {
            identity: {message["msg_idx"]: message for message in trace["messages"]}
            for identity, trace in self.traces.items()
        }
        self.tool_events = {
            identity: tool_events(trace["messages"])
            for identity, trace in self.traces.items()
        }
        self.reference = read_json(path / "automatic-reference.json")
        assert self.reference["study_id"] == self.catalog["id"]
        assert set(self.reference["traces"]) == set(self.ids)
        self.machine_checks = self.load_machine_checks(
            path / "hf-machine-annotations.json"
        )
        self.catalog["trace_checks"] = {
            name: {
                "definition": definition,
                "statuses": [
                    status
                    for status in TRACE_CHECK_STATUSES
                    if status != "not_applicable" or name == "insufficient_validation"
                ],
            }
            for name, definition in TRACE_CHECK_DEFINITIONS.items()
            if self.machine_checks
        }
        self.output = output or path / "human-annotations.json"
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.report_path = self.output.with_name(f"{self.output.stem}-agreement.json")
        self.lock = Lock()
        if self.output.exists():
            state = read_json(self.output)
            if state["study_id"] != self.catalog["id"]:
                raise ValueError(f"{self.output} belongs to another study")
            self.state = {**state, "traces": self.validate_traces(state["traces"])}
        else:
            self.state = {
                "schema_version": 2,
                "study_id": self.catalog["id"],
                "revision": 0,
                "source_trace_ids": {
                    identity: self.reference["traces"][identity]["trace_id"]
                    for identity in self.ids
                },
                "updated_at": None,
                "finished_at": None,
                "traces": {
                    identity: {
                        "status": "in_progress",
                        "nodes": [],
                        "edges": [],
                        "notes": "",
                        "neutral_results": {},
                        "checks": {},
                    }
                    for identity in self.ids
                },
            }
            write_json(self.output, self.state)

    def load_machine_checks(self, path):
        if not path.exists():
            return {}
        results = {}
        for row in read_json(path)["traces"]:
            identity = row["sample"]
            trace = self.reference["traces"][identity]
            checks = row["behavioral_checks"]["results"]
            if (
                row["trace_id"] != trace["trace_id"]
                or row["graph_sha256"] != trace["graph_sha256"]
                or checks.keys() != TRACE_CHECK_DEFINITIONS.keys()
            ):
                raise ValueError(f"Behavioral check reference differs from {identity}.")
            results[identity] = checks
        if results.keys() != self.reference["traces"].keys():
            raise ValueError("Behavioral check reference does not cover this study.")
        return results

    def displayed_trace(self, identity):
        trace = self.traces[identity]
        result = {
            **trace,
            "messages": [display_message(msg) for msg in trace["messages"]],
        }
        if self.state["finished_at"] and identity in self.machine_checks:
            result["machine_checks"] = self.machine_checks[identity]
        return result

    def validate_traces(self, traces):
        if not isinstance(traces, dict) or set(traces) != set(self.ids):
            raise ValueError("Annotation file must cover the selected traces.")
        cleaned = {}
        for identity, trace in traces.items():
            status, notes = trace["status"], trace["notes"]
            if (
                status not in {"in_progress", "complete"}
                or not isinstance(notes, str)
                or len(notes) > 40000
            ):
                raise ValueError(f"Invalid notes or completion state for {identity}.")
            checks = trace.get("checks", {})
            if not isinstance(checks, dict) or any(
                name not in self.catalog["trace_checks"]
                or status not in self.catalog["trace_checks"][name]["statuses"]
                for name, status in checks.items()
            ):
                raise ValueError(f"Invalid behavioral check rating for {identity}.")
            nodes, edges = [], []
            ids, labels, links = {}, set(), set()
            for item in trace["nodes"]:
                node_id, kind = item["node_id"], item["type"]
                if (
                    not isinstance(node_id, str)
                    or not node_id
                    or len(node_id) > 70
                    or node_id in ids
                ):
                    raise ValueError("A node ID is missing or repeated.")
                if len(item["support"]) != 1:
                    raise ValueError("Select one source passage for each node.")
                selection = item["support"][0]
                msg_idx, start, end = (
                    selection[k] for k in ("msg_idx", "start", "end")
                )
                if any(type(n) is not int for n in (msg_idx, start, end)):
                    raise ValueError("Source coordinates must be integer offsets.")
                msg = self.messages[identity].get(msg_idx)
                if (
                    not msg
                    or kind not in msg["allowed_types"]
                    or not 0 <= start < end <= len(msg["content"])
                ):
                    raise ValueError(
                        f"{kind} is not valid for that selection in m{msg_idx}."
                    )
                quote = msg["content"][start:end]
                if not quote.strip() or (kind, msg_idx, start, end) in labels:
                    raise ValueError(
                        "That selection is empty or already has the label."
                    )
                labels.add((kind, msg_idx, start, end))
                node = {
                    "node_id": node_id,
                    "type": kind,
                    "time": msg_idx,
                    "text": " ".join(quote.split()),
                    "support": [
                        {"msg_idx": msg_idx, "start": start, "end": end, "quote": quote}
                    ],
                }
                if kind == "E":
                    node["evidence_origin"] = msg["evidence_origin"]
                if kind in {"J", "H"}:
                    node["shared_support_id"] = f"{msg_idx}:{start}:{end}"
                ids[node_id] = node
                nodes.append(node)
            neutral = paired_neutral_results(nodes, self.tool_events[identity])
            for node in nodes:
                if node["type"] == "E" and node["time"] in neutral:
                    node["neutral_tool_call_id"] = neutral[node["time"]]
            for item in trace["edges"]:
                src, dst, relation = (item[k] for k in ("src", "dst", "relation"))
                key = (src, dst, relation)
                if src == dst or src not in ids or dst not in ids or key in links:
                    raise ValueError("An edge has invalid or duplicate endpoints.")
                if not relation_allowed(relation, ids[src], ids[dst]):
                    raise ValueError(f"{relation} is not allowed for those endpoints.")
                if (
                    relation == "observes"
                    and self.messages[identity][ids[dst]["time"]]["call_message"]
                    != ids[src]["time"]
                ):
                    raise ValueError(
                        "An observation must link to its recorded dispatch."
                    )
                links.add(key)
                edges.append(
                    {
                        "src": src,
                        "dst": dst,
                        "relation": relation,
                        "time": max(ids[src]["time"], ids[dst]["time"]),
                        "support": ids[src]["support"] + ids[dst]["support"],
                    }
                )
            cleaned[identity] = {
                "status": status,
                "notes": notes,
                "nodes": sorted(
                    nodes,
                    key=lambda n: (
                        n["time"],
                        n["support"][0]["start"],
                        n["support"][0]["end"],
                    ),
                ),
                "edges": edges,
                "checks": checks,
                "neutral_results": {
                    str(index): call_id for index, call_id in neutral.items()
                },
            }
        return cleaned

    def save(self, payload):
        with self.lock:
            if self.state["finished_at"]:
                raise Conflict("The submitted human pass has been sealed.")
            if payload["revision"] != self.state["revision"]:
                raise Conflict(
                    "Another tab saved newer changes. Reload this tab before editing."
                )
            traces = self.validate_traces(payload["traces"])
            updated = {
                **self.state,
                "schema_version": 2,
                "traces": traces,
                "revision": self.state["revision"] + 1,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            write_json(self.output, updated)
            self.state = updated
            return {
                "revision": updated["revision"],
                "updated_at": updated["updated_at"],
                "neutral_results": {
                    identity: row["neutral_results"] for identity, row in traces.items()
                },
            }

    def finish(self, payload):
        with self.lock:
            if self.state["finished_at"]:
                return self.result()
            if payload["revision"] != self.state["revision"]:
                raise Conflict("Reload the latest saved annotation before scoring.")
            if any(
                row["status"] != "complete" for row in self.state["traces"].values()
            ):
                raise ValueError("Mark all traces complete before comparing.")
            sealed = {
                **self.state,
                "finished_at": datetime.now(timezone.utc).isoformat(),
            }
            # Seal the exact human pass before exposing any score.
            write_json(self.output, sealed)
            self.state = sealed
            return self.result()

    def result(self):
        if not self.state["finished_at"]:
            raise Conflict("Finish the blind pass to view agreement.")
        result = compare(
            self.state["traces"],
            self.reference["traces"],
            self.traces,
            self.catalog["node_types"],
            self.catalog["relations"],
            self.tool_events,
        )
        result.update(
            study_id=self.catalog["id"],
            finished_at=self.state["finished_at"],
            annotation_revision=self.state["revision"],
            automatic_source=self.reference["source"],
        )
        if self.machine_checks:
            by_check = {
                name: {"rated": 0, "matched": 0}
                for name in self.catalog["trace_checks"]
            }
            for identity, trace in self.state["traces"].items():
                for name, status in trace["checks"].items():
                    by_check[name]["rated"] += 1
                    by_check[name]["matched"] += (
                        status == self.machine_checks[identity][name]["status"]
                    )
            rated = sum(item["rated"] for item in by_check.values())
            matched = sum(item["matched"] for item in by_check.values())
            result["behavioral_checks"] = {
                "rated": rated,
                "matched": matched,
                "agreement": matched / rated if rated else None,
                "by_check": by_check,
            }
        write_json(self.report_path, result)
        return result


def handler_for(study, port):
    host = f"127.0.0.1:{port}"

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, status, value, content_type, name=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(value)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'"
            )
            if name:
                self.send_header(
                    "Content-Disposition", f'attachment; filename="{name}"'
                )
            self.end_headers()
            self.wfile.write(value)

        def json(self, data, status=200, name=None):
            self.send_bytes(
                status,
                json.dumps(data, ensure_ascii=False).encode(),
                "application/json",
                name,
            )

        def do_GET(self):
            if self.headers.get("Host") != host:
                return self.json(
                    {"error": "Open the app at its configured loopback address."}, 403
                )
            path = urlsplit(self.path).path
            if path in ASSETS:
                file, content_type = ASSETS[path]
                return self.send_bytes(200, (WEB / file).read_bytes(), content_type)
            if path == "/api/study":
                return self.json(study.catalog)
            if (
                path.startswith("/api/trace/")
                and path.rsplit("/", 1)[-1] in study.traces
            ):
                return self.json(study.displayed_trace(path.rsplit("/", 1)[-1]))
            if path == "/api/annotations":
                return self.json(study.state)
            if path == "/annotations.json":
                return self.json(study.state, name="human-annotations.json")
            if path in {"/api/agreement", "/agreement.json"}:
                with study.lock:
                    try:
                        return self.json(
                            study.result(),
                            name="agreement.json"
                            if path == "/agreement.json"
                            else None,
                        )
                    except Conflict as exc:
                        return self.json({"error": str(exc)}, 409)
            return self.json({"error": "Page not found."}, 404)

        def do_PUT(self):
            return self.update("/api/annotations", study.save)

        def do_POST(self):
            return self.update("/api/finish", study.finish)

        def update(self, path, action):
            if self.path != path:
                return self.json({"error": "Page not found."}, 404)
            if (
                self.headers.get("Host") != host
                or self.headers.get("Origin") != f"http://{host}"
                or self.headers.get_content_type() != "application/json"
            ):
                return self.json(
                    {"error": "Local same-origin JSON access is required."}, 403
                )
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY:
                    raise ValueError("The annotation request is empty or too large.")
                return self.json(action(json.loads(self.rfile.read(length))))
            except Conflict as exc:
                return self.json({"error": str(exc)}, 409)
            except (KeyError, TypeError, ValueError) as exc:
                return self.json({"error": str(exc)}, 400)
            except OSError:
                return self.json({"error": "Could not write the annotation file."}, 500)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional alternative annotation JSON for another pass",
    )
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    study = Study(args.study.resolve(), args.output.resolve() if args.output else None)
    with ThreadingHTTPServer(
        ("127.0.0.1", args.port), handler_for(study, args.port)
    ) as server:
        print(f"AFM annotation app  http://127.0.0.1:{args.port}/", flush=True)  # noqa: T201
        print(f"Human annotation JSON  {study.output}", flush=True)  # noqa: T201
        with suppress(KeyboardInterrupt):
            server.serve_forever()


if __name__ == "__main__":
    main()
