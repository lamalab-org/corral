"""Run ML Opt and Retro reviews on consecutive loopback ports.

Run python reports/human_annotation/app/server.py for both bundled studies.
Use --study PATH for one prepared study or --studies-dir PATH for a collection.
Bundled studies save new drafts under .corral/human-annotation, separate from
the archived human exports. Use --output FILE with --study for a separate pass.
"""

import argparse
import json
import os
import tempfile
from collections import defaultdict
from contextlib import ExitStack, suppress
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from urllib.parse import urlsplit

if __package__:
    from .comparison import compare, neutral_results
    from .transcript import display_message, split_saved_fields
else:
    from comparison import compare, neutral_results
    from transcript import display_message, split_saved_fields

HERE = Path(__file__).resolve().parent
WEB = HERE / "web"
BUNDLED = HERE / "studies"
DRAFTS = HERE.parents[2] / ".corral/human-annotation"
GUIDELINES = json.loads((HERE / "guidelines.json").read_bytes())
TRACE_CHECK_DEFINITIONS = GUIDELINES["definitions"]
TRACE_CHECK_STATUSES = GUIDELINES["statuses"]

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
        node_types = self.catalog["node_types"]
        node_types["E"]["definition"] = node_types["E"]["definition"].replace(
            "All Observation messages receive E and only E. ", ""
        )
        node_types["N"]["definition"] += (
            " Use N on tool outputs that give routine status, receipts, or incidental feedback."
        )
        self.catalog["annotation_prompts"] = GUIDELINES["annotation_prompts"]
        self.allowed_relations = {
            tuple(rule) for rule in self.catalog["allowed_relations"]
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
        for identity, events in self.tool_events.items():
            for event in events:
                if "result_index" in event:
                    labels = self.messages[identity][event["result_index"]][
                        "allowed_types"
                    ]
                    if "N" not in labels:
                        labels.append("N")
        reference_path = path / "automatic-reference.json"
        self.reference = read_json(reference_path) if reference_path.is_file() else None
        self.catalog["model_view_available"] = self.reference is not None
        source_trace_ids = self.catalog.pop("source_trace_ids", None)
        if self.reference is not None:
            if self.reference["study_id"] != self.catalog["id"] or set(
                self.reference["traces"]
            ) != set(self.ids):
                raise ValueError("Reference and study must cover the same trials.")
            reference_ids = {
                identity: self.reference["traces"][identity]["trace_id"]
                for identity in self.ids
            }
            if source_trace_ids is not None and source_trace_ids != reference_ids:
                raise ValueError("Study and reference source trace IDs differ.")
            source_trace_ids = reference_ids
        if not isinstance(source_trace_ids, dict) or set(source_trace_ids) != set(
            self.ids
        ):
            raise ValueError("Every sample requires a source trace ID.")
        plot_sources = self.catalog.pop("system_comparison_source_trace_ids", {})
        plot_dir = path / "system-comparison"
        self.system_comparisons = {
            identity: plot
            for identity in self.ids
            if plot_sources.get(identity) == source_trace_ids[identity]
            and (plot := plot_dir / f"{identity}.png").is_file()
        }
        self.system_comparison_plots = {
            plot.name: plot for plot in self.system_comparisons.values()
        }
        self.fit_histories = {}
        history_file = plot_dir / "fit-history.json"
        if self.system_comparisons and history_file.is_file():
            for identity, history in read_json(history_file).items():
                if (
                    identity not in self.system_comparisons
                    or history["source_trace_id"] != source_trace_ids[identity]
                ):
                    continue
                plots = [
                    plot_dir / f"{identity}-fit-{index}.png"
                    for index in range(1, len(history["fits"]) + 1)
                ]
                if all(plot.is_file() for plot in plots):
                    self.system_comparison_plots.update(
                        (plot.name, plot) for plot in plots
                    )
                    self.fit_histories[identity] = {
                        "truth_planet_count": history["truth_planet_count"],
                        "fits": [
                            {**fit, "plot": f"/system-comparison/{plot.name}"}
                            for fit, plot in zip(history["fits"], plots, strict=True)
                        ],
                    }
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
                "human_only": not self.machine_checks,
            }
            for name, definition in TRACE_CHECK_DEFINITIONS.items()
            if self.machine_checks or self.reference is None
        }
        self.catalog["trace_checks"]["scientific_support"] = {
            "label": "Scientific support",
            "definition": (
                "Assess whether the submitted answer's material claims are supported by the "
                "task-provided data, recorded observations, and sound reasoning available at "
                "submission. Judge support independently of the benchmark score.\n\n"
                "Present: The evidence and reasoning justify the material claims at the stated "
                "level of confidence. Credit sound derivations and relevant validation.\n"
                "Absent: The recorded trace leaves a material claim unsupported, relies on an "
                "invalid inference, or leaves material conflicting evidence unresolved.\n"
                "Uncertain: Missing or ambiguous records prevent a reliable judgment."
            ),
            "statuses": ["present", "absent", "uncertain"],
            "human_only": True,
        }
        if output is None and path.resolve().parent == BUNDLED:
            output = DRAFTS / path.name / "human-annotations.json"
        self.output = output or path / "human-annotations.json"
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.report_path = self.output.with_name(f"{self.output.stem}-agreement.json")
        self.lock = Lock()
        if self.output.exists():
            state = read_json(self.output)
            if (
                state["study_id"] != self.catalog["id"]
                or state.get("source_trace_ids") != source_trace_ids
            ):
                raise ValueError(f"{self.output} belongs to another study")
            self.state = {**state, "traces": self.validate_traces(state["traces"])}
        else:
            self.state = {
                "schema_version": 2,
                "study_id": self.catalog["id"],
                "revision": 0,
                "source_trace_ids": source_trace_ids,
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
        if self.reference is None:
            raise ValueError("Published checks require a matching automatic reference.")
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

    def displayed_trace(self, identity, *, model_view=False):
        trace = self.traces[identity]
        result = {
            **trace,
            "messages": [display_message(msg) for msg in trace["messages"]],
        }
        if identity in self.system_comparisons:
            result["system_comparison"] = f"/system-comparison/{identity}.png"
        if identity in self.fit_histories:
            result["fit_history"] = self.fit_histories[identity]
        if self.reference is not None and (model_view or self.state["finished_at"]):
            reference = self.reference["traces"][identity]
            result["automatic_graph"] = {
                "nodes": reference["nodes"],
                "edges": reference["edges"],
            }
            if identity in self.machine_checks:
                result["machine_checks"] = self.machine_checks[identity]
            if model_view:
                result["automatic_graph"]["neutral_results"] = {
                    str(index): call_id
                    for index, call_id in neutral_results(
                        reference["nodes"], self.tool_events[identity]
                    ).items()
                }
        return result

    def relation_allowed(self, relation, source, target):
        if (
            relation,
            source.get("type"),
            target.get("type"),
        ) not in self.allowed_relations:
            return False
        if relation == "observes" and target.get("evidence_origin") == "task_given":
            return False
        if (
            relation == "informs"
            and source.get("type") == "E"
            and target.get("type") == "T"
        ):
            evidence_time, test_time = source.get("time"), target.get("time")
            return (
                type(evidence_time) is int
                and type(test_time) is int
                and evidence_time < test_time
            )
        if target.get("type") == "F" and source.get("time", 0) > target.get("time", 0):
            return False  # Post-submission feedback cannot supply answer provenance.
        # Two labels on one passage do not establish successive reasoning steps.
        return not (
            relation == "informs"
            and source.get("type") == "J"
            and target.get("type") == "H"
            and source.get("shared_support_id")
            and source.get("shared_support_id") == target.get("shared_support_id")
        )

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
            neutral = neutral_results(nodes, self.tool_events[identity])
            for node in nodes:
                if node["type"] in {"E", "N"} and node["time"] in neutral:
                    node["neutral_tool_call_id"] = neutral[node["time"]]
            for item in trace["edges"]:
                src, dst, relation = (item[k] for k in ("src", "dst", "relation"))
                key = (src, dst, relation)
                if src == dst or src not in ids or dst not in ids or key in links:
                    raise ValueError("An edge has invalid or duplicate endpoints.")
                if not self.relation_allowed(relation, ids[src], ids[dst]):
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
            if self.reference is None:
                raise Conflict("Automatic annotations are unavailable for this study.")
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
        if self.reference is None:
            raise Conflict("Automatic annotations are unavailable for this study.")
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
                name: {"rated": 0, "matched": 0} for name in TRACE_CHECK_DEFINITIONS
            }
            for identity, trace in self.state["traces"].items():
                for name, automatic in self.machine_checks[identity].items():
                    status = trace["checks"].get(name)
                    if status is None:
                        continue
                    by_check[name]["rated"] += 1
                    by_check[name]["matched"] += status == automatic["status"]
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
            route, _, identity = path.rpartition("/")
            if route == "/system-comparison" and identity.endswith(".png"):
                plot = study.system_comparison_plots.get(identity)
                if plot is not None and plot.is_file():
                    return self.send_bytes(200, plot.read_bytes(), "image/png")
            if route in {"/api/trace", "/api/model-trace"} and identity in study.traces:
                if route == "/api/model-trace" and study.reference is None:
                    return self.json(
                        {
                            "error": "Automatic annotations are unavailable for this study."
                        },
                        404,
                    )
                return self.json(
                    study.displayed_trace(
                        identity, model_view=route == "/api/model-trace"
                    )
                )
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
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--study", type=Path, help="Serve a single study directory")
    location.add_argument(
        "--studies-dir", type=Path, help="Serve each study on a separate local port"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional alternative annotation JSON for another pass",
    )
    parser.add_argument("--port", type=int, default=8806, help="First local port")
    args = parser.parse_args()
    output = args.output.resolve() if args.output else None
    if args.study is None:
        args.studies_dir = args.studies_dir or BUNDLED
        if output:
            parser.error("--output requires a single study")
        folders = sorted(path.parent for path in args.studies_dir.glob("*/study.json"))
        if not folders:
            parser.error(f"No study folders in {args.studies_dir}")
    else:
        folders = [args.study]
    if not 1 <= args.port <= 65536 - len(folders):
        parser.error("Study ports must be between 1 and 65535")
    with ExitStack() as stack:
        servers = []
        for port, folder in enumerate(folders, start=args.port):
            study = Study(folder.resolve(), output)
            servers.append(
                stack.enter_context(
                    ThreadingHTTPServer(("127.0.0.1", port), handler_for(study, port))
                )
            )
            print(f"{study.catalog['title']}  http://127.0.0.1:{port}/", flush=True)  # noqa: T201
            print(f"Human annotation JSON  {study.output}", flush=True)  # noqa: T201
        for server in servers[:-1]:
            thread = Thread(target=server.serve_forever)
            thread.start()
            stack.callback(thread.join)
            stack.callback(server.shutdown)
        with suppress(KeyboardInterrupt):
            servers[-1].serve_forever()


if __name__ == "__main__":
    main()
