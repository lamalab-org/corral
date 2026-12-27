"""Build runs.csv and trials.csv for one environment's benchmark reports.

Reads every ``reports/<env>/full/level_<L>/<agent>__<model>/report.json.gz`` (or
``.json.xz``, used where gzip compresses a report far worse) and
writes ``reports/<env>/full/runs.csv`` (one row per run) and
``reports/<env>/full/trials.csv`` (one row per trial, with its Langfuse links).
Pass a collection folder explicitly. corral-mini runs live
in ``reports/<env>/mini-v<N>/`` with their own indexes; build them by passing
that folder (its ``environment`` column is still ``<env>``).

Langfuse IDs are derived the same way Corral sets them when tracing:
the session ID defaults to the execution's run ID and the trace ID is
``sha256("corral:" + execution_id)[:32]``
(``corral.observability.langfuse.deterministic_trace_id``). A report's adjacent
``run-metadata.json`` may set ``langfuse_session_id`` when its replacement
executions have been consolidated into one session. Its optional
``langfuse_trace_ids`` mapping records replacement trace IDs by execution ID,
and ``langfuse_session_ids`` records the session of executions that belong to
another session than the run's (for example trials reused from an earlier run).
Set ``langfuse_project_id`` for a run recorded in another project, or
``langfuse_links_available`` to false to keep trace IDs without adding URLs.
Legacy trace IDs may also be recorded in an adjacent ``langfuse-overrides.json``.

Usage:
    python reports/build_index.py reports/<env>/full
    python reports/build_index.py reports/<env>/full --verify   # check traces exist in Langfuse
"""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import hashlib
import json
import lzma
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

LANGFUSE_HOST = os.environ.get(
    "LANGFUSE_BASE_URL", "https://cloud.langfuse.com"
).rstrip("/")
LANGFUSE_PROJECT_ID = os.environ.get("LANGFUSE_PROJECT_ID", "cmsio90yc092lad0ggc5lyo0x")

AGENTS = {
    "react": "react",
    "claude-code": "claude-code",
    "claude_code": "claude-code",
    "claudecode": "claude-code",
    "codex": "codex",
    "epistemic": "epistemic",
    "openhands": "openhands",
    "ai-scientist": "ai-scientist",
    "ai_scientist": "ai-scientist",
    "aiscientist": "ai-scientist",
    "denario": "denario",
}
MODELS = {
    "claude-opus-5-5": ("claude-opus-5-5", "anthropic/claude-opus-5-5"),
    "gpt-5.6-sol": ("gpt-5.6-sol", "openai/gpt-5.6-sol"),
    "kimi-k3": ("kimi-k3", "openrouter/moonshotai/kimi-k3"),
    # corral-mini v1 runs
    "kimi-k3.1-pro": ("kimi-k3.1-pro", "openrouter/moonshotai/kimi-k3.1-pro"),
    "kimi-k2.5": ("kimi-k2.5", "openrouter/moonshotai/kimi-k2.5"),
    "kimi-k2-0905": ("kimi-k2-0905", "openrouter/moonshotai/kimi-k2-0905"),
    "gpt-6.1-sol": ("gpt-6.1-sol", "openai/gpt-6.1-sol"),
    "gpt-5-2025-08-07": ("gpt-5-2025-08-07", "openai/gpt-5-2025-08-07"),
    "claude-opus-4-7": ("claude-opus-4-7", "anthropic/claude-opus-4-7"),
    "claude-opus-4-5-20251101": (
        "claude-opus-4-5-20251101",
        "anthropic/claude-opus-4-5-20251101",
    ),
}

RUN_FIELDS = [
    "environment",
    "level",
    "agent",
    "model",
    "model_id",
    "run_id",
    "tasks",
    "trials_per_task",
    "trials",
    "passes",
    "error_trials",
    "average_score",
    "pass_at_1",
    "pass_at_k",
    "pass_hat_k",
    "input_tokens",
    "output_tokens",
    "generated_at",
    "report_file",
    "report_sha256",
    "langfuse_session_url",
]
TRIAL_FIELDS = [
    "environment",
    "level",
    "agent",
    "model",
    "run_id",
    "task_id",
    "trial",
    "execution_id",
    "score",
    "success",
    "error",
    "duration_s",
    "input_tokens",
    "output_tokens",
    "tool_calls",
    "langfuse_session_id",
    "langfuse_trace_id",
    "langfuse_trace_url",
    "report_file",
]


def trace_id(execution_id: str) -> str:
    return hashlib.sha256(f"corral:{execution_id}".encode()).hexdigest()[:32]


def trace_url(tid: str, project_id: str | None = LANGFUSE_PROJECT_ID) -> str:
    if project_id is None:
        return ""
    return f"{LANGFUSE_HOST}/project/{project_id}/traces/{tid}"


def session_url(session_id: str, project_id: str | None = LANGFUSE_PROJECT_ID) -> str:
    if project_id is None:
        return ""
    return f"{LANGFUSE_HOST}/project/{project_id}/sessions/{session_id}"


def session_id(execution_id: str, run_id: str) -> str:
    """Retries may add attempt labels within their original run's ID."""
    if execution_id.startswith(f"{run_id}:"):
        return run_id
    return execution_id.rsplit(":", 2)[0]


def canonical(agent: str, model: str) -> tuple[str, str, str]:
    # OpenRouter's undated openai/gpt-5 route serves the 2025-08-07 snapshot;
    # keep the route as model_id and the dated slug for the folder name.
    if model == "openrouter/openai/gpt-5" and agent in AGENTS:
        return AGENTS[agent], "gpt-5-2025-08-07", model
    model_key = model.rsplit("/", 1)[-1]
    if agent not in AGENTS or model_key not in MODELS:
        raise ValueError(f"unknown agent/model: {agent!r} {model!r}")
    return AGENTS[agent], *MODELS[model_key]


def runtime(metadata: dict) -> dict:
    return next(iter(metadata["agent"]["by_task"].values()))["runtime"]


def trace_overrides(report: Path, execution_ids: set[str]) -> dict[str, str]:
    """Preserve trace IDs recorded for earlier runs when rebuilding indexes."""
    path = report.with_name("langfuse-overrides.json")
    if not path.exists():
        return {}
    overrides = {}
    for execution_id, record in json.loads(path.read_text()).items():
        if execution_id not in execution_ids:
            raise ValueError(f"{path}: unknown execution ID {execution_id!r}")
        tid = record["trace_id"]
        if not isinstance(tid, str) or not re.fullmatch(r"[0-9a-f]{32}", tid):
            raise ValueError(f"{path}: invalid trace ID for {execution_id!r}")
        overrides[execution_id] = tid
    return overrides


def langfuse_overrides(
    report: Path, execution_ids: set[str]
) -> tuple[str | None, dict[str, str], dict[str, str], str | None]:
    """Resolve session and trace overrides, with no project for unlinked runs."""
    metadata_path = report.with_name("run-metadata.json")
    publication = (
        json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    )
    links_available = publication.get("langfuse_links_available", True)
    if not isinstance(links_available, bool):
        raise ValueError(f"{metadata_path}: langfuse_links_available must be a boolean")
    project_id = publication.get("langfuse_project_id", LANGFUSE_PROJECT_ID)
    if not isinstance(project_id, str) or not re.fullmatch(
        r"[\w-]+", project_id, re.ASCII
    ):
        raise ValueError(f"{metadata_path}: invalid langfuse_project_id")
    if not links_available:
        project_id = None
    session_override = publication.get("langfuse_session_id")
    if session_override is not None and (
        not isinstance(session_override, str) or not session_override.strip()
    ):
        raise ValueError(
            f"{metadata_path}: langfuse_session_id must be a nonempty string"
        )
    publication_traces = publication.get("langfuse_trace_ids", {})
    if not isinstance(publication_traces, dict) or any(
        execution not in execution_ids
        or not isinstance(tid, str)
        or len(tid) != 32
        or any(char not in "0123456789abcdef" for char in tid)
        for execution, tid in publication_traces.items()
    ):
        raise ValueError(
            f"{metadata_path}: langfuse_trace_ids must map report execution IDs "
            "to 32-character lowercase hexadecimal trace IDs"
        )
    publication_sessions = publication.get("langfuse_session_ids", {})
    if not isinstance(publication_sessions, dict) or any(
        execution not in execution_ids
        or not isinstance(session, str)
        or not session.strip()
        for execution, session in publication_sessions.items()
    ):
        raise ValueError(
            f"{metadata_path}: langfuse_session_ids must map report execution IDs "
            "to nonempty session IDs"
        )
    overrides = trace_overrides(report, execution_ids)
    overrides.update(publication_traces)
    return session_override, overrides, publication_sessions, project_id


def index_run(env_dir: Path, report: Path, env: str) -> tuple[dict, list[dict]]:
    raw = (lzma if report.suffix == ".xz" else gzip).decompress(report.read_bytes())
    data = json.loads(raw)
    meta = data["metadata"]
    level = int(report.parent.parent.name.removeprefix("level_"))
    agent, model, model_id = canonical(runtime(meta)["name"], runtime(meta)["model"])
    if report.parent.name != f"{agent}__{model}":
        raise ValueError(f"{report}: directory does not match {agent}__{model}")
    run_id = meta["benchmark_run_id"]
    k = int(meta["benchmark"]["trials_per_task"])
    metrics = data["metrics"]
    rel = report.relative_to(env_dir).as_posix()
    session_override, overrides, trial_sessions, project_id = langfuse_overrides(
        report,
        {
            t["trial_id"]
            for task in data["task_results"].values()
            for t in task["trials"]
        },
    )

    trials = []
    for task_id, task in sorted(data["task_results"].items()):
        for slot, t in enumerate(task["trials"]):
            usage = t.get("token_usage") or {}
            tid = overrides.get(t["trial_id"], trace_id(t["trial_id"]))
            # Grouping can change without rewriting immutable execution IDs.
            # Keep in-session retry labels separate from cross-session reruns.
            session = (
                trial_sessions.get(t["trial_id"])
                or session_override
                or session_id(t["trial_id"], run_id)
            )
            trials.append(
                {
                    "environment": env,
                    "level": level,
                    "agent": agent,
                    "model": model,
                    "run_id": run_id,
                    "task_id": task_id,
                    "trial": slot,
                    "execution_id": t["trial_id"],
                    "score": t.get("score"),
                    "success": t.get("success"),
                    "error": (
                        t.get("error_message") or t.get("evaluation_error") or ""
                    ).strip(),
                    "duration_s": round(t["duration"], 3)
                    if t.get("duration") is not None
                    else "",
                    "input_tokens": usage.get("input_tokens", ""),
                    "output_tokens": usage.get("output_tokens", ""),
                    "tool_calls": usage.get("tool_calls", ""),
                    "langfuse_session_id": session,
                    "langfuse_trace_id": tid,
                    "langfuse_trace_url": trace_url(tid, project_id),
                    "report_file": rel,
                }
            )

    trace_keys = {(t["langfuse_session_id"], t["langfuse_trace_id"]) for t in trials}
    if len(trace_keys) != len(trials):
        raise ValueError(f"{report}: multiple trials point to the same Langfuse trace")

    usage = metrics.get("Total Token Usage") or {}
    run = {
        "environment": env,
        "level": level,
        "agent": agent,
        "model": model,
        "model_id": model_id,
        "run_id": run_id,
        "tasks": len(data["task_results"]),
        "trials_per_task": k,
        "trials": len(trials),
        "passes": sum(bool(t["success"]) for t in trials),
        "error_trials": sum(bool(t["error"]) for t in trials),
        "average_score": round(float(metrics["Average Score"]), 4),
        "pass_at_1": round(float(metrics.get("Pass@1", "nan")), 4),
        "pass_at_k": round(float(metrics.get(f"Pass@{k}", "nan")), 4),
        "pass_hat_k": round(float(metrics.get(f"Pass^{k}", "nan")), 4),
        "input_tokens": usage.get("input_tokens", ""),
        "output_tokens": usage.get("output_tokens", ""),
        "generated_at": data.get("generated_at", ""),
        "report_file": rel,
        "report_sha256": hashlib.sha256(raw).hexdigest(),
        "langfuse_session_url": session_url(session_override or run_id, project_id),
    }
    return run, trials


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify(trials: list[dict]) -> list[str]:
    """Return the trace IDs that are not in their Langfuse session."""
    auth = base64.b64encode(
        f"{os.environ['LANGFUSE_PUBLIC_KEY']}:{os.environ['LANGFUSE_SECRET_KEY']}".encode()
    ).decode()

    def get(url: str) -> dict:
        request = urllib.request.Request(
            url, headers={"Authorization": f"Basic {auth}"}
        )
        for attempt in range(8):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                if error.code != 429 and error.code < 500:
                    raise
                delay = float(error.headers.get("Retry-After") or 2**attempt)
            except urllib.error.URLError:
                delay = 2**attempt
            time.sleep(min(delay, 60))
        raise RuntimeError(f"Langfuse request kept failing: {url}")

    found = set()
    for session in sorted({t["langfuse_session_id"] for t in trials}):
        page = 1
        while True:
            query = urllib.parse.urlencode(
                {"sessionId": session, "limit": 100, "page": page, "fields": "core"}
            )
            data = get(f"{LANGFUSE_HOST}/api/public/traces?{query}")
            found.update((trace["sessionId"], trace["id"]) for trace in data["data"])
            if page >= data["meta"]["totalPages"]:
                break
            page += 1
    return [
        t["langfuse_trace_id"]
        for t in trials
        if (t["langfuse_session_id"], t["langfuse_trace_id"]) not in found
    ]


def environment_name(env_dir: Path) -> str:
    """Collection folders belong to their parent environment."""
    if env_dir.name == "full" or re.fullmatch(r"mini-v\d+", env_dir.name):
        return env_dir.parent.name
    return env_dir.name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("env_dir", type=Path)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="check every trace exists in its Langfuse session",
    )
    args = parser.parse_args()
    env_dir = args.env_dir.resolve()
    env = environment_name(env_dir)

    runs, trials = [], []
    for report in sorted(env_dir.glob("level_*/*/report.json.[gx]z")):
        run, run_trials = index_run(env_dir, report, env)
        runs.append(run)
        trials.extend(run_trials)
    write_csv(env_dir / "runs.csv", RUN_FIELDS, runs)
    write_csv(env_dir / "trials.csv", TRIAL_FIELDS, trials)
    sys.stdout.write(f"{env}: {len(runs)} runs, {len(trials)} trials\n")

    if args.verify:
        linked = [trial for trial in trials if trial["langfuse_trace_url"]]
        missing = verify(linked)
        sys.stdout.write(
            f"Langfuse: {len(linked) - len(missing)}/{len(linked)} linked traces found\n"
        )
        for tid in missing:
            sys.stdout.write(f"  missing {tid}\n")


if __name__ == "__main__":
    main()
