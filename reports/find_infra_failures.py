"""Find trials that failed for infrastructure or environment reasons.

Run from the repository root:
    python reports/find_infra_failures.py                    # every environment
    python reports/find_infra_failures.py afm corral_md      # some environments
    python reports/find_infra_failures.py afm --mini-v2      # mini-v2 only
    python reports/find_infra_failures.py --csv failures.csv # also write findings
    python reports/find_infra_failures.py --markdown out.md  # tables for a PR comment

Each trial is checked for these signals:

- its terminal error (`error_message` and the agent's `*-error` messages)
- `evaluation_error`, set when the scorer itself failed
- no activity at all: no messages and no LLM calls, so the environment failed
  before the agent ran
- explicit model refusals, and empty assistant turns that may explain a limit
- tool results, matched only against specific phrases (provider error bodies,
  connection failures, out-of-memory), since tool output also holds data and code

Infrastructure categories: credits, rate_limit, provider_error, timeout,
policy, refusal, empty_response, environment_crash, evaluation_error. Agent limits (iteration, turn or
interaction budgets, no submitted answer) and context-window overflows are
counted for context but are not infrastructure failures.

Findings from the terminal error, the evaluation error or a trial with no
activity have confidence `high`, as do tool results reporting exhausted
credits. Transcript signals and other findings from tool results have confidence `review`: the event
happened during the trial but may not have decided its outcome, so check the
evidence. A failed trial with a `high` infrastructure
finding is a rerun candidate.

Reports stored as Git LFS pointers (checked out without `git lfs pull`) cannot
be read; they are listed as not scanned.
"""

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import lzma
import re
import sys
from pathlib import Path

REPORTS_DIR = Path(__file__).resolve().parent
LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"
# The agent and model pairs every environment runs at each of its levels.
EXPECTED_RUNS = (
    ("ai-scientist", "claude-opus-5-5"),
    ("claude-code", "claude-opus-5-5"),
    ("codex", "gpt-5.6-sol"),
    ("openhands", "kimi-k3"),
    ("react", "claude-opus-5-5"),
    ("react", "gpt-5.6-sol"),
    ("react", "kimi-k3"),
)
MINI_V2_RUNS = tuple(
    (agent, model)
    for native, models in (
        (
            "claude-code",
            ("claude-opus-5-5", "claude-opus-4-7", "claude-opus-4-5-20251101"),
        ),
        ("codex", ("gpt-6.1-sol", "gpt-5.6-sol", "gpt-5-2025-08-07")),
        ("openhands", ("kimi-k3.1-pro", "kimi-k2.5", "kimi-k2-0905")),
    )
    for model in models
    for agent in (native, "react")
)
# GitHub rejects comments over 65,536 characters.
MARKDOWN_ROWS = 150

INFRA = (
    "credits",
    "rate_limit",
    "provider_error",
    "timeout",
    "policy",
    "refusal",
    "empty_response",
    "environment_crash",
    "evaluation_error",
)
NOT_INFRA = ("agent_limit", "context_window")

# Checked in order; the first match wins. Credits come before rate limits
# because providers report an empty balance as HTTP 429 or 402.
TERMINAL_PATTERNS = [
    (
        "credits",
        r"no credits remaining|insufficient_quota|credit_balance_exhausted"
        r"|insufficient (credits|funds|balance)|exceeded your current quota"
        r"|payment required|requires more credits|exceed your available credits",
    ),
    ("refusal", r"finish_reason\s*=\s*['\"]?refusal\b"),
    ("policy", r"invalid_prompt|usage policy|content[_ ]policy|content_filter"),
    (
        "context_window",
        r"context (window|length)|maximum context|prompt is too long"
        r"|Input tokens exceed the configured limit",
    ),
    ("rate_limit", r"RateLimitError|Too Many Requests|rate.?limit"),
    (
        "provider_error",
        r"InternalServerError|ServiceUnavailable|APIConnectionError|Bad Gateway"
        r"|Gateway Time-?out|overloaded|stream disconnected|upstream connect error"
        r"|Error code: 5\d\d|Server disconnected|RemoteProtocolError"
        r"|^Provider returned error\b"
        # The provider rejected a request the harness built.
        r"|400 Bad Request|Invalid 'messages\[",
    ),
    (
        "empty_response",
        r"LLM stream returned no response chunks"
        r"|actor returned \d+ consecutive responses without public text",
    ),
    (
        "timeout",
        r"timed out|TimeoutError|ReadTimeout|ConnectTimeout|socket timeout"
        r"|Timeout on reading"
        r"|deadline exceeded|status='?timeout",
    ),
    (
        "environment_crash",
        r"Connection refused|Max retries exceeded|NewConnectionError|McpError"
        r"|MCP error|ClosedResourceError|BrokenResourceError|\bKilled\b|OOMKilled"
        r"|out of memory|MemoryError|No space left on device|sandbox|container",
    ),
    (
        "agent_limit",
        r"maximum (?:number of )?iterations|iteration limit|interaction budget"
        r"|LLM-call budget|exhausted the model-request budget"
        r"|exhausted its \d+ model-call budget|error_max_turns"
        r"|without calling submit_answer|max_iterations",
    ),
]

# Tool results also contain data and code, so only match phrases that come from
# error bodies or failing infrastructure, never bare status codes.
TOOL_PATTERNS = [
    (
        "credits",
        r"no credits remaining|insufficient_quota|credit_balance_exhausted"
        r"|insufficient credits|exceeded your current quota",
    ),
    ("rate_limit", r"RateLimitError|Too Many Requests|Error code: 429"),
    (
        "provider_error",
        r"InternalServerError|ServiceUnavailable|APIConnectionError|Bad Gateway"
        r"|overloaded_error|Error code: 5\d\d|upstream connect error",
    ),
    (
        "timeout",
        r"ReadTimeout|ConnectTimeout|socket timeout|deadline exceeded"
        r"|Sandbox exceeded its \d+-second wall-clock timeout",
    ),
    (
        "environment_crash",
        r"Connection refused|NewConnectionError|McpError|MCP error"
        r"|ClosedResourceError|OOMKilled|No space left on device"
        r"|SandboxTerminatedError",
    ),
]

# Messages harnesses also write on passing trials, so they say nothing about
# why a trial failed.
BENIGN = re.compile(
    r"harness returned no answer|completed without a FinishAction", re.IGNORECASE
)

TERMINAL = [(c, re.compile(p, re.IGNORECASE)) for c, p in TERMINAL_PATTERNS]
TOOL = [(c, re.compile(p, re.IGNORECASE)) for c, p in TOOL_PATTERNS]
REFUSAL_TEXT = re.compile(
    r"^(?:I(?:'m| am) sorry,? (?:but )?)?I (?:cannot|can['\u2019]t|am unable to) "
    r"(?:help with|assist with|comply with|fulfill) (?:this|that|your) request\b",
    re.IGNORECASE,
)

FIELDS = [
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
    "category",
    "infrastructure",
    "confidence",
    "source",
    "evidence",
    "langfuse_trace_url",
]


def is_lfs_pointer(path: Path) -> bool:
    with path.open("rb") as f:
        return f.read(len(LFS_POINTER)) == LFS_POINTER


def load_report(path: Path) -> dict:
    openers = {".xz": lzma.open, ".gz": gzip.open, ".json": open}
    with openers[path.suffix](path, "rt", encoding="utf-8") as f:
        return json.load(f)


def snippet(text: str, match: re.Match, width: int = 160) -> str:
    start = max(0, match.start() - width)
    return " ".join(text[start : match.end() + width].split())


def classify(text: str, patterns: list) -> tuple[str, str] | None:
    for category, pattern in patterns:
        match = pattern.search(text)
        if match:
            return category, snippet(text, match)
    return None


def terminal_errors(trial: dict) -> list[str]:
    errors = [str(trial["error_message"])] if trial.get("error_message") else []
    errors.extend(
        str(message["content"])
        for message in trial.get("messages") or []
        if "error" in (message.get("name") or "") and message.get("content")
    )
    return [e for e in errors if not BENIGN.search(e)]


def response_findings(messages: list[dict], hit_limit: bool) -> list[tuple[str, str]]:
    """Find recorded refusal signals and an empty response at the end of a run."""
    refusal = ""
    empty_response = False
    for message in messages:
        if message.get("name") == "empty_response_retry":
            empty_response = True
        if message.get("role") != "assistant":
            continue
        metadata = message.get("metadata") or {}
        finish_reason = message.get("finish_reason") or metadata.get("finish_reason")
        if finish_reason in ("refusal", "content_filter"):
            refusal = f"Assistant finish reason: {finish_reason}"
        elif message.get("refusal") or metadata.get("refusal"):
            refusal = "The provider marked an assistant response as a refusal."
        content = str(message.get("content") or "").strip()
        if match := REFUSAL_TEXT.match(content):
            refusal = match[0]
        empty_response = not (message.get("tool_calls") or content)
    findings = []
    if refusal:
        findings.append(("refusal", refusal))
    if hit_limit and empty_response:
        findings.append(
            ("empty_response", "The final assistant response was empty or retried.")
        )
    return findings


def trial_findings(trial: dict) -> list[dict]:
    """Return one finding per category found in this trial."""
    findings: dict[str, dict] = {}

    def add(category: str, confidence: str, source: str, evidence: str) -> None:
        current = findings.get(category)
        if current is None or (
            confidence == "high" and current["confidence"] != "high"
        ):
            findings[category] = {
                "category": category,
                "infrastructure": category in INFRA,
                "confidence": confidence,
                "source": source,
                "evidence": evidence[:500],
            }

    usage = trial.get("token_usage") or {}
    if not trial.get("messages") and not usage.get("llm_calls"):
        add(
            "environment_crash",
            "high",
            "no_activity",
            str(trial.get("error_message") or "trial ended before the agent ran"),
        )
    if trial.get("evaluation_error"):
        add("evaluation_error", "high", "evaluation", str(trial["evaluation_error"]))
    errors = terminal_errors(trial)
    for error in errors:
        found = classify(error, TERMINAL)
        if found:
            add(found[0], "high", "error", found[1])
    for category, evidence in response_findings(
        trial.get("messages") or [], "agent_limit" in findings
    ):
        add(category, "review", "assistant", evidence)
    if errors and not any(
        finding["source"] == "error" for finding in findings.values()
    ):
        # An error no pattern knows: report it so new failure modes are seen.
        add("unclassified_error", "review", "error", " ".join(errors[0].split()))
    for call in trial.get("tool_calls") or []:
        text = " ".join(str(call.get(key) or "") for key in ("error_message", "result"))
        found = classify(text, TOOL)
        if found:
            # A tool whose provider has no credits left is unusable for the
            # rest of the trial, whatever the agent does.
            confidence = "high" if found[0] == "credits" else "review"
            add(found[0], confidence, f"tool:{call.get('tool_name')}", found[1])
    return list(findings.values())


def scan(
    env_dir: Path,
    reports: list[Path] | None = None,
    *,
    ablation: str | None = None,
    rerun_collection: str | None = None,
) -> tuple[list[dict], list[str], int]:
    """Return findings, skipped Git LFS paths, and the number of trials scanned."""
    index = None
    if ablation is None and rerun_collection is None:
        with (env_dir / "trials.csv").open(newline="", encoding="utf-8") as f:
            index = {row["execution_id"]: row for row in csv.DictReader(f)}
    rows, skipped, scanned = [], [], 0
    if reports is None:
        reports = list(env_dir.glob("level_*/*/report.json.[gx]z"))
    for report in sorted(reports):
        if is_lfs_pointer(report):
            skipped.append(report.relative_to(env_dir).as_posix())
            continue
        data = load_report(report)
        if ablation is not None:
            agent, model = report.parent.name.split("__", 1)
            run = {
                "environment": ablation,
                "level": report.parents[1].name.removeprefix("level_"),
                "agent": agent,
                "model": model,
                "run_id": data["metadata"]["benchmark_run_id"],
            }
        for task_id, task in data["task_results"].items():
            if rerun_collection is not None:
                metadata = data["metadata"]
                run = {
                    "environment": rerun_collection,
                    "level": metadata["environment"]["by_task"][task_id]["runtime"][
                        "options"
                    ]["level"],
                    "agent": metadata["agent"]["by_task"][task_id]["id"],
                    "model": metadata["model"]["by_task"][task_id],
                    "run_id": metadata["benchmark_run_id"],
                }
            for slot, trial in enumerate(task["trials"]):
                execution_id = trial["trial_id"]
                if index is None:
                    row = run | {
                        "task_id": task_id,
                        "trial": slot,
                        "execution_id": execution_id,
                        "score": trial.get("score", ""),
                        "success": str(trial.get("success")),
                    }
                else:
                    row = index[execution_id]
                scanned += 1
                rows.extend(
                    {key: row.get(key, "") for key in FIELDS} | finding
                    for finding in trial_findings(trial)
                )
        del data
    return rows, skipped, scanned


def missing_runs(env_dir: Path) -> list[str]:
    """Expected agent, model and level combinations with no run in runs.csv."""
    with (env_dir / "runs.csv").open(newline="", encoding="utf-8") as f:
        runs = {(r["level"], r["agent"], r["model"]) for r in csv.DictReader(f)}
    levels = sorted({level for level, _, _ in runs}, key=int)
    return [
        f"L{level} {agent} / {model}"
        for level in levels
        for agent, model in (
            MINI_V2_RUNS if env_dir.name == "mini-v2" else EXPECTED_RUNS
        )
        if (level, agent, model) not in runs
    ]


def is_rerun(row: dict) -> bool:
    return (
        row["success"] != "True"
        and row["infrastructure"]
        and row["confidence"] == "high"
    )


def is_review(row: dict) -> bool:
    """A failed trial with an uncertain infrastructure or unknown error finding."""
    return (
        row["success"] != "True"
        and row["confidence"] == "review"
        and (row["infrastructure"] or row["category"] == "unclassified_error")
    )


def summarize(env: str, rows: list[dict], trials: int, skipped: list[str]) -> None:
    failed = [r for r in rows if r["success"] != "True"]
    rerun = {r["execution_id"] for r in rows if is_rerun(r)}
    sys.stdout.write(
        f"\n{env}: {trials} trials, {len(rerun)} failed with a high-confidence "
        "infrastructure cause (rerun candidates)\n"
    )
    for report in skipped:
        sys.stdout.write(f"  not scanned (Git LFS pointer): {report}\n")
    counts = collections.Counter(
        (r["category"], r["confidence"], f"L{r['level']} {r['agent']}/{r['model']}")
        for r in failed
    )
    order = {c: i for i, c in enumerate((*INFRA, "unclassified_error", *NOT_INFRA))}
    for (category, confidence, run), n in sorted(
        counts.items(), key=lambda item: (order[item[0][0]], item[0][1], item[0][2])
    ):
        sys.stdout.write(f"  {category:18} {confidence:6} {n:4}  {run}\n")


def cell(text: object, limit: int = 0) -> str:
    text = " ".join(str(text).split())
    if limit and len(text) > limit:
        text = text[: limit - 1] + "…"
    return text.replace("|", "\\|")


def finding_table(rows: list[dict]) -> list[str]:
    lines = [
        "| Environment | Level | Run | Task | Trial | Cause | Evidence | Trace |",
        "|---|---:|---|---|---:|---|---|---|",
    ]
    for row in rows[:MARKDOWN_ROWS]:
        url = row["langfuse_trace_url"]
        trace = f"[trace]({url})" if url else "—"
        lines.append(
            f"| {cell(row['environment'])} | {row['level']} "
            f"| {cell(row['agent'])} / {cell(row['model'])} "
            f"| {cell(row['task_id'])} | {row['trial']} | {row['category']} "
            f"| {cell(row['evidence'], 140)} | {trace} |"
        )
    if len(rows) > MARKDOWN_ROWS:
        lines.append(
            f"\n{len(rows) - MARKDOWN_ROWS} more rows are in the CSV artifact."
        )
    return lines


def markdown(
    results: list[tuple[str, int | str, list[dict], list[str], list[str]]],
) -> str:
    """Render the findings as Markdown tables, e.g. for a PR comment."""
    lines = [
        "| Environment | Trials scanned | Might need rerun | To review | Agent limit "
        "| Missing runs | Not scanned (LFS) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    reruns, reviews, skipped_all, missing_all = [], [], [], []
    for env, trials, rows, skipped, missing in results:
        if trials == "unknown":
            lines.append(f"| {env} | unknown | — | — | — | — | {len(skipped)} |")
            skipped_all.extend(f"{env}/{s}" for s in skipped)
            continue
        rerun = [r for r in rows if is_rerun(r)]
        review = [r for r in rows if is_review(r)]
        limits = {
            r["execution_id"]
            for r in rows
            if r["success"] != "True" and r["category"] == "agent_limit"
        }
        lines.append(
            f"| {env} | {trials} | {len({r['execution_id'] for r in rerun})} "
            f"| {len({r['execution_id'] for r in review})} | {len(limits)} "
            f"| {len(missing)} | {len(skipped)} |"
        )
        missing_all.extend(f"{env} {run}" for run in missing)
        reruns.extend(rerun)
        reviews.extend(review)
        skipped_all.extend(f"{env}/{s}" for s in skipped)

    if reruns:
        lines += [
            "",
            "<details><summary>Might need rerun: "
            f"{len({r['execution_id'] for r in reruns})} trials</summary>",
            "",
            *finding_table(reruns),
            "",
            "</details>",
        ]
    else:
        lines += ["", "Might need rerun: none in the scanned reports."]
    if reviews:
        lines += [
            "",
            "<details><summary>To review: "
            f"{len(reviews)} findings with uncertain impact on the outcome</summary>",
            "",
            *finding_table(reviews),
            "",
            "</details>",
        ]
    if missing_all:
        lines += [
            "",
            f"<details><summary>Missing runs: {len(missing_all)}</summary>",
            "",
            *(f"- {run}" for run in missing_all),
            "",
            "</details>",
        ]
    if skipped_all:
        lines += [
            "",
            "Not scanned, stored in Git LFS: "
            + ", ".join(f"`{s}`" for s in skipped_all),
        ]
    lines += [
        "",
        "Might need rerun: failed trials whose terminal error, evaluation error "
        "or missing activity shows an infrastructure cause (credits, rate limit, "
        "provider error, timeout, policy, explicit terminal refusal, empty responses, "
        "environment crash). To review includes refusal signals in the transcript "
        "and empty final responses at an agent limit. Agent limit: "
        "failed trials that ran out of iterations, turns or model requests, or never "
        "submitted. These and context-window overflows count as failures, not "
        "reruns. Missing runs: agent, model and level combinations of the "
        "standard seven agent and model pairs (18 for mini-v2) with no run "
        "in the environment.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "environments", nargs="*", help="environment folders (default: all)"
    )
    parser.add_argument("--csv", type=Path, help="write every finding to this CSV")
    parser.add_argument(
        "--mini-v2", action="store_true", help="scan mini-v2 instead of full reports"
    )
    parser.add_argument(
        "--markdown", type=Path, help="write summary tables to this Markdown file"
    )
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument(
        "--report", nargs="*", type=Path, help="scan only these report files"
    )
    args = parser.parse_args()

    reports_dir = args.reports_dir.resolve()
    selected = collections.defaultdict(list)
    if args.report is not None:
        if args.environments or args.mini_v2:
            parser.error("--report cannot be combined with environments or --mini-v2")
        for report in sorted({path.resolve() for path in args.report}):
            if not report.is_relative_to(reports_dir):
                parser.error(f"invalid report path: {report}")
            relative = report.relative_to(reports_dir).as_posix()
            if re.fullmatch(r"[^/]+/reruns-review/[^/]+/[^/]+/report\.json", relative):
                selected[report.parents[1]].append(report)
            elif re.fullmatch(
                r"(?:[^/]+/(?:full|mini-v2|l1-v4-additions)|ablations/mini-v2/[^/]+/[^/]+)"
                r"/level_\d+/[^/]+/report\.json\.(?:gz|xz)",
                relative,
            ):
                selected[report.parents[2]].append(report)
            else:
                parser.error(f"invalid report path: {report}")

    variant = "mini-v2" if args.mini_v2 else "full"
    env_dirs = sorted(p.parent for p in reports_dir.glob(f"*/{variant}/trials.csv"))
    if args.report is not None:
        env_dirs = sorted(selected)
    if args.environments:
        known = {p.parent.name: p for p in env_dirs}
        unknown = sorted(set(args.environments) - set(known))
        if unknown:
            sys.stderr.write(f"unknown environments: {', '.join(unknown)}\n")
            return 1
        env_dirs = [known[name] for name in args.environments]

    sys.stdout.write(
        "Failed trials by category; `review` findings need manual confirmation\n"
    )
    all_rows, results = [], []
    for env_dir in env_dirs:
        relative = env_dir.relative_to(reports_dir)
        name = relative.as_posix()
        ablation = name if len(relative.parts) == 4 else None
        rerun_collection = name if relative.parts[1] == "reruns-review" else None
        indexes = ("trials.csv", "runs.csv") if args.report is None else ("trials.csv",)
        if ablation is not None or rerun_collection is not None:
            indexes = ()
        index_pointers = [
            filename for filename in indexes if is_lfs_pointer(env_dir / filename)
        ]
        if index_pointers:
            sys.stdout.write(
                f"\n{name}: not scanned (Git LFS index: "
                f"{', '.join(index_pointers)}); run `git lfs pull` or use "
                "`/infra-failures lfs` to include these trials.\n"
            )
            # Unknown coverage must not be presented as zero infrastructure failures.
            results.append((name, "unknown", [], index_pointers, []))
            continue
        rows, skipped, trials = scan(
            env_dir,
            selected.get(env_dir),
            ablation=ablation,
            rerun_collection=rerun_collection,
        )
        missing = missing_runs(env_dir) if args.report is None else []
        summarize(name, rows, trials, skipped)
        for run in missing:
            sys.stdout.write(f"  missing run: {run}\n")
        all_rows.extend(rows)
        results.append((name, trials, rows, skipped, missing))

    if args.markdown:
        summary = markdown(results) if results else "No reports matched the scan.\n"
        args.markdown.write_text(summary, encoding="utf-8")
        sys.stdout.write(f"\nMarkdown summary written to {args.markdown}\n")

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(all_rows)
        sys.stdout.write(f"\n{len(all_rows)} findings written to {args.csv}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
