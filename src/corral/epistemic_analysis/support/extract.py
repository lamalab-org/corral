"""Universal trace parsing, support quantification entrypoints, and sensitivity sweeps."""

from __future__ import annotations

import gzip
import json
import lzma
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from corral.epistemic_analysis.decision_applicability import SAVED_FIELDS
from corral.epistemic_analysis.schema import NormalizedTrace

from .domains import detect_domain, get_domain_observer
from .model import (
    DomainObserver,
    NeutralObserver,
    SupportTrajectory,
    ToolObservation,
)

_REACT_ACTION_RE = re.compile(
    r"<action>(.*?)</action>(?:\s*<action_input>(.*?)</action_input>)?",
    re.DOTALL,
)
_ERROR_PREFIX_RE = re.compile(
    r"^\s*(?:(?:tool\s+)?error\s*:|exception\s*:|"
    r"traceback\s*\(most recent call last\)|"
    r"invalid\s+(?:label|argument|input|smiles|topology|syntax|json)\b|"
    r"failed\s+to\b|command\s+failed\b)",
    re.IGNORECASE,
)


def _parse_json_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                return loaded
        except ValueError:
            return {"raw": raw.strip()}
    return {}


def _assistant_tool_calls(
    message: Mapping[str, Any],
) -> list[tuple[str | None, str, dict[str, Any]]]:
    """Extract (call_id, tool_name, arguments) from native or ReAct assistant messages."""
    calls: list[tuple[str | None, str, dict[str, Any]]] = []

    raw_calls = message.get("tool_calls")
    if isinstance(raw_calls, list):
        for entry in raw_calls:
            if not isinstance(entry, Mapping):
                continue
            fn = entry.get("function", entry)
            if isinstance(fn, Mapping) and isinstance(fn.get("name"), str):
                cid = entry.get("id") if isinstance(entry.get("id"), str) else None
                calls.append((cid, fn["name"], _parse_json_args(fn.get("arguments"))))

    content = str(message.get("content") or "")
    if not calls and SAVED_FIELDS in content:
        _, _, suffix = content.rpartition(SAVED_FIELDS)
        try:
            saved = json.loads(suffix)
        except ValueError:
            saved = None
        if isinstance(saved, dict):
            for entry in saved.get("tool_calls") or []:
                if isinstance(entry, dict):
                    fn = entry.get("function", entry)
                    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                        cid = (
                            entry.get("id")
                            if isinstance(entry.get("id"), str)
                            else None
                        )
                        calls.append(
                            (cid, fn["name"], _parse_json_args(fn.get("arguments")))
                        )
            fc = saved.get("function_call")
            if isinstance(fc, dict) and isinstance(fc.get("name"), str):
                calls.append((None, fc["name"], _parse_json_args(fc.get("arguments"))))

    if not calls and "<action>" in content:
        for match in _REACT_ACTION_RE.finditer(content):
            name = match.group(1).strip()
            args = _parse_json_args(match.group(2) or "")
            if name:
                calls.append((None, name, args))

    return calls


def _coerce_message_stream(
    trace_or_doc: Any,
) -> tuple[list[ToolObservation] | None, Sequence[Any], Sequence[Any]]:
    """Resolve input trace representations into either pre-extracted actions or (messages, sources)."""
    if isinstance(trace_or_doc, NormalizedTrace):
        return None, trace_or_doc.messages, trace_or_doc.message_sources
    if isinstance(trace_or_doc, list):
        if trace_or_doc and isinstance(trace_or_doc[0], ToolObservation):
            return list(trace_or_doc), (), ()
        if (
            trace_or_doc
            and isinstance(trace_or_doc[0], Mapping)
            and "tool" in trace_or_doc[0]
        ):
            return _extract_from_flat_actions(trace_or_doc), (), ()
        return None, trace_or_doc, ()
    if isinstance(trace_or_doc, Mapping):
        if isinstance(trace_or_doc.get("actions"), list):
            return _extract_from_flat_actions(trace_or_doc["actions"]), (), ()
        if isinstance(trace_or_doc.get("messages"), list):
            return (
                None,
                trace_or_doc["messages"],
                trace_or_doc.get("message_sources") or (),
            )
        if isinstance(trace_or_doc.get("trace"), Mapping):
            return extract_actions(trace_or_doc["trace"]), (), ()
        return [], (), ()
    raise TypeError(
        "trace_or_doc must be a NormalizedTrace, message/action list, or trace mapping"
    )


def _extract_from_messages(
    messages: Sequence[Any], sources: Sequence[Any]
) -> list[ToolObservation]:
    pending_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    pending_fifo: list[tuple[str | None, str, dict[str, Any]]] = []
    observations: list[ToolObservation] = []

    for idx, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            continue
        src = (
            sources[idx]
            if idx < len(sources) and isinstance(sources[idx], Mapping)
            else {}
        )
        role = str(src.get("original_role") or msg.get("role") or "").lower()
        content = str(msg.get("content") or "")

        if role == "assistant":
            for call_id, tool_name, args in _assistant_tool_calls(msg):
                if call_id:
                    pending_by_id[call_id] = (tool_name, args)
                pending_fifo.append((call_id, tool_name, args))
            continue

        is_tool = (
            role in {"tool", "function"}
            or bool(msg.get("tool_call_id") or src.get("tool_call_id"))
            or content.startswith("Observation:")
        )
        if not is_tool:
            continue

        call_id = msg.get("tool_call_id") or src.get("tool_call_id")
        tool_name = str(
            msg.get("name") or msg.get("tool_name") or src.get("name") or ""
        )
        args: dict[str, Any] = {}
        if isinstance(call_id, str) and call_id in pending_by_id:
            tool_name, args = pending_by_id.pop(call_id)
            pending_fifo = [item for item in pending_fifo if item[0] != call_id]
        elif pending_fifo:
            _, fb_name, fb_args = pending_fifo.pop(0)
            tool_name = tool_name or fb_name
            args = fb_args

        result_text = (
            content.removeprefix("Observation:").strip()
            if content.startswith("Observation:")
            else content
        )
        is_err = bool(result_text and _ERROR_PREFIX_RE.search(result_text))
        observations.append(
            ToolObservation(
                step=len(observations) + 1,
                tool=tool_name or "tool",
                arguments=args,
                result=result_text,
                is_error=is_err,
            )
        )

    for _, tool_name, args in pending_fifo:
        if tool_name == "submit_answer":
            observations.append(
                ToolObservation(
                    step=len(observations) + 1,
                    tool="submit_answer",
                    arguments=args,
                    result="",
                    is_error=False,
                )
            )
    return observations


def _extract_from_tool_calls_list(
    rows: Sequence[Mapping[str, Any]],
) -> list[ToolObservation]:
    """Extract chronological ToolObservations from a top-level trial['tool_calls'] list.

    Multi-agent harnesses such as ai-scientist log only the final submit_answer inside
    messages while recording all sub-agent tool executions in trial['tool_calls']
    (often placing submit_answer first with timestamp=None). Sort timestamped calls
    chronologically and place untimestamped/submit_answer calls at the end.
    """
    indexed = [
        (idx, row) for idx, row in enumerate(rows) if isinstance(row, Mapping)
    ]

    def _sort_key(item: tuple[int, Mapping[str, Any]]) -> tuple[int, str, int]:
        idx, row = item
        tool = str(row.get("tool_name") or row.get("tool") or row.get("name") or "")
        ts = row.get("timestamp")
        is_tail = 1 if (ts is None or tool == "submit_answer") else 0
        return (is_tail, str(ts or ""), idx)

    indexed.sort(key=_sort_key)
    out: list[ToolObservation] = []
    for step_idx, (_, row) in enumerate(indexed, start=1):
        tool = str(row.get("tool_name") or row.get("tool") or row.get("name") or "tool")
        args = _parse_json_args(row.get("arguments"))
        raw_res = row.get("result")
        err_msg = str(row.get("error_message") or "").strip()
        if raw_res is None:
            res = err_msg
        elif isinstance(raw_res, (dict, list)):
            res = json.dumps(raw_res, ensure_ascii=False)
        else:
            res = str(raw_res)
        raw_status = str(row.get("status") or "")
        is_err = (
            raw_status.lower() in {"error", "tool error", "failed"}
            or bool(err_msg)
            or bool(res and _ERROR_PREFIX_RE.search(res))
        )
        out.append(
            ToolObservation(
                step=step_idx,
                tool=tool,
                arguments=args,
                result=res,
                is_error=is_err,
                raw_status=raw_status,
                step_label=str(row.get("step_label") or row.get("display_title") or ""),
            )
        )
    return out


def extract_actions(trace_or_doc: Any) -> list[ToolObservation]:
    """Extract verbatim ``ToolObservation`` steps from any Corral trace representation."""
    direct, messages, sources = _coerce_message_stream(trace_or_doc)
    if direct is not None:
        return direct
    obs = _extract_from_messages(messages, sources)
    if isinstance(trace_or_doc, Mapping) and isinstance(
        trace_or_doc.get("tool_calls"), list
    ):
        raw_tcs = trace_or_doc["tool_calls"]
        if len(raw_tcs) > len(obs):
            return _extract_from_tool_calls_list(raw_tcs)
    return obs


def _extract_from_flat_actions(
    rows: Sequence[Mapping[str, Any]],
) -> list[ToolObservation]:
    out: list[ToolObservation] = []
    for idx, row in enumerate(rows, start=1):
        tool = str(row.get("tool") or row.get("name") or "tool")
        args = _parse_json_args(row.get("arguments"))
        res = str(row.get("result") or "")
        raw_status = str(row.get("status") or "")
        is_err = raw_status.lower() in {"error", "tool error", "failed"} or bool(
            res and _ERROR_PREFIX_RE.search(res)
        )
        out.append(
            ToolObservation(
                step=int(row.get("step", idx)),
                tool=tool,
                arguments=args,
                result=res,
                is_error=is_err,
                raw_status=raw_status,
                step_label=str(row.get("step_label") or row.get("display_title") or ""),
            )
        )
    return out


def _extract_metadata(
    trace_or_doc: Any,
) -> tuple[str, str, str | None, str | None, float | None, str | None]:
    """Extract (trace_id, task_id, domain_hint, correct_answer, score, submitted_answer)."""
    if isinstance(trace_or_doc, NormalizedTrace):
        g = trace_or_doc.grouping
        snap = (
            trace_or_doc.snapshot if isinstance(trace_or_doc.snapshot, Mapping) else {}
        )
        return (
            str(trace_or_doc.source.identity or ""),
            str(g.task or snap.get("task_id") or ""),
            g.environment or snap.get("environment") or snap.get("domain"),
            _first_str(
                snap, ("correct_answer", "ground_truth", "expected_answer", "target")
            ),
            _optional_float(snap.get("score")),
            _first_str(snap, ("submitted_answer", "final_answer")),
        )
    if isinstance(trace_or_doc, Mapping):
        grouping = (
            trace_or_doc.get("grouping")
            if isinstance(trace_or_doc.get("grouping"), Mapping)
            else {}
        )
        eval_obj = (
            trace_or_doc.get("evaluation")
            if isinstance(trace_or_doc.get("evaluation"), Mapping)
            else {}
        )
        out_obj = (
            trace_or_doc.get("output")
            if isinstance(trace_or_doc.get("output"), Mapping)
            else {}
        )
        trace_id = str(
            trace_or_doc.get("trace_id")
            or trace_or_doc.get("trial_id")
            or trace_or_doc.get("execution_id")
            or ""
        )
        task_id = str(
            trace_or_doc.get("task_id")
            or trace_or_doc.get("task")
            or grouping.get("task")
            or ""
        )
        domain_hint = (
            trace_or_doc.get("domain")
            or trace_or_doc.get("environment")
            or grouping.get("environment")
        )
        correct = _first_str(
            trace_or_doc,
            ("correct_answer", "ground_truth", "expected_answer", "target"),
        ) or _first_str(
            eval_obj, ("expected", "ground_truth", "correct_answer", "target")
        )
        submitted = _first_str(
            trace_or_doc, ("submitted_answer", "final_answer")
        ) or _first_str(out_obj, ("answer", "final_answer"))
        score = _optional_float(
            trace_or_doc.get("score")
            if trace_or_doc.get("score") is not None
            else eval_obj.get("score")
        )
        return (
            trace_id,
            task_id,
            str(domain_hint) if domain_hint else None,
            correct,
            score,
            submitted,
        )
    return "", "", None, None, None, None


def _first_str(mapping: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for k in keys:
        v = mapping.get(k)
        if v is None:
            continue
        if isinstance(v, str) and v.strip():
            return v.strip()
        if isinstance(v, int | float | list | dict):
            return (
                json.dumps(v, ensure_ascii=False)
                if isinstance(v, dict)
                else (", ".join(str(x) for x in v) if isinstance(v, list) else str(v))
            )
    return None


def _optional_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    return None


def _extract_extra_metadata(trace_or_doc: Any) -> dict[str, Any]:
    """Extract scalar grouping/plotting metadata (model, agent, harness, trial, etc.)."""
    extra: dict[str, Any] = {}
    if isinstance(trace_or_doc, NormalizedTrace):
        g = trace_or_doc.grouping
        for attr in ("model", "agent", "harness", "level", "trial", "seed"):
            val = getattr(g, attr, None)
            if isinstance(val, str | int | float | bool):
                extra[attr] = val
        return extra
    if isinstance(trace_or_doc, Mapping):
        raw_meta = trace_or_doc.get("metadata")
        if isinstance(raw_meta, Mapping):
            for k, v in raw_meta.items():
                if isinstance(v, str | int | float | bool) or v is None:
                    extra[str(k)] = v
        grouping = trace_or_doc.get("grouping")
        for src in (grouping if isinstance(grouping, Mapping) else {}, trace_or_doc):
            for key in ("model", "agent", "harness", "level", "trial", "seed"):
                val = src.get(key)
                if key not in extra and isinstance(val, str | int | float | bool):
                    extra[key] = val
    return extra


def _load_json_path(path: str | Path) -> Any:
    """Load plain ``.json``, gzip-compressed ``.json.gz``, or xz ``.json.xz`` files."""
    p = Path(path)
    name = p.name.lower()
    if name.endswith(".gz"):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    if name.endswith(".xz"):
        with lzma.open(p, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(p.read_text(encoding="utf-8"))


_BOILERPLATE_USER_PREFIXES = (
    "no present unconstructive epistemic patterns detected",
    "no valid action was found",
)


def _message_text(msg: Mapping[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return " ".join(
            str(p.get("text", ""))
            for p in content
            if isinstance(p, Mapping) and p.get("text")
        ).strip()
    return ""


def _extract_user_prompt(trace_or_doc: Any) -> str:
    """Extract the public task prompt text across all transcript layouts (zero GT).

    Scans ``user`` and ``system`` messages without truncating to the first few
    turns, because coding and multi-agent harnesses (``codex``, ``openhands``,
    ``denario``) may emit the task specification later in ``messages`` or under
    ``role == "system"``, while ``epistemic``/``react`` may interleave short
    harness-nudge user messages early in the log.
    """
    if not isinstance(trace_or_doc, Mapping):
        return ""
    for key in ("user_prompt", "task_prompt", "prompt"):
        val = trace_or_doc.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    msgs = trace_or_doc.get("messages")
    if not isinstance(msgs, Sequence) or isinstance(msgs, str | bytes):
        return ""
    task_spec_parts: list[str] = []
    fallback_user_parts: list[str] = []
    for msg in msgs:
        if not isinstance(msg, Mapping):
            continue
        role = msg.get("role")
        if role not in ("user", "system"):
            continue
        text = _message_text(msg)
        if not text:
            continue
        low = text.lower()
        if any(low.startswith(pref) for pref in _BOILERPLATE_USER_PREFIXES):
            continue
        if "node_a" in low or "measurements:" in low:
            task_spec_parts.append(text)
            break
        if "measurements" in low or ("task:" in low and "description:" in low):
            if len(task_spec_parts) < 3:
                task_spec_parts.append(text)
        elif role == "user" and len(fallback_user_parts) < 2:
            fallback_user_parts.append(text)
    if task_spec_parts:
        return "\n".join(task_spec_parts)
    return "\n".join(fallback_user_parts)


def quantify_trace(
    trace_or_doc: Any,
    *,
    domain: str | None = None,
    correct_answer: str | None = None,
    submitted_answer: str | None = None,
    score: float | None = None,
    mixture_size: int | None = None,
    falsification_weight: float | None = None,
    temperature: float = 1.0,
    untested_prior: float | None = None,
    deduplicate_evidence: bool = False,
    observer: DomainObserver | None = None,
    metadata: Mapping[str, Any] | None = None,
    verify: bool = True,
) -> SupportTrajectory:
    """Compute a verified Bayesian empirical support trajectory for one Corral trace."""
    if isinstance(trace_or_doc, str | Path):
        trace_or_doc = _load_json_path(trace_or_doc)

    actions = extract_actions(trace_or_doc)
    trace_id, task_id, domain_hint, doc_correct, doc_score, doc_submitted = (
        _extract_metadata(trace_or_doc)
    )
    merged_meta = _extract_extra_metadata(trace_or_doc)
    if metadata:
        merged_meta.update(metadata)
    if not merged_meta.get("user_prompt"):
        prompt_text = _extract_user_prompt(trace_or_doc)
        if prompt_text:
            merged_meta["user_prompt"] = prompt_text
    resolved_domain = domain or detect_domain(actions, hint=domain_hint or task_id)
    domain_obs = observer or get_domain_observer(
        resolved_domain, falsification_weight=falsification_weight
    )
    engine = NeutralObserver(
        domain_obs,
        temperature=temperature,
        untested_prior=untested_prior,
        deduplicate_evidence=deduplicate_evidence,
    )
    return engine.evaluate(
        actions,
        trace_id=trace_id,
        task_id=task_id,
        submitted_answer=submitted_answer
        if submitted_answer is not None
        else doc_submitted,
        correct_answer=correct_answer if correct_answer is not None else doc_correct,
        mixture_size=mixture_size,
        score=score if score is not None else doc_score,
        metadata=merged_meta,
        verify=verify,
    )


def _extract_task_meta(
    doc_meta: Mapping[str, Any], task_id: str, default_env: str | None
) -> tuple[dict[str, Any], str | None]:
    task_meta: dict[str, Any] = {}
    model_by_task = (
        doc_meta.get("model", {}).get("by_task")
        if isinstance(doc_meta.get("model"), Mapping)
        else None
    )
    if isinstance(model_by_task, Mapping) and isinstance(
        model_by_task.get(task_id), str
    ):
        task_meta["model"] = model_by_task[task_id]
    agent_by_task = (
        doc_meta.get("agent", {}).get("by_task")
        if isinstance(doc_meta.get("agent"), Mapping)
        else None
    )
    if isinstance(agent_by_task, Mapping) and isinstance(
        agent_by_task.get(task_id), Mapping
    ):
        ag = agent_by_task[task_id]
        if isinstance(ag.get("id"), str):
            task_meta["agent"] = ag["id"]
        if "model" not in task_meta and isinstance(ag.get("runtime"), Mapping):
            rt_model = ag["runtime"].get("model")
            if isinstance(rt_model, str):
                task_meta["model"] = rt_model
    env_by_task = (
        doc_meta.get("environment", {}).get("by_task")
        if isinstance(doc_meta.get("environment"), Mapping)
        else None
    )
    task_env = default_env
    if isinstance(env_by_task, Mapping) and isinstance(
        env_by_task.get(task_id), Mapping
    ):
        rt = env_by_task[task_id].get("runtime")
        if isinstance(rt, Mapping):
            if isinstance(rt.get("name"), str):
                task_env = rt["name"]
            opts = rt.get("options")
            if isinstance(opts, Mapping) and isinstance(opts.get("level"), int | str):
                task_meta["level"] = opts["level"]
    return task_meta, task_env


def _quantify_task_results(
    doc: Mapping[str, Any],
    task_results: Mapping[str, Any],
    gt_map: Mapping[str, str],
    q_kwargs: Mapping[str, Any],
) -> list[SupportTrajectory]:
    doc_meta = doc.get("metadata") if isinstance(doc.get("metadata"), Mapping) else {}
    report_defaults = _extract_extra_metadata(doc)
    report_env = (
        doc.get("environment")
        or (
            doc_meta.get("environment")
            if isinstance(doc_meta.get("environment"), str)
            else None
        )
        or doc.get("domain")
        or (doc_meta.get("domain") if isinstance(doc_meta.get("domain"), str) else None)
    )
    trajectories: list[SupportTrajectory] = []
    for task_id, entry in task_results.items():
        if not isinstance(entry, Mapping):
            continue
        task_meta, task_env = _extract_task_meta(doc_meta, str(task_id), report_env)
        for trial in entry.get("trials") or []:
            if not isinstance(trial, Mapping) or not (
                trial.get("messages") or trial.get("actions")
            ):
                continue
            enriched: dict[str, Any] = {
                **trial,
                "task_id": trial.get("task_id") or task_id,
            }
            if task_env and not (enriched.get("domain") or enriched.get("environment")):
                enriched["environment"] = task_env
            merged_meta = {
                **report_defaults,
                **task_meta,
                **_extract_extra_metadata(trial),
            }
            trajectories.append(
                quantify_trace(
                    enriched,
                    correct_answer=gt_map.get(str(task_id)),
                    metadata=merged_meta,
                    **q_kwargs,
                )
            )
    return trajectories


def quantify_benchmark_report(
    report_or_path: Mapping[str, Any] | Sequence[Mapping[str, Any]] | str | Path,
    *,
    ground_truths: Mapping[str, str] | None = None,
    domain: str | None = None,
    falsification_weight: float | None = None,
    temperature: float = 1.0,
    untested_prior: float | None = None,
    deduplicate_evidence: bool = False,
    verify: bool = True,
) -> list[SupportTrajectory]:
    """Quantify support trajectories from a BenchmarkResult, trace list, or single trace."""
    doc: Any = (
        _load_json_path(report_or_path)
        if isinstance(report_or_path, str | Path)
        else report_or_path
    )
    gt_map = dict(ground_truths or {})
    q_kwargs: dict[str, Any] = {
        "domain": domain,
        "falsification_weight": falsification_weight,
        "temperature": temperature,
        "untested_prior": untested_prior,
        "deduplicate_evidence": deduplicate_evidence,
        "verify": verify,
    }
    if isinstance(doc, list):
        return [
            quantify_trace(
                item,
                correct_answer=gt_map.get(
                    str(item.get("task_id") or item.get("task") or "")
                ),
                **q_kwargs,
            )
            for item in doc
            if isinstance(item, Mapping)
        ]

    task_results = doc.get("task_results") if isinstance(doc, Mapping) else None
    if not isinstance(task_results, Mapping):
        tid = (
            str(doc.get("task_id") or doc.get("task") or "")
            if isinstance(doc, Mapping)
            else ""
        )
        return [quantify_trace(doc, correct_answer=gt_map.get(tid), **q_kwargs)]

    return _quantify_task_results(doc, task_results, gt_map, q_kwargs)


def sensitivity_sweep(
    trace_or_doc: Any,
    *,
    falsification_weights: Sequence[float] = (-2.0, -3.5, -5.0, -7.0),
    temperatures: Sequence[float] = (1.0,),
    untested_priors: Sequence[float | None] = (None,),
    deduplicate_options: Sequence[bool] = (False,),
    domain: str | None = None,
    correct_answer: str | None = None,
    submitted_answer: str | None = None,
    mixture_size: int | None = None,
) -> dict[str, Any]:
    """Sweep Bayesian specification axes (fw, temperature, open-world pi0, dedup)."""
    runs: list[dict[str, Any]] = []
    verdicts: set[str] = set()
    for fw in falsification_weights:
        for temp in temperatures:
            for pi0 in untested_priors:
                for dedup in deduplicate_options:
                    traj = quantify_trace(
                        trace_or_doc,
                        domain=domain,
                        correct_answer=correct_answer,
                        submitted_answer=submitted_answer,
                        mixture_size=mixture_size,
                        falsification_weight=fw,
                        temperature=temp,
                        untested_prior=pi0,
                        deduplicate_evidence=dedup,
                        verify=True,
                    )
                    verdicts.add(traj.verdict)
                    runs.append(
                        {
                            "falsification_weight": float(fw),
                            "temperature": float(temp),
                            "untested_prior": pi0,
                            "deduplicate_evidence": bool(dedup),
                            "verdict": traj.verdict,
                            "p_peak_final": round(traj.p_peak_final, 4),
                            "p_submitted_final": (
                                round(traj.p_submitted_final, 4)
                                if traj.p_submitted_final is not None
                                else None
                            ),
                            "p_correct_final": (
                                round(traj.p_correct_final, 4)
                                if traj.p_correct_final is not None
                                else None
                            ),
                            "deficit_at_submit": traj.deficit_at_submit,
                            "ig_final_bits": round(traj.ig_final_bits, 4),
                        }
                    )
    return {
        "verdict_invariant": len(verdicts) == 1,
        "verdicts": sorted(verdicts),
        "runs": runs,
    }


__all__ = [
    "extract_actions",
    "quantify_benchmark_report",
    "quantify_trace",
    "sensitivity_sweep",
]
