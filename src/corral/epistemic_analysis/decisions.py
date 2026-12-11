"""Standalone, prefix-only epistemic annotation via OpenAI's Decisions API.

This module accepts ordinary message dictionaries and has no agent/session
dependency. It classifies final motifs directly, without extracting a graph.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import weakref
from dataclasses import replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import httpx
from openai import APIConnectionError, APIStatusError

from corral.core.messages import public_message
from corral.epistemic_analysis.annotation_transcript import (
    _parts,
    initial_instructions,
    scientific_messages,
)
from corral.epistemic_analysis.context import (
    DEFAULT_REVIEW_TOOL_OUTPUT_CHARS,
    review_messages,
    validate_review_cap,
)
from corral.epistemic_analysis.decision_thresholds import resolve_pattern_thresholds
from corral.epistemic_analysis.direct_explanations import (
    ExplanationStreamInterrupted,
    explain_patterns,
)
from corral.epistemic_analysis.epistemic_prompts import (
    ANNOTATION_RULES,
    MOTIF_ANNOTATION_INPUT,
    RELATION_DESCRIPTIONS,
    STATUS_DESCRIPTIONS,
)
from corral.epistemic_analysis.live_checks import live_selection_policy
from corral.epistemic_analysis.motifs import (
    motif_questions,
    select_motifs,
)
from corral.epistemic_analysis.ontology import NODE_CRITERIA
from corral.epistemic_analysis.schema import (
    REPORT_MESSAGE_NAME,
    SUBMISSION_REVIEW_MESSAGE_NAME,
    EpistemicReport,
    MotifAssessment,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from openai import AsyncOpenAI

DEFAULT_DECISIONS_MODEL = "gpt-6-luna"
DEFAULT_EXPLANATION_CONCURRENCY = 8


class DecisionsAnnotationError(RuntimeError):
    """The endpoint returned an incomplete or invalid motif assessment."""


def saved_trajectory(document):
    """Recover public messages and the recorded task from a raw or normalized trace."""
    if isinstance(document, dict) and "messages" not in document:
        document = document.get("trace")
    messages = document.get("messages") if isinstance(document, dict) else None
    if not isinstance(messages, list) or not messages:
        raise ValueError("Trace requires a nonempty messages array")
    sources = document.get("message_sources", [])
    if not isinstance(sources, list) or len(sources) not in (0, len(messages)):
        raise ValueError("Expected one source mapping per message")
    public = []
    for index, saved in enumerate(messages):
        if not isinstance(saved, dict) or not isinstance(saved.get("role"), str):
            raise ValueError(f"Invalid trace message at index {index}")
        message = saved
        if sources:
            source = sources[index]
            if not isinstance(source, dict) or not isinstance(
                message.get("content"), str
            ):
                raise ValueError(f"Invalid normalized message at index {index}")
            content, fields = _parts(message, source)
            message = {
                **message,
                **{
                    k: v
                    for k, v in (fields or {}).items()
                    if k in {"tool_calls", "function_call"}
                },
                **{k: source[k] for k in ("name", "tool_call_id") if k in source},
                "role": source.get("original_role", message["role"]),
                "content": source.get("original_content", content),
            }
        if message["role"] in {"system", "developer"}:
            public.append(public_message(message))
        else:
            public.extend(scientific_messages([message]))
    task = initial_instructions(public)
    return public[len(task) :], task


def _probability(value: Any) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0 <= value <= 1
    )


def _parse_assessments(
    payload: Mapping[str, Any], motifs
) -> tuple[MotifAssessment, ...]:
    answers = payload.get("answers")
    if not isinstance(answers, list) or len(answers) != len(motifs):
        raise DecisionsAnnotationError(
            "Expected exactly one Decisions answer per motif"
        )
    assessments = []
    for motif, answer in zip(motifs, answers, strict=True):
        if not isinstance(answer, dict) or answer.get("name") != motif.name:
            raise DecisionsAnnotationError(
                f"Missing or out-of-order answer: {motif.name}"
            )
        if answer.get("type") == "refusal":
            assessments.append(
                MotifAssessment(
                    motif.name, motif.kind, motif.family, "uncertain", None, {}, True
                )
            )
            continue
        probabilities = answer.get("probabilities")
        if (
            answer.get("type") != "choice"
            or not isinstance(answer.get("choice"), str)
            or answer["choice"] not in STATUS_DESCRIPTIONS
            or not _probability(answer.get("confidence"))
            or not isinstance(probabilities, list)
            or len(probabilities) != len(STATUS_DESCRIPTIONS)
        ):
            raise DecisionsAnnotationError(f"Invalid choice answer: {motif.name}")
        distribution = {}
        for entry in probabilities:
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("value"), str)
                or entry["value"] not in STATUS_DESCRIPTIONS
                or entry["value"] in distribution
                or not _probability(entry.get("probability"))
            ):
                raise DecisionsAnnotationError(f"Invalid probabilities: {motif.name}")
            distribution[entry["value"]] = float(entry["probability"])
        if not math.isclose(sum(distribution.values()), 1, abs_tol=0.01):
            raise DecisionsAnnotationError(
                f"Probabilities do not sum to one: {motif.name}"
            )
        assessments.append(
            MotifAssessment(
                motif.name,
                motif.kind,
                motif.family,
                answer["choice"],
                float(answer["confidence"]),
                distribution,
            )
        )
    return tuple(assessments)


class DecisionsAnnotator:
    """Classify motifs, then verify selected candidates concurrently.

    Credentials default to OPENAI_API_KEY. A supplied AsyncOpenAI client remains
    caller-owned; otherwise a client is opened and closed for each annotation.
    SDK retries and timeout are bounded. Errors propagate rather than presenting
    a failed assessment as 'absent'. No conversation is silently truncated.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_DECISIONS_MODEL,
        explanation_model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 120,
        max_retries: int = 2,
        client: AsyncOpenAI | None = None,
        include_explanations: bool = True,
        stream_explanations: bool = False,
        explanation_concurrency: int = DEFAULT_EXPLANATION_CONCURRENCY,
        pattern_thresholds: str | Mapping[str, float] | None = None,
        motif_names: Sequence[str] | None = None,
        tool_output_max_chars: int = DEFAULT_REVIEW_TOOL_OUTPUT_CHARS,
        explain_actionable_only: bool = False,
        batch_explanations: bool = False,
    ) -> None:
        if timeout_s <= 0 or not math.isfinite(timeout_s):
            raise ValueError("timeout_s must be finite and positive")
        if (
            isinstance(max_retries, bool)
            or not isinstance(max_retries, int)
            or max_retries < 0
        ):
            raise ValueError("max_retries must be a nonnegative integer")
        if (
            isinstance(explanation_concurrency, bool)
            or not isinstance(explanation_concurrency, int)
            or explanation_concurrency < 1
        ):
            raise ValueError("explanation_concurrency must be a positive integer")
        validate_review_cap(tool_output_max_chars)
        self.review_cap = tool_output_max_chars
        self.model = model
        self.motifs = select_motifs(motif_names)
        self.explanation_model = explanation_model or model
        self.api_key = api_key
        self.base_url = base_url
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.client = client
        self.include_explanations = include_explanations
        self.stream_explanations = stream_explanations
        self.explanation_concurrency = explanation_concurrency
        self.explain_actionable_only = explain_actionable_only
        self.batch_explanations = batch_explanations
        self._owned_clients: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, AsyncOpenAI
        ] = weakref.WeakKeyDictionary()
        self.pattern_thresholds, self.selection_policy = resolve_pattern_thresholds(
            pattern_thresholds
        )
        self.selection_policy["backend"] = "decisions"

    def _get_client(self) -> AsyncOpenAI:
        if self.client is not None:
            return self.client
        loop = asyncio.get_running_loop()
        client = self._owned_clients.get(loop)
        if client is None:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout_s,
                max_retries=self.max_retries,
            )
            self._owned_clients[loop] = client
        return client

    async def aclose(self) -> None:
        loop = asyncio.get_running_loop()
        client = self._owned_clients.pop(loop, None)
        if client is not None:
            await client.close()

    async def _request(
        self, client: AsyncOpenAI, body: dict[str, Any]
    ) -> dict[str, Any]:
        decisions = getattr(client, "decisions", None)
        if decisions is not None:
            response = await decisions.create(**body)
            payload = response.model_dump(mode="json")
        else:
            # Generic SDK transport also supports releases predating Decisions.
            payload = await client.post("/decisions", body=body, cast_to=dict[str, Any])
        if not isinstance(payload, dict):
            raise DecisionsAnnotationError("Decisions response must be an object")
        return payload

    async def _explain_candidates(
        self,
        client: AsyncOpenAI,
        candidates,
        trajectory: list[dict[str, Any]],
        task: str | list[dict[str, Any]],
        available_tools,
    ) -> tuple[dict[str, dict[str, Any]], tuple[dict[str, Any], ...]]:
        from corral.epistemic_analysis.live_checks import LiveCheck

        # The limit belongs to this assessment: shared annotators keep concurrent
        # trials independent, and can be reused across event loops.
        gate = asyncio.Semaphore(self.explanation_concurrency)

        if self.batch_explanations:
            live_group = [m for m in candidates if isinstance(m, LiveCheck)]
            motif_group = [m for m in candidates if not isinstance(m, LiveCheck)]
            groups = [g for g in (motif_group, live_group) if g]
        else:
            groups = [[motif] for motif in candidates]

        async def explain(group):
            async with gate:
                return await explain_patterns(
                    client,
                    model=self.explanation_model,
                    motifs=group,
                    trajectory=trajectory,
                    task=task,
                    available_tools=available_tools,
                    **(
                        {
                            "stream": True,
                            "timeout_s": self.timeout_s,
                            "max_retries": self.max_retries,
                        }
                        if self.stream_explanations
                        else {}
                    ),
                )

        pending = [asyncio.create_task(explain(group)) for group in groups]
        try:
            results = await asyncio.gather(*pending)
        except BaseException:
            # gather does not cancel siblings on a request/validation failure.
            # Drain them before the annotation's client can be closed, including
            # when the caller cancels a trial or an explanation stream fails.
            for request in pending:
                request.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            raise
        explanations = {
            name: item for items, _ in results for name, item in items.items()
        }
        return explanations, tuple(payload for _, payload in results)

    async def _assess(
        self,
        client: AsyncOpenAI,
        body: dict[str, Any],
        trajectory: list[dict[str, Any]],
        task: str | list[dict[str, Any]],
        motifs,
        available_tools,
    ) -> tuple[dict[str, Any], tuple[MotifAssessment, ...], tuple[dict[str, Any], ...]]:
        try:
            payload = await self._request(client, body)
        except (
            APIConnectionError,
            APIStatusError,
            httpx.TransportError,
            TimeoutError,
        ) as exc:
            raise DecisionsAnnotationError(
                f"Epistemic classification request failed: {type(exc).__name__} "
                f"(model={self.model}, timeout_s={self.timeout_s}, "
                f"max_retries={self.max_retries})"
            ) from None
        assessments = tuple(
            self._select(a) for a in _parse_assessments(payload, motifs)
        )
        if self.explain_actionable_only:
            from corral.epistemic_analysis.patterns import DESCRIPTIVE_ANTIPATTERNS

            candidate_names = {
                a.name
                for a in assessments
                if a.feedback_candidate
                and a.status == "active"
                and a.kind == "antipattern"
                and a.name not in DESCRIPTIVE_ANTIPATTERNS
            }
        else:
            candidate_names = {a.name for a in assessments if a.feedback_candidate}
        explanation_payloads = ()
        if candidate_names and self.include_explanations:
            try:
                explanations, explanation_payloads = await self._explain_candidates(
                    client,
                    [m for m in motifs if m.name in candidate_names],
                    trajectory,
                    task,
                    available_tools,
                )
            except ValueError as exc:
                raise DecisionsAnnotationError(str(exc)) from exc
            except (
                APIConnectionError,
                APIStatusError,
                httpx.TransportError,
                TimeoutError,
                ExplanationStreamInterrupted,
            ) as exc:
                raise DecisionsAnnotationError(
                    f"Epistemic explanation request failed: {type(exc).__name__} "
                    f"(model={self.explanation_model}, timeout_s={self.timeout_s}, "
                    f"max_retries={self.max_retries}, stream={self.stream_explanations})"
                ) from None
            assessments = tuple(
                replace(
                    a,
                    explanation=explanations[a.name]["explanation"],
                    explanation_supported=explanations[a.name]["supported"],
                )
                if a.name in explanations
                else a
                for a in assessments
            )
        return payload, assessments, explanation_payloads

    def _select(self, assessment: MotifAssessment) -> MotifAssessment:
        if self.pattern_thresholds is None or assessment.family == "live_behavior":
            return replace(
                assessment,
                selected=assessment.status == "active" and not assessment.refused,
            )
        threshold = self.pattern_thresholds[assessment.name]
        probability = (
            None
            if assessment.refused
            else round(
                assessment.probabilities["active"]
                + assessment.probabilities["resolved"],
                12,
            )
        )
        return replace(
            assessment,
            selection_probability=probability,
            selection_threshold=threshold,
            selected=probability is not None and probability >= threshold,
        )

    async def annotate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        task: str | list[dict[str, Any]] = "",
        checks=(),
        available_tools=None,
    ) -> EpistemicReport:
        """Assess the full prefix provided by the caller, including the first turn."""
        original = scientific_messages(messages)
        trajectory = review_messages(original, self.review_cap)
        checks = tuple(
            check
            for check in checks
            if check.name != "contradiction_without_repair"
            or any(m.name == check.name for m in self.motifs)
        )
        live_names = {c.name for c in checks}
        graph_motifs = tuple(m for m in self.motifs if m.name not in live_names)
        motifs = (*graph_motifs, *checks)
        source = {"task": task, "messages": original}
        if available_tools is not None:
            source["available_tools"] = available_tools
        serialization = {
            "ensure_ascii": False,
            "allow_nan": False,
            "separators": (",", ":"),
        }
        serialized = json.dumps({**source, "messages": trajectory}, **serialization)
        source_text = (
            serialized
            if trajectory == original
            else json.dumps(source, **serialization)
        )
        # Serialize tool calls/results as text: Decisions does not execute tools.
        body = {
            "model": self.model,
            "input": MOTIF_ANNOTATION_INPUT.format(
                rules=(
                    ANNOTATION_RULES
                    + "\nFor behavioral checks, apply each question's source-based "
                    "criteria and live temporal scope independently of the graph."
                    if checks
                    else ANNOTATION_RULES
                ),
                nodes=json.dumps(NODE_CRITERIA, ensure_ascii=False),
                relations=json.dumps(RELATION_DESCRIPTIONS, ensure_ascii=False),
                trajectory=serialized,
            ),
            "questions": [
                *motif_questions(graph_motifs),
                *(check.decision_question() for check in checks),
            ],
        }
        client = self._get_client()
        payload, assessments, explanation_payloads = await self._assess(
            client, body, trajectory, task, motifs, available_tools
        )
        usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "llm_calls": 0,
        }
        for response in (payload, *explanation_payloads):
            raw_usage = response.get("usage") or {}
            if not isinstance(raw_usage, dict):
                raise DecisionsAnnotationError("Invalid annotation usage")
            details = raw_usage.get("output_tokens_details") or {}
            if not isinstance(details, dict):
                raise DecisionsAnnotationError(
                    "Invalid annotation output token details"
                )
            usage["input_tokens"] += raw_usage.get("input_tokens", 0)
            usage["output_tokens"] += raw_usage.get("output_tokens", 0)
            usage["reasoning_tokens"] += details.get("reasoning_tokens", 0)
            usage["llm_calls"] += 1
        return EpistemicReport(
            model=payload.get("model", self.model),
            assessed_at=datetime.now(timezone.utc).isoformat(),
            message_count=len(trajectory),
            trajectory_sha256=hashlib.sha256(source_text.encode()).hexdigest(),
            assessments=assessments,
            usage=usage,
            raw_response=payload,
            raw_explanation_response=(
                explanation_payloads[0] if len(explanation_payloads) == 1 else None
            ),
            raw_explanation_responses=explanation_payloads,
            # Reports are detached snapshots, including nested threshold maps.
            selection_policy={
                **json.loads(json.dumps(self.selection_policy)),
                **live_selection_policy(checks),
            },
        )


__all__ = [
    "REPORT_MESSAGE_NAME",
    "SUBMISSION_REVIEW_MESSAGE_NAME",
    "DecisionsAnnotationError",
    "DecisionsAnnotator",
    "EpistemicReport",
    "MotifAssessment",
]
