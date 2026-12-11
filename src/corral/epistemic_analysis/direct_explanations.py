"""Verify Decisions candidates against the supplied scientific trajectory."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

import httpx
from openai import APIConnectionError, APIStatusError

from corral.epistemic_analysis.epistemic_prompts import EXPLANATION_RULES
from corral.epistemic_analysis.explanations import (
    explanation_schema,
    parse_explanations,
)
from corral.epistemic_analysis.live_checks import VERIFY_LIVE_CHECKS, LiveCheck
from corral.report.logging import logger

if TYPE_CHECKING:
    from openai import AsyncOpenAI

    from corral.epistemic_analysis.motifs import Motif


class ExplanationStreamInterrupted(RuntimeError):
    """The transport ended before publishing a terminal response."""


async def _stream_response(
    client: AsyncOpenAI, body: dict[str, Any], *, timeout_s: float, max_retries: int
) -> Any:
    # SDK retries cover opening the request, not failures while consuming SSE.
    # Own the complete attempt here to avoid multiplying the retry budgets.
    request_client = client.with_options(max_retries=0, timeout=timeout_s)

    async def read_response():
        stream = await request_client.responses.create(**body, stream=True)
        async with stream:
            async for event in stream:
                if event.type in {
                    "response.completed",
                    "response.failed",
                    "response.incomplete",
                }:
                    # Terminal events contain the full output and usage. Never
                    # use a partial JSON delta as an epistemic assessment.
                    return event.response
        raise ExplanationStreamInterrupted("No terminal explanation response")

    for attempt in range(max_retries + 1):
        try:
            return await asyncio.wait_for(read_response(), timeout=timeout_s)
        except (
            APIConnectionError,
            APIStatusError,
            httpx.TransportError,
            TimeoutError,
            ExplanationStreamInterrupted,
        ) as exc:
            if isinstance(exc, APIStatusError) and not (
                exc.status_code in {408, 409, 429} or exc.status_code >= 500
            ):
                raise
            if attempt == max_retries:
                raise
            logger.warning(
                "Epistemic explanation stream retry {}/{} after {}",
                attempt + 1,
                max_retries,
                type(exc).__name__,
            )
            await asyncio.sleep(min(0.5 * 2**attempt, 8))
    raise AssertionError("unreachable")


async def explain_patterns(
    client: AsyncOpenAI,
    *,
    model: str,
    motifs: list[Motif | LiveCheck],
    trajectory: list[dict[str, Any]],
    task: str | list[dict[str, Any]],
    available_tools=None,
    stream: bool = False,
    timeout_s: float = 120,
    max_retries: int = 2,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Verify candidates with a support judgment and a concrete prose explanation."""
    names = [m.name for m in motifs]
    body = {
        "model": model,
        "store": False,
        "instructions": VERIFY_LIVE_CHECKS
        if any(isinstance(m, LiveCheck) for m in motifs)
        else EXPLANATION_RULES,
        "input": json.dumps(
            {
                "task": task,
                **(
                    {"available_tools": available_tools}
                    if available_tools is not None
                    else {}
                ),
                "messages": trajectory,
                "candidate_patterns": [
                    {"name": m.name, "kind": m.kind, "criteria": m.criteria}
                    for m in motifs
                ],
            },
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ),
        "text": {
            "format": {
                "type": "json_schema",
                "name": "epistemic_pattern_explanations",
                "strict": True,
                "schema": explanation_schema(names),
            }
        },
    }
    response = (
        await _stream_response(
            client, body, timeout_s=timeout_s, max_retries=max_retries
        )
        if stream
        else await client.responses.create(**body)
    )
    if response.status != "completed":
        raise ValueError("Epistemic explanation response did not complete")
    explanations = parse_explanations(response.output_text, names)
    return explanations, response.model_dump(mode="json")
