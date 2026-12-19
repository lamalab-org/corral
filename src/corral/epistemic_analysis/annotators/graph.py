"""One span-classification workflow for node and edge annotation."""

from __future__ import annotations

import contextlib
import copy
import json
import math
import re
from contextvars import ContextVar
from dataclasses import dataclass, replace
from itertools import islice
from typing import TYPE_CHECKING, Any

from corral.epistemic_analysis.context import (
    SUBMIT_ANSWER_ACTION,
    current_context,
    message_support,
    observation_indices,
    task_message_indices,
    view_instructions,
)
from corral.epistemic_analysis.decision_applicability import SAVED_FIELDS
from corral.epistemic_analysis.epistemic_prompts import (
    EDGE_ONTOLOGY,
    NODE_ONTOLOGY,
    NODE_RULES,
    graph_duplicate_question,
    graph_edge_question,
    graph_edge_support_question,
    graph_edge_target_question,
    graph_final_claim_question,
    graph_node_question,
    graph_span_coarse_question,
)
from corral.epistemic_analysis.graph import (
    coerce_edge,
    coerce_node,
    edge_pair_coverage,
    is_runtime_notice,
    iter_windows,
    normalize_whitespace,
    sha1_hex,
)
from corral.epistemic_analysis.graph_semantics import (
    GRAPH_SEMANTICS_VERSION,
    claim_ranges,
    submission_claim_ranges,
)
from corral.epistemic_analysis.ontology import (
    EDGE_RELATIONS,
    NODE_TYPES,
    PASS_A_INSTRUCTIONS,
    PASS_A_SYSTEM,
    PASS_B_INSTRUCTIONS,
    relation_allowed,
)
from corral.epistemic_analysis.schema import content_hash

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


MAX_CHOICES = 255
# Edge-support decisions offer each message plus a final "none" choice.
MAX_WINDOW = MAX_CHOICES - 1
TAGGED_UNIT = re.compile(
    r"<action>.*?</action>(?:\s*<action_input>.*?</action_input>)?"
    r"|<final_answer>.*?</final_answer>",
    re.DOTALL,
)


@dataclass(frozen=True)
class AnnotationBackend:
    """Node and edge passes with reproducibility metadata."""

    extract_nodes: Callable[..., Awaitable[tuple[list[dict[str, Any]], list[str]]]]
    extract_edges: Callable[..., Awaitable[tuple[list[dict[str, Any]], list[str]]]]
    provenance: dict[str, Any]
    prepare: Callable[[], Awaitable[Any]] | None = None
    close: Callable[[], Awaitable[None]] | None = None

    def resolved_models(self) -> set[str]:
        return _resolved_models.get() or set()


_resolved_models: ContextVar[set[str] | None] = ContextVar(
    "annotation_models", default=None
)


def record_model(model: str | None) -> None:
    if model:
        _resolved_models.set((_resolved_models.get() or set()) | {model})


def reset_models() -> None:
    _resolved_models.set(set())


class AnnotationError(RuntimeError):
    """A failed request or an invalid structured decision."""


def _probability(value: Any) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0 <= value <= 1
    )


def validate_answers(
    payload: Any, questions: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Reject incomplete responses instead of silently dropping annotations."""
    answers = payload.get("answers") if isinstance(payload, dict) else None
    if not isinstance(answers, dict):
        raise AnnotationError("Annotation response is missing the answers map")
    for key, question in questions.items():
        answer = answers.get(key)
        if not isinstance(answer, dict) or answer.get("type") != question["type"]:
            raise AnnotationError(f"Missing or mistyped annotation answer: {key}")
        if question["type"] == "noul":
            if not _probability(answer.get("noul")):
                raise AnnotationError(f"Invalid Noul probability: {key}")
        else:
            probabilities = answer.get("probabilities")
            choice = answer.get("choice")
            if (
                not isinstance(choice, str)
                or choice not in question["criteria"]
                or not _probability(answer.get("confidence"))
                or (
                    probabilities is not None
                    and (
                        not isinstance(probabilities, dict)
                        or set(probabilities) != set(question["criteria"])
                        or not all(_probability(p) for p in probabilities.values())
                        or not math.isclose(
                            sum(probabilities.values()), 1, abs_tol=0.01
                        )
                    )
                )
            ):
                raise AnnotationError(f"Invalid Choice answer: {key}")
    return {key: answers[key] for key in questions}


@dataclass(frozen=True)
class Span:
    msg_idx: int
    offset: int
    quote: str
    kind: str
    tool_name: str | None = None
    call_id: str | None = None

    @property
    def key(self) -> str:
        return f"m{self.msg_idx}_s{self.offset}"

    @property
    def support(self) -> list[dict[str, Any]]:
        context = current_context()
        if context is not None:
            retained = []
            for r in context.view.mappings[self.msg_idx]["retained_ranges"]:
                start = max(self.offset, r["view_start"])
                end = min(self.offset + len(self.quote), r["view_end"])
                if start < end:
                    original = r["original_start"] + start - r["view_start"]
                    retained.append(
                        {
                            "msg_idx": self.msg_idx,
                            "quote": self.quote[
                                start - self.offset : end - self.offset
                            ],
                            "start": original,
                            "end": original + end - start,
                        }
                    )
            return retained
        return [
            {
                "msg_idx": self.msg_idx,
                "quote": self.quote,
                "start": self.offset,
                "end": self.offset + len(self.quote),
            }
        ]


def _prose_spans(
    messages: list[dict[str, Any]], max_chars: int, *, observations=None, tasks=None
) -> list[Span]:
    """Split prose into exact substrings; preserve actions and their arguments."""
    spans = []

    def add_prose(idx: int, text: str, offset: int, kind: str = "prose") -> None:
        for match in re.finditer(r"\S[\s\S]*?(?=\n|(?<=[.!?])\s+|$)", text):
            quote = match.group()
            for low, high in claim_ranges(quote):
                for start in range(low, high, max_chars):
                    part = quote[start : min(high, start + max_chars)]
                    if part.strip():
                        spans.append(
                            Span(idx, offset + match.start() + start, part, kind)
                        )

    observations = (
        observation_indices(messages) if observations is None else observations
    )
    tasks = task_message_indices(messages, observations) if tasks is None else tasks
    context = current_context()
    for idx, message in enumerate(messages):
        content = str(message.get("content", "") or "")
        if idx in observations:
            call_id = message.get("tool_call_id")
            if (
                not call_id
                and context is not None
                and len(messages) == len(context.view.mappings)
                and context.view.mappings[idx].get("msg_idx") == idx
            ):
                call_id = (
                    context.view.mappings[idx]
                    .get("tool_identity", {})
                    .get("tool_call_id")
                )
            spans.append(Span(idx, 0, content, "observation", call_id=call_id))
            continue
        if idx in tasks and content.strip():
            add_prose(idx, content, 0, "task")
            continue
        # System instructions and later user messages supply context.
        if message.get("role", "").lower() != "assistant":
            continue
        if is_runtime_notice(content):
            continue  # Assigned N deterministically after node extraction.
        cursor = 0
        for match in TAGGED_UNIT.finditer(content):
            add_prose(idx, content[cursor : match.start()], cursor)
            if match.group().startswith("<action>"):
                spans.append(Span(idx, match.start(), match.group(), "action"))
            else:
                # Classify the contents too, so F does not hide H/J/C nodes.
                body_start = match.start() + len("<final_answer>")
                body_end = match.end() - len("</final_answer>")
                add_prose(idx, content[body_start:body_end], body_start, "final")
            cursor = match.end()
        add_prose(idx, content[cursor:], cursor)
    return spans


def _saved_json_members(text):
    """Return exact top-level JSON member bounds, including escaped string values."""
    decoder = json.JSONDecoder()
    position = text.index("{") + 1
    while True:
        while text[position].isspace() or text[position] == ",":
            position += 1
        if text[position] == "}":
            return
        key, position = decoder.raw_decode(text, position)
        while text[position].isspace():
            position += 1
        if text[position] != ":":
            raise ValueError("Invalid saved JSON member")
        position += 1
        while text[position].isspace():
            position += 1
        start = position
        value, position = decoder.raw_decode(text, position)
        yield key, value, start, position


def candidate_spans(messages, max_chars):
    """Preserve original substrings; never classify serialized metadata as prose."""
    prose = copy.deepcopy(messages)
    calls = []
    for index, message in enumerate(messages):
        if message.get("role", "").lower() != "assistant":
            continue
        content, marker, suffix = str(message.get("content", "") or "").rpartition(
            SAVED_FIELDS
        )
        if not marker:
            continue
        try:
            fields = json.loads(suffix)
        except ValueError:
            continue  # Keep malformed text visible rather than discard it.
        if not isinstance(fields, dict):
            continue
        prose[index]["content"] = "" if content.strip() == "null" else content
        # ReAct dispatch fields duplicate the actual action tags, whose original
        # source spans already identify the calls, including folded call batches.
        tagged = list(
            re.finditer(
                r"<action>(.*?)</action>\s*<action_input>(.*?)</action_input>",
                content,
                re.DOTALL,
            )
        )
        duplicates = []
        for match in tagged:
            with contextlib.suppress(ValueError):
                duplicates.append((match[1].strip(), json.loads(match[2])))
        base = len(content) + len(marker)
        for key, value, start, end in _saved_json_members(suffix):
            entries = []
            if key == "function_call" and isinstance(value, dict):
                entries.append((value, start, end))
            elif key == "tool_calls" and isinstance(value, list):
                position = start + 1
                for _ in value:
                    while suffix[position].isspace() or suffix[position] == ",":
                        position += 1
                    item, following = json.JSONDecoder().raw_decode(suffix, position)
                    entries.append((item, position, following))
                    position = following
            for item, left, right in entries:
                if not isinstance(item, dict):
                    continue
                function = item.get("function", item)
                if not isinstance(function, dict) or not isinstance(
                    function.get("name"), str
                ):
                    continue
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    with contextlib.suppress(ValueError):
                        arguments = json.loads(arguments)
                pair = (function["name"], arguments)
                if pair in duplicates:
                    duplicates.remove(pair)
                    continue
                calls.append(
                    Span(
                        index,
                        base + left,
                        suffix[left:right],
                        "action",
                        function["name"],
                        call_id=item.get("id")
                        if isinstance(item.get("id"), str)
                        else None,
                    )
                )
    spans = sorted(
        [
            *_prose_spans(
                prose,
                max_chars,
                observations=observation_indices(messages),
                tasks=task_message_indices(messages),
            ),
            *calls,
        ],
        key=lambda s: (s.msg_idx, s.offset),
    )
    expanded = []
    for span in spans:
        ranges = (
            submission_claim_ranges(span.quote)
            if GraphExtractor.submission_span(span)
            else []
        )
        if ranges:
            expanded.extend(
                Span(
                    span.msg_idx,
                    span.offset + low,
                    span.quote[low:high],
                    "final",
                    "submit_answer",
                )
                for low, high in ranges
            )
        else:
            expanded.append(span)
    spans = expanded
    context = current_context()
    if context is None or messages is not context.view.messages:
        return spans
    retained = []
    for span in spans:
        if span.kind == "observation":
            retained.append(span)
            continue
        for r in context.view.mappings[span.msg_idx]["retained_ranges"]:
            start = max(span.offset, r["view_start"])
            end = min(span.offset + len(span.quote), r["view_end"])
            quote = span.quote[start - span.offset : end - span.offset]
            if start < end and quote.strip():
                intact = start == span.offset and end == span.offset + len(span.quote)
                retained.append(
                    replace(
                        span,
                        offset=start,
                        quote=quote,
                        kind=span.kind if intact or span.kind == "task" else "prose",
                        tool_name=span.tool_name if intact else None,
                    )
                )
    return retained


def window_state(
    messages: list[dict[str, Any]], start: int, end: int
) -> dict[str, Any]:
    from corral.epistemic_analysis.annotation_transcript import initial_instructions

    # Place static ontology and instructions BEFORE append-only `messages` so
    # vLLM/KnowLine prefix caching reuses Blocks 0..N across Pass A, Pass B,
    # and successive turns without invalidating the Merkle hash chain.
    state: dict[str, Any] = {
        "initial_instructions": initial_instructions(messages),
        "node_ontology": NODE_ONTOLOGY,
    }
    if view_instructions():
        state["annotation_view_instructions"] = view_instructions()
    state["messages"] = {
        f"m{i}": {"msg_idx": i, **messages[i]} for i in range(start, end)
    }
    state["window"] = {"start": start, "end": end}
    if view_instructions():
        context = current_context()
        if context is not None and messages is context.view.messages:
            signals = {
                f"m{i}": context.view.mappings[i]["repetition_signals"]
                for i in range(start, end)
                if context.view.mappings[i].get("repetition_signals")
            }
            if signals:
                state["repetition_signals"] = signals
    return state


def _compact_observation_text(text: str, msg_idx: int, max_chars: int = 400) -> str:
    """Return a bounded preview for observation nodes whose full text sits in `messages`."""
    if len(text) <= max_chars:
        return text
    tail = max_chars // 4
    head = max_chars - tail
    omitted = len(text) - max_chars
    return (
        f"{text[:head]} ... [{omitted:,} chars omitted; full observation in "
        f"messages.m{msg_idx}] ... {text[-tail:]}"
    )


@dataclass
class IncrementalGraphState:
    """Cached view-coordinate graph prefix for incremental multi-turn extraction."""

    message_hashes: tuple[str, ...]
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    next_node_id: int
    effective_cap: int


def _deterministic_edge_support(
    messages: list[dict[str, Any]],
    src: dict[str, Any],
    dst: dict[str, Any],
) -> tuple[int, list[dict[str, Any]]]:
    """Attach validated source support for an edge without a Pass B.2 LLM round-trip."""
    later = max(int(src["time"]), int(dst["time"]))
    earlier = min(int(src["time"]), int(dst["time"]))
    for idx in (later, earlier):
        if 0 <= idx < len(messages) and str(messages[idx].get("content", "") or ""):
            return idx, message_support(messages, idx)
    for node in (dst, src):
        if node.get("support"):
            return int(node["time"]), copy.deepcopy(node["support"])
    return later, []


class GraphExtractor:
    @staticmethod
    def submission_span(span):
        return span.tool_name == "submit_answer" or (
            span.kind == "action" and SUBMIT_ANSWER_ACTION.match(span.quote)
        )

    @classmethod
    def eligible_node_types(cls, span: Span) -> tuple[str, ...]:
        """Labels permitted by the ontology, before any model decision."""
        if span.kind in {"observation", "task"}:
            return ("E",)
        return tuple(
            node_type
            for node_type in NODE_TYPES
            if node_type != "E"
            and (node_type != "N" or span.kind == "action")
            and (node_type != "F" or span.kind == "final" or cls.submission_span(span))
        )

    def __init__(
        self,
        client,
        min_confidence: float = 0.6,
        max_span_chars: int = 1200,
        *,
        edge_screen=None,
        deterministic_structure: bool = False,
        causal_time_pruning: bool = False,
        deterministic_edge_support: bool = False,
        multichoice_retrieval: bool = False,
        compact_edge_state: bool = False,
        frontier_cap: int = 24,
        edge_multi_prob_threshold: float = 0.05,
        edge_multi_top_k: int = 6,
        prior_state: IncrementalGraphState | None = None,
    ):
        self.edge_screen = edge_screen
        self.client = client
        self.min_confidence = min_confidence
        self.max_span_chars = max_span_chars
        self.deterministic_structure = deterministic_structure
        self.causal_time_pruning = causal_time_pruning
        self.deterministic_edge_support = deterministic_edge_support
        self.multichoice_retrieval = multichoice_retrieval
        self.compact_edge_state = compact_edge_state
        self.frontier_cap = max(1, min(frontier_cap, MAX_CHOICES - 1))
        self.edge_multi_prob_threshold = edge_multi_prob_threshold
        self.edge_multi_top_k = max(1, edge_multi_top_k)
        self.prior_state = prior_state
        self.extracted_state: IncrementalGraphState | None = None
        self.incremental_reused: bool = False
        self._incremental_hit: bool = False
        self._new_node_ids: set[str] = set()
        self._reused_edges: list[dict[str, Any]] = []
        self._next_node_id: int = 1
        self._view_hashes: tuple[str, ...] = ()
        self._view_nodes: list[dict[str, Any]] = []
        self._effective_cap: int = 0

    def backend(self, *, stop_at_submission=True) -> AnnotationBackend:
        backend = AnnotationBackend(
            extract_nodes=self.extract_nodes,
            extract_edges=self.extract_edges,
            provenance={
                "annotator": "graph",
                "candidate_extractor": GRAPH_SEMANTICS_VERSION,
                "edge_coverage": "source-aware-eligible-pairs-in-windows-v2",
                "stop_at_submission": stop_at_submission,
                "node_postprocessing": "neutral_precedence_action_fallback_v1",
                "node_decisions": "independent_choices_v1",
                "node_eligibility": "pre_question_type_constraints_v1",
                "judgment_consolidation": "same_assessment_complete_link_v1",
                "final_claim_scope_sha1": sha1_hex(
                    json.dumps(graph_final_claim_question("final"), sort_keys=True)
                ),
                "duplicate_prompt_sha1": sha1_hex(
                    json.dumps(
                        {
                            t: graph_duplicate_question("first", "second", t)
                            for t in NODE_TYPES
                        },
                        sort_keys=True,
                    )
                ),
                "min_confidence": self.min_confidence,
                "max_span_chars": self.max_span_chars,
                "endpoint": getattr(self.client, "endpoint", None),
                "batch_size": getattr(self.client, "batch_size", 32),
                "timeout_s": getattr(self.client, "timeout_s", 120),
                "max_retries": getattr(self.client, "max_retries", 5),
                "decision_prompt_sha1": sha1_hex(
                    PASS_A_SYSTEM + NODE_ONTOLOGY + NODE_RULES + EDGE_ONTOLOGY
                ),
                "ontology_sha1": sha1_hex(PASS_A_INSTRUCTIONS + PASS_B_INSTRUCTIONS),
            },
        )
        # Client metadata identifies the wire protocol independently of the
        # shared extraction algorithm. Workflow options belong to this call.
        if self.edge_screen is not None:
            backend.provenance["edge_screen"] = self.edge_screen.provenance
        backend.provenance.update(getattr(self.client, "provenance", {}))
        return backend

    async def extract_nodes(
        self,
        messages: list[dict[str, Any]],
        model: str,
        window: int,
        overlap: int,
        max_nodes_per_window: int,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        if self.client is None:
            raise AnnotationError("Annotation client is required for annotation")
        context = current_context()
        current_cap = context.view.effective_cap if context is not None else 0
        view_hashes = tuple(content_hash(m) for m in messages)
        prior = self.prior_state
        prev_len = len(prior.message_hashes) if prior is not None else 0
        incremental_hit = bool(
            prior is not None
            and prev_len > 0
            and prev_len <= len(messages)
            and prior.effective_cap == current_cap
            and view_hashes[:prev_len] == prior.message_hashes
        )
        all_spans = candidate_spans(messages, self.max_span_chars)
        spans = (
            [s for s in all_spans if s.msg_idx >= prev_len]
            if incremental_hit
            else all_spans
        )
        prior_nodes = copy.deepcopy(prior.nodes) if incremental_hit and prior else []
        nodes: list[dict[str, Any]] = list(prior_nodes)
        new_nodes: list[dict[str, Any]] = []
        warnings: list[str] = []
        seen: set[str] = set()
        next_id = prior.next_node_id if incremental_hit and prior else 1
        self._incremental_hit = incremental_hit
        self.incremental_reused = incremental_hit
        self._reused_edges = (
            copy.deepcopy(prior.edges) if incremental_hit and prior else []
        )
        self._view_hashes = view_hashes
        self._effective_cap = current_cap

        def review(message):
            warnings.append(message)
            context = current_context()
            if context is not None:
                context.review_issues.append(message)

        def node_state(start, end, current):
            state = window_state(messages, start, end)
            state["annotation_rules"] = PASS_A_SYSTEM
            state["candidates"] = {
                s.key: {"msg_idx": s.msg_idx, "kind": s.kind, "quote": s.quote}
                for s in current
            }
            return state

        def node_questions(current):
            for span in current:
                if self.deterministic_structure and span.kind == "observation":
                    continue  # Tool observations are always E deterministically.
                submission = self.submission_span(span)
                eligible = tuple(
                    kind
                    for kind in self.eligible_node_types(span)
                    if not (
                        self.deterministic_structure
                        and submission
                        and kind in {"F", "N"}
                    )
                )
                if not eligible:
                    continue
                if self.multichoice_retrieval and not submission and len(eligible) >= 2:
                    yield (
                        f"{span.key}_coarse",
                        graph_span_coarse_question(
                            span.key,
                            eligible,
                            is_action=(span.kind == "action"),
                        ),
                    )
                    continue
                for kind in eligible:
                    yield f"{span.key}_{kind}", graph_node_question(span.key, kind)

        windows = []
        for start, end in iter_windows(len(messages), window, overlap):
            current = [
                s for s in spans if start <= s.msg_idx < end and s.key not in seen
            ]
            if not current:
                continue
            seen.update(s.key for s in current)
            windows.append((start, end, current))
            preflight = getattr(self.client, "preflight_large_window", None)
            if preflight is not None:
                chars = sum(len(m["content"]) for m in messages[start:end]) + sum(
                    len(s.quote) for s in current
                )
                if chars >= self.client.provider.config.context_tokens:
                    await preflight(
                        model,
                        node_state(start, end, current),
                        dict(islice(node_questions(current), self.client.batch_size)),
                    )

        for start, end, current in windows:
            state = node_state(start, end, current)
            questions = dict(node_questions(current))
            answers = (
                await self.client.evaluate(model, state, questions) if questions else {}
            )
            if self.multichoice_retrieval:
                multi_questions = {}
                for span in current:
                    coarse = answers.get(f"{span.key}_coarse")
                    if coarse is None:
                        continue
                    needs_followup = coarse["choice"] == "multi"
                    if not needs_followup and span.kind != "action":
                        probs = coarse.get("probabilities") or {}
                        if probs and "none" in probs:
                            p_none = float(probs.get("none", 0.0))
                            strong_types = sum(
                                1
                                for kind in self.eligible_node_types(span)
                                if (p_k := float(probs.get(kind, 0.0)))
                                >= self.edge_multi_prob_threshold
                                and (
                                    p_k / (p_k + p_none) if (p_k + p_none) > 0 else 0.0
                                )
                                >= self.min_confidence
                            )
                            needs_followup = strong_types >= 2
                    if needs_followup:
                        for kind in self.eligible_node_types(span):
                            multi_questions[f"{span.key}_{kind}"] = graph_node_question(
                                span.key, kind
                            )
                if multi_questions:
                    answers.update(
                        await self.client.evaluate(model, state, multi_questions)
                    )
            extracted = []
            for span in current:
                selected = {}
                submission = self.submission_span(span)
                if self.deterministic_structure and span.kind == "observation":
                    selected["E"] = {
                        "type": "choice",
                        "choice": "present",
                        "confidence": 1.0,
                        "deterministic": True,
                    }
                if self.deterministic_structure and submission:
                    selected["F"] = {
                        "type": "choice",
                        "choice": "present",
                        "confidence": 1.0,
                        "deterministic": True,
                    }
                coarse = answers.get(f"{span.key}_coarse")
                has_binary_followup = any(
                    f"{span.key}_{kind}" in answers
                    for kind in self.eligible_node_types(span)
                )
                if (
                    coarse is not None
                    and coarse["choice"] != "multi"
                    and not has_binary_followup
                ):
                    choice = coarse["choice"]
                    if choice == "none":
                        pass
                    elif choice in self.eligible_node_types(span):
                        if coarse["confidence"] >= self.min_confidence:
                            selected[choice] = coarse
                        elif span.kind == "action" and choice == "T":
                            selected["N"] = {
                                **coarse,
                                "choice": "N",
                                "postprocessing": "neutral_fallback",
                            }
                        else:
                            warnings.append(
                                f"Low node confidence; omitted {span.key} ({choice})."
                            )
                    elif span.kind == "action":
                        selected["N"] = coarse
                neutral_over_test = (
                    span.kind == "action"
                    and not submission
                    and all(
                        answers.get(f"{span.key}_{kind}", {}).get("choice") == "present"
                        for kind in ("T", "N")
                    )
                )
                for node_type in NODE_TYPES:
                    if node_type in selected:
                        continue
                    answer = answers.get(f"{span.key}_{node_type}")
                    if answer is None:
                        continue
                    if answer["choice"] != "present":
                        continue
                    if node_type == "T" and neutral_over_test:
                        continue
                    if (
                        node_type == "N"
                        and submission
                        and answers.get(f"{span.key}_F", {}).get("choice") == "present"
                        and answers[f"{span.key}_F"]["confidence"]
                        >= self.min_confidence
                    ):
                        continue  # F satisfies submission coverage; N is only a fallback.
                    if answer["confidence"] < self.min_confidence and not (
                        neutral_over_test and node_type == "N"
                    ):
                        warnings.append(
                            f"Low node confidence; omitted {span.key} ({node_type})."
                        )
                        continue
                    if node_type not in self.eligible_node_types(span):
                        review(
                            f"Rejected {span.key} ({node_type}): violates node type constraints."
                        )
                        continue
                    selected[node_type] = answer
                neutral_fallback = (
                    span.kind == "action"
                    and not selected
                    and (f"{span.key}_N" in answers or coarse is not None)
                )
                if neutral_fallback:
                    selected["N"] = answers.get(f"{span.key}_N", coarse)
                if selected.keys() - {"N"} and not neutral_over_test:
                    selected.pop("N", None)
                if span.kind == "observation" and "E" not in selected:
                    review(
                        f"Observation {span.key} was not classified E; restored by ontology validation."
                    )
                for node_type, answer in selected.items():
                    node = {
                        "node_id": f"N{next_id}",
                        "type": node_type,
                        "time": span.msg_idx,
                        "text": normalize_whitespace(span.quote),
                        "support": message_support(messages, span.msg_idx)
                        if span.kind == "observation"
                        else span.support,
                        "jev": answer,
                        "candidate_kind": span.kind,
                    }
                    if span.call_id:
                        node["tool_call_id"] = span.call_id
                    if node_type == "E":
                        node["evidence_origin"] = (
                            "task_given" if span.kind == "task" else "tool_observation"
                        )
                        if answer.get("deterministic"):
                            node["postprocessing"] = "deterministic_observation"
                    elif node_type == "F" and answer.get("deterministic"):
                        node["postprocessing"] = "deterministic_submission"
                    if node_type == "N" and neutral_over_test:
                        node["postprocessing"] = "neutral_over_test"
                    elif node_type == "N" and neutral_fallback:
                        node["postprocessing"] = "neutral_fallback"
                    next_id += 1
                    coerced, qc = coerce_node(node, messages)
                    warnings.extend(qc)
                    if coerced is not None:
                        extracted.append(coerced)
            extracted, qc = await self._merge_duplicates(model, state, extracted)
            warnings.extend(qc)
            finals = [n for n in extracted if n["type"] == "F"]
            if finals:
                scopes = await self.client.evaluate(
                    model,
                    {
                        **state,
                        "nodes": {n["node_id"]: copy.deepcopy(n) for n in finals},
                    },
                    {
                        f"claim_{n['node_id']}": graph_final_claim_question(
                            n["node_id"]
                        )
                        for n in finals
                    },
                )
                for node in finals:
                    answer = scopes[f"claim_{node['node_id']}"]
                    node["claim_scope"] = (
                        answer["choice"]
                        if answer["confidence"] >= self.min_confidence
                        else "unknown"
                    )
                    node["claim_scope_decision"] = answer
            if len(extracted) > max_nodes_per_window:
                review(
                    f"PassA[{start}-{end}] Node cap reached; omitted {len(extracted) - max_nodes_per_window} nodes."
                )
            kept_extracted = extracted[:max_nodes_per_window]
            nodes.extend(kept_extracted)
            new_nodes.extend(kept_extracted)
        for idx in {
            s.msg_idx for s in all_spans if s.kind == "final" or self.submission_span(s)
        }:
            if not any(n["time"] == idx and n["type"] == "F" for n in nodes):
                review(f"Final-answer message {idx} has no F node.")
        nodes.sort(key=lambda n: n["time"])
        self._new_node_ids = {n["node_id"] for n in new_nodes}
        self._next_node_id = next_id
        self._view_nodes = copy.deepcopy(nodes)
        return nodes, warnings

    async def _merge_duplicates(self, model, state, nodes):
        """Consolidate assessments and merge repeated instances before edge extraction."""
        originals = {n["node_id"]: copy.deepcopy(n) for n in nodes if n["type"] == "J"}
        questions, pairs = {}, {}
        for i, first in enumerate(nodes):
            for second in nodes[i + 1 :]:
                if (first["time"], first["type"]) != (second["time"], second["type"]):
                    continue
                key = f"same_{first['node_id']}_{second['node_id']}"
                pairs[key] = (first, second)
                questions[key] = graph_duplicate_question(
                    first["node_id"], second["node_id"], first["type"]
                )
        state = {**state, "nodes": {n["node_id"]: copy.deepcopy(n) for n in nodes}}
        answers = (
            await self.client.evaluate(model, state, questions) if questions else {}
        )
        representatives = {n["node_id"]: n for n in nodes}
        warnings = []
        for key, (first, second) in pairs.items():
            answer = answers[key]
            if answer["choice"] != "same":
                continue
            if answer["confidence"] < self.min_confidence:
                warnings.append(f"Uncertain duplicate {key}; retained both instances.")
                continue
            kept, removed = (
                representatives[first["node_id"]],
                representatives[second["node_id"]],
            )
            if kept is removed:
                continue
            if kept["type"] == "J":
                left = {key for key, value in representatives.items() if value is kept}
                right = {
                    key for key, value in representatives.items() if value is removed
                }
                # A transitive chain of "same" votes must not override a distinct
                # or uncertain assessment pair elsewhere in the proposed group.
                crossing = [
                    answers[name]
                    for name, (a, b) in pairs.items()
                    if (a["node_id"] in left and b["node_id"] in right)
                    or (a["node_id"] in right and b["node_id"] in left)
                ]
                if any(
                    a["choice"] != "same" or a["confidence"] < self.min_confidence
                    for a in crossing
                ):
                    warnings.append(
                        f"Judgment group {key} has conflicting or uncertain pairs; retained separate assessments."
                    )
                    continue
            planned_and_executed = kept["type"] == "T" and (
                (kept.get("candidate_kind") == "action")
                != (removed.get("candidate_kind") == "action")
            )
            if planned_and_executed and removed.get("candidate_kind") == "action":
                kept, removed = removed, kept
            if not planned_and_executed:
                kept["support"].extend(
                    s for s in removed["support"] if s not in kept["support"]
                )
            kept.setdefault("merged_nodes", []).append(removed["node_id"])
            for identity, representative in representatives.items():
                if representative is removed:
                    representatives[identity] = kept
        for node in nodes:
            if node["type"] != "J" or representatives[node["node_id"]] is not node:
                continue
            members = [key for key in originals if representatives[key] is node]
            if len(members) < 2:
                continue
            node["support"].sort(key=lambda s: (s["msg_idx"], s.get("start", 0)))
            node["text"] = normalize_whitespace(
                " ".join(s["quote"] for s in node["support"])
            )
            node["merged_nodes"] = [key for key in members if key != node["node_id"]]
            node["judgment_consolidation"] = {
                "method": "model_same_assessment_v1",
                "original_nodes": [originals[key] for key in members],
                "decisions": [
                    {"nodes": [a["node_id"], b["node_id"]], "answer": answers[name]}
                    for name, (a, b) in pairs.items()
                    if a["node_id"] in members and b["node_id"] in members
                ],
            }
            # The representative fragment's type score is not a score for the
            # whole assessment. Preserve individual scores in the audit above.
            node.pop("jev", None)
        return [n for n in nodes if representatives[n["node_id"]] is n], warnings

    def _active_frontier(
        self,
        current: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        new_node_ids: set[str],
    ) -> dict[str, list[dict[str, Any]]]:
        """Select active frontier nodes per type for O(1) multi-choice edge retrieval."""
        superseded_h = {e["src"] for e in edges if e.get("relation") == "updates_to"}
        linked_e = {e["src"] for e in edges if e.get("relation") == "informs"}
        by_type: dict[str, list[dict[str, Any]]] = {}
        for node in current:
            by_type.setdefault(node["type"], []).append(node)
        frontier: dict[str, list[dict[str, Any]]] = {}
        cap = self.frontier_cap
        for kind, items in by_type.items():
            if kind == "H":
                active = [
                    n
                    for n in items
                    if n["node_id"] not in superseded_h or n["node_id"] in new_node_ids
                ]
                frontier[kind] = active[-cap:]
            elif kind == "E":
                unlinked = [n for n in items if n["node_id"] not in linked_e]
                recent = items[-cap:]
                merged: dict[str, dict[str, Any]] = {
                    n["node_id"]: n for n in (*unlinked, *recent)
                }
                frontier[kind] = list(merged.values())[-cap:]
            else:
                frontier[kind] = items[-cap:]
        return frontier

    def _select_multichoice_targets(
        self, answer: dict[str, Any], candidate_ids: list[str]
    ) -> list[str]:
        """Extract target node IDs using Luce/IIA pairwise odds vs. ``none``.

        In a multi-choice softmax, P(c_i) / (P(c_i) + P(none)) equals the exact
        marginal binary sigmoid sigma((z_i - z_none) / tau), cancelling the
        candidate-set denominator so multi-parent synthesis (e.g. 4 observations
        informing one judgment) does not suffer softmax sum-to-1 dilution or
        K-cardinality drift.
        """
        chosen: list[str] = []
        probs = answer.get("probabilities") or {}
        if probs:
            p_none = float(probs.get("none", 0.0))
            ranked = sorted(
                ((cid, float(probs.get(cid, 0.0))) for cid in candidate_ids),
                key=lambda item: item[1],
                reverse=True,
            )
            for cid, p_c in ranked:
                if len(chosen) >= self.edge_multi_top_k:
                    break
                if p_c < self.edge_multi_prob_threshold:
                    break
                denom = p_c + p_none
                p_vs_none = (p_c / denom) if denom > 0 else 0.0
                if p_vs_none >= self.min_confidence:
                    chosen.append(cid)
            return chosen
        if (
            answer["choice"] != "none"
            and answer["choice"] in candidate_ids
            and answer["confidence"] >= self.min_confidence
        ):
            chosen.append(answer["choice"])
        return chosen

    def _build_multichoice_edge_questions(
        self,
        current: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        new_node_ids: set[str],
        seen: set[tuple[str, str]],
        matched_observes_t: set[str],
        matched_observes_e: set[str],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[str, str, str, list[str]]]]:
        """Build inverted O(1) target-retrieval questions per new node and relation."""
        frontier = self._active_frontier(current, edges, new_node_ids)
        index_by_id = {n["node_id"]: i for i, n in enumerate(current)}
        questions: dict[str, dict[str, Any]] = {}
        meta: dict[str, tuple[str, str, str, list[str]]] = {}

        def add_query(
            anchor: dict[str, Any],
            direction: str,
            relation: str,
            pool: list[dict[str, Any]],
            *,
            strict_earlier_target: bool = False,
        ) -> None:
            anchor_id = anchor["node_id"]
            anchor_idx = index_by_id[anchor_id]
            candidate_ids: list[str] = []
            for cand in pool:
                cid = cand["node_id"]
                if cid == anchor_id:
                    continue
                if direction == "incoming":
                    src, dst = cand, anchor
                    if (
                        src["type"] == dst["type"]
                        and cid in new_node_ids
                        and index_by_id[cid] > anchor_idx
                    ):
                        continue
                else:
                    src, dst = anchor, cand
                    if strict_earlier_target and cand["time"] >= anchor["time"]:
                        continue
                pair = (src["node_id"], dst["node_id"])
                if pair in seen:
                    continue
                if (
                    relation == "observes"
                    and self.deterministic_structure
                    and (
                        src["node_id"] in matched_observes_t
                        or dst["node_id"] in matched_observes_e
                    )
                ):
                    continue
                if not relation_allowed(
                    relation,
                    src,
                    dst,
                    causal_time_pruning=self.causal_time_pruning,
                ):
                    continue
                candidate_ids.append(cid)
            if not candidate_ids:
                return
            candidate_ids = candidate_ids[-(MAX_CHOICES - 1) :]
            qkey = f"mc_{direction}_{relation}_{anchor_id}"
            questions[qkey] = graph_edge_target_question(
                anchor_id, relation, direction, candidate_ids
            )
            meta[qkey] = (anchor_id, direction, relation, candidate_ids)

        active_h = frontier.get("H", [])
        active_e = frontier.get("E", [])
        active_j = frontier.get("J", [])
        active_t = frontier.get("T", [])
        active_ej = [*active_e, *active_j]
        active_hj = [*active_h, *active_j]

        for node in current:
            if node["node_id"] not in new_node_ids:
                continue
            ntype = node["type"]
            if ntype == "H":
                prior_h = [h for h in active_h if h["time"] <= node["time"]]
                prior_ej = [v for v in active_ej if v["time"] <= node["time"]]
                add_query(node, "incoming", "updates_to", prior_h)
                add_query(node, "incoming", "competes_with", prior_h)
                add_query(node, "incoming", "informs", prior_ej)
                add_query(node, "incoming", "contradicts", prior_ej)
            elif ntype == "T":
                add_query(node, "incoming", "tests", active_hj)
                add_query(node, "incoming", "informs", active_e)
                if node["node_id"] not in matched_observes_t:
                    unmatched_e = [
                        e for e in active_e if e["node_id"] not in matched_observes_e
                    ]
                    add_query(node, "outgoing", "observes", unmatched_e)
            elif ntype == "E":
                add_query(
                    node,
                    "outgoing",
                    "contradicts",
                    active_h,
                    strict_earlier_target=True,
                )
                add_query(
                    node,
                    "outgoing",
                    "informs",
                    active_h,
                    strict_earlier_target=True,
                )
                if node["node_id"] not in matched_observes_e:
                    unmatched_t = [
                        t for t in active_t if t["node_id"] not in matched_observes_t
                    ]
                    add_query(node, "incoming", "observes", unmatched_t)
            elif ntype == "J":
                add_query(node, "incoming", "informs", active_ej)
                add_query(
                    node,
                    "outgoing",
                    "contradicts",
                    active_h,
                    strict_earlier_target=True,
                )
                add_query(
                    node,
                    "outgoing",
                    "informs",
                    active_h,
                    strict_earlier_target=True,
                )
            elif ntype == "C":
                add_query(node, "incoming", "informs", active_ej)
            elif ntype == "F":
                add_query(node, "incoming", "submitted_as", active_h)
                add_query(node, "incoming", "informs", active_ej)
        return questions, meta

    async def extract_edges(
        self,
        messages: list[dict[str, Any]],
        nodes: list[dict[str, Any]],
        model: str,
        window: int,
        overlap: int,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        if self.client is None:
            raise AnnotationError("Annotation client is required for annotation")
        all_node_ids = {n["node_id"] for n in nodes}
        nodes_by_id = {n["node_id"]: n for n in nodes}
        incremental_hit = self._incremental_hit
        new_node_ids = self._new_node_ids if incremental_hit else all_node_ids
        edges: list[dict[str, Any]] = (
            [
                copy.deepcopy(e)
                for e in self._reused_edges
                if e.get("src") in all_node_ids and e.get("dst") in all_node_ids
            ]
            if incremental_hit
            else []
        )
        warnings = []
        seen = {(e["src"], e["dst"]) for e in edges}
        global_observes_t = {e["src"] for e in edges if e.get("relation") == "observes"}
        global_observes_e = {e["dst"] for e in edges if e.get("relation") == "observes"}
        for start, end in iter_windows(len(messages), window, overlap):
            current = [n for n in nodes if start <= n["time"] < end]
            if incremental_hit and not any(
                n["node_id"] in new_node_ids for n in current
            ):
                continue
            state = window_state(messages, start, end)
            state["edge_ontology"] = EDGE_ONTOLOGY
            valid_node_ids = {n["node_id"] for n in current}
            node_fields = (
                (
                    "type",
                    "time",
                    "text",
                    "evidence_origin",
                    "evidence_source_id",
                    "shared_support_id",
                    "epistemic_role",
                    "claim_scope",
                )
                if self.compact_edge_state
                else (
                    "type",
                    "time",
                    "text",
                    "support",
                    "evidence_origin",
                    "evidence_source_id",
                    "shared_support_id",
                    "epistemic_role",
                    "claim_scope",
                )
            )
            serialized_nodes: dict[str, dict[str, Any]] = {}
            for n in current:
                # Neutral action nodes (`N`) participate in zero ontology edge types.
                if self.compact_edge_state and n.get("type") == "N":
                    continue
                entry = {k: n[k] for k in node_fields if k in n}
                if (
                    self.compact_edge_state
                    and n.get("type") == "E"
                    and isinstance(entry.get("text"), str)
                    and start <= int(n.get("time", -1)) < end
                ):
                    entry["text"] = _compact_observation_text(
                        entry["text"], int(n["time"])
                    )
                serialized_nodes[n["node_id"]] = entry
            state["nodes"] = serialized_nodes
            questions = {}
            pairs = {}
            matched_observes_t: set[str] = set(global_observes_t)
            matched_observes_e: set[str] = set(global_observes_e)
            if self.deterministic_structure:
                tests_by_call = {
                    n["tool_call_id"]: n
                    for n in current
                    if n["type"] == "T" and n.get("tool_call_id")
                }
                for dst in current:
                    call_id = dst.get("tool_call_id")
                    if (
                        dst["type"] != "E"
                        or not call_id
                        or call_id not in tests_by_call
                    ):
                        continue
                    src = tests_by_call[call_id]
                    pair = (src["node_id"], dst["node_id"])
                    if pair in seen:
                        continue
                    seen.add(pair)
                    matched_observes_t.add(src["node_id"])
                    matched_observes_e.add(dst["node_id"])
                    global_observes_t.add(src["node_id"])
                    global_observes_e.add(dst["node_id"])
                    edge = {
                        "src": src["node_id"],
                        "dst": dst["node_id"],
                        "relation": "observes",
                        "time": dst["time"],
                        "support": message_support(messages, dst["time"]),
                        "postprocessing": "deterministic_tool_call_id",
                    }
                    coerced, qc = coerce_edge(edge, messages, valid_node_ids)
                    warnings.extend(qc)
                    if coerced is not None:
                        edges.append(coerced)
            if self.multichoice_retrieval:
                mc_questions, mc_meta = self._build_multichoice_edge_questions(
                    current,
                    edges,
                    new_node_ids,
                    seen,
                    matched_observes_t,
                    matched_observes_e,
                )
                mc_answers = (
                    await self.client.evaluate(model, state, mc_questions)
                    if mc_questions
                    else {}
                )
                selected: dict[str, dict[str, Any]] = {}
                for qkey, answer in mc_answers.items():
                    anchor_id, direction, relation, candidate_ids = mc_meta[qkey]
                    for cid in self._select_multichoice_targets(answer, candidate_ids):
                        src_id, dst_id = (
                            (cid, anchor_id)
                            if direction == "incoming"
                            else (anchor_id, cid)
                        )
                        pair = (src_id, dst_id)
                        if pair in seen:
                            continue
                        seen.add(pair)
                        edge_key = f"edge_{src_id}_{dst_id}"
                        pairs[edge_key] = pair
                        selected[edge_key] = {**answer, "choice": relation}
            else:
                for i, src in enumerate(current):
                    for j, dst in enumerate(current):
                        pair = (src["node_id"], dst["node_id"])
                        if i == j or pair in seen:
                            continue
                        if (
                            incremental_hit
                            and src["node_id"] not in new_node_ids
                            and dst["node_id"] not in new_node_ids
                        ):
                            continue
                        relations = []
                        for rel in EDGE_RELATIONS:
                            if (
                                rel == "observes"
                                and self.deterministic_structure
                                and (
                                    src["node_id"] in matched_observes_t
                                    or dst["node_id"] in matched_observes_e
                                )
                            ):
                                continue
                            if not relation_allowed(
                                rel,
                                src,
                                dst,
                                causal_time_pruning=self.causal_time_pruning,
                            ):
                                continue
                            # Use the canonical directions described in Pass B.
                            if rel == "tests" and src["type"] == "T":
                                continue
                            if src["type"] == dst["type"] and i > j:
                                continue
                            relations.append(rel)
                        if not relations:
                            continue
                        seen.add(pair)
                        key = f"edge_{src['node_id']}_{dst['node_id']}"
                        pairs[key] = pair
                        questions[key] = graph_edge_question(
                            pair[0], pair[1], relations
                        )
                if not questions:
                    answers = {}
                elif self.edge_screen is None:
                    answers = await self.client.evaluate(model, state, questions)
                else:
                    answers, diagnostics = await self.edge_screen.evaluate(
                        self.client, model, state, questions, pairs
                    )
                    if any(
                        "usage" in batch
                        for window in diagnostics
                        for batch in window["batches"]
                    ):
                        record_model(self.edge_screen.provenance["model"])
                    context = current_context()
                    if context is not None:
                        context.diagnostics.extend(diagnostics)
                selected = {
                    key: answer
                    for key, answer in answers.items()
                    if answer["choice"] != "unrelated"
                    and answer["confidence"] >= self.min_confidence
                }
            if self.deterministic_edge_support:
                for key, answer in selected.items():
                    src_id, dst_id = pairs[key]
                    edge_time, edge_support = _deterministic_edge_support(
                        messages, nodes_by_id[src_id], nodes_by_id[dst_id]
                    )
                    edge = {
                        "src": src_id,
                        "dst": dst_id,
                        "relation": answer["choice"],
                        "time": edge_time,
                        "support": edge_support,
                        "jev": {"relation": answer},
                        "postprocessing": "deterministic_edge_support",
                    }
                    coerced, qc = coerce_edge(edge, messages, valid_node_ids)
                    warnings.extend(qc)
                    if coerced is not None:
                        edges.append(coerced)
            else:
                # A second decision selects actual evidence for the chosen relation.
                # Question IDs are not model input, so instructions name both nodes.
                support_questions = {}
                for key, answer in selected.items():
                    src_id, dst_id = pairs[key]
                    support_questions[key] = graph_edge_support_question(
                        src_id,
                        dst_id,
                        answer["choice"],
                        [
                            m
                            for m, message in state["messages"].items()
                            if message.get("content")
                        ],
                    )
                supports = (
                    await self.client.evaluate(model, state, support_questions)
                    if support_questions
                    else {}
                )
                for key, answer in supports.items():
                    if (
                        answer["choice"] == "none"
                        or answer["confidence"] < self.min_confidence
                    ):
                        warnings.append(
                            f"Omitted {key}: no confident supporting message."
                        )
                        continue
                    message = state["messages"][answer["choice"]]
                    src_id, dst_id = pairs[key]
                    edge = {
                        "src": src_id,
                        "dst": dst_id,
                        "relation": selected[key]["choice"],
                        "time": message["msg_idx"],
                        "support": message_support(messages, message["msg_idx"]),
                        "jev": {"relation": selected[key], "support": answer},
                    }
                    coerced, qc = coerce_edge(edge, messages, valid_node_ids)
                    warnings.extend(qc)
                    if coerced is not None:
                        edges.append(coerced)
        max_node_num = max(
            (
                int(n["node_id"][1:])
                for n in nodes
                if n.get("node_id", "").startswith("N") and n["node_id"][1:].isdigit()
            ),
            default=0,
        )
        self.extracted_state = IncrementalGraphState(
            message_hashes=self._view_hashes,
            nodes=self._view_nodes,
            edges=copy.deepcopy(edges),
            next_node_id=max(self._next_node_id, max_node_num + 1),
            effective_cap=self._effective_cap,
        )
        # Record candidate-pair coverage. Local windows never imply that distant
        # nodes are unrelated, and their omissions remain reviewable.
        coverage = edge_pair_coverage(nodes, window, overlap)
        context = current_context()
        if context is not None:
            context.diagnostics.append(coverage)
        if coverage["unexamined_node_pairs"]:
            issue = f"{coverage['unexamined_node_pairs']} eligible node pairs cross graph windows and were not examined."
            warnings.append(issue)
            if context is not None:
                context.review_issues.append(issue)
        return edges, warnings
