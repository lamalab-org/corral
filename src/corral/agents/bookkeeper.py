"""Standalone zero-LLM Bayesian epistemic bookkeeper harness for Corral agents."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal

from corral.agents.tool_calling import ToolCallingAgent
from corral.epistemic_analysis.bookkeeping import (
    BOOKKEEPER_EVIDENCE_TOOL,
    BOOKKEEPER_REGISTER_TOOL,
    BOOKKEEPER_STATUS_TOOL,
    BOOKKEEPER_TOOL_NAMES,
    ActionClassification,
    BayesianBookkeeperAnnotator,
    LikelihoodAdapter,
    replay_trajectory_to_ledger,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from corral.agents.session import AgentSession
    from corral.core.action import Action

BOOKKEEPER_SYSTEM_PROMPT = """You are a disciplined scientific agent operating inside a Bayesian Epistemic Bookkeeper harness.

You have access to the task environment's experimental tools PLUS three zero-cost local bookkeeping tools:
1. `epistemic_register_hypotheses`: Declare your explicit competing hypotheses (categorical) or independent candidate claims (bernoulli) before running experiments, establishing your prior entropy H_0 (bits).
2. `epistemic_record_evidence`: After each genuine empirical observation, record additive log-Bayes-factor updates (`log_likelihood_updates`, e.g. +2.0 for strong support, -3.0 for strong contradiction) grounded strictly in the observed tool result. Lookups, setup scripts, format checks, and tool errors add zero evidence (Delta_ell = 0) and cannot trigger belief updates.
3. `epistemic_status`: Inspect your current posterior distribution P(H_i | O), Shannon entropy H_t, cumulative Information Gain IG_t (bits), and Bayes factors.

Workflow rules:
- Register candidate hypotheses early and design experiments that maximize expected Information Gain (discriminating between top alternatives).
- Update the ledger after every empirical observation; never invent measurements or update posteriors without new empirical data.
- Before calling `submit_answer`, check that empirical tests have been run, no contradiction remains unresolved, and your submitted answer is supported by your posterior ledger.
"""


def bookkeeper_tool_schemas() -> list[dict[str, Any]]:
    """Return OpenAI-format schemas for the three local Bayesian bookkeeping tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": BOOKKEEPER_REGISTER_TOOL,
                "description": (
                    "Register explicit candidate hypotheses in the Bayesian epistemic ledger "
                    "and establish the prior distribution and prior entropy H_0 (bits)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "hypotheses": {
                            "type": "array",
                            "description": (
                                "List of hypothesis IDs (strings) or objects with `id` and `label`."
                            ),
                            "items": {
                                "anyOf": [
                                    {"type": "string"},
                                    {
                                        "type": "object",
                                        "properties": {
                                            "id": {"type": "string"},
                                            "label": {"type": "string"},
                                        },
                                        "required": ["id"],
                                    },
                                ]
                            },
                            "minItems": 1,
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["categorical", "bernoulli"],
                            "description": (
                                "'categorical' for mutually exclusive candidates (softmax), "
                                "'bernoulli' for independent multi-label candidates (log-odds)."
                            ),
                        },
                        "priors": {
                            "type": "object",
                            "description": (
                                "Optional mapping from hypothesis id to prior probability in (0, 1)."
                            ),
                            "additionalProperties": {"type": "number"},
                        },
                    },
                    "required": ["hypotheses"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": BOOKKEEPER_EVIDENCE_TOOL,
                "description": (
                    "Record a Bayesian log-Bayes-factor update (ell_i <- ell_i + Delta_ell_i) "
                    "grounded in a newly collected empirical tool observation. Enforces "
                    "Zero-Evidence Invariance: rejected if no new empirical observation occurred."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "observation_summary": {
                            "type": "string",
                            "description": "Concise summary of the observed experimental result.",
                        },
                        "log_likelihood_updates": {
                            "type": "object",
                            "description": (
                                "Mapping from registered hypothesis id to additive log-likelihood "
                                "ratio Delta_ell_i (natural log; e.g. +2.3 ~ 10x BF support, "
                                "-2.3 ~ 10x BF against, 0.0 = uninformative)."
                            ),
                            "additionalProperties": {"type": "number"},
                        },
                        "source_tool": {
                            "type": "string",
                            "description": "Optional name of the empirical tool that produced this observation.",
                        },
                    },
                    "required": ["observation_summary", "log_likelihood_updates"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": BOOKKEEPER_STATUS_TOOL,
                "description": (
                    "Inspect current Bayesian posteriors P(H_i | O), Shannon entropy H_t, "
                    "cumulative Information Gain IG_t (bits), and empirical test counts."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
        },
    ]


class BookkeeperAgent(ToolCallingAgent):
    """Zero-LLM Bayesian Epistemic Bookkeeper harness.

    Combines:
    1. Three deterministic local bookkeeping tools (`epistemic_register_hypotheses`,
       `epistemic_record_evidence`, `epistemic_status`) whose state is replayed
       purely from persisted session messages (zero shared mutable state across
       concurrent trials).
    2. Deterministic zero-GPU mid-turn and pre-submission epistemic gating via
       ``BayesianBookkeeperAnnotator`` (default ``epistemic_backend='bookkeeper'``),
       or optionally paired with KnowLine/graph auditing (``epistemic_backend='graph'``).
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        bookkeeper_mode: Literal["categorical", "bernoulli"] = "categorical",
        feedback_mode: Literal["audit", "posterior"] = "posterior",
        min_empirical_tests: int = 1,
        max_submission_gap: float = 0.25,
        min_submission_posterior: float = 0.5,
        require_empirical_before_submit: bool = True,
        likelihood_adapter: LikelihoodAdapter | None = None,
        tool_classifier: Callable[
            [str, Mapping[str, Any], str, bool], ActionClassification | str | None
        ]
        | None = None,
        expose_bookkeeper_tools: bool = True,
        epistemic_backend: Literal[
            "bookkeeper", "graph", "motif", "direct"
        ] = "bookkeeper",
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.bookkeeper_mode = bookkeeper_mode
        self.bookkeeper_feedback_mode = feedback_mode
        self.likelihood_adapter = likelihood_adapter
        self.tool_classifier = tool_classifier
        self.expose_bookkeeper_tools = bool(expose_bookkeeper_tools)

        annotator = kwargs.pop("annotator", None)
        if annotator is None and epistemic_backend == "bookkeeper":
            annotator = BayesianBookkeeperAnnotator(
                mode=bookkeeper_mode,
                feedback_mode=feedback_mode,
                min_empirical_tests=min_empirical_tests,
                max_submission_gap=max_submission_gap,
                min_submission_posterior=min_submission_posterior,
                require_empirical_before_submit=require_empirical_before_submit,
                adapter=likelihood_adapter,
                tool_classifier=tool_classifier,
            )

        super().__init__(
            model=model,
            system_prompt=(
                BOOKKEEPER_SYSTEM_PROMPT if system_prompt is None else system_prompt
            ),
            epistemic=True,
            epistemic_backend=epistemic_backend,
            annotator=annotator,
            **kwargs,
        )

    def _harness_tool_names(self) -> frozenset[str]:
        return BOOKKEEPER_TOOL_NAMES if self.expose_bookkeeper_tools else frozenset()

    def _tools(self, session: AgentSession) -> list[dict[str, Any]]:
        tools = super()._tools(session)
        if self.expose_bookkeeper_tools:
            existing = {
                t.get("function", {}).get("name") for t in tools if isinstance(t, dict)
            }
            for schema in bookkeeper_tool_schemas():
                if schema["function"]["name"] not in existing:
                    tools.append(schema)
        return tools

    async def _execute_harness_tool(
        self,
        action: Action,
        *,
        session: AgentSession,
        messages: list[dict[str, Any]],
        trajectory: list[dict[str, Any]],
    ) -> str | None:
        del session, messages
        if not self.expose_bookkeeper_tools or action.name not in BOOKKEEPER_TOOL_NAMES:
            return None

        # Replay strictly committed history (tool results already appended) so
        # concurrent sessions share zero mutable state and failed calls never apply.
        ledger = replay_trajectory_to_ledger(
            trajectory,
            mode=self.bookkeeper_mode,
            adapter=self.likelihood_adapter,
            tool_classifier=self.tool_classifier,
        )
        args = dict(action.arguments or {})
        try:
            if action.name == BOOKKEEPER_REGISTER_TOOL:
                hyps = args.get("hypotheses")
                if not isinstance(hyps, list) or not hyps:
                    return "Error: hypotheses must be a nonempty list."
                raw_mode = args.get("mode")
                valid_mode = (
                    raw_mode if raw_mode in {"categorical", "bernoulli"} else None
                )
                priors = args.get("priors")
                snap = ledger.register_hypotheses(
                    hyps,
                    mode=valid_mode,
                    priors=priors if isinstance(priors, dict) else None,
                )
                return json.dumps(
                    {
                        "status": "registered",
                        "summary": ledger.format_status(
                            feedback_mode=self.bookkeeper_feedback_mode
                        ),
                        "ledger": snap,
                    },
                    ensure_ascii=False,
                )
            if action.name == BOOKKEEPER_EVIDENCE_TOOL:
                updates = args.get("log_likelihood_updates")
                if not isinstance(updates, dict) or not updates:
                    return "Error: log_likelihood_updates must be a nonempty object."
                entry = ledger.apply_evidence_update(
                    updates,
                    observation_summary=str(args.get("observation_summary") or ""),
                    source_tool=(
                        str(args["source_tool"])
                        if args.get("source_tool") is not None
                        else None
                    ),
                    require_new_empirical=True,
                )
                return json.dumps(
                    {
                        "status": "updated",
                        "update": entry,
                        "summary": ledger.format_status(
                            feedback_mode=self.bookkeeper_feedback_mode
                        ),
                        "ledger": ledger.snapshot(),
                    },
                    ensure_ascii=False,
                )
            if action.name == BOOKKEEPER_STATUS_TOOL:
                return json.dumps(
                    {
                        "summary": ledger.format_status(
                            feedback_mode=self.bookkeeper_feedback_mode
                        ),
                        "ledger": ledger.snapshot(),
                    },
                    ensure_ascii=False,
                )
        except ValueError as exc:
            return f"Error: {exc}"
        return None


__all__ = [
    "BOOKKEEPER_SYSTEM_PROMPT",
    "BookkeeperAgent",
    "bookkeeper_tool_schemas",
]
