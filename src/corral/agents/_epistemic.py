"""Shared opt-in epistemic feedback for the native and ReAct session loops."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from corral.agents.base_agent import BaseAgent
from corral.core.action import with_submit_answer_tool
from corral.epistemic_analysis.annotation_transcript import scientific_messages
from corral.epistemic_analysis.annotators.local import (
    GraphAnnotator,
    LocalAnnotator,
    LocalMotifAnnotator,
    epistemic_session_scope,
    provider_config,
)
from corral.epistemic_analysis.bookkeeping import BayesianBookkeeperAnnotator
from corral.epistemic_analysis.decisions import DecisionsAnnotator
from corral.epistemic_analysis.live_checks import live_checks
from corral.epistemic_analysis.schema import (
    REPORT_MESSAGE_NAME,
    SUBMISSION_REVIEW_MESSAGE_NAME,
    EpistemicReport,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from corral.agents.base_agent import _UsageAccumulator
    from corral.agents.session import AgentSession
    from corral.core.action import Action


class EpistemicSupport(BaseAgent):
    """Opt-in review without actor prompt overrides; trajectory state is per session."""

    def __init__(
        self,
        *,
        epistemic: bool = False,
        annotator: LocalAnnotator
        | DecisionsAnnotator
        | BayesianBookkeeperAnnotator
        | None = None,
        epistemic_backend: str = "graph",
        epistemic_feedback: Literal["detailed", "neutral"] = "detailed",
        actor_refusal_max_retries: int = 1,
        epistemic_provider_config: Mapping[str, Any] | None = None,
        epistemic_explanation_config: Mapping[str, Any] | None = None,
        epistemic_graph_config: Mapping[str, Any] | None = None,
        epistemic_profile: str | None = None,
        epistemic_submission_gate: bool = False,
        epistemic_submission_reviewer: Literal["llm", "knowline"] = "llm",
        epistemic_tool_output_max_chars: int | None = None,
        epistemic_model: str | None = None,
        epistemic_base_url: str | None = None,
        epistemic_explanation_model: str | None = None,
        epistemic_explanation_base_url: str | None = None,
        epistemic_timeout_s: float | None = None,
        epistemic_max_retries: int | None = None,
        epistemic_review_stride: int = 1,
        epistemic_overlap_tools: bool = False,
        epistemic_pattern_cutoffs: Mapping[str, float] | None = None,
        epistemic_static_verifier_schema: bool = False,
        **kwargs: Any,
    ) -> None:
        if (
            isinstance(actor_refusal_max_retries, bool)
            or not isinstance(actor_refusal_max_retries, int)
            or actor_refusal_max_retries < 0
        ):
            raise ValueError("actor_refusal_max_retries must be a non-negative integer")
        if (
            isinstance(epistemic_review_stride, bool)
            or not isinstance(epistemic_review_stride, int)
            or epistemic_review_stride < 1
        ):
            raise ValueError("epistemic_review_stride must be a positive integer")
        if not isinstance(epistemic_overlap_tools, bool):
            raise TypeError("epistemic_overlap_tools must be a boolean")
        if not isinstance(epistemic_static_verifier_schema, bool):
            raise TypeError("epistemic_static_verifier_schema must be a boolean")
        if not isinstance(epistemic, bool):
            raise TypeError("epistemic must be a boolean")
        if not isinstance(epistemic_submission_gate, bool):
            raise TypeError("epistemic_submission_gate must be a boolean")
        if epistemic_submission_gate and (
            not epistemic or epistemic_backend != "graph" or annotator is not None
        ):
            raise ValueError(
                "The submission gate requires an epistemic graph agent with its own reviewer"
            )
        if epistemic_backend not in {"motif", "graph", "direct", "bookkeeper"}:
            raise ValueError(
                "epistemic_backend must be 'motif', 'graph', 'direct', or 'bookkeeper'"
            )
        if epistemic_feedback not in ("detailed", "neutral"):
            raise ValueError("epistemic_feedback must be 'detailed' or 'neutral'")
        if epistemic_backend == "direct":
            if any(
                config is not None
                for config in (
                    epistemic_provider_config,
                    epistemic_explanation_config,
                    epistemic_graph_config,
                    epistemic_explanation_base_url,
                )
            ):
                raise ValueError(
                    "The direct backend uses epistemic_base_url for Decisions and explanations"
                )
            from corral.epistemic_analysis.decision_thresholds import (
                CALIBRATED_THRESHOLD_POLICY,
            )

            direct_options = {
                name: kwargs.pop(f"epistemic_{name}")
                for name in (
                    "api_key",
                    "pattern_thresholds",
                    "stream_explanations",
                    "explanation_concurrency",
                    "motif_names",
                    "include_explanations",
                )
                if f"epistemic_{name}" in kwargs
            }
            if epistemic_tool_output_max_chars is not None:
                direct_options["tool_output_max_chars"] = (
                    epistemic_tool_output_max_chars
                )
            direct_options.setdefault("pattern_thresholds", CALIBRATED_THRESHOLD_POLICY)
            if epistemic_model is not None:
                direct_options["model"] = epistemic_model
            if epistemic_timeout_s is not None:
                direct_options["timeout_s"] = epistemic_timeout_s
            if epistemic_max_retries is not None:
                direct_options["max_retries"] = epistemic_max_retries
            if epistemic and annotator is None:
                direct_options.setdefault("explain_actionable_only", True)
                direct_options.setdefault("batch_explanations", True)
                annotator = DecisionsAnnotator(
                    base_url=epistemic_base_url,
                    explanation_model=epistemic_explanation_model,
                    **direct_options,
                )
        bookkeeper_options: dict[str, Any] = {}
        if epistemic_backend == "bookkeeper":
            for name in (
                "mode",
                "feedback_mode",
                "min_empirical_tests",
                "max_submission_gap",
                "min_submission_posterior",
                "require_empirical_before_submit",
                "adapter",
                "tool_classifier",
            ):
                key = f"epistemic_bookkeeper_{name}"
                if key in kwargs:
                    bookkeeper_options[name] = kwargs.pop(key)
        obsolete = [key for key in kwargs if key.startswith("epistemic_")]
        if obsolete:
            raise TypeError(
                f"Unsupported options for the {epistemic_backend} backend: {', '.join(obsolete)}"
            )
        if kwargs.get("model") is None:
            if epistemic and epistemic_backend != "bookkeeper":
                import os

                config = provider_config("actor", profile=epistemic_profile)
                if config.provider != "openai":
                    raise ValueError(
                        "The actor requires an OpenAI-compatible chat model"
                    )
                kwargs["model"] = "openai/" + config.model
                kwargs["api_endpoint"] = kwargs.get(
                    "api_endpoint"
                ) or config.endpoint.removesuffix("/chat/completions")
                if "api_key" not in kwargs:
                    if config.api_key_env and not os.environ.get(config.api_key_env):
                        raise ValueError(
                            f"Set {config.api_key_env} for the configured actor"
                        )
                    kwargs["api_key"] = (
                        os.environ[config.api_key_env]
                        if config.api_key_env
                        else "local"
                    )
            else:
                kwargs["model"] = "openai/gpt-4o"
        super().__init__(**kwargs)
        self.epistemic = epistemic
        self.epistemic_feedback = epistemic_feedback
        self.epistemic_review_stride = epistemic_review_stride
        self.epistemic_overlap_tools = epistemic_overlap_tools
        self.annotator = None
        if not epistemic:
            return
        self.actor_refusal_max_retries = actor_refusal_max_retries
        options = dict(epistemic_provider_config or {})
        explanations = dict(epistemic_explanation_config or {})
        if epistemic_base_url is not None:
            options["base_url"] = epistemic_base_url
        if epistemic_explanation_model is not None:
            explanations["model"] = epistemic_explanation_model
        if epistemic_explanation_base_url is not None:
            explanations["base_url"] = epistemic_explanation_base_url
        if epistemic_backend == "bookkeeper":
            self.annotator = (
                annotator
                if annotator is not None
                else BayesianBookkeeperAnnotator(**bookkeeper_options)
            )
        else:
            backend_options = {}
            local_backend = (
                GraphAnnotator if epistemic_backend == "graph" else LocalMotifAnnotator
            )
            if epistemic_submission_gate:
                from corral.epistemic_analysis.annotators.submission import (
                    SubmissionReviewer,
                )

                local_backend = SubmissionReviewer
                backend_options["reviewer"] = epistemic_submission_reviewer
            self.annotator = (
                annotator
                if annotator is not None
                else local_backend(
                    **backend_options,
                    provider_config=options,
                    explanation_config=explanations,
                    graph_config=epistemic_graph_config,
                    tool_output_max_chars=epistemic_tool_output_max_chars,
                    profile=epistemic_profile,
                    model=epistemic_model,
                    timeout_s=epistemic_timeout_s,
                    max_retries=epistemic_max_retries,
                    pattern_active_cutoffs=epistemic_pattern_cutoffs,
                    static_verifier_schema=epistemic_static_verifier_schema,
                )
            )

    @staticmethod
    def _completed_actor_rounds(messages):
        """Count actor responses in persisted history, including multi-tool rounds."""
        rounds = 0
        for message in messages:
            if message.get("role") != "assistant":
                continue
            starts = (message.get("metadata") or {}).get("epistemic_round_start")
            if starts is None:
                # Older checkpoints split a batch into individual calls, with
                # prose only on its first call. Ambiguous continuations do not
                # establish a second round.
                starts = (
                    not rounds
                    or bool(message.get("content"))
                    or not message.get("tool_calls")
                )
            rounds += int(starts)
        return rounds

    def _should_review_turn(
        self,
        completed_rounds: int,
        *,
        had_tool_error: bool = False,
        repeated_tool_call: bool = False,
    ) -> bool:
        if not self.epistemic or completed_rounds < 2:
            return False
        if had_tool_error or repeated_tool_call or self.epistemic_review_stride <= 1:
            return True
        return (completed_rounds - 2) % self.epistemic_review_stride == 0

    def _should_retry_refusal(self, consecutive_refusals: int) -> bool:
        return self.epistemic and consecutive_refusals <= self.actor_refusal_max_retries

    def _tools(self, session: AgentSession) -> list[dict[str, Any]]:
        """Keep the native tool descriptions when enabling epistemic review."""
        return with_submit_answer_tool(session.tools)

    def _text_only_feedback(self) -> str:
        return (
            "A plain-text answer does not finish the task.\n"
            "Call submit_answer with the complete answer, or call an available environment tool."
        )

    async def _before_turn(
        self,
        session: AgentSession,
        messages: list[dict[str, Any]],
        trajectory: list[dict[str, Any]],
        usage: _UsageAccumulator,
    ) -> list[dict[str, Any]]:
        if not self.epistemic:
            return messages
        # The loop supplies canonical history plus local provider calls/results,
        # excluding initial prompts and few-shot demonstrations.
        observed = scientific_messages(trajectory)
        # The initial prompt and a retry reminder contain no scientific turn.
        if not any(message.get("role") == "assistant" for message in observed):
            return messages
        await self._record_report(session, messages, observed, usage)
        return messages

    async def _annotate_report(
        self,
        session: AgentSession,
        observed: list[dict[str, Any]],
        *,
        submission: bool,
    ) -> EpistemicReport:
        assert self.annotator is not None

        options = {}
        if isinstance(self.annotator, LocalAnnotator | DecisionsAnnotator):
            options["checks"] = live_checks(submission=submission)
            if submission:
                options["available_tools"] = session.tools
        with epistemic_session_scope(getattr(session, "execution_id", None)):
            return await self.annotator.annotate(
                observed, task=session.prompt, **options
            )

    async def _persist_report(
        self,
        session: AgentSession,
        messages: list[dict[str, Any]],
        report: EpistemicReport,
        usage: _UsageAccumulator,
    ) -> EpistemicReport:
        model_calls = report.usage.get("llm_calls", 1)
        usage.add(report.usage, llm_calls=model_calls)
        present = bool(report.present_antipatterns)
        feedback = {
            "role": "user",
            "name": REPORT_MESSAGE_NAME,
            "content": (
                "Are you sure this is the correct reasoning?"
                if present and self.epistemic_feedback == "neutral"
                else report.format_for_agent()
            ),
        }
        visible = present or (
            report.graph is None
            and (report.selection_policy or {}).get("backend") != "motif"
        )
        await session.record_message(
            {
                **feedback,
                "metadata": {
                    "epistemic_report": report.to_dict(),
                    "agent_visible": visible,
                },
            },
            usage=report.usage,
            llm_calls=model_calls,
        )
        if visible:
            messages.append(feedback)
        return report

    async def _record_report(
        self,
        session: AgentSession,
        messages: list[dict[str, Any]],
        observed: list[dict[str, Any]],
        usage: _UsageAccumulator,
        *,
        submission: bool = False,
    ) -> EpistemicReport:
        report = await self._annotate_report(session, observed, submission=submission)
        return await self._persist_report(session, messages, report, usage)

    async def _review_submission(
        self,
        action: Action,
        *,
        session: AgentSession,
        messages: list[dict[str, Any]],
        trajectory: list[dict[str, Any]],
        usage: _UsageAccumulator,
        turn_usage: Mapping[str, Any] | None,
    ) -> bool:
        """Persist and assess a proposal; only the calling loop can execute it."""
        answer = action.arguments["answer"].strip()
        proposal = {
            "role": "assistant",
            "name": "submission_proposal",
            "content": (
                (f"{action.content}\n\n" if action.content else "")
                + f"Proposed final answer (not yet submitted):\n{answer}"
            ),
        }
        # Persist the proposed answer before its assessment so citations refer
        # to an already recorded scientific message, even on annotation failure.
        await session.record_message(
            {
                **proposal,
                "metadata": {
                    **action.metadata,
                    "submission_proposal": action.to_tool_call(),
                },
            },
            usage=turn_usage,
        )
        messages.append(proposal)
        trajectory.append(proposal)
        report = await self._record_report(
            session, messages, scientific_messages(trajectory), usage, submission=True
        )
        if report.present_antipatterns:
            if self.epistemic_feedback == "neutral":
                return False
            feedback = {
                "role": "user",
                "name": SUBMISSION_REVIEW_MESSAGE_NAME,
                "content": (
                    "Submission held: the proposed answer has not been accepted.\n"
                    "Address the unconstructive patterns in the preceding report.\n"
                    "Validate the answer with a targeted experiment when useful, interpret the observations, and revise unsupported claims.\n"
                    "If a pattern does not apply, explain why using concrete evidence.\n"
                    "Then call submit_answer again with the complete answer and a fresh justification."
                ),
            }
            await session.record_message(feedback)
            messages.append(feedback)
            return False
        return True
