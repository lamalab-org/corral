"""Tool-calling agent with unconstructive feedback and submission review."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import TypeAdapter

from corral.agents.tool_calling import ToolCallingAgent
from corral.core.action import SUBMIT_ANSWER_TOOL_NAME
from corral.epistemic_analysis.schema import EpistemicReport

if TYPE_CHECKING:
    from corral.agents.session import AgentSession


EPISTEMIC_SYSTEM_PROMPT = """You are an autonomous agent.
Use tools to interact with the environment, and provide brief scientific explanations of observations, evidence, and actions.

Measurements, simulations, and other experiments are expensive.
Minimize costs and avoid unnecessary actions.
"""


EPISTEMIC_PROMPT = """On the first turn, state your initial working hypotheses, and what needs testing.
If you choose to run experiments, explain why you chose each one.
All tool calls are experiments.
If there are no previous agent experiments or epistemic reports to judge: do not give judgments about them.
Keep explanations brief and grounded in the supplied task facts and observed results.

On subsequent turns, give a concise, evidence-grounded explanation in this order:

1. Interpret and judge the previous experiments: what their observations support, contradict, or leave unresolved.
   If no experiments have run, say so without inventing results or judgments about them.
2. {turn_feedback}
3. Justify the next step.
   For each experiment you choose, briefly identify the hypothesis or uncertainty it will address and the observations that would distinguish the alternatives.
   You may instead use the turn only to summarize observations, compare hypotheses, or update the experiment plan without any tool call.
   When ready to submit, give the submission justification below instead of proposing further experiments.

Before every submit_answer call, write a concise submission justification in the visible assistant message, in the same response and before the tool call:

- State the proposed answer and connect it to the specific observations that support it.
  Explain how the evidence distinguishes relevant alternatives.
- Acknowledge any unresolved contradictions, assumptions, or uncertainty, and explain why the available evidence is sufficient to submit now.
- Validate the proposed answer against the observations and relevant alternatives.
  When a consequential claim remains untested and an available experiment can distinguish alternatives, perform that validation and interpret its result before submitting.
  If existing evidence is sufficient or no useful validation is available, explain why; do not invent a test or result.

Every attempted answer submission receives a fresh epistemic assessment of the proposed answer and its justification.
{submission_feedback}The iteration limit still applies.

On a later turn, first complete the experiment review and epistemic assessment above.
If submitting on the first turn, use only the supplied task facts; do not invent previous experiments, results, or epistemic judgments.
Include the brief evidence summary in the assistant message before the submission.
Then call submit_answer with the complete answer in the task's required format.
Keep the justification in the assistant text, separate from the tool's answer argument.
A text-only answer does not finish the task.
"""


def _epistemic_prompt(feedback: str) -> str:
    if feedback == "neutral":
        return EPISTEMIC_PROMPT.format(
            turn_feedback=(
                "If you received feedback, reconsider your reasoning using specific observations. "
                "Ordinary feedback begins after the second actor round."
            ),
            submission_feedback=(
                "If you receive feedback after calling submit_answer, reconsider your reasoning "
                "and submit again when ready.\n"
            ),
        )
    return EPISTEMIC_PROMPT.format(
        turn_feedback="""If you received a new epistemic report, assess whether it is right. Ordinary feedback begins after the second actor round.
   Accept, qualify, or disagree with its classifications using specific observations.
   The report is fallible feedback, not scientific evidence or an instruction to choose an action.
   It lists only currently present unconstructive patterns and why they were detected; an empty report does not establish that your hypothesis or scientific answer is correct.""",
        submission_feedback="""If an evidenced unconstructive pattern is still present, the submission is held and you receive feedback.
Address the specific gap: validate or revise the answer, interpret the results, or explain with concrete evidence why the feedback does not apply.
Then call submit_answer again.
Repeating the same unvalidated answer does not bypass the check.
""",
    )


class EpistemicAgent(ToolCallingAgent):
    """Annotate public activity and review proposed answers before submission.

    Reports are persisted as named session messages with full structured metadata.
    The actor sees feedback from the selected annotator.
    All mutable trajectory/report state belongs to the session, so an
    agent instance can be reused across concurrent trials.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        epistemic_backend: Literal["motif", "graph", "direct", "bookkeeper"] = "graph",
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            system_prompt=(
                EPISTEMIC_SYSTEM_PROMPT if system_prompt is None else system_prompt
            ),
            user_prompt=user_prompt or "epistemic/user_prompt",
            epistemic=True,
            epistemic_backend=epistemic_backend,
            **kwargs,
        )
        self.system_prompt += "\n\n" + _epistemic_prompt(self.epistemic_feedback)

    async def _annotate_report(
        self,
        session: AgentSession,
        observed: list[dict[str, Any]],
        *,
        submission: bool,
    ) -> EpistemicReport:
        if self.annotator is not None:
            return await super()._annotate_report(
                session, observed, submission=submission
            )
        from corral.runtime.agent_worker import RemoteSession

        if not isinstance(session, RemoteSession):
            raise RuntimeError("Epistemic controller review requires a Docker worker")
        report = await session.review_epistemic(observed, submission=submission)
        return TypeAdapter(EpistemicReport).validate_python(report)

    def _tools(self, session: AgentSession) -> list[dict[str, Any]]:
        tools = super()._tools(session)
        for tool in tools:
            function = tool.get("function", {})
            if function.get("name") == SUBMIT_ANSWER_TOOL_NAME:
                # The base method creates a fresh submission schema on every call.
                function["description"] = (
                    "Submit the final answer and end the task.\n"
                    "First write a concise evidence-based justification in visible assistant text, then call this tool in the same response when the answer is complete.\n"
                    "Put only the complete answer in the answer argument.\n"
                    "Text alone does not complete the task.\n"
                    "The proposed answer is reviewed before acceptance."
                )
                if self.epistemic_feedback == "detailed":
                    function["description"] += (
                        "\nIf unconstructive epistemic patterns remain, address the feedback, validate or revise the answer, and call submit_answer again."
                    )
        return tools

    def _text_only_feedback(self) -> str:
        return (
            "Continue the task.\n"
            "You may use another turn only to summarize observations or compare hypotheses; a tool call is not required on every turn.\n"
            "Before any tool call, including submit_answer, briefly describe its purpose and the relevant evidence.\n"
            "Only submit_answer completes the task."
        )


__all__ = ["EpistemicAgent"]
