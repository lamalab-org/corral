"""Epistemic defaults and turn and submission reviews in both agent loops."""

import asyncio
import json
from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from tests.agents.test_action_interface import make_session
from tests.agents.test_tool_calling_agent import Session, call

from corral.agents.epistemic import EpistemicAgent
from corral.agents.react import ReActAgent
from corral.agents.tool_calling import ToolCallingAgent
from corral.core.action import Action
from corral.epistemic_analysis.annotators.local import (
    DEFAULT_CHAT_MODEL,
    GraphAnnotator,
    LocalMotifAnnotator,
)
from corral.epistemic_analysis.schema import (
    REPORT_MESSAGE_NAME,
    SUBMISSION_REVIEW_MESSAGE_NAME,
    EpistemicReport,
    MotifAssessment,
)
from corral.evaluation import TaskScorer
from corral.runtime import agent_worker, permissions

pytestmark = pytest.mark.usefixtures("session_stores")


@pytest.fixture
def anyio_backend():
    return "asyncio"


def response(*calls, content="Explain observations and the next experiment."):
    return SimpleNamespace(
        content=content,
        tool_calls=list(calls),
        id=None,
        usage={"prompt_tokens": 7, "completion_tokens": 3},
    )


def reply(agent_type, *calls, content="Explain the observations.", **fields):
    result = response(*calls, content=content)
    if agent_type is ReActAgent:
        result.tool_calls = []
        result.content = (f"<thought>{content}</thought>" if content else "") + "".join(
            f"<action>{call.function.name}</action><action_input>{call.function.arguments}</action_input>"
            for call in calls
        )
    for key, value in fields.items():
        setattr(result, key, value)
    return result


def report(*, matched=False, name="untested_claim", kind="antipattern"):
    return EpistemicReport(
        model="local",
        assessed_at="test",
        message_count=1,
        trajectory_sha256="test",
        assessments=(
            MotifAssessment(
                name,
                kind,
                "test",
                "active" if matched else "absent",
                None,
                {},
                selected=matched,
                explanation_supported=matched,
                explanation="Annotated claim has no test." if matched else None,
            ),
        ),
        usage={"input_tokens": 4, "output_tokens": 2, "llm_calls": 1},
        raw_response={},
        graph={"nodes": [], "edges": []},
        timings_s={"total": 0.01},
    )


def make_agent(agent_type, **kwargs):
    return agent_type(
        **kwargs, **({"epistemic": True} if agent_type is not EpistemicAgent else {})
    )


@pytest.mark.anyio
@pytest.mark.parametrize("agent_type", [EpistemicAgent, ToolCallingAgent])
async def test_guarded_motif_review_uses_controller_only_for_epistemic_agent(
    monkeypatch, tmp_path, agent_type
):
    agent = make_agent(agent_type, model="actor")
    controller_review = agent_type is EpistemicAgent
    controller_loop = asyncio.get_running_loop()
    reviews = []
    calls = []
    session = await make_session(calls)
    session.execution_workspace = str(tmp_path / "scratch")

    async def annotate(self, observed, *, task, checks=(), available_tools=None):
        assert (asyncio.get_running_loop() is controller_loop) == controller_review
        if controller_review:
            assert self.artifact_root == tmp_path / "annotations"
        assert task == session.prompt
        assert checks
        submission = observed[-1].get("name") == "submission_proposal"
        assert (available_tools is not None) == submission
        reviews.append(submission)
        return replace(
            report(matched=len(reviews) < 3),
            graph=None,
            selection_policy={"backend": "motif"},
        )

    def run_worker(kind, payload, _workspace, **_options):
        assert kind == "agent"
        worker_agent, connection = payload
        assert (worker_agent.annotator is None) == controller_review

        async def run():
            remote = agent_worker.RemoteSession(*connection)
            if not controller_review:
                with pytest.raises(RuntimeError, match="not available to this agent"):
                    await remote.review_epistemic([], submission=False)
            return asdict(await worker_agent.run_session(remote))

        return asyncio.run(run())

    actor = AsyncMock(
        side_effect=[
            response(call("measure", '{"sample":"a"}', "p1")),
            response(call("measure", '{"sample":"b"}', "p2")),
            response(call("submit_answer", '{"answer":"41"}', "s1")),
            response(call("submit_answer", '{"answer":"42"}', "s2")),
        ]
    )
    monkeypatch.setattr(GraphAnnotator, "annotate", annotate)
    monkeypatch.setattr(LocalMotifAnnotator, "annotate", annotate)
    monkeypatch.setattr("corral.agents.base_agent.llm_call", actor)
    monkeypatch.setattr(permissions, "controller_directory", lambda: tmp_path)
    monkeypatch.setattr(permissions, "run_worker", run_worker)

    result = await asyncio.wait_for(agent_worker.run_agent(agent, session), timeout=10)
    assert result.status == "completed", result.error
    assert result.answer == session.submission == "42"
    assert calls == ["a", "b"]
    assert reviews == [False, True, True]
    assert agent.annotator is not None
    assert any(
        message.get("name") == SUBMISSION_REVIEW_MESSAGE_NAME
        for message in actor.await_args.kwargs["messages"]
    )
    assert [
        m["metadata"]["agent_visible"]
        for m in session.messages
        if m.get("name") == REPORT_MESSAGE_NAME
    ] == [True, True, False]


@pytest.mark.parametrize("agent_type", [EpistemicAgent, ToolCallingAgent, ReActAgent])
def test_local_actor_default_and_explicit_actor_override(agent_type):
    agent = make_agent(agent_type)
    assert agent.model == f"openai/{DEFAULT_CHAT_MODEL}"
    assert agent.api_endpoint == "http://127.0.0.1:8790/v1"
    assert isinstance(agent.annotator, GraphAnnotator)
    explicit = make_agent(
        agent_type,
        model="openai/custom",
        api_endpoint="https://example.test/v1",
        api_key="custom",
    )
    assert explicit.model == "openai/custom"
    assert explicit.api_endpoint == "https://example.test/v1"
    assert explicit.kwargs["api_key"] == "custom"


@pytest.mark.parametrize("agent_type", [EpistemicAgent, ToolCallingAgent, ReActAgent])
def test_direct_backend_is_opt_in_and_uses_independent_config(agent_type):
    from corral.epistemic_analysis import DecisionsAnnotator

    agent = make_agent(
        agent_type,
        model="test-actor",
        epistemic_backend="direct",
        epistemic_model="classifier",
        epistemic_explanation_model="verifier",
        epistemic_motif_names=["untested_claim"],
    )
    assert isinstance(agent.annotator, DecisionsAnnotator)
    assert agent.annotator.model == "classifier"
    assert agent.annotator.explanation_model == "verifier"
    assert [m.name for m in agent.annotator.motifs] == ["untested_claim"]
    assert not any(key.startswith("epistemic_") for key in agent._call_kwargs())
    with pytest.raises(TypeError, match="epistemic_motif_names"):
        make_agent(agent_type, epistemic_motif_names=["untested_claim"])


def test_annotation_and_explanation_overrides_are_independent():
    agent = EpistemicAgent(
        model="test-actor",
        epistemic_model="annotator-model",
        epistemic_base_url="http://annotation.test/v1",
        epistemic_explanation_model="explainer-model",
        epistemic_explanation_base_url="http://explanation.test/v1",
    )
    assert agent.annotator.provider_config.model == "annotator-model"
    assert (
        agent.annotator.provider_config.endpoint
        == "http://annotation.test/v1/chat/completions"
    )
    assert agent.annotator.explanation_config.model == "explainer-model"
    assert (
        agent.annotator.explanation_config.endpoint
        == "http://explanation.test/v1/chat/completions"
    )
    assert agent._call_kwargs() == {}


@pytest.mark.anyio
@pytest.mark.parametrize("agent_type", [EpistemicAgent, ToolCallingAgent, ReActAgent])
async def test_first_turn_skips_annotation_then_reviews_completed_tools(
    monkeypatch, agent_type
):
    prefixes = []
    events = []

    async def annotate(messages, **kwargs):
        events.append("annotate")
        prefixes.append(deepcopy(messages))
        assert kwargs["task"] == session.prompt
        return report()

    responses = iter(
        [
            reply(
                agent_type,
                call("measure", '{"sample":"a"}', "p1"),
                call("measure", '{"sample":"b"}', "p2"),
            ),
            reply(agent_type, call("measure", '{"sample":"c"}', "p3")),
            reply(agent_type, call("submit_answer", '{"answer":"done"}', "submit")),
        ]
    )

    async def actor(**kwargs):
        events.append("actor")
        return next(responses)

    monkeypatch.setattr("corral.agents.base_agent.llm_call", actor)
    calls = []
    session = await make_session(calls)
    result = await make_agent(
        agent_type, model="actor", annotator=SimpleNamespace(annotate=annotate)
    ).run_session(session)
    assert result.status == "completed", result.error
    assert events == ["actor", "actor", "annotate", "actor", "annotate"]
    assert len(prefixes) == 2  # Pre-turn feedback and proposed final answer.
    assert sum(m["role"] == "tool" for m in prefixes[0]) == 3
    assert all(
        m.get("name") != REPORT_MESSAGE_NAME for prefix in prefixes for m in prefix
    )
    assert calls == ["a", "b", "c"]
    assert result.usage.llm_calls == 5


@pytest.mark.anyio
@pytest.mark.parametrize("agent_type", [EpistemicAgent, ToolCallingAgent, ReActAgent])
async def test_repeated_graph_matches_hold_submissions_within_budget(
    monkeypatch, agent_type
):
    annotate = AsyncMock(return_value=report(matched=True))
    actor = AsyncMock(
        return_value=reply(agent_type, call("submit_answer", '{"answer":"100"}', "s"))
    )
    monkeypatch.setattr("corral.agents.base_agent.llm_call", actor)
    session = Session()
    session.iteration_limit = 2
    result = await make_agent(
        agent_type, model="actor", annotator=SimpleNamespace(annotate=annotate)
    ).run_session(session)
    assert result.status == "iteration_limit"
    assert session.calls == []
    assert actor.await_count == 2
    assert all(
        "epistemic_report" not in str(c.args[0]) for c in annotate.await_args_list
    )


@pytest.mark.anyio
@pytest.mark.parametrize("agent_type", [EpistemicAgent, ToolCallingAgent, ReActAgent])
async def test_neutral_feedback_holds_flagged_submission_until_resubmitted(
    monkeypatch, agent_type
):
    matched = report(matched=True)
    annotate = AsyncMock(side_effect=[matched, matched, report()])
    actor = AsyncMock(
        side_effect=[
            reply(agent_type, call("measure", '{"sample":"a"}', "p1")),
            reply(agent_type, call("measure", '{"sample":"b"}', "p2")),
            reply(agent_type, call("submit_answer", '{"answer":"41"}', "s1")),
            reply(agent_type, call("submit_answer", '{"answer":"42"}', "s2")),
        ]
    )
    monkeypatch.setattr("corral.agents.base_agent.llm_call", actor)
    calls = []
    session = await make_session(calls)
    result = await make_agent(
        agent_type,
        model="actor",
        epistemic_feedback="neutral",
        annotator=SimpleNamespace(annotate=annotate),
    ).run_session(session)

    assert result.status == "completed", result.error
    assert calls == ["a", "b"]
    assert result.answer == session.state.submission == "42"
    assert session.state.tool_statistics["submit_answer"] == 1
    assert (
        TaskScorer(session.environment.current_task).evaluate(session.state).score
        == 1.0
    )
    assert actor.await_count == 4
    assert annotate.await_count == 3
    assert all(
        reviewed.args[0][-1]["name"] == "submission_proposal"
        for reviewed in annotate.await_args_list[1:]
    )
    neutral_message = "Are you sure this is the correct reasoning?"
    feedback_names = {REPORT_MESSAGE_NAME, SUBMISSION_REVIEW_MESSAGE_NAME}
    sent = actor.await_args.kwargs
    assert "epistemic_feedback" not in sent
    assert [
        m["content"] for m in sent["messages"] if m.get("name") in feedback_names
    ] == [neutral_message, neutral_message]
    reports = [m for m in session.messages if m.get("name") in feedback_names]
    assert [m["metadata"]["agent_visible"] for m in reports] == [True, True, False]
    assert reports[1]["metadata"]["epistemic_report"] == json.loads(
        json.dumps(matched.to_dict())
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("name", "kind"),
    [("fixed_belief_trace", "antipattern"), ("traceable_conclusion", "productive")],
)
async def test_descriptive_and_productive_matches_do_not_hold_submission(
    monkeypatch, name, kind
):
    annotate = AsyncMock(return_value=report(matched=True, name=name, kind=kind))
    monkeypatch.setattr(
        "corral.agents.base_agent.llm_call",
        AsyncMock(
            return_value=response(call("submit_answer", '{"answer":"100"}', "s"))
        ),
    )
    session = Session()
    result = await EpistemicAgent(
        model="actor", annotator=SimpleNamespace(annotate=annotate)
    ).run_session(session)
    assert result.status == "completed"
    assert len(session.calls) == 1


@pytest.mark.anyio
async def test_refusal_retry_does_not_reannotate_same_prefix(monkeypatch):
    annotate = AsyncMock(return_value=report())
    actor = AsyncMock(
        side_effect=[
            reply(
                ToolCallingAgent,
                content="",
                refusal="Cannot comply",
                finish_reason="refusal",
            ),
            response(call("submit_answer", '{"answer":"done"}', "s")),
        ]
    )
    monkeypatch.setattr("corral.agents.base_agent.llm_call", actor)
    session = Session()
    session.record_messages = AsyncMock()
    session.messages.extend(
        [
            {"role": "assistant", "content": "Initial prediction."},
            {"role": "assistant", "content": "Observed evidence."},
        ]
    )
    result = await EpistemicAgent(
        model="actor", annotator=SimpleNamespace(annotate=annotate)
    ).run_session(session)
    assert result.status == "completed", result.error
    assert annotate.await_count == 2
    assert actor.await_count == 2


@pytest.mark.anyio
@pytest.mark.parametrize("agent_type", [EpistemicAgent, ReActAgent])
async def test_resume_after_first_tool_batch_skips_ordinary_review(
    monkeypatch, agent_type
):
    session = await make_session([])
    # A real checkpoint splits a multi-tool response into separate messages.
    for index in range(2):
        await session.execute(
            Action(
                name="measure",
                arguments={"sample": str(index)},
                metadata={"epistemic_round_start": index == 0},
            )
        )
    events = []

    async def annotate(messages, **kwargs):
        events.append("review")
        assert messages[-1].get("name") == "submission_proposal"
        return report()

    async def actor(**kwargs):
        events.append("actor")
        return reply(agent_type, call("submit_answer", '{"answer":"done"}', "s"))

    monkeypatch.setattr("corral.agents.base_agent.llm_call", actor)
    result = await make_agent(
        agent_type, model="actor", annotator=SimpleNamespace(annotate=annotate)
    ).run_session(session)
    assert result.status == "completed", result.error
    assert events == ["actor", "review"]
