"""Candidate-specific submission reviews using the direct classifier transport."""

import json
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import AsyncOpenAI
from tests.agents.test_epistemic_agent import reply
from tests.agents.test_tool_calling_agent import Session, call
from tests.epistemic_analysis.test_decisions import explanation_payload

from corral.agents.epistemic import EpistemicAgent
from corral.agents.react import ReActAgent
from corral.epistemic_analysis.decision_thresholds import CALIBRATED_THRESHOLD_POLICY
from corral.epistemic_analysis.decisions import DecisionsAnnotator
from corral.epistemic_analysis.live_checks import SUBMISSION_CHECKS, TURN_CHECKS
from corral.epistemic_analysis.schema import REPORT_MESSAGE_NAME


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize("agent_type", [EpistemicAgent, ReActAgent])
@pytest.mark.parametrize("finding", SUBMISSION_CHECKS)
async def test_submission_checks_follow_attempts_and_use_current_answer(
    monkeypatch, agent_type, finding
):
    reviews = []

    def respond(request):
        body = json.loads(request.content)
        if request.url.path.endswith("/responses"):
            names = body["text"]["format"]["schema"]["required"]
            assert names == [finding]
            assert json.loads(body["input"])["available_tools"]
            return httpx.Response(
                200,
                json=explanation_payload(
                    {
                        names[0]: {
                            "supported": True,
                            "explanation": "Only candidate A was checked.",
                        }
                    }
                ),
            )
        assert request.url.path.endswith("/decisions")
        prefix = json.loads(
            body["input"].split("Trajectory data (chronological JSON):\n")[1]
        )
        latest = next(
            m for m in reversed(prefix["messages"]) if m["role"] == "assistant"
        )
        assert REPORT_MESSAGE_NAME not in str(prefix)
        submission = latest.get("name") == "submission_proposal"
        names = [q["name"] for q in body["questions"]]
        assert len(names) == len(set(names))
        assert set(names) == set(
            TURN_CHECKS + (SUBMISSION_CHECKS if submission else ())
        )
        assert bool(prefix.get("available_tools")) == submission
        candidate = latest["content"].splitlines()[-1] if submission else None
        reviews.append(candidate)
        answers = []
        for question in body["questions"]:
            status = "absent"
            if question["name"] == finding:
                status = "active" if candidate == "B" else "resolved"
            answers.append(
                {
                    "name": question["name"],
                    "type": "choice",
                    "choice": status,
                    "confidence": 1.0,
                    "probabilities": [
                        {
                            "value": c["value"],
                            "probability": float(c["value"] == status),
                        }
                        for c in question["choices"]
                    ],
                }
            )
        return httpx.Response(200, json={"answers": answers})

    responses = [
        reply(agent_type, content="I have checked candidate A."),
        reply(agent_type, call("submit_answer", '{"answer":"B"}', "s1")),
        reply(agent_type, content="I withdraw B and return to the checked candidate."),
        reply(agent_type, call("submit_answer", '{"answer":"A"}', "s2")),
    ]
    monkeypatch.setattr(
        "corral.agents.base_agent.llm_call", AsyncMock(side_effect=responses)
    )
    session = Session()
    async with AsyncOpenAI(
        api_key="test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ) as client:
        annotator = DecisionsAnnotator(
            client=client,
            motif_names=["contradiction_without_repair"],
            pattern_thresholds=CALIBRATED_THRESHOLD_POLICY,
        )
        agent = agent_type(
            model="actor",
            annotator=annotator,
            **({"epistemic": True} if agent_type is ReActAgent else {}),
        )
        outcome = await agent.run_session(session)
    assert outcome.status == "completed", outcome.error
    assert reviews == ["B", None, "A"]
    assert [c.arguments for c in session.calls] == [{"answer": "A"}]
    reports = [m for m in session.messages if m.get("name") == REPORT_MESSAGE_NAME]
    assert "Only candidate A was checked" in reports[0]["content"]
    assert finding not in reports[-1]["content"]
    assert (
        outcome.usage.llm_calls == 8
    )  # Four actor calls, three classifiers, one verifier.
