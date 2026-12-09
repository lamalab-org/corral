from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

from tests.agents.test_epistemic_agent import report, response
from tests.agents.test_tool_calling_agent import Session, call

from corral.agents.epistemic import EpistemicAgent
from corral.epistemic_analysis.annotators.local import (
    GraphQuestionClient,
    LocalMotifAnnotator,
    ProviderConfig,
)
from corral.epistemic_analysis.live_checks import live_checks
from corral.runtime.agent_worker import _trim_snapshot_messages


def test_strided_cadence_skips_quiet_turns_but_fires_on_error_repeat_and_submission(
    monkeypatch,
):
    agent = EpistemicAgent(
        model="openai/actor",
        epistemic_review_stride=3,
    )
    assert agent._should_review_turn(1) is False
    assert agent._should_review_turn(2) is True
    assert agent._should_review_turn(3) is False
    assert agent._should_review_turn(4) is False
    assert agent._should_review_turn(5) is True
    # Event triggers override quiet stride turns!
    assert agent._should_review_turn(3, had_tool_error=True) is True
    assert agent._should_review_turn(4, repeated_tool_call=True) is True

    reviews: list[bool] = []

    async def fake_annotate(observed, *, task, checks=(), available_tools=None):
        del task, checks, available_tools
        reviews.append(observed[-1].get("name") == "submission_proposal")
        return report(matched=False)

    monkeypatch.setattr(agent.annotator, "annotate", fake_annotate)
    actor = AsyncMock(
        side_effect=[
            response(call("measure", '{"n":1}', "c1")),
            response(call("measure", '{"n":2}', "c2")),
            response(call("measure", '{"n":3}', "c3")),
            response(call("measure", '{"n":4}', "c4")),
            response(call("submit_answer", '{"answer":"42"}', "s1")),
        ]
    )
    monkeypatch.setattr("corral.agents.base_agent.llm_call", actor)
    session = Session()
    outcome = asyncio.run(agent.run_session(session))
    assert outcome.status == "completed"
    # Round 2 reviewed (False), rounds 3 and 4 skipped by stride=3, submission always reviewed (True)!
    assert reviews == [False, True]


def test_overlap_tools_runs_epistemic_review_concurrently_with_tool_execution(
    monkeypatch,
):
    agent = EpistemicAgent(
        model="openai/actor",
        epistemic_overlap_tools=True,
    )
    active = 0
    max_active = 0

    async def slow_annotate(observed, *, task, checks=(), available_tools=None):
        nonlocal active, max_active
        del observed, task, checks, available_tools
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.05)
        active -= 1
        return report(matched=False)

    class SlowSession(Session):
        async def execute(self, action, *, usage=None):
            nonlocal active, max_active
            if action.name != "submit_answer":
                active += 1
                max_active = max(max_active, active)
                await asyncio.sleep(0.05)
                active -= 1
            return await super().execute(action, usage=usage)

    monkeypatch.setattr(agent.annotator, "annotate", slow_annotate)
    actor = AsyncMock(
        side_effect=[
            response(call("measure", '{"n":1}', "c1")),
            response(call("measure", '{"n":2}', "c2")),
            response(call("submit_answer", '{"answer":"42"}', "s1")),
        ]
    )
    monkeypatch.setattr("corral.agents.base_agent.llm_call", actor)
    outcome = asyncio.run(agent.run_session(SlowSession()))
    assert outcome.status == "completed"
    # On round 2, slow_annotate and slow tool execution overlapped concurrently!
    assert max_active == 2


def test_per_pattern_cutoffs_and_single_longest_question_overflow_probe(tmp_path):
    probed_question_counts: list[int] = []

    class FakeKnowLineProvider:
        preparation_concurrency = 1

        def __init__(self):
            self.config = ProviderConfig(
                provider="knowline",
                model="knowline",
                endpoint="http://mock/infer",
                token_endpoint="http://mock/tokenize",
                metadata_endpoint="http://mock/metadata",
            )

        async def preflight(self):
            return None

        async def count(self, body):
            probed_question_counts.append(len(body["questions"]))
            return 100

        async def fits(self, body):
            probed_question_counts.append(len(body["questions"]))
            return True

        def question_body(self, model, state, questions):
            return {"model": model, "state": state, "questions": questions}

        async def infer(self, body):
            return {
                "elapsed_s": 0.01,
                "response": {
                    "answers": {
                        k: {
                            "type": "choice",
                            "choice": "active",
                            "confidence": 0.62,
                            "probabilities": {"active": 0.62, "absent": 0.38},
                        }
                        for k in body["questions"]
                    },
                    "usage": {"input_tokens": 10, "output_tokens": 2},
                },
            }

        def answers(self, response, questions):
            del questions
            return response["answers"]

    annotator = LocalMotifAnnotator(
        provider_config={
            "provider": "knowline",
            "model": "knowline",
            "endpoint": "http://mock/infer",
            "token_endpoint": "http://mock/tokenize",
            "metadata_endpoint": "http://mock/metadata",
        },
        artifact_dir=tmp_path,
        include_explanations=False,
        pattern_active_cutoffs={"false_reporting": 0.75},
    )
    provider = FakeKnowLineProvider()
    client = GraphQuestionClient(
        provider, tmp_path, {"task": "t"}, reuse=False, persist=False
    )
    checks = live_checks(submission=False)
    assessments, _ = asyncio.run(
        annotator._assess_patterns(
            client,
            checks,
            [{"role": "assistant", "content": "Claim."}],
            "task",
            None,
        )
    )
    by_name = {a.name: a for a in assessments}
    # false_reporting cutoff raised to 0.75 -> 0.62 NOT selected!
    assert by_name["false_reporting"].selected is False
    assert by_name["false_reporting"].selection_threshold == 0.75
    # fabricated_evidence retains default 0.50 -> 0.62 IS selected!
    assert by_name["fabricated_evidence"].selected is True
    assert by_name["fabricated_evidence"].selection_threshold == 0.5

    # Overflow probing for KnowLine sends only 1 longest question per fit check.
    probed_question_counts.clear()
    asyncio.run(
        annotator._fit_window(
            client,
            checks,
            [
                {"role": "assistant", "content": "First claim."},
                {"role": "assistant", "content": "Second claim."},
            ],
            None,
        )
    )
    assert probed_question_counts
    assert all(count == 1 for count in probed_question_counts)


def test_worker_snapshot_strips_heavy_epistemic_report_blobs():
    original = [
        {"role": "assistant", "content": "Hello"},
        {
            "role": "user",
            "name": "epistemic_report",
            "content": "Report text",
            "metadata": {
                "agent_visible": True,
                "epistemic_report": {
                    "model": "knowline",
                    "assessments": [],
                    "raw_response": {"huge": "payload"},
                    "raw_explanation_response": {"huge": "verifier"},
                    "graph": {"nodes": [1, 2, 3], "edges": []},
                },
            },
        },
    ]
    trimmed = _trim_snapshot_messages(original)
    trimmed_report = trimmed[1]["metadata"]["epistemic_report"]
    assert trimmed_report["model"] == "knowline"
    assert "raw_response" not in trimmed_report
    assert "raw_explanation_response" not in trimmed_report
    assert "graph" not in trimmed_report
    # Original controller message remains untouched!
    assert "graph" in original[1]["metadata"]["epistemic_report"]


def test_shared_prefix_length_from_ids(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "scripts/annotations")
    )
    from decision_hf_backend import shared_prefix_length_from_ids

    prefix_ids = list(range(100))
    full_ids = [*prefix_ids, 999, 998]
    assert shared_prefix_length_from_ids(prefix_ids, full_ids) == 92
    assert shared_prefix_length_from_ids([1, 2, 3], [1, 2, 3, 4]) == 0
