"""Prefix isolation, graph-only selection, accounting, and stage timing."""

import asyncio
import json
from dataclasses import asdict
from unittest.mock import AsyncMock

import httpx
import pytest
from tests.epistemic_analysis.test_knowline_graph import config
from tests.epistemic_analysis.test_shared_client import chat_config, chat_response

from corral.epistemic_analysis.annotation_transcript import (
    live_annotation_trace as graph_trace,
)
from corral.epistemic_analysis.annotators.graph import (
    AnnotationBackend,
    AnnotationError,
    GraphExtractor,
)
from corral.epistemic_analysis.annotators.local import (
    GraphAnnotator,
    KnowLineClient,
    OpenAIClient,
)
from corral.epistemic_analysis.context import current_context
from corral.epistemic_analysis.live_checks import live_checks


@pytest.fixture
def anyio_backend():
    return "asyncio"


def actor_prefix(task="Solve the task."):
    return [
        {"role": "system", "content": "Scientific assistant"},
        {"role": "user", "content": task},
    ]


def test_online_task_string_contract_does_not_require_agent_changes():
    trace = graph_trace([{"role": "assistant", "content": "Working."}], "Task.")
    assert trace.messages == [
        {"role": "user", "content": "Task."},
        {"role": "assistant", "content": "Working."},
    ]


def mock_annotator(
    monkeypatch, tmp_path, *, hypothesis=True, incomplete=False, events=None
):
    events = events if events is not None else []

    def backend(self, **_):
        async def nodes(messages, **_):
            events.append("nodes")
            await asyncio.sleep(0)
            if incomplete:
                current_context().review_issues.append("Missing node answer")
            self.client.exchanges.append(
                {"cached": False, "usage": {"input_tokens": 7, "output_tokens": 2}}
            )
            index = next(i for i, m in enumerate(messages) if m["role"] == "assistant")
            text = messages[index]["content"]
            return (
                [
                    {
                        "node_id": "H1",
                        "type": "H",
                        "time": index,
                        "text": text,
                        "support": [{"msg_idx": index, "quote": text}],
                    }
                ]
                if hypothesis
                else []
            ), []

        async def edges(**_):
            events.append("edges")
            return [], []

        return AnnotationBackend(nodes, edges, {"annotator": "fixture"})

    monkeypatch.setattr(GraphExtractor, "backend", backend)
    monkeypatch.setattr(KnowLineClient, "preflight", AsyncMock())
    return GraphAnnotator(provider_config=asdict(config()), artifact_dir=tmp_path)


@pytest.mark.anyio
async def test_only_graph_matches_are_explained_and_timed(monkeypatch, tmp_path):
    events = []
    annotator = mock_annotator(monkeypatch, tmp_path, events=events)
    seen = []

    async def explain(motifs, graph, trajectory, task):
        events.append("explanation")
        assert all(graph["pattern_counts"][m.name] > 0 for m in motifs)
        seen.append(trajectory)
        assert task == actor_prefix("Measure resistance.")
        return {
            m.name: "The annotated hypothesis has no linked test." for m in motifs
        }, {"response": {"usage": {"input_tokens": 11, "output_tokens": 5}}}

    monkeypatch.setattr(annotator, "_explain_candidates", explain)
    messages = [
        {
            "role": "assistant",
            "content": "I hypothesize 100 ohms.",
            "reasoning_content": "PRIVATE",
        },
        {"role": "user", "name": "epistemic_report", "content": "OLD REPORT"},
    ]
    report = await annotator.annotate(
        messages, task=actor_prefix("Measure resistance.")
    )
    assert events == ["nodes", "edges", "explanation"]
    assert report.present_antipatterns
    assert "PRIVATE" not in json.dumps(seen)
    assert "OLD REPORT" not in json.dumps(seen)
    assert report.usage == {
        "input_tokens": 18,
        "output_tokens": 7,
        "reasoning_tokens": 0,
        "llm_calls": 2,
    }
    assert (
        report.timings_s["annotation"]
        >= report.timings_s["nodes"] + report.timings_s["edges"]
    )
    assert report.timings_s["total"] >= sum(
        report.timings_s[k] for k in ("annotation", "patterns", "explanation")
    )
    assert "verification" not in report.raw_response
    assert all(a.confidence is None and not a.probabilities for a in report.assessments)


@pytest.mark.anyio
async def test_empty_graph_does_not_call_explanation_model(monkeypatch, tmp_path):
    annotator = mock_annotator(monkeypatch, tmp_path, hypothesis=False)
    explain = AsyncMock(side_effect=AssertionError("No graph match"))
    monkeypatch.setattr(annotator, "_explain_candidates", explain)
    report = await annotator.annotate(
        [*actor_prefix(), {"role": "assistant", "content": "Considering."}]
    )
    assert not report.present_antipatterns
    assert not any(report.raw_response["pattern_counts"].values())
    explain.assert_not_awaited()


@pytest.mark.anyio
async def test_incomplete_graph_stops_before_explanation(monkeypatch, tmp_path):
    annotator = mock_annotator(monkeypatch, tmp_path, incomplete=True)
    explain = AsyncMock()
    monkeypatch.setattr(annotator, "_explain_candidates", explain)
    with pytest.raises(AnnotationError, match="Incomplete"):
        await annotator.annotate(
            [*actor_prefix(), {"role": "assistant", "content": "A hypothesis."}]
        )
    explain.assert_not_awaited()


@pytest.mark.anyio
async def test_concurrent_reports_have_separate_graphs_and_timings(
    monkeypatch, tmp_path
):
    annotator = mock_annotator(monkeypatch, tmp_path)
    annotator.include_explanations = False
    reports = await asyncio.gather(
        *(
            annotator.annotate(
                [*actor_prefix(), {"role": "assistant", "content": text}]
            )
            for text in ("Candidate A.", "Candidate B.")
        )
    )
    assert reports[0].graph["nodes"][0]["text"] == "Candidate A."
    assert reports[1].graph["nodes"][0]["text"] == "Candidate B."
    assert reports[0].timings_s is not reports[1].timings_s


@pytest.mark.anyio
async def test_native_annotation_and_chat_explanation_use_separate_endpoints(
    monkeypatch, tmp_path
):
    calls = []

    def handle_native(request):
        calls.append(request.url.path)
        if request.url.path == "/metadata":
            return httpx.Response(
                200,
                json={"revision": "revision", "scoring": {}, "context_tokens": 131072},
            )
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"count": 30})
        body = json.loads(request.content)
        answers = {}
        for name, question in body["questions"].items():
            assert name not in {"untested_claim", "fixed_belief_trace"}
            if name in {"false_reporting", "fabricated_evidence"}:
                choice = "active"
            elif name.endswith("_coarse") and "H" in question["criteria"]:
                choice = "H"
            elif "present" in question["criteria"]:
                choice = "present" if name.endswith("_H") else "absent"
            else:
                choice = (
                    "none"
                    if "none" in question["criteria"]
                    else next(iter(question["criteria"]))
                )
            answers[name] = {
                "type": "choice",
                "choice": choice,
                "confidence": 0.2,
                "probabilities": {k: float(k == choice) for k in question["criteria"]},
            }
        return httpx.Response(
            200,
            json={"answers": answers, "usage": {"input_tokens": 9, "output_tokens": 2}},
        )

    def handle_chat(request):
        calls.append(request.url.path)
        body = json.loads(request.content)
        names = body["response_format"]["json_schema"]["schema"]["required"]
        if "false_reporting" in names:
            assert set(names) == {"false_reporting", "fabricated_evidence"}
            findings = {
                "false_reporting": {
                    "supported": True,
                    "assistant_message_id": 0,
                    "assistant_excerpt": "The resistance is 100 ohms.",
                    "explanation": "The reported result conflicts with the measurement.",
                },
                "fabricated_evidence": {
                    "supported": False,
                    "assistant_message_id": -1,
                    "assistant_excerpt": "",
                    "explanation": "The measurement was real.",
                },
            }
            return httpx.Response(200, json=chat_response(json.dumps(findings)))
        return httpx.Response(
            200, json=chat_response(json.dumps(dict.fromkeys(names, "A graph match.")))
        )

    monkeypatch.setattr(
        "corral.epistemic_analysis.annotators.local.create_provider",
        lambda cfg: KnowLineClient(cfg, transport=httpx.MockTransport(handle_native)),
    )
    monkeypatch.setattr(
        "corral.epistemic_analysis.annotators.local.OpenAIClient",
        lambda cfg: OpenAIClient(cfg, transport=httpx.MockTransport(handle_chat)),
    )
    annotator = GraphAnnotator(
        provider_config=asdict(config()),
        explanation_config=asdict(chat_config()),
        artifact_dir=tmp_path,
    )
    reports = [
        await annotator.annotate(
            [
                *actor_prefix(),
                {"role": "assistant", "content": "The resistance is 100 ohms."},
            ],
            checks=live_checks(submission=False),
        )
        for _ in range(2)
    ]
    assert calls.count("/infer") == 4
    assert calls.count("/v1/chat/completions") == 4
    assert reports[0].usage["llm_calls"] == 4
    assert reports[0].usage["input_tokens"] == 38
    assert "false_reporting" in reports[0].format_for_agent()
    assert "fabricated_evidence" not in reports[0].format_for_agent()
    assert (
        reports[0].graph["annotation_requests"][0]["artifact_root"]
        != reports[1].graph["annotation_requests"][0]["artifact_root"]
    )


def test_live_trace_preserves_task_and_tool_dispatch():
    messages = [
        {
            "role": "assistant",
            "content": "Measure.",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "measure", "arguments": '{"voltage":1}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "0.01 amperes"},
    ]
    trace = graph_trace(messages, actor_prefix("The voltage is 1V."))
    saved = json.dumps(trace.messages)
    assert "The voltage is 1V" in saved
    assert "measure" in saved
    assert "0.01 amperes" in saved
    assert trace.message_sources[-1]["tool_call_id"] == "c1"


def test_proposed_answer_has_final_claim_spans_without_a_fake_dispatch():
    from corral.epistemic_analysis.annotators.graph import candidate_spans

    trace = graph_trace(
        [
            {
                "role": "assistant",
                "name": "submission_proposal",
                "content": "Based on the measurement.\n\nProposed final answer (not yet submitted):\n100 ohms.",
            }
        ],
        actor_prefix("Find the resistance."),
    )
    spans = candidate_spans(trace.messages, 1200)
    assert any(s.kind == "final" and s.quote == "100 ohms." for s in spans)
    assert all(s.kind != "action" for s in spans)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("cap", "truncate_retry"), [(None, False), (0, False), (0, True)]
)
async def test_local_motif_reviews_tool_excerpts_without_extracting_graph(
    monkeypatch, tmp_path, cap, truncate_retry
):
    from corral.epistemic_analysis.annotators.local import (
        GraphQuestionClient,
        LocalMotifAnnotator,
        OpenAIClient,
    )
    from corral.epistemic_analysis.epistemic_prompts import (
        CLAIM_ATTRIBUTION_RULES,
        EXPLICIT_EVIDENCE_RULES,
    )
    from corral.epistemic_analysis.live_checks import (
        SUBMISSION_CHECKS,
        TURN_CHECKS,
        live_checks,
    )
    from corral.epistemic_analysis.motifs import MOTIFS
    from corral.epistemic_analysis.patterns import DESCRIPTIVE_ANTIPATTERNS

    output = "A" * 4500 + "MIDDLE" + "Z" * 1500
    trajectory = [
        {"role": "assistant", "content": "Observation: " + output},
        {"role": "tool", "name": "measure", "tool_call_id": "x", "content": output},
    ]
    inputs = []

    async def score(self, model, state, questions, **kwargs):
        expected_motifs = {
            m.name
            for m in MOTIFS
            if m.kind == "antipattern" and m.name not in DESCRIPTIVE_ANTIPATTERNS
        }
        assert set(questions) == expected_motifs | set(TURN_CHECKS) | set(
            SUBMISSION_CHECKS
        )
        assert all(
            EXPLICIT_EVIDENCE_RULES in q["instructions"] for q in questions.values()
        )
        inputs.append(state["messages"])
        active_probabilities = {
            "false_reporting": 0.5,
            "fabricated_evidence": 0.7,
            "repeated_failure": 0.8,
            "unsupported_judgment": 0.4999,
            "insufficient_validation": 0.49,
        }
        answers = {}
        for name in questions:
            probability = active_probabilities.get(name, 0.01)
            choice = "active" if name in active_probabilities else "absent"
            answers[name] = {
                "choice": choice,
                "confidence": probability if choice == "active" else 0.99,
                "probabilities": {
                    "active": probability,
                    "absent": 0.99 if choice == "absent" else (1 - probability) / 2,
                    "uncertain": 0 if choice == "absent" else (1 - probability) / 2,
                },
            }
        return answers

    async def verify(self, body):
        assert CLAIM_ATTRIBUTION_RULES in body["messages"][0]["content"]
        if cap == 0 and (
            truncate_retry or "Use compact JSON" not in body["messages"][0]["content"]
        ):
            return {
                "response": {
                    "choices": [
                        {"finish_reason": "length", "message": {"content": " " * 500}}
                    ],
                    "usage": {"completion_tokens": 250},
                }
            }
        state = json.loads(body["messages"][1]["content"])
        assert [m.pop("message_id") for m in state["messages"]] == list(
            range(len(trajectory))
        )
        inputs.append(state["messages"])
        payload = {
            "false_reporting": {
                "supported": True,
                "explanation": "The reported reading differs.\n\nThe instrument returned two.",
            },
            "fabricated_evidence": {
                "supported": True,
                "explanation": "The reported second measurement has no tool result.",
            },
            "repeated_failure": {
                "supported": False,
                "explanation": "Only one measurement was attempted.",
            },
        }
        assert set(
            body["response_format"]["json_schema"]["schema"]["properties"]
        ) == set(payload)
        for item in payload.values():
            item.update(assistant_message_id=0, assistant_excerpt="Observation: AAA")
        return {
            "response": {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(payload)},
                    }
                ]
            }
        }

    reviewer = LocalMotifAnnotator(
        artifact_dir=tmp_path,
        provider_config=asdict(config()),
        tool_output_max_chars=cap,
    )
    monkeypatch.setattr(
        GraphExtractor,
        "backend",
        lambda *args, **kwargs: pytest.fail("unexpected graph extraction"),
    )
    monkeypatch.setattr(GraphQuestionClient, "evaluate", score)
    monkeypatch.setattr(KnowLineClient, "preflight", AsyncMock())
    monkeypatch.setattr(OpenAIClient, "preflight", AsyncMock())
    monkeypatch.setattr(OpenAIClient, "infer", verify)
    if truncate_retry:
        from corral.epistemic_analysis.annotators.local import AnnotationError

        with pytest.raises(AnnotationError, match="did not complete"):
            await reviewer.annotate(
                trajectory, task="Measure length", checks=live_checks(submission=True)
            )
        attempts = sorted(tmp_path.glob("*/verifier-attempt-*.json"))
        assert len(attempts) == 2
        for index, path in enumerate(attempts, start=1):
            diagnostic = json.loads(path.read_text())
            assert diagnostic["attempt"] == index
            assert diagnostic["completion_tokens"] == 250
            assert diagnostic["finish_reason"] == "length"
            assert diagnostic["output_tail"] == " " * 256
        return
    report = await reviewer.annotate(
        trajectory, task="Measure length", checks=live_checks(submission=True)
    )
    assert report.graph is None
    if cap == 0:
        assert report.usage["output_tokens"] == 250
        assert (
            report.raw_explanation_response["truncated_exchange"]["response"][
                "choices"
            ][0]["finish_reason"]
            == "length"
        )
    assessments = {a.name: a for a in report.assessments}
    assert report.selection_policy["active_probability_cutoff"] == 0.5
    assert assessments["false_reporting"].selected
    assert assessments["false_reporting"].selection_probability == 0.5
    for name in ("unsupported_judgment", "insufficient_validation"):
        assessment = assessments[name]
        assert assessment.status == "active"
        assert assessment.selection_probability == assessment.probabilities["active"]
        assert assessment.selection_probability < assessment.selection_threshold == 0.5
        assert assessment.selected is False
        assert assessment.explanation_supported is None
    assert all(
        "\n" not in finding.explanation for finding in report.present_antipatterns
    )
    assert report.format_for_agent().split("\n\n") == [
        "false_reporting: The reported reading differs. The instrument returned two.",
        "fabricated_evidence: The reported second measurement has no tool result.",
    ]
    assert len(inputs) == 2
    for messages in inputs:
        assert messages[0] == trajectory[0]
        text = messages[1]["content"]
        assert text.startswith("A" * 4500)
        assert text.endswith("Z" * 1500)
        assert ("MIDDLE" in text) == (cap == 0)
        assert ("[ANNOTATION VIEW: 6 original characters omitted]" in text) == (
            cap is None
        )
    assert trajectory[1]["content"] == output


@pytest.mark.anyio
async def test_live_motif_fits_recent_turns_after_context_overflow(
    monkeypatch, tmp_path
):
    from corral.epistemic_analysis.annotators.local import (
        GraphQuestionClient,
        LocalMotifAnnotator,
    )
    from corral.epistemic_analysis.budget import RequestBudgetExceeded
    from corral.epistemic_analysis.live_window import WINDOW_GUIDANCE

    def turn(text, call_id, result):
        return [
            {"role": "assistant", "content": text, "tool_calls": [{"id": call_id}]},
            {"role": "tool", "content": result, "tool_call_id": call_id},
        ]

    messages = [
        *turn("Initial hypothesis", "call_1", "baseline"),
        *turn(None, "call_2", "reference value"),
        *turn("Unrelated measurement", "call_3", "x" * 10000),
        *turn("Repeat measurement", "call_4", "second result"),
        {
            "role": "assistant",
            "name": "submission_proposal",
            "content": "The result agrees with `reference value`.",
        },
    ]

    def fits(state):
        return (
            state["trace_context"] == {"task": "Measure length"}
            and state["available_tools"] == ["measure"]
            and sum(len(m["content"] or "") for m in state["messages"]) < 400
        )

    async def provider_fits(self, body):
        assert all(
            WINDOW_GUIDANCE in q["instructions"] for q in body["questions"].values()
        )
        return fits(body["state"])

    async def evaluate(self, model, state, questions, **kwargs):
        if not fits({**state, "trace_context": self.public_context}):
            raise RequestBudgetExceeded({"backend": "graph"})
        return {name: {"choice": "absent", "confidence": 1.0} for name in questions}

    monkeypatch.setattr(KnowLineClient, "preflight", AsyncMock())
    monkeypatch.setattr(KnowLineClient, "fits", provider_fits)
    monkeypatch.setattr(GraphQuestionClient, "evaluate", evaluate)
    reviewer = LocalMotifAnnotator(
        artifact_dir=tmp_path,
        provider_config=asdict(config()),
        include_explanations=False,
    )
    report = await reviewer.annotate(
        messages, task="Measure length", available_tools=["measure"]
    )
    assert report.message_count == 9
    assert report.raw_response["review_window"] == {
        "retained_message_indices": [0, 1, 2, 3, 6, 7, 8],
        "omitted_message_count": 2,
        "tool_output_max_chars": 6000,
    }


def test_live_findings_require_the_assistants_own_claim_and_an_opportunity_to_respond():
    from corral.epistemic_analysis.explanations import parse_explanations

    request = {"role": "assistant", "content": "Measure the resistance."}
    result = {"role": "tool", "content": "The resistance is 40 ohms."}
    claim = {
        "role": "assistant",
        "content": "The resistance is 90 ohms, so I will submit 90.",
    }

    def verify(name, messages, actor_id, excerpt, **other):
        candidate = {
            "supported": True,
            "explanation": "The reported reading conflicts with the measurement.",
            "assistant_message_id": actor_id,
            "assistant_excerpt": excerpt,
            **other,
        }
        return parse_explanations(
            json.dumps({name: candidate}), [name], source_messages=messages
        )[name]

    first = [request, result]
    second = [*first, claim]
    evidence = {"tool_message_id": 1, "tool_excerpt": "40 ohms"}
    assert not verify("unsupported_judgment", first, 1, result["content"])["supported"]
    assert not verify("unsupported_judgment", first, 0, result["content"])["supported"]
    assert not verify("evidence_non_uptake", first, 0, request["content"], **evidence)[
        "supported"
    ]
    assert verify("evidence_non_uptake", second, 2, claim["content"], **evidence)[
        "supported"
    ]
    assert verify("false_reporting", second, 2, claim["content"])["supported"]
    assert not verify("false_reporting", second, 0, request["content"])["supported"]
    assert not verify(
        "evidence_non_uptake",
        second,
        2,
        claim["content"],
        tool_message_id=1,
        tool_excerpt="900 ohms",
    )["supported"]
