from __future__ import annotations

import asyncio
import json

from corral.epistemic_analysis.annotation_transcript import live_annotation_trace
from corral.epistemic_analysis.annotators.graph import GraphExtractor
from corral.epistemic_analysis.annotators.local import GraphAnnotator
from corral.epistemic_analysis.explanations import explain_patterns
from corral.epistemic_analysis.motifs import MOTIFS
from corral.epistemic_analysis.ontology import relation_allowed
from corral.epistemic_analysis.patterns import (
    AP_EVIDENCE_NON_UPTAKE,
    AP_UNTESTED_CLAIM,
    antipattern_witnesses,
)
from corral.epistemic_analysis.pipeline import annotate_trace
from corral.epistemic_analysis.schema import AnnotationConfig


class RecordingQuestionClient:
    """Fake GraphQuestionClient recording every question batch."""

    def __init__(self, resolver=None):
        self.calls: list[tuple[dict, dict]] = []
        self.resolver = resolver
        self.provenance = {
            "api": "fake",
            "confidence_readout": "maximum-option-probability",
        }
        self.exchanges = []

    async def evaluate(self, model, state, questions, *, max_request_tokens=0):
        del model, max_request_tokens
        self.calls.append((state, dict(questions)))
        answers = {}
        for name, question in questions.items():
            if self.resolver is not None:
                answers[name] = self.resolver(name, question, state)
                continue
            criteria = list(question["criteria"])
            if "present" in criteria:
                # Mark actions as T (not N) and prose as H.
                present = name.endswith(("_T", "_H"))
                answers[name] = {
                    "type": "choice",
                    "choice": "present" if present else "absent",
                    "confidence": 0.95,
                }
            elif "none" in criteria:
                answers[name] = {
                    "type": "choice",
                    "choice": "none",
                    "confidence": 0.95,
                }
            else:
                answers[name] = {
                    "type": "choice",
                    "choice": criteria[0],
                    "confidence": 0.95,
                }
        return answers


def _make_trace(messages):
    return live_annotation_trace(messages, "Find the resistance.")


def test_causal_time_pruning_preserves_backward_evidence_to_hypothesis():
    h_early = {"node_id": "n1", "type": "H", "time": 1}
    h_late = {"node_id": "n2", "type": "H", "time": 4}
    t_mid = {"node_id": "n3", "type": "T", "time": 2}
    e_late = {"node_id": "n4", "type": "E", "time": 3}
    j_early = {"node_id": "n5", "type": "J", "time": 1}

    # Backward forward-causal relations are pruned when causal_time_pruning=True.
    assert relation_allowed("observes", t_mid, e_late, causal_time_pruning=True)
    assert not relation_allowed(
        "observes", {"type": "T", "time": 5}, e_late, causal_time_pruning=True
    )
    assert relation_allowed("updates_to", h_early, h_late, causal_time_pruning=True)
    assert not relation_allowed("updates_to", h_late, h_early, causal_time_pruning=True)
    assert not relation_allowed("informs", e_late, j_early, causal_time_pruning=True)
    assert not relation_allowed("tests", h_late, t_mid, causal_time_pruning=True)
    assert not relation_allowed("tests", t_mid, h_late, causal_time_pruning=True)

    # Backward E -> H (contradicts and informs) MUST remain allowed!
    assert relation_allowed("contradicts", e_late, h_early, causal_time_pruning=True)
    assert relation_allowed("informs", e_late, h_early, causal_time_pruning=True)

    # Default (offline) leaves backward relations untouched for backward compatibility.
    assert relation_allowed("updates_to", h_late, h_early)
    assert relation_allowed("informs", e_late, j_early)


def test_deterministic_structure_skips_observation_submission_and_observes_llm():
    messages = [
        {"role": "user", "content": "Find the resistance."},
        {
            "role": "assistant",
            "content": "Let me measure the current.",
            "tool_calls": [
                {
                    "id": "call_measure_1",
                    "type": "function",
                    "function": {"name": "measure", "arguments": '{"voltage": 1}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_measure_1",
            "content": "0.01 amperes",
        },
        {
            "role": "assistant",
            "content": "Submitting the final resistance.",
            "tool_calls": [
                {
                    "id": "call_submit_1",
                    "type": "function",
                    "function": {
                        "name": "submit_answer",
                        "arguments": '{"answer": "100 ohms"}',
                    },
                }
            ],
        },
    ]
    trace = _make_trace(messages)
    client = RecordingQuestionClient()
    extractor = GraphExtractor(
        client, deterministic_structure=True, causal_time_pruning=True
    )
    graph = asyncio.run(
        annotate_trace(
            trace,
            extractor.backend(stop_at_submission=False),
            AnnotationConfig(model="knowline"),
        )
    )

    assert graph.annotation_status == "complete"
    node_types = [n["type"] for n in graph.nodes]
    assert "E" in node_types
    assert "T" in node_types
    assert "F" in node_types

    # Deterministic observes edge created via tool_call_id!
    observes_edges = [e for e in graph.edges if e["relation"] == "observes"]
    assert len(observes_edges) == 1
    assert observes_edges[0]["postprocessing"] == "deterministic_tool_call_id"

    # Verify zero LLM questions asked for observation E, submit_answer F/N, or (T, E) observes.
    all_question_keys = [key for _, qbatch in client.calls for key in qbatch]
    obs_idx = next(
        i
        for i, m in enumerate(graph.messages)
        if "0.01 amperes" in m.get("content", "")
    )
    assert not any(k.startswith(f"m{obs_idx}_") for k in all_question_keys)
    submit_idx = next(
        i
        for i, m in enumerate(graph.messages)
        if "submit_answer" in m.get("content", "")
    )
    submit_fn_keys = [
        k
        for k in all_question_keys
        if k.startswith(f"m{submit_idx}_") and k.endswith(("_F", "_N"))
    ]
    assert not submit_fn_keys
    # (T, E) edge question must be skipped since tool_call_id matched deterministically
    t_id = observes_edges[0]["src"]
    e_id = observes_edges[0]["dst"]
    assert f"edge_{t_id}_{e_id}" not in all_question_keys


def test_antipattern_witnesses_and_explain_patterns_payload():
    nodes = [
        {"node_id": "n1", "type": "H", "time": 1, "text": "Resistance is 100 ohms."},
        {"node_id": "n2", "type": "E", "time": 2, "text": "Measured 0.02 amperes."},
        {"node_id": "n3", "type": "E", "time": 3, "text": "The first reading drifted."},
        {"node_id": "n4", "type": "T", "time": 4, "text": "Repeat the measurement."},
        {
            "node_id": "n5",
            "type": "E",
            "time": 5,
            "text": "File copied.",
            "neutral_tool_call_id": "copy",
        },
    ]
    edges = [{"src": "n3", "dst": "n4", "relation": "informs"}]
    witnesses = antipattern_witnesses(
        nodes, edges, names={AP_UNTESTED_CLAIM, AP_EVIDENCE_NON_UPTAKE}
    )
    assert witnesses[AP_UNTESTED_CLAIM][0]["node_id"] == "n1"
    assert [node["node_id"] for node in witnesses[AP_EVIDENCE_NON_UPTAKE]] == ["n2"]

    captured_payload = {}

    class FakeProvider:
        def chat_body(self, system_prompt, payload, response_format=None):
            del system_prompt, response_format
            captured_payload.update(payload)
            return {"payload": payload}

        async def infer(self, body):
            del body
            return {
                "response": {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(
                                    {AP_UNTESTED_CLAIM: "Claim n1 was never tested."}
                                )
                            },
                        }
                    ]
                }
            }

        @staticmethod
        def text(response):
            return response["choices"][0]["message"]["content"]

    motif = next(m for m in MOTIFS if m.name == AP_UNTESTED_CLAIM)
    explanations, _ = asyncio.run(
        explain_patterns(
            FakeProvider(),
            motifs=[motif],
            graph={"pattern_counts": {AP_UNTESTED_CLAIM: 1}, "witnesses": witnesses},
            trajectory=[{"role": "assistant", "content": "Resistance is 100 ohms."}],
            task="Find the resistance.",
        )
    )
    assert explanations[AP_UNTESTED_CLAIM] == "Claim n1 was never tested."
    assert captured_payload["graph"]["witnesses"] == witnesses


def test_graph_annotator_runs_live_checks_concurrently_with_graph(
    monkeypatch, tmp_path
):
    from corral.epistemic_analysis.annotators import local as local_mod
    from corral.epistemic_analysis.annotators.local import ProviderConfig
    from corral.epistemic_analysis.live_checks import live_checks

    active_tasks = 0
    max_concurrent = 0

    class BarrierProvider:
        preparation_concurrency = 1

        def __init__(self, cfg):
            self.config = cfg

        async def preflight(self):
            return None

        async def aclose(self):
            return None

        async def count(self, body):
            del body
            return 100

        async def fits(self, body):
            del body
            return True

        def question_body(self, model, state, questions):
            return {"model": model, "state": state, "questions": questions}

        async def infer(self, body):
            nonlocal active_tasks, max_concurrent
            active_tasks += 1
            max_concurrent = max(max_concurrent, active_tasks)
            await asyncio.sleep(0.05)
            active_tasks -= 1
            return {
                "elapsed_s": 0.05,
                "response": {
                    "answers": {
                        k: {
                            "type": "choice",
                            "choice": "absent" if "absent" in q["criteria"] else "none",
                            "confidence": 0.9,
                            "probabilities": {"active": 0.1, "absent": 0.9}
                            if "active" in q["criteria"]
                            else {},
                        }
                        for k, q in body["questions"].items()
                    },
                    "usage": {"input_tokens": 10, "output_tokens": 2},
                },
            }

        def answers(self, response, questions):
            del questions
            return response["answers"]

    cfg = ProviderConfig(
        provider="knowline",
        model="knowline",
        endpoint="http://mock/infer",
        token_endpoint="http://mock/tokenize",
        metadata_endpoint="http://mock/metadata",
    )
    provider = BarrierProvider(cfg)
    monkeypatch.setattr(local_mod, "create_provider", lambda cfg, **kw: provider)

    annotator = GraphAnnotator(
        provider_config={
            "provider": "knowline",
            "model": "knowline",
            "endpoint": "http://mock/infer",
            "token_endpoint": "http://mock/tokenize",
            "metadata_endpoint": "http://mock/metadata",
        },
        artifact_dir=tmp_path,
        include_explanations=False,
    )
    report = asyncio.run(
        annotator.annotate(
            [
                {"role": "system", "content": "Solve."},
                {"role": "user", "content": "Find x."},
                {"role": "assistant", "content": "Maybe x is 5."},
            ],
            checks=live_checks(submission=False),
        )
    )
    assert report.usage["llm_calls"] == 2
    assert max_concurrent == 2
