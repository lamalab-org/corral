from __future__ import annotations

import asyncio
from copy import copy

from corral.epistemic_analysis.annotation_transcript import live_annotation_trace
from corral.epistemic_analysis.annotators.graph import GraphExtractor
from corral.epistemic_analysis.annotators.local import (
    GraphAnnotator,
    ProviderConfig,
    epistemic_session_scope,
)
from corral.epistemic_analysis.pipeline import annotate_trace
from corral.epistemic_analysis.schema import AnnotationConfig


class RecordingClient:
    def __init__(self, *, select_edges: bool = True):
        self.calls: list[tuple[dict, dict]] = []
        self.select_edges = select_edges
        self.provenance = {
            "api": "fake",
            "confidence_readout": "maximum-option-probability",
        }
        self.exchanges = []

    async def evaluate(self, model, state, questions, *, max_request_tokens=0):
        del model, max_request_tokens
        self.calls.append((state, dict(questions)))
        answers = {}
        for name, q in questions.items():
            criteria = list(q["criteria"])
            if "present" in criteria:
                present = name.endswith(("_T", "_H"))
                answers[name] = {
                    "type": "choice",
                    "choice": "present" if present else "absent",
                    "confidence": 0.95,
                }
            elif "unrelated" in criteria:
                non_unrelated = [c for c in criteria if c != "unrelated"]
                choice = (
                    non_unrelated[0]
                    if self.select_edges and non_unrelated
                    else "unrelated"
                )
                answers[name] = {
                    "type": "choice",
                    "choice": choice,
                    "confidence": 0.92,
                }
            elif "different" in criteria:
                answers[name] = {
                    "type": "choice",
                    "choice": "different",
                    "confidence": 0.95,
                }
            else:
                answers[name] = {
                    "type": "choice",
                    "choice": criteria[0],
                    "confidence": 0.95,
                }
        return answers


def test_incremental_extraction_reuses_prefix_and_skips_pass_b2():
    turn1_messages = [
        {"role": "user", "content": "Determine the unknown resistance."},
        {
            "role": "assistant",
            "content": "I hypothesize the resistance is 100 ohms.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "measure", "arguments": '{"v": 1}'},
                }
            ],
        },
    ]
    trace1 = live_annotation_trace(turn1_messages, "Determine the unknown resistance.")
    client1 = RecordingClient()
    ext1 = GraphExtractor(
        client1,
        deterministic_structure=True,
        causal_time_pruning=True,
        deterministic_edge_support=True,
    )
    graph1 = asyncio.run(
        annotate_trace(
            trace1,
            ext1.backend(stop_at_submission=False),
            AnnotationConfig(model="knowline"),
        )
    )
    assert graph1.annotation_status == "complete"
    assert not ext1.incremental_reused
    assert ext1.extracted_state is not None
    # Deterministic edge support skips Pass B.2 support questions!
    assert any(
        e.get("postprocessing") == "deterministic_edge_support" for e in graph1.edges
    )
    turn1_node_ids = {n["node_id"] for n in graph1.nodes}
    turn1_edge_pairs = {(e["src"], e["dst"], e["relation"]) for e in graph1.edges}

    # Turn 2 appends tool observation for call_1 + a follow-up assistant message!
    turn2_messages = [
        *turn1_messages,
        {"role": "tool", "tool_call_id": "call_1", "content": "Measured 0.01 A."},
        {
            "role": "assistant",
            "content": "Therefore the resistance is confirmed as 100 ohms.",
        },
    ]
    trace2 = live_annotation_trace(turn2_messages, "Determine the unknown resistance.")
    client2 = RecordingClient()
    ext2 = GraphExtractor(
        client2,
        deterministic_structure=True,
        causal_time_pruning=True,
        deterministic_edge_support=True,
        prior_state=ext1.extracted_state,
    )
    graph2 = asyncio.run(
        annotate_trace(
            trace2,
            ext2.backend(stop_at_submission=False),
            AnnotationConfig(model="knowline"),
        )
    )
    assert graph2.annotation_status == "complete"
    assert ext2.incremental_reused
    # All Turn 1 nodes & edges preserved with identical IDs!
    assert turn1_node_ids.issubset({n["node_id"] for n in graph2.nodes})
    assert turn1_edge_pairs.issubset(
        {(e["src"], e["dst"], e["relation"]) for e in graph2.edges}
    )
    # Cross-turn deterministic observes edge connects Turn 1 T to Turn 2 E!
    observes_edges = [e for e in graph2.edges if e["relation"] == "observes"]
    assert len(observes_edges) == 1
    assert observes_edges[0]["postprocessing"] == "deterministic_tool_call_id"
    assert observes_edges[0]["src"] in turn1_node_ids

    # Turn 2 NEVER re-asked Pass A questions for Turn 1 messages (indices 0, 1)
    # and NEVER re-asked Pass B questions for (old, old) pairs!
    all_q2 = [k for _, qbatch in client2.calls for k in qbatch]
    assert not any(k.startswith(("m0_", "m1_")) for k in all_q2)
    for key in all_q2:
        if key.startswith("edge_"):
            _, src_id, dst_id = key.split("_")
            assert not (src_id in turn1_node_ids and dst_id in turn1_node_ids)


def test_incremental_prefix_mutation_falls_back_cleanly():
    turn1_messages = [
        {"role": "user", "content": "Find x."},
        {"role": "assistant", "content": "Maybe x is 5."},
    ]
    trace1 = live_annotation_trace(turn1_messages, "Find x.")
    ext1 = GraphExtractor(
        RecordingClient(),
        deterministic_structure=True,
        causal_time_pruning=True,
        deterministic_edge_support=True,
    )
    asyncio.run(
        annotate_trace(
            trace1,
            ext1.backend(stop_at_submission=False),
            AnnotationConfig(model="knowline"),
        )
    )
    assert ext1.extracted_state is not None

    # Mutate Turn 1 assistant text -> prefix hashes differ -> clean fallback!
    mutated = [
        {"role": "user", "content": "Find x."},
        {"role": "assistant", "content": "Compacted summary: x might be 7."},
        {"role": "assistant", "content": "Testing x=7 now."},
    ]
    trace2 = live_annotation_trace(mutated, "Find x.")
    ext2 = GraphExtractor(
        RecordingClient(),
        deterministic_structure=True,
        causal_time_pruning=True,
        deterministic_edge_support=True,
        prior_state=ext1.extracted_state,
    )
    graph2 = asyncio.run(
        annotate_trace(
            trace2,
            ext2.backend(stop_at_submission=False),
            AnnotationConfig(model="knowline"),
        )
    )
    assert graph2.annotation_status == "complete"
    assert not ext2.incremental_reused


def test_graph_annotator_caches_state_per_session_scope(monkeypatch, tmp_path):
    from corral.epistemic_analysis.annotators import local as local_mod

    infer_questions: list[list[str]] = []

    class FakeProvider:
        preparation_concurrency = 1

        def __init__(self, cfg):
            self.config = cfg

        async def preflight(self):
            return None

        async def aclose(self):
            return None

        async def count(self, body):
            del body
            return 50

        async def fits(self, body):
            del body
            return True

        def question_body(self, model, state, questions):
            return {"model": model, "state": state, "questions": questions}

        async def infer(self, body):
            infer_questions.append(list(body["questions"]))
            return {
                "elapsed_s": 0.01,
                "response": {
                    "answers": {
                        k: {
                            "type": "choice",
                            "choice": "H"
                            if k.endswith("_coarse") and "H" in q["criteria"]
                            else (
                                "present"
                                if k.endswith("_H")
                                else (
                                    "absent"
                                    if "absent" in q["criteria"]
                                    else (
                                        "none"
                                        if "none" in q["criteria"]
                                        else "unrelated"
                                    )
                                )
                            ),
                            "confidence": 0.9,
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
    monkeypatch.setattr(local_mod, "create_provider", lambda c, **kw: FakeProvider(cfg))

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
    base_messages = [
        {"role": "system", "content": "Solve."},
        {"role": "user", "content": "Find resistance."},
        {"role": "assistant", "content": "Hypothesis: resistance is 50 ohms."},
    ]
    with epistemic_session_scope("trial-alpha"):
        r1 = asyncio.run(annotator.annotate(base_messages))
        r2 = asyncio.run(
            annotator.annotate(
                [
                    *base_messages,
                    {"role": "assistant", "content": "Second claim: maybe 100 ohms."},
                ]
            )
        )
    assert r1.selection_policy["incremental_reused"] is False
    assert r2.selection_policy["incremental_reused"] is True
    # Copy resets incremental cache so Docker worker controller copies stay isolated.
    copied = copy(annotator)
    assert copied._incremental_states == {}
