from __future__ import annotations

import asyncio

from corral.agents.epistemic import EpistemicAgent
from corral.epistemic_analysis.annotation_transcript import live_annotation_trace
from corral.epistemic_analysis.annotators.graph import GraphExtractor
from corral.epistemic_analysis.annotators.local import (
    GraphAnnotator,
    LocalMotifAnnotator,
    ProviderConfig,
)
from corral.epistemic_analysis.patterns import AP_EVIDENCE_NON_UPTAKE
from corral.epistemic_analysis.pipeline import annotate_trace
from corral.epistemic_analysis.schema import AnnotationConfig


class MultiChoiceRecordingClient:
    def __init__(self, resolver):
        self.resolver = resolver
        self.calls: list[tuple[dict, dict]] = []
        self.provenance = {
            "api": "fake",
            "confidence_readout": "maximum-option-probability",
        }
        self.exchanges = []

    async def evaluate(self, model, state, questions, *, max_request_tokens=0):
        del model, max_request_tokens
        self.calls.append((state, dict(questions)))
        return {name: self.resolver(name, q, state) for name, q in questions.items()}


def test_coarse_to_fine_pass_a_and_multi_fallback():
    messages = [
        {"role": "user", "content": "Determine the catalyst."},
        {
            "role": "assistant",
            "content": "The spectrum rules out copper and suggests palladium.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "measure_xps", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "Pd 3d peak at 335 eV"},
    ]
    trace = live_annotation_trace(messages, "Determine the catalyst.")

    def resolve(name, q, _state):
        criteria = list(q["criteria"])
        if name.endswith("_coarse"):
            if "T" in criteria and "N" in criteria and "none" not in criteria:
                return {"type": "choice", "choice": "T", "confidence": 0.95}
            # Trigger multi-label fallback on the prose span!
            return {"type": "choice", "choice": "multi", "confidence": 0.9}
        if "present" in criteria:
            present = name.endswith(("_H", "_J"))
            return {
                "type": "choice",
                "choice": "present" if present else "absent",
                "confidence": 0.92,
            }
        if "none" in criteria:
            return {"type": "choice", "choice": "none", "confidence": 0.9}
        return {"type": "choice", "choice": criteria[0], "confidence": 0.9}

    client = MultiChoiceRecordingClient(resolve)
    ext = GraphExtractor(
        client,
        deterministic_structure=True,
        causal_time_pruning=True,
        deterministic_edge_support=True,
        multichoice_retrieval=True,
    )
    graph = asyncio.run(
        annotate_trace(
            trace,
            ext.backend(stop_at_submission=False),
            AnnotationConfig(model="knowline"),
        )
    )
    assert graph.annotation_status == "complete"
    types = {n["type"] for n in graph.nodes}
    assert {"H", "J", "T", "E"}.issubset(types)
    # First call asked only coarse questions (1 for prose, 1 for action, 0 for observation E)
    first_batch_keys = list(client.calls[0][1])
    coarse_keys = [k for k in first_batch_keys if k.endswith("_coarse")]
    assert len(coarse_keys) == 2
    # Second call ran binary follow-up ONLY for the prose span that returned "multi"
    followup_keys = list(client.calls[1][1])
    assert all(k.endswith(("_H", "_T", "_J", "_C")) for k in followup_keys)


def test_multichoice_edge_retrieval_extracts_multiple_parents_from_probabilities():
    messages = [
        {"role": "user", "content": "Identify the metal."},
        {
            "role": "assistant",
            "content": "Testing sample 1.",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "test1", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "Result 1: magnetic"},
        {
            "role": "assistant",
            "content": "Testing sample 2.",
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "test2", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "Result 2: density 7.87"},
        {
            "role": "assistant",
            "content": "Both magnetism and density together indicate iron.",
        },
    ]
    trace = live_annotation_trace(messages, "Identify the metal.")

    def resolve(name, q, state):
        criteria = list(q["criteria"])
        if name.endswith("_coarse"):
            if "none" not in criteria:
                return {"type": "choice", "choice": "T", "confidence": 0.95}
            cand_key = name.removesuffix("_coarse")
            quote = state.get("candidates", {}).get(cand_key, {}).get("quote", "")
            if "magnetism" in quote:
                return {"type": "choice", "choice": "J", "confidence": 0.95}
            return {"type": "choice", "choice": "none", "confidence": 0.95}
        if "absent" in criteria:
            return {"type": "choice", "choice": "absent", "confidence": 0.95}
        if name.startswith("mc_incoming_informs_"):
            cands = [c for c in criteria if c != "none"]
            if len(cands) == 1:
                return {"type": "choice", "choice": cands[0], "confidence": 0.95}
            if len(cands) >= 2:
                probs = dict.fromkeys(criteria, 0.0)
                probs[cands[0]] = 0.48
                probs[cands[1]] = 0.44
                probs["none"] = 0.08
                return {
                    "type": "choice",
                    "choice": cands[0],
                    "confidence": 0.48,
                    "probabilities": probs,
                }
        if "none" in criteria:
            return {
                "type": "choice",
                "choice": "none",
                "confidence": 0.95,
                "probabilities": {c: (0.95 if c == "none" else 0.0) for c in criteria},
            }
        return {"type": "choice", "choice": criteria[0], "confidence": 0.95}

    client = MultiChoiceRecordingClient(resolve)
    ext = GraphExtractor(
        client,
        deterministic_structure=True,
        causal_time_pruning=True,
        deterministic_edge_support=True,
        multichoice_retrieval=True,
    )
    graph = asyncio.run(
        annotate_trace(
            trace,
            ext.backend(stop_at_submission=False),
            AnnotationConfig(model="knowline"),
        )
    )
    assert graph.annotation_status == "complete"
    nodes = {node["node_id"]: node for node in graph.nodes}
    informs = [edge for edge in graph.edges if edge["relation"] == "informs"]
    assert sum(nodes[edge["dst"]]["type"] == "J" for edge in informs) == 2
    informs_to_test = [edge for edge in informs if nodes[edge["dst"]]["type"] == "T"]
    assert len(informs_to_test) == 1
    (edge,) = informs_to_test
    assert nodes[edge["src"]]["type"] == "E"
    assert nodes[edge["src"]]["time"] < nodes[edge["dst"]]["time"]


def test_trailing_observation_grace_prevents_false_midturn_non_uptake(
    monkeypatch, tmp_path
):
    from corral.epistemic_analysis.annotators import local as local_mod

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
            answers = {}
            for k, q in body["questions"].items():
                criteria = list(q["criteria"])
                if k.endswith("_coarse"):
                    choice = "T" if "none" not in criteria else "none"
                elif "absent" in criteria:
                    choice = "absent"
                elif "none" in criteria:
                    choice = "none"
                else:
                    choice = criteria[0]
                answers[k] = {"type": "choice", "choice": choice, "confidence": 0.95}
            return {
                "elapsed_s": 0.01,
                "response": {
                    "answers": answers,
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

    # Fresh tool observation at the very end -> assistant hasn't had a turn yet -> no non-uptake!
    midturn_msgs = [
        {"role": "system", "content": "Solve."},
        {"role": "user", "content": "Measure voltage."},
        {
            "role": "assistant",
            "content": "Measuring now.",
            "tool_calls": [
                {
                    "id": "call_v",
                    "type": "function",
                    "function": {"name": "measure", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_v", "content": "5.0 V"},
    ]
    r_mid = asyncio.run(annotator.annotate(midturn_msgs))
    assert r_mid.raw_response["pattern_counts"][AP_EVIDENCE_NON_UPTAKE] == 0
    assert r_mid.selection_policy["multichoice_retrieval"] is True

    # Once the assistant speaks AFTER the observation without using it -> non-uptake fires!
    ignored_msgs = [
        *midturn_msgs,
        {"role": "assistant", "content": "Moving on without mentioning that result."},
    ]
    r_after = asyncio.run(annotator.annotate(ignored_msgs))
    assert r_after.raw_response["pattern_counts"][AP_EVIDENCE_NON_UPTAKE] == 1


def test_iia_odds_ratio_extracts_four_equal_parents_without_softmax_dilution():
    ext = GraphExtractor(None, multichoice_retrieval=True, min_confidence=0.6)
    # Four equally true parents each get 0.24 (< 0.25 naive cutoff!), none=0.04:
    # Under Luce/IIA pairwise odds: 0.24 / (0.24 + 0.04) = 0.857 >= 0.60 -> ALL 4 selected!
    chosen = ext._select_multichoice_targets(
        {
            "choice": "N1",
            "confidence": 0.24,
            "probabilities": {
                "N1": 0.24,
                "N2": 0.24,
                "N3": 0.24,
                "N4": 0.24,
                "N5": 0.0,
                "none": 0.04,
            },
        },
        ["N1", "N2", "N3", "N4", "N5"],
    )
    assert chosen == ["N1", "N2", "N3", "N4"]

    # When none dominates (0.85), no candidate passes IIA odds (0.10 / 0.95 = 0.105 < 0.60).
    none_chosen = ext._select_multichoice_targets(
        {
            "choice": "none",
            "confidence": 0.85,
            "probabilities": {"N1": 0.10, "N2": 0.05, "none": 0.85},
        },
        ["N1", "N2"],
    )
    assert none_chosen == []


def test_coarse_pass_a_auto_triggers_followup_on_strong_secondary_label():
    messages = [
        {"role": "user", "content": "Identify the mechanism."},
        {
            "role": "assistant",
            "content": "The peak shift proves oxidation and implies catalyst B is active.",
        },
    ]
    trace = live_annotation_trace(messages, "Identify the mechanism.")

    def resolve(name, q, _state):
        criteria = list(q["criteria"])
        if name.endswith("_coarse"):
            # Model picked single label "H" (NOT "multi"), but "J" also has strong IIA odds vs none!
            probs = dict.fromkeys(criteria, 0.0)
            probs["H"] = 0.55
            probs["J"] = 0.38
            probs["none"] = 0.05
            probs["multi"] = 0.02
            return {
                "type": "choice",
                "choice": "H",
                "confidence": 0.55,
                "probabilities": probs,
            }
        if "present" in criteria:
            present = name.endswith(("_H", "_J"))
            return {
                "type": "choice",
                "choice": "present" if present else "absent",
                "confidence": 0.92,
            }
        if "none" in criteria:
            return {"type": "choice", "choice": "none", "confidence": 0.95}
        return {"type": "choice", "choice": criteria[0], "confidence": 0.95}

    client = MultiChoiceRecordingClient(resolve)
    ext = GraphExtractor(
        client,
        deterministic_structure=True,
        causal_time_pruning=True,
        deterministic_edge_support=True,
        multichoice_retrieval=True,
    )
    graph = asyncio.run(
        annotate_trace(
            trace,
            ext.backend(stop_at_submission=False),
            AnnotationConfig(model="knowline"),
        )
    )
    assert {"H", "J"}.issubset({n["type"] for n in graph.nodes})


def test_default_epistemic_backend_is_graph_with_motif_opt_in():
    default_agent = EpistemicAgent(model="openai/test")
    assert isinstance(default_agent.annotator, GraphAnnotator)
    assert default_agent.annotator.incremental is True
    assert default_agent.annotator.extraction == "generative-short"
    assert not default_agent.annotator.multichoice_retrieval

    choices_agent = EpistemicAgent(
        model="openai/test", epistemic_graph_config={"multichoice_retrieval": True}
    )
    assert choices_agent.annotator.extraction == "choices"
    assert choices_agent.annotator.multichoice_retrieval

    legacy_agent = EpistemicAgent(model="openai/test", epistemic_backend="motif")
    assert isinstance(legacy_agent.annotator, LocalMotifAnnotator)
