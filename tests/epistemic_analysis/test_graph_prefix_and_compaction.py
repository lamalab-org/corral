"""Unit tests for PR 7: graph prefix-cache key ordering, Pass B compaction, and cap propagation."""

from __future__ import annotations

import json
from dataclasses import asdict

import pytest
from tests.epistemic_analysis.test_knowline_graph import config
from tests.epistemic_analysis.test_shared_client import chat_config

from corral.agents.epistemic import EpistemicAgent
from corral.epistemic_analysis.annotators.graph import (
    GraphExtractor,
    _compact_observation_text,
    window_state,
)
from corral.epistemic_analysis.annotators.local import (
    GraphAnnotator,
    OpenAIClient,
)
from corral.epistemic_analysis.context import (
    DEFAULT_REVIEW_TOOL_OUTPUT_CHARS,
    annotation_context,
    build_annotation_view,
)
from corral.epistemic_analysis.schema import (
    AnnotationConfig,
    NormalizedTrace,
    SourceReference,
)


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _make_trace(messages: list[dict[str, str]]) -> NormalizedTrace:
    return NormalizedTrace(
        messages=messages,
        source=SourceReference(identity="t", locator="t", content_hash="h"),
    )


def test_window_state_places_static_fields_before_append_only_messages():
    turn1 = [
        {"role": "user", "content": "Task: measure R."},
        {"role": "assistant", "content": "Hypothesis: R = 10 ohm."},
        {"role": "tool", "content": "Measured 10.1 ohm."},
    ]
    turn2 = [
        *turn1,
        {"role": "assistant", "content": "Confirmed R = 10.1 ohm."},
    ]
    cfg = AnnotationConfig(model="local", tool_output_max_chars=0)
    trace1 = _make_trace(turn1)
    view1 = build_annotation_view(trace1, cfg, stop_at_submission=False)
    with annotation_context(view1, cfg, []):
        s1 = window_state(view1.messages, 0, len(view1.messages))

    raw1 = json.dumps(s1, ensure_ascii=False, separators=(",", ":"))
    assert raw1.index('"initial_instructions"') < raw1.index('"messages"')
    assert raw1.index('"node_ontology"') < raw1.index('"messages"')
    assert raw1.index('"messages"') < raw1.index('"window"')

    # Turn 2 keeps the exact serialized byte prefix through the last shared message!
    trace2 = _make_trace(turn2)
    view2 = build_annotation_view(trace2, cfg, stop_at_submission=False)
    with annotation_context(view2, cfg, []):
        s2 = window_state(view2.messages, 0, len(view2.messages))
    raw2 = json.dumps(s2, ensure_ascii=False, separators=(",", ":"))
    shared_prefix_end = raw1.index('"m2"')
    assert raw1[:shared_prefix_end] == raw2[:shared_prefix_end]


@pytest.mark.anyio
async def test_compact_edge_state_eliminates_observation_duplication_and_neutral_nodes():
    huge_obs = "OBSERVATION_HEAD " + ("x" * 5000) + " OBSERVATION_TAIL"
    messages = [
        {"role": "user", "content": "Task: determine melting point."},
        {"role": "assistant", "content": "Hypothesis: melting point is 120 C."},
        {
            "role": "assistant",
            "content": "<action>read_notes</action><action_input>{}</action_input>",
        },
        {
            "role": "assistant",
            "content": "<action>measure_mp</action><action_input>{}</action_input>",
        },
        {"role": "tool", "content": huge_obs},
        {"role": "assistant", "content": "The measurement confirms 120 C."},
    ]

    class FakeClient:
        batch_size = 32
        timeout_s = 30
        max_retries = 0
        endpoint = "http://127.0.0.1:8781/v1/systemone"

        def __init__(self):
            self.provenance: dict = {}
            self.edge_states: list[dict] = []

        async def evaluate(self, model, state, questions):
            if "edge_ontology" in state:
                self.edge_states.append(state)
            answers = {}
            for key, q in questions.items():
                criteria = list(q["criteria"])
                if key.endswith("_coarse"):
                    if "m2_" in key:
                        choice = "N"
                    elif "m3_" in key:
                        choice = "T"
                    elif "m1_" in key:
                        choice = "H"
                    elif "m5_" in key:
                        choice = "J"
                    else:
                        choice = "none"
                    if choice not in criteria:
                        choice = "none"
                    answers[key] = {
                        "type": "choice",
                        "choice": choice,
                        "confidence": 0.95,
                        "probabilities": {
                            c: (
                                0.95
                                if c == choice
                                else 0.05 / max(1, len(criteria) - 1)
                            )
                            for c in criteria
                        },
                    }
                elif key.startswith("mc_"):
                    target = next((c for c in criteria if c != "none"), "none")
                    answers[key] = {
                        "type": "choice",
                        "choice": target,
                        "confidence": 0.92,
                        "probabilities": {
                            c: (
                                0.92
                                if c == target
                                else 0.08 / max(1, len(criteria) - 1)
                            )
                            for c in criteria
                        },
                    }
                else:
                    choice = "absent" if "absent" in criteria else criteria[0]
                    answers[key] = {
                        "type": "choice",
                        "choice": choice,
                        "confidence": 0.9,
                        "probabilities": {
                            c: (0.9 if c == choice else 0.1 / max(1, len(criteria) - 1))
                            for c in criteria
                        },
                    }
            return answers

    full_client = FakeClient()
    full_ext = GraphExtractor(
        full_client,
        deterministic_structure=True,
        causal_time_pruning=True,
        deterministic_edge_support=True,
        multichoice_retrieval=True,
        compact_edge_state=False,
    )
    full_nodes, _ = await full_ext.extract_nodes(messages, "local", 254, 1, 1000)
    full_edges, _ = await full_ext.extract_edges(messages, full_nodes, "local", 254, 1)

    compact_client = FakeClient()
    compact_ext = GraphExtractor(
        compact_client,
        deterministic_structure=True,
        causal_time_pruning=True,
        deterministic_edge_support=True,
        multichoice_retrieval=True,
        compact_edge_state=True,
    )
    compact_nodes, _ = await compact_ext.extract_nodes(messages, "local", 254, 1, 1000)
    compact_edges, _ = await compact_ext.extract_edges(
        messages, compact_nodes, "local", 254, 1
    )

    assert len(full_client.edge_states) == 1
    assert len(compact_client.edge_states) == 1

    # Neutral `N` nodes and redundant `support` blobs are excluded from Pass B state.
    compact_node_map = compact_client.edge_states[0]["nodes"]
    assert all(n["type"] != "N" for n in compact_node_map.values())
    assert all("support" not in n for n in compact_node_map.values())
    obs_entries = [
        n for n in compact_node_map.values() if n["type"] == "E" and n["time"] == 4
    ]
    assert len(obs_entries) == 1
    assert "full observation in messages.m4" in obs_entries[0]["text"]
    assert len(obs_entries[0]["text"]) < 500

    # Serialized Pass B JSON shrinks dramatically (eliminating 2x extra copies of the 5k observation).
    full_bytes = len(json.dumps(full_client.edge_states[0], ensure_ascii=False))
    compact_bytes = len(json.dumps(compact_client.edge_states[0], ensure_ascii=False))
    assert compact_bytes < full_bytes * 0.65
    full_nodes_bytes = len(
        json.dumps(full_client.edge_states[0]["nodes"], ensure_ascii=False)
    )
    compact_nodes_bytes = len(json.dumps(compact_node_map, ensure_ascii=False))
    assert compact_nodes_bytes < full_nodes_bytes * 0.15

    # Output edges and full node/edge support quotes remain intact.
    assert [(e["src"], e["dst"], e["relation"]) for e in compact_edges] == [
        (e["src"], e["dst"], e["relation"]) for e in full_edges
    ]
    assert all(n["support"] for n in compact_nodes)


def test_compact_observation_text_preserves_head_and_tail():
    short = "Measured 42.0 K."
    assert _compact_observation_text(short, 3, max_chars=400) == short
    long_text = "START_MARKER_" + ("A" * 2000) + "_END_MARKER"
    compacted = _compact_observation_text(long_text, 7, max_chars=200)
    assert compacted.startswith("START_MARKER_")
    assert compacted.endswith("_END_MARKER")
    assert "messages.m7" in compacted


@pytest.mark.anyio
async def test_graph_annotator_honors_review_cap_and_explicit_tool_output_max_chars(
    monkeypatch, tmp_path
):
    observed_caps: list[int] = []

    async def fake_annotate_trace(trace, backend, cfg):
        observed_caps.append(cfg.tool_output_max_chars)

        class FakeGraph:
            annotation_status = "complete"

            def __init__(self):
                self.nodes: list = []
                self.edges: list = []
                self.messages = trace.messages
                self.qc = {"timings_s": {"nodes": 0.01, "edges": 0.01}}

            def to_dict(self):
                return {"nodes": [], "edges": [], "messages": trace.messages}

        return FakeGraph()

    class DummyProvider:
        config = config()

        async def close(self):
            pass

        async def preflight(self):
            return None

    monkeypatch.setattr(
        "corral.epistemic_analysis.pipeline.annotate_trace", fake_annotate_trace
    )
    monkeypatch.setattr(
        "corral.epistemic_analysis.annotators.local.create_provider",
        lambda cfg, **kw: DummyProvider(),
    )

    msgs = [
        {"role": "assistant", "content": "Run test."},
        {"role": "tool", "content": "Z" * 12000},
    ]

    # 1. Default GraphAnnotator keeps `.config.tool_output_max_chars == 0` (CLI parity),
    #    yet clips live online reviews at DEFAULT_REVIEW_TOOL_OUTPUT_CHARS (6000).
    default_ann = GraphAnnotator(
        provider_config=asdict(config()),
        artifact_dir=tmp_path / "a",
        include_explanations=False,
    )
    assert default_ann.config.tool_output_max_chars == 0
    report = await default_ann.annotate(msgs, task="Find Z")
    assert observed_caps[-1] == DEFAULT_REVIEW_TOOL_OUTPUT_CHARS
    assert report.selection_policy["compact_edge_state"] is True
    await default_ann.aclose()

    # 2. Explicit `tool_output_max_chars=2000` propagates to `.config` AND live runs.
    capped_ann = GraphAnnotator(
        provider_config=asdict(config()),
        artifact_dir=tmp_path / "b",
        tool_output_max_chars=2000,
        include_explanations=False,
    )
    assert capped_ann.config.tool_output_max_chars == 2000
    await capped_ann.annotate(msgs, task="Find Z")
    assert observed_caps[-1] == 2000
    await capped_ann.aclose()

    # 3. Explicit `tool_output_max_chars=0` disables clipping cleanly.
    uncapped_ann = GraphAnnotator(
        provider_config=asdict(config()),
        artifact_dir=tmp_path / "c",
        tool_output_max_chars=0,
        include_explanations=False,
    )
    assert uncapped_ann.config.tool_output_max_chars == 0
    await uncapped_ann.annotate(msgs, task="Find Z")
    assert observed_caps[-1] == 0
    await uncapped_ann.aclose()


def test_openai_question_body_preserves_state_prefix_across_batches():
    client = OpenAIClient(chat_config(), choices=True)
    shared_state = {
        "trace_context": {"task": "Analyze spectrum"},
        "messages": {"m0": {"role": "assistant", "content": "A" * 4000}},
    }
    b1 = client.question_body(
        "custom",
        shared_state,
        {"q1": {"type": "choice", "criteria": {"yes": "Yes", "no": "No"}}},
    )
    b2 = client.question_body(
        "custom",
        shared_state,
        {"q2": {"type": "choice", "criteria": {"yes": "Yes", "no": "No"}}},
    )
    u1 = b1["messages"][1]["content"]
    u2 = b2["messages"][1]["content"]
    q_idx = u1.index(',"questions":')
    assert q_idx > 4000
    assert u1[:q_idx] == u2[:q_idx]


def test_epistemic_support_wires_static_verifier_schema():
    agent = EpistemicAgent(
        model="openai/gpt-4o",
        epistemic_static_verifier_schema=True,
    )
    assert isinstance(agent.annotator, GraphAnnotator)
    assert agent.annotator.static_verifier_schema is True

    with pytest.raises(TypeError, match="epistemic_static_verifier_schema"):
        EpistemicAgent(
            model="openai/gpt-4o",
            epistemic_static_verifier_schema="yes",  # type: ignore[arg-type]
        )
