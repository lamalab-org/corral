"""Regression cases for evidence protection, directed row IDs and fallback scoring."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from corral.epistemic_analysis.annotators.edge_screen import (
    EdgeScreen,
    preserve_evidence,
    read_drop_ids,
)
from corral.epistemic_analysis.annotators.graph import GraphExtractor
from corral.epistemic_analysis.annotators.local import GraphAnnotator


def reply(ids, reason="stop"):
    return {
        "choices": [
            {"finish_reason": reason, "message": {"content": json.dumps({"drop": ids})}}
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3},
    }


@pytest.mark.parametrize("ids", [[0], [3], [True], [1, 1], "1", [1.0]])
def test_invalid_row_ids_reject_the_whole_batch(ids):
    with pytest.raises(ValueError):
        read_drop_ids(reply(ids), 2)


def test_partial_json_never_drops_a_pair():
    with pytest.raises(ValueError, match="Incomplete"):
        read_drop_ids(reply([1], "length"), 1)


def test_only_literal_tool_write_receipts_can_be_pruned():
    node = {
        "type": "E",
        "evidence_origin": "tool_observation",
        "text": 'Successfully wrote to /workspace/a.py [saved message fields] {"name":"write_file"}',
    }
    assert not preserve_evidence(node)
    assert preserve_evidence({**node, "evidence_origin": "task_given"})
    assert preserve_evidence(
        {**node, "text": node["text"].replace("write_file", "terminal")}
    )
    assert preserve_evidence(
        {
            **node,
            "text": node["text"].replace(" [saved", " and measured 12 ohms [saved"),
        }
    )
    assert preserve_evidence({**node, "text": node["text"][:-1]})


@pytest.mark.parametrize("outcome", ["success", "malformed", "connection_failure"])
def test_full_scorer_gets_all_protected_and_ambiguous_pairs(outcome, tmp_path):
    nodes = {
        "N1": {"type": "E", "time": 0, "text": "Input measurements"},
        "N2": {"type": "J", "time": 4, "text": "An earlier judgment."},
        "N3": {"type": "H", "time": 12, "text": "A later hypothesis."},
        "N4": {"type": "J", "time": 11, "text": "A nearby judgment."},
        "N5": {"type": "T", "time": 2, "text": "A test."},
    }
    pairs = {
        "source": ("N1", "N3"),
        "distant": ("N2", "N3"),
        "near": ("N4", "N3"),
        "test": ("N3", "N5"),
    }
    qs = {k: {"criteria": {"informs": "", "unrelated": ""}} for k in pairs}
    seen = []

    async def evaluate(_model, _state, questions):
        seen.extend(questions)
        return dict.fromkeys(questions, "native answer")

    async def infer(body):
        data = json.loads(body["messages"][-1]["content"])
        assert len(data["rows"]) == 2
        ids = [r[0] for r in data["rows"]] if outcome == "success" else [999]
        return {"response": reply(ids), "elapsed_s": 0.1}

    provider = SimpleNamespace(
        config=SimpleNamespace(
            model="gemma",
            revision="test",
            fingerprint="test",
            output_tokens=1200,
            concurrency=4,
        ),
        preflight=AsyncMock(
            side_effect=OSError() if outcome == "connection_failure" else None
        ),
        chat_body=lambda *a, **kw: {"messages": [{}, {}]},
        infer=infer,
    )
    runner = EdgeScreen(provider)
    answers, logs = asyncio.run(
        runner.evaluate(
            SimpleNamespace(evaluate=evaluate, output=tmp_path),
            "decision",
            {"nodes": nodes, "window": [0, 13]},
            qs,
            pairs,
        )
    )
    expected = set(pairs) - ({"distant"} if outcome == "success" else set())
    assert set(answers) == expected == set(seen)
    assert len(seen) == len(set(seen))
    assert logs[0]["pruned_pairs"] == sorted(set(pairs) - expected)
    assert logs[0]["full_relation_decisions"] == len(expected)
    assert ("fallback" in logs[0]["batches"][0]) == (outcome != "success")
    saved = list((tmp_path / "edge-screen").glob("*.json"))
    if outcome == "connection_failure":
        assert not saved
    else:
        assert len(saved) == 1
        assert logs[0]["batches"][0]["artifact"] == str(saved[0])
        assert (
            json.loads(saved[0].read_text())["response"]["usage"]["prompt_tokens"] == 10
        )
    assert (
        GraphExtractor(None, edge_screen=runner)
        .backend()
        .provenance["edge_screen"]["model"]
        == "gemma"
    )


def test_graph_actor_option_is_explicit_and_does_not_change_default_fingerprint():
    assert not GraphAnnotator().edge_pruning
    assert "edge_screen" not in GraphExtractor(None).backend().provenance
    assert GraphAnnotator(graph_config={"edge_pruning": True}).edge_pruning
    with pytest.raises(ValueError, match="boolean"):
        GraphAnnotator(graph_config={"edge_pruning": "false"})


def test_extractor_routes_retained_relation_to_the_evidence_pass():
    class Scores:
        def __init__(self):
            self.relations = []
            self.supports = []

        async def evaluate(self, model, state, questions):
            answers = {}
            for key, question in questions.items():
                if "none" in question["criteria"]:
                    self.supports.append(key)
                    choice = "m6"
                else:
                    self.relations.append(key)
                    choice = "informs" if key == "edge_N1_N3" else "unrelated"
                answers[key] = {"choice": choice, "confidence": 1.0}
            return answers

    async def reject_all_rows(body):
        count = len(json.loads(body["messages"][-1]["content"])["rows"])
        return {"response": reply(list(range(1, count + 1))), "elapsed_s": 0.1}

    client = Scores()
    provider = SimpleNamespace(
        config=SimpleNamespace(
            model="gemma",
            revision="test",
            fingerprint="test",
            output_tokens=1200,
            concurrency=4,
        ),
        preflight=AsyncMock(),
        chat_body=lambda *a, **kw: {"messages": [{}, {}]},
        infer=reject_all_rows,
    )
    nodes = [
        {
            "node_id": "N1",
            "type": "E",
            "time": 0,
            "text": "A measured signal.",
            "evidence_origin": "task_given",
        },
        {"node_id": "N2", "type": "J", "time": 1, "text": "An unrelated assessment."},
        {
            "node_id": "N3",
            "type": "H",
            "time": 6,
            "text": "A hypothesis about the signal.",
        },
    ]
    messages = [{"role": "assistant", "content": "Trace text."} for _ in range(7)]
    edges, warnings = asyncio.run(
        GraphExtractor(client, edge_screen=EdgeScreen(provider)).extract_edges(
            messages, nodes, "decision", 32, 0
        )
    )
    assert not warnings
    assert "edge_N2_N3" not in client.relations
    assert client.supports == ["edge_N1_N3"]
    assert [(e["src"], e["dst"], e["relation"]) for e in edges] == [
        ("N1", "N3", "informs")
    ]
