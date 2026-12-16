import asyncio
import json
from copy import deepcopy
from unittest.mock import AsyncMock

import pytest

from corral.epistemic_analysis import (
    AnnotationConfig,
    NormalizedTrace,
    SourceReference,
    annotate_trace,
)
from corral.epistemic_analysis.annotators.generative import GenerativeGraphExtractor
from corral.epistemic_analysis.annotators.incremental import extend_graph
from corral.epistemic_analysis.annotators.local import (
    GraphAnnotator,
    GraphQuestionClient,
    OpenAIClient,
    ProviderConfig,
)


def test_extend_preserves_prefix_and_allows_both_edge_directions(tmp_path):
    async def run():
        provider = OpenAIClient(
            ProviderConfig(
                "openai", "chat", endpoint="http://localhost/v1/chat/completions"
            )
        )
        provider.fits = AsyncMock(return_value=True)
        client = GraphQuestionClient(provider, tmp_path, {})
        seed_trace = NormalizedTrace(
            [
                {"role": "user", "content": "Uncited earlier instructions."},
                {"role": "assistant", "content": "I think it is 7 ohms."},
                {"role": "tool", "content": "Measured 7 ohms."},
            ],
            SourceReference("test", "trace", "trace"),
        )
        new_trace = NormalizedTrace(
            [
                *seed_trace.messages,
                {
                    "role": "assistant",
                    "content": "The measurement supports my estimate.",
                },
            ],
            seed_trace.source,
        )
        config = AnnotationConfig("chat")
        calls = []

        def node(kind, time, text):
            return {
                "type": kind,
                "text": text,
                "claim_scope": "unknown",
                "passage_ids": [f"m{time}:0"],
            }

        def edge(src, dst, support):
            return {
                "src": src,
                "dst": dst,
                "relation": "informs",
                "passage_ids": support,
            }

        async def infer(body):
            stage = body["response_format"]["json_schema"]["name"].removeprefix(
                "generate_"
            )
            state = json.loads(body["messages"][-1]["content"])
            calls.append(stage)
            if len(calls) <= 2:
                items = (
                    [node("H", 1, "It is 7 ohms."), node("E", 2, "Measured 7 ohms.")]
                    if stage == "nodes"
                    else [edge("N2", "N1", ["m2:0"])]
                )
            else:
                assert [m["msg_idx"] for m in state["messages"]] == [3]
                assert "Uncited earlier instructions." not in json.dumps(state)
                if stage == "nodes":
                    assert state["output_targets"] == [3]
                    items = [
                        node("J", 3, "The result supports the estimate."),
                        node("H", 1, "Try to replace the earlier estimate."),
                    ]
                else:
                    assert [n["new"] for n in state["nodes"]] == [False, False, True]
                    items = [
                        edge("N2", "N3", ["m3:0"]),
                        edge("N3", "N1", ["m3:0"]),
                        edge("N2", "N1", ["m3:0"]),
                        {
                            **edge("N3", "N1", ["m3:0", "m0:0"]),
                            "relation": "contradicts",
                        },
                    ]
            return {
                "request": body,
                "response": {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": json.dumps({stage: items})},
                        }
                    ],
                    "usage": {},
                },
            }

        provider.infer = infer
        try:
            seed = (
                await annotate_trace(
                    seed_trace,
                    GenerativeGraphExtractor(client, short_citations=True).backend(
                        stop_at_submission=False
                    ),
                    config,
                )
            ).to_dict()
            original = deepcopy(seed)
            g = await extend_graph(new_trace, config, seed, client)
            assert seed == original
            assert g.nodes[:2] == original["nodes"]
            assert g.edges[:1] == original["edges"]
            assert [(e["src"], e["dst"]) for e in g.edges] == [
                ("N2", "N1"),
                ("N2", "N3"),
                ("N3", "N1"),
            ]
            altered = deepcopy(new_trace)
            altered.messages[0]["content"] = "Changed prior message."
            with pytest.raises(ValueError, match="exact prefix"):
                await extend_graph(altered, config, seed, client)
            assert calls == ["nodes", "edges", "nodes", "edges"]
        finally:
            await provider.close()

    asyncio.run(run())


def test_online_default_extends_a_cited_graph_only_for_the_same_prefix(
    tmp_path, monkeypatch
):
    observed = []

    async def infer(self, body):
        stage = body["response_format"]["json_schema"]["name"].removeprefix("generate_")
        state = json.loads(body["messages"][-1]["content"])
        indices = [m["msg_idx"] for m in state["messages"]]
        items = []
        if stage == "nodes":
            observed.append(indices)
            items = [
                {
                    "type": "H",
                    "text": "Possible explanation",
                    "passage_ids": [f"m{indices[-1]}:0"],
                }
            ]
        return {
            "request": body,
            "response": {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps({stage: items})},
                    }
                ]
            },
        }

    monkeypatch.setattr(OpenAIClient, "infer", infer)
    monkeypatch.setattr(OpenAIClient, "preflight", AsyncMock())
    monkeypatch.setattr(OpenAIClient, "fits", AsyncMock(return_value=True))

    async def run():
        reviewer = GraphAnnotator(artifact_dir=tmp_path, include_explanations=False)
        first = [{"role": "assistant", "content": "I suspect the material is iron."}]
        later = [*first, {"role": "assistant", "content": "Nickel is also possible."}]
        try:
            seed = await reviewer.annotate(
                first, task="Identify it.", session_key="one"
            )
            update = await reviewer.annotate(
                later, task="Identify it.", session_key="one"
            )
            separate = await reviewer.annotate(
                later, task="Identify it.", session_key="two"
            )
            edited = await reviewer.annotate(later, task="New task.", session_key="one")
        finally:
            await reviewer.aclose()
        assert (
            seed.graph["provenance"]["extraction"] == "generate_passage_cited_graph_v1"
        )
        assert (
            update.graph["provenance"]["extraction"] == "incremental_passage_graph_v1"
        )
        assert update.graph["nodes"][: len(seed.graph["nodes"])] == seed.graph["nodes"]
        assert update.selection_policy["incremental_reused"]
        assert not separate.selection_policy["incremental_reused"]
        assert not edited.selection_policy["incremental_reused"]
        assert observed == [[0, 1], [2], [0, 1, 2], [0, 1, 2]]

    asyncio.run(run())
