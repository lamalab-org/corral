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
