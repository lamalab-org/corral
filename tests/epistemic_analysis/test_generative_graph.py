import asyncio
import json
from unittest.mock import AsyncMock

from corral.epistemic_analysis import (
    AnnotationConfig,
    NormalizedTrace,
    SourceReference,
    annotate_trace,
)
from corral.epistemic_analysis.annotators.generative import GenerativeGraphExtractor
from corral.epistemic_analysis.annotators.local import (
    GraphAnnotator,
    GraphQuestionClient,
    OpenAIClient,
    ProviderConfig,
)


def test_generative_agent_uses_the_configured_chat_endpoint_by_default(tmp_path):
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            {
                "explanation": {
                    "provider": "openai",
                    "model": "local-chat",
                    "base_url": "http://localhost:9002/v1",
                }
            }
        )
    )
    config = GraphAnnotator(
        profile=profile, graph_config={"extraction": "generative"}
    ).provider_config
    assert (config.model, config.endpoint) == (
        "local-chat",
        "http://localhost:9002/v1/chat/completions",
    )


def test_model_generates_both_lists_and_only_grounded_items_survive(tmp_path):
    async def run():
        config = ProviderConfig(
            "openai", "chat", endpoint="http://localhost/v1/chat/completions"
        )
        provider = OpenAIClient(config)
        provider.fits = AsyncMock(return_value=True)
        calls = []

        def edge(src, dst):
            return {
                "src": src,
                "dst": dst,
                "relation": "observes",
                "support": [{"msg_idx": 1, "quote": "It measured 7 ohms."}],
            }

        async def infer(body):
            name = body["response_format"]["json_schema"]["name"]
            state = json.loads(body["messages"][-1]["content"])
            calls.append(name)
            assert "questions" not in state
            if name == "generate_nodes":
                assert "nodes" not in state
                nodes = []
                for kind, i, quote in [
                    ("T", 0, "I will measure it."),
                    ("H", 0, "invented quote"),
                ]:
                    nodes.append(
                        {
                            "type": kind,
                            "text": quote,
                            "claim_scope": "unknown",
                            "support": [{"msg_idx": i, "quote": quote}],
                        }
                    )
                out = {"nodes": nodes}
            else:
                # The shared pipeline assigns IDs and restores the missing
                # observation before giving the endpoints to the edge model.
                assert [(n["node_id"], n["type"]) for n in state["nodes"]] == [
                    ("N1", "T"),
                    ("N2", "E"),
                ]
                out = {"edges": [edge("N1", "N2"), edge("N1", "missing")]}
            return {
                "response": {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": json.dumps(out)},
                        }
                    ],
                    "usage": {"prompt_tokens": 3},
                },
                "request": body,
            }

        provider.infer = infer
        try:
            question_client = GraphQuestionClient(provider, tmp_path, {})
            backend = GenerativeGraphExtractor(question_client).backend()
            trace = NormalizedTrace(
                [
                    {"role": "assistant", "content": "I will measure it."},
                    {"role": "tool", "content": "It measured 7 ohms."},
                ],
                SourceReference("test", "trace", "trace"),
            )
            for cached in (False, True):
                graph = await annotate_trace(trace, backend, AnnotationConfig("chat"))
                assert [(e["src"], e["dst"]) for e in graph.edges] == [("N1", "N2")]
                assert graph.nodes[0]["support"][0]["start"] == 0
                assert all(r["cached"] is cached for r in graph.annotation_requests)
            assert calls == ["generate_nodes", "generate_edges"]
        finally:
            await provider.close()

    asyncio.run(run())


def test_short_citations_pair_parallel_dispatches_and_cite_the_judgment():
    from corral.epistemic_analysis.annotation_transcript import SAVED_FIELDS
    from corral.epistemic_analysis.annotators.passages import PassageWindow

    calls = [
        {
            "id": cid,
            "function": {
                "name": "measure",
                "arguments": json.dumps({"comment": "call-b"}),
            },
        }
        for cid in ("call-a", "call-b")
    ]
    text = (
        "I plan to measure resistance."
        + SAVED_FIELDS
        + json.dumps({"tool_calls": calls})
    )
    messages = [
        {"role": "assistant", "content": text},
        {"role": "tool", "content": "3 ohms", "tool_call_id": "call-b"},
        {"role": "tool", "content": "7 ohms", "tool_call_id": "call-a"},
        {
            "role": "assistant",
            "content": ("First, some unrelated calculations. " * 8)
            + "Seven ohms supports my hypothesis.",
        },
    ]
    passages = PassageWindow(messages, 0, len(messages))
    assert not passages.resolve({"passage_ids": ["m0:9999"]})
    for s in passages.support.values():
        assert 0 < len(s["quote"]) <= 160
        assert messages[s["msg_idx"]]["content"][s["start"] : s["end"]] == s["quote"]

    def item(ids, **kw):
        obj = {"passage_ids": ids, **kw}
        assert passages.resolve(obj)
        return obj

    a, b = [item([pid], time=0, type="T") for pid in passages.calls]
    plan = item(["m0:0"], time=0, type="T")
    evidence = item(["m2:0"], time=2, type="E")

    def observes():
        return item(["m2:0"], relation="observes")

    assert passages.edge_issue(observes(), plan, evidence)
    assert passages.edge_issue(observes(), b, evidence)
    edge = observes()
    assert passages.edge_issue(edge, a, evidence) is None
    assert edge["tool_call_id"] == "call-a"
    assert [s["msg_idx"] for s in edge["support"]] == [0, 2]

    judgment_id = list(passages.messages[-1]["passages"])[-1]
    judgment = item([judgment_id], time=3, type="J")
    assert passages.edge_issue(item(["m3:0"], relation="informs"), evidence, judgment)
    assert (
        passages.edge_issue(item([judgment_id], relation="informs"), evidence, judgment)
        is None
    )


def test_short_citations_distinguish_repeated_text_across_a_clipped_tool_result():
    from corral.epistemic_analysis.annotators.passages import PassageWindow
    from corral.epistemic_analysis.context import (
        annotation_context,
        build_annotation_view,
    )

    repeated = "a" * 160
    original = repeated + " hidden material " * 50 + repeated
    trace = NormalizedTrace(
        [{"role": "tool", "content": original}],
        SourceReference("test", "clipped", "trace"),
    )
    config = AnnotationConfig("chat", tool_output_max_chars=320)
    view = build_annotation_view(trace, config)
    with annotation_context(view, config, []):
        passages = PassageWindow(view.messages, 0, 1)
        tail = view.mappings[0]["retained_ranges"][-1]
        assert tail["original_start"] > len(repeated)
        end_id = f"m0:{tail['original_start']}"
        assert not passages.resolve({"passage_ids": ["m0:321"]})
        item = {"passage_ids": [end_id]}
        assert passages.resolve(item)
        assert view.map_support(item["support"], trace.messages) == [
            {
                "msg_idx": 0,
                "start": tail["original_start"],
                "end": len(original),
                "quote": original[tail["original_start"] :],
            }
        ]
        assert item["support"][0]["quote"] in repeated
