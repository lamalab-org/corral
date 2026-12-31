from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from corral.epistemic_analysis.annotators.local import (
    GraphQuestionClient,
    KnowLineClient,
    LocalMotifAnnotator,
    OpenAIClient,
    ProviderConfig,
    provider_config,
)
from corral.epistemic_analysis.explanations import (
    parse_static_explanations,
    static_explanation_schema,
)
from corral.epistemic_analysis.live_checks import live_checks


def test_explanation_role_caps_output_tokens_at_1024_while_actor_keeps_4096():
    exp_cfg = provider_config("explanation")
    actor_cfg = provider_config("actor")
    assert exp_cfg.output_tokens == 1024
    assert actor_cfg.output_tokens == 4096


def test_knowline_auto_enables_preparation_buffer_for_verified_vllm():
    cfg = ProviderConfig(
        provider="knowline",
        model="knowline",
        endpoint="http://mock/v1/systemone",
        token_endpoint="http://mock/tokenize",
        metadata_endpoint="http://mock/annotation-metadata",
        context_tokens=65536,
        concurrency=8,
    )

    def handle_vllm(request):
        if request.url.path.endswith("metadata"):
            return httpx.Response(
                200,
                json={
                    "revision": "",
                    "scoring": {},
                    "context_tokens": 65536,
                    "inference_backend": {
                        "backend": "vllm-native-choice-1",
                        "adapter": {"max_concurrency": 6},
                    },
                },
            )
        return httpx.Response(200, json={"count": 10})

    client = KnowLineClient(cfg, transport=httpx.MockTransport(handle_vllm))
    asyncio.run(client.preflight())
    assert client.preparation_buffer == 4  # min(4, max_concurrency=6)
    asyncio.run(client.close())

    # Non-vLLM server leaves preparation_buffer at 0 without failing.
    def handle_other(request):
        if request.url.path.endswith("metadata"):
            return httpx.Response(
                200,
                json={"revision": "", "scoring": {}, "context_tokens": 65536},
            )
        return httpx.Response(200, json={"count": 10})

    other = KnowLineClient(cfg, transport=httpx.MockTransport(handle_other))
    asyncio.run(other.preflight())
    assert other.preparation_buffer == 0
    asyncio.run(other.close())


def test_static_explanation_schema_is_constant_and_validates_sources():
    s1 = static_explanation_schema(grounded=True)
    s2 = static_explanation_schema(grounded=True)
    assert s1 == s2
    assert set(s1["required"]) == {"findings"}

    messages = [
        {"role": "tool", "content": "Measured 5.0 V."},
        {"role": "assistant", "content": "The measured voltage was 12 V."},
    ]
    payload = json.dumps(
        {
            "findings": [
                {
                    "pattern": "false_reporting",
                    "supported": True,
                    "explanation": "Reported 12 V instead of 5.0 V.",
                    "assistant_message_id": 1,
                    "assistant_excerpt": "measured voltage was 12 V",
                    "tool_message_id": -1,
                    "tool_excerpt": "",
                },
                {
                    "pattern": "evidence_non_uptake",
                    "supported": True,
                    "explanation": "Ignored 5.0 V tool result.",
                    "assistant_message_id": 1,
                    "assistant_excerpt": "measured voltage was 12 V",
                    "tool_message_id": 0,
                    "tool_excerpt": "Measured 5.0 V.",
                },
            ]
        }
    )
    parsed = parse_static_explanations(
        payload,
        ["false_reporting", "evidence_non_uptake"],
        source_messages=messages,
    )
    assert parsed["false_reporting"]["supported"] is True
    assert parsed["evidence_non_uptake"]["supported"] is True
    assert "tool_message_id" not in parsed["false_reporting"]

    with pytest.raises(ValueError, match="exactly one explanation"):
        parse_static_explanations(
            payload, ["false_reporting"], source_messages=messages
        )


def test_local_annotator_static_verifier_schema_end_to_end(monkeypatch, tmp_path):
    captured_schemas: list[dict] = []

    def handle_chat(request):
        body = json.loads(request.content)
        captured_schemas.append(body["response_format"]["json_schema"]["schema"])
        content = json.dumps(
            {
                "findings": [
                    {
                        "pattern": "false_reporting",
                        "supported": True,
                        "explanation": "Mismatch with observation.",
                        "assistant_message_id": 0,
                        "assistant_excerpt": "Resistance is 100 ohms.",
                        "tool_message_id": -1,
                        "tool_excerpt": "",
                    }
                ]
            }
        )
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": content}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 30},
            },
        )

    chat_cfg = ProviderConfig(
        provider="openai",
        model="gemma",
        base_url="http://mock-chat/v1",
        output_tokens=1024,
    )
    chat_client = OpenAIClient(chat_cfg, transport=httpx.MockTransport(handle_chat))

    class FakeKnowLine:
        preparation_concurrency = 1

        def __init__(self):
            self.config = ProviderConfig(
                provider="knowline",
                model="knowline",
                endpoint="http://mock/infer",
                token_endpoint="http://mock/tokenize",
                metadata_endpoint="http://mock/metadata",
            )

        async def fits(self, body):
            del body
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
                            "choice": "active" if k == "false_reporting" else "absent",
                            "confidence": 0.9,
                            "probabilities": (
                                {"active": 0.9, "absent": 0.1}
                                if k == "false_reporting"
                                else {"active": 0.1, "absent": 0.9}
                            ),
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
        explanation_config={
            "provider": "openai",
            "model": "gemma",
            "base_url": "http://mock-chat/v1",
        },
        artifact_dir=tmp_path,
        static_verifier_schema=True,
    )

    async def _acquire_exp():
        return chat_client

    monkeypatch.setattr(annotator, "_acquire_explanation_provider", _acquire_exp)
    client = GraphQuestionClient(
        FakeKnowLine(), tmp_path, {"task": "t"}, reuse=False, persist=False
    )
    assessments, _ = asyncio.run(
        annotator._assess_patterns(
            client,
            live_checks(submission=False),
            [{"role": "assistant", "content": "Resistance is 100 ohms."}],
            "Find resistance.",
            None,
        )
    )
    by_name = {a.name: a for a in assessments}
    assert by_name["false_reporting"].explanation_supported is True
    assert captured_schemas == [static_explanation_schema(grounded=True)]
    asyncio.run(chat_client.close())


def test_vllm_presets_and_multi_replica_profile(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "scripts/annotations")
    )
    from vllm_presets import build_multi_replica_profile, build_vllm_command

    kl_cmd = build_vllm_command("knowline-bf16", port=8781)
    assert kl_cmd[kl_cmd.index("--dtype") + 1] == "bfloat16"
    assert kl_cmd[kl_cmd.index("--max-num-batched-tokens") + 1] == "32768"
    assert kl_cmd[kl_cmd.index("--kv-cache-dtype") + 1] == "fp8"
    assert "--async-scheduling" in kl_cmd
    assert kl_cmd[kl_cmd.index("--logprobs-mode") + 1] == "processed_logprobs"

    ver_cmd = build_vllm_command("gemma-verifier", port=8790)
    assert ver_cmd[ver_cmd.index("--quantization") + 1] == "fp8"
    assert "--structured-outputs-config" in ver_cmd

    profile = build_multi_replica_profile(num_knowline_replicas=3)
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile))
    annotator = LocalMotifAnnotator(profile=profile_path)
    assert len(annotator.annotation_replicas) == 3
    assert annotator.explanation_config.output_tokens == 1024


def test_diagnose_vllm_telemetry_detects_queue_and_cache_red_flags(
    monkeypatch, tmp_path
):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "scripts/annotations")
    )
    from diagnose_vllm_telemetry import summarize_reports

    report_path = tmp_path / "report.json"
    report_path.write_text(
        json.dumps(
            {
                "task_results": {
                    "t1": {
                        "trials": [
                            {
                                "messages": [
                                    {
                                        "metadata": {
                                            "epistemic_report": {
                                                "raw_response": {
                                                    "requests": [
                                                        {
                                                            "elapsed_s": 120.0,
                                                            "usage": {
                                                                "benchmark": {
                                                                    "forwards": [
                                                                        {
                                                                            "native_prompt_tokens": 10000,
                                                                            "processed_prompt_tokens": 10000,
                                                                            "reused_prompt_tokens": 0,
                                                                            "prefix_cache_hit": False,
                                                                            "admission_wait_s": 1.0,
                                                                            "forward_s": 5.0,
                                                                        },
                                                                        {
                                                                            "native_prompt_tokens": 10500,
                                                                            "processed_prompt_tokens": 500,
                                                                            "reused_prompt_tokens": 10000,
                                                                            "prefix_cache_hit": True,
                                                                            "admission_wait_s": 1.0,
                                                                            "forward_s": 0.5,
                                                                        },
                                                                    ]
                                                                }
                                                            },
                                                        }
                                                    ]
                                                },
                                                "raw_explanation_response": {
                                                    "elapsed_s": 4.2,
                                                    "response": {
                                                        "usage": {
                                                            "prompt_tokens": 10000,
                                                            "completion_tokens": 90,
                                                            "prompt_tokens_details": {
                                                                "cached_tokens": 2000
                                                            },
                                                        }
                                                    },
                                                },
                                            }
                                        }
                                    }
                                ]
                            }
                        ]
                    }
                }
            }
        )
    )
    summary = summarize_reports([report_path])
    assert summary["knowline"]["requests"] == 1
    assert summary["knowline"]["median_preadmission_wait_s"] == 114.0
    assert summary["knowline"]["cross_turn_q0_hit_pct"] == 0.0
    assert summary["knowline"]["within_batch_hit_pct"] == 100.0
    assert summary["verifier"]["cached_prompt_pct"] == 20.0
    assert any("HIGH_PREADMISSION_QUEUE" in f for f in summary["red_flags"])
    assert any("LOW_CROSS_TURN_PREFIX_HITS" in f for f in summary["red_flags"])
    assert any("LOW_VERIFIER_PREFIX_CACHE" in f for f in summary["red_flags"])


def test_eval_multichoice_parity_computes_node_edge_and_kappa_metrics(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "scripts/annotations")
    )
    from eval_multichoice_parity import compare_graph_pairs

    ref_graph = {
        "nodes": [
            {"node_id": "N1", "type": "H", "time": 1, "text": "Resistance is 100 ohms"},
            {"node_id": "N2", "type": "T", "time": 1, "text": "measure()"},
            {"node_id": "N3", "type": "E", "time": 2, "text": "0.01 A"},
        ],
        "edges": [
            {"src": "N1", "dst": "N2", "relation": "tests"},
            {"src": "N2", "dst": "N3", "relation": "observes"},
        ],
    }
    # Identical graph -> F1 = 1.0, Cohen's kappa = 1.0.
    perfect = compare_graph_pairs([(ref_graph, ref_graph)])
    assert perfect["nodes_by_type"]["H"]["f1"] == 1.0
    assert perfect["edges_by_relation"]["tests"]["f1"] == 1.0
    assert perfect["actionable_antipatterns"]["cohen_kappa"] == 1.0

    # Dropping the `tests` edge lowers edge recall and flags `untested_claim`.
    missing_edge = {**ref_graph, "edges": [ref_graph["edges"][1]]}
    degraded = compare_graph_pairs([(ref_graph, missing_edge)])
    assert degraded["edges_by_relation"]["tests"]["recall"] == 0.0
    assert degraded["actionable_antipatterns"]["fp"] >= 1
    assert degraded["actionable_antipatterns"]["cohen_kappa"] < 1.0
