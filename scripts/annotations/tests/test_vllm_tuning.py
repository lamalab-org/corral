"""Check serving presets, telemetry and parity analysis."""

import json
from pathlib import Path

from corral.epistemic_analysis.annotators.local import LocalMotifAnnotator


def test_vllm_presets_and_multi_replica_profile(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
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
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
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
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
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
