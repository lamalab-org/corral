"""Empirically tuned vLLM launch commands and multi-replica profile generator.

KnowLine-31B is a pure 1-token prefill/logprobs classifier (max_tokens=1, zero
autoregressive decode loop), while Gemma-4-31B-it runs short structured JSON
verifications (median 80, p90 157, max 599 output tokens). Standard chat vLLM
defaults optimize decode ITL rather than prefill-batch throughput and KV prefix
retention, causing >90% pre-admission queueing and cross-turn KV eviction under
concurrent benchmark trials.
"""

from __future__ import annotations

# CLI output is intentionally printed to stdout.
# ruff: noqa: T201
import argparse
import json
import shlex
from typing import Any, Literal

DEFAULT_KNOWLINE_MODEL = "PelaAI/KnowLine-31B-Gen1"
DEFAULT_VERIFIER_MODEL = "google/gemma-4-31B-it"

PresetRole = Literal["knowline-bf16", "knowline-fp8", "gemma-verifier"]


def build_vllm_command(
    role: PresetRole,
    *,
    model: str | None = None,
    host: str = "127.0.0.1",
    port: int | None = None,
    max_model_len: int = 65536,
    tensor_parallel_size: int = 1,
    kv_cache_dtype: str = "fp8",
) -> list[str]:
    """Build a tuned ``vllm serve`` argv list for one epistemic serving role."""
    if role == "knowline-bf16":
        selected_model = model or DEFAULT_KNOWLINE_MODEL
        selected_port = 8781 if port is None else port
        cmd = [
            "vllm",
            "serve",
            selected_model,
            "--host",
            host,
            "--port",
            str(selected_port),
            "--dtype",
            "bfloat16",
            "--max-model-len",
            str(max_model_len),
            "--gpu-memory-utilization",
            "0.95",
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
            "--max-num-batched-tokens",
            "32768",
            "--max-num-seqs",
            "64",
            "--max-logprobs",
            "255",
            "--logprobs-mode",
            "processed_logprobs",
            "--async-scheduling",
            "--disable-log-requests",
            "--compilation-config",
            '{"cudagraph_capture_sizes":[1,2,4,8,16,32]}',
        ]
    elif role == "knowline-fp8":
        selected_model = model or DEFAULT_KNOWLINE_MODEL
        selected_port = 8781 if port is None else port
        cmd = [
            "vllm",
            "serve",
            selected_model,
            "--host",
            host,
            "--port",
            str(selected_port),
            "--quantization",
            "fp8",
            "--max-model-len",
            str(max_model_len),
            "--gpu-memory-utilization",
            "0.95",
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
            "--max-num-batched-tokens",
            "32768",
            "--max-num-seqs",
            "64",
            "--max-logprobs",
            "255",
            "--logprobs-mode",
            "processed_logprobs",
            "--async-scheduling",
            "--disable-log-requests",
            "--compilation-config",
            '{"cudagraph_capture_sizes":[1,2,4,8,16,32]}',
        ]
    elif role == "gemma-verifier":
        selected_model = model or DEFAULT_VERIFIER_MODEL
        selected_port = 8790 if port is None else port
        cmd = [
            "vllm",
            "serve",
            selected_model,
            "--host",
            host,
            "--port",
            str(selected_port),
            "--quantization",
            "fp8",
            "--max-model-len",
            str(max_model_len),
            "--gpu-memory-utilization",
            "0.92",
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
            "--max-num-batched-tokens",
            "16384",
            "--max-num-seqs",
            "32",
            "--structured-outputs-config",
            '{"backend":"xgrammar"}',
            "--async-scheduling",
            "--disable-log-requests",
        ]
    else:
        raise ValueError(f"Unknown vLLM preset role: {role}")

    if kv_cache_dtype and kv_cache_dtype != "auto":
        cmd.extend(["--kv-cache-dtype", kv_cache_dtype])
    if tensor_parallel_size > 1:
        cmd.extend(["--tensor-parallel-size", str(tensor_parallel_size)])
    return cmd


def build_multi_replica_profile(
    *,
    num_knowline_replicas: int = 2,
    host: str = "127.0.0.1",
    knowline_base_port: int = 8781,
    verifier_port: int = 8790,
    knowline_model: str = DEFAULT_KNOWLINE_MODEL,
    verifier_model: str = DEFAULT_VERIFIER_MODEL,
    context_tokens: int = 65536,
    knowline_concurrency: int = 16,
    verifier_output_tokens: int = 1024,
) -> dict[str, Any]:
    """Generate a multi-replica profile.json wired to StickyReplicaPool."""
    if num_knowline_replicas < 1:
        raise ValueError("num_knowline_replicas must be >= 1")
    replicas = [
        {
            "provider": "knowline",
            "model": knowline_model,
            "endpoint": f"http://{host}:{knowline_base_port + idx}/v1/systemone",
            "token_endpoint": f"http://{host}:{knowline_base_port + idx}/tokenize",
            "metadata_endpoint": f"http://{host}:{knowline_base_port + idx}/annotation-metadata",
            "context_tokens": context_tokens,
            "concurrency": knowline_concurrency,
        }
        for idx in range(num_knowline_replicas)
    ]
    return {
        "annotation": replicas[0],
        "annotation_replicas": replicas,
        "explanation": {
            "provider": "openai",
            "model": verifier_model,
            "base_url": f"http://{host}:{verifier_port}/v1",
            "context_tokens": context_tokens,
            "output_tokens": verifier_output_tokens,
            "concurrency": 8,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        },
        "actor": {
            "provider": "openai",
            "model": verifier_model,
            "base_url": f"http://{host}:{verifier_port}/v1",
            "context_tokens": context_tokens,
            "output_tokens": 4096,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--role",
        choices=("knowline-bf16", "knowline-fp8", "gemma-verifier"),
        help="Print a tuned vllm serve shell command for one role.",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Print a multi-replica profile.json compatible with StickyReplicaPool.",
    )
    parser.add_argument("--num-knowline-replicas", type=int, default=2)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int)
    parser.add_argument("--verifier-port", type=int, default=8790)
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--kv-cache-dtype", default="fp8")
    parser.add_argument("--model")
    args = parser.parse_args()

    if args.profile:
        doc = build_multi_replica_profile(
            num_knowline_replicas=args.num_knowline_replicas,
            host=args.host,
            knowline_base_port=8781 if args.port is None else args.port,
            verifier_port=args.verifier_port,
            context_tokens=args.max_model_len,
        )
        print(json.dumps(doc, indent=2))
        return

    role: PresetRole = args.role or "knowline-bf16"
    cmd = build_vllm_command(
        role,
        model=args.model,
        host=args.host,
        port=args.port,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
        kv_cache_dtype=args.kv_cache_dtype,
    )
    print(shlex.join(cmd))


if __name__ == "__main__":
    main()
