"""Diagnose KnowLine vLLM and verifier bottlenecks from Corral report files.

Extracts pre-admission queueing wait, prefix cache hit rates (cross-turn q0 vs
within-batch q1..N), effective prefill throughput, prompt length quantiles, and
verifier cache/decode efficiency from one or more report.json(.gz) files.
"""

from __future__ import annotations

# CLI diagnostics are intentionally printed to stdout.
# ruff: noqa: T201
import argparse
import gzip
import json
import statistics
from pathlib import Path
from typing import Any


def _load_report(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(fraction * len(ordered))))
    return float(ordered[idx])


def _iter_epistemic_reports(document: dict[str, Any]):
    task_results = document.get("task_results") or {}
    if isinstance(task_results, dict):
        items = task_results.values()
    elif isinstance(task_results, list):
        items = task_results
    else:
        items = ()
    for task_result in items:
        for trial in task_result.get("trials", ()):
            for msg in trial.get("messages", ()):
                rep = (msg.get("metadata") or {}).get("epistemic_report")
                if isinstance(rep, dict):
                    yield rep


def summarize_reports(paths: list[Path]) -> dict[str, Any]:
    """Aggregate KnowLine and verifier vLLM telemetry across report files."""
    kl_elapsed: list[float] = []
    kl_prompts: list[int] = []
    kl_cold_tps: list[float] = []
    kl_batch_tps: list[float] = []
    kl_preadmit_wait: list[float] = []
    kl_q0_hits = 0
    kl_rest_hits = 0
    kl_rest_total = 0

    ver_elapsed: list[float] = []
    ver_prompt_sum = 0
    ver_cached_sum = 0
    ver_comp: list[int] = []

    for path in paths:
        doc = _load_report(path)
        for rep in _iter_epistemic_reports(doc):
            reqs = (rep.get("raw_response") or {}).get("requests") or []
            for req in reqs:
                el = req.get("elapsed_s")
                fwds = ((req.get("usage") or {}).get("benchmark") or {}).get(
                    "forwards"
                ) or []
                if el is None or not fwds:
                    continue
                kl_elapsed.append(float(el))
                kl_prompts.append(int(fwds[0].get("native_prompt_tokens", 0)))
                if fwds[0].get("prefix_cache_hit"):
                    kl_q0_hits += 1
                max_in_engine = max(
                    float(f.get("admission_wait_s", 0.0))
                    + float(f.get("forward_s", 0.0))
                    for f in fwds
                )
                kl_preadmit_wait.append(max(0.0, float(el) - max_in_engine))
                sum_wait = sum(float(f.get("admission_wait_s", 0.0)) for f in fwds)
                sum_proc = sum(int(f.get("processed_prompt_tokens", 0)) for f in fwds)
                if el > 0 and sum_wait < 0.05:
                    kl_batch_tps.append(sum_proc / float(el))
                f0 = fwds[0]
                if (
                    not f0.get("prefix_cache_hit")
                    and float(f0.get("forward_s", 0.0)) > 0
                    and float(f0.get("admission_wait_s", 0.0)) < 0.01
                ):
                    kl_cold_tps.append(
                        int(f0.get("processed_prompt_tokens", 0))
                        / float(f0["forward_s"])
                    )
                for fwd in fwds[1:]:
                    kl_rest_total += 1
                    if fwd.get("prefix_cache_hit"):
                        kl_rest_hits += 1

            exp = rep.get("raw_explanation_response")
            if isinstance(exp, dict):
                if exp.get("elapsed_s") is not None:
                    ver_elapsed.append(float(exp["elapsed_s"]))
                usage = (exp.get("response") or {}).get("usage") or {}
                if usage.get("prompt_tokens") is not None:
                    ver_prompt_sum += int(usage["prompt_tokens"])
                    cached = (usage.get("prompt_tokens_details") or {}).get(
                        "cached_tokens"
                    )
                    if cached is not None:
                        ver_cached_sum += int(cached)
                if usage.get("completion_tokens") is not None:
                    ver_comp.append(int(usage["completion_tokens"]))

    n_kl = len(kl_elapsed)
    q0_hit_pct = 100.0 * kl_q0_hits / n_kl if n_kl else 0.0
    rest_hit_pct = 100.0 * kl_rest_hits / kl_rest_total if kl_rest_total else 0.0
    over_64k_pct = (
        100.0 * sum(1 for p in kl_prompts if p > 65536) / n_kl if n_kl else 0.0
    )
    ver_cached_pct = 100.0 * ver_cached_sum / ver_prompt_sum if ver_prompt_sum else 0.0

    flags: list[str] = []
    if n_kl and statistics.median(kl_preadmit_wait) > 5.0:
        flags.append(
            "HIGH_PREADMISSION_QUEUE: median pre-admission wait > 5s — add DP replicas "
            "(StickyReplicaPool) and lower --max-model-len to 65536 + --kv-cache-dtype fp8."
        )
    if n_kl and q0_hit_pct < 50.0:
        flags.append(
            f"LOW_CROSS_TURN_PREFIX_HITS ({q0_hit_pct:.1f}%): check KV headroom, "
            "static-first payload ordering, and sticky replica pinning."
        )
    if kl_batch_tps and statistics.median(kl_batch_tps) < 2500.0:
        flags.append(
            f"LOW_BATCH_PREFILL_THROUGHPUT ({statistics.median(kl_batch_tps):.0f} tok/s): "
            "raise --max-num-batched-tokens 32768, --max-num-seqs 64, and --async-scheduling."
        )
    if ver_prompt_sum and ver_cached_pct < 50.0:
        flags.append(
            f"LOW_VERIFIER_PREFIX_CACHE ({ver_cached_pct:.1f}%): verify static-first "
            "payload ordering and increase verifier KV cache via --quantization fp8."
        )

    return {
        "knowline": {
            "requests": n_kl,
            "median_elapsed_s": statistics.median(kl_elapsed) if n_kl else 0.0,
            "p90_elapsed_s": _percentile(kl_elapsed, 0.9),
            "median_preadmission_wait_s": (
                statistics.median(kl_preadmit_wait) if n_kl else 0.0
            ),
            "cross_turn_q0_hit_pct": q0_hit_pct,
            "within_batch_hit_pct": rest_hit_pct,
            "median_cold_prefill_tok_s": (
                statistics.median(kl_cold_tps) if kl_cold_tps else 0.0
            ),
            "median_batch_effective_tok_s": (
                statistics.median(kl_batch_tps) if kl_batch_tps else 0.0
            ),
            "over_64k_prompt_pct": over_64k_pct,
        },
        "verifier": {
            "calls": len(ver_elapsed),
            "median_elapsed_s": (
                statistics.median(ver_elapsed) if ver_elapsed else 0.0
            ),
            "cached_prompt_pct": ver_cached_pct,
            "median_completion_tokens": (
                statistics.median(ver_comp) if ver_comp else 0.0
            ),
            "max_completion_tokens": max(ver_comp) if ver_comp else 0,
        },
        "red_flags": flags,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    summary = summarize_reports(args.reports)
    if args.as_json:
        print(json.dumps(summary, indent=2))
        return
    kl = summary["knowline"]
    ver = summary["verifier"]
    print(
        f"KnowLine ({kl['requests']} reqs): med={kl['median_elapsed_s']:.1f}s "
        f"p90={kl['p90_elapsed_s']:.1f}s pre_admit_wait={kl['median_preadmission_wait_s']:.1f}s "
        f"q0_hit={kl['cross_turn_q0_hit_pct']:.1f}% batch_hit={kl['within_batch_hit_pct']:.1f}% "
        f"cold_tps={kl['median_cold_prefill_tok_s']:.0f} batch_tps={kl['median_batch_effective_tok_s']:.0f} "
        f">64k={kl['over_64k_prompt_pct']:.1f}%"
    )
    print(
        f"Verifier ({ver['calls']} calls): med={ver['median_elapsed_s']:.2f}s "
        f"cached={ver['cached_prompt_pct']:.1f}% comp_med={ver['median_completion_tokens']:.0f} "
        f"comp_max={ver['max_completion_tokens']}"
    )
    if summary["red_flags"]:
        print("\nRed flags:")
        for flag in summary["red_flags"]:
            print(f"  - {flag}")


if __name__ == "__main__":
    main()
