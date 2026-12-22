"""Matched task estimates and experimental links for the scaffold figure."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from functools import cache

import numpy as np
import orjson
from sources import (
    AGENTS,
    DATA_DIR,
    ERRORS,
    MODELS,
    NATIVE,
    matched_traces,
    task_scores,
)

# isort: split
# sources locates the common annotation modules.
from scientist_baselines import LABELS as SCIENTISTS
from scientist_baselines import OPUS

OPUS_55 = "claude-opus-5-5"
BOOTSTRAP_SAMPLES = 4000
CONFIDENCE_LEVEL = 95
TAIL = (100 - CONFIDENCE_LEVEL) / 2
INTERVAL_PERCENTILES = [TAIL, 100 - TAIL]
THRESHOLDS = np.arange(1, 11)
EXCLUDED_EVIDENCE = {
    "operational_feedback",
    "operational_or_incidental",
    "incidental",
    "duplicate_receipt",
}


def task(row):
    return row["environment"], str(row["level"]), row["task_id"]


def matched_tasks():
    """Return panel c's matched trials before checking annotation coverage."""
    counts = defaultdict(dict)
    opus_refusals = set()
    for row in task_scores():
        key = task(row)
        model = row["model"]
        if model == OPUS_55 and any(int(row[f"{a}_refusals"] or 0) for a in AGENTS):
            opus_refusals.add(key)
        counts[key][model] = [float(row[f"{a}_passes"] or "nan") for a in AGENTS]

    tasks = sorted(counts)
    rates = np.array([[counts[t][m] for m in MODELS] for t in tasks]) / 5
    complete = np.isfinite(rates).all(axis=(1, 2))
    paired = [t for t, keep in zip(tasks, complete, strict=True) if keep]
    if len(paired) != 42 or len(set(paired) - opus_refusals) != 22:
        raise ValueError("Check task coverage and Opus 5.5 refusals")
    return paired, opus_refusals, rates[complete]


def task_samples(paired, opus_refusals, eligible=None):
    """Yield the same stratified task indices for shared and Opus-only comparisons."""
    rng = np.random.default_rng(554)

    @cache
    def resample(indices):
        # Share draws across models whenever the stratum has the same tasks.
        return rng.choice(indices, (BOOTSTRAP_SAMPLES, len(indices)))

    for i, model in enumerate(MODELS):
        strata = defaultdict(list)
        for index, task in enumerate(paired):
            if model == OPUS_55 and task in opus_refusals:
                continue
            if eligible is not None and not eligible[index, i]:
                continue
            strata[task[:2]].append(index)
        kept = [index for group in strata.values() for index in group]
        if not kept:
            raise ValueError(f"No eligible tasks for {model}")
        yield (
            model,
            kept,
            np.column_stack([resample(tuple(s)) for s in strata.values()]),
        )


def task_bootstrap(paired, opus_refusals, scores, *, eligible=None):
    """Return each model's mean and paired stratified task replicates, then their average."""
    means, replicates = [], []
    for i, (model, kept, draws) in enumerate(
        task_samples(paired, opus_refusals, eligible)
    ):
        if not np.isfinite(scores[kept, i]).all():
            raise ValueError(f"Missing comparison data for {model}")
        means.append(scores[kept, i].mean(axis=0))
        replicates.append(scores[draws, i].mean(axis=1))

    # Each model has equal weight despite the smaller Opus 5.5 task set.
    means.append(np.mean(means, axis=0))
    replicates.append(np.mean(replicates, axis=0))
    return np.array(means), np.array(replicates)


def estimates(paired, opus_refusals, scores, *, eligible=None):
    """Model means and pointwise 95% intervals from paired stratified task draws."""
    means, replicates = task_bootstrap(paired, opus_refusals, scores, eligible=eligible)
    lo, hi = np.percentile(replicates, INTERVAL_PERCENTILES, axis=1)
    return means, lo, hi


def differences(paired, opus_refusals, scores):
    """Subtract ReAct and Native from Epistemic before resampling."""
    return estimates(paired, opus_refusals, scores[:, :, 2:] - scores[:, :, :2])


def hypothesis_counts(nodes, edges):
    """Count qualifying hypotheses within one graph without linking separate workers."""
    nodes = {n["node_id"]: n for n in nodes}
    tests = defaultdict(set)
    observations = defaultdict(set)
    judgments = defaultdict(set)
    followups = defaultdict(set)
    for edge in edges:
        src, dst = edge["src"], edge["dst"]
        a, b = nodes[src], nodes[dst]
        if edge.get("support_role") == "context_only" or a["time"] > b["time"]:
            continue
        match a["type"], edge["relation"], b["type"]:
            case "H", "tests", "T":
                tests[src].add(dst)
            case "T", "observes", "E":
                if (
                    a.get("test_execution") == "dispatched"
                    and a["time"] < b["time"] == a.get("result_time")
                    and a.get("postprocessing") != "test_over_neutral"
                    and not b.get("neutral_tool_call_id")
                    and b.get("evidence_role") not in EXCLUDED_EVIDENCE
                ):
                    observations[src].add(dst)
            case "E", "informs", "J" if a["time"] < b["time"]:
                judgments[src].add(dst)
            case "J", "tests", "T":
                followups[src].add(dst)

    # Panel d counts each hypothesis once. Panel f counts distinct interpreted
    # result messages for the most thoroughly tested hypothesis in the trial.
    total = interpreted = further_tests = depth = 0
    for h, node in nodes.items():
        if node["type"] != "H":
            continue
        results = {e for t in tests.get(h, ()) for e in observations.get(t, ())}
        used = {j for e in results for j in judgments.get(e, ())}
        followup = any(t in observations for j in used for t in followups.get(j, ()))
        total += 1
        interpreted += bool(used)
        further_tests += followup
        receipts = {nodes[e]["time"] for e in results if judgments.get(e)}
        depth = max(depth, len(receipts))
    return total, np.array([interpreted, further_tests]), depth


def hypothesis_measures(graph):
    """Use the same qualifying tests and judgments for panels d and f."""
    count, used, depth = hypothesis_counts(
        orjson.loads(graph["nodes_json"]), orjson.loads(graph["edges_json"])
    )
    if not count:
        return (np.nan, np.nan), 0
    return 100 * (used / count), depth


@dataclass
class Comparison:
    rates: tuple
    gaps: tuple


def comparisons(tasks, refusals, values):
    """Estimate panel d or e on model-task pairs represented in all three arms."""
    counts = np.isfinite(values[..., 0]).sum(axis=3)
    shared = (counts > 0).all(axis=2)
    rates = np.full((*counts.shape, values.shape[-1]), np.nan)
    rates[shared] = np.nansum(values, axis=3)[shared] / counts[shared][..., None]
    means, draws = task_bootstrap(tasks, refusals, rates, eligible=shared)
    gaps = means[:, 2:] - means[:, :2]
    paired = draws[:, :, 2:] - draws[:, :, :2]
    rates_ci = (means, *np.percentile(draws, INTERVAL_PERCENTILES, axis=1))
    gaps_ci = (gaps, *np.percentile(paired, INTERVAL_PERCENTILES, axis=1))
    return [
        Comparison(
            tuple(v[..., k] for v in rates_ci), tuple(v[..., k] for v in gaps_ci)
        )
        for k in range(values.shape[-1])
    ]


def scientist_estimates(tasks, refusals, pass_rates, coverage):
    """Add two Opus 4.7 baselines without changing the six-model estimates."""
    index = {t: i for i, t in enumerate(tasks)}
    agents = list(SCIENTISTS)
    opus = list(MODELS).index(OPUS)
    wins = np.full((len(tasks), len(agents)), np.nan)
    with (DATA_DIR / "agent_scientist_passes.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            i = index[task(r)]
            if r["model"] != OPUS or np.isfinite(wins[i]).any():
                raise ValueError(f"Unexpected pass counts for {task(r)}")
            wins[i] = [int(r[agent]) for agent in agents]
    if not ((wins >= 0) & (wins <= 5)).all():
        raise ValueError("Check the Opus 4.7 task scores")

    shares = np.full((*wins.shape, 5, 2), np.nan)
    trace_ids = set()
    with (DATA_DIR / "agent_scientist_hypotheses.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            trial = int(r["trial"])
            key = index[task(r)], agents.index(r["agent"]), trial
            if (
                r["model"] != OPUS
                or not 0 <= trial < 5
                or r["trace_id"] in trace_ids
                or np.isfinite(shares[key]).any()
            ):
                raise ValueError(f"Unexpected or duplicate baseline trial {key}")
            total, interpreted, followup = (
                int(r[k]) for k in ("hypotheses", "interpreted", "followup")
            )
            if not (0 <= followup <= interpreted <= total and total > 0):
                raise ValueError(f"Invalid hypothesis counts for {key}")
            trace_ids.add(r["trace_id"])
            shares[key] = 100 * np.array([interpreted, followup]) / total
    if not np.isfinite(shares).all():
        raise ValueError("Missing Opus 4.7 hypothesis trials")

    def interval(scores, eligible=None):
        # Resample in model order to reuse the other scaffolds' exact task draws.
        kept, draws = next(
            (ids, sample)
            for m, ids, sample in task_samples(tasks, refusals, eligible)
            if m == OPUS
        )
        bounds = np.percentile(scores[draws].mean(axis=1), INTERVAL_PERCENTILES, axis=0)
        return np.stack((scores[kept].mean(axis=0), *bounds))

    # All scientist trials contain hypotheses. Require a trial with hypotheses
    # in each of the other three arms as well for the two panel d measures.
    shared = np.isfinite(coverage[..., 0]).any(axis=3).all(axis=2)
    if len(tasks) != 42 or shared[:, opus].sum() != 38:
        raise ValueError("Check the task denominators in panels c and d")
    gaps = 100 * (pass_rates[:, opus, 2, None] ** 5 - (wins / 5) ** 5)
    results = interval(shares.mean(axis=2), shared)
    return {
        "performance": interval(gaps),
        "interpreted": results[..., 0],
        "followup": results[..., 1],
    }


def measurements():
    """Compute panels c through f from the same five matched trials per cell."""
    tasks, refusals, pass_rates = matched_tasks()
    shape = (*pass_rates.shape, 5)
    coverage = np.full((*shape, 2), np.nan)
    errors = np.full((*shape, len(ERRORS)), np.nan)
    depth = np.full(shape, -1, int)
    for row, graph in matched_traces():
        model = row["model"]
        arm = "native" if row["agent"] == NATIVE[model] else row["agent"]
        idx = (
            tasks.index(task(row)),
            list(MODELS).index(model),
            AGENTS.index(arm),
            row["trial"],
        )
        if not 0 <= row["trial"] < 5 or depth[idx] != -1:
            raise ValueError(f"Unexpected or duplicate trial {idx}")
        coverage[idx], depth[idx] = hypothesis_measures(graph)
        status = [row["check_" + k] for k in ERRORS]
        if not set(status) <= {"present", "absent", "uncertain"}:
            raise ValueError(f"Unknown check status for {idx}")
        errors[idx] = [100 if s == "present" else 0 for s in status]

    expected = np.array(
        [[m != OPUS_55 or t not in refusals for m in MODELS] for t in tasks]
    )
    np.testing.assert_array_equal(
        depth >= 0, np.broadcast_to(expected[..., None, None], shape)
    )
    performance = differences(tasks, refusals, 100 * pass_rates**5)
    panels = comparisons(tasks, refusals, coverage)
    checks = comparisons(tasks, refusals, errors)
    hits = depth[..., None] >= THRESHOLDS
    by_model = estimates(tasks, refusals, 100 * hits.mean(axis=3))
    extra = scientist_estimates(tasks, refusals, pass_rates, coverage)
    return performance, panels, checks, tuple(v[-1] for v in by_model), extra
