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
from aggregate import BEHAVIOURS, CHEATING, GROUPS
from scientist_baselines import LABELS as SCIENTISTS
from scientist_baselines import OPUS

CATEGORIES = (*BEHAVIOURS, "Cheating")
OPUS_55 = "claude-opus-5-5"
BOOTSTRAP_SAMPLES = 4000
PERFORMANCE_SAMPLES = 50_000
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


def matched_tasks(*, performance=False):
    """Match all three scaffolds and identify Opus refusals in the chosen release."""
    counts = defaultdict(dict)
    opus_refusals = set()
    for row in task_scores(performance=performance):
        key = task(row)
        model = row["model"]
        if model == OPUS_55 and any(int(row[f"{a}_refusals"] or 0) for a in AGENTS):
            opus_refusals.add(key)
        counts[key][model] = [float(row[f"{a}_passes"] or "nan") for a in AGENTS]

    tasks = sorted(counts)
    rates = np.array([[counts[t][m] for m in MODELS] for t in tasks]) / 5
    complete = np.isfinite(rates).all(axis=(1, 2))
    paired = [t for t, keep in zip(tasks, complete, strict=True) if keep]
    expected_opus = 21 if performance else 22
    if len(paired) != 42 or len(set(paired) - opus_refusals) != expected_opus:
        raise ValueError("Check task coverage and Opus 5.5 refusals")
    return paired, opus_refusals, rates[complete]


def task_samples(paired, opus_refusals, eligible=None, *, samples=BOOTSTRAP_SAMPLES):
    """Yield the same stratified task indices for shared and Opus-only comparisons."""
    rng = np.random.default_rng(554)

    @cache
    def resample(indices):
        # Share draws across models whenever the stratum has the same tasks.
        return rng.choice(indices, (samples, len(indices)))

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


def task_bootstrap(
    paired, opus_refusals, scores, *, eligible=None, samples=BOOTSTRAP_SAMPLES
):
    """Return each model's mean and paired stratified task replicates, then their average."""
    means, replicates = [], []
    for i, (model, kept, draws) in enumerate(
        task_samples(paired, opus_refusals, eligible, samples=samples)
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


def performance_bounds(means, replicates):
    """Panel c uses one bootstrap SE on each side of the observed mean."""
    # Both arrays end in a baseline axis. Replicates immediately precede it.
    se = replicates.std(axis=-2, ddof=1)
    return means, means - se, means + se


def differences(paired, opus_refusals, scores):
    """Subtract ReAct and Native from Epistemic before resampling paired tasks."""
    gaps = scores[:, :, 2:] - scores[:, :, :2]
    means, replicates = task_bootstrap(
        paired, opus_refusals, gaps, samples=PERFORMANCE_SAMPLES
    )
    return performance_bounds(means, replicates)


def trial_flags(row):
    """Use the same presence rules as the annotation figure, including uncertain checks."""
    present = {k for k in GROUPS["Graph breakdowns"] if row["pattern_" + k] > 0}
    for k in GROUPS["Per-trace checks"]:
        status = row["check_" + k]
        if status == "present":
            present.add(k)
        elif status not in ("absent", "uncertain"):
            raise ValueError(f"Unknown check status for {k} in {row['trace_id']}")
    return present


def category_scores(present):
    """Average indicators within each panel b category. Cheating is an any-flag rate."""
    return [
        *(len(present.intersection(g)) / len(g) for g in BEHAVIOURS.values()),
        not present.isdisjoint(CHEATING),
    ]


@dataclass
class CategorySummary:
    tasks: int
    variance: dict[str, np.ndarray]
    rates: np.ndarray


def category_summary(scores, environments):
    """Panel d uses complete tasks crossed with every model, scaffold and repeat.

    Give each task the same weight. The refusal exclusions leave different
    numbers of tasks in each environment. Use the environment mean at each
    task, then measure the remaining differences between tasks within it.
    """
    environments = np.asarray(environments)
    if environments.shape != (len(scores),):
        raise ValueError("Expected one environment per task")
    if not np.isfinite(scores).all():
        raise ValueError("Missing trials in the balanced category comparison")
    cells = scores.mean(axis=(0, 3))  # model x scaffold x category
    grand = cells.mean(axis=(0, 1))
    model = cells.mean(axis=1, keepdims=True) - grand
    scaffold = cells.mean(axis=0, keepdims=True) - grand
    effects = {
        "model": model,
        "scaffold": scaffold,
        "interaction": cells - grand - model - scaffold,
    }
    parts = {k: (effect**2).mean(axis=(0, 1)) for k, effect in effects.items()}
    total = scores.var(axis=(0, 1, 2, 3))
    task_means = scores.mean(axis=(1, 2, 3))
    env_means = np.empty_like(task_means)
    for env in np.unique(environments):
        group = environments == env
        env_means[group] = task_means[group].mean(axis=0)
    parts["environment"] = env_means.var(axis=0)
    parts["task"] = ((task_means - env_means) ** 2).mean(axis=0)
    # Interactions with tasks and differences among repeats are not plotted.
    residual = (
        scores
        - cells[None, :, :, None, :]
        - (task_means - grand)[:, None, None, None, :]
    )
    np.testing.assert_allclose(
        sum(parts.values()) + (residual**2).mean(axis=(0, 1, 2, 3)), total
    )
    if (total == 0).any():
        raise ValueError("Variance shares are undefined for a constant category")
    shares = {k: 100 * part / total for k, part in parts.items()}
    return CategorySummary(len(scores), shares, 100 * cells.mean(axis=0))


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

    # Panel e counts each hypothesis once. Panel f counts distinct interpreted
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
    """Use the same qualifying tests and judgments for panels e and f."""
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
    """Estimate rates on model-task pairs represented in all three arms."""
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

    def interval(scores, eligible=None, *, performance=False):
        # Resample in model order to reuse the other scaffolds' exact task draws.
        samples = PERFORMANCE_SAMPLES if performance else BOOTSTRAP_SAMPLES
        kept, draws = next(
            (ids, sample)
            for m, ids, sample in task_samples(
                tasks, refusals, eligible, samples=samples
            )
            if m == OPUS
        )
        mean = scores[kept].mean(axis=0)
        replicates = scores[draws].mean(axis=1)
        if performance:
            return np.stack(performance_bounds(mean, replicates))
        bounds = np.percentile(replicates, INTERVAL_PERCENTILES, axis=0)
        return np.stack((mean, *bounds))

    # All scientist trials contain hypotheses. Require a trial with hypotheses
    # in each of the other three arms as well for the two panel e measures.
    shared = np.isfinite(coverage[..., 0]).any(axis=3).all(axis=2)
    if len(tasks) != 42 or shared[:, opus].sum() != 38:
        raise ValueError("Check the task denominators in panels c and e")
    gaps = 100 * (pass_rates[:, opus, 2, None] ** 5 - (wins / 5) ** 5)
    results = interval(shares.mean(axis=2), shared)
    return {
        "performance": interval(gaps, performance=True),
        "interpreted": results[..., 0],
        "followup": results[..., 1],
    }


def measurements():
    """Use updated outcomes in c and the original reviewed traces in d through f."""
    tasks, refusals, _ = matched_tasks()
    performance_tasks, performance_refusals, pass_rates = matched_tasks(
        performance=True
    )
    if performance_tasks != tasks:
        raise ValueError("Panel c and the annotations must use the same task roster")
    shape = (*pass_rates.shape, 5)
    coverage = np.full((*shape, 2), np.nan)
    scores = np.full((*shape, len(CATEGORIES)), np.nan)
    # Retain the individual checks for the paper's numerical results.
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
        present = trial_flags(row)
        scores[idx] = category_scores(present)
        errors[idx] = [100 if k in present else 0 for k in ERRORS]

    expected = np.array(
        [[m != OPUS_55 or t not in refusals for m in MODELS] for t in tasks]
    )
    np.testing.assert_array_equal(
        depth >= 0, np.broadcast_to(expected[..., None, None], shape)
    )
    performance = differences(tasks, performance_refusals, 100 * pass_rates**5)
    complete = expected.all(axis=1)
    categories = category_summary(
        scores[complete], np.array([t[0] for t in tasks])[complete]
    )
    panels = comparisons(tasks, refusals, coverage)
    checks = comparisons(tasks, refusals, errors)
    hits = depth[..., None] >= THRESHOLDS
    by_model = estimates(tasks, refusals, 100 * hits.mean(axis=3))
    extra = scientist_estimates(tasks, refusals, pass_rates, coverage)
    return (
        performance,
        panels,
        checks,
        tuple(v[-1] for v in by_model),
        extra,
        categories,
    )
