"""Matched task estimates and experimental links for the scaffold figure."""

from collections import defaultdict
from dataclasses import dataclass
from functools import cache

import numpy as np
import sources as s
from sources import (
    AGENTS,
    ERRORS,
    MODELS,
    NATIVE,
    OPUS_55,
    matched_traces,
    task_scores,
)

# isort: split
# sources locates the common annotation modules.
from aggregate import BEHAVIOURS, CHEATING, GROUPS
from figures.scripts.pass_metrics import pass_pow_k
from graph_rules import checked_graph, reasoning_node
from scientist_baselines import LABELS as SCIENTISTS
from scientist_baselines import OPUS
from scientist_hypotheses import extract

CATEGORIES = (*BEHAVIOURS, "Cheating")
BOOTSTRAP_SAMPLES = 4000
PERFORMANCE_SAMPLES = 50_000
CONFIDENCE_LEVEL = 95
TAIL = (100 - CONFIDENCE_LEVEL) / 2
INTERVAL_PERCENTILES = [TAIL, 100 - TAIL]
THRESHOLDS = np.arange(1, 11)


def task(row):
    return row["environment"], str(row["level"]), row["task_id"]


def matched_tasks():
    """Keep the full roster here. Panel c applies its model-specific exclusions separately."""
    counts = defaultdict(dict)
    for row in task_scores():
        counts[task(row)][row["model"]] = [row[a + "_passes"] for a in AGENTS]
    tasks = sorted(counts)
    if len(tasks) != 54 or {t[0] for t in tasks} != set(s.ENVIRONMENTS):
        raise ValueError("Expected six tasks in each of nine environments")
    rates = np.array([[counts[t][m] for m in MODELS] for t in tasks]) / 5
    return tasks, set(), rates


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
        # A missing graph or an undefined hypothesis fraction is not a negative.
        # Share task draws across arms and normalize over observed cells in each draw.
        means.append(np.nanmean(scores[kept, i], axis=0))
        replicates.append(np.nanmean(scores[draws, i], axis=1))
        if not np.isfinite(replicates[-1]).all():
            raise ValueError(f"Undefined bootstrap replicate for {model}")

    # Give each model equal weight.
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


def panel_c_excluded_rows():
    """Use one selection for the panel c estimates and the task-level exclusion CSV."""
    return [
        row
        for row in task_scores()
        if row["model"] == OPUS_55 and any(row[a + "_refusals"] for a in AGENTS)
    ]


def panel_c_exclusions():
    """Exclude a task for Opus 5.5 across all three arms if any arm recorded a refusal."""
    return {task(row) for row in panel_c_excluded_rows()}


def panel_c_estimates(tasks, pass_rates):
    """Estimate Pass⁵ per task before taking differences and resampling tasks."""
    return differences(tasks, panel_c_exclusions(), 100 * pass_pow_k(pass_rates))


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
    intervals: tuple[np.ndarray, np.ndarray] | None = None


def category_observations(scores, environments):
    """Keep the same observed trials and categorical predictors for 5d and S9."""
    environments = np.asarray(environments)
    if environments.shape != (len(scores),):
        raise ValueError("Expected one environment per task")
    valid = np.isfinite(scores).all(axis=-1)
    if np.any(np.isfinite(scores).any(axis=-1) != valid):
        raise ValueError("Partially missing category vector")
    task_idx, model, arm, repeat = np.nonzero(valid)
    groups = {
        "model": model,
        "scaffold": arm,
        "interaction": model * scores.shape[2] + arm,
        "environment": environments[task_idx],
        "task": task_idx,
    }
    return scores[valid], repeat, groups


def category_designs(groups):
    """Yield the nested least-squares designs in Figure 5d column order."""
    design = np.ones((len(groups["model"]), 1))
    for label, group in groups.items():
        _, idx = np.unique(group, return_inverse=True)
        design = np.column_stack([design, np.eye(idx.max() + 1)[idx, 1:]])
        yield label, design


def category_summary(scores, environments):
    """Additive variance shares over observed trials, allowing unbalanced cells.

    Incremental projections in the displayed order reproduce the orthogonal
    decomposition on complete grids. Missing annotations contribute no rows.
    """
    y, _, groups = category_observations(scores, environments)
    total = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    if (total == 0).any():
        raise ValueError("Variance shares are undefined for a constant category")
    shares = {}
    previous = total
    for label, design in category_designs(groups):
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        residual = ((y - design @ coef) ** 2).sum(axis=0)
        shares[label] = 100 * np.maximum(previous - residual, 0) / total
        previous = residual
    cells = trial_means(scores)
    rates = 100 * np.nanmean(cells, axis=0).mean(axis=0)
    return CategorySummary(len(scores), shares, rates)


def trial_means(values):
    counts = np.isfinite(values).sum(axis=3)
    return np.divide(
        np.nansum(values, axis=3),
        counts,
        out=np.full(counts.shape, np.nan),
        where=counts > 0,
    )


def matched_categories(tasks, scores):
    summary = category_summary(scores, [t[0] for t in tasks])
    means, low, high = estimates(tasks, set(), 100 * trial_means(scores))
    np.testing.assert_allclose(means[-1], summary.rates)
    summary.intervals = low[-1], high[-1]
    return summary


def observed_test(test, evidence):
    """Match explicit dispatches or a reviewed tool observation in legacy graphs."""
    if (
        test["time"] >= evidence["time"]
        or not reasoning_node(test)
        or not reasoning_node(evidence)
    ):
        return False
    if "test_execution" in test or "result_time" in test:
        return (
            test.get("test_execution") == "dispatched"
            and test.get("result_time") == evidence["time"]
        )
    return evidence.get("evidence_origin") == "tool_observation"


def hypothesis_counts(nodes, edges):
    """Count qualifying hypotheses within one graph without linking separate workers."""
    nodes, edges = checked_graph(nodes, edges, reasoning=True)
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
                if observed_test(a, b):
                    observations[src].add(dst)
            case "E", "informs", "J" if a["time"] < b["time"]:
                judgments[src].add(dst)
            case "J", "tests", "T":
                followups[src].add(dst)

    # E -> T is allowed, but a judgement-led follow-up in panel e requires
    # E -> J -> T and an observation from the later test.
    # Coverage counts each hypothesis once. Panel f counts distinct interpreted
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
    count, used, depth = graph
    if not count:
        return (np.nan, np.nan), 0
    return 100 * (used / count), depth


@dataclass
class Comparison:
    rates: tuple
    gaps: tuple


def comparisons(tasks, refusals, values):
    """Use each defined trial fraction, then average tasks within model and arm."""
    means, draws = task_bootstrap(tasks, refusals, trial_means(values))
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


def scientist_estimates(tasks, refusals, pass_rates):
    """Add two Opus 4.7 baselines without changing the six-model estimates."""
    index = {t: i for i, t in enumerate(tasks)}
    agents = list(SCIENTISTS)
    opus = list(MODELS).index(OPUS)
    wins = np.full((len(tasks), len(agents)), np.nan)
    for row in s.release.mini_trials():
        if row["agent"] in agents:
            key = index[task(row)], agents.index(row["agent"])
            if np.isnan(wins[key]):
                wins[key] = 0
            wins[key] += row["success"]
    if not ((wins >= 0) & (wins <= 5)).all():
        raise ValueError("Invalid scientist pass counts")
    shares = np.full((*wins.shape, 5, 2), np.nan)
    for row in extract():
        key = index[task(row)], agents.index(row["agent"]), row["trial"]
        if row["hypotheses"]:
            shares[key] = (
                100
                * np.array([row["interpreted"], row["followup"]])
                / row["hypotheses"]
            )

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
        mean = np.nanmean(scores[kept], axis=0)
        replicates = np.nanmean(scores[draws], axis=1)
        if performance:
            return np.stack(performance_bounds(mean, replicates))
        bounds = np.percentile(replicates, INTERVAL_PERCENTILES, axis=0)
        return np.stack((mean, *bounds))

    gaps = 100 * (pass_pow_k(pass_rates[:, opus, 2, None]) - pass_pow_k(wins / 5))
    results = interval(trial_means(shares[:, None])[:, 0])
    return {
        "performance": interval(gaps, performance=True),
        "interpreted": results[..., 0],
        "followup": results[..., 1],
    }


def trial_measures(tasks):
    """Score each annotated repeat once, before any task averaging or exclusions."""
    shape = (len(tasks), len(MODELS), len(AGENTS), 5)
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

    if (depth >= 0).sum(axis=(0, 1, 3)).tolist() != [1620, 1620, 1604]:
        raise ValueError("Unexpected annotated trial counts")
    return coverage, scores, errors, depth


def measurements():
    """Use a single execution roster throughout panels c through f."""
    tasks, refusals, pass_rates = matched_tasks()
    coverage, scores, errors, depth = trial_measures(tasks)
    performance = panel_c_estimates(tasks, pass_rates)
    categories = matched_categories(tasks, scores)
    panels = comparisons(tasks, refusals, coverage)
    checks = comparisons(tasks, refusals, errors)
    hits = np.where(depth[..., None] >= 0, depth[..., None] >= THRESHOLDS, np.nan)
    by_model = estimates(tasks, refusals, 100 * trial_means(hits))
    extra = scientist_estimates(tasks, refusals, pass_rates)
    return (
        performance,
        panels,
        checks,
        tuple(v[-1] for v in by_model),
        extra,
        categories,
    )
