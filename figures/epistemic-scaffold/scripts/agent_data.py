"""Scaffold appendix estimates from the same releases and matched cells as feedback.py."""

import csv
from collections import defaultdict

import metrics
import numpy as np
import sources as s

# isort: split
# sources locates the sibling annotation scripts.
from figures.scripts.pass_metrics import pass_at_k, pass_pow_k
from prevalence import GROUPS, rates
from scientist_baselines import LABELS, OPUS

FIELDS = [key for group in GROUPS.values() for key in group]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pass_rates(wins, k):
    """Task-level Pass@k and Pass^k in percent, using all five observations."""
    p = wins / 5
    return 100 * pass_at_k(p, k), 100 * pass_pow_k(p, k)


def predict_repeats(y, repeat, groups):
    """Fit each 5d design without the repeat being predicted, across all cells."""
    folds = [repeat == i for i in np.unique(repeat)]
    if len(folds) < 2:
        raise ValueError("Prediction requires at least two repeats")
    baseline = np.empty_like(y, dtype=float)
    for test in folds:
        baseline[test] = y[~test].mean(axis=0)

    predictions = {"mean": baseline}
    for factor, design in metrics.category_designs(groups):
        estimates = np.empty_like(baseline)
        # The interaction and nested task columns are redundant by construction.
        # A further loss of rank would leave some test contrasts unidentified.
        rank = np.linalg.matrix_rank(design)
        for test in folds:
            coef, _, train_rank, _ = np.linalg.lstsq(
                design[~test], y[~test], rcond=None
            )
            if train_rank != rank:
                raise ValueError(
                    f"Unidentifiable {factor} prediction in held-out repeat"
                )
            estimates[test] = design[test] @ coef
        predictions[factor] = estimates
    return predictions


def prediction_tables(scores, environments):
    """Pool squared errors across trials before taking ratios. Keep signed gains."""
    fitted = sum(metrics.category_summary(scores, environments).variance.values())
    observed, repeat, groups = metrics.category_observations(scores, environments)
    predictions = predict_repeats(observed, repeat, groups)
    errors = {key: (observed - fit) ** 2 for key, fit in predictions.items()}
    baseline = errors["mean"].sum(axis=0)
    previous = baseline
    gains = {}
    for factor in groups:
        residual = errors[factor].sum(axis=0)
        gains[factor] = 100 * (previous - residual) / baseline
        previous = residual

    full = predictions["task"]
    folds = {}
    for i in np.unique(repeat):
        held = repeat == i
        null = errors["mean"][held].sum(axis=0)
        if (null == 0).any():
            raise ValueError(f"Zero baseline error for repeat {i}")
        folds[f"repeat_{i}"] = 100 * (1 - errors["task"][held].sum(axis=0) / null)

    values = {
        "fitted": fitted,
        "pooled": 100 * (1 - previous / baseline),
        **gains,
        **folds,
    }
    summary, calibration = [], []
    for j, category in enumerate(metrics.CATEGORIES):
        summary.append(
            {
                "category": category,
                "trials": len(observed),
                "negative": int((full[:, j] < 0).sum()),
                **{name: round(float(value[j]), 8) for name, value in values.items()},
            }
        )
        # Bin only after scoring individual trials. Use the raw linear predictions
        # even when they fall outside the range of the annotated scores.
        order = np.argsort(full[:, j], kind="stable")
        for decile, rows in enumerate(np.array_split(order, 10), 1):
            calibration.append(
                {
                    "category": category,
                    "decile": decile,
                    "trials": len(rows),
                    "predicted": round(float(full[rows, j].mean()), 10),
                    "observed": round(float(observed[rows, j].mean()), 10),
                }
            )
    return summary, calibration


def task_distributions():
    """Record refusal counts alongside task outcomes without discarding any attempts."""
    rows, flags = [], []
    for r in s.task_scores():
        key = {k: r[k] for k in ("environment", "level", "model", "task_id")}
        rows.append({**key, **{a: r[a + "_passes"] for a in s.AGENTS}})
        if any(r[a + "_refusals"] for a in s.AGENTS):
            flags.append(
                {**key, **{a + "_refusals": r[a + "_refusals"] for a in s.AGENTS}}
            )
    return rows, flags


def scientist_passes(tasks):
    """S5 only. Count successes in the same five replicate slots per retained Opus task."""
    keys = sorted(metrics.task(t) for t in tasks if t["model"] == OPUS)
    if len(set(keys)) != 54 or len(keys) != 54:
        raise ValueError("Expected 54 distinct Opus 4.7 tasks")
    trials = defaultdict(dict)
    for env in sorted({key[0] for key in keys}):
        for r in s.trial_index(env):
            if r["model"] != OPUS or r["agent"] not in LABELS:
                continue
            key = metrics.task(r)
            if key not in keys:
                continue
            runs = trials[key, r["agent"]]
            index = int(r["trial"])
            if index in runs or not isinstance(r["success"], bool):
                raise ValueError(f"Duplicate or invalid {r['agent']} trial for {key}")
            runs[index] = r["success"]
    rows = []
    for key in keys:
        env, level, task = key
        row = {"environment": env, "level": level, "model": OPUS, "task_id": task}
        for agent in LABELS:
            runs = trials[key, agent]
            if set(runs) != set(range(5)):
                raise ValueError(f"Expected trials 0 through 4 for {agent}, {key}")
            row[agent] = sum(runs.values())
        rows.append(row)
    return rows


def hypothesis_rates():
    """Give each trial with at least one hypothesis equal weight within its cell."""
    groups = defaultdict(list)
    for row in s.release.epistemic_trials():
        if not row["annotation_available"]:
            continue
        shares, _ = metrics.hypothesis_measures(s.graph_measures()[row["trace_id"]])
        groups[row["environment"], row["model"]].append(shares)
    rows = []
    for (env, model), shares in sorted(groups.items()):
        trials = np.asarray(shares)
        kept = trials[np.isfinite(trials).all(axis=1)]
        if not len(kept) or (kept[:, 0] < kept[:, 1]).any():
            raise ValueError(f"Check hypothesis links for {env}, {model}")
        interpreted, followup = kept.mean(axis=0)
        rows.append(
            {
                "environment": env,
                "model": model,
                "reviewed": len(trials),
                "with_hypotheses": len(kept),
                "interpreted_pct": interpreted,
                "further_test_pct": followup,
            }
        )
    return rows


def indicators():
    """Count every annotated trace and average estimates by task within arm."""
    tasks, refusals, _ = metrics.matched_tasks()
    cells = defaultdict(list)
    groups = defaultdict(list)
    for row, _ in s.matched_traces():
        model, arm = row["model"], s.arm(row)
        cells[metrics.task(row), model, arm].append(row)
        groups[row["environment"], model, arm].append(row)
    values = np.full((len(tasks), len(s.MODELS), 3, len(FIELDS)), np.nan)
    for (task, model, arm), trials in cells.items():
        key = tasks.index(task), list(s.MODELS).index(model), s.AGENTS.index(arm)
        values[key] = [float(r.percent) for r in rates(trials).values()]
    by_cell = []
    for (env, model, arm), group in sorted(groups.items()):
        item = {
            "sample": "matched",
            "environment": env,
            "model": model,
            "agent": arm,
            "traces": len(group),
        }
        item.update({name: r.positive for name, r in rates(group).items()})
        by_cell.append(item)
    return indicator_estimates(tasks, refusals, values), by_cell


def indicator_estimates(tasks, refusals, values, eligible=None):
    """Bootstrap one indicator at a time to limit peak memory."""
    stats = []
    for f, name in enumerate(FIELDS):
        means, draws = metrics.task_bootstrap(
            tasks, refusals, values[..., f], eligible=eligible
        )
        lo, hi = np.percentile(
            draws[:, :, 2:] - draws[:, :, :2], metrics.INTERVAL_PERCENTILES, axis=1
        )
        for i, model in enumerate([*s.MODELS, "mean"]):
            item = {"model": model, "indicator": name}
            for j, arm in enumerate(s.AGENTS):
                item[arm + "_pct"] = means[i, j]
                if j < 2:
                    item["vs_" + arm + "_pp"] = means[i, 2] - means[i, j]
                    item["vs_" + arm + "_lower_95"] = lo[i, j]
                    item["vs_" + arm + "_upper_95"] = hi[i, j]
            stats.append(item)
    return stats
