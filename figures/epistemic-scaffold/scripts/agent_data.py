"""Scaffold appendix estimates from the same releases and matched cells as feedback.py."""

import csv
from collections import defaultdict
from math import comb

import metrics
import numpy as np
import sources as s

# isort: split
# sources locates the sibling annotation scripts.
from prevalence import GROUPS, rates
from scientist_baselines import LABELS, OPUS

FIELDS = [key for group in GROUPS.values() for key in group]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pass_rates(wins, k):
    """Percent of k-subsets with at least one success and with all successes."""
    n = comb(5, k)
    return 100 * (n - comb(5 - wins, k)) / n, 100 * comb(wins, k) / n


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
    """S4 only. Count successes in the same five replicate slots per retained Opus task."""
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
