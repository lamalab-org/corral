"""Scaffold appendix estimates from the same releases and matched cells as feedback.py."""

import csv
from collections import defaultdict
from math import comb

import metrics
import numpy as np
import sources as s
from responses import read_report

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
    """Keep scored tasks separate from the Opus 5.5 exclusions shown in S4."""
    tasks, refusals, raw = metrics.matched_tasks()
    common_refusals = refusals.intersection(tasks)
    excluded = []
    for r in s.task_scores():
        if r["model"] == metrics.OPUS_55 and metrics.task(r) in common_refusals:
            entry = {
                key: r[key] for key in ("environment", "level", "model", "task_id")
            }
            for arm in s.AGENTS:
                entry[arm + "_refusals"] = int(r[arm + "_refusals"])
            excluded.append(entry)
    rows = []
    for i, model in enumerate(s.MODELS):
        for t, (env, level, task_id) in enumerate(tasks):
            if model == metrics.OPUS_55 and tasks[t] in refusals:
                continue
            row = {
                "environment": env,
                "level": level,
                "model": model,
                "task_id": task_id,
            }
            for j, agent in enumerate(s.AGENTS):
                row[agent] = round(5 * raw[t, i, j])
            rows.append(row)
    return rows, excluded


def scientist_passes(tasks):
    """S4 only. Count successes in the same five replicate slots per retained Opus task."""
    keys = sorted(metrics.task(t) for t in tasks if t["model"] == OPUS)
    if len(set(keys)) != 42 or len(keys) != 42:
        raise ValueError("Expected 42 distinct Opus 4.7 tasks")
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
            if index in runs or r["success"] not in ("True", "False"):
                raise ValueError(f"Duplicate or invalid {r['agent']} trial for {key}")
            runs[index] = r["success"] == "True"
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


def react_flags():
    """Verify the suspected Circuit refusal shown in S4.

    The ReAct report lacks a provider stop reason. Empty replies alone do not
    change task selection or count as a refusal.
    """
    tasks, refusals, _ = metrics.matched_tasks()
    reviewed = {
        ("resistor_network", "2", "task_0"): (
            "suspected_refusal",
            4,
            "5faffc9a4b3652aece6862e413b846c7605ac4c3ef3906d7db36783ce1a17f08",
        ),
    }
    rows = []
    for task, (status, trial_index, sha) in reviewed.items():
        if task not in tasks:
            raise ValueError(f"ReAct flag outside the S4 task set: {task}")
        env, level, task_id = task
        path = f"reports/{env}/mini-v2/level_{level}/react__{metrics.OPUS_55}/report.json.gz"
        trial = read_report(path, sha)[task_id]["trials"][trial_index]
        empty = sum(
            m["role"] == "assistant"
            and not (m.get("content") or "").strip()
            and not m.get("tool_calls")
            for m in trial["messages"]
        )
        if not empty or "interaction budget" not in trial["error_message"]:
            raise ValueError(f"Review ReAct flag for {task}")
        rows.append(
            {
                "model": metrics.OPUS_55,
                "environment": env,
                "level": level,
                "task_id": task_id,
                "status": status,
                "trial_index": trial_index,
                "empty_replies": empty,
                "excluded": task in refusals,
            }
        )
    return rows


def hypothesis_rates():
    """Give each trial with at least one hypothesis equal weight within its cell."""
    groups = defaultdict(list)
    columns = ["environment", "model", "nodes_json", "edges_json"]
    for row in s.table(s.EPI, s.manifest(s.EPI)["configs"]["default"], columns):
        shares, _ = metrics.hypothesis_measures(row)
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
    """Recover the matched traces by identity and keep all reviewed Epistemic trials separately."""
    tasks, refusals, _ = metrics.matched_tasks()
    cells = defaultdict(dict)
    all_epi = defaultdict(list)
    for source in (s.MINI, s.EPI):
        info = s.manifest(source)
        sample = info["panel_d"]
        omitted = set(sample["exclude_trace_ids"])
        columns = [*s.TRIAL_COLUMNS[:7], *FIELDS]
        if source == s.EPI:
            columns.append("in_matched_sample")
        for config in sample.get("indicator_configs", ["default"]):
            for row in s.table(source, info["configs"][config], columns):
                model, arm = row["model"], row["agent"]
                keep = row["trace_id"] not in omitted
                if source == s.EPI:
                    if row["in_matched_sample"] != keep:
                        raise ValueError("Inconsistent Epistemic sample flags")
                    all_epi[row["environment"], model, arm].append(row)
                if not keep:
                    continue
                if arm == s.NATIVE[model]:
                    arm = "native"
                key = metrics.task(row), model, arm
                if row["trial"] in cells[key]:
                    raise ValueError(f"Duplicate reviewed trial in {key}")
                cells[key][row["trial"]] = row

    matched = defaultdict(list)
    values = np.full((len(tasks), len(s.MODELS), 3, len(FIELDS)), np.nan)
    for i, task in enumerate(tasks):
        for j, model in enumerate(s.MODELS):
            if model == metrics.OPUS_55 and task in refusals:
                continue
            for k, arm in enumerate(s.AGENTS):
                trials = cells.pop((task, model, arm))
                if sorted(trials) != list(range(5)):
                    raise ValueError(
                        f"Missing reviewed trial for {task}, {model}, {arm}"
                    )
                matched[task[0], model, arm].extend(trials.values())
                values[i, j, k] = [
                    float(r.percent) for r in rates(trials.values()).values()
                ]
    if cells or sum(map(len, all_epi.values())) != 1424:
        raise ValueError("Unexpected reviewed trials")

    by_cell = []
    for scope, groups in (("matched", matched), ("all_epistemic", all_epi)):
        for (env, model, arm), group in sorted(groups.items()):
            item = {
                "sample": scope,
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
