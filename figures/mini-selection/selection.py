"""Replay the released Corral Mini choices, then evaluate the fixed IDs on a common scale."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from figures.scripts import figure_data as release
from figures.scripts.pass_metrics import pass_at_k, pass_pow_k
from scripts.corral_mini_common import (
    Stratum,
    candidate_metrics,
    material_losses,
    select,
)

DATA = release.FULL_REPORTS
KEY = ["environment", "level", "task_id", "agent", "model", "run_id"]
# Keep the original three groups for leave-one-model-out comparisons.
COLUMNS = {
    "claude-code__claude-opus-5-5": "Claude Code · Opus 5.5",
    "codex__gpt-5.6-sol": "Codex · GPT-5.6 Sol",
    "react__gpt-5.6-sol": "ReAct · GPT-5.6 Sol",
    "ai-scientist__claude-opus-5-5": "AI Scientist · Opus",
    "react__claude-opus-5-5": "ReAct · Opus 5.5",
    "react__kimi-k3": "ReAct · Kimi K3",
    "openhands__kimi-k3": "OpenHands · Kimi K3",
}


def read_json(name):
    return json.loads(release.verified(DATA, name).read_text())


def trial_scores():
    """Verify task aggregates and recover the actual scoring input for every row."""
    tasks = pd.read_parquet(release.shard(DATA, "tasks")).set_index(KEY)
    trials = pd.read_parquet(release.shard(DATA, "trials"))
    if (
        len(trials) != 7140
        or trials.execution_id.duplicated().any()
        or trials.duplicated([*KEY, "trial"]).any()
        or not trials.trial.isin(range(5)).all()
    ):
        raise ValueError("Invalid trial coverage in full reports")
    totals = trials.groupby(KEY).agg(
        passes=("success", "sum"),
        trials=("trial", "size"),
        input_tokens=("input_tokens", "sum"),
        output_tokens=("output_tokens", "sum"),
    )
    if not totals.trials.eq(5).all() or not totals.equals(
        tasks[totals.columns].sort_index()
    ):
        raise ValueError("Trial outcomes or token counts disagree with task summaries")
    manifest = read_json("corral_mini_v2.json")
    bank = read_json("stargazer_level_1.json")[0]["task_ids"]
    tasks = tasks.reset_index()
    replaced = (
        tasks.environment.eq("stargazer")
        & tasks.level.eq(1)
        & ~tasks.task_id.isin(bank)
    )
    unavailable = tasks.environment.eq("inference_opt") & tasks.task_id.isin(
        manifest["excluded_tasks"]["inference_opt"]
    )
    if not tasks.in_selection_pool.equals(~(replaced | unavailable)):
        raise ValueError("Incorrect task exclusions")
    pool = tasks[tasks.in_selection_pool].copy()
    prices = read_json("prices.json")
    pool["usd"] = (
        sum(
            pool[f"{kind}_tokens"]
            * pool.model.map(lambda name, key=kind: prices[name][key])
            for kind in ("input", "output")
        )
        / 1e6
    )
    pool["column"] = pool.agent + "__" + pool.model
    # Group only after pricing Opus 4.7 at its own rate.
    mixed = manifest["stargazer_refresh"]["mixed_column"]
    additions = pool.collection.eq("l1-v4-additions") & pool.agent.eq(mixed["agent"])
    if (
        additions.sum() != 4
        or not pool.loc[additions, "model"].eq(mixed["additions_model"]).all()
    ):
        raise ValueError("Unexpected AI Scientist replacement runs")
    pool.loc[additions, "column"] = mixed["agent"] + "__" + mixed["full_model"]
    p = pool.passes / 5
    pool["reliability"] = pass_pow_k(p)
    pool["success"] = pass_at_k(p)
    legacy = pool.environment.eq("resistor_network") & pool.agent.isin(
        ["codex", "claude-code", "openhands"]
    )
    if not np.allclose(
        pool.selection_pass_hat_5, np.where(legacy, p == 1, pool.reliability)
    ):
        raise ValueError("Historical selection score mismatch")
    return pool, manifest


def correlation(full, subset):
    """Treat equal means as ties despite floating-point summation order."""
    full, subset = np.round(full, 12), np.round(subset, 12)
    if np.ptp(full) == 0 or np.ptp(subset) == 0:
        return np.nan
    return float(spearmanr(full, subset).statistic)


def held_out_losses(stratum, columns, k, reliability):
    """Refit without each model group, including the unsaturated-task filter."""
    models = np.array([column.split("__")[1] for column in columns])
    lost = []
    for model in np.unique(models):
        training = np.flatnonzero(models != model)
        chosen = select(stratum, k, "rank_cost", training, exclude_saturated=True)
        if material_losses(
            reliability.mean(0),
            reliability[chosen].mean(0),
            involving=np.flatnonzero(models == model),
        ):
            lost.append(model)
    return ",".join(lost)


def compare():
    pool, manifest = trial_scores()
    expected = set(release.mini_tasks())
    levels, scores = [], []
    selected = set()
    k = manifest["tasks_per_level"]
    columns = sorted(COLUMNS)
    agents = np.arange(len(columns))
    for (env, level), group in pool.groupby(["environment", "level"]):
        matrix = group.pivot(  # noqa: PD010 - duplicate task/column pairs must fail
            index="task_id",
            columns="column",
            values=["selection_pass_hat_5", "usd", "passes", "reliability", "success"],
        ).sort_index(axis=1)
        if list(matrix.usd.columns) != columns or matrix.isna().any().any():
            raise ValueError(f"Incomplete selection grid for {env}/{level}")
        stratum = Stratum(
            matrix.index.to_numpy(),
            matrix.selection_pass_hat_5.to_numpy(),
            matrix.usd.to_numpy(),
            matrix.passes.to_numpy() > 0,
        )
        chosen = select(
            stratum,
            k,
            manifest["method"],
            agents,
            exclude_saturated=manifest["exclude_saturated"],
            seed=manifest["seed"],
        )
        ids = stratum.tasks[chosen].tolist()
        declared = manifest["tasks_by_environment"][env][f"level_{level}"]
        if ids != declared or not group.in_mini_v2.equals(group.task_id.isin(ids)):
            raise ValueError(
                f"Corral Mini mismatch for {env}/{level}: {ids} vs {declared}"
            )
        selected.update((env, str(level), task) for task in ids)

        combos, rho, cost, *_ = candidate_metrics(stratum, k, agents)
        best = cost[rho == rho.max()]
        if not np.isclose(stratum.costs[chosen].sum(), best.min(), rtol=0, atol=1e-8):
            raise ValueError("Selected set did not minimize cost at the best rank")
        reliability = matrix.reliability.to_numpy()
        levels.append(
            {
                "environment": env,
                "level": level,
                "tasks": len(matrix),
                "selected": ",".join(ids),
                "unsaturated": int((~stratum.solved.all(1)).sum()),
                "eligible_sets": len(combos),
                "best_rank_sets": len(best),
                "cheapest_sets": int((best == best.min()).sum()),
                "full_usd": stratum.costs.sum(),
                "mini_usd": stratum.costs[chosen].sum(),
                "mean_best_usd": best.mean(),
                "max_best_usd": best.max(),
                "spearman": correlation(
                    reliability.mean(0), reliability[chosen].mean(0)
                ),
                "held_out_losses": held_out_losses(stratum, columns, k, reliability),
            }
        )
        for col in columns:
            row = {"environment": env, "level": level, "configuration": col}
            for metric in ("reliability", "success"):
                values = matrix[metric][col].to_numpy()
                row[f"full_{metric}"] = values.mean()
                row[f"mini_{metric}"] = values[chosen].mean()
            scores.append(row)
    if selected != expected or len(levels) != 18 or len(pool) != 196 * len(columns):
        raise ValueError("Selection differs from the published environment tasks")
    return pd.DataFrame(levels), pd.DataFrame(scores)
