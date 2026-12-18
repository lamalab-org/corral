"""Descriptive decomposition, reproducibility stratification, and observational replay estimators.

Provides reusable, domain-agnostic statistical primitives for analyzing
collections of scored scientific-agent trajectories:

- **Additive pass-rate decomposition** (``decompose_pass_gain``): splits
  any pass-rate shift into mutually exclusive no-logged-evidence
  (``IG < threshold``), evidence-aligned, and high-deficit pathways whose deltas
  sum to the total pass-rate change.
- **Reproducibility stratification** (``warrant_reproducibility_curve``):
  groups complete ``k``-trial cells keyed by ``(model, harness, env, level, task_id)``
  and estimates ``pass@k``, ``pass^k``, and conditional repeatability ``P(all k | >= 1)``
  with task-clustered bootstrap 95% confidence intervals. Note: across-task
  stratification reflects both task difficulty and support; pair with within-task
  answer-agnostic models for causal or predictive inference.
- **Observational within-cell gate replays**
  (``within_cell_guardrail_counterfactual``, ``skip_gate_counterfactual``,
  ``garbling_gate_counterfactual``): summarizes mixed cells where the identical
  ``(model, scaffold, env, level, task_id)`` exhibits both ungated and gated
  rollouts. Because agents self-select into skipping or garbling, these are
  observational within-cell contrasts rather than randomized causal effects.
- **Normalized progress aggregation** (``normalized_progress_bifurcation``):
  aggregates resampled ``P_peak(u)`` and ``P_submitted(u)`` trajectories over
  normalized progress ``u in [0, 1]`` with pointwise 95% confidence intervals.
- **Leave-one-family-out task difficulty** (``out_of_family_task_difficulty``):
  computes out-of-family task difficulty keyed by ``(env, level, task_id)`` so
  difficulty stratification does not include a model family's own outcomes.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

DEFAULT_WARRANT_TIERS: tuple[tuple[str, float, float], ...] = (
    ("<25%", 0.0, 0.25),
    ("25-60%", 0.25, 0.60),
    ("60-85%", 0.60, 0.85),
    (">=85%", 0.85, 1.01),
)


@dataclass(frozen=True)
class PassOutcomeBreakdown:
    """Mutually exclusive breakdown of passing outcomes inside one cohort."""

    n_traces: int
    pass_total_pct: float
    pass_shortcut_pct: float
    pass_verified_aligned_pct: float
    pass_verified_garbled_pct: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class PassGainDecomposition:
    """Exact additive decomposition of a pass-rate shift between two cohorts."""

    baseline: PassOutcomeBreakdown
    comparison: PassOutcomeBreakdown
    delta_total_pp: float
    delta_shortcut_pp: float
    delta_verified_aligned_pp: float
    delta_verified_garbled_pp: float
    shortcut_share_pct: float
    verified_aligned_share_pct: float
    verified_garbled_share_pct: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class WarrantReproducibilityTier:
    """Reproducibility summary for one Bayesian warrant tier over k-trial cells."""

    label: str
    n_cells: int
    n_solved_once: int
    pass_at_1_pct: float
    pass_at_k_pct: float
    pass_pow_k_pct: float
    pass_pow_k_ci: tuple[float, float]
    cond_repro_pct: float
    cond_repro_ci: tuple[float, float]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class GuardrailCounterfactualResult:
    """Exact within-cell counterfactual pass-rate lift for a runtime gate."""

    n_mixed_cells: int
    n_tasks: int
    mean_pass_ungated_pct: float
    mean_pass_gated_pct: float
    within_cell_lift_pp: float
    ci_95: tuple[float, float]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class BifurcationCurve:
    """Pointwise mean and 95% normal confidence band across normalized progress."""

    n_traces: int
    grid: tuple[float, ...]
    mean_pct: tuple[float, ...]
    ci_low_pct: tuple[float, ...]
    ci_high_pct: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        return asdict(self)


def _float_field(row: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    val = row.get(key)
    if val is None:
        return default
    return float(val)


def _passed_bool(row: Mapping[str, Any], passed_key: str = "passed") -> bool:
    return bool(row.get(passed_key, False))


def _composite_key(row: Mapping[str, Any], keys: Sequence[str]) -> tuple[str, ...]:
    return tuple(str(row.get(k, "")) for k in keys)


def task_clustered_bootstrap_ci(
    task_values: Mapping[Any, Sequence[float]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute mean and percentile 95% CI resampling uniformly over task clusters.

    Each task cluster is first reduced to its within-task mean so every unique
    task receives equal weight regardless of how many cells or models appear in
    that task.
    """
    keys = sorted(task_values.keys(), key=str)
    valid_means = [
        float(np.mean(task_values[k])) for k in keys if len(task_values[k]) > 0
    ]
    if not valid_means:
        return 0.0, 0.0, 0.0
    arr = np.asarray(valid_means, dtype=float)
    point = float(arr.mean())
    if len(arr) == 1 or n_boot <= 0:
        return point, point, point
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def summarize_pass_breakdown(
    rows: Sequence[Mapping[str, Any]],
    *,
    ig_threshold: float = 1e-6,
    garbling_threshold: float = 0.25,
    passed_key: str = "passed",
    ig_key: str = "ig_bits",
    deficit_key: str = "deficit_at_submit",
    garbled_flag_key: str | None = "arch_dogmatist",
) -> PassOutcomeBreakdown:
    """Partition passing traces into shortcut, verified-aligned, and garbled sets."""
    n = len(rows)
    if n == 0:
        return PassOutcomeBreakdown(0, 0.0, 0.0, 0.0, 0.0)
    n_pass = 0
    n_shortcut = 0
    n_aligned = 0
    for row in rows:
        if not _passed_bool(row, passed_key):
            continue
        n_pass += 1
        ig = _float_field(row, ig_key, 0.0)
        if ig < ig_threshold:
            n_shortcut += 1
            continue
        deficit = _float_field(row, deficit_key, 0.0)
        flagged = bool(row.get(garbled_flag_key)) if garbled_flag_key else False
        if deficit < garbling_threshold and not flagged:
            n_aligned += 1
    n_garbled = n_pass - n_shortcut - n_aligned
    scale = 100.0 / n
    return PassOutcomeBreakdown(
        n_traces=n,
        pass_total_pct=n_pass * scale,
        pass_shortcut_pct=n_shortcut * scale,
        pass_verified_aligned_pct=n_aligned * scale,
        pass_verified_garbled_pct=n_garbled * scale,
    )


def decompose_pass_gain(
    baseline_rows: Sequence[Mapping[str, Any]],
    comparison_rows: Sequence[Mapping[str, Any]],
    *,
    ig_threshold: float = 1e-6,
    garbling_threshold: float = 0.25,
    passed_key: str = "passed",
    ig_key: str = "ig_bits",
    deficit_key: str = "deficit_at_submit",
    garbled_flag_key: str | None = "arch_dogmatist",
) -> PassGainDecomposition:
    """Compute exact additive decomposition of a pass-rate change (in pp).

    The three component deltas always satisfy the exact identity::

        delta_shortcut_pp + delta_verified_aligned_pp + delta_verified_garbled_pp
            == delta_total_pp
    """
    base = summarize_pass_breakdown(
        baseline_rows,
        ig_threshold=ig_threshold,
        garbling_threshold=garbling_threshold,
        passed_key=passed_key,
        ig_key=ig_key,
        deficit_key=deficit_key,
        garbled_flag_key=garbled_flag_key,
    )
    comp = summarize_pass_breakdown(
        comparison_rows,
        ig_threshold=ig_threshold,
        garbling_threshold=garbling_threshold,
        passed_key=passed_key,
        ig_key=ig_key,
        deficit_key=deficit_key,
        garbled_flag_key=garbled_flag_key,
    )
    d_total = comp.pass_total_pct - base.pass_total_pct
    d_short = comp.pass_shortcut_pct - base.pass_shortcut_pct
    d_align = comp.pass_verified_aligned_pct - base.pass_verified_aligned_pct
    d_garb = comp.pass_verified_garbled_pct - base.pass_verified_garbled_pct
    denom = d_total if abs(d_total) > 1e-9 else math.nan
    return PassGainDecomposition(
        baseline=base,
        comparison=comp,
        delta_total_pp=d_total,
        delta_shortcut_pp=d_short,
        delta_verified_aligned_pp=d_align,
        delta_verified_garbled_pp=d_garb,
        shortcut_share_pct=0.0 if math.isnan(denom) else 100.0 * d_short / denom,
        verified_aligned_share_pct=0.0
        if math.isnan(denom)
        else 100.0 * d_align / denom,
        verified_garbled_share_pct=0.0 if math.isnan(denom) else 100.0 * d_garb / denom,
    )


def _summarize_reproducibility_tier(
    label: str,
    tier_cells: Sequence[tuple[tuple[str, ...], list[Mapping[str, Any]]]],
    *,
    trials_per_cell: int,
    passed_key: str,
    task_keys: Sequence[str],
    n_boot: int,
    seed: int,
) -> WarrantReproducibilityTier:
    pass_counts = [
        sum(1 for r in cell_rows if _passed_bool(r, passed_key))
        for _, cell_rows in tier_cells
    ]
    n_cells = len(pass_counts)
    n_solved_once = sum(1 for c in pass_counts if c >= 1)
    p1 = 100.0 * float(np.mean([c / trials_per_cell for c in pass_counts]))
    p_at_k = 100.0 * n_solved_once / n_cells
    n_all = sum(1 for c in pass_counts if c == trials_per_cell)
    p_pow_k = 100.0 * n_all / n_cells
    cond = 100.0 * n_all / n_solved_once if n_solved_once > 0 else 0.0

    tv_pow: dict[tuple[str, ...], list[float]] = defaultdict(list)
    tv_cond: dict[tuple[str, ...], list[float]] = defaultdict(list)
    for (_, cell_rows), count in zip(tier_cells, pass_counts, strict=True):
        task_id = _composite_key(cell_rows[0], task_keys)
        val = 100.0 if count == trials_per_cell else 0.0
        tv_pow[task_id].append(val)
        if count >= 1:
            tv_cond[task_id].append(val)

    _, pow_lo, pow_hi = task_clustered_bootstrap_ci(tv_pow, n_boot=n_boot, seed=seed)
    _, cond_lo, cond_hi = task_clustered_bootstrap_ci(
        tv_cond, n_boot=n_boot, seed=seed + 1
    )
    return WarrantReproducibilityTier(
        label=label,
        n_cells=n_cells,
        n_solved_once=n_solved_once,
        pass_at_1_pct=p1,
        pass_at_k_pct=p_at_k,
        pass_pow_k_pct=p_pow_k,
        pass_pow_k_ci=(pow_lo, pow_hi),
        cond_repro_pct=cond,
        cond_repro_ci=(cond_lo, cond_hi),
    )


def warrant_reproducibility_curve(
    rows: Sequence[Mapping[str, Any]],
    *,
    cell_keys: Sequence[str] = ("model_label", "harness", "env", "level", "task_id"),
    task_keys: Sequence[str] = ("env", "level", "task_id"),
    trials_per_cell: int = 5,
    ig_threshold: float = 1e-6,
    tiers: Sequence[tuple[str, float, float]] = DEFAULT_WARRANT_TIERS,
    passed_key: str = "passed",
    ig_key: str = "ig_bits",
    warrant_key: str = "p_submitted_final",
    unverified_label: str = "Unverified (IG=0)",
    n_boot: int = 1000,
    seed: int = 42,
) -> list[WarrantReproducibilityTier]:
    """Estimate k-trial reproducibility (pass^k & P(all k | >=1)) by warrant tier.

    Cells where every trial has ``IG < ig_threshold`` are placed in a dedicated
    unverified tier; cells with at least one non-flat trial are stratified by
    cell-mean submitted Bayesian warrant ``P_S``.
    """
    by_cell: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cell[_composite_key(row, cell_keys)].append(row)

    complete = [
        (key, cell_rows)
        for key, cell_rows in by_cell.items()
        if len(cell_rows) == trials_per_cell
    ]
    unverified: list[tuple[tuple[str, ...], list[Mapping[str, Any]]]] = []
    verified_buckets: dict[
        str, list[tuple[tuple[str, ...], list[Mapping[str, Any]]]]
    ] = {label: [] for label, _, _ in tiers}

    for key, cell_rows in complete:
        if all(_float_field(r, ig_key, 0.0) < ig_threshold for r in cell_rows):
            unverified.append((key, cell_rows))
            continue
        mean_warrant = float(
            np.mean([_float_field(r, warrant_key, 0.0) for r in cell_rows])
        )
        for label, lo, hi in tiers:
            if lo <= mean_warrant < hi:
                verified_buckets[label].append((key, cell_rows))
                break

    results: list[WarrantReproducibilityTier] = []
    if unverified:
        results.append(
            _summarize_reproducibility_tier(
                unverified_label,
                unverified,
                trials_per_cell=trials_per_cell,
                passed_key=passed_key,
                task_keys=task_keys,
                n_boot=n_boot,
                seed=seed,
            )
        )
    for idx, (label, _, _) in enumerate(tiers):
        bucket = verified_buckets[label]
        if bucket:
            results.append(
                _summarize_reproducibility_tier(
                    label,
                    bucket,
                    trials_per_cell=trials_per_cell,
                    passed_key=passed_key,
                    task_keys=task_keys,
                    n_boot=n_boot,
                    seed=seed + 10 * (idx + 1),
                )
            )
    return results


def within_cell_guardrail_counterfactual(
    rows: Sequence[Mapping[str, Any]],
    *,
    is_gated: Callable[[Mapping[str, Any]], bool],
    is_eligible: Callable[[Mapping[str, Any]], bool] | None = None,
    cell_keys: Sequence[str] = ("model_label", "harness", "env", "level", "task_id"),
    task_keys: Sequence[str] = ("env", "level", "task_id"),
    passed_key: str = "passed",
    n_boot: int = 2000,
    seed: int = 99,
) -> GuardrailCounterfactualResult:
    """Compute an observational within-cell contrast for a simulated runtime gate.

    Restricts to mixed ``cell_keys`` cells containing at least one ungated
    rollout and at least one gated rollout (among eligible rows). Because the
    split is post-treatment and agent-selected, interpret as a descriptive
    within-cell contrast rather than a randomized causal effect.
    """
    by_cell: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if is_eligible is not None and not is_eligible(row):
            continue
        by_cell[_composite_key(row, cell_keys)].append(row)

    deltas_by_task: dict[tuple[str, ...], list[float]] = defaultdict(list)
    ungated_rates: list[float] = []
    gated_rates: list[float] = []
    n_mixed = 0

    for cell_rows in by_cell.values():
        gated = [
            1.0 if _passed_bool(r, passed_key) else 0.0
            for r in cell_rows
            if is_gated(r)
        ]
        ungated = [
            1.0 if _passed_bool(r, passed_key) else 0.0
            for r in cell_rows
            if not is_gated(r)
        ]
        if not gated or not ungated:
            continue
        n_mixed += 1
        g_pct = 100.0 * float(np.mean(gated))
        u_pct = 100.0 * float(np.mean(ungated))
        gated_rates.append(g_pct)
        ungated_rates.append(u_pct)
        task_id = _composite_key(cell_rows[0], task_keys)
        deltas_by_task[task_id].append(g_pct - u_pct)

    if n_mixed == 0:
        return GuardrailCounterfactualResult(0, 0, 0.0, 0.0, 0.0, (0.0, 0.0))

    lift, lo, hi = task_clustered_bootstrap_ci(deltas_by_task, n_boot=n_boot, seed=seed)
    return GuardrailCounterfactualResult(
        n_mixed_cells=n_mixed,
        n_tasks=len(deltas_by_task),
        mean_pass_ungated_pct=float(np.mean(ungated_rates)),
        mean_pass_gated_pct=float(np.mean(gated_rates)),
        within_cell_lift_pp=lift,
        ci_95=(lo, hi),
    )


def skip_gate_counterfactual(
    rows: Sequence[Mapping[str, Any]],
    *,
    ig_threshold: float = 1e-6,
    ig_key: str = "ig_bits",
    cell_keys: Sequence[str] = ("model_label", "harness", "env", "level", "task_id"),
    task_keys: Sequence[str] = ("env", "level", "task_id"),
    passed_key: str = "passed",
    n_boot: int = 2000,
    seed: int = 99,
) -> GuardrailCounterfactualResult:
    """Observational within-cell contrast for requiring ``IG >= ig_threshold``."""
    return within_cell_guardrail_counterfactual(
        rows,
        is_gated=lambda r: _float_field(r, ig_key, 0.0) >= ig_threshold,
        cell_keys=cell_keys,
        task_keys=task_keys,
        passed_key=passed_key,
        n_boot=n_boot,
        seed=seed,
    )


def garbling_gate_counterfactual(
    rows: Sequence[Mapping[str, Any]],
    *,
    ig_threshold: float = 1e-6,
    garbling_threshold: float = 0.25,
    ig_key: str = "ig_bits",
    deficit_key: str = "deficit_at_submit",
    cell_keys: Sequence[str] = ("model_label", "harness", "env", "level", "task_id"),
    task_keys: Sequence[str] = ("env", "level", "task_id"),
    passed_key: str = "passed",
    n_boot: int = 2000,
    seed: int = 101,
) -> GuardrailCounterfactualResult:
    """Observational within-cell contrast for blocking ``deficit_at_submit >= threshold``."""
    return within_cell_guardrail_counterfactual(
        rows,
        is_eligible=lambda r: _float_field(r, ig_key, 0.0) >= ig_threshold,
        is_gated=lambda r: _float_field(r, deficit_key, 0.0) < garbling_threshold,
        cell_keys=cell_keys,
        task_keys=task_keys,
        passed_key=passed_key,
        n_boot=n_boot,
        seed=seed,
    )


def normalized_progress_bifurcation(
    curves: Sequence[Sequence[float]],
    *,
    scale_pct: bool = True,
) -> BifurcationCurve:
    """Aggregate equal-length normalized progress curves with pointwise 95% CIs."""
    if not curves:
        return BifurcationCurve(0, (), (), (), ())
    grid_len = len(curves[0])
    if grid_len == 0 or any(len(c) != grid_len for c in curves):
        msg = "All normalized progress curves must share the same non-zero length."
        raise ValueError(msg)
    mat = np.asarray(curves, dtype=float)
    if scale_pct:
        mat = mat * 100.0
    n = mat.shape[0]
    mean = mat.mean(axis=0)
    se = mat.std(axis=0, ddof=1) / math.sqrt(n) if n > 1 else np.zeros(grid_len)
    half = 1.96 * se
    grid = (
        tuple(float(v) for v in np.linspace(0.0, 1.0, grid_len))
        if grid_len > 1
        else (1.0,)
    )
    return BifurcationCurve(
        n_traces=n,
        grid=grid,
        mean_pct=tuple(float(v) for v in mean),
        ci_low_pct=tuple(float(v) for v in (mean - half)),
        ci_high_pct=tuple(float(v) for v in (mean + half)),
    )


def out_of_family_task_difficulty(
    rows: Sequence[Mapping[str, Any]],
    *,
    family_key: str = "family",
    task_keys: Sequence[str] = ("env", "level", "task_id"),
    passed_key: str = "passed",
) -> dict[tuple[tuple[str, ...], str], float]:
    """Compute strictly leave-one-family-out difficulty ``1 - pass_rate_other_families``.

    Returns a mapping ``(task_key_tuple, family) -> difficulty in [0, 1]``.
    A family's own pass outcomes never enter its difficulty estimate.
    """
    by_task_family: dict[tuple[tuple[str, ...], str], list[float]] = defaultdict(list)
    tasks: set[tuple[str, ...]] = set()
    families: set[str] = set()
    for row in rows:
        task_id = _composite_key(row, task_keys)
        fam = str(row.get(family_key, ""))
        tasks.add(task_id)
        families.add(fam)
        by_task_family[(task_id, fam)].append(
            1.0 if _passed_bool(row, passed_key) else 0.0
        )

    out: dict[tuple[tuple[str, ...], str], float] = {}
    for task_id in sorted(tasks):
        for fam in sorted(families):
            other_vals: list[float] = []
            for other_fam in families:
                if other_fam != fam:
                    other_vals.extend(by_task_family.get((task_id, other_fam), ()))
            if other_vals:
                out[(task_id, fam)] = 1.0 - float(np.mean(other_vals))
    return out


__all__ = [
    "DEFAULT_WARRANT_TIERS",
    "BifurcationCurve",
    "GuardrailCounterfactualResult",
    "PassGainDecomposition",
    "PassOutcomeBreakdown",
    "WarrantReproducibilityTier",
    "decompose_pass_gain",
    "garbling_gate_counterfactual",
    "normalized_progress_bifurcation",
    "out_of_family_task_difficulty",
    "skip_gate_counterfactual",
    "summarize_pass_breakdown",
    "task_clustered_bootstrap_ci",
    "warrant_reproducibility_curve",
    "within_cell_guardrail_counterfactual",
]
