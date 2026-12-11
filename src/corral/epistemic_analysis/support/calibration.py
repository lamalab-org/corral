"""Nested task-grouped cross-validation for per-domain likelihood tempering beta_d.

Fits inverse-temperature scalars ``beta_d`` on scored ``SupportTrajectory`` objects
strictly out-of-fold grouped by ``task_id`` (zero task leakage across train/val
folds), correcting sequential correlated-evidence overconfidence without altering
within-domain model rankings.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .math_core import roc_auroc, softmax_log_weights

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .model import SupportTrajectory

DEFAULT_BETA_GRID: tuple[float, ...] = (
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.35,
    0.50,
    0.70,
    1.00,
    1.50,
    2.00,
)


@dataclass(frozen=True)
class DomainCalibrationResult:
    """Out-of-fold nested-CV calibration report for one scientific domain."""

    domain: str
    n_traces: int
    n_tasks: int
    n_folds: int
    best_beta_median: float
    fold_betas: tuple[float, ...]
    raw_log_loss: float
    oof_log_loss: float
    raw_ece: float
    oof_ece: float
    raw_auroc: float
    oof_auroc: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "n_traces": self.n_traces,
            "n_tasks": self.n_tasks,
            "n_folds": self.n_folds,
            "best_beta_median": round(self.best_beta_median, 4),
            "fold_betas": [round(b, 4) for b in self.fold_betas],
            "raw_log_loss": round(self.raw_log_loss, 4),
            "oof_log_loss": round(self.oof_log_loss, 4),
            "raw_ece": round(self.raw_ece, 4),
            "oof_ece": round(self.oof_ece, 4),
            "raw_auroc": round(self.raw_auroc, 4),
            "oof_auroc": round(self.oof_auroc, 4),
        }


def temper_submitted_probability(trajectory: SupportTrajectory, beta: float) -> float | None:
    """Exact closed-form re-tempering of final P_S(T) at inverse temperature ``beta``."""
    if trajectory.p_submitted_final is None or not trajectory.submitted_ids:
        return None
    p0 = trajectory.steps[0].posteriors
    pT = trajectory.final_step.posteriors
    b = max(1e-4, float(beta))
    eps = 1e-12

    if trajectory.mode == "bernoulli":
        vals: list[float] = []
        for cid in trajectory.submitted_ids:
            pi = min(1.0 - eps, max(eps, float(p0.get(cid, trajectory.prior_prob))))
            pt = min(1.0 - eps, max(eps, float(pT.get(cid, pi))))
            lo0 = math.log(pi / (1.0 - pi))
            lot = math.log(pt / (1.0 - pt))
            lo_b = lo0 + b * (lot - lo0)
            if lo_b >= 0.0:
                p_b = 1.0 / (1.0 + math.exp(-min(40.0, lo_b)))
            else:
                ez = math.exp(max(-40.0, lo_b))
                p_b = ez / (1.0 + ez)
            vals.append(p_b)
        return float(sum(vals) / len(vals)) if vals else None

    cids = list(pT.keys())
    log_w: list[float] = []
    for cid in cids:
        pi = min(1.0 - eps, max(eps, float(p0.get(cid, trajectory.prior_prob))))
        pt = min(1.0 - eps, max(eps, float(pT.get(cid, pi))))
        log_w.append(math.log(pi) + b * (math.log(pt) - math.log(pi)))
    probs = softmax_log_weights(log_w)
    pmap = dict(zip(cids, probs, strict=True))
    sub_id = trajectory.submitted_ids[0]
    return float(pmap.get(sub_id, 0.0))


def binary_log_loss(probs: Sequence[float], labels: Sequence[int]) -> float:
    if not probs:
        return float("nan")
    eps = 1e-7
    tot = 0.0
    for p, y in zip(probs, labels, strict=True):
        pc = min(1.0 - eps, max(eps, float(p)))
        tot -= math.log(pc) if y else math.log(1.0 - pc)
    return float(tot / len(probs))


def expected_calibration_error(
    probs: Sequence[float], labels: Sequence[int], *, n_bins: int = 10
) -> float:
    if not probs:
        return float("nan")
    n = len(probs)
    ece = 0.0
    for bi in range(n_bins):
        lo = bi / n_bins
        hi = (bi + 1) / n_bins
        idxs = [
            i
            for i, p in enumerate(probs)
            if (lo <= p <= hi if bi == n_bins - 1 else lo <= p < hi)
        ]
        if not idxs:
            continue
        mean_p = sum(probs[i] for i in idxs) / len(idxs)
        mean_y = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(mean_p - mean_y)
    return float(ece)


def _deterministic_task_folds(task_ids: Sequence[str], n_folds: int) -> dict[str, int]:
    uniq = sorted(set(task_ids))
    # Deterministic hash sort avoids alphabetical level ordering bias
    ordered = sorted(
        uniq, key=lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest()
    )
    k = max(2, min(n_folds, len(ordered)))
    return {tid: idx % k for idx, tid in enumerate(ordered)}


def fit_nested_cv_domain_calibration(
    trajectories: Sequence[SupportTrajectory],
    *,
    n_folds: int = 5,
    beta_grid: Sequence[float] = DEFAULT_BETA_GRID,
) -> dict[str, DomainCalibrationResult]:
    """Fit per-domain beta_d strictly via task-grouped out-of-fold cross-validation."""
    by_domain: dict[str, list[SupportTrajectory]] = defaultdict(list)
    for t in trajectories:
        if (
            not t.is_flat_prior
            and t.score is not None
            and t.p_submitted_final is not None
            and t.submitted_ids
        ):
            by_domain[t.domain].append(t)

    results: dict[str, DomainCalibrationResult] = {}
    for dom, items in sorted(by_domain.items()):
        tids = [t.task_id or t.trace_id for t in items]
        uniq_tasks = set(tids)
        if len(uniq_tasks) < 2 or len(items) < 4:
            continue
        k_eff = min(n_folds, len(uniq_tasks))
        fold_map = _deterministic_task_folds(tids, k_eff)
        labels = [1 if (t.score or 0.0) > 0.0 else 0 for t in items]
        raw_probs = [float(t.p_submitted_final or 0.0) for t in items]

        # Precompute tempered probabilities for every beta on the grid
        grid_probs: dict[float, list[float]] = {
            b: [
                float(temper_submitted_probability(t, b) or 0.0)
                for t in items
            ]
            for b in beta_grid
        }

        oof_probs = [0.0] * len(items)
        fold_betas: list[float] = []
        for f in range(k_eff):
            tr_idx = [i for i, tid in enumerate(tids) if fold_map[tid] != f]
            va_idx = [i for i, tid in enumerate(tids) if fold_map[tid] == f]
            best_b = 1.0
            best_ll = math.inf
            for b in beta_grid:
                ll = binary_log_loss(
                    [grid_probs[b][i] for i in tr_idx],
                    [labels[i] for i in tr_idx],
                )
                if ll < best_ll:
                    best_ll = ll
                    best_b = float(b)
            fold_betas.append(best_b)
            for i in va_idx:
                oof_probs[i] = grid_probs[best_b][i]

        sorted_b = sorted(fold_betas)
        med_b = sorted_b[len(sorted_b) // 2]
        results[dom] = DomainCalibrationResult(
            domain=dom,
            n_traces=len(items),
            n_tasks=len(uniq_tasks),
            n_folds=k_eff,
            best_beta_median=med_b,
            fold_betas=tuple(fold_betas),
            raw_log_loss=binary_log_loss(raw_probs, labels),
            oof_log_loss=binary_log_loss(oof_probs, labels),
            raw_ece=expected_calibration_error(raw_probs, labels),
            oof_ece=expected_calibration_error(oof_probs, labels),
            raw_auroc=roc_auroc(raw_probs, labels),
            oof_auroc=roc_auroc(oof_probs, labels),
        )
    return results


__all__ = [
    "DEFAULT_BETA_GRID",
    "DomainCalibrationResult",
    "binary_log_loss",
    "expected_calibration_error",
    "fit_nested_cv_domain_calibration",
    "temper_submitted_probability",
]
