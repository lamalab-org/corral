"""Curve aggregation and publication-quality SVG / matplotlib plotting for support traces.

Plots support for the correct answer P_correct(t) and peak support P_peak(t)
against the unshaded hindsight curve for the eventual submission P_S(t), with
submission deficit Delta_submit marked strictly at final step T.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .model import SupportTrajectory

GroupPreset = Literal["outcome", "domain", "verdict"]


@dataclass(frozen=True)
class CurvePointStats:
    """Distribution statistics across traces at one normalized progress point."""

    progress: float
    n: int
    mean: float
    median: float
    q25: float
    q75: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class GroupAggregateCurves:
    """Aggregated support curves and summary diagnostics for one cohort of traces."""

    group: str
    count: int
    progress_grid: tuple[float, ...]
    p_correct: tuple[CurvePointStats, ...]
    p_submitted: tuple[CurvePointStats, ...]
    p_peak: tuple[CurvePointStats, ...]
    ig_bits: tuple[CurvePointStats, ...]
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        def _finite_or_none(v: float) -> float | None:
            return v if math.isfinite(v) else None

        def _ser(pts: tuple[CurvePointStats, ...]) -> list[dict[str, Any]]:
            return [
                {
                    "progress": p.progress,
                    "n": p.n,
                    "mean": _finite_or_none(p.mean),
                    "median": _finite_or_none(p.median),
                    "q25": _finite_or_none(p.q25),
                    "q75": _finite_or_none(p.q75),
                    "ci_low": _finite_or_none(p.ci_low),
                    "ci_high": _finite_or_none(p.ci_high),
                }
                for p in pts
            ]

        return {
            "group": self.group,
            "count": self.count,
            "progress_grid": list(self.progress_grid),
            "p_correct": _ser(self.p_correct),
            "p_submitted": _ser(self.p_submitted),
            "p_peak": _ser(self.p_peak),
            "ig_bits": _ser(self.ig_bits),
            "summary": dict(self.summary),
        }


def _step_sample(values: Sequence[float | None], u: float) -> float | None:
    """Exact right-continuous step-function evaluation on normalized progress u in [0, 1]."""
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    t_max = len(values) - 1
    idx = min(t_max, max(0, math.floor(u * t_max + 1e-12)))
    return values[idx]


def _summarize_column(
    col: Sequence[float],
    progress: float,
    rng: np.random.Generator,
    bootstrap_samples: int,
) -> CurvePointStats:
    if not col:
        return CurvePointStats(
            progress, 0, math.nan, math.nan, math.nan, math.nan, math.nan, math.nan
        )
    arr = np.asarray(col, dtype=np.float64)
    mean_v = float(np.mean(arr))
    q25, med, q75 = (float(x) for x in np.percentile(arr, [25.0, 50.0, 75.0]))
    if len(arr) >= 2 and bootstrap_samples > 0:
        idx = rng.integers(0, len(arr), size=(bootstrap_samples, len(arr)))
        boot_means = arr[idx].mean(axis=1)
        ci_lo, ci_hi = (float(x) for x in np.percentile(boot_means, [2.5, 97.5]))
    else:
        ci_lo = ci_hi = mean_v
    return CurvePointStats(
        progress=round(progress, 6),
        n=len(arr),
        mean=round(mean_v, 6),
        median=round(med, 6),
        q25=round(q25, 6),
        q75=round(q75, 6),
        ci_low=round(ci_lo, 6),
        ci_high=round(ci_hi, 6),
    )


def _resolve_group_key(
    trajectory: SupportTrajectory,
    group_by: GroupPreset | Callable[[SupportTrajectory], str] | None,
) -> str:
    if group_by is None:
        return "all"
    if callable(group_by):
        return str(group_by(trajectory))
    if group_by == "domain":
        return trajectory.domain
    if group_by == "verdict":
        return trajectory.verdict
    if group_by == "outcome":
        if trajectory.score is None:
            return "unscored"
        return "passed (score > 0)" if trajectory.score > 0 else "failed (score = 0)"
    raise ValueError(f"Unknown group_by preset: {group_by}")


def aggregate_support_curves(
    trajectories: Sequence[SupportTrajectory],
    *,
    n_grid: int = 21,
    group_by: GroupPreset | Callable[[SupportTrajectory], str] | None = None,
    bootstrap_samples: int = 400,
    seed: int = 0,
) -> dict[str, GroupAggregateCurves]:
    """Aggregate support trajectories onto a normalized progress grid u = t / T in [0, 1].

    Uses exact piecewise-constant step evaluation (no linear interpolation
    between discrete experiments) and computes mean, median, IQR, and
    deterministic bootstrap 95% confidence intervals per cohort.
    """
    if n_grid < 2:
        raise ValueError("n_grid must be at least 2")
    grid = tuple(round(i / (n_grid - 1), 6) for i in range(n_grid))
    grouped: dict[str, list[SupportTrajectory]] = {}
    for traj in trajectories:
        grouped.setdefault(_resolve_group_key(traj, group_by), []).append(traj)

    rng = np.random.default_rng(seed)
    results: dict[str, GroupAggregateCurves] = {}
    for gname, items in grouped.items():
        series_map: dict[str, list[CurvePointStats]] = {
            "p_correct": [],
            "p_submitted": [],
            "p_peak": [],
            "ig_bits": [],
        }
        curves_list = [t.curves() for t in items]
        for u in grid:
            for key, bucket in series_map.items():
                col = [
                    float(val)
                    for c in curves_list
                    if (val := _step_sample(c[key], u)) is not None
                    and math.isfinite(val)
                ]
                bucket.append(_summarize_column(col, u, rng, bootstrap_samples))

        def _mean_or_none(vals: list[float]) -> float | None:
            return round(float(np.mean(vals)), 6) if vals else None

        verdict_counts: dict[str, int] = {}
        for t in items:
            verdict_counts[t.verdict] = verdict_counts.get(t.verdict, 0) + 1

        bw_profiles = [t.blackwell_profile() for t in items]
        summary = {
            "count": len(items),
            "mean_p_correct_final": _mean_or_none(
                [t.p_correct_final for t in items if t.p_correct_final is not None]
            ),
            "mean_p_submitted_final": _mean_or_none(
                [t.p_submitted_final for t in items if t.p_submitted_final is not None]
            ),
            "mean_p_peak_final": _mean_or_none([t.p_peak_final for t in items]),
            "mean_deficit_at_submit": _mean_or_none(
                [t.deficit_at_submit for t in items if t.deficit_at_submit is not None]
            ),
            "mean_correct_minus_submitted": _mean_or_none(
                [
                    t.correct_minus_submitted_at_submit
                    for t in items
                    if t.correct_minus_submitted_at_submit is not None
                ]
            ),
            "mean_ig_final_bits": _mean_or_none([t.ig_final_bits for t in items]),
            "mean_stage1_zero_one_gain": _mean_or_none(
                [b["stage1_zero_one_gain"] for b in bw_profiles]
            ),
            "mean_stage1_brier_gain": _mean_or_none(
                [b["stage1_brier_gain"] for b in bw_profiles]
            ),
            "mean_stage1_ig_per_emp": _mean_or_none(
                [
                    b["stage1_ig_per_emp"]
                    for b in bw_profiles
                    if b["empirical_count"] > 0
                ]
            ),
            "flat_prior_fraction": round(
                sum(1 for t in items if t.is_flat_prior) / max(1, len(items)), 4
            ),
            "verdict_counts": verdict_counts,
        }
        results[gname] = GroupAggregateCurves(
            group=gname,
            count=len(items),
            progress_grid=grid,
            p_correct=tuple(series_map["p_correct"]),
            p_submitted=tuple(series_map["p_submitted"]),
            p_peak=tuple(series_map["p_peak"]),
            ig_bits=tuple(series_map["ig_bits"]),
            summary=summary,
        )
    return results


from .render import (  # noqa: E402
    plot_aggregate_curves_matplotlib,
    plot_trace_curve_matplotlib,
    render_aggregate_curves_svg,
    render_trace_curve_svg,
)

__all__ = [
    "CurvePointStats",
    "GroupAggregateCurves",
    "aggregate_support_curves",
    "plot_aggregate_curves_matplotlib",
    "plot_trace_curve_matplotlib",
    "render_aggregate_curves_svg",
    "render_trace_curve_svg",
]
