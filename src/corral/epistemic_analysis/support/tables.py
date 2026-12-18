"""Tidy, plot-ready tabular exports for Bayesian empirical support trajectories.

Produces flat, analysis-ready ``list[dict[str, Any]]`` tables, CSV/JSONL files,
and optional lazy-imported ``pandas.DataFrame`` objects so researchers can plot
``P_correct(t)`` vs. ``P_submitted(t)`` in any plotting library (Matplotlib,
Seaborn, Plotly, Altair, Polars, R/ggplot2) without being tied to a built-in
renderer.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .curves import GroupAggregateCurves, aggregate_support_curves

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from .model import SupportTrajectory


def _flat_metadata(meta: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract JSON/CSV-safe scalar fields from trajectory metadata."""
    if not meta:
        return {}
    out: dict[str, Any] = {}
    for k, v in meta.items():
        if k in {
            "trace_id",
            "task_id",
            "domain",
            "score",
            "passed",
            "verdict",
            "step",
            "progress",
        }:
            continue
        if isinstance(v, str | int | float | bool) or v is None:
            out[str(k)] = v
    return out


def _passed_flag(score: float | None) -> bool | None:
    if score is None:
        return None
    return score > 0.0


def _clean_float(val: float | None, ndigits: int = 6) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), ndigits)


def trajectory_to_summary_row(trajectory: SupportTrajectory) -> dict[str, Any]:
    """Flatten a single ``SupportTrajectory`` into one per-trace summary row."""
    total_steps = max(0, len(trajectory.steps) - 1)
    bw = trajectory.blackwell_profile()
    row: dict[str, Any] = {
        "trace_id": trajectory.trace_id,
        "task_id": trajectory.task_id,
        "domain": trajectory.domain,
        "mode": trajectory.mode,
        "evidence_scale": trajectory.evidence_scale,
        "open_space": trajectory.open_space,
        "score": trajectory.score,
        "passed": _passed_flag(trajectory.score),
        "verdict": trajectory.verdict,
        "is_flat_prior": trajectory.is_flat_prior,
        "total_steps": total_steps,
        "empirical_count": trajectory.empirical_count,
        "submission_step": trajectory.submission_step,
        "prior_prob": _clean_float(trajectory.prior_prob),
        "prior_entropy_bits": _clean_float(trajectory.prior_entropy_bits),
        "p_peak_final": _clean_float(trajectory.p_peak_final),
        "p_correct_final": _clean_float(trajectory.p_correct_final),
        "p_submitted_final": _clean_float(trajectory.p_submitted_final),
        "deficit_at_submit": _clean_float(trajectory.deficit_at_submit),
        "correct_minus_submitted_at_submit": _clean_float(
            trajectory.correct_minus_submitted_at_submit
        ),
        "ig_final_bits": _clean_float(trajectory.ig_final_bits),
        "stage1_zero_one_gain": _clean_float(bw["stage1_zero_one_gain"]),
        "stage1_brier_gain": _clean_float(bw["stage1_brier_gain"]),
        "stage1_ig_per_emp": _clean_float(bw["stage1_ig_per_emp"]),
        "correct_resolved_via": trajectory.correct_resolved_via,
        "submitted_resolved_via": trajectory.submitted_resolved_via,
        "submitted_answer": trajectory.submitted_answer,
        "correct_answer": trajectory.correct_answer,
    }
    row.update(_flat_metadata(trajectory.metadata))
    return row


def trajectory_to_step_rows(trajectory: SupportTrajectory) -> list[dict[str, Any]]:
    """Flatten a ``SupportTrajectory`` into wide per-step rows ready for plotting.

    Enforces Section 7 discipline: ``deficit_at_submit`` is strictly ``None`` at
    all pre-submission steps ``t < T`` and equals ``max(0, P_peak - P_S)`` only
    at the final step ``t == T``.
    """
    if not trajectory.steps:
        return []
    t_max = max(1, trajectory.steps[-1].step)
    final_step_idx = trajectory.steps[-1].step
    passed = _passed_flag(trajectory.score)
    meta_extra = _flat_metadata(trajectory.metadata)
    final_deficit = _clean_float(trajectory.deficit_at_submit)

    rows: list[dict[str, Any]] = []
    for s in trajectory.steps:
        is_final = s.step == final_step_idx
        p_diff = (
            _clean_float(s.p_correct - s.p_submitted)
            if (s.p_correct is not None and s.p_submitted is not None)
            else None
        )
        gap_peak_sub = (
            _clean_float(max(0.0, s.p_peak - s.p_submitted))
            if s.p_submitted is not None
            else None
        )
        l1 = sum(abs(v) for v in s.delta_ell.values())
        lmax = max((abs(v) for v in s.delta_ell.values()), default=0.0)
        row: dict[str, Any] = {
            "trace_id": trajectory.trace_id,
            "task_id": trajectory.task_id,
            "domain": trajectory.domain,
            "mode": trajectory.mode,
            "evidence_scale": trajectory.evidence_scale,
            "score": trajectory.score,
            "passed": passed,
            "verdict": trajectory.verdict,
            "is_flat_prior": trajectory.is_flat_prior,
            "step": s.step,
            "total_steps": final_step_idx,
            "progress": round(s.step / t_max, 6),
            "is_final_step": is_final,
            "tool": s.tool,
            "test_kind": s.test_kind,
            "step_label": s.step_label,
            "is_empirical": s.test_kind == "empirical",
            "contaminated": s.contaminated,
            "prior_prob": _clean_float(trajectory.prior_prob),
            "p_peak": _clean_float(s.p_peak),
            "p_correct": _clean_float(s.p_correct),
            "p_submitted": _clean_float(s.p_submitted),
            "p_correct_minus_submitted": p_diff,
            "gap_peak_minus_submitted": gap_peak_sub,
            "deficit_at_submit": final_deficit if is_final else None,
            "entropy_bits": _clean_float(s.entropy_bits),
            "ig_bits": _clean_float(s.ig_bits),
            "delta_ell_l1": _clean_float(l1),
            "delta_ell_max": _clean_float(lmax),
            "correct_resolved_via": trajectory.correct_resolved_via,
            "submitted_resolved_via": trajectory.submitted_resolved_via,
        }
        row.update(meta_extra)
        rows.append(row)
    return rows


def trajectories_to_summary_rows(
    trajectories: Sequence[SupportTrajectory],
) -> list[dict[str, Any]]:
    """Convert multiple trajectories into a flat per-trace summary table."""
    return [trajectory_to_summary_row(t) for t in trajectories]


def trajectories_to_step_rows(
    trajectories: Sequence[SupportTrajectory],
) -> list[dict[str, Any]]:
    """Convert multiple trajectories into a flat wide per-step table."""
    rows: list[dict[str, Any]] = []
    for t in trajectories:
        rows.extend(trajectory_to_step_rows(t))
    return rows


def trajectories_to_long_rows(
    trajectories: Sequence[SupportTrajectory],
    *,
    series: Sequence[str] = ("p_correct", "p_submitted", "p_peak"),
) -> list[dict[str, Any]]:
    """Convert trajectories into long-form ``(trace_id, step, series, support)`` rows.

    Designed for one-line faceted plotting in Seaborn/Altair/Plotly/ggplot2:
    ``sns.lineplot(data=df, x="progress", y="support", hue="series")``.
    """
    long_rows: list[dict[str, Any]] = []
    for step_row in trajectories_to_step_rows(trajectories):
        for s_name in series:
            val = step_row.get(s_name)
            if val is None:
                continue
            long_rows.append(
                {
                    "trace_id": step_row["trace_id"],
                    "task_id": step_row["task_id"],
                    "domain": step_row["domain"],
                    "score": step_row["score"],
                    "passed": step_row["passed"],
                    "verdict": step_row["verdict"],
                    "evidence_scale": step_row["evidence_scale"],
                    "step": step_row["step"],
                    "total_steps": step_row["total_steps"],
                    "progress": step_row["progress"],
                    "is_final_step": step_row["is_final_step"],
                    "series": s_name,
                    "support": val,
                }
            )
    return long_rows


def aggregate_curves_to_rows(
    aggregated: Mapping[str, GroupAggregateCurves],
    *,
    long_form: bool = True,
) -> list[dict[str, Any]]:
    """Flatten ``GroupAggregateCurves`` into tidy progress-grid rows for plotting.

    When ``long_form=True`` (default), returns one row per ``(group, series, progress)``
    with ``n, mean, std, median, q25, q75, ci_low, ci_high``. When ``long_form=False``,
    returns one wide row per ``(group, progress)`` with prefixed columns.
    """
    rows: list[dict[str, Any]] = []
    series_map = (
        ("p_correct", "p_correct"),
        ("p_submitted", "p_submitted"),
        ("p_peak", "p_peak"),
        ("ig_bits", "ig_bits"),
    )
    for group_name, grp in aggregated.items():
        if long_form:
            for label, attr in series_map:
                rows.extend(
                    {
                        "group": group_name,
                        "group_count": grp.count,
                        "series": label,
                        "progress": _clean_float(pt.progress),
                        "n": pt.n,
                        "mean": _clean_float(pt.mean),
                        "median": _clean_float(pt.median),
                        "q25": _clean_float(pt.q25),
                        "q75": _clean_float(pt.q75),
                        "ci_low": _clean_float(pt.ci_low),
                        "ci_high": _clean_float(pt.ci_high),
                    }
                    for pt in getattr(grp, attr)
                )
        else:
            for i, u in enumerate(grp.progress_grid):
                row: dict[str, Any] = {
                    "group": group_name,
                    "group_count": grp.count,
                    "progress": _clean_float(u),
                }
                for label, attr in series_map:
                    pt = getattr(grp, attr)[i]
                    row[f"{label}_n"] = pt.n
                    row[f"{label}_mean"] = _clean_float(pt.mean)
                    row[f"{label}_median"] = _clean_float(pt.median)
                    row[f"{label}_q25"] = _clean_float(pt.q25)
                    row[f"{label}_q75"] = _clean_float(pt.q75)
                    row[f"{label}_ci_low"] = _clean_float(pt.ci_low)
                    row[f"{label}_ci_high"] = _clean_float(pt.ci_high)
                rows.append(row)
    return rows


def write_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    """Write a sequence of flat dict rows to a deterministic UTF-8 CSV file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for k in row:
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with out.open("w", encoding="utf-8", newline="") as fh:
        if not fieldnames:
            return out
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: ("" if row.get(k) is None else row.get(k)) for k in fieldnames}
            )
    return out


def write_jsonl(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    """Write a sequence of dict rows to a UTF-8 JSON Lines (``.jsonl``) file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(dict(row), ensure_ascii=False, allow_nan=False) + "\n")
    return out


def export_support_tables(
    trajectories: Sequence[SupportTrajectory],
    output_dir: str | Path,
    *,
    group_by: str | Callable[[SupportTrajectory], str] = "outcome",
    n_grid: int = 25,
    write_jsonl_files: bool = False,
    long_form_curves: bool = True,
) -> dict[str, Path]:
    """Export all plot-ready support tables (CSV/JSON, optional JSONL) without rendering plots.

    Writes:
      - ``support_traces.csv``: one summary row per trace
      - ``support_steps.csv``: wide per-step rows (``p_correct``, ``p_submitted``, ``p_peak``, ...)
      - ``support_steps_long.csv``: tidy long-form rows (``progress``, ``series``, ``support``)
      - ``support_curves.csv``: aligned progress-grid ``mean/median/IQR/95% CI`` per group & series
      - ``support_summary.json``: machine-readable JSON bundle with group summaries & trajectories
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trace_rows = trajectories_to_summary_rows(trajectories)
    step_rows = trajectories_to_step_rows(trajectories)
    long_rows = trajectories_to_long_rows(trajectories)
    aggregated = aggregate_support_curves(
        trajectories, group_by=group_by, n_grid=n_grid
    )
    curve_rows = aggregate_curves_to_rows(aggregated, long_form=long_form_curves)

    written: dict[str, Path] = {
        "traces_csv": write_csv(trace_rows, out_dir / "support_traces.csv"),
        "steps_csv": write_csv(step_rows, out_dir / "support_steps.csv"),
        "steps_long_csv": write_csv(long_rows, out_dir / "support_steps_long.csv"),
        "curves_csv": write_csv(curve_rows, out_dir / "support_curves.csv"),
    }
    if write_jsonl_files:
        written["traces_jsonl"] = write_jsonl(
            trace_rows, out_dir / "support_traces.jsonl"
        )
        written["steps_jsonl"] = write_jsonl(step_rows, out_dir / "support_steps.jsonl")
        written["curves_jsonl"] = write_jsonl(
            curve_rows, out_dir / "support_curves.jsonl"
        )

    summary_path = out_dir / "support_summary.json"
    summary_payload = {
        "n_traces": len(trajectories),
        "group_by": group_by if isinstance(group_by, str) else "custom",
        "n_grid": n_grid,
        "groups": {name: grp.to_dict() for name, grp in aggregated.items()},
        "traces": trace_rows,
    }
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    written["summary_json"] = summary_path
    return written


def to_dataframes(
    trajectories: Sequence[SupportTrajectory],
    *,
    group_by: str | Callable[[SupportTrajectory], str] = "outcome",
    n_grid: int = 25,
) -> dict[str, Any]:
    """Optional lazy-import ``pandas.DataFrame`` bundle for notebooks & plotting scripts.

    Returns ``{"traces", "steps", "steps_long", "curves"}`` as DataFrames.
    """
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "pandas is required for to_dataframes(); use trajectories_to_step_rows() / "
            "export_support_tables() for zero-dependency dicts and CSV/JSONL."
        ) from exc

    aggregated = aggregate_support_curves(
        trajectories, group_by=group_by, n_grid=n_grid
    )
    return {
        "traces": pd.DataFrame(trajectories_to_summary_rows(trajectories)),
        "steps": pd.DataFrame(trajectories_to_step_rows(trajectories)),
        "steps_long": pd.DataFrame(trajectories_to_long_rows(trajectories)),
        "curves": pd.DataFrame(aggregate_curves_to_rows(aggregated, long_form=True)),
    }


__all__ = [
    "aggregate_curves_to_rows",
    "export_support_tables",
    "to_dataframes",
    "trajectories_to_long_rows",
    "trajectories_to_step_rows",
    "trajectories_to_summary_rows",
    "trajectory_to_step_rows",
    "trajectory_to_summary_row",
    "write_csv",
    "write_jsonl",
]
