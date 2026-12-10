"""Curve aggregation and publication-quality SVG / matplotlib plotting for support traces.

Plots support for the correct answer P_correct(t) and peak support P_peak(t)
against the unshaded hindsight curve for the eventual submission P_S(t), with
submission deficit Delta_submit marked strictly at final step T.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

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


# ---------------------------------------------------------------------------
# Pure-Python publication-grade SVG renderers (zero external dependencies)
# ---------------------------------------------------------------------------


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def render_trace_curve_svg(
    trajectory: SupportTrajectory,
    *,
    width: int = 760,
    height: int = 340,
    title: str | None = None,
) -> str:
    """Render a Figure-8-style SVG curve for a single trace.

    Plots P_correct(t) (solid emerald), P_peak(t) (solid teal), and unshaded
    hindsight P_S(t) (dashed crimson), marking Delta_submit strictly at step T.
    """
    ml, mr, mt, mb = 64, 152, 54, 62
    pw = width - ml - mr
    ph = height - mt - mb
    steps = trajectory.steps
    n = len(steps)
    t_max = max(1, n - 1)

    def x_of(i: int) -> float:
        return ml + (i / t_max) * pw

    def y_of(p: float) -> float:
        clamped = max(0.0, min(1.0, p))
        return mt + ph * (1.0 - clamped)

    def polyline(vals: Sequence[float | None]) -> str:
        pts = [
            f"{x_of(i):.1f},{y_of(v):.1f}"
            for i, v in enumerate(vals)
            if v is not None and math.isfinite(v)
        ]
        return " ".join(pts)

    head_title = title or (
        f"Empirical Support Trajectory · {trajectory.domain}"
        + (f" ({trajectory.task_id})" if trajectory.task_id else "")
    )
    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg" '
        f"style=\"font-family:-apple-system,BlinkMacSystemFont,'Inter',sans-serif;background:#ffffff;\">",
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<text x="{ml}" y="24" font-size="13" font-weight="700" fill="#0f172a">{_esc(head_title)}</text>',
    ]

    # Grid lines & Y-axis ticks (0%, 25%, 50%, 75%, 100%)
    for pct in (0, 25, 50, 75, 100):
        yv = y_of(pct / 100.0)
        parts.append(
            f'<line x1="{ml}" y1="{yv:.1f}" x2="{ml + pw}" y2="{yv:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{ml - 8}" y="{yv + 4:.1f}" text-anchor="end" '
            f'font-size="10" fill="#475569">{pct}%</text>'
        )

    # Prior baseline reference
    y_prior = y_of(trajectory.prior_prob)
    parts.append(
        f'<line x1="{ml}" y1="{y_prior:.1f}" x2="{ml + pw}" y2="{y_prior:.1f}" '
        f'stroke="#94a3b8" stroke-width="1" stroke-dasharray="4,4"/>'
    )
    parts.append(
        f'<text x="{ml + 4}" y="{y_prior - 4:.1f}" font-size="9" fill="#64748b">'
        f"Prior {trajectory.prior_prob * 100:.1f}%</text>"
    )

    # Axes
    parts.append(
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="#334155" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="#334155" stroke-width="1.2"/>'
    )

    # X-axis ticks (show all steps when n <= 12; otherwise thin cleanly while
    # always labeling decisive steps that carry non-zero empirical updates).
    stride = 1 if n <= 12 else max(1, math.ceil(n / 10))
    labeled_x: list[float] = []
    for i, st in enumerate(steps):
        is_key = bool(st.delta_ell)
        if i != 0 and i != n - 1 and i % stride != 0 and not is_key:
            continue
        xv = x_of(i)
        if labeled_x and i != n - 1 and (xv - labeled_x[-1]) < 42.0 and not is_key:
            continue
        labeled_x.append(xv)
        lbl = st.step_label if len(st.step_label) <= 12 else st.step_label[:11] + "…"
        parts.append(
            f'<line x1="{xv:.1f}" y1="{mt + ph}" x2="{xv:.1f}" y2="{mt + ph + 4}" stroke="#334155"/>'
        )
        parts.append(
            f'<text x="{xv:.1f}" y="{mt + ph + 16}" text-anchor="middle" font-size="9.5" fill="#334155">{st.step}</text>'
        )
        parts.append(
            f'<text x="{xv:.1f}" y="{mt + ph + 28}" text-anchor="middle" font-size="8.5" fill="#64748b">{_esc(lbl)}</text>'
        )

    # Curves: P_peak (teal), P_correct (emerald), unshaded hindsight P_submitted (dashed crimson)
    peak_pts = polyline([s.p_peak for s in steps])
    if peak_pts:
        parts.append(
            f'<polyline fill="none" stroke="#0d9488" stroke-width="2.2" points="{peak_pts}"/>'
        )

    cor_vals = [s.p_correct for s in steps]
    has_correct = any(v is not None for v in cor_vals)
    if has_correct:
        cor_pts = polyline(cor_vals)
        parts.append(
            f'<polyline fill="none" stroke="#059669" stroke-width="2.6" points="{cor_pts}"/>'
        )
        for i, v in enumerate(cor_vals):
            if v is not None:
                parts.append(
                    f'<circle cx="{x_of(i):.1f}" cy="{y_of(v):.1f}" r="3.1" fill="#059669"/>'
                )

    sub_vals = [s.p_submitted for s in steps]
    has_sub = any(v is not None for v in sub_vals)
    if has_sub:
        sub_pts = polyline(sub_vals)
        parts.append(
            f'<polyline fill="none" stroke="#dc2626" stroke-width="2.2" '
            f'stroke-dasharray="6,4" points="{sub_pts}"/>'
        )
        for i, v in enumerate(sub_vals):
            if v is not None:
                parts.append(
                    f'<circle cx="{x_of(i):.1f}" cy="{y_of(v):.1f}" r="2.6" fill="#dc2626"/>'
                )

    # Vertical deficit bracket STRICTLY at final step T (Section 7 / Figure 8)
    x_end = x_of(n - 1)
    if trajectory.is_flat_prior:
        parts.append(
            f'<rect x="{x_end + 10:.1f}" y="{y_prior - 18:.1f}" width="132" height="36" '
            f'rx="6" fill="#fffbeb" stroke="#d97706"/>'
        )
        parts.append(
            f'<text x="{x_end + 76:.1f}" y="{y_prior - 3:.1f}" text-anchor="middle" '
            f'font-size="9.5" font-weight="700" fill="#b45309">Flat prior (0.00 bits)</text>'
        )
        parts.append(
            f'<text x="{x_end + 76:.1f}" y="{y_prior + 10:.1f}" text-anchor="middle" '
            f'font-size="8.5" fill="#92400e">No empirical evidence</text>'
        )
    elif (
        trajectory.deficit_at_submit is not None
        and trajectory.p_submitted_final is not None
        and trajectory.deficit_at_submit > 0.01
    ):
        y_top = y_of(trajectory.p_peak_final)
        y_bot = y_of(trajectory.p_submitted_final)
        bx = x_end + 10
        parts.append(
            f'<path d="M {bx - 3:.1f} {y_top:.1f} L {bx + 3:.1f} {y_top:.1f} '
            f'L {bx + 3:.1f} {y_bot:.1f} L {bx - 3:.1f} {y_bot:.1f}" '
            f'fill="none" stroke="#dc2626" stroke-width="1.8"/>'
        )
        y_mid = 0.5 * (y_top + y_bot)
        parts.append(
            f'<text x="{bx + 9:.1f}" y="{y_mid - 2:.1f}" font-size="9.5" font-weight="700" fill="#dc2626">'
            f"Deficit at submit:</text>"
        )
        parts.append(
            f'<text x="{bx + 9:.1f}" y="{y_mid + 11:.1f}" font-size="10" font-weight="700" fill="#b91c1c">'
            f"-{trajectory.deficit_at_submit * 100:.1f} pts</text>"
        )
    elif trajectory.verdict == "aligned":
        y_top = y_of(trajectory.p_peak_final)
        parts.append(
            f'<rect x="{x_end + 10:.1f}" y="{y_top - 12:.1f}" width="122" height="24" '
            f'rx="6" fill="#ecfdf5" stroke="#059669"/>'
        )
        parts.append(
            f'<text x="{x_end + 71:.1f}" y="{y_top + 3:.1f}" text-anchor="middle" '
            f'font-size="9.5" font-weight="700" fill="#047857">Aligned at submit</text>'
        )

    # Legend (top strip)
    lx = ml
    ly = 42
    legend_items: list[tuple[str, str, str]] = [
        ("#0d9488", "", "Best-supported P_peak"),
    ]
    if has_correct:
        lbl_c = (
            "Correct answer P_correct (untested bucket)"
            if trajectory.correct_resolved_via == "untested_bucket"
            else "Correct answer P_correct"
        )
        legend_items.append(("#059669", "", lbl_c))
    if has_sub:
        legend_items.append(("#dc2626", "5,3", "Eventual submit_answer (hindsight)"))
    for color, dash, label in legend_items:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{lx}" y1="{ly - 3}" x2="{lx + 20}" y2="{ly - 3}" '
            f'stroke="{color}" stroke-width="2.4"{dash_attr}/>'
        )
        parts.append(
            f'<text x="{lx + 25}" y="{ly}" font-size="9.5" fill="#334155">{_esc(label)}</text>'
        )
        lx += 36 + int(len(label) * 5.2)

    # Footer
    footer = (
        f"Verdict: {trajectory.verdict} · IG = {trajectory.ig_final_bits:.2f} bits · "
        f"empirical tests = {trajectory.empirical_count} · scale = {trajectory.evidence_scale}"
    )
    parts.append(
        f'<text x="{ml}" y="{height - 10}" font-size="9" fill="#64748b">{_esc(footer)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_aggregate_curves_svg(
    aggregated: Mapping[str, GroupAggregateCurves],
    *,
    title: str = "Empirical Support Over Trace Progress: Correct vs. Submitted Answer",
    width: int = 780,
    height: int = 360,
    band: Literal["iqr", "ci95"] = "iqr",
) -> str:
    """Render side-by-side multi-trace SVG curves of P_correct vs. P_submitted."""
    groups = list(aggregated.values())
    if not groups:
        return '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="80"><text x="16" y="42" font-size="12">No traces to plot</text></svg>'

    n_panels = len(groups)
    ml, mr, mt, mb = 56, 22, 72, 56
    gap = 34
    panel_w = (width - ml - mr - gap * (n_panels - 1)) / n_panels
    panel_h = height - mt - mb

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg" '
        f"style=\"font-family:-apple-system,BlinkMacSystemFont,'Inter',sans-serif;background:#ffffff;\">",
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<text x="{ml}" y="24" font-size="13" font-weight="700" fill="#0f172a">{_esc(title)}</text>',
        # Shared legend
        f'<line x1="{ml}" y1="41" x2="{ml + 20}" y2="41" stroke="#059669" stroke-width="2.6"/>'
        f'<text x="{ml + 26}" y="44" font-size="9.5" fill="#334155">Correct answer P_correct (mean + {"IQR" if band == "iqr" else "95% CI"})</text>'
        f'<line x1="{ml + 278}" y1="41" x2="{ml + 298}" y2="41" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="6,4"/>'
        f'<text x="{ml + 304}" y="44" font-size="9.5" fill="#334155">Submitted answer P_S (hindsight)</text>'
        f'<line x1="{ml + 498}" y1="41" x2="{ml + 518}" y2="41" stroke="#0d9488" stroke-width="1.6" stroke-dasharray="2,2"/>'
        f'<text x="{ml + 524}" y="44" font-size="9.5" fill="#334155">Peak support P_peak</text>',
    ]

    for p_idx, grp in enumerate(groups):
        px = ml + p_idx * (panel_w + gap)

        def x_of(u: float, base_x: float = px) -> float:
            return base_x + u * panel_w

        def y_of(v: float) -> float:
            return mt + panel_h * (1.0 - max(0.0, min(1.0, v)))

        # Panel header
        deficit = grp.summary.get("mean_deficit_at_submit")
        def_str = f" · mean Δ={deficit * 100:.1f} pts" if deficit is not None else ""
        parts.append(
            f'<text x="{px:.1f}" y="{mt - 8}" font-size="10.5" font-weight="700" fill="#0f172a">'
            f"{_esc(grp.group)} (n={grp.count}{def_str})</text>"
        )

        # Grid & axes
        for pct in (0, 25, 50, 75, 100):
            yv = y_of(pct / 100.0)
            parts.append(
                f'<line x1="{px:.1f}" y1="{yv:.1f}" x2="{px + panel_w:.1f}" y2="{yv:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
            )
            if p_idx == 0:
                parts.append(
                    f'<text x="{px - 8:.1f}" y="{yv + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#475569">{pct}%</text>'
                )
        parts.append(
            f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + panel_h}" stroke="#334155" stroke-width="1.1"/>'
        )
        parts.append(
            f'<line x1="{px:.1f}" y1="{mt + panel_h}" x2="{px + panel_w:.1f}" y2="{mt + panel_h}" stroke="#334155" stroke-width="1.1"/>'
        )
        for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
            xv = x_of(tick)
            lbl = (
                "Start"
                if tick == 0.0
                else ("Submit" if tick == 1.0 else f"{int(tick * 100)}%")
            )
            parts.append(
                f'<text x="{xv:.1f}" y="{mt + panel_h + 15}" text-anchor="middle" font-size="9" fill="#475569">{lbl}</text>'
            )

        def _draw_ribbon_and_line(
            series: tuple[CurvePointStats, ...],
            color: str,
            fill_opacity: float,
            width_px: float,
            dash: str = "",
        ) -> None:
            valid = [pt for pt in series if pt.n > 0 and math.isfinite(pt.mean)]
            if not valid:
                return
            if fill_opacity > 0.0:
                upper = [
                    f"{x_of(pt.progress):.1f},{y_of(pt.q75 if band == 'iqr' else pt.ci_high):.1f}"
                    for pt in valid
                ]
                lower = [
                    f"{x_of(pt.progress):.1f},{y_of(pt.q25 if band == 'iqr' else pt.ci_low):.1f}"
                    for pt in reversed(valid)
                ]
                parts.append(
                    f'<polygon points="{" ".join(upper + lower)}" fill="{color}" fill-opacity="{fill_opacity}"/>'
                )
            pts_str = " ".join(
                f"{x_of(pt.progress):.1f},{y_of(pt.mean):.1f}" for pt in valid
            )
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="{width_px}"{dash_attr} points="{pts_str}"/>'
            )

        _draw_ribbon_and_line(grp.p_peak, "#0d9488", 0.0, 1.6, dash="2,2")
        _draw_ribbon_and_line(grp.p_correct, "#059669", 0.16, 2.5)
        _draw_ribbon_and_line(grp.p_submitted, "#dc2626", 0.12, 2.2, dash="6,4")

    parts.append(
        f'<text x="{ml}" y="{height - 10}" font-size="9" fill="#64748b">'
        "Normalized trace progress t / T (step-function evaluation; submission deficit defined strictly at t = T).</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def plot_trace_curve_matplotlib(
    trajectory: SupportTrajectory, *, ax: Any = None, title: str | None = None
) -> Any:
    """Optional matplotlib renderer for single-trace support curves."""
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 3.6))
    c = trajectory.curves()
    xs = c["step"]
    ax.axhline(
        trajectory.prior_prob,
        color="#94a3b8",
        linestyle=":",
        linewidth=1.1,
        label="Prior",
    )
    ax.plot(
        xs, c["p_peak"], color="#0d9488", linewidth=2.0, label="Best-supported P_peak"
    )
    if any(v is not None for v in c["p_correct"]):
        ax.plot(
            xs,
            c["p_correct"],
            color="#059669",
            marker="o",
            linewidth=2.4,
            label="Correct answer",
        )
    if any(v is not None for v in c["p_submitted"]):
        ax.plot(
            xs,
            c["p_submitted"],
            color="#dc2626",
            linestyle="--",
            marker="o",
            markersize=4,
            linewidth=2.0,
            label="Submitted answer (hindsight)",
        )
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Step t")
    ax.set_ylabel("Empirical Support")
    ax.set_title(title or f"{trajectory.domain} ({trajectory.verdict})")
    ax.legend(frameon=False, fontsize=8.5)
    return ax


def plot_aggregate_curves_matplotlib(
    aggregated: Mapping[str, GroupAggregateCurves],
    *,
    band: Literal["iqr", "ci95"] = "iqr",
) -> Any:
    """Optional matplotlib renderer for aggregate P_correct vs. P_submitted curves."""
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    groups = list(aggregated.values())
    fig, axes = plt.subplots(
        1, max(1, len(groups)), figsize=(5.5 * max(1, len(groups)), 3.8), sharey=True
    )
    if len(groups) == 1:
        axes = [axes]
    for ax, grp in zip(axes, groups, strict=True):
        xs = list(grp.progress_grid)
        for series, color, ls, label in (
            (grp.p_correct, "#059669", "-", "Correct answer"),
            (grp.p_submitted, "#dc2626", "--", "Submitted answer (hindsight)"),
            (grp.p_peak, "#0d9488", ":", "Best-supported P_peak"),
        ):
            means = [pt.mean for pt in series]
            lo = [pt.q25 if band == "iqr" else pt.ci_low for pt in series]
            hi = [pt.q75 if band == "iqr" else pt.ci_high for pt in series]
            if any(math.isfinite(m) for m in means):
                ax.plot(
                    xs, means, color=color, linestyle=ls, linewidth=2.2, label=label
                )
                if ls != ":":
                    ax.fill_between(xs, lo, hi, color=color, alpha=0.14)
        ax.set_title(f"{grp.group} (n={grp.count})")
        ax.set_xlabel("Normalized progress t / T")
        ax.set_ylim(-0.02, 1.05)
    axes[0].set_ylabel("Empirical Support")
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    return fig


__all__ = [
    "CurvePointStats",
    "GroupAggregateCurves",
    "aggregate_support_curves",
    "plot_aggregate_curves_matplotlib",
    "plot_trace_curve_matplotlib",
    "render_aggregate_curves_svg",
    "render_trace_curve_svg",
]
