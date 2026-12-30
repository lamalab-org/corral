"""Publication-grade SVG and optional matplotlib renderers for support curves."""

from __future__ import annotations

import html
import math
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from .curves import CurvePointStats, GroupAggregateCurves
    from .model import SupportStep, SupportTrajectory


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _polyline(
    vals: Sequence[float | None],
    x_of: Callable[[int], float],
    y_of: Callable[[float], float],
) -> str:
    return " ".join(
        f"{x_of(i):.1f},{y_of(v):.1f}"
        for i, v in enumerate(vals)
        if v is not None and math.isfinite(v)
    )


def _append_trace_grid_and_ticks(
    parts: list[str],
    steps: Sequence[SupportStep],
    prior_prob: float,
    ml: int,
    mt: int,
    pw: int,
    ph: int,
    x_of: Callable[[int], float],
    y_of: Callable[[float], float],
) -> None:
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

    y_prior = y_of(prior_prob)
    parts.append(
        f'<line x1="{ml}" y1="{y_prior:.1f}" x2="{ml + pw}" y2="{y_prior:.1f}" '
        f'stroke="#94a3b8" stroke-width="1" stroke-dasharray="4,4"/>'
    )
    parts.append(
        f'<text x="{ml + 4}" y="{y_prior - 4:.1f}" font-size="9" fill="#64748b">'
        f"Prior {prior_prob * 100:.1f}%</text>"
    )
    parts.append(
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="#334155" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="#334155" stroke-width="1.2"/>'
    )

    n = len(steps)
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


def _append_trace_curves(
    parts: list[str],
    steps: Sequence[SupportStep],
    x_of: Callable[[int], float],
    y_of: Callable[[float], float],
) -> tuple[bool, bool]:
    peak_pts = _polyline([s.p_peak for s in steps], x_of, y_of)
    if peak_pts:
        parts.append(
            f'<polyline fill="none" stroke="#0d9488" stroke-width="2.2" points="{peak_pts}"/>'
        )

    cor_vals = [s.p_correct for s in steps]
    has_correct = any(v is not None for v in cor_vals)
    if has_correct:
        cor_pts = _polyline(cor_vals, x_of, y_of)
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
        sub_pts = _polyline(sub_vals, x_of, y_of)
        parts.append(
            f'<polyline fill="none" stroke="#dc2626" stroke-width="2.2" '
            f'stroke-dasharray="6,4" points="{sub_pts}"/>'
        )
        for i, v in enumerate(sub_vals):
            if v is not None:
                parts.append(
                    f'<circle cx="{x_of(i):.1f}" cy="{y_of(v):.1f}" r="2.6" fill="#dc2626"/>'
                )
    return has_correct, has_sub


def _append_submit_callout(
    parts: list[str],
    trajectory: SupportTrajectory,
    x_end: float,
    y_of: Callable[[float], float],
) -> None:
    if trajectory.is_flat_prior:
        y_prior = y_of(trajectory.prior_prob)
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


def _append_trace_legend(
    parts: list[str],
    trajectory: SupportTrajectory,
    has_correct: bool,
    has_sub: bool,
    ml: int,
) -> None:
    lx, ly = ml, 42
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


def render_trace_curve_svg(
    trajectory: SupportTrajectory,
    *,
    width: int = 760,
    height: int = 340,
    title: str | None = None,
) -> str:
    """Render a Figure-8-style SVG curve for a single trace."""
    ml, mr, mt, mb = 64, 152, 54, 62
    pw, ph = width - ml - mr, height - mt - mb
    steps = trajectory.steps
    t_max = max(1, len(steps) - 1)

    def x_of(i: int) -> float:
        return ml + (i / t_max) * pw

    def y_of(p: float) -> float:
        return mt + ph * (1.0 - max(0.0, min(1.0, p)))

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
    _append_trace_grid_and_ticks(
        parts, steps, trajectory.prior_prob, ml, mt, pw, ph, x_of, y_of
    )
    has_correct, has_sub = _append_trace_curves(parts, steps, x_of, y_of)
    _append_submit_callout(parts, trajectory, x_of(len(steps) - 1), y_of)
    _append_trace_legend(parts, trajectory, has_correct, has_sub, ml)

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
    ml, mr, mt, mb, gap = 56, 22, 72, 56, 34
    panel_w = (width - ml - mr - gap * (n_panels - 1)) / n_panels
    panel_h = height - mt - mb

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg" '
        f"style=\"font-family:-apple-system,BlinkMacSystemFont,'Inter',sans-serif;background:#ffffff;\">",
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<text x="{ml}" y="24" font-size="13" font-weight="700" fill="#0f172a">{_esc(title)}</text>',
        f'<line x1="{ml}" y1="41" x2="{ml + 20}" y2="41" stroke="#059669" stroke-width="2.6"/>'
        f'<text x="{ml + 26}" y="44" font-size="9.5" fill="#334155">Correct answer P_correct (mean + {"IQR" if band == "iqr" else "95% CI"})</text>'
        f'<line x1="{ml + 278}" y1="41" x2="{ml + 298}" y2="41" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="6,4"/>'
        f'<text x="{ml + 304}" y="44" font-size="9.5" fill="#334155">Submitted answer P_S (hindsight)</text>'
        f'<line x1="{ml + 498}" y1="41" x2="{ml + 518}" y2="41" stroke="#0d9488" stroke-width="1.6" stroke-dasharray="2,2"/>'
        f'<text x="{ml + 524}" y="44" font-size="9.5" fill="#334155">Peak support P_peak</text>',
    ]

    for p_idx, grp in enumerate(groups):
        px = ml + p_idx * (panel_w + gap)
        _append_aggregate_panel(parts, grp, p_idx, px, mt, panel_w, panel_h, band)

    parts.append(
        f'<text x="{ml}" y="{height - 10}" font-size="9" fill="#64748b">'
        "Normalized trace progress t / T (step-function evaluation; submission deficit defined strictly at t = T).</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _append_aggregate_panel(
    parts: list[str],
    grp: GroupAggregateCurves,
    p_idx: int,
    px: float,
    mt: int,
    panel_w: float,
    panel_h: int,
    band: Literal["iqr", "ci95"],
) -> None:
    def x_of(u: float) -> float:
        return px + u * panel_w

    def y_of(v: float) -> float:
        return mt + panel_h * (1.0 - max(0.0, min(1.0, v)))

    deficit = grp.summary.get("mean_deficit_at_submit")
    def_str = f" · mean Δ={deficit * 100:.1f} pts" if deficit is not None else ""
    parts.append(
        f'<text x="{px:.1f}" y="{mt - 8}" font-size="10.5" font-weight="700" fill="#0f172a">'
        f"{_esc(grp.group)} (n={grp.count}{def_str})</text>"
    )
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
        lbl = (
            "Start"
            if tick == 0.0
            else ("Submit" if tick == 1.0 else f"{int(tick * 100)}%")
        )
        parts.append(
            f'<text x="{x_of(tick):.1f}" y="{mt + panel_h + 15}" text-anchor="middle" font-size="9" fill="#475569">{lbl}</text>'
        )

    for series, color, opacity, width_px, dash in (
        (grp.p_peak, "#0d9488", 0.0, 1.6, "2,2"),
        (grp.p_correct, "#059669", 0.16, 2.5, ""),
        (grp.p_submitted, "#dc2626", 0.12, 2.2, "6,4"),
    ):
        _draw_svg_ribbon(
            parts, series, color, opacity, width_px, dash, band, x_of, y_of
        )


def _draw_svg_ribbon(
    parts: list[str],
    series: tuple[CurvePointStats, ...],
    color: str,
    fill_opacity: float,
    width_px: float,
    dash: str,
    band: Literal["iqr", "ci95"],
    x_of: Callable[[float], float],
    y_of: Callable[[float], float],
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
    pts_str = " ".join(f"{x_of(pt.progress):.1f},{y_of(pt.mean):.1f}" for pt in valid)
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(
        f'<polyline fill="none" stroke="{color}" stroke-width="{width_px}"{dash_attr} points="{pts_str}"/>'
    )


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
    "plot_aggregate_curves_matplotlib",
    "plot_trace_curve_matplotlib",
    "render_aggregate_curves_svg",
    "render_trace_curve_svg",
]
