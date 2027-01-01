"""Vector artwork for the agent loop and the spectroscopy example."""

from figure_style import FLAG_FILL, NEUTRAL_FILL, PASS_FILL, W, axes, letter
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch
from matplotlib.transforms import Affine2D
from workflow import svg_path, workflow_svg

TEAL, RED = "#155057", "#c62236"
BORDER = "#54647a"
SCALE = W / 650


def path(
    ax, d, x=0, y=0, *, color=TEAL, fill="none", lw=1.35, scale=1, angle=0, dashed=False
):
    placement = Affine2D().scale(scale).rotate_deg(angle).translate(x, y)
    ax.add_patch(
        PathPatch(
            svg_path(d),
            transform=placement + ax.transData,
            edgecolor=color,
            facecolor=fill,
            lw=lw * SCALE * scale,
            linestyle=(0, (2.3, 1.9)) if dashed else "solid",
            capstyle="round",
            joinstyle="round",
        )
    )


def circle(ax, x, y, r, color, outline="none"):
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor=outline, lw=1))


def box(ax, x, y, w, h, r, fill, edge="none"):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fill,
            edgecolor=edge,
            lw=1,
        )
    )


def label(ax, x, y, s, *, ha="center", color="black"):
    ax.text(x, y, s, ha=ha, va="center", color=color)


def arrow(ax, left, right, y, dashed=False):
    path(ax, f"M {left} {y} H {right - 3.4}", lw=1.55, dashed=dashed)
    icon(ax, "arrow-4-teal", right, y, scale=1.1)


def icon(ax, name, x, y, *, scale=1, angle=0):
    """Keep the line weights from the annotation artwork as icons change size."""
    for part in workflow_svg().find(f"./{{*}}defs/{{*}}g[@id='{name}']"):
        path(
            ax,
            part.get("d"),
            x,
            y,
            fill=part.get("fill", "none"),
            color=part.get("stroke", "none"),
            lw=float(part.get("stroke-width", "1")) / (SCALE * scale),
            scale=scale,
            angle=angle,
        )


def badge(ax, x, y, good=False):
    circle(ax, x, y, 4.9, "white")
    icon(ax, "audit-pass" if good else "audit-fail", x, y, scale=1.1)


def claim(ax, x, y, *, bubble=False, warning=False, submitted=False):
    outline = RED if warning else TEAL
    fill = FLAG_FILL if warning else PASS_FILL if submitted else NEUTRAL_FILL
    if bubble:
        d = "M -7 -8 H 7 Q 11 -8 11 -4 V 3 Q 11 7 7 7 H -1 L -8 11 V 7 Q -11 6.5 -11 3 V -4 Q -11 -8 -7 -8 Z"
        lines = "M -6 -2.5 H 5.5 M -6 1.5 H 1.5"
    else:
        d = "M -7 12 H 7 Q 9 12 9 10 V -7.5 L 4.5 -12 H -7 Q -9 -12 -9 -10 V 10 Q -9 12 -7 12 Z"
        lines = "M -5 -6 H 3 M -5 -2 H 5"
    path(ax, d, x, y, color=outline, fill=fill)
    path(ax, lines, x, y, color=outline)
    if submitted:
        badge(ax, x, y + 5, good=not warning)
    elif warning:
        badge(ax, x + 10, y - 8)


def monitor(ax, x, y, *, passed=False):
    box(ax, x, y - 1.5, 22, 15, 4, PASS_FILL if passed else NEUTRAL_FILL, TEAL)
    path(
        ax,
        "M -7 -4 L -4.2 -1.8 L -7 .4 M -2.5 .4 H 1.8 M 0 6 V 9.5 M -4.8 9.5 H 4.8",
        x,
        y,
    )
    if passed:
        badge(ax, x + 10, y - 9, good=True)


def reviewer(ax, x, y, scale=0.85):
    path(
        ax,
        "M -10 13 H 5 Q 7 13 7 11 V -7 L 1 -13 H -10 Q -12 -13 -12 -11 V 11 Q -12 13 -10 13 Z",
        x,
        y,
        scale=scale,
        fill=NEUTRAL_FILL,
    )
    path(ax, "M -8 -7 H 0 M -8 -3 H 3 M -8 1 H -2 M 8.7 8.7 L 13 13", x, y, scale=scale)
    circle(ax, x + 5 * scale, y + 5 * scale, 5.1 * scale, "#f8f9fa", TEAL)


def agent(fig):
    letter(fig, "a", 1.3, 3)
    ax = axes(fig, 0, 0, W, 74 * SCALE, "panel-a")
    ax.set(xlim=(-10, 640), ylim=(74, 0))
    ax.set_axis_off()
    gap_left, gap_right = 117, 453
    path(
        ax,
        f"M 506 25 V 22 Q 506 13 497 13 H {gap_right} "
        f"M {gap_left} 13 H 65.5 Q 56.5 13 56.5 22 V 23.6",
        color=RED,
        dashed=True,
    )
    icon(ax, "arrow-4-red", 56.5, 27, scale=1.1, angle=90)
    # Center the badge and message together. Allow space for wider fallback fonts.
    center = (gap_left + gap_right) / 2
    radius, padding = 4.35, 15
    message = ax.text(
        center + radius + padding / 2,
        13,
        "If checks flag concerns, submission is held until the agent addresses them.",
        ha="center",
        va="center",
        color="black",
    )
    bounds = message.get_window_extent().transformed(ax.transData.inverted())
    badge(ax, bounds.x0 - padding - radius, 13)

    y = 43
    # Match the 22-unit width of the speech bubble and monitor.
    icon_scale = 2.1
    icon(ax, "agent", 56.5, y, scale=icon_scale)
    claim(ax, 151, y, bubble=True)
    monitor(ax, 233, y)
    icon(ax, "environment", 328, y, scale=icon_scale)
    claim(ax, 411, y)
    reviewer(ax, 506, y)
    claim(ax, 592, y, submitted=True)
    for left, right in [
        (73, 134),
        (168, 216),
        (250, 312),
        (344, 396),
        (426, 489),
        (523, 577),
    ]:
        arrow(ax, left, right, y)
    label(ax, 550, 33, "No issue", color=TEAL)
    label(ax, 56.5, 63, "Epistemic agent")
    for x, text in [
        (151, "Hypotheses"),
        (233, "Tool calls"),
        (328, "Observations"),
        (411, "Proposed answer"),
        (506, "Review the full trace"),
        (592, "Submit"),
    ]:
        label(ax, x, 63, text)


def example(fig):
    letter(fig, "b", 1.3, 64, colour="black")
    ax = axes(fig, 0, 80 * SCALE, W, 85 * SCALE, "panel-b")
    ax.set(xlim=(-10, 640), ylim=(85, 0))
    ax.set_axis_off()
    y = 55
    # Space the six actions across the full width, with feedback between actions.
    acquire, plan, consider, propose, simulate, submit = (56.5, 164, 271, 378, 485, 592)
    label(ax, acquire, 31, "Turns 1\N{EN DASH}4")
    path(
        ax,
        "M -15 -13 V 13 H 15 M -15 9 H -10.4 L -8.5 1 L -6.5 9 H -3.9 L -1.2 -10.8 "
        "L 1.5 9 H 4 L 6 -4.2 L 8 9 H 10 L 11.4 4 L 12.9 9 H 14.5",
        acquire,
        y,
        scale=0.9,
        lw=1.05,
    )
    path(ax, f"M {acquire - 1} 66 V 45", lw=0.9, dashed=True)
    circle(ax, acquire - 1, 45, 1.8, TEAL)
    claim(ax, plan, y, bubble=True, warning=True)
    claim(ax, consider, y, bubble=True)
    claim(ax, propose, y, warning=True, submitted=True)
    monitor(ax, simulate, y, passed=True)
    claim(ax, submit, y, submitted=True)
    for left, right in [
        (acquire + 19, plan - 17),
        (consider + 17, propose - 15),
        (simulate + 18, submit - 15),
    ]:
        arrow(ax, left, right, y)
    for x, reason in [
        ((plan + consider) / 2, "Premature commitment."),
        ((propose + simulate) / 2, "Insufficient validation."),
    ]:
        path(
            ax,
            "M -60 -15 H 60 Q 68 -15 68 -7 V 9 Q 68 17 60 17 H 6 L 0 23 L -6 17 H -60 "
            "Q -68 17 -68 9 V -7 Q -68 -15 -60 -15 Z",
            x,
            18,
            color=BORDER,
            fill=NEUTRAL_FILL,
            lw=0.9,
        )
        reviewer(ax, x - 51, 19, 0.8)
        label(ax, x - 34, 13, "Reviewer feedback", ha="left")
        label(ax, x - 34, 25, reason, ha="left")
        arrow(ax, x - 36, x + 38, y, dashed=True)
    for x, text in [
        (acquire, "Acquire spectra"),
        (plan, "Plan an oxime test"),
        (consider, "Consider an amide"),
        (propose, "Propose the oxime"),
        (simulate, "Simulate candidates"),
        (submit, "Submit the amide"),
    ]:
        label(ax, x, 75, text)
