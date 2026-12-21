"""Shared drawing primitives for the Mini v2 figures."""

from matplotlib.patches import Rectangle

INK = "#133348"
MUTED = "#456073"
FAINT = "#DDE7ED"
TEAL = "#00796E"
AMBER = "#F5AD4C"
RUST = "#A6461B"
BLUE = "#375F96"
WHITE = "#FFFFFF"
WIDTH = 1000


def text(ax, x, y, label, size=18, color=INK, bold=False, align="left"):
    return ax.text(
        x,
        y,
        label,
        fontsize=size * 0.72,
        color=color,
        ha=align,
        va="center",
        weight="bold" if bold else "regular",
    )


def block(ax, x, y, w, h, color):
    ax.add_patch(Rectangle((x, y - h / 2), w, h, fc=color, ec="none"))
