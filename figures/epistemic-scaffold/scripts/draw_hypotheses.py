"""Draw supplementary Figure S6 (interpretation and further testing of hypotheses) from local CSV data.

python figures/epistemic-scaffold/scripts/draw_hypotheses.py --paper-dir corral-paper
"""

import numpy as np
from agent_plots import NAVY, publish, read_csv, run, text
from sources import ALL_MODELS, MODELS

# isort: split
import matplotlib as mpl
from category_panels import HEADING, INK
from figure_style import CODING, plot_area, rule, supplement_canvas
from figure_style import SUPPLEMENT_WIDTH as WIDTH
from matplotlib.ticker import PercentFormatter

ENVIRONMENTS = {
    "spectra_elucidation": "Spectroscopy",
    "wetlab": "Wet lab",
    "resistor_network": "Circuit",
    "psychometrics": "Psychometrics",
    "retrosynthesis": "Retrosynthesis",
    "inference_opt": "ML optimisation",
    "corral_md": "Molecular dynamics",
    "stargazer": "Stargazer",
}


def model_heatmaps(ax, data, environments, order):
    """Compare both outcomes with identical scales, rows and model columns."""
    models = [
        (family, version, key)
        for family, version, key, _ in ALL_MODELS
        if key in MODELS
    ]
    values = np.array([[data[env, key] for _, _, key in models] for env in order])
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 100)):
        raise ValueError("Expected a percentage for every model and environment.")
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "hypothesis_rates", ["#f5f9fb", "#c5dfe6", "#88b6c1", "#4b788f", NAVY]
    )
    norm = mpl.colors.Normalize(0, 100)
    # Use the cell's relative luminance to keep the printed numbers legible.
    rgb = cmap(norm(values))[..., :3]
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = linear @ [0.2126, 0.7152, 0.0722]
    colours = np.where(
        luminance < 0.179, "white", np.where(luminance < 0.26, "black", INK)
    )
    left, gap, top, height = 72, 10, 320, 122
    width = (WIDTH - left - gap) / 2
    step = width / len(models)
    text(ax, 0, 282, "b", size="large", bold=True)
    for i, env in enumerate(order):
        text(ax, 0, top + (i + 0.5) * height / len(order), environments[env])

    for metric, label in enumerate(("Test result interpreted", "Further test")):
        x = left + metric * (width + gap)
        text(
            ax,
            x + width / 2,
            282,
            label,
            align="center",
            bold=True,
            size=mpl.rcParams["axes.labelsize"],
        )
        grid = plot_area(ax, x, top, width, height)
        grid.set(xlim=(0, len(models)), ylim=(len(order), 0))
        grid.set_axis_off()
        mesh = grid.pcolormesh(
            values[:, :, metric],
            cmap=cmap,
            norm=norm,
            edgecolors="white",
            linewidth=mpl.rcParams["axes.linewidth"],
        )
        mesh.set_gid(("interpreted", "further-test")[metric])
        for j, (family, version, _) in enumerate(models):
            if j == 0 or models[j - 1][0] != family:
                count = sum(m[0] == family for m in models)
                text(
                    ax,
                    x + (j + count / 2) * step,
                    296,
                    family,
                    align="center",
                    bold=True,
                )
                rule(ax, x + j * step + 1, x + (j + count) * step - 1, 302)
            text(ax, x + (j + 0.5) * step, 311, version, align="center")
        for (i, j), value in np.ndenumerate(values[:, :, metric]):
            text(
                grid,
                j + 0.5,
                i + 0.5,
                f"{value:.1f}",
                align="center",
                color=colours[i, j, metric],
            )

    bar = plot_area(ax, (WIDTH + left) / 2 - 87, 451, 174, 5)
    scale = ax.figure.colorbar(
        mesh,
        cax=bar,
        orientation="horizontal",
        ticks=[0, 25, 50, 75, 100],
        format=PercentFormatter(100, decimals=0),
    )
    scale.solids.set_rasterized(False)
    scale.solids.set_edgecolor("face")  # Avoid seams between vector colour swatches.


def hypotheses(rows, environments):
    """Separate the environment means from the full model-specific readout."""
    data = {
        (r["environment"], r["model"]): (r["interpreted_pct"], r["further_test_pct"])
        for r in rows
    }
    centers = {
        env: np.mean([data[env, m] for m in MODELS], axis=0) for env in environments
    }
    ax = supplement_canvas(468)
    text(ax, 0, 6, "a", bold=True, size="large")
    axis = plot_area(ax, 29, 20, 330, 225)
    axis.set(
        xlim=(55, 90),
        ylim=(25, 75),
        xticks=range(55, 91, 5),
        yticks=range(25, 76, 10),
        xlabel="Test result interpreted (%)",
    )
    axis.set_ylabel("Further test (%)", rotation=0, ha="left", va="bottom")
    axis.yaxis.set_label_coords(0, 1.04)
    edge = mpl.rcParams["axes.edgecolor"]
    axis.grid(color=edge, alpha=0.3)
    # Diagonals mark equal differences between the two cumulative rates.
    for gap in (0, 10, 20, 30, 40):
        a, b = max(55, 25 + gap), min(90, 75 + gap)
        axis.plot([a, b], [a - gap, b - gap], ls="--", color=edge, alpha=0.72, zorder=1)
        if gap <= 10:
            caption = "Equal rates" if gap == 0 else "10 pp gap"
            axis.annotate(
                caption,
                (b, 75),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                va="bottom",
            )
        else:
            axis.annotate(
                f"{gap} pp",
                (90, 90 - gap),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
            )

    # Offset labels in print points while keeping each marker in data coordinates.
    offsets = {
        "corral_md": (10, 4),
        "inference_opt": (-12, -7),
        "stargazer": (15, 4),
        "spectra_elucidation": (16, 3),
        "wetlab": (12, 7),
        "resistor_network": (-9, -7),
        "psychometrics": (-10, -19),
        "retrosynthesis": (13, -6),
    }
    largest = sorted(centers, key=lambda env: centers[env][0] - centers[env][1])[-2:]
    if set(largest) != {"wetlab", "spectra_elucidation"}:
        raise ValueError("Check the highlighted environments in the S6 caption.")
    scale = ax.figure.get_figwidth() * 72 / WIDTH
    for env, (a, b) in centers.items():
        dx, dy = offsets[env]
        color = CODING if env in largest else NAVY
        name = environments[env]
        if env in largest:
            name += f"   {a - b:.1f} pp"
        axis.plot(a, b, marker="o", mec="white", ms=9, color=color, zorder=3, gid=env)
        axis.annotate(
            name,
            (a, b),
            xytext=(dx * scale, -dy * scale),
            textcoords="offset points",
            ha="right" if dx < 0 else "left",
            va="center",
            color=color,
            bbox={"pad": 0.65, "facecolor": "white", "edgecolor": "none"},
            arrowprops={
                "arrowstyle": "-",
                "color": color,
                "relpos": (1 if dx < 0 else 0, 0.5),
                "shrinkA": 1,
                "shrinkB": 4,
            },
            **HEADING,
        )
    order = sorted(centers, key=lambda env: -centers[env][1])
    model_heatmaps(ax, data, environments, order)
    return ax.figure


@mpl.rc_context()
def build(data_dir, output_dir, paper_dir=None):
    rows = read_csv(data_dir, "hypotheses")
    for row in rows:
        for field in ("interpreted_pct", "further_test_pct"):
            row[field] = float(row[field])
    reviewed = sum(int(r["reviewed"]) for r in rows)
    usable = sum(int(r["with_hypotheses"]) for r in rows)
    audit = read_csv(data_dir, "trial_audit")
    trials = len(audit) * 5
    filtered = sum(
        r[f"trial_{i}"] == "content_filter"
        for r in audit
        for i in r["no_assistant_turn"].split()
    )
    if filtered != trials - reviewed:
        raise ValueError(
            "Review the reasons for missing annotations in the S6 caption."
        )
    if sum(int(r["reviewed"]) for r in audit) != reviewed:
        raise ValueError("The audit and hypothesis counts refer to different samples.")
    title = "The gap between interpretation and further testing is largest in the wet lab and spectroscopy"
    publish(
        "hypotheses",
        hypotheses(rows, ENVIRONMENTS),
        title,
        output_dir,
        paper_dir,
        counts={
            "FilteredTrials": filtered,
            "TotalTrials": trials,
            "ReviewedTraces": reviewed,
            "TracesWithHypotheses": usable,
        },
    )


if __name__ == "__main__":
    run(build, __doc__)
