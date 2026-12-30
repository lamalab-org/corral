"""Shared mini-v2 report loading, model names, palettes, and PNG export."""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
ABLATION_ROOT = ROOT / "reports/ablations/mini-v2"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
LOGGER = logging.getLogger(__name__)
COLORS = {"OpenAI": "#A1C181", "Claude": "#86BBD8", "Kimi": "#CF4D6F"}
COMPARISON_COLORS = {"Claude": "#70A0AF", "OpenAI": "#331E38", "Kimi": "#A01A7D"}
LEVEL_BACKGROUNDS = ("#FFFFFF", "#F7F9FA")
GENERATION_SIZES = {1: 9, 2: 20, 3: 36}


PANELS = {"Native agents": "Native coding", "ReAct": "ReAct"}
RESEARCH_AGENTS = {"ai-scientist": "AI Scientist", "denario": "Denario"}
GENERATIONS = ("Earlier", "Middle", "Latest")
FILE_PREFIX = "v2_model_generations"
DATA_CSV = OUTPUT_DIR / "mini_v2_plot_data.csv"
RELEASE_DATES_CSV = OUTPUT_DIR.parent / "data/model_release_dates.csv"
PRICE_CSV = OUTPUT_DIR.parent / "data/model_token_prices.csv"
CSV_METRICS = {
    "pass_at_1": "pass_at_1",
    "pass_at_k": "pass_at_5",
    "pass_hat_k": "pass_pow_5",
}
FAMILIES = {
    "OpenAI": {
        "models": ["gpt-5-2025-08-07", "gpt-5.6-sol", "gpt-6.1-sol"],
        "native": "codex",
    },
    "Claude": {
        "models": ["claude-opus-4-5-20251101", "claude-opus-4-7", "claude-opus-5-5"],
        "native": "claude-code",
    },
    "Kimi": {
        "models": ["kimi-k2-0905", "kimi-k2.5", "kimi-k3.1-pro"],
        "native": "openhands",
    },
}
ENVIRONMENTS = {
    "afm": "AFM",
    "corral_md": "Corral MD",
    "inference_opt": "Inference optimization",
    "psychometrics": "Psychometrics",
    "resistor_network": "Resistor network",
    "retrosynthesis": "Retrosynthesis",
    "spectra_elucidation": "Spectra elucidation",
    "stargazer": "Stargazer",
    "wetlab": "Wetlab",
}
ENVIRONMENT_SHORT_LABELS = {
    "afm": "AFM",
    "corral_md": "Corral\nMD",
    "inference_opt": "Inference\noptimization",
    "psychometrics": "Psychometrics",
    "resistor_network": "Resistor\nnetwork",
    "retrosynthesis": "Retro-\nsynthesis",
    "spectra_elucidation": "Spectra\nelucidation",
    "stargazer": "Stargazer",
    "wetlab": "Wetlab",
}
METRICS = {
    "pass_at_1": "Pass@1 (%)",
    "pass_at_k": "Pass@5 (%)",
    "pass_hat_k": "Pass$^5$ (%)",
}

TAXONOMY = (
    ("Choose a measurement", ("wetlab", "spectra_elucidation")),
    (
        "Infer a model from observations",
        ("resistor_network", "stargazer", "psychometrics"),
    ),
    ("Design a strategy", ("retrosynthesis", "inference_opt")),
    ("Execute a protocol", ("corral_md", "afm")),
)
TAXONOMY_LABELS = {
    **ENVIRONMENTS,
    "wetlab": "Wet lab",
    "spectra_elucidation": "Spectroscopy",
    "resistor_network": "Circuits",
    "stargazer": "Stargazer",
    "psychometrics": "Psychometrics",
    "retrosynthesis": "Retrosynthesis",
    "inference_opt": "Inference\noptimization",
    "corral_md": "Molecular\ndynamics",
    "afm": "Atomic force\nmicroscopy",
}


def output_path(suffix: str) -> Path:
    """Keep filenames shared between plots and workflow targets."""
    return OUTPUT_DIR / f"{FILE_PREFIX}_{suffix}.png"


def load_token_prices() -> dict[str, tuple[float, float]]:
    with PRICE_CSV.open(newline="") as stream:
        return {
            row["model"]: (
                float(row["input_usd_per_million"]),
                float(row["output_usd_per_million"]),
            )
            for row in csv.DictReader(stream)
        }


def collect_rows(data_csv: Path | None = None) -> list[dict]:
    data_csv = DATA_CSV if data_csv is None else data_csv
    with data_csv.open(newline="") as handle:
        source = list(csv.DictReader(handle))
    rows = []
    for environment in ENVIRONMENTS:
        runs = [r for r in source if r["environment"] == environment]
        if not runs:
            continue
        grouped = defaultdict(list)
        for run in runs:
            if (int(run["tasks"]), int(run["trials_per_task"])) != (3, 5):
                raise ValueError(f"Unexpected trial counts: {run['run_id']}")
            grouped[(run["agent"], run["model"])].append(run)
        for family, settings in FAMILIES.items():
            for generation, model in enumerate(settings["models"], start=1):
                for panel, agent in [
                    ("Native agents", settings["native"]),
                    ("ReAct", "react"),
                ]:
                    observed = grouped.get((agent, model), [])
                    if not observed:
                        continue
                    expected_levels = {int(r["level"]) for r in runs}
                    if {int(r["level"]) for r in observed} != expected_levels or len(
                        observed
                    ) != len(expected_levels):
                        raise ValueError(
                            f"Incomplete levels: {environment}/{agent}/{model}"
                        )
                    rows.append(
                        {
                            "environment": environment,
                            "family": family,
                            "agent": agent,
                            "panel": panel,
                            "model": model,
                            "generation": generation,
                            "levels": len(observed),
                            "trials": sum(int(r["trials"]) for r in observed),
                            **{
                                metric: sum(
                                    float(r[CSV_METRICS[metric]]) for r in observed
                                )
                                / len(observed)
                                for metric in METRICS
                            },
                        }
                    )
    return rows


def environment_averages(rows: list[dict]) -> tuple[list[dict], list[str]]:
    expected = {
        (family, generation, panel)
        for family in FAMILIES
        for generation in (1, 2, 3)
        for panel in ("Native agents", "ReAct")
    }
    common = [
        environment
        for environment in ENVIRONMENTS
        if {
            (r["family"], r["generation"], r["panel"])
            for r in rows
            if r["environment"] == environment
        }
        == expected
    ]
    if not common:
        raise ValueError("No environments have complete family/generation coverage")
    grouped = defaultdict(list)
    for row in rows:
        if row["environment"] in common:
            grouped[(row["family"], row["generation"], row["panel"])].append(row)
    averages = []
    for (family, generation, panel), points in sorted(grouped.items()):
        if len(points) != len(common):
            raise ValueError("Duplicated or incomplete environment coverage")
        averages.append(
            {
                "family": family,
                "generation": generation,
                "panel": panel,
                "agent": points[0]["agent"],
                "model": points[0]["model"],
                "environments": len(common),
                "environment_ids": ",".join(common),
                "trials": sum(p["trials"] for p in points),
                **{
                    metric: sum(p[metric] for p in points) / len(points)
                    for metric in METRICS
                },
            }
        )
    return averages, common


def save(fig, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=240)
    # fig.savefig(output.with_suffix(".pdf"))  # Enable vector export when needed.
    LOGGER.info("Saved %s", output.with_suffix(".png"))
    plt.close(fig)
