"""Collect model-level counts for the standard Mini v2 evidence figure.

Run .venv/bin/python -B figures/hypothesis-falsification/standard.py from the repo
root. The PDF, SVG and PNG are written alongside the scripts by default.
Use --output-dir to choose a different destination and --summary-csv to save counts.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.hypothesis_falsification.cross_environment import DATA, MODELS
from analysis.hypothesis_falsification.cross_environment.analysis import counts

ENVIRONMENTS = ("WetLab", "Spectra")
MODEL_ROWS = [
    (family, model, version)
    for family, versions in MODELS.items()
    for model, version in versions.items()
]
ROWS = [*MODEL_ROWS, ("All", "All", "All models")]
COLUMNS = [
    "eligible",
    "resolved",
    "failed_resolved",
    "failed_total",
    "checked_failures",
    "conflict",
]


def standard_counts():
    """Compute each conditional rate from pooled counts, including the overall row."""
    trials = pd.read_csv(DATA / "trials.csv").set_index(
        "execution_id", verify_integrity=True
    )
    records = []
    for env in ENVIRONMENTS:
        full = trials.loc[trials.environment.eq(env)]
        groups = full.groupby("model")
        differences = set(groups.groups) ^ {model for _, model, _ in MODEL_ROWS}
        if differences:
            raise ValueError(
                f"{env} model list differs from the audit by {sorted(differences)}"
            )
        for family, model, version in ROWS:
            group = full if model == "All" else groups.get_group(model)
            row = counts(group)
            records.append(
                {
                    "environment": env,
                    "family": family,
                    "model": model,
                    "version": version,
                    "pairs": group.groupby(["agent", "model"]).ngroups,
                    **{name: row[name] for name in COLUMNS},
                }
            )
    return pd.DataFrame(records).set_index(["environment", "model"])


def main(render):
    parser = argparse.ArgumentParser(
        description="Render the WetLab and Spectra evidence figure."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument(
        "--summary-csv", action="store_true", help="Also write standard-summary.csv."
    )
    args = parser.parse_args()
    output = args.output_dir

    table = standard_counts()
    output.mkdir(parents=True, exist_ok=True)
    render(table, output / "standard")
    if args.summary_csv:
        table.to_csv(output / "standard-summary.csv")


if __name__ == "__main__":
    from draw import render

    main(render)
