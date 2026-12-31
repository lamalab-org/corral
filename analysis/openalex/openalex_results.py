"""Validate the annual OpenAlex counts and calculate the values cited in Corral.

Use scripts/export_paper_results.py openalex to write the paper JSON.
"""

from __future__ import annotations

import csv
import hashlib
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "figures" / "openalex"
HF_REPO = "jablonkagroup/rise_ai_scientists"
HF_SHARD = "train-00000-of-00001.parquet"


def openalex_results(
    counts: Path, *, output: Path | None = None
) -> tuple[dict, list[dict]]:
    """Describe the first, penultimate and latest calendar years in the plot."""
    with counts.open(encoding="utf-8", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: int(r["publication_year"]))
    years = [int(row["publication_year"]) for row in rows]
    if len(years) < 3 or years != list(range(years[0], years[-1] + 1)):
        raise ValueError("Expected at least three consecutive years, one row per year")
    for row in rows:
        strict = int(row["strict_papers"])
        expanded = int(row["expanded_papers"])
        total = int(row["total_field_papers"])
        if not (0 <= strict <= expanded <= total and expanded > 0):
            raise ValueError(
                f"Invalid publication counts for {row['publication_year']}"
            )

    latest = rows[-1]
    retrieved = date.fromisoformat(latest["retrieved_on"])
    provisional = latest["provisional"].lower()
    if provisional not in {"true", "false"}:
        raise ValueError("Expected a boolean provisional flag for the latest year")
    same_folder = (
        output is not None and counts.resolve().parent == output.resolve().parent
    )
    source = {
        "annual_counts": counts.name
        if counts.is_absolute() or same_folder
        else counts.as_posix(),
        "sha256": hashlib.sha256(counts.read_bytes()).hexdigest(),
        "retrieved_on": retrieved.isoformat(),
        "provisional": provisional == "true",
    }
    entries = []

    def add(name: str, value: float | str, unit: str, description: str) -> None:
        if unit == "percent":
            formatted = f"{value:.2%}".replace("%", r"\%")
        elif unit == "papers":
            formatted = f"{value:,}"
        elif unit == "date":
            formatted = f"{retrieved.day} {retrieved:%B %Y}"
        else:
            formatted = str(value)
        entries.append(
            {
                "id": f"openalex.{name}",
                "command": "OpenAlex" + name,
                "value": value,
                "formatted": formatted,
                "unit": unit,
                "description": description,
            }
        )

    for prefix, row in [("First", rows[0]), ("Previous", rows[-2]), ("", latest)]:
        year = int(row["publication_year"])
        strict = int(row["strict_papers"])
        expanded = int(row["expanded_papers"])
        add(prefix + "Year", year, "year", f"Publication year for the {year} counts.")
        add(prefix + "StrictCount", strict, "papers", f"AI-scientist papers in {year}.")
        add(
            prefix + "ExpandedCount", expanded, "papers", f"AI and ML papers in {year}."
        )
        add(
            prefix + "StrictShare",
            strict / expanded,
            "percent",
            f"AI-scientist share of AI and ML papers in {year}.",
        )

    field_count = int(latest["total_field_papers"])
    add(
        "FieldCount",
        field_count,
        "papers",
        "All eligible chemistry and materials science works in the latest year.",
    )
    add(
        "FieldShare",
        int(latest["strict_papers"]) / field_count,
        "percent",
        "AI-scientist share of all eligible works in the latest year.",
    )
    add(
        "Retrieved",
        retrieved.isoformat(),
        "date",
        "OpenAlex retrieval date for the latest year.",
    )
    add(
        "Provisional",
        int(source["provisional"]),
        "flag",
        "Whether the latest count is provisional.",
    )
    return source, entries


def openalex_from_hf(
    revision: str | None = None, *, counts: Path | None = None
) -> tuple[dict, list[dict]]:
    """Fetch only the annual table and use the same calculation as local builds."""
    import pandas as pd
    from figures.scripts import figure_data as release

    commit = release.REVISIONS[release.PUBLICATIONS]
    if revision is None or revision == commit:
        parquet = release.shard(release.PUBLICATIONS, "yearly_counts")
    else:
        from huggingface_hub import HfApi, hf_hub_download

        commit = HfApi().dataset_info(HF_REPO, revision=revision).sha
        parquet = hf_hub_download(
            HF_REPO, f"yearly_counts/{HF_SHARD}", repo_type="dataset", revision=commit
        )
    with TemporaryDirectory() as tmp:
        table = Path(tmp) / "yearly_counts.csv"
        pd.read_parquet(parquet).to_csv(table, index=False)
        source, entries = openalex_results(table)
        if counts is not None:
            counts.parent.mkdir(parents=True, exist_ok=True)
            counts.write_bytes(table.read_bytes())
    source["datasets"] = {HF_REPO: commit}
    source["annual_counts"] = (
        f"hf://datasets/{HF_REPO}@{commit}/yearly_counts/{HF_SHARD}"
    )
    return source, entries
