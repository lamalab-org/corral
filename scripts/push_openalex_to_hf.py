"""Update the five OpenAlex dataset configs together, preserving unrefreshed years.

Run `python scripts/push_openalex_to_hf.py --report-dir analysis/results/openalex_2026
--dry-run` to prepare a release. Omit --dry-run to publish. The annual snapshots
in figures/openalex must already include the years in the new report.
"""

from __future__ import annotations

import argparse
import filecmp
import json
import os
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import Dataset
from dotenv import load_dotenv
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.openalex.openalex_results import HF_REPO, HF_SHARD, openalex_results

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "analysis/results/openalex_hf"
ANNUAL = ROOT / "figures/openalex"
YEAR = "publication_year"
CONFIGS = (
    "works_all_hits",
    "works_expanded",
    "works_strict",
    "yearly_counts",
    "yearly_authors",
)


def check_totals(works: pa.Table, counts: pd.DataFrame, authors: pd.DataFrame) -> None:
    """Check both annual reports against the exact records being published."""
    records = works.select([YEAR, "openalex_id", "tier", "author_ids"]).to_pandas()
    if (
        records.openalex_id.isna().any()
        or records.duplicated([YEAR, "openalex_id"]).any()
    ):
        raise ValueError("Expected one record per publication year and OpenAlex ID")
    if not records.tier.isin(["strict", "expanded"]).all():
        raise ValueError("Unexpected OpenAlex tier")
    counts, authors = (
        t.set_index(YEAR, verify_integrity=True) for t in (counts, authors)
    )
    if set(records[YEAR]) != set(counts.index) or not counts.index.equals(
        authors.index
    ):
        raise ValueError("Inconsistent report years")
    for year, group in records.groupby(YEAR):
        for tier, subset in [
            ("expanded", group),
            ("strict", group[group.tier == "strict"]),
        ]:
            if len(subset) != counts.loc[year, f"{tier}_papers"]:
                raise ValueError(f"{year} {tier} work count mismatch")
            ids = {
                x.strip()
                for row in subset.author_ids.dropna()
                for x in row.split("|")
                if x.strip()
            }
            if len(ids) != authors.loc[year, f"{tier}_unique_authors"]:
                raise ValueError(f"{year} {tier} author count mismatch")
    logger.info(
        "{} work-year rows, {} distinct OpenAlex IDs",
        len(records),
        records.openalex_id.nunique(),
    )


def prepare(base: Path, report: Path, out: Path, annual: Path = ANNUAL) -> list[int]:
    """Build from a pinned release, replacing only the complete years supplied."""
    summary = json.loads((report / "summary.json").read_text())
    if summary["status"] != "ok":
        raise ValueError("OpenAlex report is incomplete")
    start, end = summary["year_range"]
    years = list(range(start, end + 1))
    openalex_results(annual / "yearly_counts.csv")
    tables = {}
    for config in ("yearly_counts", "yearly_authors"):
        previous = pd.read_parquet(base / config / HF_SHARD)
        fresh = pd.read_csv(report / f"{config}.csv", float_precision="round_trip")
        current = pd.read_csv(annual / f"{config}.csv", float_precision="round_trip")
        if (
            sorted(fresh[YEAR]) != years
            or not fresh.retrieved_on.eq(summary["retrieved_on"]).all()
        ):
            raise ValueError(f"Inconsistent date range in {config}")
        if not fresh.provisional.eq(
            fresh[YEAR].isin(summary["provisional_years"])
        ).all():
            raise ValueError(f"Inconsistent provisional status in {config}")
        if "retrieved_on" not in previous:
            previous["retrieved_on"] = float("nan")
            previous["provisional"] = False
        combined = pd.concat(
            [previous[~previous[YEAR].isin(years)], fresh], ignore_index=True
        )
        pd.testing.assert_frame_equal(
            combined.sort_values(YEAR).reset_index(drop=True), current, check_exact=True
        )
        tables[config] = current

    old = pq.read_table(base / "works_all_hits" / HF_SHARD)
    keep = pc.invert(pc.is_in(old[YEAR], value_set=pa.array(years)))
    archived = old.filter(keep)
    if not filecmp.cmp(
        report / "works_all_hits.csv", report / "works_expanded.csv", shallow=False
    ):
        raise ValueError("The all-hits and expanded reports differ")
    fresh = pd.read_csv(
        report / "works_all_hits.csv", keep_default_na=False, na_values=[""]
    )
    strict = pd.read_csv(
        report / "works_strict.csv", keep_default_na=False, na_values=[""]
    )
    if list(fresh.columns) != old.column_names or not fresh[YEAR].isin(years).all():
        raise ValueError("Unexpected columns or years in the works report")
    if not fresh.publication_date.str[:4].eq(fresh[YEAR].astype(str)).all():
        raise ValueError("Inconsistent publication dates")
    if len(fresh) != summary["n_expanded"] or len(strict) != summary["n_strict"]:
        raise ValueError("Work counts differ from the run summary")
    pd.testing.assert_frame_equal(
        fresh[fresh.tier == "strict"].reset_index(drop=True), strict
    )
    updated = pa.Table.from_pandas(fresh, schema=old.schema, preserve_index=False)
    works = pa.concat_tables([archived, updated])
    check_totals(works, tables["yearly_counts"], tables["yearly_authors"])
    for config in CONFIGS:
        if config == "works_expanded":
            continue  # Both configs intentionally point to identical data.
        if config in tables:
            table = Dataset.from_pandas(tables[config], preserve_index=False).data.table
        elif config == "works_strict":
            table = works.filter(pc.equal(works["tier"], "strict"))
        else:
            table = works
        path = out / config / HF_SHARD
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path, row_group_size=1000)
        logger.info("{}: {} rows", config, len(table))
    return years


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument(
        "--card", type=Path, help="Updated dataset card to include in this release"
    )
    parser.add_argument(
        "--revision", help="Require this full parent commit for the release"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    api = HfApi(token=os.getenv("HF_TOKEN"))
    info = api.dataset_info(HF_REPO, files_metadata=True)
    if args.revision and info.sha != args.revision:
        raise ValueError(
            f"Dataset has advanced to {info.sha}. Review before publishing."
        )
    base = CACHE / info.sha
    out = CACHE / "preview"
    files = {f.rfilename: f for f in info.siblings if f.rfilename.endswith(".parquet")}
    if set(files) != {f"{c}/{HF_SHARD}" for c in CONFIGS}:
        raise ValueError("Unexpected dataset layout. Review configs before publishing.")
    if (
        files[f"works_all_hits/{HF_SHARD}"].lfs.sha256
        != files[f"works_expanded/{HF_SHARD}"].lfs.sha256
    ):
        raise ValueError("Published expanded and all-hits configs differ")
    for config in ("works_all_hits", "yearly_counts", "yearly_authors"):
        hf_hub_download(
            HF_REPO,
            f"{config}/{HF_SHARD}",
            repo_type="dataset",
            revision=info.sha,
            local_dir=base,
            token=api.token,
        )
    years = prepare(base, args.report_dir, out)
    span = str(years[0]) if len(years) == 1 else f"{years[0]}-{years[-1]}"
    operations = []
    for config in CONFIGS:
        src = "works_all_hits" if config == "works_expanded" else config
        operations.append(
            CommitOperationAdd(
                path_in_repo=f"{config}/{HF_SHARD}",
                path_or_fileobj=out / src / HF_SHARD,
            )
        )
    operations.append(
        CommitOperationAdd(
            path_in_repo=f"reports/{span}/summary.json",
            path_or_fileobj=args.report_dir / "summary.json",
        )
    )
    if args.card:
        operations.append(
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=args.card)
        )
    logger.info(
        "Base {}. Prepared {}", info.sha, [op.path_in_repo for op in operations]
    )
    if not args.dry_run:
        commit = api.create_commit(
            repo_id=HF_REPO,
            repo_type="dataset",
            parent_commit=info.sha,
            operations=operations,
            commit_message=f"Refresh {span} OpenAlex reports and annual totals",
        )
        logger.success("Published {}", commit.commit_url)


if __name__ == "__main__":
    main()
