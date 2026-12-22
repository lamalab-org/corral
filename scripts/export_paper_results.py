"""Export an analysis to the paper's version 1 results JSON.

Generate the OpenAlex snapshot with local counts or a pinned Hugging Face revision.
    python scripts/export_paper_results.py openalex
    python scripts/export_paper_results.py openalex --from-hf --revision COMMIT

Import one analysis from any paper-format snapshot, preserving other results and tables.
    python scripts/export_paper_results.py merge NAME --input snapshot.json --output results.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.openalex.openalex_results import DATA, openalex_from_hf, openalex_results

PROVENANCE = ("project", "git_commit", "run_id", "created_at")


def load_results(path: Path) -> dict:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != 1:
        raise ValueError(f"Unsupported paper results schema in {path}")
    return document


def export_results(
    output: Path,
    namespace: str,
    *,
    source: dict,
    entries: list[dict],
    created_at: str,
    provenance: dict | None = None,
) -> None:
    """Replace one analysis's scalar results and provenance, leaving the rest intact."""
    if not namespace or "." in namespace or namespace in PROVENANCE:
        raise ValueError(f"Invalid analysis name: {namespace!r}")
    prefix = namespace + "."
    if not entries or any(not r["id"].startswith(prefix) for r in entries):
        raise ValueError(f"Expected results with the prefix {prefix}")
    document = (
        load_results(output)
        if output.exists()
        else {"schema_version": 1, "source": {}, "results": []}
    )
    metadata = document["source"]
    if not metadata or metadata.get("run_id", "").startswith(namespace + "-"):
        if provenance is None:
            revision = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            metadata.update(
                project="corral",
                git_commit=revision,
                run_id=f"{namespace}-{created_at}",
                created_at=created_at,
            )
        else:
            metadata.update({key: provenance[key] for key in PROVENANCE})
    metadata[namespace] = source
    others = [r for r in document["results"] if not r["id"].startswith(prefix)]

    # Each scalar also defines a Raw command. Tables share this LaTeX namespace.
    tables = document.get("tables", [])
    ids = {r["id"] for r in others + tables}
    commands = {t["command"] for t in tables if "command" in t}
    for r in others:
        commands.update((r["command"], r["command"] + "Raw"))
    for entry in entries:
        command = entry["command"]
        if not re.fullmatch(r"[A-Z][A-Za-z0-9]*", command):
            raise ValueError(f"Invalid LaTeX command: {command}")
        if entry["id"] in ids or {command, command + "Raw"} & commands:
            raise ValueError(
                f"Duplicate result or LaTeX command: {entry['id']} / {command}"
            )
        if not isinstance(entry.get("formatted"), str) or type(
            entry.get("value")
        ) not in (int, float, str):
            raise ValueError(f"Invalid result value for {entry['id']}")
        ids.add(entry["id"])
        commands.update((command, command + "Raw"))

    # Redrawing an unchanged figure should not reorder the paper's result commands.
    previous = [r for r in document["results"] if r["id"].startswith(prefix)]
    if entries != previous:
        document["results"] = others + entries
    payload = json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload, encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="action", required=True)
    merge = commands.add_parser(
        "merge", help="Import one analysis from a paper results JSON"
    )
    merge.add_argument(
        "namespace", help="Source key and prefix before the dot in result IDs"
    )
    merge.add_argument("--input", type=Path, required=True)
    merge.add_argument("--output", type=Path, required=True)

    oa = commands.add_parser(
        "openalex", help="Calculate results from annual publication counts"
    )
    inputs = oa.add_mutually_exclusive_group()
    inputs.add_argument("--counts", type=Path, default=DATA / "yearly_counts.csv")
    inputs.add_argument(
        "--from-hf", action="store_true", help="Use the published annual counts"
    )
    oa.add_argument("--revision", help="Hugging Face dataset revision (default main)")
    oa.add_argument("--output", type=Path, default=DATA / "openalex.json")

    args = parser.parse_args(argv)
    if args.action == "merge":
        snapshot = load_results(args.input)
        meta = snapshot["source"]
        if args.namespace not in meta:
            raise ValueError(f"Missing source for {args.namespace}")
        export_results(
            args.output,
            args.namespace,
            source=meta[args.namespace],
            entries=[
                r
                for r in snapshot["results"]
                if r["id"].startswith(args.namespace + ".")
            ],
            created_at=meta["created_at"],
            provenance=meta,
        )
        return
    if args.from_hf:
        source, entries = openalex_from_hf(args.revision or "main")
    elif args.revision:
        parser.error("--revision requires --from-hf")
    else:
        source, entries = openalex_results(args.counts, output=args.output)
    export_results(
        args.output,
        "openalex",
        source=source,
        entries=entries,
        created_at=source["retrieved_on"],
    )


if __name__ == "__main__":
    main()
