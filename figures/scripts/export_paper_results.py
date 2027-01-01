"""Export the paper's version 1 results JSON and the figures it describes.

Export main-figure values, S1-S13 and the prevalence table, or refresh a paper checkout.
    python figures/scripts/export_paper_results.py all --output-dir .corral/standalone-export
    python figures/scripts/export_paper_results.py all --output-dir corral-paper

Generate the OpenAlex snapshot with local counts or a pinned Hugging Face revision.
    python figures/scripts/export_paper_results.py openalex
    python figures/scripts/export_paper_results.py openalex --from-hf --revision COMMIT

Import one analysis from any paper-format snapshot, preserving other results and tables.
    python figures/scripts/export_paper_results.py merge NAME --input snapshot.json --output results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
PROVENANCE = ("project", "git_commit", "run_id", "created_at")
RESULTS = Path("results/results.json")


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
                cwd=ROOT,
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
            if "local_changes" in provenance:
                metadata["local_changes"] = provenance["local_changes"]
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
        # Keep each analysis in its original position, even when its values change.
        index = next(
            (
                i
                for i, r in enumerate(document["results"])
                if r["id"].startswith(prefix)
            ),
            len(others),
        )
        document["results"] = others[:index] + entries + others[index:]
    payload = json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload, encoding="utf-8")


def count(namespace, name, value, unit="count", description=None, *, prefix=""):
    item = {
        "id": f"{namespace}.{name}",
        "command": prefix + name,
        "value": value,
        "formatted": f"{value:,}",
        "unit": unit,
    }
    if description:
        item["description"] = description
    return item


def percent(namespace, name, fraction, precision=1, description=None, *, prefix=""):
    item = count(
        namespace, name, float(fraction), "percent", description, prefix=prefix
    )
    item.update(
        precision=precision, formatted=f"{fraction:.{precision}%}".replace("%", r"\%")
    )
    return item


@contextmanager
def paper_export(destination):
    """Validate a complete update before installing it in a paper checkout."""
    destination = destination.resolve()
    builder = destination / "scripts/results_build.py"
    if not builder.is_file():
        # A standalone export (also used to assemble a multi-figure refresh).
        destination.mkdir(parents=True, exist_ok=True)
        yield destination
        return
    with TemporaryDirectory(dir=destination) as tmp:
        stage = Path(tmp)
        if (destination / RESULTS).exists():
            (stage / RESULTS).parent.mkdir()
            shutil.copyfile(destination / RESULTS, stage / RESULTS)
        yield stage
        subprocess.run(
            [sys.executable, builder, "--from-dir", stage], cwd=destination, check=True
        )


def results_digest(entries):
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def save_snapshot(path, namespace, metadata, entries, created_at=None):
    """Keep the original run ID and timestamp when the figure has not changed."""
    previous = load_results(path) if path.exists() else {}
    if (
        previous.get("source", {}).get(namespace) == metadata
        and previous.get("results") == entries
    ):
        return
    # A changed standalone snapshot needs fresh provenance, even if its previous
    # version came from a multi-figure run.
    with TemporaryDirectory(dir=path.parent) as tmp:
        replacement = Path(tmp) / path.name
        export_results(
            replacement,
            namespace,
            source=metadata,
            entries=entries,
            created_at=created_at or datetime.now(timezone.utc).isoformat(),
        )
        replacement.replace(path)


def publish_figure(
    destination,
    namespace,
    script,
    entries,
    pdf,
    *artwork,
    source=None,
    main=False,
    snapshot=None,
):
    """Export the displayed estimates and artwork together. Inputs stay in Corral."""
    metadata = dict(source or {})
    metadata.update(
        figure=Path(script).resolve().relative_to(ROOT).as_posix(),
        pdf=pdf.name,
        figure_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
        results_sha256=results_digest(entries),
    )
    created = metadata.get("retrieved_on") or datetime.now(timezone.utc).isoformat()
    if snapshot is not None:
        save_snapshot(snapshot, namespace, metadata, entries, created)
    if destination is None:
        return
    with paper_export(destination) as stage:
        export_results(
            stage / RESULTS,
            namespace,
            source=metadata,
            entries=entries,
            created_at=created,
        )
        target = stage / ("figures" if main else "figures/appendix")
        target.mkdir(parents=True, exist_ok=True)
        for path in (pdf, *artwork):
            # The paper installer pairs each editable SVG with its PDF by stem.
            name = pdf.with_suffix(".svg").name if path.suffix == ".svg" else path.name
            shutil.copyfile(path, target / name)


def export_all(destination):
    """Use the figure entry points so caption estimates and graphics share inputs."""
    from figures.scripts.main_figure_results import main_figures

    figures = ROOT / "figures"
    annotation = figures / "epistemic-annotation/five-panel-source-data"
    scaffold = figures / "epistemic-scaffold"
    scripts = [
        (figures / "openalex/draw_publications.py",),
        (annotation / "draw_prevalence.py",),
        (annotation / "table_prevalence.py",),
        (figures / "human-annotation/draw.py",),
        (figures / "hypothesis-falsification/scripts/draw_by_agent.py",),
        (scaffold / "scripts/agent_appendix.py", "--data-dir", scaffold / "data"),
        (figures / "mini-selection/draw.py",),
        (figures / "reviewer-family/draw.py",),
        (figures / "tool-verbosity/draw.py",),
    ]
    with paper_export(destination) as stage, TemporaryDirectory() as work:
        for script, *args in scripts:
            subprocess.run(
                [
                    sys.executable,
                    script,
                    *args,
                    "--output-dir",
                    work,
                    "--paper-dir",
                    stage,
                ],
                check=True,
            )
        path = stage / RESULTS
        for namespace, metadata, entries in main_figures(artwork_dir=stage / "figures"):
            export_results(
                path,
                namespace,
                source={**metadata, "results_sha256": results_digest(entries)},
                entries=entries,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
        record_provenance(path)


def record_provenance(path):
    """Identify a complete figure export by its code revision and sources."""
    document = load_results(path)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    modified = subprocess.check_output(
        [
            "git",
            "diff",
            "--name-only",
            "HEAD",
            "--",
            "figures/Snakefile",
            "figures/*.py",
            "figures/*.csv",
            "reports/human_annotation",
        ],
        cwd=ROOT,
    )
    # Record the base commit and distinguish a local rebuild from a clean one.
    source = document["source"]
    source.update(project="corral", git_commit=revision, local_changes=bool(modified))
    fingerprint = {key: value for key, value in source.items() if key not in PROVENANCE}
    digest = hashlib.sha256(
        json.dumps(fingerprint, sort_keys=True).encode()
    ).hexdigest()
    run_id = f"figures-{revision[:12]}-{digest[:12]}"
    if source.get("run_id") != run_id:
        source.update(run_id=run_id, created_at=datetime.now(timezone.utc).isoformat())
    path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def merge_snapshot(output, path, namespace):
    """Import one result group and check for command or ID collisions."""
    snapshot = load_results(path)
    meta = snapshot["source"]
    if namespace not in meta:
        raise ValueError(f"Missing source for {namespace}")
    export_results(
        output,
        namespace,
        source=meta[namespace],
        entries=[r for r in snapshot["results"] if r["id"].startswith(namespace + ".")],
        created_at=meta["created_at"],
        provenance=meta,
    )


def main(argv: list[str] | None = None) -> None:
    from figures.openalex.openalex_results import (
        DATA,
        openalex_from_hf,
        openalex_results,
    )

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="action", required=True)
    bundle = commands.add_parser(
        "all",
        help="Export main and supplementary results with Figure 2 and S1-S13 artwork",
    )
    bundle.add_argument("--output-dir", type=Path, required=True)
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
    inputs.add_argument(
        "--counts",
        type=Path,
        help="Override the pinned release with a local counts file",
    )
    inputs.add_argument(
        "--from-hf", action="store_true", help="Use the published annual counts"
    )
    oa.add_argument("--revision", help="Override the pinned Hugging Face revision")
    oa.add_argument(
        "--write-counts",
        type=Path,
        help="Save the annual table from the release as CSV",
    )
    oa.add_argument("--output", type=Path, default=DATA / "openalex.json")

    args = parser.parse_args(argv)
    if args.action == "all":
        export_all(args.output_dir)
        return
    if args.action == "merge":
        merge_snapshot(args.output, args.input, args.namespace)
        return
    if args.counts is None:
        source, entries = openalex_from_hf(args.revision, counts=args.write_counts)
    elif args.revision or args.write_counts:
        parser.error("--revision and --write-counts cannot be combined with --counts")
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
    sys.path.insert(0, str(ROOT))
    main()
