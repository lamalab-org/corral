"""Rebuild Corral figures, source tables and numerical snapshots without a paper checkout."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parents[1]
ANNOTATION = HERE / "epistemic-annotation/five-panel-source-data"
SCAFFOLD = HERE / "epistemic-scaffold/scripts"
EVIDENCE = HERE / "hypothesis-falsification/scripts"
FRONTIER = HERE / "cost-frontier/plot_pass5_vs_trace_cost_by_release.py"
EXPORTER = HERE.parent / "scripts/export_paper_results.py"


def run(script, *args, **kwargs):
    sys.stderr.write(f"Running {Path(script).name}\n")
    subprocess.run(
        [sys.executable, script, *args], cwd=HERE.parent, check=True, **kwargs
    )


def save_snapshot(snapshot, target):
    """Keep the original timestamp and run ID for an unchanged figure."""
    if target.exists():

        def stable(path):
            data = json.loads(path.read_bytes())
            for key in ("run_id", "created_at"):
                data["source"].pop(key, None)
            return data

        if stable(snapshot) == stable(target):
            return
    target.write_bytes(snapshot.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paper-dir",
        type=Path,
        help="Also install the validated assets in corral-paper",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare rebuilt assets without writing to the paper",
    )
    args = parser.parse_args()
    if args.check and not args.paper_dir:
        parser.error("--check requires --paper-dir")
    if args.paper_dir:
        args.paper_dir = args.paper_dir.resolve()
        if not all(
            (args.paper_dir / file).is_file()
            for file in ("scripts/results_build.py", "results/results.json")
        ):
            parser.error("--paper-dir must be a corral-paper checkout")

    run(ANNOTATION / "table_definitions.py")
    run(ANNOTATION / "refresh_indicators.py")
    run(ANNOTATION / "draw.py", "--formats", "svg", "pdf")
    run(ANNOTATION / "draw_prevalence.py")
    run(ANNOTATION / "table_prevalence.py")
    run(EVIDENCE / "refresh.py")
    run(EVIDENCE / "figure4.py")
    run(EVIDENCE / "draw_by_agent.py")
    run(SCAFFOLD / "feedback.py", "--pdf")
    run(SCAFFOLD / "agent_appendix.py")
    run(SCAFFOLD / "audit_flags.py")
    refusals = subprocess.check_output(
        [
            sys.executable,
            SCAFFOLD / "table_refusals.py",
            "--verify-tasks",
            SCAFFOLD.parent / "data/agent_refusals.csv",
        ]
    )
    (SCAFFOLD.parent / "scaffold_refusals.tex").write_bytes(refusals)
    run(FRONTIER)
    run(FRONTIER, "--average-agents")
    run(HERE / "human-annotation/draw.py")
    run(HERE / "openalex/draw_publications.py")
    with TemporaryDirectory() as work:
        run(EXPORTER, "all", "--output-dir", work)
        combined = Path(work) / "results/results.json"
        # The bundle already renders Figure 2 and hashes both files with its results.
        for ext in ("pdf", "svg"):
            filename = f"fig2-performance.{ext}"
            shutil.copyfile(
                Path(work) / "figures" / filename, HERE / "performance" / filename
            )
        for directory, names in (
            (HERE / "performance", ("performance",)),
            (ANNOTATION.parent, ("main_annotation", "epistemic_annotation")),
            (
                SCAFFOLD.parent,
                (
                    "agent_reliability",
                    "agent_contrasts",
                    "agent_hypotheses",
                    "agent_responses",
                    "main_scaffold",
                ),
            ),
            (EVIDENCE.parent, ("falsification", "main_falsification")),
            (FRONTIER.parent, ("main_frontier",)),
            (HERE / "human-annotation", ("human_annotation",)),
            (HERE / "openalex", ("openalex",)),
        ):
            for name in names:
                snapshot = Path(work) / f"{name}.json"
                run(EXPORTER, "merge", name, "--input", combined, "--output", snapshot)
                save_snapshot(snapshot, directory / snapshot.name)

        if args.paper_dir:
            from paper_assets import sync

            sync(args.paper_dir, Path(work), check=args.check)


if __name__ == "__main__":
    main()
