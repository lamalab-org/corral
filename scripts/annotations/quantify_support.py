"""CLI to quantify Bayesian empirical support and export plot-ready CSV/JSONL/JSON tables.

Emits tidy tabular data by default (``support_traces.csv``, ``support_steps.csv``,
``support_steps_long.csv``, ``support_curves.csv``, ``support_summary.json``) ready
for custom plotting in Matplotlib, Seaborn, Plotly, Altair, Polars, or R/ggplot2.
Built-in SVG rendering is strictly opt-in via ``--plot-svg`` / ``--per-trace-svgs``.
"""

from __future__ import annotations

# CLI output is intentionally printed to stdout.
# ruff: noqa: T201
import argparse
import json
from pathlib import Path

from corral.epistemic_analysis.support import (
    SUPPORTED_DOMAINS,
    aggregate_support_curves,
    export_support_tables,
    quantify_benchmark_report,
    render_aggregate_curves_svg,
    render_trace_curve_svg,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Trace JSON files, BenchmarkResult JSONs, or directories containing trace JSONs.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where plot-ready CSV/JSON tables (and optional SVGs) are written.",
    )
    parser.add_argument(
        "--ground-truths",
        help="Optional JSON mapping task_id -> ground-truth answer string.",
    )
    parser.add_argument(
        "--domain",
        help=f"Optional domain override ({', '.join(SUPPORTED_DOMAINS)}).",
    )
    parser.add_argument(
        "--group-by",
        choices=("outcome", "domain", "verdict"),
        default="outcome",
        help="Cohort grouping for support_curves.csv (and optional aggregate SVG).",
    )
    parser.add_argument(
        "--n-grid",
        type=int,
        default=25,
        help="Number of normalized progress points in [0, 1] for support_curves.csv.",
    )
    parser.add_argument(
        "--jsonl",
        action="store_true",
        help="Also emit JSONL mirrors alongside CSV tables.",
    )
    parser.add_argument(
        "--wide-curves",
        action="store_true",
        help="Write support_curves.csv in wide format instead of tidy long form.",
    )
    parser.add_argument(
        "--plot-svg",
        action="store_true",
        help="Optionally render an aggregate SVG curve plot in addition to the data tables.",
    )
    parser.add_argument(
        "--band",
        choices=("iqr", "ci95"),
        default="iqr",
        help="Uncertainty ribbon when --plot-svg is enabled.",
    )
    parser.add_argument(
        "--per-trace-svgs",
        action="store_true",
        help="Optionally render an individual SVG curve for every trace.",
    )
    args = parser.parse_args()

    gt_map = (
        json.loads(Path(args.ground_truths).read_text(encoding="utf-8"))
        if args.ground_truths
        else {}
    )
    paths: list[Path] = []
    for raw in args.inputs:
        p = Path(raw)
        if p.is_dir():
            for pat in ("*.json", "*.json.gz", "*.json.xz"):
                paths.extend(sorted(p.rglob(pat)))
        elif p.is_file():
            paths.append(p)

    trajectories = []
    for path in paths:
        trajectories.extend(
            quantify_benchmark_report(
                path,
                ground_truths=gt_map,
                domain=args.domain,
                verify=True,
            )
        )

    out_dir = Path(args.output_dir)
    written = export_support_tables(
        trajectories,
        out_dir,
        group_by=args.group_by,
        n_grid=args.n_grid,
        write_jsonl_files=args.jsonl,
        long_form_curves=not args.wide_curves,
    )

    if args.plot_svg:
        agg = aggregate_support_curves(
            trajectories, group_by=args.group_by, n_grid=args.n_grid
        )
        agg_svg_path = out_dir / "support_curves_aggregate.svg"
        agg_svg_path.write_text(
            render_aggregate_curves_svg(agg, band=args.band),
            encoding="utf-8",
        )
        written["aggregate_svg"] = agg_svg_path

    if args.per_trace_svgs:
        per_dir = out_dir / "traces"
        per_dir.mkdir(exist_ok=True)
        for idx, traj in enumerate(trajectories):
            stem = traj.trace_id or traj.task_id or f"trace_{idx:03d}"
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)
            (per_dir / f"{safe}.svg").write_text(
                render_trace_curve_svg(traj), encoding="utf-8"
            )

    files_str = ", ".join(p.name for p in written.values())
    print(f"Quantified {len(trajectories)} traces; wrote {files_str} in {out_dir}")


if __name__ == "__main__":
    main()
