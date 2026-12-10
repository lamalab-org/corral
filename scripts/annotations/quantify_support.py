"""CLI to quantify Bayesian empirical support and render correct-vs-submitted SVG curves."""

from __future__ import annotations

# CLI output is intentionally printed to stdout.
# ruff: noqa: T201
import argparse
import json
from pathlib import Path

from corral.epistemic_analysis.support import (
    aggregate_support_curves,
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
        help="Directory where support_summary.json and SVG curves are written.",
    )
    parser.add_argument(
        "--ground-truths",
        help="Optional JSON mapping task_id -> ground-truth answer string.",
    )
    parser.add_argument(
        "--domain",
        help="Optional domain override (wetlab, spectra_elucidation, stargazer, psychometrics, resistor_network, generic).",
    )
    parser.add_argument(
        "--group-by",
        choices=("outcome", "domain", "verdict"),
        default="outcome",
        help="Cohort grouping for the aggregate correct-vs-submitted curve plot.",
    )
    parser.add_argument(
        "--band",
        choices=("iqr", "ci95"),
        default="iqr",
        help="Uncertainty ribbon around aggregate mean curves.",
    )
    parser.add_argument(
        "--per-trace-svgs",
        action="store_true",
        help="Also emit an individual Figure-8-style SVG curve for every trace.",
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
            paths.extend(sorted(p.rglob("*.json")))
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
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = aggregate_support_curves(trajectories, group_by=args.group_by)

    summary_path = out_dir / "support_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "trace_count": len(trajectories),
                "groups": {k: v.to_dict() for k, v in agg.items()},
                "trajectories": [t.to_dict() for t in trajectories],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    agg_svg_path = out_dir / "support_curves_aggregate.svg"
    agg_svg_path.write_text(
        render_aggregate_curves_svg(agg, band=args.band),
        encoding="utf-8",
    )

    if args.per_trace_svgs:
        per_dir = out_dir / "traces"
        per_dir.mkdir(exist_ok=True)
        for idx, traj in enumerate(trajectories):
            stem = traj.trace_id or traj.task_id or f"trace_{idx:03d}"
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)
            (per_dir / f"{safe}.svg").write_text(
                render_trace_curve_svg(traj), encoding="utf-8"
            )

    print(
        f"Quantified {len(trajectories)} traces across {len(agg)} cohort(s); "
        f"wrote {summary_path} and {agg_svg_path}"
    )


if __name__ == "__main__":
    main()
