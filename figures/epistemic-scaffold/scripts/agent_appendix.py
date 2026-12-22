"""Rebuild the source tables and supplementary figures S4 to S7.

From the Corral checkout run
python figures/epistemic-scaffold/scripts/agent_appendix.py --paper-dir corral-paper

For a plots-only build, pass --data-dir figures/epistemic-scaffold/data or run any of
draw_reliability.py, draw_contrasts.py, draw_hypotheses.py and draw_responses.py
directly with the same --paper-dir option. Each reads its local CSV inputs.

Refreshing the CSVs uses the pinned releases in sources.py and original reports
at sources.TRIALS. Fetch any missing large reports with
git lfs fetch origin a7c91fcd08b1ba74dcf559cc105d6521f064fade --include='reports/*/mini-v2/level_*/epistemic__*/report.json.gz,reports/resistor_network/mini-v2/level_2/react__claude-opus-5-5/report.json.gz'
"""

import argparse
from pathlib import Path

import agent_data
import audit_trials
import draw_contrasts
import draw_hypotheses
import draw_reliability
import draw_responses
import responses
import sources as s

# isort: split
from prevalence import copy_to_paper


def refresh(data_dir):
    """Regenerate the nine CSV inputs for S4 to S7."""
    data_dir.mkdir(parents=True, exist_ok=True)
    tasks, exclusions = agent_data.task_distributions()
    stats, counts = agent_data.indicators()
    tables = {
        "matched_tasks": tasks,
        "scientist_passes": agent_data.scientist_passes(tasks),
        "refusal_exclusions": exclusions,
        "react_flags": agent_data.react_flags(),
        "indicator_counts": counts,
        "indicator_contrasts": stats,
        "hypotheses": agent_data.hypothesis_rates(),
        "trial_audit": audit_trials.audit(),
        "feedback_events": list(responses.responses()),
    }
    files = []
    for name, rows in tables.items():
        path = data_dir / f"agent_{name}.csv"
        agent_data.write_csv(path, rows)
        files.append(path)
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Reuse these CSVs instead of refreshing the source data.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=s.HERE,
        help="Write figures here and refreshed CSVs in the data/ subdirectory.",
    )
    parser.add_argument(
        "--paper-dir", type=Path, help="Also update this corral-paper checkout."
    )
    args = parser.parse_args()
    data_dir = args.data_dir or args.output_dir / "data"
    if args.data_dir is None:
        files = refresh(data_dir)
        copy_to_paper(args.paper_dir, "data/figures/epistemic-scaffold", *files)
    for script in (draw_reliability, draw_contrasts, draw_hypotheses, draw_responses):
        script.build(data_dir, args.output_dir, args.paper_dir)
