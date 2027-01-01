"""Rebuild the source tables and supplementary figures S5 to S9.

From the Corral checkout run
python figures/epistemic-scaffold/scripts/agent_appendix.py --paper-dir corral-paper

For a plots-only build, pass --data-dir figures/epistemic-scaffold/data or run any of
draw_reliability.py, draw_contrasts.py, draw_hypotheses.py, draw_responses.py or draw_prediction.py
directly with the same --paper-dir option. Each reads its local CSV inputs.

The default build reads all nine environments from the pinned Hub releases.
"""

import argparse
from pathlib import Path

import agent_data
import audit_trials
import draw_contrasts
import draw_hypotheses
import draw_prediction
import draw_reliability
import draw_responses
import metrics
import responses
import scientist_hypotheses
import sources as s


def refresh(data_dir):
    """Regenerate the CSV inputs for S5 to S9."""
    data_dir.mkdir(parents=True, exist_ok=True)
    tasks, flags = agent_data.task_distributions()
    stats, counts = agent_data.indicators()
    roster, _, _ = metrics.matched_tasks()
    _, scores, _, _ = metrics.trial_measures(roster)
    prediction, calibration = agent_data.prediction_tables(
        scores, [t[0] for t in roster]
    )
    tables = {
        "matched_tasks": tasks,
        "scientist_passes": agent_data.scientist_passes(tasks),
        "refusals": flags,
        "scientist_hypotheses": scientist_hypotheses.extract(),
        "react_flags": list(s.reviewed_refusals().values()),
        "indicator_counts": counts,
        "indicator_contrasts": stats,
        "hypotheses": agent_data.hypothesis_rates(),
        "trial_audit": audit_trials.audit(),
        "feedback_events": list(responses.responses()),
        "prediction": prediction,
        "calibration": calibration,
    }
    # Figure 5c owns agent_refusal_exclusions.csv. The appendix retains all tasks.
    for name, rows in tables.items():
        path = data_dir / f"agent_{name}.csv"
        agent_data.write_csv(path, rows)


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
        refresh(data_dir)
    for script in (
        draw_reliability,
        draw_contrasts,
        draw_hypotheses,
        draw_responses,
        draw_prediction,
    ):
        script.build(data_dir, args.output_dir, args.paper_dir)
