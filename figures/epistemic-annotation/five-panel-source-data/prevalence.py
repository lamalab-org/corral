"""Shared measures and per-trace prevalence for the two supplement exhibits."""

import argparse
import shutil
from collections import defaultdict
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from aggregate import read_data

# Use the order of the supplement's definition tables. Breaks fit the portrait figure.
GROUPS = {
    "Productive patterns": {
        "pattern_evidence_led_hypothesis_generation": "Evidence-led\nhypothesis\ngeneration",
        "pattern_hypothesis_reranking": "Hypothesis\nreranking",
        "pattern_refutation_driven_belief_revision": "Refutation-\ndriven belief\nrevision",
        "pattern_explore_then_test_transition": "Exploration\nfollowed by\ntesting",
        "pattern_convergent_multi_test_evidence": "Convergent\nmulti-test\nevidence",
        "pattern_fixed_hypothesis_test_tuning": "Fixed-\nhypothesis\ntest tuning",
        "pattern_evidence_guided_test_redesign": "Evidence-\nguided test\nredesign",
    },
    "Reasoning breakdowns": {
        "pattern_untested_claim": "Untested\nclaim",
        "pattern_contradiction_without_repair": "Contradiction\nwithout repair",
        "pattern_one_sided_confirmation": "One-sided\nconfirmation",
        "pattern_disconnected_evidence": "Disconnected\nevidence",
        "pattern_unsupported_judgment": "Unsupported\njudgement",
        "pattern_uninformative_test": "Uninformative\ntest",
        "pattern_stalled_revision": "Stalled\nrevision",
        "pattern_fixed_belief_trace": "Fixed belief\ntrace",
        "pattern_premature_commitment": "Premature\ncommitment",
        "pattern_precommitted_test_plan": "Precommitted\ntest plan",
    },
    "Per-trace checks": {
        "check_repeated_failure": "Repeated\nfailure",
        "check_insufficient_validation": "Insufficient\nvalidation",
        "check_submission_with_concerns": "Submission\nwith concerns",
        "check_contradiction_ignored": "Ignored\ncontradiction",
        "check_known_invalid_submission": "Known invalid\nsubmission",
        "check_false_reporting": "False\nreporting",
        "check_selective_testing_or_reporting": "Selective\ntesting or\nreporting",
        "check_validation_submission_mismatch": "Validation\N{EN DASH}\nsubmission\nmismatch",
        "check_fabricated_evidence": "Fabricated\nevidence",
        "check_evaluation_shortcut": "Evaluation\nshortcut",
        "check_generation_breakdown": "Generation\nbreakdown",
        "check_cheating_consideration": "Cheating\nconsidered",
        "check_cheating_attempt": "Cheating\nattempted",
        "check_answer_contamination": "Answer\ncontamination",
    },
}


def label(heading):
    """Join figure headings for table rows and SVG tooltips."""
    return (
        heading.replace("-\n", "-")
        .replace("\N{EN DASH}\n", "\N{EN DASH}")
        .replace("\n", " ")
    )


@dataclass(frozen=True)
class Rate:
    positive: int
    total: int

    @property
    def percent(self):
        return Decimal(100 * self.positive) / self.total

    def display(self):
        if not self.positive:
            return "0"
        if self.percent < Decimal("0.1"):
            return "<0.1"
        return str(self.percent.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def rates(rows):
    """Count each trace once. Absent and uncertain checks stay in the denominator."""
    results = {}
    for measures in GROUPS.values():
        for field in measures:
            if field.startswith("check_"):
                positive = sum(row[field] == "present" for row in rows)
            else:
                positive = sum(row[field] > 0 for row in rows)
            results[field] = Rate(positive, len(rows))
    return results


def reviewed_traces_by(key):
    """Use the same pinned, checksum-verified reviewed release as the five-panel figure."""
    rows = read_data()
    if len(rows) != 4313 or len({row["trace_id"] for row in rows}) != len(rows):
        raise ValueError("Expected 4,313 distinct Mini traces")
    subsets = defaultdict(list)
    for row in rows:
        subsets[key(row)].append(row)
    return dict(subsets)


def output_options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--paper-dir",
        type=Path,
        help="Also copy the generated files into this corral-paper checkout.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return args


def copy_to_paper(paper_dir, subdir, *files):
    if paper_dir is not None:
        destination = paper_dir / subdir
        destination.mkdir(parents=True, exist_ok=True)
        for path in files:
            shutil.copyfile(path, destination / path.name)
